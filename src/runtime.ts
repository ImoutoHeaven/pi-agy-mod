/**
 * Process, session, and conversation orchestration for the Antigravity ACP
 * provider. One `agy acp` front serves every conversation; each Pi session
 * owns one ACP session whose history
 * advances incrementally, so subagents and the main conversation run
 * concurrently without sharing a turn.
 * @module pi-agy-acp/runtime
 */

import { randomBytes, timingSafeEqual } from 'node:crypto'
import { statSync } from 'node:fs'
import { join } from 'node:path'
import { LlmError } from './protocol.ts'
import type {
  ContentBlock,
  GenerateOptions,
  RequestMessage,
  StreamChunk,
} from './protocol.ts'
import {
  AcpProcess,
  type AcpConfigOption,
  type AcpPermissionOutcome,
  type AcpPermissionRequest,
  type AcpPromptResult,
  type AcpSessionUpdate,
  type AcpSpawner,
} from './acp-process.ts'
import {
  findConfigOption,
  flattenConfigOptions,
  ModelCatalog,
  nearestEffort,
  offeredEffortsFrom,
} from './catalog.ts'
import { asEffort, DEFAULT_CONFIG, type Config, type Effort } from './config.ts'
import {
  bridgeSystemPrompt,
  inputPrompt,
  instructionPreludes,
  openingPrompts,
  PRELUDE_CHUNK_BYTES,
  promptTextBytes,
  renderSessionInstructions,
  renderTranscript,
  splitSystem,
  type AcpPromptBlock,
} from './history.ts'
import { JsonRpcClosedError, JsonRpcRemoteError } from './jsonrpc.ts'
import {
  AGENT_TOOL_PREFIX,
  AWAIT_TOOL,
  AWAIT_TOOL_NAME,
  CALL_TOOL,
  CALL_TOOL_NAME,
  MCP_SERVER_NAME,
  McpBridge,
  compactBridgeTool,
  consumeToolDelta,
  toBridgeTools,
  type BridgeCallRequest,
  type BridgeContent,
  type BridgeTool,
  type BridgeToolResult,
} from './mcp-bridge.ts'
import {
  isEmptyInput,
  recordReportedToolCall,
  structuredToolMeta,
  type ReportedToolCall,
} from './permissions.ts'
import {
  assertSupportedAgyVersion,
  binaryFingerprint,
  BRIDGE_AGENT,
  defaultAgyHomes,
  defaultHome,
  isDefaultPiAgyHome,
  prepareHome,
  readVersion,
  resolveAgyBinary,
  syncOAuthToken,
  type CommandRunner,
  type PreflightResult,
} from './preflight.ts'
import {
  AUTH_RE,
  CONTEXT_WINDOW_RE,
  INVALID_ARGUMENT_RE,
  isExplicitQuotaError,
  PERMISSION_DENIED_RE,
  RATE_LIMIT_RE,
  readSessionCursors,
  readSessionTurnData,
  removeSessionArtifacts,
  type HiddenTurnError,
} from './session-db.ts'
import {
  QuotaReader,
  readLoggedEmail,
  type AccountInfo,
  type QuotaSnapshot,
} from './quota.ts'
import { AcpTurn, pumpStep } from './turn.ts'
import { abortable, digest, isRecord, KeyedMutex } from './util.ts'
import { VERSION } from './version.ts'

const CONTINUE_PROMPT =
  'Continue exactly where your previous output stopped. Do not repeat any earlier text.'
const SWEEP_INTERVAL_MS = 60_000
const EMAIL_CACHE_TTL_MS = 10_000

/** Host services the runtime uses. */
export interface RuntimeHost {
  config: Config
  spawnAcp: AcpSpawner
  runCommand: CommandRunner
  log: { info(message: string): void; warn(message: string): void }
  /** Notify catalog consumers that the model list changed. */
  onModelsChanged(): void
  /** Delay before a parked call answers with a still-running notice; overrides config.relayAfterMs (85 seconds). */
  relayAfterMs?: number
  /** Monotonic clock in milliseconds for quota TTL checks; defaults to `performance.now()`. */
  quotaNow?: () => number
  /** Monotonic clock in milliseconds for idle-session sweeping, LRU ordering, and log-email cache TTL; defaults to `performance.now()`. */
  monotonicNow?: () => number
}

/** Snapshot reported to the settings page and quota pill. */
export interface RuntimeStatus {
  state: 'idle' | 'starting' | 'ready' | 'error'
  error?: string
  binary?: string
  version?: string
  home: string
  account?: AccountInfo
  contextWindow?: number
  defaultEffort: Effort
  models: {
    id: string
    name: string
    efforts: readonly Effort[]
    fixedEffort?: Effort
    contextWindow?: number
  }[]
  efforts: string[]
  liveSessions: number
  activeTurns: number
  lastTurn?: {
    model: string
    effort: string
    steps: number
    outcome: 'completed' | 'aborted' | 'error'
    durationMs: number
    retryNotices: number
    usage?: AcpPromptResult['usage']
    at: string
  }
}

interface LiveSession {
  readonly sessionId: string
  readonly process: AcpProcess
  readonly tenantKey: string
  configOptions: AcpConfigOption[]
  readonly advertisedToolDigests: ReadonlyMap<string, string>
  readonly knownTools: Map<string, string>
  /** Tool calls the agent reported via `session/update` — the only trusted permission source. */
  readonly reportedToolCalls: Map<string, ReportedToolCall>
  model: string | undefined
  effort: Effort | undefined
  /** Lower `gen_metadata.idx` bound for `model`, or `null` when unobservable after a failed cursor read. */
  metaFloorIdx: number | null
  /** Last observed SQLite file/sidecar stamp used to skip unchanged reads during streaming. */
  lastDbStamp?: string
}

interface TenantBinding {
  readonly conv: Conversation
  readonly secret: string
  readonly advertisedTools: readonly BridgeTool[]
}

interface Conversation {
  readonly key: string
  session: LiveSession | undefined
  systemHash: string | undefined
  toolNames: Set<string>
  /** True while this conversation is being acquired or its session is opening; never evicted as idle. */
  inUse: boolean
  knownIds: string[] | undefined
  issuedIds: Set<string>
  turn: AcpTurn | undefined
  needsRebuild: boolean
  lastUsedMs: number
  idleMs: number
}

interface ResumableSession {
  readonly sessionId: string
  readonly systemHash: string
  readonly knownIds: readonly string[]
  readonly issuedIds: ReadonlySet<string>
}

interface PromptPlan {
  rebuild: boolean
  history: readonly RequestMessage[]
  input: readonly RequestMessage[]
}

/** Owner of the ACP process, the MCP bridge, and every conversation. */
export class AntigravityRuntime {
  readonly bridge: McpBridge
  readonly catalog: ModelCatalog
  readonly quota: QuotaReader
  private readonly home: string
  private process: AcpProcess | undefined
  private processFingerprint: string | undefined
  private starting: Promise<AcpProcess> | undefined
  private preflight: PreflightResult | undefined
  private preflightFingerprint: string | undefined
  private preflightPromise: Promise<PreflightResult> | undefined
  private state: RuntimeStatus['state'] = 'idle'
  private lastError: string | undefined
  private tierDiscovery: Promise<void> | undefined
  private warmupPromise: Promise<void> | undefined
  private readonly conversations = new Map<string, Conversation>()
  /** Dormant idle-swept sessions eligible for `session/resume` on next request. */
  private readonly resumableSessions = new Map<string, ResumableSession>()
  private readonly tenants = new Map<string, TenantBinding>()
  private readonly mutex = new KeyedMutex()
  /** Serializes capacity checks and session creation so concurrent requests cannot overshoot maxLiveSessions. */
  private readonly capacityMutex = new KeyedMutex()
  private sweeper: ReturnType<typeof setInterval> | undefined
  private readonly monotonicNow: () => number
  private lastSweepAtMs: number
  /** In-flight `stream()` calls acquiring or using the front process; guards idle teardown. */
  private activeStreams = 0
  /** Monotonic milliseconds the front process has been completely idle. */
  private processIdleMs = 0
  private emailCache:
    | { fingerprint: string; email: string | undefined; atMs: number }
    | undefined
  private lastTurn: RuntimeStatus['lastTurn']
  private lifecycle: 'active' | 'disposing' | 'disposed' = 'active'
  private readonly shutdown = new AbortController()
  private disposal: Promise<void> | undefined
  private readonly host: RuntimeHost

  /** @param host - host services. */
  constructor(host: RuntimeHost) {
    this.host = host
    this.monotonicNow = host.monotonicNow ?? (() => performance.now())
    this.lastSweepAtMs = this.monotonicNow()
    this.home = host.config.home.length > 0 ? host.config.home : defaultHome()
    this.catalog = new ModelCatalog(
      join(this.home, 'catalog.json'),
      this.currentBinaryFingerprint(),
    )
    this.bridge = new McpBridge(
      {
        listTools: (tenantKey) => this.listTools(tenantKey),
        callTool: (request) => this.callTool(request),
        authorize: (tenantKey, bearerToken) =>
          this.authorizeTenant(tenantKey, bearerToken),
      },
      {
        keepAliveMs: host.config.keepAliveMs,
        log: (message) => host.log.info(message),
      },
    )
    this.quota = new QuotaReader(
      () => resolveAgyBinary(host.config.command),
      host.runCommand,
      host.config.quotaTtlMs,
      host.quotaNow,
    )
  }

  contextWindowFor(model: string): number {
    return this.catalog.contextWindowFor(model) ?? 0
  }

  private currentBinaryFingerprint(binary?: string): string | undefined {
    try {
      return binaryFingerprint(
        binary ?? resolveAgyBinary(this.host.config.command),
      )
    } catch {
      return undefined
    }
  }

  private reconcileBinaryFingerprint(binary?: string): void {
    const fp = this.currentBinaryFingerprint(binary)
    if (fp === undefined) return
    const processStale =
      this.process?.alive === true &&
      ((this.processFingerprint !== undefined &&
        this.processFingerprint !== fp) ||
        (this.preflightFingerprint !== undefined &&
          this.preflightFingerprint !== fp))
    if (processStale) {
      const canRestart =
        this.starting === undefined &&
        this.warmupPromise === undefined &&
        this.activeStreams === 0 &&
        [...this.conversations.values()].every((c) => this.isIdle(c))
      if (!canRestart) {
        // Defer preflight, resumable, and catalog invalidation while the old
        // binary's process stays active, so status(), cwd, and live observations
        // stay consistent until the process can restart cleanly.
        return
      }
      // Restart an idle ACP process after an on-disk `agy` upgrade so discovery probes the new binary.
      const stale = this.process as AcpProcess
      const staleSessions = [...this.conversations.values()]
        .filter((conv) => conv.session?.process === stale)
        .map((conv) => ({ conv, sessionId: conv.session!.sessionId }))
      this.detachProcess(stale)
      void this.bridge.close()
      this.clearResumableSessions()
      for (const { conv, sessionId } of staleSessions) {
        removeSessionArtifacts(this.home, sessionId)
        this.clearSession(conv)
        conv.needsRebuild = true
      }
    }
    if (
      this.preflight !== undefined &&
      this.preflightFingerprint !== undefined &&
      this.preflightFingerprint !== fp
    ) {
      this.preflight = undefined
      this.preflightFingerprint = undefined
      this.clearResumableSessions()
    }
    if (this.catalog.syncBinaryFingerprint(fp)) {
      this.host.onModelsChanged()
    }
  }

  private harvestSessionTurnData(
    conv: Conversation,
    sessionId: string | undefined,
    model: string | undefined,
    modelFloor: number | null,
    options: {
      turn?: AcpTurn
      lastStepIdx?: number | null
      checkStepsError?: boolean
      ifChangedSince?: string
    } = {},
  ): HiddenTurnError | undefined {
    if (this.lifecycle !== 'active' || !sessionId) return undefined
    const data = readSessionTurnData(this.home, sessionId, {
      metaFloorIdx: model ? modelFloor : null,
      turnMetaFloorIdx: options.turn?.metaFloorIdx ?? null,
      lastStepIdx: options.lastStepIdx,
      checkStepsError: options.checkStepsError,
      ifChangedSince: options.ifChangedSince,
    })
    if (data === undefined) return undefined
    if (conv.session?.sessionId === sessionId) conv.session.lastDbStamp = data.stamp
    if (data.unchanged) return undefined
    if (options.turn !== undefined && data.estimatedTokensUsed !== undefined) {
      options.turn.estimatedContextTokens = data.estimatedTokensUsed
    }
    if (
      model &&
      this.catalog.observeContextWindow(model, data.maxContextTokens)
    ) {
      this.host.onModelsChanged()
    }
    return data.hiddenError
  }

  private async runPromptSegment(
    conv: Conversation,
    turn: AcpTurn,
    proc: AcpProcess,
    sessionId: string,
    model: string | undefined,
    modelFloor: number | null,
    blocks: AcpPromptBlock[],
  ): Promise<AcpPromptResult> {
    const cursors = readSessionCursors(this.home, sessionId)
    turn.metaFloorIdx =
      modelFloor === null || cursors === null
        ? null
        : Math.max(modelFloor, cursors.nextMetaIdx)
    turn.lastStepIdx = cursors === null ? null : cursors.lastStepIdx
    turn.estimatedContextTokens = undefined
    let harvested = false
    try {
      const result = await proc.prompt(sessionId, blocks)
      harvested = true
      const checkStepsError =
        result.stopReason === 'end_turn' || result.stopReason === 'refusal'
      const hiddenError = this.harvestSessionTurnData(
        conv,
        sessionId,
        model,
        modelFloor,
        {
          turn,
          lastStepIdx: turn.lastStepIdx,
          checkStepsError,
        },
      )
      if (hiddenError !== undefined) {
        if (hiddenError.needsRebuild) conv.needsRebuild = true
        throw new LlmError(hiddenError.message, hiddenError.code)
      }
      return result
    } catch (error) {
      if (
        error instanceof JsonRpcRemoteError &&
        error.rpc.code === -32002 &&
        this.owns(proc, conv, sessionId)
      ) {
        conv.needsRebuild = true
      }
      if (!harvested) {
        this.harvestSessionTurnData(conv, sessionId, model, modelFloor, {
          turn,
          checkStepsError: false,
        })
      }
      throw error
    }
  }

  /**
   * Effort one family will actually run at: the nearest offered effort, or the
   * one baked into a fixed-variant id such as `gpt-oss-120b-medium`.
   * @param model - family id.
   * @param requested - effort the caller asked for.
   * @returns the effort to apply.
   */
  effectiveEffort(model: string, requested: Effort): Effort {
    const offered = this.catalog.effortsFor(model)
    if (offered.length > 0) return nearestEffort(requested, offered)
    return this.catalog.fixedEffort(model) ?? requested
  }

  /**
   * Current status for diagnostics surfaces.
   * @param modelId - optional active provider model id.
   * @returns the status snapshot.
   */
  status(modelId?: string): RuntimeStatus {
    const targetModel = modelId ?? this.lastTurn?.model
    const activeContextWindow =
      targetModel !== undefined
        ? this.catalog.contextWindowFor(targetModel)
        : undefined
    return {
      state: this.state,
      ...(this.lastError !== undefined ? { error: this.lastError } : {}),
      ...(this.preflight !== undefined
        ? {
            binary: this.preflight.binary,
            version: this.preflight.version,
          }
        : {}),
      home: this.home,
      account: this.accountInfo(),
      ...(activeContextWindow !== undefined
        ? { contextWindow: activeContextWindow }
        : {}),
      defaultEffort: this.host.config.defaultEffort,
      models: this.catalog.list().map((m) => {
        const contextWindow = this.catalog.contextWindowFor(m.id)
        return {
          ...m,
          efforts: this.catalog.effortsFor(m.id),
          fixedEffort: this.catalog.fixedEffort(m.id),
          ...(contextWindow !== undefined ? { contextWindow } : {}),
        }
      }),
      efforts: [...this.catalog.effortList()],
      liveSessions: [...this.conversations.values()].filter(
        (c) => c.session !== undefined,
      ).length,
      activeTurns: [...this.conversations.values()].filter(
        (c) => c.turn !== undefined && c.turn.isActive,
      ).length,
      ...(this.lastTurn !== undefined ? { lastTurn: this.lastTurn } : {}),
    }
  }

  private accountInfo(): AccountInfo | undefined {
    const paths = [join(this.home, 'acp.log'), this.home]
    if (isDefaultPiAgyHome(this.home))
      paths.push(...defaultAgyHomes())
    const now = this.monotonicNow()
    const fingerprint = logPathsFingerprint(paths)
    let email: string | undefined
    if (
      this.emailCache !== undefined &&
      this.emailCache.fingerprint === fingerprint &&
      now - this.emailCache.atMs < EMAIL_CACHE_TTL_MS
    ) {
      email = this.emailCache.email
    } else {
      email = readLoggedEmail(paths)
      this.emailCache = { fingerprint, email, atMs: now }
    }
    const tier = this.catalog.tier()
    if (!email && !tier) return undefined
    return { email, plan: tier?.name, tierId: tier?.id }
  }

  /** Fetch quota and try once per runtime to discover an uncached plan. */
  async readQuota(force = false): Promise<QuotaSnapshot> {
    this.assertActive()
    const quota = this.quota.read(force)
    if (!this.catalog.tier() && !this.catalog.isObserved()) {
      this.tierDiscovery ??= (async () => {
        const state = this.state
        const error = this.lastError
        try {
          await this.warmup({ force: true })
        } catch {
          // Optional account discovery must not leave an otherwise idle runtime in error.
          if (
            (state === 'idle' || state === 'error') &&
            this.state === 'error' &&
            !this.process?.alive &&
            this.conversations.size === 0
          ) {
            this.state = state
            this.lastError = error
          }
        }
      })()
    }
    const [snapshot] = await Promise.all([quota, this.tierDiscovery])
    return { ...snapshot, account: this.accountInfo() }
  }

  /**
   * Run preflight and start the ACP process.
   * @returns the running process.
   */
  async ensureReady(): Promise<AcpProcess> {
    this.assertActive()
    this.processIdleMs = 0
    if (this.sweeper === undefined) {
      this.lastSweepAtMs = this.monotonicNow()
      this.sweeper = setInterval(() => void this.sweep(), SWEEP_INTERVAL_MS)
      this.sweeper.unref?.()
    }
    if (this.starting === undefined && this.process?.alive === true)
      return this.process
    this.starting ??= this.start().finally(() => {
      this.starting = undefined
    })
    const proc = await this.starting
    this.assertOwner(proc)
    return proc
  }

  /**
   * Refresh the catalog through a tool-less discovery session when uncached,
   * stale for the current `agy` binary, or forced. When this call starts the
   * front process on an otherwise idle runtime, the temporary process and MCP
   * bridge are stopped once discovery finishes unless a stream adopted them.
   * @returns resolves when discovery finished.
   */
  async warmup(
    options: { force?: boolean; signal?: AbortSignal } = {},
  ): Promise<void> {
    this.assertActive()
    options.signal?.throwIfAborted()
    if (this.warmupPromise !== undefined)
      return abortable(this.warmupPromise, options.signal)
    this.reconcileBinaryFingerprint()
    if (!options.force && this.catalog.isCurrent()) return
    const hadProcess =
      this.process?.alive === true || this.starting !== undefined
    this.warmupPromise = (async () => {
      let proc: AcpProcess | undefined
      try {
        proc = await this.ensureReady()
        this.assertOwner(proc)
        const result = await proc
          .newSession(
            {
              cwd: this.preflight?.workspace ?? this.home,
              mcpServers: [],
            },
            { onUpdate: () => undefined },
            120_000,
          )
          .catch((error: unknown) => {
            throw mapError(error)
          })
        try {
          this.assertOwner(proc)
          if (
            this.catalog.observe(
              result.configOptions,
              result.models?.availableModels,
              result._meta?.antigravity?.tier,
            )
          )
            this.host.onModelsChanged()
        } finally {
          await this.closeAndCleanSession(proc, result.sessionId)
        }
      } finally {
        if (!hadProcess && proc !== undefined) {
          await this.stopIdleProcess(proc, { ignoreWarmup: true })
        }
      }
    })().finally(() => {
      this.warmupPromise = undefined
    })
    return abortable(this.warmupPromise, options.signal)
  }

  /** Close conversation sessions while retaining the process and discovery/quota caches. */
  async resetConversations(): Promise<void> {
    if (this.lifecycle !== 'active' || this.shutdown.signal.aborted) return
    this.processIdleMs = 0
    this.clearResumableSessions()
    const conversations = [...this.conversations.values()]
    for (const conv of conversations)
      this.dropTurn(conv, 'The Pi session changed.')
    await Promise.all(
      conversations.map(async (conv) => {
        let release: () => void
        try {
          release = await this.mutex.acquire(conv.key, this.shutdown.signal)
        } catch (error) {
          if (this.lifecycle !== 'active' || this.shutdown.signal.aborted)
            return
          throw error
        }
        try {
          this.dropResumableSession(conv.key)
          if (
            this.lifecycle !== 'active' ||
            this.shutdown.signal.aborted ||
            this.conversations.get(conv.key) !== conv
          )
            return
          await this.resetSession(conv)
          this.conversations.delete(conv.key)
        } finally {
          release()
        }
      }),
    )
  }

  /** Stop every session, the process, and the bridge. */
  dispose(): Promise<void> {
    if (this.disposal !== undefined) return this.disposal
    this.lifecycle = 'disposing'
    this.shutdown.abort(
      new LlmError('Antigravity provider was disposed', 'TRANSPORT'),
    )
    this.stopSweeper()
    this.clearResumableSessions()
    for (const conv of this.conversations.values()) {
      conv.turn?.abandon('The harness provider was unloaded.')
      this.clearSession(conv)
    }
    this.conversations.clear()
    this.tenants.clear()
    this.process?.stop()
    this.process = undefined
    this.processFingerprint = undefined
    this.disposal = (async () => {
      // Preflight waits are cancellable; binding must finish before closing its listener.
      await this.starting?.catch(() => undefined)
      await this.warmupPromise?.catch(() => undefined)
      await this.bridge.close()
      this.state = 'idle'
      this.lifecycle = 'disposed'
    })()
    return this.disposal
  }

  private assertActive(): void {
    if (this.lifecycle !== 'active') throw this.shutdown.signal.reason
  }

  /** A captured owner remains usable only while every enclosing owner is current. */
  private owns(proc: AcpProcess, conv?: Conversation, sessionId?: string): boolean {
    return this.lifecycle === 'active' && this.process === proc && proc.alive &&
      (conv === undefined || (
        this.conversations.get(conv.key) === conv &&
        (sessionId === undefined || (conv.session?.process === proc && conv.session.sessionId === sessionId))
      ))
  }

  private assertOwner(proc: AcpProcess, conv?: Conversation, sessionId?: string): void {
    this.assertActive()
    if (!this.owns(proc, conv, sessionId))
      throw new LlmError('Conversation ownership changed', 'TRANSPORT')
  }

  /**
   * Stream one Pi model step.
   * @param options - the model request.
   * @yields stream chunks.
   */
  async *stream(options: GenerateOptions): AsyncGenerator<StreamChunk> {
    if (options.signal?.aborted === true) {
      if (options.sessionId !== undefined)
        this.settleConversation(options.sessionId)
      yield {
        type: 'finish',
        reason: {
          kind: 'aborted',
          failure: { message: 'Request aborted', code: 'ABORTED' },
        },
      }
      return
    }
    this.activeStreams++
    this.processIdleMs = 0
    try {
      const proc = await this.ensureReady()
      const key = options.sessionId ?? `anon-${randomBytes(6).toString('hex')}`
      const release = await this.mutex.acquire(key, this.shutdown.signal)
      let conv: Conversation | undefined
      try {
        this.assertActive()
        conv = await this.acquireConversation(key)
        this.assertOwner(proc, conv)
        conv.lastUsedMs = this.monotonicNow()
        conv.idleMs = 0
        const split = splitSystem(options)
        const tools = toBridgeTools(options.tools)
        conv.toolNames = new Set(tools.map((t) => t.name))
        const requestedEffort =
          asEffort(options.reasoningEffort) ?? this.host.config.defaultEffort

        if (options.signal?.aborted) {
          this.dropTurn(conv, 'The harness cancelled this request.')
          yield {
            type: 'finish',
            reason: {
              kind: 'aborted',
              failure: { message: 'Request aborted', code: 'ABORTED' },
            },
          }
          return
        }
        if (conv.turn !== undefined && conv.turn.pendingCallCount > 0) {
          // Resuming a parked turn is only valid while the request still starts
          // with the exact history and model/effort selection this ACP session
          // already owns. A compaction checkpoint, pruned/rewritten prefix, or
          // model/effort change means the live session is stale, so abandon the
          // turn and let plan() rebuild from Pi's authoritative history.
          const live = conv.session
          const resumedEffort = clampEffortToOptions(
            live?.configOptions ?? [],
            this.effectiveEffort(options.model, requestedEffort),
          )
          if (
            live === undefined ||
            !this.historyPrefixIntact(conv, split.system, split.messages) ||
            live.model !== options.model ||
            live.effort !== resumedEffort
          ) {
            this.dropTurn(
              conv,
              'The conversation history or model selection changed; rebuilding the session from the harness history.',
            )
          } else {
            // Tool waiters can abort in their result microtask; hand off the exact turn synchronously.
            const resumed = this.deliverResults(
              conv,
              split.messages,
              proc,
              tools,
            )
            this.assertActive()
            if (resumed !== undefined) {
              conv.knownIds = messageIds(split.messages)
              yield* this.pump(conv, resumed, proc, options, resumedEffort)
              return
            }
            this.dropTurn(
              conv,
              'The conversation history changed; the harness restarted this turn.',
            )
          }
        } else if (conv.turn !== undefined) {
          this.dropTurn(conv, 'Superseded by a newer request.')
        }

        let plan: PromptPlan | undefined
        let supplementalTools: readonly BridgeTool[] = []
        if (conv.session === undefined) {
          const resumable = this.resumableSessions.get(conv.key)
          if (resumable !== undefined) {
            this.resumableSessions.delete(conv.key)
            const resumeInput = this.deltaInput(
              resumable,
              split.system,
              split.messages,
            )
            if (resumeInput === undefined) {
              // History or system prompt diverged while dormant: discard persisted session DB.
              removeSessionArtifacts(this.home, resumable.sessionId)
            } else {
              const resumedTools = await this.resumeSession(
                conv,
                resumable,
                tools,
                proc,
              )
              if (resumedTools !== undefined) {
                supplementalTools = resumedTools
                plan = { rebuild: false, history: [], input: resumeInput }
              }
            }
          }
        }
        if (plan === undefined) {
          plan = this.plan(conv, split.system, split.messages)
          if (plan.rebuild) await this.resetSession(conv)
          this.assertOwner(proc, conv)
          if (conv.session === undefined) {
            conv.systemHash = digest(split.system)
            supplementalTools = await this.openSession(conv, tools, proc)
          }
        }
        const session = conv.session
        if (session === undefined)
          throw new LlmError('Conversation ownership changed', 'TRANSPORT')
        this.assertOwner(proc, conv, session.sessionId)
        const effort = await this.select(
          conv,
          proc,
          options.model,
          this.effectiveEffort(options.model, requestedEffort),
        )
        this.assertOwner(proc, conv, session.sessionId)
        let blocks: AcpPromptBlock[]
        let preludes: AcpPromptBlock[][] = []
        if (plan.rebuild) {
          const prompts = openingPrompts(plan.history, plan.input, {
            system: split.system,
            supplementalTools,
          })
          blocks = prompts[prompts.length - 1] as AcpPromptBlock[]
          preludes = prompts.slice(0, -1)
        } else {
          blocks = inputPrompt(plan.input)
          const toolDelta = consumeToolDelta(session, tools)
          if (toolDelta.length > 0)
            blocks.unshift({ type: 'text', text: `${toolDelta}\n\n` })
          if (supplementalTools.length > 0) {
            const toolInstructions = renderSessionInstructions(
              '',
              supplementalTools,
            )
            if (toolInstructions.length > 0) {
              if (
                Buffer.byteLength(toolInstructions, 'utf8') +
                  promptTextBytes(blocks) >
                PRELUDE_CHUNK_BYTES
              ) {
                preludes = instructionPreludes(toolInstructions)
              } else {
                blocks.unshift({ type: 'text', text: toolInstructions })
              }
            }
          }
        }
        for (const prelude of preludes) {
          if (options.signal?.aborted) break
          await this.runPrelude(conv, proc, prelude, options.signal)
        }
        // A session holding instructions without its history/input must be rebuilt.
        if (
          preludes.length > 0 &&
          options.signal?.aborted &&
          this.owns(proc, conv, session.sessionId)
        )
          conv.needsRebuild = true
        if (options.signal?.aborted) {
          this.dropTurn(conv, 'The harness cancelled this request.')
          yield {
            type: 'finish',
            reason: {
              kind: 'aborted',
              failure: { message: 'Request aborted', code: 'ABORTED' },
            },
          }
          return
        }
        conv.knownIds = messageIds(split.messages)
        // A new turn starts with an empty reported-identity space: ids from past
        // turns must never back a fresh permission request.
        session.reportedToolCalls.clear()
        const turn = (conv.turn = new AcpTurn(
          randomBytes(6).toString('hex'),
          this.monotonicNow,
        ))
        this.startPrompt(conv, turn, proc, blocks)
        yield* this.pump(conv, turn, proc, options, effort)
      } finally {
        try {
          if (conv !== undefined) {
            conv.inUse = false
            await this.afterStep(conv)
          }
        } finally {
          release()
        }
      }
    } finally {
      this.activeStreams--
      this.processIdleMs = 0
    }
  }

  /**
   * Acquire one conversation under the capacity gate. When every slot is busy,
   * the oldest idle session is evicted first; if the cap is still reached, the
   * request is rejected immediately instead of queueing, because a waiting
   * subagent and its parent share the same provider route and would deadlock.
   */
  private async acquireConversation(key: string): Promise<Conversation> {
    this.assertActive()
    const existing = this.conversations.get(key)
    if (existing !== undefined) {
      existing.inUse = true
      existing.lastUsedMs = this.monotonicNow()
      existing.idleMs = 0
      return existing
    }
    const unlock = await this.capacityMutex.acquire(
      'capacity',
      this.shutdown.signal,
    )
    try {
      this.assertActive()
      const again = this.conversations.get(key)
      if (again !== undefined) {
        again.inUse = true
        again.lastUsedMs = this.monotonicNow()
        again.idleMs = 0
        return again
      }
      const max = Math.max(1, this.host.config.maxLiveSessions)
      if (this.conversations.size >= max) {
        const idle = [...this.conversations.values()]
          .filter((c) => c.turn === undefined && !c.inUse)
          .sort((a, b) => a.lastUsedMs - b.lastUsedMs)
        while (this.conversations.size >= max && idle.length > 0) {
          const victim = idle.shift() as Conversation
          this.conversations.delete(victim.key)
          await this.resetSession(victim)
          this.assertActive()
        }
      }
      if (this.conversations.size >= max) {
        throw new LlmError(
          `CAPACITY_EXCEEDED: maxLiveSessions (${max}) reached`,
          'RATE_LIMIT',
        )
      }
      const conv = this.createConversation(key)
      conv.inUse = true
      return conv
    } finally {
      unlock()
    }
  }

  private createConversation(key: string): Conversation {
    const conv: Conversation = {
      key,
      session: undefined,
      systemHash: undefined,
      toolNames: new Set(),
      inUse: false,
      knownIds: undefined,
      issuedIds: new Set(),
      turn: undefined,
      needsRebuild: false,
      lastUsedMs: this.monotonicNow(),
      idleMs: 0,
    }
    this.conversations.set(key, conv)
    return conv
  }

  private async start(): Promise<AcpProcess> {
    this.state = 'starting'
    let proc: AcpProcess | undefined
    try {
      const preflight = await abortable(this.runPreflight(), this.shutdown.signal)
      this.assertActive()
      await this.bridge.start()
      this.assertActive()
      const argv = [
        preflight.binary,
        'acp',
        '--gemini-dir',
        preflight.home,
        '--app-data-dir',
        'agy',
        '--agent',
        BRIDGE_AGENT,
        '--process-per-session',
        '--disable-telemetry',
        '--log-file',
        preflight.logFile,
      ]
      proc = new AcpProcess({
        argv,
        cwd: preflight.workspace,
        spawn: this.host.spawnAcp,
        clientName: 'pi-agy-acp',
        clientVersion: VERSION,
        log: (message) => this.host.log.warn(message),
      })
      this.process = proc
      this.processFingerprint =
        this.preflightFingerprint ?? binaryFingerprint(preflight.binary)
      const started = proc
      proc.onExit((error) => this.onProcessExit(started, error))
      const init = await proc.start(120_000)
      this.assertOwner(proc)
      const agentVersion = init?.agentInfo?.version
      if (typeof agentVersion === 'string' && agentVersion.trim().length > 0) {
        assertSupportedAgyVersion(agentVersion, preflight.binary)
      }
      if (
        this.catalog.observeImageSupport(
          init?.agentCapabilities?.promptCapabilities?.image,
        )
      ) {
        this.host.onModelsChanged()
      }
      this.state = 'ready'
      this.lastError = undefined
      return proc
    } catch (error) {
      proc?.stop()
      if (this.process === proc) {
        this.process = undefined
        this.processFingerprint = undefined
      }
      if (this.lifecycle !== 'active') throw this.shutdown.signal.reason
      await this.bridge.close()
      this.assertActive()
      this.stopSweeper()
      this.state = 'error'
      this.lastError = error instanceof Error ? error.message : String(error)
      throw mapError(error)
    }
  }

  private runPreflight(): Promise<PreflightResult> {
    this.reconcileBinaryFingerprint()
    const warn = (message: string) => this.host.log.warn(message)
    if (this.preflight !== undefined) {
      // Preserve retained session DBs across idle front restarts when dormant sessions exist.
      prepareHome(this.home, undefined, undefined, warn, {
        cleanArtifacts: this.resumableSessions.size === 0,
      })
      return Promise.resolve(this.preflight)
    }
    this.preflightPromise ??= (async () => {
      const config = this.host.config
      const binary = resolveAgyBinary(config.command)
      this.reconcileBinaryFingerprint(binary)
      const version = await readVersion(binary, this.host.runCommand)
      this.assertActive()
      assertSupportedAgyVersion(version, binary)
      const workspace = prepareHome(this.home, undefined, undefined, warn, {
        cleanArtifacts: true,
      })
      const result: PreflightResult = {
        binary,
        version,
        home: this.home,
        workspace,
        logFile: join(this.home, 'acp.log'),
      }
      this.preflight = result
      this.preflightFingerprint = binaryFingerprint(binary)
      return result
    })().finally(() => {
      this.preflightPromise = undefined
    })
    return this.preflightPromise
  }

  private onProcessExit(proc: AcpProcess, error: Error): void {
    const current = this.process === proc
    if (current) {
      this.stopSweeper()
      this.process = undefined
      this.processFingerprint = undefined
      this.processIdleMs = 0
      if (this.starting === undefined) void this.bridge.close()
    }
    if (current && this.lifecycle === 'active') {
      this.state = 'error'
      this.lastError = error.message
      this.host.log.warn(`runtime: ${error.message}`)
    }
    for (const conv of this.conversations.values()) {
      if (conv.session?.process !== proc) continue
      conv.turn?.fail(new LlmError(
        `Antigravity ACP process exited: ${error.message}`,
        'TRANSPORT',
      ))
      conv.turn = undefined
      this.clearSession(conv)
      conv.needsRebuild = true
    }
  }

  private openSession(
    conv: Conversation,
    tools: readonly BridgeTool[],
    proc: AcpProcess,
  ): Promise<readonly BridgeTool[]> {
    return this.establishSession(conv, tools, proc)
  }

  private async resumeSession(
    conv: Conversation,
    resumable: ResumableSession,
    tools: readonly BridgeTool[],
    proc: AcpProcess,
  ): Promise<readonly BridgeTool[] | undefined> {
    try {
      return await this.establishSession(conv, tools, proc, resumable)
    } catch (error) {
      if (error instanceof JsonRpcRemoteError && this.owns(proc, conv)) {
        this.host.log.warn(
          `runtime: session/resume failed for ${resumable.sessionId} (${error.message}); falling back to session/new`,
        )
        this.clearSession(conv)
        removeSessionArtifacts(this.home, resumable.sessionId)
        return undefined
      }
      throw mapError(error)
    }
  }

  private async establishSession(
    conv: Conversation,
    tools: readonly BridgeTool[],
    proc: AcpProcess,
    resumable?: ResumableSession,
  ): Promise<readonly BridgeTool[]> {
    this.assertOwner(proc, conv)
    try {
      syncOAuthToken(this.home)
    } catch (error) {
      this.host.log.warn(
        `runtime: OAuth token sync skipped: ${error instanceof Error ? error.message : String(error)}`,
      )
    }
    this.clearSession(conv)
    const compacted = tools.map(compactBridgeTool)
    const supplementalTools = tools.filter(
      (raw, index) => compacted[index] !== raw,
    )
    const advertisedToolDigests = new Map(tools.map((t) => [t.name, digest(t)]))
    const tenantKey = randomBytes(16).toString('hex')
    const tenantSecret = randomBytes(24).toString('hex')
    const mcpServers = [
      {
        type: 'http',
        name: MCP_SERVER_NAME,
        url: `${this.bridge.url}/${tenantKey}`,
        headers: [{ name: 'Authorization', value: `Bearer ${tenantSecret}` }],
      },
    ]
    this.tenants.set(tenantKey, {
      conv,
      secret: tenantSecret,
      advertisedTools: compacted,
    })
    const params: Record<string, unknown> = {
      ...(resumable !== undefined ? { sessionId: resumable.sessionId } : {}),
      cwd: this.preflight?.workspace ?? this.home,
      mcpServers,
      _meta: {
        antigravity: {
          systemPrompt: {
            append: bridgeSystemPrompt(),
          },
        },
      },
    }
    const listener = {
      onUpdate: (update: AcpSessionUpdate) => {
        const session = conv.session
        if (
          !this.owns(proc, conv) ||
          session === undefined ||
          session.tenantKey !== tenantKey
        )
          return
        if (
          update.sessionUpdate === 'config_option_update' &&
          Array.isArray(update.configOptions)
        ) {
          session.configOptions = update.configOptions
          if (this.catalog.observe(update.configOptions))
            this.host.onModelsChanged()
        }
        if (recordReportedToolCall(session, update) === 'conflict') {
          this.host.log.warn(
            `runtime: agent reported conflicting identity for tool call ${String(update.toolCallId)}`,
          )
        }
        conv.turn?.onUpdate(update)
        if (update.sessionUpdate === 'usage_update') {
          const hasCachedContextWindow =
            session.model !== undefined &&
            this.catalog.contextWindowFor(session.model) !== undefined
          const hasPositiveUsed =
            typeof update.used === 'number' &&
            Number.isFinite(update.used) &&
            update.used > 0
          if (!(hasCachedContextWindow && hasPositiveUsed)) {
            this.harvestSessionTurnData(
              conv,
              session.sessionId,
              session.model,
              session.metaFloorIdx,
              {
                turn: conv.turn,
                ifChangedSince: session.lastDbStamp,
              },
            )
          }
        }
      },
      onPermission: (request: AcpPermissionRequest) =>
        this.owns(proc, conv) && conv.session?.tenantKey === tenantKey
          ? this.answerPermission(conv, request)
          : ({ outcome: 'cancelled' } as const),
    }
    try {
      const result =
        resumable !== undefined
          ? await proc.resumeSession(params, listener, 120_000)
          : await proc.newSession(params, listener, 120_000)
      // A buffered session reply can resolve after its process has exited.
      if (!this.owns(proc, conv)) {
        this.tenants.delete(tenantKey)
        this.bridge.forgetTenant(tenantKey)
        await this.closeAndCleanSession(proc, result.sessionId)
        this.assertActive()
        throw new LlmError('Conversation ownership changed', 'TRANSPORT')
      }
      conv.session = {
        sessionId: result.sessionId,
        process: proc,
        tenantKey,
        configOptions: result.configOptions ?? [],
        advertisedToolDigests,
        knownTools: new Map(advertisedToolDigests),
        reportedToolCalls: new Map(),
        model: undefined,
        effort: undefined,
        metaFloorIdx: 0,
        lastDbStamp: undefined,
      }
      conv.needsRebuild = false
      if (resumable !== undefined) {
        conv.systemHash = resumable.systemHash
        conv.knownIds = [...resumable.knownIds]
        conv.issuedIds = new Set(resumable.issuedIds)
      } else {
        conv.issuedIds.clear()
      }
      if (
        this.catalog.observe(
          result.configOptions,
          result.models?.availableModels,
          result._meta?.antigravity?.tier,
        )
      )
        this.host.onModelsChanged()
      return supplementalTools
    } catch (error) {
      this.tenants.delete(tenantKey)
      this.bridge.forgetTenant(tenantKey)
      this.clearSession(conv)
      if (resumable !== undefined) throw error
      throw mapError(error)
    }
  }

  /** Constant-time check of one tenant's current bearer credential. */
  private authorizeTenant(
    tenantKey: string | undefined,
    bearerToken: string | undefined,
  ): boolean {
    if (tenantKey === undefined || bearerToken === undefined) return false
    const secret = this.tenants.get(tenantKey)?.secret
    if (secret === undefined) return false
    const left = Buffer.from(bearerToken, 'utf8')
    const right = Buffer.from(secret, 'utf8')
    if (left.length !== right.length) {
      timingSafeEqual(left, left)
      return false
    }
    return timingSafeEqual(left, right)
  }

  /**
   * Decide one `session/request_permission` from structured host-reported
   * metadata only. `title` and `rawInput` are never matched against tool
   * names: a native tool whose payload merely contains `mcp_pi_…` or a
   * spoofed title must not unlock the bridge.
   */
  private answerPermission(
    conv: Conversation,
    request: AcpPermissionRequest,
  ): AcpPermissionOutcome {
    const pick = (kind: string): AcpPermissionOutcome | undefined => {
      if (!Array.isArray(request.options)) return undefined
      const option = request.options.find(
        (o) =>
          isRecord(o) &&
          o.kind === kind &&
          typeof o.optionId === 'string',
      )
      return option === undefined
        ? undefined
        : { outcome: 'selected', optionId: option.optionId }
    }
    const reject = (reason: string): AcpPermissionOutcome => {
      this.host.log.warn(
        `runtime: refused permission request (${reason}): ${request.toolCall?.title || request.toolCall?.name || 'unknown'}`,
      )
      return pick('reject_once') ?? { outcome: 'cancelled' }
    }
    const session = conv.session
    if (session === undefined || request.sessionId !== session.sessionId)
      return reject('session mismatch')
    if (conv.turn === undefined || !conv.turn.isActive)
      return reject('no live turn')
    const toolCallId = request.toolCall?.toolCallId
    if (typeof toolCallId !== 'string' || toolCallId.length === 0)
      return reject('missing toolCallId')
    const reported = session.reportedToolCalls.get(toolCallId)
    const claimed = structuredToolMeta(request.toolCall)
    if (claimed.conflict === true) {
      return reject('conflicting tool metadata in permission request')
    }
    if (reported === undefined) {
      // Nothing the agent reported in `session/update` backs this call: its own
      // in-request metadata is untrusted (stale or cross-session toolCallId).
      if (claimed.serverName !== undefined || claimed.toolName !== undefined) {
        return reject(`tool call ${toolCallId} was never reported by the agent`)
      }
      // The only identity-less exception is the agent's MCP loading probe
      // (no tool name, no input), and it must be bound to explicit evidence:
      // this tenant itself completed the MCP handshake with its bearer secret.
      // Even then the probe is never granted `allow_always`.
      if (
        request.toolCall?.kind === 'other' &&
        isEmptyInput(request.toolCall.rawInput)
      ) {
        if (!this.bridge.hasHandshake(session.tenantKey)) {
          return reject('identity-less probe without a completed MCP handshake')
        }
        return pick('allow_once') ?? { outcome: 'cancelled' }
      }
      return reject('missing structured tool metadata')
    }
    if (reported.conflict === true) {
      return reject(
        `reported identity of tool call ${toolCallId} conflicts across agent updates`,
      )
    }
    if (
      claimed.serverName !== undefined &&
      claimed.serverName !== reported.serverName
    )
      return reject('MCP server name conflict')
    if (
      claimed.toolName !== undefined &&
      claimed.toolName !== reported.toolName
    )
      return reject('tool name conflict')
    if (reported.serverName !== MCP_SERVER_NAME)
      return reject(`unknown MCP server ${reported.serverName ?? '(none)'}`)
    const isAllowedTool =
      reported.toolName !== undefined &&
      (session.advertisedToolDigests.has(reported.toolName) ||
        reported.toolName === AWAIT_TOOL_NAME ||
        reported.toolName === CALL_TOOL_NAME)
    if (!isAllowedTool) {
      return reject(
        `tool is not offered to this session: ${reported.toolName ?? '(none)'}`,
      )
    }
    return pick('allow_once') ?? { outcome: 'cancelled' }
  }

  private async select(
    conv: Conversation,
    proc: AcpProcess,
    model: string,
    effort: Effort,
  ): Promise<Effort> {
    const session = conv.session
    if (session === undefined)
      throw new LlmError('Conversation ownership changed', 'TRANSPORT')
    const { sessionId } = session
    this.assertOwner(proc, conv, sessionId)
    const modelOption = findConfigOption(session.configOptions, 'model')
    const modelValues =
      modelOption?.options !== undefined
        ? flattenConfigOptions(modelOption.options)
        : undefined
    if (
      modelValues !== undefined &&
      !modelValues.some((o) => o.value === model)
    ) {
      throw new LlmError(
        `Antigravity does not offer model "${model}" to this account; available: ${modelValues.map((o) => o.value).join(', ')}`,
        'UNKNOWN_MODEL',
      )
    }
    const previousModel = session.model
    const previousFloor = session.metaFloorIdx
    if (previousModel !== undefined && previousModel !== model) {
      this.harvestSessionTurnData(conv, sessionId, previousModel, previousFloor)
      session.metaFloorIdx = null
      session.lastDbStamp = undefined
    }
    if (session.model !== model && modelOption?.currentValue !== model) {
      await this.applyConfigOption(
        conv,
        proc,
        session,
        modelOption?.id ?? 'model',
        model,
      )
    }
    if (previousModel !== undefined && previousModel !== model) {
      const cursors = readSessionCursors(this.home, sessionId)
      session.metaFloorIdx =
        previousFloor === null || cursors === null
          ? null
          : Math.max(previousFloor, cursors.nextMetaIdx)
      session.lastDbStamp = undefined
    }
    session.model = model
    const levelOption = findConfigOption(session.configOptions, 'thought_level')
    const offeredEfforts = offeredEffortsFrom(levelOption)
    const targetEffort = clampEffortToOptions(session.configOptions, effort)
    // Fixed-variant families (GPT-OSS) and single-variant orchestrators reject
    // thought_level writes, so only selectable families with offered levels write it.
    if (
      this.catalog.supportsEffortSelection(model) &&
      levelOption !== undefined &&
      (offeredEfforts === undefined || offeredEfforts.length > 0) &&
      session.effort !== targetEffort &&
      levelOption.currentValue !== targetEffort
    ) {
      await this.applyConfigOption(
        conv,
        proc,
        session,
        levelOption.id,
        targetEffort,
      )
    }
    session.effort = targetEffort
    return targetEffort
  }

  private async applyConfigOption(
    conv: Conversation,
    proc: AcpProcess,
    session: LiveSession,
    optionId: string,
    value: string,
  ): Promise<void> {
    const { sessionId } = session
    const configOptions = await proc
      .setConfigOption(sessionId, optionId, value)
      .catch((error: unknown) => {
        if (
          error instanceof JsonRpcRemoteError &&
          error.rpc.code === -32002 &&
          this.owns(proc, conv, sessionId)
        ) {
          conv.needsRebuild = true
        }
        throw mapError(error)
      })
    this.assertOwner(proc, conv, sessionId)
    session.configOptions = configOptions
    if (this.catalog.observe(configOptions)) {
      this.host.onModelsChanged()
    }
  }

  private plan(
    conv: Conversation,
    system: string,
    messages: readonly RequestMessage[],
  ): PromptPlan {
    if (conv.session !== undefined && !conv.needsRebuild) {
      const input = this.deltaInput(conv, system, messages)
      if (input !== undefined) {
        return { rebuild: false, history: [], input }
      }
    }
    let cut = messages.length
    while (cut > 0) {
      const role = messages[cut - 1]?.role
      if (role !== 'user' && role !== 'system') break
      cut--
    }
    return {
      rebuild: true,
      history: messages.slice(0, cut),
      input: messages.slice(cut),
    }
  }

  /**
   * Compute incremental user/system input after a session's known prefix and
   * own assistant/tool messages, or `undefined` if the history diverged.
   */
  private deltaInput(
    state: {
      systemHash: string | undefined
      knownIds: readonly string[] | undefined
      issuedIds: ReadonlySet<string>
    },
    system: string,
    messages: readonly RequestMessage[],
  ): readonly RequestMessage[] | undefined {
    if (!this.historyPrefixIntact(state, system, messages)) return undefined
    const known = state.knownIds as readonly string[]
    let rest = messages.slice(known.length)
    let skip = 0
    while (
      skip < rest.length &&
      this.isOwn(state.issuedIds, rest[skip] as RequestMessage)
    )
      skip++
    rest = rest.slice(skip)
    if (
      rest.length > 0 &&
      rest.every((m) => m.role === 'user' || m.role === 'system')
    ) {
      return rest
    }
    return undefined
  }

  /**
   * Whether the live ACP session's context is still an exact prefix of the
   * request: the same system prompt and the same message ids in the same order.
   * A compaction checkpoint, a pruned/rewritten prefix, or a replaced system
   * prompt all make the session stale and force a rebuild.
   * @param state - conversation or dormant session owning the prefix metadata.
   * @param system - current Pi system prompt.
   * @param messages - full request history after leading system messages.
   * @returns true when only new messages were appended.
   */
  private historyPrefixIntact(
    state: {
      systemHash: string | undefined
      knownIds: readonly string[] | undefined
    },
    system: string,
    messages: readonly RequestMessage[],
  ): boolean {
    // plan() has always required the same system digest for reuse; a changed
    // digest is a genuinely new prompt, while mid-conversation updates travel
    // as `system` messages inside `messages` (systemPromptUpdate: 'in-history').
    if (state.knownIds === undefined || state.systemHash !== digest(system))
      return false
    const known = state.knownIds
    return (
      known.length <= messages.length &&
      known.every((id, index) => messages[index]?.id === id)
    )
  }

  private isOwn(
    issuedIds: ReadonlySet<string>,
    message: RequestMessage,
  ): boolean {
    if (message.role === 'assistant')
      return (
        message.source.kind === 'model' &&
        message.source.provider === this.host.config.provider
      )
    if (message.role === 'tool') return issuedIds.has(message.toolCallId)
    return false
  }

  private parkResumableSession(key: string, entry: ResumableSession): void {
    this.dropResumableSession(key)
    this.resumableSessions.set(key, entry)
    const maxResumable = Math.max(1, this.host.config.maxLiveSessions) * 2
    while (this.resumableSessions.size > maxResumable) {
      const oldestKey = this.resumableSessions.keys().next().value
      if (oldestKey === undefined) break
      this.dropResumableSession(oldestKey)
    }
  }

  private dropResumableSession(key: string): void {
    const existing = this.resumableSessions.get(key)
    if (existing === undefined) return
    this.resumableSessions.delete(key)
    removeSessionArtifacts(this.home, existing.sessionId)
  }

  private clearResumableSessions(): void {
    for (const entry of this.resumableSessions.values()) {
      removeSessionArtifacts(this.home, entry.sessionId)
    }
    this.resumableSessions.clear()
  }

  private async closeAndCleanSession(
    proc: AcpProcess,
    sessionId: string,
  ): Promise<void> {
    try {
      await proc.closeSession(sessionId)
    } finally {
      removeSessionArtifacts(this.home, sessionId)
    }
  }

  private async evictIdleSession(
    conv: Conversation,
    ttl: number,
  ): Promise<void> {
    let release: () => void
    try {
      release = await this.mutex.acquire(conv.key, this.shutdown.signal)
    } catch (error) {
      if (this.lifecycle !== 'active' || this.shutdown.signal.aborted) return
      throw error
    }
    try {
      if (
        this.lifecycle !== 'active' ||
        this.shutdown.signal.aborted ||
        this.conversations.get(conv.key) !== conv ||
        !this.isIdle(conv) ||
        conv.idleMs <= ttl
      ) {
        return
      }
      conv.inUse = true
      try {
        const session = conv.session
        if (session !== undefined) {
          this.harvestSessionTurnData(
            conv,
            session.sessionId,
            session.model,
            session.metaFloorIdx,
            { ifChangedSince: session.lastDbStamp },
          )
        }
        const canPark =
          session !== undefined &&
          conv.systemHash !== undefined &&
          !conv.needsRebuild &&
          conv.knownIds !== undefined &&
          !conv.key.startsWith('anon-')
        if (!canPark) {
          await this.resetSession(conv)
          if (this.conversations.get(conv.key) === conv)
            this.conversations.delete(conv.key)
          return
        }
        const { sessionId, process: proc } = session
        const resumable: ResumableSession = {
          sessionId,
          systemHash: conv.systemHash as string,
          knownIds: [...(conv.knownIds as string[])],
          issuedIds: new Set(conv.issuedIds),
        }
        this.clearSession(conv)
        conv.knownIds = undefined
        conv.needsRebuild = false
        try {
          await proc.closeSession(sessionId)
        } catch (error) {
          removeSessionArtifacts(this.home, sessionId)
          throw error
        } finally {
          if (this.conversations.get(conv.key) === conv)
            this.conversations.delete(conv.key)
        }
        if (this.lifecycle === 'active' && !this.shutdown.signal.aborted) {
          this.parkResumableSession(conv.key, resumable)
        } else {
          removeSessionArtifacts(this.home, sessionId)
        }
      } finally {
        conv.inUse = false
      }
    } finally {
      release()
    }
  }

  private async resetSession(conv: Conversation): Promise<void> {
    this.dropResumableSession(conv.key)
    const session = conv.session
    let closing: Promise<void> | undefined
    if (session !== undefined) {
      this.harvestSessionTurnData(
        conv,
        session.sessionId,
        session.model,
        session.metaFloorIdx,
        { ifChangedSince: session.lastDbStamp },
      )
      closing = this.closeAndCleanSession(session.process, session.sessionId)
    }
    this.clearSession(conv)
    conv.knownIds = undefined
    conv.needsRebuild = false
    await closing
  }

  private clearSession(conv: Conversation): void {
    const session = conv.session
    conv.session = undefined
    if (session === undefined) return
    this.tenants.delete(session.tenantKey)
    this.bridge.forgetTenant(session.tenantKey)
  }

  /**
   * Deliver one prelude of session instructions before the live turn. No turn
   * is bound on `conv` while it runs, so streamed chunks are dropped and tool
   * calls/permissions are refused, while hidden SQLite API errors still surface.
   */
  private async runPrelude(
    conv: Conversation,
    proc: AcpProcess,
    blocks: AcpPromptBlock[],
    signal: AbortSignal | undefined,
  ): Promise<void> {
    const session = conv.session
    if (session === undefined)
      throw new LlmError('Conversation ownership changed', 'TRANSPORT')
    const { sessionId } = session
    this.assertOwner(proc, conv, sessionId)
    if (signal?.aborted) {
      conv.needsRebuild = true
      return
    }
    const cancel = () => proc.cancel(sessionId)
    signal?.addEventListener('abort', cancel, { once: true })
    try {
      const result = await this.runPromptSegment(
        conv,
        new AcpTurn(`prelude-${randomBytes(4).toString('hex')}`, this.monotonicNow),
        proc,
        sessionId,
        session.model,
        session.metaFloorIdx,
        blocks,
      )
      if (
        (result.stopReason === 'cancelled' || signal?.aborted) &&
        this.owns(proc, conv, sessionId)
      ) {
        conv.needsRebuild = true
      }
    } catch (error) {
      if (this.owns(proc, conv, sessionId)) conv.needsRebuild = true
      throw mapError(error)
    } finally {
      signal?.removeEventListener('abort', cancel)
    }
    this.assertOwner(proc, conv, sessionId)
  }

  private startPrompt(
    conv: Conversation,
    turn: AcpTurn,
    proc: AcpProcess,
    blocks: AcpPromptBlock[],
  ): void {
    // AcpProcess.prompt's link() can throw before returning a promise (buffered reply + exit).
    // Queue that failure too, so every allocated turn reaches the pump's cleanup owner.
    try {
      const session = conv.session
      if (session === undefined)
        throw new LlmError('Conversation ownership changed', 'TRANSPORT')
      this.assertOwner(proc, conv, session.sessionId)
      turn.bindPrompt(
        this.runPromptSegment(
          conv,
          turn,
          proc,
          session.sessionId,
          session.model,
          session.metaFloorIdx,
          blocks,
        ),
        { mapError },
      )
    } catch (error) {
      turn.fail(mapError(error))
    }
  }

  private async *pump(
    conv: Conversation,
    turn: AcpTurn,
    proc: AcpProcess,
    options: GenerateOptions,
    effort: Effort,
  ): AsyncGenerator<StreamChunk> {
    const sessionId = conv.session?.sessionId
    const metaFloorIdx = conv.session?.metaFloorIdx ?? null
    let finishKind: string | undefined
    let drained = false
    const cancel = () => {
      if (conv.turn === turn)
        this.dropTurn(conv, 'The harness cancelled this request.')
    }
    // Pi 1.5.2 pi-agent-core/dist/agent-loop.js shares this signal with tool execution.
    turn.releaseSignal?.()
    turn.releaseSignal = undefined
    if (options.signal !== undefined) {
      const signal = options.signal
      signal.addEventListener('abort', cancel, { once: true })
      turn.releaseSignal = () => {
        signal.removeEventListener('abort', cancel)
      }
      if (signal.aborted) cancel()
    }
    const signal = options.signal === undefined
      ? turn.cancellation.signal
      : AbortSignal.any([options.signal, turn.cancellation.signal])
    const recordTurn = (
      outcome: NonNullable<RuntimeStatus['lastTurn']>['outcome'],
    ) => {
      this.lastTurn = {
        model: options.model,
        effort,
        steps: turn.toolSteps + turn.continuations + 1,
        usage: turn.usage,
        outcome,
        durationMs: Math.max(0, this.monotonicNow() - turn.startedAtMs),
        retryNotices: turn.retryNotices,
        at: new Date().toISOString(),
      }
    }
    try {
      for await (const emitted of pumpStep(
        turn,
        {
          parkSettleMs: this.host.config.parkSettleMs,
          maxContinuations: this.host.config.longDecodeContinuations,
          continuePrompt: () => {
            if (sessionId === undefined)
              return Promise.reject(
                new LlmError('Conversation ownership changed', 'TRANSPORT'),
              )
            return this.runPromptSegment(
              conv,
              turn,
              proc,
              sessionId,
              options.model,
              metaFloorIdx,
              [{ type: 'text', text: CONTINUE_PROMPT }],
            )
          },
          cancel: () => {
            if (conv.turn === turn && sessionId !== undefined)
              proc.cancel(sessionId)
          },
        },
        signal,
      )) {
        // for-await adds a microtask boundary after pumpStep's own emission guard.
        const chunk = turn.guard(emitted, signal) as StreamChunk
        if (chunk.type === 'block-end' && chunk.block.type === 'tool-call')
          conv.issuedIds.add(chunk.block.id)
        if (chunk.type === 'finish') {
          finishKind = chunk.reason.kind
          if (
            finishKind === 'aborted' ||
            (finishKind === 'tool-calls' &&
              this.catalog.contextWindowFor(options.model) === undefined)
          ) {
            this.harvestSessionTurnData(conv, sessionId, options.model, metaFloorIdx, {
              ifChangedSince: conv.session?.lastDbStamp,
            })
          }
        }
        yield chunk
        if (chunk.type === 'finish' && chunk.reason.kind === 'aborted') break
      }
      const interrupted = turn.guard(undefined, signal)
      if (interrupted !== undefined && finishKind !== 'aborted') {
        finishKind = 'aborted'
        this.harvestSessionTurnData(conv, sessionId, options.model, metaFloorIdx, {
          ifChangedSince: conv.session?.lastDbStamp,
        })
        yield interrupted
      }
      drained = true
    } catch (error) {
      finishKind = 'error'
      this.harvestSessionTurnData(conv, sessionId, options.model, metaFloorIdx, {
        ifChangedSince: conv.session?.lastDbStamp,
      })
      throw mapError(error)
    } finally {
      // Only a fully consumed tool handoff keeps the turn and its cancellation owner.
      if (!(drained && finishKind === 'tool-calls' && !signal.aborted && conv.turn === turn)) {
        recordTurn(
          finishKind === 'error' ? 'error' : signal.aborted ? 'aborted'
            : !drained ? 'error' : 'completed',
        )
        if (conv.turn === turn) {
          if (!drained || finishKind === 'aborted' || finishKind === 'error')
            this.dropTurn(conv, 'The harness ended this request.')
          else {
            turn.complete()
            conv.session?.reportedToolCalls.clear()
            conv.turn = undefined
          }
        }
        if (finishKind === 'aborted' || !drained) {
          let timer: ReturnType<typeof setTimeout> | undefined
          try {
            await Promise.race([
              turn.promptSettled,
              new Promise<void>((resolve) => {
                timer = setTimeout(resolve, 5_000)
              }),
            ])
          } finally {
            clearTimeout(timer)
          }
        }
      }
    }
  }

  private deliverResults(
    conv: Conversation,
    messages: readonly RequestMessage[],
    proc: AcpProcess,
    tools: readonly BridgeTool[],
  ): AcpTurn | undefined {
    const session = conv.session
    if (session === undefined)
      throw new LlmError('Conversation ownership changed', 'TRANSPORT')
    this.assertOwner(proc, conv, session.sessionId)
    const turn = conv.turn as AcpTurn
    const results = new Map<string, Extract<RequestMessage, { role: 'tool' }>>()
    let last = -1
    messages.forEach((message, index) => {
      if (
        message.role === 'tool' &&
        turn.isPendingCall(message.toolCallId)
      ) {
        results.set(message.toolCallId, message)
        last = Math.max(last, index)
      }
    })
    if (results.size !== turn.pendingCallCount) return undefined
    const extras = messages.slice(last + 1)
    if (extras.some((m) => m.role === 'assistant' || m.role === 'tool'))
      return undefined
    const extraText = extras.length > 0 ? renderTranscript(extras) : ''
    const toolDelta = consumeToolDelta(session, tools)
    const suffix = [toolDelta, extraText].filter(Boolean).join('\n\n')
    const bridgeResults = new Map<string, BridgeToolResult>()
    for (const [id, message] of results) {
      bridgeResults.set(
        id,
        this.toBridgeResult(message.content, message.isError === true),
      )
    }
    const delivery = turn.deliverToolResults(bridgeResults, suffix)
    if (!delivery.resumed) {
      // The agent ended its turn while the harness ran the tools: hand the results over as new input.
      const transcript = renderTranscript(
        delivery.pending.map((call) => results.get(call.id) as RequestMessage),
      )
      // The old turn is over: its reported identities do not carry into the continuation.
      turn.complete('The agent ended the tool-waiting prompt.')
      session.reportedToolCalls.clear()
      const next = (conv.turn = new AcpTurn(
        randomBytes(6).toString('hex'),
        this.monotonicNow,
      ))
      this.startPrompt(conv, next, proc, [
        {
          type: 'text',
          text: `${transcript}${delivery.suffix ? `\n\n${delivery.suffix}` : ''}\n\nContinue the task with these tool results.`,
        },
      ])
      return next
    }
    return turn
  }

  private toBridgeResult(
    content: readonly ContentBlock[],
    isError: boolean,
  ): BridgeToolResult {
    const items: BridgeContent[] = []
    for (const block of content) {
      if (block.type === 'text') {
        if (block.text.length > 0)
          items.push({ type: 'text', text: block.text })
      } else if (block.type === 'image') {
        items.push({
          type: 'image',
          data: block.data,
          mimeType: block.mimeType,
        })
      }
    }
    if (items.length === 0) items.push({ type: 'text', text: '(no output)' })
    return { content: items, ...(isError ? { isError: true } : {}) }
  }

  /** Release residual work for the Pi run that owns this conversation. */
  settleConversation(conversationKey: string): void {
    const conv = this.conversations.get(conversationKey)
    if (conv !== undefined) this.dropTurn(conv, 'The owning Pi run settled.')
  }

  private dropTurn(conv: Conversation, reason: string): void {
    const turn = conv.turn
    if (turn === undefined) return
    if (turn.isActive && conv.session !== undefined)
      conv.session.process.cancel(conv.session.sessionId)
    conv.turn = undefined
    turn.abandon(reason)
    conv.needsRebuild = true
    conv.session?.reportedToolCalls.clear()
  }

  /** A conversation is idle only when no turn is running and no session is opening. */
  private isIdle(conv: Conversation): boolean {
    return conv.turn === undefined && !conv.inUse
  }

  private async afterStep(conv: Conversation): Promise<void> {
    conv.lastUsedMs = this.monotonicNow()
    conv.idleMs = 0
    this.processIdleMs = 0
    const idle = this.isIdle(conv)
    if (idle && conv.key.startsWith('anon-')) {
      await this.resetSession(conv)
      this.conversations.delete(conv.key)
      return
    }
    // A failed opening leaves an unusable empty shell: release its capacity slot.
    if (
      idle &&
      conv.session === undefined &&
      this.conversations.get(conv.key) === conv
    ) {
      this.conversations.delete(conv.key)
    }
  }

  private listTools(tenantKey: string | undefined): BridgeTool[] {
    const binding =
      tenantKey === undefined ? undefined : this.tenants.get(tenantKey)
    if (binding === undefined) return []
    return [...binding.advertisedTools, AWAIT_TOOL, CALL_TOOL]
  }

  private async callTool(
    request: BridgeCallRequest,
  ): Promise<BridgeToolResult> {
    // Only the tenant mounted for this exact conversation may drive its tools;
    // a bare `acpSessionId` never grants routing on its own.
    const conv =
      request.tenantKey !== undefined
        ? this.tenants.get(request.tenantKey)?.conv
        : undefined
    if (conv === undefined)
      return toolError('No harness turn is waiting for this tool call.')
    const session = conv.session
    if (
      request.acpSessionId !== undefined &&
      (session === undefined || request.acpSessionId !== session.sessionId)
    )
      return toolError('Tenant session mismatch.')
    const turn = conv.turn
    if (turn === undefined || !turn.isActive)
      return toolError('No harness turn is waiting for this tool call.')
    const relayAfterMs =
      this.host.relayAfterMs ??
      this.host.config.relayAfterMs ??
      DEFAULT_CONFIG.relayAfterMs
    if (request.name === AWAIT_TOOL_NAME) {
      const callId =
        typeof request.arguments.call_id === 'string'
          ? request.arguments.call_id
          : ''
      return (
        turn.awaitRelayedCall(
          callId,
          relayAfterMs,
          request.signal,
          request.commit,
        ) ?? toolError(`Unknown harness call id ${callId}.`)
      )
    }
    let name = request.name
    let args = request.arguments
    if (name === CALL_TOOL_NAME) {
      const rawTarget =
        typeof request.arguments.name === 'string'
          ? request.arguments.name.trim()
          : ''
      name = rawTarget.startsWith(AGENT_TOOL_PREFIX)
        ? rawTarget.slice(AGENT_TOOL_PREFIX.length)
        : rawTarget
      const rawArgs = request.arguments.arguments
      args = isRecord(rawArgs) ? rawArgs : {}
    }
    if (!conv.toolNames.has(name))
      return toolError(`The harness has no tool named ${name}.`)
    return turn.invokeTool(
      name,
      args,
      relayAfterMs,
      request.signal,
      request.commit,
    )
  }

  private stopSweeper(): void {
    if (this.sweeper !== undefined) {
      clearInterval(this.sweeper)
      this.sweeper = undefined
    }
  }

  private hasLiveConversations(): boolean {
    for (const conv of this.conversations.values()) {
      if (conv.session !== undefined || !this.isIdle(conv)) return true
    }
    return false
  }

  private detachProcess(proc: AcpProcess): void {
    if (this.process !== proc) return
    this.stopSweeper()
    this.process = undefined
    this.processFingerprint = undefined
    this.processIdleMs = 0
    if (this.lifecycle === 'active') this.state = 'idle'
    proc.stop()
  }

  private async stopIdleProcess(
    proc: AcpProcess,
    options: { ignoreWarmup?: boolean } = {},
  ): Promise<void> {
    if (
      this.process !== proc ||
      this.lifecycle !== 'active' ||
      this.starting !== undefined ||
      this.activeStreams > 0 ||
      (!options.ignoreWarmup && this.warmupPromise !== undefined) ||
      this.hasLiveConversations()
    ) {
      return
    }
    this.detachProcess(proc)
    await this.bridge.close()
  }

  private sweep(): Promise<void> {
    const ttl = this.host.config.idleSessionTtlMs
    const now = this.monotonicNow()
    const delta = Math.max(0, now - this.lastSweepAtMs)
    this.lastSweepAtMs = now
    const slice = Math.min(delta, SWEEP_INTERVAL_MS * 2)
    let allIdle =
      this.activeStreams === 0 &&
      this.warmupPromise === undefined &&
      this.starting === undefined
    const evictions: Promise<void>[] = []
    for (const conv of [...this.conversations.values()]) {
      if (!this.isIdle(conv)) {
        allIdle = false
        continue
      }
      conv.idleMs += slice
      if (conv.idleMs > ttl) {
        evictions.push(
          this.evictIdleSession(conv, ttl).catch((error: unknown) => {
            this.host.log.warn(
              `runtime: session sweep cleanup failed: ${error instanceof Error ? error.message : String(error)}`,
            )
          }),
        )
      }
    }
    const settled =
      evictions.length === 0
        ? Promise.resolve()
        : Promise.allSettled(evictions).then(() => undefined)
    if (!allIdle || this.process?.alive !== true) {
      this.processIdleMs = 0
      return settled
    }
    this.processIdleMs += slice
    if (this.processIdleMs > ttl) {
      const proc = this.process
      return settled.then(() => this.stopIdleProcess(proc))
    }
    return settled
  }
}

function clampEffortToOptions(
  configOptions: readonly AcpConfigOption[],
  effort: Effort,
): Effort {
  const offered = offeredEffortsFrom(
    findConfigOption(configOptions, 'thought_level'),
  )
  if (offered === undefined || offered.length === 0 || offered.includes(effort))
    return effort
  return nearestEffort(effort, offered)
}

function statSignature(path: string): string {
  try {
    const st = statSync(path, { bigint: true })
    return `${st.isDirectory() ? 'd' : 'f'}:${st.ino}:${st.mtimeNs}:${st.ctimeNs}:${st.size}`
  } catch {
    return 'missing'
  }
}

function logPathsFingerprint(paths: readonly string[]): string {
  const parts: string[] = []
  for (const p of paths) {
    const sig = statSignature(p)
    parts.push(`${p}=${sig}`)
    if (sig.startsWith('d:')) {
      parts.push(`${p}/cli.log=${statSignature(join(p, 'cli.log'))}`)
      parts.push(`${p}/log=${statSignature(join(p, 'log'))}`)
    }
  }
  return parts.join('|')
}

function messageIds(messages: readonly RequestMessage[]): string[] {
  return messages.map((m) => m.id ?? '')
}

function toolError(text: string): BridgeToolResult {
  return { content: [{ type: 'text', text }], isError: true }
}

/**
 * Map transport and agent failures onto stable Pi failure codes.
 * @param error - the failure.
 * @returns an LlmError.
 */
export function mapError(error: unknown): Error {
  if (error instanceof LlmError) return error
  const message = error instanceof Error ? error.message : String(error)
  if (error instanceof JsonRpcClosedError)
    return new LlmError(
      `Antigravity ACP link closed: ${message}`,
      'TRANSPORT',
      { cause: error },
    )
  if (AUTH_RE.test(message)) {
    return new LlmError(
      `Antigravity requires sign-in: run \`agy\` once in a terminal or \`agy acp --login\` for headless/SSH setups (${message})`,
      'AUTH',
      { cause: error },
    )
  }
  if (/timeout|timed out|deadline/i.test(message))
    return new LlmError(message, 'TIMEOUT', { cause: error })
  if (CONTEXT_WINDOW_RE.test(message))
    return new LlmError(message, 'CONTEXT_WINDOW_EXCEEDED', { cause: error })
  if (isExplicitQuotaError(message))
    return new LlmError(message, 'QUOTA', { cause: error })
  if (RATE_LIMIT_RE.test(message))
    return new LlmError(message, 'RATE_LIMIT', { cause: error })
  if (INVALID_ARGUMENT_RE.test(message))
    return new LlmError(message, 'INVALID_REQUEST', { cause: error })
  if (PERMISSION_DENIED_RE.test(message))
    return new LlmError(`Antigravity: ${message}`, 'SERVER', { cause: error })
  if (error instanceof JsonRpcRemoteError)
    return new LlmError(`Antigravity: ${message}`, 'SERVER', { cause: error })
  return new LlmError(message, 'TRANSPORT', { cause: error })
}
