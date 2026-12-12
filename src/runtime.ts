/**
 * Process, session, and conversation orchestration for the Antigravity ACP
 * provider, aligned with `agy-doorstop` native patches (`auto-approve-tools`,
 * `context-1m`, `enable-local-plugins`, `no-agent-fallback`, `no-autoupdate`,
 * `no-builtin-tools`, `no-checkpoint`, `no-customization-truncation`,
 * `no-dynamic-reminders`, `no-error-chunks`, `no-internal-retry`,
 * `no-lazy-mcp`, `no-mcp-desc-prefix`, `no-mcp-prefix`, `no-mcp-timeout`,
 * `no-restart-notice`, `no-retry-notices`, `no-settings-change`,
 * `no-step-truncation`, `no-tool-output-truncation`, `no-tool-summary`).
 * @module pi-agy-acp/runtime
 */

import { randomBytes, timingSafeEqual } from 'node:crypto'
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
  type AcpSessionListener,
  type AcpSessionResult,
  type AcpSessionUpdate,
  type AcpSpawner,
} from './acp-process.ts'
import {
  findConfigOption,
  ModelCatalog,
  nearestEffort,
  offeredEffortsFrom,
} from './catalog.ts'
import {
  asEffort,
  CONTEXT_WINDOW_1M,
  type Config,
  type Effort,
} from './config.ts'
import {
  bridgeSystemPrompt,
  computeCheckpointProjectionDigest,
  inputPrompt,
  PROJECTION_DIGEST_RE,
  replayPrompt,
  splitSystem,
  type AcpPromptBlock,
} from './history.ts'
import type {
  CheckpointAnchorEvidence,
  CommittedBranchState,
} from './branch.ts'
import { JsonRpcClosedError, JsonRpcRemoteError } from './jsonrpc.ts'
import {
  CALL_TOOL,
  CALL_TOOL_NAME,
  MCP_SERVER_NAME,
  McpBridge,
  consumeToolDelta,
  isValidBridgeTools,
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
  assertDoorstopAligned,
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
  unregisterHomePid,
  type CommandRunner,
  type PreflightResult,
} from './preflight.ts'
import {
  claimLiveSession,
  classifyFailure,
  formatSafeFailureDiagnostic,
  isSessionLiveInOtherOwner,
  readSessionCursors,
  readSessionToolsSidecar,
  readSessionTurnData,
  releaseLiveSession,
  removeSessionArtifacts,
  resolveSessionDbPath,
  resolveStepRollbackCursors,
  touchSessionDb,
  truncateSessionDb,
  writeSessionToolsSidecar,
  type SessionCursors,
  type SessionTurnData,
  type TruncateSessionCursors,
} from './session-db.ts'
import {
  QuotaReader,
  collectHomeLogCandidates,
  readLoggedEmail,
  type AccountInfo,
  type QuotaSnapshot,
} from './quota.ts'
import {
  AcpTurn,
  pumpStep,
  settleSegment,
  toLlmError,
  type SegmentObservation,
} from './turn.ts'
import { STEP_STATUS, STEP_TYPE, STOP_REASON } from './trajectory-proof.ts'
import {
  abortable,
  digest,
  isRecord,
  isValidSessionId,
  KeyedMutex,
  sameSessionName,
} from './util.ts'
import { VERSION } from './version.ts'

const CONTINUE_PROMPT =
  'Continue exactly where your previous output stopped. Do not repeat any earlier text.'
const RETRY_TOOL_CONTINUATION_PROMPT =
  'Continue from the latest tool results.'
const SWEEP_INTERVAL_MS = 60_000
const EMAIL_CACHE_TTL_MS = 10_000
const STARTUP_TIMEOUT_MS = 120_000
const SESSION_TIMEOUT_MS = 120_000
const STALL_CANCEL_GRACE_MS = 1_000
const MAX_RETRY_COOLDOWN_MS = 90_000
const STALE_ARTIFACT_MAX_AGE_MS = 7 * 24 * 60 * 60 * 1000

/** Host services the runtime uses. */
export interface RuntimeHost {
  config: Config
  spawnAcp: AcpSpawner
  runCommand: CommandRunner
  log: { info(message: string): void; warn(message: string): void }
  /** Notify catalog consumers that the model list changed. */
  onModelsChanged(): void
  /** Monotonic clock in milliseconds for quota TTL checks; defaults to `performance.now()`. */
  quotaNow?: () => number
  /** Monotonic clock in milliseconds for idle-session sweeping; defaults to `performance.now()`. */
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
    usage?: AcpPromptResult['usage']
    at: string
  }
}

interface LiveSession {
  readonly sessionId: string
  readonly process: AcpProcess
  readonly tenantKey: string
  configOptions: AcpConfigOption[]
  readonly advertisedTools: readonly BridgeTool[]
  readonly advertisedToolDigests: ReadonlyMap<string, string>
  readonly knownTools: Map<string, string>
  readonly reportedToolCalls: Map<string, ReportedToolCall>
  model: string | undefined
  effort: Effort | undefined
  metaFloorIdx: number | null
  readonly hasHistory: boolean
  toolsSidecarWritten: boolean
}

interface TenantBinding {
  readonly conv: Conversation
  readonly secret: string
  readonly advertisedTools: readonly BridgeTool[]
  mcpSeen: boolean
}

interface FailedTurnState {
  readonly committedIds: readonly string[]
  readonly mode: 'prompt' | 'parked-delivery'
  /**
   * Present when the session SQLite DB has dirty trailing steps from a
   * partial/failed inference and must be truncated back to these cursors and
   * resumed before sending the next retry prompt.
   */
  readonly rollbackCursors?: TruncateSessionCursors
}

type DeltaResolution =
  | { readonly kind: 'messages'; readonly messages: readonly RequestMessage[] }
  | { readonly kind: 'continuation' }

class SessionBlockedError extends Error {
  constructor(sessionId: string) {
    super(`Could not claim session ${sessionId}`)
  }
}

/** Serializable checkpoint captured at a clean settled turn for cached fork/revert/resume. */
export interface SessionCheckpoint {
  readonly version: 1
  readonly acpSessionId: string
  readonly lastStepIdx: number
  readonly lastGenMetaIdx: number
  readonly lastExecMetaIdx: number
  readonly systemHash: string
  readonly knownIds: readonly string[]
  readonly issuedIds: readonly string[]
  readonly advertisedTools?: readonly BridgeTool[]
  readonly toolsDigest?: string
  readonly knownTools?: Readonly<Record<string, string>>
  readonly model?: string
  readonly effort?: Effort
  readonly hasHistory: boolean
  readonly anchorEntryId?: string
  readonly projectionDigest?: string
  readonly trajectoryDigest?: string
}

/** Validate an untrusted persisted checkpoint payload; returns `undefined` when invalid. */
export function parseSessionCheckpoint(
  raw: unknown,
): SessionCheckpoint | undefined {
  if (!isRecord(raw) || raw.version !== 1) return undefined
  if (typeof raw.acpSessionId !== 'string' || raw.acpSessionId.length === 0)
    return undefined
  if (
    typeof raw.lastStepIdx !== 'number' ||
    !Number.isSafeInteger(raw.lastStepIdx) ||
    raw.lastStepIdx < 0
  ) {
    return undefined
  }
  if (
    typeof raw.lastGenMetaIdx !== 'number' ||
    !Number.isSafeInteger(raw.lastGenMetaIdx) ||
    raw.lastGenMetaIdx < -1
  ) {
    return undefined
  }
  if (
    typeof raw.lastExecMetaIdx !== 'number' ||
    !Number.isSafeInteger(raw.lastExecMetaIdx) ||
    raw.lastExecMetaIdx < -1
  ) {
    return undefined
  }
  if (typeof raw.systemHash !== 'string' || raw.systemHash.length === 0)
    return undefined
  if (
    !Array.isArray(raw.knownIds) ||
    !raw.knownIds.every((id) => typeof id === 'string')
  ) {
    return undefined
  }
  if (
    !Array.isArray(raw.issuedIds) ||
    !raw.issuedIds.every((id) => typeof id === 'string')
  ) {
    return undefined
  }
  let advertisedTools: BridgeTool[] | undefined
  if (raw.advertisedTools !== undefined) {
    if (!isValidBridgeTools(raw.advertisedTools)) return undefined
    advertisedTools = raw.advertisedTools
  }
  let toolsDigest: string | undefined
  if (raw.toolsDigest !== undefined) {
    if (typeof raw.toolsDigest !== 'string' || raw.toolsDigest.length === 0) {
      return undefined
    }
    toolsDigest = raw.toolsDigest
  }
  if (advertisedTools === undefined && toolsDigest === undefined) {
    return undefined
  }
  if (typeof raw.hasHistory !== 'boolean') return undefined
  let knownTools: Record<string, string> | undefined
  if (raw.knownTools !== undefined) {
    if (!isRecord(raw.knownTools)) return undefined
    const checked: [string, string][] = []
    for (const [k, v] of Object.entries(raw.knownTools)) {
      if (typeof v !== 'string') return undefined
      checked.push([k, v])
    }
    knownTools = Object.fromEntries(checked)
  }
  let anchorEntryId: string | undefined
  if (raw.anchorEntryId !== undefined) {
    if (
      typeof raw.anchorEntryId !== 'string' ||
      raw.anchorEntryId.length === 0
    ) {
      return undefined
    }
    anchorEntryId = raw.anchorEntryId
  }
  let projectionDigest: string | undefined
  if (raw.projectionDigest !== undefined) {
    if (
      typeof raw.projectionDigest !== 'string' ||
      !PROJECTION_DIGEST_RE.test(raw.projectionDigest) ||
      anchorEntryId === undefined ||
      knownTools === undefined
    ) {
      return undefined
    }
    projectionDigest = raw.projectionDigest
  }
  let trajectoryDigest: string | undefined
  if (raw.trajectoryDigest !== undefined) {
    if (
      typeof raw.trajectoryDigest !== 'string' ||
      !PROJECTION_DIGEST_RE.test(raw.trajectoryDigest) ||
      anchorEntryId === undefined
    ) {
      return undefined
    }
    trajectoryDigest = raw.trajectoryDigest
  }
  const model = typeof raw.model === 'string' ? raw.model : undefined
  const effort = asEffort(
    typeof raw.effort === 'string' ? raw.effort : undefined,
  )
  return {
    version: 1,
    acpSessionId: raw.acpSessionId,
    lastStepIdx: raw.lastStepIdx,
    lastGenMetaIdx: raw.lastGenMetaIdx,
    lastExecMetaIdx: raw.lastExecMetaIdx,
    systemHash: raw.systemHash,
    knownIds: [...raw.knownIds],
    issuedIds: [...raw.issuedIds],
    ...(advertisedTools !== undefined ? { advertisedTools } : {}),
    ...(toolsDigest !== undefined ? { toolsDigest } : {}),
    ...(knownTools !== undefined ? { knownTools } : {}),
    ...(model !== undefined ? { model } : {}),
    ...(effort !== undefined ? { effort } : {}),
    hasHistory: raw.hasHistory,
    ...(anchorEntryId !== undefined ? { anchorEntryId } : {}),
    ...(projectionDigest !== undefined ? { projectionDigest } : {}),
    ...(trajectoryDigest !== undefined ? { trajectoryDigest } : {}),
  }
}

interface Conversation {
  readonly key: string
  readonly ephemeral: boolean
  session: LiveSession | undefined
  systemHash: string | undefined
  toolNames: Set<string>
  inUse: boolean
  knownIds: string[] | undefined
  failedTurn: FailedTurnState | undefined
  issuedIds: Set<string>
  turn: AcpTurn | undefined
  needsRebuild: boolean
  poisonedSignature: boolean
  lastCleanCheckpoint: SessionCheckpoint | undefined
  lastUsedMs: number
  idleMs: number
}

interface ResumableSession {
  readonly sessionId: string
  readonly systemHash: string
  readonly knownIds: readonly string[]
  readonly failedTurn?: FailedTurnState
  readonly issuedIds: ReadonlySet<string>
  readonly advertisedTools: readonly BridgeTool[]
  readonly advertisedToolDigests: ReadonlyMap<string, string>
  readonly knownTools: ReadonlyMap<string, string>
  readonly model: string | undefined
  readonly effort: Effort | undefined
  readonly metaFloorIdx: number | null
  readonly hasHistory: boolean
}

/** Owner of the ACP process, the MCP bridge, and every conversation. */
export class AntigravityRuntime {
  readonly bridge: McpBridge
  readonly catalog: ModelCatalog
  readonly quota: QuotaReader
  private readonly home: string
  private readonly instanceId = randomBytes(8).toString('hex')
  private process: AcpProcess | undefined
  private starting: Promise<AcpProcess> | undefined
  private startingProc: AcpProcess | undefined
  private preflight: PreflightResult | undefined
  private preflightFingerprint: string | undefined
  private preflightPromise: Promise<PreflightResult> | undefined
  private state: RuntimeStatus['state'] = 'idle'
  private lastError: string | undefined
  private warmupPromise: Promise<void> | undefined
  private readonly conversations = new Map<string, Conversation>()
  private readonly resumableSessions = new Map<string, ResumableSession>()
  private readonly stagedCheckpoints = new Map<
    string,
    readonly SessionCheckpoint[]
  >()
  private readonly branchStates = new Map<string, CommittedBranchState>()
  private readonly checkpointedAcpIds = new Set<string>()
  private readonly claimedByProc = new Map<AcpProcess, Set<string>>()
  private readonly deferredCleanupByProc = new Map<AcpProcess, Set<string>>()
  private readonly tenants = new Map<string, TenantBinding>()
  private readonly modelCooldownUntilMs = new Map<string, number>()
  private readonly mutex = new KeyedMutex()
  private readonly capacityMutex = new KeyedMutex()
  private readonly pendingSessionSlots = new Set<string>()
  private sweeper: ReturnType<typeof setInterval> | undefined
  private readonly monotonicNow: () => number
  private lastSweepAtMs: number
  private activeStreams = 0
  private parkingCount = 0
  private processIdleMs = 0
  private emailCache:
    | { email: string | undefined; atMs: number }
    | undefined
  private lastTurn: RuntimeStatus['lastTurn']
  private lifecycle: 'active' | 'disposing' | 'disposed' = 'active'
  private preserveOnDispose = false
  private readonly shutdown = new AbortController()
  private disposal: Promise<void> | undefined
  private readonly host: RuntimeHost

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
        bindCall: (tenantKey) => this.bindCall(tenantKey),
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

  contextWindowFor(_model: string): number {
    return CONTEXT_WINDOW_1M
  }

  status(_modelId?: string): RuntimeStatus {
    return {
      state: this.state,
      ...(this.lastError !== undefined ? { error: this.lastError } : {}),
      ...(this.preflight !== undefined
        ? { binary: this.preflight.binary, version: this.preflight.version }
        : {}),
      home: this.home,
      account: this.accountInfo(),
      contextWindow: CONTEXT_WINDOW_1M,
      defaultEffort: this.host.config.defaultEffort,
      models: this.catalog.list().map((m) => ({
        ...m,
        efforts: this.catalog.effortsFor(m.id),
        fixedEffort: this.catalog.fixedEffort(m.id),
        contextWindow: CONTEXT_WINDOW_1M,
      })),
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

  private tierDiscovery: Promise<void> | undefined
  private tierDiscoveryAttempted = false

  async readQuota(force = false): Promise<QuotaSnapshot> {
    const quotaPromise = this.quota.read(force)
    if (
      !this.catalog.tier() &&
      !this.tierDiscoveryAttempted &&
      this.lifecycle === 'active'
    ) {
      this.tierDiscoveryAttempted = true
      const wasIdle = this.state === 'idle'
      this.tierDiscovery = this.warmup({ force: true })
        .catch(async () => {
          if (
            wasIdle &&
            this.process === undefined &&
            this.activeStreams === 0 &&
            this.conversations.size === 0
          ) {
            this.state = 'idle'
            this.lastError = undefined
            await this.bridge.close()
          }
        })
        .finally(() => {
          this.emailCache = undefined
          this.tierDiscovery = undefined
        })
    }
    const [snapshot] = await Promise.all([
      quotaPromise,
      this.tierDiscovery ?? Promise.resolve(),
    ])
    this.emailCache = undefined
    const account = this.accountInfo()
    return account ? { ...snapshot, account } : snapshot
  }

  async warmup(
    options: { force?: boolean; signal?: AbortSignal } = {},
  ): Promise<void> {
    if (this.lifecycle !== 'active') return
    if (!options.force && this.catalog.isCurrent()) return
    if (this.warmupPromise !== undefined) {
      await abortable(this.warmupPromise, options.signal)
      return
    }
    const run = (async () => {
      const wasIdle = this.process === undefined && this.activeStreams === 0
      const proc = await this.ensureProcess()
      const created = await proc.newSession(
        { cwd: this.preflight?.workspace ?? this.home, mcpServers: [] },
        {
          onUpdate: () => {},
          onPermission: () => ({ outcome: 'cancelled' }),
        },
        SESSION_TIMEOUT_MS,
      )
      await this.claimCreatedSession(proc, created.sessionId)
      try {
        if (
          this.catalog.observe(
            created.configOptions,
            created.models?.availableModels,
            created._meta?.antigravity?.tier,
          )
        ) {
          this.host.onModelsChanged()
        }
      } finally {
        const closed = proc.hasExited
          ? true
          : await proc.closeSession(created.sessionId).catch(() => false)
        if (closed || proc.hasExited) {
          this.releaseClaimedSession(proc, created.sessionId)
          removeSessionArtifacts(this.home, created.sessionId)
        } else {
          this.deferSessionCleanup(proc, created.sessionId)
        }
        if (wasIdle && this.activeStreams === 0 && this.conversations.size === 0) {
          this.detachProcess(proc)
          await this.bridge.close()
        }
      }
    })()
    this.warmupPromise = run
    try {
      await abortable(run, options.signal)
    } finally {
      if (this.warmupPromise === run) this.warmupPromise = undefined
    }
  }

  settleConversation(sessionId: string): void {
    const conv = this.conversations.get(sessionId)
    if (conv?.turn !== undefined && !conv.turn.isActive) {
      conv.turn = undefined
    }
  }

  captureCheckpoint(
    sessionId: string,
    anchor?: CheckpointAnchorEvidence,
  ): SessionCheckpoint | undefined {
    const conv = this.conversations.get(sessionId)
    if (!conv) return undefined
    if (anchor !== undefined) {
      if (!anchor.isCleanAssistant || anchor.anchorEntryId.length === 0) {
        return undefined
      }
      const branchState = this.branchStates.get(sessionId)
      if (branchState !== undefined) {
        if (anchor.leafId !== null && branchState.leafId !== anchor.leafId) {
          return undefined
        }
        if (!branchState.branchEntryIds.includes(anchor.anchorEntryId)) {
          return undefined
        }
      }
    }
    if (
      conv.inUse ||
      conv.turn?.isActive ||
      conv.needsRebuild ||
      conv.failedTurn !== undefined
    ) {
      return undefined
    }
    let cp = conv.lastCleanCheckpoint
    if (cp !== undefined) {
      if (resolveSessionDbPath(this.home, cp.acpSessionId).kind !== 'ok') {
        return undefined
      }
      if (conv.session !== undefined && !conv.session.toolsSidecarWritten) {
        if (
          !writeSessionToolsSidecar(
            this.home,
            conv.session.sessionId,
            conv.session.advertisedTools,
          )
        ) {
          return undefined
        }
        conv.session.toolsSidecarWritten = true
      } else if (
        cp.advertisedTools === undefined &&
        readSessionToolsSidecar(this.home, cp.acpSessionId) === undefined
      ) {
        return undefined
      }
    } else {
      cp = this.buildCheckpoint(conv)
      if (cp === undefined) return undefined
      conv.lastCleanCheckpoint = cp
    }
    if (anchor !== undefined) {
      if (
        cp.knownIds.length !== anchor.prefixIds.length ||
        !cp.knownIds.every((id, i) => id === anchor.prefixIds[i])
      ) {
        return undefined
      }
      if (
        cp.anchorEntryId !== undefined &&
        cp.anchorEntryId !== anchor.anchorEntryId
      ) {
        return undefined
      }
      const toolsDigest =
        cp.toolsDigest ??
        (cp.advertisedTools !== undefined
          ? digest(cp.advertisedTools)
          : undefined)
      const projectionDigest =
        toolsDigest !== undefined && cp.knownTools !== undefined
          ? computeCheckpointProjectionDigest({
              systemHash: cp.systemHash,
              branchPayloadDigest: anchor.branchPayloadDigest,
              toolsDigest,
              knownTools: cp.knownTools,
              anchorEntryId: anchor.anchorEntryId,
            })
          : undefined
      cp = {
        ...cp,
        anchorEntryId: anchor.anchorEntryId,
        ...(projectionDigest !== undefined ? { projectionDigest } : {}),
      }
      conv.lastCleanCheckpoint = cp
    }
    this.checkpointedAcpIds.add(cp.acpSessionId)
    return cp
  }

  syncBranchState(
    sessionId: string,
    branchState: CommittedBranchState,
  ): void {
    if (!sessionId) return
    const previous = this.stagedCheckpoints.get(sessionId)
    this.branchStates.set(sessionId, branchState)
    if (branchState.candidates.length === 0) {
      this.stagedCheckpoints.delete(sessionId)
    } else {
      this.stagedCheckpoints.set(sessionId, branchState.candidates)
    }
    if (previous !== undefined) {
      const nextIds = new Set(
        branchState.candidates.map((cp) => cp.acpSessionId),
      )
      for (const old of previous) {
        if (
          !nextIds.has(old.acpSessionId) &&
          !this.isAcpIdReferenced(old.acpSessionId)
        ) {
          this.checkpointedAcpIds.delete(old.acpSessionId)
        }
      }
    }
    for (const cp of branchState.candidates) {
      this.checkpointedAcpIds.add(cp.acpSessionId)
      touchSessionDb(this.home, cp.acpSessionId)
    }
  }

  stageCheckpoint(
    sessionId: string,
    checkpoint: SessionCheckpoint | undefined,
  ): void {
    if (!sessionId) return
    const existing = this.branchStates.get(sessionId)
    this.syncBranchState(sessionId, {
      sessionId,
      leafId: existing?.leafId ?? null,
      branchEntryIds: existing?.branchEntryIds ?? [],
      ...(existing?.compactionId !== undefined ? { compactionId: existing.compactionId } : {}),
      committedToolCallIds: existing?.committedToolCallIds ?? new Set(),
      completedToolCallIds: existing?.completedToolCallIds ?? new Set(),
      pendingToolCallIds: existing?.pendingToolCallIds ?? new Set(),
      projectedToolCallIds: existing?.projectedToolCallIds ?? new Set(),
      projectedToolResultIds: existing?.projectedToolResultIds ?? new Set(),
      candidates: checkpoint === undefined ? [] : [checkpoint],
    })
  }

  private isAcpIdReferenced(acpSessionId: string): boolean {
    for (const conv of this.conversations.values()) {
      if (conv.lastCleanCheckpoint?.acpSessionId === acpSessionId) return true
    }
    for (const list of this.stagedCheckpoints.values()) {
      for (const cp of list) {
        if (cp.acpSessionId === acpSessionId) return true
      }
    }
    return false
  }

  hasOtherConversations(sessionId: string): boolean {
    for (const [key, conv] of this.conversations.entries()) {
      if (!conv.ephemeral && key !== sessionId) return true
    }
    for (const key of this.resumableSessions.keys()) {
      if (key !== sessionId) return true
    }
    return false
  }

  async resetConversation(
    sessionId: string,
    options?: { preserveArtifacts?: boolean },
  ): Promise<void> {
    if (!sessionId) {
      await this.resetConversations(options)
      return
    }
    const preserve = options?.preserveArtifacts === true
    const release = await this.mutex.acquire(sessionId)
    try {
      const prevStaged = this.stagedCheckpoints.get(sessionId)
      this.stagedCheckpoints.delete(sessionId)
      this.branchStates.delete(sessionId)
      if (preserve) {
        this.resumableSessions.delete(sessionId)
      } else {
        this.dropResumableSession(sessionId, true)
      }
      const conv = this.conversations.get(sessionId)
      if (!conv) {
        if (prevStaged !== undefined) {
          for (const old of prevStaged) {
            if (!this.isAcpIdReferenced(old.acpSessionId)) {
              this.checkpointedAcpIds.delete(old.acpSessionId)
            }
          }
        }
        return
      }
      const sid = conv.session?.sessionId
      const proc = conv.session?.process
      const staleTurn = conv.turn
      const wasActive = staleTurn?.isActive === true
      if (wasActive && sid && proc?.alive) {
        proc.cancel(sid)
      }
      staleTurn?.abandon('Session reset.')
      conv.turn = undefined
      if (wasActive && staleTurn !== undefined) {
        await settleWithTimeout(staleTurn.promptSettled.promise, 5_000)
      }
      this.clearSession(conv)
      this.resetConversationTracking(conv, { clearSystemHash: true })
      conv.lastCleanCheckpoint = undefined
      this.conversations.delete(sessionId)
      if (prevStaged !== undefined) {
        for (const old of prevStaged) {
          if (!this.isAcpIdReferenced(old.acpSessionId)) {
            this.checkpointedAcpIds.delete(old.acpSessionId)
          }
        }
      }
      if (sid) {
        const closed =
          proc === undefined || proc.hasExited
            ? true
            : await proc.closeSession(sid).catch(() => false)
        if (closed || proc === undefined || proc.hasExited) {
          this.releaseClaimedSession(proc, sid)
          if (!preserve) {
            removeSessionArtifacts(this.home, sid)
            this.checkpointedAcpIds.delete(sid)
          }
        } else if (!preserve) {
          this.checkpointedAcpIds.delete(sid)
          this.deferSessionCleanup(proc, sid)
        }
      }
    } finally {
      release()
    }
  }

  async resetConversations(options?: {
    preserveArtifacts?: boolean
  }): Promise<void> {
    const preserve = options?.preserveArtifacts === true
    this.modelCooldownUntilMs.clear()
    this.stagedCheckpoints.clear()
    this.branchStates.clear()
    if (preserve) {
      this.resumableSessions.clear()
    } else {
      this.clearResumableSessions(true)
    }
    const keys = [...this.conversations.keys()]
    await Promise.all(keys.map((key) => this.resetConversation(key, options)))
  }

  async dispose(options?: { preserveArtifacts?: boolean }): Promise<void> {
    if (this.disposal !== undefined) return this.disposal
    const preserve = options?.preserveArtifacts === true
    this.preserveOnDispose = preserve
    this.lifecycle = 'disposing'
    this.shutdown.abort()
    this.stopSweeper()
    this.modelCooldownUntilMs.clear()
    this.stagedCheckpoints.clear()
    this.branchStates.clear()
    const work = (async () => {
      const ownedSessions: {
        sid: string
        proc: AcpProcess | undefined
        ephemeral: boolean
      }[] = []
      for (const conv of this.conversations.values()) {
        conv.turn?.abandon('Runtime disposed.')
        conv.turn = undefined
        const sid = conv.session?.sessionId
        const convProc = conv.session?.process
        this.clearSession(conv)
        if (sid) {
          ownedSessions.push({ sid, proc: convProc, ephemeral: conv.ephemeral })
        }
      }
      this.conversations.clear()
      this.tenants.clear()
      this.pendingSessionSlots.clear()
      const proc = this.process
      const startingProc = this.startingProc
      this.process = undefined
      this.startingProc = undefined
      if (preserve) {
        this.resumableSessions.clear()
      } else {
        this.clearResumableSessions(true)
        this.checkpointedAcpIds.clear()
      }
      for (const { sid, proc: convProc, ephemeral } of ownedSessions) {
        if (ephemeral || !preserve) {
          if (convProc) this.deferSessionCleanup(convProc, sid)
          else removeSessionArtifacts(this.home, sid)
        }
      }
      const procs = new Set<AcpProcess>()
      if (proc) procs.add(proc)
      if (startingProc) procs.add(startingProc)
      for (const p of this.claimedByProc.keys()) procs.add(p)
      for (const p of this.deferredCleanupByProc.keys()) procs.add(p)
      await Promise.all([...procs].map((p) => p.stopAndWait()))
      for (const p of procs) {
        if (p.hasExited) this.releaseClaimedForProc(p)
      }
      await this.bridge.close()
      if (!preserve || this.deferredCleanupByProc.size === 0) {
        this.checkpointedAcpIds.clear()
      }
      unregisterHomePid(this.home)
      this.state = 'idle'
      this.lifecycle = 'disposed'
    })()
    this.disposal = work
    return work
  }

  async *stream(options: GenerateOptions): AsyncGenerator<StreamChunk> {
    if (this.lifecycle !== 'active') {
      throw new LlmError('Antigravity ACP runtime is disposed.', 'PROVIDER_ERROR', {
        kind: 'disposed',
        disposition: 'permanent',
      })
    }
    const ephemeral = options.ephemeral === true || !options.sessionId
    const key = ephemeral
      ? `ephemeral-${randomBytes(8).toString('hex')}`
      : options.sessionId!
    this.activeStreams++
    this.processIdleMs = 0
    const startedAt = this.monotonicNow()
    let outcome: 'completed' | 'aborted' | 'error' = 'error'
    let turnRef: AcpTurn | undefined
    let chosenEffort: Effort = this.host.config.defaultEffort
    let currentHistoryIds: string[] | undefined
    let handedOffToolCalls = false
    const attempt = {
      priorKnownIds: undefined as string[] | undefined,
      priorKnownTools: undefined as Map<string, string> | undefined,
      prePromptCursors: null as SessionCursors | null,
      preDeliverCursors: null as SessionCursors | null,
      hadSteerBlocks: false,
      emittedToolCallIds: [] as string[],
      updatedKnownIds: false,
      segmentLaunched: false,
      emittedToolCall: false,
      emittedText: false,
      emittedReasoning: false,
      resumedParkedTurn: false,
      deliveredParkedTools: false,
      retryingParkedDelivery: false,
      usedDeltaSession: false,
    }
    const emittedAnyOutput = () =>
      attempt.emittedToolCall || attempt.emittedText

    try {
      const cooldownOk = await this.waitForModelCooldown(
        options.model,
        options.signal,
      )
      if (!cooldownOk) {
        outcome = 'aborted'
        yield {
          type: 'finish',
          reason: {
            kind: 'aborted',
            failure: { code: 'ABORTED', message: 'Request aborted' },
          },
        }
        return
      }
      const release = await this.mutex.acquire(key)
      let activeConv: Conversation | undefined
      try {
        const conv = this.getOrCreateConversation(key, ephemeral)
        activeConv = conv
        conv.inUse = true
        conv.lastUsedMs = this.monotonicNow()
        conv.idleMs = 0

        const split = splitSystem(options)
        const systemHash = digest(split.system)
        const tools = toBridgeTools(options.tools)
        conv.toolNames = new Set(tools.map((t) => t.name))
        const historyIds = split.messages.map((m, i) =>
          this.messagePrefixKey(m, i),
        )
        currentHistoryIds = historyIds

        // Resume a parked turn if Pi is delivering results for all active parked calls.
        const delivery =
          conv.knownIds !== undefined && hasPrefix(historyIds, conv.knownIds)
            ? collectParkedDelivery(split.messages, conv.knownIds.length)
            : { tools: [], trailing: [] }
        let pendingSegment:
          | { proc: AcpProcess; session: LiveSession; blocks: AcpPromptBlock[] }
          | undefined
        const distinctDeliveryIds = new Set(
          delivery.tools.map((m) => m.toolCallId),
        )
        if (
          conv.turn !== undefined &&
          conv.turn.canDeliverParkedTools &&
          conv.session !== undefined &&
          conv.session.process.alive &&
          !conv.needsRebuild &&
          conv.systemHash === systemHash &&
          delivery.tools.length === conv.turn.parked.size &&
          distinctDeliveryIds.size === conv.turn.parked.size &&
          delivery.tools.every((m) => conv.turn!.parked.has(m.toolCallId))
        ) {
          const steerInputBlocks =
            delivery.trailing.length > 0 ? inputPrompt(delivery.trailing) : []
          if (steerInputBlocks.length > 0) {
            try {
              this.assertSendableBlocks(steerInputBlocks)
            } catch (err) {
              conv.needsRebuild = true
              throw err
            }
          }
          attempt.resumedParkedTurn = true
          turnRef = conv.turn
          chosenEffort = conv.session.effort ?? this.host.config.defaultEffort
          attempt.priorKnownTools = new Map(conv.session.knownTools)
          conv.knownIds = historyIds
          attempt.updatedKnownIds = true
          const toolDelta = consumeToolDelta(conv.session, tools)
          const steerBlocks: AcpPromptBlock[] = [...steerInputBlocks]
          if (toolDelta.length > 0) {
            steerBlocks.unshift({
              type: 'text',
              text: steerBlocks.length > 0 ? `${toolDelta}\n\n` : toolDelta,
            })
          }
          attempt.hadSteerBlocks = steerBlocks.length > 0
          if (steerBlocks.length > 0) {
            const priorSettled = conv.turn.promptSettled
            conv.turn.beginSteer()
            this.launchPromptSegment(
              conv,
              conv.turn,
              conv.session.process,
              conv.session,
              steerBlocks,
            )
            // Wait for agy to enqueue the steer (resolving the prior prompt) or
            // reject it before releasing HTTP MCP tool results; on timeout or
            // prior-prompt failure, cancel and fail closed rather than racing.
            let priorFailed = false
            const rawSteerTimeoutMs = this.host.config.steerAckTimeoutMs
            const steerAckTimeoutMs =
              Number.isFinite(rawSteerTimeoutMs) && rawSteerTimeoutMs > 0
                ? Math.min(2_147_483_647, Math.max(1, Math.floor(rawSteerTimeoutMs)))
                : 10_000
            const steerSettled = await settleWithTimeout(
              Promise.race([
                priorSettled.promise.then((ok) => {
                  if (!ok) priorFailed = true
                }),
                conv.turn.promptSettled.promise,
              ]),
              steerAckTimeoutMs,
              options.signal,
            )
            if (
              (!steerSettled || priorFailed) &&
              conv.turn.isActive &&
              !options.signal?.aborted
            ) {
              if (conv.session.process.alive) {
                conv.session.process.cancel(conv.session.sessionId)
              }
              conv.needsRebuild = true
              conv.turn.fail(
                new LlmError(
                  priorFailed
                    ? 'Antigravity ACP prior prompt failed before acknowledging mid-turn steer.'
                    : 'Antigravity ACP mid-turn steer timed out before acknowledgement.',
                  priorFailed ? 'PROVIDER_ERROR' : 'TIMEOUT',
                ),
              )
            }
          }
          if (conv.turn.isActive && !options.signal?.aborted) {
            attempt.preDeliverCursors = readSessionCursors(
              this.home,
              conv.session.sessionId,
            )
            conv.turn.beginPostToolWindow(
              attempt.preDeliverCursors,
              conv.session.metaFloorIdx,
            )
            let allDelivered = true
            for (const msg of delivery.tools) {
              if (
                !conv.turn.deliverToolResult(
                  msg.toolCallId,
                  toBridgeToolResult(msg),
                )
              ) {
                allDelivered = false
              }
            }
            attempt.deliveredParkedTools = allDelivered
          }
        } else {
          // Abandon any stale turn before starting a fresh prompt.
          if (conv.turn !== undefined) {
            const staleTurn = conv.turn
            const wasActive = staleTurn.isActive
            if (wasActive && conv.session?.process.alive) {
              conv.session.process.cancel(conv.session.sessionId)
            }
            staleTurn.abandon('Replaced by a new prompt.')
            conv.turn = undefined
            if (wasActive) {
              await settleWithTimeout(staleTurn.promptSettled.promise, 5_000, options.signal)
              // Force rebuild so undelivered tool results are never skipped via issuedIds.
              conv.needsRebuild = true
              if (options.signal?.aborted) {
                outcome = 'aborted'
                yield {
                  type: 'finish',
                  reason: {
                    kind: 'aborted',
                    failure: { code: 'ABORTED', message: 'Request aborted' },
                  },
                }
                return
              }
            }
          }
          const proc = await this.ensureProcess()

          let delta: DeltaResolution | undefined
          if (
            !conv.needsRebuild &&
            conv.session !== undefined &&
            conv.session.process === proc &&
            conv.session.process.alive
          ) {
            delta = this.deltaInput(conv, systemHash, split.messages, historyIds)
          }

          let precomputedDeltaBlocks: AcpPromptBlock[] | undefined
          if (!ephemeral && delta === undefined && conv.session === undefined) {
            const resumable = this.resumableSessions.get(key)
            if (resumable !== undefined) {
              const resumeDelta = conv.needsRebuild
                ? undefined
                : this.deltaInput(
                    resumable,
                    systemHash,
                    split.messages,
                    historyIds,
                  )
              if (resumeDelta === undefined) {
                this.resumableSessions.delete(key)
                this.removeUncheckpointedArtifacts(resumable.sessionId)
              } else {
                precomputedDeltaBlocks = this.projectDeltaBlocks(resumeDelta)
                await this.ensureCapacity(key)
                try {
                  const resumableRollback =
                    resumable.failedTurn?.rollbackCursors
                  if (
                    resumable.failedTurn !== undefined &&
                    resumableRollback !== undefined
                  ) {
                    const failed = resumable.failedTurn
                    const rolledBack = await this.rollbackAndResumeSession(
                      conv,
                      proc,
                      {
                        sourceSid: resumable.sessionId,
                        cursors: resumableRollback,
                        system: split.system,
                        hasHistory: resumable.hasHistory,
                        advertisedTools: resumable.advertisedTools,
                        advertisedToolDigests: new Map(
                          resumable.advertisedToolDigests,
                        ),
                        knownTools: new Map(resumable.knownTools),
                      },
                    )
                    this.resumableSessions.delete(key)
                    if (rolledBack) {
                      conv.systemHash = resumable.systemHash
                      conv.knownIds = [...resumable.knownIds]
                      conv.issuedIds = new Set(resumable.issuedIds)
                      conv.failedTurn = {
                        committedIds: [...failed.committedIds],
                        mode: failed.mode,
                      }
                      conv.needsRebuild = false
                      conv.poisonedSignature = false
                      delta = resumeDelta
                    } else {
                      this.removeUncheckpointedArtifacts(resumable.sessionId)
                    }
                  } else {
                    const resumed = await this.resumeSession(
                      conv,
                      resumable,
                      tools,
                      proc,
                      split.system,
                    )
                    this.resumableSessions.delete(key)
                    if (resumed) delta = resumeDelta
                  }
                } finally {
                  this.pendingSessionSlots.delete(key)
                }
              }
            }
          }

          const liveRollback = conv.failedTurn?.rollbackCursors
          if (
            delta !== undefined &&
            conv.session !== undefined &&
            conv.failedTurn !== undefined &&
            liveRollback !== undefined
          ) {
            const prevSession = conv.session
            const failed = conv.failedTurn
            const rolledBack = await this.rollbackAndResumeSession(conv, proc, {
              sourceSid: prevSession.sessionId,
              cursors: liveRollback,
              system: split.system,
              hasHistory: prevSession.hasHistory,
              advertisedTools: prevSession.advertisedTools,
              advertisedToolDigests: new Map(prevSession.advertisedToolDigests),
              knownTools: new Map(prevSession.knownTools),
            })
            if (rolledBack) {
              conv.failedTurn = {
                committedIds: [...failed.committedIds],
                mode: failed.mode,
              }
            } else {
              conv.failedTurn = undefined
              delta = undefined
            }
          }

          let activeProc = proc
          let blocks: AcpPromptBlock[]
          if (delta === undefined) {
            const stagedList = !ephemeral
              ? this.stagedCheckpoints.get(key)
              : undefined
            const staged = stagedList?.[0]
            const candidate = !ephemeral
              ? (staged ??
                (!conv.poisonedSignature
                  ? conv.lastCleanCheckpoint
                  : undefined))
              : undefined
            const restored =
              candidate !== undefined
                ? await this.restoreFromCheckpoint(
                    conv,
                    candidate,
                    tools,
                    proc,
                    split,
                    systemHash,
                    historyIds,
                  )
                : undefined
            if (staged !== undefined && candidate === staged) {
              this.stagedCheckpoints.delete(key)
            }
            if (restored !== undefined) {
              attempt.usedDeltaSession = true
              attempt.priorKnownTools = restored.priorKnownTools
              blocks = restored.blocks
            } else {
              const freshProc = proc.alive ? proc : await this.ensureProcess()
              activeProc = freshProc
              blocks = await this.openFreshSessionBlocks(
                conv,
                key,
                tools,
                freshProc,
                split,
                systemHash,
              )
            }
          } else {
            blocks = precomputedDeltaBlocks ?? this.projectDeltaBlocks(delta)
            attempt.usedDeltaSession = true
            attempt.retryingParkedDelivery = delta.kind === 'continuation'
            attempt.priorKnownTools = new Map(conv.session!.knownTools)
            const toolDelta = consumeToolDelta(conv.session!, tools)
            if (toolDelta.length > 0) {
              blocks.unshift({ type: 'text', text: `${toolDelta}\n\n` })
            }
          }

          pendingSegment = { proc: activeProc, session: conv.session!, blocks }
        }

        const startSegment = async (
          activeProc: AcpProcess,
          session: LiveSession,
          segmentBlocks: AcpPromptBlock[],
        ): Promise<AcpTurn> => {
          try {
            chosenEffort = await this.selectModelAndEffort(
              activeProc,
              session,
              options.model,
              asEffort(options.reasoningEffort),
            )
          } catch (error) {
            const mapped = mapError(error, {
              reachedModel: false,
              runtimeDisposing: this.lifecycle !== 'active',
            })
            if (mapped.needsRebuild) conv.needsRebuild = true
            if (mapped.poisonedSignature) conv.poisonedSignature = true
            this.recordRetryCooldown(options.model, mapped)
            this.logClassifiedFailure(mapped, error, 'rpc:config')
            throw mapped
          }
          const preCursors = readSessionCursors(this.home, session.sessionId)
          attempt.prePromptCursors = preCursors
          const turn = new AcpTurn()
          conv.turn = turn
          turnRef = turn
          attempt.priorKnownIds = conv.knownIds
          conv.knownIds = historyIds
          attempt.updatedKnownIds = true
          attempt.segmentLaunched = true
          this.launchPromptSegment(
            conv,
            turn,
            activeProc,
            session,
            segmentBlocks,
            preCursors,
          )
          return turn
        }

        const pumpAndYield = async function* (
          self: AntigravityRuntime,
          session: LiveSession,
          turn: AcpTurn,
        ): AsyncGenerator<
          StreamChunk,
          { handedOff: boolean; outcome: 'completed' | 'aborted' | 'error' }
        > {
          const p = session.process
          const pump = pumpStep(
            turn,
            {
              parkSettleMs: self.host.config.parkSettleMs,
              maxContinuations: conv.ephemeral
                ? 0
                : self.host.config.longDecodeContinuations,
              inactivityTimeoutMs: self.host.config.turnInactivityTimeoutMs,
              continuePrompt: () => {
                self.launchPromptSegment(conv, turn, p, session, [
                  { type: 'text', text: CONTINUE_PROMPT },
                ])
              },
              cancel: () => {
                if (p.alive) p.cancel(session.sessionId)
              },
              awaitStallSettlement: async (stallError, signal) => {
                const settled = await settleWithTimeout(
                  turn.promptSettled.promise,
                  STALL_CANCEL_GRACE_MS,
                  signal,
                )
                if (!settled && turn.isActive && !signal?.aborted) {
                  await self.settleTurnSegment(conv, turn, p, session, {
                    stallError,
                  })
                }
              },
            },
            options.signal,
          )
          let handedOff = false
          let stepOutcome: 'completed' | 'aborted' | 'error' = 'error'
          const seenToolCallIds = new Set<string>()
          try {
            for await (const chunk of pump) {
              if (chunk.type === 'text-delta') {
                if (chunk.text.length > 0) attempt.emittedText = true
              } else if (chunk.type === 'reasoning-delta') {
                attempt.emittedReasoning = true
              } else if (
                chunk.type === 'block-end' &&
                chunk.block.type === 'tool-call'
              ) {
                seenToolCallIds.add(chunk.block.id)
              } else if (chunk.type === 'finish') {
                if (turn.latestSettlement?.needsIsolation) {
                  p.detachListener(session.sessionId)
                  if (conv.session === session) {
                    conv.needsRebuild = true
                  }
                }
                stepOutcome =
                  chunk.reason.kind === 'aborted' ? 'aborted' : 'completed'
                handedOff = chunk.reason.kind === 'tool-calls'
                outcome = stepOutcome
                handedOffToolCalls = handedOff
                if (handedOff) {
                  const publishedIds =
                    chunk.reason.toolCallIds ?? [...seenToolCallIds]
                  if (publishedIds.length > 0) {
                    attempt.emittedToolCall = true
                    for (const id of publishedIds) {
                      conv.issuedIds.add(id)
                      attempt.emittedToolCallIds.push(id)
                    }
                  }
                } else if (attempt.emittedToolCallIds.length === 0) {
                  attempt.emittedToolCall = false
                }
              }
              yield chunk
            }
          } finally {
            if (turn.latestSettlement?.needsIsolation) {
              p.detachListener(session.sessionId)
              if (conv.session === session) {
                conv.needsRebuild = true
              }
            }
          }
          return { handedOff, outcome: stepOutcome }
        }

        try {
          if (pendingSegment !== undefined) {
            const turn = await startSegment(
              pendingSegment.proc,
              pendingSegment.session,
              pendingSegment.blocks,
            )
            const result = yield* pumpAndYield(
              this,
              pendingSegment.session,
              turn,
            )
            handedOffToolCalls = result.handedOff
            outcome = result.outcome
          } else {
            const result = yield* pumpAndYield(
              this,
              conv.session!,
              turnRef!,
            )
            handedOffToolCalls = result.handedOff
            outcome = result.outcome
          }
        } catch (err) {
          // Transparent 1-shot rebuild when a reused/resumed session requires rebuild
          // (e.g., -32002 stale session, process exit, or invalid thinking signature)
          // before any output, reasoning, or tool call has been emitted.
          const canRetryRebuild =
            attempt.usedDeltaSession &&
            !attempt.resumedParkedTurn &&
            conv.needsRebuild &&
            !emittedAnyOutput() &&
            !attempt.emittedReasoning &&
            !options.signal?.aborted &&
            (conv.turn === undefined || conv.turn.parked.size === 0)
          if (!canRetryRebuild) throw err
          conv.turn = undefined
          turnRef = undefined
          conv.knownIds = undefined
          conv.failedTurn = undefined
          attempt.priorKnownIds = undefined
          attempt.priorKnownTools = undefined
          attempt.updatedKnownIds = false
          attempt.segmentLaunched = false
          attempt.retryingParkedDelivery = false
          const rebuildProc = await this.ensureProcess()
          let activeRebuildProc = rebuildProc
          let rebuildBlocks: AcpPromptBlock[]
          const cp =
            !ephemeral && !conv.poisonedSignature
              ? conv.lastCleanCheckpoint
              : undefined
          const restored =
            cp !== undefined
              ? await this.restoreFromCheckpoint(
                  conv,
                  cp,
                  tools,
                  rebuildProc,
                  split,
                  systemHash,
                  historyIds,
                )
              : undefined
          if (restored !== undefined) {
            attempt.usedDeltaSession = true
            attempt.priorKnownTools = restored.priorKnownTools
            rebuildBlocks = restored.blocks
          } else {
            const freshProc = rebuildProc.alive
              ? rebuildProc
              : await this.ensureProcess()
            activeRebuildProc = freshProc
            rebuildBlocks = await this.openFreshSessionBlocks(
              conv,
              key,
              tools,
              freshProc,
              split,
              systemHash,
            )
          }
          const rebuiltSession = conv.session!
          const retryTurn = await startSegment(
            activeRebuildProc,
            rebuiltSession,
            rebuildBlocks,
          )
          const result = yield* pumpAndYield(this, rebuiltSession, retryTurn)
          handedOffToolCalls = result.handedOff
          outcome = result.outcome
        }
        if (!handedOffToolCalls && turnRef?.isActive) {
          turnRef.abandon('Stream closed before completion.')
        }
      } finally {
        try {
          const conv = this.conversations.get(key) ?? activeConv
          if (conv) {
            conv.inUse = false
            conv.lastUsedMs = this.monotonicNow()
            if (conv.ephemeral) {
              if (conv.turn !== undefined) {
                const wasActive = conv.turn.isActive
                if (wasActive && conv.session?.process.alive) {
                  conv.session.process.cancel(conv.session.sessionId)
                }
                conv.turn.abandon('Ephemeral stream ended.')
                if (wasActive || !conv.turn.promptSettled.settled) {
                  await settleWithTimeout(
                    conv.turn.promptSettled.promise,
                    2_000,
                    options.signal,
                  )
                }
                conv.turn = undefined
              }
              const sid = conv.session?.sessionId
              const proc = conv.session?.process
              this.clearSession(conv)
              this.conversations.delete(key)
              if (sid) {
                let closed = false
                if (proc === undefined || proc.hasExited) {
                  closed = true
                } else {
                  const closePromise = proc.closeSession(sid).then(
                    (ok) => {
                      closed = ok
                    },
                    () => {},
                  )
                  if (options.signal?.aborted) {
                    await settleWithTimeout(closePromise, 2_000)
                  } else if (options.signal !== undefined) {
                    await abortable(closePromise, options.signal).catch(() =>
                      settleWithTimeout(closePromise, 2_000),
                    )
                  } else {
                    await closePromise
                  }
                }
                if (closed || proc === undefined || proc.hasExited) {
                  this.releaseClaimedSession(proc, sid)
                  removeSessionArtifacts(this.home, sid)
                } else {
                  this.deferSessionCleanup(proc, sid)
                }
              }
            } else {
              if (conv.turn && outcome === 'error' && conv.turn.isActive) {
                if (conv.session?.process.alive) {
                  conv.session.process.cancel(conv.session.sessionId)
                }
                conv.turn.abandon('Stream terminated with error.')
              }
              let promptSettled = turnRef === undefined
              if (
                (outcome === 'aborted' || outcome === 'error') &&
                turnRef !== undefined &&
                !conv.needsRebuild
              ) {
                promptSettled = await settleWithTimeout(
                  turnRef.promptSettled.promise,
                  2_000,
                )
              }
              const hasSubstantiveOutput =
                attempt.emittedToolCall ||
                (turnRef?.stepHasSubstantiveText ?? false) ||
                (turnRef?.stepHasToolCall ?? false)
              const emittedReasoning =
                attempt.emittedReasoning ||
                (turnRef?.segmentHasThinking ?? false)
              if (outcome === 'completed') {
                conv.failedTurn = undefined
              } else {
                const canPreserveSession =
                  (!attempt.resumedParkedTurn ||
                    (attempt.deliveredParkedTools &&
                      !attempt.hadSteerBlocks)) &&
                  !hasSubstantiveOutput &&
                  !conv.needsRebuild &&
                  !conv.poisonedSignature &&
                  ((outcome === 'error' &&
                    (conv.turn === undefined ||
                      (conv.turn.failure !== undefined && promptSettled))) ||
                    (outcome === 'aborted' &&
                      !emittedReasoning &&
                      promptSettled))
                if (canPreserveSession) {
                  if (
                    attempt.resumedParkedTurn ||
                    attempt.retryingParkedDelivery
                  ) {
                    if (currentHistoryIds !== undefined) {
                      conv.failedTurn = {
                        committedIds: currentHistoryIds,
                        mode: 'parked-delivery',
                      }
                    }
                  } else {
                    if (attempt.updatedKnownIds)
                      conv.knownIds = attempt.priorKnownIds
                    if (
                      attempt.segmentLaunched &&
                      currentHistoryIds !== undefined
                    ) {
                      conv.failedTurn = {
                        committedIds: currentHistoryIds,
                        mode: 'prompt',
                      }
                    }
                  }
                  if (
                    attempt.priorKnownTools !== undefined &&
                    conv.session !== undefined
                  ) {
                    conv.session.knownTools.clear()
                    for (const [k, v] of attempt.priorKnownTools) {
                      conv.session.knownTools.set(k, v)
                    }
                  }
                } else {
                  const canAttemptRollback =
                    !conv.poisonedSignature &&
                    !conv.needsRebuild &&
                    promptSettled &&
                    conv.session !== undefined &&
                    currentHistoryIds !== undefined &&
                    (!attempt.resumedParkedTurn ||
                      (attempt.deliveredParkedTools &&
                        !attempt.hadSteerBlocks)) &&
                    resolveSessionDbPath(this.home, conv.session.sessionId)
                      .kind === 'ok'
                  let rollbackState: FailedTurnState | undefined
                  if (canAttemptRollback) {
                    if (
                      attempt.resumedParkedTurn &&
                      attempt.deliveredParkedTools &&
                      attempt.preDeliverCursors !== null
                    ) {
                      const rollbackCursors = resolveStepRollbackCursors(
                        this.home,
                        conv.session!.sessionId,
                        attempt.preDeliverCursors,
                      )
                      if (rollbackCursors !== null) {
                        rollbackState = {
                          committedIds: currentHistoryIds!,
                          mode: 'parked-delivery',
                          rollbackCursors,
                        }
                      }
                    } else if (
                      attempt.retryingParkedDelivery &&
                      attempt.prePromptCursors !== null
                    ) {
                      rollbackState = {
                        committedIds: currentHistoryIds!,
                        mode: 'parked-delivery',
                        rollbackCursors: {
                          lastStepIdx: attempt.prePromptCursors.lastStepIdx,
                          lastGenMetaIdx:
                            attempt.prePromptCursors.nextMetaIdx - 1,
                          lastExecMetaIdx:
                            attempt.prePromptCursors.lastExecMetaIdx,
                        },
                      }
                    } else if (
                      !attempt.resumedParkedTurn &&
                      !attempt.retryingParkedDelivery &&
                      attempt.prePromptCursors !== null
                    ) {
                      conv.knownIds = attempt.priorKnownIds ?? []
                      rollbackState = {
                        committedIds: currentHistoryIds!,
                        mode: 'prompt',
                        rollbackCursors: {
                          lastStepIdx: attempt.prePromptCursors.lastStepIdx,
                          lastGenMetaIdx:
                            attempt.prePromptCursors.nextMetaIdx - 1,
                          lastExecMetaIdx:
                            attempt.prePromptCursors.lastExecMetaIdx,
                        },
                      }
                    }
                  }
                  if (rollbackState !== undefined) {
                    conv.failedTurn = rollbackState
                    for (const id of attempt.emittedToolCallIds) {
                      conv.issuedIds.delete(id)
                    }
                    if (
                      attempt.priorKnownTools !== undefined &&
                      conv.session !== undefined
                    ) {
                      conv.session.knownTools.clear()
                      for (const [k, v] of attempt.priorKnownTools) {
                        conv.session.knownTools.set(k, v)
                      }
                    }
                  } else {
                    conv.needsRebuild = true
                    conv.failedTurn = undefined
                  }
                }
              }
              if (conv.turn && !conv.turn.isActive) conv.turn = undefined
              if (
                outcome === 'completed' &&
                !handedOffToolCalls &&
                !conv.needsRebuild &&
                conv.failedTurn === undefined &&
                conv.session !== undefined &&
                conv.turn === undefined
              ) {
                const cp = this.buildCheckpoint(conv)
                if (cp !== undefined) {
                  conv.lastCleanCheckpoint = cp
                }
              }
            }
          }
        } finally {
          release()
        }
      }
    } catch (err) {
      outcome = 'error'
      const mapped = mapError(err, {
        runtimeDisposing: this.lifecycle !== 'active',
      })
      if (mapped !== err) this.logClassifiedFailure(mapped, err, 'stream')
      throw mapped
    } finally {
      this.activeStreams--
      if (!ephemeral) {
        this.lastTurn = {
          model: options.model,
          effort: chosenEffort,
          steps: turnRef?.steps ?? 0,
          outcome,
          durationMs: Math.max(0, this.monotonicNow() - startedAt),
          usage: turnRef?.usage,
          at: new Date().toISOString(),
        }
      }
    }
  }

  private launchPromptSegment(
    conv: Conversation,
    turn: AcpTurn,
    proc: AcpProcess,
    session: LiveSession,
    blocks: AcpPromptBlock[],
    preCursors?: SessionCursors | null,
  ): void {
    const segmentToken = turn.claimSegment()
    const settled = turn.promptSettled
    let settledOk = false
    void this.runPromptSegment(
      conv,
      turn,
      proc,
      session,
      blocks,
      segmentToken,
      preCursors,
    )
      .then((ok) => {
        settledOk = ok
      })
      .catch((error) => {
        if (!turn.isCurrentSegment(segmentToken)) return
        const reachedModel =
          turn.segmentHasOutput ||
          turn.segmentHasBannerText ||
          turn.segmentHasThinking ||
          turn.segmentHasToolCall
        const mapped = mapError(error, {
          reachedModel,
          runtimeDisposing: this.lifecycle !== 'active',
        })
        if (mapped.needsRebuild && conv.session === session) {
          conv.needsRebuild = true
        }
        if (mapped.poisonedSignature && conv.session === session) {
          conv.poisonedSignature = true
        }
        this.recordRetryCooldown(session.model, mapped)
        this.logClassifiedFailure(mapped, error, 'rpc:prompt')
        if (!turn.isActive) return
        if (segmentToken > 1 && proc.alive) proc.cancel(session.sessionId)
        turn.fail(mapped)
      })
      .finally(() => {
        settled.resolve(settledOk)
      })
  }

  private async runPromptSegment(
    conv: Conversation,
    turn: AcpTurn,
    proc: AcpProcess,
    session: LiveSession,
    blocks: AcpPromptBlock[],
    segmentToken: number,
    preCursors?: SessionCursors | null,
  ): Promise<boolean> {
    const cursors =
      preCursors !== undefined
        ? preCursors
        : readSessionCursors(this.home, session.sessionId)
    if (turn.turnStartCursors === undefined) {
      turn.turnStartCursors = cursors
    }
    turn.metaFloorIdx =
      cursors === null
        ? null
        : session.metaFloorIdx === null
          ? cursors.nextMetaIdx
          : Math.max(session.metaFloorIdx, cursors.nextMetaIdx)
    turn.lastStepIdx = cursors === null ? null : cursors.lastStepIdx
    turn.estimatedContextTokens = undefined

    let rpcResult: AcpPromptResult | undefined
    let rpcError: unknown
    try {
      rpcResult = await proc.prompt(session.sessionId, blocks)
    } catch (err) {
      rpcError = err
    }

    if (!turn.isCurrentSegment(segmentToken)) {
      if (rpcError === undefined && rpcResult !== undefined && turn.isActive) {
        turn.recordSupersededUsage(rpcResult.usage)
      }
      return rpcError === undefined
    }

    turn.markSegmentRpcSettled(segmentToken)
    turn.flushSegmentText()

    return this.settleTurnSegment(conv, turn, proc, session, {
      segmentToken,
      rpcResult,
      rpcError,
      stallError: turn.stallError,
    })
  }

  private async settleTurnSegment(
    conv: Conversation,
    turn: AcpTurn,
    proc: AcpProcess,
    session: LiveSession,
    params: {
      segmentToken?: number
      rpcResult?: AcpPromptResult
      rpcError?: unknown
      stallError?: LlmError
    },
  ): Promise<boolean> {
    const { segmentToken, rpcResult, rpcError, stallError } = params

    if (turn.isSettledTerminal) return false

    const firstDbPathKind = resolveSessionDbPath(
      this.home,
      session.sessionId,
    ).kind
    const firstTurnData = this.harvestSessionTurnData(session, {
      turn,
      lastStepIdx: turn.lastStepIdx,
      checkStepsError: true,
      updateTurnEstimate: false,
    })

    const hasCompletePlannerProof = (
      kind: 'ok' | 'missing' | 'invalid',
      data: SessionTurnData | undefined,
    ): boolean => {
      const lastStep = data?.lastSignificantStep
      if (
        kind !== 'ok' ||
        data === undefined ||
        data.segmentState !== 'complete' ||
        lastStep?.stepType !== STEP_TYPE.PLANNER_RESPONSE ||
        lastStep.status !== STEP_STATUS.DONE
      ) {
        return false
      }
      if (
        rpcResult?.stopReason === 'end_turn' ||
        rpcResult?.stopReason === 'refusal'
      ) {
        return (
          lastStep.stopReason === STOP_REASON.STOP_PATTERN ||
          lastStep.stopReason === STOP_REASON.CONTENT_FILTER
        )
      }
      if (rpcResult?.stopReason === 'max_tokens') {
        return lastStep.stopReason === STOP_REASON.MAX_TOKENS
      }
      return false
    }

    const hasContradictoryHiddenError =
      firstTurnData?.hiddenError !== undefined &&
      turn.segmentHasSubstantiveText &&
      (rpcResult?.stopReason === 'end_turn' ||
        rpcResult?.stopReason === 'refusal' ||
        rpcResult?.stopReason === 'max_tokens')

    const missingOrContradictory =
      this.lifecycle === 'active' &&
      !this.shutdown.signal.aborted &&
      !turn.isCancelled &&
      (firstTurnData?.hiddenError === undefined
        ? !hasCompletePlannerProof(firstDbPathKind, firstTurnData)
        : hasContradictoryHiddenError)

    let dbPathKind = firstDbPathKind
    let turnData = firstTurnData

    if (missingOrContradictory) {
      await new Promise<void>((resolve) => setImmediate(resolve))
      if (segmentToken !== undefined && !turn.isCurrentSegment(segmentToken)) {
        if (rpcError === undefined && rpcResult !== undefined && turn.isActive) {
          turn.recordSupersededUsage(rpcResult.usage)
        }
        return rpcError === undefined
      }
      if (turn.isSettledTerminal) return false
      const rereadDbPathKind = resolveSessionDbPath(
        this.home,
        session.sessionId,
      ).kind
      const rereadTurnData = this.harvestSessionTurnData(session, {
        turn,
        lastStepIdx: turn.lastStepIdx,
        checkStepsError: true,
        updateTurnEstimate: false,
      })

      if (firstTurnData?.hiddenError === undefined) {
        dbPathKind = rereadDbPathKind
        turnData = rereadTurnData
      } else {
        const firstStepIdx = firstTurnData.lastSignificantStep?.idx
        const rereadStepIdx = rereadTurnData?.lastSignificantStep?.idx
        const cursorsConsistent =
          rereadTurnData?.cursors !== undefined &&
          (firstTurnData.cursors === undefined ||
            (rereadTurnData.cursors.lastStepIdx >=
              firstTurnData.cursors.lastStepIdx &&
              rereadTurnData.cursors.nextMetaIdx >=
                firstTurnData.cursors.nextMetaIdx &&
              rereadTurnData.cursors.lastExecMetaIdx >=
                firstTurnData.cursors.lastExecMetaIdx))
        const rereadHasNewerOrSameFailure =
          rereadDbPathKind === 'ok' &&
          rereadTurnData?.hiddenError !== undefined &&
          (firstStepIdx === undefined ||
            (rereadStepIdx !== undefined &&
              (rereadStepIdx > firstStepIdx ||
                (rereadStepIdx === firstStepIdx && cursorsConsistent))))
        const rereadProvesRecovered =
          rereadTurnData?.hiddenError === undefined &&
          hasCompletePlannerProof(rereadDbPathKind, rereadTurnData) &&
          firstStepIdx !== undefined &&
          rereadStepIdx !== undefined &&
          rereadStepIdx > firstStepIdx &&
          cursorsConsistent &&
          rereadTurnData!.cursors!.lastStepIdx >= rereadStepIdx
        if (rereadHasNewerOrSameFailure || rereadProvesRecovered) {
          dbPathKind = rereadDbPathKind
          turnData = rereadTurnData
        }
      }
    }

    if (turnData?.estimatedTokensUsed !== undefined) {
      turn.estimatedContextTokens = turnData.estimatedTokensUsed
    }

    const reachedModel =
      turn.segmentHasSubstantiveText ||
      turn.segmentHasBannerText ||
      turn.segmentHasThinking ||
      turn.segmentHasToolCall ||
      turnData?.reachedModel === true
    const mappedRpcError =
      rpcError !== undefined
        ? mapError(rpcError, {
            reachedModel,
            runtimeDisposing: this.lifecycle !== 'active',
          })
        : undefined

    const observation: SegmentObservation = {
      aborted: turn.isCancelled,
      rpcStopReason: rpcResult?.stopReason,
      rpcError: mappedRpcError,
      stallError,
      turnData,
      dbPathKind,
      preCursorsUnavailable: turn.lastStepIdx === null,
      hasPendingToolBatch: turn.parked.size > 0,
      toolBatchPublished: turn.hasPublishedToolBatch,
      segmentHasSubstantiveText: turn.segmentHasSubstantiveText,
      segmentHasBannerText: turn.segmentHasBannerText,
      segmentHasThinking: turn.segmentHasThinking,
      segmentHasToolCall: turn.segmentHasToolCall,
      stepHasSubstantiveText: turn.stepHasSubstantiveText,
      stepHasToolCall: turn.stepHasToolCall,
      continuations: turn.continuations,
      maxContinuations: conv.ephemeral
        ? 0
        : this.host.config.longDecodeContinuations,
      outOfOrderObserved: turn.outOfOrderObserved,
    }
    const settlement = settleSegment(observation)
    turn.latestSettlement = settlement

    if (settlement.needsIsolation) {
      proc.detachListener(session.sessionId)
      if (conv.session === session) {
        conv.needsRebuild = true
      }
    }

    if (settlement.kind === 'aborted') {
      if (turn.isActive) turn.abandon('Request aborted.')
      return false
    }

    if (settlement.kind === 'error') {
      const mapped = settlement.error!
      if (mapped.needsRebuild && conv.session === session) {
        conv.needsRebuild = true
      }
      if (mapped.poisonedSignature && conv.session === session) {
        conv.poisonedSignature = true
      }
      this.recordRetryCooldown(session.model, mapped)
      this.logClassifiedFailure(
        mapped,
        rpcError ?? stallError,
        turnData?.hiddenError !== undefined ? 'sqlite_step' : 'rpc:prompt',
      )
      if (
        segmentToken !== undefined &&
        segmentToken > 1 &&
        proc.alive
      ) {
        proc.cancel(session.sessionId)
      }
      if (turn.isActive) turn.fail(mapped)
      return false
    }

    if (turn.isActive) {
      turn.segmentDone(rpcResult!, settlement, observation)
    }
    return true
  }

  private harvestSessionTurnData(
    session: LiveSession,
    options: {
      turn?: AcpTurn
      lastStepIdx?: number | null
      checkStepsError?: boolean
      updateTurnEstimate?: boolean
    },
  ): SessionTurnData | undefined {
    if (this.lifecycle !== 'active') return undefined
    const data = readSessionTurnData(this.home, session.sessionId, {
      metaFloorIdx: null,
      turnMetaFloorIdx: options.turn?.metaFloorIdx ?? null,
      lastStepIdx: options.lastStepIdx,
      checkStepsError: options.checkStepsError,
    })
    if (data === undefined) return undefined
    if (
      options.updateTurnEstimate !== false &&
      options.turn !== undefined &&
      data.estimatedTokensUsed !== undefined
    ) {
      options.turn.estimatedContextTokens = data.estimatedTokensUsed
    }
    return data
  }

  private async selectModelAndEffort(
    proc: AcpProcess,
    session: LiveSession,
    model: string,
    requestedEffort: Effort | undefined,
  ): Promise<Effort> {
    if (session.model !== model) {
      const updated = await proc.setConfigOption(
        session.sessionId,
        'model',
        model,
      )
      if (Array.isArray(updated)) {
        session.configOptions = updated
        if (this.catalog.observe(updated)) this.host.onModelsChanged()
      }
      session.model = model
      const cursors = readSessionCursors(this.home, session.sessionId)
      session.metaFloorIdx = cursors === null ? null : cursors.nextMetaIdx
    }
    const catalogEfforts = this.catalog.effortsFor(model)
    const sessionEfforts =
      offeredEffortsFrom(
        findConfigOption(session.configOptions, 'thought_level'),
      ) ?? []
    const offered =
      catalogEfforts.length > 0 ? catalogEfforts : sessionEfforts
    const desired = requestedEffort ?? this.host.config.defaultEffort
    const chosen =
      offered.length > 0 ? nearestEffort(desired, offered) : desired
    if (
      this.catalog.supportsEffortSelection(model) &&
      offered.length > 0 &&
      session.effort !== chosen
    ) {
      const updated = await proc.setConfigOption(
        session.sessionId,
        'thought_level',
        chosen,
      )
      if (Array.isArray(updated)) {
        session.configOptions = updated
      }
      session.effort = chosen
    }
    return chosen
  }

  private async resumeSession(
    conv: Conversation,
    resumable: ResumableSession,
    tools: readonly BridgeTool[],
    proc: AcpProcess,
    system?: string,
  ): Promise<boolean> {
    if (this.isSessionBlockedForReuse(conv, resumable.sessionId)) {
      this.host.log.warn(
        `runtime: skipping session/resume for ${resumable.sessionId} (ownership unavailable); falling back to session/new`,
      )
      return false
    }
    try {
      await this.establishSession(conv, tools, proc, system, resumable)
      return true
    } catch (error) {
      if (error instanceof SessionBlockedError) {
        this.host.log.warn(
          `runtime: skipping session/resume for ${resumable.sessionId} (ownership unavailable); falling back to session/new`,
        )
        this.clearSession(conv)
        return false
      }
      if (error instanceof JsonRpcRemoteError) {
        this.host.log.warn(
          `runtime: session/resume failed for ${resumable.sessionId} (${error.message}); falling back to session/new`,
        )
        this.clearSession(conv)
        this.removeUncheckpointedArtifacts(resumable.sessionId)
        return false
      }
      throw error
    }
  }

  private async openFreshSessionBlocks(
    conv: Conversation,
    key: string,
    tools: readonly BridgeTool[],
    proc: AcpProcess,
    split: ReturnType<typeof splitSystem>,
    systemHash: string,
  ): Promise<AcpPromptBlock[]> {
    const { history, input } = splitTrailingInput(split.messages)
    const blocks = replayPrompt(history, input)
    this.assertSendableBlocks(blocks)
    const hasHistory =
      history.length > 0 &&
      blocks[0]?.type === 'text' &&
      blocks[0].text.startsWith('<conversation_history>')
    await this.ensureCapacity(key)
    const prevCheckpoint = conv.lastCleanCheckpoint
    try {
      conv.lastCleanCheckpoint = undefined
      await this.establishSession(
        conv,
        tools,
        proc,
        split.system,
        undefined,
        hasHistory,
      )
    } catch (error) {
      if (
        prevCheckpoint !== undefined &&
        conv.lastCleanCheckpoint === undefined &&
        resolveSessionDbPath(this.home, prevCheckpoint.acpSessionId).kind ===
          'ok'
      ) {
        conv.lastCleanCheckpoint = prevCheckpoint
      }
      throw error
    } finally {
      this.pendingSessionSlots.delete(key)
    }
    conv.systemHash = systemHash
    conv.needsRebuild = false
    conv.poisonedSignature = false
    return blocks
  }

  private buildCheckpoint(conv: Conversation): SessionCheckpoint | undefined {
    const session = conv.session
    if (
      session === undefined ||
      conv.inUse ||
      conv.turn?.isActive ||
      conv.needsRebuild ||
      conv.failedTurn !== undefined ||
      conv.systemHash === undefined ||
      conv.knownIds === undefined
    ) {
      return undefined
    }
    const cursors = readSessionCursors(this.home, session.sessionId)
    if (cursors === null || cursors.lastStepIdx < 0) return undefined
    if (!session.toolsSidecarWritten) {
      if (
        !writeSessionToolsSidecar(
          this.home,
          session.sessionId,
          session.advertisedTools,
        )
      ) {
        return undefined
      }
      session.toolsSidecarWritten = true
    }
    return {
      version: 1,
      acpSessionId: session.sessionId,
      lastStepIdx: cursors.lastStepIdx,
      lastGenMetaIdx: cursors.nextMetaIdx - 1,
      lastExecMetaIdx: cursors.lastExecMetaIdx,
      systemHash: conv.systemHash,
      knownIds: [...conv.knownIds],
      issuedIds: [...conv.issuedIds],
      toolsDigest: digest(session.advertisedTools),
      knownTools: Object.fromEntries(session.knownTools),
      ...(session.model !== undefined ? { model: session.model } : {}),
      ...(session.effort !== undefined ? { effort: session.effort } : {}),
      hasHistory: session.hasHistory,
    }
  }

  private async restoreFromCheckpoint(
    conv: Conversation,
    checkpoint: SessionCheckpoint,
    tools: readonly BridgeTool[],
    proc: AcpProcess,
    split: ReturnType<typeof splitSystem>,
    systemHash: string,
    historyIds: readonly string[],
  ): Promise<
    { blocks: AcpPromptBlock[]; priorKnownTools: Map<string, string> } | undefined
  > {
    if (checkpoint.systemHash !== systemHash) return undefined
    if (!hasPrefix(historyIds, checkpoint.knownIds)) return undefined
    if (resolveSessionDbPath(this.home, checkpoint.acpSessionId).kind !== 'ok') {
      return undefined
    }
    if (this.isSessionBlockedForReuse(conv, checkpoint.acpSessionId)) {
      return undefined
    }
    const advertisedTools =
      checkpoint.advertisedTools ??
      readSessionToolsSidecar(this.home, checkpoint.acpSessionId)
    if (advertisedTools === undefined) return undefined
    if (
      checkpoint.toolsDigest !== undefined &&
      digest(advertisedTools) !== checkpoint.toolsDigest
    ) {
      return undefined
    }
    const cpIssued = new Set(checkpoint.issuedIds)
    let rest = split.messages.slice(checkpoint.knownIds.length)
    let skip = 0
    while (
      skip < rest.length &&
      this.isOwn(cpIssued, rest[skip] as RequestMessage)
    ) {
      const msg = rest[skip] as RequestMessage
      skip++
      if (
        this.isOwnAssistant(msg) &&
        !msg.content.some((b) => b.type === 'tool-call')
      ) {
        break
      }
    }
    rest = rest.slice(skip)
    if (rest.length === 0) return undefined

    let blocks: AcpPromptBlock[]
    if (rest.every((m) => m.role === 'user' || m.role === 'system')) {
      blocks = inputPrompt(rest)
    } else {
      const { history: tailHistory, input: tailInput } =
        splitTrailingInput(rest)
      blocks = replayPrompt(tailHistory, tailInput)
      if (
        !checkpoint.hasHistory &&
        blocks.length > 0 &&
        blocks[0]!.type === 'text' &&
        blocks[0]!.text.startsWith('<conversation_history>')
      ) {
        blocks.unshift({
          type: 'text',
          text: 'The <conversation_history> block below summarizes the turns since your last checkpoint; continue from the latest user input.\n\n',
        })
      }
    }
    this.assertSendableBlocks(blocks)

    await this.ensureCapacity(conv.key)
    const forkState = {
      forkedSid: undefined as string | undefined,
      forkedClosed: false,
      openCompleted: false,
    }
    try {
      this.dropResumableSession(conv.key)
      const advertisedToolDigests = new Map(
        advertisedTools.map((t) => [t.name, digest(t)]),
      )
      const knownTools =
        checkpoint.knownTools !== undefined
          ? new Map(Object.entries(checkpoint.knownTools))
          : new Map(advertisedToolDigests)

      await this.openSessionWithTenant(conv, proc, {
        system: split.system,
        hasHistory: checkpoint.hasHistory,
        advertisedTools,
        advertisedToolDigests,
        knownTools,
        excludeSid: checkpoint.acpSessionId,
        fallbackModel: checkpoint.model,
        fallbackEffort: checkpoint.effort,
        metaFloorIdx: checkpoint.lastGenMetaIdx + 1,
        open: (ctx) =>
          this.forkTruncateAndResume(
            proc,
            checkpoint.acpSessionId,
            checkpoint,
            ctx,
            forkState,
          ),
      })

      conv.systemHash = checkpoint.systemHash
      conv.knownIds = [...checkpoint.knownIds]
      conv.failedTurn = undefined
      conv.issuedIds = new Set(checkpoint.issuedIds)
      conv.needsRebuild = false
      conv.poisonedSignature = false
      conv.lastCleanCheckpoint = checkpoint
      touchSessionDb(this.home, checkpoint.acpSessionId)

      const priorKnownTools = new Map(conv.session!.knownTools)
      const toolDelta = consumeToolDelta(conv.session!, tools)
      if (toolDelta.length > 0) {
        blocks.unshift({ type: 'text', text: `${toolDelta}\n\n` })
      }
      return { blocks, priorKnownTools }
    } catch (error) {
      await this.cleanupAbandonedFork(
        conv,
        proc,
        checkpoint.acpSessionId,
        forkState,
      )
      this.host.log.warn(
        `runtime: checkpoint restore failed for ${checkpoint.acpSessionId} (${error instanceof Error ? error.message : String(error)}); falling back to session/new`,
      )
      return undefined
    } finally {
      this.pendingSessionSlots.delete(conv.key)
    }
  }

  private canTruncateInPlace(conv: Conversation, targetSid: string): boolean {
    if (this.isSessionBlockedForReuse(conv, targetSid)) return false
    if (this.checkpointedAcpIds.has(targetSid)) return false
    for (const other of this.conversations.values()) {
      if (other === conv) continue
      if (
        other.session?.sessionId === targetSid ||
        other.lastCleanCheckpoint?.acpSessionId === targetSid
      ) {
        return false
      }
    }
    for (const list of this.stagedCheckpoints.values()) {
      for (const staged of list) {
        if (staged.acpSessionId === targetSid) return false
      }
    }
    return true
  }

  private async forkTruncateAndResume(
    proc: AcpProcess,
    sourceSid: string,
    cursors: TruncateSessionCursors,
    ctx: {
      cwd: string
      mcpServers: {
        type: 'http'
        name: string
        url: string
        headers: { name: string; value: string }[]
      }[]
      _meta?: {
        antigravity: {
          systemPrompt: { append: string }
        }
      }
      listener: AcpSessionListener
    },
    forkState: {
      forkedSid: string | undefined
      forkedClosed: boolean
      openCompleted: boolean
    },
  ): Promise<AcpSessionResult> {
    const { cwd, mcpServers, _meta, listener } = ctx
    const forked = await this.openClaimed(proc, sourceSid, 'fork', () =>
      proc.forkSession(
        { sessionId: sourceSid, cwd, mcpServers, ...(_meta ? { _meta } : {}) },
        listener,
        SESSION_TIMEOUT_MS,
      ),
    )
    await this.claimCreatedSession(proc, forked.sessionId)
    forkState.forkedSid = forked.sessionId
    forkState.forkedClosed = false
    const forkedCursors = readSessionCursors(this.home, forked.sessionId)
    if (
      forkedCursors === null ||
      forkedCursors.lastStepIdx < cursors.lastStepIdx
    ) {
      throw new Error('Forked session DB is missing or incomplete')
    }
    const needsTruncate =
      forkedCursors.lastStepIdx > cursors.lastStepIdx ||
      forkedCursors.nextMetaIdx - 1 > cursors.lastGenMetaIdx ||
      forkedCursors.lastExecMetaIdx > cursors.lastExecMetaIdx
    if (!needsTruncate) {
      forkState.openCompleted = true
      return forked
    }
    const closed = await proc.closeSession(forked.sessionId)
    if (!closed) {
      throw new Error('Failed to close forked session before truncation')
    }
    forkState.forkedClosed = true
    if (!truncateSessionDb(this.home, forked.sessionId, cursors)) {
      throw new Error(
        `Failed to truncate forked session DB ${forked.sessionId}`,
      )
    }
    forkState.forkedClosed = false
    const resumed = await proc.resumeSession(
      {
        sessionId: forked.sessionId,
        cwd,
        mcpServers,
        ...(_meta !== undefined ? { _meta } : {}),
      },
      listener,
      SESSION_TIMEOUT_MS,
    )
    forkState.openCompleted = true
    return resumed
  }

  private async cleanupAbandonedFork(
    conv: Conversation,
    proc: AcpProcess,
    sourceSid: string,
    forkState: {
      forkedSid: string | undefined
      forkedClosed: boolean
      openCompleted: boolean
    },
  ): Promise<void> {
    const { forkedSid, forkedClosed, openCompleted } = forkState
    if (
      forkedSid === undefined ||
      forkedSid === sourceSid ||
      openCompleted ||
      conv.session?.sessionId === forkedSid
    ) {
      return
    }
    if (proc.hasExited) {
      this.releaseClaimedSession(proc, forkedSid)
      removeSessionArtifacts(this.home, forkedSid)
    } else if (!this.deferredCleanupByProc.get(proc)?.has(forkedSid)) {
      const closed = forkedClosed
        ? true
        : await proc.closeSession(forkedSid).catch(() => false)
      if (closed || proc.hasExited) {
        this.releaseClaimedSession(proc, forkedSid)
        removeSessionArtifacts(this.home, forkedSid)
      } else {
        this.deferSessionCleanup(proc, forkedSid)
      }
    }
  }

  private async rollbackAndResumeSession(
    conv: Conversation,
    proc: AcpProcess,
    options: {
      sourceSid: string
      cursors: TruncateSessionCursors
      system?: string
      hasHistory: boolean
      advertisedTools: readonly BridgeTool[]
      advertisedToolDigests: Map<string, string>
      knownTools: Map<string, string>
    },
  ): Promise<boolean> {
    if (resolveSessionDbPath(this.home, options.sourceSid).kind !== 'ok') {
      return false
    }
    if (this.isSessionBlockedForReuse(conv, options.sourceSid)) {
      return false
    }
    const inPlace = this.canTruncateInPlace(conv, options.sourceSid)
    const forkState = {
      forkedSid: undefined as string | undefined,
      forkedClosed: false,
      openCompleted: false,
    }
    try {
      await this.openSessionWithTenant(conv, proc, {
        system: options.system,
        hasHistory: options.hasHistory,
        advertisedTools: options.advertisedTools,
        advertisedToolDigests: options.advertisedToolDigests,
        knownTools: options.knownTools,
        excludeSid: options.sourceSid,
        fallbackModel: undefined,
        fallbackEffort: undefined,
        metaFloorIdx: options.cursors.lastGenMetaIdx + 1,
        open: async (ctx) => {
          if (!inPlace) {
            return this.forkTruncateAndResume(
              proc,
              options.sourceSid,
              options.cursors,
              ctx,
              forkState,
            )
          }
          const { cwd, mcpServers, _meta, listener } = ctx
          this.claimSession(proc, options.sourceSid)
          if (!truncateSessionDb(this.home, options.sourceSid, options.cursors)) {
            this.releaseClaimedSession(proc, options.sourceSid)
            throw new Error(
              `Failed to truncate session DB ${options.sourceSid} for rollback`,
            )
          }
          try {
            return await proc.resumeSession(
              {
                sessionId: options.sourceSid,
                cwd,
                mcpServers,
                ...(_meta !== undefined ? { _meta } : {}),
              },
              listener,
              SESSION_TIMEOUT_MS,
            )
          } catch (error) {
            if (error instanceof JsonRpcRemoteError || proc.hasExited) {
              this.releaseClaimedSession(proc, options.sourceSid)
            }
            throw error
          }
        },
      })
      return true
    } catch (error) {
      await this.cleanupAbandonedFork(conv, proc, options.sourceSid, forkState)
      this.host.log.warn(
        `runtime: step rollback failed for ${options.sourceSid} (${error instanceof Error ? error.message : String(error)}); falling back`,
      )
      return false
    }
  }

  private async openSessionWithTenant(
    conv: Conversation,
    proc: AcpProcess,
    options: {
      system?: string
      hasHistory: boolean
      advertisedTools: readonly BridgeTool[]
      advertisedToolDigests: Map<string, string>
      knownTools: Map<string, string>
      excludeSid?: string
      fallbackModel?: string
      fallbackEffort?: Effort
      metaFloorIdx: number | null
      open: (ctx: {
        cwd: string
        mcpServers: {
          type: 'http'
          name: string
          url: string
          headers: { name: string; value: string }[]
        }[]
        _meta?: {
          antigravity: {
            systemPrompt: { append: string }
          }
        }
        listener: AcpSessionListener
      }) => Promise<AcpSessionResult>
    },
  ): Promise<void> {
    try {
      syncOAuthToken(this.home)
    } catch (error) {
      this.host.log.warn(
        `runtime: OAuth token sync skipped: ${error instanceof Error ? error.message : String(error)}`,
      )
    }
    const oldSid = conv.session?.sessionId
    const oldProc = conv.session?.process
    this.clearSession(conv)
    if (oldSid !== undefined) {
      const closed =
        oldProc === undefined || oldProc.hasExited
          ? true
          : await oldProc.closeSession(oldSid).catch(() => false)
      if (closed || oldProc === undefined || oldProc.hasExited) {
        this.releaseClaimedSession(oldProc, oldSid)
        if (oldSid !== options.excludeSid) {
          this.removeUncheckpointedArtifacts(oldSid)
        }
      } else {
        if (oldSid === options.excludeSid) {
          throw new Error(
            `Failed to close live session ${oldSid} before checkpoint fork`,
          )
        }
        this.deferSessionCleanup(oldProc, oldSid)
      }
    }

    const exposeMcp = !(conv.ephemeral && options.advertisedTools.length === 0)
    if (exposeMcp) {
      if (this.lifecycle !== 'active') {
        throw new LlmError(
          'Antigravity ACP runtime is disposed.',
          'PROVIDER_ERROR',
        )
      }
      await this.bridge.start()
    }

    const tenantKey = randomBytes(16).toString('hex')
    let mcpServers: {
      type: 'http'
      name: string
      url: string
      headers: { name: string; value: string }[]
    }[] = []
    if (exposeMcp) {
      const tenantSecret = randomBytes(24).toString('hex')
      this.tenants.set(tenantKey, {
        conv,
        secret: tenantSecret,
        advertisedTools: options.advertisedTools,
        mcpSeen: false,
      })
      mcpServers = [
        {
          type: 'http' as const,
          name: MCP_SERVER_NAME,
          url: `${this.bridge.url}/${tenantKey}`,
          headers: [{ name: 'Authorization', value: `Bearer ${tenantSecret}` }],
        },
      ]
    }
    const cwd = this.preflight?.workspace ?? this.home
    const append = bridgeSystemPrompt(options.system, {
      hasHistory: options.hasHistory,
      hasTools: exposeMcp,
    })
    const _meta =
      append.length > 0
        ? {
            antigravity: {
              systemPrompt: { append },
            },
          }
        : undefined
    const listener: AcpSessionListener = {
      onUpdate: (update: AcpSessionUpdate) => {
        const session = conv.session
        if (!session || session.tenantKey !== tenantKey) return
        if (
          update.sessionUpdate === 'config_option_update' &&
          Array.isArray(update.configOptions)
        ) {
          session.configOptions = update.configOptions
          if (this.catalog.observe(update.configOptions))
            this.host.onModelsChanged()
        }
        recordReportedToolCall(session, update)
        conv.turn?.onUpdate(update)
      },
      onPermission: exposeMcp
        ? (request: AcpPermissionRequest) =>
            conv.session?.tenantKey === tenantKey
              ? this.answerPermission(conv, request)
              : ({ outcome: 'cancelled' } as const)
        : () => ({ outcome: 'cancelled' } as const),
    }

    let active: AcpSessionResult
    try {
      active = await options.open({ cwd, mcpServers, _meta, listener })
    } catch (error) {
      if (exposeMcp) {
        this.tenants.delete(tenantKey)
        this.bridge.forgetTenant(tenantKey)
      }
      throw error
    }

    if (this.lifecycle !== 'active' || proc.hasExited || !proc.alive) {
      if (exposeMcp) {
        this.tenants.delete(tenantKey)
        this.bridge.forgetTenant(tenantKey)
      }
      const closed = proc.hasExited
        ? true
        : await proc.closeSession(active.sessionId).catch(() => false)
      const canDelete =
        active.sessionId !== options.excludeSid &&
        (conv.ephemeral ||
          this.lifecycle === 'active' ||
          !this.preserveOnDispose)
      if (closed || proc.hasExited) {
        this.releaseClaimedSession(proc, active.sessionId)
        if (canDelete) {
          if (conv.ephemeral) removeSessionArtifacts(this.home, active.sessionId)
          else this.removeUncheckpointedArtifacts(active.sessionId)
        }
      } else {
        if (canDelete) {
          this.deferSessionCleanup(proc, active.sessionId)
        }
      }
      if (this.lifecycle !== 'active') {
        throw new LlmError('Antigravity ACP runtime is disposed.', 'PROVIDER_ERROR', {
          kind: 'disposed',
          disposition: 'permanent',
        })
      }
      throw new LlmError(
        'Antigravity network error: ACP worker exited while opening session.',
        'TRANSPORT',
        { disposition: 'transient' },
      )
    }

    if (
      this.catalog.observe(
        active.configOptions,
        active.models?.availableModels,
        active._meta?.antigravity?.tier,
      )
    ) {
      this.host.onModelsChanged()
    }
    const modelOption = findConfigOption(active.configOptions, 'model')
    const levelOption = findConfigOption(active.configOptions, 'thought_level')
    conv.session = {
      sessionId: active.sessionId,
      process: proc,
      tenantKey,
      configOptions: active.configOptions ?? [],
      advertisedTools: options.advertisedTools,
      advertisedToolDigests: options.advertisedToolDigests,
      knownTools: options.knownTools,
      reportedToolCalls: new Map(),
      model: modelOption?.currentValue ?? options.fallbackModel,
      effort: asEffort(levelOption?.currentValue) ?? options.fallbackEffort,
      metaFloorIdx: options.metaFloorIdx,
      hasHistory: options.hasHistory,
      toolsSidecarWritten: false,
    }
  }

  private async establishSession(
    conv: Conversation,
    tools: readonly BridgeTool[],
    proc: AcpProcess,
    system?: string,
    resumable?: ResumableSession,
    hasHistory = resumable?.hasHistory ?? false,
  ): Promise<void> {
    if (resumable === undefined) this.dropResumableSession(conv.key)
    // On session/resume, keep the original frozen tool list so tools/list never
    // mutates the cached prefix; dormant tool changes travel via consumeToolDelta().
    const advertisedTools =
      resumable !== undefined ? resumable.advertisedTools : tools
    const advertisedToolDigests =
      resumable !== undefined
        ? new Map(resumable.advertisedToolDigests)
        : new Map(tools.map((t) => [t.name, digest(t)]))
    const knownTools =
      resumable !== undefined
        ? new Map(resumable.knownTools)
        : new Map(advertisedToolDigests)
    await this.openSessionWithTenant(conv, proc, {
      system,
      hasHistory,
      advertisedTools,
      advertisedToolDigests,
      knownTools,
      fallbackModel: resumable?.model,
      fallbackEffort: resumable?.effort,
      metaFloorIdx: resumable?.metaFloorIdx ?? 0,
      open: async ({ cwd, mcpServers, _meta, listener }) => {
        const params = {
          ...(resumable !== undefined
            ? { sessionId: resumable.sessionId }
            : {}),
          cwd,
          mcpServers,
          ...(_meta !== undefined ? { _meta } : {}),
        }
        if (resumable !== undefined) {
          return this.openClaimed(proc, resumable.sessionId, 'resume', () =>
            proc.resumeSession(params, listener, SESSION_TIMEOUT_MS),
          )
        }
        const created = await proc.newSession(params, listener, SESSION_TIMEOUT_MS)
        await this.claimCreatedSession(proc, created.sessionId)
        return created
      },
    })
    if (resumable !== undefined) {
      conv.systemHash = resumable.systemHash
      conv.knownIds = [...resumable.knownIds]
      conv.failedTurn = resumable.failedTurn
      conv.issuedIds = new Set(resumable.issuedIds)
      conv.needsRebuild = false
    } else {
      this.resetConversationTracking(conv)
    }
  }

  private answerPermission(
    conv: Conversation,
    request: AcpPermissionRequest,
  ): AcpPermissionOutcome {
    const session = conv.session
    if (!session || !conv.turn || !conv.turn.isActive) {
      return pickPermission(request.options, 'reject_once')
    }
    const tenant = this.tenants.get(session.tenantKey)
    const callId = request.toolCall?.toolCallId
    const reported = callId ? session.reportedToolCalls.get(callId) : undefined
    const reqMeta = structuredToolMeta(request.toolCall)
    const serverName = reported?.serverName ?? reqMeta.serverName
    const toolName = reported?.toolName ?? reqMeta.toolName
    const conflict =
      reported?.conflict === true ||
      reqMeta.conflict === true ||
      (reported?.serverName !== undefined &&
        reqMeta.serverName !== undefined &&
        reported.serverName !== reqMeta.serverName) ||
      (reported?.toolName !== undefined &&
        reqMeta.toolName !== undefined &&
        reported.toolName !== reqMeta.toolName) ||
      (reported?.kind !== undefined &&
        request.toolCall?.kind !== undefined &&
        reported.kind !== request.toolCall.kind)

    if (conflict) return pickPermission(request.options, 'reject_once')

    const effectiveKind = reported?.kind ?? request.toolCall?.kind
    const mcpVerified =
      tenant?.mcpSeen === true || this.bridge.hasHandshake(session.tenantKey)
    const isUnprefixedMcp =
      serverName === undefined &&
      mcpVerified &&
      (effectiveKind === undefined || effectiveKind === 'other')
    if (
      (serverName === MCP_SERVER_NAME || isUnprefixedMcp) &&
      toolName !== undefined
    ) {
      const allowed =
        toolName === CALL_TOOL_NAME ||
        session.advertisedToolDigests.has(toolName)
      return pickPermission(
        request.options,
        allowed ? 'allow_once' : 'reject_once',
      )
    }

    // Narrow probe allowance: identity-less `kind === 'other'` with empty input after MCP handshake.
    if (
      serverName === undefined &&
      toolName === undefined &&
      effectiveKind === 'other' &&
      isEmptyInput(request.toolCall?.rawInput) &&
      mcpVerified
    ) {
      return pickPermission(request.options, 'allow_once')
    }

    return pickPermission(request.options, 'reject_once')
  }

  private authorizeTenant(
    tenantKey: string | undefined,
    bearerToken: string | undefined,
  ): boolean {
    if (!tenantKey || !bearerToken) return false
    const tenant = this.tenants.get(tenantKey)
    if (!tenant) return false
    const a = Buffer.from(tenant.secret, 'utf8')
    const b = Buffer.from(bearerToken, 'utf8')
    return a.length === b.length && timingSafeEqual(a, b)
  }

  private bindCall(
    tenantKey: string | undefined,
  ): (request: BridgeCallRequest) => Promise<BridgeToolResult> {
    if (!tenantKey) return () => toolError('Missing tenant key.')
    const tenant = this.tenants.get(tenantKey)
    if (!tenant) return () => toolError('Unknown tenant.')
    const conv = tenant.conv
    const session =
      conv.session !== undefined && conv.session.tenantKey === tenantKey
        ? conv.session
        : undefined
    const turn =
      session !== undefined && conv.turn !== undefined && conv.turn.isActive
        ? conv.turn
        : undefined
    return (request) =>
      this.invokeBoundCall(request, { tenantKey, tenant, conv, session, turn })
  }

  private listTools(tenantKey: string | undefined): BridgeTool[] {
    if (!tenantKey) return []
    const tenant = this.tenants.get(tenantKey)
    if (!tenant) return []
    tenant.mcpSeen = true
    return [...tenant.advertisedTools, CALL_TOOL]
  }

  private callTool(request: BridgeCallRequest): Promise<BridgeToolResult> {
    return this.bindCall(request.tenantKey)(request)
  }

  private invokeBoundCall(
    request: BridgeCallRequest,
    bound: {
      readonly tenantKey: string
      readonly tenant: TenantBinding
      readonly conv: Conversation
      readonly session: LiveSession | undefined
      readonly turn: AcpTurn | undefined
    },
  ): Promise<BridgeToolResult> {
    if (!request.tenantKey || request.tenantKey !== bound.tenantKey) {
      return toolError('Missing or mismatched tenant key.')
    }
    const tenant = this.tenants.get(request.tenantKey)
    if (!tenant || tenant !== bound.tenant) {
      return toolError('Unknown tenant.')
    }
    const conv = tenant.conv
    if (conv !== bound.conv) {
      return toolError('Tenant conversation replaced.')
    }
    const session = conv.session
    if (
      session === undefined ||
      bound.session === undefined ||
      session !== bound.session ||
      session.tenantKey !== request.tenantKey
    ) {
      return toolError('Tenant session missing or replaced.')
    }
    if (
      request.acpSessionId !== undefined &&
      request.acpSessionId !== session.sessionId
    ) {
      return toolError('Tenant session mismatch.')
    }
    const turn = conv.turn
    if (
      turn === undefined ||
      bound.turn === undefined ||
      turn !== bound.turn ||
      !turn.isActive
    ) {
      return toolError('No harness turn is waiting for this tool call.')
    }
    if (request.signal.aborted) {
      return toolError('The agent cancelled this tool call.')
    }
    tenant.mcpSeen = true
    let name = request.name
    let args = request.arguments
    if (name === CALL_TOOL_NAME) {
      name =
        typeof request.arguments.name === 'string' ? request.arguments.name : ''
      if (
        request.arguments.arguments !== undefined &&
        !isRecord(request.arguments.arguments)
      ) {
        return toolError('Tool arguments must be a JSON object.')
      }
      args = isRecord(request.arguments.arguments)
        ? request.arguments.arguments
        : {}
    }
    if (name.length === 0 || !conv.toolNames.has(name)) {
      return toolError(`The harness has no tool named ${name}.`)
    }
    return turn.invokeTool(name, args, request.signal)
  }

  private async runPreflight(): Promise<PreflightResult> {
    if (this.preflight !== undefined && this.preflightFingerprint === undefined) {
      return this.preflight
    }
    const binary = resolveAgyBinary(this.host.config.command)
    const fp = binaryFingerprint(binary)
    if (this.preflight !== undefined && this.preflightFingerprint === fp) {
      return this.preflight
    }
    if (this.preflightPromise !== undefined) return this.preflightPromise
    const work = (async (): Promise<PreflightResult> => {
      if (this.host.config.requireDoorstop) {
        assertDoorstopAligned(binary)
      }
      const version = await readVersion(binary, this.host.runCommand)
      assertSupportedAgyVersion(version, binary)
      const workspace = prepareHome(
        this.home,
        undefined,
        undefined,
        (msg) => this.host.log.warn(msg),
        {
          cleanArtifacts:
            this.process === undefined &&
            this.resumableSessions.size === 0 &&
            this.parkingCount === 0 &&
            this.conversations.size === 0
              ? {
                  maxAgeMs: STALE_ARTIFACT_MAX_AGE_MS,
                  preserveIds: this.checkpointedAcpIds,
                }
              : false,
        },
      )
      const result: PreflightResult = {
        binary,
        version,
        home: this.home,
        workspace,
        logFile: join(this.home, `acp.${process.pid}.log`),
      }
      this.preflight = result
      this.preflightFingerprint = fp
      return result
    })()
    this.preflightPromise = work
    try {
      return await work
    } finally {
      if (this.preflightPromise === work) this.preflightPromise = undefined
    }
  }

  private async ensureProcess(): Promise<AcpProcess> {
    if (this.process?.alive) return this.process
    if (this.starting !== undefined) return this.starting
    this.state = 'starting'
    this.lastError = undefined
    const work = (async () => {
      const pre = await this.runPreflight()
      if (this.lifecycle !== 'active') {
        throw new LlmError('Antigravity ACP runtime is disposed.', 'PROVIDER_ERROR')
      }
      const argv = [
        pre.binary,
        'acp',
        '--gemini-dir',
        pre.home,
        '--app-data-dir',
        'agy',
        '--agent',
        BRIDGE_AGENT,
        '--process-per-session',
        '--disable-telemetry',
        '--log-file',
        pre.logFile,
      ]
      const proc = new AcpProcess({
        argv,
        cwd: pre.workspace,
        spawn: this.host.spawnAcp,
        clientName: 'acp-client',
        clientVersion: VERSION,
        log: (msg) => this.host.log.warn(msg),
      })
      void proc.exited.then(() => this.releaseClaimedForProc(proc))
      this.startingProc = proc
      proc.onExit((error) => {
        if (this.process === proc) {
          this.process = undefined
          this.state = 'idle'
        }
        for (const conv of this.conversations.values()) {
          if (conv.session?.process === proc) {
            const sid = conv.session.sessionId
            const turn = conv.turn
            if (
              turn !== undefined &&
              turn.isActive &&
              !turn.promptSettled.settled
            ) {
              // Defer fail and session teardown until runPromptSegment finishes
              // harvesting SQLite (e.g. step_type=17) and settles via settleSegment.
              void turn.promptSettled.promise.finally(() => {
                if (conv.session?.process !== proc) return
                this.clearSession(conv)
                this.deferSessionCleanup(proc, sid)
                conv.needsRebuild = true
                conv.failedTurn = undefined
              })
              continue
            }
            const hadActiveTurn = conv.inUse || turn?.isActive === true
            const reachedModel =
              turn !== undefined &&
              (turn.segmentHasOutput ||
                turn.segmentHasBannerText ||
                turn.segmentHasThinking ||
                turn.segmentHasToolCall)
            const mapped = mapError(error, {
              reachedModel,
              runtimeDisposing:
                this.lifecycle !== 'active' || this.shutdown.signal.aborted,
            })
            if (turn !== undefined && turn.isActive) {
              const dbPathKind = resolveSessionDbPath(this.home, sid).kind
              const turnData =
                turn.lastStepIdx !== null
                  ? this.harvestSessionTurnData(conv.session, {
                      turn,
                      lastStepIdx: turn.lastStepIdx,
                      checkStepsError: true,
                    })
                  : undefined
              const settlement = settleSegment({
                aborted: turn.isCancelled,
                rpcError: mapped,
                turnData,
                dbPathKind,
                preCursorsUnavailable: turn.lastStepIdx === null,
                hasPendingToolBatch: turn.parked.size > 0,
                toolBatchPublished: turn.hasPublishedToolBatch,
                segmentHasSubstantiveText: turn.segmentHasSubstantiveText,
                segmentHasBannerText: turn.segmentHasBannerText,
                segmentHasThinking: turn.segmentHasThinking,
                segmentHasToolCall: turn.segmentHasToolCall,
                stepHasSubstantiveText: turn.stepHasSubstantiveText,
                stepHasToolCall: turn.stepHasToolCall,
                continuations: turn.continuations,
                maxContinuations: conv.ephemeral
                  ? 0
                  : this.host.config.longDecodeContinuations,
                outOfOrderObserved: turn.outOfOrderObserved,
              })
              turn.latestSettlement = settlement
              const finalErr = settlement.error ?? mapped
              this.logClassifiedFailure(finalErr, error, 'worker_exit')
              turn.fail(finalErr)
            } else {
              this.logClassifiedFailure(mapped, error, 'worker_exit')
            }
            const resumable = !hadActiveTurn
              ? this.snapshotResumable(conv)
              : undefined
            this.clearSession(conv)
            if (conv.ephemeral || resumable === undefined) {
              this.deferSessionCleanup(proc, sid)
            }
            if (
              resumable !== undefined &&
              this.lifecycle === 'active' &&
              !this.shutdown.signal.aborted
            ) {
              this.resetConversationTracking(conv)
              this.parkResumableSession(conv.key, resumable)
            } else {
              conv.needsRebuild = true
              conv.failedTurn = undefined
            }
          }
        }
      })
      const init = await proc.start(STARTUP_TIMEOUT_MS).catch((err) => {
        proc.stop()
        throw err
      })
      if (this.lifecycle !== 'active') {
        proc.stop()
        throw new LlmError('Antigravity ACP runtime is disposed.', 'PROVIDER_ERROR')
      }
      if (init?.agentInfo?.version) {
        assertSupportedAgyVersion(init.agentInfo.version, pre.binary)
      }
      if (
        this.catalog.observeImageSupport(
          init?.agentCapabilities?.promptCapabilities?.image,
        )
      ) {
        this.host.onModelsChanged()
      }
      this.startingProc = undefined
      this.process = proc
      this.state = 'ready'
      this.startSweeper()
      return proc
    })()
    this.starting = work
    try {
      return await work
    } catch (err) {
      if (this.lifecycle === 'active') {
        this.state = 'error'
        this.lastError = err instanceof Error ? err.message : String(err)
      }
      throw err
    } finally {
      if (this.starting === work) {
        this.starting = undefined
        this.startingProc = undefined
      }
    }
  }

  private async ensureCapacity(incomingKey: string): Promise<void> {
    const release = await this.capacityMutex.acquire('capacity')
    try {
      const live = [...this.conversations.values()].filter(
        (c) => c.key !== incomingKey && c.session !== undefined,
      )
      const pendingOther = [...this.pendingSessionSlots].filter(
        (k) =>
          k !== incomingKey && this.conversations.get(k)?.session === undefined,
      ).length
      if (live.length + pendingOther < this.host.config.maxLiveSessions) {
        this.pendingSessionSlots.add(incomingKey)
        return
      }
      const idle = live
        .filter((c) => !c.inUse && (!c.turn || !c.turn.isActive))
        .sort((a, b) => a.lastUsedMs - b.lastUsedMs)
      for (const victim of idle) {
        const victimRelease = this.mutex.tryAcquire(victim.key)
        if (!victimRelease) continue
        try {
          if (
            victim.inUse ||
            victim.turn?.isActive ||
            victim.session === undefined
          ) {
            continue
          }
          await this.parkOrCloseIdleSession(victim)
          this.pendingSessionSlots.add(incomingKey)
          return
        } finally {
          victimRelease()
        }
      }
      throw new LlmError(
        `Maximum concurrent ACP sessions (${this.host.config.maxLiveSessions}) reached.`,
        'RATE_LIMIT',
      )
    } finally {
      release()
    }
  }

  private startSweeper(): void {
    if (this.sweeper !== undefined) return
    this.lastSweepAtMs = this.monotonicNow()
    this.sweeper = setInterval(() => void this.sweep(), SWEEP_INTERVAL_MS)
    this.sweeper.unref()
  }

  private stopSweeper(): void {
    if (this.sweeper !== undefined) {
      clearInterval(this.sweeper)
      this.sweeper = undefined
    }
  }

  private async sweep(): Promise<void> {
    const now = this.monotonicNow()
    const dt = Math.min(120_000, Math.max(0, now - this.lastSweepAtMs))
    this.lastSweepAtMs = now
    const ttl = this.host.config.idleSessionTtlMs
    for (const conv of [...this.conversations.values()]) {
      if (conv.inUse || conv.turn?.isActive) {
        conv.idleMs = 0
        continue
      }
      conv.idleMs += dt
      if (conv.idleMs < ttl) continue
      const release = await this.mutex.acquire(conv.key)
      try {
        if (conv.inUse || conv.turn?.isActive || conv.idleMs < ttl) continue
        await this.parkOrCloseIdleSession(conv)
      } finally {
        release()
      }
    }
    const anyLive = [...this.conversations.values()].some(
      (c) => c.session !== undefined,
    )
    if (
      !anyLive &&
      this.activeStreams === 0 &&
      this.warmupPromise === undefined &&
      this.process !== undefined
    ) {
      this.processIdleMs += dt
      if (this.processIdleMs >= ttl) {
        const proc = this.process
        this.detachProcess(proc)
        await this.bridge.close()
        this.stopSweeper()
      }
    } else {
      this.processIdleMs = 0
    }
  }

  private detachProcess(proc: AcpProcess): void {
    if (this.process === proc) {
      this.process = undefined
      this.state = 'idle'
    }
    proc.stop()
  }

  private clearSession(conv: Conversation): void {
    if (conv.session !== undefined) {
      this.tenants.delete(conv.session.tenantKey)
      this.bridge.forgetTenant(conv.session.tenantKey)
      conv.session = undefined
    }
  }

  private assertSendableBlocks(blocks: readonly AcpPromptBlock[]): void {
    if (blocks.length === 0) {
      throw new LlmError(
        'Request has no prompt content or tool continuation to send.',
        'INVALID_REQUEST',
        { kind: 'empty_request', disposition: 'permanent' },
      )
    }
    if (
      !this.catalog.inputModalities().includes('image') &&
      blocks.some((b) => b.type === 'image')
    ) {
      throw new LlmError(
        'Target model does not support image input required by the prompt.',
        'INVALID_REQUEST',
        { kind: 'invalid_image', disposition: 'permanent' },
      )
    }
  }

  private projectDeltaBlocks(delta: DeltaResolution): AcpPromptBlock[] {
    if (delta.kind === 'continuation') {
      return [{ type: 'text', text: RETRY_TOOL_CONTINUATION_PROMPT }]
    }
    const blocks = inputPrompt(delta.messages)
    this.assertSendableBlocks(blocks)
    return blocks
  }

  private deltaInput(
    state: {
      readonly systemHash: string | undefined
      readonly knownIds: readonly string[] | undefined
      readonly failedTurn?: FailedTurnState
      readonly issuedIds: ReadonlySet<string>
    },
    systemHash: string,
    messages: readonly RequestMessage[],
    historyIds: readonly string[],
  ): DeltaResolution | undefined {
    if (state.systemHash !== systemHash) return undefined
    const extractTrailingUserInput = (
      baseIds: readonly string[],
    ): readonly RequestMessage[] | undefined => {
      if (!hasPrefix(historyIds, baseIds)) return undefined
      let rest = messages.slice(baseIds.length)
      let skip = 0
      while (
        skip < rest.length &&
        this.isOwn(state.issuedIds, rest[skip] as RequestMessage)
      ) {
        skip++
      }
      rest = rest.slice(skip)
      if (
        rest.length > 0 &&
        rest.every((m) => m.role === 'user' || m.role === 'system')
      ) {
        return rest
      }
      return undefined
    }

    if (state.knownIds !== undefined) {
      const trailing = extractTrailingUserInput(state.knownIds)
      if (trailing !== undefined) {
        return { kind: 'messages', messages: trailing }
      }
    }

    const failed = state.failedTurn
    if (failed !== undefined) {
      if (
        failed.mode === 'parked-delivery' &&
        historyIds.length === failed.committedIds.length &&
        hasPrefix(historyIds, failed.committedIds)
      ) {
        return { kind: 'continuation' }
      }
      if (failed.mode === 'prompt' && failed.rollbackCursors !== undefined) {
        return undefined
      }
      const trailing = extractTrailingUserInput(failed.committedIds)
      if (trailing !== undefined) {
        return { kind: 'messages', messages: trailing }
      }
    }

    return undefined
  }

  private isOwnAssistant(
    message: RequestMessage,
  ): message is Extract<RequestMessage, { role: 'assistant' }> {
    return (
      message.role === 'assistant' &&
      message.source.kind === 'model' &&
      message.source.provider === this.host.config.provider
    )
  }

  private messagePrefixKey(message: RequestMessage, index: number): string {
    // Already-persisted own assistant turns live in agy's SQLite trajectory and
    // are never re-sent on incremental turns; key them by tool-call skeleton so
    // upstream text/reasoning reformatting does not trigger spurious rebuilds.
    if (this.isOwnAssistant(message)) {
      const toolCalls = message.content
        .filter(
          (b): b is Extract<ContentBlock, { type: 'tool-call' }> =>
            b.type === 'tool-call',
        )
        .map((b) => ({ id: b.id, name: b.name, arguments: b.arguments }))
      return `own-assistant:${digest(toolCalls)}`
    }
    return message.id ?? `idx-${index}`
  }

  private isOwn(
    issuedIds: ReadonlySet<string>,
    message: RequestMessage,
  ): boolean {
    if (this.isOwnAssistant(message)) {
      return message.content.every(
        (b) => b.type !== 'tool-call' || issuedIds.has(b.id),
      )
    }
    if (message.role === 'tool') return issuedIds.has(message.toolCallId)
    return false
  }

  private async claimCreatedSession(
    proc: AcpProcess,
    sessionId: string,
  ): Promise<void> {
    try {
      this.claimSession(proc, sessionId)
    } catch (error) {
      // A pending resume or fork source has a claim but no listener yet.
      const claimed = this.claimedByProc.get(proc)
      const ambiguous = claimed && [...claimed].some((id) => sameSessionName(id, sessionId))
      if (!proc.hasExited && (ambiguous || !(await proc.closeSession(sessionId)))) proc.stop()
      throw error
    }
  }

  private async openClaimed(
    proc: AcpProcess,
    sessionId: string,
    operation: 'fork' | 'resume',
    open: () => Promise<AcpSessionResult>,
  ): Promise<AcpSessionResult> {
    this.claimSession(proc, sessionId)
    try {
      const result = await open()
      if (operation === 'fork') {
        if (!isValidSessionId(result?.sessionId) || sameSessionName(result.sessionId, sessionId)) {
          proc.stop()
          throw new Error('session/fork returned invalid or unchanged sessionId')
        }
        this.releaseClaimedSession(proc, sessionId)
      }
      return result
    } catch (error) {
      // A timeout leaves the server's state unknown. Keep ownership until exit.
      if (error instanceof JsonRpcRemoteError || proc.hasExited)
        this.releaseClaimedSession(proc, sessionId)
      throw error
    }
  }

  private claimSession(proc: AcpProcess, sessionId: string): void {
    if (proc.hasExited) throw new Error('ACP process exited while opening session')
    if (!claimLiveSession(this.home, sessionId, this.instanceId))
      throw new SessionBlockedError(sessionId)
    let claimed = this.claimedByProc.get(proc)
    if (claimed === undefined) {
      claimed = new Set()
      this.claimedByProc.set(proc, claimed)
    }
    claimed.add(sessionId)
  }

  private releaseClaimedSession(
    proc: AcpProcess | undefined,
    sessionId: string,
  ): void {
    if (!proc) return
    const deferred = this.deferredCleanupByProc.get(proc)
    if (deferred?.delete(sessionId) && deferred.size === 0)
      this.deferredCleanupByProc.delete(proc)
    // A late reply from an exited process must not release a successor's claim.
    const claimed = this.claimedByProc.get(proc)
    if (!claimed?.delete(sessionId)) return
    if (claimed.size === 0) this.claimedByProc.delete(proc)
    releaseLiveSession(this.home, sessionId, this.instanceId)
  }

  private releaseClaimedForProc(proc: AcpProcess): void {
    const claimed = this.claimedByProc.get(proc)
    if (claimed !== undefined) {
      this.claimedByProc.delete(proc)
      for (const sid of claimed) {
        releaseLiveSession(this.home, sid, this.instanceId)
      }
    }
    const deferred = this.deferredCleanupByProc.get(proc)
    if (deferred !== undefined) {
      this.deferredCleanupByProc.delete(proc)
      for (const sid of deferred) {
        this.removeUncheckpointedArtifacts(sid)
      }
    }
  }

  private isSessionBlockedForReuse(
    conv: Conversation,
    targetSid: string,
  ): boolean {
    if (isSessionLiveInOtherOwner(this.home, targetSid, this.instanceId)) {
      return true
    }
    for (const other of this.conversations.values()) {
      if (other.key !== conv.key && other.session?.sessionId === targetSid) {
        return true
      }
    }
    if (conv.session?.sessionId !== targetSid) {
      for (const claimed of this.claimedByProc.values()) {
        if (claimed.has(targetSid)) return true
      }
    }
    return false
  }

  private deferSessionCleanup(proc: AcpProcess, sessionId: string): void {
    if (proc.hasExited) {
      this.releaseClaimedSession(proc, sessionId)
      this.removeUncheckpointedArtifacts(sessionId)
      return
    }
    let pending = this.deferredCleanupByProc.get(proc)
    if (pending === undefined) {
      pending = new Set()
      this.deferredCleanupByProc.set(proc, pending)
    }
    pending.add(sessionId)
  }

  private removeUncheckpointedArtifacts(sessionId: string): void {
    if (this.checkpointedAcpIds.has(sessionId)) return
    for (const conv of this.conversations.values()) {
      if (conv.lastCleanCheckpoint?.acpSessionId === sessionId) return
    }
    const claimingProc = this.findClaimingProc(sessionId)
    if (claimingProc !== undefined && !claimingProc.hasExited) {
      this.deferSessionCleanup(claimingProc, sessionId)
      return
    }
    removeSessionArtifacts(this.home, sessionId)
  }

  private snapshotResumable(conv: Conversation): ResumableSession | undefined {
    const session = conv.session
    if (
      conv.ephemeral ||
      session === undefined ||
      conv.needsRebuild ||
      conv.systemHash === undefined ||
      conv.knownIds === undefined
    ) {
      return undefined
    }
    return {
      sessionId: session.sessionId,
      systemHash: conv.systemHash,
      knownIds: [...conv.knownIds],
      ...(conv.failedTurn !== undefined
        ? {
            failedTurn: {
              committedIds: [...conv.failedTurn.committedIds],
              mode: conv.failedTurn.mode,
              ...(conv.failedTurn.rollbackCursors !== undefined
                ? { rollbackCursors: { ...conv.failedTurn.rollbackCursors } }
                : {}),
            },
          }
        : {}),
      issuedIds: new Set(conv.issuedIds),
      advertisedTools: session.advertisedTools,
      advertisedToolDigests: new Map(session.advertisedToolDigests),
      knownTools: new Map(session.knownTools),
      model: session.model,
      effort: session.effort,
      metaFloorIdx: session.metaFloorIdx,
      hasHistory: session.hasHistory,
    }
  }

  private async parkOrCloseIdleSession(conv: Conversation): Promise<void> {
    this.parkingCount++
    try {
      const session = conv.session
      const sid = session?.sessionId
      const proc = session?.process
      const resumable = this.snapshotResumable(conv)
      this.clearSession(conv)
      this.resetConversationTracking(conv)
      let closed = true
      if (sid) {
        closed =
          proc === undefined || proc.hasExited
            ? true
            : await proc.closeSession(sid).catch(() => false)
        if (closed || proc === undefined || proc.hasExited) {
          this.releaseClaimedSession(proc, sid)
        }
      }
      if (
        resumable !== undefined &&
        closed &&
        this.lifecycle === 'active' &&
        !this.shutdown.signal.aborted
      ) {
        this.parkResumableSession(conv.key, resumable)
      } else if (sid) {
        if (closed || proc === undefined || proc.hasExited) {
          this.removeUncheckpointedArtifacts(sid)
        } else {
          this.deferSessionCleanup(proc, sid)
        }
      }
    } finally {
      this.parkingCount--
    }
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

  private findClaimingProc(sessionId: string): AcpProcess | undefined {
    for (const [proc, claimed] of this.claimedByProc.entries()) {
      if (claimed.has(sessionId)) return proc
    }
    return undefined
  }

  private dropResumableSession(key: string, force = false): void {
    const existing = this.resumableSessions.get(key)
    if (existing === undefined) return
    this.resumableSessions.delete(key)
    if (force) {
      this.checkpointedAcpIds.delete(existing.sessionId)
      const claimingProc = this.findClaimingProc(existing.sessionId)
      if (claimingProc !== undefined && !claimingProc.hasExited) {
        this.deferSessionCleanup(claimingProc, existing.sessionId)
      } else {
        this.releaseClaimedSession(claimingProc, existing.sessionId)
        removeSessionArtifacts(this.home, existing.sessionId)
      }
    } else {
      this.removeUncheckpointedArtifacts(existing.sessionId)
    }
  }

  private clearResumableSessions(force = false): void {
    for (const entry of this.resumableSessions.values()) {
      if (force) {
        this.checkpointedAcpIds.delete(entry.sessionId)
        const claimingProc = this.findClaimingProc(entry.sessionId)
        if (claimingProc !== undefined && !claimingProc.hasExited) {
          this.deferSessionCleanup(claimingProc, entry.sessionId)
        } else {
          this.releaseClaimedSession(claimingProc, entry.sessionId)
          removeSessionArtifacts(this.home, entry.sessionId)
        }
      } else {
        this.removeUncheckpointedArtifacts(entry.sessionId)
      }
    }
    this.resumableSessions.clear()
  }

  private resetConversationTracking(
    conv: Conversation,
    options?: { clearSystemHash?: boolean },
  ): void {
    conv.knownIds = undefined
    conv.failedTurn = undefined
    conv.issuedIds.clear()
    conv.needsRebuild = false
    conv.poisonedSignature = false
    if (options?.clearSystemHash) conv.systemHash = undefined
  }

  private getOrCreateConversation(key: string, ephemeral = false): Conversation {
    let conv = this.conversations.get(key)
    if (!conv) {
      conv = {
        key,
        ephemeral,
        session: undefined,
        systemHash: undefined,
        toolNames: new Set(),
        inUse: false,
        knownIds: undefined,
        failedTurn: undefined,
        issuedIds: new Set(),
        turn: undefined,
        needsRebuild: false,
        poisonedSignature: false,
        lastCleanCheckpoint: undefined,
        lastUsedMs: this.monotonicNow(),
        idleMs: 0,
      }
      this.conversations.set(key, conv)
    }
    return conv
  }

  private logClassifiedFailure(
    mapped: LlmError,
    rawError: unknown,
    source: string,
  ): void {
    const rpcCode =
      rawError instanceof JsonRpcRemoteError ? rawError.rpc.code : undefined
    const method =
      rawError instanceof JsonRpcRemoteError ? rawError.method : undefined
    this.host.log.warn(
      formatSafeFailureDiagnostic(mapped, {
        source,
        rpcCode,
        method,
      }),
    )
  }

  private recordRetryCooldown(
    model: string | undefined,
    error: {
      readonly code?: LlmError['code']
      readonly retryAfterSeconds?: number
    },
  ): void {
    if (
      model === undefined ||
      (error.code !== 'RATE_LIMIT' && error.code !== 'SERVER') ||
      error.retryAfterSeconds === undefined ||
      error.retryAfterSeconds <= 0
    ) {
      return
    }
    const delayMs = Math.min(
      Math.ceil(error.retryAfterSeconds * 1000),
      MAX_RETRY_COOLDOWN_MS,
    )
    const deadline = this.monotonicNow() + delayMs
    const existing = this.modelCooldownUntilMs.get(model)
    if (existing === undefined || deadline > existing) {
      this.modelCooldownUntilMs.set(model, deadline)
    }
  }

  private async waitForModelCooldown(
    model: string,
    signal?: AbortSignal,
  ): Promise<boolean> {
    const deadline = this.modelCooldownUntilMs.get(model)
    if (deadline === undefined) return true
    const remainingMs = deadline - this.monotonicNow()
    if (remainingMs <= 0) {
      this.modelCooldownUntilMs.delete(model)
      return true
    }
    const combinedSignal =
      signal !== undefined
        ? AbortSignal.any([signal, this.shutdown.signal])
        : this.shutdown.signal
    const completed = await sleepAbortable(remainingMs, combinedSignal)
    if (completed && this.modelCooldownUntilMs.get(model) === deadline) {
      this.modelCooldownUntilMs.delete(model)
    }
    return completed
  }

  private currentBinaryFingerprint(): string | undefined {
    try {
      return binaryFingerprint(resolveAgyBinary(this.host.config.command))
    } catch {
      return undefined
    }
  }

  private accountInfo(): AccountInfo | undefined {
    const tier = this.catalog.tier()
    const plan = tier?.name
    const tierId = tier?.id
    const now = this.monotonicNow()
    let email = this.emailCache?.email
    if (
      this.emailCache === undefined ||
      now - this.emailCache.atMs >= EMAIL_CACHE_TTL_MS
    ) {
      const dirs = collectHomeLogCandidates(this.home)
      if (isDefaultPiAgyHome(this.home)) dirs.push(...defaultAgyHomes())
      email = readLoggedEmail(dirs)
      this.emailCache = { email, atMs: now }
    }
    if (!email && !plan && !tierId) return undefined
    return {
      ...(email ? { email } : {}),
      ...(plan ? { plan } : {}),
      ...(tierId ? { tierId } : {}),
    }
  }
}

function toolError(text: string): Promise<BridgeToolResult> {
  return Promise.resolve({ content: [{ type: 'text', text }], isError: true })
}

function pickPermission(
  options: AcpPermissionRequest['options'],
  kind: 'allow_once' | 'reject_once',
): AcpPermissionOutcome {
  const match = Array.isArray(options)
    ? options.find((o) => o.kind === kind)
    : undefined
  return match
    ? { outcome: 'selected', optionId: match.optionId }
    : { outcome: 'cancelled' }
}

function hasPrefix(ids: readonly string[], prefix: readonly string[]): boolean {
  if (ids.length < prefix.length) return false
  for (let i = 0; i < prefix.length; i++) {
    if (ids[i] !== prefix[i]) return false
  }
  return true
}

function collectParkedDelivery(
  messages: readonly RequestMessage[],
  knownLength: number,
): {
  tools: Extract<RequestMessage, { role: 'tool' }>[]
  trailing: RequestMessage[]
} {
  const start = Math.min(messages.length, Math.max(0, knownLength))
  let i = start
  while (i < messages.length && messages[i]!.role === 'assistant') i++
  const tools: Extract<RequestMessage, { role: 'tool' }>[] = []
  while (i < messages.length && messages[i]!.role === 'tool') {
    tools.push(messages[i]! as Extract<RequestMessage, { role: 'tool' }>)
    i++
  }
  const trailing: RequestMessage[] = []
  while (
    i < messages.length &&
    (messages[i]!.role === 'user' || messages[i]!.role === 'system')
  ) {
    trailing.push(messages[i]!)
    i++
  }
  if (i !== messages.length) return { tools: [], trailing: [] }
  return { tools, trailing }
}

async function sleepAbortable(
  ms: number,
  signal?: AbortSignal,
): Promise<boolean> {
  if (signal?.aborted) return false
  return new Promise<boolean>((resolve) => {
    const onAbort = () => {
      clearTimeout(timer)
      resolve(false)
    }
    const timer = setTimeout(() => {
      signal?.removeEventListener('abort', onAbort)
      resolve(true)
    }, ms)
    timer.unref()
    signal?.addEventListener('abort', onAbort, { once: true })
  })
}

async function settleWithTimeout(
  promise: Promise<unknown>,
  timeoutMs: number,
  signal?: AbortSignal,
): Promise<boolean> {
  let timer: ReturnType<typeof setTimeout> | undefined
  try {
    return await abortable(
      Promise.race([
        promise.then(
          () => true,
          () => false,
        ),
        new Promise<boolean>((resolve) => {
          timer = setTimeout(() => resolve(false), timeoutMs)
          timer.unref()
        }),
      ]),
      signal,
    )
  } catch {
    return false
  } finally {
    if (timer !== undefined) clearTimeout(timer)
  }
}

function splitTrailingInput(messages: readonly RequestMessage[]): {
  history: readonly RequestMessage[]
  input: readonly RequestMessage[]
} {
  let splitAt = messages.length
  while (splitAt > 0 && messages[splitAt - 1]!.role === 'user') splitAt--
  return {
    history: messages.slice(0, splitAt),
    input: messages.slice(splitAt),
  }
}

function toBridgeToolResult(
  msg: Extract<RequestMessage, { role: 'tool' }>,
): BridgeToolResult {
  const content: BridgeContent[] = []
  for (const block of msg.content) {
    if (block.type === 'text') content.push({ type: 'text', text: block.text })
    else if (block.type === 'image')
      content.push({
        type: 'image',
        data: block.data,
        mimeType: block.mimeType,
      })
  }
  if (content.length === 0) content.push({ type: 'text', text: '' })
  return { content, ...(msg.isError === true ? { isError: true } : {}) }
}

export interface MapErrorContext {
  readonly reachedModel?: boolean
  readonly runtimeDisposing?: boolean
}

export function mapError(err: unknown, context?: MapErrorContext): LlmError {
  if (err instanceof LlmError) return err
  if (err instanceof SessionBlockedError) {
    return new LlmError(err.message, 'PROVIDER_ERROR', {
      disposition: 'permanent',
    })
  }
  if (err instanceof JsonRpcRemoteError) {
    return toLlmError(
      classifyFailure({
        source: 'rpc',
        rpc: {
          method: err.method,
          code: err.rpc.code,
          message: err.rpc.message,
          data: err.rpc.data,
        },
        reachedModel: context?.reachedModel,
        runtimeDisposing: context?.runtimeDisposing,
      }),
    )
  }
  if (err instanceof JsonRpcClosedError) {
    return toLlmError(
      classifyFailure({
        source: 'transport',
        message: err.message,
        isClosedError: true,
        reachedModel: context?.reachedModel,
        runtimeDisposing: context?.runtimeDisposing,
      }),
    )
  }
  const msg = err instanceof Error ? err.message : String(err)
  const errorName = err instanceof Error ? err.name : undefined
  return toLlmError(
    classifyFailure({
      source: 'error',
      errorName,
      message: msg,
      reachedModel: context?.reachedModel,
      runtimeDisposing: context?.runtimeDisposing,
    }),
  )
}
