/**
 * Process, session, and conversation orchestration for the Antigravity ACP
 * provider, aligned with `agy-doorstop` native patches (`auto-approve-tools`,
 * `context-1m`, `enable-local-plugins`, `no-agent-fallback`, `no-autoupdate`,
 * `no-builtin-tools`, `no-checkpoint`, `no-customization-truncation`,
 * `no-dynamic-reminders`, `no-error-chunks`, `no-internal-retry`,
 * `no-lazy-mcp`, `no-mcp-desc-prefix`, `no-mcp-prefix`, `no-mcp-timeout`,
 * `no-restart-notice`, `no-retry-notices`, `no-settings-change`,
 * `no-step-truncation`, `no-tool-output-truncation`, `no-tool-summary`,
 * `no-tool-timestamp`).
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
import { findConfigOption, ModelCatalog } from './catalog.ts'
import {
  asEffort,
  CONTEXT_WINDOW_1M,
  type Config,
  type Effort,
} from './config.ts'
import {
  bridgeSystemPrompt,
  endsWithCompleteToolGroup,
  inputPrompt,
  matchParkedToolDelivery,
  matchPrefixAndProjectTail,
  matchPrefixOnly,
  prefixContentKey,
  projectMatchedTail,
  splitSystem,
  splitTrailingInput,
  type AcpPromptBlock,
  type MatchedPrefixOnly,
  type PrefixKeyMode,
  type PrefixMatchResult,
} from './history.ts'
import type {
  BranchInspection,
  CheckpointAnchorEvidence,
  CommittedBranchState,
} from './branch.ts'
import { JsonRpcRemoteError } from './jsonrpc.ts'
import {
  CALL_TOOL,
  CALL_TOOL_NAME,
  MCP_SERVER_NAME,
  McpBridge,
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
  computeSessionTrajectoryDigestIncremental,
  computeSessionTrajectoryDigests,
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
  verifyControlledTurnEvidence,
  verifyDurableTurnProof,
  verifyToolBatchWindow,
  writeSessionToolsSidecar,
  type DurableTurnProofRequest,
  type SessionCursors,
  type SessionTurnData,
  type ToolProofSegment,
  type TrajectoryIncrementalState,
  type TrajectoryVerifyResult,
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
  type SegmentObservation,
  type SegmentSettlement,
} from './turn.ts'
import {
  STEP_STATUS,
  STEP_TYPE,
  STOP_REASON,
  TrajectoryDigestHasher,
  extractPromptTextAndImages,
} from './trajectory-proof.ts'
import {
  abortable,
  deferred,
  digest,
  isRecord,
  isValidSessionId,
  KeyedMutex,
  sameSessionName,
} from './util.ts'
import { VERSION } from './version.ts'
import {
  formatEliminatedSummary,
  mapError,
  safeRecoveryReason,
  SessionBlockedError,
  SourceRecoveryError,
  type MapErrorContext,
} from './runtime-errors.ts'
import {
  confirmedOwnWithPending,
  mergeIssuedIds,
  parseSessionCheckpoint,
  parseSessionRecoveryRef,
  type PrefixSnapshot,
  type SessionCheckpoint,
  type SessionRecoveryRef,
} from './runtime-checkpoint.ts'
import {
  assertSendableBlocks,
  buildCoveredModes,
  buildDurableTurnProofRequest,
  buildExpectedToolCallProofs,
  buildInstalledSnapshot,
  buildPrefixSnapshot,
  buildSessionRecoveryRef,
  collectAndSortRecoveryCandidates,
  cursorsMatchBoundary,
  evaluateParkedBranchValidity,
  findMatchingRecoveryToolAnchor,
  hasImageBlock,
  hasSendablePromptContent,
  hasSessionName,
  parkedSessionMatchesConfig,
  reconcileCleanCheckpointAnchor,
  resolveEffectiveEffort,
  toMatchCandidate,
  verifySessionEffectiveConfig,
  type RecoveryCandidate,
} from './runtime-planning.ts'

export { mapError, type MapErrorContext }
export {
  parseSessionCheckpoint,
  parseSessionRecoveryRef,
  type PrefixSnapshot,
  type SessionCheckpoint,
  type SessionRecoveryRef,
}

const CONTINUE_PROMPT =
  'Continue exactly where your previous output stopped. Do not repeat any earlier text.'
const SWEEP_INTERVAL_MS = 60_000
const EMAIL_CACHE_TTL_MS = 10_000
const STARTUP_TIMEOUT_MS = 120_000
const SESSION_TIMEOUT_MS = 120_000
const STALL_CANCEL_GRACE_MS = 1_000
const DISPOSE_SETTLE_TIMEOUT_MS = 5_000
const MAX_RETRY_COOLDOWN_MS = 90_000
const STALE_ARTIFACT_MAX_AGE_MS = 7 * 24 * 60 * 60 * 1000
const TOUCH_DEBOUNCE_MS = 60_000
const MAX_PRIOR_UNCOMMITTED_SEGMENTS = 64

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
  trajectoryState?: TrajectoryIncrementalState
}

interface TenantBinding {
  readonly conv: Conversation
  readonly secret: string
  readonly advertisedTools: readonly BridgeTool[]
  mcpSeen: boolean
}

interface UncommittedToolSegment extends ToolProofSegment {
  readonly callIds: readonly string[]
}

interface ParkedHandoffState {
  readonly turn: AcpTurn
  readonly sessionId: string
  readonly branchLeafId: string | null
  readonly compactionId?: string
  readonly branchSyncSeq: number
  readonly callIds: readonly string[]
  readonly calls: readonly {
    readonly id: string
    readonly name: string
    readonly arguments: Record<string, unknown>
    readonly wireName?: string
    readonly wireArguments?: Record<string, unknown>
  }[]
  readonly publishedVisibleBlocks: readonly ContentBlock[]
  readonly preToolSnapshot: PrefixSnapshot
  readonly preCoveredCount: number
  readonly sentPrefixLen: number
  readonly sentSuffixKeys: readonly string[]
  readonly sentSuffixModes: readonly PrefixKeyMode[]
  readonly sentBlocks: readonly AcpPromptBlock[]
  readonly preBatchStepIdx: number
  readonly model: string
  readonly effort: Effort | undefined
  readonly effortSelectable: boolean
  readonly advertisedTools: readonly BridgeTool[]
  readonly knownTools: ReadonlyMap<string, string>
  readonly priorUncommitted: readonly UncommittedToolSegment[]
  readonly proofMismatch?: {
    readonly reason: string
    readonly baseInvalidated: boolean
  }
  delayedFailure?: LlmError
}

function buildDeliveredSegments(
  handoff: ParkedHandoffState,
  toolResults: readonly Extract<RequestMessage, { role: 'tool' }>[],
): readonly UncommittedToolSegment[] {
  return [
    ...handoff.priorUncommitted,
    {
      sentBlocks: handoff.sentBlocks,
      expectedCalls: buildExpectedToolCallProofs(handoff.calls, toolResults),
      callIds: handoff.callIds,
    },
  ]
}

function allDeliveredCallIds(handoff: ParkedHandoffState): readonly string[] {
  return [
    ...handoff.priorUncommitted.flatMap((seg) => seg.callIds),
    ...handoff.callIds,
  ]
}

interface Conversation {
  readonly key: string
  readonly ephemeral: boolean
  session: LiveSession | undefined
  toolNames: Set<string>
  inUse: boolean
  epoch: number
  branchSyncSeq: number
  snapshot: PrefixSnapshot | undefined
  liveDirty: boolean
  parkedHandoff: ParkedHandoffState | undefined
  turn: AcpTurn | undefined
  needsRebuild: boolean
  poisonedSignature: boolean
  lastCleanCheckpoint: SessionCheckpoint | undefined
  lastCleanSnapshot: PrefixSnapshot | undefined
  verifiedToolSnapshot: PrefixSnapshot | undefined
  lastUsedMs: number
  idleMs: number
}

interface ResumableSession {
  readonly snapshot: PrefixSnapshot
  readonly dirty: boolean
  readonly metaFloorIdx: number | null
}

interface StreamAttemptState {
  preSnapshot: PrefixSnapshot | undefined
  initialSession: LiveSession | undefined
  priorKnownTools: Map<string, string> | undefined
  preSteerKnownTools: Map<string, string> | undefined
  prePromptCursors: SessionCursors | null
  preDeliverCursors: SessionCursors | null
  preBatchBlocks: AcpPromptBlock[]
  hadSteerBlocks: boolean
  steerInfo:
    | {
        readonly preSteerCursors: SessionCursors | null
        readonly steerBlocks: readonly AcpPromptBlock[]
      }
    | undefined
  emittedToolCallIds: string[]
  emittedToolCalls: {
    readonly id: string
    readonly name: string
    readonly argumentsJson: string
  }[]
  publishedVisibleBlocks: ContentBlock[]
  publishedAnswerText: string
  segmentLaunched: boolean
  emittedToolCall: boolean
  emittedReasoning: boolean
  resumedParkedTurn: boolean
  deliveredParkedTools: boolean
  parkedDelivery:
    | {
        readonly handoff: ParkedHandoffState
        readonly toolResults: readonly Extract<RequestMessage, { role: 'tool' }>[]
      }
    | undefined
  usedDeltaSession: boolean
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
  private readonly branchStates = new Map<string, CommittedBranchState>()
  private readonly checkpointedAcpIds = new Set<string>()
  private readonly publishedCheckpointAcpIds = new Set<string>()
  private readonly isolatedSids = new Set<string>()
  private readonly poisonedSids = new Set<string>()
  private readonly closingSessionSlots = new Map<string, string | undefined>()
  private readonly closingIsolatedCloses = new Map<string, Promise<void>>()
  private readonly resetSeqByKey = new Map<string, number>()
  private globalResetSeq = 0
  private readonly lastTouchedDbMs = new Map<string, number>()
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
        .catch(() => {
          if (
            wasIdle &&
            this.process === undefined &&
            this.activeStreams === 0 &&
            this.conversations.size === 0
          ) {
            this.state = 'idle'
            this.lastError = undefined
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

  private notifyModelsChanged(): void {
    if (this.lifecycle !== 'active') return
    this.host.onModelsChanged()
  }

  async warmup(
    options: { force?: boolean; signal?: AbortSignal } = {},
  ): Promise<void> {
    if (this.lifecycle !== 'active') return
    if (options.signal?.aborted) {
      return abortable(Promise.resolve(), options.signal)
    }
    this.catalog.syncBinaryFingerprint(this.currentBinaryFingerprint())
    if (!options.force && this.catalog.isCurrent()) return
    if (this.warmupPromise !== undefined) {
      await abortable(this.warmupPromise, options.signal)
      return
    }
    const run = (async () => {
      const wasIdle = this.process === undefined && this.activeStreams === 0
      const warmupSlotKey = `warmup:${this.instanceId}`
      let proc: AcpProcess | undefined
      let createdSid: string | undefined
      let claimed = false
      await this.ensureCapacity(warmupSlotKey)
      try {
        proc = await this.ensureProcess()
        this.shutdown.signal.throwIfAborted()
        const created = await proc.newSession(
          { cwd: this.preflight?.workspace ?? this.home, mcpServers: [] },
          {
            onUpdate: () => {},
            onPermission: () => ({ outcome: 'cancelled' }),
          },
          SESSION_TIMEOUT_MS,
        )
        createdSid = created.sessionId
        await this.claimCreatedSession(proc, createdSid, true)
        claimed = true
        this.pendingSessionSlots.delete(warmupSlotKey)
        this.shutdown.signal.throwIfAborted()
        if (
          this.catalog.observe(
            created.configOptions,
            created.models?.availableModels,
            created._meta?.antigravity?.tier,
          )
        ) {
          this.notifyModelsChanged()
        }
        this.shutdown.signal.throwIfAborted()
      } finally {
        this.pendingSessionSlots.delete(warmupSlotKey)
        if (proc !== undefined && createdSid !== undefined) {
          if (claimed && this.claimedByProc.get(proc)?.has(createdSid) === true) {
            this.closingSessionSlots.set(warmupSlotKey, createdSid)
            try {
              const closed = proc.hasExited
                ? true
                : await proc.closeSession(createdSid).catch(() => false)
              if (closed || proc.hasExited) {
                this.releaseClaimedSession(proc, createdSid)
                if (!this.isAcpIdProtected(createdSid)) {
                  removeSessionArtifacts(this.home, createdSid)
                }
              } else {
                this.deferSessionCleanup(proc, createdSid)
              }
            } finally {
              this.closingSessionSlots.delete(warmupSlotKey)
            }
          } else if (claimed && proc.hasExited) {
            this.deferSessionCleanup(proc, createdSid)
          }
        }
        if (
          this.lifecycle === 'active' &&
          wasIdle &&
          this.activeStreams === 0 &&
          this.conversations.size === 0 &&
          this.resumableSessions.size === 0 &&
          this.parkingCount === 0 &&
          this.starting === undefined
        ) {
          if (proc !== undefined && this.process === proc) {
            this.detachProcess(proc)
            this.stopSweeper()
            await this.bridge.close()
          } else if (this.process === undefined) {
            this.stopSweeper()
            await this.bridge.close()
          }
        }
      }
    })().finally(() => {
      if (this.warmupPromise === run) this.warmupPromise = undefined
    })
    this.warmupPromise = run
    await abortable(run, options.signal)
  }

  settleConversation(sessionId: string): void {
    const conv = this.conversations.get(sessionId)
    if (
      conv?.turn !== undefined &&
      !conv.turn.isActive &&
      conv.parkedHandoff === undefined
    ) {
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
      conv.liveDirty ||
      conv.parkedHandoff !== undefined
    ) {
      return undefined
    }
    // Never fall back to re-reading SQLite MAX at settle; only publish the
    // snapshot already bound when this turn settled cleanly.
    let cp = conv.lastCleanCheckpoint
    if (cp === undefined || cp.lastStepIdx < 0) return undefined
    if (this.poisonedSids.has(cp.acpSessionId)) return undefined
    if (resolveSessionDbPath(this.home, cp.acpSessionId).kind !== 'ok') {
      return undefined
    }
    const hasInlineTools = cp.advertisedTools !== undefined
    const expectedToolsDigest =
      cp.toolsDigest ??
      (hasInlineTools ? digest(cp.advertisedTools) : undefined)
    if (
      expectedToolsDigest === undefined ||
      (hasInlineTools &&
        cp.toolsDigest !== undefined &&
        digest(cp.advertisedTools) !== cp.toolsDigest)
    ) {
      return undefined
    }
    const boundCleanSnapshot =
      conv.lastCleanSnapshot !== undefined &&
      conv.lastCleanSnapshot.acpSessionId === cp.acpSessionId &&
      conv.lastCleanSnapshot.cursors.lastStepIdx === cp.lastStepIdx &&
      conv.lastCleanSnapshot.cursors.lastGenMetaIdx === cp.lastGenMetaIdx &&
      conv.lastCleanSnapshot.cursors.lastExecMetaIdx === cp.lastExecMetaIdx
        ? conv.lastCleanSnapshot
        : undefined
    const boundSnapshot =
      conv.snapshot !== undefined &&
      conv.snapshot.acpSessionId === cp.acpSessionId &&
      conv.snapshot.cursors.lastStepIdx === cp.lastStepIdx &&
      conv.snapshot.cursors.lastGenMetaIdx === cp.lastGenMetaIdx &&
      conv.snapshot.cursors.lastExecMetaIdx === cp.lastExecMetaIdx
        ? conv.snapshot
        : undefined
    const trajDigest =
      cp.trajectoryDigest ??
      boundCleanSnapshot?.trajectoryDigest ??
      boundSnapshot?.trajectoryDigest
    if (trajDigest === undefined) {
      return undefined
    }
    let anchoredSnapshotUpdate: PrefixSnapshot | undefined
    if (anchor !== undefined) {
      if (conv.snapshot === undefined) {
        return undefined
      }
      const reconciled = reconcileCleanCheckpointAnchor({
        cp,
        snapshot: conv.snapshot,
        anchor,
        projectedStrictKeys: this.branchStates.get(sessionId)?.projectedStrictKeys,
        provider: this.host.config.provider,
        expectedToolsDigest,
        trajDigest,
      })
      if (reconciled === undefined) {
        return undefined
      }
      cp = reconciled.cp
      anchoredSnapshotUpdate = reconciled.snapshot
    }
    const boundCursors: TruncateSessionCursors = {
      lastStepIdx: cp.lastStepIdx,
      lastGenMetaIdx: cp.lastGenMetaIdx,
      lastExecMetaIdx: cp.lastExecMetaIdx,
    }
    const usable = this.withExclusiveSessionOwnership(cp.acpSessionId, () => {
      if (
        !hasInlineTools &&
        conv.session !== undefined &&
        conv.session.sessionId === cp.acpSessionId &&
        !conv.session.toolsSidecarWritten
      ) {
        const existingSidecar = readSessionToolsSidecar(
          this.home,
          cp.acpSessionId,
        )
        if (existingSidecar !== undefined) {
          if (digest(existingSidecar) !== expectedToolsDigest) {
            return false
          }
          conv.session.toolsSidecarWritten = true
        } else {
          if (digest(conv.session.advertisedTools) !== expectedToolsDigest) {
            return false
          }
          if (
            !writeSessionToolsSidecar(
              this.home,
              conv.session.sessionId,
              conv.session.advertisedTools,
            )
          ) {
            return false
          }
          conv.session.toolsSidecarWritten = true
        }
      }
      return this.isPersistedCandidateUsable(
        cp.acpSessionId,
        boundCursors,
        trajDigest,
        expectedToolsDigest,
        hasInlineTools,
      )
    })
    if (usable !== true) {
      return undefined
    }
    if (anchoredSnapshotUpdate !== undefined) {
      conv.lastCleanCheckpoint = cp
      conv.snapshot = anchoredSnapshotUpdate
      if (conv.lastCleanSnapshot !== undefined) {
        conv.lastCleanSnapshot = anchoredSnapshotUpdate
      }
    }
    this.checkpointedAcpIds.add(cp.acpSessionId)
    return cp
  }

  confirmCheckpointPublished(
    sessionId: string,
    cp: SessionCheckpoint,
  ): void {
    this.checkpointedAcpIds.add(cp.acpSessionId)
    this.publishedCheckpointAcpIds.add(cp.acpSessionId)
    const conv = this.conversations.get(sessionId)
    if (conv !== undefined && conv.verifiedToolSnapshot !== undefined) {
      const oldToolSid = conv.verifiedToolSnapshot.acpSessionId
      conv.verifiedToolSnapshot = undefined
      this.recomputeCheckpointedAcpIds()
      this.checkpointedAcpIds.add(cp.acpSessionId)
      if (oldToolSid !== cp.acpSessionId) {
        this.removeUncheckpointedArtifacts(oldToolSid)
      }
    }
  }

  private isPersistedCandidateUsable(
    acpSessionId: string,
    cursors: TruncateSessionCursors,
    trajectoryDigest: string | undefined,
    expectedToolsDigest: string | undefined,
    hasInlineTools: boolean,
  ): boolean {
    if (this.poisonedSids.has(acpSessionId)) return false
    if (resolveSessionDbPath(this.home, acpSessionId).kind !== 'ok') {
      return false
    }
    if (!hasInlineTools) {
      const sidecar = readSessionToolsSidecar(this.home, acpSessionId)
      if (
        sidecar === undefined ||
        (expectedToolsDigest !== undefined &&
          digest(sidecar) !== expectedToolsDigest)
      ) {
        return false
      }
    }
    return (
      cursors.lastStepIdx < 0 ||
      computeSessionTrajectoryDigests(
        this.home,
        acpSessionId,
        [cursors],
        trajectoryDigest !== undefined ? [trajectoryDigest] : undefined,
      )[0]?.ok === true
    )
  }

  captureRecoveryRef(
    sessionId: string,
    inspection: BranchInspection,
  ): SessionRecoveryRef | undefined {
    const conv = this.conversations.get(sessionId)
    const snap = conv?.verifiedToolSnapshot
    if (
      !conv ||
      conv.ephemeral ||
      conv.inUse ||
      conv.poisonedSignature ||
      snap === undefined ||
      snap.cursors.lastStepIdx < 0 ||
      snap.prefixKeys.length < 2 ||
      snap.knownIds.length !== snap.prefixKeys.length ||
      snap.trajectoryDigest === undefined ||
      snap.sentMessages === undefined ||
      snap.sentMessages.length !== snap.knownIds.length ||
      !endsWithCompleteToolGroup(snap.sentMessages) ||
      this.poisonedSids.has(snap.acpSessionId)
    ) {
      return undefined
    }

    const provider = this.host.config.provider
    const branchState = this.branchStates.get(sessionId)
    const matchedAnchor = findMatchingRecoveryToolAnchor(
      snap,
      inspection,
      branchState,
      provider,
    )
    if (matchedAnchor === undefined) return undefined

    const snapCoverage = snap.knownIds.length
    const snapKtKeys = Object.keys(snap.knownTools)
    for (const item of [
      ...inspection.candidates,
      ...inspection.recoveryRefs,
    ]) {
      const isRef = 'coveredCount' in item
      const itemCoverage = isRef ? item.coveredCount : item.knownIds.length + 1
      if (
        itemCoverage < snapCoverage ||
        item.systemHash !== snap.systemHash ||
        item.lastStepIdx < 0 ||
        item.trajectoryDigest === undefined ||
        item.knownTools === undefined ||
        item.projectionDigest === undefined ||
        item.anchorEntryId === undefined
      ) {
        continue
      }
      if (
        itemCoverage === snapCoverage &&
        (!isRef ||
          item.anchorEntryId !== matchedAnchor.anchorEntryId ||
          item.toolsDigest !== snap.toolsDigest ||
          item.hasHistory !== snap.hasHistory ||
          item.model !== snap.model ||
          item.effort !== snap.effort ||
          Object.keys(item.knownTools).length !== snapKtKeys.length ||
          snapKtKeys.some((k) => item.knownTools![k] !== snap.knownTools[k]))
      ) {
        continue
      }
      const hasInlineTools = !isRef && item.advertisedTools !== undefined
      if (
        hasInlineTools &&
        item.toolsDigest !== undefined &&
        digest(item.advertisedTools) !== item.toolsDigest
      ) {
        continue
      }
      const expectedToolsDigest =
        item.toolsDigest ??
        (hasInlineTools ? digest(item.advertisedTools) : undefined)
      if (expectedToolsDigest === undefined) {
        continue
      }
      const usable = this.withExclusiveSessionOwnership(item.acpSessionId, () =>
        this.isPersistedCandidateUsable(
          item.acpSessionId,
          item,
          item.trajectoryDigest,
          expectedToolsDigest,
          hasInlineTools,
        ),
      )
      if (usable) return undefined
    }

    const usable = this.withExclusiveSessionOwnership(snap.acpSessionId, () =>
      this.isPersistedCandidateUsable(
        snap.acpSessionId,
        snap.cursors,
        snap.trajectoryDigest,
        snap.toolsDigest,
        false,
      ),
    )
    if (!usable) return undefined

    return buildSessionRecoveryRef({
      piSessionId: sessionId,
      snap,
      matchedAnchor,
    })
  }

  confirmRecoveryRefPublished(
    _sessionId: string,
    ref: SessionRecoveryRef,
  ): void {
    this.checkpointedAcpIds.add(ref.acpSessionId)
    this.publishedCheckpointAcpIds.add(ref.acpSessionId)
  }

  private withExclusiveSessionOwnership<T>(
    sessionId: string,
    fn: (holdsActiveProcClaim: boolean) => T,
  ): T | undefined {
    if (isSessionLiveInOtherOwner(this.home, sessionId, this.instanceId)) {
      return undefined
    }
    const claimingProc = this.findClaimingProc(sessionId)
    const holdsActiveProcClaim =
      claimingProc !== undefined && !claimingProc.hasExited
    let tempClaimAcquired = false
    if (!holdsActiveProcClaim) {
      if (!claimLiveSession(this.home, sessionId, this.instanceId)) {
        return undefined
      }
      tempClaimAcquired = true
    }
    try {
      return fn(holdsActiveProcClaim)
    } finally {
      if (tempClaimAcquired) {
        releaseLiveSession(this.home, sessionId, this.instanceId)
      }
    }
  }

  private promoteVerifiedToolSnapshot(
    conv: Conversation,
    snap: PrefixSnapshot,
    session?: LiveSession,
  ): boolean {
    if (
      conv.poisonedSignature ||
      this.poisonedSids.has(snap.acpSessionId) ||
      snap.cursors.lastStepIdx < 0 ||
      snap.prefixKeys.length < 2 ||
      snap.pendingAnswer !== undefined ||
      snap.trajectoryDigest === undefined ||
      snap.sentMessages === undefined ||
      !endsWithCompleteToolGroup(snap.sentMessages) ||
      resolveSessionDbPath(this.home, snap.acpSessionId).kind !== 'ok'
    ) {
      return false
    }
    const sid = snap.acpSessionId
    const promoted = this.withExclusiveSessionOwnership(
      sid,
      (holdsActiveProcClaim) => {
        const liveAlreadyProven =
          holdsActiveProcClaim &&
          session !== undefined &&
          session.sessionId === sid &&
          !this.isolatedSids.has(sid) &&
          session.trajectoryState !== undefined &&
          session.trajectoryState.cursors.lastStepIdx ===
            snap.cursors.lastStepIdx &&
          session.trajectoryState.cursors.lastGenMetaIdx ===
            snap.cursors.lastGenMetaIdx &&
          session.trajectoryState.cursors.lastExecMetaIdx ===
            snap.cursors.lastExecMetaIdx &&
          session.trajectoryState.digest === snap.trajectoryDigest
        if (!liveAlreadyProven) {
          const baseCheck = computeSessionTrajectoryDigests(
            this.home,
            sid,
            [snap.cursors],
            [snap.trajectoryDigest],
          )[0]
          if (!baseCheck?.ok) {
            return false
          }
        }
        const existingSidecar = readSessionToolsSidecar(this.home, sid)
        if (existingSidecar !== undefined) {
          if (digest(existingSidecar) !== snap.toolsDigest) {
            return false
          }
          if (session?.sessionId === sid) {
            session.toolsSidecarWritten = true
          }
        } else {
          if (!writeSessionToolsSidecar(this.home, sid, snap.advertisedTools)) {
            return false
          }
          if (session?.sessionId === sid) {
            session.toolsSidecarWritten = true
          }
        }
        return true
      },
    )
    if (promoted !== true) {
      if (conv.verifiedToolSnapshot?.acpSessionId === sid) {
        conv.verifiedToolSnapshot = undefined
        this.recomputeCheckpointedAcpIds()
      }
      return false
    }
    const oldToolSid = conv.verifiedToolSnapshot?.acpSessionId
    conv.verifiedToolSnapshot = snap
    this.recomputeCheckpointedAcpIds()
    if (oldToolSid && oldToolSid !== sid) {
      this.removeUncheckpointedArtifacts(oldToolSid)
    }
    return true
  }

  syncBranchState(
    sessionId: string,
    branchState: CommittedBranchState,
  ): void {
    if (!sessionId) return
    const prevBranch = this.branchStates.get(sessionId)
    const conv = this.conversations.get(sessionId)
    if (conv !== undefined) {
      conv.branchSyncSeq++
      if (
        prevBranch !== undefined &&
        (prevBranch.leafId !== branchState.leafId ||
          prevBranch.compactionId !== branchState.compactionId)
      ) {
        conv.epoch++
      }
    }
    this.branchStates.set(sessionId, branchState)
    this.recomputeCheckpointedAcpIds()
    const now = this.monotonicNow()
    const seenSids = new Set<string>()
    for (const cp of [
      ...branchState.candidates,
      ...(branchState.recoveryRefs ?? []),
    ]) {
      this.publishedCheckpointAcpIds.add(cp.acpSessionId)
      if (seenSids.has(cp.acpSessionId)) continue
      seenSids.add(cp.acpSessionId)
      const lastTouched = this.lastTouchedDbMs.get(cp.acpSessionId)
      if (lastTouched === undefined || now - lastTouched >= TOUCH_DEBOUNCE_MS) {
        if (touchSessionDb(this.home, cp.acpSessionId)) {
          this.lastTouchedDbMs.set(cp.acpSessionId, now)
        }
      }
    }
  }

  stageCheckpoints(
    sessionId: string,
    checkpoints: readonly SessionCheckpoint[],
  ): void {
    if (!sessionId) return
    const existing = this.branchStates.get(sessionId)
    this.syncBranchState(sessionId, {
      sessionId,
      leafId: existing?.leafId ?? null,
      branchEntryIds: existing?.branchEntryIds ?? [],
      ...(existing?.compactionId !== undefined
        ? { compactionId: existing.compactionId }
        : {}),
      committedToolCallIds: existing?.committedToolCallIds ?? new Set(),
      completedToolCallIds: existing?.completedToolCallIds ?? new Set(),
      pendingToolCallIds: existing?.pendingToolCallIds ?? new Set(),
      projectedToolCallIds: existing?.projectedToolCallIds ?? new Set(),
      projectedToolResultIds: existing?.projectedToolResultIds ?? new Set(),
      candidates: checkpoints,
    })
  }

  stageCheckpoint(
    sessionId: string,
    checkpoint: SessionCheckpoint | undefined,
  ): void {
    this.stageCheckpoints(
      sessionId,
      checkpoint === undefined ? [] : [checkpoint],
    )
  }

  private recomputeCheckpointedAcpIds(): void {
    this.checkpointedAcpIds.clear()
    for (const conv of this.conversations.values()) {
      if (conv.lastCleanCheckpoint !== undefined) {
        this.checkpointedAcpIds.add(conv.lastCleanCheckpoint.acpSessionId)
      }
    }
    for (const state of this.branchStates.values()) {
      for (const cp of state.candidates) {
        this.checkpointedAcpIds.add(cp.acpSessionId)
      }
      for (const ref of state.recoveryRefs ?? []) {
        this.checkpointedAcpIds.add(ref.acpSessionId)
      }
    }
  }

  private isAcpIdProtected(acpSessionId: string): boolean {
    if (
      hasSessionName(this.checkpointedAcpIds, acpSessionId) ||
      hasSessionName(this.publishedCheckpointAcpIds, acpSessionId)
    ) {
      return true
    }
    for (const conv of this.conversations.values()) {
      if (conv.ephemeral) continue
      if (
        (conv.lastCleanCheckpoint !== undefined &&
          sameSessionName(
            conv.lastCleanCheckpoint.acpSessionId,
            acpSessionId,
          )) ||
        (conv.snapshot !== undefined &&
          sameSessionName(conv.snapshot.acpSessionId, acpSessionId)) ||
        (conv.verifiedToolSnapshot !== undefined &&
          sameSessionName(conv.verifiedToolSnapshot.acpSessionId, acpSessionId))
      ) {
        return true
      }
    }
    for (const res of this.resumableSessions.values()) {
      if (sameSessionName(res.snapshot.acpSessionId, acpSessionId)) {
        return true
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
    this.resetSeqByKey.set(sessionId, (this.resetSeqByKey.get(sessionId) ?? 0) + 1)
    const preConv = this.conversations.get(sessionId)
    if (preConv !== undefined) {
      preConv.epoch++
    }
    const release = await this.mutex.acquire(sessionId)
    try {
      this.branchStates.delete(sessionId)
      if (preserve) {
        this.resumableSessions.delete(sessionId)
      } else {
        this.dropResumableSession(sessionId, true)
      }
      const conv = this.conversations.get(sessionId)
      if (!conv) {
        this.recomputeCheckpointedAcpIds()
        return
      }
      conv.epoch++
      const sid = conv.session?.sessionId
      const proc = conv.session?.process
      const staleTurn = conv.turn ?? conv.parkedHandoff?.turn
      const wasActive = staleTurn?.isActive === true
      if (wasActive && sid && proc?.alive) {
        proc.cancel(sid)
      }
      staleTurn?.abandon('Session reset.')
      conv.turn = undefined
      conv.parkedHandoff = undefined
      if (wasActive && staleTurn !== undefined) {
        await settleWithTimeout(staleTurn.promptSettled.promise, 5_000)
      }
      this.clearSession(conv)
      this.resetConversationTracking(conv)
      const oldToolSid = conv.verifiedToolSnapshot?.acpSessionId
      conv.lastCleanCheckpoint = undefined
      conv.lastCleanSnapshot = undefined
      conv.verifiedToolSnapshot = undefined
      this.conversations.delete(sessionId)
      this.recomputeCheckpointedAcpIds()
      if (!preserve && oldToolSid && oldToolSid !== sid) {
        this.removeUncheckpointedArtifacts(oldToolSid)
      }
      if (sid) {
        this.closingSessionSlots.set(sessionId, sid)
        try {
          const closed =
            proc === undefined || proc.hasExited
              ? true
              : await proc.closeSession(sid).catch(() => false)
          if (closed || proc === undefined || proc.hasExited) {
            this.releaseClaimedSession(proc, sid)
            if (!preserve && !this.isAcpIdProtected(sid)) {
              removeSessionArtifacts(this.home, sid)
            }
          } else {
            if (!closed && proc.alive) this.isolatedSids.add(sid)
            if (!preserve && !this.isAcpIdProtected(sid)) {
              this.deferSessionCleanup(proc, sid)
            }
          }
        } finally {
          this.closingSessionSlots.delete(sessionId)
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
    this.globalResetSeq++
    for (const conv of this.conversations.values()) {
      conv.epoch++
    }
    this.modelCooldownUntilMs.clear()
    this.branchStates.clear()
    if (preserve) {
      this.resumableSessions.clear()
    } else {
      this.clearResumableSessions(true)
    }
    this.recomputeCheckpointedAcpIds()
    const keys = [...this.conversations.keys()]
    await Promise.all(keys.map((key) => this.resetConversation(key, options)))
  }

  async dispose(options?: { preserveArtifacts?: boolean }): Promise<void> {
    if (this.disposal !== undefined) return this.disposal
    const preserve = options?.preserveArtifacts === true
    const gate = deferred<void>()
    this.disposal = gate.promise
    this.runDispose(preserve).then(
      () => gate.resolve(),
      (err) => gate.reject(err instanceof Error ? err : new Error(String(err))),
    )
    return gate.promise
  }

  private async runDispose(preserve: boolean): Promise<void> {
    const procs = this.quiesceForDispose(preserve)
    await this.joinForDispose(procs)
    await this.finalizeDispose(preserve, procs)
  }

  private quiesceForDispose(preserve: boolean): Set<AcpProcess> {
    this.preserveOnDispose = preserve
    this.lifecycle = 'disposing'
    this.shutdown.abort(
      new LlmError('Antigravity ACP runtime is disposed.', 'PROVIDER_ERROR', {
        kind: 'disposed',
        disposition: 'permanent',
      }),
    )
    this.stopSweeper()
    this.modelCooldownUntilMs.clear()
    this.branchStates.clear()
    const ownedSessions: {
      sid: string
      proc: AcpProcess | undefined
      ephemeral: boolean
    }[] = []
    for (const conv of this.conversations.values()) {
      conv.epoch++
      if (preserve && conv.verifiedToolSnapshot !== undefined) {
        this.checkpointedAcpIds.add(conv.verifiedToolSnapshot.acpSessionId)
      }
      conv.parkedHandoff?.turn.abandon('Runtime disposed.')
      conv.parkedHandoff = undefined
      const sid = conv.session?.sessionId
      const convProc = conv.session?.process
      if (conv.turn?.isActive && sid && convProc?.alive) {
        convProc.cancel(sid)
      }
      conv.turn?.abandon('Runtime disposed.')
      conv.turn = undefined
      const toolSid = conv.verifiedToolSnapshot?.acpSessionId
      if (!preserve && toolSid && toolSid !== sid) {
        ownedSessions.push({
          sid: toolSid,
          proc: this.findClaimingProc(toolSid),
          ephemeral: false,
        })
      }
      this.clearSession(conv)
      if (sid) {
        ownedSessions.push({ sid, proc: convProc, ephemeral: conv.ephemeral })
      }
    }
    this.conversations.clear()
    this.tenants.clear()
    this.pendingSessionSlots.clear()
    this.closingSessionSlots.clear()
    this.closingIsolatedCloses.clear()
    this.resetSeqByKey.clear()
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
      const shouldDelete =
        ephemeral ||
        (!preserve && !hasSessionName(this.publishedCheckpointAcpIds, sid))
      if (shouldDelete) {
        if (convProc) this.deferSessionCleanup(convProc, sid)
        else removeSessionArtifacts(this.home, sid)
      }
    }
    const procs = new Set<AcpProcess>()
    if (proc) procs.add(proc)
    if (startingProc) procs.add(startingProc)
    for (const p of this.claimedByProc.keys()) procs.add(p)
    for (const p of this.deferredCleanupByProc.keys()) procs.add(p)
    return procs
  }

  private async joinForDispose(procs: ReadonlySet<AcpProcess>): Promise<void> {
    await settleWithTimeout(
      Promise.allSettled([
        this.preflightPromise,
        this.starting,
        this.warmupPromise,
        this.tierDiscovery,
        ...[...procs].map((p) => p.stopAndWait(DISPOSE_SETTLE_TIMEOUT_MS)),
      ]),
      DISPOSE_SETTLE_TIMEOUT_MS,
    )
  }

  private async finalizeDispose(
    preserve: boolean,
    procs: Set<AcpProcess>,
  ): Promise<void> {
    for (const p of this.claimedByProc.keys()) procs.add(p)
    for (const p of this.deferredCleanupByProc.keys()) procs.add(p)
    for (const p of procs) {
      if (p.hasExited) this.releaseClaimedForProc(p)
    }
    await this.bridge.close()
    if (!preserve || this.deferredCleanupByProc.size === 0) {
      this.checkpointedAcpIds.clear()
    }
    unregisterHomePid(this.home, this.instanceId)
    this.state = 'idle'
    this.lifecycle = 'disposed'
  }

  private isSessionDispatchable(
    conv: Conversation,
    activeProc: AcpProcess,
    session: LiveSession,
  ): boolean {
    return (
      conv.session === session &&
      activeProc.alive &&
      !activeProc.hasExited &&
      !conv.needsRebuild &&
      !this.isolatedSids.has(session.sessionId) &&
      !this.poisonedSids.has(session.sessionId) &&
      this.claimedByProc.get(activeProc)?.has(session.sessionId) === true
    )
  }

  private async resumeOrAbandonParkedHandoff(
    conv: Conversation,
    handoff: ParkedHandoffState,
    params: {
      readonly key: string
      readonly ephemeral: boolean
      readonly options: GenerateOptions
      readonly split: ReturnType<typeof splitSystem>
      readonly systemHash: string
      readonly tools: readonly BridgeTool[]
      readonly provider: string
      readonly branchState: CommittedBranchState | undefined
      readonly startEpoch: number
      readonly attempt: StreamAttemptState
    },
  ): Promise<
    | { readonly resumed: false }
    | {
        readonly resumed: true
        readonly session: LiveSession
        readonly turnRef: AcpTurn
        readonly chosenEffort: Effort
        readonly batchCoveredCount: number
        readonly preCoveredCount: number
        readonly sentPrefixLen: number
        readonly coveredByAttempt: number
        readonly coveredModes: PrefixKeyMode[]
        readonly coveredConfirmedOwn: ReadonlySet<number> | undefined
      }
  > {
    const {
      key,
      ephemeral,
      options,
      split,
      systemHash,
      tools,
      provider,
      branchState,
      startEpoch,
      attempt,
    } = params
    if (options.signal?.aborted) {
      await this.abandonParkedHandoff(conv, handoff, options.signal)
      return { resumed: false }
    }
    const branchCheck = evaluateParkedBranchValidity(handoff, branchState)
    let handoffValid = branchCheck.valid

    const preMatch = handoffValid
      ? matchPrefixOnly(
          { systemHash, messages: split.messages, provider },
          toMatchCandidate(
            handoff.preToolSnapshot,
            provider,
            branchState?.projectedStrictKeys,
          ),
        )
      : undefined
    let sentPrefixMatches =
      preMatch !== undefined &&
      preMatch.coveredCount === handoff.preCoveredCount &&
      split.messages.length >= handoff.sentPrefixLen
    if (sentPrefixMatches) {
      for (let i = handoff.preCoveredCount; i < handoff.sentPrefixLen; i++) {
        const rawMode =
          handoff.sentSuffixModes[i - handoff.preCoveredCount] ?? 'strict'
        const mode: PrefixKeyMode =
          rawMode === 'confirmed_own'
            ? branchState?.projectedStrictKeys !== undefined &&
              i < branchState.projectedStrictKeys.length &&
              prefixContentKey(split.messages[i]!, provider, 'strict') ===
                branchState.projectedStrictKeys[i]
              ? 'confirmed_own'
              : 'strict'
            : rawMode
        if (
          prefixContentKey(split.messages[i]!, provider, mode) !==
          handoff.sentSuffixKeys[i - handoff.preCoveredCount]
        ) {
          sentPrefixMatches = false
          break
        }
      }
    }
    if (handoffValid && !sentPrefixMatches && branchCheck.completedOnBranch) {
      // Branch proof confirms Pi completed the batch, while earlier history changed.
      handoffValid = false
    }
    const delivery = sentPrefixMatches
      ? matchParkedToolDelivery(
          split.messages,
          handoff.sentPrefixLen,
          handoff.calls,
          provider,
          handoff.publishedVisibleBlocks,
        )
      : undefined

    if (
      handoffValid &&
      !handoff.turn.promptSettled.settled &&
      (!handoff.turn.isPromptInFlight ||
        conv.session === undefined ||
        conv.session.sessionId !== handoff.sessionId ||
        !conv.session.process.alive)
    ) {
      await settleWithTimeout(
        handoff.turn.promptSettled.promise,
        1_000,
        options.signal,
      )
    }

    // Detect delayed ACP completion/failure that occurred before Pi delivered tool results.
    const acpEndedEarly =
      handoff.delayedFailure !== undefined ||
      handoff.turn.failure !== undefined ||
      handoff.turn.isCancelled ||
      !handoff.turn.isActive ||
      !handoff.turn.isPromptInFlight ||
      handoff.turn.promptSettled.settled ||
      conv.session === undefined ||
      conv.session.sessionId !== handoff.sessionId ||
      !conv.session.process.alive

    if (!handoffValid) {
      this.host.log.info(
        `parked_handoff: action=abandon reason=branch_or_projection_invalid completed=${branchCheck.completedOnBranch}`,
      )
      await this.abandonParkedHandoff(conv, handoff, options.signal, {
        isolate: true,
      })
      return { resumed: false }
    }
    if (acpEndedEarly) {
      const delayedErr =
        handoff.delayedFailure ??
        handoff.turn.postPublicationFailure ??
        handoff.turn.failure ??
        new LlmError(
          'Antigravity ACP stream ended before parked tool results were delivered.',
          'TRANSPORT',
          { kind: 'stream_incomplete', disposition: 'transient' },
        )
      await this.abandonParkedHandoff(conv, handoff, options.signal, {
        isolate: true,
      })
      if (delivery !== undefined) {
        const mappedDelayed = mapError(delayedErr)
        this.host.log.info(
          `parked_handoff: action=surface_delayed_error code=${mappedDelayed.code} kind=${mappedDelayed.kind ?? 'unknown'}`,
        )
        // Results already exist in Pi: surface the delayed error once;
        // next retry recovers from preToolSnapshot and replays tool results without re-running tools.
        throw delayedErr
      }
      if (!branchCheck.completedOnBranch) {
        this.host.log.info(
          'parked_handoff: action=halt_unknown_execution reason=missing_results_after_disconnect',
        )
        // No results and execution state is unknown: halt permanently so auto-retry does not guess side effects.
        throw new LlmError(
          'Antigravity pending tool handoff interrupted without tool results; execution state is unknown.',
          'PROVIDER_ERROR',
          {
            kind: 'unknown_tool_execution',
            disposition: 'permanent',
          },
        )
      }
      return { resumed: false }
    }
    if (
      delivery === undefined ||
      !handoff.turn.canDeliverParkedTools ||
      conv.session === undefined ||
      conv.session.sessionId !== handoff.sessionId ||
      !conv.session.process.alive ||
      conv.needsRebuild ||
      this.isolatedSids.has(handoff.sessionId)
    ) {
      this.host.log.info(
        `parked_handoff: action=abandon reason=${delivery === undefined ? 'delivery_mismatch' : 'session_unavailable'}`,
      )
      await this.abandonParkedHandoff(conv, handoff, options.signal, {
        isolate: delivery === undefined,
      })
      return { resumed: false }
    }

    const parkedSession = conv.session
    // Check effective model & effort before releasing results (§4 bullet 5).
    if (
      !parkedSessionMatchesConfig(
        this.catalog,
        this.host.config.defaultEffort,
        parkedSession,
        handoff,
        options.model,
        asEffort(options.reasoningEffort),
      )
    ) {
      await this.abandonParkedHandoff(conv, handoff, options.signal)
      return { resumed: false }
    }

    const steerInputBlocks =
      delivery.trailing.length > 0 ? inputPrompt(delivery.trailing) : []
    if (steerInputBlocks.length > 0) {
      try {
        assertSendableBlocks(
          steerInputBlocks,
          this.catalog.inputModalities().includes('image'),
        )
      } catch (err) {
        await this.abandonParkedHandoff(conv, handoff, options.signal)
        throw err
      }
    }

    conv.parkedHandoff = undefined
    attempt.resumedParkedTurn = true
    attempt.preSnapshot = handoff.preToolSnapshot
    attempt.parkedDelivery = {
      handoff,
      toolResults: delivery.toolResults,
    }
    const batchCoveredCount =
      handoff.sentPrefixLen + 1 + delivery.toolResults.length
    const preCoveredCount = batchCoveredCount
    const sentPrefixLen = split.messages.length
    const coveredByAttempt =
      steerInputBlocks.length > 0 ? split.messages.length : batchCoveredCount
    const coveredModes = buildCoveredModes(
      handoff.preToolSnapshot,
      handoff.preCoveredCount,
      Math.max(coveredByAttempt, sentPrefixLen),
      handoff.sentPrefixLen,
      handoff.sentSuffixModes,
    )
    const coveredConfirmedOwn = confirmedOwnWithPending(handoff.preToolSnapshot)
    const chosenEffort =
      resolveEffectiveEffort(
        this.catalog,
        this.host.config.defaultEffort,
        options.model,
        asEffort(options.reasoningEffort),
        parkedSession.configOptions,
        parkedSession.effort,
      ).effort ?? this.host.config.defaultEffort
    attempt.priorKnownTools = new Map(parkedSession.knownTools)
    attempt.preSteerKnownTools = new Map(parkedSession.knownTools)
    attempt.preBatchBlocks = [...handoff.sentBlocks]
    attempt.prePromptCursors = {
      lastStepIdx: handoff.preBatchStepIdx,
      nextMetaIdx: parkedSession.metaFloorIdx ?? 0,
      lastExecMetaIdx: handoff.preToolSnapshot.cursors.lastExecMetaIdx,
    }

    const steerBlocks: AcpPromptBlock[] = [...steerInputBlocks]
    prependToolDelta(steerBlocks, parkedSession, tools)
    attempt.hadSteerBlocks = steerBlocks.length > 0
    if (steerBlocks.length > 0) {
      const preSteerCursors = readSessionCursors(
        this.home,
        parkedSession.sessionId,
      )
      attempt.steerInfo = {
        preSteerCursors,
        steerBlocks: [...steerBlocks],
      }
      const priorSettled = handoff.turn.promptSettled
      handoff.turn.beginSteer()
      this.launchPromptSegment(
        conv,
        handoff.turn,
        parkedSession.process,
        parkedSession,
        steerBlocks,
      )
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
          handoff.turn.promptSettled.promise,
        ]),
        steerAckTimeoutMs,
        options.signal,
      )
      if (
        (!steerSettled || priorFailed) &&
        handoff.turn.isActive &&
        !options.signal?.aborted
      ) {
        const sid = parkedSession.sessionId
        const p = parkedSession.process
        if (p.alive) p.cancel(sid)
        await this.isolateSession(conv, p, sid, options.signal)
        handoff.turn.fail(
          new LlmError(
            priorFailed
              ? 'Antigravity ACP prior prompt failed before acknowledging mid-turn steer.'
              : 'Antigravity ACP mid-turn steer timed out before acknowledgement.',
            priorFailed ? 'PROVIDER_ERROR' : 'TIMEOUT',
            {
              kind: priorFailed ? 'unknown_error' : 'timeout',
              disposition: 'transient',
            },
          ),
        )
      }
    }

    if (!options.signal?.aborted) {
      this.assertPlanValid(conv, startEpoch, options.signal)
      const postSteerBranch = !ephemeral
        ? this.branchStates.get(key)
        : undefined
      const postSteerBranchValid =
        !attempt.hadSteerBlocks ||
        evaluateParkedBranchValidity(handoff, postSteerBranch).valid
      let allDelivered = false
      if (
        postSteerBranchValid &&
        conv.session === parkedSession &&
        parkedSession.process.alive &&
        !conv.needsRebuild &&
        !this.isolatedSids.has(parkedSession.sessionId) &&
        parkedSessionMatchesConfig(
          this.catalog,
          this.host.config.defaultEffort,
          parkedSession,
          handoff,
          options.model,
          asEffort(options.reasoningEffort),
        ) &&
        handoff.turn.canDeliverParkedTools &&
        delivery.toolResults.every((msg) => handoff.turn.parked.has(msg.toolCallId))
      ) {
        const preDeliverCursors = readSessionCursors(
          this.home,
          parkedSession.sessionId,
        )
        attempt.preDeliverCursors = preDeliverCursors
        handoff.turn.beginPostToolWindow(
          preDeliverCursors,
          parkedSession.metaFloorIdx,
        )
        allDelivered = true
        for (const msg of delivery.toolResults) {
          if (
            !handoff.turn.deliverToolResult(
              msg.toolCallId,
              toBridgeToolResult(msg),
            )
          ) {
            allDelivered = false
            break
          }
        }
      }
      if (allDelivered) {
        attempt.deliveredParkedTools = true
      } else {
        attempt.deliveredParkedTools = false
        attempt.parkedDelivery = undefined
        conv.needsRebuild = true
        if (parkedSession.process.alive) {
          parkedSession.process.cancel(parkedSession.sessionId)
        }
        const deliveryErr =
          handoff.turn.postPublicationFailure ??
          handoff.turn.failure ??
          new LlmError(
            'Antigravity ACP tool handoff became unavailable before all tool results were delivered.',
            'TRANSPORT',
            { kind: 'stream_incomplete', disposition: 'transient' },
          )
        if (handoff.turn.isActive) {
          handoff.turn.fail(deliveryErr)
        }
        if (conv.turn === handoff.turn) {
          conv.turn = undefined
        }
        await this.isolateSession(
          conv,
          parkedSession.process,
          parkedSession.sessionId,
          options.signal,
        )
        throw deliveryErr
      }
    }

    return {
      resumed: true,
      session: parkedSession,
      turnRef: handoff.turn,
      chosenEffort,
      batchCoveredCount,
      preCoveredCount,
      sentPrefixLen,
      coveredByAttempt,
      coveredModes,
      coveredConfirmedOwn,
    }
  }

  private async prepareRecoveryPlan(
    conv: Conversation,
    params: {
      readonly key: string
      readonly ephemeral: boolean
      readonly split: ReturnType<typeof splitSystem>
      readonly systemHash: string
      readonly tools: readonly BridgeTool[]
      readonly provider: string
      readonly branchState: CommittedBranchState | undefined
      readonly excludedSids: ReadonlySet<string>
      readonly startEpoch: number
      readonly entryResetSeq: number
      readonly entryGlobalResetSeq: number
      readonly signal?: AbortSignal
      readonly attempt: StreamAttemptState
    },
  ): Promise<{
    readonly proc: AcpProcess
    readonly session: LiveSession
    readonly blocks: AcpPromptBlock[]
    readonly preCoveredCount: number
    readonly sentPrefixLen: number
    readonly coveredByAttempt: number
    readonly coveredModes: PrefixKeyMode[]
    readonly coveredConfirmedOwn: ReadonlySet<number> | undefined
  }> {
    const {
      key,
      ephemeral,
      split,
      systemHash,
      tools,
      provider,
      branchState,
      excludedSids,
      startEpoch,
      entryResetSeq,
      entryGlobalResetSeq,
      signal,
      attempt,
    } = params
    if (conv.turn !== undefined) {
      const staleTurn = conv.turn
      const wasActive = staleTurn.isActive
      const staleSid = conv.session?.sessionId
      const staleProc = conv.session?.process
      if (wasActive && staleSid && staleProc?.alive) {
        staleProc.cancel(staleSid)
      }
      staleTurn.abandon('Replaced by a new prompt.')
      conv.turn = undefined
      if (wasActive) {
        const settled = await settleWithTimeout(
          staleTurn.promptSettled.promise,
          5_000,
          signal,
        )
        if (!settled && staleSid !== undefined) {
          await this.isolateSession(conv, staleProc, staleSid, signal)
        } else {
          conv.liveDirty = true
        }
        if (signal?.aborted) {
          throw new LlmError('Request aborted', 'ABORTED', {
            kind: 'aborted',
            disposition: 'aborted',
          })
        }
      }
    }
    for (const sid of new Set([
      conv.session?.sessionId,
      conv.snapshot?.acpSessionId,
      conv.lastCleanCheckpoint?.acpSessionId,
      this.resumableSessions.get(key)?.snapshot.acpSessionId,
    ])) {
      if (sid !== undefined && this.closingIsolatedCloses.has(sid)) {
        await this.isolateSession(conv, conv.session?.process, sid, signal)
      }
    }
    const proc = await this.ensureProcess()
    this.assertPlanValid(
      conv,
      startEpoch,
      signal,
      entryResetSeq,
      entryGlobalResetSeq,
    )
    const selected = await this.selectAndOpenCandidate(conv, {
      key,
      ephemeral,
      proc,
      split,
      systemHash,
      tools,
      provider,
      branchState,
      excludedSids,
      startEpoch,
      entryResetSeq,
      entryGlobalResetSeq,
      signal,
    })
    attempt.preSnapshot = selected.snapshot
    attempt.usedDeltaSession = selected.usedDelta
    attempt.priorKnownTools = new Map(selected.session.knownTools)
    if (selected.usedDelta) prependToolDelta(selected.blocks, selected.session, tools)
    attempt.preBatchBlocks = selected.blocks
    const preCoveredCount = selected.match.coveredCount
    const sentPrefixLen = split.messages.length
    const coveredByAttempt =
      selected.match.tailKind === 'empty_tool_continuation'
        ? selected.match.coveredCount
        : split.messages.length
    const coveredModes = buildCoveredModes(
      selected.snapshot,
      selected.match.coveredCount,
      coveredByAttempt,
    )
    const coveredConfirmedOwn = confirmedOwnWithPending(selected.snapshot)
    return {
      proc: selected.session.process,
      session: selected.session,
      blocks: selected.blocks,
      preCoveredCount,
      sentPrefixLen,
      coveredByAttempt,
      coveredModes,
      coveredConfirmedOwn,
    }
  }

  private async startSegmentWithPrecheck(
    conv: Conversation,
    activeProc: AcpProcess,
    session: LiveSession,
    segmentBlocks: AcpPromptBlock[],
    ctx: {
      readonly options: GenerateOptions
      readonly ephemeral: boolean
      readonly startEpoch: number
      readonly entryResetSeq: number
      readonly entryGlobalResetSeq: number
      readonly excludedSids: Set<string>
      readonly state: { replannedBeforeDispatch: boolean }
      readonly attempt: StreamAttemptState
      readonly replan: () => Promise<{
        readonly proc: AcpProcess
        readonly session: LiveSession
        readonly blocks: AcpPromptBlock[]
      }>
      readonly onTurnCreated: (turn: AcpTurn) => void
      readonly onChosenEffort: (effort: Effort) => void
    },
  ): Promise<{ turn: AcpTurn; session: LiveSession }> {
    const {
      options,
      ephemeral,
      startEpoch,
      entryResetSeq,
      entryGlobalResetSeq,
      excludedSids,
      state,
      attempt,
      replan,
      onTurnCreated,
      onChosenEffort,
    } = ctx
    const replanOrStopPreDispatch = async (
      reason: 'session_invalid' | 'cursors_drifted',
      dbInvalid: boolean,
    ): Promise<{ turn: AcpTurn; session: LiveSession }> => {
      let awaitedClose = false
      if (reason === 'session_invalid') {
        excludedSids.add(session.sessionId)
        conv.needsRebuild = true
        if (
          conv.session === session ||
          this.closingIsolatedCloses.has(session.sessionId)
        ) {
          await this.isolateSession(
            conv,
            activeProc,
            session.sessionId,
            options.signal,
          )
          awaitedClose = true
        }
      } else {
        conv.liveDirty = true
        if (dbInvalid) {
          excludedSids.add(session.sessionId)
          conv.needsRebuild = true
          if (
            conv.session === session ||
            this.closingIsolatedCloses.has(session.sessionId)
          ) {
            await this.isolateSession(
              conv,
              activeProc,
              session.sessionId,
              options.signal,
            )
            awaitedClose = true
          }
        }
      }
      if (
        !ephemeral &&
        !state.replannedBeforeDispatch &&
        activeProc.alive &&
        !activeProc.hasExited &&
        !options.signal?.aborted &&
        this.lifecycle === 'active'
      ) {
        state.replannedBeforeDispatch = true
        const reopened = await replan()
        return this.startSegmentWithPrecheck(
          conv,
          reopened.proc,
          reopened.session,
          reopened.blocks,
          ctx,
        )
      }
      if (
        !awaitedClose &&
        (conv.session === session ||
          this.closingIsolatedCloses.has(session.sessionId))
      ) {
        conv.needsRebuild = true
        await this.isolateSession(
          conv,
          activeProc,
          session.sessionId,
          options.signal,
        )
      }
      throw new LlmError(
        'Antigravity ACP session state invalidated before prompt dispatch.',
        'TRANSPORT',
        { kind: 'stream_incomplete', disposition: 'transient' },
      )
    }

    this.assertPlanValid(
      conv,
      startEpoch,
      options.signal,
      entryResetSeq,
      entryGlobalResetSeq,
    )
    if (!this.isSessionDispatchable(conv, activeProc, session)) {
      return replanOrStopPreDispatch('session_invalid', true)
    }
    try {
      const effort = await this.selectModelAndEffort(
        activeProc,
        session,
        options.model,
        asEffort(options.reasoningEffort),
        options.signal,
      )
      onChosenEffort(effort)
    } catch (error) {
      const mapped = mapError(error, {
        reachedModel: false,
        runtimeDisposing: this.lifecycle !== 'active',
      })
      const uncertainConfig =
        mapped.needsRebuild === true ||
        mapped.disposition === 'stale_session' ||
        mapped.kind === 'timeout' ||
        mapped.kind === 'network_error' ||
        mapped.kind === 'stream_incomplete' ||
        mapped.kind === 'disposed' ||
        mapped.code === 'ABORTED' ||
        options.signal?.aborted === true
      if (uncertainConfig) {
        conv.needsRebuild = true
        this.isolatedSids.add(session.sessionId)
      }
      if (mapped.poisonedSignature) {
        conv.poisonedSignature = true
        this.poisonedSids.add(session.sessionId)
      }
      this.recordRetryCooldown(options.model, mapped)
      this.logClassifiedFailure(mapped, error, 'rpc:config')
      throw mapped
    }
    this.assertPlanValid(
      conv,
      startEpoch,
      options.signal,
      entryResetSeq,
      entryGlobalResetSeq,
    )
    if (!this.isSessionDispatchable(conv, activeProc, session)) {
      return replanOrStopPreDispatch('session_invalid', true)
    }
    onChosenEffort(
      verifySessionEffectiveConfig(
        this.catalog,
        this.host.config.defaultEffort,
        session.model,
        session.effort,
        session.configOptions,
        options.model,
        asEffort(options.reasoningEffort),
      ),
    )
    const preCursors = readSessionCursors(this.home, session.sessionId)
    const dbPathKind = resolveSessionDbPath(this.home, session.sessionId).kind
    const expectedBoundary = attempt.preSnapshot?.cursors
    if (!cursorsMatchBoundary(expectedBoundary, preCursors, dbPathKind)) {
      return replanOrStopPreDispatch(
        'cursors_drifted',
        dbPathKind !== 'ok' && (expectedBoundary?.lastStepIdx ?? -1) >= 0,
      )
    }
    attempt.prePromptCursors = preCursors
    const turn = new AcpTurn()
    conv.turn = turn
    onTurnCreated(turn)
    attempt.segmentLaunched = true
    this.launchPromptSegment(
      conv,
      turn,
      activeProc,
      session,
      segmentBlocks,
      preCursors,
    )
    return { turn, session }
  }

  private async *pumpTurnSegment(
    conv: Conversation,
    session: LiveSession,
    turn: AcpTurn,
    ctx: {
      readonly options: GenerateOptions
      readonly startEpoch: number
      readonly entryResetSeq: number
      readonly entryGlobalResetSeq: number
      readonly attempt: StreamAttemptState
      readonly onFinish: (chunk: Extract<StreamChunk, { type: 'finish' }>) => void
    },
  ): AsyncGenerator<StreamChunk, void> {
    const {
      options,
      startEpoch,
      entryResetSeq,
      entryGlobalResetSeq,
      attempt,
      onFinish,
    } = ctx
    const p = session.process
    const pump = pumpStep(
      turn,
      {
        parkSettleMs: this.host.config.parkSettleMs,
        maxContinuations: conv.ephemeral
          ? 0
          : this.host.config.longDecodeContinuations,
        inactivityTimeoutMs: this.host.config.turnInactivityTimeoutMs,
        continuePrompt: () => {
          this.assertPlanValid(
            conv,
            startEpoch,
            options.signal,
            entryResetSeq,
            entryGlobalResetSeq,
          )
          if (
            turn.outOfOrderObserved ||
            conv.session !== session ||
            !p.alive ||
            p.hasExited ||
            conv.needsRebuild ||
            this.isolatedSids.has(session.sessionId) ||
            this.poisonedSids.has(session.sessionId) ||
            this.claimedByProc.get(p)?.has(session.sessionId) !== true
          ) {
            conv.needsRebuild = true
            throw new LlmError(
              'Antigravity ACP session state invalidated before max_tokens continuation.',
              'TRANSPORT',
              { kind: 'stream_incomplete', disposition: 'transient' },
            )
          }
          try {
            verifySessionEffectiveConfig(
              this.catalog,
              this.host.config.defaultEffort,
              session.model,
              session.effort,
              session.configOptions,
              options.model,
              asEffort(options.reasoningEffort),
            )
          } catch {
            conv.needsRebuild = true
            this.isolatedSids.add(session.sessionId)
            p.detachListener(session.sessionId)
            throw new LlmError(
              'Antigravity ACP session config drifted before max_tokens continuation.',
              'TRANSPORT',
              { kind: 'stream_incomplete', disposition: 'transient' },
            )
          }
          this.launchPromptSegment(conv, turn, p, session, [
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
            await this.settleTurnSegment(conv, turn, p, session, {
              stallError,
            })
          }
        },
      },
      options.signal,
    )
    const seenToolCallIds = new Set<string>()
    try {
      for await (const chunk of pump) {
        if (chunk.type === 'text-delta') {
          attempt.publishedAnswerText += chunk.text
        } else if (chunk.type === 'reasoning-delta') {
          attempt.emittedReasoning = true
        } else if (chunk.type === 'block-end') {
          if (
            chunk.block.type === 'text' ||
            chunk.block.type === 'image' ||
            chunk.block.type === 'tool-call'
          ) {
            attempt.publishedVisibleBlocks.push(chunk.block)
          }
          if (chunk.block.type === 'tool-call') {
            seenToolCallIds.add(chunk.block.id)
            attempt.emittedToolCalls.push({
              id: chunk.block.id,
              name: chunk.block.name,
              argumentsJson: chunk.block.arguments,
            })
          }
        } else if (chunk.type === 'finish') {
          if (turn.latestSettlement?.needsIsolation) {
            p.detachListener(session.sessionId)
            if (conv.session === session) {
              conv.needsRebuild = true
            }
          }
          const handedOff = chunk.reason.kind === 'tool-calls'
          if (handedOff) {
            const publishedIds = chunk.reason.toolCallIds ?? [...seenToolCallIds]
            if (publishedIds.length > 0) {
              attempt.emittedToolCall = true
              for (const id of publishedIds) {
                attempt.emittedToolCallIds.push(id)
              }
            }
          } else if (attempt.emittedToolCallIds.length === 0) {
            attempt.emittedToolCall = false
          }
          onFinish(chunk)
          // Persistent tool calls publish after commit. Ephemeral calls cannot wait for closeSession.
          if (!conv.ephemeral && handedOff) return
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
  }

  private async cleanupStaleSessionBeforeReopen(
    conv: Conversation,
    key: string,
    excludedSids: Set<string>,
    attempt: StreamAttemptState,
    params: {
      readonly startEpoch: number
      readonly entryResetSeq: number
      readonly entryGlobalResetSeq: number
      readonly signal?: AbortSignal
    },
  ): Promise<void> {
    const failedSid = conv.session?.sessionId
    const failedProc = conv.session?.process
    if (failedSid !== undefined) {
      excludedSids.add(failedSid)
      if (conv.poisonedSignature) this.poisonedSids.add(failedSid)
      failedProc?.detachListener(failedSid)
      this.closingSessionSlots.set(key, failedSid)
      try {
        this.clearSession(conv)
        const closed =
          !conv.poisonedSignature &&
          (failedProc === undefined || failedProc.hasExited
            ? true
            : await failedProc.closeSession(failedSid).catch(() => false))
        if (closed || failedProc === undefined || failedProc.hasExited) {
          this.releaseClaimedSession(failedProc, failedSid)
          if (!this.isAcpIdProtected(failedSid)) {
            this.removeUncheckpointedArtifacts(failedSid)
          }
        } else {
          this.isolatedSids.add(failedSid)
          this.deferSessionCleanup(failedProc, failedSid)
        }
      } finally {
        this.closingSessionSlots.delete(key)
      }
    }
    this.assertPlanValid(
      conv,
      params.startEpoch,
      params.signal,
      params.entryResetSeq,
      params.entryGlobalResetSeq,
    )
    conv.turn = undefined
    attempt.priorKnownTools = undefined
    attempt.prePromptCursors = null
    attempt.segmentLaunched = false
    attempt.publishedAnswerText = ''
    attempt.publishedVisibleBlocks.length = 0
    attempt.emittedToolCalls.length = 0
    attempt.emittedToolCallIds.length = 0
  }

  private async finalizeEphemeralStream(
    conv: Conversation,
    key: string,
    signal?: AbortSignal,
  ): Promise<void> {
    const sid = conv.session?.sessionId
    const proc = conv.session?.process
    conv.snapshot = undefined
    if (sid !== undefined) {
      this.closingSessionSlots.set(key, sid)
    }
    try {
      if (conv.turn !== undefined) {
        const wasActive = conv.turn.isActive
        if (wasActive && proc?.alive) {
          proc.cancel(sid!)
        }
        conv.turn.abandon('Ephemeral stream ended.')
        if (wasActive || !conv.turn.promptSettled.settled) {
          await settleWithTimeout(
            conv.turn.promptSettled.promise,
            2_000,
            signal,
          )
        }
        conv.turn = undefined
      }
      this.clearSession(conv)
      this.conversations.delete(key)
      if (sid) {
        let closed = false
        let closePromise: Promise<void> | undefined
        if (proc === undefined || proc.hasExited) {
          closed = true
        } else {
          const existingIsoClose = this.closingIsolatedCloses.get(sid)
          closePromise =
            existingIsoClose ??
            proc.closeSession(sid).then(
              (ok) => {
                closed = ok
              },
              () => {},
            )
          if (signal?.aborted) {
            await settleWithTimeout(closePromise, 2_000)
          } else if (signal !== undefined) {
            await abortable(closePromise, signal).catch(() =>
              settleWithTimeout(closePromise!, 2_000),
            )
          } else {
            await closePromise
          }
          if (existingIsoClose !== undefined && proc.hasExited) {
            closed = true
          }
        }
        if (closed || proc === undefined || proc.hasExited) {
          this.releaseClaimedSession(proc, sid)
          removeSessionArtifacts(this.home, sid)
        } else {
          this.isolatedSids.add(sid)
          this.deferSessionCleanup(proc, sid)
          if (closePromise !== undefined) {
            void closePromise.then(() => {
              if (closed || proc.hasExited) {
                this.releaseClaimedSession(proc, sid)
                removeSessionArtifacts(this.home, sid)
              }
            })
          }
        }
      }
    } finally {
      this.closingSessionSlots.delete(key)
    }
  }

  private finalizeParkedToolHandoff(
    conv: Conversation,
    key: string,
    turnRef: AcpTurn | undefined,
    attempt: StreamAttemptState,
    ctx: {
      readonly options: GenerateOptions
      readonly split: ReturnType<typeof splitSystem>
      readonly systemHash: string
      readonly provider: string
      readonly preCoveredCount: number
      readonly sentPrefixLen: number
      readonly batchCoveredCount: number
      readonly coveredModes: readonly PrefixKeyMode[]
      readonly coveredConfirmedOwn: ReadonlySet<number> | undefined
    },
  ): void {
    const {
      options,
      split,
      systemHash,
      provider,
      preCoveredCount,
      sentPrefixLen,
      batchCoveredCount,
      coveredModes,
      coveredConfirmedOwn,
    } = ctx
    const handoffSid = conv.session?.sessionId
    let baseSnapshot = attempt.preSnapshot
    let nextPreCoveredCount = preCoveredCount
    let nextSentPrefixLen = sentPrefixLen
    let nextSentBlocks = [...attempt.preBatchBlocks]
    let nextPreBatchStepIdx = attempt.prePromptCursors?.lastStepIdx ?? -1
    let nextPriorUncommitted: readonly UncommittedToolSegment[] = []
    let nextProofMismatch:
      | { readonly reason: string; readonly baseInvalidated: boolean }
      | undefined
    if (
      handoffSid !== undefined &&
      conv.session !== undefined &&
      turnRef !== undefined &&
      baseSnapshot !== undefined
    ) {
      if (attempt.parkedDelivery !== undefined) {
        const { handoff: prevHandoff, toolResults: prevToolResults } =
          attempt.parkedDelivery
        if (prevHandoff.proofMismatch !== undefined) {
          conv.session.trajectoryState = undefined
          baseSnapshot = prevHandoff.preToolSnapshot
          nextPreCoveredCount = prevHandoff.preCoveredCount
          nextPreBatchStepIdx = prevHandoff.preBatchStepIdx
          nextSentPrefixLen = split.messages.length
          nextProofMismatch = prevHandoff.proofMismatch
          nextPriorUncommitted = []
          nextSentBlocks = []
        } else {
          const deliveredSegments = buildDeliveredSegments(
            prevHandoff,
            prevToolResults,
          )
          const proof =
            !conv.needsRebuild &&
            !conv.poisonedSignature &&
            !this.poisonedSids.has(handoffSid) &&
            attempt.preDeliverCursors !== null &&
            resolveSessionDbPath(this.home, handoffSid).kind === 'ok'
              ? this.verifyDeliveredParkedBatchProof(
                  handoffSid,
                  prevHandoff,
                  prevToolResults,
                  {
                    batchCoveredCount,
                    preDeliverCursors: attempt.preDeliverCursors,
                    hadSteerBlocks: attempt.hadSteerBlocks,
                    steerInfo: attempt.steerInfo,
                    preSteerKnownTools: attempt.preSteerKnownTools,
                    liveSession: conv.session,
                    conv,
                  },
                )
              : ({
                  status: 'mismatch',
                  reason: 'precondition_failed',
                  baseInvalidated: false,
                } as const)
          if (proof.status === 'proven') {
            this.host.log.info(
              `parked_handoff: path=consecutive_advance covered=${proof.coveredCount} step=${proof.batchCursors.lastStepIdx}`,
            )
            baseSnapshot = buildPrefixSnapshot({
              acpSessionId: handoffSid,
              cursors: proof.batchCursors,
              systemHash,
              messages: split.messages,
              coveredCount: proof.coveredCount,
              modes: coveredModes,
              confirmedOwnIndices: coveredConfirmedOwn,
              provider,
              issuedIds: mergeIssuedIds(
                prevHandoff.preToolSnapshot.issuedIds,
                proof.issuedCallIds,
              ),
              trajectoryDigest: proof.trajectoryDigest,
              session: conv.session,
              knownToolsOverride: proof.knownTools,
            })
            if (
              proof.coveredCount >= 2 &&
              endsWithCompleteToolGroup(
                split.messages.slice(0, proof.coveredCount),
              )
            ) {
              this.promoteVerifiedToolSnapshot(conv, baseSnapshot, conv.session)
            }
            nextPreCoveredCount = proof.coveredCount
            nextSentPrefixLen = split.messages.length
            nextSentBlocks = attempt.hadSteerBlocks
              ? [...attempt.steerInfo!.steerBlocks]
              : []
            nextPreBatchStepIdx = proof.batchCursors.lastStepIdx
            nextPriorUncommitted = []
            nextProofMismatch = undefined
          } else if (
            proof.status === 'in_progress' &&
            deliveredSegments.length < MAX_PRIOR_UNCOMMITTED_SEGMENTS
          ) {
            this.host.log.info(
              `parked_handoff: path=window_in_progress remaining=${proof.pendingPlannerRemaining} covered=${prevHandoff.preCoveredCount}`,
            )
            baseSnapshot = prevHandoff.preToolSnapshot
            nextPreCoveredCount = prevHandoff.preCoveredCount
            nextPreBatchStepIdx = prevHandoff.preBatchStepIdx
            nextSentPrefixLen = split.messages.length
            nextPriorUncommitted = deliveredSegments
            nextSentBlocks = attempt.hadSteerBlocks
              ? [...attempt.steerInfo!.steerBlocks]
              : []
            nextProofMismatch = undefined
          } else {
            const isOverflowFromInProgress = proof.status === 'in_progress'
            const isTransientIncomplete =
              !isOverflowFromInProgress &&
              !proof.baseInvalidated &&
              proof.reason === 'incomplete_tool_step'
            const underCap =
              deliveredSegments.length < MAX_PRIOR_UNCOMMITTED_SEGMENTS
            const baseInvalidated = isOverflowFromInProgress
              ? false
              : proof.baseInvalidated
            const effectiveReason =
              isOverflowFromInProgress || (isTransientIncomplete && !underCap)
                ? 'uncommitted_window_overflow'
                : proof.reason
            this.host.log.warn(
              `parked_handoff: path=window_mismatch reason=${effectiveReason} covered=${prevHandoff.preCoveredCount}`,
            )
            conv.session.trajectoryState = undefined
            baseSnapshot = prevHandoff.preToolSnapshot
            nextPreCoveredCount = prevHandoff.preCoveredCount
            nextPreBatchStepIdx = prevHandoff.preBatchStepIdx
            nextSentPrefixLen = split.messages.length
            if (isTransientIncomplete && underCap) {
              nextPriorUncommitted = deliveredSegments
              nextSentBlocks = attempt.hadSteerBlocks
                ? [...attempt.steerInfo!.steerBlocks]
                : []
              nextProofMismatch = undefined
            } else {
              nextProofMismatch = {
                reason: effectiveReason,
                baseInvalidated,
              }
              nextPriorUncommitted = []
              nextSentBlocks = []
            }
          }
        }
      } else if (
        attempt.preSnapshot !== undefined &&
        (conv.verifiedToolSnapshot === undefined ||
          attempt.preSnapshot.prefixKeys.length >
            conv.verifiedToolSnapshot.prefixKeys.length)
      ) {
        this.promoteVerifiedToolSnapshot(
          conv,
          attempt.preSnapshot,
          conv.session,
        )
      }
      const publishedSet = new Set(attempt.emittedToolCallIds)
      const publishedVisibleBlocks = attempt.publishedVisibleBlocks.filter(
        (b) => b.type !== 'tool-call' || publishedSet.has(b.id),
      )
      const calls = attempt.emittedToolCalls
        .filter((c) => publishedSet.has(c.id))
        .map((c) => {
          const parkedCall = turnRef.parked.get(c.id)
          let args: Record<string, unknown> = {}
          if (parkedCall !== undefined) {
            args = parkedCall.arguments
          } else {
            try {
              const parsed = JSON.parse(c.argumentsJson)
              if (isRecord(parsed)) args = parsed
            } catch {
              args = {}
            }
          }
          return {
            id: c.id,
            name: c.name,
            arguments: args,
            ...(parkedCall?.wireName !== undefined
              ? {
                  wireName: parkedCall.wireName,
                  wireArguments: parkedCall.wireArguments,
                }
              : {}),
          }
        })
      const latestBranch = this.branchStates.get(key)
      const sentSuffixModes = coveredModes.slice(
        nextPreCoveredCount,
        nextSentPrefixLen,
      )
      const sentSuffixKeys = split.messages
        .slice(nextPreCoveredCount, nextSentPrefixLen)
        .map((m, idx) =>
          prefixContentKey(
            m,
            provider,
            coveredConfirmedOwn?.has(nextPreCoveredCount + idx) === true
              ? 'confirmed_own'
              : (sentSuffixModes[idx] ?? 'strict'),
          ),
        )
      const effectiveHandoffEffort = resolveEffectiveEffort(
        this.catalog,
        this.host.config.defaultEffort,
        options.model,
        asEffort(options.reasoningEffort),
        conv.session.configOptions,
        conv.session.effort,
      )
      conv.parkedHandoff = {
        turn: turnRef,
        sessionId: handoffSid,
        branchLeafId: latestBranch?.leafId ?? null,
        ...(latestBranch?.compactionId !== undefined
          ? { compactionId: latestBranch.compactionId }
          : {}),
        branchSyncSeq: conv.branchSyncSeq,
        callIds: [...attempt.emittedToolCallIds],
        calls,
        publishedVisibleBlocks,
        preToolSnapshot: baseSnapshot,
        preCoveredCount: nextPreCoveredCount,
        sentPrefixLen: nextSentPrefixLen,
        sentSuffixKeys,
        sentSuffixModes,
        sentBlocks: nextSentBlocks,
        preBatchStepIdx: nextPreBatchStepIdx,
        model: options.model,
        effort: effectiveHandoffEffort.effort,
        effortSelectable: effectiveHandoffEffort.selectable,
        advertisedTools: conv.session.advertisedTools,
        knownTools: new Map(conv.session.knownTools),
        priorUncommitted: nextPriorUncommitted,
        ...(nextProofMismatch !== undefined
          ? { proofMismatch: nextProofMismatch }
          : {}),
      }
    } else if (attempt.parkedDelivery !== undefined) {
      this.verifyAndPromoteDeliveredToolBatch({
        conv,
        handoff: attempt.parkedDelivery.handoff,
        toolResults: attempt.parkedDelivery.toolResults,
        preDeliverCursors: attempt.preDeliverCursors,
        batchCoveredCount,
        hadSteerBlocks: attempt.hadSteerBlocks,
        steerInfo: attempt.steerInfo,
        preSteerKnownTools: attempt.preSteerKnownTools,
        systemHash,
        messages: split.messages,
        coveredModes,
        coveredConfirmedOwn,
        provider,
        liveSession: undefined,
        canReuseLive: false,
      })
    }
    conv.snapshot = baseSnapshot
  }

  private finalizeCompletedStream(
    conv: Conversation,
    turnRef: AcpTurn | undefined,
    obs: SegmentSettlement | undefined,
    attempt: StreamAttemptState,
    ctx: {
      readonly split: ReturnType<typeof splitSystem>
      readonly systemHash: string
      readonly provider: string
      readonly batchCoveredCount: number
      readonly coveredByAttempt: number
      readonly coveredModes: readonly PrefixKeyMode[]
      readonly coveredConfirmedOwn: ReadonlySet<number> | undefined
    },
  ): void {
    const {
      split,
      systemHash,
      provider,
      batchCoveredCount,
      coveredByAttempt,
      coveredModes,
      coveredConfirmedOwn,
    } = ctx
    conv.parkedHandoff = undefined
    const session = conv.session
    const postCursors = obs?.evidenceCursors
    let baseInvalidated =
      attempt.parkedDelivery?.handoff.proofMismatch?.baseInvalidated === true
    let fallbackReason: string | undefined

    if (session === undefined) {
      fallbackReason = 'missing_session'
    } else if (obs?.canBecomeCleanCheckpoint !== true || obs.dbUnreadable) {
      fallbackReason = obs?.dbUnreadable
        ? 'db_unreadable'
        : 'ineligible_settlement'
    } else if (
      conv.needsRebuild ||
      conv.poisonedSignature ||
      this.poisonedSids.has(session.sessionId) ||
      this.isolatedSids.has(session.sessionId)
    ) {
      fallbackReason = conv.needsRebuild
        ? 'needs_rebuild'
        : conv.poisonedSignature || this.poisonedSids.has(session.sessionId)
          ? 'poisoned_session'
          : 'isolated_session'
    } else if (attempt.parkedDelivery?.handoff.proofMismatch !== undefined) {
      fallbackReason = attempt.parkedDelivery.handoff.proofMismatch.reason
    } else if (postCursors === undefined || postCursors.lastStepIdx < 0) {
      fallbackReason = 'missing_post_cursors'
    } else if (
      attempt.hadSteerBlocks &&
      (attempt.steerInfo === undefined ||
        attempt.steerInfo.steerBlocks.length === 0)
    ) {
      fallbackReason = 'missing_steer_blocks'
    }

    const canAttemptAdvance = fallbackReason === undefined
    let advanced = false
    if (canAttemptAdvance && session !== undefined && postCursors !== undefined) {
      const target: TruncateSessionCursors = {
        lastStepIdx: postCursors.lastStepIdx,
        lastGenMetaIdx: postCursors.nextMetaIdx - 1,
        lastExecMetaIdx: postCursors.lastExecMetaIdx,
      }
      const evidenceAfterStepIdx =
        attempt.parkedDelivery !== undefined
          ? attempt.parkedDelivery.handoff.preBatchStepIdx
          : (attempt.prePromptCursors?.lastStepIdx ?? -1)
      const toolSegments =
        attempt.parkedDelivery !== undefined
          ? buildDeliveredSegments(
              attempt.parkedDelivery.handoff,
              attempt.parkedDelivery.toolResults,
            )
          : undefined
      const expectInput =
        attempt.parkedDelivery === undefined || attempt.hadSteerBlocks
      const expectedInputBlocks =
        attempt.parkedDelivery !== undefined
          ? attempt.hadSteerBlocks
            ? attempt.steerInfo!.steerBlocks
            : []
          : attempt.preBatchBlocks
      const { joinedText: expectedInputText, images: expectedInputImages } =
        expectInput
          ? extractPromptTextAndImages(expectedInputBlocks)
          : { joinedText: undefined, images: undefined }

      const ownedResult = this.withExclusiveSessionOwnership(
        session.sessionId,
        (holdsActiveProcClaim) => {
          const controlledProof = verifyControlledTurnEvidence(
            this.home,
            session.sessionId,
            {
              afterStepIdx: evidenceAfterStepIdx,
              endStepIdx: postCursors.lastStepIdx,
              ...(toolSegments !== undefined ? { toolSegments } : {}),
              expectInput,
              ...(expectedInputText !== undefined ? { expectedInputText } : {}),
              ...(expectedInputImages !== undefined
                ? { expectedInputImages }
                : {}),
              continuePromptText: CONTINUE_PROMPT,
              continuations: turnRef?.continuations ?? 0,
              expectedAnswerText: attempt.publishedAnswerText,
            },
          )
          if (!controlledProof.ok) {
            return {
              ok: false as const,
              reason: controlledProof.reason,
              baseInvalidated: false,
            }
          }
          return this.extendVerifiedTrajectoryDigestOwned(
            session.sessionId,
            holdsActiveProcClaim,
            attempt.preSnapshot,
            target,
            { liveSession: session },
          )
        },
      )

      if (ownedResult === undefined) {
        this.invalidateVerifiedBase(session.sessionId, {
          liveSession: session,
          conv,
        })
        fallbackReason = 'ownership_claim_failed'
        baseInvalidated = true
      } else if (!ownedResult.ok) {
        fallbackReason = ownedResult.reason
        baseInvalidated = ownedResult.baseInvalidated
        if (ownedResult.baseInvalidated) {
          this.invalidateVerifiedBase(session.sessionId, {
            liveSession: session,
            conv,
          })
        }
      } else {
        const newSnapshot = buildPrefixSnapshot({
          acpSessionId: session.sessionId,
          cursors: target,
          systemHash,
          messages: split.messages,
          coveredCount: coveredByAttempt,
          modes: coveredModes,
          confirmedOwnIndices: coveredConfirmedOwn,
          provider,
          issuedIds: mergeIssuedIds(
            attempt.preSnapshot?.issuedIds,
            attempt.parkedDelivery !== undefined
              ? allDeliveredCallIds(attempt.parkedDelivery.handoff)
              : undefined,
          ),
          ...(attempt.publishedAnswerText.trim().length > 0
            ? {
                pendingAnswer: {
                  text: attempt.publishedAnswerText,
                  provider,
                },
              }
            : {}),
          trajectoryDigest: ownedResult.trajectoryDigest,
          session,
        })
        conv.snapshot = newSnapshot
        conv.liveDirty = false
        const cp = this.snapshotToCheckpoint(conv, newSnapshot)
        if (cp !== undefined) {
          conv.lastCleanCheckpoint = cp
          conv.lastCleanSnapshot = newSnapshot
        }
        advanced = true
      }
    }
    if (!advanced) {
      this.host.log.warn(
        `completed_stream: path=live_dirty reason=${fallbackReason ?? 'unknown'} step=${postCursors?.lastStepIdx ?? -1}`,
      )
      let nextSnapshot = attempt.preSnapshot
      const canReuseLive =
        attempt.parkedDelivery !== undefined &&
        session !== undefined &&
        session.sessionId === attempt.parkedDelivery.handoff.sessionId &&
        !conv.needsRebuild &&
        obs?.needsIsolation !== true &&
        !this.isolatedSids.has(attempt.parkedDelivery.handoff.sessionId)
      const promoted =
        !baseInvalidated && attempt.parkedDelivery !== undefined
          ? this.verifyAndPromoteDeliveredToolBatch({
              conv,
              handoff: attempt.parkedDelivery.handoff,
              toolResults: attempt.parkedDelivery.toolResults,
              preDeliverCursors: attempt.preDeliverCursors,
              batchCoveredCount,
              hadSteerBlocks: attempt.hadSteerBlocks,
              steerInfo: attempt.steerInfo,
              preSteerKnownTools: attempt.preSteerKnownTools,
              systemHash,
              messages: split.messages,
              coveredModes,
              coveredConfirmedOwn,
              provider,
              liveSession: session,
              canReuseLive,
            })
          : undefined
      if (promoted?.baseInvalidated === true) {
        baseInvalidated = true
      }
      if (
        promoted?.provenBatch &&
        canReuseLive &&
        promoted.verifiedSnap !== undefined
      ) {
        nextSnapshot = promoted.verifiedSnap
      }
      this.preservePreSnapshotAndClearPoisonedTool(
        conv,
        baseInvalidated ? undefined : attempt.preSnapshot,
        promoted?.verifiedToolAdvanced ?? false,
        session,
        attempt.initialSession,
        attempt.parkedDelivery?.handoff.sessionId,
      )
      if (session !== undefined) {
        session.trajectoryState = undefined
        restoreSessionKnownTools(session, nextSnapshot, attempt.priorKnownTools)
      }
      conv.snapshot = nextSnapshot
      conv.liveDirty = true
    }
  }

  private async finalizeFailedOrAbortedStream(
    conv: Conversation,
    outcome: 'completed' | 'aborted' | 'error',
    promptSettled: boolean,
    obs: SegmentSettlement | undefined,
    attempt: StreamAttemptState,
    ctx: {
      readonly split: ReturnType<typeof splitSystem>
      readonly systemHash: string
      readonly provider: string
      readonly batchCoveredCount: number
      readonly coveredModes: readonly PrefixKeyMode[]
      readonly coveredConfirmedOwn: ReadonlySet<number> | undefined
    },
  ): Promise<void> {
    const {
      split,
      systemHash,
      provider,
      batchCoveredCount,
      coveredModes,
      coveredConfirmedOwn,
    } = ctx
    let nextSnapshot = attempt.preSnapshot
    let nextLiveDirty =
      !attempt.segmentLaunched &&
      !attempt.resumedParkedTurn &&
      !conv.needsRebuild &&
      conv.session !== undefined &&
      conv.session.sessionId === attempt.preSnapshot?.acpSessionId
        ? conv.liveDirty
        : true
    const session = conv.session
    let verifiedToolAdvanced = false
    let provenBatch = false
    let baseInvalidated =
      attempt.parkedDelivery?.handoff.proofMismatch?.baseInvalidated === true

    if (attempt.parkedDelivery !== undefined) {
      const handoffSid = attempt.parkedDelivery.handoff.sessionId
      const canReuseLive =
        session !== undefined &&
        session.sessionId === handoffSid &&
        !conv.needsRebuild &&
        obs?.needsIsolation !== true &&
        !this.isolatedSids.has(handoffSid)
      const promoted = this.verifyAndPromoteDeliveredToolBatch({
        conv,
        handoff: attempt.parkedDelivery.handoff,
        toolResults: attempt.parkedDelivery.toolResults,
        preDeliverCursors: attempt.preDeliverCursors,
        batchCoveredCount,
        hadSteerBlocks: attempt.hadSteerBlocks,
        steerInfo: attempt.steerInfo,
        preSteerKnownTools: attempt.preSteerKnownTools,
        systemHash,
        messages: split.messages,
        coveredModes,
        coveredConfirmedOwn,
        provider,
        liveSession: session,
        canReuseLive,
      })
      if (promoted.baseInvalidated) {
        baseInvalidated = true
      }
      if (promoted.provenBatch && promoted.verifiedSnap !== undefined) {
        provenBatch = true
        verifiedToolAdvanced = promoted.verifiedToolAdvanced
        if (canReuseLive) {
          nextSnapshot = promoted.verifiedSnap
          const postStepIdx = obs?.evidenceCursors?.lastStepIdx
          nextLiveDirty =
            attempt.hadSteerBlocks ||
            obs?.segmentState !== 'no_new_steps' ||
            postStepIdx === undefined ||
            postStepIdx !== promoted.verifiedSnap.cursors.lastStepIdx
        }
      }
    } else if (
      !attempt.resumedParkedTurn &&
      !attempt.hadSteerBlocks &&
      !conv.needsRebuild &&
      !conv.poisonedSignature &&
      obs?.needsIsolation !== true &&
      session !== undefined &&
      obs?.segmentState === 'no_new_steps' &&
      !obs.hasSubstantiveOutput &&
      !obs.hasThinking &&
      ((outcome === 'error' &&
        (conv.turn === undefined ||
          (conv.turn.failure !== undefined && promptSettled))) ||
        (outcome === 'aborted' && promptSettled))
    ) {
      nextLiveDirty = false
    }

    if (
      session !== undefined &&
      session !== attempt.initialSession &&
      nextSnapshot !== undefined &&
      nextSnapshot.acpSessionId !== session.sessionId
    ) {
      nextSnapshot = undefined
      nextLiveDirty = true
      conv.needsRebuild = true
    }
    this.preservePreSnapshotAndClearPoisonedTool(
      conv,
      baseInvalidated ? undefined : attempt.preSnapshot,
      verifiedToolAdvanced,
      session,
      attempt.initialSession,
      attempt.parkedDelivery?.handoff.sessionId,
    )

    if (session !== undefined && nextLiveDirty) {
      session.trajectoryState = undefined
    }

    if (
      attempt.hadSteerBlocks &&
      !provenBatch &&
      session !== undefined &&
      conv.session === session
    ) {
      await this.isolateSession(conv, session.process, session.sessionId)
    }

    const remainingSession = conv.session
    conv.snapshot = nextSnapshot
    conv.liveDirty = remainingSession !== undefined && nextLiveDirty
    restoreSessionKnownTools(
      remainingSession,
      nextSnapshot,
      attempt.priorKnownTools,
    )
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
    let outcome = 'error' as 'completed' | 'aborted' | 'error'
    let turnRef: AcpTurn | undefined
    let chosenEffort: Effort = this.host.config.defaultEffort
    let handedOffToolCalls = false
    let deferredToolFinish: Extract<StreamChunk, { type: 'finish' }> | undefined
    const provider = this.host.config.provider
    let split!: ReturnType<typeof splitSystem>
    let systemHash = ''
    let preCoveredCount = 0
    let sentPrefixLen = 0
    let batchCoveredCount = 0
    let coveredByAttempt = 0
    let coveredModes: PrefixKeyMode[] = []
    let coveredConfirmedOwn: ReadonlySet<number> | undefined
    const attempt: StreamAttemptState = {
      preSnapshot: undefined,
      initialSession: undefined,
      priorKnownTools: undefined,
      preSteerKnownTools: undefined,
      prePromptCursors: null,
      preDeliverCursors: null,
      preBatchBlocks: [],
      hadSteerBlocks: false,
      steerInfo: undefined,
      emittedToolCallIds: [],
      emittedToolCalls: [],
      publishedVisibleBlocks: [],
      publishedAnswerText: '',
      segmentLaunched: false,
      emittedToolCall: false,
      emittedReasoning: false,
      resumedParkedTurn: false,
      deliveredParkedTools: false,
      parkedDelivery: undefined,
      usedDeltaSession: false,
    }

    const entryGlobalResetSeq = this.globalResetSeq
    const entryResetSeq = this.resetSeqByKey.get(key) ?? 0
    try {
      split = splitSystem(options)
      systemHash = digest(split.system)
      const tools = toBridgeTools(options.tools)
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
      let release: () => void
      try {
        release = await this.mutex.acquire(key, options.signal)
      } catch (err) {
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
        throw err
      }
      let activeConv: Conversation | undefined
      try {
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
        const conv = this.getOrCreateConversation(key, ephemeral)
        activeConv = conv
        conv.inUse = true
        conv.lastUsedMs = this.monotonicNow()
        conv.idleMs = 0
        attempt.preSnapshot = conv.snapshot
        attempt.initialSession = conv.session
        attempt.priorKnownTools =
          conv.session !== undefined
            ? new Map(conv.session.knownTools)
            : undefined
        const startEpoch = conv.epoch
        this.assertPlanValid(
          conv,
          startEpoch,
          undefined,
          entryResetSeq,
          entryGlobalResetSeq,
        )
        const branchState = !ephemeral ? this.branchStates.get(key) : undefined
        conv.toolNames = new Set(tools.map((t) => t.name))

        let pendingSegment:
          | { proc: AcpProcess; session: LiveSession; blocks: AcpPromptBlock[] }
          | undefined
        let resumedSession: LiveSession | undefined

        // Phase 1: Check active or failed parked tool handoff (§4).
        if (!ephemeral && conv.parkedHandoff !== undefined) {
          const handoffResult = await this.resumeOrAbandonParkedHandoff(
            conv,
            conv.parkedHandoff,
            {
              key,
              ephemeral,
              options,
              split,
              systemHash,
              tools,
              provider,
              branchState,
              startEpoch,
              attempt,
            },
          )
          if (handoffResult.resumed) {
            resumedSession = handoffResult.session
            turnRef = handoffResult.turnRef
            chosenEffort = handoffResult.chosenEffort
            batchCoveredCount = handoffResult.batchCoveredCount
            preCoveredCount = handoffResult.preCoveredCount
            sentPrefixLen = handoffResult.sentPrefixLen
            coveredByAttempt = handoffResult.coveredByAttempt
            coveredModes = handoffResult.coveredModes
            coveredConfirmedOwn = handoffResult.coveredConfirmedOwn
          }
        }

        if (options.signal?.aborted) {
          if (turnRef !== undefined) {
            if (resumedSession !== undefined && resumedSession.process.alive) {
              resumedSession.process.cancel(resumedSession.sessionId)
            }
            turnRef.abandon('Request aborted.')
            if (attempt.hadSteerBlocks && resumedSession !== undefined) {
              await this.isolateSession(
                conv,
                resumedSession.process,
                resumedSession.sessionId,
                options.signal,
              )
            }
          }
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

        const excludedSids = new Set<string>(this.poisonedSids)
        const runRecoveryPlan = async () => {
          const plan = await this.prepareRecoveryPlan(conv, {
            key,
            ephemeral,
            split,
            systemHash,
            tools,
            provider,
            branchState,
            excludedSids,
            startEpoch,
            entryResetSeq,
            entryGlobalResetSeq,
            signal: options.signal,
            attempt,
          })
          preCoveredCount = plan.preCoveredCount
          sentPrefixLen = plan.sentPrefixLen
          coveredByAttempt = plan.coveredByAttempt
          coveredModes = plan.coveredModes
          coveredConfirmedOwn = plan.coveredConfirmedOwn
          return plan
        }

        if (!attempt.resumedParkedTurn) {
          try {
            const selected = await runRecoveryPlan()
            pendingSegment = {
              proc: selected.proc,
              session: selected.session,
              blocks: selected.blocks,
            }
          } catch (planErr) {
            if (
              planErr instanceof LlmError &&
              planErr.code === 'ABORTED' &&
              options.signal?.aborted
            ) {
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
            throw planErr
          }
        }

        const preDispatchState = { replannedBeforeDispatch: false }
        const startCtx = {
          options,
          ephemeral,
          startEpoch,
          entryResetSeq,
          entryGlobalResetSeq,
          excludedSids,
          state: preDispatchState,
          attempt,
          replan: runRecoveryPlan,
          onTurnCreated: (turn: AcpTurn) => {
            turnRef = turn
          },
          onChosenEffort: (effort: Effort) => {
            chosenEffort = effort
          },
        }
        const pumpCtx = {
          options,
          startEpoch,
          entryResetSeq,
          entryGlobalResetSeq,
          attempt,
          onFinish: (chunk: Extract<StreamChunk, { type: 'finish' }>) => {
            handedOffToolCalls = chunk.reason.kind === 'tool-calls'
            outcome = chunk.reason.kind === 'aborted' ? 'aborted' : 'completed'
            if (handedOffToolCalls && !ephemeral) deferredToolFinish = chunk
          },
        }

        try {
          if (pendingSegment !== undefined) {
            const started = await this.startSegmentWithPrecheck(
              conv,
              pendingSegment.proc,
              pendingSegment.session,
              pendingSegment.blocks,
              startCtx,
            )
            yield* this.pumpTurnSegment(
              conv,
              started.session,
              started.turn,
              pumpCtx,
            )
          } else {
            yield* this.pumpTurnSegment(
              conv,
              resumedSession!,
              turnRef!,
              pumpCtx,
            )
          }
        } catch (err) {
          // Transparent 1-shot reopen on stale_session (-32002) or process exit
          // before any output, reasoning, or tool call has been published.
          const mapped = mapError(err, {
            runtimeDisposing: this.lifecycle !== 'active',
          })
          if (
            mapped.code === 'ABORTED' &&
            options.signal?.aborted &&
            !attempt.emittedToolCall &&
            attempt.publishedAnswerText.length === 0 &&
            !attempt.emittedReasoning
          ) {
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
          const canRetryRebuild =
            attempt.usedDeltaSession &&
            !attempt.resumedParkedTurn &&
            mapped.kind === 'stale_session' &&
            !attempt.emittedToolCall &&
            attempt.publishedAnswerText.length === 0 &&
            !attempt.emittedReasoning &&
            !(turnRef?.segmentHasOutput ?? false) &&
            !(turnRef?.segmentHasThinking ?? false) &&
            !(turnRef?.segmentHasToolCall ?? false) &&
            !options.signal?.aborted &&
            conv.epoch === startEpoch &&
            (conv.turn === undefined || conv.turn.parked.size === 0)
          if (!canRetryRebuild) throw err

          await this.cleanupStaleSessionBeforeReopen(
            conv,
            key,
            excludedSids,
            attempt,
            {
              startEpoch,
              entryResetSeq,
              entryGlobalResetSeq,
              signal: options.signal,
            },
          )
          turnRef = undefined
          const reopened = await runRecoveryPlan()
          const retryStarted = await this.startSegmentWithPrecheck(
            conv,
            reopened.proc,
            reopened.session,
            reopened.blocks,
            startCtx,
          )
          yield* this.pumpTurnSegment(
            conv,
            retryStarted.session,
            retryStarted.turn,
            pumpCtx,
          )
        }
        if (!handedOffToolCalls && turnRef?.isActive) {
          turnRef.abandon('Stream closed before completion.')
        }
      } finally {
        try {
          const conv = activeConv
          if (conv) {
            conv.inUse = false
            conv.lastUsedMs = this.monotonicNow()
            if (conv.ephemeral) {
              await this.finalizeEphemeralStream(conv, key, options.signal)
            } else {
              if (
                conv.turn &&
                (outcome === 'error' || outcome === 'aborted') &&
                conv.turn.isActive
              ) {
                if (conv.session?.process.alive) {
                  conv.session.process.cancel(conv.session.sessionId)
                }
                conv.turn.abandon(
                  outcome === 'aborted'
                    ? 'Request aborted.'
                    : 'Stream terminated with error.',
                )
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
              const obs = turnRef?.latestSettlement
              if (conv.poisonedSignature && conv.session !== undefined) {
                this.poisonedSids.add(conv.session.sessionId)
              }
              if (
                (obs?.needsIsolation === true ||
                  conv.needsRebuild ||
                  (attempt.hadSteerBlocks && outcome === 'aborted') ||
                  (outcome === 'error' && !promptSettled) ||
                  (outcome === 'aborted' && !promptSettled)) &&
                conv.session !== undefined
              ) {
                await this.isolateSession(
                  conv,
                  conv.session.process,
                  conv.session.sessionId,
                  options.signal,
                )
              }

              if (handedOffToolCalls) {
                this.finalizeParkedToolHandoff(conv, key, turnRef, attempt, {
                  options,
                  split,
                  systemHash,
                  provider,
                  preCoveredCount,
                  sentPrefixLen,
                  batchCoveredCount,
                  coveredModes,
                  coveredConfirmedOwn,
                })
              } else if (outcome === 'completed') {
                this.finalizeCompletedStream(conv, turnRef, obs, attempt, {
                  split,
                  systemHash,
                  provider,
                  batchCoveredCount,
                  coveredByAttempt,
                  coveredModes,
                  coveredConfirmedOwn,
                })
              } else {
                await this.finalizeFailedOrAbortedStream(
                  conv,
                  outcome,
                  promptSettled,
                  obs,
                  attempt,
                  {
                    split,
                    systemHash,
                    provider,
                    batchCoveredCount,
                    coveredModes,
                    coveredConfirmedOwn,
                  },
                )
              }
              if (
                conv.turn &&
                !conv.turn.isActive &&
                conv.parkedHandoff === undefined
              ) {
                conv.turn = undefined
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
    if (deferredToolFinish !== undefined) yield deferredToolFinish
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
          this.poisonedSids.add(session.sessionId)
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
        this.poisonedSids.add(session.sessionId)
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

  private applySessionConfigOptions(
    session: LiveSession,
    options: readonly AcpConfigOption[],
    source: 'open' | 'update' | 'model_write' | 'effort_write',
    fallback?: { readonly model?: string; readonly effort?: Effort },
  ): void {
    if (options.length === 0) {
      if (source === 'open') {
        session.configOptions = []
        session.model = fallback?.model
        session.effort = fallback?.effort
      } else if (source === 'update') {
        session.configOptions = []
        session.model = undefined
        session.effort = undefined
      } else if (source === 'model_write') {
        if (fallback?.model !== undefined && session.model !== fallback.model) {
          session.model = fallback.model
          session.effort = undefined
        }
      } else if (source === 'effort_write') {
        if (fallback?.effort !== undefined) {
          session.effort = fallback.effort
        }
      }
      return
    }

    session.configOptions = [...options]
    const modelOption = findConfigOption(options, 'model')
    const levelOption = findConfigOption(options, 'thought_level')
    const prevModel = session.model

    if (modelOption !== undefined) {
      if (
        typeof modelOption.currentValue === 'string' &&
        modelOption.currentValue.length > 0
      ) {
        session.model = modelOption.currentValue
      } else if (source === 'open') {
        session.model = fallback?.model
      } else {
        session.model = undefined
      }
    } else if (source === 'open') {
      session.model = fallback?.model
    } else if (source === 'model_write' || source === 'effort_write') {
      session.model = undefined
    }

    const modelChanged = prevModel !== session.model

    if (levelOption !== undefined) {
      session.effort = asEffort(levelOption.currentValue)
    } else if (source === 'open') {
      session.effort = modelOption === undefined ? fallback?.effort : undefined
    } else if (
      modelChanged ||
      modelOption !== undefined ||
      source === 'model_write' ||
      source === 'effort_write'
    ) {
      session.effort = undefined
    }

    if (
      source !== 'open' &&
      this.lifecycle === 'active' &&
      !this.shutdown.signal.aborted &&
      this.catalog.observe(options)
    ) {
      this.notifyModelsChanged()
    }
  }

  private async selectModelAndEffort(
    proc: AcpProcess,
    session: LiveSession,
    model: string,
    requestedEffort: Effort | undefined,
    signal?: AbortSignal,
  ): Promise<Effort> {
    const writeConfigOption = async (
      configId: 'model' | 'thought_level',
      value: string,
      source: 'model_write' | 'effort_write',
      fallback: { readonly model?: string; readonly effort?: Effort },
    ): Promise<void> => {
      let settled = false
      const writePromise = proc.setConfigOption(
        session.sessionId,
        configId,
        value,
        (opts) => {
          if (
            settled ||
            signal?.aborted ||
            this.lifecycle !== 'active' ||
            this.isolatedSids.has(session.sessionId)
          ) {
            return
          }
          this.applySessionConfigOptions(session, opts, source, fallback)
        },
      )
      writePromise.catch(() => {})
      try {
        await abortable(writePromise, signal)
      } finally {
        settled = true
      }
    }

    if (session.model !== model) {
      await writeConfigOption('model', model, 'model_write', { model })
      const cursors = readSessionCursors(this.home, session.sessionId)
      session.metaFloorIdx = cursors === null ? null : cursors.nextMetaIdx
    }
    const resolved = resolveEffectiveEffort(
      this.catalog,
      this.host.config.defaultEffort,
      model,
      requestedEffort,
      session.configOptions,
      session.effort,
    )
    if (
      resolved.selectable &&
      resolved.effort !== undefined &&
      session.effort !== resolved.effort
    ) {
      await writeConfigOption(
        'thought_level',
        resolved.effort,
        'effort_write',
        { effort: resolved.effort },
      )
    }
    return verifySessionEffectiveConfig(
      this.catalog,
      this.host.config.defaultEffort,
      session.model,
      session.effort,
      session.configOptions,
      model,
      requestedEffort,
    )
  }
  private assertPlanValid(
    conv: Conversation,
    startEpoch: number,
    signal?: AbortSignal,
    entryResetSeq?: number,
    entryGlobalResetSeq?: number,
  ): void {
    if (this.lifecycle !== 'active') {
      throw new LlmError(
        'Antigravity ACP runtime is disposed.',
        'PROVIDER_ERROR',
        { kind: 'disposed', disposition: 'permanent' },
      )
    }
    if (signal?.aborted) {
      throw new LlmError('Request aborted', 'ABORTED', {
        kind: 'aborted',
        disposition: 'aborted',
      })
    }
    if (
      this.conversations.get(conv.key) !== conv ||
      conv.epoch !== startEpoch ||
      (entryResetSeq !== undefined &&
        (this.resetSeqByKey.get(conv.key) ?? 0) !== entryResetSeq) ||
      (entryGlobalResetSeq !== undefined &&
        this.globalResetSeq !== entryGlobalResetSeq)
    ) {
      throw new LlmError('Request aborted', 'ABORTED', {
        kind: 'aborted',
        disposition: 'aborted',
      })
    }
  }

  private isolateSession(
    conv: Conversation,
    proc: AcpProcess | undefined,
    sessionId: string,
    signal?: AbortSignal,
  ): Promise<void> {
    this.isolatedSids.add(sessionId)
    proc?.detachListener(sessionId)
    if (conv.session?.sessionId === sessionId) {
      this.clearSession(conv)
    }
    const existing = this.closingIsolatedCloses.get(sessionId)
    if (existing !== undefined) {
      return this.awaitBoundedClose(existing, signal)
    }
    if (proc === undefined || proc.hasExited) {
      return Promise.resolve()
    }
    this.deferSessionCleanup(proc, sessionId)
    if (!proc.alive) {
      return Promise.resolve()
    }
    const slotKey = `isolated:${sessionId}`
    this.closingSessionSlots.set(slotKey, sessionId)
    const closeWork = proc
      .closeSession(sessionId)
      .then(
        (closed) => {
          if (closed || proc.hasExited) {
            this.releaseClaimedSession(proc, sessionId)
            this.removeUncheckpointedArtifacts(sessionId)
          }
        },
        () => {},
      )
      .finally(() => {
        this.closingIsolatedCloses.delete(sessionId)
        this.closingSessionSlots.delete(slotKey)
      })
    this.closingIsolatedCloses.set(sessionId, closeWork)
    return this.awaitBoundedClose(closeWork, signal)
  }

  private async awaitBoundedClose(
    closePromise: Promise<void>,
    signal?: AbortSignal,
  ): Promise<void> {
    if (signal?.aborted) {
      await settleWithTimeout(closePromise, 2_000)
      return
    }
    if (signal !== undefined) {
      await abortable(closePromise, signal).catch(() =>
        settleWithTimeout(closePromise, 2_000),
      )
      return
    }
    await closePromise
  }


  private async abandonParkedHandoff(
    conv: Conversation,
    handoff: ParkedHandoffState,
    signal?: AbortSignal,
    options?: { readonly isolate?: boolean },
  ): Promise<void> {
    conv.parkedHandoff = undefined
    const sid = handoff.sessionId
    const proc = conv.session?.sessionId === sid ? conv.session.process : undefined
    const wasActive = handoff.turn.isActive
    if (wasActive && proc?.alive) {
      proc.cancel(sid)
    }
    handoff.turn.abandon('Parked tool handoff invalidated.')
    if (conv.turn === handoff.turn) conv.turn = undefined
    if (wasActive) {
      const settled = await settleWithTimeout(
        handoff.turn.promptSettled.promise,
        2_000,
        signal,
      )
      if ((!settled || options?.isolate) && proc !== undefined) {
        await this.isolateSession(conv, proc, sid, signal)
      } else {
        conv.liveDirty = true
      }
    } else if (proc !== undefined) {
      await this.isolateSession(conv, proc, sid, signal)
    } else if (options?.isolate) {
      this.isolatedSids.add(sid)
    }
  }

  private verifyAndPromoteDeliveredToolBatch(params: {
    readonly conv: Conversation
    readonly handoff: ParkedHandoffState
    readonly toolResults: readonly Extract<RequestMessage, { role: 'tool' }>[]
    readonly preDeliverCursors: SessionCursors | null
    readonly batchCoveredCount: number
    readonly hadSteerBlocks: boolean
    readonly steerInfo:
      | {
          readonly preSteerCursors: SessionCursors | null
          readonly steerBlocks: readonly AcpPromptBlock[]
        }
      | undefined
    readonly preSteerKnownTools: ReadonlyMap<string, string> | undefined
    readonly systemHash: string
    readonly messages: readonly RequestMessage[]
    readonly coveredModes: readonly PrefixKeyMode[]
    readonly coveredConfirmedOwn: ReadonlySet<number> | undefined
    readonly provider: string
    readonly liveSession: LiveSession | undefined
    readonly canReuseLive: boolean
  }): {
    readonly provenBatch: boolean
    readonly verifiedSnap?: PrefixSnapshot
    readonly verifiedToolAdvanced: boolean
    readonly baseInvalidated: boolean
  } {
    const {
      conv,
      handoff,
      toolResults,
      preDeliverCursors,
      batchCoveredCount,
      hadSteerBlocks,
      steerInfo,
      preSteerKnownTools,
      systemHash,
      messages,
      coveredModes,
      coveredConfirmedOwn,
      provider,
      liveSession,
      canReuseLive,
    } = params
    const handoffSid = handoff.sessionId
    if (handoff.proofMismatch !== undefined) {
      return {
        provenBatch: false,
        verifiedToolAdvanced: false,
        baseInvalidated: handoff.proofMismatch.baseInvalidated,
      }
    }
    if (
      conv.poisonedSignature ||
      preDeliverCursors === null ||
      this.poisonedSids.has(handoffSid) ||
      resolveSessionDbPath(this.home, handoffSid).kind !== 'ok'
    ) {
      return {
        provenBatch: false,
        verifiedToolAdvanced: false,
        baseInvalidated: false,
      }
    }
    const proof = this.verifyDeliveredParkedBatchProof(
      handoffSid,
      handoff,
      toolResults,
      {
        conv,
        batchCoveredCount,
        preDeliverCursors,
        hadSteerBlocks,
        steerInfo,
        preSteerKnownTools,
        liveSession: canReuseLive ? liveSession : undefined,
      },
    )
    if (proof.status !== 'proven') {
      return {
        provenBatch: false,
        verifiedToolAdvanced: false,
        baseInvalidated:
          proof.status === 'mismatch' ? proof.baseInvalidated : false,
      }
    }
    const verifiedSnap = buildPrefixSnapshot({
      acpSessionId: handoffSid,
      cursors: proof.batchCursors,
      systemHash,
      messages,
      coveredCount: proof.coveredCount,
      modes: coveredModes,
      confirmedOwnIndices: coveredConfirmedOwn,
      provider,
      issuedIds: mergeIssuedIds(
        handoff.preToolSnapshot.issuedIds,
        proof.issuedCallIds,
      ),
      trajectoryDigest: proof.trajectoryDigest,
      session:
        liveSession?.sessionId === handoffSid
          ? liveSession
          : {
              advertisedTools: handoff.advertisedTools,
              knownTools: handoff.knownTools,
              hasHistory: handoff.preToolSnapshot.hasHistory,
              model: handoff.model,
              effort: handoff.effort,
            },
      knownToolsOverride: proof.knownTools,
    })
    const verifiedToolAdvanced =
      proof.coveredCount >= 2 &&
      endsWithCompleteToolGroup(messages.slice(0, proof.coveredCount)) &&
      this.promoteVerifiedToolSnapshot(conv, verifiedSnap, liveSession)
    return {
      provenBatch: true,
      verifiedSnap,
      verifiedToolAdvanced,
      baseInvalidated: false,
    }
  }

  private preservePreSnapshotAndClearPoisonedTool(
    conv: Conversation,
    preSnapshot: PrefixSnapshot | undefined,
    verifiedToolAdvanced: boolean,
    session: LiveSession | undefined,
    initialSession: LiveSession | undefined,
    parkedHandoffSid: string | undefined,
  ): void {
    if (
      !verifiedToolAdvanced &&
      preSnapshot !== undefined &&
      (conv.verifiedToolSnapshot === undefined ||
        preSnapshot.prefixKeys.length >
          conv.verifiedToolSnapshot.prefixKeys.length)
    ) {
      this.promoteVerifiedToolSnapshot(conv, preSnapshot, session)
    }
    if (
      conv.poisonedSignature &&
      conv.verifiedToolSnapshot !== undefined &&
      (conv.session?.sessionId === conv.verifiedToolSnapshot.acpSessionId ||
        initialSession?.sessionId === conv.verifiedToolSnapshot.acpSessionId ||
        parkedHandoffSid === conv.verifiedToolSnapshot.acpSessionId ||
        this.poisonedSids.has(conv.verifiedToolSnapshot.acpSessionId))
    ) {
      conv.verifiedToolSnapshot = undefined
      this.recomputeCheckpointedAcpIds()
    }
  }

  private invalidateVerifiedBase(
    sessionId: string,
    ctx: { readonly liveSession?: LiveSession; readonly conv?: Conversation },
  ): void {
    if (
      ctx.liveSession !== undefined &&
      ctx.liveSession.sessionId === sessionId
    ) {
      ctx.liveSession.trajectoryState = undefined
    }
    if (ctx.conv?.verifiedToolSnapshot?.acpSessionId === sessionId) {
      ctx.conv.verifiedToolSnapshot = undefined
      this.recomputeCheckpointedAcpIds()
    }
  }

  private extendVerifiedTrajectoryDigestOwned(
    sessionId: string,
    holdsActiveProcClaim: boolean,
    preSnap: PrefixSnapshot | undefined,
    targetCursors: TruncateSessionCursors,
    ctx: { readonly liveSession?: LiveSession },
  ):
    | { readonly ok: true; readonly trajectoryDigest: string }
    | {
        readonly ok: false
        readonly reason: string
        readonly baseInvalidated: boolean
      } {
    const hasNonEmptyBase =
      preSnap !== undefined && preSnap.cursors.lastStepIdx >= 0
    if (hasNonEmptyBase && preSnap.trajectoryDigest === undefined) {
      return {
        ok: false,
        reason: 'missing_base_digest',
        baseInvalidated: true,
      }
    }
    if (
      hasNonEmptyBase &&
      (targetCursors.lastStepIdx < preSnap.cursors.lastStepIdx ||
        targetCursors.lastGenMetaIdx < preSnap.cursors.lastGenMetaIdx ||
        targetCursors.lastExecMetaIdx < preSnap.cursors.lastExecMetaIdx)
    ) {
      return {
        ok: false,
        reason: 'non_monotonic_cursors',
        baseInvalidated: true,
      }
    }
    if (preSnap !== undefined) {
      const existingSidecar = readSessionToolsSidecar(this.home, sessionId)
      if (
        existingSidecar !== undefined &&
        digest(existingSidecar) !== preSnap.toolsDigest
      ) {
        return {
          ok: false,
          reason: 'tools_sidecar_mismatch',
          baseInvalidated: true,
        }
      }
    }

    const canReuseLiveState =
      holdsActiveProcClaim &&
      ctx.liveSession !== undefined &&
      ctx.liveSession.sessionId === sessionId &&
      !this.isolatedSids.has(sessionId)
    const baseState =
      hasNonEmptyBase &&
      canReuseLiveState &&
      ctx.liveSession.trajectoryState !== undefined &&
      ctx.liveSession.trajectoryState.cursors.lastStepIdx ===
        preSnap.cursors.lastStepIdx &&
      ctx.liveSession.trajectoryState.cursors.lastGenMetaIdx ===
        preSnap.cursors.lastGenMetaIdx &&
      ctx.liveSession.trajectoryState.cursors.lastExecMetaIdx ===
        preSnap.cursors.lastExecMetaIdx &&
      ctx.liveSession.trajectoryState.digest === preSnap.trajectoryDigest
        ? ctx.liveSession.trajectoryState
        : undefined

    if (baseState !== undefined) {
      const trajRes = computeSessionTrajectoryDigestIncremental(
        this.home,
        sessionId,
        targetCursors,
        baseState,
      )
      if (!trajRes.ok) {
        return { ok: false, reason: trajRes.reason, baseInvalidated: false }
      }
      ctx.liveSession!.trajectoryState = trajRes.state
      return { ok: true, trajectoryDigest: trajRes.proof.digest }
    }

    if (hasNonEmptyBase) {
      const checks = computeSessionTrajectoryDigests(
        this.home,
        sessionId,
        [preSnap.cursors, targetCursors],
        [preSnap.trajectoryDigest, undefined],
      )
      if (!checks[0]?.ok) {
        return {
          ok: false,
          reason: 'base_digest_mismatch',
          baseInvalidated: true,
        }
      }
      if (!checks[1]?.ok) {
        return {
          ok: false,
          reason: checks[1]?.reason ?? 'target_digest_failed',
          baseInvalidated: false,
        }
      }
      if (canReuseLiveState) {
        const stateRes = computeSessionTrajectoryDigestIncremental(
          this.home,
          sessionId,
          targetCursors,
          undefined,
        )
        ctx.liveSession!.trajectoryState = stateRes.ok
          ? stateRes.state
          : undefined
      }
      return { ok: true, trajectoryDigest: checks[1].proof.digest }
    }

    const trajRes = computeSessionTrajectoryDigestIncremental(
      this.home,
      sessionId,
      targetCursors,
      undefined,
    )
    if (!trajRes.ok) {
      return { ok: false, reason: trajRes.reason, baseInvalidated: false }
    }
    if (canReuseLiveState) {
      ctx.liveSession!.trajectoryState = trajRes.state
    }
    return { ok: true, trajectoryDigest: trajRes.proof.digest }
  }

  private verifyDeliveredParkedBatchProof(
    sessionId: string,
    handoff: ParkedHandoffState,
    toolResults: readonly Extract<RequestMessage, { role: 'tool' }>[],
    ctx: {
      readonly batchCoveredCount: number
      readonly preDeliverCursors: SessionCursors
      readonly hadSteerBlocks: boolean
      readonly steerInfo:
        | {
            readonly preSteerCursors: SessionCursors | null
            readonly steerBlocks: readonly AcpPromptBlock[]
          }
        | undefined
      readonly preSteerKnownTools: ReadonlyMap<string, string> | undefined
      readonly liveSession?: LiveSession
      readonly conv?: Conversation
    },
  ):
    | {
        readonly status: 'proven'
        readonly batchCursors: TruncateSessionCursors
        readonly trajectoryDigest: string
        readonly coveredCount: number
        readonly knownTools: Readonly<Record<string, string>>
        readonly issuedCallIds: readonly string[]
      }
    | {
        readonly status: 'in_progress'
        readonly pendingPlannerRemaining: number
      }
    | {
        readonly status: 'mismatch'
        readonly reason: string
        readonly baseInvalidated: boolean
      } {
    if (handoff.proofMismatch !== undefined) {
      return {
        status: 'mismatch',
        reason: handoff.proofMismatch.reason,
        baseInvalidated: handoff.proofMismatch.baseInvalidated,
      }
    }
    const segments = buildDeliveredSegments(handoff, toolResults)
    const fromStepIdx = Math.max(0, handoff.preBatchStepIdx + 1)

    const ownedResult = this.withExclusiveSessionOwnership(
      sessionId,
      (holdsActiveProcClaim) => {
        let boundStepIdx: number
        let cursorSource: SessionCursors
        let knownTools: Readonly<Record<string, string>>
        if (ctx.hadSteerBlocks) {
          const preSteerCursors = ctx.steerInfo?.preSteerCursors
          if (
            preSteerCursors === undefined ||
            preSteerCursors === null ||
            preSteerCursors.lastStepIdx <= handoff.preBatchStepIdx
          ) {
            return {
              status: 'mismatch' as const,
              reason: 'missing_or_mismatched_tool_step',
              baseInvalidated: false,
            }
          }
          boundStepIdx = preSteerCursors.lastStepIdx
          cursorSource = preSteerCursors
          knownTools = Object.fromEntries(
            ctx.preSteerKnownTools ?? handoff.knownTools,
          )
        } else {
          const rollbackCursors = resolveStepRollbackCursors(
            this.home,
            sessionId,
            ctx.preDeliverCursors,
          )
          boundStepIdx =
            rollbackCursors !== null
              ? rollbackCursors.lastStepIdx
              : ctx.preDeliverCursors.lastStepIdx
          if (boundStepIdx <= handoff.preBatchStepIdx) {
            return {
              status: 'mismatch' as const,
              reason: 'missing_or_mismatched_tool_step',
              baseInvalidated: false,
            }
          }
          cursorSource = ctx.preDeliverCursors
          knownTools = Object.fromEntries(handoff.knownTools)
        }

        const res = verifyToolBatchWindow(this.home, sessionId, {
          fromStepIdx,
          toStepIdx: boundStepIdx,
          segments,
        })
        if (res.status === 'in_progress') {
          return {
            status: 'in_progress' as const,
            pendingPlannerRemaining: res.pendingPlannerRemaining,
          }
        }
        if (res.status === 'mismatch') {
          return {
            status: 'mismatch' as const,
            reason: res.reason,
            baseInvalidated: false,
          }
        }

        const batchCursors: TruncateSessionCursors = {
          lastStepIdx: res.batchEndStepIdx,
          lastGenMetaIdx: cursorSource.nextMetaIdx - 1,
          lastExecMetaIdx: cursorSource.lastExecMetaIdx,
        }
        const digestRes = this.extendVerifiedTrajectoryDigestOwned(
          sessionId,
          holdsActiveProcClaim,
          handoff.preToolSnapshot,
          batchCursors,
          { liveSession: ctx.liveSession },
        )
        if (!digestRes.ok) {
          return {
            status: 'mismatch' as const,
            reason: digestRes.reason,
            baseInvalidated: digestRes.baseInvalidated,
          }
        }

        return {
          status: 'proven' as const,
          batchCursors,
          trajectoryDigest: digestRes.trajectoryDigest,
          coveredCount: ctx.batchCoveredCount,
          knownTools,
          issuedCallIds: allDeliveredCallIds(handoff),
        }
      },
    )

    if (ownedResult === undefined) {
      this.invalidateVerifiedBase(sessionId, ctx)
      return {
        status: 'mismatch',
        reason: 'ownership_claim_failed',
        baseInvalidated: true,
      }
    }
    if (ownedResult.status === 'mismatch') {
      if (ownedResult.baseInvalidated) {
        this.invalidateVerifiedBase(sessionId, ctx)
      } else if (ctx.liveSession !== undefined) {
        ctx.liveSession.trajectoryState = undefined
      }
    }
    return ownedResult
  }

  private snapshotToCheckpoint(
    conv: Conversation,
    snapshot: PrefixSnapshot,
  ): SessionCheckpoint | undefined {
    const session = conv.session
    if (
      session === undefined ||
      conv.inUse ||
      conv.turn?.isActive ||
      conv.needsRebuild ||
      conv.liveDirty ||
      conv.parkedHandoff !== undefined ||
      snapshot.cursors.lastStepIdx < 0
    ) {
      return undefined
    }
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
      acpSessionId: snapshot.acpSessionId,
      lastStepIdx: snapshot.cursors.lastStepIdx,
      lastGenMetaIdx: snapshot.cursors.lastGenMetaIdx,
      lastExecMetaIdx: snapshot.cursors.lastExecMetaIdx,
      systemHash: snapshot.systemHash,
      knownIds: [...snapshot.knownIds],
      issuedIds: [...(snapshot.issuedIds ?? [])],
      toolsDigest: snapshot.toolsDigest,
      knownTools: { ...snapshot.knownTools },
      ...(snapshot.model !== undefined ? { model: snapshot.model } : {}),
      ...(snapshot.effort !== undefined ? { effort: snapshot.effort } : {}),
      hasHistory: snapshot.hasHistory,
    }
  }

  private tryFastLiveDelta(
    conv: Conversation,
    params: {
      readonly key: string
      readonly ephemeral: boolean
      readonly proc: AcpProcess
      readonly split: ReturnType<typeof splitSystem>
      readonly systemHash: string
      readonly provider: string
      readonly branchState: CommittedBranchState | undefined
      readonly excludedSids: ReadonlySet<string>
      readonly supportsImages: boolean
    },
  ):
    | {
        readonly hit: {
          session: LiveSession
          blocks: AcpPromptBlock[]
          snapshot: PrefixSnapshot
          match: PrefixMatchResult
          usedDelta: boolean
        }
      }
    | { readonly hit: undefined; readonly cachedLiveFastMatch?: MatchedPrefixOnly } {
    const {
      key,
      ephemeral,
      proc,
      split,
      systemHash,
      provider,
      branchState,
      excludedSids,
      supportsImages,
    } = params
    const liveFastEligible =
      !ephemeral &&
      conv.session !== undefined &&
      conv.session.process === proc &&
      conv.session.process.alive &&
      !conv.needsRebuild &&
      conv.snapshot !== undefined &&
      conv.session.sessionId === conv.snapshot.acpSessionId &&
      this.claimedByProc.get(proc)?.has(conv.session.sessionId) === true &&
      !conv.liveDirty &&
      !excludedSids.has(conv.session.sessionId) &&
      !this.isolatedSids.has(conv.session.sessionId)

    if (!liveFastEligible) return { hit: undefined }

    const liveSnap = conv.snapshot!
    const liveMatch = matchPrefixOnly(
      { systemHash, messages: split.messages, provider },
      toMatchCandidate(liveSnap, provider, branchState?.projectedStrictKeys),
    )
    if (liveMatch === undefined) return { hit: undefined }

    let maxOtherCover = 0
    const resumableCheck = this.resumableSessions.get(key)
    if (
      resumableCheck !== undefined &&
      !excludedSids.has(resumableCheck.snapshot.acpSessionId) &&
      !this.isolatedSids.has(resumableCheck.snapshot.acpSessionId)
    ) {
      maxOtherCover = Math.max(
        maxOtherCover,
        resumableCheck.snapshot.prefixKeys.length +
          (resumableCheck.snapshot.pendingAnswer !== undefined ? 1 : 0),
      )
    }
    if (branchState !== undefined) {
      for (const cp of branchState.candidates) {
        if (!this.poisonedSids.has(cp.acpSessionId)) {
          maxOtherCover = Math.max(maxOtherCover, cp.knownIds.length + 1)
        }
      }
      for (const ref of branchState.recoveryRefs ?? []) {
        if (!this.poisonedSids.has(ref.acpSessionId)) {
          maxOtherCover = Math.max(maxOtherCover, ref.coveredCount)
        }
      }
    }
    if (
      !conv.poisonedSignature &&
      conv.lastCleanCheckpoint !== undefined &&
      !this.poisonedSids.has(conv.lastCleanCheckpoint.acpSessionId)
    ) {
      maxOtherCover = Math.max(
        maxOtherCover,
        conv.lastCleanCheckpoint.knownIds.length + 1,
      )
    }
    if (
      !conv.poisonedSignature &&
      conv.verifiedToolSnapshot !== undefined &&
      !this.poisonedSids.has(conv.verifiedToolSnapshot.acpSessionId)
    ) {
      maxOtherCover = Math.max(
        maxOtherCover,
        conv.verifiedToolSnapshot.prefixKeys.length,
      )
    }
    if (liveMatch.coveredCount >= maxOtherCover) {
      const blocks = projectMatchedTail(liveMatch)
      if (!hasSendablePromptContent(blocks)) {
        assertSendableBlocks([], supportsImages)
      }
      if (supportsImages || !hasImageBlock(blocks)) {
        const session = conv.session!
        this.host.log.warn(
          `recovery: path=live_delta covered=${liveMatch.coveredCount} tail=${liveMatch.tail.length} kind=${liveMatch.tailKind}`,
        )
        return {
          hit: {
            session,
            blocks,
            snapshot: liveSnap,
            match: {
              coveredCount: liveMatch.coveredCount,
              tail: liveMatch.tail,
              tailKind: liveMatch.tailKind,
              blocks,
            },
            usedDelta: true,
          },
        }
      }
    }
    return { hit: undefined, cachedLiveFastMatch: liveMatch }
  }

  private verifyRecoveryCandidate(
    conv: Conversation,
    candIdx: number,
    cand: RecoveryCandidate & { readonly match: MatchedPrefixOnly },
    rawCandidates: readonly RecoveryCandidate[],
    params: {
      readonly messages: readonly RequestMessage[]
      readonly systemHash: string
      readonly provider: string
      readonly seenDbCheckSids: Set<string>
      readonly batchedTrajSids: Set<string>
      readonly trajResultsByCandIdx: Map<number, TrajectoryVerifyResult>
    },
  ):
    | {
        readonly ok: false
        readonly elimination: string
        readonly markSourceFailed?: boolean
      }
    | {
        readonly ok: true
        readonly advertisedTools: readonly BridgeTool[]
        readonly provenKnownTools: Readonly<Record<string, string>>
        readonly verifiedTrajectoryDigest: string | undefined
        readonly durableProofReq: DurableTurnProofRequest | undefined
      } {
    const {
      messages,
      systemHash,
      provider,
      seenDbCheckSids,
      batchedTrajSids,
      trajResultsByCandIdx,
    } = params
    if (cand.cursors.lastStepIdx < 0) {
      const isCheckpoint =
        cand.kind === 'clean_checkpoint' ||
        cand.kind === 'branch_checkpoint' ||
        cand.kind === 'recovery_ref' ||
        cand.kind === 'verified_tool_snapshot'
      if (
        isCheckpoint ||
        cand.match.coveredCount > 0 ||
        cand.cursors.lastStepIdx !== -1 ||
        cand.cursors.lastGenMetaIdx !== -1 ||
        cand.cursors.lastExecMetaIdx !== -1
      ) {
        return {
          ok: false,
          elimination: `${cand.acpSessionId}:invalid_negative_cursor`,
        }
      }
    }

    if (resolveSessionDbPath(this.home, cand.acpSessionId).kind !== 'ok') {
      return {
        ok: false,
        elimination: `${cand.acpSessionId}:db_missing_or_invalid`,
        markSourceFailed: true,
      }
    }
    if (this.isSessionBlockedForReuse(conv, cand.acpSessionId)) {
      return {
        ok: false,
        elimination: `${cand.acpSessionId}:ownership_blocked`,
        markSourceFailed: true,
      }
    }
    const advertisedTools =
      cand.kind === 'verified_tool_snapshot'
        ? readSessionToolsSidecar(this.home, cand.acpSessionId)
        : (cand.advertisedTools ??
          readSessionToolsSidecar(this.home, cand.acpSessionId))
    if (advertisedTools === undefined) {
      return {
        ok: false,
        elimination: `${cand.acpSessionId}:sidecar_missing`,
      }
    }
    const actualToolsDigest = digest(advertisedTools)
    if (
      cand.toolsDigest !== undefined &&
      actualToolsDigest !== cand.toolsDigest
    ) {
      return {
        ok: false,
        elimination: `${cand.acpSessionId}:tools_digest_mismatch`,
      }
    }

    const isFallbackForSid = seenDbCheckSids.has(cand.acpSessionId)
    seenDbCheckSids.add(cand.acpSessionId)
    const verifyTrajectoryForCandidate = (
      expectedDigest: string | undefined,
    ): TrajectoryVerifyResult => {
      const cached = trajResultsByCandIdx.get(candIdx)
      if (cached !== undefined) return cached
      if (!isFallbackForSid || batchedTrajSids.has(cand.acpSessionId)) {
        const single = computeSessionTrajectoryDigests(
          this.home,
          cand.acpSessionId,
          [cand.cursors],
          expectedDigest !== undefined ? [expectedDigest] : undefined,
        )[0]!
        trajResultsByCandIdx.set(candIdx, single)
        return single
      }
      batchedTrajSids.add(cand.acpSessionId)
      const batchIndices: number[] = [candIdx]
      const batchTargets: TruncateSessionCursors[] = [cand.cursors]
      const batchExpected: (string | undefined)[] = [expectedDigest]
      for (let j = candIdx + 1; j < rawCandidates.length; j++) {
        const other = rawCandidates[j]!
        if (other.acpSessionId !== cand.acpSessionId) continue
        if (trajResultsByCandIdx.has(j)) continue
        if (
          other.systemHash !== systemHash ||
          other.expectedCoveredCount > messages.length ||
          other.cursors.lastStepIdx < 0 ||
          other.cursors.lastStepIdx > cand.cursors.lastStepIdx ||
          other.cursors.lastGenMetaIdx > cand.cursors.lastGenMetaIdx ||
          other.cursors.lastExecMetaIdx > cand.cursors.lastExecMetaIdx
        ) {
          continue
        }
        const otherHasV4 =
          other.trajectoryDigest !== undefined &&
          other.knownTools !== undefined
        if (!otherHasV4 && !other.requiresDurableProof) continue
        batchIndices.push(j)
        batchTargets.push(other.cursors)
        batchExpected.push(otherHasV4 ? other.trajectoryDigest : undefined)
      }
      const batchResults = computeSessionTrajectoryDigests(
        this.home,
        cand.acpSessionId,
        batchTargets,
        batchExpected,
      )
      for (let k = 0; k < batchIndices.length; k++) {
        trajResultsByCandIdx.set(batchIndices[k]!, batchResults[k]!)
      }
      return batchResults[0]!
    }

    let verifiedTrajectoryDigest = cand.trajectoryDigest
    let durableProofReq: DurableTurnProofRequest | undefined
    let provenKnownTools = cand.knownTools
    if (cand.cursors.lastStepIdx >= 0) {
      if (
        cand.trajectoryDigest !== undefined &&
        provenKnownTools !== undefined
      ) {
        const traj = verifyTrajectoryForCandidate(cand.trajectoryDigest)
        if (!traj.ok) {
          return {
            ok: false,
            elimination: `${cand.acpSessionId}:trajectory_${traj.reason}`,
          }
        }
      } else if (cand.requiresDurableProof) {
        const trajStruct = verifyTrajectoryForCandidate(undefined)
        if (!trajStruct.ok) {
          return {
            ok: false,
            elimination: `${cand.acpSessionId}:v1_trajectory_${trajStruct.reason}`,
          }
        }
        durableProofReq = buildDurableTurnProofRequest(
          messages.slice(0, cand.match.coveredCount),
          cand.cursors.lastStepIdx,
          cand.hasHistory,
          provider,
        )
        if (durableProofReq === undefined) {
          return {
            ok: false,
            elimination: `${cand.acpSessionId}:v1_unprovable_multi_turn`,
          }
        }
        const durable = verifyDurableTurnProof(
          this.home,
          cand.acpSessionId,
          durableProofReq,
        )
        if (!durable.ok) {
          return {
            ok: false,
            elimination: `${cand.acpSessionId}:v1_proof_${durable.reason}`,
          }
        }
        const expectedKnownTools = Object.fromEntries(
          advertisedTools.map((t) => [t.name, digest(t)]),
        )
        if (provenKnownTools !== undefined) {
          const expectedKeys = Object.keys(expectedKnownTools)
          if (
            Object.keys(provenKnownTools).length !== expectedKeys.length ||
            !expectedKeys.every(
              (k) => provenKnownTools![k] === expectedKnownTools[k],
            )
          ) {
            return {
              ok: false,
              elimination: `${cand.acpSessionId}:v1_known_tools_mismatch`,
            }
          }
        } else {
          provenKnownTools = expectedKnownTools
        }
        verifiedTrajectoryDigest = trajStruct.proof.digest
      } else {
        return {
          ok: false,
          elimination: `${cand.acpSessionId}:missing_trajectory_digest`,
        }
      }
    } else if (provenKnownTools === undefined) {
      return {
        ok: false,
        elimination: `${cand.acpSessionId}:missing_known_tools`,
      }
    }

    if (cand.kind === 'dormant_resume' || cand.kind === 'live_fast') {
      const currentCursors = readSessionCursors(this.home, cand.acpSessionId)
      if (
        currentCursors === null ||
        currentCursors.lastStepIdx !== cand.cursors.lastStepIdx ||
        currentCursors.nextMetaIdx - 1 !== cand.cursors.lastGenMetaIdx ||
        currentCursors.lastExecMetaIdx !== cand.cursors.lastExecMetaIdx
      ) {
        return {
          ok: false,
          elimination: `${cand.acpSessionId}:dormant_dirty_cursors`,
        }
      }
    }

    return {
      ok: true,
      advertisedTools,
      provenKnownTools,
      verifiedTrajectoryDigest,
      durableProofReq,
    }
  }

  private async openAndVerifyCandidate(
    conv: Conversation,
    cand: RecoveryCandidate & { readonly match: MatchedPrefixOnly },
    projectedBlocks: readonly AcpPromptBlock[],
    verified: {
      readonly advertisedTools: readonly BridgeTool[]
      readonly provenKnownTools: Readonly<Record<string, string>>
      readonly verifiedTrajectoryDigest: string | undefined
      readonly durableProofReq: DurableTurnProofRequest | undefined
    },
    ctx: {
      readonly key: string
      readonly proc: AcpProcess
      readonly split: ReturnType<typeof splitSystem>
      readonly systemHash: string
      readonly provider: string
      readonly preservedLive: ResumableSession | undefined
      readonly eliminations: string[]
      readonly assertValid: () => void
      readonly signal?: AbortSignal
    },
  ): Promise<{
    session: LiveSession
    blocks: AcpPromptBlock[]
    snapshot: PrefixSnapshot
    match: PrefixMatchResult
    usedDelta: boolean
  }> {
    const {
      key,
      proc,
      split,
      systemHash,
      provider,
      preservedLive,
      eliminations,
      assertValid,
      signal,
    } = ctx
    const {
      advertisedTools,
      provenKnownTools,
      verifiedTrajectoryDigest,
      durableProofReq,
    } = verified
    await this.ensureCapacity(key)
    try {
      assertValid()
      const activeProc = proc.alive ? proc : await this.ensureProcess()
      assertValid()
      const advertisedToolDigests = new Map(
        advertisedTools.map((t) => [t.name, digest(t)]),
      )
      const knownToolsMap = new Map(Object.entries(provenKnownTools))
      const forkState = {
        forkedSid: undefined as string | undefined,
        forkedClosed: false,
        openCompleted: false,
      }
      const isFork = cand.rank === 3
      const isInPlaceRollback = cand.rank === 2

      let installedNewSession: LiveSession | undefined
      try {
        await this.openSessionWithTenant(conv, activeProc, {
          system: split.system,
          hasHistory: cand.hasHistory,
          advertisedTools,
          advertisedToolDigests,
          knownTools: knownToolsMap,
          excludeSid: isFork ? cand.acpSessionId : undefined,
          preserveOpenedArtifacts: !isFork,
          fallbackModel: cand.model,
          fallbackEffort: cand.effort,
          metaFloorIdx: cand.cursors.lastGenMetaIdx + 1,
          assertValid,
          open: async (openCtx) => {
            if (isFork) {
              return this.forkTruncateAndResume(
                activeProc,
                cand.acpSessionId,
                cand.cursors,
                cand.trajectoryDigest,
                durableProofReq,
                openCtx,
                forkState,
                assertValid,
              )
            }
            if (isInPlaceRollback) {
              if (!this.canTruncateInPlace(conv, cand.acpSessionId)) {
                throw new SessionBlockedError(cand.acpSessionId)
              }
              assertValid()
              const { cwd, mcpServers, _meta, listener } = openCtx
              this.claimSession(activeProc, cand.acpSessionId)
              let dispatched = false
              try {
                if (
                  !truncateSessionDb(
                    this.home,
                    cand.acpSessionId,
                    cand.cursors,
                    cand.trajectoryDigest,
                  )
                ) {
                  throw new Error(
                    `Failed to truncate session DB ${cand.acpSessionId} for rollback`,
                  )
                }
                assertValid()
                dispatched = true
                return await activeProc.resumeSession(
                  {
                    sessionId: cand.acpSessionId,
                    cwd,
                    mcpServers,
                    ...(_meta !== undefined ? { _meta } : {}),
                  },
                  listener,
                  SESSION_TIMEOUT_MS,
                )
              } catch (error) {
                if (
                  !dispatched ||
                  error instanceof JsonRpcRemoteError ||
                  activeProc.hasExited
                ) {
                  this.releaseClaimedSession(activeProc, cand.acpSessionId)
                }
                throw error
              }
            }
            return this.openClaimed(
              activeProc,
              cand.acpSessionId,
              'resume',
              () =>
                activeProc.resumeSession(
                  {
                    sessionId: cand.acpSessionId,
                    cwd: openCtx.cwd,
                    mcpServers: openCtx.mcpServers,
                    ...(openCtx._meta !== undefined
                      ? { _meta: openCtx._meta }
                      : {}),
                  },
                  openCtx.listener,
                  SESSION_TIMEOUT_MS,
                ),
            )
          },
        })
        installedNewSession = conv.session
        assertValid()

        const openedSession = conv.session
        if (openedSession === undefined) {
          throw new SourceRecoveryError(
            'Opened session missing after recovery open',
            'opened_session_missing',
          )
        }
        if (
          isFork
            ? sameSessionName(openedSession.sessionId, cand.acpSessionId)
            : !sameSessionName(openedSession.sessionId, cand.acpSessionId)
        ) {
          throw new SourceRecoveryError(
            'Claimed sessionId did not match recovery target',
            'claimed_session_id_mismatch',
          )
        }
        const postOpenCursors = readSessionCursors(
          this.home,
          openedSession.sessionId,
        )
        if (
          postOpenCursors === null ||
          postOpenCursors.lastStepIdx !== cand.cursors.lastStepIdx ||
          postOpenCursors.nextMetaIdx - 1 !== cand.cursors.lastGenMetaIdx ||
          postOpenCursors.lastExecMetaIdx !== cand.cursors.lastExecMetaIdx
        ) {
          throw new SourceRecoveryError(
            'Claimed DB cursors mismatched recovery target',
            'claimed_db_cursor_mismatch',
          )
        }
        if (cand.cursors.lastStepIdx >= 0) {
          const postTraj = computeSessionTrajectoryDigestIncremental(
            this.home,
            openedSession.sessionId,
            cand.cursors,
          )
          if (
            !postTraj.ok ||
            (verifiedTrajectoryDigest !== undefined &&
              postTraj.proof.digest !== verifiedTrajectoryDigest)
          ) {
            throw new SourceRecoveryError(
              'Claimed DB trajectory digest verification failed',
              'claimed_db_digest_mismatch',
            )
          }
          if (
            durableProofReq !== undefined &&
            !verifyDurableTurnProof(
              this.home,
              openedSession.sessionId,
              durableProofReq,
            ).ok
          ) {
            throw new SourceRecoveryError(
              'Claimed DB durable v1 proof verification failed',
              'claimed_db_v1_proof_mismatch',
            )
          }
          openedSession.trajectoryState = postTraj.state
        } else {
          const emptyHasher = new TrajectoryDigestHasher()
          openedSession.trajectoryState = {
            cursors: {
              lastStepIdx: -1,
              lastGenMetaIdx: -1,
              lastExecMetaIdx: -1,
            },
            hasher: emptyHasher,
            digest: emptyHasher.snapshotDigest(),
          }
        }

        if (isFork) {
          const now = this.monotonicNow()
          if (touchSessionDb(this.home, cand.acpSessionId)) {
            this.lastTouchedDbMs.set(cand.acpSessionId, now)
          }
        }

        const supersededResumableSid =
          this.resumableSessions.get(key)?.snapshot.acpSessionId
        this.resumableSessions.delete(key)

        const fullMatch: PrefixMatchResult = {
          coveredCount: cand.match.coveredCount,
          tail: cand.match.tail,
          tailKind: cand.match.tailKind,
          blocks: [...projectedBlocks],
        }
        const installedSnapshot = buildInstalledSnapshot(
          openedSession,
          { ...cand, match: fullMatch },
          systemHash,
          verifiedTrajectoryDigest,
          split.messages,
          provider,
          cand.kind === 'verified_tool_snapshot',
        )
        conv.snapshot = installedSnapshot
        conv.liveDirty = false
        conv.needsRebuild = false
        conv.poisonedSignature = false
        for (const oldSid of new Set([
          supersededResumableSid,
          preservedLive?.snapshot.acpSessionId,
        ])) {
          if (oldSid !== undefined && oldSid !== openedSession.sessionId) {
            this.removeUncheckpointedArtifacts(oldSid)
          }
        }

        const blocks = [...projectedBlocks]
        const pathLabel =
          cand.kind === 'live_fast' ? 'live_fast_resume' : cand.kind
        const eliminatedSummary =
          eliminations.length > 0
            ? ` reasons=[${formatEliminatedSummary(eliminations)}]`
            : ''
        this.host.log.warn(
          `recovery: path=${pathLabel} covered=${cand.match.coveredCount} tail=${cand.match.tail.length} kind=${cand.match.tailKind} eliminated=${eliminations.length}${eliminatedSummary}`,
        )
        return {
          session: openedSession,
          blocks,
          snapshot: installedSnapshot,
          match: fullMatch,
          usedDelta: true,
        }
      } catch (error) {
        if (installedNewSession !== undefined) {
          await this.cleanupUninstalledSession(conv, key, installedNewSession, {
            removeUnprotectedArtifacts:
              isFork &&
              !sameSessionName(installedNewSession.sessionId, cand.acpSessionId),
          })
        }
        await this.cleanupAbandonedFork(
          conv,
          activeProc,
          cand.acpSessionId,
          forkState,
        )
        if (
          preservedLive !== undefined &&
          conv.session === undefined &&
          !this.isolatedSids.has(preservedLive.snapshot.acpSessionId) &&
          !this.poisonedSids.has(preservedLive.snapshot.acpSessionId) &&
          this.findClaimingProc(preservedLive.snapshot.acpSessionId) ===
            undefined &&
          resolveSessionDbPath(this.home, preservedLive.snapshot.acpSessionId)
            .kind === 'ok' &&
          !this.resumableSessions.has(key)
        ) {
          this.parkResumableSession(key, preservedLive)
        }
        const globalErr = this.mapGlobalRecoveryError(
          error,
          activeProc,
          signal,
        )
        if (globalErr !== undefined) {
          throw globalErr
        }
        throw error
      }
    } finally {
      this.pendingSessionSlots.delete(key)
    }
  }

  private async openFreshSession(
    conv: Conversation,
    params: {
      readonly key: string
      readonly ephemeral: boolean
      readonly proc: AcpProcess
      readonly split: ReturnType<typeof splitSystem>
      readonly systemHash: string
      readonly tools: readonly BridgeTool[]
      readonly provider: string
      readonly supportsImages: boolean
      readonly hadBlockedByImage: boolean
      readonly attemptedSendable: boolean
      readonly prePlanIsolated: boolean
      readonly rawCandidateCount: number
      readonly eliminations: readonly string[]
      readonly assertValid: () => void
    },
  ): Promise<{
    session: LiveSession
    blocks: AcpPromptBlock[]
    snapshot: PrefixSnapshot
    match: PrefixMatchResult
    usedDelta: boolean
  }> {
    const {
      key,
      ephemeral,
      proc,
      split,
      systemHash,
      tools,
      provider,
      supportsImages,
      hadBlockedByImage,
      attemptedSendable,
      prePlanIsolated,
      rawCandidateCount,
      eliminations,
      assertValid,
    } = params
    if (hadBlockedByImage && !attemptedSendable) {
      assertSendableBlocks(
        [{ type: 'image', data: '', mimeType: 'image/png' }],
        supportsImages,
      )
    }
    const fullMatch = matchPrefixAndProjectTail(
      { systemHash, messages: split.messages, provider },
      { systemHash, prefixKeys: [] },
    )!
    assertSendableBlocks(fullMatch.blocks, supportsImages)

    assertValid()
    const activeProc = proc.alive ? proc : await this.ensureProcess()
    assertValid()
    const { history } = splitTrailingInput(split.messages)
    const hasHistory =
      history.length > 0 &&
      fullMatch.blocks[0]?.type === 'text' &&
      fullMatch.blocks[0].text.startsWith('<conversation_history>')
    const prevLive = !ephemeral ? this.snapshotResumable(conv) : undefined
    const prevResumable = !ephemeral ? this.resumableSessions.get(key) : undefined
    const prevCheckpoint = conv.lastCleanCheckpoint
    const prevSnapshot = conv.snapshot
    const prevVerifiedTool = !ephemeral ? conv.verifiedToolSnapshot : undefined
    let establishedSession: LiveSession | undefined
    await this.ensureCapacity(key)
    try {
      assertValid()
      await this.establishSession(
        conv,
        tools,
        activeProc,
        split.system,
        hasHistory,
        assertValid,
      )
      establishedSession = conv.session
      assertValid()
    } catch (error) {
      await this.cleanupUninstalledSession(conv, key, establishedSession, {
        removeUnprotectedArtifacts: true,
      })
      if (
        prevLive !== undefined &&
        conv.session === undefined &&
        !this.isolatedSids.has(prevLive.snapshot.acpSessionId) &&
        !this.poisonedSids.has(prevLive.snapshot.acpSessionId) &&
        this.findClaimingProc(prevLive.snapshot.acpSessionId) === undefined &&
        resolveSessionDbPath(this.home, prevLive.snapshot.acpSessionId)
          .kind === 'ok' &&
        !this.resumableSessions.has(key)
      ) {
        this.parkResumableSession(key, prevLive)
      }
      throw error
    } finally {
      this.pendingSessionSlots.delete(key)
    }

    conv.lastCleanCheckpoint = undefined
    conv.lastCleanSnapshot = undefined
    if (!ephemeral) {
      conv.verifiedToolSnapshot = undefined
      this.recomputeCheckpointedAcpIds()
    }
    const session = conv.session!
    const emptyCursors: TruncateSessionCursors = {
      lastStepIdx: -1,
      lastGenMetaIdx: -1,
      lastExecMetaIdx: -1,
    }
    const emptyHasher = new TrajectoryDigestHasher()
    session.trajectoryState = {
      cursors: emptyCursors,
      hasher: emptyHasher,
      digest: emptyHasher.snapshotDigest(),
    }
    const emptySnapshot = buildPrefixSnapshot({
      acpSessionId: session.sessionId,
      cursors: emptyCursors,
      systemHash,
      messages: split.messages,
      coveredCount: 0,
      modes: [],
      provider,
      issuedIds: [],
      session,
    })
    conv.snapshot = emptySnapshot
    conv.liveDirty = false
    conv.needsRebuild = false
    conv.poisonedSignature = false
    if (
      prevResumable !== undefined &&
      this.resumableSessions.get(key)?.snapshot.acpSessionId ===
        prevResumable.snapshot.acpSessionId
    ) {
      this.dropResumableSession(key)
    }
    for (const oldSid of new Set([
      prevCheckpoint?.acpSessionId,
      prevSnapshot?.acpSessionId,
      prevLive?.snapshot.acpSessionId,
      prevVerifiedTool?.acpSessionId,
    ])) {
      if (oldSid !== undefined && oldSid !== session.sessionId) {
        this.removeUncheckpointedArtifacts(oldSid)
      }
    }

    const fullReplayReason = ephemeral
      ? 'ephemeral'
      : eliminations.length > 0
        ? 'recovery_failed'
        : prePlanIsolated
          ? 'explicit_isolation'
          : rawCandidateCount > 0
            ? 'projection_changed'
            : 'initial_open'
    this.host.log.warn(
      `recovery: path=fresh_new reason=${fullReplayReason} covered=0 tail=${fullMatch.tail.length} kind=${fullMatch.tailKind} eliminated=[${formatEliminatedSummary(eliminations)}]`,
    )
    return {
      session,
      blocks: [...fullMatch.blocks],
      snapshot: emptySnapshot,
      match: fullMatch,
      usedDelta: false,
    }
  }

  private async selectAndOpenCandidate(
    conv: Conversation,
    params: {
      readonly key: string
      readonly ephemeral: boolean
      readonly proc: AcpProcess
      readonly split: ReturnType<typeof splitSystem>
      readonly systemHash: string
      readonly tools: readonly BridgeTool[]
      readonly provider: string
      readonly branchState: CommittedBranchState | undefined
      readonly excludedSids: ReadonlySet<string>
      readonly startEpoch: number
      readonly entryResetSeq: number
      readonly entryGlobalResetSeq: number
      readonly signal?: AbortSignal
    },
  ): Promise<{
    session: LiveSession
    blocks: AcpPromptBlock[]
    snapshot: PrefixSnapshot
    match: PrefixMatchResult
    usedDelta: boolean
  }> {
    const {
      key,
      ephemeral,
      proc,
      split,
      systemHash,
      tools,
      provider,
      branchState,
      excludedSids,
      startEpoch,
      entryResetSeq,
      entryGlobalResetSeq,
      signal,
    } = params
    const assertValid = () =>
      this.assertPlanValid(
        conv,
        startEpoch,
        signal,
        entryResetSeq,
        entryGlobalResetSeq,
      )

    const prePlanIsolated =
      !ephemeral &&
      (conv.needsRebuild ||
        conv.poisonedSignature ||
        [
          conv.session?.sessionId,
          conv.snapshot?.acpSessionId,
          this.resumableSessions.get(key)?.snapshot.acpSessionId,
          conv.verifiedToolSnapshot?.acpSessionId,
        ].some(
          (sid) =>
            sid !== undefined &&
            (this.isolatedSids.has(sid) ||
              this.poisonedSids.has(sid) ||
              excludedSids.has(sid)),
        ) ||
        [
          conv.lastCleanCheckpoint?.acpSessionId,
          ...(branchState?.candidates.map((c) => c.acpSessionId) ?? []),
          ...(branchState?.recoveryRefs?.map((r) => r.acpSessionId) ?? []),
        ].some((sid) => sid !== undefined && this.poisonedSids.has(sid)))

    const supportsImages = this.catalog.inputModalities().includes('image')
    const fastDelta = this.tryFastLiveDelta(conv, {
      key,
      ephemeral,
      proc,
      split,
      systemHash,
      provider,
      branchState,
      excludedSids,
      supportsImages,
    })
    if (fastDelta.hit !== undefined) {
      return fastDelta.hit
    }

    const liveEligible =
      !ephemeral &&
      conv.session !== undefined &&
      conv.session.process === proc &&
      conv.session.process.alive &&
      !conv.needsRebuild &&
      conv.snapshot !== undefined &&
      !excludedSids.has(conv.session.sessionId) &&
      !this.isolatedSids.has(conv.session.sessionId)

    const resumable = !ephemeral ? this.resumableSessions.get(key) : undefined
    const resumableEligible =
      resumable !== undefined &&
      !conv.needsRebuild &&
      !excludedSids.has(resumable.snapshot.acpSessionId) &&
      !this.isolatedSids.has(resumable.snapshot.acpSessionId)

    const rawCandidates = ephemeral
      ? []
      : collectAndSortRecoveryCandidates({
          messages: split.messages,
          provider,
          branchState,
          ...(liveEligible
            ? {
                liveCandidate: {
                  acpSessionId: conv.session!.sessionId,
                  snapshot: conv.snapshot!,
                  dirty: conv.liveDirty,
                  metaFloorIdx: conv.session!.metaFloorIdx,
                  precomputedMatch: fastDelta.cachedLiveFastMatch,
                },
              }
            : {}),
          ...(resumableEligible
            ? {
                resumableCandidate: {
                  snapshot: resumable.snapshot,
                  dirty: resumable.dirty,
                  metaFloorIdx: resumable.metaFloorIdx,
                },
              }
            : {}),
          lastCleanCheckpoint: conv.lastCleanCheckpoint,
          lastCleanSnapshot: conv.lastCleanSnapshot,
          verifiedToolSnapshot: conv.verifiedToolSnapshot,
          poisonedSignature: conv.poisonedSignature,
          poisonedSids: this.poisonedSids,
          excludedSids,
          canTruncateInPlace: (sid) => this.canTruncateInPlace(conv, sid),
        })

    let hadBlockedByImage = false
    let attemptedSendable = false
    const eliminations: string[] = []
    const failedSourceSids = new Set<string>()
    const seenDbCheckSids = new Set<string>()
    const batchedTrajSids = new Set<string>()
    const trajResultsByCandIdx = new Map<number, TrajectoryVerifyResult>()
    const preservedLive = !ephemeral ? this.snapshotResumable(conv) : undefined

    for (let candIdx = 0; candIdx < rawCandidates.length; candIdx++) {
      const rawCand = rawCandidates[candIdx]!
      assertValid()
      if (
        rawCand.systemHash !== systemHash ||
        rawCand.expectedCoveredCount > split.messages.length
      ) {
        continue
      }
      if (failedSourceSids.has(rawCand.acpSessionId)) {
        eliminations.push(`${rawCand.acpSessionId}:prior_source_failure`)
        continue
      }
      let match = rawCand.precomputedMatch
      if (match === undefined) {
        const matchCand = rawCand.getMatchCandidate()
        if (matchCand === undefined) continue
        match = matchPrefixOnly(
          { systemHash, messages: split.messages, provider },
          matchCand,
        )
        if (match === undefined) continue
      }
      const cand = { ...rawCand, match }

      if (cand.kind === 'live_fast') {
        const liveSessionMatches =
          conv.session !== undefined &&
          conv.session.sessionId === cand.acpSessionId &&
          conv.session.process === proc &&
          conv.session.process.alive &&
          !conv.liveDirty &&
          !this.isolatedSids.has(cand.acpSessionId) &&
          !excludedSids.has(cand.acpSessionId) &&
          this.claimedByProc.get(proc)?.has(cand.acpSessionId) === true
        if (liveSessionMatches) {
          const blocks = projectMatchedTail(cand.match)
          if (!hasSendablePromptContent(blocks)) {
            assertSendableBlocks([], supportsImages)
          }
          if (!supportsImages && hasImageBlock(blocks)) {
            hadBlockedByImage = true
            continue
          }
          attemptedSendable = true
          const session = conv.session!
          const snap = cand.snapshotSource as PrefixSnapshot
          this.host.log.warn(
            `recovery: path=live_delta covered=${cand.match.coveredCount} tail=${cand.match.tail.length} kind=${cand.match.tailKind}`,
          )
          return {
            session,
            blocks,
            snapshot: snap,
            match: {
              coveredCount: cand.match.coveredCount,
              tail: cand.match.tail,
              tailKind: cand.match.tailKind,
              blocks,
            },
            usedDelta: true,
          }
        }
        const canResumePreservedLive =
          preservedLive !== undefined &&
          !preservedLive.dirty &&
          preservedLive.snapshot.acpSessionId === cand.acpSessionId &&
          !this.isolatedSids.has(cand.acpSessionId) &&
          !excludedSids.has(cand.acpSessionId) &&
          !this.poisonedSids.has(cand.acpSessionId) &&
          !this.isSessionBlockedForReuse(conv, cand.acpSessionId)
        if (!canResumePreservedLive) {
          eliminations.push(`${cand.acpSessionId}:live_session_unavailable`)
          continue
        }
      }

      const verified = this.verifyRecoveryCandidate(
        conv,
        candIdx,
        cand,
        rawCandidates,
        {
          messages: split.messages,
          systemHash,
          provider,
          seenDbCheckSids,
          batchedTrajSids,
          trajResultsByCandIdx,
        },
      )
      if (!verified.ok) {
        eliminations.push(verified.elimination)
        if (verified.markSourceFailed) failedSourceSids.add(cand.acpSessionId)
        continue
      }

      const projectedBlocks = projectMatchedTail(cand.match)
      if (!hasSendablePromptContent(projectedBlocks)) {
        assertSendableBlocks([], supportsImages)
      }
      if (!supportsImages && hasImageBlock(projectedBlocks)) {
        hadBlockedByImage = true
        continue
      }
      attemptedSendable = true

      try {
        return await this.openAndVerifyCandidate(
          conv,
          cand,
          projectedBlocks,
          verified,
          {
            key,
            proc,
            split,
            systemHash,
            provider,
            preservedLive,
            eliminations,
            assertValid,
            signal,
          },
        )
      } catch (error) {
        const activeProc = proc.alive ? proc : (this.process ?? proc)
        const globalErr = this.mapGlobalRecoveryError(
          error,
          activeProc,
          signal,
        )
        if (globalErr !== undefined) {
          throw globalErr
        }
        eliminations.push(`${cand.acpSessionId}:${safeRecoveryReason(error)}`)
        failedSourceSids.add(cand.acpSessionId)
        if (
          cand.kind === 'dormant_resume' ||
          cand.kind === 'dormant_rollback' ||
          (cand.kind === 'live_fast' &&
            this.resumableSessions.get(key)?.snapshot.acpSessionId ===
              cand.acpSessionId)
        ) {
          this.resumableSessions.delete(key)
        }
      }
    }

    return this.openFreshSession(conv, {
      key,
      ephemeral,
      proc,
      split,
      systemHash,
      tools,
      provider,
      supportsImages,
      hadBlockedByImage,
      attemptedSendable,
      prePlanIsolated,
      rawCandidateCount: rawCandidates.length,
      eliminations,
      assertValid,
    })
  }
  private mapGlobalRecoveryError(
    error: unknown,
    proc: AcpProcess,
    signal?: AbortSignal,
  ): LlmError | undefined {
    if (this.lifecycle !== 'active') {
      return new LlmError(
        'Antigravity ACP runtime is disposed.',
        'PROVIDER_ERROR',
        { kind: 'disposed', disposition: 'permanent' },
      )
    }
    if (signal?.aborted) {
      return new LlmError('Request aborted', 'ABORTED', {
        kind: 'aborted',
        disposition: 'aborted',
      })
    }
    if (
      error instanceof SessionBlockedError ||
      error instanceof SourceRecoveryError
    ) {
      return undefined
    }
    const mapped = mapError(error, {
      runtimeDisposing: this.lifecycle !== 'active',
    })
    if (proc.hasExited || !proc.alive) {
      if (
        mapped.code === 'ABORTED' ||
        mapped.code === 'AUTH' ||
        mapped.code === 'PERMISSION_DENIED' ||
        mapped.code === 'QUOTA' ||
        mapped.code === 'RATE_LIMIT' ||
        mapped.code === 'TIMEOUT' ||
        mapped.code === 'SERVER' ||
        mapped.code === 'TRANSPORT' ||
        mapped.kind === 'disposed' ||
        mapped.kind === 'config_error'
      ) {
        return mapped
      }
      return new LlmError(
        'Antigravity network error: ACP worker exited during recovery.',
        'TRANSPORT',
        { kind: 'network_error', disposition: 'transient' },
      )
    }
    if (
      error instanceof JsonRpcRemoteError &&
      error.rpc.code === -32002
    ) {
      return undefined
    }
    if (
      mapped.code === 'ABORTED' ||
      mapped.code === 'AUTH' ||
      mapped.code === 'PERMISSION_DENIED' ||
      mapped.code === 'QUOTA' ||
      mapped.code === 'RATE_LIMIT' ||
      mapped.code === 'TIMEOUT' ||
      mapped.code === 'SERVER' ||
      mapped.code === 'INVALID_REQUEST' ||
      mapped.code === 'CONTEXT_WINDOW_EXCEEDED' ||
      mapped.code === 'UNKNOWN_MODEL' ||
      mapped.code === 'TRANSPORT' ||
      mapped.kind === 'disposed' ||
      mapped.kind === 'config_error'
    ) {
      return mapped
    }
    return undefined
  }

  private canTruncateInPlace(conv: Conversation, targetSid: string): boolean {
    if (this.isSessionBlockedForReuse(conv, targetSid)) return false
    if (
      hasSessionName(this.isolatedSids, targetSid) ||
      hasSessionName(this.poisonedSids, targetSid) ||
      hasSessionName(this.checkpointedAcpIds, targetSid) ||
      hasSessionName(this.publishedCheckpointAcpIds, targetSid)
    ) {
      return false
    }
    for (const other of this.conversations.values()) {
      if (other === conv) continue
      if (
        (other.session !== undefined &&
          sameSessionName(other.session.sessionId, targetSid)) ||
        (other.lastCleanCheckpoint !== undefined &&
          sameSessionName(
            other.lastCleanCheckpoint.acpSessionId,
            targetSid,
          )) ||
        (other.snapshot !== undefined &&
          sameSessionName(other.snapshot.acpSessionId, targetSid)) ||
        (other.verifiedToolSnapshot !== undefined &&
          sameSessionName(
            other.verifiedToolSnapshot.acpSessionId,
            targetSid,
          )) ||
        (other.parkedHandoff !== undefined &&
          sameSessionName(other.parkedHandoff.sessionId, targetSid))
      ) {
        return false
      }
    }
    for (const [resKey, res] of this.resumableSessions.entries()) {
      if (
        resKey !== conv.key &&
        sameSessionName(res.snapshot.acpSessionId, targetSid)
      ) {
        return false
      }
    }
    for (const state of this.branchStates.values()) {
      for (const staged of state.candidates) {
        if (sameSessionName(staged.acpSessionId, targetSid)) return false
      }
      for (const ref of state.recoveryRefs ?? []) {
        if (sameSessionName(ref.acpSessionId, targetSid)) return false
      }
    }
    return true
  }

  private async forkTruncateAndResume(
    proc: AcpProcess,
    sourceSid: string,
    cursors: TruncateSessionCursors,
    expectedTrajectoryDigest: string | undefined,
    durableProofReq: DurableTurnProofRequest | undefined,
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
      resetPendingConfig?: () => void
    },
    forkState: {
      forkedSid: string | undefined
      forkedClosed: boolean
      openCompleted: boolean
    },
    assertValid?: () => void,
  ): Promise<AcpSessionResult> {
    const { cwd, mcpServers, _meta, listener, resetPendingConfig } = ctx
    assertValid?.()
    const forked = await this.openClaimed(proc, sourceSid, 'fork', () =>
      proc.forkSession(
        { sessionId: sourceSid, cwd, mcpServers, ...(_meta ? { _meta } : {}) },
        listener,
        SESSION_TIMEOUT_MS,
      ),
    )
    await this.claimCreatedSession(proc, forked.sessionId, false)
    forkState.forkedSid = forked.sessionId
    forkState.forkedClosed = false
    assertValid?.()
    const forkedCursors = readSessionCursors(this.home, forked.sessionId)
    if (
      forkedCursors === null ||
      forkedCursors.lastStepIdx < cursors.lastStepIdx ||
      forkedCursors.nextMetaIdx - 1 < cursors.lastGenMetaIdx ||
      forkedCursors.lastExecMetaIdx < cursors.lastExecMetaIdx
    ) {
      throw new Error('Forked session DB is missing or incomplete')
    }
    const needsTruncate =
      forkedCursors.lastStepIdx > cursors.lastStepIdx ||
      forkedCursors.nextMetaIdx - 1 > cursors.lastGenMetaIdx ||
      forkedCursors.lastExecMetaIdx > cursors.lastExecMetaIdx
    if (!needsTruncate) {
      if (cursors.lastStepIdx >= 0) {
        const traj = computeSessionTrajectoryDigests(
          this.home,
          forked.sessionId,
          [cursors],
          expectedTrajectoryDigest !== undefined
            ? [expectedTrajectoryDigest]
            : undefined,
        )[0]!
        if (!traj.ok) {
          throw new Error(`Forked session DB failed verification: ${traj.reason}`)
        }
        if (durableProofReq !== undefined) {
          const durable = verifyDurableTurnProof(
            this.home,
            forked.sessionId,
            durableProofReq,
          )
          if (!durable.ok) {
            throw new Error(`Forked session DB failed v1 proof: ${durable.reason}`)
          }
        }
      }
      forkState.openCompleted = true
      return forked
    }
    proc.detachListener(forked.sessionId)
    resetPendingConfig?.()
    const closed = await proc.closeSession(forked.sessionId)
    if (!closed) {
      throw new Error('Failed to close forked session before truncation')
    }
    forkState.forkedClosed = true
    assertValid?.()
    if (
      !truncateSessionDb(
        this.home,
        forked.sessionId,
        cursors,
        expectedTrajectoryDigest,
      )
    ) {
      throw new Error(
        `Failed to truncate forked session DB ${forked.sessionId}`,
      )
    }
    if (durableProofReq !== undefined) {
      const durable = verifyDurableTurnProof(
        this.home,
        forked.sessionId,
        durableProofReq,
      )
      if (!durable.ok) {
        throw new Error(`Forked session DB failed v1 proof: ${durable.reason}`)
      }
    }
    assertValid?.()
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
    ).catch((error: unknown) => {
      // A remote rejection leaves the fork closed; a timeout is ambiguous.
      if (error instanceof JsonRpcRemoteError) forkState.forkedClosed = true
      throw error
    })
    forkState.openCompleted = true
    return resumed
  }

  private async cleanupUninstalledSession(
    conv: Conversation,
    slotKey: string,
    session: LiveSession | undefined,
    options: { readonly removeUnprotectedArtifacts: boolean },
  ): Promise<void> {
    if (session === undefined) return
    const sid = session.sessionId
    const proc = session.process
    proc.detachListener(sid)
    if (conv.session === session) {
      this.clearSession(conv)
    }
    this.closingSessionSlots.set(slotKey, sid)
    let closed = false
    try {
      closed = proc.hasExited
        ? true
        : await proc.closeSession(sid).catch(() => false)
    } finally {
      this.closingSessionSlots.delete(slotKey)
    }
    if (closed || proc.hasExited) {
      this.releaseClaimedSession(proc, sid)
      if (options.removeUnprotectedArtifacts && !this.isAcpIdProtected(sid)) {
        removeSessionArtifacts(this.home, sid)
      }
      return
    }
    this.isolatedSids.add(sid)
    if (options.removeUnprotectedArtifacts && !this.isAcpIdProtected(sid)) {
      this.deferSessionCleanup(proc, sid)
    }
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
    proc.detachListener(forkedSid)
    if (proc.hasExited) {
      this.releaseClaimedSession(proc, forkedSid)
      if (!this.isAcpIdProtected(forkedSid)) {
        removeSessionArtifacts(this.home, forkedSid)
      }
    } else if (!this.deferredCleanupByProc.get(proc)?.has(forkedSid)) {
      let closed = forkedClosed
      if (!closed) {
        this.closingSessionSlots.set(conv.key, forkedSid)
        try {
          closed = await proc.closeSession(forkedSid).catch(() => false)
        } finally {
          this.closingSessionSlots.delete(conv.key)
        }
      }
      if (closed || proc.hasExited) {
        this.releaseClaimedSession(proc, forkedSid)
        if (!this.isAcpIdProtected(forkedSid)) {
          removeSessionArtifacts(this.home, forkedSid)
        }
      } else {
        this.isolatedSids.add(forkedSid)
        this.deferSessionCleanup(proc, forkedSid)
      }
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
      preserveOpenedArtifacts?: boolean
      fallbackModel?: string
      fallbackEffort?: Effort
      metaFloorIdx: number | null
      assertValid?: () => void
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
        resetPendingConfig: () => void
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
    const addedSlot = !this.pendingSessionSlots.has(conv.key)
    if (addedSlot) this.pendingSessionSlots.add(conv.key)
    try {
      const oldSid = conv.session?.sessionId
      const oldProc = conv.session?.process
      this.clearSession(conv)
      if (oldSid !== undefined) {
        this.closingSessionSlots.set(conv.key, oldSid)
        let closed: boolean
        try {
          closed =
            oldProc === undefined || oldProc.hasExited
              ? true
              : await oldProc.closeSession(oldSid).catch(() => false)
        } finally {
          this.closingSessionSlots.delete(conv.key)
        }
        if (closed || oldProc === undefined || oldProc.hasExited) {
          this.releaseClaimedSession(oldProc, oldSid)
          if (oldSid !== options.excludeSid) {
            this.removeUncheckpointedArtifacts(oldSid)
          }
        } else {
          this.isolatedSids.add(oldSid)
          if (oldSid === options.excludeSid) {
            throw new Error(
              `Failed to close live session ${oldSid} before checkpoint fork`,
            )
          }
          this.deferSessionCleanup(oldProc, oldSid)
          if (
            this.countOccupiedLiveSlots(conv.key) >=
            this.host.config.maxLiveSessions
          ) {
            throw new LlmError(
              `Maximum concurrent ACP sessions (${this.host.config.maxLiveSessions}) reached.`,
              'RATE_LIMIT',
            )
          }
        }
      }

      options.assertValid?.()

      const exposeMcp = !(conv.ephemeral && options.advertisedTools.length === 0)
      if (exposeMcp) {
        if (this.lifecycle !== 'active') {
          throw new LlmError(
            'Antigravity ACP runtime is disposed.',
            'PROVIDER_ERROR',
          )
        }
        await this.bridge.start()
        options.assertValid?.()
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
            headers: [
              { name: 'Authorization', value: `Bearer ${tenantSecret}` },
            ],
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
      let pendingConfigOptions: AcpConfigOption[] | undefined
      let openingClosed = false
      const listener: AcpSessionListener = {
        onUpdate: (update: AcpSessionUpdate) => {
          if (this.lifecycle !== 'active') return
          const session = conv.session
          if (!session || session.tenantKey !== tenantKey) {
            if (
              !openingClosed &&
              session === undefined &&
              update.sessionUpdate === 'config_option_update' &&
              Array.isArray(update.configOptions)
            ) {
              pendingConfigOptions = update.configOptions
            }
            return
          }
          if (
            update.sessionUpdate === 'config_option_update' &&
            Array.isArray(update.configOptions)
          ) {
            try {
              this.applySessionConfigOptions(
                session,
                update.configOptions,
                'update',
              )
            } catch {
              this.host.log.warn('runtime: config_option_update observer failed')
            }
            conv.turn?.onUpdate(update)
            return
          }
          if (conv.turn === undefined || !conv.turn.isActive) {
            if (!conv.ephemeral) {
              conv.needsRebuild = true
              void this.isolateSession(conv, session.process, session.sessionId)
            }
            return
          }
          recordReportedToolCall(session, update)
          conv.turn.onUpdate(update)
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
        options.assertValid?.()
        active = await options.open({
          cwd,
          mcpServers,
          _meta,
          listener,
          resetPendingConfig: () => {
            pendingConfigOptions = undefined
          },
        })
      } catch (error) {
        openingClosed = true
        pendingConfigOptions = undefined
        if (exposeMcp) {
          this.tenants.delete(tenantKey)
          this.bridge.forgetTenant(tenantKey)
        }
        throw error
      }

      let planValid = false
      let planError: unknown
      try {
        options.assertValid?.()
        if (this.lifecycle === 'active' && !proc.hasExited && proc.alive) {
          if (
            this.catalog.observe(
              pendingConfigOptions ?? active.configOptions,
              active.models?.availableModels,
              active._meta?.antigravity?.tier,
            )
          ) {
            this.notifyModelsChanged()
          }
          options.assertValid?.()
        }
        planValid = true
      } catch (error) {
        planError = error
      }

      if (
        !planValid ||
        this.lifecycle !== 'active' ||
        proc.hasExited ||
        !proc.alive
      ) {
        openingClosed = true
        pendingConfigOptions = undefined
        if (exposeMcp) {
          this.tenants.delete(tenantKey)
          this.bridge.forgetTenant(tenantKey)
        }
        proc.detachListener(active.sessionId)
        this.closingSessionSlots.set(conv.key, active.sessionId)
        let closed = false
        try {
          closed = proc.hasExited
            ? true
            : await proc.closeSession(active.sessionId).catch(() => false)
        } finally {
          this.closingSessionSlots.delete(conv.key)
        }
        const canDelete =
          options.preserveOpenedArtifacts !== true &&
          active.sessionId !== options.excludeSid &&
          !this.isAcpIdProtected(active.sessionId) &&
          (conv.ephemeral ||
            this.lifecycle === 'active' ||
            !this.preserveOnDispose)
        if (closed || proc.hasExited) {
          this.releaseClaimedSession(proc, active.sessionId)
          if (canDelete) {
            if (conv.ephemeral)
              removeSessionArtifacts(this.home, active.sessionId)
            else this.removeUncheckpointedArtifacts(active.sessionId)
          }
        } else {
          this.isolatedSids.add(active.sessionId)
          if (canDelete) {
            this.deferSessionCleanup(proc, active.sessionId)
          }
        }
        if (!planValid) {
          throw planError
        }
        if (this.lifecycle !== 'active') {
          throw new LlmError(
            'Antigravity ACP runtime is disposed.',
            'PROVIDER_ERROR',
            {
              kind: 'disposed',
              disposition: 'permanent',
            },
          )
        }
        throw new LlmError(
          'Antigravity network error: ACP worker exited while opening session.',
          'TRANSPORT',
          { disposition: 'transient' },
        )
      }

      const openedSession: LiveSession = {
        sessionId: active.sessionId,
        process: proc,
        tenantKey,
        configOptions: [],
        advertisedTools: options.advertisedTools,
        advertisedToolDigests: options.advertisedToolDigests,
        knownTools: options.knownTools,
        reportedToolCalls: new Map(),
        model: undefined,
        effort: undefined,
        metaFloorIdx: options.metaFloorIdx,
        hasHistory: options.hasHistory,
        toolsSidecarWritten: false,
      }
      this.applySessionConfigOptions(
        openedSession,
        active.configOptions ?? [],
        'open',
        {
          model: options.fallbackModel,
          effort: options.fallbackEffort,
        },
      )
      if (pendingConfigOptions !== undefined) {
        try {
          this.applySessionConfigOptions(
            openedSession,
            pendingConfigOptions,
            'update',
          )
        } catch {
          this.host.log.warn('runtime: config_option_update observer failed')
        }
      }
      conv.session = openedSession
    } finally {
      if (addedSlot) this.pendingSessionSlots.delete(conv.key)
    }
  }

  private async establishSession(
    conv: Conversation,
    tools: readonly BridgeTool[],
    proc: AcpProcess,
    system?: string,
    hasHistory = false,
    assertValid?: () => void,
  ): Promise<void> {
    const advertisedTools = tools
    const advertisedToolDigests = new Map(tools.map((t) => [t.name, digest(t)]))
    const knownTools = new Map(advertisedToolDigests)
    await this.openSessionWithTenant(conv, proc, {
      system,
      hasHistory,
      advertisedTools,
      advertisedToolDigests,
      knownTools,
      metaFloorIdx: 0,
      assertValid,
      open: async ({ cwd, mcpServers, _meta, listener }) => {
        const params = {
          cwd,
          mcpServers,
          ...(_meta !== undefined ? { _meta } : {}),
        }
        const created = await proc.newSession(
          params,
          listener,
          SESSION_TIMEOUT_MS,
        )
        await this.claimCreatedSession(proc, created.sessionId, conv.ephemeral)
        return created
      },
    })
    this.resetConversationTracking(conv)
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
    return [
      ...tenant.advertisedTools.filter((t) => t.name !== CALL_TOOL_NAME),
      CALL_TOOL,
    ]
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
    let wireName: string | undefined
    let wireArguments: Record<string, unknown> | undefined
    if (name === CALL_TOOL_NAME) {
      wireName = name
      wireArguments = request.arguments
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
    if (
      name.length === 0 ||
      name === CALL_TOOL_NAME ||
      !conv.toolNames.has(name)
    ) {
      return toolError(`The harness has no tool named ${name}.`)
    }
    return turn.invokeTool(name, args, request.signal, wireName, wireArguments)
  }

  private async runPreflight(): Promise<PreflightResult> {
    this.shutdown.signal.throwIfAborted()
    if (this.preflight !== undefined && this.preflightFingerprint === undefined) {
      return this.preflight
    }
    const binary = resolveAgyBinary(this.host.config.command)
    const fp = binaryFingerprint(binary)
    this.catalog.syncBinaryFingerprint(fp)
    if (this.preflight !== undefined && this.preflightFingerprint === fp) {
      return this.preflight
    }
    if (this.preflightPromise !== undefined) return this.preflightPromise
    const work = (async (): Promise<PreflightResult> => {
      if (this.host.config.requireDoorstop) {
        assertDoorstopAligned(binary)
      }
      const version = await readVersion(binary, this.host.runCommand)
      this.shutdown.signal.throwIfAborted()
      assertSupportedAgyVersion(version, binary)
      const workspace = prepareHome(
        this.home,
        undefined,
        undefined,
        (msg) => this.host.log.warn(msg),
        {
          ownerId: this.instanceId,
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
      if (this.lifecycle !== 'active') {
        unregisterHomePid(this.home, this.instanceId)
        this.shutdown.signal.throwIfAborted()
      }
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
    this.shutdown.signal.throwIfAborted()
    if (this.process?.alive) return this.process
    if (this.starting !== undefined) return this.starting
    this.state = 'starting'
    this.lastError = undefined
    const work = (async () => {
      const pre = await this.runPreflight()
      this.shutdown.signal.throwIfAborted()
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
              if (!conv.ephemeral) {
                void turn.promptSettled.promise.finally(() => {
                  if (conv.session?.process !== proc) return
                  this.clearSession(conv)
                  this.deferSessionCleanup(proc, sid)
                  conv.needsRebuild = true
                })
              }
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
            if (conv.parkedHandoff !== undefined && conv.parkedHandoff.sessionId === sid) {
              conv.parkedHandoff.delayedFailure ??= mapped
              conv.parkedHandoff.turn.fail(mapped)
              this.isolatedSids.add(sid)
              this.clearSession(conv)
              this.deferSessionCleanup(proc, sid)
              continue
            }
            if (conv.ephemeral) continue
            const resumable = !hadActiveTurn
              ? this.snapshotResumable(conv)
              : undefined
            this.clearSession(conv)
            if (resumable === undefined) {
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
            }
          }
        }
      })
      try {
        const init = await proc.start(STARTUP_TIMEOUT_MS)
        this.shutdown.signal.throwIfAborted()
        if (init?.agentInfo?.version) {
          assertSupportedAgyVersion(init.agentInfo.version, pre.binary)
        }
        if (
          this.catalog.observeImageSupport(
            init?.agentCapabilities?.promptCapabilities?.image,
          )
        ) {
          this.notifyModelsChanged()
        }
        this.shutdown.signal.throwIfAborted()
      } catch (err) {
        proc.stop()
        throw err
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

  private countOccupiedLiveSlots(incomingKey: string): number {
    const incomingConv = this.conversations.get(incomingKey)
    const incomingCurrentSid =
      incomingConv !== undefined && !this.closingSessionSlots.has(incomingKey)
        ? incomingConv.session?.sessionId
        : undefined
    const occupiedSids = new Set<string>()
    const occupiedKeys = new Set<string>()
    for (const [proc, claimed] of this.claimedByProc.entries()) {
      if (proc.hasExited) continue
      for (const sid of claimed) {
        if (sid !== incomingCurrentSid) {
          occupiedSids.add(sid)
        }
      }
    }
    for (const c of this.conversations.values()) {
      if (
        c.key !== incomingKey &&
        c.session !== undefined &&
        !occupiedSids.has(c.session.sessionId)
      ) {
        occupiedKeys.add(c.key)
      }
    }
    for (const k of this.pendingSessionSlots) {
      if (k === incomingKey) continue
      const c = this.conversations.get(k)
      if (c?.session === undefined || !occupiedSids.has(c.session.sessionId)) {
        occupiedKeys.add(k)
      }
    }
    for (const [k, sid] of this.closingSessionSlots.entries()) {
      if (k === incomingKey) continue
      if (sid !== undefined && occupiedSids.has(sid)) continue
      const c = this.conversations.get(k)
      if (c?.session === undefined || !occupiedSids.has(c.session.sessionId)) {
        occupiedKeys.add(k)
      }
    }
    return occupiedSids.size + occupiedKeys.size
  }

  private async ensureCapacity(incomingKey: string): Promise<void> {
    const release = await this.capacityMutex.acquire('capacity', this.shutdown.signal)
    try {
      this.shutdown.signal.throwIfAborted()
      if (
        this.countOccupiedLiveSlots(incomingKey) <
        this.host.config.maxLiveSessions
      ) {
        this.pendingSessionSlots.add(incomingKey)
        return
      }
      const live = [...this.conversations.values()].filter(
        (c) => c.key !== incomingKey && c.session !== undefined,
      )
      const idle = live
        .filter(
          (c) =>
            !c.inUse &&
            (!c.turn || !c.turn.isActive) &&
            c.parkedHandoff === undefined &&
            !this.closingSessionSlots.has(c.key),
        )
        .sort((a, b) => a.lastUsedMs - b.lastUsedMs)
      for (const victim of idle) {
        const victimRelease = this.mutex.tryAcquire(victim.key)
        if (!victimRelease) continue
        try {
          if (
            victim.inUse ||
            victim.turn?.isActive ||
            victim.parkedHandoff !== undefined ||
            victim.session === undefined
          ) {
            continue
          }
          const closed = await this.parkOrCloseIdleSession(victim)
          this.shutdown.signal.throwIfAborted()
          if (!closed) continue
          if (
            this.countOccupiedLiveSlots(incomingKey) <
            this.host.config.maxLiveSessions
          ) {
            this.pendingSessionSlots.add(incomingKey)
            return
          }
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
    if (this.lifecycle !== 'active') return
    const now = this.monotonicNow()
    const dt = Math.min(120_000, Math.max(0, now - this.lastSweepAtMs))
    this.lastSweepAtMs = now
    const ttl = this.host.config.idleSessionTtlMs
    for (const conv of [...this.conversations.values()]) {
      if (this.lifecycle !== 'active') return
      if (conv.inUse || conv.turn?.isActive || conv.parkedHandoff !== undefined) {
        conv.idleMs = 0
        continue
      }
      conv.idleMs += dt
      if (conv.idleMs < ttl) continue
      const release = await this.mutex.acquire(conv.key)
      try {
        if (
          this.lifecycle !== 'active' ||
          conv.inUse ||
          conv.turn?.isActive ||
          conv.parkedHandoff !== undefined ||
          conv.idleMs < ttl
        ) {
          continue
        }
        await this.parkOrCloseIdleSession(conv)
      } finally {
        release()
      }
    }
    if (this.lifecycle !== 'active') return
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


  private async claimCreatedSession(
    proc: AcpProcess,
    sessionId: string,
    ephemeral: boolean,
  ): Promise<void> {
    try {
      if (proc.hasExited) this.shutdown.signal.throwIfAborted()
      this.claimSession(proc, sessionId)
    } catch (error) {
      // A pending resume or fork source has a claim but no listener yet.
      const claimed = this.claimedByProc.get(proc)
      const ambiguous = claimed && [...claimed].some((id) => sameSessionName(id, sessionId))
      if (!ambiguous) proc.detachListener(sessionId)
      if (!proc.hasExited && (ambiguous || !(await proc.closeSession(sessionId)))) proc.stop()
      // A creation reply can arrive after the shutdown budget, before a claim ever existed.
      if (
        this.shutdown.signal.aborted &&
        (ephemeral || !this.preserveOnDispose) &&
        !ambiguous &&
        !(error instanceof SessionBlockedError)
      ) {
        this.deferSessionCleanup(proc, sessionId)
      }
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
          throw new SourceRecoveryError(
            'session/fork returned invalid or unchanged sessionId',
          )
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
    // During shutdown, a late creation reply still needs a claim for cleanup.
    if (this.lifecycle === 'disposed') {
      throw new LlmError('Runtime disposed.', 'PROVIDER_ERROR', {
        kind: 'disposed', disposition: 'permanent',
      })
    }
    if (proc.hasExited) throw new Error('ACP process exited while opening session')
    for (const [p, existing] of this.claimedByProc.entries()) {
      if (p !== proc && p.hasExited && existing.has(sessionId)) {
        this.releaseClaimedSession(p, sessionId)
      }
    }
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
      for (const [proc, claimed] of this.claimedByProc.entries()) {
        if (!proc.hasExited && claimed.has(targetSid)) return true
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
    if (this.isAcpIdProtected(sessionId)) return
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
      conv.snapshot === undefined ||
      this.isolatedSids.has(session.sessionId) ||
      this.poisonedSids.has(session.sessionId)
    ) {
      return undefined
    }
    return {
      snapshot: {
        ...conv.snapshot,
        cursors: { ...conv.snapshot.cursors },
        prefixKeys: [...conv.snapshot.prefixKeys],
        prefixModes: [...conv.snapshot.prefixModes],
        knownIds: [...conv.snapshot.knownIds],
        issuedIds: [...(conv.snapshot.issuedIds ?? [])],
      },
      dirty: conv.liveDirty,
      metaFloorIdx: session.metaFloorIdx,
    }
  }

  private async parkOrCloseIdleSession(conv: Conversation): Promise<boolean> {
    this.parkingCount++
    const session = conv.session
    const sid = session?.sessionId
    this.closingSessionSlots.set(conv.key, sid)
    try {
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
        if (!closed && proc !== undefined && !proc.hasExited) {
          this.isolatedSids.add(sid)
          this.deferSessionCleanup(proc, sid)
        } else {
          this.removeUncheckpointedArtifacts(sid)
        }
      }
      return closed || proc === undefined || proc.hasExited
    } finally {
      this.closingSessionSlots.delete(conv.key)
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

  private cleanupResumableSid(sid: string, force: boolean): void {
    if (force) {
      const claimingProc = this.findClaimingProc(sid)
      if (claimingProc !== undefined && !claimingProc.hasExited) {
        if (!this.isAcpIdProtected(sid)) {
          this.deferSessionCleanup(claimingProc, sid)
        }
      } else {
        this.releaseClaimedSession(claimingProc, sid)
        if (!this.isAcpIdProtected(sid)) {
          removeSessionArtifacts(this.home, sid)
        }
      }
    } else {
      this.removeUncheckpointedArtifacts(sid)
    }
  }

  private dropResumableSession(key: string, force = false): void {
    const existing = this.resumableSessions.get(key)
    if (existing === undefined) return
    this.resumableSessions.delete(key)
    this.cleanupResumableSid(existing.snapshot.acpSessionId, force)
  }

  private clearResumableSessions(force = false): void {
    const sids = [...this.resumableSessions.values()].map(
      (entry) => entry.snapshot.acpSessionId,
    )
    this.resumableSessions.clear()
    for (const sid of sids) {
      this.cleanupResumableSid(sid, force)
    }
  }

  private resetConversationTracking(conv: Conversation): void {
    conv.snapshot = undefined
    conv.liveDirty = false
    conv.parkedHandoff = undefined
    conv.needsRebuild = false
    conv.poisonedSignature = false
  }

  private getOrCreateConversation(key: string, ephemeral = false): Conversation {
    let conv = this.conversations.get(key)
    if (!conv) {
      conv = {
        key,
        ephemeral,
        session: undefined,
        toolNames: new Set(),
        inUse: false,
        epoch: 0,
        branchSyncSeq: 0,
        snapshot: undefined,
        liveDirty: false,
        parkedHandoff: undefined,
        turn: undefined,
        needsRebuild: false,
        poisonedSignature: false,
        lastCleanCheckpoint: undefined,
        lastCleanSnapshot: undefined,
        verifiedToolSnapshot: undefined,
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

function restoreSessionKnownTools(
  session: LiveSession | undefined,
  nextSnapshot: PrefixSnapshot | undefined,
  priorKnownTools: ReadonlyMap<string, string> | undefined,
): void {
  if (session === undefined) return
  if (nextSnapshot !== undefined) {
    session.knownTools.clear()
    for (const [k, v] of Object.entries(nextSnapshot.knownTools)) {
      session.knownTools.set(k, v)
    }
  } else if (priorKnownTools !== undefined) {
    session.knownTools.clear()
    for (const [k, v] of priorKnownTools) {
      session.knownTools.set(k, v)
    }
  }
}

function prependToolDelta(
  blocks: AcpPromptBlock[],
  session: LiveSession,
  tools: readonly BridgeTool[],
): void {
  const toolDelta = consumeToolDelta(session, tools)
  if (toolDelta.length > 0) {
    blocks.unshift({ type: 'text', text: `${toolDelta}\n\n` })
  }
}
