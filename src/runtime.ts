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
  computeBranchPayloadDigest,
  computeCheckpointProjectionDigest,
  endsWithCompleteToolGroup,
  inputPrompt,
  isOwnProviderAssistant,
  matchParkedToolDelivery,
  matchPrefixAndProjectTail,
  matchPrefixOnly,
  messagePrefixKey,
  prefixContentKey,
  PROJECTION_DIGEST_RE,
  projectMatchedTail,
  replayPrompt,
  splitSystem,
  splitTrailingInput,
  textOf,
  type AcpPromptBlock,
  type MatchedPrefixOnly,
  type PrefixKeyMode,
  type PrefixMatchCandidate,
  type PrefixMatchResult,
} from './history.ts'
import {
  checkpointDedupKey,
  type BranchInspection,
  type CheckpointAnchorEvidence,
  type CommittedBranchState,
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
  verifyToolBatchInTrajectory,
  writeSessionToolsSidecar,
  type DurableTurnProofRequest,
  type DurableTurnSegmentProof,
  type ExpectedImageContent,
  type ExpectedToolCallProof,
  type SessionCursors,
  type SessionTurnData,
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
  toLlmError,
  type SegmentObservation,
} from './turn.ts'
import {
  STEP_STATUS,
  STEP_TYPE,
  STOP_REASON,
  TrajectoryDigestHasher,
} from './trajectory-proof.ts'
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
const SWEEP_INTERVAL_MS = 60_000
const EMAIL_CACHE_TTL_MS = 10_000
const STARTUP_TIMEOUT_MS = 120_000
const SESSION_TIMEOUT_MS = 120_000
const STALL_CANCEL_GRACE_MS = 1_000
const MAX_RETRY_COOLDOWN_MS = 90_000
const STALE_ARTIFACT_MAX_AGE_MS = 7 * 24 * 60 * 60 * 1000
const TOUCH_DEBOUNCE_MS = 60_000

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

/** Indivisible proven prefix snapshot for live/dormant/rollback/checkpoint recovery (§2). */
export interface PrefixSnapshot {
  readonly acpSessionId: string
  readonly cursors: TruncateSessionCursors
  readonly systemHash: string
  readonly prefixKeys: readonly string[]
  readonly prefixModes: readonly PrefixKeyMode[]
  readonly knownIds: readonly string[]
  readonly issuedIds?: readonly string[]
  readonly confirmedOwnIndices?: ReadonlySet<number>
  readonly pendingAnswer?: { readonly text: string; readonly provider: string }
  readonly sentBranchPayloadDigest?: string
  readonly sentMessages?: readonly RequestMessage[]
  readonly anchorEntryId?: string
  readonly projectionDigest?: string
  readonly trajectoryDigest?: string
  readonly advertisedTools: readonly BridgeTool[]
  readonly toolsDigest: string
  readonly knownTools: Readonly<Record<string, string>>
  readonly hasHistory: boolean
  readonly model?: string
  readonly effort?: Effort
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
  readonly unprovenPriorBatch?: boolean
  delayedFailure?: LlmError
}

class SessionBlockedError extends Error {
  constructor(sessionId: string) {
    super(`Could not claim session ${sessionId}`)
  }
}

class SourceRecoveryError extends Error {
  readonly reasonTag: string

  constructor(message: string, reasonTag = 'source_recovery_failed') {
    super(message)
    this.reasonTag = reasonTag
  }
}

function safeRecoveryReason(error: unknown): string {
  if (error instanceof SessionBlockedError) return 'ownership_blocked'
  if (error instanceof SourceRecoveryError) return error.reasonTag
  if (error instanceof LlmError) return error.kind ?? error.code
  if (error instanceof JsonRpcRemoteError) return `rpc_${error.rpc.code}`
  if (error instanceof JsonRpcClosedError) return 'rpc_closed'
  const mapped = mapError(error)
  return mapped.kind ?? mapped.code
}

function formatEliminatedSummary(eliminations: readonly string[]): string {
  const maxItems = 8
  const shown = eliminations.slice(0, maxItems).map((entry) => {
    const idx = entry.indexOf(':')
    if (idx === -1) return entry.replace(/[^a-zA-Z0-9_.:-]/g, '_').slice(0, 64)
    const sid = entry
      .slice(0, idx)
      .replace(/[^a-zA-Z0-9_.-]/g, '_')
      .slice(0, 48)
    const reason = entry
      .slice(idx + 1)
      .replace(/[^a-zA-Z0-9_.-]/g, '_')
      .slice(0, 48)
    return `${sid}:${reason}`
  })
  if (eliminations.length > maxItems) {
    shown.push(`+${eliminations.length - maxItems}_more`)
  }
  return shown.join(',')
}

function mergeIssuedIds(
  base: readonly string[] | undefined,
  added: readonly string[] | undefined,
): string[] {
  return [...new Set([...(base ?? []), ...(added ?? [])])]
}

function confirmedOwnWithPending(
  snapshot: PrefixSnapshot,
): ReadonlySet<number> | undefined {
  if (
    snapshot.pendingAnswer === undefined ||
    snapshot.anchorEntryId === undefined
  ) {
    return snapshot.confirmedOwnIndices
  }
  const set = new Set(snapshot.confirmedOwnIndices)
  set.add(snapshot.prefixKeys.length)
  return set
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
      !PROJECTION_DIGEST_RE.test(raw.projectionDigest)
    ) {
      return undefined
    }
    projectionDigest = raw.projectionDigest
  }
  let trajectoryDigest: string | undefined
  if (raw.trajectoryDigest !== undefined) {
    if (
      typeof raw.trajectoryDigest !== 'string' ||
      !PROJECTION_DIGEST_RE.test(raw.trajectoryDigest)
    ) {
      return undefined
    }
    trajectoryDigest = raw.trajectoryDigest
  }
  // All-or-none invariant for v0.4 proof fields; reject partial/downgraded shapes.
  const hasAnyV4 =
    anchorEntryId !== undefined ||
    projectionDigest !== undefined ||
    trajectoryDigest !== undefined
  if (
    hasAnyV4 &&
    (anchorEntryId === undefined ||
      projectionDigest === undefined ||
      trajectoryDigest === undefined ||
      knownTools === undefined)
  ) {
    return undefined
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

/** Serializable non-clean recovery reference pointing to a verified complete tool boundary (§2.5). */
export interface SessionRecoveryRef
  extends Omit<SessionCheckpoint, 'issuedIds' | 'advertisedTools'> {
  readonly piSessionId: string
  readonly compactionId?: string
  readonly anchorEntryId: string
  readonly coveredCount: number
  readonly toolsDigest: string
  readonly knownTools: Readonly<Record<string, string>>
  readonly projectionDigest: string
  readonly trajectoryDigest: string
}

const RECOVERY_REF_KEYS = new Set([
  'version',
  'piSessionId',
  'acpSessionId',
  'lastStepIdx',
  'lastGenMetaIdx',
  'lastExecMetaIdx',
  'compactionId',
  'anchorEntryId',
  'coveredCount',
  'systemHash',
  'knownIds',
  'toolsDigest',
  'knownTools',
  'projectionDigest',
  'trajectoryDigest',
  'model',
  'effort',
  'hasHistory',
])

/** Validate an untrusted persisted `pi-agy-recovery-ref` payload; returns `undefined` when invalid. */
export function parseSessionRecoveryRef(
  raw: unknown,
): SessionRecoveryRef | undefined {
  if (!isRecord(raw) || raw.version !== 1) return undefined
  for (const key of Object.keys(raw)) {
    if (!RECOVERY_REF_KEYS.has(key)) return undefined
  }
  if (
    typeof raw.piSessionId !== 'string' ||
    raw.piSessionId.length === 0 ||
    typeof raw.coveredCount !== 'number' ||
    !Number.isSafeInteger(raw.coveredCount) ||
    raw.coveredCount < 2 ||
    (raw.compactionId !== undefined &&
      (typeof raw.compactionId !== 'string' || raw.compactionId.length === 0)) ||
    (raw.model !== undefined &&
      (typeof raw.model !== 'string' || raw.model.length === 0)) ||
    (raw.effort !== undefined &&
      (typeof raw.effort !== 'string' || asEffort(raw.effort) === undefined))
  ) {
    return undefined
  }
  const cp = parseSessionCheckpoint({ ...raw, issuedIds: [] })
  if (
    cp === undefined ||
    cp.anchorEntryId === undefined ||
    cp.toolsDigest === undefined ||
    cp.knownTools === undefined ||
    cp.projectionDigest === undefined ||
    cp.trajectoryDigest === undefined ||
    cp.knownIds.length !== raw.coveredCount ||
    cp.knownIds.some((id) => id.length === 0)
  ) {
    return undefined
  }
  const { issuedIds: _issued, advertisedTools: _adv, ...base } = cp
  return {
    ...base,
    piSessionId: raw.piSessionId,
    ...(typeof raw.compactionId === 'string'
      ? { compactionId: raw.compactionId }
      : {}),
    anchorEntryId: cp.anchorEntryId,
    coveredCount: raw.coveredCount,
    toolsDigest: cp.toolsDigest,
    knownTools: cp.knownTools,
    projectionDigest: cp.projectionDigest,
    trajectoryDigest: cp.trajectoryDigest,
  }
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

  async warmup(
    options: { force?: boolean; signal?: AbortSignal } = {},
  ): Promise<void> {
    if (this.lifecycle !== 'active') return
    if (options.signal?.aborted) {
      return abortable(Promise.resolve(), options.signal)
    }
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
        if (this.lifecycle !== 'active') {
          throw new LlmError('Antigravity ACP runtime is disposed.', 'PROVIDER_ERROR')
        }
        proc = await this.ensureProcess()
        const created = await proc.newSession(
          { cwd: this.preflight?.workspace ?? this.home, mcpServers: [] },
          {
            onUpdate: () => {},
            onPermission: () => ({ outcome: 'cancelled' }),
          },
          SESSION_TIMEOUT_MS,
        )
        createdSid = created.sessionId
        await this.claimCreatedSession(proc, createdSid)
        claimed = true
        this.pendingSessionSlots.delete(warmupSlotKey)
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
        this.pendingSessionSlots.delete(warmupSlotKey)
        if (
          proc !== undefined &&
          createdSid !== undefined &&
          claimed &&
          this.claimedByProc.get(proc)?.has(createdSid) === true
        ) {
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
        }
        if (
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
      if (
        conv.snapshot === undefined ||
        conv.snapshot.acpSessionId !== cp.acpSessionId ||
        conv.snapshot.cursors.lastStepIdx !== cp.lastStepIdx
      ) {
        return undefined
      }
      if (cp.knownIds.length !== anchor.prefixIds.length) {
        return undefined
      }
      const provider = this.host.config.provider
      const sentMessages = conv.snapshot.sentMessages
      let reconciledKnownIds = cp.knownIds
      let branchDigestToVerify = conv.snapshot.sentBranchPayloadDigest
      let hasMismatch = false
      for (let i = 0; i < cp.knownIds.length; i++) {
        if (cp.knownIds[i] !== anchor.prefixIds[i]) {
          hasMismatch = true
          break
        }
      }
      if (hasMismatch) {
        if (sentMessages === undefined || sentMessages.length !== cp.knownIds.length) {
          return undefined
        }
        const promotedConfirmedOwn = new Set<number>()
        const nextKnownIds = [...cp.knownIds]
        for (let i = 0; i < cp.knownIds.length; i++) {
          const mode = conv.snapshot.prefixModes[i] ?? 'strict'
          if (
            conv.snapshot.confirmedOwnIndices?.has(i) === true ||
            mode === 'live_own'
          ) {
            promotedConfirmedOwn.add(i)
          }
          if (cp.knownIds[i] === anchor.prefixIds[i]) continue
          const sentMsg = sentMessages[i]
          const branchStrictKeys =
            this.branchStates.get(sessionId)?.projectedStrictKeys
          const branchStrictOk =
            branchStrictKeys === undefined ||
            (i < branchStrictKeys.length &&
              sentMsg !== undefined &&
              prefixContentKey(sentMsg, provider, 'strict') ===
                branchStrictKeys[i])
          if (
            mode === 'strict' &&
            anchor.prefixIds[i]?.startsWith('own-assistant:') === true &&
            sentMsg !== undefined &&
            branchStrictOk &&
            isOwnProviderAssistant(sentMsg, provider) &&
            messagePrefixKey(sentMsg, i, provider, true) === anchor.prefixIds[i]
          ) {
            promotedConfirmedOwn.add(i)
            nextKnownIds[i] = anchor.prefixIds[i]!
          } else {
            return undefined
          }
        }
        if (conv.snapshot.pendingAnswer === undefined) {
          return undefined
        }
        const anchorStub: RequestMessage = {
          role: 'assistant',
          source: { kind: 'model', provider: conv.snapshot.pendingAnswer.provider },
          content: [{ type: 'text', text: conv.snapshot.pendingAnswer.text }],
        }
        branchDigestToVerify = computeBranchPayloadDigest(
          sentMessages,
          anchorStub,
          provider,
          promotedConfirmedOwn,
        )
        reconciledKnownIds = nextKnownIds
      }
      if (
        branchDigestToVerify === undefined ||
        branchDigestToVerify !== anchor.branchPayloadDigest
      ) {
        return undefined
      }
      if (conv.snapshot.pendingAnswer !== undefined) {
        if (
          anchor.anchorText === undefined ||
          anchor.anchorHasImage === true ||
          anchor.anchorText !== conv.snapshot.pendingAnswer.text.trim()
        ) {
          return undefined
        }
      }
      if (
        cp.anchorEntryId !== undefined &&
        cp.anchorEntryId !== anchor.anchorEntryId
      ) {
        return undefined
      }
      if (cp.knownTools === undefined) {
        return undefined
      }
      const trajectoryDigest = trajDigest
      const projectionDigest = computeCheckpointProjectionDigest({
        systemHash: cp.systemHash,
        branchPayloadDigest: anchor.branchPayloadDigest,
        toolsDigest: expectedToolsDigest,
        knownTools: cp.knownTools,
        anchorEntryId: anchor.anchorEntryId,
      })
      cp = {
        ...cp,
        knownIds: [...reconciledKnownIds],
        anchorEntryId: anchor.anchorEntryId,
        projectionDigest,
        trajectoryDigest,
      }
      anchoredSnapshotUpdate = {
        ...conv.snapshot,
        knownIds: [...reconciledKnownIds],
        sentBranchPayloadDigest: branchDigestToVerify,
        anchorEntryId: anchor.anchorEntryId,
        projectionDigest,
        trajectoryDigest,
      }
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
    let matchedAnchor: BranchInspection['toolAnchors'][number] | undefined
    for (const toolAnchor of inspection.toolAnchors) {
      if (toolAnchor.coveredCount !== snap.knownIds.length) continue
      if (
        branchState !== undefined &&
        ((toolAnchor.leafId !== null &&
          branchState.leafId !== toolAnchor.leafId) ||
          !branchState.branchEntryIds.includes(toolAnchor.anchorEntryId) ||
          (branchState.compactionId ?? undefined) !==
            (toolAnchor.compactionId ?? undefined))
      ) {
        continue
      }
      let strictMatch = true
      for (let i = 0; i < snap.sentMessages.length; i++) {
        if (
          messagePrefixKey(snap.sentMessages[i]!, i, provider, false) !==
          toolAnchor.prefixIds[i]
        ) {
          strictMatch = false
          break
        }
      }
      if (!strictMatch) continue
      const strictPayloadDigest = computeBranchPayloadDigest(
        snap.sentMessages.slice(0, -1),
        snap.sentMessages[snap.sentMessages.length - 1]!,
        provider,
      )
      if (strictPayloadDigest === toolAnchor.branchPayloadDigest) {
        matchedAnchor = toolAnchor
        break
      }
    }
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
      if (
        isSessionLiveInOtherOwner(this.home, item.acpSessionId, this.instanceId)
      ) {
        continue
      }
      if (
        this.isPersistedCandidateUsable(
          item.acpSessionId,
          {
            lastStepIdx: item.lastStepIdx,
            lastGenMetaIdx: item.lastGenMetaIdx,
            lastExecMetaIdx: item.lastExecMetaIdx,
          },
          item.trajectoryDigest,
          expectedToolsDigest,
          hasInlineTools,
        )
      ) {
        return undefined
      }
    }

    if (
      isSessionLiveInOtherOwner(this.home, snap.acpSessionId, this.instanceId) ||
      !this.isPersistedCandidateUsable(
        snap.acpSessionId,
        snap.cursors,
        snap.trajectoryDigest,
        snap.toolsDigest,
        false,
      )
    ) {
      return undefined
    }

    const projectionDigest = computeCheckpointProjectionDigest({
      systemHash: snap.systemHash,
      branchPayloadDigest: matchedAnchor.branchPayloadDigest,
      toolsDigest: snap.toolsDigest,
      knownTools: snap.knownTools,
      anchorEntryId: matchedAnchor.anchorEntryId,
    })
    return {
      version: 1,
      piSessionId: sessionId,
      acpSessionId: snap.acpSessionId,
      lastStepIdx: snap.cursors.lastStepIdx,
      lastGenMetaIdx: snap.cursors.lastGenMetaIdx,
      lastExecMetaIdx: snap.cursors.lastExecMetaIdx,
      ...(matchedAnchor.compactionId !== undefined
        ? { compactionId: matchedAnchor.compactionId }
        : {}),
      anchorEntryId: matchedAnchor.anchorEntryId,
      coveredCount: matchedAnchor.coveredCount,
      systemHash: snap.systemHash,
      knownIds: matchedAnchor.prefixIds.slice(0, matchedAnchor.coveredCount),
      toolsDigest: snap.toolsDigest,
      knownTools: { ...snap.knownTools },
      projectionDigest,
      trajectoryDigest: snap.trajectoryDigest,
      ...(snap.model !== undefined ? { model: snap.model } : {}),
      ...(snap.effort !== undefined ? { effort: snap.effort } : {}),
      hasHistory: snap.hasHistory,
    }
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
      this.checkpointedAcpIds.has(acpSessionId) ||
      this.publishedCheckpointAcpIds.has(acpSessionId)
    ) {
      return true
    }
    for (const conv of this.conversations.values()) {
      if (conv.ephemeral) continue
      if (
        conv.lastCleanCheckpoint?.acpSessionId === acpSessionId ||
        conv.snapshot?.acpSessionId === acpSessionId ||
        conv.verifiedToolSnapshot?.acpSessionId === acpSessionId
      ) {
        return true
      }
    }
    for (const res of this.resumableSessions.values()) {
      if (res.snapshot.acpSessionId === acpSessionId) {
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
    this.preserveOnDispose = preserve
    this.lifecycle = 'disposing'
    this.shutdown.abort()
    this.stopSweeper()
    this.modelCooldownUntilMs.clear()
    this.branchStates.clear()
    const work = (async () => {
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
          ephemeral || (!preserve && !this.publishedCheckpointAcpIds.has(sid))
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
    let handedOffToolCalls = false
    const provider = this.host.config.provider
    let split!: ReturnType<typeof splitSystem>
    let systemHash = ''
    let preCoveredCount = 0
    let sentPrefixLen = 0
    let batchCoveredCount = 0
    let coveredByAttempt = 0
    let coveredModes: PrefixKeyMode[] = []
    let coveredConfirmedOwn: ReadonlySet<number> | undefined
    const attempt = {
      preSnapshot: undefined as PrefixSnapshot | undefined,
      initialSession: undefined as LiveSession | undefined,
      priorKnownTools: undefined as Map<string, string> | undefined,
      preSteerKnownTools: undefined as Map<string, string> | undefined,
      prePromptCursors: null as SessionCursors | null,
      preDeliverCursors: null as SessionCursors | null,
      preBatchBlocks: [] as AcpPromptBlock[],
      hadSteerBlocks: false,
      steerInfo: undefined as
        | {
            readonly preSteerCursors: SessionCursors | null
            readonly steerBlocks: readonly AcpPromptBlock[]
          }
        | undefined,
      emittedToolCallIds: [] as string[],
      emittedToolCalls: [] as {
        readonly id: string
        readonly name: string
        readonly argumentsJson: string
      }[],
      publishedVisibleBlocks: [] as ContentBlock[],
      publishedAnswerText: '',
      segmentLaunched: false,
      emittedToolCall: false,
      emittedReasoning: false,
      resumedParkedTurn: false,
      deliveredParkedTools: false,
      parkedDelivery: undefined as
        | {
            readonly handoff: ParkedHandoffState
            readonly toolResults: readonly Extract<
              RequestMessage,
              { role: 'tool' }
            >[]
          }
        | undefined,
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
        preCoveredCount = 0
        sentPrefixLen = 0
        batchCoveredCount = 0
        coveredByAttempt = 0
        coveredModes = []
        coveredConfirmedOwn = undefined

        // Phase 1: Check active or failed parked tool handoff (§4).
        if (!ephemeral && conv.parkedHandoff !== undefined) {
          const handoff = conv.parkedHandoff
          if (options.signal?.aborted) {
            await this.abandonParkedHandoff(conv, handoff, options.signal)
          } else {
            const branchCheck = this.evaluateParkedBranchValidity(
              handoff,
              branchState,
            )
            let handoffValid = branchCheck.valid

            const preMatch = handoffValid
              ? matchPrefixOnly(
                  {
                    systemHash,
                    messages: split.messages,
                    provider,
                  },
                  this.toMatchCandidate(
                    handoff.preToolSnapshot,
                    branchState?.projectedStrictKeys,
                  ),
                )
              : undefined
            let sentPrefixMatches =
              preMatch !== undefined &&
              preMatch.coveredCount === handoff.preCoveredCount &&
              split.messages.length >= handoff.sentPrefixLen
            if (sentPrefixMatches) {
              for (
                let i = handoff.preCoveredCount;
                i < handoff.sentPrefixLen;
                i++
              ) {
                const rawMode =
                  handoff.sentSuffixModes[i - handoff.preCoveredCount] ??
                  'strict'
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
            if (
              handoffValid &&
              !sentPrefixMatches &&
              branchCheck.completedOnBranch
            ) {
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
            } else if (acpEndedEarly) {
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
            } else if (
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
            } else {
              const parkedSession = conv.session
              // Check effective model & effort before releasing results (§4 bullet 5).
              if (
                !this.parkedSessionMatchesConfig(
                  parkedSession,
                  handoff,
                  options.model,
                  asEffort(options.reasoningEffort),
                )
              ) {
                await this.abandonParkedHandoff(conv, handoff, options.signal)
              } else {
                const steerInputBlocks =
                  delivery.trailing.length > 0
                    ? inputPrompt(delivery.trailing)
                    : []
                if (steerInputBlocks.length > 0) {
                  try {
                    this.assertSendableBlocks(steerInputBlocks)
                  } catch (err) {
                    await this.abandonParkedHandoff(
                      conv,
                      handoff,
                      options.signal,
                    )
                    throw err
                  }
                }
                conv.parkedHandoff = undefined
                resumedSession = parkedSession
                attempt.resumedParkedTurn = true
                attempt.preSnapshot = handoff.preToolSnapshot
                attempt.parkedDelivery = {
                  handoff,
                  toolResults: delivery.toolResults,
                }
                batchCoveredCount =
                  handoff.sentPrefixLen + 1 + delivery.toolResults.length
                preCoveredCount = batchCoveredCount
                sentPrefixLen = split.messages.length
                coveredByAttempt =
                  steerInputBlocks.length > 0
                    ? split.messages.length
                    : batchCoveredCount
                coveredModes = this.buildCoveredModes(
                  handoff.preToolSnapshot,
                  handoff.preCoveredCount,
                  Math.max(coveredByAttempt, sentPrefixLen),
                  handoff.sentPrefixLen,
                  handoff.sentSuffixModes,
                )
                coveredConfirmedOwn = confirmedOwnWithPending(
                  handoff.preToolSnapshot,
                )
                turnRef = handoff.turn
                chosenEffort =
                  this.resolveEffectiveEffort(
                    options.model,
                    asEffort(options.reasoningEffort),
                    parkedSession,
                  ).effort ?? this.host.config.defaultEffort
                attempt.priorKnownTools = new Map(parkedSession.knownTools)
                attempt.preSteerKnownTools = new Map(parkedSession.knownTools)
                attempt.preBatchBlocks = [...handoff.sentBlocks]
                attempt.prePromptCursors = {
                  lastStepIdx: handoff.preBatchStepIdx,
                  nextMetaIdx: parkedSession.metaFloorIdx ?? 0,
                  lastExecMetaIdx:
                    handoff.preToolSnapshot.cursors.lastExecMetaIdx,
                }
                const toolDelta = consumeToolDelta(parkedSession, tools)
                const steerBlocks: AcpPromptBlock[] = [...steerInputBlocks]
                if (toolDelta.length > 0) {
                  steerBlocks.unshift({
                    type: 'text',
                    text: steerBlocks.length > 0 ? `${toolDelta}\n\n` : toolDelta,
                  })
                }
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
                      ? Math.min(
                          2_147_483_647,
                          Math.max(1, Math.floor(rawSteerTimeoutMs)),
                        )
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
                    this.evaluateParkedBranchValidity(handoff, postSteerBranch)
                      .valid
                  let allDelivered = false
                  if (
                    postSteerBranchValid &&
                    conv.session === parkedSession &&
                    parkedSession.process.alive &&
                    !conv.needsRebuild &&
                    !this.isolatedSids.has(parkedSession.sessionId) &&
                    this.parkedSessionMatchesConfig(
                      parkedSession,
                      handoff,
                      options.model,
                      asEffort(options.reasoningEffort),
                    ) &&
                    handoff.turn.canDeliverParkedTools &&
                    delivery.toolResults.every((msg) =>
                      handoff.turn.parked.has(msg.toolCallId),
                    )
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
              }
            }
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

        // Phase 2: Unified candidate selection & recovery (§5).
        const runRecoveryPlan = async (
          excludedSids: Set<string>,
        ): Promise<{
          proc: AcpProcess
          session: LiveSession
          blocks: AcpPromptBlock[]
          snapshot: PrefixSnapshot
          match: PrefixMatchResult
          usedDelta: boolean
        }> => {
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
                options.signal,
              )
              if (!settled && staleSid !== undefined) {
                await this.isolateSession(conv, staleProc, staleSid, options.signal)
              } else {
                conv.liveDirty = true
              }
              if (options.signal?.aborted) {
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
              await this.isolateSession(
                conv,
                conv.session?.process,
                sid,
                options.signal,
              )
            }
          }
          const proc = await this.ensureProcess()
          this.assertPlanValid(
            conv,
            startEpoch,
            options.signal,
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
            signal: options.signal,
          })
          attempt.preSnapshot = selected.snapshot
          attempt.usedDeltaSession = selected.usedDelta
          attempt.priorKnownTools = new Map(selected.session.knownTools)
          attempt.preBatchBlocks = selected.blocks
          preCoveredCount = selected.match.coveredCount
          sentPrefixLen = split.messages.length
          coveredByAttempt =
            selected.match.tailKind === 'empty_tool_continuation'
              ? selected.match.coveredCount
              : split.messages.length
          coveredModes = this.buildCoveredModes(
            selected.snapshot,
            selected.match.coveredCount,
            coveredByAttempt,
          )
          coveredConfirmedOwn = confirmedOwnWithPending(selected.snapshot)
          return { ...selected, proc: selected.session.process }
        }

        const excludedSids = new Set<string>(this.poisonedSids)
        if (!attempt.resumedParkedTurn) {
          try {
            const selected = await runRecoveryPlan(excludedSids)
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

        let replannedBeforeDispatch = false

        const isSessionDispatchable = (
          activeProc: AcpProcess,
          session: LiveSession,
        ): boolean =>
          conv.session === session &&
          activeProc.alive &&
          !activeProc.hasExited &&
          !conv.needsRebuild &&
          !this.isolatedSids.has(session.sessionId) &&
          !this.poisonedSids.has(session.sessionId) &&
          this.claimedByProc.get(activeProc)?.has(session.sessionId) === true

        const cursorsMatchBoundary = (
          expected: TruncateSessionCursors | undefined,
          actual: SessionCursors | null,
          dbPathKind: 'ok' | 'missing' | 'invalid',
        ): boolean => {
          if (expected === undefined) return true
          if (expected.lastStepIdx >= 0) {
            return (
              dbPathKind === 'ok' &&
              actual !== null &&
              actual.lastStepIdx === expected.lastStepIdx &&
              actual.nextMetaIdx - 1 === expected.lastGenMetaIdx &&
              actual.lastExecMetaIdx === expected.lastExecMetaIdx
            )
          }
          if (dbPathKind === 'invalid') return false
          return (
            actual === null ||
            (actual.lastStepIdx === -1 &&
              actual.nextMetaIdx - 1 === -1 &&
              actual.lastExecMetaIdx === -1)
          )
        }

        const startSegment = async (
          activeProc: AcpProcess,
          session: LiveSession,
          segmentBlocks: AcpPromptBlock[],
        ): Promise<{ turn: AcpTurn; session: LiveSession }> => {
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
              !replannedBeforeDispatch &&
              activeProc.alive &&
              !activeProc.hasExited &&
              !options.signal?.aborted &&
              this.lifecycle === 'active'
            ) {
              replannedBeforeDispatch = true
              const reopened = await runRecoveryPlan(excludedSids)
              return startSegment(
                reopened.proc,
                reopened.session,
                reopened.blocks,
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
          if (!isSessionDispatchable(activeProc, session)) {
            return replanOrStopPreDispatch('session_invalid', true)
          }
          try {
            chosenEffort = await this.selectModelAndEffort(
              activeProc,
              session,
              options.model,
              asEffort(options.reasoningEffort),
              options.signal,
            )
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
          if (!isSessionDispatchable(activeProc, session)) {
            return replanOrStopPreDispatch('session_invalid', true)
          }
          chosenEffort = this.verifySessionEffectiveConfig(
            session,
            options.model,
            asEffort(options.reasoningEffort),
          )
          const preCursors = readSessionCursors(this.home, session.sessionId)
          const dbPathKind = resolveSessionDbPath(
            this.home,
            session.sessionId,
          ).kind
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
          turnRef = turn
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
                self.assertPlanValid(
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
                  self.isolatedSids.has(session.sessionId) ||
                  self.poisonedSids.has(session.sessionId) ||
                  self.claimedByProc.get(p)?.has(session.sessionId) !== true
                ) {
                  conv.needsRebuild = true
                  throw new LlmError(
                    'Antigravity ACP session state invalidated before max_tokens continuation.',
                    'TRANSPORT',
                    { kind: 'stream_incomplete', disposition: 'transient' },
                  )
                }
                try {
                  self.verifySessionEffectiveConfig(
                    session,
                    options.model,
                    asEffort(options.reasoningEffort),
                  )
                } catch {
                  conv.needsRebuild = true
                  self.isolatedSids.add(session.sessionId)
                  p.detachListener(session.sessionId)
                  throw new LlmError(
                    'Antigravity ACP session config drifted before max_tokens continuation.',
                    'TRANSPORT',
                    { kind: 'stream_incomplete', disposition: 'transient' },
                  )
                }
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
            const started = await startSegment(
              pendingSegment.proc,
              pendingSegment.session,
              pendingSegment.blocks,
            )
            const result = yield* pumpAndYield(
              this,
              started.session,
              started.turn,
            )
            handedOffToolCalls = result.handedOff
            outcome = result.outcome
          } else {
            const result = yield* pumpAndYield(
              this,
              resumedSession!,
              turnRef!,
            )
            handedOffToolCalls = result.handedOff
            outcome = result.outcome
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
            startEpoch,
            options.signal,
            entryResetSeq,
            entryGlobalResetSeq,
          )
          conv.turn = undefined
          turnRef = undefined
          attempt.priorKnownTools = undefined
          attempt.prePromptCursors = null
          attempt.segmentLaunched = false
          attempt.publishedAnswerText = ''
          attempt.publishedVisibleBlocks.length = 0
          attempt.emittedToolCalls.length = 0
          attempt.emittedToolCallIds.length = 0

          const reopened = await runRecoveryPlan(excludedSids)
          const retryStarted = await startSegment(
            reopened.proc,
            reopened.session,
            reopened.blocks,
          )
          const result = yield* pumpAndYield(
            this,
            retryStarted.session,
            retryStarted.turn,
          )
          handedOffToolCalls = result.handedOff
          outcome = result.outcome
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
                      options.signal,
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
                    if (options.signal?.aborted) {
                      await settleWithTimeout(closePromise, 2_000)
                    } else if (options.signal !== undefined) {
                      await abortable(closePromise, options.signal).catch(() =>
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
                // Suspend on parked tool handoff: advance preToolSnapshot past a delivered
                // prior batch ONLY when individually proven in SQLite (§4).
                const handoffSid = conv.session?.sessionId
                let baseSnapshot = attempt.preSnapshot
                let nextPreCoveredCount = preCoveredCount
                let nextSentPrefixLen = sentPrefixLen
                let nextSentBlocks = [...attempt.preBatchBlocks]
                let nextPreBatchStepIdx =
                  attempt.prePromptCursors?.lastStepIdx ?? -1
                let nextUnprovenPriorBatch = false
                if (
                  handoffSid !== undefined &&
                  conv.session !== undefined &&
                  turnRef !== undefined &&
                  baseSnapshot !== undefined
                ) {
                  if (attempt.parkedDelivery !== undefined) {
                    const { handoff: prevHandoff, toolResults: prevToolResults } =
                      attempt.parkedDelivery
                    const proof =
                      !prevHandoff.unprovenPriorBatch &&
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
                        : ({ ok: false } as const)
                    if (proof.ok) {
                      this.host.log.info(
                        `parked_handoff: path=consecutive_advance covered=${proof.coveredCount} step=${proof.batchCursors.lastStepIdx}`,
                      )
                      baseSnapshot = this.buildPrefixSnapshot({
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
                          prevHandoff.callIds,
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
                        this.promoteVerifiedToolSnapshot(
                          conv,
                          baseSnapshot,
                          conv.session,
                        )
                      }
                      nextPreCoveredCount = proof.coveredCount
                      nextSentPrefixLen = split.messages.length
                      nextSentBlocks = attempt.hadSteerBlocks
                        ? [...attempt.steerInfo!.steerBlocks]
                        : []
                      nextPreBatchStepIdx = proof.batchCursors.lastStepIdx
                      nextUnprovenPriorBatch = false
                    } else {
                      this.host.log.info(
                        `parked_handoff: path=consecutive_unproven_keep covered=${prevHandoff.preCoveredCount}`,
                      )
                      conv.session.trajectoryState = undefined
                      nextPreCoveredCount = prevHandoff.preCoveredCount
                      nextSentPrefixLen = split.messages.length
                      nextSentBlocks = [...prevHandoff.sentBlocks]
                      nextPreBatchStepIdx = prevHandoff.preBatchStepIdx
                      nextUnprovenPriorBatch = true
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
                  const publishedVisibleBlocks =
                    attempt.publishedVisibleBlocks.filter(
                      (b) =>
                        b.type !== 'tool-call' || publishedSet.has(b.id),
                    )
                  const calls = attempt.emittedToolCalls
                    .filter((c) => publishedSet.has(c.id))
                    .map((c) => {
                      const parkedCall = turnRef!.parked.get(c.id)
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
                        coveredConfirmedOwn?.has(nextPreCoveredCount + idx) ===
                          true
                          ? 'confirmed_own'
                          : (sentSuffixModes[idx] ?? 'strict'),
                      ),
                    )
                  const effectiveHandoffEffort = this.resolveEffectiveEffort(
                    options.model,
                    asEffort(options.reasoningEffort),
                    conv.session,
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
                    ...(nextUnprovenPriorBatch ? { unprovenPriorBatch: true } : {}),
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
              } else if (outcome === 'completed') {
                conv.parkedHandoff = undefined
                const session = conv.session
                const postCursors = obs?.evidenceCursors
                let batchVerified = attempt.parkedDelivery === undefined
                let verifiedBatchEndStepIdx: number | undefined
                if (
                  !batchVerified &&
                  session !== undefined &&
                  postCursors !== undefined &&
                  attempt.parkedDelivery !== undefined
                ) {
                  const { handoff, toolResults } = attempt.parkedDelivery
                  if (handoff.unprovenPriorBatch) {
                    batchVerified = false
                  } else if (attempt.hadSteerBlocks) {
                    const preSteerCursors = attempt.steerInfo?.preSteerCursors
                    if (
                      preSteerCursors !== undefined &&
                      preSteerCursors !== null &&
                      preSteerCursors.lastStepIdx > handoff.preBatchStepIdx &&
                      attempt.steerInfo !== undefined &&
                      attempt.steerInfo.steerBlocks.length > 0
                    ) {
                      batchVerified = this.verifyParkedBatch(
                        session.sessionId,
                        handoff,
                        toolResults,
                        preSteerCursors.lastStepIdx,
                      ).ok
                    }
                  } else if (attempt.preDeliverCursors !== null) {
                    const rollbackCursors = resolveStepRollbackCursors(
                      this.home,
                      session.sessionId,
                      attempt.preDeliverCursors,
                    )
                    const boundStepIdx =
                      rollbackCursors !== null
                        ? rollbackCursors.lastStepIdx
                        : undefined
                    if (
                      boundStepIdx !== undefined &&
                      boundStepIdx > handoff.preBatchStepIdx &&
                      this.verifyParkedBatch(
                        session.sessionId,
                        handoff,
                        toolResults,
                        boundStepIdx,
                      ).ok
                    ) {
                      batchVerified = true
                      verifiedBatchEndStepIdx = boundStepIdx
                    }
                  }
                }
                const canAdvance =
                  session !== undefined &&
                  obs?.canBecomeCleanCheckpoint === true &&
                  !obs.dbUnreadable &&
                  !conv.needsRebuild &&
                  batchVerified &&
                  postCursors !== undefined &&
                  postCursors.lastStepIdx >= 0 &&
                  (attempt.parkedDelivery === undefined ||
                    attempt.hadSteerBlocks ||
                    verifiedBatchEndStepIdx !== undefined) &&
                  (!attempt.hadSteerBlocks ||
                    (attempt.steerInfo !== undefined &&
                      attempt.steerInfo.preSteerCursors !== null &&
                      attempt.steerInfo.steerBlocks.length > 0))
                let advanced = false
                if (canAdvance && session !== undefined && postCursors !== undefined) {
                  const target: TruncateSessionCursors = {
                    lastStepIdx: postCursors.lastStepIdx,
                    lastGenMetaIdx: postCursors.nextMetaIdx - 1,
                    lastExecMetaIdx: postCursors.lastExecMetaIdx,
                  }
                  const evidenceAfterStepIdx =
                    attempt.parkedDelivery !== undefined
                      ? attempt.hadSteerBlocks
                        ? attempt.steerInfo!.preSteerCursors!.lastStepIdx
                        : verifiedBatchEndStepIdx!
                      : (attempt.prePromptCursors?.lastStepIdx ?? -1)
                  const expectInput =
                    attempt.parkedDelivery === undefined ||
                    attempt.hadSteerBlocks
                  const expectedInputBlocks =
                    attempt.parkedDelivery !== undefined && attempt.hadSteerBlocks
                      ? attempt.steerInfo!.steerBlocks
                      : attempt.preBatchBlocks
                  const expectedInputText = expectInput
                    ? expectedInputBlocks
                        .filter(
                          (b): b is Extract<AcpPromptBlock, { type: 'text' }> =>
                            b.type === 'text',
                        )
                        .map((b) => b.text)
                        .join('')
                    : undefined
                  const expectedInputImages: ExpectedImageContent[] | undefined =
                    expectInput
                      ? expectedInputBlocks
                          .filter(
                            (b): b is Extract<AcpPromptBlock, { type: 'image' }> =>
                              b.type === 'image',
                          )
                          .map((b) => ({ data: b.data, mimeType: b.mimeType }))
                      : undefined
                  const controlledProof = verifyControlledTurnEvidence(
                    this.home,
                    session.sessionId,
                    {
                      afterStepIdx: evidenceAfterStepIdx,
                      endStepIdx: postCursors.lastStepIdx,
                      expectInput,
                      ...(expectedInputText !== undefined
                        ? { expectedInputText }
                        : {}),
                      ...(expectedInputImages !== undefined
                        ? { expectedInputImages }
                        : {}),
                      continuePromptText: CONTINUE_PROMPT,
                      continuations: turnRef?.continuations ?? 0,
                      expectedAnswerText: attempt.publishedAnswerText,
                    },
                  )
                  const trajRes = controlledProof.ok
                    ? computeSessionTrajectoryDigestIncremental(
                        this.home,
                        session.sessionId,
                        target,
                        session.trajectoryState,
                      )
                    : undefined
                  if (trajRes?.ok) {
                    session.trajectoryState = trajRes.state
                    const newSnapshot = this.buildPrefixSnapshot({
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
                        attempt.parkedDelivery?.handoff.callIds,
                      ),
                      ...(attempt.publishedAnswerText.trim().length > 0
                        ? {
                            pendingAnswer: {
                              text: attempt.publishedAnswerText,
                              provider,
                            },
                          }
                        : {}),
                      trajectoryDigest: trajRes.proof.digest,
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
                  // Non-clean completed answer (length, refusal, or unprovable final 15):
                  // promote any verified delivered tool group independently and force
                  // rollback/fork before next delta.
                  let nextSnapshot = attempt.preSnapshot
                  const canReuseLive =
                    attempt.parkedDelivery !== undefined &&
                    session !== undefined &&
                    session.sessionId ===
                      attempt.parkedDelivery.handoff.sessionId &&
                    !conv.needsRebuild &&
                    obs?.needsIsolation !== true &&
                    !this.isolatedSids.has(
                      attempt.parkedDelivery.handoff.sessionId,
                    )
                  const promoted =
                    attempt.parkedDelivery !== undefined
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
                  if (
                    promoted?.provenBatch &&
                    canReuseLive &&
                    promoted.verifiedSnap !== undefined
                  ) {
                    nextSnapshot = promoted.verifiedSnap
                  }
                  this.preservePreSnapshotAndClearPoisonedTool(
                    conv,
                    attempt.preSnapshot,
                    promoted?.verifiedToolAdvanced ?? false,
                    session,
                    attempt.initialSession,
                    attempt.parkedDelivery?.handoff.sessionId,
                  )
                  if (session !== undefined) {
                    session.trajectoryState = undefined
                    if (nextSnapshot !== undefined) {
                      session.knownTools.clear()
                      for (const [k, v] of Object.entries(
                        nextSnapshot.knownTools,
                      )) {
                        session.knownTools.set(k, v)
                      }
                    } else if (attempt.priorKnownTools !== undefined) {
                      session.knownTools.clear()
                      for (const [k, v] of attempt.priorKnownTools) {
                        session.knownTools.set(k, v)
                      }
                    }
                  }
                  conv.snapshot = nextSnapshot
                  conv.liveDirty = true
                }
              } else {
                // Failure or abort: restore prior snapshot & knownTools, or advance ONLY
                // over a tool batch individually proven completed in SQLite (§4).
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
                  attempt.preSnapshot,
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
                if (remainingSession !== undefined && nextSnapshot !== undefined) {
                  remainingSession.knownTools.clear()
                  for (const [k, v] of Object.entries(nextSnapshot.knownTools)) {
                    remainingSession.knownTools.set(k, v)
                  }
                } else if (
                  attempt.priorKnownTools !== undefined &&
                  remainingSession !== undefined
                ) {
                  remainingSession.knownTools.clear()
                  for (const [k, v] of attempt.priorKnownTools) {
                    remainingSession.knownTools.set(k, v)
                  }
                }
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

  private resolveEffectiveEffort(
    model: string,
    requestedEffort: Effort | undefined,
    session: LiveSession,
  ): { readonly selectable: boolean; readonly effort: Effort | undefined } {
    const catalogEfforts = this.catalog.effortsFor(model)
    const sessionEfforts =
      offeredEffortsFrom(
        findConfigOption(session.configOptions, 'thought_level'),
      ) ?? []
    const offered =
      catalogEfforts.length > 0 ? catalogEfforts : sessionEfforts
    if (!this.catalog.supportsEffortSelection(model) || offered.length === 0) {
      return {
        selectable: false,
        effort: this.catalog.fixedEffort(model) ?? session.effort,
      }
    }
    const desired = requestedEffort ?? this.host.config.defaultEffort
    return {
      selectable: true,
      effort: nearestEffort(desired, offered),
    }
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

    if (source !== 'open' && this.catalog.observe(options)) {
      this.host.onModelsChanged()
    }
  }

  private verifySessionEffectiveConfig(
    session: LiveSession,
    model: string,
    requestedEffort: Effort | undefined,
  ): Effort {
    if (session.model !== model) {
      throw new LlmError(
        `Antigravity ACP session model mismatch: expected ${model}, got ${session.model ?? 'unset'}.`,
        'INVALID_REQUEST',
        { kind: 'invalid_request', disposition: 'permanent' },
      )
    }
    const resolved = this.resolveEffectiveEffort(model, requestedEffort, session)
    if (
      resolved.selectable &&
      resolved.effort !== undefined &&
      session.effort !== resolved.effort
    ) {
      throw new LlmError(
        `Antigravity ACP session effort mismatch: expected ${resolved.effort}, got ${session.effort ?? 'unset'}.`,
        'INVALID_REQUEST',
        { kind: 'invalid_request', disposition: 'permanent' },
      )
    }
    return resolved.effort ?? this.host.config.defaultEffort
  }

  private parkedSessionMatchesConfig(
    parkedSession: LiveSession,
    handoff: ParkedHandoffState,
    requestedModel: string,
    requestedEffort: Effort | undefined,
  ): boolean {
    if (
      requestedModel !== handoff.model ||
      parkedSession.model !== requestedModel
    ) {
      return false
    }
    const effectiveEffort = this.resolveEffectiveEffort(
      requestedModel,
      requestedEffort,
      parkedSession,
    )
    if (effectiveEffort.selectable !== handoff.effortSelectable) {
      return false
    }
    if (
      effectiveEffort.selectable &&
      (effectiveEffort.effort !== handoff.effort ||
        parkedSession.effort !== effectiveEffort.effort)
    ) {
      return false
    }
    return true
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
    const resolved = this.resolveEffectiveEffort(model, requestedEffort, session)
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
    return this.verifySessionEffectiveConfig(session, model, requestedEffort)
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

  private evaluateParkedBranchValidity(
    handoff: ParkedHandoffState,
    branchState: CommittedBranchState | undefined,
  ): { readonly valid: boolean; readonly completedOnBranch: boolean } {
    if (branchState === undefined) {
      return { valid: true, completedOnBranch: false }
    }
    const allCommitted = handoff.callIds.every((id) =>
      branchState.committedToolCallIds.has(id),
    )
    const anyCommitted = handoff.callIds.some((id) =>
      branchState.committedToolCallIds.has(id),
    )
    const allCompleted = handoff.callIds.every((id) =>
      branchState.completedToolCallIds.has(id),
    )
    const anyCompleted = handoff.callIds.some((id) =>
      branchState.completedToolCallIds.has(id),
    )
    const allProjectedCalls = handoff.callIds.every((id) =>
      branchState.projectedToolCallIds.has(id),
    )
    const anyProjectedCall = handoff.callIds.some((id) =>
      branchState.projectedToolCallIds.has(id),
    )
    const allProjectedResults = handoff.callIds.every((id) =>
      branchState.projectedToolResultIds.has(id),
    )
    const anyProjectedResult = handoff.callIds.some((id) =>
      branchState.projectedToolResultIds.has(id),
    )
    const compactionChanged = handoff.compactionId !== branchState.compactionId
    const branchSwitched =
      handoff.branchLeafId !== null &&
      branchState.leafId !== handoff.branchLeafId &&
      !branchState.branchEntryIds.includes(handoff.branchLeafId)
    const completedLeftProjection =
      allCommitted &&
      allCompleted &&
      (compactionChanged || !allProjectedCalls || !allProjectedResults)
    const inheritedHalf =
      (anyCommitted && !allCommitted) ||
      (anyCompleted && !allCompleted) ||
      (anyProjectedCall && !allProjectedCalls) ||
      (anyProjectedResult && !allProjectedResults) ||
      (allCommitted &&
        !allCompleted &&
        branchState.leafId !== handoff.branchLeafId)
    const uncompletedCompacted = compactionChanged && !allCompleted
    return {
      valid: !(
        branchSwitched ||
        completedLeftProjection ||
        inheritedHalf ||
        uncompletedCompacted
      ),
      completedOnBranch: allCommitted && allCompleted,
    }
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

  private toMatchCandidate(
    snapshot: PrefixSnapshot,
    committedStrictKeys?: readonly string[],
  ): PrefixMatchCandidate {
    return {
      systemHash: snapshot.systemHash,
      prefixKeys: snapshot.prefixKeys,
      prefixModes: snapshot.prefixModes,
      ...(snapshot.confirmedOwnIndices !== undefined
        ? { confirmedOwnIndices: snapshot.confirmedOwnIndices }
        : {}),
      ...(snapshot.pendingAnswer !== undefined
        ? { pendingAnswer: snapshot.pendingAnswer }
        : {}),
      ...(snapshot.anchorEntryId !== undefined
        ? { anchorEntryId: snapshot.anchorEntryId }
        : {}),
      ...(committedStrictKeys !== undefined
        ? { committedStrictKeys }
        : snapshot.sentMessages !== undefined
          ? {
              sentStrictKeys: snapshot.sentMessages.map((m) =>
                prefixContentKey(m, this.host.config.provider, 'strict'),
              ),
            }
          : {}),
      checkpointHasHistory: snapshot.hasHistory,
    }
  }

  private buildCoveredModes(
    snapshot: PrefixSnapshot,
    priorCovered: number,
    totalCovered: number,
    parkedAssistantIdx?: number,
    sentSuffixModes?: readonly PrefixKeyMode[],
  ): PrefixKeyMode[] {
    const modes: PrefixKeyMode[] = []
    for (let i = 0; i < totalCovered; i++) {
      if (i < snapshot.prefixModes.length) {
        modes.push(snapshot.prefixModes[i]!)
      } else if (
        i === snapshot.prefixKeys.length &&
        snapshot.pendingAnswer !== undefined
      ) {
        modes.push(
          snapshot.anchorEntryId !== undefined ? 'confirmed_own' : 'live_own',
        )
      } else if (
        parkedAssistantIdx !== undefined &&
        sentSuffixModes !== undefined &&
        i >= priorCovered &&
        i < parkedAssistantIdx
      ) {
        modes.push(sentSuffixModes[i - priorCovered] ?? 'strict')
      } else if (
        parkedAssistantIdx !== undefined &&
        i === parkedAssistantIdx
      ) {
        // Newly completed parked tool-call assistant inside this turn.
        modes.push('live_own')
      } else {
        modes.push('strict')
      }
    }
    return modes
  }

  private finalizePrefixSnapshot(params: {
    readonly base?: PrefixSnapshot
    readonly acpSessionId: string
    readonly cursors: TruncateSessionCursors
    readonly systemHash?: string
    readonly prefixKeys?: readonly string[]
    readonly prefixModes?: readonly PrefixKeyMode[]
    readonly knownIds?: readonly string[]
    readonly issuedIds?: readonly string[]
    readonly confirmedOwnIndices?: ReadonlySet<number>
    readonly pendingAnswer?: { readonly text: string; readonly provider: string }
    readonly sentBranchPayloadDigest?: string
    readonly sentMessages?: readonly RequestMessage[]
    readonly anchorEntryId?: string
    readonly projectionDigest?: string
    readonly trajectoryDigest?: string
    readonly session: Pick<
      LiveSession,
      'advertisedTools' | 'hasHistory' | 'model' | 'effort'
    > & { readonly knownTools: ReadonlyMap<string, string> }
    readonly knownToolsOverride?: Readonly<Record<string, string>>
  }): PrefixSnapshot {
    const { base, session, knownToolsOverride } = params
    const systemHash = params.systemHash ?? base!.systemHash
    const prefixKeys = params.prefixKeys ?? base!.prefixKeys
    const prefixModes = params.prefixModes ?? base!.prefixModes
    const knownIds = params.knownIds ?? base!.knownIds
    const issuedIds = params.issuedIds ?? base?.issuedIds ?? []
    const confirmedOwnIndices =
      params.confirmedOwnIndices ?? base?.confirmedOwnIndices
    const pendingAnswer = params.pendingAnswer ?? base?.pendingAnswer
    const sentBranchPayloadDigest =
      params.sentBranchPayloadDigest ?? base?.sentBranchPayloadDigest
    const sentMessages = params.sentMessages ?? base?.sentMessages
    const anchorEntryId = params.anchorEntryId ?? base?.anchorEntryId
    const projectionDigest = params.projectionDigest ?? base?.projectionDigest
    const trajectoryDigest = params.trajectoryDigest ?? base?.trajectoryDigest
    return {
      acpSessionId: params.acpSessionId,
      cursors: { ...params.cursors },
      systemHash,
      prefixKeys: [...prefixKeys],
      prefixModes: [...prefixModes],
      knownIds: [...knownIds],
      issuedIds: [...issuedIds],
      ...(confirmedOwnIndices !== undefined ? { confirmedOwnIndices } : {}),
      ...(pendingAnswer !== undefined ? { pendingAnswer } : {}),
      ...(sentBranchPayloadDigest !== undefined
        ? { sentBranchPayloadDigest }
        : {}),
      ...(sentMessages !== undefined ? { sentMessages } : {}),
      ...(anchorEntryId !== undefined ? { anchorEntryId } : {}),
      ...(projectionDigest !== undefined ? { projectionDigest } : {}),
      ...(trajectoryDigest !== undefined ? { trajectoryDigest } : {}),
      advertisedTools: session.advertisedTools,
      toolsDigest: digest(session.advertisedTools),
      knownTools:
        knownToolsOverride !== undefined
          ? { ...knownToolsOverride }
          : Object.fromEntries(session.knownTools),
      hasHistory: session.hasHistory,
      ...(session.model !== undefined ? { model: session.model } : {}),
      ...(session.effort !== undefined ? { effort: session.effort } : {}),
    }
  }

  private buildPrefixSnapshot(params: {
    readonly acpSessionId: string
    readonly cursors: TruncateSessionCursors
    readonly systemHash: string
    readonly messages: readonly RequestMessage[]
    readonly coveredCount: number
    readonly modes: readonly PrefixKeyMode[]
    readonly confirmedOwnIndices?: ReadonlySet<number>
    readonly provider: string
    readonly issuedIds?: readonly string[]
    readonly pendingAnswer?: { readonly text: string; readonly provider: string }
    readonly anchorEntryId?: string
    readonly projectionDigest?: string
    readonly trajectoryDigest?: string
    readonly session: Pick<
      LiveSession,
      'advertisedTools' | 'hasHistory' | 'model' | 'effort'
    > & { readonly knownTools: ReadonlyMap<string, string> }
    readonly knownToolsOverride?: Readonly<Record<string, string>>
  }): PrefixSnapshot {
    const {
      acpSessionId,
      cursors,
      systemHash,
      messages,
      coveredCount,
      modes,
      confirmedOwnIndices,
      provider,
      issuedIds,
      pendingAnswer,
      anchorEntryId,
      projectionDigest,
      trajectoryDigest,
      session,
      knownToolsOverride,
    } = params
    const coveredSlice = messages.slice(0, coveredCount)
    const slicedModes = modes.slice(0, coveredCount)
    const knownConfirmedIndices = new Set<number>()
    for (let i = 0; i < coveredCount; i++) {
      if (
        confirmedOwnIndices?.has(i) === true ||
        slicedModes[i] === 'live_own'
      ) {
        knownConfirmedIndices.add(i)
      }
    }
    const prefixKeys = coveredSlice.map((m, i) =>
      prefixContentKey(
        m,
        provider,
        confirmedOwnIndices?.has(i) === true
          ? 'confirmed_own'
          : (slicedModes[i] ?? 'strict'),
      ),
    )
    const knownIds = coveredSlice.map((m, i) =>
      messagePrefixKey(m, i, provider, knownConfirmedIndices.has(i)),
    )
    let sentBranchPayloadDigest: string | undefined
    if (pendingAnswer !== undefined) {
      const anchorStub: RequestMessage = {
        role: 'assistant',
        source: { kind: 'model', provider: pendingAnswer.provider },
        content: [{ type: 'text', text: pendingAnswer.text }],
      }
      sentBranchPayloadDigest = computeBranchPayloadDigest(
        coveredSlice,
        anchorStub,
        provider,
        knownConfirmedIndices,
      )
    }
    return this.finalizePrefixSnapshot({
      acpSessionId,
      cursors,
      systemHash,
      prefixKeys,
      prefixModes: slicedModes,
      knownIds,
      ...(issuedIds !== undefined ? { issuedIds } : {}),
      confirmedOwnIndices,
      pendingAnswer,
      sentBranchPayloadDigest,
      sentMessages: coveredSlice,
      anchorEntryId,
      projectionDigest,
      trajectoryDigest,
      session,
      knownToolsOverride,
    })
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
    if (
      conv.poisonedSignature ||
      preDeliverCursors === null ||
      handoff.unprovenPriorBatch ||
      this.poisonedSids.has(handoffSid) ||
      resolveSessionDbPath(this.home, handoffSid).kind !== 'ok'
    ) {
      return { provenBatch: false, verifiedToolAdvanced: false }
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
    if (!proof.ok) {
      return { provenBatch: false, verifiedToolAdvanced: false }
    }
    const verifiedSnap = this.buildPrefixSnapshot({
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
        handoff.callIds,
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

  private verifyParkedBatch(
    sessionId: string,
    handoff: ParkedHandoffState,
    toolResults: readonly Extract<RequestMessage, { role: 'tool' }>[],
    toStepIdx?: number,
  ) {
    const expectedCalls: ExpectedToolCallProof[] = handoff.calls.map(
      (c, idx) => {
        const tr = toolResults[idx]!
        const resultText = textOf(tr.content)
        const resultImages: ExpectedImageContent[] = tr.content
          .filter(
            (b): b is Extract<ContentBlock, { type: 'image' }> =>
              b.type === 'image',
          )
          .map((b) => ({ data: b.data, mimeType: b.mimeType }))
        return {
          name: c.wireName ?? c.name,
          argumentsJson: JSON.stringify(c.wireArguments ?? c.arguments),
          isError: tr.isError === true,
          expectedResultText: resultText,
          expectedResultImages: resultImages,
        }
      },
    )
    const fromStepIdx = Math.max(0, handoff.preBatchStepIdx + 1)
    const joinedText = handoff.sentBlocks
      .filter(
        (b): b is Extract<AcpPromptBlock, { type: 'text' }> =>
          b.type === 'text',
      )
      .map((b) => b.text)
      .join('')
    const leadingImages: ExpectedImageContent[] = handoff.sentBlocks
      .filter(
        (b): b is Extract<AcpPromptBlock, { type: 'image' }> =>
          b.type === 'image',
      )
      .map((b) => ({ data: b.data, mimeType: b.mimeType }))
    return verifyToolBatchInTrajectory(this.home, sessionId, {
      fromStepIdx,
      ...(toStepIdx !== undefined ? { toStepIdx } : {}),
      ...(joinedText.length > 0 ? { expectedLeadingInputTexts: [joinedText] } : {}),
      ...(leadingImages.length > 0
        ? { expectedLeadingInputImages: leadingImages }
        : {}),
      expectedCalls,
    })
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
        readonly ok: true
        readonly batchCursors: TruncateSessionCursors
        readonly trajectoryDigest: string
        readonly coveredCount: number
        readonly knownTools: Readonly<Record<string, string>>
      }
    | { readonly ok: false } {
    const invalidateVerifiedBase = () => {
      if (ctx.liveSession !== undefined) {
        ctx.liveSession.trajectoryState = undefined
      }
      if (ctx.conv?.verifiedToolSnapshot?.acpSessionId === sessionId) {
        ctx.conv.verifiedToolSnapshot = undefined
        this.recomputeCheckpointedAcpIds()
      }
    }
    if (handoff.unprovenPriorBatch) {
      return { ok: false }
    }
    const preSnap = handoff.preToolSnapshot
    const hasNonEmptyBase = preSnap.cursors.lastStepIdx >= 0
    if (hasNonEmptyBase && preSnap.trajectoryDigest === undefined) {
      invalidateVerifiedBase()
      return { ok: false }
    }

    let baseInvalidated = false
    const ownedResult = this.withExclusiveSessionOwnership(
      sessionId,
      (holdsActiveProcClaim) => {
        let batchCursors: TruncateSessionCursors
        let knownTools: Readonly<Record<string, string>>
        if (ctx.hadSteerBlocks) {
          const preSteerCursors = ctx.steerInfo?.preSteerCursors
          if (
            preSteerCursors === undefined ||
            preSteerCursors === null ||
            preSteerCursors.lastStepIdx <= handoff.preBatchStepIdx
          ) {
            return { ok: false } as const
          }
          const preSteerProof = this.verifyParkedBatch(
            sessionId,
            handoff,
            toolResults,
            preSteerCursors.lastStepIdx,
          )
          if (!preSteerProof.ok) {
            return { ok: false } as const
          }
          batchCursors = {
            lastStepIdx: preSteerProof.batchEndStepIdx,
            lastGenMetaIdx: preSteerCursors.nextMetaIdx - 1,
            lastExecMetaIdx: preSteerCursors.lastExecMetaIdx,
          }
          knownTools = Object.fromEntries(
            ctx.preSteerKnownTools ?? handoff.knownTools,
          )
        } else {
          const rollbackCursors = resolveStepRollbackCursors(
            this.home,
            sessionId,
            ctx.preDeliverCursors,
          )
          const boundStepIdx =
            rollbackCursors !== null
              ? rollbackCursors.lastStepIdx
              : ctx.preDeliverCursors.lastStepIdx > handoff.preBatchStepIdx
                ? ctx.preDeliverCursors.lastStepIdx
                : undefined
          if (boundStepIdx === undefined) {
            return { ok: false } as const
          }
          const batchProof = this.verifyParkedBatch(
            sessionId,
            handoff,
            toolResults,
            boundStepIdx,
          )
          if (!batchProof.ok) {
            return { ok: false } as const
          }
          batchCursors = {
            lastStepIdx: batchProof.batchEndStepIdx,
            lastGenMetaIdx: ctx.preDeliverCursors.nextMetaIdx - 1,
            lastExecMetaIdx: ctx.preDeliverCursors.lastExecMetaIdx,
          }
          knownTools = Object.fromEntries(handoff.knownTools)
        }

        if (
          hasNonEmptyBase &&
          (batchCursors.lastStepIdx < preSnap.cursors.lastStepIdx ||
            batchCursors.lastGenMetaIdx < preSnap.cursors.lastGenMetaIdx ||
            batchCursors.lastExecMetaIdx < preSnap.cursors.lastExecMetaIdx)
        ) {
          baseInvalidated = true
          return { ok: false } as const
        }

        const existingSidecar = readSessionToolsSidecar(this.home, sessionId)
        if (
          existingSidecar !== undefined &&
          digest(existingSidecar) !== preSnap.toolsDigest
        ) {
          baseInvalidated = true
          return { ok: false } as const
        }

        const canReuseLiveState =
          holdsActiveProcClaim &&
          ctx.liveSession !== undefined &&
          ctx.liveSession.sessionId === sessionId &&
          !this.isolatedSids.has(sessionId)
        const baseState =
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

        let extendedDigest: string
        if (baseState !== undefined) {
          const trajRes = computeSessionTrajectoryDigestIncremental(
            this.home,
            sessionId,
            batchCursors,
            baseState,
          )
          if (!trajRes.ok) {
            return { ok: false } as const
          }
          ctx.liveSession!.trajectoryState = trajRes.state
          extendedDigest = trajRes.proof.digest
        } else if (hasNonEmptyBase) {
          const checks = computeSessionTrajectoryDigests(
            this.home,
            sessionId,
            [preSnap.cursors, batchCursors],
            [preSnap.trajectoryDigest, undefined],
          )
          if (!checks[0]?.ok) {
            baseInvalidated = true
            return { ok: false } as const
          }
          if (!checks[1]?.ok) {
            return { ok: false } as const
          }
          extendedDigest = checks[1].proof.digest
          if (canReuseLiveState) {
            const stateRes = computeSessionTrajectoryDigestIncremental(
              this.home,
              sessionId,
              batchCursors,
              undefined,
            )
            ctx.liveSession!.trajectoryState = stateRes.ok
              ? stateRes.state
              : undefined
          }
        } else {
          const trajRes = computeSessionTrajectoryDigestIncremental(
            this.home,
            sessionId,
            batchCursors,
            undefined,
          )
          if (!trajRes.ok) {
            return { ok: false } as const
          }
          if (canReuseLiveState) {
            ctx.liveSession!.trajectoryState = trajRes.state
          }
          extendedDigest = trajRes.proof.digest
        }

        return {
          ok: true,
          batchCursors,
          trajectoryDigest: extendedDigest,
          coveredCount: ctx.batchCoveredCount,
          knownTools,
        } as const
      },
    )

    if (ownedResult === undefined) {
      invalidateVerifiedBase()
      return { ok: false }
    }
    if (!ownedResult.ok) {
      if (baseInvalidated) {
        invalidateVerifiedBase()
      } else if (ctx.liveSession !== undefined) {
        ctx.liveSession.trajectoryState = undefined
      }
      return { ok: false }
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
    const hasImageBlock = (blocks: readonly AcpPromptBlock[]) =>
      blocks.some((b) => b.type === 'image')
    const hasSendablePromptContent = (blocks: readonly AcpPromptBlock[]) =>
      blocks.some(
        (b) =>
          b.type === 'image' ||
          (b.type === 'text' && b.text.trim().length > 0),
      )

    // Fast path: verify and short-circuit live delta BEFORE projecting branch/checkpoint candidates.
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

    let cachedLiveFastMatch: MatchedPrefixOnly | undefined
    if (liveFastEligible) {
      const liveSnap = conv.snapshot!
      const liveMatch = matchPrefixOnly(
        { systemHash, messages: split.messages, provider },
        this.toMatchCandidate(liveSnap, branchState?.projectedStrictKeys),
      )
      if (liveMatch !== undefined) {
        cachedLiveFastMatch = liveMatch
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
            this.assertSendableBlocks([])
          }
          if (supportsImages || !hasImageBlock(blocks)) {
            const session = conv.session!
            const toolDelta = consumeToolDelta(session, tools)
            if (toolDelta.length > 0) {
              blocks.unshift({ type: 'text', text: `${toolDelta}\n\n` })
            }
            this.host.log.warn(
              `recovery: path=live_delta covered=${liveMatch.coveredCount} tail=${liveMatch.tail.length} kind=${liveMatch.tailKind}`,
            )
            return {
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
            }
          }
        }
      }
    }

    type RecoveryCandidate = {
      readonly kind:
        | 'live_fast'
        | 'live_rollback'
        | 'dormant_resume'
        | 'dormant_rollback'
        | 'clean_checkpoint'
        | 'branch_checkpoint'
        | 'recovery_ref'
        | 'verified_tool_snapshot'
      readonly rank: 0 | 1 | 2 | 3
      readonly expectedCoveredCount: number
      readonly systemHash: string
      readonly acpSessionId: string
      readonly cursors: TruncateSessionCursors
      readonly getMatchCandidate: () => PrefixMatchCandidate | undefined
      readonly snapshotSource:
        | PrefixSnapshot
        | SessionCheckpoint
        | SessionRecoveryRef
      readonly trajectoryDigest?: string
      readonly requiresDurableProof: boolean
      readonly advertisedTools?: readonly BridgeTool[]
      readonly toolsDigest?: string
      readonly knownTools: Readonly<Record<string, string>> | undefined
      readonly model?: string
      readonly effort?: Effort
      readonly hasHistory: boolean
      readonly metaFloorIdx: number | null
      readonly precomputedMatch?: MatchedPrefixOnly
    }

    const rawCandidates: RecoveryCandidate[] = []
    if (!ephemeral) {
      const seenCheckpointKeys = new Set<string>()
      const addCheckpointCandidate = (
        cp: SessionCheckpoint | SessionRecoveryRef,
        kind: 'clean_checkpoint' | 'branch_checkpoint' | 'recovery_ref',
        inMemCleanSnapshot?: PrefixSnapshot,
      ) => {
        if (this.poisonedSids.has(cp.acpSessionId)) {
          return
        }
        const dedupKey = checkpointDedupKey(cp, cp.anchorEntryId ?? '')
        if (seenCheckpointKeys.has(dedupKey)) return
        seenCheckpointKeys.add(dedupKey)
        const useCleanSnap =
          inMemCleanSnapshot !== undefined &&
          inMemCleanSnapshot.acpSessionId === cp.acpSessionId &&
          inMemCleanSnapshot.cursors.lastStepIdx === cp.lastStepIdx &&
          inMemCleanSnapshot.cursors.lastGenMetaIdx === cp.lastGenMetaIdx &&
          inMemCleanSnapshot.cursors.lastExecMetaIdx === cp.lastExecMetaIdx
        const inMemDigest =
          cp.trajectoryDigest ??
          (useCleanSnap ? inMemCleanSnapshot.trajectoryDigest : undefined)
        const advertisedTools =
          'advertisedTools' in cp ? cp.advertisedTools : undefined
        const expectedCoveredCount = useCleanSnap
          ? inMemCleanSnapshot.prefixKeys.length +
            (inMemCleanSnapshot.pendingAnswer !== undefined ? 1 : 0)
          : cp.knownIds.length + (kind !== 'recovery_ref' ? 1 : 0)
        rawCandidates.push({
          kind,
          rank: 3,
          expectedCoveredCount,
          systemHash: useCleanSnap ? inMemCleanSnapshot.systemHash : cp.systemHash,
          acpSessionId: cp.acpSessionId,
          cursors: {
            lastStepIdx: cp.lastStepIdx,
            lastGenMetaIdx: cp.lastGenMetaIdx,
            lastExecMetaIdx: cp.lastExecMetaIdx,
          },
          getMatchCandidate: () => {
            if (useCleanSnap) {
              return this.toMatchCandidate(
                inMemCleanSnapshot,
                branchState?.projectedStrictKeys,
              )
            }
            const confirmedOwnIndices = new Set<number>()
            if (kind !== 'recovery_ref') {
              for (let i = 0; i < cp.knownIds.length; i++) {
                if (
                  cp.knownIds[i]?.startsWith('own-assistant:') &&
                  i < split.messages.length &&
                  isOwnProviderAssistant(split.messages[i]!, provider)
                ) {
                  confirmedOwnIndices.add(i)
                }
              }
            }
            return {
              systemHash: cp.systemHash,
              checkpointKnownIds: cp.knownIds,
              confirmedOwnIndices,
              requireAdjacentAssistant: kind !== 'recovery_ref',
              ...(cp.projectionDigest !== undefined
                ? { projectionDigest: cp.projectionDigest }
                : {}),
              ...(cp.anchorEntryId !== undefined
                ? { anchorEntryId: cp.anchorEntryId }
                : {}),
              ...(cp.toolsDigest !== undefined
                ? { toolsDigest: cp.toolsDigest }
                : advertisedTools !== undefined
                  ? { toolsDigest: digest(advertisedTools) }
                  : {}),
              ...(cp.knownTools !== undefined
                ? { knownTools: cp.knownTools }
                : {}),
              ...(branchState?.projectedStrictKeys !== undefined
                ? { committedStrictKeys: branchState.projectedStrictKeys }
                : {}),
              checkpointHasHistory: cp.hasHistory,
            }
          },
          snapshotSource: useCleanSnap ? inMemCleanSnapshot : cp,
          ...(inMemDigest !== undefined ? { trajectoryDigest: inMemDigest } : {}),
          requiresDurableProof: inMemDigest === undefined,
          advertisedTools,
          toolsDigest: cp.toolsDigest,
          knownTools: useCleanSnap ? inMemCleanSnapshot.knownTools : cp.knownTools,
          model: cp.model,
          effort: cp.effort,
          hasHistory: cp.hasHistory,
          metaFloorIdx: cp.lastGenMetaIdx + 1,
        })
      }

      if (
        conv.session !== undefined &&
        conv.session.process === proc &&
        conv.session.process.alive &&
        !conv.needsRebuild &&
        conv.snapshot !== undefined &&
        !excludedSids.has(conv.session.sessionId) &&
        !this.isolatedSids.has(conv.session.sessionId)
      ) {
        const snap = conv.snapshot
        const isLiveFast = !conv.liveDirty
        const rank: 0 | 2 | 3 = isLiveFast
          ? 0
          : this.canTruncateInPlace(conv, snap.acpSessionId)
            ? 2
            : 3
        rawCandidates.push({
          kind: isLiveFast ? 'live_fast' : 'live_rollback',
          rank,
          expectedCoveredCount:
            snap.prefixKeys.length + (snap.pendingAnswer !== undefined ? 1 : 0),
          systemHash: snap.systemHash,
          acpSessionId: snap.acpSessionId,
          cursors: snap.cursors,
          getMatchCandidate: () =>
            this.toMatchCandidate(snap, branchState?.projectedStrictKeys),
          snapshotSource: snap,
          ...(snap.trajectoryDigest !== undefined
            ? { trajectoryDigest: snap.trajectoryDigest }
            : {}),
          requiresDurableProof: false,
          advertisedTools: snap.advertisedTools,
          toolsDigest: snap.toolsDigest,
          knownTools: snap.knownTools,
          model: snap.model,
          effort: snap.effort,
          hasHistory: snap.hasHistory,
          metaFloorIdx: conv.session.metaFloorIdx,
          ...(isLiveFast && cachedLiveFastMatch !== undefined
            ? { precomputedMatch: cachedLiveFastMatch }
            : {}),
        })
      }

      const resumable = this.resumableSessions.get(key)
      if (
        resumable !== undefined &&
        !conv.needsRebuild &&
        !excludedSids.has(resumable.snapshot.acpSessionId) &&
        !this.isolatedSids.has(resumable.snapshot.acpSessionId)
      ) {
        const snap = resumable.snapshot
        const isDirect = !resumable.dirty
        const rank: 1 | 2 | 3 = isDirect
          ? 1
          : this.canTruncateInPlace(conv, snap.acpSessionId)
            ? 2
            : 3
        rawCandidates.push({
          kind: isDirect ? 'dormant_resume' : 'dormant_rollback',
          rank,
          expectedCoveredCount:
            snap.prefixKeys.length + (snap.pendingAnswer !== undefined ? 1 : 0),
          systemHash: snap.systemHash,
          acpSessionId: snap.acpSessionId,
          cursors: snap.cursors,
          getMatchCandidate: () =>
            this.toMatchCandidate(snap, branchState?.projectedStrictKeys),
          snapshotSource: snap,
          ...(snap.trajectoryDigest !== undefined
            ? { trajectoryDigest: snap.trajectoryDigest }
            : {}),
          requiresDurableProof: false,
          advertisedTools: snap.advertisedTools,
          toolsDigest: snap.toolsDigest,
          knownTools: snap.knownTools,
          model: snap.model,
          effort: snap.effort,
          hasHistory: snap.hasHistory,
          metaFloorIdx: resumable.metaFloorIdx,
        })
      }

      if (branchState !== undefined) {
        for (const cp of branchState.candidates) {
          addCheckpointCandidate(cp, 'branch_checkpoint')
        }
        for (const ref of branchState.recoveryRefs ?? []) {
          addCheckpointCandidate(ref, 'recovery_ref')
        }
      }
      if (!conv.poisonedSignature && conv.lastCleanCheckpoint !== undefined) {
        addCheckpointCandidate(
          conv.lastCleanCheckpoint,
          'clean_checkpoint',
          conv.lastCleanSnapshot,
        )
      }
      if (
        !conv.poisonedSignature &&
        conv.verifiedToolSnapshot !== undefined &&
        !this.poisonedSids.has(conv.verifiedToolSnapshot.acpSessionId) &&
        !excludedSids.has(conv.verifiedToolSnapshot.acpSessionId)
      ) {
        const toolSnap = conv.verifiedToolSnapshot
        if (
          toolSnap.cursors.lastStepIdx >= 0 &&
          toolSnap.prefixKeys.length > 0 &&
          toolSnap.sentMessages !== undefined &&
          toolSnap.sentMessages.length === toolSnap.prefixKeys.length &&
          toolSnap.trajectoryDigest !== undefined
        ) {
          rawCandidates.push({
            kind: 'verified_tool_snapshot',
            rank: 3,
            expectedCoveredCount: toolSnap.prefixKeys.length,
            systemHash: toolSnap.systemHash,
            acpSessionId: toolSnap.acpSessionId,
            cursors: toolSnap.cursors,
            getMatchCandidate: () => {
              const strictKeys = toolSnap.sentMessages!.map((m) =>
                prefixContentKey(m, provider, 'strict'),
              )
              const branchStrictKeys = branchState?.projectedStrictKeys
              const branchStrictMatches =
                branchStrictKeys === undefined ||
                (branchStrictKeys.length >= strictKeys.length &&
                  strictKeys.every((k, idx) => branchStrictKeys[idx] === k))
              if (!branchStrictMatches) return undefined
              return {
                systemHash: toolSnap.systemHash,
                prefixKeys: strictKeys,
                prefixModes: strictKeys.map(() => 'strict' as const),
                checkpointHasHistory: toolSnap.hasHistory,
              }
            },
            snapshotSource: toolSnap,
            trajectoryDigest: toolSnap.trajectoryDigest,
            requiresDurableProof: false,
            advertisedTools: toolSnap.advertisedTools,
            toolsDigest: toolSnap.toolsDigest,
            knownTools: toolSnap.knownTools,
            model: toolSnap.model,
            effort: toolSnap.effort,
            hasHistory: toolSnap.hasHistory,
            metaFloorIdx: toolSnap.cursors.lastGenMetaIdx + 1,
          })
        }
      }
    }

    // Order by exact known coverage and rank before matching so we only match
    // and verify candidates lazily until the highest-priority valid source wins.
    rawCandidates.sort((a, b) => {
      if (b.expectedCoveredCount !== a.expectedCoveredCount) {
        return b.expectedCoveredCount - a.expectedCoveredCount
      }
      return a.rank - b.rank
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
            this.assertSendableBlocks([])
          }
          if (!supportsImages && hasImageBlock(blocks)) {
            hadBlockedByImage = true
            continue
          }
          attemptedSendable = true
          const session = conv.session!
          const toolDelta = consumeToolDelta(session, tools)
          if (toolDelta.length > 0) {
            blocks.unshift({ type: 'text', text: `${toolDelta}\n\n` })
          }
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
          eliminations.push(`${cand.acpSessionId}:invalid_negative_cursor`)
          continue
        }
      }

      // On-demand verification of DB, ownership, sidecar, and trajectory/v1 proof.
      if (resolveSessionDbPath(this.home, cand.acpSessionId).kind !== 'ok') {
        eliminations.push(`${cand.acpSessionId}:db_missing_or_invalid`)
        failedSourceSids.add(cand.acpSessionId)
        continue
      }
      if (this.isSessionBlockedForReuse(conv, cand.acpSessionId)) {
        eliminations.push(`${cand.acpSessionId}:ownership_blocked`)
        failedSourceSids.add(cand.acpSessionId)
        continue
      }
      const advertisedTools =
        cand.kind === 'verified_tool_snapshot'
          ? readSessionToolsSidecar(this.home, cand.acpSessionId)
          : (cand.advertisedTools ??
            readSessionToolsSidecar(this.home, cand.acpSessionId))
      if (advertisedTools === undefined) {
        eliminations.push(`${cand.acpSessionId}:sidecar_missing`)
        continue
      }
      const actualToolsDigest = digest(advertisedTools)
      if (
        cand.toolsDigest !== undefined &&
        actualToolsDigest !== cand.toolsDigest
      ) {
        eliminations.push(`${cand.acpSessionId}:tools_digest_mismatch`)
        continue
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
        // On fallback for the same source SID, batch remaining compatible
        // candidates into a single ordered SQLite snapshot scan.
        const batchIndices: number[] = [candIdx]
        const batchTargets: TruncateSessionCursors[] = [cand.cursors]
        const batchExpected: (string | undefined)[] = [expectedDigest]
        for (let j = candIdx + 1; j < rawCandidates.length; j++) {
          const other = rawCandidates[j]!
          if (other.acpSessionId !== cand.acpSessionId) continue
          if (trajResultsByCandIdx.has(j)) continue
          if (
            other.systemHash !== systemHash ||
            other.expectedCoveredCount > split.messages.length ||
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
        if (cand.trajectoryDigest !== undefined && provenKnownTools !== undefined) {
          const traj = verifyTrajectoryForCandidate(cand.trajectoryDigest)
          if (!traj.ok) {
            eliminations.push(`${cand.acpSessionId}:trajectory_${traj.reason}`)
            continue
          }
        } else if (cand.requiresDurableProof) {
          const trajStruct = verifyTrajectoryForCandidate(undefined)
          if (!trajStruct.ok) {
            eliminations.push(
              `${cand.acpSessionId}:v1_trajectory_${trajStruct.reason}`,
            )
            continue
          }
          durableProofReq = this.buildDurableTurnProofRequest(
            split.messages.slice(0, cand.match.coveredCount),
            cand.cursors.lastStepIdx,
            cand.hasHistory,
            provider,
          )
          if (durableProofReq === undefined) {
            eliminations.push(`${cand.acpSessionId}:v1_unprovable_multi_turn`)
            continue
          }
          const durable = verifyDurableTurnProof(
            this.home,
            cand.acpSessionId,
            durableProofReq,
          )
          if (!durable.ok) {
            eliminations.push(`${cand.acpSessionId}:v1_proof_${durable.reason}`)
            continue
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
              eliminations.push(`${cand.acpSessionId}:v1_known_tools_mismatch`)
              continue
            }
          } else {
            provenKnownTools = expectedKnownTools
          }
          verifiedTrajectoryDigest = trajStruct.proof.digest
        } else {
          eliminations.push(`${cand.acpSessionId}:missing_trajectory_digest`)
          continue
        }
      } else if (provenKnownTools === undefined) {
        eliminations.push(`${cand.acpSessionId}:missing_known_tools`)
        continue
      }

      if (cand.kind === 'dormant_resume' || cand.kind === 'live_fast') {
        const currentCursors = readSessionCursors(this.home, cand.acpSessionId)
        if (
          currentCursors === null ||
          currentCursors.lastStepIdx !== cand.cursors.lastStepIdx ||
          currentCursors.nextMetaIdx - 1 !== cand.cursors.lastGenMetaIdx ||
          currentCursors.lastExecMetaIdx !== cand.cursors.lastExecMetaIdx
        ) {
          eliminations.push(`${cand.acpSessionId}:dormant_dirty_cursors`)
          continue
        }
      }

      const projectedBlocks = projectMatchedTail(cand.match)
      if (!hasSendablePromptContent(projectedBlocks)) {
        this.assertSendableBlocks([])
      }
      if (!supportsImages && hasImageBlock(projectedBlocks)) {
        hadBlockedByImage = true
        continue
      }
      attemptedSendable = true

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
            open: async (ctx) => {
              if (isFork) {
                return this.forkTruncateAndResume(
                  activeProc,
                  cand.acpSessionId,
                  cand.cursors,
                  cand.trajectoryDigest,
                  durableProofReq,
                  ctx,
                  forkState,
                  assertValid,
                )
              }
              if (isInPlaceRollback) {
                if (!this.canTruncateInPlace(conv, cand.acpSessionId)) {
                  throw new SessionBlockedError(cand.acpSessionId)
                }
                assertValid()
                const { cwd, mcpServers, _meta, listener } = ctx
                this.claimSession(activeProc, cand.acpSessionId)
                if (
                  !truncateSessionDb(
                    this.home,
                    cand.acpSessionId,
                    cand.cursors,
                    cand.trajectoryDigest,
                  )
                ) {
                  this.releaseClaimedSession(activeProc, cand.acpSessionId)
                  throw new Error(
                    `Failed to truncate session DB ${cand.acpSessionId} for rollback`,
                  )
                }
                assertValid()
                try {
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
                    error instanceof JsonRpcRemoteError ||
                    activeProc.hasExited
                  ) {
                    this.releaseClaimedSession(activeProc, cand.acpSessionId)
                  }
                  throw error
                }
              }
              // dormant_resume
              return this.openClaimed(
                activeProc,
                cand.acpSessionId,
                'resume',
                () =>
                  activeProc.resumeSession(
                    {
                      sessionId: cand.acpSessionId,
                      cwd: ctx.cwd,
                      mcpServers: ctx.mcpServers,
                      ...(ctx._meta !== undefined ? { _meta: ctx._meta } : {}),
                    },
                    ctx.listener,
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
            blocks: projectedBlocks,
          }
          const installedSnapshot = this.buildInstalledSnapshot(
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
          const toolDelta = consumeToolDelta(openedSession, tools)
          if (toolDelta.length > 0) {
            blocks.unshift({ type: 'text', text: `${toolDelta}\n\n` })
          }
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
            await this.cleanupUninstalledSession(
              conv,
              key,
              installedNewSession,
              {
                removeUnprotectedArtifacts:
                  isFork &&
                  !sameSessionName(
                    installedNewSession.sessionId,
                    cand.acpSessionId,
                  ),
              },
            )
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
            resolveSessionDbPath(
              this.home,
              preservedLive.snapshot.acpSessionId,
            ).kind === 'ok' &&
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
      } finally {
        this.pendingSessionSlots.delete(key)
      }
    }

    // No candidate succeeded -> full opening replay on session/new (if sendable).
    if (hadBlockedByImage && !attemptedSendable) {
      this.assertSendableBlocks([{ type: 'image', data: '', mimeType: 'image/png' }])
    }
    const fullMatch = matchPrefixAndProjectTail(
      { systemHash, messages: split.messages, provider },
      { systemHash, prefixKeys: [] },
    )!
    this.assertSendableBlocks(fullMatch.blocks)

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
    const emptySnapshot = this.buildPrefixSnapshot({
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
          : rawCandidates.length > 0
            ? 'projection_changed'
            : 'initial_open'
    this.host.log.warn(
      `recovery: path=fresh_new reason=${fullReplayReason} covered=0 tail=${fullMatch.tail.length} kind=${fullMatch.tailKind} eliminated=[${formatEliminatedSummary(eliminations)}]`,
    )
    return {
      session,
      blocks: fullMatch.blocks,
      snapshot: emptySnapshot,
      match: fullMatch,
      usedDelta: false,
    }
  }

  private buildInstalledSnapshot(
    session: LiveSession,
    cand: {
      readonly cursors: TruncateSessionCursors
      readonly systemHash?: string
      readonly snapshotSource:
        | PrefixSnapshot
        | SessionCheckpoint
        | SessionRecoveryRef
      readonly match: PrefixMatchResult
    },
    systemHash: string,
    trajectoryDigest: string | undefined,
    messages: readonly RequestMessage[],
    provider: string,
    forceStrict = false,
  ): PrefixSnapshot {
    const src = cand.snapshotSource
    if ('prefixKeys' in src && !forceStrict) {
      return this.finalizePrefixSnapshot({
        base: src,
        acpSessionId: session.sessionId,
        cursors: cand.cursors,
        trajectoryDigest,
        session,
      })
    }
    const isRecoveryRef = forceStrict || 'coveredCount' in src
    // SessionCheckpoint / SessionRecoveryRef / strict verifiedToolSnapshot restored:
    // build normalized PrefixSnapshot covering [0 .. coveredCount - 1].
    const coveredCount = cand.match.coveredCount
    const confirmedOwnIndices = new Set<number>()
    if (!isRecoveryRef) {
      for (let i = 0; i < src.knownIds.length; i++) {
        if (
          src.knownIds[i]?.startsWith('own-assistant:') &&
          i < messages.length &&
          isOwnProviderAssistant(messages[i]!, provider)
        ) {
          confirmedOwnIndices.add(i)
        }
      }
      if (
        coveredCount > src.knownIds.length &&
        src.knownIds.length < messages.length &&
        isOwnProviderAssistant(messages[src.knownIds.length]!, provider)
      ) {
        confirmedOwnIndices.add(src.knownIds.length)
      }
    }
    const anchorEntryId = 'anchorEntryId' in src ? src.anchorEntryId : undefined
    const projectionDigest =
      'projectionDigest' in src ? src.projectionDigest : undefined
    const prefixModes: PrefixKeyMode[] = messages
      .slice(0, coveredCount)
      .map((_, i) =>
        confirmedOwnIndices.has(i)
          ? anchorEntryId !== undefined
            ? 'confirmed_own'
            : 'live_own'
          : 'strict',
      )
    return this.buildPrefixSnapshot({
      acpSessionId: session.sessionId,
      cursors: cand.cursors,
      systemHash,
      messages,
      coveredCount,
      modes: prefixModes,
      confirmedOwnIndices,
      provider,
      issuedIds: 'coveredCount' in src ? [] : [...(src.issuedIds ?? [])],
      ...(!isRecoveryRef && anchorEntryId !== undefined
        ? { anchorEntryId }
        : {}),
      ...(!isRecoveryRef && projectionDigest !== undefined
        ? { projectionDigest }
        : {}),
      ...(trajectoryDigest !== undefined ? { trajectoryDigest } : {}),
      session,
    })
  }

  private buildDurableTurnProofRequest(
    coveredSlice: readonly RequestMessage[],
    endStepIdx: number,
    hasHistory: boolean,
    provider = this.host.config.provider,
  ): DurableTurnProofRequest | undefined {
    if (coveredSlice.length < 2) return undefined
    const segments: DurableTurnSegmentProof[] = []
    let idx = 0
    while (idx < coveredSlice.length) {
      const inputStart = idx
      while (
        idx < coveredSlice.length &&
        (coveredSlice[idx]!.role === 'user' ||
          coveredSlice[idx]!.role === 'system')
      ) {
        idx++
      }
      const inputs = coveredSlice.slice(inputStart, idx)
      if (inputs.length === 0 || idx >= coveredSlice.length) {
        return undefined
      }
      if (hasHistory && inputStart > 0) {
        return undefined
      }

      const expectedToolCalls: ExpectedToolCallProof[] = []
      let answerMsg: Extract<RequestMessage, { role: 'assistant' }> | undefined
      while (idx < coveredSlice.length) {
        const msg = coveredSlice[idx]!
        if (
          msg.role !== 'assistant' ||
          !isOwnProviderAssistant(msg, provider)
        ) {
          return undefined
        }
        if (msg.content.some((b) => b.type === 'image')) {
          return undefined
        }
        const calls = msg.content.filter(
          (b): b is Extract<ContentBlock, { type: 'tool-call' }> =>
            b.type === 'tool-call',
        )
        if (calls.length === 0) {
          answerMsg = msg
          idx++
          break
        }
        idx++
        for (const call of calls) {
          const tr = coveredSlice[idx]
          if (
            tr === undefined ||
            tr.role !== 'tool' ||
            tr.toolCallId !== call.id
          ) {
            return undefined
          }
          idx++
          const resultText = textOf(tr.content)
          const resultImages: ExpectedImageContent[] = tr.content
            .filter(
              (b): b is Extract<ContentBlock, { type: 'image' }> =>
                b.type === 'image',
            )
            .map((b) => ({ data: b.data, mimeType: b.mimeType }))
          expectedToolCalls.push({
            name: call.name,
            argumentsJson: call.arguments,
            isError: tr.isError === true,
            expectedResultText: resultText,
            expectedResultImages: resultImages,
          })
        }
      }
      if (answerMsg === undefined) return undefined

      const useReplay =
        hasHistory && inputStart === 0 && idx === coveredSlice.length
      if (hasHistory && !useReplay) {
        return undefined
      }
      const inputBlocks = useReplay
        ? replayPrompt(
            splitTrailingInput(inputs).history,
            splitTrailingInput(inputs).input,
          )
        : inputPrompt(inputs)
      const joinedInputText = inputBlocks
        .filter(
          (b): b is Extract<AcpPromptBlock, { type: 'text' }> =>
            b.type === 'text',
        )
        .map((b) => b.text)
        .join('')
      const inputImages: ExpectedImageContent[] = inputBlocks
        .filter(
          (b): b is Extract<AcpPromptBlock, { type: 'image' }> =>
            b.type === 'image',
        )
        .map((b) => ({ data: b.data, mimeType: b.mimeType }))
      if (joinedInputText.length === 0 && inputImages.length === 0) {
        return undefined
      }

      const answerText = textOf(answerMsg.content).trim()
      if (idx < coveredSlice.length && answerText.length === 0) {
        return undefined
      }
      segments.push({
        ...(joinedInputText.length > 0
          ? { expectedInputTexts: [joinedInputText] }
          : {}),
        ...(inputImages.length > 0 ? { expectedInputImages: inputImages } : {}),
        ...(answerText.length > 0
          ? { expectedAnswerText: answerText }
          : { requireNonEmptyAnswerText: true }),
        ...(expectedToolCalls.length > 0 ? { expectedToolCalls } : {}),
      })
    }

    if (segments.length === 0) return undefined
    if (segments.length === 1) {
      return {
        afterStepIdx: -1,
        endStepIdx,
        ...segments[0]!,
      }
    }
    return {
      afterStepIdx: -1,
      endStepIdx,
      segments,
    }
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
      this.isolatedSids.has(targetSid) ||
      this.poisonedSids.has(targetSid) ||
      this.checkpointedAcpIds.has(targetSid) ||
      this.publishedCheckpointAcpIds.has(targetSid)
    ) {
      return false
    }
    for (const other of this.conversations.values()) {
      if (other === conv) continue
      if (
        other.session?.sessionId === targetSid ||
        other.lastCleanCheckpoint?.acpSessionId === targetSid ||
        other.snapshot?.acpSessionId === targetSid ||
        other.verifiedToolSnapshot?.acpSessionId === targetSid ||
        other.parkedHandoff?.sessionId === targetSid
      ) {
        return false
      }
    }
    for (const [resKey, res] of this.resumableSessions.entries()) {
      if (resKey !== conv.key && res.snapshot.acpSessionId === targetSid) {
        return false
      }
    }
    for (const state of this.branchStates.values()) {
      for (const staged of state.candidates) {
        if (staged.acpSessionId === targetSid) return false
      }
      for (const ref of state.recoveryRefs ?? []) {
        if (ref.acpSessionId === targetSid) return false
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
    try {
      await this.claimCreatedSession(proc, forked.sessionId)
    } catch (error) {
      proc.detachListener(forked.sessionId)
      throw error
    }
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
    )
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
            this.host.onModelsChanged()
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
        try {
          await this.claimCreatedSession(proc, created.sessionId)
        } catch (error) {
          proc.detachListener(created.sessionId)
          throw error
        }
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
      if (this.lifecycle !== 'active') {
        throw new LlmError('Antigravity ACP runtime is disposed.', 'PROVIDER_ERROR')
      }
      if (this.host.config.requireDoorstop) {
        assertDoorstopAligned(binary)
      }
      const version = await readVersion(binary, this.host.runCommand)
      if (this.lifecycle !== 'active') {
        throw new LlmError('Antigravity ACP runtime is disposed.', 'PROVIDER_ERROR')
      }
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
        if (this.lifecycle !== 'active') {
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
    const release = await this.capacityMutex.acquire('capacity')
    try {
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
    const now = this.monotonicNow()
    const dt = Math.min(120_000, Math.max(0, now - this.lastSweepAtMs))
    this.lastSweepAtMs = now
    const ttl = this.host.config.idleSessionTtlMs
    for (const conv of [...this.conversations.values()]) {
      if (conv.inUse || conv.turn?.isActive || conv.parkedHandoff !== undefined) {
        conv.idleMs = 0
        continue
      }
      conv.idleMs += dt
      if (conv.idleMs < ttl) continue
      const release = await this.mutex.acquire(conv.key)
      try {
        if (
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
    if (
      !blocks.some(
        (b) =>
          b.type === 'image' ||
          (b.type === 'text' && b.text.trim().length > 0),
      )
    ) {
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

  private dropResumableSession(key: string, force = false): void {
    const existing = this.resumableSessions.get(key)
    if (existing === undefined) return
    this.resumableSessions.delete(key)
    const sid = existing.snapshot.acpSessionId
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

  private clearResumableSessions(force = false): void {
    const sids = [...this.resumableSessions.values()].map(
      (entry) => entry.snapshot.acpSessionId,
    )
    this.resumableSessions.clear()
    for (const sid of sids) {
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
    this.resumableSessions.clear()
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
