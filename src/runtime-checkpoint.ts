import { asEffort, type Effort } from './config.ts'
import type { BridgeTool } from './mcp-bridge.ts'
import type { TruncateSessionCursors } from './session-sqlite.ts'
import { TRAJECTORY_DIGEST_RE } from './trajectory-proof.ts'
import { isRecord } from './util.ts'

/** Indivisible outbound wire prefix snapshot for live, dormant, rollback, and checkpoint recovery. */
export interface PrefixSnapshot {
  readonly acpSessionId: string
  readonly cursors: TruncateSessionCursors
  readonly systemHash: string
  readonly wirePrefixKeys: readonly string[]
  readonly pendingAnswer?: { readonly text: string; readonly provider: string }
  readonly batchToolCallIds?: readonly string[]
  readonly compactionId?: string
  readonly anchorEntryId?: string
  readonly trajectoryDigest?: string
  readonly advertisedTools: readonly BridgeTool[]
  readonly toolsDigest: string
  readonly knownTools: Readonly<Record<string, string>>
  readonly hasHistory: boolean
  readonly model?: string
  readonly effort?: Effort
}

/** Serializable v2 checkpoint captured at a clean settled turn for cached fork, revert, and resume. */
export interface SessionCheckpoint {
  readonly version: 2
  readonly acpSessionId: string
  readonly lastStepIdx: number
  readonly lastGenMetaIdx: number
  readonly lastExecMetaIdx: number
  readonly anchorEntryId: string
  readonly systemHash: string
  readonly wirePrefixKeys: readonly string[]
  readonly toolsDigest: string
  readonly knownTools: Readonly<Record<string, string>>
  readonly trajectoryDigest: string
  readonly hasHistory: boolean
  readonly model?: string
  readonly effort?: Effort
}

/** Serializable v2 recovery reference pointing to a verified complete tool boundary. */
export interface SessionRecoveryRef {
  readonly version: 2
  readonly piSessionId: string
  readonly acpSessionId: string
  readonly lastStepIdx: number
  readonly lastGenMetaIdx: number
  readonly lastExecMetaIdx: number
  readonly compactionId?: string
  readonly anchorEntryId: string
  readonly batchToolCallIds: readonly string[]
  readonly systemHash: string
  readonly wirePrefixKeys: readonly string[]
  readonly toolsDigest: string
  readonly knownTools: Readonly<Record<string, string>>
  readonly trajectoryDigest: string
  readonly hasHistory: boolean
  readonly model?: string
  readonly effort?: Effort
}

const CHECKPOINT_V2_KEYS = new Set([
  'version',
  'acpSessionId',
  'lastStepIdx',
  'lastGenMetaIdx',
  'lastExecMetaIdx',
  'anchorEntryId',
  'systemHash',
  'wirePrefixKeys',
  'toolsDigest',
  'knownTools',
  'trajectoryDigest',
  'hasHistory',
  'model',
  'effort',
])

const RECOVERY_REF_V2_KEYS = new Set([
  'version',
  'piSessionId',
  'acpSessionId',
  'lastStepIdx',
  'lastGenMetaIdx',
  'lastExecMetaIdx',
  'compactionId',
  'anchorEntryId',
  'batchToolCallIds',
  'systemHash',
  'wirePrefixKeys',
  'toolsDigest',
  'knownTools',
  'trajectoryDigest',
  'hasHistory',
  'model',
  'effort',
])

function isPlainRecord(value: unknown): value is Record<string, unknown> {
  if (!isRecord(value)) return false
  const proto = Object.getPrototypeOf(value)
  return proto === Object.prototype || proto === null
}

function isNonEmptyString(value: unknown): value is string {
  return typeof value === 'string' && value.length > 0
}

function parseBaseV2(
  raw: unknown,
  allowedKeys: ReadonlySet<string>,
  minWirePrefixKeys: number,
): SessionCheckpoint | undefined {
  if (!isPlainRecord(raw) || raw.version !== 2) return undefined
  for (const key of Object.keys(raw)) {
    if (!allowedKeys.has(key)) return undefined
  }
  if (
    !isNonEmptyString(raw.acpSessionId) ||
    !isNonEmptyString(raw.anchorEntryId) ||
    !isNonEmptyString(raw.systemHash) ||
    !isNonEmptyString(raw.toolsDigest)
  ) {
    return undefined
  }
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
  if (
    !Array.isArray(raw.wirePrefixKeys) ||
    raw.wirePrefixKeys.length < minWirePrefixKeys
  ) {
    return undefined
  }
  const wirePrefixKeys: string[] = []
  for (const key of raw.wirePrefixKeys) {
    if (!isNonEmptyString(key)) return undefined
    wirePrefixKeys.push(key)
  }
  if (!isPlainRecord(raw.knownTools)) return undefined
  const checkedKnownTools: [string, string][] = []
  for (const [k, v] of Object.entries(raw.knownTools)) {
    if (k.length === 0 || !isNonEmptyString(v)) return undefined
    checkedKnownTools.push([k, v])
  }
  if (
    typeof raw.trajectoryDigest !== 'string' ||
    !TRAJECTORY_DIGEST_RE.test(raw.trajectoryDigest)
  ) {
    return undefined
  }
  if (typeof raw.hasHistory !== 'boolean') return undefined
  let model: string | undefined
  if (raw.model !== undefined) {
    if (!isNonEmptyString(raw.model)) return undefined
    model = raw.model
  }
  let effort: Effort | undefined
  if (raw.effort !== undefined) {
    if (typeof raw.effort !== 'string') return undefined
    effort = asEffort(raw.effort)
    if (effort === undefined) return undefined
  }
  return {
    version: 2,
    acpSessionId: raw.acpSessionId,
    lastStepIdx: raw.lastStepIdx,
    lastGenMetaIdx: raw.lastGenMetaIdx,
    lastExecMetaIdx: raw.lastExecMetaIdx,
    anchorEntryId: raw.anchorEntryId,
    systemHash: raw.systemHash,
    wirePrefixKeys,
    toolsDigest: raw.toolsDigest,
    knownTools: Object.fromEntries(checkedKnownTools),
    trajectoryDigest: raw.trajectoryDigest,
    hasHistory: raw.hasHistory,
    ...(model !== undefined ? { model } : {}),
    ...(effort !== undefined ? { effort } : {}),
  }
}

/** Validate an untrusted persisted v2 `pi-agy-checkpoint` payload; returns `undefined` when invalid. */
export function parseSessionCheckpoint(
  raw: unknown,
): SessionCheckpoint | undefined {
  return parseBaseV2(raw, CHECKPOINT_V2_KEYS, 1)
}

/** Validate an untrusted persisted v2 `pi-agy-recovery-ref` payload; returns `undefined` when invalid. */
export function parseSessionRecoveryRef(
  raw: unknown,
): SessionRecoveryRef | undefined {
  const base = parseBaseV2(raw, RECOVERY_REF_V2_KEYS, 2)
  if (base === undefined) return undefined
  const record = raw as Record<string, unknown>
  if (!isNonEmptyString(record.piSessionId)) return undefined
  let compactionId: string | undefined
  if (record.compactionId !== undefined) {
    if (!isNonEmptyString(record.compactionId)) return undefined
    compactionId = record.compactionId
  }
  if (
    !Array.isArray(record.batchToolCallIds) ||
    record.batchToolCallIds.length === 0
  ) {
    return undefined
  }
  const seenIds = new Set<string>()
  for (const id of record.batchToolCallIds) {
    if (!isNonEmptyString(id) || seenIds.has(id)) return undefined
    seenIds.add(id)
  }
  return {
    ...base,
    piSessionId: record.piSessionId,
    ...(compactionId !== undefined ? { compactionId } : {}),
    batchToolCallIds: [...(record.batchToolCallIds as string[])],
  }
}
