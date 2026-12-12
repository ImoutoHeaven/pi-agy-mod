import { asEffort, type Effort } from './config.ts'
import { PROJECTION_DIGEST_RE, type PrefixKeyMode } from './history.ts'
import { isValidBridgeTools, type BridgeTool } from './mcp-bridge.ts'
import type { RequestMessage } from './protocol.ts'
import type { TruncateSessionCursors } from './session-sqlite.ts'
import { isRecord } from './util.ts'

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

export function mergeIssuedIds(
  base: readonly string[] | undefined,
  added: readonly string[] | undefined,
): string[] {
  return [...new Set([...(base ?? []), ...(added ?? [])])]
}

export function confirmedOwnWithPending(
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
