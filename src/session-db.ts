/**
 * SQLite session database access for read-only telemetry and hidden upstream
 * error classification, protobuf context-window decoding, offline forked DB
 * truncation (`truncateSessionDb`) for checkpoint-backed fork/revert/resume,
 * stale artifact pruning (`pruneStaleSessionArtifacts`), and scoped cleanup.
 * @module pi-agy-acp/session-db
 */

import { DatabaseSync } from 'node:sqlite'
import { resolveSessionDbPath } from './session-artifacts.ts'
export {
  MAX_TOOLS_SIDECAR_BYTES,
  claimLiveSession,
  hasAnyLiveSessionOwner,
  isSessionLiveInOtherOwner,
  pruneDeadLiveMarkers,
  pruneStaleSessionArtifacts,
  readSessionToolsSidecar,
  releaseLiveSession,
  removeArtifacts,
  removeSessionArtifacts,
  resolveSessionDbPath,
  touchSessionDb,
  writeSessionToolsSidecar,
  type ResolvedSessionDb,
} from './session-artifacts.ts'
import {
  appendSanitizedErrorParts,
  classifyStepErrorPayload,
  failureSpecificityRank,
  sanitizeMalformedEcho,
  type ClassifiedFailure,
} from './failure-classify.ts'
export {
  classifyFailure,
  classifyStepErrorPayload,
  failureSpecificityRank,
  formatSafeFailureDiagnostic,
  parseDurationSeconds,
  type ClassifiedFailure,
  type FailureClassifyInput,
} from './failure-classify.ts'
export type { FailureKind } from './protocol.ts'
import {
  DEFAULT_MAX_STEP_PAYLOAD_BYTES,
  DEFAULT_MAX_STEP_ROWS,
  EMPTY_BYTES,
  MAX_SEGMENT_TOTAL_BYTES,
  asBytes,
  asInt,
  forEachBoundedSegmentStep,
  has1529StepsColumns,
  hasProofTables,
  presentTables,
  readCursorsInTx,
  resolveConsistentExecutionId,
  rowExistsAtIdx,
  stepsColumns,
  withReadSnapshot,
  withReadSnapshotAt,
  type SessionCursors,
  type TruncateSessionCursors,
} from './session-sqlite.ts'
export type { SessionCursors, TruncateSessionCursors } from './session-sqlite.ts'
import {
  TRAJECTORY_DIGEST_RE,
  computeDigestsInTx,
  isToolCallPlannerStep,
  isValidTrajectoryTarget,
} from './session-proof.ts'
export {
  TRAJECTORY_DIGEST_RE,
  TRAJECTORY_DIGEST_VERSION,
  computeSessionTrajectoryDigestIncremental,
  computeSessionTrajectoryDigests,
  verifyControlledTurnEvidence,
  verifyDurableTurnProof,
  verifyToolBatchWindow,
  type ControlledTurnEvidenceRequest,
  type DurableProofResult,
  type DurableTurnProofRequest,
  type DurableTurnSegmentProof,
  type ExpectedImageContent,
  type ExpectedToolCallProof,
  type ToolBatchWindowRequest,
  type ToolBatchWindowResult,
  type ToolProofSegment,
  type TrajectoryDigestProof,
  type TrajectoryIncrementalResult,
  type TrajectoryIncrementalState,
  type TrajectoryTarget,
  type TrajectoryVerifyResult,
  type VerifiedToolStep,
} from './session-proof.ts'
import {
  SAFE_PLANNER_STOP_REASONS,
  STEP_STATUS,
  STEP_TYPE,
  STOP_REASON,
  decodeErrorDetails,
  decodeErrorMessageParts,
  decodePlannerResponse,
  extractVerifiedToolStep,
  unwrapStepPayload,
} from './trajectory-proof.ts'

const MAX_VARINT_SHIFT = 63n
const DEFAULT_MAX_META_ROWS = 64

/** Context window telemetry decoded from `gen_metadata.data`. */
export interface ContextWindowMetadata {
  maxContextTokens?: number
  estimatedTokensUsed?: number
}

/** Options for one merged `readSessionTurnData` query. */
export interface ReadSessionTurnDataOptions {
  metaFloorIdx: number | null
  turnMetaFloorIdx?: number | null
  lastStepIdx?: number | null
  checkStepsError?: boolean
  ifChangedSince?: string
  maxMetaRows?: number
}

/** Segment-level SQLite observation state returned by `readSessionTurnData`. */
export type SegmentState =
  | 'no_new_steps'
  | 'error'
  | 'incomplete'
  | 'complete'
  | 'missing_tables'
  | 'truncated_or_undecodable'

/** Summary of the last inference-relevant step observed in a prompt segment. */
export interface SegmentStepSummary {
  readonly idx: number
  readonly stepType: number
  readonly status: number
  readonly stopReason?: number
}

/** Telemetry and optional hidden API error observed from one session DB read. */
export interface SessionTurnData {
  unchanged?: boolean
  stamp: string
  maxContextTokens?: number
  estimatedTokensUsed?: number
  hiddenError?: ClassifiedFailure
  segmentState?: SegmentState
  cursors?: SessionCursors
  hasNewSteps?: boolean
  reachedModel?: boolean
  lastSignificantStep?: SegmentStepSummary
}

function readVarint(
  buf: Uint8Array,
  start: number,
): { value: bigint; next: number } | undefined {
  let value = 0n
  let shift = 0n
  let pos = start
  while (pos < buf.length && shift <= MAX_VARINT_SHIFT) {
    const byte = buf[pos++] as number
    value |= BigInt(byte & 0x7f) << shift
    if ((byte & 0x80) === 0) return { value, next: pos }
    shift += 7n
  }
  return undefined
}

function skipField(
  buf: Uint8Array,
  pos: number,
  wireType: number,
): number | undefined {
  if (wireType === 0) return readVarint(buf, pos)?.next
  if (wireType === 1) return pos + 8 <= buf.length ? pos + 8 : undefined
  if (wireType === 2) {
    const len = readVarint(buf, pos)
    if (len === undefined) return undefined
    const byteLen = Number(len.value)
    if (!Number.isSafeInteger(byteLen) || byteLen < 0) return undefined
    const end = len.next + byteLen
    return end <= buf.length ? end : undefined
  }
  if (wireType === 5) return pos + 4 <= buf.length ? pos + 4 : undefined
  return undefined
}

function scanMessage<T>(
  buf: Uint8Array,
  targetField: number,
  expectedWireType: 0 | 2,
  onMatch: (payload: Uint8Array, varint: bigint) => T | undefined,
): T | undefined {
  let pos = 0
  let result: T | undefined
  while (pos < buf.length) {
    const tag = readVarint(buf, pos)
    if (tag === undefined) break
    pos = tag.next
    const fieldNumber = Number(tag.value >> 3n)
    const wireType = Number(tag.value & 7n)
    if (fieldNumber <= 0) break
    if (fieldNumber === targetField && wireType === expectedWireType) {
      if (wireType === 0) {
        const val = readVarint(buf, pos)
        if (val === undefined) break
        pos = val.next
        const matched = onMatch(EMPTY_BYTES, val.value)
        if (matched !== undefined) result = matched
        continue
      }
      const len = readVarint(buf, pos)
      if (len === undefined) break
      const byteLen = Number(len.value)
      if (!Number.isSafeInteger(byteLen) || byteLen < 0) break
      const end = len.next + byteLen
      if (end > buf.length) break
      const matched = onMatch(buf.subarray(len.next, end), 0n)
      if (matched !== undefined) result = matched
      pos = end
      continue
    }
    const next = skipField(buf, pos, wireType)
    if (next === undefined) break
    pos = next
  }
  return result
}

function decodeCtxWindow(
  ctxWindow: Uint8Array,
): ContextWindowMetadata | undefined {
  let maxContextTokens: number | undefined
  let estimatedTokensUsed: number | undefined
  let pos = 0
  while (pos < ctxWindow.length) {
    const tag = readVarint(ctxWindow, pos)
    if (tag === undefined) break
    pos = tag.next
    const fieldNumber = Number(tag.value >> 3n)
    const wireType = Number(tag.value & 7n)
    if (fieldNumber <= 0) break
    if (wireType === 0 && (fieldNumber === 1 || fieldNumber === 4)) {
      const val = readVarint(ctxWindow, pos)
      if (val === undefined) break
      pos = val.next
      const num = Number(val.value)
      if (val.value > 0n && Number.isSafeInteger(num)) {
        if (fieldNumber === 1) estimatedTokensUsed = num
        else maxContextTokens = num
      }
      continue
    }
    const next = skipField(ctxWindow, pos, wireType)
    if (next === undefined) break
    pos = next
  }
  if (maxContextTokens === undefined && estimatedTokensUsed === undefined)
    return undefined
  return {
    ...(maxContextTokens !== undefined ? { maxContextTokens } : {}),
    ...(estimatedTokensUsed !== undefined ? { estimatedTokensUsed } : {}),
  }
}

/**
 * Decode context window telemetry from `gen_metadata.data` along protobuf wire path
 * `1 (chatModel) -> 9 (chatStart) -> 10 (ctxWindow) -> {1: estimated_tokens_used, 4: max_context_tokens}`.
 * @param blob - raw protobuf bytes from `gen_metadata.data`.
 * @returns positive token counts, or `undefined` when absent or malformed.
 */
export function extractContextWindowMetadata(
  blob: Uint8Array,
): ContextWindowMetadata | undefined {
  if (!(blob instanceof Uint8Array) || blob.length === 0) return undefined
  return scanMessage(blob, 1, 2, (chatModel) =>
    scanMessage(chatModel, 9, 2, (chatStart) =>
      scanMessage(chatStart, 10, 2, (ctxWindow) => decodeCtxWindow(ctxWindow)),
    ),
  )
}



export function readSessionCursors(
  home: string,
  sessionId: string,
): SessionCursors | null {
  return withReadSnapshot(
    home,
    sessionId,
    (kind) =>
      kind === 'missing'
        ? { nextMetaIdx: 0, lastStepIdx: -1, lastExecMetaIdx: -1 }
        : null,
    () => null,
    (db, _stamp, tables) => readCursorsInTx(db, tables),
  )
}


/**
 * Resolve exact inclusive truncation cursors for rolling back a failed
 * post-tool-delivery inference step while preserving verified completed
 * (`status=3` DONE) tool steps up to the first non-tool or incomplete step
 * after `baseline.lastStepIdx`.
 */
export function resolveStepRollbackCursors(
  home: string,
  sessionId: string,
  baseline: SessionCursors,
): TruncateSessionCursors | null {
  if (
    !Number.isSafeInteger(baseline.lastStepIdx) ||
    baseline.lastStepIdx < -1 ||
    !Number.isSafeInteger(baseline.nextMetaIdx) ||
    baseline.nextMetaIdx < 0 ||
    !Number.isSafeInteger(baseline.lastExecMetaIdx) ||
    baseline.lastExecMetaIdx < -1
  ) {
    return null
  }
  return withReadSnapshot(
    home,
    sessionId,
    () => null,
    () => null,
    (db, _stamp, tables) => {
      if (!tables.has('steps') || !has1529StepsColumns(stepsColumns(db))) {
        return null
      }
      const baseGenIdx = baseline.nextMetaIdx - 1
      if (
        !rowExistsAtIdx(db, 'steps', baseline.lastStepIdx) ||
        (baseGenIdx >= 0 && !rowExistsAtIdx(db, 'gen_metadata', baseGenIdx)) ||
        (baseline.lastExecMetaIdx >= 0 &&
          !rowExistsAtIdx(db, 'executor_metadata', baseline.lastExecMetaIdx))
      ) {
        return null
      }
      let lastStepIdx = baseline.lastStepIdx
      const scan = forEachBoundedSegmentStep(
        db,
        baseline.lastStepIdx + 1,
        undefined,
        (row) => {
          if (
            row.stepType !== STEP_TYPE.GENERIC &&
            row.stepType !== STEP_TYPE.MCP_TOOL
          ) {
            return false
          }
          const verified = extractVerifiedToolStep(row)
          if (verified === null) return false
          lastStepIdx = row.idx
          return true
        },
      )
      if (!scan.ok) {
        return {
          lastStepIdx: baseline.lastStepIdx,
          lastGenMetaIdx: baseGenIdx,
          lastExecMetaIdx: baseline.lastExecMetaIdx,
        }
      }
      return {
        lastStepIdx,
        lastGenMetaIdx: baseGenIdx,
        lastExecMetaIdx: baseline.lastExecMetaIdx,
      }
    },
  )
}

/**
 * Truncate an offline, closed session's SQLite database back to the inclusive
 * cursor bounds of a checkpoint inside `BEGIN IMMEDIATE`. Validates expected
 * `1.5.29` tables, target cursors, metadata references, optional trajectory
 * digest, and post-delete boundary state before `COMMIT`; any failure rolls
 * back cleanly. Performs a best-effort `PRAGMA wal_checkpoint(TRUNCATE)`.
 */
export function truncateSessionDb(
  home: string,
  sessionId: string,
  cursors: TruncateSessionCursors,
  expectedTrajectoryDigest?: string,
): boolean {
  if (!isValidTrajectoryTarget(cursors)) {
    return false
  }
  if (
    expectedTrajectoryDigest !== undefined &&
    !TRAJECTORY_DIGEST_RE.test(expectedTrajectoryDigest)
  ) {
    return false
  }
  const resolved = resolveSessionDbPath(home, sessionId)
  if (resolved.kind !== 'ok') return false
  let db: DatabaseSync | undefined
  let inTx = false
  try {
    db = new DatabaseSync(resolved.dbPath, { timeout: 5_000 })
    db.exec('BEGIN IMMEDIATE')
    inTx = true
    const tables = presentTables(db)
    const verifyRes = computeDigestsInTx(
      db,
      tables,
      [
        {
          lastStepIdx: cursors.lastStepIdx,
          lastGenMetaIdx: cursors.lastGenMetaIdx,
          lastExecMetaIdx: cursors.lastExecMetaIdx,
        },
      ],
      expectedTrajectoryDigest !== undefined
        ? [expectedTrajectoryDigest]
        : undefined,
    )[0]!
    if (!verifyRes.ok) {
      db.exec('ROLLBACK')
      inTx = false
      return false
    }

    db.prepare('DELETE FROM steps WHERE idx > ?').run(cursors.lastStepIdx)
    db.prepare('DELETE FROM gen_metadata WHERE idx > ?').run(
      cursors.lastGenMetaIdx,
    )
    db.prepare('DELETE FROM executor_metadata WHERE idx > ?').run(
      cursors.lastExecMetaIdx,
    )

    const postCursors = readCursorsInTx(db, tables)
    if (
      postCursors === null ||
      postCursors.lastStepIdx !== cursors.lastStepIdx ||
      postCursors.nextMetaIdx - 1 !== cursors.lastGenMetaIdx ||
      postCursors.lastExecMetaIdx !== cursors.lastExecMetaIdx
    ) {
      db.exec('ROLLBACK')
      inTx = false
      return false
    }

    const postVerify = computeDigestsInTx(
      db,
      tables,
      [
        {
          lastStepIdx: cursors.lastStepIdx,
          lastGenMetaIdx: cursors.lastGenMetaIdx,
          lastExecMetaIdx: cursors.lastExecMetaIdx,
        },
      ],
      [verifyRes.proof.digest],
    )[0]!
    if (!postVerify.ok) {
      db.exec('ROLLBACK')
      inTx = false
      return false
    }

    db.exec('COMMIT')
    inTx = false
    try {
      // Best-effort WAL compaction; a transient `busy: 1` from a read-only
      // summarystore reconciler is harmless once COMMIT has succeeded.
      db.prepare('PRAGMA wal_checkpoint(TRUNCATE)').get()
    } catch {
      // Non-fatal.
    }
    return true
  } catch {
    if (inTx && db !== undefined) {
      try {
        db.exec('ROLLBACK')
      } catch {
        // Ignore rollback failure on closed/errored DB.
      }
    }
    return false
  } finally {
    db?.close()
  }
}

function validMetaFloor(value: number | null | undefined): number | null {
  return typeof value === 'number' && Number.isSafeInteger(value) && value >= 0
    ? value
    : null
}

function extractStepErrorInfo(
  errorDetailsBytes: Uint8Array | null,
  payloadBytes: Uint8Array,
  rowStatus: number,
): { text: string; hasMalformedEcho: boolean } {
  const parts: string[] = []
  let hasMalformedEcho = false
  if (errorDetailsBytes !== null && errorDetailsBytes.byteLength > 0) {
    const colErr = decodeErrorDetails(errorDetailsBytes)
    if (colErr !== null && appendSanitizedErrorParts(parts, colErr.parts)) {
      hasMalformedEcho = true
    }
  }
  const unwrapped = unwrapStepPayload(
    STEP_TYPE.ERROR_MESSAGE,
    payloadBytes,
    rowStatus,
  )
  if (unwrapped !== null) {
    if (unwrapped.outerErrorBytes && unwrapped.outerErrorBytes.byteLength > 0) {
      const outerErr = decodeErrorDetails(unwrapped.outerErrorBytes)
      if (outerErr !== null && appendSanitizedErrorParts(parts, outerErr.parts)) {
        hasMalformedEcho = true
      }
    }
    if (unwrapped.innerBytes.byteLength > 0) {
      const msgParts = decodeErrorMessageParts(unwrapped.innerBytes)
      if (msgParts !== null && appendSanitizedErrorParts(parts, msgParts)) {
        hasMalformedEcho = true
      }
    }
  }
  if (parts.length > 0 || hasMalformedEcho) {
    return { text: parts.join(' | '), hasMalformedEcho }
  }
  // Fallback for synthetic plain-text/JSON error payloads so errors fail closed.
  const fallback = sanitizeMalformedEcho(
    Buffer.from(payloadBytes).toString('utf8'),
  )
  return {
    text: fallback.sanitized,
    hasMalformedEcho: fallback.hasMalformedEcho,
  }
}

/**
 * Read bounded context-window metadata and coherent bounded segment step
 * outcome/errors from one session's SQLite database in a single read-only
 * `BEGIN` snapshot. Skips opening SQLite completely when `ifChangedSince`
 * matches the current file stamp. Strictly fail-closed: any SQLite error
 * returns `undefined`.
 */
export function readSessionTurnData(
  home: string,
  sessionId: string,
  options: ReadSessionTurnDataOptions,
): SessionTurnData | undefined {
  const resolved = resolveSessionDbPath(home, sessionId)
  if (resolved.kind !== 'ok') return undefined
  if (
    options.ifChangedSince !== undefined &&
    options.ifChangedSince === resolved.stamp
  ) {
    return { unchanged: true, stamp: resolved.stamp }
  }

  const metaFloor = validMetaFloor(options.metaFloorIdx)
  const turnFloor = validMetaFloor(options.turnMetaFloorIdx)
  const stepCursor =
    typeof options.lastStepIdx === 'number' &&
    Number.isSafeInteger(options.lastStepIdx) &&
    options.lastStepIdx >= -1
      ? options.lastStepIdx
      : null
  const limit =
    options.maxMetaRows === undefined
      ? DEFAULT_MAX_META_ROWS
      : Number.isSafeInteger(options.maxMetaRows) && options.maxMetaRows > 0
        ? options.maxMetaRows
        : 0

  const needMax = metaFloor !== null && limit > 0
  const needEst = turnFloor !== null && limit > 0
  const needSteps = options.checkStepsError === true && stepCursor !== null
  if (!needMax && !needEst && !needSteps) {
    return { stamp: resolved.stamp }
  }

  return withReadSnapshotAt(
    resolved.dbPath,
    resolved.stamp,
    () => undefined,
    (db, stamp, tables) => {
    const cursors = readCursorsInTx(db, tables) ?? undefined

    let maxContextTokens: number | undefined
    let estimatedTokensUsed: number | undefined
    if ((needMax || needEst) && tables.has('gen_metadata')) {
      const minFloor =
        needMax && needEst
          ? Math.min(metaFloor, turnFloor)
          : needMax
            ? metaFloor
            : (turnFloor as number)
      const stmt = db.prepare(
        'SELECT idx, data FROM gen_metadata WHERE idx >= ? ORDER BY idx DESC LIMIT ?',
      )
      for (const row of stmt.iterate(minFloor, limit) as Iterable<{
        idx?: unknown
        data?: unknown
      }>) {
        if (typeof row.idx !== 'number' || !(row.data instanceof Uint8Array))
          continue
        const wantMaxHere =
          needMax && maxContextTokens === undefined && row.idx >= metaFloor
        const wantEstHere =
          needEst &&
          estimatedTokensUsed === undefined &&
          row.idx >= (turnFloor as number)
        if (!wantMaxHere && !wantEstHere) break
        const meta = extractContextWindowMetadata(row.data)
        if (meta === undefined) continue
        if (wantMaxHere && meta.maxContextTokens !== undefined)
          maxContextTokens = meta.maxContextTokens
        if (wantEstHere && meta.estimatedTokensUsed !== undefined)
          estimatedTokensUsed = meta.estimatedTokensUsed
        if (
          (!needMax || maxContextTokens !== undefined) &&
          (!needEst || estimatedTokensUsed !== undefined)
        ) {
          break
        }
      }
    }

    let hiddenError: ClassifiedFailure | undefined
    let segmentState: SegmentState | undefined
    let hasNewSteps: boolean | undefined
    let reachedModel: boolean | undefined
    let lastSignificantStep: SegmentStepSummary | undefined

    if (needSteps) {
      if (!hasProofTables(db, tables)) {
        segmentState = 'missing_tables'
        hasNewSteps = false
        reachedModel = false
      } else if (
        cursors === undefined ||
        (stepCursor >= 0 && cursors.lastStepIdx < stepCursor) ||
        (metaFloor !== null && metaFloor > 0 && cursors.nextMetaIdx < metaFloor)
      ) {
        segmentState = 'truncated_or_undecodable'
        hasNewSteps = false
        reachedModel = false
      } else {
        const stmt = db.prepare(
          'SELECT idx, step_type, status, length(CAST(metadata AS BLOB)) AS meta_len, substr(CAST(metadata AS BLOB), 1, ?) AS metadata, length(CAST(error_details AS BLOB)) AS err_len, substr(CAST(error_details AS BLOB), 1, ?) AS error_details, length(CAST(step_payload AS BLOB)) AS payload_len, CASE WHEN step_type IN (15, 17) THEN substr(CAST(step_payload AS BLOB), 1, ?) ELSE NULL END AS step_payload FROM steps WHERE idx > ? ORDER BY idx ASC LIMIT ?',
        )
        const iter = stmt.iterate(
          DEFAULT_MAX_STEP_PAYLOAD_BYTES,
          DEFAULT_MAX_STEP_PAYLOAD_BYTES,
          DEFAULT_MAX_STEP_PAYLOAD_BYTES,
          stepCursor,
          DEFAULT_MAX_STEP_ROWS + 1,
        ) as Iterable<Record<string, unknown>>

        let rowCount = 0
        let totalBytes = 0
        let seenModel = false
        let rowLimitExceeded = false
        let latestPlannerTruncatedOrUndecodable = false
        let sawInputSinceError = false
        let lastSignificant:
          | {
              kind: 'error'
              idx: number
              stepType: number
              status: number
              stopReason?: number
              structuredMalformedToolCall?: boolean
              hasMalformedEcho?: boolean
              errorText: string
              executionId?: string
              executionIdValid: boolean
              reachedModelAtStep: boolean
            }
          | {
              kind: 'planner_done'
              idx: number
              status: number
              stopReason: number
            }
          | undefined
        let lastIncompletePlanner: SegmentStepSummary | undefined

        for (const r of iter) {
          rowCount++
          if (rowCount > DEFAULT_MAX_STEP_ROWS) {
            rowLimitExceeded = true
            break
          }
          const idx = asInt(r.idx)
          const stepType = asInt(r.step_type)
          const status = asInt(r.status)
          const metaLen = asInt(r.meta_len) ?? 0
          const errLen = asInt(r.err_len) ?? 0
          const payloadLen = asInt(r.payload_len) ?? 0
          if (
            idx === undefined ||
            stepType === undefined ||
            status === undefined
          ) {
            latestPlannerTruncatedOrUndecodable = true
            break
          }
          const isPayloadLoaded =
            stepType === STEP_TYPE.PLANNER_RESPONSE ||
            stepType === STEP_TYPE.ERROR_MESSAGE
          totalBytes +=
            Math.min(metaLen, DEFAULT_MAX_STEP_PAYLOAD_BYTES) +
            Math.min(errLen, DEFAULT_MAX_STEP_PAYLOAD_BYTES) +
            (isPayloadLoaded
              ? Math.min(payloadLen, DEFAULT_MAX_STEP_PAYLOAD_BYTES)
              : 0)
          if (totalBytes > MAX_SEGMENT_TOTAL_BYTES) {
            rowLimitExceeded = true
            break
          }

          const metadataBytes = asBytes(r.metadata)
          const errorDetailsBytes = asBytes(r.error_details)
          const payloadBytes = asBytes(r.step_payload) ?? EMPTY_BYTES
          const metaTruncated = metaLen > DEFAULT_MAX_STEP_PAYLOAD_BYTES
          const payloadTruncated =
            isPayloadLoaded && payloadLen > DEFAULT_MAX_STEP_PAYLOAD_BYTES
          const rowTruncated =
            metaTruncated ||
            errLen > DEFAULT_MAX_STEP_PAYLOAD_BYTES ||
            payloadTruncated

          if (
            stepType === STEP_TYPE.USER_INPUT ||
            stepType === STEP_TYPE.SYSTEM_MESSAGE
          ) {
            if (lastSignificant?.kind === 'error') {
              sawInputSinceError = true
            }
            continue
          }

          if (stepType === STEP_TYPE.ERROR_MESSAGE) {
            const unwrapped =
              !rowTruncated && payloadBytes.byteLength > 0
                ? unwrapStepPayload(stepType, payloadBytes, status)
                : null
            const execRes = !rowTruncated
              ? resolveConsistentExecutionId(
                  metadataBytes,
                  unwrapped?.outerMetadataBytes,
                )
              : ({ ok: false } as const)
            const errInfo = extractStepErrorInfo(
              errorDetailsBytes,
              payloadBytes,
              status,
            )
            if (
              lastSignificant?.kind === 'error' &&
              lastSignificant.structuredMalformedToolCall === true &&
              !sawInputSinceError &&
              lastSignificant.executionIdValid &&
              execRes.ok &&
              (lastSignificant.executionId === execRes.executionId ||
                execRes.executionId === undefined)
            ) {
              const prevErr = classifyStepErrorPayload(
                lastSignificant.errorText,
                lastSignificant.reachedModelAtStep,
                lastSignificant.hasMalformedEcho === true,
              )
              const prevRank = Math.max(
                failureSpecificityRank('malformed_tool_call'),
                failureSpecificityRank(prevErr?.kind),
              )
              const nextErr = classifyStepErrorPayload(
                errInfo.text,
                seenModel,
                errInfo.hasMalformedEcho,
              )
              const nextRank =
                nextErr !== undefined
                  ? failureSpecificityRank(nextErr.kind)
                  : -1
              if (nextRank <= prevRank) {
                lastSignificant.reachedModelAtStep = seenModel
                sawInputSinceError = false
                latestPlannerTruncatedOrUndecodable = false
                continue
              }
            }
            const prevError =
              lastSignificant?.kind === 'error' ? lastSignificant : undefined
            const preservedExecValid =
              prevError !== undefined
                ? !sawInputSinceError &&
                  prevError.executionIdValid &&
                  execRes.ok &&
                  prevError.executionId === execRes.executionId
                : execRes.ok
            const preservedExecId =
              preservedExecValid && execRes.ok
                ? execRes.executionId
                : undefined
            lastSignificant = {
              kind: 'error',
              idx,
              stepType,
              status,
              ...(errInfo.hasMalformedEcho ? { hasMalformedEcho: true } : {}),
              errorText: errInfo.text,
              ...(preservedExecId !== undefined
                ? { executionId: preservedExecId }
                : {}),
              executionIdValid: preservedExecValid,
              reachedModelAtStep: seenModel,
            }
            sawInputSinceError =
              prevError !== undefined ? sawInputSinceError : false
            latestPlannerTruncatedOrUndecodable = false
            continue
          }

          if (stepType === STEP_TYPE.PLANNER_RESPONSE) {
            let hasNonBenignError = false
            let plannerHasMalformedEcho = false
            const errParts: string[] = []
            const pushPlannerErrParts = (rawParts: readonly string[]): void => {
              if (appendSanitizedErrorParts(errParts, rawParts)) {
                plannerHasMalformedEcho = true
              }
            }
            if (errorDetailsBytes !== null && errorDetailsBytes.byteLength > 0) {
              const err = decodeErrorDetails(errorDetailsBytes)
              if (err === null) {
                hasNonBenignError = true
              } else if (!err.isBenign) {
                hasNonBenignError = true
                pushPlannerErrParts(err.parts)
              }
            }
            let stopReason: number | undefined
            let plannerExecId: string | undefined
            let plannerExecIdValid = false
            let decodedOk = false
            let rowUndecodable = false
            let hasPlannerContent = false
            let plannerHasToolCalls = false
            if (!rowTruncated) {
              const unwrapped = unwrapStepPayload(stepType, payloadBytes, status)
              if (unwrapped !== null) {
                if (
                  unwrapped.outerErrorBytes &&
                  unwrapped.outerErrorBytes.byteLength > 0
                ) {
                  const err = decodeErrorDetails(unwrapped.outerErrorBytes)
                  if (err === null) {
                    hasNonBenignError = true
                  } else if (!err.isBenign) {
                    hasNonBenignError = true
                    pushPlannerErrParts(err.parts)
                  }
                }
                const execRes = resolveConsistentExecutionId(
                  metadataBytes,
                  unwrapped.outerMetadataBytes,
                )
                plannerExecIdValid = execRes.ok
                if (execRes.ok) {
                  plannerExecId = execRes.executionId
                }
                const pr = decodePlannerResponse(unwrapped.innerBytes)
                if (execRes.ok && pr !== null) {
                  decodedOk = true
                  plannerHasToolCalls =
                    pr.toolCalls.length > 0 || pr.nestedToolCalls.length > 0
                  hasPlannerContent =
                    pr.stopReason !== undefined ||
                    pr.response !== undefined ||
                    pr.modifiedResponse !== undefined ||
                    plannerHasToolCalls ||
                    pr.nestedOutputs.length > 0
                  if (!hasNonBenignError || hasPlannerContent) {
                    seenModel = true
                  }
                  stopReason = pr.stopReason
                } else {
                  rowUndecodable = true
                }
              } else {
                rowUndecodable = true
              }
            }

            const hasStructuredMalformed =
              status === STEP_STATUS.ERROR &&
              decodedOk &&
              stopReason === STOP_REASON.MALFORMED_FUNCTION_CALL

            if (hasNonBenignError || hasStructuredMalformed) {
              const errorText = errParts.join(' | ')
              const prevError =
                lastSignificant?.kind === 'error' ? lastSignificant : undefined
              const preservedExecValid =
                prevError !== undefined
                  ? !sawInputSinceError &&
                    prevError.executionIdValid &&
                    plannerExecIdValid &&
                    plannerExecId === prevError.executionId
                  : plannerExecIdValid
              const preservedExecId = preservedExecValid
                ? plannerExecId
                : undefined
              if (
                errorText.length > 0 ||
                prevError === undefined ||
                prevError.errorText.length === 0
              ) {
                lastSignificant = {
                  kind: 'error',
                  idx,
                  stepType,
                  status,
                  ...(decodedOk && stopReason !== undefined
                    ? { stopReason }
                    : {}),
                  ...(hasStructuredMalformed
                    ? { structuredMalformedToolCall: true }
                    : {}),
                  ...(plannerHasMalformedEcho
                    ? { hasMalformedEcho: true }
                    : {}),
                  errorText,
                  ...(preservedExecId !== undefined
                    ? { executionId: preservedExecId }
                    : {}),
                  executionIdValid: preservedExecValid,
                  reachedModelAtStep: seenModel,
                }
              } else {
                if (!preservedExecValid) {
                  prevError.executionIdValid = false
                  prevError.executionId = undefined
                }
                if (hasStructuredMalformed) {
                  prevError.structuredMalformedToolCall = true
                }
                if (plannerHasMalformedEcho) {
                  prevError.hasMalformedEcho = true
                }
                if (decodedOk && stopReason !== undefined) {
                  prevError.stopReason = stopReason
                }
                prevError.reachedModelAtStep = seenModel
              }
              sawInputSinceError =
                prevError !== undefined ? sawInputSinceError : false
              lastIncompletePlanner = undefined
              latestPlannerTruncatedOrUndecodable = false
              continue
            }

            const sameInference =
              lastSignificant?.kind !== 'error' ||
              (!sawInputSinceError &&
                lastSignificant.executionIdValid &&
                plannerExecIdValid &&
                lastSignificant.executionId === plannerExecId)

            if (
              decodedOk &&
              !rowTruncated &&
              !hasNonBenignError &&
              status === STEP_STATUS.DONE &&
              stopReason !== undefined &&
              SAFE_PLANNER_STOP_REASONS.has(stopReason) &&
              !isToolCallPlannerStep(stopReason, plannerHasToolCalls ? 1 : 0) &&
              !plannerHasToolCalls
            ) {
              if (sameInference) {
                lastSignificant = {
                  kind: 'planner_done',
                  idx,
                  status,
                  stopReason,
                }
                lastIncompletePlanner = undefined
                latestPlannerTruncatedOrUndecodable = false
              }
            } else {
              if (rowTruncated || rowUndecodable) {
                latestPlannerTruncatedOrUndecodable = true
              }
              lastIncompletePlanner = {
                idx,
                stepType,
                status,
                ...(stopReason !== undefined ? { stopReason } : {}),
              }
            }
          }
          // Auxiliary steps (132, 38, 23, etc.) never clear a prior 17.
        }

        hasNewSteps = rowCount > 0
        reachedModel = seenModel
        if (rowLimitExceeded) {
          segmentState = 'truncated_or_undecodable'
          if (lastIncompletePlanner !== undefined) {
            lastSignificantStep = lastIncompletePlanner
          }
        } else if (lastSignificant?.kind === 'error') {
          const classified = classifyStepErrorPayload(
            lastSignificant.errorText,
            lastSignificant.reachedModelAtStep,
            lastSignificant.hasMalformedEcho === true ||
              lastSignificant.structuredMalformedToolCall === true,
          )
          hiddenError = classified ?? {
            kind: 'unknown_step_error',
            code: 'PROVIDER_ERROR',
            disposition: 'permanent',
            message: 'Antigravity step failed (unclassified provider error)',
          }
          segmentState = 'error'
          lastSignificantStep = {
            idx: lastSignificant.idx,
            stepType: lastSignificant.stepType,
            status: lastSignificant.status,
            ...(lastSignificant.stopReason !== undefined
              ? { stopReason: lastSignificant.stopReason }
              : {}),
          }
        } else if (latestPlannerTruncatedOrUndecodable) {
          segmentState = 'truncated_or_undecodable'
          if (lastIncompletePlanner !== undefined) {
            lastSignificantStep = lastIncompletePlanner
          }
        } else if (lastSignificant?.kind === 'planner_done') {
          segmentState =
            lastIncompletePlanner !== undefined ? 'incomplete' : 'complete'
          lastSignificantStep = lastIncompletePlanner ?? {
            idx: lastSignificant.idx,
            stepType: STEP_TYPE.PLANNER_RESPONSE,
            status: lastSignificant.status,
            stopReason: lastSignificant.stopReason,
          }
        } else if (rowCount === 0) {
          segmentState = 'no_new_steps'
        } else {
          segmentState = 'incomplete'
          if (lastIncompletePlanner !== undefined) {
            lastSignificantStep = lastIncompletePlanner
          }
        }
      }
    }

      return {
        stamp,
        ...(maxContextTokens !== undefined ? { maxContextTokens } : {}),
        ...(estimatedTokensUsed !== undefined ? { estimatedTokensUsed } : {}),
        ...(hiddenError !== undefined ? { hiddenError } : {}),
        ...(segmentState !== undefined ? { segmentState } : {}),
        ...(cursors !== undefined ? { cursors } : {}),
        ...(hasNewSteps !== undefined ? { hasNewSteps } : {}),
        ...(reachedModel !== undefined ? { reachedModel } : {}),
        ...(lastSignificantStep !== undefined ? { lastSignificantStep } : {}),
      }
    },
  )
}
