/**
 * Trajectory digest calculation and durable turn / tool-batch proof verification
 * over bounded SQLite step snapshots.
 * @module pi-agy-acp/session-proof
 */

import type { DatabaseSync } from 'node:sqlite'
import type { AcpPromptBlock } from './history.ts'
import { isRecord } from './util.ts'
import {
  asBytes,
  asInt,
  forEachBoundedSegmentStep,
  has1529StepsColumns,
  hasProofTables,
  resolveConsistentExecutionId,
  resolveErrorStepExecutionId,
  rowExistsAtIdx,
  stepsColumns,
  withReadSnapshot,
  type StreamedStepRow,
} from './session-sqlite.ts'
import {
  CLEAN_PLANNER_STOP_REASONS,
  STEP_STATUS,
  STEP_TYPE,
  STOP_REASON,
  TRAJECTORY_DIGEST_RE,
  TRAJECTORY_DIGEST_VERSION,
  TrajectoryDigestHasher,
  canonicalArgumentsDigest,
  decodeErrorDetails,
  decodeExecutorMetadataLastStepIdx,
  decodeGenMetadataRefs,
  decodePlannerResponse,
  decodeUserInput,
  extractPromptTextAndImages,
  extractVerifiedToolStep,
  matchToolCallProof,
  unwrapStepPayload,
  verifyImageSequence,
  type ExpectedImageContent,
  type ExpectedToolCallProof,
  type StepDigestRow,
  type VerifiedImageEntry,
  type VerifiedToolStep,
} from './trajectory-proof.ts'

export {
  TRAJECTORY_DIGEST_VERSION,
  TRAJECTORY_DIGEST_RE,
  type ExpectedImageContent,
  type ExpectedToolCallProof,
  type VerifiedToolStep,
}

export interface TrajectoryTarget {
  readonly lastStepIdx: number
  readonly lastGenMetaIdx: number
  readonly lastExecMetaIdx: number
}

export interface TrajectoryDigestProof {
  readonly version: typeof TRAJECTORY_DIGEST_VERSION
  readonly target: TrajectoryTarget
  readonly stepCount: number
  readonly digest: string
}

export type TrajectoryVerifyResult =
  | { readonly ok: true; readonly proof: TrajectoryDigestProof }
  | { readonly ok: false; readonly reason: string }

export interface DurableTurnSegmentProof {
  readonly expectedInputTexts?: readonly string[]
  readonly expectedInputImages?: readonly ExpectedImageContent[]
  readonly expectedAnswerText?: string
  readonly requireNonEmptyAnswerText?: boolean
  readonly expectedToolCalls?: readonly ExpectedToolCallProof[]
}

export interface DurableTurnProofRequest extends DurableTurnSegmentProof {
  readonly afterStepIdx: number
  readonly endStepIdx: number
  readonly segments?: readonly DurableTurnSegmentProof[]
}

export type DurableProofResult =
  | {
      readonly ok: true
      readonly answerStepIdx: number
      readonly inputStepIdx?: number
    }
  | { readonly ok: false; readonly reason: string }

export interface ToolProofSegment {
  readonly sentBlocks: readonly AcpPromptBlock[]
  readonly expectedCalls: readonly ExpectedToolCallProof[]
}

export interface ToolBatchWindowRequest {
  readonly fromStepIdx: number
  readonly toStepIdx: number
  readonly segments: readonly ToolProofSegment[]
}

export type ToolBatchWindowResult =
  | {
      readonly status: 'proven'
      readonly batchEndStepIdx: number
      readonly matchedSteps: readonly VerifiedToolStep[]
      readonly leadingInputStepIdx?: number
    }
  | {
      readonly status: 'in_progress'
      readonly matchedSteps: readonly VerifiedToolStep[]
      readonly pendingPlannerRemaining: number
    }
  | {
      readonly status: 'mismatch'
      readonly reason: string
    }

function isValidSentPromptBlocks(blocks: unknown): blocks is readonly AcpPromptBlock[] {
  if (!Array.isArray(blocks)) return false
  for (const block of blocks) {
    if (!isRecord(block)) return false
    if (block.type === 'text') {
      if (typeof block.text !== 'string') return false
    } else if (block.type !== 'image' || typeof block.data !== 'string' || typeof block.mimeType !== 'string') {
      return false
    }
  }
  return true
}

function areValidToolSegments(
  segments: readonly ToolProofSegment[],
): boolean {
  if (!Array.isArray(segments) || segments.length === 0) return false
  for (const seg of segments) {
    if (
      !isRecord(seg) ||
      !Array.isArray(seg.expectedCalls) ||
      seg.expectedCalls.length === 0 ||
      !isValidSentPromptBlocks(seg.sentBlocks)
    ) {
      return false
    }
  }
  return true
}

export function isValidTrajectoryTarget(target: TrajectoryTarget): boolean {
  return (
    Number.isSafeInteger(target.lastStepIdx) &&
    target.lastStepIdx >= -1 &&
    Number.isSafeInteger(target.lastGenMetaIdx) &&
    target.lastGenMetaIdx >= -1 &&
    Number.isSafeInteger(target.lastExecMetaIdx) &&
    target.lastExecMetaIdx >= -1
  )
}

function validateGenMetadataRefs(
  refs: NonNullable<ReturnType<typeof decodeGenMetadataRefs>>,
  isStepPresent: (stepRef: number) => boolean,
): string | undefined {
  for (const stepRef of refs.stepIndices) {
    if (!isStepPresent(stepRef)) return 'dangling_gen_step_reference'
  }
  if (
    refs.startStepIndex !== undefined &&
    !isStepPresent(refs.startStepIndex)
  ) {
    return 'dangling_gen_start_reference'
  }
  for (const stepRef of refs.stepsCoveredByCheckpoint) {
    if (!isStepPresent(stepRef)) return 'dangling_gen_checkpoint_reference'
  }
  return undefined
}

function validateExecutorMetadataRef(
  lastStepRef: number | undefined,
  isStepPresent: (stepRef: number) => boolean,
): string | undefined {
  if (lastStepRef !== undefined && lastStepRef >= 0 && !isStepPresent(lastStepRef)) {
    return 'dangling_executor_step_reference'
  }
  return undefined
}

function extractPlannerAnswerText(
  pr: NonNullable<ReturnType<typeof decodePlannerResponse>>,
): string {
  return (
    pr.modifiedResponse ??
    pr.response ??
    (pr.nestedOutputs.length > 0 ? pr.nestedOutputs.join('') : '')
  )
}

function isTerminalAllowedInPrefix(status: number): boolean {
  return (
    status === STEP_STATUS.DONE ||
    status === STEP_STATUS.INVALID ||
    status === STEP_STATUS.CLEARED ||
    status === STEP_STATUS.CANCELED ||
    status === STEP_STATUS.ERROR ||
    status === STEP_STATUS.INTERRUPTED
  )
}

export function computeDigestsInTx(
  db: DatabaseSync,
  tables: ReadonlySet<string>,
  targets: readonly TrajectoryTarget[],
  expectedDigests?: readonly (string | undefined)[],
  outHashers?: Map<number, TrajectoryDigestHasher>,
): TrajectoryVerifyResult[] {
  if (targets.length === 0) return []
  if (!hasProofTables(db, tables)) {
    return targets.map(() => ({ ok: false, reason: 'missing_tables' }))
  }

  const results: TrajectoryVerifyResult[] = new Array(targets.length)
  const validIndices: number[] = []
  let maxStepIdx = -1
  let maxGenMetaIdx = -1
  let maxExecMetaIdx = -1

  for (let i = 0; i < targets.length; i++) {
    const t = targets[i]!
    const expected = expectedDigests?.[i]
    if (!isValidTrajectoryTarget(t)) {
      results[i] = { ok: false, reason: 'invalid_cursors' }
      continue
    }
    if (expected !== undefined && !TRAJECTORY_DIGEST_RE.test(expected)) {
      results[i] = { ok: false, reason: 'incompatible_digest_version' }
      continue
    }
    if (
      !rowExistsAtIdx(db, 'steps', t.lastStepIdx) ||
      !rowExistsAtIdx(db, 'gen_metadata', t.lastGenMetaIdx) ||
      !rowExistsAtIdx(db, 'executor_metadata', t.lastExecMetaIdx)
    ) {
      results[i] = { ok: false, reason: 'cursor_not_found' }
      continue
    }
    validIndices.push(i)
    if (t.lastStepIdx > maxStepIdx) maxStepIdx = t.lastStepIdx
    if (t.lastGenMetaIdx > maxGenMetaIdx) maxGenMetaIdx = t.lastGenMetaIdx
    if (t.lastExecMetaIdx > maxExecMetaIdx) maxExecMetaIdx = t.lastExecMetaIdx
  }

  if (validIndices.length === 0) return results

  const seenStepIndices = new Set<number>()
  const snapshotsByStepIdx = new Map<
    number,
    { digest: string; stepCount: number }
  >()
  const wantedStepBounds = new Set(
    validIndices.map((i) => targets[i]!.lastStepIdx),
  )
  const hasher = new TrajectoryDigestHasher()
  if (wantedStepBounds.has(-1)) {
    snapshotsByStepIdx.set(-1, {
      digest: hasher.snapshotDigest(),
      stepCount: 0,
    })
    if (outHashers !== undefined) {
      outHashers.set(-1, hasher.clone())
    }
  }

  const badReasonByTarget = new Map<number, string>()
  let prevStepIdx = -1

  if (maxStepIdx >= 0) {
    const stmt = db.prepare(
      'SELECT idx, step_type, status, has_subtrajectory, metadata, error_details, task_details, step_payload FROM steps WHERE idx <= ? ORDER BY idx ASC',
    )
    for (const rawRow of stmt.iterate(maxStepIdx) as Iterable<
      Record<string, unknown>
    >) {
      const idx = asInt(rawRow.idx)
      const stepType = asInt(rawRow.step_type)
      const status = asInt(rawRow.status)
      const hasSub = asInt(rawRow.has_subtrajectory)
      if (
        idx === undefined ||
        idx < 0 ||
        idx <= prevStepIdx ||
        stepType === undefined ||
        status === undefined ||
        hasSub === undefined
      ) {
        const failFrom = prevStepIdx + 1
        for (const ti of validIndices) {
          if (targets[ti]!.lastStepIdx >= failFrom && !badReasonByTarget.has(ti)) {
            badReasonByTarget.set(ti, 'corrupt_step_row')
          }
        }
        break
      }
      prevStepIdx = idx

      const row: StepDigestRow = {
        idx,
        step_type: stepType,
        status,
        has_subtrajectory: hasSub,
        metadata: rawRow.metadata,
        error_details: rawRow.error_details,
        task_details: rawRow.task_details,
        step_payload: rawRow.step_payload,
      }
      hasher.update(row)
      seenStepIndices.add(idx)

      if (!isTerminalAllowedInPrefix(status)) {
        for (const ti of validIndices) {
          if (idx <= targets[ti]!.lastStepIdx && !badReasonByTarget.has(ti)) {
            badReasonByTarget.set(ti, 'non_terminal_step_in_prefix')
          }
        }
      }
      if (wantedStepBounds.has(idx)) {
        if (status !== STEP_STATUS.DONE) {
          for (const ti of validIndices) {
            if (targets[ti]!.lastStepIdx === idx && !badReasonByTarget.has(ti)) {
              badReasonByTarget.set(ti, 'boundary_step_not_done')
            }
          }
        }
        snapshotsByStepIdx.set(idx, {
          digest: hasher.snapshotDigest(),
          stepCount: hasher.stepCount,
        })
        if (outHashers !== undefined) {
          outHashers.set(idx, hasher.clone())
        }
      }
    }
  }

  // Validate gen_metadata references (idx <= maxGenMetaIdx).
  if (maxGenMetaIdx >= 0) {
    const genStmt = db.prepare(
      'SELECT idx, data FROM gen_metadata WHERE idx <= ? ORDER BY idx ASC',
    )
    let prevGenIdx = -1
    for (const row of genStmt.iterate(maxGenMetaIdx) as Iterable<{
      idx?: unknown
      data?: unknown
    }>) {
      const idx = asInt(row.idx)
      if (idx === undefined || idx < 0 || idx <= prevGenIdx) {
        for (const ti of validIndices) {
          if (targets[ti]!.lastGenMetaIdx > prevGenIdx && !badReasonByTarget.has(ti)) {
            badReasonByTarget.set(ti, 'corrupt_gen_metadata')
          }
        }
        break
      }
      prevGenIdx = idx
      const bytes = asBytes(row.data)
      if (bytes !== null && bytes.byteLength > 0) {
        const refs = decodeGenMetadataRefs(bytes)
        if (refs === null) {
          for (const ti of validIndices) {
            if (idx <= targets[ti]!.lastGenMetaIdx && !badReasonByTarget.has(ti)) {
              badReasonByTarget.set(ti, 'undecodable_gen_metadata')
            }
          }
          continue
        }
        for (const ti of validIndices) {
          if (idx > targets[ti]!.lastGenMetaIdx || badReasonByTarget.has(ti)) {
            continue
          }
          const maxAllowed = targets[ti]!.lastStepIdx
          const badRef = validateGenMetadataRefs(
            refs,
            (stepRef) => stepRef <= maxAllowed && seenStepIndices.has(stepRef),
          )
          if (badRef !== undefined) badReasonByTarget.set(ti, badRef)
        }
      }
    }
  }

  // Validate executor_metadata references (idx <= maxExecMetaIdx).
  if (maxExecMetaIdx >= 0) {
    const execStmt = db.prepare(
      'SELECT idx, data FROM executor_metadata WHERE idx <= ? ORDER BY idx ASC',
    )
    let prevExecIdx = -1
    for (const row of execStmt.iterate(maxExecMetaIdx) as Iterable<{
      idx?: unknown
      data?: unknown
    }>) {
      const idx = asInt(row.idx)
      if (idx === undefined || idx < 0 || idx <= prevExecIdx) {
        for (const ti of validIndices) {
          if (targets[ti]!.lastExecMetaIdx > prevExecIdx && !badReasonByTarget.has(ti)) {
            badReasonByTarget.set(ti, 'corrupt_executor_metadata')
          }
        }
        break
      }
      prevExecIdx = idx
      const bytes = asBytes(row.data)
      if (bytes !== null && bytes.byteLength > 0) {
        const lastStepRef = decodeExecutorMetadataLastStepIdx(bytes)
        if (lastStepRef === null) {
          for (const ti of validIndices) {
            if (
              idx <= targets[ti]!.lastExecMetaIdx &&
              !badReasonByTarget.has(ti)
            ) {
              badReasonByTarget.set(ti, 'undecodable_executor_metadata')
            }
          }
          continue
        }
        for (const ti of validIndices) {
          if (idx > targets[ti]!.lastExecMetaIdx || badReasonByTarget.has(ti)) {
            continue
          }
          const maxAllowed = targets[ti]!.lastStepIdx
          const badRef = validateExecutorMetadataRef(
            lastStepRef,
            (stepRef) => stepRef <= maxAllowed && seenStepIndices.has(stepRef),
          )
          if (badRef !== undefined) badReasonByTarget.set(ti, badRef)
        }
      }
    }
  }

  for (const ti of validIndices) {
    const target = targets[ti]!
    const bad = badReasonByTarget.get(ti)
    if (bad !== undefined) {
      results[ti] = { ok: false, reason: bad }
      continue
    }
    const snap = snapshotsByStepIdx.get(target.lastStepIdx)
    if (snap === undefined) {
      results[ti] = { ok: false, reason: 'cursor_not_found' }
      continue
    }
    const expected = expectedDigests?.[ti]
    if (expected !== undefined && expected !== snap.digest) {
      results[ti] = { ok: false, reason: 'digest_mismatch' }
      continue
    }
    results[ti] = {
      ok: true,
      proof: {
        version: TRAJECTORY_DIGEST_VERSION,
        target,
        stepCount: snap.stepCount,
        digest: snap.digest,
      },
    }
  }
  return results
}

/**
 * Compute and verify cumulative length-delimited SHA-256 trajectory digests
 * and metadata reference integrity for one or more candidate boundaries on the
 * same session DB in a single ordered read snapshot.
 */
export function computeSessionTrajectoryDigests(
  home: string,
  sessionId: string,
  targets: readonly TrajectoryTarget[],
  expectedDigests?: readonly (string | undefined)[],
): TrajectoryVerifyResult[] {
  if (targets.length === 0) return []
  return withReadSnapshot(
    home,
    sessionId,
    () => targets.map(() => ({ ok: false, reason: 'invalid_or_missing_db' })),
    () => targets.map(() => ({ ok: false, reason: 'sqlite_error' })),
    (db, _stamp, tables) => computeDigestsInTx(db, tables, targets, expectedDigests),
  )
}

export interface TrajectoryIncrementalState {
  readonly cursors: TrajectoryTarget
  readonly hasher: TrajectoryDigestHasher
  readonly digest: string
}

export type TrajectoryIncrementalResult =
  | {
      readonly ok: true
      readonly proof: TrajectoryDigestProof
      readonly state: TrajectoryIncrementalState
    }
  | { readonly ok: false; readonly reason: string }

/**
 * Incrementally compute and verify a trajectory digest from a previously
 * confirmed immutable `base` boundary on the same controlled live session,
 * falling back to full computation when `base` is absent or inapplicable.
 */
export function computeSessionTrajectoryDigestIncremental(
  home: string,
  sessionId: string,
  target: TrajectoryTarget,
  base?: TrajectoryIncrementalState,
): TrajectoryIncrementalResult {
  if (
    base === undefined ||
    target.lastStepIdx < base.cursors.lastStepIdx ||
    target.lastGenMetaIdx < base.cursors.lastGenMetaIdx ||
    target.lastExecMetaIdx < base.cursors.lastExecMetaIdx
  ) {
    return withReadSnapshot<TrajectoryIncrementalResult>(
      home,
      sessionId,
      () => ({ ok: false, reason: 'invalid_or_missing_db' }),
      () => ({ ok: false, reason: 'sqlite_error' }),
      (db, _stamp, tables) => {
        const outHashers = new Map<number, TrajectoryDigestHasher>()
        const res = computeDigestsInTx(db, tables, [target], undefined, outHashers)[0]!
        if (!res.ok) return res
        const hasher = outHashers.get(target.lastStepIdx)
        if (hasher === undefined) return { ok: false, reason: 'cursor_not_found' }
        return {
          ok: true,
          proof: res.proof,
          state: { cursors: target, hasher, digest: res.proof.digest },
        }
      },
    )
  }

  return withReadSnapshot<TrajectoryIncrementalResult>(
    home,
    sessionId,
    () => ({ ok: false, reason: 'invalid_or_missing_db' }),
    () => ({ ok: false, reason: 'sqlite_error' }),
    (db, _stamp, tables) => {
      if (!hasProofTables(db, tables)) {
        return { ok: false, reason: 'missing_tables' }
      }
      if (!isValidTrajectoryTarget(target)) {
        return { ok: false, reason: 'invalid_cursors' }
      }
      if (
        !rowExistsAtIdx(db, 'steps', base.cursors.lastStepIdx) ||
        !rowExistsAtIdx(db, 'gen_metadata', base.cursors.lastGenMetaIdx) ||
        !rowExistsAtIdx(db, 'executor_metadata', base.cursors.lastExecMetaIdx) ||
        !rowExistsAtIdx(db, 'steps', target.lastStepIdx) ||
        !rowExistsAtIdx(db, 'gen_metadata', target.lastGenMetaIdx) ||
        !rowExistsAtIdx(db, 'executor_metadata', target.lastExecMetaIdx)
      ) {
        return { ok: false, reason: 'cursor_not_found' }
      }

      const hasher = base.hasher.clone()
      const seenStepIndices = new Set<number>()
      let prevStepIdx = base.cursors.lastStepIdx
      let boundaryStatus: number | undefined =
        target.lastStepIdx === base.cursors.lastStepIdx ? STEP_STATUS.DONE : undefined

      if (target.lastStepIdx > base.cursors.lastStepIdx) {
        const stmt = db.prepare(
          'SELECT idx, step_type, status, has_subtrajectory, metadata, error_details, task_details, step_payload FROM steps WHERE idx > ? AND idx <= ? ORDER BY idx ASC',
        )
        for (const rawRow of stmt.iterate(
          base.cursors.lastStepIdx,
          target.lastStepIdx,
        ) as Iterable<Record<string, unknown>>) {
          const idx = asInt(rawRow.idx)
          const stepType = asInt(rawRow.step_type)
          const status = asInt(rawRow.status)
          const hasSub = asInt(rawRow.has_subtrajectory)
          if (
            idx === undefined ||
            idx < 0 ||
            idx <= prevStepIdx ||
            stepType === undefined ||
            status === undefined ||
            hasSub === undefined
          ) {
            return { ok: false, reason: 'corrupt_step_row' }
          }
          prevStepIdx = idx
          hasher.update({
            idx,
            step_type: stepType,
            status,
            has_subtrajectory: hasSub,
            metadata: rawRow.metadata,
            error_details: rawRow.error_details,
            task_details: rawRow.task_details,
            step_payload: rawRow.step_payload,
          })
          seenStepIndices.add(idx)
          if (!isTerminalAllowedInPrefix(status)) {
            return { ok: false, reason: 'non_terminal_step_in_prefix' }
          }
          if (idx === target.lastStepIdx) {
            boundaryStatus = status
          }
        }
      }

      if (prevStepIdx !== target.lastStepIdx) {
        return { ok: false, reason: 'cursor_not_found' }
      }
      if (target.lastStepIdx >= 0 && boundaryStatus !== STEP_STATUS.DONE) {
        return { ok: false, reason: 'boundary_step_not_done' }
      }

      const isStepPresent = (stepRef: number): boolean => {
        if (stepRef < 0 || stepRef > target.lastStepIdx) return false
        if (stepRef > base.cursors.lastStepIdx) {
          return seenStepIndices.has(stepRef)
        }
        return rowExistsAtIdx(db, 'steps', stepRef)
      }

      if (target.lastGenMetaIdx > base.cursors.lastGenMetaIdx) {
        const genStmt = db.prepare(
          'SELECT idx, data FROM gen_metadata WHERE idx > ? AND idx <= ? ORDER BY idx ASC',
        )
        let prevGenIdx = base.cursors.lastGenMetaIdx
        for (const row of genStmt.iterate(
          base.cursors.lastGenMetaIdx,
          target.lastGenMetaIdx,
        ) as Iterable<{ idx?: unknown; data?: unknown }>) {
          const idx = asInt(row.idx)
          if (idx === undefined || idx < 0 || idx <= prevGenIdx) {
            return { ok: false, reason: 'corrupt_gen_metadata' }
          }
          prevGenIdx = idx
          const bytes = asBytes(row.data)
          if (bytes !== null && bytes.byteLength > 0) {
            const refs = decodeGenMetadataRefs(bytes)
            if (refs === null) return { ok: false, reason: 'undecodable_gen_metadata' }
            const badRef = validateGenMetadataRefs(refs, isStepPresent)
            if (badRef !== undefined) return { ok: false, reason: badRef }
          }
        }
      }

      if (target.lastExecMetaIdx > base.cursors.lastExecMetaIdx) {
        const execStmt = db.prepare(
          'SELECT idx, data FROM executor_metadata WHERE idx > ? AND idx <= ? ORDER BY idx ASC',
        )
        let prevExecIdx = base.cursors.lastExecMetaIdx
        for (const row of execStmt.iterate(
          base.cursors.lastExecMetaIdx,
          target.lastExecMetaIdx,
        ) as Iterable<{ idx?: unknown; data?: unknown }>) {
          const idx = asInt(row.idx)
          if (idx === undefined || idx < 0 || idx <= prevExecIdx) {
            return { ok: false, reason: 'corrupt_executor_metadata' }
          }
          prevExecIdx = idx
          const bytes = asBytes(row.data)
          if (bytes !== null && bytes.byteLength > 0) {
            const lastStepRef = decodeExecutorMetadataLastStepIdx(bytes)
            if (lastStepRef === null) {
              return { ok: false, reason: 'undecodable_executor_metadata' }
            }
            const badRef = validateExecutorMetadataRef(
              lastStepRef,
              isStepPresent,
            )
            if (badRef !== undefined) return { ok: false, reason: badRef }
          }
        }
      }

      const finalDigest = hasher.snapshotDigest()
      const proof: TrajectoryDigestProof = {
        version: TRAJECTORY_DIGEST_VERSION,
        target,
        stepCount: hasher.stepCount,
        digest: finalDigest,
      }
      return {
        ok: true,
        proof,
        state: {
          cursors: target,
          hasher,
          digest: finalDigest,
        },
      }
    },
  )
}

function decodeValidatedUserInput(
  row: StreamedStepRow,
  allowMixedMedia = false,
):
  | {
      ok: true
      idx: number
      texts: readonly string[]
      images: readonly VerifiedImageEntry[]
    }
  | { ok: false; reason: string } {
  if (row.status !== STEP_STATUS.DONE) {
    return { ok: false, reason: 'user_input_not_done' }
  }
  if (row.errorDetailsBytes && row.errorDetailsBytes.byteLength > 0) {
    const err = decodeErrorDetails(row.errorDetailsBytes)
    if (err === null || !err.isBenign) {
      return { ok: false, reason: 'user_input_has_error_details' }
    }
  }
  const unwrapped = unwrapStepPayload(row.stepType, row.payloadBytes, row.status)
  if (unwrapped === null) {
    return { ok: false, reason: 'undecodable_user_input' }
  }
  if (unwrapped.outerErrorBytes && unwrapped.outerErrorBytes.byteLength > 0) {
    const err = decodeErrorDetails(unwrapped.outerErrorBytes)
    if (err === null || !err.isBenign) {
      return { ok: false, reason: 'user_input_has_error_details' }
    }
  }
  const execRes = resolveConsistentExecutionId(
    row.metadataBytes,
    unwrapped.outerMetadataBytes,
  )
  if (!execRes.ok) {
    return { ok: false, reason: 'contradictory_step_metadata' }
  }
  const ui = decodeUserInput(unwrapped.innerBytes)
  if (ui === null) {
    return { ok: false, reason: 'undecodable_user_input' }
  }
  if (!allowMixedMedia && ui.texts.length > 0 && ui.images.length > 0) {
    return { ok: false, reason: 'ambiguous_mixed_input_order' }
  }
  return { ok: true, idx: row.idx, texts: ui.texts, images: ui.images }
}

function decodeValidatedPlannerStep(row: StreamedStepRow) {
  if (
    row.errorDetailsBytes !== null &&
    row.errorDetailsBytes.byteLength > 0
  ) {
    const err = decodeErrorDetails(row.errorDetailsBytes)
    if (err === null || !err.isBenign) {
      return { ok: false as const, reason: 'planner_has_error_details' }
    }
  }
  const unwrapped = unwrapStepPayload(
    row.stepType,
    row.payloadBytes,
    row.status,
  )
  if (unwrapped === null) {
    return { ok: false as const, reason: 'undecodable_planner_response' }
  }
  if (
    unwrapped.outerErrorBytes &&
    unwrapped.outerErrorBytes.byteLength > 0
  ) {
    const err = decodeErrorDetails(unwrapped.outerErrorBytes)
    if (err === null || !err.isBenign) {
      return { ok: false as const, reason: 'planner_has_error_details' }
    }
  }
  const execRes = resolveConsistentExecutionId(
    row.metadataBytes,
    unwrapped.outerMetadataBytes,
  )
  if (!execRes.ok) {
    return { ok: false as const, reason: 'contradictory_step_metadata' }
  }
  const pr = decodePlannerResponse(unwrapped.innerBytes)
  if (pr === null) {
    return { ok: false as const, reason: 'undecodable_planner_response' }
  }
  return { ok: true as const, executionId: execRes.executionId, pr }
}

function matchesProjectedUserInput(
  ui: { readonly texts: readonly string[]; readonly images: readonly VerifiedImageEntry[] },
  expectedText: string,
  expectedImages: readonly ExpectedImageContent[],
): boolean {
  return (
    ui.texts.join('') === expectedText &&
    verifyImageSequence(ui.images, expectedImages)
  )
}

function matchesExpectedUserInput(
  ui: { readonly texts: readonly string[]; readonly images: readonly VerifiedImageEntry[] },
  expectedTexts: readonly string[] | undefined,
  expectedImages: readonly ExpectedImageContent[] | undefined,
): boolean {
  if (expectedTexts !== undefined) {
    if (
      ui.texts.length !== expectedTexts.length ||
      !ui.texts.every((t, idx) => t === expectedTexts[idx])
    ) {
      return false
    }
  } else if (ui.texts.length > 0) {
    return false
  }
  if (expectedImages !== undefined) {
    if (!verifyImageSequence(ui.images, expectedImages)) {
      return false
    }
  } else if (ui.images.length > 0) {
    return false
  }
  return true
}

export function isToolCallPlannerStep(
  stopReason: number | undefined,
  toolCallsCount: number,
): boolean {
  return (
    stopReason === STOP_REASON.FUNCTION_CALL ||
    (stopReason === STOP_REASON.STOP_PATTERN && toolCallsCount > 0)
  )
}

function matchesPlannerCallAt(
  tc: { readonly id?: string; readonly name?: string; readonly argumentsJson?: string },
  actual: VerifiedToolStep,
): boolean {
  if (!tc.id || !tc.name) return false
  if (
    actual.requiresPrecedingPlanner &&
    (tc.argumentsJson === undefined) !== (actual.argumentsJson === undefined)
  ) {
    return false
  }
  return matchToolCallProof(actual, {
    name: tc.name,
    agyToolCallId: tc.id,
    ...(tc.argumentsJson !== undefined
      ? { argumentsJson: tc.argumentsJson }
      : {}),
  })
}

function validatePlannerToolCalls(
  toolCalls: readonly { id?: string; name?: string; argumentsJson?: string }[],
): boolean {
  if (toolCalls.length === 0) return false
  const seen = new Set<string>()
  for (const tc of toolCalls) {
    if (!tc.id || !tc.name) return false
    if (seen.has(tc.id)) return false
    seen.add(tc.id)
    if (
      tc.argumentsJson !== undefined &&
      !canonicalArgumentsDigest(tc.argumentsJson)
    ) {
      return false
    }
  }
  return true
}

function reconcilePendingPlannerCalls(
  pendingCalls: readonly { id?: string; name?: string; argumentsJson?: string }[],
  completedTools: readonly VerifiedToolStep[],
): boolean {
  if (pendingCalls.length !== completedTools.length) return false
  for (let i = 0; i < pendingCalls.length; i++) {
    if (!matchesPlannerCallAt(pendingCalls[i]!, completedTools[i]!)) {
      return false
    }
  }
  return true
}

interface ToolSegmentScanState {
  segIdx: number
  segInputMatched: boolean
  segCallsMatched: number
  leadingInputStepIdx?: number
  matchedSteps: VerifiedToolStep[]
  seenCallIds: Set<string>
  sawPlannerToolGroup: boolean
  sawUnplannedTool: boolean
  pendingPlannerCalls?: readonly {
    id?: string
    name?: string
    argumentsJson?: string
  }[]
  pendingExecutedTools: VerifiedToolStep[]
  sawTrailingPlainPlanner: boolean
  unrecoveredError?: { executionId?: string; sawInputAfter: boolean }
}

function createToolSegmentScanState(
  segments: readonly ToolProofSegment[],
): ToolSegmentScanState {
  return {
    segIdx: 0,
    segInputMatched: segments[0]!.sentBlocks.length === 0,
    segCallsMatched: 0,
    matchedSteps: [],
    seenCallIds: new Set<string>(),
    sawPlannerToolGroup: false,
    sawUnplannedTool: false,
    pendingExecutedTools: [],
    sawTrailingPlainPlanner: false,
  }
}

function advanceCompletedSegments(
  state: ToolSegmentScanState,
  segments: readonly ToolProofSegment[],
): void {
  while (
    state.segIdx < segments.length &&
    state.segInputMatched &&
    state.segCallsMatched === segments[state.segIdx]!.expectedCalls.length
  ) {
    state.segIdx++
    state.segCallsMatched = 0
    state.segInputMatched =
      state.segIdx < segments.length
        ? segments[state.segIdx]!.sentBlocks.length === 0
        : true
  }
}

function recordUnrecoveredError(
  current: { executionId?: string; sawInputAfter: boolean } | undefined,
  executionId: string | undefined,
): { executionId?: string; sawInputAfter: boolean } {
  if (
    current !== undefined &&
    (current.sawInputAfter || current.executionId !== executionId)
  ) {
    current.sawInputAfter = true
    return current
  }
  return { executionId, sawInputAfter: false }
}

// shortcut: pendingPlannerCalls prefix matching requires in-order tool execution (matching agy.exe serial MCP execution and existing reconcilePendingPlannerCalls), and concurrent pre-created RUNNING sibling rows rely on transient incomplete_tool_step retry in priorUncommitted rather than ignoring non-DONE rows inside the window; upgrade to callId-keyed unordered reconciliation only if a future agy version executes MCP tools concurrently out of order.
function scanToolSegmentRow(
  row: StreamedStepRow,
  state: ToolSegmentScanState,
  segments: readonly ToolProofSegment[],
  mode: 'batch_window' | 'controlled_turn',
): string | undefined {
  if (mode === 'controlled_turn' && !isTerminalAllowedInPrefix(row.status)) {
    return 'non_terminal_step'
  }
  if (row.stepType === STEP_TYPE.SYSTEM_MESSAGE) {
    return mode === 'batch_window'
      ? 'unexpected_prompt_in_batch'
      : 'unexpected_step_type'
  }
  if (row.stepType === STEP_TYPE.USER_INPUT) {
    if (
      state.segIdx >= segments.length ||
      state.segInputMatched ||
      state.segCallsMatched !== 0
    ) {
      return mode === 'batch_window'
        ? 'unexpected_prompt_in_batch'
        : 'reordered_or_extra_step'
    }
    const uiRes = decodeValidatedUserInput(row, true)
    if (!uiRes.ok) {
      return uiRes.reason
    }
    const projected = extractPromptTextAndImages(
      segments[state.segIdx]!.sentBlocks,
    )
    if (
      !matchesProjectedUserInput(uiRes, projected.joinedText, projected.images)
    ) {
      return 'missing_or_mismatched_input'
    }
    if (state.unrecoveredError !== undefined) {
      state.unrecoveredError.sawInputAfter = true
    }
    state.segInputMatched = true
    if (state.segIdx === 0) {
      state.leadingInputStepIdx = uiRes.idx
    }
    return undefined
  }
  if (row.stepType === STEP_TYPE.ERROR_MESSAGE) {
    if (mode === 'batch_window' && !isTerminalAllowedInPrefix(row.status)) {
      return 'non_terminal_step'
    }
    if (!state.segInputMatched) {
      return mode === 'batch_window'
        ? 'unexpected_prompt_in_batch'
        : 'reordered_or_extra_step'
    }
    const execRes = resolveErrorStepExecutionId(row)
    if (!execRes.ok) {
      return 'contradictory_step_metadata'
    }
    state.unrecoveredError = recordUnrecoveredError(
      state.unrecoveredError,
      execRes.executionId,
    )
    return undefined
  }
  if (row.stepType === STEP_TYPE.PLANNER_RESPONSE) {
    if (!state.segInputMatched) {
      return 'missing_or_mismatched_input'
    }
    let pr: NonNullable<ReturnType<typeof decodePlannerResponse>>
    let executionId: string | undefined
    if (mode === 'batch_window') {
      let hasNonBenignError = false
      if (row.errorDetailsBytes && row.errorDetailsBytes.byteLength > 0) {
        const err = decodeErrorDetails(row.errorDetailsBytes)
        if (err === null || !err.isBenign) hasNonBenignError = true
      }
      const unwrapped = unwrapStepPayload(
        row.stepType,
        row.payloadBytes,
        row.status,
      )
      if (
        unwrapped !== null &&
        unwrapped.outerErrorBytes &&
        unwrapped.outerErrorBytes.byteLength > 0
      ) {
        const err = decodeErrorDetails(unwrapped.outerErrorBytes)
        if (err === null || !err.isBenign) hasNonBenignError = true
      }
      const execRes =
        unwrapped !== null
          ? resolveConsistentExecutionId(
              row.metadataBytes,
              unwrapped.outerMetadataBytes,
            )
          : resolveConsistentExecutionId(row.metadataBytes)
      if (!execRes.ok) {
        return 'contradictory_step_metadata'
      }
      if (hasNonBenignError) {
        if (!isTerminalAllowedInPrefix(row.status)) {
          return 'incomplete_tool_step'
        }
        state.unrecoveredError = recordUnrecoveredError(
          state.unrecoveredError,
          execRes.executionId,
        )
        return undefined
      }
      if (row.status !== STEP_STATUS.DONE) {
        return 'incomplete_tool_step'
      }
      if (unwrapped === null) {
        return 'undecodable_planner_response'
      }
      const decodedPr = decodePlannerResponse(unwrapped.innerBytes)
      if (decodedPr === null) {
        return 'undecodable_planner_response'
      }
      pr = decodedPr
      executionId = execRes.executionId
    } else {
      if (row.status !== STEP_STATUS.DONE) {
        return 'planner_not_done'
      }
      const decoded = decodeValidatedPlannerStep(row)
      if (!decoded.ok) {
        return decoded.reason
      }
      pr = decoded.pr
      executionId = decoded.executionId
    }
    if (
      pr.stopReason === undefined ||
      !CLEAN_PLANNER_STOP_REASONS.has(pr.stopReason)
    ) {
      return 'unsafe_planner_stop_reason'
    }
    if (
      state.unrecoveredError !== undefined &&
      !state.unrecoveredError.sawInputAfter &&
      state.unrecoveredError.executionId === executionId
    ) {
      state.unrecoveredError = undefined
    }
    if (state.sawTrailingPlainPlanner) {
      return 'unexpected_prompt_in_batch'
    }
    const toolCalls =
      pr.toolCalls.length > 0 ? pr.toolCalls : pr.nestedToolCalls
    if (isToolCallPlannerStep(pr.stopReason, toolCalls.length)) {
      if (state.sawUnplannedTool || !validatePlannerToolCalls(toolCalls)) {
        return 'missing_or_mismatched_tool_step'
      }
      if (state.pendingPlannerCalls !== undefined) {
        return 'missing_or_mismatched_tool_step'
      }
      state.sawPlannerToolGroup = true
      state.pendingPlannerCalls = toolCalls
      state.pendingExecutedTools = []
      return undefined
    }
    if (pr.toolCalls.length > 0 || pr.nestedToolCalls.length > 0) {
      return 'unexpected_tool_calls'
    }
    if (mode === 'controlled_turn') {
      return 'missing_or_mismatched_tool_step'
    }
    if (
      state.matchedSteps.length === 0 ||
      state.pendingPlannerCalls !== undefined
    ) {
      return 'missing_or_mismatched_tool_step'
    }
    state.sawTrailingPlainPlanner = true
    return undefined
  }
  if (
    row.stepType === STEP_TYPE.GENERIC ||
    row.stepType === STEP_TYPE.MCP_TOOL
  ) {
    if (state.sawTrailingPlainPlanner) {
      return 'unexpected_prompt_in_batch'
    }
    if (!state.segInputMatched) {
      return 'missing_or_mismatched_input'
    }
    const verified = extractVerifiedToolStep(row)
    if (verified === null) {
      return row.status !== STEP_STATUS.DONE
        ? 'incomplete_tool_step'
        : 'undecodable_or_invalid_tool_step'
    }
    if (
      (verified.requiresPrecedingPlanner || state.sawPlannerToolGroup) &&
      state.pendingPlannerCalls === undefined
    ) {
      return 'missing_or_mismatched_tool_step'
    }
    if (!state.sawPlannerToolGroup) {
      state.sawUnplannedTool = true
    }
    if (state.seenCallIds.has(verified.callId)) {
      return 'duplicate_tool_call_id'
    }
    state.seenCallIds.add(verified.callId)
    if (state.segIdx >= segments.length) {
      return 'missing_or_mismatched_tool_step'
    }
    if (
      !matchToolCallProof(
        verified,
        segments[state.segIdx]!.expectedCalls[state.segCallsMatched]!,
      )
    ) {
      return 'missing_or_mismatched_tool_step'
    }
    if (state.pendingPlannerCalls !== undefined) {
      const k = state.pendingExecutedTools.length
      if (
        k >= state.pendingPlannerCalls.length ||
        !matchesPlannerCallAt(state.pendingPlannerCalls[k]!, verified)
      ) {
        return 'missing_or_mismatched_tool_step'
      }
      state.pendingExecutedTools.push(verified)
      if (
        state.pendingExecutedTools.length === state.pendingPlannerCalls.length
      ) {
        state.pendingPlannerCalls = undefined
        state.pendingExecutedTools = []
      }
    }
    state.matchedSteps.push(verified)
    state.segCallsMatched++
    advanceCompletedSegments(state, segments)
    return undefined
  }
  return 'unexpected_step_type'
}

export interface ControlledTurnEvidenceRequest {
  readonly afterStepIdx: number
  readonly endStepIdx: number
  readonly toolSegments?: readonly ToolProofSegment[]
  readonly expectInput: boolean
  readonly expectedInputText?: string
  readonly expectedInputImages?: readonly ExpectedImageContent[]
  readonly continuePromptText?: string
  readonly continuations: number
  readonly expectedAnswerText: string
}

/**
 * Verify durable evidence for a completed controlled RPC turn in
 * `steps (afterStepIdx .. endStepIdx]`, supporting mixed text+image
 * `USER_INPUT`, multi-segment tool windows, and `max_tokens` continuations.
 */
export function verifyControlledTurnEvidence(
  home: string,
  sessionId: string,
  request: ControlledTurnEvidenceRequest,
): DurableProofResult {
  if (
    !Number.isSafeInteger(request.afterStepIdx) ||
    request.afterStepIdx < -1 ||
    !Number.isSafeInteger(request.endStepIdx) ||
    request.endStepIdx <= request.afterStepIdx ||
    !Number.isSafeInteger(request.continuations) ||
    request.continuations < 0 ||
    (request.toolSegments !== undefined &&
      !areValidToolSegments(request.toolSegments))
  ) {
    return { ok: false, reason: 'invalid_range' }
  }
  if (request.continuations > 0 && request.continuePromptText === undefined) {
    return { ok: false, reason: 'missing_or_mismatched_input' }
  }
  return withReadSnapshot<DurableProofResult>(
    home,
    sessionId,
    () => ({ ok: false, reason: 'invalid_or_missing_db' }),
    () => ({ ok: false, reason: 'sqlite_error' }),
    (db, _stamp, tables) => {
      if (!tables.has('steps') || !has1529StepsColumns(stepsColumns(db))) {
        return { ok: false, reason: 'missing_tables' }
      }
      if (!rowExistsAtIdx(db, 'steps', request.endStepIdx)) {
        return { ok: false, reason: 'cursor_not_found' }
      }
      const toolState =
        request.toolSegments !== undefined
          ? createToolSegmentScanState(request.toolSegments)
          : undefined
      const state: {
        phase: 'tool_segments' | 'await_input' | 'await_planner' | 'done'
        isInitialSegment: boolean
        trailingInputMatched: boolean
        trailingInputStepIdx: number | undefined
        continuationsSeen: number
        lastAnswerStepIdx: number | undefined
      } = {
        phase:
          toolState !== undefined
            ? 'tool_segments'
            : request.expectInput
              ? 'await_input'
              : 'await_planner',
        isInitialSegment: true,
        trailingInputMatched: !request.expectInput,
        trailingInputStepIdx: undefined,
        continuationsSeen: 0,
        lastAnswerStepIdx: undefined,
      }
      const answerChunks: string[] = []
      let unrecoveredError:
        | { executionId?: string; sawInputAfter: boolean }
        | undefined
      let earlyFailure: DurableProofResult | undefined

      const scan = forEachBoundedSegmentStep(
        db,
        request.afterStepIdx + 1,
        request.endStepIdx,
        (row) => {
          if (!isTerminalAllowedInPrefix(row.status)) {
            earlyFailure = { ok: false, reason: 'non_terminal_step' }
            return false
          }
          if (state.phase === 'tool_segments') {
            const failure = scanToolSegmentRow(
              row,
              toolState!,
              request.toolSegments!,
              'controlled_turn',
            )
            if (failure !== undefined) {
              earlyFailure = { ok: false, reason: failure }
              return false
            }
            if (
              toolState!.segIdx === request.toolSegments!.length &&
              toolState!.pendingPlannerCalls === undefined
            ) {
              unrecoveredError = toolState!.unrecoveredError
              state.phase = request.expectInput
                ? 'await_input'
                : 'await_planner'
            }
            return true
          }
          if (state.phase === 'done') {
            earlyFailure = { ok: false, reason: 'trailing_step_after_answer' }
            return false
          }
          if (row.stepType === STEP_TYPE.ERROR_MESSAGE) {
            if (state.phase === 'await_input') {
              earlyFailure = { ok: false, reason: 'reordered_or_extra_step' }
              return false
            }
            const execRes = resolveErrorStepExecutionId(row)
            if (!execRes.ok) {
              earlyFailure = { ok: false, reason: 'contradictory_step_metadata' }
              return false
            }
            unrecoveredError = recordUnrecoveredError(
              unrecoveredError,
              execRes.executionId,
            )
            return true
          }
          if (row.stepType === STEP_TYPE.USER_INPUT) {
            if (state.phase !== 'await_input') {
              earlyFailure = {
                ok: false,
                reason:
                  !request.expectInput &&
                  state.isInitialSegment &&
                  state.continuationsSeen === 0
                    ? 'unexpected_user_input'
                    : 'reordered_or_extra_step',
              }
              return false
            }
            const uiRes = decodeValidatedUserInput(row, true)
            if (!uiRes.ok) {
              earlyFailure = { ok: false, reason: uiRes.reason }
              return false
            }
            if (unrecoveredError !== undefined) {
              unrecoveredError.sawInputAfter = true
            }
            if (!state.trailingInputMatched) {
              if (
                !matchesProjectedUserInput(
                  uiRes,
                  request.expectedInputText ?? '',
                  request.expectedInputImages ?? [],
                )
              ) {
                earlyFailure = { ok: false, reason: 'missing_or_mismatched_input' }
                return false
              }
              state.trailingInputMatched = true
              state.trailingInputStepIdx = uiRes.idx
            } else {
              if (
                !matchesProjectedUserInput(
                  uiRes,
                  request.continuePromptText ?? '',
                  [],
                )
              ) {
                earlyFailure = { ok: false, reason: 'missing_or_mismatched_input' }
                return false
              }
              state.continuationsSeen++
            }
            state.phase = 'await_planner'
            return true
          }
          if (
            row.stepType === STEP_TYPE.GENERIC ||
            row.stepType === STEP_TYPE.MCP_TOOL
          ) {
            earlyFailure = { ok: false, reason: 'unexpected_tool_calls' }
            return false
          }
          if (row.stepType === STEP_TYPE.PLANNER_RESPONSE) {
            if (state.phase !== 'await_planner') {
              earlyFailure = { ok: false, reason: 'reordered_or_extra_step' }
              return false
            }
            if (row.status !== STEP_STATUS.DONE) {
              earlyFailure = { ok: false, reason: 'planner_not_done' }
              return false
            }
            const decoded = decodeValidatedPlannerStep(row)
            if (!decoded.ok) {
              earlyFailure = { ok: false, reason: decoded.reason }
              return false
            }
            const { executionId, pr } = decoded
            if (pr.stopReason === undefined) {
              earlyFailure = { ok: false, reason: 'unsafe_planner_stop_reason' }
              return false
            }
            if (pr.toolCalls.length > 0 || pr.nestedToolCalls.length > 0) {
              earlyFailure = { ok: false, reason: 'unexpected_tool_calls' }
              return false
            }
            if (
              unrecoveredError !== undefined &&
              !unrecoveredError.sawInputAfter &&
              unrecoveredError.executionId === executionId
            ) {
              unrecoveredError = undefined
            }
            const answerText = extractPlannerAnswerText(pr)
            state.isInitialSegment = false
            if (state.continuationsSeen < request.continuations) {
              if (pr.stopReason !== STOP_REASON.MAX_TOKENS) {
                earlyFailure = {
                  ok: false,
                  reason: CLEAN_PLANNER_STOP_REASONS.has(pr.stopReason)
                    ? 'reordered_or_extra_step'
                    : 'unsafe_planner_stop_reason',
                }
                return false
              }
              answerChunks.push(answerText)
              state.phase = 'await_input'
              return true
            }
            if (
              pr.stopReason !== STOP_REASON.STOP_PATTERN &&
              pr.stopReason !== STOP_REASON.CONTENT_FILTER
            ) {
              earlyFailure = { ok: false, reason: 'unsafe_planner_stop_reason' }
              return false
            }
            answerChunks.push(answerText)
            state.lastAnswerStepIdx = row.idx
            state.phase = 'done'
            return true
          }
          earlyFailure = { ok: false, reason: 'unexpected_step_type' }
          return false
        },
      )
      if (!scan.ok) return { ok: false, reason: scan.reason }
      if (earlyFailure !== undefined) return earlyFailure
      if (state.phase === 'tool_segments') {
        if (toolState!.unrecoveredError !== undefined) {
          return { ok: false, reason: 'unrecovered_step_error' }
        }
        if (
          toolState!.segIdx < request.toolSegments!.length &&
          !toolState!.segInputMatched
        ) {
          return { ok: false, reason: 'missing_or_mismatched_input' }
        }
        return { ok: false, reason: 'missing_or_mismatched_tool_step' }
      }
      if (unrecoveredError !== undefined) {
        return { ok: false, reason: 'unrecovered_step_error' }
      }
      if (state.phase !== 'done' || state.lastAnswerStepIdx === undefined) {
        if (
          state.phase === 'await_input' &&
          (!state.trailingInputMatched ||
            state.continuationsSeen < request.continuations)
        ) {
          return { ok: false, reason: 'missing_or_mismatched_input' }
        }
        return { ok: false, reason: 'missing_completed_answer' }
      }
      if (state.continuationsSeen !== request.continuations) {
        return { ok: false, reason: 'missing_or_mismatched_input' }
      }
      if (answerChunks.join('').trim() !== request.expectedAnswerText.trim()) {
        return { ok: false, reason: 'answer_text_mismatch' }
      }

      const inputStepIdx =
        toolState?.leadingInputStepIdx ?? state.trailingInputStepIdx
      return {
        ok: true,
        answerStepIdx: state.lastAnswerStepIdx,
        ...(inputStepIdx !== undefined ? { inputStepIdx } : {}),
      }
    },
  )
}

function segmentExpectsInput(segment: DurableTurnSegmentProof): boolean {
  return (
    segment.expectedInputTexts !== undefined ||
    segment.expectedInputImages !== undefined
  )
}

interface CollectedDurableSegment {
  readonly turnState: {
    phase: 'await_input' | 'await_planner' | 'await_tools' | 'done'
    pendingPlannerCalls?: readonly {
      id?: string
      name?: string
      argumentsJson?: string
    }[]
    pendingExecutedTools: VerifiedToolStep[]
  }
  readonly userInputs: readonly {
    idx: number
    texts: readonly string[]
    images: readonly VerifiedImageEntry[]
  }[]
  readonly lastAnswer:
    | {
        idx: number
        text: string
        stopReason: number
        toolCalls: readonly { id?: string; name?: string; argumentsJson?: string }[]
      }
    | undefined
  readonly unrecoveredError:
    | { executionId?: string; sawInputAfter: boolean }
    | undefined
  readonly executedTools: readonly VerifiedToolStep[]
  readonly sawUnpairedExecutedTools: boolean
}

function verifyCollectedDurableSegment(
  request: DurableTurnSegmentProof,
  collected: CollectedDurableSegment,
): DurableProofResult {
  const {
    turnState,
    userInputs,
    lastAnswer,
    unrecoveredError,
    executedTools,
    sawUnpairedExecutedTools,
  } = collected
  const expectsInput = segmentExpectsInput(request)

  if (
    lastAnswer !== undefined &&
    lastAnswer.toolCalls.length > 0 &&
    ((request.expectedToolCalls?.length ?? 0) === 0 ||
      request.expectedAnswerText !== undefined ||
      request.requireNonEmptyAnswerText === true)
  ) {
    return { ok: false, reason: 'unexpected_tool_calls' }
  }
  if (sawUnpairedExecutedTools) {
    return { ok: false, reason: 'missing_or_mismatched_tool_proof' }
  }

  if (turnState.phase === 'await_tools') {
    if (turnState.pendingExecutedTools.length > 0) {
      if (
        turnState.pendingPlannerCalls === undefined ||
        !reconcilePendingPlannerCalls(
          turnState.pendingPlannerCalls,
          turnState.pendingExecutedTools,
        )
      ) {
        return { ok: false, reason: 'missing_or_mismatched_tool_proof' }
      }
    } else if (executedTools.length > 0) {
      return { ok: false, reason: 'missing_or_mismatched_tool_proof' }
    }
  }

  if (unrecoveredError !== undefined) {
    return { ok: false, reason: 'unrecovered_step_error' }
  }

  let inputStepIdx: number | undefined
  if (expectsInput) {
    if (userInputs.length !== 1) {
      return { ok: false, reason: 'missing_or_mismatched_input' }
    }
    const ui = userInputs[0]!
    if (
      !matchesExpectedUserInput(
        ui,
        request.expectedInputTexts,
        request.expectedInputImages,
      )
    ) {
      return { ok: false, reason: 'missing_or_mismatched_input' }
    }
    inputStepIdx = ui.idx
  } else if (userInputs.length > 0) {
    return { ok: false, reason: 'unexpected_user_input' }
  }

  if (lastAnswer === undefined) {
    return { ok: false, reason: 'missing_completed_answer' }
  }
  if (
    request.expectedAnswerText !== undefined &&
    lastAnswer.text.trim() !== request.expectedAnswerText.trim()
  ) {
    return { ok: false, reason: 'answer_text_mismatch' }
  }
  if (
    request.requireNonEmptyAnswerText &&
    lastAnswer.text.trim().length === 0
  ) {
    return { ok: false, reason: 'empty_answer_text' }
  }

  const expectedTools = request.expectedToolCalls ?? []
  const needsExecutedResult = expectedTools.some(
    (e) =>
      e.requireResult ||
      e.expectedResultText !== undefined ||
      e.expectedResultImages !== undefined ||
      e.isError !== undefined,
  )
  if (expectedTools.length === 0) {
    if (executedTools.length > 0 || lastAnswer.toolCalls.length > 0) {
      return { ok: false, reason: 'unexpected_tool_calls' }
    }
  } else if (executedTools.length > 0 || needsExecutedResult) {
    if (executedTools.length !== expectedTools.length) {
      return { ok: false, reason: 'missing_or_mismatched_tool_proof' }
    }
    for (let i = 0; i < expectedTools.length; i++) {
      if (!matchToolCallProof(executedTools[i]!, expectedTools[i]!)) {
        return { ok: false, reason: 'missing_or_mismatched_tool_proof' }
      }
    }
  } else {
    if (
      !isToolCallPlannerStep(
        lastAnswer.stopReason,
        lastAnswer.toolCalls.length,
      ) ||
      lastAnswer.toolCalls.length !== expectedTools.length
    ) {
      return { ok: false, reason: 'missing_or_mismatched_tool_proof' }
    }
    for (let i = 0; i < expectedTools.length; i++) {
      const tc = lastAnswer.toolCalls[i]!
      const expected = expectedTools[i]!
      if (!tc.name || tc.name !== expected.name) {
        return { ok: false, reason: 'missing_or_mismatched_tool_proof' }
      }
      if (tc.id !== undefined && tc.id.length === 0) {
        return { ok: false, reason: 'missing_or_mismatched_tool_proof' }
      }
      if (
        expected.agyToolCallId !== undefined &&
        tc.id !== expected.agyToolCallId
      ) {
        return { ok: false, reason: 'missing_or_mismatched_tool_proof' }
      }
      if (
        tc.argumentsJson !== undefined &&
        canonicalArgumentsDigest(tc.argumentsJson) === null
      ) {
        return { ok: false, reason: 'missing_or_mismatched_tool_proof' }
      }
      if (expected.argumentsJson !== undefined) {
        const expectedDigest = canonicalArgumentsDigest(expected.argumentsJson)
        const actualDigest = canonicalArgumentsDigest(tc.argumentsJson)
        if (!expectedDigest || !actualDigest || actualDigest !== expectedDigest) {
          return { ok: false, reason: 'missing_or_mismatched_tool_proof' }
        }
      }
    }
  }

  return {
    ok: true,
    answerStepIdx: lastAnswer.idx,
    ...(inputStepIdx !== undefined ? { inputStepIdx } : {}),
  }
}

/**
 * Independently verify durable user input (including exact image content),
 * completed clean answer (`status=3`, safe clean `stop_reason`), and correlated
 * tool calls/results in `steps (afterStepIdx .. endStepIdx]` (e.g. for legacy v1
 * checkpoints lacking `trajectoryDigest`).
 */
export function verifyDurableTurnProof(
  home: string,
  sessionId: string,
  request: DurableTurnProofRequest,
): DurableProofResult {
  if (
    !Number.isSafeInteger(request.afterStepIdx) ||
    request.afterStepIdx < -1 ||
    !Number.isSafeInteger(request.endStepIdx) ||
    request.endStepIdx <= request.afterStepIdx
  ) {
    return { ok: false, reason: 'invalid_range' }
  }
  const segments: readonly DurableTurnSegmentProof[] =
    request.segments !== undefined ? request.segments : [request]
  if (segments.length === 0) {
    return { ok: false, reason: 'invalid_range' }
  }
  for (const seg of segments) {
    if (
      (seg.expectedInputTexts?.length ?? 0) > 0 &&
      (seg.expectedInputImages?.length ?? 0) > 0
    ) {
      return { ok: false, reason: 'ambiguous_mixed_input_order' }
    }
  }
  return withReadSnapshot<DurableProofResult>(
    home,
    sessionId,
    () => ({ ok: false, reason: 'invalid_or_missing_db' }),
    () => ({ ok: false, reason: 'sqlite_error' }),
    (db, _stamp, tables) => {
      if (!tables.has('steps') || !has1529StepsColumns(stepsColumns(db))) {
        return { ok: false, reason: 'missing_tables' }
      }
      if (!rowExistsAtIdx(db, 'steps', request.endStepIdx)) {
        return { ok: false, reason: 'cursor_not_found' }
      }
      let segmentIndex = 0
      const createSegmentState = (seg: DurableTurnSegmentProof) => ({
        turnState: {
          phase: (segmentExpectsInput(seg) ? 'await_input' : 'await_planner') as
            | 'await_input'
            | 'await_planner'
            | 'await_tools'
            | 'done',
          pendingPlannerCalls: undefined as
            | readonly { id?: string; name?: string; argumentsJson?: string }[]
            | undefined,
          pendingExecutedTools: [] as VerifiedToolStep[],
        },
        userInputs: [] as Array<{
          idx: number
          texts: readonly string[]
          images: readonly VerifiedImageEntry[]
        }>,
        lastAnswer: undefined as
          | {
              idx: number
              text: string
              stopReason: number
              toolCalls: readonly { id?: string; name?: string; argumentsJson?: string }[]
            }
          | undefined,
        unrecoveredError: undefined as
          | { executionId?: string; sawInputAfter: boolean }
          | undefined,
        executedTools: [] as VerifiedToolStep[],
        sawUnpairedExecutedTools: false,
      })
      let segState = createSegmentState(segments[0]!)
      let firstInputStepIdx: number | undefined
      let earlyFailure: DurableProofResult | undefined

      const scan = forEachBoundedSegmentStep(
        db,
        request.afterStepIdx + 1,
        request.endStepIdx,
        (row) => {
          const {
            turnState,
            userInputs,
            executedTools,
          } = segState
          if (!isTerminalAllowedInPrefix(row.status)) {
            earlyFailure = { ok: false, reason: 'non_terminal_step' }
            return false
          }
          if (turnState.phase === 'done') {
            earlyFailure = { ok: false, reason: 'trailing_step_after_answer' }
            return false
          }
          if (row.stepType === STEP_TYPE.ERROR_MESSAGE) {
            if (turnState.phase === 'await_input') {
              earlyFailure = { ok: false, reason: 'reordered_or_extra_step' }
              return false
            }
            const execRes = resolveErrorStepExecutionId(row)
            if (!execRes.ok) {
              earlyFailure = { ok: false, reason: 'contradictory_step_metadata' }
              return false
            }
            segState.unrecoveredError = recordUnrecoveredError(
              segState.unrecoveredError,
              execRes.executionId,
            )
            return true
          }
          if (row.stepType === STEP_TYPE.USER_INPUT) {
            if (turnState.phase !== 'await_input') {
              earlyFailure = { ok: false, reason: 'reordered_or_extra_step' }
              return false
            }
            const uiRes = decodeValidatedUserInput(row)
            if (!uiRes.ok) {
              earlyFailure = { ok: false, reason: uiRes.reason }
              return false
            }
            if (segState.unrecoveredError !== undefined) {
              segState.unrecoveredError.sawInputAfter = true
            }
            userInputs.push({
              idx: uiRes.idx,
              texts: uiRes.texts,
              images: uiRes.images,
            })
            turnState.phase = 'await_planner'
            return true
          }
          if (
            row.stepType === STEP_TYPE.GENERIC ||
            row.stepType === STEP_TYPE.MCP_TOOL
          ) {
            if (turnState.phase === 'await_input') {
              earlyFailure = { ok: false, reason: 'reordered_or_extra_step' }
              return false
            }
            const verifiedTool = extractVerifiedToolStep(row)
            if (verifiedTool === null) {
              earlyFailure = { ok: false, reason: 'undecodable_or_invalid_tool_step' }
              return false
            }
            if (
              verifiedTool.requiresPrecedingPlanner &&
              turnState.phase !== 'await_tools'
            ) {
              earlyFailure = {
                ok: false,
                reason: 'missing_or_mismatched_tool_proof',
              }
              return false
            }
            executedTools.push(verifiedTool)
            if (turnState.phase === 'await_tools') {
              if (
                turnState.pendingPlannerCalls === undefined ||
                turnState.pendingExecutedTools.length >=
                  turnState.pendingPlannerCalls.length
              ) {
                earlyFailure = {
                  ok: false,
                  reason: 'missing_or_mismatched_tool_proof',
                }
                return false
              }
              turnState.pendingExecutedTools.push(verifiedTool)
            }
            return true
          }
          if (row.stepType === STEP_TYPE.PLANNER_RESPONSE) {
            if (turnState.phase === 'await_input') {
              earlyFailure = { ok: false, reason: 'reordered_or_extra_step' }
              return false
            }
            if (row.status !== STEP_STATUS.DONE) {
              earlyFailure = { ok: false, reason: 'planner_not_done' }
              return false
            }
            const decoded = decodeValidatedPlannerStep(row)
            if (!decoded.ok) {
              earlyFailure = { ok: false, reason: decoded.reason }
              return false
            }
            const { executionId, pr } = decoded
            const execRes = { executionId }
            if (
              pr.stopReason === undefined ||
              !CLEAN_PLANNER_STOP_REASONS.has(pr.stopReason)
            ) {
              earlyFailure = { ok: false, reason: 'unsafe_planner_stop_reason' }
              return false
            }
            if (turnState.phase === 'await_tools') {
              if (
                turnState.pendingPlannerCalls === undefined ||
                !reconcilePendingPlannerCalls(
                  turnState.pendingPlannerCalls,
                  turnState.pendingExecutedTools,
                )
              ) {
                earlyFailure = {
                  ok: false,
                  reason: 'missing_or_mismatched_tool_proof',
                }
                return false
              }
              turnState.pendingPlannerCalls = undefined
              turnState.pendingExecutedTools = []
            }
            if (
              segState.unrecoveredError !== undefined &&
              !segState.unrecoveredError.sawInputAfter &&
              segState.unrecoveredError.executionId === execRes.executionId
            ) {
              segState.unrecoveredError = undefined
            }
            const answerText = extractPlannerAnswerText(pr)
            const toolCalls =
              pr.toolCalls.length > 0 ? pr.toolCalls : pr.nestedToolCalls
            const isToolCallStep = isToolCallPlannerStep(
              pr.stopReason,
              toolCalls.length,
            )
            if (isToolCallStep) {
              if (toolCalls.length === 0) {
                earlyFailure = {
                  ok: false,
                  reason: 'missing_or_mismatched_tool_proof',
                }
                return false
              }
              if (
                turnState.phase === 'await_planner' &&
                executedTools.length > 0
              ) {
                segState.sawUnpairedExecutedTools = true
              }
            } else if (
              pr.toolCalls.length > 0 ||
              pr.nestedToolCalls.length > 0
            ) {
              earlyFailure = { ok: false, reason: 'unexpected_tool_calls' }
              return false
            }
            segState.lastAnswer = {
              idx: row.idx,
              text: answerText,
              stopReason: pr.stopReason,
              toolCalls,
            }
            if (isToolCallStep) {
              turnState.pendingPlannerCalls = toolCalls
              turnState.pendingExecutedTools = []
              turnState.phase = 'await_tools'
            } else {
              turnState.pendingPlannerCalls = undefined
              turnState.pendingExecutedTools = []
              turnState.phase = 'done'
              if (segmentIndex < segments.length - 1) {
                const segRes = verifyCollectedDurableSegment(
                  segments[segmentIndex]!,
                  segState,
                )
                if (!segRes.ok) {
                  earlyFailure = segRes
                  return false
                }
                if (segmentIndex === 0) {
                  firstInputStepIdx = segRes.inputStepIdx
                }
                segmentIndex++
                segState = createSegmentState(segments[segmentIndex]!)
              }
            }
            return true
          }
          earlyFailure = { ok: false, reason: 'unexpected_step_type' }
          return false
        },
      )
      if (!scan.ok) return { ok: false, reason: scan.reason }
      if (earlyFailure !== undefined) return earlyFailure

      const finalRes = verifyCollectedDurableSegment(
        segments[segmentIndex]!,
        segState,
      )
      if (!finalRes.ok) return finalRes
      if (segmentIndex !== segments.length - 1) {
        return { ok: false, reason: 'missing_completed_answer' }
      }
      const inputStepIdx =
        segmentIndex === 0 ? finalRes.inputStepIdx : firstInputStepIdx
      return {
        ok: true,
        answerStepIdx: finalRes.answerStepIdx,
        ...(inputStepIdx !== undefined ? { inputStepIdx } : {}),
      }
    },
  )
}

/**
 * Verify one or more delivered tool-call segments over `steps [fromStepIdx .. toStepIdx]`,
 * returning `proven` at a closed planner boundary, `in_progress` inside an open
 * multi-call `PLANNER_RESPONSE` prefix, or `mismatch` on any discrepancy.
 */
export function verifyToolBatchWindow(
  home: string,
  sessionId: string,
  request: ToolBatchWindowRequest,
): ToolBatchWindowResult {
  if (
    !Number.isSafeInteger(request.fromStepIdx) ||
    request.fromStepIdx < 0 ||
    !Number.isSafeInteger(request.toStepIdx) ||
    request.toStepIdx < request.fromStepIdx ||
    !areValidToolSegments(request.segments)
  ) {
    return { status: 'mismatch', reason: 'invalid_args' }
  }
  return withReadSnapshot<ToolBatchWindowResult>(
    home,
    sessionId,
    () => ({ status: 'mismatch', reason: 'invalid_or_missing_db' }),
    () => ({ status: 'mismatch', reason: 'sqlite_error' }),
    (db, _stamp, tables) => {
      if (!tables.has('steps') || !has1529StepsColumns(stepsColumns(db))) {
        return { status: 'mismatch', reason: 'missing_tables' }
      }
      if (!rowExistsAtIdx(db, 'steps', request.toStepIdx)) {
        return { status: 'mismatch', reason: 'cursor_not_found' }
      }

      const state = createToolSegmentScanState(request.segments)
      let earlyFailure: ToolBatchWindowResult | undefined

      const scan = forEachBoundedSegmentStep(
        db,
        request.fromStepIdx,
        request.toStepIdx,
        (row) => {
          const failure = scanToolSegmentRow(
            row,
            state,
            request.segments,
            'batch_window',
          )
          if (failure !== undefined) {
            earlyFailure = { status: 'mismatch', reason: failure }
            return false
          }
          return true
        },
      )
      if (!scan.ok) return { status: 'mismatch', reason: scan.reason }
      if (earlyFailure !== undefined) return earlyFailure

      if (state.unrecoveredError !== undefined) {
        return { status: 'mismatch', reason: 'unrecovered_step_error' }
      }
      if (state.segIdx < request.segments.length) {
        if (!state.segInputMatched) {
          return { status: 'mismatch', reason: 'missing_or_mismatched_input' }
        }
        return { status: 'mismatch', reason: 'missing_or_mismatched_tool_step' }
      }
      if (state.pendingPlannerCalls === undefined) {
        const batchEndStepIdx = state.matchedSteps.reduce(
          (max, step) => Math.max(max, step.idx),
          request.fromStepIdx - 1,
        )
        return {
          status: 'proven',
          batchEndStepIdx,
          matchedSteps: state.matchedSteps,
          ...(state.leadingInputStepIdx !== undefined
            ? { leadingInputStepIdx: state.leadingInputStepIdx }
            : {}),
        }
      }
      if (
        state.pendingExecutedTools.length > 0 &&
        state.pendingExecutedTools.length < state.pendingPlannerCalls.length &&
        !state.sawTrailingPlainPlanner
      ) {
        return {
          status: 'in_progress',
          matchedSteps: state.matchedSteps,
          pendingPlannerRemaining:
            state.pendingPlannerCalls.length -
            state.pendingExecutedTools.length,
        }
      }
      return { status: 'mismatch', reason: 'missing_or_mismatched_tool_step' }
    },
  )
}
