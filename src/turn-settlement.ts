/**
 * Pure §3 segment settlement, error specificity, and terminal settlement helpers.
 * @module pi-agy-acp/turn-settlement
 */

import { LlmError } from './protocol.ts'
import {
  classifyFailure,
  failureSpecificityRank,
  type ClassifiedFailure,
} from './failure-classify.ts'
import type { SegmentState, SessionTurnData } from './session-db.ts'
import type { SessionCursors } from './session-sqlite.ts'
import { STEP_STATUS, STEP_TYPE, STOP_REASON } from './trajectory-proof.ts'

export type SegmentSettlementKind =
  | 'aborted'
  | 'error'
  | 'tool_use'
  | 'continue'
  | 'length'
  | 'stop'

/** Pure §3 settlement outcome for one prompt segment or terminal turn boundary. */
export interface SegmentSettlement {
  readonly kind: SegmentSettlementKind
  readonly error?: LlmError
  readonly canBecomeCleanCheckpoint: boolean
  readonly needsIsolation: boolean
  readonly reachedModel: boolean
  readonly hasSubstantiveOutput: boolean
  readonly hasThinking: boolean
  readonly dbUnreadable: boolean
  readonly segmentState?: SegmentState
  readonly evidenceCursors?: SessionCursors
}

/** Pure observation facts collected before running {@link settleSegment}. */
export interface SegmentObservation {
  readonly aborted: boolean
  readonly rpcStopReason?: string
  readonly rpcError?: LlmError
  readonly stallError?: LlmError
  readonly turnData?: SessionTurnData
  readonly dbPathKind: 'ok' | 'missing' | 'invalid'
  readonly preCursorsUnavailable?: boolean
  readonly hasPendingToolBatch: boolean
  readonly toolBatchPublished?: boolean
  readonly segmentHasSubstantiveText: boolean
  readonly segmentHasBannerText: boolean
  readonly segmentHasThinking: boolean
  readonly segmentHasToolCall: boolean
  readonly stepHasSubstantiveText: boolean
  readonly stepHasToolCall: boolean
  readonly continuations: number
  readonly maxContinuations: number
  readonly outOfOrderObserved: boolean
}

/** Turn-level facts needed to compute terminal abort/failure settlements. */
export interface TurnTerminalFacts {
  readonly outOfOrderObserved: boolean
  readonly segmentPublishedToolCall: boolean
  readonly segmentHasSubstantiveText: boolean
  readonly segmentHasBannerText: boolean
  readonly segmentHasThinking: boolean
  readonly segmentHasToolCall: boolean
  readonly stepHasSubstantiveText: boolean
  readonly stepHasToolCall: boolean
  readonly stepHasThinking: boolean
}

function errorSpecificityRank(err: LlmError): number {
  return failureSpecificityRank(err.kind)
}

function isSameCauseError(a: LlmError, b: LlmError): boolean {
  return (
    a.code === b.code &&
    a.kind === b.kind &&
    a.disposition === b.disposition
  )
}

function pickMoreSpecificError(
  candidates: readonly (LlmError | undefined)[],
): LlmError | undefined {
  let best: LlmError | undefined
  let bestRank = -1
  for (const candidate of candidates) {
    if (candidate === undefined) continue
    const rank = errorSpecificityRank(candidate)
    if (best === undefined || rank > bestRank) {
      best = candidate
      bestRank = rank
    }
  }
  if (best === undefined) return undefined
  let retryAfterSeconds = best.retryAfterSeconds
  let resetTimestamp = best.resetTimestamp
  for (const candidate of candidates) {
    if (candidate === undefined || candidate === best) continue
    if (!isSameCauseError(best, candidate)) continue
    if (
      retryAfterSeconds === undefined &&
      candidate.retryAfterSeconds !== undefined
    ) {
      retryAfterSeconds = candidate.retryAfterSeconds
    }
    if (
      resetTimestamp === undefined &&
      candidate.resetTimestamp !== undefined
    ) {
      resetTimestamp = candidate.resetTimestamp
    }
  }
  if (
    retryAfterSeconds === best.retryAfterSeconds &&
    resetTimestamp === best.resetTimestamp
  ) {
    return best
  }
  return new LlmError(best.message, best.code, {
    ...(best.kind !== undefined ? { kind: best.kind } : {}),
    ...(best.disposition !== undefined
      ? { disposition: best.disposition }
      : {}),
    ...(retryAfterSeconds !== undefined ? { retryAfterSeconds } : {}),
    ...(resetTimestamp !== undefined ? { resetTimestamp } : {}),
    ...(best.needsRebuild !== undefined
      ? { needsRebuild: best.needsRebuild }
      : {}),
    ...(best.poisonedSignature !== undefined
      ? { poisonedSignature: best.poisonedSignature }
      : {}),
    ...(best.cause !== undefined ? { cause: best.cause } : {}),
  })
}

function isConfirmedStopReason(stopReason: string | undefined): boolean {
  return (
    stopReason === 'cancelled' ||
    stopReason === 'end_turn' ||
    stopReason === 'max_tokens' ||
    stopReason === 'refusal'
  )
}

function isErrorIsolationRequired(
  errors: readonly (LlmError | undefined)[],
  obs: Pick<
    SegmentObservation,
    'rpcStopReason' | 'outOfOrderObserved' | 'stallError' | 'toolBatchPublished'
  >,
): boolean {
  if (
    obs.outOfOrderObserved ||
    obs.stallError !== undefined ||
    obs.toolBatchPublished === true
  ) {
    return true
  }
  if (
    errors.some(
      (e) =>
        e !== undefined &&
        (e.needsRebuild === true || e.disposition === 'stale_session'),
    )
  ) {
    return true
  }
  if (
    obs.rpcStopReason === 'cancelled' ||
    (obs.rpcStopReason !== undefined &&
      !isConfirmedStopReason(obs.rpcStopReason))
  ) {
    return true
  }
  if (obs.rpcStopReason === undefined) {
    return errors.some(
      (e) =>
        e !== undefined &&
        (e.kind === 'network_error' ||
          e.kind === 'stream_incomplete' ||
          e.kind === 'timeout' ||
          e.kind === 'disposed'),
    )
  }
  return false
}

function hasSegmentReachedModel(
  obs: Pick<
    SegmentObservation,
    | 'segmentHasSubstantiveText'
    | 'segmentHasBannerText'
    | 'segmentHasThinking'
    | 'segmentHasToolCall'
  >,
  turnData?: SessionTurnData,
): boolean {
  return (
    obs.segmentHasSubstantiveText ||
    obs.segmentHasBannerText ||
    obs.segmentHasThinking ||
    obs.segmentHasToolCall ||
    turnData?.reachedModel === true
  )
}

function emptyResponseError(): LlmError {
  return new LlmError(
    'Antigravity returned an empty response',
    'EMPTY_RESPONSE',
    { kind: 'empty_response', disposition: 'transient' },
  )
}

function streamIncompleteError(): LlmError {
  return new LlmError(
    'Antigravity network error: stream ended without a finish event',
    'TRANSPORT',
    { kind: 'stream_incomplete', disposition: 'transient' },
  )
}

export function toLlmError(classified: ClassifiedFailure): LlmError {
  return new LlmError(classified.message, classified.code, {
    kind: classified.kind,
    disposition: classified.disposition,
    ...(classified.retryAfterSeconds !== undefined
      ? { retryAfterSeconds: classified.retryAfterSeconds }
      : {}),
    ...(classified.resetTimestamp !== undefined
      ? { resetTimestamp: classified.resetTimestamp }
      : {}),
    ...(classified.needsRebuild !== undefined
      ? { needsRebuild: classified.needsRebuild }
      : {}),
    ...(classified.poisonedSignature !== undefined
      ? { poisonedSignature: classified.poisonedSignature }
      : {}),
  })
}

/**
 * Pure §3 single settlement decision function for one prompt segment.
 * Enforces strict priority order:
 * 1. Explicit local abort/cancel
 * 2. Unrecovered SQLite 17 / RPC failure / stream disconnect / timeout / stall (more specific wins)
 * 3. Live pending pre-publication MCP batch -> toolUse
 * 4. Legal max_tokens -> continue / length (or empty when lacking content and MAX_TOKENS proof)
 * 5. end_turn with substantive output, or explicit refusal with displayable text -> stop
 * 6. Remote unexpected cancelled / protocol limits / unknown or missing stop / empty -> error
 */
export function settleSegment(obs: SegmentObservation): SegmentSettlement {
  const reachedModel = hasSegmentReachedModel(obs, obs.turnData)
  const hasSubstantiveOutput = obs.stepHasSubstantiveText || obs.stepHasToolCall
  const hasThinking = obs.segmentHasThinking
  const segmentState = obs.turnData?.segmentState
  const dbUnreadable =
    obs.dbPathKind !== 'missing' &&
    (obs.preCursorsUnavailable === true ||
      obs.turnData === undefined ||
      segmentState === 'missing_tables' ||
      segmentState === 'truncated_or_undecodable')
  const evidenceCursors = dbUnreadable ? undefined : obs.turnData?.cursors
  const base = {
    canBecomeCleanCheckpoint: false,
    needsIsolation: obs.outOfOrderObserved,
    reachedModel,
    hasSubstantiveOutput,
    hasThinking,
    dbUnreadable,
    ...(segmentState !== undefined ? { segmentState } : {}),
    ...(evidenceCursors !== undefined ? { evidenceCursors } : {}),
  } as const

  // 1. Explicit user signal or local cancellation only.
  if (obs.aborted) {
    return {
      ...base,
      kind: 'aborted',
      needsIsolation:
        obs.outOfOrderObserved || !isConfirmedStopReason(obs.rpcStopReason),
    }
  }

  // 2. Unrecovered step_type=17, RPC failure, stream disconnect, stall/timeout, or ended post-publication handoff.
  const normalizeReachedModel404 = (
    err: LlmError | undefined,
  ): LlmError | undefined => {
    if (
      !reachedModel ||
      err === undefined ||
      err.kind !== 'model_not_found'
    ) {
      return err
    }
    return new LlmError(
      'Antigravity upstream stream returned 404 after reaching the model',
      'SERVER',
      {
        kind: 'transient_not_found',
        disposition: 'transient',
      },
    )
  }
  const hiddenLlm = normalizeReachedModel404(
    obs.turnData?.hiddenError !== undefined
      ? toLlmError(obs.turnData.hiddenError)
      : undefined,
  )
  const normalizedRpcError = normalizeReachedModel404(
    obs.rpcError !== undefined &&
    (obs.rpcError.kind === 'aborted' ||
      obs.rpcError.code === 'ABORTED' ||
      obs.rpcError.disposition === 'aborted')
      ? streamIncompleteError()
      : obs.rpcError,
  )
  const specificError = pickMoreSpecificError([
    hiddenLlm,
    normalizedRpcError,
    normalizeReachedModel404(obs.stallError),
  ])
  if (specificError !== undefined) {
    return {
      ...base,
      kind: 'error',
      error: specificError,
      needsIsolation: isErrorIsolationRequired(
        [specificError, normalizedRpcError],
        obs,
      ),
    }
  }
  if (obs.hasPendingToolBatch && obs.toolBatchPublished === true) {
    return {
      ...base,
      kind: 'error',
      needsIsolation: true,
      error: new LlmError(
        'Antigravity ACP prompt ended before parked tool results were delivered',
        'TRANSPORT',
        { kind: 'stream_incomplete', disposition: 'transient' },
      ),
    }
  }

  // 3. Valid pending pre-publication MCP batch (never clean checkpoint).
  if (obs.hasPendingToolBatch) {
    return { ...base, kind: 'tool_use' }
  }

  // 4. Legal max_tokens continuation or length cap (latest segment text or DONE 15 MAX_TOKENS).
  if (obs.rpcStopReason === 'max_tokens') {
    const lastStep = obs.turnData?.lastSignificantStep
    const hasLengthEvidence =
      lastStep?.stepType === STEP_TYPE.PLANNER_RESPONSE &&
      lastStep.status === STEP_STATUS.DONE &&
      lastStep.stopReason === STOP_REASON.MAX_TOKENS
    if (!obs.segmentHasSubstantiveText && !hasLengthEvidence) {
      return {
        ...base,
        kind: 'error',
        error: emptyResponseError(),
      }
    }
    return {
      ...base,
      kind: obs.continuations < obs.maxContinuations ? 'continue' : 'length',
    }
  }

  // 5. end_turn with substantive text, or explicit refusal with displayable text in this segment.
  if (obs.rpcStopReason === 'end_turn') {
    if (obs.stepHasSubstantiveText) {
      const lastStep = obs.turnData?.lastSignificantStep
      const cleanPlannerStep =
        obs.dbPathKind === 'ok' &&
        !dbUnreadable &&
        segmentState === 'complete' &&
        obs.segmentHasSubstantiveText &&
        lastStep?.stepType === STEP_TYPE.PLANNER_RESPONSE &&
        lastStep.status === STEP_STATUS.DONE &&
        (lastStep.stopReason === STOP_REASON.STOP_PATTERN ||
          lastStep.stopReason === STOP_REASON.CONTENT_FILTER)
      return {
        ...base,
        kind: 'stop',
        canBecomeCleanCheckpoint: !obs.outOfOrderObserved && cleanPlannerStep,
      }
    }
    return {
      ...base,
      kind: 'error',
      error: emptyResponseError(),
    }
  }

  if (obs.rpcStopReason === 'refusal') {
    if (obs.segmentHasSubstantiveText) {
      return { ...base, kind: 'stop' }
    }
    return {
      ...base,
      kind: 'error',
      error: new LlmError('Antigravity refused the request', 'REFUSAL', {
        kind: 'refusal',
        disposition: 'permanent',
      }),
    }
  }

  // 6. Remote cancelled without local abort, or unknown / missing / limit stopReason.
  if (obs.rpcStopReason === 'cancelled') {
    return {
      ...base,
      kind: 'error',
      needsIsolation: true,
      error: streamIncompleteError(),
    }
  }

  return {
    ...base,
    kind: 'error',
    needsIsolation: true,
    error: new LlmError(
      'Antigravity ACP configuration or protocol error',
      'PROVIDER_ERROR',
      { kind: 'config_error', disposition: 'permanent' },
    ),
  }
}

/** Build the fallback terminal settlement for a locally abandoned turn. */
export function settleTurnAbort(facts: TurnTerminalFacts): SegmentSettlement {
  return {
    kind: 'aborted',
    canBecomeCleanCheckpoint: false,
    needsIsolation: facts.outOfOrderObserved,
    reachedModel: hasSegmentReachedModel(facts),
    hasSubstantiveOutput: facts.stepHasSubstantiveText || facts.stepHasToolCall,
    hasThinking: facts.stepHasThinking,
    dbUnreadable: false,
  }
}

/** Classify an immediate turn failure and build its fallback terminal settlement. */
export function settleTurnFailure(
  error: Error,
  facts: TurnTerminalFacts,
): { readonly llm: LlmError; readonly settlement: SegmentSettlement } {
  const reachedModel = hasSegmentReachedModel(facts)
  const llm =
    error instanceof LlmError
      ? error
      : toLlmError(
          classifyFailure({
            source: 'error',
            errorName: error.name,
            message: error.message,
            reachedModel,
            runtimeDisposing: false,
          }),
        )
  return {
    llm,
    settlement: {
      kind: 'error',
      error: llm,
      canBecomeCleanCheckpoint: false,
      needsIsolation: isErrorIsolationRequired([llm], {
        rpcStopReason: undefined,
        outOfOrderObserved: facts.outOfOrderObserved,
        stallError: undefined,
        toolBatchPublished: facts.segmentPublishedToolCall,
      }),
      reachedModel,
      hasSubstantiveOutput:
        facts.stepHasSubstantiveText || facts.stepHasToolCall,
      hasThinking: facts.stepHasThinking,
      dbUnreadable: false,
    },
  }
}
