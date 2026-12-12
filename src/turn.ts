/**
 * Per-turn ACP prompt state, token-usage normalization, and Pi stream pump.
 *
 * With `no-mcp-timeout.json` and `no-retry-notices.json` active natively in
 * `agy.exe`, this module owns only clean streaming, parallel tool-call parking,
 * long-decode continuation, and single-call usage normalization.
 * @module pi-agy-acp/turn
 */

import { randomBytes } from 'node:crypto'
import {
  LlmError,
  type ContentBlock,
  type StreamChunk,
  type TokenUsage,
} from './protocol.ts'
import type { AcpPromptResult, AcpSessionUpdate } from './acp-process.ts'
import type { BridgeToolResult } from './mcp-bridge.ts'
import {
  classifyFailure,
  failureSpecificityRank,
  type ClassifiedFailure,
  type SegmentState,
  type SessionCursors,
  type SessionTurnData,
} from './session-db.ts'
import { SegmentTextObserver, StreamTextFilter } from './stream-text.ts'
import { STEP_STATUS, STEP_TYPE, STOP_REASON } from './trajectory-proof.ts'
import { AsyncQueue, deferred, type Deferred } from './util.ts'

/** One MCP `tools/call` waiting on Pi to execute the tool. */
export interface ParkedCall {
  readonly id: string
  readonly name: string
  readonly arguments: Record<string, unknown>
  readonly wireName?: string
  readonly wireArguments?: Record<string, unknown>
  readonly result: Deferred<BridgeToolResult>
}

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
  const reachedModel =
    obs.segmentHasSubstantiveText ||
    obs.segmentHasBannerText ||
    obs.segmentHasThinking ||
    obs.segmentHasToolCall ||
    obs.turnData?.reachedModel === true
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
      ? new LlmError(
          'Antigravity network error: stream ended without a finish event',
          'TRANSPORT',
          { kind: 'stream_incomplete', disposition: 'transient' },
        )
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
        error: new LlmError(
          'Antigravity returned an empty response',
          'EMPTY_RESPONSE',
          { kind: 'empty_response', disposition: 'transient' },
        ),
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
      error: new LlmError(
        'Antigravity returned an empty response',
        'EMPTY_RESPONSE',
        { kind: 'empty_response', disposition: 'transient' },
      ),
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
      error: new LlmError(
        'Antigravity network error: stream ended without a finish event',
        'TRANSPORT',
        { kind: 'stream_incomplete', disposition: 'transient' },
      ),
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

/** Events pushed into a turn while `session/prompt` runs. */
export type TurnEvent =
  | { type: 'text'; text: string }
  | { type: 'thought'; text: string }
  | { type: 'park'; call: ParkedCall }
  | { type: 'revoke'; id: string }
  | {
      type: 'done'
      result: AcpPromptResult
      settlement: SegmentSettlement
      observation: SegmentObservation
    }
  | { type: 'error'; error: Error }
  | { type: 'aborted' }

function cancelledToolResult(message: string): BridgeToolResult {
  return { content: [{ type: 'text', text: message }], isError: true }
}

/** Shared state of one ACP prompt turn across parked tool steps. */
export class AcpTurn {
  readonly events = new AsyncQueue<TurnEvent>()
  /** Parked tool calls awaiting Pi execution, keyed by generated call id. */
  readonly parked = new Map<string, ParkedCall>()
  /** Accumulated raw ACP usage across `max_tokens` continuations. */
  usage: AcpPromptResult['usage']
  /** Final `session/prompt` segment's usage. */
  lastSegmentUsage: AcpPromptResult['usage']
  /** Latest positive `usage_update.used` in the current segment. */
  contextTokens: number | undefined
  /** Fallback `estimated_tokens_used` decoded from same-turn `gen_metadata`. */
  estimatedContextTokens: number | undefined
  /** SQLite `gen_metadata.idx` floor for the active segment. */
  metaFloorIdx: number | null = null
  /** SQLite `steps.idx` cursor captured at the start of the active segment. */
  lastStepIdx: number | null = null
  /** SQLite cursors captured at the start of this Pi turn/step (preserved across `max_tokens` continuations). */
  turnStartCursors: SessionCursors | null | undefined = undefined
  /** Whether the active prompt segment received substantive text. */
  segmentHasSubstantiveText = false
  /** Whether the active prompt segment saw any recognized `agy` system warning banner. */
  segmentHasBannerText = false
  /** Whether the active prompt segment received any non-empty thinking chunk. */
  segmentHasThinking = false
  /** Whether the active prompt segment invoked any MCP tool. */
  segmentHasToolCall = false
  /** Whether any segment in the current Pi step received substantive text. */
  stepHasSubstantiveText = false
  /** Whether any segment in the current Pi step saw a recognized `agy` system warning banner. */
  stepHasBannerText = false
  /** Whether any segment in the current Pi step received thinking chunks. */
  stepHasThinking = false
  /** Whether any segment in the current Pi step invoked an MCP tool. */
  stepHasToolCall = false
  /** Whether late/out-of-order updates or tool calls arrived outside an active prompt RPC. */
  outOfOrderObserved = false
  /** Latest §3 settlement outcome produced for this turn. */
  latestSettlement: SegmentSettlement | undefined = undefined
  /** Inactivity stall error recorded before waiting for evidence-aware RPC settlement. */
  stallError: LlmError | undefined = undefined
  /** Pending post-publication delivery failure if the prompt RPC ended while tools were parked. */
  postPublicationFailure: LlmError | undefined = undefined
  /** Number of model calls inside the active segment (>= 1). */
  segmentCalls = 1
  /** Number of `max_tokens` continuations sent in this turn. */
  continuations = 0
  /** Total Pi steps streamed in this turn. */
  steps = 0
  /** Monotonic timestamp (ms) of the most recent agent activity (refreshes inactivity guard). */
  lastActivityAtMs = performance.now()
  /** Resolves when the underlying `session/prompt` RPC settles (`true` on resolve, `false` on error). */
  promptSettled = deferred<boolean>()

  private readonly textFilter = new StreamTextFilter()
  private readonly textObserver = new SegmentTextObserver()
  private activeSegment = 0
  private segmentInFlight = false
  private segmentPublishedToolCall = false
  private terminal:
    | { kind: 'completed' }
    | { kind: 'cancelled'; reason: string }
    | { kind: 'failed'; error: Error }
    | undefined

  get segmentHasOutput(): boolean {
    return this.segmentHasSubstantiveText || this.segmentHasToolCall
  }

  get isActive(): boolean {
    return this.terminal === undefined
  }

  get isCancelled(): boolean {
    return this.terminal?.kind === 'cancelled'
  }

  get isSettledTerminal(): boolean {
    return this.terminal !== undefined && this.terminal.kind !== 'cancelled'
  }

  get failure(): Error | undefined {
    return this.terminal?.kind === 'failed' ? this.terminal.error : undefined
  }

  get isPromptInFlight(): boolean {
    return this.segmentInFlight
  }

  get hasPublishedToolBatch(): boolean {
    return this.segmentPublishedToolCall
  }

  get canDeliverParkedTools(): boolean {
    return (
      this.terminal === undefined && this.segmentInFlight && this.parked.size > 0
    )
  }

  markStalled(error: LlmError): void {
    if (this.stallError === undefined) {
      this.stallError = error
    }
  }

  /** Advance the observation window to `preDeliverCursors` before releasing parked tool results. */
  beginPostToolWindow(
    cursors: SessionCursors | null,
    sessionMetaFloorIdx: number | null = null,
  ): void {
    this.turnStartCursors = cursors
    this.lastStepIdx = cursors === null ? null : cursors.lastStepIdx
    if (cursors === null) {
      this.metaFloorIdx = null
    } else {
      const floor = Math.max(
        this.metaFloorIdx ?? -1,
        sessionMetaFloorIdx ?? -1,
        cursors.nextMetaIdx,
      )
      this.metaFloorIdx = floor >= 0 ? floor : cursors.nextMetaIdx
    }
    this.estimatedContextTokens = undefined
  }

  /** Record one ACP `session/update` notification. */
  onUpdate(update: AcpSessionUpdate): void {
    if (update.sessionUpdate === 'agent_message_chunk') {
      const text = update.content?.type === 'text' ? (update.content.text ?? '') : ''
      if (text.length === 0) return
      if (this.terminal !== undefined || !this.segmentInFlight) {
        if (this.terminal?.kind !== 'cancelled') this.outOfOrderObserved = true
        return
      }
      this.lastActivityAtMs = performance.now()
      const clean = this.textFilter.push(text)
      if (clean.length > 0) {
        this.recordSegmentText(clean)
        this.events.push({ type: 'text', text: clean })
      }
      return
    }
    if (update.sessionUpdate === 'agent_thought_chunk') {
      const text = update.content?.type === 'text' ? (update.content.text ?? '') : ''
      if (text.length === 0) return
      if (this.terminal !== undefined || !this.segmentInFlight) {
        if (this.terminal?.kind !== 'cancelled') this.outOfOrderObserved = true
        return
      }
      this.lastActivityAtMs = performance.now()
      this.segmentHasThinking = true
      this.stepHasThinking = true
      this.events.push({ type: 'thought', text })
      return
    }
    if (this.terminal !== undefined) return
    this.lastActivityAtMs = performance.now()
    if (update.sessionUpdate === 'usage_update') {
      if (
        typeof update.used === 'number' &&
        Number.isFinite(update.used) &&
        update.used > 0
      ) {
        this.contextTokens = Math.round(update.used)
      }
    }
  }

  /** Whether `call` is still parked and awaiting Pi delivery on this active turn. */
  isCallLive(call: ParkedCall): boolean {
    return this.terminal === undefined && this.parked.get(call.id) === call
  }

  /** Record that the active segment published at least one tool batch to Pi. */
  markToolBatchPublished(): void {
    this.segmentPublishedToolCall = true
    this.segmentHasToolCall = true
    this.stepHasToolCall = true
  }

  /** Park one MCP tool call until Pi executes it and returns a result. */
  invokeTool(
    name: string,
    args: Record<string, unknown>,
    signal?: AbortSignal,
    wireName?: string,
    wireArguments?: Record<string, unknown>,
  ): Promise<BridgeToolResult> {
    if (this.terminal !== undefined) {
      if (this.terminal.kind !== 'cancelled') this.outOfOrderObserved = true
      return Promise.resolve(
        cancelledToolResult('The harness turn is no longer active.'),
      )
    }
    if (!this.segmentInFlight) {
      this.outOfOrderObserved = true
      return Promise.resolve(
        cancelledToolResult('The harness turn is not accepting tool calls.'),
      )
    }
    if (signal?.aborted) {
      return Promise.resolve(
        cancelledToolResult('The agent cancelled this tool call.'),
      )
    }
    this.lastActivityAtMs = performance.now()
    this.segmentHasToolCall = true
    this.stepHasToolCall = true
    this.flushSegmentText()
    this.textFilter.reset()
    const id = `call_${randomBytes(12).toString('hex')}`
    const call: ParkedCall = {
      id,
      name,
      arguments: args,
      ...(wireName !== undefined
        ? {
            wireName,
            wireArguments: wireArguments ?? {},
          }
        : {}),
      result: deferred<BridgeToolResult>(),
    }
    this.parked.set(id, call)
    const onAbort = () => {
      if (this.parked.delete(id)) {
        if (!this.segmentPublishedToolCall && this.parked.size === 0) {
          this.segmentHasToolCall = false
          this.stepHasToolCall = false
        }
        call.result.resolve(
          cancelledToolResult('The agent cancelled this tool call.'),
        )
        this.events.push({ type: 'revoke', id })
      }
    }
    signal?.addEventListener('abort', onAbort, { once: true })
    if (signal?.aborted) {
      onAbort()
      return call.result.promise
    }
    this.events.push({ type: 'park', call })
    return call.result.promise.finally(() => {
      signal?.removeEventListener('abort', onAbort)
    })
  }

  /** Deliver Pi's tool result for a parked call id while the prompt RPC is still live. */
  deliverToolResult(callId: string, result: BridgeToolResult): boolean {
    if (this.terminal !== undefined || !this.segmentInFlight) return false
    const call = this.parked.get(callId)
    if (call === undefined) return false
    this.parked.delete(callId)
    if (this.segmentPublishedToolCall) {
      this.resetStepState()
      this.segmentPublishedToolCall = false
    } else if (this.parked.size === 0) {
      this.stepHasToolCall = false
    }
    this.resetSegmentOutput()
    this.textFilter.reset()
    call.result.resolve(result)
    return true
  }

  /** Reset per-segment counters before starting a `max_tokens` continuation. */
  beginContinuation(): void {
    this.continuations++
    this.resetSegment()
  }

  /** Reset per-step and per-segment counters before superseding the active prompt with a mid-turn steer. */
  beginSteer(): void {
    this.turnStartCursors = undefined
    this.resetStepState()
    this.segmentPublishedToolCall = false
    this.resetSegment()
  }

  /** Claim ownership of the active `session/prompt` RPC and return its token. */
  claimSegment(): number {
    this.resetSegmentOutput()
    this.segmentInFlight = true
    return ++this.activeSegment
  }

  /** Record that the active `session/prompt` RPC settled so late updates are detected. */
  markSegmentRpcSettled(token: number): void {
    if (token === this.activeSegment) {
      this.segmentInFlight = false
    }
  }

  /** Whether `token` still owns the active `session/prompt` RPC. */
  isCurrentSegment(token: number): boolean {
    return token === this.activeSegment
  }

  /** Fold raw usage from a prompt RPC superseded by a mid-turn steer. */
  recordSupersededUsage(usage: AcpPromptResult['usage']): void {
    this.usage = accumulateRawUsage(this.usage, usage)
  }

  /** Flush buffered filter/observer text before evaluating settlement or terminals. */
  flushSegmentText(): void {
    const remaining = this.textFilter.flush()
    if (remaining.length > 0) {
      this.textObserver.push(remaining)
      if (this.terminal === undefined) {
        this.events.push({ type: 'text', text: remaining })
      }
    }
    this.textObserver.flush()
    this.syncObservedTextState()
  }

  private flushTextObserverOnly(): void {
    const remaining = this.textFilter.flush()
    if (remaining.length > 0) {
      this.textObserver.push(remaining)
    }
    this.textObserver.flush()
    this.syncObservedTextState()
  }

  private syncObservedTextState(): void {
    if (this.textObserver.hasSubstantiveText) {
      this.segmentHasSubstantiveText = true
      this.stepHasSubstantiveText = true
    }
    if (this.textObserver.hasBannerText) {
      this.segmentHasBannerText = true
      this.stepHasBannerText = true
    }
  }

  private resetStepState(): void {
    this.stepHasSubstantiveText = false
    this.stepHasBannerText = false
    this.stepHasThinking = false
    this.stepHasToolCall = false
    this.latestSettlement = undefined
  }

  private resetSegmentOutput(): void {
    this.segmentHasSubstantiveText = false
    this.segmentHasBannerText = false
    this.segmentHasThinking = false
    this.segmentHasToolCall = false
    this.textObserver.reset()
  }

  private recordSegmentText(text: string): void {
    this.textObserver.push(text)
    this.syncObservedTextState()
  }

  private resetSegment(): void {
    this.flushSegmentText()
    this.textFilter.reset()
    this.resetSegmentOutput()
    this.stallError = undefined
    this.segmentCalls = 1
    this.lastSegmentUsage = undefined
    this.contextTokens = undefined
    this.estimatedContextTokens = undefined
    this.lastActivityAtMs = performance.now()
    this.promptSettled = deferred<boolean>()
  }

  /** Record one `session/prompt` segment result without terminating the turn (may continue on `max_tokens`). */
  segmentDone(
    result: AcpPromptResult,
    settlement?: SegmentSettlement,
    observation?: SegmentObservation,
  ): void {
    if (this.terminal !== undefined) return
    this.segmentInFlight = false
    this.lastActivityAtMs = performance.now()
    this.flushSegmentText()
    const resolvedObs: SegmentObservation = observation ?? {
      aborted: false,
      rpcStopReason: result.stopReason,
      ...(this.stallError !== undefined ? { stallError: this.stallError } : {}),
      dbPathKind: 'missing',
      hasPendingToolBatch: this.parked.size > 0,
      toolBatchPublished: this.segmentPublishedToolCall,
      segmentHasSubstantiveText: this.segmentHasSubstantiveText,
      segmentHasBannerText: this.segmentHasBannerText,
      segmentHasThinking: this.segmentHasThinking,
      segmentHasToolCall: this.segmentHasToolCall,
      stepHasSubstantiveText: this.stepHasSubstantiveText,
      stepHasToolCall: this.stepHasToolCall,
      continuations: this.continuations,
      maxContinuations: 0,
      outOfOrderObserved: this.outOfOrderObserved,
    }
    const resolved = settlement ?? settleSegment(resolvedObs)
    this.latestSettlement = resolved
    if (result.usage !== undefined) this.lastSegmentUsage = result.usage
    this.usage = accumulateRawUsage(this.usage, result.usage)
    this.events.push({
      type: 'done',
      result,
      settlement: resolved,
      observation: resolvedObs,
    })
  }

  /** Mark the turn completed after the final segment and release any remaining parked waiters. */
  finalizeCompleted(): void {
    if (this.terminal !== undefined) return
    this.segmentInFlight = false
    if (this.outOfOrderObserved && this.latestSettlement !== undefined) {
      this.latestSettlement = {
        ...this.latestSettlement,
        canBecomeCleanCheckpoint: false,
        needsIsolation: true,
      }
    }
    this.terminal = { kind: 'completed' }
    this.releaseParked('The turn completed before this tool call finished.')
  }

  /** Cancel the turn (user abort or disconnect). First terminal state wins. */
  abandon(reason: string): void {
    if (this.terminal !== undefined) return
    this.segmentInFlight = false
    this.flushTextObserverOnly()
    this.terminal = { kind: 'cancelled', reason }
    if (this.latestSettlement === undefined) {
      this.latestSettlement = {
        kind: 'aborted',
        canBecomeCleanCheckpoint: false,
        needsIsolation: this.outOfOrderObserved,
        reachedModel:
          this.segmentHasSubstantiveText ||
          this.segmentHasBannerText ||
          this.segmentHasThinking ||
          this.segmentHasToolCall,
        hasSubstantiveOutput:
          this.stepHasSubstantiveText || this.stepHasToolCall,
        hasThinking: this.stepHasThinking,
        dbUnreadable: false,
      }
    }
    this.releaseParked(reason)
    this.events.push({ type: 'aborted' })
  }

  /** Fail the turn immediately. First terminal state wins. */
  fail(error: Error): void {
    if (this.terminal !== undefined) return
    this.segmentInFlight = false
    this.flushTextObserverOnly()
    this.terminal = { kind: 'failed', error }
    const reachedModel =
      this.segmentHasSubstantiveText ||
      this.segmentHasBannerText ||
      this.segmentHasThinking ||
      this.segmentHasToolCall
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
    if (this.segmentPublishedToolCall && this.postPublicationFailure === undefined) {
      this.postPublicationFailure = llm
    }
    if (this.latestSettlement === undefined) {
      this.latestSettlement = {
        kind: 'error',
        error: llm,
        canBecomeCleanCheckpoint: false,
        needsIsolation:
          this.outOfOrderObserved ||
          this.segmentPublishedToolCall ||
          llm.needsRebuild === true ||
          llm.disposition === 'stale_session' ||
          llm.kind === 'timeout' ||
          llm.kind === 'network_error' ||
          llm.kind === 'stream_incomplete' ||
          llm.kind === 'disposed',
        reachedModel,
        hasSubstantiveOutput:
          this.stepHasSubstantiveText || this.stepHasToolCall,
        hasThinking: this.stepHasThinking,
        dbUnreadable: false,
      }
    }
    this.releaseParked(error.message)
    this.events.push({ type: 'error', error })
  }

  /** Enforce cancellation/failure precedence over any buffered chunk. */
  guard(
    chunk: StreamChunk | undefined,
    signal: AbortSignal | undefined,
  ): StreamChunk | undefined {
    if (signal?.aborted || this.terminal?.kind === 'cancelled') {
      if (this.terminal === undefined) {
        this.abandon('Request aborted.')
      }
      return {
        type: 'finish',
        reason: {
          kind: 'aborted',
          failure: { code: 'ABORTED', message: 'Request aborted' },
        },
      }
    }
    if (this.terminal?.kind === 'failed') {
      throw this.terminal.error
    }
    return chunk
  }

  private releaseParked(message: string): void {
    for (const call of this.parked.values()) {
      call.result.resolve(cancelledToolResult(message))
    }
    this.parked.clear()
  }
}

/** Effects the pump needs from its owner. */
export interface PumpHost {
  /** Window that groups parallel tool calls. */
  parkSettleMs: number
  /** Allowed long-decode continuations. */
  maxContinuations: number
  /** Launch one continuation prompt asynchronously in the same session. */
  continuePrompt(): void
  /** Request cancellation of the running turn. */
  cancel(): void
  /** Optional inactivity stall timeout (ms) while waiting for agent output (`0` or omitted disables). */
  inactivityTimeoutMs?: number
  /** Wait for evidence-aware RPC settlement after an inactivity stall triggers `cancel()`. */
  awaitStallSettlement?(
    stallError: LlmError,
    signal: AbortSignal | undefined,
  ): Promise<void>
}

/** Optional single-call context occupancy inputs for {@link toTokenUsage}. */
export interface TokenUsageOptions {
  /** Latest single-call context occupancy reported via `usage_update.used`. */
  contextTokens?: number
  /** Fallback single-call context occupancy decoded from same-turn `gen_metadata`. */
  estimatedContextTokens?: number
  /** Final `session/prompt` segment's usage when the turn spanned `max_tokens` continuations. */
  lastSegmentUsage?: AcpPromptResult['usage']
}

function accumulateRawUsage(
  prior: AcpPromptResult['usage'],
  next: AcpPromptResult['usage'],
): AcpPromptResult['usage'] {
  if (prior === undefined) return next
  if (next === undefined) return prior
  const add = (a?: number, b?: number): number | undefined =>
    a === undefined && b === undefined ? undefined : (a ?? 0) + (b ?? 0)
  return {
    inputTokens: add(prior.inputTokens, next.inputTokens),
    outputTokens: add(prior.outputTokens, next.outputTokens),
    cachedReadTokens: add(prior.cachedReadTokens, next.cachedReadTokens),
    cachedWriteTokens: add(prior.cachedWriteTokens, next.cachedWriteTokens),
    thoughtTokens: add(prior.thoughtTokens, next.thoughtTokens),
    totalTokens: add(prior.totalTokens, next.totalTokens),
  }
}

function nonNegativeInt(value: number | undefined): number {
  return value !== undefined && Number.isFinite(value)
    ? Math.max(0, Math.round(value))
    : 0
}

function positiveInt(value: number | undefined): number | undefined {
  return typeof value === 'number' && Number.isFinite(value) && value > 0
    ? Math.round(value)
    : undefined
}

function promptBuckets(
  usage: NonNullable<AcpPromptResult['usage']>,
): [number, number, number] {
  return [
    nonNegativeInt(usage.inputTokens),
    nonNegativeInt(usage.cachedReadTokens),
    nonNegativeInt(usage.cachedWriteTokens),
  ]
}

function capPromptBuckets(
  buckets: readonly [number, number, number],
  cap: number,
): [number, number, number] {
  const [input, cacheRead, cacheWrite] = buckets
  const sum = input + cacheRead + cacheWrite
  if (sum <= cap || sum === 0) return [input, cacheRead, cacheWrite]
  if (cap <= 0) return [0, 0, 0]
  const exact: [number, number, number] = [
    (input / sum) * cap,
    (cacheRead / sum) * cap,
    (cacheWrite / sum) * cap,
  ]
  const floors: [number, number, number] = [
    Math.min(input, Math.floor(exact[0])),
    Math.min(cacheRead, Math.floor(exact[1])),
    Math.min(cacheWrite, Math.floor(exact[2])),
  ]
  let remaining = cap - (floors[0] + floors[1] + floors[2])
  const order = ([0, 1, 2] as const)
    .slice()
    .sort((a, b) => exact[b] - floors[b] - (exact[a] - floors[a]))
  for (const idx of order) {
    if (remaining <= 0) break
    if (floors[idx] >= buckets[idx]) continue
    floors[idx] += 1
    remaining -= 1
  }
  return floors
}

/** Map accumulated ACP turn usage into Pi single-call token usage. */
export function toTokenUsage(
  usage: AcpPromptResult['usage'],
  calls = 1,
  options?: TokenUsageOptions,
): TokenUsage | undefined {
  if (usage === undefined) return undefined
  const output = nonNegativeInt(usage.outputTokens)
  const reasoning =
    usage.thoughtTokens !== undefined &&
    Number.isFinite(usage.thoughtTokens) &&
    usage.thoughtTokens > 0
      ? Math.min(output, Math.round(usage.thoughtTokens))
      : undefined
  const seg = options?.lastSegmentUsage ?? usage
  const segBuckets = promptBuckets(seg)
  const segPromptSum = segBuckets[0] + segBuckets[1] + segBuckets[2]
  const promptSource = segPromptSum > 0 ? seg : usage
  const rawPrompt = segPromptSum > 0 ? segBuckets : promptBuckets(usage)
  const rawPromptSum = rawPrompt[0] + rawPrompt[1] + rawPrompt[2]

  const liveUsed = positiveInt(options?.contextTokens)
  const liveEstimated = positiveInt(options?.estimatedContextTokens)
  const segOutput = nonNegativeInt(seg.outputTokens)
  const scale = Math.max(1, calls)
  const stepOutput = Math.round(segOutput / scale)
  let promptCap: number
  let totalTokens: number
  if (liveUsed !== undefined) {
    // usage_update.used already includes output tokens for the latest step.
    totalTokens = liveUsed
    promptCap = liveUsed > stepOutput ? liveUsed - stepOutput : liveUsed
  } else if (liveEstimated !== undefined) {
    // gen_metadata.estimated_tokens_used is a pre-request prompt estimate only.
    promptCap = liveEstimated
    totalTokens = liveEstimated + stepOutput
  } else {
    promptCap = Math.max(0, Math.round(rawPromptSum / scale))
    totalTokens = promptCap + stepOutput
  }

  const [input, cacheRead, cacheWrite] = capPromptBuckets(rawPrompt, promptCap)
  return {
    inputTokens: input,
    outputTokens: output,
    ...(promptSource.cachedReadTokens !== undefined ||
    usage.cachedReadTokens !== undefined ||
    cacheRead > 0
      ? { cacheReadTokens: cacheRead }
      : {}),
    ...(cacheWrite > 0 ? { cacheWriteTokens: cacheWrite } : {}),
    ...(reasoning !== undefined && reasoning > 0
      ? { reasoningTokens: reasoning }
      : {}),
    totalTokens,
  }
}

/** Stream one Pi step out of the running turn. */
export async function* pumpStep(
  turn: AcpTurn,
  host: PumpHost,
  signal: AbortSignal | undefined,
): AsyncGenerator<StreamChunk> {
  const cancel = () => turn.abandon('The harness cancelled this request.')
  signal?.addEventListener('abort', cancel, { once: true })
  if (signal?.aborted) cancel()
  const chunks = stepChunks(turn, host, signal)
  let finished = false
  try {
    for (;;) {
      const interrupted = turn.guard(undefined, signal)
      if (interrupted !== undefined) {
        host.cancel()
        finished = true
        yield interrupted
        return
      }
      const next = await chunks.next()
      const chunk = turn.guard(next.value, signal)
      const aborted = chunk?.type === 'finish' && chunk.reason.kind === 'aborted'
      if (aborted) host.cancel()
      if (chunk?.type === 'finish') {
        if (chunk.reason.kind === 'tool-calls') {
          turn.segmentCalls += 1
          turn.markToolBatchPublished()
        }
        finished = true
        yield chunk
        return
      }
      if (chunk !== undefined) yield chunk
      if (next.done) return
    }
  } catch (error) {
    if (!finished) {
      turn.fail(error instanceof Error ? error : new Error(String(error)))
      const interrupted = turn.guard(undefined, signal)
      if (interrupted !== undefined) {
        host.cancel()
        finished = true
        yield interrupted
      }
    }
  } finally {
    signal?.removeEventListener('abort', cancel)
    if (!finished && turn.isActive) {
      host.cancel()
      turn.abandon('Stream consumer exited early.')
    }
    await chunks.return(undefined)
  }
}

async function* stepChunks(
  turn: AcpTurn,
  host: PumpHost,
  signal: AbortSignal | undefined,
): AsyncGenerator<StreamChunk> {
  let index = 0
  let open:
    | { index: number; type: 'text' | 'reasoning'; text: string }
    | undefined
  const close = function* (): Generator<StreamChunk> {
    if (open === undefined) return
    const block: ContentBlock =
      open.type === 'text'
        ? { type: 'text', text: open.text }
        : { type: 'reasoning', text: open.text }
    yield { type: 'block-end', index: open.index, block }
    open = undefined
  }
  const append = function* (
    type: 'text' | 'reasoning',
    text: string,
  ): Generator<StreamChunk> {
    if (text.length === 0) return
    if (open === undefined || open.type !== type) {
      yield* close()
      open = { index: index++, type, text: '' }
      yield { type: 'block-start', index: open.index, blockType: type }
    }
    open.text += text
    yield {
      type: type === 'text' ? 'text-delta' : 'reasoning-delta',
      index: open.index,
      text,
    }
  }

  turn.steps++
  const inactivityTimeoutMs =
    host.inactivityTimeoutMs !== undefined && host.inactivityTimeoutMs > 0
      ? host.inactivityTimeoutMs
      : undefined
  // Refresh activity baseline whenever Pi resumes streaming after parked tool execution.
  turn.lastActivityAtMs = performance.now()
  for (;;) {
    let ready: boolean
    if (inactivityTimeoutMs !== undefined) {
      const elapsed = performance.now() - turn.lastActivityAtMs
      const remaining = Math.max(1, inactivityTimeoutMs - elapsed)
      ready = await turn.events.wait(signal, remaining)
      if (!ready && !signal?.aborted) {
        if (performance.now() - turn.lastActivityAtMs < inactivityTimeoutMs) {
          continue
        }
        const stallError = new LlmError(
          `Antigravity ACP turn stalled for ${Math.round(inactivityTimeoutMs / 1000)}s with no output.`,
          'TIMEOUT',
          { kind: 'timeout', disposition: 'transient' },
        )
        turn.markStalled(stallError)
        host.cancel()
        if (host.awaitStallSettlement !== undefined) {
          await host.awaitStallSettlement(stallError, signal)
          if (signal?.aborted || turn.isCancelled) {
            if (turn.isActive) turn.abandon('Request aborted.')
            yield* close()
            yield {
              type: 'finish',
              reason: {
                kind: 'aborted',
                failure: { code: 'ABORTED', message: 'Request aborted' },
              },
            }
            return
          }
          if (turn.failure !== undefined) throw turn.failure
          throw stallError
        }
        throw stallError
      }
    } else {
      ready = await turn.events.wait(signal)
    }
    if (!ready) {
      if (turn.isActive) turn.abandon('Request aborted.')
      yield* close()
      yield { type: 'finish', reason: { kind: 'aborted' } }
      return
    }
    const event = turn.events.shift()
    if (event === undefined || event.type === 'aborted') {
      if (turn.isActive) turn.abandon('Request aborted.')
      yield* close()
      yield { type: 'finish', reason: { kind: 'aborted' } }
      return
    }
    if (event.type === 'text') {
      yield* append('text', event.text)
      continue
    }
    if (event.type === 'thought') {
      yield* append('reasoning', event.text)
      continue
    }
    if (event.type === 'revoke') {
      continue
    }
    if (event.type === 'error') {
      throw event.error
    }
    if (event.type === 'park') {
      if (!turn.isCallLive(event.call)) continue
      const batch: ParkedCall[] = [event.call]
      const deadline = performance.now() + host.parkSettleMs
      while (performance.now() < deadline && !signal?.aborted) {
        const remaining = deadline - performance.now()
        if (remaining <= 0) break
        const hasMore = await turn.events.wait(signal, remaining)
        if (!hasMore) break
        const peeked = turn.events.peek()
        if (peeked === undefined || peeked.type === 'done') break
        const next = turn.events.shift()!
        if (next.type === 'aborted') {
          yield* close()
          yield { type: 'finish', reason: { kind: 'aborted' } }
          return
        }
        if (next.type === 'text') yield* append('text', next.text)
        else if (next.type === 'thought') yield* append('reasoning', next.text)
        else if (next.type === 'park') {
          if (turn.isCallLive(next.call)) batch.push(next.call)
        } else if (next.type === 'revoke') {
          if (!batch.some((c) => turn.isCallLive(c))) break
        } else if (next.type === 'error') throw next.error
      }
      const liveBatch = batch.filter((c) => turn.isCallLive(c))
      if (liveBatch.length === 0) {
        continue
      }
      yield* close()
      const emittedCalls: ParkedCall[] = []
      for (const call of liveBatch) {
        if (!turn.isCallLive(call)) continue
        const argsJson = JSON.stringify(call.arguments)
        const block: ContentBlock = {
          type: 'tool-call',
          id: call.id,
          name: call.name,
          arguments: argsJson,
        }
        const i = index++
        emittedCalls.push(call)
        yield { type: 'block-start', index: i, blockType: 'tool-call' }
        yield {
          type: 'tool-call-delta',
          index: i,
          id: call.id,
          name: call.name,
          argumentsDelta: argsJson,
        }
        yield { type: 'block-end', index: i, block }
      }
      const offered = emittedCalls.filter((c) => turn.isCallLive(c))
      if (offered.length === 0) {
        continue
      }
      if (turn.contextTokens !== undefined && turn.contextTokens > 0) {
        // Report live context occupancy before the pre-commit offer so no async hook runs between final check and finish.
        yield {
          type: 'usage',
          usage: {
            inputTokens: 0,
            outputTokens: 0,
            totalTokens: turn.contextTokens,
          },
        }
      }
      // Pre-publication offer lets async stream hooks observe/withdraw calls before one final terminal.
      yield {
        type: 'tool-calls-offer',
        toolCallIds: offered.map((c) => c.id),
      }
      const finalCalls = offered.filter((c) => turn.isCallLive(c))
      if (finalCalls.length === 0) {
        continue
      }
      yield {
        type: 'finish',
        reason: {
          kind: 'tool-calls',
          toolCallIds: finalCalls.map((c) => c.id),
        },
      }
      return
    }
    if (event.type === 'done') {
      let settlement = event.settlement
      if (settlement.kind === 'tool_use') {
        const hasParked = turn.parked.size > 0
        settlement = settleSegment({
          ...event.observation,
          hasPendingToolBatch: hasParked,
          toolBatchPublished: turn.hasPublishedToolBatch || hasParked,
          segmentHasSubstantiveText: turn.segmentHasSubstantiveText,
          segmentHasBannerText: turn.segmentHasBannerText,
          segmentHasThinking: turn.segmentHasThinking,
          segmentHasToolCall: turn.segmentHasToolCall,
          stepHasSubstantiveText: turn.stepHasSubstantiveText,
          stepHasToolCall: turn.stepHasToolCall,
          outOfOrderObserved: turn.outOfOrderObserved,
        })
        turn.latestSettlement = settlement
      }
      if (settlement.kind === 'continue' && !signal?.aborted) {
        turn.beginContinuation()
        host.continuePrompt()
        continue
      }
      if (settlement.kind === 'error') {
        throw (
          settlement.error ??
          new LlmError('Antigravity provider failure', 'PROVIDER_ERROR')
        )
      }
      if (settlement.kind === 'aborted') {
        if (turn.isActive) turn.abandon('Request aborted.')
        yield* close()
        yield {
          type: 'finish',
          reason: {
            kind: 'aborted',
            failure: { code: 'ABORTED', message: 'Request aborted' },
          },
        }
        return
      }
      turn.finalizeCompleted()
      yield* close()
      const usage = toTokenUsage(turn.usage, turn.segmentCalls, {
        contextTokens: turn.contextTokens,
        estimatedContextTokens: turn.estimatedContextTokens,
        lastSegmentUsage: turn.lastSegmentUsage,
      })
      const reason =
        settlement.kind === 'length'
          ? ({ kind: 'max-tokens' } as const)
          : ({ kind: 'stop' } as const)
      if (usage !== undefined) yield { type: 'usage', usage }
      yield { type: 'finish', reason }
      return
    }
  }
}
