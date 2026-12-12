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
import { StreamTextFilter } from './stream-text.ts'
import { AsyncQueue, deferred, type Deferred } from './util.ts'

/** One MCP `tools/call` waiting on Pi to execute the tool. */
export interface ParkedCall {
  readonly id: string
  readonly name: string
  readonly arguments: Record<string, unknown>
  readonly result: Deferred<BridgeToolResult>
}

/** Events pushed into a turn while `session/prompt` runs. */
export type TurnEvent =
  | { type: 'text'; text: string }
  | { type: 'thought'; text: string }
  | { type: 'park'; call: ParkedCall }
  | { type: 'revoke'; id: string }
  | { type: 'done'; result: AcpPromptResult }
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
  /** SQLite `steps.idx` cursor captured before the active segment. */
  lastStepIdx: number | null = null
  /** Whether the active prompt segment emitted assistant text or invoked a tool. */
  segmentHasOutput = false
  /** Whether the active prompt segment received any non-empty thinking chunk. */
  segmentHasThinking = false
  /** Whether the active prompt segment invoked any MCP tool. */
  segmentHasToolCall = false
  /** Prefix of filtered text received in the active segment (for harness banner vs. substantive output detection even when `guard()` preempts buffered chunks on failure). */
  segmentTextSample = ''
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

  private static readonly SEGMENT_TEXT_SAMPLE_LIMIT = 1_024
  private readonly textFilter = new StreamTextFilter()
  private activeSegment = 0
  private segmentPublishedToolCall = false
  private terminal:
    | { kind: 'completed' }
    | { kind: 'cancelled'; reason: string }
    | { kind: 'failed'; error: Error }
    | undefined

  get isActive(): boolean {
    return this.terminal === undefined
  }

  get isCancelled(): boolean {
    return this.terminal?.kind === 'cancelled'
  }

  get failure(): Error | undefined {
    return this.terminal?.kind === 'failed' ? this.terminal.error : undefined
  }

  /** Record one ACP `session/update` notification. */
  onUpdate(update: AcpSessionUpdate): void {
    if (this.terminal !== undefined) return
    this.lastActivityAtMs = performance.now()
    if (update.sessionUpdate === 'agent_message_chunk') {
      const text = update.content?.type === 'text' ? (update.content.text ?? '') : ''
      if (text.length > 0) {
        const clean = this.textFilter.push(text)
        if (clean.length > 0) {
          this.recordSegmentText(clean)
          this.events.push({ type: 'text', text: clean })
        }
      }
      return
    }
    if (update.sessionUpdate === 'agent_thought_chunk') {
      const text = update.content?.type === 'text' ? (update.content.text ?? '') : ''
      if (text.length > 0) {
        this.segmentHasThinking = true
        this.events.push({ type: 'thought', text })
      }
      return
    }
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
    this.segmentHasOutput = true
    this.segmentHasToolCall = true
  }

  /** Park one MCP tool call until Pi executes it and returns a result. */
  invokeTool(
    name: string,
    args: Record<string, unknown>,
    signal?: AbortSignal,
  ): Promise<BridgeToolResult> {
    if (this.terminal !== undefined) {
      return Promise.resolve(
        cancelledToolResult('The harness turn is no longer active.'),
      )
    }
    if (signal?.aborted) {
      return Promise.resolve(
        cancelledToolResult('The agent cancelled this tool call.'),
      )
    }
    this.lastActivityAtMs = performance.now()
    this.segmentHasOutput = true
    this.segmentHasToolCall = true
    this.flushText()
    this.textFilter.reset()
    const id = `call_${randomBytes(12).toString('hex')}`
    const call: ParkedCall = {
      id,
      name,
      arguments: args,
      result: deferred<BridgeToolResult>(),
    }
    this.parked.set(id, call)
    const onAbort = () => {
      if (this.parked.delete(id)) {
        if (!this.segmentPublishedToolCall && this.parked.size === 0) {
          this.segmentHasToolCall = false
          this.segmentHasOutput = this.segmentTextSample.length > 0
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

  /** Deliver Pi's tool result for a parked call id. */
  deliverToolResult(callId: string, result: BridgeToolResult): boolean {
    const call = this.parked.get(callId)
    if (call === undefined) return false
    this.parked.delete(callId)
    this.resetSegmentOutput()
    call.result.resolve(result)
    return true
  }

  /** Reset per-segment counters before starting a `max_tokens` continuation. */
  beginContinuation(): void {
    this.continuations++
    this.resetSegment()
  }

  /** Reset per-segment counters before superseding the active prompt with a mid-turn steer. */
  beginSteer(): void {
    this.resetSegment()
  }

  /** Claim ownership of the active `session/prompt` RPC and return its token. */
  claimSegment(): number {
    this.resetSegmentOutput()
    return ++this.activeSegment
  }

  /** Whether `token` still owns the active `session/prompt` RPC. */
  isCurrentSegment(token: number): boolean {
    return token === this.activeSegment
  }

  /** Fold raw usage from a prompt RPC superseded by a mid-turn steer. */
  recordSupersededUsage(usage: AcpPromptResult['usage']): void {
    this.usage = accumulateRawUsage(this.usage, usage)
  }

  private resetSegmentOutput(): void {
    this.segmentHasOutput = false
    this.segmentHasThinking = false
    this.segmentHasToolCall = false
    this.segmentPublishedToolCall = false
    this.segmentTextSample = ''
  }

  private recordSegmentText(text: string): void {
    this.segmentHasOutput = true
    if (this.segmentTextSample.length <= AcpTurn.SEGMENT_TEXT_SAMPLE_LIMIT) {
      this.segmentTextSample += text
    }
  }

  private resetSegment(): void {
    this.flushText()
    this.textFilter.reset()
    this.resetSegmentOutput()
    this.segmentCalls = 1
    this.lastSegmentUsage = undefined
    this.contextTokens = undefined
    this.estimatedContextTokens = undefined
    this.lastActivityAtMs = performance.now()
    this.promptSettled = deferred<boolean>()
  }

  /** Record one `session/prompt` segment result without terminating the turn (may continue on `max_tokens`). */
  segmentDone(result: AcpPromptResult): void {
    if (this.terminal !== undefined) return
    this.lastActivityAtMs = performance.now()
    this.flushText()
    if (result.usage !== undefined) this.lastSegmentUsage = result.usage
    this.usage = accumulateRawUsage(this.usage, result.usage)
    this.events.push({ type: 'done', result })
  }

  private flushText(): void {
    const remaining = this.textFilter.flush()
    if (remaining.length > 0) {
      this.recordSegmentText(remaining)
      this.events.push({ type: 'text', text: remaining })
    }
  }

  /** Mark the turn completed after the final segment and release any remaining parked waiters. */
  finalizeCompleted(): void {
    if (this.terminal !== undefined) return
    this.terminal = { kind: 'completed' }
    this.releaseParked('The turn completed before this tool call finished.')
  }

  /** Cancel the turn (user abort or disconnect). First terminal state wins. */
  abandon(reason: string): void {
    if (this.terminal !== undefined) return
    this.terminal = { kind: 'cancelled', reason }
    this.releaseParked(reason)
    this.events.push({ type: 'aborted' })
  }

  /** Fail the turn immediately. First terminal state wins. */
  fail(error: Error): void {
    if (this.terminal !== undefined) return
    this.terminal = { kind: 'failed', error }
    this.releaseParked(error.message)
    this.events.push({ type: 'error', error })
  }

  /** Enforce cancellation/failure precedence over any buffered chunk. */
  guard(
    chunk: StreamChunk | undefined,
    signal: AbortSignal | undefined,
  ): StreamChunk | undefined {
    if (signal?.aborted || this.terminal?.kind === 'cancelled') {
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
  try {
    for (;;) {
      const interrupted = turn.guard(undefined, signal)
      if (interrupted !== undefined) {
        host.cancel()
        yield interrupted
        return
      }
      const next = await chunks.next()
      const chunk = turn.guard(next.value, signal)
      const aborted = chunk?.type === 'finish' && chunk.reason.kind === 'aborted'
      if (aborted) host.cancel()
      if (chunk !== undefined) yield chunk
      if (aborted) return
      if (next.done) return
    }
  } catch (error) {
    turn.fail(error instanceof Error ? error : new Error(String(error)))
    const interrupted = turn.guard(undefined, signal)
    if (interrupted !== undefined) {
      host.cancel()
      yield interrupted
    }
  } finally {
    signal?.removeEventListener('abort', cancel)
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
        host.cancel()
        throw new LlmError(
          `Antigravity ACP turn stalled for ${Math.round(inactivityTimeoutMs / 1000)}s with no output.`,
          'TIMEOUT',
        )
      }
    } else {
      ready = await turn.events.wait(signal)
    }
    if (!ready) {
      yield* close()
      yield { type: 'finish', reason: { kind: 'aborted' } }
      return
    }
    const event = turn.events.shift()
    if (event === undefined || event.type === 'aborted') {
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
      turn.segmentCalls += 1
      turn.markToolBatchPublished()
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
      const stopReason = event.result.stopReason
      if (
        stopReason === 'max_tokens' &&
        turn.continuations < host.maxContinuations &&
        !signal?.aborted
      ) {
        turn.beginContinuation()
        host.continuePrompt()
        continue
      }
      turn.finalizeCompleted()
      yield* close()
      const usage = toTokenUsage(turn.usage, turn.segmentCalls, {
        contextTokens: turn.contextTokens,
        estimatedContextTokens: turn.estimatedContextTokens,
        lastSegmentUsage: turn.lastSegmentUsage,
      })
      const reason =
        stopReason === 'cancelled'
          ? ({ kind: 'aborted' } as const)
          : stopReason === 'max_tokens'
            ? ({ kind: 'max-tokens' } as const)
            : ({ kind: 'stop' } as const)
      if (usage !== undefined) yield { type: 'usage', usage }
      yield { type: 'finish', reason }
      return
    }
  }
}
