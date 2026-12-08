/**
 * Per-turn ACP prompt state, retry-notice filtering, token-usage normalization,
 * and the turn pump that maps one ACP prompt turn onto Pi model steps.
 *
 * An ACP prompt turn can span many model calls: the agent calls a Pi tool
 * through the MCP bridge, the call parks, and the pump ends the current Pi
 * step with `finish(tool-calls)`. Pi runs the tool through its own pipeline
 * and opens the next step with the result, which resolves the parked call and
 * resumes the same ACP turn. Parked calls that outlive the agent's MCP
 * deadline are relayed through the `pi_await_result` tool.
 * @module pi-agy-acp/turn
 */

import { LlmError } from './protocol.ts'
import type { ContentBlock, StreamChunk, TokenUsage } from './protocol.ts'
import type { AcpPromptResult, AcpSessionUpdate } from './acp-process.ts'
import {
  AGENT_TOOL_PREFIX,
  AWAIT_TOOL_NAME,
  type BridgeCallRequest,
  type BridgeToolResult,
} from './mcp-bridge.ts'
import { AsyncQueue, deferred, type Deferred } from './util.ts'

/** Agent-side transport retry notice streamed as message text, e.g. `⚠ API error (attempt 1): …`. */
const TRANSPORT_RETRY_NOTICE_RE = /^\s*⚠\s*API error \(attempt \d+\)/
const TRANSPORT_RETRY_PREFIX = 'api error (attempt '
const TRANSPORT_RETRY_DIGITS_HOLD_RE = /^api error \(attempt \d+$/
/** Cap on held characters while waiting for `Retries remaining: <N>` after a generic retry prefix. */
const MAX_PROBLEM_NOTICE_CHARS = 512

const RETRIES_REMAINING_PREFIX = 'retries remaining:'
const RETRIES_FOOTER_RE = /\bretries remaining:\s*(\d*)\s*$/i
const RETRIES_MID_TEXT_RE = /\bretries remaining:\s*\d+\s+\S/i
const LEADING_RETRY_NOTICE_RE =
  /^([\s\S]*?\bretries remaining:\s*[1-9]\d*[ \t]*(?:\r?\n)+)([\s\S]+)$/i

/** Prefix-matched retry notices that require a trailing positive `Retries remaining: <N>`. */
const RETRY_PREFIX_NOTICES = [
  {
    prefix: 'there was a problem',
    pattern: /^there was a problem\b/,
    minHoldPrefix: 'there was',
  },
  {
    prefix: 'a response attempt was discarded',
    pattern: /^a response attempt was discarded\b/,
    minHoldPrefix: 'a response attempt',
  },
] as const

/** Full-line internal retry and output-cap notices with an optional `Retries remaining: <N>` footer. */
const EXACT_RETRY_NOTICES: readonly {
  readonly text: string
  readonly minHoldPrefix: string
  readonly stripPeriods?: boolean
}[] = [
  {
    text: 'please keep your reasoning and response shorter',
    minHoldPrefix: 'please keep your reasoning',
    stripPeriods: true,
  },
  {
    text: 'the stream was interrupted. please continue the task you were working on.',
    minHoldPrefix: 'the stream',
  },
  {
    text: 'model output error: model output must contain either output text or tool calls, these cannot both be empty, please try again',
    minHoldPrefix: 'model output',
  },
  {
    text: 'model output must contain either output text or tool calls, these cannot both be empty, please try again',
    minHoldPrefix: 'model output',
  },
]

/** Collapse agy's warning mark, line-leading `Error:`, and line breaks so notices match across chunks. */
function noticeText(raw: string): string {
  return raw
    .replace(/⚠/g, ' ')
    .replace(/(?:^|\n)\s*error:\s*/gi, ' ')
    .replace(/\s+/g, ' ')
    .trim()
    .toLowerCase()
}

function parseRetriesFooter(
  text: string,
): { kind: 'incomplete' | 'zero' | 'positive'; start: number } | undefined {
  const match = RETRIES_FOOTER_RE.exec(text)
  if (match === null) return undefined
  const digits = match[1] ?? ''
  if (digits.length === 0) return { kind: 'incomplete', start: match.index }
  return {
    kind: Number(digits) === 0 ? 'zero' : 'positive',
    start: match.index,
  }
}

function splitLeadingRetryNotice(
  raw: string,
): { notice: string; rest: string } | undefined {
  const match = LEADING_RETRY_NOTICE_RE.exec(raw)
  if (match === null) return undefined
  const notice = match[1] as string
  const rest = match[2] as string
  return classifyAgentRetryNotice(notice) === 'drop'
    ? { notice, rest }
    : undefined
}

/**
 * Classify text against agy's internal transport, retry, and output-cap notices.
 * `drop` is only an internal notice, `hold` is still a prefix of one, `emit` is model text.
 */
export function classifyAgentRetryNotice(
  raw: string,
): 'drop' | 'hold' | 'emit' {
  if (TRANSPORT_RETRY_NOTICE_RE.test(raw)) return 'drop'
  const text = noticeText(raw)
  if (text.length === 0) return raw.includes('⚠') ? 'hold' : 'emit'
  if (
    /^\s*⚠/.test(raw) &&
    (TRANSPORT_RETRY_PREFIX.startsWith(text) ||
      TRANSPORT_RETRY_DIGITS_HOLD_RE.test(text))
  ) {
    return 'hold'
  }
  const footer = parseRetriesFooter(text)
  // Terminal exhaustion (`Retries remaining: 0`) must surface immediately instead of being dropped or held.
  if (footer?.kind === 'zero') return 'emit'
  for (const notice of RETRY_PREFIX_NOTICES) {
    if (notice.pattern.test(text)) {
      if (footer?.kind === 'positive') return 'drop'
      if (RETRIES_MID_TEXT_RE.test(text)) return 'emit'
      return text.length <= MAX_PROBLEM_NOTICE_CHARS ? 'hold' : 'emit'
    }
    if (notice.prefix.startsWith(text) && text.startsWith(notice.minHoldPrefix))
      return 'hold'
  }
  const stripped =
    footer !== undefined ? text.slice(0, footer.start).trim() : text
  if (stripped.length === 0) {
    if (footer?.kind === 'positive') return 'drop'
    return footer?.kind === 'incomplete' ? 'hold' : 'emit'
  }
  const normalized = stripped.replace(/\./g, '').replace(/\s+/g, ' ').trim()
  for (const notice of EXACT_RETRY_NOTICES) {
    const candidate = notice.stripPeriods ? normalized : stripped
    if (candidate === notice.text) {
      if (footer === undefined || footer.kind === 'positive') return 'drop'
      return footer.kind === 'incomplete' ? 'hold' : 'emit'
    }
  }
  for (const notice of EXACT_RETRY_NOTICES) {
    const candidate = notice.stripPeriods ? normalized : stripped
    if (
      footer === undefined &&
      notice.text.startsWith(candidate) &&
      candidate.startsWith(notice.minHoldPrefix)
    )
      return 'hold'
  }
  if (RETRIES_REMAINING_PREFIX.startsWith(text) && text.startsWith('retries'))
    return 'hold'
  return 'emit'
}

/** One tool call the agent issued and Pi has to run. */
export interface ParkedCall {
  readonly id: string
  readonly name: string
  readonly argumentsJson: string
  readonly result: Deferred<BridgeToolResult>
}

/** Event observed during one ACP turn. */
export type TurnEvent =
  | { kind: 'thought'; text: string }
  | { kind: 'text'; text: string }
  | { kind: 'park'; call: ParkedCall }
  | { kind: 'done'; result: AcpPromptResult }
  | { kind: 'error'; error: Error }

/** Bound on buffered text/thought chars accumulated while a tool call is relayed. */
const MAX_RELAY_BUFFER_CHARS = 65_536

type RelayState = 'waiting' | 'unawaited' | 'notified'

/** Cohesive per-call lifecycle state owned by one {@link AcpTurn}. */
export interface ToolCallEntry {
  readonly call: ParkedCall
  /** Handed to Pi in a `tool-calls` step; awaiting Pi's tool result message. */
  pending: boolean
  /** MCP delivery ownership: idle (no active handler), waiting (active MCP handler), or delivered (committed). */
  delivery: 'idle' | 'waiting' | 'delivered'
  /** Relay lifecycle: waiting (gating `relayBuffer`) -> unawaited -> notified, or undefined when not relayed. */
  relay: { state: RelayState; resolved: boolean } | undefined
}

type TurnTerminal =
  | { kind: 'completed' | 'cancelled' }
  | { kind: 'failed'; error: Error }

/** One running ACP prompt turn. */
export class AcpTurn {
  readonly cancellation = new AbortController()
  /** Single authoritative terminal state; first transition wins. */
  private terminal: TurnTerminal | undefined
  releaseSignal: (() => void) | undefined
  readonly startedAtMs: number
  readonly events = new AsyncQueue<TurnEvent>()
  /** Calls the agent issued during this turn together with their pending, delivery, and relay state. */
  readonly calls = new Map<string, ToolCallEntry>()
  /** Pi steps this turn has ended with `tool-calls`. */
  toolSteps = 0
  /** Tool steps completed inside the active `session/prompt` segment. */
  segmentToolSteps = 0
  /** Long-decode continuations sent in this turn. */
  continuations = 0
  /** True while an ACP `session/prompt` RPC for this turn has not yet settled. */
  private promptActive = false
  /** Settles after the current prompt's result or error has been queued. */
  promptSettled: Promise<void> = Promise.resolve()
  usage?: AcpPromptResult['usage']
  /** Latest positive single-call context occupancy reported via `usage_update.used`. */
  contextTokens?: number
  /** Fallback single-call context occupancy decoded from same-turn `gen_metadata` (`estimated_tokens_used`). */
  estimatedContextTokens?: number
  /** Lower `gen_metadata.idx` bound owned by the active turn segment, or `null` when unobservable. */
  metaFloorIdx: number | null = 0
  /** Highest `steps.idx` already persisted before the active prompt segment started, or `null` when unobservable. */
  lastStepIdx: number | null = -1
  /** Tool deltas and steering text deferred until an active MCP call returns a real result. */
  private readonly pendingSuffix: string[] = []
  /** Bounded output buffered while one or more calls are relayed. */
  private relayBuffer: Array<Extract<TurnEvent, { kind: 'text' | 'thought' }>> =
    []
  private relayBufferChars = 0
  /** The turn produced visible text or a tool call. */
  produced = false
  /** Agent-side transport retry notices dropped from the output. */
  retryNotices = 0
  /** Message text that may still be the start of agy's output-cap notice. */
  private noticeHold = ''
  /** Whether a footerless retry notice was just dropped and a trailing `Retries remaining: N` belongs to it. */
  private awaitingRetryFooter = false
  private nextCall = 0
  private readonly turnTag: string

  /**
   * @param turnTag - unique per-turn hex tag used in synthesized call ids (`agy_<turnTag>_<n>`).
   * @param now - monotonic clock in milliseconds; defaults to `performance.now()`.
   */
  constructor(turnTag: string, now: () => number = () => performance.now()) {
    this.turnTag = turnTag
    this.startedAtMs = now()
  }

  /** Number of tool calls handed to Pi whose results have not arrived yet. */
  get pendingCallCount(): number {
    let count = 0
    for (const entry of this.calls.values()) {
      if (entry.pending) count++
    }
    return count
  }

  /** Whether `callId` was handed to Pi and still awaits its tool result. */
  isPendingCall(callId: string): boolean {
    return this.calls.get(callId)?.pending === true
  }

  /** Mark one parked call as handed off to Pi for execution. */
  markPending(callId: string): void {
    const entry = this.calls.get(callId)
    if (entry !== undefined) entry.pending = true
  }

  /** Whether the turn has reached any terminal state (completed, cancelled, or failed). */
  get isEnded(): boolean {
    return this.terminal !== undefined
  }

  /** Whether the turn is still live and eligible for updates, permissions, and tool calls. */
  get isActive(): boolean {
    return this.terminal === undefined
  }

  /** Authoritative liveness of the underlying ACP `session/prompt` RPC. */
  get isPromptActive(): boolean {
    return this.promptActive && this.terminal === undefined
  }

  /**
   * Bind one ACP `session/prompt` RPC promise to this turn's lifecycle.
   * Clears `promptActive` the instant the RPC settles so tool-result delivery
   * never has to guess liveness from the head of `events`.
   */
  bindPrompt(
    promise: Promise<AcpPromptResult>,
    options?: {
      mapError?: (error: unknown) => Error
    },
  ): void {
    this.promptActive = true
    this.promptSettled = promise.then(
      (result) => {
        this.promptActive = false
        this.events.push({ kind: 'done', result })
      },
      (error: unknown) => {
        this.promptActive = false
        this.fail(
          options?.mapError !== undefined
            ? options.mapError(error)
            : error instanceof Error
              ? error
              : new Error(String(error)),
        )
      },
    )
  }

  private endedCallReason(): string {
    return this.terminal?.kind === 'failed'
      ? this.terminal.error.message
      : 'No harness turn is waiting for this tool call.'
  }

  /**
   * Register one agent tool call.
   * Refuses without queuing when the turn has already ended.
   * @param name - Pi tool name.
   * @param args - parsed arguments.
   * @returns the parked call.
   */
  park(name: string, args: Record<string, unknown>): ParkedCall {
    const id = `agy_${this.turnTag}_${++this.nextCall}`
    const argumentsJson = JSON.stringify(args)
    if (this.isEnded) {
      const result = deferred<BridgeToolResult>()
      result.resolve({
        content: [{ type: 'text', text: this.endedCallReason() }],
        isError: true,
      })
      return { id, name, argumentsJson, result }
    }
    this.awaitingRetryFooter = false
    // A new tool call means the agent moved on instead of only waiting on relayed call(s):
    // flush buffered thought/text in chronological order before queueing the new call so
    // subsequent steps stream live instead of accumulating in relayBuffer.
    this.releaseRelayWait()
    const call: ParkedCall = {
      id,
      name,
      argumentsJson,
      result: deferred<BridgeToolResult>(),
    }
    this.calls.set(call.id, {
      call,
      pending: false,
      delivery: 'idle',
      relay: undefined,
    })
    this.events.push({ kind: 'park', call })
    return call
  }

  /** Park one Pi tool call and wait for its result, relaying if it outlives `relayAfterMs`. */
  invokeTool(
    name: string,
    args: Record<string, unknown>,
    relayAfterMs: number,
    signal: AbortSignal,
    commit?: BridgeCallRequest['commit'],
  ): Promise<BridgeToolResult> {
    if (this.isEnded) {
      return Promise.resolve({
        content: [{ type: 'text', text: this.endedCallReason() }],
        isError: true,
      })
    }
    const call = this.park(name, args)
    return this.awaitCall(
      this.calls.get(call.id) as ToolCallEntry,
      relayAfterMs,
      signal,
      commit,
    )
  }

  /** Resume waiting on a previously parked call via `pi_await_result`, or return undefined if unknown. */
  awaitRelayedCall(
    callId: string,
    relayAfterMs: number,
    signal: AbortSignal,
    commit?: BridgeCallRequest['commit'],
  ): Promise<BridgeToolResult> | undefined {
    if (this.isEnded) {
      return Promise.resolve({
        content: [{ type: 'text', text: this.endedCallReason() }],
        isError: true,
      })
    }
    const entry = this.calls.get(callId)
    if (entry === undefined) return undefined
    if (entry.delivery === 'delivered') {
      return Promise.resolve({
        content: [
          {
            type: 'text',
            text: `Tool call ${callId} result was already delivered.`,
          },
        ],
      })
    }
    if (entry.delivery === 'waiting') {
      return Promise.resolve({
        content: [
          {
            type: 'text',
            text: `Tool call ${callId} is already being awaited.`,
          },
        ],
        isError: true,
      })
    }
    if (signal.aborted) {
      return Promise.resolve({
        content: [{ type: 'text', text: 'The tool call was cancelled.' }],
        isError: true,
      })
    }
    this.resumeRelay(callId)
    return this.awaitCall(entry, relayAfterMs, signal, commit)
  }

  get isRelaying(): boolean {
    for (const entry of this.calls.values()) {
      if (entry.relay?.state === 'waiting') return true
    }
    return false
  }

  /** Record that `callId` timed out into a relay notice and awaits `pi_await_result`. */
  markRelayed(callId: string): void {
    const entry = this.calls.get(callId)
    if (entry === undefined) return
    entry.relay = {
      state: 'waiting',
      resolved: entry.relay?.resolved ?? false,
    }
  }

  /** Clear one relayed call when `pi_await_result` resumes it, flushing buffered output once all waits clear. */
  resumeRelay(callId: string): void {
    const entry = this.calls.get(callId)
    if (entry === undefined) return
    const wasWaiting = entry.relay?.state === 'waiting'
    entry.relay = undefined
    if (wasWaiting && !this.isRelaying) this.flushRelayBuffer()
  }

  /**
   * Deliver Pi's tool results for the currently pending batch.
   * When the ACP prompt is still active, resolves the parked calls and defers any
   * harness suffix onto the next delivered MCP result; otherwise returns the
   * pending batch and combined suffix so the owner can open a continuation prompt.
   */
  deliverToolResults(
    results: ReadonlyMap<string, BridgeToolResult>,
    suffix: string,
  ):
    | { resumed: true }
    | { resumed: false; pending: ParkedCall[]; suffix: string } {
    const pending: ParkedCall[] = []
    for (const entry of this.calls.values()) {
      if (!entry.pending) continue
      entry.pending = false
      pending.push(entry.call)
    }
    if (!this.isPromptActive) {
      const carried = this.consumePendingSuffix()
      return {
        resumed: false,
        pending,
        suffix: [carried, suffix].filter(Boolean).join('\n\n'),
      }
    }
    if (suffix.length > 0) this.pendingSuffix.push(suffix)
    for (const call of pending) {
      const result = results.get(call.id)
      if (result === undefined) continue
      const entry = this.calls.get(call.id)
      if (entry?.relay !== undefined) entry.relay.resolved = true
      call.result.resolve(result)
    }
    return { resumed: true }
  }

  /**
   * Finalize relay tracking when the prompt finishes with `stop`.
   * Always clears relay state and reports whether completion is clean (`ok`),
   * has unretrieved relayed calls (`note`), or ended prematurely while still
   * actively waiting on relayed calls (`premature`).
   */
  settleOnDone(
    stop: AcpPromptResult['stopReason'],
  ):
    | { kind: 'ok' }
    | { kind: 'note'; ids: string[] }
    | { kind: 'premature' } {
    if (stop !== 'end_turn' && stop !== 'max_tokens') {
      this.clearRelay()
      return { kind: 'ok' }
    }
    if (this.isRelaying) {
      this.clearRelay()
      return { kind: 'premature' }
    }
    const ids: string[] = []
    for (const [id, entry] of this.calls) {
      if (entry.relay !== undefined) ids.push(id)
    }
    this.clearRelay()
    return ids.length > 0 ? { kind: 'note', ids } : { kind: 'ok' }
  }

  private async awaitCall(
    entry: ToolCallEntry,
    relayAfterMs: number,
    signal: AbortSignal,
    commit?: BridgeCallRequest['commit'],
  ): Promise<BridgeToolResult> {
    const { call } = entry
    entry.delivery = 'waiting'
    let timer: ReturnType<typeof setTimeout> | undefined
    const relay = new Promise<'relay'>((resolve) => {
      timer = setTimeout(() => resolve('relay'), relayAfterMs)
    })
    let onAbort: (() => void) | undefined
    const aborted = new Promise<'aborted'>((resolve) => {
      if (signal.aborted) resolve('aborted')
      else {
        onAbort = () => resolve('aborted')
        signal.addEventListener('abort', onAbort, { once: true })
      }
    })
    try {
      const outcome = await Promise.race([call.result.promise, relay, aborted])
      // Check signal.aborted first to close the same-tick Promise.race tie where
      // call.result.promise precedes aborted.
      if (signal.aborted || outcome === 'aborted') {
        return {
          content: [{ type: 'text', text: 'The tool call was cancelled.' }],
          isError: true,
        }
      }
      if (outcome === 'relay') {
        this.markRelayed(call.id)
        return relayNotice(call)
      }
      return commit !== undefined
        ? commit(() => this.deliverCallResult(entry, outcome))
        : this.deliverCallResult(entry, outcome)
    } finally {
      if (entry.delivery === 'waiting') entry.delivery = 'idle'
      if (timer !== undefined) clearTimeout(timer)
      if (onAbort !== undefined) signal.removeEventListener('abort', onAbort)
    }
  }

  private consumePendingSuffix(): string {
    if (this.pendingSuffix.length === 0) return ''
    const combined = this.pendingSuffix.join('\n\n')
    this.pendingSuffix.length = 0
    return combined
  }

  /**
   * Finalize one real tool result immediately before returning it over MCP:
   * release any stale relay buffer wait (e.g. when a parallel sibling was never re-awaited)
   * and attach deferred harness suffixes plus a one-time completion update for resolved unretrieved relays.
   */
  private deliverCallResult(
    entry: ToolCallEntry,
    result: BridgeToolResult,
  ): BridgeToolResult {
    entry.delivery = 'delivered'
    entry.relay = undefined
    this.releaseRelayWait()
    const notes: string[] = []
    const suffix = this.consumePendingSuffix()
    if (suffix.length > 0) notes.push(suffix)
    const completedLines: string[] = []
    for (const other of this.calls.values()) {
      if (other.relay?.state !== 'unawaited' || !other.relay.resolved) continue
      other.relay.state = 'notified'
      completedLines.push(
        `[tool completed: ${other.call.id} (${other.call.name}) — call ${AGENT_TOOL_PREFIX}${AWAIT_TOOL_NAME} with {"call_id":"${other.call.id}"} to read its result]`,
      )
    }
    if (completedLines.length > 0) {
      notes.push(
        `<harness_relay_update>\n${completedLines.join('\n')}\n</harness_relay_update>`,
      )
    }
    if (notes.length === 0) return result
    return {
      ...result,
      content: [
        ...result.content,
        { type: 'text', text: `\n\n${notes.join('\n\n')}` },
      ],
    }
  }

  /** Release all relay tracking, deferred suffixes, and buffered output. */
  private clearRelay(): void {
    for (const entry of this.calls.values()) entry.relay = undefined
    this.pendingSuffix.length = 0
    this.clearRelayBuffer()
  }

  private releaseRelayWait(): void {
    let released = false
    for (const entry of this.calls.values()) {
      if (entry.relay?.state === 'waiting') {
        entry.relay.state = 'unawaited'
        released = true
      }
    }
    if (released) this.flushRelayBuffer()
  }

  private flushRelayBuffer(): void {
    for (const event of this.relayBuffer) this.events.push(event)
    this.clearRelayBuffer()
    const held = this.recoverNoticeHold()
    if (held.length > 0) this.events.push({ kind: 'text', text: held })
  }

  private clearRelayBuffer(): void {
    this.relayBuffer.length = 0
    this.relayBufferChars = 0
  }

  private emitOrBuffer(
    event: Extract<TurnEvent, { kind: 'text' | 'thought' }>,
  ): void {
    if (!this.isRelaying) {
      this.events.push(event)
      return
    }
    const remaining = MAX_RELAY_BUFFER_CHARS - this.relayBufferChars
    if (remaining <= 0) return
    const text =
      event.text.length <= remaining
        ? event.text
        : event.text.slice(0, remaining)
    this.relayBufferChars += text.length
    const tail = this.relayBuffer[this.relayBuffer.length - 1]
    if (tail !== undefined && tail.kind === event.kind) {
      tail.text += text
    } else {
      this.relayBuffer.push({ kind: event.kind, text })
    }
  }

  /**
   * Route one ACP session update into the event queue.
   * @param update - the agent notification.
   */
  onUpdate(update: AcpSessionUpdate): void {
    if (this.isEnded) return
    if (
      update.sessionUpdate === 'usage_update' &&
      typeof update.used === 'number' &&
      Number.isFinite(update.used) &&
      update.used > 0
    ) {
      this.contextTokens = update.used
      return
    }
    const text =
      update.content?.type === 'text' ? (update.content.text ?? '') : ''
    if (update.sessionUpdate === 'agent_message_chunk' && text.length > 0) {
      this.consumeMessage(text)
      return
    }
    if (update.sessionUpdate === 'agent_thought_chunk') {
      const held = this.recoverNoticeHold()
      if (held.length > 0) this.emitOrBuffer({ kind: 'text', text: held })
      if (text.length > 0) {
        this.awaitingRetryFooter = false
        this.emitOrBuffer({ kind: 'thought', text })
      }
    }
  }

  private recordDroppedNotice(raw: string): void {
    const text = noticeText(raw)
    const footer = parseRetriesFooter(text)
    const stripped =
      footer !== undefined ? text.slice(0, footer.start).trim() : text
    if (stripped.length === 0 && footer?.kind === 'positive') {
      if (!this.awaitingRetryFooter) this.retryNotices++
      this.awaitingRetryFooter = false
      return
    }
    this.retryNotices++
    this.awaitingRetryFooter =
      !TRANSPORT_RETRY_NOTICE_RE.test(raw) && footer === undefined
  }

  /**
   * Keep a message chunk out of the chat while it is only agy's output-cap notice.
   * @param text - one streamed message chunk.
   */
  private consumeMessage(text: string): void {
    let remaining = this.noticeHold + text
    this.noticeHold = ''
    while (remaining.length > 0) {
      const kind = classifyAgentRetryNotice(remaining)
      if (kind === 'hold') {
        this.noticeHold = remaining
        return
      }
      if (kind === 'drop') {
        this.recordDroppedNotice(remaining)
        return
      }
      const split = splitLeadingRetryNotice(remaining)
      if (split !== undefined) {
        this.recordDroppedNotice(split.notice)
        remaining = split.rest
        continue
      }
      this.awaitingRetryFooter = false
      this.emitOrBuffer({ kind: 'text', text: remaining })
      return
    }
  }

  /**
   * Release a held prefix once the message stream moves on.
   * A finished output-cap notice is counted and discarded; anything else is returned for emission.
   * @returns model text to show, or an empty string.
   */
  recoverNoticeHold(): string {
    if (this.noticeHold.length === 0) return ''
    const held = this.noticeHold
    this.noticeHold = ''
    if (classifyAgentRetryNotice(held) === 'drop') {
      this.recordDroppedNotice(held)
      return ''
    }
    this.awaitingRetryFooter = false
    return held
  }

  /** Finalize a normally completed turn without setting cancelled or aborting `cancellation`. */
  complete(reason = 'The turn completed.'): void {
    this.terminal ??= { kind: 'completed' }
    this.clearRelay()
    this.settleCalls(reason)
  }

  /**
   * Abandon every parked call with an error result.
   * @param reason - message delivered to the agent.
   */
  abandon(reason: string): void {
    this.terminal ??= { kind: 'cancelled' }
    if (this.terminal.kind === 'cancelled') this.cancellation.abort()
    this.clearRelay()
    this.settleCalls(reason)
  }

  /** End transport ownership without misreporting a process failure as cancellation. */
  fail(error: Error): void {
    this.terminal ??= { kind: 'failed', error }
    this.clearRelay()
    this.events.push({ kind: 'error', error })
    this.settleCalls(error.message)
  }

  /** Guard both async-generator boundaries before emission, accounting, or drain. */
  guard(
    chunk: StreamChunk | undefined,
    signal?: AbortSignal,
  ): StreamChunk | undefined {
    if (signal?.aborted) this.abandon('The harness cancelled this request.')
    if (this.terminal?.kind === 'failed') throw this.terminal.error
    if (this.terminal?.kind === 'cancelled')
      return {
        type: 'finish',
        reason: {
          kind: 'aborted',
          failure: { message: 'Request aborted', code: 'ABORTED' },
        },
      }
    return chunk
  }

  private settleCalls(reason: string): void {
    this.releaseSignal?.()
    this.releaseSignal = undefined
    for (const entry of this.calls.values()) {
      entry.pending = false
      entry.call.result.resolve({
        content: [{ type: 'text', text: reason }],
        isError: true,
      })
    }
  }
}

/** Effects the pump needs from its owner. */
export interface PumpHost {
  /** Window that groups parallel tool calls. */
  parkSettleMs: number
  /** Allowed long-decode continuations. */
  maxContinuations: number
  /** Send one continuation prompt in the same session; resolves with its result. */
  continuePrompt(): Promise<AcpPromptResult>
  /** Request cancellation of the running turn. */
  cancel(): void
}

/** Optional single-call context occupancy inputs for {@link toTokenUsage}. */
export interface TokenUsageOptions {
  /** Latest single-call context occupancy reported via `usage_update.used`. */
  contextTokens?: number
  /** Fallback single-call context occupancy decoded from same-turn `gen_metadata` (`estimated_tokens_used`). */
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

/**
 * Proportionally cap prompt buckets (`input`, `cacheRead`, `cacheWrite`) to
 * `cap` using largest-remainder allocation so their sum never exceeds `cap`,
 * cache-hit ratios stay accurate, and zero buckets stay zero.
 */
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

/**
 * Map accumulated ACP turn usage into Pi single-call token usage.
 *
 * Pi's `AssistantMessage.usage` represents one model call: `isContextOverflow()`
 * checks `input + cacheRead` against `contextWindow` even on successful `stop`
 * turns, while `calculateContextTokens()` reads `totalTokens`. Raw cumulative
 * multi-call ACP usage therefore stays on `turn.usage` (`RuntimeStatus.lastTurn`),
 * while prompt buckets (`inputTokens`, `cacheReadTokens`, `cacheWriteTokens`)
 * emitted to Pi are normalized to the final call's prompt occupancy (preserving
 * cache-hit ratios and leaving single-call turns untouched). `outputTokens` and
 * `reasoningTokens` remain cumulative turn totals.
 *
 * `totalTokens` resolves final-call context occupancy in priority order:
 * 1. Positive live `options.contextTokens` (`usage_update.used`).
 * 2. Positive `options.estimatedContextTokens` (same-turn `gen_metadata`).
 * 3. Final-segment average prompt tokens divided by `calls`, plus final-segment
 *    output tokens.
 *
 * `agy acp` reports `inputTokens` as uncached input only, disjoint from
 * `cachedReadTokens` and `cachedWriteTokens`.
 * @param usage - accumulated turn usage.
 * @param calls - model calls inside the final `session/prompt` segment (>= 1).
 * @param options - optional live `usage_update` count, metadata estimate, and final segment usage.
 * @returns Pi usage.
 */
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

  const liveContext =
    positiveInt(options?.contextTokens) ??
    positiveInt(options?.estimatedContextTokens)
  let promptCap: number
  let totalTokens: number
  if (liveContext !== undefined) {
    promptCap = liveContext
    totalTokens = liveContext
  } else {
    const scale = Math.max(1, calls)
    promptCap = Math.max(0, Math.round(segPromptSum / scale))
    totalTokens = promptCap + nonNegativeInt(seg.outputTokens)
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

/**
 * Stream one Pi step out of the running turn.
 * @param turn - the running ACP turn.
 * @param host - owner effects.
 * @param signal - Pi cancellation.
 * @yields Pi stream chunks ending with one finish chunk.
 */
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
    // Real ACP exit can land behind a queued park, or while a consumer holds block-start.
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
    if (open?.type !== type) {
      yield* close()
      open = { index: index++, type, text: '' }
      yield { type: 'block-start', index: open.index, blockType: type }
    }
    open.text += text
    yield type === 'text'
      ? { type: 'text-delta', index: open.index, text }
      : { type: 'reasoning-delta', index: open.index, text }
  }

  for (;;) {
    await turn.events.wait(signal)
    if (turn.guard(undefined, signal) !== undefined) return
    if (!turn.isRelaying && turn.events.peek()?.kind !== 'text') {
      const held = turn.recoverNoticeHold()
      if (held.length > 0) {
        turn.produced = true
        yield* append('text', held)
      }
    }
    const event = turn.events.shift() as TurnEvent
    switch (event.kind) {
      case 'thought':
        yield* append('reasoning', event.text)
        break
      case 'text':
        turn.produced = true
        yield* append('text', event.text)
        break
      case 'park': {
        turn.produced = true
        yield* close()
        const batch: ParkedCall[] = [event.call]
        // Parallel calls of one model response arrive within a short window.
        while (await turn.events.wait(signal, host.parkSettleMs)) {
          const next = turn.events.peek()
          if (next?.kind !== 'park') break
          turn.events.shift()
          batch.push(next.call)
        }
        if (turn.guard(undefined, signal) !== undefined) return
        for (const call of batch) {
          const blockIndex = index++
          turn.markPending(call.id)
          yield {
            type: 'block-start',
            index: blockIndex,
            blockType: 'tool-call',
          }
          yield {
            type: 'tool-call-delta',
            index: blockIndex,
            id: call.id,
            name: call.name,
            argumentsDelta: call.argumentsJson,
          }
          yield {
            type: 'block-end',
            index: blockIndex,
            block: {
              type: 'tool-call',
              id: call.id,
              name: call.name,
              arguments: call.argumentsJson,
            },
          }
        }
        turn.toolSteps++
        turn.segmentToolSteps++
        yield { type: 'finish', reason: { kind: 'tool-calls' } }
        return
      }
      case 'done': {
        turn.usage = accumulateRawUsage(turn.usage, event.result.usage)
        const stop = event.result.stopReason
        if (
          stop === 'max_tokens' &&
          !turn.isRelaying &&
          turn.continuations < host.maxContinuations
        ) {
          turn.continuations++
          turn.segmentToolSteps = 0
          turn.contextTokens = undefined
          turn.estimatedContextTokens = undefined
          turn.bindPrompt(host.continuePrompt())
          break
        }
        const relayOutcome = turn.settleOnDone(stop)
        if (relayOutcome.kind === 'note') {
          const prefix =
            open?.type === 'text' && open.text.length > 0 ? '\n\n' : ''
          turn.produced = true
          yield* append(
            'text',
            `${prefix}[Antigravity ended the turn without retrieving the result of long-running tool call(s) ${relayOutcome.ids.join(', ')}; this reply may not reflect that result.]`,
          )
        }
        yield* close()
        const segmentCalls =
          event.result.usage !== undefined
            ? turn.segmentToolSteps + 1
            : turn.toolSteps + turn.continuations + 1
        const usage = toTokenUsage(turn.usage, segmentCalls, {
          contextTokens: turn.contextTokens,
          estimatedContextTokens: turn.estimatedContextTokens,
          lastSegmentUsage: event.result.usage ?? turn.usage,
        })
        if (usage !== undefined) yield { type: 'usage', usage }
        if (relayOutcome.kind === 'premature') {
          throw new LlmError(
            'Antigravity ended the turn before retrieving relayed tool result(s)',
            'PROVIDER_ERROR',
          )
        }
        if (stop === 'end_turn' && !turn.produced) {
          throw new LlmError(
            'Antigravity ended the turn without visible output',
            'EMPTY_RESPONSE',
          )
        }
        turn.complete()
        switch (stop) {
          case 'end_turn':
            yield { type: 'finish', reason: { kind: 'stop' } }
            return
          case 'max_tokens':
            yield { type: 'finish', reason: { kind: 'max-tokens' } }
            return
          case 'cancelled':
            yield {
              type: 'finish',
              reason: {
                kind: 'aborted',
                failure: {
                  message: 'Antigravity cancelled the turn',
                  code: 'ABORTED',
                },
              },
            }
            return
          case 'refusal':
            yield {
              type: 'finish',
              reason: {
                kind: 'error',
                failure: {
                  message: 'Antigravity refused the request',
                  code: 'REFUSAL',
                },
              },
            }
            return
          default:
            yield {
              type: 'finish',
              reason: {
                kind: 'error',
                failure: {
                  message: `Antigravity stopped: ${stop}`,
                  code: 'PROVIDER_ERROR',
                },
              },
            }
            return
        }
      }
      case 'error':
        turn.fail(event.error)
        turn.guard(undefined, signal)
        return
    }
  }
}

/**
 * Notice returned to the agent when a Pi tool outlives the MCP call deadline.
 * @param call - the still-running call.
 * @returns MCP result instructing the agent to keep waiting.
 */
function relayNotice(call: ParkedCall): BridgeToolResult {
  return {
    content: [
      {
        type: 'text',
        text: `The harness is still running tool call ${call.id} (${call.name}). Call ${AGENT_TOOL_PREFIX}${AWAIT_TOOL_NAME} with {"call_id":"${call.id}"} now to receive its result. Do not repeat the original call and do not answer the user before the result arrives.`,
      },
    ],
  }
}
