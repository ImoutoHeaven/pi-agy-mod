/**
 * Stateful text stream filter for Antigravity ACP `agent_message_chunk` deltas.
 *
 * Handles two backend anomalies without adding buffering latency to normal text:
 * 1. Cumulative-resend deduplication: if a backend resends accumulated text as
 *    a delta (>= 32 chars prefix match), slices only the newly appended suffix
 *    and falls back to append mode on mismatch.
 * 2. `<SYSTEM_MESSAGE>` regurgitation suppression: strips asynchronous
 *    `The following is a <SYSTEM_MESSAGE> ... </SYSTEM_MESSAGE>` blocks that
 *    models (notably Gemini 3.8 Flash) occasionally echo verbatim across chunks.
 * @module pi-agy-acp/stream-text
 */

const FLIP_MIN_CHARS = 32
const START_MARKER = 'The following is a <SYSTEM_MESSAGE>'
const END_MARKER = '</SYSTEM_MESSAGE>'

function suffixPrefixOverlap(buf: string, marker: string): number {
  const maxOverlap = Math.min(buf.length, marker.length - 1)
  for (let len = maxOverlap; len > 0; len--) {
    if (marker.startsWith(buf.slice(-len))) return len
  }
  return 0
}

/**
 * Stateful streaming filter combining cumulative-resend deduplication and
 * cross-chunk `<SYSTEM_MESSAGE>` block suppression.
 */
export class StreamTextFilter {
  private rawAcc = ''
  private cumulative = false
  private buffer = ''
  private suppressing = false
  private suppressedAcc = ''
  private emittedAny = false

  /** Feed one incoming text delta and return the sanitized text ready to emit. */
  push(delta: string): string {
    if (delta.length === 0) return ''
    const rawEmit = this.dedupeDelta(delta)
    if (rawEmit.length === 0) return ''
    return this.sanitize(rawEmit)
  }

  /** Flush any buffered trailing text (including an unclosed marker prefix) at segment/tool boundaries. */
  flush(): string {
    if (this.suppressing) {
      const unclosed = this.suppressedAcc + this.buffer
      this.buffer = ''
      this.suppressedAcc = ''
      this.suppressing = false
      if (unclosed.length > 0) this.emittedAny = true
      return unclosed
    }
    const remaining = this.buffer
    this.buffer = ''
    if (remaining.length > 0) this.emittedAny = true
    return remaining
  }

  /** Reset all accumulator and sanitizer state between independent prompt segments. */
  reset(): void {
    this.rawAcc = ''
    this.cumulative = false
    this.buffer = ''
    this.suppressing = false
    this.suppressedAcc = ''
    this.emittedAny = false
  }

  private dedupeDelta(delta: string): string {
    if (
      !this.cumulative &&
      this.rawAcc.length >= FLIP_MIN_CHARS &&
      delta.length > this.rawAcc.length &&
      delta.startsWith(this.rawAcc)
    ) {
      this.cumulative = true
    }
    if (this.cumulative) {
      if (!delta.startsWith(this.rawAcc)) {
        // Misflip evidence: revert to plain delta append.
        this.cumulative = false
        this.rawAcc += delta
        return delta
      }
      if (delta.length <= this.rawAcc.length) return ''
      const slice = delta.slice(this.rawAcc.length)
      this.rawAcc = delta
      return slice
    }
    this.rawAcc += delta
    return delta
  }

  private sanitize(chunk: string): string {
    this.buffer += chunk
    let out = ''

    while (this.buffer.length > 0) {
      if (!this.suppressing) {
        const startIdx = this.buffer.indexOf(START_MARKER)
        if (startIdx !== -1) {
          if (startIdx > 0) {
            const before = this.buffer.slice(0, startIdx)
            if (this.emittedAny || before.trim().length > 0) {
              out += before
              this.emittedAny = true
            }
          }
          this.buffer = this.buffer.slice(startIdx + START_MARKER.length)
          this.suppressing = true
          this.suppressedAcc = START_MARKER
          continue
        }

        const overlap = suffixPrefixOverlap(this.buffer, START_MARKER)
        if (overlap > 0) {
          const safeLen = this.buffer.length - overlap
          if (safeLen > 0) {
            out += this.buffer.slice(0, safeLen)
            this.emittedAny = true
            this.buffer = this.buffer.slice(safeLen)
          }
          break
        }
        out += this.buffer
        this.emittedAny = true
        this.buffer = ''
        break
      }

      const endIdx = this.buffer.indexOf(END_MARKER)
      if (endIdx !== -1) {
        let afterEnd = endIdx + END_MARKER.length
        if (!this.emittedAny) {
          while (
            afterEnd < this.buffer.length &&
            (this.buffer[afterEnd] === '\r' || this.buffer[afterEnd] === '\n')
          ) {
            afterEnd++
          }
        } else if (this.buffer.startsWith('\r\n\r\n', afterEnd)) {
          afterEnd += 4
        } else if (
          this.buffer.startsWith('\n\n', afterEnd) ||
          this.buffer.startsWith('\r\n', afterEnd)
        ) {
          afterEnd += 2
        } else if (this.buffer.startsWith('\n', afterEnd)) {
          afterEnd += 1
        }
        this.buffer = this.buffer.slice(afterEnd)
        this.suppressing = false
        this.suppressedAcc = ''
        continue
      }

      const overlap = suffixPrefixOverlap(this.buffer, END_MARKER)
      if (overlap > 0) {
        this.suppressedAcc += this.buffer.slice(0, -overlap)
        this.buffer = this.buffer.slice(-overlap)
      } else {
        this.suppressedAcc += this.buffer
        this.buffer = ''
      }
      break
    }

    return out
  }
}
