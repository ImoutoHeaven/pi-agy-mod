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
const MAX_SUPPRESSED_CHARS = 32_768
const START_MARKER = 'The following is a <SYSTEM_MESSAGE>'
const END_MARKER = '</SYSTEM_MESSAGE>'

const BANNER_API_ERROR_PREFIX = '⚠ API error (attempt '
const BANNER_API_ERROR_HEAD_RE = /^⚠ API error \(attempt \d+\):/
const BANNER_API_ERROR_PARTIAL_RE = /^⚠ API error \(attempt \d*\)?$/
const BANNER_OUTLIMIT_LINE1 =
  '⚠ A response attempt was discarded because its combined reasoning and output exceeded the output token limit.'
const BANNER_OUTLIMIT_LINE2 = 'Please keep your reasoning and response shorter.'
const BANNER_RETRIES_PREFIX = 'Retries remaining:'
const BANNER_RETRIES_PARTIAL_RE = /^Retries remaining:[ \t]*\d*$/
const BANNER_RETRIES_FULL_RE = /^Retries remaining:[ \t]*\d+$/
const BANNER_SERVER_LINE1 =
  '⚠ Our servers are experiencing high traffic right now'
const BANNER_SERVER_LINE1_HEAD_RE =
  /^⚠ Our servers are experiencing high traffic right now[^\S\n]*\($/
const BANNER_SERVER_LINE1_FULL_RE =
  /^⚠ Our servers are experiencing high traffic right now(?:[^\S\n]*\([^\r\n]*\))?$/
const BANNER_SERVER_LINE1_PARTIAL_RE =
  /^⚠ Our servers are experiencing high traffic right now(?:[^\S\n]*(?:\([^\r\n]*)?)?$/
const BANNER_SERVER_LINE2 = 'Please try again in a minute.'
const BANNER_SERVER_LINE2_HEAD_RE =
  /^Please try again in a minute\.[^\S\n]*\($/
const BANNER_SERVER_LINE2_FULL_RE =
  /^Please try again in a minute\.(?:[^\S\n]*\([^\r\n]*\))?$/
const BANNER_SERVER_LINE2_PARTIAL_RE =
  /^Please try again in a minute\.(?:[^\S\n]*(?:\([^\r\n]*)?)?$/
const MAX_BANNER_LINE_BUF = 512

function isLineWhitespace(ch: string): boolean {
  return ch !== '\n' && /\s/.test(ch)
}

/**
 * Streaming, chunk-split-invariant observer that distinguishes substantive
 * assistant text from empty/whitespace output and recognized `agy` system
 * warning banners without any total output length limit.
 * Ordinary text starting with `⚠` is always treated as substantive.
 */
export class SegmentTextObserver {
  private _hasSubstantiveText = false
  private _hasBannerText = false
  private expectOutlimitFollowup: 0 | 1 | 2 = 0
  private expectServerFollowup = false
  private lineStart = true
  private lineBuf = ''
  private trailingWs = ''
  private trailingWsOverflow = false
  private ignoringRestOfLine = false
  private parenBannerKind: 'server1' | 'server2' | undefined = undefined
  private parenDepth = 0

  get hasSubstantiveText(): boolean {
    return this._hasSubstantiveText
  }

  get hasBannerText(): boolean {
    return this._hasBannerText
  }

  /** Observe one clean post-filter text delta. */
  push(delta: string): void {
    if (this._hasSubstantiveText || delta.length === 0) return
    let i = 0
    while (i < delta.length) {
      if (this.ignoringRestOfLine) {
        const nl = delta.indexOf('\n', i)
        if (nl === -1) return
        this.ignoringRestOfLine = false
        this.lineStart = true
        this.lineBuf = ''
        i = nl + 1
        continue
      }
      if (this.parenBannerKind !== undefined) {
        const ch = delta[i]!
        i++
        if (ch === '\n') {
          if (this.parenDepth !== 0) {
            this._hasSubstantiveText = true
            this.parenBannerKind = undefined
            return
          }
          this._hasBannerText = true
          this.expectServerFollowup = this.parenBannerKind === 'server1'
          this.expectOutlimitFollowup = 0
          this.parenBannerKind = undefined
          this.lineStart = true
          continue
        }
        if (this.parenDepth > 0) {
          if (ch === '(') this.parenDepth++
          else if (ch === ')') this.parenDepth--
          continue
        }
        if (!isLineWhitespace(ch)) {
          this._hasSubstantiveText = true
          this.parenBannerKind = undefined
          return
        }
        continue
      }
      if (this.lineStart) {
        while (i < delta.length) {
          const ch = delta[i]!
          if (ch === '\n' || isLineWhitespace(ch)) {
            i++
          } else {
            this.lineStart = false
            break
          }
        }
        if (i >= delta.length) return
      }
      const ch = delta[i]!
      i++
      if (ch === '\n') {
        if (!this.acceptCompletedLine(this.lineBuf)) {
          this._hasSubstantiveText = true
          this.lineBuf = ''
          this.trailingWs = ''
          this.trailingWsOverflow = false
          return
        }
        this.lineBuf = ''
        this.trailingWs = ''
        this.trailingWsOverflow = false
        this.lineStart = true
        continue
      }
      if (isLineWhitespace(ch)) {
        if (this.trailingWs.length < MAX_BANNER_LINE_BUF) {
          this.trailingWs += ch
        } else {
          this.trailingWsOverflow = true
        }
        continue
      }
      if (ch === '(') {
        const parenProbe =
          this.trailingWs.length > 0 || this.trailingWsOverflow
            ? `${this.lineBuf} (`
            : `${this.lineBuf}(`
        if (BANNER_SERVER_LINE1_HEAD_RE.test(parenProbe)) {
          this.parenBannerKind = 'server1'
          this.parenDepth = 1
          this.lineBuf = ''
          this.trailingWs = ''
          this.trailingWsOverflow = false
          continue
        }
        if (
          this.expectServerFollowup &&
          BANNER_SERVER_LINE2_HEAD_RE.test(parenProbe)
        ) {
          this.parenBannerKind = 'server2'
          this.parenDepth = 1
          this.lineBuf = ''
          this.trailingWs = ''
          this.trailingWsOverflow = false
          continue
        }
      }
      if (
        this.trailingWsOverflow ||
        this.lineBuf.length + this.trailingWs.length + 1 > MAX_BANNER_LINE_BUF
      ) {
        this._hasSubstantiveText = true
        this.lineBuf = ''
        this.trailingWs = ''
        this.trailingWsOverflow = false
        return
      }
      if (this.trailingWs.length > 0) {
        this.lineBuf += this.trailingWs
        this.trailingWs = ''
      }
      this.lineBuf += ch
      if (BANNER_API_ERROR_HEAD_RE.test(this.lineBuf)) {
        this._hasBannerText = true
        this.expectOutlimitFollowup = 0
        this.expectServerFollowup = false
        this.ignoringRestOfLine = true
        this.lineBuf = ''
        continue
      }
      if (!this.canContinueBannerPrefix(this.lineBuf)) {
        this._hasSubstantiveText = true
        this.lineBuf = ''
        return
      }
    }
  }

  /** Finalize any trailing unterminated line at segment flush/end. */
  flush(): void {
    if (!this._hasSubstantiveText && this.parenBannerKind !== undefined) {
      if (this.parenDepth !== 0) {
        this._hasSubstantiveText = true
      } else {
        this._hasBannerText = true
        this.expectServerFollowup = this.parenBannerKind === 'server1'
        this.expectOutlimitFollowup = 0
      }
    } else if (
      !this._hasSubstantiveText &&
      !this.ignoringRestOfLine &&
      this.lineBuf.length > 0
    ) {
      if (!this.acceptCompletedLine(this.lineBuf)) {
        this._hasSubstantiveText = true
      }
    }
    this.lineBuf = ''
    this.trailingWs = ''
    this.trailingWsOverflow = false
    this.ignoringRestOfLine = false
    this.parenBannerKind = undefined
    this.parenDepth = 0
    this.lineStart = true
  }

  /** Reset all state for the next prompt segment. */
  reset(): void {
    this._hasSubstantiveText = false
    this._hasBannerText = false
    this.expectOutlimitFollowup = 0
    this.expectServerFollowup = false
    this.lineStart = true
    this.lineBuf = ''
    this.trailingWs = ''
    this.trailingWsOverflow = false
    this.ignoringRestOfLine = false
    this.parenBannerKind = undefined
    this.parenDepth = 0
  }

  private canContinueBannerPrefix(buf: string): boolean {
    const trimmed = buf.replace(/\s+$/, '')
    if (trimmed.length === 0) return true
    if (trimmed.startsWith('⚠')) {
      if (
        BANNER_API_ERROR_PREFIX.startsWith(trimmed) ||
        BANNER_API_ERROR_PARTIAL_RE.test(trimmed) ||
        BANNER_OUTLIMIT_LINE1.startsWith(trimmed) ||
        BANNER_SERVER_LINE1.startsWith(trimmed) ||
        BANNER_SERVER_LINE1_PARTIAL_RE.test(trimmed)
      ) {
        return true
      }
      return false
    }
    if (this.expectOutlimitFollowup > 0) {
      if (
        this.expectOutlimitFollowup === 1 &&
        BANNER_OUTLIMIT_LINE2.startsWith(trimmed)
      ) {
        return true
      }
      if (
        BANNER_RETRIES_PREFIX.startsWith(trimmed) ||
        BANNER_RETRIES_PARTIAL_RE.test(trimmed)
      ) {
        return true
      }
    }
    if (this.expectServerFollowup) {
      if (
        BANNER_SERVER_LINE2.startsWith(trimmed) ||
        BANNER_SERVER_LINE2_PARTIAL_RE.test(trimmed)
      ) {
        return true
      }
    }
    return false
  }

  private acceptCompletedLine(raw: string): boolean {
    const line = raw.replace(/\s+$/, '')
    if (line.length === 0) return true
    if (BANNER_API_ERROR_HEAD_RE.test(line)) {
      this._hasBannerText = true
      this.expectOutlimitFollowup = 0
      this.expectServerFollowup = false
      return true
    }
    if (line === BANNER_OUTLIMIT_LINE1) {
      this._hasBannerText = true
      this.expectOutlimitFollowup = 1
      this.expectServerFollowup = false
      return true
    }
    if (this.expectOutlimitFollowup === 1 && line === BANNER_OUTLIMIT_LINE2) {
      this._hasBannerText = true
      this.expectOutlimitFollowup = 2
      return true
    }
    if (this.expectOutlimitFollowup > 0 && BANNER_RETRIES_FULL_RE.test(line)) {
      this._hasBannerText = true
      this.expectOutlimitFollowup = 0
      return true
    }
    if (BANNER_SERVER_LINE1_FULL_RE.test(line)) {
      this._hasBannerText = true
      this.expectServerFollowup = true
      this.expectOutlimitFollowup = 0
      return true
    }
    if (this.expectServerFollowup && BANNER_SERVER_LINE2_FULL_RE.test(line)) {
      this._hasBannerText = true
      this.expectServerFollowup = false
      return true
    }
    return false
  }
}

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
  private stripAllNewlines = false
  private stripMaxNewlines = 0
  private pendingCr = false

  /** Feed one incoming text delta and return the sanitized text ready to emit. */
  push(delta: string): string {
    if (delta.length === 0) return ''
    const rawEmit = this.dedupeDelta(delta)
    if (rawEmit.length === 0) return ''
    return this.sanitize(rawEmit)
  }

  /** Flush any buffered trailing text (including an unclosed marker prefix) at segment/tool boundaries. */
  flush(): string {
    this.stripAllNewlines = false
    this.stripMaxNewlines = 0
    this.pendingCr = false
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
    this.stripAllNewlines = false
    this.stripMaxNewlines = 0
    this.pendingCr = false
  }

  private dedupeDelta(delta: string): string {
    if (
      !this.cumulative &&
      this.rawAcc.length >= FLIP_MIN_CHARS &&
      delta.length >= this.rawAcc.length &&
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
      if (this.stripAllNewlines) {
        let i = 0
        while (
          i < this.buffer.length &&
          (this.buffer[i] === '\r' || this.buffer[i] === '\n')
        ) {
          i++
        }
        if (i > 0) this.buffer = this.buffer.slice(i)
        if (this.buffer.length === 0) break
        this.stripAllNewlines = false
      } else if (this.stripMaxNewlines > 0 || this.pendingCr) {
        let i = 0
        if (this.pendingCr) {
          this.pendingCr = false
          if (this.buffer[0] === '\n') i++
        }
        while (i < this.buffer.length && this.stripMaxNewlines > 0) {
          if (this.buffer[i] === '\n') {
            i++
            this.stripMaxNewlines--
          } else if (this.buffer[i] === '\r') {
            if (i + 1 < this.buffer.length) {
              if (this.buffer[i + 1] === '\n') {
                i += 2
                this.stripMaxNewlines--
              } else {
                this.stripMaxNewlines = 0
                break
              }
            } else {
              i++
              this.stripMaxNewlines--
              this.pendingCr = true
              break
            }
          } else {
            this.stripMaxNewlines = 0
            break
          }
        }
        if (i > 0) this.buffer = this.buffer.slice(i)
        if (this.buffer.length === 0) break
      }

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
        if (this.suppressedAcc.length + endIdx > MAX_SUPPRESSED_CHARS) {
          out +=
            this.suppressedAcc +
            this.buffer.slice(0, endIdx + END_MARKER.length)
          this.emittedAny = true
          this.suppressedAcc = ''
          this.buffer = this.buffer.slice(endIdx + END_MARKER.length)
          this.suppressing = false
          continue
        }
        this.buffer = this.buffer.slice(endIdx + END_MARKER.length)
        this.suppressing = false
        this.suppressedAcc = ''
        if (!this.emittedAny) this.stripAllNewlines = true
        else this.stripMaxNewlines = 2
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
      if (this.suppressedAcc.length > MAX_SUPPRESSED_CHARS) {
        out += this.suppressedAcc + this.buffer
        this.emittedAny = true
        this.suppressedAcc = ''
        this.buffer = ''
        this.suppressing = false
      }
      break
    }

    return out
  }
}
