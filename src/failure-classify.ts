/**
 * Pure failure classification and safe diagnostic formatting across ACP RPC,
 * transport, runtime errors, and SQLite `step_type = 17` payloads.
 * @module pi-agy-acp/failure-classify
 */

import type {
  FailureDisposition,
  FailureKind,
  LlmErrorCode,
} from './protocol.ts'
export type { FailureKind } from './protocol.ts'
import { isRecord } from './util.ts'

export interface ClassifiedFailure {
  readonly kind: FailureKind
  readonly code: LlmErrorCode
  readonly disposition: FailureDisposition
  readonly message: string
  readonly needsRebuild?: boolean
  readonly poisonedSignature?: boolean
  readonly resetTimestamp?: string
  readonly retryAfterSeconds?: number
}

export interface FailureClassifyInput {
  readonly source: 'sqlite_step' | 'rpc' | 'transport' | 'error'
  readonly payload?: string
  readonly rpc?: {
    readonly method?: string
    readonly code?: number
    readonly message?: string
    readonly data?: unknown
  }
  readonly errorName?: string
  readonly message?: string
  readonly isClosedError?: boolean
  readonly reachedModel?: boolean
  readonly runtimeDisposing?: boolean
}

const DURATION_FULL_RE =
  /^(?:(?:\d+(?:\.\d*)?|\.\d+)(?:ns|[\u00b5\u03bc]s|ms|s|m|h))+$/
const DURATION_PART_RE = /(\d+(?:\.\d*)?|\.\d+)(ns|[\u00b5\u03bc]s|ms|s|m|h)/g

const DURATION_UNIT_SECONDS: Record<string, number> = {
  h: 3600,
  m: 60,
  s: 1,
  ms: 1e-3,
  '\u00b5s': 1e-6,
  '\u03bcs': 1e-6,
  ns: 1e-9,
}

/**
 * Parse a Go-style composite duration string (e.g. `32m51.529394773s`, `500ms`,
 * `250µs`, `250μs`, `1000ns`) into seconds, or `undefined` when malformed.
 */
export function parseDurationSeconds(raw: string): number | undefined {
  if (typeof raw !== 'string') return undefined
  const trimmed = raw.trim()
  if (trimmed.length === 0 || !DURATION_FULL_RE.test(trimmed)) return undefined
  let total = 0
  for (const match of trimmed.matchAll(DURATION_PART_RE)) {
    const amount = Number(match[1])
    const unit = DURATION_UNIT_SECONDS[match[2] as string]
    if (!Number.isFinite(amount) || unit === undefined) return undefined
    total += amount * unit
  }
  return Number.isFinite(total) ? total : undefined
}

const MAX_FAILURE_TEXT_CHARS = 16_384
const SAFE_TIMESTAMP_RE = /^[0-9T:\-.Z+]{4,64}$/
const SAFE_METHOD_RE = /^[A-Za-z0-9_.:/-]{1,64}$/

function extractPayloadField(
  payload: string,
  field: string,
): string | undefined {
  const jsonMatch = new RegExp(`"${field}"\\s*:\\s*"([^"]+)"`).exec(payload)
  if (jsonMatch?.[1] !== undefined) return jsonMatch[1]
  const protoQuoted = new RegExp(`\\b${field}\\s*:\\s*"([^"]+)"`).exec(payload)
  if (protoQuoted?.[1] !== undefined) return protoQuoted[1]
  const protoBare = new RegExp(`\\b${field}\\s*:\\s*([^\\s,}"]+)`).exec(payload)
  if (protoBare?.[1] !== undefined) return protoBare[1]
  return undefined
}

const AUTH_RE =
  /authentication required|not logged in|\bunauthenticated\b|\bsign\s+in\b|\b(?:http|status|code)\s*[:=]?\s*401\b|\(code\s+401\)|"code"\s*:\s*401\b|^\s*401(?:\s|:|$)/i
const PERMISSION_DENIED_RE =
  /\b(?:http|status|code)\s*[:=]?\s*403\b|\(code\s+403\)|"code"\s*:\s*403\b|^\s*403(?:\s|:|$)|\bpermission_denied\b|\bforbidden\b/i
const CONTEXT_WINDOW_RE =
  /could not convert a single message before hitting truncation|agent max token limit error|\bmax_token_limit\b|\bcontext[_ ]length[_ ]exceeded\b|\bcontext[_ ]window[_ ]exceeded\b|\bmodel_context_window_exceeded\b|\bcontext\s+(?:window|length|size)\b.*\b(?:exceed(?:ed|s|ing)?|overflow|limit|too\s+long|capacity|full)\b|\b(?:exceed(?:ed|s|ing)?|overflow|max(?:imum)?|limit)\b.*\bcontext\s+(?:window|length|size)\b|\bcontext\s+limit\s+(?:exceeded|reached)\b|\b(?:prompt|input)\s+(?:is\s+)?too\s+long\b(?=.*?\b(?:tokens?|context)\b)|\bprompt\s+exceeds\s+max\s+length\b|\b(?:input|prompt)\s+token\s+count\b.*?\bexceeds\s+(?:the\s+)?maximum\b|\b(?:input|prompt)\s+exceeds\s+(?:the\s+)?maximum\s+(?:number\s+of\s+)?tokens\b|\bexceeds\s+(?:the\s+)?(?:model'?s\s+)?maximum\s+(?:context|prompt|input)\s+(?:length|tokens)\b|\bmaximum\s+(?:context|prompt)\s+length\s+is\s+\d+|\bexceeded\s+model\s+token\s+limit\b|\bprompt\s+has\s+[\d,]+\s+tokens?\b.*\bcontext\s+size\b/i
const SHORT_RETRY_QUOTA_CEILING_SECONDS = 60
const TIMEOUT_GUARD_RE = /\b(?:timeout|timed?\s*out|deadline)\b/i
const HARD_QUOTA_RE =
  /\b(?:quota_exhausted|insufficient_quota)\b|prepaid\s+balance|spend\s+cap|out\s+of\s+budget|insufficient\s+(?:funds|credits?|balance)|billing\s+(?:limit|exhausted|disabled|required)/i
const SOFT_QUOTA_RE =
  /quota|\b(?:usage|daily|weekly|monthly|hourly|plan|account|subscription|spend)\s+limit\s+(?:reached|exceeded)\b|\bexceeded\s+your\s+(?:current\s+)?(?:usage|quota|allowance|plan|daily|weekly|monthly)\b|\breached\s+(?:your\s+monthly|today'?s)\s+.*?(?:allowance|limit)\b/i
const QUOTA_WINDOW_RE = /\b(?:hour|day|week|month|daily|weekly|monthly)\b/i
const RATE_LIMIT_PHRASE_RE =
  /\brate[\s_-]+limit(?:_exceeded)?\b|\btoo many requests\b|\bconcurrent\b|\bthrottl(?:ed|ing)\b|\badmission ceiling\b|(?<![a-z0-9])per[\s_-]+(?:minute|second)\b|\b(?:rpm|tpm|qpm|qps)\b/i
const INVALID_THINKING_SIG_RE =
  /\bmessages\.\d+\.content\.\d+(?:\.thinking\.signature: Field required|: Invalid `signature` in `thinking` block)/
const RATE_LIMIT_429_RE =
  /(?:\b(?:http|status|code)\s*[:=]?\s*429\b|\(code\s+429\)|"code"\s*:\s*429\b|^\s*429(?:\s|:|$)|\b429\s+(?:resource_exhausted|too\s+many\s+requests|rate[\s_-]+limit)\b|\bresource[\s_-]?exhausted\b)/i
const RATE_LIMIT_RE =
  /(?:\b(?:http|status|code)\s*[:=]?\s*429\b|\(code\s+429\)|"code"\s*:\s*429\b|^\s*429(?:\s|:|$)|\b429\s+(?:resource_exhausted|too\s+many\s+requests|rate[\s_-]+limit)\b|\bresource[\s_-]?exhausted\b|\brate[\s_-]+limit(?:_exceeded)?\b|\btoo many requests\b|\boverloaded\b|\bcapacity\b)/i
const OVERLOAD_RE = /\b(?:overloaded|capacity)\b/i
const HTTP_5XX_RE =
  /(?:\b(?:http|status|code)\s*[:=]?\s*(50[0234])\b|\(code\s+(50[0234])\)|"code"\s*:\s*(50[0234])\b|^\s*(50[0234])(?:\s|:|$)|\b(50[0234])\s+(?:unavailable|bad\s+gateway|gateway\s+timeout|internal(?:\s+server)?\s+error|service\s+unavailable|server\s+error|took\s+too\s+long)\b)/i
const SERVER_STATUS_LABELS: Record<string, string> = {
  '500': '500 INTERNAL',
  '502': '502 BAD_GATEWAY',
  '503': '503 UNAVAILABLE',
  '504': '504 GATEWAY_TIMEOUT',
}
const SERVER_STATUS_PATTERNS: readonly (readonly [RegExp, string])[] = [
  [/\bBAD_GATEWAY\b/, '502 BAD_GATEWAY'],
  [/\bGATEWAY_TIMEOUT\b/, '504 GATEWAY_TIMEOUT'],
  [
    /\bDEADLINE_EXCEEDED\b|"status"\s*:\s*"DEADLINE_EXCEEDED"/,
    '504 DEADLINE_EXCEEDED',
  ],
  [/"status"\s*:\s*"INTERNAL"|\bINTERNAL\s*\(code\s+500\)/, '500 INTERNAL'],
  [
    /\bSERVICE_UNAVAILABLE\b|\bUNAVAILABLE\b(?=\s*(?:\(code\s+50[0234]\)|:|,|"|$))|"status"\s*:\s*"UNAVAILABLE"|\bcode\s*[:=]\s*Unavailable\b|\bgrpc\b[^\n]*\bunavailable\b/i,
    '503 UNAVAILABLE',
  ],
]
const NOT_FOUND_RE =
  /(?:\b(?:http|status|code)\s*[:=]?\s*404\b|\(code\s+404\)|"code"\s*:\s*404\b|^\s*404(?:\s|:|$)|\b404\s+not[\s_-]*found\b)/i
const NOT_FOUND_CODE_WORD_RE = /\bNOT_FOUND\b/
const INVALID_ARGUMENT_RE =
  /(?:\b(?:http|status|code)\s*[:=]?\s*(?:400|413)\b|\(code\s+(?:400|413)\)|"code"\s*:\s*(?:400|413)\b|^\s*(?:400|413)(?:\s|:|$)|\binvalid_argument\b|\binvalid\s+(?:image|request|argument)\b|unable to process input image|(?<![a-z0-9_])request_too_large(?![a-z0-9_])|\bdecoded\s+body\s+exceeds\s+\d+\s+bytes\b)/i
const TIMEOUT_RE =
  /\bno response within \d+ms\b|\b(?:timed?\s*out|timeout|deadline\s+exceeded)\b|\bcode\s*[:=]\s*DeadlineExceeded\b|\bDeadlineExceeded\b/i
const WORKER_EXIT_RE =
  /\bagy acp exited\b|\bACP process exited\b|\bACP link unavailable\b/i
const CONFIG_ERROR_RE =
  /\b(?:ACP unavailable|missing dbghelp\.dll|Unsupported agy version|Invalid session ID returned by|ENOENT|EACCES)\b/i
const NETWORK_EOF_RE = /\bEOF\b/
const NETWORK_TRANSPORT_RE =
  /\b(?:unexpected\s+eof|connection\s+(?:reset|refused|closed|interrupted|lost|dropped|aborted)|broken\s+pipe|wsarecv|wsasend|tls\s+handshake|rst_stream|goaway|dial\s+tcp|stream\s+(?:terminated|closed|interrupted|lost|disconnected)|client\s+connection\s+lost|context\s+cancel(?:ed|led)|network\s+error|econnreset|econnaborted|etimedout|epipe|enotfound|eai_again|socket\s+hang\s+up|fetch\s+failed|other\s+side\s+closed)\b|http2:/i
const MALFORMED_ECHO_PREFIX_RE =
  /(?:(?:A response attempt was discarded because it |response )?contained an improperly formatted function call(?::\s*(?:Malformed function call:\s*)?|\s*$)|Malformed function call:\s*)/i

export function sanitizeMalformedEcho(raw: string): {
  sanitized: string
  hasMalformedEcho: boolean
} {
  const match = MALFORMED_ECHO_PREFIX_RE.exec(raw)
  if (!match) return { sanitized: raw, hasMalformedEcho: false }
  return {
    sanitized: raw.slice(0, match.index),
    hasMalformedEcho: true,
  }
}

/** Specificity rank shared between settlement and SQLite step classification. */
export function failureSpecificityRank(kind: FailureKind | undefined): number {
  switch (kind) {
    case 'disposed':
      return 10
    case 'auth':
      return 9
    case 'permission_denied':
      return 8
    case 'quota':
      return 7
    case 'invalid_thinking_signature':
    case 'stale_session':
      return 6
    case 'context_window':
      return 5
    case 'invalid_image':
    case 'invalid_payload':
    case 'invalid_request':
    case 'model_not_found':
    case 'malformed_tool_call':
    case 'config_error':
      return 4
    case 'rate_limit':
    case 'server_unavailable':
    case 'transient_not_found':
      return 3
    case 'timeout':
      return 2
    case 'network_error':
    case 'stream_incomplete':
      return 1
    default:
      return 0
  }
}

function extractFailureFacts(input: FailureClassifyInput) {
  const numericCodes: number[] = []
  const statuses: string[] = []
  const reasons: string[] = []
  const snippets: string[] = []
  let hasMalformedEcho = false
  let retryDelay: { rawDelay: string; retryAfterSeconds: number } | undefined
  let quotaResetDelay:
    | { rawDelay: string; retryAfterSeconds: number }
    | undefined
  let resetTimestamp: string | undefined

  const addSnippet = (raw: string): void => {
    const { sanitized, hasMalformedEcho: echoed } = sanitizeMalformedEcho(raw)
    if (echoed) hasMalformedEcho = true
    if (sanitized.length > 0) {
      snippets.push(sanitized.slice(0, MAX_FAILURE_TEXT_CHARS))
    }
  }

  const parseDelayValue = (
    value: unknown,
  ): { rawDelay: string; retryAfterSeconds: number } | undefined => {
    if (typeof value === 'string') {
      const parsed = parseDurationSeconds(value)
      return parsed !== undefined && parsed > 0
        ? { rawDelay: value.trim(), retryAfterSeconds: parsed }
        : undefined
    }
    if (typeof value === 'number' && Number.isFinite(value) && value > 0) {
      return {
        rawDelay: `${Number(value.toFixed(3))}s`,
        retryAfterSeconds: value,
      }
    }
    return undefined
  }

  const visitData = (node: unknown, depth = 0): void => {
    if (depth > 5 || node === undefined || node === null) return
    if (typeof node === 'string') {
      if (node.length > 0) addSnippet(node)
      return
    }
    if (Array.isArray(node)) {
      for (let i = 0; i < Math.min(node.length, 16); i++) {
        visitData(node[i], depth + 1)
      }
      return
    }
    if (!isRecord(node)) return
    visitData(node.error, depth + 1)
    visitData(node.metadata, depth + 1)
    visitData(node.details, depth + 1)
    const rawCode = node.code ?? node.errorCode ?? node.error_code
    if (typeof rawCode === 'number' && Number.isSafeInteger(rawCode)) {
      numericCodes.push(rawCode)
    } else if (typeof rawCode === 'string' && rawCode.trim().length > 0) {
      const n = Number(rawCode)
      if (Number.isSafeInteger(n)) numericCodes.push(n)
      else {
        statuses.push(rawCode.trim().slice(0, 64))
        snippets.push(rawCode.trim().slice(0, 256))
      }
    }
    for (const k of ['status', 'type'] as const) {
      const v = node[k]
      if (typeof v === 'string' && v.trim().length > 0) {
        const s = v.trim().slice(0, 64)
        statuses.push(s)
        snippets.push(`status:${s}`)
      } else if (
        k === 'status' &&
        typeof v === 'number' &&
        Number.isSafeInteger(v) &&
        v >= 100 &&
        v <= 599
      ) {
        numericCodes.push(v)
      }
    }
    if (typeof node.reason === 'string' && node.reason.trim().length > 0) {
      const r = node.reason.trim().slice(0, 128)
      reasons.push(r)
      snippets.push(`reason:${r}`)
    }
    for (const k of ['message', 'detail'] as const) {
      const v = node[k]
      if (typeof v === 'string' && v.length > 0) {
        addSnippet(v)
      }
    }
    retryDelay ??= parseDelayValue(
      node.retryDelay ??
        node.retry_delay ??
        node.retryAfter ??
        node.retry_after ??
        node.retryAfterSeconds ??
        node.retry_after_seconds,
    )
    quotaResetDelay ??= parseDelayValue(
      node.quotaResetDelay ?? node.quota_reset_delay,
    )
    const ts =
      node.quotaResetTimeStamp ??
      node.quota_reset_timestamp ??
      node.resetTime ??
      node.reset_time
    if (
      resetTimestamp === undefined &&
      typeof ts === 'string' &&
      SAFE_TIMESTAMP_RE.test(ts.trim())
    ) {
      resetTimestamp = ts.trim()
    }
  }

  if (input.source === 'sqlite_step') {
    if (typeof input.payload === 'string' && input.payload.length > 0) {
      addSnippet(input.payload)
    }
  } else if (input.source === 'rpc' && input.rpc !== undefined) {
    if (
      typeof input.rpc.code === 'number' &&
      Number.isSafeInteger(input.rpc.code)
    ) {
      numericCodes.push(input.rpc.code)
    }
    if (typeof input.rpc.message === 'string' && input.rpc.message.length > 0) {
      addSnippet(input.rpc.message)
    }
    visitData(input.rpc.data)
  } else if (typeof input.message === 'string' && input.message.length > 0) {
    addSnippet(input.message)
  }

  const text = snippets.join(' ').slice(0, MAX_FAILURE_TEXT_CHARS)
  const rawTs = resetTimestamp ?? extractPayloadField(text, 'quotaResetTimeStamp')
  resetTimestamp =
    rawTs !== undefined && SAFE_TIMESTAMP_RE.test(rawTs.trim())
      ? rawTs.trim()
      : undefined
  retryDelay ??= parseDelayValue(extractPayloadField(text, 'retryDelay'))
  quotaResetDelay ??= parseDelayValue(
    extractPayloadField(text, 'quotaResetDelay'),
  )
  return {
    text,
    numericCodes,
    statuses,
    reasons,
    hasMalformedEcho,
    retryDelay,
    quotaResetDelay,
    resetTimestamp,
  }
}

function classifyTransientServerStatus(
  text: string,
  numericCodes: readonly number[] = [],
  statuses: readonly string[] = [],
): string | undefined {
  for (const code of numericCodes) {
    const label = SERVER_STATUS_LABELS[String(code)]
    if (label !== undefined) return label
  }
  for (const status of statuses) {
    const upper = status.toUpperCase()
    if (upper === 'BAD_GATEWAY') return '502 BAD_GATEWAY'
    if (upper === 'GATEWAY_TIMEOUT') return '504 GATEWAY_TIMEOUT'
    if (upper === 'DEADLINE_EXCEEDED') return '504 DEADLINE_EXCEEDED'
    if (upper === 'INTERNAL') return '500 INTERNAL'
    if (upper === 'UNAVAILABLE' || upper === 'SERVICE_UNAVAILABLE') {
      return '503 UNAVAILABLE'
    }
  }
  const http5xx = HTTP_5XX_RE.exec(text)
  const code5xx =
    http5xx?.[1] ?? http5xx?.[2] ?? http5xx?.[3] ?? http5xx?.[4] ?? http5xx?.[5]
  if (code5xx !== undefined) {
    return SERVER_STATUS_LABELS[code5xx] ?? `HTTP ${code5xx}`
  }
  for (const [pattern, label] of SERVER_STATUS_PATTERNS) {
    if (pattern.test(text)) return label
  }
  return undefined
}

/** Format a bounded debug diagnostic string containing only safe classified metadata (never raw RPC/stderr/prompt/credential text). */
export function formatSafeFailureDiagnostic(
  classified: {
    readonly code: LlmErrorCode
    readonly disposition?: FailureDisposition
    readonly retryAfterSeconds?: number
    readonly kind?: FailureKind
  },
  context?: {
    readonly source?: string
    readonly rpcCode?: number
    readonly method?: string
  },
): string {
  const safeMethod =
    context?.method !== undefined && SAFE_METHOD_RE.test(context.method)
      ? context.method
      : undefined
  const safeSource =
    context?.source !== undefined && SAFE_METHOD_RE.test(context.source)
      ? context.source
      : undefined
  const parts = [
    `failure code=${classified.code}`,
    ...(classified.kind ? [`kind=${classified.kind}`] : []),
    ...(classified.disposition ? [`disposition=${classified.disposition}`] : []),
    ...(safeSource ? [`source=${safeSource}`] : []),
    ...(safeMethod ? [`method=${safeMethod}`] : []),
    ...(context?.rpcCode !== undefined && Number.isSafeInteger(context.rpcCode)
      ? [`rpcCode=${context.rpcCode}`]
      : []),
    ...(classified.retryAfterSeconds !== undefined &&
    Number.isFinite(classified.retryAfterSeconds)
      ? [`retryAfter=${classified.retryAfterSeconds}s`]
      : []),
  ]
  return parts.join(' ')
}

/**
 * Unified failure classifier across SQLite `step_type = 17`, ACP JSON-RPC errors
 * (`code`, `message`, allowlisted `data`), transport closures, worker exits, and
 * runtime exceptions. Never pastes raw RPC, stderr, or protobuf text into decision messages.
 */
export function classifyFailure(
  input: FailureClassifyInput,
): ClassifiedFailure {
  const facts = extractFailureFacts(input)
  const { text, numericCodes, statuses, reasons, retryDelay, quotaResetDelay, resetTimestamp } =
    facts
  const reachedModel = input.reachedModel === true

  if (input.errorName === 'AbortError') {
    return {
      kind: 'aborted',
      code: 'ABORTED',
      disposition: 'aborted',
      message: 'Request aborted',
    }
  }

  if (
    input.runtimeDisposing === true ||
    /\bAntigravity ACP runtime is disposed\b/i.test(text)
  ) {
    return {
      kind: 'disposed',
      code: 'PROVIDER_ERROR',
      disposition: 'permanent',
      message: 'Antigravity ACP runtime is disposed.',
    }
  }

  if (/\bACP process stopped\b/i.test(text)) {
    return {
      kind: 'unknown_error',
      code: 'PROVIDER_ERROR',
      disposition: 'permanent',
      message: 'Antigravity ACP process stopped',
    }
  }

  if (numericCodes.includes(-32002)) {
    return {
      kind: 'stale_session',
      code: 'PROVIDER_ERROR',
      disposition: 'stale_session',
      needsRebuild: true,
      message: 'Antigravity ACP session is stale or missing; rebuilding session',
    }
  }

  if (
    INVALID_THINKING_SIG_RE.test(text) ||
    reasons.some((r) => /INVALID_THINKING_SIGNATURE/i.test(r))
  ) {
    return {
      kind: 'invalid_thinking_signature',
      code: 'PROVIDER_ERROR',
      disposition: 'stale_session',
      needsRebuild: true,
      poisonedSignature: true,
      message:
        'Antigravity rejected an invalid thinking signature; rebuilding session on the next turn',
    }
  }

  if (
    numericCodes.includes(401) ||
    statuses.some((s) => /^UNAUTHENTICATED$/i.test(s)) ||
    AUTH_RE.test(text)
  ) {
    return {
      kind: 'auth',
      code: 'AUTH',
      disposition: 'permanent',
      message:
        'Antigravity requires sign-in: run `agy` once in a terminal or `agy acp --login` for headless/SSH setups (401 UNAUTHENTICATED)',
    }
  }

  const is429 =
    numericCodes.includes(429) ||
    statuses.some((s) => /^RESOURCE_EXHAUSTED$/i.test(s))
  const isOverflowText =
    !TIMEOUT_GUARD_RE.test(text) && CONTEXT_WINDOW_RE.test(text)
  const isExplicitQuota =
    reasons.some((r) => /\bQUOTA_EXHAUSTED\b/i.test(r)) ||
    HARD_QUOTA_RE.test(text) ||
    ((SOFT_QUOTA_RE.test(text) ||
      resetTimestamp !== undefined ||
      quotaResetDelay !== undefined) &&
      !RATE_LIMIT_PHRASE_RE.test(text) &&
      !isOverflowText &&
      !(
        (is429 || RATE_LIMIT_429_RE.test(text)) &&
        !QUOTA_WINDOW_RE.test(text) &&
        resetTimestamp === undefined &&
        quotaResetDelay === undefined &&
        retryDelay !== undefined &&
        retryDelay.retryAfterSeconds <= SHORT_RETRY_QUOTA_CEILING_SECONDS
      ))
  if (isExplicitQuota) {
    const quotaDelay = quotaResetDelay ?? retryDelay
    const details: string[] = []
    if (resetTimestamp !== undefined) {
      details.push(`resets at ${resetTimestamp}`)
    }
    if (quotaDelay !== undefined) {
      details.push(`retry in ${quotaDelay.rawDelay}`)
    }
    const suffix = details.length > 0 ? ` (${details.join(', ')})` : ''
    return {
      kind: 'quota',
      code: 'QUOTA',
      disposition: 'permanent',
      message: `Antigravity quota exceeded${suffix}`,
      ...(resetTimestamp !== undefined ? { resetTimestamp } : {}),
      ...(quotaDelay !== undefined
        ? { retryAfterSeconds: quotaDelay.retryAfterSeconds }
        : {}),
    }
  }

  if (
    numericCodes.includes(403) ||
    statuses.some((s) => /^PERMISSION_DENIED$/i.test(s)) ||
    PERMISSION_DENIED_RE.test(text)
  ) {
    return {
      kind: 'permission_denied',
      code: 'PERMISSION_DENIED',
      disposition: 'permanent',
      message: 'Antigravity permission denied (403 PERMISSION_DENIED)',
    }
  }

  if (CONFIG_ERROR_RE.test(text)) {
    return {
      kind: 'config_error',
      code: 'PROVIDER_ERROR',
      disposition: 'permanent',
      message: 'Antigravity ACP configuration or protocol error',
    }
  }

  if (
    !TIMEOUT_GUARD_RE.test(text) &&
    !RATE_LIMIT_PHRASE_RE.test(text) &&
    (reasons.some((r) =>
      /^(?:CONTEXT_LENGTH_EXCEEDED|CONTEXT_WINDOW_EXCEEDED)$/i.test(r),
    ) ||
      CONTEXT_WINDOW_RE.test(text))
  ) {
    return {
      kind: 'context_window',
      code: 'CONTEXT_WINDOW_EXCEEDED',
      disposition: 'context_overflow',
      message: 'context_length_exceeded: Antigravity context window exceeded',
    }
  }

  if (
    numericCodes.includes(400) ||
    numericCodes.includes(413) ||
    statuses.some((s) => /^INVALID_ARGUMENT$/i.test(s)) ||
    INVALID_ARGUMENT_RE.test(text)
  ) {
    const isImage = /Unable to process input image/i.test(text)
    return {
      kind: isImage ? 'invalid_image' : 'invalid_request',
      code: 'INVALID_REQUEST',
      disposition: 'permanent',
      message: isImage
        ? 'Antigravity rejected the request (400 INVALID_ARGUMENT): Unable to process input image'
        : 'Antigravity rejected the request (400 INVALID_ARGUMENT)',
    }
  }

  if (
    numericCodes.includes(404) ||
    statuses.some((s) => /^NOT_FOUND$/i.test(s)) ||
    NOT_FOUND_RE.test(text) ||
    NOT_FOUND_CODE_WORD_RE.test(text)
  ) {
    if (reachedModel) {
      return {
        kind: 'transient_not_found',
        code: 'SERVER',
        disposition: 'transient',
        message:
          'Antigravity upstream stream returned 404 after reaching the model',
      }
    }
    return {
      kind: 'model_not_found',
      code: 'UNKNOWN_MODEL',
      disposition: 'permanent',
      message: 'Antigravity model is unavailable (404 NOT_FOUND)',
    }
  }

  if (
    numericCodes.some((c) => c === -32600 || c === -32601 || c === -32602)
  ) {
    return {
      kind: 'invalid_request',
      code: 'INVALID_REQUEST',
      disposition: 'permanent',
      message: 'Antigravity rejected the request (invalid RPC request)',
    }
  }

  if (
    facts.hasMalformedEcho ||
    reasons.some((r) => /^MALFORMED_FUNCTION_CALL$/i.test(r))
  ) {
    return {
      kind: 'malformed_tool_call',
      code: 'PROVIDER_ERROR',
      disposition: 'permanent',
      message: 'Antigravity model generated a malformed tool call',
    }
  }

  if (
    is429 ||
    reasons.some((r) => /\bRATE_LIMIT/i.test(r)) ||
    RATE_LIMIT_RE.test(text) ||
    RATE_LIMIT_PHRASE_RE.test(text)
  ) {
    const is429Text = is429 || RATE_LIMIT_429_RE.test(text)
    const serverStatus = !is429Text
      ? classifyTransientServerStatus(text, numericCodes, statuses)
      : undefined
    const details: string[] = []
    if (serverStatus !== undefined) details.push(serverStatus)
    if (retryDelay !== undefined) details.push(`retry in ${retryDelay.rawDelay}`)
    const suffix = details.length > 0 ? ` (${details.join(', ')})` : ''
    const baseMessage = is429Text
      ? 'Antigravity rate limit exceeded (429 RESOURCE_EXHAUSTED)'
      : OVERLOAD_RE.test(text)
        ? 'Antigravity model is temporarily overloaded or at capacity'
        : 'Antigravity rate limit exceeded'
    return {
      kind: 'rate_limit',
      code: 'RATE_LIMIT',
      disposition: 'transient',
      message: `${baseMessage}${suffix}`,
      ...(retryDelay !== undefined
        ? { retryAfterSeconds: retryDelay.retryAfterSeconds }
        : {}),
    }
  }

  const serverStatus = classifyTransientServerStatus(
    text,
    numericCodes,
    statuses,
  )
  if (serverStatus !== undefined) {
    const details = [serverStatus]
    if (retryDelay !== undefined) details.push(`retry in ${retryDelay.rawDelay}`)
    return {
      kind: 'server_unavailable',
      code: 'SERVER',
      disposition: 'transient',
      message: `Antigravity upstream server error (${details.join(', ')})`,
      ...(retryDelay !== undefined
        ? { retryAfterSeconds: retryDelay.retryAfterSeconds }
        : {}),
    }
  }

  if (TIMEOUT_RE.test(text)) {
    return {
      kind: 'timeout',
      code: 'TIMEOUT',
      disposition: 'transient',
      message: 'Antigravity request timeout',
    }
  }

  if (input.isClosedError === true || WORKER_EXIT_RE.test(text)) {
    return {
      kind: 'network_error',
      code: 'TRANSPORT',
      disposition: 'transient',
      message:
        'Antigravity network error: ACP worker exited or connection closed',
    }
  }

  if (NETWORK_EOF_RE.test(text) || NETWORK_TRANSPORT_RE.test(text)) {
    return {
      kind: 'network_error',
      code: 'TRANSPORT',
      disposition: 'transient',
      message: 'Antigravity upstream network error',
    }
  }

  if (input.source === 'sqlite_step') {
    return {
      kind: 'unknown_step_error',
      code: 'PROVIDER_ERROR',
      disposition: 'permanent',
      message: 'Antigravity step failed (unclassified provider error)',
    }
  }

  return {
    kind: 'unknown_error',
    code: 'PROVIDER_ERROR',
    disposition: 'permanent',
    message: 'Antigravity provider failure',
  }
}

/**
 * Classify a terminal `steps` error payload (`step_type = 17`) into a structured
 * error for the runtime, or `undefined` when empty.
 */
export function classifyStepErrorPayload(
  payload: string,
  reachedModel: boolean,
  hasMalformedEcho = false,
): ClassifiedFailure | undefined {
  if (typeof payload !== 'string') return undefined
  if (payload.length === 0 && !hasMalformedEcho) return undefined
  const res =
    payload.length > 0
      ? classifyFailure({
          source: 'sqlite_step',
          payload,
          reachedModel,
        })
      : undefined
  if (
    hasMalformedEcho &&
    (res === undefined ||
      failureSpecificityRank(res.kind) <
        failureSpecificityRank('malformed_tool_call'))
  ) {
    return {
      kind: 'malformed_tool_call',
      code: 'PROVIDER_ERROR',
      disposition: 'permanent',
      message: 'Antigravity model generated a malformed tool call',
    }
  }
  return res
}

/**
 * Sanitize and deduplicate raw error strings into `parts`.
 * Returns `true` if any part carried an echoed malformed-tool-call marker.
 */
export function appendSanitizedErrorParts(
  parts: string[],
  rawParts: readonly string[],
): boolean {
  let hasMalformedEcho = false
  for (const raw of rawParts) {
    const res = sanitizeMalformedEcho(raw)
    if (res.hasMalformedEcho) hasMalformedEcho = true
    if (res.sanitized.length > 0 && !parts.includes(res.sanitized)) {
      parts.push(res.sanitized)
    }
  }
  return hasMalformedEcho
}
