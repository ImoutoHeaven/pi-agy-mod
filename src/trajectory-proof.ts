/**
 * Static `agy 1.5.29` protobuf trajectory decoders, length-delimited SHA-256
 * trajectory digest hashing, and durable input/answer/tool-batch verification.
 * @module pi-agy-acp/trajectory-proof
 */

import { createHash } from 'node:crypto'
import { digest } from './util.ts'

export const STEP_TYPE = {
  USER_INPUT: 14,
  PLANNER_RESPONSE: 15,
  ERROR_MESSAGE: 17,
  CHECKPOINT: 23,
  MCP_TOOL: 38,
  SYSTEM_MESSAGE: 101,
  GENERIC: 132,
} as const

export const STEP_STATUS = {
  UNSPECIFIED: 0,
  PENDING: 1,
  RUNNING: 2,
  DONE: 3,
  INVALID: 4,
  CLEARED: 5,
  CANCELED: 6,
  ERROR: 7,
  GENERATING: 8,
  WAITING: 9,
  QUEUED: 11,
  INTERRUPTED: 12,
} as const

export const STOP_REASON = {
  STOP_PATTERN: 2,
  MAX_TOKENS: 3,
  FUNCTION_CALL: 10,
  CONTENT_FILTER: 11,
  MALFORMED_FUNCTION_CALL: 14,
} as const

export const SAFE_PLANNER_STOP_REASONS: ReadonlySet<number> = new Set([2, 3, 10, 11])
export const CLEAN_PLANNER_STOP_REASONS: ReadonlySet<number> = new Set([2, 10, 11])

export const STEPS_1529_COLUMNS = [
  'idx',
  'step_type',
  'status',
  'has_subtrajectory',
  'metadata',
  'error_details',
  'task_details',
  'step_payload',
] as const

export const TRAJECTORY_DIGEST_VERSION = 1 as const
export const TRAJECTORY_DIGEST_RE = /^sha256:v1:([0-9a-f]{64})$/

const MAX_VARINT_SHIFT = 63n
const MAX_PROTO_DEPTH = 16
const utf8 = new TextDecoder('utf-8', { fatal: true })

function readVarint(buf: Uint8Array, start: number): [bigint, number] | undefined {
  let value = 0n
  let shift = 0n
  let pos = start
  while (pos < buf.length && shift <= MAX_VARINT_SHIFT) {
    const b = buf[pos++] as number
    value |= BigInt(b & 0x7f) << shift
    if ((b & 0x80) === 0) return [value, pos]
    shift += 7n
  }
  return undefined
}

/** Iterate protobuf wire fields strictly; returns `false` on any malformed byte. */
export function walkProto(
  buf: Uint8Array,
  visit: (field: number, wireType: 0 | 1 | 2 | 5, varint: bigint, bytes?: Uint8Array) => boolean | void,
): boolean {
  let pos = 0
  while (pos < buf.length) {
    const tag = readVarint(buf, pos)
    if (!tag) return false
    pos = tag[1]
    const field = Number(tag[0] >> 3n)
    const wt = Number(tag[0] & 7n)
    if (!Number.isSafeInteger(field) || field <= 0) return false
    if (wt === 0) {
      const val = readVarint(buf, pos)
      if (!val) return false
      pos = val[1]
      if (visit(field, 0, val[0]) === false) return false
    } else if (wt === 1) {
      if (pos + 8 > buf.length) return false
      if (visit(field, 1, 0n, buf.subarray(pos, pos + 8)) === false) return false
      pos += 8
    } else if (wt === 2) {
      const len = readVarint(buf, pos)
      if (!len) return false
      const n = Number(len[0])
      if (!Number.isSafeInteger(n) || n < 0 || len[1] + n > buf.length) return false
      pos = len[1] + n
      if (visit(field, 2, 0n, buf.subarray(len[1], pos)) === false) return false
    } else if (wt === 5) {
      if (pos + 4 > buf.length) return false
      if (visit(field, 5, 0n, buf.subarray(pos, pos + 4)) === false) return false
      pos += 4
    } else {
      return false
    }
  }
  return true
}

function decodeUtf8(bytes: Uint8Array | undefined): string | null {
  if (!bytes) return null
  try {
    return utf8.decode(bytes)
  } catch {
    return null
  }
}

function decodePackedUint32(bytes: Uint8Array, out: number[]): boolean {
  let pos = 0
  while (pos < bytes.length) {
    const v = readVarint(bytes, pos)
    if (!v) return false
    pos = v[1]
    const n = Number(v[0])
    if (!Number.isSafeInteger(n) || n < 0 || n > 0xffff_ffff) return false
    out.push(n)
  }
  return true
}

function asInt32(v: bigint): number {
  const u = v & 0xffff_ffffn
  return Number(u >= 0x8000_0000n ? u - 0x1_0000_0000n : u)
}

export interface ExpectedImageContent {
  readonly data: string
  readonly mimeType: string
}

export type VerifiedImageEntry =
  | { readonly verifiable: true; readonly mimeType: string; readonly sha256: string }
  | { readonly verifiable: false }

function hashRawImage(mimeType: string, bytes: Uint8Array): VerifiedImageEntry {
  if (!mimeType || bytes.byteLength === 0) return { verifiable: false }
  return { verifiable: true, mimeType, sha256: createHash('sha256').update(bytes).digest('hex') }
}

const STRICT_BASE64_RE =
  /^(?:[A-Za-z0-9+/]{4})*(?:[A-Za-z0-9+/]{2}==|[A-Za-z0-9+/]{3}=|[A-Za-z0-9+/]{4})$/

function hashBase64Image(mimeType: string, b64: string): VerifiedImageEntry {
  if (!mimeType || !STRICT_BASE64_RE.test(b64)) return { verifiable: false }
  const bytes = Buffer.from(b64, 'base64')
  return bytes.byteLength > 0 && bytes.toString('base64') === b64
    ? hashRawImage(mimeType, bytes)
    : { verifiable: false }
}

export function verifyImageSequence(
  actual: readonly VerifiedImageEntry[],
  expected: readonly ExpectedImageContent[],
): boolean {
  if (actual.length !== expected.length) return false
  for (let i = 0; i < expected.length; i++) {
    const a = actual[i]!
    const e = hashBase64Image(expected[i]!.mimeType, expected[i]!.data)
    if (!a.verifiable || !e.verifiable || a.mimeType !== e.mimeType || a.sha256 !== e.sha256) {
      return false
    }
  }
  return true
}

const STEP_ONEOF_FIELD: Readonly<Record<number, number>> = {
  [STEP_TYPE.USER_INPUT]: 19,
  [STEP_TYPE.PLANNER_RESPONSE]: 20,
  [STEP_TYPE.ERROR_MESSAGE]: 24,
  [STEP_TYPE.CHECKPOINT]: 30,
  [STEP_TYPE.MCP_TOOL]: 47,
  [STEP_TYPE.SYSTEM_MESSAGE]: 114,
  [STEP_TYPE.GENERIC]: 140,
}

const OUTER_STEP_FIELDS: ReadonlySet<number> = new Set([1, 4, 5, 6, 31, 133, 147, 148, 158, 19, 20, 24, 30, 47, 114, 140])

export interface UnwrappedStepPayload {
  readonly innerBytes: Uint8Array
  readonly outerMetadataBytes?: Uint8Array
  readonly outerErrorBytes?: Uint8Array
}

/** Unwrap outer `gemini_coder.Step` or raw inner step bytes; fail closed on mismatch. */
export function unwrapStepPayload(
  stepType: number,
  raw: Uint8Array,
  rowStatus?: number,
): UnwrappedStepPayload | null {
  const expectedOneof = STEP_ONEOF_FIELD[stepType]
  let outerType: number | undefined
  let outerStatus: number | undefined
  let outerMetadataBytes: Uint8Array | undefined
  let outerErrorBytes: Uint8Array | undefined
  let oneofBytes: Uint8Array | undefined
  let hasNonOuterField = false
  let hasField1Wire2 = false

  const ok = walkProto(raw, (field, wt, v, bytes) => {
    if (field === 1 && wt === 0) outerType = Number(v)
    else if (field === 1 && wt === 2) {
      hasField1Wire2 = true
      hasNonOuterField = true
    } else if (field === 4 && wt === 0) outerStatus = Number(v)
    else if (field === 5 && wt === 2) outerMetadataBytes = bytes
    else if (field === 31 && wt === 2) outerErrorBytes = bytes
    else if (expectedOneof !== undefined && field === expectedOneof && wt === 2) oneofBytes = bytes
    else if (!OUTER_STEP_FIELDS.has(field)) hasNonOuterField = true
  })
  if (!ok) return null

  if (outerType !== undefined || outerStatus !== undefined) {
    if (outerType !== undefined && outerType !== stepType) return null
    if (outerStatus !== undefined && rowStatus !== undefined && outerStatus !== rowStatus) return null
    if (hasField1Wire2) return null
    if (oneofBytes !== undefined) {
      return {
        innerBytes: oneofBytes,
        ...(outerMetadataBytes ? { outerMetadataBytes } : {}),
        ...(outerErrorBytes ? { outerErrorBytes } : {}),
      }
    }
    if (stepType === STEP_TYPE.ERROR_MESSAGE && outerErrorBytes) {
      return {
        innerBytes: new Uint8Array(0),
        ...(outerMetadataBytes ? { outerMetadataBytes } : {}),
        outerErrorBytes,
      }
    }
    return null
  }

  if (oneofBytes !== undefined && !hasNonOuterField) {
    if (stepType !== STEP_TYPE.USER_INPUT && stepType !== STEP_TYPE.PLANNER_RESPONSE) {
      return {
        innerBytes: oneofBytes,
        ...(outerMetadataBytes ? { outerMetadataBytes } : {}),
        ...(outerErrorBytes ? { outerErrorBytes } : {}),
      }
    }
    let nonEmptySub = false
    if (walkProto(oneofBytes, () => { nonEmptySub = true }) && nonEmptySub) {
      return {
        innerBytes: oneofBytes,
        ...(outerMetadataBytes ? { outerMetadataBytes } : {}),
        ...(outerErrorBytes ? { outerErrorBytes } : {}),
      }
    }
  }
  return { innerBytes: raw }
}

export function decodeErrorDetails(
  bytes: Uint8Array,
): { text: string; isBenign: boolean; parts: readonly string[] } | null {
  let userMsg = ''
  let shortMsg = ''
  let fullMsg = ''
  let modelMsg = ''
  let details = ''
  let errorCode = 0
  let isBenign = false
  const rpc: string[] = []
  const ok = walkProto(bytes, (field, wt, v, b) => {
    if (wt === 0 && field === 4) isBenign = v !== 0n
    else if (wt === 0 && field === 7) errorCode = Number(v)
    else if (wt === 2 && b) {
      const s = decodeUtf8(b)
      if (s === null) return false
      if (field === 1) userMsg = s
      else if (field === 2) shortMsg = s
      else if (field === 3) fullMsg = s
      else if (field === 5) details = s
      else if (field === 9) modelMsg = s
      else if (field === 10 && s.length > 0) rpc.push(s)
    }
  })
  if (!ok) return null
  const parts: string[] = []
  for (const s of [fullMsg, modelMsg, ...rpc, shortMsg, userMsg, details]) {
    if (s && !parts.includes(s)) parts.push(s)
  }
  if (parts.length === 0 && errorCode > 0) parts.push(`code ${errorCode}`)
  return { text: parts.join(' | '), isBenign, parts }
}

export function decodeErrorMessageParts(
  bytes: Uint8Array,
): readonly string[] | null {
  let parts: readonly string[] = []
  const ok = walkProto(bytes, (field, wt, _v, b) => {
    if (field === 3 && wt === 2 && b) {
      const d = decodeErrorDetails(b)
      if (d === null) return false
      parts = d.parts
    }
  })
  return ok ? parts : null
}

interface ChatToolCall {
  id?: string
  name?: string
  argumentsJson?: string
}

function decodeChatToolCall(bytes: Uint8Array): ChatToolCall | null {
  const tc: ChatToolCall = {}
  const ok = walkProto(bytes, (field, wt, _v, b) => {
    if (field === 1 || field === 2 || field === 3) {
      if (wt !== 2 || !b) return false
      const s = decodeUtf8(b)
      if (s === null) return false
      if (field === 1) tc.id = s
      else if (field === 2) tc.name = s
      else tc.argumentsJson = s
    }
  })
  return ok ? tc : null
}

export interface DecodedStepMetadata {
  readonly toolCall?: ChatToolCall
  readonly executionId?: string
}

export function decodeStepMetadata(bytes: Uint8Array): DecodedStepMetadata | null {
  let toolCall: ChatToolCall | undefined
  let executionId: string | undefined
  const ok = walkProto(bytes, (field, wt, _v, b) => {
    if (field === 4 && wt === 2 && b) {
      const decoded = decodeChatToolCall(b)
      if (decoded === null) return false
      toolCall = decoded
    } else if (field === 12) {
      if (wt !== 2 || !b) return false
      const s = decodeUtf8(b)
      if (s === null || s.length === 0) return false
      if (executionId !== undefined && executionId !== s) return false
      executionId = s
    }
  })
  return ok ? { ...(toolCall ? { toolCall } : {}), ...(executionId !== undefined ? { executionId } : {}) } : null
}

function decodeImageData(bytes: Uint8Array): VerifiedImageEntry {
  let b64 = ''
  let mime = ''
  const ok = walkProto(bytes, (field, wt, _v, b) => {
    if (wt !== 2 || !b) return
    const s = decodeUtf8(b)
    if (s === null) return false
    if (field === 1) b64 = s
    else if (field === 2) mime = s
  })
  return ok ? hashBase64Image(mime, b64) : { verifiable: false }
}

function decodeMedia(bytes: Uint8Array): VerifiedImageEntry {
  let mime = ''
  let inlineData: Uint8Array | undefined
  const ok = walkProto(bytes, (field, wt, _v, b) => {
    if (field === 1 && wt === 2 && b) {
      const s = decodeUtf8(b)
      if (s === null) return false
      mime = s
    } else if (field === 2 && wt === 2) {
      inlineData = b
    }
  })
  return ok && inlineData ? hashRawImage(mime, inlineData) : { verifiable: false }
}

export function decodeUserInput(
  bytes: Uint8Array,
): { texts: string[]; images: VerifiedImageEntry[] } | null {
  let f1Text: string | undefined
  let f2Text: string | undefined
  const f3Fragments: string[] = []
  const images: VerifiedImageEntry[] = []
  const ok = walkProto(bytes, (field, wt, _v, b) => {
    if (field === 1 || field === 2) {
      if (wt !== 2 || !b) return false
      const s = decodeUtf8(b)
      if (s === null) return false
      if (field === 1) {
        if (f1Text !== undefined && f1Text !== s) return false
        f1Text = s
      } else {
        if (f2Text !== undefined && f2Text !== s) return false
        f2Text = s
      }
    } else if (field === 3) {
      if (wt !== 2 || !b) return false
      return walkProto(b, (sf, swt, _sv, sb) => {
        if (sf === 1) {
          if (swt !== 2 || !sb) return false
          const s = decodeUtf8(sb)
          if (s === null) return false
          f3Fragments.push(s)
        }
      })
    } else if (wt === 2 && b) {
      if (field === 5) images.push(decodeImageData(b))
      else if (field === 9) images.push(decodeMedia(b))
    }
  })
  if (!ok) return null
  const joinedFragments = f3Fragments.length > 0 ? f3Fragments.join('') : undefined
  if (f2Text !== undefined && joinedFragments !== undefined && joinedFragments !== f2Text) {
    return null
  }
  if (f1Text !== undefined) {
    if (f2Text !== undefined && f1Text !== f2Text) return null
    if (joinedFragments !== undefined && f1Text !== joinedFragments) return null
  }
  const canonicalText = f2Text ?? joinedFragments ?? f1Text
  const texts = canonicalText !== undefined && canonicalText.length > 0 ? [canonicalText] : []
  return { texts, images }
}

function decodeGenaiStruct(bytes: Uint8Array, depth: number): Record<string, unknown> | null {
  if (depth > MAX_PROTO_DEPTH) return null
  const out: Record<string, unknown> = {}
  const ok = walkProto(bytes, (field, wt, _v, b) => {
    if (field !== 1 || wt !== 2 || !b) return
    let key: string | undefined
    let val: unknown = null
    const entryOk = walkProto(b, (ef, ewt, _ev, eb) => {
      if (ef === 1 && ewt === 2 && eb) {
        const s = decodeUtf8(eb)
        if (s === null) return false
        key = s
      } else if (ef === 2 && ewt === 2 && eb) {
        const dv = decodeGenaiValue(eb, depth + 1)
        if (!dv) return false
        val = dv.value
      }
    })
    if (!entryOk) return false
    if (key !== undefined) out[key] = val
  })
  return ok ? out : null
}

function decodeGenaiContent(
  bytes: Uint8Array,
  depth: number,
): { text: string; images: VerifiedImageEntry[]; hasContent: boolean } | null {
  if (depth > MAX_PROTO_DEPTH) return null
  const texts: string[] = []
  const images: VerifiedImageEntry[] = []
  const ok = walkProto(bytes, (field, wt, _v, b) => {
    if (wt !== 2 || !b) return
    if (field === 10) {
      return walkProto(b, (tf, twt, _tv, tb) => {
        if (tf === 3 && twt === 2 && tb) {
          const s = decodeUtf8(tb)
          if (s === null) return false
          texts.push(s)
        }
      })
    } else if (field === 11) {
      let data: Uint8Array | undefined
      let mime = ''
      const imgOk = walkProto(b, (imf, imwt, _imv, imb) => {
        if (imf === 2 && imwt === 2) data = imb
        else if (imf === 8 && imwt === 2 && imb) {
          const s = decodeUtf8(imb)
          if (s === null) return false
          mime = s
        }
      })
      images.push(imgOk && data ? hashRawImage(mime, data) : { verifiable: false })
    }
  })
  return ok
    ? {
        text: texts.join(''),
        images,
        hasContent: texts.length > 0 || images.length > 0,
      }
    : null
}

function decodeGenaiValue(
  bytes: Uint8Array,
  depth: number,
): { value: unknown; text: string; images: VerifiedImageEntry[]; hasContent: boolean } | undefined {
  if (depth > MAX_PROTO_DEPTH) return undefined
  let value: unknown = null
  let text = ''
  let hasContent = false
  const images: VerifiedImageEntry[] = []
  const ok = walkProto(bytes, (field, wt, v, b) => {
    if (field === 1 && wt === 0) value = null
    else if (field === 2 && wt === 1 && b) {
      const n = new DataView(b.buffer, b.byteOffset, b.byteLength).getFloat64(0, true)
      value = n
      text = String(n)
      hasContent = true
    } else if (field === 3 && wt === 2 && b) {
      const s = decodeUtf8(b)
      if (s === null) return false
      value = s
      text = s
      hasContent = true
    } else if (field === 4 && wt === 0) {
      const boolVal = v !== 0n
      value = boolVal
      text = String(boolVal)
      hasContent = true
    } else if (field === 5 && wt === 2 && b) {
      const st = decodeGenaiStruct(b, depth + 1)
      if (!st) return false
      value = st
      text = JSON.stringify(st)
      hasContent = true
    } else if (field === 6 && wt === 2 && b) {
      const arr: unknown[] = []
      const parts: string[] = []
      const lOk = walkProto(b, (lf, lwt, _lv, lb) => {
        if (lf === 1 && lwt === 2 && lb) {
          const dv = decodeGenaiValue(lb, depth + 1)
          if (!dv) return false
          arr.push(dv.value)
          if (dv.text) parts.push(dv.text)
          images.push(...dv.images)
        }
      })
      if (!lOk) return false
      value = arr
      text = parts.length > 0 ? parts.join('\n') : JSON.stringify(arr)
      hasContent = true
    } else if (field === 7 && wt === 2 && b) {
      const c = decodeGenaiContent(b, depth + 1)
      if (!c) return false
      value = c.text
      text = c.text
      images.push(...c.images)
      if (c.hasContent) hasContent = true
    }
  })
  return ok ? { value, text, images, hasContent } : undefined
}

function decodeGenaiToolCall(bytes: Uint8Array): (ChatToolCall & { serverName?: string }) | null {
  const out: ChatToolCall & { serverName?: string } = {}
  const ok = walkProto(bytes, (field, wt, _v, b) => {
    if (wt !== 2 || !b) return
    if (field === 1) {
      const s = decodeUtf8(b)
      if (s === null) return false
      out.id = s
    } else if (field === 3 || field === 6) {
      return walkProto(b, (sf, swt, _sv, sb) => {
        if (swt !== 2 || !sb) return
        if (sf === 1) {
          const s = decodeUtf8(sb)
          if (s === null) return false
          out.name = s
        } else if (field === 6 && sf === 2) {
          const s = decodeUtf8(sb)
          if (s === null) return false
          out.serverName = s
        } else if ((field === 3 && sf === 2) || (field === 6 && sf === 3)) {
          const st = decodeGenaiStruct(sb, 1)
          if (!st) return false
          out.argumentsJson = JSON.stringify(st)
        }
      })
    }
  })
  return ok ? out : null
}

function decodeGenaiToolResult(bytes: Uint8Array) {
  let callId: string | undefined
  let name: string | undefined
  let serverName: string | undefined
  let isError = false
  let hasFnResult = false
  let hasFnIsError = false
  let hasMcpResult = false
  let error: string | undefined
  let resultText: string | undefined
  const images: VerifiedImageEntry[] = []
  let hasResult = false

  const ok = walkProto(bytes, (field, wt, _v, b) => {
    if (wt !== 2 || !b) return
    if (field === 1) {
      const s = decodeUtf8(b)
      if (s === null) return false
      callId = s
    } else if (field === 3) {
      hasFnResult = true
      return walkProto(b, (sf, swt, sv, sb) => {
        if (sf === 2 && swt === 2 && sb) {
          const s = decodeUtf8(sb)
          if (s === null) return false
          if (name !== undefined && name !== s) return false
          name = s
        } else if (sf === 3 && swt === 0) {
          hasFnIsError = true
          isError = sv !== 0n
        } else if (sf === 7 && swt === 2 && sb) {
          const dv = decodeGenaiValue(sb, 1)
          if (!dv) return false
          if (dv.hasContent) hasResult = true
          if (dv.text) resultText = dv.text
          images.push(...dv.images)
        }
      })
    } else if (field === 7) {
      hasMcpResult = true
      return walkProto(b, (sf, swt, _sv, sb) => {
        if (swt !== 2 || !sb) return
        if (sf === 1) {
          const s = decodeUtf8(sb)
          if (s === null) return false
          if (name !== undefined && name !== s) return false
          name = s
        } else if (sf === 2) {
          const s = decodeUtf8(sb)
          if (s === null) return false
          if (serverName !== undefined && serverName !== s) return false
          serverName = s
        } else if (sf === 7) {
          const dv = decodeGenaiValue(sb, 1)
          if (!dv) return false
          if (dv.hasContent) hasResult = true
          if (dv.text) resultText = dv.text
          images.push(...dv.images)
        }
      })
    } else if (field === 20) {
      const s = decodeUtf8(b)
      if (s === null) return false
      error = s
      if (s.length > 0) {
        hasResult = true
      }
    }
  })
  if (!ok || (hasFnResult && hasMcpResult)) return null
  if (error !== undefined && error.length > 0) {
    if (hasFnIsError && !isError) return null
    isError = true
  }
  return { callId, name, serverName, isError, error, resultText, images, hasResult }
}

export function decodeGenericStep(bytes: Uint8Array): { hasToolCallOrResult: boolean } | null {
  let hasToolCallOrResult = false
  const ok = walkProto(bytes, (field, wt, _v, b) => {
    if (wt !== 2 || !b) return
    if (field === 1) {
      hasToolCallOrResult = true
      if (!walkProto(b, (af, awt, _av, ab) => {
        if (af === 1 && (awt !== 2 || !ab || decodeUtf8(ab) === null)) return false
      })) return false
    } else if (field === 3) {
      hasToolCallOrResult = true
      if (!decodeGenaiToolCall(b)) return false
    } else if (field === 2) {
      hasToolCallOrResult = true
      return walkProto(b, (rf, rwt, _rv, rb) => {
        if (rwt !== 2 || !rb) return false
        if (rf === 1) {
          if (decodeUtf8(rb) === null) return false
        } else if (rf === 3) {
          if (!walkProto(rb, () => {})) return false
        } else if (rf === 4) {
          // media validated in extractVerifiedToolStep
        } else if (rf === 8) {
          if (!decodeGenaiToolCall(rb)) return false
        } else if (rf === 9) {
          if (!decodeGenaiToolResult(rb)) return false
        } else {
          return false
        }
      })
    }
  })
  return ok ? { hasToolCallOrResult } : null
}

export function decodePlannerResponse(bytes: Uint8Array) {
  let response: string | undefined
  let modifiedResponse: string | undefined
  let stopReason: number | undefined
  const toolCalls: ChatToolCall[] = []
  const nestedOutputs: string[] = []
  const nestedToolCalls: ChatToolCall[] = []

  const ok = walkProto(bytes, (field, wt, v, b) => {
    if (field === 12 && wt === 0) stopReason = Number(v)
    else if (wt === 2 && b) {
      if (field === 1 || field === 8) {
        const s = decodeUtf8(b)
        if (s === null) return false
        if (field === 1) response = s
        else modifiedResponse = s
      } else if (field === 7) {
        const tc = decodeChatToolCall(b)
        if (!tc) return false
        toolCalls.push(tc)
      } else if (field === 21) {
        return walkProto(b, (gf, gwt, _gv, gb) => {
          if (gwt !== 2 || !gb) return
          if (gf === 2) {
            return walkProto(gb, (mf, mwt, _mv, mb) => {
              if (mf === 1 && mwt === 2 && mb) {
                const c = decodeGenaiContent(mb, 1)
                if (!c) return false
                if (c.text) nestedOutputs.push(c.text)
              }
            })
          } else if (gf === 4) {
            const tc = decodeGenaiToolCall(gb)
            if (!tc) return false
            nestedToolCalls.push(tc)
          }
        })
      }
    }
  })
  return ok
    ? { response, modifiedResponse, stopReason, toolCalls, nestedOutputs, nestedToolCalls }
    : null
}

export function decodeGenMetadataRefs(bytes: Uint8Array) {
  const stepIndices: number[] = []
  let startStepIndex: number | undefined
  const stepsCoveredByCheckpoint: number[] = []
  const ok = walkProto(bytes, (field, wt, v, b) => {
    if (field === 1 && wt === 2 && b) {
      return walkProto(b, (cmf, cmwt, _cmv, cmb) => {
        if (cmf === 9 && cmwt === 2 && cmb) {
          return walkProto(cmb, (csf, cswt, csv, csb) => {
            if (csf === 1 && cswt === 0) startStepIndex = Number(csv)
            else if (csf === 3 && cswt === 0) stepsCoveredByCheckpoint.push(Number(csv))
            else if (csf === 3 && cswt === 2 && csb && !decodePackedUint32(csb, stepsCoveredByCheckpoint)) {
              return false
            }
          })
        }
      })
    } else if (field === 2 && wt === 0) {
      stepIndices.push(Number(v))
    } else if (field === 2 && wt === 2 && b) {
      if (!decodePackedUint32(b, stepIndices)) return false
    } else if (field === 4 && wt === 2 && b) {
      if (decodeUtf8(b) === null) return false
    }
  })
  return ok ? { stepIndices, startStepIndex, stepsCoveredByCheckpoint } : null
}

export function decodeExecutorMetadataLastStepIdx(bytes: Uint8Array): number | undefined | null {
  let lastStepIdx: number | undefined
  const ok = walkProto(bytes, (field, wt, v, b) => {
    if (field === 3 && wt === 0) lastStepIdx = asInt32(v)
    else if (wt === 2 && b && (field === 9 || field === 12)) {
      if (decodeUtf8(b) === null) return false
    }
  })
  return ok ? lastStepIdx : null
}

const DOMAIN_SEP = Buffer.from('pi-agy-trajectory-v1:1.5.29\0', 'utf8')
const U32_SCRATCH = Buffer.allocUnsafe(4)
const I64_SCRATCH = Buffer.allocUnsafe(8)

function feedTagged(hash: ReturnType<typeof createHash>, tag: number, raw: unknown): void {
  hash.update(Buffer.from([tag]))
  if (raw === null || raw === undefined) {
    hash.update(Buffer.from([0]))
  } else if (typeof raw === 'number') {
    hash.update(Buffer.from([1]))
    I64_SCRATCH.writeBigInt64LE(BigInt(raw), 0)
    hash.update(I64_SCRATCH)
  } else if (raw instanceof Uint8Array) {
    hash.update(Buffer.from([2]))
    U32_SCRATCH.writeUInt32BE(raw.byteLength, 0)
    hash.update(U32_SCRATCH)
    hash.update(raw)
  } else if (typeof raw === 'string') {
    const buf = Buffer.from(raw, 'utf8')
    hash.update(Buffer.from([3]))
    U32_SCRATCH.writeUInt32BE(buf.byteLength, 0)
    hash.update(U32_SCRATCH)
    hash.update(buf)
  } else {
    throw new Error('Unsupported trajectory hash value')
  }
}

export interface StepDigestRow {
  readonly idx: number
  readonly step_type: number
  readonly status: number
  readonly has_subtrajectory: number
  readonly metadata: unknown
  readonly error_details: unknown
  readonly task_details: unknown
  readonly step_payload: unknown
}

/**
 * Cumulative length-delimited SHA-256 hasher over `steps` rows in `idx ASC`.
 * Excludes zero fields until real `agy 1.5.29` fork samples prove reallocation.
 */
export class TrajectoryDigestHasher {
  private readonly hash: ReturnType<typeof createHash>
  private count: number

  constructor(initialHash?: ReturnType<typeof createHash>, initialCount = 0) {
    if (initialHash !== undefined) {
      this.hash = initialHash
      this.count = initialCount
    } else {
      this.hash = createHash('sha256')
      this.hash.update(DOMAIN_SEP)
      this.count = 0
    }
  }

  get stepCount(): number {
    return this.count
  }

  clone(): TrajectoryDigestHasher {
    return new TrajectoryDigestHasher(this.hash.copy(), this.count)
  }

  update(row: StepDigestRow): void {
    this.count++
    feedTagged(this.hash, 1, row.idx)
    feedTagged(this.hash, 2, row.step_type)
    feedTagged(this.hash, 3, row.status)
    feedTagged(this.hash, 4, row.has_subtrajectory)
    feedTagged(this.hash, 5, row.metadata)
    feedTagged(this.hash, 6, row.error_details)
    feedTagged(this.hash, 7, row.task_details)
    feedTagged(this.hash, 8, row.step_payload)
  }

  snapshotDigest(): string {
    return `sha256:v1:${this.hash.copy().digest('hex')}`
  }
}

export function canonicalArgumentsDigest(argsJson: string | undefined): string | null | undefined {
  if (argsJson === undefined) return undefined
  const trimmed = argsJson.trim()
  if (!trimmed) return null
  try {
    return digest(JSON.parse(trimmed))
  } catch {
    return null
  }
}

function unifyString(values: readonly (string | undefined)[]): string | undefined | null {
  let chosen: string | undefined
  for (const v of values) {
    if (v === undefined) continue
    if (v.length === 0) return null
    if (chosen === undefined) chosen = v
    else if (chosen !== v) return null
  }
  return chosen
}

function unifyArguments(values: readonly (string | undefined)[]): { ok: true; json?: string } | { ok: false } {
  let chosenJson: string | undefined
  let chosenDigest: string | undefined
  for (const v of values) {
    if (v === undefined) continue
    const d = canonicalArgumentsDigest(v)
    if (d === null || d === undefined) return { ok: false }
    if (chosenDigest === undefined) {
      chosenDigest = d
      chosenJson = v
    } else if (chosenDigest !== d) {
      return { ok: false }
    }
  }
  return { ok: true, ...(chosenJson !== undefined ? { json: chosenJson } : {}) }
}

export interface ExpectedToolCallProof {
  readonly name: string
  readonly argumentsJson?: string
  readonly agyToolCallId?: string
  readonly isError?: boolean
  readonly requireResult?: boolean
  readonly expectedResultText?: string
  readonly expectedResultImages?: readonly ExpectedImageContent[]
}

export interface VerifiedToolStep {
  readonly idx: number
  readonly stepType: 38 | 132
  readonly callId: string
  readonly toolName: string
  readonly argumentsJson?: string
  readonly isError: boolean
  readonly resultText?: string
  readonly resultImages: readonly VerifiedImageEntry[]
  readonly ambiguousMixedOrder: boolean
  readonly requiresPrecedingPlanner?: boolean
}

function checkNoNonBenignError(bytes: Uint8Array | null | undefined): boolean {
  if (!bytes || bytes.byteLength === 0) return true
  const err = decodeErrorDetails(bytes)
  return err !== null && err.isBenign
}

/**
 * Extract a verified completed `132` (`Generic`) or `38` (`McpTool`) tool
 * execution (`status = 3` DONE, non-contradictory `id`/`name`/`server`/`args`,
 * correlated `call_id`, host server, inline content).
 */
export function extractVerifiedToolStep(row: {
  readonly idx: number
  readonly stepType: number
  readonly status: number
  readonly metadataBytes: Uint8Array | null
  readonly errorDetailsBytes: Uint8Array | null
  readonly payloadBytes: Uint8Array
}): VerifiedToolStep | null {
  if (row.status !== STEP_STATUS.DONE) return null
  if (!checkNoNonBenignError(row.errorDetailsBytes)) return null

  const colMeta =
    row.metadataBytes && row.metadataBytes.byteLength > 0
      ? decodeStepMetadata(row.metadataBytes)
      : undefined
  if (colMeta === null) return null

  const unwrapped = unwrapStepPayload(row.stepType, row.payloadBytes, row.status)
  if (!unwrapped) return null
  if (!checkNoNonBenignError(unwrapped.outerErrorBytes)) return null

  const outerMeta =
    unwrapped.outerMetadataBytes && unwrapped.outerMetadataBytes.byteLength > 0
      ? decodeStepMetadata(unwrapped.outerMetadataBytes)
      : undefined
  if (outerMeta === null) return null
  if (
    colMeta?.executionId !== undefined &&
    outerMeta?.executionId !== undefined &&
    colMeta.executionId !== outerMeta.executionId
  ) {
    return null
  }

  const metaCall = colMeta?.toolCall
  const outerMetaCall = outerMeta?.toolCall

  if (row.stepType === STEP_TYPE.MCP_TOOL) {
    let serverName: string | undefined
    let toolCall: ChatToolCall | undefined
    let resultString: string | undefined
    let hasResultString = false
    let resultUri: string | undefined
    const images: VerifiedImageEntry[] = []
    let userRejected = false
    const ok = walkProto(unwrapped.innerBytes, (field, wt, v, b) => {
      if (field === 7 && wt === 0) userRejected = v !== 0n
      else if (wt === 2 && b) {
        if (field === 1 || field === 3 || field === 8) {
          const s = decodeUtf8(b)
          if (s === null) return false
          if (field === 1) serverName = s
          else if (field === 3) {
            resultString = s
            hasResultString = true
          } else resultUri = s
        } else if (field === 2) {
          const tc = decodeChatToolCall(b)
          if (!tc) return false
          toolCall = tc
        } else if (field === 5) images.push(decodeImageData(b))
        else if (field === 6) images.push(decodeMedia(b))
      }
    })
    if (!ok || userRejected) return null
    if (serverName !== undefined && serverName !== 'host') return null

    const callId = unifyString([toolCall?.id, metaCall?.id, outerMetaCall?.id])
    const toolName = unifyString([toolCall?.name, metaCall?.name, outerMetaCall?.name])
    const argsRes = unifyArguments([
      toolCall?.argumentsJson,
      metaCall?.argumentsJson,
      outerMetaCall?.argumentsJson,
    ])
    if (!callId || !toolName || !argsRes.ok) return null

    const hasInlineContent =
      (resultString !== undefined && resultString.length > 0) ||
      images.length > 0 ||
      (hasResultString && resultUri === undefined)
    if (!hasInlineContent) return null

    const ambiguousMixedOrder =
      resultString !== undefined && resultString.length > 0 && images.length > 0

    return {
      idx: row.idx,
      stepType: STEP_TYPE.MCP_TOOL,
      callId,
      toolName,
      ...(argsRes.json !== undefined ? { argumentsJson: argsRes.json } : {}),
      isError: false,
      ...(resultString !== undefined ? { resultText: resultString } : {}),
      resultImages: images,
      ambiguousMixedOrder,
    }
  }

  if (row.stepType === STEP_TYPE.GENERIC) {
    let topCall: (ChatToolCall & { serverName?: string }) | undefined
    let resCall: (ChatToolCall & { serverName?: string }) | undefined
    let resTool: NonNullable<ReturnType<typeof decodeGenaiToolResult>> | undefined
    let resText: string | undefined
    let hasResText = false
    const resImages: VerifiedImageEntry[] = []

    const ok = walkProto(unwrapped.innerBytes, (field, wt, _v, b) => {
      if (wt !== 2 || !b) return
      if (field === 1) {
        return walkProto(b, (af, awt, _av, ab) => {
          if (af === 1 && (awt !== 2 || !ab || decodeUtf8(ab) === null)) return false
        })
      } else if (field === 3) {
        const tc = decodeGenaiToolCall(b)
        if (!tc) return false
        topCall = tc
      } else if (field === 2) {
        return walkProto(b, (rf, rwt, _rv, rb) => {
          if (rwt !== 2 || !rb) return false
          if (rf === 1) {
            const s = decodeUtf8(rb)
            if (s === null) return false
            if (hasResText && resText !== s) return false
            resText = s
            hasResText = true
          } else if (rf === 3) {
            if (!walkProto(rb, () => {})) return false
          } else if (rf === 4) {
            resImages.push(decodeMedia(rb))
          } else if (rf === 8) {
            const tc = decodeGenaiToolCall(rb)
            if (!tc) return false
            resCall = tc
          } else if (rf === 9) {
            const tr = decodeGenaiToolResult(rb)
            if (!tr) return false
            resTool = tr
          } else {
            return false
          }
        })
      }
    })
    if (!ok) return null
    if (resTool !== undefined && !resTool.callId) return null

    const hasCallSideId =
      topCall?.id !== undefined ||
      resCall?.id !== undefined ||
      metaCall?.id !== undefined ||
      outerMetaCall?.id !== undefined
    if (!hasCallSideId) return null

    const callId = unifyString([
      resTool?.callId,
      topCall?.id,
      resCall?.id,
      metaCall?.id,
      outerMetaCall?.id,
    ])
    const toolName = unifyString([
      resTool?.name,
      topCall?.name,
      resCall?.name,
      metaCall?.name,
      outerMetaCall?.name,
    ])
    const serverName = unifyString([
      resTool?.serverName,
      topCall?.serverName,
      resCall?.serverName,
    ])
    if (serverName === null || (serverName !== undefined && serverName !== 'host')) {
      return null
    }
    const argsRes = unifyArguments([
      topCall?.argumentsJson,
      resCall?.argumentsJson,
      metaCall?.argumentsJson,
      outerMetaCall?.argumentsJson,
    ])
    if (!callId || !toolName || !argsRes.ok) return null

    const hasSelfContainedGenaiCall =
      (topCall?.id !== undefined &&
        topCall.id.length > 0 &&
        topCall.name !== undefined &&
        topCall.name.length > 0) ||
      (resCall?.id !== undefined &&
        resCall.id.length > 0 &&
        resCall.name !== undefined &&
        resCall.name.length > 0)

    if (resTool === undefined) {
      // Real 1.5.29 132 (f2.1 + f2.3): images and error status/isError=true are uncalibrated -> fail closed.
      if (resImages.length > 0 || !hasResText) return null
      return {
        idx: row.idx,
        stepType: STEP_TYPE.GENERIC,
        callId,
        toolName,
        ...(argsRes.json !== undefined ? { argumentsJson: argsRes.json } : {}),
        isError: false,
        ...(resText !== undefined ? { resultText: resText } : {}),
        resultImages: [],
        ambiguousMixedOrder: false,
        requiresPrecedingPlanner: true,
      }
    }

    if (
      resText !== undefined &&
      resTool.resultText !== undefined &&
      resText !== resTool.resultText
    ) {
      return null
    }
    if (resTool.images.length > 0 && resImages.length > 0) {
      return null
    }
    const resultText = resTool.resultText ?? resText ?? resTool.error
    const resultImages = resTool.images.length > 0 ? resTool.images : resImages
    if (!resTool.hasResult && !resultText && resultImages.length === 0) return null

    const ambiguousMixedOrder =
      resultText !== undefined &&
      resultText.length > 0 &&
      resultImages.length > 0

    return {
      idx: row.idx,
      stepType: STEP_TYPE.GENERIC,
      callId,
      toolName,
      ...(argsRes.json !== undefined ? { argumentsJson: argsRes.json } : {}),
      isError: resTool.isError,
      ...(resultText !== undefined ? { resultText } : {}),
      resultImages,
      ambiguousMixedOrder,
      ...(!hasSelfContainedGenaiCall ? { requiresPrecedingPlanner: true } : {}),
    }
  }

  return null
}

export function matchToolCallProof(actual: VerifiedToolStep, expected: ExpectedToolCallProof): boolean {
  if (actual.toolName !== expected.name) return false
  if (expected.agyToolCallId !== undefined && actual.callId !== expected.agyToolCallId) return false
  if (expected.argumentsJson !== undefined) {
    const expectedDigest = canonicalArgumentsDigest(expected.argumentsJson)
    const actualDigest = canonicalArgumentsDigest(actual.argumentsJson)
    if (!expectedDigest || !actualDigest || actualDigest !== expectedDigest) return false
  }
  if (expected.isError !== undefined && actual.isError !== expected.isError) return false
  if (
    actual.ambiguousMixedOrder &&
    (expected.expectedResultText !== undefined ||
      expected.expectedResultImages !== undefined)
  ) {
    return false
  }
  if (
    expected.expectedResultText !== undefined &&
    (actual.resultText ?? '') !== expected.expectedResultText
  ) {
    return false
  }
  if (expected.expectedResultImages !== undefined && !verifyImageSequence(actual.resultImages, expected.expectedResultImages)) {
    return false
  }
  return true
}
