import { mkdirSync } from 'node:fs'
import { join } from 'node:path'
import { DatabaseSync } from 'node:sqlite'
import { addCleanup } from './temp.mjs'

export const CREATE_STEPS_1529 = `
  CREATE TABLE steps (
    idx integer PRIMARY KEY,
    step_type integer NOT NULL,
    status integer NOT NULL DEFAULT 3,
    has_subtrajectory integer NOT NULL DEFAULT 0,
    metadata blob,
    error_details blob,
    task_details blob,
    step_payload blob
  );
`

const CREATE_META_TABLES = `
  CREATE TABLE gen_metadata (idx integer PRIMARY KEY, data blob NOT NULL);
  CREATE TABLE executor_metadata (idx integer PRIMARY KEY, data blob NOT NULL);
`

const CREATE_FULL_1529_SCHEMA = `${CREATE_STEPS_1529}${CREATE_META_TABLES}`

export function pbVarint(n) {
  const out = []
  let v = BigInt(n)
  while (v >= 0x80n) {
    out.push(Number((v & 0x7fn) | 0x80n))
    v >>= 7n
  }
  out.push(Number(v))
  return Buffer.from(out)
}

export function pbVarintField(fieldNum, n) {
  return Buffer.concat([pbVarint((fieldNum << 3) | 0), pbVarint(n)])
}

export function pbBytesField(fieldNum, bytes) {
  return Buffer.concat([pbVarint((fieldNum << 3) | 2), pbVarint(bytes.length), bytes])
}

export function pbStringField(fieldNum, str) {
  return pbBytesField(fieldNum, Buffer.from(str, 'utf8'))
}

export function encodeGenaiStruct(obj) {
  return Buffer.concat(
    Object.entries(obj).map(([k, v]) => {
      let val
      if (typeof v === 'number') {
        const f64 = Buffer.allocUnsafe(8)
        f64.writeDoubleLE(v, 0)
        val = Buffer.concat([pbVarint((2 << 3) | 1), f64])
      } else {
        val = pbStringField(3, String(v))
      }
      return pbBytesField(1, Buffer.concat([pbStringField(1, k), pbBytesField(2, val)]))
    }),
  )
}

function encodeChatToolCall(tc) {
  const parts = []
  if (tc.id) parts.push(pbStringField(1, tc.id))
  if (tc.name) parts.push(pbStringField(2, tc.name))
  if (tc.argumentsJson) parts.push(pbStringField(3, tc.argumentsJson))
  return Buffer.concat(parts)
}

export function encodeStepMeta(execId, tc) {
  return Buffer.concat([
    ...(tc ? [pbBytesField(4, encodeChatToolCall(tc))] : []),
    ...(execId !== undefined ? [pbStringField(12, execId)] : []),
  ])
}

export function makePlannerPayload(response, stopReason = 2, toolCalls = []) {
  const parts = []
  if (response !== undefined) parts.push(pbStringField(1, response))
  for (const tc of toolCalls) {
    parts.push(pbBytesField(7, encodeChatToolCall(tc)))
  }
  if (stopReason !== undefined) parts.push(pbVarintField(12, stopReason))
  return Buffer.concat(parts)
}

export function makeUserInputPayload(query, images = [], media = []) {
  const parts = []
  if (query !== undefined) parts.push(pbStringField(1, query))
  for (const img of images) {
    const imgParts = []
    if (img.data !== undefined) imgParts.push(pbStringField(1, img.data))
    if (img.mimeType !== undefined) imgParts.push(pbStringField(2, img.mimeType))
    if (img.uri !== undefined) imgParts.push(pbStringField(4, img.uri))
    parts.push(pbBytesField(5, Buffer.concat(imgParts)))
  }
  for (const m of media) {
    const mParts = []
    if (m.mimeType !== undefined) mParts.push(pbStringField(1, m.mimeType))
    if (m.inlineData !== undefined) mParts.push(pbBytesField(2, m.inlineData))
    if (m.blobref !== undefined) mParts.push(pbBytesField(3, m.blobref))
    if (m.uri !== undefined) mParts.push(pbStringField(5, m.uri))
    parts.push(pbBytesField(9, Buffer.concat(mParts)))
  }
  return Buffer.concat(parts)
}

export function makeErrorDetailsPayload({
  fullError,
  modelErrorMessage,
  rpcErrorDetails = [],
  isBenign = false,
}) {
  const parts = []
  if (fullError !== undefined) parts.push(pbStringField(3, fullError))
  if (isBenign) parts.push(pbVarintField(4, 1))
  if (modelErrorMessage !== undefined) parts.push(pbStringField(9, modelErrorMessage))
  for (const r of rpcErrorDetails) parts.push(pbStringField(10, r))
  return Buffer.concat(parts)
}

export function makeErrorMessagePayload(detailsBuf) {
  return pbBytesField(3, detailsBuf)
}

export function makeGenericToolCallOnly(callId, name, serverName = 'host', args) {
  const mcpCallParts = [pbStringField(1, name), pbStringField(2, serverName)]
  if (args !== undefined) mcpCallParts.push(pbBytesField(3, encodeGenaiStruct(args)))
  return pbBytesField(
    3,
    Buffer.concat([pbStringField(1, callId), pbBytesField(6, Buffer.concat(mcpCallParts))]),
  )
}

export function makeGenericToolDonePayload({
  callId,
  resultCallId = callId,
  name,
  serverName = 'host',
  resultText = 'ok',
  isError = false,
  useFunctionResult = false,
  errorText,
  images = [],
  args,
}) {
  const callBuf = makeGenericToolCallOnly(callId, name, serverName, args)
  let valBuf
  if (images.length > 0) {
    const contentParts = []
    if (resultText) contentParts.push(pbBytesField(10, pbStringField(3, resultText)))
    for (const img of images) {
      const ip = []
      if (img.bytes) ip.push(pbBytesField(2, img.bytes))
      if (img.mimeType) ip.push(pbStringField(8, img.mimeType))
      contentParts.push(pbBytesField(11, Buffer.concat(ip)))
    }
    valBuf = pbBytesField(7, Buffer.concat(contentParts))
  } else {
    valBuf = pbStringField(3, resultText)
  }
  const trParts = [pbStringField(1, resultCallId)]
  if (useFunctionResult) {
    trParts.push(
      pbBytesField(
        3,
        Buffer.concat([
          pbStringField(2, name),
          pbVarintField(3, isError ? 1 : 0),
          pbBytesField(7, valBuf),
        ]),
      ),
    )
  } else {
    trParts.push(
      pbBytesField(
        7,
        Buffer.concat([
          pbStringField(1, name),
          pbStringField(2, serverName),
          pbBytesField(7, valBuf),
        ]),
      ),
    )
  }
  if (errorText !== undefined) trParts.push(pbStringField(20, errorText))
  return Buffer.concat([pbBytesField(2, pbBytesField(9, Buffer.concat(trParts))), callBuf])
}

export function makeMcpToolStepPayload({
  serverName = 'host',
  id,
  name,
  argumentsJson = '{}',
  resultString = 'ok',
  userRejected = false,
}) {
  const tc = encodeChatToolCall({ id, name, argumentsJson })
  const parts = [pbStringField(1, serverName), pbBytesField(2, tc), pbStringField(3, resultString)]
  if (userRejected) parts.push(pbVarintField(7, 1))
  return Buffer.concat(parts)
}

export function makeStepOuter(stepType, status, oneofField, innerBuf) {
  return Buffer.concat([
    pbVarintField(1, stepType),
    pbVarintField(4, status),
    pbBytesField(oneofField, innerBuf),
  ])
}

export function makeGenMetadataWithRefs(
  stepIndices,
  packed = true,
  execId = 'exec-1',
  modelPrefix,
) {
  const parts = modelPrefix ? [modelPrefix] : []
  if (stepIndices.length > 0) {
    if (packed) {
      parts.push(pbBytesField(2, Buffer.concat(stepIndices.map((i) => pbVarint(i)))))
    } else {
      for (const i of stepIndices) parts.push(pbVarintField(2, i))
    }
  }
  if (execId) parts.push(pbStringField(4, execId))
  return Buffer.concat(parts)
}

export function makeExecutorMetadata(lastStepIdx, execId = 'exec-1') {
  const parts = [pbVarintField(1, 4)]
  if (lastStepIdx >= 0) parts.push(pbVarintField(3, lastStepIdx))
  if (execId) parts.push(pbStringField(9, execId))
  return Buffer.concat(parts)
}

export function openSessionDb(home, sid, { t, schemaSql = CREATE_FULL_1529_SCHEMA, wal = false } = {}) {
  const convDir = join(home, 'agy', 'conversations')
  mkdirSync(convDir, { recursive: true })
  const dbPath = join(convDir, `${sid}.db`)
  const db = new DatabaseSync(dbPath)
  if (t) {
    addCleanup(t, () => {
      try {
        db.close()
      } catch {}
    })
  }
  if (wal) db.exec('PRAGMA journal_mode=WAL;')
  if (schemaSql) db.exec(schemaSql)
  return { db, dbPath, convDir }
}

export function seedSessionDb(home, sid, setupRows, options = {}) {
  const { db, dbPath } = openSessionDb(home, sid, options)
  try {
    setupRows(db)
  } finally {
    db.close()
  }
  return dbPath
}
