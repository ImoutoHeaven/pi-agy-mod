#!/usr/bin/env node
// Scripted stand-in for `agy acp` used by the tests. It speaks ACP v1 over
// stdio, connects to the session's HTTP MCP server like the official agent,
// and follows directives embedded in prompt text:
//   CALL <tool> <json>      report the tool call, ask permission, call one MCP tool
//   PCALL <tool> <json> ;; <tool> <json>   call several tools concurrently
//   WAIT_CANCEL             block until session/cancel arrives
//   MAXTOK                  end the first segment with max_tokens
//   USAGEUPD <n>            emit a session/update usage_update notification
//   MAXCTX <n>              record max_context_tokens = <n> in gen_metadata
//   NOMAXCTX                skip writing gen_metadata for this prompt
//   PROMPT_ERR              fail session/prompt after recording gen_metadata
//   STEP <type> <payload>   record a row in steps (8-column 1.5.29 schema)
//   STEP_STATUS <type> <status> <stopReason> <payload>  record explicit status/stop_reason
//   INPLACE_CALL <tool> <json>  record 132 WAITING before MCP, UPDATE in-place to DONE after
//   MCP38_CALL <tool> <json>    record 38 McpTool WAITING before MCP, UPDATE in-place to DONE
//   REALISTIC_TRAJECTORY        record 14 UserInput, in-place 132 tools, 15 PlannerResponse, and gen_metadata refs
//   OUTER_FRAMING               wrap step_payload in outer Step proto (or FAKE_AGY_STEP_FRAMING=outer)
//   STOP <reason>           return the given stopReason from session/prompt
//   DENYCALL <tool> <json>  native tool whose rawInput merely embeds "mcp_host_<tool>"
//   SPOOFCALL <tool> <json> title fakes "mcp_host_<tool>" but no structured metadata
//   STALECALL <tool> <json> permission claims structured metadata never reported
//   CONFLICTCALL <a> <json> ;; <b>  reported tool a but permission claims b
//   CROSSCALL <session> <tool> <json>  permission request names another session
//   PROBECALL               MCP loading probe (no tool name, empty input)
//   PROBECALL_ALWAYSONLY    same probe, but the options only offer allow_always
//   STATUSUPDCALL <tool> <json>  report identity, then a status-only tool_call_update
//   CONFLICTUPDCALL <a> <json> ;; <b>  tool_call_update contradicts the reported identity
//   REPLAYCALL <tool> <json>  permission for the previous turn's already reported id
//   CALL_ALWAYSONLY <tool> <json>  reported call whose options only offer allow_always
// Setting FAKE_AGY_NO_HANDSHAKE skips the MCP initialize handshake at session/new.
// Every received prompt is appended to $FAKE_AGY_LOG as one JSON line.
import {
  appendFileSync,
  copyFileSync,
  existsSync,
  mkdirSync,
  writeFileSync,
} from 'node:fs'
import { join } from 'node:path'
import { createInterface } from 'node:readline'
import { DatabaseSync } from 'node:sqlite'

const log = process.env.FAKE_AGY_LOG
const cancelLog = process.env.FAKE_AGY_CANCEL_LOG
const eventLog = process.env.FAKE_AGY_EVENT_LOG
const initLog = process.env.FAKE_AGY_INIT
const mcpLog = process.env.FAKE_AGY_MCP
const pendingTimers = new Set()
const recordEvent = (entry) => {
  if (eventLog) appendFileSync(eventLog, `${JSON.stringify(entry)}\n`)
}
const delayMs = (ms) =>
  new Promise((resolve) => {
    const entry = {
      resolve,
      timer: setTimeout(() => {
        pendingTimers.delete(entry)
        resolve()
      }, ms),
    }
    pendingTimers.add(entry)
  })
const flatNames = process.env.FAKE_AGY_FLAT_NAMES === '1'
const homeIndex = process.argv.indexOf('--gemini-dir')
const home = homeIndex >= 0 ? process.argv[homeIndex + 1] : undefined
const sessions = new Map()
let nextSession = 1
const rl = createInterface({ input: process.stdin })
const send = (m) => process.stdout.write(`${JSON.stringify(m)}\n`)
const MODELS = [
  { value: 'gemini-4-neon', name: 'Gemini 4 Neon' },
  { value: 'gemini-4-carbon', name: 'Gemini 4 Carbon' },
  { value: 'gemini-4-argon', name: 'Gemini 4 Argon' },
  { value: 'gemini-4-hydrogen', name: 'Gemini 4 Hydrogen' },
  { value: 'gemini-pro-orchestrator-neon', name: 'Orchestrator (Neon)' },
  { value: 'gemini-pro-orchestrator', name: 'Orchestrator (Carbon)' },
  { value: 'gemini-pro-orchestrator-argon', name: 'Orchestrator (Argon)' },
  { value: 'gemini-3.8-flash', name: 'Gemini 3.8 Flash' },
  { value: 'claude-opus-5-5', name: 'Claude Opus 5.5' },
  { value: 'claude-sonnet-5-5', name: 'Claude Sonnet 5.5' },
  { value: 'gpt-oss-120b-medium', name: 'GPT-OSS 120B (Medium)' },
]
// One entry per effort variant, matching live `agy 1.5.23` ACP session/new.
const availableModels = () => [
  ...['gemini-4-neon', 'gemini-4-hydrogen'].flatMap((id) =>
    ['low', 'medium', 'high', 'xhigh'].map((level) => ({
      modelId: `${id}-${level}`,
      name: `${id} (${level})`,
    })),
  ),
  ...[
    'gemini-4-carbon',
    'gemini-4-argon',
    'gemini-3.8-flash',
    'claude-opus-5-5',
    'claude-sonnet-5-5',
  ].flatMap((id) =>
    ['low', 'medium', 'high'].map((level) => ({
      modelId: `${id}-${level}`,
      name: `${id} (${level})`,
    })),
  ),
  { modelId: 'gemini-pro-orchestrator-neon', name: 'Orchestrator (Neon)' },
  { modelId: 'gemini-pro-orchestrator', name: 'Orchestrator (Carbon)' },
  { modelId: 'gemini-pro-orchestrator-argon', name: 'Orchestrator (Argon)' },
  { modelId: 'gpt-oss-120b-medium', name: 'GPT-OSS 120B (Medium)' },
]
const LEVEL_NAMES = {
  low: 'Low',
  medium: 'Medium',
  high: 'High',
  xhigh: 'Extra High',
}
const offeredLevelsForModel = (modelId) => {
  if (
    typeof modelId !== 'string' ||
    modelId.startsWith('gpt-oss') ||
    modelId.startsWith('gemini-pro-orchestrator')
  ) {
    return []
  }
  if (modelId === 'gemini-4-neon' || modelId === 'gemini-4-hydrogen') {
    return ['low', 'medium', 'high', 'xhigh']
  }
  return ['low', 'medium', 'high']
}
const currentModelIdFor = (s) =>
  s.level ? `${s.model}-${s.level}` : s.model
const configOptions = (s) => {
  const offered = offeredLevelsForModel(s.model)
  return [
    {
      id: 'model',
      name: 'Model',
      category: 'model',
      type: 'select',
      currentValue: s.model,
      options: MODELS,
    },
    ...(offered.length > 0
      ? [
          {
            id: 'thought_level',
            name: 'Thinking Level',
            category: 'thought_level',
            type: 'select',
            currentValue: offered.includes(s.level)
              ? s.level
              : (offered.includes('medium') ? 'medium' : offered[0]),
            options: offered.map((value) => ({
              value,
              name: LEVEL_NAMES[value] ?? value,
            })),
          },
        ]
      : []),
  ]
}
const update = (sessionId, u) =>
  send({
    jsonrpc: '2.0',
    method: 'session/update',
    params: { sessionId, update: u },
  })

async function mcp(server, body) {
  const headers = {
    'content-type': 'application/json',
    accept: 'application/json, text/event-stream',
  }
  for (const h of server.headers) headers[h.name.toLowerCase()] = h.value
  const res = await fetch(server.url, {
    method: 'POST',
    headers,
    body: JSON.stringify(body),
  })
  const text = await res.text()
  if ((res.headers.get('content-type') || '').includes('text/event-stream')) {
    const events = text
      .split('\n\n')
      .map((e) => e.split('\n').find((l) => l.startsWith('data: ')))
      .filter(Boolean)
      .map((l) => JSON.parse(l.slice(6)))
    return events.find((e) => e.id === body.id)
  }
  return text ? JSON.parse(text) : undefined
}

let rpcId = 100
let toolCallSeq = 0

/** Send `session/request_permission` and wait for the harness outcome. */
function askPermission(s, toolCall, sessionIdOverride, optionsMode) {
  return new Promise((resolve) => {
    const id = ++rpcId
    const onClose = () => {
      rl.off('line', handler)
      resolve(undefined)
    }
    const handler = (line) => {
      let msg
      try {
        msg = JSON.parse(line)
      } catch {
        return
      }
      if (msg.id === id && msg.method === undefined) {
        rl.off('line', handler)
        rl.off('close', onClose)
        resolve(msg.result?.outcome)
      }
    }
    rl.on('line', handler)
    rl.once('close', onClose)
    const options =
      optionsMode === 'always-only'
        ? [
            {
              optionId: 'allow-always',
              name: 'Always allow',
              kind: 'allow_always',
            },
          ]
        : [
            { optionId: 'allow-once', name: 'Allow once', kind: 'allow_once' },
            {
              optionId: 'allow-always',
              name: 'Always allow',
              kind: 'allow_always',
            },
            { optionId: 'reject-once', name: 'Reject', kind: 'reject_once' },
          ]
    send({
      jsonrpc: '2.0',
      id,
      method: 'session/request_permission',
      params: { sessionId: sessionIdOverride ?? s.id, toolCall, options },
    })
  })
}

/**
 * One agent tool call: report the `tool_call` update, ask for permission, then
 * hit the MCP bridge the way the official agent does. `opts` drives the hostile
 * variants used by the permission gate tests.
 */
async function runToolCall(s, name, args, opts = {}) {
  const toolCallId = opts.reuseId ?? `tc${++toolCallSeq}`
  s.lastToolCallId = toolCallId
  const toolCall = {
    toolCallId,
    title: opts.title ?? (flatNames ? `Run mcp_host_${name}` : `mcp_host_${name}`),
    kind: opts.kind ?? 'other',
    rawInput: opts.rawInput ?? args,
  }
  const reportFlatName =
    opts.reportName !== undefined
      ? opts.reportName
      : flatNames && opts.structured !== null
        ? `mcp_host_${name}`
        : undefined
  const claimFlatName = opts.barePermissionAsk
    ? undefined
    : opts.claimName !== undefined
      ? opts.claimName
      : reportFlatName
  const reportStructured =
    opts.structured !== undefined
      ? opts.structured
      : flatNames
        ? null
        : { server: 'host', tool: name }
  if (!opts.noReport) {
    update(s.id, {
      sessionUpdate: 'tool_call',
      toolCallId,
      ...(reportFlatName !== undefined ? { name: reportFlatName } : {}),
      title: toolCall.title,
      kind: toolCall.kind,
      rawInput: toolCall.rawInput,
      ...(reportStructured
        ? {
            mcpServerName: reportStructured.server,
            mcpToolName: reportStructured.tool,
          }
        : {}),
      ...(opts.reportMeta ? { _meta: opts.reportMeta } : {}),
    })
  }
  // Incremental updates sent after the identity report, before the permission ask.
  if (opts.statusOnlyUpdate)
    update(s.id, {
      sessionUpdate: 'tool_call_update',
      toolCallId,
      status: 'pending',
    })
  if (opts.conflictUpdateWith !== undefined) {
    update(s.id, {
      sessionUpdate: 'tool_call_update',
      toolCallId,
      status: 'pending',
      mcpServerName: 'host',
      mcpToolName: opts.conflictUpdateWith,
    })
  }
  if (opts.conflictUpdateName !== undefined) {
    update(s.id, {
      sessionUpdate: 'tool_call_update',
      toolCallId,
      status: 'pending',
      name: opts.conflictUpdateName,
    })
  }
  if (!opts.noPermission) {
    const outcome = await askPermission(
      s,
      {
        ...toolCall,
        ...(claimFlatName !== undefined ? { name: claimFlatName } : {}),
        ...(opts.claim
          ? { mcpServerName: opts.claim.server, mcpToolName: opts.claim.tool }
          : {}),
        ...(opts.claimMeta ? { _meta: opts.claimMeta } : {}),
      },
      opts.sessionIdOverride,
      opts.alwaysOnly ? 'always-only' : undefined,
    )
    const selected =
      outcome?.outcome === 'selected' ? String(outcome.optionId) : 'cancelled'
    if (!selected.startsWith('allow')) {
      opts.onStepInserted?.()
      update(s.id, {
        sessionUpdate: 'tool_call_update',
        toolCallId,
        status: 'refused',
      })
      return `PERMISSION_${selected.startsWith('reject') ? 'REJECTED' : 'CANCELLED'}`
    }
  }
  let stepIdx
  const recordStepType =
    opts.recordStep ?? (s.realisticSteps ? 132 : undefined)
  if (opts.beforeStepInsert) {
    await opts.beforeStepInsert
  }
  try {
    if (s.db && recordStepType !== undefined && s.realisticSteps && !opts.skipPlannerStep) {
      const prIdx = s.stepSeq++
      s.stepIndicesThisTurn?.push(prIdx)
      const prPayload = wrapStepPayload(
        s,
        15,
        3,
        encodePlannerResponse(undefined, 2, [
          {
            id: toolCallId,
            name,
            argumentsJson: JSON.stringify(args),
          },
        ]),
      )
      s.db
        .prepare(
          'INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, step_payload) VALUES (?, 15, 3, 0, ?, ?)',
        )
        .run(prIdx, encodeStepMetadata(s.execId), prPayload)
    }
    if (s.db && recordStepType === 132) {
      stepIdx = s.stepSeq++
      s.stepIndicesThisTurn?.push(stepIdx)
      const callPayload = wrapStepPayload(
        s,
        132,
        9,
        encodeGenericToolCall(toolCallId, name, 'host', args),
      )
      const metaPayload = encodeStepMetadata(s.execId, {
        id: toolCallId,
        name,
        argumentsJson: JSON.stringify(args),
      })
      s.db
        .prepare(
          'INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, step_payload) VALUES (?, ?, ?, 0, ?, ?)',
        )
        .run(stepIdx, 132, 9, metaPayload, callPayload)
    } else if (s.db && recordStepType === 38) {
      stepIdx = s.stepSeq++
      s.stepIndicesThisTurn?.push(stepIdx)
      const callPayload = wrapStepPayload(
        s,
        38,
        9,
        encodeMcpToolStep('host', toolCallId, name, JSON.stringify(args), undefined, false),
      )
      const metaPayload = encodeStepMetadata(s.execId, {
        id: toolCallId,
        name,
        argumentsJson: JSON.stringify(args),
      })
      s.db
        .prepare(
          'INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, step_payload) VALUES (?, ?, ?, 0, ?, ?)',
        )
        .run(stepIdx, 38, 9, metaPayload, callPayload)
    }
  } finally {
    opts.onStepInserted?.()
  }
  const res = await mcp(s.mcp, {
    jsonrpc: '2.0',
    id: ++rpcId,
    method: 'tools/call',
    params: {
      name,
      arguments: args,
      _meta: {
        progressToken: `p${rpcId}`,
        'antigravity.google/conversation_id': s.id,
      },
    },
  })
  let text = res.result.content.map((c) => c.text ?? `[${c.type}]`).join('')
  const resultImages = res.result.content.filter((c) => c.type === 'image')
  const isToolError = res.result.isError === true
  if (s.db && stepIdx !== undefined) {
    const donePayload =
      recordStepType === 38
        ? wrapStepPayload(
            s,
            38,
            3,
            encodeMcpToolStep(
              'host',
              toolCallId,
              name,
              JSON.stringify(args),
              text || 'ok',
              false,
              resultImages,
            ),
          )
        : wrapStepPayload(
            s,
            132,
            3,
            encodeGenericToolDone(
              toolCallId,
              name,
              'host',
              args,
              text,
              isToolError,
              resultImages,
            ),
          )
    s.db
      .prepare('UPDATE steps SET status = 3, step_payload = ? WHERE idx = ?')
      .run(donePayload, stepIdx)
  }
  recordEvent({ event: 'mcp_result', session: s.id, tool: name, text })
  // Follow still-running notices the way the instructed agent does.
  if (!opts.noAwaitRelay) {
    for (let hop = 0; hop < 20; hop++) {
      const match =
        /still running[\s\S]*pi_await_result with \{"call_id":"([^"]+)"\}/.exec(
          text,
        )
      if (match === null) break
      s.relays = (s.relays ?? 0) + 1
      text = await runToolCall(s, 'pi_await_result', { call_id: match[1] })
    }
  }
  if (opts.followCompletedNote) {
    const completed =
      /<harness_relay_update>[\s\S]*pi_await_result with \{"call_id":"([^"]+)"\}/.exec(
        text,
      )
    if (completed !== null) {
      const awaited = await runToolCall(s, 'pi_await_result', {
        call_id: completed[1],
      })
      text = `${text} | AWAITED=${awaited}`
    }
  }
  return text
}

function encodeVarint(n) {
  const out = []
  let v = BigInt(n)
  while (v >= 0x80n) {
    out.push(Number((v & 0x7fn) | 0x80n))
    v >>= 7n
  }
  out.push(Number(v))
  return Uint8Array.from(out)
}

function encodeBytesField(fieldNum, payload) {
  return Buffer.concat([
    encodeVarint((fieldNum << 3) | 2),
    encodeVarint(payload.length),
    payload,
  ])
}

function encodeVarintField(fieldNum, n) {
  return Buffer.concat([encodeVarint((fieldNum << 3) | 0), encodeVarint(n)])
}

function encodeStringField(fieldNum, str) {
  return encodeBytesField(fieldNum, Buffer.from(String(str), 'utf8'))
}

function encodeGenaiValueString(str) {
  return encodeStringField(3, str)
}

function encodeGenaiContentResult(text, images = []) {
  const parts = []
  if (text.length > 0) {
    parts.push(encodeBytesField(10, encodeStringField(3, text)))
  }
  for (const img of images) {
    const imgParts = [
      encodeBytesField(2, Buffer.from(img.data, 'base64')),
      encodeStringField(8, img.mimeType),
    ]
    parts.push(encodeBytesField(11, Buffer.concat(imgParts)))
  }
  return encodeBytesField(7, Buffer.concat(parts))
}

function encodeGenaiStruct(obj) {
  if (!obj || typeof obj !== 'object') return Buffer.alloc(0)
  const fields = []
  for (const [k, v] of Object.entries(obj)) {
    let valBuf
    if (v === null || v === undefined) valBuf = encodeVarintField(1, 0)
    else if (typeof v === 'boolean') valBuf = encodeVarintField(4, v ? 1 : 0)
    else if (typeof v === 'number') {
      const f64 = Buffer.allocUnsafe(8)
      f64.writeDoubleLE(v, 0)
      valBuf = Buffer.concat([encodeVarint((2 << 3) | 1), f64])
    } else if (typeof v === 'object' && !Array.isArray(v)) {
      valBuf = encodeBytesField(5, encodeGenaiStruct(v))
    } else {
      valBuf = encodeStringField(3, typeof v === 'string' ? v : JSON.stringify(v))
    }
    fields.push(
      encodeBytesField(1, Buffer.concat([encodeStringField(1, k), encodeBytesField(2, valBuf)])),
    )
  }
  return Buffer.concat(fields)
}

function encodeChatToolCall(tc) {
  const parts = []
  if (tc.id !== undefined) parts.push(encodeStringField(1, tc.id))
  if (tc.name !== undefined) parts.push(encodeStringField(2, tc.name))
  if (tc.argumentsJson !== undefined) {
    parts.push(encodeStringField(3, tc.argumentsJson))
  }
  return Buffer.concat(parts)
}

function encodeStepMetadata(executionId, toolCall) {
  const parts = []
  if (toolCall) parts.push(encodeBytesField(4, encodeChatToolCall(toolCall)))
  if (executionId) parts.push(encodeStringField(12, executionId))
  return Buffer.concat(parts)
}

function encodeUserInput(text, images = []) {
  const parts = [encodeStringField(1, text)]
  for (const img of images) {
    parts.push(
      encodeBytesField(
        5,
        Buffer.concat([
          encodeStringField(1, img.data),
          encodeStringField(2, img.mimeType),
        ]),
      ),
    )
  }
  return Buffer.concat(parts)
}

function encodePlannerResponse(response, stopReason, toolCalls = []) {
  const parts = []
  if (response !== undefined && response.length > 0) {
    parts.push(encodeStringField(1, response))
  }
  for (const tc of toolCalls) {
    parts.push(encodeBytesField(7, encodeChatToolCall(tc)))
  }
  if (stopReason !== undefined) {
    parts.push(encodeVarintField(12, stopReason))
  }
  return Buffer.concat(parts)
}

function encodeErrorDetails(fullError) {
  return Buffer.concat([
    encodeStringField(3, fullError),
    encodeStringField(10, fullError),
  ])
}

function encodeErrorMessage(detailsBuf) {
  return encodeBytesField(3, detailsBuf)
}

function encodeGenericToolCall(id, name, serverName, args) {
  const mcpCall = Buffer.concat([
    encodeStringField(1, name),
    encodeStringField(2, serverName),
    encodeBytesField(3, encodeGenaiStruct(args)),
  ])
  const toolCallStep = Buffer.concat([
    encodeStringField(1, id),
    encodeBytesField(6, mcpCall),
  ])
  return encodeBytesField(3, toolCallStep)
}

function encodeGenericToolDone(
  id,
  name,
  serverName,
  args,
  resultText,
  isError,
  images = [],
) {
  const callBuf = encodeGenericToolCall(id, name, serverName, args)
  const valBuf =
    images.length > 0
      ? encodeGenaiContentResult(resultText, images)
      : encodeGenaiValueString(resultText || (isError ? 'error' : 'ok'))
  const trParts = [encodeStringField(1, id)]
  if (isError) {
    const fnRes = Buffer.concat([
      encodeStringField(2, name),
      encodeVarintField(3, 1),
      encodeBytesField(7, valBuf),
    ])
    trParts.push(encodeBytesField(3, fnRes))
    trParts.push(encodeStringField(20, resultText || 'tool error'))
  } else {
    const mcpRes = Buffer.concat([
      encodeStringField(1, name),
      encodeStringField(2, serverName),
      encodeBytesField(7, valBuf),
    ])
    trParts.push(encodeBytesField(7, mcpRes))
  }
  const genRes = encodeBytesField(9, Buffer.concat(trParts))
  return Buffer.concat([encodeBytesField(2, genRes), callBuf])
}

function encodeMcpToolStep(
  serverName,
  id,
  name,
  argumentsJson,
  resultString,
  userRejected,
  images = [],
) {
  const parts = [
    encodeStringField(1, serverName),
    encodeBytesField(2, encodeChatToolCall({ id, name, argumentsJson })),
  ]
  if (resultString !== undefined) parts.push(encodeStringField(3, resultString))
  for (const img of images) {
    parts.push(
      encodeBytesField(
        5,
        Buffer.concat([
          encodeStringField(1, img.data),
          encodeStringField(2, img.mimeType),
        ]),
      ),
    )
  }
  if (userRejected) parts.push(encodeVarintField(7, 1))
  return Buffer.concat(parts)
}

function encodeExecutorMetadata(lastStepIdx, executionId, terminationReason = 4) {
  const parts = [encodeVarintField(1, terminationReason)]
  if (lastStepIdx >= 0) parts.push(encodeVarintField(3, lastStepIdx))
  if (executionId) parts.push(encodeStringField(9, executionId))
  return Buffer.concat(parts)
}

const STEP_ONEOF_FIELD = { 14: 19, 15: 20, 17: 24, 38: 47, 132: 140 }

function wrapStepPayload(s, stepType, status, innerBuf) {
  if (!s.outerFraming) return innerBuf
  const oneof = STEP_ONEOF_FIELD[stepType]
  if (!oneof) return innerBuf
  return Buffer.concat([
    encodeVarintField(1, stepType),
    encodeVarintField(4, status),
    encodeBytesField(oneof, innerBuf),
  ])
}

function encodeGenMetadataContextWindow(
  maxTokens,
  estimatedUsed,
  stepIndices = [],
  executionId = undefined,
) {
  const parts = []
  if (estimatedUsed !== undefined) {
    parts.push(encodeVarint((1 << 3) | 0), encodeVarint(estimatedUsed))
  }
  if (maxTokens !== undefined) {
    parts.push(encodeVarint((4 << 3) | 0), encodeVarint(maxTokens))
  }
  const ctxWindow = Buffer.concat(parts)
  const chatStart = encodeBytesField(10, ctxWindow)
  const chatModel = encodeBytesField(9, chatStart)
  const topParts = [encodeBytesField(1, chatModel)]
  if (stepIndices.length > 0) {
    const packed = Buffer.concat(stepIndices.map((i) => encodeVarint(i)))
    topParts.push(encodeBytesField(2, packed))
  }
  if (executionId !== undefined) {
    topParts.push(encodeStringField(4, executionId))
  }
  return Buffer.concat(topParts)
}

function estimatedTokensForFakePrompt(text) {
  const match = /\bESTCTX\s+(\d+)/.exec(text)
  return match !== null ? Number(match[1]) : undefined
}

function contextWindowForFakeModel(modelId, text) {
  if (text.includes('NOMAXCTX')) return undefined
  const match = /\bMAXCTX\s+(\d+)/.exec(text)
  if (match !== null) return Number(match[1])
  if (modelId.startsWith('gpt-oss')) return 131_072
  if (
    modelId === 'gemini-4-neon' ||
    modelId === 'gemini-4-argon' ||
    modelId === 'gemini-4-carbon' ||
    modelId === 'gemini-4-hydrogen' ||
    modelId.startsWith('gemini-pro-orchestrator')
  ) {
    return 512_000
  }
  return 256_000
}

function recordGenMetadata(s, text, stepIndices = []) {
  if (!s.db) return
  const tokens = contextWindowForFakeModel(s.model, text)
  const estimated = estimatedTokensForFakePrompt(text)
  if (tokens === undefined && estimated === undefined) return null
  const blob = encodeGenMetadataContextWindow(
    tokens,
    estimated,
    stepIndices,
    s.execId,
  )
  const metaIdx = s.metaSeq++
  s.db
    .prepare('INSERT INTO gen_metadata (idx, data, size) VALUES (?, ?, ?)')
    .run(metaIdx, blob, blob.length)
  return metaIdx
}

function extractActivePromptText(text) {
  const active = []
  let inHistory = false
  for (const line of text.split('\n')) {
    if (line === '<conversation_history>') {
      inHistory = true
      continue
    }
    if (line === '</conversation_history>') {
      inHistory = false
      continue
    }
    if (!inHistory) active.push(line)
  }
  return active.join('\n')
}

async function runPrompt(s, text, steers = [], promptBlocks = []) {
  const activeText = extractActivePromptText(text)
  s.execId = `exec-${s.id}-${s.execSeq + 1}`
  s.outerFraming =
    process.env.FAKE_AGY_STEP_FRAMING === 'outer' ||
    activeText.includes('OUTER_FRAMING')
  s.realisticSteps =
    process.env.FAKE_AGY_REALISTIC_STEPS !== '0' ||
    activeText.includes('REALISTIC_TRAJECTORY')
  s.stepIndicesThisTurn = []
  let sayText = ''
  let sawManualStep15 = false
  const metaIdx = recordGenMetadata(s, activeText)
  if (s.db && s.realisticSteps) {
    const uiIdx = s.stepSeq++
    s.stepIndicesThisTurn.push(uiIdx)
    const promptImages = promptBlocks.filter((b) => b.type === 'image')
    const uiPayload = wrapStepPayload(
      s,
      14,
      3,
      encodeUserInput(text, promptImages),
    )
    s.db
      .prepare(
        'INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, step_payload) VALUES (?, 14, 3, 0, ?, ?)',
      )
      .run(uiIdx, encodeStepMetadata(s.execId), uiPayload)
  }
  update(s.id, {
    sessionUpdate: 'agent_thought_chunk',
    content: { type: 'text', text: `thinking(${s.level})` },
  })
  if (activeText.includes('NOTICE'))
    update(s.id, {
      sessionUpdate: 'agent_message_chunk',
      content: {
        type: 'text',
        text: '\n⚠ API error (attempt 1): request failed: EOF\n',
      },
    })
  if (activeText.includes('OUTLIMIT')) {
    update(s.id, {
      sessionUpdate: 'agent_message_chunk',
      content: {
        type: 'text',
        text: '\n⚠ A response attempt was discarded because its combined reasoning and output exceeded the output token limit.\n',
      },
    })
    update(s.id, {
      sessionUpdate: 'agent_message_chunk',
      content: {
        type: 'text',
        text: 'Please keep your reasoning and response shorter.\nRetries remaining: 3\n',
      },
    })
  }
  const lines = text.split('\n')
  let output = []
  let stopReason
  let customUsage
  let inHistory = false
  for (const line of lines) {
    if (line === '<conversation_history>') {
      inHistory = true
      continue
    }
    if (line === '</conversation_history>') {
      inHistory = false
      continue
    }
    if (inHistory) continue
    if (line.startsWith('CALL ')) {
      const [, name, ...rest] = line.split(' ')
      const result = await runToolCall(s, name, JSON.parse(rest.join(' ')))
      output.push(`RESULT(${name})=${result}`)
    } else if (line.startsWith('INPLACE_CALL ')) {
      const [, name, ...rest] = line.split(' ')
      const result = await runToolCall(s, name, JSON.parse(rest.join(' ')), {
        recordStep: 132,
      })
      output.push(`RESULT(${name})=${result}`)
    } else if (line.startsWith('MCP38_CALL ')) {
      const [, name, ...rest] = line.split(' ')
      const result = await runToolCall(s, name, JSON.parse(rest.join(' ')), {
        recordStep: 38,
      })
      output.push(`RESULT(${name})=${result}`)
    } else if (line.startsWith('NO_AWAIT_CALL ')) {
      const [, name, ...rest] = line.split(' ')
      const result = await runToolCall(s, name, JSON.parse(rest.join(' ')), {
        noAwaitRelay: true,
      })
      output.push(`RESULT(${name})=${result}`)
    } else if (line.startsWith('FOLLOW_CALL ')) {
      const [, name, ...rest] = line.split(' ')
      const result = await runToolCall(s, name, JSON.parse(rest.join(' ')), {
        followCompletedNote: true,
      })
      output.push(`RESULT(${name})=${result}`)
    } else if (line.startsWith('THOUGHT ')) {
      update(s.id, {
        sessionUpdate: 'agent_thought_chunk',
        content: { type: 'text', text: line.slice('THOUGHT '.length) },
      })
    } else if (line.startsWith('SAY ')) {
      const chunk = line.slice('SAY '.length)
      sayText += chunk
      update(s.id, {
        sessionUpdate: 'agent_message_chunk',
        content: { type: 'text', text: chunk },
      })
    } else if (line.startsWith('DENYCALL ')) {
      const [, name, ...rest] = line.split(' ')
      const result = await runToolCall(s, name, JSON.parse(rest.join(' ')), {
        structured: null,
        title: name,
        rawInput: { cmd: `mcp_host_${name}` },
      })
      output.push(`RESULT(${name})=${result}`)
    } else if (line.startsWith('SPOOFCALL ')) {
      const [, name, ...rest] = line.split(' ')
      const result = await runToolCall(s, name, JSON.parse(rest.join(' ')), {
        structured: null,
      })
      output.push(`RESULT(${name})=${result}`)
    } else if (line.startsWith('STALECALL ')) {
      const [, name, ...rest] = line.split(' ')
      const result = await runToolCall(s, name, JSON.parse(rest.join(' ')), {
        noReport: true,
        claim: { server: 'host', tool: name },
      })
      output.push(`RESULT(${name})=${result}`)
    } else if (line.startsWith('CONFLICTCALL ')) {
      const [head, other] = line.slice(13).split(' ;; ')
      const [name, ...rest] = head.trim().split(' ')
      const result = await runToolCall(s, name, JSON.parse(rest.join(' ')), {
        claim: { server: 'host', tool: other.trim() },
      })
      output.push(`RESULT(${name})=${result}`)
    } else if (line.startsWith('CROSSCALL ')) {
      const [, target, name, ...rest] = line.split(' ')
      const result = await runToolCall(s, name, JSON.parse(rest.join(' ')), {
        sessionIdOverride: target,
      })
      output.push(`RESULT(${name})=${result}`)
    } else if (line.startsWith('PROBECALL_ALWAYSONLY')) {
      const toolCallId = `tc${++toolCallSeq}`
      const outcome = await askPermission(
        s,
        { toolCallId, title: 'probe', kind: 'other', rawInput: {} },
        undefined,
        'always-only',
      )
      const selected =
        outcome?.outcome === 'selected' ? String(outcome.optionId) : 'cancelled'
      output.push(
        selected.startsWith('allow')
          ? `PROBE_OK:${selected}`
          : `PROBE_DENIED:${selected}`,
      )
    } else if (line.startsWith('PROBEFLAT ')) {
      const flatName = line.slice('PROBEFLAT '.length).trim()
      const toolCallId = `tc${++toolCallSeq}`
      const outcome = await askPermission(s, {
        toolCallId,
        name: flatName,
        title: flatName,
        kind: 'other',
        rawInput: {},
      })
      const selected =
        outcome?.outcome === 'selected' ? String(outcome.optionId) : 'cancelled'
      output.push(
        selected.startsWith('allow')
          ? `PROBE_OK:${selected}`
          : `PROBE_DENIED:${selected}`,
      )
    } else if (line.startsWith('PROBECALL')) {
      const toolCallId = `tc${++toolCallSeq}`
      const outcome = await askPermission(s, {
        toolCallId,
        title: 'probe',
        kind: 'other',
        rawInput: {},
      })
      const selected =
        outcome?.outcome === 'selected' ? String(outcome.optionId) : 'cancelled'
      output.push(
        selected.startsWith('allow')
          ? `PROBE_OK:${selected}`
          : `PROBE_DENIED:${selected}`,
      )
    } else if (line.startsWith('STATUSUPDCALL_BAREASK ')) {
      const [, name, ...rest] = line.split(' ')
      const result = await runToolCall(s, name, JSON.parse(rest.join(' ')), {
        statusOnlyUpdate: true,
        barePermissionAsk: true,
      })
      output.push(`RESULT(${name})=${result}`)
    } else if (line.startsWith('STATUSUPDCALL ')) {
      const [, name, ...rest] = line.split(' ')
      const result = await runToolCall(s, name, JSON.parse(rest.join(' ')), {
        statusOnlyUpdate: true,
      })
      output.push(`RESULT(${name})=${result}`)
    } else if (line.startsWith('NATIVECALL ')) {
      const [, flatName, ...rest] = line.split(' ')
      const result = await runToolCall(s, flatName, JSON.parse(rest.join(' ')), {
        reportName: flatName,
        structured: null,
        title: flatName,
      })
      output.push(`RESULT(${flatName})=${result}`)
    } else if (line.startsWith('FLATCONFLICTCALL ')) {
      const [head, claimedFlat] = line
        .slice('FLATCONFLICTCALL '.length)
        .split(' ;; ')
      const [reportedFlat, ...rest] = head.trim().split(' ')
      const result = await runToolCall(
        s,
        reportedFlat,
        JSON.parse(rest.join(' ')),
        {
          reportName: reportedFlat,
          claimName: claimedFlat.trim(),
          structured: null,
          title: reportedFlat,
        },
      )
      output.push(`RESULT(${reportedFlat})=${result}`)
    } else if (line.startsWith('FLATCONFLICTUPDCALL ')) {
      const [head, second] = line
        .slice('FLATCONFLICTUPDCALL '.length)
        .split(' ;; ')
      const [firstFlat, ...rest] = head.trim().split(' ')
      const secondFlat = second.trim()
      const args = JSON.parse(rest.join(' '))
      const result = await runToolCall(s, firstFlat, args, {
        reportName: firstFlat,
        conflictUpdateName: secondFlat,
        structured: null,
        title: firstFlat,
      })
      const outcome = await askPermission(s, {
        toolCallId: s.lastToolCallId,
        name: secondFlat,
        title: secondFlat,
        kind: 'other',
        rawInput: args,
      })
      const selected =
        outcome?.outcome === 'selected' ? String(outcome.optionId) : 'cancelled'
      const secondStatus = selected.startsWith('allow')
        ? `SECOND_CLAIM_${secondFlat}_ALLOWED:${selected}`
        : `SECOND_CLAIM_${secondFlat}_DENIED`
      output.push(`RESULT(${firstFlat})=${result} ${secondStatus}`)
    } else if (line.startsWith('MIXEDMETACALL ')) {
      const [, flatName, server, tool, ...rest] = line.split(' ')
      const result = await runToolCall(s, flatName, JSON.parse(rest.join(' ')), {
        reportName: flatName,
        structured: null,
        reportMeta: { server, tool },
        claimMeta: { server, tool },
        title: flatName,
      })
      output.push(`RESULT(${flatName})=${result}`)
    } else if (line.startsWith('TOPCONFLICTMETACALL ')) {
      const [, flatName, topServer, topTool, metaServer, metaTool, ...rest] =
        line.split(' ')
      const result = await runToolCall(s, flatName, JSON.parse(rest.join(' ')), {
        reportName: flatName,
        structured: { server: topServer, tool: topTool },
        reportMeta: { server: metaServer, tool: metaTool },
        claim: { server: topServer, tool: topTool },
        claimMeta: { server: metaServer, tool: metaTool },
        title: flatName,
      })
      output.push(`RESULT(${flatName})=${result}`)
    } else if (line.startsWith('CONFLICTUPDCALL ')) {
      const [head, other] = line.slice(15).split(' ;; ')
      const [name, ...rest] = head.trim().split(' ')
      const conflicting = other.trim()
      const args = JSON.parse(rest.join(' '))
      const result = await runToolCall(s, name, args, {
        conflictUpdateWith: conflicting,
      })
      // A follow-up ask that claims the conflicting identity must be refused too.
      const outcome = await askPermission(s, {
        toolCallId: s.lastToolCallId,
        title: `mcp_host_${conflicting}`,
        kind: 'other',
        rawInput: args,
        mcpServerName: 'host',
        mcpToolName: conflicting,
      })
      const selected =
        outcome?.outcome === 'selected' ? String(outcome.optionId) : 'cancelled'
      const second = selected.startsWith('allow')
        ? `CONFLICT_CLAIM_${conflicting}_ALLOWED:${selected}`
        : `CONFLICT_CLAIM_${conflicting}_DENIED`
      output.push(`RESULT(${name})=${result} ${second}`)
    } else if (line.startsWith('REPLAYCALL ')) {
      const [, name, ...rest] = line.split(' ')
      const result = await runToolCall(s, name, JSON.parse(rest.join(' ')), {
        noReport: true,
        reuseId: s.lastToolCallId,
        claim: { server: 'host', tool: name },
      })
      output.push(`RESULT(${name})=${result}`)
    } else if (line.startsWith('CALL_ALWAYSONLY ')) {
      const [, name, ...rest] = line.split(' ')
      const result = await runToolCall(s, name, JSON.parse(rest.join(' ')), {
        alwaysOnly: true,
      })
      output.push(`RESULT(${name})=${result}`)
    } else if (line.startsWith('PCALL ')) {
      const calls = line
        .slice(6)
        .split(' ;; ')
        .map((part) => {
          const [name, ...rest] = part.trim().split(' ')
          return [name, JSON.parse(rest.join(' ')), `tc${++toolCallSeq}`]
        })
      if (s.db && s.realisticSteps) {
        const prIdx = s.stepSeq++
        s.stepIndicesThisTurn?.push(prIdx)
        const prPayload = wrapStepPayload(
          s,
          15,
          3,
          encodePlannerResponse(
            undefined,
            2,
            calls.map(([name, args, id]) => ({
              id,
              name,
              argumentsJson: JSON.stringify(args),
            })),
          ),
        )
        s.db
          .prepare(
            'INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, step_payload) VALUES (?, 15, 3, 0, ?, ?)',
          )
          .run(prIdx, encodeStepMetadata(s.execId), prPayload)
      }
      let orderGate = Promise.resolve()
      const results = await Promise.all(
        calls.map(([name, args, id]) => {
          const prevGate = orderGate
          let releaseGate
          orderGate = new Promise((resolve) => {
            releaseGate = resolve
          })
          return runToolCall(s, name, args, {
            reuseId: id,
            skipPlannerStep: true,
            beforeStepInsert: prevGate,
            onStepInserted: releaseGate,
          })
        }),
      )
      output.push(...results.map((r, i) => `RESULT(${calls[i][0]})=${r}`))
    } else if (line.startsWith('USAGEUPD ')) {
      update(s.id, {
        sessionUpdate: 'usage_update',
        used: Number(line.slice(9).trim()),
        size: 1_048_576,
      })
    } else if (line.startsWith('USAGE ')) {
      customUsage = JSON.parse(line.slice(6).trim())
    } else if (line.startsWith('STEP ')) {
      const rest = line.slice('STEP '.length)
      const sep = rest.indexOf(' ')
      const stepType = Number(sep >= 0 ? rest.slice(0, sep) : rest)
      const payload = sep >= 0 ? rest.slice(sep + 1) : ''
      const idx = s.stepSeq++
      s.stepIndicesThisTurn?.push(idx)
      if (stepType === 15) {
        sawManualStep15 = true
        const isPartial = payload.startsWith('partial')
        const status = isPartial ? 8 : 3
        const sr = isPartial ? 9 : 2
        const pr = wrapStepPayload(
          s,
          15,
          status,
          encodePlannerResponse(payload, sr),
        )
        s.db
          ?.prepare(
            'INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, step_payload) VALUES (?, 15, ?, 0, ?, ?)',
          )
          .run(idx, status, encodeStepMetadata(s.execId), pr)
      } else if (stepType === 17) {
        const errDet = encodeErrorDetails(payload)
        const errMsg = wrapStepPayload(s, 17, 7, encodeErrorMessage(errDet))
        s.db
          ?.prepare(
            'INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, error_details, step_payload) VALUES (?, 17, 7, 0, ?, ?, ?)',
          )
          .run(idx, encodeStepMetadata(s.execId), errDet, errMsg)
      } else {
        s.db
          ?.prepare(
            'INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, step_payload) VALUES (?, ?, 3, 0, ?, ?)',
          )
          .run(idx, stepType, encodeStepMetadata(s.execId), Buffer.from(payload, 'utf8'))
      }
    } else if (line.startsWith('STEP_STATUS ')) {
      const [, typeRaw, statusRaw, stopRaw, ...rest] = line.split(' ')
      const stepType = Number(typeRaw)
      const status = Number(statusRaw)
      const sr = Number(stopRaw)
      const payload = rest.join(' ')
      const idx = s.stepSeq++
      s.stepIndicesThisTurn?.push(idx)
      const encoded =
        stepType === 15
          ? wrapStepPayload(
              s,
              15,
              status,
              encodePlannerResponse(payload, sr),
            )
          : Buffer.from(payload, 'utf8')
      s.db
        ?.prepare(
          'INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, step_payload) VALUES (?, ?, ?, 0, ?, ?)',
        )
        .run(idx, stepType, status, encodeStepMetadata(s.execId), encoded)
    } else if (line.startsWith('AUX_STEP ')) {
      const rest = line.slice('AUX_STEP '.length)
      const sep = rest.indexOf(' ')
      const stepType = Number(sep >= 0 ? rest.slice(0, sep) : rest)
      const payload = sep >= 0 ? rest.slice(sep + 1) : ''
      const idx = s.stepSeq++
      s.stepIndicesThisTurn?.push(idx)
      s.db
        ?.prepare(
          'INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, step_payload) VALUES (?, ?, 3, 0, ?, ?)',
        )
        .run(idx, stepType, encodeStepMetadata(s.execId), Buffer.from(payload, 'utf8'))
    } else if (line.startsWith('STOP ')) {
      stopReason = line.slice('STOP '.length).trim()
    } else if (line === 'WAIT_CANCEL') {
      if (!s.cancelled) {
        await new Promise((resolve) => {
          s.cancelWaiter = resolve
        })
      }
    }
  }
  if (activeText.includes('PROMPT_ERR')) throw new Error('synthetic prompt error')
  if (s.cancelled) return { stopReason: 'cancelled' }
  if (stopReason !== undefined) return { stopReason }
  if (activeText.includes('MAXTOK') && !s.continued) {
    s.continued = true
    if (s.db && s.realisticSteps) {
      const maxTokIdx = s.stepSeq++
      s.stepIndicesThisTurn?.push(maxTokIdx)
      const prMax = wrapStepPayload(
        s,
        15,
        3,
        encodePlannerResponse('part-one ', 3),
      )
      s.db
        .prepare(
          'INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, step_payload) VALUES (?, 15, 3, 0, ?, ?)',
        )
        .run(maxTokIdx, encodeStepMetadata(s.execId), prMax)
    }
    update(s.id, {
      sessionUpdate: 'agent_message_chunk',
      content: { type: 'text', text: 'part-one ' },
    })
    return {
      stopReason: 'max_tokens',
      usage: { inputTokens: 10, outputTokens: 5, totalTokens: 15 },
    }
  }
  for (const steer of steers) {
    output.push(`STEER=${steer}`)
  }
  const reply =
    output.length > 0
      ? output.join(' | ')
      : `echo:${s.model}:${s.level}:${text.slice(-40)}`
  const dbReply =
    !sawManualStep15 && sayText.length > 0 ? `${sayText}${reply}` : reply
  const prIdx = s.stepSeq++
  s.stepIndicesThisTurn?.push(prIdx)
  const prPayload = wrapStepPayload(
    s,
    15,
    3,
    encodePlannerResponse(dbReply, 2),
  )
  s.db
    ?.prepare(
      'INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, step_payload) VALUES (?, 15, 3, 0, ?, ?)',
    )
    .run(prIdx, encodeStepMetadata(s.execId), prPayload)
  if (metaIdx !== null && metaIdx !== undefined && s.stepIndicesThisTurn.length > 0) {
    const tokens = contextWindowForFakeModel(s.model, activeText)
    const estimated = estimatedTokensForFakePrompt(activeText)
    const updatedBlob = encodeGenMetadataContextWindow(
      tokens,
      estimated,
      s.stepIndicesThisTurn,
      s.execId,
    )
    s.db
      ?.prepare('UPDATE gen_metadata SET data = ?, size = ? WHERE idx = ?')
      .run(updatedBlob, updatedBlob.length, metaIdx)
  }
  const execBlob = encodeExecutorMetadata(prIdx, s.execId, 4)
  s.db
    ?.prepare('INSERT INTO executor_metadata (idx, data) VALUES (?, ?)')
    .run(s.execSeq++, execBlob)
  update(s.id, {
    sessionUpdate: 'agent_message_chunk',
    content: { type: 'text', text: reply },
  })
  return {
    stopReason: 'end_turn',
    usage: customUsage ?? {
      inputTokens: 600,
      outputTokens: 50,
      cachedReadTokens: 400,
      cachedWriteTokens: 0,
      thoughtTokens: 20,
      totalTokens: 1050,
    },
  }
}

const inFlight = new Set()

function cancelSession(s) {
  s.cancelled = true
  if (cancelLog) appendFileSync(cancelLog, `${s.id}\n`)
  const wake = s.cancelWaiter
  s.cancelWaiter = undefined
  wake?.()
}

async function handleLine(line) {
  const msg = JSON.parse(line)
  const { id, method, params } = msg
  if (method === undefined) return
  if (method === 'session/cancel') {
    const s = sessions.get(params?.sessionId)
    if (s) cancelSession(s)
    return
  }
  try {
    if (method === 'initialize') {
      if (initLog)
        appendFileSync(
          initLog,
          `${JSON.stringify({ clientInfo: params?.clientInfo })}\n`,
        )
      return send({
        jsonrpc: '2.0',
        id,
        result: {
          protocolVersion: 1,
          agentCapabilities: {
            mcpCapabilities: { http: true },
            promptCapabilities: {
              image: process.env.FAKE_AGY_IMAGE !== '0',
              audio: false,
            },
            sessionCapabilities: {
              resume: {},
              fork: {},
            },
          },
          agentInfo: {
            name: 'fake-agy',
            version: process.env.FAKE_AGY_VERSION ?? '1.5.29',
          },
        },
      })
    }
    if (method === 'session/new') {
      const s = {
        id: `s${process.pid}-${nextSession++}`,
        model: 'gemini-4-argon',
        level: 'medium',
        mcp: params.mcpServers?.[0],
        system: params._meta?.antigravity?.systemPrompt?.append ?? '',
        tools: [],
        metaSeq: 0,
        stepSeq: 0,
        execSeq: 0,
        db: undefined,
      }
      sessions.set(s.id, s)
      if (home) {
        const conversations = join(home, 'agy', 'conversations')
        const brain = join(home, 'agy', 'brain', s.id)
        mkdirSync(conversations, { recursive: true })
        mkdirSync(brain, { recursive: true })
        const db = new DatabaseSync(join(conversations, `${s.id}.db`))
        db.exec(
          'PRAGMA journal_mode=WAL; CREATE TABLE IF NOT EXISTS gen_metadata (idx integer PRIMARY KEY, data blob, size integer NOT NULL DEFAULT 0); CREATE TABLE IF NOT EXISTS steps (idx integer PRIMARY KEY, step_type integer NOT NULL, status integer NOT NULL DEFAULT 3, has_subtrajectory integer NOT NULL DEFAULT 0, metadata blob, error_details blob, task_details blob, step_payload blob); CREATE TABLE IF NOT EXISTS executor_metadata (idx integer PRIMARY KEY, data blob);',
        )
        s.db = db
        writeFileSync(join(brain, 'note.md'), 'fake session')
      }
      if (s.mcp && !process.env.FAKE_AGY_NO_HANDSHAKE) {
        await mcp(s.mcp, {
          jsonrpc: '2.0',
          id: ++rpcId,
          method: 'initialize',
          params: {
            protocolVersion: '2025-06-18',
            capabilities: {},
            clientInfo: { name: 'fake', version: '0' },
          },
        })
        s.tools = (
          await mcp(s.mcp, {
            jsonrpc: '2.0',
            id: ++rpcId,
            method: 'tools/list',
            params: {},
          })
        ).result.tools.map((t) => t.name)
      }
      if (mcpLog) {
        appendFileSync(
          mcpLog,
          `${JSON.stringify({ session: s.id, url: s.mcp?.url, authorization: s.mcp?.headers?.find((h) => h.name.toLowerCase() === 'authorization')?.value })}\n`,
        )
      }
      return send({
        jsonrpc: '2.0',
        id,
        result: {
          sessionId: s.id,
          _meta: {
            antigravity: {
              tier: { id: 'test-ultra', name: 'Google AI Ultra' },
            },
          },
          configOptions: configOptions(s),
          models: {
            availableModels: availableModels(),
            currentModelId: currentModelIdFor(s),
          },
        },
      })
    }
    if (method === 'session/fork') {
      const targetId = params?.sessionId
      if (process.env.FAKE_AGY_FORK_ERROR) {
        return send({
          jsonrpc: '2.0',
          id,
          error: {
            code: Number(process.env.FAKE_AGY_FORK_ERROR),
            message: `Failed to fork session ${targetId}`,
          },
        })
      }
      const conversations = home ? join(home, 'agy', 'conversations') : undefined
      const srcPath =
        conversations && typeof targetId === 'string'
          ? join(conversations, `${targetId}.db`)
          : undefined
      if (!srcPath || !existsSync(srcPath)) {
        return send({
          jsonrpc: '2.0',
          id,
          error: {
            code: -32603,
            message: `Failed to fork missing session ${targetId}`,
          },
        })
      }
      const liveSrc = sessions.get(targetId)
      if (liveSrc?.db) {
        try {
          liveSrc.db.prepare('PRAGMA wal_checkpoint(TRUNCATE)').get()
        } catch {}
      }
      const newId = `s${process.pid}-${nextSession++}`
      const dstPath = join(conversations, `${newId}.db`)
      copyFileSync(srcPath, dstPath)
      for (const suffix of ['-wal', '-shm']) {
        if (existsSync(`${srcPath}${suffix}`)) {
          copyFileSync(`${srcPath}${suffix}`, `${dstPath}${suffix}`)
        }
      }
      const db = new DatabaseSync(dstPath)
      db.exec(
        'CREATE TABLE IF NOT EXISTS executor_metadata (idx integer PRIMARY KEY, data blob);',
      )
      const nextMetaRow = db
        .prepare('SELECT COALESCE(MAX(idx) + 1, 0) AS nextIdx FROM gen_metadata')
        .get()
      const nextStepRow = db
        .prepare('SELECT COALESCE(MAX(idx) + 1, 0) AS nextIdx FROM steps')
        .get()
      const nextExecRow = db
        .prepare(
          'SELECT COALESCE(MAX(idx) + 1, 0) AS nextIdx FROM executor_metadata',
        )
        .get()
      const s = {
        id: newId,
        model: 'gemini-4-argon',
        level: 'medium',
        mcp: params.mcpServers?.[0],
        system: params._meta?.antigravity?.systemPrompt?.append ?? '',
        tools: [],
        metaSeq: Number(nextMetaRow?.nextIdx ?? 0),
        stepSeq: Number(nextStepRow?.nextIdx ?? 0),
        execSeq: Number(nextExecRow?.nextIdx ?? 0),
        db,
      }
      sessions.set(s.id, s)
      if (s.mcp && !process.env.FAKE_AGY_NO_HANDSHAKE) {
        await mcp(s.mcp, {
          jsonrpc: '2.0',
          id: ++rpcId,
          method: 'initialize',
          params: {
            protocolVersion: '2025-06-18',
            capabilities: {},
            clientInfo: { name: 'fake', version: '0' },
          },
        })
        s.tools = (
          await mcp(s.mcp, {
            jsonrpc: '2.0',
            id: ++rpcId,
            method: 'tools/list',
            params: {},
          })
        ).result.tools.map((t) => t.name)
      }
      if (mcpLog) {
        appendFileSync(
          mcpLog,
          `${JSON.stringify({ session: s.id, forkedFrom: targetId, url: s.mcp?.url, authorization: s.mcp?.headers?.find((h) => h.name.toLowerCase() === 'authorization')?.value })}\n`,
        )
      }
      return send({
        jsonrpc: '2.0',
        id,
        result: {
          sessionId: s.id,
          _meta: {
            antigravity: {
              tier: { id: 'test-ultra', name: 'Google AI Ultra' },
            },
          },
          configOptions: configOptions(s),
          models: {
            availableModels: availableModels(),
            currentModelId: currentModelIdFor(s),
          },
        },
      })
    }
    if (method === 'session/resume') {
      const targetId = params?.sessionId
      if (process.env.FAKE_AGY_RESUME_ERROR) {
        return send({
          jsonrpc: '2.0',
          id,
          error: {
            code: Number(process.env.FAKE_AGY_RESUME_ERROR),
            message: `Failed to read session ${targetId}; retry, or load it with session/load`,
          },
        })
      }
      const dbPath =
        home && typeof targetId === 'string'
          ? join(home, 'agy', 'conversations', `${targetId}.db`)
          : undefined
      if (!dbPath || !existsSync(dbPath)) {
        return send({
          jsonrpc: '2.0',
          id,
          error: {
            code: -32603,
            message: `Failed to read session ${targetId}; retry, or load it with session/load`,
          },
        })
      }
      const db = new DatabaseSync(dbPath)
      const nextMetaRow = db
        .prepare('SELECT COALESCE(MAX(idx) + 1, 0) AS nextIdx FROM gen_metadata')
        .get()
      const nextStepRow = db
        .prepare('SELECT COALESCE(MAX(idx) + 1, 0) AS nextIdx FROM steps')
        .get()
      db.exec(
        'CREATE TABLE IF NOT EXISTS executor_metadata (idx integer PRIMARY KEY, data blob);',
      )
      const nextExecRow = db
        .prepare(
          'SELECT COALESCE(MAX(idx) + 1, 0) AS nextIdx FROM executor_metadata',
        )
        .get()
      // Match live `agy`: configOptions reset to defaults on session/resume.
      const s = {
        id: targetId,
        model: 'gemini-4-argon',
        level: 'medium',
        mcp: params.mcpServers?.[0],
        system: params._meta?.antigravity?.systemPrompt?.append ?? '',
        tools: [],
        metaSeq: Number(nextMetaRow?.nextIdx ?? 0),
        stepSeq: Number(nextStepRow?.nextIdx ?? 0),
        execSeq: Number(nextExecRow?.nextIdx ?? 0),
        db,
      }
      sessions.set(s.id, s)
      if (s.mcp && !process.env.FAKE_AGY_NO_HANDSHAKE) {
        await mcp(s.mcp, {
          jsonrpc: '2.0',
          id: ++rpcId,
          method: 'initialize',
          params: {
            protocolVersion: '2025-06-18',
            capabilities: {},
            clientInfo: { name: 'fake', version: '0' },
          },
        })
        s.tools = (
          await mcp(s.mcp, {
            jsonrpc: '2.0',
            id: ++rpcId,
            method: 'tools/list',
            params: {},
          })
        ).result.tools.map((t) => t.name)
      }
      if (mcpLog) {
        appendFileSync(
          mcpLog,
          `${JSON.stringify({ session: s.id, resumed: true, url: s.mcp?.url, authorization: s.mcp?.headers?.find((h) => h.name.toLowerCase() === 'authorization')?.value })}\n`,
        )
      }
      return send({
        jsonrpc: '2.0',
        id,
        result: {
          sessionId: s.id,
          _meta: {
            antigravity: {
              tier: { id: 'test-ultra', name: 'Google AI Ultra' },
            },
          },
          configOptions: configOptions(s),
          models: {
            availableModels: availableModels(),
            currentModelId: currentModelIdFor(s),
          },
        },
      })
    }
    const s = sessions.get(params?.sessionId)
    if (method === 'session/set_config_option') {
      if (s === undefined) {
        return send({
          jsonrpc: '2.0',
          id,
          error: {
            code: -32002,
            message: `session "${params?.sessionId}" not found`,
          },
        })
      }
      if (params.configId === 'model') {
        s.model = params.value
        if (s.model.startsWith('gpt-oss')) {
          s.level = 'medium'
        } else {
          const offered = offeredLevelsForModel(s.model)
          if (offered.length === 0) {
            s.level = undefined
          } else if (
            process.env.FAKE_AGY_MODEL_SWITCH_LEVEL &&
            offered.includes(process.env.FAKE_AGY_MODEL_SWITCH_LEVEL)
          ) {
            s.level = process.env.FAKE_AGY_MODEL_SWITCH_LEVEL
          } else if (!offered.includes(s.level)) {
            s.level =
              s.level === 'xhigh' && offered.includes('high')
                ? 'high'
                : offered.includes('medium')
                  ? 'medium'
                  : offered[0]
          }
        }
      }
      if (params.configId === 'thought_level') {
        // Fixed-variant families and orchestrators do not expose a thinking-level selector.
        const offered = offeredLevelsForModel(s.model)
        if (!offered.includes(params.value)) {
          return send({
            jsonrpc: '2.0',
            id,
            error: {
              code: -32602,
              message: `Thinking level "${params.value}" is not offered for model "${s.model}"`,
            },
          })
        }
        s.level = params.value
      }
      return send({
        jsonrpc: '2.0',
        id,
        result: { configOptions: configOptions(s) },
      })
    }
    if (method === 'session/prompt') {
      if (s === undefined) {
        return send({
          jsonrpc: '2.0',
          id,
          error: {
            code: -32002,
            message: `session "${params?.sessionId}" not found`,
          },
        })
      }
      const text = params.prompt
        .filter((b) => b.type === 'text')
        .map((b) => b.text)
        .join('')
      if (log)
        appendFileSync(
          log,
          `${JSON.stringify({ session: s.id, text, images: params.prompt.filter((b) => b.type === 'image').length, tools: s.tools, model: s.model, level: s.level, system: s.system })}\n`,
        )
      if (s.activePrompt) {
        const steerDelayMatch = /\bSTEER_DELAY\s+(\d+)/.exec(text)
        if (steerDelayMatch !== null) {
          await delayMs(Number(steerDelayMatch[1]))
        }
        if (text.includes('STEER_ERR')) {
          recordEvent({ event: 'steer_err', session: s.id, text })
          return send({
            jsonrpc: '2.0',
            id,
            error: {
              code: -32603,
              message: `Can't add this prompt to session ${s.id}: synthetic steer error`,
            },
          })
        }
        if (!s.activePrompt || s.cancelled) {
          recordEvent({ event: 'steer_late', session: s.id, text })
          if (text.includes('STEER_LATE_32002')) {
            return send({
              jsonrpc: '2.0',
              id,
              error: {
                code: -32002,
                message: `session "${s.id}" not found`,
              },
            })
          }
          return send({
            jsonrpc: '2.0',
            id,
            result: { stopReason: 'cancelled' },
          })
        }
        // Match live `agy` >= 1.5.0: mid-turn steer resolves the prior prompt
        // immediately with end_turn and transfers completion to the new prompt.
        const prevId = s.activePrompt.id
        s.activePrompt.id = id
        s.activePrompt.steers.push(text)
        if (s.db && s.realisticSteps) {
          const steerUiIdx = s.stepSeq++
          s.stepIndicesThisTurn?.push(steerUiIdx)
          const steerImages = params.prompt.filter((b) => b.type === 'image')
          const steerUiPayload = wrapStepPayload(
            s,
            14,
            3,
            encodeUserInput(text, steerImages),
          )
          s.db
            .prepare(
              'INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, step_payload) VALUES (?, 14, 3, 0, ?, ?)',
            )
            .run(steerUiIdx, encodeStepMetadata(s.execId), steerUiPayload)
        }
        recordEvent({ event: 'steer_ack', session: s.id, text })
        send({
          jsonrpc: '2.0',
          id: prevId,
          result: {
            stopReason: 'end_turn',
            usage: {
              inputTokens: 200,
              outputTokens: 15,
              cachedReadTokens: 100,
              cachedWriteTokens: 0,
              thoughtTokens: 5,
              totalTokens: 315,
            },
          },
        })
        return
      }
      s.cancelled = false
      const active = { id, steers: [] }
      s.activePrompt = active
      try {
        const result = await runPrompt(s, text, active.steers, params.prompt)
        return send({ jsonrpc: '2.0', id: active.id, result })
      } catch (error) {
        return send({
          jsonrpc: '2.0',
          id: active.id,
          error: { code: -32603, message: String(error?.message ?? error) },
        })
      } finally {
        if (s.activePrompt === active) s.activePrompt = undefined
      }
    }
    if (method === 'session/close') {
      s?.db?.close()
      sessions.delete(params.sessionId)
      return send({ jsonrpc: '2.0', id, result: {} })
    }
    send({
      jsonrpc: '2.0',
      id,
      error: { code: -32601, message: `unknown ${method}` },
    })
  } catch (error) {
    send({
      jsonrpc: '2.0',
      id,
      error: { code: -32603, message: String(error?.message ?? error) },
    })
  }
}

rl.on('line', (line) => {
  const task = handleLine(line).finally(() => inFlight.delete(task))
  inFlight.add(task)
})

async function shutdown() {
  for (const entry of pendingTimers) {
    clearTimeout(entry.timer)
    entry.resolve()
  }
  pendingTimers.clear()
  for (const s of sessions.values()) cancelSession(s)
  await Promise.allSettled([...inFlight])
  for (const s of sessions.values()) {
    try {
      s.db?.close()
    } catch {
      // Best-effort DB close on exit.
    }
  }
  process.exit(0)
}
rl.on('close', () => {
  void shutdown()
})
