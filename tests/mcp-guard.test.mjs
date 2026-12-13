import assert from 'node:assert/strict'
import { test } from 'node:test'
import { getEventListeners, once } from 'node:events'
import { existsSync, mkdirSync } from 'node:fs'
import { request } from 'node:http'
import { dirname, join } from 'node:path'
import { DatabaseSync } from 'node:sqlite'
import { PassThrough, Writable } from 'node:stream'
import { fileURLToPath } from 'node:url'
import { agentLoop } from '@earendil-works/pi-agent-core'
import { SessionManager } from '@earendil-works/pi-coding-agent'
import { AcpProcess } from '../src/acp-process.ts'
import { inspectCommittedBranch } from '../src/branch.ts'
import { DEFAULT_CONFIG } from '../src/config.ts'
import { isValidBridgeTools, toBridgeTools } from '../src/mcp-bridge.ts'
import { streamPi } from '../src/pi-stream.ts'
import { AntigravityRuntime } from '../src/runtime.ts'
import { deferred } from '../src/util.ts'
import { makeRuntime } from './helpers/runtime.mjs'
import { addCleanup, makeTempDir } from './helpers/temp.mjs'

const fakeAgy = join(dirname(fileURLToPath(import.meta.url)), 'fake-agy.mjs')

const testModel = {
  id: 'gemini-4-argon',
  name: 'Gemini 4 Argon',
  api: 'antigravity-acp',
  provider: 'antigravity-acp',
  baseUrl: 'acp://local',
  reasoning: false,
  input: ['text'],
  cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
  contextWindow: 128_000,
  maxTokens: 65_536,
}

function makePiTools(executed) {
  return ['echo', 'bash'].map((name) => ({
    name,
    label: name,
    description: name,
    parameters: {
      type: 'object',
      properties: { value: { type: 'string' } },
      required: ['value'],
    },
    execute: async (_id, params) => {
      executed.push({ name, params })
      return { content: [{ type: 'text', text: `${name}:${params.value}` }] }
    },
  }))
}

function encodeVarint(n) {
  const out = []
  let v = BigInt(n)
  while (v >= 0x80n) {
    out.push(Number((v & 0x7fn) | 0x80n))
    v >>= 7n
  }
  out.push(Number(v))
  return Buffer.from(out)
}

function encodePlannerStep(text, stopReason) {
  const textBuf = Buffer.from(text, 'utf8')
  const parts = []
  if (textBuf.length > 0) {
    parts.push(Buffer.from([0x0a]), encodeVarint(textBuf.length), textBuf)
  }
  parts.push(Buffer.from([0x60]), encodeVarint(stopReason))
  return Buffer.concat(parts)
}

function encodeUserInputStep(text) {
  const textBuf = Buffer.from(text, 'utf8')
  return Buffer.concat([Buffer.from([0x0a]), encodeVarint(textBuf.length), textBuf])
}

function encodeExecMeta(stepIdx) {
  return Buffer.concat([
    Buffer.from([0x08, 0x04, 0x18]),
    encodeVarint(stepIdx),
  ])
}

function createScriptedRuntime(t, onPrompt, configOverrides = {}) {
  const home = makeTempDir(t, 'pi-mcp-guard-')
  let sessionCount = 0
  let currentMcp
  const convDir = join(home, 'agy', 'conversations')
  const spawnAcp = () => {
    const stdout = new PassThrough()
    const exited = deferred()
    let sid
    let stepSeq = 0
    let execSeq = 0
    let metaSeq = 0
    const send = (msg) => stdout.write(`${JSON.stringify(msg)}\n`)
    const handlers = {
      initialize: (req) =>
        send({ jsonrpc: '2.0', id: req.id, result: { protocolVersion: 1, capabilities: {} } }),
      'session/new': (req) => {
        sid = `sid-${++sessionCount}`
        stepSeq = 0
        execSeq = 0
        metaSeq = 0
        mkdirSync(convDir, { recursive: true })
        const db = new DatabaseSync(join(convDir, `${sid}.db`))
        db.exec(
          'CREATE TABLE IF NOT EXISTS gen_metadata (idx integer PRIMARY KEY, data blob, size integer NOT NULL DEFAULT 0); CREATE TABLE IF NOT EXISTS steps (idx integer PRIMARY KEY, step_type integer NOT NULL, status integer NOT NULL DEFAULT 3, has_subtrajectory integer NOT NULL DEFAULT 0, metadata blob, error_details blob, task_details blob, step_payload blob); CREATE TABLE IF NOT EXISTS executor_metadata (idx integer PRIMARY KEY, data blob);',
        )
        db.close()
        currentMcp = req.params.mcpServers[0]
        send({
          jsonrpc: '2.0',
          id: req.id,
          result: {
            sessionId: sid,
            configOptions: [
              {
                id: 'model',
                currentValue: 'gemini-4-argon',
                options: [{ value: 'gemini-4-argon', name: 'Gemini 4 Argon' }],
              },
            ],
          },
        })
      },
      'session/set_config_option': (req) =>
        send({ jsonrpc: '2.0', id: req.id, result: { configOptions: [] } }),
      'session/prompt': (req) => {
        let answerText = ''
        const ctx = {
          sid,
          mcp: currentMcp,
          prompt: req.params.prompt,
          update: (sessionUpdate) => {
            if (
              sessionUpdate?.sessionUpdate === 'agent_message_chunk' &&
              sessionUpdate.content?.type === 'text'
            ) {
              answerText += sessionUpdate.content.text
            }
            send({
              jsonrpc: '2.0',
              method: 'session/update',
              params: { sessionId: sid, update: sessionUpdate },
            })
          },
          finish: (stopReason = 'end_turn') => {
            const dbPath = join(convDir, `${sid}.db`)
            if (existsSync(dbPath)) {
              const db = new DatabaseSync(dbPath)
              const promptText = req.params.prompt
                .filter((b) => b.type === 'text')
                .map((b) => b.text)
                .join('')
              const uiIdx = stepSeq++
              db.prepare(
                'INSERT INTO steps (idx, step_type, status, has_subtrajectory, step_payload) VALUES (?, 14, 3, 0, ?)',
              ).run(uiIdx, encodeUserInputStep(promptText))
              const prIdx = stepSeq++
              const sr = stopReason === 'max_tokens' ? 3 : stopReason === 'cancelled' ? 10 : 2
              db.prepare(
                'INSERT INTO steps (idx, step_type, status, has_subtrajectory, step_payload) VALUES (?, 15, 3, 0, ?)',
              ).run(prIdx, encodePlannerStep(answerText, sr))
              db.prepare('INSERT INTO gen_metadata (idx, data, size) VALUES (?, ?, 0)').run(
                metaSeq++,
                Buffer.alloc(0),
              )
              db.prepare('INSERT INTO executor_metadata (idx, data) VALUES (?, ?)').run(
                execSeq++,
                encodeExecMeta(prIdx),
              )
              db.close()
            }
            send({ jsonrpc: '2.0', id: req.id, result: { stopReason } })
          },
        }
        void Promise.resolve(onPrompt(ctx)).catch((err) =>
          send({ jsonrpc: '2.0', id: req.id, error: { code: -32000, message: err.message } }),
        )
      },
      'session/cancel': () => {},
      'session/close': (req) => send({ jsonrpc: '2.0', id: req.id, result: {} }),
    }
    return {
      stdout,
      exited: exited.promise,
      stderrTail: () => '',
      terminate: () => exited.resolve({ code: 0, signal: null }),
      stdin: new Writable({
        write(data, _encoding, done) {
          for (const line of String(data).split('\n').filter(Boolean)) {
            const req = JSON.parse(line)
            handlers[req.method]?.(req)
          }
          done()
        },
      }),
    }
  }
  const runtime = new AntigravityRuntime({
    config: {
      ...DEFAULT_CONFIG,
      command: fakeAgy,
      home,
      requireDoorstop: false,
      parkSettleMs: 50,
      ...configOverrides,
    },
    spawnAcp,
    runCommand: async () => ({ code: 0, stdout: '1.5.29', stderr: '' }),
    log: { info() {}, warn() {} },
    onModelsChanged() {},
  })
  addCleanup(t, () => runtime.dispose())
  return runtime
}

async function openDelayedMcpPost(runtime, mcp, payload) {
  const url = new URL(mcp.url)
  const body = JSON.stringify(payload)
  const splitAt = Math.min(18, Math.floor(body.length / 2))
  const seenRequest = once(runtime.bridge.server, 'request')
  let response = ''
  const req = request({
    hostname: url.hostname,
    port: Number(url.port),
    path: url.pathname,
    method: 'POST',
    headers: {
      [mcp.headers[0].name]: mcp.headers[0].value,
      'content-type': 'application/json',
      accept: 'application/json, text/event-stream',
      'content-length': Buffer.byteLength(body),
    },
    agent: false,
  })
  const done = new Promise((resolve, reject) => {
    req.on('response', (res) => {
      res.setEncoding('utf8')
      res.on('data', (chunk) => { response += chunk })
      res.on('end', () => { req.destroy(); resolve(response) })
      res.on('error', reject)
    })
    req.on('error', reject)
  })
  req.write(body.slice(0, splitAt))
  await seenRequest
  await new Promise((r) => setImmediate(r))
  return {
    finishBody: () => req.end(body.slice(splitAt)),
    abort: async () => {
      done.catch(() => {})
      const closed = new Promise((resolve) => req.once('close', resolve))
      req.destroy()
      await closed
      await new Promise((r) => setImmediate(r))
    },
    response: () => done,
  }
}

function startSseToolCall(runtime, mcp, id, name, args, sid) {
  const url = new URL(mcp.url)
  const body = JSON.stringify({
    jsonrpc: '2.0',
    id,
    method: 'tools/call',
    params: {
      name,
      arguments: args,
      _meta: { 'antigravity.google/conversation_id': sid },
    },
  })
  const tag = `${id}-${Math.random().toString(36).slice(2)}`
  const headersReady = deferred()
  let serverRes
  const onServerReq = (incomingReq, res) => {
    if (incomingReq.headers['x-test-call'] === tag) {
      serverRes = res
      runtime.bridge.server.off('request', onServerReq)
    }
  }
  runtime.bridge.server.on('request', onServerReq)
  let raw = ''
  const req = request({
    hostname: url.hostname,
    port: Number(url.port),
    path: url.pathname,
    method: 'POST',
    headers: {
      [mcp.headers[0].name]: mcp.headers[0].value,
      'x-test-call': tag,
      'content-type': 'application/json',
      accept: 'application/json, text/event-stream',
      'content-length': Buffer.byteLength(body),
    },
    agent: false,
  })
  const result = new Promise((resolve, reject) => {
    req.on('response', (res) => {
      headersReady.resolve()
      res.setEncoding('utf8')
      res.on('data', (chunk) => { raw += chunk })
      res.on('end', () => {
        req.destroy()
        const match = /data: (\{.*\})/.exec(raw)
        resolve(match ? JSON.parse(match[1]) : { raw })
      })
      res.on('error', reject)
    })
    req.on('error', reject)
  })
  req.end(body)
  return {
    ready: headersReady.promise,
    result,
    abortAndWait: async () => {
      await headersReady.promise
      const srvClosed = serverRes ? once(serverRes, 'close') : Promise.resolve()
      req.destroy()
      await srvClosed
      await new Promise((r) => setImmediate(r))
    },
  }
}

async function mcpRpc(mcp, payload) {
  const res = await fetch(mcp.url, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Accept: 'application/json, text/event-stream',
      [mcp.headers[0].name]: mcp.headers[0].value,
    },
    body: JSON.stringify(payload),
  })
  return { status: res.status, json: await res.json() }
}

async function runPiLoop({ runtime, sessionId, userText, executed, priorMessages = [], streamOpts = {}, signal }) {
  const context = { systemPrompt: 'Test system', messages: [...priorMessages], tools: makePiTools(executed) }
  const events = []
  const stream = agentLoop(
    [{ role: 'user', content: userText, timestamp: Date.now() }],
    context,
    {
      model: testModel,
      sessionId,
      convertToLlm: (msgs) =>
        msgs.filter((m) => ['system', 'user', 'assistant', 'toolResult'].includes(m.role)),
      ...streamOpts,
    },
    signal,
    (m, ctx, opts) => streamPi(runtime, m, ctx, { ...opts, ...streamOpts }),
  )
  for await (const ev of stream) events.push(ev)
  const newMessages = await stream.result()
  return { events, newMessages, allMessages: [...priorMessages, ...newMessages] }
}

test('MCP ingress binds before readBody across no-turn, mid-body disconnect, and same-SID reuse while initialize/tools/list stay tenant-only', { timeout: 10_000 }, async (t) => {
  let promptNum = 0
  const turn1Entered = deferred()
  const allowTurn1End = deferred()
  let capturedMcp
  let capturedSid
  let delayedBeforeTurn
  let delayedAcrossTurns

  const runtime = createScriptedRuntime(t, async (ctx) => {
    promptNum++
    capturedMcp = ctx.mcp
    capturedSid = ctx.sid
    if (promptNum === 1) {
      turn1Entered.resolve()
      await allowTurn1End.promise
      ctx.update({ sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'turn1-ok' } })
      ctx.finish('end_turn')
      return
    }
    if (promptNum === 2) {
      delayedBeforeTurn.finishBody()
      delayedAcrossTurns.finishBody()
      const [rBefore, rAcross] = await Promise.all([
        delayedBeforeTurn.response(),
        delayedAcrossTurns.response(),
      ])
      assert.match(rBefore, /No harness turn[\s\S]*"isError":true/)
      assert.match(rAcross, /No harness turn[\s\S]*"isError":true/)

      const abortedDelayed = await openDelayedMcpPost(runtime, ctx.mcp, {
        jsonrpc: '2.0',
        id: 104,
        method: 'tools/call',
        params: { name: 'bash', arguments: { value: 'never' }, _meta: { 'antigravity.google/conversation_id': ctx.sid } },
      })
      await abortedDelayed.abort()
      assert.equal(runtime.conversations.get('s-ingress').turn.parked.size, 0)

      const validDelayed = await openDelayedMcpPost(runtime, ctx.mcp, {
        jsonrpc: '2.0',
        id: 103,
        method: 'tools/call',
        params: { name: 'echo', arguments: { value: 'turn2' }, _meta: { 'antigravity.google/conversation_id': ctx.sid } },
      })
      validDelayed.finishBody()
      assert.match(await validDelayed.response(), /echo:turn2/)
      ctx.update({ sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'turn2-ok' } })
      ctx.finish('end_turn')
      return
    }
    ctx.update({ sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'turn2-final' } })
    ctx.finish('end_turn')
  })

  const executed = []
  const run1 = runPiLoop({ runtime, sessionId: 's-ingress', userText: 'turn1', executed })
  await turn1Entered.promise
  delayedAcrossTurns = await openDelayedMcpPost(runtime, capturedMcp, {
    jsonrpc: '2.0',
    id: 102,
    method: 'tools/call',
    params: { name: 'echo', arguments: { value: 'stale' }, _meta: { 'antigravity.google/conversation_id': capturedSid } },
  })
  allowTurn1End.resolve()
  const r1 = await run1
  assert.equal(r1.newMessages.at(-1).stopReason, 'stop')

  const initReply = await mcpRpc(capturedMcp, { jsonrpc: '2.0', id: 1, method: 'initialize', params: { protocolVersion: '2025-06-18' } })
  assert.equal(initReply.status, 200)
  const listReply = await mcpRpc(capturedMcp, { jsonrpc: '2.0', id: 2, method: 'tools/list' })
  assert.equal(listReply.status, 200)
  assert.ok(Array.isArray(listReply.json.result.tools))

  delayedBeforeTurn = await openDelayedMcpPost(runtime, capturedMcp, {
    jsonrpc: '2.0',
    id: 101,
    method: 'tools/call',
    params: { name: 'echo', arguments: { value: 'early' }, _meta: { 'antigravity.google/conversation_id': capturedSid } },
  })

  const r2 = await runPiLoop({ runtime, sessionId: 's-ingress', userText: 'turn2', executed, priorMessages: r1.allMessages })
  assert.equal(capturedSid, 'sid-1')
  assert.equal(r2.newMessages.at(-1).stopReason, 'stop')
  assert.deepEqual(executed, [{ name: 'echo', params: { value: 'turn2' } }])
})

test('real Pi agentLoop verifies parkSettleMs partial cancel and empty batches waiting for terminals', { timeout: 10_000 }, async (t) => {
  for (const tc of [
    { id: 'partial', keepEcho: true, stopReason: 'end_turn', expectedStop: 'stop', expectedExec: ['echo'] },
    { id: 'empty-stop', keepEcho: false, stopReason: 'end_turn', expectedStop: 'stop', expectedExec: [] },
    { id: 'empty-length', keepEcho: false, stopReason: 'max_tokens', expectedStop: 'length', expectedExec: [] },
  ]) {
    const executed = []
    const runtime = createScriptedRuntime(
      t,
      async (ctx) => {
        const bashCall = startSseToolCall(runtime, ctx.mcp, 1, 'bash', { value: 'bad' }, ctx.sid)
        bashCall.result.catch(() => {})
        const echoCall = tc.keepEcho
          ? startSseToolCall(runtime, ctx.mcp, 2, 'echo', { value: 'good' }, ctx.sid)
          : undefined
        await bashCall.abortAndWait()
        if (echoCall) {
          const echoRes = await echoCall.result
          assert.match(echoRes.result.content[0].text, /echo:good/)
        }
        ctx.update({ sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: tc.id } })
        ctx.finish(tc.stopReason)
      },
      { longDecodeContinuations: 0 },
    )
    const res = await runPiLoop({ runtime, sessionId: `s-${tc.id}`, userText: 'go', executed })
    assert.deepEqual(res.events.filter((e) => e.type === 'tool_execution_start').map((e) => e.toolName), tc.expectedExec)
    const finalMsg = res.newMessages.at(-1)
    assert.equal(finalMsg.stopReason, tc.expectedStop)
    assert.equal(finalMsg.content.filter((b) => b.type === 'toolCall').length, 0)
    assert.equal(finalMsg.content[0].text, tc.id)
  }
})

test('onProviderStreamEvent pre-commit cancellation (block-end, usage, offer) recovers cleanly and finish publishes synchronously without teardown mutation', { timeout: 10_000 }, async (t) => {
  for (const tc of [
    { stage: 'block-end', mode: 'partial' },
    { stage: 'block-end', mode: 'full' },
    { stage: 'usage', mode: 'partial' },
    { stage: 'usage', mode: 'full' },
    { stage: 'tool-calls-offer', mode: 'partial' },
    { stage: 'tool-calls-offer', mode: 'full' },
  ]) {
    const executed = []
    const cancelledInHook = deferred()
    let bashCall
    let echoCall
    const runtime = createScriptedRuntime(t, async (ctx) => {
      ctx.update({ sessionUpdate: 'usage_update', used: 1024 })
      bashCall = startSseToolCall(runtime, ctx.mcp, 1, 'bash', { value: 'x' }, ctx.sid)
      bashCall.result.catch(() => {})
      if (tc.mode === 'partial') {
        echoCall = startSseToolCall(runtime, ctx.mcp, 2, 'echo', { value: 'y' }, ctx.sid)
        const echoRes = await echoCall.result
        assert.match(echoRes.result.content[0].text, /echo:y/)
        ctx.update({ sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'done' } })
        ctx.finish('end_turn')
        return
      }
      await cancelledInHook.promise
      ctx.update({ sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'recovered' } })
      ctx.finish('end_turn')
    })

    const callsChunks = []
    let currentCallChunks = []
    let hooked = false
    const res = await runPiLoop({
      runtime,
      sessionId: `s-${tc.stage}-${tc.mode}`,
      userText: 'go',
      executed,
      streamOpts: {
        onResponse: async () => {
          currentCallChunks = []
          callsChunks.push(currentCallChunks)
        },
        onProviderStreamEvent: async (chunk) => {
          currentCallChunks.push(chunk)
          const matches =
            !hooked &&
            ((tc.stage === 'block-end' && chunk.type === 'block-end' && chunk.block.type === 'tool-call' && chunk.block.name === 'bash') ||
              (tc.stage === 'usage' && chunk.type === 'usage') ||
              (tc.stage === 'tool-calls-offer' && chunk.type === 'tool-calls-offer'))
          if (matches) {
            hooked = true
            await bashCall.abortAndWait()
            cancelledInHook.resolve()
          }
        },
      },
    })

    assert.equal(hooked, true)
    for (const chunks of callsChunks) {
      assert.equal(chunks.filter((c) => c.type === 'finish').length, 1, `${tc.stage}/${tc.mode}: expected unique finish`)
      assert.ok(chunks.filter((c) => c.type === 'usage').length <= 1)
      assert.equal(chunks.at(-1).type, 'finish')
      const usageIdx = chunks.findIndex((c) => c.type === 'usage')
      const offerIdx = chunks.findIndex((c) => c.type === 'tool-calls-offer')
      if (usageIdx !== -1 && offerIdx !== -1) {
        assert.ok(usageIdx < offerIdx, 'usage must precede pre-commit offer')
      }
    }

    if (tc.mode === 'partial') {
      assert.deepEqual(executed, [{ name: 'echo', params: { value: 'y' } }])
      const toolUseMsg = res.newMessages.find((m) => m.role === 'assistant')
      assert.equal(toolUseMsg.stopReason, 'toolUse')
      assert.deepEqual(toolUseMsg.content.filter((b) => b.type === 'toolCall').map((b) => b.name), ['echo'])
      assert.equal(res.newMessages.at(-1).stopReason, 'stop')
    } else {
      assert.equal(executed.length, 0)
      assert.equal(res.newMessages.at(-1).stopReason, 'stop')
      assert.equal(res.newMessages.at(-1).content.filter((b) => b.type === 'toolCall').length, 0)
      assert.deepEqual(res.newMessages.at(-1).content, [{ type: 'text', text: 'recovered' }])
    }
  }

  // Async rejection in finish observer + delayed teardown (setImmediate/timer) must not trigger
  // unhandledRejection or mutate published toolUse.
  const unhandled = []
  const onUnhandled = (err) => unhandled.push(err)
  process.on('unhandledRejection', onUnhandled)
  try {
    const stream = streamPi(
      {
        stream() {
          return {
            [Symbol.asyncIterator]() {
              const chunks = [
                { type: 'block-start', index: 0, blockType: 'tool-call' },
                { type: 'tool-call-delta', index: 0, id: 'c1', name: 'echo', argumentsDelta: '{"value":"ok"}' },
                { type: 'block-end', index: 0, block: { type: 'tool-call', id: 'c1', name: 'echo', arguments: '{"value":"ok"}' } },
                { type: 'finish', reason: { kind: 'tool-calls', toolCallIds: ['c1'] } },
              ]
              return {
                async next() {
                  return chunks.length > 0 ? { done: false, value: chunks.shift() } : { done: true, value: undefined }
                },
                async return() {
                  await new Promise((r) => setImmediate(r))
                  await new Promise((r) => setTimeout(r, 15))
                  throw new Error('teardown failed')
                },
              }
            },
          }
        },
      },
      testModel,
      { messages: [{ role: 'user', content: 'hi', timestamp: 1 }] },
      {
        onProviderStreamEvent: async (chunk) => {
          if (chunk.type === 'finish') throw new Error('async observer failed')
        },
      },
    )
    const events = []
    for await (const ev of stream) events.push(ev)
    const finalMsg = await stream.result()
    assert.equal(finalMsg.stopReason, 'toolUse')
    assert.equal(finalMsg.errorMessage, undefined)
    assert.equal(events.filter((e) => e.type === 'done' || e.type === 'error').length, 1)
    assert.equal(unhandled.length, 0)
  } finally {
    process.off('unhandledRejection', onUnhandled)
  }

  // Synchronous abort or sync throw inside finish observer after toolUse publication
  // does not undo handoff, mutate message, or leak rejections.
  for (const kind of ['abort', 'throw']) {
    const postPublishAc = new AbortController()
    const postStream = streamPi(
      {
        async *stream() {
          yield { type: 'block-start', index: 0, blockType: 'tool-call' }
          yield { type: 'tool-call-delta', index: 0, id: `c-${kind}`, name: 'echo', argumentsDelta: '{}' }
          yield { type: 'block-end', index: 0, block: { type: 'tool-call', id: `c-${kind}`, name: 'echo', arguments: '{}' } }
          yield { type: 'finish', reason: { kind: 'tool-calls', toolCallIds: [`c-${kind}`] } }
        },
      },
      testModel,
      { messages: [{ role: 'user', content: 'hi', timestamp: 1 }] },
      {
        signal: postPublishAc.signal,
        onProviderStreamEvent: (chunk) => {
          if (chunk.type === 'finish') {
            if (kind === 'abort') postPublishAc.abort()
            else throw new Error('sync observer failed post-publish')
          }
        },
      },
    )
    const postEvents = []
    for await (const ev of postStream) postEvents.push(ev)
    const postMsg = await postStream.result()
    assert.equal(postMsg.stopReason, 'toolUse')
    assert.equal(postMsg.errorMessage, undefined)
    assert.equal(postMsg.content.filter((b) => b.type === 'toolCall').length, 1)
    assert.equal(postEvents.filter((e) => e.type === 'done' || e.type === 'error').length, 1)
  }

  // Aborted before finish commit still prevents toolUse publication.
  const preCommitAc = new AbortController()
  const preAbortedStream = streamPi(
    {
      async *stream() {
        yield { type: 'block-start', index: 0, blockType: 'tool-call' }
        yield { type: 'tool-call-delta', index: 0, id: 'c-pre', name: 'echo', argumentsDelta: '{}' }
        yield { type: 'block-end', index: 0, block: { type: 'tool-call', id: 'c-pre', name: 'echo', arguments: '{}' } }
        yield { type: 'finish', reason: { kind: 'tool-calls', toolCallIds: ['c-pre'] } }
      },
    },
    testModel,
    { messages: [{ role: 'user', content: 'hi', timestamp: 1 }] },
    {
      signal: preCommitAc.signal,
      onProviderStreamEvent: (chunk) => {
        if (chunk.type === 'block-end') preCommitAc.abort()
      },
    },
  )
  for await (const _ of preAbortedStream) { /* drain */ }
  const preAbortedMsg = await preAbortedStream.result()
  assert.equal(preAbortedMsg.stopReason, 'aborted')
  assert.equal(preAbortedMsg.content.filter((b) => b.type === 'toolCall').length, 0)
})

test('streamPi scrubs invalid and disallowed toolCalls across terminals while preserving malformed arguments for Pi', async () => {
  const collect = async (chunks) => {
    const stream = streamPi(
      { async *stream() { yield* chunks } },
      testModel,
      { messages: [{ role: 'user', content: 'hi', timestamp: 1 }] },
    )
    for await (const _ of stream) { /* drain */ }
    return stream.result()
  }

  const mixed = await collect([
    { type: 'block-start', index: 0, blockType: 'tool-call' },
    { type: 'tool-call-delta', index: 0, id: 'c-bad-json', name: 'echo', argumentsDelta: '{bad' },
    { type: 'block-end', index: 0, block: { type: 'tool-call', id: 'c-bad-json', name: 'echo', arguments: '{bad' } },
    { type: 'block-start', index: 1, blockType: 'tool-call' },
    { type: 'tool-call-delta', index: 1, id: '', name: 'echo', argumentsDelta: '{}' },
    { type: 'block-end', index: 1, block: { type: 'tool-call', id: '', name: 'echo', arguments: '{}' } },
    { type: 'block-start', index: 2, blockType: 'tool-call' },
    { type: 'tool-call-delta', index: 2, id: 'c-good', name: 'echo', argumentsDelta: '{"value":"ok"}' },
    { type: 'block-end', index: 2, block: { type: 'tool-call', id: 'c-good', name: 'echo', arguments: '{"value":"ok"}' } },
    { type: 'block-start', index: 3, blockType: 'tool-call' },
    { type: 'tool-call-delta', index: 3, id: 'c-good', name: 'echo', argumentsDelta: '{"value":"dup"}' },
    { type: 'block-end', index: 3, block: { type: 'tool-call', id: 'c-good', name: 'echo', arguments: '{"value":"dup"}' } },
    { type: 'block-start', index: 4, blockType: 'tool-call' },
    { type: 'tool-call-delta', index: 4, id: 'c-unended', name: 'echo', argumentsDelta: '{"value":"open"}' },
    { type: 'block-start', index: 5, blockType: 'tool-call' },
    { type: 'tool-call-delta', index: 5, id: 'c-revoked', name: 'echo', argumentsDelta: '{}' },
    { type: 'block-end', index: 5, block: { type: 'tool-call', id: 'c-revoked', name: 'echo', arguments: '{}' } },
    { type: 'finish', reason: { kind: 'tool-calls', toolCallIds: ['c-bad-json', '', 'c-good', 'c-unended'] } },
  ])
  assert.equal(mixed.stopReason, 'toolUse')
  const kept = mixed.content.filter((b) => b.type === 'toolCall')
  assert.equal(kept.length, 2)
  assert.equal(kept[0].id, 'c-bad-json')
  assert.equal(typeof kept[0].argumentsError, 'string')
  assert.deepEqual(kept[1], { type: 'toolCall', id: 'c-good', name: 'echo', arguments: { value: 'ok' } })

  const emptyAfterScrub = await collect([
    { type: 'block-start', index: 0, blockType: 'tool-call' },
    { type: 'tool-call-delta', index: 0, id: '', name: 'echo', argumentsDelta: '{}' },
    { type: 'block-end', index: 0, block: { type: 'tool-call', id: '', name: 'echo', arguments: '{}' } },
    { type: 'finish', reason: { kind: 'tool-calls', toolCallIds: [] } },
  ])
  assert.equal(emptyAfterScrub.stopReason, 'error')
  assert.equal(emptyAfterScrub.content.filter((b) => b.type === 'toolCall').length, 0)

  for (const [kind, expectedStop] of [
    ['stop', 'stop'],
    ['max-tokens', 'length'],
    ['error', 'error'],
    ['aborted', 'aborted'],
  ]) {
    const res = await collect([
      { type: 'block-start', index: 0, blockType: 'text' },
      { type: 'text-delta', index: 0, text: 'hello' },
      { type: 'block-end', index: 0, block: { type: 'text', text: 'hello' } },
      { type: 'block-start', index: 1, blockType: 'tool-call' },
      { type: 'tool-call-delta', index: 1, id: 'c-stray', name: 'echo', argumentsDelta: '{}' },
      { type: 'block-end', index: 1, block: { type: 'tool-call', id: 'c-stray', name: 'echo', arguments: '{}' } },
      { type: 'finish', reason: { kind, ...(kind === 'error' ? { failure: { message: 'boom', code: 'PROVIDER_ERROR' } } : {}) } },
    ])
    assert.equal(res.stopReason, expectedStop)
    assert.deepEqual(res.content, [{ type: 'text', text: 'hello' }])
  }

  const abrupt = await collect([
    { type: 'block-start', index: 0, blockType: 'tool-call' },
    { type: 'tool-call-delta', index: 0, id: 'c-abrupt', name: 'echo', argumentsDelta: '{}' },
    { type: 'block-end', index: 0, block: { type: 'tool-call', id: 'c-abrupt', name: 'echo', arguments: '{}' } },
  ])
  assert.equal(abrupt.stopReason, 'error')
  assert.equal(abrupt.content.filter((b) => b.type === 'toolCall').length, 0)
})

test('ephemeral toolUse finalizes isolated tool execution before gated closeSession and honors abort', { timeout: 10_000 }, async (t) => {
  // 1. Parameterized across cacheRetention='none', disableContinuation=true, omitted sessionId, and runtime-forced ephemeral.
  for (const variant of [
    { id: 'cache-none', sessionId: 's-eph-1', streamOpts: { cacheRetention: 'none' }, forceRuntimeEphemeral: false },
    { id: 'disable-cont', sessionId: 's-eph-2', streamOpts: { disableContinuation: true }, forceRuntimeEphemeral: false },
    { id: 'no-session', sessionId: undefined, streamOpts: {}, forceRuntimeEphemeral: false },
    { id: 'runtime-forced', sessionId: 's-inactive', streamOpts: {}, forceRuntimeEphemeral: true },
  ]) {
    const closeGate = deferred()
    const closeEntered = deferred()
    const closeMock = t.mock.method(AcpProcess.prototype, 'closeSession', async () => {
      closeEntered.resolve()
      await closeGate.promise
      return true
    })
    let step = 0
    const executed = []
    const toolStartedWhileCloseGated = deferred()
    const runtime = createScriptedRuntime(t, async (ctx) => {
      step++
      if (step === 1) {
        const call = startSseToolCall(runtime, ctx.mcp, 1, 'echo', { value: variant.id }, ctx.sid)
        const mcpRes = await call.result
        assert.equal(mcpRes.result.isError, true)
        ctx.finish('cancelled')
        return
      }
      ctx.update({ sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: `done-${variant.id}` } })
      ctx.finish('end_turn')
    })

    const targetRuntime = variant.forceRuntimeEphemeral
      ? {
          async *stream(req) {
            yield* runtime.stream({ ...req, ephemeral: true })
          },
        }
      : runtime
    const tools = makePiTools(executed).map((tool) => {
      if (tool.name !== 'echo') return tool
      const origExecute = tool.execute
      return {
        ...tool,
        execute: async (id, params) => {
          toolStartedWhileCloseGated.resolve()
          return origExecute(id, params)
        },
      }
    })
    try {
      const ac = new AbortController()
      const stream = agentLoop(
        [{ role: 'user', content: 'run', timestamp: 1 }],
        { systemPrompt: 'Test', messages: [], tools },
        {
          model: testModel,
          sessionId: variant.sessionId,
          convertToLlm: (msgs) =>
            msgs.filter((m) => ['system', 'user', 'assistant', 'toolResult'].includes(m.role)),
        },
        ac.signal,
        (m, ctx, opts) => streamPi(targetRuntime, m, ctx, { ...opts, ...variant.streamOpts }),
      )
      const events = []
      const drain = (async () => {
        for await (const ev of stream) events.push(ev)
        return stream.result()
      })()
      await Promise.all([closeEntered.promise, toolStartedWhileCloseGated.promise])
      // Isolated tool execution started while closeSession is still gated.
      assert.equal(closeGate.settled, false)
      closeGate.resolve(true)
      const messages = await drain
      assert.deepEqual(executed, [{ name: 'echo', params: { value: variant.id } }])
      assert.equal(messages.at(-1).stopReason, 'stop')
      assert.equal(messages.at(-1).content[0].text, `done-${variant.id}`)
      await new Promise((r) => setImmediate(r))
      assert.equal(getEventListeners(ac.signal, 'abort').length, 0)
    } finally {
      closeMock.mock.restore()
    }
  }

  // 2. Abort during pre-publication hook on ephemeral stream suppresses toolUse even with gated closeSession.
  const closeGate = deferred()
  const closeMock = t.mock.method(AcpProcess.prototype, 'closeSession', async () => {
    await closeGate.promise
    return true
  })
  try {
    const ac = new AbortController()
    const executed = []
    const runtime = createScriptedRuntime(t, async (ctx) => {
      const call = startSseToolCall(runtime, ctx.mcp, 1, 'echo', { value: 'abort-me' }, ctx.sid)
      call.result.catch(() => {})
    })
    const res = await runPiLoop({
      runtime,
      sessionId: 's-eph-abort',
      userText: 'go',
      executed,
      signal: ac.signal,
      streamOpts: {
        cacheRetention: 'none',
        onProviderStreamEvent: async (chunk) => {
          if (chunk.type === 'tool-calls-offer') {
            ac.abort()
            closeGate.resolve(true)
          }
        },
      },
    })
    assert.equal(executed.length, 0)
    assert.equal(res.newMessages.at(-1).stopReason, 'aborted')
    assert.equal(res.newMessages.at(-1).content.filter((b) => b.type === 'toolCall').length, 0)
  } finally {
    closeMock.mock.restore()
  }
})

test('call_tool requires exact unprefixed names and rejects explicit non-object outer/inner arguments', { timeout: 10_000 }, async (t) => {
  const executed = []
  const runtime = createScriptedRuntime(t, async (ctx) => {
    for (const badOuter of ['str', [1, 2], null, 42]) {
      const res = await startSseToolCall(runtime, ctx.mcp, 10, 'echo', badOuter, ctx.sid).result
      assert.equal(res.result.isError, true)
      assert.match(res.result.content[0].text, /JSON object/)
    }
    const prefixed = await startSseToolCall(
      runtime,
      ctx.mcp,
      11,
      'call_tool',
      { name: 'mcp_host_echo', arguments: { value: 'nope' } },
      ctx.sid,
    ).result
    assert.equal(prefixed.result.isError, true)
    assert.match(prefixed.result.content[0].text, /no tool named mcp_host_echo/)

    for (const badInner of ['str', [1, 2], null, 42]) {
      const res = await startSseToolCall(
        runtime,
        ctx.mcp,
        12,
        'call_tool',
        { name: 'echo', arguments: badInner },
        ctx.sid,
      ).result
      assert.equal(res.result.isError, true)
      assert.match(res.result.content[0].text, /JSON object/)
    }

    const ok = await startSseToolCall(
      runtime,
      ctx.mcp,
      13,
      'call_tool',
      { name: 'echo', arguments: { value: 'exact-ok' } },
      ctx.sid,
    ).result
    assert.match(ok.result.content[0].text, /echo:exact-ok/)
    ctx.update({ sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'all-checked' } })
    ctx.finish('end_turn')
  })

  const res = await runPiLoop({ runtime, sessionId: 's-call-tool', userText: 'go', executed })
  assert.deepEqual(executed, [{ name: 'echo', params: { value: 'exact-ok' } }])
  assert.equal(res.newMessages.at(-1).stopReason, 'stop')
})

test('reserved tool name call_tool is rejected before session open and nested call_tool cannot dispatch', { timeout: 10_000 }, async (t) => {
  assert.equal(
    isValidBridgeTools([
      { name: 'call_tool', description: 'reserved', inputSchema: { type: 'object' } },
    ]),
    false,
  )
  assert.throws(
    () =>
      toBridgeTools([
        { name: 'call_tool', description: 'reserved', parameters: { type: 'object' } },
      ]),
    (err) => err?.code === 'INVALID_REQUEST',
  )

  let spawnCalls = 0
  const home = makeTempDir(t, 'pi-reserved-tool-')
  const runtimeNoOpen = new AntigravityRuntime({
    config: { ...DEFAULT_CONFIG, home, command: fakeAgy, requireDoorstop: false },
    spawnAcp: () => {
      spawnCalls++
      throw new Error('must not spawn ACP when reserved call_tool is passed')
    },
    runCommand: async () => ({ code: 0, stdout: '1.5.29', stderr: '' }),
    log: { info: () => {}, warn: () => {} },
    onModelsChanged: () => {},
  })
  addCleanup(t, () => runtimeNoOpen.dispose())
  await assert.rejects(
    async () => {
      for await (const _chunk of runtimeNoOpen.stream({
        model: 'gemini-4-argon',
        sessionId: 's-reserved-open',
        tools: [{ name: 'call_tool', description: 'reserved', parameters: { type: 'object' } }],
        messages: [{ id: 'u1', role: 'user', content: [{ type: 'text', text: 'hi' }] }],
      })) {
        // drain
      }
    },
    (err) => err?.code === 'INVALID_REQUEST' && err?.kind === 'config_error',
  )
  assert.equal(spawnCalls, 0)

  const executed = []
  const runtime = createScriptedRuntime(t, async (ctx) => {
    const nested = await startSseToolCall(
      runtime,
      ctx.mcp,
      14,
      'call_tool',
      { name: 'call_tool', arguments: { name: 'echo', arguments: { value: 'x' } } },
      ctx.sid,
    ).result
    assert.equal(nested.result.isError, true)
    assert.match(nested.result.content[0].text, /no tool named call_tool/)
    ctx.update({ sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'done' } })
    ctx.finish('end_turn')
  })
  const res = await runPiLoop({ runtime, sessionId: 's-nested-call-tool', userText: 'go', executed })
  assert.deepEqual(executed, [])
  assert.equal(res.newMessages.at(-1).stopReason, 'stop')
})

test('a persistent toolUse observer can capture the preceding tool group before execution resumes', { timeout: 15_000 }, async (t) => {
  const { runtime } = makeRuntime(t, { env: { FAKE_AGY_REALISTIC_STEPS: '1' } })
  const sm = SessionManager.inMemory()
  const sessionId = sm.getSessionId()
  const user = {
    role: 'user',
    content: 'REALISTIC_TRAJECTORY\nCALL echo {"value":"one"}\nCALL echo {"value":"two"}\nSAY done',
    timestamp: 1,
  }
  sm.appendMessage(user)
  const executed = []
  const refs = []
  const loop = agentLoop(
    [user],
    { systemPrompt: 'Test system', messages: [], tools: makePiTools(executed) },
    {
      model: testModel,
      sessionId,
      convertToLlm: (msgs) => msgs.filter((m) => ['system', 'user', 'assistant', 'toolResult'].includes(m.role)),
    },
    undefined,
    (model, context, options) => streamPi(runtime, model, context, {
      ...options,
      onProviderStreamEvent(chunk) {
        if (chunk.type === 'finish' && chunk.reason.kind === 'tool-calls') {
          refs.push(runtime.captureRecoveryRef(sessionId, inspectCommittedBranch(sm, model.provider)))
        }
      },
    }),
  )
  for await (const event of loop) {
    if (event.type === 'message_end' && ['assistant', 'toolResult'].includes(event.message.role)) {
      sm.appendMessage(event.message)
    }
  }
  assert.equal((await loop.result()).at(-1).stopReason, 'stop')
  assert.deepEqual(executed.map(({ params }) => params.value), ['one', 'two'])
  assert.equal(refs.length, 2)
  assert.equal(refs[0], undefined)
  assert.equal(refs[1]?.version, 2)
  assert.equal(refs[1]?.wirePrefixKeys.length, 3, 'first user, tool call and result are recoverable at the second finish')
  assert.equal(refs[1]?.batchToolCallIds.length, 1)
})
