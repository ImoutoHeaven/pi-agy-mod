import assert from 'node:assert/strict'
import { test } from 'node:test'
import { chmodSync, mkdtempSync, mkdirSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { PassThrough } from 'node:stream'
import { streamPi, requestMessages } from '../src/pi-stream.ts'
import { AntigravityRuntime, mapError } from '../src/runtime.ts'
import { AcpProcess } from '../src/acp-process.ts'
import { JsonRpcRemoteError } from '../src/jsonrpc.ts'
import { LlmError } from '../src/protocol.ts'
import { splitSystem, renderTranscript } from '../src/history.ts'
import {
  isContextOverflow,
  isRetryableAssistantError,
} from '@earendil-works/pi-ai'
import {
  calculateContextTokens,
  createAgentSession,
  DefaultResourceLoader,
  ModelRuntime,
  SessionManager,
  SettingsManager,
} from '@earendil-works/pi-coding-agent'
import { DEFAULT_CONFIG } from '../src/config.ts'
import { spawnAcp } from '../src/host.ts'
import {
  assertDoorstopAligned,
  assertSupportedAgyVersion,
  resolveAgyBinary,
} from '../src/preflight.ts'
import { classifyStepErrorPayload } from '../src/session-db.ts'
const fakeAgy = join(dirname(fileURLToPath(import.meta.url)), 'fake-agy.mjs')
const spawnFakeAcp = (argv, cwd) => spawnAcp([process.execPath, ...argv], cwd)
const model = {
  id: 'gemini-4-argon',
  provider: 'antigravity-acp',
  api: 'antigravity-acp',
  cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
}
const user = (text) => ({ role: 'user', content: text, timestamp: 1 })
const system = {
  role: 'system',
  content: 'Test',
  timestamp: 0,
  toolsAdded: [
    {
      name: 'bash',
      description: 'shell',
      parameters: {
        type: 'object',
        properties: { command: { type: 'string' } },
        required: ['command'],
      },
    },
  ],
}
const context = (...messages) => ({ messages })
const options = { sessionId: 'pi-test' }
async function result(runtime, ctx, opts = options, selectedModel = model) {
  const events = []
  const stream = streamPi(runtime, selectedModel, ctx, opts)
  for await (const e of stream) events.push(e)
  return { message: await stream.result(), events }
}
test('Pi to ACP tool loop, next turn, rewritten history, usage and images', async () => {
  const home = mkdtempSync(join(tmpdir(), 'pi-acp-'))
  const runtime = new AntigravityRuntime({
    config: { ...DEFAULT_CONFIG, command: fakeAgy, home, requireDoorstop: false },
    spawnAcp: spawnFakeAcp,
    runCommand: async () => ({ code: 0, stdout: '1.5.29', stderr: '' }),
    log: { info() {}, warn() {} },
    onModelsChanged() {},
  })
  try {
    const first = user('INPLACE_CALL bash {"command":"pwd"}')
    const a = await result(runtime, context(system, first))
    assert.equal(a.message.stopReason, 'toolUse', a.message.errorMessage)
    const call = a.message.content.find((b) => b.type === 'toolCall')
    assert.deepEqual(call.arguments, { command: 'pwd' })
    const tool = {
      role: 'toolResult',
      toolCallId: call.id,
      toolName: 'bash',
      content: [{ type: 'text', text: '/tmp/pi' }],
      isError: false,
      timestamp: 2,
    }
    const b = await result(runtime, context(system, first, a.message, tool))
    assert.equal(b.message.stopReason, 'stop')
    assert.match(JSON.stringify(b.message.content), /\/tmp\/pi/)
    assert.ok(b.message.usage.totalTokens > 0)
    assert.equal(runtime.status().liveSessions, 1)
    const c = await result(
      runtime,
      context(system, first, a.message, tool, b.message, user('next')),
    )
    assert.equal(c.message.stopReason, 'stop')
    const d = await result(runtime, context(system, user('rewritten')))
    assert.equal(d.message.stopReason, 'stop')
    const image = { type: 'image', data: 'aW1n', mimeType: 'image/png' }
    const e = await result(
      runtime,
      context(system, { role: 'user', content: [image], timestamp: 3 }),
    )
    assert.equal(e.message.stopReason, 'stop')
    const assertSingleTerminal = (response) => {
      assert.equal(response.events[0].type, 'start')
      assert.equal(
        response.events.filter((e) => e.type === 'done' || e.type === 'error')
          .length,
        1,
      )
    }
    assertSingleTerminal(a)
    assertSingleTerminal(b)
    assertSingleTerminal(c)
    assertSingleTerminal(d)
    assertSingleTerminal(e)
  } finally {
    await runtime.dispose()
    rmSync(home, { recursive: true, force: true })
  }
})
test('digest detects content rewrites and preserves inline tool images and error flag', () => {
  assert.notEqual(
    requestMessages([user('a')])[0].id,
    requestMessages([user('b')])[0].id,
  )
  const msg = {
    role: 'toolResult',
    toolCallId: 'x',
    toolName: 'x',
    timestamp: 1,
    isError: true,
    content: [{ type: 'image', data: 'YWJj', mimeType: 'image/png' }],
  }
  const converted = requestMessages([msg])[0]
  assert.equal(converted.role, 'tool')
  assert.equal(converted.isError, true)
  assert.equal(converted.content[0].data, 'YWJj')
})
test('aborted requests terminate once', async () => {
  const controller = new AbortController()
  controller.abort()
  const runtime = {
    async *stream() {
      throw new Error('cancelled')
    },
  }
  const r = await result(runtime, context(user('hi')), {
    signal: controller.signal,
  })
  assert.equal(r.message.stopReason, 'aborted')
  assert.equal(r.events.at(-1).type, 'error')
})
test('payload replacement, raw events, Unicode and partial stream failure', async () => {
  let seen,
    observed = 0
  const runtime = {
    async *stream(request) {
      seen = request
      yield { type: 'block-start', index: 0, blockType: 'text' }
      yield { type: 'text-delta', index: 0, text: '你好🌏' }
      yield {
        type: 'block-end',
        index: 0,
        block: { type: 'text', text: '你好🌏' },
      }
    },
  }
  const r = await result(runtime, context(user('hi')), {
    onPayload: (p) => ({ ...p, model: 'replacement' }),
    onProviderStreamEvent: () => {
      observed++
    },
  })
  assert.equal(seen.model, 'replacement')
  assert.equal(observed, 3)
  assert.equal(r.message.content[0].text, '你好🌏')
  assert.equal(r.message.stopReason, 'error')
  assert.match(r.message.errorMessage, /without a finish/)
})


test('response instrumentation precedes events and pricing overrides update costs', async () => {
  const order = []
  const pricedModel = {
    ...model,
    cost: { input: 2, output: 3, cacheRead: 4, cacheWrite: 5 },
  }
  const runtime = {
    async *stream() {
      order.push('request')
      yield {
        type: 'usage',
        usage: {
          inputTokens: 1000000,
          outputTokens: 2000000,
          cacheReadTokens: 500000,
          cacheWriteTokens: 200000,
          totalTokens: 3700000,
        },
      }
      yield { type: 'finish', reason: { kind: 'stop' } }
    },
  }
  const stream = streamPi(runtime, pricedModel, context(user('hi')), {
    onPayload() {
      order.push('payload')
    },
    async onResponse(response, receivedModel) {
      assert.deepEqual(response, { status: 200, headers: {} })
      assert.equal(receivedModel, pricedModel)
      await Promise.resolve()
      order.push('response')
    },
    onProviderStreamEvent(event) {
      order.push(event.type)
    },
  })
  const message = await stream.result()
  assert.equal(message.stopReason, 'stop')
  assert.deepEqual(order, ['payload', 'request', 'response', 'usage', 'finish'])
  assert.deepEqual(message.usage.cost, {
    input: 2,
    output: 6,
    cacheRead: 2,
    cacheWrite: 1,
    total: 11,
    totalFromProvider: false,
  })
})

test('setup failure does not report a successful response', async () => {
  let responses = 0
  const r = await result(
    {
      async *stream() {
        throw new Error('startup failed')
      },
    },
    context(user('hi')),
    {
      onResponse() {
        responses++
      },
    },
  )
  assert.equal(r.message.stopReason, 'error')
  assert.equal(responses, 0)
})

test('leading system sections stay in the prompt and empty tool updates disappear', () => {
  const converted = requestMessages([
    system,
    { role: 'system', content: 'Second', sections: { rules: 'Keep it brief' } },
    user('hello'),
    { role: 'system', content: '  ', toolsRemoved: ['bash'] },
    { role: 'system', content: '', sections: { rules: 'Be precise' } },
  ])
  assert.equal(converted.length, 4)
  const split = splitSystem({ messages: converted })
  assert.match(split.system, /Second\n\nKeep it brief/)
  assert.doesNotMatch(split.system, /Updated system prompt section/)
  const transcript = renderTranscript(split.messages)
    .map((b) => (b.type === 'text' ? b.text : ''))
    .join('')
  assert.match(transcript, /Updated system prompt section "rules"/)
  assert.doesNotMatch(transcript, /<system_update>\s*<\/system_update>/)
})

test('timeout and cancellation cannot masquerade as overflow; quota and overflow reach Pi classifiers', async () => {
  assert.equal(mapError(new Error('context deadline exceeded')).code, 'TIMEOUT')
  assert.equal(mapError(new Error('context canceled')).code, 'TRANSPORT')
  assert.equal(
    mapError(new Error('context window limit exceeded')).code,
    'CONTEXT_WINDOW_EXCEEDED',
  )
  assert.equal(
    mapError(new Error('context limit reached')).code,
    'CONTEXT_WINDOW_EXCEEDED',
  )
  assert.equal(mapError(new Error('rate limit reached')).code, 'RATE_LIMIT')
  assert.equal(
    mapError(new Error('You have exceeded your current rate limit')).code,
    'RATE_LIMIT',
  )
  assert.equal(
    mapError(new Error('HTTP 429: You exceeded your API rate limit')).code,
    'RATE_LIMIT',
  )
  assert.equal(
    mapError(new Error('HTTP 429: You exceeded your per-minute rate limit'))
      .code,
    'RATE_LIMIT',
  )
  assert.equal(
    mapError(new Error('context window limit reached')).code,
    'CONTEXT_WINDOW_EXCEEDED',
  )
  assert.equal(
    mapError(new Error('token limit reached')).code,
    'PROVIDER_ERROR',
  )
  assert.equal(mapError(new Error('RESOURCE_EXHAUSTED')).code, 'RATE_LIMIT')
  assert.equal(
    mapError(new Error('HTTP 429 RESOURCE_EXHAUSTED: reason=QUOTA_EXHAUSTED'))
      .code,
    'QUOTA',
  )
  assert.equal(
    mapError(new Error('5-hour usage limit reached')).code,
    'QUOTA',
  )
  assert.equal(
    mapError(new Error('429 RESOURCE_EXHAUSTED: 5-hour usage limit reached'))
      .code,
    'QUOTA',
  )
  assert.equal(
    mapError(
      new JsonRpcRemoteError('session/prompt', {
        code: -32000,
        message: 'Prepaid balance exhausted',
      }),
    ).code,
    'QUOTA',
  )
  assert.equal(
    mapError(
      new JsonRpcRemoteError('session/prompt', {
        code: -32000,
        message: 'Organization spend cap reached',
      }),
    ).code,
    'QUOTA',
  )
  assert.equal(
    mapError(
      new JsonRpcRemoteError('session/prompt', {
        code: -32000,
        message: 'Billing disabled for account',
      }),
    ).code,
    'QUOTA',
  )
  assert.equal(
    mapError(
      new JsonRpcRemoteError('session/prompt', {
        code: -32602,
        message: 'INVALID_ARGUMENT (code 400): Unable to process input image',
      }),
    ).code,
    'INVALID_REQUEST',
  )
  const authErr = mapError(new Error('Authentication required'))
  assert.equal(authErr.code, 'AUTH')
  assert.match(authErr.message, /agy acp --login/)
  const auth401 = mapError(new Error('HTTP 401 UNAUTHENTICATED: token expired'))
  assert.equal(auth401.code, 'AUTH')
  const perm403 = mapError(
    new Error('HTTP 403 PERMISSION_DENIED: Account lacks model access'),
  )
  assert.equal(perm403.code, 'PERMISSION_DENIED')
  assert.doesNotMatch(perm403.message, /Account lacks model access/)
  assert.equal(
    mapError(
      new Error(
        "HTTP 429 RESOURCE_EXHAUSTED: Quota exceeded for quota metric 'requests per minute'",
      ),
    ).code,
    'RATE_LIMIT',
  )
  assert.equal(
    mapError(
      new Error(
        'INVALID_ARGUMENT (code 400): input exceeds maximum number of tokens',
      ),
    ).code,
    'CONTEXT_WINDOW_EXCEEDED',
  )
  const prepaid = await result(
    {
      async *stream() {
        throw mapError(
          new JsonRpcRemoteError('session/prompt', {
            code: -32000,
            message: 'Prepaid balance exhausted',
          }),
        )
      },
    },
    context(user('hi')),
  )
  assert.equal(prepaid.message.errorMessage, 'Antigravity quota exceeded')
  assert.equal(isRetryableAssistantError(prepaid.message), false)
  assert.equal(isContextOverflow(prepaid.message), false)
  const overflow = await result(
    {
      async *stream() {
        throw new LlmError('Input is too large', 'CONTEXT_WINDOW_EXCEEDED')
      },
    },
    context(user('hi')),
  )
  assert.equal(
    overflow.message.errorMessage,
    'context_length_exceeded: Antigravity context window exceeded',
  )
  assert.equal(isContextOverflow(overflow.message), true)
  assert.equal(isRetryableAssistantError(overflow.message), false)

  const quota = await result(
    {
      async *stream() {
        yield {
          type: 'finish',
          reason: {
            kind: 'error',
            failure: {
              message: 'ResourceExhausted: weekly allowance',
              code: 'QUOTA',
            },
          },
        }
      },
    },
    context(user('hi')),
  )
  assert.equal(quota.message.errorMessage, 'Antigravity quota exceeded')
  assert.equal(isRetryableAssistantError(quota.message), false)
  assert.equal(isContextOverflow(quota.message), false)
})

test('an initial aborted finish does not report a synthetic successful response', async () => {
  let responses = 0
  const r = await result(
    {
      async *stream() {
        yield { type: 'finish', reason: { kind: 'aborted' } }
      },
    },
    context(user('hi')),
    {
      signal: AbortSignal.abort(),
      onResponse() {
        responses++
      },
    },
  )
  assert.equal(r.message.stopReason, 'aborted')
  assert.equal(responses, 0)
})


test('a direct provider callback failure closes the runtime iterator and abandons its turn', async () => {
  const home = mkdtempSync(join(tmpdir(), 'pi-callback-'))
  const runtime = new AntigravityRuntime({
    config: { ...DEFAULT_CONFIG, command: fakeAgy, home, requireDoorstop: false },
    spawnAcp: spawnFakeAcp,
    runCommand: async () => ({ code: 0, stdout: '1.5.29', stderr: '' }),
    log: { info() {}, warn() {} },
    onModelsChanged() {},
  })
  try {
    const { message } = await result(runtime, context(system, user('CALL bash {"command":"pwd"}')), {
      ...options, onProviderStreamEvent() { throw new Error('callback failed 503 context_length_exceeded secret_leak') },
    })
    assert.equal(message.stopReason, 'error')
    assert.match(message.errorMessage, /callback failed/)
    assert.doesNotMatch(message.errorMessage, /503|context_length_exceeded|secret_leak/)
    assert.equal(isRetryableAssistantError(message), false)
    assert.equal(isContextOverflow(message), false)
    assert.equal(runtime.status().activeTurns, 0)
    assert.equal(runtime.conversations.get(options.sessionId).turn, undefined)
  } finally {
    await runtime.dispose()
    rmSync(home, { recursive: true, force: true })
  }
})

test('onPayload preserves routing metadata, inherits omitted tools, keeps empty tools, and rejects invalid payloads', async () => {
  const seen = []
  const runtime = {
    async *stream(request) {
      seen.push(request)
      yield { type: 'finish', reason: { kind: 'stop' } }
    },
  }
  const controller = new AbortController()
  const toolDef = { name: 'bash', description: 'run', parameters: { type: 'object' } }
  const ctx = {
    messages: [
      { role: 'system', content: 'sys', toolsAdded: [toolDef] },
      user('hi'),
    ],
  }
  await result(runtime, ctx, {
    sessionId: 'sess-1',
    signal: controller.signal,
    onPayload: (p) => ({ model: 'custom-model', messages: p.messages }),
  })
  assert.equal(seen[0].sessionId, 'sess-1')
  assert.equal(seen[0].signal, controller.signal)
  assert.equal(seen[0].tools.length, 1)

  await result(runtime, ctx, {
    sessionId: 'sess-2',
    signal: controller.signal,
    onPayload: (p) => ({ model: 'custom-model', messages: p.messages, tools: [] }),
  })
  assert.equal(seen[1].sessionId, 'sess-2')
  assert.deepEqual(seen[1].tools, [])

  const badNull = await result(runtime, ctx, { onPayload: () => null })
  assert.equal(badNull.message.stopReason, 'error')
  assert.match(badNull.message.errorMessage, /payload object/)

  const badModel = await result(runtime, ctx, { onPayload: () => ({ model: '', messages: [] }) })
  assert.equal(badModel.message.stopReason, 'error')
  assert.match(badModel.message.errorMessage, /non-empty string model/)

  const badMessages = await result(runtime, ctx, { onPayload: () => ({ model: 'm', messages: 'nope' }) })
  assert.equal(badMessages.message.stopReason, 'error')
  assert.match(badMessages.message.errorMessage, /messages array/)

  const beforeInvalidCount = seen.length
  const circularParams = {}
  circularParams.self = circularParams
  const invalidCases = [
    {
      name: 'null message entry',
      payload: { model: 'm', messages: [null] },
      pattern: /messages entries must be objects/,
    },
    {
      name: 'null content block',
      payload: { model: 'm', messages: [{ role: 'user', content: [null] }] },
      pattern: /valid content blocks/,
    },
    {
      name: 'non-string text block',
      payload: {
        model: 'm',
        messages: [{ role: 'user', content: [{ type: 'text', text: 123 }] }],
      },
      pattern: /valid content blocks/,
    },
    {
      name: 'tool-call block missing arguments',
      payload: {
        model: 'm',
        messages: [
          {
            role: 'assistant',
            source: { kind: 'model', provider: 'antigravity-acp' },
            content: [{ type: 'tool-call', id: 'c1', name: 't' }],
          },
        ],
      },
      pattern: /valid content blocks/,
    },
    {
      name: 'image block missing mimeType',
      payload: {
        model: 'm',
        messages: [{ role: 'user', content: [{ type: 'image', data: 'AA==' }] }],
      },
      pattern: /valid content blocks/,
    },
    {
      name: 'unknown content block type',
      payload: {
        model: 'm',
        messages: [{ role: 'user', content: [{ type: 'unknown', text: 'x' }] }],
      },
      pattern: /valid content blocks/,
    },
    {
      name: 'assistant message missing source',
      payload: { model: 'm', messages: [{ role: 'assistant', content: [] }] },
      pattern: /assistant message must include a source object/,
    },
    {
      name: 'assistant message non-string source.kind',
      payload: {
        model: 'm',
        messages: [
          { role: 'assistant', source: { kind: 1, provider: 'antigravity-acp' }, content: [] },
        ],
      },
      pattern: /assistant message must include a source object/,
    },
    {
      name: 'assistant message non-string source.provider',
      payload: {
        model: 'm',
        messages: [
          { role: 'assistant', source: { kind: 'model', provider: null }, content: [] },
        ],
      },
      pattern: /assistant message must include a source object/,
    },
    {
      name: 'invalid message role',
      payload: { model: 'm', messages: [{ role: 'bogus', content: [] }] },
      pattern: /message role/,
    },
    {
      name: 'missing toolCallId on tool message',
      payload: { model: 'm', messages: [{ role: 'tool', content: [] }] },
      pattern: /toolCallId/,
    },
    {
      name: 'null tool entry',
      payload: { model: 'm', messages: [], tools: [null] },
      pattern: /tools entries must be objects/,
    },
    {
      name: 'undefined tool parameters',
      payload: {
        model: 'm',
        messages: [],
        tools: [{ name: 't', description: '', parameters: undefined }],
      },
      pattern: /object parameters/,
    },
    {
      name: 'circular tool parameters',
      payload: {
        model: 'm',
        messages: [],
        tools: [{ name: 't', description: '', parameters: circularParams }],
      },
      pattern: /JSON-serializable/,
    },
    {
      name: 'BigInt tool parameters',
      payload: {
        model: 'm',
        messages: [],
        tools: [{ name: 't', description: '', parameters: { n: 1n } }],
      },
      pattern: /JSON-serializable/,
    },
  ]
  for (const c of invalidCases) {
    const r = await result(runtime, ctx, { onPayload: () => c.payload })
    assert.equal(r.message.stopReason, 'error', c.name)
    assert.match(r.message.errorMessage, c.pattern, c.name)
  }
  assert.equal(seen.length, beforeInvalidCount)
})

test('streamPi aligns prompt usage with live context occupancy, prevents false overflow, and preserves genuine overflow and raw lastTurn accounting', async () => {
  const home = mkdtempSync(join(tmpdir(), 'pi-usage-cost-'))
  const runtime = new AntigravityRuntime({
    config: { ...DEFAULT_CONFIG, command: fakeAgy, home, requireDoorstop: false },
    spawnAcp: spawnFakeAcp,
    runCommand: async () => ({ code: 0, stdout: '1.5.29', stderr: '' }),
    log: { info() {}, warn() {} },
    onModelsChanged() {},
  })
  const pricedModel = {
    ...model,
    cost: { input: 2, output: 4, cacheRead: 0.5, cacheWrite: 0 },
  }
  try {
    const first = user('CALL bash {"command":"pwd"}\nUSAGEUPD 848')
    const step1 = await result(runtime, context(system, first), options, pricedModel)
    assert.equal(step1.message.stopReason, 'toolUse', step1.message.errorMessage)
    assert.equal(step1.message.usage.totalTokens, 0)
    assert.equal(step1.message.usage.cost.total, 0)

    const call = step1.message.content.find((b) => b.type === 'toolCall')
    const toolMsg = {
      role: 'toolResult',
      toolCallId: call.id,
      toolName: 'bash',
      content: [{ type: 'text', text: '/tmp/pi' }],
      isError: false,
      timestamp: 2,
    }
    const step2 = await result(
      runtime,
      context(system, first, step1.message, toolMsg),
      options,
      pricedModel,
    )
    assert.equal(step2.message.stopReason, 'stop')
    assert.equal(step2.message.usage.input, 494)
    assert.equal(step2.message.usage.output, 50)
    assert.equal(step2.message.usage.cacheRead, 329)
    assert.equal(step2.message.usage.totalTokens, 848)
    assert.equal(calculateContextTokens(step2.message.usage), 848)
    assert.equal(runtime.status().lastTurn.usage.inputTokens, 600)
    assert.equal(runtime.status().lastTurn.usage.cachedReadTokens, 400)
    assert.ok(Math.abs(step2.message.usage.cost.input - 0.000988) < 1e-12)
    assert.ok(Math.abs(step2.message.usage.cost.output - 0.0002) < 1e-12)
    assert.ok(Math.abs(step2.message.usage.cost.cacheRead - 0.0001645) < 1e-12)
    assert.equal(step2.message.usage.cost.cacheWrite, 0)
    assert.ok(Math.abs(step2.message.usage.cost.total - 0.0013525) < 1e-12)

    // Issue #47: tool-heavy turn with cumulative input+cacheRead > 512,000 but live occupancy 76,210
    // must NOT trip Pi's silent isContextOverflow(message, 512_000).
    const heavyPrompt = user(
      'CALL bash {"command":"pwd"}\nUSAGEUPD 76210\nUSAGE {"inputTokens":212702,"outputTokens":4200,"cachedReadTokens":1073152,"cachedWriteTokens":0,"totalTokens":1290054}',
    )
    const heavyOpts = { sessionId: 'pi-issue-47' }
    const heavyStep1 = await result(runtime, context(system, heavyPrompt), heavyOpts)
    assert.equal(heavyStep1.message.stopReason, 'toolUse')
    const heavyCall = heavyStep1.message.content.find((b) => b.type === 'toolCall')
    const heavyTool = {
      role: 'toolResult',
      toolCallId: heavyCall.id,
      toolName: 'bash',
      content: [{ type: 'text', text: 'ok' }],
      isError: false,
      timestamp: 2,
    }
    const heavyStep2 = await result(
      runtime,
      context(system, heavyPrompt, heavyStep1.message, heavyTool),
      heavyOpts,
    )
    assert.equal(heavyStep2.message.stopReason, 'stop')
    assert.equal(heavyStep2.message.usage.input, 12_259)
    assert.equal(heavyStep2.message.usage.cacheRead, 61_851)
    assert.equal(heavyStep2.message.usage.totalTokens, 76_210)
    assert.equal(calculateContextTokens(heavyStep2.message.usage), 76_210)
    assert.equal(isContextOverflow(heavyStep2.message, 512_000), false)
    assert.equal(runtime.status().lastTurn.usage.inputTokens, 212_702)
    assert.equal(runtime.status().lastTurn.usage.cachedReadTokens, 1_073_152)

    // Genuine silent overflow (live occupancy 550,000 > 512,000) must still trigger isContextOverflow.
    const realOverflow = await result(
      runtime,
      context(
        system,
        user(
          'USAGEUPD 550000\nUSAGE {"inputTokens":200000,"outputTokens":500,"cachedReadTokens":1000000,"cachedWriteTokens":0,"totalTokens":1200500}',
        ),
      ),
      { sessionId: 'pi-real-overflow' },
    )
    assert.equal(realOverflow.message.stopReason, 'stop')
    assert.equal(realOverflow.message.usage.totalTokens, 550_000)
    assert.equal(
      realOverflow.message.usage.input +
        realOverflow.message.usage.cacheRead +
        realOverflow.message.usage.output,
      550_000,
    )
    assert.equal(isContextOverflow(realOverflow.message, 512_000), true)
  } finally {
    await runtime.dispose()
    rmSync(home, { recursive: true, force: true })
  }
})

test('streamPi forwards xhigh and max reasoning levels and runtime clamps them to offered efforts', async () => {
  const seen = []
  const captureRuntime = {
    async *stream(request) {
      seen.push(request.reasoningEffort)
      yield { type: 'finish', reason: { kind: 'stop' } }
    },
  }
  await result(captureRuntime, context(user('a')), { reasoning: 'off' })
  await result(captureRuntime, context(user('b')), { reasoning: 'minimal' })
  await result(captureRuntime, context(user('c')), { reasoning: 'xhigh' })
  await result(captureRuntime, context(user('d')), { reasoning: 'max' })
  assert.deepEqual(seen, [undefined, 'low', 'xhigh', 'max'])

  const home = mkdtempSync(join(tmpdir(), 'pi-effort-clamp-'))
  const runtime = new AntigravityRuntime({
    config: { ...DEFAULT_CONFIG, command: fakeAgy, home, requireDoorstop: false },
    spawnAcp: spawnFakeAcp,
    runCommand: async () => ({ code: 0, stdout: '1.5.29', stderr: '' }),
    log: { info() {}, warn() {} },
    onModelsChanged() {},
  })
  try {
    const rXhigh = await result(
      runtime,
      context(system, user('hello xhigh')),
      { sessionId: 'clamp-xhigh', reasoning: 'xhigh' },
    )
    assert.equal(rXhigh.message.stopReason, 'stop', rXhigh.message.errorMessage)
    assert.match(
      rXhigh.message.content.find((b) => b.type === 'text').text,
      /^echo:gemini-4-argon:high:/,
    )

    const rMax = await result(
      runtime,
      context(system, user('hello max')),
      { sessionId: 'clamp-max', reasoning: 'max' },
    )
    assert.equal(rMax.message.stopReason, 'stop', rMax.message.errorMessage)
    assert.match(
      rMax.message.content.find((b) => b.type === 'text').text,
      /^echo:gemini-4-argon:high:/,
    )
  } finally {
    await runtime.dispose()
    rmSync(home, { recursive: true, force: true })
  }
})

test('streamPi derives ephemeral from cacheRetention/disableContinuation and re-stamps metadata after onPayload mutation or replacement', async () => {
  const seen = []
  const captureRuntime = {
    async *stream(request) {
      seen.push(request)
      yield { type: 'finish', reason: { kind: 'stop' } }
    },
  }
  const controller = new AbortController()
  const ctx = context(user('hi'))

  await result(captureRuntime, ctx, {
    sessionId: 's-persistent',
    signal: controller.signal,
    cacheRetention: 'short',
  })
  assert.equal(seen[0].ephemeral, false)
  assert.equal(seen[0].sessionId, 's-persistent')
  assert.equal(seen[0].signal, controller.signal)

  await result(captureRuntime, ctx, {
    sessionId: 's-cache-none',
    signal: controller.signal,
    cacheRetention: 'none',
    onPayload: (payload) => {
      // In-place mutation returning undefined must not strip harness-owned fields.
      payload.sessionId = 'tampered'
      payload.signal = undefined
      payload.ephemeral = false
    },
  })
  assert.equal(seen[1].ephemeral, true)
  assert.equal(seen[1].sessionId, 's-cache-none')
  assert.equal(seen[1].signal, controller.signal)

  await result(captureRuntime, ctx, {
    sessionId: 's-disable-cont',
    signal: controller.signal,
    disableContinuation: true,
    onPayload: (payload) => ({
      model: payload.model,
      messages: payload.messages,
      sessionId: 'tampered-replacement',
      signal: undefined,
      ephemeral: false,
    }),
  })
  assert.equal(seen[2].ephemeral, true)
  assert.equal(seen[2].sessionId, 's-disable-cont')
  assert.equal(seen[2].signal, controller.signal)

  const badInPlaceModel = await result(captureRuntime, ctx, {
    onPayload: (payload) => {
      payload.model = ''
    },
  })
  assert.equal(badInPlaceModel.message.stopReason, 'error')
  assert.match(badInPlaceModel.message.errorMessage, /non-empty string model/)

  const badInPlaceMessages = await result(captureRuntime, ctx, {
    onPayload: (payload) => {
      payload.messages = 'not-an-array'
    },
  })
  assert.equal(badInPlaceMessages.message.stopReason, 'error')
  assert.match(badInPlaceMessages.message.errorMessage, /messages array/)

  const abortOpts = { signal: controller.signal }
  controller.abort()
  const abortedAfterMutate = await result(
    {
      async *stream() {
        abortOpts.signal = undefined
        throw new Error('aborted during stream')
      },
    },
    ctx,
    abortOpts,
  )
  assert.equal(abortedAfterMutate.message.stopReason, 'aborted')
})

test('streamPi enforces unified SQLite/RPC parity and real Pi retry/overflow predicates across exceptions and finish.failure', async () => {
  const cases = [
    {
      name: '429 short-window rate limit',
      sqlite: '{"error":{"code":429,"status":"RESOURCE_EXHAUSTED","message":"Quota exceeded, retry shortly","details":[{"retryDelay":"10s"}]}}',
      rpc: new JsonRpcRemoteError('session/prompt', {
        code: -32000,
        message: 'rate limit',
        data: { code: 429, status: 'RESOURCE_EXHAUSTED', retryDelay: '10s' },
      }),
      reachedModel: false,
      expectedCode: 'RATE_LIMIT',
      retryable: true,
      overflow: false,
    },
    {
      name: '503 took too long',
      sqlite: '503 took too long',
      rpc: new JsonRpcRemoteError('session/prompt', {
        code: -32000,
        message: '503 took too long',
      }),
      reachedModel: false,
      expectedCode: 'SERVER',
      retryable: true,
      overflow: false,
    },
    {
      name: 'deadline / RPC timeout',
      sqlite: 'context deadline exceeded',
      rpc: new Error('session/prompt: no response within 120000ms'),
      reachedModel: false,
      expectedCode: 'TIMEOUT',
      retryable: true,
      overflow: false,
    },
    {
      name: '404 before reaching model',
      sqlite: 'HTTP 404 NOT_FOUND',
      rpc: new JsonRpcRemoteError('session/prompt', {
        code: 404,
        message: 'not found',
        data: { status: 'NOT_FOUND' },
      }),
      reachedModel: false,
      expectedCode: 'UNKNOWN_MODEL',
      retryable: false,
      overflow: false,
    },
    {
      name: '404 after reaching model',
      sqlite: 'HTTP 404 NOT_FOUND',
      rpc: new JsonRpcRemoteError('session/prompt', {
        code: 404,
        message: 'stream lost',
        data: { status: 'NOT_FOUND' },
      }),
      reachedModel: true,
      expectedCode: 'SERVER',
      retryable: true,
      overflow: false,
    },
    {
      name: 'hard quota',
      sqlite: '{"error":{"code":429,"status":"RESOURCE_EXHAUSTED","details":[{"reason":"QUOTA_EXHAUSTED","metadata":{"quotaResetDelay":"2h"}}]}}',
      rpc: new JsonRpcRemoteError('session/prompt', {
        code: -32000,
        message: 'quota',
        data: { status: 'RESOURCE_EXHAUSTED', details: [{ reason: 'QUOTA_EXHAUSTED', metadata: { quotaResetDelay: '2h' } }] },
      }),
      reachedModel: false,
      expectedCode: 'QUOTA',
      retryable: false,
      overflow: false,
    },
    {
      name: 'confirmed overflow / native truncation',
      sqlite: 'agent executor error: could not convert a single message before hitting truncation',
      rpc: new JsonRpcRemoteError('session/prompt', {
        code: 400,
        message: 'Input exceeds the maximum number of tokens',
      }),
      reachedModel: false,
      expectedCode: 'CONTEXT_WINDOW_EXCEEDED',
      retryable: false,
      overflow: true,
    },
    {
      name: '403 permission denied',
      sqlite: '503 UNAVAILABLE wrapper: HTTP 403 PERMISSION_DENIED: secret',
      rpc: new JsonRpcRemoteError('session/prompt', {
        code: 403,
        message: 'PERMISSION_DENIED: private account detail',
      }),
      reachedModel: false,
      expectedCode: 'PERMISSION_DENIED',
      retryable: false,
      overflow: false,
    },
    {
      name: 'unknown error containing 500 and unterminated',
      sqlite: 'Agent execution terminated due to error. row 500 unterminated string',
      rpc: new JsonRpcRemoteError('session/prompt', {
        code: -32000,
        message: 'row 500 unterminated string',
      }),
      reachedModel: false,
      expectedCode: 'PROVIDER_ERROR',
      retryable: false,
      overflow: false,
    },
  ]

  for (const c of cases) {
    const fromSqlite = classifyStepErrorPayload(c.sqlite, c.reachedModel)
    const fromRpc = mapError(c.rpc, { reachedModel: c.reachedModel })
    assert.equal(fromSqlite?.code, c.expectedCode, `${c.name} sqlite code`)
    assert.equal(fromRpc.code, c.expectedCode, `${c.name} rpc code`)

    // 1. Thrown LlmError path
    const viaThrow = await result(
      {
        async *stream() {
          throw fromRpc
        },
      },
      context(user('hi')),
    )
    assert.equal(viaThrow.message.stopReason, 'error', `${c.name} throw stopReason`)
    assert.equal(
      isRetryableAssistantError(viaThrow.message),
      c.retryable,
      `${c.name} throw isRetryableAssistantError (${viaThrow.message.errorMessage})`,
    )
    assert.equal(
      isContextOverflow(viaThrow.message),
      c.overflow,
      `${c.name} throw isContextOverflow (${viaThrow.message.errorMessage})`,
    )

    // 2. finish.reason.failure path (even with poisoned raw failure.message)
    const viaFinish = await result(
      {
        async *stream() {
          yield {
            type: 'finish',
            reason: {
              kind: 'error',
              failure: {
                code: c.expectedCode,
                message: 'raw 500 unterminated ResourceExhausted secret_prompt',
              },
            },
          }
        },
      },
      context(user('hi')),
    )
    assert.equal(viaFinish.message.stopReason, 'error', `${c.name} finish stopReason`)
    assert.doesNotMatch(viaFinish.message.errorMessage ?? '', /secret_prompt|unterminated/)
    assert.equal(
      isRetryableAssistantError(viaFinish.message),
      c.retryable,
      `${c.name} finish isRetryableAssistantError (${viaFinish.message.errorMessage})`,
    )
    assert.equal(
      isContextOverflow(viaFinish.message),
      c.overflow,
      `${c.name} finish isContextOverflow (${viaFinish.message.errorMessage})`,
    )
  }

  // Empty response (both thrown LlmError and finish.failure) is retryable.
  for (const mode of ['throw', 'finish']) {
    const emptyRes = await result(
      {
        async *stream() {
          if (mode === 'throw') {
            throw new LlmError('empty', 'EMPTY_RESPONSE')
          }
          yield {
            type: 'finish',
            reason: { kind: 'error', failure: { code: 'EMPTY_RESPONSE', message: 'empty' } },
          }
        },
      },
      context(user('hi')),
    )
    assert.equal(emptyRes.message.stopReason, 'error')
    assert.equal(isRetryableAssistantError(emptyRes.message), true)
    assert.equal(isContextOverflow(emptyRes.message), false)
  }

  // Generic 413 without confirmed token budget is INVALID_REQUEST, not context overflow;
  // short-window 429, gRPC DeadlineExceeded, 404 case-insensitivity, numeric prefixes, and connection interruptions.
  for (const checkCase of [
    { msg: 'HTTP 413: message too long', expectedCode: 'INVALID_REQUEST', retryable: false, overflow: false },
    { msg: 'HTTP 413: input too long (maximum upload size 8 MiB)', expectedCode: 'INVALID_REQUEST', retryable: false, overflow: false },
    { msg: 'HTTP 413: input exceeds maximum upload size of 8 MiB', expectedCode: 'INVALID_REQUEST', retryable: false, overflow: false },
    { msg: 'HTTP 429 quota exceeded per minute', expectedCode: 'RATE_LIMIT', retryable: true, overflow: false },
    { msg: '429 concurrent quota exceeded', expectedCode: 'RATE_LIMIT', retryable: true, overflow: false },
    { msg: 'HTTP 429: generate_content_requests_per_minute', expectedCode: 'RATE_LIMIT', retryable: true, overflow: false },
    { msg: '429 tokens-per-minute quota', expectedCode: 'RATE_LIMIT', retryable: true, overflow: false },
    { msg: 'rpc error: code = DeadlineExceeded desc = deadline exceeded', expectedCode: 'TIMEOUT', retryable: true, overflow: false },
    { msg: 'connection interrupted', expectedCode: 'TRANSPORT', retryable: true, overflow: false },
    { msg: 'HTTP 404 Not Found', reachedModel: true, expectedCode: 'SERVER', retryable: true, overflow: false },
    { msg: 'HTTP 404 Not Found', reachedModel: false, expectedCode: 'UNKNOWN_MODEL', retryable: false, overflow: false },
    { msg: '{"code":5001}', expectedCode: 'PROVIDER_ERROR', retryable: false, overflow: false },
    { msg: '{"code":4290}', expectedCode: 'PROVIDER_ERROR', retryable: false, overflow: false },
  ]) {
    const mapped = mapError(new Error(checkCase.msg), { reachedModel: checkCase.reachedModel })
    assert.equal(mapped.code, checkCase.expectedCode, checkCase.msg)
    const r = await result(
      {
        async *stream() {
          throw mapped
        },
      },
      context(user('hi')),
    )
    assert.equal(r.message.stopReason, 'error', checkCase.msg)
    assert.equal(isRetryableAssistantError(r.message), checkCase.retryable, checkCase.msg)
    assert.equal(isContextOverflow(r.message), checkCase.overflow, checkCase.msg)
  }

  // Numeric data.status (429 / 503) with generic -32603 maps to retryable non-overflow Pi errors.
  for (const numCase of [
    { status: 429, expectedCode: 'RATE_LIMIT' },
    { status: 503, expectedCode: 'SERVER' },
  ]) {
    const mapped = mapError(
      new JsonRpcRemoteError('session/prompt', {
        code: -32603,
        message: 'internal error',
        data: { status: numCase.status },
      }),
    )
    assert.equal(mapped.code, numCase.expectedCode)
    const r = await result(
      {
        async *stream() {
          throw mapped
        },
      },
      context(user('hi')),
    )
    assert.equal(r.message.stopReason, 'error')
    assert.equal(isRetryableAssistantError(r.message), true, `status ${numCase.status}`)
    assert.equal(isContextOverflow(r.message), false, `status ${numCase.status}`)
  }

  // invalid_image kind explicitly reports unsupported image and never triggers retry or overflow.
  for (const via of ['throw', 'finish']) {
    const imgRes = await result(
      {
        async *stream() {
          if (via === 'throw') {
            throw new LlmError('raw image detail', 'INVALID_REQUEST', {
              kind: 'invalid_image',
              disposition: 'permanent',
            })
          }
          yield {
            type: 'finish',
            reason: {
              kind: 'error',
              failure: { code: 'INVALID_REQUEST', kind: 'invalid_image', message: 'raw' },
            },
          }
        },
      },
      context(user('hi')),
    )
    assert.equal(imgRes.message.stopReason, 'error')
    assert.match(imgRes.message.errorMessage, /unsupported image/i)
    assert.equal(isRetryableAssistantError(imgRes.message), false)
    assert.equal(isContextOverflow(imgRes.message), false)
  }

  // Explicit abort (AbortError, finish.aborted, and failure code/disposition aborted) never triggers retry or overflow.
  const abortErrRes = await result(
    {
      async *stream() {
        const err = new Error('cancelled')
        err.name = 'AbortError'
        throw err
      },
    },
    context(user('hi')),
  )
  assert.equal(abortErrRes.message.stopReason, 'aborted')
  assert.equal(isRetryableAssistantError(abortErrRes.message), false)
  assert.equal(isContextOverflow(abortErrRes.message), false)

  for (const failure of [
    { code: 'ABORTED', message: 'cancelled' },
    { code: 'PROVIDER_ERROR', disposition: 'aborted', message: 'cancelled' },
  ]) {
    const failureAborted = await result(
      {
        async *stream() {
          yield { type: 'finish', reason: { kind: 'error', failure } }
        },
      },
      context(user('hi')),
    )
    assert.equal(failureAborted.message.stopReason, 'aborted')
    assert.equal(failureAborted.message.errorMessage, 'Request aborted')
    assert.equal(isRetryableAssistantError(failureAborted.message), false)
    assert.equal(isContextOverflow(failureAborted.message), false)
  }

  // Empty/aborted tool-calls hook failure must classify as callback failure, not context overflow.
  for (const aborted of [false, true]) {
    const controller = new AbortController()
    if (aborted) controller.abort()
    const hookErr = await result(
      {
        async *stream() {
          yield { type: 'finish', reason: { kind: 'tool-calls' } }
        },
      },
      context(user('hi')),
      {
        signal: aborted ? controller.signal : undefined,
        onProviderStreamEvent() {
          throw new Error('context_length_exceeded')
        },
      },
    )
    assert.equal(hookErr.message.stopReason, aborted ? 'aborted' : 'error')
    assert.equal(
      hookErr.message.errorMessage,
      aborted ? 'Request aborted' : 'Antigravity extension callback failed',
    )
    assert.equal(isRetryableAssistantError(hookErr.message), false)
    assert.equal(isContextOverflow(hookErr.message), false)
  }

  // Distinct empty_request kind maps safely without triggering retry or overflow predicates.
  for (const mode of ['throw', 'finish']) {
    const emptyReqRes = await result(
      {
        async *stream() {
          if (mode === 'throw') {
            throw new LlmError('empty prompt', 'INVALID_REQUEST', {
              kind: 'empty_request',
              disposition: 'permanent',
            })
          }
          yield {
            type: 'finish',
            reason: {
              kind: 'error',
              failure: {
                code: 'INVALID_REQUEST',
                kind: 'empty_request',
                disposition: 'permanent',
                message: 'empty prompt',
              },
            },
          }
        },
      },
      context(user('hi')),
    )
    assert.equal(emptyReqRes.message.stopReason, 'error')
    assert.match(emptyReqRes.message.errorMessage, /empty request/i)
    assert.equal(isRetryableAssistantError(emptyReqRes.message), false)
    assert.equal(isContextOverflow(emptyReqRes.message), false)
  }
})

test('actual Pi AgentSession retry flow retries transient 503 omitting failed attempt and halts immediately on permanent errors', async () => {
  const agentDir = mkdtempSync(join(tmpdir(), 'pi-agent-retry-'))
  const home = mkdtempSync(join(tmpdir(), 'pi-agy-retry-flow-'))
  let attemptCount = 0
  const runtime = new AntigravityRuntime({
    config: { ...DEFAULT_CONFIG, command: fakeAgy, home, requireDoorstop: false },
    spawnAcp: spawnFakeAcp,
    runCommand: async () => ({ code: 0, stdout: '1.5.29', stderr: '' }),
    log: { info() {}, warn() {} },
    onModelsChanged() {},
  })
  let session
  try {
    const modelRuntime = await ModelRuntime.create({
      authPath: join(agentDir, 'auth.json'),
      modelsPath: join(agentDir, 'models.json'),
    })
    let forcePermanentError = false
    modelRuntime.registerProvider('antigravity-acp', {
      baseUrl: 'acp://local',
      apiKey: 'local-agy',
      api: 'antigravity-acp',
      models: [
        {
          id: 'gemini-4-argon',
          name: 'Gemini 4 Argon',
          reasoning: false,
          input: ['text'],
          cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
          contextWindow: 1_000_000,
          maxTokens: 65_536,
        },
      ],
      streamSimple(m, ctx, opts) {
        attemptCount++
        if (forcePermanentError) {
          return streamPi(
            {
              async *stream() {
                throw mapError(
                  new JsonRpcRemoteError('session/prompt', {
                    code: -32000,
                    message: 'row 500 unterminated string',
                  }),
                )
              },
            },
            m,
            ctx,
            opts,
          )
        }
        if (attemptCount === 1) {
          // First attempt hits a hidden SQLite 503 via real AntigravityRuntime + fake-agy.
          return streamPi(
            runtime,
            m,
            {
              messages: [
                {
                  role: 'user',
                  content: 'STEP 17 UNAVAILABLE (code 503): Service temporarily unavailable\nSTOP end_turn',
                  timestamp: Date.now(),
                },
              ],
            },
            opts,
          )
        }
        return streamPi(runtime, m, ctx, opts)
      },
    })

    const settingsManager = SettingsManager.inMemory({
      retry: { enabled: true, maxRetries: 2, baseDelayMs: 5, maxAgentDelayMs: 10 },
    })
    const sessionManager = SessionManager.inMemory()
    const resourceLoader = new DefaultResourceLoader({
      cwd: agentDir,
      agentDir,
      settingsManager,
      noExtensions: true,
      noSkills: true,
      noPromptTemplates: true,
      noThemes: true,
    })
    await resourceLoader.reload()

    const created = await createAgentSession({
      cwd: agentDir,
      agentDir,
      modelRuntime,
      model: modelRuntime.getModel('antigravity-acp', 'gemini-4-argon'),
      thinkingLevel: 'off',
      noTools: 'all',
      settingsManager,
      sessionManager,
      resourceLoader,
    })
    session = created.session

    const events = []
    session.subscribe((ev) => events.push(ev))

    // 1. Transient 503 -> Pi retries once, omits failed attempt from projection, and succeeds.
    await session.prompt('hello after retry')
    assert.equal(attemptCount, 2)
    const retryStart = events.find((e) => e.type === 'auto_retry_start')
    const retryEnd = events.find((e) => e.type === 'auto_retry_end')
    assert.ok(retryStart, 'expected auto_retry_start for transient 503')
    assert.equal(retryStart.attempt, 1)
    assert.ok(retryEnd && retryEnd.success === true, 'expected auto_retry_end success')
    const projectedAssistants = sessionManager
      .buildSessionProjection()
      .messages.filter((m) => m.role === 'assistant')
    assert.equal(projectedAssistants.length, 1)
    assert.equal(projectedAssistants[0].stopReason, 'stop')

    // 2. Unknown error containing "500 unterminated" -> Pi does NOT retry and halts on attempt 1.
    events.length = 0
    const callsBeforePerm = attemptCount
    forcePermanentError = true
    await session.prompt('trigger non-retryable')
    assert.equal(attemptCount - callsBeforePerm, 1)
    assert.equal(events.some((e) => e.type === 'auto_retry_start'), false)
    const finalAssistant = session.state.messages
      .filter((m) => m.role === 'assistant')
      .at(-1)
    assert.equal(finalAssistant.stopReason, 'error')
    assert.doesNotMatch(finalAssistant.errorMessage, /500|unterminated/)
  } finally {
    session?.dispose()
    await runtime.dispose()
    rmSync(agentDir, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 })
    rmSync(home, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 })
  }
})

test('worker exit excludes stderr from decision/logs and failed model switch cools down target options.model', async (t) => {
  // 1. AcpProcess exit with poisoned stderr (401/QUOTA_EXHAUSTED) stays TRANSPORT and logs no raw stderr.
  const home = mkdtempSync(join(tmpdir(), 'pi-acp-stderr-'))
  const warnings = []
  let childExited
  const runtime = new AntigravityRuntime({
    config: { ...DEFAULT_CONFIG, command: fakeAgy, home, requireDoorstop: false },
    spawnAcp: () => {
      const stdin = new PassThrough()
      const stdout = new PassThrough()
      childExited = Promise.withResolvers()
      stdin.on('data', (chunk) => {
        for (const line of chunk.toString('utf8').split('\n').filter(Boolean)) {
          const msg = JSON.parse(line)
          if (msg.method === 'initialize') {
            stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: msg.id, result: { protocolVersion: 1 } })}\n`)
          } else if (msg.method === 'session/new') {
            stdout.write(
              `${JSON.stringify({
                jsonrpc: '2.0',
                id: msg.id,
                result: {
                  sessionId: 's-stderr',
                  configOptions: [
                    { id: 'model', type: 'select', currentValue: 'gemini-4-argon', options: [{ value: 'gemini-4-argon' }, { value: 'gemini-4-neon' }] },
                  ],
                },
              })}\n`,
            )
          } else if (msg.method === 'session/prompt') {
            queueMicrotask(() => childExited.resolve({ code: 1, signal: null }))
          }
        }
      })
      return {
        stdin,
        stdout,
        exited: childExited.promise,
        terminate() {},
        stderrTail: () => '401 UNAUTHENTICATED QUOTA_EXHAUSTED SECRET_PROMPT_TEXT',
      }
    },
    runCommand: async () => ({ code: 0, stdout: '1.5.29', stderr: '' }),
    log: { info() {}, warn(m) { warnings.push(m) } },
    onModelsChanged() {},
  })
  try {
    const exitRes = await result(runtime, context(user('hi')))
    assert.equal(exitRes.message.stopReason, 'error')
    assert.equal(isRetryableAssistantError(exitRes.message), true)
    assert.doesNotMatch(exitRes.message.errorMessage, /401|QUOTA|SECRET_PROMPT_TEXT/)
    assert.equal(warnings.some((w) => /SECRET_PROMPT_TEXT|UNAUTHENTICATED|QUOTA/.test(w)), false)
  } finally {
    await runtime.dispose()
    rmSync(home, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 })
  }

  // 2. Failed model switch (argon -> neon) applies retryDelay cooldown to target options.model (neon), not session.model (argon).
  const home2 = mkdtempSync(join(tmpdir(), 'pi-switch-cool-'))
  let nowMs = 1_000
  const rt2 = new AntigravityRuntime({
    config: { ...DEFAULT_CONFIG, command: fakeAgy, home: home2, requireDoorstop: false },
    spawnAcp: spawnFakeAcp,
    runCommand: async () => ({ code: 0, stdout: '1.5.29', stderr: '' }),
    monotonicNow: () => nowMs,
    log: { info() {}, warn() {} },
    onModelsChanged() {},
  })
  try {
    // Turn 1 establishes session on gemini-4-argon.
    for await (const _c of rt2.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-SWITCH-COOL',
      messages: [{ id: 'u1', role: 'user', content: [{ type: 'text', text: 'hi' }] }],
    })) {}

    // Switch to gemini-4-neon fails in setConfigOption with 429 retryDelay 60s.
    const origSetConfig = AcpProcess.prototype.setConfigOption
    const setConfigMock = t.mock.method(
      AcpProcess.prototype,
      'setConfigOption',
      async function (sid, cfgId, val, onOptions) {
        if (cfgId === 'model' && val === 'gemini-4-neon') {
          throw new JsonRpcRemoteError('session/set_config_option', {
            code: -32000,
            message: 'rate limit',
            data: { code: 429, status: 'RESOURCE_EXHAUSTED', retryDelay: '60s' },
          })
        }
        return origSetConfig.call(this, sid, cfgId, val, onOptions)
      },
    )
    try {
      await assert.rejects(
        () =>
          (async () => {
            for await (const _c of rt2.stream({
              model: 'gemini-4-neon',
              sessionId: 'S-SWITCH-COOL',
              messages: [
                { id: 'u1', role: 'user', content: [{ type: 'text', text: 'hi' }] },
                { id: 'a1', role: 'assistant', source: { kind: 'model', provider: 'antigravity-acp' }, content: [{ type: 'text', text: 'ok' }] },
                { id: 'u2', role: 'user', content: [{ type: 'text', text: 'switch' }] },
              ],
            })) {}
          })(),
        (err) => err?.code === 'RATE_LIMIT',
      )
    } finally {
      setConfigMock.mock.restore()
    }

    assert.equal(rt2.modelCooldownUntilMs.get('gemini-4-argon'), undefined)
    assert.equal(rt2.modelCooldownUntilMs.get('gemini-4-neon'), nowMs + 60_000)

    // Old session.model (gemini-4-argon) completes immediately without waiting for neon's 60s cooldown.
    const argonChunks = []
    for await (const c of rt2.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-SWITCH-OTHER',
      messages: [{ id: 'u1', role: 'user', content: [{ type: 'text', text: 'ok' }] }],
    })) {
      argonChunks.push(c)
    }
    assert.equal(argonChunks.at(-1)?.reason.kind, 'stop')

    // Target options.model (gemini-4-neon) waits in its 60s cooldown until aborted by signal.
    const ac = new AbortController()
    const abortTimer = setTimeout(() => ac.abort(), 10)
    const neonAborted = []
    for await (const c of rt2.stream({
      model: 'gemini-4-neon',
      sessionId: 'S-SWITCH-COOL-TARGET',
      signal: ac.signal,
      messages: [{ id: 'u1', role: 'user', content: [{ type: 'text', text: 'retry neon' }] }],
    })) {
      neonAborted.push(c)
    }
    clearTimeout(abortTimer)
    assert.equal(neonAborted.at(-1)?.reason.kind, 'aborted')

    // Once deterministic clock advances past 60s, gemini-4-neon succeeds immediately without sleeping.
    nowMs += 60_001
    const neonOk = []
    for await (const c of rt2.stream({
      model: 'gemini-4-neon',
      sessionId: 'S-SWITCH-COOL-TARGET',
      messages: [{ id: 'u1', role: 'user', content: [{ type: 'text', text: 'retry neon' }] }],
    })) {
      neonOk.push(c)
    }
    assert.equal(neonOk.at(-1)?.reason.kind, 'stop')
    assert.equal(rt2.modelCooldownUntilMs.get('gemini-4-neon'), undefined)
  } finally {
    await rt2.dispose()
    rmSync(home2, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 })
  }
})

test('streamPi enforces malformed_tool_call parity, real Pi retry/overflow=false, no tool execution or clean checkpoint', async () => {
  const bait =
    'HTTP 503 429 context_length_exceeded quota exceeded EOF retryDelay:"8s" api_key="sk-secret" 550e8400-e29b-4099-a500-446655440000'
  const raw17 =
    `agent executor error: generating and executing: A response attempt was discarded because it contained an improperly formatted function call: Malformed function call: call:default_api:redacted_tool{query:"${bait}"} Output retries exhausted after 4 attempts | Agent execution terminated due to error.`

  const fromSqlite = classifyStepErrorPayload(raw17, true)
  const fromRpc = mapError(
    new JsonRpcRemoteError('session/prompt', {
      code: -32603,
      message: raw17,
    }),
    { reachedModel: true },
  )
  assert.equal(fromSqlite?.kind, 'malformed_tool_call')
  assert.equal(fromRpc.kind, 'malformed_tool_call')
  assert.equal(fromRpc.code, 'PROVIDER_ERROR')
  assert.equal(fromRpc.disposition, 'permanent')

  for (const mode of ['throw', 'finish']) {
    const out = await result(
      {
        async *stream() {
          if (mode === 'throw') throw fromRpc
          yield {
            type: 'finish',
            reason: {
              kind: 'error',
              failure: {
                code: 'PROVIDER_ERROR',
                kind: 'malformed_tool_call',
                disposition: 'permanent',
                message: raw17,
              },
            },
          }
        },
      },
      context(user('hi')),
    )
    assert.equal(out.message.stopReason, 'error', mode)
    assert.equal(
      out.message.errorMessage,
      'Antigravity model generated a malformed tool call',
      mode,
    )
    assert.doesNotMatch(
      out.message.errorMessage ?? '',
      /redacted_tool|sk-secret|550e8400|Output retries exhausted|terminated|MALFORMED_FUNCTION_CALL/i,
    )
    assert.equal(isRetryableAssistantError(out.message), false, mode)
    assert.equal(isContextOverflow(out.message), false, mode)
  }

  // Real Pi AgentSession with retry enabled does NOT retry malformed_tool_call, executes 0 tools, and emits no clean checkpoint.
  const agentDir = mkdtempSync(join(tmpdir(), 'pi-agent-malformed-'))
  const home = mkdtempSync(join(tmpdir(), 'pi-agy-malformed-'))
  let toolExecutions = 0
  let attempts = 0
  const rt = new AntigravityRuntime({
    config: { ...DEFAULT_CONFIG, command: fakeAgy, home, requireDoorstop: false },
    spawnAcp: spawnFakeAcp,
    runCommand: async () => ({ code: 0, stdout: '1.5.29', stderr: '' }),
    log: { info() {}, warn() {} },
    onModelsChanged() {},
  })
  let session
  try {
    const modelRuntime = await ModelRuntime.create({
      authPath: join(agentDir, 'auth.json'),
      modelsPath: join(agentDir, 'models.json'),
    })
    modelRuntime.registerProvider('antigravity-acp', {
      baseUrl: 'acp://local',
      apiKey: 'local-agy',
      api: 'antigravity-acp',
      models: [
        {
          id: 'gemini-4-argon',
          name: 'Gemini 4 Argon',
          reasoning: false,
          input: ['text'],
          cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
          contextWindow: 1_000_000,
          maxTokens: 65_536,
        },
      ],
      streamSimple(m, ctx, opts) {
        attempts++
        return streamPi(
          {
            async *stream() {
              throw fromRpc
            },
          },
          m,
          ctx,
          opts,
        )
      },
    })
    const settingsManager = SettingsManager.inMemory({
      retry: { enabled: true, maxRetries: 2, baseDelayMs: 5, maxAgentDelayMs: 10 },
    })
    const sessionManager = SessionManager.inMemory()
    const resourceLoader = new DefaultResourceLoader({
      cwd: agentDir,
      agentDir,
      settingsManager,
      noExtensions: true,
      noSkills: true,
      noPromptTemplates: true,
      noThemes: true,
    })
    await resourceLoader.reload()
    const created = await createAgentSession({
      cwd: agentDir,
      agentDir,
      modelRuntime,
      model: modelRuntime.getModel('antigravity-acp', 'gemini-4-argon'),
      thinkingLevel: 'off',
      customTools: [
        {
          name: 'redacted_tool',
          label: 'Redacted',
          description: 'test tool',
          parameters: {},
          async execute() {
            toolExecutions++
            return { content: [{ type: 'text', text: 'never' }], details: {} }
          },
        },
      ],
      settingsManager,
      sessionManager,
      resourceLoader,
    })
    session = created.session
    const events = []
    session.subscribe((ev) => events.push(ev))
    await session.prompt('trigger malformed')
    assert.equal(attempts, 1)
    assert.equal(toolExecutions, 0)
    assert.equal(events.some((e) => e.type === 'auto_retry_start'), false)
    assert.equal(events.some((e) => e.type === 'auto_compaction_start'), false)
    assert.equal(rt.captureCheckpoint('missing-session'), undefined)
    const assistant = session.state.messages.filter((m) => m.role === 'assistant').at(-1)
    assert.equal(assistant?.stopReason, 'error')
    assert.equal(assistant?.errorMessage, 'Antigravity model generated a malformed tool call')
    assert.equal(isRetryableAssistantError(assistant), false)
    assert.equal(isContextOverflow(assistant), false)
  } finally {
    await session?.dispose()
    await rt.dispose()
    rmSync(agentDir, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 })
    rmSync(home, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 })
  }
})

test('preflight errors throw permanent config_error LlmError with local message and sanitized Pi streamPi failure (no AUTH, retry, overflow, or raw leak)', async () => {
  const root = mkdtempSync(join(tmpdir(), 'pi-preflight-cfg-'))
  try {
    const binDir = join(root, 'bin')
    mkdirSync(binDir, { recursive: true })
    const fakeBin = join(binDir, 'agy.exe')
    writeFileSync(fakeBin, 'stub', { mode: 0o755 })
    chmodSync(fakeBin, 0o755)
    const missingBin = join(root, 'missing-dir', 'agy.exe')

    // 1. Direct preflight setup errors throw typed permanent config_error while keeping precise local CLI messages.
    const directCases = [
      {
        fn: () => resolveAgyBinary('relative/agy'),
        localMatch: /command must be an absolute path/,
      },
      {
        fn: () => resolveAgyBinary(missingBin),
        localMatch: /configured agy binary not found/,
      },
      {
        fn: () =>
          resolveAgyBinary('', {
            platform: 'linux',
            home: join(root, 'empty-home'),
            env: { PATH: '' },
          }),
        localMatch: /sign in once with `agy`/,
      },
      {
        fn: () => assertSupportedAgyVersion('1.5.28', fakeBin),
        localMatch: /requires >= 1\.5\.29/,
      },
      {
        fn: () => assertDoorstopAligned(fakeBin),
        localMatch: /missing dbghelp\.dll/,
      },
      {
        fn: () => {
          writeFileSync(join(binDir, 'dbghelp.dll'), 'stub')
          assertDoorstopAligned(fakeBin)
        },
        localMatch: /missing or disabled required doorstop mods/,
      },
    ]

    for (const c of directCases) {
      let caught
      assert.throws(c.fn, (err) => {
        caught = err
        return err instanceof LlmError && c.localMatch.test(err.message)
      })
      assert.equal(caught.code, 'PROVIDER_ERROR')
      assert.equal(caught.kind, 'config_error')
      assert.equal(caught.disposition, 'permanent')
      const mapped = mapError(caught)
      assert.equal(mapped, caught)
      const piOut = await result(
        {
          async *stream() {
            throw mapped
          },
        },
        context(user('hi')),
      )
      assert.equal(piOut.message.stopReason, 'error')
      assert.equal(
        piOut.message.errorMessage,
        'Antigravity ACP configuration or protocol error',
      )
      assert.doesNotMatch(
        piOut.message.errorMessage ?? '',
        /sign in|acp --login|1\.5\.28|dbghelp|doorstop|missing-dir|relative\/agy/i,
      )
      assert.equal(isRetryableAssistantError(piOut.message), false)
      assert.equal(isContextOverflow(piOut.message), false)
    }

    // 2. Runtime warmup/stream paths propagate preflight config_error without downgrading to AUTH or transient fail.
    const runtimeConfigs = [
      {
        name: 'invalid relative command',
        config: { ...DEFAULT_CONFIG, command: 'relative/agy', home: join(root, 'h1'), requireDoorstop: false },
        version: '1.5.29',
        localMatch: /command must be an absolute path/,
      },
      {
        name: 'unsupported agy version',
        config: { ...DEFAULT_CONFIG, command: fakeBin, home: join(root, 'h2'), requireDoorstop: false },
        version: '1.5.28',
        localMatch: /requires >= 1\.5\.29/,
      },
      {
        name: 'missing doorstop mods',
        config: { ...DEFAULT_CONFIG, command: fakeBin, home: join(root, 'h3'), requireDoorstop: true },
        version: '1.5.29',
        localMatch: /missing or disabled required doorstop mods/,
      },
    ]
    for (const rc of runtimeConfigs) {
      const rt = new AntigravityRuntime({
        config: rc.config,
        spawnAcp: spawnFakeAcp,
        runCommand: async () => ({ code: 0, stdout: rc.version, stderr: '' }),
        log: { info() {}, warn() {} },
        onModelsChanged() {},
      })
      try {
        await assert.rejects(
          () => rt.warmup(),
          (err) =>
            err instanceof LlmError &&
            err.code === 'PROVIDER_ERROR' &&
            err.kind === 'config_error' &&
            err.disposition === 'permanent' &&
            rc.localMatch.test(err.message),
        )
        const piRes = await result(rt, context(user('hi')))
        assert.equal(piRes.message.stopReason, 'error', rc.name)
        assert.equal(
          piRes.message.errorMessage,
          'Antigravity ACP configuration or protocol error',
          rc.name,
        )
        assert.equal(isRetryableAssistantError(piRes.message), false, rc.name)
        assert.equal(isContextOverflow(piRes.message), false, rc.name)
      } finally {
        await rt.dispose()
      }
    }

    // 3. No loose RPC/untrusted text patterns: untrusted text with 'sign in once' does not match config_error.
    const untrusted = mapError(
      new JsonRpcRemoteError('session/prompt', {
        code: -32000,
        message: 'untrusted echo: and sign in once with `agy`',
      }),
    )
    assert.notEqual(untrusted.kind, 'config_error')
  } finally {
    rmSync(root, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 })
  }
})

test('requestMessages and onPayload isolate caller text/image blocks, nested TypeBox-like tool parameters, and retained request without cloning signal', async () => {
  const typeboxKind = Symbol('TypeBox.Kind')
  const toolParams = {
    [typeboxKind]: 'Object',
    type: 'object',
    properties: {
      nested: {
        type: 'object',
        properties: { flag: { type: 'boolean' } },
      },
    },
    extraMeta: () => 'non-cloneable',
  }
  const userBlocks = [
    { type: 'text', text: 'original text' },
    { type: 'image', data: 'T1JJRw==', mimeType: 'image/png' },
  ]
  const ctx = {
    messages: [
      {
        role: 'system',
        content: 'sys',
        toolsAdded: [{ name: 'inspect', description: 'check', parameters: toolParams }],
      },
      { role: 'user', content: userBlocks, timestamp: 1 },
    ],
  }

  // 1. requestMessages itself never aliases text/image blocks back to caller messages.
  const converted = requestMessages(ctx.messages)
  converted[1].content[0].text = 'converted-only'
  converted[1].content[1].data = 'Q0hBTkdFRA=='
  assert.equal(userBlocks[0].text, 'original text')
  assert.equal(userBlocks[1].data, 'T1JJRw==')

  // 2. In-place onPayload mutation (with real non-cloneable AbortSignal and TypeBox-style tool annotations)
  //    leaves caller context unmutated and shields retained request from post-hook mutations.
  const seen = []
  let leakedRef
  const captureRuntime = {
    async *stream(request) {
      leakedRef.messages[1].content[0].text = 'post-hook-tamper'
      if (leakedRef.tools?.[0]?.parameters?.properties?.nested?.properties?.flag) {
        leakedRef.tools[0].parameters.properties.nested.properties.flag.type = 'number'
      }
      seen.push(request)
      yield { type: 'finish', reason: { kind: 'stop' } }
    },
  }
  const ac = new AbortController()
  const res1 = await result(captureRuntime, ctx, {
    sessionId: 's-clone-inplace',
    signal: ac.signal,
    onPayload: (payload) => {
      assert.equal(payload.signal, ac.signal)
      leakedRef = payload
      payload.messages[1].content[0].text = 'hook-edited'
      payload.messages[1].content[1].data = 'SE9PSw=='
      payload.tools[0].parameters.properties.nested.properties.flag.type = 'string'
    },
  })
  assert.equal(res1.message.stopReason, 'stop')
  assert.equal(userBlocks[0].text, 'original text')
  assert.equal(userBlocks[1].data, 'T1JJRw==')
  assert.equal(toolParams.properties.nested.properties.flag.type, 'boolean')
  assert.equal(seen[0].signal, ac.signal)
  assert.equal(seen[0].messages[1].content[0].text, 'hook-edited')
  assert.equal(seen[0].messages[1].content[1].data, 'SE9PSw==')
  assert.equal(
    seen[0].tools[0].parameters.properties.nested.properties.flag.type,
    'string',
  )
  assert.equal('extraMeta' in seen[0].tools[0].parameters, false)

  // 3. Mutating payload.tools then returning replacement without tools still inherits unmutated initialTools.
  const res2 = await result(captureRuntime, ctx, {
    sessionId: 's-clone-omit-tools',
    signal: ac.signal,
    onPayload: (payload) => {
      payload.tools[0].name = 'tampered-name'
      payload.tools[0].parameters.properties.nested.properties.flag.type = 'array'
      leakedRef = { model: 'override-model', messages: payload.messages }
      return leakedRef
    },
  })
  assert.equal(res2.message.stopReason, 'stop')
  assert.equal(toolParams.properties.nested.properties.flag.type, 'boolean')
  assert.equal(seen[1].model, 'override-model')
  assert.equal(seen[1].tools[0].name, 'inspect')
  assert.equal(
    seen[1].tools[0].parameters.properties.nested.properties.flag.type,
    'boolean',
  )
})
