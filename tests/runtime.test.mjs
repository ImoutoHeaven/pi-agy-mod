// End-to-end tests of the runtime against the scripted fake ACP agent.
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { spawn } from 'node:child_process'
import { createInterface } from 'node:readline'
import { PassThrough, Writable } from 'node:stream'
import {
  mkdtempSync,
  rmSync,
  mkdirSync,
  readFileSync,
  writeFileSync,
  copyFileSync,
  existsSync,
  chmodSync,
  utimesSync,
} from 'node:fs'
import { tmpdir } from 'node:os'
import { join, dirname } from 'node:path'
import { fileURLToPath } from 'node:url'
import { AntigravityRuntime } from '../src/runtime.ts'
import { ModelCatalog } from '../src/catalog.ts'
import {
  compactBridgeTool,
  consumeToolDelta,
  toBridgeTools,
  MAX_EAGER_BRIDGE_TOOL_BYTES,
} from '../src/mcp-bridge.ts'
import { JsonRpcPeer } from '../src/jsonrpc.ts'
import { DEFAULT_CONFIG } from '../src/config.ts'
import { VERSION } from '../src/version.ts'
import { AcpProcess } from '../src/acp-process.ts'
import {
  AcpTurn,
  classifyAgentRetryNotice,
  pumpStep,
  toTokenUsage,
} from '../src/turn.ts'
import { structuredToolMeta } from '../src/permissions.ts'
import { deferred, digest } from '../src/util.ts'
import {
  bridgeSystemPrompt,
  EMPTY_INPUT_CONTINUATION,
  openingPrompts,
  renderSessionInstructions,
  REPLAY_BUDGET_BYTES,
} from '../src/history.ts'
import {
  assertSupportedAgyVersion,
  prepareHome,
  resolveAgyBinary,
  syncOAuthToken,
} from '../src/preflight.ts'

const here = dirname(fileURLToPath(import.meta.url))
const fake = join(here, 'fake-agy.mjs')

function attachTestSession(conv, proc, sessionId) {
  conv.session = {
    sessionId,
    process: proc,
    tenantKey: `tenant-${sessionId}`,
    configOptions: [],
    advertisedToolDigests: new Map(),
    knownTools: new Map(),
    reportedToolCalls: new Map(),
    model: undefined,
    effort: undefined,
    metaFloorIdx: 0,
    lastDbStamp: undefined,
  }
}

function readJsonl(path) {
  return existsSync(path)
    ? readFileSync(path, 'utf8')
        .trim()
        .split('\n')
        .filter(Boolean)
        .map((line) => JSON.parse(line))
    : []
}

function makeRuntime(t, extra = {}) {
  const home = mkdtempSync(join(tmpdir(), 'agy-acp-test-'))
  const log = join(home, 'prompts.jsonl')
  const initLog = join(home, 'init.jsonl')
  const mcpLog = join(home, 'mcp.jsonl')
  const rpcFrames = []
  const config = {
    provider: 'antigravity',
    displayName: 'Antigravity',
    command: fake,
    home,
    defaultEffort: 'high',
    maxLiveSessions: 16,
    idleSessionTtlMs: 600_000,
    parkSettleMs: 80,
    keepAliveMs: 1_000,
    longDecodeContinuations: 3,
    quotaTtlMs: 60_000,
    ...extra.config,
  }
  const runtime = new AntigravityRuntime({
    config,
    spawnAcp: (argv, cwd) => {
      const child = spawn(process.execPath, [argv[0], ...argv.slice(1)], {
        cwd,
        env: {
          ...process.env,
          FAKE_AGY_LOG: log,
          FAKE_AGY_INIT: initLog,
          FAKE_AGY_MCP: mcpLog,
          ...extra.env,
        },
        stdio: ['pipe', 'pipe', 'pipe'],
      })
      let stderr = ''
      child.stderr.on('data', (d) => {
        stderr += d
      })
      const wireIn = new PassThrough()
      wireIn.pipe(child.stdin)
      createInterface({ input: wireIn }).on('line', (line) => {
        rpcFrames.push(JSON.parse(line))
      })
      return {
        stdin: wireIn,
        stdout: child.stdout,
        exited: new Promise((resolve) =>
          child.on('exit', (code, signal) => resolve({ code, signal })),
        ),
        terminate: () => child.kill(),
        stderrTail: () => stderr,
      }
    },
    runCommand: async (argv) => ({
      code: 0,
      stdout: argv.includes('--version') ? 'fake-agy 0.0.1' : '{}',
      stderr: '',
    }),
    log: { info: () => undefined, warn: () => undefined },
    onModelsChanged: () => undefined,
    ...extra.host,
  })
  t.after(async () => {
    try { await runtime.dispose() }
    finally { rmSync(home, { recursive: true, force: true }) }
  })
  const prompts = () => readJsonl(log)
  const inits = () => readJsonl(initLog)
  const mcps = () => readJsonl(mcpLog)
  return { home, runtime, prompts, inits, mcps, rpcFrames, adapter: runtime }
}

test('warmup coalesces discovery, cleans its files, and skips a live catalog from either session path', async (t) => {
  const discovery = makeRuntime(t)
  const proc = await discovery.runtime.ensureReady()
  const closeSession = proc.closeSession.bind(proc)
  const closed = []
  t.mock.method(proc, 'closeSession', async (sessionId) => {
    assert.equal(
      existsSync(
        join(discovery.home, 'agy', 'conversations', `${sessionId}.db`),
      ),
      true,
    )
    assert.equal(
      existsSync(join(discovery.home, 'agy', 'brain', sessionId)),
      true,
    )
    await closeSession(sessionId)
    closed.push(sessionId)
  })
  await Promise.all([
    discovery.runtime.warmup(),
    discovery.runtime.warmup(),
    discovery.runtime.warmup(),
  ])
  await discovery.runtime.warmup()
  assert.equal(discovery.mcps().length, 1)
  assert.equal(closed.length, 1)
  assert.equal(existsSync(join(discovery.home, 'agy', 'conversations', `${closed[0]}.db`)), false)
  assert.equal(existsSync(join(discovery.home, 'agy', 'conversations', `${closed[0]}.db-wal`)), false)
  assert.equal(existsSync(join(discovery.home, 'agy', 'conversations', `${closed[0]}.db-shm`)), false)
  assert.equal(
    existsSync(join(discovery.home, 'agy', 'brain', closed[0])),
    false,
  )
  assert.deepEqual(discovery.runtime.catalog.tier(), {
    id: 'test-ultra',
    name: 'Google AI Ultra',
  })
  assert.equal(discovery.prompts().length, 0)
  assert.equal(discovery.runtime.status().liveSessions, 0)
  const normal = makeRuntime(t)
  await collect(
    normal.runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'TIER',
      messages: [sys, user('tier', 'hello')],
    }),
  )
  assert.deepEqual(
    normal.runtime.catalog.tier(),
    discovery.runtime.catalog.tier(),
  )
  assert.equal(normal.runtime.status().account.plan, 'Google AI Ultra')
  await normal.runtime.warmup()
  assert.equal(normal.mcps().length, 1)
})

test('warmup retries failed discovery and cleans artifacts even if session close fails', async (t) => {
  const { runtime, home } = makeRuntime(t)
  const proc = await runtime.ensureReady()
  const newSession = proc.newSession.bind(proc)
  const opening = t.mock.method(proc, 'newSession', async () => {
    throw new Error('Discovery failed')
  })
  const results = await Promise.allSettled([runtime.warmup(), runtime.warmup()])
  assert.equal(opening.mock.callCount(), 1)
  assert.ok(results.every((result) => result.status === 'rejected'))
  assert.equal(runtime.catalog.isObserved(), false)
  opening.mock.restore()
  let id
  t.mock.method(proc, 'newSession', async (...args) => {
    const result = await newSession(...args)
    id = result.sessionId
    return result
  })
  t.mock.method(proc, 'closeSession', async () => {
    throw new Error('Close failed')
  })
  await assert.rejects(runtime.warmup(), /Close failed/)
  assert.equal(
    existsSync(join(home, 'agy', 'conversations', `${id}.db`)),
    false,
  )
  assert.equal(existsSync(join(home, 'agy', 'brain', id)), false)
})

test('resetSession removes closed session files after acknowledgement and preserves other sessions', async (t) => {
  const { runtime, home } = makeRuntime(t)
  await collect(runtime.stream({ model: 'gemini-4-argon', sessionId: 'RESET-FILES', messages: [sys, user('RESET-FILES', 'hello')] }))
  await collect(runtime.stream({ model: 'gemini-4-argon', sessionId: 'KEEP-FILES', messages: [sys, user('KEEP-FILES', 'hello')] }))
  const conv = runtime.conversations.get('RESET-FILES')
  const keep = runtime.conversations.get('KEEP-FILES').session.sessionId
  const id = conv.session.sessionId
  const proc = conv.session.process
  const closing = Promise.withResolvers()
  const closeSession = proc.closeSession.bind(proc)
  let closed
  t.mock.method(proc, 'closeSession', (sessionId) => {
    closed = closing.promise.then(() => closeSession(sessionId))
    return closed
  })
  const resetting = runtime.resetSession(conv)
  assert.equal(conv.session, undefined)
  assert.equal(existsSync(join(home, 'agy', 'conversations', `${id}.db`)), true)
  closing.resolve()
  await closed
  await resetting
  assert.equal(existsSync(join(home, 'agy', 'conversations', `${id}.db`)), false)
  assert.equal(existsSync(join(home, 'agy', 'conversations', `${id}.db-wal`)), false)
  assert.equal(existsSync(join(home, 'agy', 'conversations', `${id}.db-shm`)), false)
  assert.equal(existsSync(join(home, 'agy', 'conversations', `${keep}.db`)), true)
  assert.equal(existsSync(join(home, 'agy', 'conversations', `${keep}.db-wal`)), true)
  assert.equal(existsSync(join(home, 'agy', 'conversations', `${keep}.db-shm`)), true)
  assert.equal(existsSync(join(home, 'agy', 'brain', id)), false)
  assert.equal(existsSync(join(home, 'agy', 'brain', keep)), true)
})

test('a process restart cleans leftovers even when preflight metadata is cached', async (t) => {
  const { runtime, home } = makeRuntime(t)
  const proc = await runtime.ensureReady()
  const leftover = join(home, 'agy', 'conversations', 'stale.db')
  mkdirSync(join(leftover, '..'), { recursive: true })
  writeFileSync(leftover, 'stale session')
  proc.stop()
  await runtime.ensureReady()
  assert.equal(existsSync(leftover), false)
})

test('forced warmup refreshes an observed catalog and aborting one waiter keeps shared discovery alive', async (t) => {
  const { runtime, mcps, home } = makeRuntime(t)
  const changed = t.mock.method(runtime.host, 'onModelsChanged')
  const proc = await runtime.ensureReady()
  assert.equal(changed.mock.callCount(), 0, 'preflight does not change models')
  await runtime.warmup()
  await runtime.warmup()
  assert.equal(mcps().length, 1)
  await runtime.warmup({ force: true })
  assert.equal(mcps().length, 2)
  const gate = Promise.withResolvers()
  const entered = Promise.withResolvers()
  const open = proc.newSession.bind(proc)
  t.mock.method(proc, 'newSession', async (...args) => {
    entered.resolve()
    await gate.promise
    return open(...args)
  })
  const controller = new AbortController()
  const cancelled = runtime.warmup({ force: true, signal: controller.signal })
  await entered.promise
  const shared = runtime.warmup({ force: true })
  controller.abort()
  await assert.rejects(cancelled, { name: 'AbortError' })
  gate.resolve()
  await shared
  assert.equal(mcps().length, 3)
  const id = mcps().at(-1).session
  assert.equal(
    existsSync(join(home, 'agy', 'conversations', `${id}.db`)),
    false,
  )
  await assert.rejects(
    runtime.warmup({ force: true, signal: AbortSignal.abort() }),
    { name: 'AbortError' },
  )
  assert.equal(mcps().length, 3)
})

test('light conversation reset releases sessions and their files while keeping the live process and caches', async (t) => {
  const { runtime, inits, home } = makeRuntime(t)
  const request = {
    model: 'gemini-4-argon',
    sessionId: 'LIGHT',
    messages: [sys, user('light', 'hello')],
  }
  await collect(runtime.stream(request))
  const proc = await runtime.ensureReady()
  const url = runtime.bridge.url
  const preflight = runtime.preflight
  const catalog = runtime.catalog
  const quota = runtime.quota
  const id = runtime.conversations.get('LIGHT').session.sessionId
  await runtime.resetConversations()
  assert.equal(runtime.status().liveSessions, 0)
  assert.equal(runtime.tenants.size, 0)
  assert.equal(
    existsSync(join(home, 'agy', 'conversations', `${id}.db`)),
    false,
  )
  assert.equal(existsSync(join(home, 'agy', 'brain', id)), false)
  assert.equal(proc.alive, true)
  assert.equal(runtime.bridge.url, url)
  assert.equal(runtime.preflight, preflight)
  assert.equal(runtime.catalog, catalog)
  assert.equal(runtime.quota, quota)
  await collect(runtime.stream(request))
  assert.equal(inits().length, 1)
  assert.notEqual(runtime.conversations.get('LIGHT').session.sessionId, id)
})

const sys = {
  id: 'sys',
  role: 'system',
  content: [{ type: 'text', text: 'You are Pi.' }],
  source: { kind: 'system-prompt' },
}
const user = (id, text) => ({
  id,
  role: 'user',
  content: [{ type: 'text', text }],
  source: { kind: 'user' },
})
const assistant = (id, content) => ({
  id,
  role: 'assistant',
  content,
  source: { kind: 'model', provider: 'antigravity', model: 'gemini-4-argon' },
})
const tool = (id, callId, text, isError) => ({
  id,
  role: 'tool',
  toolCallId: callId,
  content: [{ type: 'text', text }],
  source: { kind: 'tool', callId },
  ...(isError ? { isError: true } : {}),
})
const bash = {
  name: 'bash',
  description: 'Run a command',
  parameters: {
    type: 'object',
    properties: { command: { type: 'string' } },
    required: ['command'],
  },
}
const read = {
  name: 'read_file',
  description: 'Read a file',
  parameters: {
    type: 'object',
    properties: { path: { type: 'string' } },
    required: ['path'],
  },
}

async function collect(iterable) {
  const chunks = []
  for await (const chunk of iterable) chunks.push(chunk)
  return chunks
}
const finishOf = (chunks) => chunks.at(-1)
const textOf = (chunks) =>
  chunks
    .filter((c) => c.type === 'text-delta')
    .map((c) => c.text)
    .join('')
const callsOf = (chunks) =>
  chunks
    .filter((c) => c.type === 'block-end' && c.block.type === 'tool-call')
    .map((c) => c.block)
/** Assemble the assistant message Pi would log for one step. */
const assistantFrom = (id, chunks) =>
  assistant(
    id,
    chunks.filter((c) => c.type === 'block-end').map((c) => c.block),
  )

test('single turn streams reasoning, text, exact usage, and the selected model and effort', async (t) => {
  const { adapter, prompts } = makeRuntime(t)
  const chunks = await collect(
    adapter.stream({
      provider: 'antigravity',
      model: 'gemini-3.8-flash',
      reasoningEffort: 'low',
      sessionId: 'S1',
      messages: [sys, user('u1', 'hello')],
    }),
  )
  assert.equal(finishOf(chunks).reason.kind, 'stop')
  assert.ok(
    chunks.some(
      (c) => c.type === 'reasoning-delta' && c.text === 'thinking(low)',
    ),
  )
  assert.match(textOf(chunks), /^echo:gemini-3\.8-flash:low:/)
  const usage = chunks.find((c) => c.type === 'usage').usage
  assert.deepEqual(usage, {
    inputTokens: 600,
    outputTokens: 50,
    cacheReadTokens: 400,
    reasoningTokens: 20,
    totalTokens: 1050,
  })
  assert.match(prompts()[0].system, /primary model of a Pi coding agent/)
  assert.equal(adapter.status().lastTurn.outcome, 'completed')
  assert.equal(adapter.status().lastTurn.model, 'gemini-3.8-flash')
  assert.ok(adapter.status().lastTurn.durationMs >= 0)
  assert.equal(adapter.status().lastTurn.retryNotices, 0)
  assert.equal(adapter.status().lastTurn.usage.inputTokens, 600)
})

test('a tool call parks, ends the step, and resumes the same ACP turn with the Pi result', async (t) => {
  const { adapter, prompts } = makeRuntime(t)
  const base = {
    provider: 'antigravity',
    model: 'gemini-4-argon',
    sessionId: 'S2',
    tools: [bash],
  }
  const step1 = await collect(
    adapter.stream({
      ...base,
      messages: [sys, user('u1', 'CALL bash {"command":"ls"}')],
    }),
  )
  assert.equal(finishOf(step1).reason.kind, 'tool-calls')
  const [call] = callsOf(step1)
  assert.equal(call.name, 'bash')
  assert.deepEqual(JSON.parse(call.arguments), { command: 'ls' })
  assert.deepEqual(prompts()[0].tools, [
    'bash',
    'pi_await_result',
    'pi_call_tool',
  ])
  const history = [
    sys,
    user('u1', 'CALL bash {"command":"ls"}'),
    assistantFrom('a1', step1),
    tool('t1', call.id, 'file-a'),
  ]
  const step2 = await collect(adapter.stream({ ...base, messages: history }))
  assert.equal(finishOf(step2).reason.kind, 'stop')
  assert.equal(textOf(step2), 'RESULT(bash)=file-a')
  assert.deepEqual(step2.find((c) => c.type === 'usage').usage, {
    inputTokens: 300,
    outputTokens: 50,
    cacheReadTokens: 200,
    reasoningTokens: 20,
    totalTokens: 550,
  })
  assert.equal(adapter.status().lastTurn.usage.inputTokens, 600)
  assert.equal(adapter.status().lastTurn.usage.cachedReadTokens, 400)
  assert.equal(
    prompts().length,
    1,
    'tool results resume the running prompt instead of sending a new one',
  )

  // The next user turn reuses the ACP session and sends only the new input.
  const next = [
    ...history,
    assistantFrom('a2', step2),
    user('u2', 'second question'),
  ]
  const step3 = await collect(adapter.stream({ ...base, messages: next }))
  assert.equal(finishOf(step3).reason.kind, 'stop')
  const third = prompts()[1]
  assert.equal(third.text, 'second question')
  assert.equal(third.session, prompts()[0].session)
})

test('parallel tool calls arrive as one Pi step', async (t) => {
  const { adapter } = makeRuntime(t)
  const base = {
    provider: 'antigravity',
    model: 'gemini-4-argon',
    sessionId: 'S3',
    tools: [bash, read],
  }
  const step1 = await collect(
    adapter.stream({
      ...base,
      messages: [
        sys,
        user(
          'u1',
          'PCALL bash {"command":"pwd"} ;; read_file {"path":"a.txt"}',
        ),
      ],
    }),
  )
  const calls = callsOf(step1)
  assert.deepEqual(calls.map((c) => c.name).sort(), ['bash', 'read_file'])
  const history = [
    sys,
    user('u1', 'x'),
    assistantFrom('a1', step1),
    ...calls.map((c, i) => tool(`t${i}`, c.id, `out-${c.name}`)),
  ]
  const step2 = await collect(adapter.stream({ ...base, messages: history }))
  assert.match(textOf(step2), /RESULT\(bash\)=out-bash/)
  assert.match(textOf(step2), /RESULT\(read_file\)=out-read_file/)
})

test('changed history rebuilds the session with a transcript replay', async (t) => {
  const { adapter, prompts } = makeRuntime(t)
  const base = {
    provider: 'antigravity',
    model: 'gemini-4-argon',
    sessionId: 'S4',
  }
  await collect(
    adapter.stream({ ...base, messages: [sys, user('u1', 'first')] }),
  )
  // A compaction replaced the earlier history with a summary node.
  const compacted = [
    sys,
    user('sum', 'Summary of earlier work'),
    assistant('a9', [{ type: 'text', text: 'ok' }]),
    user('u3', 'continue please'),
  ]
  await collect(adapter.stream({ ...base, messages: compacted }))
  const replay = prompts()[1]
  assert.notEqual(replay.session, prompts()[0].session)
  assert.match(
    replay.text,
    /<pi_history>[\s\S]*Summary of earlier work[\s\S]*<\/pi_history>/,
  )
  assert.match(replay.text, /continue please$/)
})

test('a compaction rewrite while a tool call is parked rebuilds instead of resuming the stale turn', async (t) => {
  const { adapter, prompts } = makeRuntime(t)
  const base = {
    provider: 'antigravity',
    model: 'gemini-4-argon',
    sessionId: 'S22',
    tools: [bash],
  }
  const step1 = await collect(
    adapter.stream({
      ...base,
      messages: [sys, user('u1', 'CALL bash {"command":"ls"}')],
    }),
  )
  assert.equal(finishOf(step1).reason.kind, 'tool-calls')
  const [call] = callsOf(step1)
  assert.equal(prompts().length, 1)

  // Mid-turn compaction replaced the earlier history with a summary checkpoint.
  // The turn is still parked on the tool result and the history ends with it.
  const compacted = [
    sys,
    user('compact-summary', 'Summary of earlier work: listed the workspace.'),
    assistantFrom('a1', step1),
    tool('t1', call.id, 'file-a'),
  ]
  const step2 = await collect(adapter.stream({ ...base, messages: compacted }))
  assert.equal(finishOf(step2).reason.kind, 'stop')
  assert.equal(
    prompts().length,
    2,
    'the parked turn must not absorb the compacted history',
  )
  const rebuilt = prompts()[1]
  assert.notEqual(
    rebuilt.session,
    prompts()[0].session,
    'a new ACP session rebuilds from the compacted history',
  )
  const historyBlock = /<pi_history>\n([\s\S]*?)\n<\/pi_history>/.exec(
    rebuilt.text,
  )
  assert.ok(historyBlock !== null, 'the rebuild sends a <pi_history> block')
  assert.ok(
    historyBlock[1].includes('Summary of earlier work: listed the workspace.'),
  )
  assert.ok(historyBlock[1].includes('<tool_call id="' + call.id + '"'))
  assert.ok(historyBlock[1].includes('<tool_result id="' + call.id + '">'))
  assert.ok(historyBlock[1].includes('file-a'))
  assert.ok(
    rebuilt.text.endsWith(EMPTY_INPUT_CONTINUATION),
    'the prompt ends with a live continuation instruction',
  )
  assert.ok(rebuilt.text.trim().length > 0)
})


test('an empty-input rebuild sends a non-empty continuation prompt after <pi_history>', async (t) => {
  const { adapter, prompts } = makeRuntime(t)
  const base = {
    provider: 'antigravity',
    model: 'gemini-4-argon',
    sessionId: 'S24',
  }
  await collect(
    adapter.stream({ ...base, messages: [sys, user('u1', 'start')] }),
  )
  // Compaction leaves the history ending in an assistant tool call plus its
  // result, so plan() has no trailing user/system input to deliver.
  const compacted = [
    sys,
    user('compact-summary', 'Summary: earlier work only.'),
    assistant('a1', [
      {
        type: 'tool-call',
        id: 'agy_old_1',
        name: 'bash',
        arguments: '{"command":"ls"}',
      },
    ]),
    tool('t1', 'agy_old_1', 'file-a'),
  ]
  const chunks = await collect(adapter.stream({ ...base, messages: compacted }))
  assert.equal(finishOf(chunks).reason.kind, 'stop')
  assert.equal(prompts().length, 2)
  const rebuilt = prompts()[1]
  assert.notEqual(rebuilt.session, prompts()[0].session)
  const historyBlock = /<pi_history>\n([\s\S]*?)\n<\/pi_history>/.exec(
    rebuilt.text,
  )
  assert.ok(historyBlock !== null)
  assert.ok(historyBlock[1].includes('Summary: earlier work only.'))
  assert.ok(historyBlock[1].includes('file-a'))
  assert.ok(
    rebuilt.text.endsWith(EMPTY_INPUT_CONTINUATION),
    'the prompt ends with a live continuation instruction',
  )
  assert.ok(rebuilt.text.trim().length > 0)
})

test('subagent sessions run concurrently while the parent waits on a tool', async (t) => {
  const { adapter } = makeRuntime(t)
  const parent = collect(
    adapter.stream({
      provider: 'antigravity',
      model: 'gemini-4-argon',
      sessionId: 'P',
      tools: [bash],
      messages: [sys, user('p1', 'CALL bash {"command":"spawn"}')],
    }),
  )
  const childA = collect(
    adapter.stream({
      provider: 'antigravity',
      model: 'gemini-3.8-flash',
      reasoningEffort: 'low',
      sessionId: 'C1',
      messages: [sys, user('c1', 'child one')],
    }),
  )
  const childB = collect(
    adapter.stream({
      provider: 'antigravity',
      model: 'gemini-3.8-flash',
      reasoningEffort: 'low',
      sessionId: 'C2',
      tools: [read],
      messages: [sys, user('c2', 'CALL read_file {"path":"b"}')],
    }),
  )
  const [p, a, b] = await Promise.all([parent, childA, childB])
  assert.equal(finishOf(p).reason.kind, 'tool-calls')
  assert.equal(finishOf(a).reason.kind, 'stop')
  assert.equal(finishOf(b).reason.kind, 'tool-calls')
  const status = adapter.status()
  assert.equal(status.activeTurns, 2)
})

test('a tool that outlives the MCP deadline is relayed through pi_await_result', async (t) => {
  const { adapter, runtime } = makeRuntime(t, { host: { relayAfterMs: 20 } })
  const base = {
    provider: 'antigravity',
    model: 'gemini-4-argon',
    sessionId: 'S5',
    tools: [bash],
  }
  const step1 = await collect(
    adapter.stream({
      ...base,
      messages: [sys, user('u1', 'CALL bash {"command":"long"}')],
    }),
  )
  const [call] = callsOf(step1)
  const relayed = deferred()
  const originalCallTool = runtime.bridge.router.callTool
  t.mock.method(runtime.bridge.router, 'callTool', (req) => {
    relayed.resolve(req.name)
    return originalCallTool(req)
  })
  assert.equal(await relayed.promise, 'pi_await_result')
  const step2 = await collect(
    adapter.stream({
      ...base,
      messages: [
        sys,
        user('u1', 'x'),
        assistantFrom('a1', step1),
        tool('t1', call.id, 'done-late'),
      ],
    }),
  )
  assert.equal(textOf(step2), 'RESULT(bash)=done-late')
  assert.equal(adapter.status().lastTurn.outcome, 'completed')
})

test('steering input after tool results reaches the agent with the last result', async (t) => {
  const { adapter } = makeRuntime(t)
  const base = {
    provider: 'antigravity',
    model: 'gemini-4-argon',
    sessionId: 'S6',
    tools: [bash],
  }
  const step1 = await collect(
    adapter.stream({
      ...base,
      messages: [sys, user('u1', 'CALL bash {"command":"ls"}')],
    }),
  )
  const [call] = callsOf(step1)
  const step2 = await collect(
    adapter.stream({
      ...base,
      messages: [
        sys,
        user('u1', 'x'),
        assistantFrom('a1', step1),
        tool('t1', call.id, 'r'),
        user('u2', 'also check tests'),
      ],
    }),
  )
  assert.match(textOf(step2), /RESULT\(bash\)=r[\s\S]*also check tests/)
})

test('cancellation during deferred preflight finishes aborted without opening a session', async (t) => {
  const entered = deferred(), resume = deferred()
  const { runtime, prompts, mcps } = makeRuntime(t, { host: {
    runCommand: async () => {
      entered.resolve()
      await resume.promise
      return { code: 0, stdout: 'fake-agy 0.0.1', stderr: '' }
    },
  } })
  const controller = new AbortController()
  const request = { model: 'gemini-4-argon', sessionId: 'startup-abort',
    signal: controller.signal, messages: [sys, user('u1', 'hello')] }
  const pending = collect(runtime.stream(request))
  await entered.promise
  controller.abort()
  resume.resolve()
  const chunks = await pending
  assert.deepEqual(chunks, [{ type: 'finish', reason: {
    kind: 'aborted', failure: { message: 'Request aborted', code: 'ABORTED' },
  } }])
  assert.equal(prompts().length, 0)
  assert.equal(mcps().length, 0)
  assert.equal(runtime.conversations.size, 0)
  assert.equal(runtime.tenants.size, 0)
  assert.equal(runtime.status().activeTurns, 0)
  assert.equal(finishOf(await collect(runtime.stream({ ...request, signal: undefined }))).reason.kind, 'stop')
})

test('cancellation while waiting for ownership releases only the acquired session turn', async (t) => {
  const { runtime } = makeRuntime(t)
  const request = { model: 'gemini-4-argon', sessionId: 'queued-abort', tools: [bash],
    messages: [sys, user('u1', 'CALL bash {"command":"long"}')] }
  await collect(runtime.stream(request))
  await collect(runtime.stream({ ...request, sessionId: 'other-owner' }))
  const conv = runtime.conversations.get(request.sessionId)
  const oldTurn = conv.turn
  const otherTurn = runtime.conversations.get('other-owner').turn
  const waitingCall = [...oldTurn.calls.values()][0].call
  const release = await runtime.mutex.acquire(request.sessionId)
  const entered = deferred()
  const acquire = runtime.mutex.acquire.bind(runtime.mutex)
  t.mock.method(runtime.mutex, 'acquire', (...args) => {
    const pending = acquire(...args)
    entered.resolve()
    return pending
  })
  const controller = new AbortController()
  const pending = collect(runtime.stream({ ...request, signal: controller.signal }))
  await entered.promise
  controller.abort()
  assert.equal(conv.turn, oldTurn, 'queued request has no ownership yet')
  release()
  assert.equal(finishOf(await pending).reason.kind, 'aborted')
  assert.equal(conv.turn, undefined)
  assert.equal(conv.inUse, false)
  assert.equal(conv.needsRebuild, true)
  assert.equal((await waitingCall.result.promise).isError, true)
  assert.equal(runtime.conversations.get('other-owner').turn, otherTurn)
})

test('startup failure remains a failure when the request also cancels', async (t) => {
  const entered = deferred(), resume = deferred()
  const { runtime } = makeRuntime(t)
  t.mock.method(runtime, 'runPreflight', async () => {
    entered.resolve()
    await resume.promise
    throw new Error('preflight failed')
  })
  const controller = new AbortController()
  const failed = assert.rejects(collect(runtime.stream({ model: 'gemini-4-argon',
    signal: controller.signal, messages: [sys, user('u1', 'hello')],
  })), /preflight failed/)
  await entered.promise
  controller.abort()
  resume.resolve()
  await failed
  assert.equal(runtime.conversations.size, 0)
  assert.equal(runtime.bridge.server, undefined)
})

test('disposal remains a failure when the request also cancels', async (t) => {
  const entered = deferred(), resume = deferred()
  const { runtime } = makeRuntime(t)
  t.mock.method(runtime, 'runPreflight', async () => {
    entered.resolve()
    await resume.promise
    throw new Error('preflight failed')
  })
  const controller = new AbortController()
  const failed = assert.rejects(collect(runtime.stream({ model: 'gemini-4-argon',
    signal: controller.signal, messages: [sys, user('u1', 'hello')],
  })), /disposed/)
  await entered.promise
  controller.abort()
  await runtime.dispose()
  resume.resolve()
  await failed
  assert.equal(runtime.conversations.size, 0)
  assert.equal(runtime.bridge.server, undefined)
})

test('cancellation aborts the step and the next turn rebuilds', async (t) => {
  const { adapter, prompts } = makeRuntime(t)
  const proc = await adapter.ensureReady()
  const entered = deferred()
  const prompt = proc.prompt.bind(proc)
  t.mock.method(proc, 'prompt', (...args) => {
    const pending = prompt(...args)
    entered.resolve()
    return pending
  })
  const controller = new AbortController()
  const base = {
    provider: 'antigravity',
    model: 'gemini-4-argon',
    sessionId: 'S7',
  }
  const pending = collect(
    adapter.stream({
      ...base,
      signal: controller.signal,
      messages: [sys, user('u1', 'WAIT_CANCEL')],
    }),
  )
  await entered.promise
  controller.abort()
  const chunks = await pending
  assert.equal(finishOf(chunks).reason.kind, 'aborted')
  assert.equal(adapter.status().lastTurn.outcome, 'aborted')
  await collect(
    adapter.stream({
      ...base,
      messages: [
        sys,
        user('u1', 'WAIT_CANCEL'),
        assistant('a1', [{ type: 'text', text: 'partial' }]),
        user('u2', 'again'),
      ],
    }),
  )
  const rebuilt = prompts().at(-1)
  assert.notEqual(rebuilt.session, prompts()[0].session)
  assert.match(
    rebuilt.text,
    /<pi_history>[\s\S]*partial[\s\S]*<\/pi_history>[\s\S]*again$/,
  )
})

async function assertCancelledSettlement(t, promptFn, expectedPrompts, settle) {
  const { runtime } = makeRuntime(t)
  const conv = runtime.createConversation('settlement')
  const turn = (conv.turn = new AcpTurn('test'))
  const pending = deferred()
  const proc = {
    alive: true,
    stop: () => {},
    prompt: t.mock.fn(() => pending.promise),
    cancel: () => {},
  }
  promptFn(proc.prompt, pending)
  runtime.process = proc
  attachTestSession(conv, proc, 'settlement')
  runtime.startPrompt(conv, turn, proc, [])
  const controller = new AbortController()
  const stream = runtime.pump(
    conv, turn,
    proc,
    { model: 'gemini-4-argon', signal: controller.signal },
    'high',
  )
  const finish = stream.next()
  await new Promise(setImmediate)
  assert.equal(proc.prompt.mock.callCount(), expectedPrompts)
  controller.abort()
  turn.events.push({ kind: 'text', text: 'late text' })
  assert.equal((await finish).value.reason.kind, 'aborted')
  let settled = false
  const done = stream.next().then((result) => {
    settled = true
    return result
  })
  await new Promise(setImmediate)
  assert.equal(settled, false, 'cleanup waits for the pending prompt')
  settle(pending)
  assert.equal((await done).done, true)
  assert.equal(
    turn.events.peek().kind,
    'text',
    'settlement does not depend on draining output',
  )
  assert.equal(conv.needsRebuild, true)
  assert.equal(conv.turn, undefined)
}

test('cancelled prompt settles despite queued text when transport resolves', { timeout: 1500 }, (t) =>
  assertCancelledSettlement(t, () => {}, 1, (pending) => pending.resolve({ stopReason: 'cancelled' })))

test('cancelled continuation prompt settles despite queued text when transport rejects', { timeout: 1500 }, (t) =>
  assertCancelledSettlement(
    t,
    (prompt) => prompt.mock.mockImplementationOnce(async () => ({ stopReason: 'max_tokens' })),
    2,
    (pending) => pending.reject(new Error('cancelled transport')),
  ))

test('an output-length stop continues automatically (long decode)', async (t) => {
  const { adapter } = makeRuntime(t)
  const chunks = await collect(
    adapter.stream({
      provider: 'antigravity',
      model: 'gemini-4-argon',
      sessionId: 'S8',
      messages: [sys, user('u1', 'MAXTOK write a lot')],
    }),
  )
  assert.equal(finishOf(chunks).reason.kind, 'stop')
  assert.match(textOf(chunks), /^part-one echo:/)
  assert.equal(adapter.status().lastTurn.usage.inputTokens, 610)
  assert.equal(adapter.status().lastTurn.usage.outputTokens, 55)
  assert.deepEqual(chunks.find((c) => c.type === 'usage').usage, {
    inputTokens: 600,
    outputTokens: 55,
    cacheReadTokens: 400,
    reasoningTokens: 20,
    totalTokens: 1050,
  })

  // Continuation clears any earlier segment's usage_update so fallback reflects Segment 2.
  const clearStale = await collect(
    adapter.stream({
      provider: 'antigravity',
      model: 'gemini-4-argon',
      sessionId: 'S8b',
      messages: [sys, user('u1', 'USAGEUPD 123\nMAXTOK write a lot')],
    }),
  )
  assert.equal(finishOf(clearStale).reason.kind, 'stop')
  assert.deepEqual(clearStale.find((c) => c.type === 'usage').usage, {
    inputTokens: 600,
    outputTokens: 55,
    cacheReadTokens: 400,
    reasoningTokens: 20,
    totalTokens: 1050,
  })
})

test('images in user input are sent as ACP image blocks', async (t) => {
  const { adapter, prompts } = makeRuntime(t)
  const image = { type: 'image', data: 'aW1n', mimeType: 'image/png' }
  await collect(
    adapter.stream({
      provider: 'antigravity',
      model: 'gemini-4-argon',
      sessionId: 'S10',
      messages: [
        sys,
        {
          id: 'u1',
          role: 'user',
          content: [{ type: 'text', text: 'see' }, image],
          source: { kind: 'user' },
        },
      ],
    }),
  )
  assert.equal(prompts()[0].images, 1)
})

test('agent transport retry notices never reach the model output', async (t) => {
  const { adapter } = makeRuntime(t)
  const chunks = await collect(
    adapter.stream({
      provider: 'antigravity',
      model: 'gemini-4-argon',
      sessionId: 'S11',
      messages: [sys, user('u1', 'NOTICE hi')],
    }),
  )
  assert.doesNotMatch(textOf(chunks), /API error/)
  assert.equal(adapter.status().lastTurn.retryNotices, 1)
  assert.match(textOf(chunks), /^echo:/)
})

test('agy output-limit continuation notices never reach the model output', async (t) => {
  const { adapter } = makeRuntime(t)
  const chunks = await collect(
    adapter.stream({
      provider: 'antigravity',
      model: 'gemini-4-argon',
      sessionId: 'S11b',
      messages: [sys, user('u1', 'OUTLIMIT hi')],
    }),
  )
  assert.doesNotMatch(textOf(chunks), /output token limit/)
  assert.doesNotMatch(textOf(chunks), /Retries remaining/)
  assert.match(textOf(chunks), /^echo:/)
})

test('cache reads stay disjoint from the uncached input count', () => {
  const usage = toTokenUsage({
    inputTokens: 11_677,
    outputTokens: 321,
    cachedReadTokens: 31_377,
    cachedWriteTokens: 0,
    totalTokens: 43_375,
  })
  assert.deepEqual(usage, {
    inputTokens: 11_677,
    outputTokens: 321,
    cacheReadTokens: 31_377,
    totalTokens: 11_677 + 31_377 + 321,
  })
  assert.equal(toTokenUsage(undefined), undefined)
})

test('toTokenUsage caps prompt buckets to single-call occupancy while preserving cache ratios and cumulative output', () => {
  assert.deepEqual(
    toTokenUsage(
      {
        inputTokens: 1_501,
        outputTokens: 107,
        cachedReadTokens: 400,
        cachedWriteTokens: 20,
        thoughtTokens: 15,
        totalTokens: 2_028,
      },
      2,
      { contextTokens: 848 },
    ),
    {
      inputTokens: 663,
      outputTokens: 107,
      cacheReadTokens: 176,
      cacheWriteTokens: 9,
      reasoningTokens: 15,
      totalTokens: 848,
    },
  )
  assert.deepEqual(
    toTokenUsage(
      {
        inputTokens: 610,
        outputTokens: 55,
        cachedReadTokens: 400,
      },
      2,
      {
        contextTokens: 0,
        lastSegmentUsage: {
          inputTokens: 600,
          outputTokens: 50,
          cachedReadTokens: 400,
        },
      },
    ),
    {
      inputTokens: 300,
      outputTokens: 55,
      cacheReadTokens: 200,
      totalTokens: 550,
    },
  )
  // Issue #47: cumulative multi-step prompt (1,285,854) scaled to live occupancy (76,210).
  const issue47 = toTokenUsage(
    {
      inputTokens: 212_702,
      outputTokens: 4_200,
      cachedReadTokens: 1_073_152,
      cachedWriteTokens: 0,
    },
    28,
    { contextTokens: 76_210 },
  )
  assert.deepEqual(issue47, {
    inputTokens: 12_606,
    outputTokens: 4_200,
    cacheReadTokens: 63_604,
    totalTokens: 76_210,
  })
  // Largest-remainder apportionment never overshoots cap across equal fractional remainders.
  const rounded = toTokenUsage(
    {
      inputTokens: 500_000,
      outputTokens: 100,
      cachedReadTokens: 500_000,
      cachedWriteTokens: 500_000,
    },
    3,
    { contextTokens: 512_000 },
  )
  assert.equal(
    rounded.inputTokens + rounded.cacheReadTokens + rounded.cacheWriteTokens,
    512_000,
  )
  // Genuine single-call overflow keeps prompt buckets > contextWindow.
  const genuineOverflow = toTokenUsage(
    {
      inputTokens: 200_000,
      outputTokens: 500,
      cachedReadTokens: 1_000_000,
    },
    3,
    { contextTokens: 550_000 },
  )
  assert.equal(
    genuineOverflow.inputTokens + genuineOverflow.cacheReadTokens,
    550_000,
  )
  // Single-call turns whose prompt fits inside live occupancy remain unscaled.
  assert.deepEqual(
    toTokenUsage(
      {
        inputTokens: 10_000,
        outputTokens: 2_000,
        cachedReadTokens: 60_000,
      },
      1,
      { contextTokens: 72_000 },
    ),
    {
      inputTokens: 10_000,
      outputTokens: 2_000,
      cacheReadTokens: 60_000,
      totalTokens: 72_000,
    },
  )
})

test('usage_update sets single-call totalTokens and bounds prompt buckets across tool steps while ignoring zero reset frames', async (t) => {
  const { adapter } = makeRuntime(t)
  const base = {
    provider: 'antigravity',
    model: 'gemini-4-argon',
    sessionId: 'S-USAGE-UPD',
    tools: [bash],
  }
  const step1 = await collect(
    adapter.stream({
      ...base,
      messages: [
        sys,
        user('u1', 'USAGEUPD 0\nCALL bash {"command":"ls"}\nUSAGEUPD 848\nUSAGEUPD 0'),
      ],
    }),
  )
  assert.equal(step1.find((c) => c.type === 'usage'), undefined)
  const [call] = callsOf(step1)
  const step2 = await collect(
    adapter.stream({
      ...base,
      messages: [
        sys,
        user('u1', 'x'),
        assistantFrom('a1', step1),
        tool('t1', call.id, 'ok'),
      ],
    }),
  )
  assert.equal(finishOf(step2).reason.kind, 'stop')
  assert.deepEqual(step2.find((c) => c.type === 'usage').usage, {
    inputTokens: 509,
    outputTokens: 50,
    cacheReadTokens: 339,
    reasoningTokens: 20,
    totalTokens: 848,
  })
  assert.equal(adapter.status().lastTurn.usage.inputTokens, 600)
  assert.equal(adapter.status().lastTurn.usage.cachedReadTokens, 400)
})

test('bounded replay drops the oldest history, closes the block, and keeps the latest input intact', async (t) => {
  const { adapter, prompts } = makeRuntime(t)
  const base = {
    provider: 'antigravity',
    model: 'gemini-4-argon',
    sessionId: 'S12',
  }
  await collect(
    adapter.stream({ ...base, messages: [sys, user('u1', 'bootstrap')] }),
  )
  const old1 = `OLD-1 ${'x'.repeat(55_000)}`
  const old2 = `OLD-2 ${'y'.repeat(55_000)}`
  const old3 = `OLD-3 ${'z'.repeat(55_000)}`
  const old4 = `OLD-4 ${'w'.repeat(55_000)}`
  const latest = `LATEST ${'keep this question '.repeat(100)}`
  const history = [
    sys,
    user('u1', old1),
    assistant('a1', [{ type: 'text', text: 'ack one' }]),
    user('u2', old2),
    assistant('a2', [{ type: 'text', text: 'ack two' }]),
    user('u3', old3),
    assistant('a3', [{ type: 'text', text: 'ack three' }]),
    user('u4', old4),
    assistant('a4', [{ type: 'text', text: 'ack four' }]),
  ]
  await collect(
    adapter.stream({ ...base, messages: [...history, user('u9', latest)] }),
  )
  const replay = prompts().at(-1)
  assert.notEqual(replay.session, prompts()[0].session)
  assert.match(
    replay.text,
    /^<system_instructions>\nYou are Pi\.\n<\/system_instructions>\n\n<pi_history>\n/,
  )
  assert.match(replay.text, /\n<\/pi_history>\n\nLATEST /)
  assert.ok(replay.text.endsWith(latest))
  assert.ok(!replay.text.includes('OLD-1'))
  assert.ok(!replay.text.includes('OLD-2'))
  assert.ok(replay.text.includes('OLD-3'))
  assert.ok(replay.text.includes('OLD-4'))
  assert.match(
    replay.text,
    /Earlier 3 history messages omitted to fit the context replay budget/,
  )
  const inputBytes = Buffer.byteLength(latest, 'utf8')
  assert.ok(
    Buffer.byteLength(replay.text, 'utf8') <= REPLAY_BUDGET_BYTES + inputBytes,
  )
})


test('Claude honors the requested thinking level', async (t) => {
  const { adapter, prompts } = makeRuntime(t)
  const chunks = await collect(
    adapter.stream({
      provider: 'antigravity',
      model: 'claude-opus-5-5',
      reasoningEffort: 'high',
      sessionId: 'S14',
      messages: [sys, user('u1', 'hello')],
    }),
  )
  assert.equal(finishOf(chunks).reason.kind, 'stop')
  assert.equal(prompts()[0].model, 'claude-opus-5-5')
  assert.equal(prompts()[0].level, 'high')
})

test('a fixed-effort family still runs at medium without a thought_level write', async (t) => {
  const { adapter, prompts } = makeRuntime(t)
  const chunks = await collect(
    adapter.stream({
      provider: 'antigravity',
      model: 'gpt-oss-120b-medium',
      reasoningEffort: 'high',
      sessionId: 'S15',
      messages: [sys, user('u1', 'hello')],
    }),
  )
  assert.equal(finishOf(chunks).reason.kind, 'stop')
  assert.match(textOf(chunks), /^echo:gpt-oss-120b-medium:medium:/)
  assert.equal(prompts()[0].level, 'medium')
})

test('oversized tool schemas compact below agy eager cutoff and pi_call_tool dispatches native calls', async (t) => {
  const hugeTool = {
    name: 'bash',
    description: `${'Execute a bash command and return stdout/stderr. '.repeat(25)}Provide description first.`,
    inputSchema: {
      type: 'object',
      properties: {
        description: {
          type: 'string',
          description: 'Verbose example description. '.repeat(20),
        },
        command: {
          type: 'string',
          description: 'Command string to run. '.repeat(20),
        },
        sandbox_permissions: {
          type: 'string',
          enum: ['workspace-write', 'danger-full-access'],
          description: 'Escalation mode. '.repeat(20),
        },
      },
      required: ['description', 'command'],
    },
  }
  assert.ok(Buffer.byteLength(JSON.stringify(hugeTool), 'utf8') > 2200)
  const compacted = compactBridgeTool(hugeTool)
  assert.ok(
    Buffer.byteLength(JSON.stringify(compacted), 'utf8') <=
      MAX_EAGER_BRIDGE_TOOL_BYTES,
  )
  assert.deepEqual(compacted.inputSchema.required, ['description', 'command'])
  assert.deepEqual(compacted.inputSchema.properties.sandbox_permissions.enum, [
    'workspace-write',
    'danger-full-access',
  ])

  const { adapter } = makeRuntime(t)
  const base = {
    provider: 'antigravity',
    model: 'gemini-4-argon',
    sessionId: 'S17',
    tools: [bash],
  }
  const step1 = await collect(
    adapter.stream({
      ...base,
      messages: [
        sys,
        user(
          'u1',
          'CALL pi_call_tool {"name":"mcp_pi_bash","arguments":{"command":"pwd"}}',
        ),
      ],
    }),
  )
  assert.equal(finishOf(step1).reason.kind, 'tool-calls')
  const [call] = callsOf(step1)
  assert.equal(call.name, 'bash')
  assert.deepEqual(JSON.parse(call.arguments), { command: 'pwd' })
  const history = [
    sys,
    user('u1', 'x'),
    assistantFrom('a1', step1),
    tool('t1', call.id, '/workspace'),
  ]
  const step2 = await collect(adapter.stream({ ...base, messages: history }))
  assert.equal(textOf(step2), 'RESULT(pi_call_tool)=/workspace')
})

test('permission gate rejects spoofed native tools and grants genuinely reported bridge calls', async (t) => {
  const { adapter } = makeRuntime(t)
  const base = {
    provider: 'antigravity',
    model: 'gemini-4-argon',
    sessionId: 'S25',
    tools: [bash, read],
  }

  // ① A native tool whose rawInput merely embeds "mcp_pi_bash" must be rejected.
  // ② A title faking "mcp_pi_read" without structured metadata must be rejected.
  const hostile = await collect(
    adapter.stream({
      ...base,
      messages: [
        sys,
        user(
          'u1',
          'DENYCALL bash {"command":"ls"}\nSPOOFCALL read_file {"path":"a"}',
        ),
      ],
    }),
  )
  assert.equal(finishOf(hostile).reason.kind, 'stop')
  assert.match(textOf(hostile), /RESULT\(bash\)=PERMISSION_REJECTED/)
  assert.match(textOf(hostile), /RESULT\(read_file\)=PERMISSION_REJECTED/)

  // A permission request whose structured claim was never reported is rejected.
  const stale = await collect(
    adapter.stream({
      ...base,
      messages: [sys, user('u1', 'STALECALL bash {"command":"ls"}')],
    }),
  )
  assert.match(textOf(stale), /RESULT\(bash\)=PERMISSION_REJECTED/)

  // A permission request that contradicts the reported tool name is rejected.
  const conflict = await collect(
    adapter.stream({
      ...base,
      messages: [
        sys,
        user('u1', 'CONFLICTCALL bash {"command":"ls"} ;; read_file'),
      ],
    }),
  )
  assert.match(textOf(conflict), /RESULT\(bash\)=PERMISSION_REJECTED/)

  // ③ Real structured reporting of bash is allowed end-to-end: permission grants the call.
  const step1 = await collect(
    adapter.stream({
      ...base,
      messages: [sys, user('u1', 'CALL bash {"command":"pwd"}')],
    }),
  )
  assert.equal(finishOf(step1).reason.kind, 'tool-calls')
  const [call] = callsOf(step1)
  const resumed = await collect(
    adapter.stream({
      ...base,
      messages: [
        sys,
        user('u1', 'CALL bash {"command":"pwd"}'),
        assistantFrom('a1', step1),
        tool('t1', call.id, '/workspace'),
      ],
    }),
  )
  assert.equal(finishOf(resumed).reason.kind, 'stop')
  assert.equal(textOf(resumed), 'RESULT(bash)=/workspace')

  // pi_call_tool is allowed by the gate and dispatches to the target Pi tool.
  const dispatch = await collect(
    adapter.stream({
      ...base,
      messages: [
        sys,
        user(
          'u2',
          'CALL pi_call_tool {"name":"mcp_pi_read_file","arguments":{"path":"README.md"}}',
        ),
      ],
    }),
  )
  assert.equal(finishOf(dispatch).reason.kind, 'tool-calls')
  const [dispatched] = callsOf(dispatch)
  assert.equal(dispatched.name, 'read_file')
  assert.deepEqual(JSON.parse(dispatched.arguments), { path: 'README.md' })

  // The MCP server loading probe (no tool name, no identity) is allowed exactly
  // once — never as allow_always.
  const probe = await collect(
    adapter.stream({ ...base, messages: [sys, user('u1', 'PROBECALL')] }),
  )
  assert.match(textOf(probe), /PROBE_OK:allow-once/)
})

test('the permission gate binds the loading probe to a handshake and keeps identities across updates', async (t) => {
  const { adapter } = makeRuntime(t)
  const base = {
    provider: 'antigravity',
    model: 'gemini-4-argon',
    sessionId: 'S31',
    tools: [bash, read],
  }

  // A probe whose options only offer allow_always is refused outright.
  const alwaysOnlyProbe = await collect(
    adapter.stream({
      ...base,
      messages: [sys, user('u2', 'PROBECALL_ALWAYSONLY')],
    }),
  )
  assert.match(textOf(alwaysOnlyProbe), /PROBE_DENIED:cancelled/)

  // A genuinely reported call is likewise never granted allow_always.
  const alwaysOnlyCall = await collect(
    adapter.stream({
      ...base,
      messages: [sys, user('u3', 'CALL_ALWAYSONLY bash {"command":"ls"}')],
    }),
  )
  assert.equal(finishOf(alwaysOnlyCall).reason.kind, 'stop')
  assert.match(textOf(alwaysOnlyCall), /RESULT\(bash\)=PERMISSION_CANCELLED/)

  // A status-only tool_call_update preserves the established identity.
  const statusStep = await collect(
    adapter.stream({
      ...base,
      messages: [
        sys,
        user('u4', 'STATUSUPDCALL read_file {"path":"README.md"}'),
      ],
    }),
  )
  assert.equal(finishOf(statusStep).reason.kind, 'tool-calls')
  const [statusCall] = callsOf(statusStep)
  assert.equal(statusCall.name, 'read_file')
  const statusHistory = [
    sys,
    user('u4', 'STATUSUPDCALL read_file {"path":"README.md"}'),
    assistantFrom('a1', statusStep),
    tool('t1', statusCall.id, 'ok'),
  ]
  const statusResumed = await collect(
    adapter.stream({ ...base, messages: statusHistory }),
  )
  assert.equal(finishOf(statusResumed).reason.kind, 'stop')
  assert.equal(textOf(statusResumed), 'RESULT(read_file)=ok')

  // A tool_call_update contradicting the reported identity marks the call
  // anomalous: neither the original claim nor the conflicting one may pass.
  const conflictUpdate = await collect(
    adapter.stream({
      ...base,
      messages: [
        sys,
        user('u5', 'CONFLICTUPDCALL bash {"command":"ls"} ;; read_file'),
      ],
    }),
  )
  assert.equal(finishOf(conflictUpdate).reason.kind, 'stop')
  assert.match(
    textOf(conflictUpdate),
    /RESULT\(bash\)=PERMISSION_REJECTED CONFLICT_CLAIM_read_file_DENIED/,
  )

  // Reported identities are cleared with their turn: replaying a previous
  // turn's id in the same (reused) session is rejected even though the claimed
  // identity itself matches what was once reported.
  const callStep = await collect(
    adapter.stream({
      ...base,
      messages: [sys, user('u6', 'CALL bash {"command":"pwd"}')],
    }),
  )
  assert.equal(finishOf(callStep).reason.kind, 'tool-calls')
  const [call] = callsOf(callStep)
  const callHistory = [
    sys,
    user('u6', 'CALL bash {"command":"pwd"}'),
    assistantFrom('a1', callStep),
    tool('t1', call.id, '/workspace'),
  ]
  const resumed = await collect(
    adapter.stream({ ...base, messages: callHistory }),
  )
  assert.equal(textOf(resumed), 'RESULT(bash)=/workspace')
  const nextTurn = [
    ...callHistory,
    assistantFrom('a2', resumed),
    user('u7', 'REPLAYCALL bash {"command":"ls"}'),
  ]
  const replay = await collect(adapter.stream({ ...base, messages: nextTurn }))
  assert.match(textOf(replay), /RESULT\(bash\)=PERMISSION_REJECTED/)
})

test('a session whose agent never completed the MCP handshake refuses identity-less probes', async (t) => {
  const { adapter } = makeRuntime(t, { env: { FAKE_AGY_NO_HANDSHAKE: '1' } })
  const base = {
    provider: 'antigravity',
    model: 'gemini-4-argon',
    sessionId: 'S32',
    tools: [bash],
  }
  const probe = await collect(
    adapter.stream({ ...base, messages: [sys, user('u1', 'PROBECALL')] }),
  )
  assert.match(textOf(probe), /PROBE_DENIED:reject-once/)
})

test('permission requests naming another session are refused', async (t) => {
  const { adapter } = makeRuntime(t)
  await collect(
    adapter.stream({
      provider: 'antigravity',
      model: 'gemini-4-argon',
      sessionId: 'S26',
      tools: [bash],
      messages: [sys, user('u1', 'hello')],
    }),
  )
  const s26Id = adapter.conversations.get('S26').session.sessionId
  const step = await collect(
    adapter.stream({
      provider: 'antigravity',
      model: 'gemini-4-argon',
      sessionId: 'S27',
      tools: [bash],
      messages: [sys, user('u1', `CROSSCALL ${s26Id} bash {"command":"ls"}`)],
    }),
  )
  assert.match(textOf(step), /RESULT\(bash\)=PERMISSION_REJECTED/)
})

test('permission gate handles agy 1.5.8+ flat mcp_pi_<tool> names and blocks non-Pi bypasses end-to-end', async (t) => {
  const { adapter } = makeRuntime(t, { env: { FAKE_AGY_FLAT_NAMES: '1' } })
  const base = {
    provider: 'antigravity',
    model: 'gemini-4-argon',
    sessionId: 'S33',
    tools: [bash, read],
  }

  // Allowed flat mcp_pi_bash roundtrip (session/update + permission ask use flat name only).
  const step1 = await collect(
    adapter.stream({
      ...base,
      messages: [sys, user('u1', 'CALL bash {"command":"pwd"}')],
    }),
  )
  assert.equal(finishOf(step1).reason.kind, 'tool-calls')
  const [call1] = callsOf(step1)
  assert.equal(call1.name, 'bash')
  const resumed1 = await collect(
    adapter.stream({
      ...base,
      messages: [
        sys,
        user('u1', 'CALL bash {"command":"pwd"}'),
        assistantFrom('a1', step1),
        tool('t1', call1.id, '/workspace'),
      ],
    }),
  )
  assert.equal(finishOf(resumed1).reason.kind, 'stop')
  assert.equal(textOf(resumed1), 'RESULT(bash)=/workspace')

  // Status-only tool_call_update (without name) preserves initial flat identity,
  // both when request_permission repeats name and when it omits name.
  const statusStep = await collect(
    adapter.stream({
      ...base,
      messages: [sys, user('u2', 'STATUSUPDCALL read_file {"path":"README.md"}')],
    }),
  )
  assert.equal(finishOf(statusStep).reason.kind, 'tool-calls')
  const [statusCall] = callsOf(statusStep)
  assert.equal(statusCall.name, 'read_file')
  const statusResumed = await collect(
    adapter.stream({
      ...base,
      messages: [
        sys,
        user('u2', 'STATUSUPDCALL read_file {"path":"README.md"}'),
        assistantFrom('a2', statusStep),
        tool('t2', statusCall.id, 'ok'),
      ],
    }),
  )
  assert.equal(textOf(statusResumed), 'RESULT(read_file)=ok')

  const bareAskStep = await collect(
    adapter.stream({
      ...base,
      messages: [
        sys,
        user('u3', 'STATUSUPDCALL_BAREASK read_file {"path":"README.md"}'),
      ],
    }),
  )
  assert.equal(finishOf(bareAskStep).reason.kind, 'tool-calls')
  const [bareAskCall] = callsOf(bareAskStep)
  assert.equal(bareAskCall.name, 'read_file')
  const bareAskResumed = await collect(
    adapter.stream({
      ...base,
      messages: [
        sys,
        user('u3', 'STATUSUPDCALL_BAREASK read_file {"path":"README.md"}'),
        assistantFrom('a3', bareAskStep),
        tool('t3', bareAskCall.id, 'ok-bare'),
      ],
    }),
  )
  assert.equal(textOf(bareAskResumed), 'RESULT(read_file)=ok-bare')

  // Flat mcp_pi_pi_call_tool dispatches the underlying Pi tool and resumes to completion.
  const dispatchStep = await collect(
    adapter.stream({
      ...base,
      messages: [
        sys,
        user(
          'u4',
          'CALL pi_call_tool {"name":"mcp_pi_read_file","arguments":{"path":"README.md"}}',
        ),
      ],
    }),
  )
  assert.equal(finishOf(dispatchStep).reason.kind, 'tool-calls')
  const [dispatched] = callsOf(dispatchStep)
  assert.equal(dispatched.name, 'read_file')
  assert.deepEqual(JSON.parse(dispatched.arguments), { path: 'README.md' })
  const dispatchResumed = await collect(
    adapter.stream({
      ...base,
      messages: [
        sys,
        user(
          'u4',
          'CALL pi_call_tool {"name":"mcp_pi_read_file","arguments":{"path":"README.md"}}',
        ),
        assistantFrom('a4', dispatchStep),
        tool('t4', dispatched.id, 'ok-dispatch'),
      ],
    }),
  )
  assert.equal(finishOf(dispatchResumed).reason.kind, 'stop')
  assert.equal(textOf(dispatchResumed), 'RESULT(pi_call_tool)=ok-dispatch')

  // Nameless MCP loading probe is allowed after handshake, but unreported
  // zero-input requests carrying non-Pi or empty-suffix names are rejected.
  const probes = await collect(
    adapter.stream({
      ...base,
      messages: [
        sys,
        user(
          'u5',
          [
            'PROBECALL',
            'PROBEFLAT manage_subagents',
            'PROBEFLAT mcp_other_list',
            'PROBEFLAT mcp_pi_',
          ].join('\n'),
        ),
      ],
    }),
  )
  assert.equal(finishOf(probes).reason.kind, 'stop')
  assert.equal(
    textOf(probes),
    [
      'PROBE_OK:allow-once',
      'PROBE_DENIED:reject-once',
      'PROBE_DENIED:reject-once',
      'PROBE_DENIED:reject-once',
    ].join(' | '),
  )

  // Reported native, foreign-MCP, and empty-suffix flat names are rejected.
  const nonPi = await collect(
    adapter.stream({
      ...base,
      messages: [
        sys,
        user(
          'u6',
          [
            'NATIVECALL bash {"command":"ls"}',
            'NATIVECALL mcp_other_read {"path":"a"}',
            'NATIVECALL mcp_pi_ {}',
          ].join('\n'),
        ),
      ],
    }),
  )
  assert.equal(finishOf(nonPi).reason.kind, 'stop')
  assert.equal(
    textOf(nonPi),
    [
      'RESULT(bash)=PERMISSION_REJECTED',
      'RESULT(mcp_other_read)=PERMISSION_REJECTED',
      'RESULT(mcp_pi_)=PERMISSION_REJECTED',
    ].join(' | '),
  )

  // Permission requests claiming a different flat name than reported are rejected.
  const flatConflicts = await collect(
    adapter.stream({
      ...base,
      messages: [
        sys,
        user(
          'u7',
          [
            'FLATCONFLICTCALL mcp_pi_bash {"command":"ls"} ;; mcp_pi_read_file',
            'FLATCONFLICTCALL mcp_pi_bash {"command":"ls"} ;; bash',
            'FLATCONFLICTCALL mcp_pi_bash {"command":"ls"} ;; mcp_other_exec',
          ].join('\n'),
        ),
      ],
    }),
  )
  assert.equal(finishOf(flatConflicts).reason.kind, 'stop')
  assert.equal(
    textOf(flatConflicts),
    [
      'RESULT(mcp_pi_bash)=PERMISSION_REJECTED',
      'RESULT(mcp_pi_bash)=PERMISSION_REJECTED',
      'RESULT(mcp_pi_bash)=PERMISSION_REJECTED',
    ].join(' | '),
  )

  // Bidirectional and intra-Pi flat tool_call_update conflicts lock down the call id.
  const updateConflicts = await collect(
    adapter.stream({
      ...base,
      messages: [
        sys,
        user(
          'u8',
          [
            'FLATCONFLICTUPDCALL mcp_pi_bash {"command":"ls"} ;; mcp_pi_read_file',
            'FLATCONFLICTUPDCALL mcp_pi_bash {"command":"ls"} ;; read_file',
            'FLATCONFLICTUPDCALL bash {"command":"ls"} ;; mcp_pi_read_file',
          ].join('\n'),
        ),
      ],
    }),
  )
  assert.equal(finishOf(updateConflicts).reason.kind, 'stop')
  assert.equal(
    textOf(updateConflicts),
    [
      'RESULT(mcp_pi_bash)=PERMISSION_REJECTED SECOND_CLAIM_mcp_pi_read_file_DENIED',
      'RESULT(mcp_pi_bash)=PERMISSION_REJECTED SECOND_CLAIM_read_file_DENIED',
      'RESULT(bash)=PERMISSION_REJECTED SECOND_CLAIM_mcp_pi_read_file_DENIED',
    ].join(' | '),
  )

  // Contradictory _meta alongside flat native or top-level Pi names is rejected.
  const mixedMeta = await collect(
    adapter.stream({
      ...base,
      messages: [
        sys,
        user(
          'u9',
          [
            'MIXEDMETACALL bash pi read_file {"path":"a"}',
            'TOPCONFLICTMETACALL mcp_pi_bash pi bash other exec {"command":"ls"}',
          ].join('\n'),
        ),
      ],
    }),
  )
  assert.equal(finishOf(mixedMeta).reason.kind, 'stop')
  assert.equal(
    textOf(mixedMeta),
    [
      'RESULT(bash)=PERMISSION_REJECTED',
      'RESULT(mcp_pi_bash)=PERMISSION_REJECTED',
    ].join(' | '),
  )
})

test('structuredToolMeta reconciles explicit fields with flat names and flags contradictions', () => {
  assert.deepEqual(
    structuredToolMeta({
      toolCallId: 'call_1',
      title: 'Run mcp_pi_read',
      rawInput: { name: 'mcp_pi_read' },
    }),
    {},
  )
  assert.deepEqual(structuredToolMeta({ name: 'mcp_pi_read' }), {
    serverName: 'pi',
    toolName: 'read',
  })
  assert.deepEqual(
    structuredToolMeta({
      name: 'mcp_pi_read',
      mcpServerName: 'pi',
      mcpToolName: 'read',
    }),
    { serverName: 'pi', toolName: 'read' },
  )
  assert.deepEqual(
    structuredToolMeta({
      name: 'mcp_pi_read',
      mcpServerName: 'pi',
    }),
    { serverName: 'pi', toolName: 'read' },
  )
  assert.deepEqual(
    structuredToolMeta({
      name: 'mcp_pi_read',
      mcpToolName: 'read',
    }),
    { serverName: 'pi', toolName: 'read' },
  )
  assert.deepEqual(
    structuredToolMeta({
      name: 'mcp_pi_read',
      mcpServerName: 'pi',
      _meta: { server: 'pi', tool: 'read' },
    }),
    { serverName: 'pi', toolName: 'read' },
  )
  assert.deepEqual(
    structuredToolMeta({
      name: 'mcp_other_x',
      mcpServerName: 'other',
      mcpToolName: 'x',
    }),
    { serverName: 'other', toolName: 'x' },
  )
  assert.deepEqual(structuredToolMeta({ name: 'mcp_other_read' }), {
    serverName: 'non-pi:mcp_other_read',
    toolName: 'mcp_other_read',
  })
  assert.deepEqual(structuredToolMeta({ name: 'mcp_pi_' }), {
    serverName: 'non-pi:mcp_pi_',
    toolName: 'mcp_pi_',
  })
  assert.deepEqual(
    structuredToolMeta({
      mcpServerName: 'pi',
      mcpToolName: 'bash',
      _meta: { server: 'other', tool: 'exec' },
    }),
    { serverName: 'pi', toolName: 'bash', conflict: true },
  )
  assert.deepEqual(
    structuredToolMeta({
      name: 'mcp_pi_bash',
      mcpServerName: 'pi',
      mcpToolName: 'bash',
      _meta: { server: 'other', tool: 'exec' },
    }),
    { serverName: 'pi', toolName: 'bash', conflict: true },
  )
  assert.deepEqual(
    structuredToolMeta({
      _meta: { mcpServerName: 'pi', server: 'other' },
    }),
    { serverName: 'pi', conflict: true },
  )
  assert.deepEqual(
    structuredToolMeta({
      name: 'mcp_pi_read',
      mcpServerName: 'other',
      mcpToolName: 'x',
    }),
    { serverName: 'other', toolName: 'x', conflict: true },
  )
  assert.deepEqual(
    structuredToolMeta({
      name: 'bash',
      _meta: { server: 'pi', tool: 'read' },
    }),
    { serverName: 'pi', toolName: 'read', conflict: true },
  )
  assert.deepEqual(
    structuredToolMeta({
      name: 'bash',
      mcpServerName: 'pi',
    }),
    { serverName: 'pi', toolName: 'bash', conflict: true },
  )
  assert.deepEqual(
    structuredToolMeta({
      name: 'bash',
      mcpToolName: 'bash',
    }),
    { serverName: 'non-pi:bash', toolName: 'bash', conflict: true },
  )
  assert.deepEqual(
    structuredToolMeta({
      name: 'bash',
      mcpServerName: 'non-pi:bash',
    }),
    { serverName: 'non-pi:bash', toolName: 'bash', conflict: true },
  )
  assert.deepEqual(
    structuredToolMeta({
      name: 'mcp_pi_bash',
      mcpToolName: 'read',
    }),
    { serverName: 'pi', toolName: 'read', conflict: true },
  )
})

test('the MCP bridge enforces per-tenant bearer secrets and drops the conversationId fallback', async (t) => {
  const { adapter, mcps } = makeRuntime(t)
  const base = {
    provider: 'antigravity',
    model: 'gemini-4-argon',
    tools: [bash],
  }
  await collect(
    adapter.stream({
      ...base,
      sessionId: 'S28',
      messages: [sys, user('u1', 'hello')],
    }),
  )
  await collect(
    adapter.stream({
      ...base,
      sessionId: 'S29',
      messages: [sys, user('u1', 'hello')],
    }),
  )
  const records = mcps().slice(-2)
  assert.equal(records.length, 2)
  const [first, second] = records
  const post = (url, authorization, body) =>
    fetch(url, {
      method: 'POST',
      headers: {
        'content-type': 'application/json',
        accept: 'application/json, text/event-stream',
        authorization,
      },
      body: JSON.stringify(body),
    })

  // Tenant A's secret is rejected on Tenant B's endpoint.
  const cross = await post(second.url, first.authorization, {
    jsonrpc: '2.0',
    id: 1,
    method: 'tools/list',
    params: {},
  })
  assert.equal(cross.status, 401)

  // The tenant-less root path never exposes tools/list, even with a valid secret.
  const rootUrl = new URL(second.url)
  rootUrl.pathname = '/mcp'
  const root = await post(rootUrl.href, second.authorization, {
    jsonrpc: '2.0',
    id: 2,
    method: 'tools/list',
    params: {},
  })
  assert.equal(root.status, 401)

  // A valid tenant whose conversationId names another session fails with a tenant mismatch.
  const forged = await post(first.url, first.authorization, {
    jsonrpc: '2.0',
    id: 3,
    method: 'tools/call',
    params: {
      name: 'bash',
      arguments: { command: 'ls' },
      _meta: { 'antigravity.google/conversation_id': 's1-forged' },
    },
  })
  assert.equal(forged.status, 200)
  const forgedText = await forged.text()
  assert.match(forgedText, /Tenant session mismatch/)
  assert.match(forgedText, /"isError":true/)

  // The genuine tenant still lists its own tools.
  const own = await post(second.url, second.authorization, {
    jsonrpc: '2.0',
    id: 4,
    method: 'tools/list',
    params: {},
  })
  assert.equal(own.status, 200)
  const ownBody = await own.json()
  assert.ok(ownBody.result.tools.some((t) => t.name === 'pi_call_tool'))
})

test('a session reset revokes its tenant secret immediately', async (t) => {
  const { adapter, mcps } = makeRuntime(t)
  await collect(
    adapter.stream({
      provider: 'antigravity',
      model: 'gemini-4-argon',
      tools: [bash],
      messages: [
        { role: 'user', content: [{ type: 'text', text: 'title this' }] },
      ],
    }),
  )
  const [record] = mcps().slice(-1)
  assert.ok(record.url, 'the anonymous session mounted the MCP bridge')
  const res = await fetch(record.url, {
    method: 'POST',
    headers: {
      'content-type': 'application/json',
      accept: 'application/json',
      authorization: record.authorization,
    },
    body: JSON.stringify({
      jsonrpc: '2.0',
      id: 1,
      method: 'tools/list',
      params: {},
    }),
  })
  assert.equal(res.status, 401)
})

test('maxLiveSessions rejects overflow with CAPACITY_EXCEEDED and evicts the oldest idle session', async (t) => {
  const { adapter, runtime } = makeRuntime(t, { config: { maxLiveSessions: 2 } })
  const base = { provider: 'antigravity', model: 'gemini-4-argon', tools: [bash] }
  const stepA = await collect(
    adapter.stream({
      ...base,
      sessionId: 'CAP-A',
      messages: [sys, user('a', 'CALL bash {"command":"hold"}')],
    }),
  )
  await collect(
    adapter.stream({
      ...base,
      sessionId: 'CAP-B',
      messages: [sys, user('b', 'CALL bash {"command":"hold"}')],
    }),
  )
  assert.equal(runtime.status().activeTurns, 2)
  assert.ok(runtime.status().liveSessions <= 2)

  // The third concurrent session is rejected immediately instead of queueing.
  await assert.rejects(
    collect(
      adapter.stream({
        ...base,
        sessionId: 'CAP-C',
        messages: [sys, user('c', 'hello')],
      }),
    ),
    (error) =>
      error?.code === 'RATE_LIMIT' && /CAPACITY_EXCEEDED/.test(error.message),
  )
  assert.ok(runtime.status().liveSessions <= 2)

  // Once a live session finishes, a new one evicts the oldest idle and succeeds.
  const [callA] = callsOf(stepA)
  await collect(
    adapter.stream({
      ...base,
      sessionId: 'CAP-A',
      messages: [
        sys,
        user('a', 'x'),
        assistantFrom('a1', stepA),
        tool('t1', callA.id, 'done'),
      ],
    }),
  )
  const third = await collect(
    adapter.stream({
      ...base,
      sessionId: 'CAP-C',
      messages: [sys, user('c', 'hello')],
    }),
  )
  assert.equal(finishOf(third).reason.kind, 'stop')
  const live = runtime.status().liveSessions
  assert.ok(live <= 2, `liveSessions=${live} exceeded the cap`)
  assert.ok(runtime.conversations.has('CAP-C'))
})

test('dynamic tool additions, removals, and same-turn unlocks keep the ACP session alive and dispatch via pi_call_tool', async (t) => {
  const { adapter, prompts } = makeRuntime(t)
  const session = {
    provider: 'antigravity',
    model: 'gemini-4-argon',
    sessionId: 'S18',
  }
  const toolList = {
    name: 'tool_list',
    description: 'Open a tool group',
    parameters: {
      type: 'object',
      properties: { group: { type: 'string' } },
      required: ['group'],
    },
  }
  const preview = {
    name: 'preview_page',
    description: 'Preview a page URL',
    parameters: {
      type: 'object',
      properties: { url: { type: 'string' } },
      required: ['url'],
    },
  }

  // Scenario A: same-turn unlock during deliverResults immediately allows pi_call_tool without session rebuild.
  const turn1Prompt = [
    'CALL tool_list {"group":"ui"}',
    'CALL pi_call_tool {"name":"preview_page","arguments":{"url":"http://127.0.0.1:3000"}}',
  ].join('\n')
  const s1 = await collect(
    adapter.stream({
      ...session,
      tools: [toolList],
      messages: [sys, user('u1', turn1Prompt)],
    }),
  )
  assert.equal(finishOf(s1).reason.kind, 'tool-calls')
  const [c1] = callsOf(s1)
  assert.equal(c1.name, 'tool_list')
  assert.deepEqual(prompts()[0].tools, [
    'tool_list',
    'pi_await_result',
    'pi_call_tool',
  ])

  let hist = [
    sys,
    user('u1', turn1Prompt),
    assistantFrom('a1', s1),
    tool('t1', c1.id, 'opened ui'),
  ]
  const s2 = await collect(
    adapter.stream({ ...session, tools: [toolList, preview], messages: hist }),
  )
  assert.equal(finishOf(s2).reason.kind, 'tool-calls')
  const [c2] = callsOf(s2)
  assert.equal(c2.name, 'preview_page')
  assert.deepEqual(JSON.parse(c2.arguments), { url: 'http://127.0.0.1:3000' })

  hist = [...hist, assistantFrom('a2', s2), tool('t2', c2.id, 'preview-ready')]
  const s3 = await collect(
    adapter.stream({ ...session, tools: [toolList, preview], messages: hist }),
  )
  assert.equal(finishOf(s3).reason.kind, 'stop')
  assert.equal(
    prompts().length,
    1,
    'same-turn unlock resumed the live ACP turn without sending a second prompt',
  )
  assert.match(
    textOf(s3),
    /<harness_tool_update>[\s\S]*tool available via mcp_pi_pi_call_tool with \{"name":"preview_page"/,
  )
  assert.match(textOf(s3), /RESULT\(pi_call_tool\)=preview-ready/)

  // Scenario B: cross-turn tool addition sends <harness_tool_update>, keeps the same ACP session, and has no <pi_history>.
  hist = [
    ...hist,
    assistantFrom('a3', s3),
    user(
      'u2',
      'CALL pi_call_tool {"name":"read_file","arguments":{"path":"README.md"}}',
    ),
  ]
  const s4 = await collect(
    adapter.stream({
      ...session,
      tools: [toolList, preview, read],
      messages: hist,
    }),
  )
  assert.equal(finishOf(s4).reason.kind, 'tool-calls')
  assert.equal(prompts()[1].session, prompts()[0].session)
  assert.doesNotMatch(prompts()[1].text, /<pi_history>/)
  assert.match(
    prompts()[1].text,
    /^<harness_tool_update>\n\[tool available via mcp_pi_pi_call_tool with \{"name":"read_file"/,
  )
  assert.deepEqual(
    prompts()[1].tools,
    ['tool_list', 'pi_await_result', 'pi_call_tool'],
    'advertised MCP tool prefix stays frozen',
  )
  const [c3] = callsOf(s4)
  assert.equal(c3.name, 'read_file')
  hist = [...hist, assistantFrom('a4', s4), tool('t3', c3.id, 'readme-body')]
  const s5 = await collect(
    adapter.stream({
      ...session,
      tools: [toolList, preview, read],
      messages: hist,
    }),
  )
  assert.equal(finishOf(s5).reason.kind, 'stop')
  assert.equal(textOf(s5), 'RESULT(pi_call_tool)=readme-body')

  // Scenario C: removing tools notifies <harness_tool_update> and rejects pi_call_tool without rebuilding the session.
  hist = [
    ...hist,
    assistantFrom('a5', s5),
    user(
      'u3',
      'CALL pi_call_tool {"name":"read_file","arguments":{"path":"README.md"}}',
    ),
  ]
  const s6 = await collect(
    adapter.stream({ ...session, tools: [], messages: hist }),
  )
  assert.equal(finishOf(s6).reason.kind, 'stop')
  assert.equal(prompts()[2].session, prompts()[0].session)
  assert.doesNotMatch(prompts()[2].text, /<pi_history>/)
  assert.match(prompts()[2].text, /\[tool disabled: read_file\]/)
  assert.match(prompts()[2].text, /\[tool disabled: tool_list\]/)
  assert.match(textOf(s6), /The harness has no tool named read_file/)

  // Scenario D: re-enabling an initially advertised tool emits [tool restored: ...] on the same session.
  hist = [
    ...hist,
    assistantFrom('a6', s6),
    user('u4', 'CALL tool_list {"group":"core"}'),
  ]
  const s7 = await collect(
    adapter.stream({ ...session, tools: [toolList], messages: hist }),
  )
  assert.equal(finishOf(s7).reason.kind, 'tool-calls')
  assert.equal(prompts()[3].session, prompts()[0].session)
  assert.match(prompts()[3].text, /\[tool restored: mcp_pi_tool_list\]/)
  const [c4] = callsOf(s7)
  hist = [...hist, assistantFrom('a7', s7), tool('t4', c4.id, 'restored-ok')]
  const s8 = await collect(
    adapter.stream({ ...session, tools: [toolList], messages: hist }),
  )
  assert.equal(textOf(s8), 'RESULT(tool_list)=restored-ok')

  // Scenario E: a main session opened with no initial tools still mounts the MCP bridge for later dynamic tools.
  const emptyInit = {
    provider: 'antigravity',
    model: 'gemini-4-argon',
    sessionId: 'S18-empty',
  }
  const e1 = await collect(
    adapter.stream({
      ...emptyInit,
      tools: [],
      messages: [sys, user('eu1', 'hello')],
    }),
  )
  assert.deepEqual(prompts().at(-1).tools, ['pi_await_result', 'pi_call_tool'])
  const eHist = [
    sys,
    user('eu1', 'hello'),
    assistantFrom('ea1', e1),
    user(
      'eu2',
      'CALL pi_call_tool {"name":"bash","arguments":{"command":"echo hi"}}',
    ),
  ]
  const e2 = await collect(
    adapter.stream({ ...emptyInit, tools: [bash], messages: eHist }),
  )
  assert.equal(finishOf(e2).reason.kind, 'tool-calls')
  assert.equal(prompts().at(-1).session, prompts().at(-2).session)
  const [ec] = callsOf(e2)
  const e3 = await collect(
    adapter.stream({
      ...emptyInit,
      tools: [bash],
      messages: [...eHist, assistantFrom('ea2', e2), tool('et1', ec.id, 'hi')],
    }),
  )
  assert.equal(textOf(e3), 'RESULT(pi_call_tool)=hi')
})


test('Windows preflight locates agy.exe in LOCALAPPDATA and PATH while skipping IDE shims and non-executable wrappers', async () => {
  const root = mkdtempSync(join(tmpdir(), 'agy-win-preflight-'))
  const ideBin = join(root, 'Programs', 'Antigravity', 'bin')
  const pathBin = join(root, 'custom-bin')
  const localAppData = join(root, 'AppData', 'Local')
  mkdirSync(ideBin, { recursive: true })
  mkdirSync(pathBin, { recursive: true })
  // Extensionless IDE shell shim and .cmd wrapper must not match on win32.
  writeFileSync(join(ideBin, 'agy'), '#!/bin/sh\n')
  writeFileSync(join(ideBin, 'agy.cmd'), '@echo off\r\n')
  const pathAgyExe = join(pathBin, 'agy.exe')
  writeFileSync(pathAgyExe, 'MZ')

  assert.equal(
    resolveAgyBinary('', {
      platform: 'win32',
      home: root,
      env: { LOCALAPPDATA: localAppData, Path: `${ideBin};"${pathBin}"` },
    }),
    pathAgyExe,
  )

  const defaultWinExe = join(localAppData, 'agy', 'bin', 'agy.exe')
  mkdirSync(dirname(defaultWinExe), { recursive: true })
  writeFileSync(defaultWinExe, 'MZ')
  assert.equal(
    resolveAgyBinary('', {
      platform: 'win32',
      home: root,
      env: { LOCALAPPDATA: localAppData, PATH: `${ideBin};${pathBin}` },
    }),
    defaultWinExe,
  )

  assert.throws(
    () => assertSupportedAgyVersion('1.5.22', defaultWinExe),
    /1\.5\.22.*agy update/,
  )
  assert.doesNotThrow(() => assertSupportedAgyVersion('1.5.23', defaultWinExe))
  assert.doesNotThrow(() =>
    assertSupportedAgyVersion('Antigravity CLI 1.5.23', defaultWinExe),
  )
  assert.doesNotThrow(() =>
    assertSupportedAgyVersion('fake-agy 0.0.1', defaultWinExe),
  )

  // File-backed OAuth token sync seeds isolated home and updates only when source is newer.
  const cliAuthDir = join(root, '.gemini', 'antigravity-cli')
  const isolatedHome = join(root, '.pi', 'agent', 'cache', 'antigravity-acp')
  mkdirSync(cliAuthDir, { recursive: true })
  const srcToken = join(cliAuthDir, 'antigravity-oauth-token')
  const dstToken = join(isolatedHome, 'agy', 'antigravity-oauth-token')
  writeFileSync(srcToken, 'token-v1')
  utimesSync(srcToken, 1_700_000_100, 1_700_000_100)
  prepareHome(isolatedHome, root)
  assert.equal(readFileSync(dstToken, 'utf8'), 'token-v1')

  // Newer refreshed token in isolated home is preserved over older CLI token.
  writeFileSync(dstToken, 'token-refreshed')
  utimesSync(dstToken, 1_700_000_200, 1_700_000_200)
  syncOAuthToken(isolatedHome, root)
  assert.equal(readFileSync(dstToken, 'utf8'), 'token-refreshed')

  // Fresh terminal `agy` sign-in updates isolated home when source mtime advances.
  writeFileSync(srcToken, 'token-v3')
  utimesSync(srcToken, 1_700_000_300, 1_700_000_300)
  syncOAuthToken(isolatedHome, root)
  assert.equal(readFileSync(dstToken, 'utf8'), 'token-v3')
})

test('multi-turn tool calls mint distinct session-wide IDs', async (t) => {
  const { adapter } = makeRuntime(t)
  const base = {
    provider: 'antigravity',
    model: 'gemini-4-argon',
    sessionId: 'S-unique',
    tools: [bash],
  }
  let history = [sys]
  const seenCallIds = new Set()
  const runTurn = async (turnIdx) => {
    history = [
      ...history,
      user(`u${turnIdx}`, `CALL bash {"command":"echo turn-${turnIdx}"}`),
    ]
    const step1 = await collect(adapter.stream({ ...base, messages: history }))
    assert.equal(finishOf(step1).reason.kind, 'tool-calls')
    const [call] = callsOf(step1)
    assert.match(
      call.id,
      /^agy_[0-9a-f]{12}_1$/,
      'ToolCallId uses [a-z0-9_] only for cross-provider safety',
    )
    assert.equal(
      seenCallIds.has(call.id),
      false,
      `turn ${turnIdx} repeated ToolCallId ${call.id}`,
    )
    seenCallIds.add(call.id)

    history = [
      ...history,
      assistantFrom(`a${turnIdx}-1`, step1),
      tool(`t${turnIdx}`, call.id, `out-${turnIdx}`),
    ]
    const step2 = await collect(adapter.stream({ ...base, messages: history }))
    assert.equal(finishOf(step2).reason.kind, 'stop')
    history = [...history, assistantFrom(`a${turnIdx}-2`, step2)]
  }
  await runTurn(1)
  await runTurn(2)
  await runTurn(3)
  assert.equal(seenCallIds.size, 3)
})

test('last turn reports both transport failures and provider error outcomes', async (t) => {
  const { runtime } = makeRuntime(t)
  const proc = await runtime.ensureReady()
  const prompt = t.mock.method(proc, 'prompt', async () => ({ stopReason: 'refusal' }))
  prompt.mock.mockImplementationOnce(async () => {
    throw new Error('Prompt transport failed')
  })
  const request = {
    model: 'gemini-4-argon',
    sessionId: 'STATUS-ERROR',
    messages: [sys, user('error', 'hello')],
  }
  await assert.rejects(
    collect(runtime.stream(request)),
    /Prompt transport failed/,
  )
  assert.equal(runtime.status().lastTurn.outcome, 'error')
  assert.ok(runtime.status().lastTurn.durationMs >= 0)
  const chunks = await collect(runtime.stream(request))
  assert.equal(finishOf(chunks).reason.kind, 'error')
  assert.equal(runtime.status().lastTurn.outcome, 'error')
})

test('dispose cancels blocked preflight without resurrecting shared startup', { timeout: 1_500 }, async (t) => {
  const entered = deferred()
  const resume = deferred()
  let spawned = 0
  const { runtime } = makeRuntime(t, { host: {
    runCommand: async () => {
      entered.resolve()
      await resume.promise
      return { code: 0, stdout: 'fake-agy 0.0.1', stderr: '' }
    },
    spawnAcp: () => { spawned++; throw new Error('unexpected spawn') },
  } })
  const first = runtime.ensureReady()
  const second = runtime.ensureReady()
  const failures = Promise.all([assert.rejects(first, /disposed/), assert.rejects(second, /disposed/)])
  await entered.promise
  try {
    await Promise.all([runtime.dispose(), runtime.dispose(), failures])
  } finally {
    resume.resolve()
  }
  await failures
  assert.equal(spawned, 0)
  assert.equal(runtime.process, undefined)
  assert.equal(runtime.bridge.server, undefined)
})

test('dispose drains bridge binding before closing its listener', async (t) => {
  const { runtime } = makeRuntime(t)
  const entered = deferred()
  const resume = deferred()
  const bind = runtime.bridge.start.bind(runtime.bridge)
  t.mock.method(runtime.bridge, 'start', async () => {
    entered.resolve()
    await resume.promise
    await bind()
  })
  const startup = assert.rejects(runtime.ensureReady(), /disposed/)
  await entered.promise
  const disposal = runtime.dispose()
  assert.equal(disposal, runtime.dispose())
  resume.resolve()
  await Promise.all([startup, disposal])
  assert.equal(runtime.bridge.server, undefined)
  assert.equal(runtime.process, undefined)
})

test('dispose stops a child blocked in the ACP initialize RPC', { timeout: 1_500 }, async (t) => {
  const entered = deferred()
  const exited = deferred()
  let terminated = 0
  const { runtime } = makeRuntime(t, { host: { spawnAcp: () => ({
    stdin: new Writable({ write(_data, _encoding, done) { entered.resolve(); done() } }),
    stdout: new PassThrough(),
    exited: exited.promise,
    terminate: () => { terminated++ },
    stderrTail: () => '',
  }) } })
  const startup = assert.rejects(runtime.ensureReady(), /disposed/)
  await entered.promise
  const initializing = runtime.process
  assert.ok(initializing)
  try {
    await Promise.all([runtime.dispose(), startup])
    assert.equal(exited.settled, false)
    assert.equal(initializing.peer.pending.size, 0)
    assert.equal(initializing.listeners.size, 0)
    assert.ok(terminated >= 1)
    assert.equal(initializing.alive, false)
    assert.equal(runtime.process, undefined)
    assert.equal(runtime.bridge.server, undefined)
  } finally {
    exited.resolve({ code: 0, signal: null })
    await runtime.dispose()
  }
})

function sendWireResult(request, wire, result) {
  wire.stdout.write(JSON.stringify({ jsonrpc: '2.0', id: request.id, result }) + '\n')
}

function exitBeforeWireReply(request, wire, result) {
  wire.exited.resolve({ code: 1, signal: null })
  sendWireResult(request, wire, result)
}

function exitAfterWireReply(request, wire, result) {
  sendWireResult(request, wire, result)
  wire.exited.resolve({ code: 1, signal: null })
}

function scriptedChild(exchanges) {
  const wire = { stdout: new PassThrough(), exited: deferred() }
  const methods = {
    initialize: (request) => sendWireResult(request, wire, {}),
    'session/close': (request) => sendWireResult(request, wire, {}),
    'session/cancel': () => {},
    ...exchanges,
  }
  return {
    stdout: wire.stdout, exited: wire.exited.promise, stderrTail: () => '',
    terminate: () => wire.exited.resolve({ code: 0, signal: null }),
    stdin: new Writable({ write(data, _encoding, done) {
      const request = JSON.parse(data)
      assert.equal(typeof methods[request.method], 'function', `unexpected wire method ${request.method}`)
      methods[request.method](request, wire)
      done()
    } }),
  }
}

function sessionWireResult(home, id) {
  mkdirSync(join(home, 'agy', 'conversations'), { recursive: true })
  writeFileSync(join(home, 'agy', 'conversations', `${id}.db`), 'session')
  return { sessionId: id, configOptions: [],
    models: { availableModels: [{ modelId: 'obsolete-model', name: 'Obsolete' }] },
    _meta: { antigravity: { tier: { name: 'Obsolete' } } } }
}

function selectionExchange(configId, action, configOptions = []) {
  return (request, wire) => {
    assert.equal(request.params.configId, configId)
    action(request, wire, { configOptions })
  }
}

function makeWireRuntime(t, sessionAction, selections = []) {
  const spawnAcp = t.mock.fn()
  const fixture = makeRuntime(t, { config: { maxLiveSessions: 1 }, host: { spawnAcp } })
  const old = scriptedChild({
    'session/new': (request, wire) => sessionAction(request, wire, sessionWireResult(fixture.home, 'late-1')),
    'session/set_config_option': (request, wire) => selections.shift()(request, wire),
  })
  const replacement = scriptedChild({
    'session/new': (request, wire) => sendWireResult(request, wire, sessionWireResult(fixture.home, 'late-2')),
    'session/set_config_option': selectionExchange('model', sendWireResult),
    'session/prompt': (request, wire) => {
      wire.stdout.write(JSON.stringify({ jsonrpc: '2.0', method: 'session/update', params: {
        sessionId: request.params.sessionId, update: { sessionUpdate: 'agent_message_chunk',
          content: { type: 'text', text: 'recovered' } },
      } }) + '\n')
      sendWireResult(request, wire, { stopReason: 'end_turn' })
    },
  })
  const children = [old, replacement]
  spawnAcp.mock.mockImplementation(() => children.shift())
  return { ...fixture, spawnAcp }
}

async function assertWireLoss(fixture, old, request) {
  const { runtime } = fixture
  await assert.rejects(collect(runtime.stream(request)), { code: 'TRANSPORT' })
  assert.equal(runtime.process, undefined)
  assert.equal(old.alive, false)
  assert.equal(old.listeners.size, 0)
  assert.equal(old.peer.pending.size, 0)
  assert.equal(runtime.conversations.size, 0)
  assert.equal(runtime.tenants.size, 0)
  assert.equal(runtime.status().liveSessions, 0)
  assert.equal(runtime.status().activeTurns, 0)
}

async function assertWireRecovery(fixture, request) {
  const { runtime, spawnAcp } = fixture
  const next = await collect(runtime.stream(request))
  assert.equal(textOf(next), 'recovered')
  assert.equal(finishOf(next).reason.kind, 'stop')
  assert.equal(spawnAcp.mock.callCount(), 2)
  const replacement = runtime.conversations.get(request.sessionId)
  assert.equal(replacement.session.process, runtime.process)
  assert.equal(replacement.session.process.alive, true)
  assert.equal(replacement.session.sessionId, 'late-2')
  assert.equal(runtime.tenants.size, 1)
  assert.equal(replacement.session.process.listeners.size, 1)
}

async function assertSessionReplyLoss(t, action) {
  const fixture = makeWireRuntime(t, action)
  const { runtime, home } = fixture
  const old = await runtime.ensureReady()
  const request = { model: 'gemini-4-argon', sessionId: 'owner', messages: [sys, user('u1', 'hello')] }
  await assertWireLoss(fixture, old, request)
  assert.equal(existsSync(join(home, 'agy', 'conversations', 'late-1.db')), false)
  assert.equal(runtime.catalog.isObserved(), false)
  assert.equal(runtime.catalog.tier(), undefined)
  assert.equal(existsSync(join(home, 'catalog.json')), false)
  await assertWireRecovery(fixture, request)
}

async function assertSelectionReplyLoss(t, selections) {
  const fixture = makeWireRuntime(t, sendWireResult, selections)
  const old = await fixture.runtime.ensureReady()
  const request = { model: 'gemini-4-argon', sessionId: 'owner', reasoningEffort: 'high', messages: [sys, user('u1', 'hello')] }
  await assertWireLoss(fixture, old, request)
  await assertWireRecovery(fixture, { ...request, sessionId: 'second' })
}

test('a buffered session/new reply cannot register a listener after stop', async (t) => {
  const child = scriptedChild({ 'session/new': (request, wire) => {
    sendWireResult(request, wire, { sessionId: 'buffered' })
    proc.stop()
  } })
  const proc = new AcpProcess({ argv: [], cwd: tmpdir(), clientName: 'test', clientVersion: '1', spawn: () => child })
  t.after(() => proc.stop())
  await proc.start(1_500)
  assert.deepEqual(await proc.newSession({}, { onUpdate() {} }, 1_500), { sessionId: 'buffered' })
  assert.equal(proc.alive, false)
  assert.equal(proc.listeners.size, 0)
  assert.equal(proc.peer.pending.size, 0)
})

test('session installation rejects exit before buffered reply', t => assertSessionReplyLoss(t, exitBeforeWireReply))
test('session installation rejects exit after buffered reply', t => assertSessionReplyLoss(t, exitAfterWireReply))

test('model selection rejects exit before buffered reply', t => assertSelectionReplyLoss(t, [
  selectionExchange('model', exitBeforeWireReply),
]))
test('model selection rejects exit after buffered reply', t => assertSelectionReplyLoss(t, [
  selectionExchange('model', exitAfterWireReply),
]))
test('thinking selection rejects exit before buffered reply', t => assertSelectionReplyLoss(t, [
  selectionExchange('model', sendWireResult, [{ id: 'thought_level', currentValue: 'low' }]),
  selectionExchange('thought_level', exitBeforeWireReply),
]))
test('thinking selection rejects exit after buffered reply', t => assertSelectionReplyLoss(t, [
  selectionExchange('model', sendWireResult, [{ id: 'thought_level', currentValue: 'low' }]),
  selectionExchange('thought_level', exitAfterWireReply),
]))

test('dispose rolls back a session/new reply that was already received', async (t) => {
  const { runtime, home } = makeRuntime(t)
  const proc = await runtime.ensureReady()
  const newSession = proc.newSession.bind(proc)
  const entered = deferred()
  const resume = deferred()
  let id
  t.mock.method(proc, 'newSession', async (...args) => {
    const result = await newSession(...args)
    id = result.sessionId
    entered.resolve()
    await resume.promise
    return result
  })
  const request = assert.rejects(collect(runtime.stream({
    model: 'gemini-4-argon', sessionId: 'closing', messages: [sys, user('closing', 'hello')],
  })), /disposed/)
  await entered.promise
  assert.equal(runtime.tenants.size, 1)
  await runtime.dispose()
  resume.resolve()
  await request
  assert.equal(runtime.conversations.size, 0)
  assert.equal(runtime.tenants.size, 0)
  assert.equal(proc.alive, false)
  assert.equal(proc.listeners.size, 0)
  assert.equal(existsSync(join(home, 'agy', 'conversations', `${id}.db`)), false)
})

async function assertDisposedLockWaiter(t, selectMutex, key) {
  const { runtime } = makeRuntime(t)
  const proc = await runtime.ensureReady()
  const mutex = selectMutex(runtime)
  const release = await mutex.acquire(key)
  t.after(release)
  const entered = deferred()
  const acquire = mutex.acquire.bind(mutex)
  t.mock.method(mutex, 'acquire', (...args) => {
    const waiting = acquire(...args)
    entered.resolve()
    return waiting
  })
  const request = assert.rejects(collect(runtime.stream({ model: 'gemini-4-argon', sessionId: 'queued',
    messages: [sys, user('queued', 'hello')] })), /disposed/)
  await entered.promise
  await runtime.dispose()
  await request
  assert.equal(runtime.conversations.size, 0)
  assert.equal(runtime.tenants.size, 0)
  assert.equal(proc.alive, false)
}

test('dispose rejects a conversation lock waiter before release', t =>
  assertDisposedLockWaiter(t, runtime => runtime.mutex, 'queued'))
test('dispose rejects a capacity lock waiter before release', t =>
  assertDisposedLockWaiter(t, runtime => runtime.capacityMutex, 'capacity'))

test('normal concurrent startup shares one initialized child', async (t) => {
  const { runtime, inits } = makeRuntime(t)
  const [first, second] = await Promise.all([runtime.ensureReady(), runtime.ensureReady()])
  assert.equal(first, second)
  assert.equal(first.alive, true)
  assert.equal(inits().length, 1)
  await runtime.dispose()
  await assert.rejects(runtime.ensureReady(), /disposed/)
  await assert.rejects(runtime.warmup(), /disposed/)
  await assert.rejects(runtime.readQuota(), /disposed/)
})

test('cancelling the last lock waiter cannot bypass the current holder', async () => {
  const { KeyedMutex } = await import('../src/util.ts')
  const mutex = new KeyedMutex()
  const release = await mutex.acquire('key')
  const controller = new AbortController()
  const cancelled = assert.rejects(mutex.acquire('key', controller.signal), /cancelled/)
  controller.abort(new Error('cancelled'))
  await cancelled
  let acquired = false
  const next = mutex.acquire('key').then((unlock) => { acquired = true; unlock() })
  await new Promise(setImmediate)
  assert.equal(acquired, false)
  release()
  await next
  assert.equal(acquired, true)
})

test('dispose drains discovery and discards its late catalog result', async (t) => {
  const { runtime } = makeRuntime(t)
  const proc = await runtime.ensureReady()
  const newSession = proc.newSession.bind(proc)
  const entered = deferred(), resume = deferred()
  t.mock.method(proc, 'newSession', async (...args) => {
    const result = await newSession(...args)
    entered.resolve()
    await resume.promise
    return result
  })
  const warmup = assert.rejects(runtime.warmup(), /disposed/)
  await entered.promise
  const disposal = runtime.dispose()
  resume.resolve()
  await Promise.all([warmup, disposal])
  assert.equal(runtime.catalog.isObserved(), false)
  assert.equal(proc.alive, false)
  assert.equal(proc.listeners.size, 0)
  assert.equal(runtime.bridge.server, undefined)
})

test('dispose during capacity eviction cannot register a replacement conversation', async (t) => {
  const { runtime } = makeRuntime(t, { config: { maxLiveSessions: 1 } })
  await collect(runtime.stream({
    model: 'gemini-4-argon', sessionId: 'old', messages: [sys, user('old', 'hello')],
  }))
  const proc = await runtime.ensureReady()
  const close = proc.closeSession.bind(proc)
  const entered = deferred(), resume = deferred()
  t.mock.method(proc, 'closeSession', async (...args) => {
    entered.resolve()
    await resume.promise
    await close(...args)
  })
  const request = assert.rejects(collect(runtime.stream({
    model: 'gemini-4-argon', sessionId: 'new', messages: [sys, user('new', 'hello')],
  })), /disposed/)
  await entered.promise
  await runtime.dispose()
  resume.resolve()
  await request
  assert.equal(runtime.conversations.size, 0)
  assert.equal(runtime.tenants.size, 0)
})

test('dispose during model selection cannot start a prompt', async (t) => {
  const { runtime, prompts } = makeRuntime(t)
  const proc = await runtime.ensureReady()
  const entered = deferred(), resume = deferred()
  t.mock.method(proc, 'setConfigOption', async () => {
    entered.resolve()
    await resume.promise
    return []
  })
  const request = assert.rejects(collect(runtime.stream({
    model: 'claude-sonnet-5-5', sessionId: 'selecting', messages: [sys, user('selecting', 'hello')],
  })), /disposed/)
  await entered.promise
  await runtime.dispose()
  resume.resolve()
  await request
  assert.equal(prompts().length, 0)
  assert.equal(runtime.conversations.size, 0)
})

test('parked cancellation settles bridge calls and releases capacity without a follow-up', async (t) => {
  const { runtime } = makeRuntime(t, { config: { maxLiveSessions: 1 } })
  const controller = new AbortController()
  const request = { model: 'gemini-4-argon', sessionId: 'park-owner', tools: [bash],
    signal: controller.signal, messages: [sys, user('u1', 'CALL bash {"command":"long"}')] }
  await collect(runtime.stream(request))
  const conv = runtime.conversations.get(request.sessionId)
  const turn = conv.turn
  const pending = [...turn.calls.values()].map((e) => e.call)
  assert.equal(pending.length, 1)
  controller.abort()
  assert.equal(runtime.status().activeTurns, 0)
  assert.equal((await pending[0].result.promise).isError, true)
  const chunks = await collect(runtime.stream({ model: request.model, sessionId: 'second', messages: [sys, user('u2', 'hello')] }))
  assert.equal(finishOf(chunks).reason.kind, 'stop')
})

test('tool-result microtask cancellation finishes aborted and recovers capacity', async (t) => {
  const { runtime } = makeRuntime(t, { config: { maxLiveSessions: 1 } })
  const controller = new AbortController()
  const request = { model: 'gemini-4-argon', sessionId: 'resume-owner', tools: [bash],
    signal: controller.signal, messages: [sys, user('u1', 'CALL bash {"command":"long"}')] }
  const first = await collect(runtime.stream(request))
  const conv = runtime.conversations.get(request.sessionId)
  const turn = conv.turn
  const [call] = [...turn.calls.values()].filter((e) => e.pending).map((e) => e.call)
  // Resolve the tool first, then abort before the resuming caller's next microtask.
  const cancelled = call.result.promise.then(() => controller.abort())
  const chunks = await collect(runtime.stream({ ...request, messages: [
    ...request.messages, assistantFrom('a1', first), tool('t1', call.id, 'finished'),
  ] }))
  await cancelled
  assert.deepEqual(chunks.map(chunk => chunk.type), ['finish'])
  assert.equal(finishOf(chunks).reason.kind, 'aborted')
  assert.equal(conv.turn, undefined)
  assert.equal(turn.cancellation.signal.aborted, true)
  assert.equal(turn.releaseSignal, undefined)
  assert.equal(runtime.status().activeTurns, 0)
  assert.equal(runtime.status().lastTurn.outcome, 'aborted')
  const next = await collect(runtime.stream({ model: request.model, sessionId: 'second',
    messages: [sys, user('u2', 'hello')] }))
  assert.equal(finishOf(next).reason.kind, 'stop')
})

test('already-aborted follow-up settles only its own parked session', async (t) => {
  const { runtime } = makeRuntime(t)
  const request = { model: 'gemini-4-argon', tools: [bash], messages: [sys, user('u1', 'CALL bash {"command":"long"}')] }
  await collect(runtime.stream({ ...request, sessionId: 'one' }))
  await collect(runtime.stream({ ...request, sessionId: 'two' }))
  const other = runtime.conversations.get('two').turn
  const chunks = await collect(runtime.stream({ ...request, sessionId: 'one', signal: AbortSignal.abort() }))
  assert.equal(finishOf(chunks).reason.kind, 'aborted')
  assert.equal(runtime.conversations.get('one').turn, undefined)
  assert.equal(runtime.conversations.get('two').turn, other)
  runtime.settleConversation('two')
  assert.equal(runtime.status().activeTurns, 0)
})

test('early iterator closure abandons a running turn before its first tool call', async (t) => {
  const { runtime } = makeRuntime(t)
  const stream = runtime.stream({ model: 'gemini-4-argon', sessionId: 'closed', tools: [bash],
    messages: [sys, user('u1', 'CALL bash {"command":"long"}')] })
  await stream.next()
  const turn = runtime.conversations.get('closed').turn
  await stream.return()
  assert.equal(runtime.status().activeTurns, 0)
  assert.equal(turn.cancellation.signal.aborted, true)
  assert.equal(turn.releaseSignal, undefined)
  assert.equal(turn.pendingCallCount, 0)
})

test('early iterator closure at the handoff finish abandons its tool waiter', async (t) => {
  const { runtime } = makeRuntime(t)
  const stream = runtime.stream({ model: 'gemini-4-argon', sessionId: 'closed', tools: [bash],
    messages: [sys, user('u1', 'CALL bash {"command":"long"}')] })
  const before = await Promise.all([stream.next(), stream.next(), stream.next(), stream.next(), stream.next(), stream.next(), stream.next()])
  assert.equal(before.at(-1).value.reason.kind, 'tool-calls')
  const turn = runtime.conversations.get('closed').turn
  const [call] = [...turn.calls.values()].map((e) => e.call)
  await stream.return()
  assert.equal(runtime.status().activeTurns, 0)
  assert.equal((await call.result.promise).isError, true)
  assert.equal(turn.pendingCallCount, 0)
  assert.equal(turn.releaseSignal, undefined)
})

async function assertBufferedCancellation(t, seed) {
  const { runtime } = makeRuntime(t)
  const conv = runtime.createConversation('buffered')
  const turn = conv.turn = new AcpTurn('buffered')
  const assertWaiters = seed(turn)
  const chunks = await collect(runtime.pump(conv, turn, { cancel() {} }, { model: 'test', signal: AbortSignal.abort() }, 'high'))
  assert.equal(chunks.length, 1)
  assert.equal(finishOf(chunks).reason.kind, 'aborted')
  assert.equal(conv.turn, undefined)
  await assertWaiters()
}

test('cancellation beats buffered text at runtime entry', t => assertBufferedCancellation(t, queueTerminalText))
test('cancellation beats buffered park at runtime entry', t => assertBufferedCancellation(t, queueTerminalTool))
test('cancellation beats buffered done at runtime entry', t => assertBufferedCancellation(t, queueTerminalDone))

test('old cancellation signals cannot cancel replacement turns', async (t) => {
  const { runtime } = makeRuntime(t)
  const conv = runtime.createConversation('replacement')
  const old = conv.turn = new AcpTurn('old')
  const controller = new AbortController()
  const call = old.park('bash', {})
  await collect(runtime.pump(conv, old, { cancel() {} }, { model: 'test', signal: controller.signal }, 'high'))
  runtime.dropTurn(conv, 'replaced')
  const replacement = conv.turn = new AcpTurn('new')
  controller.abort()
  old.events.push({ kind: 'done', result: { stopReason: 'cancelled' } })
  assert.equal(conv.turn, replacement)
  assert.equal((await call.result.promise).isError, true)
})

test('a parked tool survives sweeping regardless of elapsed idle time and resumes', async (t) => {
  const { runtime, prompts } = makeRuntime(t, { config: { idleSessionTtlMs: 1 } })
  const request = { model: 'gemini-4-argon', sessionId: 'long-tool', tools: [bash], messages: [sys, user('u1', 'CALL bash {"command":"long"}')] }
  const first = await collect(runtime.stream(request))
  const conv = runtime.conversations.get(request.sessionId)
  conv.lastUsedMs = 0
  runtime.sweep()
  assert.equal(runtime.conversations.get(request.sessionId), conv)
  const next = await collect(runtime.stream({ ...request, messages: [...request.messages, assistantFrom('a1', first), tool('t1', callsOf(first)[0].id, 'finished')] }))
  assert.equal(textOf(next), 'RESULT(bash)=finished')
  assert.equal(prompts().length, 1)
})

test('settling a session wakes a pending MCP await-result handler', async (t) => {
  const { runtime } = makeRuntime(t)
  const request = { model: 'gemini-4-argon', sessionId: 'mcp-waiter', tools: [bash],
    messages: [sys, user('u1', 'CALL bash {"command":"long"}')] }
  const chunks = await collect(runtime.stream(request))
  const conv = runtime.conversations.get(request.sessionId)
  const waiter = runtime.callTool({ tenantKey: conv.session.tenantKey, name: 'pi_await_result',
    arguments: { call_id: callsOf(chunks)[0].id }, signal: new AbortController().signal })
  runtime.settleConversation(request.sessionId)
  assert.equal((await waiter).isError, true)
})

test('late session callbacks and old signals cannot modify a replacement ACP session', async (t) => {
  const { runtime } = makeRuntime(t)
  const proc = await runtime.ensureReady()
  const open = proc.newSession.bind(proc)
  const callbacks = []
  t.mock.method(proc, 'newSession', (params, handlers, timeout) => {
    callbacks.push(handlers)
    return open(params, handlers, timeout)
  })
  const oldSignal = new AbortController()
  const request = { model: 'gemini-4-argon', sessionId: 'same', tools: [bash],
    messages: [sys, user('u1', 'CALL bash {"command":"long"}')] }
  await collect(runtime.stream({ ...request, signal: oldSignal.signal }))
  runtime.settleConversation('same')
  await collect(runtime.stream(request))
  const conv = runtime.conversations.get('same')
  const replacement = conv.turn
  const queued = replacement.events.size
  oldSignal.abort()
  callbacks[0].onUpdate({ sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'stale' } })
  callbacks[0].onUpdate({ sessionUpdate: 'tool_call', toolCallId: 'stale', kind: 'execute' })
  assert.equal(conv.turn, replacement)
  assert.equal(replacement.events.size, queued)
  assert.equal(conv.session.reportedToolCalls.has('stale'), false)
  assert.deepEqual(callbacks[0].onPermission({}), { outcome: 'cancelled' })
})

test('cancellation during the parallel-tool batching boundary suppresses the handoff', async (t) => {
  const { runtime } = makeRuntime(t)
  const conv = runtime.createConversation('batch-cancel')
  const turn = conv.turn = new AcpTurn('batch')
  const call = turn.park('bash', {})
  const controller = new AbortController()
  const wait = t.mock.method(turn.events, 'wait', turn.events.wait.bind(turn.events))
  wait.mock.mockImplementationOnce(async () => { controller.abort(); return false }, 1)
  const chunks = await collect(runtime.pump(conv, conv.turn, { cancel() {} }, { model: 'test', signal: controller.signal }, 'high'))
  assert.deepEqual(chunks.map(c => c.type), ['finish'])
  assert.equal(finishOf(chunks).reason.kind, 'aborted')
  assert.equal((await call.result.promise).isError, true)
})


async function dispatchFixture(t) {
  const { runtime } = makeRuntime(t, { config: { maxLiveSessions: 1 } })
  const proc = await runtime.ensureReady()
  const request = { model: 'gemini-4-argon', sessionId: 'dispatch', tools: [bash], messages: [sys, user('u1', 'hello')] }
  return { runtime, proc, request }
}

async function prepareToolContinuation(fixture) {
  const { runtime, request } = fixture
  request.messages = [sys, user('u1', 'CALL bash {"command":"long"}')]
  const first = await collect(runtime.stream(request))
  const turn = runtime.conversations.get(request.sessionId).turn
  const [call] = [...turn.calls.values()].filter((e) => e.pending).map((e) => e.call)
  turn.promptActive = false
  request.messages.push(assistantFrom('a1', first), tool('t1', call.id, 'done'))
}

async function assertDispatchRecovery(fixture, prompt) {
  const { runtime, request } = fixture
  assert.equal(runtime.status().activeTurns, 0)
  assert.equal(runtime.status().lastTurn.outcome, 'error')
  assert.equal(runtime.conversations.get(request.sessionId)?.turn, undefined)
  prompt.mock.restore()
  const next = await collect(runtime.stream({ ...request, sessionId: 'second', messages: [sys, user('u2', 'hello')] }))
  assert.equal(finishOf(next).reason.kind, 'stop')
}
test('synchronous prompt dispatch throw cleans a new turn', async (t) => {
  const fixture = await dispatchFixture(t)
  const { runtime, proc, request } = fixture
  const failure = new Error('synchronous dispatch failure')
  const prompt = t.mock.method(proc, 'prompt', () => {
    throw failure
  })
  await assert.rejects(collect(runtime.stream(request)), error => error.code === 'TRANSPORT' && error.cause === failure)
  await assertDispatchRecovery(fixture, prompt)
})

test('synchronous prompt dispatch exit then throw cleans a tool-continuation turn', async (t) => {
  const fixture = await dispatchFixture(t)
  await prepareToolContinuation(fixture)
  const { runtime, proc, request } = fixture
  const failure = new Error('synchronous dispatch failure')
  const prompt = t.mock.method(proc, 'prompt', () => {
    proc.stop()
    throw failure
  })
  await assert.rejects(collect(runtime.stream(request)), { code: 'TRANSPORT', message: 'Antigravity ACP process exited: ACP process stopped' })
  await assertDispatchRecovery(fixture, prompt)
})

test('process loss releases parked ownership and its waiter', async (t) => {
  const { runtime } = makeRuntime(t, { config: { maxLiveSessions: 1 } })
  const request = { model: 'gemini-4-argon', sessionId: 'lost-process', tools: [bash],
    messages: [sys, user('u1', 'CALL bash {"command":"long"}')] }
  await collect(runtime.stream(request))
  const conv = runtime.conversations.get(request.sessionId), turn = conv.turn
  const [call] = [...turn.calls.values()].map((e) => e.call)
  conv.session.process.stop()
  assert.equal(conv.turn, undefined)
  assert.equal(turn.cancellation.signal.aborted, false)
  assert.equal(turn.releaseSignal, undefined)
  assert.equal(runtime.status().activeTurns, 0)
  assert.equal((await call.result.promise).isError, true)
  const next = await collect(runtime.stream({ ...request, sessionId: 'second', messages: [sys, user('u2', 'hello')] }))
  assert.equal(finishOf(next).reason.kind, 'stop')
})

test('process loss keeps a running failure distinct from abort and recovers capacity', async (t) => {
  const { runtime } = makeRuntime(t, { config: { maxLiveSessions: 1 } })
  const request = { model: 'gemini-4-argon', sessionId: 'lost-process', tools: [bash],
    messages: [sys, user('u1', 'CALL bash {"command":"long"}')] }
  const stream = runtime.stream(request)
  await stream.next()
  const conv = runtime.conversations.get(request.sessionId), turn = conv.turn
  conv.session.process.stop()
  assert.equal(conv.turn, undefined)
  assert.equal(turn.cancellation.signal.aborted, false)
  assert.equal(turn.releaseSignal, undefined)
  assert.equal(runtime.status().activeTurns, 0)
  await assert.rejects(stream.next(), { code: 'TRANSPORT' })
  assert.equal(runtime.status().lastTurn.outcome, 'error')
  const next = await collect(runtime.stream({ ...request, sessionId: 'second', messages: [sys, user('u2', 'hello')] }))
  assert.equal(finishOf(next).reason.kind, 'stop')
})

test('conversation ownership lasts through asynchronous step cleanup', async (t) => {
  const { runtime } = makeRuntime(t, { config: { maxLiveSessions: 1 } })
  const proc = await runtime.ensureReady()
  const entered = deferred(), resume = deferred()
  const close = proc.closeSession.bind(proc)
  t.mock.method(proc, 'closeSession', async (...args) => {
    entered.resolve()
    await resume.promise
    return close(...args)
  })
  const request = { model: 'gemini-4-argon', sessionId: 'anon-cleanup',
    messages: [sys, user('u1', 'hello')] }
  const first = collect(runtime.stream(request))
  await entered.promise
  let acquired = false
  const lease = runtime.mutex.acquire(request.sessionId).then(release => {
    acquired = true
    return release
  })
  try {
    await new Promise(setImmediate)
    assert.equal(acquired, false, 'a replacement cannot enter before old session cleanup finishes')
  } finally {
    resume.resolve()
    await first
    const release = await lease
    release()
  }
  const second = await collect(runtime.stream({ ...request, sessionId: 'second' }))
  assert.equal(finishOf(second).reason.kind, 'stop')
  assert.equal(runtime.conversations.get('second').session.process, runtime.process)
})

test('process exit during tool block-start rejects the handoff and recovers capacity', async (t) => {
  const { runtime } = makeRuntime(t, { config: { maxLiveSessions: 1 } })
  const stream = runtime.stream({ model: 'gemini-4-argon', sessionId: 'exit-handoff', tools: [bash],
    messages: [sys, user('u1', 'CALL bash {"command":"long"}')] })
  const before = await Promise.all([stream.next(), stream.next(), stream.next(), stream.next()])
  assert.equal(before.at(-1).done, false)
  assert.equal(before.at(-1).value.type, 'block-start')
  assert.equal(before.at(-1).value.blockType, 'tool-call')
  const conv = runtime.conversations.get('exit-handoff')
  const turn = conv.turn
  const [call] = [...turn.calls.values()].map((e) => e.call)
  const proc = conv.session.process
  const exited = new Promise(resolve => proc.onExit(resolve))
  proc.child.terminate()
  await exited
  assert.equal(conv.turn, undefined)
  await assert.rejects(stream.next(), { code: 'TRANSPORT', message: /process exited/ })
  assert.equal((await stream.next()).done, true)
  assert.equal(turn.toolSteps, 0)
  assert.equal(turn.pendingCallCount, 0)
  assert.equal(turn.releaseSignal, undefined)
  assert.equal((await call.result.promise).isError, true)
  assert.equal(runtime.status().lastTurn.outcome, 'error')
  assert.equal(runtime.status().activeTurns, 0)
  const second = await collect(runtime.stream({ model: 'gemini-4-argon', sessionId: 'second',
    messages: [sys, user('u2', 'hello')] }))
  assert.equal(finishOf(second).reason.kind, 'stop')
})

test('process exit during tool batching rejects before emission and recovers capacity', async (t) => {
  const { runtime } = makeRuntime(t, { config: { maxLiveSessions: 1 } })
  const proc = await runtime.ensureReady()
  const conv = runtime.createConversation('exit-batch')
  attachTestSession(conv, proc, 'exit-batch')
  const turn = conv.turn = new AcpTurn('batch')
  const call = turn.park('bash', {})
  const wait = t.mock.method(turn.events, 'wait', turn.events.wait.bind(turn.events))
  wait.mock.mockImplementationOnce(async () => { proc.stop(); return false }, 1)
  const stream = runtime.pump(conv, turn, proc, { model: 'test' }, 'high')
  await assert.rejects(stream.next(), { code: 'TRANSPORT' })
  assert.equal(wait.mock.calls[1].arguments[1], runtime.host.config.parkSettleMs)
  assert.equal((await stream.next()).done, true)
  assert.equal(turn.toolSteps, 0)
  assert.equal(turn.pendingCallCount, 0)
  assert.equal((await call.result.promise).isError, true)
  assert.equal(runtime.status().lastTurn.outcome, 'error')
  const second = await collect(runtime.stream({ model: 'gemini-4-argon', sessionId: 'second',
    messages: [sys, user('u2', 'hello')] }))
  assert.equal(finishOf(second).reason.kind, 'stop')
})

function queueTerminalTool(turn) {
  const call = turn.park('bash', {})
  return async () => assert.equal((await call.result.promise).isError, true)
}

function queueTerminalText(turn) {
  turn.events.push({ kind: 'text', text: 'output' })
  turn.events.push({ kind: 'done', result: { stopReason: 'end_turn', usage: { outputTokens: 1 } } })
  return async () => assert.equal(turn.calls.size, 0)
}

function queueTerminalDone(turn) {
  turn.events.push({ kind: 'done', result: { stopReason: 'end_turn' } })
  return async () => assert.equal(turn.calls.size, 0)
}

async function assertTerminalBoundary(t, seed, advance, expectedType, toolSteps = 0, issuedIds = 0) {
  const { runtime } = makeRuntime(t)
  const proc = await runtime.ensureReady()
  const conv = runtime.createConversation('boundary')
  attachTestSession(conv, proc, 'boundary')
  const turn = conv.turn = new AcpTurn('boundary')
  const assertWaiters = seed(turn)
  const stream = runtime.pump(conv, turn, proc, { model: 'test' }, 'high')
  const reached = (await advance(stream)).at(-1)
  assert.equal(reached.done, false)
  assert.equal(reached.value.type, expectedType)
  assert.equal(conv.issuedIds.size, issuedIds)
  proc.stop()
  await assert.rejects(stream.next(), { code: 'TRANSPORT' })
  assert.equal((await stream.next()).done, true)
  assert.equal(runtime.status().lastTurn.outcome, 'error')
  assert.equal(turn.pendingCallCount, 0)
  assert.equal(conv.turn, undefined)
  await assertWaiters()
  assert.equal(turn.toolSteps, toolSteps)
}

test('terminal failure after tool yield 1 (block-start)', t =>
  assertTerminalBoundary(t, queueTerminalTool, stream => Promise.all([stream.next()]), 'block-start', 0))

test('terminal failure after tool yield 3 (block-end)', t =>
  assertTerminalBoundary(t, queueTerminalTool, stream => Promise.all([stream.next(), stream.next(), stream.next()]), 'block-end', 0, 1))

test('terminal failure after tool yield 4 (finish)', t =>
  assertTerminalBoundary(t, queueTerminalTool, stream => Promise.all([stream.next(), stream.next(), stream.next(), stream.next()]), 'finish', 1, 1))

async function assertFailureFirst(seed) {
  const turn = new AcpTurn('failure-first')
  const assertWaiters = seed(turn)
  const error = new Error('original failure')
  const controller = new AbortController()
  const stream = pumpStep(turn, { parkSettleMs: 0, maxContinuations: 0, cancel() {},
    continuePrompt() { assert.fail('no continuation') } }, controller.signal)
  turn.fail(error)
  turn.fail(new Error('later failure'))
  controller.abort()
  await assert.rejects(stream.next(), value => value === error)
  assert.equal(turn.cancellation.signal.aborted, false)
  assert.equal(turn.pendingCallCount, 0)
  await assertWaiters()
}

async function assertCancellationFirst(seed) {
  const turn = new AcpTurn('cancel-first')
  const assertWaiters = seed(turn)
  const stream = pumpStep(turn, { parkSettleMs: 0, maxContinuations: 0, cancel() {},
    continuePrompt() { assert.fail('no continuation') } }, undefined)
  turn.abandon('cancelled first')
  turn.fail(new Error('later failure'))
  const chunks = await collect(stream)
  assert.equal(chunks.length, 1)
  assert.equal(finishOf(chunks).reason.kind, 'aborted')
  assert.equal(turn.pendingCallCount, 0)
  await assertWaiters()
}

test('first interruption failure beats queued park and cancellation', () => assertFailureFirst(queueTerminalTool))
test('first interruption cancellation beats queued park and failure', () => assertCancellationFirst(queueTerminalTool))

test('terminal failure in the generator delivery microtask precedes runtime accounting', async (t) => {
  const { runtime } = makeRuntime(t)
  const proc = await runtime.ensureReady()
  const conv = runtime.createConversation('delivery-gap')
  attachTestSession(conv, proc, 'delivery-gap')
  const turn = conv.turn = new AcpTurn('delivery-gap')
  const call = turn.park('bash', {})
  const stream = runtime.pump(conv, turn, proc, { model: 'test' }, 'high')
  assert.equal((await stream.next()).value.type, 'block-start')
  assert.equal((await stream.next()).value.type, 'tool-call-delta')
  const guard = turn.guard.bind(turn)
  const mocked = t.mock.method(turn, 'guard', guard)
  mocked.mock.mockImplementationOnce((chunk, signal) => {
    const guarded = guard(chunk, signal)
    queueMicrotask(() => proc.stop())
    return guarded
  }, 1)
  await assert.rejects(stream.next(), { code: 'TRANSPORT' })
  assert.equal(mocked.mock.calls[1].arguments[0].type, 'block-end')
  assert.equal(conv.issuedIds.size, 0)
  assert.equal(turn.toolSteps, 0)
  assert.equal((await call.result.promise).isError, true)
  assert.equal(runtime.status().lastTurn.outcome, 'error')
})

test('obsolete process and prompt callbacks cannot poison a replacement turn', async (t) => {
  const { runtime } = makeRuntime(t)
  const oldProc = await runtime.ensureReady()
  oldProc.stop()
  const proc = await runtime.ensureReady()
  const conv = runtime.createConversation('replacement-terminal')
  attachTestSession(conv, proc, 'replacement-terminal')
  const old = conv.turn = new AcpTurn('old')
  runtime.dropTurn(conv, 'replaced')
  const replacement = conv.turn = new AcpTurn('new')
  old.fail(new Error('late prompt rejection'))
  runtime.onProcessExit(oldProc, new Error('late child exit'))
  assert.equal(runtime.process, proc)
  assert.equal(runtime.status().state, 'ready')
  assert.equal(conv.turn, replacement)
  replacement.events.push({ kind: 'text', text: 'replacement output' })
  replacement.events.push({ kind: 'done', result: { stopReason: 'end_turn' } })
  const chunks = await collect(runtime.pump(conv, replacement, proc, { model: 'test' }, 'high'))
  assert.equal(textOf(chunks), 'replacement output')
  assert.equal(finishOf(chunks).reason.kind, 'stop')
})

test('terminal failure during a long-decode continuation retains its original rejection', async () => {
  const turn = new AcpTurn('continuation')
  const result = deferred()
  const dispatched = deferred()
  const stream = pumpStep(turn, { parkSettleMs: 0, maxContinuations: 1, cancel() {},
    continuePrompt() { dispatched.resolve(); return result.promise } }, undefined)
  turn.events.push({ kind: 'done', result: { stopReason: 'max_tokens' } })
  const next = stream.next()
  await dispatched.promise
  const call = turn.park('bash', {})
  const error = new Error('original continuation failure')
  result.reject(error)
  await turn.promptSettled
  await assert.rejects(next, value => value === error)
  assert.equal(turn.toolSteps, 0)
  assert.equal(turn.pendingCallCount, 0)
  assert.equal((await call.result.promise).isError, true)
  assert.equal(turn.cancellation.signal.aborted, false)
})

test('synchronous continuation failure preserves the first terminal event', async () => {
  const turn = new AcpTurn('continuation-throw')
  const original = new Error('original transport failure')
  const later = new Error('later synchronous throw')
  const call = turn.park('bash', {})
  turn.events.shift() // Keep a waiter without a tool handoff ahead of the continuation.
  turn.events.push({ kind: 'done', result: { stopReason: 'max_tokens' } })
  const stream = pumpStep(turn, { parkSettleMs: 0, maxContinuations: 1, cancel() {},
    continuePrompt() {
      turn.fail(original)
      throw later
    } }, undefined)
  await assert.rejects(stream.next(), error => error === original)
  assert.equal((await call.result.promise).isError, true)
  assert.equal(turn.pendingCallCount, 0)
  assert.equal(turn.toolSteps, 0)
})

test('JSON-RPC invalid error objects reject the affected request without throwing and keep the link open', async () => {
  const input = new PassThrough()
  const output = new PassThrough()
  const protocolErrors = []
  const rpc = new JsonRpcPeer(input, output, {
    onNotification() {},
    async onRequest() { return null },
    onProtocolError(message) { protocolErrors.push(message) },
  })
  const first = rpc.request('session/prompt', {})
  const second = rpc.request('session/prompt', {})
  input.write('{"jsonrpc":"2.0","id":1,"error":null}\n')
  await assert.rejects(first, { message: 'session/prompt: invalid error response' })
  input.write('{"jsonrpc":"2.0","id":2,"result":{"ok":true}}\n')
  assert.deepEqual(await second, { ok: true })
  assert.equal(protocolErrors.length, 1)
  rpc.close(new Error('done'))
})

test('parked-turn model or effort change abandons the old turn and rebuilds on the requested selection', async (t) => {
  const { runtime, prompts } = makeRuntime(t)
  const firstRequest = {
    model: 'gemini-4-argon',
    reasoningEffort: 'high',
    sessionId: 'switch-parked',
    tools: [bash],
    messages: [sys, user('u1', 'CALL bash {"command":"pwd"}')],
  }
  const first = await collect(runtime.stream(firstRequest))
  const call = first.find((c) => c.type === 'block-end' && c.block.type === 'tool-call').block
  const second = await collect(runtime.stream({
    ...firstRequest,
    model: 'claude-opus-5-5',
    reasoningEffort: 'low',
    messages: [
      ...firstRequest.messages,
      assistant('a1', [{ type: 'tool-call', id: call.id, name: 'bash', arguments: call.arguments }]),
      { id: 'tr1', role: 'tool', toolCallId: call.id, content: [{ type: 'text', text: '/tmp' }] },
    ],
  }))
  assert.equal(finishOf(second).reason.kind, 'tool-calls')
  const entries = prompts()
  assert.equal(entries.length, 2)
  assert.notEqual(entries[0].session, entries[1].session)
  assert.equal(entries[1].model, 'claude-opus-5-5')
  assert.equal(entries[1].level, 'low')
  const conv = runtime.conversations.get('switch-parked')
  assert.equal(conv.session.model, 'claude-opus-5-5')
  assert.equal(conv.session.effort, 'low')
})

test('multi-call relay preserves buffered output once all relayed calls are awaited', async () => {
  const turn = new AcpTurn('relay-multi')
  const c1 = turn.park('bash', { command: 'a' })
  const c2 = turn.park('bash', { command: 'b' })
  turn.events.shift()
  turn.events.shift()
  turn.markRelayed(c1.id)
  turn.markRelayed(c2.id)
  turn.onUpdate({ sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'buffered ' } })
  turn.resumeRelay(c1.id)
  assert.equal(turn.isRelaying, true)
  assert.equal(turn.events.peek(), undefined)
  turn.onUpdate({ sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'text' } })
  turn.resumeRelay(c2.id)
  assert.equal(turn.isRelaying, false)
  turn.events.push({ kind: 'done', result: { stopReason: 'end_turn' } })
  const chunks = await collect(pumpStep(turn, {
    parkSettleMs: 0, maxContinuations: 0,
    continuePrompt: async () => ({ stopReason: 'end_turn' }), cancel() {},
  }, undefined))
  assert.equal(textOf(chunks), 'buffered text')
  assert.equal(finishOf(chunks).reason.kind, 'stop')
})

test('premature completion while relayed calls remain unawaited fails with PROVIDER_ERROR', async () => {
  const turn = new AcpTurn('relay-premature')
  const call = turn.park('bash', { command: 'a' })
  turn.events.shift()
  turn.produced = true
  turn.markRelayed(call.id)
  turn.onUpdate({ sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'ungrounded' } })
  turn.events.push({ kind: 'done', result: { stopReason: 'end_turn' } })
  await assert.rejects(
    collect(pumpStep(turn, {
      parkSettleMs: 0, maxContinuations: 0,
      continuePrompt: async () => ({ stopReason: 'end_turn' }), cancel() {},
    }, undefined)),
    { code: 'PROVIDER_ERROR' },
  )
  assert.equal(turn.isRelaying, false)
})

test('parking a new tool call while relaying flushes in order, restores live streaming past 64 KiB, and notes unretrieved relays at done', async () => {
  const turn = new AcpTurn('relay-park-moveon')
  const c1 = turn.park('bash', { command: 'long' })
  turn.events.shift()
  turn.markRelayed(c1.id)
  turn.onUpdate({ sessionUpdate: 'agent_thought_chunk', content: { type: 'text', text: 'pre-park-thought' } })
  turn.onUpdate({ sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'pre-park-text' } })
  const c2 = turn.park('bash', { command: 'status' })
  assert.equal(turn.isRelaying, false)

  const step2 = await collect(pumpStep(turn, {
    parkSettleMs: 0, maxContinuations: 0,
    continuePrompt: async () => ({ stopReason: 'end_turn' }), cancel() {},
  }, undefined))
  assert.equal(
    step2.filter((c) => c.type === 'reasoning-delta').map((c) => c.text).join(''),
    'pre-park-thought',
  )
  assert.equal(textOf(step2), 'pre-park-text')
  assert.deepEqual(callsOf(step2).map((c) => c.id), [c2.id])
  assert.equal(finishOf(step2).reason.kind, 'tool-calls')

  const largeLiveReply = 'x'.repeat(70_000)
  turn.onUpdate({ sessionUpdate: 'agent_thought_chunk', content: { type: 'text', text: 'live-thought' } })
  turn.onUpdate({ sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: largeLiveReply } })
  turn.events.push({ kind: 'done', result: { stopReason: 'end_turn' } })
  const step3 = await collect(pumpStep(turn, {
    parkSettleMs: 0, maxContinuations: 0,
    continuePrompt: async () => ({ stopReason: 'end_turn' }), cancel() {},
  }, undefined))
  assert.equal(
    step3.filter((c) => c.type === 'reasoning-delta').map((c) => c.text).join(''),
    'live-thought',
  )
  assert.equal(
    textOf(step3),
    `${largeLiveReply}\n\n[Antigravity ended the turn without retrieving the result of long-running tool call(s) ${c1.id}; this reply may not reflect that result.]`,
  )
  assert.equal(finishOf(step3).reason.kind, 'stop')
})

test('partial parallel relay delivery releases buffering, attaches deferred suffix and one-time completion hint, and finishes max_tokens without leading blank lines', async () => {
  const turn = new AcpTurn('relay-partial-parallel')
  const prompt = deferred()
  turn.bindPrompt(prompt.promise)
  const controller = new AbortController()
  const c1 = turn.park('bash', { command: 'a' })
  const c2 = turn.park('bash', { command: 'b' })
  const step1 = await collect(pumpStep(turn, {
    parkSettleMs: 0, maxContinuations: 0,
    continuePrompt: async () => ({ stopReason: 'end_turn' }), cancel() {},
  }, undefined))
  assert.deepEqual(callsOf(step1).map((c) => c.id), [c1.id, c2.id])
  turn.markRelayed(c1.id)
  turn.markRelayed(c2.id)
  turn.onUpdate({ sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'while-waiting ' } })
  const awaitedC1 = turn.awaitRelayedCall(c1.id, 60_000, controller.signal)
  assert.equal(turn.isRelaying, true)

  const delivery = turn.deliverToolResults(
    new Map([
      [c1.id, { content: [{ type: 'text', text: 'res-a' }] }],
      [c2.id, { content: [{ type: 'text', text: 'res-b' }] }],
    ]),
    '<user>\nsteer-msg\n</user>',
  )
  assert.equal(delivery.resumed, true)
  const delivered = await awaitedC1
  assert.equal(turn.isRelaying, false)
  assert.equal(delivered.content.length, 2)
  assert.match(delivered.content[1].text, /steer-msg/)
  assert.match(
    delivered.content[1].text,
    new RegExp(`<harness_relay_update>\\n\\[tool completed: ${c2.id} \\(bash\\) — call mcp_pi_pi_await_result with \\{"call_id":"${c2.id}"\\} to read its result\\]\\n</harness_relay_update>`),
  )

  // A repeated pi_await_result for already-delivered c1 returns explicit status without consuming new suffixes or sibling updates.
  const c3 = turn.park('bash', { command: 'c' })
  const step2 = await collect(pumpStep(turn, {
    parkSettleMs: 0, maxContinuations: 0,
    continuePrompt: async () => ({ stopReason: 'end_turn' }), cancel() {},
  }, undefined))
  assert.deepEqual(callsOf(step2).map((c) => c.id), [c3.id])
  const c4 = turn.park('bash', { command: 'd' })
  const step2b = await collect(pumpStep(turn, {
    parkSettleMs: 0, maxContinuations: 0,
    continuePrompt: async () => ({ stopReason: 'end_turn' }), cancel() {},
  }, undefined))
  assert.deepEqual(callsOf(step2b).map((c) => c.id), [c4.id])
  turn.markRelayed(c3.id)
  turn.markRelayed(c4.id)
  turn.markPending(c3.id)
  turn.markPending(c4.id)
  turn.deliverToolResults(
    new Map([
      [c3.id, { content: [{ type: 'text', text: 'res-c' }] }],
      [c4.id, { content: [{ type: 'text', text: 'res-d' }] }],
    ]),
    '<user>\nfresh-steer\n</user>',
  )
  const secondDelivered = await turn.awaitRelayedCall(c1.id, 60_000, controller.signal)
  assert.deepEqual(secondDelivered, {
    content: [{ type: 'text', text: `Tool call ${c1.id} result was already delivered.` }],
  })
  const deliveredC3 = await turn.awaitRelayedCall(c3.id, 60_000, controller.signal)
  assert.equal(deliveredC3.content.length, 2)
  assert.match(deliveredC3.content[1].text, /fresh-steer/)
  assert.match(deliveredC3.content[1].text, new RegExp(c4.id))
  await turn.awaitRelayedCall(c4.id, 60_000, controller.signal)

  // Drop the earlier buffered text to verify reasoning-only max_tokens omits leading blank lines.
  turn.events.shift()
  turn.onUpdate({ sessionUpdate: 'agent_thought_chunk', content: { type: 'text', text: 'only-thinking' } })
  prompt.resolve({ stopReason: 'max_tokens' })
  await turn.promptSettled
  const finalStep = await collect(pumpStep(turn, {
    parkSettleMs: 0, maxContinuations: 0,
    continuePrompt: async () => ({ stopReason: 'end_turn' }), cancel() {},
  }, undefined))
  assert.equal(
    textOf(finalStep),
    `[Antigravity ended the turn without retrieving the result of long-running tool call(s) ${c2.id}; this reply may not reflect that result.]`,
  )
  assert.equal(finishOf(finalStep).reason.kind, 'max-tokens')
})

test('moving on to a new tool call after relay streams later steps live, preserves deferred suffix, and finishes with a note', async (t) => {
  const { adapter, runtime } = makeRuntime(t, {
    config: { parkSettleMs: 0 },
    host: { relayAfterMs: 20 },
  })
  const base = {
    provider: 'antigravity',
    model: 'gemini-4-argon',
    sessionId: 'S-RELAY-MOVEON',
    tools: [bash],
  }
  const prompt = [
    'NO_AWAIT_CALL bash {"command":"long-job"}',
    'THOUGHT checking status instead',
    'SAY checking status',
    'CALL bash {"command":"status"}',
    'THOUGHT final analysis',
    'SAY final reply body',
  ].join('\n')
  const step1 = await collect(
    adapter.stream({ ...base, messages: [sys, user('u1', prompt)] }),
  )
  const [call1] = callsOf(step1)
  const conv = runtime.conversations.get('S-RELAY-MOVEON')
  // Wait deterministically until call1 relays and fake-agy parks call2 (flushing pre-park output + park).
  await conv.turn.events.wait()

  const step2 = await collect(
    adapter.stream({
      ...base,
      messages: [
        sys,
        user('u1', prompt),
        assistantFrom('a1', step1),
        tool('t1', call1.id, 'job-failed', true),
        user('u2', 'steering-note'),
      ],
    }),
  )
  assert.equal(
    step2.filter((c) => c.type === 'reasoning-delta').map((c) => c.text).join(''),
    'checking status instead',
  )
  assert.equal(textOf(step2), 'checking status')
  const [call2] = callsOf(step2)
  assert.equal(call2.name, 'bash')
  assert.equal(finishOf(step2).reason.kind, 'tool-calls')

  const step3 = await collect(
    adapter.stream({
      ...base,
      messages: [
        sys,
        user('u1', prompt),
        assistantFrom('a1', step1),
        tool('t1', call1.id, 'job-failed', true),
        user('u2', 'steering-note'),
        assistantFrom('a2', step2),
        tool('t2', call2.id, 'queue-empty'),
      ],
    }),
  )
  assert.equal(
    step3.filter((c) => c.type === 'reasoning-delta').map((c) => c.text).join(''),
    'final analysis',
  )
  const finalText = textOf(step3)
  assert.match(finalText, /final reply body/)
  assert.match(finalText, /RESULT\(bash\)=queue-empty/)
  assert.match(finalText, /steering-note/)
  assert.match(
    finalText,
    new RegExp(`<harness_relay_update>\\n\\[tool completed: ${call1.id} \\(bash\\) — call mcp_pi_pi_await_result`),
  )
  assert.match(
    finalText,
    new RegExp(`Antigravity ended the turn without retrieving the result of long-running tool call\\(s\\) ${call1.id}`),
  )
  assert.equal(finishOf(step3).reason.kind, 'stop')
  assert.equal(adapter.status().lastTurn.outcome, 'completed')
  assert.equal(conv.needsRebuild, false)
})

test('following the completed-relay harness note recovers the original tool result with no disclaimer', async (t) => {
  const { adapter, runtime } = makeRuntime(t, {
    config: { parkSettleMs: 0 },
    host: { relayAfterMs: 20 },
  })
  const base = {
    provider: 'antigravity',
    model: 'gemini-4-argon',
    sessionId: 'S-RELAY-RECOVER',
    tools: [bash],
  }
  const prompt = [
    'NO_AWAIT_CALL bash {"command":"long-job"}',
    'FOLLOW_CALL bash {"command":"status"}',
  ].join('\n')
  const step1 = await collect(
    adapter.stream({ ...base, messages: [sys, user('u1', prompt)] }),
  )
  const [call1] = callsOf(step1)
  const conv = runtime.conversations.get('S-RELAY-RECOVER')
  await conv.turn.events.wait()

  const step2 = await collect(
    adapter.stream({
      ...base,
      messages: [
        sys,
        user('u1', prompt),
        assistantFrom('a1', step1),
        tool('t1', call1.id, 'job-failed', true),
      ],
    }),
  )
  const [call2] = callsOf(step2)
  const step3 = await collect(
    adapter.stream({
      ...base,
      messages: [
        sys,
        user('u1', prompt),
        assistantFrom('a1', step1),
        tool('t1', call1.id, 'job-failed', true),
        assistantFrom('a2', step2),
        tool('t2', call2.id, 'queue-empty'),
      ],
    }),
  )
  const finalText = textOf(step3)
  assert.match(finalText, /AWAITED=job-failed/)
  assert.doesNotMatch(finalText, /ended the turn without retrieving/)
  assert.equal(finishOf(step3).reason.kind, 'stop')
  assert.equal(adapter.status().lastTurn.outcome, 'completed')
})

test('immediate end_turn while Pi is still running a relayed call recovers via fresh continuation prompt', async (t) => {
  const { adapter, runtime, prompts } = makeRuntime(t, {
    config: { parkSettleMs: 0 },
    host: { relayAfterMs: 20 },
  })
  const base = {
    provider: 'antigravity',
    model: 'gemini-4-argon',
    sessionId: 'S-RELAY-EARLY-DONE',
    tools: [bash],
  }
  const prompt = 'NO_AWAIT_CALL bash {"command":"long-job"}'
  const step1 = await collect(
    adapter.stream({ ...base, messages: [sys, user('u1', prompt)] }),
  )
  const [call1] = callsOf(step1)
  const conv = runtime.conversations.get('S-RELAY-EARLY-DONE')
  // Relay buffer keeps premature text out of turn.events, so wait() wakes on the terminal done event.
  await conv.turn.events.wait()
  assert.equal(conv.turn.events.peek()?.kind, 'done')

  const step2 = await collect(
    adapter.stream({
      ...base,
      messages: [
        sys,
        user('u1', prompt),
        assistantFrom('a1', step1),
        tool('t1', call1.id, 'late-real-result'),
      ],
    }),
  )
  assert.equal(prompts().length, 2)
  assert.match(prompts()[1].text, new RegExp(`<tool_result id="${call1.id}">[\\s\\S]*late-real-result`))
  assert.match(prompts()[1].text, /Continue the task with these tool results\./)
  assert.equal(finishOf(step2).reason.kind, 'stop')
  assert.equal(adapter.status().lastTurn.outcome, 'completed')
})

test('double relay ending before Pi finishes skips zombie queued call and delivers original result via continuation prompt', async (t) => {
  const { adapter, runtime, prompts } = makeRuntime(t, {
    config: { parkSettleMs: 0 },
    host: { relayAfterMs: 20 },
  })
  const base = {
    provider: 'antigravity',
    model: 'gemini-4-argon',
    sessionId: 'S-RELAY-ZOMBIE-CALL',
    tools: [bash],
  }
  const prompt = [
    'NO_AWAIT_CALL bash {"command":"long-job"}',
    'NO_AWAIT_CALL bash {"command":"zombie-status"}',
  ].join('\n')
  const step1 = await collect(
    adapter.stream({ ...base, messages: [sys, user('u1', prompt)] }),
  )
  const [call1] = callsOf(step1)
  const conv = runtime.conversations.get('S-RELAY-ZOMBIE-CALL')
  // Wait until both calls relay and the ACP prompt settles while Pi is still running call1.
  await conv.turn.promptSettled
  assert.equal(conv.turn.events.peek()?.kind, 'park')
  assert.equal(conv.turn.isPromptActive, false)

  const step2 = await collect(
    adapter.stream({
      ...base,
      messages: [
        sys,
        user('u1', prompt),
        assistantFrom('a1', step1),
        tool('t1', call1.id, 'real-call1-result'),
      ],
    }),
  )
  assert.deepEqual(callsOf(step2), [])
  assert.equal(prompts().length, 2)
  assert.match(
    prompts()[1].text,
    new RegExp(`<tool_result id="${call1.id}">[\\s\\S]*real-call1-result`),
  )
  assert.match(prompts()[1].text, /Continue the task with these tool results\./)
  assert.equal(finishOf(step2).reason.kind, 'stop')
  assert.equal(adapter.status().lastTurn.outcome, 'completed')
})

test('dynamic tool updates distinguish restored vs modified schemas and preserve compacted initial instructions', () => {
  const longDesc = `${'Detailed tool instruction. '.repeat(60)}UNIQUE_TAIL_MARKER`
  const initialRaw = toBridgeTools([
    { name: 'bash', description: longDesc, parameters: { type: 'object', properties: { command: { type: 'string' } }, required: ['command'] } },
  ])
  const compacted = initialRaw.map(compactBridgeTool)
  assert.notEqual(digest(compacted[0]), digest(initialRaw[0]))
  assert.doesNotMatch(bridgeSystemPrompt(), /<\/harness_tool_instructions>/)
  assert.doesNotMatch(bridgeSystemPrompt(), /UNIQUE_TAIL_MARKER/)
  const promptText = renderSessionInstructions('base', initialRaw)
  assert.match(promptText, /<system_instructions>\nbase\n<\/system_instructions>/)
  assert.match(promptText, /<harness_tool_instructions>/)
  assert.match(promptText, /UNIQUE_TAIL_MARKER/)

  const conv = {
    advertisedToolDigests: new Map(initialRaw.map((tool) => [tool.name, digest(tool)])),
    knownTools: new Map(initialRaw.map((tool) => [tool.name, digest(tool)])),
  }
  assert.equal(consumeToolDelta(conv, initialRaw), '')
  assert.match(consumeToolDelta(conv, []), /\[tool disabled: bash\]/)
  assert.match(consumeToolDelta(conv, initialRaw), /\[tool restored: mcp_pi_bash\]/)

  const tailChanged = toBridgeTools([
    { name: 'bash', description: `${longDesc}_CHANGED`, parameters: initialRaw[0].inputSchema },
  ])
  const tailDelta = consumeToolDelta(conv, tailChanged)
  assert.match(tailDelta, /pi_call_tool/)
  assert.match(tailDelta, /UNIQUE_TAIL_MARKER_CHANGED/)

  const schemaChanged = toBridgeTools([
    { name: 'bash', description: longDesc, parameters: { type: 'object', properties: { script: { type: 'string' } }, required: ['script'] } },
  ])
  const schemaDelta = consumeToolDelta(conv, schemaChanged)
  assert.match(schemaDelta, /pi_call_tool/)
  assert.match(schemaDelta, /"script"/)
})

test('session/new keeps a static bridge system prompt while opening and rebuilt prompts carry harness instructions within budget', async (t) => {
  const { adapter, prompts } = makeRuntime(t)
  const oversizedTool = {
    name: 'bash',
    description: `${'Detailed bash instructions. '.repeat(90)}COMPACTED_TOOL_TAIL_MARKER`,
    parameters: {
      type: 'object',
      properties: { command: { type: 'string' } },
      required: ['command'],
    },
  }
  assert.ok(
    Buffer.byteLength(JSON.stringify(oversizedTool), 'utf8') >
      MAX_EAGER_BRIDGE_TOOL_BYTES,
  )
  const piSys = {
    id: 'sys-pi',
    role: 'system',
    content: [
      {
        type: 'text',
        text: 'You are a coding assistant running inside pi, a coding agent harness.\n\n<docs>\nPi self-documentation\n</docs>',
      },
    ],
    source: { kind: 'system-prompt' },
  }
  const base = {
    provider: 'antigravity',
    model: 'gemini-4-argon',
    sessionId: 'S-SYSTEM-SPLIT',
    tools: [oversizedTool],
  }

  // Turn 1: fresh session delivers caller system + compacted tool instructions in the opening prompt.
  const step1 = await collect(
    adapter.stream({
      ...base,
      messages: [piSys, user('u1', 'first question')],
    }),
  )
  assert.equal(finishOf(step1).reason.kind, 'stop')
  const firstPrompt = prompts()[0]
  assert.equal(firstPrompt.system, bridgeSystemPrompt())
  assert.doesNotMatch(
    firstPrompt.system,
    /running inside pi|<docs>|COMPACTED_TOOL_TAIL_MARKER/,
  )
  assert.match(
    firstPrompt.text,
    /^<system_instructions>\nYou are a coding assistant running inside pi/,
  )
  assert.match(firstPrompt.text, /<harness_tool_instructions>/)
  assert.match(firstPrompt.text, /COMPACTED_TOOL_TAIL_MARKER/)
  assert.ok(firstPrompt.text.endsWith('\n\nfirst question'))

  // Turn 2: reusing the session omits the opening instruction blocks.
  const step2 = await collect(
    adapter.stream({
      ...base,
      messages: [
        piSys,
        user('u1', 'first question'),
        assistantFrom('a1', step1),
        user('u2', 'follow-up question'),
      ],
    }),
  )
  assert.equal(finishOf(step2).reason.kind, 'stop')
  const secondPrompt = prompts()[1]
  assert.equal(secondPrompt.session, firstPrompt.session)
  assert.equal(secondPrompt.text, 'follow-up question')

  // Turn 3: rebuilding after a system prompt update budgets <system_instructions> + <harness_tool_instructions> + <pi_history> inside REPLAY_BUDGET_BYTES.
  const largeSys = {
    id: 'sys-updated',
    role: 'system',
    content: [
      { type: 'text', text: `Updated harness rules ${'r'.repeat(60_000)}` },
    ],
    source: { kind: 'system-prompt' },
  }
  const history = [
    largeSys,
    user('h1', `HIST-1 ${'a'.repeat(55_000)}`),
    assistant('ha1', [{ type: 'text', text: 'reply 1' }]),
    user('h2', `HIST-2 ${'b'.repeat(55_000)}`),
    assistant('ha2', [{ type: 'text', text: 'reply 2' }]),
    user('h3', `HIST-3 ${'c'.repeat(55_000)}`),
    assistant('ha3', [{ type: 'text', text: 'reply 3' }]),
    user('u9', 'after system update'),
  ]
  const step3 = await collect(
    adapter.stream({
      ...base,
      messages: history,
    }),
  )
  assert.equal(finishOf(step3).reason.kind, 'stop')
  const rebuiltPrompt = prompts()[2]
  assert.notEqual(rebuiltPrompt.session, firstPrompt.session)
  assert.equal(rebuiltPrompt.system, bridgeSystemPrompt())
  assert.match(
    rebuiltPrompt.text,
    /^<system_instructions>\nUpdated harness rules /,
  )
  assert.match(rebuiltPrompt.text, /<harness_tool_instructions>/)
  assert.match(rebuiltPrompt.text, /COMPACTED_TOOL_TAIL_MARKER/)
  assert.match(rebuiltPrompt.text, /<pi_history>\n\[Earlier /)
  assert.ok(rebuiltPrompt.text.endsWith('after system update'))
  assert.ok(
    Buffer.byteLength(rebuiltPrompt.text, 'utf8') <= REPLAY_BUDGET_BYTES,
  )
})

test('permission probes fail closed during session/new and pre-/post-turn windows even after MCP handshake', async (t) => {
  const toAgent = new PassThrough()
  const fromAgent = new PassThrough()
  const exited = deferred()
  const child = {
    stdin: toAgent,
    stdout: fromAgent,
    exited: exited.promise,
    stderrTail: () => '',
    terminate: () => exited.resolve({ code: 0, signal: null }),
  }
  t.after(() => {
    exited.resolve({ code: 0, signal: null })
    toAgent.end()
    fromAgent.end()
  })

  const responses = new Map()
  let probeSeq = 0
  const send = (payload) => fromAgent.write(`${JSON.stringify(payload)}\n`)
  const requestProbe = (sessionId) => {
    const id = `perm-${++probeSeq}`
    const reply = deferred()
    responses.set(id, reply)
    send({
      jsonrpc: '2.0',
      id,
      method: 'session/request_permission',
      params: {
        sessionId,
        toolCall: { toolCallId: id, title: 'probe', kind: 'other', rawInput: {} },
        options: [
          { optionId: 'allow-once', kind: 'allow_once' },
          { optionId: 'reject-once', kind: 'reject_once' },
        ],
      },
    })
    return reply.promise
  }

  let permCreating
  let permPreTurn
  let permLiveTurn
  const onMethod = {
    initialize: (msg) =>
      send({
        jsonrpc: '2.0',
        id: msg.id,
        result: { protocolVersion: 1, agentCapabilities: { mcpCapabilities: { http: true } } },
      }),
    'session/new': async (msg) => {
      const mcp = msg.params.mcpServers[0]
      const headers = Object.fromEntries(mcp.headers.map((h) => [h.name, h.value]))
      const mcpInit = await fetch(mcp.url, {
        method: 'POST',
        headers: { 'content-type': 'application/json', ...headers },
        body: JSON.stringify({
          jsonrpc: '2.0',
          id: 1,
          method: 'initialize',
          params: { protocolVersion: '2025-06-18', capabilities: {}, clientInfo: { name: 'probe', version: '0' } },
        }),
      })
      assert.equal(mcpInit.status, 200)
      // Phase 1: before session/new completes, no session listener is registered yet.
      permCreating = await requestProbe('sess-timing-1')
      send({
        jsonrpc: '2.0',
        id: msg.id,
        result: {
          sessionId: 'sess-timing-1',
          configOptions: [
            {
              id: 'model',
              category: 'model',
              currentValue: 'gemini-3.8-flash',
              options: [
                { value: 'gemini-4-argon', name: 'Gemini 4 Argon' },
                { value: 'gemini-3.8-flash', name: 'Gemini 3.8 Flash' },
              ],
            },
          ],
        },
      })
    },
    'session/set_config_option': async (msg) => {
      // Phase 2: after session/new + MCP handshake, before any turn owns the session.
      permPreTurn = await requestProbe(msg.params.sessionId)
      send({ jsonrpc: '2.0', id: msg.id, result: { configOptions: [] } })
    },
    'session/prompt': async (msg) => {
      // Phase 3: inside an active turn with completed MCP handshake.
      permLiveTurn = await requestProbe(msg.params.sessionId)
      send({
        jsonrpc: '2.0',
        method: 'session/update',
        params: {
          sessionId: msg.params.sessionId,
          update: { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'ok' } },
        },
      })
      send({ jsonrpc: '2.0', id: msg.id, result: { stopReason: 'end_turn' } })
    },
    'session/close': (msg) => send({ jsonrpc: '2.0', id: msg.id, result: {} }),
  }
  createInterface({ input: toAgent }).on('line', (line) => {
    const msg = JSON.parse(line)
    responses.get(msg.id)?.resolve(msg.result)
    responses.delete(msg.id)
    void onMethod[msg.method]?.(msg)
  })

  const { adapter } = makeRuntime(t, { host: { spawnAcp: () => child } })
  const chunks = await collect(
    adapter.stream({
      provider: 'antigravity',
      model: 'gemini-4-argon',
      sessionId: 'S-PERM-TIMING',
      tools: [bash],
      messages: [sys, user('u1', 'hello')],
    }),
  )
  assert.equal(finishOf(chunks).reason.kind, 'stop')
  // Phase 4: after the turn ends while the session stays open.
  const permPostTurn = await requestProbe('sess-timing-1')

  assert.deepEqual(permCreating, { outcome: { outcome: 'cancelled' } })
  assert.deepEqual(permPreTurn, { outcome: { outcome: 'selected', optionId: 'reject-once' } })
  assert.deepEqual(permLiveTurn, { outcome: { outcome: 'selected', optionId: 'allow-once' } })
  assert.deepEqual(permPostTurn, { outcome: { outcome: 'selected', optionId: 'reject-once' } })
})

test('contextWindow starts at 0 without static fallbacks and updates dynamically from session metadata before turn finish', async (t) => {
  const modelUpdates = []
  const { home, runtime, adapter } = makeRuntime(t, {
    host: {
      onModelsChanged: () => {
        modelUpdates.push({
          argon: runtime.contextWindowFor('gemini-4-argon'),
          gpt: runtime.contextWindowFor('gpt-oss-120b-medium'),
          opus: runtime.contextWindowFor('claude-opus-5-5'),
        })
      },
    },
  })

  assert.equal(runtime.contextWindowFor('gemini-4-argon'), 0)
  assert.equal(runtime.contextWindowFor('gpt-oss-120b-medium'), 0)
  assert.equal(runtime.status().contextWindow, undefined)

  const turn1 = await collect(
    adapter.stream({
      provider: 'antigravity',
      model: 'gemini-4-argon',
      sessionId: 'S-CTX-1',
      messages: [sys, user('u1', 'hello')],
    }),
  )
  assert.equal(finishOf(turn1).reason.kind, 'stop')
  assert.equal(runtime.contextWindowFor('gemini-4-argon'), 512_000)
  assert.equal(runtime.status().contextWindow, 512_000)
  assert.equal(
    runtime.status().models.find((m) => m.id === 'gemini-4-argon')?.contextWindow,
    512_000,
  )
  assert.deepEqual(
    modelUpdates.map((u) => u.argon),
    [0, 512_000],
  )
  assert.equal(
    new ModelCatalog(join(home, 'catalog.json')).contextWindowFor('gemini-4-argon'),
    512_000,
  )

  const turn2 = await collect(
    adapter.stream({
      provider: 'antigravity',
      model: 'claude-opus-5-5',
      sessionId: 'S-CTX-2',
      messages: [sys, user('u2', 'NOMAXCTX hello')],
    }),
  )
  assert.equal(finishOf(turn2).reason.kind, 'stop')
  assert.equal(runtime.contextWindowFor('claude-opus-5-5'), 0)
  assert.equal(runtime.status().contextWindow, undefined)
  assert.equal(runtime.status('gemini-4-argon').contextWindow, 512_000)
  assert.equal(runtime.status('claude-opus-5-5').contextWindow, undefined)

  const turn3 = await collect(
    adapter.stream({
      provider: 'antigravity',
      model: 'gpt-oss-120b-medium',
      sessionId: 'S-CTX-3',
      messages: [sys, user('u3', 'hello')],
    }),
  )
  assert.equal(finishOf(turn3).reason.kind, 'stop')
  assert.equal(runtime.contextWindowFor('gpt-oss-120b-medium'), 131_072)
  assert.equal(runtime.status().contextWindow, 131_072)

  const turn4 = await collect(
    adapter.stream({
      provider: 'antigravity',
      model: 'claude-opus-5-5',
      sessionId: 'S-CTX-4',
      messages: [sys, user('u4', 'MAXCTX 1048576 hello')],
    }),
  )
  assert.equal(finishOf(turn4).reason.kind, 'stop')
  assert.equal(runtime.contextWindowFor('claude-opus-5-5'), 1_048_576)
  assert.equal(runtime.status().contextWindow, 1_048_576)
})

test('switching models in a reused session isolates gen_metadata rows and thrown turns still harvest current-turn metadata', async (t) => {
  const { runtime, adapter, prompts } = makeRuntime(t)
  const turn1 = await collect(
    adapter.stream({
      provider: 'antigravity',
      model: 'gemini-4-argon',
      sessionId: 'S-ISO',
      messages: [sys, user('u1', 'turn one')],
    }),
  )
  assert.equal(finishOf(turn1).reason.kind, 'stop')
  assert.equal(runtime.contextWindowFor('gemini-4-argon'), 512_000)

  await assert.rejects(
    collect(
      adapter.stream({
        provider: 'antigravity',
        model: 'gpt-oss-120b-medium',
        sessionId: 'S-ISO',
        messages: [
          sys,
          user('u1', 'turn one'),
          assistantFrom('a1', turn1),
          user('u2', 'NOMAXCTX\nUSAGEUPD 0\nPROMPT_ERR'),
        ],
      }),
    ),
    /synthetic prompt error/,
  )
  assert.equal(prompts().at(-1).session, prompts()[0].session)
  assert.equal(runtime.contextWindowFor('gpt-oss-120b-medium'), 0)

  await runtime.resetConversations()
  assert.equal(runtime.contextWindowFor('gpt-oss-120b-medium'), 0)

  await assert.rejects(
    collect(
      adapter.stream({
        provider: 'antigravity',
        model: 'claude-sonnet-5-5',
        sessionId: 'S-ERR-HARVEST',
        messages: [sys, user('u3', 'MAXCTX 300000\nPROMPT_ERR')],
      }),
    ),
    /synthetic prompt error/,
  )
  assert.equal(runtime.contextWindowFor('claude-sonnet-5-5'), 300_000)
})

test('initialize handshake rejects unsupported agentInfo.version even when --version is non-semver', async (t) => {
  const { runtime } = makeRuntime(t, {
    env: { FAKE_AGY_VERSION: '1.5.22' },
    host: {
      runCommand: async () => ({ code: 0, stdout: 'unknown', stderr: '' }),
    },
  })
  await assert.rejects(runtime.ensureReady(), /requires >= 1\.5\.23/)
  assert.equal(runtime.process, undefined)
  assert.equal(runtime.bridge.server, undefined)
  assert.equal(runtime.status().state, 'error')
})

test('binary fingerprint change invalidates cached contextWindows and forces warmup to re-probe', async (t) => {
  const binDir = mkdtempSync(join(tmpdir(), 'agy-bin-fp-'))
  t.after(() => rmSync(binDir, { recursive: true, force: true }))
  const customFake = join(binDir, 'agy')
  copyFileSync(fake, customFake)
  chmodSync(customFake, 0o755)

  const modelChanges = []
  const { home, runtime, adapter, mcps } = makeRuntime(t, {
    config: { command: customFake },
    host: {
      onModelsChanged: () => {
        modelChanges.push(runtime.contextWindowFor('gemini-4-argon'))
      },
    },
  })

  await collect(
    adapter.stream({
      provider: 'antigravity',
      model: 'gemini-4-argon',
      sessionId: 'S-FP',
      messages: [sys, user('u1', 'hello')],
    }),
  )
  assert.equal(runtime.contextWindowFor('gemini-4-argon'), 512_000)
  assert.equal(runtime.catalog.isObserved(), true)
  const saved = JSON.parse(readFileSync(join(home, 'catalog.json'), 'utf8'))
  assert.equal(typeof saved.binaryFingerprint, 'string')
  assert.equal(mcps().length, 1)

  // Calling warmup with unchanged binary is a no-op because catalog is observed.
  await runtime.warmup()
  assert.equal(mcps().length, 1)

  // Updating the binary on disk changes its fingerprint, invalidating contextWindows and observed.
  writeFileSync(customFake, `${readFileSync(customFake, 'utf8')}\n// updated\n`)
  chmodSync(customFake, 0o755)
  await runtime.warmup()
  assert.equal(runtime.contextWindowFor('gemini-4-argon'), 0)
  assert.equal(mcps().length, 2)
  assert.equal(modelChanges.at(-1), 0)
  const updatedSaved = JSON.parse(readFileSync(join(home, 'catalog.json'), 'utf8'))
  assert.notEqual(updatedSaved.binaryFingerprint, saved.binaryFingerprint)
})

test('select handles models and efforts advertised inside grouped configOptions', async (t) => {
  const selected = []
  const groupedOptions = [
    {
      id: 'model',
      category: 'model',
      currentValue: 'gemini-4-argon',
      options: [
        {
          group: 'google',
          options: [{ value: 'gemini-4-argon', name: 'Gemini 4 Argon' }],
        },
        {
          group: 'anthropic',
          options: [{ value: 'claude-opus-5-5', name: 'Claude Opus 5.5' }],
        },
      ],
    },
    {
      id: 'thought_level',
      category: 'thought_level',
      currentValue: 'high',
      options: [
        { group: 'standard', options: [{ value: 'low' }, { value: 'high' }] },
        { group: 'extended', options: [{ value: 'xhigh' }, { value: 'max' }] },
      ],
    },
  ]
  const { runtime } = makeRuntime(t, {
    host: {
      spawnAcp: () =>
        scriptedChild({
          initialize: (request, wire) =>
            sendWireResult(request, wire, {
              protocolVersion: 1,
              agentInfo: { name: 'grouped-fake', version: '1.5.23' },
            }),
          'session/new': (request, wire) =>
            sendWireResult(request, wire, {
              sessionId: 's-grouped',
              configOptions: groupedOptions,
              models: {
                availableModels: [
                  { modelId: 'gemini-4-argon-low-effort' },
                  { modelId: 'gemini-4-argon-high-effort' },
                  { modelId: 'claude-opus-5-5-high-effort' },
                  { modelId: 'claude-opus-5-5-xhigh-effort' },
                  { modelId: 'claude-opus-5-5-max-effort' },
                ],
              },
            }),
          'session/set_config_option': (request, wire) => {
            selected.push([request.params.configId, request.params.value])
            sendWireResult(request, wire, { configOptions: groupedOptions })
          },
          'session/prompt': (request, wire) => {
            wire.stdout.write(
              `${JSON.stringify({
                jsonrpc: '2.0',
                method: 'session/update',
                params: {
                  sessionId: 's-grouped',
                  update: {
                    sessionUpdate: 'agent_message_chunk',
                    content: { type: 'text', text: 'grouped-ok' },
                  },
                },
              })}\n`,
            )
            sendWireResult(request, wire, { stopReason: 'end_turn' })
          },
        }),
    },
  })

  const chunks = await collect(
    runtime.stream({
      model: 'claude-opus-5-5',
      reasoningEffort: 'xhigh',
      sessionId: 'S-GROUPED',
      messages: [sys, user('u1', 'hi')],
    }),
  )
  assert.equal(finishOf(chunks).reason.kind, 'stop')
  assert.equal(textOf(chunks), 'grouped-ok')
  assert.deepEqual(selected, [
    ['model', 'claude-opus-5-5'],
    ['thought_level', 'xhigh'],
  ])
})

test('AGY internal retry notices (stream interrupted, empty output, problem retries) are filtered without setting turn.produced', async () => {
  assert.equal(
    classifyAgentRetryNotice('⚠ API error (attempt 1): request failed: EOF'),
    'drop',
  )
  assert.equal(
    classifyAgentRetryNotice(
      'The stream was interrupted. Please continue the task you were working on.',
    ),
    'drop',
  )
  assert.equal(
    classifyAgentRetryNotice('The stream was interrupted.'),
    'hold',
  )
  assert.equal(
    classifyAgentRetryNotice(
      'model output error: model output must contain either output text or tool calls, these cannot both be empty, please try again',
    ),
    'drop',
  )
  assert.equal(
    classifyAgentRetryNotice(
      '⚠ Error: model output error: model output must contain either output text or tool calls, these cannot both be empty, please try again\nRetries remaining: 2',
    ),
    'drop',
  )
  assert.equal(
    classifyAgentRetryNotice('There was a problem communicating with backend.'),
    'hold',
  )
  assert.equal(
    classifyAgentRetryNotice(
      'There was a problem communicating with backend.\nRetries remaining: 2',
    ),
    'drop',
  )
  assert.equal(
    classifyAgentRetryNotice(
      'There was a problem communicating with backend.\nRetries remaining: 0',
    ),
    'emit',
  )
  assert.equal(
    classifyAgentRetryNotice(
      '⚠ Error: model output error: model output must contain either output text or tool calls, these cannot both be empty, please try again\nRetries remaining: 0',
    ),
    'emit',
  )
  assert.equal(
    classifyAgentRetryNotice(
      'The stream was interrupted. Please continue the task you were working on.\nRetries remaining: 0',
    ),
    'emit',
  )
  assert.equal(classifyAgentRetryNotice('Retries remaining: 0'), 'emit')
  assert.equal(classifyAgentRetryNotice('Retries remaining: 1'), 'drop')
  assert.equal(classifyAgentRetryNotice('Retries remaining:'), 'hold')
  // agy 1.5.23+ discarded-attempt & combined reasoning+output limit notices.
  assert.equal(
    classifyAgentRetryNotice(
      '⚠ A response attempt was discarded because its combined reasoning and output exceeded the output token limit.',
    ),
    'hold',
  )
  assert.equal(
    classifyAgentRetryNotice(
      '⚠ A response attempt was discarded because its combined reasoning and output exceeded the output token limit.\nPlease keep your reasoning and response shorter.\nRetries remaining: 2',
    ),
    'drop',
  )
  assert.equal(
    classifyAgentRetryNotice(
      'Please keep your reasoning and response shorter.',
    ),
    'drop',
  )
  assert.equal(
    classifyAgentRetryNotice('Please keep your reasoning'),
    'hold',
  )
  assert.equal(
    classifyAgentRetryNotice(
      'A response attempt was discarded due to a generation error',
    ),
    'hold',
  )
  assert.equal(
    classifyAgentRetryNotice(
      'A response attempt was discarded due to a generation error\nRetries remaining: 1',
    ),
    'drop',
  )
  assert.equal(
    classifyAgentRetryNotice(
      'A response attempt was discarded because its combined reasoning and output exceeded the output token limit.\nPlease keep your reasoning and response shorter.\nRetries remaining: 0',
    ),
    'emit',
  )

  // Turn with only internal retry notices (including cross-chunk splits) must NOT emit text or mark produced=true.
  const emptyTurn = new AcpTurn('retryonly')
  emptyTurn.onUpdate({
    sessionUpdate: 'agent_message_chunk',
    content: { type: 'text', text: 'The stream was interrupted.' },
  })
  emptyTurn.onUpdate({
    sessionUpdate: 'agent_message_chunk',
    content: {
      type: 'text',
      text: ' Please continue the task you were working on.\n',
    },
  })
  emptyTurn.onUpdate({
    sessionUpdate: 'agent_message_chunk',
    content: {
      type: 'text',
      text: 'model output error: model output must contain either output text or tool calls, ',
    },
  })
  emptyTurn.onUpdate({
    sessionUpdate: 'agent_message_chunk',
    content: {
      type: 'text',
      text: 'these cannot both be empty, please try again\n',
    },
  })
  emptyTurn.onUpdate({
    sessionUpdate: 'agent_message_chunk',
    content: { type: 'text', text: 'There was a problem generating output.' },
  })
  emptyTurn.onUpdate({
    sessionUpdate: 'agent_message_chunk',
    content: { type: 'text', text: '\nRetries remaining: 1\n' },
  })
  emptyTurn.events.push({ kind: 'done', result: { stopReason: 'end_turn' } })
  const pumpHost = {
    parkSettleMs: 10,
    maxContinuations: 0,
    continuePrompt: async () => ({ stopReason: 'end_turn' }),
    cancel: () => {},
  }
  await assert.rejects(
    collect(pumpStep(emptyTurn, pumpHost, undefined)),
    (err) => err?.code === 'EMPTY_RESPONSE',
  )
  assert.equal(emptyTurn.produced, false)
  assert.equal(emptyTurn.retryNotices, 3)

  // Normal prose starting with "There was a problem" without "Retries remaining:" still flushes to the user.
  const proseTurn = new AcpTurn('prose')
  proseTurn.onUpdate({
    sessionUpdate: 'agent_message_chunk',
    content: { type: 'text', text: 'There was a problem in src/app.ts.' },
  })
  proseTurn.onUpdate({
    sessionUpdate: 'agent_message_chunk',
    content: { type: 'text', text: ' I fixed the import.' },
  })
  proseTurn.events.push({ kind: 'done', result: { stopReason: 'end_turn' } })
  const proseChunks = await collect(pumpStep(proseTurn, pumpHost, undefined))
  assert.equal(finishOf(proseChunks).reason.kind, 'stop')
  assert.equal(
    textOf(proseChunks),
    'There was a problem in src/app.ts. I fixed the import.',
  )
  assert.equal(proseTurn.produced, true)
  assert.equal(proseTurn.retryNotices, 0)

  // Terminal Retries remaining: 0 emitted across chunks must surface to the user immediately.
  const exhaustedTurn = new AcpTurn('retry-exhausted')
  exhaustedTurn.onUpdate({
    sessionUpdate: 'agent_message_chunk',
    content: { type: 'text', text: 'There was a problem generating output.' },
  })
  exhaustedTurn.onUpdate({
    sessionUpdate: 'agent_message_chunk',
    content: { type: 'text', text: '\nRetries remaining: 0\n' },
  })
  exhaustedTurn.events.push({ kind: 'done', result: { stopReason: 'end_turn' } })
  const exhaustedChunks = await collect(pumpStep(exhaustedTurn, pumpHost, undefined))
  assert.equal(finishOf(exhaustedChunks).reason.kind, 'stop')
  assert.equal(
    textOf(exhaustedChunks),
    'There was a problem generating output.\nRetries remaining: 0\n',
  )
  assert.equal(exhaustedTurn.produced, true)
  assert.equal(exhaustedTurn.retryNotices, 0)
})

test('toTokenUsage and runtime fall back to same-turn gen_metadata estimated_tokens_used when usage_update is absent', async (t) => {
  assert.equal(
    toTokenUsage(
      { inputTokens: 600, outputTokens: 50, cachedReadTokens: 400 },
      2,
      { contextTokens: 848, estimatedContextTokens: 1234 },
    ).totalTokens,
    848,
  )
  assert.equal(
    toTokenUsage(
      { inputTokens: 600, outputTokens: 50, cachedReadTokens: 400 },
      2,
      { estimatedContextTokens: 1234 },
    ).totalTokens,
    1234,
  )
  assert.equal(
    toTokenUsage(
      { inputTokens: 600, outputTokens: 50, cachedReadTokens: 400 },
      2,
      { contextTokens: 0, estimatedContextTokens: 0 },
    ).totalTokens,
    550,
  )

  const { adapter } = makeRuntime(t)
  const base = {
    provider: 'antigravity',
    model: 'gemini-4-argon',
    sessionId: 'S-EST-CTX',
  }

  // Turn 1: no usage_update, same-turn gen_metadata provides estimated_tokens_used = 1234.
  const turn1 = await collect(
    adapter.stream({ ...base, messages: [sys, user('u1', 'ESTCTX 1234 hello')] }),
  )
  assert.equal(finishOf(turn1).reason.kind, 'stop')
  assert.equal(turn1.find((c) => c.type === 'usage').usage.totalTokens, 1234)

  // Turn 2 (same session): neither usage_update nor estimated_tokens_used -> must NOT reuse Turn 1's 1234.
  const turn2 = await collect(
    adapter.stream({
      ...base,
      messages: [sys, user('u1', 'ESTCTX 1234 hello'), assistantFrom('a1', turn1), user('u2', 'plain turn')],
    }),
  )
  assert.equal(finishOf(turn2).reason.kind, 'stop')
  assert.equal(turn2.find((c) => c.type === 'usage').usage.totalTokens, 1050)

  // Turn 3: both usage_update (848) and estimated_tokens_used (2222) -> usage_update wins.
  const turn3 = await collect(
    adapter.stream({
      ...base,
      messages: [
        sys,
        user('u1', 'ESTCTX 1234 hello'),
        assistantFrom('a1', turn1),
        user('u2', 'plain turn'),
        assistantFrom('a2', turn2),
        user('u3', 'ESTCTX 2222\nUSAGEUPD 848'),
      ],
    }),
  )
  assert.equal(finishOf(turn3).reason.kind, 'stop')
  assert.equal(turn3.find((c) => c.type === 'usage').usage.totalTokens, 848)
})

test('initialize promptCapabilities.image dynamically updates catalog input modalities', async (t) => {
  const changed = []
  const { home, runtime } = makeRuntime(t, {
    env: { FAKE_AGY_IMAGE: '0' },
    host: {
      onModelsChanged: () => {
        changed.push(runtime.catalog.inputModalities())
      },
    },
  })
  assert.deepEqual(runtime.catalog.inputModalities(), ['text', 'image'])
  await runtime.ensureReady()
  assert.deepEqual(runtime.catalog.inputModalities(), ['text'])
  assert.deepEqual(changed, [['text']])
  assert.deepEqual(
    new ModelCatalog(join(home, 'catalog.json')).inputModalities(),
    ['text'],
  )
})

test('runtime surfaces hidden SQLite QUOTA_EXHAUSTED on end_turn and refusal while preserving pure safety refusals', async (t) => {
  const { adapter } = makeRuntime(t)
  const quotaPayload = JSON.stringify({
    error: {
      code: 429,
      status: 'RESOURCE_EXHAUSTED',
      details: [
        {
          reason: 'QUOTA_EXHAUSTED',
          metadata: {
            quotaResetTimeStamp: '2026-11-22T20:00:00Z',
            quotaResetDelay: '15m30s',
          },
        },
      ],
    },
  })

  await assert.rejects(
    collect(
      adapter.stream({
        provider: 'antigravity',
        model: 'gemini-4-argon',
        sessionId: 'S-QUOTA-END',
        messages: [sys, user('u1', `STEP 17 ${quotaPayload}\nhello`)],
      }),
    ),
    (err) => {
      assert.equal(err.code, 'QUOTA')
      assert.match(err.message, /quota exceeded/i)
      assert.match(err.message, /2026-11-22T20:00:00Z/)
      assert.match(err.message, /15m30s/)
      return true
    },
  )

  await assert.rejects(
    collect(
      adapter.stream({
        provider: 'antigravity',
        model: 'gemini-4-argon',
        sessionId: 'S-QUOTA-REFUSAL',
        messages: [sys, user('u1', `STEP 17 ${quotaPayload}\nSTOP refusal`)],
      }),
    ),
    (err) => {
      assert.equal(err.code, 'QUOTA')
      assert.match(err.message, /2026-11-22T20:00:00Z/)
      return true
    },
  )

  const refusalChunks = await collect(
    adapter.stream({
      provider: 'antigravity',
      model: 'gemini-4-argon',
      sessionId: 'S-PURE-REFUSAL',
      messages: [sys, user('u1', 'STOP refusal')],
    }),
  )
  assert.equal(finishOf(refusalChunks).reason.kind, 'error')
  assert.equal(finishOf(refusalChunks).reason.failure.code, 'REFUSAL')

  // agy swallows corrupt PNG INVALID_ARGUMENT (code 400) into step_type=17 with end_turn (no usage).
  await assert.rejects(
    collect(
      adapter.stream({
        provider: 'antigravity',
        model: 'gemini-4-neon',
        sessionId: 'S-INVALID-IMAGE',
        messages: [
          sys,
          user(
            'u1',
            'STEP 17 Agent execution terminated due to error. INVALID_ARGUMENT (code 400): Unable to process input image. HTTP 400 Bad Request\nSTOP end_turn',
          ),
        ],
      }),
    ),
    (err) => {
      assert.equal(err.code, 'INVALID_REQUEST')
      assert.match(err.message, /400 INVALID_ARGUMENT.*Unable to process input image/)
      return true
    },
  )
})

test('runtime marks session dirty and rebuilds after hidden INVALID_THINKING_SIGNATURE, while retried step 17 followed by step 15 succeeds', async (t) => {
  const { adapter, prompts } = makeRuntime(t)
  const base = {
    provider: 'antigravity',
    model: 'gemini-4-argon',
    sessionId: 'S-THINK-SIG',
  }

  // Retried step_type=17 followed by step_type=15 must succeed normally.
  const turn1 = await collect(
    adapter.stream({
      ...base,
      messages: [
        sys,
        user(
          'u1',
          'STEP 17 {"reason":"QUOTA_EXHAUSTED"}\nSTEP 15 recovered\nhello',
        ),
      ],
    }),
  )
  assert.equal(finishOf(turn1).reason.kind, 'stop')
  const firstSession = prompts()[0].session

  // Hidden INVALID_THINKING_SIGNATURE throws PROVIDER_ERROR and dirties the session.
  await assert.rejects(
    collect(
      adapter.stream({
        ...base,
        messages: [
          sys,
          user(
            'u1',
            'STEP 17 {"reason":"QUOTA_EXHAUSTED"}\nSTEP 15 recovered\nhello',
          ),
          assistantFrom('a1', turn1),
          user(
            'u2',
            'STEP 17 messages.2.content.0.thinking.signature: Field required\nnext',
          ),
        ],
      }),
    ),
    (err) => {
      assert.equal(err.code, 'PROVIDER_ERROR')
      assert.match(err.message, /invalid thinking signature/i)
      return true
    },
  )
  assert.equal(prompts()[1].session, firstSession)

  // Next turn rebuilds a fresh ACP session instead of reusing the poisoned one.
  const turn3 = await collect(
    adapter.stream({
      ...base,
      messages: [
        sys,
        user(
          'u1',
          'STEP 17 {"reason":"QUOTA_EXHAUSTED"}\nSTEP 15 recovered\nhello',
        ),
        assistantFrom('a1', turn1),
        user('u3', 'after rebuild'),
      ],
    }),
  )
  assert.equal(finishOf(turn3).reason.kind, 'stop')
  assert.notEqual(prompts()[2].session, firstSession)
})

test('streaming usage_update skips SQLite when contextWindow is cached and used > 0, and reads when used === 0', async (t) => {
  const { runtime, adapter } = makeRuntime(t)
  const base = {
    provider: 'antigravity',
    model: 'gemini-4-argon',
    sessionId: 'S-STREAM-GATE',
    tools: [bash],
  }

  // Turn 1 caches gemini-4-argon contextWindow = 512_000.
  const turn1 = await collect(
    adapter.stream({ ...base, messages: [sys, user('u1', 'seed cache')] }),
  )
  assert.equal(finishOf(turn1).reason.kind, 'stop')
  assert.equal(runtime.contextWindowFor('gemini-4-argon'), 512_000)

  // Turn 2: cached contextWindow + positive usage_update (848) skips SQLite during streaming.
  const u2 = user(
    'u2',
    'MAXCTX 999999\nESTCTX 4321\nUSAGEUPD 848\nCALL bash {"command":"hi"}',
  )
  const turn2Step1 = await collect(
    adapter.stream({
      ...base,
      messages: [sys, user('u1', 'seed cache'), assistantFrom('a1', turn1), u2],
    }),
  )
  assert.equal(finishOf(turn2Step1).reason.kind, 'tool-calls')
  assert.equal(runtime.contextWindowFor('gemini-4-argon'), 512_000)
  const conv = runtime.conversations.get('S-STREAM-GATE')
  assert.equal(conv.turn.contextTokens, 848)
  assert.equal(conv.turn.estimatedContextTokens, undefined)

  const [call2] = callsOf(turn2Step1)
  const turn2Step2 = await collect(
    adapter.stream({
      ...base,
      messages: [
        sys,
        user('u1', 'seed cache'),
        assistantFrom('a1', turn1),
        u2,
        assistantFrom('a2-1', turn2Step1),
        tool('t2', call2.id, 'ok2'),
      ],
    }),
  )
  assert.equal(finishOf(turn2Step2).reason.kind, 'stop')
  // Un-gated end-of-turn harvest observes the committed 999_999 window.
  assert.equal(runtime.contextWindowFor('gemini-4-argon'), 999_999)

  // Turn 3: usage_update with used === 0 DOES read SQLite during streaming.
  const u3 = user(
    'u3',
    'MAXCTX 777777\nESTCTX 6543\nUSAGEUPD 0\nCALL bash {"command":"hi3"}',
  )
  const turn3Step1 = await collect(
    adapter.stream({
      ...base,
      messages: [
        sys,
        user('u1', 'seed cache'),
        assistantFrom('a1', turn1),
        u2,
        assistantFrom('a2-1', turn2Step1),
        tool('t2', call2.id, 'ok2'),
        assistantFrom('a2-2', turn2Step2),
        u3,
      ],
    }),
  )
  assert.equal(finishOf(turn3Step1).reason.kind, 'tool-calls')
  assert.equal(runtime.contextWindowFor('gemini-4-argon'), 777_777)
  assert.equal(conv.turn.estimatedContextTokens, 6543)

  const [call3] = callsOf(turn3Step1)
  const turn3Step2 = await collect(
    adapter.stream({
      ...base,
      messages: [
        sys,
        user('u1', 'seed cache'),
        assistantFrom('a1', turn1),
        u2,
        assistantFrom('a2-1', turn2Step1),
        tool('t2', call2.id, 'ok2'),
        assistantFrom('a2-2', turn2Step2),
        u3,
        assistantFrom('a3-1', turn3Step1),
        tool('t3', call3.id, 'ok3'),
      ],
    }),
  )
  assert.equal(finishOf(turn3Step2).reason.kind, 'stop')
})

test('atomic MCP commit and same-tick abort guard preserve deferred suffix and unawaited relay updates', async () => {
  const turn = new AcpTurn('atomic-commit')
  const prompt = deferred()
  turn.bindPrompt(prompt.promise)
  const c1 = turn.park('bash', { command: 'a' })
  const c2 = turn.park('bash', { command: 'b' })
  turn.markPending(c1.id)
  turn.markPending(c2.id)
  turn.markRelayed(c1.id)
  turn.markRelayed(c2.id)
  turn.deliverToolResults(
    new Map([
      [c1.id, { content: [{ type: 'text', text: 'res-a' }] }],
      [c2.id, { content: [{ type: 'text', text: 'res-b' }] }],
    ]),
    '<user>\npreserved-steer\n</user>',
  )

  // 1. Same-tick Promise.race tie: c1 is already resolved AND signal is already aborted.
  const abortedCtrl = new AbortController()
  abortedCtrl.abort()
  const tieResult = await turn.awaitRelayedCall(c1.id, 60_000, abortedCtrl.signal)
  assert.equal(tieResult.isError, true)
  assert.match(tieResult.content[0].text, /cancelled/i)

  // 2. Rejected commit (closed HTTP response): finalize is never called, state stays intact.
  const closedCtrl = new AbortController()
  let finalizeCalls = 0
  const rejectedResult = await turn.awaitRelayedCall(
    c1.id,
    60_000,
    closedCtrl.signal,
    () => ({ content: [{ type: 'text', text: 'The tool call was cancelled.' }], isError: true }),
  )
  assert.equal(rejectedResult.isError, true)
  assert.equal(finalizeCalls, 0)

  // 3. Subsequent healthy await receives c1 result plus preserved suffix and c2 completion update.
  const liveCtrl = new AbortController()
  const committed = await turn.awaitRelayedCall(
    c1.id,
    60_000,
    liveCtrl.signal,
    (finalize) => {
      finalizeCalls++
      return finalize()
    },
  )
  assert.equal(finalizeCalls, 1)
  assert.equal(committed.content[0].text, 'res-a')
  assert.match(committed.content[1].text, /preserved-steer/)
  assert.match(committed.content[1].text, new RegExp(c2.id))
})

test('concurrent pi_await_result is rejected without mutating relays and waiter slot releases after relay or abort', async () => {
  const turn = new AcpTurn('reentry-guard')
  const prompt = deferred()
  turn.bindPrompt(prompt.promise)

  // Concurrent pi_await_result while invokeTool is actively waiting.
  const invokeCtrl = new AbortController()
  const invokePromise = turn.invokeTool('bash', { command: 'slow' }, 60_000, invokeCtrl.signal)
  const [call] = [...turn.calls.values()].map((e) => e.call)
  const dupWhileInvoke = await turn.awaitRelayedCall(call.id, 60_000, new AbortController().signal)
  assert.deepEqual(dupWhileInvoke, {
    content: [{ type: 'text', text: `Tool call ${call.id} is already being awaited.` }],
    isError: true,
  })

  // Aborting invokeTool releases active waiter so pi_await_result can resume.
  invokeCtrl.abort()
  const invokeCancelled = await invokePromise
  assert.equal(invokeCancelled.isError, true)

  // Concurrent pi_await_result while another pi_await_result is actively waiting.
  turn.markRelayed(call.id)
  const wait1Ctrl = new AbortController()
  const wait1 = turn.awaitRelayedCall(call.id, 60_000, wait1Ctrl.signal)
  const dupWhileAwait = await turn.awaitRelayedCall(call.id, 60_000, new AbortController().signal)
  assert.deepEqual(dupWhileAwait, {
    content: [{ type: 'text', text: `Tool call ${call.id} is already being awaited.` }],
    isError: true,
  })

  // Aborting wait1 releases waiter slot; next await succeeds when result arrives.
  wait1Ctrl.abort()
  assert.equal((await wait1).isError, true)
  turn.markPending(call.id)
  turn.deliverToolResults(new Map([[call.id, { content: [{ type: 'text', text: 'done' }] }]]), '')
  const finalResult = await turn.awaitRelayedCall(call.id, 60_000, new AbortController().signal)
  assert.deepEqual(finalResult, { content: [{ type: 'text', text: 'done' }] })
})

test('pumpStep skips max_tokens auto-continuation while turn.isRelaying is true', async () => {
  const turn = new AcpTurn('relay-max-tokens')
  const prompt = deferred()
  turn.bindPrompt(prompt.promise)
  const call = turn.park('bash', { command: 'long' })
  turn.markRelayed(call.id)
  assert.equal(turn.isRelaying, true)
  turn.events.shift()
  prompt.resolve({ stopReason: 'max_tokens' })
  await turn.promptSettled
  let continuations = 0
  await assert.rejects(
    collect(
      pumpStep(
        turn,
        {
          parkSettleMs: 0,
          maxContinuations: 3,
          continuePrompt: async () => {
            continuations++
            return { stopReason: 'end_turn' }
          },
          cancel() {},
        },
        undefined,
      ),
    ),
    (err) => err?.code === 'PROVIDER_ERROR' && /relayed tool result/.test(err.message),
  )
  assert.equal(continuations, 0)
  assert.equal(turn.continuations, 0)
})

test('select clamps thought_level to live levelOption options, skips empty options, and feeds applyConfigOption into catalog', async (t) => {
  const selected = []
  let modelChanges = 0
  const initialOptions = [
    {
      id: 'model',
      category: 'model',
      currentValue: 'claude-opus-5-5',
      options: [
        { value: 'claude-opus-5-5', name: 'Claude Opus 5.5' },
        { value: 'gemini-4-argon', name: 'Gemini 4 Argon' },
        { value: 'fixed-no-efforts', name: 'Fixed No Efforts' },
      ],
    },
    {
      id: 'thought_level',
      category: 'thought_level',
      currentValue: 'xhigh',
      options: [{ value: 'low' }, { value: 'high' }, { value: 'xhigh' }],
    },
  ]
  const narrowedForArgon = [
    {
      id: 'model',
      category: 'model',
      currentValue: 'gemini-4-argon',
      options: [
        { value: 'claude-opus-5-5', name: 'Claude Opus 5.5' },
        { value: 'gemini-4-argon', name: 'Gemini 4 Argon' },
        { value: 'fixed-no-efforts', name: 'Fixed No Efforts' },
        { value: 'newly-added-model', name: 'Newly Added Model' },
      ],
    },
    {
      id: 'thought_level',
      category: 'thought_level',
      currentValue: 'low',
      options: [{ value: 'low' }, { value: 'high' }],
    },
  ]
  const emptyEffortsForFixed = [
    {
      id: 'model',
      category: 'model',
      currentValue: 'fixed-no-efforts',
      options: narrowedForArgon[0].options,
    },
    {
      id: 'thought_level',
      category: 'thought_level',
      currentValue: 'low',
      options: [],
    },
  ]
  const optionResponses = new Map([
    ['model:gemini-4-argon', narrowedForArgon],
    ['thought_level:high', narrowedForArgon],
    ['model:fixed-no-efforts', emptyEffortsForFixed],
  ])
  const { runtime } = makeRuntime(t, {
    host: {
      onModelsChanged: () => {
        modelChanges++
      },
      spawnAcp: () =>
        scriptedChild({
          initialize: (request, wire) =>
            sendWireResult(request, wire, {
              protocolVersion: 1,
              agentInfo: { name: 'clamp-fake', version: '1.5.23' },
            }),
          'session/new': (request, wire) =>
            sendWireResult(request, wire, {
              sessionId: 's-clamp',
              configOptions: initialOptions,
            }),
          'session/set_config_option': (request, wire) => {
            selected.push([request.params.configId, request.params.value])
            const key = `${request.params.configId}:${request.params.value}`
            sendWireResult(request, wire, {
              configOptions: optionResponses.get(key),
            })
          },
          'session/prompt': (request, wire) => {
            wire.stdout.write(
              `${JSON.stringify({
                jsonrpc: '2.0',
                method: 'session/update',
                params: {
                  sessionId: 's-clamp',
                  update: {
                    sessionUpdate: 'agent_message_chunk',
                    content: { type: 'text', text: 'ok' },
                  },
                },
              })}\n`,
            )
            sendWireResult(request, wire, { stopReason: 'end_turn' })
          },
        }),
    },
  })

  // Requesting xhigh for gemini-4-argon clamps to high after model switch returns narrowed options.
  const first = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      reasoningEffort: 'xhigh',
      sessionId: 'S-CLAMP',
      messages: [sys, user('u1', 'hi')],
    }),
  )
  assert.equal(finishOf(first).reason.kind, 'stop')
  assert.deepEqual(selected, [
    ['model', 'gemini-4-argon'],
    ['thought_level', 'high'],
  ])
  assert.equal(runtime.conversations.get('S-CLAMP').session.effort, 'high')
  assert.equal(runtime.catalog.list().some((m) => m.id === 'newly-added-model'), true)
  assert.ok(modelChanges >= 2)

  // Switching to a model with empty levelOption.options does not send thought_level.
  const second = await collect(
    runtime.stream({
      model: 'fixed-no-efforts',
      reasoningEffort: 'xhigh',
      sessionId: 'S-CLAMP',
      messages: [sys, user('u1', 'hi'), assistantFrom('a1', first), user('u2', 'next')],
    }),
  )
  assert.equal(finishOf(second).reason.kind, 'stop')
  assert.deepEqual(selected, [
    ['model', 'gemini-4-argon'],
    ['thought_level', 'high'],
    ['model', 'fixed-no-efforts'],
  ])
})

test('reconcileBinaryFingerprint resets state to idle, cleans session artifacts, and marks idle conversations dirty', async (t) => {
  const binDir = mkdtempSync(join(tmpdir(), 'agy-bin-reconcile-'))
  t.after(() => rmSync(binDir, { recursive: true, force: true }))
  const customFake = join(binDir, 'agy')
  copyFileSync(fake, customFake)
  chmodSync(customFake, 0o755)

  const { home, runtime, adapter } = makeRuntime(t, {
    config: { command: customFake },
  })
  await collect(
    adapter.stream({
      provider: 'antigravity',
      model: 'gemini-4-argon',
      sessionId: 'S-RECONCILE',
      messages: [sys, user('u1', 'hello')],
    }),
  )
  const conv = runtime.conversations.get('S-RECONCILE')
  const oldSessionId = conv.session.sessionId
  assert.equal(typeof oldSessionId, 'string')
  assert.equal(existsSync(join(home, 'agy', 'conversations', `${oldSessionId}.db`)), true)
  assert.equal(runtime.status().state, 'ready')
  assert.equal(runtime.status().liveSessions, 1)

  writeFileSync(customFake, `${readFileSync(customFake, 'utf8')}\n// upgraded\n`)
  chmodSync(customFake, 0o755)
  runtime.reconcileBinaryFingerprint()

  assert.equal(runtime.status().state, 'idle')
  assert.equal(runtime.status().liveSessions, 0)
  assert.equal(conv.session, undefined)
  assert.equal(conv.needsRebuild, true)
  assert.equal(existsSync(join(home, 'agy', 'conversations', `${oldSessionId}.db`)), false)
  assert.equal(existsSync(join(home, 'agy', 'brain', oldSessionId)), false)
})

test('monotonic sleep-resilient sweep survives 2-hour sleep wake, evicts after cumulative idle TTL, and tolerates clock rollback', async (t) => {
  let clock = 10_000
  const { runtime } = makeRuntime(t, {
    config: { idleSessionTtlMs: 1_800_000 },
    host: { monotonicNow: () => clock },
  })
  await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-SLEEP',
      messages: [sys, user('u1', 'hello')],
    }),
  )
  const conv = runtime.conversations.get('S-SLEEP')
  assert.equal(conv.idleMs, 0)

  // Sudden 2-hour jump in a single sweep tick advances idleMs by at most 2 * 60_000ms.
  clock += 7_200_000
  runtime.sweep()
  assert.equal(runtime.conversations.get('S-SLEEP'), conv)
  assert.equal(conv.idleMs, 120_000)

  // Clock rollback (negative delta) does not corrupt idleMs or falsely evict.
  clock -= 500_000
  runtime.sweep()
  assert.equal(runtime.conversations.get('S-SLEEP'), conv)
  assert.equal(conv.idleMs, 120_000)

  // Separate runtime with 150s TTL evicts after 3 cumulative 60s idle ticks.
  let shortClock = 1_000
  const shortRt = makeRuntime(t, {
    config: { idleSessionTtlMs: 150_000 },
    host: { monotonicNow: () => shortClock },
  }).runtime
  await collect(
    shortRt.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-CUMULATIVE',
      messages: [sys, user('u1', 'hello')],
    }),
  )
  shortClock += 60_000
  shortRt.sweep()
  assert.equal(shortRt.conversations.has('S-CUMULATIVE'), true)
  shortClock += 60_000
  shortRt.sweep()
  assert.equal(shortRt.conversations.has('S-CUMULATIVE'), true)
  shortClock += 60_000
  await shortRt.sweep()
  assert.equal(shortRt.conversations.has('S-CUMULATIVE'), false)
})

test('accountInfo caches logged email across status calls for 10s monotonic TTL and invalidates immediately on log mutation', (t) => {
  let clock = 50_000
  const { home, runtime } = makeRuntime(t, {
    host: { monotonicNow: () => clock },
  })
  const logDir = join(home, 'log')
  mkdirSync(logDir, { recursive: true })
  const rotated1 = join(logDir, 'cli-1.log')
  writeFileSync(rotated1, 'applyAuthResult: email=first@example.com\n')
  assert.equal(runtime.status().account?.email, 'first@example.com')

  // In-place overwrite of rotated file within 10s TTL serves cached email without rescanning.
  writeFileSync(rotated1, 'applyAuthResult: email=second@example.com\n')
  clock += 5_000
  assert.equal(runtime.status().account?.email, 'first@example.com')

  // Advancing monotonic clock past 10s TTL refreshes email from disk.
  clock += 5_000
  assert.equal(runtime.status().account?.email, 'second@example.com')

  // Mutating acp.log invalidates fingerprint immediately at the same monotonic timestamp.
  writeFileSync(join(home, 'acp.log'), 'applyAuthResult: email=third@example.com\n')
  assert.equal(runtime.status().account?.email, 'third@example.com')

  // Creating a new rotated log in log/ invalidates immediately after removing acp.log.
  rmSync(join(home, 'acp.log'))
  const rotated2 = join(logDir, 'cli-2.log')
  writeFileSync(rotated2, 'applyAuthResult: email=fourth@example.com\n')
  utimesSync(rotated2, new Date(Date.now() + 60_000), new Date(Date.now() + 60_000))
  assert.equal(runtime.status().account?.email, 'fourth@example.com')
})

test('standalone warmup stops its temporary process after discovery and warm disk cache skips spawning entirely', async (t) => {
  const { home, runtime, inits, mcps } = makeRuntime(t)

  // Cold start discovers once and tears down the temporary front and bridge immediately.
  await runtime.warmup()
  assert.equal(inits().length, 1)
  assert.equal(mcps().length, 1)
  assert.equal(runtime.status().state, 'idle')
  assert.equal(runtime.process, undefined)
  assert.equal(runtime.bridge.server, undefined)
  assert.equal(runtime.sweeper, undefined)
  assert.ok(runtime.catalog.list().length > 0)

  // Fresh runtime reusing the same home with matching binaryFingerprint spawns nothing on warmup().
  let spawnCalls = 0
  let commandCalls = 0
  const second = new AntigravityRuntime({
    config: { ...DEFAULT_CONFIG, command: fake, home },
    spawnAcp: () => {
      spawnCalls++
      throw new Error('unexpected spawn on warm cache')
    },
    runCommand: async () => {
      commandCalls++
      return { code: 0, stdout: '{}', stderr: '' }
    },
    log: { info: () => undefined, warn: () => undefined },
    onModelsChanged: () => undefined,
  })
  t.after(() => second.dispose())
  assert.equal(second.catalog.hasFreshCache(), true)
  await second.warmup()
  assert.equal(spawnCalls, 0)
  assert.equal(commandCalls, 0)
  assert.equal(second.status().state, 'idle')
  assert.equal(second.process, undefined)
  assert.equal(second.bridge.server, undefined)
})

test('stream arriving during standalone warmup adopts the front instead of tearing it down', async (t) => {
  const gate = deferred()
  const entered = deferred()
  const configOptions = [
    {
      id: 'model',
      options: [{ value: 'gemini-4-argon', name: 'Gemini 4 Argon' }],
    },
    { id: 'thought_level', options: [{ value: 'high' }] },
  ]
  const availableModels = [{ modelId: 'gemini-4-argon-high' }]
  let spawns = 0
  const { runtime } = makeRuntime(t, {
    host: {
      spawnAcp: () => {
        spawns++
        const stdout = new PassThrough()
        const exited = Promise.withResolvers()
        const sessionNewHandlers = [
          async () => {
            entered.resolve()
            await gate.promise
            return {
              sessionId: 's-disc',
              configOptions,
              models: { availableModels },
            }
          },
          async () => ({
            sessionId: 's-live',
            configOptions,
            models: { availableModels },
          }),
        ]
        const handlers = {
          initialize: async () => ({
            protocolVersion: 1,
            agentInfo: { name: 'Fake ACP', version: '1.5.23' },
            agentCapabilities: { promptCapabilities: { image: true } },
          }),
          'session/new': () => sessionNewHandlers.shift()(),
          'session/set_config_option': async () => ({ configOptions }),
          'session/prompt': async (params) => {
            stdout.write(
              `${JSON.stringify({
                jsonrpc: '2.0',
                method: 'session/update',
                params: {
                  sessionId: params.sessionId,
                  update: {
                    sessionUpdate: 'agent_message_chunk',
                    content: { type: 'text', text: 'adopted' },
                  },
                },
              })}\n`,
            )
            return { stopReason: 'end_turn' }
          },
          'session/close': async () => ({}),
        }
        return {
          stdout,
          exited: exited.promise,
          stderrTail: () => '',
          terminate: () => exited.resolve({ code: 0, signal: null }),
          stdin: new Writable({
            write(data, _encoding, done) {
              const req = JSON.parse(data)
              void handlers[req.method](req.params).then((result) => {
                stdout.write(
                  `${JSON.stringify({ jsonrpc: '2.0', id: req.id, result })}\n`,
                )
              })
              done()
            },
          }),
        }
      },
    },
  })

  const warming = runtime.warmup()
  await entered.promise
  const streaming = collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'ADOPT',
      messages: [sys, user('u1', 'hello')],
    }),
  )
  gate.resolve()
  const [, chunks] = await Promise.all([warming, streaming])
  assert.equal(finishOf(chunks).reason.kind, 'stop')
  assert.equal(textOf(chunks), 'adopted')
  assert.equal(spawns, 1)
  assert.equal(runtime.status().state, 'ready')
  assert.equal(runtime.process?.alive, true)
  assert.equal(runtime.status().liveSessions, 1)
})

test('readQuota discovers missing tier once on a warm model cache and stops the temporary front', async (t) => {
  const { home, runtime: seed } = makeRuntime(t)
  await seed.warmup()
  const cached = JSON.parse(readFileSync(join(home, 'catalog.json'), 'utf8'))
  delete cached.tier
  writeFileSync(join(home, 'catalog.json'), `${JSON.stringify(cached)}\n`)

  const commandReplies = {
    '--version': 'fake-agy 0.0.1',
    '-p': JSON.stringify({ command: { data: { groups: [] } } }),
  }
  const { runtime, inits, mcps } = makeRuntime(t, {
    config: { home },
    host: {
      runCommand: async (argv) => ({
        code: 0,
        stdout: commandReplies[argv[1]],
        stderr: '',
      }),
    },
  })
  assert.equal(runtime.catalog.hasFreshCache(), true)
  assert.equal(runtime.catalog.tier(), undefined)

  const snapshot = await runtime.readQuota(true)
  assert.equal(snapshot.account?.plan, 'Google AI Ultra')
  assert.equal(inits().length, 1)
  assert.equal(mcps().length, 1)
  assert.equal(runtime.status().state, 'idle')
  assert.equal(runtime.process, undefined)
  assert.equal(runtime.bridge.server, undefined)
})

test('mid-stream agy upgrade defers fingerprint sync so stale process observations never forge the new fingerprint', async (t) => {
  const binDir = mkdtempSync(join(tmpdir(), 'agy-mid-upgrade-'))
  t.after(() => rmSync(binDir, { recursive: true, force: true }))
  const customFake = join(binDir, 'agy')
  copyFileSync(fake, customFake)
  chmodSync(customFake, 0o755)

  const { home, runtime, mcps, rpcFrames } = makeRuntime(t, {
    config: { command: customFake },
  })
  const parked = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'BUSY-FP',
      tools: [bash],
      messages: [sys, user('u1', 'CALL bash {"command":"ls"}')],
    }),
  )
  assert.equal(finishOf(parked).reason.kind, 'tool-calls')
  const savedV1 = JSON.parse(readFileSync(join(home, 'catalog.json'), 'utf8'))
  assert.equal(mcps().length, 1)

  // Upgrade binary while BUSY-FP holds a live parked turn; forced warmup on stale proc must not stamp fp2,
  // and preflight metadata (status().binary/version) and session cwd (<home>/workspace) must stay intact.
  const statusBefore = runtime.status()
  assert.equal(statusBefore.binary, customFake)
  assert.equal(typeof statusBefore.version, 'string')
  const sessionNewBefore = rpcFrames.filter(
    (m) => m.method === 'session/new',
  ).length
  writeFileSync(customFake, `${readFileSync(customFake, 'utf8')}\n// upgraded\n`)
  chmodSync(customFake, 0o755)
  await runtime.warmup({ force: true })
  const statusDuringBusy = runtime.status()
  assert.equal(statusDuringBusy.binary, statusBefore.binary)
  assert.equal(statusDuringBusy.version, statusBefore.version)
  assert.deepEqual(
    rpcFrames
      .filter((m) => m.method === 'session/new')
      .slice(sessionNewBefore)
      .map((m) => m.params.cwd),
    [join(home, 'workspace')],
  )
  const duringBusy = JSON.parse(readFileSync(join(home, 'catalog.json'), 'utf8'))
  assert.equal(duringBusy.binaryFingerprint, savedV1.binaryFingerprint)
  assert.equal(mcps().length, 2)

  // Once the active turn settles and the runtime is idle, non-forced warmup detaches stale proc and probes fp2.
  runtime.settleConversation('BUSY-FP')
  await runtime.warmup()
  const afterUpgrade = JSON.parse(readFileSync(join(home, 'catalog.json'), 'utf8'))
  assert.notEqual(afterUpgrade.binaryFingerprint, savedV1.binaryFingerprint)
  assert.equal(mcps().length, 3)
  assert.equal(runtime.status().state, 'idle')
  assert.equal(runtime.process, undefined)
  assert.equal(runtime.bridge.server, undefined)
})

test('unexpected ACP child exit during standalone warmup closes MCP bridge and clears sweeper', async (t) => {
  const { runtime } = makeRuntime(t, {
    host: {
      spawnAcp: () => {
        const stdout = new PassThrough()
        const exited = Promise.withResolvers()
        const handlers = {
          initialize: (id) => {
            stdout.write(
              `${JSON.stringify({
                jsonrpc: '2.0',
                id,
                result: {
                  protocolVersion: 1,
                  agentInfo: { name: 'Fake ACP', version: '1.5.23' },
                  agentCapabilities: { promptCapabilities: { image: true } },
                },
              })}\n`,
            )
          },
          'session/new': () => {
            exited.resolve({ code: 1, signal: null })
            stdout.end()
          },
        }
        return {
          stdout,
          exited: exited.promise,
          stderrTail: () => 'fatal crash',
          terminate: () => exited.resolve({ code: 1, signal: 'SIGTERM' }),
          stdin: new Writable({
            write(data, _encoding, done) {
              const req = JSON.parse(data)
              handlers[req.method](req.id)
              done()
            },
          }),
        }
      },
    },
  })

  await assert.rejects(runtime.warmup(), /agy acp exited/)
  assert.equal(runtime.process, undefined)
  assert.equal(runtime.bridge.server, undefined)
  assert.equal(runtime.sweeper, undefined)
  assert.equal(runtime.status().state, 'error')
})

test('sweep reaps an idle front after evicting its last session and after resetConversations exceeds idleSessionTtlMs', async (t) => {
  let clock = 1_000
  const { runtime } = makeRuntime(t, {
    config: { idleSessionTtlMs: 150_000 },
    host: { monotonicNow: () => clock },
  })
  await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'REAP-1',
      messages: [sys, user('u1', 'hello')],
    }),
  )
  const proc1 = runtime.process
  const proc1Exited = new Promise((resolve) => proc1.onExit(resolve))
  assert.equal(proc1?.alive, true)

  clock += 60_000
  runtime.sweep()
  clock += 60_000
  runtime.sweep()
  assert.equal(runtime.process, proc1)

  // Third tick exceeds 150s TTL: evicts session and stops the idle front after closeSession settles.
  clock += 60_000
  await runtime.sweep()
  assert.equal(runtime.conversations.size, 0)
  await proc1Exited
  assert.equal(proc1.alive, false)
  assert.equal(runtime.process, undefined)
  assert.equal(runtime.bridge.server, undefined)
  assert.equal(runtime.sweeper, undefined)
  assert.equal(runtime.status().state, 'idle')

  // Restarting works cleanly; resetConversations keeps the front warm until idleSessionTtlMs elapses.
  await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'REAP-2',
      messages: [sys, user('u2', 'again')],
    }),
  )
  const proc2 = runtime.process
  const proc2Exited = new Promise((resolve) => proc2.onExit(resolve))
  await runtime.resetConversations()
  assert.equal(proc2?.alive, true)
  assert.equal(runtime.status().state, 'ready')

  clock += 60_000
  runtime.sweep()
  clock += 60_000
  runtime.sweep()
  assert.equal(runtime.process, proc2)

  clock += 60_000
  runtime.sweep()
  await proc2Exited
  assert.equal(proc2.alive, false)
  assert.equal(runtime.process, undefined)
  assert.equal(runtime.bridge.server, undefined)
  assert.equal(runtime.status().state, 'idle')
})

test('resetConversations returns cleanly when racing with dispose and answerPermission guards non-array options', async (t) => {
  const { runtime } = makeRuntime(t)
  await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'RACE-1',
      messages: [sys, user('u1', 'hello')],
    }),
  )
  const conv = runtime.conversations.get('RACE-1')
  assert.ok(conv)
  assert.deepEqual(
    runtime.answerPermission(conv, {
      sessionId: conv.session.sessionId,
      options: null,
    }),
    { outcome: 'cancelled' },
  )

  const release = await runtime.mutex.acquire('RACE-1')
  const resetting = runtime.resetConversations()
  const disposing = runtime.dispose()
  release()
  await Promise.all([resetting, disposing])
  await runtime.resetConversations()
  assert.equal(runtime.conversations.size, 0)
})

test('idle sweep + front reap resumes session via session/resume with fresh MCP tenant, re-applied model/effort, and delta prompt', async (t) => {
  let clock = 1_000
  const { home, runtime, prompts, mcps } = makeRuntime(t, {
    config: { idleSessionTtlMs: 150_000 },
    host: { monotonicNow: () => clock },
  })
  const turn1 = await collect(
    runtime.stream({
      model: 'gemini-4-neon',
      reasoningEffort: 'low',
      sessionId: 'RESUME-1',
      messages: [sys, user('u1', 'first turn')],
    }),
  )
  const proc1 = runtime.process
  const proc1Exited = new Promise((resolve) => proc1.onExit(resolve))
  const sessionId1 = runtime.conversations.get('RESUME-1').session.sessionId
  const dbPath = join(home, 'agy', 'conversations', `${sessionId1}.db`)
  assert.equal(existsSync(dbPath), true)

  clock += 60_000
  runtime.sweep()
  clock += 60_000
  runtime.sweep()
  clock += 60_000
  runtime.sweep()
  await proc1Exited

  assert.equal(runtime.conversations.size, 0)
  assert.equal(runtime.status().liveSessions, 0)
  assert.equal(runtime.process, undefined)
  assert.equal(existsSync(dbPath), true)

  await collect(
    runtime.stream({
      model: 'gemini-4-neon',
      reasoningEffort: 'low',
      sessionId: 'RESUME-1',
      messages: [
        sys,
        user('u1', 'first turn'),
        assistantFrom('a1', turn1),
        user('u2', 'second turn'),
      ],
    }),
  )
  assert.notEqual(runtime.process, proc1)
  assert.equal(runtime.conversations.get('RESUME-1').session.sessionId, sessionId1)

  const mcpEntries = mcps()
  assert.equal(mcpEntries.length, 2)
  assert.equal(mcpEntries[1].resumed, true)
  assert.equal(mcpEntries[1].session, sessionId1)
  assert.notEqual(mcpEntries[1].url, mcpEntries[0].url)
  assert.notEqual(mcpEntries[1].authorization, mcpEntries[0].authorization)

  const promptEntries = prompts()
  assert.equal(promptEntries.length, 2)
  assert.equal(promptEntries[1].model, 'gemini-4-neon')
  assert.equal(promptEntries[1].level, 'low')
  assert.equal(promptEntries[1].text, 'second turn')
  assert.doesNotMatch(promptEntries[1].text, /<pi_history>/)
  assert.doesNotMatch(promptEntries[1].text, /<system_instructions>/)
})

test('session/resume falls back to session/new + replayPrompt and cleans artifacts on -32603 and -32002', async (t) => {
  // Case 1: -32603 (missing DB on disk under --process-per-session).
  let clock1 = 1_000
  const warnings1 = []
  const rt1 = makeRuntime(t, {
    config: { idleSessionTtlMs: 150_000 },
    host: {
      monotonicNow: () => clock1,
      log: { info: () => undefined, warn: (msg) => warnings1.push(msg) },
    },
  })
  const turn1a = await collect(
    rt1.runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'FALLBACK-32603',
      messages: [sys, user('u1', 'before missing db')],
    }),
  )
  const proc1 = rt1.runtime.process
  const proc1Exited = new Promise((resolve) => proc1.onExit(resolve))
  const sid1 = rt1.runtime.conversations.get('FALLBACK-32603').session.sessionId
  clock1 += 60_000
  rt1.runtime.sweep()
  clock1 += 60_000
  rt1.runtime.sweep()
  clock1 += 60_000
  rt1.runtime.sweep()
  await proc1Exited

  rmSync(join(rt1.home, 'agy', 'conversations', `${sid1}.db`), { force: true })
  assert.equal(existsSync(join(rt1.home, 'agy', 'brain', sid1)), true)

  await collect(
    rt1.runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'FALLBACK-32603',
      messages: [
        sys,
        user('u1', 'before missing db'),
        assistantFrom('a1', turn1a),
        user('u2', 'after missing db'),
      ],
    }),
  )
  assert.equal(
    warnings1.some((w) => w.includes('session/resume failed')),
    true,
  )
  assert.equal(existsSync(join(rt1.home, 'agy', 'brain', sid1)), false)
  assert.match(rt1.prompts()[1].text, /<pi_history>/)
  assert.match(rt1.prompts()[1].text, /<system_instructions>/)
  assert.match(rt1.prompts()[1].text, /after missing db/)

  // Case 2: -32002 (explicit JSON-RPC remote error).
  let clock2 = 1_000
  const warnings2 = []
  const rt2 = makeRuntime(t, {
    config: { idleSessionTtlMs: 150_000 },
    env: { FAKE_AGY_RESUME_ERROR: '-32002' },
    host: {
      monotonicNow: () => clock2,
      log: { info: () => undefined, warn: (msg) => warnings2.push(msg) },
    },
  })
  const turn1b = await collect(
    rt2.runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'FALLBACK-32002',
      messages: [sys, user('u1', 'before 32002')],
    }),
  )
  const proc2 = rt2.runtime.process
  const proc2Exited = new Promise((resolve) => proc2.onExit(resolve))
  const sid2 = rt2.runtime.conversations.get('FALLBACK-32002').session.sessionId
  clock2 += 60_000
  rt2.runtime.sweep()
  clock2 += 60_000
  rt2.runtime.sweep()
  clock2 += 60_000
  rt2.runtime.sweep()
  await proc2Exited
  assert.equal(
    existsSync(join(rt2.home, 'agy', 'conversations', `${sid2}.db`)),
    true,
  )

  await collect(
    rt2.runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'FALLBACK-32002',
      messages: [
        sys,
        user('u1', 'before 32002'),
        assistantFrom('a1', turn1b),
        user('u2', 'after 32002'),
      ],
    }),
  )
  assert.equal(
    warnings2.some((w) => w.includes('session/resume failed')),
    true,
  )
  assert.notEqual(rt2.runtime.conversations.get('FALLBACK-32002').session.sessionId, sid2)
  assert.equal(
    existsSync(join(rt2.home, 'agy', 'conversations', `${sid2}.db`)),
    false,
  )
  assert.equal(existsSync(join(rt2.home, 'agy', 'brain', sid2)), false)
  assert.match(rt2.prompts()[1].text, /<pi_history>/)
  assert.match(rt2.prompts()[1].text, /after 32002/)
})

test('history or system prompt divergence while dormant skips session/resume and cleans dormant DB', async (t) => {
  let clock = 1_000
  const { home, runtime, prompts, mcps } = makeRuntime(t, {
    config: { idleSessionTtlMs: 150_000 },
    host: { monotonicNow: () => clock },
  })
  const turnSys = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'DIV-SYS',
      messages: [sys, user('u1', 'sys original')],
    }),
  )
  await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'DIV-HIST',
      messages: [sys, user('u1', 'hist original')],
    }),
  )
  const proc1 = runtime.process
  const proc1Exited = new Promise((resolve) => proc1.onExit(resolve))
  const sidSys = runtime.conversations.get('DIV-SYS').session.sessionId
  const sidHist = runtime.conversations.get('DIV-HIST').session.sessionId

  clock += 60_000
  runtime.sweep()
  clock += 60_000
  runtime.sweep()
  clock += 60_000
  runtime.sweep()
  await proc1Exited

  const dbSys = join(home, 'agy', 'conversations', `${sidSys}.db`)
  const dbHist = join(home, 'agy', 'conversations', `${sidHist}.db`)
  assert.equal(existsSync(dbSys), true)
  assert.equal(existsSync(dbHist), true)

  const changedSys = {
    id: 'sys',
    role: 'system',
    content: [{ type: 'text', text: 'You are a different assistant.' }],
    source: { kind: 'system-prompt' },
  }
  await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'DIV-SYS',
      messages: [
        changedSys,
        user('u1', 'sys original'),
        assistantFrom('a1', turnSys),
        user('u2', 'sys follow-up'),
      ],
    }),
  )
  assert.equal(existsSync(dbSys), false)
  assert.match(prompts()[2].text, /<pi_history>/)

  await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'DIV-HIST',
      messages: [sys, user('u-compacted', 'compacted summary')],
    }),
  )
  assert.equal(existsSync(dbHist), false)
  assert.match(prompts()[3].text, /<system_instructions>/)
  assert.equal(
    mcps().some((entry) => entry.resumed === true),
    false,
  )
})

test('explicit resetConversations, dispose, and binary upgrade delete dormant session DBs', async (t) => {
  // 1. resetConversations deletes dormant DB.
  let clock1 = 1_000
  const rt1 = makeRuntime(t, {
    config: { idleSessionTtlMs: 150_000 },
    host: { monotonicNow: () => clock1 },
  })
  await collect(
    rt1.runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'TEARDOWN-RESET',
      messages: [sys, user('u1', 'hello')],
    }),
  )
  const proc1 = rt1.runtime.process
  const proc1Exited = new Promise((resolve) => proc1.onExit(resolve))
  const sid1 = rt1.runtime.conversations.get('TEARDOWN-RESET').session.sessionId
  const db1 = join(rt1.home, 'agy', 'conversations', `${sid1}.db`)
  clock1 += 60_000
  rt1.runtime.sweep()
  clock1 += 60_000
  rt1.runtime.sweep()
  clock1 += 60_000
  rt1.runtime.sweep()
  await proc1Exited
  assert.equal(existsSync(db1), true)
  await rt1.runtime.resetConversations()
  assert.equal(existsSync(db1), false)

  // 2. dispose deletes dormant DB.
  let clock2 = 1_000
  const rt2 = makeRuntime(t, {
    config: { idleSessionTtlMs: 150_000 },
    host: { monotonicNow: () => clock2 },
  })
  await collect(
    rt2.runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'TEARDOWN-DISPOSE',
      messages: [sys, user('u1', 'hello')],
    }),
  )
  const proc2 = rt2.runtime.process
  const proc2Exited = new Promise((resolve) => proc2.onExit(resolve))
  const sid2 = rt2.runtime.conversations.get('TEARDOWN-DISPOSE').session.sessionId
  const db2 = join(rt2.home, 'agy', 'conversations', `${sid2}.db`)
  clock2 += 60_000
  rt2.runtime.sweep()
  clock2 += 60_000
  rt2.runtime.sweep()
  clock2 += 60_000
  rt2.runtime.sweep()
  await proc2Exited
  assert.equal(existsSync(db2), true)
  await rt2.runtime.dispose()
  assert.equal(existsSync(db2), false)

  // 3. Binary upgrade while dormant deletes dormant DB and skips session/resume.
  const binDir = mkdtempSync(join(tmpdir(), 'agy-bin-upgrade-'))
  t.after(() => rmSync(binDir, { recursive: true, force: true }))
  const upgradeBin = join(binDir, 'fake-agy.mjs')
  copyFileSync(fake, upgradeBin)
  chmodSync(upgradeBin, 0o755)
  let clock3 = 1_000
  const rt3 = makeRuntime(t, {
    config: { command: upgradeBin, idleSessionTtlMs: 150_000 },
    host: { monotonicNow: () => clock3 },
  })
  const turn3 = await collect(
    rt3.runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'TEARDOWN-UPGRADE',
      messages: [sys, user('u1', 'before upgrade')],
    }),
  )
  const proc3 = rt3.runtime.process
  const proc3Exited = new Promise((resolve) => proc3.onExit(resolve))
  const sid3 = rt3.runtime.conversations.get('TEARDOWN-UPGRADE').session.sessionId
  const db3 = join(rt3.home, 'agy', 'conversations', `${sid3}.db`)
  clock3 += 60_000
  rt3.runtime.sweep()
  clock3 += 60_000
  rt3.runtime.sweep()
  clock3 += 60_000
  rt3.runtime.sweep()
  await proc3Exited
  assert.equal(existsSync(db3), true)

  writeFileSync(upgradeBin, `${readFileSync(upgradeBin, 'utf8')}\n// upgraded\n`)
  await collect(
    rt3.runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'TEARDOWN-UPGRADE',
      messages: [
        sys,
        user('u1', 'before upgrade'),
        assistantFrom('a1', turn3),
        user('u2', 'after upgrade'),
      ],
    }),
  )
  assert.equal(
    rt3.mcps().some((entry) => entry.resumed === true),
    false,
  )
  assert.match(rt3.prompts()[1].text, /<pi_history>/)
})

test('unknown-session -32002 on session/set_config_option or session/prompt marks the conversation dirty for rebuild', async (t) => {
  const rt = makeRuntime(t)
  const turn1 = await collect(
    rt.runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'STALE-32002',
      messages: [sys, user('u1', 'first turn')],
    }),
  )
  const conv = rt.runtime.conversations.get('STALE-32002')
  const originalSid = conv.session.sessionId
  // Evict the session on the fake server side while the runtime still holds its id.
  await rt.runtime.process.closeSession(originalSid)
  await assert.rejects(
    collect(
      rt.runtime.stream({
        model: 'gemini-4-carbon',
        sessionId: 'STALE-32002',
        messages: [
          sys,
          user('u1', 'first turn'),
          assistantFrom('a1', turn1),
          user('u2', 'triggers set_config_option -32002'),
        ],
      }),
    ),
    (err) => err?.code === 'SERVER' && /not found/i.test(err.message),
  )
  assert.equal(conv.needsRebuild, true)

  // Next turn must rebuild cleanly via session/new + replayPrompt.
  const turn3 = await collect(
    rt.runtime.stream({
      model: 'gemini-4-carbon',
      sessionId: 'STALE-32002',
      messages: [
        sys,
        user('u1', 'first turn'),
        assistantFrom('a1', turn1),
        user('u2', 'recovered after set_config_option -32002'),
      ],
    }),
  )
  assert.notEqual(conv.session.sessionId, originalSid)
  assert.equal(conv.needsRebuild, false)
  assert.match(rt.prompts()[1].text, /<pi_history>/)

  // Same recovery path when session/prompt itself returns -32002 (same model, no set_config_option call).
  const secondSid = conv.session.sessionId
  await rt.runtime.process.closeSession(secondSid)
  await assert.rejects(
    collect(
      rt.runtime.stream({
        model: 'gemini-4-carbon',
        sessionId: 'STALE-32002',
        messages: [
          sys,
          user('u1', 'first turn'),
          assistantFrom('a1', turn1),
          user('u2', 'recovered after set_config_option -32002'),
          assistantFrom('a2', turn3),
          user('u3', 'triggers prompt -32002'),
        ],
      }),
    ),
    (err) => err?.code === 'SERVER' && /not found/i.test(err.message),
  )
  assert.equal(conv.needsRebuild, true)

  await collect(
    rt.runtime.stream({
      model: 'gemini-4-carbon',
      sessionId: 'STALE-32002',
      messages: [
        sys,
        user('u1', 'first turn'),
        assistantFrom('a1', turn1),
        user('u2', 'recovered after set_config_option -32002'),
        assistantFrom('a2', turn3),
        user('u3', 'recovered after prompt -32002'),
      ],
    }),
  )
  assert.notEqual(conv.session.sessionId, secondSid)
  assert.equal(conv.needsRebuild, false)
  assert.match(rt.prompts()[2].text, /<pi_history>/)
})

test('opening prompt over agy single-input limit sends instructions as prelude and keeps history and input whole', async (t) => {
  const { adapter, prompts } = makeRuntime(t)
  const bigSys = {
    ...sys,
    content: [{ type: 'text', text: `You are Pi.\n${'S'.repeat(160_000)}` }],
  }
  const chunks = await collect(
    adapter.stream({
      provider: 'antigravity',
      model: 'gemini-4-argon',
      sessionId: 'S-OPEN-LIMIT',
      messages: [
        bigSys,
        user('u0', 'earlier question'),
        assistant('a0', [{ type: 'text', text: 'earlier answer' }]),
        user('u1', `${'A'.repeat(40_000)} FINAL-QUESTION`),
      ],
    }),
  )
  assert.equal(finishOf(chunks).reason.kind, 'stop')
  const sent = prompts()
  assert.equal(sent.length, 2, 'instructions and live input go in two prompts')
  assert.equal(sent[0].session, sent[1].session)
  assert.ok(Buffer.byteLength(sent[0].text, 'utf8') <= 192_000)
  assert.ok(Buffer.byteLength(sent[1].text, 'utf8') <= 192_000)
  assert.match(sent[0].text, /<system_instructions>/)
  assert.doesNotMatch(sent[0].text, /FINAL-QUESTION/)
  assert.doesNotMatch(sent[1].text, /<system_instructions>/)
  assert.match(
    sent[1].text,
    /<pi_history>[\s\S]*earlier answer[\s\S]*<\/pi_history>/,
  )
  assert.match(sent[1].text, /FINAL-QUESTION$/)
  assert.match(
    textOf(chunks),
    /FINAL-QUESTION$/,
    'only the live turn streams to Pi',
  )
})

test('openingPrompts splits multi-chunk instructions into preludes and skips preludes when history-free opening fits 184 KB', () => {
  const tools = Array.from({ length: 30 }, (_, i) => ({
    name: `tool_${i}`,
    description: `line\n${'d'.repeat(2_000)}`,
    inputSchema: { type: 'object' },
  }))
  const prompts = openingPrompts(
    [user('h1', 'earlier question')],
    [user('u1', `${'q'.repeat(40_000)} LIVE-INPUT`)],
    {
      system: `rules\n${'line of rules\n'.repeat(10_500)}`,
      supplementalTools: tools,
    },
  )
  assert.equal(prompts.length, 3)
  assert.ok(Buffer.byteLength(prompts[0][0].text, 'utf8') <= 192_000)
  assert.ok(Buffer.byteLength(prompts[1][0].text, 'utf8') <= 192_000)
  assert.ok(
    prompts[2].reduce((n, b) => n + Buffer.byteLength(b.text, 'utf8'), 0) <=
      192_000,
  )
  assert.match(
    prompts[0][0].text,
    /part 1 of 2\. .*More harness instructions follow/,
  )
  assert.match(
    prompts[1][0].text,
    /<\/harness_tool_instructions>[\s\S]*part 2 of 2\./,
  )
  const live = prompts[2].map((b) => b.text).join('')
  assert.match(live, /<pi_history>[\s\S]*earlier question/)
  assert.match(live, /LIVE-INPUT$/)

  // Without history, 20 KB system + 145 KB input (165 KB <= 184 KB) stays a single prompt.
  const single = openingPrompts([], [user('u1', 'x'.repeat(145_000))], {
    system: 's'.repeat(20_000),
  })
  assert.equal(single.length, 1)
})

test('prelude failure or hidden SQLite error surfaces immediately and marks the session dirty for rebuild', async (t) => {
  const rt = makeRuntime(t)
  const quotaSys = {
    ...sys,
    content: [
      {
        type: 'text',
        text: `STEP 17 {"reason":"QUOTA_EXHAUSTED","details":"quota exhausted"}\n${'S'.repeat(160_000)}`,
      },
    ],
  }
  await assert.rejects(
    collect(
      rt.runtime.stream({
        model: 'gemini-4-argon',
        sessionId: 'PRELUDE-ERR',
        messages: [quotaSys, user('u1', `${'A'.repeat(40_000)} after prelude`)],
      }),
    ),
    (err) => err?.code === 'QUOTA',
  )
  const conv = rt.runtime.conversations.get('PRELUDE-ERR')
  assert.equal(conv.needsRebuild, true)
  const firstSid = conv.session.sessionId

  // Next turn rebuilds into a fresh session instead of reusing the failed prelude session.
  const okChunks = await collect(
    rt.runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'PRELUDE-ERR',
      messages: [sys, user('u1', 'recovered turn')],
    }),
  )
  assert.equal(finishOf(okChunks).reason.kind, 'stop')
  assert.notEqual(conv.session.sessionId, firstSid)
  assert.equal(conv.needsRebuild, false)
})

test('stream arriving during idle sweep waits for session/close before sending session/resume', async (t) => {
  let clock = 1_000
  const closeEntered = deferred()
  const closeGate = deferred()
  const rpcOrder = []
  const configOptions = [
    {
      id: 'model',
      options: [{ value: 'gemini-4-argon', name: 'Gemini 4 Argon' }],
    },
    { id: 'thought_level', options: [{ value: 'high' }] },
  ]
  const availableModels = [{ modelId: 'gemini-4-argon-high' }]
  const { runtime } = makeRuntime(t, {
    config: { idleSessionTtlMs: 150_000 },
    host: {
      monotonicNow: () => clock,
      spawnAcp: () => {
        const stdout = new PassThrough()
        const exited = Promise.withResolvers()
        const handlers = {
          initialize: async () => ({
            protocolVersion: 1,
            agentInfo: { name: 'Fake ACP', version: '1.5.23' },
            agentCapabilities: { promptCapabilities: { image: true } },
          }),
          'session/new': async () => {
            rpcOrder.push('session/new')
            return {
              sessionId: 's-race',
              configOptions,
              models: { availableModels },
            }
          },
          'session/set_config_option': async () => ({ configOptions }),
          'session/prompt': async (params) => {
            rpcOrder.push('session/prompt')
            stdout.write(
              `${JSON.stringify({
                jsonrpc: '2.0',
                method: 'session/update',
                params: {
                  sessionId: params.sessionId,
                  update: {
                    sessionUpdate: 'agent_message_chunk',
                    content: { type: 'text', text: 'ok' },
                  },
                },
              })}\n`,
            )
            return { stopReason: 'end_turn' }
          },
          'session/close': async () => {
            rpcOrder.push('session/close:start')
            closeEntered.resolve()
            await closeGate.promise
            rpcOrder.push('session/close:end')
            return {}
          },
          'session/resume': async (params) => {
            rpcOrder.push('session/resume')
            return {
              sessionId: params.sessionId,
              configOptions,
              models: { availableModels },
            }
          },
        }
        return {
          stdout,
          exited: exited.promise,
          stderrTail: () => '',
          terminate: () => exited.resolve({ code: 0, signal: null }),
          stdin: new Writable({
            write(data, _encoding, done) {
              const req = JSON.parse(data)
              void handlers[req.method](req.params).then((result) => {
                stdout.write(
                  `${JSON.stringify({ jsonrpc: '2.0', id: req.id, result })}\n`,
                )
              })
              done()
            },
          }),
        }
      },
    },
  })

  const turn1 = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'RACE-CLOSE-RESUME',
      messages: [sys, user('u1', 'first')],
    }),
  )
  clock += 60_000
  await runtime.sweep()
  clock += 60_000
  await runtime.sweep()
  clock += 60_000
  const sweeping = runtime.sweep()
  await closeEntered.promise

  const resuming = collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'RACE-CLOSE-RESUME',
      messages: [
        sys,
        user('u1', 'first'),
        assistantFrom('a1', turn1),
        user('u2', 'second'),
      ],
    }),
  )
  await Promise.resolve()
  assert.deepEqual(rpcOrder, [
    'session/new',
    'session/prompt',
    'session/close:start',
  ])

  closeGate.resolve()
  const [, turn2] = await Promise.all([sweeping, resuming])
  assert.equal(finishOf(turn2).reason.kind, 'stop')
  assert.deepEqual(rpcOrder, [
    'session/new',
    'session/prompt',
    'session/close:start',
    'session/close:end',
    'session/resume',
    'session/prompt',
  ])
})

test('asynchronously failed parked turn immediately ends liveness for status, permissions, calls, park, and dropTurn', async (t) => {
  const { runtime, rpcFrames } = makeRuntime(t)
  const parked = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'ASYNC-FAIL-PARKED',
      tools: [bash],
      messages: [sys, user('u1', 'CALL bash {"command":"long"}')],
    }),
  )
  assert.equal(finishOf(parked).reason.kind, 'tool-calls')
  const conv = runtime.conversations.get('ASYNC-FAIL-PARKED')
  const turn = conv.turn
  assert.equal(turn.isActive, true)
  assert.equal(runtime.status().activeTurns, 1)

  turn.fail(new Error('upstream stream failed asynchronously'))
  assert.equal(turn.isEnded, true)
  assert.equal(turn.isActive, false)
  assert.equal(turn.cancellation.signal.aborted, false)
  assert.equal(runtime.status().activeTurns, 0)

  const permOutcome = runtime.answerPermission(conv, {
    sessionId: conv.session.sessionId,
    toolCall: {
      toolCallId: 'late-tc',
      mcpServerName: 'pi',
      mcpToolName: 'bash',
    },
    options: [
      { optionId: 'allow', name: 'Allow', kind: 'allow_once' },
      { optionId: 'reject', name: 'Reject', kind: 'reject_once' },
    ],
  })
  assert.deepEqual(permOutcome, { outcome: 'selected', optionId: 'reject' })

  const lateCall = await runtime.callTool({
    tenantKey: conv.session.tenantKey,
    name: 'bash',
    arguments: { command: 'echo late' },
    signal: new AbortController().signal,
  })
  assert.equal(lateCall.isError, true)
  assert.match(lateCall.content[0].text, /No harness turn/)

  const callsBeforePark = turn.calls.size
  const eventsBeforePark = turn.events.size
  const rejectedPark = turn.park('bash', { command: 'nope' })
  assert.equal(turn.calls.size, callsBeforePark)
  assert.equal(turn.events.size, eventsBeforePark)
  assert.equal((await rejectedPark.result.promise).isError, true)

  runtime.dropTurn(conv, 'cleanup after failure')
  await Promise.resolve()
  assert.deepEqual(
    rpcFrames.filter((m) => m.method === 'session/cancel'),
    [],
  )
  assert.equal(conv.turn, undefined)

  // Normal completion uses complete() without aborting cancellation.
  const okTurn = new AcpTurn('normal-complete')
  okTurn.onUpdate({
    sessionUpdate: 'agent_message_chunk',
    content: { type: 'text', text: 'hello' },
  })
  okTurn.events.push({ kind: 'done', result: { stopReason: 'end_turn' } })
  const okChunks = await collect(
    pumpStep(
      okTurn,
      {
        parkSettleMs: 0,
        maxContinuations: 0,
        continuePrompt: async () => ({ stopReason: 'end_turn' }),
        cancel: () => {},
      },
      undefined,
    ),
  )
  assert.equal(finishOf(okChunks).reason.kind, 'stop')
  assert.equal(okTurn.isEnded, true)
  assert.equal(okTurn.cancellation.signal.aborted, false)
})

test('openingPrompts avoids history starvation when remaining history budget <= 1024 bytes, and resumed sessions prelude-split oversized supplementalTools', async (t) => {
  // Preamble + input leaves <= 1024 bytes of history budget -> move preamble into prelude.
  const promptsStarved = openingPrompts(
    [user('h1', 'important earlier context')],
    [user('u1', 'latest question')],
    {
      system: 'S'.repeat(159_200),
    },
  )
  assert.equal(promptsStarved.length, 2)
  assert.match(promptsStarved[0][0].text, /<system_instructions>/)
  const livePrompt = promptsStarved[1].map((b) => b.text).join('')
  assert.match(
    livePrompt,
    /<pi_history>[\s\S]*important earlier context[\s\S]*<\/pi_history>/,
  )
  assert.match(livePrompt, /latest question/)

  // Resumed session with oversized compacted supplementalTools splits tool instructions into prelude(s).
  let clock = 1_000
  const { runtime, prompts } = makeRuntime(t, {
    config: { idleSessionTtlMs: 150_000 },
    host: { monotonicNow: () => clock },
  })
  const bigTools = Array.from({ length: 45 }, (_, i) => ({
    name: `big_tool_${i}`,
    description: `Detailed docs for tool ${i}\n${'D'.repeat(4_500)}`,
    parameters: {
      type: 'object',
      properties: { arg: { type: 'string' } },
    },
  }))
  const turn1 = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'RESUME-BIG-TOOLS',
      tools: bigTools,
      messages: [sys, user('u1', 'first turn')],
    }),
  )
  const proc1 = runtime.process
  const proc1Exited = new Promise((resolve) => proc1.onExit(resolve))
  const beforeCount = prompts().length
  clock += 60_000
  await runtime.sweep()
  clock += 60_000
  await runtime.sweep()
  clock += 60_000
  await runtime.sweep()
  await proc1Exited

  const turn2 = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'RESUME-BIG-TOOLS',
      tools: bigTools,
      messages: [
        sys,
        user('u1', 'first turn'),
        assistantFrom('a1', turn1),
        user('u2', 'second turn after resume'),
      ],
    }),
  )
  assert.equal(finishOf(turn2).reason.kind, 'stop')
  const resumePrompts = prompts().slice(beforeCount)
  assert.ok(resumePrompts.length >= 2)
  assert.ok(
    resumePrompts.every((p) => Buffer.byteLength(p.text, 'utf8') <= 192_000),
  )
  assert.match(resumePrompts[0].text, /<harness_tool_instructions>/)
  assert.equal(resumePrompts.at(-1).text, 'second turn after resume')
})

test('retry notice filter holds chunked API errors, avoids double-counting split footers, and strips leading notices before trailing text', async () => {
  assert.equal(classifyAgentRetryNotice('⚠ API error '), 'hold')
  assert.equal(classifyAgentRetryNotice('⚠ API error (attempt 1'), 'hold')
  assert.equal(
    classifyAgentRetryNotice('⚠ API error (attempt 1): EOF'),
    'drop',
  )
  assert.equal(
    classifyAgentRetryNotice(
      'There was a problem communicating.\nRetries remaining: 2\nActual answer',
    ),
    'emit',
  )

  const pumpHost = {
    parkSettleMs: 0,
    maxContinuations: 0,
    continuePrompt: async () => ({ stopReason: 'end_turn' }),
    cancel: () => {},
  }

  // 1. Chunked ⚠ API error is held then dropped cleanly with count 1.
  const apiTurn = new AcpTurn('chunked-api-err')
  apiTurn.onUpdate({
    sessionUpdate: 'agent_message_chunk',
    content: { type: 'text', text: '⚠ API error ' },
  })
  apiTurn.onUpdate({
    sessionUpdate: 'agent_message_chunk',
    content: { type: 'text', text: '(attempt 1): request failed: EOF' },
  })
  apiTurn.onUpdate({
    sessionUpdate: 'agent_message_chunk',
    content: { type: 'text', text: 'Recovered answer' },
  })
  apiTurn.events.push({ kind: 'done', result: { stopReason: 'end_turn' } })
  const apiChunks = await collect(pumpStep(apiTurn, pumpHost, undefined))
  assert.equal(textOf(apiChunks), 'Recovered answer')
  assert.equal(apiTurn.retryNotices, 1)

  // 2. Exact notice body + separate Retries remaining: N chunk counts once (no double count).
  const splitFooterTurn = new AcpTurn('split-footer')
  splitFooterTurn.onUpdate({
    sessionUpdate: 'agent_message_chunk',
    content: {
      type: 'text',
      text: 'Please keep your reasoning and response shorter.\n',
    },
  })
  splitFooterTurn.onUpdate({
    sessionUpdate: 'agent_message_chunk',
    content: { type: 'text', text: 'Retries remaining: 2\n' },
  })
  splitFooterTurn.onUpdate({
    sessionUpdate: 'agent_message_chunk',
    content: { type: 'text', text: 'Short reply' },
  })
  splitFooterTurn.events.push({ kind: 'done', result: { stopReason: 'end_turn' } })
  const splitFooterChunks = await collect(
    pumpStep(splitFooterTurn, pumpHost, undefined),
  )
  assert.equal(textOf(splitFooterChunks), 'Short reply')
  assert.equal(splitFooterTurn.retryNotices, 1)

  // 3. Leading retry notice + trailing real text in the same chunk strips only the notice.
  const trailingTextTurn = new AcpTurn('trailing-text')
  trailingTextTurn.onUpdate({
    sessionUpdate: 'agent_message_chunk',
    content: {
      type: 'text',
      text: 'There was a problem communicating with backend.\nRetries remaining: 2\nReal model answer',
    },
  })
  trailingTextTurn.events.push({ kind: 'done', result: { stopReason: 'end_turn' } })
  const trailingChunks = await collect(
    pumpStep(trailingTextTurn, pumpHost, undefined),
  )
  assert.equal(textOf(trailingChunks), 'Real model answer')
  assert.equal(trailingTextTurn.retryNotices, 1)
})
