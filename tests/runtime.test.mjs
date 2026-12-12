// End-to-end runtime tests against the scripted local fake ACP agent.
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { spawn } from 'node:child_process'
import {
  existsSync,
  mkdirSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  rmSync,
  statSync,
  symlinkSync,
  utimesSync,
  writeFileSync,
} from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { DatabaseSync } from 'node:sqlite'
import {
  isContextOverflow,
  isRetryableAssistantError,
} from '@earendil-works/pi-ai'
import { AcpProcess } from '../src/acp-process.ts'
import { CONTEXT_WINDOW_1M, DEFAULT_CONFIG } from '../src/config.ts'
import { EMPTY_INPUT_CONTINUATION } from '../src/history.ts'
import { JsonRpcRemoteError } from '../src/jsonrpc.ts'
import { CALL_TOOL_NAME, consumeToolDelta, toBridgeTools } from '../src/mcp-bridge.ts'
import { streamPi } from '../src/pi-stream.ts'
import { LlmError } from '../src/protocol.ts'
import {
  AntigravityRuntime,
  mapError,
  parseSessionCheckpoint,
} from '../src/runtime.ts'
import {
  claimLiveSession,
  hasAnyLiveSessionOwner,
  MAX_TOOLS_SIDECAR_BYTES,
  pruneStaleSessionArtifacts,
  readSessionCursors,
  readSessionToolsSidecar,
  removeSessionArtifacts,
} from '../src/session-db.ts'
import { AcpTurn, pumpStep, settleSegment } from '../src/turn.ts'
import { digest } from '../src/util.ts'

const here = dirname(fileURLToPath(import.meta.url))
const fakeAgy = join(here, 'fake-agy.mjs')

function makeRuntime(t, overrides = {}) {
  const ownsHome = overrides.home === undefined
  const home = overrides.home ?? mkdtempSync(join(tmpdir(), 'pi-agy-rt-'))
  const runtime = new AntigravityRuntime({
    config: {
      ...DEFAULT_CONFIG,
      command: fakeAgy,
      home,
      requireDoorstop: false,
      parkSettleMs: 30,
      keepAliveMs: 500,
      ...overrides.config,
    },
    spawnAcp: (argv, cwd) => {
      const child = spawn(process.execPath, [argv[0], ...argv.slice(1)], {
        cwd,
        env: { ...process.env, ...overrides.env },
        stdio: ['pipe', 'pipe', 'pipe'],
      })
      let stderr = ''
      child.stderr.on('data', (d) => {
        stderr += d
      })
      return {
        stdin: child.stdin,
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
      stdout: argv.includes('--version') ? '1.5.29\n' : '{}',
      stderr: '',
    }),
    log: { info: () => {}, warn: () => {} },
    onModelsChanged: () => {},
    ...(overrides.monotonicNow ? { monotonicNow: overrides.monotonicNow } : {}),
  })
  if (ownsHome) {
    t.after(async () => {
      await runtime.dispose()
      rmSync(home, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 })
    })
  }
  return { runtime, home }
}

async function collect(iter) {
  const chunks = []
  for await (const chunk of iter) chunks.push(chunk)
  return chunks
}

test('warmup discovers models, efforts, tier and caches catalog.json', async (t) => {
  const { runtime } = makeRuntime(t)
  assert.equal(runtime.catalog.list().length, 0)
  await runtime.warmup()
  assert.ok(runtime.catalog.list().length > 0)
  assert.equal(runtime.status().contextWindow, CONTEXT_WINDOW_1M)
  assert.equal(runtime.status().liveSessions, 0)
})

test('stream handles multi-turn conversation, dynamic tool delta, and resetConversations', async (t) => {
  const { runtime } = makeRuntime(t)
  const toolA = {
    name: 'read_file',
    description: 'Read a file from disk.',
    parameters: { type: 'object', properties: { path: { type: 'string' } } },
  }
  const chunks1 = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-MULTI',
      system: 'You are Pi.',
      messages: [
        { id: 'u1', role: 'user', content: [{ type: 'text', text: 'hello' }] },
      ],
      tools: [toolA],
    }),
  )
  assert.ok(chunks1.some((c) => c.type === 'text-delta'))
  assert.equal(chunks1.at(-1)?.type, 'finish')
  assert.equal(chunks1.at(-1)?.reason.kind, 'stop')

  // Second turn on same session reuses live session
  const chunks2 = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-MULTI',
      system: 'You are Pi.',
      messages: [
        { id: 'u1', role: 'user', content: [{ type: 'text', text: 'hello' }] },
        {
          id: 'a1',
          role: 'assistant',
          source: { kind: 'model', provider: 'antigravity-acp' },
          content: [{ type: 'text', text: 'ok' }],
        },
        { id: 'u2', role: 'user', content: [{ type: 'text', text: 'next' }] },
      ],
      tools: [toolA],
    }),
  )
  assert.equal(chunks2.at(-1)?.reason.kind, 'stop')
  assert.equal(runtime.status().liveSessions, 1)

  await runtime.resetConversations()
  assert.equal(runtime.status().liveSessions, 0)
})

test('consumeToolDelta tracks added, updated, restored, and disabled tools cleanly', () => {
  const tool1 = toBridgeTools([
    { name: 'alpha', description: 'v1', parameters: { type: 'object' } },
  ])[0]
  const tool1v2 = toBridgeTools([
    { name: 'alpha', description: 'v2', parameters: { type: 'object' } },
  ])[0]
  const tool2 = toBridgeTools([
    { name: 'beta', description: 'new', parameters: { type: 'object' } },
  ])[0]

  const state = {
    advertisedToolDigests: new Map([[tool1.name, digest(tool1)]]),
    knownTools: new Map([[tool1.name, digest(tool1)]]),
  }

  // Unchanged -> empty
  assert.equal(consumeToolDelta(state, [tool1]), '')

  // Add beta + update alpha -> routed through pi_call_tool
  const delta1 = consumeToolDelta(state, [tool1v2, tool2])
  assert.ok(delta1.includes(CALL_TOOL_NAME))
  assert.ok(delta1.includes('beta'))
  assert.ok(delta1.includes('tool updated'))

  // Restore alpha + disable beta
  const delta2 = consumeToolDelta(state, [tool1])
  assert.ok(delta2.includes('tool restored'))
  assert.ok(delta2.includes('tool disabled: beta'))
})

test('capacity enforcement evicts oldest idle session when maxLiveSessions is reached', async (t) => {
  const { runtime } = makeRuntime(t, { config: { maxLiveSessions: 1 } })
  await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'CAP-1',
      messages: [
        { id: 'u1', role: 'user', content: [{ type: 'text', text: 'one' }] },
      ],
    }),
  )
  assert.equal(runtime.status().liveSessions, 1)

  await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'CAP-2',
      messages: [
        { id: 'u2', role: 'user', content: [{ type: 'text', text: 'two' }] },
      ],
    }),
  )
  assert.equal(runtime.status().liveSessions, 1)
})

test('incremental turn skips own assistant messages instead of replaying them as transcript', async (t) => {
  const logFile = join(mkdtempSync(join(tmpdir(), 'pi-agy-log-')), 'prompts.jsonl')
  t.after(() => rmSync(dirname(logFile), { recursive: true, force: true }))
  const { runtime } = makeRuntime(t, { env: { FAKE_AGY_LOG: logFile } })

  await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-DELTA',
      system: 'You are Pi.',
      messages: [
        { id: 'u1', role: 'user', content: [{ type: 'text', text: 'first' }] },
      ],
    }),
  )
  await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-DELTA',
      system: 'You are Pi.',
      messages: [
        { id: 'u1', role: 'user', content: [{ type: 'text', text: 'first' }] },
        {
          id: 'a1',
          role: 'assistant',
          source: { kind: 'model', provider: 'antigravity-acp' },
          content: [{ type: 'text', text: 'OWN_ASSISTANT_REPLY' }],
        },
        { id: 'u2', role: 'user', content: [{ type: 'text', text: 'second' }] },
      ],
    }),
  )

  const entries = readFileSync(logFile, 'utf8')
    .trim()
    .split('\n')
    .map((line) => JSON.parse(line))
  assert.equal(entries.length, 2)
  assert.equal(entries[1].session, entries[0].session)
  assert.equal(entries[1].text, 'second')
  assert.ok(!entries[1].text.includes('OWN_ASSISTANT_REPLY'))
  assert.ok(!entries[1].text.includes('<assistant>'))
})

test('a failed ownership write closes a new session before any prompt', async (t) => {
  const { runtime, home } = makeRuntime(t)
  const create = AcpProcess.prototype.newSession
  t.mock.method(AcpProcess.prototype, 'newSession', async function (...args) {
    const result = await create.apply(this, args)
    mkdirSync(join(home, 'live', `${result.sessionId}.${process.pid}.${runtime.instanceId}`), { recursive: true })
    return result
  })
  const close = t.mock.method(AcpProcess.prototype, 'closeSession')
  const prompt = t.mock.method(AcpProcess.prototype, 'prompt')
  await assert.rejects(collect(runtime.stream({
    model: 'gemini-4-argon',
    sessionId: 'blocked',
    messages: [{ id: 'u1', role: 'user', content: [{ type: 'text', text: 'hello' }] }],
  })), /Could not claim session/)
  assert.equal(close.mock.callCount(), 1)
  assert.equal(prompt.mock.callCount(), 0)
  assert.equal(runtime.claimedByProc.size, 0)
})

test('a duplicate new session cannot close a pending resume on the same worker', async (t) => {
  const { runtime, home } = makeRuntime(t)
  const pending = Promise.withResolvers()
  const proc = {
    hasExited: false,
    closeSession: t.mock.fn(async () => true),
    stop: t.mock.fn(() => pending.reject(new Error('stopped'))),
  }
  const resume = runtime.openClaimed(proc, 'sid', 'resume', () => pending.promise)
  const stopped = assert.rejects(resume, /stopped/)
  await assert.rejects(runtime.claimCreatedSession(proc, process.platform === 'win32' ? 'SID' : 'sid'), /Could not claim/)
  assert.equal(proc.closeSession.mock.callCount(), 0)
  assert.equal(proc.stop.mock.callCount(), 1)
  await stopped
  assert.equal(hasAnyLiveSessionOwner(home, 'sid'), true)
  proc.hasExited = true
  runtime.releaseClaimedForProc(proc)
  assert.equal(hasAnyLiveSessionOwner(home, 'sid'), false)
})

test('an uncertain resume stays protected until exit and late release cannot clear a successor', async (t) => {
  const { runtime, home } = makeRuntime(t)
  const old = { hasExited: false }
  const next = { hasExited: false }
  await assert.rejects(runtime.openClaimed(old, 'sid', 'resume', async () => {
    throw new Error('timeout')
  }), /timeout/)
  assert.equal(hasAnyLiveSessionOwner(home, 'sid'), true)
  assert.throws(() => runtime.claimSession(next, 'sid'), /Could not claim/)
  old.hasExited = true
  runtime.releaseClaimedForProc(old)
  runtime.claimSession(next, 'sid')
  runtime.releaseClaimedSession(old, 'sid')
  assert.equal(hasAnyLiveSessionOwner(home, 'sid'), true)
  runtime.releaseClaimedForProc(next)
  assert.equal(hasAnyLiveSessionOwner(home, 'sid'), false)
})

test('invalid session replies stop the worker before binding a listener', async () => {
  for (const [method, result] of [
    ['newSession', null],
    ['resumeSession', null],
    ['forkSession', null],
    ['newSession', { sessionId: 'busy' }],
    ['forkSession', { sessionId: 'busy' }],
    ['resumeSession', { sessionId: 'other' }],
  ]) {
    const proc = Object.create(AcpProcess.prototype)
    const owner = {}
    proc.listeners = new Map([['busy', owner]])
    proc.peer = { isClosed: false }
    proc.link = () => ({ request: async () => result })
    proc.stop = () => { proc.stopped = true }
    await assert.rejects(proc[method]({ sessionId: 'requested' }), /Invalid session ID/)
    assert.equal(proc.stopped, true)
    assert.equal(proc.listeners.get('busy'), owner)
  }
})

function checkExclusiveOpen(t, home, method) {
  const open = AcpProcess.prototype[method]
  const observations = []
  t.mock.method(AcpProcess.prototype, method, function (params, ...args) {
    const sid = params.sessionId
    const db = join(home, 'agy', 'conversations', `${sid}.db`)
    const blocked = !claimLiveSession(home, sid, 'bbbbbbbbbbbbbbbb')
    removeSessionArtifacts(home, sid)
    observations.push({ blocked, preserved: existsSync(db) })
    return open.call(this, params, ...args)
  })
  return () => assert.deepEqual(observations, [{ blocked: true, preserved: true }])
}

test('idle-swept session resumes via session/resume without replaying history', async (t) => {
  const logFile = join(mkdtempSync(join(tmpdir(), 'pi-agy-res-')), 'prompts.jsonl')
  t.after(() => rmSync(dirname(logFile), { recursive: true, force: true }))
  let now = 1_000
  const { runtime, home } = makeRuntime(t, {
    config: { idleSessionTtlMs: 1_000 },
    env: { FAKE_AGY_LOG: logFile },
    monotonicNow: () => now,
  })
  const verifyResume = checkExclusiveOpen(t, home, 'resumeSession')

  await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-RESUME',
      system: 'You are Pi.',
      messages: [
        { id: 'u1', role: 'user', content: [{ type: 'text', text: 'before idle' }] },
      ],
    }),
  )
  assert.equal(runtime.status().liveSessions, 1)

  now += 2_000
  await runtime.sweep()
  assert.equal(runtime.status().liveSessions, 0)

  await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-RESUME',
      system: 'You are Pi.',
      messages: [
        { id: 'u1', role: 'user', content: [{ type: 'text', text: 'before idle' }] },
        {
          id: 'a1',
          role: 'assistant',
          source: { kind: 'model', provider: 'antigravity-acp' },
          content: [{ type: 'text', text: 'prior reply' }],
        },
        { id: 'u2', role: 'user', content: [{ type: 'text', text: 'after idle' }] },
      ],
    }),
  )
  assert.equal(runtime.status().liveSessions, 1)
  verifyResume()

  const entries = readFileSync(logFile, 'utf8')
    .trim()
    .split('\n')
    .map((line) => JSON.parse(line))
  assert.equal(entries.length, 2)
  assert.equal(entries[1].session, entries[0].session)
  assert.equal(entries[1].text, 'after idle')
  assert.ok(!entries[1].text.includes('<conversation_history>'))
})

test('failed turn rolls back knownIds so retrying the same prompt reuses the live session', async (t) => {
  const logFile = join(mkdtempSync(join(tmpdir(), 'pi-agy-retry-')), 'prompts.jsonl')
  t.after(() => rmSync(dirname(logFile), { recursive: true, force: true }))
  const { runtime } = makeRuntime(t, { env: { FAKE_AGY_LOG: logFile } })

  await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-RETRY',
      system: 'You are Pi.',
      messages: [
        { id: 'u1', role: 'user', content: [{ type: 'text', text: 'turn 1' }] },
      ],
    }),
  )

  // Turn 2 fails with a transient RPC error; runtime must roll back knownIds.
  await assert.rejects(
    () =>
      collect(
        runtime.stream({
          model: 'gemini-4-argon',
          sessionId: 'S-RETRY',
          system: 'You are Pi.',
          messages: [
            { id: 'u1', role: 'user', content: [{ type: 'text', text: 'turn 1' }] },
            {
              id: 'a1',
              role: 'assistant',
              source: { kind: 'model', provider: 'antigravity-acp' },
              content: [{ type: 'text', text: 'reply 1' }],
            },
            { id: 'u2', role: 'user', content: [{ type: 'text', text: 'PROMPT_ERR' }] },
          ],
        }),
      ),
    /./,
  )

  // Retrying turn 2 with the same message id reuses the exact same session without rebuild.
  await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-RETRY',
      system: 'You are Pi.',
      messages: [
        { id: 'u1', role: 'user', content: [{ type: 'text', text: 'turn 1' }] },
        {
          id: 'a1',
          role: 'assistant',
          source: { kind: 'model', provider: 'antigravity-acp' },
          content: [{ type: 'text', text: 'reply 1' }],
        },
        { id: 'u2', role: 'user', content: [{ type: 'text', text: 'turn 2 retried' }] },
      ],
    }),
  )

  const entries = readFileSync(logFile, 'utf8')
    .trim()
    .split('\n')
    .map((line) => JSON.parse(line))
  assert.equal(entries.length, 3)
  assert.equal(entries[2].session, entries[0].session)
  assert.equal(entries[2].text, 'turn 2 retried')
  assert.ok(!entries[2].text.includes('<conversation_history>'))
})

test('capacity eviction parks evicted session for session/resume and preserves frozen tool list', async (t) => {
  const logFile = join(mkdtempSync(join(tmpdir(), 'pi-agy-cap-')), 'prompts.jsonl')
  t.after(() => rmSync(dirname(logFile), { recursive: true, force: true }))
  const { runtime } = makeRuntime(t, {
    config: { maxLiveSessions: 1 },
    env: { FAKE_AGY_LOG: logFile },
  })
  const toolA = {
    name: 'read_file',
    description: 'Read a file.',
    parameters: { type: 'object' },
  }
  const toolB = {
    name: 'write_file',
    description: 'Write a file.',
    parameters: { type: 'object' },
  }

  await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'MAIN',
      system: 'You are Pi.',
      tools: [toolA],
      messages: [
        { id: 'u1', role: 'user', content: [{ type: 'text', text: 'main 1' }] },
      ],
    }),
  )

  // Subagent forces eviction of MAIN from live slots.
  await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'SUB',
      system: 'Subagent.',
      messages: [
        { id: 's1', role: 'user', content: [{ type: 'text', text: 'sub 1' }] },
      ],
    }),
  )

  // Returning to MAIN with an added tool resumes MAIN's session with frozen tools + tail delta.
  await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'MAIN',
      system: 'You are Pi.',
      tools: [toolA, toolB],
      messages: [
        { id: 'u1', role: 'user', content: [{ type: 'text', text: 'main 1' }] },
        {
          id: 'a1',
          role: 'assistant',
          source: { kind: 'model', provider: 'antigravity-acp' },
          content: [{ type: 'text', text: 'main reply 1' }],
        },
        { id: 'u2', role: 'user', content: [{ type: 'text', text: 'main 2' }] },
      ],
    }),
  )

  const entries = readFileSync(logFile, 'utf8')
    .trim()
    .split('\n')
    .map((line) => JSON.parse(line))
  assert.equal(entries.length, 3)
  assert.equal(entries[2].session, entries[0].session)
  assert.deepEqual(entries[2].tools, entries[0].tools)
  assert.ok(entries[2].text.includes('<harness_tool_update>'))
  assert.ok(entries[2].text.includes('write_file'))
  assert.ok(entries[2].text.includes('main 2'))
  assert.ok(!entries[2].text.includes('<conversation_history>'))
})

test('resetConversation isolates sibling sessions and preserves sibling prompt cache', async (t) => {
  const logFile = join(mkdtempSync(join(tmpdir(), 'pi-agy-iso-')), 'prompts.jsonl')
  t.after(() => rmSync(dirname(logFile), { recursive: true, force: true }))
  const { runtime } = makeRuntime(t, { env: { FAKE_AGY_LOG: logFile } })

  await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-MAIN',
      system: 'Main.',
      messages: [{ id: 'm1', role: 'user', content: [{ type: 'text', text: 'main 1' }] }],
    }),
  )
  await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-SUB',
      system: 'Sub.',
      messages: [{ id: 's1', role: 'user', content: [{ type: 'text', text: 'sub 1' }] }],
    }),
  )
  assert.equal(runtime.status().liveSessions, 2)

  // Resetting S-MAIN must NOT reset S-SUB.
  await runtime.resetConversation('S-MAIN')
  assert.equal(runtime.status().liveSessions, 1)

  await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-SUB',
      system: 'Sub.',
      messages: [
        { id: 's1', role: 'user', content: [{ type: 'text', text: 'sub 1' }] },
        {
          id: 'sa1',
          role: 'assistant',
          source: { kind: 'model', provider: 'antigravity-acp' },
          content: [{ type: 'text', text: 'sub reply 1' }],
        },
        { id: 's2', role: 'user', content: [{ type: 'text', text: 'sub 2' }] },
      ],
    }),
  )

  const entries = readFileSync(logFile, 'utf8')
    .trim()
    .split('\n')
    .map((line) => JSON.parse(line))
  assert.equal(entries.length, 3)
  assert.equal(entries[2].session, entries[1].session)
  assert.equal(entries[2].text, 'sub 2')
  assert.ok(!entries[2].text.includes('<conversation_history>'))
})

test('max_tokens continuation streams live continuation output without dropping chunks', async (t) => {
  const { runtime } = makeRuntime(t)
  const chunks = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-CONT',
      messages: [
        { id: 'u1', role: 'user', content: [{ type: 'text', text: 'MAXTOK hello' }] },
      ],
    }),
  )
  const text = chunks
    .filter((c) => c.type === 'text-delta')
    .map((c) => c.text)
    .join('')
  assert.equal(chunks.at(-1)?.type, 'finish')
  assert.equal(chunks.at(-1)?.reason.kind, 'stop')
  // Continuation segment must emit its own text rather than being dropped by terminal state.
  assert.ok(text.includes('Continue exactly where your previous output stopped') || text.length > 20)
})

test('failed turn rolls back knownTools so retrying delivers the tool delta on the same session', async (t) => {
  const logFile = join(mkdtempSync(join(tmpdir(), 'pi-agy-td-')), 'prompts.jsonl')
  t.after(() => rmSync(dirname(logFile), { recursive: true, force: true }))
  const { runtime } = makeRuntime(t, { env: { FAKE_AGY_LOG: logFile } })
  const toolA = { name: 'alpha', description: 'A', parameters: { type: 'object' } }
  const toolB = { name: 'beta', description: 'B', parameters: { type: 'object' } }

  await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-TD',
      system: 'Sys.',
      tools: [toolA],
      messages: [{ id: 'u1', role: 'user', content: [{ type: 'text', text: 'first' }] }],
    }),
  )

  await assert.rejects(
    () =>
      collect(
        runtime.stream({
          model: 'gemini-4-argon',
          sessionId: 'S-TD',
          system: 'Sys.',
          tools: [toolA, toolB],
          messages: [
            { id: 'u1', role: 'user', content: [{ type: 'text', text: 'first' }] },
            {
              id: 'a1',
              role: 'assistant',
              source: { kind: 'model', provider: 'antigravity-acp' },
              content: [{ type: 'text', text: 'r1' }],
            },
            { id: 'u2', role: 'user', content: [{ type: 'text', text: 'PROMPT_ERR' }] },
          ],
        }),
      ),
    /./,
  )

  await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-TD',
      system: 'Sys.',
      tools: [toolA, toolB],
      messages: [
        { id: 'u1', role: 'user', content: [{ type: 'text', text: 'first' }] },
        {
          id: 'a1',
          role: 'assistant',
          source: { kind: 'model', provider: 'antigravity-acp' },
          content: [{ type: 'text', text: 'r1' }],
        },
        { id: 'u2', role: 'user', content: [{ type: 'text', text: 'retried' }] },
      ],
    }),
  )

  const entries = readFileSync(logFile, 'utf8')
    .trim()
    .split('\n')
    .map((line) => JSON.parse(line))
  assert.equal(entries.length, 3)
  assert.equal(entries[2].session, entries[0].session)
  assert.ok(entries[2].text.includes('<harness_tool_update>'))
  assert.ok(entries[2].text.includes('beta'))
})

test('parked tool call with trailing user steering sends native session/prompt steer without polluting tool result', async (t) => {
  const logDir = mkdtempSync(join(tmpdir(), 'pi-agy-steer-log-'))
  const logFile = join(logDir, 'prompts.jsonl')
  t.after(() => rmSync(logDir, { recursive: true, force: true }))
  const { runtime } = makeRuntime(t, { env: { FAKE_AGY_LOG: logFile } })
  const tool = { name: 'bash', description: 'Run shell.', parameters: { type: 'object' } }

  const step1 = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-STEER',
      system: 'Sys.',
      tools: [tool],
      messages: [
        {
          id: 'u1',
          role: 'user',
          content: [{ type: 'text', text: 'USAGEUPD 42000\nCALL bash {"cmd":"ls"}' }],
        },
      ],
    }),
  )
  const step1Usage = step1.find((c) => c.type === 'usage')
  assert.equal(step1Usage?.usage.totalTokens, 42_000)
  const callBlock = step1.find((c) => c.type === 'block-end' && c.block.type === 'tool-call')
  assert.ok(callBlock)
  const callId = callBlock.block.id

  const step2 = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-STEER',
      system: 'Sys.',
      tools: [tool],
      messages: [
        {
          id: 'u1',
          role: 'user',
          content: [{ type: 'text', text: 'USAGEUPD 42000\nCALL bash {"cmd":"ls"}' }],
        },
        {
          id: 'a1',
          role: 'assistant',
          source: { kind: 'model', provider: 'antigravity-acp' },
          content: [{ type: 'tool-call', id: callId, name: 'bash', arguments: '{"cmd":"ls"}' }],
        },
        {
          id: 't1',
          role: 'tool',
          toolCallId: callId,
          content: [{ type: 'text', text: 'REAL_TOOL_OUTPUT' }],
        },
        {
          id: 'u2',
          role: 'user',
          content: [{ type: 'text', text: 'STEERING_NOTE' }],
        },
      ],
    }),
  )
  const text2 = step2
    .filter((c) => c.type === 'text-delta')
    .map((c) => c.text)
    .join('')
  assert.equal(step2.at(-1)?.reason.kind, 'stop')
  assert.equal(text2, 'RESULT(bash)=REAL_TOOL_OUTPUT | STEER=STEERING_NOTE')
  const entries = readFileSync(logFile, 'utf8')
    .trim()
    .split('\n')
    .map((l) => JSON.parse(l))
  assert.equal(entries.length, 2)
  assert.equal(entries[1].session, entries[0].session)
  assert.equal(entries[1].text, 'STEERING_NOTE')
  // Accumulated turn usage folds both the superseded initial prompt and the steer prompt.
  const step2Usage = step2.find((c) => c.type === 'usage')
  assert.equal(step2Usage?.usage.outputTokens, 65)
})

const BASH_TOOL = {
  name: 'bash',
  description: 'Run shell.',
  parameters: { type: 'object' },
}

function readJsonl(filePath) {
  if (!existsSync(filePath)) return []
  return readFileSync(filePath, 'utf8')
    .trim()
    .split('\n')
    .filter(Boolean)
    .map((line) => JSON.parse(line))
}

async function parkBashCall(runtime, sessionId) {
  const step1 = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId,
      system: 'Sys.',
      tools: [BASH_TOOL],
      messages: [
        { id: 'u1', role: 'user', content: [{ type: 'text', text: 'CALL bash {"cmd":"ls"}' }] },
      ],
    }),
  )
  return step1.find((c) => c.type === 'block-end' && c.block.type === 'tool-call').block.id
}

function steerDeliveryMessages(callId, steerText) {
  return [
    { id: 'u1', role: 'user', content: [{ type: 'text', text: 'CALL bash {"cmd":"ls"}' }] },
    {
      id: 'a1',
      role: 'assistant',
      source: { kind: 'model', provider: 'antigravity-acp' },
      content: [{ type: 'tool-call', id: callId, name: 'bash', arguments: '{"cmd":"ls"}' }],
    },
    {
      id: 't1',
      role: 'tool',
      toolCallId: callId,
      content: [{ type: 'text', text: 'REAL_TOOL_OUTPUT' }],
    },
    { id: 'u2', role: 'user', content: [{ type: 'text', text: steerText }] },
  ]
}

async function waitForEvent(eventFile, marker, timeoutMs = 2_000) {
  const deadline = Date.now() + timeoutMs
  while (Date.now() < deadline) {
    if (existsSync(eventFile) && readFileSync(eventFile, 'utf8').includes(marker)) {
      await new Promise((r) => setTimeout(r, 100))
      return true
    }
    await new Promise((r) => setTimeout(r, 50))
  }
  return false
}

test('failed mid-turn steer cancels the prior prompt, fails cleanly, and rebuilds on the next turn', async (t) => {
  const logDir = mkdtempSync(join(tmpdir(), 'pi-agy-steer-err-'))
  const logFile = join(logDir, 'prompts.jsonl')
  const cancelFile = join(logDir, 'cancels.log')
  const eventFile = join(logDir, 'events.jsonl')
  t.after(() => rmSync(logDir, { recursive: true, force: true }))
  const { runtime } = makeRuntime(t, {
    env: {
      FAKE_AGY_LOG: logFile,
      FAKE_AGY_CANCEL_LOG: cancelFile,
      FAKE_AGY_EVENT_LOG: eventFile,
    },
  })

  const callId = await parkBashCall(runtime, 'S-STEER-ERR')

  await assert.rejects(
    () =>
      collect(
        runtime.stream({
          model: 'gemini-4-argon',
          sessionId: 'S-STEER-ERR',
          system: 'Sys.',
          tools: [BASH_TOOL],
          messages: steerDeliveryMessages(callId, 'STEER_ERR'),
        }),
      ),
    (err) => err?.code === 'PROVIDER_ERROR',
  )

  assert.equal(
    readJsonl(eventFile).some(
      (e) => e.event === 'mcp_result' && e.text === 'REAL_TOOL_OUTPUT',
    ),
    false,
  )

  const recovered = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-STEER-ERR',
      system: 'Sys.',
      tools: [BASH_TOOL],
      messages: [
        { id: 'u1', role: 'user', content: [{ type: 'text', text: 'NEXT_TURN' }] },
      ],
    }),
  )
  assert.equal(recovered.at(-1)?.reason.kind, 'stop')
  const entries = readJsonl(logFile)
  assert.equal(entries.length, 3)
  assert.notEqual(entries[2].session, entries[0].session)
  const cancelled = readFileSync(cancelFile, 'utf8').trim().split('\n')
  assert.ok(cancelled.includes(entries[0].session))
})

test('delayed mid-turn steer within timeout acknowledges before releasing MCP tool results', async (t) => {
  const logDir = mkdtempSync(join(tmpdir(), 'pi-agy-steer-delay-ok-'))
  const eventFile = join(logDir, 'events.jsonl')
  t.after(() => rmSync(logDir, { recursive: true, force: true }))
  const { runtime } = makeRuntime(t, { env: { FAKE_AGY_EVENT_LOG: eventFile } })

  const callId = await parkBashCall(runtime, 'S-STEER-DELAY-OK')
  const step2 = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-STEER-DELAY-OK',
      system: 'Sys.',
      tools: [BASH_TOOL],
      messages: steerDeliveryMessages(callId, 'STEER_DELAY 100'),
    }),
  )
  const text2 = step2
    .filter((c) => c.type === 'text-delta')
    .map((c) => c.text)
    .join('')
  assert.equal(step2.at(-1)?.reason.kind, 'stop')
  assert.equal(text2, 'RESULT(bash)=REAL_TOOL_OUTPUT | STEER=STEER_DELAY 100')
  assert.equal(step2.find((c) => c.type === 'usage')?.usage.outputTokens, 65)

  const events = readJsonl(eventFile)
  const ackIdx = events.findIndex((e) => e.event === 'steer_ack')
  const mcpIdx = events.findIndex(
    (e) => e.event === 'mcp_result' && e.text === 'REAL_TOOL_OUTPUT',
  )
  assert.ok(ackIdx >= 0 && mcpIdx > ackIdx)
})

test('mid-turn steer timeout withholds MCP tool results, fails with TIMEOUT, and isolates late RPC responses', async (t) => {
  assert.equal(DEFAULT_CONFIG.steerAckTimeoutMs, 10_000)
  for (const variant of [
    { sessionId: 'S-STEER-TIMEOUT-32002', steerText: 'STEER_DELAY 800 STEER_LATE_32002' },
    { sessionId: 'S-STEER-TIMEOUT-RESULT', steerText: 'STEER_DELAY 800' },
  ]) {
    const logDir = mkdtempSync(join(tmpdir(), 'pi-agy-steer-timeout-'))
    const logFile = join(logDir, 'prompts.jsonl')
    const cancelFile = join(logDir, 'cancels.log')
    const eventFile = join(logDir, 'events.jsonl')
    t.after(() => rmSync(logDir, { recursive: true, force: true }))
    const { runtime } = makeRuntime(t, {
      config: { steerAckTimeoutMs: 500 },
      env: {
        FAKE_AGY_LOG: logFile,
        FAKE_AGY_CANCEL_LOG: cancelFile,
        FAKE_AGY_EVENT_LOG: eventFile,
      },
    })

    const callId = await parkBashCall(runtime, variant.sessionId)

    await assert.rejects(
      () =>
        collect(
          runtime.stream({
            model: 'gemini-4-argon',
            sessionId: variant.sessionId,
            system: 'Sys.',
            tools: [BASH_TOOL],
            messages: steerDeliveryMessages(callId, variant.steerText),
          }),
        ),
      (err) => err?.code === 'TIMEOUT' && /mid-turn steer timed out/i.test(err.message),
    )

    assert.equal(
      readJsonl(eventFile).some(
        (e) => e.event === 'mcp_result' && e.text === 'REAL_TOOL_OUTPUT',
      ),
      false,
    )

    const nextTurn = await collect(
      runtime.stream({
        model: 'gemini-4-argon',
        sessionId: variant.sessionId,
        system: 'Sys.',
        tools: [BASH_TOOL],
        messages: [
          { id: 'u-next', role: 'user', content: [{ type: 'text', text: 'NEXT_TURN' }] },
        ],
      }),
    )
    assert.equal(nextTurn.at(-1)?.reason.kind, 'stop')
    assert.equal(await waitForEvent(eventFile, '"steer_late"'), true)
    assert.equal(
      readJsonl(eventFile).some(
        (e) => e.event === 'mcp_result' && e.text === 'REAL_TOOL_OUTPUT',
      ),
      false,
    )

    // Follow-up must reuse the rebuilt session (late RPC must not poison needsRebuild).
    const followUp = await collect(
      runtime.stream({
        model: 'gemini-4-argon',
        sessionId: variant.sessionId,
        system: 'Sys.',
        tools: [BASH_TOOL],
        messages: [
          { id: 'u-next', role: 'user', content: [{ type: 'text', text: 'NEXT_TURN' }] },
          {
            id: 'a-next',
            role: 'assistant',
            source: { kind: 'model', provider: 'antigravity-acp' },
            content: [{ type: 'text', text: 'ok' }],
          },
          { id: 'u-follow', role: 'user', content: [{ type: 'text', text: 'FOLLOW_UP' }] },
        ],
      }),
    )
    assert.equal(followUp.at(-1)?.reason.kind, 'stop')

    const entries = readJsonl(logFile)
    assert.equal(entries.length, 4)
    assert.notEqual(entries[2].session, entries[0].session)
    assert.equal(entries[3].session, entries[2].session)
    const cancelled = readFileSync(cancelFile, 'utf8').trim().split('\n')
    assert.ok(cancelled.includes(entries[0].session))
  }
})

test('user abort while waiting for delayed mid-turn steer aborts cleanly without releasing MCP tool results', async (t) => {
  const logDir = mkdtempSync(join(tmpdir(), 'pi-agy-steer-abort-'))
  const logFile = join(logDir, 'prompts.jsonl')
  const cancelFile = join(logDir, 'cancels.log')
  const eventFile = join(logDir, 'events.jsonl')
  t.after(() => rmSync(logDir, { recursive: true, force: true }))
  const { runtime } = makeRuntime(t, {
    env: {
      FAKE_AGY_LOG: logFile,
      FAKE_AGY_CANCEL_LOG: cancelFile,
      FAKE_AGY_EVENT_LOG: eventFile,
    },
  })

  const callId = await parkBashCall(runtime, 'S-STEER-ABORT')

  const ac = new AbortController()
  const timer = setTimeout(() => ac.abort(), 150)
  let step2
  try {
    step2 = await collect(
      runtime.stream({
        model: 'gemini-4-argon',
        sessionId: 'S-STEER-ABORT',
        system: 'Sys.',
        tools: [BASH_TOOL],
        signal: ac.signal,
        messages: steerDeliveryMessages(callId, 'STEER_DELAY 600'),
      }),
    )
  } finally {
    clearTimeout(timer)
  }
  assert.equal(step2.at(-1)?.reason.kind, 'aborted')

  assert.equal(
    readJsonl(eventFile).some(
      (e) => e.event === 'mcp_result' && e.text === 'REAL_TOOL_OUTPUT',
    ),
    false,
  )

  const recovered = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-STEER-ABORT',
      system: 'Sys.',
      tools: [BASH_TOOL],
      messages: [
        { id: 'u-next', role: 'user', content: [{ type: 'text', text: 'NEXT_TURN' }] },
      ],
    }),
  )
  assert.equal(recovered.at(-1)?.reason.kind, 'stop')
  assert.equal(await waitForEvent(eventFile, '"steer_late"'), true)
  assert.equal(
    readJsonl(eventFile).some(
      (e) => e.event === 'mcp_result' && e.text === 'REAL_TOOL_OUTPUT',
    ),
    false,
  )

  const followUp = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-STEER-ABORT',
      system: 'Sys.',
      tools: [BASH_TOOL],
      messages: [
        { id: 'u-next', role: 'user', content: [{ type: 'text', text: 'NEXT_TURN' }] },
        {
          id: 'a-next',
          role: 'assistant',
          source: { kind: 'model', provider: 'antigravity-acp' },
          content: [{ type: 'text', text: 'ok' }],
        },
        { id: 'u-follow', role: 'user', content: [{ type: 'text', text: 'FOLLOW_UP' }] },
      ],
    }),
  )
  assert.equal(followUp.at(-1)?.reason.kind, 'stop')

  const entries = readJsonl(logFile)
  assert.equal(entries.length, 4)
  assert.notEqual(entries[2].session, entries[0].session)
  assert.equal(entries[3].session, entries[2].session)
  const cancelled = readFileSync(cancelFile, 'utf8').trim().split('\n')
  assert.ok(cancelled.includes(entries[0].session))
})

test('turnInactivityTimeoutMs aborts stalled prompts with TIMEOUT but pauses during parked tool execution', async (t) => {
  const { runtime } = makeRuntime(t, {
    config: { turnInactivityTimeoutMs: 120 },
  })
  // 1. Genuine stall (WAIT_CANCEL produces no output) -> TIMEOUT error
  await assert.rejects(
    () =>
      collect(
        runtime.stream({
          model: 'gemini-4-argon',
          sessionId: 'S-STALL',
          messages: [
            { id: 'u1', role: 'user', content: [{ type: 'text', text: 'WAIT_CANCEL' }] },
          ],
        }),
      ),
    (err) => err?.code === 'TIMEOUT' && /stalled/i.test(err.message),
  )

  // 2. Parked tool call: waiting 220ms (> 120ms inactivity timeout) while Pi runs the tool must NOT stall.
  const tool = { name: 'bash', description: 'Run.', parameters: { type: 'object' } }
  const step1 = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-PARK-LONG',
      tools: [tool],
      messages: [
        { id: 'u1', role: 'user', content: [{ type: 'text', text: 'CALL bash {"cmd":"sleep"}' }] },
      ],
    }),
  )
  const callBlock = step1.find((c) => c.type === 'block-end' && c.block.type === 'tool-call')
  assert.ok(callBlock)
  await new Promise((r) => setTimeout(r, 220))
  const step2 = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-PARK-LONG',
      tools: [tool],
      messages: [
        { id: 'u1', role: 'user', content: [{ type: 'text', text: 'CALL bash {"cmd":"sleep"}' }] },
        {
          id: 'a1',
          role: 'assistant',
          source: { kind: 'model', provider: 'antigravity-acp' },
          content: [{ type: 'tool-call', id: callBlock.block.id, name: 'bash', arguments: '{"cmd":"sleep"}' }],
        },
        {
          id: 't1',
          role: 'tool',
          toolCallId: callBlock.block.id,
          content: [{ type: 'text', text: 'DONE_AFTER_WAIT' }],
        },
      ],
    }),
  )
  assert.equal(step2.at(-1)?.reason.kind, 'stop')
  const text2 = step2
    .filter((c) => c.type === 'text-delta')
    .map((c) => c.text)
    .join('')
  assert.ok(text2.includes('DONE_AFTER_WAIT'))
})

test('reused session returning -32002 before output restores from checkpoint first and falls back to rebuild without checkpoint', async (t) => {
  const logFile = join(mkdtempSync(join(tmpdir(), 'pi-agy-32002-')), 'prompts.jsonl')
  t.after(() => rmSync(dirname(logFile), { recursive: true, force: true }))
  const { runtime } = makeRuntime(t, { env: { FAKE_AGY_LOG: logFile } })

  await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-STALE',
      system: 'Sys.',
      messages: [{ id: 'u1', role: 'user', content: [{ type: 'text', text: 'turn 1' }] }],
    }),
  )
  // Close the ACP session behind the runtime's back so the next prompt fails with -32002.
  const conv = runtime.conversations.get('S-STALE')
  const staleSid = conv.session.sessionId
  await conv.session.process.closeSession(staleSid)

  const chunks2 = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-STALE',
      system: 'Sys.',
      messages: [
        { id: 'u1', role: 'user', content: [{ type: 'text', text: 'turn 1' }] },
        {
          id: 'a1',
          role: 'assistant',
          source: { kind: 'model', provider: 'antigravity-acp' },
          content: [{ type: 'text', text: 'reply 1' }],
        },
        { id: 'u2', role: 'user', content: [{ type: 'text', text: 'turn 2 after drop' }] },
      ],
    }),
  )
  assert.equal(chunks2.at(-1)?.reason.kind, 'stop')
  const restoredSid = runtime.conversations.get('S-STALE')?.session?.sessionId
  assert.notEqual(restoredSid, staleSid)

  let entries = readFileSync(logFile, 'utf8')
    .trim()
    .split('\n')
    .map((line) => JSON.parse(line))
  let last = entries.at(-1)
  assert.equal(last.session, restoredSid)
  assert.ok(!last.text.includes('<conversation_history>'))
  assert.ok(last.text.includes('turn 2 after drop'))

  // Without a checkpoint, -32002 still falls back to openFreshSessionBlocks with <conversation_history>.
  conv.lastCleanCheckpoint = undefined
  await conv.session.process.closeSession(restoredSid)
  const chunks3 = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-STALE',
      system: 'Sys.',
      messages: [
        { id: 'u1', role: 'user', content: [{ type: 'text', text: 'turn 1' }] },
        {
          id: 'a1',
          role: 'assistant',
          source: { kind: 'model', provider: 'antigravity-acp' },
          content: [{ type: 'text', text: 'reply 1' }],
        },
        { id: 'u2', role: 'user', content: [{ type: 'text', text: 'turn 2 after drop' }] },
        {
          id: 'a2',
          role: 'assistant',
          source: { kind: 'model', provider: 'antigravity-acp' },
          content: [{ type: 'text', text: 'reply 2' }],
        },
        { id: 'u3', role: 'user', content: [{ type: 'text', text: 'turn 3 no checkpoint' }] },
      ],
    }),
  )
  assert.equal(chunks3.at(-1)?.reason.kind, 'stop')
  entries = readFileSync(logFile, 'utf8')
    .trim()
    .split('\n')
    .map((line) => JSON.parse(line))
  last = entries.at(-1)
  assert.ok(last.text.includes('<conversation_history>'))
  assert.ok(last.text.includes('turn 3 no checkpoint'))
})

test('stale session returning -32002 during model switch transparently rebuilds once', async (t) => {
  const { runtime } = makeRuntime(t)
  await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-STALE-MODEL',
      system: 'Sys.',
      messages: [{ id: 'u1', role: 'user', content: [{ type: 'text', text: 'turn 1' }] }],
    }),
  )
  const conv = runtime.conversations.get('S-STALE-MODEL')
  const staleSid = conv.session.sessionId
  await conv.session.process.closeSession(staleSid)

  // Switch model on the stale session so setConfigOption fails with -32002 before prompt.
  const chunks = await collect(
    runtime.stream({
      model: 'claude-4-sonnet',
      sessionId: 'S-STALE-MODEL',
      system: 'Sys.',
      messages: [
        { id: 'u1', role: 'user', content: [{ type: 'text', text: 'turn 1' }] },
        {
          id: 'a1',
          role: 'assistant',
          source: { kind: 'model', provider: 'antigravity-acp' },
          content: [{ type: 'text', text: 'reply 1' }],
        },
        { id: 'u2', role: 'user', content: [{ type: 'text', text: 'turn 2 switch model' }] },
      ],
    }),
  )
  assert.equal(chunks.at(-1)?.reason.kind, 'stop')
  assert.notEqual(runtime.conversations.get('S-STALE-MODEL')?.session?.sessionId, staleSid)
})

test('reformatting persisted own assistant text/reasoning keeps live session prefix without rebuild', async (t) => {
  const dir = mkdtempSync(join(tmpdir(), 'pi-agy-own-prefix-'))
  const logFile = join(dir, 'prompts.jsonl')
  t.after(() => rmSync(dir, { recursive: true, force: true }))
  const { runtime } = makeRuntime(t, { env: { FAKE_AGY_LOG: logFile } })

  // Turn 1
  await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-OWN-PREFIX',
      system: 'Sys.',
      messages: [{ id: 'u1', role: 'user', content: [{ type: 'text', text: 'turn 1' }] }],
    }),
  )
  const sid1 = runtime.conversations.get('S-OWN-PREFIX')?.session?.sessionId
  assert.ok(sid1)

  // Turn 2 records own assistant message a1 into knownIds
  await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-OWN-PREFIX',
      system: 'Sys.',
      messages: [
        { id: 'u1', role: 'user', content: [{ type: 'text', text: 'turn 1' }] },
        {
          id: 'a1-v1',
          role: 'assistant',
          source: { kind: 'model', provider: 'antigravity-acp' },
          content: [
            { type: 'reasoning', text: 'raw thought' },
            { type: 'text', text: 'reply 1' },
          ],
        },
        { id: 'u2', role: 'user', content: [{ type: 'text', text: 'turn 2' }] },
      ],
    }),
  )
  assert.equal(runtime.conversations.get('S-OWN-PREFIX')?.session?.sessionId, sid1)

  // Turn 3: upstream extension reformats a1's text/reasoning (new id/content), same tool-call skeleton
  await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-OWN-PREFIX',
      system: 'Sys.',
      messages: [
        { id: 'u1', role: 'user', content: [{ type: 'text', text: 'turn 1' }] },
        {
          id: 'a1-v2-reformatted',
          role: 'assistant',
          source: { kind: 'model', provider: 'antigravity-acp' },
          content: [{ type: 'text', text: '<think>raw thought</think>\n\nreply 1' }],
        },
        { id: 'u2', role: 'user', content: [{ type: 'text', text: 'turn 2' }] },
        {
          id: 'a2',
          role: 'assistant',
          source: { kind: 'model', provider: 'antigravity-acp' },
          content: [{ type: 'text', text: 'reply 2' }],
        },
        { id: 'u3', role: 'user', content: [{ type: 'text', text: 'turn 3' }] },
      ],
    }),
  )
  assert.equal(runtime.conversations.get('S-OWN-PREFIX')?.session?.sessionId, sid1)

  const entries = readFileSync(logFile, 'utf8')
    .trim()
    .split('\n')
    .map((line) => JSON.parse(line))
  assert.equal(entries.length, 3)
  assert.ok(!entries[2].text.includes('<conversation_history>'))

  // Changing a tool-call on a persisted own assistant turn still triggers a safe rebuild.
  await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-OWN-PREFIX',
      system: 'Sys.',
      messages: [
        { id: 'u1', role: 'user', content: [{ type: 'text', text: 'turn 1' }] },
        {
          id: 'a1-v3-tool',
          role: 'assistant',
          source: { kind: 'model', provider: 'antigravity-acp' },
          content: [
            { type: 'tool-call', id: 'c1', name: 'read', arguments: '{}' },
          ],
        },
        { id: 'u2', role: 'user', content: [{ type: 'text', text: 'turn 2' }] },
        {
          id: 'a2',
          role: 'assistant',
          source: { kind: 'model', provider: 'antigravity-acp' },
          content: [{ type: 'text', text: 'reply 2' }],
        },
        { id: 'u3', role: 'user', content: [{ type: 'text', text: 'turn 3' }] },
        {
          id: 'a3',
          role: 'assistant',
          source: { kind: 'model', provider: 'antigravity-acp' },
          content: [{ type: 'text', text: 'reply 3' }],
        },
        { id: 'u4', role: 'user', content: [{ type: 'text', text: 'turn 4' }] },
      ],
    }),
  )
  assert.notEqual(runtime.conversations.get('S-OWN-PREFIX')?.session?.sessionId, sid1)
})

test('user follow-up after a 503 hidden error (even with harness warning banner) reuses live session without rebuild', async (t) => {
  const logFile = join(mkdtempSync(join(tmpdir(), 'pi-agy-503-followup-')), 'prompts.jsonl')
  t.after(() => rmSync(dirname(logFile), { recursive: true, force: true }))
  const { runtime } = makeRuntime(t, { env: { FAKE_AGY_LOG: logFile } })

  await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-503-FOLLOWUP',
      system: 'Sys.',
      messages: [
        { id: 'u1', role: 'user', content: [{ type: 'text', text: 'turn 1' }] },
      ],
    }),
  )
  const sid1 = runtime.conversations.get('S-503-FOLLOWUP')?.session?.sessionId
  assert.ok(sid1)

  // Turn 2 hits hidden SQLite 503 and emits a harness warning banner.
  await assert.rejects(
    () =>
      collect(
        runtime.stream({
          model: 'gemini-4-argon',
          sessionId: 'S-503-FOLLOWUP',
          system: 'Sys.',
          messages: [
            { id: 'u1', role: 'user', content: [{ type: 'text', text: 'turn 1' }] },
            {
              id: 'a1',
              role: 'assistant',
              source: { kind: 'model', provider: 'antigravity-acp' },
              content: [{ type: 'text', text: 'reply 1' }],
            },
            {
              id: 'u2',
              role: 'user',
              content: [
                {
                  type: 'text',
                  text: [
                    'SAY \u26a0 Our servers are experiencing high traffic right now',
                    'SAY \nPlease try again in a minute. (UNAVAILABLE (code 503))',
                    'STEP 17 UNAVAILABLE (code 503): Service temporarily unavailable',
                    'STOP end_turn',
                  ].join('\n'),
                },
              ],
            },
          ],
        }),
      ),
    /503 UNAVAILABLE/,
  )

  // User sends follow-up u3 while Pi keeps the failed own assistant message a2-err in history.
  await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-503-FOLLOWUP',
      system: 'Sys.',
      messages: [
        { id: 'u1', role: 'user', content: [{ type: 'text', text: 'turn 1' }] },
        {
          id: 'a1',
          role: 'assistant',
          source: { kind: 'model', provider: 'antigravity-acp' },
          content: [{ type: 'text', text: 'reply 1' }],
        },
        { id: 'u2', role: 'user', content: [{ type: 'text', text: 'turn 2 failed' }] },
        {
          id: 'a2-err',
          role: 'assistant',
          source: { kind: 'model', provider: 'antigravity-acp' },
          content: [],
        },
        { id: 'u3', role: 'user', content: [{ type: 'text', text: 'turn 3 follow-up' }] },
      ],
    }),
  )

  assert.equal(runtime.conversations.get('S-503-FOLLOWUP')?.session?.sessionId, sid1)
  const entries = readFileSync(logFile, 'utf8')
    .trim()
    .split('\n')
    .map((line) => JSON.parse(line))
  assert.equal(entries.length, 3)
  assert.equal(entries[2].session, sid1)
  assert.equal(entries[2].text, 'turn 3 follow-up')
  assert.ok(!entries[2].text.includes('<conversation_history>'))
})

test('parked tool delivery hitting 503 preserves live session for both Pi retry continuation and user follow-up', async (t) => {
  const logFile = join(mkdtempSync(join(tmpdir(), 'pi-agy-parked-503-')), 'prompts.jsonl')
  t.after(() => rmSync(dirname(logFile), { recursive: true, force: true }))
  const { runtime } = makeRuntime(t, { env: { FAKE_AGY_LOG: logFile } })
  const tool = { name: 'bash', description: 'Run shell.', parameters: { type: 'object' } }

  const step1 = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-PARKED-503',
      system: 'Sys.',
      tools: [tool],
      messages: [
        {
          id: 'u1',
          role: 'user',
          content: [
            {
              type: 'text',
              text: [
                'CALL bash {"cmd":"ls"}',
                'STEP 17 UNAVAILABLE (code 503): Service temporarily unavailable',
                'STOP end_turn',
              ].join('\n'),
            },
          ],
        },
      ],
    }),
  )
  const sid1 = runtime.conversations.get('S-PARKED-503')?.session?.sessionId
  const callId = step1.find((c) => c.type === 'block-end' && c.block.type === 'tool-call').block.id
  assert.ok(sid1)
  assert.ok(callId)

  const deliveredMessages = [
    { id: 'u1', role: 'user', content: [{ type: 'text', text: 'turn 1' }] },
    {
      id: 'a1',
      role: 'assistant',
      source: { kind: 'model', provider: 'antigravity-acp' },
      content: [{ type: 'tool-call', id: callId, name: 'bash', arguments: '{"cmd":"ls"}' }],
    },
    {
      id: 't1',
      role: 'tool',
      toolCallId: callId,
      content: [{ type: 'text', text: 'FILE_LIST' }],
    },
  ]

  // Delivering tool result triggers post-tool-delivery 503.
  await assert.rejects(
    () =>
      collect(
        runtime.stream({
          model: 'gemini-4-argon',
          sessionId: 'S-PARKED-503',
          system: 'Sys.',
          tools: [tool],
          messages: deliveredMessages,
        }),
      ),
    /503 UNAVAILABLE/,
  )

  // Path 3a: Pi auto-retry with identical historyIds sends continuation on the same live session.
  await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-PARKED-503',
      system: 'Sys.',
      tools: [tool],
      messages: deliveredMessages,
    }),
  )

  assert.equal(runtime.conversations.get('S-PARKED-503')?.session?.sessionId, sid1)
  const entries = readFileSync(logFile, 'utf8')
    .trim()
    .split('\n')
    .map((line) => JSON.parse(line))
  assert.equal(entries.length, 2)
  assert.equal(entries[1].session, sid1)
  assert.match(entries[1].text, /Continue from the latest tool results/)
  assert.ok(!entries[1].text.includes('<conversation_history>'))

  // Path 3b: Post-tool-delivery 503 followed by a user follow-up (with persisted A_err) reuses live session.
  const step2 = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-PARKED-503-FOLLOWUP',
      system: 'Sys.',
      tools: [tool],
      messages: [
        {
          id: 'u1',
          role: 'user',
          content: [
            {
              type: 'text',
              text: [
                'CALL bash {"cmd":"pwd"}',
                'STEP 17 UNAVAILABLE (code 503): Service temporarily unavailable',
                'STOP end_turn',
              ].join('\n'),
            },
          ],
        },
      ],
    }),
  )
  const sid2 = runtime.conversations.get('S-PARKED-503-FOLLOWUP')?.session?.sessionId
  const callId2 = step2.find((c) => c.type === 'block-end' && c.block.type === 'tool-call').block.id
  const delivered2 = [
    { id: 'u1', role: 'user', content: [{ type: 'text', text: 'turn 1' }] },
    {
      id: 'a1',
      role: 'assistant',
      source: { kind: 'model', provider: 'antigravity-acp' },
      content: [{ type: 'tool-call', id: callId2, name: 'bash', arguments: '{"cmd":"pwd"}' }],
    },
    {
      id: 't1',
      role: 'tool',
      toolCallId: callId2,
      content: [{ type: 'text', text: '/work' }],
    },
  ]
  await assert.rejects(
    () =>
      collect(
        runtime.stream({
          model: 'gemini-4-argon',
          sessionId: 'S-PARKED-503-FOLLOWUP',
          system: 'Sys.',
          tools: [tool],
          messages: delivered2,
        }),
      ),
    /503 UNAVAILABLE/,
  )
  await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-PARKED-503-FOLLOWUP',
      system: 'Sys.',
      tools: [tool],
      messages: [
        ...delivered2,
        {
          id: 'a2-err',
          role: 'assistant',
          source: { kind: 'model', provider: 'antigravity-acp' },
          content: [],
        },
        { id: 'u2', role: 'user', content: [{ type: 'text', text: 'follow-up after tool 503' }] },
      ],
    }),
  )
  assert.equal(runtime.conversations.get('S-PARKED-503-FOLLOWUP')?.session?.sessionId, sid2)
  const entries2 = readFileSync(logFile, 'utf8')
    .trim()
    .split('\n')
    .map((line) => JSON.parse(line))
    .filter((entry) => entry.session === sid2)
  assert.equal(entries2.length, 2)
  assert.equal(entries2[1].text, 'follow-up after tool 503')
  assert.ok(!entries2[1].text.includes('<conversation_history>'))
})

test('hidden 429 and 503 retryDelay enforce per-model abortable cooldown without blocking other models', async (t) => {
  const logFile = join(mkdtempSync(join(tmpdir(), 'pi-agy-cooldown-')), 'prompts.jsonl')
  t.after(() => rmSync(dirname(logFile), { recursive: true, force: true }))
  const { runtime } = makeRuntime(t, { env: { FAKE_AGY_LOG: logFile } })

  await assert.rejects(
    () =>
      collect(
        runtime.stream({
          model: 'gemini-4-argon',
          sessionId: 'S-COOL',
          system: 'Sys.',
          messages: [
            {
              id: 'u1',
              role: 'user',
              content: [
                {
                  type: 'text',
                  text: [
                    'STEP 17 {"error":{"code":429,"status":"RESOURCE_EXHAUSTED","details":[{"retryDelay":"250ms"}]}}',
                    'STOP end_turn',
                  ].join('\n'),
                },
              ],
            },
          ],
        }),
      ),
    /429 RESOURCE_EXHAUSTED/,
  )

  // A different model is not blocked by gemini-4-argon's cooldown.
  const otherStart = performance.now()
  await collect(
    runtime.stream({
      model: 'gemini-4-neon',
      sessionId: 'S-COOL-OTHER',
      system: 'Sys.',
      messages: [
        { id: 'u1', role: 'user', content: [{ type: 'text', text: 'other model ok' }] },
      ],
    }),
  )
  assert.ok(
    performance.now() - otherStart < 200,
    'other model should not wait for gemini-4-argon cooldown',
  )

  // Abort during cooldown returns aborted immediately.
  const ac = new AbortController()
  setTimeout(() => ac.abort(), 15)
  const abortedChunks = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-COOL',
      system: 'Sys.',
      signal: ac.signal,
      messages: [
        { id: 'u1', role: 'user', content: [{ type: 'text', text: 'retry aborted' }] },
      ],
    }),
  )
  assert.equal(abortedChunks.at(-1)?.reason.kind, 'aborted')

  // Next retry on the same model waits out the remaining cooldown then succeeds.
  const t0 = performance.now()
  await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-COOL',
      system: 'Sys.',
      messages: [
        { id: 'u1', role: 'user', content: [{ type: 'text', text: 'retry ok' }] },
      ],
    }),
  )
  assert.ok(performance.now() - t0 >= 50, 'expected cooldown wait before retry')

  // 503 server_unavailable with retryDelay also sets per-model cooldown.
  await assert.rejects(
    () =>
      collect(
        runtime.stream({
          model: 'gemini-4-argon',
          sessionId: 'S-COOL-503',
          system: 'Sys.',
          messages: [
            {
              id: 'u1',
              role: 'user',
              content: [
                {
                  type: 'text',
                  text: [
                    'STEP 17 UNAVAILABLE (code 503): Service temporarily unavailable retryDelay:"100ms"',
                    'STOP end_turn',
                  ].join('\n'),
                },
              ],
            },
          ],
        }),
      ),
    /503 UNAVAILABLE/,
  )
  const t503 = performance.now()
  await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-COOL-503',
      system: 'Sys.',
      messages: [
        { id: 'u1', role: 'user', content: [{ type: 'text', text: 'retry 503 ok' }] },
      ],
    }),
  )
  assert.ok(performance.now() - t503 >= 50, 'expected 503 cooldown wait before retry')
})

test('cached fork and revert restore from SessionCheckpoint via session/fork + SQLite truncate without replaying history', async (t) => {
  const logDir = mkdtempSync(join(tmpdir(), 'pi-agy-fork-log-'))
  t.after(() => rmSync(logDir, { recursive: true, force: true }))
  const logFile = join(logDir, 'prompts.jsonl')
  const { runtime, home } = makeRuntime(t, { env: { FAKE_AGY_LOG: logFile } })
  const readLog = () =>
    existsSync(logFile)
      ? readFileSync(logFile, 'utf8')
          .trim()
          .split('\n')
          .filter(Boolean)
          .map((l) => JSON.parse(l))
      : []

  const u1 = { id: 'u1', role: 'user', content: [{ type: 'text', text: 'turn 1' }] }
  const a1 = {
    id: 'a1',
    role: 'assistant',
    source: { kind: 'model', provider: 'antigravity-acp', model: 'gemini-4-argon' },
    content: [{ type: 'text', text: 'echo:turn 1' }],
  }
  const u2 = { id: 'u2', role: 'user', content: [{ type: 'text', text: 'turn 2' }] }
  const a2 = {
    id: 'a2',
    role: 'assistant',
    source: { kind: 'model', provider: 'antigravity-acp', model: 'gemini-4-argon' },
    content: [{ type: 'text', text: 'echo:turn 2' }],
  }

  // Turn 1 -> capture checkpoint C1.
  await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-FORK',
      system: 'Sys.',
      messages: [u1],
    }),
  )
  const cp1 = runtime.captureCheckpoint('S-FORK')
  assert.ok(cp1, 'expected checkpoint after clean turn 1')
  assert.equal(cp1.lastStepIdx, 0)
  assert.ok(parseSessionCheckpoint(JSON.parse(JSON.stringify(cp1))))

  // Turn 2 advances the SQLite DB beyond C1.
  await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-FORK',
      system: 'Sys.',
      messages: [u1, a1, u2],
    }),
  )
  assert.equal(readSessionCursors(home, cp1.acpSessionId)?.lastStepIdx, 1)

  // Simulate /tree revert to turn 1: detach with preserveArtifacts and stage C1.
  await runtime.resetConversation('S-FORK', { preserveArtifacts: true })
  assert.equal(
    existsSync(join(home, 'agy', 'conversations', `${cp1.acpSessionId}.db`)),
    true,
  )
  runtime.stageCheckpoint('S-FORK', cp1)

  const u2Branch = {
    id: 'u2-branch',
    role: 'user',
    content: [{ type: 'text', text: 'branched turn 2' }],
  }
  await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-FORK',
      system: 'Sys.',
      messages: [u1, a1, u2Branch],
    }),
  )
  const entries = readLog()
  const branchPrompt = entries.at(-1)
  assert.notEqual(branchPrompt.session, cp1.acpSessionId, 'must fork to a new ACP session')
  assert.equal(
    branchPrompt.text.includes('<conversation_history>'),
    false,
    'cached fork/revert must not replay history as transcript',
  )
  assert.match(branchPrompt.text, /branched turn 2/)
  // Ancestor DB remains intact at turn 2 while forked DB was truncated to turn 1 + new branch turn 2.
  assert.equal(readSessionCursors(home, cp1.acpSessionId)?.lastStepIdx, 1)
  assert.equal(readSessionCursors(home, branchPrompt.session)?.lastStepIdx, 1)
  assert.ok(a2)
})

test('cancelled parked tool call recovers via lastCleanCheckpoint with aborted tail instead of full rebuild', async (t) => {
  const logDir = mkdtempSync(join(tmpdir(), 'pi-agy-esc-log-'))
  t.after(() => rmSync(logDir, { recursive: true, force: true }))
  const logFile = join(logDir, 'prompts.jsonl')
  const { runtime } = makeRuntime(t, { env: { FAKE_AGY_LOG: logFile } })
  const readLog = () =>
    existsSync(logFile)
      ? readFileSync(logFile, 'utf8')
          .trim()
          .split('\n')
          .filter(Boolean)
          .map((l) => JSON.parse(l))
      : []

  const tools = [
    {
      name: 'run',
      description: 'Run tool',
      parameters: { type: 'object', properties: { cmd: { type: 'string' } } },
    },
  ]
  const u1 = { id: 'u1', role: 'user', content: [{ type: 'text', text: 'setup turn' }] }
  const a1 = {
    id: 'a1',
    role: 'assistant',
    source: { kind: 'model', provider: 'antigravity-acp', model: 'gemini-4-argon' },
    content: [{ type: 'text', text: 'setup ok' }],
  }
  await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-ESC',
      system: 'Sys.',
      tools,
      messages: [u1],
    }),
  )
  const cp1 = runtime.captureCheckpoint('S-ESC')
  assert.ok(cp1)

  // Turn 2 parks on a tool call.
  const u2 = {
    id: 'u2',
    role: 'user',
    content: [{ type: 'text', text: 'CALL run {"cmd":"sleep"}' }],
  }
  const parkedChunks = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-ESC',
      system: 'Sys.',
      tools,
      messages: [u1, a1, u2],
    }),
  )
  const toolCall = parkedChunks.find(
    (c) => c.type === 'block-end' && c.block.type === 'tool-call',
  )?.block
  assert.ok(toolCall)

  // Case A (Hot steer): Pi delivers the aborted tool result + trailing user prompt while parked.
  // Runtime keeps the SAME live session via native mid-turn steer without forking or rebuilding.
  const a2 = {
    id: 'a2',
    role: 'assistant',
    source: { kind: 'model', provider: 'antigravity-acp', model: 'gemini-4-argon' },
    content: [{ type: 'tool-call', id: toolCall.id, name: 'run', arguments: '{"cmd":"sleep"}' }],
  }
  const t2Aborted = {
    id: 't2',
    role: 'tool',
    toolCallId: toolCall.id,
    toolName: 'run',
    isError: true,
    content: [{ type: 'text', text: 'Aborted by user' }],
  }
  const u3 = { id: 'u3', role: 'user', content: [{ type: 'text', text: 'try another way' }] }
  await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-ESC',
      system: 'Sys.',
      tools,
      messages: [u1, a1, u2, a2, t2Aborted, u3],
    }),
  )
  assert.equal(readLog().at(-1).session, cp1.acpSessionId, 'hot steer reuses live session')

  // Case B (Cold recovery): Turn 3 parks on a tool call, then user abandons without delivering
  // the parked tool result (e.g., Esc + new prompt without matching parked delivery).
  // Runtime cancels the parked turn and forks from lastCleanCheckpoint instead of full rebuild.
  const a3 = {
    id: 'a3',
    role: 'assistant',
    source: { kind: 'model', provider: 'antigravity-acp', model: 'gemini-4-argon' },
    content: [{ type: 'text', text: 'ok another way' }],
  }
  const u4 = {
    id: 'u4',
    role: 'user',
    content: [{ type: 'text', text: 'CALL run {"cmd":"hang"}' }],
  }
  const parked3 = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-ESC',
      system: 'Sys.',
      tools,
      messages: [u1, a1, u2, a2, t2Aborted, u3, a3, u4],
    }),
  )
  const tc3 = parked3.find(
    (c) => c.type === 'block-end' && c.block.type === 'tool-call',
  )?.block
  assert.ok(tc3)

  // Simulate parked turn cancelled/abandoned (e.g., Pi recorded an unmatched/aborted tail
  // without the parked toolCallId matching) -> cold recovery forks from lastCleanCheckpoint.
  const a4 = {
    id: 'a4',
    role: 'assistant',
    source: { kind: 'model', provider: 'antigravity-acp', model: 'gemini-4-argon' },
    content: [{ type: 'tool-call', id: 'other-call-id', name: 'run', arguments: '{"cmd":"hang"}' }],
  }
  const t4 = {
    id: 't4',
    role: 'tool',
    toolCallId: 'other-call-id',
    toolName: 'run',
    isError: true,
    content: [{ type: 'text', text: 'Aborted by user' }],
  }
  const u5 = { id: 'u5', role: 'user', content: [{ type: 'text', text: 'skip that tool' }] }
  await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-ESC',
      system: 'Sys.',
      tools,
      messages: [u1, a1, u2, a2, t2Aborted, u3, a3, u4, a4, t4, u5],
    }),
  )

  const lastEntry = readLog().at(-1)
  assert.notEqual(lastEntry.session, cp1.acpSessionId, 'cold recovery forks from clean checkpoint')
  assert.equal(
    lastEntry.text.includes('setup turn'),
    false,
    'clean prefix before checkpoint must stay in SQLite, not replayed in text',
  )
  assert.match(lastEntry.text, /skip that tool/)
})

test('checkpoint restore fails closed to session/new on fork error without deleting source DB', async (t) => {
  const logDir = mkdtempSync(join(tmpdir(), 'pi-agy-fail-log-'))
  t.after(() => rmSync(logDir, { recursive: true, force: true }))
  const logFile = join(logDir, 'prompts.jsonl')
  const { runtime, home } = makeRuntime(t, {
    env: { FAKE_AGY_FORK_ERROR: '-32603', FAKE_AGY_LOG: logFile },
  })
  const u1 = { id: 'u1', role: 'user', content: [{ type: 'text', text: 'hello' }] }
  const a1 = {
    id: 'a1',
    role: 'assistant',
    source: { kind: 'model', provider: 'antigravity-acp', model: 'gemini-4-argon' },
    content: [{ type: 'text', text: 'hi' }],
  }
  await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-FAIL',
      system: 'Sys.',
      messages: [u1],
    }),
  )
  const cp1 = runtime.captureCheckpoint('S-FAIL')
  assert.ok(cp1)

  await runtime.resetConversation('S-FAIL', { preserveArtifacts: true })
  runtime.stageCheckpoint('S-FAIL', cp1)

  await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-FAIL',
      system: 'Sys.',
      messages: [
        u1,
        a1,
        { id: 'u2', role: 'user', content: [{ type: 'text', text: 'after fork error' }] },
      ],
    }),
  )
  const entries = readFileSync(logFile, 'utf8')
    .trim()
    .split('\n')
    .filter(Boolean)
    .map((l) => JSON.parse(l))
  assert.match(entries.at(-1).text, /<conversation_history>/)
  assert.equal(
    existsSync(join(home, 'agy', 'conversations', `${cp1.acpSessionId}.db`)),
    true,
    'failed fork must never delete original checkpoint DB',
  )
})

test('restoreFromCheckpoint fails closed when forkSession returns same sessionId or under-populated DB without deleting original DB', async (t) => {
  const logDir = mkdtempSync(join(tmpdir(), 'pi-agy-guard-log-'))
  t.after(() => rmSync(logDir, { recursive: true, force: true }))
  const logFile = join(logDir, 'prompts.jsonl')
  const { runtime, home } = makeRuntime(t, {
    env: { FAKE_AGY_LOG: logFile },
  })
  const u1 = { id: 'u1', role: 'user', content: [{ type: 'text', text: 'turn one' }] }
  const a1 = {
    id: 'a1',
    role: 'assistant',
    source: { kind: 'model', provider: 'antigravity-acp', model: 'gemini-4-argon' },
    content: [{ type: 'text', text: 'reply one' }],
  }
  await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-GUARD',
      system: 'Sys.',
      messages: [u1],
    }),
  )
  const cp1 = runtime.captureCheckpoint('S-GUARD')
  assert.ok(cp1)
  const origDb = join(home, 'agy', 'conversations', `${cp1.acpSessionId}.db`)
  assert.equal(existsSync(origDb), true)

  // Case 1: forkSession returns the same sessionId as the checkpoint.
  await runtime.resetConversation('S-GUARD', { preserveArtifacts: true })
  runtime.stageCheckpoint('S-GUARD', cp1)
  const worker = runtime.process
  const stop = t.mock.method(worker, 'stop', function () {
    assert.equal(hasAnyLiveSessionOwner(home, cp1.acpSessionId), true)
    return AcpProcess.prototype.stop.call(this)
  })
  const sameIdMock = t.mock.method(
    AcpProcess.prototype,
    'forkSession',
    async () => ({ sessionId: cp1.acpSessionId, configOptions: [] }),
  )
  await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-GUARD',
      system: 'Sys.',
      messages: [
        u1,
        a1,
        { id: 'u2', role: 'user', content: [{ type: 'text', text: 'same id fallback' }] },
      ],
    }),
  )
  sameIdMock.mock.restore()
  assert.equal(stop.mock.callCount(), 1)
  await worker.exited
  assert.equal(hasAnyLiveSessionOwner(home, cp1.acpSessionId), false)
  assert.equal(existsSync(origDb), true, 'same-id fork must never delete original DB')
  const entries1 = readFileSync(logFile, 'utf8')
    .trim()
    .split('\n')
    .filter(Boolean)
    .map((l) => JSON.parse(l))
  assert.match(entries1.at(-1).text, /<conversation_history>/)

  // Case 2: forkSession returns a new sessionId whose DB is under-populated (0 steps).
  await runtime.resetConversation('S-GUARD', { preserveArtifacts: true })
  runtime.stageCheckpoint('S-GUARD', cp1)
  const underPopSid = 'fork-underpopulated'
  const underPopDb = join(home, 'agy', 'conversations', `${underPopSid}.db`)
  const underPopMock = t.mock.method(
    AcpProcess.prototype,
    'forkSession',
    async () => {
      const db = new DatabaseSync(underPopDb)
      try {
        db.exec(
          'CREATE TABLE steps (idx integer PRIMARY KEY, step_type integer, data blob);' +
            'CREATE TABLE gen_metadata (idx integer PRIMARY KEY, data blob);' +
            'CREATE TABLE executor_metadata (idx integer PRIMARY KEY, data blob);',
        )
      } finally {
        db.close()
      }
      return { sessionId: underPopSid, configOptions: [] }
    },
  )
  await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-GUARD',
      system: 'Sys.',
      messages: [
        u1,
        a1,
        { id: 'u3', role: 'user', content: [{ type: 'text', text: 'underpopulated fallback' }] },
      ],
    }),
  )
  underPopMock.mock.restore()
  assert.equal(existsSync(origDb), true, 'under-populated fork must never delete original DB')
  assert.equal(existsSync(underPopDb), false, 'under-populated forked DB must be cleaned up')
  const entries2 = readFileSync(logFile, 'utf8')
    .trim()
    .split('\n')
    .filter(Boolean)
    .map((l) => JSON.parse(l))
  assert.match(entries2.at(-1).text, /<conversation_history>/)
})

test('parkOrCloseIdleSession and idle sweep preserve checkpointed DB even when conv.needsRebuild is true', async (t) => {
  let now = 1_000
  const { runtime, home } = makeRuntime(t, {
    config: { idleSessionTtlMs: 10_000 },
    monotonicNow: () => now,
  })
  const u1 = { id: 'u1', role: 'user', content: [{ type: 'text', text: 'hello sweep' }] }
  await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-SWEEP',
      system: 'Sys.',
      messages: [u1],
    }),
  )
  const cp1 = runtime.captureCheckpoint('S-SWEEP')
  assert.ok(cp1)
  const dbPath = join(home, 'agy', 'conversations', `${cp1.acpSessionId}.db`)
  assert.equal(existsSync(dbPath), true)

  const conv = runtime.conversations.get('S-SWEEP')
  assert.ok(conv)
  conv.needsRebuild = true

  now += 20_000
  await runtime.sweep()

  assert.equal(conv.session, undefined)
  assert.equal(
    existsSync(dbPath),
    true,
    'idle sweep must preserve checkpointed DB even when needsRebuild is true',
  )
})

test('restoreFromCheckpoint touches reused source DB mtime and uses neutral replay wording for foreign-provider tail', async (t) => {
  const logDir = mkdtempSync(join(tmpdir(), 'pi-agy-touch-log-'))
  t.after(() => rmSync(logDir, { recursive: true, force: true }))
  const logFile = join(logDir, 'prompts.jsonl')
  const { runtime, home } = makeRuntime(t, { env: { FAKE_AGY_LOG: logFile } })

  const u1 = { id: 'u1', role: 'user', content: [{ type: 'text', text: 'initial turn' }] }
  const a1 = {
    id: 'a1',
    role: 'assistant',
    source: { kind: 'model', provider: 'antigravity-acp', model: 'gemini-4-argon' },
    content: [{ type: 'text', text: 'echo:initial turn' }],
  }
  await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-TOUCH',
      system: 'Sys.',
      messages: [u1],
    }),
  )
  const cp1 = runtime.captureCheckpoint('S-TOUCH')
  assert.ok(cp1)
  const sourceDb = join(home, 'agy', 'conversations', `${cp1.acpSessionId}.db`)

  // Age the source DB past the 7-day prune threshold; verify stageCheckpoint touches it,
  // then re-age before stream() so restoreFromCheckpoint's own touchSessionDb is exercised non-vacuously.
  const tenDaysAgo = new Date(Date.now() - 10 * 24 * 60 * 60 * 1000)
  await runtime.resetConversation('S-TOUCH', { preserveArtifacts: true })
  utimesSync(sourceDb, tenDaysAgo, tenDaysAgo)
  const agedMtime = statSync(sourceDb).mtimeMs
  runtime.stageCheckpoint('S-TOUCH', cp1)
  assert.ok(statSync(sourceDb).mtimeMs > agedMtime, 'stageCheckpoint should refresh source DB mtime')
  utimesSync(sourceDb, tenDaysAgo, tenDaysAgo)
  const reAgedMtime = statSync(sourceDb).mtimeMs

  // Interleave a foreign-provider turn after cp1, then switch back to antigravity-acp.
  const uForeign = { id: 'u2', role: 'user', content: [{ type: 'text', text: 'asked claude' }] }
  const aForeign = {
    id: 'a2',
    role: 'assistant',
    source: { kind: 'model', provider: 'anthropic', model: 'claude-sonnet-4' },
    content: [{ type: 'text', text: 'claude reply' }],
  }
  const u3 = { id: 'u3', role: 'user', content: [{ type: 'text', text: 'back to agy' }] }
  await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-TOUCH',
      system: 'Sys.',
      messages: [u1, a1, uForeign, aForeign, u3],
    }),
  )

  // Source DB mtime was refreshed again by restoreFromCheckpoint and survives 7-day stale artifact pruning.
  assert.ok(
    statSync(sourceDb).mtimeMs > reAgedMtime,
    'restoreFromCheckpoint should refresh source DB mtime on reuse',
  )
  pruneStaleSessionArtifacts(home, 7 * 24 * 60 * 60 * 1000)
  assert.equal(existsSync(sourceDb), true, 'reused source DB must survive pruning')

  // Replay header uses neutral wording (not "interrupted attempt") and keeps cp1 prefix in SQLite.
  const entries = readFileSync(logFile, 'utf8')
    .trim()
    .split('\n')
    .filter(Boolean)
    .map((l) => JSON.parse(l))
  const promptText = entries.at(-1).text
  assert.match(promptText, /summarizes the turns since your last checkpoint/)
  assert.equal(promptText.includes('interrupted attempt'), false)
  assert.equal(promptText.includes('initial turn'), false)
  assert.match(promptText, /back to agy/)
})

test('cold runtime stageCheckpoint + warmup preserves aged checkpoint DB via preserveIds while pruning aged orphans', async (t) => {
  const logDir = mkdtempSync(join(tmpdir(), 'pi-agy-cold-log-'))
  t.after(() => rmSync(logDir, { recursive: true, force: true }))
  const logFile = join(logDir, 'prompts.jsonl')
  const { runtime: runtime1, home } = makeRuntime(t, { env: { FAKE_AGY_LOG: logFile } })

  const u1 = { id: 'u1', role: 'user', content: [{ type: 'text', text: 'aged turn 1' }] }
  const a1 = {
    id: 'a1',
    role: 'assistant',
    source: { kind: 'model', provider: 'antigravity-acp', model: 'gemini-4-argon' },
    content: [{ type: 'text', text: 'echo:aged turn 1' }],
  }
  await collect(
    runtime1.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-COLD',
      system: 'Sys.',
      messages: [u1],
    }),
  )
  const cp1 = runtime1.captureCheckpoint('S-COLD')
  assert.ok(cp1)
  await runtime1.dispose({ preserveArtifacts: true })

  const sourceDb = join(home, 'agy', 'conversations', `${cp1.acpSessionId}.db`)
  const orphanDb = join(home, 'agy', 'conversations', 'orphan-aged.db')
  writeFileSync(orphanDb, 'orphan')
  const tenDaysAgo = new Date(Date.now() - 10 * 24 * 60 * 60 * 1000)
  utimesSync(sourceDb, tenDaysAgo, tenDaysAgo)
  utimesSync(orphanDb, tenDaysAgo, tenDaysAgo)
  const agedMtime = statSync(sourceDb).mtimeMs

  const { runtime: runtime2 } = makeRuntime(t, {
    home,
    env: { FAKE_AGY_LOG: logFile },
  })
  try {
    // Stage cp1 (which refreshes mtime), then re-age sourceDb to prove runPreflight's
    // preserveIds forwarding protects tracked checkpoint DBs even if aged again before warmup().
    runtime2.stageCheckpoint('S-COLD', cp1)
    assert.ok(statSync(sourceDb).mtimeMs > agedMtime, 'stageCheckpoint must refresh aged DB mtime')
    utimesSync(sourceDb, tenDaysAgo, tenDaysAgo)

    await runtime2.warmup({ force: true })
    assert.equal(existsSync(orphanDb), false, 'warmup preflight must prune unpreserved aged orphan DB')
    assert.equal(existsSync(sourceDb), true, 'warmup preflight must preserve tracked checkpoint DB via preserveIds')

    const u2 = { id: 'u2', role: 'user', content: [{ type: 'text', text: 'resumed after warmup' }] }
    await collect(
      runtime2.stream({
        model: 'gemini-4-argon',
        sessionId: 'S-COLD',
        system: 'Sys.',
        messages: [u1, a1, u2],
      }),
    )
    const entries = readFileSync(logFile, 'utf8')
      .trim()
      .split('\n')
      .filter(Boolean)
      .map((l) => JSON.parse(l))
    const last = entries.at(-1)
    assert.notEqual(last.session, cp1.acpSessionId)
    assert.equal(last.text.includes('<conversation_history>'), false)
    assert.match(last.text, /resumed after warmup/)
  } finally {
    await runtime2.dispose()
  }
})

test('oversized and invalid steerAckTimeoutMs clamp safely to 32-bit int without TimeoutOverflowWarning', async (t) => {
  const warnings = []
  const onWarning = (w) => warnings.push(w)
  process.on('warning', onWarning)
  t.after(() => process.off('warning', onWarning))

  for (const badTimeout of [3_000_000_000, Number.POSITIVE_INFINITY, 0, -5, Number.NaN]) {
    const { runtime } = makeRuntime(t, { config: { steerAckTimeoutMs: badTimeout } })
    const callId = await parkBashCall(runtime, `S-CLAMP-${String(badTimeout)}`)
    const chunks = await collect(
      runtime.stream({
        model: 'gemini-4-argon',
        sessionId: `S-CLAMP-${String(badTimeout)}`,
        system: 'Sys.',
        tools: [BASH_TOOL],
        messages: steerDeliveryMessages(callId, 'STEER_DELAY 50'),
      }),
    )
    assert.equal(chunks.at(-1)?.reason.kind, 'stop')
  }
  // Fractional positive values clamp to 1ms via Math.max(1, Math.floor(raw)).
  {
    const { runtime } = makeRuntime(t, { config: { steerAckTimeoutMs: 0.5 } })
    const callId = await parkBashCall(runtime, 'S-CLAMP-0.5')
    await assert.rejects(
      () =>
        collect(
          runtime.stream({
            model: 'gemini-4-argon',
            sessionId: 'S-CLAMP-0.5',
            system: 'Sys.',
            tools: [BASH_TOOL],
            messages: steerDeliveryMessages(callId, 'STEER_DELAY 50'),
          }),
        ),
      (err) => err?.code === 'TIMEOUT',
    )
  }
  assert.equal(
    warnings.some((w) => w.name === 'TimeoutOverflowWarning'),
    false,
  )
})

test('ephemeral tool-less stream omits MCP bridge, call_tool instructions, empty _meta, maxContinuations, temp DB, and lastTurn', async (t) => {
  const logDir = mkdtempSync(join(tmpdir(), 'pi-agy-eph-notools-'))
  t.after(() => rmSync(logDir, { recursive: true, force: true }))
  const logFile = join(logDir, 'prompts.jsonl')
  const { runtime, home } = makeRuntime(t, { env: { FAKE_AGY_LOG: logFile } })

  // Seed persistent lastTurn first so we verify ephemeral leaves it untouched.
  await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-PERSIST',
      system: 'Persist.',
      tools: [],
      messages: [{ id: 'p1', role: 'user', content: [{ type: 'text', text: 'persistent turn' }] }],
    }),
  )
  const persistLastTurn = runtime.status().lastTurn
  assert.ok(persistLastTurn)

  const newSessionCalls = []
  const origNewSession = AcpProcess.prototype.newSession
  t.mock.method(AcpProcess.prototype, 'newSession', function (params, listener, timeoutMs) {
    newSessionCalls.push(params)
    return origNewSession.call(this, params, listener, timeoutMs)
  })
  const bridgeStartSpy = t.mock.method(runtime.bridge, 'start')

  // Case 1: ephemeral && tools: [] && empty system -> omits _meta, mcpServers: [], no bridge.start(), maxContinuations: 0
  const eph1 = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-PERSIST',
      ephemeral: true,
      tools: [],
      messages: [{ id: 'e1', role: 'user', content: [{ type: 'text', text: 'MAXTOK' }] }],
    }),
  )
  assert.equal(eph1.at(-1)?.reason.kind, 'max-tokens')
  assert.equal(bridgeStartSpy.mock.callCount(), 0)
  assert.deepEqual(newSessionCalls[0].mcpServers, [])
  assert.equal('_meta' in newSessionCalls[0], false)

  // Case 2: ephemeral && tools: [] && non-empty system -> _meta omits call_tool & <conversation_history>
  const eph2 = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      ephemeral: true,
      system: 'Only summary instructions.',
      tools: [],
      messages: [{ id: 'e2', role: 'user', content: [{ type: 'text', text: 'summarize' }] }],
    }),
  )
  assert.equal(eph2.at(-1)?.reason.kind, 'stop')
  assert.equal(bridgeStartSpy.mock.callCount(), 0)
  assert.deepEqual(newSessionCalls[1].mcpServers, [])
  assert.equal(
    newSessionCalls[1]._meta?.antigravity?.systemPrompt?.append,
    'Only summary instructions.',
  )
  assert.equal(runtime.status().lastTurn?.at, persistLastTurn.at)

  // Verify ephemeral temp DBs were removed while persistent session DB remains.
  const entries = readFileSync(logFile, 'utf8')
    .trim()
    .split('\n')
    .filter(Boolean)
    .map((l) => JSON.parse(l))
  assert.equal(entries.length, 3)
  assert.equal(
    existsSync(join(home, 'agy', 'conversations', `${entries[0].session}.db`)),
    true,
  )
  assert.equal(
    existsSync(join(home, 'agy', 'conversations', `${entries[1].session}.db`)),
    false,
  )
  assert.equal(
    existsSync(join(home, 'agy', 'conversations', `${entries[2].session}.db`)),
    false,
  )
  // Persistent session with tools: [] still attached MCP bridge and call_tool.
  assert.match(entries[0].system, /call_tool/)
  assert.deepEqual(entries[0].tools, ['call_tool'])
  assert.equal(entries[1].system, '')
  assert.equal(entries[2].system, 'Only summary instructions.')
})

test('ephemeral stream with tools unconditionally abandons parked turn, honors bounded abort closeSession, and cleans artifacts', async (t) => {
  const logDir = mkdtempSync(join(tmpdir(), 'pi-agy-eph-tools-'))
  t.after(() => rmSync(logDir, { recursive: true, force: true }))
  const logFile = join(logDir, 'prompts.jsonl')
  const { runtime, home } = makeRuntime(t, { env: { FAKE_AGY_LOG: logFile } })

  // 1. Ephemeral with tools yielding tool-calls unconditionally abandons parked turn & closes session.
  const toolChunks = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      ephemeral: true,
      system: 'Sys.',
      tools: [BASH_TOOL],
      messages: [
        { id: 'u1', role: 'user', content: [{ type: 'text', text: 'CALL bash {"command":"pwd"}' }] },
      ],
    }),
  )
  assert.equal(toolChunks.at(-1)?.reason.kind, 'tool-calls')
  assert.equal(runtime.status().liveSessions, 0)
  assert.equal(runtime.status().activeTurns, 0)
  assert.equal(runtime.conversations.size, 0)
  const firstSid = JSON.parse(readFileSync(logFile, 'utf8').trim().split('\n')[0]).session
  assert.equal(existsSync(join(home, 'agy', 'conversations', `${firstSid}.db`)), false)

  // 2. Aborted ephemeral stream where closeSession resolves false must NOT treat settleWithTimeout(true)
  // as closed=true; it defers artifact cleanup until process exit instead of deleting while live.
  const closeMock = t.mock.method(AcpProcess.prototype, 'closeSession', async () => false)
  const ac = new AbortController()
  const timer = setTimeout(() => ac.abort(), 80)
  let abortedChunks
  try {
    abortedChunks = await collect(
      runtime.stream({
        model: 'gemini-4-argon',
        ephemeral: true,
        system: 'Sys.',
        tools: [BASH_TOOL],
        signal: ac.signal,
        messages: [{ id: 'u2', role: 'user', content: [{ type: 'text', text: 'WAIT_CANCEL' }] }],
      }),
    )
  } finally {
    clearTimeout(timer)
    closeMock.mock.restore()
  }
  assert.equal(abortedChunks.at(-1)?.reason.kind, 'aborted')
  assert.equal(runtime.conversations.size, 0)
  const secondSid = JSON.parse(readFileSync(logFile, 'utf8').trim().split('\n')[1]).session
  const secondDb = join(home, 'agy', 'conversations', `${secondSid}.db`)
  assert.equal(
    existsSync(secondDb),
    true,
    'when closeSession returns false on abort, DB must remain until process exits',
  )
  await runtime.dispose()
  assert.equal(existsSync(secondDb), false, 'deferred cleanup removes DB after process exits')
})

test('openFreshSessionBlocks clears uncheckpointed lastCleanCheckpoint before establishSession so oldSid DB is not orphaned', async (t) => {
  const logDir = mkdtempSync(join(tmpdir(), 'pi-agy-fresh-clear-'))
  t.after(() => rmSync(logDir, { recursive: true, force: true }))
  const logFile = join(logDir, 'prompts.jsonl')
  const { runtime, home } = makeRuntime(t, { env: { FAKE_AGY_LOG: logFile } })

  const u1 = { id: 'u1', role: 'user', content: [{ type: 'text', text: 'turn 1' }] }
  await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-FRESH-CLR',
      system: 'Sys. v1',
      messages: [u1],
    }),
  )
  const conv = runtime.conversations.get('S-FRESH-CLR')
  assert.ok(conv?.lastCleanCheckpoint)
  const oldSid = conv.lastCleanCheckpoint.acpSessionId
  const oldDb = join(home, 'agy', 'conversations', `${oldSid}.db`)
  assert.equal(existsSync(oldDb), true)

  // Before rebuild, removeUncheckpointedArtifacts protects live in-memory conv.lastCleanCheckpoint.
  runtime.removeUncheckpointedArtifacts(oldSid)
  assert.equal(existsSync(oldDb), true)

  // Rebuild via system prompt change (unpersisted -> not in checkpointedAcpIds):
  // openFreshSessionBlocks clears lastCleanCheckpoint before establishSession, cleaning oldSid.db.
  await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-FRESH-CLR',
      system: 'Sys. v2',
      messages: [u1],
    }),
  )
  assert.equal(existsSync(oldDb), false, 'unpersisted oldSid.db must not be orphaned after fresh rebuild')
})

test('ephemeral failing before openSessionWithTenant cleans conversation and preserves lastTurn', async (t) => {
  const { runtime } = makeRuntime(t)
  await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-SEED-BEFORE-FAIL',
      system: 'Sys.',
      messages: [{ id: 'u1', role: 'user', content: [{ type: 'text', text: 'ok' }] }],
    }),
  )
  const priorLastTurn = runtime.status().lastTurn
  assert.ok(priorLastTurn)

  const ensureMock = t.mock.method(runtime, 'ensureProcess', async () => {
    throw new Error('preflight boom')
  })
  try {
    await assert.rejects(
      () =>
        collect(
          runtime.stream({
            model: 'gemini-4-argon',
            ephemeral: true,
            tools: [],
            messages: [{ id: 'u2', role: 'user', content: [{ type: 'text', text: 'fail' }] }],
          }),
        ),
      (err) => err?.code === 'PROVIDER_ERROR',
    )
  } finally {
    ensureMock.mock.restore()
  }
  assert.equal(runtime.conversations.size, 1)
  assert.equal(runtime.status().lastTurn?.at, priorLastTurn.at)
})

test('ephemeral DB is cleaned on process crash/EOF and dispose({ preserveArtifacts: true })', async (t) => {
  const logDir = mkdtempSync(join(tmpdir(), 'pi-agy-eph-crash-'))
  t.after(() => rmSync(logDir, { recursive: true, force: true }))
  const logFile = join(logDir, 'prompts.jsonl')

  // 1. Process crash/EOF during in-flight ephemeral stream cleans ephemeral DB once child exits.
  {
    const { runtime, home } = makeRuntime(t, { env: { FAKE_AGY_LOG: logFile } })
    let streamErr
    const streamDone = collect(
      runtime.stream({
        model: 'gemini-4-argon',
        ephemeral: true,
        tools: [],
        messages: [{ id: 'u1', role: 'user', content: [{ type: 'text', text: 'WAIT_CANCEL' }] }],
      }),
    ).catch((err) => {
      streamErr = err
    })
    // Wait until ephemeral session and turn are active, then kill underlying child process.
    const ephConv = await (async () => {
      for (let i = 0; i < 100; i++) {
        for (const conv of runtime.conversations.values()) {
          if (conv.ephemeral && conv.session && conv.turn) return conv
        }
        await new Promise((r) => setTimeout(r, 20))
      }
      throw new Error('ephemeral session did not start')
    })()
    const ephSid = ephConv.session.sessionId
    const ephProc = ephConv.session.process
    const ephDb = join(home, 'agy', 'conversations', `${ephSid}.db`)
    assert.equal(existsSync(ephDb), true)

    ephProc.stop()
    await streamDone
    assert.ok(streamErr, 'expected stream to fail when child process stopped')
    await ephProc.exited
    await new Promise((r) => setImmediate(r))
    assert.equal(existsSync(ephDb), false, 'crashed ephemeral DB must be cleaned after proc.exited')
  }

  // 2. dispose({ preserveArtifacts: true }) cleans in-flight ephemeral DB while preserving persistent DB.
  {
    const { runtime, home } = makeRuntime(t, { env: { FAKE_AGY_LOG: logFile } })
    await collect(
      runtime.stream({
        model: 'gemini-4-argon',
        sessionId: 'S-KEEP-PERSIST',
        system: 'Sys.',
        messages: [{ id: 'p1', role: 'user', content: [{ type: 'text', text: 'persist' }] }],
      }),
    )
    const persistSid = runtime.conversations.get('S-KEEP-PERSIST').session.sessionId
    const persistDb = join(home, 'agy', 'conversations', `${persistSid}.db`)

    const ephDone = collect(
      runtime.stream({
        model: 'gemini-4-argon',
        ephemeral: true,
        tools: [],
        messages: [{ id: 'e1', role: 'user', content: [{ type: 'text', text: 'WAIT_CANCEL' }] }],
      }),
    ).catch(() => {})
    const ephConv = await (async () => {
      for (let i = 0; i < 100; i++) {
        for (const conv of runtime.conversations.values()) {
          if (conv.ephemeral && conv.session && conv.turn) return conv
        }
        await new Promise((r) => setTimeout(r, 20))
      }
      throw new Error('ephemeral session did not start')
    })()
    const ephDb = join(home, 'agy', 'conversations', `${ephConv.session.sessionId}.db`)

    await runtime.dispose({ preserveArtifacts: true })
    await ephDone
    assert.equal(existsSync(ephDb), false, 'ephemeral DB must be removed even on preserveArtifacts: true')
    assert.equal(existsSync(persistDb), true, 'persistent DB must be preserved on preserveArtifacts: true')
  }
})

test('dispose({ preserveArtifacts: false }) defers deletion on hung stopAndWait timeout and cleans after exit', async (t) => {
  const { PassThrough } = await import('node:stream')
  const { mkdirSync } = await import('node:fs')
  const home = mkdtempSync(join(tmpdir(), 'pi-agy-hung-dispose-'))
  t.after(() => rmSync(home, { recursive: true, force: true }))

  const childExited = Promise.withResolvers()
  const runtime = new AntigravityRuntime({
    config: { ...DEFAULT_CONFIG, command: fakeAgy, home, requireDoorstop: false },
    spawnAcp: () => {
      const stdin = new PassThrough()
      const stdout = new PassThrough()
      stdin.on('data', (chunk) => {
        for (const line of String(chunk).split('\n').filter(Boolean)) {
          const req = JSON.parse(line)
          if (req.method === 'initialize') {
            stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { protocolVersion: 1, agentInfo: { name: 'fake', version: '1.5.29' } } })}\n`)
          } else if (req.method === 'session/new') {
            const convDir = join(home, 'agy', 'conversations')
            mkdirSync(convDir, { recursive: true })
            writeFileSync(join(convDir, 's-hung.db'), 'hung-db')
            stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { sessionId: 's-hung', configOptions: [{ id: 'model', options: [{ value: 'gemini-4-argon', name: 'Argon' }] }] } })}\n`)
          } else if (req.method === 'session/set_config_option') {
            stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { configOptions: [] } })}\n`)
          } else if (req.method === 'session/prompt') {
            stdout.write(`${JSON.stringify({ jsonrpc: '2.0', method: 'session/update', params: { sessionId: 's-hung', update: { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'ok' } } } })}\n`)
            stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { stopReason: 'end_turn' } })}\n`)
          }
        }
      })
      return {
        stdin,
        stdout,
        exited: childExited.promise,
        terminate() {},
        stderrTail: () => '',
      }
    },
    runCommand: async () => ({ code: 0, stdout: '1.5.29', stderr: '' }),
    log: { info: () => {}, warn: () => {} },
    onModelsChanged: () => {},
  })

  await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-HUNG',
      system: 'Sys.',
      messages: [{ id: 'u1', role: 'user', content: [{ type: 'text', text: 'hi' }] }],
    }),
  )
  const dbPath = join(home, 'agy', 'conversations', 's-hung.db')
  assert.equal(existsSync(dbPath), true)

  const proc = runtime.conversations.get('S-HUNG').session.process
  const stopWaitMock = t.mock.method(proc, 'stopAndWait', async () => {
    proc.stop()
  })
  try {
    await runtime.dispose({ preserveArtifacts: false })
  } finally {
    stopWaitMock.mock.restore()
  }
  assert.equal(proc.hasExited, false)
  assert.equal(existsSync(dbPath), true, 'DB must NOT be unlinked while child has not exited')

  childExited.resolve({ code: 0, signal: null })
  await proc.exited
  await new Promise((r) => setImmediate(r))
  assert.equal(existsSync(dbPath), false, 'deferred cleanup deletes DB once proc.exited resolves')
})

test('ephemeral abort hitting 2s closeSession timeout defers DB cleanup until exit', async (t) => {
  const logDir = mkdtempSync(join(tmpdir(), 'pi-agy-eph-closeto-'))
  t.after(() => rmSync(logDir, { recursive: true, force: true }))
  const logFile = join(logDir, 'prompts.jsonl')
  const { runtime, home } = makeRuntime(t, { env: { FAKE_AGY_LOG: logFile } })

  const closeMock = t.mock.method(AcpProcess.prototype, 'closeSession', () => new Promise(() => {}))
  const ac = new AbortController()
  const timer = setTimeout(() => ac.abort(), 80)
  let chunks
  try {
    chunks = await collect(
      runtime.stream({
        model: 'gemini-4-argon',
        ephemeral: true,
        tools: [],
        signal: ac.signal,
        messages: [{ id: 'u1', role: 'user', content: [{ type: 'text', text: 'WAIT_CANCEL' }] }],
      }),
    )
  } finally {
    clearTimeout(timer)
    closeMock.mock.restore()
  }
  assert.equal(chunks.at(-1)?.reason.kind, 'aborted')
  const sid = JSON.parse(readFileSync(logFile, 'utf8').trim()).session
  const dbPath = join(home, 'agy', 'conversations', `${sid}.db`)
  assert.equal(existsSync(dbPath), true, 'timed-out closeSession on abort must defer cleanup until process exit')
  await runtime.dispose()
  assert.equal(existsSync(dbPath), false)
})

test('openSessionWithTenant mid-open dispose cleans up opened session and captureCheckpoint preserves swept checkpoint', async (t) => {
  const { runtime, home } = makeRuntime(t)
  const origNewSession = AcpProcess.prototype.newSession
  const closedSids = []
  const origClose = AcpProcess.prototype.closeSession
  t.mock.method(AcpProcess.prototype, 'closeSession', async function (sid) {
    closedSids.push(sid)
    return origClose.call(this, sid)
  })
  let triggeredDispose = false
  t.mock.method(AcpProcess.prototype, 'newSession', async function (params, listener, timeoutMs) {
    const res = await origNewSession.call(this, params, listener, timeoutMs)
    if (!triggeredDispose) {
      triggeredDispose = true
      void runtime.dispose({ preserveArtifacts: false })
    }
    return res
  })

  await assert.rejects(
    () =>
      collect(
        runtime.stream({
          model: 'gemini-4-argon',
          sessionId: 'S-MID-DISPOSE',
          system: 'Sys.',
          messages: [{ id: 'u1', role: 'user', content: [{ type: 'text', text: 'hi' }] }],
        }),
      ),
    /disposed/,
  )
  await runtime.dispose()
  assert.equal(closedSids.length, 1)
  assert.equal(existsSync(join(home, 'agy', 'conversations', `${closedSids[0]}.db`)), false)

  // captureCheckpoint fallback when conv.session was cleared (e.g. idle-swept) with valid lastCleanCheckpoint DB.
  const { runtime: rt2, home: home2 } = makeRuntime(t)
  await collect(
    rt2.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-SWEPT-CP',
      system: 'Sys.',
      messages: [{ id: 'u1', role: 'user', content: [{ type: 'text', text: 'turn 1' }] }],
    }),
  )
  const conv2 = rt2.conversations.get('S-SWEPT-CP')
  const expectedSid = conv2.lastCleanCheckpoint.acpSessionId
  conv2.session = undefined
  assert.equal(rt2.checkpointedAcpIds.has(expectedSid), false)
  const captured = rt2.captureCheckpoint('S-SWEPT-CP')
  assert.equal(captured?.acpSessionId, expectedSid)
  assert.equal(rt2.checkpointedAcpIds.has(expectedSid), true)
  assert.equal(existsSync(join(home2, 'agy', 'conversations', `${expectedSid}.db`)), true)
})

test('externalized tools sidecar writes once lazily, slims checkpoint, validates legacy/sidecar restore, and fails closed on tamper/oversize/symlink', async (t) => {
  const logDir = mkdtempSync(join(tmpdir(), 'pi-agy-sidecar-rt-'))
  t.after(() => rmSync(logDir, { recursive: true, force: true }))
  const logFile = join(logDir, 'prompts.jsonl')
  const { runtime, home } = makeRuntime(t, { env: { FAKE_AGY_LOG: logFile } })
  const readLog = () =>
    readFileSync(logFile, 'utf8')
      .trim()
      .split('\n')
      .filter(Boolean)
      .map((l) => JSON.parse(l))

  const tools = [
    {
      name: 'bash',
      description: 'Run bash',
      parameters: { type: 'object', properties: { cmd: { type: 'string' } } },
    },
  ]
  const u1 = { id: 'u1', role: 'user', content: [{ type: 'text', text: 'turn 1' }] }
  const a1 = {
    id: 'a1',
    role: 'assistant',
    source: { kind: 'model', provider: 'antigravity-acp', model: 'gemini-4-argon' },
    content: [{ type: 'text', text: 'echo:turn 1' }],
  }

  await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-SIDECAR',
      system: 'Sys.',
      tools,
      messages: [u1],
    }),
  )
  const cp1 = runtime.captureCheckpoint('S-SIDECAR')
  assert.ok(cp1)
  assert.equal('advertisedTools' in cp1, false, 'slim checkpoint must omit inline advertisedTools')
  assert.match(cp1.toolsDigest ?? '', /^[0-9a-f]{24}$/)
  assert.equal(cp1.toolsDigest, digest(toBridgeTools(tools)))

  const sidecarPath = join(home, 'agy', 'conversations', `${cp1.acpSessionId}.tools.json`)
  assert.equal(existsSync(sidecarPath), true)
  assert.deepEqual(readSessionToolsSidecar(home, cp1.acpSessionId), toBridgeTools(tools))

  // Second clean turn / captureCheckpoint does not rewrite immutable sidecar.
  const ino1 = statSync(sidecarPath, { bigint: true }).ino
  await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-SIDECAR',
      system: 'Sys.',
      tools,
      messages: [u1, a1, { id: 'u2', role: 'user', content: [{ type: 'text', text: 'turn 2' }] }],
    }),
  )
  const cp2 = runtime.captureCheckpoint('S-SIDECAR')
  assert.ok(cp2)
  assert.equal(statSync(sidecarPath, { bigint: true }).ino, ino1)

  // parseSessionCheckpoint requires either advertisedTools or non-empty toolsDigest.
  assert.equal(
    parseSessionCheckpoint({
      version: 1,
      acpSessionId: 's1',
      lastStepIdx: 0,
      lastGenMetaIdx: 0,
      lastExecMetaIdx: -1,
      systemHash: 'h',
      knownIds: ['u1'],
      issuedIds: [],
      hasHistory: false,
    }),
    undefined,
  )
  assert.equal(
    parseSessionCheckpoint({
      version: 1,
      acpSessionId: 's1',
      lastStepIdx: 0,
      lastGenMetaIdx: 0,
      lastExecMetaIdx: -1,
      systemHash: 'h',
      knownIds: ['u1'],
      issuedIds: [],
      toolsDigest: '',
      hasHistory: false,
    }),
    undefined,
  )
  assert.equal(
    parseSessionCheckpoint({
      version: 1,
      acpSessionId: 's1',
      lastStepIdx: 0,
      lastGenMetaIdx: 0,
      lastExecMetaIdx: -1,
      systemHash: 'h',
      knownIds: ['u1'],
      issuedIds: [],
      advertisedTools: [{ name: '', description: 'bad', inputSchema: {} }],
      hasHistory: false,
    }),
    undefined,
  )
  assert.ok(parseSessionCheckpoint(JSON.parse(JSON.stringify(cp1))))

  // 1. Restore from sidecar succeeds via session/fork without replaying history.
  await runtime.resetConversation('S-SIDECAR', { preserveArtifacts: true })
  runtime.stageCheckpoint('S-SIDECAR', cp1)
  await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-SIDECAR',
      system: 'Sys.',
      tools,
      messages: [u1, a1, { id: 'u2b', role: 'user', content: [{ type: 'text', text: 'fork from sidecar' }] }],
    }),
  )
  assert.equal(readLog().at(-1).text.includes('<conversation_history>'), false)

  // 2. Legacy inline advertisedTools (without toolsDigest or .tools.json) remains readable and restorable.
  const legacyCp = parseSessionCheckpoint({
    version: 1,
    acpSessionId: cp1.acpSessionId,
    lastStepIdx: cp1.lastStepIdx,
    lastGenMetaIdx: cp1.lastGenMetaIdx,
    lastExecMetaIdx: cp1.lastExecMetaIdx,
    systemHash: cp1.systemHash,
    knownIds: cp1.knownIds,
    issuedIds: cp1.issuedIds,
    advertisedTools: toBridgeTools(tools),
    hasHistory: cp1.hasHistory,
  })
  assert.ok(legacyCp)
  const savedSidecar = readFileSync(sidecarPath, 'utf8')
  rmSync(sidecarPath)
  await runtime.resetConversation('S-SIDECAR', { preserveArtifacts: true })
  runtime.stageCheckpoint('S-SIDECAR', legacyCp)
  await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-SIDECAR',
      system: 'Sys.',
      tools,
      messages: [u1, a1, { id: 'u2leg', role: 'user', content: [{ type: 'text', text: 'legacy inline restore' }] }],
    }),
  )
  assert.equal(readLog().at(-1).text.includes('<conversation_history>'), false)

  // 3. Slim checkpoint fails closed to session/new when sidecar is missing, tampered, or >8 MiB.
  for (const [label, setup] of [
    ['missing', () => rmSync(sidecarPath, { force: true })],
    [
      'tampered',
      () =>
        writeFileSync(
          sidecarPath,
          JSON.stringify([{ name: 'other', description: 'Tampered', inputSchema: {} }]),
        ),
    ],
    [
      'oversized',
      () => writeFileSync(sidecarPath, ' '.repeat(MAX_TOOLS_SIDECAR_BYTES + 1)),
    ],
  ]) {
    setup()
    await runtime.resetConversation('S-SIDECAR', { preserveArtifacts: true })
    runtime.stageCheckpoint('S-SIDECAR', cp1)
    await collect(
      runtime.stream({
        model: 'gemini-4-argon',
        sessionId: 'S-SIDECAR',
        system: 'Sys.',
        tools,
        messages: [u1, a1, { id: `u-${label}`, role: 'user', content: [{ type: 'text', text: `fail-${label}` }] }],
      }),
    )
    assert.equal(
      readLog().at(-1).text.includes('<conversation_history>'),
      true,
      `${label} sidecar must fail closed to session/new`,
    )
    assert.equal(
      existsSync(join(home, 'agy', 'conversations', `${cp1.acpSessionId}.db`)),
      true,
      `${label} fallback must preserve source DB`,
    )
  }
  writeFileSync(sidecarPath, savedSidecar)

  // 4. Symlinked sidecar (when permitted) fails closed; junctioned conversations fails buildCheckpoint closed.
  const externalTools = join(logDir, 'external-tools.json')
  writeFileSync(externalTools, savedSidecar)
  let symlinkCreated = false
  try {
    rmSync(sidecarPath, { force: true })
    symlinkSync(externalTools, sidecarPath)
    symlinkCreated = true
  } catch (err) {
    if (process.platform !== 'win32' || err?.code !== 'EPERM') throw err
  }
  if (symlinkCreated) {
    await runtime.resetConversation('S-SIDECAR', { preserveArtifacts: true })
    runtime.stageCheckpoint('S-SIDECAR', cp1)
    await collect(
      runtime.stream({
        model: 'gemini-4-argon',
        sessionId: 'S-SIDECAR',
        system: 'Sys.',
        tools,
        messages: [u1, a1, { id: 'u-sym', role: 'user', content: [{ type: 'text', text: 'fail-symlink' }] }],
      }),
    )
    assert.equal(readLog().at(-1).text.includes('<conversation_history>'), true)
  }

  // buildCheckpoint fails closed if sidecar write fails (e.g. directory blocking target path).
  const { runtime: rtFail, home: homeFail } = makeRuntime(t)
  await collect(
    rtFail.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-FAIL-WRITE',
      system: 'Sys.',
      tools,
      messages: [u1],
    }),
  )
  const convFail = rtFail.conversations.get('S-FAIL-WRITE')
  convFail.session.toolsSidecarWritten = false
  const sidecarFailPath = join(
    homeFail,
    'agy',
    'conversations',
    `${convFail.session.sessionId}.tools.json`,
  )
  rmSync(sidecarFailPath, { force: true })
  mkdirSync(sidecarFailPath)
  assert.equal(rtFail.captureCheckpoint('S-FAIL-WRITE'), undefined)
})

test('live ownership markers protect dotted IDs, block cross-owner/same-proc fork & resume, hold across closeSession false, and keep forkedSid claimed across truncation', async (t) => {
  const logDir = mkdtempSync(join(tmpdir(), 'pi-agy-live-markers-'))
  t.after(() => rmSync(logDir, { recursive: true, force: true }))
  const logFile = join(logDir, 'prompts.jsonl')
  const { runtime, home } = makeRuntime(t, { env: { FAKE_AGY_LOG: logFile } })
  const readLog = () =>
    readFileSync(logFile, 'utf8')
      .trim()
      .split('\n')
      .filter(Boolean)
      .map((l) => JSON.parse(l))

  const u1 = { id: 'u1', role: 'user', content: [{ type: 'text', text: 'turn 1' }] }
  const a1 = {
    id: 'a1',
    role: 'assistant',
    source: { kind: 'model', provider: 'antigravity-acp', model: 'gemini-4-argon' },
    content: [{ type: 'text', text: 'echo:turn 1' }],
  }
  await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-LIVE',
      system: 'Sys.',
      messages: [u1],
    }),
  )
  const cp1 = runtime.captureCheckpoint('S-LIVE')
  assert.ok(cp1)
  const sid1 = cp1.acpSessionId
  assert.equal(hasAnyLiveSessionOwner(home, sid1), true)

  // Dotted sibling marker (e.g. `${sid1}.2`) must NOT block `sid1`.
  const otherInst = 'aaaaaaaaaaaaaaaa'
  assert.equal(claimLiveSession(home, `${sid1}.2`, otherInst), true)

  // Verify forkedSid stays claimed continuously across closeSession -> truncateSessionDb -> resumeSession.
  await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-LIVE',
      system: 'Sys.',
      messages: [u1, a1, { id: 'u2', role: 'user', content: [{ type: 'text', text: 'turn 2' }] }],
    }),
  )
  await runtime.resetConversation('S-LIVE', { preserveArtifacts: true })
  assert.equal(hasAnyLiveSessionOwner(home, sid1), false, 'resetConversation releases marker after closeSession')

  const verifyFork = checkExclusiveOpen(t, home, 'forkSession')
  const claimedDuringResume = []
  const origResume = AcpProcess.prototype.resumeSession
  const resumeSpy = t.mock.method(AcpProcess.prototype, 'resumeSession', async function (params, listener, timeoutMs) {
    claimedDuringResume.push(hasAnyLiveSessionOwner(home, params.sessionId))
    return origResume.call(this, params, listener, timeoutMs)
  })
  runtime.stageCheckpoint('S-LIVE', cp1)
  await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-LIVE',
      system: 'Sys.',
      messages: [u1, a1, { id: 'u2b', role: 'user', content: [{ type: 'text', text: 'forked branch' }] }],
    }),
  )
  resumeSpy.mock.restore()
  verifyFork()
  assert.equal(hasAnyLiveSessionOwner(home, sid1), false)
  assert.deepEqual(claimedDuringResume, [true], 'forkedSid must stay claimed across close -> truncate -> resume')
  assert.equal(readLog().at(-1).text.includes('<conversation_history>'), false)

  // Live sibling owner (same-PID different instanceId via second runtime) blocks restoreFromCheckpoint AND removeSessionArtifacts.
  const { runtime: runtime2 } = makeRuntime(t, { home, env: { FAKE_AGY_LOG: logFile } })
  const liveConv = runtime.conversations.get('S-LIVE')
  const forkedSid = liveConv.session.sessionId
  const forkedCp = runtime.captureCheckpoint('S-LIVE')
  assert.ok(forkedCp)
  runtime2.stageCheckpoint('S-LIVE-2', forkedCp)
  await collect(
    runtime2.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-LIVE-2',
      system: 'Sys.',
      messages: [u1, a1, { id: 'u2b', role: 'user', content: [{ type: 'text', text: 'forked branch' }] }, { id: 'a2b', role: 'assistant', source: { kind: 'model', provider: 'antigravity-acp', model: 'gemini-4-argon' }, content: [{ type: 'text', text: 'echo:forked branch' }] }, { id: 'u3', role: 'user', content: [{ type: 'text', text: 'blocked fork' }] }],
    }),
  )
  assert.equal(readLog().at(-1).text.includes('<conversation_history>'), true, 'sibling owner must fail closed to session/new')
  removeSessionArtifacts(home, forkedSid)
  assert.equal(existsSync(join(home, 'agy', 'conversations', `${forkedSid}.db`)), true)
  await runtime2.dispose()

  // Same-runtime another conversation holding targetSid blocks resumeSession too.
  runtime.resumableSessions.set('S-RES-BLOCKED', {
    sessionId: forkedSid,
    systemHash: forkedCp.systemHash,
    knownIds: forkedCp.knownIds,
    issuedIds: new Set(),
    advertisedTools: [],
    advertisedToolDigests: new Map(),
    knownTools: new Map(),
    model: 'gemini-4-argon',
    effort: 'high',
    metaFloorIdx: 0,
    hasHistory: false,
  })
  const resumed = await runtime.resumeSession(
    runtime.getOrCreateConversation('S-RES-BLOCKED'),
    runtime.resumableSessions.get('S-RES-BLOCKED'),
    [],
    liveConv.session.process,
    'Sys.',
  )
  assert.equal(resumed, false)
  runtime.conversations.delete('S-RES-BLOCKED')
  runtime.resumableSessions.delete('S-RES-BLOCKED')

  // Guard: failed close of oldSid === options.excludeSid throws in openSessionWithTenant and falls back to openFreshSessionBlocks.
  const closeFalseOnce = t.mock.method(AcpProcess.prototype, 'closeSession', async () => false)
  const forkSpy = t.mock.method(AcpProcess.prototype, 'forkSession')
  try {
    await collect(
      runtime.stream({
        model: 'gemini-4-argon',
        sessionId: 'S-LIVE',
        system: 'Sys.',
        tools: [{ name: 't', description: 'd', parameters: { type: 'object' } }],
        messages: [
          u1,
          a1,
          { id: 'u2-new', role: 'user', content: [{ type: 'text', text: 'excludeSid close fail' }] },
        ],
      }),
    )
    assert.equal(forkSpy.mock.callCount(), 0, 'failed close of excludeSid must NOT fork open session')
    assert.equal(readLog().at(-1).text.includes('<conversation_history>'), true)
    assert.equal(hasAnyLiveSessionOwner(home, forkedSid), true, 'unclosed oldSid remains claimed until proc exits')
    assert.equal(existsSync(join(home, 'agy', 'conversations', `${forkedSid}.db`)), true)
  } finally {
    closeFalseOnce.mock.restore()
    forkSpy.mock.restore()
  }

  // Markers stay held while proc.alive === false && !proc.hasExited, then release on proc.exited / dispose().
  const activeProc = runtime.conversations.get('S-LIVE').session.process
  const activeSid = runtime.conversations.get('S-LIVE').session.sessionId
  activeProc.stop()
  assert.equal(activeProc.alive, false)
  assert.equal(activeProc.hasExited, false)
  assert.equal(hasAnyLiveSessionOwner(home, activeSid), true, 'marker stays held until proc.hasExited')
  await activeProc.exited
  await new Promise((r) => setImmediate(r))
  assert.equal(hasAnyLiveSessionOwner(home, activeSid), false, 'marker released after proc.exited')
  assert.equal(hasAnyLiveSessionOwner(home, forkedSid), false, 'unclosed oldSid released after proc.exited')

  await runtime.dispose()
  const liveFiles = readdirSync(join(home, 'live')).filter((n) => !n.startsWith(`${sid1}.2.`))
  assert.deepEqual(liveFiles, [])
})

test('restoreFromCheckpoint mid-restore crash cleans forkedSid.db, dead-proc buffered reply leaks no marker, and dropped uncheckpointed resumables defer until exit', async (t) => {
  const { PassThrough } = await import('node:stream')

  // 1. Mid-restore crash after forkSession leaves no leaked forkedSid.db even after releaseClaimedForProc ran.
  {
    const home = mkdtempSync(join(tmpdir(), 'pi-agy-midcrash-'))
    t.after(() => rmSync(home, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 }))
    let phase = 'turn1'
    const runtime = new AntigravityRuntime({
      config: { ...DEFAULT_CONFIG, command: fakeAgy, home, requireDoorstop: false },
      spawnAcp: () => {
        const stdin = new PassThrough()
        const stdout = new PassThrough()
        const procExited = Promise.withResolvers()
        stdin.on('data', (chunk) => {
          for (const line of String(chunk).split('\n').filter(Boolean)) {
            const req = JSON.parse(line)
            if (req.method === 'initialize') {
              stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { protocolVersion: 1, agentInfo: { name: 'fake', version: '1.5.29' } } })}\n`)
            } else if (req.method === 'session/new') {
              const sid = phase === 'turn1' ? 's-src' : 's-fresh'
              const convDir = join(home, 'agy', 'conversations')
              mkdirSync(convDir, { recursive: true })
              const db = new DatabaseSync(join(convDir, `${sid}.db`))
              db.exec('CREATE TABLE IF NOT EXISTS steps (idx INTEGER PRIMARY KEY, step_type INTEGER, step_payload BLOB)')
              db.exec('INSERT OR REPLACE INTO steps (idx, step_type, step_payload) VALUES (0, 1, zeroblob(0))')
              db.close()
              stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { sessionId: sid, configOptions: [{ id: 'model', options: [{ value: 'gemini-4-argon', name: 'Argon' }] }] } })}\n`)
            } else if (req.method === 'session/fork') {
              const convDir = join(home, 'agy', 'conversations')
              const db = new DatabaseSync(join(convDir, 's-forked-crash.db'))
              db.exec('CREATE TABLE IF NOT EXISTS steps (idx INTEGER PRIMARY KEY, step_type INTEGER, step_payload BLOB)')
              db.exec('INSERT OR REPLACE INTO steps (idx, step_type, step_payload) VALUES (0, 1, zeroblob(0))')
              db.exec('INSERT OR REPLACE INTO steps (idx, step_type, step_payload) VALUES (1, 1, zeroblob(0))')
              db.close()
              stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { sessionId: 's-forked-crash', configOptions: [] } })}\n`)
            } else if (req.method === 'session/close') {
              if (phase === 'fork') {
                // Crash child right during closeSession before truncation!
                procExited.resolve({ code: 1, signal: null })
              } else {
                stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: {} })}\n`)
              }
            } else if (req.method === 'session/set_config_option') {
              stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { configOptions: [] } })}\n`)
            } else if (req.method === 'session/prompt') {
              const sid = req.params?.sessionId
              stdout.write(
                `${JSON.stringify({
                  jsonrpc: '2.0',
                  method: 'session/update',
                  params: {
                    sessionId: sid,
                    update: {
                      sessionUpdate: 'agent_message_chunk',
                      content: { type: 'text', text: 'ok' },
                    },
                  },
                })}\n`,
              )
              stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { stopReason: 'end_turn' } })}\n`)
            }
          }
        })
        return {
          stdin,
          stdout,
          exited: procExited.promise,
          terminate() {
            procExited.resolve({ code: 0, signal: null })
          },
          stderrTail: () => '',
        }
      },
      runCommand: async () => ({ code: 0, stdout: '1.5.29', stderr: '' }),
      log: { info: () => {}, warn: () => {} },
      onModelsChanged: () => {},
    })

    const u1 = { id: 'u1', role: 'user', content: [{ type: 'text', text: 't1' }] }
    const a1 = { id: 'a1', role: 'assistant', source: { kind: 'model', provider: 'antigravity-acp', model: 'gemini-4-argon' }, content: [{ type: 'text', text: 'r1' }] }
    await collect(runtime.stream({ model: 'gemini-4-argon', sessionId: 'S-CRASH-FORK', system: 'Sys.', messages: [u1] }))
    const cp = runtime.captureCheckpoint('S-CRASH-FORK')
    assert.ok(cp)
    await runtime.resetConversation('S-CRASH-FORK', { preserveArtifacts: true })

    phase = 'fork'
    runtime.stageCheckpoint('S-CRASH-FORK', cp)
    await collect(
      runtime.stream({
        model: 'gemini-4-argon',
        sessionId: 'S-CRASH-FORK',
        system: 'Sys.',
        messages: [u1, a1, { id: 'u2', role: 'user', content: [{ type: 'text', text: 'after crash' }] }],
      }),
    )
    assert.equal(existsSync(join(home, 'agy', 'conversations', 's-forked-crash.db')), false, 'crashed fork DB must be deleted')
    assert.equal(hasAnyLiveSessionOwner(home, 's-forked-crash'), false)
    await runtime.dispose()
  }

  // 2. Buffered session/new reply after proc.hasExited throws and writes no live marker.
  {
    const home = mkdtempSync(join(tmpdir(), 'pi-agy-bufreply-'))
    t.after(() => rmSync(home, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 }))
    const childExited = Promise.withResolvers()
    const runtime = new AntigravityRuntime({
      config: { ...DEFAULT_CONFIG, command: fakeAgy, home, requireDoorstop: false },
      spawnAcp: () => {
        const stdin = new PassThrough()
        const stdout = new PassThrough()
        stdin.on('data', (chunk) => {
          for (const line of String(chunk).split('\n').filter(Boolean)) {
            const req = JSON.parse(line)
            if (req.method === 'initialize') {
              stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { protocolVersion: 1 } })}\n`)
            } else if (req.method === 'session/new') {
              stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { sessionId: 's-dead-reply' } })}\n`)
              childExited.resolve({ code: 0, signal: null })
            }
          }
        })
        return { stdin, stdout, exited: childExited.promise, terminate() {}, stderrTail: () => '' }
      },
      runCommand: async () => ({ code: 0, stdout: '1.5.29', stderr: '' }),
      log: { info: () => {}, warn: () => {} },
      onModelsChanged: () => {},
    })
    await assert.rejects(
      () =>
        collect(
          runtime.stream({
            model: 'gemini-4-argon',
            sessionId: 'S-DEAD-REPLY',
            system: 'Sys.',
            messages: [{ id: 'u1', role: 'user', content: [{ type: 'text', text: 'hi' }] }],
          }),
        ),
      /exited|closed|unavailable/i,
    )
    assert.equal(runtime.conversations.get('S-DEAD-REPLY')?.session, undefined)
    assert.equal(hasAnyLiveSessionOwner(home, 's-dead-reply'), false)
    await runtime.dispose()
  }

  // 3. Dropping an uncheckpointed resumable session while claiming proc has not exited defers cleanup until proc.exited.
  {
    const { runtime, home } = makeRuntime(t)
    await collect(
      runtime.stream({
        model: 'gemini-4-argon',
        sessionId: 'S-DROP-DEFER',
        system: 'Sys. A',
        messages: [{ id: 'u1', role: 'user', content: [{ type: 'text', text: 'turn 1' }] }],
      }),
    )
    const conv = runtime.conversations.get('S-DROP-DEFER')
    const sid = conv.session.sessionId
    const proc = conv.session.process
    const closeFalse = t.mock.method(proc, 'closeSession', async () => false)
    await runtime.parkOrCloseIdleSession(conv)
    closeFalse.mock.restore()

    // closeSession returned false: marker still held, so parkOrCloseIdleSession deferred cleanup instead of parking.
    assert.equal(hasAnyLiveSessionOwner(home, sid), true)
    assert.equal(existsSync(join(home, 'agy', 'conversations', `${sid}.db`)), true)

    // Also test resumable session dropped when systemHash mismatches while proc still claims sid.
    runtime.resumableSessions.set('S-RES-DROP', {
      sessionId: sid,
      systemHash: 'old-hash',
      knownIds: ['u1'],
      issuedIds: new Set(),
      advertisedTools: [],
      advertisedToolDigests: new Map(),
      knownTools: new Map(),
      model: 'gemini-4-argon',
      effort: 'high',
      metaFloorIdx: 0,
      hasHistory: false,
    })
    runtime.dropResumableSession('S-RES-DROP', false)
    assert.equal(existsSync(join(home, 'agy', 'conversations', `${sid}.db`)), true)
    await runtime.dispose()
    assert.equal(existsSync(join(home, 'agy', 'conversations', `${sid}.db`)), false)
  }
})

test('partial output + network step_type=17 rolls back SQLite in-place (Turn 1 and Turn 2) without session/new rebuild', async (t) => {
  const logFile = join(mkdtempSync(join(tmpdir(), 'pi-agy-rb-prompt-')), 'prompts.jsonl')
  t.after(() => rmSync(dirname(logFile), { recursive: true, force: true }))
  const { runtime, home } = makeRuntime(t, { env: { FAKE_AGY_LOG: logFile } })

  // Turn 1 partial output + network error -> rolls back to (-1,-1,-1) with knownIds=[] and resumes in-place.
  await assert.rejects(
    () =>
      collect(
        runtime.stream({
          model: 'gemini-4-argon',
          sessionId: 'S-RB-1',
          system: 'Sys.',
          messages: [
            {
              id: 'u1',
              role: 'user',
              content: [
                {
                  type: 'text',
                  text: [
                    'SAY partial turn 1 answer',
                    'STEP 15 partial-planner',
                    'STEP 17 read tcp: connection reset by peer',
                    'STOP end_turn',
                  ].join('\n'),
                },
              ],
            },
          ],
        }),
      ),
    (err) => err?.code === 'TRANSPORT' && /network error/i.test(err.message),
  )

  const conv = runtime.conversations.get('S-RB-1')
  const sid1 = conv.session.sessionId
  assert.equal(conv.needsRebuild, false)
  assert.deepEqual(conv.knownIds, [])
  assert.equal(conv.failedTurn?.mode, 'prompt')
  assert.deepEqual(conv.failedTurn?.rollbackCursors, {
    lastStepIdx: -1,
    lastGenMetaIdx: -1,
    lastExecMetaIdx: -1,
  })

  // Retry Turn 1: resumes the SAME sessionId in-place after truncating DB, zero <conversation_history>.
  const chunks1 = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-RB-1',
      system: 'Sys.',
      messages: [{ id: 'u1', role: 'user', content: [{ type: 'text', text: 'clean turn 1' }] }],
    }),
  )
  assert.equal(chunks1.at(-1)?.reason.kind, 'stop')
  assert.equal(conv.session.sessionId, sid1)
  assert.equal(hasAnyLiveSessionOwner(home, sid1), true)
  assert.equal(conv.failedTurn, undefined)

  // Turn 2 partial output + EOF error -> rolls back to Turn 1's lastStepIdx and resumes in-place.
  const turn1StepIdx = readSessionCursors(home, sid1).lastStepIdx
  assert.ok(turn1StepIdx >= 0)
  await assert.rejects(
    () =>
      collect(
        runtime.stream({
          model: 'gemini-4-argon',
          sessionId: 'S-RB-1',
          system: 'Sys.',
          messages: [
            { id: 'u1', role: 'user', content: [{ type: 'text', text: 'clean turn 1' }] },
            {
              id: 'a1',
              role: 'assistant',
              source: { kind: 'model', provider: 'antigravity-acp' },
              content: [{ type: 'text', text: 'ok 1' }],
            },
            {
              id: 'u2',
              role: 'user',
              content: [
                {
                  type: 'text',
                  text: [
                    'SAY half of turn 2',
                    'STEP 15 partial-t2',
                    'STEP 17 unexpected EOF',
                    'STOP end_turn',
                  ].join('\n'),
                },
              ],
            },
          ],
        }),
      ),
    (err) => err?.code === 'TRANSPORT' && /network error/i.test(err.message),
  )
  assert.equal(conv.needsRebuild, false)
  assert.equal(conv.failedTurn?.rollbackCursors?.lastStepIdx, turn1StepIdx)

  const chunks2 = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-RB-1',
      system: 'Sys.',
      messages: [
        { id: 'u1', role: 'user', content: [{ type: 'text', text: 'clean turn 1' }] },
        {
          id: 'a1',
          role: 'assistant',
          source: { kind: 'model', provider: 'antigravity-acp' },
          content: [{ type: 'text', text: 'ok 1' }],
        },
        { id: 'u2', role: 'user', content: [{ type: 'text', text: 'clean turn 2' }] },
      ],
    }),
  )
  assert.equal(chunks2.at(-1)?.reason.kind, 'stop')
  assert.equal(conv.session.sessionId, sid1)

  const entries = readFileSync(logFile, 'utf8')
    .trim()
    .split('\n')
    .map((l) => JSON.parse(l))
  assert.equal(entries.at(-1).session, sid1)
  assert.ok(!entries.at(-1).text.includes('<conversation_history>'))
  assert.ok(entries.at(-1).text.includes('clean turn 2'))
})

test('parked tool delivery partial output + network error rolls back to MCP_TOOL boundary and preserves mode across consecutive retries', async (t) => {
  const logFile = join(mkdtempSync(join(tmpdir(), 'pi-agy-rb-tool-')), 'prompts.jsonl')
  t.after(() => rmSync(dirname(logFile), { recursive: true, force: true }))
  const { runtime, home } = makeRuntime(t, { env: { FAKE_AGY_LOG: logFile } })
  const tools = [
    {
      name: 'bash',
      description: 'Run bash',
      parameters: { type: 'object', properties: { cmd: { type: 'string' } } },
    },
  ]

  // Turn 1a: emit tool call; fake-agy writes STEP 132 (MCP_TOOL), then after delivery writes SAY + STEP 15 + STEP 17.
  const u1 = {
    id: 'u1',
    role: 'user',
    content: [
      {
        type: 'text',
        text: [
          'CALL bash {"cmd":"ls"}',
          'SAY partial post-tool reply',
          'STEP 15 partial-after-tool',
          'STEP 17 http2: client connection lost',
          'STOP end_turn',
        ].join('\n'),
      },
    ],
  }
  const chunks1a = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-RB-TOOL',
      system: 'Sys.',
      tools,
      messages: [u1],
    }),
  )
  const toolCallBlock = chunks1a.find(
    (c) => c.type === 'block-end' && c.block.type === 'tool-call',
  )?.block
  assert.ok(toolCallBlock)

  const conv = runtime.conversations.get('S-RB-TOOL')
  const sid = conv.session.sessionId
  const preDeliverStepIdx = readSessionCursors(home, sid).lastStepIdx

  const msgsAfterTool = [
    u1,
    {
      id: 'a1-tc',
      role: 'assistant',
      source: { kind: 'model', provider: 'antigravity-acp' },
      content: [toolCallBlock],
    },
    {
      id: 'tr1',
      role: 'tool',
      toolCallId: toolCallBlock.id,
      toolName: 'bash',
      content: [{ type: 'text', text: 'file1.txt' }],
    },
  ]

  // Turn 1b: deliver tool result -> partial output + network error!
  await assert.rejects(
    () =>
      collect(
        runtime.stream({
          model: 'gemini-4-argon',
          sessionId: 'S-RB-TOOL',
          system: 'Sys.',
          tools,
          messages: msgsAfterTool,
        }),
      ),
    (err) => err?.code === 'TRANSPORT' && /network error/i.test(err.message),
  )

  assert.equal(conv.needsRebuild, false)
  assert.equal(conv.failedTurn?.mode, 'parked-delivery')
  assert.equal(conv.failedTurn?.rollbackCursors?.lastStepIdx, preDeliverStepIdx)

  // Retry #1 also fails halfway through output (simulate by intercepting prompt once with STEP 17).
  const origPrompt = AcpProcess.prototype.prompt
  let retryCount = 0
  const promptMock = t.mock.method(
    AcpProcess.prototype,
    'prompt',
    async function (sessionId, blocks) {
      retryCount++
      if (retryCount === 1) {
        return origPrompt.call(this, sessionId, [
          {
            type: 'text',
            text: [
              'SAY partial retry 1',
              'STEP 15 partial-retry-1',
              'STEP 17 wsarecv: connection reset',
              'STOP end_turn',
            ].join('\n'),
          },
        ])
      }
      return origPrompt.call(this, sessionId, blocks)
    },
  )

  try {
    await assert.rejects(
      () =>
        collect(
          runtime.stream({
            model: 'gemini-4-argon',
            sessionId: 'S-RB-TOOL',
            system: 'Sys.',
            tools,
            messages: msgsAfterTool,
          }),
        ),
      (err) => err?.code === 'TRANSPORT',
    )
    // Consecutive retry failure MUST preserve mode === 'parked-delivery' and same session!
    assert.equal(conv.session.sessionId, sid)
    assert.equal(conv.needsRebuild, false)
    assert.equal(conv.failedTurn?.mode, 'parked-delivery')
    assert.ok(conv.failedTurn?.rollbackCursors !== undefined)

    // Retry #2 succeeds on the SAME sessionId with RETRY_TOOL_CONTINUATION_PROMPT and zero <conversation_history>!
    const chunksFinal = await collect(
      runtime.stream({
        model: 'gemini-4-argon',
        sessionId: 'S-RB-TOOL',
        system: 'Sys.',
        tools,
        messages: msgsAfterTool,
      }),
    )
    assert.equal(chunksFinal.at(-1)?.reason.kind, 'stop')
    assert.equal(conv.session.sessionId, sid)
    assert.equal(conv.failedTurn, undefined)
  } finally {
    promptMock.mock.restore()
  }

  const entries = readFileSync(logFile, 'utf8')
    .trim()
    .split('\n')
    .map((l) => JSON.parse(l))
  assert.equal(entries.at(-1).session, sid)
  assert.equal(entries.at(-1).text, 'Continue from the latest tool results.')
})

test('user follow-up after mode=prompt rollback does not drop the failed user prompt, and checkpointed/resumable/corrupt/poisoned paths behave safely', async (t) => {
  const logFile = join(mkdtempSync(join(tmpdir(), 'pi-agy-rb-edge-')), 'prompts.jsonl')
  t.after(() => rmSync(dirname(logFile), { recursive: true, force: true }))
  const { runtime, home } = makeRuntime(t, { env: { FAKE_AGY_LOG: logFile } })

  // 1. User follow-up after mode=prompt rollback must NOT drop u2.
  await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-EDGE',
      system: 'Sys.',
      messages: [{ id: 'u1', role: 'user', content: [{ type: 'text', text: 'turn 1' }] }],
    }),
  )
  await assert.rejects(
    () =>
      collect(
        runtime.stream({
          model: 'gemini-4-argon',
          sessionId: 'S-EDGE',
          system: 'Sys.',
          messages: [
            { id: 'u1', role: 'user', content: [{ type: 'text', text: 'turn 1' }] },
            {
              id: 'a1',
              role: 'assistant',
              source: { kind: 'model', provider: 'antigravity-acp' },
              content: [{ type: 'text', text: 'reply 1' }],
            },
            {
              id: 'u2',
              role: 'user',
              content: [
                {
                  type: 'text',
                  text: 'SAY partial\nSTEP 15 p2\nSTEP 17 unexpected EOF\nSTOP end_turn',
                },
              ],
            },
          ],
        }),
      ),
    (err) => err?.code === 'TRANSPORT',
  )
  // User sends follow-up u3 instead of retrying u2 directly.
  await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-EDGE',
      system: 'Sys.',
      messages: [
        { id: 'u1', role: 'user', content: [{ type: 'text', text: 'turn 1' }] },
        {
          id: 'a1',
          role: 'assistant',
          source: { kind: 'model', provider: 'antigravity-acp' },
          content: [{ type: 'text', text: 'reply 1' }],
        },
        { id: 'u2', role: 'user', content: [{ type: 'text', text: 'IMPORTANT_U2_CONTENT' }] },
        {
          id: 'a2-err',
          role: 'assistant',
          source: { kind: 'model', provider: 'other-provider' },
          content: [{ type: 'text', text: 'partial' }],
        },
        { id: 'u3', role: 'user', content: [{ type: 'text', text: 'follow-up u3' }] },
      ],
    }),
  )
  const edgeEntries = readFileSync(logFile, 'utf8')
    .trim()
    .split('\n')
    .map((l) => JSON.parse(l))
  assert.ok(edgeEntries.at(-1).text.includes('IMPORTANT_U2_CONTENT'))
  assert.ok(edgeEntries.at(-1).text.includes('follow-up u3'))

  // 2. Checkpointed session (checkpointedAcpIds.has(sid)) uses fork fallback instead of mutating original DB.
  const convEdge = runtime.conversations.get('S-EDGE')
  const cp = runtime.captureCheckpoint('S-EDGE')
  assert.ok(cp)
  const cpSid = cp.acpSessionId
  assert.equal(runtime.checkpointedAcpIds.has(cpSid), true)
  const cpStepBefore = readSessionCursors(home, cpSid).lastStepIdx
  await assert.rejects(
    () =>
      collect(
        runtime.stream({
          model: 'gemini-4-argon',
          sessionId: 'S-EDGE',
          system: 'Sys.',
          messages: [
            { id: 'u1', role: 'user', content: [{ type: 'text', text: 'turn 1' }] },
            {
              id: 'a1',
              role: 'assistant',
              source: { kind: 'model', provider: 'antigravity-acp' },
              content: [{ type: 'text', text: 'reply 1' }],
            },
            { id: 'u2', role: 'user', content: [{ type: 'text', text: 'IMPORTANT_U2_CONTENT' }] },
            {
              id: 'a2-err',
              role: 'assistant',
              source: { kind: 'model', provider: 'other-provider' },
              content: [{ type: 'text', text: 'partial' }],
            },
            { id: 'u3', role: 'user', content: [{ type: 'text', text: 'follow-up u3' }] },
            {
              id: 'a3',
              role: 'assistant',
              source: { kind: 'model', provider: 'antigravity-acp' },
              content: [{ type: 'text', text: 'reply 3' }],
            },
            {
              id: 'u4',
              role: 'user',
              content: [
                {
                  type: 'text',
                  text: 'SAY partial u4\nSTEP 15 p4\nSTEP 17 unexpected EOF\nSTOP end_turn',
                },
              ],
            },
          ],
        }),
      ),
    (err) => err?.code === 'TRANSPORT',
  )
  await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-EDGE',
      system: 'Sys.',
      messages: [
        { id: 'u1', role: 'user', content: [{ type: 'text', text: 'turn 1' }] },
        {
          id: 'a1',
          role: 'assistant',
          source: { kind: 'model', provider: 'antigravity-acp' },
          content: [{ type: 'text', text: 'reply 1' }],
        },
        { id: 'u2', role: 'user', content: [{ type: 'text', text: 'IMPORTANT_U2_CONTENT' }] },
        {
          id: 'a2-err',
          role: 'assistant',
          source: { kind: 'model', provider: 'other-provider' },
          content: [{ type: 'text', text: 'partial' }],
        },
        { id: 'u3', role: 'user', content: [{ type: 'text', text: 'follow-up u3' }] },
        {
          id: 'a3',
          role: 'assistant',
          source: { kind: 'model', provider: 'antigravity-acp' },
          content: [{ type: 'text', text: 'reply 3' }],
        },
        { id: 'u4', role: 'user', content: [{ type: 'text', text: 'retry u4' }] },
      ],
    }),
  )
  assert.notEqual(convEdge.session.sessionId, cpSid, 'checkpointed session must fork instead of mutating in-place')
  assert.ok(readSessionCursors(home, cpSid).lastStepIdx >= cpStepBefore)

  // 3. Parked resumableSessions entry with rollbackCursors truncates before a single resumeSession.
  const resumeSpy = t.mock.method(AcpProcess.prototype, 'resumeSession')
  try {
    await collect(
      runtime.stream({
        model: 'gemini-4-argon',
        sessionId: 'S-RES-RB',
        system: 'Sys.',
        messages: [{ id: 'u1', role: 'user', content: [{ type: 'text', text: 'res turn 1' }] }],
      }),
    )
    const convRes = runtime.conversations.get('S-RES-RB')
    const resSid = convRes.session.sessionId
    await assert.rejects(
      () =>
        collect(
          runtime.stream({
            model: 'gemini-4-argon',
            sessionId: 'S-RES-RB',
            system: 'Sys.',
            messages: [
              { id: 'u1', role: 'user', content: [{ type: 'text', text: 'res turn 1' }] },
              {
                id: 'a1',
                role: 'assistant',
                source: { kind: 'model', provider: 'antigravity-acp' },
                content: [{ type: 'text', text: 'ok' }],
              },
              {
                id: 'u2',
                role: 'user',
                content: [
                  {
                    type: 'text',
                    text: 'SAY partial\nSTEP 15 p2\nSTEP 17 unexpected EOF\nSTOP end_turn',
                  },
                ],
              },
            ],
          }),
        ),
      (err) => err?.code === 'TRANSPORT',
    )
    await runtime.parkOrCloseIdleSession(convRes)
    assert.ok(runtime.resumableSessions.get('S-RES-RB')?.failedTurn?.rollbackCursors)
    const callsBefore = resumeSpy.mock.callCount()
    await collect(
      runtime.stream({
        model: 'gemini-4-argon',
        sessionId: 'S-RES-RB',
        system: 'Sys.',
        messages: [
          { id: 'u1', role: 'user', content: [{ type: 'text', text: 'res turn 1' }] },
          {
            id: 'a1',
            role: 'assistant',
            source: { kind: 'model', provider: 'antigravity-acp' },
            content: [{ type: 'text', text: 'ok' }],
          },
          { id: 'u2', role: 'user', content: [{ type: 'text', text: 'res retry u2' }] },
        ],
      }),
    )
    assert.equal(resumeSpy.mock.callCount() - callsBefore, 1, 'must resume exactly once after truncating')
    assert.equal(convRes.session.sessionId, resSid)
  } finally {
    resumeSpy.mock.restore()
  }

  // 4. poisonedSignature still forces needsRebuild = true (never rolls back poisoned session).
  await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-POISON',
      system: 'Sys.',
      messages: [{ id: 'u1', role: 'user', content: [{ type: 'text', text: 'p1' }] }],
    }),
  )
  await assert.rejects(
    () =>
      collect(
        runtime.stream({
          model: 'gemini-4-argon',
          sessionId: 'S-POISON',
          system: 'Sys.',
          messages: [
            { id: 'u1', role: 'user', content: [{ type: 'text', text: 'p1' }] },
            {
              id: 'a1',
              role: 'assistant',
              source: { kind: 'model', provider: 'antigravity-acp' },
              content: [{ type: 'text', text: 'r1' }],
            },
            {
              id: 'u2',
              role: 'user',
              content: [
                {
                  type: 'text',
                  text: 'SAY partial\nSTEP 17 HTTP 400: messages.1.content.0.thinking.signature: Field required\nSTOP end_turn',
                },
              ],
            },
          ],
        }),
      ),
    /thinking signature/i,
  )
  const convPoison = runtime.conversations.get('S-POISON')
  assert.equal(convPoison.poisonedSignature, true)
  assert.equal(convPoison.needsRebuild, true)
  assert.equal(convPoison.failedTurn, undefined)

  // 5. Corrupt DB with empty end_turn surfaces retryable EMPTY_RESPONSE with no advancement.
  await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-CORRUPT',
      system: 'Sys.',
      messages: [{ id: 'u1', role: 'user', content: [{ type: 'text', text: 'c1' }] }],
    }),
  )
  const convCorrupt = runtime.conversations.get('S-CORRUPT')
  const origCorruptSid = convCorrupt.session.sessionId
  const priorKnownIds = [...convCorrupt.knownIds]
  const priorCheckpoint = convCorrupt.lastCleanCheckpoint
  const corruptSid = 'corrupt-db-sid'
  const corruptDbPath = join(home, 'agy', 'conversations', `${corruptSid}.db`)
  writeFileSync(corruptDbPath, 'not-a-sqlite-db')
  convCorrupt.session.sessionId = corruptSid
  const emptyPromptMock = t.mock.method(
    AcpProcess.prototype,
    'prompt',
    async () => ({ stopReason: 'end_turn' }),
  )
  try {
    await assert.rejects(
      () =>
        collect(
          runtime.stream({
            model: 'gemini-4-argon',
            sessionId: 'S-CORRUPT',
            system: 'Sys.',
            messages: [
              { id: 'u1', role: 'user', content: [{ type: 'text', text: 'c1' }] },
              {
                id: 'a1',
                role: 'assistant',
                source: { kind: 'model', provider: 'antigravity-acp' },
                content: [{ type: 'text', text: 'r1' }],
              },
              { id: 'u2', role: 'user', content: [{ type: 'text', text: 'c2' }] },
            ],
          }),
        ),
      (err) => err?.code === 'EMPTY_RESPONSE' && err?.disposition === 'transient',
    )
    assert.deepEqual(convCorrupt.knownIds, priorKnownIds)
    assert.equal(convCorrupt.lastCleanCheckpoint?.acpSessionId, priorCheckpoint?.acpSessionId)
  } finally {
    convCorrupt.session.sessionId = origCorruptSid
    emptyPromptMock.mock.restore()
  }
})

test('lossless multimodal replay preserves user and tool result images, partial assistant order, and explicit tool continuation', async (t) => {
  const { runtime } = makeRuntime(t)
  const promptSpy = t.mock.method(AcpProcess.prototype, 'prompt')

  const u1 = { id: 'u1', role: 'user', content: [{ type: 'text', text: 'setup' }] }
  const a1 = {
    id: 'a1',
    role: 'assistant',
    source: { kind: 'model', provider: 'antigravity-acp' },
    content: [{ type: 'text', text: 'ready' }],
  }
  await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-MM-REPLAY',
      system: 'Sys.',
      messages: [u1],
    }),
  )
  const cp1 = runtime.captureCheckpoint('S-MM-REPLAY')
  assert.ok(cp1)

  // Replay after checkpoint with failed multimodal U2 -> preserved partial -> U3
  const u2 = {
    id: 'u2',
    role: 'user',
    content: [
      { type: 'text', text: 'inspect screen' },
      { type: 'image', data: 'VTJfSU1H', mimeType: 'image/png' },
    ],
  }
  const a2Partial = {
    id: 'a2-partial',
    role: 'assistant',
    source: { kind: 'model', provider: 'other-provider' },
    content: [{ type: 'text', text: 'partial observation' }],
  }
  const u3 = {
    id: 'u3',
    role: 'user',
    content: [{ type: 'text', text: 'finish up' }],
  }

  // Trigger checkpoint restore via a fresh runtime staging cp1.
  const home = runtime.status().home
  await runtime.dispose({ preserveArtifacts: true })
  const { runtime: runtime2 } = makeRuntime(t, { home })
  try {
    runtime2.stageCheckpoint('S-MM-REPLAY', cp1)

    await collect(
      runtime2.stream({
        model: 'gemini-4-argon',
        sessionId: 'S-MM-REPLAY',
        system: 'Sys.',
        messages: [u1, a1, u2, a2Partial, u3],
      }),
    )

    const replayBlocks = promptSpy.mock.calls.at(-1).arguments[1]
    assert.deepEqual(replayBlocks, [
      {
        type: 'text',
        text: 'The <conversation_history> block below summarizes the turns since your last checkpoint; continue from the latest user input.\n\n',
      },
      { type: 'text', text: '<conversation_history>\n<user>\ninspect screen\n' },
      { type: 'image', data: 'VTJfSU1H', mimeType: 'image/png' },
      {
        type: 'text',
        text: '\n</user>\n\n<assistant>\npartial observation\n</assistant>\n</conversation_history>\n\n',
      },
      { type: 'text', text: 'finish up' },
    ])

    // Fresh opening ending at a complete tool-result group containing an image emits
    // lossless <tool_result> image blocks + EMPTY_INPUT_CONTINUATION.
    const tc = {
      type: 'tool-call',
      id: 'call-img-1',
      name: 'screenshot',
      arguments: '{}',
    }
    const aTool = {
      id: 'a-tool',
      role: 'assistant',
      source: { kind: 'model', provider: 'antigravity-acp' },
      content: [tc],
    }
    const tImg = {
      id: 't-img',
      role: 'tool',
      toolCallId: 'call-img-1',
      content: [
        { type: 'text', text: 'captured' },
        { type: 'image', data: 'VE9PTF9JTUc=', mimeType: 'image/webp' },
      ],
    }
    await collect(
      runtime2.stream({
        model: 'gemini-4-argon',
        sessionId: 'S-MM-TOOL',
        system: 'Sys.',
        messages: [u1, aTool, tImg],
      }),
    )
    const toolReplayBlocks = promptSpy.mock.calls.at(-1).arguments[1]
    assert.deepEqual(toolReplayBlocks, [
      {
        type: 'text',
        text: '<conversation_history>\n<user>\nsetup\n</user>\n\n<tool_call id="call-img-1" name="screenshot">\n{}\n</tool_call>\n\n<tool_result id="call-img-1">\ncaptured\n',
      },
      { type: 'image', data: 'VE9PTF9JTUc=', mimeType: 'image/webp' },
      {
        type: 'text',
        text: '\n</tool_result>\n</conversation_history>\n\n',
      },
      { type: 'text', text: EMPTY_INPUT_CONTINUATION },
    ])

    // Fresh opening ending at a preserved partial assistant does NOT invent Continue. or EMPTY_INPUT_CONTINUATION.
    await collect(
      runtime2.stream({
        model: 'gemini-4-argon',
        sessionId: 'S-PARTIAL-ONLY',
        system: 'Sys.',
        messages: [u2, a2Partial],
      }),
    )
    const partialBlocks = promptSpy.mock.calls.at(-1).arguments[1]
    assert.deepEqual(partialBlocks, [
      { type: 'text', text: '<conversation_history>\n<user>\ninspect screen\n' },
      { type: 'image', data: 'VTJfSU1H', mimeType: 'image/png' },
      {
        type: 'text',
        text: '\n</user>\n\n<assistant>\npartial observation\n</assistant>\n</conversation_history>',
      },
    ])
  } finally {
    await runtime2.dispose()
  }
})

test('empty input without tool continuation rejects with INVALID_REQUEST instead of inventing Continue.', async (t) => {
  const { runtime } = makeRuntime(t)
  const newSpy = t.mock.method(AcpProcess.prototype, 'newSession')
  const promptSpy = t.mock.method(AcpProcess.prototype, 'prompt')

  await assert.rejects(
    () =>
      collect(
        runtime.stream({
          model: 'gemini-4-argon',
          sessionId: 'S-EMPTY-FRESH',
          system: 'Sys.',
          messages: [{ id: 'u-empty', role: 'user', content: [] }],
        }),
      ),
    (err) =>
      err?.code === 'INVALID_REQUEST' &&
      err?.kind === 'empty_request' &&
      err?.disposition === 'permanent' &&
      /no prompt content/i.test(err.message),
  )
  const piEmptyStream = streamPi(
    runtime,
    {
      id: 'gemini-4-argon',
      provider: 'antigravity-acp',
      api: 'antigravity-acp',
      cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
    },
    { messages: [{ role: 'user', timestamp: 1, content: [] }] },
    { sessionId: 'S-EMPTY-PI' },
  )
  for await (const _ of piEmptyStream) {
    // drain
  }
  const piEmptyMsg = await piEmptyStream.result()
  assert.equal(piEmptyMsg.stopReason, 'error')
  assert.match(piEmptyMsg.errorMessage, /empty request/i)
  assert.equal(isRetryableAssistantError(piEmptyMsg), false)
  assert.equal(isContextOverflow(piEmptyMsg), false)
  assert.equal(newSpy.mock.callCount(), 0)
  assert.equal(promptSpy.mock.callCount(), 0)

  // Live session delta also rejects empty user input without prompting or advancing knownIds.
  await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-EMPTY-LIVE',
      system: 'Sys.',
      messages: [{ id: 'u1', role: 'user', content: [{ type: 'text', text: 'hi' }] }],
    }),
  )
  const conv = runtime.conversations.get('S-EMPTY-LIVE')
  const prevKnown = [...conv.knownIds]
  const promptsBefore = promptSpy.mock.callCount()
  await assert.rejects(
    () =>
      collect(
        runtime.stream({
          model: 'gemini-4-argon',
          sessionId: 'S-EMPTY-LIVE',
          system: 'Sys.',
          messages: [
            { id: 'u1', role: 'user', content: [{ type: 'text', text: 'hi' }] },
            {
              id: 'a1',
              role: 'assistant',
              source: { kind: 'model', provider: 'antigravity-acp' },
              content: [{ type: 'text', text: 'hello' }],
            },
            { id: 'u2-empty', role: 'user', content: [{ type: 'text', text: '' }] },
          ],
        }),
      ),
    (err) => err?.code === 'INVALID_REQUEST',
  )
  assert.equal(promptSpy.mock.callCount(), promptsBefore)
  assert.deepEqual(conv.knownIds, prevKnown)
})

test('image capability rejection checks covered prefix first and rejects uncovered images before session open', async (t) => {
  const home = mkdtempSync(join(tmpdir(), 'pi-agy-img-cap-'))
  t.after(() => rmSync(home, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 }))

  const u1Img = {
    id: 'u1',
    role: 'user',
    content: [
      { type: 'text', text: 'turn 1 image' },
      { type: 'image', data: 'QUJD', mimeType: 'image/png' },
    ],
  }
  const a1 = {
    id: 'a1',
    role: 'assistant',
    source: { kind: 'model', provider: 'antigravity-acp' },
    content: [{ type: 'text', text: 'echo:turn 1 image' }],
  }

  // Runtime 1 (image-capable) establishes a checkpoint covering u1Img.
  const { runtime: r1 } = makeRuntime(t, { home })
  await collect(
    r1.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-IMG-CAP',
      system: 'Sys.',
      messages: [u1Img],
    }),
  )
  const cp1 = r1.captureCheckpoint('S-IMG-CAP')
  assert.ok(cp1)
  await r1.dispose({ preserveArtifacts: true })

  // Runtime 2 runs with promptCapabilities.image = false.
  const { runtime: r2 } = makeRuntime(t, {
    home,
    env: { FAKE_AGY_IMAGE: '0' },
  })
  try {
    const newSpy = t.mock.method(AcpProcess.prototype, 'newSession')
    const forkSpy = t.mock.method(AcpProcess.prototype, 'forkSession')
    const promptSpy = t.mock.method(AcpProcess.prototype, 'prompt')

    // Uncovered new image in fresh request rejects BEFORE session/new.
    await assert.rejects(
      () =>
        collect(
          r2.stream({
            model: 'gemini-4-argon',
            sessionId: 'S-IMG-NEW',
            system: 'Sys.',
            messages: [u1Img],
          }),
        ),
      (err) =>
        err?.code === 'INVALID_REQUEST' &&
        err?.kind === 'invalid_image' &&
        err?.disposition === 'permanent' &&
        /does not support image/i.test(err.message),
    )
    // Leading system image after onPayload cannot silently drop image.
    await assert.rejects(
      () =>
        collect(
          r2.stream({
            model: 'gemini-4-argon',
            sessionId: 'S-SYS-IMG',
            messages: [
              {
                id: 's0',
                role: 'system',
                content: [
                  { type: 'text', text: 'Sys.' },
                  { type: 'image', data: 'QUJD', mimeType: 'image/png' },
                ],
              },
              { id: 'u1-txt', role: 'user', content: [{ type: 'text', text: 'hi' }] },
            ],
          }),
        ),
      (err) =>
        err?.code === 'INVALID_REQUEST' &&
        err?.kind === 'invalid_image' &&
        err?.disposition === 'permanent' &&
        /system/i.test(err.message),
    )

    // streamPi exposes explicit image rejection message (non-retryable, non-overflow) for both paths.
    const piModel = {
      id: 'gemini-4-argon',
      provider: 'antigravity-acp',
      api: 'antigravity-acp',
      cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
    }
    const runPi = async (messages, onPayload) => {
      const s = streamPi(r2, piModel, { messages }, { sessionId: 'S-PI-IMG', onPayload })
      for await (const _ of s) {
        // drain
      }
      return s.result()
    }
    const piUncovered = await runPi([
      {
        role: 'user',
        timestamp: 1,
        content: [{ type: 'image', data: 'QUJD', mimeType: 'image/png' }],
      },
    ])
    assert.equal(piUncovered.stopReason, 'error')
    assert.match(piUncovered.errorMessage, /image/i)
    assert.equal(isRetryableAssistantError(piUncovered), false)
    assert.equal(isContextOverflow(piUncovered), false)

    const piSystemImg = await runPi(
      [{ role: 'user', timestamp: 1, content: [{ type: 'text', text: 'hi' }] }],
      (payload) => ({
        ...payload,
        messages: [
          {
            role: 'system',
            content: [{ type: 'image', data: 'QUJD', mimeType: 'image/png' }],
          },
          ...payload.messages,
        ],
      }),
    )
    assert.equal(piSystemImg.stopReason, 'error')
    assert.match(piSystemImg.errorMessage, /image/i)
    assert.equal(isRetryableAssistantError(piSystemImg), false)
    assert.equal(isContextOverflow(piSystemImg), false)

    assert.equal(newSpy.mock.callCount(), 0)
    assert.equal(promptSpy.mock.callCount(), 0)

    // Staged checkpoint covers u1Img: an uncovered image in u2 rejects before fork/new
    // while preserving staged checkpoint, then text-only u2 succeeds via checkpoint fork!
    r2.stageCheckpoint('S-IMG-CAP', cp1)
    await assert.rejects(
      () =>
        collect(
          r2.stream({
            model: 'gemini-4-argon',
            sessionId: 'S-IMG-CAP',
            system: 'Sys.',
            messages: [
              u1Img,
              a1,
              {
                id: 'u2-bad',
                role: 'user',
                content: [{ type: 'image', data: 'WFla', mimeType: 'image/png' }],
              },
            ],
          }),
        ),
      (err) =>
        err?.code === 'INVALID_REQUEST' &&
        err?.kind === 'invalid_image' &&
        err?.disposition === 'permanent' &&
        /does not support image/i.test(err.message),
    )
    assert.equal(forkSpy.mock.callCount(), 0)
    assert.equal(newSpy.mock.callCount(), 0)

    const okChunks = await collect(
      r2.stream({
        model: 'gemini-4-argon',
        sessionId: 'S-IMG-CAP',
        system: 'Sys.',
        messages: [
          u1Img,
          a1,
          {
            id: 'u2-text',
            role: 'user',
            content: [{ type: 'text', text: 'text follow-up after covered image' }],
          },
        ],
      }),
    )
    assert.equal(okChunks.at(-1)?.reason.kind, 'stop')
    assert.equal(forkSpy.mock.callCount(), 1)
    assert.equal(newSpy.mock.callCount(), 0)
    assert.deepEqual(promptSpy.mock.calls.at(-1).arguments[1], [
      { type: 'text', text: 'text follow-up after covered image' },
    ])
  } finally {
    await r2.dispose()
  }
})

test('settleSegment enforces §3 priority order across abort, DB 17 / RPC, pending batch, max_tokens, refusal, and empty/unknown stops', () => {
  const baseObs = {
    aborted: false,
    dbPathKind: 'ok',
    hasPendingToolBatch: false,
    segmentHasSubstantiveText: false,
    segmentHasBannerText: false,
    segmentHasThinking: false,
    segmentHasToolCall: false,
    stepHasSubstantiveText: false,
    stepHasToolCall: false,
    continuations: 0,
    maxContinuations: 2,
    outOfOrderObserved: false,
  }

  // Priority 1: local abort beats DB 17 and partial output.
  const p1 = settleSegment({
    ...baseObs,
    aborted: true,
    rpcStopReason: 'end_turn',
    stepHasSubstantiveText: true,
    segmentHasSubstantiveText: true,
    turnData: {
      stamp: 's1',
      segmentState: 'error',
      hiddenError: {
        kind: 'server_unavailable',
        code: 'SERVER',
        disposition: 'transient',
        message: '503',
      },
    },
  })
  assert.equal(p1.kind, 'aborted')
  assert.equal(p1.canBecomeCleanCheckpoint, false)

  // Priority 2: specific DB 17 beats generic -32603 RPC wrapper error, max_tokens, refusal, and cancelled.
  for (const rpcVariant of [
    { rpcStopReason: 'max_tokens' },
    { rpcStopReason: 'refusal' },
    { rpcStopReason: 'cancelled' },
    {
      rpcError: mapError(
        new JsonRpcRemoteError('session/prompt', {
          code: -32603,
          message: 'synthetic internal error',
        }),
        { reachedModel: true },
      ),
    },
  ]) {
    const p2 = settleSegment({
      ...baseObs,
      ...rpcVariant,
      stepHasSubstantiveText: true,
      segmentHasSubstantiveText: true,
      turnData: {
        stamp: 's2',
        segmentState: 'error',
        hiddenError: {
          kind: 'quota',
          code: 'QUOTA',
          disposition: 'permanent',
          message: 'Antigravity quota exceeded',
        },
      },
    })
    assert.equal(p2.kind, 'error')
    assert.equal(p2.error?.code, 'QUOTA')
    assert.equal(p2.canBecomeCleanCheckpoint, false)
  }

  // Priority 3: pending tool batch returns tool_use without clean checkpoint.
  const p3 = settleSegment({
    ...baseObs,
    rpcStopReason: 'end_turn',
    hasPendingToolBatch: true,
    segmentHasToolCall: true,
    stepHasToolCall: true,
  })
  assert.equal(p3.kind, 'tool_use')
  assert.equal(p3.canBecomeCleanCheckpoint, false)

  // Priority 4: max_tokens without latest-segment content and without DB MAX_TOKENS (3) -> EMPTY_RESPONSE,
  // even if prior continuation segment had step text or a historical/preview tool call existed.
  for (const emptyMaxTok of [
    { continuations: 0, stepHasSubstantiveText: false, stepHasToolCall: false },
    { continuations: 1, stepHasSubstantiveText: true, stepHasToolCall: false },
    { continuations: 0, stepHasSubstantiveText: false, stepHasToolCall: true },
  ]) {
    const p4Empty = settleSegment({
      ...baseObs,
      ...emptyMaxTok,
      rpcStopReason: 'max_tokens',
      turnData: { stamp: 's4', segmentState: 'no_new_steps' },
    })
    assert.equal(p4Empty.kind, 'error')
    assert.equal(p4Empty.error?.code, 'EMPTY_RESPONSE')
  }

  // Priority 4: max_tokens with DB MAX_TOKENS (3) proof or latest-segment text continues then returns length when exhausted.
  const p4Continue = settleSegment({
    ...baseObs,
    rpcStopReason: 'max_tokens',
    turnData: {
      stamp: 's4b',
      segmentState: 'complete',
      lastSignificantStep: { idx: 0, stepType: 15, status: 3, stopReason: 3 },
    },
  })
  assert.equal(p4Continue.kind, 'continue')
  const p4Length = settleSegment({
    ...baseObs,
    rpcStopReason: 'max_tokens',
    continuations: 2,
    maxContinuations: 2,
    turnData: {
      stamp: 's4c',
      segmentState: 'complete',
      lastSignificantStep: { idx: 0, stepType: 15, status: 3, stopReason: 3 },
    },
  })
  assert.equal(p4Length.kind, 'length')
  assert.equal(p4Length.canBecomeCleanCheckpoint, false)

  // Priority 5: end_turn clean checkpoint requires dbPathKind==='ok', complete, and DONE 15 stopReason 2 or 11 (never missing DB or stopReason 3/10).
  const p5MissingDb = settleSegment({
    ...baseObs,
    dbPathKind: 'missing',
    rpcStopReason: 'end_turn',
    segmentHasSubstantiveText: true,
    stepHasSubstantiveText: true,
    turnData: undefined,
  })
  assert.equal(p5MissingDb.kind, 'stop')
  assert.equal(p5MissingDb.dbUnreadable, false)
  assert.equal(p5MissingDb.canBecomeCleanCheckpoint, false)

  for (const stopReason of [3, 10]) {
    const p5UncleanStopReason = settleSegment({
      ...baseObs,
      rpcStopReason: 'end_turn',
      segmentHasSubstantiveText: true,
      stepHasSubstantiveText: true,
      turnData: {
        stamp: `s5-sr-${stopReason}`,
        segmentState: 'complete',
        lastSignificantStep: { idx: 1, stepType: 15, status: 3, stopReason },
      },
    })
    assert.equal(p5UncleanStopReason.kind, 'stop')
    assert.equal(p5UncleanStopReason.canBecomeCleanCheckpoint, false)
  }

  for (const stopReason of [2, 11]) {
    const p5Clean = settleSegment({
      ...baseObs,
      rpcStopReason: 'end_turn',
      segmentHasSubstantiveText: true,
      stepHasSubstantiveText: true,
      turnData: {
        stamp: `s5-clean-${stopReason}`,
        segmentState: 'complete',
        lastSignificantStep: { idx: 1, stepType: 15, status: 3, stopReason },
      },
    })
    assert.equal(p5Clean.kind, 'stop')
    assert.equal(p5Clean.canBecomeCleanCheckpoint, true)
  }

  // Priority 5: historical/preview tool call without substantive text must not complete normally on end_turn.
  const p5EmptyToolOnly = settleSegment({
    ...baseObs,
    rpcStopReason: 'end_turn',
    stepHasToolCall: true,
    stepHasSubstantiveText: false,
    hasPendingToolBatch: false,
    turnData: { stamp: 's5-tool-only', segmentState: 'no_new_steps' },
  })
  assert.equal(p5EmptyToolOnly.kind, 'error')
  assert.equal(p5EmptyToolOnly.error?.code, 'EMPTY_RESPONSE')

  // Priority 5: end_turn with unreadable DB delivers answer (stop) but never marks clean checkpoint.
  const p5Unreadable = settleSegment({
    ...baseObs,
    rpcStopReason: 'end_turn',
    segmentHasSubstantiveText: true,
    stepHasSubstantiveText: true,
    turnData: undefined,
  })
  assert.equal(p5Unreadable.kind, 'stop')
  assert.equal(p5Unreadable.dbUnreadable, true)
  assert.equal(p5Unreadable.canBecomeCleanCheckpoint, false)
  assert.equal(p5Unreadable.evidenceCursors, undefined)

  // Priority 5: refusal with text -> stop (not clean); refusal without text -> REFUSAL (permanent).
  const p5RefusalText = settleSegment({
    ...baseObs,
    rpcStopReason: 'refusal',
    segmentHasSubstantiveText: true,
    stepHasSubstantiveText: true,
    turnData: { stamp: 's5', segmentState: 'complete' },
  })
  assert.equal(p5RefusalText.kind, 'stop')
  assert.equal(p5RefusalText.canBecomeCleanCheckpoint, false)
  const p5RefusalEmpty = settleSegment({
    ...baseObs,
    rpcStopReason: 'refusal',
    turnData: { stamp: 's5b', segmentState: 'no_new_steps' },
  })
  assert.equal(p5RefusalEmpty.kind, 'error')
  assert.equal(p5RefusalEmpty.error?.code, 'REFUSAL')
  assert.equal(p5RefusalEmpty.error?.disposition, 'permanent')

  // Priority 6: remote cancelled without local abort -> transient TRANSPORT + isolate;
  // unknown/missing/arbitrary stopReason (even 'timeout'/'context_length_exceeded') -> permanent PROVIDER_ERROR + isolate (never classifyFailure).
  const p6Cancelled = settleSegment({
    ...baseObs,
    rpcStopReason: 'cancelled',
    turnData: { stamp: 's6', segmentState: 'no_new_steps' },
  })
  assert.equal(p6Cancelled.kind, 'error')
  assert.equal(p6Cancelled.error?.code, 'TRANSPORT')
  assert.equal(p6Cancelled.error?.disposition, 'transient')
  assert.equal(p6Cancelled.needsIsolation, true)
  for (const unknownStop of ['max_turn_requests', 'timeout', 'context_length_exceeded', undefined]) {
    const p6Unknown = settleSegment({
      ...baseObs,
      rpcStopReason: unknownStop,
      turnData: { stamp: `s6-${String(unknownStop)}`, segmentState: 'no_new_steps' },
    })
    assert.equal(p6Unknown.kind, 'error')
    assert.equal(p6Unknown.error?.code, 'PROVIDER_ERROR')
    assert.equal(p6Unknown.error?.disposition, 'permanent')
    assert.equal(p6Unknown.needsIsolation, true)
  }

  // Priority 1 vs remote ABORTED: only explicit local abort overrides hidden 17; remote ABORTED is transient TRANSPORT + isolate; unconfirmed local abort isolates.
  const remoteAbortWith17 = settleSegment({
    ...baseObs,
    aborted: false,
    rpcError: new LlmError('Request aborted', 'ABORTED', { kind: 'aborted', disposition: 'aborted' }),
    turnData: {
      stamp: 's-remote-abort-17',
      segmentState: 'error',
      hiddenError: { kind: 'quota', code: 'QUOTA', disposition: 'permanent', message: 'quota' },
    },
  })
  assert.equal(remoteAbortWith17.kind, 'error')
  assert.equal(remoteAbortWith17.error?.code, 'QUOTA')
  const remoteAbortOnly = settleSegment({
    ...baseObs,
    aborted: false,
    rpcError: new LlmError('Request aborted', 'ABORTED', { kind: 'aborted', disposition: 'aborted' }),
  })
  assert.equal(remoteAbortOnly.kind, 'error')
  assert.equal(remoteAbortOnly.error?.code, 'TRANSPORT')
  assert.equal(remoteAbortOnly.error?.disposition, 'transient')
  assert.equal(remoteAbortOnly.needsIsolation, true)
  const unconfirmedAbortWithRpcErr = settleSegment({
    ...baseObs,
    aborted: true,
    rpcError: new LlmError('closed', 'TRANSPORT', { kind: 'network_error', disposition: 'transient' }),
  })
  assert.equal(unconfirmedAbortWithRpcErr.kind, 'aborted')
  assert.equal(unconfirmedAbortWithRpcErr.needsIsolation, true)

  // Specific permanent hard failure wins over transient 503 regardless of channel (RPC vs SQLite).
  const rpcAuthOverSql503 = settleSegment({
    ...baseObs,
    rpcError: new LlmError('auth', 'AUTH', { kind: 'auth', disposition: 'permanent' }),
    turnData: {
      stamp: 's-chan-1',
      segmentState: 'error',
      hiddenError: { kind: 'server_unavailable', code: 'SERVER', disposition: 'transient', message: '503' },
    },
  })
  assert.equal(rpcAuthOverSql503.error?.code, 'AUTH')
  const sqlQuotaOverRpc503 = settleSegment({
    ...baseObs,
    rpcError: new LlmError('503', 'SERVER', { kind: 'server_unavailable', disposition: 'transient' }),
    turnData: {
      stamp: 's-chan-2',
      segmentState: 'error',
      hiddenError: { kind: 'quota', code: 'QUOTA', disposition: 'permanent', message: 'quota' },
    },
  })
  assert.equal(sqlQuotaOverRpc503.error?.code, 'QUOTA')

  // Continuation edge cases: Text + max_tokens -> blank end_turn DONE15 cannot become clean; blank refusal after continuation -> REFUSAL.
  const blankEndAfterCont = settleSegment({
    ...baseObs,
    continuations: 1,
    rpcStopReason: 'end_turn',
    stepHasSubstantiveText: true,
    segmentHasSubstantiveText: false,
    turnData: {
      stamp: 's-cont-end',
      segmentState: 'complete',
      lastSignificantStep: { idx: 2, stepType: 15, status: 3, stopReason: 2 },
    },
  })
  assert.equal(blankEndAfterCont.kind, 'stop')
  assert.equal(blankEndAfterCont.canBecomeCleanCheckpoint, false)
  const blankRefusalAfterCont = settleSegment({
    ...baseObs,
    continuations: 1,
    rpcStopReason: 'refusal',
    stepHasSubstantiveText: true,
    segmentHasSubstantiveText: false,
    turnData: { stamp: 's-cont-refusal', segmentState: 'complete' },
  })
  assert.equal(blankRefusalAfterCont.kind, 'error')
  assert.equal(blankRefusalAfterCont.error?.code, 'REFUSAL')

  // Empty + unreadable DB returns transient EMPTY_RESPONSE with no advancement.
  const emptyUnreadable = settleSegment({
    ...baseObs,
    rpcStopReason: 'end_turn',
    turnData: undefined,
  })
  assert.equal(emptyUnreadable.kind, 'error')
  assert.equal(emptyUnreadable.error?.code, 'EMPTY_RESPONSE')
  assert.equal(emptyUnreadable.error?.disposition, 'transient')
  assert.equal(emptyUnreadable.dbUnreadable, true)
  assert.equal(emptyUnreadable.canBecomeCleanCheckpoint, false)
  assert.equal(emptyUnreadable.evidenceCursors, undefined)
})

test('runtime settlement handles DB hidden 17 on prompt reject, delayed DB write recheck, >2KB banners vs ⚠ text, and late update isolation', async (t) => {
  const { PassThrough } = await import('node:stream')
  const logFile = join(mkdtempSync(join(tmpdir(), 'pi-agy-settle-')), 'prompts.jsonl')
  t.after(() => rmSync(dirname(logFile), { recursive: true, force: true }))
  const { runtime } = makeRuntime(t, { env: { FAKE_AGY_LOG: logFile } })

  // 1. Prompt reject (-32603) after writing STEP 17 QUOTA_EXHAUSTED -> specific QUOTA beats generic wrapper error.
  await assert.rejects(
    () =>
      collect(
        runtime.stream({
          model: 'gemini-4-argon',
          sessionId: 'S-SETTLE-REJECT-17',
          system: 'Sys.',
          messages: [
            {
              id: 'u1',
              role: 'user',
              content: [
                {
                  type: 'text',
                  text: 'STEP 17 QUOTA_EXHAUSTED: daily quota exhausted\nPROMPT_ERR',
                },
              ],
            },
          ],
        }),
      ),
    (err) => err?.code === 'QUOTA' && err?.disposition === 'permanent',
  )

  // 2. >2KB agy NOTICE banner + empty end_turn -> EMPTY_RESPONSE (no 1024-char truncation bug).
  await assert.rejects(
    () =>
      collect(
        runtime.stream({
          model: 'gemini-4-argon',
          sessionId: 'S-SETTLE-BANNER-LONG',
          system: 'Sys.',
          messages: [
            {
              id: 'u1',
              role: 'user',
              content: [
                {
                  type: 'text',
                  text: `SAY \n⚠ API error (attempt 1): ${'x'.repeat(2_048)}\n\nSTOP end_turn`,
                },
              ],
            },
          ],
        }),
      ),
    (err) => err?.code === 'EMPTY_RESPONSE',
  )

  // 3. Legitimate text starting with ⚠ succeeds (even if a hidden 503 follows, it counts as substantive output).
  const legitChunks = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-SETTLE-WARN-TEXT',
      system: 'Sys.',
      messages: [
        {
          id: 'u1',
          role: 'user',
          content: [{ type: 'text', text: 'SAY ⚠ Careful: do not delete prod.\nSTEP 15 ⚠ Careful: do not delete prod.' }],
        },
      ],
    }),
  )
  assert.equal(legitChunks.at(-1)?.reason.kind, 'stop')
  assert.match(
    legitChunks.filter((c) => c.type === 'text-delta').map((c) => c.text).join(''),
    /⚠ Careful: do not delete prod\./,
  )

  // 4. Delayed DB step_type=17 written on next event-loop tick after empty end_turn is caught by single recheck.
  const homeDelayed = mkdtempSync(join(tmpdir(), 'pi-agy-delayed-db-'))
  t.after(() => rmSync(homeDelayed, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 }))
  const runtimeDelayed = new AntigravityRuntime({
    config: { ...DEFAULT_CONFIG, command: fakeAgy, home: homeDelayed, requireDoorstop: false },
    spawnAcp: () => {
      const stdin = new PassThrough()
      const stdout = new PassThrough()
      const exited = Promise.withResolvers()
      stdin.on('data', (chunk) => {
        for (const line of String(chunk).split('\n').filter(Boolean)) {
          const req = JSON.parse(line)
          if (req.method === 'initialize') {
            stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { protocolVersion: 1, agentInfo: { name: 'fake', version: '1.5.29' } } })}\n`)
          } else if (req.method === 'session/new') {
            const convDir = join(homeDelayed, 'agy', 'conversations')
            mkdirSync(convDir, { recursive: true })
            const db = new DatabaseSync(join(convDir, 's-delay.db'))
            db.exec('CREATE TABLE IF NOT EXISTS gen_metadata (idx INTEGER PRIMARY KEY, data BLOB, size INTEGER NOT NULL DEFAULT 0); CREATE TABLE IF NOT EXISTS steps (idx INTEGER PRIMARY KEY, step_type INTEGER NOT NULL, status INTEGER NOT NULL DEFAULT 3, has_subtrajectory INTEGER NOT NULL DEFAULT 0, metadata BLOB, error_details BLOB, task_details BLOB, step_payload BLOB); CREATE TABLE IF NOT EXISTS executor_metadata (idx INTEGER PRIMARY KEY, data BLOB);')
            db.close()
            stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { sessionId: 's-delay', configOptions: [] } })}\n`)
          } else if (req.method === 'session/set_config_option') {
            stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { configOptions: [] } })}\n`)
          } else if (req.method === 'session/prompt') {
            stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { stopReason: 'end_turn' } })}\n`)
            setImmediate(() => {
              const db = new DatabaseSync(join(homeDelayed, 'agy', 'conversations', 's-delay.db'))
              db.prepare('INSERT INTO steps (idx, step_type, status, has_subtrajectory, step_payload) VALUES (0, 17, 7, 0, ?)').run(
                Buffer.from('UNAVAILABLE (code 503): Service unavailable', 'utf8'),
              )
              db.close()
            })
          } else if (req.method === 'session/close') {
            stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: {} })}\n`)
          }
        }
      })
      return {
        stdin,
        stdout,
        exited: exited.promise,
        terminate() {
          exited.resolve({ code: 0, signal: null })
        },
        stderrTail: () => '',
      }
    },
    runCommand: async () => ({ code: 0, stdout: '1.5.29', stderr: '' }),
    log: { info() {}, warn() {} },
    onModelsChanged() {},
  })
  t.after(() => runtimeDelayed.dispose())
  await assert.rejects(
    () =>
      collect(
        runtimeDelayed.stream({
          model: 'gemini-4-argon',
          sessionId: 'S-DELAYED-17',
          messages: [{ id: 'u1', role: 'user', content: [{ type: 'text', text: 'hi' }] }],
        }),
      ),
    (err) => err?.code === 'SERVER',
  )
})

test('AcpTurn guard preserves observed facts, early consumer exit releases parked waiters, and detachListener blocks late updates', async () => {
  // 1. guard() suppresses buffered chunks on failure without erasing packet-ingress observation.
  const turn = new AcpTurn()
  turn.claimSegment()
  turn.onUpdate({
    sessionUpdate: 'agent_message_chunk',
    content: { type: 'text', text: 'Substantive reply ' },
  })
  assert.equal(turn.stepHasSubstantiveText, true)
  turn.fail(new Error('late transport failure'))
  assert.throws(() => turn.guard({ type: 'text-delta', index: 0, text: 'Substantive reply ' }, undefined))
  assert.equal(turn.stepHasSubstantiveText, true)

  // 2. Consumer early exit cancels and resolves parked tool waiters cleanly.
  const turnEarly = new AcpTurn()
  turnEarly.claimSegment()
  const parkedPromise = turnEarly.invokeTool('bash', { cmd: 'pwd' })
  let cancelCalled = false
  const gen = pumpStep(
    turnEarly,
    {
      parkSettleMs: 5,
      maxContinuations: 0,
      continuePrompt() {},
      cancel() {
        cancelCalled = true
      },
    },
    undefined,
  )
  turnEarly.onUpdate({
    sessionUpdate: 'agent_message_chunk',
    content: { type: 'text', text: 'hello' },
  })
  const first = await gen.next()
  assert.equal(first.value?.type, 'block-start')
  await gen.return(undefined)
  assert.equal(cancelCalled, true)
  assert.equal(turnEarly.isCancelled, true)
  const toolRes = await parkedPromise
  assert.equal(toolRes.isError, true)

  // 3. Out-of-order updates after RPC settle mark outOfOrderObserved, and detachListener drops late frames.
  const turnOod = new AcpTurn()
  const tok = turnOod.claimSegment()
  turnOod.markSegmentRpcSettled(tok)
  turnOod.onUpdate({
    sessionUpdate: 'agent_message_chunk',
    content: { type: 'text', text: 'late stray text' },
  })
  assert.equal(turnOod.outOfOrderObserved, true)
  assert.equal(turnOod.segmentHasSubstantiveText, false)

  // 4. Direct deliverToolResult clears stepHasToolCall when no parked calls remain.
  const turnDeliver = new AcpTurn()
  turnDeliver.claimSegment()
  const pTool = turnDeliver.invokeTool('echo', { a: 1 })
  assert.equal(turnDeliver.stepHasToolCall, true)
  const callId = [...turnDeliver.parked.keys()][0]
  assert.equal(turnDeliver.deliverToolResult(callId, { content: [{ type: 'text', text: 'ok' }] }), true)
  await pTool
  assert.equal(turnDeliver.stepHasToolCall, false)

  const { PassThrough } = await import('node:stream')
  const stdin = new PassThrough()
  const stdout = new PassThrough()
  const exited = Promise.withResolvers()
  const proc = new AcpProcess({
    argv: ['fake'],
    cwd: process.cwd(),
    spawn: () => ({
      stdin,
      stdout,
      exited: exited.promise,
      terminate() {
        exited.resolve({ code: 0, signal: null })
      },
      stderrTail: () => '',
    }),
    clientName: 'test',
    clientVersion: '1.0.0',
  })
  stdin.on('data', (chunk) => {
    for (const line of String(chunk).split('\n').filter(Boolean)) {
      const req = JSON.parse(line)
      if (req.method === 'initialize') {
        stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { protocolVersion: 1 } })}\n`)
      } else if (req.method === 'session/new') {
        stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { sessionId: 'sid-detach' } })}\n`)
      }
    }
  })
  await proc.start(5_000)
  const seen = []
  await proc.newSession(
    {},
    {
      onUpdate: (u) => seen.push(u),
    },
    5_000,
  )
  proc.detachListener('sid-detach')
  stdout.write(
    `${JSON.stringify({
      jsonrpc: '2.0',
      method: 'session/update',
      params: {
        sessionId: 'sid-detach',
        update: { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'ignored' } },
      },
    })}\n`,
  )
  await new Promise((r) => setImmediate(r))
  assert.equal(seen.length, 0)
  await proc.stopAndWait()
})

test('CP3a fixes: EOF/stall after DB 17 QUOTA, missing-DB recheck, steer-during-recheck safety, offer-empty re-eval, post-pub ended RPC, and preDeliverCursors window', async (t) => {
  const { PassThrough } = await import('node:stream')

  // 1. Hard quota in SQLite followed by EOF/exit routes through evidence-aware settlement (QUOTA, not transient TRANSPORT).
  const homeQuotaEof = mkdtempSync(join(tmpdir(), 'pi-agy-quota-eof-'))
  t.after(() => rmSync(homeQuotaEof, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 }))
  const makeScriptedRuntime = (home, onPrompt, extraConfig = {}) =>
    new AntigravityRuntime({
      config: { ...DEFAULT_CONFIG, command: fakeAgy, home, requireDoorstop: false, ...extraConfig },
      spawnAcp: () => {
        const stdin = new PassThrough()
        const stdout = new PassThrough()
        const exited = Promise.withResolvers()
        const terminate = () => exited.resolve({ code: 0, signal: null })
        stdin.on('data', (chunk) => {
          for (const line of String(chunk).split('\n').filter(Boolean)) {
            const req = JSON.parse(line)
            if (req.method === 'initialize') {
              stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { protocolVersion: 1, agentInfo: { name: 'fake', version: '1.5.29' } } })}\n`)
            } else if (req.method === 'session/new') {
              const sid = 's-scripted'
              const convDir = join(home, 'agy', 'conversations')
              mkdirSync(convDir, { recursive: true })
              const db = new DatabaseSync(join(convDir, `${sid}.db`))
              db.exec('CREATE TABLE IF NOT EXISTS gen_metadata (idx INTEGER PRIMARY KEY, data BLOB, size INTEGER NOT NULL DEFAULT 0); CREATE TABLE IF NOT EXISTS steps (idx INTEGER PRIMARY KEY, step_type INTEGER NOT NULL, status INTEGER NOT NULL DEFAULT 3, has_subtrajectory INTEGER NOT NULL DEFAULT 0, metadata BLOB, error_details BLOB, task_details BLOB, step_payload BLOB); CREATE TABLE IF NOT EXISTS executor_metadata (idx INTEGER PRIMARY KEY, data BLOB);')
              db.close()
              stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { sessionId: sid, configOptions: [] } })}\n`)
            } else if (req.method === 'session/set_config_option') {
              stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { configOptions: [] } })}\n`)
            } else if (req.method === 'session/prompt') {
              onPrompt({ req, stdout, terminate })
            } else if (req.method === 'session/close') {
              stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: {} })}\n`)
            }
          }
        })
        return { stdin, stdout, exited: exited.promise, terminate, stderrTail: () => '' }
      },
      runCommand: async () => ({ code: 0, stdout: '1.5.29', stderr: '' }),
      log: { info() {}, warn() {} },
      onModelsChanged() {},
    })

  const rQuotaEof = makeScriptedRuntime(homeQuotaEof, ({ stdout, terminate }) => {
    const db = new DatabaseSync(join(homeQuotaEof, 'agy', 'conversations', 's-scripted.db'))
    db.prepare('INSERT INTO steps (idx, step_type, status, has_subtrajectory, step_payload) VALUES (0, 17, 7, 0, ?)').run(
      Buffer.from('QUOTA_EXHAUSTED: daily quota exhausted', 'utf8'),
    )
    db.close()
    stdout.end()
    terminate()
  })
  t.after(() => rQuotaEof.dispose())
  await assert.rejects(
    () =>
      collect(
        rQuotaEof.stream({
          model: 'gemini-4-argon',
          sessionId: 'S-QUOTA-EOF',
          messages: [{ id: 'u1', role: 'user', content: [{ type: 'text', text: 'hi' }] }],
        }),
      ),
    (err) => err?.code === 'QUOTA' && err?.disposition === 'permanent',
  )

  // 2. Idle stall with SQLite 17 QUOTA_EXHAUSTED routes via evidence-aware settlement (QUOTA, not TIMEOUT).
  const homeStallQuota = mkdtempSync(join(tmpdir(), 'pi-agy-stall-quota-'))
  t.after(() => rmSync(homeStallQuota, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 }))
  const rStallQuota = makeScriptedRuntime(
    homeStallQuota,
    () => {
      const db = new DatabaseSync(join(homeStallQuota, 'agy', 'conversations', 's-scripted.db'))
      db.prepare('INSERT INTO steps (idx, step_type, status, has_subtrajectory, step_payload) VALUES (0, 17, 7, 0, ?)').run(
        Buffer.from('QUOTA_EXHAUSTED: daily quota exhausted', 'utf8'),
      )
      db.close()
      // Never respond to prompt/cancel -> idle stall triggers and must still harvest DB 17!
    },
    { turnInactivityTimeoutMs: 60 },
  )
  t.after(() => rStallQuota.dispose())
  await assert.rejects(
    () =>
      collect(
        rStallQuota.stream({
          model: 'gemini-4-argon',
          sessionId: 'S-STALL-QUOTA',
          messages: [{ id: 'u1', role: 'user', content: [{ type: 'text', text: 'hi' }] }],
        }),
      ),
    (err) => err?.code === 'QUOTA' && err?.disposition === 'permanent',
  )

  // 3. Delayed DB creation + delayed 17 after cancelled stop is caught by recheck with refreshed dbPathKind.
  const homeDelayedCreate = mkdtempSync(join(tmpdir(), 'pi-agy-delay-create-'))
  t.after(() => rmSync(homeDelayedCreate, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 }))
  const rDelayCreate = new AntigravityRuntime({
    config: { ...DEFAULT_CONFIG, command: fakeAgy, home: homeDelayedCreate, requireDoorstop: false },
    spawnAcp: () => {
      const stdin = new PassThrough()
      const stdout = new PassThrough()
      const exited = Promise.withResolvers()
      stdin.on('data', (chunk) => {
        for (const line of String(chunk).split('\n').filter(Boolean)) {
          const req = JSON.parse(line)
          if (req.method === 'initialize') {
            stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { protocolVersion: 1, agentInfo: { name: 'fake', version: '1.5.29' } } })}\n`)
          } else if (req.method === 'session/new') {
            // Intentionally do NOT create DB yet (dbPathKind === 'missing' initially).
            stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { sessionId: 's-late-db', configOptions: [] } })}\n`)
          } else if (req.method === 'session/set_config_option') {
            stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { configOptions: [] } })}\n`)
          } else if (req.method === 'session/prompt') {
            stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { stopReason: 'cancelled' } })}\n`)
            setImmediate(() => {
              const convDir = join(homeDelayedCreate, 'agy', 'conversations')
              mkdirSync(convDir, { recursive: true })
              const db = new DatabaseSync(join(convDir, 's-late-db.db'))
              db.exec('CREATE TABLE gen_metadata (idx INTEGER PRIMARY KEY, data BLOB, size INTEGER NOT NULL DEFAULT 0); CREATE TABLE steps (idx INTEGER PRIMARY KEY, step_type INTEGER NOT NULL, status INTEGER NOT NULL DEFAULT 3, has_subtrajectory INTEGER NOT NULL DEFAULT 0, metadata BLOB, error_details BLOB, task_details BLOB, step_payload BLOB); CREATE TABLE executor_metadata (idx INTEGER PRIMARY KEY, data BLOB);')
              db.prepare('INSERT INTO steps (idx, step_type, status, has_subtrajectory, step_payload) VALUES (0, 17, 7, 0, ?)').run(
                Buffer.from('QUOTA_EXHAUSTED: delayed create quota', 'utf8'),
              )
              db.close()
            })
          } else if (req.method === 'session/close') {
            stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: {} })}\n`)
          }
        }
      })
      return { stdin, stdout, exited: exited.promise, terminate: () => exited.resolve({ code: 0, signal: null }), stderrTail: () => '' }
    },
    runCommand: async () => ({ code: 0, stdout: '1.5.29', stderr: '' }),
    log: { info() {}, warn() {} },
    onModelsChanged() {},
  })
  t.after(() => rDelayCreate.dispose())
  await assert.rejects(
    () =>
      collect(
        rDelayCreate.stream({
          model: 'gemini-4-argon',
          sessionId: 'S-LATE-DB',
          messages: [{ id: 'u1', role: 'user', content: [{ type: 'text', text: 'hi' }] }],
        }),
      ),
    (err) => err?.code === 'QUOTA' && err?.disposition === 'permanent',
  )

  // 4. tool_use stored when RPC ended with parked batch, then SSE empties during tool-calls-offer -> re-evaluates actual stop (EMPTY_RESPONSE, never stop).
  const turnOfferEmpty = new AcpTurn()
  turnOfferEmpty.claimSegment()
  const ac = new AbortController()
  const pOffer = turnOfferEmpty.invokeTool('bash', { cmd: 'ls' }, ac.signal)
  pOffer.catch(() => {})
  turnOfferEmpty.segmentDone({ stopReason: 'end_turn' })
  const offerEvents = []
  await assert.rejects(
    async () => {
      for await (const chunk of pumpStep(
        turnOfferEmpty,
        { parkSettleMs: 5, maxContinuations: 0, continuePrompt() {}, cancel() {} },
        undefined,
      )) {
        offerEvents.push(chunk)
        if (chunk.type === 'tool-calls-offer') {
          ac.abort()
        }
      }
    },
    (err) => err?.code === 'EMPTY_RESPONSE',
  )
  assert.equal(offerEvents.some((c) => c.type === 'finish'), false)

  // 5. Post-publication ended RPC cannot deliver parked results; post-tool observation window updates cursors and survives deliverToolResult.
  const turnPostPub = new AcpTurn()
  const tok1 = turnPostPub.claimSegment()
  const pPost = turnPostPub.invokeTool('echo', { a: 1 })
  pPost.catch(() => {})
  turnPostPub.markToolBatchPublished()
  assert.equal(turnPostPub.canDeliverParkedTools, true)
  turnPostPub.markSegmentRpcSettled(tok1)
  assert.equal(turnPostPub.canDeliverParkedTools, false)
  assert.equal(turnPostPub.deliverToolResult([...turnPostPub.parked.keys()][0], { content: [{ type: 'text', text: 'late' }] }), false)
  const settledPost = settleSegment({
    aborted: false,
    rpcStopReason: 'end_turn',
    dbPathKind: 'missing',
    hasPendingToolBatch: true,
    toolBatchPublished: true,
    segmentHasSubstantiveText: false,
    segmentHasBannerText: false,
    segmentHasThinking: false,
    segmentHasToolCall: true,
    stepHasSubstantiveText: false,
    stepHasToolCall: true,
    continuations: 0,
    maxContinuations: 0,
    outOfOrderObserved: false,
  })
  assert.equal(settledPost.kind, 'error')
  assert.equal(settledPost.needsIsolation, true)

  const turnWindow = new AcpTurn()
  turnWindow.claimSegment()
  const pWin = turnWindow.invokeTool('echo', { a: 2 })
  turnWindow.markToolBatchPublished()
  const preDeliver = { nextMetaIdx: 12, lastStepIdx: 7, lastExecMetaIdx: 3 }
  turnWindow.metaFloorIdx = 5
  turnWindow.beginPostToolWindow(preDeliver, 8)
  const winId = [...turnWindow.parked.keys()][0]
  assert.equal(turnWindow.deliverToolResult(winId, { content: [{ type: 'text', text: 'ok' }] }), true)
  await pWin
  assert.deepEqual(turnWindow.turnStartCursors, preDeliver)
  assert.equal(turnWindow.lastStepIdx, 7)
  assert.equal(turnWindow.metaFloorIdx, 12)

  // 6. guard() race with pending tool-calls + late fail after finish does not yield second finish or mutate published.
  const turnRace = new AcpTurn()
  turnRace.claimSegment()
  const pRace = turnRace.invokeTool('echo', { a: 3 })
  pRace.catch(() => {})
  const raceAc = new AbortController()
  const raceChunks = []
  const genRace = pumpStep(
    turnRace,
    { parkSettleMs: 5, maxContinuations: 0, continuePrompt() {}, cancel() {} },
    raceAc.signal,
  )
  for await (const chunk of genRace) {
    raceChunks.push(chunk)
    if (chunk.type === 'tool-calls-offer') {
      raceAc.abort()
    }
  }
  assert.equal(raceChunks.at(-1)?.type, 'finish')
  assert.equal(raceChunks.at(-1)?.reason.kind, 'aborted')
  assert.equal(turnRace.hasPublishedToolBatch, false)

  // 7. Once pumpStep yields finish (stop or tool-calls), late turn.fail() cannot overwrite published stop or emit a second finish;
  //    and post-publication fail records turn.postPublicationFailure without touching the already-returned toolUse step.
  const turnLateStop = new AcpTurn()
  turnLateStop.claimSegment()
  turnLateStop.onUpdate({ sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'final answer' } })
  turnLateStop.segmentDone({ stopReason: 'end_turn' })
  const stopChunks = []
  for await (const chunk of pumpStep(
    turnLateStop,
    { parkSettleMs: 5, maxContinuations: 0, continuePrompt() {}, cancel() {} },
    undefined,
  )) {
    stopChunks.push(chunk)
    if (chunk.type === 'finish') {
      turnLateStop.fail(new LlmError('late boom', 'TRANSPORT', { kind: 'network_error', disposition: 'transient' }))
    }
  }
  assert.equal(stopChunks.filter((c) => c.type === 'finish').length, 1)
  assert.equal(stopChunks.at(-1)?.reason.kind, 'stop')
  assert.equal(turnLateStop.failure, undefined)

  const turnLateTool = new AcpTurn()
  turnLateTool.claimSegment()
  const pLateTool = turnLateTool.invokeTool('echo', { a: 4 })
  pLateTool.catch(() => {})
  const toolChunks = []
  for await (const chunk of pumpStep(
    turnLateTool,
    { parkSettleMs: 5, maxContinuations: 0, continuePrompt() {}, cancel() {} },
    undefined,
  )) {
    toolChunks.push(chunk)
  }
  assert.equal(toolChunks.filter((c) => c.type === 'finish').length, 1)
  assert.equal(toolChunks.at(-1)?.reason.kind, 'tool-calls')
  assert.equal(turnLateTool.hasPublishedToolBatch, true)
  turnLateTool.fail(new LlmError('post-pub EOF', 'TRANSPORT', { kind: 'network_error', disposition: 'transient' }))
  assert.equal(turnLateTool.postPublicationFailure?.code, 'TRANSPORT')
  assert.equal(turnLateTool.canDeliverParkedTools, false)

  // 8. Superseding a segment during missingOrContradictory setImmediate recheck does not detach listener or fail the new segment.
  const homeSteerRecheck = mkdtempSync(join(tmpdir(), 'pi-agy-steer-recheck-'))
  t.after(() => rmSync(homeSteerRecheck, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 }))
  let detachCount = 0
  const rSteerRecheck = makeScriptedRuntime(homeSteerRecheck, () => {})
  t.after(() => rSteerRecheck.dispose())
  const fakeProc = {
    alive: true,
    hasExited: false,
    detachListener() {
      detachCount++
    },
    cancel() {},
    async prompt() {
      return { stopReason: 'cancelled' }
    },
  }
  const steerConv = {
    key: 'K-STEER-RECHECK',
    inUse: true,
    ephemeral: false,
    needsRebuild: false,
    poisonedSignature: false,
    lastUsedMs: 0,
    issuedIds: new Set(),
    session: { sessionId: 's-scripted', process: fakeProc, metaFloorIdx: null },
  }
  const steerTurn = new AcpTurn()
  const seg1Token = steerTurn.claimSegment()
  const p1Promise = rSteerRecheck['runPromptSegment'](
    steerConv,
    steerTurn,
    fakeProc,
    steerConv.session,
    [{ type: 'text', text: 'first' }],
    seg1Token,
  )
  // Let proc.prompt() settle into missingOrContradictory's setImmediate, then immediately steer before setImmediate fires.
  await Promise.resolve()
  steerTurn.beginSteer()
  const seg2Token = steerTurn.claimSegment()
  assert.equal(await p1Promise, true)
  assert.equal(detachCount, 0)
  assert.equal(steerTurn.isActive, true)
  assert.equal(steerConv.needsRebuild, false)
  assert.equal(steerTurn.isCurrentSegment(seg2Token), true)
})

test('done(tool_use) with still-parked calls fails and isolates instead of stopping (direct and steer-race)', async (t) => {
  // 1. Direct AcpTurn + pumpStep: step 1 publishes tool-calls while RPC settles tool_use during tool-calls-offer;
  //    step 2 sees done(tool_use) with non-empty parked and must fail + isolate, never stop.
  const turnDirect = new AcpTurn()
  turnDirect.claimSegment()
  const pDirect = turnDirect.invokeTool('bash', { cmd: 'ls' })
  pDirect.catch(() => {})
  const step1Chunks = []
  for await (const chunk of pumpStep(
    turnDirect,
    { parkSettleMs: 5, maxContinuations: 0, continuePrompt() {}, cancel() {} },
    undefined,
  )) {
    step1Chunks.push(chunk)
    if (chunk.type === 'tool-calls-offer') {
      turnDirect.onUpdate({ sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'premature answer' } })
      turnDirect.segmentDone({ stopReason: 'end_turn' })
    }
  }
  assert.equal(step1Chunks.at(-1)?.reason.kind, 'tool-calls')
  assert.equal(turnDirect.parked.size, 1)
  await assert.rejects(
    async () => {
      for await (const _chunk of pumpStep(
        turnDirect,
        { parkSettleMs: 5, maxContinuations: 0, continuePrompt() {}, cancel() {} },
        undefined,
      )) {
        // Should throw on done(tool_use) while parked call remains unresolved.
      }
    },
    (err) => err?.code === 'TRANSPORT' && err?.kind === 'stream_incomplete',
  )
  assert.equal(turnDirect.latestSettlement?.kind, 'error')
  assert.equal(turnDirect.latestSettlement?.needsIsolation, true)
  assert.equal(turnDirect.latestSettlement?.canBecomeCleanCheckpoint, false)

  // 2. Full AntigravityRuntime steer-race: steer prompt resolves end_turn before tool delivery,
  //    leaving parked call unresolved at done(tool_use) -> rejects TRANSPORT, isolates session, rebuilds next turn.
  const { PassThrough } = await import('node:stream')
  const homeSteerEnd = mkdtempSync(join(tmpdir(), 'pi-agy-steer-ended-'))
  t.after(() => rmSync(homeSteerEnd, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 }))
  let sessionCount = 0
  let promptCount = 0
  let mcpServer = null
  let firstSid = null
  const rSteerEnd = new AntigravityRuntime({
    config: { ...DEFAULT_CONFIG, command: fakeAgy, home: homeSteerEnd, requireDoorstop: false },
    spawnAcp: () => {
      const stdin = new PassThrough()
      const stdout = new PassThrough()
      const exited = Promise.withResolvers()
      const terminate = () => exited.resolve({ code: 0, signal: null })
      stdin.on('data', (chunk) => {
        for (const line of String(chunk).split('\n').filter(Boolean)) {
          const req = JSON.parse(line)
          if (req.method === 'initialize') {
            stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { protocolVersion: 1, agentInfo: { name: 'fake', version: '1.5.29' } } })}\n`)
          } else if (req.method === 'session/new') {
            const sid = `s-steer-${++sessionCount}`
            if (firstSid === null) firstSid = sid
            mcpServer = req.params.mcpServers?.[0] ?? null
            stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { sessionId: sid, configOptions: [] } })}\n`)
          } else if (req.method === 'session/set_config_option') {
            stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { configOptions: [] } })}\n`)
          } else if (req.method === 'session/prompt') {
            const n = ++promptCount
            const sid = req.params.sessionId
            if (n === 1) {
              // Invoke MCP tool and intentionally leave prompt #1 pending until steer resolves prompt #2.
              const headers = { 'content-type': 'application/json', accept: 'application/json, text/event-stream' }
              for (const h of mcpServer?.headers ?? []) headers[h.name.toLowerCase()] = h.value
              void fetch(mcpServer.url, {
                method: 'POST',
                headers,
                body: JSON.stringify({
                  jsonrpc: '2.0',
                  id: 1,
                  method: 'tools/call',
                  params: {
                    name: 'bash',
                    arguments: { cmd: 'pwd' },
                    _meta: { 'antigravity.google/conversation_id': sid },
                  },
                }),
              }).catch(() => {})
            } else if (n === 2) {
              // Steer prompt resolves immediately with text + end_turn before prior prompt/delivery settles.
              stdout.write(
                `${JSON.stringify({
                  jsonrpc: '2.0',
                  method: 'session/update',
                  params: { sessionId: sid, update: { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'premature steer stop' } } },
                })}\n`,
              )
              stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { stopReason: 'end_turn' } })}\n`)
            } else {
              stdout.write(
                `${JSON.stringify({
                  jsonrpc: '2.0',
                  method: 'session/update',
                  params: { sessionId: sid, update: { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'rebuilt ok' } } },
                })}\n`,
              )
              stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { stopReason: 'end_turn' } })}\n`)
            }
          } else if (req.method === 'session/close') {
            stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: {} })}\n`)
          }
        }
      })
      return { stdin, stdout, exited: exited.promise, terminate, stderrTail: () => '' }
    },
    runCommand: async () => ({ code: 0, stdout: '1.5.29', stderr: '' }),
    log: { info() {}, warn() {} },
    onModelsChanged() {},
  })
  t.after(() => rSteerEnd.dispose())

  const tool = { name: 'bash', description: 'Run shell.', parameters: { type: 'object' } }
  const step1 = await collect(
    rSteerEnd.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-STEER-END',
      tools: [tool],
      messages: [{ id: 'u1', role: 'user', content: [{ type: 'text', text: 'run' }] }],
    }),
  )
  const callBlock = step1.find((c) => c.type === 'block-end' && c.block.type === 'tool-call')
  assert.ok(callBlock)
  const callId = callBlock.block.id

  const detachSpy = t.mock.method(AcpProcess.prototype, 'detachListener')
  try {
    await assert.rejects(
      () =>
        collect(
          rSteerEnd.stream({
            model: 'gemini-4-argon',
            sessionId: 'S-STEER-END',
            tools: [tool],
            messages: [
              { id: 'u1', role: 'user', content: [{ type: 'text', text: 'run' }] },
              {
                id: 'a1',
                role: 'assistant',
                source: { kind: 'model', provider: 'antigravity-acp' },
                content: [{ type: 'tool-call', id: callId, name: 'bash', arguments: '{"cmd":"pwd"}' }],
              },
              {
                id: 't1',
                role: 'tool',
                toolCallId: callId,
                content: [{ type: 'text', text: 'ok' }],
              },
              { id: 'u2', role: 'user', content: [{ type: 'text', text: 'STEER' }] },
            ],
          }),
        ),
      (err) => err?.code === 'TRANSPORT' && err?.kind === 'stream_incomplete',
    )
    const convSteerEnd = rSteerEnd.conversations.get('S-STEER-END')
    assert.equal(convSteerEnd?.needsRebuild, true)
    assert.equal(detachSpy.mock.calls.some((c) => c.arguments[0] === firstSid), true)
  } finally {
    detachSpy.mock.restore()
  }

  const rebuilt = await collect(
    rSteerEnd.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-STEER-END',
      tools: [tool],
      messages: [{ id: 'u3', role: 'user', content: [{ type: 'text', text: 'after isolate' }] }],
    }),
  )
  assert.equal(rebuilt.at(-1)?.reason.kind, 'stop')
  assert.equal(
    rebuilt.filter((c) => c.type === 'text-delta').map((c) => c.text).join(''),
    'rebuilt ok',
  )
  assert.notEqual(rSteerEnd.conversations.get('S-STEER-END')?.session?.sessionId, firstSid)
})

test('r2 CP3a fixes: sticky text/banner across park->revoke, same-cause 429 cooldown merge, and contradictory/mismatched DB recheck', async (t) => {
  // 1. Sticky segment text & banner flags across invokeTool -> revoke -> refusal/max_tokens/end_turn.
  const turnTextRevoke = new AcpTurn()
  turnTextRevoke.claimSegment()
  turnTextRevoke.onUpdate({
    sessionUpdate: 'agent_message_chunk',
    content: { type: 'text', text: 'Refusal explanation before aborted tool' },
  })
  const acRevoke1 = new AbortController()
  const pRevoke1 = turnTextRevoke.invokeTool('bash', { cmd: 'ls' }, acRevoke1.signal)
  acRevoke1.abort()
  await pRevoke1
  turnTextRevoke.segmentDone({ stopReason: 'refusal' })
  assert.equal(turnTextRevoke.segmentHasSubstantiveText, true)
  assert.equal(turnTextRevoke.latestSettlement?.kind, 'stop')

  const turnBannerRevoke = new AcpTurn()
  turnBannerRevoke.claimSegment()
  turnBannerRevoke.onUpdate({
    sessionUpdate: 'agent_message_chunk',
    content: {
      type: 'text',
      text: `⚠ Our servers are experiencing high traffic right now${' '.repeat(600)}`,
    },
  })
  const acRevoke2 = new AbortController()
  const pRevoke2 = turnBannerRevoke.invokeTool('bash', { cmd: 'ls' }, acRevoke2.signal)
  acRevoke2.abort()
  await pRevoke2
  turnBannerRevoke.segmentDone({ stopReason: 'max_tokens' })
  assert.equal(turnBannerRevoke.segmentHasSubstantiveText, false)
  assert.equal(turnBannerRevoke.segmentHasBannerText, true)
  assert.equal(turnBannerRevoke.latestSettlement?.kind, 'error')
  assert.equal(turnBannerRevoke.latestSettlement?.error?.code, 'EMPTY_RESPONSE')
  assert.equal(turnBannerRevoke.latestSettlement?.reachedModel, true)

  // 2. Same-cause SQLite 429 without retryDelay + RPC 429 with 30s preserves cooldown; incompatible error does not inherit it.
  const baseObs = {
    aborted: false,
    dbPathKind: 'ok',
    hasPendingToolBatch: false,
    segmentHasSubstantiveText: false,
    segmentHasBannerText: false,
    segmentHasThinking: false,
    segmentHasToolCall: false,
    stepHasSubstantiveText: false,
    stepHasToolCall: false,
    continuations: 0,
    maxContinuations: 2,
    outOfOrderObserved: false,
  }
  const rpc429WithDelay = mapError(
    new JsonRpcRemoteError('session/prompt', {
      code: -32603,
      message: 'RESOURCE_EXHAUSTED (code 429)',
      data: { retryDelay: '30s' },
    }),
    { reachedModel: true },
  )
  assert.equal(rpc429WithDelay.code, 'RATE_LIMIT')
  assert.equal(rpc429WithDelay.retryAfterSeconds, 30)

  const merged429 = settleSegment({
    ...baseObs,
    rpcError: rpc429WithDelay,
    turnData: {
      stamp: 's-429',
      segmentState: 'error',
      hiddenError: {
        kind: 'rate_limit',
        code: 'RATE_LIMIT',
        disposition: 'transient',
        message: 'Antigravity rate limit exceeded',
      },
    },
  })
  assert.equal(merged429.kind, 'error')
  assert.equal(merged429.error?.code, 'RATE_LIMIT')
  assert.equal(merged429.error?.retryAfterSeconds, 30)

  const hardQuota = settleSegment({
    ...baseObs,
    rpcError: rpc429WithDelay,
    turnData: {
      stamp: 's-quota',
      segmentState: 'error',
      hiddenError: {
        kind: 'quota',
        code: 'QUOTA',
        disposition: 'permanent',
        message: 'Antigravity quota exceeded',
      },
    },
  })
  assert.equal(hardQuota.kind, 'error')
  assert.equal(hardQuota.error?.code, 'QUOTA')
  assert.equal(hardQuota.error?.retryAfterSeconds, undefined)

  // 3. Contradictory visible answer + end_turn + DB 17 rechecks once when DONE 15 lands next tick;
  //    completed FUNCTION_CALL/MAX_TOKENS not matching end_turn/refusal also rechecks once and catches delayed 17.
  const { DatabaseSync } = await import('node:sqlite')
  const { mkdirSync } = await import('node:fs')
  const varint = (n) => {
    const out = []
    let v = BigInt(n)
    while (v >= 0x80n) {
      out.push(Number((v & 0x7fn) | 0x80n))
      v >>= 7n
    }
    out.push(Number(v))
    return Buffer.from(out)
  }
  const strField = (num, text) => {
    const b = Buffer.from(text, 'utf8')
    return Buffer.concat([varint((num << 3) | 2), varint(b.length), b])
  }
  const bytesField = (num, buf) =>
    Buffer.concat([varint((num << 3) | 2), varint(buf.length), buf])
  const varintField = (num, val) =>
    Buffer.concat([varint((num << 3) | 0), varint(val)])

  const setupDb = (home, sid, setupRows) => {
    const convDir = join(home, 'agy', 'conversations')
    mkdirSync(convDir, { recursive: true })
    const dbPath = join(convDir, `${sid}.db`)
    const db = new DatabaseSync(dbPath)
    try {
      db.exec(`
        CREATE TABLE steps (
          idx INTEGER PRIMARY KEY,
          step_type INTEGER NOT NULL,
          status INTEGER NOT NULL,
          has_subtrajectory INTEGER NOT NULL DEFAULT 0,
          metadata BLOB,
          error_details BLOB,
          task_details BLOB,
          step_payload BLOB
        );
        CREATE TABLE gen_metadata (idx INTEGER PRIMARY KEY, data BLOB NOT NULL);
        CREATE TABLE executor_metadata (idx INTEGER PRIMARY KEY, data BLOB NOT NULL);
      `)
      setupRows(db)
    } finally {
      db.close()
    }
    return dbPath
  }
  const makeDirectRuntime = (home) =>
    new AntigravityRuntime({
      config: { ...DEFAULT_CONFIG, command: fakeAgy, home, requireDoorstop: false },
      spawnAcp: () => {
        throw new Error('unexpected spawnAcp')
      },
      runCommand: async () => ({ code: 0, stdout: '1.5.29', stderr: '' }),
      log: { info() {}, warn() {} },
      onModelsChanged() {},
    })
  const insertStep = (db, idx, row) => {
    const meta = strField(12, 'exec-1')
    let errorDetails = null
    let stepPayload = null
    if (row.stepType === 14) {
      stepPayload = strField(1, row.userText ?? '')
    } else if (row.stepType === 15) {
      stepPayload = Buffer.concat([
        ...(row.response ? [strField(1, row.response)] : []),
        ...(row.stopReason !== undefined ? [varintField(12, row.stopReason)] : []),
      ])
    } else if (row.stepType === 17) {
      errorDetails = Buffer.concat([
        strField(3, row.errorText),
        strField(10, row.errorText),
      ])
      stepPayload = bytesField(3, errorDetails)
    }
    db.prepare(
      'INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, error_details, task_details, step_payload) VALUES (?, ?, ?, 0, ?, ?, NULL, ?)',
    ).run(idx, row.stepType, row.status, meta, errorDetails, stepPayload)
  }

  // 3a. Visible answer + end_turn + step 17 -> DONE 15 STOP_PATTERN written on next tick clears 17 and allows clean checkpoint.
  const homeContradict = mkdtempSync(join(tmpdir(), 'pi-agy-contradict-recheck-'))
  t.after(() => rmSync(homeContradict, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 }))
  const sidContradict = 's-contradict-1'
  const dbPathContradict = setupDb(homeContradict, sidContradict, (db) => {
    insertStep(db, 1, { stepType: 14, status: 3, userText: 'hi' })
  })
  const rContradict = makeDirectRuntime(homeContradict)
  t.after(() => rContradict.dispose())
  const procContradict = {
    alive: true,
    hasExited: false,
    detachListener() {},
    cancel() {},
    async prompt() {
      const db = new DatabaseSync(dbPathContradict)
      insertStep(db, 2, { stepType: 17, status: 3, errorText: 'UNAVAILABLE (code 503): transient' })
      db.close()
      turnContradict.onUpdate({
        sessionUpdate: 'agent_message_chunk',
        content: { type: 'text', text: 'Recovered final answer' },
      })
      setImmediate(() => {
        const db2 = new DatabaseSync(dbPathContradict)
        insertStep(db2, 3, { stepType: 15, status: 3, response: 'Recovered final answer', stopReason: 2 })
        db2.close()
      })
      return { stopReason: 'end_turn' }
    },
  }
  const convContradict = {
    key: 'K-CONTRADICT',
    inUse: true,
    ephemeral: false,
    needsRebuild: false,
    poisonedSignature: false,
    lastUsedMs: 0,
    issuedIds: new Set(),
    session: { sessionId: sidContradict, process: procContradict, metaFloorIdx: null },
  }
  const turnContradict = new AcpTurn()
  const tokContradict = turnContradict.claimSegment()
  const okContradict = await rContradict['runPromptSegment'](
    convContradict,
    turnContradict,
    procContradict,
    convContradict.session,
    [{ type: 'text', text: 'hi' }],
    tokContradict,
  )
  assert.equal(okContradict, true)
  assert.equal(turnContradict.latestSettlement?.kind, 'stop')
  assert.equal(turnContradict.latestSettlement?.canBecomeCleanCheckpoint, true)

  // 3b. Completed FUNCTION_CALL (10) when RPC says end_turn -> rechecks once and catches delayed 17.
  const homeMismatch = mkdtempSync(join(tmpdir(), 'pi-agy-mismatch-recheck-'))
  t.after(() => rmSync(homeMismatch, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 }))
  const sidMismatch = 's-mismatch-1'
  const dbPathMismatch = setupDb(homeMismatch, sidMismatch, (db) => {
    insertStep(db, 1, { stepType: 14, status: 3, userText: 'hi' })
  })
  const rMismatch = makeDirectRuntime(homeMismatch)
  t.after(() => rMismatch.dispose())
  const procMismatch = {
    alive: true,
    hasExited: false,
    detachListener() {},
    cancel() {},
    async prompt() {
      const db = new DatabaseSync(dbPathMismatch)
      insertStep(db, 2, { stepType: 15, status: 3, response: 'tool intent', stopReason: 10 })
      db.close()
      turnMismatch.onUpdate({
        sessionUpdate: 'agent_message_chunk',
        content: { type: 'text', text: 'partial text' },
      })
      setImmediate(() => {
        const db2 = new DatabaseSync(dbPathMismatch)
        insertStep(db2, 3, { stepType: 17, status: 3, errorText: 'QUOTA_EXHAUSTED: daily quota exhausted' })
        db2.close()
      })
      return { stopReason: 'end_turn' }
    },
  }
  const convMismatch = {
    key: 'K-MISMATCH',
    inUse: true,
    ephemeral: false,
    needsRebuild: false,
    poisonedSignature: false,
    lastUsedMs: 0,
    issuedIds: new Set(),
    session: { sessionId: sidMismatch, process: procMismatch, metaFloorIdx: null },
  }
  const turnMismatch = new AcpTurn()
  const tokMismatch = turnMismatch.claimSegment()
  const okMismatch = await rMismatch['runPromptSegment'](
    convMismatch,
    turnMismatch,
    procMismatch,
    convMismatch.session,
    [{ type: 'text', text: 'hi' }],
    tokMismatch,
  )
  assert.equal(okMismatch, false)
  assert.equal(turnMismatch.latestSettlement?.kind, 'error')
  assert.equal(turnMismatch.latestSettlement?.error?.code, 'QUOTA')
})

test('r3 CP3a fixes: recheck retains first step 17 on unreadable/short reread and recovers for visible refusal/max_tokens', async (t) => {
  const { DatabaseSync } = await import('node:sqlite')
  const { mkdirSync, unlinkSync, writeFileSync } = await import('node:fs')
  const varint = (n) => {
    const out = []
    let v = BigInt(n)
    while (v >= 0x80n) {
      out.push(Number((v & 0x7fn) | 0x80n))
      v >>= 7n
    }
    out.push(Number(v))
    return Buffer.from(out)
  }
  const strField = (num, text) => {
    const b = Buffer.from(text, 'utf8')
    return Buffer.concat([varint((num << 3) | 2), varint(b.length), b])
  }
  const bytesField = (num, buf) =>
    Buffer.concat([varint((num << 3) | 2), varint(buf.length), buf])
  const varintField = (num, val) =>
    Buffer.concat([varint((num << 3) | 0), varint(val)])

  const setupDb = (home, sid, setupRows) => {
    const convDir = join(home, 'agy', 'conversations')
    mkdirSync(convDir, { recursive: true })
    const dbPath = join(convDir, `${sid}.db`)
    const db = new DatabaseSync(dbPath)
    try {
      db.exec(`
        CREATE TABLE steps (
          idx INTEGER PRIMARY KEY,
          step_type INTEGER NOT NULL,
          status INTEGER NOT NULL,
          has_subtrajectory INTEGER NOT NULL DEFAULT 0,
          metadata BLOB,
          error_details BLOB,
          task_details BLOB,
          step_payload BLOB
        );
        CREATE TABLE gen_metadata (idx INTEGER PRIMARY KEY, data BLOB NOT NULL);
        CREATE TABLE executor_metadata (idx INTEGER PRIMARY KEY, data BLOB NOT NULL);
      `)
      setupRows(db)
    } finally {
      db.close()
    }
    return dbPath
  }
  const insertStep = (db, idx, row) => {
    const meta = strField(12, 'exec-1')
    let errorDetails = null
    let stepPayload = null
    if (row.stepType === 14) {
      stepPayload = strField(1, row.userText ?? '')
    } else if (row.stepType === 15) {
      stepPayload = Buffer.concat([
        ...(row.response ? [strField(1, row.response)] : []),
        ...(row.stopReason !== undefined ? [varintField(12, row.stopReason)] : []),
      ])
    } else if (row.stepType === 17) {
      errorDetails = Buffer.concat([
        strField(3, row.errorText),
        strField(10, row.errorText),
      ])
      stepPayload = bytesField(3, errorDetails)
    }
    db.prepare(
      'INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, error_details, task_details, step_payload) VALUES (?, ?, ?, 0, ?, ?, NULL, ?)',
    ).run(idx, row.stepType, row.status, meta, errorDetails, stepPayload)
  }
  const makeDirectRuntime = (home) =>
    new AntigravityRuntime({
      config: { ...DEFAULT_CONFIG, command: fakeAgy, home, requireDoorstop: false },
      spawnAcp: () => {
        throw new Error('unexpected spawnAcp')
      },
      runCommand: async () => ({ code: 0, stdout: '1.5.29', stderr: '' }),
      log: { info() {}, warn() {} },
      onModelsChanged() {},
    })

  // 1. First read sees step 17 + visible answer, then DB becomes unreadable before recheck -> retains first failure.
  const homeUnreadable = mkdtempSync(join(tmpdir(), 'pi-agy-recheck-unreadable-'))
  t.after(() => rmSync(homeUnreadable, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 }))
  const sidUnreadable = 's-recheck-unreadable'
  const dbPathUnreadable = setupDb(homeUnreadable, sidUnreadable, (db) => {
    insertStep(db, 1, { stepType: 14, status: 3, userText: 'hi' })
  })
  const rUnreadable = makeDirectRuntime(homeUnreadable)
  t.after(() => rUnreadable.dispose())
  const turnUnreadable = new AcpTurn()
  const procUnreadable = {
    alive: true,
    hasExited: false,
    detachListener() {},
    cancel() {},
    async prompt() {
      const db = new DatabaseSync(dbPathUnreadable)
      insertStep(db, 2, { stepType: 17, status: 3, errorText: 'QUOTA_EXHAUSTED: daily quota exhausted' })
      db.close()
      turnUnreadable.onUpdate({
        sessionUpdate: 'agent_message_chunk',
        content: { type: 'text', text: 'Visible answer before unreadable reread' },
      })
      setImmediate(() => {
        unlinkSync(dbPathUnreadable)
        writeFileSync(dbPathUnreadable, 'not-a-sqlite-db')
      })
      return { stopReason: 'end_turn' }
    },
  }
  const convUnreadable = {
    key: 'K-UNREADABLE',
    inUse: true,
    ephemeral: false,
    needsRebuild: false,
    poisonedSignature: false,
    lastUsedMs: 0,
    issuedIds: new Set(),
    session: { sessionId: sidUnreadable, process: procUnreadable, metaFloorIdx: null },
  }
  const okUnreadable = await rUnreadable['runPromptSegment'](
    convUnreadable,
    turnUnreadable,
    procUnreadable,
    convUnreadable.session,
    [{ type: 'text', text: 'hi' }],
    turnUnreadable.claimSegment(),
  )
  assert.equal(okUnreadable, false)
  assert.equal(turnUnreadable.latestSettlement?.kind, 'error')
  assert.equal(turnUnreadable.latestSettlement?.error?.code, 'QUOTA')

  // 2. First read sees step 17 + visible answer, then DB is shortened to an old DONE 15 at idx <= errorIdx -> retains first failure.
  const homeShort = mkdtempSync(join(tmpdir(), 'pi-agy-recheck-short-'))
  t.after(() => rmSync(homeShort, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 }))
  const sidShort = 's-recheck-short'
  const dbPathShort = setupDb(homeShort, sidShort, (db) => {
    insertStep(db, 1, { stepType: 14, status: 3, userText: 'hi' })
  })
  const rShort = makeDirectRuntime(homeShort)
  t.after(() => rShort.dispose())
  const turnShort = new AcpTurn()
  const procShort = {
    alive: true,
    hasExited: false,
    detachListener() {},
    cancel() {},
    async prompt() {
      const db = new DatabaseSync(dbPathShort)
      insertStep(db, 2, { stepType: 17, status: 3, errorText: 'UNAVAILABLE (code 503): transient' })
      db.close()
      turnShort.onUpdate({
        sessionUpdate: 'agent_message_chunk',
        content: { type: 'text', text: 'Visible answer before short reread' },
      })
      setImmediate(() => {
        const db2 = new DatabaseSync(dbPathShort)
        db2.exec('DELETE FROM steps WHERE idx >= 2')
        insertStep(db2, 2, { stepType: 15, status: 3, response: 'Replaced step', stopReason: 2 })
        db2.close()
      })
      return { stopReason: 'end_turn' }
    },
  }
  const convShort = {
    key: 'K-SHORT',
    inUse: true,
    ephemeral: false,
    needsRebuild: false,
    poisonedSignature: false,
    lastUsedMs: 0,
    issuedIds: new Set(),
    session: { sessionId: sidShort, process: procShort, metaFloorIdx: null },
  }
  const okShort = await rShort['runPromptSegment'](
    convShort,
    turnShort,
    procShort,
    convShort.session,
    [{ type: 'text', text: 'hi' }],
    turnShort.claimSegment(),
  )
  assert.equal(okShort, false)
  assert.equal(turnShort.latestSettlement?.kind, 'error')
  assert.equal(turnShort.latestSettlement?.error?.code, 'SERVER')

  // 3. Visible refusal + step 17 -> late valid DONE 15 (CONTENT_FILTER) recovers to stop (not clean checkpoint).
  const homeRefusal = mkdtempSync(join(tmpdir(), 'pi-agy-recheck-refusal-'))
  t.after(() => rmSync(homeRefusal, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 }))
  const sidRefusal = 's-recheck-refusal'
  const dbPathRefusal = setupDb(homeRefusal, sidRefusal, (db) => {
    insertStep(db, 1, { stepType: 14, status: 3, userText: 'hi' })
  })
  const rRefusal = makeDirectRuntime(homeRefusal)
  t.after(() => rRefusal.dispose())
  const turnRefusal = new AcpTurn()
  const procRefusal = {
    alive: true,
    hasExited: false,
    detachListener() {},
    cancel() {},
    async prompt() {
      const db = new DatabaseSync(dbPathRefusal)
      insertStep(db, 2, { stepType: 17, status: 3, errorText: 'UNAVAILABLE (code 503): transient' })
      db.close()
      turnRefusal.onUpdate({
        sessionUpdate: 'agent_message_chunk',
        content: { type: 'text', text: 'Cannot comply with that request.' },
      })
      setImmediate(() => {
        const db2 = new DatabaseSync(dbPathRefusal)
        insertStep(db2, 3, { stepType: 15, status: 3, response: 'Cannot comply with that request.', stopReason: 11 })
        db2.close()
      })
      return { stopReason: 'refusal' }
    },
  }
  const convRefusal = {
    key: 'K-REFUSAL',
    inUse: true,
    ephemeral: false,
    needsRebuild: false,
    poisonedSignature: false,
    lastUsedMs: 0,
    issuedIds: new Set(),
    session: { sessionId: sidRefusal, process: procRefusal, metaFloorIdx: null },
  }
  const okRefusal = await rRefusal['runPromptSegment'](
    convRefusal,
    turnRefusal,
    procRefusal,
    convRefusal.session,
    [{ type: 'text', text: 'hi' }],
    turnRefusal.claimSegment(),
  )
  assert.equal(okRefusal, true)
  assert.equal(turnRefusal.latestSettlement?.kind, 'stop')
  assert.equal(turnRefusal.latestSettlement?.canBecomeCleanCheckpoint, false)

  // 4. Visible max_tokens + step 17 -> late valid DONE 15 (MAX_TOKENS) recovers to continue.
  const homeMaxTok = mkdtempSync(join(tmpdir(), 'pi-agy-recheck-maxtok-'))
  t.after(() => rmSync(homeMaxTok, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 }))
  const sidMaxTok = 's-recheck-maxtok'
  const dbPathMaxTok = setupDb(homeMaxTok, sidMaxTok, (db) => {
    insertStep(db, 1, { stepType: 14, status: 3, userText: 'hi' })
  })
  const rMaxTok = makeDirectRuntime(homeMaxTok)
  t.after(() => rMaxTok.dispose())
  const turnMaxTok = new AcpTurn()
  const procMaxTok = {
    alive: true,
    hasExited: false,
    detachListener() {},
    cancel() {},
    async prompt() {
      const db = new DatabaseSync(dbPathMaxTok)
      insertStep(db, 2, { stepType: 17, status: 3, errorText: 'UNAVAILABLE (code 503): transient' })
      db.close()
      turnMaxTok.onUpdate({
        sessionUpdate: 'agent_message_chunk',
        content: { type: 'text', text: 'Partial output before max tokens' },
      })
      setImmediate(() => {
        const db2 = new DatabaseSync(dbPathMaxTok)
        insertStep(db2, 3, { stepType: 15, status: 3, response: 'Partial output before max tokens', stopReason: 3 })
        db2.close()
      })
      return { stopReason: 'max_tokens' }
    },
  }
  const convMaxTok = {
    key: 'K-MAXTOK',
    inUse: true,
    ephemeral: false,
    needsRebuild: false,
    poisonedSignature: false,
    lastUsedMs: 0,
    issuedIds: new Set(),
    session: { sessionId: sidMaxTok, process: procMaxTok, metaFloorIdx: null },
  }
  const okMaxTok = await rMaxTok['runPromptSegment'](
    convMaxTok,
    turnMaxTok,
    procMaxTok,
    convMaxTok.session,
    [{ type: 'text', text: 'hi' }],
    turnMaxTok.claimSegment(),
  )
  assert.equal(okMaxTok, true)
  assert.equal(turnMaxTok.latestSettlement?.kind, 'continue')
  assert.equal(turnMaxTok.latestSettlement?.canBecomeCleanCheckpoint, false)

  // 5. First read sees step 17 (503) + visible answer, then newer step 17 (QUOTA) lands -> reports newer QUOTA failure.
  const homeNewerErr = mkdtempSync(join(tmpdir(), 'pi-agy-recheck-newererr-'))
  t.after(() => rmSync(homeNewerErr, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 }))
  const sidNewerErr = 's-recheck-newererr'
  const dbPathNewerErr = setupDb(homeNewerErr, sidNewerErr, (db) => {
    insertStep(db, 1, { stepType: 14, status: 3, userText: 'hi' })
  })
  const rNewerErr = makeDirectRuntime(homeNewerErr)
  t.after(() => rNewerErr.dispose())
  const turnNewerErr = new AcpTurn()
  const procNewerErr = {
    alive: true,
    hasExited: false,
    detachListener() {},
    cancel() {},
    async prompt() {
      const db = new DatabaseSync(dbPathNewerErr)
      insertStep(db, 2, { stepType: 17, status: 3, errorText: 'UNAVAILABLE (code 503): transient' })
      db.close()
      turnNewerErr.onUpdate({
        sessionUpdate: 'agent_message_chunk',
        content: { type: 'text', text: 'Partial output before newer error' },
      })
      setImmediate(() => {
        const db2 = new DatabaseSync(dbPathNewerErr)
        insertStep(db2, 3, { stepType: 17, status: 3, errorText: 'QUOTA_EXHAUSTED: daily quota exhausted' })
        db2.close()
      })
      return { stopReason: 'end_turn' }
    },
  }
  const convNewerErr = {
    key: 'K-NEWERERR',
    inUse: true,
    ephemeral: false,
    needsRebuild: false,
    poisonedSignature: false,
    lastUsedMs: 0,
    issuedIds: new Set(),
    session: { sessionId: sidNewerErr, process: procNewerErr, metaFloorIdx: null },
  }
  const okNewerErr = await rNewerErr['runPromptSegment'](
    convNewerErr,
    turnNewerErr,
    procNewerErr,
    convNewerErr.session,
    [{ type: 'text', text: 'hi' }],
    turnNewerErr.claimSegment(),
  )
  assert.equal(okNewerErr, false)
  assert.equal(turnNewerErr.latestSettlement?.kind, 'error')
  assert.equal(turnNewerErr.latestSettlement?.error?.code, 'QUOTA')
})
