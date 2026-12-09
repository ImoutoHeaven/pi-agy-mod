// End-to-end runtime tests against the scripted local fake ACP agent.
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { spawn } from 'node:child_process'
import { mkdtempSync, readFileSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { CONTEXT_WINDOW_1M, DEFAULT_CONFIG } from '../src/config.ts'
import { CALL_TOOL_NAME, consumeToolDelta, toBridgeTools } from '../src/mcp-bridge.ts'
import { AntigravityRuntime } from '../src/runtime.ts'
import { digest } from '../src/util.ts'

const here = dirname(fileURLToPath(import.meta.url))
const fakeAgy = join(here, 'fake-agy.mjs')

function makeRuntime(t, overrides = {}) {
  const home = mkdtempSync(join(tmpdir(), 'pi-agy-rt-'))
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
      stdout: argv.includes('--version') ? '1.5.25\n' : '{}',
      stderr: '',
    }),
    log: { info: () => {}, warn: () => {} },
    onModelsChanged: () => {},
    ...(overrides.monotonicNow ? { monotonicNow: overrides.monotonicNow } : {}),
  })
  t.after(async () => {
    await runtime.dispose()
    rmSync(home, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 })
  })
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

test('idle-swept session resumes via session/resume without replaying history', async (t) => {
  const logFile = join(mkdtempSync(join(tmpdir(), 'pi-agy-res-')), 'prompts.jsonl')
  t.after(() => rmSync(dirname(logFile), { recursive: true, force: true }))
  let now = 1_000
  const { runtime } = makeRuntime(t, {
    config: { idleSessionTtlMs: 1_000 },
    env: { FAKE_AGY_LOG: logFile },
    monotonicNow: () => now,
  })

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

test('failed mid-turn steer cancels the prior prompt, fails cleanly, and rebuilds on the next turn', async (t) => {
  const logDir = mkdtempSync(join(tmpdir(), 'pi-agy-steer-err-'))
  const logFile = join(logDir, 'prompts.jsonl')
  const cancelFile = join(logDir, 'cancels.log')
  t.after(() => rmSync(logDir, { recursive: true, force: true }))
  const { runtime } = makeRuntime(t, {
    env: { FAKE_AGY_LOG: logFile, FAKE_AGY_CANCEL_LOG: cancelFile },
  })
  const tool = { name: 'bash', description: 'Run shell.', parameters: { type: 'object' } }

  const step1 = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-STEER-ERR',
      system: 'Sys.',
      tools: [tool],
      messages: [
        { id: 'u1', role: 'user', content: [{ type: 'text', text: 'CALL bash {"cmd":"ls"}' }] },
      ],
    }),
  )
  const callId = step1.find((c) => c.type === 'block-end' && c.block.type === 'tool-call').block.id

  await assert.rejects(
    () =>
      collect(
        runtime.stream({
          model: 'gemini-4-argon',
          sessionId: 'S-STEER-ERR',
          system: 'Sys.',
          tools: [tool],
          messages: [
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
            { id: 'u2', role: 'user', content: [{ type: 'text', text: 'STEER_ERR' }] },
          ],
        }),
      ),
    /synthetic steer error/,
  )

  const recovered = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-STEER-ERR',
      system: 'Sys.',
      tools: [tool],
      messages: [
        { id: 'u1', role: 'user', content: [{ type: 'text', text: 'NEXT_TURN' }] },
      ],
    }),
  )
  assert.equal(recovered.at(-1)?.reason.kind, 'stop')
  const entries = readFileSync(logFile, 'utf8')
    .trim()
    .split('\n')
    .map((l) => JSON.parse(l))
  assert.equal(entries.length, 3)
  assert.notEqual(entries[2].session, entries[0].session)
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

test('reused session returning -32002 before output transparently rebuilds and replays history once', async (t) => {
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
  assert.notEqual(runtime.conversations.get('S-STALE')?.session?.sessionId, staleSid)

  const entries = readFileSync(logFile, 'utf8')
    .trim()
    .split('\n')
    .map((line) => JSON.parse(line))
  const last = entries.at(-1)
  assert.notEqual(last.session, staleSid)
  assert.ok(last.text.includes('<conversation_history>'))
  assert.ok(last.text.includes('turn 2 after drop'))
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
