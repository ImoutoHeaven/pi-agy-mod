import assert from 'node:assert/strict'
import { spawn } from 'node:child_process'
import {
  existsSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join } from 'node:path'
import { DatabaseSync } from 'node:sqlite'
import { Writable } from 'node:stream'
import { test } from 'node:test'
import { fileURLToPath } from 'node:url'
import {
  createAgentSessionFromServices,
  createAgentSessionRuntime,
  createAgentSessionServices,
  SessionManager,
  SettingsManager,
} from '@earendil-works/pi-coding-agent'
import agyExtension from '../index.ts'
import { binaryFingerprint } from '../src/preflight.ts'

const here = dirname(fileURLToPath(import.meta.url))
const fakeAgy = join(here, 'fake-agy.mjs')
const PROVIDER = 'antigravity-acp'

function restoreEnv(key, value) {
  delete process.env[key]
  if (value !== undefined) process.env[key] = value
}

function readDbSteps(home, sessionId) {
  const dbPath = join(home, 'agy', 'conversations', `${sessionId}.db`)
  if (!existsSync(dbPath)) return []
  const db = new DatabaseSync(dbPath, { open: true, readOnly: true })
  try {
    return db
      .prepare('SELECT idx, step_type, status FROM steps ORDER BY idx ASC')
      .all()
  } finally {
    db.close()
  }
}

async function createBoundaryHarness(t, options = {}) {
  const home = mkdtempSync(join(tmpdir(), 'pi-boundary-agy-'))
  const agentDir = mkdtempSync(join(tmpdir(), 'pi-boundary-agent-'))
  const sessionDir = mkdtempSync(join(tmpdir(), 'pi-boundary-sess-'))
  const workDir = mkdtempSync(join(tmpdir(), 'pi-boundary-cwd-'))
  const fakeAgyLogPath = join(home, 'fake-agy.jsonl')

  const prevHome = process.env.PI_AGY_HOME
  const prevCommand = process.env.PI_AGY_COMMAND
  process.env.PI_AGY_HOME = home
  process.env.PI_AGY_COMMAND = fakeAgy

  writeFileSync(
    join(home, 'catalog.json'),
    JSON.stringify({
      models: [
        { id: 'gemini-4-argon', name: 'Gemini 4 Argon' },
        { id: 'gemini-4-neon', name: 'Gemini 4 Neon' },
      ],
      byModel: {
        'gemini-4-argon': ['low', 'medium', 'high'],
        'gemini-4-neon': ['low', 'medium', 'high', 'xhigh'],
      },
      supportsImage: true,
      binaryFingerprint: binaryFingerprint(fakeAgy),
    }),
  )

  const acpTrace = { opens: [], configs: [], prompts: [] }
  const events = []
  const extensionErrors = []
  const toolExecCounts = new Map()
  const children = new Set()

  const spawnTracedFakeAcp = (argv, cwd) => {
    const child = spawn(process.execPath, [argv[0], ...argv.slice(1)], {
      cwd,
      env: {
        ...process.env,
        FAKE_AGY_REALISTIC_STEPS: '1',
        FAKE_AGY_LOG: fakeAgyLogPath,
      },
      stdio: ['pipe', 'pipe', 'pipe'],
    })
    children.add(child)
    const pendingOpens = new Map()
    let stderr = ''
    let stdoutBuf = ''
    child.stderr.on('data', (chunk) => {
      stderr += String(chunk)
    })
    child.stdout.on('data', (chunk) => {
      stdoutBuf += String(chunk)
      const lines = stdoutBuf.split('\n')
      stdoutBuf = lines.pop() ?? ''
      for (const line of lines) {
        if (!line.trim()) continue
        let msg
        try {
          msg = JSON.parse(line)
        } catch {
          continue
        }
        if (msg.id !== undefined && pendingOpens.has(msg.id)) {
          acpTrace.opens.push({
            ...pendingOpens.get(msg.id),
            sessionId: msg.result?.sessionId,
            error: msg.error,
          })
          pendingOpens.delete(msg.id)
        }
      }
    })
    const exited = new Promise((resolve) => {
      child.once('exit', (code, signal) => {
        children.delete(child)
        resolve({ code, signal })
      })
    })
    let stdinBuf = ''
    const tracedStdin = new Writable({
      write(chunk, encoding, cb) {
        stdinBuf +=
          typeof chunk === 'string'
            ? chunk
            : Buffer.from(chunk).toString('utf8')
        const lines = stdinBuf.split('\n')
        stdinBuf = lines.pop() ?? ''
        for (const line of lines) {
          if (!line.trim()) continue
          const req = JSON.parse(line)
          if (
            req.method === 'session/new' ||
            req.method === 'session/resume' ||
            req.method === 'session/fork'
          ) {
            pendingOpens.set(req.id, {
              method: req.method,
              ...(req.params?.sessionId !== undefined
                ? { sourceSessionId: req.params.sessionId }
                : {}),
            })
          } else if (req.method === 'session/set_config_option') {
            acpTrace.configs.push({
              sessionId: req.params?.sessionId,
              configId: req.params?.configId,
              value: req.params?.value,
            })
          } else if (req.method === 'session/prompt') {
            const promptBlocks = req.params?.prompt ?? []
            acpTrace.prompts.push({
              sessionId: req.params?.sessionId,
              prompt: structuredClone(promptBlocks),
              text: promptBlocks
                .filter((b) => b.type === 'text')
                .map((b) => b.text)
                .join(''),
              images: promptBlocks.filter((b) => b.type === 'image'),
            })
          }
        }
        child.stdin.write(chunk, encoding, cb)
      },
      final(cb) {
        child.stdin.end(cb)
      },
    })
    return {
      stdin: tracedStdin,
      stdout: child.stdout,
      exited,
      stderrTail: () => stderr,
      terminate: () => child.kill(),
    }
  }

  const customTools = (options.toolNames ?? ['calc_tool']).map((name) => ({
    name,
    label: name,
    description: `Neutral test tool ${name}`,
    parameters: {
      type: 'object',
      properties: { value: { type: 'string' } },
      required: ['value'],
      additionalProperties: false,
    },
    async execute(_toolCallId, params) {
      toolExecCounts.set(name, (toolExecCounts.get(name) ?? 0) + 1)
      return {
        content: [{ type: 'text', text: `neutral:${name}:${params.value}` }],
      }
    },
  }))

  const settingsManager = SettingsManager.inMemory({
    retry: {
      enabled: options.retryEnabled ?? false,
      maxRetries: 2,
      baseDelayMs: 5,
      maxAgentDelayMs: 10,
    },
    compaction: {
      enabled: false,
      keepRecentTokens: 1,
    },
  })

  const state = {
    home,
    acpTrace,
    readFakeAgyLog: () =>
      existsSync(fakeAgyLogPath)
        ? readFileSync(fakeAgyLogPath, 'utf8')
            .split('\n')
            .filter(Boolean)
            .map((line) => JSON.parse(line))
        : [],
    events,
    extensionErrors,
    toolExecCounts,
    session: undefined,
    agentRuntime: undefined,
  }

  const createRuntime = async ({
    cwd,
    agentDir: runtimeAgentDir,
    sessionManager,
    sessionStartEvent,
  }) => {
    const factories = [
      (pi) =>
        agyExtension(pi, {
          requireDoorstop: false,
          spawnAcp: spawnTracedFakeAcp,
          runCommand: async () => ({ code: 0, stdout: '1.5.29', stderr: '' }),
        }),
    ]
    if (options.neutralExtension) {
      factories.push((pi) => options.neutralExtension(pi, state))
    }
    const services = await createAgentSessionServices({
      cwd,
      agentDir: runtimeAgentDir,
      settingsManager,
      resourceLoaderOptions: {
        noExtensions: true,
        noSkills: true,
        noPromptTemplates: true,
        noThemes: true,
        noContextFiles: true,
        extensionFactories: factories,
      },
    })
    const targetModel = services.modelRuntime.getModel(
      PROVIDER,
      'gemini-4-argon',
    )
    assert.ok(targetModel, 'expected antigravity-acp model in ModelRuntime')
    const created = await createAgentSessionFromServices({
      services,
      sessionManager,
      model: targetModel,
      thinkingLevel: 'medium',
      noTools: 'builtin',
      customTools,
      sessionStartEvent,
    })
    await created.session.bindExtensions({
      onError: (err) => extensionErrors.push(err),
    })
    return { ...created, services, diagnostics: services.diagnostics }
  }

  const agentRuntime = await createAgentSessionRuntime(createRuntime, {
    cwd: workDir,
    agentDir,
    sessionManager: SessionManager.create(workDir, sessionDir),
    sessionStartEvent: { type: 'session_start', reason: 'startup' },
  })
  state.agentRuntime = agentRuntime
  state.session = agentRuntime.session
  let unsubscribe = agentRuntime.session.subscribe((ev) => events.push(ev))
  agentRuntime.setRebindSession(async (nextSession) => {
    unsubscribe()
    state.session = nextSession
    unsubscribe = nextSession.subscribe((ev) => events.push(ev))
  })

  t.after(async () => {
    unsubscribe()
    await agentRuntime.dispose()
    for (const child of children) {
      try {
        child.kill()
      } catch {
        // Ignore already-exited fake child.
      }
    }
    restoreEnv('PI_AGY_HOME', prevHome)
    restoreEnv('PI_AGY_COMMAND', prevCommand)
    for (const dir of [home, agentDir, sessionDir, workDir]) {
      rmSync(dir, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 })
    }
  })

  return state
}

test('compaction retaining completed tool batch + same-turn same-content custom_message twice keeps batch, delivers both messages, and never re-runs tool', async (t) => {
  let keptToolCallEntryId
  const h = await createBoundaryHarness(t, {
    neutralExtension: (pi) => {
      let appendedOnToolTurn = false
      pi.on('turn_end', (event) => {
        if (event.toolResults.length > 0 && !appendedOnToolTurn) {
          appendedOnToolTurn = true
          keptToolCallEntryId = event.messageEntryId
          return {
            entries: [
              ...event.entries,
              {
                type: 'custom_message',
                customType: 'neutral-note',
                content: 'same-turn-custom-note',
                display: true,
              },
              {
                type: 'custom_message',
                customType: 'neutral-note',
                content: 'same-turn-custom-note',
                display: true,
              },
            ],
          }
        }
        return undefined
      })
      pi.on('session_before_compact', () => ({
        compaction: {
          summary: 'retained-tool-compaction',
          firstKeptEntryId: keptToolCallEntryId,
          tokensBefore: 1000,
        },
      }))
    },
  })

  await h.session.prompt('INPLACE_CALL calc_tool {"value":"one"}')
  assert.equal(h.extensionErrors.length, 0)
  assert.equal(h.toolExecCounts.get('calc_tool'), 1)
  assert.ok(keptToolCallEntryId, 'expected assistant toolCall entry ID')
  assert.equal(
    h.acpTrace.opens.length,
    1,
    'Turn 1 tool loop must complete on a single ACP session without rebuilding parked handoff',
  )
  assert.ok(
    h.events.some((e) => e.type === 'agent_settled' && e.aborted === false),
    'expected clean agent_settled after turn 1',
  )

  await h.session.compact()
  const promptsBeforeTurn2 = h.acpTrace.prompts.length
  const opensBeforeTurn2 = h.acpTrace.opens.length

  await h.session.prompt('after retained compaction')
  assert.equal(h.extensionErrors.length, 0)
  assert.equal(
    h.toolExecCounts.get('calc_tool'),
    1,
    'completed tool batch must not re-execute after compaction',
  )

  const newPrompts = h.acpTrace.prompts.slice(promptsBeforeTurn2)
  assert.equal(newPrompts.length, 1)
  const sent = newPrompts[0].text
  const summaryPos = sent.indexOf('retained-tool-compaction')
  const toolCallPos = sent.indexOf('<tool_call ')
  const toolResultPos = sent.indexOf('neutral:calc_tool:one')
  const firstNotePos = sent.indexOf('same-turn-custom-note')
  const secondNotePos = sent.indexOf('same-turn-custom-note', firstNotePos + 1)
  const tailUserPos = sent.indexOf('after retained compaction')

  assert.ok(summaryPos >= 0, 'compaction summary must be projected')
  assert.ok(toolCallPos > summaryPos, 'retained tool call must follow summary')
  assert.ok(toolResultPos > toolCallPos, 'retained tool result must follow call')
  assert.ok(firstNotePos > toolResultPos, 'first custom_message must follow tool result')
  assert.ok(
    secondNotePos > firstNotePos,
    'second identical-content custom_message must be preserved without deduplication',
  )
  assert.ok(tailUserPos > secondNotePos, 'new user input must follow custom messages')

  const opensAfter = h.acpTrace.opens.slice(opensBeforeTurn2)
  assert.equal(opensAfter.length, 1)
  assert.equal(opensAfter[0].method, 'session/new')
  const dbSteps = readDbSteps(h.home, newPrompts[0].sessionId)
  assert.ok(
    dbSteps.some((r) => r.step_type === 15 && r.status === 3),
    'ACP SQLite DB must retain completed PlannerResponse step 15',
  )
})

test('compaction dropping entire tool batch + dropped drafts + before/after agent_settled custom_message delivery', async (t) => {
  let cancelNextCompaction = true
  let beforeSettleCount = 0
  let afterSettleInserted = false
  let customHookPhase = 'drop-draft'

  const h = await createBoundaryHarness(t, {
    neutralExtension: (pi, state) => {
      pi.on('agent_before_settle', (event) => {
        beforeSettleCount++
        if (customHookPhase === 'drop-draft') {
          return {
            entries: [
              ...event.entries,
              {
                type: 'custom_message',
                customType: 'dropped-draft',
                content: 'DROPPED_DRAFT_SHOULD_NOT_COMMIT',
                display: true,
              },
            ],
          }
        }
        if (customHookPhase === 'before-settle-note') {
          return {
            entries: [
              ...event.entries,
              {
                type: 'custom_message',
                customType: 'settle-note',
                content: 'before-settle-note',
                display: true,
              },
            ],
          }
        }
        return undefined
      })
      pi.on('agent_before_settle', (event) => {
        if (customHookPhase === 'drop-draft') {
          return {
            entries: event.entries.filter(
              (d) => d.customType !== 'dropped-draft',
            ),
          }
        }
        return undefined
      })
      pi.on('agent_settled', () => {
        if (customHookPhase === 'before-settle-note' && !afterSettleInserted) {
          afterSettleInserted = true
          pi.sendMessage(
            {
              customType: 'after-settle-note',
              content: 'after-settle-note',
              display: true,
            },
            { triggerTurn: false },
          )
        }
      })
      pi.on('session_before_compact', () => {
        if (cancelNextCompaction) {
          cancelNextCompaction = false
          return { cancel: true }
        }
        const entries = state.session.sessionManager.getBranch()
        return {
          compaction: {
            summary: 'dropped-batch-compaction',
            firstKeptEntryId: entries.at(-1)?.id,
            tokensBefore: 1000,
          },
        }
      })
    },
  })

  await h.session.prompt('INPLACE_CALL calc_tool {"value":"dropme"}')
  assert.equal(h.toolExecCounts.get('calc_tool'), 1)
  assert.ok(beforeSettleCount >= 1)
  assert.equal(
    JSON.stringify(h.session.sessionManager.getEntries()).includes(
      'DROPPED_DRAFT_SHOULD_NOT_COMMIT',
    ),
    false,
    'dropped boundary draft must never enter SessionManager',
  )

  await assert.rejects(() => h.session.compact(), /Compaction cancelled/)
  assert.equal(h.events.findLast((e) => e.type === 'compaction_end')?.aborted, true)

  customHookPhase = 'before-settle-note'
  await h.session.prompt('plain turn before settle notes')
  assert.equal(afterSettleInserted, true, 'expected after-settle custom_message')

  customHookPhase = 'idle'
  await h.session.prompt('check settle notes')
  const settleCheckPrompt = h.acpTrace.prompts.at(-1).text
  const beforePos = settleCheckPrompt.indexOf('before-settle-note')
  const afterPos = settleCheckPrompt.indexOf('after-settle-note')
  const checkPos = settleCheckPrompt.indexOf('check settle notes')
  assert.ok(beforePos >= 0, 'before-settle custom_message must be delivered')
  assert.ok(afterPos > beforePos, 'after-settle custom_message must follow before-settle note')
  assert.ok(checkPos > afterPos, 'next user prompt must follow both settle notes')

  await h.session.compact()
  assert.equal(h.events.findLast((e) => e.type === 'compaction_end')?.aborted, false)

  await h.session.sendCustomMessage(
    {
      customType: 'post-compact',
      content: 'post-compact-custom-note',
      display: true,
    },
    { triggerTurn: false },
  )

  const promptsBeforeFinal = h.acpTrace.prompts.length
  const opensBeforeFinal = h.acpTrace.opens.length
  await h.session.prompt('after drop-batch compaction')

  assert.equal(h.extensionErrors.length, 0)
  assert.equal(h.toolExecCounts.get('calc_tool'), 1)
  const finalPrompts = h.acpTrace.prompts.slice(promptsBeforeFinal)
  assert.equal(finalPrompts.length, 1)
  const finalPrompt = finalPrompts[0].text
  assert.equal(
    finalPrompt.includes('DROPPED_DRAFT_SHOULD_NOT_COMMIT'),
    false,
    'dropped draft must never reach ACP',
  )
  assert.equal(
    finalPrompt.includes('neutral:calc_tool:dropme'),
    false,
    'dropped tool batch must not be re-injected after compaction',
  )
  const sumPos = finalPrompt.indexOf('dropped-batch-compaction')
  const postCompactPos = finalPrompt.indexOf('post-compact-custom-note')
  const finalUserPos = finalPrompt.indexOf('after drop-batch compaction')
  assert.ok(sumPos >= 0)
  assert.ok(postCompactPos > sumPos)
  assert.ok(finalUserPos > postCompactPos)

  assert.equal(
    h.acpTrace.opens.slice(opensBeforeFinal).filter((o) => o.method === 'session/new').length,
    1,
    'compaction dropping context must rebuild cleanly with one session/new',
  )
  const dbSteps = readDbSteps(h.home, finalPrompts[0].sessionId)
  assert.ok(dbSteps.some((r) => r.step_type === 15 && r.status === 3))
})

test('inherited half-batch fork clears stale parent failure, never claims/resumes or re-runs tools, and sends ordered prompt', async (t) => {
  const h = await createBoundaryHarness(t, {
    toolNames: ['tool_a', 'tool_b'],
  })

  await h.session.prompt(
    [
      'PCALL tool_a {"value":"alpha"} ;; tool_b {"value":"beta"}',
      'STEP 17 UNAVAILABLE (code 503): parent_step17_failure',
      'STOP end_turn',
    ].join('\n'),
  )
  assert.equal(h.toolExecCounts.get('tool_a'), 1)
  assert.equal(h.toolExecCounts.get('tool_b'), 1)

  const parentAssistantErr = h.session.state.messages
    .filter((m) => m.role === 'assistant')
    .at(-1)
  assert.equal(parentAssistantErr?.stopReason, 'error')
  assert.ok(parentAssistantErr?.errorMessage)

  const firstToolResultEntry = h.session.sessionManager
    .getBranch()
    .find((e) => e.type === 'message' && e.message?.role === 'toolResult')
  assert.ok(firstToolResultEntry, 'expected persisted toolResult entry to fork at')

  const parentOpensCount = h.acpTrace.opens.length
  const parentPromptCount = h.acpTrace.prompts.length
  const parentSid = h.acpTrace.prompts.at(-1)?.sessionId

  const forkRes = await h.agentRuntime.fork(firstToolResultEntry.id, {
    position: 'at',
  })
  assert.equal(forkRes.cancelled, false)
  assert.equal(
    h.session.state.messages.some((m) => m.stopReason === 'error'),
    false,
    'forked session must not contain parent stale error',
  )

  await h.session.prompt('continue after half-batch fork')
  assert.equal(h.extensionErrors.length, 0)
  assert.equal(h.toolExecCounts.get('tool_a'), 1, 'inherited tool_a must not re-execute on fork')
  assert.equal(h.toolExecCounts.get('tool_b'), 1, 'inherited tool_b must not re-execute on fork')

  const finalAssistant = h.session.state.messages
    .filter((m) => m.role === 'assistant')
    .at(-1)
  assert.equal(
    finalAssistant?.stopReason,
    'stop',
    `expected clean stop on half-batch fork, got ${finalAssistant?.stopReason}: ${finalAssistant?.errorMessage}`,
  )

  const forkOpens = h.acpTrace.opens.slice(parentOpensCount)
  assert.equal(forkOpens.length, 1)
  assert.equal(
    forkOpens[0].method,
    'session/new',
    'half-batch fork with incomplete tool group must rebuild cleanly, never resume/fork parent parked batch',
  )
  assert.notEqual(forkOpens[0].sessionId, parentSid)

  const forkPrompts = h.acpTrace.prompts.slice(parentPromptCount)
  assert.equal(forkPrompts.length, 1)
  const sent = forkPrompts[0].text
  assert.equal(
    sent.includes(parentAssistantErr.errorMessage),
    false,
    'stale parent failure message must never leak into forked prompt',
  )
  assert.equal(
    sent.includes('<assistant>'),
    false,
    'stale parent assistant turn must not appear in half-batch fork replay',
  )
  assert.equal(
    sent.includes('neutral:tool_b:beta'),
    false,
    'omitted second tool result must not appear in half-batch fork replay',
  )
  assert.ok(sent.includes('neutral:tool_a:alpha'))
  assert.ok(sent.includes('continue after half-batch fork'))
  assert.ok(
    sent.indexOf('neutral:tool_a:alpha') <
      sent.indexOf('continue after half-batch fork'),
  )
  const forkDbSteps = readDbSteps(h.home, forkPrompts[0].sessionId)
  assert.ok(forkDbSteps.some((r) => r.step_type === 15 && r.status === 3))
  assert.equal(forkDbSteps.some((r) => r.step_type === 17), false)
})

test('safe-point model and effort switch updates ACP configOptions, and mid-batch switch isolates without re-running tools', async (t) => {
  let switchOnToolResult = false
  let targetNeonModel
  let targetArgonModel

  const h = await createBoundaryHarness(t, {
    neutralExtension: (pi, state) => {
      pi.on('tool_result', async () => {
        if (!switchOnToolResult) return
        switchOnToolResult = false
        await state.session.setModel(targetArgonModel)
        state.session.setThinkingLevel('low')
      })
    },
  })

  targetNeonModel = h.session.modelRuntime.getModel(PROVIDER, 'gemini-4-neon')
  targetArgonModel = h.session.modelRuntime.getModel(PROVIDER, 'gemini-4-argon')
  assert.ok(targetNeonModel && targetArgonModel)

  await h.session.prompt('turn 1 argon medium')
  assert.equal(h.acpTrace.opens.length, 1)
  assert.equal(h.acpTrace.opens[0].method, 'session/new')
  assert.equal(h.acpTrace.prompts.at(-1).text, 'turn 1 argon medium')
  const firstSid = h.acpTrace.prompts.at(-1).sessionId

  await h.session.setModel(targetNeonModel)
  h.session.setThinkingLevel('xhigh')
  const configsBeforeT2 = h.acpTrace.configs.length

  await h.session.prompt('turn 2 neon xhigh')
  assert.equal(
    h.acpTrace.opens.length,
    1,
    'safe-point model/effort switch should reuse the live ACP session',
  )
  assert.deepEqual(
    h.acpTrace.configs.slice(configsBeforeT2).map((c) => [c.configId, c.value]),
    [
      ['model', 'gemini-4-neon'],
      ['thought_level', 'xhigh'],
    ],
  )
  const t2Prompt = h.acpTrace.prompts.at(-1)
  assert.equal(t2Prompt.sessionId, firstSid)
  assert.ok(t2Prompt.text.includes('turn 2 neon xhigh'))
  assert.equal(h.readFakeAgyLog().at(-1)?.model, 'gemini-4-neon')
  assert.equal(h.readFakeAgyLog().at(-1)?.level, 'xhigh')
  assert.ok(
    h.events.some((e) => e.type === 'agent_settled' && e.aborted === false),
  )

  switchOnToolResult = true
  const opensBeforeT3 = h.acpTrace.opens.length
  const configsBeforeT3 = h.acpTrace.configs.length
  await h.session.prompt('INPLACE_CALL calc_tool {"value":"mid-switch"}')

  assert.equal(h.extensionErrors.length, 0)
  assert.equal(
    h.toolExecCounts.get('calc_tool'),
    1,
    'mid-batch model/effort switch must replay tool result without re-running tool',
  )
  const midSwitchOpens = h.acpTrace.opens.slice(opensBeforeT3)
  assert.deepEqual(
    midSwitchOpens.map((o) => o.method),
    ['session/fork', 'session/resume'],
    `mid-batch model/effort switch must isolate parked prompt and recover via fork+resume (got ${JSON.stringify(midSwitchOpens)})`,
  )
  const recoveredSid = midSwitchOpens[0].sessionId
  assert.equal(midSwitchOpens[1].sessionId, recoveredSid)
  assert.notEqual(recoveredSid, firstSid)
  assert.ok(
    h.acpTrace.configs
      .slice(configsBeforeT3)
      .some(
        (c) =>
          c.sessionId === recoveredSid &&
          c.configId === 'thought_level' &&
          c.value === 'low',
      ),
    'recovered ACP session must apply target effort low',
  )
  const postSwitchPrompt = h.acpTrace.prompts.at(-1)
  assert.equal(postSwitchPrompt.sessionId, recoveredSid)
  assert.ok(postSwitchPrompt.text.includes('neutral:calc_tool:mid-switch'))
  const agyEntry = h.readFakeAgyLog().at(-1)
  assert.equal(agyEntry?.session, recoveredSid)
  assert.equal(agyEntry?.model, 'gemini-4-argon')
  assert.equal(agyEntry?.level, 'low')
  const dbSteps = readDbSteps(h.home, recoveredSid)
  assert.ok(dbSteps.some((r) => r.step_type === 15 && r.status === 3))
})

test('tool preview cancel (ACP refusal to stop and Pi terminate) yields zero Pi executions and cleanly settles next turn', async (t) => {
  let blockTools = false
  const h = await createBoundaryHarness(t, {
    neutralExtension: (pi) => {
      pi.on('tool_call', () => {
        if (!blockTools) return undefined
        return {
          block: true,
          reason: 'preview cancelled by user',
          terminate: true,
        }
      })
    },
  })

  // 1. ACP tool preview rejected before toolUse -> stop with 0 Pi tool executions.
  await h.session.prompt('SPOOFCALL calc_tool {"value":"spoof"}')
  assert.equal(h.extensionErrors.length, 0)
  assert.equal(
    h.toolExecCounts.get('calc_tool') ?? 0,
    0,
    'refused ACP tool preview must yield stop with zero Pi tool executions',
  )
  const spoofAssistant = h.session.state.messages
    .filter((m) => m.role === 'assistant')
    .at(-1)
  assert.equal(spoofAssistant?.stopReason, 'stop')
  assert.equal(
    spoofAssistant.content.some((b) => b.type === 'toolCall'),
    false,
  )

  // 2. Pi tool_call preview cancel with terminate: true stops Turn 2 with 0 executions,
  // and Turn 3 delivers the cancelled result and new user prompt cleanly.
  blockTools = true
  const promptsBeforeBlocked = h.acpTrace.prompts.length
  await h.session.prompt('INPLACE_CALL calc_tool {"value":"never-run"}')
  assert.equal(
    h.toolExecCounts.get('calc_tool') ?? 0,
    0,
    'blocked tool preview must result in zero Pi tool executions',
  )
  assert.equal(
    h.acpTrace.prompts.length - promptsBeforeBlocked,
    1,
    'terminate: true must stop agent loop without issuing a second model turn',
  )
  const blockedToolResult = h.session.state.messages.find(
    (m) => m.role === 'toolResult',
  )
  assert.equal(blockedToolResult?.isError, true)
  assert.ok(
    h.events.some((e) => e.type === 'agent_settled' && e.aborted === false),
  )

  blockTools = false
  await h.session.prompt('continue after preview cancel')
  assert.equal(h.extensionErrors.length, 0)
  assert.equal(
    h.toolExecCounts.get('calc_tool') ?? 0,
    0,
    'cancelled tool batch must not re-run on subsequent turn',
  )
  const finalAssistant = h.session.state.messages
    .filter((m) => m.role === 'assistant')
    .at(-1)
  assert.equal(finalAssistant?.stopReason, 'stop')
  const finalText = finalAssistant.content
    .filter((b) => b.type === 'text')
    .map((b) => b.text)
    .join('')
  assert.ok(finalText.includes('preview cancelled by user'))
  assert.ok(finalText.includes('continue after preview cancel'))
  assert.ok(
    finalText.indexOf('preview cancelled by user') <
      finalText.indexOf('continue after preview cancel'),
  )
  const dbSteps = readDbSteps(h.home, h.acpTrace.prompts.at(-1).sessionId)
  assert.ok(dbSteps.some((r) => r.step_type === 132 && r.status === 3))
  assert.ok(dbSteps.some((r) => r.step_type === 15 && r.status === 3))
})

test('real Pi AgentSession auto-retry with real extension omits failed 503 attempt, retries cleanly, and halts on permanent error', async (t) => {
  let injectMode = 'transient-503'
  let attemptSeen = 0
  const h = await createBoundaryHarness(t, {
    retryEnabled: true,
    neutralExtension: (pi) => {
      pi.on('before_provider_request', (event) => {
        const payload = event.payload
        attemptSeen++
        if (injectMode === 'transient-503' && attemptSeen === 1) {
          injectMode = 'none'
          return {
            ...payload,
            messages: [
              ...payload.messages.slice(0, -1),
              {
                ...payload.messages.at(-1),
                content: [
                  {
                    type: 'text',
                    text: 'STEP 17 UNAVAILABLE (code 503): Service temporarily unavailable\nSTOP end_turn',
                  },
                ],
              },
            ],
          }
        }
        if (injectMode === 'permanent-403') {
          injectMode = 'none'
          return {
            ...payload,
            messages: [
              ...payload.messages.slice(0, -1),
              {
                ...payload.messages.at(-1),
                content: [
                  {
                    type: 'text',
                    text: 'STEP 17 PERMISSION_DENIED (code 403): forbidden\nSTOP end_turn',
                  },
                ],
              },
            ],
          }
        }
        return undefined
      })
    },
  })

  await h.session.prompt('hello with transient 503')
  assert.equal(attemptSeen, 2)
  const retryStart = h.events.find((e) => e.type === 'auto_retry_start')
  const retryEnd = h.events.find((e) => e.type === 'auto_retry_end')
  assert.ok(retryStart, 'expected auto_retry_start on transient 503')
  assert.equal(retryStart.attempt, 1)
  assert.equal(retryEnd?.success, true)

  const projectedAssistants = h.session.sessionManager
    .buildSessionProjection()
    .messages.filter((m) => m.role === 'assistant')
  assert.equal(projectedAssistants.length, 1)
  assert.equal(projectedAssistants[0].stopReason, 'stop')

  const retryPrompt = h.acpTrace.prompts.at(-1)
  assert.equal(
    retryPrompt.text.includes('Service temporarily unavailable'),
    false,
    'failed attempt must be omitted from retry prompt',
  )
  const cleanDbSteps = readDbSteps(h.home, retryPrompt.sessionId)
  assert.ok(cleanDbSteps.some((r) => r.step_type === 15 && r.status === 3))
  assert.equal(
    cleanDbSteps.some((r) => r.step_type === 17),
    false,
    'winning ACP session DB must not retain unresolved step 17',
  )

  h.events.length = 0
  const opensBeforePerm = h.acpTrace.opens.length
  const attemptsBeforePerm = attemptSeen
  injectMode = 'permanent-403'
  await h.session.prompt('trigger permanent error')
  assert.equal(attemptSeen - attemptsBeforePerm, 1)
  assert.equal(
    h.events.some((e) => e.type === 'auto_retry_start'),
    false,
    'permanent 403 must halt without retry',
  )
  const finalErr = h.session.state.messages
    .filter((m) => m.role === 'assistant')
    .at(-1)
  assert.equal(finalErr?.stopReason, 'error')
  assert.equal(h.acpTrace.opens.length, opensBeforePerm)
  const cpEntries = h.session.sessionManager
    .getEntries()
    .filter((e) => e.type === 'custom' && e.customType === 'pi-agy-checkpoint')
  assert.equal(cpEntries.length, 1, 'permanent error must not revoke prior clean checkpoint')
})
