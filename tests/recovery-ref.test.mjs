import assert from 'node:assert/strict'
import { spawn } from 'node:child_process'
import {
  copyFileSync,
  existsSync,
  mkdirSync,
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
  convertToLlm,
  createAgentSessionFromServices,
  createAgentSessionRuntime,
  createAgentSessionServices,
  SessionManager,
  SettingsManager,
} from '@earendil-works/pi-coding-agent'
import agyExtension from '../index.ts'
import {
  CHECKPOINT_ENTRY_TYPE,
  RECOVERY_REF_ENTRY_TYPE,
  inspectCommittedBranch,
} from '../src/branch.ts'
import {
  EMPTY_INPUT_CONTINUATION,
  RETRY_TOOL_CONTINUATION_PROMPT,
  matchPrefixAndProjectTail,
  splitSystem,
} from '../src/history.ts'
import { requestMessages } from '../src/pi-stream.ts'
import { binaryFingerprint } from '../src/preflight.ts'
import {
  AntigravityRuntime,
  parseSessionRecoveryRef,
} from '../src/runtime.ts'
import { readSessionToolsSidecar } from '../src/session-db.ts'

const here = dirname(fileURLToPath(import.meta.url))
const fakeAgy = join(here, 'fake-agy.mjs')
const PROVIDER = 'antigravity-acp'

function restoreEnv(key, value) {
  delete process.env[key]
  if (value !== undefined) process.env[key] = value
}

async function createRecoveryHarness(t, options = {}) {
  const home = options.home ?? mkdtempSync(join(tmpdir(), 'pi-ref-agy-'))
  const agentDir = options.agentDir ?? mkdtempSync(join(tmpdir(), 'pi-ref-agent-'))
  const sessionDir = options.sessionDir ?? mkdtempSync(join(tmpdir(), 'pi-ref-sess-'))
  const workDir = options.workDir ?? mkdtempSync(join(tmpdir(), 'pi-ref-cwd-'))
  const cleanupDirs = options.home ? [] : [home, agentDir, sessionDir, workDir]

  const prevHome = process.env.PI_AGY_HOME
  const prevCommand = process.env.PI_AGY_COMMAND
  process.env.PI_AGY_HOME = home
  process.env.PI_AGY_COMMAND = fakeAgy

  if (!existsSync(join(home, 'catalog.json'))) {
    writeFileSync(
      join(home, 'catalog.json'),
      JSON.stringify({
        models: [{ id: 'gemini-4-argon', name: 'Gemini 4 Argon' }],
        byModel: { 'gemini-4-argon': ['low', 'medium', 'high'] },
        supportsImage: true,
        binaryFingerprint: binaryFingerprint(fakeAgy),
      }),
    )
  }

  const acpTrace = { opens: [], prompts: [] }
  const events = []
  const extensionErrors = []
  const toolExecCounts = new Map()
  const children = new Set()

  const spawnTracedFakeAcp = (argv, cwd) => {
    const child = spawn(process.execPath, [argv[0], ...argv.slice(1)], {
      cwd,
      env: {
        ...process.env,
        FAKE_AGY_REALISTIC_STEPS: options.realisticSteps ?? '1',
      },
      stdio: ['pipe', 'pipe', 'pipe'],
    })
    children.add(child)
    const pendingOpens = new Map()
    const pendingCloses = new Set()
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
        } else if (msg.id !== undefined && pendingCloses.has(msg.id)) {
          pendingCloses.delete(msg.id)
          options.onSessionClose?.(state)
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
          } else if (req.method === 'session/close') {
            pendingCloses.add(req.id)
          } else if (req.method === 'session/prompt') {
            const promptBlocks = req.params?.prompt ?? []
            acpTrace.prompts.push({
              sessionId: req.params?.sessionId,
              prompt: structuredClone(promptBlocks),
              text: promptBlocks
                .filter((b) => b.type === 'text')
                .map((b) => b.text)
                .join(''),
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
      if (options.onToolExecute) {
        await options.onToolExecute(name, params, state)
      }
      return {
        content: [{ type: 'text', text: `neutral:${name}:${params.value}` }],
      }
    },
  }))

  const settingsManager = SettingsManager.inMemory({
    retry: {
      enabled: options.retryEnabled ?? false,
      maxRetries: 1,
      baseDelayMs: 5,
      maxAgentDelayMs: 10,
    },
    compaction: {
      enabled: false,
      keepRecentTokens: 1,
    },
  })

  let capturedApi
  const state = {
    home,
    agentDir,
    sessionDir,
    workDir,
    acpTrace,
    events,
    extensionErrors,
    toolExecCounts,
    children,
    spawnTracedFakeAcp,
    getApi: () => capturedApi,
    session: undefined,
    agentRuntime: undefined,
  }

  const createRuntime = async ({
    cwd,
    agentDir: runtimeAgentDir,
    sessionManager,
    sessionStartEvent,
  }) => {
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
        extensionFactories: [
          (pi) => {
            capturedApi = pi
            agyExtension(pi, {
              requireDoorstop: false,
              spawnAcp: spawnTracedFakeAcp,
              runCommand: async () => ({ code: 0, stdout: '1.5.29', stderr: '' }),
              ...(options.createRuntime ? { createRuntime: options.createRuntime } : {}),
            })
          },
        ],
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

  const sessionManager =
    options.sessionManager ?? SessionManager.create(workDir, sessionDir)
  const sessionStartEvent = options.sessionStartEvent ?? {
    type: 'session_start',
    reason: 'startup',
  }
  const agentRuntime = await createAgentSessionRuntime(createRuntime, {
    cwd: workDir,
    agentDir,
    sessionManager,
    sessionStartEvent,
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
    await agentRuntime.dispose().catch(() => {})
    for (const child of children) {
      try {
        child.kill()
      } catch {
        // Ignore already-exited fake child.
      }
    }
    restoreEnv('PI_AGY_HOME', prevHome)
    restoreEnv('PI_AGY_COMMAND', prevCommand)
    for (const dir of cleanupDirs) {
      try {
        rmSync(dir, { recursive: true, force: true, maxRetries: 8, retryDelay: 50 })
      } catch {
        // Best-effort temp dir cleanup on Windows.
      }
    }
  })

  return state
}

test('two completed tools then 17+error abnormal settle issues idempotent pi-agy-recovery-ref, and Pi restart forks+resumes without full history', async (t) => {
  const h1 = await createRecoveryHarness(t)

  await h1.session.prompt(
    'PCALL calc_tool {"value":"alpha"} ;; calc_tool {"value":"beta"}\nSTEP 17 UNAVAILABLE (code 503): chain error after two completed\nSTOP end_turn',
  )
  assert.equal(h1.extensionErrors.length, 0)
  assert.equal(h1.toolExecCounts.get('calc_tool'), 2)

  const sm1 = h1.session.sessionManager
  const entries1 = sm1.getEntries()
  const assistantErr = entries1.findLast(
    (e) => e.type === 'message' && e.message.role === 'assistant',
  )
  assert.equal(assistantErr?.message.stopReason, 'error')
  assert.equal(
    entries1.filter(
      (e) => e.type === 'custom' && e.customType === CHECKPOINT_ENTRY_TYPE,
    ).length,
    0,
    'abnormal settle must not write clean pi-agy-checkpoint',
  )
  const refEntries = entries1.filter(
    (e) => e.type === 'custom' && e.customType === RECOVERY_REF_ENTRY_TYPE,
  )
  assert.equal(refEntries.length, 1, 'expected one pi-agy-recovery-ref on abnormal settle')

  const ref = parseSessionRecoveryRef(refEntries[0].data)
  assert.ok(ref, 'pi-agy-recovery-ref must parse cleanly')
  const toolResults = entries1.filter(
    (e) => e.type === 'message' && e.message.role === 'toolResult',
  )
  assert.equal(toolResults.length, 2)
  assert.equal(ref.piSessionId, sm1.getSessionId())
  assert.equal(ref.anchorEntryId, toolResults[1].id)
  assert.equal(ref.coveredCount, 4, '[u1, a1(2 calls), tr_a, tr_b]')
  assert.equal(ref.knownIds.length, 4)
  assert.equal(ref.compactionId, undefined)
  assert.ok(ref.lastStepIdx >= 0)

  const refJson = JSON.stringify(refEntries[0].data)
  assert.equal('issuedIds' in refEntries[0].data, false)
  assert.equal('pendingAnswer' in refEntries[0].data, false)
  assert.equal('advertisedTools' in refEntries[0].data, false)
  assert.equal(refJson.includes('alpha'), false)
  assert.equal(refJson.includes('beta'), false)
  assert.equal(refJson.includes('chain error'), false)

  const acpSid1 = h1.acpTrace.opens[0].sessionId
  assert.equal(ref.acpSessionId, acpSid1)
  assert.equal(
    existsSync(join(h1.home, 'agy', 'conversations', `${acpSid1}.db`)),
    true,
  )
  assert.ok(readSessionToolsSidecar(h1.home, acpSid1))

  // Idempotent on repeated agent_settled.
  await h1.session.extensionRunner.emit({ type: 'agent_settled', aborted: false })
  assert.equal(
    sm1
      .getEntries()
      .filter(
        (e) => e.type === 'custom' && e.customType === RECOVERY_REF_ENTRY_TYPE,
      ).length,
    1,
  )

  const sessionFile = sm1.getSessionFile()
  assert.ok(sessionFile)
  await h1.agentRuntime.dispose()

  // Simulate full Pi process restart: open saved session file with fresh runtime & trace.
  const reopenedSm = SessionManager.open(sessionFile, h1.sessionDir)
  const h2 = await createRecoveryHarness(t, {
    home: h1.home,
    agentDir: h1.agentDir,
    sessionDir: h1.sessionDir,
    workDir: h1.workDir,
    sessionManager: reopenedSm,
    sessionStartEvent: { type: 'session_start', reason: 'resume' },
  })
  const restartedInsp = inspectCommittedBranch(reopenedSm, PROVIDER)
  assert.equal(restartedInsp.candidates.length, 0)
  assert.equal(restartedInsp.recoveryRefs.length, 1)

  await h2.session.prompt('SAY recovered-after-restart')
  assert.equal(h2.extensionErrors.length, 0)
  assert.equal(h2.toolExecCounts.get('calc_tool'), undefined, 'must never re-run tools after restart')
  assert.deepEqual(
    h2.acpTrace.opens.map((o) => o.method),
    ['session/fork', 'session/resume'],
  )
  assert.equal(h2.acpTrace.opens[0].sourceSessionId, acpSid1)
  assert.equal(h2.acpTrace.prompts.length, 1)
  assert.equal(
    h2.acpTrace.prompts[0].text.includes('<conversation_history>'),
    false,
    'must fork recovery-ref instead of full conversation_history replay',
  )
  assert.equal(
    reopenedSm
      .getEntries()
      .filter((e) => e.type === 'custom' && e.customType === CHECKPOINT_ENTRY_TYPE)
      .length,
    1,
    'clean turn after recovery-ref restart should persist clean pi-agy-checkpoint',
  )

  // Subsequent turn reuses the live forked session without re-opening or full replay.
  await h2.session.prompt('SAY follow-up-on-fork')
  assert.equal(h2.acpTrace.opens.length, 2)
  assert.equal(h2.acpTrace.prompts.length, 2)
  assert.equal(
    h2.acpTrace.prompts[1].text.includes('<conversation_history>'),
    false,
  )
  await h2.agentRuntime.dispose()
})

test('changed paths, compaction, prefix edit, cross-session fork, onPayload mutation, and tamper are rejected while post-anchor omission preserves ref', async (t) => {
  const h = await createRecoveryHarness(t)
  await h.session.prompt(
    'INPLACE_CALL calc_tool {"value":"guard"}\nSTEP 17 UNAVAILABLE (code 503): err after batch\nSTOP end_turn',
  )
  const sm = h.session.sessionManager
  const entries = sm.getEntries()
  const u1 = entries.find((e) => e.type === 'message' && e.message.role === 'user')
  const tr1 = entries.find(
    (e) => e.type === 'message' && e.message.role === 'toolResult',
  )
  const errAssistant = entries.findLast(
    (e) => e.type === 'message' && e.message.role === 'assistant',
  )
  const refEntry = entries.find(
    (e) => e.type === 'custom' && e.customType === RECOVERY_REF_ENTRY_TYPE,
  )
  assert.ok(u1 && tr1 && errAssistant && refEntry)

  // Post-anchor auto-retry omission (replacement: null on error assistant) keeps recovery-ref valid.
  sm.appendContextEdit(errAssistant.id, null)
  assert.equal(inspectCommittedBranch(sm, PROVIDER).recoveryRefs.length, 1)

  // Empty tail after recovery-ref projects RETRY_TOOL_CONTINUATION_PROMPT (not EMPTY_INPUT_CONTINUATION).
  const validInsp = inspectCommittedBranch(sm, PROVIDER)
  const validRef = validInsp.recoveryRefs[0]
  const emptyTailMatch = matchPrefixAndProjectTail(
    {
      systemHash: validRef.systemHash,
      messages: [
        { id: 'u1', role: 'user', content: [{ type: 'text', text: 'x' }] },
        {
          id: 'a1',
          role: 'assistant',
          source: { kind: 'model', provider: PROVIDER },
          content: [
            {
              type: 'tool-call',
              id: tr1.message.toolCallId,
              name: 'calc_tool',
              arguments: JSON.stringify({ value: 'guard' }),
            },
          ],
        },
        {
          id: 't1',
          role: 'tool',
          toolCallId: tr1.message.toolCallId,
          isError: false,
          content: [{ type: 'text', text: 'neutral:calc_tool:guard' }],
        },
      ],
      provider: PROVIDER,
    },
    {
      systemHash: validRef.systemHash,
      checkpointKnownIds: validRef.knownIds,
      requireAdjacentAssistant: false,
      projectionDigest: validRef.projectionDigest,
      anchorEntryId: validRef.anchorEntryId,
      toolsDigest: validRef.toolsDigest,
      knownTools: validRef.knownTools,
      checkpointHasHistory: validRef.hasHistory,
    },
  )
  // Expect rejection when user text ('x') does not match original prompt (onPayload/content check).
  assert.equal(emptyTailMatch, undefined)

  // Match against exact projected covered messages yields RETRY_TOOL_CONTINUATION_PROMPT,
  // while an onPayload edit to either user text or assistant text/thinking is strictly rejected.
  const projectedMsgs = splitSystem({
    model: 'gemini-4-argon',
    tools: [],
    messages: requestMessages(
      convertToLlm(
        sm
          .buildSessionProjection()
          .entries.flatMap((e) => e.messages),
      ),
    ),
  }).messages.slice(0, 3)
  const refCandidate = {
    systemHash: validRef.systemHash,
    checkpointKnownIds: validRef.knownIds,
    requireAdjacentAssistant: false,
    projectionDigest: validRef.projectionDigest,
    anchorEntryId: validRef.anchorEntryId,
    toolsDigest: validRef.toolsDigest,
    knownTools: validRef.knownTools,
    checkpointHasHistory: validRef.hasHistory,
  }
  const exactToolMatch = matchPrefixAndProjectTail(
    {
      systemHash: validRef.systemHash,
      messages: projectedMsgs,
      provider: PROVIDER,
    },
    refCandidate,
  )
  assert.equal(exactToolMatch?.coveredCount, 3)
  assert.equal(exactToolMatch?.tailKind, 'empty_tool_continuation')
  assert.deepEqual(exactToolMatch?.blocks, [
    { type: 'text', text: RETRY_TOOL_CONTINUATION_PROMPT },
  ])
  assert.notEqual(RETRY_TOOL_CONTINUATION_PROMPT, EMPTY_INPUT_CONTINUATION)

  // Strict onPayload check: mutating assistant content (even keeping same toolCall and id) must reject!
  const mutatedAssistant = structuredClone(projectedMsgs)
  mutatedAssistant[1] = {
    ...mutatedAssistant[1],
    content: [
      { type: 'text', text: 'injected-assistant-text' },
      ...mutatedAssistant[1].content.filter((b) => b.type === 'tool-call'),
    ],
  }
  assert.equal(
    matchPrefixAndProjectTail(
      {
        systemHash: validRef.systemHash,
        messages: mutatedAssistant,
        provider: PROVIDER,
      },
      refCandidate,
    ),
    undefined,
  )

  const sessionFile = sm.getSessionFile()
  assert.ok(sessionFile)
  await h.agentRuntime.dispose()

  // Tamper parser & branch invariants on isolated in-memory clones.
  const baseData = refEntry.data
  assert.equal(parseSessionRecoveryRef({ ...baseData, issuedIds: [] }), undefined)
  assert.equal(parseSessionRecoveryRef({ ...baseData, pendingAnswer: { text: 'x', provider: PROVIDER } }), undefined)
  assert.equal(parseSessionRecoveryRef({ ...baseData, effort: 'bogus' }), undefined)
  assert.equal(parseSessionRecoveryRef({ ...baseData, coveredCount: 99 }), undefined)

  const cloneFile = (tag) => {
    const copyPath = join(h.sessionDir, `copy-${tag}.jsonl`)
    copyFileSync(sessionFile, copyPath)
    return SessionManager.open(copyPath, h.sessionDir)
  }

  // 1. Sibling branch off ancestor path rejects recovery-ref.
  const branchSm = cloneFile('branch')
  branchSm.branch(u1.id)
  branchSm.appendMessage({
    role: 'user',
    content: [{ type: 'text', text: 'sibling branch' }],
    timestamp: Date.now(),
  })
  assert.equal(inspectCommittedBranch(branchSm, PROVIDER).recoveryRefs.length, 0)

  // 2. Prefix context_edit targeting u1 or tr1 rejects recovery-ref.
  const editSm = cloneFile('edit')
  editSm.appendContextEdit(u1.id, {
    role: 'user',
    content: [{ type: 'text', text: 'edited u1' }],
    timestamp: Date.now(),
  })
  assert.equal(inspectCommittedBranch(editSm, PROVIDER).recoveryRefs.length, 0)

  // 3. Compaction after recovery-ref rejects recovery-ref.
  const compactSm = cloneFile('compact')
  compactSm.appendCompaction('summary', tr1.id, 500)
  assert.equal(inspectCommittedBranch(compactSm, PROVIDER).recoveryRefs.length, 0)

  // 4. Forked Pi session (different piSessionId) does not read parent recovery-ref.
  const forkBase = cloneFile('forkbase')
  const forkedFile = forkBase.createBranchedSession(refEntry.id)
  assert.ok(forkedFile)
  const forkedSm = SessionManager.open(forkedFile, h.sessionDir)
  assert.equal(
    inspectCommittedBranch(forkedSm, PROVIDER, {
      forkPreviousSessionFile: forkBase.getSessionFile(),
    }).recoveryRefs.length,
    0,
  )

  // 5. Tampered knownTools (__proto__) and tampered trajectoryDigest / missing sidecar fail runtime recovery.
  const tamperedRef = JSON.parse(
    JSON.stringify(baseData).replace(
      '"calc_tool":',
      '"__proto__":"evil","calc_tool":',
    ),
  )
  const protoSm = SessionManager.create(h.workDir, h.sessionDir)
  for (const e of entries) {
    if (e.type === 'message') protoSm.appendMessage(e.message)
  }
  protoSm.appendCustomEntry(RECOVERY_REF_ENTRY_TYPE, {
    ...tamperedRef,
    piSessionId: protoSm.getSessionId(),
  })
  assert.equal(inspectCommittedBranch(protoSm, PROVIDER).recoveryRefs.length, 0)

  // Real runtime rejects tampered trajectoryDigest on disk and falls back to session/new.
  const corruptDir = mkdtempSync(join(tmpdir(), 'pi-ref-tamper-'))
  t.after(() => rmSync(corruptDir, { recursive: true, force: true }))
  const tamperSm = SessionManager.open(sessionFile, h.sessionDir)
  const tamperBranch = inspectCommittedBranch(tamperSm, PROVIDER)
  assert.equal(tamperBranch.recoveryRefs.length, 1)
  const badTrajRef = {
    ...tamperBranch.recoveryRefs[0],
    trajectoryDigest: `sha256:v1:${'f'.repeat(64)}`,
  }
  const rt = new AntigravityRuntime({
    config: {
      home: h.home,
      command: fakeAgy,
      provider: PROVIDER,
      displayName: 'Antigravity',
      requireDoorstop: false,
      maxLiveSessions: 2,
      idleSessionTtlMs: 60_000,
      turnInactivityTimeoutMs: 10_000,
      parkSettleMs: 50,
      longDecodeContinuations: 1,
      defaultEffort: 'medium',
      steerAckTimeoutMs: 5_000,
    },
    spawnAcp: h.spawnTracedFakeAcp,
    runCommand: async () => ({ code: 0, stdout: '1.5.29', stderr: '' }),
    log: { info: () => {}, warn: () => {} },
    onModelsChanged: () => {},
  })
  t.after(async () => {
    await rt.dispose({ preserveArtifacts: true })
  })
  rt.syncBranchState(tamperSm.getSessionId(), {
    ...tamperBranch.state,
    recoveryRefs: [badTrajRef],
  })
  h.acpTrace.opens.length = 0
  h.acpTrace.prompts.length = 0
  for await (const _chunk of rt.stream({
    model: 'gemini-4-argon',
    sessionId: tamperSm.getSessionId(),
    tools: [
      {
        name: 'calc_tool',
        description: 'Neutral test tool calc_tool',
        parameters: {
          type: 'object',
          properties: { value: { type: 'string' } },
          required: ['value'],
          additionalProperties: false,
        },
      },
    ],
    messages: [
      {
        id: 'u-tamper',
        role: 'user',
        content: [
          {
            type: 'text',
            text: 'INPLACE_CALL calc_tool {"value":"guard"}\nSTEP 17 UNAVAILABLE (code 503): err after batch\nSTOP end_turn',
          },
        ],
      },
      {
        id: 'a-tamper',
        role: 'assistant',
        source: { kind: 'model', provider: PROVIDER },
        content: [
          {
            type: 'tool-call',
            id: tr1.message.toolCallId,
            name: 'calc_tool',
            arguments: JSON.stringify({ value: 'guard' }),
          },
        ],
      },
      {
        id: 't-tamper',
        role: 'tool',
        toolCallId: tr1.message.toolCallId,
        isError: false,
        content: [{ type: 'text', text: 'neutral:calc_tool:guard' }],
      },
      {
        id: 'u-next',
        role: 'user',
        content: [{ type: 'text', text: 'SAY fallback-ok\nSTOP end_turn' }],
      },
    ],
  })) {
    // drain
  }
  assert.equal(h.acpTrace.opens[0]?.method, 'session/new')
  assert.equal(
    h.acpTrace.prompts[0]?.text.includes('<conversation_history>'),
    true,
  )
})

test('same-process isolated verified tool snapshot protects DB/sidecar across worker exit and forks without full history', async (t) => {
  // Prompt 1: tool completes in SQLite, then STOP cancelled sets needsIsolation=true.
  const hNoRetry = await createRecoveryHarness(t, { retryEnabled: false })
  await hNoRetry.session.prompt(
    'INPLACE_CALL calc_tool {"value":"iso"}\nSTOP cancelled',
  )
  assert.equal(hNoRetry.toolExecCounts.get('calc_tool'), 1)
  const sid1 = hNoRetry.acpTrace.opens[0].sessionId
  assert.ok(sid1)

  // Verify DB and sidecar still exist even though session was isolated (`STOP cancelled`).
  assert.equal(
    existsSync(join(hNoRetry.home, 'agy', 'conversations', `${sid1}.db`)),
    true,
  )
  assert.ok(readSessionToolsSidecar(hNoRetry.home, sid1))

  // While the old worker is still alive and holds an unclosed claim on sid1, reuse is blocked;
  // once the worker exits, the protected verified tool snapshot forks cleanly in the same process.
  const activeWorkers = [...hNoRetry.children]
  assert.equal(activeWorkers.length, 1)
  const workerExited = new Promise((resolve) => {
    activeWorkers[0].once('exit', resolve)
  })
  activeWorkers[0].kill()
  await workerExited
  await new Promise((resolve) => setImmediate(resolve))

  assert.equal(
    existsSync(join(hNoRetry.home, 'agy', 'conversations', `${sid1}.db`)),
    true,
    'protected verified tool DB must survive worker exit',
  )
  assert.ok(
    readSessionToolsSidecar(hNoRetry.home, sid1),
    'protected verified tool sidecar must survive worker exit',
  )

  // Same-process Turn 2 must fork sid1 (not resume, not session/new with <conversation_history>) and not re-run calc_tool.
  await hNoRetry.session.prompt('SAY after-isolated-exit')
  assert.equal(hNoRetry.toolExecCounts.get('calc_tool'), 1)
  assert.equal(hNoRetry.acpTrace.opens.length, 2)
  assert.equal(hNoRetry.acpTrace.opens[1].method, 'session/fork')
  assert.equal(hNoRetry.acpTrace.opens[1].sourceSessionId, sid1)
  assert.equal(
    hNoRetry.acpTrace.prompts[1].text.includes('<conversation_history>'),
    false,
  )
})

test('plain first failed batch with no SQLite completion evidence writes no pi-agy-recovery-ref', async (t) => {
  // 1. Tool batch without SQLite 132 evidence (`FAKE_AGY_REALISTIC_STEPS=0`).
  const hNoDb = await createRecoveryHarness(t, { realisticSteps: '0' })
  await hNoDb.session.prompt(
    'CALL calc_tool {"value":"noev"}\nSTEP 17 UNAVAILABLE (code 503): no db evidence\nSTOP end_turn',
  )
  const smNoDb = hNoDb.session.sessionManager
  assert.equal(
    smNoDb
      .getEntries()
      .filter(
        (e) =>
          e.type === 'custom' &&
          (e.customType === RECOVERY_REF_ENTRY_TYPE ||
            e.customType === CHECKPOINT_ENTRY_TYPE),
      ).length,
    0,
  )

  // 2. Plain failed prompt with no tools at all.
  const hPlain = await createRecoveryHarness(t)
  await hPlain.session.prompt(
    'STEP 17 UNAVAILABLE (code 503): plain failure\nSTOP end_turn',
  )
  // 3. Mismatched pre-existing sidecar on disk prevents publishing an unusable recovery-ref.
  const hBadSidecar = await createRecoveryHarness(t, { toolNames: ['calc_tool'] })
  await hBadSidecar.session.prompt(
    'INPLACE_CALL calc_tool {"value":"sidecar"}\nSTOP cancelled',
  )
  const sidBadSc = hBadSidecar.acpTrace.opens[0].sessionId
  const smBadSc = hBadSidecar.session.sessionManager
  const existingRefs = smBadSc
    .getEntries()
    .filter((e) => e.type === 'custom' && e.customType === RECOVERY_REF_ENTRY_TYPE)
  assert.equal(existingRefs.length, 1)
  // Overwrite sidecar with mismatched tool schema and verify captureRecoveryRef refuses to publish a second ref if re-evaluated.
  writeFileSync(
    join(hBadSidecar.home, 'agy', 'conversations', `${sidBadSc}.tools.json`),
    JSON.stringify([
      {
        name: 'other_tool',
        description: 'mismatched',
        parameters: { type: 'object', properties: {} },
      },
    ]),
  )
  // Delete the existing ref from a fresh copy / verify runtime refuses to fork with mismatched sidecar.
  const inspBadSc = inspectCommittedBranch(smBadSc, PROVIDER)
  assert.equal(inspBadSc.recoveryRefs.length, 1)
  await hBadSidecar.session.prompt('SAY mismatched-sidecar-fallback\nSTOP end_turn')
  assert.equal(
    hBadSidecar.acpTrace.opens.at(-1)?.method,
    'session/new',
    'mismatched sidecar must reject recovery-ref and fall back cleanly',
  )
})

test('sequential batches promote prior proven batch across worker death, advance when batch 2 completes, and never persist past an unproven gap', async (t) => {
  // 1. Sequential batches: batch 1 completes, batch 2 parks, worker dies during batch 2 tool execution.
  const hSeqDeath = await createRecoveryHarness(t, {
    onToolExecute: async (_name, params, st) => {
      if (params.value === 'seq2') {
        const activeWorkers = [...st.children]
        assert.equal(activeWorkers.length, 1)
        const exited = new Promise((resolve) => {
          activeWorkers[0].once('exit', resolve)
        })
        activeWorkers[0].kill()
        await exited
        await new Promise((resolve) => setImmediate(resolve))
      }
    },
  })
  await hSeqDeath.session.prompt(
    'INPLACE_CALL calc_tool {"value":"seq1"}\nINPLACE_CALL calc_tool {"value":"seq2"}\nSAY seq-done\nSTOP end_turn',
  )
  assert.equal(hSeqDeath.toolExecCounts.get('calc_tool'), 2)
  const smSeq = hSeqDeath.session.sessionManager
  const trSeq = smSeq
    .getEntries()
    .filter((e) => e.type === 'message' && e.message.role === 'toolResult')
  assert.equal(trSeq.length, 2)
  const refsSeq = smSeq
    .getEntries()
    .filter((e) => e.type === 'custom' && e.customType === RECOVERY_REF_ENTRY_TYPE)
  assert.equal(refsSeq.length, 1)
  const parsedSeqRef = parseSessionRecoveryRef(refsSeq[0].data)
  assert.ok(parsedSeqRef)
  assert.equal(parsedSeqRef.anchorEntryId, trSeq[0].id)
  assert.equal(parsedSeqRef.coveredCount, 3)

  const sidSeq = hSeqDeath.acpTrace.opens[0].sessionId
  assert.equal(
    existsSync(join(hSeqDeath.home, 'agy', 'conversations', `${sidSeq}.db`)),
    true,
  )
  assert.ok(readSessionToolsSidecar(hSeqDeath.home, sidSeq))

  const seqFile = smSeq.getSessionFile()
  assert.ok(seqFile)
  await hSeqDeath.agentRuntime.dispose()

  const hSeqRestart = await createRecoveryHarness(t, {
    home: hSeqDeath.home,
    agentDir: hSeqDeath.agentDir,
    sessionDir: hSeqDeath.sessionDir,
    workDir: hSeqDeath.workDir,
    sessionManager: SessionManager.open(seqFile, hSeqDeath.sessionDir),
    sessionStartEvent: { type: 'session_start', reason: 'resume' },
  })
  await hSeqRestart.session.prompt('SAY after-seq-death')
  assert.equal(hSeqRestart.toolExecCounts.get('calc_tool'), undefined)
  assert.deepEqual(
    hSeqRestart.acpTrace.opens.map((o) => o.method),
    ['session/fork', 'session/resume'],
  )
  assert.equal(hSeqRestart.acpTrace.opens[0].sourceSessionId, sidSeq)
  assert.equal(
    hSeqRestart.acpTrace.prompts[0].text.includes('neutral:calc_tool:seq1'),
    false,
    'covered batch 1 must not be replayed after fork',
  )
  assert.equal(
    hSeqRestart.acpTrace.prompts[0].text.includes('neutral:calc_tool:seq2'),
    true,
    'uncovered batch 2 must be projected in mixed tail',
  )
  assert.equal(
    hSeqRestart.acpTrace.prompts[0].text.includes('after-seq-death'),
    true,
  )
  await hSeqRestart.agentRuntime.dispose()

  // 2. Sequential batches: both batch 1 and batch 2 complete in SQLite before 17+error -> ref advances to batch 2 (coveredCount=5).
  const hSeqAdv = await createRecoveryHarness(t)
  await hSeqAdv.session.prompt(
    'INPLACE_CALL calc_tool {"value":"adv1"}\nINPLACE_CALL calc_tool {"value":"adv2"}\nSTEP 17 UNAVAILABLE (code 503): err after batch 2\nSTOP end_turn',
  )
  const smAdv = hSeqAdv.session.sessionManager
  const trAdv = smAdv
    .getEntries()
    .filter((e) => e.type === 'message' && e.message.role === 'toolResult')
  assert.equal(trAdv.length, 2)
  const refsAdv = smAdv
    .getEntries()
    .filter((e) => e.type === 'custom' && e.customType === RECOVERY_REF_ENTRY_TYPE)
  assert.equal(refsAdv.length, 1)
  const parsedAdvRef = parseSessionRecoveryRef(refsAdv[0].data)
  assert.ok(parsedAdvRef)
  assert.equal(parsedAdvRef.anchorEntryId, trAdv[1].id)
  assert.equal(parsedAdvRef.coveredCount, 5)
  const sidAdv = hSeqAdv.acpTrace.opens[0].sessionId
  const advFile = smAdv.getSessionFile()
  assert.ok(advFile)
  await hSeqAdv.agentRuntime.dispose()

  const hAdvRestart = await createRecoveryHarness(t, {
    home: hSeqAdv.home,
    agentDir: hSeqAdv.agentDir,
    sessionDir: hSeqAdv.sessionDir,
    workDir: hSeqAdv.workDir,
    sessionManager: SessionManager.open(advFile, hSeqAdv.sessionDir),
    sessionStartEvent: { type: 'session_start', reason: 'resume' },
  })
  await hAdvRestart.session.prompt('SAY after-adv2')
  assert.equal(hAdvRestart.toolExecCounts.get('calc_tool'), undefined)
  assert.deepEqual(
    hAdvRestart.acpTrace.opens.map((o) => o.method),
    ['session/fork', 'session/resume'],
  )
  assert.equal(hAdvRestart.acpTrace.opens[0].sourceSessionId, sidAdv)
  assert.equal(
    hAdvRestart.acpTrace.prompts[0].text.includes('<conversation_history>'),
    false,
  )
  await hAdvRestart.agentRuntime.dispose()

  // 3. Guard no persistence after gap: batch 1 proven, batch 2 unproven (missing 132 DONE), batch 3 proven -> ref stays at batch 1.
  const dropPendingStep132 = (homeDir, sid) => {
    const db = new DatabaseSync(join(homeDir, 'agy', 'conversations', `${sid}.db`))
    try {
      db.exec('DELETE FROM steps WHERE step_type = 132 AND status = 9')
    } finally {
      db.close()
    }
  }
  const hGapMid = await createRecoveryHarness(t, {
    onToolExecute: async (_name, params, st) => {
      if (params.value === 'gap2') {
        dropPendingStep132(st.home, st.acpTrace.opens[0].sessionId)
      }
    },
  })
  await hGapMid.session.prompt(
    'INPLACE_CALL calc_tool {"value":"ok1"}\nINPLACE_CALL calc_tool {"value":"gap2"}\nINPLACE_CALL calc_tool {"value":"after3"}\nSTEP 17 UNAVAILABLE (code 503): err after gap\nSTOP end_turn',
  )
  const smGapMid = hGapMid.session.sessionManager
  const trGapMid = smGapMid
    .getEntries()
    .filter((e) => e.type === 'message' && e.message.role === 'toolResult')
  assert.equal(trGapMid.length, 3)
  const refsGapMid = smGapMid
    .getEntries()
    .filter((e) => e.type === 'custom' && e.customType === RECOVERY_REF_ENTRY_TYPE)
  assert.equal(refsGapMid.length, 1)
  const parsedGapMid = parseSessionRecoveryRef(refsGapMid[0].data)
  assert.ok(parsedGapMid)
  assert.equal(parsedGapMid.anchorEntryId, trGapMid[0].id)
  assert.equal(parsedGapMid.coveredCount, 3)

  // Shared readonly prefixIds across all toolAnchors avoids O(N^2) slices per anchor.
  const gapMidInsp = inspectCommittedBranch(smGapMid, PROVIDER)
  assert.equal(gapMidInsp.toolAnchors.length, 3)
  assert.equal(gapMidInsp.toolAnchors[0].prefixIds, gapMidInsp.toolAnchors[1].prefixIds)
  assert.equal(gapMidInsp.toolAnchors[1].prefixIds, gapMidInsp.toolAnchors[2].prefixIds)
  assert.deepEqual(
    gapMidInsp.toolAnchors.map((a) => a.coveredCount),
    [7, 5, 3],
  )
  assert.equal(gapMidInsp.toolAnchors[2].prefixIds.length, 8)

  // 4. Guard no persistence after leading gap: batch 1 unproven (missing 132 DONE), batch 2 proven -> zero refs written.
  const hGapLead = await createRecoveryHarness(t, {
    onToolExecute: async (_name, params, st) => {
      if (params.value === 'gap1') {
        dropPendingStep132(st.home, st.acpTrace.opens[0].sessionId)
      }
    },
  })
  await hGapLead.session.prompt(
    'INPLACE_CALL calc_tool {"value":"gap1"}\nINPLACE_CALL calc_tool {"value":"after2"}\nSTEP 17 UNAVAILABLE (code 503): err after leading gap\nSTOP end_turn',
  )
  assert.equal(
    hGapLead.session.sessionManager
      .getEntries()
      .filter(
        (e) =>
          e.type === 'custom' &&
          (e.customType === RECOVERY_REF_ENTRY_TYPE ||
            e.customType === CHECKPOINT_ENTRY_TYPE),
      ).length,
    0,
  )
})

test('captureRecoveryRef skips larger invalid, unverified v1, externally claimed, and non-equivalent persisted points', async (t) => {
  const h = await createRecoveryHarness(t)
  await h.session.prompt(
    'INPLACE_CALL calc_tool {"value":"cmp"}\nSTEP 17 UNAVAILABLE (code 503): err\nSTOP end_turn',
  )
  const sm = h.session.sessionManager
  const baseInsp = inspectCommittedBranch(sm, PROVIDER)
  assert.equal(baseInsp.recoveryRefs.length, 1)
  const baseRef = baseInsp.recoveryRefs[0]
  const sid1 = baseRef.acpSessionId
  const sessionFile = sm.getSessionFile()
  assert.ok(sessionFile)
  await h.agentRuntime.dispose()

  const rt = new AntigravityRuntime({
    config: {
      home: h.home,
      command: fakeAgy,
      provider: PROVIDER,
      displayName: 'Antigravity',
      requireDoorstop: false,
      maxLiveSessions: 2,
      idleSessionTtlMs: 60_000,
      turnInactivityTimeoutMs: 10_000,
      parkSettleMs: 50,
      longDecodeContinuations: 1,
      defaultEffort: 'medium',
      steerAckTimeoutMs: 5_000,
    },
    spawnAcp: h.spawnTracedFakeAcp,
    runCommand: async () => ({ code: 0, stdout: '1.5.29', stderr: '' }),
    log: { info: () => {}, warn: () => {} },
    onModelsChanged: () => {},
  })
  t.after(async () => {
    await rt.dispose({ preserveArtifacts: true })
  })

  const acpTools = [
    {
      name: 'calc_tool',
      description: 'Neutral test tool calc_tool',
      parameters: {
        type: 'object',
        properties: { value: { type: 'string' } },
        required: ['value'],
        additionalProperties: false,
      },
    },
  ]

  // Open a fresh verified tool snapshot via runtime stream that settles abnormally.
  const sm3 = SessionManager.create(h.workDir, h.sessionDir)
  const piSid3 = sm3.getSessionId()
  const u3Id = sm3.appendMessage({
    role: 'user',
    content: [
      {
        type: 'text',
        text: 'INPLACE_CALL calc_tool {"value":"p3"}\nSTEP 17 UNAVAILABLE (code 503): err\nSTOP end_turn',
      },
    ],
    timestamp: Date.now(),
  })
  const projectMsgs = () =>
    requestMessages(
      convertToLlm(
        sm3
          .buildSessionProjection()
          .entries.flatMap((e) => e.messages),
      ),
    )
  let parkedCall
  for await (const ch of rt.stream({
    model: 'gemini-4-argon',
    sessionId: piSid3,
    tools: acpTools,
    messages: projectMsgs(),
  })) {
    if (ch.type === 'block-end' && ch.block.type === 'tool-call') {
      parkedCall = ch.block
    }
  }
  assert.ok(parkedCall)
  const a3Id = sm3.appendMessage({
    role: 'assistant',
    api: 'antigravity-acp',
    provider: PROVIDER,
    model: 'gemini-4-argon',
    content: [
      {
        type: 'toolCall',
        id: parkedCall.id,
        name: parkedCall.name,
        arguments: JSON.parse(parkedCall.arguments),
      },
    ],
    usage: {
      input: 0,
      output: 0,
      cacheRead: 0,
      cacheWrite: 0,
      totalTokens: 0,
      cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
    },
    stopReason: 'toolUse',
    timestamp: Date.now(),
  })
  const tr3Id = sm3.appendMessage({
    role: 'toolResult',
    toolCallId: parkedCall.id,
    toolName: parkedCall.name,
    content: [{ type: 'text', text: 'neutral:calc_tool:p3' }],
    isError: false,
    timestamp: Date.now(),
  })
  assert.ok(a3Id && tr3Id)
  await assert.rejects(async () => {
    for await (const _ch of rt.stream({
      model: 'gemini-4-argon',
      sessionId: piSid3,
      tools: acpTools,
      messages: projectMsgs(),
    })) {
      // drain until 17+error
    }
  })
  const insp3 = inspectCommittedBranch(sm3, PROVIDER)
  assert.equal(insp3.toolAnchors.length, 1)
  const baseValidRef = rt.captureRecoveryRef(piSid3, insp3)
  assert.ok(baseValidRef)

  // 1. Larger old-v1 checkpoint missing trajectoryDigest/knownTools/projectionDigest must be skipped.
  const largerOldV1 = {
    version: 1,
    acpSessionId: baseValidRef.acpSessionId,
    lastStepIdx: baseValidRef.lastStepIdx,
    lastGenMetaIdx: baseValidRef.lastGenMetaIdx,
    lastExecMetaIdx: baseValidRef.lastExecMetaIdx,
    systemHash: baseValidRef.systemHash,
    knownIds: [...baseValidRef.knownIds, 'extra-msg'],
    issuedIds: [],
    hasHistory: baseValidRef.hasHistory,
  }
  assert.ok(
    rt.captureRecoveryRef(piSid3, { ...insp3, candidates: [largerOldV1] }),
    'larger unverified v1 candidate must not suppress captureRecoveryRef',
  )

  // 2. Larger candidate with lastStepIdx === -1 must be skipped.
  const negStepCand = {
    ...baseValidRef,
    lastStepIdx: -1,
    coveredCount: baseValidRef.coveredCount + 2,
    knownIds: [...baseValidRef.knownIds, 'a', 'b'],
  }
  assert.ok(
    rt.captureRecoveryRef(piSid3, { ...insp3, recoveryRefs: [negStepCand] }),
    'negative-step recovery-ref must not suppress captureRecoveryRef',
  )

  // 3. Same-coverage ref with different model / toolsDigest (non-equivalent) must be skipped.
  const nonEquivRef = {
    ...baseValidRef,
    model: 'different-model',
  }
  assert.ok(
    rt.captureRecoveryRef(piSid3, { ...insp3, recoveryRefs: [nonEquivRef] }),
    'non-equivalent same-coverage ref must not suppress captureRecoveryRef',
  )

  // 4. Larger candidate on another SID claimed by another live owner on disk must be skipped.
  const otherClaimedSid = 's-other-claimed'
  const convDir = join(h.home, 'agy', 'conversations')
  copyFileSync(
    join(convDir, `${baseValidRef.acpSessionId}.db`),
    join(convDir, `${otherClaimedSid}.db`),
  )
  copyFileSync(
    join(convDir, `${baseValidRef.acpSessionId}.tools.json`),
    join(convDir, `${otherClaimedSid}.tools.json`),
  )
  const otherLiveMarker = join(
    h.home,
    'live',
    `${otherClaimedSid}.${process.pid}.other-inst`,
  )
  const liveMarker = join(h.home, 'live', `${baseValidRef.acpSessionId}.${process.pid}.other-inst`)
  mkdirSync(join(h.home, 'live'), { recursive: true })
  writeFileSync(otherLiveMarker, '')
  t.after(() => {
    for (const p of [otherLiveMarker, liveMarker]) {
      try {
        rmSync(p, { force: true })
      } catch {
        // ignore
      }
    }
  })
  const largerClaimed = {
    ...baseValidRef,
    acpSessionId: otherClaimedSid,
    coveredCount: baseValidRef.coveredCount + 1,
    knownIds: [...baseValidRef.knownIds, 'extra'],
  }
  assert.ok(
    rt.captureRecoveryRef(piSid3, { ...insp3, recoveryRefs: [largerClaimed] }),
    'externally claimed candidate must not suppress captureRecoveryRef',
  )
  rmSync(otherLiveMarker, { force: true })

  // 5. Equivalent usable persisted ref suppresses duplicate capture.
  assert.equal(
    rt.captureRecoveryRef(piSid3, { ...insp3, recoveryRefs: [baseValidRef] }),
    undefined,
  )

  // 6. Ownership transferred to another live owner after promotion fails closed.
  mkdirSync(join(h.home, 'live'), { recursive: true })
  writeFileSync(liveMarker, '')
  assert.equal(
    rt.captureRecoveryRef(piSid3, insp3),
    undefined,
    'external owner on promoted source must fail closed in captureRecoveryRef',
  )
  rmSync(liveMarker, { force: true })

  // 7. Malformed sidecar after promotion fails closed without overwriting.
  const sidecarPath = join(
    h.home,
    'agy',
    'conversations',
    `${baseValidRef.acpSessionId}.tools.json`,
  )
  writeFileSync(sidecarPath, 'not-valid-json{')
  assert.equal(
    rt.captureRecoveryRef(piSid3, insp3),
    undefined,
    'malformed sidecar must fail closed in captureRecoveryRef',
  )
  assert.equal(
    readFileSync(sidecarPath, 'utf8'),
    'not-valid-json{',
    'captureRecoveryRef must not overwrite corrupt prior sidecar',
  )

  // 8. Missing sidecar after promotion fails closed without re-creating it.
  rmSync(sidecarPath, { force: true })
  assert.equal(
    rt.captureRecoveryRef(piSid3, insp3),
    undefined,
    'missing sidecar must fail closed in captureRecoveryRef',
  )
  assert.equal(
    existsSync(sidecarPath),
    false,
    'captureRecoveryRef must not recreate missing sidecar',
  )
})

test('strict verified_tool_snapshot rejects reasoning/branch edits and supersedes only on clean capture or post-establish session/new', async (t) => {
  const h = await createRecoveryHarness(t)
  const acpTools = [
    {
      name: 'calc_tool',
      description: 'Neutral test tool calc_tool',
      parameters: {
        type: 'object',
        properties: { value: { type: 'string' } },
        required: ['value'],
        additionalProperties: false,
      },
    },
  ]

  const createRt = () => {
    const rt = new AntigravityRuntime({
      config: {
        home: h.home,
        command: fakeAgy,
        provider: PROVIDER,
        displayName: 'Antigravity',
        requireDoorstop: false,
        maxLiveSessions: 2,
        idleSessionTtlMs: 60_000,
        turnInactivityTimeoutMs: 10_000,
        parkSettleMs: 50,
        longDecodeContinuations: 1,
        defaultEffort: 'medium',
        steerAckTimeoutMs: 5_000,
      },
      spawnAcp: h.spawnTracedFakeAcp,
      runCommand: async () => ({ code: 0, stdout: '1.5.29', stderr: '' }),
      log: { info: () => {}, warn: () => {} },
      onModelsChanged: () => {},
    })
    t.after(async () => {
      await rt.dispose({ preserveArtifacts: true })
    })
    return rt
  }

  const runToolBatchAndCancel = async (rt, sm, val) => {
    const piSid = sm.getSessionId()
    const uId = sm.appendMessage({
      role: 'user',
      content: [
        {
          type: 'text',
          text: `INPLACE_CALL calc_tool {"value":"${val}"}\nSTOP cancelled`,
        },
      ],
      timestamp: Date.now(),
    })
    assert.ok(uId)
    const project = () =>
      requestMessages(
        convertToLlm(
          sm
            .buildSessionProjection()
            .entries.flatMap((e) => e.messages),
        ),
      )
    let parkedCall
    for await (const ch of rt.stream({
      model: 'gemini-4-argon',
      sessionId: piSid,
      tools: acpTools,
      messages: project(),
    })) {
      if (ch.type === 'block-end' && ch.block.type === 'tool-call') {
        parkedCall = ch.block
      }
    }
    assert.ok(parkedCall)
    sm.appendMessage({
      role: 'assistant',
      api: 'antigravity-acp',
      provider: PROVIDER,
      model: 'gemini-4-argon',
      content: [
        { type: 'thinking', thinking: 'original-reasoning' },
        {
          type: 'toolCall',
          id: parkedCall.id,
          name: parkedCall.name,
          arguments: JSON.parse(parkedCall.arguments),
        },
      ],
      usage: {
        input: 0,
        output: 0,
        cacheRead: 0,
        cacheWrite: 0,
        totalTokens: 0,
        cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
      },
      stopReason: 'toolUse',
      timestamp: Date.now(),
    })
    sm.appendMessage({
      role: 'toolResult',
      toolCallId: parkedCall.id,
      toolName: parkedCall.name,
      content: [{ type: 'text', text: `neutral:calc_tool:${val}` }],
      isError: false,
      timestamp: Date.now(),
    })
    const events = []
    try {
      for await (const ch of rt.stream({
        model: 'gemini-4-argon',
        sessionId: piSid,
        tools: acpTools,
        messages: project(),
      })) {
        events.push(ch)
      }
    } catch {
      // Expected abnormal settle on STOP cancelled.
    }
    return { piSid, project, events }
  }

  // 1. Strict verified_tool_snapshot rejects assistant reasoning mutation AND committed branch strict mismatch.
  const rt1 = createRt()
  const sm1 = SessionManager.create(h.workDir, h.sessionDir)
  const { piSid: piSid1, project: project1 } = await runToolBatchAndCancel(
    rt1,
    sm1,
    'strict-vts',
  )
  const insp1 = inspectCommittedBranch(sm1, PROVIDER)
  rt1.syncBranchState(piSid1, insp1.state)

  // 1a. Current projection reasoning mutation (with identical tool-call) must reject verified_tool_snapshot!
  const mutatedReasoningMsgs = [
    ...project1(),
    {
      id: 'u-follow',
      role: 'user',
      content: [{ type: 'text', text: 'SAY after-mutated-reasoning\nSTOP end_turn' }],
    },
  ]
  mutatedReasoningMsgs[1] = {
    ...mutatedReasoningMsgs[1],
    content: [
      { type: 'reasoning', text: 'tampered-reasoning' },
      ...mutatedReasoningMsgs[1].content.filter((b) => b.type !== 'reasoning'),
    ],
  }
  h.acpTrace.opens.length = 0
  // 1a. Aborted stream before establish preserves verifiedToolSnapshot; non-aborted reasoning mutation rejects fork!
  for await (const _ch of rt1.stream({
    model: 'gemini-4-argon',
    sessionId: piSid1,
    tools: acpTools,
    messages: mutatedReasoningMsgs,
    signal: AbortSignal.abort(),
  })) {
    // pre-aborted before establishSession -> verifies verifiedToolSnapshot stays protected on failed/aborted new open
  }
  const toolSid1 = rt1.conversations.get(piSid1)?.verifiedToolSnapshot?.acpSessionId
  assert.ok(toolSid1, 'aborted stream before establish must preserve verifiedToolSnapshot')
  assert.equal(
    existsSync(join(h.home, 'agy', 'conversations', `${toolSid1}.db`)),
    true,
  )

  // Non-aborted mutated reasoning (onPayload) with matching committed branchState must reject verified_tool_snapshot fork!
  const rt1Mut = createRt()
  const sm1Mut = SessionManager.create(h.workDir, h.sessionDir)
  const { piSid: piSid1Mut, project: project1Mut } = await runToolBatchAndCancel(
    rt1Mut,
    sm1Mut,
    'strict-mut',
  )
  rt1Mut.syncBranchState(piSid1Mut, inspectCommittedBranch(sm1Mut, PROVIDER).state)
  const mutMsgs = [
    ...project1Mut(),
    {
      id: 'u-mut-follow',
      role: 'user',
      content: [{ type: 'text', text: 'SAY after-mut\nSTOP end_turn' }],
    },
  ]
  mutMsgs[1] = {
    ...mutMsgs[1],
    content: [
      { type: 'reasoning', text: 'mutated-on-payload-reasoning' },
      ...mutMsgs[1].content.filter((b) => b.type !== 'reasoning'),
    ],
  }
  h.acpTrace.opens.length = 0
  for await (const _ch of rt1Mut.stream({
    model: 'gemini-4-argon',
    sessionId: piSid1Mut,
    tools: acpTools,
    messages: mutMsgs,
  })) {
    // drain
  }
  assert.equal(
    h.acpTrace.opens.some((o) => o.method === 'session/fork'),
    false,
    'mutated assistant reasoning must reject verified_tool_snapshot fork',
  )
  assert.equal(h.acpTrace.opens[0]?.method, 'session/new')

  // 1b. Committed branch mismatch (`projectedStrictKeys` edited) must reject verified_tool_snapshot even if onPayload sends original messages.
  rt1.syncBranchState(piSid1, {
    ...insp1.state,
    projectedStrictKeys: [
      ...insp1.state.projectedStrictKeys.slice(0, 1),
      'msg:edited-assistant-on-branch',
      ...insp1.state.projectedStrictKeys.slice(2),
    ],
  })
  h.acpTrace.opens.length = 0
  for await (const _ch of rt1.stream({
    model: 'gemini-4-argon',
    sessionId: piSid1,
    tools: acpTools,
    messages: [
      ...project1(),
      {
        id: 'u-follow-2',
        role: 'user',
        content: [{ type: 'text', text: 'SAY after-branch-edit\nSTOP end_turn' }],
      },
    ],
  })) {
    // drain
  }
  assert.equal(
    h.acpTrace.opens.some((o) => o.method === 'session/fork'),
    false,
    'edited committed branch must reject verified_tool_snapshot fork',
  )
  assert.equal(h.acpTrace.opens[0]?.method, 'session/new')
  // Successful session/new establish supersedes uncheckpointed verifiedToolSnapshot and cleans its artifacts.
  assert.equal(
    rt1.conversations.get(piSid1)?.verifiedToolSnapshot,
    undefined,
    'successful session/new must clear superseded verifiedToolSnapshot',
  )
  assert.equal(
    existsSync(join(h.home, 'agy', 'conversations', `${toolSid1}.db`)),
    false,
    'uncheckpointed superseded verifiedToolSnapshot DB must be removed after session/new establish',
  )
  assert.equal(
    readSessionToolsSidecar(h.home, toolSid1),
    undefined,
    'uncheckpointed superseded sidecar must be removed',
  )

  // 2. Successful completed outcome does NOT drop verifiedToolSnapshot before captureCheckpoint;
  //    captureCheckpoint (even shorter) clears uncheckpointed verifiedToolSnapshot + removes its DB, while preserving published refs.
  const rt2 = createRt()
  const sm2 = SessionManager.create(h.workDir, h.sessionDir)
  const { piSid: piSid2, project: project2 } = await runToolBatchAndCancel(
    rt2,
    sm2,
    'lifecycle-clean',
  )
  const unpubToolSid =
    rt2.conversations.get(piSid2)?.verifiedToolSnapshot?.acpSessionId
  assert.ok(unpubToolSid)

  // Run a completed turn on a different system prompt? First test completed turn without captureCheckpoint yet:
  // Re-sync and run a clean turn that recovers via session/new (e.g. different system) OR captureCheckpoint on clean turn.
  // Actually test completed turn directly via fork of verifiedToolSnapshot!
  rt2.syncBranchState(piSid2, inspectCommittedBranch(sm2, PROVIDER).state)
  const uCleanId = sm2.appendMessage({
    role: 'user',
    content: [{ type: 'text', text: 'SAY clean-now' }],
    timestamp: Date.now(),
  })
  assert.ok(uCleanId)
  h.acpTrace.opens.length = 0
  for await (const _ch of rt2.stream({
    model: 'gemini-4-argon',
    sessionId: piSid2,
    tools: acpTools,
    messages: project2(),
  })) {
    // drain completed outcome
  }
  assert.equal(h.acpTrace.opens[0]?.method, 'session/fork')
  assert.equal(
    rt2.conversations.get(piSid2)?.verifiedToolSnapshot?.acpSessionId,
    unpubToolSid,
    'completed outcome alone must not drop verifiedToolSnapshot before captureCheckpoint',
  )
  assert.equal(
    existsSync(join(h.home, 'agy', 'conversations', `${unpubToolSid}.db`)),
    true,
  )

  // Capture alone does not drop verifiedToolSnapshot before actual append confirmation;
  // confirmCheckpointPublished (post-append commit) clears it and removes uncheckpointed unpubToolSid DB.
  const captured = rt2.captureCheckpoint(piSid2)
  assert.ok(captured)
  assert.equal(
    rt2.conversations.get(piSid2)?.verifiedToolSnapshot?.acpSessionId,
    unpubToolSid,
    'captureCheckpoint alone must not drop verifiedToolSnapshot before append confirmation',
  )
  assert.equal(
    existsSync(join(h.home, 'agy', 'conversations', `${unpubToolSid}.db`)),
    true,
  )
  sm2.appendCustomEntry(CHECKPOINT_ENTRY_TYPE, captured)
  rt2.confirmCheckpointPublished(piSid2, captured)
  assert.equal(rt2.conversations.get(piSid2)?.verifiedToolSnapshot, undefined)
  assert.equal(
    existsSync(join(h.home, 'agy', 'conversations', `${unpubToolSid}.db`)),
    false,
    'confirmCheckpointPublished after append must clean uncheckpointed superseded tool snapshot DB',
  )

  // 3. System change full session/new preserves ALREADY-PUBLISHED recovery-ref artifacts while clearing in-memory verifiedToolSnapshot.
  const rt3 = createRt()
  const sm3 = SessionManager.create(h.workDir, h.sessionDir)
  const { piSid: piSid3, project: project3 } = await runToolBatchAndCancel(
    rt3,
    sm3,
    'published-preserved',
  )
  const insp3 = inspectCommittedBranch(sm3, PROVIDER)
  rt3.syncBranchState(piSid3, insp3.state)
  const pubRef = rt3.captureRecoveryRef(piSid3, insp3)
  assert.ok(pubRef)
  sm3.appendCustomEntry(RECOVERY_REF_ENTRY_TYPE, pubRef)
  rt3.confirmRecoveryRefPublished(piSid3, pubRef)
  rt3.syncBranchState(piSid3, inspectCommittedBranch(sm3, PROVIDER).state)

  for await (const _ch of rt3.stream({
    model: 'gemini-4-argon',
    sessionId: piSid3,
    system: 'NEW_SYSTEM_PROMPT',
    tools: acpTools,
    messages: [
      ...project3(),
      {
        id: 'u-sys',
        role: 'user',
        content: [{ type: 'text', text: 'SAY new-sys\nSTOP end_turn' }],
      },
    ],
  })) {
    // drain
  }
  assert.equal(rt3.conversations.get(piSid3)?.verifiedToolSnapshot, undefined)
  assert.equal(
    existsSync(join(h.home, 'agy', 'conversations', `${pubRef.acpSessionId}.db`)),
    true,
    'already-published recovery-ref DB must remain preserved across system change session/new',
  )
})

test('CP4 #335.2: non-clean completed parked delivery (MAXTOK zero continuations and SAY partial + STOP end_turn without final 15) persists recovery-ref and recovers across restart without replay', async (t) => {
  for (const variant of [
    {
      name: 'length_zero_continuations',
      prompt: 'INPLACE_CALL calc_tool {"value":"nonclean-len"}\nMAXTOK',
      longDecodeContinuations: 0,
      unexpectedPrefixText: 'nonclean-len',
      expectedPartialText: 'part-one',
      expectedOpenMethods: ['session/fork', 'session/resume'],
    },
    {
      name: 'say_partial_stop_without_15',
      prompt: 'INPLACE_CALL calc_tool {"value":"nonclean-stop"}\nSAY partial\nSTOP end_turn',
      unexpectedPrefixText: 'nonclean-stop',
      expectedPartialText: 'partial',
      expectedOpenMethods: ['session/fork'],
    },
  ]) {
    const h1 = await createRecoveryHarness(t, {
      ...(variant.longDecodeContinuations !== undefined
        ? {
            createRuntime: (runtimeHost) =>
              new AntigravityRuntime({
                ...runtimeHost,
                config: {
                  ...runtimeHost.config,
                  longDecodeContinuations: variant.longDecodeContinuations,
                },
              }),
          }
        : {}),
    })
    await h1.session.prompt(variant.prompt)
    assert.equal(h1.extensionErrors.length, 0, `${variant.name}: no extension errors`)
    assert.equal(h1.toolExecCounts.get('calc_tool'), 1, `${variant.name}: tool executed once`)

    const sm1 = h1.session.sessionManager
    const entries1 = sm1.getEntries()
    assert.equal(
      entries1.filter((e) => e.type === 'custom' && e.customType === CHECKPOINT_ENTRY_TYPE).length,
      0,
      `${variant.name}: non-clean completed must not write pi-agy-checkpoint`,
    )
    const refEntries = entries1.filter(
      (e) => e.type === 'custom' && e.customType === RECOVERY_REF_ENTRY_TYPE,
    )
    assert.equal(refEntries.length, 1, `${variant.name}: must persist pi-agy-recovery-ref`)
    const ref = parseSessionRecoveryRef(refEntries[0].data)
    assert.ok(ref)
    assert.equal(ref.coveredCount, 3, `${variant.name}: [u1, a1, tr1]`)
    const acpSid1 = h1.acpTrace.opens[0].sessionId
    assert.equal(ref.acpSessionId, acpSid1)

    const sessionFile = sm1.getSessionFile()
    assert.ok(sessionFile)
    await h1.agentRuntime.dispose()

    const reopenedSm = SessionManager.open(sessionFile, h1.sessionDir)
    const h2 = await createRecoveryHarness(t, {
      home: h1.home,
      agentDir: h1.agentDir,
      sessionDir: h1.sessionDir,
      workDir: h1.workDir,
      sessionManager: reopenedSm,
      sessionStartEvent: { type: 'session_start', reason: 'resume' },
    })
    const restartedInsp = inspectCommittedBranch(reopenedSm, PROVIDER)
    assert.equal(restartedInsp.candidates.length, 0)
    assert.equal(restartedInsp.recoveryRefs.length, 1)

    await h2.session.prompt('SAY recovered-after-nonclean')
    assert.equal(h2.extensionErrors.length, 0)
    assert.equal(h2.toolExecCounts.get('calc_tool'), undefined, `${variant.name}: must not re-run tool after restart`)
    assert.deepEqual(
      h2.acpTrace.opens.map((o) => o.method),
      variant.expectedOpenMethods,
    )
    assert.equal(h2.acpTrace.opens[0].sourceSessionId, acpSid1)
    assert.equal(
      h2.acpTrace.prompts[0].text.includes('neutral:calc_tool'),
      false,
      `${variant.name}: proven tool result must stay in forked prefix and not replay`,
    )
    assert.equal(
      h2.acpTrace.prompts[0].text.includes(variant.unexpectedPrefixText),
      false,
      `${variant.name}: proven user prompt must stay in forked prefix and not replay`,
    )
    assert.equal(
      h2.acpTrace.prompts[0].text.includes(variant.expectedPartialText),
      true,
      `${variant.name}: uncovered non-clean assistant partial must be in delta tail`,
    )
    assert.equal(
      reopenedSm
        .getEntries()
        .filter((e) => e.type === 'custom' && e.customType === CHECKPOINT_ENTRY_TYPE)
        .length,
      1,
      `${variant.name}: clean follow-up publishes pi-agy-checkpoint`,
    )
    await h2.session.prompt('SAY second-turn-clean')
    assert.equal(
      h2.acpTrace.prompts[1].text.includes('<conversation_history>'),
      false,
      `${variant.name}: subsequent turn after clean follow-up reuses live session`,
    )
    await h2.agentRuntime.dispose()
  }
})

test('revalidates nonempty base boundary/digest under exclusive ownership after STOP cancelled, rejecting tampered or externally owned B1', async (t) => {
  const pbStr = (field, s) => {
    const b = Buffer.from(s, 'utf8')
    const out = []
    let v = BigInt(b.length)
    while (v >= 0x80n) {
      out.push(Number((v & 0x7fn) | 0x80n))
      v >>= 7n
    }
    out.push(Number(v))
    return Buffer.concat([Buffer.from([(field << 3) | 2]), Buffer.from(out), b])
  }

  // 1. Repro (#335.1): proven B1, B2 completes then STOP cancelled; replace same-cursor B1 payload while closing.
  let b1Tampered = false
  const hTamper = await createRecoveryHarness(t, {
    onSessionClose: (st) => {
      if (b1Tampered) return
      b1Tampered = true
      const sid = st.acpTrace.opens[0]?.sessionId
      assert.ok(sid)
      const db = new DatabaseSync(join(st.home, 'agy', 'conversations', `${sid}.db`))
      try {
        // Replace step 0 (B1 USER_INPUT) payload in-place keeping identical cursors (same idx, status=3).
        const tamperedInner = pbStr(1, 'TAMPERED_B1_INPUT')
        const outer = Buffer.concat([
          Buffer.from([0x08, 14, 0x20, 3]),
          pbStr(19, tamperedInner),
        ])
        db.prepare('UPDATE steps SET step_payload = ? WHERE idx = 0').run(outer)
      } finally {
        db.close()
      }
    },
  })
  await hTamper.session.prompt(
    'INPLACE_CALL calc_tool {"value":"b1"}\nINPLACE_CALL calc_tool {"value":"b2"}\nSTOP cancelled',
  )
  assert.equal(b1Tampered, true)
  assert.equal(hTamper.toolExecCounts.get('calc_tool'), 2)
  assert.equal(
    hTamper.session.sessionManager
      .getEntries()
      .filter(
        (e) =>
          e.type === 'custom' &&
          (e.customType === RECOVERY_REF_ENTRY_TYPE ||
            e.customType === CHECKPOINT_ENTRY_TYPE),
      ).length,
    0,
    'tampered B1 while closing must reject B2 and write zero recovery-refs',
  )
  await hTamper.session.prompt('SAY after-tamper\nSTOP end_turn')
  assert.equal(
    hTamper.acpTrace.opens.at(-1)?.method,
    'session/new',
    'must fall back to session/new instead of blessing tampered B1',
  )
  await hTamper.agentRuntime.dispose()

  // 2. Externally owned base while closing: live marker from another owner rejects B2 and writes zero recovery-refs.
  let extMarkerPath
  const hExtOwner = await createRecoveryHarness(t, {
    onSessionClose: (st) => {
      if (extMarkerPath) return
      const sid = st.acpTrace.opens[0]?.sessionId
      assert.ok(sid)
      mkdirSync(join(st.home, 'live'), { recursive: true })
      extMarkerPath = join(st.home, 'live', `${sid}.${process.pid}.ext-owner`)
      writeFileSync(extMarkerPath, '')
    },
  })
  t.after(() => {
    if (extMarkerPath) {
      try {
        rmSync(extMarkerPath, { force: true })
      } catch {
        // ignore
      }
    }
  })
  await hExtOwner.session.prompt(
    'INPLACE_CALL calc_tool {"value":"b1"}\nINPLACE_CALL calc_tool {"value":"b2"}\nSTOP cancelled',
  )
  assert.ok(extMarkerPath)
  assert.equal(
    hExtOwner.session.sessionManager
      .getEntries()
      .filter(
        (e) =>
          e.type === 'custom' &&
          (e.customType === RECOVERY_REF_ENTRY_TYPE ||
            e.customType === CHECKPOINT_ENTRY_TYPE),
      ).length,
    0,
    'externally owned session while closing must reject B2 and write zero recovery-refs',
  )
  await hExtOwner.session.prompt('SAY after-ext-owner\nSTOP end_turn')
  assert.equal(hExtOwner.acpTrace.opens.at(-1)?.method, 'session/new')
  await hExtOwner.agentRuntime.dispose()

  // 3. Control: valid B1 + B2 + STOP cancelled without tamper/external owner promotes B2 and forks cleanly on restart.
  const hValid = await createRecoveryHarness(t)
  await hValid.session.prompt(
    'INPLACE_CALL calc_tool {"value":"b1"}\nINPLACE_CALL calc_tool {"value":"b2"}\nSTOP cancelled',
  )
  const smValid = hValid.session.sessionManager
  const trValid = smValid
    .getEntries()
    .filter((e) => e.type === 'message' && e.message.role === 'toolResult')
  assert.equal(trValid.length, 2)
  const refsValid = smValid
    .getEntries()
    .filter((e) => e.type === 'custom' && e.customType === RECOVERY_REF_ENTRY_TYPE)
  assert.equal(refsValid.length, 1)
  const parsedValid = parseSessionRecoveryRef(refsValid[0].data)
  assert.ok(parsedValid)
  assert.equal(parsedValid.anchorEntryId, trValid[1].id)
  assert.equal(parsedValid.coveredCount, 5)
  const validSid = hValid.acpTrace.opens[0].sessionId
  const validFile = smValid.getSessionFile()
  assert.ok(validFile)
  await hValid.agentRuntime.dispose()

  const hValidRestart = await createRecoveryHarness(t, {
    home: hValid.home,
    agentDir: hValid.agentDir,
    sessionDir: hValid.sessionDir,
    workDir: hValid.workDir,
    sessionManager: SessionManager.open(validFile, hValid.sessionDir),
    sessionStartEvent: { type: 'session_start', reason: 'resume' },
  })
  await hValidRestart.session.prompt('SAY after-valid-cancel\nSTOP end_turn')
  assert.equal(hValidRestart.toolExecCounts.get('calc_tool'), undefined)
  assert.deepEqual(
    hValidRestart.acpTrace.opens.map((o) => o.method),
    ['session/fork'],
  )
  assert.equal(hValidRestart.acpTrace.opens[0].sourceSessionId, validSid)
  assert.equal(
    hValidRestart.acpTrace.prompts[0].text.includes('<conversation_history>'),
    false,
  )
  await hValidRestart.agentRuntime.dispose()
})

test('dynamic call_tool wire proof preserves outer call_tool in SQLite 15/132 while Pi sees unwrapped tool and verifies cleanly', async (t) => {
  // 1. Abnormal settle (17+error) after INPLACE_CALL call_tool {"name":"echo","arguments":{"value":"x"}}
  //    proves wire call_tool in SQLite while Pi sees unwrapped echo, writes pi-agy-recovery-ref, and forks cleanly on restart.
  const h1 = await createRecoveryHarness(t, { toolNames: ['echo', 'ninechars'] })
  await h1.session.prompt(
    'INPLACE_CALL call_tool {"name":"echo","arguments":{"value":"x"}}\nSTEP 17 UNAVAILABLE (code 503): err after call_tool\nSTOP end_turn',
  )
  assert.equal(h1.extensionErrors.length, 0)
  assert.equal(h1.toolExecCounts.get('echo'), 1)
  assert.equal(h1.toolExecCounts.get('call_tool'), undefined)

  const sm1 = h1.session.sessionManager
  const entries1 = sm1.getEntries()
  const assistantTool = entries1.find(
    (e) =>
      e.type === 'message' &&
      e.message.role === 'assistant' &&
      e.message.content.some((b) => b.type === 'toolCall'),
  )
  assert.equal(
    assistantTool?.message.content.find((b) => b.type === 'toolCall')?.name,
    'echo',
  )
  const refs1 = entries1.filter(
    (e) => e.type === 'custom' && e.customType === RECOVERY_REF_ENTRY_TYPE,
  )
  assert.equal(refs1.length, 1, 'dynamic call_tool batch must prove SQLite wire and emit recovery-ref')
  const parsedRef = parseSessionRecoveryRef(refs1[0].data)
  assert.ok(parsedRef)
  assert.equal(parsedRef.coveredCount, 3)

  const sid1 = h1.acpTrace.opens[0].sessionId
  const sessionFile = sm1.getSessionFile()
  assert.ok(sessionFile)
  await h1.agentRuntime.dispose()

  const reopenedSm = SessionManager.open(sessionFile, h1.sessionDir)
  const h2 = await createRecoveryHarness(t, {
    home: h1.home,
    agentDir: h1.agentDir,
    sessionDir: h1.sessionDir,
    workDir: h1.workDir,
    toolNames: ['echo', 'ninechars'],
    sessionManager: reopenedSm,
    sessionStartEvent: { type: 'session_start', reason: 'resume' },
  })
  await h2.session.prompt('SAY recovered-wire')
  assert.equal(h2.toolExecCounts.get('echo'), undefined)
  assert.deepEqual(
    h2.acpTrace.opens.map((o) => o.method),
    ['session/fork', 'session/resume'],
  )
  assert.equal(h2.acpTrace.opens[0].sourceSessionId, sid1)
  assert.equal(
    h2.acpTrace.prompts[0].text.includes('<conversation_history>'),
    false,
  )
  assert.equal(
    reopenedSm
      .getEntries()
      .filter((e) => e.type === 'custom' && e.customType === CHECKPOINT_ENTRY_TYPE)
      .length,
    1,
  )
  await h2.agentRuntime.dispose()

  // 2. Clean completion after dynamic call_tool writes clean pi-agy-checkpoint and reuses live_fast.
  const hClean = await createRecoveryHarness(t, { toolNames: ['echo'] })
  await hClean.session.prompt(
    'INPLACE_CALL call_tool {"name":"echo","arguments":{"value":"clean"}}\nSAY clean-wire',
  )
  assert.equal(hClean.toolExecCounts.get('echo'), 1)
  assert.equal(
    hClean.session.sessionManager
      .getEntries()
      .filter((e) => e.type === 'custom' && e.customType === CHECKPOINT_ENTRY_TYPE)
      .length,
    1,
    'clean completion after dynamic call_tool must prove batch and write clean checkpoint',
  )
  await hClean.session.prompt('SAY follow-up-live')
  assert.equal(hClean.acpTrace.opens.length, 1, 'must reuse live session after clean call_tool turn')
  await hClean.agentRuntime.dispose()

  // 3. Negative control A: Pi-level name/arg matching rejects mutated unwrapped tool name before delivery.
  const hPiMismatch = await createRecoveryHarness(t, { toolNames: ['echo', 'ninechars'] })
  const rtPi = new AntigravityRuntime({
    config: {
      home: hPiMismatch.home,
      command: fakeAgy,
      provider: PROVIDER,
      displayName: 'Antigravity',
      requireDoorstop: false,
      maxLiveSessions: 2,
      idleSessionTtlMs: 60_000,
      turnInactivityTimeoutMs: 10_000,
      parkSettleMs: 50,
      longDecodeContinuations: 1,
      defaultEffort: 'medium',
      steerAckTimeoutMs: 5_000,
    },
    spawnAcp: hPiMismatch.spawnTracedFakeAcp,
    runCommand: async () => ({ code: 0, stdout: '1.5.29', stderr: '' }),
    log: { info: () => {}, warn: () => {} },
    onModelsChanged: () => {},
  })
  t.after(async () => {
    await rtPi.dispose()
  })
  const toolsSchema = [
    {
      name: 'echo',
      description: 'echo',
      parameters: { type: 'object', properties: { value: { type: 'string' } }, required: ['value'] },
    },
    {
      name: 'ninechars',
      description: 'ninechars',
      parameters: { type: 'object', properties: { value: { type: 'string' } }, required: ['value'] },
    },
  ]
  let offeredCall
  for await (const ch of rtPi.stream({
    model: 'gemini-4-argon',
    sessionId: 's-pi-mismatch',
    tools: toolsSchema,
    messages: [
      {
        id: 'u1',
        role: 'user',
        content: [{ type: 'text', text: 'INPLACE_CALL call_tool {"name":"echo","arguments":{"value":"x"}}\nSAY ok' }],
      },
    ],
  })) {
    if (ch.type === 'block-end' && ch.block.type === 'tool-call') offeredCall = ch.block
  }
  assert.ok(offeredCall)
  assert.equal(offeredCall.name, 'echo')
  hPiMismatch.acpTrace.opens.length = 0
  for await (const _ch of rtPi.stream({
    model: 'gemini-4-argon',
    sessionId: 's-pi-mismatch',
    tools: toolsSchema,
    messages: [
      {
        id: 'u1',
        role: 'user',
        content: [{ type: 'text', text: 'INPLACE_CALL call_tool {"name":"echo","arguments":{"value":"x"}}\nSAY ok' }],
      },
      {
        id: 'a1',
        role: 'assistant',
        source: { kind: 'model', provider: PROVIDER },
        content: [
          {
            type: 'tool-call',
            id: offeredCall.id,
            name: 'ninechars',
            arguments: offeredCall.arguments,
          },
        ],
      },
      {
        id: 't1',
        role: 'tool',
        toolCallId: offeredCall.id,
        isError: false,
        content: [{ type: 'text', text: 'neutral:echo:x' }],
      },
    ],
  })) {
    // drain
  }
  assert.equal(
    hPiMismatch.acpTrace.opens[0]?.method,
    'session/new',
    'Pi-level name mismatch must abandon call_tool parked handoff and never deliver',
  )
  await hPiMismatch.agentRuntime.dispose()

  // 4. Negative control B: SQLite wire proof rejects step 15/132 tampering from call_tool to direct tool name.
  const hSqlTamper = await createRecoveryHarness(t, {
    toolNames: ['echo', 'ninechars'],
    onToolExecute: async (_name, params, st) => {
      if (params.value === 'tamper-wire') {
        const sid = st.acpTrace.opens[0]?.sessionId
        assert.ok(sid)
        const db = new DatabaseSync(join(st.home, 'agy', 'conversations', `${sid}.db`))
        try {
          // Replace 9-byte 'call_tool' with 9-byte 'ninechars' in step 15 planner toolCall (valid protobuf length, wrong wire name).
          const row = db
            .prepare('SELECT idx, step_payload FROM steps WHERE step_type = 15 ORDER BY idx DESC LIMIT 1')
            .get()
          assert.ok(row)
          const patched = Buffer.from(
            Buffer.from(row.step_payload).toString('latin1').replaceAll('call_tool', 'ninechars'),
            'latin1',
          )
          db.prepare('UPDATE steps SET step_payload = ? WHERE idx = ?').run(patched, row.idx)
        } finally {
          db.close()
        }
      }
    },
  })
  await hSqlTamper.session.prompt(
    'INPLACE_CALL call_tool {"name":"ninechars","arguments":{"value":"tamper-wire"}}\nSTEP 17 UNAVAILABLE (code 503): err\nSTOP end_turn',
  )
  assert.equal(
    hSqlTamper.session.sessionManager
      .getEntries()
      .filter((e) => e.type === 'custom' && e.customType === RECOVERY_REF_ENTRY_TYPE)
      .length,
    0,
    'tampered SQLite wire name must fail proof and write zero recovery-refs',
  )
})

test('#367.8: clean publication rejects truncated DB or replaced valid sidecar before supersession and retains usable tool ref', async (t) => {
  const runScenario = async (corruptMode) => {
    const h = await createRecoveryHarness(t)
    const sm = SessionManager.create(h.workDir, h.sessionDir)
    const piSid = sm.getSessionId()
    const handlers = new Map()
    const registrations = []
    let runtime

    agyExtension(
      {
        registerProvider(_name, def) {
          registrations.push(def)
        },
        registerCommand() {},
        on(event, handler) {
          handlers.set(event, handler)
        },
        appendEntry(customType, data) {
          sm.appendCustomEntry(customType, data)
        },
      },
      {
        requireDoorstop: false,
        runCommand: async () => ({ code: 0, stdout: '1.5.29', stderr: '' }),
        spawnAcp: h.spawnTracedFakeAcp,
        createRuntime: (runtimeHost) => {
          runtime = new AntigravityRuntime(runtimeHost)
          return runtime
        },
      },
    )

    const ctx = {
      sessionManager: sm,
      hasUI: false,
      model: { provider: PROVIDER, id: 'gemini-4-argon', name: 'Gemini 4 Argon' },
      ui: { setStatus() {}, notify() {} },
    }
    t.after(async () => {
      await handlers.get('session_shutdown')?.({}, ctx)
    })

    const model = {
      id: 'gemini-4-argon',
      name: 'Gemini 4 Argon',
      api: 'antigravity-acp',
      provider: PROVIDER,
      baseUrl: 'acp://local',
      reasoning: true,
      input: ['text'],
      cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
      contextWindow: 1_000_000,
      maxTokens: 65536,
    }
    const sysWithTools = {
      role: 'system',
      content: 'System prompt.',
      toolsAdded: [
        {
          name: 'calc_tool',
          description: 'Neutral test tool calc_tool',
          parameters: {
            type: 'object',
            properties: { value: { type: 'string' } },
            required: ['value'],
            additionalProperties: false,
          },
        },
      ],
      timestamp: 0,
    }

    await handlers.get('session_start')({ reason: 'startup' }, ctx)

    // Turn 1: deliver tool batch and settle abnormally -> promotes verifiedToolSnapshot on toolSid.
    sm.appendMessage({
      role: 'user',
      content: [{ type: 'text', text: 'INPLACE_CALL calc_tool {"value":"keep-ref"}\nSTOP cancelled' }],
      timestamp: Date.now(),
    })
    await handlers.get('before_agent_start')({}, ctx)
    const r1a = await registrations[0]
      .streamSimple(
        model,
        { messages: [sysWithTools, ...convertToLlm(sm.buildSessionContext().messages)] },
        { sessionId: piSid },
      )
      .result()
    const toolCall = r1a.content.find((b) => b.type === 'toolCall')
    assert.ok(toolCall)
    sm.appendMessage(r1a)
    sm.appendMessage({
      role: 'toolResult',
      toolCallId: toolCall.id,
      toolName: toolCall.name,
      content: [{ type: 'text', text: 'neutral:calc_tool:keep-ref' }],
      isError: false,
      timestamp: Date.now(),
    })
    await handlers.get('turn_start')({}, ctx)
    const r1b = await registrations[0]
      .streamSimple(
        model,
        { messages: [sysWithTools, ...convertToLlm(sm.buildSessionContext().messages)] },
        { sessionId: piSid },
      )
      .result()
    assert.equal(r1b.stopReason, 'error')
    const toolSid = runtime.conversations.get(piSid)?.verifiedToolSnapshot?.acpSessionId
    assert.ok(toolSid)

    // Turn 2: fork toolSid into cleanSid and complete cleanly -> binds lastCleanCheckpoint(cleanSid)
    // while keeping verifiedToolSnapshot(toolSid) until clean publication succeeds.
    sm.appendMessage({
      role: 'user',
      content: [{ type: 'text', text: 'SAY clean-turn-2' }],
      timestamp: Date.now(),
    })
    await handlers.get('turn_start')({}, ctx)
    const r2 = await registrations[0]
      .streamSimple(
        model,
        { messages: [sysWithTools, ...convertToLlm(sm.buildSessionContext().messages)] },
        { sessionId: piSid },
      )
      .result()
    assert.equal(r2.stopReason, 'stop')
    sm.appendMessage(r2)

    const cleanSid = runtime.conversations.get(piSid)?.lastCleanCheckpoint?.acpSessionId
    assert.ok(cleanSid)
    assert.notEqual(cleanSid, toolSid)

    // Mutate cleanSid artifacts AFTER turn 2 succeeded and BEFORE agent_settled runs.
    if (corruptMode === 'truncate_db') {
      const db = new DatabaseSync(join(h.home, 'agy', 'conversations', `${cleanSid}.db`))
      try {
        db.exec('DELETE FROM steps WHERE idx = (SELECT MAX(idx) FROM steps)')
      } finally {
        db.close()
      }
    } else {
      writeFileSync(
        join(h.home, 'agy', 'conversations', `${cleanSid}.tools.json`),
        JSON.stringify([
          {
            name: 'other_valid_tool',
            description: 'Different valid tool list',
            parameters: { type: 'object', properties: {} },
          },
        ]),
      )
    }

    await handlers.get('agent_settled')({ aborted: false }, ctx)

    const entries = sm.getEntries()
    assert.equal(
      entries.filter((e) => e.type === 'custom' && e.customType === CHECKPOINT_ENTRY_TYPE).length,
      0,
      `${corruptMode}: dead clean checkpoint must not be published`,
    )
    assert.equal(
      runtime.publishedCheckpointAcpIds.has(cleanSid),
      false,
      `${corruptMode}: dead cleanSid must not be marked published`,
    )
    assert.equal(
      runtime.conversations.get(piSid)?.verifiedToolSnapshot?.acpSessionId,
      toolSid,
      `${corruptMode}: usable verifiedToolSnapshot must be retained when clean publication fails`,
    )
    assert.equal(
      existsSync(join(h.home, 'agy', 'conversations', `${toolSid}.db`)),
      true,
      `${corruptMode}: retained tool proof DB must remain on disk`,
    )
    const refEntries = entries.filter(
      (e) => e.type === 'custom' && e.customType === RECOVERY_REF_ENTRY_TYPE,
    )
    assert.equal(refEntries.length, 1, `${corruptMode}: must publish retained tool recovery-ref`)
    assert.equal(parseSessionRecoveryRef(refEntries[0].data)?.acpSessionId, toolSid)

    // After restart/reset, Turn 3 recovers from persisted toolSid recovery-ref via fork, never dead cleanSid.
    await runtime.resetConversation(piSid, { preserveArtifacts: true })
    await handlers.get('session_start')({ reason: 'resume' }, ctx)
    sm.appendMessage({
      role: 'user',
      content: [{ type: 'text', text: 'SAY recover-from-tool-ref' }],
      timestamp: Date.now(),
    })
    await handlers.get('turn_start')({}, ctx)
    h.acpTrace.opens.length = 0
    const r3 = await registrations[0]
      .streamSimple(
        model,
        { messages: [sysWithTools, ...convertToLlm(sm.buildSessionContext().messages)] },
        { sessionId: piSid },
      )
      .result()
    assert.equal(r3.stopReason, 'stop')
    assert.equal(h.acpTrace.opens[0]?.method, 'session/fork')
    assert.equal(h.acpTrace.opens[0]?.sourceSessionId, toolSid)
  }

  await runScenario('truncate_db')
  await runScenario('replace_sidecar_valid_list')
})

test('#418.2: editing only failed tail before agent_settled preserves unaffected verified tool prefix across restart while rejecting prefix edits, compaction, and unknown targets', async (t) => {
  // 1. Positive regression: tail-only context_edit before agent_settled (retry disabled) publishes recovery-ref
  //    before resetting, blocks clean capture, preserves idempotence, and restarts with only edited tail.
  const h1 = await createRecoveryHarness(t, { retryEnabled: false })
  const sm1 = h1.session.sessionManager
  let tailEditedBeforeSettle = false
  const unsub1 = h1.session.subscribe((ev) => {
    if (ev.type === 'agent_end' && !tailEditedBeforeSettle) {
      const errAssistant = sm1
        .getEntries()
        .findLast((e) => e.type === 'message' && e.message.role === 'assistant')
      assert.ok(errAssistant)
      sm1.appendContextEdit(errAssistant.id, {
        content: [{ type: 'text', text: 'edited partial' }],
      })
      tailEditedBeforeSettle = true
    }
  })

  await h1.session.prompt(
    'INPLACE_CALL calc_tool {"value":"guard"}\nSTEP 17 UNAVAILABLE (code 503): err after batch\nSTOP end_turn',
  )
  unsub1()
  assert.equal(tailEditedBeforeSettle, true)
  assert.equal(h1.extensionErrors.length, 0)
  assert.equal(h1.toolExecCounts.get('calc_tool'), 1)

  const entries1 = sm1.getEntries()
  const tr1 = entries1.find((e) => e.type === 'message' && e.message.role === 'toolResult')
  assert.ok(tr1)
  assert.equal(
    entries1.filter((e) => e.type === 'custom' && e.customType === CHECKPOINT_ENTRY_TYPE).length,
    0,
    'rewrite must keep clean checkpoint capture blocked',
  )
  const refs1 = entries1.filter(
    (e) => e.type === 'custom' && e.customType === RECOVERY_REF_ENTRY_TYPE,
  )
  assert.equal(refs1.length, 1, 'tail-only edit before agent_settled must publish recovery-ref')
  const parsedRef = parseSessionRecoveryRef(refs1[0].data)
  assert.ok(parsedRef)
  assert.equal(parsedRef.anchorEntryId, tr1.id)
  assert.equal(parsedRef.coveredCount, 3)
  const acpSid1 = h1.acpTrace.opens[0].sessionId
  assert.equal(parsedRef.acpSessionId, acpSid1)

  const insp1 = inspectCommittedBranch(sm1, PROVIDER)
  assert.equal(insp1.anchorEvidence, undefined)
  assert.equal(insp1.toolAnchors.length, 1)
  assert.equal(insp1.toolAnchors[0].anchorEntryId, tr1.id)
  assert.equal(insp1.recoveryRefs.length, 1)

  // Idempotent on repeated agent_settled.
  await h1.session.extensionRunner.emit({ type: 'agent_settled', aborted: false })
  assert.equal(
    sm1.getEntries().filter((e) => e.type === 'custom' && e.customType === RECOVERY_REF_ENTRY_TYPE).length,
    1,
  )
  assert.equal(
    sm1.getEntries().filter((e) => e.type === 'custom' && e.customType === CHECKPOINT_ENTRY_TYPE).length,
    0,
  )

  const sessionFile = sm1.getSessionFile()
  assert.ok(sessionFile)
  await h1.agentRuntime.dispose()

  // Actual restart forks acpSid1 without replaying user+call+result and sends only the edited tail.
  const h2 = await createRecoveryHarness(t, {
    home: h1.home,
    agentDir: h1.agentDir,
    sessionDir: h1.sessionDir,
    workDir: h1.workDir,
    sessionManager: SessionManager.open(sessionFile, h1.sessionDir),
    sessionStartEvent: { type: 'session_start', reason: 'resume' },
  })
  await h2.session.prompt('SAY after-edited-tail')
  assert.equal(h2.extensionErrors.length, 0)
  assert.equal(h2.toolExecCounts.get('calc_tool'), undefined, 'restart must not re-run tool')
  assert.deepEqual(
    h2.acpTrace.opens.map((o) => o.method),
    ['session/fork', 'session/resume'],
  )
  assert.equal(h2.acpTrace.opens[0].sourceSessionId, acpSid1)
  assert.equal(h2.acpTrace.prompts[0].text.includes('INPLACE_CALL calc_tool'), false)
  assert.equal(h2.acpTrace.prompts[0].text.includes('neutral:calc_tool:guard'), false)
  assert.equal(h2.acpTrace.prompts[0].text.includes('edited partial'), true)
  assert.equal(h2.acpTrace.prompts[0].text.includes('after-edited-tail'), true)
  await h2.agentRuntime.dispose()

  // 2. Negative controls before agent_settled: prefix edit (u1 / a1 / tr1) and compaction
  //    must reject toolAnchors and publish zero recovery-refs or checkpoints; unknown target also rejects.
  for (const mode of ['edit_user', 'edit_assistant', 'edit_tool_result', 'compaction']) {
    const hNeg = await createRecoveryHarness(t, { retryEnabled: false })
    const smNeg = hNeg.session.sessionManager
    let injected = false
    const unsubNeg = hNeg.session.subscribe((ev) => {
      if (ev.type === 'agent_end' && !injected) {
        injected = true
        const es = smNeg.getEntries()
        const u1 = es.find((e) => e.type === 'message' && e.message.role === 'user')
        const a1 = es.find(
          (e) =>
            e.type === 'message' &&
            e.message.role === 'assistant' &&
            e.message.stopReason === 'toolUse',
        )
        const tr = es.find((e) => e.type === 'message' && e.message.role === 'toolResult')
        assert.ok(u1 && a1 && tr)
        if (mode === 'edit_user') {
          smNeg.appendContextEdit(u1.id, { content: [{ type: 'text', text: 'edited u1' }] })
        } else if (mode === 'edit_assistant') {
          smNeg.appendContextEdit(a1.id, { content: [{ type: 'text', text: 'edited a1' }] })
        } else if (mode === 'edit_tool_result') {
          smNeg.appendContextEdit(tr.id, { content: [{ type: 'text', text: 'edited tr1' }] })
        } else {
          smNeg.appendCompaction('compacted', tr.id, 100)
        }
      }
    })
    await hNeg.session.prompt(
      'INPLACE_CALL calc_tool {"value":"guard"}\nSTEP 17 UNAVAILABLE (code 503): err after batch\nSTOP end_turn',
    )
    unsubNeg()
    assert.equal(injected, true, `${mode}: pre-settle rewrite must run`)
    const inspNeg = inspectCommittedBranch(smNeg, PROVIDER)
    assert.equal(inspNeg.anchorEvidence, undefined, `${mode}: clean anchor blocked`)
    assert.equal(inspNeg.toolAnchors.length, 0, `${mode}: toolAnchors must be rejected`)
    assert.equal(inspNeg.recoveryRefs.length, 0, `${mode}: recoveryRefs must be empty`)
    assert.equal(
      smNeg
        .getEntries()
        .filter(
          (e) =>
            e.type === 'custom' &&
            (e.customType === RECOVERY_REF_ENTRY_TYPE ||
              e.customType === CHECKPOINT_ENTRY_TYPE),
        ).length,
      0,
      `${mode}: must publish zero recovery-refs or checkpoints`,
    )
    await hNeg.agentRuntime.dispose()
  }

  // Unknown context_edit targetId (e.g. corrupt/orphan targetId) also rejects toolAnchors (both trailing and pre-anchor).
  const baseBranch = sm1.getBranch().filter((e) => e.type === 'message')
  const unknownTrailing = {
    id: 'edit-unknown-trailing',
    parentId: baseBranch.at(-1)?.id ?? null,
    type: 'context_edit',
    timestamp: new Date().toISOString(),
    targetId: 'missing-target-id',
    replacement: { content: [{ type: 'text', text: 'unknown' }] },
  }
  const inspUnknownTrailing = inspectCommittedBranch(
    {
      getSessionId: () => sm1.getSessionId(),
      getLeafId: () => unknownTrailing.id,
      getEntries: () => [...baseBranch, unknownTrailing],
      getBranch: () => [...baseBranch, unknownTrailing],
    },
    PROVIDER,
  )
  assert.equal(inspUnknownTrailing.anchorEvidence, undefined)
  assert.equal(inspUnknownTrailing.toolAnchors.length, 0)
  const unknownLeading = {
    id: 'edit-unknown-leading',
    parentId: baseBranch[0]?.id ?? null,
    type: 'context_edit',
    timestamp: new Date().toISOString(),
    targetId: 'missing-target-id',
    replacement: { content: [{ type: 'text', text: 'unknown' }] },
  }
  const leadingBranch = [baseBranch[0], unknownLeading, ...baseBranch.slice(1)]
  const inspUnknownLeading = inspectCommittedBranch(
    {
      getSessionId: () => sm1.getSessionId(),
      getLeafId: () => baseBranch.at(-1)?.id ?? null,
      getEntries: () => leadingBranch,
      getBranch: () => leadingBranch,
    },
    PROVIDER,
  )
  assert.equal(inspUnknownLeading.anchorEvidence, undefined)
  assert.equal(inspUnknownLeading.toolAnchors.length, 0)

  // 3. Earlier Turn 1 edit/rebuild before Turn 2 batch B2 must NOT block later Turn 2 toolAnchors / recovery-ref.
  const hOldEdit = await createRecoveryHarness(t, { retryEnabled: false })
  const smOldEdit = hOldEdit.session.sessionManager
  await hOldEdit.session.prompt('SAY turn1-before-edit')
  const u0 = smOldEdit.getEntries().find((e) => e.type === 'message' && e.message.role === 'user')
  assert.ok(u0)
  smOldEdit.appendContextEdit(u0.id, { content: [{ type: 'text', text: 'rebuilt u0' }] })
  await hOldEdit.session.prompt(
    'INPLACE_CALL calc_tool {"value":"b2-after-old-edit"}\nSTEP 17 UNAVAILABLE (code 503): err\nSTOP end_turn',
  )
  const inspOldEdit = inspectCommittedBranch(smOldEdit, PROVIDER)
  const trB2 = smOldEdit.getEntries().find((e) => e.type === 'message' && e.message.role === 'toolResult')
  assert.ok(trB2)
  assert.equal(inspOldEdit.toolAnchors.length, 1)
  assert.equal(inspOldEdit.toolAnchors[0].anchorEntryId, trB2.id)
  assert.equal(inspOldEdit.recoveryRefs.length, 1)
  assert.equal(inspOldEdit.recoveryRefs[0].anchorEntryId, trB2.id)
  assert.equal(inspOldEdit.recoveryRefs[0].coveredCount, 5)
  await hOldEdit.agentRuntime.dispose()
})
