// End-to-end runtime tests against the scripted local fake ACP agent.
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { spawn } from 'node:child_process'
import {
  chmodSync,
  existsSync,
  mkdirSync,
  readdirSync,
  readFileSync,
  rmSync,
  statSync,
  symlinkSync,
  utimesSync,
  writeFileSync,
} from 'node:fs'
import { join } from 'node:path'
import { DatabaseSync } from 'node:sqlite'
import { PassThrough, Writable } from 'node:stream'
import {
  isContextOverflow,
  isRetryableAssistantError,
} from '@earendil-works/pi-ai'
import { SessionManager } from '@earendil-works/pi-coding-agent'
import { AcpProcess } from '../src/acp-process.ts'
import { findConfigOption, offeredEffortsFrom } from '../src/catalog.ts'
import { inspectCommittedBranch } from '../src/branch.ts'
import { CONTEXT_WINDOW_1M, DEFAULT_CONFIG } from '../src/config.ts'
import {
  EMPTY_INPUT_CONTINUATION,
  inputPrompt,
  wireMessageKey,
} from '../src/history.ts'
import { JsonRpcRemoteError } from '../src/jsonrpc.ts'
import {
  CALL_TOOL_NAME,
  MCP_SERVER_NAME,
  consumeToolDelta,
  toBridgeTools,
} from '../src/mcp-bridge.ts'
import { streamPi } from '../src/pi-stream.ts'
import { binaryFingerprint, REQUIRED_DOORSTOP_MODS } from '../src/preflight.ts'
import { LlmError } from '../src/protocol.ts'
import {
  AntigravityRuntime,
  mapError,
  parseSessionCheckpoint,
} from '../src/runtime.ts'
import {
  claimLiveSession,
  computeSessionTrajectoryDigests,
  MAX_TOOLS_SIDECAR_BYTES,
  pruneStaleSessionArtifacts,
  readSessionCursors,
  readSessionToolsSidecar,
  removeSessionArtifacts,
  writeSessionToolsSidecar,
} from '../src/session-db.ts'
import { AcpTurn, pumpStep, settleSegment } from '../src/turn.ts'
import { digest, KeyedMutex } from '../src/util.ts'
import { addCleanup, makeTempDir } from './helpers/temp.mjs'
import {
  encodeGenaiStruct,
  encodeStepMeta,
  makeErrorDetailsPayload,
  makeErrorMessagePayload,
  makePlannerPayload,
  pbBytesField,
  pbStringField,
  pbVarint,
  pbVarintField,
  seedSessionDb,
} from './helpers/proto-db.mjs'
import {
  captureAnchoredCheckpoint,
  collect,
  fakeAgy,
  hasAnyLiveSessionOwner,
  makeDirectRuntime,
  makeOwnAssistant,
  makeRuntime,
  readJsonlLog,
  stageCheckpoint,
  stageCheckpoints,
  textFromChunks,
} from './helpers/runtime.mjs'

const cleanAnchor = (chunks, anchorEntryId = 'a-clean') => ({
  anchorEntryId,
  leafId: anchorEntryId,
  answerText: (chunks !== undefined ? textFromChunks(chunks) : '') || 'non-empty-placeholder',
  answerHasImage: false,
})

test('warmup discovers models, efforts, tier and caches catalog.json', async (t) => {
  const { runtime } = makeRuntime(t)
  assert.equal(runtime.catalog.list().length, 0)
  await runtime.warmup()
  assert.ok(runtime.catalog.list().length > 0)
  assert.equal(runtime.status().contextWindow, CONTEXT_WINDOW_1M)
  assert.equal(runtime.status().liveSessions, 0)
  assert.equal(runtime.process, undefined)
  assert.equal(runtime.sweeper, undefined)
})

test('ensureProcess & warmup lifecycle: stops child on post-start errors/failures, stops sweeper, preserves warmupPromise on caller abort, and cleans only owned claims', async (t) => {
  // Helper creating runtime with tracked spawned child processes.
  const makeTracked = (overrides = {}) => {
    const home = makeTempDir(t, 'pi-agy-proc-life-')
    const spawned = []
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
        const exited = new Promise((resolve) =>
          child.on('exit', (code, signal) => resolve({ code, signal })),
        )
        spawned.push({ exited, get killed() { return child.killed } })
        return {
          stdin: child.stdin,
          stdout: child.stdout,
          exited,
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
      onModelsChanged: overrides.onModelsChanged ?? (() => {}),
    })
    addCleanup(t, () => runtime.dispose())
    return { runtime, home, spawned }
  }

  // 1a. ensureProcess stops child and does not orphan it when ACP agentInfo.version is too old.
  {
    const { runtime, spawned } = makeTracked({ env: { FAKE_AGY_VERSION: '1.5.28' } })
    await assert.rejects(
      () =>
        collect(
          runtime.stream({
            model: 'gemini-4-argon',
            sessionId: 'S-OLD-AGENTINFO',
            system: 'Sys.',
            messages: [{ id: 'u1', role: 'user', content: [{ type: 'text', text: 'hi' }] }],
          }),
        ),
      (err) => err?.code === 'PROVIDER_ERROR',
    )
    assert.equal(spawned.length, 1)
    await spawned[0].exited
    assert.equal(runtime.process, undefined)
    assert.equal(runtime.startingProc, undefined)
    assert.equal(runtime.sweeper, undefined)
    assert.equal(runtime.status().state, 'error')
    assert.match(runtime.status().error ?? '', /too old/i)
  }

  // 1b. ensureProcess stops child and does not orphan it when onModelsChanged throws post-start.
  {
    const { runtime, spawned } = makeTracked({
      env: { FAKE_AGY_IMAGE: '0' },
      onModelsChanged: () => {
        throw new Error('onModelsChanged exploded')
      },
    })
    await assert.rejects(
      () =>
        collect(
          runtime.stream({
            model: 'gemini-4-argon',
            sessionId: 'S-MODELS-THROW',
            system: 'Sys.',
            messages: [{ id: 'u1', role: 'user', content: [{ type: 'text', text: 'hi' }] }],
          }),
        ),
      (err) => err?.code === 'PROVIDER_ERROR',
    )
    assert.equal(spawned.length, 1)
    await spawned[0].exited
    assert.equal(runtime.process, undefined)
    assert.equal(runtime.startingProc, undefined)
    assert.equal(runtime.sweeper, undefined)
    assert.equal(runtime.status().state, 'error')
    assert.match(runtime.status().error ?? '', /onModelsChanged exploded/)
  }

  // 1c. openSessionWithTenant cleans up SID, claim, tenant, and unprotected DB if onModelsChanged throws
  //     or triggers abort during post-open catalog.observe, and skips observe when disposed/dead.
  {
    const { runtime, home } = makeTracked({
      onModelsChanged: () => {
        throw new Error('post-open onModelsChanged exploded')
      },
    })
    let openedSid1
    const origNew = AcpProcess.prototype.newSession
    const newHook = t.mock.method(AcpProcess.prototype, 'newSession', async function (...args) {
      const res = await origNew.apply(this, args)
      openedSid1 = res.sessionId
      return res
    })
    try {
      await assert.rejects(
        () =>
          collect(
            runtime.stream({
              model: 'gemini-4-argon',
              sessionId: 'S-OPEN-OBS-THROW',
              system: 'Sys.',
              tools: [{ name: 'bash', description: 'cmd', parameters: { type: 'object' } }],
              messages: [{ id: 'u1', role: 'user', content: [{ type: 'text', text: 'hi' }] }],
            }),
          ),
        (err) => err?.code === 'PROVIDER_ERROR',
      )
      assert.ok(openedSid1)
      assert.equal(runtime.conversations.get('S-OPEN-OBS-THROW')?.session, undefined)
      assert.equal(runtime.tenants.size, 0)
      assert.equal(runtime.claimedByProc.size, 0)
      assert.equal(hasAnyLiveSessionOwner(home, openedSid1), false)
      assert.equal(existsSync(join(home, 'agy', 'conversations', `${openedSid1}.db`)), false)
    } finally {
      newHook.mock.restore()
    }

    // Post-callback revalidation catches synchronous abort triggered inside onModelsChanged.
    const ac = new AbortController()
    const { runtime: runtimeAbort, home: homeAbort } = makeTracked({
      onModelsChanged: () => {
        ac.abort()
      },
    })
    let openedSid2
    const newHook2 = t.mock.method(AcpProcess.prototype, 'newSession', async function (...args) {
      const res = await origNew.apply(this, args)
      openedSid2 = res.sessionId
      return res
    })
    try {
      const abortRes = await collect(
        runtimeAbort.stream({
          model: 'gemini-4-argon',
          sessionId: 'S-OPEN-OBS-ABORT',
          system: 'Sys.',
          signal: ac.signal,
          tools: [{ name: 'bash', description: 'cmd', parameters: { type: 'object' } }],
          messages: [{ id: 'u1', role: 'user', content: [{ type: 'text', text: 'hi' }] }],
        }),
      )
      assert.equal(abortRes.at(-1)?.reason.kind, 'aborted')
      assert.ok(openedSid2)
      assert.equal(runtimeAbort.conversations.get('S-OPEN-OBS-ABORT')?.session, undefined)
      assert.equal(runtimeAbort.tenants.size, 0)
      assert.equal(runtimeAbort.claimedByProc.size, 0)
      assert.equal(hasAnyLiveSessionOwner(homeAbort, openedSid2), false)
      assert.equal(existsSync(join(homeAbort, 'agy', 'conversations', `${openedSid2}.db`)), false)
    } finally {
      newHook2.mock.restore()
    }

    // Disposed/dead proc skips catalog.observe/onModelsChanged post-open.
    let modelsCallsOnDispose = 0
    const { runtime: runtimeDisposed } = makeTracked({
      onModelsChanged: () => {
        modelsCallsOnDispose++
      },
    })
    const origOpenWithTenant = runtimeDisposed.openSessionWithTenant.bind(runtimeDisposed)
    const disposeHook = t.mock.method(runtimeDisposed, 'openSessionWithTenant', async function (conv, proc, opts) {
      return origOpenWithTenant(conv, proc, {
        ...opts,
        open: async (ctx) => {
          const res = await opts.open(ctx)
          void runtimeDisposed.dispose()
          return res
        },
      })
    })
    try {
      await assert.rejects(
        () =>
          collect(
            runtimeDisposed.stream({
              model: 'gemini-4-argon',
              sessionId: 'S-OPEN-DISPOSE-SKIP',
              system: 'Sys.',
              messages: [{ id: 'u1', role: 'user', content: [{ type: 'text', text: 'hi' }] }],
            }),
          ),
        (err) => err?.code === 'ABORTED' || err?.code === 'PROVIDER_ERROR',
      )
      assert.equal(modelsCallsOnDispose, 0, 'disposed runtime must skip catalog.observe/onModelsChanged')
    } finally {
      disposeHook.mock.restore()
    }
  }

  // 2a. warmup on idle newSession failure detaches child immediately and stops sweeper.
  {
    const { runtime, spawned } = makeTracked()
    const newFail = t.mock.method(AcpProcess.prototype, 'newSession', async () => {
      throw new Error('warmup newSession boom')
    })
    try {
      await assert.rejects(() => runtime.warmup({ force: true }), /warmup newSession boom/)
    } finally {
      newFail.mock.restore()
    }
    assert.equal(spawned.length, 1)
    await spawned[0].exited
    assert.equal(runtime.process, undefined)
    assert.equal(runtime.sweeper, undefined)
    assert.equal(runtime.claimedByProc.size, 0)
  }

  // 2b. warmup on idle claim failure detaches child, stops sweeper, and never deletes/cleans unowned session artifacts.
  {
    const { runtime, home, spawned } = makeTracked()
    const convDir = join(home, 'agy', 'conversations')
    mkdirSync(convDir, { recursive: true })
    const foreignDb = join(convDir, 's-foreign-owned.db')
    writeFileSync(foreignDb, 'keep-foreign-db')
    assert.equal(claimLiveSession(home, 's-foreign-owned', 'aabbccddeeff0011'), true)

    const newSpy = t.mock.method(AcpProcess.prototype, 'newSession', async () => ({
      sessionId: 's-foreign-owned',
      configOptions: [],
    }))
    const closeSpy = t.mock.method(AcpProcess.prototype, 'closeSession')
    try {
      await assert.rejects(() => runtime.warmup({ force: true }), /Could not claim session s-foreign-owned/)
      assert.equal(closeSpy.mock.callCount(), 1, 'warmup finally must not issue extra closeSession for unowned session')
    } finally {
      newSpy.mock.restore()
      closeSpy.mock.restore()
    }
    assert.equal(spawned.length, 1)
    await spawned[0].exited
    assert.equal(runtime.process, undefined)
    assert.equal(runtime.sweeper, undefined)
    assert.equal(existsSync(foreignDb), true, 'warmup must never remove artifacts for an unowned session')
    assert.equal(hasAnyLiveSessionOwner(home, 's-foreign-owned'), true)
  }

  // 2c. Caller abort on warmup does NOT clear warmupPromise prematurely; joining caller shares probe,
  //     and active stream prevents idle warmup from detaching shared proc or stopping sweeper.
  {
    const { runtime, spawned } = makeTracked()
    const gate = Promise.withResolvers()
    const entered = Promise.withResolvers()
    const origNew = AcpProcess.prototype.newSession
    let newCalls = 0
    const gatedNew = t.mock.method(AcpProcess.prototype, 'newSession', async function (...args) {
      newCalls++
      if (newCalls === 1) {
        entered.resolve()
        await gate.promise
      }
      return origNew.apply(this, args)
    })
    try {
      const ac1 = new AbortController()
      const p1 = runtime.warmup({ force: true, signal: ac1.signal })
      await entered.promise
      ac1.abort(new Error('caller 1 aborted'))
      await assert.rejects(() => p1, /caller 1 aborted/)
      assert.ok(runtime.warmupPromise, 'warmupPromise must stay active until probe finishes')

      const p2 = runtime.warmup({ force: true })
      const pStream = collect(
        runtime.stream({
          model: 'gemini-4-argon',
          sessionId: 'S-CONCURRENT-STREAM',
          system: 'Sys.',
          messages: [{ id: 'u1', role: 'user', content: [{ type: 'text', text: 'concurrent stream' }] }],
        }),
      )
      gate.resolve()
      const [, streamRes] = await Promise.all([p2, pStream])
      assert.equal(streamRes.at(-1)?.reason.kind, 'stop')
      assert.equal(spawned.length, 1, 'shared warmup + stream must reuse single process')
      assert.ok(runtime.process?.alive, 'warmup must not detach proc while stream/conversation is active')
      assert.ok(runtime.sweeper, 'warmup must not stop sweeper while stream/conversation is active')
      assert.equal(runtime.warmupPromise, undefined)
    } finally {
      gate.resolve()
      gatedNew.mock.restore()
    }
  }

  // 3a. #367.13: warmup respects maxLiveSessions=1 and never displaces an active stream or abandons parked tools.
  {
    const { runtime } = makeTracked({ config: { maxLiveSessions: 1 } })
    const origPrompt = AcpProcess.prototype.prompt
    const promptEntered = Promise.withResolvers()
    const releasePrompt = Promise.withResolvers()
    let promptGateOnce = true
    const gatedPrompt = t.mock.method(AcpProcess.prototype, 'prompt', async function (...args) {
      if (promptGateOnce) {
        promptGateOnce = false
        promptEntered.resolve()
        await releasePrompt.promise
      }
      return origPrompt.apply(this, args)
    })
    const newSpy = t.mock.method(AcpProcess.prototype, 'newSession')
    try {
      const pActive = collect(
        runtime.stream({
          model: 'gemini-4-argon',
          sessionId: 'S-WARM-ACT',
          system: 'Sys.',
          messages: [{ id: 'u1', role: 'user', content: [{ type: 'text', text: 'active stream' }] }],
        }),
      )
      await promptEntered.promise
      assert.equal(newSpy.mock.callCount(), 1)
      await assert.rejects(
        () => runtime.warmup({ force: true }),
        (err) => err?.code === 'RATE_LIMIT',
      )
      assert.equal(newSpy.mock.callCount(), 1, 'warmup must reject RATE_LIMIT before calling newSession')
      releasePrompt.resolve()
      const activeRes = await pActive
      assert.equal(activeRes.at(-1)?.reason.kind, 'stop')
    } finally {
      releasePrompt.resolve()
      gatedPrompt.mock.restore()
      newSpy.mock.restore()
    }

    // Parked tool call occupies the 1 slot: warmup must fail RATE_LIMIT without abandoning parkedHandoff.
    const tool = { name: 'bash', description: 'Run cmd.', parameters: { type: 'object' } }
    const rPark = await collect(
      runtime.stream({
        model: 'gemini-4-argon',
        sessionId: 'S-WARM-PARK',
        system: 'Sys.',
        tools: [tool],
        messages: [{ id: 'u1', role: 'user', content: [{ type: 'text', text: 'CALL bash {"cmd":"pwd"}' }] }],
      }),
    )
    const tc = rPark.find((c) => c.type === 'block-end' && c.block.type === 'tool-call')?.block
    assert.ok(tc)
    const parkConv = runtime.conversations.get('S-WARM-PARK')
    const parkSid = parkConv.session.sessionId
    await assert.rejects(
      () => runtime.warmup({ force: true }),
      (err) => err?.code === 'RATE_LIMIT',
    )
    assert.ok(parkConv.parkedHandoff, 'warmup must never abandon parked tools')
    assert.equal(parkConv.session?.sessionId, parkSid)

    const rDone = await collect(
      runtime.stream({
        model: 'gemini-4-argon',
        sessionId: 'S-WARM-PARK',
        system: 'Sys.',
        tools: [tool],
        messages: [
          { id: 'u1', role: 'user', content: [{ type: 'text', text: 'CALL bash {"cmd":"pwd"}' }] },
          { id: 'a1', role: 'assistant', source: { kind: 'model', provider: 'antigravity-acp' }, content: [tc] },
          { id: 'tr1', role: 'tool', toolCallId: tc.id, content: [{ type: 'text', text: '/tmp' }] },
        ],
      }),
    )
    assert.equal(rDone.at(-1)?.reason.kind, 'stop')
    assert.equal(parkConv.session?.sessionId, parkSid)
  }

  // 3b. #367.13: warmup reserves slot during newSession + closeSession under maxLiveSessions=1,
  //     releases slot on throws, and evicts only idle sessions (preserving resumableSessions).
  {
    const logDir = makeTempDir(t, 'pi-agy-warm-cap-')
    const logFile = join(logDir, 'prompts.jsonl')
    const { runtime } = makeTracked({
      config: { maxLiveSessions: 1 },
      env: { FAKE_AGY_LOG: logFile },
    })

    // First, in-flight warmup blocks concurrent stream under maxLiveSessions=1, then releases on failure.
    const origNew = AcpProcess.prototype.newSession
    const newEntered = Promise.withResolvers()
    const releaseNew = Promise.withResolvers()
    let failProbe = true
    const newGateHook = t.mock.method(AcpProcess.prototype, 'newSession', async function (...args) {
      if (failProbe) {
        failProbe = false
        newEntered.resolve()
        await releaseNew.promise
        throw new Error('probe failed after reserving slot')
      }
      return origNew.apply(this, args)
    })
    try {
      const pWarmFail = runtime.warmup({ force: true })
      await newEntered.promise
      await assert.rejects(
        () =>
          collect(
            runtime.stream({
              model: 'gemini-4-argon',
              sessionId: 'S-WHILE-WARM',
              system: 'Sys.',
              messages: [{ id: 'u1', role: 'user', content: [{ type: 'text', text: 'blocked by warmup slot' }] }],
            }),
          ),
        (err) => err?.code === 'RATE_LIMIT',
      )
      releaseNew.resolve()
      await assert.rejects(() => pWarmFail, /probe failed after reserving slot/)
      assert.equal(runtime.pendingSessionSlots.size, 0)
      assert.equal(runtime.closingSessionSlots.size, 0)
    } finally {
      releaseNew.resolve()
      newGateHook.mock.restore()
    }

    // Slot was released after warmup throw: S-IDLE now runs, gets cleanly evicted by warmup, and resumes via session/resume!
    const u1Idle = { id: 'u1', role: 'user', content: [{ type: 'text', text: 'idle seed' }] }
    const rIdle = await collect(
      runtime.stream({
        model: 'gemini-4-argon',
        sessionId: 'S-IDLE-WARM',
        system: 'Sys.',
        messages: [u1Idle],
      }),
    )
    const a1Idle = makeOwnAssistant('a1', rIdle)
    const idleSid = runtime.conversations.get('S-IDLE-WARM').session.sessionId

    // Delay warmup's closeSession to verify closing slot holds maxLiveSessions=1 until cleanup completes.
    const origClose = AcpProcess.prototype.closeSession
    const closeStarted = Promise.withResolvers()
    const releaseClose = Promise.withResolvers()
    let delayProbeClose = false
    const closeGateHook = t.mock.method(AcpProcess.prototype, 'closeSession', async function (sid) {
      if (delayProbeClose && sid !== idleSid) {
        delayProbeClose = false
        closeStarted.resolve()
        await releaseClose.promise
      }
      return origClose.call(this, sid)
    })
    try {
      const origNew2 = AcpProcess.prototype.newSession
      const armCloseDelay = t.mock.method(AcpProcess.prototype, 'newSession', async function (...args) {
        const res = await origNew2.apply(this, args)
        if (res.sessionId !== idleSid) delayProbeClose = true
        return res
      })
      let pWarmOk
      try {
        pWarmOk = runtime.warmup({ force: true })
        await closeStarted.promise
        await assert.rejects(
          () =>
            collect(
              runtime.stream({
                model: 'gemini-4-argon',
                sessionId: 'S-LOAD-AFTER',
                system: 'Sys.',
                messages: [{ id: 'u1', role: 'user', content: [{ type: 'text', text: 'blocked by closing warmup' }] }],
              }),
            ),
          (err) => err?.code === 'RATE_LIMIT',
        )
        releaseClose.resolve()
        await pWarmOk
      } finally {
        releaseClose.resolve()
        armCloseDelay.mock.restore()
      }
    } finally {
      closeGateHook.mock.restore()
    }
    assert.equal(runtime.pendingSessionSlots.size, 0)
    assert.equal(runtime.closingSessionSlots.size, 0)
    assert.equal(runtime.claimedByProc.size, 0)
    assert.equal(runtime.resumableSessions.get('S-IDLE-WARM')?.snapshot.acpSessionId, idleSid)

    // S-IDLE-WARM resumes without full replay after warmup evicted it.
    const resumeRes = await collect(
      runtime.stream({
        model: 'gemini-4-argon',
        sessionId: 'S-IDLE-WARM',
        system: 'Sys.',
        messages: [
          u1Idle,
          a1Idle,
          { id: 'u2', role: 'user', content: [{ type: 'text', text: 'after warmup evict' }] },
        ],
      }),
    )
    assert.equal(resumeRes.at(-1)?.reason.kind, 'stop')
    assert.equal(runtime.conversations.get('S-IDLE-WARM').session?.sessionId, idleSid)
    const logs = readFileSync(logFile, 'utf8').trim().split('\n').map((l) => JSON.parse(l))
    assert.equal(logs.at(-1).text.includes('<conversation_history>'), false)
  }

  // 4. #400.4: dispose while --version or ensureCapacity is pending prevents prepareHome from
  //    recreating pids/<pid> or pruning aged preserved DBs after checkpointedAcpIds clears.
  {
    const home = makeTempDir(t, 'pi-agy-dispose-preflight-')
    const convDir = join(home, 'agy', 'conversations')
    mkdirSync(convDir, { recursive: true })
    const agedDb = join(convDir, 's-aged-preserved.db')
    writeFileSync(agedDb, 'preserved-aged-db')
    const agedDate = new Date(Date.now() - 8 * 24 * 60 * 60 * 1000)
    utimesSync(agedDb, agedDate, agedDate)

    const versionEntered = Promise.withResolvers()
    const releaseVersion = Promise.withResolvers()
    const spawned = []
    const runtime = new AntigravityRuntime({
      config: { ...DEFAULT_CONFIG, command: fakeAgy, home, requireDoorstop: false },
      spawnAcp: (argv, cwd) => {
        const child = spawn(process.execPath, [argv[0], ...argv.slice(1)], {
          cwd,
          env: process.env,
          stdio: ['pipe', 'pipe', 'pipe'],
        })
        const exited = new Promise((resolve) =>
          child.on('exit', (code, signal) => resolve({ code, signal })),
        )
        spawned.push({ exited })
        return {
          stdin: child.stdin,
          stdout: child.stdout,
          exited,
          terminate: () => child.kill(),
          stderrTail: () => '',
        }
      },
      runCommand: async (argv) => {
        if (argv.includes('--version')) {
          versionEntered.resolve()
          await releaseVersion.promise
        }
        return { code: 0, stdout: '1.5.29\n', stderr: '' }
      },
      log: { info: () => {}, warn: () => {} },
      onModelsChanged: () => {},
    })
    addCleanup(t, () => runtime.dispose({ preserveArtifacts: true }))
    stageCheckpoint(runtime, 'S-AGED-PRESERVED', {
      version: 2,
      acpSessionId: 's-aged-preserved',
      lastStepIdx: 0,
      lastGenMetaIdx: 0,
      lastExecMetaIdx: -1,
      anchorEntryId: 'a1',
      systemHash: 'h',
      wirePrefixKeys: ['msg:u1', 'own:a1'],
      toolsDigest: digest([]),
      knownTools: {},
      trajectoryDigest: `sha256:v1:${'0'.repeat(64)}`,
      hasHistory: false,
    })
    utimesSync(agedDb, agedDate, agedDate)

    const pWarm = runtime.warmup({ force: true })
    await versionEntered.promise
    await runtime.dispose({ preserveArtifacts: true })
    releaseVersion.resolve()
    await assert.rejects(() => pWarm, (err) => err?.code === 'PROVIDER_ERROR')
    assert.equal(spawned.length, 0, 'disposed runtime must not spawn ACP child')
    assert.equal(existsSync(join(home, 'pids', String(process.pid))), false, 'prepareHome must not recreate pids/<pid> after dispose')
    assert.equal(existsSync(agedDb), true, 'prepareHome must not prune aged preserved DB after dispose cleared checkpointedAcpIds')
    assert.equal(runtime.pendingSessionSlots.size, 0)

    // Dispose while ensureCapacity is pending must also skip ensureProcess/runCommand.
    let runCmdCalls = 0
    const { runtime: rCap, spawned: sCap } = makeTracked()
    const origEnsureCap = rCap.ensureCapacity.bind(rCap)
    const capEntered = Promise.withResolvers()
    const releaseCap = Promise.withResolvers()
    const capHook = t.mock.method(rCap, 'ensureCapacity', async function (k) {
      await origEnsureCap(k)
      capEntered.resolve()
      await releaseCap.promise
    })
    const cmdSpy = t.mock.method(rCap.host, 'runCommand', async () => {
      runCmdCalls++
      return { code: 0, stdout: '1.5.29\n', stderr: '' }
    })
    try {
      const pCapWarm = rCap.warmup({ force: true })
      await capEntered.promise
      await rCap.dispose({ preserveArtifacts: true })
      releaseCap.resolve()
      await assert.rejects(() => pCapWarm, (err) => err?.code === 'PROVIDER_ERROR')
      assert.equal(runCmdCalls, 0, 'disposed after ensureCapacity must not invoke runPreflight/runCommand')
      assert.equal(sCap.length, 0)
      assert.equal(rCap.pendingSessionSlots.size, 0)
    } finally {
      releaseCap.resolve()
      capHook.mock.restore()
      cmdSpy.mock.restore()
    }
  }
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

test('consumeToolDelta tracks added, description-updated, schema-updated, restored, and disabled tools cleanly', () => {
  const tool1 = toBridgeTools([
    {
      name: 'alpha',
      description: 'v1',
      parameters: { type: 'object', properties: { q: { type: 'string' } } },
    },
  ])[0]
  const tool1Desc2 = toBridgeTools([
    {
      name: 'alpha',
      description: 'v2',
      parameters: { type: 'object', properties: { q: { type: 'string' } } },
    },
  ])[0]
  const tool1Schema2 = toBridgeTools([
    {
      name: 'alpha',
      description: 'v2',
      parameters: { type: 'object', properties: { q: { type: 'number' } } },
    },
  ])[0]
  const tool2 = toBridgeTools([
    { name: 'beta', description: 'new', parameters: { type: 'object' } },
  ])[0]

  const state = {
    advertisedToolDigests: new Map([[tool1.name, digest(tool1)]]),
    advertisedToolSchemaDigests: new Map([
      [tool1.name, digest(tool1.inputSchema)],
    ]),
    knownTools: new Map([[tool1.name, digest(tool1)]]),
  }

  // Unchanged -> empty
  assert.equal(consumeToolDelta(state, [tool1]), '')

  // (a) Description-only change on an advertised tool -> direct invocation, no call_tool or parameters
  const deltaDescOnly = consumeToolDelta(state, [tool1Desc2])
  assert.ok(
    deltaDescOnly.includes(
      '[tool description updated — direct alpha schema is current; invoke alpha directly]:',
    ),
  )
  assert.ok(deltaDescOnly.includes('"description":"v2"'))
  assert.equal(deltaDescOnly.includes(CALL_TOOL_NAME), false)
  assert.equal(deltaDescOnly.includes('"parameters"'), false)

  // (d) inputSchema change + non-advertised tool addition -> routed through call_tool
  const deltaSchemaAndAdd = consumeToolDelta(state, [tool1Schema2, tool2])
  assert.ok(
    deltaSchemaAndAdd.includes(
      `[tool updated — direct alpha is stale; invoke via ${CALL_TOOL_NAME} with {"name":"alpha","arguments":{...}}]:`,
    ),
  )
  assert.ok(
    deltaSchemaAndAdd.includes(
      `[tool available via ${CALL_TOOL_NAME} with {"name":"beta","arguments":{...}}]:`,
    ),
  )
  assert.ok(deltaSchemaAndAdd.includes('"parameters"'))

  // (b) Schema-stale -> reverted schema with updated description + disable beta
  const deltaRevertedSchema = consumeToolDelta(state, [tool1Desc2])
  assert.ok(
    deltaRevertedSchema.includes(
      '[tool description updated — direct alpha schema is current; invoke alpha directly]:',
    ),
  )
  assert.equal(deltaRevertedSchema.includes(CALL_TOOL_NAME), false)
  assert.equal(deltaRevertedSchema.includes('"parameters"'), false)
  assert.ok(deltaRevertedSchema.includes('[tool disabled: beta]'))

  // Disable alpha
  const deltaDisable = consumeToolDelta(state, [])
  assert.ok(deltaDisable.includes('[tool disabled: alpha]'))

  // (c) Disabled -> restored with updated description -> direct invocation
  const deltaRestoredDesc = consumeToolDelta(state, [tool1Desc2])
  assert.ok(
    deltaRestoredDesc.includes(
      '[tool restored with updated description — invoke alpha directly]:',
    ),
  )
  assert.ok(deltaRestoredDesc.includes('"description":"v2"'))
  assert.equal(deltaRestoredDesc.includes(CALL_TOOL_NAME), false)
  assert.equal(deltaRestoredDesc.includes('"parameters"'), false)

  // (e) Revert to advertised -> [tool restored: alpha]
  const deltaRestored = consumeToolDelta(state, [tool1])
  assert.ok(deltaRestored.includes('[tool restored: alpha]'))
})

test('DP3: mid-session description-only change preserves direct invocation across idle sweep, session/resume (.tools.json sidecar), and subsequent schema change without changing v2 checkpoints', async (t) => {
  const logFile = join(makeTempDir(t, 'pi-agy-dp3-'), 'prompts.jsonl')
  let now = 1_000
  const { runtime, home } = makeRuntime(t, {
    config: { idleSessionTtlMs: 1_000 },
    env: { FAKE_AGY_LOG: logFile },
    monotonicNow: () => now,
  })
  const resumeMethods = []
  const origResume = AcpProcess.prototype.resumeSession
  const resumeSpy = t.mock.method(
    AcpProcess.prototype,
    'resumeSession',
    function (params, listener, timeoutMs) {
      resumeMethods.push(params.sessionId)
      return origResume.call(this, params, listener, timeoutMs)
    },
  )

  try {
    const toolAlphaV1 = {
      name: 'alpha',
      description: 'v1',
      parameters: { type: 'object', properties: { q: { type: 'string' } } },
    }
    const toolAlphaDesc2 = {
      name: 'alpha',
      description: 'v2',
      parameters: { type: 'object', properties: { q: { type: 'string' } } },
    }
    const toolAlphaDesc3 = {
      name: 'alpha',
      description: 'v3',
      parameters: { type: 'object', properties: { q: { type: 'string' } } },
    }
    const toolAlphaSchema2 = {
      name: 'alpha',
      description: 'v2',
      parameters: { type: 'object', properties: { q: { type: 'number' } } },
    }
    const toolAlphaSchema3 = {
      name: 'alpha',
      description: 'v3',
      parameters: { type: 'object', properties: { q: { type: 'number' } } },
    }

    const u1 = {
      id: 'u1',
      role: 'user',
      content: [{ type: 'text', text: 'SAY turn 1' }],
    }
    const chunks1 = await collect(
      runtime.stream({
        model: 'gemini-4-argon',
        sessionId: 'S-DP3-E2E',
        system: 'Sys.',
        tools: [toolAlphaV1],
        messages: [u1],
      }),
    )
    const a1 = makeOwnAssistant('a1', chunks1)

    // Mid-session description-only change: direct notice, no call_tool / parameters.
    const u2 = {
      id: 'u2',
      role: 'user',
      content: [{ type: 'text', text: 'SAY turn 2' }],
    }
    const chunks2 = await collect(
      runtime.stream({
        model: 'gemini-4-argon',
        sessionId: 'S-DP3-E2E',
        system: 'Sys.',
        tools: [toolAlphaDesc2],
        messages: [u1, a1, u2],
      }),
    )
    const a2 = makeOwnAssistant('a2', chunks2)

    const entriesBeforeSweep = readJsonlLog(logFile)
    assert.equal(entriesBeforeSweep.length, 2)
    assert.equal(entriesBeforeSweep[1].session, entriesBeforeSweep[0].session)
    assert.ok(
      entriesBeforeSweep[1].text.includes(
        '[tool description updated — direct alpha schema is current; invoke alpha directly]:',
      ),
    )
    assert.ok(entriesBeforeSweep[1].text.includes('"description":"v2"'))
    assert.equal(entriesBeforeSweep[1].text.includes(CALL_TOOL_NAME), false)
    assert.equal(entriesBeforeSweep[1].text.includes('"parameters"'), false)

    // Capture v2 checkpoint and verify zero format changes + frozen .tools.json sidecar.
    const cp2 = captureAnchoredCheckpoint(runtime, 'S-DP3-E2E', 'a2', a2)
    assert.ok(cp2)
    assert.equal(cp2.version, 2)
    assert.equal(Object.hasOwn(cp2, 'advertisedToolSchemaDigests'), false)
    assert.equal(Object.hasOwn(cp2, 'advertisedTools'), false)
    assert.deepEqual(parseSessionCheckpoint(JSON.parse(JSON.stringify(cp2))), cp2)
    assert.equal(
      cp2.knownTools.alpha,
      digest(toBridgeTools([toolAlphaDesc2])[0]),
    )
    assert.deepEqual(
      readSessionToolsSidecar(home, cp2.acpSessionId),
      toBridgeTools([toolAlphaV1]),
    )

    // Idle sweep -> session/resume preserves description-updated knownTools and handles schema change.
    now += 2_000
    await runtime.sweep()
    assert.equal(runtime.status().liveSessions, 0)

    const u3 = {
      id: 'u3',
      role: 'user',
      content: [{ type: 'text', text: 'SAY turn 3' }],
    }
    const chunks3 = await collect(
      runtime.stream({
        model: 'gemini-4-argon',
        sessionId: 'S-DP3-E2E',
        system: 'Sys.',
        tools: [toolAlphaDesc2],
        messages: [u1, a1, u2, a2, u3],
      }),
    )
    const a3 = makeOwnAssistant('a3', chunks3)
    assert.equal(resumeMethods.length, 1)

    const u4 = {
      id: 'u4',
      role: 'user',
      content: [{ type: 'text', text: 'SAY turn 4' }],
    }
    await collect(
      runtime.stream({
        model: 'gemini-4-argon',
        sessionId: 'S-DP3-E2E',
        system: 'Sys.',
        tools: [toolAlphaSchema2],
        messages: [u1, a1, u2, a2, u3, a3, u4],
      }),
    )

    const entriesAfterResume = readJsonlLog(logFile)
    assert.equal(entriesAfterResume.length, 4)
    assert.equal(entriesAfterResume[2].session, entriesAfterResume[0].session)
    assert.equal(
      entriesAfterResume[2].text.includes('<harness_tool_update>'),
      false,
    )
    assert.equal(entriesAfterResume[3].session, entriesAfterResume[0].session)
    assert.ok(
      entriesAfterResume[3].text.includes(
        `[tool updated — direct alpha is stale; invoke via ${CALL_TOOL_NAME} with {"name":"alpha","arguments":{...}}]:`,
      ),
    )
    assert.ok(entriesAfterResume[3].text.includes('"parameters"'))

    // Cold restart from v2 checkpoint loads .tools.json sidecar on session/resume (after fork),
    // keeps description-only changes direct, and routes subsequent schema-only change to call_tool.
    await runtime.dispose()
    const coldLog = join(makeTempDir(t, 'pi-agy-dp3-cold-'), 'prompts.jsonl')
    const { runtime: coldRt } = makeRuntime(t, {
      home,
      autoDispose: true,
      env: { FAKE_AGY_LOG: coldLog },
    })
    stageCheckpoint(coldRt, 'S-DP3-E2E', cp2)

    const u3Cold = {
      id: 'u3-cold',
      role: 'user',
      content: [{ type: 'text', text: 'SAY cold turn 3' }],
    }
    const chunks3Cold = await collect(
      coldRt.stream({
        model: 'gemini-4-argon',
        sessionId: 'S-DP3-E2E',
        system: 'Sys.',
        tools: [toolAlphaDesc3],
        messages: [u1, a1, u2, a2, u3Cold],
      }),
    )
    const a3Cold = makeOwnAssistant('a3-cold', chunks3Cold)
    assert.equal(resumeMethods.length, 2)

    const u4Cold = {
      id: 'u4-cold',
      role: 'user',
      content: [{ type: 'text', text: 'SAY cold turn 4' }],
    }
    await collect(
      coldRt.stream({
        model: 'gemini-4-argon',
        sessionId: 'S-DP3-E2E',
        system: 'Sys.',
        tools: [toolAlphaSchema3],
        messages: [u1, a1, u2, a2, u3Cold, a3Cold, u4Cold],
      }),
    )

    const coldEntries = readJsonlLog(coldLog)
    assert.equal(coldEntries.length, 2)
    assert.equal(coldEntries[0].text.includes('<conversation_history>'), false)
    assert.deepEqual(coldEntries[0].tools, ['alpha', CALL_TOOL_NAME])
    assert.ok(
      coldEntries[0].text.includes(
        '[tool description updated — direct alpha schema is current; invoke alpha directly]:',
      ),
    )
    assert.ok(coldEntries[0].text.includes('"description":"v3"'))
    assert.equal(coldEntries[0].text.includes(CALL_TOOL_NAME), false)
    assert.equal(coldEntries[0].text.includes('"parameters"'), false)
    assert.equal(coldEntries[1].session, coldEntries[0].session)
    assert.ok(
      coldEntries[1].text.includes(
        `[tool updated — direct alpha is stale; invoke via ${CALL_TOOL_NAME} with {"name":"alpha","arguments":{...}}]:`,
      ),
    )
    assert.ok(coldEntries[1].text.includes('"parameters"'))
  } finally {
    resumeSpy.mock.restore()
  }
})

test('DP3: circular tool parameters schema rejects cleanly before opening ACP session or registering tenant', async (t) => {
  const { runtime } = makeRuntime(t)
  const newSpy = t.mock.method(AcpProcess.prototype, 'newSession')
  try {
    const circularSchema = { type: 'object', properties: {} }
    circularSchema.properties.self = circularSchema

    await assert.rejects(
      () =>
        collect(
          runtime.stream({
            model: 'gemini-4-argon',
            sessionId: 'S-DP3-CIRCULAR',
            system: 'Sys.',
            tools: [
              {
                name: 'circular_tool',
                description: 'broken schema',
                parameters: circularSchema,
              },
            ],
            messages: [
              { id: 'u1', role: 'user', content: [{ type: 'text', text: 'hi' }] },
            ],
          }),
        ),
    )

    assert.equal(newSpy.mock.callCount(), 0)
    assert.equal(runtime.tenants.size, 0)
    assert.equal(runtime.status().liveSessions, 0)
  } finally {
    newSpy.mock.restore()
  }
})

test('DP3: mutating caller tool parameters after Turn 1 does not alias session.advertisedTools, MCP tools/list, checkpoint sidecar, or Turn 2 call_tool delta', async (t) => {
  const logFile = join(makeTempDir(t, 'pi-agy-schema-clone-'), 'prompts.jsonl')
  const { runtime } = makeRuntime(t, { env: { FAKE_AGY_LOG: logFile } })
  const alpha = {
    name: 'alpha',
    description: 'Alpha tool',
    parameters: {
      type: 'object',
      properties: { q: { type: 'string' } },
      required: ['q'],
    },
  }
  const sid = 'S-DP3-SCHEMA-CLONE'
  const u1 = { id: 'u1', role: 'user', content: [{ type: 'text', text: 'turn 1' }] }
  const r1 = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: sid,
      system: 'Sys.',
      tools: [alpha],
      messages: [u1],
    }),
  )
  assert.equal(r1.at(-1)?.reason.kind, 'stop')

  const conv = runtime.conversations.get(sid)
  const tenantKey = conv.session.tenantKey
  const secret = runtime.tenants.get(tenantKey).secret

  // Mutate caller's nested parameters object in place after Turn 1 settles.
  alpha.parameters.properties.q.type = 'number'

  assert.equal(
    conv.session.advertisedTools.find((tool) => tool.name === 'alpha')?.inputSchema.properties.q.type,
    'string',
  )
  const listRes = await fetch(`${runtime.bridge.url}/${tenantKey}`, {
    method: 'POST',
    headers: {
      'content-type': 'application/json',
      accept: 'application/json, text/event-stream',
      authorization: `Bearer ${secret}`,
    },
    body: JSON.stringify({ jsonrpc: '2.0', id: 1, method: 'tools/list', params: {} }),
  }).then((res) => res.text())
  const listDataLine = listRes.split(/\r?\n/).find((l) => l.startsWith('data:'))
  const listPayload = JSON.parse(listDataLine ? listDataLine.slice(5).trim() : listRes)
  const listedAlpha = listPayload.result.tools.find((tool) => tool.name === 'alpha')
  assert.equal(listedAlpha?.inputSchema?.properties?.q?.type, 'string')

  const cp = runtime.captureCheckpoint(sid, cleanAnchor(r1, 'a1'))
  assert.ok(cp, 'v2 checkpoint capture must succeed with matching cloned sidecar digest')
  runtime.confirmCheckpointPublished(sid, cp)

  const r2 = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: sid,
      system: 'Sys.',
      tools: [alpha],
      messages: [u1, makeOwnAssistant('a1', r1), { id: 'u2', role: 'user', content: [{ type: 'text', text: 'turn 2' }] }],
    }),
  )
  assert.equal(r2.at(-1)?.reason.kind, 'stop')
  const entries = readJsonlLog(logFile)
  assert.equal(entries.length, 2)
  assert.match(entries[1].text, /<harness_tool_update>/)
  assert.match(entries[1].text, /call_tool/)
  assert.match(entries[1].text, /"type":"number"/)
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
  const logFile = join(makeTempDir(t, 'pi-agy-log-'), 'prompts.jsonl')
  const { runtime } = makeRuntime(t, { env: { FAKE_AGY_LOG: logFile } })

  const chunks1 = await collect(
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
        makeOwnAssistant('a1', chunks1),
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
  assert.ok(!entries[1].text.includes('echo:gemini-4-argon'))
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
    proc.link = () => ({
      request: async (_m, _p, opts) => {
        opts?.onResult?.(result)
        return result
      },
    })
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
  const logFile = join(makeTempDir(t, 'pi-agy-res-'), 'prompts.jsonl')
  let now = 1_000
  const { runtime, home } = makeRuntime(t, {
    config: { idleSessionTtlMs: 1_000 },
    env: { FAKE_AGY_LOG: logFile },
    monotonicNow: () => now,
  })
  const verifyResume = checkExclusiveOpen(t, home, 'resumeSession')

  const chunks1 = await collect(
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
        makeOwnAssistant('a1', chunks1),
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
  const logFile = join(makeTempDir(t, 'pi-agy-retry-'), 'prompts.jsonl')
  const { runtime } = makeRuntime(t, { env: { FAKE_AGY_LOG: logFile } })

  const chunks1 = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-RETRY',
      system: 'You are Pi.',
      messages: [
        { id: 'u1', role: 'user', content: [{ type: 'text', text: 'turn 1' }] },
      ],
    }),
  )

  // Turn 2 fails with a transient RPC error; runtime must preserve prior proven prefix.
  await assert.rejects(
    () =>
      collect(
        runtime.stream({
          model: 'gemini-4-argon',
          sessionId: 'S-RETRY',
          system: 'You are Pi.',
          messages: [
            { id: 'u1', role: 'user', content: [{ type: 'text', text: 'turn 1' }] },
            makeOwnAssistant('a1', chunks1),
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
        makeOwnAssistant('a1', chunks1),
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
  const logFile = join(makeTempDir(t, 'pi-agy-cap-'), 'prompts.jsonl')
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

  const mainChunks1 = await collect(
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
        makeOwnAssistant('a1', mainChunks1),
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
  const logFile = join(makeTempDir(t, 'pi-agy-iso-'), 'prompts.jsonl')
  const { runtime } = makeRuntime(t, { env: { FAKE_AGY_LOG: logFile } })

  await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-MAIN',
      system: 'Main.',
      messages: [{ id: 'm1', role: 'user', content: [{ type: 'text', text: 'main 1' }] }],
    }),
  )
  const subChunks1 = await collect(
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
        makeOwnAssistant('sa1', subChunks1),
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
  const logFile = join(makeTempDir(t, 'pi-agy-td-'), 'prompts.jsonl')
  const { runtime } = makeRuntime(t, { env: { FAKE_AGY_LOG: logFile } })
  const toolA = { name: 'alpha', description: 'A', parameters: { type: 'object' } }
  const toolB = { name: 'beta', description: 'B', parameters: { type: 'object' } }

  const tdChunks1 = await collect(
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
            makeOwnAssistant('a1', tdChunks1),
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
        makeOwnAssistant('a1', tdChunks1),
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
  const logDir = makeTempDir(t, 'pi-agy-steer-log-')
  const logFile = join(logDir, 'prompts.jsonl')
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
  const logDir = makeTempDir(t, 'pi-agy-steer-err-')
  const logFile = join(logDir, 'prompts.jsonl')
  const cancelFile = join(logDir, 'cancels.log')
  const eventFile = join(logDir, 'events.jsonl')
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
  const logDir = makeTempDir(t, 'pi-agy-steer-delay-ok-')
  const eventFile = join(logDir, 'events.jsonl')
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
    const logDir = makeTempDir(t, 'pi-agy-steer-timeout-')
    const logFile = join(logDir, 'prompts.jsonl')
    const cancelFile = join(logDir, 'cancels.log')
    const eventFile = join(logDir, 'events.jsonl')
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
          makeOwnAssistant('a-next', nextTurn),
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
  const logDir = makeTempDir(t, 'pi-agy-steer-abort-')
  const logFile = join(logDir, 'prompts.jsonl')
  const cancelFile = join(logDir, 'cancels.log')
  const eventFile = join(logDir, 'events.jsonl')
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
        makeOwnAssistant('a-next', recovered),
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
  // Allow real ACP/MCP round trips on busy runners, then park longer than that budget.
  const turnInactivityTimeoutMs = 1_000
  const { runtime } = makeRuntime(t, { config: { turnInactivityTimeoutMs } })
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

  // 2. Time spent executing the tool must not count against the resumed prompt.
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
  await new Promise((r) => setTimeout(r, turnInactivityTimeoutMs + 100))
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
  const logFile = join(makeTempDir(t, 'pi-agy-32002-'), 'prompts.jsonl')
  const { runtime } = makeRuntime(t, { env: { FAKE_AGY_LOG: logFile, FAKE_AGY_REALISTIC_STEPS: '1' } })

  const chunks1 = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-STALE',
      system: 'Sys.',
      messages: [{ id: 'u1', role: 'user', content: [{ type: 'text', text: 'turn 1' }] }],
    }),
  )
  const a1 = makeOwnAssistant('a1', chunks1)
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
        a1,
        { id: 'u2', role: 'user', content: [{ type: 'text', text: 'turn 2 after drop' }] },
      ],
    }),
  )
  const a2 = makeOwnAssistant('a2', chunks2)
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
  conv.lastCleanSnapshot = undefined
  await conv.session.process.closeSession(restoredSid)
  const chunks3 = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-STALE',
      system: 'Sys.',
      messages: [
        { id: 'u1', role: 'user', content: [{ type: 'text', text: 'turn 1' }] },
        a1,
        { id: 'u2', role: 'user', content: [{ type: 'text', text: 'turn 2 after drop' }] },
        a2,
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

test('reformatting own assistant reasoning keeps live session prefix without rebuild, while text or tool edits rebuild', async (t) => {
  const dir = makeTempDir(t, 'pi-agy-own-prefix-')
  const logFile = join(dir, 'prompts.jsonl')
  const { runtime } = makeRuntime(t, { env: { FAKE_AGY_LOG: logFile } })

  const u1 = { id: 'u1', role: 'user', content: [{ type: 'text', text: 'turn 1' }] }
  // Turn 1
  const chunks1 = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-OWN-PREFIX',
      system: 'Sys.',
      messages: [u1],
    }),
  )
  const sid1 = runtime.conversations.get('S-OWN-PREFIX')?.session?.sessionId
  assert.ok(sid1)
  const a1 = makeOwnAssistant('a1-entry', chunks1)
  const cp1 = captureAnchoredCheckpoint(runtime, 'S-OWN-PREFIX', 'a1-entry', a1)
  assert.ok(cp1)
  stageCheckpoint(runtime, 'S-OWN-PREFIX', cp1)

  // Turn 2 runs on the same live session and produces a2.
  const u2 = { id: 'u2', role: 'user', content: [{ type: 'text', text: 'turn 2' }] }
  const chunks2 = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-OWN-PREFIX',
      system: 'Sys.',
      messages: [u1, a1, u2],
    }),
  )
  assert.equal(runtime.conversations.get('S-OWN-PREFIX')?.session?.sessionId, sid1)
  const a2 = makeOwnAssistant('a2-entry', chunks2)

  // Turn 3: own assistant a1 adds reasoning blocks and splits text around reasoning -> coalesced wire key matches live session!
  const a1Text = a1.content[0].text
  const splitAt = Math.max(1, Math.floor(a1Text.length / 2))
  const a1WithReasoning = {
    id: 'a1-v2-reasoning',
    role: 'assistant',
    source: { kind: 'model', provider: 'antigravity-acp' },
    content: [
      { type: 'text', text: a1Text.slice(0, splitAt) },
      { type: 'reasoning', text: 'raw thought' },
      { type: 'text', text: a1Text.slice(splitAt) },
    ],
  }
  await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-OWN-PREFIX',
      system: 'Sys.',
      messages: [
        u1,
        a1WithReasoning,
        u2,
        a2,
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
        u1,
        {
          id: 'a1-v3-tool',
          role: 'assistant',
          source: { kind: 'model', provider: 'antigravity-acp' },
          content: [
            { type: 'tool-call', id: 'c1', name: 'read', arguments: '{}' },
          ],
        },
        u2,
        a2,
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
  const logFile = join(makeTempDir(t, 'pi-agy-503-followup-'), 'prompts.jsonl')
  const { runtime } = makeRuntime(t, { env: { FAKE_AGY_LOG: logFile } })

  const chunks1 = await collect(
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
  const a1 = makeOwnAssistant('a1', chunks1)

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
            a1,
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
        a1,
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
  assert.match(entries[2].text, /turn 2 failed/)
  assert.match(entries[2].text, /turn 3 follow-up/)
})

test('parked tool delivery hitting 503 preserves live session for both Pi retry continuation and user follow-up', async (t) => {
  const logFile = join(makeTempDir(t, 'pi-agy-parked-503-'), 'prompts.jsonl')
  const { runtime } = makeRuntime(t, { env: { FAKE_AGY_LOG: logFile, FAKE_AGY_REALISTIC_STEPS: '1' } })
  const tool = { name: 'bash', description: 'Run shell.', parameters: { type: 'object' } }

  const u1 = {
    id: 'u1',
    role: 'user',
    content: [
      {
        type: 'text',
        text: [
          'INPLACE_CALL bash {"cmd":"ls"}',
          'STEP 17 UNAVAILABLE (code 503): Service temporarily unavailable',
          'STOP end_turn',
        ].join('\n'),
      },
    ],
  }
  const step1 = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-PARKED-503',
      system: 'Sys.',
      tools: [tool],
      messages: [u1],
    }),
  )
  const sid1 = runtime.conversations.get('S-PARKED-503')?.session?.sessionId
  const callId = step1.find((c) => c.type === 'block-end' && c.block.type === 'tool-call').block.id
  assert.ok(sid1)
  assert.ok(callId)

  const deliveredMessages = [
    u1,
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
  const u1b = {
    id: 'u1',
    role: 'user',
    content: [
      {
        type: 'text',
        text: [
          'INPLACE_CALL bash {"cmd":"pwd"}',
          'STEP 17 UNAVAILABLE (code 503): Service temporarily unavailable',
          'STOP end_turn',
        ].join('\n'),
      },
    ],
  }
  const step2 = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-PARKED-503-FOLLOWUP',
      system: 'Sys.',
      tools: [tool],
      messages: [u1b],
    }),
  )
  const sid2 = runtime.conversations.get('S-PARKED-503-FOLLOWUP')?.session?.sessionId
  const callId2 = step2.find((c) => c.type === 'block-end' && c.block.type === 'tool-call').block.id
  const delivered2 = [
    u1b,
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
  const logFile = join(makeTempDir(t, 'pi-agy-cooldown-'), 'prompts.jsonl')
  const now = 1_000
  const setTimeoutSpy = t.mock.method(globalThis, 'setTimeout')
  const { runtime } = makeRuntime(t, {
    env: { FAKE_AGY_LOG: logFile },
    monotonicNow: () => now,
  })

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

  // A different model is not blocked by gemini-4-argon's cooldown (frozen clock guarantees 250ms stays active).
  const timerCallsBeforeOther = setTimeoutSpy.mock.calls.length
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
  assert.equal(
    setTimeoutSpy.mock.calls.slice(timerCallsBeforeOther).some((c) => c.arguments[1] === 250),
    false,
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
  const timerCallsBeforeRetry = setTimeoutSpy.mock.calls.length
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
  assert.ok(
    setTimeoutSpy.mock.calls.slice(timerCallsBeforeRetry).some((c) => c.arguments[1] === 250),
    'expected 250ms cooldown timer on same-model retry',
  )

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
  const logDir = makeTempDir(t, 'pi-agy-fork-log-')
  const logFile = join(logDir, 'prompts.jsonl')
  const { runtime, home } = makeRuntime(t, { env: { FAKE_AGY_LOG: logFile } })
  const readLog = () => (existsSync(logFile) ? readJsonlLog(logFile) : [])

  const u1 = { id: 'u1', role: 'user', content: [{ type: 'text', text: 'turn 1' }] }
  const u2 = { id: 'u2', role: 'user', content: [{ type: 'text', text: 'turn 2' }] }

  // Turn 1 -> capture v0.4 anchored checkpoint C1.
  const chunks1 = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-FORK',
      system: 'Sys.',
      messages: [u1],
    }),
  )
  const a1 = makeOwnAssistant('a1', chunks1)
  const cp1 = captureAnchoredCheckpoint(runtime, 'S-FORK', 'a1', a1)
  assert.ok(cp1, 'expected checkpoint after clean turn 1')
  assert.equal(cp1.lastStepIdx, 1)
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
  assert.equal(readSessionCursors(home, cp1.acpSessionId)?.lastStepIdx, 3)

  // Simulate /tree revert to turn 1: detach with preserveArtifacts and stage C1.
  await runtime.resetConversation('S-FORK', { preserveArtifacts: true })
  assert.equal(
    existsSync(join(home, 'agy', 'conversations', `${cp1.acpSessionId}.db`)),
    true,
  )
  stageCheckpoint(runtime, 'S-FORK', cp1)

  const u2Branch = {
    id: 'u2-branch',
    role: 'user',
    content: [{ type: 'text', text: 'branched turn 2' }],
  }
  const branchChunks = await collect(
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
  assert.equal(readSessionCursors(home, cp1.acpSessionId)?.lastStepIdx, 3)
  assert.equal(readSessionCursors(home, branchPrompt.session)?.lastStepIdx, 3)
  assert.ok(textFromChunks(branchChunks).length > 0)
})

test('cancelled parked tool call recovers via lastCleanCheckpoint with aborted tail instead of full rebuild', async (t) => {
  const logDir = makeTempDir(t, 'pi-agy-esc-log-')
  const logFile = join(logDir, 'prompts.jsonl')
  const { runtime } = makeRuntime(t, { env: { FAKE_AGY_LOG: logFile } })
  const readLog = () => (existsSync(logFile) ? readJsonlLog(logFile) : [])

  const tools = [
    {
      name: 'run',
      description: 'Run tool',
      parameters: { type: 'object', properties: { cmd: { type: 'string' } } },
    },
  ]
  const u1 = { id: 'u1', role: 'user', content: [{ type: 'text', text: 'setup turn' }] }
  const chunks1 = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-ESC',
      system: 'Sys.',
      tools,
      messages: [u1],
    }),
  )
  const a1 = makeOwnAssistant('a1', chunks1)
  const cp1 = captureAnchoredCheckpoint(runtime, 'S-ESC', 'a1', a1)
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
  const steerChunks = await collect(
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
  const a3 = makeOwnAssistant('a3', steerChunks)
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
  const logDir = makeTempDir(t, 'pi-agy-fail-log-')
  const logFile = join(logDir, 'prompts.jsonl')
  const { runtime, home } = makeRuntime(t, {
    env: { FAKE_AGY_FORK_ERROR: '-32603', FAKE_AGY_LOG: logFile },
  })
  const u1 = { id: 'u1', role: 'user', content: [{ type: 'text', text: 'hello' }] }
  const chunks1 = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-FAIL',
      system: 'Sys.',
      messages: [u1],
    }),
  )
  const a1 = makeOwnAssistant('a1', chunks1)
  const cp1 = captureAnchoredCheckpoint(runtime, 'S-FAIL', 'a1', a1)
  assert.ok(cp1)

  await runtime.resetConversation('S-FAIL', { preserveArtifacts: true })
  stageCheckpoint(runtime, 'S-FAIL', cp1)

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
  const logDir = makeTempDir(t, 'pi-agy-guard-log-')
  const logFile = join(logDir, 'prompts.jsonl')
  const { runtime, home } = makeRuntime(t, {
    env: { FAKE_AGY_LOG: logFile },
  })
  const u1 = { id: 'u1', role: 'user', content: [{ type: 'text', text: 'turn one' }] }
  const chunks1 = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-GUARD',
      system: 'Sys.',
      messages: [u1],
    }),
  )
  const a1 = makeOwnAssistant('a1', chunks1)
  const cp1 = captureAnchoredCheckpoint(runtime, 'S-GUARD', 'a1', a1)
  assert.ok(cp1)
  const origDb = join(home, 'agy', 'conversations', `${cp1.acpSessionId}.db`)
  assert.equal(existsSync(origDb), true)

  // Case 1: forkSession returns the same sessionId as the checkpoint.
  await runtime.resetConversation('S-GUARD', { preserveArtifacts: true })
  stageCheckpoint(runtime, 'S-GUARD', cp1)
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
  stageCheckpoint(runtime, 'S-GUARD', cp1)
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
  const chunks1 = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-SWEEP',
      system: 'Sys.',
      messages: [u1],
    }),
  )
  const cp1 = captureAnchoredCheckpoint(runtime, 'S-SWEEP', 'a1', makeOwnAssistant('a1', chunks1))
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
  const logDir = makeTempDir(t, 'pi-agy-touch-log-')
  const logFile = join(logDir, 'prompts.jsonl')
  const { runtime, home } = makeRuntime(t, { env: { FAKE_AGY_LOG: logFile } })

  const u1 = { id: 'u1', role: 'user', content: [{ type: 'text', text: 'initial turn' }] }
  const chunks1 = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-TOUCH',
      system: 'Sys.',
      messages: [u1],
    }),
  )
  const a1 = makeOwnAssistant('a1', chunks1)
  const cp1 = captureAnchoredCheckpoint(runtime, 'S-TOUCH', 'a1', a1)
  assert.ok(cp1)
  const sourceDb = join(home, 'agy', 'conversations', `${cp1.acpSessionId}.db`)

  // Age the source DB past the 7-day prune threshold; verify stageCheckpoint touches it,
  // then re-age before stream() so restoreFromCheckpoint's own touchSessionDb is exercised non-vacuously.
  const tenDaysAgo = new Date(Date.now() - 10 * 24 * 60 * 60 * 1000)
  await runtime.resetConversation('S-TOUCH', { preserveArtifacts: true })
  utimesSync(sourceDb, tenDaysAgo, tenDaysAgo)
  const agedMtime = statSync(sourceDb).mtimeMs
  stageCheckpoint(runtime, 'S-TOUCH', cp1)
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
  assert.match(promptText, /verbatim transcript of turns after the resumed session cursor/)
  assert.equal(promptText.includes('interrupted attempt'), false)
  assert.equal(promptText.includes('initial turn'), false)
  assert.match(promptText, /back to agy/)
})

test('cold runtime stageCheckpoint + warmup preserves aged checkpoint DB via preserveIds while pruning aged orphans', async (t) => {
  const logDir = makeTempDir(t, 'pi-agy-cold-log-')
  const logFile = join(logDir, 'prompts.jsonl')
  const { runtime: runtime1, home } = makeRuntime(t, { env: { FAKE_AGY_LOG: logFile } })

  const u1 = { id: 'u1', role: 'user', content: [{ type: 'text', text: 'aged turn 1' }] }
  const chunks1 = await collect(
    runtime1.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-COLD',
      system: 'Sys.',
      messages: [u1],
    }),
  )
  const a1 = makeOwnAssistant('a1', chunks1)
  const cp1 = captureAnchoredCheckpoint(runtime1, 'S-COLD', 'a1', a1)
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
    stageCheckpoint(runtime2, 'S-COLD', cp1)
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
  const logDir = makeTempDir(t, 'pi-agy-eph-notools-')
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
  const logDir = makeTempDir(t, 'pi-agy-eph-tools-')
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
  let abortedChunks
  try {
    const streamPromise = collect(
      runtime.stream({
        model: 'gemini-4-argon',
        ephemeral: true,
        system: 'Sys.',
        tools: [BASH_TOOL],
        signal: ac.signal,
        messages: [{ id: 'u2', role: 'user', content: [{ type: 'text', text: 'WAIT_CANCEL' }] }],
      }),
    )
    const deadline = Date.now() + 5_000
    while (Date.now() < deadline) {
      if (existsSync(logFile) && readFileSync(logFile, 'utf8').trim().split('\n').filter(Boolean).length >= 2) {
        break
      }
      await new Promise((r) => setTimeout(r, 20))
    }
    assert.equal(
      readFileSync(logFile, 'utf8').trim().split('\n').filter(Boolean).length >= 2,
      true,
      'expected WAIT_CANCEL prompt to be logged before abort',
    )
    ac.abort()
    abortedChunks = await streamPromise
  } finally {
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
  const logDir = makeTempDir(t, 'pi-agy-fresh-clear-')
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
  assert.ok(conv?.lastCleanSnapshot)
  const oldSid = conv.lastCleanSnapshot.acpSessionId
  const oldDb = join(home, 'agy', 'conversations', `${oldSid}.db`)
  assert.equal(existsSync(oldDb), true)

  // Before rebuild, removeUncheckpointedArtifacts protects live in-memory conv.lastCleanSnapshot.
  runtime.removeUncheckpointedArtifacts(oldSid)
  assert.equal(existsSync(oldDb), true)

  // Rebuild via system prompt change (unpersisted -> not in checkpointedAcpIds):
  // openFreshSession clears lastCleanSnapshot before cleanup, cleaning oldSid.db.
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
  const logDir = makeTempDir(t, 'pi-agy-eph-crash-')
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

  // 1b. Cleanup ownership race: proc.exited fires BEFORE stream() finally finishes awaiting promptSettled.
  {
    const { PassThrough } = await import('node:stream')
    const { DatabaseSync } = await import('node:sqlite')
    const { mkdirSync } = await import('node:fs')
    const raceHome = makeTempDir(t, 'pi-agy-eph-race-')
    const childExited = Promise.withResolvers()
    const promptStarted = Promise.withResolvers()
    const raceRuntime = new AntigravityRuntime({
      config: { ...DEFAULT_CONFIG, command: fakeAgy, home: raceHome, requireDoorstop: false },
      spawnAcp: () => {
        const stdin = new PassThrough()
        const stdout = new PassThrough()
        stdin.on('data', (chunk) => {
          for (const line of String(chunk).split('\n').filter(Boolean)) {
            const req = JSON.parse(line)
            if (req.method === 'initialize') {
              stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { protocolVersion: 1 } })}\n`)
            } else if (req.method === 'session/new') {
              const convDir = join(raceHome, 'agy', 'conversations')
              mkdirSync(convDir, { recursive: true })
              const db = new DatabaseSync(join(convDir, 's-eph-race.db'))
              db.exec(
                'CREATE TABLE steps (idx INTEGER PRIMARY KEY, step_type INTEGER, status INTEGER, has_subtrajectory INTEGER, metadata BLOB, error_details BLOB, task_details BLOB, step_payload BLOB);' +
                  'CREATE TABLE gen_metadata (idx INTEGER PRIMARY KEY, data BLOB, size INTEGER);' +
                  'CREATE TABLE executor_metadata (idx INTEGER PRIMARY KEY, data BLOB);',
              )
              db.close()
              stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { sessionId: 's-eph-race', configOptions: [] } })}\n`)
            } else if (req.method === 'session/set_config_option') {
              stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { configOptions: [] } })}\n`)
            } else if (req.method === 'session/prompt') {
              promptStarted.resolve()
            }
          }
        })
        return {
          stdin,
          stdout,
          exited: childExited.promise,
          terminate() {
            childExited.resolve({ code: 1, signal: null })
          },
          stderrTail: () => '',
        }
      },
      runCommand: async () => ({ code: 0, stdout: '1.5.29', stderr: '' }),
      log: { info: () => {}, warn: () => {} },
      onModelsChanged: () => {},
    })
    addCleanup(t, () => raceRuntime.dispose())

    const streamDone = collect(
      raceRuntime.stream({
        model: 'gemini-4-argon',
        ephemeral: true,
        tools: [],
        messages: [{ id: 'u1', role: 'user', content: [{ type: 'text', text: 'wait' }] }],
      }),
    ).catch((err) => err)
    await promptStarted.promise
    const ephConv = [...raceRuntime.conversations.values()].find((c) => c.ephemeral)
    assert.ok(ephConv?.session)
    const ephDb = join(raceHome, 'agy', 'conversations', 's-eph-race.db')
    assert.equal(existsSync(ephDb), true)

    // Exit child first so proc.exited resolves immediately on stop().
    const ephProc = ephConv.session.process
    ephProc.stop()
    const streamErr = await streamDone
    assert.ok(streamErr instanceof Error)
    await ephProc.exited
    await new Promise((r) => setImmediate(r))
    assert.equal(existsSync(ephDb), false, 'ephemeral DB must be removed even when proc.exited races stream finally')
    assert.equal(hasAnyLiveSessionOwner(raceHome, 's-eph-race'), false)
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
  const home = makeTempDir(t, 'pi-agy-hung-dispose-')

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
  const logDir = makeTempDir(t, 'pi-agy-eph-closeto-')
  const logFile = join(logDir, 'prompts.jsonl')
  const { runtime, home } = makeRuntime(t, { env: { FAKE_AGY_LOG: logFile } })

  const closeMock = t.mock.method(AcpProcess.prototype, 'closeSession', () => new Promise(() => {}))
  const ac = new AbortController()
  let timer
  const origPrompt = AcpProcess.prototype.prompt
  const promptMock = t.mock.method(AcpProcess.prototype, 'prompt', function (...args) {
    timer = setTimeout(() => ac.abort(), 30)
    return origPrompt.apply(this, args)
  })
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
    if (timer) clearTimeout(timer)
    promptMock.mock.restore()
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

  // captureCheckpoint fallback when conv.session was cleared (e.g. idle-swept) with valid lastCleanSnapshot DB.
  const { runtime: rt2, home: home2 } = makeRuntime(t)
  const sweptChunks = await collect(
    rt2.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-SWEPT-CP',
      system: 'Sys.',
      messages: [{ id: 'u1', role: 'user', content: [{ type: 'text', text: 'turn 1' }] }],
    }),
  )
  const conv2 = rt2.conversations.get('S-SWEPT-CP')
  const expectedSid = conv2.lastCleanSnapshot.acpSessionId
  conv2.session = undefined
  assert.equal(rt2.checkpointedAcpIds.has(expectedSid), false)
  const captured = rt2.captureCheckpoint('S-SWEPT-CP', cleanAnchor(sweptChunks, 'a1'))
  assert.equal(captured?.acpSessionId, expectedSid)
  assert.equal(rt2.checkpointedAcpIds.has(expectedSid), false, 'captureCheckpoint alone must not pin before confirmCheckpointPublished')
  rt2.confirmCheckpointPublished('S-SWEPT-CP', captured)
  assert.equal(rt2.checkpointedAcpIds.has(expectedSid), true)
  assert.equal(existsSync(join(home2, 'agy', 'conversations', `${expectedSid}.db`)), true)
  assert.equal(existsSync(join(home2, 'agy', 'conversations', `${expectedSid}.tools.json`)), true)
})

test('externalized tools sidecar writes once lazily, slims checkpoint, validates legacy/sidecar restore, and fails closed on tamper/oversize/symlink', async (t) => {
  const logDir = makeTempDir(t, 'pi-agy-sidecar-rt-')
  const logFile = join(logDir, 'prompts.jsonl')
  const { runtime, home } = makeRuntime(t, { env: { FAKE_AGY_LOG: logFile } })
  const readLog = () => readJsonlLog(logFile)

  const tools = [
    {
      name: 'bash',
      description: 'Run bash',
      parameters: { type: 'object', properties: { cmd: { type: 'string' } } },
    },
  ]
  const u1 = {
    id: 'u1',
    role: 'user',
    content: [{ type: 'text', text: 'REALISTIC_TRAJECTORY\nturn 1' }],
  }

  const chunks1 = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-SIDECAR',
      system: 'Sys.',
      tools,
      messages: [u1],
    }),
  )
  const a1 = makeOwnAssistant('a1', chunks1)
  const cp1 = captureAnchoredCheckpoint(runtime, 'S-SIDECAR', 'a1', a1)
  assert.ok(cp1)
  assert.equal('advertisedTools' in cp1, false, 'slim checkpoint must omit inline advertisedTools')
  assert.match(cp1.toolsDigest ?? '', /^[0-9a-f]{24}$/)
  assert.equal(cp1.toolsDigest, digest(toBridgeTools(tools)))

  const sidecarPath = join(home, 'agy', 'conversations', `${cp1.acpSessionId}.tools.json`)
  assert.equal(existsSync(sidecarPath), true)
  assert.deepEqual(readSessionToolsSidecar(home, cp1.acpSessionId), toBridgeTools(tools))

  // Second clean turn / captureCheckpoint does not rewrite immutable sidecar.
  const ino1 = statSync(sidecarPath, { bigint: true }).ino
  const u2 = { id: 'u2', role: 'user', content: [{ type: 'text', text: 'turn 2' }] }
  const chunks2 = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-SIDECAR',
      system: 'Sys.',
      tools,
      messages: [u1, a1, u2],
    }),
  )
  const a2 = makeOwnAssistant('a2', chunks2)
  const cp2 = captureAnchoredCheckpoint(runtime, 'S-SIDECAR', 'a2', a2)
  assert.ok(cp2)
  assert.equal(statSync(sidecarPath, { bigint: true }).ino, ino1)

  // parseSessionCheckpoint enforces v2 schema (rejects v1, empty toolsDigest, and inline advertisedTools).
  assert.equal(
    parseSessionCheckpoint({
      ...cp1,
      version: 1,
    }),
    undefined,
  )
  assert.equal(
    parseSessionCheckpoint({
      ...cp1,
      toolsDigest: '',
    }),
    undefined,
  )
  assert.equal(
    parseSessionCheckpoint({
      ...cp1,
      advertisedTools: toBridgeTools(tools),
    }),
    undefined,
  )
  assert.ok(parseSessionCheckpoint(JSON.parse(JSON.stringify(cp1))))

  // 1. Restore from sidecar succeeds via session/fork without replaying history.
  await runtime.resetConversation('S-SIDECAR', { preserveArtifacts: true })
  stageCheckpoint(runtime, 'S-SIDECAR', cp1)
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

  const savedSidecar = readFileSync(sidecarPath, 'utf8')

  // 2. Slim checkpoint fails closed to session/new when sidecar is missing, tampered, or >8 MiB.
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
    stageCheckpoint(runtime, 'S-SIDECAR', cp1)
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
    stageCheckpoint(runtime, 'S-SIDECAR', cp1)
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
  const failChunks = await collect(
    rtFail.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-FAIL-WRITE',
      system: 'Sys.',
      tools,
      messages: [u1],
    }),
  )
  const convFail = rtFail.conversations.get('S-FAIL-WRITE')
  const sidecarFailPath = join(
    homeFail,
    'agy',
    'conversations',
    `${convFail.session.sessionId}.tools.json`,
  )
  rmSync(sidecarFailPath, { force: true })
  mkdirSync(sidecarFailPath)
  assert.equal(rtFail.captureCheckpoint('S-FAIL-WRITE', cleanAnchor(failChunks, 'a1')), undefined)
})

test('live ownership markers protect dotted IDs, block cross-owner/same-proc fork & resume, hold across closeSession false, and keep forkedSid claimed across truncation', async (t) => {
  const logDir = makeTempDir(t, 'pi-agy-live-markers-')
  const logFile = join(logDir, 'prompts.jsonl')
  const { runtime, home } = makeRuntime(t, { env: { FAKE_AGY_LOG: logFile } })
  const readLog = () => readJsonlLog(logFile)

  const u1 = { id: 'u1', role: 'user', content: [{ type: 'text', text: 'turn 1' }] }
  const chunks1 = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-LIVE',
      system: 'Sys.',
      messages: [u1],
    }),
  )
  const a1 = makeOwnAssistant('a1', chunks1)
  const cp1 = captureAnchoredCheckpoint(runtime, 'S-LIVE', 'a1', a1)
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
  stageCheckpoint(runtime, 'S-LIVE', cp1)
  const forkChunks = await collect(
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
  const u2b = { id: 'u2b', role: 'user', content: [{ type: 'text', text: 'forked branch' }] }
  const a2b = makeOwnAssistant('a2b', forkChunks)
  const prevLiveBranch = runtime.branchStates.get('S-LIVE')
  runtime.syncBranchState('S-LIVE', {
    ...(prevLiveBranch ?? {
      sessionId: 'S-LIVE',
      committedToolCallIds: new Set(),
      completedToolCallIds: new Set(),
      pendingToolCallIds: new Set(),
      projectedToolCallIds: new Set(),
      projectedToolResultIds: new Set(),
      candidates: [cp1],
    }),
    leafId: 'a2b',
    branchEntryIds: ['u1', 'a1', 'u2b', 'a2b'],
  })
  const forkedCp = captureAnchoredCheckpoint(runtime, 'S-LIVE', 'a2b', a2b)
  assert.ok(forkedCp)
  stageCheckpoint(runtime2, 'S-LIVE-2', forkedCp)
  await collect(
    runtime2.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-LIVE-2',
      system: 'Sys.',
      messages: [u1, a1, u2b, a2b, { id: 'u3', role: 'user', content: [{ type: 'text', text: 'blocked fork' }] }],
    }),
  )
  assert.equal(readLog().at(-1).text.includes('<conversation_history>'), true, 'sibling owner must fail closed to session/new')
  removeSessionArtifacts(home, forkedSid)
  assert.equal(existsSync(join(home, 'agy', 'conversations', `${forkedSid}.db`)), true)
  await runtime2.dispose()

  // Same-runtime another conversation holding targetSid blocks resumeSession too.
  runtime.resumableSessions.set('S-RES-BLOCKED', {
    snapshot: { ...liveConv.snapshot },
    dirty: false,
    metaFloorIdx: 0,
  })
  const resumeBlockedSpy = t.mock.method(AcpProcess.prototype, 'resumeSession')
  try {
    await collect(
      runtime.stream({
        model: 'gemini-4-argon',
        sessionId: 'S-RES-BLOCKED',
        system: 'Sys.',
        messages: [u1, a1, u2b, a2b, { id: 'u3', role: 'user', content: [{ type: 'text', text: 'blocked same runtime resume' }] }],
      }),
    )
    assert.equal(resumeBlockedSpy.mock.callCount(), 0)
    assert.equal(readLog().at(-1).text.includes('<conversation_history>'), true)
  } finally {
    resumeBlockedSpy.mock.restore()
  }
  await runtime.resetConversation('S-RES-BLOCKED')

  // Guard: failed close of oldSid === options.excludeSid throws in openSessionWithTenant and falls back to fresh new.
  stageCheckpoints(runtime, 'S-LIVE', [])
  liveConv.liveDirty = true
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
          u2b,
          a2b,
          { id: 'u3-new', role: 'user', content: [{ type: 'text', text: 'excludeSid close fail' }] },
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
    const home = makeTempDir(t, 'pi-agy-midcrash-')
    const encodePlannerOk = (text) => {
      const b = Buffer.from(text, 'utf8')
      return Buffer.concat([Buffer.from([0x0a, b.length]), b, Buffer.from([0x60, 0x02])])
    }
    const encodeUserInputOk = (text) => {
      const b = Buffer.from(text, 'utf8')
      return Buffer.concat([Buffer.from([0x0a, b.length]), b])
    }
    const seed1529Db = (dbPath, steps) => {
      const db = new DatabaseSync(dbPath)
      db.exec(
        'CREATE TABLE IF NOT EXISTS steps (idx INTEGER PRIMARY KEY, step_type INTEGER, status INTEGER, has_subtrajectory INTEGER, metadata BLOB, error_details BLOB, task_details BLOB, step_payload BLOB);' +
          'CREATE TABLE IF NOT EXISTS gen_metadata (idx INTEGER PRIMARY KEY, data BLOB, size INTEGER);' +
          'CREATE TABLE IF NOT EXISTS executor_metadata (idx INTEGER PRIMARY KEY, data BLOB);',
      )
      for (const s of steps) {
        db.prepare(
          'INSERT OR REPLACE INTO steps (idx, step_type, status, has_subtrajectory, metadata, step_payload) VALUES (?, ?, ?, 0, zeroblob(0), ?)',
        ).run(s.idx, s.stepType, s.status, s.payload)
      }
      db.close()
    }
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
              seed1529Db(join(convDir, `${sid}.db`), [])
              stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { sessionId: sid, configOptions: [{ id: 'model', options: [{ value: 'gemini-4-argon', name: 'Argon' }] }] } })}\n`)
            } else if (req.method === 'session/fork') {
              const convDir = join(home, 'agy', 'conversations')
              seed1529Db(join(convDir, 's-forked-crash.db'), [
                { idx: 0, stepType: 14, status: 3, payload: encodeUserInputOk('t1') },
                { idx: 1, stepType: 15, status: 3, payload: encodePlannerOk('ok') },
                { idx: 2, stepType: 15, status: 3, payload: encodePlannerOk('extra') },
              ])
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
              const promptText = (req.params?.prompt ?? [])
                .filter((b) => b.type === 'text')
                .map((b) => b.text)
                .join('')
              const convDir = join(home, 'agy', 'conversations')
              seed1529Db(join(convDir, `${sid}.db`), [
                { idx: 0, stepType: 14, status: 3, payload: encodeUserInputOk(promptText) },
                { idx: 1, stepType: 15, status: 3, payload: encodePlannerOk('ok') },
              ])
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
    addCleanup(t, () => runtime.dispose())

    const u1 = { id: 'u1', role: 'user', content: [{ type: 'text', text: 't1' }] }
    const a1 = { id: 'a1', role: 'assistant', source: { kind: 'model', provider: 'antigravity-acp', model: 'gemini-4-argon' }, content: [{ type: 'text', text: 'ok' }] }
    await collect(runtime.stream({ model: 'gemini-4-argon', sessionId: 'S-CRASH-FORK', system: 'Sys.', messages: [u1] }))
    const cp = captureAnchoredCheckpoint(runtime, 'S-CRASH-FORK', 'a1', a1)
    assert.ok(cp)
    await runtime.resetConversation('S-CRASH-FORK', { preserveArtifacts: true })

    phase = 'fork'
    stageCheckpoint(runtime, 'S-CRASH-FORK', cp)
    await assert.rejects(
      () =>
        collect(
          runtime.stream({
            model: 'gemini-4-argon',
            sessionId: 'S-CRASH-FORK',
            system: 'Sys.',
            messages: [u1, a1, { id: 'u2', role: 'user', content: [{ type: 'text', text: 'after crash' }] }],
          }),
        ),
      (err) => err?.code === 'TRANSPORT',
    )
    assert.equal(existsSync(join(home, 'agy', 'conversations', 's-fresh.db')), false, 'mid-fork worker crash must not fall through to fresh session/new')
    assert.equal(existsSync(join(home, 'agy', 'conversations', 's-forked-crash.db')), false, 'crashed fork DB must be deleted')
    assert.equal(existsSync(join(home, 'agy', 'conversations', 's-src.db')), true, 'source DB must be preserved')
    assert.equal(hasAnyLiveSessionOwner(home, 's-forked-crash'), false)
    await runtime.dispose()
  }

  // 2. Buffered session/new reply after proc.hasExited throws and writes no live marker.
  {
    const home = makeTempDir(t, 'pi-agy-bufreply-')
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
      snapshot: {
        acpSessionId: sid,
        cursors: { lastStepIdx: 0, lastGenMetaIdx: 0, lastExecMetaIdx: 0 },
        systemHash: 'old-hash',
        wirePrefixKeys: ['msg:u1'],
        advertisedTools: [],
        toolsDigest: digest([]),
        knownTools: {},
        hasHistory: false,
        model: 'gemini-4-argon',
        effort: 'high',
      },
      dirty: false,
      metaFloorIdx: 0,
    })
    runtime.dropResumableSession('S-RES-DROP', false)
    assert.equal(existsSync(join(home, 'agy', 'conversations', `${sid}.db`)), true)
    await runtime.dispose()
    assert.equal(existsSync(join(home, 'agy', 'conversations', `${sid}.db`)), false)
  }
})

test('partial output + network step_type=17 rolls back SQLite in-place (Turn 1 and Turn 2) without session/new rebuild', async (t) => {
  const logFile = join(makeTempDir(t, 'pi-agy-rb-prompt-'), 'prompts.jsonl')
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
  assert.equal(conv.liveDirty, true)
  assert.deepEqual(conv.snapshot?.wirePrefixKeys, [])
  assert.deepEqual(conv.snapshot?.cursors, {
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
  assert.equal(conv.liveDirty, false)
  const a1 = makeOwnAssistant('a1', chunks1)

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
            a1,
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
  assert.equal(conv.liveDirty, true)
  assert.equal(conv.snapshot?.cursors?.lastStepIdx, turn1StepIdx)

  const chunks2 = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-RB-1',
      system: 'Sys.',
      messages: [
        { id: 'u1', role: 'user', content: [{ type: 'text', text: 'clean turn 1' }] },
        a1,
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
  const logFile = join(makeTempDir(t, 'pi-agy-rb-tool-'), 'prompts.jsonl')
  const { runtime, home } = makeRuntime(t, { env: { FAKE_AGY_LOG: logFile, FAKE_AGY_REALISTIC_STEPS: '1' } })
  const tools = [
    {
      name: 'bash',
      description: 'Run bash',
      parameters: { type: 'object', properties: { cmd: { type: 'string' } } },
    },
  ]

  // Turn 1a: emit tool call; fake-agy writes STEP 132 (INPLACE_CALL), then after delivery writes SAY + STEP 15 + STEP 17.
  const u1 = {
    id: 'u1',
    role: 'user',
    content: [
      {
        type: 'text',
        text: [
          'INPLACE_CALL bash {"cmd":"ls"}',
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
  assert.equal(conv.liveDirty, true)
  assert.equal(conv.snapshot?.wirePrefixKeys?.length, 3)
  assert.equal(conv.snapshot?.cursors?.lastStepIdx, preDeliverStepIdx)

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
    // Consecutive retry failure MUST preserve covered tool batch and same session!
    assert.equal(conv.session.sessionId, sid)
    assert.equal(conv.needsRebuild, false)
    assert.equal(conv.snapshot?.wirePrefixKeys?.length, 3)
    assert.equal(conv.snapshot?.cursors?.lastStepIdx, preDeliverStepIdx)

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
    assert.equal(conv.liveDirty, false)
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
  const logFile = join(makeTempDir(t, 'pi-agy-rb-edge-'), 'prompts.jsonl')
  const { runtime, home } = makeRuntime(t, { env: { FAKE_AGY_LOG: logFile } })

  // 1. User follow-up after mode=prompt rollback must NOT drop u2.
  const edgeChunks1 = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-EDGE',
      system: 'Sys.',
      messages: [{ id: 'u1', role: 'user', content: [{ type: 'text', text: 'turn 1' }] }],
    }),
  )
  const edgeA1 = makeOwnAssistant('a1', edgeChunks1)
  await assert.rejects(
    () =>
      collect(
        runtime.stream({
          model: 'gemini-4-argon',
          sessionId: 'S-EDGE',
          system: 'Sys.',
          messages: [
            { id: 'u1', role: 'user', content: [{ type: 'text', text: 'turn 1' }] },
            edgeA1,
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
  const edgeChunks3 = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-EDGE',
      system: 'Sys.',
      messages: [
        { id: 'u1', role: 'user', content: [{ type: 'text', text: 'turn 1' }] },
        edgeA1,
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
  const edgeA3 = makeOwnAssistant('a3', edgeChunks3)
  const edgeEntries = readFileSync(logFile, 'utf8')
    .trim()
    .split('\n')
    .map((l) => JSON.parse(l))
  assert.ok(edgeEntries.at(-1).text.includes('IMPORTANT_U2_CONTENT'))
  assert.ok(edgeEntries.at(-1).text.includes('follow-up u3'))

  // 2. Checkpointed session (checkpointedAcpIds.has(sid)) uses fork fallback instead of mutating original DB.
  const convEdge = runtime.conversations.get('S-EDGE')
  const cp = captureAnchoredCheckpoint(runtime, 'S-EDGE', 'a3', edgeA3)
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
            edgeA1,
            { id: 'u2', role: 'user', content: [{ type: 'text', text: 'IMPORTANT_U2_CONTENT' }] },
            {
              id: 'a2-err',
              role: 'assistant',
              source: { kind: 'model', provider: 'other-provider' },
              content: [{ type: 'text', text: 'partial' }],
            },
            { id: 'u3', role: 'user', content: [{ type: 'text', text: 'follow-up u3' }] },
            edgeA3,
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
        edgeA1,
        { id: 'u2', role: 'user', content: [{ type: 'text', text: 'IMPORTANT_U2_CONTENT' }] },
        {
          id: 'a2-err',
          role: 'assistant',
          source: { kind: 'model', provider: 'other-provider' },
          content: [{ type: 'text', text: 'partial' }],
        },
        { id: 'u3', role: 'user', content: [{ type: 'text', text: 'follow-up u3' }] },
        edgeA3,
        { id: 'u4', role: 'user', content: [{ type: 'text', text: 'retry u4' }] },
      ],
    }),
  )
  assert.notEqual(convEdge.session.sessionId, cpSid, 'checkpointed session must fork instead of mutating in-place')
  assert.ok(readSessionCursors(home, cpSid).lastStepIdx >= cpStepBefore)

  // 3. Parked resumableSessions entry with dirty rollback truncates before a single resumeSession.
  const resumeSpy = t.mock.method(AcpProcess.prototype, 'resumeSession')
  try {
    const resChunks1 = await collect(
      runtime.stream({
        model: 'gemini-4-argon',
        sessionId: 'S-RES-RB',
        system: 'Sys.',
        messages: [{ id: 'u1', role: 'user', content: [{ type: 'text', text: 'res turn 1' }] }],
      }),
    )
    const resA1 = makeOwnAssistant('a1', resChunks1)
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
              resA1,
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
    const parkedEntry = runtime.resumableSessions.get('S-RES-RB')
    assert.equal(parkedEntry?.dirty, true)
    assert.ok((parkedEntry?.snapshot?.cursors?.lastStepIdx ?? -1) >= 0)
    const callsBefore = resumeSpy.mock.callCount()
    await collect(
      runtime.stream({
        model: 'gemini-4-argon',
        sessionId: 'S-RES-RB',
        system: 'Sys.',
        messages: [
          { id: 'u1', role: 'user', content: [{ type: 'text', text: 'res turn 1' }] },
          resA1,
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
  const poisonChunks1 = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-POISON',
      system: 'Sys.',
      messages: [{ id: 'u1', role: 'user', content: [{ type: 'text', text: 'p1' }] }],
    }),
  )
  const poisonA1 = makeOwnAssistant('a1', poisonChunks1)
  await assert.rejects(
    () =>
      collect(
        runtime.stream({
          model: 'gemini-4-argon',
          sessionId: 'S-POISON',
          system: 'Sys.',
          messages: [
            { id: 'u1', role: 'user', content: [{ type: 'text', text: 'p1' }] },
            poisonA1,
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

  // 5. Corrupt DB with empty end_turn surfaces retryable EMPTY_RESPONSE with no advancement.
  const corruptChunks1 = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-CORRUPT',
      system: 'Sys.',
      messages: [{ id: 'u1', role: 'user', content: [{ type: 'text', text: 'c1' }] }],
    }),
  )
  const corruptA1 = makeOwnAssistant('a1', corruptChunks1)
  const convCorrupt = runtime.conversations.get('S-CORRUPT')
  const origCorruptSid = convCorrupt.session.sessionId
  const priorPrefixKeys = [...convCorrupt.snapshot.wirePrefixKeys]
  const priorCleanSnap = convCorrupt.lastCleanSnapshot
  const corruptSid = 'corrupt-db-sid'
  const corruptDbPath = join(home, 'agy', 'conversations', `${corruptSid}.db`)
  writeFileSync(corruptDbPath, 'not-a-sqlite-db')
  const emptyPromptMock = t.mock.method(
    AcpProcess.prototype,
    'prompt',
    async () => {
      convCorrupt.session.sessionId = corruptSid
      return { stopReason: 'end_turn' }
    },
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
              corruptA1,
              { id: 'u2', role: 'user', content: [{ type: 'text', text: 'c2' }] },
            ],
          }),
        ),
      (err) => err?.code === 'EMPTY_RESPONSE' && err?.disposition === 'transient',
    )
    assert.deepEqual(convCorrupt.snapshot.wirePrefixKeys, priorPrefixKeys)
    assert.equal(convCorrupt.lastCleanSnapshot?.acpSessionId, priorCleanSnap?.acpSessionId)
  } finally {
    convCorrupt.session.sessionId = origCorruptSid
    emptyPromptMock.mock.restore()
  }
})

test('lossless multimodal replay preserves user and tool result images, partial assistant order, and explicit tool continuation', async (t) => {
  const { runtime } = makeRuntime(t)
  const promptSpy = t.mock.method(AcpProcess.prototype, 'prompt')

  const u1 = { id: 'u1', role: 'user', content: [{ type: 'text', text: 'setup' }] }
  const chunks1 = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-MM-REPLAY',
      system: 'Sys.',
      messages: [u1],
    }),
  )
  const a1 = makeOwnAssistant('a1', chunks1)
  const cp1 = captureAnchoredCheckpoint(runtime, 'S-MM-REPLAY', 'a1', a1)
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
    stageCheckpoint(runtime2, 'S-MM-REPLAY', cp1)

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
        text: 'The <conversation_history> block below is the verbatim transcript of turns after the resumed session cursor (not a compaction or summary); continue directly from the latest user input.\n\n',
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
    // lossless prose outcome image blocks + EMPTY_INPUT_CONTINUATION.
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
        text: '<conversation_history>\n<user>\nsetup\n</user>\n\n[Prior action #1: called screenshot with no arguments]\n\n[Outcome of prior action #1 (screenshot, succeeded):]\n  captured\n',
      },
      { type: 'image', data: 'VE9PTF9JTUc=', mimeType: 'image/webp' },
      {
        type: 'text',
        text: '\n[End of outcome #1]\n</conversation_history>\n\n',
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

  // Live session delta also rejects empty user input without prompting or advancing prefix snapshot.
  const emptyLiveChunks1 = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-EMPTY-LIVE',
      system: 'Sys.',
      messages: [{ id: 'u1', role: 'user', content: [{ type: 'text', text: 'hi' }] }],
    }),
  )
  const conv = runtime.conversations.get('S-EMPTY-LIVE')
  const prevPrefix = [...conv.snapshot.wirePrefixKeys]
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
            makeOwnAssistant('a1', emptyLiveChunks1),
            { id: 'u2-empty', role: 'user', content: [{ type: 'text', text: '' }] },
          ],
        }),
      ),
    (err) => err?.code === 'INVALID_REQUEST',
  )
  assert.equal(promptSpy.mock.callCount(), promptsBefore)
  assert.deepEqual(conv.snapshot.wirePrefixKeys, prevPrefix)
})

test('image capability rejection checks covered prefix first and rejects uncovered images before session open', async (t) => {
  const home = makeTempDir(t, 'pi-agy-img-cap-')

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
  const imgChunks1 = await collect(
    r1.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-IMG-CAP',
      system: 'Sys.',
      messages: [u1Img],
    }),
  )
  const a1Actual = makeOwnAssistant('a1', imgChunks1)
  const cp1 = captureAnchoredCheckpoint(r1, 'S-IMG-CAP', 'a1', a1Actual)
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
    stageCheckpoint(r2, 'S-IMG-CAP', cp1)
    await assert.rejects(
      () =>
        collect(
          r2.stream({
            model: 'gemini-4-argon',
            sessionId: 'S-IMG-CAP',
            system: 'Sys.',
            messages: [
              u1Img,
              a1Actual,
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
          a1Actual,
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
  const logFile = join(makeTempDir(t, 'pi-agy-settle-'), 'prompts.jsonl')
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
  const homeDelayed = makeTempDir(t, 'pi-agy-delayed-db-')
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
  addCleanup(t, () => runtimeDelayed.dispose())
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
  const homeQuotaEof = makeTempDir(t, 'pi-agy-quota-eof-')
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
  addCleanup(t, () => rQuotaEof.dispose())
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
  const homeStallQuota = makeTempDir(t, 'pi-agy-stall-quota-')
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
  addCleanup(t, () => rStallQuota.dispose())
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
  const homeDelayedCreate = makeTempDir(t, 'pi-agy-delay-create-')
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
  addCleanup(t, () => rDelayCreate.dispose())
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
  const homeSteerRecheck = makeTempDir(t, 'pi-agy-steer-recheck-')
  let detachCount = 0
  const rSteerRecheck = makeScriptedRuntime(homeSteerRecheck, () => {})
  addCleanup(t, () => rSteerRecheck.dispose())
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
  const homeSteerEnd = makeTempDir(t, 'pi-agy-steer-ended-')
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
  addCleanup(t, () => rSteerEnd.dispose())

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

function insertRecheckStep(db, idx, row) {
  const meta = pbStringField(12, 'exec-1')
  let errorDetails = null
  let stepPayload = null
  if (row.stepType === 14) {
    stepPayload = pbStringField(1, row.userText ?? '')
  } else if (row.stepType === 15) {
    stepPayload = Buffer.concat([
      ...(row.response ? [pbStringField(1, row.response)] : []),
      ...(row.stopReason !== undefined ? [pbVarintField(12, row.stopReason)] : []),
    ])
  } else if (row.stepType === 17) {
    errorDetails = Buffer.concat([
      pbStringField(3, row.errorText),
      pbStringField(10, row.errorText),
    ])
    stepPayload = pbBytesField(3, errorDetails)
  }
  db.prepare(
    'INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, error_details, task_details, step_payload) VALUES (?, ?, ?, 0, ?, ?, NULL, ?)',
  ).run(idx, row.stepType, row.status, meta, errorDetails, stepPayload)
}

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
  // 3a. Visible answer + end_turn + step 17 -> DONE 15 STOP_PATTERN written on next tick clears 17 and allows clean checkpoint.
  const homeContradict = makeTempDir(t, 'pi-agy-contradict-recheck-')
  const sidContradict = 's-contradict-1'
  const dbPathContradict = seedSessionDb(homeContradict, sidContradict, (db) => {
    insertRecheckStep(db, 1, { stepType: 14, status: 3, userText: 'hi' })
  })
  const rContradict = makeDirectRuntime(t, homeContradict)
  const procContradict = {
    alive: true,
    hasExited: false,
    detachListener() {},
    cancel() {},
    async prompt() {
      const db = new DatabaseSync(dbPathContradict)
      insertRecheckStep(db, 2, { stepType: 17, status: 3, errorText: 'UNAVAILABLE (code 503): transient' })
      db.close()
      turnContradict.onUpdate({
        sessionUpdate: 'agent_message_chunk',
        content: { type: 'text', text: 'Recovered final answer' },
      })
      setImmediate(() => {
        const db2 = new DatabaseSync(dbPathContradict)
        insertRecheckStep(db2, 3, { stepType: 15, status: 3, response: 'Recovered final answer', stopReason: 2 })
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
  const homeMismatch = makeTempDir(t, 'pi-agy-mismatch-recheck-')
  const sidMismatch = 's-mismatch-1'
  const dbPathMismatch = seedSessionDb(homeMismatch, sidMismatch, (db) => {
    insertRecheckStep(db, 1, { stepType: 14, status: 3, userText: 'hi' })
  })
  const rMismatch = makeDirectRuntime(t, homeMismatch)
  const procMismatch = {
    alive: true,
    hasExited: false,
    detachListener() {},
    cancel() {},
    async prompt() {
      const db = new DatabaseSync(dbPathMismatch)
      insertRecheckStep(db, 2, { stepType: 15, status: 3, response: 'tool intent', stopReason: 10 })
      db.close()
      turnMismatch.onUpdate({
        sessionUpdate: 'agent_message_chunk',
        content: { type: 'text', text: 'partial text' },
      })
      setImmediate(() => {
        const db2 = new DatabaseSync(dbPathMismatch)
        insertRecheckStep(db2, 3, { stepType: 17, status: 3, errorText: 'QUOTA_EXHAUSTED: daily quota exhausted' })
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
  const { unlinkSync, writeFileSync } = await import('node:fs')
  const quota = 'QUOTA_EXHAUSTED: daily quota exhausted'
  const transient = 'UNAVAILABLE (code 503): transient'
  for (const scenario of [
    { name: 'unreadable', initial: quota, error: 'QUOTA' },
    { name: 'short', error: 'SERVER' },
    { name: 'refusal', text: 'Cannot comply with that request.', stop: 11, kind: 'stop' },
    { name: 'max_tokens', text: 'Partial output before max tokens', stop: 3, kind: 'continue' },
    { name: 'newer-error', error: 'QUOTA' },
  ]) {
    const { name, text = 'Visible answer before reread' } = scenario
    const home = makeTempDir(t, 'pi-agy-recheck-')
    const runtime = makeDirectRuntime(t, home)
    const turn = new AcpTurn()
    const path = seedSessionDb(home, name, (db) => {
      insertRecheckStep(db, 1, { stepType: 14, status: 3, userText: 'hi' })
    })
    const proc = {
      alive: true,
      hasExited: false,
      detachListener() {},
      cancel() {},
      async prompt() {
        const db = new DatabaseSync(path)
        try {
          insertRecheckStep(db, 2, { stepType: 17, status: 3, errorText: scenario.initial ?? transient })
        } finally {
          db.close()
        }
        turn.onUpdate({ sessionUpdate: 'agent_message_chunk', content: { type: 'text', text } })
        setImmediate(() => {
          if (name === 'unreadable') {
            unlinkSync(path)
            writeFileSync(path, 'not-a-sqlite-db')
            return
          }
          const next = new DatabaseSync(path)
          try {
            if (name === 'short') {
              next.exec('DELETE FROM steps WHERE idx >= 2')
              insertRecheckStep(next, 2, { stepType: 15, status: 3, response: 'Replaced step', stopReason: 2 })
            } else if (name === 'newer-error') {
              insertRecheckStep(next, 3, { stepType: 17, status: 3, errorText: quota })
            } else {
              insertRecheckStep(next, 3, { stepType: 15, status: 3, response: text, stopReason: scenario.stop })
            }
          } finally {
            next.close()
          }
        })
        return { stopReason: scenario.stop ? name : 'end_turn' }
      },
    }
    const conv = {
      key: name, inUse: true, ephemeral: false, needsRebuild: false,
      poisonedSignature: false, lastUsedMs: 0, issuedIds: new Set(),
      session: { sessionId: name, process: proc, metaFloorIdx: null },
    }
    const ok = await runtime.runPromptSegment(
      conv, turn, proc, conv.session, [{ type: 'text', text: 'hi' }], turn.claimSegment(),
    )
    assert.equal(ok, !scenario.error, name)
    assert.equal(turn.latestSettlement?.kind, scenario.kind ?? 'error', name)
    if (scenario.error) assert.equal(turn.latestSettlement.error?.code, scenario.error, name)
    else assert.equal(turn.latestSettlement.canBecomeCleanCheckpoint, false, name)
  }
})

test('v0.4 §6: U2 partial -> rollback -> model select fails -> U3 delivers U2 exactly once without dirty 15', async (t) => {
  const logDir = makeTempDir(t, 'pi-agy-s6-u2-')
  const logFile = join(logDir, 'prompts.jsonl')
  const { runtime, home } = makeRuntime(t, { env: { FAKE_AGY_LOG: logFile } })

  const u1 = { id: 'u1', role: 'user', content: [{ type: 'text', text: 'turn 1 clean' }] }
  const chunks1 = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-S6-U2',
      system: 'Sys.',
      messages: [u1],
    }),
  )
  const a1 = makeOwnAssistant('a1', chunks1)
  const sid = runtime.conversations.get('S-S6-U2').session.sessionId
  const step1 = readSessionCursors(home, sid).lastStepIdx
  assert.equal(step1, 1)

  // U2 produces partial text + hidden dirty 15 + STEP 17 network error -> rolls back to step1.
  const u2Fail = {
    id: 'u2',
    role: 'user',
    content: [
      {
        type: 'text',
        text: [
          'SAY partial u2 leak',
          'STEP 15 hidden-dirty-15',
          'STEP 17 unexpected EOF',
          'STOP end_turn',
        ].join('\n'),
      },
    ],
  }
  await assert.rejects(
    () =>
      collect(
        runtime.stream({
          model: 'gemini-4-argon',
          sessionId: 'S-S6-U2',
          system: 'Sys.',
          messages: [u1, a1, u2Fail],
        }),
      ),
    (err) => err?.code === 'TRANSPORT',
  )
  assert.equal(runtime.captureCheckpoint('S-S6-U2', cleanAnchor(undefined, 'a2')), undefined)

  // Model selection fails before prompt on next attempt -> snapshot must remain at U1/A1, dirty 15 wiped on rollback.
  const origSetConfig = AcpProcess.prototype.setConfigOption
  const cfgFail = t.mock.method(AcpProcess.prototype, 'setConfigOption', async () => {
    throw new JsonRpcRemoteError('session/set_config_option', {
      code: -32602,
      message: 'invalid model option',
    })
  })
  const u2Clean = { id: 'u2', role: 'user', content: [{ type: 'text', text: 'UNIQUE_U2_PAYLOAD' }] }
  await assert.rejects(
    () =>
      collect(
        runtime.stream({
          model: 'gemini-4-neon',
          sessionId: 'S-S6-U2',
          system: 'Sys.',
          messages: [u1, a1, u2Clean],
        }),
      ),
    (err) => err?.code === 'INVALID_REQUEST',
  )
  cfgFail.mock.restore()
  assert.equal(readSessionCursors(home, sid).lastStepIdx, step1, 'hidden dirty 15 must be truncated during rollback')

  // Restored model selection succeeds with U2 + partial + U3 -> U2 appears exactly once in final prompt.
  const a2Partial = {
    id: 'a2p',
    role: 'assistant',
    source: { kind: 'model', provider: 'other-provider' },
    content: [{ type: 'text', text: 'partial u2 leak' }],
  }
  const u3 = { id: 'u3', role: 'user', content: [{ type: 'text', text: 'UNIQUE_U3_PAYLOAD' }] }
  const chunks3 = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-S6-U2',
      system: 'Sys.',
      messages: [u1, a1, u2Clean, a2Partial, u3],
    }),
  )
  assert.equal(chunks3.at(-1)?.reason.kind, 'stop')
  const entries = readFileSync(logFile, 'utf8').trim().split('\n').map((l) => JSON.parse(l))
  const finalPrompt = entries.at(-1).text
  assert.equal(finalPrompt.split('UNIQUE_U2_PAYLOAD').length - 1, 1)
  assert.equal(finalPrompt.split('UNIQUE_U3_PAYLOAD').length - 1, 1)
  assert.equal(finalPrompt.includes('turn 1 clean'), false)
  void origSetConfig
})

test('v0.4 §6: isolated old session late chunks and MCP requests cannot affect replacement prompt', async (t) => {
  const { runtime } = makeRuntime(t)
  const u1 = { id: 'u1', role: 'user', content: [{ type: 'text', text: 'WAIT_CANCEL' }] }
  const origPrompt = AcpProcess.prototype.prompt
  const origNewSession = AcpProcess.prototype.newSession
  let oldSid
  let capturedProc
  let capturedTenantKey
  let capturedMcpUrl
  let capturedAuthHeader
  const ac = new AbortController()
  let timer
  const newSessionHook = t.mock.method(AcpProcess.prototype, 'newSession', async function (params, listener, timeoutMs) {
    if (capturedMcpUrl === undefined && Array.isArray(params?.mcpServers) && params.mcpServers[0]) {
      capturedMcpUrl = params.mcpServers[0].url
      capturedAuthHeader = params.mcpServers[0].headers?.find((h) => h.name.toLowerCase() === 'authorization')?.value
    }
    return origNewSession.call(this, params, listener, timeoutMs)
  })
  const promptHook = t.mock.method(AcpProcess.prototype, 'prompt', function (sid, blocks) {
    if (oldSid === undefined) {
      oldSid = sid
      capturedProc = this
      capturedTenantKey = runtime.conversations.get('S-ISO-LATE')?.session?.tenantKey
      timer = setTimeout(() => ac.abort(), 30)
    }
    return origPrompt.call(this, sid, blocks)
  })
  // Force unconfirmed cancel / isolation by returning false from closeSession and timing out cancel.
  const closeFalse = t.mock.method(AcpProcess.prototype, 'closeSession', async () => false)
  const cancelNoop = t.mock.method(AcpProcess.prototype, 'cancel', () => {})
  try {
    const res1 = await collect(
      runtime.stream({
        model: 'gemini-4-argon',
        sessionId: 'S-ISO-LATE',
        system: 'Sys.',
        tools: [{ name: 't', description: 'd', parameters: { type: 'object' } }],
        signal: ac.signal,
        messages: [u1],
      }),
    )
    assert.equal(res1.at(-1)?.reason.kind, 'aborted')
  } finally {
    if (timer) clearTimeout(timer)
    newSessionHook.mock.restore()
    promptHook.mock.restore()
    closeFalse.mock.restore()
    cancelNoop.mock.restore()
  }
  assert.ok(oldSid && capturedProc && capturedTenantKey && capturedMcpUrl && capturedAuthHeader)
  assert.equal(runtime.isolatedSids.has(oldSid), true)

  // Gate replacement prompt on S-ISO-LATE and inject actual late session/update + actual HTTP POST on old sid/tenant.
  const replacementStarted = Promise.withResolvers()
  const releaseReplacement = Promise.withResolvers()
  const replaceHook = t.mock.method(AcpProcess.prototype, 'prompt', async function (sid, blocks) {
    if (sid !== oldSid) {
      replacementStarted.resolve()
      await releaseReplacement.promise
    }
    return origPrompt.call(this, sid, blocks)
  })
  let res2
  let postStatus
  try {
    const res2Promise = collect(
      runtime.stream({
        model: 'gemini-4-argon',
        sessionId: 'S-ISO-LATE',
        system: 'Sys.',
        tools: [{ name: 't', description: 'd', parameters: { type: 'object' } }],
        messages: [{ id: 'u2', role: 'user', content: [{ type: 'text', text: 'clean replacement' }] }],
      }),
    )
    await replacementStarted.promise
    // Inject actual late session/update on oldSid while replacement prompt is active.
    capturedProc.onNotification('session/update', {
      sessionId: oldSid,
      update: { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'LATE_STALE_CHUNK' } },
    })
    // Send actual HTTP POST to old tenant endpoint while replacement prompt is active.
    const postRes = await fetch(capturedMcpUrl, {
      method: 'POST',
      headers: { 'content-type': 'application/json', authorization: capturedAuthHeader },
      body: JSON.stringify({
        jsonrpc: '2.0',
        id: 77,
        method: 'tools/call',
        params: { name: 't', arguments: {} },
      }),
    })
    postStatus = postRes.status
    releaseReplacement.resolve()
    res2 = await res2Promise
  } finally {
    releaseReplacement.resolve()
    replaceHook.mock.restore()
  }
  const newSid = runtime.conversations.get('S-ISO-LATE')?.session?.sessionId
  assert.ok(newSid && newSid !== oldSid)

  // Old listener was detached and old tenant forgotten: late chunks and MCP calls are dropped/unauthorized.
  assert.equal(capturedProc.listeners.has(oldSid), false)
  assert.equal(runtime.tenants.has(capturedTenantKey), false)
  assert.equal(postStatus === 401 || postStatus === 403 || postStatus === 404, true, `old tenant POST must be rejected, got ${postStatus}`)
  assert.equal(textFromChunks(res2).includes('LATE_STALE_CHUNK'), false)
  assert.match(textFromChunks(res2), /clean replacement/)
})

test('v0.4 §6: SID-only update between turns isolates session instead of discarding, while config_option_update stays live', async (t) => {
  const logDir = makeTempDir(t, 'pi-agy-between-upd-')
  const logFile = join(logDir, 'prompts.jsonl')
  const { runtime } = makeRuntime(t, { env: { FAKE_AGY_LOG: logFile } })
  const u1 = { id: 'u1', role: 'user', content: [{ type: 'text', text: 'turn 1' }] }
  const c1 = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-BETWEEN-UPD',
      system: 'Sys.',
      messages: [u1],
    }),
  )
  const a1 = makeOwnAssistant('a1', c1)
  const cp1 = captureAnchoredCheckpoint(runtime, 'S-BETWEEN-UPD', 'a1', a1)
  assert.ok(cp1)
  const conv = runtime.conversations.get('S-BETWEEN-UPD')
  const sid1 = conv.session.sessionId
  const proc = conv.session.process

  // config_option_update between turns updates configOptions without isolating.
  proc.onNotification('session/update', {
    sessionId: sid1,
    update: {
      sessionUpdate: 'config_option_update',
      configOptions: [{ id: 'model', currentValue: 'gemini-4-argon', options: [{ value: 'gemini-4-argon', name: 'Argon' }] }],
    },
  })
  assert.equal(runtime.isolatedSids.has(sid1), false)
  assert.equal(conv.session?.sessionId, sid1)

  // Unexpected SID-only agent_message_chunk between turns isolates (proc, sid1) immediately.
  proc.onNotification('session/update', {
    sessionId: sid1,
    update: { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'STRAY_BETWEEN_TURNS' } },
  })
  assert.equal(runtime.isolatedSids.has(sid1), true)
  assert.equal(conv.needsRebuild, true)
  assert.equal(conv.session, undefined)
  assert.equal(proc.listeners.has(sid1), false)
  await new Promise((r) => setTimeout(r, 30))

  // Turn 2 forks from clean cp1 (avoiding full history) onto a new SID rather than reusing polluted sid1.
  stageCheckpoint(runtime, 'S-BETWEEN-UPD', cp1)
  const c2 = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-BETWEEN-UPD',
      system: 'Sys.',
      messages: [u1, a1, { id: 'u2', role: 'user', content: [{ type: 'text', text: 'turn 2' }] }],
    }),
  )
  assert.equal(c2.at(-1)?.reason.kind, 'stop')
  const sid2 = runtime.conversations.get('S-BETWEEN-UPD')?.session?.sessionId
  assert.ok(sid2 && sid2 !== sid1)
  const logLines = readFileSync(logFile, 'utf8').trim().split('\n').map((l) => JSON.parse(l))
  assert.equal(logLines.at(-1).text.includes('<conversation_history>'), false, 'checkpointed prefix should fork rather than replay full history')
})

test('v0.4 §6: parked batch verification checks full results, error bits, and empty text/images on both success and failure', async (t) => {
  const { runtime, home } = makeRuntime(t, { env: { FAKE_AGY_REALISTIC_STEPS: '1' } })
  const tools = [{ name: 'bash', description: 'Run', parameters: { type: 'object' } }]
  const u1 = {
    id: 'u1',
    role: 'user',
    content: [{ type: 'text', text: 'INPLACE_CALL bash {"cmd":"echo"}' }],
  }
  const step1 = await collect(
    runtime.stream({ model: 'gemini-4-argon', sessionId: 'S-BATCH-PROOF', system: 'Sys.', tools, messages: [u1] }),
  )
  const callBlock = step1.find((c) => c.type === 'block-end' && c.block.type === 'tool-call')?.block
  assert.ok(callBlock)
  const conv = runtime.conversations.get('S-BATCH-PROOF')
  const sid = conv.session.sessionId

  // Case 1: Completed turn where Pi says isError=false & text='' while SQLite 132 recorded non-empty result ->
  // verifyControlledTurnEvidence MUST fail on success path too, refusing snapshot advance & clean checkpoint!
  const step2 = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-BATCH-PROOF',
      system: 'Sys.',
      tools,
      messages: [
        u1,
        {
          id: 'a1',
          role: 'assistant',
          source: { kind: 'model', provider: 'antigravity-acp' },
          content: [callBlock],
        },
        {
          id: 'tr1',
          role: 'tool',
          toolCallId: callBlock.id,
          toolName: 'bash',
          isError: false,
          content: [{ type: 'text', text: '' }],
        },
      ],
    }),
  )
  assert.equal(step2.at(-1)?.reason.kind, 'stop')
  assert.equal(conv.liveDirty, true, 'mismatched empty result vs SQLite 132 must mark liveDirty')
  assert.equal(runtime.captureCheckpoint('S-BATCH-PROOF', cleanAnchor(step2, 'a1')), undefined, 'unverified tool batch must never publish clean')

  // Case 2: Matching exact empty text + isError=true against SQLite 132 verifies cleanly.
  const u2 = {
    id: 'u2',
    role: 'user',
    content: [{ type: 'text', text: 'INPLACE_CALL bash {"cmd":"fail"}' }],
  }
  const step3 = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-BATCH-OK',
      system: 'Sys.',
      tools,
      messages: [u2],
    }),
  )
  const call2 = step3.find((c) => c.type === 'block-end' && c.block.type === 'tool-call')?.block
  assert.ok(call2)
  const step4 = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-BATCH-OK',
      system: 'Sys.',
      tools,
      messages: [
        u2,
        {
          id: 'a2',
          role: 'assistant',
          source: { kind: 'model', provider: 'antigravity-acp' },
          content: [call2],
        },
        {
          id: 'tr2',
          role: 'tool',
          toolCallId: call2.id,
          toolName: 'bash',
          isError: true,
          content: [{ type: 'text', text: 'err-text' }],
        },
      ],
    }),
  )
  assert.equal(step4.at(-1)?.reason.kind, 'stop')
  assert.equal(runtime.conversations.get('S-BATCH-OK').liveDirty, false)
  assert.ok(runtime.captureCheckpoint('S-BATCH-OK', cleanAnchor(step4, 'a2')))
  void sid
  void home
})

test('v0.4 §6: delayed ACP completion/failure before parked delivery handles delivered vs missing results and unselectable effort', async (t) => {
  const { runtime } = makeRuntime(t)
  const tools = [{ name: 'bash', description: 'Run', parameters: { type: 'object' } }]

  // 1. Fixed-effort model (gpt-oss-120b-medium, !supportsEffortSelection): requesting different reasoningEffort
  //    MUST NOT spuriously invalidate parked handoff and re-run tools.
  const uFixed = {
    id: 'uf',
    role: 'user',
    content: [{ type: 'text', text: 'INPLACE_CALL bash {"cmd":"fixed"}' }],
  }
  const fixed1 = await collect(
    runtime.stream({
      model: 'gpt-oss-120b-medium',
      reasoningEffort: 'low',
      sessionId: 'S-FIXED-EFFORT',
      system: 'Sys.',
      tools,
      messages: [uFixed],
    }),
  )
  const fixedCall = fixed1.find((c) => c.type === 'block-end' && c.block.type === 'tool-call')?.block
  assert.ok(fixedCall)
  const fixedSid = runtime.conversations.get('S-FIXED-EFFORT').session.sessionId
  const fixed2 = await collect(
    runtime.stream({
      model: 'gpt-oss-120b-medium',
      reasoningEffort: 'xhigh',
      sessionId: 'S-FIXED-EFFORT',
      system: 'Sys.',
      tools,
      messages: [
        uFixed,
        { id: 'af', role: 'assistant', source: { kind: 'model', provider: 'antigravity-acp' }, content: [fixedCall] },
        { id: 'trf', role: 'tool', toolCallId: fixedCall.id, toolName: 'bash', content: [{ type: 'text', text: 'FIXED_OK' }] },
      ],
    }),
  )
  assert.equal(fixed2.at(-1)?.reason.kind, 'stop')
  assert.equal(runtime.conversations.get('S-FIXED-EFFORT').session.sessionId, fixedSid)

  // 2. Delayed failure BEFORE Pi delivers results:
  //    (a) When Pi delivers results -> surfaces transient error once, next retry replays without re-running tools.
  const uDel = {
    id: 'ud',
    role: 'user',
    content: [{ type: 'text', text: 'CALL bash {"cmd":"del"}' }],
  }
  const del1 = await collect(
    runtime.stream({ model: 'gemini-4-argon', sessionId: 'S-DELAYED-WITH-RES', system: 'Sys.', tools, messages: [uDel] }),
  )
  const delCall = del1.find((c) => c.type === 'block-end' && c.block.type === 'tool-call')?.block
  assert.ok(delCall)
  const convDel = runtime.conversations.get('S-DELAYED-WITH-RES')
  convDel.parkedHandoff.delayedFailure = new LlmError('delayed 503', 'SERVER', {
    kind: 'server_unavailable',
    disposition: 'transient',
  })
  await assert.rejects(
    () =>
      collect(
        runtime.stream({
          model: 'gemini-4-argon',
          sessionId: 'S-DELAYED-WITH-RES',
          system: 'Sys.',
          tools,
          messages: [
            uDel,
            { id: 'ad', role: 'assistant', source: { kind: 'model', provider: 'antigravity-acp' }, content: [delCall] },
            { id: 'trd', role: 'tool', toolCallId: delCall.id, toolName: 'bash', content: [{ type: 'text', text: 'DEL_OK' }] },
          ],
        }),
      ),
    /delayed 503/,
  )
  // (b) When Pi has NO tool results -> halts permanently so auto-retry does not guess side effects.
  const del2 = await collect(
    runtime.stream({ model: 'gemini-4-argon', sessionId: 'S-DELAYED-NO-RES', system: 'Sys.', tools, messages: [uDel] }),
  )
  assert.ok(del2.some((c) => c.type === 'block-end'))
  const convNoRes = runtime.conversations.get('S-DELAYED-NO-RES')
  convNoRes.parkedHandoff.delayedFailure = new LlmError('delayed EOF', 'TRANSPORT', {
    kind: 'network_error',
    disposition: 'transient',
  })
  await assert.rejects(
    () =>
      collect(
        runtime.stream({
          model: 'gemini-4-argon',
          sessionId: 'S-DELAYED-NO-RES',
          system: 'Sys.',
          tools,
          messages: [uDel],
        }),
      ),
    (err) => err?.disposition === 'permanent',
  )
})

test('v0.4 §6: maxLiveSessions=1 blocks preemption while session A closeSession is in-flight, and epoch change cancels stale plan', async (t) => {
  const { runtime } = makeRuntime(t, { config: { maxLiveSessions: 1 } })
  await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-SLOT-A',
      system: 'Sys.',
      messages: [{ id: 'u1', role: 'user', content: [{ type: 'text', text: 'slot A' }] }],
    }),
  )
  const gate = Promise.withResolvers()
  const origClose = AcpProcess.prototype.closeSession
  const slowClose = t.mock.method(AcpProcess.prototype, 'closeSession', async function (sid) {
    if (sid) await gate.promise
    return origClose.call(this, sid)
  })
  try {
    // Begin resetting/closing A while B concurrently attempts to acquire capacity.
    const closePromise = runtime.resetConversation('S-SLOT-A')
    await new Promise((r) => setTimeout(r, 20))
    await assert.rejects(
      () =>
        collect(
          runtime.stream({
            model: 'gemini-4-argon',
            sessionId: 'S-SLOT-B',
            system: 'Sys.',
            messages: [{ id: 'u1', role: 'user', content: [{ type: 'text', text: 'slot B' }] }],
          }),
        ),
      (err) => err?.code === 'RATE_LIMIT',
    )
    gate.resolve()
    await closePromise
  } finally {
    gate.resolve()
    slowClose.mock.restore()
  }

  // Epoch change (tree switch / syncBranchState leaf change) mid-open aborts stale plan cleanly.
  const origEnsure = runtime.ensureProcess.bind(runtime)
  const ensureHook = t.mock.method(runtime, 'ensureProcess', async () => {
    const proc = await origEnsure()
    runtime.syncBranchState('S-EPOCH', {
      sessionId: 'S-EPOCH',
      leafId: 'leaf-1',
      branchEntryIds: ['leaf-1'],
      committedToolCallIds: new Set(),
      completedToolCallIds: new Set(),
      pendingToolCallIds: new Set(),
      projectedToolCallIds: new Set(),
      projectedToolResultIds: new Set(),
      candidates: [],
    })
    runtime.syncBranchState('S-EPOCH', {
      sessionId: 'S-EPOCH',
      leafId: 'leaf-2',
      branchEntryIds: ['leaf-2'],
      committedToolCallIds: new Set(),
      completedToolCallIds: new Set(),
      pendingToolCallIds: new Set(),
      projectedToolCallIds: new Set(),
      projectedToolResultIds: new Set(),
      candidates: [],
    })
    return proc
  })
  try {
    await assert.rejects(
      () =>
        collect(
          runtime.stream({
            model: 'gemini-4-argon',
            sessionId: 'S-EPOCH',
            system: 'Sys.',
            messages: [{ id: 'u1', role: 'user', content: [{ type: 'text', text: 'stale plan' }] }],
          }),
        ),
      (err) => err?.code === 'ABORTED',
    )
  } finally {
    ensureHook.mock.restore()
  }
})

test('wireMessageKey rejects unchanged-id content edits on live snapshot reuse', async (t) => {
  const logDir = makeTempDir(t, 'pi-agy-s6-wire-')
  const logFile = join(logDir, 'prompts.jsonl')
  const { runtime } = makeRuntime(t, { env: { FAKE_AGY_LOG: logFile, FAKE_AGY_REALISTIC_STEPS: '1' } })

  // Unchanged message.id with edited content MUST NOT match live snapshot (triggers rebuild).
  const u1 = { id: 'same-id', role: 'user', content: [{ type: 'text', text: 'original text' }] }
  const c1 = await collect(
    runtime.stream({ model: 'gemini-4-argon', sessionId: 'S-EDIT-ID', system: 'Sys.', messages: [u1] }),
  )
  const sid1 = runtime.conversations.get('S-EDIT-ID').session.sessionId
  const a1 = makeOwnAssistant('a1', c1)
  await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-EDIT-ID',
      system: 'Sys.',
      messages: [
        { id: 'same-id', role: 'user', content: [{ type: 'text', text: 'EDITED text behind same id' }] },
        a1,
        { id: 'u2', role: 'user', content: [{ type: 'text', text: 'follow' }] },
      ],
    }),
  )
  assert.notEqual(runtime.conversations.get('S-EDIT-ID').session.sessionId, sid1)
  const logLines = readFileSync(logFile, 'utf8').trim().split('\n').map((l) => JSON.parse(l))
  assert.match(logLines.at(-1).text, /EDITED text behind same id/)
})

test('settleSegment ranks malformed_tool_call above transport and 503/429 wrappers while preserving stronger auth/quota', () => {
  const baseObs = {
    aborted: false,
    dbPathKind: 'ok',
    hasPendingToolBatch: false,
    segmentHasSubstantiveText: false,
    segmentHasBannerText: false,
    segmentHasThinking: true,
    segmentHasToolCall: false,
    stepHasSubstantiveText: false,
    stepHasToolCall: false,
    continuations: 0,
    maxContinuations: 2,
    outOfOrderObserved: false,
  }

  const malformedError = {
    kind: 'malformed_tool_call',
    code: 'PROVIDER_ERROR',
    disposition: 'transient',
    message: 'Antigravity provider stopped with: malformed_response (malformed tool call)',
  }

  // SQLite 15/14 malformed_tool_call beats RPC network_error/503 wrappers and never produces clean checkpoint.
  for (const wrapperErr of [
    new LlmError('stream closed', 'TRANSPORT', {
      kind: 'stream_incomplete',
      disposition: 'transient',
    }),
    new LlmError('HTTP 503', 'SERVER', {
      kind: 'server_unavailable',
      disposition: 'transient',
    }),
  ]) {
    const out = settleSegment({
      ...baseObs,
      rpcError: wrapperErr,
      turnData: {
        stamp: 'mal-1',
        segmentState: 'error',
        reachedModel: true,
        hiddenError: malformedError,
      },
    })
    assert.equal(out.kind, 'error')
    assert.equal(out.error?.kind, 'malformed_tool_call')
    assert.equal(out.error?.code, 'PROVIDER_ERROR')
    assert.equal(out.error?.disposition, 'transient')
    assert.equal(out.canBecomeCleanCheckpoint, false)
  }

  // Stronger real quota/auth beats malformed_tool_call.
  const quotaOut = settleSegment({
    ...baseObs,
    rpcError: new LlmError('quota exceeded', 'QUOTA', {
      kind: 'quota',
      disposition: 'permanent',
    }),
    turnData: {
      stamp: 'mal-2',
      segmentState: 'error',
      reachedModel: true,
      hiddenError: malformedError,
    },
  })
  assert.equal(quotaOut.kind, 'error')
  assert.equal(quotaOut.error?.kind, 'quota')
  assert.equal(quotaOut.error?.code, 'QUOTA')
})

test('settleSegment normalizes SQLite 17 404 to transient_not_found only with same-segment model reach evidence', () => {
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
  const sql404No15 = {
    stamp: 'sql-404',
    segmentState: 'error',
    reachedModel: false,
    hiddenError: {
      kind: 'model_not_found',
      code: 'UNKNOWN_MODEL',
      disposition: 'permanent',
      message: 'Antigravity model is unavailable (404 NOT_FOUND)',
    },
  }
  const rpcTransient404 = new LlmError(
    'Antigravity upstream stream returned 404 after reaching the model',
    'SERVER',
    { kind: 'transient_not_found', disposition: 'transient' },
  )

  // 1. Same-segment thinking/chunk/tool evidence normalizes SQLite 17 404 alone AND combined with RPC 404.
  for (const reachPatch of [
    { segmentHasThinking: true },
    { segmentHasSubstantiveText: true },
    { segmentHasToolCall: true },
  ]) {
    const alone = settleSegment({
      ...baseObs,
      ...reachPatch,
      turnData: sql404No15,
    })
    assert.equal(alone.kind, 'error')
    assert.equal(alone.reachedModel, true)
    assert.equal(alone.error?.kind, 'transient_not_found')
    assert.equal(alone.error?.code, 'SERVER')
    assert.equal(alone.error?.disposition, 'transient')

    const combined = settleSegment({
      ...baseObs,
      ...reachPatch,
      rpcError: rpcTransient404,
      turnData: sql404No15,
    })
    assert.equal(combined.kind, 'error')
    assert.equal(combined.reachedModel, true)
    assert.equal(combined.error?.kind, 'transient_not_found')
    assert.equal(combined.error?.code, 'SERVER')
    assert.equal(combined.error?.disposition, 'transient')
  }

  // 2. Absent same-segment model reach evidence (even with prior-segment step output) retains permanent model_not_found.
  const absent = settleSegment({
    ...baseObs,
    stepHasSubstantiveText: true,
    turnData: sql404No15,
  })
  assert.equal(absent.kind, 'error')
  assert.equal(absent.reachedModel, false)
  assert.equal(absent.error?.kind, 'model_not_found')
  assert.equal(absent.error?.code, 'UNKNOWN_MODEL')
  assert.equal(absent.error?.disposition, 'permanent')
})

test('CP3b #177: splitSystem error never leaks activeStreams and reused SID restricts transparent reopen to stale_session only', async (t) => {
  const { runtime } = makeRuntime(t)
  await assert.rejects(
    () =>
      collect(
        runtime.stream({
          model: 'gemini-4-argon',
          sessionId: 'S-SPLIT-LEAK',
          messages: [
            {
              role: 'system',
              content: [{ type: 'image', data: 'QUJD', mimeType: 'image/png' }],
            },
            { id: 'u1', role: 'user', content: [{ type: 'text', text: 'hi' }] },
          ],
        }),
      ),
    (err) => err?.code === 'INVALID_REQUEST' && err?.kind === 'invalid_image',
  )
  assert.equal(runtime.activeStreams, 0, 'splitSystem failure must not leak activeStreams')

  // Turn 1 succeeds; Turn 2 reuses live delta session and hits remote cancel / prompt error / EOF without 2nd prompt.
  const u1 = { id: 'u1', role: 'user', content: [{ type: 'text', text: 'turn 1' }] }
  const c1 = await collect(
    runtime.stream({ model: 'gemini-4-argon', sessionId: 'S-NO-RETRY', system: 'Sys.', messages: [u1] }),
  )
  const a1 = makeOwnAssistant('a1', c1)

  for (const [tag, directive, code] of [
    ['remote-cancel', 'STOP cancelled', 'TRANSPORT'],
    ['prompt-err', 'PROMPT_ERR', 'PROVIDER_ERROR'],
    ['eof-step17', 'STEP 17 unexpected EOF\nSTOP end_turn', 'TRANSPORT'],
  ]) {
    const promptSpy = t.mock.method(AcpProcess.prototype, 'prompt')
    try {
      await assert.rejects(
        () =>
          collect(
            runtime.stream({
              model: 'gemini-4-argon',
              sessionId: 'S-NO-RETRY',
              system: 'Sys.',
              messages: [u1, a1, { id: `u-${tag}`, role: 'user', content: [{ type: 'text', text: directive }] }],
            }),
          ),
        (err) => err?.code === code,
      )
      assert.equal(promptSpy.mock.callCount(), 1, `${tag} must never send automatic 2nd model request`)
    } finally {
      promptSpy.mock.restore()
    }
    // Recover via clean follow-up before next case so usedDeltaSession stays exercised.
    await collect(
      runtime.stream({
        model: 'gemini-4-argon',
        sessionId: 'S-NO-RETRY',
        system: 'Sys.',
        messages: [u1, a1, { id: `u-ok-${tag}`, role: 'user', content: [{ type: 'text', text: `ok ${tag}` }] }],
      }),
    )
  }
})

test('CP3b #175: dedup preserves trajectory variants, keeps empty knownTools {}, rejects unprovable v1, and rechecks DB after resume/fork', async (t) => {
  const logDir = makeTempDir(t, 'pi-agy-cp3b-175-')
  const logFile = join(logDir, 'prompts.jsonl')
  const { runtime, home } = makeRuntime(t, { env: { FAKE_AGY_LOG: logFile } })
  const toolA = {
    name: 'read_file',
    description: 'Read a file.',
    parameters: { type: 'object', properties: { path: { type: 'string' } } },
  }

  // 1. Preserve empty knownTools: {} across checkpoint restore so re-enabling toolA emits delta.
  const u1 = { id: 'u1', role: 'user', content: [{ type: 'text', text: 't1 with tool' }] }
  const c1 = await collect(
    runtime.stream({ model: 'gemini-4-argon', sessionId: 'S-EMPTY-KT', system: 'Sys.', tools: [toolA], messages: [u1] }),
  )
  const a1 = makeOwnAssistant('a1', c1)
  const u2 = { id: 'u2', role: 'user', content: [{ type: 'text', text: 't2 disable all tools' }] }
  const c2 = await collect(
    runtime.stream({ model: 'gemini-4-argon', sessionId: 'S-EMPTY-KT', system: 'Sys.', tools: [], messages: [u1, a1, u2] }),
  )
  const a2 = makeOwnAssistant('a2', c2)
  const cpEmptyTools = captureAnchoredCheckpoint(runtime, 'S-EMPTY-KT', 'a2', a2)
  assert.ok(cpEmptyTools)
  assert.deepEqual(cpEmptyTools.knownTools, {})

  await runtime.resetConversation('S-EMPTY-KT', { preserveArtifacts: true })
  stageCheckpoint(runtime, 'S-EMPTY-KT', cpEmptyTools)
  await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-EMPTY-KT',
      system: 'Sys.',
      tools: [toolA],
      messages: [u1, a1, u2, a2, { id: 'u3', role: 'user', content: [{ type: 'text', text: 't3 restore tool' }] }],
    }),
  )
  const logAfterRestore = readFileSync(logFile, 'utf8').trim().split('\n').map((l) => JSON.parse(l)).at(-1)
  assert.equal(logAfterRestore.text.includes('<conversation_history>'), false)
  assert.match(logAfterRestore.text, /<harness_tool_update>[\s\S]*tool restored: read_file/)

  // 2. addPersistedCandidate dedup preserves distinct trajectoryDigest variants at same cursor/anchor.
  const badDigestVariant = {
    ...cpEmptyTools,
    trajectoryDigest: `sha256:v1:${'0'.repeat(64)}`,
  }
  await runtime.resetConversation('S-EMPTY-KT', { preserveArtifacts: true })
  stageCheckpoints(runtime, 'S-EMPTY-KT', [badDigestVariant, cpEmptyTools])
  const forkSpy = t.mock.method(AcpProcess.prototype, 'forkSession')
  try {
    await collect(
      runtime.stream({
        model: 'gemini-4-argon',
        sessionId: 'S-EMPTY-KT',
        system: 'Sys.',
        tools: [],
        messages: [u1, a1, u2, a2, { id: 'u3b', role: 'user', content: [{ type: 'text', text: 't3b variant' }] }],
      }),
    )
    assert.equal(forkSpy.mock.callCount(), 1, 'valid trajectory variant must survive dedup behind invalid variant')
  } finally {
    forkSpy.mock.restore()
  }

  // 3. Post-open DB cursor mismatch after resumeSession rejects recovery and avoids installing stale snapshot.
  const uRes = { id: 'ures1', role: 'user', content: [{ type: 'text', text: 'dormant ok' }] }
  const cRes = await collect(
    runtime.stream({ model: 'gemini-4-argon', sessionId: 'S-POST-OPEN', system: 'Sys.', messages: [uRes] }),
  )
  const aRes = makeOwnAssistant('ares1', cRes)
  const convRes = runtime.conversations.get('S-POST-OPEN')
  const resSid = convRes.session.sessionId
  await runtime.parkOrCloseIdleSession(convRes)
  const origResume = AcpProcess.prototype.resumeSession
  let mutatedOnce = false
  const resumeMutate = t.mock.method(AcpProcess.prototype, 'resumeSession', async function (params, listener, timeout) {
    const out = await origResume.call(this, params, listener, timeout)
    if (!mutatedOnce && params.sessionId === resSid) {
      mutatedOnce = true
      const db = new DatabaseSync(join(home, 'agy', 'conversations', `${resSid}.db`))
      try {
        db.prepare('INSERT INTO steps (idx, step_type, status, has_subtrajectory, step_payload) VALUES (99, 15, 3, 0, ?)').run(Buffer.alloc(0))
      } finally {
        db.close()
      }
    }
    return out
  })
  try {
    await collect(
      runtime.stream({
        model: 'gemini-4-argon',
        sessionId: 'S-POST-OPEN',
        system: 'Sys.',
        messages: [uRes, aRes, { id: 'ures2', role: 'user', content: [{ type: 'text', text: 'post open check' }] }],
      }),
    )
    assert.notEqual(runtime.conversations.get('S-POST-OPEN')?.session?.sessionId, resSid)
  } finally {
    resumeMutate.mock.restore()
  }

  // 5. Invalid -1 checkpoint / nonempty -1 candidate is denied.
  const badNegCp = { ...cpEmptyTools, lastStepIdx: -1, trajectoryDigest: undefined, anchorEntryId: undefined }
  assert.equal(parseSessionCheckpoint(badNegCp), undefined)
  await runtime.resetConversation('S-EMPTY-KT', { preserveArtifacts: true })
  stageCheckpoint(runtime, 'S-EMPTY-KT', badNegCp)
  const forkNegSpy = t.mock.method(AcpProcess.prototype, 'forkSession')
  try {
    await collect(
      runtime.stream({
        model: 'gemini-4-argon',
        sessionId: 'S-EMPTY-KT',
        system: 'Sys.',
        tools: [],
        messages: [u1, a1, u2, a2, { id: 'u3c', role: 'user', content: [{ type: 'text', text: 't3c neg' }] }],
      }),
    )
    assert.equal(forkNegSpy.mock.callCount(), 0)
  } finally {
    forkNegSpy.mock.restore()
  }

  // 6. Early live_fast preference covers full prefix without calling branch checkpoint sidecar/DB checks.
  const uFast1 = { id: 'uf1', role: 'user', content: [{ type: 'text', text: 'fast 1' }] }
  const cFast1 = await collect(
    runtime.stream({ model: 'gemini-4-argon', sessionId: 'S-FAST-EARLY', system: 'Sys.', messages: [uFast1] }),
  )
  const aFast1 = makeOwnAssistant('af1', cFast1)
  const cpFast1 = captureAnchoredCheckpoint(runtime, 'S-FAST-EARLY', 'af1', aFast1)
  assert.ok(cpFast1)
  stageCheckpoint(runtime, 'S-FAST-EARLY', cpFast1)
  const sidecarOpenSpy = t.mock.method(AcpProcess.prototype, 'forkSession')
  try {
    await collect(
      runtime.stream({
        model: 'gemini-4-argon',
        sessionId: 'S-FAST-EARLY',
        system: 'Sys.',
        messages: [uFast1, aFast1, { id: 'uf2', role: 'user', content: [{ type: 'text', text: 'fast 2' }] }],
      }),
    )
    assert.equal(sidecarOpenSpy.mock.callCount(), 0)
    const fastLog = readFileSync(logFile, 'utf8').trim().split('\n').map((l) => JSON.parse(l)).at(-1)
    assert.equal(fastLog.text.includes('<conversation_history>'), false)
  } finally {
    sidecarOpenSpy.mock.restore()
  }
})

test('CP3b #179 & #213: binds payload/pendingAnswer at capture, rejects bogus DB 15, keeps dormant on abort, guards live_fast, retains multi-turn clean_checkpoint', async (t) => {
  const logDir = makeTempDir(t, 'pi-agy-cp3b-179-')
  const logFile = join(logDir, 'prompts.jsonl')
  const { runtime, home } = makeRuntime(t, { env: { FAKE_AGY_LOG: logFile } })

  // 1. Capture rejects when anchorText differs from published pendingAnswer or contains an image.
  const u1 = { id: 'u1', role: 'user', content: [{ type: 'text', text: 'sent U1' }] }
  const c1 = await collect(
    runtime.stream({ model: 'gemini-4-argon', sessionId: 'S-BIND', system: 'Sys.', messages: [u1] }),
  )
  const a1 = makeOwnAssistant('a1', c1)
  assert.equal(
    captureAnchoredCheckpoint(runtime, 'S-BIND', 'a1', {
      ...a1,
      content: [{ type: 'text', text: 'DIFFERENT ANSWER' }],
    }),
    undefined,
    'captureCheckpoint must reject differing answer text',
  )
  const validCp1 = captureAnchoredCheckpoint(runtime, 'S-BIND', 'a1', a1)
  assert.ok(validCp1)

  // 2. Anchored pendingAnswer is NOT bypassed when payload hook edits adj while anchorEntryId stays in branchState.
  stageCheckpoint(runtime, 'S-BIND', validCp1)
  const sidBind = runtime.conversations.get('S-BIND').session.sessionId
  await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-BIND',
      system: 'Sys.',
      messages: [
        u1,
        { ...a1, content: [{ type: 'text', text: 'ONPAYLOAD EDITED ANSWER' }] },
        { id: 'u2', role: 'user', content: [{ type: 'text', text: 'next' }] },
      ],
    }),
  )
  const bindPromptText = readFileSync(logFile, 'utf8').trim().split('\n').map((l) => JSON.parse(l)).at(-1).text
  assert.notEqual(
    runtime.conversations.get('S-BIND').session.sessionId,
    sidBind,
    'anchored pendingAnswer edited by payload hook must not reuse live_fast',
  )
  assert.ok(bindPromptText.includes('ONPAYLOAD EDITED ANSWER'), 'edited adjacent answer must survive in ACP prompt')
  assert.ok(bindPromptText.includes('next'))

  // 3. Completion with differing DB step 15 refuses to advance snapshot or emit clean checkpoint.
  const cBogus = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-BOGUS-15',
      system: 'Sys.',
      messages: [{ id: 'ub1', role: 'user', content: [{ type: 'text', text: 'SAY real-output\nSTEP 15 bogus-db-answer\nSTOP end_turn' }] }],
    }),
  )
  assert.equal(cBogus.at(-1)?.reason.kind, 'stop')
  assert.equal(runtime.conversations.get('S-BOGUS-15').liveDirty, true)
  assert.equal(runtime.captureCheckpoint('S-BOGUS-15', cleanAnchor(cBogus, 'ab1')), undefined)

  // 4. Multi-turn in-memory clean_checkpoint retains trajectoryDigest and recovers after parked tool cancel.
  const tools = [{ name: 'bash', description: 'Run', parameters: { type: 'object' } }]
  const um1 = { id: 'um1', role: 'user', content: [{ type: 'text', text: 'multi t1' }] }
  const cm1 = await collect(
    runtime.stream({ model: 'gemini-4-argon', sessionId: 'S-MULTI-CLEAN', system: 'Sys.', tools, messages: [um1] }),
  )
  const am1 = makeOwnAssistant('am1', cm1)
  const um2 = { id: 'um2', role: 'user', content: [{ type: 'text', text: 'multi t2' }] }
  const cm2 = await collect(
    runtime.stream({ model: 'gemini-4-argon', sessionId: 'S-MULTI-CLEAN', system: 'Sys.', tools, messages: [um1, am1, um2] }),
  )
  const am2 = makeOwnAssistant('am2', cm2)
  const convMulti = runtime.conversations.get('S-MULTI-CLEAN')
  assert.ok(convMulti.lastCleanSnapshot?.trajectoryDigest)
  const um3 = { id: 'um3', role: 'user', content: [{ type: 'text', text: 'INPLACE_CALL bash {"cmd":"x"}' }] }
  const cm3 = await collect(
    runtime.stream({ model: 'gemini-4-argon', sessionId: 'S-MULTI-CLEAN', system: 'Sys.', tools, messages: [um1, am1, um2, am2, um3] }),
  )
  const toolBlock3 = cm3.find((c) => c.type === 'block-end' && c.block.type === 'tool-call')?.block
  assert.ok(toolBlock3)
  await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-MULTI-CLEAN',
      system: 'Sys.',
      tools,
      messages: [
        um1,
        am1,
        um2,
        am2,
        um3,
        { id: 'am3', role: 'assistant', source: { kind: 'model', provider: 'antigravity-acp' }, content: [toolBlock3] },
        { id: 'tr3', role: 'tool', toolCallId: toolBlock3.id, toolName: 'bash', isError: true, content: [{ type: 'text', text: 'cancelled' }] },
        { id: 'um4', role: 'user', content: [{ type: 'text', text: 'retry after multi clean' }] },
      ],
    }),
  )
  // Turn 4 succeeds via parked tool delivery or clean_checkpoint fork without <conversation_history>.
  const lastMultiLog = readFileSync(logFile, 'utf8').trim().split('\n').map((l) => JSON.parse(l)).at(-1)
  assert.equal(lastMultiLog.text.includes('<conversation_history>'), false)

  // 5. Dormant resume aborted mid-plan retains resumableSessions entry and DB for next resume.
  const ud1 = { id: 'ud1', role: 'user', content: [{ type: 'text', text: 'dormant persist' }] }
  const cd1 = await collect(
    runtime.stream({ model: 'gemini-4-argon', sessionId: 'S-DORMANT-KEEP', system: 'Sys.', messages: [ud1] }),
  )
  const ad1 = makeOwnAssistant('ad1', cd1)
  const convD = runtime.conversations.get('S-DORMANT-KEEP')
  const dSid = convD.session.sessionId
  await runtime.parkOrCloseIdleSession(convD)
  const ac = new AbortController()
  const ensureHook = t.mock.method(runtime, 'ensureCapacity', async () => {
    ac.abort()
  })
  try {
    const abortedRes = await collect(
      runtime.stream({
        model: 'gemini-4-argon',
        sessionId: 'S-DORMANT-KEEP',
        system: 'Sys.',
        signal: ac.signal,
        messages: [ud1, ad1, { id: 'ud2', role: 'user', content: [{ type: 'text', text: 'aborted' }] }],
      }),
    )
    assert.equal(abortedRes.at(-1)?.reason.kind, 'aborted')
  } finally {
    ensureHook.mock.restore()
  }
  assert.equal(runtime.resumableSessions.has('S-DORMANT-KEEP'), true, 'abort must not delete dormant_resume entry')
  assert.equal(existsSync(join(home, 'agy', 'conversations', `${dSid}.db`)), true)
  await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-DORMANT-KEEP',
      system: 'Sys.',
      messages: [ud1, ad1, { id: 'ud2b', role: 'user', content: [{ type: 'text', text: 'resumed ok' }] }],
    }),
  )
  assert.equal(runtime.conversations.get('S-DORMANT-KEEP').session.sessionId, dSid)

  // 6. Longer failing branch candidate clearing conv.session must not crash subsequent live_fast candidate.
  const ul1 = { id: 'ul1', role: 'user', content: [{ type: 'text', text: 'live base' }] }
  const cl1 = await collect(
    runtime.stream({ model: 'gemini-4-argon', sessionId: 'S-LIVE-GUARD', system: 'Sys.', messages: [ul1] }),
  )
  const al1 = makeOwnAssistant('al1', cl1)
  const ul2 = { id: 'ul2', role: 'user', content: [{ type: 'text', text: 'longer turn' }] }
  const cl2 = await collect(
    runtime.stream({ model: 'gemini-4-argon', sessionId: 'S-LIVE-GUARD', system: 'Sys.', messages: [ul1, al1, ul2] }),
  )
  const al2 = makeOwnAssistant('al2', cl2)
  const cpLonger = captureAnchoredCheckpoint(runtime, 'S-LIVE-GUARD', 'al2', al2)
  assert.ok(cpLonger)
  // Rewind conv.snapshot back to Turn 1 while staging longer Turn 2 checkpoint whose DB is forged/corrupted at fork.
  await runtime.resetConversation('S-LIVE-GUARD', { preserveArtifacts: true })
  await collect(
    runtime.stream({ model: 'gemini-4-argon', sessionId: 'S-LIVE-GUARD', system: 'Sys.', messages: [ul1] }),
  )
  const liveSidGuard = runtime.conversations.get('S-LIVE-GUARD').session.sessionId
  const failingLongerCp = { ...cpLonger, acpSessionId: liveSidGuard }
  stageCheckpoint(runtime, 'S-LIVE-GUARD', failingLongerCp)
  const forkFail = t.mock.method(AcpProcess.prototype, 'forkSession', async () => {
    throw new JsonRpcRemoteError('session/fork', { code: -32603, message: 'fork failed SECRET_TOKEN_XYZ' })
  })
  try {
    const resGuard = await collect(
      runtime.stream({
        model: 'gemini-4-argon',
        sessionId: 'S-LIVE-GUARD',
        system: 'Sys.',
        messages: [ul1, al1, ul2, al2, { id: 'ul3', role: 'user', content: [{ type: 'text', text: 'should not crash' }] }],
      }),
    )
    assert.equal(resGuard.at(-1)?.reason.kind, 'stop')
  } finally {
    forkFail.mock.restore()
  }
})

test('CP3b #185, #183, #239: retained same-provider partial allows capture & rematch, incremental digest matches full, and logs sanitize errors', async (t) => {
  const logDir = makeTempDir(t, 'pi-agy-cp3b-185-')
  const logFile = join(logDir, 'prompts.jsonl')
  const warnLogs = []
  const { runtime, home } = makeRuntime(t, {
    env: { FAKE_AGY_LOG: logFile },
    log: { info: () => {}, warn: (msg) => warnLogs.push(msg) },
  })

  // 1. Turn 1 succeeds; Turn 2 fails -> Pi retains same-provider partial a2Partial (strict, stopReason='error').
  const u1 = { id: 'u1', role: 'user', content: [{ type: 'text', text: 't1 clean' }] }
  const c1 = await collect(
    runtime.stream({ model: 'gemini-4-argon', sessionId: 'S-SAME-PARTIAL', system: 'Sys.', messages: [u1] }),
  )
  const sid1 = runtime.conversations.get('S-SAME-PARTIAL').session.sessionId
  const a1 = makeOwnAssistant('a1', c1)
  const cp1 = captureAnchoredCheckpoint(runtime, 'S-SAME-PARTIAL', 'a1', a1)
  assert.ok(cp1)
  stageCheckpoint(runtime, 'S-SAME-PARTIAL', cp1)

  await assert.rejects(
    () =>
      collect(
        runtime.stream({
          model: 'gemini-4-argon',
          sessionId: 'S-SAME-PARTIAL',
          system: 'Sys.',
          messages: [
            u1,
            a1,
            {
              id: 'u2',
              role: 'user',
              content: [{ type: 'text', text: 'SAY half\nSTEP 15 partial-t2\nSTEP 17 unexpected EOF\nSTOP end_turn' }],
            },
          ],
        }),
      ),
    (err) => err?.code === 'TRANSPORT',
  )

  const u2Clean = { id: 'u2', role: 'user', content: [{ type: 'text', text: 't2 retried' }] }
  const a2Partial = {
    id: 'a2-same-partial',
    role: 'assistant',
    source: { kind: 'model', provider: 'antigravity-acp', model: 'gemini-4-argon' },
    content: [{ type: 'text', text: 'half' }],
  }
  const u3 = { id: 'u3', role: 'user', content: [{ type: 'text', text: 't3 clean' }] }
  const c3 = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-SAME-PARTIAL',
      system: 'Sys.',
      messages: [u1, a1, u2Clean, a2Partial, u3],
    }),
  )
  assert.equal(c3.at(-1)?.reason.kind, 'stop')
  const sid3 = runtime.conversations.get('S-SAME-PARTIAL').session.sessionId
  assert.notEqual(sid3, sid1, 'published checkpoint source sid1 must be forked rather than truncated in-place')
  const a3 = makeOwnAssistant('a3', c3)

  // Branch evidence anchors clean stop assistant a3 after retained same-provider partial a2Partial.
  const prefixMsgs = [u1, a1, u2Clean, a2Partial, u3]
  runtime.syncBranchState('S-SAME-PARTIAL', {
    sessionId: 'S-SAME-PARTIAL',
    leafId: 'a3',
    branchEntryIds: ['u1', 'a1', 'u2', 'a2-same-partial', 'u3', 'a3'],
    committedToolCallIds: new Set(),
    completedToolCallIds: new Set(),
    pendingToolCallIds: new Set(),
    projectedToolCallIds: new Set(),
    projectedToolResultIds: new Set(),
    candidates: [cp1],
  })
  const cp3 = runtime.captureCheckpoint('S-SAME-PARTIAL', {
    anchorEntryId: 'a3',
    leafId: 'a3',
    answerText: a3.content[0].text,
    answerHasImage: false,
  })
  assert.ok(cp3, 'clean turn after retained same-provider partial must capture checkpoint')
  runtime.confirmCheckpointPublished('S-SAME-PARTIAL', cp3)

  // Turn 4 reuses live session sid3 without rebuild, and incremental trajectoryDigest matches full digest.
  const c4 = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-SAME-PARTIAL',
      system: 'Sys.',
      messages: [...prefixMsgs, a3, { id: 'u4', role: 'user', content: [{ type: 'text', text: 't4 live' }] }],
    }),
  )
  assert.equal(c4.at(-1)?.reason.kind, 'stop')
  const conv = runtime.conversations.get('S-SAME-PARTIAL')
  assert.equal(conv.session.sessionId, sid3)
  const fullTraj = computeSessionTrajectoryDigests(home, sid3, [conv.snapshot.cursors])[0]
  assert.equal(fullTraj.ok, true)
  assert.equal(conv.snapshot.trajectoryDigest, fullTraj.proof.digest)
  const logsAfterT4 = readFileSync(logFile, 'utf8').trim().split('\n').map((l) => JSON.parse(l))
  assert.equal(logsAfterT4.at(-1).text.includes('<conversation_history>'), false)

  // Restoring cp3 via fork also rematches retained same-provider partial without <conversation_history>.
  await runtime.resetConversation('S-SAME-PARTIAL', { preserveArtifacts: true })
  stageCheckpoint(runtime, 'S-SAME-PARTIAL', cp3)
  await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-SAME-PARTIAL',
      system: 'Sys.',
      messages: [...prefixMsgs, a3, { id: 'u4b', role: 'user', content: [{ type: 'text', text: 't4b fork' }] }],
    }),
  )
  const logsAfterFork = readFileSync(logFile, 'utf8').trim().split('\n').map((l) => JSON.parse(l))
  assert.equal(logsAfterFork.at(-1).text.includes('<conversation_history>'), false)
  assert.notEqual(logsAfterFork.at(-1).session, sid3)

  // 2. Sanitized eliminations: raw error message containing secrets must never appear in debug logs.
  await runtime.resetConversation('S-SAME-PARTIAL', { preserveArtifacts: true })
  stageCheckpoint(runtime, 'S-SAME-PARTIAL', cp3)
  warnLogs.length = 0
  const forkSecretSpy = t.mock.method(AcpProcess.prototype, 'forkSession', async () => {
    throw new Error('upstream leaked SECRET_CREDENTIAL_999 and prompt args')
  })
  try {
    await collect(
      runtime.stream({
        model: 'gemini-4-argon',
        sessionId: 'S-SAME-PARTIAL',
        system: 'Sys.',
        messages: [...prefixMsgs, a3, { id: 'u4c', role: 'user', content: [{ type: 'text', text: 't4c fallback' }] }],
      }),
    )
  } finally {
    forkSecretSpy.mock.restore()
  }
  const combinedWarns = warnLogs.join('\n')
  assert.match(combinedWarns, /recovery: path=fresh_new reason=recovery_failed/)
  assert.equal(combinedWarns.includes('SECRET_CREDENTIAL_999'), false)

  // 3. §5.5 telemetry: isolating session A must NOT mislabel independent conversation B as explicit_isolation;
  //    distinguishes explicit_isolation, initial_open, projection_changed, ephemeral, and logs bounded sanitized reasons on fallback.
  warnLogs.length = 0
  await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-ISO-TELEM-A',
      system: 'Sys.',
      messages: [{ id: 'ua1', role: 'user', content: [{ type: 'text', text: 'iso A' }] }],
    }),
  )
  const convIsoA = runtime.conversations.get('S-ISO-TELEM-A')
  const sidIsoA = convIsoA.session.sessionId
  convIsoA.session.process.onNotification('session/update', {
    sessionId: sidIsoA,
    update: { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'LATE_ISO_A' } },
  })
  // Clear in-memory lastCleanCheckpoint so A rebuilds via fresh_new with explicit_isolation.
  convIsoA.lastCleanCheckpoint = undefined
  convIsoA.lastCleanSnapshot = undefined
  warnLogs.length = 0
  await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-ISO-TELEM-A',
      system: 'Sys.',
      messages: [{ id: 'ua1', role: 'user', content: [{ type: 'text', text: 'iso A' }] }, { id: 'ua2', role: 'user', content: [{ type: 'text', text: 'iso A retry' }] }],
    }),
  )
  assert.match(warnLogs.join('\n'), /recovery: path=fresh_new reason=explicit_isolation/)

  // Independent conversation B after A isolation -> initial_open, then projection_changed on system change, then ephemeral.
  warnLogs.length = 0
  await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-INDEP-TELEM-B',
      system: 'Sys. v1',
      messages: [{ id: 'ub1', role: 'user', content: [{ type: 'text', text: 'indep B' }] }],
    }),
  )
  assert.match(warnLogs.join('\n'), /recovery: path=fresh_new reason=initial_open/)

  warnLogs.length = 0
  await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-INDEP-TELEM-B',
      system: 'Sys. v2',
      messages: [{ id: 'ub1', role: 'user', content: [{ type: 'text', text: 'indep B' }] }],
    }),
  )
  assert.match(warnLogs.join('\n'), /recovery: path=fresh_new reason=projection_changed/)

  warnLogs.length = 0
  await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      ephemeral: true,
      tools: [],
      messages: [{ id: 'ue1', role: 'user', content: [{ type: 'text', text: 'ephemeral telemetry' }] }],
    }),
  )
  assert.match(warnLogs.join('\n'), /recovery: path=fresh_new reason=ephemeral/)

  // Successful fallback after an eliminated candidate logs bounded sanitized reason categories without secret leaks.
  const u1Fb = { id: 'u1fb', role: 'user', content: [{ type: 'text', text: 't1 fb' }] }
  const c1Fb = await collect(
    runtime.stream({ model: 'gemini-4-argon', sessionId: 'S-FB-SRC', system: 'Sys.', messages: [u1Fb] }),
  )
  const a1Fb = makeOwnAssistant('a1-fb', c1Fb)
  const cpFbShort = captureAnchoredCheckpoint(runtime, 'S-FB-SRC', 'a1-fb', a1Fb)
  assert.ok(cpFbShort)
  const u2Fb = { id: 'u2fb', role: 'user', content: [{ type: 'text', text: 't2 fb' }] }
  const c2Fb = await collect(
    runtime.stream({ model: 'gemini-4-argon', sessionId: 'S-FB-SRC-2', system: 'Sys.', messages: [u1Fb, a1Fb, u2Fb] }),
  )
  const a2Fb = makeOwnAssistant('a2-fb', c2Fb)
  const cpFbLong = captureAnchoredCheckpoint(runtime, 'S-FB-SRC-2', 'a2-fb', a2Fb)
  assert.ok(cpFbLong)
  assert.notEqual(cpFbLong.acpSessionId, cpFbShort.acpSessionId)
  await runtime.resetConversation('S-FB-SRC', { preserveArtifacts: true })
  await runtime.resetConversation('S-FB-SRC-2', { preserveArtifacts: true })

  runtime.syncBranchState('S-FB-FALLBACK', {
    sessionId: 'S-FB-FALLBACK',
    leafId: null,
    branchEntryIds: [],
    committedToolCallIds: new Set(),
    completedToolCallIds: new Set(),
    pendingToolCallIds: new Set(),
    projectedToolCallIds: new Set(),
    projectedToolResultIds: new Set(),
    candidates: [cpFbShort, cpFbLong],
  })
  const origForkFallback = AcpProcess.prototype.forkSession
  const forkFallbackHook = t.mock.method(AcpProcess.prototype, 'forkSession', async function (params, listener, timeout) {
    if (params.sessionId === cpFbLong.acpSessionId) {
      throw new Error('upstream leaked SECRET_FALLBACK_TOKEN_777 and prompt params')
    }
    return origForkFallback.call(this, params, listener, timeout)
  })
  warnLogs.length = 0
  try {
    await collect(
      runtime.stream({
        model: 'gemini-4-argon',
        sessionId: 'S-FB-FALLBACK',
        system: 'Sys.',
        messages: [u1Fb, a1Fb, u2Fb, a2Fb, { id: 'u4d', role: 'user', content: [{ type: 'text', text: 't4d fallback' }] }],
      }),
    )
  } finally {
    forkFallbackHook.mock.restore()
  }
  const fallbackWarns = warnLogs.join('\n')
  assert.match(fallbackWarns, /recovery: path=branch_checkpoint .* eliminated=1 reasons=\[[^\]\s]+:unknown_error\]/)
  assert.equal(fallbackWarns.includes('SECRET_FALLBACK_TOKEN_777'), false)
})

test('CP3b §4: actual ACP disconnect while parked halts permanently via streamPi when results missing, surfaces transient error when results present, and recovers cleanly on next turn', async (t) => {
  const logDir = makeTempDir(t, 'pi-agy-disc-')
  const logFile = join(logDir, 'prompts.jsonl')
  const { runtime } = makeRuntime(t, {
    env: { FAKE_AGY_LOG: logFile, FAKE_AGY_REALISTIC_STEPS: '1' },
  })
  const piModel = {
    id: 'gemini-4-argon',
    provider: 'antigravity-acp',
    api: 'antigravity-acp',
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
  }
  const runPi = async (messages, sessionId) => {
    const s = streamPi(runtime, piModel, { messages }, { sessionId })
    for await (const _ of s) {
      // drain
    }
    return s.result()
  }
  const tools = [{ name: 'bash', description: 'Run shell', parameters: { type: 'object' } }]

  // 1. Actual disconnect while parked & NO results in Pi -> dedicated permanent safe error
  //    (real Pi isRetryableAssistantError=false, isContextOverflow=false) and clean next turn!
  const u1 = {
    id: 'u1',
    role: 'user',
    content: [{ type: 'text', text: 'INPLACE_CALL bash {"cmd":"sleep"}' }],
  }
  const step1 = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-ACTUAL-DISC-NORES',
      system: 'Sys.',
      tools,
      messages: [u1],
    }),
  )
  const convNoRes = runtime.conversations.get('S-ACTUAL-DISC-NORES')
  assert.ok(convNoRes?.parkedHandoff && convNoRes.session)
  const sidNoRes = convNoRes.session.sessionId
  // Trigger actual unexpected ACP child exit/disconnect (not deliberate process.stop()).
  convNoRes.session.process.child.terminate()
  await convNoRes.session.process.exited

  const piDiscMsg = await runPi(
    [{ role: 'user', timestamp: 1, content: [{ type: 'text', text: 'INPLACE_CALL bash {"cmd":"sleep"}' }] }],
    'S-ACTUAL-DISC-NORES',
  )
  assert.equal(piDiscMsg.stopReason, 'error')
  assert.match(piDiscMsg.errorMessage, /execution state is unknown/i)
  assert.equal(isRetryableAssistantError(piDiscMsg), false)
  assert.equal(isContextOverflow(piDiscMsg), false)
  assert.equal(convNoRes.parkedHandoff, undefined)

  // Next user turn after permanent halt succeeds cleanly on a new session without looping.
  const nextTurn = await runPi(
    [
      { role: 'user', timestamp: 1, content: [{ type: 'text', text: 'INPLACE_CALL bash {"cmd":"sleep"}' }] },
      piDiscMsg,
      { role: 'user', timestamp: 2, content: [{ type: 'text', text: 'after disconnect' }] },
    ],
    'S-ACTUAL-DISC-NORES',
  )
  assert.equal(nextTurn.stopReason, 'stop')
  assert.notEqual(runtime.conversations.get('S-ACTUAL-DISC-NORES')?.session?.sessionId, sidNoRes)

  // 2. Actual disconnect while parked WITH results in Pi -> surfaces transient error once
  //    (isRetryableAssistantError=true), then retry replays results without re-running tools.
  const piSystem2 = {
    role: 'system',
    content: 'Sys.',
    timestamp: 0,
    toolsAdded: [
      {
        name: 'bash',
        description: 'Run shell',
        parameters: { type: 'object', properties: { cmd: { type: 'string' } } },
      },
    ],
  }
  const u2Pi = { role: 'user', timestamp: 1, content: [{ type: 'text', text: 'INPLACE_CALL bash {"cmd":"ls"}' }] }
  const a2Parked = await runPi([piSystem2, u2Pi], 'S-ACTUAL-DISC-WITHRES')
  assert.equal(a2Parked.stopReason, 'toolUse')
  const callBlock2 = a2Parked.content.find((b) => b.type === 'toolCall')
  assert.ok(callBlock2)
  const convWithRes = runtime.conversations.get('S-ACTUAL-DISC-WITHRES')
  const sidWithRes = convWithRes.session.sessionId
  convWithRes.session.process.child.terminate()
  await convWithRes.session.process.exited

  const tr2 = {
    role: 'toolResult',
    toolCallId: callBlock2.id,
    toolName: 'bash',
    isError: false,
    timestamp: 3,
    content: [{ type: 'text', text: 'ACTUAL_DISC_RESULT' }],
  }

  const piRetry1 = await runPi([piSystem2, u2Pi, a2Parked, tr2], 'S-ACTUAL-DISC-WITHRES')
  assert.equal(piRetry1.stopReason, 'error')
  assert.equal(isRetryableAssistantError(piRetry1), true)

  const piRetry2 = await runPi([piSystem2, u2Pi, a2Parked, tr2], 'S-ACTUAL-DISC-WITHRES')
  assert.equal(piRetry2.stopReason, 'stop')
  assert.notEqual(runtime.conversations.get('S-ACTUAL-DISC-WITHRES')?.session?.sessionId, sidWithRes)
  const logEntries = readFileSync(logFile, 'utf8').trim().split('\n').map((l) => JSON.parse(l))
  assert.match(logEntries.at(-1).text, /ACTUAL_DISC_RESULT/)
  assert.equal(step1.at(-1)?.reason.kind, 'tool-calls')
})

test('CP3b §4: branch committed/completed proof preserves completed-but-folded/edited, ignores inherited half, and keeps disconnect halt on same-leaf re-sync', async (t) => {
  const { runtime } = makeRuntime(t, {
    config: { parkSettleMs: DEFAULT_CONFIG.parkSettleMs },
    env: { FAKE_AGY_REALISTIC_STEPS: '1' },
  })
  const tools = [{ name: 'bash', description: 'Run', parameters: { type: 'object' } }]

  const parkTwo = async (sessionId) => {
    const u1 = {
      id: 'u1',
      role: 'user',
      content: [{ type: 'text', text: 'PCALL bash {"cmd":"a"} ;; bash {"cmd":"b"}' }],
    }
    const chunks = await collect(
      runtime.stream({ model: 'gemini-4-argon', sessionId, system: 'Sys.', tools, messages: [u1] }),
    )
    const callIds = chunks.filter((c) => c.type === 'block-end' && c.block.type === 'tool-call').map((c) => c.block.id)
    assert.equal(callIds.length, 2)
    return { u1, callIds }
  }

  // A. Completed batch folded out of projection by compaction even after ACP disconnect ->
  //    must NOT throw unknown_tool_execution, must isolate old handoff, and recover cleanly from new projection.
  {
    const { callIds } = await parkTwo('S-COMP-FOLDED')
    const conv = runtime.conversations.get('S-COMP-FOLDED')
    const oldSid = conv.session.sessionId
    conv.session.process.stop()
    await conv.session.process.exited
    runtime.syncBranchState('S-COMP-FOLDED', {
      sessionId: 'S-COMP-FOLDED',
      leafId: 'u2',
      compactionId: 'cmp-1',
      branchEntryIds: ['u1', 'a1', 'tr1', 'tr2', 'cmp-1', 'u2'],
      committedToolCallIds: new Set(callIds),
      completedToolCallIds: new Set(callIds),
      pendingToolCallIds: new Set(),
      projectedToolCallIds: new Set(),
      projectedToolResultIds: new Set(),
      candidates: [],
    })
    const res = await collect(
      runtime.stream({
        model: 'gemini-4-argon',
        sessionId: 'S-COMP-FOLDED',
        system: 'Sys.',
        tools,
        messages: [
          { id: 'cmp-1', role: 'user', content: [{ type: 'text', text: 'compaction summary' }] },
          { id: 'u2', role: 'user', content: [{ type: 'text', text: 'after folded batch' }] },
        ],
      }),
    )
    assert.equal(res.at(-1)?.reason.kind, 'stop')
    assert.equal(runtime.isolatedSids.has(oldSid), true)
  }

  // B. Completed batch retained after earlier compaction (u1 compacted) even after ACP disconnect ->
  //    must NOT throw unknown_tool_execution; replays retained batch cleanly.
  {
    const { callIds } = await parkTwo('S-COMP-RETAINED')
    const conv = runtime.conversations.get('S-COMP-RETAINED')
    conv.session.process.stop()
    await conv.session.process.exited
    runtime.syncBranchState('S-COMP-RETAINED', {
      sessionId: 'S-COMP-RETAINED',
      leafId: 'u2',
      compactionId: 'cmp-2',
      branchEntryIds: ['u1', 'cmp-2', 'a1', 'tr1', 'tr2', 'u2'],
      committedToolCallIds: new Set(callIds),
      completedToolCallIds: new Set(callIds),
      pendingToolCallIds: new Set(),
      projectedToolCallIds: new Set(callIds),
      projectedToolResultIds: new Set(callIds),
      candidates: [],
    })
    const res = await collect(
      runtime.stream({
        model: 'gemini-4-argon',
        sessionId: 'S-COMP-RETAINED',
        system: 'Sys.',
        tools,
        messages: [
          { id: 'cmp-2', role: 'user', content: [{ type: 'text', text: 'summary keeping tools' }] },
          {
            id: 'a1',
            role: 'assistant',
            source: { kind: 'model', provider: 'antigravity-acp' },
            content: [
              { type: 'tool-call', id: callIds[0], name: 'bash', arguments: '{"cmd":"a"}' },
              { type: 'tool-call', id: callIds[1], name: 'bash', arguments: '{"cmd":"b"}' },
            ],
          },
          { id: 'tr1', role: 'tool', toolCallId: callIds[0], content: [{ type: 'text', text: 'RA' }] },
          { id: 'tr2', role: 'tool', toolCallId: callIds[1], content: [{ type: 'text', text: 'RB' }] },
          { id: 'u2', role: 'user', content: [{ type: 'text', text: 'after retained' }] },
        ],
      }),
    )
    assert.equal(res.at(-1)?.reason.kind, 'stop')
  }

  // C. Inherited half-batch (only c1 completed, c2 pending) even after disconnect ->
  //    must ignore inherited half (never resume or throw unknown_tool_execution) and recover cleanly.
  {
    const { u1, callIds } = await parkTwo('S-HALF-INH')
    const conv = runtime.conversations.get('S-HALF-INH')
    const oldSid = conv.session.sessionId
    conv.session.process.stop()
    await conv.session.process.exited
    runtime.syncBranchState('S-HALF-INH', {
      sessionId: 'S-HALF-INH',
      leafId: 'u2',
      branchEntryIds: ['u1', 'a1', 'tr1', 'u2'],
      committedToolCallIds: new Set(callIds),
      completedToolCallIds: new Set([callIds[0]]),
      pendingToolCallIds: new Set([callIds[1]]),
      projectedToolCallIds: new Set(callIds),
      projectedToolResultIds: new Set([callIds[0]]),
      candidates: [],
    })
    const res = await collect(
      runtime.stream({
        model: 'gemini-4-argon',
        sessionId: 'S-HALF-INH',
        system: 'Sys.',
        tools,
        messages: [
          u1,
          { id: 'tr1', role: 'tool', toolCallId: callIds[0], content: [{ type: 'text', text: 'RA' }] },
          { id: 'u2', role: 'user', content: [{ type: 'text', text: 'after inherited half' }] },
        ],
      }),
    )
    assert.equal(res.at(-1)?.reason.kind, 'stop')
    assert.equal(runtime.isolatedSids.has(oldSid), true)
  }

  // D. Same-leaf turn_start re-sync after disconnect before results commit MUST still halt permanently.
  {
    runtime.syncBranchState('S-SAME-LEAF-DISC', {
      sessionId: 'S-SAME-LEAF-DISC',
      leafId: 'u1',
      branchEntryIds: ['u1'],
      committedToolCallIds: new Set(),
      completedToolCallIds: new Set(),
      pendingToolCallIds: new Set(),
      projectedToolCallIds: new Set(),
      projectedToolResultIds: new Set(),
      candidates: [],
    })
    const { u1 } = await parkTwo('S-SAME-LEAF-DISC')
    const conv = runtime.conversations.get('S-SAME-LEAF-DISC')
    conv.session.process.stop()
    await conv.session.process.exited
    runtime.syncBranchState('S-SAME-LEAF-DISC', {
      sessionId: 'S-SAME-LEAF-DISC',
      leafId: 'u1',
      branchEntryIds: ['u1'],
      committedToolCallIds: new Set(),
      completedToolCallIds: new Set(),
      pendingToolCallIds: new Set(),
      projectedToolCallIds: new Set(),
      projectedToolResultIds: new Set(),
      candidates: [],
    })
    await assert.rejects(
      () =>
        collect(
          runtime.stream({
            model: 'gemini-4-argon',
            sessionId: 'S-SAME-LEAF-DISC',
            system: 'Sys.',
            tools,
            messages: [u1],
          }),
        ),
      (err) => err?.code === 'PROVIDER_ERROR' && err?.kind === 'unknown_tool_execution' && err?.disposition === 'permanent',
    )
  }
})

test('CP3b §4: onPayload tool call mutation, steer revalidation failure, and false per-item deliverToolResult block advancement', async (t) => {
  const { runtime } = makeRuntime(t, {
    config: { parkSettleMs: DEFAULT_CONFIG.parkSettleMs },
    env: { FAKE_AGY_REALISTIC_STEPS: '1' },
  })
  const tools = [{ name: 'bash', description: 'Run', parameters: { type: 'object' } }]
  const piModel = {
    id: 'gemini-4-argon',
    provider: 'antigravity-acp',
    api: 'antigravity-acp',
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
  }

  // 1. onPayload modifying toolCall arguments on Turn 1b abandons parked handoff instead of delivering mismatched batch.
  const piSystem = {
    role: 'system',
    content: 'Sys.',
    timestamp: 0,
    toolsAdded: [
      {
        name: 'bash',
        description: 'Run',
        parameters: { type: 'object', properties: { cmd: { type: 'string' } } },
      },
    ],
  }
  const s1 = streamPi(runtime, piModel, {
    messages: [
      piSystem,
      { role: 'user', timestamp: 1, content: [{ type: 'text', text: 'INPLACE_CALL bash {"cmd":"orig"}' }] },
    ],
  }, { sessionId: 'S-ONPAYLOAD-MUT' })
  for await (const _ of s1) { /* drain */ }
  const m1 = await s1.result()
  const tc1 = m1.content.find((b) => b.type === 'toolCall')
  assert.ok(tc1)
  const sidBeforeMut = runtime.conversations.get('S-ONPAYLOAD-MUT').session.sessionId

  const s2 = streamPi(runtime, piModel, {
    messages: [
      piSystem,
      { role: 'user', timestamp: 1, content: [{ type: 'text', text: 'INPLACE_CALL bash {"cmd":"orig"}' }] },
      m1,
      { role: 'toolResult', toolCallId: tc1.id, toolName: 'bash', isError: false, timestamp: 2, content: [{ type: 'text', text: 'OK' }] },
    ],
  }, {
    sessionId: 'S-ONPAYLOAD-MUT',
    onPayload: (payload) => ({
      ...payload,
      messages: payload.messages.map((msg) =>
        msg.role === 'assistant'
          ? {
              ...msg,
              content: msg.content.map((b) =>
                b.type === 'tool-call' ? { ...b, arguments: '{"cmd":"tampered"}' } : b,
              ),
            }
          : msg,
      ),
    }),
  })
  for await (const _ of s2) { /* drain */ }
  const m2 = await s2.result()
  assert.equal(m2.stopReason, 'stop')
  assert.notEqual(runtime.conversations.get('S-ONPAYLOAD-MUT').session.sessionId, sidBeforeMut)

  // 2. False per-item deliverToolResult on item #2 of 2-call batch refuses advancement and isolates.
  const u2 = { id: 'u2', role: 'user', content: [{ type: 'text', text: 'PCALL bash {"cmd":"1"} ;; bash {"cmd":"2"}' }] }
  const p2 = await collect(
    runtime.stream({ model: 'gemini-4-argon', sessionId: 'S-FALSE-DELIVER', system: 'Sys.', tools, messages: [u2] }),
  )
  const blocks2 = p2.filter((c) => c.type === 'block-end' && c.block.type === 'tool-call').map((c) => c.block)
  assert.equal(blocks2.length, 2)
  const conv2 = runtime.conversations.get('S-FALSE-DELIVER')
  const sid2 = conv2.session.sessionId
  const origDeliver = AcpTurn.prototype.deliverToolResult
  let deliverIdx = 0
  const deliverSpy = t.mock.method(AcpTurn.prototype, 'deliverToolResult', function (callId, result) {
    deliverIdx++
    if (deliverIdx === 2) return false
    return origDeliver.call(this, callId, result)
  })
  const delivered2Msgs = [
    u2,
    { id: 'a2', role: 'assistant', source: { kind: 'model', provider: 'antigravity-acp' }, content: blocks2 },
    { id: 'tr2a', role: 'tool', toolCallId: blocks2[0].id, content: [{ type: 'text', text: 'R1' }] },
    { id: 'tr2b', role: 'tool', toolCallId: blocks2[1].id, content: [{ type: 'text', text: 'R2' }] },
  ]
  try {
    await assert.rejects(
      () => collect(runtime.stream({ model: 'gemini-4-argon', sessionId: 'S-FALSE-DELIVER', system: 'Sys.', tools, messages: delivered2Msgs })),
      (err) => err?.code === 'TRANSPORT',
    )
    assert.equal(conv2.snapshot?.wirePrefixKeys?.length ?? 0, 0)
    assert.equal(conv2.needsRebuild, true)
    assert.equal(runtime.isolatedSids.has(sid2), true)
  } finally {
    deliverSpy.mock.restore()
  }
  const retry2 = await collect(
    runtime.stream({ model: 'gemini-4-argon', sessionId: 'S-FALSE-DELIVER', system: 'Sys.', tools, messages: delivered2Msgs }),
  )
  assert.equal(retry2.at(-1)?.reason.kind, 'stop')

  // 3. Revalidation after steer catches branch switch during steer ack and withholds deliverToolResult.
  const u3 = { id: 'u3', role: 'user', content: [{ type: 'text', text: 'INPLACE_CALL bash {"cmd":"s"}' }] }
  runtime.syncBranchState('S-STEER-REVAL', {
    sessionId: 'S-STEER-REVAL',
    leafId: 'u3',
    branchEntryIds: ['u3'],
    committedToolCallIds: new Set(),
    completedToolCallIds: new Set(),
    pendingToolCallIds: new Set(),
    projectedToolCallIds: new Set(),
    projectedToolResultIds: new Set(),
    candidates: [],
  })
  const p3 = await collect(
    runtime.stream({ model: 'gemini-4-argon', sessionId: 'S-STEER-REVAL', system: 'Sys.', tools, messages: [u3] }),
  )
  const tc3 = p3.find((c) => c.type === 'block-end' && c.block.type === 'tool-call')?.block
  assert.ok(tc3)
  runtime.syncBranchState('S-STEER-REVAL', {
    sessionId: 'S-STEER-REVAL',
    leafId: 'tr3',
    branchEntryIds: ['u3', 'a3', 'tr3'],
    committedToolCallIds: new Set([tc3.id]),
    completedToolCallIds: new Set([tc3.id]),
    pendingToolCallIds: new Set(),
    projectedToolCallIds: new Set([tc3.id]),
    projectedToolResultIds: new Set([tc3.id]),
    candidates: [],
  })
  const origLaunch = runtime.launchPromptSegment.bind(runtime)
  let deliveredDuringSteerReval = 0
  const launchSpy = t.mock.method(runtime, 'launchPromptSegment', function (...args) {
    // Mutate branch to a compaction/other leaf while steer ack is pending (same epoch test via branchSyncSeq? syncBranchState increments epoch on leaf change!).
    // Test compactionId staying same while committed batch leaves projection without leaf change -> branch invalidates post-steer!
    runtime.syncBranchState('S-STEER-REVAL', {
      sessionId: 'S-STEER-REVAL',
      leafId: 'tr3',
      compactionId: 'cmp-mid-steer',
      branchEntryIds: ['u3', 'a3', 'tr3'],
      committedToolCallIds: new Set([tc3.id]),
      completedToolCallIds: new Set([tc3.id]),
      pendingToolCallIds: new Set(),
      projectedToolCallIds: new Set(),
      projectedToolResultIds: new Set(),
      candidates: [],
    })
    return origLaunch(...args)
  })
  const deliverCountSpy = t.mock.method(AcpTurn.prototype, 'deliverToolResult', function (id, res) {
    deliveredDuringSteerReval++
    return origDeliver.call(this, id, res)
  })
  try {
    await assert.rejects(
      () =>
        collect(
          runtime.stream({
            model: 'gemini-4-argon',
            sessionId: 'S-STEER-REVAL',
            system: 'Sys.',
            tools,
            messages: [
              u3,
              { id: 'a3', role: 'assistant', source: { kind: 'model', provider: 'antigravity-acp' }, content: [tc3] },
              { id: 'tr3', role: 'tool', toolCallId: tc3.id, content: [{ type: 'text', text: 'OK' }] },
              { id: 'u4', role: 'user', content: [{ type: 'text', text: 'STEER_DELAY 30' }] },
            ],
          }),
        ),
      (err) => err?.code === 'ABORTED' || err?.code === 'TRANSPORT',
    )
    assert.equal(deliveredDuringSteerReval, 0, 'post-steer revalidation must withhold deliverToolResult')
  } finally {
    launchSpy.mock.restore()
    deliverCountSpy.mock.restore()
  }
})

test('CP3b §4 & #196: >2 consecutive parked batches reuse single live ACP session, and unproven middle step never loops and preserves logical history', async (t) => {
  const logDir = makeTempDir(t, 'pi-agy-consec-')
  const logFile = join(logDir, 'prompts.jsonl')
  const { runtime, home } = makeRuntime(t, {
    config: { parkSettleMs: DEFAULT_CONFIG.parkSettleMs },
    env: { FAKE_AGY_LOG: logFile, FAKE_AGY_REALISTIC_STEPS: '1' },
  })
  const tools = [
    { name: 't1', description: 'T1', parameters: { type: 'object' } },
    { name: 't2', description: 'T2', parameters: { type: 'object' } },
    { name: 't3', description: 'T3', parameters: { type: 'object' } },
    { name: 't4', description: 'T4', parameters: { type: 'object' } },
  ]
  const newSpy = t.mock.method(AcpProcess.prototype, 'newSession')
  try {
    // A. 4 consecutive parked rounds including parallel batch on ONE live ACP session!
    const u1 = {
      id: 'u1',
      role: 'user',
      content: [
        {
          type: 'text',
          text: [
            'INPLACE_CALL t1 {"round":1}',
            'INPLACE_CALL t2 {"round":2}',
            'INPLACE_CALL t3 {"round":3}',
            'PCALL t4 {"part":"a"} ;; t4 {"part":"b"}',
          ].join('\n'),
        },
      ],
    }
    const r1 = await collect(
      runtime.stream({ model: 'gemini-4-argon', sessionId: 'S-CONSEC-4', system: 'Sys.', tools, messages: [u1] }),
    )
    const c1 = r1.find((c) => c.type === 'block-end' && c.block.type === 'tool-call')?.block
    assert.ok(c1)
    const conv = runtime.conversations.get('S-CONSEC-4')
    const sid = conv.session.sessionId

    const mAfter1 = [
      u1,
      { id: 'a1', role: 'assistant', source: { kind: 'model', provider: 'antigravity-acp' }, content: [c1] },
      { id: 'tr1', role: 'tool', toolCallId: c1.id, content: [{ type: 'text', text: 'OUT_1' }] },
    ]
    const r2 = await collect(
      runtime.stream({ model: 'gemini-4-argon', sessionId: 'S-CONSEC-4', system: 'Sys.', tools, messages: mAfter1 }),
    )
    const c2 = r2.find((c) => c.type === 'block-end' && c.block.type === 'tool-call')?.block
    assert.ok(c2)
    assert.equal(conv.session.sessionId, sid)
    assert.equal(conv.parkedHandoff?.preCoveredCount, 3)

    const mAfter2 = [
      ...mAfter1,
      { id: 'a2', role: 'assistant', source: { kind: 'model', provider: 'antigravity-acp' }, content: [c2] },
      { id: 'tr2', role: 'tool', toolCallId: c2.id, content: [{ type: 'text', text: 'OUT_2' }] },
    ]
    const r3 = await collect(
      runtime.stream({ model: 'gemini-4-argon', sessionId: 'S-CONSEC-4', system: 'Sys.', tools, messages: mAfter2 }),
    )
    const c3 = r3.find((c) => c.type === 'block-end' && c.block.type === 'tool-call')?.block
    assert.ok(c3)
    assert.equal(conv.session.sessionId, sid)
    assert.equal(conv.parkedHandoff?.preCoveredCount, 5)

    const mAfter3 = [
      ...mAfter2,
      { id: 'a3', role: 'assistant', source: { kind: 'model', provider: 'antigravity-acp' }, content: [c3] },
      { id: 'tr3', role: 'tool', toolCallId: c3.id, content: [{ type: 'text', text: 'OUT_3' }] },
    ]
    const r4 = await collect(
      runtime.stream({ model: 'gemini-4-argon', sessionId: 'S-CONSEC-4', system: 'Sys.', tools, messages: mAfter3 }),
    )
    const c4Blocks = r4.filter((c) => c.type === 'block-end' && c.block.type === 'tool-call').map((c) => c.block)
    assert.equal(c4Blocks.length, 2)
    assert.equal(conv.session.sessionId, sid)
    assert.equal(conv.parkedHandoff?.preCoveredCount, 7)

    const mAfter4 = [
      ...mAfter3,
      { id: 'a4', role: 'assistant', source: { kind: 'model', provider: 'antigravity-acp' }, content: c4Blocks },
      { id: 'tr4a', role: 'tool', toolCallId: c4Blocks[0].id, content: [{ type: 'text', text: 'OUT_4A' }] },
      { id: 'tr4b', role: 'tool', toolCallId: c4Blocks[1].id, content: [{ type: 'text', text: 'OUT_4B' }] },
    ]
    const rFinal = await collect(
      runtime.stream({ model: 'gemini-4-argon', sessionId: 'S-CONSEC-4', system: 'Sys.', tools, messages: mAfter4 }),
    )
    assert.equal(rFinal.at(-1)?.reason.kind, 'stop')
    assert.equal(conv.session.sessionId, sid)
    assert.equal(conv.liveDirty, false)
    assert.equal(conv.snapshot?.wirePrefixKeys?.length, 10)
    assert.ok(runtime.captureCheckpoint('S-CONSEC-4', cleanAnchor(rFinal, 'a4')))

    // Turn 2 delta reuses the same live session.
    const t2 = await collect(
      runtime.stream({
        model: 'gemini-4-argon',
        sessionId: 'S-CONSEC-4',
        system: 'Sys.',
        tools,
        messages: [...mAfter4, makeOwnAssistant('a5', rFinal), { id: 'u2', role: 'user', content: [{ type: 'text', text: 'turn 2 follow' }] }],
      }),
    )
    assert.equal(t2.at(-1)?.reason.kind, 'stop')
    assert.equal(conv.session.sessionId, sid)
    assert.equal(newSpy.mock.callCount(), 1, 'all 4 consecutive parked rounds + follow-up must share 1 session/new')
    const consecLogs = readFileSync(logFile, 'utf8').trim().split('\n').map((l) => JSON.parse(l))
    assert.equal(consecLogs.length, 2, '4 consecutive rounds + 1 delta follow-up use only 2 session/prompts')
    assert.equal(consecLogs.at(-1).text.includes('<conversation_history>'), false)
  } finally {
    newSpy.mock.restore()
  }

  // B. Unproven middle step in Round 2 (Round 1 proven -> Round 2 step stays incomplete -> Round 3):
  //    Never advances snapshot past Round 1, never loops, and preserves full logical history on next turn!
  const { PassThrough: MidPassThrough } = await import('node:stream')
  const homeMid = makeTempDir(t, 'pi-agy-unproven-mid-')
  const midPrompts = []
  const varintM = (n) => {
    const out = []
    let v = BigInt(n)
    while (v >= 0x80n) {
      out.push(Number((v & 0x7fn) | 0x80n))
      v >>= 7n
    }
    out.push(Number(v))
    return Buffer.from(out)
  }
  const strM = (num, text) => {
    const b = Buffer.from(text, 'utf8')
    return Buffer.concat([varintM((num << 3) | 2), varintM(b.length), b])
  }
  const bytesM = (num, buf) => Buffer.concat([varintM((num << 3) | 2), varintM(buf.length), buf])
  const varintFieldM = (num, val) => Buffer.concat([varintM((num << 3) | 0), varintM(val)])
  const structM = (obj) =>
    Buffer.concat(
      Object.entries(obj).map(([k, v]) => {
        const f64 = Buffer.allocUnsafe(8)
        f64.writeDoubleLE(Number(v), 0)
        const val = typeof v === 'number'
          ? Buffer.concat([varintM((2 << 3) | 1), f64])
          : strM(3, String(v))
        return bytesM(1, Buffer.concat([strM(1, k), bytesM(2, val)]))
      }),
    )
  const genericCallM = (id, name, args) => {
    const mcpCall = Buffer.concat([strM(1, name), strM(2, 'host'), bytesM(3, structM(args))])
    return bytesM(3, Buffer.concat([strM(1, id), bytesM(6, mcpCall)]))
  }
  const genericDoneM = (id, name, args, resultText) => {
    const callStep = genericCallM(id, name, args)
    const mcpRes = Buffer.concat([strM(1, name), strM(2, 'host'), bytesM(7, strM(3, resultText))])
    const tr = Buffer.concat([strM(1, id), bytesM(7, mcpRes)])
    return Buffer.concat([bytesM(2, bytesM(9, tr)), callStep])
  }
  let midPromptCount = 0
  let midSidCount = 0
  const rMid = new AntigravityRuntime({
    config: { ...DEFAULT_CONFIG, command: fakeAgy, home: homeMid, requireDoorstop: false, parkSettleMs: 30 },
    spawnAcp: () => {
      const stdin = new MidPassThrough()
      const stdout = new MidPassThrough()
      const exited = Promise.withResolvers()
      let db
      let mcpServer = null
      let activeSid = null
      let sIdx = 0
      const terminate = () => {
        db?.close()
        stdin.destroy()
        stdout.end()
        exited.resolve({ code: 0, signal: null })
      }
      stdin.on('data', (chunk) => {
        for (const line of String(chunk).split('\n').filter(Boolean)) {
          const req = JSON.parse(line)
          if (req.method === 'initialize') {
            stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { protocolVersion: 1, agentInfo: { name: 'fake', version: '1.5.29' } } })}\n`)
          } else if (req.method === 'session/new') {
            activeSid = `s-mid-${++midSidCount}`
            mcpServer = req.params.mcpServers?.[0] ?? null
            const convDir = join(homeMid, 'agy', 'conversations')
            mkdirSync(convDir, { recursive: true })
            db = new DatabaseSync(join(convDir, `${activeSid}.db`))
            db.exec('CREATE TABLE steps (idx INTEGER PRIMARY KEY, step_type INTEGER NOT NULL, status INTEGER NOT NULL, has_subtrajectory INTEGER NOT NULL DEFAULT 0, metadata BLOB, error_details BLOB, task_details BLOB, step_payload BLOB); CREATE TABLE gen_metadata (idx INTEGER PRIMARY KEY, data BLOB NOT NULL, size INTEGER NOT NULL DEFAULT 0); CREATE TABLE executor_metadata (idx INTEGER PRIMARY KEY, data BLOB NOT NULL);')
            sIdx = 0
            stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { sessionId: activeSid, configOptions: [] } })}\n`)
          } else if (req.method === 'session/resume') {
            activeSid = req.params.sessionId
            mcpServer = req.params.mcpServers?.[0] ?? null
            const convDir = join(homeMid, 'agy', 'conversations')
            db = new DatabaseSync(join(convDir, `${activeSid}.db`))
            sIdx = Number(db.prepare('SELECT COALESCE(MAX(idx) + 1, 0) AS n FROM steps').get().n)
            stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { sessionId: activeSid, configOptions: [] } })}\n`)
          } else if (req.method === 'session/set_config_option') {
            stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { configOptions: [] } })}\n`)
          } else if (req.method === 'session/prompt') {
            midPromptCount++
            const text = req.params.prompt.filter((b) => b.type === 'text').map((b) => b.text).join('')
            midPrompts.push({ session: activeSid, text })
            if (midPromptCount === 1) {
              db.prepare('INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, step_payload) VALUES (?, 14, 3, 0, ?, ?)').run(sIdx++, strM(12, 'exec-1'), strM(1, text))
              const headers = { 'content-type': 'application/json', accept: 'application/json, text/event-stream' }
              for (const h of mcpServer?.headers ?? []) headers[h.name.toLowerCase()] = h.value
              const callMcp = (name, args) =>
                fetch(mcpServer.url, {
                  method: 'POST',
                  headers,
                  body: JSON.stringify({ jsonrpc: '2.0', id: 1, method: 'tools/call', params: { name, arguments: args, _meta: { 'antigravity.google/conversation_id': activeSid } } }),
                }).then((res) => res.text())
              void (async () => {
                // Round 1: verified DONE 132.
                const step1 = sIdx++
                db.prepare('INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, step_payload) VALUES (?, 132, 9, 0, ?, ?)').run(step1, strM(12, 'exec-1'), genericCallM('m1', 't1', { round: 1 }))
                await callMcp('t1', { round: 1 })
                db.prepare('UPDATE steps SET status = 3, step_payload = ? WHERE idx = ?').run(genericDoneM('m1', 't1', { round: 1 }, 'M1'), step1)
                // Round 2: intentionally left incomplete (status = 9, unproven)!
                const step2 = sIdx++
                db.prepare('INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, step_payload) VALUES (?, 132, 9, 0, ?, ?)').run(step2, strM(12, 'exec-1'), genericCallM('m2', 't2', { round: 2 }))
                await callMcp('t2', { round: 2 })
                // Round 3: DONE 132 + final 15 answer.
                const step3 = sIdx++
                db.prepare('INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, step_payload) VALUES (?, 132, 9, 0, ?, ?)').run(step3, strM(12, 'exec-1'), genericCallM('m3', 't3', { round: 3 }))
                await callMcp('t3', { round: 3 })
                db.prepare('UPDATE steps SET status = 3, step_payload = ? WHERE idx = ?').run(genericDoneM('m3', 't3', { round: 3 }, 'M3'), step3)
                db.prepare('INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, step_payload) VALUES (?, 15, 3, 0, ?, ?)').run(sIdx++, strM(12, 'exec-1'), Buffer.concat([strM(1, 'DONE_3'), varintFieldM(12, 2)]))
                stdout.write(`${JSON.stringify({ jsonrpc: '2.0', method: 'session/update', params: { sessionId: activeSid, update: { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'DONE_3' } } } })}\n`)
                stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { stopReason: 'end_turn' } })}\n`)
              })().catch(() => {})
            } else {
              db.prepare('INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, step_payload) VALUES (?, 14, 3, 0, ?, ?)').run(sIdx++, strM(12, 'exec-2'), strM(1, text))
              db.prepare('INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, step_payload) VALUES (?, 15, 3, 0, ?, ?)').run(sIdx++, strM(12, 'exec-2'), Buffer.concat([strM(1, 'NEXT_OK'), varintFieldM(12, 2)]))
              stdout.write(`${JSON.stringify({ jsonrpc: '2.0', method: 'session/update', params: { sessionId: activeSid, update: { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'NEXT_OK' } } } })}\n`)
              stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { stopReason: 'end_turn' } })}\n`)
            }
          } else if (req.method === 'session/close') {
            db?.close()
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
  addCleanup(t, () => rMid.dispose())

  const uMid = { id: 'u1', role: 'user', content: [{ type: 'text', text: 'run 3 rounds' }] }
  const p1 = await collect(rMid.stream({ model: 'gemini-4-argon', sessionId: 'S-UNPROVEN-MID', tools, messages: [uMid] }))
  const mc1 = p1.find((c) => c.type === 'block-end' && c.block.type === 'tool-call')?.block
  assert.ok(mc1)
  const convMid = rMid.conversations.get('S-UNPROVEN-MID')
  const midInitialSid = convMid.session.sessionId

  const mid1 = [
    uMid,
    { id: 'a1', role: 'assistant', source: { kind: 'model', provider: 'antigravity-acp' }, content: [mc1] },
    { id: 'tr1', role: 'tool', toolCallId: mc1.id, content: [{ type: 'text', text: 'M1' }] },
  ]
  const p2 = await collect(rMid.stream({ model: 'gemini-4-argon', sessionId: 'S-UNPROVEN-MID', tools, messages: mid1 }))
  const mc2 = p2.find((c) => c.type === 'block-end' && c.block.type === 'tool-call')?.block
  assert.ok(mc2)
  assert.equal(convMid.snapshot?.wirePrefixKeys?.length, 3)

  const mid2 = [
    ...mid1,
    { id: 'a2', role: 'assistant', source: { kind: 'model', provider: 'antigravity-acp' }, content: [mc2] },
    { id: 'tr2', role: 'tool', toolCallId: mc2.id, content: [{ type: 'text', text: 'M2' }] },
  ]
  const p3 = await collect(rMid.stream({ model: 'gemini-4-argon', sessionId: 'S-UNPROVEN-MID', tools, messages: mid2 }))
  const mc3 = p3.find((c) => c.type === 'block-end' && c.block.type === 'tool-call')?.block
  assert.ok(mc3)
  assert.equal(convMid.snapshot?.wirePrefixKeys?.length, 3, 'unproven Round 2 must prevent preToolSnapshot advancing past Round 1')

  const mid3 = [
    ...mid2,
    { id: 'a3', role: 'assistant', source: { kind: 'model', provider: 'antigravity-acp' }, content: [mc3] },
    { id: 'tr3', role: 'tool', toolCallId: mc3.id, content: [{ type: 'text', text: 'M3' }] },
  ]
  const pFinal = await collect(rMid.stream({ model: 'gemini-4-argon', sessionId: 'S-UNPROVEN-MID', tools, messages: mid3 }))
  assert.equal(pFinal.at(-1)?.reason.kind, 'stop')
  assert.equal(convMid.snapshot?.wirePrefixKeys?.length, 3, 'unproven Round 2 must prevent snapshot advancing past Round 1')
  assert.equal(convMid.liveDirty, true)

  // Next turn preserves full logical history (M2 + M3) without looping or re-running Round 1/2/3 tools.
  const nextMid = await collect(
    rMid.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-UNPROVEN-MID',
      tools,
      messages: [...mid3, makeOwnAssistant('a4', pFinal), { id: 'u-next', role: 'user', content: [{ type: 'text', text: 'after unproven mid' }] }],
    }),
  )
  assert.equal(nextMid.at(-1)?.reason.kind, 'stop')
  assert.equal(convMid.session?.sessionId, midInitialSid, 'unproven Round 2 rolls back to Round 1 via session/resume instead of session/new')
  const lastMidText = midPrompts.at(-1).text
  assert.match(lastMidText, /M2/)
  assert.match(lastMidText, /M3/)
  assert.match(lastMidText, /after unproven mid/)
  assert.equal(lastMidText.includes('M1'), false, 'proven Round 1 stays in SQLite prefix')
})

test('CP3b §4 & #212: missing 14 rejected, appended 132 + post-tool 17 verified boundary, steer + tools cursor/knownTools separation, and applied knownTools on proven batch', async (t) => {
  const { PassThrough } = await import('node:stream')
  const { DatabaseSync } = await import('node:sqlite')
  const { mkdirSync } = await import('node:fs')
  const logDir = makeTempDir(t, 'pi-agy-212-')
  const logFile = join(logDir, 'prompts.jsonl')

  const varint = pbVarint
  const strField = pbStringField
  const bytesField = pbBytesField
  const varintField = pbVarintField
  const encodeGenaiValueString = (str) => strField(3, str)

  const encodeGenericDone = (id, name, args, resultText) => {
    const mcpCall = Buffer.concat([strField(1, name), strField(2, 'host'), bytesField(3, encodeGenaiStruct(args))])
    const callStep = Buffer.concat([strField(1, id), bytesField(6, mcpCall)])
    const mcpRes = Buffer.concat([strField(1, name), strField(2, 'host'), bytesField(7, encodeGenaiValueString(resultText))])
    const tr = Buffer.concat([strField(1, id), bytesField(7, mcpRes)])
    return Buffer.concat([bytesField(2, bytesField(9, tr)), bytesField(3, callStep)])
  }
  const encodeErr17 = (msg) => {
    const det = Buffer.concat([strField(3, msg), strField(10, msg)])
    return { det, payload: bytesField(3, det) }
  }
  const encodePlanner = (text, sr) =>
    Buffer.concat([...(text ? [strField(1, text)] : []), varintField(12, sr)])
  const encodeExecMeta = (lastStepIdx, execId) =>
    Buffer.concat([varintField(1, 4), ...(lastStepIdx >= 0 ? [varintField(3, lastStepIdx)] : []), strField(9, execId)])

  // 1. Missing 14 USER_INPUT (non-realistic fake-agy) is REJECTED even when 132 DONE exists.
  {
    const { runtime } = makeRuntime(t, { env: { FAKE_AGY_REALISTIC_STEPS: '0' } })
    const tools = [{ name: 'bash', description: 'Run', parameters: { type: 'object' } }]
    const u1 = { id: 'u1', role: 'user', content: [{ type: 'text', text: 'INPLACE_CALL bash {"cmd":"no14"}' }] }
    const p1 = await collect(runtime.stream({ model: 'gemini-4-argon', sessionId: 'S-NO14', system: 'Sys.', tools, messages: [u1] }))
    const tc = p1.find((c) => c.type === 'block-end' && c.block.type === 'tool-call')?.block
    const p2 = await collect(
      runtime.stream({
        model: 'gemini-4-argon',
        sessionId: 'S-NO14',
        system: 'Sys.',
        tools,
        messages: [
          u1,
          { id: 'a1', role: 'assistant', source: { kind: 'model', provider: 'antigravity-acp' }, content: [tc] },
          { id: 'tr1', role: 'tool', toolCallId: tc.id, content: [{ type: 'text', text: 'ok' }] },
        ],
      }),
    )
    assert.equal(p2.at(-1)?.reason.kind, 'stop')
    assert.equal(runtime.conversations.get('S-NO14').liveDirty, true, 'missing 14 must fail verification and mark liveDirty')
    assert.equal(runtime.captureCheckpoint('S-NO14', cleanAnchor(p2, 'a1')), undefined, 'missing 14 must never publish clean checkpoint')
  }

  // 2. Appended 132 DONE (after preDeliverCursors) followed by post-tool 15 partial + 17 503 error:
  //    Must verify appended 132 boundary BEFORE 17, advance snapshot to appended 132, and reuse same session on retry!
  {
    const homeApp = makeTempDir(t, 'pi-agy-appended132-')
    let mcpServer = null
    let promptNum = 0
    const seenPrompts = []
    const rApp = new AntigravityRuntime({
      config: { ...DEFAULT_CONFIG, command: fakeAgy, home: homeApp, requireDoorstop: false, parkSettleMs: 30 },
      spawnAcp: () => {
        const stdin = new PassThrough()
        const stdout = new PassThrough()
        const exited = Promise.withResolvers()
        const sid = 's-app-132'
        let db
        let stepIdx = 0
        let execIdx = 0
        const terminate = () => {
          db?.close()
          stdin.destroy()
          stdout.end()
          exited.resolve({ code: 0, signal: null })
        }
        stdin.on('data', (chunk) => {
          for (const line of String(chunk).split('\n').filter(Boolean)) {
            const req = JSON.parse(line)
            if (req.method === 'initialize') {
              stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { protocolVersion: 1, agentInfo: { name: 'fake', version: '1.5.29' } } })}\n`)
            } else if (req.method === 'session/new') {
              mcpServer = req.params.mcpServers?.[0] ?? null
              const convDir = join(homeApp, 'agy', 'conversations')
              mkdirSync(convDir, { recursive: true })
              db = new DatabaseSync(join(convDir, `${sid}.db`))
              db.exec('CREATE TABLE steps (idx INTEGER PRIMARY KEY, step_type INTEGER NOT NULL, status INTEGER NOT NULL, has_subtrajectory INTEGER NOT NULL DEFAULT 0, metadata BLOB, error_details BLOB, task_details BLOB, step_payload BLOB); CREATE TABLE gen_metadata (idx INTEGER PRIMARY KEY, data BLOB NOT NULL, size INTEGER NOT NULL DEFAULT 0); CREATE TABLE executor_metadata (idx INTEGER PRIMARY KEY, data BLOB NOT NULL);')
              stepIdx = 0
              execIdx = 0
              stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { sessionId: sid, configOptions: [] } })}\n`)
            } else if (req.method === 'session/resume') {
              mcpServer = req.params.mcpServers?.[0] ?? null
              const convDir = join(homeApp, 'agy', 'conversations')
              db = new DatabaseSync(join(convDir, `${req.params.sessionId}.db`))
              stepIdx = Number(db.prepare('SELECT COALESCE(MAX(idx) + 1, 0) AS n FROM steps').get().n)
              execIdx = Number(db.prepare('SELECT COALESCE(MAX(idx) + 1, 0) AS n FROM executor_metadata').get().n)
              stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { sessionId: req.params.sessionId, configOptions: [] } })}\n`)
            } else if (req.method === 'session/set_config_option') {
              stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { configOptions: [] } })}\n`)
            } else if (req.method === 'session/prompt') {
              promptNum++
              const text = req.params.prompt.filter((b) => b.type === 'text').map((b) => b.text).join('')
              seenPrompts.push(text)
              if (promptNum === 1) {
                // Only write step 0: 14(USER_INPUT) BEFORE MCP call (no 132 PENDING yet -> preDeliverCursors is at step 0!).
                db.prepare('INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, step_payload) VALUES (?, 14, 3, 0, ?, ?)').run(stepIdx++, strField(12, 'exec-1'), strField(1, text))
                const headers = { 'content-type': 'application/json', accept: 'application/json, text/event-stream' }
                for (const h of mcpServer?.headers ?? []) headers[h.name.toLowerCase()] = h.value
                void fetch(mcpServer.url, {
                  method: 'POST',
                  headers,
                  body: JSON.stringify({ jsonrpc: '2.0', id: 1, method: 'tools/call', params: { name: 'bash', arguments: { cmd: 'app' }, _meta: { 'antigravity.google/conversation_id': sid } } }),
                }).then(async (res) => {
                  await res.text()
                  // Append 132 DONE at step 1 (> preDeliverCursors=0!), then 15 partial at step 2, then 17 503 at step 3!
                  db.prepare('INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, step_payload) VALUES (?, 132, 3, 0, ?, ?)').run(stepIdx++, strField(12, 'exec-1'), encodeGenericDone('agy-c1', 'bash', { cmd: 'app' }, 'APPENDED_OK'))
                  db.prepare('INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, step_payload) VALUES (?, 15, 8, 0, ?, ?)').run(stepIdx++, strField(12, 'exec-1'), encodePlanner('partial', 9))
                  const e17 = encodeErr17('UNAVAILABLE (code 503): Service temporarily unavailable')
                  db.prepare('INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, error_details, step_payload) VALUES (?, 17, 7, 0, ?, ?, ?)').run(stepIdx++, strField(12, 'exec-1'), e17.det, e17.payload)
                  stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { stopReason: 'end_turn' } })}\n`)
                }).catch(() => {})
              } else {
                db.prepare('INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, step_payload) VALUES (?, 14, 3, 0, ?, ?)').run(stepIdx++, strField(12, 'exec-2'), strField(1, text))
                const ansIdx = stepIdx++
                db.prepare('INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, step_payload) VALUES (?, 15, 3, 0, ?, ?)').run(ansIdx, strField(12, 'exec-2'), encodePlanner('RECOVERED_AFTER_APPENDED_132', 2))
                db.prepare('INSERT INTO executor_metadata (idx, data) VALUES (?, ?)').run(execIdx++, encodeExecMeta(ansIdx, 'exec-2'))
                stdout.write(`${JSON.stringify({ jsonrpc: '2.0', method: 'session/update', params: { sessionId: sid, update: { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'RECOVERED_AFTER_APPENDED_132' } } } })}\n`)
                stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { stopReason: 'end_turn' } })}\n`)
              }
            } else if (req.method === 'session/close') {
              db?.close()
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
    addCleanup(t, () => rApp.dispose())

    const tools = [{ name: 'bash', description: 'Run', parameters: { type: 'object' } }]
    const u1 = { id: 'u1', role: 'user', content: [{ type: 'text', text: 'run app' }] }
    const p1 = await collect(rApp.stream({ model: 'gemini-4-argon', sessionId: 'S-APP-132', tools, messages: [u1] }))
    const tc1 = p1.find((c) => c.type === 'block-end' && c.block.type === 'tool-call')?.block
    assert.ok(tc1)
    const deliveredMsgs = [
      u1,
      { id: 'a1', role: 'assistant', source: { kind: 'model', provider: 'antigravity-acp' }, content: [tc1] },
      { id: 'tr1', role: 'tool', toolCallId: tc1.id, content: [{ type: 'text', text: 'APPENDED_OK' }] },
    ]
    await assert.rejects(
      () => collect(rApp.stream({ model: 'gemini-4-argon', sessionId: 'S-APP-132', tools, messages: deliveredMsgs })),
      /503 UNAVAILABLE/,
    )
    const convApp = rApp.conversations.get('S-APP-132')
    assert.equal(convApp.snapshot?.wirePrefixKeys?.length, 3, 'appended 132 before 17 must advance snapshot')
    assert.equal(convApp.snapshot?.cursors?.lastStepIdx, 1, 'boundary must stop at appended 132 (idx 1) before 15/17')
    assert.equal(convApp.liveDirty, true)

    const retryApp = await collect(rApp.stream({ model: 'gemini-4-argon', sessionId: 'S-APP-132', tools, messages: deliveredMsgs }))
    assert.equal(retryApp.at(-1)?.reason.kind, 'stop')
    assert.equal(convApp.session?.sessionId, 's-app-132')
    assert.equal(seenPrompts[1], 'Continue from the latest tool results.')
  }

  // 3. Applied knownTools (including Turn 1a toolDelta) restored on proven batch,
  //    AND steer+tools keeps pre-steer cursor matched to pre-steer knownTools (never mixing post-steer cursor).
  {
    const { runtime } = makeRuntime(t, {
      env: { FAKE_AGY_LOG: logFile, FAKE_AGY_REALISTIC_STEPS: '1' },
    })
    const toolA = { name: 'alpha', description: 'A', parameters: { type: 'object' } }
    const toolB = { name: 'beta', description: 'B', parameters: { type: 'object' } }
    const toolC = { name: 'gamma', description: 'C', parameters: { type: 'object' } }

    // Turn 0 establishes [toolA].
    const u0 = { id: 'u0', role: 'user', content: [{ type: 'text', text: 'init' }] }
    const r0 = await collect(
      runtime.stream({ model: 'gemini-4-argon', sessionId: 'S-KNOWN-TOOLS', system: 'Sys.', tools: [toolA], messages: [u0] }),
    )
    const a0 = makeOwnAssistant('a0', r0)
    const sid = runtime.conversations.get('S-KNOWN-TOOLS').session.sessionId

    // Turn 1a adds toolB (applied toolDelta in Turn 1a) and emits INPLACE_CALL alpha + post-tool 503.
    const u1 = {
      id: 'u1',
      role: 'user',
      content: [
        {
          type: 'text',
          text: [
            'INPLACE_CALL alpha {"x":1}',
            'STEP 17 UNAVAILABLE (code 503): Service temporarily unavailable',
            'STOP end_turn',
          ].join('\n'),
        },
      ],
    }
    const r1 = await collect(
      runtime.stream({
        model: 'gemini-4-argon',
        sessionId: 'S-KNOWN-TOOLS',
        system: 'Sys.',
        tools: [toolA, toolB],
        messages: [u0, a0, u1],
      }),
    )
    const tc1 = r1.find((c) => c.type === 'block-end' && c.block.type === 'tool-call')?.block
    assert.ok(tc1)

    // Turn 1b delivers tr1 + adds toolC in steer -> hits 503!
    // In fake-agy, 132(alpha) was still status=9 until deliverToolResult, and steer didn't write 14_2;
    // when preSteerCursors didn't have 132 DONE, it falls back to pre-batch (no dirty mixed cursor).
    // Verify BOTH:
    // (a) Without steer (same [toolA, toolB]): Turn 1b proves batch -> snapshot.knownTools includes toolB (applied, not pre-delta!),
    //     so Turn 1c retry does NOT re-send <harness_tool_update> for beta!
    const deliveredNoSteer = [
      u0,
      a0,
      u1,
      { id: 'a1', role: 'assistant', source: { kind: 'model', provider: 'antigravity-acp' }, content: [tc1] },
      { id: 'tr1', role: 'tool', toolCallId: tc1.id, content: [{ type: 'text', text: 'A_OK' }] },
    ]
    await assert.rejects(
      () =>
        collect(
          runtime.stream({
            model: 'gemini-4-argon',
            sessionId: 'S-KNOWN-TOOLS',
            system: 'Sys.',
            tools: [toolA, toolB],
            messages: deliveredNoSteer,
          }),
        ),
      /503 UNAVAILABLE/,
    )
    const convKT = runtime.conversations.get('S-KNOWN-TOOLS')
    assert.equal(convKT.session.sessionId, sid)
    assert.ok(convKT.snapshot?.knownTools?.beta, 'proven batch must restore applied toolB into knownTools')
    const rRetry = await collect(
      runtime.stream({
        model: 'gemini-4-argon',
        sessionId: 'S-KNOWN-TOOLS',
        system: 'Sys.',
        tools: [toolA, toolB],
        messages: deliveredNoSteer,
      }),
    )
    assert.equal(rRetry.at(-1)?.reason.kind, 'stop')
    const ktLogs = readFileSync(logFile, 'utf8').trim().split('\n').map((l) => JSON.parse(l))
    assert.equal(ktLogs.at(-1).text.includes('beta'), false, 'applied toolB must not be re-sent as tool delta on retry')

    // (b) Steer + toolC delta failing after pre-steer 132 DONE:
    //     Verify pre-steer cursor + preSteerKnownTools (alpha+beta, NOT gamma) are preserved cleanly!
    const homeSteerKt = makeTempDir(t, 'pi-agy-steer-kt-')
    let steerMcp = null
    let steerPromptIdx = 0
    const steerLogs = []
    const rSteerKt = new AntigravityRuntime({
      config: { ...DEFAULT_CONFIG, command: fakeAgy, home: homeSteerKt, requireDoorstop: false, parkSettleMs: 30 },
      spawnAcp: () => {
        const stdin = new PassThrough()
        const stdout = new PassThrough()
        const exited = Promise.withResolvers()
        const sId = 's-steer-kt'
        let db
        let sSeq = 0
        let gSeq = 0
        let firstPromptReqId
        const terminate = () => {
          db?.close()
          stdin.destroy()
          stdout.end()
          exited.resolve({ code: 0, signal: null })
        }
        stdin.on('data', (chunk) => {
          for (const line of String(chunk).split('\n').filter(Boolean)) {
            const req = JSON.parse(line)
            if (req.method === 'initialize') {
              stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { protocolVersion: 1, agentInfo: { name: 'fake', version: '1.5.29' } } })}\n`)
            } else if (req.method === 'session/new') {
              steerMcp = req.params.mcpServers?.[0] ?? null
              const convDir = join(homeSteerKt, 'agy', 'conversations')
              mkdirSync(convDir, { recursive: true })
              db = new DatabaseSync(join(convDir, `${sId}.db`))
              db.exec('CREATE TABLE steps (idx INTEGER PRIMARY KEY, step_type INTEGER NOT NULL, status INTEGER NOT NULL, has_subtrajectory INTEGER NOT NULL DEFAULT 0, metadata BLOB, error_details BLOB, task_details BLOB, step_payload BLOB); CREATE TABLE gen_metadata (idx INTEGER PRIMARY KEY, data BLOB NOT NULL, size INTEGER NOT NULL DEFAULT 0); CREATE TABLE executor_metadata (idx INTEGER PRIMARY KEY, data BLOB NOT NULL);')
              sSeq = 0
              gSeq = 0
              stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { sessionId: sId, configOptions: [] } })}\n`)
            } else if (req.method === 'session/resume') {
              steerMcp = req.params.mcpServers?.[0] ?? null
              const convDir = join(homeSteerKt, 'agy', 'conversations')
              db = new DatabaseSync(join(convDir, `${req.params.sessionId}.db`))
              sSeq = Number(db.prepare('SELECT COALESCE(MAX(idx) + 1, 0) AS n FROM steps').get().n)
              gSeq = Number(db.prepare('SELECT COALESCE(MAX(idx) + 1, 0) AS n FROM gen_metadata').get().n)
              stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { sessionId: req.params.sessionId, configOptions: [] } })}\n`)
            } else if (req.method === 'session/set_config_option') {
              stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { configOptions: [] } })}\n`)
            } else if (req.method === 'session/prompt') {
              steerPromptIdx++
              const text = req.params.prompt.filter((b) => b.type === 'text').map((b) => b.text).join('')
              steerLogs.push(text)
              if (steerPromptIdx === 1) {
                firstPromptReqId = req.id
                // Write 14_1 + pre-completed 132 DONE + pre-steer gen_metadata BEFORE steer arrives.
                db.prepare('INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, step_payload) VALUES (?, 14, 3, 0, ?, ?)').run(sSeq++, strField(12, 'exec-1'), strField(1, text))
                db.prepare('INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, step_payload) VALUES (?, 132, 3, 0, ?, ?)').run(sSeq++, strField(12, 'exec-1'), encodeGenericDone('agy-k1', 'alpha', { x: 1 }, 'PRE_STEER_OK'))
                db.prepare('INSERT INTO gen_metadata (idx, data, size) VALUES (?, ?, 0)').run(gSeq++, Buffer.alloc(0))
                const headers = { 'content-type': 'application/json', accept: 'application/json, text/event-stream' }
                for (const h of steerMcp?.headers ?? []) headers[h.name.toLowerCase()] = h.value
                void fetch(steerMcp.url, {
                  method: 'POST',
                  headers,
                  body: JSON.stringify({ jsonrpc: '2.0', id: 1, method: 'tools/call', params: { name: 'alpha', arguments: { x: 1 }, _meta: { 'antigravity.google/conversation_id': sId } } }),
                }).then(async (res) => {
                  await res.text()
                  const e17 = encodeErr17('UNAVAILABLE (code 503): Service temporarily unavailable')
                  db.prepare('INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, error_details, step_payload) VALUES (?, 17, 7, 0, ?, ?, ?)').run(sSeq++, strField(12, 'exec-2'), e17.det, e17.payload)
                  stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: firstPromptReqId, result: { stopReason: 'end_turn' } })}\n`)
                }).catch(() => {})
              } else if (steerPromptIdx === 2) {
                // Steer arrives: write 14_2 + post-steer gen_metadata (idx 1) and ack prior prompt.
                db.prepare('INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, step_payload) VALUES (?, 14, 3, 0, ?, ?)').run(sSeq++, strField(12, 'exec-2'), strField(1, text))
                db.prepare('INSERT INTO gen_metadata (idx, data, size) VALUES (?, ?, 0)').run(gSeq++, Buffer.alloc(0))
                const oldId = firstPromptReqId
                firstPromptReqId = req.id
                stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: oldId, result: { stopReason: 'end_turn' } })}\n`)
              } else {
                db.prepare('INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, step_payload) VALUES (?, 14, 3, 0, ?, ?)').run(sSeq++, strField(12, 'exec-3'), strField(1, text))
                const ansIdx = sSeq++
                db.prepare('INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, step_payload) VALUES (?, 15, 3, 0, ?, ?)').run(ansIdx, strField(12, 'exec-3'), encodePlanner('STEER_RETRY_OK', 2))
                stdout.write(`${JSON.stringify({ jsonrpc: '2.0', method: 'session/update', params: { sessionId: sId, update: { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'STEER_RETRY_OK' } } } })}\n`)
                stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { stopReason: 'end_turn' } })}\n`)
              }
            } else if (req.method === 'session/close') {
              db?.close()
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
    addCleanup(t, () => rSteerKt.dispose())

    const uS1 = { id: 'us1', role: 'user', content: [{ type: 'text', text: 'run pre-steer' }] }
    const pS1 = await collect(rSteerKt.stream({ model: 'gemini-4-argon', sessionId: 'S-STEER-KT', tools: [toolA, toolB], messages: [uS1] }))
    const tcS1 = pS1.find((c) => c.type === 'block-end' && c.block.type === 'tool-call')?.block
    const steerMsgs = [
      uS1,
      { id: 'as1', role: 'assistant', source: { kind: 'model', provider: 'antigravity-acp' }, content: [tcS1] },
      { id: 'trs1', role: 'tool', toolCallId: tcS1.id, content: [{ type: 'text', text: 'PRE_STEER_OK' }] },
      { id: 'us2', role: 'user', content: [{ type: 'text', text: 'steer with gamma' }] },
    ]
    await assert.rejects(
      () => collect(rSteerKt.stream({ model: 'gemini-4-argon', sessionId: 'S-STEER-KT', tools: [toolA, toolB, toolC], messages: steerMsgs })),
      /503 UNAVAILABLE/,
    )
    const convSK = rSteerKt.conversations.get('S-STEER-KT')
    // Must keep pure pre-steer cursor (lastStepIdx=1, lastGenMetaIdx=0, NOT post-steer gen_metadata idx 1!),
    // pre-steer coverage (3, NOT 4), and pre-steer knownTools (alpha+beta, NOT gamma!).
    assert.equal(convSK.snapshot?.wirePrefixKeys?.length, 3)
    assert.equal(convSK.snapshot?.cursors?.lastStepIdx, 1)
    assert.equal(convSK.snapshot?.cursors?.lastGenMetaIdx, 0)
    assert.equal(convSK.snapshot?.knownTools?.gamma, undefined)
    assert.ok(convSK.snapshot?.knownTools?.alpha && convSK.snapshot?.knownTools?.beta)

    const retrySteer = await collect(
      rSteerKt.stream({ model: 'gemini-4-argon', sessionId: 'S-STEER-KT', tools: [toolA, toolB, toolC], messages: steerMsgs }),
    )
    assert.equal(retrySteer.at(-1)?.reason.kind, 'stop')
    assert.equal(convSK.session?.sessionId, 's-steer-kt')
    assert.match(steerLogs.at(-1), /gamma/)
    assert.match(steerLogs.at(-1), /steer with gamma/)
    assert.equal(steerLogs.at(-1).includes('<conversation_history>'), false)
  }

  // 4. Steer + tools where 132 only appears AFTER 14_2 (cannot prove 2nd 14 contiguous with 14_1+132):
  //    Must fall back to pre-batch snapshot (never a dirty mixed cursor) and recover cleanly on retry.
  {
    const homeSteerFallback = makeTempDir(t, 'pi-agy-steer-fb-')
    let fbMcp = null
    let fbPromptIdx = 0
    const fbPrompts = []
    const rSteerFb = new AntigravityRuntime({
      config: { ...DEFAULT_CONFIG, command: fakeAgy, home: homeSteerFallback, requireDoorstop: false, parkSettleMs: 30 },
      spawnAcp: () => {
        const stdin = new PassThrough()
        const stdout = new PassThrough()
        const exited = Promise.withResolvers()
        let db
        const openDbs = []
        let sSeq = 0
        let gSeq = 0
        let activeSid = null
        let firstReqId
        let sidCount = 0
        const terminate = () => {
          for (const d of openDbs) {
            try { d.close() } catch {}
          }
          stdin.destroy()
          stdout.end()
          exited.resolve({ code: 0, signal: null })
        }
        stdin.on('data', (chunk) => {
          for (const line of String(chunk).split('\n').filter(Boolean)) {
            const req = JSON.parse(line)
            if (req.method === 'initialize') {
              stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { protocolVersion: 1, agentInfo: { name: 'fake', version: '1.5.29' } } })}\n`)
            } else if (req.method === 'session/new') {
              activeSid = `s-fb-${++sidCount}`
              fbMcp = req.params.mcpServers?.[0] ?? null
              const convDir = join(homeSteerFallback, 'agy', 'conversations')
              mkdirSync(convDir, { recursive: true })
              db = new DatabaseSync(join(convDir, `${activeSid}.db`))
              openDbs.push(db)
              db.exec('CREATE TABLE steps (idx INTEGER PRIMARY KEY, step_type INTEGER NOT NULL, status INTEGER NOT NULL, has_subtrajectory INTEGER NOT NULL DEFAULT 0, metadata BLOB, error_details BLOB, task_details BLOB, step_payload BLOB); CREATE TABLE gen_metadata (idx INTEGER PRIMARY KEY, data BLOB NOT NULL, size INTEGER NOT NULL DEFAULT 0); CREATE TABLE executor_metadata (idx INTEGER PRIMARY KEY, data BLOB NOT NULL);')
              sSeq = 0
              gSeq = 0
              stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { sessionId: activeSid, configOptions: [] } })}\n`)
            } else if (req.method === 'session/set_config_option') {
              stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { configOptions: [] } })}\n`)
            } else if (req.method === 'session/prompt') {
              fbPromptIdx++
              const text = req.params.prompt.filter((b) => b.type === 'text').map((b) => b.text).join('')
              fbPrompts.push(text)
              if (fbPromptIdx === 1) {
                firstReqId = req.id
                db.prepare('INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, step_payload) VALUES (?, 14, 3, 0, ?, ?)').run(sSeq++, strField(12, 'exec-1'), strField(1, text))
                db.prepare('INSERT INTO gen_metadata (idx, data, size) VALUES (?, ?, 0)').run(gSeq++, Buffer.alloc(0))
                const headers = { 'content-type': 'application/json', accept: 'application/json, text/event-stream' }
                for (const h of fbMcp?.headers ?? []) headers[h.name.toLowerCase()] = h.value
                void fetch(fbMcp.url, {
                  method: 'POST',
                  headers,
                  body: JSON.stringify({ jsonrpc: '2.0', id: 1, method: 'tools/call', params: { name: 'alpha', arguments: { x: 1 }, _meta: { 'antigravity.google/conversation_id': activeSid } } }),
                }).then(async (res) => {
                  await res.text()
                  // 132 DONE appended AFTER 14_2 (preSteerCursors didn't contain 132), followed by 17 503.
                  db.prepare('INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, step_payload) VALUES (?, 132, 3, 0, ?, ?)').run(sSeq++, strField(12, 'exec-2'), encodeGenericDone('agy-fb1', 'alpha', { x: 1 }, 'FB_OK'))
                  const e17 = encodeErr17('UNAVAILABLE (code 503): Service temporarily unavailable')
                  db.prepare('INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, error_details, step_payload) VALUES (?, 17, 7, 0, ?, ?, ?)').run(sSeq++, strField(12, 'exec-2'), e17.det, e17.payload)
                  stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: firstReqId, result: { stopReason: 'end_turn' } })}\n`)
                }).catch(() => {})
              } else if (fbPromptIdx === 2) {
                db.prepare('INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, step_payload) VALUES (?, 14, 3, 0, ?, ?)').run(sSeq++, strField(12, 'exec-2'), strField(1, text))
                db.prepare('INSERT INTO gen_metadata (idx, data, size) VALUES (?, ?, 0)').run(gSeq++, Buffer.alloc(0))
                const oldId = firstReqId
                firstReqId = req.id
                stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: oldId, result: { stopReason: 'end_turn' } })}\n`)
              } else {
                db.prepare('INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, step_payload) VALUES (?, 14, 3, 0, ?, ?)').run(sSeq++, strField(12, 'exec-3'), strField(1, text))
                db.prepare('INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, step_payload) VALUES (?, 15, 3, 0, ?, ?)').run(sSeq++, strField(12, 'exec-3'), encodePlanner('FB_REBUILT_OK', 2))
                stdout.write(`${JSON.stringify({ jsonrpc: '2.0', method: 'session/update', params: { sessionId: activeSid, update: { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'FB_REBUILT_OK' } } } })}\n`)
                stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { stopReason: 'end_turn' } })}\n`)
              }
            } else if (req.method === 'session/close') {
              db?.close()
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
    addCleanup(t, () => rSteerFb.dispose())

    const toolA = { name: 'alpha', description: 'A', parameters: { type: 'object' } }
    const uF1 = { id: 'uf1', role: 'user', content: [{ type: 'text', text: 'run fb' }] }
    const pF1 = await collect(rSteerFb.stream({ model: 'gemini-4-argon', sessionId: 'S-STEER-FB', tools: [toolA], messages: [uF1] }))
    const tcF1 = pF1.find((c) => c.type === 'block-end' && c.block.type === 'tool-call')?.block
    const fbMsgs = [
      uF1,
      { id: 'af1', role: 'assistant', source: { kind: 'model', provider: 'antigravity-acp' }, content: [tcF1] },
      { id: 'trf1', role: 'tool', toolCallId: tcF1.id, content: [{ type: 'text', text: 'FB_OK' }] },
      { id: 'uf2', role: 'user', content: [{ type: 'text', text: 'steer fb' }] },
    ]
    await assert.rejects(
      () => collect(rSteerFb.stream({ model: 'gemini-4-argon', sessionId: 'S-STEER-FB', tools: [toolA], messages: fbMsgs })),
      /503 UNAVAILABLE/,
    )
    const convFb = rSteerFb.conversations.get('S-STEER-FB')
    assert.equal(convFb.snapshot?.wirePrefixKeys?.length ?? 0, 0, 'unproven 2nd 14 must fall back to pre-batch snapshot, not a dirty mixed cursor')
    assert.equal(rSteerFb.isolatedSids.has('s-fb-1'), true)

    const retryFb = await collect(
      rSteerFb.stream({ model: 'gemini-4-argon', sessionId: 'S-STEER-FB', tools: [toolA], messages: fbMsgs }),
    )
    assert.equal(retryFb.at(-1)?.reason.kind, 'stop')
    assert.match(fbPrompts.at(-1), /FB_OK/)
    assert.match(fbPrompts.at(-1), /steer fb/)
  }
})

test('v0.4 §5/§6: global recovery blockers (timeout, -32603 nested 401/429) do not fall back to session/new; reset cancels blocked plan before prompt', async (t) => {
  const { runtime } = makeRuntime(t)
  const u1 = { id: 'u1', role: 'user', content: [{ type: 'text', text: 'base' }] }
  const c1 = await collect(
    runtime.stream({ model: 'gemini-4-argon', sessionId: 'S-GLOBAL-REC', system: 'Sys.', messages: [u1] }),
  )
  const a1 = makeOwnAssistant('a1', c1)
  const cp1 = captureAnchoredCheckpoint(runtime, 'S-GLOBAL-REC', 'a1', a1)
  assert.ok(cp1)

  const msgs = [u1, a1, { id: 'u2', role: 'user', content: [{ type: 'text', text: 'next' }] }]
  const newSpy = t.mock.method(AcpProcess.prototype, 'newSession')

  // 1. -32603 with nested 401 UNAUTHENTICATED surfaces AUTH without session/new replay.
  await runtime.resetConversation('S-GLOBAL-REC', { preserveArtifacts: true })
  stageCheckpoint(runtime, 'S-GLOBAL-REC', cp1)
  let forkHook = t.mock.method(AcpProcess.prototype, 'forkSession', async () => {
    throw new JsonRpcRemoteError('session/fork', {
      code: -32603,
      message: 'Internal error',
      data: { code: 401, status: 'UNAUTHENTICATED' },
    })
  })
  try {
    await assert.rejects(
      () => collect(runtime.stream({ model: 'gemini-4-argon', sessionId: 'S-GLOBAL-REC', system: 'Sys.', messages: msgs })),
      (err) => err?.code === 'AUTH',
    )
    assert.equal(newSpy.mock.callCount(), 0)
  } finally {
    forkHook.mock.restore()
  }

  // 2. -32603 with nested 429 RESOURCE_EXHAUSTED surfaces RATE_LIMIT without session/new replay.
  stageCheckpoint(runtime, 'S-GLOBAL-REC', cp1)
  forkHook = t.mock.method(AcpProcess.prototype, 'forkSession', async () => {
    throw new JsonRpcRemoteError('session/fork', {
      code: -32603,
      message: 'upstream 429 RESOURCE_EXHAUSTED',
    })
  })
  try {
    await assert.rejects(
      () => collect(runtime.stream({ model: 'gemini-4-argon', sessionId: 'S-GLOBAL-REC', system: 'Sys.', messages: msgs })),
      (err) => err?.code === 'RATE_LIMIT',
    )
    assert.equal(newSpy.mock.callCount(), 0)
  } finally {
    forkHook.mock.restore()
  }

  // 3. Raw JSON-RPC timeout Error on forkSession must surface TIMEOUT without session/new replay.
  stageCheckpoint(runtime, 'S-GLOBAL-REC', cp1)
  forkHook = t.mock.method(AcpProcess.prototype, 'forkSession', async () => {
    throw new Error('session/fork: no response within 120000ms')
  })
  try {
    await assert.rejects(
      () => collect(runtime.stream({ model: 'gemini-4-argon', sessionId: 'S-GLOBAL-REC', system: 'Sys.', messages: msgs })),
      (err) => err?.code === 'TIMEOUT',
    )
    assert.equal(newSpy.mock.callCount(), 0)
  } finally {
    forkHook.mock.restore()
  }

  // 4. resetConversation called while plan is blocked (holding mutex) increments epoch immediately so blocked plan never prompts.
  const ensureEntered = Promise.withResolvers()
  const releaseEnsure = Promise.withResolvers()
  const origEnsure = runtime.ensureProcess.bind(runtime)
  const ensureHook = t.mock.method(runtime, 'ensureProcess', async () => {
    const p = await origEnsure()
    ensureEntered.resolve()
    await releaseEnsure.promise
    return p
  })
  const promptSpy = t.mock.method(AcpProcess.prototype, 'prompt')
  try {
    const blockedDone = assert.rejects(
      () =>
        collect(
          runtime.stream({
            model: 'gemini-4-argon',
            sessionId: 'S-RESET-RACE',
            system: 'Sys.',
            messages: [{ id: 'u1', role: 'user', content: [{ type: 'text', text: 'should not prompt' }] }],
          }),
        ),
      (err) => err?.code === 'ABORTED',
    )
    await ensureEntered.promise
    const resetPromise = runtime.resetConversation('S-RESET-RACE')
    await new Promise((r) => setTimeout(r, 20))
    releaseEnsure.resolve()
    await blockedDone
    await resetPromise
    assert.equal(promptSpy.mock.callCount(), 0, 'blocked plan must abort after reset without calling prompt')
  } finally {
    releaseEnsure.resolve()
    ensureHook.mock.restore()
    promptSpy.mock.restore()
    newSpy.mock.restore()
  }
})

test('v0.4 §6: maxLiveSessions=1 holds slot across ephemeral close, isolation, and uncertain close(false) until exit, and guards post-close truncate/open', async (t) => {
  // 1. Ephemeral close in-flight holds slot against maxLiveSessions=1 until closeSession completes.
  {
    const { runtime } = makeRuntime(t, { config: { maxLiveSessions: 1 } })
    const origClose = AcpProcess.prototype.closeSession
    const closeStarted = Promise.withResolvers()
    const releaseClose = Promise.withResolvers()
    const slowClose = t.mock.method(AcpProcess.prototype, 'closeSession', async function (sid) {
      closeStarted.resolve()
      await releaseClose.promise
      return origClose.call(this, sid)
    })
    try {
      const ephDone = collect(
        runtime.stream({
          model: 'gemini-4-argon',
          ephemeral: true,
          tools: [],
          messages: [{ id: 'e1', role: 'user', content: [{ type: 'text', text: 'eph' }] }],
        }),
      )
      await closeStarted.promise
      await assert.rejects(
        () =>
          collect(
            runtime.stream({
              model: 'gemini-4-argon',
              sessionId: 'S-EPH-SLOT-B',
              system: 'Sys.',
              messages: [{ id: 'b1', role: 'user', content: [{ type: 'text', text: 'blocked' }] }],
            }),
          ),
        (err) => err?.code === 'RATE_LIMIT',
      )
      releaseClose.resolve()
      await ephDone
      const okB = await collect(
        runtime.stream({
          model: 'gemini-4-argon',
          sessionId: 'S-EPH-SLOT-B',
          system: 'Sys.',
          messages: [{ id: 'b1', role: 'user', content: [{ type: 'text', text: 'after eph close' }] }],
        }),
      )
      assert.equal(okB.at(-1)?.reason.kind, 'stop')
    } finally {
      releaseClose.resolve()
      slowClose.mock.restore()
    }
  }

  // 2. Uncertain closeSession(false) on reset holds maxLiveSessions=1 until worker process exits.
  {
    const { runtime } = makeRuntime(t, { config: { maxLiveSessions: 1 } })
    await collect(
      runtime.stream({
        model: 'gemini-4-argon',
        sessionId: 'S-UNCERTAIN-A',
        system: 'Sys.',
        messages: [{ id: 'u1', role: 'user', content: [{ type: 'text', text: 'a' }] }],
      }),
    )
    const procA = runtime.conversations.get('S-UNCERTAIN-A').session.process
    const closeFalse = t.mock.method(AcpProcess.prototype, 'closeSession', async () => false)
    try {
      await runtime.resetConversation('S-UNCERTAIN-A')
      await assert.rejects(
        () =>
          collect(
            runtime.stream({
              model: 'gemini-4-argon',
              sessionId: 'S-UNCERTAIN-B',
              system: 'Sys.',
              messages: [{ id: 'u1', role: 'user', content: [{ type: 'text', text: 'b' }] }],
            }),
          ),
        (err) => err?.code === 'RATE_LIMIT',
      )
      await procA.stopAndWait()
    } finally {
      closeFalse.mock.restore()
    }
    const resB = await collect(
      runtime.stream({
        model: 'gemini-4-argon',
        sessionId: 'S-UNCERTAIN-B',
        system: 'Sys.',
        messages: [{ id: 'u1', role: 'user', content: [{ type: 'text', text: 'after exit' }] }],
      }),
    )
    assert.equal(resB.at(-1)?.reason.kind, 'stop')
  }

  // 3. Isolation during unconfirmed abort holds maxLiveSessions=1 while closeSession is pending, then frees slot.
  {
    const { runtime } = makeRuntime(t, { config: { maxLiveSessions: 1 } })
    const origClose = AcpProcess.prototype.closeSession
    const origPrompt = AcpProcess.prototype.prompt
    const ac = new AbortController()
    const closeStarted = Promise.withResolvers()
    const releaseClose = Promise.withResolvers()
    let abortTimer
    const promptHook = t.mock.method(AcpProcess.prototype, 'prompt', function (sid, blocks) {
      abortTimer = setTimeout(() => ac.abort(), 30)
      return origPrompt.call(this, sid, blocks)
    })
    const cancelNoop = t.mock.method(AcpProcess.prototype, 'cancel', () => {})
    const slowClose = t.mock.method(AcpProcess.prototype, 'closeSession', async function (sid) {
      closeStarted.resolve()
      await releaseClose.promise
      return origClose.call(this, sid)
    })
    try {
      const resA = collect(
        runtime.stream({
          model: 'gemini-4-argon',
          sessionId: 'S-ISO-SLOT-A',
          system: 'Sys.',
          signal: ac.signal,
          messages: [{ id: 'u1', role: 'user', content: [{ type: 'text', text: 'WAIT_CANCEL' }] }],
        }),
      )
      await closeStarted.promise
      await assert.rejects(
        () =>
          collect(
            runtime.stream({
              model: 'gemini-4-argon',
              sessionId: 'S-ISO-SLOT-B',
              system: 'Sys.',
              messages: [{ id: 'u1', role: 'user', content: [{ type: 'text', text: 'blocked' }] }],
            }),
          ),
        (err) => err?.code === 'RATE_LIMIT',
      )
      releaseClose.resolve()
      assert.equal((await resA).at(-1)?.reason.kind, 'aborted')
      const resB = await collect(
        runtime.stream({
          model: 'gemini-4-argon',
          sessionId: 'S-ISO-SLOT-B',
          system: 'Sys.',
          messages: [{ id: 'u1', role: 'user', content: [{ type: 'text', text: 'ok after iso close' }] }],
        }),
      )
      assert.equal(resB.at(-1)?.reason.kind, 'stop')
    } finally {
      if (abortTimer) clearTimeout(abortTimer)
      releaseClose.resolve()
      promptHook.mock.restore()
      cancelNoop.mock.restore()
      slowClose.mock.restore()
    }
  }

  // 4. Epoch/abort check after old close prevents destructive truncate & open, and abort after open never pairs new handle with old snapshot.
  {
    const { runtime, home } = makeRuntime(t)
    const u1 = { id: 'u1', role: 'user', content: [{ type: 'text', text: 'turn 1' }] }
    const c1 = await collect(
      runtime.stream({ model: 'gemini-4-argon', sessionId: 'S-TRUNC-GUARD', system: 'Sys.', messages: [u1] }),
    )
    const a1 = makeOwnAssistant('a1', c1)
    await assert.rejects(
      () =>
        collect(
          runtime.stream({
            model: 'gemini-4-argon',
            sessionId: 'S-TRUNC-GUARD',
            system: 'Sys.',
            messages: [
              u1,
              a1,
              { id: 'u2', role: 'user', content: [{ type: 'text', text: 'SAY dirty\nSTEP 15 dirty\nSTEP 17 unexpected EOF\nSTOP end_turn' }] },
            ],
          }),
        ),
      (err) => err?.code === 'TRANSPORT',
    )
    const conv = runtime.conversations.get('S-TRUNC-GUARD')
    const sid1 = conv.session.sessionId
    const stepBeforeAbort = readSessionCursors(home, sid1).lastStepIdx
    const ac = new AbortController()
    const origClose = AcpProcess.prototype.closeSession
    const closeHook = t.mock.method(AcpProcess.prototype, 'closeSession', async function (sid) {
      const ok = await origClose.call(this, sid)
      ac.abort()
      return ok
    })
    const resumeSpy = t.mock.method(AcpProcess.prototype, 'resumeSession')
    try {
      const abortedRes = await collect(
        runtime.stream({
          model: 'gemini-4-argon',
          sessionId: 'S-TRUNC-GUARD',
          system: 'Sys.',
          signal: ac.signal,
          messages: [u1, a1, { id: 'u2', role: 'user', content: [{ type: 'text', text: 'retry' }] }],
        }),
      )
      assert.equal(abortedRes.at(-1)?.reason.kind, 'aborted')
      assert.equal(resumeSpy.mock.callCount(), 0, 'abort after close must not resume or open')
      assert.equal(readSessionCursors(home, sid1).lastStepIdx, stepBeforeAbort, 'abort after close must not destructively truncate DB')
    } finally {
      closeHook.mock.restore()
      resumeSpy.mock.restore()
    }

    // Abort right after newSession resolves must NOT pair new handle with old snapshot.
    const acInstall = new AbortController()
    const origNew = AcpProcess.prototype.newSession
    let openedNewSid
    const newHook = t.mock.method(AcpProcess.prototype, 'newSession', async function (params, listener, timeoutMs) {
      const res = await origNew.call(this, params, listener, timeoutMs)
      openedNewSid = res.sessionId
      acInstall.abort()
      return res
    })
    try {
      const resInstallAbort = await collect(
        runtime.stream({
          model: 'gemini-4-argon',
          sessionId: 'S-TRUNC-GUARD',
          system: 'Different system',
          signal: acInstall.signal,
          messages: [{ id: 'u3', role: 'user', content: [{ type: 'text', text: 'new' }] }],
        }),
      )
      assert.equal(resInstallAbort.at(-1)?.reason.kind, 'aborted')
      assert.ok(openedNewSid)
      assert.equal(conv.session, undefined, 'aborted-after-open must not leave new handle installed on conv.session')
      assert.equal(hasAnyLiveSessionOwner(home, openedNewSid), false)
    } finally {
      newHook.mock.restore()
    }
  }
})

test('CP3b #273 part2: post-open verification or assertValid failure cleans up unverified handle, holds claim on unconfirmed close, and preserves preexisting source', async (t) => {
  // 1. Fork post-open verification failure (after forkTruncateAndResume completes) detaches/clears/closes
  //    unprotected new fork while preserving preexisting source DB; close(false) isolates with claim held until exit.
  {
    const { runtime, home } = makeRuntime(t)
    const u1 = { id: 'u1', role: 'user', content: [{ type: 'text', text: 'fork src' }] }
    const c1 = await collect(
      runtime.stream({ model: 'gemini-4-argon', sessionId: 'S-POST-FORK', system: 'Sys.', messages: [u1] }),
    )
    const a1 = makeOwnAssistant('a1', c1)
    const cp1 = captureAnchoredCheckpoint(runtime, 'S-POST-FORK', 'a1', a1)
    assert.ok(cp1)
    const srcSid = cp1.acpSessionId
    const srcDb = join(home, 'agy', 'conversations', `${srcSid}.db`)
    await runtime.resetConversation('S-POST-FORK', { preserveArtifacts: true })

    // 1a. Post-open mismatch where closeSession succeeds -> fork DB removed, source DB preserved, claim released.
    stageCheckpoint(runtime, 'S-POST-FORK', cp1)
    const origFork = AcpProcess.prototype.forkSession
    let forkedSid1
    const forkHook1 = t.mock.method(AcpProcess.prototype, 'forkSession', async function (params, listener, timeout) {
      const res = await origFork.call(this, params, listener, timeout)
      forkedSid1 = res.sessionId
      const db = new DatabaseSync(join(home, 'agy', 'conversations', `${forkedSid1}.db`))
      try {
        db.prepare('INSERT INTO steps (idx, step_type, status, has_subtrajectory, step_payload) VALUES (99, 15, 3, 0, ?)').run(Buffer.alloc(0))
      } finally {
        db.close()
      }
      return res
    })
    // Trigger cursor mismatch AFTER forkTruncateAndResume completes by mutating forked DB right after resumeSession.
    const origResume = AcpProcess.prototype.resumeSession
    const resumeHook1 = t.mock.method(AcpProcess.prototype, 'resumeSession', async function (params, listener, timeout) {
      const res = await origResume.call(this, params, listener, timeout)
      if (params.sessionId === forkedSid1) {
        const db = new DatabaseSync(join(home, 'agy', 'conversations', `${forkedSid1}.db`))
        try {
          db.prepare('INSERT INTO steps (idx, step_type, status, has_subtrajectory, step_payload) VALUES (100, 15, 3, 0, ?)').run(Buffer.alloc(0))
        } finally {
          db.close()
        }
      }
      return res
    })
    try {
      await collect(
        runtime.stream({
          model: 'gemini-4-argon',
          sessionId: 'S-POST-FORK',
          system: 'Sys.',
          messages: [u1, a1, { id: 'u2', role: 'user', content: [{ type: 'text', text: 'fallback' }] }],
        }),
      )
      assert.ok(forkedSid1 && forkedSid1 !== srcSid)
      assert.equal(existsSync(srcDb), true, 'preexisting fork source DB must be preserved')
      assert.equal(existsSync(join(home, 'agy', 'conversations', `${forkedSid1}.db`)), false, 'unprotected failed new fork DB must be removed')
      assert.equal(hasAnyLiveSessionOwner(home, forkedSid1), false)
    } finally {
      forkHook1.mock.restore()
      resumeHook1.mock.restore()
    }

    // 1b. Post-open mismatch on fork where closeSession(forkedSid) returns false -> isolated with claim held until exit, then cleaned.
    await runtime.resetConversation('S-POST-FORK', { preserveArtifacts: true })
    stageCheckpoint(runtime, 'S-POST-FORK', cp1)
    let forkedSid2
    const forkHook2 = t.mock.method(AcpProcess.prototype, 'forkSession', async function (params, listener, timeout) {
      const res = await origFork.call(this, params, listener, timeout)
      forkedSid2 = res.sessionId
      return res
    })
    const origClose = AcpProcess.prototype.closeSession
    const closeHook2 = t.mock.method(AcpProcess.prototype, 'closeSession', async function (sid) {
      if (sid === forkedSid2) return false
      return origClose.call(this, sid)
    })
    // Mutate forkedSid2 cursors right before openSessionWithTenant returns (via touch/resume hook or openSessionWithTenant)
    const origOpenWithTenant = runtime.openSessionWithTenant.bind(runtime)
    const openHook2 = t.mock.method(runtime, 'openSessionWithTenant', async function (conv, proc, opts) {
      await origOpenWithTenant(conv, proc, opts)
      if (forkedSid2 && conv.session?.sessionId === forkedSid2) {
        const db = new DatabaseSync(join(home, 'agy', 'conversations', `${forkedSid2}.db`))
        try {
          db.prepare('INSERT INTO steps (idx, step_type, status, has_subtrajectory, step_payload) VALUES (101, 15, 3, 0, ?)').run(Buffer.alloc(0))
        } finally {
          db.close()
        }
      }
    })
    try {
      await collect(
        runtime.stream({
          model: 'gemini-4-argon',
          sessionId: 'S-POST-FORK',
          system: 'Sys.',
          messages: [u1, a1, { id: 'u2b', role: 'user', content: [{ type: 'text', text: 'fallback 2' }] }],
        }),
      )
      assert.ok(forkedSid2)
      assert.equal(runtime.isolatedSids.has(forkedSid2), true, 'unconfirmed close of failed post-open fork must isolate')
      assert.equal(hasAnyLiveSessionOwner(home, forkedSid2), true, 'claim must stay held until process exits')
      assert.equal(existsSync(join(home, 'agy', 'conversations', `${forkedSid2}.db`)), true, 'must not delete DB while still claimed')
      assert.equal(existsSync(srcDb), true, 'preexisting source DB must be preserved')
    } finally {
      forkHook2.mock.restore()
      closeHook2.mock.restore()
      openHook2.mock.restore()
    }
    await runtime.dispose({ preserveArtifacts: true })
    assert.equal(existsSync(join(home, 'agy', 'conversations', `${forkedSid2}.db`)), false, 'deferred new fork DB removed after exit')
    assert.equal(existsSync(srcDb), true, 'preexisting source DB still preserved on preserveArtifacts: true')
  }

  // 2. Dormant resume and in-place rollback post-open rejection (incl close(false) and epoch reset)
  //    detach/clear/close or isolate with claim held, and NEVER delete preexisting source DB.
  {
    const { runtime, home } = makeRuntime(t)
    const u1 = { id: 'u1', role: 'user', content: [{ type: 'text', text: 'dormant src' }] }
    const c1 = await collect(
      runtime.stream({ model: 'gemini-4-argon', sessionId: 'S-POST-DORMANT', system: 'Sys.', messages: [u1] }),
    )
    const a1 = makeOwnAssistant('a1', c1)
    const conv = runtime.conversations.get('S-POST-DORMANT')
    const dormantSid = conv.session.sessionId
    const dormantDb = join(home, 'agy', 'conversations', `${dormantSid}.db`)
    await runtime.parkOrCloseIdleSession(conv)
    assert.equal(existsSync(dormantDb), true)

    // Epoch reset right after openSessionWithTenant opens dormant_resume (before post-open checks finish):
    // must detach, clear conv.session, close/release claim, and preserve preexisting dormantDb!
    const origOpen = runtime.openSessionWithTenant.bind(runtime)
    let bumped = false
    const openBump = t.mock.method(runtime, 'openSessionWithTenant', async function (c, p, opts) {
      await origOpen(c, p, opts)
      if (!bumped && c.session?.sessionId === dormantSid) {
        bumped = true
        c.epoch++
      }
    })
    try {
      await assert.rejects(
        () =>
          collect(
            runtime.stream({
              model: 'gemini-4-argon',
              sessionId: 'S-POST-DORMANT',
              system: 'Sys.',
              messages: [u1, a1, { id: 'u2', role: 'user', content: [{ type: 'text', text: 'epoch race' }] }],
            }),
          ),
        (err) => err?.code === 'ABORTED',
      )
      assert.equal(conv.session, undefined, 'epoch-invalidated dormant session must not remain in conv.session')
      assert.equal(hasAnyLiveSessionOwner(home, dormantSid), false, 'closed dormant session must release claim')
      assert.equal(existsSync(dormantDb), true, 'preexisting dormant source DB must be preserved on post-open epoch reset')
    } finally {
      openBump.mock.restore()
    }

    // In-place rollback post-open verification failure with closeSession returning false:
    // isolates, keeps claim held until proc exits, clears conv.session, and preserves source DB even after exit.
    await collect(
      runtime.stream({
        model: 'gemini-4-argon',
        sessionId: 'S-POST-INPLACE',
        system: 'Sys.',
        messages: [{ id: 'u1', role: 'user', content: [{ type: 'text', text: 'in-place ok' }] }],
      }),
    )
    await assert.rejects(
      () =>
        collect(
          runtime.stream({
            model: 'gemini-4-argon',
            sessionId: 'S-POST-INPLACE',
            system: 'Sys.',
            messages: [
              { id: 'u1', role: 'user', content: [{ type: 'text', text: 'in-place ok' }] },
              {
                id: 'u2',
                role: 'user',
                content: [{ type: 'text', text: 'SAY dirty\nSTEP 15 dirty\nSTEP 17 unexpected EOF\nSTOP end_turn' }],
              },
            ],
          }),
        ),
      (err) => err?.code === 'TRANSPORT',
    )
    const convInPlace = runtime.conversations.get('S-POST-INPLACE')
    const inPlaceSid = convInPlace.session.sessionId
    const inPlaceDb = join(home, 'agy', 'conversations', `${inPlaceSid}.db`)
    const procInPlace = convInPlace.session.process
    const origClose2 = AcpProcess.prototype.closeSession
    let postOpenPhase = false
    const closeFalseInPlace = t.mock.method(AcpProcess.prototype, 'closeSession', async function (sid) {
      if (postOpenPhase && sid === inPlaceSid) return false
      return origClose2.call(this, sid)
    })
    const origOpen2 = runtime.openSessionWithTenant.bind(runtime)
    let injectedInPlace = false
    const openMutateInPlace = t.mock.method(runtime, 'openSessionWithTenant', async function (c, p, opts) {
      await origOpen2(c, p, opts)
      if (!injectedInPlace && c.session?.sessionId === inPlaceSid) {
        injectedInPlace = true
        postOpenPhase = true
        const db = new DatabaseSync(inPlaceDb)
        try {
          db.prepare('INSERT INTO steps (idx, step_type, status, has_subtrajectory, step_payload) VALUES (98, 15, 3, 0, ?)').run(Buffer.alloc(0))
        } finally {
          db.close()
        }
      }
    })
    try {
      await collect(
        runtime.stream({
          model: 'gemini-4-argon',
          sessionId: 'S-POST-INPLACE',
          system: 'Sys.',
          messages: [
            { id: 'u1', role: 'user', content: [{ type: 'text', text: 'in-place ok' }] },
            { id: 'u2', role: 'user', content: [{ type: 'text', text: 'retry' }] },
          ],
        }),
      )
      assert.equal(injectedInPlace, true)
      assert.equal(runtime.isolatedSids.has(inPlaceSid), true, 'unconfirmed close of rejected in-place session must isolate')
      assert.equal(hasAnyLiveSessionOwner(home, inPlaceSid), true, 'unconfirmed close must hold claim until exit')
      assert.equal(existsSync(inPlaceDb), true, 'must not delete DB while still claimed')
      assert.equal(procInPlace.listeners.has(inPlaceSid), false, 'listener must be detached')
      assert.notEqual(convInPlace.session?.sessionId, inPlaceSid)
    } finally {
      postOpenPhase = false
      closeFalseInPlace.mock.restore()
      openMutateInPlace.mock.restore()
    }
    await runtime.dispose({ preserveArtifacts: true })
    assert.equal(existsSync(inPlaceDb), false, 'superseded uncheckpointed DB is deferred-cleaned only after process exit')
  }

  // 3. Abort/epoch reset right after establishSession returns cleans up newly created session and artifacts.
  {
    const { runtime, home } = makeRuntime(t)
    const conv = runtime.getOrCreateConversation('S-EST-ABORT', false)
    const origEstablish = runtime.establishSession.bind(runtime)
    let newEstSid
    const estHook = t.mock.method(runtime, 'establishSession', async function (...args) {
      await origEstablish(...args)
      newEstSid = conv.session?.sessionId
      conv.epoch++
    })
    try {
      await assert.rejects(
        () =>
          collect(
            runtime.stream({
              model: 'gemini-4-argon',
              sessionId: 'S-EST-ABORT',
              system: 'Sys.',
              messages: [{ id: 'u1', role: 'user', content: [{ type: 'text', text: 'est abort' }] }],
            }),
          ),
        (err) => err?.code === 'ABORTED',
      )
      assert.ok(newEstSid)
      assert.equal(conv.session, undefined, 'epoch-invalidated establishSession must not remain in conv.session')
      assert.equal(hasAnyLiveSessionOwner(home, newEstSid), false)
      assert.equal(existsSync(join(home, 'agy', 'conversations', `${newEstSid}.db`)), false)
    } finally {
      estHook.mock.restore()
    }
  }

  // 4. True post-open mismatch (via AcpProcess.prototype.resumeSession, no openSessionWithTenant mock)
  //    on longer branch B while live session A was active cannot leave B used as A.
  {
    const logDir = makeTempDir(t, 'pi-agy-true-postopen-')
    const logFile = join(logDir, 'prompts.jsonl')
    const { runtime, home } = makeRuntime(t, { env: { FAKE_AGY_LOG: logFile } })

    const u1 = { id: 'u1', role: 'user', content: [{ type: 'text', text: 'turn A' }] }
    const c1 = await collect(
      runtime.stream({ model: 'gemini-4-argon', sessionId: 'S-B-VS-A', system: 'Sys.', messages: [u1] }),
    )
    const a1 = makeOwnAssistant('a1', c1)
    const sidA = runtime.conversations.get('S-B-VS-A').session.sessionId

    // Create a longer checkpoint B (2 turns) on the same runtime.
    const u2 = { id: 'u2', role: 'user', content: [{ type: 'text', text: 'turn B' }] }
    const c2 = await collect(
      runtime.stream({ model: 'gemini-4-argon', sessionId: 'S-B-VS-A', system: 'Sys.', messages: [u1, a1, u2] }),
    )
    const a2 = makeOwnAssistant('a2', c2)
    const cpLongerB = captureAnchoredCheckpoint(runtime, 'S-B-VS-A', 'a2', a2)
    assert.ok(cpLongerB)
    const sidB = cpLongerB.acpSessionId
    // Advance sidB one more turn past cpLongerB so forking cpLongerB triggers truncate + AcpProcess.resumeSession.
    await collect(
      runtime.stream({
        model: 'gemini-4-argon',
        sessionId: 'S-B-VS-A',
        system: 'Sys.',
        messages: [u1, a1, u2, a2, { id: 'u2-extra', role: 'user', content: [{ type: 'text', text: 'extra turn past cpB' }] }],
      }),
    )

    // Start a fresh live session A' covering Turn 1 only, while staging longer branch B whose resume mutates DB post-open.
    await runtime.resetConversation('S-B-VS-A', { preserveArtifacts: true })
    await collect(
      runtime.stream({ model: 'gemini-4-argon', sessionId: 'S-B-VS-A', system: 'Sys.', messages: [u1] }),
    )
    const liveA = runtime.conversations.get('S-B-VS-A').session.sessionId
    assert.notEqual(liveA, sidB)
    stageCheckpoint(runtime, 'S-B-VS-A', cpLongerB)

    const origResume = AcpProcess.prototype.resumeSession
    let mutatedForkSid
    const resumeMutateReal = t.mock.method(AcpProcess.prototype, 'resumeSession', async function (params, listener, timeout) {
      const res = await origResume.call(this, params, listener, timeout)
      if (params.sessionId !== liveA && params.sessionId !== sidA && params.sessionId !== sidB) {
        mutatedForkSid = params.sessionId
        const db = new DatabaseSync(join(home, 'agy', 'conversations', `${mutatedForkSid}.db`))
        try {
          db.prepare('INSERT INTO steps (idx, step_type, status, has_subtrajectory, step_payload) VALUES (99, 15, 3, 0, ?)').run(Buffer.alloc(0))
        } finally {
          db.close()
        }
      }
      return res
    })
    try {
      const out = await collect(
        runtime.stream({
          model: 'gemini-4-argon',
          sessionId: 'S-B-VS-A',
          system: 'Sys.',
          messages: [u1, a1, u2, a2, { id: 'u3', role: 'user', content: [{ type: 'text', text: 'after longer mismatch' }] }],
        }),
      )
      assert.equal(out.at(-1)?.reason.kind, 'stop')
      assert.ok(mutatedForkSid)
      const finalSid = runtime.conversations.get('S-B-VS-A').session.sessionId
      assert.equal(finalSid, liveA, 'rejected longer fork B must fall back to resuming live A')
      assert.notEqual(finalSid, mutatedForkSid, 'rejected longer fork B must never be used as live A')
      assert.equal(existsSync(join(home, 'agy', 'conversations', `${mutatedForkSid}.db`)), false, 'rejected new fork DB must be cleaned')
      assert.equal(existsSync(join(home, 'agy', 'conversations', `${sidB}.db`)), true, 'preexisting source B must be preserved')
      const logs = readFileSync(logFile, 'utf8').trim().split('\n').map((l) => JSON.parse(l))
      assert.equal(logs.some((e) => e.session === mutatedForkSid), false, 'must never prompt rejected fork B')
      assert.equal(logs.at(-1).session, liveA, 'resumed turn must prompt liveA')
      assert.equal(logs.at(-1).text.includes('turn A'), false, 'resumed liveA must not replay covered u1')
      assert.equal(logs.at(-1).text.includes('turn B'), true, 'resumed liveA must include uncovered u2')
      assert.equal(logs.at(-1).text.includes('after longer mismatch'), true, 'resumed liveA must include u3')
    } finally {
      resumeMutateReal.mock.restore()
    }
  }
})

test('CP3b #279 part4: pre-dispatch rechecks catch late update during model config, delayed 14/15 after 503 no_new_steps, and max_tokens continuation invalidation', async (t) => {
  // 1. Late update while awaiting selectModelAndEffort isolates old session; startSegment never prompts detached SID and replans cleanly.
  {
    const logDir = makeTempDir(t, 'pi-agy-late-cfg-')
    const logFile = join(logDir, 'prompts.jsonl')
    const { runtime } = makeRuntime(t, { env: { FAKE_AGY_LOG: logFile } })
    const u1 = { id: 'u1', role: 'user', content: [{ type: 'text', text: 'turn 1' }] }
    const c1 = await collect(
      runtime.stream({ model: 'gemini-4-argon', sessionId: 'S-LATE-CFG', system: 'Sys.', messages: [u1] }),
    )
    const a1 = makeOwnAssistant('a1', c1)
    const cp1 = captureAnchoredCheckpoint(runtime, 'S-LATE-CFG', 'a1', a1)
    assert.ok(cp1)
    stageCheckpoint(runtime, 'S-LATE-CFG', cp1)
    const conv = runtime.conversations.get('S-LATE-CFG')
    const sid1 = conv.session.sessionId
    const proc1 = conv.session.process

    const origSetConfig = AcpProcess.prototype.setConfigOption
    let injectedLate = false
    const cfgHook = t.mock.method(AcpProcess.prototype, 'setConfigOption', async function (sid, cfgId, val, onOptions) {
      if (!injectedLate && sid === sid1 && cfgId === 'model') {
        injectedLate = true
        proc1.onNotification('session/update', {
          sessionId: sid1,
          update: { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'LATE_DURING_CFG' } },
        })
      }
      return origSetConfig.call(this, sid, cfgId, val, onOptions)
    })
    const promptSpy = t.mock.method(AcpProcess.prototype, 'prompt')
    try {
      const c2 = await collect(
        runtime.stream({
          model: 'gemini-4-neon',
          sessionId: 'S-LATE-CFG',
          system: 'Sys.',
          messages: [u1, a1, { id: 'u2', role: 'user', content: [{ type: 'text', text: 'after late cfg' }] }],
        }),
      )
      assert.equal(c2.at(-1)?.reason.kind, 'stop')
      assert.equal(promptSpy.mock.calls.some((call) => call.arguments[0] === sid1), false, 'must never prompt detached sid1')
      const sid2 = conv.session.sessionId
      assert.ok(sid2 && sid2 !== sid1)
      const logs = readFileSync(logFile, 'utf8').trim().split('\n').map((l) => JSON.parse(l))
      assert.equal(logs.at(-1).session, sid2)
      assert.equal(logs.at(-1).text.includes('<conversation_history>'), false, 'replanned turn should fork clean cp1')
    } finally {
      cfgHook.mock.restore()
      promptSpy.mock.restore()
    }
  }

  // 2. 503 with no_new_steps keeps live_fast eligible, then delayed 14/15 steps written before retry triggers rollback instead of committing delayed steps.
  {
    const logDir = makeTempDir(t, 'pi-agy-delayed-1415-')
    const logFile = join(logDir, 'prompts.jsonl')
    const { runtime, home } = makeRuntime(t, { env: { FAKE_AGY_LOG: logFile } })
    const u1 = { id: 'u1', role: 'user', content: [{ type: 'text', text: 'clean 1' }] }
    const c1 = await collect(
      runtime.stream({ model: 'gemini-4-argon', sessionId: 'S-DELAYED-1415', system: 'Sys.', messages: [u1] }),
    )
    const a1 = makeOwnAssistant('a1', c1)
    const conv = runtime.conversations.get('S-DELAYED-1415')
    const sid1 = conv.session.sessionId
    const step1 = readSessionCursors(home, sid1).lastStepIdx

    // Simulate 503 with no_new_steps (RPC 503 error, DB untouched at step1).
    const origPrompt = AcpProcess.prototype.prompt
    let fail503Once = true
    const prompt503Hook = t.mock.method(AcpProcess.prototype, 'prompt', async function (sid, blocks) {
      if (fail503Once) {
        fail503Once = false
        throw new JsonRpcRemoteError('session/prompt', {
          code: -32603,
          message: 'UNAVAILABLE (code 503)',
          data: { code: 503, status: 'UNAVAILABLE' },
        })
      }
      return origPrompt.call(this, sid, blocks)
    })
    try {
      await assert.rejects(
        () =>
          collect(
            runtime.stream({
              model: 'gemini-4-argon',
              sessionId: 'S-DELAYED-1415',
              system: 'Sys.',
              messages: [u1, a1, { id: 'u2', role: 'user', content: [{ type: 'text', text: 'u2 fail' }] }],
            }),
          ),
        (err) => err?.code === 'SERVER',
      )
    } finally {
      prompt503Hook.mock.restore()
    }
    assert.equal(conv.liveDirty, false)

    // Delayed 14/15 steps from the failed 503 land on disk before Turn 3 retry dispatches prompt.
    const db = new DatabaseSync(join(home, 'agy', 'conversations', `${sid1}.db`))
    try {
      db.prepare('INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, step_payload) VALUES (?, 14, 3, 0, zeroblob(0), ?)').run(
        step1 + 1,
        Buffer.from('DELAYED_14_LEAK', 'utf8'),
      )
      db.prepare('INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, step_payload) VALUES (?, 15, 3, 0, zeroblob(0), ?)').run(
        step1 + 2,
        Buffer.from('DELAYED_15_LEAK', 'utf8'),
      )
    } finally {
      db.close()
    }

    const c3 = await collect(
      runtime.stream({
        model: 'gemini-4-argon',
        sessionId: 'S-DELAYED-1415',
        system: 'Sys.',
        messages: [u1, a1, { id: 'u2', role: 'user', content: [{ type: 'text', text: 'u2 clean retry' }] }],
      }),
    )
    assert.equal(c3.at(-1)?.reason.kind, 'stop')
    // Verify delayed 14/15 were truncated (replaced by u2 clean retry, NOT committed ahead of u2).
    const dbAfter = new DatabaseSync(join(home, 'agy', 'conversations', `${sid1}.db`))
    try {
      const payloads = dbAfter.prepare('SELECT step_payload FROM steps ORDER BY idx ASC').all().map((r) => String(r.step_payload))
      assert.equal(payloads.some((p) => p.includes('DELAYED_14_LEAK') || p.includes('DELAYED_15_LEAK')), false, 'delayed 14/15 must be truncated, not committed')
    } finally {
      dbAfter.close()
    }
  }

  // 3. max_tokens continuation honors invalidation (epoch change / out-of-order / detached session) and never dispatches CONTINUE_PROMPT.
  {
    const { runtime } = makeRuntime(t)
    const origPrompt = AcpProcess.prototype.prompt
    let promptCalls = 0
    const promptMaxHook = t.mock.method(AcpProcess.prototype, 'prompt', async function (sid, blocks) {
      promptCalls++
      if (promptCalls === 1) {
        this.listeners.get(sid)?.onUpdate({
          sessionUpdate: 'agent_message_chunk',
          content: { type: 'text', text: 'part 1 ' },
        })
        // Invalidate epoch right as max_tokens returns so continuation MUST NOT dispatch!
        const conv = runtime.conversations.get('S-MAX-INV')
        if (conv) conv.epoch++
        return { stopReason: 'max_tokens' }
      }
      return origPrompt.call(this, sid, blocks)
    })
    try {
      await assert.rejects(
        () =>
          collect(
            runtime.stream({
              model: 'gemini-4-argon',
              sessionId: 'S-MAX-INV',
              system: 'Sys.',
              messages: [{ id: 'u1', role: 'user', content: [{ type: 'text', text: 'SAY hi\nSTOP max_tokens' }] }],
            }),
          ),
        (err) => err?.code === 'ABORTED',
      )
      assert.equal(promptCalls, 1, 'max_tokens continuation must not dispatch CONTINUE_PROMPT after invalidation')
    } finally {
      promptMaxHook.mock.restore()
    }
  }
})

test('CP3b r3 Neon #320: late update during/before config awaits in-flight closeSession under maxLiveSessions=1 without RATE_LIMIT or ownership_blocked', async (t) => {
  // 1. Late session/update injected AFTER setConfigOption resolves, with delayed closeSession and maxLiveSessions=1.
  {
    const logDir = makeTempDir(t, 'pi-agy-late-cfg-delay-')
    const logFile = join(logDir, 'prompts.jsonl')
    const { runtime } = makeRuntime(t, {
      config: { maxLiveSessions: 1 },
      env: { FAKE_AGY_LOG: logFile },
    })
    const u1 = { id: 'u1', role: 'user', content: [{ type: 'text', text: 'turn 1 cfg delay' }] }
    const c1 = await collect(
      runtime.stream({ model: 'gemini-4-argon', sessionId: 'S-LATE-CFG-1', system: 'Sys.', messages: [u1] }),
    )
    const a1 = makeOwnAssistant('a1', c1)
    const cp1 = captureAnchoredCheckpoint(runtime, 'S-LATE-CFG-1', 'a1', a1)
    assert.ok(cp1)
    stageCheckpoint(runtime, 'S-LATE-CFG-1', cp1)
    const conv = runtime.conversations.get('S-LATE-CFG-1')
    const sid1 = conv.session.sessionId
    const proc1 = conv.session.process

    const events = []
    const origSetConfig = AcpProcess.prototype.setConfigOption
    const origClose = AcpProcess.prototype.closeSession
    const origFork = AcpProcess.prototype.forkSession
    let injectedLate = false
    const cfgHook = t.mock.method(AcpProcess.prototype, 'setConfigOption', async function (sid, cfgId, val, onOptions) {
      const res = await origSetConfig.call(this, sid, cfgId, val, onOptions)
      if (!injectedLate && sid === sid1 && cfgId === 'model') {
        injectedLate = true
        events.push('cfg:sent')
        proc1.onNotification('session/update', {
          sessionId: sid1,
          update: { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'LATE_AFTER_CFG' } },
        })
      }
      return res
    })
    const closeHook = t.mock.method(AcpProcess.prototype, 'closeSession', async function (sid) {
      if (sid === sid1) {
        events.push('close:start')
        await new Promise((r) => setTimeout(r, 80))
        const closed = await origClose.call(this, sid)
        events.push('close:end')
        return closed
      }
      return origClose.call(this, sid)
    })
    const forkHook = t.mock.method(AcpProcess.prototype, 'forkSession', async function (params, listener, timeout) {
      events.push('fork:start')
      return origFork.call(this, params, listener, timeout)
    })
    const promptSpy = t.mock.method(AcpProcess.prototype, 'prompt')
    try {
      const c2 = await collect(
        runtime.stream({
          model: 'gemini-4-neon',
          sessionId: 'S-LATE-CFG-1',
          system: 'Sys.',
          messages: [u1, a1, { id: 'u2', role: 'user', content: [{ type: 'text', text: 'after delayed cfg close' }] }],
        }),
      )
      assert.equal(c2.at(-1)?.reason.kind, 'stop')
      assert.equal(injectedLate, true)
      assert.equal(promptSpy.mock.calls.some((call) => call.arguments[0] === sid1), false, 'must never prompt detached sid1')
      const closeEndIdx = events.indexOf('close:end')
      const forkStartIdx = events.indexOf('fork:start')
      assert.ok(closeEndIdx >= 0 && forkStartIdx >= 0, `expected close:end and fork:start in ${events.join(',')}`)
      assert.ok(closeEndIdx < forkStartIdx, `replan must await closeSession before forkSession (${events.join(',')})`)
      const sid2 = conv.session.sessionId
      assert.ok(sid2 && sid2 !== sid1)
      const logs = readFileSync(logFile, 'utf8').trim().split('\n').map((l) => JSON.parse(l))
      assert.equal(logs.at(-1).session, sid2)
      assert.equal(logs.at(-1).text.includes('<conversation_history>'), false, 'must fork clean cp1 without ownership_blocked full replay')
    } finally {
      cfgHook.mock.restore()
      closeHook.mock.restore()
      forkHook.mock.restore()
      promptSpy.mock.restore()
    }
  }

  // 2. Late idle session/update between turns with delayed closeSession and maxLiveSessions=1 awaits in-flight close at start of recovery.
  {
    const logDir = makeTempDir(t, 'pi-agy-late-idle-delay-')
    const logFile = join(logDir, 'prompts.jsonl')
    const { runtime } = makeRuntime(t, {
      config: { maxLiveSessions: 1 },
      env: { FAKE_AGY_LOG: logFile },
    })
    const u1 = { id: 'u1', role: 'user', content: [{ type: 'text', text: 'turn 1 idle delay' }] }
    const c1 = await collect(
      runtime.stream({ model: 'gemini-4-argon', sessionId: 'S-LATE-IDLE-1', system: 'Sys.', messages: [u1] }),
    )
    const a1 = makeOwnAssistant('a1', c1)
    const cp1 = captureAnchoredCheckpoint(runtime, 'S-LATE-IDLE-1', 'a1', a1)
    assert.ok(cp1)
    stageCheckpoint(runtime, 'S-LATE-IDLE-1', cp1)
    const conv = runtime.conversations.get('S-LATE-IDLE-1')
    const sid1 = conv.session.sessionId
    const proc1 = conv.session.process

    const events = []
    const origClose = AcpProcess.prototype.closeSession
    const origFork = AcpProcess.prototype.forkSession
    const closeHook = t.mock.method(AcpProcess.prototype, 'closeSession', async function (sid) {
      if (sid === sid1) {
        events.push('close:start')
        await new Promise((r) => setTimeout(r, 80))
        const closed = await origClose.call(this, sid)
        events.push('close:end')
        return closed
      }
      return origClose.call(this, sid)
    })
    const forkHook = t.mock.method(AcpProcess.prototype, 'forkSession', async function (params, listener, timeout) {
      events.push('fork:start')
      return origFork.call(this, params, listener, timeout)
    })
    try {
      proc1.onNotification('session/update', {
        sessionId: sid1,
        update: { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'LATE_IDLE' } },
      })
      const c2 = await collect(
        runtime.stream({
          model: 'gemini-4-argon',
          sessionId: 'S-LATE-IDLE-1',
          system: 'Sys.',
          messages: [u1, a1, { id: 'u2', role: 'user', content: [{ type: 'text', text: 'after idle late update' }] }],
        }),
      )
      assert.equal(c2.at(-1)?.reason.kind, 'stop')
      const closeEndIdx = events.indexOf('close:end')
      const forkStartIdx = events.indexOf('fork:start')
      assert.ok(closeEndIdx >= 0 && forkStartIdx >= 0, `expected close:end and fork:start in ${events.join(',')}`)
      assert.ok(closeEndIdx < forkStartIdx, `recovery must await idle closeSession before forkSession (${events.join(',')})`)
      const logs = readFileSync(logFile, 'utf8').trim().split('\n').map((l) => JSON.parse(l))
      assert.equal(logs.at(-1).text.includes('<conversation_history>'), false, 'must fork clean cp1 without ownership_blocked full replay')
    } finally {
      closeHook.mock.restore()
      forkHook.mock.restore()
    }
  }
})

test('CP3b r3 Neon #320: non-dormant branch B winning over dormant D deletes superseded resumableSessions entry and unblocks preservedLive/prevLive parking', async (t) => {
  // 1. Uncheckpointed dormant D superseded by non-dormant branch B -> D removed & cleaned, source B preserved,
  //    and subsequent preservedLive (:4765) + prevLive (:4845) can park in resumableSessions.
  {
    const logDir = makeTempDir(t, 'pi-agy-branch-wins-dormant-')
    const logFile = join(logDir, 'prompts.jsonl')
    const { runtime, home } = makeRuntime(t, { env: { FAKE_AGY_LOG: logFile } })

    const u1 = { id: 'u1', role: 'user', content: [{ type: 'text', text: 'turn 1 common' }] }
    const c1 = await collect(
      runtime.stream({ model: 'gemini-4-argon', sessionId: 'S-WIN-DORMANT', system: 'Sys.', messages: [u1] }),
    )
    const a1 = makeOwnAssistant('a1', c1)
    const conv = runtime.conversations.get('S-WIN-DORMANT')
    const sidD = conv.session.sessionId
    const dbD = join(home, 'agy', 'conversations', `${sidD}.db`)
    // Clear in-memory lastCleanCheckpoint so D represents an uncheckpointed dormant session.
    conv.lastCleanCheckpoint = undefined
    conv.lastCleanSnapshot = undefined
    await runtime.parkOrCloseIdleSession(conv)
    assert.equal(runtime.resumableSessions.get('S-WIN-DORMANT')?.snapshot.acpSessionId, sidD)
    assert.equal(existsSync(dbD), true)

    // Create longer branch B (2 turns) on an auxiliary conversation, then reset it preserving artifacts.
    const u2 = { id: 'u2', role: 'user', content: [{ type: 'text', text: 'turn 2 branch B' }] }
    const c2 = await collect(
      runtime.stream({ model: 'gemini-4-argon', sessionId: 'S-AUX-B', system: 'Sys.', messages: [u1, a1, u2] }),
    )
    const a2 = makeOwnAssistant('a2', c2)
    const cpB = captureAnchoredCheckpoint(runtime, 'S-AUX-B', 'a2', a2)
    assert.ok(cpB)
    const sidB = cpB.acpSessionId
    const dbB = join(home, 'agy', 'conversations', `${sidB}.db`)
    await runtime.resetConversation('S-AUX-B', { preserveArtifacts: true })

    // Stage branch B on S-WIN-DORMANT while uncheckpointed dormant D is parked in resumableSessions.
    stageCheckpoint(runtime, 'S-WIN-DORMANT', cpB)
    const u3 = { id: 'u3', role: 'user', content: [{ type: 'text', text: 'turn 3 on liveB' }] }
    const rWin = await collect(
      runtime.stream({
        model: 'gemini-4-argon',
        sessionId: 'S-WIN-DORMANT',
        system: 'Sys.',
        messages: [u1, a1, u2, a2, u3],
      }),
    )
    assert.equal(rWin.at(-1)?.reason.kind, 'stop')
    const a3 = makeOwnAssistant('a3', rWin)
    const liveB = conv.session?.sessionId
    assert.ok(liveB && liveB !== sidD)
    assert.equal(runtime.resumableSessions.has('S-WIN-DORMANT'), false, 'winning branch B must remove superseded dormant D from resumableSessions')
    assert.equal(existsSync(dbD), false, 'uncheckpointed superseded dormant D DB must be cleaned up')
    assert.equal(existsSync(dbB), true, 'checkpointed source B DB must remain preserved')

    // Create an even longer branch C (4 turns, sharing liveB's [u1..a3] prefix, plus 1 extra turn so fork truncates + calls resumeSession)
    // whose post-open resume will later fail to exercise :4765 preservedLive parking.
    const u4 = { id: 'u4', role: 'user', content: [{ type: 'text', text: 'turn 4 branch C' }] }
    const c4 = await collect(
      runtime.stream({ model: 'gemini-4-argon', sessionId: 'S-AUX-C', system: 'Sys.', messages: [u1, a1, u2, a2, u3, a3, u4] }),
    )
    const a4 = makeOwnAssistant('a4', c4)
    const cpC = captureAnchoredCheckpoint(runtime, 'S-AUX-C', 'a4', a4)
    assert.ok(cpC)
    const sidC = cpC.acpSessionId
    await collect(
      runtime.stream({
        model: 'gemini-4-argon',
        sessionId: 'S-AUX-C',
        system: 'Sys.',
        messages: [u1, a1, u2, a2, u3, a3, u4, a4, { id: 'u4-extra', role: 'user', content: [{ type: 'text', text: 'extra past cpC' }] }],
      }),
    )
    await runtime.resetConversation('S-AUX-C', { preserveArtifacts: true })

    // Now stage longer C whose post-open resume fails -> preservedLive (liveB) must park cleanly at :4765 and resume without full replay!
    runtime.syncBranchState('S-WIN-DORMANT', {
      sessionId: 'S-WIN-DORMANT',
      leafId: null,
      branchEntryIds: [],
      committedToolCallIds: new Set(),
      completedToolCallIds: new Set(),
      pendingToolCallIds: new Set(),
      projectedToolCallIds: new Set(),
      projectedToolResultIds: new Set(),
      candidates: [cpC],
    })
    const origResume = AcpProcess.prototype.resumeSession
    let mutatedCSid
    const resumeFailC = t.mock.method(AcpProcess.prototype, 'resumeSession', async function (params, listener, timeout) {
      const res = await origResume.call(this, params, listener, timeout)
      if (params.sessionId !== liveB && params.sessionId !== sidB && params.sessionId !== sidC) {
        mutatedCSid = params.sessionId
        const db = new DatabaseSync(join(home, 'agy', 'conversations', `${mutatedCSid}.db`))
        try {
          db.prepare('INSERT INTO steps (idx, step_type, status, has_subtrajectory, step_payload) VALUES (99, 15, 3, 0, ?)').run(Buffer.alloc(0))
        } finally {
          db.close()
        }
      }
      return res
    })
    try {
      const rFallback = await collect(
        runtime.stream({
          model: 'gemini-4-argon',
          sessionId: 'S-WIN-DORMANT',
          system: 'Sys.',
          messages: [u1, a1, u2, a2, u3, a3, u4, a4, { id: 'u5', role: 'user', content: [{ type: 'text', text: 'after C post-open fail' }] }],
        }),
      )
      assert.equal(rFallback.at(-1)?.reason.kind, 'stop')
      assert.ok(mutatedCSid)
      assert.equal(conv.session?.sessionId, liveB, 'preservedLive liveB must park at :4765 and resume when C fails post-open')
    } finally {
      resumeFailC.mock.restore()
    }

    // And when falling back to fresh_new fails in establishSession (:4845), prevLive (liveB) must park into resumableSessions!
    const newFail = t.mock.method(AcpProcess.prototype, 'newSession', async () => {
      throw new JsonRpcRemoteError('session/new', { code: -32603, message: 'new fail' })
    })
    try {
      await assert.rejects(
        () =>
          collect(
            runtime.stream({
              model: 'gemini-4-argon',
              sessionId: 'S-WIN-DORMANT',
              system: 'Different Sys.',
              messages: [{ id: 'u5', role: 'user', content: [{ type: 'text', text: 'fresh fail' }] }],
            }),
          ),
        (err) => err?.code === 'PROVIDER_ERROR',
      )
      assert.equal(runtime.resumableSessions.get('S-WIN-DORMANT')?.snapshot.acpSessionId, liveB, 'prevLive liveB must park at :4845 when resumableSessions was cleared')
    } finally {
      newFail.mock.restore()
    }
  }

  // 2. Checkpointed dormant D superseded by non-dormant branch B is removed from resumableSessions while D DB stays preserved.
  {
    const { runtime, home } = makeRuntime(t)
    const u1 = { id: 'u1', role: 'user', content: [{ type: 'text', text: 'turn 1 protected' }] }
    const c1 = await collect(
      runtime.stream({ model: 'gemini-4-argon', sessionId: 'S-WIN-PROT', system: 'Sys.', messages: [u1] }),
    )
    const a1 = makeOwnAssistant('a1', c1)
    const cpD = captureAnchoredCheckpoint(runtime, 'S-WIN-PROT', 'a1', a1)
    assert.ok(cpD)
    const sidD = cpD.acpSessionId
    const dbD = join(home, 'agy', 'conversations', `${sidD}.db`)
    await runtime.parkOrCloseIdleSession(runtime.conversations.get('S-WIN-PROT'))
    assert.equal(runtime.resumableSessions.get('S-WIN-PROT')?.snapshot.acpSessionId, sidD)

    const u2 = { id: 'u2', role: 'user', content: [{ type: 'text', text: 'turn 2 branch' }] }
    const c2 = await collect(
      runtime.stream({ model: 'gemini-4-argon', sessionId: 'S-AUX-PROT', system: 'Sys.', messages: [u1, a1, u2] }),
    )
    const a2 = makeOwnAssistant('a2', c2)
    const cpB = captureAnchoredCheckpoint(runtime, 'S-AUX-PROT', 'a2', a2)
    assert.ok(cpB)
    await runtime.resetConversation('S-AUX-PROT', { preserveArtifacts: true })

    stageCheckpoint(runtime, 'S-WIN-PROT', cpB)
    const res = await collect(
      runtime.stream({
        model: 'gemini-4-argon',
        sessionId: 'S-WIN-PROT',
        system: 'Sys.',
        messages: [u1, a1, u2, a2, { id: 'u3', role: 'user', content: [{ type: 'text', text: 'win over protected dormant' }] }],
      }),
    )
    assert.equal(res.at(-1)?.reason.kind, 'stop')
    assert.equal(runtime.resumableSessions.has('S-WIN-PROT'), false)
    assert.equal(existsSync(dbD), true, 'checkpoint-protected dormant D DB must be preserved')
  }
})

test('CP3b r2: completed steer+park advances clean with preSteer + steerBlocks + tool delta, reuses session with zero replay, and fails closed when incomplete or mixed', async (t) => {
  const { PassThrough } = await import('node:stream')
  const { DatabaseSync } = await import('node:sqlite')
  const { mkdirSync } = await import('node:fs')
  const logDir = makeTempDir(t, 'pi-agy-steer-clean-')
  const logFile = join(logDir, 'prompts.jsonl')

  const toolA = { name: 'alpha', description: 'A', parameters: { type: 'object' } }
  const toolB = { name: 'beta', description: 'B', parameters: { type: 'object' } }

  // 1. Realistic fake-agy full success: Turn 0 -> Turn 1a park -> Turn 1b steer + toolDelta -> clean checkpoint -> Turn 2 zero replay!
  {
    const { runtime, home } = makeRuntime(t, {
      env: { FAKE_AGY_LOG: logFile, FAKE_AGY_REALISTIC_STEPS: '1' },
    })
    const newSpy = t.mock.method(AcpProcess.prototype, 'newSession')
    const forkSpy = t.mock.method(AcpProcess.prototype, 'forkSession')
    const resumeSpy = t.mock.method(AcpProcess.prototype, 'resumeSession')
    try {
      const u0 = { id: 'u0', role: 'user', content: [{ type: 'text', text: 'init' }] }
      const r0 = await collect(
        runtime.stream({ model: 'gemini-4-argon', sessionId: 'S-STEER-CLEAN', system: 'Sys.', tools: [toolA], messages: [u0] }),
      )
      const a0 = makeOwnAssistant('a0', r0)
      const conv = runtime.conversations.get('S-STEER-CLEAN')
      const sid = conv.session.sessionId

      const u1 = { id: 'u1', role: 'user', content: [{ type: 'text', text: 'INPLACE_CALL alpha {"x":1}' }] }
      const r1a = await collect(
        runtime.stream({ model: 'gemini-4-argon', sessionId: 'S-STEER-CLEAN', system: 'Sys.', tools: [toolA], messages: [u0, a0, u1] }),
      )
      const tc1 = r1a.find((c) => c.type === 'block-end' && c.block.type === 'tool-call')?.block
      assert.ok(tc1)

      const uSteer = { id: 'u-steer', role: 'user', content: [{ type: 'text', text: 'steer after park' }] }
      const msgs1b = [
        u0,
        a0,
        u1,
        { id: 'a1', role: 'assistant', source: { kind: 'model', provider: 'antigravity-acp' }, content: [tc1] },
        { id: 'tr1', role: 'tool', toolCallId: tc1.id, content: [{ type: 'text', text: 'ALPHA_OK' }] },
        uSteer,
      ]
      const r1b = await collect(
        runtime.stream({ model: 'gemini-4-argon', sessionId: 'S-STEER-CLEAN', system: 'Sys.', tools: [toolA, toolB], messages: msgs1b }),
      )
      assert.equal(r1b.at(-1)?.reason.kind, 'stop')
      assert.equal(conv.session?.sessionId, sid)
      assert.equal(conv.liveDirty, false, 'completed steer+park must clear liveDirty and advance clean')
      assert.equal(conv.snapshot?.wirePrefixKeys?.length, 6, 'snapshot must cover u0..uSteer')
      assert.ok(conv.snapshot?.knownTools?.beta, 'snapshot must record applied toolB delta')
      const postCursors = readSessionCursors(home, sid)
      const cp = runtime.captureCheckpoint('S-STEER-CLEAN', cleanAnchor(r1b, 'a-steer'))
      assert.ok(cp, 'completed steer+park must produce a clean checkpoint')
      assert.equal(cp.lastStepIdx, postCursors.lastStepIdx)

      const aSteer = makeOwnAssistant('a-steer', r1b)
      const u2 = { id: 'u2', role: 'user', content: [{ type: 'text', text: 'post steer follow' }] }
      const r2 = await collect(
        runtime.stream({
          model: 'gemini-4-argon',
          sessionId: 'S-STEER-CLEAN',
          system: 'Sys.',
          tools: [toolA, toolB],
          messages: [...msgs1b, aSteer, u2],
        }),
      )
      assert.equal(r2.at(-1)?.reason.kind, 'stop')
      assert.equal(conv.session?.sessionId, sid)
      assert.equal(newSpy.mock.callCount(), 1)
      assert.equal(forkSpy.mock.callCount(), 0)
      assert.equal(resumeSpy.mock.callCount(), 0)
      const logs = readFileSync(logFile, 'utf8').trim().split('\n').map((l) => JSON.parse(l))
      assert.equal(logs.at(-1).text.includes('<conversation_history>'), false, 'post-turn must not replay history')
      assert.equal(logs.at(-1).text.includes('beta'), false, 'post-turn must not re-send toolB delta')
      assert.match(logs.at(-1).text, /post steer follow/)
    } finally {
      newSpy.mock.restore()
      forkSpy.mock.restore()
      resumeSpy.mock.restore()
    }
  }

  // 2. Realistic steer+park with mixed text+image steer (toolDelta text + steer image) also advances clean!
  {
    const { runtime } = makeRuntime(t, {
      env: { FAKE_AGY_LOG: logFile, FAKE_AGY_REALISTIC_STEPS: '1' },
    })
    const imgB64 = Buffer.from('steer-img-bytes', 'utf8').toString('base64')
    const u1 = { id: 'um1', role: 'user', content: [{ type: 'text', text: 'INPLACE_CALL alpha {"x":2}' }] }
    const r1a = await collect(
      runtime.stream({ model: 'gemini-4-argon', sessionId: 'S-STEER-IMG', system: 'Sys.', tools: [toolA], messages: [u1] }),
    )
    const tc1 = r1a.find((c) => c.type === 'block-end' && c.block.type === 'tool-call')?.block
    assert.ok(tc1)
    const conv = runtime.conversations.get('S-STEER-IMG')
    const sid = conv.session.sessionId
    const uSteerImg = {
      id: 'um-steer',
      role: 'user',
      content: [{ type: 'text', text: 'inspect image' }, { type: 'image', data: imgB64, mimeType: 'image/png' }],
    }
    const msgs1b = [
      u1,
      { id: 'am1', role: 'assistant', source: { kind: 'model', provider: 'antigravity-acp' }, content: [tc1] },
      { id: 'trm1', role: 'tool', toolCallId: tc1.id, content: [{ type: 'text', text: 'IMG_OK' }] },
      uSteerImg,
    ]
    const r1b = await collect(
      runtime.stream({ model: 'gemini-4-argon', sessionId: 'S-STEER-IMG', system: 'Sys.', tools: [toolA, toolB], messages: msgs1b }),
    )
    assert.equal(r1b.at(-1)?.reason.kind, 'stop')
    assert.equal(conv.liveDirty, false)
    assert.equal(conv.snapshot?.wirePrefixKeys?.length, 4)
    assert.ok(runtime.captureCheckpoint('S-STEER-IMG', cleanAnchor(r1b, 'a-steer-img')))

    const r2 = await collect(
      runtime.stream({
        model: 'gemini-4-argon',
        sessionId: 'S-STEER-IMG',
        system: 'Sys.',
        tools: [toolA, toolB],
        messages: [...msgs1b, makeOwnAssistant('am2', r1b), { id: 'um2', role: 'user', content: [{ type: 'text', text: 'after mixed steer' }] }],
      }),
    )
    assert.equal(r2.at(-1)?.reason.kind, 'stop')
    assert.equal(conv.session?.sessionId, sid)
    const logs = readFileSync(logFile, 'utf8').trim().split('\n').map((l) => JSON.parse(l))
    assert.equal(logs.at(-1).text.includes('<conversation_history>'), false)
  }

  // 3. Negative checks: incomplete 132 (status=9) or mixed order (14_steer before 132) NEVER publish clean!
  const varint = pbVarint
  const strField = pbStringField
  const bytesField = pbBytesField
  const varintField = pbVarintField
  const encodePlanner15 = makePlannerPayload

  const encodeGenericCall = (id, name, args) =>
    bytesField(3, Buffer.concat([strField(1, id), bytesField(6, Buffer.concat([strField(1, name), strField(2, 'host'), bytesField(3, encodeGenaiStruct(args))]))]))
  const encodeGenericDone = (id, name, args, resultText) => {
    const callStep = encodeGenericCall(id, name, args)
    const tr = Buffer.concat([strField(1, id), bytesField(7, Buffer.concat([strField(1, name), strField(2, 'host'), bytesField(7, strField(3, resultText))]))])
    return Buffer.concat([bytesField(2, bytesField(9, tr)), callStep])
  }

  for (const mode of ['incomplete_132', 'mixed_order']) {
    const homeNeg = makeTempDir(t, `pi-agy-steer-neg-${mode}-`)
    const openDbs = []
    let promptIdx = 0
    let firstReqId
    const rNeg = new AntigravityRuntime({
      config: { ...DEFAULT_CONFIG, command: fakeAgy, home: homeNeg, requireDoorstop: false, parkSettleMs: 30 },
      spawnAcp: () => {
        const stdin = new PassThrough()
        const stdout = new PassThrough()
        const exited = Promise.withResolvers()
        const sid = `s-neg-${mode}`
        let db
        let sSeq = 0
        let mcp = null
        const terminate = () => {
          for (const d of openDbs) { try { d.close() } catch {} }
          stdin.destroy()
          stdout.end()
          exited.resolve({ code: 0, signal: null })
        }
        stdin.on('data', (chunk) => {
          for (const line of String(chunk).split('\n').filter(Boolean)) {
            const req = JSON.parse(line)
            if (req.method === 'initialize') {
              stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { protocolVersion: 1, agentInfo: { name: 'fake', version: '1.5.29' } } })}\n`)
            } else if (req.method === 'session/new') {
              mcp = req.params.mcpServers?.[0] ?? null
              const convDir = join(homeNeg, 'agy', 'conversations')
              mkdirSync(convDir, { recursive: true })
              db = new DatabaseSync(join(convDir, `${sid}.db`))
              openDbs.push(db)
              db.exec('CREATE TABLE steps (idx INTEGER PRIMARY KEY, step_type INTEGER NOT NULL, status INTEGER NOT NULL, has_subtrajectory INTEGER NOT NULL DEFAULT 0, metadata BLOB, error_details BLOB, task_details BLOB, step_payload BLOB); CREATE TABLE gen_metadata (idx INTEGER PRIMARY KEY, data BLOB NOT NULL, size INTEGER NOT NULL DEFAULT 0); CREATE TABLE executor_metadata (idx INTEGER PRIMARY KEY, data BLOB NOT NULL);')
              sSeq = 0
              stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { sessionId: sid, configOptions: [] } })}\n`)
            } else if (req.method === 'session/set_config_option') {
              stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { configOptions: [] } })}\n`)
            } else if (req.method === 'session/prompt') {
              promptIdx++
              const text = req.params.prompt.filter((b) => b.type === 'text').map((b) => b.text).join('')
              const tc = { id: 'agy-neg-1', name: 'alpha', argumentsJson: '{"x":1}' }
              if (promptIdx === 1) {
                firstReqId = req.id
                db.prepare('INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, step_payload) VALUES (?, 14, 3, 0, ?, ?)').run(sSeq++, encodeStepMeta('exec-1'), strField(1, text))
                db.prepare('INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, step_payload) VALUES (?, 15, 3, 0, ?, ?)').run(sSeq++, encodeStepMeta('exec-1'), encodePlanner15(undefined, 2, [tc]))
                if (mode === 'incomplete_132') {
                  db.prepare('INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, step_payload) VALUES (?, 132, 9, 0, ?, ?)').run(sSeq++, encodeStepMeta('exec-1', tc), encodeGenericCall(tc.id, 'alpha', { x: 1 }))
                }
                const headers = { 'content-type': 'application/json', accept: 'application/json, text/event-stream' }
                for (const h of mcp?.headers ?? []) headers[h.name.toLowerCase()] = h.value
                void fetch(mcp.url, {
                  method: 'POST',
                  headers,
                  body: JSON.stringify({ jsonrpc: '2.0', id: 1, method: 'tools/call', params: { name: 'alpha', arguments: { x: 1 }, _meta: { 'antigravity.google/conversation_id': sid } } }),
                }).then(async (res) => {
                  await res.text()
                  if (mode === 'mixed_order') {
                    // Mixed: 132 DONE appended AFTER 14_steer!
                    db.prepare('INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, step_payload) VALUES (?, 132, 3, 0, ?, ?)').run(sSeq++, encodeStepMeta('exec-1', tc), encodeGenericDone(tc.id, 'alpha', { x: 1 }, 'NEG_OK'))
                  }
                  db.prepare('INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, step_payload) VALUES (?, 15, 3, 0, ?, ?)').run(sSeq++, encodeStepMeta('exec-1'), encodePlanner15('NEG_DONE', 2))
                  stdout.write(`${JSON.stringify({ jsonrpc: '2.0', method: 'session/update', params: { sessionId: sid, update: { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'NEG_DONE' } } } })}\n`)
                  stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: firstReqId, result: { stopReason: 'end_turn' } })}\n`)
                }).catch(() => {})
              } else {
                db.prepare('INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, step_payload) VALUES (?, 14, 3, 0, ?, ?)').run(sSeq++, encodeStepMeta('exec-1'), strField(1, text))
                const oldId = firstReqId
                firstReqId = req.id
                stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: oldId, result: { stopReason: 'end_turn' } })}\n`)
              }
            } else if (req.method === 'session/close') {
              db?.close()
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
    addCleanup(t, () => rNeg.dispose())

    const uN1 = { id: 'un1', role: 'user', content: [{ type: 'text', text: 'run neg' }] }
    const rN1 = await collect(rNeg.stream({ model: 'gemini-4-argon', sessionId: `S-NEG-${mode}`, tools: [toolA], messages: [uN1] }))
    const tcN1 = rN1.find((c) => c.type === 'block-end' && c.block.type === 'tool-call')?.block
    assert.ok(tcN1)
    const rN2 = await collect(
      rNeg.stream({
        model: 'gemini-4-argon',
        sessionId: `S-NEG-${mode}`,
        tools: [toolA, toolB],
        messages: [
          uN1,
          { id: 'an1', role: 'assistant', source: { kind: 'model', provider: 'antigravity-acp' }, content: [tcN1] },
          { id: 'trn1', role: 'tool', toolCallId: tcN1.id, content: [{ type: 'text', text: 'NEG_OK' }] },
          { id: 'un2', role: 'user', content: [{ type: 'text', text: 'steer neg' }] },
        ],
      }),
    )
    assert.equal(rN2.at(-1)?.reason.kind, 'stop')
    const convN = rNeg.conversations.get(`S-NEG-${mode}`)
    assert.equal(convN.liveDirty, true, `${mode} must keep liveDirty=true`)
    assert.equal(convN.snapshot?.wirePrefixKeys?.length ?? 0, 0, `${mode} must never advance snapshot`)
    assert.equal(convN.session.knownTools.has('beta'), false, `${mode} must not retain unverified toolB delta`)
    assert.equal(rNeg.captureCheckpoint(`S-NEG-${mode}`, cleanAnchor(rN2, 'an-done')), undefined, `${mode} must never publish clean checkpoint`)
  }
})

test('CP3b r2: initial mixed text+image tool turn advances clean checkpoint with no next-turn replay and rejects edited interleaving', async (t) => {
  const logFile = join(makeTempDir(t, 'pi-agy-init-mixed-'), 'prompts.jsonl')
  const toolA = { name: 'alpha', description: 'A', parameters: { type: 'object' } }
  const { runtime } = makeRuntime(t, { env: { FAKE_AGY_LOG: logFile, FAKE_AGY_REALISTIC_STEPS: '1' } })
  const run = (messages) => collect(runtime.stream({ model: 'gemini-4-argon', sessionId: 'S-MIX-INIT', system: 'Sys.', tools: [toolA], messages }))
  const img1 = Buffer.from('init-img-1', 'utf8').toString('base64')
  const img2 = Buffer.from('init-img-2', 'utf8').toString('base64')
  const u1 = {
    id: 'um-init',
    role: 'user',
    content: [
      { type: 'text', text: 'first ' },
      { type: 'image', data: img1, mimeType: 'image/png' },
      { type: 'text', text: 'second\nINPLACE_CALL alpha {"x":2}' },
      { type: 'image', data: img2, mimeType: 'image/png' },
    ],
  }
  const r1a = await run([u1])
  const tc1 = r1a.find((c) => c.type === 'block-end' && c.block.type === 'tool-call')?.block
  assert.ok(tc1)
  const msgs1b = [
    u1,
    { id: 'am-init', role: 'assistant', source: { kind: 'model', provider: 'antigravity-acp' }, content: [tc1] },
    { id: 'trm-init', role: 'tool', toolCallId: tc1.id, content: [{ type: 'text', text: 'INIT_MIX_OK' }] },
  ]
  const r1b = await run(msgs1b)
  assert.equal(r1b.at(-1)?.reason.kind, 'stop')
  assert.ok(runtime.captureCheckpoint('S-MIX-INIT', cleanAnchor(r1b, 'am-done')), 'initial mixed text+image tool turn must produce clean checkpoint')
  const a1Done = makeOwnAssistant('am-done', r1b)
  const u2 = { id: 'um2', role: 'user', content: [{ type: 'text', text: 'follow up after mixed init' }] }
  const r2 = await run([...msgs1b, a1Done, u2])
  assert.equal(r2.at(-1)?.reason.kind, 'stop')
  const u1Edited = {
    id: 'um-init',
    role: 'user',
    content: [
      { type: 'image', data: img1, mimeType: 'image/png' },
      { type: 'text', text: 'first second\nINPLACE_CALL alpha {"x":2}' },
      { type: 'image', data: img2, mimeType: 'image/png' },
    ],
  }
  const nativeProj = (m) => ({ text: inputPrompt([m]).filter((b) => b.type === 'text').map((b) => b.text).join(''), images: inputPrompt([m]).filter((b) => b.type === 'image') })
  assert.deepEqual(nativeProj(u1Edited), nativeProj(u1))
  const r3 = await run([u1Edited, ...msgs1b.slice(1), a1Done, u2, makeOwnAssistant('am2', r2), { id: 'um3', role: 'user', content: [{ type: 'text', text: 'after edited' }] }])
  assert.equal(r3.at(-1)?.reason.kind, 'stop')
  const logs = readJsonlLog(logFile)
  assert.equal(logs.length, 3)
  assert.equal(logs[0].text, 'first second\nINPLACE_CALL alpha {"x":2}')
  assert.equal(logs[0].images, 2)
  assert.equal(logs[1].session, logs[0].session)
  assert.equal(logs[1].text.includes('<conversation_history>'), false)
  assert.notEqual(logs[2].session, logs[0].session, 'edited interleaving with same native projection must not reuse session')
  assert.equal(logs[2].text.includes('<conversation_history>'), true)
  assert.equal(logs[2].images, 2)
})

test('CP3b r2: failed deliverToolResult cancels before close and awaits isolateSession before rejecting', async (t) => {
  const { PassThrough } = await import('node:stream')
  const home = makeTempDir(t, 'pi-agy-deliver-fail-')
  const rpcOrder = []
  let closeResolved = false
  const runtime = new AntigravityRuntime({
    config: { ...DEFAULT_CONFIG, command: fakeAgy, home, requireDoorstop: false, parkSettleMs: 30 },
    spawnAcp: () => {
      const stdin = new PassThrough()
      const stdout = new PassThrough()
      const exited = Promise.withResolvers()
      const sid = 's-deliv-fail'
      let mcp = null
      const terminate = () => {
        stdin.destroy()
        stdout.end()
        exited.resolve({ code: 0, signal: null })
      }
      stdin.on('data', (chunk) => {
        for (const line of String(chunk).split('\n').filter(Boolean)) {
          const req = JSON.parse(line)
          rpcOrder.push(req.method)
          if (req.method === 'initialize') {
            stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { protocolVersion: 1, agentInfo: { name: 'fake', version: '1.5.29' } } })}\n`)
          } else if (req.method === 'session/new') {
            mcp = req.params.mcpServers?.[0] ?? null
            stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { sessionId: sid, configOptions: [] } })}\n`)
          } else if (req.method === 'session/set_config_option') {
            stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { configOptions: [] } })}\n`)
          } else if (req.method === 'session/prompt') {
            const headers = { 'content-type': 'application/json', accept: 'application/json, text/event-stream' }
            for (const h of mcp?.headers ?? []) headers[h.name.toLowerCase()] = h.value
            void fetch(mcp.url, {
              method: 'POST',
              headers,
              body: JSON.stringify({ jsonrpc: '2.0', id: 1, method: 'tools/call', params: { name: 'bash', arguments: { cmd: 'x' }, _meta: { 'antigravity.google/conversation_id': sid } } }),
            }).catch(() => {})
          } else if (req.method === 'session/close') {
            setTimeout(() => {
              closeResolved = true
              stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: {} })}\n`)
            }, 35)
          }
        }
      })
      return { stdin, stdout, exited: exited.promise, terminate, stderrTail: () => '' }
    },
    runCommand: async () => ({ code: 0, stdout: '1.5.29', stderr: '' }),
    log: { info() {}, warn() {} },
    onModelsChanged() {},
  })
  addCleanup(t, () => runtime.dispose())

  const tools = [{ name: 'bash', description: 'Run', parameters: { type: 'object' } }]
  const u1 = { id: 'u1', role: 'user', content: [{ type: 'text', text: 'run' }] }
  const r1 = await collect(runtime.stream({ model: 'gemini-4-argon', sessionId: 'S-DELIV-FAIL', tools, messages: [u1] }))
  const tc1 = r1.find((c) => c.type === 'block-end' && c.block.type === 'tool-call')?.block
  assert.ok(tc1)

  const conv = runtime.conversations.get('S-DELIV-FAIL')
  const handoffTurn = conv.parkedHandoff.turn
  const origDeliver = handoffTurn.deliverToolResult.bind(handoffTurn)
  handoffTurn.deliverToolResult = () => false
  try {
    await assert.rejects(
      () =>
        collect(
          runtime.stream({
            model: 'gemini-4-argon',
            sessionId: 'S-DELIV-FAIL',
            tools,
            messages: [
              u1,
              { id: 'a1', role: 'assistant', source: { kind: 'model', provider: 'antigravity-acp' }, content: [tc1] },
              { id: 'tr1', role: 'tool', toolCallId: tc1.id, content: [{ type: 'text', text: 'ok' }] },
            ],
          }),
        ),
      (err) => err?.code === 'TRANSPORT',
    )
    assert.equal(closeResolved, true, 'isolateSession (closeSession) must be awaited before rejecting')
    const cancelIdx = rpcOrder.indexOf('session/cancel')
    const closeIdx = rpcOrder.indexOf('session/close')
    assert.ok(cancelIdx >= 0, 'session/cancel must be sent')
    assert.ok(closeIdx > cancelIdx, `session/cancel must precede session/close (got ${JSON.stringify(rpcOrder)})`)
    assert.equal(conv.session, undefined)
    assert.equal(conv.needsRebuild, true)
    assert.equal(runtime.isolatedSids.has('s-deliv-fail'), true)
  } finally {
    handoffTurn.deliverToolResult = origDeliver
  }
})

test('CP3b r2 (#282): absent B2 after proven B1 fences B3 progress at B1 and replays cleanly without re-running tools', async (t) => {
  const { PassThrough } = await import('node:stream')
  const { DatabaseSync } = await import('node:sqlite')
  const { mkdirSync } = await import('node:fs')
  const home = makeTempDir(t, 'pi-agy-absent-b2-')
  const openDbs = []
  const seenPrompts = []
  const warnLogs = []
  let promptNum = 0
  let sidCount = 0
  const varint = pbVarint
  const strField = pbStringField
  const bytesField = pbBytesField
  const varintField = pbVarintField
  const encodePlanner15 = makePlannerPayload

  const encodeGenericCall = (id, name, args) =>
    bytesField(3, Buffer.concat([strField(1, id), bytesField(6, Buffer.concat([strField(1, name), strField(2, 'host'), bytesField(3, encodeGenaiStruct(args))]))]))
  const encodeGenericDone = (id, name, args, resultText) => {
    const callStep = encodeGenericCall(id, name, args)
    const tr = Buffer.concat([strField(1, id), bytesField(7, Buffer.concat([strField(1, name), strField(2, 'host'), bytesField(7, strField(3, resultText))]))])
    return Buffer.concat([bytesField(2, bytesField(9, tr)), callStep])
  }

  const runtime = new AntigravityRuntime({
    config: { ...DEFAULT_CONFIG, command: fakeAgy, home, requireDoorstop: false, parkSettleMs: 30 },
    spawnAcp: () => {
      const stdin = new PassThrough()
      const stdout = new PassThrough()
      const exited = Promise.withResolvers()
      let db
      let sIdx = 0
      let mcp = null
      let activeSid = null
      const terminate = () => {
        for (const d of openDbs) { try { d.close() } catch {} }
        stdin.destroy()
        stdout.end()
        exited.resolve({ code: 0, signal: null })
      }
      stdin.on('data', (chunk) => {
        for (const line of String(chunk).split('\n').filter(Boolean)) {
          const req = JSON.parse(line)
          if (req.method === 'initialize') {
            stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { protocolVersion: 1, agentInfo: { name: 'fake', version: '1.5.29' } } })}\n`)
          } else if (req.method === 'session/new') {
            activeSid = `s-abs-${++sidCount}`
            mcp = req.params.mcpServers?.[0] ?? null
            const convDir = join(home, 'agy', 'conversations')
            mkdirSync(convDir, { recursive: true })
            db = new DatabaseSync(join(convDir, `${activeSid}.db`))
            openDbs.push(db)
            db.exec('CREATE TABLE steps (idx INTEGER PRIMARY KEY, step_type INTEGER NOT NULL, status INTEGER NOT NULL, has_subtrajectory INTEGER NOT NULL DEFAULT 0, metadata BLOB, error_details BLOB, task_details BLOB, step_payload BLOB); CREATE TABLE gen_metadata (idx INTEGER PRIMARY KEY, data BLOB NOT NULL, size INTEGER NOT NULL DEFAULT 0); CREATE TABLE executor_metadata (idx INTEGER PRIMARY KEY, data BLOB NOT NULL);')
            sIdx = 0
            stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { sessionId: activeSid, configOptions: [] } })}\n`)
          } else if (req.method === 'session/resume') {
            activeSid = req.params.sessionId
            mcp = req.params.mcpServers?.[0] ?? null
            const convDir = join(home, 'agy', 'conversations')
            db = new DatabaseSync(join(convDir, `${activeSid}.db`))
            openDbs.push(db)
            sIdx = Number(db.prepare('SELECT COALESCE(MAX(idx) + 1, 0) AS n FROM steps').get().n)
            stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { sessionId: activeSid, configOptions: [] } })}\n`)
          } else if (req.method === 'session/set_config_option') {
            stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { configOptions: [] } })}\n`)
          } else if (req.method === 'session/prompt') {
            promptNum++
            const text = req.params.prompt.filter((b) => b.type === 'text').map((b) => b.text).join('')
            seenPrompts.push(text)
            if (promptNum === 1) {
              db.prepare('INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, step_payload) VALUES (?, 14, 3, 0, ?, ?)').run(sIdx++, encodeStepMeta('exec-1'), strField(1, text))
              const headers = { 'content-type': 'application/json', accept: 'application/json, text/event-stream' }
              for (const h of mcp?.headers ?? []) headers[h.name.toLowerCase()] = h.value
              const callMcp = (name, args) =>
                fetch(mcp.url, {
                  method: 'POST',
                  headers,
                  body: JSON.stringify({ jsonrpc: '2.0', id: 1, method: 'tools/call', params: { name, arguments: args, _meta: { 'antigravity.google/conversation_id': activeSid } } }),
                }).then((res) => res.text())
              void (async () => {
                // B1: 15(stop=2, f7=[c1]) -> 132(c1 DONE)
                const c1 = { id: 'agy-b1', name: 't1', argumentsJson: '{"round":1}' }
                db.prepare('INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, step_payload) VALUES (?, 15, 3, 0, ?, ?)').run(sIdx++, encodeStepMeta('exec-1'), encodePlanner15(undefined, 2, [c1]))
                const s1 = sIdx++
                db.prepare('INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, step_payload) VALUES (?, 132, 9, 0, ?, ?)').run(s1, encodeStepMeta('exec-1', c1), encodeGenericCall(c1.id, 't1', { round: 1 }))
                await callMcp('t1', { round: 1 })
                db.prepare('UPDATE steps SET status = 3, step_payload = ? WHERE idx = ?').run(encodeGenericDone(c1.id, 't1', { round: 1 }, 'B1_RES'), s1)

                // B2: emits MCP call with ZERO DB rows at all (completely absent B2!).
                await callMcp('t2', { round: 2 })

                // B3: valid 15(stop=2, f7=[c3]) -> 132(c3 DONE) -> 15(stop=2, plain, 'B3_FINAL')
                const c3 = { id: 'agy-b3', name: 't3', argumentsJson: '{"round":3}' }
                db.prepare('INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, step_payload) VALUES (?, 15, 3, 0, ?, ?)').run(sIdx++, encodeStepMeta('exec-1'), encodePlanner15(undefined, 2, [c3]))
                const s3 = sIdx++
                db.prepare('INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, step_payload) VALUES (?, 132, 9, 0, ?, ?)').run(s3, encodeStepMeta('exec-1', c3), encodeGenericCall(c3.id, 't3', { round: 3 }))
                await callMcp('t3', { round: 3 })
                db.prepare('UPDATE steps SET status = 3, step_payload = ? WHERE idx = ?').run(encodeGenericDone(c3.id, 't3', { round: 3 }, 'B3_RES'), s3)
                db.prepare('INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, step_payload) VALUES (?, 15, 3, 0, ?, ?)').run(sIdx++, encodeStepMeta('exec-1'), encodePlanner15('B3_FINAL', 2))
                stdout.write(`${JSON.stringify({ jsonrpc: '2.0', method: 'session/update', params: { sessionId: activeSid, update: { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'B3_FINAL' } } } })}\n`)
                stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { stopReason: 'end_turn' } })}\n`)
              })().catch(() => {})
            } else {
              db.prepare('INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, step_payload) VALUES (?, 14, 3, 0, ?, ?)').run(sIdx++, encodeStepMeta('exec-2'), strField(1, text))
              db.prepare('INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, step_payload) VALUES (?, 15, 3, 0, ?, ?)').run(sIdx++, encodeStepMeta('exec-2'), encodePlanner15('AFTER_ABSENT_B2', 2))
              stdout.write(`${JSON.stringify({ jsonrpc: '2.0', method: 'session/update', params: { sessionId: activeSid, update: { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'AFTER_ABSENT_B2' } } } })}\n`)
              stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { stopReason: 'end_turn' } })}\n`)
            }
          } else if (req.method === 'session/close') {
            db?.close()
            stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: {} })}\n`)
          }
        }
      })
      return { stdin, stdout, exited: exited.promise, terminate, stderrTail: () => '' }
    },
    runCommand: async () => ({ code: 0, stdout: '1.5.29', stderr: '' }),
    log: { info() {}, warn(msg) { warnLogs.push(msg) } },
    onModelsChanged() {},
  })
  addCleanup(t, () => runtime.dispose())

  const tools = [
    { name: 't1', description: 'T1', parameters: { type: 'object' } },
    { name: 't2', description: 'T2', parameters: { type: 'object' } },
    { name: 't3', description: 'T3', parameters: { type: 'object' } },
  ]
  const u1 = { id: 'u1', role: 'user', content: [{ type: 'text', text: 'run 3 with absent b2' }] }
  const r1 = await collect(runtime.stream({ model: 'gemini-4-argon', sessionId: 'S-ABS-B2', tools, messages: [u1] }))
  const c1 = r1.find((c) => c.type === 'block-end' && c.block.type === 'tool-call')?.block
  const conv = runtime.conversations.get('S-ABS-B2')
  const initialSid = conv.session.sessionId

  const m1 = [u1, { id: 'a1', role: 'assistant', source: { kind: 'model', provider: 'antigravity-acp' }, content: [c1] }, { id: 'tr1', role: 'tool', toolCallId: c1.id, content: [{ type: 'text', text: 'B1_RES' }] }]
  const r2 = await collect(runtime.stream({ model: 'gemini-4-argon', sessionId: 'S-ABS-B2', tools, messages: m1 }))
  const c2 = r2.find((c) => c.type === 'block-end' && c.block.type === 'tool-call')?.block
  assert.equal(conv.parkedHandoff?.preCoveredCount, 3)

  const m2 = [...m1, { id: 'a2', role: 'assistant', source: { kind: 'model', provider: 'antigravity-acp' }, content: [c2] }, { id: 'tr2', role: 'tool', toolCallId: c2.id, content: [{ type: 'text', text: 'B2_RES' }] }]
  const r3 = await collect(runtime.stream({ model: 'gemini-4-argon', sessionId: 'S-ABS-B2', tools, messages: m2 }))
  const c3 = r3.find((c) => c.type === 'block-end' && c.block.type === 'tool-call')?.block
  assert.equal(conv.snapshot?.wirePrefixKeys?.length, 3)
  assert.ok(
    warnLogs.some((m) => m.includes('parked_handoff: path=window_mismatch') && m.includes('reason=missing_or_mismatched_tool_step')),
    `expected window_mismatch warn log, got: ${JSON.stringify(warnLogs)}`,
  )

  const m3 = [...m2, { id: 'a3', role: 'assistant', source: { kind: 'model', provider: 'antigravity-acp' }, content: [c3] }, { id: 'tr3', role: 'tool', toolCallId: c3.id, content: [{ type: 'text', text: 'B3_RES' }] }]
  const rFinal = await collect(runtime.stream({ model: 'gemini-4-argon', sessionId: 'S-ABS-B2', tools, messages: m3 }))
  assert.equal(rFinal.at(-1)?.reason.kind, 'stop')
  assert.equal(conv.snapshot?.wirePrefixKeys?.length, 3, 'B3 final answer MUST fence at B1 and never publish through absent B2')
  assert.equal(conv.snapshot?.cursors?.lastStepIdx, 2)
  assert.equal(conv.liveDirty, true)
  assert.equal(runtime.captureCheckpoint('S-ABS-B2', cleanAnchor(rFinal, 'a3-done')), undefined)
  assert.ok(
    warnLogs.some((m) => m.includes('completed_stream: path=live_dirty') && m.includes('reason=missing_or_mismatched_tool_step')),
    `expected completed_stream live_dirty warn log, got: ${JSON.stringify(warnLogs)}`,
  )

  const rNext = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-ABS-B2',
      tools,
      messages: [...m3, makeOwnAssistant('a4', rFinal), { id: 'u2', role: 'user', content: [{ type: 'text', text: 'follow after absent b2' }] }],
    }),
  )
  assert.equal(rNext.at(-1)?.reason.kind, 'stop')
  assert.equal(conv.session?.sessionId, initialSid, 'resumes B1 prefix in-place via session/resume')
  assert.equal(seenPrompts.at(-1).includes('B1_RES'), false, 'proven B1 stays in SQLite prefix')
  assert.match(seenPrompts.at(-1), /B2_RES/)
  assert.match(seenPrompts.at(-1), /B3_RES/)
  assert.match(seenPrompts.at(-1), /follow after absent b2/)
})

test('CP3b r2: activated 3-batch proof with real 1.5.29 14(outer19)->15(outer20 stop2 f7+sig)->132(outer140 metadata.4) shape on final successful handoff', async (t) => {
  const { PassThrough } = await import('node:stream')
  const { DatabaseSync } = await import('node:sqlite')
  const { mkdirSync } = await import('node:fs')
  const home = makeTempDir(t, 'pi-agy-real-3batch-')
  const openDbs = []
  const promptsSeen = []
  let promptNum = 0
  let sidCount = 0

  const varint = pbVarint
  const strField = pbStringField
  const bytesField = pbBytesField
  const varintField = pbVarintField
  const fakeSig = Buffer.from([0x00, 0x0a, 0xff, 0xfe, 0x80, 0x01, 0x12, 0x34])
  const makeChatToolCall = (tc) =>
    Buffer.concat([
      strField(1, tc.id),
      strField(2, tc.name),
      strField(3, tc.argumentsJson),
      ...(tc.sig ? [bytesField(7, tc.sig)] : []),
    ])
  const makeMeta = (execId, tc) =>
    Buffer.concat([...(tc ? [bytesField(4, makeChatToolCall(tc))] : []), strField(12, execId)])
  const makeRealUser14Outer = (execId, fullText, frags) => {
    const inner = Buffer.concat([
      strField(2, fullText),
      ...frags.map((f) => bytesField(3, strField(1, f))),
      strField(4, 'meta4'),
    ])
    return Buffer.concat([
      varintField(1, 14),
      varintField(4, 3),
      bytesField(5, makeMeta(execId)),
      bytesField(19, inner),
    ])
  }
  const makeRealPlanner15Outer = (execId, { response, modifiedResponse, stopReason = 2, toolCalls = [] } = {}) => {
    const inner = Buffer.concat([
      ...(response !== undefined ? [strField(1, response)] : []),
      strField(6, 'trace-6'),
      ...toolCalls.map((tc) => bytesField(7, makeChatToolCall(tc))),
      ...(modifiedResponse !== undefined ? [strField(8, modifiedResponse)] : []),
      varintField(12, stopReason),
    ])
    return Buffer.concat([
      varintField(1, 15),
      varintField(4, 3),
      bytesField(5, makeMeta(execId)),
      strField(158, 'outer-158'),
      bytesField(20, inner),
    ])
  }
  // Real 1.5.29 step 132 (outer 140) WITHOUT genai f3/f2.9: uses metadata.4 + 140.1 + 140.2.1 + 140.2.3!
  const makeReal132Outer = (execId, tc, { status = 3, argEntries = [], resultText } = {}) => {
    const innerParts = argEntries.map(([k, v]) => bytesField(1, Buffer.concat([strField(1, k), strField(2, v)])))
    if (resultText !== undefined) {
      innerParts.push(
        bytesField(
          2,
          Buffer.concat([
            strField(1, resultText),
            bytesField(3, Buffer.concat([strField(5, 'details5'), strField(10, 'det10')])),
          ]),
        ),
      )
    }
    return Buffer.concat([
      varintField(1, 132),
      varintField(4, status),
      bytesField(5, makeMeta(execId, tc)),
      bytesField(133, bytesField(2, varintField(2, 1))),
      bytesField(147, bytesField(2, varintField(21, 4))),
      bytesField(140, Buffer.concat(innerParts)),
    ])
  }

  const runtime = new AntigravityRuntime({
    config: { ...DEFAULT_CONFIG, command: fakeAgy, home, requireDoorstop: false, parkSettleMs: 30 },
    spawnAcp: () => {
      const stdin = new PassThrough()
      const stdout = new PassThrough()
      const exited = Promise.withResolvers()
      let db
      let sIdx = 0
      let gIdx = 0
      let eIdx = 0
      let mcp = null
      let activeSid = null
      const terminate = () => {
        for (const d of openDbs) { try { d.close() } catch {} }
        stdin.destroy()
        stdout.end()
        exited.resolve({ code: 0, signal: null })
      }
      stdin.on('data', (chunk) => {
        for (const line of String(chunk).split('\n').filter(Boolean)) {
          const req = JSON.parse(line)
          if (req.method === 'initialize') {
            stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { protocolVersion: 1, agentInfo: { name: 'fake', version: '1.5.29' } } })}\n`)
          } else if (req.method === 'session/new') {
            activeSid = `s-real3-${++sidCount}`
            mcp = req.params.mcpServers?.[0] ?? null
            const convDir = join(home, 'agy', 'conversations')
            mkdirSync(convDir, { recursive: true })
            db = new DatabaseSync(join(convDir, `${activeSid}.db`))
            openDbs.push(db)
            db.exec('CREATE TABLE steps (idx INTEGER PRIMARY KEY, step_type INTEGER NOT NULL, status INTEGER NOT NULL, has_subtrajectory INTEGER NOT NULL DEFAULT 0, metadata BLOB, error_details BLOB, task_details BLOB, step_payload BLOB); CREATE TABLE gen_metadata (idx INTEGER PRIMARY KEY, data BLOB NOT NULL, size INTEGER NOT NULL DEFAULT 0); CREATE TABLE executor_metadata (idx INTEGER PRIMARY KEY, data BLOB NOT NULL);')
            sIdx = 0
            gIdx = 0
            eIdx = 0
            stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { sessionId: activeSid, configOptions: [] } })}\n`)
          } else if (req.method === 'session/set_config_option') {
            stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { configOptions: [] } })}\n`)
          } else if (req.method === 'session/prompt') {
            promptNum++
            const text = req.params.prompt.filter((b) => b.type === 'text').map((b) => b.text).join('')
            promptsSeen.push(text)
            if (promptNum === 1) {
              const half = Math.floor(text.length / 2)
              db.prepare('INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, step_payload) VALUES (?, 14, 3, 0, ?, ?)').run(
                sIdx++,
                makeMeta('exec-1'),
                makeRealUser14Outer('exec-1', text, [text.slice(0, half), text.slice(half)]),
              )
              db.prepare('INSERT INTO gen_metadata (idx, data, size) VALUES (?, ?, 0)').run(gIdx++, Buffer.alloc(0))
              const headers = { 'content-type': 'application/json', accept: 'application/json, text/event-stream' }
              for (const h of mcp?.headers ?? []) headers[h.name.toLowerCase()] = h.value
              const callMcp = (name, args) =>
                fetch(mcp.url, {
                  method: 'POST',
                  headers,
                  body: JSON.stringify({ jsonrpc: '2.0', id: 1, method: 'tools/call', params: { name, arguments: args, _meta: { 'antigravity.google/conversation_id': activeSid } } }),
                }).then((res) => res.text())
              void (async () => {
                // Batch 1: 15(stop=2, f7=[c1]+sig) -> 132(outer140, status=9 -> 3)
                const c1 = { id: 'call_agy_0001', name: 'read', argumentsJson: '{"path":"a.ts"}', sig: fakeSig }
                db.prepare('INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, step_payload) VALUES (?, 15, 3, 0, ?, ?)').run(sIdx++, makeMeta('exec-1'), makeRealPlanner15Outer('exec-1', { stopReason: 2, toolCalls: [c1] }))
                const s1 = sIdx++
                db.prepare('INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, step_payload) VALUES (?, 132, 9, 0, ?, ?)').run(s1, makeMeta('exec-1', c1), makeReal132Outer('exec-1', c1, { status: 9, argEntries: [['path', 'a.ts']] }))
                await callMcp('read', { path: 'a.ts' })
                db.prepare('UPDATE steps SET status = 3, step_payload = ? WHERE idx = ?').run(makeReal132Outer('exec-1', c1, { status: 3, argEntries: [['path', 'a.ts']], resultText: 'FILE_A' }), s1)

                // Batch 2 (parallel): 15(stop=2, f7=[c2a, c2b]) -> 132(c2a) + 132(c2b)
                const c2a = { id: 'call_agy_0002a', name: 'grep', argumentsJson: '{"q":"x"}', sig: fakeSig }
                const c2b = { id: 'call_agy_0002b', name: 'read', argumentsJson: '{"path":"b.ts"}' }
                db.prepare('INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, step_payload) VALUES (?, 15, 3, 0, ?, ?)').run(sIdx++, makeMeta('exec-1'), makeRealPlanner15Outer('exec-1', { stopReason: 2, toolCalls: [c2a, c2b] }))
                const s2a = sIdx++
                const s2b = sIdx++
                db.prepare('INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, step_payload) VALUES (?, 132, 9, 0, ?, ?)').run(s2a, makeMeta('exec-1', c2a), makeReal132Outer('exec-1', c2a, { status: 9, argEntries: [['q', 'x']] }))
                db.prepare('INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, step_payload) VALUES (?, 132, 9, 0, ?, ?)').run(s2b, makeMeta('exec-1', c2b), makeReal132Outer('exec-1', c2b, { status: 9, argEntries: [['path', 'b.ts']] }))
                await Promise.all([
                  callMcp('grep', { q: 'x' }).then(() => {
                    db.prepare('UPDATE steps SET status = 3, step_payload = ? WHERE idx = ?').run(makeReal132Outer('exec-1', c2a, { status: 3, argEntries: [['q', 'x']], resultText: 'GREP_X' }), s2a)
                  }),
                  callMcp('read', { path: 'b.ts' }).then(() => {
                    db.prepare('UPDATE steps SET status = 3, step_payload = ? WHERE idx = ?').run(makeReal132Outer('exec-1', c2b, { status: 3, argEntries: [['path', 'b.ts']], resultText: 'FILE_B' }), s2b)
                  }),
                ])

                // Batch 3: 15(stop=2, f7=[c3]) -> 132(c3) -> final 15(stop=2, modifiedResponse)
                const c3 = { id: 'call_agy_0003', name: 'write', argumentsJson: '{"path":"c.ts"}', sig: fakeSig }
                db.prepare('INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, step_payload) VALUES (?, 15, 3, 0, ?, ?)').run(sIdx++, makeMeta('exec-1'), makeRealPlanner15Outer('exec-1', { stopReason: 2, toolCalls: [c3] }))
                const s3 = sIdx++
                db.prepare('INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, step_payload) VALUES (?, 132, 9, 0, ?, ?)').run(s3, makeMeta('exec-1', c3), makeReal132Outer('exec-1', c3, { status: 9, argEntries: [['path', 'c.ts']] }))
                await callMcp('write', { path: 'c.ts' })
                db.prepare('UPDATE steps SET status = 3, step_payload = ? WHERE idx = ?').run(makeReal132Outer('exec-1', c3, { status: 3, argEntries: [['path', 'c.ts']], resultText: 'WROTE_C' }), s3)

                const finalIdx = sIdx++
                db.prepare('INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, step_payload) VALUES (?, 15, 3, 0, ?, ?)').run(
                  finalIdx,
                  makeMeta('exec-1'),
                  makeRealPlanner15Outer('exec-1', { response: 'raw', modifiedResponse: 'REAL_3BATCH_DONE', stopReason: 2 }),
                )
                db.prepare('INSERT INTO executor_metadata (idx, data) VALUES (?, ?)').run(eIdx++, Buffer.concat([varintField(1, 4), varintField(3, finalIdx), strField(9, 'exec-1')]))
                stdout.write(`${JSON.stringify({ jsonrpc: '2.0', method: 'session/update', params: { sessionId: activeSid, update: { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'REAL_3BATCH_DONE' } } } })}\n`)
                stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { stopReason: 'end_turn' } })}\n`)
              })().catch(() => {})
            } else {
              db.prepare('INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, step_payload) VALUES (?, 14, 3, 0, ?, ?)').run(sIdx++, makeMeta('exec-2'), makeRealUser14Outer('exec-2', text, [text]))
              const ansIdx = sIdx++
              db.prepare('INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, step_payload) VALUES (?, 15, 3, 0, ?, ?)').run(ansIdx, makeMeta('exec-2'), makeRealPlanner15Outer('exec-2', { response: 'FOLLOW_REAL_OK', stopReason: 2 }))
              stdout.write(`${JSON.stringify({ jsonrpc: '2.0', method: 'session/update', params: { sessionId: activeSid, update: { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'FOLLOW_REAL_OK' } } } })}\n`)
              stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { stopReason: 'end_turn' } })}\n`)
            }
          } else if (req.method === 'session/close') {
            db?.close()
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
  addCleanup(t, () => runtime.dispose())

  const tools = [
    { name: 'read', description: 'Read', parameters: { type: 'object' } },
    { name: 'grep', description: 'Grep', parameters: { type: 'object' } },
    { name: 'write', description: 'Write', parameters: { type: 'object' } },
  ]
  const newSpy = t.mock.method(AcpProcess.prototype, 'newSession')
  try {
    const u1 = { id: 'u1', role: 'user', content: [{ type: 'text', text: 'run real 1.5.29 3 batches' }] }
    const r1 = await collect(runtime.stream({ model: 'gemini-4-argon', sessionId: 'S-REAL-3B', system: 'Sys.', tools, messages: [u1] }))
    const c1 = r1.find((c) => c.type === 'block-end' && c.block.type === 'tool-call')?.block
    assert.ok(c1)
    const conv = runtime.conversations.get('S-REAL-3B')
    const sid = conv.session.sessionId

    const m1 = [u1, { id: 'a1', role: 'assistant', source: { kind: 'model', provider: 'antigravity-acp' }, content: [c1] }, { id: 'tr1', role: 'tool', toolCallId: c1.id, content: [{ type: 'text', text: 'FILE_A' }] }]
    const r2 = await collect(runtime.stream({ model: 'gemini-4-argon', sessionId: 'S-REAL-3B', system: 'Sys.', tools, messages: m1 }))
    const c2Blocks = r2.filter((c) => c.type === 'block-end' && c.block.type === 'tool-call').map((c) => c.block)
    assert.equal(c2Blocks.length, 2)
    assert.equal(conv.session?.sessionId, sid)
    assert.equal(conv.parkedHandoff?.preCoveredCount, 3)
    assert.equal(conv.session?.trajectoryState?.cursors?.lastStepIdx, 2, 'proven Batch 1 must advance session.trajectoryState incrementally')

    const m2 = [
      ...m1,
      { id: 'a2', role: 'assistant', source: { kind: 'model', provider: 'antigravity-acp' }, content: c2Blocks },
      { id: 'tr2a', role: 'tool', toolCallId: c2Blocks[0].id, content: [{ type: 'text', text: 'GREP_X' }] },
      { id: 'tr2b', role: 'tool', toolCallId: c2Blocks[1].id, content: [{ type: 'text', text: 'FILE_B' }] },
    ]
    const r3 = await collect(runtime.stream({ model: 'gemini-4-argon', sessionId: 'S-REAL-3B', system: 'Sys.', tools, messages: m2 }))
    const c3 = r3.find((c) => c.type === 'block-end' && c.block.type === 'tool-call')?.block
    assert.ok(c3)
    assert.equal(conv.session?.sessionId, sid)
    assert.equal(conv.parkedHandoff?.preCoveredCount, 6)
    assert.equal(conv.session?.trajectoryState?.cursors?.lastStepIdx, 5, 'proven Batch 2 must advance session.trajectoryState incrementally')
    const fullB2 = computeSessionTrajectoryDigests(home, sid, [conv.session.trajectoryState.cursors])[0]
    assert.equal(fullB2?.ok, true)
    assert.equal(conv.session.trajectoryState.digest, fullB2.proof.digest, 'incremental parked digest must match full digest')

    const m3 = [
      ...m2,
      { id: 'a3', role: 'assistant', source: { kind: 'model', provider: 'antigravity-acp' }, content: [c3] },
      { id: 'tr3', role: 'tool', toolCallId: c3.id, content: [{ type: 'text', text: 'WROTE_C' }] },
    ]
    const rFinal = await collect(runtime.stream({ model: 'gemini-4-argon', sessionId: 'S-REAL-3B', system: 'Sys.', tools, messages: m3 }))
    assert.equal(rFinal.at(-1)?.reason.kind, 'stop')
    assert.equal(conv.session?.sessionId, sid)
    assert.equal(conv.liveDirty, false, 'final successful handoff on real 1.5.29 3-batch must be clean')
    assert.equal(conv.snapshot?.wirePrefixKeys?.length, 8)
    const cp = runtime.captureCheckpoint('S-REAL-3B', cleanAnchor(rFinal, 'a3b'))
    assert.ok(cp, 'final successful 3-batch handoff must produce clean checkpoint')
    assert.equal(cp.lastStepIdx, 8)
    assert.equal(conv.session?.trajectoryState?.cursors?.lastStepIdx, 8)
    const fullFinal = computeSessionTrajectoryDigests(home, sid, [conv.snapshot.cursors])[0]
    assert.equal(fullFinal?.ok, true)
    assert.equal(conv.snapshot.trajectoryDigest, fullFinal.proof.digest)

    const rFollow = await collect(
      runtime.stream({
        model: 'gemini-4-argon',
        sessionId: 'S-REAL-3B',
        system: 'Sys.',
        tools,
        messages: [...m3, makeOwnAssistant('a4', rFinal), { id: 'u2', role: 'user', content: [{ type: 'text', text: 'next turn real' }] }],
      }),
    )
    assert.equal(rFollow.at(-1)?.reason.kind, 'stop')
    assert.equal(conv.session?.sessionId, sid)
    assert.equal(newSpy.mock.callCount(), 1)
    assert.equal(promptsSeen.length, 2)
    assert.equal(promptsSeen[1].includes('<conversation_history>'), false)
  } finally {
    newSpy.mock.restore()
  }
})

test('CP3b r2 #279 part5: onPayload edits to adjacent or prior owned assistant miss wireMessageKey prefix match and survive in ACP, while untouched branch reuses', async (t) => {
  const logDir = makeTempDir(t, 'pi-agy-onpayload-part5-')
  const logFile = join(logDir, 'prompts.jsonl')
  const { runtime } = makeRuntime(t, { env: { FAKE_AGY_LOG: logFile } })

  const smDir = makeTempDir(t, 'pi-agy-sm-part5-')
  const sm = SessionManager.create(smDir, smDir)
  const sid = sm.getSessionId()
  const model = {
    id: 'gemini-4-argon',
    name: 'Argon',
    api: 'antigravity-acp',
    provider: 'antigravity-acp',
    baseUrl: 'acp://local',
    reasoning: true,
    input: ['text'],
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
    contextWindow: CONTEXT_WINDOW_1M,
    maxTokens: 65536,
  }

  const runPiTurn = async (userText, onPayload) => {
    sm.appendMessage({
      role: 'user',
      content: [{ type: 'text', text: userText }],
      timestamp: Date.now(),
    })
    const sync0 = inspectCommittedBranch(sm, 'antigravity-acp')
    runtime.syncBranchState(sid, sync0.state)
    const context = { messages: sm.buildSessionContext().messages, tools: [] }
    const s = streamPi(runtime, model, context, { sessionId: sid, onPayload })
    let finalMsg
    for await (const ev of s) {
      if (ev.type === 'done') finalMsg = ev.message
    }
    assert.ok(finalMsg && finalMsg.stopReason === 'stop')
    sm.appendMessage(finalMsg)
    const insp = inspectCommittedBranch(sm, 'antigravity-acp')
    runtime.syncBranchState(sid, insp.state)
    if (insp.anchorEvidence !== undefined) {
      const cp = runtime.captureCheckpoint(sid, insp.anchorEvidence)
      if (cp !== undefined) {
        sm.appendCustomEntry('pi-agy-checkpoint', cp)
        runtime.syncBranchState(sid, inspectCommittedBranch(sm, 'antigravity-acp').state)
      }
    }
    return finalMsg
  }

  await runPiTurn('turn 1')
  await runPiTurn('turn 2')
  const readLog = () => readJsonlLog(logFile)
  const sidLive = runtime.conversations.get(sid).session.sessionId

  // 1. Untouched request matching committed branch projection reuses live session without rebuild.
  await runPiTurn('turn 2b untouched')
  const afterUntouched = readLog().at(-1)
  assert.equal(afterUntouched.session, sidLive)
  assert.equal(afterUntouched.text.includes('<conversation_history>'), false)

  // 2. onPayload editing adjacent own assistant misses wireMessageKey prefix matching across live_fast, clean_checkpoint, and branch_checkpoint -> survives in ACP!
  await runPiTurn('turn 3 adj edit', (payload) => {
    const msgs = [...payload.messages]
    const adjIdx = msgs.length - 2
    msgs[adjIdx] = { ...msgs[adjIdx], content: [{ type: 'text', text: 'ONPAYLOAD EDITED ADJ' }] }
    return { ...payload, messages: msgs }
  })
  const afterAdj = readLog().at(-1)
  assert.notEqual(afterAdj.session, sidLive)
  assert.ok(afterAdj.text.includes('ONPAYLOAD EDITED ADJ'), 'onPayload edit to adjacent own answer must survive in ACP')

  // 3. onPayload editing prior owned assistant (index 1) also misses wireMessageKey prefix matching -> survives in ACP!
  await runPiTurn('turn 4 prior edit', (payload) => {
    const msgs = [...payload.messages]
    msgs[1] = { ...msgs[1], content: [{ type: 'text', text: 'ONPAYLOAD EDITED PRIOR' }] }
    return { ...payload, messages: msgs }
  })
  const afterPrior = readLog().at(-1)
  assert.ok(afterPrior.text.includes('ONPAYLOAD EDITED PRIOR'), 'onPayload edit to prior owned assistant must survive in ACP')
})

test('CP3b r2 Neon #273 part3 + #1 shorter live_fast + full-replay deferral: preserves confirmed-closed live prefix and defers resumable/artifact delete until install', async (t) => {
  // 1. Neon #273 part3: higher-covered checkpoint failing after closing live handle resumes preserved live SID instead of full session/new.
  {
    const logDir = makeTempDir(t, 'pi-agy-neon-273-')
    const logFile = join(logDir, 'prompts.jsonl')
    const { runtime, home } = makeRuntime(t, { env: { FAKE_AGY_LOG: logFile } })

    const u1 = { id: 'u1', role: 'user', content: [{ type: 'text', text: 'turn 1 live' }] }
    const c1 = await collect(
      runtime.stream({ model: 'gemini-4-argon', sessionId: 'S-NEON-273', system: 'Sys.', messages: [u1] }),
    )
    const a1 = makeOwnAssistant('a1', c1)
    const u2 = { id: 'u2', role: 'user', content: [{ type: 'text', text: 'turn 2 branch' }] }
    const c2 = await collect(
      runtime.stream({ model: 'gemini-4-argon', sessionId: 'S-NEON-273', system: 'Sys.', messages: [u1, a1, u2] }),
    )
    const a2 = makeOwnAssistant('a2', c2)
    const cpHigher = captureAnchoredCheckpoint(runtime, 'S-NEON-273', 'a2', a2)
    assert.ok(cpHigher)

    // Roll runtime back to a live session sidA covering only [u1, a1], while staging cpHigher covering [u1, a1, u2, a2].
    await runtime.resetConversation('S-NEON-273', { preserveArtifacts: true })
    await collect(
      runtime.stream({ model: 'gemini-4-argon', sessionId: 'S-NEON-273', system: 'Sys.', messages: [u1] }),
    )
    const sidA = runtime.conversations.get('S-NEON-273').session.sessionId
    assert.notEqual(sidA, cpHigher.acpSessionId)
    stageCheckpoint(runtime, 'S-NEON-273', cpHigher)

    const newSpy = t.mock.method(AcpProcess.prototype, 'newSession')
    const resumeSpy = t.mock.method(AcpProcess.prototype, 'resumeSession')
    const forkFail = t.mock.method(AcpProcess.prototype, 'forkSession', async () => {
      throw new JsonRpcRemoteError('session/fork', { code: -32603, message: 'higher cp fork failed' })
    })
    try {
      const res = await collect(
        runtime.stream({
          model: 'gemini-4-argon',
          sessionId: 'S-NEON-273',
          system: 'Sys.',
          messages: [u1, a1, u2, a2, { id: 'u3', role: 'user', content: [{ type: 'text', text: 'turn 3' }] }],
        }),
      )
      assert.equal(res.at(-1)?.reason.kind, 'stop')
      assert.equal(newSpy.mock.callCount(), 0, 'must resume confirmed-closed live sidA instead of full session/new')
      assert.equal(resumeSpy.mock.callCount(), 1)
      assert.equal(resumeSpy.mock.calls[0].arguments[0].sessionId, sidA)
      assert.equal(runtime.conversations.get('S-NEON-273').session.sessionId, sidA)
      assert.equal(existsSync(join(home, 'agy', 'conversations', `${sidA}.db`)), true)
      const lastPrompt = readFileSync(logFile, 'utf8').trim().split('\n').map((l) => JSON.parse(l)).at(-1)
      assert.equal(lastPrompt.session, sidA)
      assert.equal(lastPrompt.text.includes('turn 1 live'), false, 'covered u1/a1 must not be replayed')
      assert.ok(lastPrompt.text.includes('turn 2 branch'))
      assert.ok(lastPrompt.text.includes('turn 3'))
    } finally {
      newSpy.mock.restore()
      resumeSpy.mock.restore()
      forkFail.mock.restore()
    }
  }

  // 2. Full-replay fallback preserves resumableSessions + artifacts across ensureCapacity failure, abort, and establishSession failure.
  {
    const { runtime, home } = makeRuntime(t)
    const u1 = { id: 'u1', role: 'user', content: [{ type: 'text', text: 'dormant seed' }] }
    await collect(
      runtime.stream({ model: 'gemini-4-argon', sessionId: 'S-FULL-DEFER', system: 'Sys. v1', messages: [u1] }),
    )
    const conv = runtime.conversations.get('S-FULL-DEFER')
    const sid1 = conv.session.sessionId
    const dbPath = join(home, 'agy', 'conversations', `${sid1}.db`)
    await runtime.parkOrCloseIdleSession(conv)
    assert.equal(runtime.resumableSessions.has('S-FULL-DEFER'), true)
    assert.equal(existsSync(dbPath), true)

    // (a) ensureCapacity failure preserves resumableSessions + dbPath.
    const capFail = t.mock.method(runtime, 'ensureCapacity', async () => {
      throw new LlmError('capacity reached', 'RATE_LIMIT', { kind: 'rate_limit', disposition: 'transient' })
    })
    try {
      await assert.rejects(
        () =>
          collect(
            runtime.stream({
              model: 'gemini-4-argon',
              sessionId: 'S-FULL-DEFER',
              system: 'Sys. v2',
              messages: [{ id: 'u2', role: 'user', content: [{ type: 'text', text: 'cap fail' }] }],
            }),
          ),
        (err) => err?.code === 'RATE_LIMIT',
      )
      assert.equal(runtime.resumableSessions.has('S-FULL-DEFER'), true)
      assert.equal(existsSync(dbPath), true)
    } finally {
      capFail.mock.restore()
    }

    // (b) session/new failure inside establishSession preserves resumableSessions + dbPath.
    const newFail = t.mock.method(AcpProcess.prototype, 'newSession', async () => {
      throw new JsonRpcRemoteError('session/new', { code: -32603, message: 'new session failed' })
    })
    try {
      await assert.rejects(
        () =>
          collect(
            runtime.stream({
              model: 'gemini-4-argon',
              sessionId: 'S-FULL-DEFER',
              system: 'Sys. v2',
              messages: [{ id: 'u2', role: 'user', content: [{ type: 'text', text: 'new fail' }] }],
            }),
          ),
        (err) => err?.code === 'PROVIDER_ERROR',
      )
      assert.equal(runtime.resumableSessions.has('S-FULL-DEFER'), true)
      assert.equal(existsSync(dbPath), true)
    } finally {
      newFail.mock.restore()
    }

    // (c) Abort during establishSession preserves resumableSessions + dbPath.
    const acNew = new AbortController()
    const origNew = AcpProcess.prototype.newSession
    const abortNew = t.mock.method(AcpProcess.prototype, 'newSession', async function (params, listener, timeoutMs) {
      const res = await origNew.call(this, params, listener, timeoutMs)
      acNew.abort()
      return res
    })
    try {
      const aborted = await collect(
        runtime.stream({
          model: 'gemini-4-argon',
          sessionId: 'S-FULL-DEFER',
          system: 'Sys. v2',
          signal: acNew.signal,
          messages: [{ id: 'u2', role: 'user', content: [{ type: 'text', text: 'abort new' }] }],
        }),
      )
      assert.equal(aborted.at(-1)?.reason.kind, 'aborted')
      assert.equal(runtime.resumableSessions.has('S-FULL-DEFER'), true)
      assert.equal(existsSync(dbPath), true)
    } finally {
      abortNew.mock.restore()
    }

    // (d) Successful establishSession cleans up superseded resumableSessions entry and uncheckpointed dbPath.
    const okRes = await collect(
      runtime.stream({
        model: 'gemini-4-argon',
        sessionId: 'S-FULL-DEFER',
        system: 'Sys. v2',
        messages: [{ id: 'u2', role: 'user', content: [{ type: 'text', text: 'new ok' }] }],
      }),
    )
    assert.equal(okRes.at(-1)?.reason.kind, 'stop')
    assert.equal(runtime.resumableSessions.has('S-FULL-DEFER'), false)
    assert.equal(existsSync(dbPath), false)
  }

  // 3. #1 shorter live_fast SID guard: live_fast must not execute against a mismatched replacement conv.session SID.
  {
    const { runtime } = makeRuntime(t)
    const u1 = { id: 'u1', role: 'user', content: [{ type: 'text', text: 'live A' }] }
    const c1 = await collect(
      runtime.stream({ model: 'gemini-4-argon', sessionId: 'S-LIVE-SID', system: 'Sys.', messages: [u1] }),
    )
    const a1 = makeOwnAssistant('a1', c1)
    const conv = runtime.conversations.get('S-LIVE-SID')
    const origSid = conv.session.sessionId
    const promptSids = []
    const origPrompt = AcpProcess.prototype.prompt
    const promptSpy = t.mock.method(AcpProcess.prototype, 'prompt', async function (sessionId, prompt) {
      promptSids.push(sessionId)
      return origPrompt.call(this, sessionId, prompt)
    })
    // Simulate a replacement handle on the same live worker without matching snapshot/claim for origSid.
    conv.session.sessionId = 's-mismatched-replacement'
    try {
      const res = await collect(
        runtime.stream({
          model: 'gemini-4-argon',
          sessionId: 'S-LIVE-SID',
          system: 'Sys.',
          messages: [u1, a1, { id: 'u2', role: 'user', content: [{ type: 'text', text: 'follow' }] }],
        }),
      )
      assert.equal(res.at(-1)?.reason.kind, 'stop')
      assert.ok(promptSids.length >= 1, 'prompt spy must observe string sessionIds')
      assert.equal(promptSids.every((id) => typeof id === 'string' && id.length > 0), true)
      assert.equal(promptSids.includes('s-mismatched-replacement'), false, 'live_fast must never prompt mismatched SID')
      assert.notEqual(origSid, 's-mismatched-replacement')
    } finally {
      promptSpy.mock.restore()
    }
  }
})

test('CP3b r4: no pending input or whitespace/empty input rejects with INVALID_REQUEST instead of downgrading to shorter checkpoint, while preserving mixed partial tails', async (t) => {
  const logDir = makeTempDir(t, 'pi-agy-no-downgrade-')
  const logFile = join(logDir, 'prompts.jsonl')
  const { runtime } = makeRuntime(t, { env: { FAKE_AGY_LOG: logFile } })

  const u1 = { id: 'u1', role: 'user', content: [{ type: 'text', text: 'turn 1' }] }
  const c1 = await collect(
    runtime.stream({ model: 'gemini-4-argon', sessionId: 'S-NO-DOWNGRADE', system: 'Sys.', messages: [u1] }),
  )
  const a1 = makeOwnAssistant('a1', c1)
  const cp1 = captureAnchoredCheckpoint(runtime, 'S-NO-DOWNGRADE', 'a1', a1)
  assert.ok(cp1)
  stageCheckpoint(runtime, 'S-NO-DOWNGRADE', cp1)

  const u2 = { id: 'u2', role: 'user', content: [{ type: 'text', text: 'turn 2' }] }
  const c2 = await collect(
    runtime.stream({ model: 'gemini-4-argon', sessionId: 'S-NO-DOWNGRADE', system: 'Sys.', messages: [u1, a1, u2] }),
  )
  const a2 = makeOwnAssistant('a2', c2)

  const forkSpy = t.mock.method(AcpProcess.prototype, 'forkSession')
  const newSpy = t.mock.method(AcpProcess.prototype, 'newSession')
  const promptSpy = t.mock.method(AcpProcess.prototype, 'prompt')
  try {
    // 1. Exact [u1, a1, u2, a2] with no pending input must fail INVALID_REQUEST (never fork cp1 with [u2, a2]).
    await assert.rejects(
      () =>
        collect(
          runtime.stream({
            model: 'gemini-4-argon',
            sessionId: 'S-NO-DOWNGRADE',
            system: 'Sys.',
            messages: [u1, a1, u2, a2],
          }),
        ),
      (err) => err?.code === 'INVALID_REQUEST' && err?.kind === 'empty_request',
    )

    // 2. Trailing whitespace-only or empty user input also rejects INVALID_REQUEST instead of downgrading to cp1.
    for (const emptyTail of [
      { id: 'u-ws', role: 'user', content: [{ type: 'text', text: '   \n\t  ' }] },
      { id: 'u-empty', role: 'user', content: [] },
    ]) {
      await assert.rejects(
        () =>
          collect(
            runtime.stream({
              model: 'gemini-4-argon',
              sessionId: 'S-NO-DOWNGRADE',
              system: 'Sys.',
              messages: [u1, a1, u2, a2, emptyTail],
            }),
          ),
        (err) => err?.code === 'INVALID_REQUEST' && err?.kind === 'empty_request',
      )
    }

    assert.equal(forkSpy.mock.callCount(), 0)
    assert.equal(newSpy.mock.callCount(), 0)
    assert.equal(promptSpy.mock.callCount(), 0)

    // 3. Genuinely new retained partial mixed tail after [u1, a1, u2, a2] still replays on the live session.
    const u3 = { id: 'u3', role: 'user', content: [{ type: 'text', text: 'partial turn 3' }] }
    const a3Partial = {
      id: 'a3-partial',
      role: 'assistant',
      source: { kind: 'model', provider: 'other-provider' },
      content: [{ type: 'text', text: 'retained partial observation' }],
    }
    const res = await collect(
      runtime.stream({
        model: 'gemini-4-argon',
        sessionId: 'S-NO-DOWNGRADE',
        system: 'Sys.',
        messages: [u1, a1, u2, a2, u3, a3Partial],
      }),
    )
    assert.equal(res.at(-1)?.reason.kind, 'stop')
    assert.equal(forkSpy.mock.callCount(), 0)
    assert.equal(newSpy.mock.callCount(), 0)
    assert.equal(promptSpy.mock.callCount(), 1)
    const sentPrompt = readFileSync(logFile, 'utf8').trim().split('\n').map((l) => JSON.parse(l)).at(-1)
    assert.ok(sentPrompt.text.includes('retained partial observation'))
    assert.equal(sentPrompt.text.includes('turn 1'), false)
  } finally {
    forkSpy.mock.restore()
    newSpy.mock.restore()
    promptSpy.mock.restore()
  }
})

test('CP3b r3 (#314): non-steered parked batch followed by max_tokens continuation advances clean checkpoint and reuses live SID', async (t) => {
  const logDir = makeTempDir(t, 'pi-agy-park-maxtok-')
  const logFile = join(logDir, 'prompts.jsonl')
  const { runtime, home } = makeRuntime(t, {
    env: { FAKE_AGY_LOG: logFile, FAKE_AGY_REALISTIC_STEPS: '1' },
  })
  const tools = [{ name: 'bash', description: 'Run', parameters: { type: 'object' } }]
  const newSpy = t.mock.method(AcpProcess.prototype, 'newSession')
  const forkSpy = t.mock.method(AcpProcess.prototype, 'forkSession')
  const resumeSpy = t.mock.method(AcpProcess.prototype, 'resumeSession')
  try {
    const u1 = {
      id: 'u1',
      role: 'user',
      content: [{ type: 'text', text: 'INPLACE_CALL bash {"cmd":"ls"}\nMAXTOK' }],
    }
    const r1a = await collect(
      runtime.stream({ model: 'gemini-4-argon', sessionId: 'S-PARK-MAXTOK', system: 'Sys.', tools, messages: [u1] }),
    )
    const tc1 = r1a.find((c) => c.type === 'block-end' && c.block.type === 'tool-call')?.block
    assert.ok(tc1)
    const conv = runtime.conversations.get('S-PARK-MAXTOK')
    const sid = conv.session.sessionId

    const msgsAfterTool = [
      u1,
      { id: 'a1', role: 'assistant', source: { kind: 'model', provider: 'antigravity-acp' }, content: [tc1] },
      { id: 'tr1', role: 'tool', toolCallId: tc1.id, content: [{ type: 'text', text: 'LS_OUT' }] },
    ]
    const r1b = await collect(
      runtime.stream({ model: 'gemini-4-argon', sessionId: 'S-PARK-MAXTOK', system: 'Sys.', tools, messages: msgsAfterTool }),
    )
    assert.equal(r1b.at(-1)?.reason.kind, 'stop')
    assert.equal(conv.session?.sessionId, sid)
    assert.equal(conv.liveDirty, false, 'non-steered parked batch + MAXTOK continuation must clear liveDirty')
    assert.equal(conv.snapshot?.wirePrefixKeys?.length, 3)
    const postCursors = readSessionCursors(home, sid)
    const cp = runtime.captureCheckpoint('S-PARK-MAXTOK', cleanAnchor(r1b, 'a2'))
    assert.ok(cp, 'non-steered parked batch + MAXTOK continuation must publish clean checkpoint')
    assert.equal(cp.lastStepIdx, postCursors.lastStepIdx)
    assert.equal(cp.wirePrefixKeys.length, 4)

    // Park idle session (clears conv.session and conv.snapshot), then resume same SID cleanly!
    await runtime.parkOrCloseIdleSession(conv)

    const msgsBeforeU2 = [...msgsAfterTool, makeOwnAssistant('a2', r1b)]
    const r2 = await collect(
      runtime.stream({
        model: 'gemini-4-argon',
        sessionId: 'S-PARK-MAXTOK',
        system: 'Sys.',
        tools,
        messages: [...msgsBeforeU2, { id: 'u2', role: 'user', content: [{ type: 'text', text: 'after maxtok' }] }],
      }),
    )
    assert.equal(r2.at(-1)?.reason.kind, 'stop')
    assert.equal(conv.session?.sessionId, sid)
    assert.equal(newSpy.mock.callCount(), 1)
    assert.equal(forkSpy.mock.callCount(), 0)
    assert.equal(resumeSpy.mock.callCount(), 1)
    const cpAfterResume = runtime.captureCheckpoint('S-PARK-MAXTOK', cleanAnchor(r2, 'a3'))
    assert.ok(cpAfterResume)
    assert.equal(cpAfterResume.wirePrefixKeys.length, 6)
    const prompts = readFileSync(logFile, 'utf8').trim().split('\n').map((l) => JSON.parse(l))
    assert.equal(prompts.at(-1).text.includes('<conversation_history>'), false)
    assert.match(prompts.at(-1).text, /after maxtok/)
  } finally {
    newSpy.mock.restore()
    forkSpy.mock.restore()
    resumeSpy.mock.restore()
  }

  // Negative check: appended 132 DONE + unproved trailing 132 during continuation must NOT publish clean!
  const { PassThrough } = await import('node:stream')
  const { DatabaseSync } = await import('node:sqlite')
  const { mkdirSync } = await import('node:fs')
  const homeNeg = makeTempDir(t, 'pi-agy-maxtok-neg-')
  const openDbs = []
  let pCount = 0
  const varint = pbVarint
  const strField = pbStringField
  const bytesField = pbBytesField
  const varintField = pbVarintField
  const chatCall = (tc) => Buffer.concat([strField(1, tc.id), strField(2, tc.name), strField(3, tc.argumentsJson)])
  const stepMeta = (execId, tc) => Buffer.concat([...(tc ? [bytesField(4, chatCall(tc))] : []), strField(12, execId)])
  const planner15 = (text, sr, toolCalls = []) =>
    Buffer.concat([...(text ? [strField(1, text)] : []), ...toolCalls.map((tc) => bytesField(7, chatCall(tc))), varintField(12, sr)])
  const genaiStruct = (obj) =>
    Buffer.concat(
      Object.entries(obj).map(([k, v]) =>
        bytesField(1, Buffer.concat([strField(1, k), bytesField(2, strField(3, String(v)))])),
      ),
    )
  const genericCall = (id, name, args) =>
    bytesField(3, Buffer.concat([strField(1, id), bytesField(6, Buffer.concat([strField(1, name), strField(2, 'host'), bytesField(3, genaiStruct(args))]))]))
  const genericDone = (id, name, args, resultText) =>
    Buffer.concat([
      bytesField(2, bytesField(9, Buffer.concat([strField(1, id), bytesField(7, Buffer.concat([strField(1, name), strField(2, 'host'), bytesField(7, strField(3, resultText))]))]))),
      genericCall(id, name, args),
    ])

  const rNeg = new AntigravityRuntime({
    config: { ...DEFAULT_CONFIG, command: fakeAgy, home: homeNeg, requireDoorstop: false, parkSettleMs: 30 },
    spawnAcp: () => {
      const stdin = new PassThrough()
      const stdout = new PassThrough()
      const exited = Promise.withResolvers()
      const sid = 's-maxtok-neg'
      let db
      let sIdx = 0
      let mcp = null
      const terminate = () => {
        for (const d of openDbs) { try { d.close() } catch {} }
        stdin.destroy()
        stdout.end()
        exited.resolve({ code: 0, signal: null })
      }
      stdin.on('data', (chunk) => {
        for (const line of String(chunk).split('\n').filter(Boolean)) {
          const req = JSON.parse(line)
          if (req.method === 'initialize') {
            stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { protocolVersion: 1, agentInfo: { name: 'fake', version: '1.5.29' } } })}\n`)
          } else if (req.method === 'session/new') {
            mcp = req.params.mcpServers?.[0] ?? null
            const convDir = join(homeNeg, 'agy', 'conversations')
            mkdirSync(convDir, { recursive: true })
            db = new DatabaseSync(join(convDir, `${sid}.db`))
            openDbs.push(db)
            db.exec('CREATE TABLE steps (idx INTEGER PRIMARY KEY, step_type INTEGER NOT NULL, status INTEGER NOT NULL, has_subtrajectory INTEGER NOT NULL DEFAULT 0, metadata BLOB, error_details BLOB, task_details BLOB, step_payload BLOB); CREATE TABLE gen_metadata (idx INTEGER PRIMARY KEY, data BLOB NOT NULL, size INTEGER NOT NULL DEFAULT 0); CREATE TABLE executor_metadata (idx INTEGER PRIMARY KEY, data BLOB NOT NULL);')
            sIdx = 0
            stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { sessionId: sid, configOptions: [] } })}\n`)
          } else if (req.method === 'session/set_config_option') {
            stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { configOptions: [] } })}\n`)
          } else if (req.method === 'session/prompt') {
            pCount++
            const text = req.params.prompt.filter((b) => b.type === 'text').map((b) => b.text).join('')
            if (pCount === 1) {
              const tc = { id: 'agy-m1', name: 'bash', argumentsJson: '{"cmd":"ls"}' }
              db.prepare('INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, step_payload) VALUES (?, 14, 3, 0, ?, ?)').run(sIdx++, stepMeta('exec-1'), strField(1, text))
              db.prepare('INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, step_payload) VALUES (?, 15, 3, 0, ?, ?)').run(sIdx++, stepMeta('exec-1'), planner15(undefined, 2, [tc]))
              const headers = { 'content-type': 'application/json', accept: 'application/json, text/event-stream' }
              for (const h of mcp?.headers ?? []) headers[h.name.toLowerCase()] = h.value
              void fetch(mcp.url, {
                method: 'POST',
                headers,
                body: JSON.stringify({ jsonrpc: '2.0', id: 1, method: 'tools/call', params: { name: 'bash', arguments: { cmd: 'ls' }, _meta: { 'antigravity.google/conversation_id': sid } } }),
              }).then(async (res) => {
                await res.text()
                db.prepare('INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, step_payload) VALUES (?, 132, 3, 0, ?, ?)').run(sIdx++, stepMeta('exec-1', tc), genericDone(tc.id, 'bash', { cmd: 'ls' }, 'OK'))
                db.prepare('INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, step_payload) VALUES (?, 15, 3, 0, ?, ?)').run(sIdx++, stepMeta('exec-1'), planner15('part1 ', 3))
                stdout.write(`${JSON.stringify({ jsonrpc: '2.0', method: 'session/update', params: { sessionId: sid, update: { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'part1 ' } } } })}\n`)
                stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { stopReason: 'max_tokens' } })}\n`)
              }).catch(() => {})
            } else {
              db.prepare('INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, step_payload) VALUES (?, 14, 3, 0, ?, ?)').run(sIdx++, stepMeta('exec-1'), strField(1, text))
              // Inject an unproved stray 132 during continuation before final 15!
              db.prepare('INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, step_payload) VALUES (?, 132, 9, 0, ?, ?)').run(sIdx++, stepMeta('exec-1', { id: 'stray', name: 'bash', argumentsJson: '{}' }), genericCall('stray', 'bash', {}))
              db.prepare('INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, step_payload) VALUES (?, 15, 3, 0, ?, ?)').run(sIdx++, stepMeta('exec-1'), planner15('part2', 2))
              stdout.write(`${JSON.stringify({ jsonrpc: '2.0', method: 'session/update', params: { sessionId: sid, update: { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'part2' } } } })}\n`)
              stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { stopReason: 'end_turn' } })}\n`)
            }
          } else if (req.method === 'session/close') {
            db?.close()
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
  addCleanup(t, () => rNeg.dispose())

  const uNeg = { id: 'uneg', role: 'user', content: [{ type: 'text', text: 'run' }] }
  const pNeg1 = await collect(rNeg.stream({ model: 'gemini-4-argon', sessionId: 'S-MAXTOK-NEG', tools, messages: [uNeg] }))
  const tcNeg = pNeg1.find((c) => c.type === 'block-end' && c.block.type === 'tool-call')?.block
  const pNeg2 = await collect(
    rNeg.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-MAXTOK-NEG',
      tools,
      messages: [uNeg, { id: 'aneg', role: 'assistant', source: { kind: 'model', provider: 'antigravity-acp' }, content: [tcNeg] }, { id: 'trneg', role: 'tool', toolCallId: tcNeg.id, content: [{ type: 'text', text: 'OK' }] }],
    }),
  )
  assert.equal(pNeg2.at(-1)?.reason.kind, 'stop')
  assert.equal(rNeg.conversations.get('S-MAXTOK-NEG').liveDirty, true, 'stray unproved row in continuation must block clean advancement')
  assert.equal(rNeg.captureCheckpoint('S-MAXTOK-NEG', cleanAnchor(pNeg2, 'an1')), undefined)
})

test('CP4 #335.2: non-clean completed paths (length/refusal/no-15) promote verified tool snapshot and keep unproved rows unpromoted', async (t) => {
  const { PassThrough } = await import('node:stream')
  const { DatabaseSync } = await import('node:sqlite')
  const { mkdirSync } = await import('node:fs')
  const logDir = makeTempDir(t, 'pi-agy-nonclean-comp-')
  const logFile = join(logDir, 'prompts.jsonl')

  const tools = [{ name: 'bash', description: 'Run', parameters: { type: 'object' } }]

  // 1. MAXTOK with longDecodeContinuations=0 (length) and STOP refusal both promote verifiedToolSnapshot and avoid replay on next turn.
  for (const variant of [
    { sidKey: 'S-LEN0', prompt: 'INPLACE_CALL bash {"cmd":"len0"}\nMAXTOK', longDecodeContinuations: 0, expectReason: 'max-tokens', prefixMarker: 'len0', partialText: 'part-one' },
    { sidKey: 'S-REFUSAL', prompt: 'INPLACE_CALL bash {"cmd":"ref"}\nSAY refused\nSTOP refusal', longDecodeContinuations: 3, expectReason: 'stop', prefixMarker: 'INPLACE_CALL bash {"cmd":"ref"}', partialText: 'refused' },
  ]) {
    const { runtime } = makeRuntime(t, {
      config: { longDecodeContinuations: variant.longDecodeContinuations },
      env: { FAKE_AGY_LOG: logFile, FAKE_AGY_REALISTIC_STEPS: '1' },
    })
    const u1 = { id: 'u1', role: 'user', content: [{ type: 'text', text: variant.prompt }] }
    const r1a = await collect(
      runtime.stream({ model: 'gemini-4-argon', sessionId: variant.sidKey, system: 'Sys.', tools, messages: [u1] }),
    )
    const tc1 = r1a.find((c) => c.type === 'block-end' && c.block.type === 'tool-call')?.block
    assert.ok(tc1)
    const conv = runtime.conversations.get(variant.sidKey)
    const sid = conv.session.sessionId
    const msgs1b = [
      u1,
      { id: 'a1', role: 'assistant', source: { kind: 'model', provider: 'antigravity-acp' }, content: [tc1] },
      { id: 'tr1', role: 'tool', toolCallId: tc1.id, content: [{ type: 'text', text: 'TOOL_OUT' }] },
    ]
    const r1b = await collect(
      runtime.stream({ model: 'gemini-4-argon', sessionId: variant.sidKey, system: 'Sys.', tools, messages: msgs1b }),
    )
    assert.equal(r1b.at(-1)?.reason.kind, variant.expectReason)
    assert.equal(conv.liveDirty, true, `${variant.sidKey}: non-clean completed must keep liveDirty=true`)
    assert.equal(runtime.captureCheckpoint(variant.sidKey, cleanAnchor(r1b, 'a-nc')), undefined, `${variant.sidKey}: must not publish clean checkpoint`)
    assert.equal(conv.verifiedToolSnapshot?.wirePrefixKeys?.length, 3, `${variant.sidKey}: must promote verifiedToolSnapshot`)
    assert.equal(conv.verifiedToolSnapshot?.cursors?.lastStepIdx, 2, `${variant.sidKey}: snapshot must stop at verified 132`)

    const r2 = await collect(
      runtime.stream({
        model: 'gemini-4-argon',
        sessionId: variant.sidKey,
        system: 'Sys.',
        tools,
        messages: [...msgs1b, makeOwnAssistant('a2', r1b), { id: 'u2', role: 'user', content: [{ type: 'text', text: 'SAY follow_ok' }] }],
      }),
    )
    assert.equal(r2.at(-1)?.reason.kind, 'stop')
    assert.equal(conv.session?.sessionId, sid)
    const prompts = readFileSync(logFile, 'utf8').trim().split('\n').map((l) => JSON.parse(l))
    assert.equal(prompts.at(-1).text.includes(variant.prefixMarker), false, `${variant.sidKey}: proven user prompt stays in prefix`)
    assert.equal(prompts.at(-1).text.includes('TOOL_OUT'), false, `${variant.sidKey}: proven tool output stays in prefix`)
    assert.equal(prompts.at(-1).text.includes(variant.partialText), true, `${variant.sidKey}: uncovered partial stays in delta tail`)
  }

  // 2. Unproved 132 (status=9) on SAY partial + STOP end_turn must NOT promote verifiedToolSnapshot.
  const homeUnp = makeTempDir(t, 'pi-agy-nonclean-unp-')
  const openDbs = []
  const varint = pbVarint
  const strField = pbStringField
  const bytesField = pbBytesField
  const varintField = pbVarintField
  const chatCall = (tc) => Buffer.concat([strField(1, tc.id), strField(2, tc.name), strField(3, tc.argumentsJson)])
  const stepMeta = (execId, tc) => Buffer.concat([...(tc ? [bytesField(4, chatCall(tc))] : []), strField(12, execId)])
  const planner15 = (text, sr, toolCalls = []) =>
    Buffer.concat([...(text ? [strField(1, text)] : []), ...toolCalls.map((tc) => bytesField(7, chatCall(tc))), varintField(12, sr)])
  const genericCall = (id, name) =>
    bytesField(3, Buffer.concat([strField(1, id), bytesField(6, Buffer.concat([strField(1, name), strField(2, 'host'), bytesField(3, Buffer.alloc(0))]))]))

  const rUnp = new AntigravityRuntime({
    config: { ...DEFAULT_CONFIG, command: fakeAgy, home: homeUnp, requireDoorstop: false, parkSettleMs: 30 },
    spawnAcp: () => {
      const stdin = new PassThrough()
      const stdout = new PassThrough()
      const exited = Promise.withResolvers()
      const sid = 's-unp-nonclean'
      let db
      let sIdx = 0
      let mcp = null
      const terminate = () => {
        for (const d of openDbs) { try { d.close() } catch {} }
        stdin.destroy()
        stdout.end()
        exited.resolve({ code: 0, signal: null })
      }
      stdin.on('data', (chunk) => {
        for (const line of String(chunk).split('\n').filter(Boolean)) {
          const req = JSON.parse(line)
          if (req.method === 'initialize') {
            stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { protocolVersion: 1, agentInfo: { name: 'fake', version: '1.5.29' } } })}\n`)
          } else if (req.method === 'session/new') {
            mcp = req.params.mcpServers?.[0] ?? null
            const convDir = join(homeUnp, 'agy', 'conversations')
            mkdirSync(convDir, { recursive: true })
            db = new DatabaseSync(join(convDir, `${sid}.db`))
            openDbs.push(db)
            db.exec('CREATE TABLE steps (idx INTEGER PRIMARY KEY, step_type INTEGER NOT NULL, status INTEGER NOT NULL, has_subtrajectory INTEGER NOT NULL DEFAULT 0, metadata BLOB, error_details BLOB, task_details BLOB, step_payload BLOB); CREATE TABLE gen_metadata (idx INTEGER PRIMARY KEY, data BLOB NOT NULL, size INTEGER NOT NULL DEFAULT 0); CREATE TABLE executor_metadata (idx INTEGER PRIMARY KEY, data BLOB NOT NULL);')
            sIdx = 0
            stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { sessionId: sid, configOptions: [] } })}\n`)
          } else if (req.method === 'session/set_config_option') {
            stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { configOptions: [] } })}\n`)
          } else if (req.method === 'session/prompt') {
            const text = req.params.prompt.filter((b) => b.type === 'text').map((b) => b.text).join('')
            const tc = { id: 'agy-unp1', name: 'bash', argumentsJson: '{}' }
            db.prepare('INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, step_payload) VALUES (?, 14, 3, 0, ?, ?)').run(sIdx++, stepMeta('exec-1'), strField(1, text))
            db.prepare('INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, step_payload) VALUES (?, 15, 3, 0, ?, ?)').run(sIdx++, stepMeta('exec-1'), planner15(undefined, 2, [tc]))
            db.prepare('INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, step_payload) VALUES (?, 132, 9, 0, ?, ?)').run(sIdx++, stepMeta('exec-1', tc), genericCall(tc.id, 'bash'))
            const headers = { 'content-type': 'application/json', accept: 'application/json, text/event-stream' }
            for (const h of mcp?.headers ?? []) headers[h.name.toLowerCase()] = h.value
            void fetch(mcp.url, {
              method: 'POST',
              headers,
              body: JSON.stringify({ jsonrpc: '2.0', id: 1, method: 'tools/call', params: { name: 'bash', arguments: {}, _meta: { 'antigravity.google/conversation_id': sid } } }),
            }).then(async (res) => {
              await res.text()
              // Leave 132 status=9 unproved and return end_turn without final 15.
              stdout.write(`${JSON.stringify({ jsonrpc: '2.0', method: 'session/update', params: { sessionId: sid, update: { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'partial' } } } })}\n`)
              stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { stopReason: 'end_turn' } })}\n`)
            }).catch(() => {})
          } else if (req.method === 'session/close') {
            db?.close()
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
  addCleanup(t, () => rUnp.dispose())

  const uUnp = { id: 'uunp', role: 'user', content: [{ type: 'text', text: 'run' }] }
  const rU1 = await collect(rUnp.stream({ model: 'gemini-4-argon', sessionId: 'S-UNP-NC', tools, messages: [uUnp] }))
  const tcUnp = rU1.find((c) => c.type === 'block-end' && c.block.type === 'tool-call')?.block
  const rU2 = await collect(
    rUnp.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-UNP-NC',
      tools,
      messages: [
        uUnp,
        { id: 'aunp', role: 'assistant', source: { kind: 'model', provider: 'antigravity-acp' }, content: [tcUnp] },
        { id: 'trunp', role: 'tool', toolCallId: tcUnp.id, content: [{ type: 'text', text: 'OK' }] },
      ],
    }),
  )
  assert.equal(rU2.at(-1)?.reason.kind, 'stop')
  const convUnp = rUnp.conversations.get('S-UNP-NC')
  assert.equal(convUnp.liveDirty, true)
  assert.equal(convUnp.verifiedToolSnapshot, undefined, 'unproved 132 must never promote verifiedToolSnapshot')
  assert.equal(rUnp.captureCheckpoint('S-UNP-NC', cleanAnchor(rU2, 'a-unp')), undefined)
})

test('CP4 #367.1: onPayload adding text or image to parked tool-calling assistant abandons handoff, replays edit or rejects unsupported image', async (t) => {
  const logDir = makeTempDir(t, 'pi-agy-onpayload-vis-')
  const logFile = join(logDir, 'prompts.jsonl')

  const piModel = {
    id: 'gemini-4-argon',
    provider: 'antigravity-acp',
    api: 'antigravity-acp',
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
  }
  const piSystem = {
    role: 'system',
    content: 'Sys.',
    timestamp: 0,
    toolsAdded: [
      {
        name: 'bash',
        description: 'Run',
        parameters: { type: 'object', properties: { cmd: { type: 'string' } } },
      },
    ],
  }
  const readPrompts = () =>
    readFileSync(logFile, 'utf8')
      .trim()
      .split('\n')
      .map((l) => JSON.parse(l))

  // 1. Adding text in second onPayload (keeping call id/name/args fixed) abandons parked handoff and replays the edit without re-running the tool.
  {
    const { runtime } = makeRuntime(t, { env: { FAKE_AGY_LOG: logFile, FAKE_AGY_REALISTIC_STEPS: '1' } })
    const s1 = streamPi(runtime, piModel, {
      messages: [
        piSystem,
        { role: 'user', timestamp: 1, content: [{ type: 'text', text: 'INPLACE_CALL bash {"cmd":"keep"}' }] },
      ],
    }, { sessionId: 'S-VIS-TEXT' })
    for await (const _ of s1) { /* drain */ }
    const m1 = await s1.result()
    const tc1 = m1.content.find((b) => b.type === 'toolCall')
    assert.ok(tc1)
    const sidBefore = runtime.conversations.get('S-VIS-TEXT').session.sessionId

    const injectText = (payload) => ({
      ...payload,
      messages: payload.messages.map((msg) =>
        msg.role === 'assistant' && msg.content.some((b) => b.type === 'tool-call')
          ? { ...msg, content: [...msg.content, { type: 'text', text: 'ONPAYLOAD_ADDED_TEXT' }] }
          : msg,
      ),
    })
    const s2 = streamPi(runtime, piModel, {
      messages: [
        piSystem,
        { role: 'user', timestamp: 1, content: [{ type: 'text', text: 'INPLACE_CALL bash {"cmd":"keep"}' }] },
        m1,
        { role: 'toolResult', toolCallId: tc1.id, toolName: 'bash', isError: false, timestamp: 2, content: [{ type: 'text', text: 'TOOL_RES_1' }] },
      ],
    }, { sessionId: 'S-VIS-TEXT', onPayload: injectText })
    for await (const _ of s2) { /* drain */ }
    const m2 = await s2.result()
    assert.equal(m2.stopReason, 'stop')
    const sidAfter = runtime.conversations.get('S-VIS-TEXT').session.sessionId
    assert.notEqual(sidAfter, sidBefore, 'added text on parked assistant must abandon live parked session')
    assert.equal(runtime.isolatedSids.has(sidBefore), true)
    const prompts = readPrompts()
    assert.equal(prompts.at(-1).session, sidAfter)
    assert.ok(prompts.at(-1).text.includes('ONPAYLOAD_ADDED_TEXT'), 'added assistant text must be replayed')
    assert.ok(prompts.at(-1).text.includes('TOOL_RES_1'), 'tool result must be replayed once')

    const s3 = streamPi(runtime, piModel, {
      messages: [
        piSystem,
        { role: 'user', timestamp: 1, content: [{ type: 'text', text: 'INPLACE_CALL bash {"cmd":"keep"}' }] },
        m1,
        { role: 'toolResult', toolCallId: tc1.id, toolName: 'bash', isError: false, timestamp: 2, content: [{ type: 'text', text: 'TOOL_RES_1' }] },
        m2,
        { role: 'user', timestamp: 3, content: [{ type: 'text', text: 'SAY follow_ok' }] },
      ],
    }, { sessionId: 'S-VIS-TEXT', onPayload: injectText })
    for await (const _ of s3) { /* drain */ }
    const m3 = await s3.result()
    assert.equal(m3.stopReason, 'stop')
    assert.equal(runtime.conversations.get('S-VIS-TEXT').session.sessionId, sidAfter, 'subsequent turn reuses recovered session')
  }

  // 2. Adding an image in second onPayload: image-capable model replays the image; text-only model rejects with invalid_image instead of silently dropping it.
  {
    const imgB64 = Buffer.from('fake-png-bytes').toString('base64')
    const injectImg = (payload) => ({
      ...payload,
      messages: payload.messages.map((msg) =>
        msg.role === 'assistant'
          ? { ...msg, content: [...msg.content, { type: 'image', data: imgB64, mimeType: 'image/png' }] }
          : msg,
      ),
    })

    // (a) Image-capable model replays the image.
    const { runtime: rImg } = makeRuntime(t, { env: { FAKE_AGY_LOG: logFile, FAKE_AGY_IMAGE: '1', FAKE_AGY_REALISTIC_STEPS: '1' } })
    const si1 = streamPi(rImg, piModel, {
      messages: [
        piSystem,
        { role: 'user', timestamp: 1, content: [{ type: 'text', text: 'INPLACE_CALL bash {"cmd":"img-ok"}' }] },
      ],
    }, { sessionId: 'S-VIS-IMG-OK' })
    for await (const _ of si1) { /* drain */ }
    const mi1 = await si1.result()
    const tci1 = mi1.content.find((b) => b.type === 'toolCall')
    const sidImgBefore = rImg.conversations.get('S-VIS-IMG-OK').session.sessionId

    const si2 = streamPi(rImg, piModel, {
      messages: [
        piSystem,
        { role: 'user', timestamp: 1, content: [{ type: 'text', text: 'INPLACE_CALL bash {"cmd":"img-ok"}' }] },
        mi1,
        { role: 'toolResult', toolCallId: tci1.id, toolName: 'bash', isError: false, timestamp: 2, content: [{ type: 'text', text: 'IMG_OK_RES' }] },
      ],
    }, { sessionId: 'S-VIS-IMG-OK', onPayload: injectImg })
    for await (const _ of si2) { /* drain */ }
    const mi2 = await si2.result()
    assert.equal(mi2.stopReason, 'stop')
    assert.notEqual(rImg.conversations.get('S-VIS-IMG-OK').session.sessionId, sidImgBefore)
    assert.equal(readPrompts().at(-1).images, 1, 'added assistant image must be replayed on image-capable model')

    // (b) Image-unsupported model rejects instead of silently dropping the image.
    const { runtime: rNoImg } = makeRuntime(t, { env: { FAKE_AGY_LOG: logFile, FAKE_AGY_IMAGE: '0', FAKE_AGY_REALISTIC_STEPS: '1' } })
    const sn1 = streamPi(rNoImg, piModel, {
      messages: [
        piSystem,
        { role: 'user', timestamp: 1, content: [{ type: 'text', text: 'INPLACE_CALL bash {"cmd":"img-no"}' }] },
      ],
    }, { sessionId: 'S-VIS-IMG-NO' })
    for await (const _ of sn1) { /* drain */ }
    const mn1 = await sn1.result()
    const tcn1 = mn1.content.find((b) => b.type === 'toolCall')
    const sidNoBefore = rNoImg.conversations.get('S-VIS-IMG-NO').session.sessionId
    const promptCountBefore = readPrompts().length

    const sn2 = streamPi(rNoImg, piModel, {
      messages: [
        piSystem,
        { role: 'user', timestamp: 1, content: [{ type: 'text', text: 'INPLACE_CALL bash {"cmd":"img-no"}' }] },
        mn1,
        { role: 'toolResult', toolCallId: tcn1.id, toolName: 'bash', isError: false, timestamp: 2, content: [{ type: 'text', text: 'IMG_NO_RES' }] },
      ],
    }, { sessionId: 'S-VIS-IMG-NO', onPayload: injectImg })
    for await (const _ of sn2) { /* drain */ }
    const mn2 = await sn2.result()
    assert.equal(mn2.stopReason, 'error')
    assert.match(mn2.errorMessage ?? '', /unsupported image/i)
    assert.equal(rNoImg.isolatedSids.has(sidNoBefore), true)
    assert.equal(readPrompts().length, promptCountBefore, 'unsupported image must fail before opening/sending a new prompt')
  }
})

test('audit #367.2: selectModelAndEffort reconciles configOptions, invalidates absent effort, verifies before prompt/release, and fake-agy drops stale values', async (t) => {
  const dir = makeTempDir(t, 'pi-agy-cfg-reconcile-')
  const logFile = join(dir, 'prompts.jsonl')

  // 1. A/high -> B/high when setting B resets thought_level=low must still write thought_level=high.
  const { runtime } = makeRuntime(t, {
    env: {
      FAKE_AGY_LOG: logFile,
      FAKE_AGY_REALISTIC_STEPS: '1',
      FAKE_AGY_MODEL_SWITCH_LEVEL: 'low',
    },
  })
  const u1 = { id: 'u1', role: 'user', content: [{ type: 'text', text: 'turn 1 argon high' }] }
  const c1 = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      reasoningEffort: 'high',
      sessionId: 'S-CFG-RECONCILE',
      system: 'Sys.',
      messages: [u1],
    }),
  )
  assert.equal(c1.at(-1)?.reason.kind, 'stop')
  const a1 = makeOwnAssistant('a1', c1)

  const u2 = { id: 'u2', role: 'user', content: [{ type: 'text', text: 'turn 2 neon high' }] }
  const c2 = await collect(
    runtime.stream({
      model: 'gemini-4-neon',
      reasoningEffort: 'high',
      sessionId: 'S-CFG-RECONCILE',
      system: 'Sys.',
      messages: [u1, a1, u2],
    }),
  )
  assert.equal(c2.at(-1)?.reason.kind, 'stop')
  const prompts = readFileSync(logFile, 'utf8').trim().split('\n').map((l) => JSON.parse(l))
  assert.equal(prompts.at(-1).model, 'gemini-4-neon')
  assert.equal(prompts.at(-1).level, 'high')

  // 2. fake-agy realism: without switch override, neon xhigh -> argon clamps to high (rejects xhigh), -> gpt-oss omits thought_level.
  const { runtime: rtReal } = makeRuntime(t, { env: { FAKE_AGY_REALISTIC_STEPS: '1' } })
  const rReal1 = await collect(
    rtReal.stream({
      model: 'gemini-4-neon',
      reasoningEffort: 'xhigh',
      sessionId: 'S-FAKE-REALISM',
      system: 'Sys.',
      messages: [{ id: 'ur1', role: 'user', content: [{ type: 'text', text: 'hi' }] }],
    }),
  )
  assert.equal(rReal1.at(-1)?.reason.kind, 'stop')
  const realConv = rtReal.conversations.get('S-FAKE-REALISM')
  const realProc = realConv.session.process
  const realSid = realConv.session.sessionId
  const afterArgon = await realProc.setConfigOption(realSid, 'model', 'gemini-4-argon')
  assert.equal(afterArgon.find((o) => o.id === 'thought_level')?.currentValue, 'high')
  assert.equal(
    afterArgon.find((o) => o.id === 'thought_level')?.options?.some((o) => o.value === 'xhigh'),
    false,
  )
  await assert.rejects(
    () => realProc.setConfigOption(realSid, 'thought_level', 'xhigh'),
    /not offered/,
  )
  const afterOss = await realProc.setConfigOption(realSid, 'model', 'gpt-oss-120b-medium')
  assert.equal(afterOss.find((o) => o.id === 'thought_level'), undefined)

  // 3. Omitting thought_level on model write invalidates stale effort; silent server mismatch rejects before prompt.
  const conv = runtime.conversations.get('S-CFG-RECONCILE')
  const liveProc = conv.session.process
  const sid = conv.session.sessionId
  await liveProc.setConfigOption(sid, 'model', 'gemini-4-argon')
  liveProc.onNotification('session/update', {
    sessionId: sid,
    update: {
      sessionUpdate: 'config_option_update',
      configOptions: await liveProc.setConfigOption(sid, 'thought_level', 'high'),
    },
  })

  // 3. Omitting thought_level on model write invalidates stale effort; silent server mismatch rejects before prompt.
  const origSetConfig = AcpProcess.prototype.setConfigOption
  let promptAttempted = 0
  const origPrompt = AcpProcess.prototype.prompt
  const promptSpy = t.mock.method(AcpProcess.prototype, 'prompt', function (...args) {
    promptAttempted++
    return origPrompt.apply(this, args)
  })
  const mockCalls = []
  const cfgSpy = t.mock.method(AcpProcess.prototype, 'setConfigOption', async function (targetSid, cfgId, val, onOptions) {
    mockCalls.push([cfgId, val])
    if (cfgId === 'model' && val === 'gemini-4-neon') {
      const opts = [{ id: 'model', currentValue: 'gemini-4-neon', options: [{ value: 'gemini-4-neon' }] }]
      onOptions?.(opts)
      return opts
    }
    if (cfgId === 'thought_level' && val === 'high') {
      const opts = [
        { id: 'model', currentValue: 'gemini-4-neon', options: [{ value: 'gemini-4-neon' }] },
        { id: 'thought_level', currentValue: 'low', options: [{ value: 'low' }, { value: 'high' }] },
      ]
      onOptions?.(opts)
      return opts
    }
    return origSetConfig.call(this, targetSid, cfgId, val, onOptions)
  })
  const a2 = makeOwnAssistant('a2', c2)
  await assert.rejects(
    () =>
      collect(
        runtime.stream({
          model: 'gemini-4-neon',
          reasoningEffort: 'high',
          sessionId: 'S-CFG-RECONCILE',
          system: 'Sys.',
          messages: [u1, a1, u2, a2, { id: 'u3', role: 'user', content: [{ type: 'text', text: 'must not dispatch' }] }],
        }),
      ),
    (err) => err?.code === 'INVALID_REQUEST',
  )
  assert.deepEqual(mockCalls, [['model', 'gemini-4-neon'], ['thought_level', 'high']])
  assert.equal(promptAttempted, 0, 'mismatching config must reject before session/prompt')
  cfgSpy.mock.restore()
  promptSpy.mock.restore()

  // 4. config_option_update reporting different model while parked abandons without releasing results.
  const tools = [{ name: 'bash', description: 'Run', parameters: { type: 'object' } }]
  const uPark = { id: 'upark', role: 'user', content: [{ type: 'text', text: 'INPLACE_CALL bash {"cmd":"ok"}' }] }
  const park1 = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      reasoningEffort: 'high',
      sessionId: 'S-PARK-CFG-UPD',
      system: 'Sys.',
      tools,
      messages: [uPark],
    }),
  )
  const tcPark = park1.find((c) => c.type === 'block-end' && c.block.type === 'tool-call')?.block
  assert.ok(tcPark)
  const convPark = runtime.conversations.get('S-PARK-CFG-UPD')
  const parkSid = convPark.session.sessionId
  convPark.session.process.onNotification('session/update', {
    sessionId: parkSid,
    update: {
      sessionUpdate: 'config_option_update',
      configOptions: [
        { id: 'model', currentValue: 'gemini-4-neon', options: [{ value: 'gemini-4-argon' }, { value: 'gemini-4-neon' }] },
        { id: 'thought_level', currentValue: 'high', options: [{ value: 'low' }, { value: 'high' }] },
      ],
    },
  })
  assert.equal(convPark.session.model, 'gemini-4-neon')

  const deliverSpy = t.mock.method(AcpTurn.prototype, 'deliverToolResult')
  const park2 = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      reasoningEffort: 'high',
      sessionId: 'S-PARK-CFG-UPD',
      system: 'Sys.',
      tools,
      messages: [
        uPark,
        { id: 'apark', role: 'assistant', source: { kind: 'model', provider: 'antigravity-acp' }, content: [tcPark] },
        { id: 'trpark', role: 'tool', toolCallId: tcPark.id, toolName: 'bash', content: [{ type: 'text', text: 'PARK_DONE' }] },
      ],
    }),
  )
  assert.equal(deliverSpy.mock.callCount(), 0, 'drifted parked session must not receive tool results')
  deliverSpy.mock.restore()
  assert.equal(park2.at(-1)?.reason.kind, 'stop')
  const latestLog = readFileSync(logFile, 'utf8').trim().split('\n').map((l) => JSON.parse(l)).at(-1)
  assert.equal(latestLog.model, 'gemini-4-argon')
  assert.equal(latestLog.level, 'high')
  assert.match(latestLog.text, /PARK_DONE/)
})

test('audit #367.3: set_config_option timeout isolates uncertain SID and preserves proven prefix for safe fork', async (t) => {
  const dir = makeTempDir(t, 'pi-agy-cfg-timeout-')
  const logFile = join(dir, 'prompts.jsonl')
  const { runtime } = makeRuntime(t, {
    env: {
      FAKE_AGY_LOG: logFile,
      FAKE_AGY_REALISTIC_STEPS: '1',
    },
  })

  const u1 = { id: 'u1', role: 'user', content: [{ type: 'text', text: 'turn 1 on argon' }] }
  const c1 = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      reasoningEffort: 'medium',
      sessionId: 'S-CFG-TIMEOUT',
      system: 'Sys.',
      messages: [u1],
    }),
  )
  assert.equal(c1.at(-1)?.reason.kind, 'stop')
  const a1 = makeOwnAssistant('a1', c1)
  const conv = runtime.conversations.get('S-CFG-TIMEOUT')
  const sid1 = conv.session.sessionId
  assert.equal(conv.lastCleanSnapshot?.acpSessionId, sid1)

  // Turn 2: A -> B setConfigOption actually takes effect on fake-agy, then RPC times out.
  const origSetConfig = AcpProcess.prototype.setConfigOption
  const cfgTimeout = t.mock.method(AcpProcess.prototype, 'setConfigOption', async function (targetSid, cfgId, val, onOptions) {
    if (targetSid === sid1 && cfgId === 'model' && val === 'gemini-4-neon') {
      await origSetConfig.call(this, targetSid, cfgId, val, onOptions)
      throw new Error('session/set_config_option: no response within 60000ms')
    }
    return origSetConfig.call(this, targetSid, cfgId, val, onOptions)
  })
  const u2 = { id: 'u2', role: 'user', content: [{ type: 'text', text: 'turn 2 switch timeout' }] }
  await assert.rejects(
    () =>
      collect(
        runtime.stream({
          model: 'gemini-4-neon',
          reasoningEffort: 'medium',
          sessionId: 'S-CFG-TIMEOUT',
          system: 'Sys.',
          messages: [u1, a1, u2],
        }),
      ),
    (err) => err?.code === 'TIMEOUT',
  )
  cfgTimeout.mock.restore()

  assert.equal(runtime.isolatedSids.has(sid1), true, 'uncertain SID must be isolated on config timeout')
  assert.equal(conv.needsRebuild, true)
  assert.equal(conv.session, undefined)
  assert.equal(conv.lastCleanSnapshot?.acpSessionId, sid1, 'proven prefix snapshot must be preserved')

  // Turn 3 back on model A must fork sid1 -> sid2 (never reuse sid1 or run on B) without full replay.
  const c3 = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      reasoningEffort: 'medium',
      sessionId: 'S-CFG-TIMEOUT',
      system: 'Sys.',
      messages: [u1, a1, u2],
    }),
  )
  assert.equal(c3.at(-1)?.reason.kind, 'stop')
  const sid2 = conv.session?.sessionId
  assert.ok(sid2 && sid2 !== sid1)
  const logEntries = readFileSync(logFile, 'utf8').trim().split('\n').map((l) => JSON.parse(l))
  assert.equal(logEntries.length, 2, 'timed-out turn must not have sent prompt on sid1')
  assert.equal(logEntries[1].session, sid2)
  assert.equal(logEntries[1].model, 'gemini-4-argon')
  assert.equal(logEntries[1].text.includes('<conversation_history>'), false, 'fork must preserve proven prefix without full replay')
})

test('#367.16: cold 200-checkpoint branch with 2MiB image matches lazily when newest wins and batches same-source DB checks on fallback', async (t) => {
  const home = makeTempDir(t, 'pi-agy-cost200-')

  const provider = 'antigravity-acp'
  const bigB64 = Buffer.alloc(1.5 * 1024 * 1024, 0x41).toString('base64')
  let imageReads = 0
  const u1 = {
    id: 'u1',
    role: 'user',
    content: [
      { type: 'text', text: 'turn 1 image' },
      {
        type: 'image',
        mimeType: 'image/png',
        get data() {
          imageReads++
          return bigB64
        },
      },
    ],
  }

  // Establish a real checkpointed DB + sidecar on disk via runtime 1.
  const { runtime: r1 } = makeRuntime(t, { home })
  const c1 = await collect(
    r1.stream({ model: 'gemini-4-argon', sessionId: 'S-COST-SEED', system: 'Sys.', messages: [u1] }),
  )
  const a1 = makeOwnAssistant('a1', c1)
  const cpBase = captureAnchoredCheckpoint(r1, 'S-COST-SEED', 'a1', a1)
  assert.ok(cpBase)
  await r1.dispose({ preserveArtifacts: true })

  // Construct 200 turns + 200 anchored v2 checkpoints with a 2MiB image at index 0.
  const messages = [u1, a1]
  const wireKeys = [...cpBase.wirePrefixKeys]
  const checkpoints = [cpBase]

  for (let turn = 2; turn <= 200; turn++) {
    const u = { id: `u${turn}`, role: 'user', content: [{ type: 'text', text: `turn ${turn}` }] }
    const a = {
      id: `a${turn}`,
      role: 'assistant',
      source: { kind: 'model', provider },
      content: [{ type: 'text', text: `echo:turn ${turn}` }],
    }
    const anchorEntryId = `a${turn}`
    wireKeys.push(wireMessageKey(u, provider), wireMessageKey(a, provider))
    checkpoints.push({
      ...cpBase,
      wirePrefixKeys: [...wireKeys],
      anchorEntryId,
    })
    messages.push(u, a)
  }

  let stepScanCount = 0
  let imageReadsAtFork = -1
  const origPrepare = DatabaseSync.prototype.prepare
  const prepSpy = t.mock.method(DatabaseSync.prototype, 'prepare', function (sql, ...rest) {
    if (typeof sql === 'string' && sql.includes('FROM steps WHERE idx <= ?')) {
      stepScanCount++
    }
    return origPrepare.call(this, sql, ...rest)
  })
  const origFork = AcpProcess.prototype.forkSession
  const forkSpy = t.mock.method(AcpProcess.prototype, 'forkSession', function (...args) {
    if (imageReadsAtFork < 0) imageReadsAtFork = imageReads
    return origFork.apply(this, args)
  })
  const newSpy = t.mock.method(AcpProcess.prototype, 'newSession')

  // 1. Cold newest-wins: matches cp200 lazily without hashing/checking cp1..cp199.
  const newestFirst = [...checkpoints].reverse()
  const { runtime: r2 } = makeRuntime(t, { home })
  try {
    r2.syncBranchState('S-COST-200', {
      sessionId: 'S-COST-200',
      leafId: null,
      branchEntryIds: [],
      committedToolCallIds: new Set(),
      completedToolCallIds: new Set(),
      pendingToolCallIds: new Set(),
      projectedToolCallIds: new Set(),
      projectedToolResultIds: new Set(),
      candidates: newestFirst,
    })

    imageReads = 0
    imageReadsAtFork = -1
    stepScanCount = 0
    const res1 = await collect(
      r2.stream({
        model: 'gemini-4-argon',
        sessionId: 'S-COST-200',
        system: 'Sys.',
        messages: [...messages, { id: 'u201', role: 'user', content: [{ type: 'text', text: 'follow 201' }] }],
      }),
    )
    assert.equal(res1.at(-1)?.reason.kind, 'stop')
    assert.equal(forkSpy.mock.callCount(), 1)
    assert.equal(newSpy.mock.callCount(), 0)
    assert.equal(imageReadsAtFork, 1, `expected lazy newest-wins to match 2MiB image once before fork, got ${imageReadsAtFork}`)
    assert.ok(imageReads <= 4, `expected total 2MiB image reads <=4 (not ~200x), got ${imageReads}`)
    assert.equal(stepScanCount, 3, 'expected 1 candidate DB check + 1 fork truncate check + 1 post-open incremental check')
  } finally {
    await r2.dispose({ preserveArtifacts: true })
  }

  // 2. Same-source fallback: cp2..cp200 have mismatched trajectoryDigest at existing cursors; cp1 succeeds in 1 batched fallback DB scan.
  const badDigest = `sha256:v1:${'0'.repeat(64)}`
  const fallbackCandidates = newestFirst.map((cp, idx) =>
    idx < newestFirst.length - 1 ? { ...cp, trajectoryDigest: badDigest } : cp,
  )
  const { runtime: r3 } = makeRuntime(t, { home })
  try {
    r3.syncBranchState('S-COST-FB', {
      sessionId: 'S-COST-FB',
      leafId: null,
      branchEntryIds: [],
      committedToolCallIds: new Set(),
      completedToolCallIds: new Set(),
      pendingToolCallIds: new Set(),
      projectedToolCallIds: new Set(),
      projectedToolResultIds: new Set(),
      candidates: fallbackCandidates,
    })

    stepScanCount = 0
    const forkBefore = forkSpy.mock.callCount()
    const newBefore = newSpy.mock.callCount()
    const res2 = await collect(
      r3.stream({
        model: 'gemini-4-argon',
        sessionId: 'S-COST-FB',
        system: 'Sys.',
        messages: [...messages, { id: 'u201-fb', role: 'user', content: [{ type: 'text', text: 'follow fb' }] }],
      }),
    )
    assert.equal(res2.at(-1)?.reason.kind, 'stop')
    assert.equal(forkSpy.mock.callCount() - forkBefore, 1)
    assert.equal(newSpy.mock.callCount() - newBefore, 0)
    // 1 single-target scan (cp200) + 1 batched fallback scan (cp199..cp1) + 1 fork truncate scan + 1 post-open scan.
    assert.equal(stepScanCount, 4, `expected batched fallback DB verification (4 scans), got ${stepScanCount}`)
  } finally {
    prepSpy.mock.restore()
    forkSpy.mock.restore()
    newSpy.mock.restore()
    await r3.dispose({ preserveArtifacts: true })
  }
})

test('KeyedMutex preserves serialized FIFO order when queued waiters abort without hanging', async () => {
  const mutex = new KeyedMutex()
  const order = []

  const releaseA = await mutex.acquire('k')
  order.push('A:acquired')

  const acB = new AbortController()
  const acC = new AbortController()
  const waitB = mutex.acquire('k', acB.signal).then(
    (rel) => {
      order.push('B:acquired')
      rel()
      return 'acquired'
    },
    (err) => {
      order.push('B:aborted')
      return err?.name
    },
  )
  const waitC = mutex.acquire('k', acC.signal).then((rel) => {
    order.push('C:acquired')
    return rel
  })

  // Pre-aborted acquire fails immediately without enqueuing or hanging.
  await assert.rejects(
    () => mutex.acquire('k', AbortSignal.abort()),
    (err) => err?.name === 'AbortError',
  )

  // Aborting B while A holds the lock resolves B immediately while C remains blocked behind A.
  acB.abort()
  assert.equal(await waitB, 'AbortError')
  let cResolvedEarly = false
  void waitC.then(() => {
    cResolvedEarly = true
  })
  await new Promise((r) => setTimeout(r, 20))
  assert.equal(cResolvedEarly, false, 'C must stay serialized behind active holder A after B aborts')

  releaseA()
  order.push('A:released')
  const releaseC = await waitC
  releaseC()
  order.push('C:released')

  // Unrelated queued waiter D aborts independently while E remains serialized behind it.
  const relHold = await mutex.acquire('k')
  const acD = new AbortController()
  const waitD = mutex.acquire('k', acD.signal).catch((err) => err?.name)
  const waitE = mutex.acquire('k')
  acD.abort()
  assert.equal(await waitD, 'AbortError')
  relHold()
  const relE = await waitE
  relE()

  assert.deepEqual(order, [
    'A:acquired',
    'B:aborted',
    'A:released',
    'C:acquired',
    'C:released',
  ])
  // After microtask tail cleanup drains, lock is uncontended and re-acquirable without hanging.
  await new Promise((r) => setImmediate(r))
  const releaseF = mutex.tryAcquire('k')
  assert.ok(releaseF, 'mutex must be uncontended after serialized queue drains')
  releaseF()
})

test('queued cancellation on stalled session aborts before touching conv and preserves active parked handoff', async (t) => {
  const { runtime } = makeRuntime(t)
  const origPrompt = AcpProcess.prototype.prompt
  const promptEntered = Promise.withResolvers()
  const releaseA = Promise.withResolvers()
  let gated = true
  const newSpy = t.mock.method(AcpProcess.prototype, 'newSession')
  const cancelSpy = t.mock.method(AcpProcess.prototype, 'cancel')
  t.mock.method(AcpProcess.prototype, 'prompt', async function (sid, blocks) {
    if (gated) {
      gated = false
      promptEntered.resolve()
      await releaseA.promise
    }
    return origPrompt.call(this, sid, blocks)
  })

  const tools = [{ name: 'bash', description: 'run', parameters: { type: 'object' } }]
  const u1 = { id: 'u1', role: 'user', content: [{ type: 'text', text: 'CALL bash {"command":"pwd"}' }] }
  const streamA = collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-QUEUE-ABORT',
      tools,
      messages: [u1],
    }),
  )
  await promptEntered.promise

  const acB = new AbortController()
  const streamB = collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-QUEUE-ABORT',
      tools,
      signal: acB.signal,
      messages: [{ id: 'u-b', role: 'user', content: [{ type: 'text', text: 'queued B' }] }],
    }),
  )
  // Pre-aborted C arriving while A is stalled must also return immediately without touching conv.
  const resC = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-QUEUE-ABORT',
      tools,
      signal: AbortSignal.abort(),
      messages: [{ id: 'u-c', role: 'user', content: [{ type: 'text', text: 'pre-aborted C' }] }],
    }),
  )
  assert.equal(resC.at(-1)?.reason.kind, 'aborted')

  // Abort queued B while A is still stalled inside the mutex; B must resolve immediately.
  acB.abort()
  const resB = await Promise.race([
    streamB,
    new Promise((_, reject) =>
      setTimeout(() => reject(new Error('queued aborted B hung waiting for stalled A')), 1500),
    ),
  ])
  assert.equal(resB.at(-1)?.reason.kind, 'aborted')
  assert.equal(cancelSpy.mock.callCount(), 0, 'aborted queued B must not cancel A')

  // Now let A finish and park its tool call; A's parkedHandoff must remain intact.
  releaseA.resolve()
  const resA = await streamA
  assert.equal(resA.at(-1)?.reason.kind, 'tool-calls')
  const conv = runtime.conversations.get('S-QUEUE-ABORT')
  assert.ok(conv?.parkedHandoff, 'A must keep parkedHandoff intact after queued B aborted')
  const parkedSnapshotBeforeD = conv.snapshot
  const parkedTurnBeforeD = conv.parkedHandoff.turn
  assert.equal(parkedTurnBeforeD.isActive, true)

  // Regression (#400.3): abort microtask firing between mutex.acquire resolving and stream resuming
  // must return aborted without entering finally cleanup on A's conversation.
  const acD = new AbortController()
  const origAcquire = runtime.mutex.acquire.bind(runtime.mutex)
  const acqSpy = t.mock.method(runtime.mutex, 'acquire', async (k, sig) => {
    const release = await origAcquire(k, sig)
    queueMicrotask(() => acD.abort())
    return release
  })
  let resD
  try {
    resD = await collect(
      runtime.stream({
        model: 'gemini-4-argon',
        sessionId: 'S-QUEUE-ABORT',
        tools,
        signal: acD.signal,
        messages: [{ id: 'u-d', role: 'user', content: [{ type: 'text', text: 'microtask aborted D' }] }],
      }),
    )
  } finally {
    acqSpy.mock.restore()
  }
  assert.equal(resD.at(-1)?.reason.kind, 'aborted')
  assert.equal(cancelSpy.mock.callCount(), 0, 'microtask-aborted D must not cancel A')
  assert.ok(conv.parkedHandoff, 'microtask-aborted D must not clear A parkedHandoff')
  assert.equal(conv.parkedHandoff.turn, parkedTurnBeforeD)
  assert.equal(parkedTurnBeforeD.isActive, true)
  assert.equal(conv.snapshot, parkedSnapshotBeforeD, 'microtask-aborted D must not clear A snapshot')

  const tc = resA.find((c) => c.type === 'block-end' && c.block.type === 'tool-call')?.block
  assert.ok(tc)
  const turn2 = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-QUEUE-ABORT',
      tools,
      messages: [
        u1,
        { id: 'a1', role: 'assistant', source: { kind: 'model', provider: 'antigravity-acp' }, content: [tc] },
        { id: 'tr1', role: 'tool', toolCallId: tc.id, content: [{ type: 'text', text: '/tmp/ok' }] },
      ],
    }),
  )
  assert.equal(turn2.at(-1)?.reason.kind, 'stop')
  assert.equal(newSpy.mock.callCount(), 1, 'Turn 2 must deliver into A parked handoff without rebuild')
})

test('CP5 r2 #400.1: same-chunk config_option_update preserves wire order over awaited set_config_option and throwing onModelsChanged keeps reconciled session fields', async (t) => {
  const { PassThrough, Writable } = await import('node:stream')
  const home = makeTempDir(t, 'pi-agy-wire-cfg-')

  const makeOpts = (modelVal, levelVal, extraModels = []) => [
    {
      id: 'model',
      category: 'model',
      type: 'select',
      currentValue: modelVal,
      options: [
        { value: 'gemini-4-argon', name: 'Gemini 4 Argon' },
        { value: 'gemini-4-neon', name: 'Gemini 4 Neon' },
        { value: 'gemini-4-carbon', name: 'Gemini 4 Carbon' },
        ...extraModels,
      ],
    },
    {
      id: 'thought_level',
      category: 'thought_level',
      type: 'select',
      currentValue: levelVal,
      options: [
        { value: 'low', name: 'Low' },
        { value: 'medium', name: 'Medium' },
        { value: 'high', name: 'High' },
      ],
    },
  ]

  let mode = 'normal'
  let throwOnModelsChanged = false
  let currentModel = 'gemini-4-argon'
  let currentLevel = 'high'
  const prompted = []
  const configWrites = []
  const runtime = new AntigravityRuntime({
    config: { ...DEFAULT_CONFIG, command: fakeAgy, home, requireDoorstop: false },
    spawnAcp: () => {
      const stdout = new PassThrough()
      const exited = Promise.withResolvers()
      const write = (payload) => stdout.write(`${JSON.stringify(payload)}\n`)
      const stdin = new Writable({
        write(chunk, _enc, done) {
          for (const line of String(chunk).split('\n').filter(Boolean)) {
            const req = JSON.parse(line)
            if (req.method === 'initialize') {
              write({ jsonrpc: '2.0', id: req.id, result: { protocolVersion: 1 } })
            } else if (req.method === 'session/new') {
              currentModel = 'gemini-4-argon'
              currentLevel = 'high'
              write({
                jsonrpc: '2.0',
                id: req.id,
                result: { sessionId: 's-wire-cfg', configOptions: makeOpts(currentModel, currentLevel) },
              })
            } else if (req.method === 'session/set_config_option') {
              const cfgId = req.params.configId
              const val = req.params.value
              configWrites.push([cfgId, val])
              if (cfgId === 'model') currentModel = val
              if (cfgId === 'thought_level') currentLevel = val
              if (mode === 'result_then_update_same_chunk' && cfgId === 'model' && val === 'gemini-4-neon') {
                currentModel = 'gemini-4-carbon'
                const resLine = JSON.stringify({
                  jsonrpc: '2.0',
                  id: req.id,
                  result: { configOptions: makeOpts('gemini-4-neon', 'high') },
                })
                const updLine = JSON.stringify({
                  jsonrpc: '2.0',
                  method: 'session/update',
                  params: {
                    sessionId: req.params.sessionId,
                    update: {
                      sessionUpdate: 'config_option_update',
                      configOptions: makeOpts('gemini-4-carbon', 'high'),
                    },
                  },
                })
                // Single stdout chunk: response(B/high) followed by notification(C/high).
                stdout.write(`${resLine}\n${updLine}\n`)
              } else if (mode === 'update_then_result_same_chunk' && cfgId === 'model' && val === 'gemini-4-neon') {
                currentModel = 'gemini-4-neon'
                const updLine = JSON.stringify({
                  jsonrpc: '2.0',
                  method: 'session/update',
                  params: {
                    sessionId: req.params.sessionId,
                    update: {
                      sessionUpdate: 'config_option_update',
                      configOptions: makeOpts('gemini-4-carbon', 'high'),
                    },
                  },
                })
                const resLine = JSON.stringify({
                  jsonrpc: '2.0',
                  id: req.id,
                  result: { configOptions: makeOpts('gemini-4-neon', 'high') },
                })
                stdout.write(`${updLine}\n${resLine}\n`)
              } else if (mode === 'new_model_catalog_change' && cfgId === 'model') {
                write({
                  jsonrpc: '2.0',
                  id: req.id,
                  result: {
                    configOptions: makeOpts(currentModel, currentLevel, [
                      { value: 'gemini-4-extra', name: 'Gemini 4 Extra' },
                    ]),
                  },
                })
              } else {
                write({
                  jsonrpc: '2.0',
                  id: req.id,
                  result: { configOptions: makeOpts(currentModel, currentLevel) },
                })
              }
            } else if (req.method === 'session/prompt') {
              prompted.push({ model: currentModel, level: currentLevel })
              write({
                jsonrpc: '2.0',
                method: 'session/update',
                params: {
                  sessionId: req.params.sessionId,
                  update: { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: `ok:${currentModel}` } },
                },
              })
              write({ jsonrpc: '2.0', id: req.id, result: { stopReason: 'end_turn' } })
            } else if (req.method === 'session/close') {
              write({ jsonrpc: '2.0', id: req.id, result: {} })
            }
          }
          done()
        },
      })
      return {
        stdin,
        stdout,
        exited: exited.promise,
        stderrTail: () => '',
        terminate: () => exited.resolve({ code: 0, signal: null }),
      }
    },
    runCommand: async () => ({ code: 0, stdout: '1.5.29', stderr: '' }),
    log: { info() {}, warn() {} },
    onModelsChanged() {
      if (throwOnModelsChanged) throw new Error('onModelsChanged observer failure')
    },
  })
  addCleanup(t, () => runtime.dispose())

  // 1. Baseline turn on A/high.
  const u1 = { id: 'u1', role: 'user', content: [{ type: 'text', text: 't1' }] }
  const c1 = await collect(
    runtime.stream({ model: 'gemini-4-argon', reasoningEffort: 'high', sessionId: 'S-WIRE-CFG', system: 'Sys.', messages: [u1] }),
  )
  assert.equal(c1.at(-1)?.reason.kind, 'stop')
  const conv = runtime.conversations.get('S-WIRE-CFG')
  const a1 = makeOwnAssistant('a1', c1)

  // 2. Single stdout chunk [set_config_option(B/high), config_option_update(C/high)] -> C wins, verification fails before prompt!
  mode = 'result_then_update_same_chunk'
  const promptsBeforeT2 = prompted.length
  await assert.rejects(
    () =>
      collect(
        runtime.stream({
          model: 'gemini-4-neon',
          reasoningEffort: 'high',
          sessionId: 'S-WIRE-CFG',
          system: 'Sys.',
          messages: [u1, a1, { id: 'u2', role: 'user', content: [{ type: 'text', text: 't2' }] }],
        }),
      ),
    (err) => err?.code === 'INVALID_REQUEST' && /gemini-4-carbon/.test(err.message),
  )
  assert.equal(prompted.length, promptsBeforeT2, 'must never dispatch prompt on mismatched model C')
  assert.equal(conv.session.model, 'gemini-4-carbon', 'older awaited write must not overwrite C with B')

  // 3. Reverse wire order [config_option_update(C/high), set_config_option(B/high)] in one chunk -> B wins and succeeds!
  mode = 'update_then_result_same_chunk'
  const c3 = await collect(
    runtime.stream({
      model: 'gemini-4-neon',
      reasoningEffort: 'high',
      sessionId: 'S-WIRE-CFG',
      system: 'Sys.',
      messages: [u1, a1, { id: 'u3', role: 'user', content: [{ type: 'text', text: 't3' }] }],
    }),
  )
  assert.equal(c3.at(-1)?.reason.kind, 'stop')
  assert.equal(conv.session.model, 'gemini-4-neon')
  assert.deepEqual(prompted.at(-1), { model: 'gemini-4-neon', level: 'high' })

  // 4. Throwing onModelsChanged during A -> B write still reconciles session.model=B before throwing,
  //    so subsequent turn back on A switches B -> A instead of skipping selection.
  mode = 'normal'
  const a3 = makeOwnAssistant('a3', c3)
  await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      reasoningEffort: 'high',
      sessionId: 'S-WIRE-CFG',
      system: 'Sys.',
      messages: [u1, a1, { id: 'u3', role: 'user', content: [{ type: 'text', text: 't3' }] }, a3, { id: 'u4', role: 'user', content: [{ type: 'text', text: 't4' }] }],
    }),
  )
  assert.equal(conv.session.model, 'gemini-4-argon')

  mode = 'new_model_catalog_change'
  throwOnModelsChanged = true
  const promptsBeforeThrow = prompted.length
  await assert.rejects(
    () =>
      collect(
        runtime.stream({
          model: 'gemini-4-neon',
          reasoningEffort: 'high',
          sessionId: 'S-WIRE-CFG',
          system: 'Sys.',
          messages: [u1, a1, { id: 'u5', role: 'user', content: [{ type: 'text', text: 't5' }] }],
        }),
      ),
    (err) => err?.code === 'PROVIDER_ERROR',
  )
  assert.equal(prompted.length, promptsBeforeThrow, 'throwing onModelsChanged must stop before prompt')
  assert.equal(conv.session.model, 'gemini-4-neon', 'session.model must reflect B despite throwing onModelsChanged')

  throwOnModelsChanged = false
  mode = 'normal'
  const writesBeforeT6 = configWrites.length
  const c6 = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      reasoningEffort: 'high',
      sessionId: 'S-WIRE-CFG',
      system: 'Sys.',
      messages: [u1, a1, { id: 'u6', role: 'user', content: [{ type: 'text', text: 't6' }] }],
    }),
  )
  assert.equal(c6.at(-1)?.reason.kind, 'stop')
  assert.ok(
    configWrites.slice(writesBeforeT6).some(([id, val]) => id === 'model' && val === 'gemini-4-argon'),
    'subsequent A request must write model=A rather than reusing stale cached A',
  )
  assert.deepEqual(prompted.at(-1), { model: 'gemini-4-argon', level: 'high' })
})

test('CP5 #418.1: same-chunk config_option_update on session/new/resume/fork+truncate and CONTINUE_PROMPT config gate', async (t) => {
  const { PassThrough, Writable } = await import('node:stream')
  const home = makeTempDir(t, 'pi-agy-open-ingress-')

  const makeOpts = (modelVal, levelVal) => [
    {
      id: 'model',
      category: 'model',
      type: 'select',
      currentValue: modelVal,
      options: [
        { value: 'gemini-4-argon', name: 'Gemini 4 Argon' },
        { value: 'gemini-4-neon', name: 'Gemini 4 Neon' },
      ],
    },
    {
      id: 'thought_level',
      category: 'thought_level',
      type: 'select',
      currentValue: levelVal,
      options: [
        { value: 'low', name: 'Low' },
        { value: 'medium', name: 'Medium' },
        { value: 'high', name: 'High' },
      ],
    },
  ]

  const createMinimalDb = (sid, stepCount = 1) => {
    const convDir = join(home, 'agy', 'conversations')
    mkdirSync(convDir, { recursive: true })
    const db = new DatabaseSync(join(convDir, `${sid}.db`))
    try {
      db.exec(
        'CREATE TABLE steps (idx INTEGER PRIMARY KEY, step_type INTEGER NOT NULL, status INTEGER NOT NULL, has_subtrajectory INTEGER NOT NULL DEFAULT 0, metadata BLOB, error_details BLOB, task_details BLOB, step_payload BLOB);' +
          'CREATE TABLE gen_metadata (idx INTEGER PRIMARY KEY, data BLOB NOT NULL, size INTEGER NOT NULL DEFAULT 0);' +
          'CREATE TABLE executor_metadata (idx INTEGER PRIMARY KEY, data BLOB NOT NULL);',
      )
      for (let i = 0; i < stepCount; i++) {
        db.prepare(
          'INSERT INTO steps (idx, step_type, status, step_payload) VALUES (?, ?, ?, ?)',
        ).run(i, i === 0 ? 14 : 15, 3, Buffer.from([0x0a, 0x02, 0x6f, 0x6b]))
      }
    } finally {
      db.close()
    }
  }

  let seq = 0
  let currentModel = 'gemini-4-argon'
  let currentLevel = 'high'
  let injectOnOpen = false
  let forkDirtySuffix = false
  let maxTokDriftMode = 'none' // 'none' | 'model_and_effort' | 'effort_only'
  const prompted = []
  const configWrites = []
  const opens = []
  let activeProc

  const runtime = new AntigravityRuntime({
    config: { ...DEFAULT_CONFIG, command: fakeAgy, home, requireDoorstop: false },
    spawnAcp: () => {
      const stdout = new PassThrough()
      const exited = Promise.withResolvers()
      const write = (payload) => stdout.write(`${JSON.stringify(payload)}\n`)
      const stdin = new Writable({
        write(chunk, _enc, done) {
          for (const line of String(chunk).split('\n').filter(Boolean)) {
            const req = JSON.parse(line)
            if (req.method === 'initialize') {
              write({ jsonrpc: '2.0', id: req.id, result: { protocolVersion: 1 } })
            } else if (
              req.method === 'session/new' ||
              req.method === 'session/resume' ||
              req.method === 'session/fork'
            ) {
              const sid =
                req.method === 'session/resume'
                  ? req.params.sessionId
                  : `s-ing-${++seq}`
              opens.push([req.method, sid])
              if (req.method === 'session/new') {
                createMinimalDb(sid, 0)
              } else if (req.method === 'session/fork') {
                const src = join(home, 'agy', 'conversations', `${req.params.sessionId}.db`)
                const dst = join(home, 'agy', 'conversations', `${sid}.db`)
                writeFileSync(dst, readFileSync(src))
                if (forkDirtySuffix) {
                  forkDirtySuffix = false
                  const db = new DatabaseSync(dst)
                  try {
                    db.prepare(
                      'INSERT INTO steps (idx, step_type, status, step_payload) VALUES (?, ?, ?, ?)',
                    ).run(9, 15, 3, Buffer.from([0x0a, 0x05, 0x64, 0x69, 0x72, 0x74, 0x79]))
                  } finally {
                    db.close()
                  }
                }
              }
              currentModel = 'gemini-4-argon'
              currentLevel = 'high'
              const resLine = JSON.stringify({
                jsonrpc: '2.0',
                id: req.id,
                result: { sessionId: sid, configOptions: makeOpts('gemini-4-argon', 'high') },
              })
              if (injectOnOpen) {
                injectOnOpen = false
                currentModel = 'gemini-4-neon'
                currentLevel = 'low'
                const updLine = JSON.stringify({
                  jsonrpc: '2.0',
                  method: 'session/update',
                  params: {
                    sessionId: sid,
                    update: {
                      sessionUpdate: 'config_option_update',
                      configOptions: makeOpts('gemini-4-neon', 'low'),
                    },
                  },
                })
                // Single stdout chunk: [session/{new,resume,fork} result A/high, config_option_update B/low].
                stdout.write(`${resLine}\n${updLine}\n`)
              } else {
                stdout.write(`${resLine}\n`)
              }
            } else if (req.method === 'session/set_config_option') {
              configWrites.push([req.params.sessionId, req.params.configId, req.params.value])
              if (req.params.configId === 'model') currentModel = req.params.value
              if (req.params.configId === 'thought_level') currentLevel = req.params.value
              write({
                jsonrpc: '2.0',
                id: req.id,
                result: { configOptions: makeOpts(currentModel, currentLevel) },
              })
            } else if (req.method === 'session/prompt') {
              const sid = req.params.sessionId
              const text = req.params.prompt.filter((b) => b.type === 'text').map((b) => b.text).join('')
              prompted.push({ sid, text, model: currentModel, level: currentLevel })
              if (maxTokDriftMode !== 'none') {
                const modeNow = maxTokDriftMode
                maxTokDriftMode = 'none'
                write({
                  jsonrpc: '2.0',
                  method: 'session/update',
                  params: {
                    sessionId: sid,
                    update: { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'partial-' } },
                  },
                })
                if (modeNow === 'model_and_effort') {
                  currentModel = 'gemini-4-neon'
                  currentLevel = 'low'
                } else {
                  currentLevel = 'low'
                }
                write({
                  jsonrpc: '2.0',
                  method: 'session/update',
                  params: {
                    sessionId: sid,
                    update: {
                      sessionUpdate: 'config_option_update',
                      configOptions: makeOpts(currentModel, currentLevel),
                    },
                  },
                })
                write({ jsonrpc: '2.0', id: req.id, result: { stopReason: 'max_tokens' } })
                done()
                return
              }
              write({
                jsonrpc: '2.0',
                method: 'session/update',
                params: {
                  sessionId: sid,
                  update: { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: `ok:${currentModel}:${currentLevel}` } },
                },
              })
              write({ jsonrpc: '2.0', id: req.id, result: { stopReason: 'end_turn' } })
            } else if (req.method === 'session/close') {
              write({ jsonrpc: '2.0', id: req.id, result: {} })
            }
          }
          done()
        },
      })
      return {
        stdin,
        stdout,
        exited: exited.promise,
        stderrTail: () => '',
        terminate: () => exited.resolve({ code: 0, signal: null }),
      }
    },
    runCommand: async () => ({ code: 0, stdout: '1.5.29', stderr: '' }),
    log: { info() {}, warn() {} },
    onModelsChanged() {},
  })
  addCleanup(t, () => runtime.dispose())

  // 1a. session/new chunk [result(A/high), update(B/low)] when requesting A/high -> must write A/high, NOT run on B/low!
  injectOnOpen = true
  const u1 = { id: 'u1', role: 'user', content: [{ type: 'text', text: 't1' }] }
  const r1 = await collect(
    runtime.stream({ model: 'gemini-4-argon', reasoningEffort: 'high', sessionId: 'S-OPEN-ING', system: 'Sys.', messages: [u1] }),
  )
  assert.equal(r1.at(-1)?.reason.kind, 'stop')
  assert.deepEqual(prompted.at(-1), { sid: 's-ing-1', text: 't1', model: 'gemini-4-argon', level: 'high' })
  assert.deepEqual(configWrites.slice(0, 2), [
    ['s-ing-1', 'model', 'gemini-4-argon'],
    ['s-ing-1', 'thought_level', 'high'],
  ])
  const conv = runtime.conversations.get('S-OPEN-ING')
  activeProc = conv.session.process

  // 1b. session/new chunk [result(A/high), update(B/low)] when requesting B/low -> skips writes and runs on B/low.
  injectOnOpen = true
  const writesBefore1b = configWrites.length
  const r1b = await collect(
    runtime.stream({ model: 'gemini-4-neon', reasoningEffort: 'low', sessionId: 'S-OPEN-ING-B', system: 'Sys.', messages: [u1] }),
  )
  assert.equal(r1b.at(-1)?.reason.kind, 'stop')
  assert.equal(configWrites.length, writesBefore1b, 'retained B/low matches requested B/low without redundant writes')
  assert.deepEqual(prompted.at(-1), { sid: 's-ing-2', text: 't1', model: 'gemini-4-neon', level: 'low' })

  // 1c. session/resume chunk [result(A/high), update(B/low)] when requesting A/high -> must rewrite A/high!
  await runtime.parkOrCloseIdleSession(conv)
  assert.equal(conv.session, undefined)
  injectOnOpen = true
  const writesBefore1c = configWrites.length
  const r1c = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      reasoningEffort: 'high',
      sessionId: 'S-OPEN-ING',
      system: 'Sys.',
      messages: [u1, makeOwnAssistant('a1', r1), { id: 'u2', role: 'user', content: [{ type: 'text', text: 't2' }] }],
    }),
  )
  assert.equal(r1c.at(-1)?.reason.kind, 'stop')
  assert.ok(configWrites.slice(writesBefore1c).some(([, id, val]) => id === 'model' && val === 'gemini-4-argon'))
  assert.equal(prompted.at(-1).sid, 's-ing-1')
  assert.equal(prompted.at(-1).model, 'gemini-4-argon')
  assert.equal(prompted.at(-1).level, 'high')
  assert.ok(prompted.at(-1).text.includes('t2'))

  // 1d. fork + truncate clears pre-truncate fork update so stale B/low does not leak onto resumed clean session.
  const db1 = new DatabaseSync(join(home, 'agy', 'conversations', 's-ing-1.db'))
  try {
    db1.prepare('DELETE FROM steps').run()
    db1.prepare('INSERT INTO steps (idx, step_type, status, step_payload) VALUES (?, ?, ?, ?)').run(0, 14, 3, Buffer.from([0x0a, 0x02, 0x6f, 0x6b]))
    db1.prepare('INSERT INTO steps (idx, step_type, status, step_payload) VALUES (?, ?, ?, ?)').run(1, 15, 3, Buffer.from([0x0a, 0x02, 0x6f, 0x6b]))
  } finally {
    db1.close()
  }
  const traj1d = computeSessionTrajectoryDigests(home, 's-ing-1', [
    { lastStepIdx: 1, lastGenMetaIdx: -1, lastExecMetaIdx: -1 },
  ])[0]
  assert.ok(traj1d?.ok)
  const a1Msg = makeOwnAssistant('a1', r1)
  // Build anchored v2 checkpoint over [u1, a1] with verified trajectory digest from s-ing-1.
  assert.equal(writeSessionToolsSidecar(home, 's-ing-1', []), true)
  const reqMsgs1d = [
    u1,
    { role: 'assistant', source: { kind: 'model', provider: 'antigravity-acp' }, content: [{ type: 'text', text: 'ok:gemini-4-argon:high' }] },
  ]
  const cpForkAnchored = {
    version: 2,
    acpSessionId: 's-ing-1',
    lastStepIdx: 1,
    lastGenMetaIdx: -1,
    lastExecMetaIdx: -1,
    anchorEntryId: 'a1',
    systemHash: digest('Sys.'),
    wirePrefixKeys: reqMsgs1d.map((m) => wireMessageKey(m, 'antigravity-acp')),
    toolsDigest: digest([]),
    knownTools: {},
    trajectoryDigest: traj1d.proof.digest,
    model: 'gemini-4-argon',
    effort: 'high',
    hasHistory: false,
  }
  conv.lastCleanCheckpoint = cpForkAnchored
  conv.snapshot = undefined
  stageCheckpoint(runtime, 'S-OPEN-ING', cpForkAnchored)
  await runtime.isolateSession(conv, activeProc, 's-ing-1')
  // Force forkTruncateAndResume to receive [fork(A/high), update(B/low)] on fork, then close+truncate+resume(A/high).
  injectOnOpen = true
  forkDirtySuffix = true
  const opensBefore1d = opens.length
  const writesBefore1d = configWrites.length
  const r1d = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      reasoningEffort: 'high',
      sessionId: 'S-OPEN-ING',
      system: 'Sys.',
      messages: [u1, a1Msg, { id: 'u2', role: 'user', content: [{ type: 'text', text: 't2-fork' }] }],
    }),
  )
  assert.equal(r1d.at(-1)?.reason.kind, 'stop')
  assert.deepEqual(
    opens.slice(opensBefore1d).map(([m]) => m),
    ['session/fork', 'session/resume'],
  )
  assert.equal(configWrites.length, writesBefore1d, 'post-truncate resume A/high must not inherit pre-truncate B/low')
  assert.equal(prompted.at(-1).model, 'gemini-4-argon')
  assert.equal(prompted.at(-1).level, 'high')
  assert.equal(activeProc.listeners.has('s-ing-1'), false, 'closed fork/isolated listener must not remain bound')

  // 2a. CONTINUE_PROMPT config gate: A/high max_tokens receives B/low update immediately before max_tokens -> fails closed & isolates, zero CONTINUE_PROMPT.
  const a1d = makeOwnAssistant('a1d', r1d)
  const forkSid = conv.session.sessionId
  maxTokDriftMode = 'model_and_effort'
  const promptsBefore2a = prompted.length
  await assert.rejects(
    () =>
      collect(
        runtime.stream({
          model: 'gemini-4-argon',
          reasoningEffort: 'high',
          sessionId: 'S-OPEN-ING',
          system: 'Sys.',
          messages: [u1, a1Msg, { id: 'u2', role: 'user', content: [{ type: 'text', text: 't2-fork' }] }, a1d, { id: 'u3', role: 'user', content: [{ type: 'text', text: 't3-maxtok' }] }],
        }),
      ),
    (err) => err?.code === 'TRANSPORT' && err?.kind === 'stream_incomplete',
  )
  assert.equal(prompted.length - promptsBefore2a, 1, 'CONTINUE_PROMPT must NOT be dispatched after B/low drift')
  assert.equal(runtime.isolatedSids.has(forkSid), true)
  assert.equal(conv.needsRebuild, true)
  assert.equal(conv.session, undefined)
  assert.equal(activeProc.listeners.has(forkSid), false)

  // 2b. Effort-only drift (A/high -> A/low before max_tokens) also blocks CONTINUE_PROMPT & isolates.
  const r2bSetup = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      reasoningEffort: 'high',
      sessionId: 'S-OPEN-ING-EFF',
      system: 'Sys.',
      messages: [u1],
    }),
  )
  assert.equal(r2bSetup.at(-1)?.reason.kind, 'stop')
  const convEff = runtime.conversations.get('S-OPEN-ING-EFF')
  const effSid = convEff.session.sessionId
  maxTokDriftMode = 'effort_only'
  const promptsBefore2b = prompted.length
  await assert.rejects(
    () =>
      collect(
        runtime.stream({
          model: 'gemini-4-argon',
          reasoningEffort: 'high',
          sessionId: 'S-OPEN-ING-EFF',
          system: 'Sys.',
          messages: [u1, makeOwnAssistant('ae', r2bSetup), { id: 'ue', role: 'user', content: [{ type: 'text', text: 'te-maxtok' }] }],
        }),
      ),
    (err) => err?.code === 'TRANSPORT' && err?.kind === 'stream_incomplete',
  )
  assert.equal(prompted.length - promptsBefore2b, 1, 'CONTINUE_PROMPT must NOT be dispatched after effort drift')
  assert.equal(runtime.isolatedSids.has(effSid), true)
  assert.equal(convEff.session, undefined)
})

test('malformed ACP configOptions (same-chunk [null] + [] on open and live [null] update) neither leaks session nor poisons effort lookup', async (t) => {
  const { PassThrough, Writable } = await import('node:stream')
  const home = makeTempDir(t, 'pi-agy-malformed-cfg-')

  const makeOpts = (modelVal, levelVal) => [
    {
      id: 'model',
      category: 'model',
      type: 'select',
      currentValue: modelVal,
      options: [
        { value: 'gemini-4-argon', name: 'Gemini 4 Argon' },
        { value: 'gemini-4-neon', name: 'Gemini 4 Neon' },
      ],
    },
    {
      id: 'thought_level',
      category: 'thought_level',
      type: 'select',
      currentValue: levelVal,
      options: [
        { value: 'low', name: 'Low' },
        { value: 'medium', name: 'Medium' },
        { value: 'high', name: 'High' },
      ],
    },
  ]

  let seq = 0
  let currentModel = 'gemini-4-argon'
  let currentLevel = 'high'
  let openMode = 'malformed_same_chunk' // 'malformed_same_chunk' | 'normal'
  let injectLiveNull = false

  const runtime = new AntigravityRuntime({
    config: { ...DEFAULT_CONFIG, command: fakeAgy, home, requireDoorstop: false },
    spawnAcp: () => {
      const stdout = new PassThrough()
      const exited = Promise.withResolvers()
      const write = (payload) => stdout.write(`${JSON.stringify(payload)}\n`)
      const stdin = new Writable({
        write(chunk, _enc, done) {
          for (const line of String(chunk).split('\n').filter(Boolean)) {
            const req = JSON.parse(line)
            if (req.method === 'initialize') {
              write({ jsonrpc: '2.0', id: req.id, result: { protocolVersion: 1 } })
            } else if (req.method === 'session/new') {
              const sid = `s-mal-${++seq}`
              currentModel = 'gemini-4-argon'
              currentLevel = 'high'
              if (openMode === 'malformed_same_chunk') {
                openMode = 'normal'
                const resLine = JSON.stringify({
                  jsonrpc: '2.0',
                  id: req.id,
                  result: {
                    sessionId: sid,
                    configOptions: [null],
                    models: { availableModels: [null, { modelId: 'gemini-4-argon-high' }] },
                  },
                })
                const updLine = JSON.stringify({
                  jsonrpc: '2.0',
                  method: 'session/update',
                  params: {
                    sessionId: sid,
                    update: { sessionUpdate: 'config_option_update', configOptions: [] },
                  },
                })
                stdout.write(`${resLine}\n${updLine}\n`)
              } else {
                write({
                  jsonrpc: '2.0',
                  id: req.id,
                  result: { sessionId: sid, configOptions: makeOpts(currentModel, currentLevel) },
                })
              }
            } else if (req.method === 'session/set_config_option') {
              if (req.params.configId === 'model') currentModel = req.params.value
              if (req.params.configId === 'thought_level') currentLevel = req.params.value
              write({
                jsonrpc: '2.0',
                id: req.id,
                result: { configOptions: makeOpts(currentModel, currentLevel) },
              })
            } else if (req.method === 'session/prompt') {
              const sid = req.params.sessionId
              if (injectLiveNull) {
                injectLiveNull = false
                write({
                  jsonrpc: '2.0',
                  method: 'session/update',
                  params: {
                    sessionId: sid,
                    update: { sessionUpdate: 'config_option_update', configOptions: [null] },
                  },
                })
              }
              write({
                jsonrpc: '2.0',
                method: 'session/update',
                params: {
                  sessionId: sid,
                  update: { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'ok' } },
                },
              })
              write({ jsonrpc: '2.0', id: req.id, result: { stopReason: 'end_turn' } })
            } else if (req.method === 'session/close') {
              write({ jsonrpc: '2.0', id: req.id, result: {} })
            }
          }
          done()
        },
      })
      return {
        stdin,
        stdout,
        exited: exited.promise,
        stderrTail: () => '',
        terminate: () => exited.resolve({ code: 0, signal: null }),
      }
    },
    runCommand: async () => ({ code: 0, stdout: '1.5.29', stderr: '' }),
    log: { info() {}, warn() {} },
    onModelsChanged() {},
  })
  addCleanup(t, () => runtime.dispose())

  // Direct catalog guard sanity checks for malformed arrays/entries.
  assert.equal(
    findConfigOption([null, { id: 'thought_level', options: [null, { group: 'g', options: [null, { value: 'high' }] }] }], 'thought_level')?.id,
    'thought_level',
  )
  assert.deepEqual(
    offeredEffortsFrom({ id: 'thought_level', options: [null, { group: 'g', options: [null, { value: 'high' }] }] }),
    ['high'],
  )

  // (a) Same-chunk session/new { configOptions: [null] } + config_option_update: [] installs cleanly with zero leak.
  const u1 = { id: 'u1', role: 'user', content: [{ type: 'text', text: 't1' }] }
  const r1 = await collect(
    runtime.stream({ model: 'gemini-4-argon', reasoningEffort: 'high', sessionId: 'S-MAL-OPEN', system: 'Sys.', messages: [u1] }),
  )
  assert.equal(r1.at(-1)?.reason.kind, 'stop')
  assert.equal(runtime.status().liveSessions, 1)
  assert.equal(runtime.tenants.size, 1)
  const convA = runtime.conversations.get('S-MAL-OPEN')
  assert.ok(convA.session)
  assert.equal(runtime.claimedByProc.get(convA.session.process)?.size, 1)
  assert.ok(convA.session.configOptions.every((o) => o !== null && typeof o === 'object'))

  // (b) Live config_option_update: [null] does not poison session.configOptions or crash subsequent effort lookup.
  injectLiveNull = true
  const r2 = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      reasoningEffort: 'high',
      sessionId: 'S-MAL-OPEN',
      system: 'Sys.',
      messages: [u1, makeOwnAssistant('a1', r1), { id: 'u2', role: 'user', content: [{ type: 'text', text: 't2' }] }],
    }),
  )
  assert.equal(r2.at(-1)?.reason.kind, 'stop')
  assert.ok(convA.session.configOptions.every((o) => o !== null && typeof o === 'object'))

  const r3 = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      reasoningEffort: 'high',
      sessionId: 'S-MAL-OPEN',
      system: 'Sys.',
      messages: [
        u1,
        makeOwnAssistant('a1', r1),
        { id: 'u2', role: 'user', content: [{ type: 'text', text: 't2' }] },
        makeOwnAssistant('a2', r2),
        { id: 'u3', role: 'user', content: [{ type: 'text', text: 't3' }] },
      ],
    }),
  )
  assert.equal(r3.at(-1)?.reason.kind, 'stop')
})

function makeSplitProofRuntime(t, onPrompt) {
  const home = makeTempDir(t, 'pi-agy-split-proof-')
  const openDbs = []
  const seenPrompts = []
  const infoLogs = []
  const warnLogs = []
  let sidCount = 0
  let promptNum = 0

  const fakeSig = Buffer.from([0x00, 0x0a, 0xff, 0xfe, 0x80, 0x01, 0x12, 0x34])
  const mkChatCall = (tc) =>
    Buffer.concat([
      pbStringField(1, tc.id),
      pbStringField(2, tc.name),
      pbStringField(3, tc.argumentsJson),
      pbBytesField(7, fakeSig),
    ])
  const mkMeta = (execId, tc) =>
    Buffer.concat([...(tc ? [pbBytesField(4, mkChatCall(tc))] : []), pbStringField(12, execId)])
  const mkUser14 = (execId, text) =>
    Buffer.concat([
      pbVarintField(1, 14),
      pbVarintField(4, 3),
      pbBytesField(5, mkMeta(execId)),
      pbBytesField(19, Buffer.concat([pbStringField(2, text), pbBytesField(3, pbStringField(1, text))])),
    ])
  const mkPlanner15 = (execId, { response, stopReason = 2, toolCalls = [] } = {}) =>
    Buffer.concat([
      pbVarintField(1, 15),
      pbVarintField(4, 3),
      pbBytesField(5, mkMeta(execId)),
      pbBytesField(
        20,
        Buffer.concat([
          ...(response !== undefined ? [pbStringField(1, response)] : []),
          ...toolCalls.map((tc) => pbBytesField(7, mkChatCall(tc))),
          pbVarintField(12, stopReason),
        ]),
      ),
    ])
  const mk132 = (execId, tc, { status = 3, resultText } = {}) => {
    const inner = resultText !== undefined
      ? pbBytesField(2, Buffer.concat([pbStringField(1, resultText), pbBytesField(3, pbStringField(5, 'det'))]))
      : Buffer.alloc(0)
    return Buffer.concat([
      pbVarintField(1, 132),
      pbVarintField(4, status),
      pbBytesField(5, mkMeta(execId, tc)),
      pbBytesField(140, inner),
    ])
  }

  let currentDb = null
  const runtime = new AntigravityRuntime({
    config: { ...DEFAULT_CONFIG, command: fakeAgy, home, requireDoorstop: false, parkSettleMs: 30 },
    spawnAcp: () => {
      const stdin = new PassThrough()
      const stdout = new PassThrough()
      const exited = Promise.withResolvers()
      let db = null
      let sIdx = 0
      let gIdx = 0
      let mcp = null
      let activeSid = null
      let activePrompt = null

      const send = (msg) => stdout.write(`${JSON.stringify(msg)}\n`)
      const terminate = () => {
        for (const d of openDbs) {
          try { d.close() } catch {}
        }
        stdin.destroy()
        stdout.end()
        exited.resolve({ code: 0, signal: null })
      }

      const helpers = {
        get db() { return db },
        get activeSid() { return activeSid },
        get activePrompt() { return activePrompt },
        set activePrompt(v) { activePrompt = v },
        insertUser(execId, text) {
          const idx = sIdx++
          db.prepare('INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, step_payload) VALUES (?, 14, 3, 0, ?, ?)').run(
            idx,
            mkMeta(execId),
            mkUser14(execId, text),
          )
          db.prepare('INSERT INTO gen_metadata (idx, data, size) VALUES (?, ?, 0)').run(gIdx++, Buffer.alloc(0))
          return idx
        },
        insertPlanner(execId, opts) {
          const idx = sIdx++
          db.prepare('INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, step_payload) VALUES (?, 15, 3, 0, ?, ?)').run(
            idx,
            mkMeta(execId),
            mkPlanner15(execId, opts),
          )
          return idx
        },
        insertError503(execId) {
          const idx = sIdx++
          const det = makeErrorDetailsPayload({ fullError: 'UNAVAILABLE (code 503): down' })
          db.prepare('INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, error_details, step_payload) VALUES (?, 17, 7, 0, ?, ?, ?)').run(
            idx,
            mkMeta(execId),
            det,
            makeErrorMessagePayload(det),
          )
          return idx
        },
        async runTool(execId, tc, { overrideResultText, skipUpdate } = {}) {
          const idx = sIdx++
          db.prepare('INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, step_payload) VALUES (?, 132, 9, 0, ?, ?)').run(
            idx,
            mkMeta(execId, tc),
            mk132(execId, tc, { status: 9 }),
          )
          const headers = { 'content-type': 'application/json', accept: 'application/json, text/event-stream' }
          for (const h of mcp?.headers ?? []) headers[h.name.toLowerCase()] = h.value
          const resText = await fetch(mcp.url, {
            method: 'POST',
            headers,
            body: JSON.stringify({
              jsonrpc: '2.0',
              id: 1,
              method: 'tools/call',
              params: {
                name: tc.name,
                arguments: JSON.parse(tc.argumentsJson),
                _meta: { 'antigravity.google/conversation_id': activeSid },
              },
            }),
          }).then((r) => r.text())
          let resultText = overrideResultText
          if (resultText === undefined) {
            const dataLine = resText
              .split(/\r?\n/)
              .find((l) => l.startsWith('data:'))
            const parsed = JSON.parse(dataLine ? dataLine.slice(5).trim() : resText)
            resultText = parsed?.result?.content?.find((c) => c.type === 'text')?.text ?? ''
          }
          if (!skipUpdate) {
            db.prepare('UPDATE steps SET status = 3, step_payload = ? WHERE idx = ?').run(
              mk132(execId, tc, { status: 3, resultText }),
              idx,
            )
          }
          return idx
        },
        emitText(text) {
          send({
            jsonrpc: '2.0',
            method: 'session/update',
            params: { sessionId: activeSid, update: { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text } } },
          })
        },
        finishActivePrompt(stopReason = 'end_turn') {
          const id = activePrompt.id
          activePrompt = null
          send({ jsonrpc: '2.0', id, result: { stopReason } })
        },
        failActivePrompt503() {
          const id = activePrompt.id
          activePrompt = null
          send({ jsonrpc: '2.0', id, error: { code: -32603, message: 'UNAVAILABLE (code 503): down' } })
        },
      }

      stdin.on('data', (chunk) => {
        for (const line of String(chunk).split('\n').filter(Boolean)) {
          const req = JSON.parse(line)
          if (req.method === 'initialize') {
            send({ jsonrpc: '2.0', id: req.id, result: { protocolVersion: 1, agentInfo: { name: 'fake', version: '1.5.30' } } })
          } else if (req.method === 'session/new') {
            activeSid = `s-split-${++sidCount}`
            mcp = req.params.mcpServers?.[0] ?? null
            const convDir = join(home, 'agy', 'conversations')
            mkdirSync(convDir, { recursive: true })
            db = new DatabaseSync(join(convDir, `${activeSid}.db`))
            currentDb = db
            openDbs.push(db)
            db.exec('CREATE TABLE steps (idx INTEGER PRIMARY KEY, step_type INTEGER NOT NULL, status INTEGER NOT NULL, has_subtrajectory INTEGER NOT NULL DEFAULT 0, metadata BLOB, error_details BLOB, task_details BLOB, step_payload BLOB); CREATE TABLE gen_metadata (idx INTEGER PRIMARY KEY, data BLOB NOT NULL, size INTEGER NOT NULL DEFAULT 0); CREATE TABLE executor_metadata (idx INTEGER PRIMARY KEY, data BLOB NOT NULL);')
            sIdx = 0
            gIdx = 0
            send({ jsonrpc: '2.0', id: req.id, result: { sessionId: activeSid, configOptions: [] } })
          } else if (req.method === 'session/resume') {
            activeSid = req.params.sessionId
            mcp = req.params.mcpServers?.[0] ?? null
            db = new DatabaseSync(join(home, 'agy', 'conversations', `${activeSid}.db`))
            currentDb = db
            openDbs.push(db)
            sIdx = Number(db.prepare('SELECT COALESCE(MAX(idx) + 1, 0) AS n FROM steps').get().n)
            gIdx = Number(db.prepare('SELECT COALESCE(MAX(idx) + 1, 0) AS n FROM gen_metadata').get().n)
            send({ jsonrpc: '2.0', id: req.id, result: { sessionId: activeSid, configOptions: [] } })
          } else if (req.method === 'session/set_config_option') {
            send({ jsonrpc: '2.0', id: req.id, result: { configOptions: [] } })
          } else if (req.method === 'session/cancel') {
            send({ jsonrpc: '2.0', id: req.id, result: {} })
          } else if (req.method === 'session/close') {
            try { db?.close() } catch {}
            send({ jsonrpc: '2.0', id: req.id, result: {} })
          } else if (req.method === 'session/prompt') {
            const text = req.params.prompt.filter((b) => b.type === 'text').map((b) => b.text).join('')
            seenPrompts.push(text)
            if (activePrompt !== null) {
              // Mid-turn steer: write USER_INPUT, ack prior prompt, transfer completion to steer id.
              const prevId = activePrompt.id
              activePrompt.id = req.id
              helpers.insertUser(activePrompt.execId, text)
              send({ jsonrpc: '2.0', id: prevId, result: { stopReason: 'end_turn' } })
            } else {
              promptNum++
              const execId = `exec-${promptNum}`
              activePrompt = { id: req.id, execId }
              void Promise.resolve(onPrompt(promptNum, text, execId, helpers)).catch((err) => {
                if (activePrompt !== null) {
                  const id = activePrompt.id
                  activePrompt = null
                  send({ jsonrpc: '2.0', id, error: { code: -32603, message: String(err) } })
                }
              })
            }
          }
        }
      })
      return { stdin, stdout, exited: exited.promise, terminate, stderrTail: () => '' }
    },
    runCommand: async () => ({ code: 0, stdout: '1.5.30', stderr: '' }),
    log: {
      info(msg) { infoLogs.push(msg) },
      warn(msg) { warnLogs.push(msg) },
    },
    onModelsChanged() {},
  })
  addCleanup(t, () => runtime.dispose())
  return {
    runtime,
    home,
    seenPrompts,
    infoLogs,
    warnLogs,
    get db() { return currentDb },
  }
}

test('DP3 E2E: 3-call serial split PLANNER_RESPONSE finishes clean with checkpoint, merged issuedIds, info-only in_progress logs, and live_fast follow-up', async (t) => {
  const c1 = { id: 'agy-s1', name: 't1', argumentsJson: '{"i":1}' }
  const c2 = { id: 'agy-s2', name: 't2', argumentsJson: '{"i":2}' }
  const c3 = { id: 'agy-s3', name: 't3', argumentsJson: '{"i":3}' }

  const { runtime, seenPrompts, infoLogs, warnLogs } = makeSplitProofRuntime(t, async (promptNum, text, execId, h) => {
    h.insertUser(execId, text)
    if (promptNum === 1) {
      h.insertPlanner(execId, { toolCalls: [c1, c2, c3] })
      await h.runTool(execId, c1)
      await h.runTool(execId, c2)
      await h.runTool(execId, c3)
      h.insertPlanner(execId, { response: 'ALL_THREE_DONE' })
      h.emitText('ALL_THREE_DONE')
      h.finishActivePrompt('end_turn')
    } else {
      h.insertPlanner(execId, { response: 'FOLLOW_UP_OK' })
      h.emitText('FOLLOW_UP_OK')
      h.finishActivePrompt('end_turn')
    }
  })

  const tools = [
    { name: 't1', description: 'T1', parameters: { type: 'object' } },
    { name: 't2', description: 'T2', parameters: { type: 'object' } },
    { name: 't3', description: 'T3', parameters: { type: 'object' } },
  ]
  const sid = 'S-SPLIT-3'
  const u1 = { id: 'u1', role: 'user', content: [{ type: 'text', text: 'run 3 serial tools' }] }
  const r1 = await collect(runtime.stream({ model: 'gemini-4-argon', sessionId: sid, tools, messages: [u1] }))
  const call1 = r1.find((c) => c.type === 'block-end' && c.block.type === 'tool-call')?.block
  assert.ok(call1)
  const conv = runtime.conversations.get(sid)
  const initialSid = conv.session.sessionId
  warnLogs.length = 0

  const m1 = [u1, { id: 'a1', role: 'assistant', source: { kind: 'model', provider: 'antigravity-acp' }, content: [call1] }, { id: 'tr1', role: 'tool', toolCallId: call1.id, content: [{ type: 'text', text: 'R1' }] }]
  const r2 = await collect(runtime.stream({ model: 'gemini-4-argon', sessionId: sid, tools, messages: m1 }))
  const call2 = r2.find((c) => c.type === 'block-end' && c.block.type === 'tool-call')?.block
  assert.ok(call2)

  const m2 = [...m1, { id: 'a2', role: 'assistant', source: { kind: 'model', provider: 'antigravity-acp' }, content: [call2] }, { id: 'tr2', role: 'tool', toolCallId: call2.id, content: [{ type: 'text', text: 'R2' }] }]
  const r3 = await collect(runtime.stream({ model: 'gemini-4-argon', sessionId: sid, tools, messages: m2 }))
  const call3 = r3.find((c) => c.type === 'block-end' && c.block.type === 'tool-call')?.block
  assert.ok(call3)

  const m3 = [...m2, { id: 'a3', role: 'assistant', source: { kind: 'model', provider: 'antigravity-acp' }, content: [call3] }, { id: 'tr3', role: 'tool', toolCallId: call3.id, content: [{ type: 'text', text: 'R3' }] }]
  const rFinal = await collect(runtime.stream({ model: 'gemini-4-argon', sessionId: sid, tools, messages: m3 }))
  assert.equal(rFinal.at(-1)?.reason.kind, 'stop')
  assert.equal(textFromChunks(rFinal), 'ALL_THREE_DONE')
  assert.equal(conv.liveDirty, false)

  const cp = runtime.captureCheckpoint(sid, cleanAnchor(rFinal, 'a4'))
  assert.ok(cp, 'clean 3-call split turn must produce a valid checkpoint')
  assert.equal(cp.wirePrefixKeys.length, 8)
  assert.equal(warnLogs.length, 0, `expected zero warn logs after initial open, got: ${JSON.stringify(warnLogs)}`)
  assert.ok(infoLogs.some((m) => m.includes('parked_handoff: path=window_in_progress remaining=2')))
  assert.ok(infoLogs.some((m) => m.includes('parked_handoff: path=window_in_progress remaining=1')))

  // Next user turn must hit live_fast with zero <conversation_history> replay and zero warns.
  const u2 = { id: 'u2', role: 'user', content: [{ type: 'text', text: 'next turn clean' }] }
  const rNext = await collect(
    runtime.stream({ model: 'gemini-4-argon', sessionId: sid, tools, messages: [...m3, makeOwnAssistant('a4', rFinal), u2] }),
  )
  assert.equal(rNext.at(-1)?.reason.kind, 'stop')
  assert.equal(conv.session?.sessionId, initialSid)
  assert.equal(seenPrompts.at(-1), 'next turn clean')
  assert.ok(warnLogs.some((m) => m.includes('recovery: path=live_delta covered=8 tail=1')))
  assert.equal(
    warnLogs.filter((m) => !m.startsWith('recovery: path=live_delta')).length,
    0,
    `expected zero non-live_delta warns on Turn 2, got: ${JSON.stringify(warnLogs)}`,
  )
})

test('DP3 E2E: 3-call serial split closed mid-turn by 2nd tool group advances verifiedToolSnapshot with merged issuedIds', async (t) => {
  const c1 = { id: 'agy-g1-1', name: 't1', argumentsJson: '{"i":1}' }
  const c2 = { id: 'agy-g1-2', name: 't2', argumentsJson: '{"i":2}' }
  const c3 = { id: 'agy-g1-3', name: 't3', argumentsJson: '{"i":3}' }
  const c4 = { id: 'agy-g2-1', name: 't1', argumentsJson: '{"i":4}' }
  let c3Idx = -1

  const { runtime, seenPrompts, warnLogs } = makeSplitProofRuntime(t, async (promptNum, text, execId, h) => {
    h.insertUser(execId, text)
    if (promptNum === 1) {
      h.insertPlanner(execId, { toolCalls: [c1, c2, c3] })
      await h.runTool(execId, c1)
      await h.runTool(execId, c2)
      c3Idx = await h.runTool(execId, c3)
      h.insertPlanner(execId, { toolCalls: [c4] })
      await h.runTool(execId, c4)
      h.insertPlanner(execId, { response: 'TWO_GROUPS_DONE' })
      h.emitText('TWO_GROUPS_DONE')
      h.finishActivePrompt('end_turn')
    } else {
      h.insertPlanner(execId, { response: 'TURN2_OK' })
      h.emitText('TURN2_OK')
      h.finishActivePrompt('end_turn')
    }
  })

  const tools = [
    { name: 't1', description: 'T1', parameters: { type: 'object' } },
    { name: 't2', description: 'T2', parameters: { type: 'object' } },
    { name: 't3', description: 'T3', parameters: { type: 'object' } },
  ]
  const sid = 'S-SPLIT-2GRP'
  const u1 = { id: 'u1', role: 'user', content: [{ type: 'text', text: 'two groups' }] }
  const r1 = await collect(runtime.stream({ model: 'gemini-4-argon', sessionId: sid, tools, messages: [u1] }))
  const call1 = r1.find((c) => c.type === 'block-end' && c.block.type === 'tool-call')?.block
  const conv = runtime.conversations.get(sid)
  const initialSid = conv.session.sessionId
  warnLogs.length = 0

  const m1 = [u1, { id: 'a1', role: 'assistant', source: { kind: 'model', provider: 'antigravity-acp' }, content: [call1] }, { id: 'tr1', role: 'tool', toolCallId: call1.id, content: [{ type: 'text', text: 'R1' }] }]
  const r2 = await collect(runtime.stream({ model: 'gemini-4-argon', sessionId: sid, tools, messages: m1 }))
  const call2 = r2.find((c) => c.type === 'block-end' && c.block.type === 'tool-call')?.block

  const m2 = [...m1, { id: 'a2', role: 'assistant', source: { kind: 'model', provider: 'antigravity-acp' }, content: [call2] }, { id: 'tr2', role: 'tool', toolCallId: call2.id, content: [{ type: 'text', text: 'R2' }] }]
  const r3 = await collect(runtime.stream({ model: 'gemini-4-argon', sessionId: sid, tools, messages: m2 }))
  const call3 = r3.find((c) => c.type === 'block-end' && c.block.type === 'tool-call')?.block
  // Mid-group: verifiedToolSnapshot must NOT advance yet.
  assert.equal(conv.verifiedToolSnapshot, undefined)

  // Delivering c3 closes P1 while c4 parks: verifiedToolSnapshot MUST advance over all 3 calls!
  const m3 = [...m2, { id: 'a3', role: 'assistant', source: { kind: 'model', provider: 'antigravity-acp' }, content: [call3] }, { id: 'tr3', role: 'tool', toolCallId: call3.id, content: [{ type: 'text', text: 'R3' }] }]
  const r4 = await collect(runtime.stream({ model: 'gemini-4-argon', sessionId: sid, tools, messages: m3 }))
  const call4 = r4.find((c) => c.type === 'block-end' && c.block.type === 'tool-call')?.block
  assert.ok(call4)
  assert.equal(conv.verifiedToolSnapshot?.wirePrefixKeys?.length, 7)
  assert.equal(conv.verifiedToolSnapshot?.cursors?.lastStepIdx, c3Idx)
  assert.deepEqual(conv.verifiedToolSnapshot?.batchToolCallIds, [call3.id])

  const m4 = [...m3, { id: 'a4', role: 'assistant', source: { kind: 'model', provider: 'antigravity-acp' }, content: [call4] }, { id: 'tr4', role: 'tool', toolCallId: call4.id, content: [{ type: 'text', text: 'R4' }] }]
  const rFinal = await collect(runtime.stream({ model: 'gemini-4-argon', sessionId: sid, tools, messages: m4 }))
  assert.equal(rFinal.at(-1)?.reason.kind, 'stop')
  assert.equal(conv.liveDirty, false)
  const cp = runtime.captureCheckpoint(sid, cleanAnchor(rFinal, 'a5'))
  assert.ok(cp)
  assert.equal(cp.wirePrefixKeys.length, 10)
  assert.equal(warnLogs.length, 0)

  const u2 = { id: 'u2', role: 'user', content: [{ type: 'text', text: 'after two groups' }] }
  const rNext = await collect(
    runtime.stream({ model: 'gemini-4-argon', sessionId: sid, tools, messages: [...m4, makeOwnAssistant('a5', rFinal), u2] }),
  )
  assert.equal(rNext.at(-1)?.reason.kind, 'stop')
  assert.equal(conv.session?.sessionId, initialSid)
  assert.equal(seenPrompts.at(-1), 'after two groups')
})

test('DP3 E2E: split group with mid-group steerBlocks succeeds clean, and end-of-group steerBlocks + tool delta hitting 503 preserves preSteerKnownTools and pre-steer cursor', async (t) => {
  const c1 = { id: 'agy-st1', name: 't1', argumentsJson: '{"i":1}' }
  const c2 = { id: 'agy-st2', name: 't2', argumentsJson: '{"i":2}' }
  const c3 = { id: 'agy-st3', name: 't3', argumentsJson: '{"i":3}' }
  const baseTools = [
    { name: 't1', description: 'T1', parameters: { type: 'object' } },
    { name: 't2', description: 'T2', parameters: { type: 'object' } },
    { name: 't3', description: 'T3', parameters: { type: 'object' } },
  ]
  const expandedTools = [
    ...baseTools,
    { name: 't4', description: 'T4 added on steer', parameters: { type: 'object' } },
  ]

  // Sub-case A: mid-group steerBlocks between c1 and c2 finishes cleanly with checkpoint.
  {
    const { runtime, seenPrompts, warnLogs } = makeSplitProofRuntime(t, async (promptNum, text, execId, h) => {
      h.insertUser(execId, text)
      if (promptNum === 1) {
        h.insertPlanner(execId, { toolCalls: [c1, c2, c3] })
        await h.runTool(execId, c1)
        await h.runTool(execId, c2)
        await h.runTool(execId, c3)
        h.insertPlanner(execId, { response: 'MID_STEER_DONE' })
        h.emitText('MID_STEER_DONE')
        h.finishActivePrompt('end_turn')
      } else {
        h.insertPlanner(execId, { response: 'NEXT_OK' })
        h.emitText('NEXT_OK')
        h.finishActivePrompt('end_turn')
      }
    })
    const sid = 'S-MID-STEER'
    const u1 = { id: 'u1', role: 'user', content: [{ type: 'text', text: 'start mid steer' }] }
    const r1 = await collect(runtime.stream({ model: 'gemini-4-argon', sessionId: sid, tools: baseTools, messages: [u1] }))
    const call1 = r1.find((c) => c.type === 'block-end' && c.block.type === 'tool-call')?.block
    const conv = runtime.conversations.get(sid)
    const initialSid = conv.session.sessionId
    warnLogs.length = 0

    const uSteer = { id: 'u-steer', role: 'user', content: [{ type: 'text', text: 'steer mid split' }] }
    const m1 = [u1, { id: 'a1', role: 'assistant', source: { kind: 'model', provider: 'antigravity-acp' }, content: [call1] }, { id: 'tr1', role: 'tool', toolCallId: call1.id, content: [{ type: 'text', text: 'R1' }] }, uSteer]
    const r2 = await collect(runtime.stream({ model: 'gemini-4-argon', sessionId: sid, tools: baseTools, messages: m1 }))
    const call2 = r2.find((c) => c.type === 'block-end' && c.block.type === 'tool-call')?.block

    const m2 = [...m1, { id: 'a2', role: 'assistant', source: { kind: 'model', provider: 'antigravity-acp' }, content: [call2] }, { id: 'tr2', role: 'tool', toolCallId: call2.id, content: [{ type: 'text', text: 'R2' }] }]
    const r3 = await collect(runtime.stream({ model: 'gemini-4-argon', sessionId: sid, tools: baseTools, messages: m2 }))
    const call3 = r3.find((c) => c.type === 'block-end' && c.block.type === 'tool-call')?.block

    const m3 = [...m2, { id: 'a3', role: 'assistant', source: { kind: 'model', provider: 'antigravity-acp' }, content: [call3] }, { id: 'tr3', role: 'tool', toolCallId: call3.id, content: [{ type: 'text', text: 'R3' }] }]
    const rFinal = await collect(runtime.stream({ model: 'gemini-4-argon', sessionId: sid, tools: baseTools, messages: m3 }))
    assert.equal(rFinal.at(-1)?.reason.kind, 'stop')
    assert.equal(conv.liveDirty, false)
    const cp = runtime.captureCheckpoint(sid, cleanAnchor(rFinal, 'a4'))
    assert.ok(cp)
    assert.equal(cp.wirePrefixKeys.length, 9)
    assert.equal(warnLogs.length, 0)

    const u2 = { id: 'u2', role: 'user', content: [{ type: 'text', text: 'post steer turn' }] }
    const rNext = await collect(
      runtime.stream({ model: 'gemini-4-argon', sessionId: sid, tools: baseTools, messages: [...m3, makeOwnAssistant('a4', rFinal), u2] }),
    )
    assert.equal(rNext.at(-1)?.reason.kind, 'stop')
    assert.equal(conv.session?.sessionId, initialSid)
    assert.equal(seenPrompts.at(-1), 'post steer turn')
  }

  // Sub-case B: end-of-group steerBlocks + tool delta hitting 503 preserves preSteerKnownTools & pre-steer cursor on verifiedToolSnapshot.
  {
    let c3Idx = -1
    const { runtime } = makeSplitProofRuntime(t, async (promptNum, text, execId, h) => {
      h.insertUser(execId, text)
      if (promptNum === 1) {
        h.insertPlanner(execId, { toolCalls: [c1, c2, c3] })
        await h.runTool(execId, c1)
        await h.runTool(execId, c2)
        c3Idx = await h.runTool(execId, c3)
        h.insertError503(execId)
        h.failActivePrompt503()
      }
    })
    const sid = 'S-END-STEER-503'
    const u1 = { id: 'u1', role: 'user', content: [{ type: 'text', text: 'end steer 503' }] }
    const r1 = await collect(runtime.stream({ model: 'gemini-4-argon', sessionId: sid, tools: baseTools, messages: [u1] }))
    const call1 = r1.find((c) => c.type === 'block-end' && c.block.type === 'tool-call')?.block
    const conv = runtime.conversations.get(sid)

    const m1 = [u1, { id: 'a1', role: 'assistant', source: { kind: 'model', provider: 'antigravity-acp' }, content: [call1] }, { id: 'tr1', role: 'tool', toolCallId: call1.id, content: [{ type: 'text', text: 'R1' }] }]
    const r2 = await collect(runtime.stream({ model: 'gemini-4-argon', sessionId: sid, tools: baseTools, messages: m1 }))
    const call2 = r2.find((c) => c.type === 'block-end' && c.block.type === 'tool-call')?.block

    const m2 = [...m1, { id: 'a2', role: 'assistant', source: { kind: 'model', provider: 'antigravity-acp' }, content: [call2] }, { id: 'tr2', role: 'tool', toolCallId: call2.id, content: [{ type: 'text', text: 'R2' }] }]
    const r3 = await collect(runtime.stream({ model: 'gemini-4-argon', sessionId: sid, tools: baseTools, messages: m2 }))
    const call3 = r3.find((c) => c.type === 'block-end' && c.block.type === 'tool-call')?.block

    const uSteer = { id: 'u-steer-end', role: 'user', content: [{ type: 'text', text: 'steer at close' }] }
    const m3 = [...m2, { id: 'a3', role: 'assistant', source: { kind: 'model', provider: 'antigravity-acp' }, content: [call3] }, { id: 'tr3', role: 'tool', toolCallId: call3.id, content: [{ type: 'text', text: 'R3' }] }, uSteer]
    await assert.rejects(
      () => collect(runtime.stream({ model: 'gemini-4-argon', sessionId: sid, tools: expandedTools, messages: m3 })),
      (err) => err instanceof LlmError && err.kind === 'server_unavailable',
    )
    assert.ok(conv.verifiedToolSnapshot, 'closing call before steer+503 must promote verifiedToolSnapshot')
    assert.equal(conv.verifiedToolSnapshot.cursors.lastStepIdx, c3Idx)
    assert.equal(conv.verifiedToolSnapshot.wirePrefixKeys.length, 7)
    assert.deepEqual(conv.verifiedToolSnapshot.batchToolCallIds, [call3.id])
    assert.equal('t4' in conv.verifiedToolSnapshot.knownTools, false, 'verifiedToolSnapshot must preserve preSteerKnownTools without t4')
    assert.equal('t1' in conv.verifiedToolSnapshot.knownTools, true)
  }
})

test('DP3 E2E: split tool group followed by max_tokens continuation finishes clean with checkpoint and live_fast follow-up', async (t) => {
  const c1 = { id: 'agy-mt1', name: 't1', argumentsJson: '{"i":1}' }
  const c2 = { id: 'agy-mt2', name: 't2', argumentsJson: '{"i":2}' }
  const c3 = { id: 'agy-mt3', name: 't3', argumentsJson: '{"i":3}' }

  const { runtime, seenPrompts, warnLogs } = makeSplitProofRuntime(t, async (promptNum, text, execId, h) => {
    h.insertUser(execId, text)
    if (promptNum === 1) {
      h.insertPlanner(execId, { toolCalls: [c1, c2, c3] })
      await h.runTool(execId, c1)
      await h.runTool(execId, c2)
      await h.runTool(execId, c3)
      h.insertPlanner(execId, { response: 'Split part 1 ', stopReason: 3 })
      h.emitText('Split part 1 ')
      h.finishActivePrompt('max_tokens')
    } else if (promptNum === 2) {
      h.insertPlanner(execId, { response: 'Split part 2', stopReason: 2 })
      h.emitText('Split part 2')
      h.finishActivePrompt('end_turn')
    } else {
      h.insertPlanner(execId, { response: 'AFTER_CONT' })
      h.emitText('AFTER_CONT')
      h.finishActivePrompt('end_turn')
    }
  })

  const tools = [
    { name: 't1', description: 'T1', parameters: { type: 'object' } },
    { name: 't2', description: 'T2', parameters: { type: 'object' } },
    { name: 't3', description: 'T3', parameters: { type: 'object' } },
  ]
  const sid = 'S-SPLIT-MAXTOK'
  const u1 = { id: 'u1', role: 'user', content: [{ type: 'text', text: 'split then max_tokens' }] }
  const r1 = await collect(runtime.stream({ model: 'gemini-4-argon', sessionId: sid, tools, messages: [u1] }))
  const call1 = r1.find((c) => c.type === 'block-end' && c.block.type === 'tool-call')?.block
  const conv = runtime.conversations.get(sid)
  const initialSid = conv.session.sessionId
  warnLogs.length = 0

  const m1 = [u1, { id: 'a1', role: 'assistant', source: { kind: 'model', provider: 'antigravity-acp' }, content: [call1] }, { id: 'tr1', role: 'tool', toolCallId: call1.id, content: [{ type: 'text', text: 'R1' }] }]
  const r2 = await collect(runtime.stream({ model: 'gemini-4-argon', sessionId: sid, tools, messages: m1 }))
  const call2 = r2.find((c) => c.type === 'block-end' && c.block.type === 'tool-call')?.block

  const m2 = [...m1, { id: 'a2', role: 'assistant', source: { kind: 'model', provider: 'antigravity-acp' }, content: [call2] }, { id: 'tr2', role: 'tool', toolCallId: call2.id, content: [{ type: 'text', text: 'R2' }] }]
  const r3 = await collect(runtime.stream({ model: 'gemini-4-argon', sessionId: sid, tools, messages: m2 }))
  const call3 = r3.find((c) => c.type === 'block-end' && c.block.type === 'tool-call')?.block

  const m3 = [...m2, { id: 'a3', role: 'assistant', source: { kind: 'model', provider: 'antigravity-acp' }, content: [call3] }, { id: 'tr3', role: 'tool', toolCallId: call3.id, content: [{ type: 'text', text: 'R3' }] }]
  const rFinal = await collect(runtime.stream({ model: 'gemini-4-argon', sessionId: sid, tools, messages: m3 }))
  assert.equal(rFinal.at(-1)?.reason.kind, 'stop')
  assert.equal(textFromChunks(rFinal), 'Split part 1 Split part 2')
  assert.equal(conv.liveDirty, false)
  const cp = runtime.captureCheckpoint(sid, cleanAnchor(rFinal, 'a4'))
  assert.ok(cp)
  assert.equal(cp.wirePrefixKeys.length, 8)
  assert.equal(warnLogs.length, 0)

  const u2 = { id: 'u2', role: 'user', content: [{ type: 'text', text: 'after split continuation' }] }
  const rNext = await collect(
    runtime.stream({ model: 'gemini-4-argon', sessionId: sid, tools, messages: [...m3, makeOwnAssistant('a4', rFinal), u2] }),
  )
  assert.equal(rNext.at(-1)?.reason.kind, 'stop')
  assert.equal(conv.session?.sessionId, initialSid)
  assert.equal(seenPrompts.at(-1), 'after split continuation')
})

test('DP3 E2E: error mid-split-group stays fenced at prior closed boundary while error after closing call promotes all 3 calls', async (t) => {
  const tools = [
    { name: 't1', description: 'T1', parameters: { type: 'object' } },
    { name: 't2', description: 'T2', parameters: { type: 'object' } },
    { name: 't3', description: 'T3', parameters: { type: 'object' } },
  ]

  // Sub-case A: Group 1 (c0) closes, Group 2 (c1, c2, c3) errors on c2 -> verifiedToolSnapshot stays fenced at c0.
  {
    const c0 = { id: 'agy-e0', name: 't1', argumentsJson: '{"i":0}' }
    const c1 = { id: 'agy-e1', name: 't1', argumentsJson: '{"i":1}' }
    const c2 = { id: 'agy-e2', name: 't2', argumentsJson: '{"i":2}' }
    const c3 = { id: 'agy-e3', name: 't3', argumentsJson: '{"i":3}' }
    let c0Idx = -1
    const { runtime } = makeSplitProofRuntime(t, async (_promptNum, text, execId, h) => {
      h.insertUser(execId, text)
      h.insertPlanner(execId, { toolCalls: [c0] })
      c0Idx = await h.runTool(execId, c0)
      h.insertPlanner(execId, { toolCalls: [c1, c2, c3] })
      await h.runTool(execId, c1)
      await h.runTool(execId, c2)
      h.insertError503(execId)
      h.failActivePrompt503()
    })
    const sid = 'S-ERR-MID'
    const u1 = { id: 'u1', role: 'user', content: [{ type: 'text', text: 'err mid group' }] }
    const r0 = await collect(runtime.stream({ model: 'gemini-4-argon', sessionId: sid, tools, messages: [u1] }))
    const call0 = r0.find((c) => c.type === 'block-end' && c.block.type === 'tool-call')?.block
    const conv = runtime.conversations.get(sid)

    const m0 = [u1, { id: 'a0', role: 'assistant', source: { kind: 'model', provider: 'antigravity-acp' }, content: [call0] }, { id: 'tr0', role: 'tool', toolCallId: call0.id, content: [{ type: 'text', text: 'R0' }] }]
    const r1 = await collect(runtime.stream({ model: 'gemini-4-argon', sessionId: sid, tools, messages: m0 }))
    const call1 = r1.find((c) => c.type === 'block-end' && c.block.type === 'tool-call')?.block
    assert.equal(conv.verifiedToolSnapshot?.cursors?.lastStepIdx, c0Idx)

    const m1 = [...m0, { id: 'a1', role: 'assistant', source: { kind: 'model', provider: 'antigravity-acp' }, content: [call1] }, { id: 'tr1', role: 'tool', toolCallId: call1.id, content: [{ type: 'text', text: 'R1' }] }]
    const r2 = await collect(runtime.stream({ model: 'gemini-4-argon', sessionId: sid, tools, messages: m1 }))
    const call2 = r2.find((c) => c.type === 'block-end' && c.block.type === 'tool-call')?.block

    const m2 = [...m1, { id: 'a2', role: 'assistant', source: { kind: 'model', provider: 'antigravity-acp' }, content: [call2] }, { id: 'tr2', role: 'tool', toolCallId: call2.id, content: [{ type: 'text', text: 'R2' }] }]
    await assert.rejects(
      () => collect(runtime.stream({ model: 'gemini-4-argon', sessionId: sid, tools, messages: m2 })),
      (err) => err instanceof LlmError && err.kind === 'server_unavailable',
    )
    assert.equal(conv.verifiedToolSnapshot?.cursors?.lastStepIdx, c0Idx, 'mid-group error must stay fenced at prior closed boundary')
    assert.deepEqual(conv.verifiedToolSnapshot?.batchToolCallIds, [call0.id])
  }

  // Sub-case B: Error after closing call c3 promotes all 3 calls cleanly.
  {
    const c1 = { id: 'agy-ec1', name: 't1', argumentsJson: '{"i":1}' }
    const c2 = { id: 'agy-ec2', name: 't2', argumentsJson: '{"i":2}' }
    const c3 = { id: 'agy-ec3', name: 't3', argumentsJson: '{"i":3}' }
    let c3Idx = -1
    const { runtime } = makeSplitProofRuntime(t, async (_promptNum, text, execId, h) => {
      h.insertUser(execId, text)
      h.insertPlanner(execId, { toolCalls: [c1, c2, c3] })
      await h.runTool(execId, c1)
      await h.runTool(execId, c2)
      c3Idx = await h.runTool(execId, c3)
      h.insertError503(execId)
      h.failActivePrompt503()
    })
    const sid = 'S-ERR-AFTER-CLOSE'
    const u1 = { id: 'u1', role: 'user', content: [{ type: 'text', text: 'err after close' }] }
    const r1 = await collect(runtime.stream({ model: 'gemini-4-argon', sessionId: sid, tools, messages: [u1] }))
    const call1 = r1.find((c) => c.type === 'block-end' && c.block.type === 'tool-call')?.block
    const conv = runtime.conversations.get(sid)

    const m1 = [u1, { id: 'a1', role: 'assistant', source: { kind: 'model', provider: 'antigravity-acp' }, content: [call1] }, { id: 'tr1', role: 'tool', toolCallId: call1.id, content: [{ type: 'text', text: 'R1' }] }]
    const r2 = await collect(runtime.stream({ model: 'gemini-4-argon', sessionId: sid, tools, messages: m1 }))
    const call2 = r2.find((c) => c.type === 'block-end' && c.block.type === 'tool-call')?.block

    const m2 = [...m1, { id: 'a2', role: 'assistant', source: { kind: 'model', provider: 'antigravity-acp' }, content: [call2] }, { id: 'tr2', role: 'tool', toolCallId: call2.id, content: [{ type: 'text', text: 'R2' }] }]
    const r3 = await collect(runtime.stream({ model: 'gemini-4-argon', sessionId: sid, tools, messages: m2 }))
    const call3 = r3.find((c) => c.type === 'block-end' && c.block.type === 'tool-call')?.block

    const m3 = [...m2, { id: 'a3', role: 'assistant', source: { kind: 'model', provider: 'antigravity-acp' }, content: [call3] }, { id: 'tr3', role: 'tool', toolCallId: call3.id, content: [{ type: 'text', text: 'R3' }] }]
    await assert.rejects(
      () => collect(runtime.stream({ model: 'gemini-4-argon', sessionId: sid, tools, messages: m3 })),
      (err) => err instanceof LlmError && err.kind === 'server_unavailable',
    )
    assert.equal(conv.verifiedToolSnapshot?.cursors?.lastStepIdx, c3Idx)
    assert.equal(conv.verifiedToolSnapshot?.wirePrefixKeys?.length, 7)
    assert.deepEqual(conv.verifiedToolSnapshot?.batchToolCallIds, [call3.id])
  }
})

test('DP3 E2E: finalizeCompletedStream base DB or tools sidecar tamper fails closed, warns, sets liveDirty, and does not re-promote corrupted preSnapshot', async (t) => {
  const tools = [
    { name: 't1', description: 'T1', parameters: { type: 'object' } },
    { name: 't2', description: 'T2', parameters: { type: 'object' } },
  ]
  const c1 = { id: 'agy-bt1', name: 't1', argumentsJson: '{"i":1}' }
  const c2 = { id: 'agy-bt2', name: 't2', argumentsJson: '{"i":2}' }

  for (const mode of ['db_tamper', 'sidecar_tamper']) {
    const h = makeSplitProofRuntime(t, async (_promptNum, text, execId, srv) => {
      srv.insertUser(execId, text)
      srv.insertPlanner(execId, { toolCalls: [c1] })
      await srv.runTool(execId, c1)
      srv.insertPlanner(execId, { toolCalls: [c2] })
      await srv.runTool(execId, c2)
      srv.insertPlanner(execId, { response: 'TAMPER_CHECK_DONE' })
      srv.emitText('TAMPER_CHECK_DONE')
      srv.finishActivePrompt('end_turn')
    })
    const { runtime, home, warnLogs } = h

    const sid = `S-TAMPER-${mode}`
    const u1 = { id: 'u1', role: 'user', content: [{ type: 'text', text: 'two batches then tamper' }] }
    const r1 = await collect(runtime.stream({ model: 'gemini-4-argon', sessionId: sid, tools, messages: [u1] }))
    const call1 = r1.find((c) => c.type === 'block-end' && c.block.type === 'tool-call')?.block
    const conv = runtime.conversations.get(sid)
    const acpSid = conv.session.sessionId

    // Deliver c1 so B1 is proven and promoted to conv.verifiedToolSnapshot while c2 parks.
    const m1 = [u1, { id: 'a1', role: 'assistant', source: { kind: 'model', provider: 'antigravity-acp' }, content: [call1] }, { id: 'tr1', role: 'tool', toolCallId: call1.id, content: [{ type: 'text', text: 'R1' }] }]
    const r2 = await collect(runtime.stream({ model: 'gemini-4-argon', sessionId: sid, tools, messages: m1 }))
    const call2 = r2.find((c) => c.type === 'block-end' && c.block.type === 'tool-call')?.block
    assert.ok(conv.verifiedToolSnapshot, `${mode}: B1 must be promoted before tampering`)

    // Clear cached trajectoryState and tamper with the committed B1 base before delivering c2.
    conv.session.trajectoryState = undefined
    if (mode === 'db_tamper') {
      h.db.prepare('UPDATE steps SET step_payload = ? WHERE idx = 0').run(Buffer.from('tampered-user-payload'))
    } else {
      assert.equal(
        writeSessionToolsSidecar(home, acpSid, [{ name: 'tampered', description: 'T', inputSchema: { type: 'object' } }]),
        true,
      )
    }

    const m2 = [...m1, { id: 'a2', role: 'assistant', source: { kind: 'model', provider: 'antigravity-acp' }, content: [call2] }, { id: 'tr2', role: 'tool', toolCallId: call2.id, content: [{ type: 'text', text: 'R2' }] }]
    const rFinal = await collect(runtime.stream({ model: 'gemini-4-argon', sessionId: sid, tools, messages: m2 }))
    assert.equal(rFinal.at(-1)?.reason.kind, 'stop')
    assert.equal(conv.liveDirty, true, `${mode}: tampered base must set liveDirty`)
    assert.equal(conv.verifiedToolSnapshot, undefined, `${mode}: invalidated preSnapshot must NOT be re-promoted`)
    assert.equal(runtime.captureCheckpoint(sid, cleanAnchor(rFinal, 'a-tamper')), undefined)
    const expectedReason = mode === 'db_tamper' ? 'base_digest_mismatch' : 'tools_sidecar_mismatch'
    assert.ok(
      warnLogs.some((m) => m.includes('completed_stream: path=live_dirty') && m.includes(`reason=${expectedReason}`)),
      `${mode}: expected ${expectedReason} warn log, got: ${JSON.stringify(warnLogs)}`,
    )
  }
})

test('DP3 E2E: mutated tool result in SQLite emits host.log.warn with mismatch reason and fences checkpointing', async (t) => {
  const c1 = { id: 'agy-dur1', name: 't1', argumentsJson: '{"i":1}' }
  const { runtime, warnLogs } = makeSplitProofRuntime(t, async (_promptNum, text, execId, h) => {
    h.insertUser(execId, text)
    h.insertPlanner(execId, { toolCalls: [c1] })
    // Simulate unpatched toolTimestampTool prefixing "Duration: 12s\n" before SQLite persistence.
    await h.runTool(execId, c1, { overrideResultText: 'Duration: 12s\nREAL_OUT' })
    h.insertPlanner(execId, { response: 'DONE_WITH_DURATION_MUTATION' })
    h.emitText('DONE_WITH_DURATION_MUTATION')
    h.finishActivePrompt('end_turn')
  })

  const tools = [{ name: 't1', description: 'T1', parameters: { type: 'object' } }]
  const sid = 'S-BAD-RESULT-WARN'
  const u1 = { id: 'u1', role: 'user', content: [{ type: 'text', text: 'run slow tool' }] }
  const r1 = await collect(runtime.stream({ model: 'gemini-4-argon', sessionId: sid, tools, messages: [u1] }))
  const call1 = r1.find((c) => c.type === 'block-end' && c.block.type === 'tool-call')?.block
  const conv = runtime.conversations.get(sid)

  const m1 = [u1, { id: 'a1', role: 'assistant', source: { kind: 'model', provider: 'antigravity-acp' }, content: [call1] }, { id: 'tr1', role: 'tool', toolCallId: call1.id, content: [{ type: 'text', text: 'REAL_OUT' }] }]
  const rFinal = await collect(runtime.stream({ model: 'gemini-4-argon', sessionId: sid, tools, messages: m1 }))
  assert.equal(rFinal.at(-1)?.reason.kind, 'stop')
  assert.equal(conv.liveDirty, true)
  assert.equal(runtime.captureCheckpoint(sid, cleanAnchor(rFinal, 'a-bad')), undefined)
  assert.ok(
    warnLogs.some((m) => m.includes('completed_stream: path=live_dirty') && m.includes('reason=missing_or_mismatched_tool_step')),
    `expected live_dirty mismatch warn log, got: ${JSON.stringify(warnLogs)}`,
  )
})

test('delayed binary install persists binaryFingerprint and in-place upgrade invalidates observed catalog on non-forced warmup', async (t) => {
  const root = makeTempDir(t, 'pi-agy-fp-sync-')
  const makeMockSpawn = (getModels, onSpawn) => () => {
    onSpawn()
    const stdout = new PassThrough()
    const exited = Promise.withResolvers()
    const replies = {
      initialize: {
        protocolVersion: 1,
        agentInfo: { name: 'Antigravity ACP Server', version: '1.5.29' },
        agentCapabilities: { promptCapabilities: { image: true, audio: false } },
      },
      'session/new': {
        sessionId: `s-fp-${Math.random().toString(16).slice(2, 8)}`,
        configOptions: [
          { id: 'model', options: getModels() },
          { id: 'thought_level', options: [{ value: 'high' }] },
        ],
      },
      'session/set_config_option': {},
      'session/close': {},
    }
    return {
      stdout,
      exited: exited.promise,
      stderrTail: () => '',
      terminate: () => exited.resolve({ code: 0, signal: null }),
      stdin: new Writable({
        write(data, _encoding, done) {
          const req = JSON.parse(data)
          if (req.method === 'session/prompt') {
            stdout.write(
              `${JSON.stringify({
                jsonrpc: '2.0',
                method: 'session/update',
                params: {
                  sessionId: req.params.sessionId,
                  update: {
                    sessionUpdate: 'agent_message_chunk',
                    content: { type: 'text', text: 'ok' },
                  },
                },
              })}\n`,
            )
            stdout.write(
              `${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { stopReason: 'end_turn' } })}\n`,
            )
          } else {
            stdout.write(
              `${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: replies[req.method] ?? {} })}\n`,
            )
          }
          done()
        },
      }),
    }
  }

  // 1. Delayed install + direct stream() (without warmup) syncs fp in runPreflight() and persists binaryFingerprint.
  const bin1 = join(root, 'delayed-stream-bin')
  const home1 = join(root, 'home-stream')
  const rtStream = new AntigravityRuntime({
    config: { ...DEFAULT_CONFIG, command: bin1, home: home1, requireDoorstop: false },
    spawnAcp: makeMockSpawn(
      () => [{ value: 'gemini-4-argon', name: 'Gemini 4 Argon' }],
      () => {},
    ),
    runCommand: async () => ({ code: 0, stdout: '1.5.29', stderr: '' }),
    log: { info() {}, warn() {} },
    onModelsChanged() {},
  })
  addCleanup(t, () => rtStream.dispose())
  writeFileSync(bin1, 'v1')
  chmodSync(bin1, 0o755)
  const fpStream = binaryFingerprint(bin1)
  assert.ok(fpStream)
  const chunks = await collect(
    rtStream.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-DELAYED-FP',
      messages: [{ id: 'u1', role: 'user', content: [{ type: 'text', text: 'hi' }] }],
    }),
  )
  assert.equal(chunks.at(-1)?.reason.kind, 'stop')
  assert.equal(JSON.parse(readFileSync(join(home1, 'catalog.json'), 'utf8')).binaryFingerprint, fpStream)

  // 2. Delayed install + warmup(), then in-place binary upgrade -> non-forced warmup() invalidates observed and re-probes.
  const bin2 = join(root, 'upgraded-warmup-bin')
  const home2 = join(root, 'home-warmup')
  let advertised = [{ value: 'gemini-4-argon', name: 'Gemini 4 Argon' }]
  let spawnCount = 0
  const rtWarm = new AntigravityRuntime({
    config: { ...DEFAULT_CONFIG, command: bin2, home: home2, requireDoorstop: false },
    spawnAcp: makeMockSpawn(
      () => advertised,
      () => {
        spawnCount++
      },
    ),
    runCommand: async () => ({ code: 0, stdout: '1.5.29', stderr: '' }),
    log: { info() {}, warn() {} },
    onModelsChanged() {},
  })
  addCleanup(t, () => rtWarm.dispose())

  writeFileSync(bin2, 'v1')
  chmodSync(bin2, 0o755)
  const fp1 = binaryFingerprint(bin2)
  assert.ok(fp1)
  await rtWarm.warmup()
  assert.equal(spawnCount, 1)
  assert.equal(JSON.parse(readFileSync(join(home2, 'catalog.json'), 'utf8')).binaryFingerprint, fp1)

  // Upgrade binary in-place (size change guarantees distinct fingerprint).
  writeFileSync(bin2, 'v2-upgraded-binary')
  chmodSync(bin2, 0o755)
  const fp2 = binaryFingerprint(bin2)
  assert.ok(fp2 && fp2 !== fp1)
  advertised = [{ value: 'gemini-5-neon', name: 'Gemini 5 Neon' }]

  await rtWarm.warmup()
  assert.equal(spawnCount, 2, 'non-forced warmup must re-probe after in-place binary upgrade')
  assert.deepEqual(
    rtWarm.catalog.list().map((m) => m.id),
    ['gemini-5-neon'],
  )
  assert.equal(JSON.parse(readFileSync(join(home2, 'catalog.json'), 'utf8')).binaryFingerprint, fp2)

  // Subsequent non-forced warmup with unchanged binary skips spawning.
  await rtWarm.warmup()
  assert.equal(spawnCount, 2)
})

test('DP1: interleaved text -> reasoning -> text assistant v2 checkpoint round-trips live and across cold-restart fork', async (t) => {
  const logFile = join(makeTempDir(t, 'pi-agy-interleaved-'), 'prompts.jsonl')
  const { runtime, home } = makeRuntime(t, { env: { FAKE_AGY_LOG: logFile } })
  const u1 = {
    id: 'u1',
    role: 'user',
    content: [{ type: 'text', text: 'SAY Part A \nTHOUGHT middle thought\nSAY Part B ' }],
  }
  const chunks1 = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-INTERLEAVED',
      system: 'Sys.',
      messages: [u1],
    }),
  )
  assert.equal(chunks1.at(-1)?.reason.kind, 'stop')
  const blocks1 = chunks1.filter((c) => c.type === 'block-end').map((c) => c.block)
  // fake-agy emits an opening thought before script directives, yielding reasoning -> text -> reasoning -> text.
  assert.deepEqual(
    blocks1.map((b) => b.type),
    ['reasoning', 'text', 'reasoning', 'text'],
  )
  const interleavedBlocks = blocks1.slice(1)
  assert.deepEqual(
    interleavedBlocks.map((b) => b.type),
    ['text', 'reasoning', 'text'],
  )

  const a1 = {
    id: 'a1',
    role: 'assistant',
    source: { kind: 'model', provider: 'antigravity-acp', model: 'gemini-4-argon' },
    content: interleavedBlocks,
  }
  const cp1 = captureAnchoredCheckpoint(runtime, 'S-INTERLEAVED', 'a1', a1)
  assert.ok(cp1)
  assert.equal(cp1.version, 2)
  assert.equal(cp1.wirePrefixKeys.length, 2)
  const sid1 = cp1.acpSessionId

  // Live follow-up with interleaved text -> reasoning -> text reuses sid1 without replay.
  const u2 = { id: 'u2', role: 'user', content: [{ type: 'text', text: 'follow-up live' }] }
  const chunks2 = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-INTERLEAVED',
      system: 'Sys.',
      messages: [u1, a1, u2],
    }),
  )
  assert.equal(chunks2.at(-1)?.reason.kind, 'stop')
  const entriesLive = readJsonlLog(logFile)
  assert.equal(entriesLive.at(-1).session, sid1)
  assert.equal(entriesLive.at(-1).text, 'follow-up live')
  assert.equal(entriesLive.at(-1).text.includes('<conversation_history>'), false)

  // Cold restart forks v2 checkpoint cleanly when reasoning is preserved or reformatted,
  // and fails closed to replay when either text block changes.
  await runtime.dispose()
  const coldLog = join(makeTempDir(t, 'pi-agy-interleaved-cold-'), 'prompts.jsonl')
  const { runtime: coldRt } = makeRuntime(t, {
    home,
    autoDispose: true,
    env: { FAKE_AGY_LOG: coldLog },
  })
  stageCheckpoint(coldRt, 'S-INTERLEAVED', cp1)

  const a1ReformattedReasoning = {
    ...a1,
    content: [
      interleavedBlocks[0],
      { type: 'reasoning', text: 'reformatted middle thought' },
      interleavedBlocks[2],
    ],
  }
  const chunksCold = await collect(
    coldRt.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-INTERLEAVED',
      system: 'Sys.',
      messages: [u1, a1ReformattedReasoning, { id: 'u3', role: 'user', content: [{ type: 'text', text: 'cold fork turn' }] }],
    }),
  )
  assert.equal(chunksCold.at(-1)?.reason.kind, 'stop')
  const coldEntries = readJsonlLog(coldLog)
  assert.equal(coldEntries.at(-1).text, 'cold fork turn')
  assert.equal(coldEntries.at(-1).text.includes('<conversation_history>'), false)

  const a1MutatedText = {
    ...a1,
    content: [
      interleavedBlocks[0],
      interleavedBlocks[1],
      { type: 'text', text: `${interleavedBlocks[2].text} MUTATED` },
    ],
  }
  const chunksMutated = await collect(
    coldRt.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-INTERLEAVED',
      system: 'Sys.',
      messages: [u1, a1MutatedText, { id: 'u4', role: 'user', content: [{ type: 'text', text: 'after mutation' }] }],
    }),
  )
  assert.equal(chunksMutated.at(-1)?.reason.kind, 'stop')
  const mutatedEntries = readJsonlLog(coldLog)
  assert.equal(mutatedEntries.at(-1).text.includes('<conversation_history>'), true)
  assert.equal(mutatedEntries.at(-1).text.includes('MUTATED'), true)
})

test('DP2: session metadata updates stay non-fatal outside turns, mid-config isolation replans, and abort/epoch take precedence', async (t) => {
  // 1. Non-config session metadata updates outside an active turn do not isolate or trigger rebuild;
  //    turn-scoped updates outside an active turn still isolate.
  {
    const logFile = join(makeTempDir(t, 'pi-agy-dp2-meta-'), 'prompts.jsonl')
    const { runtime } = makeRuntime(t, { env: { FAKE_AGY_LOG: logFile } })
    const u1 = { id: 'u1', role: 'user', content: [{ type: 'text', text: 'turn 1' }] }
    const c1 = await collect(
      runtime.stream({ model: 'gemini-4-argon', sessionId: 'S-DP2-META', system: 'Sys.', messages: [u1] }),
    )
    const a1 = makeOwnAssistant('a1', c1)
    const conv = runtime.conversations.get('S-DP2-META')
    const sid1 = conv.session.sessionId
    const proc1 = conv.session.process

    for (const update of [
      { sessionUpdate: 'available_commands_update', availableCommands: [{ name: 'plan', description: 'Plan' }] },
      { sessionUpdate: 'usage_update', usage: { inputTokens: 10, outputTokens: 5 } },
      { sessionUpdate: 'session_info_update', title: 'Renamed session' },
      { sessionUpdate: 'current_mode_update', currentModeId: 'code' },
    ]) {
      proc1.onNotification('session/update', { sessionId: sid1, update })
    }
    assert.equal(conv.needsRebuild, false)
    assert.equal(runtime.isolatedSids.has(sid1), false)
    assert.equal(conv.session?.sessionId, sid1)

    const c2 = await collect(
      runtime.stream({
        model: 'gemini-4-argon',
        sessionId: 'S-DP2-META',
        system: 'Sys.',
        messages: [u1, a1, { id: 'u2', role: 'user', content: [{ type: 'text', text: 'turn 2 live' }] }],
      }),
    )
    assert.equal(c2.at(-1)?.reason.kind, 'stop')
    const entries = readJsonlLog(logFile)
    assert.equal(entries.length, 2)
    assert.equal(entries[1].session, sid1)
    assert.equal(entries[1].text.includes('<conversation_history>'), false)

    // Turn-scoped update outside an active turn isolates and marks needsRebuild.
    proc1.onNotification('session/update', {
      sessionId: sid1,
      update: { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'STRAY' } },
    })
    assert.equal(conv.needsRebuild, true)
    assert.equal(runtime.isolatedSids.has(sid1), true)
  }

  // 2. Pre-dispatch isolation during selectModelAndEffort skips dead thought_level write
  //    and recovers via replan (both on resolved write and on rejected write that would otherwise map to INVALID_REQUEST).
  for (const rejectAfterIsolation of [false, true]) {
    const logFile = join(makeTempDir(t, `pi-agy-dp2-pre-${rejectAfterIsolation}-`), 'prompts.jsonl')
    const { runtime } = makeRuntime(t, { env: { FAKE_AGY_LOG: logFile } })
    const sid = `S-DP2-PRE-${rejectAfterIsolation}`
    const u1 = { id: 'u1', role: 'user', content: [{ type: 'text', text: 'turn 1' }] }
    const c1 = await collect(
      runtime.stream({
        model: 'gemini-4-argon',
        reasoningEffort: 'low',
        sessionId: sid,
        system: 'Sys.',
        messages: [u1],
      }),
    )
    const a1 = makeOwnAssistant('a1', c1)
    const cp1 = captureAnchoredCheckpoint(runtime, sid, 'a1', a1)
    assert.ok(cp1)
    stageCheckpoint(runtime, sid, cp1)
    const conv = runtime.conversations.get(sid)
    const sid1 = conv.session.sessionId
    const proc1 = conv.session.process

    const origSetConfig = AcpProcess.prototype.setConfigOption
    const configCalls = []
    let injected = false
    const hook = t.mock.method(AcpProcess.prototype, 'setConfigOption', async function (targetSid, cfgId, val, onOptions) {
      configCalls.push({ sid: targetSid, cfgId, val })
      if (!injected && targetSid === sid1 && cfgId === 'model') {
        injected = true
        proc1.onNotification('session/update', {
          sessionId: sid1,
          update: { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'ISOLATE_MID_CONFIG' } },
        })
        if (rejectAfterIsolation) {
          throw new JsonRpcRemoteError('session/set_config_option', {
            code: -32602,
            message: 'Invalid params after isolation',
          })
        }
      }
      return origSetConfig.call(this, targetSid, cfgId, val, onOptions)
    })
    try {
      const c2 = await collect(
        runtime.stream({
          model: 'gemini-4-neon',
          reasoningEffort: 'high',
          sessionId: sid,
          system: 'Sys.',
          messages: [u1, a1, { id: 'u2', role: 'user', content: [{ type: 'text', text: 'turn 2 replan' }] }],
        }),
      )
      assert.equal(c2.at(-1)?.reason.kind, 'stop')
      assert.equal(
        configCalls.some((c) => c.sid === sid1 && c.cfgId === 'thought_level'),
        false,
        'must short-circuit thought_level write after sid1 becomes non-dispatchable',
      )
      const entries = readJsonlLog(logFile)
      assert.notEqual(entries.at(-1).session, sid1)
      assert.equal(entries.at(-1).text.includes('<conversation_history>'), false)
    } finally {
      hook.mock.restore()
    }
  }

  // 3. AbortSignal and epoch change take precedence over stale_session/isolation replan during selectModelAndEffort.
  for (const mode of ['abort', 'epoch']) {
    const { runtime } = makeRuntime(t)
    const sid = `S-DP2-PREC-${mode}`
    const u1 = { id: 'u1', role: 'user', content: [{ type: 'text', text: 'turn 1' }] }
    const c1 = await collect(
      runtime.stream({ model: 'gemini-4-argon', sessionId: sid, system: 'Sys.', messages: [u1] }),
    )
    const a1 = makeOwnAssistant('a1', c1)
    const cp1 = captureAnchoredCheckpoint(runtime, sid, 'a1', a1)
    assert.ok(cp1)
    stageCheckpoint(runtime, sid, cp1)
    const conv = runtime.conversations.get(sid)
    const sid1 = conv.session.sessionId
    const proc1 = conv.session.process
    const ac = new AbortController()

    const origSetConfig = AcpProcess.prototype.setConfigOption
    const hook = t.mock.method(AcpProcess.prototype, 'setConfigOption', async function (targetSid, cfgId, val, onOptions) {
      if (targetSid === sid1 && cfgId === 'model') {
        proc1.onNotification('session/update', {
          sessionId: sid1,
          update: { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'ISOLATE_ON_ABORT' } },
        })
        if (mode === 'abort') {
          ac.abort()
        } else {
          runtime.syncBranchState(sid, {
            sessionId: sid,
            leafId: 'switched-branch-leaf',
            branchEntryIds: ['switched-branch-leaf'],
            committedToolCallIds: new Set(),
            completedToolCallIds: new Set(),
            pendingToolCallIds: new Set(),
            projectedToolCallIds: new Set(),
            projectedToolResultIds: new Set(),
            candidates: [],
            recoveryRefs: [],
          })
        }
        throw new JsonRpcRemoteError('session/set_config_option', {
          code: -32002,
          message: 'Session not found',
        })
      }
      return origSetConfig.call(this, targetSid, cfgId, val, onOptions)
    })
    const promptSpy = t.mock.method(AcpProcess.prototype, 'prompt')
    try {
      const runTurn2 = () =>
        collect(
          runtime.stream({
            model: 'gemini-4-neon',
            sessionId: sid,
            system: 'Sys.',
            signal: ac.signal,
            messages: [u1, a1, { id: 'u2', role: 'user', content: [{ type: 'text', text: 'must abort' }] }],
          }),
        )
      if (mode === 'abort') {
        const res = await runTurn2()
        assert.equal(res.at(-1)?.type, 'finish')
        assert.equal(res.at(-1)?.reason.kind, 'aborted')
        assert.equal(res.at(-1)?.reason.failure?.code, 'ABORTED')
      } else {
        await assert.rejects(runTurn2, (err) => err instanceof LlmError && err.code === 'ABORTED')
      }
      assert.equal(promptSpy.mock.callCount(), 0, `${mode}: must not replan or dispatch prompt`)
      assert.equal(runtime.isolatedSids.has(sid1), true, `${mode}: must isolate uncertain sid before aborting`)
    } finally {
      hook.mock.restore()
      promptSpy.mock.restore()
    }
  }
})

test('DP1: idle-swept clean capture writes .tools.json without live session and keeps unanchored lastCleanSnapshot out of checkpointedAcpIds', async (t) => {
  let now = 1_000
  const { runtime, home } = makeRuntime(t, {
    config: { idleSessionTtlMs: 1_000 },
    monotonicNow: () => now,
  })
  const tools = [
    {
      name: 'lookup_doc',
      description: 'Look up a document',
      parameters: { type: 'object', properties: { id: { type: 'string' } } },
    },
  ]
  const u1 = { id: 'u1', role: 'user', content: [{ type: 'text', text: 'idle clean turn' }] }
  const chunks1 = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-IDLE-TOOLS',
      system: 'Sys.',
      tools,
      messages: [u1],
    }),
  )
  const a1 = makeOwnAssistant('a1', chunks1)
  const conv = runtime.conversations.get('S-IDLE-TOOLS')
  const sid1 = conv.lastCleanSnapshot.acpSessionId
  const dbPath = join(home, 'agy', 'conversations', `${sid1}.db`)
  const toolsPath = join(home, 'agy', 'conversations', `${sid1}.tools.json`)

  // Before idle sweep and before capture: unanchored lastCleanSnapshot is not in checkpointedAcpIds and sidecar is not written yet.
  assert.equal(conv.lastCleanCheckpoint, undefined)
  assert.equal(runtime.checkpointedAcpIds.has(sid1), false)
  assert.equal(existsSync(dbPath), true)
  assert.equal(existsSync(toolsPath), false)

  // Real idle sweep clears live conv.session while preserving lastCleanSnapshot and DB.
  now += 2_000
  await runtime.sweep()
  assert.equal(conv.session, undefined)
  assert.equal(conv.snapshot, undefined)
  assert.equal(conv.lastCleanSnapshot?.acpSessionId, sid1)
  assert.equal(runtime.checkpointedAcpIds.has(sid1), false)
  assert.equal(existsSync(dbPath), true)
  assert.equal(existsSync(toolsPath), false)

  // Capturing after sweep writes .tools.json from lastCleanSnapshot.advertisedTools without pinning until confirmed.
  const cp1 = runtime.captureCheckpoint('S-IDLE-TOOLS', cleanAnchor(chunks1, 'a1'))
  assert.ok(cp1)
  assert.equal(cp1.version, 2)
  assert.equal(cp1.acpSessionId, sid1)
  assert.equal(existsSync(toolsPath), true)
  assert.deepEqual(readSessionToolsSidecar(home, sid1), toBridgeTools(tools))
  assert.equal(runtime.checkpointedAcpIds.has(sid1), false)

  runtime.confirmCheckpointPublished('S-IDLE-TOOLS', cp1)
  assert.equal(conv.lastCleanCheckpoint, cp1)
  assert.equal(runtime.checkpointedAcpIds.has(sid1), true)

  // Unanchored conversation never leaks into checkpointedAcpIds and its DB is cleaned on resetConversation.
  await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-UNANCHORED-CLEAN',
      system: 'Sys.',
      tools,
      messages: [{ id: 'u-un', role: 'user', content: [{ type: 'text', text: 'never captured' }] }],
    }),
  )
  const unanchoredSid = runtime.conversations.get('S-UNANCHORED-CLEAN').lastCleanSnapshot.acpSessionId
  assert.equal(runtime.checkpointedAcpIds.has(unanchoredSid), false)
  await runtime.resetConversation('S-UNANCHORED-CLEAN')
  assert.equal(existsSync(join(home, 'agy', 'conversations', `${unanchoredSid}.db`)), false)

  // Cold restart with cp1 forks sid1 using the newly written .tools.json sidecar with zero replay.
  await runtime.dispose()
  const coldLog = join(makeTempDir(t, 'pi-agy-idle-cold-'), 'prompts.jsonl')
  const { runtime: coldRt } = makeRuntime(t, {
    home,
    autoDispose: true,
    env: { FAKE_AGY_LOG: coldLog },
  })
  stageCheckpoint(coldRt, 'S-IDLE-TOOLS', cp1)
  const chunks2 = await collect(
    coldRt.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-IDLE-TOOLS',
      system: 'Sys.',
      tools,
      messages: [u1, a1, { id: 'u2', role: 'user', content: [{ type: 'text', text: 'after cold fork' }] }],
    }),
  )
  assert.equal(chunks2.at(-1)?.reason.kind, 'stop')
  const entries = readJsonlLog(coldLog)
  assert.equal(entries.at(-1).text, 'after cold fork')
  assert.equal(entries.at(-1).text.includes('<conversation_history>'), false)
})

test('idle sweep preserves poisonedSignature and needsRebuild on session-less isolated conversations, blocking captureCheckpoint and preventing re-forking poisoned lineage', async (t) => {
  const logFile = join(makeTempDir(t, 'pi-agy-poison-sweep-'), 'prompts.jsonl')
  let now = 1_000
  const { runtime } = makeRuntime(t, {
    config: { idleSessionTtlMs: 1_000 },
    env: { FAKE_AGY_LOG: logFile },
    monotonicNow: () => now,
  })
  const readLog = () => readJsonlLog(logFile)

  // 1. Keep another live session active so the ACP process stays alive across sweeps.
  const keepU1 = { id: 'ku1', role: 'user', content: [{ type: 'text', text: 'keepalive 1' }] }
  const keepChunks1 = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-KEEPALIVE',
      system: 'Sys.',
      messages: [keepU1],
    }),
  )
  const keepA1 = makeOwnAssistant('ka1', keepChunks1)

  // 2. Establish a clean parent checkpoint (cp1) + later clean snapshot on non-poisoned parent SID.
  const u1 = { id: 'u1', role: 'user', content: [{ type: 'text', text: 'turn 1' }] }
  const chunks1 = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-POISON-SWEEP',
      system: 'Sys.',
      messages: [u1],
    }),
  )
  const a1 = makeOwnAssistant('a1', chunks1)
  const conv = runtime.conversations.get('S-POISON-SWEEP')
  const parentSid = conv.session.sessionId
  const cp1 = captureAnchoredCheckpoint(runtime, 'S-POISON-SWEEP', 'a1', a1)
  assert.ok(cp1)
  assert.equal(cp1.acpSessionId, parentSid)

  const uExtra = { id: 'u-extra', role: 'user', content: [{ type: 'text', text: 'extra turn' }] }
  const extraChunks = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-POISON-SWEEP',
      system: 'Sys.',
      messages: [u1, a1, uExtra],
    }),
  )
  assert.equal(conv.session.sessionId, parentSid)
  assert.equal(conv.lastCleanSnapshot?.acpSessionId, parentSid)

  // 3. Rewind onto cp1 (forking protected parentSid -> forkedSid) and fail with INVALID_THINKING_SIGNATURE.
  const forkSpy = t.mock.method(AcpProcess.prototype, 'forkSession')
  try {
    await assert.rejects(
      () =>
        collect(
          runtime.stream({
            model: 'gemini-4-argon',
            sessionId: 'S-POISON-SWEEP',
            system: 'Sys.',
            messages: [
              u1,
              a1,
              {
                id: 'u-poison',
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
    assert.equal(forkSpy.mock.callCount(), 1, 'turn 3 must fork protected parentSid before hitting INVALID_THINKING_SIGNATURE')
  } finally {
    forkSpy.mock.restore()
  }

  assert.equal(conv.session, undefined, 'INVALID_THINKING_SIGNATURE must isolate and clear live session')
  assert.equal(conv.poisonedSignature, true)
  assert.equal(conv.needsRebuild, true)
  assert.equal(conv.lastCleanCheckpoint?.acpSessionId, parentSid)
  assert.equal(conv.lastCleanSnapshot?.acpSessionId, parentSid)
  assert.equal(runtime.poisonedSids.has(parentSid), false, 'only the forked child SID was poisoned; parent SID stays unpoisoned')

  // 4. Run idle sweeps past idleSessionTtlMs while S-KEEPALIVE keeps the ACP process alive.
  now += 600
  await runtime.sweep()
  const keepU2 = { id: 'ku2', role: 'user', content: [{ type: 'text', text: 'keepalive 2' }] }
  const keepChunks2 = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-KEEPALIVE',
      system: 'Sys.',
      messages: [keepU1, keepA1, keepU2],
    }),
  )
  const keepA2 = makeOwnAssistant('ka2', keepChunks2)
  now += 600
  await runtime.sweep()
  await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-KEEPALIVE',
      system: 'Sys.',
      messages: [keepU1, keepA1, keepU2, keepA2, { id: 'ku3', role: 'user', content: [{ type: 'text', text: 'keepalive 3' }] }],
    }),
  )
  now += 600
  await runtime.sweep()

  assert.ok(runtime.conversations.get('S-KEEPALIVE')?.session, 'keepalive session must keep process alive across sweeps')
  assert.equal(conv.session, undefined)
  assert.equal(conv.poisonedSignature, true, 'idle sweep must preserve poisonedSignature on session-less conversation')
  assert.equal(conv.needsRebuild, true, 'idle sweep must preserve needsRebuild on session-less conversation')
  assert.equal(
    runtime.captureCheckpoint('S-POISON-SWEEP', cleanAnchor(extraChunks, 'a-extra')),
    undefined,
    'captureCheckpoint must remain blocked while poisonedSignature is set',
  )

  // 5. Next turn must open a fresh session/new with full replay rather than re-forking parentSid.
  const nextForkSpy = t.mock.method(AcpProcess.prototype, 'forkSession')
  const nextNewSpy = t.mock.method(AcpProcess.prototype, 'newSession')
  try {
    const afterChunks = await collect(
      runtime.stream({
        model: 'gemini-4-argon',
        sessionId: 'S-POISON-SWEEP',
        system: 'Sys.',
        messages: [
          u1,
          a1,
          { id: 'u-after', role: 'user', content: [{ type: 'text', text: 'after poison sweep' }] },
        ],
      }),
    )
    assert.equal(afterChunks.at(-1)?.reason.kind, 'stop')
    assert.equal(nextForkSpy.mock.callCount(), 0, 'next turn must not re-fork poisoned lineage')
    assert.equal(nextNewSpy.mock.callCount(), 1, 'next turn must open a fresh session/new')
    const lastPrompt = readLog().at(-1)
    assert.notEqual(lastPrompt.session, parentSid)
    assert.equal(lastPrompt.text.includes('<conversation_history>'), true, 'fresh session/new must replay conversation history')
  } finally {
    nextForkSpy.mock.restore()
    nextNewSpy.mock.restore()
  }
})

test('DP1: native eager MCP dual-insurance flags emitted on session/new, session/resume, and session/fork, omitted on toolless ephemeral & warmup, and REQUIRED_DOORSTOP_MODS retains no-lazy-mcp.json', async (t) => {
  assert.equal(
    REQUIRED_DOORSTOP_MODS.includes('no-lazy-mcp.json'),
    true,
    'REQUIRED_DOORSTOP_MODS must retain no-lazy-mcp.json fallback',
  )

  let now = 1_000
  const { runtime } = makeRuntime(t, {
    config: { idleSessionTtlMs: 1_000 },
    monotonicNow: () => now,
  })
  const newCalls = []
  const resumeCalls = []
  const forkCalls = []

  const origNew = AcpProcess.prototype.newSession
  const origResume = AcpProcess.prototype.resumeSession
  const origFork = AcpProcess.prototype.forkSession
  const newSpy = t.mock.method(AcpProcess.prototype, 'newSession', function (params, listener, timeoutMs) {
    newCalls.push(params)
    return origNew.call(this, params, listener, timeoutMs)
  })
  const resumeSpy = t.mock.method(AcpProcess.prototype, 'resumeSession', function (params, listener, timeoutMs) {
    resumeCalls.push(params)
    return origResume.call(this, params, listener, timeoutMs)
  })
  const forkSpy = t.mock.method(AcpProcess.prototype, 'forkSession', function (params, listener, timeoutMs) {
    forkCalls.push(params)
    return origFork.call(this, params, listener, timeoutMs)
  })

  try {
    const assertEagerFlags = (params, label) => {
      assert.equal(params.mcpServers.length, 1, `${label}: expected 1 MCP server`)
      assert.equal(params.mcpServers[0].name, MCP_SERVER_NAME, `${label}: server name`)
      assert.deepEqual(
        params.mcpServers[0]._meta,
        { antigravity: { forceAllToolsEager: true } },
        `${label}: forceAllToolsEager`,
      )
      assert.deepEqual(
        params._meta?.antigravity?.eagerMcpServers,
        [MCP_SERVER_NAME],
        `${label}: eagerMcpServers`,
      )
      assert.ok(
        typeof params._meta?.antigravity?.systemPrompt?.append === 'string' &&
          params._meta.antigravity.systemPrompt.append.length > 0,
        `${label}: systemPrompt.append`,
      )
    }

    // 1. Warmup sends mcpServers: [] with no _meta.
    await runtime.warmup()
    assert.equal(newCalls.length, 1)
    assert.deepEqual(newCalls[0].mcpServers, [])
    assert.equal(newCalls[0]._meta, undefined)

    // 2. Toolless ephemeral without system sends mcpServers: [] and omits _meta; with system omits eagerMcpServers.
    await collect(
      runtime.stream({
        model: 'gemini-4-argon',
        ephemeral: true,
        tools: [],
        messages: [{ id: 'eu1', role: 'user', content: [{ type: 'text', text: 'SAY ephem-bare' }] }],
      }),
    )
    assert.equal(newCalls.length, 2)
    assert.deepEqual(newCalls[1].mcpServers, [])
    assert.equal(newCalls[1]._meta, undefined)

    await collect(
      runtime.stream({
        model: 'gemini-4-argon',
        ephemeral: true,
        system: 'Ephemeral sys.',
        tools: [],
        messages: [{ id: 'eu2', role: 'user', content: [{ type: 'text', text: 'SAY ephem-sys' }] }],
      }),
    )
    assert.equal(newCalls.length, 3)
    assert.deepEqual(newCalls[2].mcpServers, [])
    assert.equal(newCalls[2]._meta?.antigravity?.eagerMcpServers, undefined)
    assert.equal(newCalls[2]._meta?.antigravity?.systemPrompt?.append, 'Ephemeral sys.')

    // 3. Normal session/new emits eager dual-insurance flags.
    const tools = [
      {
        name: 'echo',
        description: 'Echo text',
        parameters: { type: 'object', properties: { text: { type: 'string' } } },
      },
    ]
    const u1 = { id: 'u1', role: 'user', content: [{ type: 'text', text: 'SAY turn1' }] }
    const chunks1 = await collect(
      runtime.stream({
        model: 'gemini-4-argon',
        sessionId: 'S-DP1',
        system: 'Sys.',
        tools,
        messages: [u1],
      }),
    )
    assert.equal(newCalls.length, 4)
    assertEagerFlags(newCalls[3], 'session/new')

    const a1 = makeOwnAssistant('a1', chunks1)
    const cp1 = captureAnchoredCheckpoint(runtime, 'S-DP1', 'a1', a1)
    assert.ok(cp1)

    // 4. Idle sweep -> session/resume emits eager dual-insurance flags.
    now += 2_000
    await runtime.sweep()
    await collect(
      runtime.stream({
        model: 'gemini-4-argon',
        sessionId: 'S-DP1',
        system: 'Sys.',
        tools,
        messages: [u1, a1, { id: 'u2', role: 'user', content: [{ type: 'text', text: 'SAY turn2' }] }],
      }),
    )
    assert.equal(resumeCalls.length, 1)
    assertEagerFlags(resumeCalls[0], 'idle session/resume')

    // 5. Checkpoint revert -> session/fork + truncate -> post-truncate session/resume both emit eager flags.
    await runtime.resetConversation('S-DP1', { preserveArtifacts: true })
    stageCheckpoint(runtime, 'S-DP1', cp1)
    await collect(
      runtime.stream({
        model: 'gemini-4-argon',
        sessionId: 'S-DP1',
        system: 'Sys.',
        tools,
        messages: [
          u1,
          a1,
          { id: 'u2b', role: 'user', content: [{ type: 'text', text: 'SAY branch2' }] },
        ],
      }),
    )
    assert.equal(forkCalls.length, 1)
    assertEagerFlags(forkCalls[0], 'session/fork')
    assert.equal(resumeCalls.length, 2)
    assertEagerFlags(resumeCalls[1], 'post-truncate session/resume')
  } finally {
    newSpy.mock.restore()
    resumeSpy.mock.restore()
    forkSpy.mock.restore()
  }
})

test('DP2: minimal onPermission trust boundary (active-turn allow_once incl. mcp__github__list_issues, inactive reject_once, cross-session/cross-tenant/disposed/toolless cancelled, malformed options)', async (t) => {
  let now = 1_000
  const { runtime } = makeRuntime(t, {
    config: { idleSessionTtlMs: 1_000 },
    monotonicNow: () => now,
  })
  const listeners = []
  const resumedListeners = []
  const observedPermissions = []
  let activeChecks = null
  const stdOptions = [
    { optionId: 'allow-once', name: 'Allow once', kind: 'allow_once' },
    { optionId: 'reject-once', name: 'Reject', kind: 'reject_once' },
  ]
  const wrapListener = (params, listener) => ({
    ...listener,
    onPermission: (request) => {
      const outcome = listener.onPermission(request)
      observedPermissions.push({
        sessionId: request.sessionId,
        hasMcp: params.mcpServers.length > 0,
        outcome,
      })
      if (activeChecks === null && params.mcpServers.length > 0 && outcome?.outcome === 'selected') {
        activeChecks = {
          crossSession: listener.onPermission({ sessionId: 'other-session', options: stdOptions }),
          malformedOnly: listener.onPermission({
            sessionId: request.sessionId,
            options: [
              null,
              'bad',
              42,
              { kind: 'allow_once', optionId: '' },
              { kind: 'allow_once', optionId: 123 },
              { kind: 'allow_always', optionId: 'allow-always' },
            ],
          }),
          nonArray: listener.onPermission({ sessionId: request.sessionId, options: 'bad' }),
          mixedValid: listener.onPermission({
            sessionId: request.sessionId,
            options: [null, { kind: 'allow_once', optionId: '' }, { kind: 'allow_once', optionId: 'allow-valid' }],
          }),
        }
      }
      return outcome
    },
  })
  const origNew = AcpProcess.prototype.newSession
  const newSpy = t.mock.method(AcpProcess.prototype, 'newSession', async function (params, listener, timeoutMs) {
    const res = await origNew.call(this, params, wrapListener(params, listener), timeoutMs)
    listeners.push({ sessionId: res.sessionId, listener, hasMcp: params.mcpServers.length > 0 })
    return res
  })
  const origResume = AcpProcess.prototype.resumeSession
  const resumeSpy = t.mock.method(AcpProcess.prototype, 'resumeSession', async function (params, listener, timeoutMs) {
    const res = await origResume.call(this, params, wrapListener(params, listener), timeoutMs)
    resumedListeners.push({ sessionId: res.sessionId, listener, hasMcp: params.mcpServers.length > 0 })
    return res
  })

  try {
    // 1. Active turn allow_once (including mcp__github__list_issues) + cross-session/malformed checks while active.
    const tools = [
      {
        name: 'mcp__github__list_issues',
        description: 'List GitHub issues',
        parameters: { type: 'object', properties: { repo: { type: 'string' } } },
      },
    ]
    const u1 = {
      id: 'u1',
      role: 'user',
      content: [{ type: 'text', text: 'CALL mcp__github__list_issues {"repo":"o/r"}' }],
    }
    const parkChunks = await collect(
      runtime.stream({
        model: 'gemini-4-argon',
        sessionId: 'S-DP2',
        system: 'Sys.',
        tools,
        messages: [u1],
      }),
    )
    const tc = parkChunks.find((c) => c.type === 'block-end' && c.block.type === 'tool-call')?.block
    assert.ok(tc, 'expected mcp__github__list_issues tool-call chunk')
    assert.equal(tc.name, 'mcp__github__list_issues')
    assert.deepEqual(JSON.parse(tc.arguments), { repo: 'o/r' })
    assert.equal(observedPermissions.length, 1)
    assert.deepEqual(observedPermissions[0].outcome, { outcome: 'selected', optionId: 'allow-once' })
    assert.ok(activeChecks)
    assert.deepEqual(activeChecks.crossSession, { outcome: 'cancelled' })
    assert.deepEqual(activeChecks.malformedOnly, { outcome: 'cancelled' })
    assert.deepEqual(activeChecks.nonArray, { outcome: 'cancelled' })
    assert.deepEqual(activeChecks.mixedValid, { outcome: 'selected', optionId: 'allow-valid' })

    // Complete parked turn cleanly with raw <harness_tool_update> payload.
    const rawToolPayload = '<harness_tool_update>raw-tool-result</harness_tool_update>'
    const a1Park = { id: 'a1', role: 'assistant', source: { kind: 'model', provider: 'antigravity-acp' }, content: [tc] }
    const tr1 = { id: 'tr1', role: 'tool', toolCallId: tc.id, content: [{ type: 'text', text: rawToolPayload }] }
    const doneChunks = await collect(
      runtime.stream({
        model: 'gemini-4-argon',
        sessionId: 'S-DP2',
        system: 'Sys.',
        tools,
        messages: [u1, a1Park, tr1],
      }),
    )
    assert.ok(textFromChunks(doneChunks).includes(`RESULT(mcp__github__list_issues)=${rawToolPayload}`))

    // 2. Inactive turn on matching session returns reject_once; malformed reject_once returns cancelled.
    const entry1 = listeners.find((l) => l.hasMcp)
    assert.deepEqual(
      entry1.listener.onPermission({ sessionId: entry1.sessionId, options: stdOptions }),
      { outcome: 'selected', optionId: 'reject-once' },
    )
    assert.deepEqual(
      entry1.listener.onPermission({
        sessionId: entry1.sessionId,
        options: [null, { kind: 'reject_once', optionId: '' }, { kind: 'allow_once', optionId: 'allow-once' }],
      }),
      { outcome: 'cancelled' },
    )

    // 3. Cross-tenant: idle sweep + resume keeps the SAME conversation and SAME sessionId with a new tenantKey.
    const a1Done = makeOwnAssistant('a1-done', doneChunks)
    now += 2_000
    await runtime.sweep()
    await collect(
      runtime.stream({
        model: 'gemini-4-argon',
        sessionId: 'S-DP2',
        system: 'Sys.',
        tools,
        messages: [
          u1,
          a1Park,
          tr1,
          a1Done,
          { id: 'u2-resume', role: 'user', content: [{ type: 'text', text: 'SAY resumed-same-sid' }] },
        ],
      }),
    )
    assert.equal(resumedListeners.length, 1)
    assert.equal(resumedListeners[0].sessionId, entry1.sessionId)
    assert.equal(runtime.conversations.get('S-DP2')?.session?.sessionId, entry1.sessionId)
    assert.deepEqual(
      entry1.listener.onPermission({ sessionId: entry1.sessionId, options: stdOptions }),
      { outcome: 'cancelled' },
    )

    // Replacing the session with a new sessionId also invalidates the prior tenant's listener.
    await runtime.resetConversation('S-DP2')
    await collect(
      runtime.stream({
        model: 'gemini-4-argon',
        sessionId: 'S-DP2',
        system: 'Sys.',
        tools,
        messages: [{ id: 'u2', role: 'user', content: [{ type: 'text', text: 'SAY replacement' }] }],
      }),
    )
    const entry2 = listeners.at(-1)
    assert.notEqual(entry2.sessionId, entry1.sessionId)
    assert.deepEqual(
      resumedListeners[0].listener.onPermission({ sessionId: entry1.sessionId, options: stdOptions }),
      { outcome: 'cancelled' },
    )

    // 4. Toolless ephemeral session (exposeMcp === false) refuses live permission prompts with cancelled.
    const obsBeforeEphem = observedPermissions.length
    const ephemChunks = await collect(
      runtime.stream({
        model: 'gemini-4-argon',
        ephemeral: true,
        tools: [],
        messages: [{ id: 'eu1', role: 'user', content: [{ type: 'text', text: 'CALL echo {}' }] }],
      }),
    )
    const ephemEntry = listeners.at(-1)
    assert.equal(ephemEntry.hasMcp, false)
    assert.equal(observedPermissions.length, obsBeforeEphem + 1)
    assert.equal(observedPermissions.at(-1).hasMcp, false)
    assert.deepEqual(observedPermissions.at(-1).outcome, { outcome: 'cancelled' })
    assert.ok(textFromChunks(ephemChunks).includes('RESULT(echo)=PERMISSION_CANCELLED'))

    // 5. Disposed runtime (this.lifecycle !== 'active') returns cancelled while conv.session & conv.turn.isActive are still live.
    const liveStream = runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'S-DP2-DISPOSE',
      system: 'Sys.',
      tools,
      messages: [
        {
          id: 'u-disp',
          role: 'user',
          content: [{ type: 'text', text: 'SAY live-before-dispose\nWAIT_CANCEL' }],
        },
      ],
    })
    const liveIter = liveStream[Symbol.asyncIterator]()
    while (true) {
      const next = await liveIter.next()
      assert.equal(next.done, false, 'expected live text-delta before stream ends')
      if (next.value.type === 'text-delta') break
    }
    const disposeEntry = listeners.at(-1)
    const disposeConv = runtime.conversations.get('S-DP2-DISPOSE')
    assert.equal(disposeConv?.session?.sessionId, disposeEntry.sessionId)
    assert.equal(disposeConv?.turn?.isActive, true)

    let duringDisposeOutcome
    let sawCancelHook = false
    const origCancel = AcpProcess.prototype.cancel
    const cancelSpy = t.mock.method(AcpProcess.prototype, 'cancel', function (sid) {
      if (sid === disposeEntry.sessionId) {
        sawCancelHook = true
        assert.equal(disposeConv.session?.sessionId, disposeEntry.sessionId)
        assert.equal(disposeConv.turn?.isActive, true)
        duringDisposeOutcome = disposeEntry.listener.onPermission({
          sessionId: disposeEntry.sessionId,
          options: stdOptions,
        })
      }
      return origCancel.call(this, sid)
    })
    try {
      const drainLive = (async () => {
        while (!(await liveIter.next()).done) {}
      })().catch(() => {})
      await runtime.dispose()
      await drainLive
      assert.equal(sawCancelHook, true)
      assert.deepEqual(duringDisposeOutcome, { outcome: 'cancelled' })
    } finally {
      cancelSpy.mock.restore()
    }
    assert.deepEqual(
      entry2.listener.onPermission({ sessionId: entry2.sessionId, options: stdOptions }),
      { outcome: 'cancelled' },
    )
  } finally {
    newSpy.mock.restore()
    resumeSpy.mock.restore()
  }
})

// --- DP4 Plan A: Steer-free parked tool delta delivery ---

function makeDp4ProofRuntime(t, onPrompt, { parkSettleMs = 30 } = {}) {
  const home = makeTempDir(t, 'pi-agy-dp4-')
  const seenPrompts = []
  const wireCalls = []
  const openDbs = []
  let sidCount = 0
  let promptNum = 0

  const fakeSig = Buffer.from([0x00, 0x0a, 0xff, 0xfe, 0x80, 0x01, 0x12, 0x34])
  const mkChatCall = (tc) =>
    Buffer.concat([
      pbStringField(1, tc.id),
      pbStringField(2, tc.name),
      pbStringField(3, tc.argumentsJson),
      pbBytesField(7, fakeSig),
    ])
  const mkMeta = (execId, tc) =>
    Buffer.concat([...(tc ? [pbBytesField(4, mkChatCall(tc))] : []), pbStringField(12, execId)])
  const mkUser14 = (execId, text) =>
    Buffer.concat([
      pbVarintField(1, 14),
      pbVarintField(4, 3),
      pbBytesField(5, mkMeta(execId)),
      pbBytesField(19, Buffer.concat([pbStringField(2, text), pbBytesField(3, pbStringField(1, text))])),
    ])
  const mkPlanner15 = (execId, { response, stopReason = 2, toolCalls = [] } = {}) =>
    Buffer.concat([
      pbVarintField(1, 15),
      pbVarintField(4, 3),
      pbBytesField(5, mkMeta(execId)),
      pbBytesField(
        20,
        Buffer.concat([
          ...(response !== undefined ? [pbStringField(1, response)] : []),
          ...toolCalls.map((tc) => pbBytesField(7, mkChatCall(tc))),
          pbVarintField(12, stopReason),
        ]),
      ),
    ])
  const mkGeneric132 = (execId, tc, { status = 3, resultText, isError = false, images = [] } = {}) => {
    const argsObj = JSON.parse(tc.argumentsJson)
    const mcpCall = Buffer.concat([
      pbStringField(1, tc.name),
      pbStringField(2, 'host'),
      pbBytesField(3, encodeGenaiStruct(argsObj)),
    ])
    const callStep = Buffer.concat([pbStringField(1, tc.id), pbBytesField(6, mcpCall)])
    let inner = pbBytesField(3, callStep)
    if (status === 3) {
      let valBuf
      if (images.length > 0) {
        const parts = []
        if (resultText !== undefined && resultText.length > 0) {
          parts.push(pbBytesField(10, pbStringField(3, resultText)))
        }
        for (const img of images) {
          parts.push(
            pbBytesField(
              11,
              Buffer.concat([
                pbBytesField(2, Buffer.from(img.data, 'base64')),
                pbStringField(8, img.mimeType),
              ]),
            ),
          )
        }
        valBuf = pbBytesField(7, Buffer.concat(parts))
      } else {
        valBuf = pbStringField(3, resultText ?? (isError ? 'error' : 'ok'))
      }
      const trParts = [pbStringField(1, tc.id)]
      if (isError) {
        const fnRes = Buffer.concat([
          pbStringField(2, tc.name),
          pbVarintField(3, 1),
          pbBytesField(7, valBuf),
        ])
        trParts.push(pbBytesField(3, fnRes))
        trParts.push(pbStringField(20, resultText ?? 'tool error'))
      } else {
        const mcpRes = Buffer.concat([
          pbStringField(1, tc.name),
          pbStringField(2, 'host'),
          pbBytesField(7, valBuf),
        ])
        trParts.push(pbBytesField(7, mcpRes))
      }
      inner = Buffer.concat([pbBytesField(2, pbBytesField(9, Buffer.concat(trParts))), inner])
    }
    return Buffer.concat([
      pbVarintField(1, 132),
      pbVarintField(4, status),
      pbBytesField(5, mkMeta(execId, tc)),
      pbBytesField(140, inner),
    ])
  }

  const runtime = new AntigravityRuntime({
    config: { ...DEFAULT_CONFIG, command: fakeAgy, home, requireDoorstop: false, parkSettleMs },
    spawnAcp: () => {
      const stdin = new PassThrough()
      const stdout = new PassThrough()
      const exited = Promise.withResolvers()
      let db = null
      let sIdx = 0
      let gIdx = 0
      let mcp = null
      let activeSid = null
      let activePrompt = null

      const send = (msg) => stdout.write(`${JSON.stringify(msg)}\n`)
      const terminate = () => {
        for (const d of openDbs) {
          try { d.close() } catch {}
        }
        stdin.destroy()
        stdout.end()
        exited.resolve({ code: 0, signal: null })
      }

      const helpers = {
        get activeSid() { return activeSid },
        insertUser(execId, text) {
          const idx = sIdx++
          db.prepare('INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, step_payload) VALUES (?, 14, 3, 0, ?, ?)').run(
            idx,
            mkMeta(execId),
            mkUser14(execId, text),
          )
          db.prepare('INSERT INTO gen_metadata (idx, data, size) VALUES (?, ?, 0)').run(gIdx++, Buffer.alloc(0))
          return idx
        },
        insertPlanner(execId, opts) {
          const idx = sIdx++
          db.prepare('INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, step_payload) VALUES (?, 15, 3, 0, ?, ?)').run(
            idx,
            mkMeta(execId),
            mkPlanner15(execId, opts),
          )
          return idx
        },
        insertError503(execId) {
          const idx = sIdx++
          const det = makeErrorDetailsPayload({ fullError: 'UNAVAILABLE (code 503): down' })
          db.prepare('INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, error_details, step_payload) VALUES (?, 17, 7, 0, ?, ?, ?)').run(
            idx,
            mkMeta(execId),
            det,
            makeErrorMessagePayload(det),
          )
          return idx
        },
        async callMcpTool(tc, { recordStep = true } = {}) {
          let idx = -1
          if (recordStep) {
            idx = sIdx++
            db.prepare('INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, step_payload) VALUES (?, 132, 9, 0, ?, ?)').run(
              idx,
              mkMeta('pending', tc),
              mkGeneric132('pending', tc, { status: 9 }),
            )
          }
          const headers = { 'content-type': 'application/json', accept: 'application/json, text/event-stream' }
          for (const h of mcp?.headers ?? []) headers[h.name.toLowerCase()] = h.value
          const resText = await fetch(mcp.url, {
            method: 'POST',
            headers,
            body: JSON.stringify({
              jsonrpc: '2.0',
              id: 1,
              method: 'tools/call',
              params: {
                name: tc.name,
                arguments: JSON.parse(tc.argumentsJson),
                _meta: { 'antigravity.google/conversation_id': activeSid },
              },
            }),
          }).then((r) => r.text())
          const dataLine = resText.split(/\r?\n/).find((l) => l.startsWith('data:'))
          const parsed = JSON.parse(dataLine ? dataLine.slice(5).trim() : resText)
          const result = parsed?.result
          wireCalls.push({ tc, result })
          return { idx, result }
        },
        updateToolStep(idx, execId, tc, result) {
          const textParts = (result?.content ?? []).filter((c) => c.type === 'text').map((c) => c.text)
          const images = (result?.content ?? [])
            .filter((c) => c.type === 'image')
            .map((c) => ({ data: c.data, mimeType: c.mimeType }))
          const resultText = textParts.length > 0 ? textParts.join('') : ''
          db.prepare('UPDATE steps SET status = 3, metadata = ?, step_payload = ? WHERE idx = ?').run(
            mkMeta(execId, tc),
            mkGeneric132(execId, tc, {
              status: 3,
              resultText,
              isError: result?.isError === true,
              images,
            }),
            idx,
          )
        },
        async runTool(execId, tc) {
          const { idx, result } = await helpers.callMcpTool(tc)
          helpers.updateToolStep(idx, execId, tc, result)
          return { idx, result }
        },
        emitText(text) {
          send({
            jsonrpc: '2.0',
            method: 'session/update',
            params: { sessionId: activeSid, update: { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text } } },
          })
        },
        finishActivePrompt(stopReason = 'end_turn') {
          const id = activePrompt.id
          activePrompt = null
          send({ jsonrpc: '2.0', id, result: { stopReason } })
        },
        failActivePrompt503() {
          const id = activePrompt.id
          activePrompt = null
          send({ jsonrpc: '2.0', id, error: { code: -32603, message: 'UNAVAILABLE (code 503): down' } })
        },
      }

      stdin.on('data', (chunk) => {
        for (const line of String(chunk).split('\n').filter(Boolean)) {
          const req = JSON.parse(line)
          try {
            if (req.method === 'initialize') {
              send({ jsonrpc: '2.0', id: req.id, result: { protocolVersion: 1, agentInfo: { name: 'fake', version: '1.5.30' } } })
            } else if (req.method === 'session/new') {
              activeSid = `s-dp4-${++sidCount}`
              activePrompt = null
              mcp = req.params.mcpServers?.[0] ?? null
              const convDir = join(home, 'agy', 'conversations')
              mkdirSync(convDir, { recursive: true })
              db = new DatabaseSync(join(convDir, `${activeSid}.db`))
              openDbs.push(db)
              db.exec('CREATE TABLE steps (idx INTEGER PRIMARY KEY, step_type INTEGER NOT NULL, status INTEGER NOT NULL, has_subtrajectory INTEGER NOT NULL DEFAULT 0, metadata BLOB, error_details BLOB, task_details BLOB, step_payload BLOB); CREATE TABLE gen_metadata (idx INTEGER PRIMARY KEY, data BLOB NOT NULL, size INTEGER NOT NULL DEFAULT 0); CREATE TABLE executor_metadata (idx INTEGER PRIMARY KEY, data BLOB NOT NULL);')
              sIdx = 0
              gIdx = 0
              send({ jsonrpc: '2.0', id: req.id, result: { sessionId: activeSid, configOptions: [] } })
            } else if (req.method === 'session/resume') {
              activeSid = req.params.sessionId
              activePrompt = null
              mcp = req.params.mcpServers?.[0] ?? null
              db = new DatabaseSync(join(home, 'agy', 'conversations', `${activeSid}.db`))
              openDbs.push(db)
              sIdx = Number(db.prepare('SELECT COALESCE(MAX(idx) + 1, 0) AS n FROM steps').get().n)
              gIdx = Number(db.prepare('SELECT COALESCE(MAX(idx) + 1, 0) AS n FROM gen_metadata').get().n)
              send({ jsonrpc: '2.0', id: req.id, result: { sessionId: activeSid, configOptions: [] } })
            } else if (req.method === 'session/fork') {
              const targetId = req.params.sessionId
              activePrompt = null
              try { db?.prepare('PRAGMA wal_checkpoint(TRUNCATE)').get() } catch {}
              const convDir = join(home, 'agy', 'conversations')
              const newId = `s-dp4-${++sidCount}`
              writeFileSync(join(convDir, `${newId}.db`), readFileSync(join(convDir, `${targetId}.db`)))
              activeSid = newId
              mcp = req.params.mcpServers?.[0] ?? null
              db = new DatabaseSync(join(convDir, `${activeSid}.db`))
              openDbs.push(db)
              sIdx = Number(db.prepare('SELECT COALESCE(MAX(idx) + 1, 0) AS n FROM steps').get().n)
              gIdx = Number(db.prepare('SELECT COALESCE(MAX(idx) + 1, 0) AS n FROM gen_metadata').get().n)
              send({ jsonrpc: '2.0', id: req.id, result: { sessionId: activeSid, configOptions: [] } })
            } else if (req.method === 'session/set_config_option') {
              send({ jsonrpc: '2.0', id: req.id, result: { configOptions: [] } })
            } else if (req.method === 'session/cancel') {
              send({ jsonrpc: '2.0', id: req.id, result: {} })
            } else if (req.method === 'session/close') {
              activePrompt = null
              try { db?.close() } catch {}
              send({ jsonrpc: '2.0', id: req.id, result: {} })
            } else if (req.method === 'session/prompt') {
              const text = req.params.prompt.filter((b) => b.type === 'text').map((b) => b.text).join('')
              seenPrompts.push(text)
              if (activePrompt !== null) {
                const prevId = activePrompt.id
                activePrompt.id = req.id
                helpers.insertUser(activePrompt.execId, text)
                send({ jsonrpc: '2.0', id: prevId, result: { stopReason: 'end_turn' } })
              } else {
                sIdx = Number(db.prepare('SELECT COALESCE(MAX(idx) + 1, 0) AS n FROM steps').get().n)
                gIdx = Number(db.prepare('SELECT COALESCE(MAX(idx) + 1, 0) AS n FROM gen_metadata').get().n)
                promptNum++
                const execId = `exec-${promptNum}`
                const promptState = { id: req.id, execId }
                activePrompt = promptState
                void Promise.resolve(onPrompt(promptNum, text, execId, helpers)).catch((err) => {
                  if (activePrompt === promptState) {
                    const id = promptState.id
                    activePrompt = null
                    send({ jsonrpc: '2.0', id, error: { code: -32603, message: String(err) } })
                  }
                })
              }
            }
          } catch (err) {
            if (req.id !== undefined) {
              send({ jsonrpc: '2.0', id: req.id, error: { code: -32603, message: String(err) } })
            }
          }
        }
      })
      return { stdin, stdout, exited: exited.promise, terminate, stderrTail: () => '' }
    },
    runCommand: async () => ({ code: 0, stdout: '1.5.30', stderr: '' }),
    log: { info() {}, warn() {} },
    onModelsChanged() {},
  })
  addCleanup(t, () => runtime.dispose())
  return {
    runtime,
    home,
    seenPrompts,
    wireCalls,
  }
}

test('DP4: parked tool_search delta embeds in CallToolResult with 0 steer RPCs, passes SQLite proof & v2 checkpoint, and survives consecutive parks and 503 retry', async (t) => {
  const { verifyToolBatchWindow, verifyControlledTurnEvidence } = await import('../src/session-db.ts')
  const { buildExpectedToolCallProofs } = await import('../src/runtime-planning.ts')
  const toolSearch = { name: 'tool_search', description: 'Search tools', parameters: { type: 'object' } }
  const toolA = { name: 'alpha', description: 'A', parameters: { type: 'object' } }
  const toolB = { name: 'beta', description: 'B', parameters: { type: 'object' } }

  // 1a. Pure tool_search addition -> embedded in CallToolResult, 0 steer RPCs, consecutive park, v2 checkpoint, Turn 2 clean.
  {
    const c1 = { id: 'agy-ts-1', name: 'tool_search', argumentsJson: '{"q":"beta"}' }
    const c2 = { id: 'agy-ts-2', name: 'alpha', argumentsJson: '{"x":1}' }
    let batchProofInDb = null
    let controlledProofInDb = null
    const { runtime, home, seenPrompts, wireCalls } = makeDp4ProofRuntime(t, async (promptNum, text, execId, h) => {
      h.insertUser(execId, text)
      if (promptNum === 1) {
        h.insertPlanner(execId, { toolCalls: [c1] })
        const r1 = await h.runTool(execId, c1)
        const wireText1 = r1.result.content[0].text
        batchProofInDb = verifyToolBatchWindow(home, h.activeSid, {
          fromStepIdx: 0,
          toStepIdx: r1.idx,
          segments: [
            {
              sentBlocks: [{ type: 'text', text }],
              expectedCalls: [{ name: c1.name, argumentsJson: c1.argumentsJson, isError: false, expectedResultText: wireText1, expectedResultImages: [] }],
              callIds: [c1.id],
            },
          ],
        })
        h.insertPlanner(execId, { toolCalls: [c2] })
        await h.runTool(execId, c2)
        h.insertPlanner(execId, { response: 'SEARCH_AND_ALPHA_DONE' })
        controlledProofInDb = verifyControlledTurnEvidence(home, h.activeSid, {
          afterStepIdx: -1,
          endStepIdx: r1.idx + 3,
          toolSegments: [
            {
              sentBlocks: [{ type: 'text', text }],
              expectedCalls: [{ name: c1.name, argumentsJson: c1.argumentsJson, isError: false, expectedResultText: wireText1, expectedResultImages: [] }],
              callIds: [c1.id],
            },
            {
              sentBlocks: [],
              expectedCalls: [{ name: c2.name, argumentsJson: c2.argumentsJson, isError: false, expectedResultText: 'R2_ALPHA', expectedResultImages: [] }],
              callIds: [c2.id],
            },
          ],
          expectInput: false,
          continuePromptText: 'continue',
          continuations: 0,
          expectedAnswerText: 'SEARCH_AND_ALPHA_DONE',
        })
        h.emitText('SEARCH_AND_ALPHA_DONE')
        h.finishActivePrompt('end_turn')
      } else {
        h.insertPlanner(execId, { response: 'TURN2_CLEAN' })
        h.emitText('TURN2_CLEAN')
        h.finishActivePrompt('end_turn')
      }
    })

    const sid = 'S-DP4-EMBED'
    const u1 = { id: 'u1', role: 'user', content: [{ type: 'text', text: 'find beta' }] }
    const p1 = await collect(runtime.stream({ model: 'gemini-4-argon', sessionId: sid, tools: [toolSearch, toolA], messages: [u1] }))
    const tc1 = p1.find((c) => c.type === 'block-end' && c.block.type === 'tool-call')?.block
    assert.ok(tc1)
    assert.equal(seenPrompts.length, 1)

    const m1 = [
      u1,
      { id: 'a1', role: 'assistant', source: { kind: 'model', provider: 'antigravity-acp' }, content: [tc1] },
      { id: 'tr1', role: 'tool', toolCallId: tc1.id, content: [{ type: 'text', text: 'FOUND_BETA' }] },
    ]
    const p2 = await collect(runtime.stream({ model: 'gemini-4-argon', sessionId: sid, tools: [toolSearch, toolA, toolB], messages: m1 }))
    const tc2 = p2.find((c) => c.type === 'block-end' && c.block.type === 'tool-call')?.block
    assert.ok(tc2)
    // Zero mid-turn session/prompt steer RPCs!
    assert.equal(seenPrompts.length, 1)
    assert.equal(wireCalls[0].result.content.length, 1)
    assert.match(wireCalls[0].result.content[0].text, /^FOUND_BETA\n\n<harness_tool_update>[\s\S]*beta[\s\S]*<\/harness_tool_update>$/)
    assert.equal(batchProofInDb?.status, 'proven')

    // Consecutive parked call must NOT re-emit <harness_tool_update>.
    const conv = runtime.conversations.get(sid)
    assert.ok(conv.verifiedToolSnapshot?.knownTools?.beta, 'verifiedToolSnapshot must preserve post-delta knownTools')
    const m2 = [
      ...m1,
      { id: 'a2', role: 'assistant', source: { kind: 'model', provider: 'antigravity-acp' }, content: [tc2] },
      { id: 'tr2', role: 'tool', toolCallId: tc2.id, content: [{ type: 'text', text: 'R2_ALPHA' }] },
    ]
    const rFinal = await collect(runtime.stream({ model: 'gemini-4-argon', sessionId: sid, tools: [toolSearch, toolA, toolB], messages: m2 }))
    assert.equal(rFinal.at(-1)?.reason.kind, 'stop')
    assert.equal(seenPrompts.length, 1)
    assert.deepEqual(wireCalls[1].result.content, [{ type: 'text', text: 'R2_ALPHA' }])
    assert.equal(controlledProofInDb?.ok, true)
    assert.equal(conv.liveDirty, false)

    const cp = runtime.captureCheckpoint(sid, cleanAnchor(rFinal, 'a3'))
    assert.ok(cp, 'v2 checkpoint must advance cleanly')
    assert.ok(cp.knownTools.beta, 'v2 checkpoint must preserve beta in knownTools')

    const u2 = { id: 'u2', role: 'user', content: [{ type: 'text', text: 'turn 2' }] }
    const rTurn2 = await collect(
      runtime.stream({
        model: 'gemini-4-argon',
        sessionId: sid,
        tools: [toolSearch, toolA, toolB],
        messages: [...m2, makeOwnAssistant('a3', rFinal), u2],
      }),
    )
    assert.equal(rTurn2.at(-1)?.reason.kind, 'stop')
    assert.equal(seenPrompts.length, 2)
    assert.equal(seenPrompts[1], 'turn 2')
    assert.equal(seenPrompts[1].includes('<harness_tool_update>'), false)
  }

  // 1b. Empty-text (content: [] and content: [{type:'text', text:''}]) and multi-text-block ([a, b]) carriers.
  {
    const trEmpty = { id: 'te', role: 'tool', toolCallId: 'id-e', content: [] }
    const trMulti = { id: 'tm', role: 'tool', toolCallId: 'id-m', content: [{ type: 'text', text: 'a' }, { type: 'text', text: 'b' }] }
    const proofs = buildExpectedToolCallProofs(
      [{ name: 'alpha', arguments: {} }, { name: 'alpha', arguments: {} }],
      [trEmpty, trMulti],
      ['<harness_tool_update>X</harness_tool_update>', undefined],
    )
    assert.equal(proofs[0].expectedResultText, '<harness_tool_update>X</harness_tool_update>')
    assert.equal(proofs[1].expectedResultText, 'ab')

    for (const [label, content] of [
      ['empty-arr', []],
      ['empty-text', [{ type: 'text', text: '' }]],
      ['multi-text', [{ type: 'text', text: 'a' }, { type: 'text', text: 'b' }]],
    ]) {
      const c1 = { id: `agy-${label}`, name: 'tool_search', argumentsJson: '{}' }
      const { runtime, seenPrompts, wireCalls } = makeDp4ProofRuntime(t, async (_p, text, execId, h) => {
        h.insertUser(execId, text)
        h.insertPlanner(execId, { toolCalls: [c1] })
        await h.runTool(execId, c1)
        h.insertPlanner(execId, { response: 'CARRIER_OK' })
        h.emitText('CARRIER_OK')
        h.finishActivePrompt('end_turn')
      })
      const sid = `S-CARRIER-${label}`
      const u1 = { id: 'u1', role: 'user', content: [{ type: 'text', text: 'go' }] }
      const r1 = await collect(runtime.stream({ model: 'gemini-4-argon', sessionId: sid, tools: [toolSearch], messages: [u1] }))
      const tc1 = r1.find((c) => c.type === 'block-end' && c.block.type === 'tool-call')?.block
      const r2 = await collect(
        runtime.stream({
          model: 'gemini-4-argon',
          sessionId: sid,
          tools: [toolSearch, toolB],
          messages: [u1, { id: 'a1', role: 'assistant', source: { kind: 'model', provider: 'antigravity-acp' }, content: [tc1] }, { id: 'tr1', role: 'tool', toolCallId: tc1.id, content }],
        }),
      )
      assert.equal(r2.at(-1)?.reason.kind, 'stop')
      assert.equal(seenPrompts.length, 1)
      assert.equal(wireCalls[0].result.content.length, 1)
      const wireText = wireCalls[0].result.content[0].text
      if (label === 'multi-text') {
        assert.match(wireText, /^ab\n\n<harness_tool_update>[\s\S]*beta[\s\S]*<\/harness_tool_update>$/)
      } else {
        assert.match(wireText, /^<harness_tool_update>[\s\S]*beta[\s\S]*<\/harness_tool_update>$/)
      }
      const conv = runtime.conversations.get(sid)
      assert.equal(conv.liveDirty, false, `${label} carrier must prove cleanly`)
      assert.ok(runtime.captureCheckpoint(sid, cleanAnchor(r2, 'a2')))
    }
  }

  // 1c. Post-tool 503 retry after embedded toolDelta preserves post-delta knownTools and does NOT re-send <harness_tool_update>.
  {
    const c1 = { id: 'agy-503-1', name: 'tool_search', argumentsJson: '{}' }
    const { runtime, seenPrompts, wireCalls } = makeDp4ProofRuntime(t, async (promptNum, text, execId, h) => {
      h.insertUser(execId, text)
      if (promptNum === 1) {
        h.insertPlanner(execId, { toolCalls: [c1] })
        await h.runTool(execId, c1)
        h.insertError503(execId)
        h.failActivePrompt503()
      } else {
        h.insertPlanner(execId, { response: 'RETRY_AFTER_503_OK' })
        h.emitText('RETRY_AFTER_503_OK')
        h.finishActivePrompt('end_turn')
      }
    })
    const sid = 'S-DP4-503'
    const u1 = { id: 'u1', role: 'user', content: [{ type: 'text', text: 'search' }] }
    const r1 = await collect(runtime.stream({ model: 'gemini-4-argon', sessionId: sid, tools: [toolSearch, toolA], messages: [u1] }))
    const tc1 = r1.find((c) => c.type === 'block-end' && c.block.type === 'tool-call')?.block
    const msgs = [
      u1,
      { id: 'a1', role: 'assistant', source: { kind: 'model', provider: 'antigravity-acp' }, content: [tc1] },
      { id: 'tr1', role: 'tool', toolCallId: tc1.id, content: [{ type: 'text', text: 'SEARCH_OK' }] },
    ]
    await assert.rejects(
      () => collect(runtime.stream({ model: 'gemini-4-argon', sessionId: sid, tools: [toolSearch, toolA, toolB], messages: msgs })),
      /503/,
    )
    assert.equal(seenPrompts.length, 1)
    assert.match(wireCalls[0].result.content[0].text, /^SEARCH_OK\n\n<harness_tool_update>[\s\S]*beta/)
    const conv = runtime.conversations.get(sid)
    assert.ok(conv.verifiedToolSnapshot?.knownTools?.beta, '503 recovery must preserve delivered post-delta knownTools')
    assert.ok(conv.snapshot?.knownTools?.beta)

    const retry = await collect(runtime.stream({ model: 'gemini-4-argon', sessionId: sid, tools: [toolSearch, toolA, toolB], messages: msgs }))
    assert.equal(retry.at(-1)?.reason.kind, 'stop')
    assert.equal(textFromChunks(retry), 'RETRY_AFTER_503_OK')
    assert.equal(wireCalls.length, 1, 'proven batch must not re-run tool on retry')
    assert.equal(seenPrompts.at(-1).includes('<harness_tool_update>'), false, 'retry must not duplicate <harness_tool_update>')
  }
})

test('DP4: mixed [ok, image] and [ok, error] embed into okResult with 0 steer RPCs; all-image and all-error fall back cleanly to mid-turn steer', async (t) => {
  const toolA = { name: 'alpha', description: 'A', parameters: { type: 'object' } }
  const toolB = { name: 'beta', description: 'B', parameters: { type: 'object' } }
  const imgB64 = Buffer.from('dp4-img-bytes', 'utf8').toString('base64')

  // 2a. [okResult, imageResult] and [okResult, errResult] -> embed into okResult with 0 steer RPCs & clean checkpoint.
  for (const mode of ['image_second', 'error_second']) {
    const c1 = { id: `agy-${mode}-1`, name: 'alpha', argumentsJson: '{"i":1}' }
    const c2 = { id: `agy-${mode}-2`, name: 'alpha', argumentsJson: '{"i":2}' }
    let c1ParkedResolve
    const c1Parked = new Promise((resolve) => { c1ParkedResolve = resolve })
    const origInvoke = AcpTurn.prototype.invokeTool
    const invokeSpy = t.mock.method(AcpTurn.prototype, 'invokeTool', function (...args) {
      const res = origInvoke.apply(this, args)
      if (args[1]?.i === 1) c1ParkedResolve()
      return res
    })
    try {
      const { runtime, seenPrompts, wireCalls } = makeDp4ProofRuntime(
        t,
        async (_p, text, execId, h) => {
          h.insertUser(execId, text)
          h.insertPlanner(execId, { toolCalls: [c1, c2] })
          const p1 = h.runTool(execId, c1)
          await c1Parked
          const p2 = h.runTool(execId, c2)
          await Promise.all([p1, p2])
          h.insertPlanner(execId, { response: `MIXED_${mode}_OK` })
          h.emitText(`MIXED_${mode}_OK`)
          h.finishActivePrompt('end_turn')
        },
        { parkSettleMs: 150 },
      )
      const sid = `S-DP4-${mode}`
      const u1 = { id: 'u1', role: 'user', content: [{ type: 'text', text: 'parallel' }] }
      const r1 = await collect(runtime.stream({ model: 'gemini-4-argon', sessionId: sid, tools: [toolA], messages: [u1] }))
      const calls = r1.filter((c) => c.type === 'block-end' && c.block.type === 'tool-call').map((c) => c.block)
      assert.equal(calls.length, 2)
      assert.equal(JSON.parse(calls[0].arguments).i, 1)
      assert.equal(JSON.parse(calls[1].arguments).i, 2)

      const tr1 = { id: 'tr1', role: 'tool', toolCallId: calls[0].id, content: [{ type: 'text', text: 'OK_FIRST' }] }
      const tr2 =
        mode === 'image_second'
          ? { id: 'tr2', role: 'tool', toolCallId: calls[1].id, content: [{ type: 'image', data: imgB64, mimeType: 'image/png' }] }
          : { id: 'tr2', role: 'tool', toolCallId: calls[1].id, isError: true, content: [{ type: 'text', text: 'ERR_SECOND' }] }
      const r2 = await collect(
        runtime.stream({
          model: 'gemini-4-argon',
          sessionId: sid,
          tools: [toolA, toolB],
          messages: [u1, { id: 'a1', role: 'assistant', source: { kind: 'model', provider: 'antigravity-acp' }, content: calls }, tr1, tr2],
        }),
      )
      assert.equal(r2.at(-1)?.reason.kind, 'stop')
      assert.equal(seenPrompts.length, 1, `${mode}: must use 0 steer RPCs`)
      const call1Wire = wireCalls.find((w) => w.tc.id === c1.id)
      const call2Wire = wireCalls.find((w) => w.tc.id === c2.id)
      assert.match(call1Wire.result.content[0].text, /^OK_FIRST\n\n<harness_tool_update>[\s\S]*beta/)
      if (mode === 'image_second') {
        assert.deepEqual(call2Wire.result.content, [{ type: 'image', data: imgB64, mimeType: 'image/png' }])
      } else {
        assert.equal(call2Wire.result.isError, true)
        assert.deepEqual(call2Wire.result.content, [{ type: 'text', text: 'ERR_SECOND' }])
      }
      const conv = runtime.conversations.get(sid)
      assert.equal(conv.liveDirty, false, `${mode} must prove cleanly`)
      assert.ok(runtime.captureCheckpoint(sid, cleanAnchor(r2, 'a2')))
    } finally {
      invokeSpy.mock.restore()
    }
  }

  // 2b. All-image and all-error parked batches fall back cleanly to mid-turn steer RPC.
  for (const mode of ['all_image', 'all_error']) {
    const c1 = { id: `agy-${mode}-1`, name: 'alpha', argumentsJson: '{"i":1}' }
    const { runtime, seenPrompts, wireCalls } = makeDp4ProofRuntime(t, async (_p, text, execId, h) => {
      h.insertUser(execId, text)
      h.insertPlanner(execId, { toolCalls: [c1] })
      await h.runTool(execId, c1)
      h.insertPlanner(execId, { response: `FALLBACK_${mode}_OK` })
      h.emitText(`FALLBACK_${mode}_OK`)
      h.finishActivePrompt('end_turn')
    })
    const sid = `S-DP4-${mode}`
    const u1 = { id: 'u1', role: 'user', content: [{ type: 'text', text: 'fallback' }] }
    const r1 = await collect(runtime.stream({ model: 'gemini-4-argon', sessionId: sid, tools: [toolA], messages: [u1] }))
    const tc1 = r1.find((c) => c.type === 'block-end' && c.block.type === 'tool-call')?.block
    const tr1 =
      mode === 'all_image'
        ? { id: 'tr1', role: 'tool', toolCallId: tc1.id, content: [{ type: 'image', data: imgB64, mimeType: 'image/png' }] }
        : { id: 'tr1', role: 'tool', toolCallId: tc1.id, isError: true, content: [{ type: 'text', text: 'ONLY_ERR' }] }
    const r2 = await collect(
      runtime.stream({
        model: 'gemini-4-argon',
        sessionId: sid,
        tools: [toolA, toolB],
        messages: [u1, { id: 'a1', role: 'assistant', source: { kind: 'model', provider: 'antigravity-acp' }, content: [tc1] }, tr1],
      }),
    )
    assert.equal(r2.at(-1)?.reason.kind, 'stop')
    assert.equal(seenPrompts.length, 2, `${mode}: must fall back to mid-turn steer RPC`)
    assert.match(seenPrompts[1], /^<harness_tool_update>[\s\S]*beta[\s\S]*<\/harness_tool_update>$/)
    if (mode === 'all_image') {
      assert.deepEqual(wireCalls[0].result.content, [{ type: 'image', data: imgB64, mimeType: 'image/png' }])
    } else {
      assert.equal(wireCalls[0].result.isError, true)
      assert.deepEqual(wireCalls[0].result.content, [{ type: 'text', text: 'ONLY_ERR' }])
    }
    const conv = runtime.conversations.get(sid)
    assert.equal(conv.liveDirty, false, `${mode} steer fallback must prove cleanly`)
    assert.ok(runtime.captureCheckpoint(sid, cleanAnchor(r2, 'a2')))
  }
})

test('DP4: parked batch with trailing user steer + tool delta preserves S-STEER and S-STEER-KT', async (t) => {
  const toolA = { name: 'alpha', description: 'A', parameters: { type: 'object' } }
  const toolB = { name: 'beta', description: 'B', parameters: { type: 'object' } }
  const toolC = { name: 'gamma', description: 'C', parameters: { type: 'object' } }
  const c1 = { id: 'agy-steer-kt-1', name: 'alpha', argumentsJson: '{"x":1}' }
  const { runtime, seenPrompts, wireCalls } = makeDp4ProofRuntime(t, async (promptNum, text, execId, h) => {
    h.insertUser(execId, text)
    if (promptNum === 1) {
      h.insertPlanner(execId, { toolCalls: [c1] })
      await h.runTool(execId, c1)
      h.insertError503(execId)
      h.failActivePrompt503()
    } else {
      h.insertPlanner(execId, { response: 'STEER_RETRY_OK' })
      h.emitText('STEER_RETRY_OK')
      h.finishActivePrompt('end_turn')
    }
  })

  const sid = 'S-DP4-STEER-KT'
  const u1 = { id: 'u1', role: 'user', content: [{ type: 'text', text: 'park call' }] }
  const r1 = await collect(runtime.stream({ model: 'gemini-4-argon', sessionId: sid, tools: [toolA, toolB], messages: [u1] }))
  const tc1 = r1.find((c) => c.type === 'block-end' && c.block.type === 'tool-call')?.block
  const steerMsgs = [
    u1,
    { id: 'a1', role: 'assistant', source: { kind: 'model', provider: 'antigravity-acp' }, content: [tc1] },
    { id: 'tr1', role: 'tool', toolCallId: tc1.id, content: [{ type: 'text', text: 'PRE_STEER_OK' }] },
    { id: 'u2', role: 'user', content: [{ type: 'text', text: 'user steer text' }] },
  ]
  await assert.rejects(
    () => collect(runtime.stream({ model: 'gemini-4-argon', sessionId: sid, tools: [toolA, toolB, toolC], messages: steerMsgs })),
    /503/,
  )
  // User steer present -> must NOT embed in CallToolResult, must fire steer RPC with toolDelta + user text.
  assert.equal(seenPrompts.length, 2)
  assert.match(seenPrompts[1], /^<harness_tool_update>[\s\S]*gamma[\s\S]*<\/harness_tool_update>\n\nuser steer text$/)
  assert.deepEqual(wireCalls[0].result.content, [{ type: 'text', text: 'PRE_STEER_OK' }])
  const conv = runtime.conversations.get(sid)
  assert.equal(conv.snapshot?.cursors?.lastGenMetaIdx, 0, 'pre-steer cursor must exclude steer gen_metadata idx 1')
  assert.equal(conv.snapshot?.knownTools?.gamma, undefined, 'preSteerKnownTools must exclude gamma')
  assert.ok(conv.snapshot?.knownTools?.alpha && conv.snapshot?.knownTools?.beta)

  const rRetry = await collect(
    runtime.stream({ model: 'gemini-4-argon', sessionId: sid, tools: [toolA, toolB, toolC], messages: steerMsgs }),
  )
  assert.equal(rRetry.at(-1)?.reason.kind, 'stop')
  assert.match(seenPrompts.at(-1), /gamma/)
  assert.match(seenPrompts.at(-1), /user steer text/)
})

test('DP4: multi-call split PLANNER_RESPONSE where Batch 1 embeds toolDelta (in_progress) and Batch 2 closes group (proven) preserves Batch 1 knownTools', async (t) => {
  const tool1 = { name: 't1', description: 'T1', parameters: { type: 'object' } }
  const tool2 = { name: 't2', description: 'T2', parameters: { type: 'object' } }
  const tool3 = { name: 't3', description: 'T3', parameters: { type: 'object' } }
  const c1 = { id: 'agy-sp-1', name: 't1', argumentsJson: '{"i":1}' }
  const c2 = { id: 'agy-sp-2', name: 't2', argumentsJson: '{"i":2}' }

  const { runtime, seenPrompts, wireCalls } = makeDp4ProofRuntime(t, async (promptNum, text, execId, h) => {
    h.insertUser(execId, text)
    if (promptNum === 1) {
      h.insertPlanner(execId, { toolCalls: [c1, c2] })
      await h.runTool(execId, c1)
      await h.runTool(execId, c2)
      // Trigger 503 right after Batch 2 closes the group so verifyDeliveredParkedBatchProof
      // runs with deliveredKnownTools === undefined (exercising `?? handoff.knownTools`).
      h.insertError503(execId)
      h.failActivePrompt503()
    } else if (promptNum === 2) {
      h.insertPlanner(execId, { response: 'SPLIT_GROUP_DONE' })
      h.emitText('SPLIT_GROUP_DONE')
      h.finishActivePrompt('end_turn')
    } else {
      h.insertPlanner(execId, { response: 'SPLIT_TURN2_OK' })
      h.emitText('SPLIT_TURN2_OK')
      h.finishActivePrompt('end_turn')
    }
  })

  const sid = 'S-DP4-SPLIT'
  const u1 = { id: 'u1', role: 'user', content: [{ type: 'text', text: 'split batch' }] }
  const r1 = await collect(runtime.stream({ model: 'gemini-4-argon', sessionId: sid, tools: [tool1, tool2], messages: [u1] }))
  const call1 = r1.find((c) => c.type === 'block-end' && c.block.type === 'tool-call')?.block
  const m1 = [
    u1,
    { id: 'a1', role: 'assistant', source: { kind: 'model', provider: 'antigravity-acp' }, content: [call1] },
    { id: 'tr1', role: 'tool', toolCallId: call1.id, content: [{ type: 'text', text: 'R1' }] },
  ]
  // Batch 1 adds tool3 -> embedded in R1 (in_progress), 0 steer RPCs.
  const r2 = await collect(runtime.stream({ model: 'gemini-4-argon', sessionId: sid, tools: [tool1, tool2, tool3], messages: m1 }))
  const call2 = r2.find((c) => c.type === 'block-end' && c.block.type === 'tool-call')?.block
  assert.ok(call2)
  assert.equal(seenPrompts.length, 1)
  assert.match(wireCalls[0].result.content[0].text, /^R1\n\n<harness_tool_update>[\s\S]*t3/)

  // Batch 2 closes the group with the same [tool1, tool2, tool3] and hits 503:
  // must prove cleanly via `delivery.deliveredKnownTools ?? handoff.knownTools` and preserve t3 in verifiedToolSnapshot.
  const m2 = [
    ...m1,
    { id: 'a2', role: 'assistant', source: { kind: 'model', provider: 'antigravity-acp' }, content: [call2] },
    { id: 'tr2', role: 'tool', toolCallId: call2.id, content: [{ type: 'text', text: 'R2' }] },
  ]
  await assert.rejects(
    () => collect(runtime.stream({ model: 'gemini-4-argon', sessionId: sid, tools: [tool1, tool2, tool3], messages: m2 })),
    /503/,
  )
  assert.equal(seenPrompts.length, 1)
  assert.deepEqual(wireCalls[1].result.content, [{ type: 'text', text: 'R2' }])
  const conv = runtime.conversations.get(sid)
  assert.ok(conv.verifiedToolSnapshot?.knownTools?.t3, 'Batch 2 proof must preserve Batch 1 knownTools (t3)')

  // Retry completes cleanly without re-running tools or duplicating t3.
  const rFinal = await collect(runtime.stream({ model: 'gemini-4-argon', sessionId: sid, tools: [tool1, tool2, tool3], messages: m2 }))
  assert.equal(rFinal.at(-1)?.reason.kind, 'stop')
  assert.equal(textFromChunks(rFinal), 'SPLIT_GROUP_DONE')
  assert.equal(wireCalls.length, 2)
  assert.equal(seenPrompts.at(-1).includes('<harness_tool_update>'), false)
  assert.equal(conv.liveDirty, false)
  const cp = runtime.captureCheckpoint(sid, cleanAnchor(rFinal, 'a3'))
  assert.ok(cp, 'split group must capture clean checkpoint')
  assert.ok(cp.knownTools.t3, 'checkpoint must preserve Batch 1 knownTools (t3)')

  // Turn 2 must hit live_fast without re-emitting t3.
  const rNext = await collect(
    runtime.stream({
      model: 'gemini-4-argon',
      sessionId: sid,
      tools: [tool1, tool2, tool3],
      messages: [...m2, makeOwnAssistant('a3', rFinal), { id: 'u2', role: 'user', content: [{ type: 'text', text: 'next clean' }] }],
    }),
  )
  assert.equal(rNext.at(-1)?.reason.kind, 'stop')
  assert.equal(seenPrompts.length, 3)
  assert.equal(seenPrompts[2], 'next clean')
})

test('DP4: routing exception, pre-delivery abort, and failed deliverToolResult leave delivered=false, skip promotion, respect baseInvalidated, roll back knownTools, and avoid duplicates on recovery', async (t) => {
  const toolA = { name: 'alpha', description: 'A', parameters: { type: 'object' } }
  const toolB = { name: 'beta', description: 'B', parameters: { type: 'object' } }

  // 5a. Routing exception (circular schema in consumeToolDelta) with proofMismatch.baseInvalidated === true:
  //     must leave delivered=false, skip verifyAndPromoteDeliveredToolBatch AND promoteVerifiedToolSnapshot,
  //     keep verifiedToolSnapshot === undefined even with a real promotable preToolSnapshot, and roll knownTools back.
  {
    const c0 = { id: 'agy-route-base', name: 'alpha', argumentsJson: '{"step":0}' }
    const c1 = { id: 'agy-route-err', name: 'alpha', argumentsJson: '{"step":1}' }
    const { runtime } = makeDp4ProofRuntime(t, async (_p, text, execId, h) => {
      h.insertUser(execId, text)
      h.insertPlanner(execId, { toolCalls: [c0] })
      await h.runTool(execId, c0)
      h.insertPlanner(execId, { toolCalls: [c1] })
      const r1 = await h.runTool(execId, c1)
      if (r1.result?.isError) {
        h.finishActivePrompt('cancelled')
        return
      }
      h.insertPlanner(execId, { response: 'OK' })
      h.emitText('OK')
      h.finishActivePrompt('end_turn')
    })
    const sid = 'S-DP4-ROUTE-ERR'
    const u1 = { id: 'u1', role: 'user', content: [{ type: 'text', text: 'park' }] }
    const r0 = await collect(runtime.stream({ model: 'gemini-4-argon', sessionId: sid, tools: [toolA], messages: [u1] }))
    const tc0 = r0.find((c) => c.type === 'block-end' && c.block.type === 'tool-call')?.block
    const m0 = [
      u1,
      { id: 'a0', role: 'assistant', source: { kind: 'model', provider: 'antigravity-acp' }, content: [tc0] },
      { id: 'tr0', role: 'tool', toolCallId: tc0.id, content: [{ type: 'text', text: 'BASE_OK' }] },
    ]
    const r1 = await collect(runtime.stream({ model: 'gemini-4-argon', sessionId: sid, tools: [toolA], messages: m0 }))
    const tc1 = r1.find((c) => c.type === 'block-end' && c.block.type === 'tool-call')?.block
    const conv = runtime.conversations.get(sid)
    assert.notEqual(conv.verifiedToolSnapshot, undefined)
    assert.ok(conv.parkedHandoff.preToolSnapshot.cursors.lastStepIdx >= 0)
    assert.ok(conv.parkedHandoff.preToolSnapshot.wirePrefixKeys.length >= 2)
    assert.ok((conv.parkedHandoff.preToolSnapshot.batchToolCallIds?.length ?? 0) > 0)
    // Clear verifiedToolSnapshot and mark proofMismatch.baseInvalidated = true alongside a circular schema in consumeToolDelta.
    conv.verifiedToolSnapshot = undefined
    conv.parkedHandoff = {
      ...conv.parkedHandoff,
      proofMismatch: { reason: 'synthetic_base_invalidated', baseInvalidated: true },
    }
    const circularSchema = { type: 'object' }
    circularSchema.self = circularSchema
    const toolCircular = { name: 'gamma_circ', description: 'C', parameters: circularSchema }
    const promoteBatchSpy = t.mock.method(runtime, 'verifyAndPromoteDeliveredToolBatch')
    const promoteSnapSpy = t.mock.method(runtime, 'promoteVerifiedToolSnapshot')
    try {
      await assert.rejects(
        () =>
          collect(
            runtime.stream({
              model: 'gemini-4-argon',
              sessionId: sid,
              tools: [toolA, toolB, toolCircular],
              messages: [
                ...m0,
                { id: 'a1', role: 'assistant', source: { kind: 'model', provider: 'antigravity-acp' }, content: [tc1] },
                { id: 'tr1', role: 'tool', toolCallId: tc1.id, content: [{ type: 'text', text: 'OK' }] },
              ],
            }),
          ),
        /Antigravity provider failure/,
      )
      assert.equal(promoteBatchSpy.mock.callCount(), 0, 'routing exception must skip verifyAndPromoteDeliveredToolBatch')
      assert.equal(promoteSnapSpy.mock.callCount(), 0, 'baseInvalidated=true must not call promoteVerifiedToolSnapshot')
    } finally {
      promoteBatchSpy.mock.restore()
      promoteSnapSpy.mock.restore()
    }
    assert.equal(conv.verifiedToolSnapshot, undefined, 'baseInvalidated=true must never promote preSnapshot')
    assert.equal(conv.session?.knownTools?.has('beta'), false, 'failed routing must roll back mutated knownTools')
    assert.ok(conv.session?.knownTools?.has('alpha'))
  }

  // 5a-companion. Hung cancel during mid-handoff routing error must wait for promptSettled timeout and isolate conv.session.
  {
    const c0 = { id: 'agy-route-hung-base', name: 'alpha', argumentsJson: '{"step":0}' }
    const c1 = { id: 'agy-route-hung-err', name: 'alpha', argumentsJson: '{"step":1}' }
    const { runtime } = makeDp4ProofRuntime(t, async (_p, text, execId, h) => {
      h.insertUser(execId, text)
      h.insertPlanner(execId, { toolCalls: [c0] })
      await h.runTool(execId, c0)
      h.insertPlanner(execId, { toolCalls: [c1] })
      const r1 = await h.runTool(execId, c1)
      if (r1.result?.isError) {
        // Simulate hung cancel: never settle activePrompt after routing failure.
        return
      }
      h.insertPlanner(execId, { response: 'OK' })
      h.emitText('OK')
      h.finishActivePrompt('end_turn')
    })
    const sid = 'S-DP4-ROUTE-ERR-HUNG'
    const u1 = { id: 'u1', role: 'user', content: [{ type: 'text', text: 'park hung' }] }
    const r0 = await collect(runtime.stream({ model: 'gemini-4-argon', sessionId: sid, tools: [toolA], messages: [u1] }))
    const tc0 = r0.find((c) => c.type === 'block-end' && c.block.type === 'tool-call')?.block
    const m0 = [
      u1,
      { id: 'a0', role: 'assistant', source: { kind: 'model', provider: 'antigravity-acp' }, content: [tc0] },
      { id: 'tr0', role: 'tool', toolCallId: tc0.id, content: [{ type: 'text', text: 'BASE_OK' }] },
    ]
    const r1 = await collect(runtime.stream({ model: 'gemini-4-argon', sessionId: sid, tools: [toolA], messages: m0 }))
    const tc1 = r1.find((c) => c.type === 'block-end' && c.block.type === 'tool-call')?.block
    const conv = runtime.conversations.get(sid)
    const circularSchema = { type: 'object' }
    circularSchema.self = circularSchema
    const toolCircular = { name: 'gamma_circ', description: 'C', parameters: circularSchema }
    await assert.rejects(
      () =>
        collect(
          runtime.stream({
            model: 'gemini-4-argon',
            sessionId: sid,
            tools: [toolA, toolB, toolCircular],
            messages: [
              ...m0,
              { id: 'a1', role: 'assistant', source: { kind: 'model', provider: 'antigravity-acp' }, content: [tc1] },
              { id: 'tr1', role: 'tool', toolCallId: tc1.id, content: [{ type: 'text', text: 'OK' }] },
            ],
          }),
        ),
      /Antigravity provider failure/,
    )
    assert.equal(conv.session, undefined, 'hung cancel during mid-handoff routing error must isolate session')
  }

  // 5b. Pre-delivery abort leaves delivered=false, skips promotion, rolls knownTools back, and re-emits delta on pre-delta catalog recovery.
  {
    const c1 = { id: 'agy-abort-1', name: 'alpha', argumentsJson: '{}' }
    let turnPromptCount = 0
    const { runtime, seenPrompts } = makeDp4ProofRuntime(t, async (promptNum, text, execId, h) => {
      turnPromptCount++
      h.insertUser(execId, text)
      if (promptNum === 1) {
        h.insertPlanner(execId, { response: 'INIT_OK' })
        h.emitText('INIT_OK')
        h.finishActivePrompt('end_turn')
      } else if (promptNum === 2) {
        h.insertPlanner(execId, { toolCalls: [c1] })
        await h.runTool(execId, c1)
        h.insertPlanner(execId, { response: 'ABORT_RECOVERED_OK' })
        h.emitText('ABORT_RECOVERED_OK')
        h.finishActivePrompt('end_turn')
      } else {
        h.insertPlanner(execId, { response: 'ABORT_TURN3_OK' })
        h.emitText('ABORT_TURN3_OK')
        h.finishActivePrompt('end_turn')
      }
    })
    const sid = 'S-DP4-PRE-ABORT'
    const u0 = { id: 'u0', role: 'user', content: [{ type: 'text', text: 'init clean' }] }
    const r0 = await collect(runtime.stream({ model: 'gemini-4-argon', sessionId: sid, tools: [toolA], messages: [u0] }))
    const a0 = makeOwnAssistant('a0', r0)
    const u1 = { id: 'u1', role: 'user', content: [{ type: 'text', text: 'park for abort' }] }
    const r1 = await collect(runtime.stream({ model: 'gemini-4-argon', sessionId: sid, tools: [toolA], messages: [u0, a0, u1] }))
    const tc1 = r1.find((c) => c.type === 'block-end' && c.block.type === 'tool-call')?.block
    const conv = runtime.conversations.get(sid)
    const cleanCountBefore = conv.verifiedToolSnapshot?.wirePrefixKeys?.length ?? 0
    const ac = new AbortController()
    const origDeliver = AcpTurn.prototype.deliverToolResult
    const deliverSpy = t.mock.method(AcpTurn.prototype, 'deliverToolResult', function (...args) {
      return origDeliver.apply(this, args)
    })
    const promoteSpy = t.mock.method(runtime, 'verifyAndPromoteDeliveredToolBatch')
    const origLaunch = runtime.launchPromptSegment
    const launchSpy = t.mock.method(runtime, 'launchPromptSegment', function (...args) {
      ac.abort()
      return origLaunch.apply(this, args)
    })
    const msgs = [
      u0,
      a0,
      u1,
      { id: 'a1', role: 'assistant', source: { kind: 'model', provider: 'antigravity-acp' }, content: [tc1] },
      { id: 'tr1', role: 'tool', toolCallId: tc1.id, content: [{ type: 'text', text: 'OK' }] },
    ]
    try {
      const promoteCountBefore = promoteSpy.mock.callCount()
      const resAbort = await collect(
        runtime.stream({
          model: 'gemini-4-argon',
          sessionId: sid,
          signal: ac.signal,
          tools: [toolA, toolB],
          messages: [...msgs, { id: 'u-steer', role: 'user', content: [{ type: 'text', text: 'steer before abort' }] }],
        }),
      )
      assert.equal(resAbort.at(-1)?.reason.kind, 'aborted')
      assert.equal(deliverSpy.mock.callCount(), 0, 'pre-delivery abort must not call deliverToolResult')
      assert.equal(promoteSpy.mock.callCount(), promoteCountBefore, 'pre-delivery abort must skip promotion')
      assert.equal(conv.verifiedToolSnapshot?.wirePrefixKeys?.length ?? 0, cleanCountBefore, 'pre-delivery abort must not advance verifiedToolSnapshot')

      // Recover on next turn via forked pre-delta catalog -> toolB must be re-emitted cleanly once!
      const rec = await collect(
        runtime.stream({
          model: 'gemini-4-argon',
          sessionId: sid,
          tools: [toolA, toolB],
          messages: [...msgs, { id: 'u2', role: 'user', content: [{ type: 'text', text: 'recover after abort' }] }],
        }),
      )
      assert.equal(rec.at(-1)?.reason.kind, 'stop')
      assert.equal(turnPromptCount, 3)
      assert.match(seenPrompts.at(-1), /<harness_tool_update>[\s\S]*beta/)
      assert.match(seenPrompts.at(-1), /recover after abort/)
    } finally {
      launchSpy.mock.restore()
      deliverSpy.mock.restore()
      promoteSpy.mock.restore()
    }
  }

  // 5c. Failed deliverToolResult leaves delivered=false, skips promotion, preserves baseInvalidated, isolates session,
  //     and fresh session recovery advertises current tools natively with ZERO duplicate <harness_tool_update>.
  {
    const c0 = { id: 'agy-fail-base', name: 'alpha', argumentsJson: '{"step":0}' }
    const c1 = { id: 'agy-fail-deliv', name: 'alpha', argumentsJson: '{"step":1}' }
    const { runtime, seenPrompts } = makeDp4ProofRuntime(t, async (promptNum, text, execId, h) => {
      h.insertUser(execId, text)
      if (promptNum === 1) {
        h.insertPlanner(execId, { toolCalls: [c0] })
        await h.runTool(execId, c0)
        h.insertPlanner(execId, { toolCalls: [c1] })
        await h.callMcpTool(c1, { recordStep: false })
      } else {
        h.insertPlanner(execId, { response: 'FRESH_SESSION_OK' })
        h.emitText('FRESH_SESSION_OK')
        h.finishActivePrompt('end_turn')
      }
    })
    const sid = 'S-DP4-DELIV-FAIL'
    const u1 = { id: 'u1', role: 'user', content: [{ type: 'text', text: 'park fail' }] }
    const r0 = await collect(runtime.stream({ model: 'gemini-4-argon', sessionId: sid, tools: [toolA], messages: [u1] }))
    const tc0 = r0.find((c) => c.type === 'block-end' && c.block.type === 'tool-call')?.block
    const m0 = [
      u1,
      { id: 'a0', role: 'assistant', source: { kind: 'model', provider: 'antigravity-acp' }, content: [tc0] },
      { id: 'tr0', role: 'tool', toolCallId: tc0.id, content: [{ type: 'text', text: 'BASE_OK' }] },
    ]
    const r1 = await collect(runtime.stream({ model: 'gemini-4-argon', sessionId: sid, tools: [toolA], messages: m0 }))
    const tc1 = r1.find((c) => c.type === 'block-end' && c.block.type === 'tool-call')?.block
    const conv = runtime.conversations.get(sid)
    const firstSid = conv.session.sessionId
    assert.notEqual(conv.verifiedToolSnapshot, undefined)
    assert.ok(conv.parkedHandoff.preToolSnapshot.cursors.lastStepIdx >= 0)
    assert.ok(conv.parkedHandoff.preToolSnapshot.wirePrefixKeys.length >= 2)
    assert.ok((conv.parkedHandoff.preToolSnapshot.batchToolCallIds?.length ?? 0) > 0)
    conv.verifiedToolSnapshot = undefined
    conv.parkedHandoff = {
      ...conv.parkedHandoff,
      proofMismatch: { reason: 'preexisting_invalidated', baseInvalidated: true },
    }
    const deliverFailSpy = t.mock.method(AcpTurn.prototype, 'deliverToolResult', () => false)
    const promoteBatchSpy = t.mock.method(runtime, 'verifyAndPromoteDeliveredToolBatch')
    const promoteSnapSpy = t.mock.method(runtime, 'promoteVerifiedToolSnapshot')
    const msgs = [
      ...m0,
      { id: 'a1', role: 'assistant', source: { kind: 'model', provider: 'antigravity-acp' }, content: [tc1] },
      { id: 'tr1', role: 'tool', toolCallId: tc1.id, content: [{ type: 'text', text: 'OK' }] },
    ]
    try {
      await assert.rejects(
        () =>
          collect(
            runtime.stream({
              model: 'gemini-4-argon',
              sessionId: sid,
              tools: [toolA, toolB],
              messages: msgs,
            }),
          ),
        /handoff became unavailable/,
      )
      assert.equal(promoteBatchSpy.mock.callCount(), 0, 'failed deliverToolResult must skip promotion')
      assert.equal(promoteSnapSpy.mock.callCount(), 0, 'baseInvalidated=true must not call promoteVerifiedToolSnapshot')
      assert.equal(conv.verifiedToolSnapshot, undefined, 'baseInvalidated=true must not promote preSnapshot')
      assert.equal(conv.session, undefined, 'failed delivery must isolate session')
    } finally {
      deliverFailSpy.mock.restore()
      promoteBatchSpy.mock.restore()
      promoteSnapSpy.mock.restore()
    }

    // Recovery opens a fresh session advertising [toolA, toolB] natively -> ZERO <harness_tool_update> notices!
    const rFresh = await collect(
      runtime.stream({
        model: 'gemini-4-argon',
        sessionId: sid,
        tools: [toolA, toolB],
        messages: msgs,
      }),
    )
    assert.equal(rFresh.at(-1)?.reason.kind, 'stop')
    assert.notEqual(conv.session?.sessionId, firstSid)
    assert.ok(conv.session?.advertisedToolDigests?.has('beta'))
    assert.equal(seenPrompts.at(-1).includes('<harness_tool_update>'), false, 'fresh session must not emit duplicate <harness_tool_update>')
  }
})
