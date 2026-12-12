import assert from 'node:assert/strict'
import { existsSync, mkdirSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { test } from 'node:test'
import { AcpProcess } from '../src/acp-process.ts'
import { claimLiveSession, hasAnyLiveSessionOwner, releaseLiveSession } from '../src/session-db.ts'
import { makeRuntime } from './helpers/runtime.mjs'

function delayCreationReply(t) {
  const created = Promise.withResolvers()
  const release = Promise.withResolvers()
  const newSession = AcpProcess.prototype.newSession
  const hook = t.mock.method(AcpProcess.prototype, 'newSession', async function (...args) {
    const result = await newSession.apply(this, args)
    created.resolve({ sid: result.sessionId, exited: this.exited })
    await release.promise
    return result
  })
  return {
    created: created.promise,
    release() {
      hook.mock.restore()
      release.resolve()
    },
  }
}

test('dispose joins a delayed warmup reply without publishing models or leaking the probe', { timeout: 10_000 }, async (t) => {
  let modelCallbacks = 0
  const { runtime, home } = makeRuntime(t, { onModelsChanged: () => modelCallbacks++ })
  const reply = delayCreationReply(t)
  const warmup = assert.rejects(runtime.warmup({ force: true }), /disposed/i)
  const { sid, exited } = await reply.created
  const db = join(home, 'agy', 'conversations', sid + '.db')
  const before = modelCallbacks
  assert.ok(existsSync(db))
  let disposed = false
  const disposing = runtime.dispose().then(() => { disposed = true })
  try {
    await exited
    await new Promise((resolve) => setImmediate(resolve))
    assert.equal(disposed, false, 'child exit alone cannot complete disposal')
  } finally {
    reply.release()
  }
  await Promise.all([disposing, warmup])
  assert.equal(modelCallbacks, before)
  assert.equal(hasAnyLiveSessionOwner(home, sid), false)
  assert.equal(existsSync(db), false)
})

test('creation replies after shutdown clean only disposable sessions', { timeout: 15_000 }, async (t) => {
  for (const mode of ['stream', 'warmup', 'preserve']) {
    const { runtime, home } = makeRuntime(t)
    const reply = delayCreationReply(t)
    const opening = mode === 'warmup' ? runtime.warmup({ force: true }) : runtime.stream({
      model: 'gemini-4-argon', sessionId: 'late-open',
      messages: [{ id: 'u', role: 'user', content: [{ type: 'text', text: 'hello' }] }],
    }).next()
    const rejected = assert.rejects(opening, /disposed/i)
    const { sid, exited } = await reply.created
    const db = join(home, 'agy', 'conversations', sid + '.db')
    assert.ok(existsSync(db))
    try {
      t.mock.timers.enable({ apis: ['setTimeout'] })
      const closing = runtime.dispose({ preserveArtifacts: mode !== 'stream' })
      await exited
      t.mock.timers.tick(5_000)
      await closing
    } finally {
      t.mock.timers.reset()
      reply.release()
    }
    await rejected
    assert.equal(hasAnyLiveSessionOwner(home, sid), false, mode)
    assert.equal(existsSync(db), mode === 'preserve', mode)
  }
})

test('dispose bounds hung preflight/starting/warmup with one shared budget and blocks late publication/claims', async (t) => {
  t.mock.timers.enable({ apis: ['setTimeout'] })
  const versionEntered = Promise.withResolvers()
  const releaseVersion = Promise.withResolvers()
  let modelCallbacks = 0
  const { runtime, home } = makeRuntime(t, {
    runCommand: async (argv) => {
      if (argv.includes('--version')) {
        versionEntered.resolve()
        await releaseVersion.promise
      }
      return { code: 0, stdout: '1.5.29\n', stderr: '' }
    },
    onModelsChanged: () => {
      modelCallbacks++
    },
  })

  const warmAssertion = assert.rejects(() => runtime.warmup({ force: true }), /disposed/i)
  await versionEntered.promise

  let disposed = false
  const disposePromise = runtime.dispose({ preserveArtifacts: false }).then(() => {
    disposed = true
  })
  t.mock.timers.tick(4_999)
  await new Promise((resolve) => setImmediate(resolve))
  assert.equal(disposed, false, 'dispose must wait for in-flight preflight/warmup within budget')

  // One 5s bounded budget must settle hung preflight+starting+warmup without stacking timeouts.
  t.mock.timers.tick(1)
  await disposePromise
  assert.equal(disposed, true)
  assert.equal(runtime.lifecycle, 'disposed')

  // Release hung runCommand after dispose completed: must not prepareHome, claim, or publish.
  releaseVersion.resolve()
  await warmAssertion
  assert.equal(runtime.preflight, undefined)
  assert.equal(existsSync(join(home, 'pids', String(process.pid))), false)
  assert.equal(modelCallbacks, 0)
})

test('ensureProcess re-entrant dispose inside onModelsChanged does not leak process or set ready', async (t) => {
  const { runtime } = makeRuntime(t, {
    env: { FAKE_AGY_IMAGE: '0' },
    onModelsChanged: () => {
      void runtime.dispose({ preserveArtifacts: false })
    },
  })

  await assert.rejects(() => runtime.ensureProcess(), /disposed/i)
  await runtime.dispose({ preserveArtifacts: false })
  assert.equal(runtime.process, undefined)
  assert.equal(runtime.state, 'idle')
  assert.equal(runtime.sweeper, undefined)
})

test('warmup SessionBlockedError during dispose preserves other owner artifacts', async (t) => {
  const { runtime, home } = makeRuntime(t)
  const blockedSid = 's-other-owner-probe'
  const otherOwner = 'deadbeefdeadbeef'
  const convDir = join(home, 'agy', 'conversations')
  mkdirSync(convDir, { recursive: true })
  const dbPath = join(convDir, `${blockedSid}.db`)
  writeFileSync(dbPath, 'other-owner-db')
  assert.equal(claimLiveSession(home, blockedSid, otherOwner), true)

  const origNew = AcpProcess.prototype.newSession
  const hook = t.mock.method(AcpProcess.prototype, 'newSession', async function (p, l, to) {
    const res = await origNew.call(this, p, l, to)
    void runtime.dispose({ preserveArtifacts: false })
    return { ...res, sessionId: blockedSid }
  })
  try {
    await assert.rejects(() => runtime.warmup({ force: true }), /Could not claim/)
    await runtime.dispose({ preserveArtifacts: false })
    assert.equal(existsSync(dbPath), true, 'blocked session DB owned by another owner must not be deleted')
    assert.equal(hasAnyLiveSessionOwner(home, blockedSid), true)
  } finally {
    hook.mock.restore()
    releaseLiveSession(home, blockedSid, otherOwner)
  }
})
