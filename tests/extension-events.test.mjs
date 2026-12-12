import assert from 'node:assert/strict'
import { test } from 'node:test'
import { spawn } from 'node:child_process'
import { copyFileSync, existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, symlinkSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join } from 'node:path'
import { PassThrough, Writable } from 'node:stream'
import { DatabaseSync } from 'node:sqlite'
import { fileURLToPath } from 'node:url'
import {
  buildSessionProjection,
  convertToLlm,
  initTheme,
  SessionManager,
} from '@earendil-works/pi-coding-agent'
import extension from '../index.ts'
import {
  computeBranchPayloadDigest,
  computeCheckpointProjectionDigest,
  messagePrefixKey,
  splitSystem,
} from '../src/history.ts'
import { requestMessages } from '../src/pi-stream.ts'
import { AntigravityRuntime } from '../src/runtime.ts'
import { binaryFingerprint } from '../src/preflight.ts'
import { QuotaReader } from '../src/quota.ts'
import { quotaForModel } from '../src/quota-match.ts'
import { formatQuotaStatus } from '../src/format.ts'
import { claimLiveSession, releaseLiveSession } from '../src/session-db.ts'
import { digest } from '../src/util.ts'

const provider = 'antigravity-acp'
const tick = () => new Promise((resolve) => setImmediate(resolve))

const LIVE_CATALOG = [
  { id: 'gemini-4-neon', name: 'Gemini 4 Neon' },
  { id: 'gemini-4-carbon', name: 'Gemini 4 Carbon' },
  { id: 'gemini-4-argon', name: 'Gemini 4 Argon' },
  { id: 'gemini-4-hydrogen', name: 'Gemini 4 Hydrogen' },
  { id: 'gemini-pro-orchestrator-neon', name: 'Orchestrator (Neon)' },
  { id: 'gemini-pro-orchestrator', name: 'Orchestrator (Carbon)' },
  { id: 'gemini-pro-orchestrator-argon', name: 'Orchestrator (Argon)' },
  { id: 'gemini-3.8-flash', name: 'Gemini 3.8 Flash' },
  { id: 'claude-opus-5-5', name: 'Claude Opus 5.5' },
  { id: 'claude-sonnet-5-5', name: 'Claude Sonnet 5.5' },
  { id: 'gpt-oss-120b-medium', name: 'GPT-OSS 120B (Medium)' },
]

// Matches real `agy 1.5.23 usage --output-format json` schema and group descriptions.
const liveGroups = (claudeRemaining = 0.1, resetTime = '2030-01-01T00:00:00Z') => [
  {
    name: 'Gemini Models',
    description:
      'Models within this group: Gemini 4 Neon, Gemini 4 Carbon, Gemini 4 Argon, Gemini 4 Hydrogen, Orchestrator (Neon), Orchestrator (Carbon), Orchestrator (Argon), Gemini 3.8 Flash',
    buckets: [
      { id: 'gemini-5h', window: '5h', remainingFraction: 0.8, resetTime },
    ],
  },
  {
    name: 'Claude and GPT models',
    description:
      'Models within this group: Claude Opus 5.5, Claude Sonnet 5.5, GPT-OSS 120B',
    buckets: [
      {
        id: '3p-weekly',
        window: 'weekly',
        remainingFraction: claudeRemaining,
        resetTime,
      },
    ],
  },
]

const snapshot = (
  claudeRemaining = 0.1,
  resetTime = '2030-01-01T00:00:00Z',
) => ({
  status: 'ok',
  updatedAt: new Date().toISOString(),
  groups: liveGroups(claudeRemaining, resetTime),
})

const usageOutput = (items) => ({
  code: 0,
  stderr: '',
  stdout: JSON.stringify({
    command: {
      data: {
        groups: items.map((g) => ({
          name: g.name,
          description: g.description ?? '',
          buckets: g.buckets.map((b) => ({
            id: b.id,
            name: b.name ?? '',
            window: b.window,
            remaining_fraction: b.remainingFraction,
            reset_time: b.resetTime ?? '',
            disabled: b.disabled,
          })),
        })),
      },
    },
  }),
})

function restoreEnv(key, value) {
  delete process.env[key]
  Object.assign(
    process.env,
    ...[value].filter((v) => v !== undefined).map((v) => ({ [key]: v })),
  )
}

function isolateHome(t) {
  const home = mkdtempSync(join(tmpdir(), 'pi-events-'))
  // Seed tier so explicit quota commands test QuotaReader without triggering ACP warmup.
  writeFileSync(
    join(home, 'catalog.json'),
    JSON.stringify({ tier: { name: 'Google AI Pro' } }),
  )
  const prevHome = process.env.PI_AGY_HOME
  const prevCommand = process.env.PI_AGY_COMMAND
  const prevDisplay = process.env.PI_AGY_QUOTA_DISPLAY
  process.env.PI_AGY_HOME = home
  process.env.PI_AGY_COMMAND = process.execPath
  delete process.env.PI_AGY_QUOTA_DISPLAY
  t.after(() => {
    restoreEnv('PI_AGY_HOME', prevHome)
    restoreEnv('PI_AGY_COMMAND', prevCommand)
    restoreEnv('PI_AGY_QUOTA_DISPLAY', prevDisplay)
    rmSync(home, { recursive: true, force: true })
  })
  return home
}

function mountExtension(t, options = {}) {
  const handlers = new Map()
  const registrations = []
  const notices = []
  const statuses = []
  let command
  const onRegister = options.onRegister ?? (() => {})
  extension(
    {
      registerProvider(_name, definition) {
        registrations.push(definition)
        onRegister()
      },
      registerCommand(_name, definition) {
        command = definition
      },
      on(event, handler) {
        handlers.set(event, handler)
      },
    },
    {
      requireDoorstop: false,
      runCommand: options.runCommand,
      spawnAcp: options.spawnAcp,
      quotaNow: options.quotaNow,
      createRuntime: options.createRuntime,
    },
  )
  const ctx = {
    sessionManager: { getSessionId: () => 'events-session' },
    hasUI: true,
    model: options.model ?? {
      provider,
      id: 'claude-opus-5-5',
      name: 'Claude Opus 5.5',
    },
    ui: {
      setStatus(key, text) {
        assert.equal(key, provider)
        statuses.push(text)
      },
      notify(text, level) {
        notices.push({ text, level })
      },
    },
  }
  t.after(async () => {
    await handlers.get('session_shutdown')({}, ctx)
  })
  return { handlers, registrations, command, ctx, statuses, notices }
}

function harness(t, options = {}) {
  isolateHome(t)
  return mountExtension(t, options)
}

test('refresh does not re-register and abort itself, forwards force/signal, and releases its guard after failure', async (t) => {
  let runtime
  let onRegister = () => {}
  const warn = t.mock.method(console, 'error', () => {})
  const warmup = t.mock.method(
    AntigravityRuntime.prototype,
    'warmup',
    async function () {
      runtime = this
      this.catalog.observe([
        { id: 'model', options: [{ value: 'live', name: 'Live' }] },
      ])
      this.host.log.warn('should not corrupt the TUI')
      this.host.onModelsChanged()
    },
  )
  const h = harness(t, { onRegister: () => onRegister() })
  const controller = new AbortController()
  onRegister = () => controller.abort()
  const refreshed = await h.registrations[0].refreshModels({
    allowNetwork: true,
    force: true,
    signal: controller.signal,
  })
  assert.equal(controller.signal.aborted, false)
  assert.equal(h.registrations.length, 1)
  assert.equal(refreshed[0].id, 'live')
  assert.deepEqual(warmup.mock.calls[0].arguments, [
    { force: true, signal: controller.signal },
  ])
  assert.equal(warn.mock.callCount(), 0)
  await h.registrations[0].refreshModels({
    signal: AbortSignal.abort(),
    force: true,
  })
  assert.equal(warmup.mock.callCount(), 1)
  t.mock.method(runtime, 'warmup', async () => {
    throw new Error('failed refresh')
  })
  await assert.rejects(
    h.registrations[0].refreshModels({ force: true }),
    /failed refresh/,
  )
  onRegister = () => {}
  runtime.host.onModelsChanged()
  assert.equal(h.registrations.length, 2)
})

test('lifecycle uses session-scoped light resets, cache warming stops only for this provider, and selecting models only reads fresh memory', async (t) => {
  let now = 1_000_000
  const scoped = t.mock.method(
    AntigravityRuntime.prototype,
    'resetConversation',
    async () => {},
  )
  const resetAll = t.mock.method(
    AntigravityRuntime.prototype,
    'resetConversations',
    async () => {},
  )
  const dispose = t.mock.method(
    AntigravityRuntime.prototype,
    'dispose',
    async () => {},
  )
  const runCommand = t.mock.fn(async () => usageOutput(liveGroups()))
  const h = harness(t, { runCommand, quotaNow: () => now })

  assert.deepEqual(h.handlers.get('cache_warming_decision')({}, h.ctx), {
    action: 'stop',
  })
  assert.equal(
    h.handlers.get('cache_warming_decision')(
      {},
      { ...h.ctx, model: { provider: 'anthropic', id: 'claude-sonnet-4' } },
    ),
    undefined,
  )
  assert.equal(
    h.handlers.get('cache_warming_decision')(
      {},
      { ...h.ctx, model: undefined },
    ),
    undefined,
  )
  assert.equal(h.handlers.get('session_before_compact'), undefined)

  await h.handlers.get('session_start')({ reason: 'startup' }, h.ctx)
  assert.equal(scoped.mock.callCount(), 0)
  await h.handlers.get('session_start')({ reason: 'resume' }, h.ctx)
  await h.handlers.get('session_tree')({}, h.ctx)
  await h.handlers.get('session_compact')({ willRetry: true }, h.ctx)
  assert.equal(scoped.mock.callCount(), 3)
  assert.deepEqual(
    scoped.mock.calls.map((c) => c.arguments),
    [
      ['events-session', { preserveArtifacts: true }],
      ['events-session', { preserveArtifacts: true }],
      ['events-session', { preserveArtifacts: true }],
    ],
  )
  assert.equal(resetAll.mock.callCount(), 0)
  assert.equal(dispose.mock.callCount(), 0)

  // Headless subagent session_start / model_select / session_shutdown does not clobber primary UI or dispose active runtime,
  // even when the primary UI session has no antigravity-acp conversation yet.
  const subCtx = {
    ...h.ctx,
    hasUI: false,
    sessionManager: { getSessionId: () => 'subagent-session' },
  }
  await h.handlers.get('session_start')({ reason: 'new' }, subCtx)
  h.handlers.get('model_select')({ model: { provider: 'other', id: 'other' } }, subCtx)
  await h.handlers.get('session_shutdown')({}, subCtx)
  assert.equal(dispose.mock.callCount(), 0)
  assert.equal(scoped.mock.callCount(), 5)
  assert.deepEqual(scoped.mock.calls[3].arguments, [
    'subagent-session',
    { preserveArtifacts: true },
  ])
  assert.deepEqual(scoped.mock.calls[4].arguments, ['subagent-session'])

  // Seed fresh in-memory cache via explicit /agy-acp quota command.
  await h.command.handler('quota', h.ctx)
  assert.equal(runCommand.mock.callCount(), 1)
  assert.equal(h.statuses.at(-1), 'AGY 90%')

  h.handlers.get('model_select')(
    { model: { provider: 'other', id: 'other' } },
    h.ctx,
  )
  assert.equal(h.statuses.at(-1), undefined)
  h.handlers.get('model_select')(
    { model: { provider, id: 'gemini-4-argon', name: 'Gemini 4 Argon' } },
    h.ctx,
  )
  assert.equal(h.statuses.at(-1), 'AGY 20%')

  const foreign = {
    ...h.ctx,
    model: {
      provider: 'anthropic',
      id: 'claude-opus-5-5',
      name: 'Claude Opus 5.5',
    },
  }
  h.handlers.get('model_select')({ model: foreign.model }, foreign)
  assert.equal(h.statuses.at(-1), undefined)
  const foreignStatusCount = h.statuses.length
  await h.command.handler('status', foreign)
  assert.equal(h.statuses.length, foreignStatusCount)

  // Expired TTL clears memory peek without starting a subprocess.
  now += 120_000
  h.handlers.get('model_select')({ model: h.ctx.model }, h.ctx)
  assert.equal(h.statuses.at(-1), undefined)
  await h.command.handler('status', h.ctx)
  assert.equal(runCommand.mock.callCount(), 1)

  await h.command.handler('reset', h.ctx)
  assert.equal(h.statuses.at(-1), undefined)
  assert.equal(dispose.mock.callCount(), 1)
})

test('settled checks are nonblocking, coalesced, deduplicate waterlines, and retarget across intra-provider model switches', async (t) => {
  let now = 1_000_000
  const pending = Promise.withResolvers()
  const runCommand = t.mock.fn(() => pending.promise)
  const h = harness(t, { runCommand, quotaNow: () => now })
  const settled = h.handlers.get('agent_settled')

  settled({}, { ...h.ctx, hasUI: false })
  assert.equal(runCommand.mock.callCount(), 0)
  assert.equal(settled({}, h.ctx), undefined)
  settled({}, h.ctx)
  assert.equal(runCommand.mock.callCount(), 1)
  assert.equal(h.statuses.length, 0)

  pending.resolve(usageOutput(liveGroups()))
  await tick()
  assert.equal(h.statuses.at(-1), 'AGY 90%')
  assert.equal(h.notices.length, 1)
  assert.equal(h.notices[0].level, 'warning')
  assert.match(h.notices[0].text, /Claude and GPT models/)
  assert.match(h.notices[0].text, /90% used/)

  const checkNotice = async (fraction, cycle, warnings) => {
    now += 120_000
    runCommand.mock.mockImplementationOnce(async () =>
      usageOutput(liveGroups(fraction, cycle)),
    )
    settled({}, h.ctx)
    await tick()
    assert.equal(h.notices.length, warnings)
  }
  await checkNotice(0.1, 'cycle-1', 2)
  await checkNotice(0.1, 'cycle-1', 2)
  await checkNotice(0.05, 'cycle-1', 3)
  await checkNotice(0.04, 'cycle-1', 3)
  await checkNotice(0.05, 'cycle-2', 4)

  // Intra-provider switch while background read is in flight updates the new model and skips stale warnings.
  now += 120_000
  const switched = Promise.withResolvers()
  runCommand.mock.mockImplementationOnce(() => switched.promise)
  const callsBeforeSwitch = runCommand.mock.callCount()
  settled({}, h.ctx)
  h.handlers.get('model_select')(
    { model: { provider, id: 'gemini-4-argon', name: 'Gemini 4 Argon' } },
    h.ctx,
  )
  assert.equal(runCommand.mock.callCount(), callsBeforeSwitch + 1)
  switched.resolve(usageOutput(liveGroups(0.1, 'cycle-3')))
  await tick()
  assert.equal(h.statuses.at(-1), 'AGY 20%')
  assert.equal(h.notices.length, 4)

  // Foreign active provider ignores settled quota queries.
  h.ctx.model = { provider: 'other', id: 'other' }
  const calls = runCommand.mock.callCount()
  settled({}, h.ctx)
  assert.equal(runCommand.mock.callCount(), calls)
})

test('late background results after foreign switch, reset, error, or shutdown cannot restore status or warn', async (t) => {
  let now = 1_000_000
  const runCommand = t.mock.fn()
  const h = harness(t, { runCommand, quotaNow: () => now })
  const expectNoUpdate = async (finish) => {
    const before = [h.statuses.length, h.notices.length]
    finish()
    await tick()
    assert.deepEqual([h.statuses.length, h.notices.length], before)
  }

  const foreignPending = Promise.withResolvers()
  runCommand.mock.mockImplementationOnce(() => foreignPending.promise)
  h.handlers.get('agent_settled')({}, h.ctx)
  h.handlers.get('model_select')({ model: { provider: 'other' } }, h.ctx)
  h.handlers.get('model_select')({ model: h.ctx.model }, h.ctx)
  await expectNoUpdate(() => foreignPending.resolve(usageOutput(liveGroups())))

  now += 120_000
  const newSessionPending = Promise.withResolvers()
  runCommand.mock.mockImplementationOnce(() => newSessionPending.promise)
  h.handlers.get('agent_settled')({}, h.ctx)
  await h.handlers.get('session_start')({ reason: 'new' }, h.ctx)
  h.handlers.get('model_select')({ model: h.ctx.model }, h.ctx)
  await expectNoUpdate(() =>
    newSessionPending.resolve(usageOutput(liveGroups())),
  )

  now += 120_000
  const resetPending = Promise.withResolvers()
  runCommand.mock.mockImplementationOnce(() => resetPending.promise)
  h.handlers.get('agent_settled')({}, h.ctx)
  await h.command.handler('reset', h.ctx)
  await expectNoUpdate(() => resetPending.resolve(usageOutput(liveGroups())))

  now += 120_000
  const cliErrorPending = Promise.withResolvers()
  runCommand.mock.mockImplementationOnce(() => cliErrorPending.promise)
  h.handlers.get('agent_settled')({}, h.ctx)
  await expectNoUpdate(() =>
    cliErrorPending.resolve({ code: 1, stdout: '', stderr: 'offline' }),
  )

  now += 120_000
  const rejectedPending = Promise.withResolvers()
  runCommand.mock.mockImplementationOnce(() => rejectedPending.promise)
  h.handlers.get('agent_settled')({}, h.ctx)
  await expectNoUpdate(() => rejectedPending.reject(new Error('offline')))

  now += 120_000
  const shutdownPending = Promise.withResolvers()
  runCommand.mock.mockImplementationOnce(() => shutdownPending.promise)
  h.handlers.get('agent_settled')({}, h.ctx)
  await h.handlers.get('session_shutdown')({}, h.ctx)
  await expectNoUpdate(() => shutdownPending.resolve(usageOutput(liveGroups())))

  const callsAfterShutdown = runCommand.mock.callCount()
  h.handlers.get('agent_settled')({}, h.ctx)
  assert.equal(runCommand.mock.callCount(), callsAfterShutdown)
})

const group = (name, remainingFraction, description = '', extraBuckets = []) => ({
  name,
  description,
  buckets: [{ id: name, window: '5h', remainingFraction }, ...extraBuckets],
})
const groups = (...items) => ({
  status: 'ok',
  updatedAt: '2030-01-01T00:00:00Z',
  groups: items,
})

test('quota selection covers live agy 1.5.23 catalog, multi-group minimums, qualifiers, and ambiguity rejection', () => {
  const liveSnapshot = snapshot()
  assert.deepEqual(
    LIVE_CATALOG.map((model) => formatQuotaStatus(liveSnapshot, model)),
    [
      'AGY 20%',
      'AGY 20%',
      'AGY 20%',
      'AGY 20%',
      'AGY 20%',
      'AGY 20%',
      'AGY 20%',
      'AGY 20%',
      'AGY 90%',
      'AGY 90%',
      'AGY 90%',
    ],
  )
  assert.equal(
    formatQuotaStatus(liveSnapshot, { id: 'gemini-4-argon', name: 'Gemini 4 Argon' }, 'remaining'),
    'AGY 80%',
  )
  assert.equal(
    formatQuotaStatus(liveSnapshot, { id: 'gpt-oss-120b-medium', name: 'GPT-OSS 120B (Medium)' }, 'remaining'),
    'AGY 10%',
  )
  assert.equal(
    formatQuotaStatus(liveSnapshot, { id: 'unknown' }),
    undefined,
  )
  assert.equal(
    quotaForModel(snapshot(0), { id: 'claude-opus-5-5' }).fraction,
    0,
  )
  assert.equal(
    formatQuotaStatus(snapshot(NaN), { id: 'claude-opus-5-5' }),
    undefined,
  )
  assert.equal(
    formatQuotaStatus({ ...liveSnapshot, status: 'error' }, { id: 'claude-opus-5-5' }),
    undefined,
  )

  // Picks lowest remaining window within the matched group.
  const multiWindow = groups(
    group('Gemini Models', 0.8, '', [
      { id: 'w', window: 'weekly', remainingFraction: 0.25 },
    ]),
  )
  assert.equal(
    formatQuotaStatus(multiWindow, { id: 'gemini-4-argon' }, 'remaining'),
    'AGY 25%',
  )

  // Multi-group governing minimum across shared umbrella + dedicated group in both directions.
  const dedicatedExhausted = groups(
    group('Gemini Models', 0.7, 'Models within this group: Gemini 4 Argon, Gemini 3.8 Flash'),
    group('Gemini 4 Argon Models', 0),
  )
  assert.equal(
    formatQuotaStatus(dedicatedExhausted, { id: 'gemini-4-argon' }, 'remaining'),
    'AGY 0%',
  )
  assert.equal(
    formatQuotaStatus(dedicatedExhausted, { id: 'gemini-3.8-flash', name: 'Gemini 3.8 Flash' }, 'remaining'),
    'AGY 70%',
  )
  assert.equal(quotaForModel(dedicatedExhausted, { id: 'gemini-2.5-pro' }), undefined)

  const sharedExhausted = groups(
    group('Gemini Models', 0, 'Models within this group: Gemini 4 Argon, Gemini 3.8 Flash'),
    group('Gemini 4 Argon Models', 0.8),
  )
  const sharedHit = quotaForModel(sharedExhausted, { id: 'gemini-4-argon', name: 'Gemini 4 Argon' })
  assert.equal(sharedHit.fraction, 0)
  assert.equal(sharedHit.group.name, 'Gemini Models')

  // Multi-group minimum for display-name-only orchestrator listed in two explicit pools.
  const orchestratorSplit = groups(
    group('Gemini Models', 0.72, 'Models within this group: Gemini 4 Carbon, Orchestrator (Argon)'),
    group('Gemini 4 Argon Pool', 0, 'Models within this group: Gemini 4 Argon, Orchestrator (Argon)'),
  )
  assert.equal(
    formatQuotaStatus(orchestratorSplit, { id: 'gemini-pro-orchestrator-argon', name: 'Orchestrator (Argon)' }, 'remaining'),
    'AGY 0%',
  )

  // Issue #9 fixture without explicit lists: generic family fallback stays isolated from dedicated sibling group.
  const issue9 = groups(
    group('Gemini Models', 0.7),
    group('Claude and GPT models', 0.9),
    group('Gemini 4 Argon', 0),
  )
  assert.equal(formatQuotaStatus(issue9, { id: 'gemini-3.8-flash' }, 'remaining'), 'AGY 70%')
  assert.equal(formatQuotaStatus(issue9, { id: 'gemini-4-argon' }, 'remaining'), 'AGY 0%')

  // Closed explicit list excludes its group name; sibling suffixes and version boundaries never cross-match.
  const closedExplicit = groups(
    group('Gemini Pro', 0, 'Models within this group: Gemini 2.5 Pro'),
  )
  assert.equal(quotaForModel(closedExplicit, { id: 'gemini-3.8-pro' }), undefined)
  assert.equal(quotaForModel(closedExplicit, { id: 'gemini-pro' }), undefined)

  const dedicatedFlash = groups(
    group('Gemini Models', 0.7),
    group('Gemini 3.8 Flash', 0),
    group('GPT-OSS Models', 0.2),
  )
  assert.equal(
    formatQuotaStatus(dedicatedFlash, { id: 'gemini-3.8-flash-lite', name: 'Gemini 3.8 Flash Lite' }, 'remaining'),
    'AGY 70%',
  )
  assert.equal(formatQuotaStatus(dedicatedFlash, { id: 'gemini-3.8-flash-8b' }, 'remaining'), 'AGY 70%')
  assert.equal(formatQuotaStatus(dedicatedFlash, { id: 'gpt-oss-120b-medium' }, 'remaining'), 'AGY 20%')
  assert.equal(quotaForModel(dedicatedFlash, { id: 'gpt-5' }), undefined)

  // Qualifiers, thinking tags, dated suffixes, and ambiguous tie rejection.
  const incompatibleQualifier = groups(
    group('GPT-OSS 120B (High)', 0.1),
    group('Claude and GPT models', 0.9, 'Models within this group: Claude Opus 5.5 (Thinking), GPT-OSS 120B.'),
  )
  assert.equal(
    formatQuotaStatus(incompatibleQualifier, { id: 'gpt-oss-120b-medium', name: 'GPT-OSS 120B' }, 'remaining'),
    'AGY 90%',
  )
  assert.equal(
    formatQuotaStatus(incompatibleQualifier, { id: 'claude-opus-5-5-20260301', name: 'Claude Opus 5.5' }, 'remaining'),
    'AGY 90%',
  )

  const collidingQualifiers = groups(
    group('Claude Opus 5.5 (High)', 0.1),
    group('Claude Opus 5.5 (Low)', 0.8),
  )
  assert.equal(
    quotaForModel(collidingQualifiers, { id: 'claude-opus-5-5', name: 'Claude Opus 5.5' }),
    undefined,
  )

  const singleEffortCap = groups(
    group('Claude Opus 5.5 (High)', 0),
    group('Claude and GPT models', 0.9),
  )
  assert.equal(
    quotaForModel(singleEffortCap, {
      id: 'claude-opus-5-5',
      name: 'Claude Opus 5.5',
    }),
    undefined,
  )
  assert.equal(
    formatQuotaStatus(
      singleEffortCap,
      { id: 'claude-opus-5-5-high', name: 'Claude Opus 5.5 (High)' },
      'remaining',
    ),
    'AGY 0%',
  )
  assert.equal(
    formatQuotaStatus(
      singleEffortCap,
      { id: 'claude-sonnet-5-5', name: 'Claude Sonnet 5.5' },
      'remaining',
    ),
    'AGY 90%',
  )

  const explicitSharedWithEffortCap = groups(
    group(
      'Claude and GPT models',
      0.9,
      'Models within this group: Claude Opus 5.5, Claude Opus 4.6 (Thinking), Claude Sonnet 5.5',
    ),
    group('Claude Opus 5.5 (High)', 0),
    group('Claude Opus 4.6 (High)', 0),
  )
  assert.equal(
    quotaForModel(explicitSharedWithEffortCap, {
      id: 'claude-opus-5-5',
      name: 'Claude Opus 5.5',
    }),
    undefined,
  )
  assert.equal(
    quotaForModel(explicitSharedWithEffortCap, {
      id: 'claude-opus-4-6-thinking',
      name: 'Claude Opus 4.6 (Thinking)',
    }),
    undefined,
  )
  assert.equal(
    formatQuotaStatus(
      explicitSharedWithEffortCap,
      { id: 'claude-opus-5-5-high', name: 'Claude Opus 5.5 (High)' },
      'remaining',
    ),
    'AGY 0%',
  )
  assert.equal(
    formatQuotaStatus(
      explicitSharedWithEffortCap,
      { id: 'claude-sonnet-5-5', name: 'Claude Sonnet 5.5' },
      'remaining',
    ),
    'AGY 90%',
  )

  const exhaustedSharedThinking = groups(
    group(
      'Claude and GPT models',
      0,
      'Models within this group: Claude Opus 5.5, Claude Opus 4.6 (Thinking), Claude Sonnet 5.5',
    ),
    group('Claude Opus 4.6 (High)', 0.8),
  )
  assert.equal(
    formatQuotaStatus(
      exhaustedSharedThinking,
      { id: 'claude-opus-4-6-high', name: 'Claude Opus 4.6 (High)' },
      'remaining',
    ),
    'AGY 0%',
  )
  assert.equal(
    formatQuotaStatus(
      exhaustedSharedThinking,
      { id: 'claude-opus-4-6-thinking', name: 'Claude Opus 4.6 (High)' },
      'remaining',
    ),
    'AGY 0%',
  )
  assert.equal(
    formatQuotaStatus(
      exhaustedSharedThinking,
      {
        id: 'claude-opus-4-6-thinking-high',
        name: 'Claude Opus 4.6 (Thinking) (High)',
      },
      'remaining',
    ),
    'AGY 0%',
  )

  const conflictingEfforts = groups(
    group('GPT-OSS 120B (Medium)', 0.8),
    group('GPT-OSS 120B (High)', 0.1),
  )
  assert.equal(
    quotaForModel(conflictingEfforts, {
      id: 'gpt-oss-120b-medium',
      name: 'GPT-OSS 120B (High)',
    }),
    undefined,
  )

  const generationLineSized = groups(
    group('Gemini 3.8', 0),
    group('Gemini Models', 0.8),
  )
  assert.equal(
    formatQuotaStatus(
      generationLineSized,
      { id: 'gemini-3.8-flash-8b' },
      'remaining',
    ),
    'AGY 0%',
  )
  assert.equal(
    quotaForModel(groups(group('Gemini Models', 0.2), group('Gemini Models', 0.8)), { id: 'gemini-3.8-flash' }),
    undefined,
  )
  assert.equal(
    quotaForModel(groups(group('Gemini 3.8', 0.2), group('Gemini Flash', 0.8)), { id: 'gemini-3.8-flash' }),
    undefined,
  )
})

test('extra-low effort qualifiers match accurately without triggering thinking-mode fallback', () => {
  const sharedPool = groups(
    group(
      'Gemini Models',
      0.8,
      'Models within this group: Gemini 4 Argon',
    ),
  )
  assert.equal(
    formatQuotaStatus(sharedPool, { id: 'gemini-4-argon-extra-low' }),
    'AGY 20%',
  )
  assert.equal(
    formatQuotaStatus(sharedPool, { id: 'gemini-4-argon-extra_low' }),
    'AGY 20%',
  )
  assert.equal(
    formatQuotaStatus(sharedPool, {
      id: 'gemini-4-argon-extra-low',
      name: 'Gemini 4 Argon (Extra-Low)',
    }),
    'AGY 20%',
  )
  assert.equal(
    formatQuotaStatus(sharedPool, {
      id: 'gemini-4-argon-extra_low',
      name: 'Gemini 4 Argon (Extra-Low)',
    }),
    'AGY 20%',
  )

  // Dedicated (Extra-Low) pool isolates from (High) and does not masquerade as (Thinking).
  const effortCappedPools = groups(
    group('Gemini 4 Argon (Extra-Low)', 0.1),
    group('Gemini 4 Argon (High)', 0.8),
  )
  assert.equal(
    formatQuotaStatus(effortCappedPools, { id: 'gemini-4-argon-extra-low' }),
    'AGY 90%',
  )
  assert.equal(
    formatQuotaStatus(effortCappedPools, { id: 'gemini-4-argon-extra_low' }),
    'AGY 90%',
  )
  assert.equal(
    formatQuotaStatus(effortCappedPools, {
      id: 'gemini-4-argon',
      name: 'Gemini 4 Argon (Extra-Low)',
    }),
    'AGY 90%',
  )
  assert.equal(
    formatQuotaStatus(effortCappedPools, {
      id: 'gemini-4-argon-high',
      name: 'Gemini 4 Argon (High)',
    }),
    'AGY 20%',
  )
  assert.equal(
    quotaForModel(effortCappedPools, {
      id: 'gemini-4-argon',
      name: 'Gemini 4 Argon',
    }),
    undefined,
  )

  // Thinking-only model must not cross-match an (Extra-Low) effort-capped pool.
  const extraLowAndShared = groups(
    group('Gemini 4 Argon (Extra-Low)', 0.1),
    group('Gemini Models', 0.8),
  )
  assert.equal(
    quotaForModel(extraLowAndShared, {
      id: 'gemini-4-argon-thinking',
      name: 'Gemini 4 Argon (Thinking)',
    }),
    undefined,
  )

  // Conflicting extra-low vs low qualifiers reject cleanly as ambiguous.
  const extraLowAndLow = groups(
    group('Gemini 4 Argon (Extra-Low)', 0.1),
    group('Gemini 4 Argon (Low)', 0.8),
  )
  assert.equal(
    quotaForModel(extraLowAndLow, {
      id: 'gemini-4-argon-extra-low',
      name: 'Gemini 4 Argon (Low)',
    }),
    undefined,
  )
})

test('disabled zero-fraction buckets do not trigger AGY 100% status or low-quota warnings', async (t) => {
  let now = 1_000_000
  const responses = [
    usageOutput([
      {
        name: 'Gemini Models',
        description: 'Models within this group: Gemini 4 Argon',
        buckets: [
          {
            id: 'disabled-5h',
            window: '5h',
            disabled: true,
            remainingFraction: 0,
            resetTime: '2030-01-01T00:00:00Z',
          },
          {
            id: 'active-weekly',
            window: 'weekly',
            remainingFraction: 0.8,
            resetTime: '2030-01-01T00:00:00Z',
          },
        ],
      },
    ]),
    usageOutput([
      {
        name: 'Gemini Models',
        description: 'Models within this group: Gemini 4 Argon',
        buckets: [
          {
            id: 'disabled-only',
            window: '5h',
            disabled: true,
            remainingFraction: 0,
            resetTime: '2030-01-01T00:00:00Z',
          },
        ],
      },
    ]),
  ]
  let idx = 0
  const h = harness(t, {
    runCommand: async () => responses[idx++],
    quotaNow: () => now,
    model: { provider, id: 'gemini-4-argon', name: 'Gemini 4 Argon' },
  })

  h.handlers.get('agent_settled')({}, h.ctx)
  await tick()
  assert.equal(h.statuses.at(-1), 'AGY 20%')
  assert.equal(h.notices.length, 0)

  now += 120_000
  h.handlers.get('agent_settled')({}, h.ctx)
  await tick()
  assert.equal(h.statuses.at(-1), undefined)
  assert.equal(h.notices.length, 0)
})

test('agent_settled during reset or shutdown disposal skips quota reads and does not block replacement runtime', async (t) => {
  const resetDisposing = Promise.withResolvers()
  const shutdownDisposing = Promise.withResolvers()
  const realDispose = AntigravityRuntime.prototype.dispose
  const dispose = t.mock.method(AntigravityRuntime.prototype, 'dispose')
  dispose.mock.mockImplementationOnce(async function () {
    await realDispose.call(this)
    await resetDisposing.promise
  })
  const runCommand = t.mock.fn(async () => usageOutput(liveGroups()))
  const h = harness(t, { runCommand })

  const reset1 = h.command.handler('reset', h.ctx)
  const reset2 = h.command.handler('reset', h.ctx)
  assert.equal(dispose.mock.callCount(), 1)
  h.handlers.get('agent_settled')({}, h.ctx)
  await tick()
  assert.equal(runCommand.mock.callCount(), 0)
  assert.equal(h.statuses.at(-1), undefined)
  assert.equal(h.notices.length, 0)

  resetDisposing.resolve()
  await Promise.all([reset1, reset2])
  h.handlers.get('agent_settled')({}, h.ctx)
  await tick()
  assert.equal(runCommand.mock.callCount(), 1)
  assert.equal(h.statuses.at(-1), 'AGY 90%')
  assert.deepEqual(
    h.notices.map((n) => n.level),
    ['info', 'info', 'warning'],
  )

  const staleQuota = Promise.withResolvers()
  runCommand.mock.mockImplementationOnce(() => staleQuota.promise)
  let notifyImpl = () => {}
  const inFlightQuota = h.command.handler('quota', {
    ...h.ctx,
    ui: { ...h.ctx.ui, notify: (text, level) => notifyImpl(text, level) },
  })
  notifyImpl = () => {
    throw new Error('stale ctx')
  }

  dispose.mock.mockImplementationOnce(async function () {
    await realDispose.call(this)
    await shutdownDisposing.promise
  })
  const shutdownDone = h.handlers.get('session_shutdown')({}, h.ctx)
  h.handlers.get('agent_settled')({}, h.ctx)
  await tick()
  assert.equal(runCommand.mock.callCount(), 2)
  assert.equal(h.statuses.at(-1), undefined)

  staleQuota.resolve(usageOutput(liveGroups()))
  shutdownDisposing.resolve()
  await Promise.all([inFlightQuota, shutdownDone])
})

test('cancelled TUI quota check shares in-flight request with agent_settled, and failed runCommand closes loader', async (t) => {
  let now = 1_000_000
  initTheme('dark', false)
  const query = Promise.withResolvers()
  const runCommand = t.mock.fn(() => query.promise)
  const h = harness(t, { runCommand, quotaNow: () => now })
  let loader = { dispose() {} }
  t.after(() => loader.dispose())
  const tuiCtx = {
    ...h.ctx,
    mode: 'tui',
    ui: {
      ...h.ctx.ui,
      custom(factory) {
        return new Promise((resolve) => {
          loader = factory(
            { requestRender() {} },
            { fg: (_color, text) => text },
            undefined,
            (value) => {
              loader.dispose()
              resolve(value)
            },
          )
        })
      },
    },
  }

  const cancelled = h.command.handler('quota', tuiCtx)
  loader.handleInput('\x1b')
  await cancelled
  assert.equal(h.notices.at(-1).text, 'Quota check cancelled')
  assert.equal(runCommand.mock.callCount(), 1)

  h.handlers.get('agent_settled')({}, tuiCtx)
  h.handlers.get('agent_settled')({}, tuiCtx)
  assert.equal(runCommand.mock.callCount(), 1)

  query.resolve(usageOutput(liveGroups(0.1)))
  await tick()
  assert.equal(h.statuses.at(-1), 'AGY 90%')
  assert.match(h.notices.at(-1).text, /90% used/)

  now += 120_000
  runCommand.mock.mockImplementationOnce(async () => ({
    code: 1,
    stdout: '',
    stderr: 'Antigravity CLI offline',
  }))
  await h.command.handler('quota', tuiCtx)
  assert.equal(h.notices.at(-1).level, 'error')
  assert.match(h.notices.at(-1).text, /Antigravity CLI offline/)
})

test('unmatched or ambiguous quota ownership does not emit a misleading low-quota warning on settle', async (t) => {
  let now = 1_000_000
  const runCommand = t.mock.fn(async () => usageOutput([group('Gemini 4 Argon', 0)]))
  const h = harness(t, {
    runCommand,
    quotaNow: () => now,
    model: { provider, id: 'gemini-3.8-flash', name: 'Gemini 3.8 Flash' },
  })
  h.handlers.get('agent_settled')({}, h.ctx)
  await tick()
  assert.equal(h.statuses.at(-1), undefined)
  assert.equal(h.notices.length, 0)

  now += 120_000
  runCommand.mock.mockImplementationOnce(async () =>
    usageOutput([group('Gemini Models', 0), group('Gemini Models', 0.1)]),
  )
  h.handlers.get('agent_settled')({}, h.ctx)
  await tick()
  assert.equal(h.statuses.at(-1), undefined)
  assert.equal(h.notices.length, 0)

  now += 120_000
  runCommand.mock.mockImplementationOnce(async () =>
    usageOutput([
      group('Claude Opus 5.5 (High)', 0),
      group('Claude and GPT models', 0.9),
    ]),
  )
  h.handlers.get('agent_settled')(
    {},
    {
      ...h.ctx,
      model: { provider, id: 'claude-opus-5-5', name: 'Claude Opus 5.5' },
    },
  )
  await tick()
  assert.equal(h.statuses.at(-1), undefined)
  assert.equal(h.notices.length, 0)
})

test('quota display mode switches via /agy-acp quota, remembers last choice across reloads, and respects env override', async (t) => {
  const home = isolateHome(t)
  const runCommand = t.mock.fn(async () => usageOutput(liveGroups(0.1)))

  // Malformed settings.json falls back cleanly to "used".
  writeFileSync(join(home, 'settings.json'), '{not-json')
  const first = mountExtension(t, {
    model: { provider, id: 'gemini-4-argon', name: 'Gemini 4 Argon' },
    runCommand,
  })
  await first.command.handler('quota', first.ctx)
  assert.equal(first.statuses.at(-1), 'AGY 20%')
  assert.match(first.notices.at(-1).text, /\[██░░░░░░░░░░\]  20%/)

  // Preserves unrelated keys in settings.json when saving mode.
  writeFileSync(
    join(home, 'settings.json'),
    JSON.stringify({ customKey: 'keep-me' }),
  )
  await first.command.handler('quota remaining', first.ctx)
  assert.equal(first.statuses.at(-1), 'AGY 80%')
  assert.match(first.notices.at(-1).text, /\[██████████░░\]  80%/)
  assert.deepEqual(
    JSON.parse(readFileSync(join(home, 'settings.json'), 'utf8')),
    { customKey: 'keep-me', quotaDisplay: 'remaining' },
  )

  // Reload remembers the last queried mode ("remaining").
  const second = mountExtension(t, {
    model: { provider, id: 'gemini-4-argon', name: 'Gemini 4 Argon' },
    runCommand,
  })
  await second.command.handler('quota', second.ctx)
  assert.equal(second.statuses.at(-1), 'AGY 80%')

  await second.command.handler('quota used', second.ctx)
  assert.equal(second.statuses.at(-1), 'AGY 20%')

  // Cancelled TUI loader on mode switch still refreshes the status bar pill from in-memory cache.
  await second.command.handler('quota remaining', {
    ...second.ctx,
    mode: 'tui',
    ui: { ...second.ctx.ui, custom: async () => null },
  })
  assert.equal(second.statuses.at(-1), 'AGY 80%')
  assert.equal(second.notices.at(-1).text, 'Quota check cancelled')

  // Environment variable overrides persisted preference at startup.
  process.env.PI_AGY_QUOTA_DISPLAY = 'remaining'
  const third = mountExtension(t, {
    model: { provider, id: 'gemini-4-argon', name: 'Gemini 4 Argon' },
    runCommand,
  })
  await third.command.handler('quota', third.ctx)
  assert.equal(third.statuses.at(-1), 'AGY 80%')

  const beforeForeign = third.statuses.length
  await third.command.handler('quota', {
    ...third.ctx,
    model: {
      provider: 'anthropic',
      id: 'claude-opus-5-5',
      name: 'Claude Opus 5.5',
    },
  })
  assert.equal(third.statuses.length, beforeForeign)
})

test('quota TTL throttles successes and failures, while force bypasses it', async (t) => {
  let now = 1000
  const ok = async () => ({
    code: 0,
    stderr: '',
    stdout: JSON.stringify({ command: { data: { groups: [] } } }),
  })
  const run = t.mock.fn(ok)
  const reader = new QuotaReader(() => 'fake', run, 100, () => now)
  assert.equal(reader.peek(), undefined)
  await reader.read()
  assert.equal(reader.peek().status, 'ok')
  await reader.read()
  assert.equal(run.mock.callCount(), 1)
  now += 100
  assert.equal(reader.peek(), undefined)
  run.mock.mockImplementationOnce(async () => {
    throw new Error('offline')
  })
  assert.equal((await reader.read()).status, 'error')
  await reader.read()
  assert.equal(run.mock.callCount(), 2)
  assert.equal(reader.peek(), undefined)
  await reader.read(true)
  assert.equal(run.mock.callCount(), 3)
})

test('agent settlement releases its session even after provider selection changes', (t) => {
  const settle = t.mock.method(
    AntigravityRuntime.prototype,
    'settleConversation',
    () => {},
  )
  const h = harness(t)
  h.ctx.model = { provider: 'other', id: 'other' }
  h.handlers.get('agent_settled')({}, h.ctx)
  assert.deepEqual(settle.mock.calls[0].arguments, ['events-session'])
})

test('/agy-acp status scopes context window summary to active antigravity-acp model', async (t) => {
  const home = isolateHome(t)
  writeFileSync(
    join(home, 'catalog.json'),
    JSON.stringify({
      tier: { name: 'Google AI Pro' },
      binaryFingerprint: binaryFingerprint(process.execPath),
      contextWindows: { 'gemini-4-argon': 512_000 },
    }),
  )
  const h = mountExtension(t, {
    model: { provider, id: 'claude-opus-5-5', name: 'Claude Opus 5.5' },
  })

  await h.command.handler('status', h.ctx)
  assert.match(h.notices.at(-1).text, /Context:\s+977K tokens/)

  await h.command.handler('status', {
    ...h.ctx,
    model: { provider, id: 'gemini-4-argon', name: 'Gemini 4 Argon' },
  })
  assert.match(h.notices.at(-1).text, /Context:\s+977K tokens/)

  await h.command.handler('status', {
    ...h.ctx,
    model: { provider: 'anthropic', id: 'gemini-4-argon', name: 'Foreign' },
  })
  assert.match(h.notices.at(-1).text, /Context:\s+977K tokens/)
})

test('extension thinkingLevelMap exposes xhigh and max only when offered and invalidates stale binaryFingerprint contextWindows', async (t) => {
  const home = isolateHome(t)
  writeFileSync(
    join(home, 'catalog.json'),
    JSON.stringify({
      tier: { name: 'Google AI Pro' },
      models: [{ id: 'gemini-4-argon', name: 'Gemini 4 Argon' }],
      binaryFingerprint: 'stale-binary-fingerprint',
      contextWindows: { 'gemini-4-argon': 512_000 },
    }),
  )
  const spawnAcp = () => {
    const stdout = new PassThrough()
    const exited = Promise.withResolvers()
    const replies = {
      initialize: {
        protocolVersion: 1,
        agentInfo: { name: 'Antigravity ACP Server', version: '1.5.29' },
        agentCapabilities: { promptCapabilities: { image: false, audio: false } },
      },
      'session/new': {
        sessionId: 's-ext-1',
        configOptions: [
          {
            id: 'model',
            options: [
              {
                group: 'primary',
                options: [
                  { value: 'claude-opus-5-5', name: 'Claude Opus 5.5' },
                  { value: 'gemini-3.8-flash', name: 'Gemini 3.8 Flash' },
                  { value: 'foo-max-effort', name: 'Foo Max' },
                ],
              },
            ],
          },
          {
            id: 'thought_level',
            options: [
              { value: 'low' },
              { value: 'medium' },
              { value: 'high' },
              { value: 'xhigh' },
              { value: 'max' },
            ],
          },
        ],
        models: {
          availableModels: [
            { modelId: 'claude-opus-5-5-low' },
            { modelId: 'claude-opus-5-5-high' },
            { modelId: 'claude-opus-5-5-xhigh' },
            { modelId: 'claude-opus-5-5-max' },
            { modelId: 'gemini-3.8-flash-low-effort' },
            { modelId: 'gemini-3.8-flash-high-effort' },
            { modelId: 'foo-max-effort' },
          ],
        },
      },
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
          stdout.write(
            `${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: replies[req.method] })}\n`,
          )
          done()
        },
      }),
    }
  }
  const h = mountExtension(t, {
    model: { provider, id: 'gemini-4-argon', name: 'Gemini 4 Argon' },
    runCommand: async () => ({ code: 0, stdout: '1.5.29', stderr: '' }),
    spawnAcp,
  })
  assert.equal(
    h.registrations[0].models.find((m) => m.id === 'gemini-4-argon').contextWindow,
    1_000_000,
  )
  await h.command.handler('status', h.ctx)
  assert.match(h.notices.at(-1).text, /Context:\s+977K tokens/)

  const refreshed = await h.registrations[0].refreshModels({ allowNetwork: true })
  assert.deepEqual(
    refreshed.find((m) => m.id === 'claude-opus-5-5').input,
    ['text'],
  )
  assert.deepEqual(
    refreshed.find((m) => m.id === 'claude-opus-5-5').thinkingLevelMap,
    {
      off: null,
      minimal: null,
      low: 'low',
      medium: null,
      high: 'high',
      xhigh: 'xhigh',
      max: 'max',
    },
  )
  assert.deepEqual(
    refreshed.find((m) => m.id === 'gemini-3.8-flash').thinkingLevelMap,
    {
      off: null,
      minimal: null,
      low: 'low',
      medium: null,
      high: 'high',
      xhigh: null,
      max: null,
    },
  )
  assert.equal(
    refreshed.find((m) => m.id === 'foo-max-effort').thinkingLevelMap,
    undefined,
  )
})

test('non-forced refreshModels skips spawning agy when catalog.json matches the current binary, while /agy-acp refresh forces discovery', async (t) => {
  const home = isolateHome(t)
  writeFileSync(
    join(home, 'catalog.json'),
    JSON.stringify({
      models: [{ id: 'gemini-4-argon', name: 'Gemini 4 Argon' }],
      efforts: ['low', 'high'],
      byModel: { 'gemini-4-argon': ['low', 'high'] },
      tier: { name: 'Google AI Pro' },
      binaryFingerprint: binaryFingerprint(process.execPath),
    }),
  )
  let spawns = 0
  let commands = 0
  const spawnAcp = () => {
    spawns++
    const stdout = new PassThrough()
    const exited = Promise.withResolvers()
    const replies = {
      initialize: {
        protocolVersion: 1,
        agentInfo: { name: 'Antigravity ACP Server', version: '1.5.29' },
        agentCapabilities: { promptCapabilities: { image: true } },
      },
      'session/new': {
        sessionId: 's-refresh-1',
        configOptions: [
          {
            id: 'model',
            options: [
              { value: 'gemini-4-argon', name: 'Gemini 4 Argon' },
              { value: 'gemini-4-neon', name: 'Gemini 4 Neon' },
            ],
          },
          {
            id: 'thought_level',
            options: [{ value: 'low' }, { value: 'high' }],
          },
        ],
        models: {
          availableModels: [
            { modelId: 'gemini-4-argon-high' },
            { modelId: 'gemini-4-neon-high' },
          ],
        },
      },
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
          stdout.write(
            `${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: replies[req.method] })}\n`,
          )
          done()
        },
      }),
    }
  }
  const h = mountExtension(t, {
    runCommand: async () => {
      commands++
      return { code: 0, stdout: '1.5.29', stderr: '' }
    },
    spawnAcp,
  })

  // Startup / non-forced refresh returns cached models without spawning agy.
  const cached = await h.registrations[0].refreshModels({ allowNetwork: true })
  assert.deepEqual(
    cached.map((m) => m.id),
    ['gemini-4-argon'],
  )
  assert.equal(spawns, 0)
  assert.equal(commands, 0)

  // Explicit /agy-acp refresh forces discovery, re-registers models, and leaves runtime idle.
  await h.command.handler('refresh', h.ctx)
  assert.equal(spawns, 1)
  assert.equal(commands, 1)
  assert.equal(h.registrations.length, 2)
  assert.deepEqual(
    h.registrations.at(-1).models.map((m) => m.id),
    ['gemini-4-argon', 'gemini-4-neon'],
  )
  assert.deepEqual(h.notices.at(-1), {
    text: 'Refreshed Antigravity catalog (2 models)',
    level: 'info',
  })
  await h.command.handler('status', h.ctx)
  assert.match(h.notices.at(-1).text, /Antigravity ACP · ○ idle/)
})

test('/agy-acp refresh supports TUI loader cancellation and surfaces errors cleanly', async (t) => {
  initTheme('dark', false)
  const pending = Promise.withResolvers()
  const entered = Promise.withResolvers()
  const closed = Promise.withResolvers()
  const makeChild = (sessionNewReply) => {
    const stdout = new PassThrough()
    const exited = Promise.withResolvers()
    const handlers = {
      initialize: async (id) => {
        stdout.write(
          `${JSON.stringify({
            jsonrpc: '2.0',
            id,
            result: {
              protocolVersion: 1,
              agentInfo: { name: 'Antigravity ACP Server', version: '1.5.29' },
              agentCapabilities: { promptCapabilities: { image: true } },
            },
          })}\n`,
        )
      },
      'session/new': (id) => sessionNewReply(id, stdout),
      'session/close': async (id) => {
        stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id, result: {} })}\n`)
        closed.resolve()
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
          void handlers[req.method](req.id)
          done()
        },
      }),
    }
  }
  const spawnFactories = [
    () =>
      makeChild(async (id, stdout) => {
        entered.resolve()
        await pending.promise
        stdout.write(
          `${JSON.stringify({
            jsonrpc: '2.0',
            id,
            result: {
              sessionId: 's-tui-1',
              configOptions: [
                {
                  id: 'model',
                  options: [{ value: 'gemini-4-argon', name: 'Gemini 4 Argon' }],
                },
              ],
            },
          })}\n`,
        )
      }),
    () =>
      makeChild(async (id, stdout) => {
        stdout.write(
          `${JSON.stringify({
            jsonrpc: '2.0',
            id,
            error: { code: -32000, message: 'agy offline' },
          })}\n`,
        )
      }),
  ]
  const h = harness(t, {
    runCommand: async () => ({ code: 0, stdout: '1.5.29', stderr: '' }),
    spawnAcp: () => spawnFactories.shift()(),
  })
  let loader = { dispose() {} }
  t.after(() => loader.dispose())
  const tuiCtx = {
    ...h.ctx,
    mode: 'tui',
    ui: {
      ...h.ctx.ui,
      custom(factory) {
        return new Promise((resolve) => {
          loader = factory(
            { requestRender() {} },
            { fg: (_color, text) => text },
            undefined,
            (value) => {
              loader.dispose()
              resolve(value)
            },
          )
        })
      },
    },
  }

  const cancelled = h.command.handler('refresh', tuiCtx)
  await entered.promise
  loader.handleInput('\x1b')
  await cancelled
  assert.deepEqual(h.notices.at(-1), {
    text: 'Model refresh cancelled',
    level: 'info',
  })
  pending.resolve()
  await closed.promise
  await tick()

  await h.command.handler('refresh', tuiCtx)
  assert.equal(h.notices.at(-1).level, 'error')
  assert.match(h.notices.at(-1).text, /Antigravity model refresh failed:.*agy offline/)
})

test('streamSimple and refreshModels wait for in-flight reset, honor abort, and fail cleanly after shutdown', async (t) => {
  const spawnAcp = () => {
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
              agentInfo: { name: 'Antigravity ACP Server', version: '1.5.29' },
              agentCapabilities: { promptCapabilities: { image: true } },
            },
          })}\n`,
        )
      },
      'session/new': (id) => {
        stdout.write(
          `${JSON.stringify({
            jsonrpc: '2.0',
            id,
            result: {
              sessionId: 's-after-reset',
              configOptions: [
                {
                  id: 'model',
                  options: [{ value: 'gemini-4-argon', name: 'Gemini 4 Argon' }],
                },
              ],
            },
          })}\n`,
        )
      },
      'session/set_config_option': (id) => {
        stdout.write(
          `${JSON.stringify({ jsonrpc: '2.0', id, result: { configOptions: [] } })}\n`,
        )
      },
      'session/prompt': (id) => {
        stdout.write(
          `${JSON.stringify({
            jsonrpc: '2.0',
            method: 'session/update',
            params: {
              sessionId: 's-after-reset',
              update: {
                sessionUpdate: 'agent_message_chunk',
                content: { type: 'text', text: 'ok-after-reset' },
              },
            },
          })}\n`,
        )
        stdout.write(
          `${JSON.stringify({ jsonrpc: '2.0', id, result: { stopReason: 'end_turn' } })}\n`,
        )
      },
      'session/close': (id) => {
        stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id, result: {} })}\n`)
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
          handlers[req.method](req.id)
          done()
        },
      }),
    }
  }
  const h = harness(t, {
    runCommand: async () => ({ code: 0, stdout: '1.5.29', stderr: '' }),
    spawnAcp,
  })
  const model = {
    id: 'gemini-4-argon',
    name: 'Gemini 4 Argon',
    api: 'antigravity-acp',
    provider,
    baseUrl: 'acp://local',
    reasoning: false,
    input: ['text'],
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
    contextWindow: 0,
    maxTokens: 65536,
  }
  const transcript = {
    messages: [{ role: 'user', content: 'hi', timestamp: 1 }],
  }

  const resetDone = h.command.handler('reset', h.ctx)
  const refreshedPromise = h.registrations[0].refreshModels({
    allowNetwork: true,
    force: true,
  })
  const stream = h.registrations[0].streamSimple(model, transcript, {
    sessionId: 'post-reset-stream',
  })
  const abortedController = new AbortController()
  const abortedStream = h.registrations[0].streamSimple(model, transcript, {
    sessionId: 'aborted-during-reset',
    signal: abortedController.signal,
  })
  abortedController.abort(new Error('cancelled'))

  const [, refreshed, streamResult, abortedResult] = await Promise.all([
    resetDone,
    refreshedPromise,
    stream.result(),
    abortedStream.result(),
  ])
  assert.deepEqual(
    refreshed.map((m) => m.id),
    ['gemini-4-argon'],
  )
  assert.equal(streamResult.stopReason, 'stop')
  assert.equal(streamResult.content[0].text, 'ok-after-reset')
  assert.equal(abortedResult.stopReason, 'aborted')

  await h.handlers.get('session_shutdown')({}, h.ctx)
  await assert.rejects(
    h.registrations[0].refreshModels({ allowNetwork: true, force: true }),
    /disposed/,
  )
  const shutdownResult = await h.registrations[0]
    .streamSimple(model, transcript, { sessionId: 'after-shutdown' })
    .result()
  assert.equal(shutdownResult.stopReason, 'error')
  assert.match(shutdownResult.errorMessage, /disposed/)
})

test('intra-provider model_select retargets pending settle while invalidating in-flight quota command status', async (t) => {
  const query = Promise.withResolvers()
  const runCommand = t.mock.fn(() => query.promise)
  const h = harness(t, { runCommand })

  h.handlers.get('agent_settled')({}, h.ctx)
  const quotaCmd = h.command.handler('quota', h.ctx)
  const nextModel = {
    provider,
    id: 'gemini-4-argon',
    name: 'Gemini 4 Argon',
  }
  h.handlers.get('model_select')({ model: nextModel }, { ...h.ctx, model: nextModel })

  query.resolve(usageOutput(liveGroups(0.1)))
  await quotaCmd
  await tick()

  assert.equal(h.statuses.at(-1), 'AGY 20%')
  assert.equal(h.notices.length, 1)
  assert.match(h.notices[0].text, /Antigravity Quota/)
})

test('pre-aborted streamSimple delivers finish(aborted) chunk without abandoning parked session turn', async (t) => {
  let cancelCount = 0
  let mcpServer
  let promptId
  const spawnAcp = () => {
    const stdout = new PassThrough()
    const exited = Promise.withResolvers()
    const handlers = {
      initialize: (req) => {
        stdout.write(
          `${JSON.stringify({
            jsonrpc: '2.0',
            id: req.id,
            result: {
              protocolVersion: 1,
              agentInfo: { name: 'Antigravity ACP Server', version: '1.5.29' },
              agentCapabilities: { promptCapabilities: { image: true } },
            },
          })}\n`,
        )
      },
      'session/new': (req) => {
        mcpServer = req.params.mcpServers[0]
        stdout.write(
          `${JSON.stringify({
            jsonrpc: '2.0',
            id: req.id,
            result: {
              sessionId: 's-parked',
              configOptions: [
                {
                  id: 'model',
                  options: [{ value: 'gemini-4-argon', name: 'Gemini 4 Argon' }],
                },
              ],
            },
          })}\n`,
        )
      },
      'session/set_config_option': (req) => {
        stdout.write(
          `${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { configOptions: [] } })}\n`,
        )
      },
      'session/prompt': (req) => {
        promptId = req.id
        void fetch(mcpServer.url, {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            Accept: 'application/json, text/event-stream',
            [mcpServer.headers[0].name]: mcpServer.headers[0].value,
          },
          body: JSON.stringify({
            jsonrpc: '2.0',
            id: 1,
            method: 'tools/call',
            params: {
              name: 'echo',
              arguments: {},
              _meta: { 'antigravity.google/conversation_id': 's-parked' },
            },
          }),
        }).catch(() => {})
      },
      'session/cancel': () => {
        cancelCount++
        stdout.write(
          `${JSON.stringify({ jsonrpc: '2.0', id: promptId, result: { stopReason: 'cancelled' } })}\n`,
        )
      },
      'session/close': (req) => {
        stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: {} })}\n`)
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
          handlers[req.method](req)
          done()
        },
      }),
    }
  }
  const h = harness(t, {
    runCommand: async () => ({ code: 0, stdout: '1.5.29', stderr: '' }),
    spawnAcp,
  })
  const model = {
    id: 'gemini-4-argon',
    name: 'Gemini 4 Argon',
    api: 'antigravity-acp',
    provider,
    baseUrl: 'acp://local',
    reasoning: false,
    input: ['text'],
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
    contextWindow: 0,
    maxTokens: 65536,
  }
  const transcript = {
    messages: [
      {
        role: 'system',
        content: 'Test',
        timestamp: 0,
        toolsAdded: [
          {
            name: 'echo',
            description: 'echo tool',
            parameters: { type: 'object', properties: {} },
          },
        ],
      },
      { role: 'user', content: 'run tool', timestamp: 1 },
    ],
  }

  const parked = await h.registrations[0]
    .streamSimple(model, transcript, { sessionId: 'parked-session' })
    .result()
  assert.equal(parked.stopReason, 'toolUse')
  await h.command.handler('status', h.ctx)
  assert.match(h.notices.at(-1).text, /1 live · 1 active turn\(s\)/)

  const providerEvents = []
  const aborted = await h.registrations[0]
    .streamSimple(model, transcript, {
      sessionId: 'parked-session',
      signal: AbortSignal.abort(),
      onProviderStreamEvent: (chunk) => {
        providerEvents.push(chunk)
      },
    })
    .result()
  assert.equal(aborted.stopReason, 'aborted')
  assert.equal(cancelCount, 0)
  assert.deepEqual(providerEvents, [
    {
      type: 'finish',
      reason: {
        kind: 'aborted',
        failure: { message: 'Request aborted', code: 'ABORTED' },
      },
    },
  ])
  await h.command.handler('status', h.ctx)
  assert.match(h.notices.at(-1).text, /1 live · 1 active turn\(s\)/)
})

function makeFakeResetChild(sessionId, modelOption) {
  const stdout = new PassThrough()
  const exited = Promise.withResolvers()
  const write = (payload) => stdout.write(`${JSON.stringify(payload)}\n`)
  const handlers = {
    initialize: (req) =>
      write({
        jsonrpc: '2.0',
        id: req.id,
        result: {
          protocolVersion: 1,
          agentInfo: { name: 'Antigravity ACP Server', version: '1.5.29' },
          agentCapabilities: { promptCapabilities: { image: true } },
        },
      }),
    'session/new': (req) =>
      write({
        jsonrpc: '2.0',
        id: req.id,
        result: {
          sessionId,
          configOptions: [{ id: 'model', options: [modelOption] }],
        },
      }),
    'session/set_config_option': (req) =>
      write({ jsonrpc: '2.0', id: req.id, result: { configOptions: [] } }),
    'session/prompt': (req) => {
      write({
        jsonrpc: '2.0',
        method: 'session/update',
        params: {
          sessionId,
          update: {
            sessionUpdate: 'agent_message_chunk',
            content: { type: 'text', text: 'ready' },
          },
        },
      })
      write({ jsonrpc: '2.0', id: req.id, result: { stopReason: 'end_turn' } })
    },
    'session/close': (req) =>
      write({ jsonrpc: '2.0', id: req.id, result: {} }),
  }
  return {
    stdout,
    exited: exited.promise,
    stderrTail: () => '',
    terminate: () => exited.resolve({ code: 0, signal: null }),
    stdin: new Writable({
      write(data, _encoding, done) {
        const req = JSON.parse(data)
        handlers[req.method](req)
        done()
      },
    }),
  }
}

function gatedDisposeFactory(enteredDispose, releaseDispose) {
  class GatedDisposeRuntime extends AntigravityRuntime {
    dispose() {
      return super.dispose().then(async () => {
        enteredDispose.resolve()
        await releaseDispose.promise
      })
    }
  }
  const factories = [
    (runtimeHost) => new GatedDisposeRuntime(runtimeHost),
    (runtimeHost) => new AntigravityRuntime(runtimeHost),
  ]
  return (runtimeHost) => factories.shift()(runtimeHost)
}

test('/agy-acp status, quota, and refresh wait on an in-flight reset while offline refreshModels never reads a disposing runtime', async (t) => {
  const enteredDispose = Promise.withResolvers()
  const releaseDispose = Promise.withResolvers()
  let spawns = 0
  const spawnQueue = [
    () =>
      makeFakeResetChild('s-before-reset', {
        value: 'gemini-4-argon',
        name: 'Gemini 4 Argon',
      }),
    () =>
      makeFakeResetChild('s-after-reset', {
        value: 'gemini-4-neon',
        name: 'Gemini 4 Neon',
      }),
  ]
  const usageCalls = []
  const runCommand = async (argv) => {
    const replies = {
      '--version': () => ({ code: 0, stdout: '1.5.29', stderr: '' }),
      usage: () => {
        usageCalls.push(argv)
        return usageOutput(liveGroups())
      },
    }
    return replies[argv[1]]()
  }
  const h = harness(t, {
    createRuntime: gatedDisposeFactory(enteredDispose, releaseDispose),
    runCommand,
    spawnAcp: () => {
      spawns++
      return spawnQueue.shift()()
    },
  })
  const model = {
    id: 'gemini-4-argon',
    name: 'Gemini 4 Argon',
    api: 'antigravity-acp',
    provider,
    baseUrl: 'acp://local',
    reasoning: false,
    input: ['text'],
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
    contextWindow: 0,
    maxTokens: 65536,
  }
  const transcript = {
    messages: [{ role: 'user', content: 'hi', timestamp: 1 }],
  }

  // Populate initial runtime catalog before triggering reset.
  const initial = await h.registrations[0]
    .streamSimple(model, transcript, { sessionId: 'reset-race-1' })
    .result()
  assert.equal(initial.stopReason, 'stop')
  assert.equal(spawns, 1)

  const resetDone = h.command.handler('reset', h.ctx)
  await enteredDispose.promise

  // Offline refreshModels must not fall back to the disposing runtime's catalog.
  const offlineDuringReset = await h.registrations[0].refreshModels({
    allowNetwork: false,
  })
  assert.deepEqual(offlineDuringReset, [])

  const statusDone = h.command.handler('status', h.ctx)
  const quotaDone = h.command.handler('quota', h.ctx)
  const refreshDone = h.command.handler('refresh', h.ctx)
  await tick()
  assert.equal(usageCalls.length, 0)
  assert.equal(spawns, 1)
  assert.equal(h.notices.length, 0)

  releaseDispose.resolve()
  await Promise.all([resetDone, statusDone, quotaDone, refreshDone])

  assert.equal(usageCalls.length, 1)
  assert.equal(spawns, 2)
  assert.equal(
    h.notices.some((n) => /disposed/.test(n.text)),
    false,
  )
  assert.equal(
    h.notices.some((n) => n.text === 'Antigravity ACP sessions reset'),
    true,
  )
  assert.equal(
    h.notices.some((n) => /Antigravity ACP ·/.test(n.text)),
    true,
  )
  assert.equal(
    h.notices.some((n) => /Antigravity Quota/.test(n.text)),
    true,
  )
  assert.equal(
    h.notices.some((n) => n.text === 'Refreshed Antigravity catalog (1 model)'),
    true,
  )
  assert.deepEqual(
    h.registrations.at(-1).models.map((m) => m.id),
    ['gemini-4-neon'],
  )
})

test('/agy-acp status, quota, and refresh waiting on reset honor TUI loader cancellation and stay silent on shutdown', async (t) => {
  initTheme('dark', false)
  const enteredDispose = Promise.withResolvers()
  const releaseDispose = Promise.withResolvers()
  let spawns = 0
  const usageCalls = []
  const h = harness(t, {
    createRuntime: gatedDisposeFactory(enteredDispose, releaseDispose),
    runCommand: async (argv) => {
      const replies = {
        '--version': () => ({ code: 0, stdout: '1.5.29', stderr: '' }),
        usage: () => {
          usageCalls.push(argv)
          return usageOutput(liveGroups())
        },
      }
      return replies[argv[1]]()
    },
    spawnAcp: () => {
      spawns++
      throw new Error('cancelled/shutdown commands must not spawn ACP')
    },
  })

  const loaders = []
  t.after(() => {
    loaders.forEach((l) => l.dispose())
  })
  const tuiCtx = {
    ...h.ctx,
    mode: 'tui',
    ui: {
      ...h.ctx.ui,
      custom(factory) {
        return new Promise((resolve) => {
          const loader = factory(
            { requestRender() {} },
            { fg: (_color, text) => text },
            undefined,
            (value) => {
              loader.dispose()
              resolve(value)
            },
          )
          loaders.push(loader)
        })
      },
    },
  }

  const resetDone = h.command.handler('reset', h.ctx)
  await enteredDispose.promise

  const statusCancelled = h.command.handler('status', tuiCtx)
  const quotaCancelled = h.command.handler('quota', tuiCtx)
  const refreshCancelled = h.command.handler('refresh', tuiCtx)
  await tick()
  assert.equal(loaders.length, 3)

  loaders[0].handleInput('\x1b')
  loaders[1].handleInput('\x1b')
  loaders[2].handleInput('\x1b')
  await Promise.all([statusCancelled, quotaCancelled, refreshCancelled])
  assert.deepEqual(
    h.notices.map((n) => n.text),
    [
      'Status check cancelled',
      'Quota check cancelled',
      'Model refresh cancelled',
    ],
  )

  // Commands waiting on reset stay silent when session_shutdown disposes the runtime.
  const silentCtx = {
    ...h.ctx,
    ui: {
      ...h.ctx.ui,
      notify() {
        throw new Error('shutdown must suppress waiting command notices')
      },
    },
  }
  const statusShutdown = h.command.handler('status', silentCtx)
  const quotaShutdown = h.command.handler('quota', silentCtx)
  const refreshShutdown = h.command.handler('refresh', silentCtx)
  const shutdownDone = h.handlers.get('session_shutdown')({}, h.ctx)
  releaseDispose.resolve()
  await Promise.all([
    resetDone,
    statusShutdown,
    quotaShutdown,
    refreshShutdown,
    shutdownDone,
  ])
  assert.equal(usageCalls.length, 0)
  assert.equal(spawns, 0)
})

function makeCheckpointFixture(t, { captureCheckpoint = () => undefined } = {}) {
  isolateHome(t)
  const appended = []
  const handlers = new Map()
  const stagedCalls = []
  const syncCalls = []
  const resetCalls = []
  const resetAllCalls = []
  const disposeCalls = []
  const fakeRuntime = {
    catalog: {
      list: () => [],
      effortsFor: () => [],
      inputModalities: () => ['text'],
    },
    quota: {
      peek: () => undefined,
      read: async () => ({ status: 'error', updatedAt: '', groups: [] }),
    },
    status: () => ({ home: process.env.PI_AGY_HOME }),
    contextWindowFor: () => 1_000_000,
    settleConversation: () => {},
    captureCheckpoint,
    syncBranchState: (sid, branchState) => {
      syncCalls.push([sid, branchState])
      for (const cp of branchState.candidates) stagedCalls.push([sid, cp])
    },
    stageCheckpoint: (sid, cp) => stagedCalls.push([sid, cp]),
    resetConversation: async (sid, opts) => resetCalls.push([sid, opts]),
    resetConversations: async (opts) => resetAllCalls.push(opts),
    hasOtherConversations: () => false,
    dispose: async (opts) => disposeCalls.push(opts),
  }
  extension(
    {
      registerProvider() {},
      registerCommand() {},
      on(event, handler) {
        handlers.set(event, handler)
      },
      appendEntry(customType, data) {
        appended.push({ customType, data })
      },
    },
    {
      requireDoorstop: false,
      createRuntime: () => fakeRuntime,
    },
  )
  return {
    appended,
    handlers,
    stagedCalls,
    syncCalls,
    resetCalls,
    resetAllCalls,
    disposeCalls,
  }
}

const makeUserMsg = (text, timestamp = 1) => ({
  role: 'user',
  content: [{ type: 'text', text }],
  timestamp,
})

const makeAssistantMsg = (text, { stopReason = 'stop', msgProvider = provider, timestamp = 2 } = {}) => ({
  role: 'assistant',
  api: 'antigravity-acp',
  provider: msgProvider,
  model: 'gemini-4-argon',
  stopReason,
  content: text.length > 0 ? [{ type: 'text', text }] : [],
  usage: {
    input: 1,
    output: 1,
    cacheRead: 0,
    cacheWrite: 0,
    totalTokens: 2,
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
  },
  timestamp,
})

function buildBranchCp(branchEntries, anchorId, acpSessionId, lastStepIdx, opts = {}) {
  const proj = buildSessionProjection(branchEntries, anchorId)
  const confirmedOwnIndices = new Set()
  const req = []
  let seenNonSystem = false
  for (const entry of proj.entries) {
    if (entry.messages.length === 0) continue
    const converted = requestMessages(convertToLlm(entry.messages))
    const src = entry.sourceEntry
    const isConfirmed =
      src.type === 'message' &&
      src.message?.role === 'assistant' &&
      src.message?.provider === provider &&
      (src.message?.stopReason === 'stop' || src.message?.stopReason === 'toolUse')
    for (const m of converted) {
      if (!seenNonSystem && m.role === 'system') continue
      seenNonSystem = true
      if (isConfirmed) confirmedOwnIndices.add(req.length)
      req.push(m)
    }
  }
  const prefix = req.slice(0, -1)
  const anchor = req[req.length - 1]
  const knownIds = prefix.map((m, i) =>
    messagePrefixKey(m, i, provider, confirmedOwnIndices.has(i)),
  )
  const knownTools = opts.knownTools ?? { bash: 'd-bash' }
  const toolsDigest = opts.toolsDigest ?? digest([])
  const systemHash = opts.systemHash ?? 'hash-1'
  const branchPayloadDigest = computeBranchPayloadDigest(
    prefix,
    anchor,
    provider,
    confirmedOwnIndices,
  )
  const projectionDigest = computeCheckpointProjectionDigest({
    systemHash,
    branchPayloadDigest,
    toolsDigest,
    knownTools,
    anchorEntryId: anchorId,
  })
  return {
    version: 1,
    acpSessionId,
    lastStepIdx,
    lastGenMetaIdx: 1,
    lastExecMetaIdx: 0,
    systemHash,
    knownIds,
    issuedIds: [],
    toolsDigest,
    knownTools,
    hasHistory: false,
    ...(opts.legacy
      ? {}
      : {
          anchorEntryId: anchorId,
          projectionDigest,
          trajectoryDigest: opts.trajectoryDigest ?? `sha256:v1:${'0'.repeat(64)}`,
        }),
  }
}

test('extension persists deduplicated checkpoints on clean settle, stages on tree/fork/resume/startup, and preserves artifacts on non-new shutdowns', async (t) => {
  const e1 = { id: 'e1', parentId: null, type: 'message', timestamp: '2026-01-01T00:00:00.000Z', message: makeUserMsg('hi') }
  const e2 = { id: 'e2', parentId: 'e1', type: 'message', timestamp: '2026-01-01T00:00:01.000Z', message: makeAssistantMsg('ok') }
  const cp1 = buildBranchCp([e1, e2], 'e2', 'acp-1', 3)
  const e3 = { id: 'e3', parentId: 'e2', type: 'custom', timestamp: '2026-01-01T00:00:02.000Z', customType: 'pi-agy-checkpoint', data: cp1 }
  const branchEntries = [e1, e2]

  const captureCalls = []
  const { appended, handlers, stagedCalls, disposeCalls } = makeCheckpointFixture(t, {
    captureCheckpoint: (sid, anchor) => {
      captureCalls.push([sid, anchor])
      return cp1
    },
  })

  const makeCtx = (leafId, branch) => ({
    sessionManager: {
      getSessionId: () => 'pi-sess-1',
      getLeafId: () => leafId,
      getEntries: () => branchEntries,
      getBranch: () => branch,
    },
    hasUI: false,
    model: { provider, id: 'gemini-4-argon', name: 'Gemini 4 Argon' },
    ui: { setStatus() {}, notify() {} },
  })

  // Aborted settle does not persist checkpoint; clean settle passes anchor evidence, persists once, and deduplicates.
  handlers.get('agent_settled')({ aborted: true }, makeCtx('e2', branchEntries))
  assert.equal(appended.length, 0)
  assert.equal(captureCalls.length, 0)
  handlers.get('agent_settled')({ aborted: false }, makeCtx('e2', branchEntries))
  handlers.get('agent_settled')({ aborted: false }, makeCtx('e2', branchEntries))
  assert.equal(captureCalls.length, 2)
  assert.equal(captureCalls[0][1]?.anchorEntryId, 'e2')
  assert.equal(captureCalls[0][1]?.isCleanAssistant, true)
  assert.equal(appended.length, 1)
  assert.equal(appended[0].customType, 'pi-agy-checkpoint')
  assert.equal(appended[0].data.acpSessionId, 'acp-1')

  // session_tree selecting assistant entry e2 finds its newly persisted child checkpoint e3.
  branchEntries.push(e3)
  stagedCalls.length = 0
  await handlers.get('session_tree')({}, makeCtx('e2', branchEntries.slice(0, 2)))
  assert.equal(stagedCalls.length, 1)
  assert.equal(stagedCalls[0][1].acpSessionId, 'acp-1')

  // session_start on fork, startup, and reload also stages branch checkpoint.
  await handlers.get('session_start')({ reason: 'fork' }, makeCtx('e3', branchEntries))
  await handlers.get('session_start')({ reason: 'startup' }, makeCtx('e3', branchEntries))
  await handlers.get('session_start')({ reason: 'reload' }, makeCtx('e3', branchEntries))
  assert.equal(stagedCalls.length, 4)

  // session_shutdown with reason: 'new' preserves SQLite artifacts on disk.
  await handlers.get('session_shutdown')({ reason: 'new' }, makeCtx('e3', branchEntries))
  assert.deepEqual(disposeCalls, [{ preserveArtifacts: true }])
})

test('committed branch discovery handles branch_summary siblings, all metadata types, custom_message tails, edits, compaction, and agent_settled rewrites', async (t) => {
  const ts = '2026-01-01T00:00:00.000Z'
  const u1 = { id: 'u1', parentId: null, type: 'message', timestamp: ts, message: makeUserMsg('u1') }
  const a1 = { id: 'a1', parentId: 'u1', type: 'message', timestamp: ts, message: makeAssistantMsg('a1') }
  const ext1 = { id: 'ext1', parentId: 'a1', type: 'custom', timestamp: ts, customType: 'other-ext' }
  const lbl1 = { id: 'lbl1', parentId: 'ext1', type: 'label', timestamp: ts, targetId: 'a1', label: 'v1' }
  const mc1 = { id: 'mc1', parentId: 'lbl1', type: 'model_change', timestamp: ts, provider, modelId: 'gemini-4-argon' }
  const tl1 = { id: 'tl1', parentId: 'mc1', type: 'thinking_level_change', timestamp: ts, thinkingLevel: 'low' }
  const usg1 = { id: 'usg1', parentId: 'tl1', type: 'usage', timestamp: ts }
  const info1 = { id: 'info1', parentId: 'usg1', type: 'session_info', timestamp: ts, name: 's' }
  const cp1 = buildBranchCp([u1, a1], 'a1', 'acp-1', 3)
  const cp1Entry = {
    id: 'cp1',
    parentId: 'info1',
    type: 'custom',
    timestamp: ts,
    customType: 'pi-agy-checkpoint',
    data: cp1,
  }
  const u2 = { id: 'u2', parentId: 'cp1', type: 'message', timestamp: ts, message: makeUserMsg('u2') }
  const a2 = { id: 'a2', parentId: 'u2', type: 'message', timestamp: ts, message: makeAssistantMsg('a2') }
  const cp2 = buildBranchCp([u1, a1, ext1, lbl1, mc1, tl1, usg1, info1, cp1Entry, u2, a2], 'a2', 'acp-2', 6)
  const cp2Entry = {
    id: 'cp2',
    parentId: 'a2',
    type: 'custom',
    timestamp: ts,
    customType: 'pi-agy-checkpoint',
    data: cp2,
  }
  const summaryOnA1 = { id: 'sum1', parentId: 'a1', type: 'branch_summary', timestamp: ts, fromId: 'a2', summary: 'branch sum' }
  const cm1 = { id: 'cm1', parentId: 'a1', type: 'custom_message', timestamp: ts, customType: 'note', content: 'custom note', display: true }
  const cpCustomMsg = buildBranchCp([u1, a1], 'a1', 'acp-4', 12, { legacy: true })
  const cpCmEntry = {
    id: 'cp-cm',
    parentId: 'cm1',
    type: 'custom',
    timestamp: ts,
    customType: 'pi-agy-checkpoint',
    data: cpCustomMsg,
  }
  const summaryOnCm1 = { id: 'sum-cm', parentId: 'cm1', type: 'branch_summary', timestamp: ts, fromId: 'a2', summary: 'cm sum' }
  const compactEntry = { id: 'cmp1', parentId: 'cp2', type: 'compaction', timestamp: ts, summary: 'compacted', firstKeptEntryId: 'cmp1', tokensBefore: 100 }
  const u3 = { id: 'u3', parentId: 'cmp1', type: 'message', timestamp: ts, message: makeUserMsg('u3') }
  const a3 = { id: 'a3', parentId: 'u3', type: 'message', timestamp: ts, message: makeAssistantMsg('a3') }
  const cpPostCompact = buildBranchCp([u1, a1, ext1, lbl1, mc1, tl1, usg1, info1, cp1Entry, u2, a2, cp2Entry, compactEntry, u3, a3], 'a3', 'acp-3', 9)
  const cp3Entry = {
    id: 'cp3',
    parentId: 'a3',
    type: 'custom',
    timestamp: ts,
    customType: 'pi-agy-checkpoint',
    data: cpPostCompact,
  }
  const editEntry = {
    id: 'edit1',
    parentId: 'cp1',
    type: 'context_edit',
    timestamp: ts,
    targetId: 'a1',
    replacement: { content: [{ type: 'text', text: '[REDACTED]' }] },
  }
  const editUnknownTarget = {
    id: 'edit-unknown',
    parentId: 'cp1',
    type: 'context_edit',
    timestamp: ts,
    targetId: 'missing-id',
    replacement: null,
  }
  const editAfterCp1 = {
    id: 'edit2',
    parentId: 'a2',
    type: 'context_edit',
    timestamp: ts,
    targetId: 'a2',
    replacement: { content: [{ type: 'text', text: '[REDACTED 2]' }] },
  }
  const a2Error = {
    id: 'a2-err',
    parentId: 'u2',
    type: 'message',
    timestamp: ts,
    message: makeAssistantMsg('', { stopReason: 'error' }),
  }
  const editOnU2 = {
    id: 'edit-u2',
    parentId: 'a2-err',
    type: 'context_edit',
    timestamp: ts,
    targetId: 'u2',
    replacement: { content: [{ type: 'text', text: '[REDACTED U2]' }] },
  }
  const retryOmitA2Error = {
    id: 'omit-err',
    parentId: 'a2-err',
    type: 'context_edit',
    timestamp: ts,
    targetId: 'a2-err',
    replacement: null,
  }
  const bashAfterEdit = {
    id: 'bash1',
    parentId: 'edit1',
    type: 'message',
    timestamp: ts,
    message: { role: 'bashExecution', command: 'ls', output: 'ok', exitCode: 0, cancelled: false, truncated: false, timestamp: 3 },
  }
  const customMsgAfterEdit = {
    id: 'cm-after-edit',
    parentId: 'edit1',
    type: 'custom_message',
    timestamp: ts,
    customType: 'note',
    content: 'after edit',
    display: true,
  }
  const uAfterEdit = { id: 'u-edit', parentId: 'edit1', type: 'message', timestamp: ts, message: makeUserMsg('u-edit') }
  const aAfterEdit = {
    id: 'a-edit',
    parentId: 'u-edit',
    type: 'message',
    timestamp: ts,
    message: makeAssistantMsg('a-edit'),
  }
  const { appended, handlers, stagedCalls, syncCalls, resetCalls, resetAllCalls } =
    makeCheckpointFixture(t, { captureCheckpoint: () => cp1 })
  const allEntries = [
    u1,
    a1,
    ext1,
    lbl1,
    mc1,
    tl1,
    usg1,
    info1,
    cp1Entry,
    u2,
    a2,
    cp2Entry,
    summaryOnA1,
    cm1,
    cpCmEntry,
    summaryOnCm1,
    compactEntry,
    u3,
    a3,
    cp3Entry,
    editEntry,
    editUnknownTarget,
    editAfterCp1,
    a2Error,
    editOnU2,
    retryOmitA2Error,
    bashAfterEdit,
    customMsgAfterEdit,
    uAfterEdit,
    aAfterEdit,
  ]
  let getEntriesCalls = 0
  const makeCtx = (leafId, branch, { omitGetBranch = false } = {}) => ({
    sessionManager: {
      getSessionId: () => 'pi-tree-1',
      getLeafId: () => leafId,
      getEntries: () => {
        getEntriesCalls++
        return allEntries
      },
      ...(omitGetBranch ? {} : { getBranch: () => branch }),
    },
    hasUI: false,
    model: { provider, id: 'gemini-4-argon', name: 'Gemini 4 Argon' },
    ui: { setStatus() {}, notify() {} },
  })

  // 1. Selecting assistant a1 crosses all 6 non-turn metadata types without crossing into u2/cp2.
  stagedCalls.length = 0
  await handlers.get('session_tree')({}, makeCtx('a1', [u1, a1]))
  assert.deepEqual(
    stagedCalls.map(([, cp]) => cp.acpSessionId),
    ['acp-1'],
  )

  // 2. /tree on a1 with summarize: true creates sibling branch_summary under a1 and still finds cp1.
  stagedCalls.length = 0
  await handlers.get('session_tree')({}, makeCtx('sum1', [u1, a1, summaryOnA1]))
  assert.deepEqual(
    stagedCalls.map(([, cp]) => cp.acpSessionId),
    ['acp-1'],
  )

  // 3. custom_message & branch_summary are model-visible tails, NOT traversable metadata or assistant anchors:
  // cpCmEntry under cm1 is rejected, while earlier valid cp1 anchored on a1 is recovered.
  stagedCalls.length = 0
  await handlers.get('session_tree')({}, makeCtx('sum-cm', [u1, a1, cm1, summaryOnCm1]))
  assert.deepEqual(
    stagedCalls.map(([, cp]) => cp.acpSessionId),
    ['acp-1'],
  )

  // 4. Single parent->children index build collects ALL ordered candidates (cp2 then cp1).
  stagedCalls.length = 0
  getEntriesCalls = 0
  await handlers.get('session_tree')({}, makeCtx('cp2', [u1, a1, ext1, lbl1, mc1, tl1, usg1, info1, cp1Entry, u2, a2, cp2Entry]))
  assert.deepEqual(
    stagedCalls.map(([, cp]) => cp.acpSessionId),
    ['acp-2', 'acp-1'],
  )
  assert.equal(getEntriesCalls, 1)

  const cp1Path = [u1, a1, ext1, lbl1, mc1, tl1, usg1, info1, cp1Entry]

  // 5. Branch ending at compaction or post-compaction aborted turn does not stage pre-compaction cp2.
  stagedCalls.length = 0
  await handlers.get('session_tree')({}, makeCtx('cmp1', [...cp1Path, u2, a2, cp2Entry, compactEntry]))
  await handlers.get('session_tree')({}, makeCtx('u3', [...cp1Path, u2, a2, cp2Entry, compactEntry, u3]))
  assert.equal(stagedCalls.length, 0)

  // 6. Branch with a newer post-compaction checkpoint stages that post-compaction checkpoint (and not pre-compaction cp2).
  stagedCalls.length = 0
  await handlers.get('session_tree')({}, makeCtx('a3', [...cp1Path, u2, a2, cp2Entry, compactEntry, u3, a3]))
  assert.deepEqual(
    stagedCalls.map(([, cp]) => cp.acpSessionId),
    ['acp-3'],
  )

  // 7. context_edit targeting a1 (or unknown target, or stacked after an edit on a2) blocks pre-edit cp1;
  // context_edit strictly after cp1 (or retry omission of a2-err) still recovers cp1.
  stagedCalls.length = 0
  await handlers.get('session_tree')({}, makeCtx('edit1', [...cp1Path, editEntry]))
  await handlers.get('session_tree')({}, makeCtx('a-edit', [...cp1Path, editEntry, uAfterEdit, aAfterEdit]))
  await handlers.get('session_tree')({}, makeCtx('edit-unknown', [...cp1Path, editUnknownTarget]))
  await handlers.get('session_tree')({}, makeCtx('edit1', [...cp1Path, u2, a2, editAfterCp1, editEntry]))
  assert.equal(stagedCalls.length, 0)

  stagedCalls.length = 0
  await handlers.get('session_tree')({}, makeCtx('omit-err', [...cp1Path, u2, a2Error, retryOmitA2Error]))
  assert.deepEqual(
    stagedCalls.map(([, cp]) => cp.acpSessionId),
    ['acp-1'],
  )
  stagedCalls.length = 0
  resetCalls.length = 0
  syncCalls.length = 0
  await handlers.get('session_tree')({}, makeCtx('edit2', [...cp1Path, u2, a2, editAfterCp1]))
  assert.deepEqual(
    stagedCalls.map(([, cp]) => cp.acpSessionId),
    ['acp-1'],
  )
  // Cross-handler dedup: turn_start after session_tree already synced edit2 does not reset live session and preserves cp1.
  resetCalls.length = 0
  stagedCalls.length = 0
  syncCalls.length = 0
  await handlers.get('turn_start')({}, makeCtx('edit2', [...cp1Path, u2, a2, editAfterCp1]))
  assert.equal(resetCalls.length, 0)
  assert.deepEqual(
    syncCalls.at(-1)[1].candidates.map((cp) => cp.acpSessionId),
    ['acp-1'],
  )

  // 8. Minimal sessionManager without getBranch resolves a checkpoint directly at leafId and respects compaction leaf.
  stagedCalls.length = 0
  await handlers.get('session_tree')({}, makeCtx('cp1', [], { omitGetBranch: true }))
  assert.deepEqual(
    stagedCalls.map(([, cp]) => cp.acpSessionId),
    ['acp-1'],
  )
  stagedCalls.length = 0
  await handlers.get('session_tree')({}, makeCtx('cmp1', [], { omitGetBranch: true }))
  assert.equal(stagedCalls.length, 0)

  // 9. Mid-run turn_start after an unhandled context_edit resets preserving artifacts and stages an earlier valid checkpoint;
  // repeating turn_start for the same handled rewrite does not reset again.
  await handlers.get('session_tree')({}, makeCtx('a2', [...cp1Path, u2, a2]))
  resetCalls.length = 0
  stagedCalls.length = 0
  await handlers.get('turn_start')({}, makeCtx('edit2', [...cp1Path, u2, a2, editAfterCp1]))
  assert.deepEqual(resetCalls, [['pi-tree-1', { preserveArtifacts: true }]])
  assert.deepEqual(
    stagedCalls.map(([, cp]) => cp.acpSessionId),
    ['acp-1'],
  )
  resetCalls.length = 0
  syncCalls.length = 0
  await handlers.get('turn_start')({}, makeCtx('edit2', [...cp1Path, u2, a2, editAfterCp1]))
  assert.equal(resetCalls.length, 0)
  assert.deepEqual(
    syncCalls.at(-1)[1].candidates.map((cp) => cp.acpSessionId),
    ['acp-1'],
  )

  // Pi auto-retry omission (replacement: null targeting error assistant) alone does not trigger turn_start or agent_settled reset,
  // but a non-recovery context_edit preceding that omission on the same error turn is still detected.
  resetCalls.length = 0
  appended.length = 0
  await handlers.get('turn_start')({}, makeCtx('omit-err', [...cp1Path, u2, a2Error, retryOmitA2Error]))
  await handlers.get('agent_settled')(
    { aborted: true },
    makeCtx('omit-err', [...cp1Path, u2, a2Error, retryOmitA2Error]),
  )
  assert.equal(resetCalls.length, 0)
  assert.equal(appended.length, 0)

  resetCalls.length = 0
  stagedCalls.length = 0
  await handlers.get('turn_start')(
    {},
    makeCtx('omit-err', [...cp1Path, u2, a2Error, editOnU2, retryOmitA2Error]),
  )
  assert.deepEqual(resetCalls, [['pi-tree-1', { preserveArtifacts: true }]])
  assert.deepEqual(
    stagedCalls.map(([, cp]) => cp.acpSessionId),
    ['acp-1'],
  )

  // 10. agent_settled after a trailing boundary context_edit strictly after cp1 resets, stages cp1,
  // and subsequent turn_start does not wipe staged cp1.
  await handlers.get('session_tree')({}, makeCtx('a2', [...cp1Path, u2, a2]))
  appended.length = 0
  resetCalls.length = 0
  stagedCalls.length = 0
  await handlers.get('agent_settled')(
    { aborted: false },
    makeCtx('edit2', [...cp1Path, u2, a2, editAfterCp1]),
  )
  assert.equal(appended.length, 0)
  assert.deepEqual(resetCalls, [['pi-tree-1', { preserveArtifacts: true }]])
  assert.deepEqual(
    stagedCalls.map(([, cp]) => cp.acpSessionId),
    ['acp-1'],
  )
  resetCalls.length = 0
  syncCalls.length = 0
  await handlers.get('turn_start')({}, makeCtx('edit2', [...cp1Path, u2, a2, editAfterCp1]))
  assert.equal(resetCalls.length, 0)
  assert.deepEqual(
    syncCalls.at(-1)[1].candidates.map((cp) => cp.acpSessionId),
    ['acp-1'],
  )

  // agent_settled after a trailing context_edit invalidating cp1 (with bashExecution or custom_message) or compaction
  // skips checkpointing, resets preserving artifacts, and stages nothing.
  await handlers.get('session_tree')({}, makeCtx('a1', [u1, a1]))
  appended.length = 0
  resetCalls.length = 0
  stagedCalls.length = 0
  await handlers.get('agent_settled')(
    { aborted: false },
    makeCtx('bash1', [u1, a1, editEntry, bashAfterEdit]),
  )
  assert.equal(appended.length, 0)
  assert.deepEqual(resetCalls, [['pi-tree-1', { preserveArtifacts: true }]])
  assert.equal(stagedCalls.length, 0)

  await handlers.get('session_tree')({}, makeCtx('a1', [u1, a1]))
  resetCalls.length = 0
  stagedCalls.length = 0
  await handlers.get('agent_settled')(
    { aborted: false },
    makeCtx('cm-after-edit', [u1, a1, editEntry, customMsgAfterEdit]),
  )
  await handlers.get('agent_settled')(
    { aborted: false },
    makeCtx('cmp1', [u1, a1, compactEntry]),
  )
  assert.equal(appended.length, 0)
  assert.deepEqual(resetCalls, [
    ['pi-tree-1', { preserveArtifacts: true }],
    ['pi-tree-1', { preserveArtifacts: true }],
  ])
  assert.equal(stagedCalls.length, 0)

  // 11. session_compact and session_start(reason: 'new') preserve artifacts (both scoped and fallback).
  resetCalls.length = 0
  resetAllCalls.length = 0
  await handlers.get('session_compact')({}, makeCtx('cmp1', [u1, a1, cp1Entry, compactEntry]))
  await handlers.get('session_start')({ reason: 'new' }, makeCtx('u1', [u1]))
  assert.deepEqual(resetCalls, [
    ['pi-tree-1', { preserveArtifacts: true }],
    ['pi-tree-1', { preserveArtifacts: true }],
  ])
  const noSidCtx = {
    hasUI: false,
    model: { provider, id: 'gemini-4-argon', name: 'Gemini 4 Argon' },
    ui: { setStatus() {}, notify() {} },
  }
  await handlers.get('session_compact')({}, noSidCtx)
  await handlers.get('session_start')({ reason: 'new' }, noSidCtx)
  assert.deepEqual(resetAllCalls, [
    { preserveArtifacts: true },
    { preserveArtifacts: true },
  ])
})

test('untracked sessionId and cacheRetention: none sharing mainSid run ephemerally and allow headless shutdown disposal', async (t) => {
  const home = isolateHome(t)
  const handlers = new Map()
  const registrations = []
  let runtime
  let sessionSeq = 0
  let inFlightPromptGate
  let inFlightPromptEntered
  const createdSessions = []
  const closedSessions = []

  const spawnAcp = () => {
    const stdout = new PassThrough()
    const exited = Promise.withResolvers()
    const write = (payload) => stdout.write(`${JSON.stringify(payload)}\n`)
    const rpcHandlers = {
      initialize: (req) =>
        write({
          jsonrpc: '2.0',
          id: req.id,
          result: {
            protocolVersion: 1,
            agentInfo: { name: 'Antigravity ACP Server', version: '1.5.29' },
            agentCapabilities: { promptCapabilities: { image: true } },
          },
        }),
      'session/new': (req) => {
        const sid = `s-eph-${++sessionSeq}`
        createdSessions.push(sid)
        const convDir = join(home, 'agy', 'conversations')
        mkdirSync(convDir, { recursive: true })
        writeFileSync(join(convDir, `${sid}.db`), 'fake-db')
        write({
          jsonrpc: '2.0',
          id: req.id,
          result: {
            sessionId: sid,
            configOptions: [
              {
                id: 'model',
                options: [{ value: 'gemini-4-argon', name: 'Gemini 4 Argon' }],
              },
            ],
          },
        })
      },
      'session/set_config_option': (req) =>
        write({ jsonrpc: '2.0', id: req.id, result: { configOptions: [] } }),
      'session/prompt': async (req) => {
        if (inFlightPromptGate) {
          const gate = inFlightPromptGate
          const entered = inFlightPromptEntered
          inFlightPromptGate = undefined
          inFlightPromptEntered = undefined
          entered?.resolve()
          await gate.promise
        }
        write({
          jsonrpc: '2.0',
          method: 'session/update',
          params: {
            sessionId: req.params.sessionId,
            update: {
              sessionUpdate: 'agent_message_chunk',
              content: { type: 'text', text: `reply-${req.params.sessionId}` },
            },
          },
        })
        write({ jsonrpc: '2.0', id: req.id, result: { stopReason: 'end_turn' } })
      },
      'session/close': (req) => {
        closedSessions.push(req.params.sessionId)
        write({ jsonrpc: '2.0', id: req.id, result: {} })
      },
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
            void rpcHandlers[req.method]?.(req)
          }
          done()
        },
      }),
    }
  }

  extension(
    {
      registerProvider(_name, def) {
        registrations.push(def)
      },
      registerCommand() {},
      on(event, handler) {
        handlers.set(event, handler)
      },
    },
    {
      requireDoorstop: false,
      runCommand: async () => ({ code: 0, stdout: '1.5.29', stderr: '' }),
      spawnAcp,
      createRuntime: (runtimeHost) => {
        runtime = new AntigravityRuntime(runtimeHost)
        return runtime
      },
    },
  )

  for (const hook of [
    'session_start',
    'session_tree',
    'session_compact',
    'before_agent_start',
    'turn_start',
    'model_select',
    'agent_settled',
  ]) {
    assert.ok(handlers.has(hook), `expected lifecycle hook ${hook} to be registered`)
  }

  const mainCtx = {
    sessionManager: { getSessionId: () => 'main-sid' },
    hasUI: false,
    model: { provider, id: 'gemini-4-argon', name: 'Gemini 4 Argon' },
    ui: { setStatus() {}, notify() {} },
  }
  // Track via before_agent_start (and verify all other hooks also accept ctx).
  handlers.get('before_agent_start')({}, mainCtx)
  await handlers.get('session_tree')({}, mainCtx)
  await handlers.get('session_compact')({}, mainCtx)
  await handlers.get('turn_start')({}, mainCtx)
  handlers.get('model_select')({ model: mainCtx.model }, mainCtx)
  handlers.get('agent_settled')({ aborted: false }, mainCtx)

  const model = {
    id: 'gemini-4-argon',
    name: 'Gemini 4 Argon',
    api: 'antigravity-acp',
    provider,
    baseUrl: 'acp://local',
    reasoning: false,
    input: ['text'],
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
    contextWindow: 0,
    maxTokens: 65536,
  }
  const transcript = {
    messages: [{ role: 'user', content: 'hello', timestamp: 1 }],
  }

  // 1. Main tracked session runs persistently.
  const mainRes = await registrations[0]
    .streamSimple(model, transcript, { sessionId: 'main-sid' })
    .result()
  assert.equal(mainRes.stopReason, 'stop')
  const mainAcpId = createdSessions[0]
  assert.equal(runtime.conversations.get('main-sid')?.ephemeral, false)
  const mainLastTurnAt = runtime.status().lastTurn?.at
  assert.ok(mainLastTurnAt)

  // 2. Untracked sessionId runs ephemerally while main-sid is active; hasOtherConversations remains false while in-flight.
  inFlightPromptGate = Promise.withResolvers()
  inFlightPromptEntered = Promise.withResolvers()
  const gate = inFlightPromptGate
  const entered = inFlightPromptEntered
  const untrackedPromise = registrations[0]
    .streamSimple(model, transcript, { sessionId: 'untracked-random-sid' })
    .result()
  await entered.promise
  assert.equal(runtime.conversations.size, 2)
  assert.equal(runtime.hasOtherConversations('main-sid'), false)
  gate.resolve()
  const untrackedRes = await untrackedPromise
  assert.equal(untrackedRes.stopReason, 'stop')
  const untrackedAcpId = createdSessions[1]
  assert.ok(closedSessions.includes(untrackedAcpId))
  assert.equal(
    existsSync(join(home, 'agy', 'conversations', `${untrackedAcpId}.db`)),
    false,
  )
  assert.equal(runtime.checkpointedAcpIds.has(untrackedAcpId), false)
  assert.equal(runtime.status().lastTurn?.at, mainLastTurnAt)

  // 3. cacheRetention: 'none' sharing mainSid runs ephemerally without colliding or overwriting lastTurn.
  const cacheNoneRes = await registrations[0]
    .streamSimple(model, transcript, {
      sessionId: 'main-sid',
      cacheRetention: 'none',
    })
    .result()
  assert.equal(cacheNoneRes.stopReason, 'stop')
  const cacheNoneAcpId = createdSessions[2]
  assert.notEqual(cacheNoneAcpId, mainAcpId)
  assert.ok(closedSessions.includes(cacheNoneAcpId))
  assert.equal(
    existsSync(join(home, 'agy', 'conversations', `${cacheNoneAcpId}.db`)),
    false,
  )
  assert.equal(runtime.checkpointedAcpIds.has(cacheNoneAcpId), false)
  assert.equal(runtime.conversations.get('main-sid')?.session?.sessionId, mainAcpId)
  assert.equal(runtime.status().lastTurn?.at, mainLastTurnAt)

  // 4. Headless session_shutdown disposes runtime cleanly.
  const disposeSpy = t.mock.method(runtime, 'dispose')
  await handlers.get('session_shutdown')({ reason: 'quit' }, mainCtx)
  assert.equal(disposeSpy.mock.callCount(), 1)
})

const CREATE_1529_TABLES =
  'CREATE TABLE IF NOT EXISTS gen_metadata (idx integer PRIMARY KEY, data blob, size integer NOT NULL DEFAULT 0);' +
  'CREATE TABLE IF NOT EXISTS steps (' +
  'idx integer PRIMARY KEY, ' +
  'step_type integer NOT NULL, ' +
  'status integer NOT NULL DEFAULT 3, ' +
  'has_subtrajectory integer NOT NULL DEFAULT 0, ' +
  'metadata blob, ' +
  'error_details blob, ' +
  'task_details blob, ' +
  'step_payload blob);' +
  'CREATE TABLE IF NOT EXISTS executor_metadata (idx integer PRIMARY KEY, data blob);'

function encodeVarint(n) {
  let v = BigInt(n)
  const out = []
  while (v >= 0x80n) {
    out.push(Number((v & 0x7fn) | 0x80n))
    v >>= 7n
  }
  out.push(Number(v))
  return Buffer.from(out)
}

function encodeBytesField(fieldNum, payload) {
  return Buffer.concat([encodeVarint((fieldNum << 3) | 2), encodeVarint(payload.length), payload])
}

function encodeStringField(fieldNum, text) {
  return encodeBytesField(fieldNum, Buffer.from(text, 'utf8'))
}

function encodeVarintField(fieldNum, value) {
  return Buffer.concat([encodeVarint((fieldNum << 3) | 0), encodeVarint(value)])
}

function pbUserInput(text) {
  return encodeStringField(1, text)
}

function pbPlannerResponse(text, stopReason = 2) {
  return Buffer.concat([encodeStringField(1, text), encodeVarintField(12, stopReason)])
}

test('agent_settled skipping captureCheckpoint due to trailing boundary compaction does not pin unpersisted acpSessionId', async (t) => {
  const home = isolateHome(t)
  const handlers = new Map()
  const registrations = []
  const appended = []
  let runtime

  const spawnAcp = () => {
    const stdout = new PassThrough()
    const exited = Promise.withResolvers()
    const write = (payload) => stdout.write(`${JSON.stringify(payload)}\n`)
    const rpcHandlers = {
      initialize: (req) =>
        write({
          jsonrpc: '2.0',
          id: req.id,
          result: {
            protocolVersion: 1,
            agentInfo: { name: 'Antigravity ACP Server', version: '1.5.29' },
            agentCapabilities: { promptCapabilities: { image: true } },
          },
        }),
      'session/new': (req) => {
        const convDir = join(home, 'agy', 'conversations')
        mkdirSync(convDir, { recursive: true })
        const db = new DatabaseSync(join(convDir, 's-unpersisted.db'))
        try {
          db.exec(CREATE_1529_TABLES)
        } finally {
          db.close()
        }
        write({
          jsonrpc: '2.0',
          id: req.id,
          result: {
            sessionId: 's-unpersisted',
            configOptions: [
              {
                id: 'model',
                options: [{ value: 'gemini-4-argon', name: 'Gemini 4 Argon' }],
              },
            ],
          },
        })
      },
      'session/set_config_option': (req) =>
        write({ jsonrpc: '2.0', id: req.id, result: { configOptions: [] } }),
      'session/prompt': (req) => {
        const db = new DatabaseSync(join(home, 'agy', 'conversations', 's-unpersisted.db'))
        try {
          db.prepare(
            'INSERT INTO steps (idx, step_type, status, step_payload) VALUES (?, ?, ?, ?)',
          ).run(0, 14, 3, pbUserInput('hi'))
          db.prepare(
            'INSERT INTO steps (idx, step_type, status, step_payload) VALUES (?, ?, ?, ?)',
          ).run(1, 15, 3, pbPlannerResponse('done', 2))
        } finally {
          db.close()
        }
        write({
          jsonrpc: '2.0',
          method: 'session/update',
          params: {
            sessionId: 's-unpersisted',
            update: {
              sessionUpdate: 'agent_message_chunk',
              content: { type: 'text', text: 'done' },
            },
          },
        })
        write({ jsonrpc: '2.0', id: req.id, result: { stopReason: 'end_turn' } })
      },
      'session/close': (req) =>
        write({ jsonrpc: '2.0', id: req.id, result: {} }),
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
            rpcHandlers[req.method]?.(req)
          }
          done()
        },
      }),
    }
  }

  extension(
    {
      registerProvider(_name, def) {
        registrations.push(def)
      },
      registerCommand() {},
      on(event, handler) {
        handlers.set(event, handler)
      },
      appendEntry(customType, data) {
        appended.push({ customType, data })
      },
    },
    {
      requireDoorstop: false,
      runCommand: async () => ({ code: 0, stdout: '1.5.29', stderr: '' }),
      spawnAcp,
      createRuntime: (runtimeHost) => {
        runtime = new AntigravityRuntime(runtimeHost)
        return runtime
      },
    },
  )

  const u1 = { id: 'u1', parentId: null, type: 'message', message: { role: 'user' } }
  const a1 = { id: 'a1', parentId: 'u1', type: 'message', message: { role: 'assistant' } }
  const cmp1 = { id: 'cmp1', parentId: 'a1', type: 'compaction' }
  const entries = [u1, a1]
  const ctx = {
    sessionManager: {
      getSessionId: () => 'pi-compacted',
      getEntries: () => entries,
      getBranch: () => entries,
      getLeafId: () => entries.at(-1).id,
    },
    hasUI: false,
    model: { provider, id: 'gemini-4-argon', name: 'Gemini 4 Argon' },
    ui: { setStatus() {}, notify() {} },
  }
  t.after(async () => {
    await handlers.get('session_shutdown')({}, ctx)
  })

  await handlers.get('session_start')({ reason: 'startup' }, ctx)
  const model = {
    id: 'gemini-4-argon',
    name: 'Gemini 4 Argon',
    api: 'antigravity-acp',
    provider,
    baseUrl: 'acp://local',
    reasoning: false,
    input: ['text'],
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
    contextWindow: 0,
    maxTokens: 65536,
  }
  const res = await registrations[0]
    .streamSimple(model, { messages: [{ role: 'user', content: 'hi', timestamp: 1 }] }, { sessionId: 'pi-compacted' })
    .result()
  assert.equal(res.stopReason, 'stop')
  assert.equal(
    runtime.conversations.get('pi-compacted')?.lastCleanCheckpoint?.acpSessionId,
    's-unpersisted',
  )
  assert.equal(runtime.checkpointedAcpIds.has('s-unpersisted'), false)

  entries.push(cmp1)
  await handlers.get('agent_settled')({ aborted: false }, ctx)
  assert.equal(appended.length, 0)
  assert.equal(runtime.checkpointedAcpIds.has('s-unpersisted'), false)
})

test('real SessionManager lifecycle binds anchor/projectionDigest without re-reading SQLite MAX, guards stale/cross-branch capture, handles committed vs dropped boundary drafts, and imports trusted fork parent candidates', async (t) => {
  const home = isolateHome(t)
  const sessionDir = mkdtempSync(join(tmpdir(), 'pi-real-sm-'))
  t.after(() => rmSync(sessionDir, { recursive: true, force: true }))

  const handlers = new Map()
  const registrations = []
  let runtime
  let acpSeq = 0
  const stepSeqBySid = new Map()
  let sm = SessionManager.create(sessionDir, sessionDir)

  const spawnAcp = () => {
    const stdout = new PassThrough()
    const exited = Promise.withResolvers()
    const write = (payload) => stdout.write(`${JSON.stringify(payload)}\n`)
    const rpcHandlers = {
      initialize: (req) =>
        write({
          jsonrpc: '2.0',
          id: req.id,
          result: {
            protocolVersion: 1,
            agentInfo: { name: 'Antigravity ACP Server', version: '1.5.29' },
            agentCapabilities: { promptCapabilities: { image: true } },
          },
        }),
      'session/new': (req) => {
        const sid = `s-real-${++acpSeq}`
        const convDir = join(home, 'agy', 'conversations')
        mkdirSync(convDir, { recursive: true })
        const db = new DatabaseSync(join(convDir, `${sid}.db`))
        try {
          db.exec(CREATE_1529_TABLES)
        } finally {
          db.close()
        }
        stepSeqBySid.set(sid, 0)
        write({
          jsonrpc: '2.0',
          id: req.id,
          result: {
            sessionId: sid,
            configOptions: [
              { id: 'model', options: [{ value: 'gemini-4-argon', name: 'Gemini 4 Argon' }] },
            ],
          },
        })
      },
      'session/set_config_option': (req) =>
        write({ jsonrpc: '2.0', id: req.id, result: { configOptions: [] } }),
      'session/prompt': (req) => {
        const sid = req.params.sessionId
        const seq = stepSeqBySid.get(sid) ?? 0
        const promptText = Array.isArray(req.params.prompt)
          ? req.params.prompt
              .filter((b) => b.type === 'text')
              .map((b) => b.text)
              .join('')
          : 'prompt'
        const db = new DatabaseSync(join(home, 'agy', 'conversations', `${sid}.db`))
        try {
          db.prepare(
            'INSERT INTO steps (idx, step_type, status, step_payload) VALUES (?, ?, ?, ?)',
          ).run(seq, 14, 3, pbUserInput(promptText))
          db.prepare(
            'INSERT INTO steps (idx, step_type, status, step_payload) VALUES (?, ?, ?, ?)',
          ).run(seq + 1, 15, 3, pbPlannerResponse('answer', 2))
        } finally {
          db.close()
        }
        stepSeqBySid.set(sid, seq + 2)
        write({
          jsonrpc: '2.0',
          method: 'session/update',
          params: {
            sessionId: sid,
            update: { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'answer' } },
          },
        })
        write({ jsonrpc: '2.0', id: req.id, result: { stopReason: 'end_turn' } })
      },
      'session/close': (req) => write({ jsonrpc: '2.0', id: req.id, result: {} }),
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
            rpcHandlers[req.method]?.(req)
          }
          done()
        },
      }),
    }
  }

  extension(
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
      spawnAcp,
      createRuntime: (runtimeHost) => {
        runtime = new AntigravityRuntime(runtimeHost)
        return runtime
      },
    },
  )

  const makeCtx = () => ({
    sessionManager: sm,
    hasUI: false,
    model: { provider, id: 'gemini-4-argon', name: 'Gemini 4 Argon' },
    ui: { setStatus() {}, notify() {} },
  })
  t.after(async () => {
    await handlers.get('session_shutdown')({}, makeCtx())
  })

  const model = {
    id: 'gemini-4-argon',
    name: 'Gemini 4 Argon',
    api: 'antigravity-acp',
    provider,
    baseUrl: 'acp://local',
    reasoning: false,
    input: ['text'],
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
    contextWindow: 0,
    maxTokens: 65536,
  }

  // 1. Turn 1: uncommitted/dropped boundary drafts never touch SessionManager; clean agent_settled binds anchor + projectionDigest
  // without re-reading a later SQLite MAX step inserted before settle.
  await handlers.get('session_start')({ reason: 'startup' }, makeCtx())
  const u1Id = sm.appendMessage(makeUserMsg('turn 1', 1))
  const res1 = await registrations[0]
    .streamSimple(model, { messages: [makeUserMsg('turn 1', 1)] }, { sessionId: sm.getSessionId() })
    .result()
  assert.equal(res1.stopReason, 'stop')
  const a1Id = sm.appendMessage(makeAssistantMsg('answer', { timestamp: 2 }))
  const dbPath = join(home, 'agy', 'conversations', 's-real-1.db')
  const db = new DatabaseSync(dbPath)
  try {
    db.prepare('INSERT INTO steps (idx, step_type, status, step_payload) VALUES (?, ?, ?, ?)').run(
      99,
      15,
      3,
      pbPlannerResponse('later-uncommitted', 2),
    )
  } finally {
    db.close()
  }
  await handlers.get('agent_settled')({ aborted: false }, makeCtx())
  const entriesAfterT1 = sm.getEntries()
  const cp1Entries = entriesAfterT1.filter((e) => e.type === 'custom' && e.customType === 'pi-agy-checkpoint')
  assert.equal(cp1Entries.length, 1)
  assert.equal(cp1Entries[0].data.anchorEntryId, a1Id)
  assert.match(cp1Entries[0].data.projectionDigest ?? '', /^sha256:v1:[0-9a-f]{64}$/)
  assert.equal(cp1Entries[0].data.lastStepIdx, 1, 'must bind turn answer cursor, not re-read MAX=99 at settle')

  // Repeated agent_settled is idempotent and does not duplicate checkpoint entry.
  await handlers.get('agent_settled')({ aborted: false }, makeCtx())
  assert.equal(
    sm.getEntries().filter((e) => e.type === 'custom' && e.customType === 'pi-agy-checkpoint').length,
    1,
  )

  // 2. Stale/cross-branch guard: if user message u2 is appended without running turn 2, lastCleanCheckpoint from turn 1
  // cannot be published on a different/incomplete branch leaf.
  const u2Id = sm.appendMessage(makeUserMsg('turn 2', 3))
  await handlers.get('agent_settled')({ aborted: false }, makeCtx())
  assert.equal(
    sm.getEntries().filter((e) => e.type === 'custom' && e.customType === 'pi-agy-checkpoint').length,
    1,
  )

  // Foreign provider or non-stop assistant answer cannot publish checkpoint either.
  sm.appendMessage(makeAssistantMsg('other', { msgProvider: 'other-provider', timestamp: 4 }))
  await handlers.get('agent_settled')({ aborted: false }, makeCtx())
  sm.appendMessage(makeAssistantMsg('cut', { stopReason: 'length', timestamp: 5 }))
  await handlers.get('agent_settled')({ aborted: false }, makeCtx())
  assert.equal(
    sm.getEntries().filter((e) => e.type === 'custom' && e.customType === 'pi-agy-checkpoint').length,
    1,
  )

  // 3. Committed [context_edit, custom_message] resets conversation and stages cp1 (even though custom_message follows edit).
  sm.branch(cp1Entries[0].id)
  sm.appendMessage(makeUserMsg('turn 2b', 6))
  const a2bId = sm.appendMessage(makeAssistantMsg('answer 2b', { timestamp: 7 }))
  sm.appendContextEdit(a2bId, { content: [{ type: 'text', text: 'edited 2b' }] })
  sm.appendCustomMessageEntry('note', 'boundary notice', true)
  const resetSpy = t.mock.method(runtime, 'resetConversation')
  await handlers.get('turn_start')({}, makeCtx())
  assert.equal(resetSpy.mock.callCount(), 1)
  assert.equal(runtime.branchStates.get(sm.getSessionId())?.candidates.length, 1)
  assert.equal(runtime.branchStates.get(sm.getSessionId())?.candidates[0]?.anchorEntryId, a1Id)
  resetSpy.mock.restore()

  // 4. Real SessionManager.createBranchedSession(a1Id) drops cp1 (child of a1Id) from child file.
  // A fresh extension runtime (simulating real Pi AgentSessionRuntime.fork) imports cp1 read-only
  // from parent at session_start(fork) and protects it in checkpointedAcpIds before warmup/preflight.
  const parentFile = sm.getSessionFile()
  assert.ok(parentFile)
  await handlers.get('session_shutdown')({ reason: 'fork' }, makeCtx())
  const parentSm = SessionManager.open(parentFile, sessionDir)
  const childFile = parentSm.createBranchedSession(a1Id)
  assert.ok(childFile)
  sm = parentSm

  const forkedHandlers = new Map()
  let forkedRuntime
  let forkedProvider
  extension(
    {
      registerProvider(_name, def) {
        forkedProvider = def
      },
      registerCommand() {},
      on(event, handler) {
        forkedHandlers.set(event, handler)
      },
      appendEntry(customType, data) {
        sm.appendCustomEntry(customType, data)
      },
    },
    {
      requireDoorstop: false,
      runCommand: async () => ({ code: 0, stdout: '1.5.29', stderr: '' }),
      spawnAcp,
      createRuntime: (runtimeHost) => {
        forkedRuntime = new AntigravityRuntime(runtimeHost)
        return forkedRuntime
      },
    },
  )
  t.after(async () => {
    await forkedHandlers.get('session_shutdown')({}, makeCtx())
  })

  await forkedHandlers.get('session_start')(
    { reason: 'fork', previousSessionFile: parentFile },
    makeCtx(),
  )
  const forkedStaged = forkedRuntime.branchStates.get(sm.getSessionId())?.candidates
  assert.equal(forkedStaged?.length, 1)
  assert.equal(forkedStaged?.[0]?.anchorEntryId, a1Id)
  assert.equal(forkedRuntime.checkpointedAcpIds.has('s-real-1'), true)

  // Retain imported fork candidates across subsequent before_agent_start / turn_start / agent_settled
  // even after parent file is removed (must not reopen parent or silently drop imported candidate).
  rmSync(parentFile, { force: true })
  sm.appendMessage(makeUserMsg('turn after fork', 8))
  await forkedHandlers.get('before_agent_start')({}, makeCtx())
  await forkedHandlers.get('turn_start')({}, makeCtx())
  assert.equal(forkedRuntime.branchStates.get(sm.getSessionId())?.candidates.length, 1)
  assert.equal(forkedRuntime.branchStates.get(sm.getSessionId())?.candidates[0]?.anchorEntryId, a1Id)

  // 5. Branching via session_tree to a root branch with no checkpoints drops current-branch protection
  // for checkpoints no longer reachable on the active branch.
  sm.branch(u1Id)
  await forkedHandlers.get('session_tree')({}, makeCtx())
  assert.deepEqual(forkedRuntime.branchStates.get(sm.getSessionId())?.candidates, [])
  assert.equal(forkedRuntime.checkpointedAcpIds.has('s-real-1'), false)

  // 6. agent_settled alreadyOnBranch does not substitute current anchorId onto legacy candidates (anchorEntryId === undefined).
  sm.branch(u1Id)
  await forkedHandlers.get('session_tree')({}, makeCtx())
  const legAId = sm.appendMessage(makeAssistantMsg('answer', { timestamp: 10 }))
  const legCp = {
    ...cp1Entries[0].data,
    acpSessionId: 's-real-2',
    anchorEntryId: undefined,
    projectionDigest: undefined,
    trajectoryDigest: undefined,
    knownTools: undefined,
  }
  sm.appendCustomEntry('pi-agy-checkpoint', legCp)
  const uNewId = sm.appendMessage(makeUserMsg('new-turn', 11))
  const resNew = await forkedProvider
    .streamSimple(
      model,
      {
        messages: [
          makeUserMsg('turn 1', 1),
          makeAssistantMsg('answer', { timestamp: 10 }),
          makeUserMsg('new-turn', 11),
        ],
      },
      { sessionId: sm.getSessionId() },
    )
    .result()
  assert.equal(resNew.stopReason, 'stop')
  const aNewId = sm.appendMessage(makeAssistantMsg('answer', { timestamp: 12 }))
  await forkedHandlers.get('agent_settled')({ aborted: false }, makeCtx())
  const anchoredNew = sm
    .getEntries()
    .filter(
      (e) =>
        e.type === 'custom' &&
        e.customType === 'pi-agy-checkpoint' &&
        e.data?.anchorEntryId === aNewId,
    )
  assert.equal(anchoredNew.length, 1)
  void legAId
  void uNewId
  void u2Id
})

test('§6 real SessionManager multi-candidate fallback forks earlier valid checkpoint when latest is occupied, DB-corrupt, or knownTools-tampered, and runs single full replay when all candidates invalid', async (t) => {
  const home = isolateHome(t)
  const sessionDir = mkdtempSync(join(tmpdir(), 'pi-ext-s6-'))
  t.after(() => rmSync(sessionDir, { recursive: true, force: true }))
  const fakeAgy = fileURLToPath(new URL('./fake-agy.mjs', import.meta.url))

  const model = {
    id: 'gemini-4-argon',
    name: 'Gemini 4 Argon',
    api: 'antigravity-acp',
    provider,
    baseUrl: 'acp://local',
    reasoning: false,
    input: ['text'],
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
    contextWindow: 0,
    maxTokens: 65536,
  }
  const sysWithEcho = {
    role: 'system',
    content: 'System prompt.',
    toolsAdded: [
      {
        name: 'echo',
        description: 'echo tool',
        parameters: { type: 'object', properties: { text: { type: 'string' } } },
      },
    ],
    timestamp: 0,
  }

  const mountOnSm = (targetSm) => {
    const handlers = new Map()
    let reg
    let runtime
    const trace = {
      newCount: 0,
      forks: [],
      resumes: [],
      prompts: [],
    }
    const spawnAcp = (argv, cwd) => {
      const child = spawn(process.execPath, [fakeAgy, ...argv.slice(1)], {
        cwd,
        env: { ...process.env, FAKE_AGY_REALISTIC_STEPS: '1' },
        stdio: ['pipe', 'pipe', 'pipe'],
      })
      const origWrite = child.stdin.write.bind(child.stdin)
      let pending = ''
      child.stdin.write = (chunk, ...rest) => {
        pending += Buffer.isBuffer(chunk) ? chunk.toString('utf8') : String(chunk)
        for (;;) {
          const nl = pending.indexOf('\n')
          if (nl < 0) break
          const line = pending.slice(0, nl).trim()
          pending = pending.slice(nl + 1)
          if (!line) continue
          const req = JSON.parse(line)
          if (req.method === 'session/new') trace.newCount++
          else if (req.method === 'session/fork') trace.forks.push(req.params.sessionId)
          else if (req.method === 'session/resume') trace.resumes.push(req.params.sessionId)
          else if (req.method === 'session/prompt') trace.prompts.push(req.params)
        }
        return origWrite(chunk, ...rest)
      }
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
    }
    extension(
      {
        registerProvider(_name, def) {
          reg = def
        },
        registerCommand() {},
        on(event, handler) {
          handlers.set(event, handler)
        },
        appendEntry(customType, data) {
          targetSm.appendCustomEntry(customType, data)
        },
      },
      {
        requireDoorstop: false,
        runCommand: async () => ({ code: 0, stdout: '1.5.29\n', stderr: '' }),
        spawnAcp,
        createRuntime: (runtimeHost) => {
          runtime = new AntigravityRuntime(runtimeHost)
          return runtime
        },
      },
    )
    const ctx = {
      sessionManager: targetSm,
      hasUI: false,
      model: { provider, id: 'gemini-4-argon', name: 'Gemini 4 Argon' },
      ui: { setStatus() {}, notify() {} },
    }
    let closed = false
    const shutdown = async (reason = 'quit') => {
      if (closed) return
      closed = true
      await handlers.get('session_shutdown')({ reason }, ctx)
    }
    t.after(() => shutdown('quit'))
    return { handlers, reg, runtime, trace, ctx, shutdown }
  }

  const promptText = (p) =>
    (p.prompt ?? [])
      .filter((b) => b.type === 'text')
      .map((b) => b.text)
      .join('')

  // 1. Turn 1 on initial SessionManager -> persist cp1 (S1) -> restart.
  const sm1 = SessionManager.create(sessionDir, sessionDir)
  const m1 = mountOnSm(sm1)
  await m1.handlers.get('session_start')({ reason: 'startup' }, m1.ctx)
  const u1Id = sm1.appendMessage(makeUserMsg('turn 1', 1))
  const res1 = await m1.reg
    .streamSimple(
      model,
      { messages: [sysWithEcho, ...convertToLlm(sm1.buildSessionContext().messages)] },
      { sessionId: sm1.getSessionId() },
    )
    .result()
  assert.equal(res1.stopReason, 'stop')
  const a1Id = sm1.appendMessage({
    ...makeAssistantMsg('', { timestamp: 2 }),
    content: res1.content,
    usage: res1.usage,
  })
  await m1.handlers.get('agent_settled')({ aborted: false }, m1.ctx)
  const cp1 = sm1
    .getEntries()
    .find((e) => e.type === 'custom' && e.customType === 'pi-agy-checkpoint')?.data
  assert.ok(cp1)
  assert.equal(cp1.anchorEntryId, a1Id)
  const s1 = cp1.acpSessionId
  const sessionFile = sm1.getSessionFile()
  assert.ok(sessionFile)
  await m1.shutdown('quit')

  // 2. Restart from JSONL -> Turn 2 forks S1 into S2 and persists cp2 (S2).
  const sm2 = SessionManager.open(sessionFile, sessionDir)
  const m2 = mountOnSm(sm2)
  await m2.handlers.get('session_start')({ reason: 'resume' }, m2.ctx)
  const u2Id = sm2.appendMessage(makeUserMsg('turn 2', 3))
  const res2 = await m2.reg
    .streamSimple(
      model,
      { messages: [sysWithEcho, ...convertToLlm(sm2.buildSessionContext().messages)] },
      { sessionId: sm2.getSessionId() },
    )
    .result()
  assert.equal(res2.stopReason, 'stop')
  assert.equal(m2.trace.newCount, 0, 'Turn 2 after restart must fork S1, zero session/new')
  assert.deepEqual(m2.trace.forks, [s1])
  const a2Id = sm2.appendMessage({
    ...makeAssistantMsg('', { timestamp: 4 }),
    content: res2.content,
    usage: res2.usage,
  })
  await m2.handlers.get('agent_settled')({ aborted: false }, m2.ctx)
  const cpEntries2 = sm2
    .getEntries()
    .filter((e) => e.type === 'custom' && e.customType === 'pi-agy-checkpoint')
  assert.equal(cpEntries2.length, 2)
  const cp2 = cpEntries2[1].data
  assert.equal(cp2.anchorEntryId, a2Id)
  const s2 = cp2.acpSessionId
  assert.notEqual(s2, s1)
  await m2.shutdown('quit')

  // 3. Latest cp2 (S2) occupied by another live owner -> falls back to earlier cp1 (S1) via fork, zero session/new.
  assert.equal(claimLiveSession(home, s2, 'feedface00000001'), true)
  const smOcc = SessionManager.open(sessionFile, sessionDir)
  const mOcc = mountOnSm(smOcc)
  await mOcc.handlers.get('session_start')({ reason: 'resume' }, mOcc.ctx)
  smOcc.appendMessage(makeUserMsg('turn 3 occupied', 5))
  const resOcc = await mOcc.reg
    .streamSimple(
      model,
      { messages: [sysWithEcho, ...convertToLlm(smOcc.buildSessionContext().messages)] },
      { sessionId: smOcc.getSessionId() },
    )
    .result()
  assert.equal(resOcc.stopReason, 'stop')
  assert.equal(mOcc.trace.newCount, 0, 'occupied latest checkpoint must fork earlier cp1, zero session/new')
  assert.deepEqual(mOcc.trace.forks, [s1])
  const occPrompt = promptText(mOcc.trace.prompts[0])
  assert.equal(occPrompt.includes('turn 1'), false, 'must NOT replay turn 1 already covered by cp1')
  assert.equal(occPrompt.includes('turn 2'), true, 'must replay only uncovered tail turn 2 after cp1')
  assert.equal(occPrompt.includes('turn 3 occupied'), true)
  await mOcc.shutdown('quit')
  releaseLiveSession(home, s2, 'feedface00000001')

  // 4. Only modifying or deleting cp2.knownTools while keeping S2.db and S2.tools.json intact -> rejects cp2, forks S1, zero session/new.
  const s2DbBytes = readFileSync(join(home, 'agy', 'conversations', `${s2}.db`))
  const s2SidecarBytes = readFileSync(join(home, 'agy', 'conversations', `${s2}.tools.json`))
  const rawLines = readFileSync(sessionFile, 'utf8').trim().split('\n')
  const cp2LineIdx = rawLines.findIndex((line) => line.includes(`"acpSessionId":"${s2}"`))
  assert.ok(cp2LineIdx > 0)
  const parsedCp2Entry = JSON.parse(rawLines[cp2LineIdx])

  const mutatedFile = join(sessionDir, 'tampered-knowntools.jsonl')
  const mutatedEntry = {
    ...parsedCp2Entry,
    data: { ...parsedCp2Entry.data, knownTools: { echo: '0'.repeat(64) } },
  }
  writeFileSync(
    mutatedFile,
    `${rawLines.map((l, i) => (i === cp2LineIdx ? JSON.stringify(mutatedEntry) : l)).join('\n')}\n`,
  )
  const smMut = SessionManager.open(mutatedFile, sessionDir)
  const mMut = mountOnSm(smMut)
  await mMut.handlers.get('session_start')({ reason: 'resume' }, mMut.ctx)
  assert.deepEqual(
    mMut.runtime.branchStates.get(smMut.getSessionId())?.candidates.map((c) => c.acpSessionId),
    [s1],
  )
  smMut.appendMessage(makeUserMsg('turn 3 mutated knowntools', 6))
  const resMut = await mMut.reg
    .streamSimple(
      model,
      { messages: [sysWithEcho, ...convertToLlm(smMut.buildSessionContext().messages)] },
      { sessionId: smMut.getSessionId() },
    )
    .result()
  assert.equal(resMut.stopReason, 'stop')
  assert.equal(mMut.trace.newCount, 0)
  assert.deepEqual(mMut.trace.forks, [s1])
  await mMut.shutdown('quit')

  const deletedFile = join(sessionDir, 'deleted-knowntools.jsonl')
  const deletedData = { ...parsedCp2Entry.data }
  delete deletedData.knownTools
  writeFileSync(
    deletedFile,
    `${rawLines.map((l, i) => (i === cp2LineIdx ? JSON.stringify({ ...parsedCp2Entry, data: deletedData }) : l)).join('\n')}\n`,
  )
  const smDel = SessionManager.open(deletedFile, sessionDir)
  const mDel = mountOnSm(smDel)
  await mDel.handlers.get('session_start')({ reason: 'resume' }, mDel.ctx)
  assert.deepEqual(
    mDel.runtime.branchStates.get(smDel.getSessionId())?.candidates.map((c) => c.acpSessionId),
    [s1],
  )
  smDel.appendMessage(makeUserMsg('turn 3 deleted knowntools', 7))
  const resDel = await mDel.reg
    .streamSimple(
      model,
      { messages: [sysWithEcho, ...convertToLlm(smDel.buildSessionContext().messages)] },
      { sessionId: smDel.getSessionId() },
    )
    .result()
  assert.equal(resDel.stopReason, 'stop')
  assert.equal(mDel.trace.newCount, 0)
  assert.deepEqual(mDel.trace.forks, [s1])
  await mDel.shutdown('quit')
  assert.deepEqual(readFileSync(join(home, 'agy', 'conversations', `${s2}.db`)), s2DbBytes)
  assert.deepEqual(readFileSync(join(home, 'agy', 'conversations', `${s2}.tools.json`)), s2SidecarBytes)

  // 5. Real SessionManager tree -> clone (fork AT a1 vs BEFORE a1), branch_summary, context_edit, compaction.
  const parentForFork = SessionManager.open(sessionFile, sessionDir)
  const forkAtFile = parentForFork.createBranchedSession(a1Id)
  assert.ok(forkAtFile)
  const smForkAt = SessionManager.open(forkAtFile, sessionDir)
  const mForkAt = mountOnSm(smForkAt)
  await mForkAt.handlers.get('session_start')(
    { reason: 'fork', previousSessionFile: sessionFile },
    mForkAt.ctx,
  )
  smForkAt.appendMessage(makeUserMsg('after fork at a1', 8))
  const resForkAt = await mForkAt.reg
    .streamSimple(
      model,
      { messages: [sysWithEcho, ...convertToLlm(smForkAt.buildSessionContext().messages)] },
      { sessionId: smForkAt.getSessionId() },
    )
    .result()
  assert.equal(resForkAt.stopReason, 'stop')
  assert.equal(mForkAt.trace.newCount, 0, 'fork at a1 must import cp1 from parent and fork S1')
  assert.deepEqual(mForkAt.trace.forks, [s1])
  await mForkAt.shutdown('quit')

  const parentForBefore = SessionManager.open(sessionFile, sessionDir)
  const forkBeforeFile = parentForBefore.createBranchedSession(u1Id)
  assert.ok(forkBeforeFile)
  const smForkBefore = SessionManager.open(forkBeforeFile, sessionDir)
  const mForkBefore = mountOnSm(smForkBefore)
  await mForkBefore.handlers.get('session_start')(
    { reason: 'fork', previousSessionFile: sessionFile },
    mForkBefore.ctx,
  )
  const resForkBefore = await mForkBefore.reg
    .streamSimple(
      model,
      { messages: [sysWithEcho, ...convertToLlm(smForkBefore.buildSessionContext().messages)] },
      { sessionId: smForkBefore.getSessionId() },
    )
    .result()
  assert.equal(resForkBefore.stopReason, 'stop')
  assert.equal(mForkBefore.trace.newCount, 1, 'fork before a1 has no checkpoint -> single session/new')
  assert.equal(mForkBefore.trace.forks.length, 0)
  await mForkBefore.shutdown('quit')

  // Branch summary under a1 keeps cp1 valid and forks S1; context_edit on a2 invalidates cp2 and forks S1; compaction triggers single full replay.
  const treeFile = join(sessionDir, 'tree-branch-ops.jsonl')
  copyFileSync(sessionFile, treeFile)
  const smTree = SessionManager.open(treeFile, sessionDir)
  const mTree = mountOnSm(smTree)
  await mTree.handlers.get('session_start')({ reason: 'resume' }, mTree.ctx)
  smTree.branchWithSummary(a1Id, 'summary from turn 2')
  await mTree.handlers.get('session_tree')({}, mTree.ctx)
  smTree.appendMessage(makeUserMsg('after branch summary', 9))
  const resTreeSum = await mTree.reg
    .streamSimple(
      model,
      { messages: [sysWithEcho, ...convertToLlm(smTree.buildSessionContext().messages)] },
      { sessionId: smTree.getSessionId() },
    )
    .result()
  assert.equal(resTreeSum.stopReason, 'stop')
  assert.equal(mTree.trace.newCount, 0, 'branch_summary under a1 still forks S1')
  assert.deepEqual(mTree.trace.forks, [s1])

  // Switch to cp2 branch and edit a2 -> turn_start invalidates cp2 and preserves cp1 (forks S1).
  smTree.branch(cpEntries2[1].id)
  smTree.appendContextEdit(a2Id, { content: [{ type: 'text', text: 'edited a2' }] })
  await mTree.handlers.get('turn_start')({}, mTree.ctx)
  smTree.appendMessage(makeUserMsg('after edit a2', 10))
  const resEdit = await mTree.reg
    .streamSimple(
      model,
      { messages: [sysWithEcho, ...convertToLlm(smTree.buildSessionContext().messages)] },
      { sessionId: smTree.getSessionId() },
    )
    .result()
  assert.equal(resEdit.stopReason, 'stop')
  assert.equal(mTree.trace.newCount, 0, 'edit on a2 invalidates cp2 while falling back to cp1 (S1)')
  assert.deepEqual(mTree.trace.forks, [s1, s1])

  // Compaction invalidates pre-compaction checkpoints -> single session/new full replay.
  smTree.appendCompaction('compacted summary', u2Id, 100)
  await mTree.handlers.get('session_compact')({}, mTree.ctx)
  smTree.appendMessage(makeUserMsg('after compaction', 11))
  const resCompact = await mTree.reg
    .streamSimple(
      model,
      { messages: [sysWithEcho, ...convertToLlm(smTree.buildSessionContext().messages)] },
      { sessionId: smTree.getSessionId() },
    )
    .result()
  assert.equal(resCompact.stopReason, 'stop')
  assert.equal(mTree.trace.newCount, 1, 'compaction invalidates pre-compaction checkpoints -> single session/new')
  await mTree.shutdown('quit')

  // 5b. Real Pi SessionManager legacy public v1 multi-turn checkpoint (no anchorEntryId/projectionDigest/trajectoryDigest/knownTools)
  //     forks S2 via inspectCommittedBranch projectedStrictKeys + multi-turn verifyDurableTurnProof, and still enforces onPayload guard.
  const cp1LineIdx = rawLines.findIndex((line) => line.includes(`"acpSessionId":"${s1}"`))
  assert.ok(cp1LineIdx > 0)
  const parsedCp1Entry = JSON.parse(rawLines[cp1LineIdx])
  const legacyV1Entry = {
    ...parsedCp2Entry,
    data: {
      version: 1,
      acpSessionId: parsedCp2Entry.data.acpSessionId,
      lastStepIdx: parsedCp2Entry.data.lastStepIdx,
      lastGenMetaIdx: parsedCp2Entry.data.lastGenMetaIdx,
      lastExecMetaIdx: parsedCp2Entry.data.lastExecMetaIdx,
      systemHash: parsedCp2Entry.data.systemHash,
      knownIds: parsedCp2Entry.data.knownIds,
      issuedIds: parsedCp2Entry.data.issuedIds,
      toolsDigest: parsedCp2Entry.data.toolsDigest,
      hasHistory: parsedCp2Entry.data.hasHistory,
    },
  }
  const legacyMultiFile = join(sessionDir, 'legacy-v1-multi.jsonl')
  writeFileSync(
    legacyMultiFile,
    `${rawLines
      .map((l, i) =>
        i === cp1LineIdx
          ? JSON.stringify({ ...parsedCp1Entry, customType: 'ignored-meta' })
          : i === cp2LineIdx
            ? JSON.stringify(legacyV1Entry)
            : l,
      )
      .join('\n')}\n`,
  )
  const smLegV1 = SessionManager.open(legacyMultiFile, sessionDir)
  const mLegV1 = mountOnSm(smLegV1)
  await mLegV1.handlers.get('session_start')({ reason: 'resume' }, mLegV1.ctx)
  assert.deepEqual(
    mLegV1.runtime.branchStates.get(smLegV1.getSessionId())?.candidates.map((c) => c.acpSessionId),
    [s2],
  )
  smLegV1.appendMessage(makeUserMsg('turn 3 legacy v1', 110))
  const resLegV1 = await mLegV1.reg
    .streamSimple(
      model,
      { messages: [sysWithEcho, ...convertToLlm(smLegV1.buildSessionContext().messages)] },
      { sessionId: smLegV1.getSessionId() },
    )
    .result()
  assert.equal(resLegV1.stopReason, 'stop')
  assert.equal(mLegV1.trace.newCount, 0, 'real Pi legacy public v1 multi-turn must fork S2 with 0 session/new')
  assert.deepEqual(mLegV1.trace.forks, [s2])
  const legV1Prompt = promptText(mLegV1.trace.prompts[0])
  assert.equal(legV1Prompt.includes('turn 1'), false)
  assert.equal(legV1Prompt.includes('turn 2'), false)
  assert.equal(legV1Prompt.includes('<conversation_history>'), false)
  assert.equal(legV1Prompt.includes('turn 3 legacy v1'), true)
  await mLegV1.shutdown('quit')

  // onPayload mutation of first answer vs committed projectedStrictKeys must still be rejected (no guard bypass).
  const smLegGuard = SessionManager.open(legacyMultiFile, sessionDir)
  const mLegGuard = mountOnSm(smLegGuard)
  await mLegGuard.handlers.get('session_start')({ reason: 'resume' }, mLegGuard.ctx)
  smLegGuard.appendMessage(makeUserMsg('turn 3 legacy guard', 111))
  const llmMsgs = convertToLlm(smLegGuard.buildSessionContext().messages)
  const firstAssistantIdx = llmMsgs.findIndex((m) => m.role === 'assistant')
  assert.ok(firstAssistantIdx > 0)
  const mutatedLlmMsgs = llmMsgs.map((m, idx) =>
    idx === firstAssistantIdx
      ? { ...m, content: [{ type: 'text', text: 'onPayload-tampered a1' }] }
      : m,
  )
  const resLegGuard = await mLegGuard.reg
    .streamSimple(
      model,
      { messages: [sysWithEcho, ...mutatedLlmMsgs] },
      { sessionId: smLegGuard.getSessionId() },
    )
    .result()
  assert.equal(resLegGuard.stopReason, 'stop')
  assert.equal(mLegGuard.trace.forks.length, 0, 'onPayload mutation on a1 must not bypass projectedStrictKeys guard')
  assert.equal(mLegGuard.trace.newCount, 1)
  await mLegGuard.shutdown('quit')

  // 6. Latest cp2 (S2) DB corrupt on disk -> falls back to earlier cp1 (S1) via fork, zero session/new.
  const s2DbPath = join(home, 'agy', 'conversations', `${s2}.db`)
  rmSync(`${s2DbPath}-wal`, { force: true })
  rmSync(`${s2DbPath}-shm`, { force: true })
  writeFileSync(s2DbPath, 'corrupt-sqlite-header')
  const smCorrupt = SessionManager.open(sessionFile, sessionDir)
  const mCorrupt = mountOnSm(smCorrupt)
  await mCorrupt.handlers.get('session_start')({ reason: 'resume' }, mCorrupt.ctx)
  smCorrupt.appendMessage(makeUserMsg('turn 3 corrupt s2', 12))
  const resCorrupt = await mCorrupt.reg
    .streamSimple(
      model,
      { messages: [sysWithEcho, ...convertToLlm(smCorrupt.buildSessionContext().messages)] },
      { sessionId: smCorrupt.getSessionId() },
    )
    .result()
  assert.equal(resCorrupt.stopReason, 'stop')
  assert.equal(mCorrupt.trace.newCount, 0, 'corrupt latest DB must fork earlier valid cp1, zero session/new')
  assert.deepEqual(mCorrupt.trace.forks, [s1])
  const corruptPrompt = promptText(mCorrupt.trace.prompts[0])
  assert.equal(corruptPrompt.includes('turn 1'), false, 'corrupt latest DB fallback must NOT replay covered turn 1')
  assert.equal(corruptPrompt.includes('turn 2'), true)
  await mCorrupt.shutdown('quit')

  // 7. Control: all candidates invalid (S1.db also corrupt) -> single session/new full replay.
  const s1DbPath = join(home, 'agy', 'conversations', `${s1}.db`)
  rmSync(`${s1DbPath}-wal`, { force: true })
  rmSync(`${s1DbPath}-shm`, { force: true })
  writeFileSync(s1DbPath, 'corrupt-sqlite-header')
  const smAllBad = SessionManager.open(sessionFile, sessionDir)
  const mAllBad = mountOnSm(smAllBad)
  await mAllBad.handlers.get('session_start')({ reason: 'resume' }, mAllBad.ctx)
  smAllBad.appendMessage(makeUserMsg('turn 3 all invalid', 13))
  const resAllBad = await mAllBad.reg
    .streamSimple(
      model,
      { messages: [sysWithEcho, ...convertToLlm(smAllBad.buildSessionContext().messages)] },
      { sessionId: smAllBad.getSessionId() },
    )
    .result()
  assert.equal(resAllBad.stopReason, 'stop')
  assert.equal(mAllBad.trace.newCount, 1, 'all candidates invalid must fall back to single session/new full replay')
  assert.equal(mAllBad.trace.forks.length, 0)
  assert.equal(mAllBad.trace.resumes.length, 0)
  const allBadPrompt = promptText(mAllBad.trace.prompts[0])
  assert.equal(allBadPrompt.includes('<conversation_history>'), true)
  assert.equal(allBadPrompt.includes('turn 1'), true)
  assert.equal(allBadPrompt.includes('turn 2'), true)
  await mAllBad.shutdown('quit')
})

test('#367.9: appendEntry failure leaves markers and tool proof intact for retry, and idempotent post-append/equivalent retirement works', async (t) => {
  const fakeAgy = fileURLToPath(new URL('./fake-agy.mjs', import.meta.url))

  const setupHarness = (subT, prefix, appendBehavior) => {
    const home = isolateHome(subT)
    const sessionDir = mkdtempSync(join(tmpdir(), prefix))
    const children = new Set()
    writeFileSync(
      join(home, 'catalog.json'),
      JSON.stringify({
        models: [{ id: 'gemini-4-argon', name: 'Gemini 4 Argon' }],
        byModel: { 'gemini-4-argon': ['low', 'medium', 'high'] },
        supportsImage: false,
        binaryFingerprint: binaryFingerprint(process.execPath),
      }),
    )
    const spawnFakeAcp = (argv, cwd) => {
      const child = spawn(process.execPath, [fakeAgy, ...argv.slice(1)], {
        cwd,
        env: { ...process.env, FAKE_AGY_REALISTIC_STEPS: '1' },
        stdio: ['pipe', 'pipe', 'pipe'],
      })
      children.add(child)
      let stderr = ''
      child.stderr.on('data', (chunk) => {
        stderr += String(chunk)
      })
      const exited = new Promise((resolve) => {
        child.once('exit', (code, signal) => {
          children.delete(child)
          resolve({ code, signal })
        })
      })
      return {
        stdin: child.stdin,
        stdout: child.stdout,
        exited,
        stderrTail: () => stderr,
        terminate: () => child.kill(),
      }
    }

    const sm = SessionManager.create(sessionDir, sessionDir)
    const piSid = sm.getSessionId()
    const handlers = new Map()
    const registrations = []
    let runtime

    extension(
      {
        registerProvider(_name, def) {
          registrations.push(def)
        },
        registerCommand() {},
        on(event, handler) {
          handlers.set(event, handler)
        },
        appendEntry(customType, data) {
          appendBehavior(sm, customType, data)
        },
      },
      {
        requireDoorstop: false,
        runCommand: async () => ({ code: 0, stdout: '1.5.29', stderr: '' }),
        spawnAcp: spawnFakeAcp,
        createRuntime: (runtimeHost) => {
          runtime = new AntigravityRuntime(runtimeHost)
          return runtime
        },
      },
    )

    const ctx = {
      sessionManager: sm,
      hasUI: false,
      model: { provider, id: 'gemini-4-argon', name: 'Gemini 4 Argon' },
      ui: { setStatus() {}, notify() {} },
    }
    const model = {
      id: 'gemini-4-argon',
      name: 'Gemini 4 Argon',
      api: 'antigravity-acp',
      provider,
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
          description: 'Neutral tool',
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
    const cleanup = async () => {
      await handlers.get('session_shutdown')?.({}, ctx)
      for (const child of children) child.kill()
      rmSync(sessionDir, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 })
    }
    return { home, sm, piSid, handlers, reg: registrations[0], runtime, ctx, model, sysWithTools, cleanup }
  }

  // 1. Clean checkpoint appendEntry throws once -> marker not advanced, verifiedToolSnapshot & DB preserved;
  //    retry succeeds, retires verifiedToolSnapshot, cleans oldToolSid DB, and 3rd call is idempotent.
  await t.test('clean checkpoint retry after appendEntry throw', async (subT) => {
    let throwNextAppend = false
    const h = setupHarness(subT, 'pi-ext-367-9-cp-', (sm, customType, data) => {
      if (throwNextAppend) {
        throwNextAppend = false
        throw new Error('transient checkpoint append failure')
      }
      sm.appendCustomEntry(customType, data)
    })
    try {
      await h.handlers.get('session_start')({ reason: 'startup' }, h.ctx)
      h.sm.appendMessage(makeUserMsg('INPLACE_CALL calc_tool {"value":"retry-cp"}\nSTOP cancelled', 1))
      await h.handlers.get('before_agent_start')({}, h.ctx)
      const r1a = await h.reg
        .streamSimple(
          h.model,
          { messages: [h.sysWithTools, ...convertToLlm(h.sm.buildSessionContext().messages)] },
          { sessionId: h.piSid },
        )
        .result()
      const tc1 = r1a.content.find((b) => b.type === 'toolCall')
      assert.ok(tc1)
      h.sm.appendMessage(r1a)
      h.sm.appendMessage({
        role: 'toolResult',
        toolCallId: tc1.id,
        toolName: tc1.name,
        content: [{ type: 'text', text: 'neutral:calc_tool:retry-cp' }],
        isError: false,
        timestamp: 2,
      })
      await h.handlers.get('turn_start')({}, h.ctx)
      const r1b = await h.reg
        .streamSimple(
          h.model,
          { messages: [h.sysWithTools, ...convertToLlm(h.sm.buildSessionContext().messages)] },
          { sessionId: h.piSid },
        )
        .result()
      assert.equal(r1b.stopReason, 'error')
      const toolSid = h.runtime.conversations.get(h.piSid)?.verifiedToolSnapshot?.acpSessionId
      assert.ok(toolSid)

      h.sm.appendMessage(makeUserMsg('SAY clean-after-tool', 3))
      await h.handlers.get('turn_start')({}, h.ctx)
      const r2 = await h.reg
        .streamSimple(
          h.model,
          { messages: [h.sysWithTools, ...convertToLlm(h.sm.buildSessionContext().messages)] },
          { sessionId: h.piSid },
        )
        .result()
      assert.equal(r2.stopReason, 'stop')
      h.sm.appendMessage(r2)
      const cleanSid = h.runtime.conversations.get(h.piSid)?.lastCleanCheckpoint?.acpSessionId
      assert.ok(cleanSid)
      assert.notEqual(cleanSid, toolSid)

      throwNextAppend = true
      assert.throws(
        () => h.handlers.get('agent_settled')({ aborted: false }, h.ctx),
        /transient checkpoint append failure/,
      )
      assert.equal(
        h.sm.getEntries().filter((e) => e.type === 'custom' && e.customType === 'pi-agy-checkpoint').length,
        0,
      )
      assert.equal(
        h.runtime.conversations.get(h.piSid)?.verifiedToolSnapshot?.acpSessionId,
        toolSid,
        'failed appendEntry must not retire verifiedToolSnapshot',
      )
      assert.equal(existsSync(join(h.home, 'agy', 'conversations', `${toolSid}.db`)), true)
      assert.equal(h.runtime.publishedCheckpointAcpIds.has(cleanSid), false)

      await h.handlers.get('agent_settled')({ aborted: false }, h.ctx)
      const cpsAfterRetry = h.sm
        .getEntries()
        .filter((e) => e.type === 'custom' && e.customType === 'pi-agy-checkpoint')
      assert.equal(cpsAfterRetry.length, 1)
      assert.equal(cpsAfterRetry[0].data.acpSessionId, cleanSid)
      assert.equal(h.runtime.conversations.get(h.piSid)?.verifiedToolSnapshot, undefined)
      assert.equal(existsSync(join(h.home, 'agy', 'conversations', `${toolSid}.db`)), false)
      assert.equal(h.runtime.publishedCheckpointAcpIds.has(cleanSid), true)

      await h.handlers.get('agent_settled')({ aborted: false }, h.ctx)
      assert.equal(
        h.sm.getEntries().filter((e) => e.type === 'custom' && e.customType === 'pi-agy-checkpoint').length,
        1,
      )
    } finally {
      await h.cleanup()
    }
  })

  // 2. Recovery-ref appendEntry throws once -> lastPersistedRecoveryRef does not block retry; retry persists once and 3rd call is idempotent.
  await t.test('recovery-ref retry after appendEntry throw', async (subT) => {
    let throwNextAppend = false
    const h = setupHarness(subT, 'pi-ext-367-9-ref-', (sm, customType, data) => {
      if (throwNextAppend) {
        throwNextAppend = false
        throw new Error('transient recovery-ref append failure')
      }
      sm.appendCustomEntry(customType, data)
    })
    try {
      await h.handlers.get('session_start')({ reason: 'startup' }, h.ctx)
      h.sm.appendMessage(makeUserMsg('INPLACE_CALL calc_tool {"value":"retry-ref"}\nSTOP cancelled', 1))
      await h.handlers.get('before_agent_start')({}, h.ctx)
      const r1a = await h.reg
        .streamSimple(
          h.model,
          { messages: [h.sysWithTools, ...convertToLlm(h.sm.buildSessionContext().messages)] },
          { sessionId: h.piSid },
        )
        .result()
      const tc1 = r1a.content.find((b) => b.type === 'toolCall')
      assert.ok(tc1)
      h.sm.appendMessage(r1a)
      h.sm.appendMessage({
        role: 'toolResult',
        toolCallId: tc1.id,
        toolName: tc1.name,
        content: [{ type: 'text', text: 'neutral:calc_tool:retry-ref' }],
        isError: false,
        timestamp: 2,
      })
      await h.handlers.get('turn_start')({}, h.ctx)
      const r1b = await h.reg
        .streamSimple(
          h.model,
          { messages: [h.sysWithTools, ...convertToLlm(h.sm.buildSessionContext().messages)] },
          { sessionId: h.piSid },
        )
        .result()
      assert.equal(r1b.stopReason, 'error')
      const toolSid = h.runtime.conversations.get(h.piSid)?.verifiedToolSnapshot?.acpSessionId
      assert.ok(toolSid)

      throwNextAppend = true
      assert.throws(
        () => h.handlers.get('agent_settled')({ aborted: false }, h.ctx),
        /transient recovery-ref append failure/,
      )
      assert.equal(
        h.sm.getEntries().filter((e) => e.type === 'custom' && e.customType === 'pi-agy-recovery-ref').length,
        0,
      )
      assert.equal(h.runtime.publishedCheckpointAcpIds.has(toolSid), false)

      await h.handlers.get('agent_settled')({ aborted: false }, h.ctx)
      const refsAfterRetry = h.sm
        .getEntries()
        .filter((e) => e.type === 'custom' && e.customType === 'pi-agy-recovery-ref')
      assert.equal(refsAfterRetry.length, 1)
      assert.equal(refsAfterRetry[0].data.acpSessionId, toolSid)
      assert.equal(h.runtime.publishedCheckpointAcpIds.has(toolSid), true)

      await h.handlers.get('agent_settled')({ aborted: false }, h.ctx)
      assert.equal(
        h.sm.getEntries().filter((e) => e.type === 'custom' && e.customType === 'pi-agy-recovery-ref').length,
        1,
      )
    } finally {
      await h.cleanup()
    }
  })

  // 3. Equivalent persisted entry already on branch (alreadyOnBranch=true, lastPersistedCheckpoint empty)
  //    retires verifiedToolSnapshot and cleans oldToolSid without calling appendEntry.
  await t.test('equivalent persisted entry retires tool proof without appendEntry', async (subT) => {
    let appendCalls = 0
    const h = setupHarness(subT, 'pi-ext-367-9-equiv-', (sm, customType, data) => {
      appendCalls++
      sm.appendCustomEntry(customType, data)
    })
    try {
      await h.handlers.get('session_start')({ reason: 'startup' }, h.ctx)
      h.sm.appendMessage(makeUserMsg('INPLACE_CALL calc_tool {"value":"equiv-cp"}\nSTOP cancelled', 1))
      await h.handlers.get('before_agent_start')({}, h.ctx)
      const r1a = await h.reg
        .streamSimple(
          h.model,
          { messages: [h.sysWithTools, ...convertToLlm(h.sm.buildSessionContext().messages)] },
          { sessionId: h.piSid },
        )
        .result()
      const tc1 = r1a.content.find((b) => b.type === 'toolCall')
      assert.ok(tc1)
      h.sm.appendMessage(r1a)
      h.sm.appendMessage({
        role: 'toolResult',
        toolCallId: tc1.id,
        toolName: tc1.name,
        content: [{ type: 'text', text: 'neutral:calc_tool:equiv-cp' }],
        isError: false,
        timestamp: 2,
      })
      await h.handlers.get('turn_start')({}, h.ctx)
      const r1b = await h.reg
        .streamSimple(
          h.model,
          { messages: [h.sysWithTools, ...convertToLlm(h.sm.buildSessionContext().messages)] },
          { sessionId: h.piSid },
        )
        .result()
      assert.equal(r1b.stopReason, 'error')
      const toolSid = h.runtime.conversations.get(h.piSid)?.verifiedToolSnapshot?.acpSessionId
      assert.ok(toolSid)

      h.sm.appendMessage(makeUserMsg('SAY clean-equiv', 3))
      await h.handlers.get('turn_start')({}, h.ctx)
      const r2 = await h.reg
        .streamSimple(
          h.model,
          { messages: [h.sysWithTools, ...convertToLlm(h.sm.buildSessionContext().messages)] },
          { sessionId: h.piSid },
        )
        .result()
      assert.equal(r2.stopReason, 'stop')
      h.sm.appendMessage(r2)
      const cleanSid = h.runtime.conversations.get(h.piSid)?.lastCleanCheckpoint?.acpSessionId
      assert.ok(cleanSid)

      const { inspectCommittedBranch } = await import('../src/branch.ts')
      const inspPre = inspectCommittedBranch(h.sm, provider)
      h.runtime.syncBranchState(h.piSid, inspPre.state)
      const preCp = h.runtime.captureCheckpoint(h.piSid, inspPre.anchorEvidence)
      assert.ok(preCp)
      assert.equal(h.runtime.conversations.get(h.piSid)?.verifiedToolSnapshot?.acpSessionId, toolSid)
      h.sm.appendCustomEntry('pi-agy-checkpoint', preCp)

      await h.handlers.get('agent_settled')({ aborted: false }, h.ctx)
      assert.equal(appendCalls, 0, 'equivalent persisted entry must not call appendEntry again')
      assert.equal(h.runtime.conversations.get(h.piSid)?.verifiedToolSnapshot, undefined)
      assert.equal(existsSync(join(h.home, 'agy', 'conversations', `${toolSid}.db`)), false)
      assert.equal(h.runtime.publishedCheckpointAcpIds.has(cleanSid), true)
    } finally {
      await h.cleanup()
    }
  })
})
