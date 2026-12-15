import { test } from 'node:test'
import assert from 'node:assert/strict'
import { spawn } from 'node:child_process'
import {
  chmodSync,
  existsSync,
  mkdirSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  rmSync,
  symlinkSync,
  writeFileSync,
} from 'node:fs'
import { homedir, tmpdir } from 'node:os'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { CONTEXT_WINDOW_1M, DEFAULT_CONFIG } from '../src/config.ts'
import {
  bridgeSystemPrompt,
  renderTranscript,
  replayPrompt,
} from '../src/history.ts'
import { CALL_TOOL, CALL_TOOL_NAME, MCP_SERVER_NAME } from '../src/mcp-bridge.ts'
import { requestMessages } from '../src/pi-stream.ts'
import { digest } from '../src/util.ts'
import { LlmError } from '../src/protocol.ts'
import {
  assertDoorstopAligned,
  binaryFingerprint,
  BRIDGE_AGENT,
  defaultHome,
  REQUIRED_DOORSTOP_MODS,
  resolveAgyBinary,
  vendoredAgyBinary,
} from '../src/preflight.ts'
import { AntigravityRuntime } from '../src/runtime.ts'
import { toTokenUsage } from '../src/turn.ts'

const here = dirname(fileURLToPath(import.meta.url))
const fakeAgy = join(here, 'fake-agy.mjs')

function makeTempDir(prefix) {
  return mkdtempSync(join(tmpdir(), prefix))
}

function fakeHost(home, overrides = {}) {
  return {
    config: {
      ...DEFAULT_CONFIG,
      command: overrides.command ?? fakeAgy,
      home,
      requireDoorstop: overrides.requireDoorstop ?? false,
    },
    spawnAcp: (argv, cwd) => {
      const child = spawn(process.execPath, [argv[0], ...argv.slice(1)], {
        cwd,
        env: { ...process.env },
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
    runCommand: async () => ({ code: 0, stdout: '1.5.29\n', stderr: '' }),
    log: { info: () => {}, warn: () => {} },
    onModelsChanged: () => {},
  }
}

function isValidHexBytes(value, allowWildcards) {
  if (typeof value !== 'string' || Buffer.byteLength(value, 'utf8') >= 1024) {
    return false
  }
  const tokens = value.split(/[ \t\r\n]+/).filter(Boolean)
  if (tokens.length === 0 || tokens.length > 256) return false
  return tokens.every(
    (tok) => /^[0-9a-fA-F]{2}$/.test(tok) || (allowWildcards && tok === '??'),
  )
}

test(`assertDoorstopAligned enforces dbghelp.dll and all ${REQUIRED_DOORSTOP_MODS.length} required native mods`, () => {
  const dir = makeTempDir('pi-agy-align-')
  try {
    const bin = join(dir, 'agy.exe')
    const modsDir = join(dir, 'agy-mods')
    mkdirSync(modsDir, { recursive: true })
    writeFileSync(bin, '')
    chmodSync(bin, 0o755)

    // Empty binary path fails closed instead of probing cwd
    assert.throws(
      () => assertDoorstopAligned(''),
      (err) =>
        err instanceof LlmError &&
        err.kind === 'config_error' &&
        /binary path/.test(err.message),
    )

    // Missing dbghelp.dll
    assert.throws(() => assertDoorstopAligned(bin), /missing dbghelp\.dll/)

    // Directory named dbghelp.dll fails closed (must be a regular file)
    mkdirSync(join(dir, 'dbghelp.dll'))
    assert.throws(() => assertDoorstopAligned(bin), /missing dbghelp\.dll/)
    rmSync(join(dir, 'dbghelp.dll'), { recursive: true, force: true })

    // Add regular dbghelp.dll, still missing all required mods
    writeFileSync(join(dir, 'dbghelp.dll'), '')
    assert.throws(
      () => assertDoorstopAligned(bin),
      /missing or disabled required doorstop mods/,
    )

    // Deploy all required mods -> passes
    for (const mod of REQUIRED_DOORSTOP_MODS) {
      writeFileSync(
        join(modsDir, mod),
        JSON.stringify({ name: mod.replace('.json', ''), enabled: true }),
      )
    }
    assert.doesNotThrow(() => assertDoorstopAligned(bin))

    // Disabling or using non-boolean enabled on any mod -> fails fast
    for (const enabled of [false, 'false', 0, null]) {
      writeFileSync(
        join(modsDir, 'no-mcp-timeout.json'),
        JSON.stringify({ name: 'no-mcp-timeout', enabled }),
      )
      assert.throws(() => assertDoorstopAligned(bin), /no-mcp-timeout\.json/)
    }
  } finally {
    rmSync(dir, { recursive: true, force: true })
  }
})

test('shipped agy-mods/*.json matches REQUIRED_DOORSTOP_MODS and mod_loader.c schema', () => {
  const modsDir = join(here, '..', 'agy-mods')
  const files = readdirSync(modsDir)
    .filter((entry) => entry.endsWith('.json'))
    .sort()
  assert.equal(REQUIRED_DOORSTOP_MODS.length, 23)
  assert.deepEqual(files, [...REQUIRED_DOORSTOP_MODS])
  assert.ok(REQUIRED_DOORSTOP_MODS.includes('pre-stream-api-retry.json'))
  assert.ok(!REQUIRED_DOORSTOP_MODS.includes('no-internal-retry.json'))

  const inlinePatchKeys = [
    'symbol',
    'match_mode',
    'offset',
    'patch_offset',
    'pattern',
    'expected',
    'patch',
  ]
  for (const file of files) {
    const buf = readFileSync(join(modsDir, file))
    assert.ok(
      buf.length > 0 && buf.length <= 65536,
      `${file}: size outside 1..MOD_MAX_FILE_BYTES`,
    )
    const raw = buf.toString('utf8')
    assert.ok(
      !/\\u[0-9a-fA-F]{4}/.test(raw),
      `${file}: unsupported \\uXXXX escape for mod_loader.c`,
    )
    const spec = JSON.parse(raw)
    assert.ok(
      spec && typeof spec === 'object' && !Array.isArray(spec),
      `${file}: top-level must be JSON object`,
    )
    for (const key of Object.keys(spec)) {
      assert.ok(
        Buffer.byteLength(key, 'utf8') < 64,
        `${file}: key ${key} exceeds key buffer`,
      )
    }
    assert.equal(spec.name, file.replace(/\.json$/, ''), `${file}: name mismatch`)
    assert.ok(
      Buffer.byteLength(spec.name, 'utf8') < 128,
      `${file}: name exceeds MOD_MAX_NAME_LEN`,
    )
    assert.equal(spec.enabled, true, `${file}: must be enabled`)

    const hasPatchesArray = Object.hasOwn(spec, 'patches')
    const hasInlinePatch = inlinePatchKeys.some((key) => Object.hasOwn(spec, key))
    assert.notEqual(
      hasPatchesArray,
      hasInlinePatch,
      `${file}: must use either patches[] or inline patch fields`,
    )

    const patches = hasPatchesArray ? spec.patches : [spec]
    assert.ok(
      Array.isArray(patches) && patches.length >= 1 && patches.length <= 8,
      `${file}: patch count must be 1..8`,
    )
    for (const [idx, p] of patches.entries()) {
      const ctx = `${file}[${idx}]`
      assert.ok(
        p && typeof p === 'object' && !Array.isArray(p),
        `${ctx}: patch must be object`,
      )
      for (const key of Object.keys(p)) {
        assert.ok(
          Buffer.byteLength(key, 'utf8') < 64,
          `${ctx}: key ${key} exceeds key buffer`,
        )
      }
      assert.equal(typeof p.symbol, 'string', `${ctx}: symbol must be string`)
      assert.ok(
        p.symbol.length > 0 && Buffer.byteLength(p.symbol, 'utf8') < 512,
        `${ctx}: symbol length out of bounds`,
      )
      assert.ok(isValidHexBytes(p.patch, false), `${ctx}: invalid patch hex`)
      const mode = p.match_mode === undefined ? 'offset' : p.match_mode
      if (mode === 'offset') {
        assert.equal(
          p.patch_offset,
          undefined,
          `${ctx}: offset mode cannot specify patch_offset`,
        )
        assert.equal(
          p.pattern,
          undefined,
          `${ctx}: offset mode cannot specify pattern`,
        )
        const offset = p.offset === undefined ? 0 : p.offset
        assert.ok(
          Number.isSafeInteger(offset) && offset >= 0,
          `${ctx}: offset mode requires non-negative integer offset`,
        )
        assert.ok(
          isValidHexBytes(p.expected, true),
          `${ctx}: offset mode requires valid expected hex`,
        )
      } else if (mode === 'pattern') {
        assert.equal(
          p.offset,
          undefined,
          `${ctx}: pattern mode cannot specify offset`,
        )
        assert.ok(
          isValidHexBytes(p.pattern, true),
          `${ctx}: pattern mode requires valid pattern hex`,
        )
        const patchOffset = p.patch_offset === undefined ? 0 : p.patch_offset
        assert.ok(
          Number.isSafeInteger(patchOffset),
          `${ctx}: pattern mode requires integer patch_offset`,
        )
        if (p.expected !== undefined) {
          assert.ok(
            isValidHexBytes(p.expected, true),
            `${ctx}: invalid optional expected hex`,
          )
        }
      } else {
        assert.fail(`${ctx}: invalid match_mode ${String(p.match_mode)}`)
      }
    }
  }

  const preStreamRetry = JSON.parse(
    readFileSync(join(modsDir, 'pre-stream-api-retry.json'), 'utf8'),
  )
  assert.deepEqual(preStreamRetry.patches, [
    {
      symbol:
        'google3/third_party/oneharness/internal/core/core.(*Machine).completeModelError',
      match_mode: 'pattern',
      pattern:
        '4c 8b 2f 0f 1f 44 00 00 49 81 fd ff ff ff 7f 73 20 4d 8b 7c 24 20 49 83 ff 01 7e 15',
      patch_offset: 3,
      patch: '49 83 39 00 75 28 48 83 7c 24 70 00 7f 20',
    },
    {
      symbol:
        'google3/third_party/oneharness/internal/core/core.(*Machine).completeModelError',
      match_mode: 'pattern',
      pattern:
        '49 8d 4f ff 0f 1f 84 00 00 00 00 00 49 39 cd 0f 8c ?? ?? ?? ??',
      patch_offset: 4,
      patch: '49 83 fd 02 73 0b 66 90',
    },
  ])

  const noRetryNotices = JSON.parse(
    readFileSync(join(modsDir, 'no-retry-notices.json'), 'utf8'),
  )
  assert.deepEqual(noRetryNotices.patches, [
    {
      symbol:
        'google3/third_party/oneharness/internal/core/core.(*Machine).completeModelError',
      match_mode: 'pattern',
      pattern:
        '45 31 c9 41 ba 04 00 00 00 48 8b 84 24 ?? ?? ?? ?? 48 8b 9c 24 ?? ?? ?? ?? e8 ?? ?? ?? ??',
      patch_offset: 25,
      patch: '90 90 90 90 90',
    },
    {
      symbol:
        'google3/third_party/oneharness/internal/core/core.(*Machine).finishModelOutput',
      match_mode: 'pattern',
      pattern:
        '48 8b 50 08 48 8b 4a 48 0f b6 7a 50 8b 72 54 48 8d 44 24 48 e8 ?? ?? ?? ??',
      patch_offset: 4,
      patch: '31 c9 90 90',
    },
  ])
})

test('runtime enforces doorstop alignment when requireDoorstop is true', async () => {
  const home = makeTempDir('pi-agy-req-')
  const runtime = new AntigravityRuntime(
    fakeHost(home, { requireDoorstop: true }),
  )
  try {
    await assert.rejects(() => runtime.warmup(), /missing dbghelp\.dll/)
  } finally {
    await runtime.dispose()
    rmSync(home, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 })
  }
})

test('AGY_DOORSTOP_DISABLE=1 fails required doorstop preflight with permanent config_error while internal test-harness requireDoorstop: false skips preflight', async () => {
  const dir = makeTempDir('pi-agy-disable-')
  const home = makeTempDir('pi-agy-disable-home-')
  try {
    const bin = join(dir, 'agy.exe')
    const modsDir = join(dir, 'agy-mods')
    mkdirSync(modsDir, { recursive: true })
    writeFileSync(bin, '')
    chmodSync(bin, 0o755)
    writeFileSync(join(dir, 'dbghelp.dll'), '')
    for (const mod of REQUIRED_DOORSTOP_MODS) {
      writeFileSync(
        join(modsDir, mod),
        JSON.stringify({ name: mod.replace('.json', ''), enabled: true }),
      )
    }

    // Enabled by default and with AGY_DOORSTOP_DISABLE=0.
    assert.doesNotThrow(() => assertDoorstopAligned(bin, {}, 'win32'))
    assert.doesNotThrow(() =>
      assertDoorstopAligned(bin, { AGY_DOORSTOP_DISABLE: '0' }, 'win32'),
    )

    // AGY_DOORSTOP_DISABLE=1 fails explicitly with permanent config_error LlmError.
    for (const env of [
      { AGY_DOORSTOP_DISABLE: '1' },
      { agy_doorstop_disable: '1' },
    ]) {
      assert.throws(
        () => assertDoorstopAligned(bin, env, 'win32'),
        (err) =>
          err instanceof LlmError &&
          err.code === 'PROVIDER_ERROR' &&
          err.kind === 'config_error' &&
          err.disposition === 'permanent' &&
          /AGY_DOORSTOP_DISABLE=1 disables required doorstop patches; unset AGY_DOORSTOP_DISABLE$/.test(
            err.message,
          ),
      )
    }

    // Runtime with inherited process.env.AGY_DOORSTOP_DISABLE=1:
    const prev = process.env.AGY_DOORSTOP_DISABLE
    process.env.AGY_DOORSTOP_DISABLE = '1'
    const reqRuntime = new AntigravityRuntime(
      fakeHost(home, { command: bin, requireDoorstop: true }),
    )
    const optOutRuntime = new AntigravityRuntime(
      fakeHost(home, { requireDoorstop: false }),
    )
    try {
      await assert.rejects(
        () => reqRuntime.warmup(),
        (err) =>
          err instanceof LlmError &&
          err.code === 'PROVIDER_ERROR' &&
          err.kind === 'config_error' &&
          err.disposition === 'permanent' &&
          /AGY_DOORSTOP_DISABLE=1 disables required doorstop patches; unset AGY_DOORSTOP_DISABLE$/.test(
            err.message,
          ),
      )
      await assert.doesNotReject(() => optOutRuntime.warmup())
    } finally {
      if (prev === undefined) delete process.env.AGY_DOORSTOP_DISABLE
      else process.env.AGY_DOORSTOP_DISABLE = prev
      await reqRuntime.dispose()
      await optOutRuntime.dispose()
    }
  } finally {
    rmSync(dir, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 })
    rmSync(home, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 })
  }
})

test('cached preflight re-checks assertDoorstopAligned before respawning an idle/exited worker', async () => {
  const dir = makeTempDir('pi-agy-preflight-cache-')
  const aliasRoot = makeTempDir('pi-agy-preflight-alias-')
  const home = makeTempDir('pi-agy-preflight-cache-home-')
  const prevDisable = process.env.AGY_DOORSTOP_DISABLE
  delete process.env.AGY_DOORSTOP_DISABLE
  try {
    const bin = join(dir, 'agy.exe')
    const modsDir = join(dir, 'agy-mods')
    mkdirSync(modsDir, { recursive: true })
    writeFileSync(bin, '')
    chmodSync(bin, 0o755)
    writeFileSync(join(dir, 'dbghelp.dll'), '')
    for (const mod of REQUIRED_DOORSTOP_MODS) {
      writeFileSync(
        join(modsDir, mod),
        JSON.stringify({ name: mod.replace('.json', ''), enabled: true }),
      )
    }

    const spawnedBinaries = []
    const baseHost = fakeHost(home, { command: bin, requireDoorstop: true })
    const runtime = new AntigravityRuntime({
      ...baseHost,
      spawnAcp: (argv, cwd) => {
        spawnedBinaries.push(argv[0])
        return baseHost.spawnAcp([fakeAgy, ...argv.slice(1)], cwd)
      },
    })
    try {
      // 1. Initial warmup caches preflight and closes the idle warmup process.
      await runtime.warmup()
      assert.equal(spawnedBinaries.length, 1)
      assert.equal(spawnedBinaries[0], bin)
      assert.equal(runtime.process, undefined)

      // 2. Disabling a required mod must fail cached preflight on the next spawn without launching.
      writeFileSync(
        join(modsDir, 'no-lazy-mcp.json'),
        JSON.stringify({ name: 'no-lazy-mcp', enabled: false }),
      )
      await assert.rejects(
        () => runtime.warmup({ force: true }),
        (err) =>
          err instanceof LlmError &&
          err.code === 'PROVIDER_ERROR' &&
          err.kind === 'config_error' &&
          err.disposition === 'permanent' &&
          /no-lazy-mcp\.json/.test(err.message),
      )
      assert.equal(spawnedBinaries.length, 1, 'disabled mod must reject before spawning')

      // 3. Re-enable mod, set AGY_DOORSTOP_DISABLE=1 -> must also fail cached preflight without launching.
      writeFileSync(
        join(modsDir, 'no-lazy-mcp.json'),
        JSON.stringify({ name: 'no-lazy-mcp', enabled: true }),
      )
      process.env.AGY_DOORSTOP_DISABLE = '1'
      await assert.rejects(
        () => runtime.warmup({ force: true }),
        (err) =>
          err instanceof LlmError &&
          err.code === 'PROVIDER_ERROR' &&
          err.kind === 'config_error' &&
          err.disposition === 'permanent' &&
          /AGY_DOORSTOP_DISABLE=1/.test(err.message),
      )
      assert.equal(spawnedBinaries.length, 1, 'AGY_DOORSTOP_DISABLE=1 must reject before spawning')

      // 4. Switching to an alias with the same binaryFingerprint must miss cache and launch the new path.
      delete process.env.AGY_DOORSTOP_DISABLE
      const aliasDir = join(aliasRoot, 'alias-bin')
      symlinkSync(dir, aliasDir, process.platform === 'win32' ? 'junction' : 'dir')
      const binAlias = join(aliasDir, 'agy.exe')
      assert.equal(binaryFingerprint(binAlias), binaryFingerprint(bin))
      baseHost.config.command = binAlias
      await runtime.warmup({ force: true })
      assert.equal(spawnedBinaries.length, 2)
      assert.equal(spawnedBinaries[1], binAlias)
    } finally {
      await runtime.dispose()
    }
  } finally {
    if (prevDisable === undefined) delete process.env.AGY_DOORSTOP_DISABLE
    else process.env.AGY_DOORSTOP_DISABLE = prevDisable
    rmSync(dir, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 })
    rmSync(aliasRoot, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 })
    rmSync(home, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 })
  }
})

test('runtime advertises raw tool schemas directly without compaction or pi_await_result', async () => {
  const home = makeTempDir('pi-agy-raw-')
  const runtime = new AntigravityRuntime(fakeHost(home))
  const longDesc = 'D'.repeat(4000)
  const bigTool = {
    name: 'huge_tool',
    description: longDesc,
    parameters: {
      type: 'object',
      properties: {
        payload: { type: 'string', description: 'P'.repeat(800) },
      },
      required: ['payload'],
    },
  }
  try {
    for await (const _chunk of runtime.stream({
      model: 'gemini-4-argon',
      sessionId: 'RAW-ALIGNED',
      messages: [
        { id: 'u1', role: 'user', content: [{ type: 'text', text: 'hello' }] },
      ],
      tools: [bigTool],
    })) {
      // drain
    }
    const conv = runtime.conversations.get('RAW-ALIGNED')
    assert.ok(conv?.session)
    const listed = runtime.listTools(conv.session.tenantKey)
    assert.equal(listed.length, 2)
    assert.equal(listed[0].name, 'huge_tool')
    assert.equal(listed[0].description, longDesc)
    assert.equal(listed[1].name, CALL_TOOL_NAME)
    assert.equal(runtime.contextWindowFor('any-model'), CONTEXT_WINDOW_1M)
    assert.equal(runtime.status().contextWindow, CONTEXT_WINDOW_1M)
  } finally {
    await runtime.dispose()
    rmSync(home, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 })
  }
})

test('replayPrompt sends >200 KB history in a single shot without truncation', () => {
  const hugeHistory = [
    {
      role: 'user',
      content: [{ type: 'text', text: `FIRST_${'A'.repeat(240_000)}` }],
    },
    {
      role: 'assistant',
      content: [{ type: 'text', text: 'LAST_MARKER' }],
    },
  ]
  const input = [{ role: 'user', content: [{ type: 'text', text: 'GO' }] }]
  const blocks = replayPrompt(hugeHistory, input)
  const text = blocks.map((b) => b.text).join('')
  assert.ok(Buffer.byteLength(text, 'utf8') > 240_000)
  assert.ok(text.includes('FIRST_AAAA'))
  assert.ok(text.includes('LAST_MARKER'))
  assert.ok(text.endsWith('GO'))
})

test('toTokenUsage normalizes cumulative multi-step prompt buckets to single-call occupancy', () => {
  const usage = toTokenUsage(
    {
      inputTokens: 100_000,
      cachedReadTokens: 300_000,
      outputTokens: 5_000,
      thoughtTokens: 1_000,
    },
    4,
    { contextTokens: 120_000 },
  )
  assert.ok(usage)
  assert.equal(usage.totalTokens, 120_000)
  assert.equal(usage.inputTokens + (usage.cacheReadTokens ?? 0), 118_750)
  assert.equal(usage.outputTokens, 5_000)
  assert.equal(usage.reasoningTokens, 1_000)

  // Fallback branch: zero-prompt lastSegmentUsage preserves cumulative prompt buckets and scales output by calls.
  const fallback = toTokenUsage(
    {
      inputTokens: 40_000,
      cachedReadTokens: 120_000,
      outputTokens: 4_000,
    },
    4,
    { lastSegmentUsage: { inputTokens: 0, cachedReadTokens: 0, outputTokens: 4_000 } },
  )
  assert.ok(fallback)
  assert.equal(fallback.inputTokens + (fallback.cacheReadTokens ?? 0), 40_000)
  assert.equal(fallback.totalTokens, 41_000)
})

test('OOBE vendor/agy is resolved by default on Windows and passes doorstop alignment', (t) => {
  if (process.platform !== 'win32' || !existsSync(vendoredAgyBinary())) {
    t.skip('vendor/agy is only present on Windows after npm run pin-agy')
    return
  }
  const resolved = resolveAgyBinary('')
  assert.equal(resolved, vendoredAgyBinary())
  assert.doesNotThrow(() => assertDoorstopAligned(resolved))
})

test('bridgeSystemPrompt and MCP descriptors neutralize Pi wording and gate <conversation_history> note', () => {
  const piWording = /\bpi\b|pi[_-]|_pi\b/i
  const withHistory = bridgeSystemPrompt('Custom instructions.', { hasHistory: true })
  assert.ok(withHistory.startsWith('Custom instructions.\n\n'))
  assert.doesNotMatch(withHistory, piWording)
  assert.ok(!withHistory.includes('<system_instructions>'))
  assert.ok(withHistory.includes('<conversation_history>'))

  assert.equal(MCP_SERVER_NAME, 'host')
  assert.equal(CALL_TOOL_NAME, 'call_tool')
  assert.equal(BRIDGE_AGENT, 'host-bridge')
  assert.doesNotMatch(JSON.stringify(CALL_TOOL), piWording)
  const prevPiAgyHome = process.env.PI_AGY_HOME
  delete process.env.PI_AGY_HOME
  try {
    const homeSuffix = defaultHome().slice(homedir().length)
    assert.doesNotMatch(homeSuffix, piWording)
    assert.doesNotMatch(join(homeSuffix, 'workspace'), piWording)
    assert.ok(!homeSuffix.toLowerCase().includes('.pi'))
  } finally {
    if (prevPiAgyHome !== undefined) process.env.PI_AGY_HOME = prevPiAgyHome
  }
  const replayed = replayPrompt(
    [{ role: 'user', content: [{ type: 'text', text: 'earlier' }] }],
    [{ role: 'user', content: [{ type: 'text', text: 'latest' }] }],
  )
  assert.ok(replayed[0].type === 'text' && replayed[0].text.includes('<conversation_history>'))
  assert.doesNotMatch(JSON.stringify(replayed), piWording)

  const fresh = bridgeSystemPrompt('Custom instructions.', { hasHistory: false })
  assert.ok(fresh.startsWith('Custom instructions.\n\n'))
  assert.ok(!fresh.includes('<conversation_history>'))
  assert.ok(fresh.includes(CALL_TOOL_NAME))

  const noToolsNoHistory = bridgeSystemPrompt('  Custom instructions.  ', {
    hasHistory: false,
    hasTools: false,
  })
  assert.equal(noToolsNoHistory, 'Custom instructions.')
  assert.equal(
    bridgeSystemPrompt('   ', { hasHistory: false, hasTools: false }),
    '',
  )
  assert.equal(
    bridgeSystemPrompt(undefined, { hasHistory: false, hasTools: false }),
    '',
  )
  const historyOnly = bridgeSystemPrompt('Custom.', {
    hasHistory: true,
    hasTools: false,
  })
  assert.ok(!historyOnly.includes(CALL_TOOL_NAME))
  assert.ok(historyOnly.includes('<conversation_history>'))

  const bare = bridgeSystemPrompt()
  assert.ok(bare.includes(CALL_TOOL_NAME))
  assert.ok(bare.includes('<conversation_history>'))

  const transcript = renderTranscript([
    {
      role: 'assistant',
      content: [{ type: 'tool-call', id: 'c1', name: 'read_file', arguments: '{}' }],
    },
  ])
    .map((b) => (b.type === 'text' ? b.text : ''))
    .join('')
  assert.ok(transcript.includes('[Prior action #1: called read_file with no arguments]'))
  assert.ok(!transcript.includes('<tool_call'))
  assert.ok(!transcript.includes('mcp_host_'))
})

test('digest canonicalizes object keys and requestMessages ignores volatile Pi metadata', () => {
  assert.equal(
    digest({ b: 2, a: { y: 1, x: 2 } }),
    digest({ a: { x: 2, y: 1 }, b: 2 }),
  )
  const [m1] = requestMessages([
    {
      role: 'assistant',
      provider: 'antigravity-acp',
      content: [{ type: 'text', text: 'hello' }],
      timestamp: 100,
      usage: { input: 10, output: 5, cacheRead: 0, cacheWrite: 0, totalTokens: 15, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
    },
  ])
  const [m2] = requestMessages([
    {
      role: 'assistant',
      provider: 'antigravity-acp',
      content: [{ type: 'text', text: 'hello' }],
      timestamp: 999,
      usage: { input: 20, output: 8, cacheRead: 1, cacheWrite: 0, totalTokens: 29, cost: { input: 1, output: 1, cacheRead: 0, cacheWrite: 0, total: 2 } },
    },
  ])
  assert.equal(m1.id, m2.id)
})
