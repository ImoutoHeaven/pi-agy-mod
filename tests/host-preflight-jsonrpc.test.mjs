import assert from 'node:assert/strict'
import { spawn } from 'node:child_process'
import { EventEmitter } from 'node:events'
import {
  chmodSync,
  existsSync,
  linkSync,
  mkdirSync,
  readdirSync,
  readFileSync,
  statSync,
  symlinkSync,
  utimesSync,
  writeFileSync,
} from 'node:fs'
import { tmpdir } from 'node:os'
import { delimiter, dirname, join } from 'node:path'
import { PassThrough } from 'node:stream'
import { test } from 'node:test'
import { fileURLToPath, pathToFileURL } from 'node:url'
import { addCleanup, makeTempDir as makeTempRoot } from './helpers/temp.mjs'
import { AcpProcess } from '../src/acp-process.ts'
import {
  buildAgyEnv,
  redactStderr,
  runCommand,
  spawnAcp,
  terminateProcessTree,
} from '../src/host.ts'
import {
  JsonRpcClosedError,
  JsonRpcPeer,
  JsonRpcRemoteError,
  MAX_LINE_CHARS,
} from '../src/jsonrpc.ts'
import { hasAnyLiveSessionOwner } from './helpers/runtime.mjs'
import {
  isDefaultPiAgyHome,
  prepareHome,
  registerHomePid,
  resolveAgyBinary,
  syncOAuthToken,
  unregisterHomePid,
} from '../src/preflight.ts'
import { AntigravityRuntime, mapError } from '../src/runtime.ts'
import { DEFAULT_CONFIG, writeQuotaDisplayPreference } from '../src/config.ts'
import { LlmError } from '../src/protocol.ts'
import {
  atomicWriteFile,
  digest,
  ensureRealDirectory,
  isPathContained,
  isProcessAlive,
} from '../src/util.ts'

const here = dirname(fileURLToPath(import.meta.url))
const repoRoot = dirname(here)
const fakeAgy = join(here, 'fake-agy.mjs')

test('isDefaultPiAgyHome matches normalized default path and rejects custom homes', (t) => {
  const userHome = makeTempRoot(t, 'pi-default-home-')
  const expected = join(userHome, '.cache', 'antigravity-acp')
  assert.equal(isDefaultPiAgyHome(expected, userHome), true)
  assert.equal(
    isDefaultPiAgyHome(join(expected, '..', 'antigravity-acp'), userHome),
    true,
  )
  assert.equal(isDefaultPiAgyHome(join(userHome, 'custom-home'), userHome), false)
  assert.equal(
    isDefaultPiAgyHome(expected.toUpperCase(), userHome, 'win32'),
    true,
  )
})

function tryFileSymlink(target, path) {
  try {
    symlinkSync(target, path)
    return true
  } catch (error) {
    if (process.platform === 'win32' && error?.code === 'EPERM') return false
    throw error
  }
}

test('atomicWriteFile writes atomically and rejects symlink and directory targets', (t) => {
  const root = makeTempRoot(t, 'pi-atomic-')
  const target = join(root, 'data.txt')
  atomicWriteFile(target, 'hello-world', { mode: 0o600 })
  assert.equal(readFileSync(target, 'utf8'), 'hello-world')
  assert.deepEqual(
    readdirSync(root).filter((name) => name.endsWith('.tmp')),
    [],
  )

  const outside = join(root, 'outside.txt')
  writeFileSync(outside, 'original')
  const linkPath = join(root, 'link.txt')
  if (!tryFileSymlink(outside, linkPath)) {
    t.skip('file symlinks require elevated privileges on Windows')
    return
  }
  assert.throws(() => atomicWriteFile(linkPath, 'hijacked'), /symlink|non-regular/i)
  assert.equal(readFileSync(outside, 'utf8'), 'original')

  const dirPath = join(root, 'subdir')
  mkdirSync(dirPath)
  assert.throws(() => atomicWriteFile(dirPath, 'hijacked'), /symlink|non-regular/i)

  // ifChanged skips rewrite when regular content matches and still rejects symlinks.
  const before = statSync(target, { bigint: true })
  atomicWriteFile(target, 'hello-world', { ifChanged: true })
  assert.equal(statSync(target, { bigint: true }).ino, before.ino)
  assert.throws(
    () => atomicWriteFile(linkPath, 'original', { ifChanged: true }),
    /symlink|non-regular/i,
  )
})

test('isPathContained enforces strict containment inside root', () => {
  assert.equal(isPathContained('/tmp/root', '/tmp/root/a/b'), true)
  assert.equal(isPathContained('/tmp/root', '/tmp/root/..foo'), true)
  assert.equal(isPathContained('/tmp/root', '/tmp/root/..dir/a.jsonl'), true)
  assert.equal(isPathContained('/tmp/root', '/tmp/root'), false)
  assert.equal(isPathContained('/tmp/root', '/tmp/root/..'), false)
  assert.equal(isPathContained('/tmp/root', '/tmp/root/../escape'), false)
  assert.equal(isPathContained('/tmp/root', '/tmp/root-other/a'), false)
  assert.equal(isPathContained('/tmp/root', '/tmp/outside'), false)
})

test(
  'atomicWriteFile applies 0o600 permissions on POSIX',
  { skip: process.platform === 'win32' },
  (t) => {
    const root = makeTempRoot(t, 'pi-atomic-mode-')
    const target = join(root, 'secret')
    atomicWriteFile(target, 'secret-token', { mode: 0o600 })
    assert.equal(statSync(target).mode & 0o777, 0o600)
  },
)

test('syncOAuthToken enforces custom PI_AGY_HOME isolation, skips symlinked/same-file sources, and rejects symlinked targets', (t) => {
  const root = makeTempRoot(t, 'pi-oauth-sync-')
  const userHome = join(root, 'user')
  const defaultPiHome = join(userHome, '.cache', 'antigravity-acp')
  const customPiHome = join(root, 'custom-pi-home')
  const cliDir = join(userHome, '.gemini', 'antigravity-cli')
  const envCliDir = join(root, 'env-cli')
  const envAgyDir = join(root, 'env-agy')
  mkdirSync(cliDir, { recursive: true })
  mkdirSync(envCliDir, { recursive: true })
  mkdirSync(envAgyDir, { recursive: true })

  // 1. Custom PI_AGY_HOME stays isolated and never copies from defaultAgyHomes.
  writeFileSync(join(cliDir, 'antigravity-oauth-token'), 'global-token')
  syncOAuthToken(customPiHome, userHome, {})
  assert.equal(existsSync(join(customPiHome, 'agy', 'antigravity-oauth-token')), false)

  // 2. Symlinked source token is skipped; falls back to next regular file.
  const secretFile = join(root, 'outside-secret')
  writeFileSync(secretFile, 'do-not-copy')
  if (!tryFileSymlink(secretFile, join(envCliDir, 'antigravity-oauth-token'))) {
    t.skip('file symlinks require elevated privileges on Windows')
    return
  }
  writeFileSync(join(envAgyDir, 'antigravity-oauth-token'), 'regular-agy-token')
  syncOAuthToken(defaultPiHome, userHome, {
    ANTIGRAVITY_CLI_HOME: envCliDir,
    AGY_HOME: envAgyDir,
  })
  const dstToken = join(defaultPiHome, 'agy', 'antigravity-oauth-token')
  assert.equal(readFileSync(dstToken, 'utf8'), 'regular-agy-token')
  assert.deepEqual(
    readdirSync(join(defaultPiHome, 'agy')).filter((name) => name.endsWith('.tmp')),
    [],
  )

  // 3. Same-file path (ANTIGRAVITY_CLI_HOME === join(defaultPiHome, 'agy')) is a no-op.
  const beforeIno = statSync(dstToken, { bigint: true }).ino
  syncOAuthToken(defaultPiHome, userHome, {
    ANTIGRAVITY_CLI_HOME: join(defaultPiHome, 'agy'),
  })
  assert.equal(statSync(dstToken, { bigint: true }).ino, beforeIno)

  // 4. Hardlink same-file (dev, ino) is also a no-op even if mtime matches or differs.
  const hardlinkDir = join(root, 'hardlink-cli')
  mkdirSync(hardlinkDir, { recursive: true })
  linkSync(dstToken, join(hardlinkDir, 'antigravity-oauth-token'))
  syncOAuthToken(defaultPiHome, userHome, { ANTIGRAVITY_CLI_HOME: hardlinkDir })
  assert.equal(statSync(dstToken, { bigint: true }).ino, beforeIno)

  // 5. Rejects symlinked dst token file.
  const userHome2 = join(root, 'user2')
  const defaultPiHome2 = join(userHome2, '.cache', 'antigravity-acp')
  mkdirSync(join(defaultPiHome2, 'agy'), { recursive: true })
  const decoyTarget = join(root, 'decoy-dst')
  writeFileSync(decoyTarget, 'untouched')
  symlinkSync(decoyTarget, join(defaultPiHome2, 'agy', 'antigravity-oauth-token'))
  assert.throws(
    () => syncOAuthToken(defaultPiHome2, userHome2, { ANTIGRAVITY_CLI_HOME: envAgyDir }),
    /symlink|non-regular/i,
  )
  assert.equal(readFileSync(decoyTarget, 'utf8'), 'untouched')

  // 6. Rejects symlinked appData (home/agy).
  const userHome3 = join(root, 'user3')
  const defaultPiHome3 = join(userHome3, '.cache', 'antigravity-acp')
  mkdirSync(defaultPiHome3, { recursive: true })
  const decoyAppData = join(root, 'decoy-appdata')
  mkdirSync(decoyAppData, { recursive: true })
  symlinkSync(decoyAppData, join(defaultPiHome3, 'agy'), 'junction')
  assert.throws(
    () => syncOAuthToken(defaultPiHome3, userHome3, { ANTIGRAVITY_CLI_HOME: envAgyDir }),
    /symlink|non-directory/i,
  )
  assert.equal(existsSync(join(decoyAppData, 'antigravity-oauth-token')), false)
})

test(
  'syncOAuthToken writes token with 0o600 permissions on POSIX',
  { skip: process.platform === 'win32' },
  (t) => {
    const root = makeTempRoot(t, 'pi-oauth-mode-')
    const userHome = join(root, 'user')
    const defaultPiHome = join(userHome, '.cache', 'antigravity-acp')
    const cliDir = join(userHome, '.gemini', 'antigravity-cli')
    mkdirSync(cliDir, { recursive: true })
    const src = join(cliDir, 'antigravity-oauth-token')
    writeFileSync(src, 'mode-check-token', { mode: 0o644 })
    utimesSync(src, 1_700_000_500, 1_700_000_500)
    syncOAuthToken(defaultPiHome, userHome, {})
    const dst = join(defaultPiHome, 'agy', 'antigravity-oauth-token')
    assert.equal(statSync(dst).mode & 0o777, 0o600)
  },
)

test('prepareHome rejects symlinked settings.json, writes atomically, and warns instead of throwing on OAuth sync failure', (t) => {
  const root = makeTempRoot(t, 'pi-prepare-home-')
  const userHome = join(root, 'user')
  const defaultPiHome = join(userHome, '.cache', 'antigravity-acp')
  mkdirSync(join(defaultPiHome, 'agy'), { recursive: true })

  // 1. Symlinked OAuth token warns via onWarn and does not abort prepareHome.
  const decoyToken = join(root, 'decoy-token')
  writeFileSync(decoyToken, 'keep')
  if (!tryFileSymlink(decoyToken, join(defaultPiHome, 'agy', 'antigravity-oauth-token'))) {
    t.skip('file symlinks require elevated privileges on Windows')
    return
  }
  const warnings = []
  const workspace = prepareHome(defaultPiHome, userHome, {}, (msg) =>
    warnings.push(msg),
  )
  assert.equal(existsSync(workspace), true)
  assert.equal(warnings.length, 1)
  assert.match(warnings[0], /OAuth token sync/i)
  assert.equal(readFileSync(decoyToken, 'utf8'), 'keep')
  assert.deepEqual(
    readdirSync(join(defaultPiHome, 'agy')).filter((name) => name.endsWith('.tmp')),
    [],
  )

  // 2. Symlinked settings.json is rejected even when its target already matches desired JSON.
  const home2 = join(root, 'home2')
  mkdirSync(join(home2, 'agy'), { recursive: true })
  const decoySettings = join(root, 'decoy-settings.json')
  writeFileSync(
    decoySettings,
    `${JSON.stringify({ toolPermission: 'request-review', agentMode: '' }, null, 2)}\n`,
  )
  symlinkSync(decoySettings, join(home2, 'agy', 'settings.json'))
  assert.throws(
    () => prepareHome(home2, userHome, {}),
    /symlink|non-regular/i,
  )

  // 3. Symlinked parent directory home/agy is rejected and settings.json is never written outside.
  const home3 = join(root, 'home3')
  mkdirSync(home3, { recursive: true })
  const externalAgy = join(root, 'external-agy-dir')
  mkdirSync(externalAgy, { recursive: true })
  symlinkSync(externalAgy, join(home3, 'agy'), 'junction')
  assert.throws(
    () => prepareHome(home3, userHome, {}),
    /symlink|non-directory/i,
  )
  assert.equal(existsSync(join(externalAgy, 'settings.json')), false)

  // 4. Symlinked parent directory home/config is rejected before writing bridge plugin files.
  const home4 = join(root, 'home4')
  mkdirSync(home4, { recursive: true })
  const externalConfig = join(root, 'external-config-dir')
  mkdirSync(externalConfig, { recursive: true })
  symlinkSync(externalConfig, join(home4, 'config'), 'junction')
  assert.throws(
    () => prepareHome(home4, userHome, {}),
    /symlink|non-directory/i,
  )
  assert.equal(existsSync(join(externalConfig, 'plugins')), false)
})

test('writeQuotaDisplayPreference and prepareHome handle UTF-8 BOM and refuse to overwrite corrupt settings.json', (t) => {
  const root = makeTempRoot(t, 'pi-settings-bom-corrupt-')
  const userHome = join(root, 'user')

  // 1. Valid UTF-8 BOM-prefixed settings.json preserves unrelated keys in both helpers.
  const bomPrefHome = join(root, 'bom-pref')
  mkdirSync(bomPrefHome, { recursive: true })
  const bomPrefSettings = join(bomPrefHome, 'settings.json')
  writeFileSync(
    bomPrefSettings,
    '\uFEFF{"customKey":"keep-pref","existing":42}\n',
    'utf8',
  )
  writeQuotaDisplayPreference(bomPrefHome, 'remaining')
  assert.deepEqual(JSON.parse(readFileSync(bomPrefSettings, 'utf8')), {
    customKey: 'keep-pref',
    existing: 42,
    quotaDisplay: 'remaining',
  })

  const bomPrepareHome = join(root, 'bom-prepare')
  mkdirSync(join(bomPrepareHome, 'agy'), { recursive: true })
  const bomPrepareSettings = join(bomPrepareHome, 'agy', 'settings.json')
  writeFileSync(
    bomPrepareSettings,
    '\uFEFF{"customKey":"keep-prepare","quotaDisplay":"remaining"}\n',
    'utf8',
  )
  prepareHome(bomPrepareHome, userHome, {})
  assert.deepEqual(JSON.parse(readFileSync(bomPrepareSettings, 'utf8')), {
    customKey: 'keep-prepare',
    quotaDisplay: 'remaining',
    toolPermission: 'request-review',
    agentMode: '',
  })

  // 2. Corrupt settings.json is left byte-for-byte intact by writeQuotaDisplayPreference
  //    and causes prepareHome to throw without overwriting the file.
  const corruptPrefHome = join(root, 'corrupt-pref')
  mkdirSync(corruptPrefHome, { recursive: true })
  const corruptPrefSettings = join(corruptPrefHome, 'settings.json')
  writeFileSync(corruptPrefSettings, '{not-json', 'utf8')
  writeQuotaDisplayPreference(corruptPrefHome, 'remaining')
  assert.equal(readFileSync(corruptPrefSettings, 'utf8'), '{not-json')

  const corruptPrepareHome = join(root, 'corrupt-prepare')
  mkdirSync(join(corruptPrepareHome, 'agy'), { recursive: true })
  const corruptPrepareSettings = join(corruptPrepareHome, 'agy', 'settings.json')
  writeFileSync(corruptPrepareSettings, '{not-json', 'utf8')
  assert.throws(
    () => prepareHome(corruptPrepareHome, userHome, {}),
    (err) => {
      assert.ok(err instanceof LlmError)
      assert.equal(err.code, 'PROVIDER_ERROR')
      assert.equal(err.kind, 'config_error')
      assert.equal(err.disposition, 'permanent')
      assert.match(err.message, /unreadable or invalid settings file/i)
      return true
    },
  )
  assert.equal(readFileSync(corruptPrepareSettings, 'utf8'), '{not-json')
})

test('prepareHome skips cleanArtifacts when another live sibling PID is registered', (t) => {
  const root = makeTempRoot(t, 'pi-prepare-home-pid-')
  const home = join(root, 'home')
  const userHome = join(root, 'no-user-auth')
  const dbPath = join(home, 'agy', 'conversations', 'sibling.db')
  const legacyPlugin = join(home, 'config', 'plugins', 'pi-bridge', 'agents', 'pi-bridge.md')
  mkdirSync(dirname(dbPath), { recursive: true })
  mkdirSync(dirname(legacyPlugin), { recursive: true })
  writeFileSync(dbPath, 'live-sibling-db')
  writeFileSync(legacyPlugin, 'legacy-agent')
  const pidsDir = join(home, 'pids')
  mkdirSync(pidsDir, { recursive: true })
  // Spawn a real short-lived sibling process so its PID is genuinely alive during prepareHome.
  const sibling = spawn(process.execPath, ['-e', 'setTimeout(() => {}, 10000)'], {
    stdio: 'ignore',
  })
  t.after(() => {
    try {
      sibling.kill()
    } catch {}
  })
  writeFileSync(join(pidsDir, String(sibling.pid)), `${sibling.pid}\n`)

  prepareHome(home, userHome, {})
  assert.equal(existsSync(dbPath), true)
  assert.equal(existsSync(join(home, 'config', 'plugins', 'pi-bridge')), false)
})

test('prepareHome preserves session artifacts when cleanArtifacts is false and cleans them by default', (t) => {
  const root = makeTempRoot(t, 'pi-prepare-home-preserve-')
  const home = join(root, 'home')
  const userHome = join(root, 'no-user-auth')
  const dbPath = join(home, 'agy', 'conversations', 's1.db')
  const brainNote = join(home, 'agy', 'brain', 's1', 'note.md')
  const legacyPlugin = join(home, 'config', 'plugins', 'pi-bridge', 'agents', 'pi-bridge.md')
  mkdirSync(join(home, 'agy', 'conversations'), { recursive: true })
  mkdirSync(join(home, 'agy', 'brain', 's1'), { recursive: true })
  mkdirSync(dirname(legacyPlugin), { recursive: true })
  writeFileSync(dbPath, 'sqlite-db')
  writeFileSync(brainNote, 'brain-note')
  writeFileSync(legacyPlugin, 'legacy-agent')

  prepareHome(home, userHome, {}, undefined, { cleanArtifacts: false })
  assert.equal(existsSync(dbPath), true)
  assert.equal(existsSync(brainNote), true)
  assert.equal(existsSync(join(home, 'config', 'plugins', 'pi-bridge')), false)

  prepareHome(home, userHome, {})
  assert.equal(existsSync(dbPath), false)
  assert.equal(existsSync(brainNote), false)
  assert.equal(existsSync(join(home, 'config', 'plugins', 'pi-bridge')), false)
})

test('prepareHome and unregisterHomePid track same-PID owners while preserving <pid> marker', (t) => {
  const root = makeTempRoot(t, 'pi-home-pid-owners-')
  const home = join(root, 'home')
  const userHome = join(root, 'no-user-auth')
  const pidMarker = join(home, 'pids', String(process.pid))
  t.after(() => {
    unregisterHomePid(home, 'owner-a')
    unregisterHomePid(home, 'owner-b')
    unregisterHomePid(home, 'solo')
  })

  prepareHome(home, userHome, {}, undefined, { ownerId: 'owner-a' })
  assert.equal(existsSync(pidMarker), true)

  const dbPath = join(home, 'agy', 'conversations', 'live-a.db')
  mkdirSync(dirname(dbPath), { recursive: true })
  writeFileSync(dbPath, 'live-owner-a-db')

  // Repeated registration by the same owner and registration by a second same-PID owner keep artifacts and <pid>.
  prepareHome(home, userHome, {}, undefined, { ownerId: 'owner-a', cleanArtifacts: false })
  prepareHome(home, userHome, {}, undefined, { ownerId: 'owner-b' })
  assert.equal(existsSync(dbPath), true)
  assert.equal(existsSync(pidMarker), true)

  // Unregistering one owner (even repeatedly, or an unknown owner) keeps <pid> while owner-b remains.
  unregisterHomePid(home, 'owner-a')
  unregisterHomePid(home, 'owner-a')
  unregisterHomePid(home, 'unknown-owner')
  assert.equal(existsSync(pidMarker), true)

  // Removing the last owner deletes <home>/pids/<pid>.
  unregisterHomePid(home, 'owner-b')
  assert.equal(existsSync(pidMarker), false)

  // Repeated registerHomePid calls for one owner deduplicate via the owner set.
  registerHomePid(home, 'solo')
  registerHomePid(home, 'solo')
  assert.equal(existsSync(pidMarker), true)
  unregisterHomePid(home, 'solo')
  assert.equal(existsSync(pidMarker), false)
})

test('runtime warns instead of failing openSession when OAuth token sync fails', async (t) => {
  const root = makeTempRoot(t, 'pi-runtime-oauth-warn-')
  const defaultPiHome = join(root, '.cache', 'antigravity-acp')
  mkdirSync(join(defaultPiHome, 'agy'), { recursive: true })
  const decoyToken = join(root, 'decoy-token')
  writeFileSync(decoyToken, 'untouched')
  if (!tryFileSymlink(decoyToken, join(defaultPiHome, 'agy', 'antigravity-oauth-token'))) {
    t.skip('file symlinks require elevated privileges on Windows')
    return
  }

  const prevHome = process.env.HOME
  const prevUserProfile = process.env.USERPROFILE
  const prevCliHome = process.env.ANTIGRAVITY_CLI_HOME
  const prevAgyHome = process.env.AGY_HOME
  process.env.HOME = root
  process.env.USERPROFILE = root
  delete process.env.ANTIGRAVITY_CLI_HOME
  delete process.env.AGY_HOME
  t.after(() => {
    delete process.env.HOME
    delete process.env.USERPROFILE
    delete process.env.ANTIGRAVITY_CLI_HOME
    delete process.env.AGY_HOME
    Object.assign(
      process.env,
      ...[prevHome].filter((v) => v !== undefined).map((v) => ({ HOME: v })),
      ...[prevUserProfile]
        .filter((v) => v !== undefined)
        .map((v) => ({ USERPROFILE: v })),
      ...[prevCliHome]
        .filter((v) => v !== undefined)
        .map((v) => ({ ANTIGRAVITY_CLI_HOME: v })),
      ...[prevAgyHome]
        .filter((v) => v !== undefined)
        .map((v) => ({ AGY_HOME: v })),
    )
  })

  const warnings = []
  const runtime = new AntigravityRuntime({
    config: {
      ...DEFAULT_CONFIG,
      command: fakeAgy,
      home: defaultPiHome,
      requireDoorstop: false,
    },
    spawnAcp: (argv, cwd) => spawnAcp([process.execPath, ...argv], cwd),
    runCommand: async () => ({ code: 0, stdout: '1.5.29', stderr: '' }),
    log: {
      info() {},
      warn(msg) {
        warnings.push(msg)
      },
    },
    onModelsChanged() {},
  })

  try {
    const chunks = await Array.fromAsync(
      runtime.stream({
        model: 'gemini-4-argon',
        sessionId: 'oauth-warn-session',
        messages: [
          { id: 'u1', role: 'user', content: [{ type: 'text', text: 'hello' }] },
        ],
      }),
    )
    assert.equal(chunks.at(-1)?.type, 'finish')
    assert.equal(chunks.at(-1)?.reason.kind, 'stop')
    assert.ok(
      warnings.filter((w) => /OAuth token sync/i.test(w)).length >= 2,
      'expected warnings from both prepareHome and openSession',
    )
  } finally {
    await runtime.dispose()
  }
})

test('resolveAgyBinary supports case-insensitive PATH and Windows PATHEXT (.cmd/.bat/.exe)', (t) => {
  const root = makeTempRoot(t, 'pi-win-pathext-')
  const cmdDir = join(root, 'cmd-bin')
  const batDir = join(root, 'bat-bin')
  const exeDir = join(root, 'exe-bin')
  mkdirSync(cmdDir, { recursive: true })
  mkdirSync(batDir, { recursive: true })
  mkdirSync(exeDir, { recursive: true })

  const agyCmd = join(cmdDir, 'agy.cmd')
  const agyBat = join(batDir, 'agy.bat')
  const agyExe = join(exeDir, 'agy.exe')
  writeFileSync(agyCmd, '@echo off\r\n')
  writeFileSync(agyBat, '@echo off\r\n')
  writeFileSync(agyExe, 'MZ')

  // Lowercase `path` and default PATHEXT resolves .cmd when no .exe exists.
  assert.equal(
    resolveAgyBinary('', {
      platform: 'win32',
      home: root,
      env: { path: cmdDir },
    }),
    agyCmd,
  )

  // Case-insensitive `pathext` resolves .bat before .cmd when ordered first.
  const bothDir = join(root, 'both-bin')
  mkdirSync(bothDir, { recursive: true })
  writeFileSync(join(bothDir, 'agy.cmd'), '@echo off\r\n')
  writeFileSync(join(bothDir, 'agy.bat'), '@echo off\r\n')
  assert.equal(
    resolveAgyBinary('', {
      platform: 'win32',
      home: root,
      env: { Path: bothDir, pathext: '.BAT;.CMD' },
    }),
    join(bothDir, 'agy.bat'),
  )

  // Custom PATHEXT without .EXE still includes .exe and prefers .exe.
  assert.equal(
    resolveAgyBinary('', {
      platform: 'win32',
      home: root,
      env: { Path: `${cmdDir};${exeDir}`, PATHEXT: '.CMD' },
    }),
    agyExe,
  )
})

test(
  'resolveAgyBinary skips non-executable POSIX files and honors case-insensitive PATH',
  { skip: process.platform === 'win32' },
  (t) => {
    const root = makeTempRoot(t, 'pi-posix-xok-')
    const nonExecDir = join(root, 'non-exec')
    const execDir = join(root, 'exec')
    mkdirSync(nonExecDir, { recursive: true })
    mkdirSync(execDir, { recursive: true })

    const nonExec = join(nonExecDir, 'agy')
    const execBin = join(execDir, 'agy')
    writeFileSync(nonExec, '#!/bin/sh\n', { mode: 0o644 })
    chmodSync(nonExec, 0o644)
    writeFileSync(execBin, '#!/bin/sh\n', { mode: 0o755 })
    chmodSync(execBin, 0o755)

    assert.equal(
      resolveAgyBinary('', {
        platform: 'linux',
        home: root,
        env: { path: `${nonExecDir}${delimiter}${execDir}` },
      }),
      execBin,
    )
    assert.throws(
      () => resolveAgyBinary(nonExec, { platform: 'linux' }),
      /not found/i,
    )
  },
)

test('buildAgyEnv strips sensitive/conflicting variables and injects required agy flags', () => {
  const unixEnv = buildAgyEnv(
    {
      PATH: '/usr/bin',
      TMPDIR: '/custom/tmp',
      GEMINI_API_KEY: 'secret-gemini',
      GOOGLE_API_KEY: 'secret-google',
      GEMINI_HOME: '/wrong/home',
      ELECTRON_RUN_AS_NODE: '1',
      CHROME_CRASHPAD_PIPE_NAME: 'pipe',
      AGY_CLI_DISABLE_AUTO_UPDATE: '0',
    },
    'linux',
  )
  assert.equal(unixEnv.PATH, '/usr/bin')
  assert.equal(unixEnv.TMPDIR, '/custom/tmp')
  assert.equal(unixEnv.GEMINI_API_KEY, undefined)
  assert.equal(unixEnv.GOOGLE_API_KEY, undefined)
  assert.equal(unixEnv.GEMINI_HOME, undefined)
  assert.equal(unixEnv.ELECTRON_RUN_AS_NODE, undefined)
  assert.equal(unixEnv.CHROME_CRASHPAD_PIPE_NAME, undefined)
  assert.equal(unixEnv.AGY_CLI_DISABLE_AUTO_UPDATE, '1')
  assert.equal(unixEnv.PYTHONUNBUFFERED, '1')
  assert.equal(unixEnv.AGY_CLI_AUTO_COMPACT_OVERRIDE, '100%')

  const unixOverride = buildAgyEnv(
    {
      PATH: '/usr/bin',
      AGY_CLI_AUTO_COMPACT_OVERRIDE: '80%',
    },
    'linux',
  )
  assert.equal(unixOverride.AGY_CLI_AUTO_COMPACT_OVERRIDE, '80%')

  const unixZeroOverride = buildAgyEnv(
    {
      PATH: '/usr/bin',
      AGY_CLI_AUTO_COMPACT_OVERRIDE: '0',
    },
    'linux',
  )
  assert.equal(unixZeroOverride.AGY_CLI_AUTO_COMPACT_OVERRIDE, '0')

  const winEnv = buildAgyEnv(
    {
      Path: 'C:\\Windows',
      gemini_api_key: 'lower-secret',
      Google_Api_Key: 'mixed-secret',
      gemini_home: 'C:\\wrong',
      electron_run_as_node: '1',
      chrome_crashpad_pipe_name: 'pipe',
      agy_cli_disable_auto_update: '0',
      pythonunbuffered: '0',
    },
    'win32',
  )
  assert.equal(winEnv.Path, 'C:\\Windows')
  assert.equal(winEnv.gemini_api_key, undefined)
  assert.equal(winEnv.Google_Api_Key, undefined)
  assert.equal(winEnv.gemini_home, undefined)
  assert.equal(winEnv.electron_run_as_node, undefined)
  assert.equal(winEnv.chrome_crashpad_pipe_name, undefined)
  assert.equal(winEnv.agy_cli_disable_auto_update, undefined)
  assert.equal(winEnv.pythonunbuffered, undefined)
  assert.equal(winEnv.AGY_CLI_DISABLE_AUTO_UPDATE, '1')
  assert.equal(winEnv.PYTHONUNBUFFERED, '1')
  assert.equal(winEnv.AGY_CLI_AUTO_COMPACT_OVERRIDE, '100%')

  const winOverride = buildAgyEnv(
    {
      Path: 'C:\\Windows',
      agy_cli_auto_compact_override: '80%',
    },
    'win32',
  )
  assert.equal(winOverride.agy_cli_auto_compact_override, '80%')
  assert.equal(winOverride.AGY_CLI_AUTO_COMPACT_OVERRIDE, undefined)
})

test('redactStderr scrubs Bearer tokens, Google API keys, OAuth tokens, secret params, and accounts.google.com queries', () => {
  const raw = [
    'Authorization: Bearer secret-jwt-token.123',
    'Google key: AIzaSyD0123456789abcdefghijklm',
    'OAuth: ya29.a0AfH6SMC_super.secret-token',
    'Params: https://api.example/x?access_token=at123&refresh_token=rt456&id_token=id789&client_secret=cs000&api_key=ak111&key=k222&safe=ok',
    'Login: https://accounts.google.com/o/oauth2/v2/auth?client_id=abc&state=xyz&code_challenge=123',
    'Plain: Authentication required. Please run agy to sign in.',
  ].join('\n')
  const redacted = redactStderr(raw)
  assert.doesNotMatch(redacted, /secret-jwt-token/)
  assert.doesNotMatch(redacted, /AIzaSyD0123456789/)
  assert.doesNotMatch(redacted, /ya29\.a0AfH6SMC/)
  assert.doesNotMatch(redacted, /at123|rt456|id789|cs000|ak111|k222/)
  assert.doesNotMatch(redacted, /code_challenge=123|state=xyz/)
  assert.match(redacted, /Authorization: Bearer \[REDACTED\]/)
  assert.match(redacted, /https:\/\/accounts\.google\.com\/o\/oauth2\/v2\/auth\?\[REDACTED\]/)
  assert.match(redacted, /safe=ok/)
  assert.match(redacted, /Authentication required\. Please run agy to sign in\./)

  // Escaped quotes & escaped backslashes stay bounded to the secret value.
  assert.equal(
    redactStderr('{"token":"a\\"b\\\\","keep":"ok"}'),
    '{"token":"[REDACTED]","keep":"ok"}',
  )

  // Truncated JSON values (no closing quote or dangling trailing backslash) still redact.
  const truncated = redactStderr('{"refresh_token":"DUMMY_SECRET')
  assert.equal(truncated.includes('DUMMY_SECRET'), false)
  assert.equal(truncated, '{"refresh_token":"[REDACTED]"')

  const danglingSlash = redactStderr('{"refresh_token":"DUMMY_SECRET\\')
  assert.equal(danglingSlash.includes('DUMMY_SECRET'), false)
  assert.equal(danglingSlash, '{"refresh_token":"[REDACTED]"')

  // Unclosed backslash runs complete in linear time without ReDoS.
  for (const payload of [
    `"token":"${'\\a'.repeat(5000)}\n`,
    `"token":"${'\\'.repeat(5000)}`,
    `"token":"${'\\'.repeat(5001)}`,
  ]) {
    const startMs = performance.now()
    const out = redactStderr(payload)
    const elapsedMs = performance.now() - startMs
    assert.ok(elapsedMs < 100, `expected linear redaction (<100ms), got ${elapsedMs}ms`)
    assert.match(out, /^"token":"\[REDACTED\]"/)
  }
})

test('terminateProcessTree uses taskkill /T /F /PID on win32 and falls back to child.kill on error', () => {
  const spawnCalls = []
  const killer = new EventEmitter()
  let unrefCalled = false
  killer.unref = () => {
    unrefCalled = true
  }
  const killedSignals = []
  const fakeChild = {
    pid: 4242,
    kill(signal) {
      killedSignals.push(signal)
      return true
    },
  }

  terminateProcessTree(fakeChild, 'SIGTERM', {
    platform: 'win32',
    spawnTaskkill(command, args, options) {
      spawnCalls.push({ command, args, options })
      return killer
    },
  })

  assert.deepEqual(spawnCalls, [
    {
      command: 'taskkill',
      args: ['/T', '/F', '/PID', '4242'],
      options: { stdio: 'ignore', windowsHide: true },
    },
  ])
  assert.equal(unrefCalled, true)
  assert.deepEqual(killedSignals, [])

  killer.emit('error', new Error('ENOENT'))
  assert.deepEqual(killedSignals, ['SIGTERM'])
})

test('runCommand handles split UTF-8 stderr, large-chunk abortOnStderr, secret redaction, and inherited grandchild pipes', async (t) => {
  const root = makeTempRoot(t, 'pi-host-run-')

  // 1. Split multi-byte UTF-8 across stderr chunks + secret redaction + buildAgyEnv injection.
  const utf8Script = join(root, 'utf8-stderr.mjs')
  writeFileSync(
    utf8Script,
    `const bytes = Buffer.from('€🚀 Bearer top-secret-tok\\n', 'utf8')
process.stderr.write(bytes.subarray(0, 2))
setImmediate(() => {
  process.stderr.write(bytes.subarray(2, 5))
  setImmediate(() => {
    process.stderr.write(bytes.subarray(5))
    process.stdout.write(JSON.stringify({
      disableUpdate: process.env.AGY_CLI_DISABLE_AUTO_UPDATE,
      pyUnbuf: process.env.PYTHONUNBUFFERED,
      geminiKey: process.env.GEMINI_API_KEY ?? null,
    }))
  })
})
`,
  )
  const prevGeminiKey = process.env.GEMINI_API_KEY
  process.env.GEMINI_API_KEY = 'should-be-stripped'
  t.after(() => {
    delete process.env.GEMINI_API_KEY
    Object.assign(
      process.env,
      ...[prevGeminiKey]
        .filter((v) => v !== undefined)
        .map((v) => ({ GEMINI_API_KEY: v })),
    )
  })
  const utf8Res = await runCommand([process.execPath, utf8Script], 5_000)
  assert.equal(utf8Res.code, 0)
  assert.equal(utf8Res.stderr, '€🚀 Bearer [REDACTED]\n')
  assert.deepEqual(JSON.parse(utf8Res.stdout), {
    disableUpdate: '1',
    pyUnbuf: '1',
    geminiKey: null,
  })

  // 2. abortOnStderr matches text at the front of a >64 KiB single chunk before tail slicing.
  const bigStderrScript = join(root, 'big-stderr.mjs')
  writeFileSync(
    bigStderrScript,
    `process.stderr.write('FRONT_ABORT_TOKEN ' + 'z'.repeat(80 * 1024) + '\\n')
setInterval(() => {}, 60000)
`,
  )
  const bigRes = await runCommand([process.execPath, bigStderrScript], 10_000, {
    abortOnStderr: /FRONT_ABORT_TOKEN/,
  })
  assert.equal(bigRes.abortedBy, 'stderr')

  // 3. Detached grandchild inheriting stdout/stderr pipe does not hang runCommand on parent exit.
  const gcPidFile = join(root, 'detached-gc.pid')
  const orphanParent = join(root, 'orphan-parent.mjs')
  writeFileSync(
    orphanParent,
    `import { spawn } from 'node:child_process'
import { renameSync, writeFileSync } from 'node:fs'
const gc = spawn(process.execPath, ['-e', 'setInterval(() => {}, 60000)'], {
  detached: true,
  stdio: ['ignore', 'inherit', 'inherit'],
})
const pidFile = ${JSON.stringify(gcPidFile)}
writeFileSync(pidFile + '.tmp', String(gc.pid))
renameSync(pidFile + '.tmp', pidFile)
gc.unref()
process.stdout.write('parent-done')
process.exit(0)
`,
  )
  try {
    const orphanRes = await runCommand([process.execPath, orphanParent], 10_000)
    assert.equal(orphanRes.code, 0)
    assert.equal(orphanRes.stdout, 'parent-done')
    assert.equal(orphanRes.abortedBy, undefined)
  } finally {
    try {
      const pid = Number(readFileSync(gcPidFile, 'utf8').trim())
      process.kill(pid, 'SIGKILL')
    } catch {
      // Already exited or not started.
    }
  }

  // 4. Detached grandchild inheriting stdout/stderr does not hang runCommand on abort either.
  const abortGcPidFile = join(root, 'abort-gc.pid')
  const abortParent = join(root, 'abort-parent.mjs')
  writeFileSync(
    abortParent,
    `import { spawn } from 'node:child_process'
import { renameSync, writeFileSync } from 'node:fs'
const gc = spawn(process.execPath, ['-e', 'setInterval(() => {}, 60000)'], {
  detached: true,
  stdio: ['ignore', 'inherit', 'inherit'],
})
const pidFile = ${JSON.stringify(abortGcPidFile)}
writeFileSync(pidFile + '.tmp', String(gc.pid))
renameSync(pidFile + '.tmp', pidFile)
gc.unref()
process.stderr.write('ABORT_NOW\\n')
setInterval(() => {}, 60000)
`,
  )
  try {
    const abortOrphanRes = await runCommand(
      [process.execPath, abortParent],
      10_000,
      { abortOnStderr: /ABORT_NOW/ },
    )
    assert.equal(abortOrphanRes.abortedBy, 'stderr')
  } finally {
    try {
      const pid = Number(readFileSync(abortGcPidFile, 'utf8').trim())
      process.kill(pid, 'SIGKILL')
    } catch {
      // Already exited or not started.
    }
  }
})

test('spawnAcp redacts stderrTail and decodes split multi-byte UTF-8', async (t) => {
  const root = makeTempRoot(t, 'pi-spawn-acp-')
  const script = join(root, 'acp-stderr.mjs')
  writeFileSync(
    script,
    `const bytes = Buffer.from('€ ya29.secret_oauth_val\\n', 'utf8')
process.stderr.write(bytes.subarray(0, 2))
setImmediate(() => {
  process.stderr.write(bytes.subarray(2))
  process.exit(0)
})
`,
  )
  const child = spawnAcp([process.execPath, script], root)
  await child.exited
  assert.equal(child.stderrTail(), '€ [REDACTED]\n')
})

test('JsonRpcPeer cursor parsing handles multi-line chunks, split remainders, and closes on >16 MiB frames', async () => {
  const input = new PassThrough()
  const output = new PassThrough()
  const notifications = []
  const protocolErrors = []
  const closeErrors = []
  const peer = new JsonRpcPeer(input, output, {
    onRequest: async () => null,
    onNotification: (method, params) => notifications.push({ method, params }),
    onProtocolError: (detail) => protocolErrors.push(detail),
    onClose: (error) => closeErrors.push(error),
  })

  // Multiple frames in one chunk + partial frame remainder flattened across chunks.
  input.write(
    '{"jsonrpc":"2.0","method":"n1","params":{"v":1}}\n\n{"jsonrpc":"2.0","method":"n2","params":{"v":2}}\n{"jsonrpc":"2.0","meth',
  )
  input.write('od":"n3","params":{"v":3}}\n')
  assert.deepEqual(notifications, [
    { method: 'n1', params: { v: 1 } },
    { method: 'n2', params: { v: 2 } },
    { method: 'n3', params: { v: 3 } },
  ])

  // Frame exceeding 16 MiB (unterminated tail) closes the peer and rejects pending requests.
  const pending = peer.request('session/prompt', {})
  input.write('x'.repeat(MAX_LINE_CHARS + 1))
  await assert.rejects(pending, (err) => {
    assert.ok(err instanceof JsonRpcClosedError)
    assert.match(err.message, /16 MiB/)
    return true
  })
  assert.equal(peer.isClosed, true)
  assert.equal(protocolErrors.length, 1)
  assert.equal(closeErrors.length, 1)
  assert.ok(closeErrors[0] instanceof JsonRpcClosedError)

  // Terminated line exceeding 16 MiB also closes the peer immediately.
  const input2 = new PassThrough()
  const output2 = new PassThrough()
  const errors2 = []
  const peer2 = new JsonRpcPeer(input2, output2, {
    onRequest: async () => null,
    onNotification() {},
    onProtocolError: (detail) => errors2.push(detail),
  })
  const pending2 = peer2.request('initialize', {})
  input2.write(`${'a'.repeat(MAX_LINE_CHARS + 1)}\n{"jsonrpc":"2.0","id":1,"result":{}}\n`)
  await assert.rejects(pending2, /16 MiB/)
  assert.equal(peer2.isClosed, true)
  assert.equal(errors2.length, 1)
})

test('AcpProcess terminates child process when JsonRpcPeer self-closes on >16 MiB frame', async () => {
  const stdin = new PassThrough()
  const stdout = new PassThrough()
  let terminateCalls = 0
  const exitErrors = []
  const logs = []
  const proc = new AcpProcess({
    argv: ['fake-agy', 'acp'],
    cwd: tmpdir(),
    clientName: 'pi-agy-acp',
    clientVersion: '0.2.1',
    log: (msg) => logs.push(msg),
    spawn: () => ({
      stdin,
      stdout,
      exited: new Promise(() => {}),
      terminate() {
        terminateCalls++
      },
      stderrTail: () => '',
    }),
  })
  proc.onExit((err) => exitErrors.push(err))
  const startPromise = proc.start(10_000)
  stdout.write('x'.repeat(MAX_LINE_CHARS + 1))
  await assert.rejects(startPromise, /16 MiB/)
  assert.equal(proc.alive, false)
  assert.equal(terminateCalls, 1)
  assert.equal(exitErrors.length, 1)
  assert.match(exitErrors[0].message, /16 MiB/)
  assert.equal(logs.length, 1)
})

test('index.ts writes warnings to stderr only when PI_AGY_DEBUG=1', async (t) => {
  const root = makeTempRoot(t, 'pi-debug-env-')
  const driver = join(root, 'driver.mjs')
  writeFileSync(
    driver,
    `import { PassThrough } from 'node:stream'
import extension from ${JSON.stringify(pathToFileURL(join(repoRoot, 'index.ts')).href)}

let provider
extension(
  {
    registerProvider(_name, def) { provider = def },
    registerCommand() {},
    on() {},
  },
  {
    requireDoorstop: false,
    runCommand: async () => ({ code: 0, stdout: '1.5.29', stderr: '' }),
    spawnAcp: () => {
      const stdin = new PassThrough()
      const stdout = new PassThrough()
      stdin.setEncoding('utf8')
      let sentMalicious = false
      let buf = ''
      stdin.on('data', (chunk) => {
        buf += chunk
        const lines = buf.split('\\n')
        buf = lines.pop()
        for (const raw of lines) {
          if (!raw.trim()) continue
          const req = JSON.parse(raw)
          if (req.method === 'initialize') {
            if (!sentMalicious) {
              sentMalicious = true
              stdout.write('not-valid-json SECRET_PROMPT_SENTINEL_1\\n')
              stdout.write(JSON.stringify({ jsonrpc: '2.0', id: 'bad', prompt: 'SECRET_PROMPT_SENTINEL_2' }) + '\\n')
              stdout.write(JSON.stringify({ jsonrpc: '2.0', id: 99, method: 'fs/read_SECRET_METHOD_SENTINEL_3' }) + '\\n')
            }
            stdout.write(JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { protocolVersion: 1 } }) + '\\n')
          } else if (req.method === 'session/new') {
            stdout.write(JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { sessionId: 's1', configOptions: [] } }) + '\\n')
          } else if (req.method === 'session/close') {
            stdout.write(JSON.stringify({ jsonrpc: '2.0', id: req.id, result: null }) + '\\n')
          }
        }
      })
      return {
        stdin,
        stdout,
        exited: new Promise(() => {}),
        terminate() {},
        stderrTail: () => '',
      }
    },
  },
)
await provider.refreshModels({ force: true })
process.exit(0)
`,
  )

  const runDriver = (label, extraEnv) =>
    new Promise((resolve, reject) => {
      const userHome = join(root, `user-${label}`)
      const piHome = join(root, `home-${label}`)
      mkdirSync(userHome, { recursive: true })
      const child = spawn(process.execPath, ['--no-warnings', driver], {
        stdio: ['ignore', 'pipe', 'pipe'],
        env: {
          PATH: '',
          HOME: userHome,
          USERPROFILE: userHome,
          PI_AGY_HOME: piHome,
          PI_AGY_COMMAND: fakeAgy,
          ...extraEnv,
        },
      })
      let stderr = ''
      child.stderr.setEncoding('utf8')
      child.stderr.on('data', (chunk) => {
        stderr += chunk
      })
      child.once('error', reject)
      child.once('close', (code) => resolve({ code, stderr }))
    })

  const silentRes = await runDriver('off', {})
  assert.equal(silentRes.code, 0)
  assert.equal(silentRes.stderr, '')

  const debugRes = await runDriver('on', { PI_AGY_DEBUG: '1' })
  assert.equal(debugRes.code, 0)
  assert.match(debugRes.stderr, /\[pi-agy-acp\] acp: dropped frame: unparsable frame \(\d+ chars\)/)
  assert.match(debugRes.stderr, /\[pi-agy-acp\] acp: dropped frame: response without numeric id \(\d+ chars\)/)
  assert.match(debugRes.stderr, /\[pi-agy-acp\] acp: refused unsupported agent request/)
  assert.doesNotMatch(
    debugRes.stderr,
    /SECRET_PROMPT_SENTINEL_1|SECRET_PROMPT_SENTINEL_2|SECRET_METHOD_SENTINEL_3|not-valid-json/,
  )
})

test('JsonRpcPeer.write ignores late async onRequest settlement after close', async () => {
  const input = new PassThrough()
  const output = new PassThrough()
  output.setEncoding('utf8')
  const written = []
  output.on('data', (chunk) => written.push(chunk))
  const gate = Promise.withResolvers()
  const entered = Promise.withResolvers()
  const peer = new JsonRpcPeer(input, output, {
    onRequest: async () => {
      entered.resolve()
      return gate.promise
    },
    onNotification() {},
  })

  input.write('{"jsonrpc":"2.0","id":7,"method":"ping","params":{}}\n')
  await entered.promise
  peer.close(new Error('shutdown'))
  gate.resolve({ ok: true })
  await Promise.resolve()
  await Promise.resolve()
  assert.deepEqual(written, [])
})

test('JsonRpcPeer enforces response envelopes, redacts protocol errors, and retains claim on malformed closeSession', async (t) => {
  const input = new PassThrough()
  const output = new PassThrough()
  const protocolErrors = []
  const peer = new JsonRpcPeer(input, output, {
    onRequest: async () => null,
    onNotification() {
      throw new Error('SECRET_EXCEPTION_SENTINEL')
    },
    onProtocolError: (detail) => protocolErrors.push(detail),
  })

  // 1. Explicit result: null resolves to null.
  const okNull = peer.request('session/close', { sessionId: 's0' })
  input.write('{"jsonrpc":"2.0","id":1,"result":null}\n')
  assert.equal(await okNull, null)

  // 2. Malformed response envelopes reject as non-remote transport errors (never JsonRpcRemoteError).
  const badFrames = [
    { method: 'session/close', frame: '{"jsonrpc":"2.0","id":2,"secret":"SECRET_ENVELOPE_SENTINEL"}\n' },
    { method: 'session/set_config_option', frame: '{"jsonrpc":"2.0","id":3,"result":null,"error":null}\n' },
    { method: 'session/close', frame: '{"id":4,"result":null}\n' },
    { method: 'session/set_config_option', frame: '{"jsonrpc":"1.0","id":5,"result":{}}\n' },
    { method: 'session/resume', frame: '{"jsonrpc":"2.0","id":6,"error":"SECRET_ERROR_SENTINEL"}\n' },
    { method: 'session/fork', frame: '{"jsonrpc":"2.0","id":7,"method":123,"secret":"SECRET_METHOD_SENTINEL"}\n' },
    { method: 'session/resume', frame: '{"jsonrpc":"2.0","id":8,"error":{}}\n' },
    { method: 'session/resume', frame: '{"jsonrpc":"2.0","id":9,"error":{"code":1.5,"message":"SECRET_NONINT_SENTINEL"}}\n' },
    { method: 'session/resume', frame: '{"jsonrpc":"2.0","id":10,"error":{"code":-32603,"message":123}}\n' },
  ]
  for (const { method, frame } of badFrames) {
    const req = peer.request(method, { sessionId: 's1' })
    input.write(frame)
    await assert.rejects(req, (err) => {
      assert.ok(err instanceof Error)
      assert.equal(err instanceof JsonRpcRemoteError, false)
      const mapped = mapError(err)
      assert.equal(mapped.code, 'TRANSPORT')
      assert.equal(mapped.kind, 'network_error')
      assert.equal(mapped.disposition, 'transient')
      return true
    })
  }

  // Valid explicit RPC error responses continue to reject as JsonRpcRemoteError.
  const explicitRpc = peer.request('session/resume', { sessionId: 's-missing' })
  input.write('{"jsonrpc":"2.0","id":11,"error":{"code":-32002,"message":"session not found"}}\n')
  await assert.rejects(explicitRpc, (err) => {
    assert.ok(err instanceof JsonRpcRemoteError)
    assert.equal(err.rpc.code, -32002)
    assert.equal(err.rpc.message, 'session not found')
    return true
  })

  // 3. Throwing notification handler does not leak raw method or exception text.
  input.write('{"jsonrpc":"2.0","method":"SECRET_NOTIFY_METHOD","params":{"token":"SECRET_PARAM"}}\n')
  assert.equal(protocolErrors.length, badFrames.length + 1)
  for (const detail of protocolErrors) {
    assert.match(detail, /\(\d+ chars\)$/)
    assert.doesNotMatch(
      detail,
      /SECRET_EXCEPTION_SENTINEL|SECRET_ENVELOPE_SENTINEL|SECRET_ERROR_SENTINEL|SECRET_METHOD_SENTINEL|SECRET_NONINT_SENTINEL|SECRET_NOTIFY_METHOD|SECRET_PARAM/,
    )
  }

  // 4. AcpProcess.closeSession confirms result:null but rejects missing result/error,
  // and AntigravityRuntime retains live claim + DB on malformed close until process exit.
  const home = makeTempRoot(t, 'pi-malformed-close-')
  const sid = 's-malformed-close'
  let nextCloseMalformed = true
  const childExited = Promise.withResolvers()
  const configOptions = [
    {
      id: 'model',
      type: 'select',
      currentValue: 'gemini-4-argon',
      options: [{ value: 'gemini-4-argon', name: 'Gemini 4 Argon' }],
    },
  ]
  const runtime = new AntigravityRuntime({
    config: { ...DEFAULT_CONFIG, command: fakeAgy, home, requireDoorstop: false },
    runCommand: async () => ({ code: 0, stdout: '1.5.29', stderr: '' }),
    log: { info() {}, warn() {} },
    onModelsChanged() {},
    spawnAcp: () => {
      const stdin = new PassThrough()
      const stdout = new PassThrough()
      stdin.setEncoding('utf8')
      let buf = ''
      stdin.on('data', (chunk) => {
        buf += chunk
        const lines = buf.split('\n')
        buf = lines.pop()
        for (const raw of lines) {
          if (!raw.trim()) continue
          const req = JSON.parse(raw)
          if (req.method === 'initialize') {
            stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { protocolVersion: 1 } })}\n`)
          } else if (req.method === 'session/new') {
            stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { sessionId: sid, configOptions } })}\n`)
          } else if (req.method === 'session/set_config_option') {
            stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { configOptions } })}\n`)
          } else if (req.method === 'session/prompt') {
            const targetSid = req.params?.sessionId ?? sid
            stdout.write(`${JSON.stringify({ jsonrpc: '2.0', method: 'session/update', params: { sessionId: targetSid, update: { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'ok' } } } })}\n`)
            stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { stopReason: 'end_turn' } })}\n`)
          } else if (req.method === 'session/close') {
            const targetSid = req.params?.sessionId
            const malformed = targetSid === sid && nextCloseMalformed
            stdout.write(
              malformed
                ? `${JSON.stringify({ jsonrpc: '2.0', id: req.id })}\n`
                : `${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: null })}\n`,
            )
          }
        }
      })
      return {
        stdin,
        stdout,
        exited: childExited.promise,
        terminate() {
          childExited.resolve({ code: 0, signal: null })
        },
        stderrTail: () => '',
      }
    },
  })
  addCleanup(t, () => runtime.dispose())

  for await (const _chunk of runtime.stream({
    model: 'gemini-4-argon',
    sessionId: 'PI-CLOSE-1',
    messages: [{ role: 'user', content: [{ type: 'text', text: 'hi' }] }],
  })) {
    // consume turn
  }
  const convDir = ensureRealDirectory(home, ['agy', 'conversations'])
  const dbPath = join(convDir, `${sid}.db`)
  writeFileSync(dbPath, '')
  assert.equal(hasAnyLiveSessionOwner(home, sid), true)

  // Malformed closeSession must NOT confirm close: claim and DB stay protected until exit.
  await runtime.resetConversation('PI-CLOSE-1', { preserveArtifacts: false })
  assert.equal(hasAnyLiveSessionOwner(home, sid), true, 'malformed close must retain live claim')
  assert.equal(existsSync(dbPath), true, 'malformed close must not delete DB before exit')

  await runtime.dispose()
  assert.equal(hasAnyLiveSessionOwner(home, sid), false, 'claim releases after process exit')

  // Direct AcpProcess.closeSession returns true on explicit result:null and false on {jsonrpc:'2.0',id}.
  const cStdin = new PassThrough()
  const cStdout = new PassThrough()
  cStdin.setEncoding('utf8')
  const proc = new AcpProcess({
    argv: ['fake-agy', 'acp'],
    cwd: tmpdir(),
    clientName: 'pi-agy-acp',
    clientVersion: '0.2.3',
    spawn: () => ({
      stdin: cStdin,
      stdout: cStdout,
      exited: new Promise(() => {}),
      terminate() {},
      stderrTail: () => '',
    }),
  })
  cStdin.on('data', (chunk) => {
    for (const raw of chunk.toString().split('\n').filter(Boolean)) {
      const req = JSON.parse(raw)
      if (req.method === 'initialize') {
        cStdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { protocolVersion: 1 } })}\n`)
      } else if (req.method === 'session/close') {
        cStdout.write(
          nextCloseMalformed
            ? `${JSON.stringify({ jsonrpc: '2.0', id: req.id })}\n`
            : `${JSON.stringify({ jsonrpc: '2.0', id: req.id, result: null })}\n`,
        )
      }
    }
  })
  await proc.start(5_000)
  nextCloseMalformed = true
  assert.equal(await proc.closeSession('s-x'), false)
  nextCloseMalformed = false
  assert.equal(await proc.closeSession('s-x'), true)
  proc.stop()
})

test('AntigravityRuntime retains claim and surfaces transient TRANSPORT on malformed openClaimed/config replies while releasing on explicit RPC error', async (t) => {
  const runCase = async (mode) => {
    const home = makeTempRoot(t, `pi-malformed-${mode}-`)
    let configMalformed = mode === 'malformed_config'
    let sid1
    const rt = new AntigravityRuntime({
      config: {
        ...DEFAULT_CONFIG,
        command: fakeAgy,
        home,
        requireDoorstop: false,
        maxLiveSessions: 1,
      },
      runCommand: async () => ({ code: 0, stdout: '1.5.29', stderr: '' }),
      log: { info() {}, warn() {} },
      onModelsChanged() {},
      spawnAcp: (argv, cwd) => {
        const real = spawnAcp([process.execPath, ...argv], cwd)
        const proxyStdout = new PassThrough()
        const reqMethodById = new Map()
        let inBuf = ''
        const origWrite = real.stdin.write.bind(real.stdin)
        real.stdin.write = (chunk, ...rest) => {
          inBuf += chunk.toString('utf8')
          const lines = inBuf.split('\n')
          inBuf = lines.pop()
          for (const raw of lines) {
            if (!raw.trim()) continue
            const msg = JSON.parse(raw)
            if (typeof msg.id === 'number' && typeof msg.method === 'string') {
              reqMethodById.set(msg.id, msg.method)
            }
          }
          return origWrite(chunk, ...rest)
        }
        let outBuf = ''
        real.stdout.on('data', (chunk) => {
          outBuf += chunk.toString('utf8')
          const lines = outBuf.split('\n')
          outBuf = lines.pop()
          for (const raw of lines) {
            if (!raw.trim()) continue
            const msg = JSON.parse(raw)
            const method = typeof msg.id === 'number' ? reqMethodById.get(msg.id) : undefined
            if (method === 'session/new' && sid1 === undefined && typeof msg.result?.sessionId === 'string') {
              sid1 = msg.result.sessionId
            }
            if (method === 'session/set_config_option' && configMalformed) {
              proxyStdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: msg.id })}\n`)
              continue
            }
            if (method === 'session/resume' && mode === 'malformed_resume') {
              assert.equal(msg.result?.sessionId, sid1, 'server resume must succeed before malformed error:{} rewrite')
              proxyStdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: msg.id, error: {} })}\n`)
              continue
            }
            if (method === 'session/resume' && mode === 'explicit_rpc_resume') {
              proxyStdout.write(
                `${JSON.stringify({ jsonrpc: '2.0', id: msg.id, error: { code: -32002, message: 'session not found' } })}\n`,
              )
              continue
            }
            proxyStdout.write(`${raw}\n`)
          }
        })
        real.stdout.on('end', () => proxyStdout.end())
        return {
          stdin: real.stdin,
          stdout: proxyStdout,
          exited: real.exited,
          terminate: () => real.terminate(),
          stderrTail: () => real.stderrTail(),
        }
      },
    })

    try {
      const collectTurn = async (sessionId, messages, reasoningEffort) => {
        const chunks = []
        for await (const c of rt.stream({
          model: 'gemini-4-argon',
          sessionId,
          messages,
          ...(reasoningEffort !== undefined ? { reasoningEffort } : {}),
        })) {
          chunks.push(c)
        }
        return chunks
      }

      if (mode === 'malformed_config') {
        await assert.rejects(
          () =>
            collectTurn(
              'PI-CFG',
              [{ role: 'user', content: [{ type: 'text', text: 'hi' }] }],
              'low',
            ),
          (err) =>
            err instanceof LlmError &&
            err.code === 'TRANSPORT' &&
            err.disposition === 'transient',
        )
        return
      }

      // Turn 1 on PI-1 opens sid1, then PI-2 (maxLiveSessions=1) parks PI-1 dormant.
      const t1Chunks = await collectTurn('PI-1', [{ role: 'user', content: [{ type: 'text', text: 'turn 1' }] }])
      const a1Text = t1Chunks
        .filter((c) => c.type === 'text-delta')
        .map((c) => c.text)
        .join('')
      assert.ok(sid1)
      assert.ok(a1Text.length > 0)
      await collectTurn('PI-2', [{ role: 'user', content: [{ type: 'text', text: 'evict pi-1' }] }])
      assert.equal(hasAnyLiveSessionOwner(home, sid1), false)

      const turn2Msgs = [
        { role: 'user', content: [{ type: 'text', text: 'turn 1' }] },
        {
          role: 'assistant',
          source: { kind: 'model', provider: 'antigravity-acp' },
          content: [{ type: 'text', text: a1Text }],
        },
        { role: 'user', content: [{ type: 'text', text: 'turn 2' }] },
      ]

      if (mode === 'malformed_resume') {
        await assert.rejects(
          () => collectTurn('PI-1', turn2Msgs),
          (err) =>
            err instanceof LlmError &&
            err.code === 'TRANSPORT' &&
            err.disposition === 'transient',
        )
        assert.equal(
          hasAnyLiveSessionOwner(home, sid1),
          true,
          'malformed session/resume must retain claim while worker is alive',
        )
        await rt.dispose()
        assert.equal(hasAnyLiveSessionOwner(home, sid1), false)
      } else {
        // Explicit RPC -32002 on session/resume releases sid1 claim immediately and falls back to session/new.
        const chunks = await collectTurn('PI-1', turn2Msgs)
        assert.ok(chunks.some((c) => c.type === 'finish' && c.reason.kind === 'stop'))
        assert.equal(
          hasAnyLiveSessionOwner(home, sid1),
          false,
          'explicit JsonRpcRemoteError -32002 releases source claim before exit',
        )
      }
    } finally {
      await rt.dispose()
    }
  }

  await runCase('malformed_config')
  await runCase('malformed_resume')
  await runCase('explicit_rpc_resume')
})

test('AcpProcess guards malformed session/update and session/request_permission params', async () => {
  const stdin = new PassThrough()
  const stdout = new PassThrough()
  stdin.setEncoding('utf8')
  const replies = []
  const threeReplies = Promise.withResolvers()
  let buf = ''
  const onLine = (line) => {
    const msg = JSON.parse(line)
    replies.push(msg)
  }
  const updates = []
  const permissions = []
  const logs = []
  const proc = new AcpProcess({
    argv: ['fake-agy', 'acp'],
    cwd: tmpdir(),
    clientName: 'pi-agy-acp',
    clientVersion: '0.2.3',
    log: (msg) => logs.push(msg),
    spawn: () => ({
      stdin,
      stdout,
      exited: new Promise(() => {}),
      terminate() {},
      stderrTail: () => '',
    }),
  })
  stdin.on('data', (chunk) => {
    buf += chunk
    const lines = buf.split('\n')
    buf = lines.pop()
    lines.filter(Boolean).forEach(onLine)
    const permissionReplies = replies.filter((m) => m.id === 10 || m.id === 11 || m.id === 12)
    permissionReplies.length === 3 && threeReplies.resolve()
  })

  const startPromise = proc.start(5_000)
  stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: 1, result: { protocolVersion: 1 } })}\n`)
  await startPromise

  const sessionPromise = proc.newSession(
    {},
    {
      onUpdate: (u) => updates.push(u),
      onPermission: (r) => {
        permissions.push(r)
        return { outcome: 'cancelled' }
      },
    },
    5_000,
  )
  stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: 2, result: { sessionId: 's1' } })}\n`)
  await sessionPromise

  stdout.write('{"jsonrpc":"2.0","method":"session/update","params":null}\n')
  stdout.write('{"jsonrpc":"2.0","method":"session/update","params":[]}\n')
  stdout.write('{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":42,"update":{}}}\n')
  stdout.write('{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"s1","update":null}}\n')
  stdout.write('{"jsonrpc":"2.0","id":10,"method":"session/request_permission","params":null}\n')
  stdout.write('{"jsonrpc":"2.0","id":11,"method":"session/request_permission","params":[]}\n')
  stdout.write('{"jsonrpc":"2.0","id":12,"method":"session/request_permission","params":{"sessionId":123}}\n')

  await threeReplies.promise
  const byId = new Map(replies.map((m) => [m.id, m]))
  assert.deepEqual(byId.get(10)?.result, { outcome: { outcome: 'cancelled' } })
  assert.deepEqual(byId.get(11)?.result, { outcome: { outcome: 'cancelled' } })
  assert.deepEqual(byId.get(12)?.result, { outcome: { outcome: 'cancelled' } })
  assert.equal(updates.length, 0)
  assert.equal(permissions.length, 0)
  assert.deepEqual(logs, [])
  proc.stop()
})

test('AcpProcess.exited and hasExited handle spawn throw, stop-before-exit, and throwing onExit listeners', async () => {
  // 1. Synchronous spawn() throw marks hasExited and resolves exited.
  const spawnFailProc = new AcpProcess({
    argv: ['fake-agy', 'acp'],
    cwd: tmpdir(),
    clientName: 'pi-agy-acp',
    clientVersion: '0.2.3',
    spawn: () => {
      throw new Error('spawn failed')
    },
  })
  await assert.rejects(() => spawnFailProc.start(1_000), /spawn failed/)
  assert.equal(spawnFailProc.hasExited, true)
  await spawnFailProc.exited

  // 2. stop() does not flip hasExited before child.exited.
  const childExited = Promise.withResolvers()
  const stdin = new PassThrough()
  const stdout = new PassThrough()
  const proc = new AcpProcess({
    argv: ['fake-agy', 'acp'],
    cwd: tmpdir(),
    clientName: 'pi-agy-acp',
    clientVersion: '0.2.3',
    spawn: () => ({
      stdin,
      stdout,
      exited: childExited.promise,
      terminate() {},
      stderrTail: () => '',
    }),
  })
  const startPromise = proc.start(5_000)
  stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: 1, result: { protocolVersion: 1 } })}\n`)
  await startPromise

  proc.stop()
  assert.equal(proc.alive, false)
  assert.equal(proc.hasExited, false)

  const stopWait = proc.stopAndWait(2_000)
  childExited.resolve({ code: 0, signal: null })
  await stopWait
  assert.equal(proc.hasExited, true)
  await proc.exited

  // 3. Throwing stderrTail / onExit listener during child exit still resolves exited & stopAndWait.
  const childExited3 = Promise.withResolvers()
  const stdin3 = new PassThrough()
  const stdout3 = new PassThrough()
  const proc3 = new AcpProcess({
    argv: ['fake-agy', 'acp'],
    cwd: tmpdir(),
    clientName: 'pi-agy-acp',
    clientVersion: '0.2.3',
    spawn: () => ({
      stdin: stdin3,
      stdout: stdout3,
      exited: childExited3.promise,
      terminate() {},
      stderrTail: () => {
        throw new Error('stderrTail boom')
      },
    }),
  })
  proc3.onExit(() => {
    throw new Error('listener boom')
  })
  const startPromise3 = proc3.start(5_000)
  stdout3.write(`${JSON.stringify({ jsonrpc: '2.0', id: 1, result: { protocolVersion: 1 } })}\n`)
  await startPromise3

  childExited3.resolve({ code: 0, signal: null })
  await proc3.exited
  assert.equal(proc3.hasExited, true)
  await proc3.stopAndWait(2_000)
})

test('runPreflight configures per-PID acp.<pid>.log and util exports isProcessAlive and ensureRealDirectory', async (t) => {
  const home = makeTempRoot(t, 'pi-per-pid-preflight-')
  assert.equal(isProcessAlive(process.pid), true)
  assert.equal(isProcessAlive(0), false)
  assert.equal(isProcessAlive(-1), false)

  const nested = ensureRealDirectory(home, ['a', 'b'])
  assert.equal(existsSync(nested), true)
  const linkRoot = makeTempRoot(t, 'pi-link-root-')
  const outside = makeTempRoot(t, 'pi-outside-')
  symlinkSync(
    outside,
    join(linkRoot, 'linked'),
    process.platform === 'win32' ? 'junction' : 'dir',
  )
  assert.throws(() => ensureRealDirectory(linkRoot, ['linked']), /symlink|non-directory/i)

  const argvSeen = []
  const rt = new AntigravityRuntime({
    config: { ...DEFAULT_CONFIG, command: fakeAgy, home, requireDoorstop: false },
    spawnAcp: (argv, cwd) => {
      argvSeen.push(argv)
      return spawnAcp([process.execPath, ...argv], cwd)
    },
    runCommand: async () => ({ code: 0, stdout: '1.5.29', stderr: '' }),
    log: { info() {}, warn() {} },
    onModelsChanged() {},
  })
  addCleanup(t, () => rt.dispose())
  await rt.warmup({ force: true })
  assert.equal(argvSeen.length, 1)
  const logIdx = argvSeen[0].indexOf('--log-file')
  assert.ok(logIdx >= 0)
  assert.equal(argvSeen[0][logIdx + 1], join(home, `acp.${process.pid}.log`))

  // Concurrent ensureRealDirectory calls handle EEXIST cleanly and digest preserves __proto__ keys.
  const raceHome = makeTempRoot(t, 'pi-ensure-race-')
  const results = await Promise.all(
    Array.from({ length: 8 }, () =>
      Promise.resolve().then(() => ensureRealDirectory(raceHome, ['nested', 'dir'])),
    ),
  )
  assert.equal(new Set(results).size, 1)
  const fileBlocker = join(raceHome, 'nested', 'file-blocker')
  writeFileSync(fileBlocker, 'not-a-dir')
  assert.throws(
    () => ensureRealDirectory(raceHome, ['nested', 'file-blocker']),
    /symlink|non-directory/i,
  )
  const protoA = JSON.parse('{"__proto__":{"a":1},"b":2}')
  const protoB = JSON.parse('{"b":2}')
  assert.notEqual(digest(protoA), digest(protoB))
})
