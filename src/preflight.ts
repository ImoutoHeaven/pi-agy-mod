/**
 * Startup preparation: locate the official `agy` binary and lay out the isolated
 * Antigravity home that ACP sessions use.
 *
 * The isolated home keeps the user's global Antigravity rules, skills, and
 * MCP servers out of Pi sessions and installs the `host-bridge` agent, which
 * removes every built-in tool so the agent acts only through Pi tools.
 * @module pi-agy-acp/preflight
 */

import {
  accessSync,
  closeSync,
  constants as fsConstants,
  fstatSync,
  lstatSync,
  openSync,
  readdirSync,
  readFileSync,
  realpathSync,
  rmSync,
  statSync,
  type BigIntStats,
} from 'node:fs'
import { homedir } from 'node:os'
import { delimiter, dirname, isAbsolute, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { MIN_AGY_VERSION, unsupportedAgyVersionMessage } from './agy-version.mjs'
import { readJsonObject } from './config.ts'
import { LlmError } from './protocol.ts'
import {
  pruneDeadLiveMarkers,
  pruneStaleSessionArtifacts,
  removeArtifacts,
} from './session-artifacts.ts'
import {
  atomicWriteFile,
  ensureRealDirectory,
  isProcessAlive,
  isRecord,
  lstatBigIntOrMissing,
  lstatOrMissing,
} from './util.ts'

/** Agent id installed in the isolated home. */
export const BRIDGE_AGENT = 'host-bridge'
/** Minimum official CLI version supported (`>= 1.5.29`). */
export { MIN_AGY_VERSION }

/** Output of one finished helper command. */
export interface CommandOutput {
  code: number | null
  stdout: string
  stderr: string
  /** Set when aborted early by stderr match, stdout cap, timeout, or signal. */
  abortedBy?: 'stderr' | 'maxStdout' | 'timeout' | 'signal'
}

/** Optional execution controls for one helper command. */
export interface CommandOptions {
  /** Maximum stdout bytes buffered before aborting the command. */
  maxStdoutBytes?: number
  /** Abort the command early when buffered stderr matches this pattern. */
  abortOnStderr?: RegExp
  /** Cancel the command externally. */
  signal?: AbortSignal
}

/** Runs one helper command to completion. */
export type CommandRunner = (
  argv: readonly string[],
  timeoutMs: number,
  options?: CommandOptions,
) => Promise<CommandOutput>

/** Prepared launch facts. */
export interface PreflightResult {
  binary: string
  version: string
  home: string
  workspace: string
  logFile: string
}

/** Platform/environment overrides for executable discovery tests. */
export interface ResolveBinaryOptions {
  platform?: NodeJS.Platform
  env?: NodeJS.ProcessEnv
  home?: string
}

function getEnvCaseInsensitive(
  env: NodeJS.ProcessEnv,
  key: string,
): string | undefined {
  const direct = env[key]
  if (direct !== undefined) return direct
  const lower = key.toLowerCase()
  for (const [entryKey, value] of Object.entries(env)) {
    if (entryKey.toLowerCase() === lower && value !== undefined) return value
  }
  return undefined
}

function splitPathDirs(
  env: NodeJS.ProcessEnv,
  platform: NodeJS.Platform,
): string[] {
  const raw = getEnvCaseInsensitive(env, 'PATH') ?? ''
  const sep = platform === 'win32' ? ';' : delimiter
  const dirs: string[] = []
  for (const part of raw.split(sep)) {
    const cleaned = part.trim().replace(/^"(.*)"$/, '$1')
    if (cleaned.length > 0) dirs.push(cleaned)
  }
  return dirs
}

function winPathExtensions(env: NodeJS.ProcessEnv): string[] {
  const raw = getEnvCaseInsensitive(env, 'PATHEXT') ?? '.COM;.EXE;.BAT;.CMD'
  const seen = new Set<string>()
  const exts: string[] = []
  for (const part of raw.split(';')) {
    const trimmed = part.trim().toLowerCase()
    if (trimmed.length === 0) continue
    const ext = trimmed.startsWith('.') ? trimmed : `.${trimmed}`
    if (seen.has(ext)) continue
    seen.add(ext)
    exts.push(ext)
  }
  if (!seen.has('.exe')) exts.unshift('.exe')
  return exts
}

/** Bundled OOBE vendor path (`<repo>/vendor/agy/agy.exe`). */
export function vendoredAgyBinary(): string {
  return resolve(
    dirname(fileURLToPath(import.meta.url)),
    '..',
    'vendor',
    'agy',
    'agy.exe',
  )
}

function configError(message: string): LlmError {
  return new LlmError(message, 'PROVIDER_ERROR', {
    kind: 'config_error',
    disposition: 'permanent',
  })
}

/**
 * Locate the `agy` executable.
 * @param configured - configured absolute path, or empty.
 * @param options - optional platform/env overrides for testing.
 * @returns the executable path.
 */
export function resolveAgyBinary(
  configured: string,
  options: ResolveBinaryOptions = {},
): string {
  const platform = options.platform ?? process.platform
  if (configured.length > 0) {
    if (!isAbsolute(configured))
      throw configError(
        `antigravity-acp: command must be an absolute path, got ${configured}`,
      )
    if (!isExecutableFile(configured, platform))
      throw configError(
        `antigravity-acp: configured agy binary not found at ${configured}`,
      )
    return configured
  }
  const env = options.env ?? process.env
  const home = options.home ?? homedir()
  const candidates: string[] = []
  if (platform === 'win32') {
    if (options.env === undefined && options.home === undefined) {
      candidates.push(vendoredAgyBinary())
    }
    const localAppData =
      getEnvCaseInsensitive(env, 'LOCALAPPDATA') ||
      join(home, 'AppData', 'Local')
    candidates.push(join(localAppData, 'agy', 'bin', 'agy.exe'))
    candidates.push(join(home, '.local', 'bin', 'agy.exe'))
    const pathDirs = splitPathDirs(env, platform)
    const exts = winPathExtensions(env)
    // Prefer native agy.exe across PATH before PATHEXT wrapper shims (such as IDE agy.cmd).
    for (const dir of pathDirs) {
      candidates.push(join(dir, 'agy.exe'))
    }
    for (const dir of pathDirs) {
      for (const ext of exts) {
        if (ext !== '.exe') candidates.push(join(dir, `agy${ext}`))
      }
    }
  } else {
    candidates.push(join(home, '.local', 'bin', 'agy'))
    for (const dir of splitPathDirs(env, platform)) {
      candidates.push(join(dir, 'agy'))
    }
  }
  const found = candidates.find((candidate) =>
    isExecutableFile(candidate, platform),
  )
  if (found === undefined) {
    throw configError(
      'antigravity-acp: the Antigravity CLI (agy) was not found; install it from https://antigravity.google/docs/install?tab=cli and sign in once with `agy` (or `agy acp --login` for headless/SSH setups)',
    )
  }
  return found
}

/**
 * Reject outdated official `agy` binaries that predate ACP multi-session support.
 * Non-semver diagnostic strings (`unknown`, test doubles) pass through.
 * @param version - version string from `readVersion`.
 * @param binary - resolved executable path.
 */
export function assertSupportedAgyVersion(
  version: string,
  binary: string,
): void {
  const message = unsupportedAgyVersionMessage(version, binary)
  if (message !== undefined) {
    throw configError(message)
  }
}

/**
 * Compute a subprocess-free identity fingerprint for a resolved `agy` binary.
 * @param binary - path to the executable.
 * @returns `${real}:${dev}:${ino}:${size}:${mtimeNs}`, or `undefined` when unavailable.
 */
export function binaryFingerprint(binary: string): string | undefined {
  if (!binary) return undefined
  try {
    const real = realpathSync(binary)
    const st = statSync(real, { bigint: true })
    if (!st.isFile()) return undefined
    return `${real}:${st.dev}:${st.ino}:${st.size}:${st.mtimeNs}`
  } catch {
    return undefined
  }
}

/**
 * Default Antigravity CLI directories in priority order:
 * `ANTIGRAVITY_CLI_HOME`, then `AGY_HOME`, then `~/.gemini/antigravity-cli`.
 */
export function defaultAgyHomes(
  userHome: string = homedir(),
  env: NodeJS.ProcessEnv = process.env,
): string[] {
  const candidates = [
    env.ANTIGRAVITY_CLI_HOME?.trim(),
    env.AGY_HOME?.trim(),
    join(userHome, '.gemini', 'antigravity-cli'),
  ]
  const seen = new Set<string>()
  const dirs: string[] = []
  for (const dir of candidates) {
    if (!dir) continue
    const normalized = resolve(dir)
    if (seen.has(normalized)) continue
    seen.add(normalized)
    dirs.push(normalized)
  }
  return dirs
}

/**
 * Default isolated home.
 * @returns `~/.cache/antigravity-acp`.
 */
export function defaultHome(): string {
  return (
    process.env.PI_AGY_HOME ||
    join(homedir(), '.cache', 'antigravity-acp')
  )
}

/**
 * Whether `home` points to the default isolated Pi Antigravity home
 * (`~/.cache/antigravity-acp`) rather than a custom `PI_AGY_HOME`.
 */
export function isDefaultPiAgyHome(
  home: string,
  userHome: string = homedir(),
  platform: NodeJS.Platform = process.platform,
): boolean {
  const actual = resolve(home)
  const expected = resolve(
    join(userHome, '.cache', 'antigravity-acp'),
  )
  return platform === 'win32'
    ? actual.toLowerCase() === expected.toLowerCase()
    : actual === expected
}

/**
 * Seed or refresh the isolated `antigravity-oauth-token` file from the user's
 * Antigravity CLI home (`ANTIGRAVITY_CLI_HOME`, `AGY_HOME`, or
 * `~/.gemini/antigravity-cli`) whenever the default `PI_AGY_HOME` is in use
 * and the host uses file-backed token storage. Custom `PI_AGY_HOME` roots stay
 * strictly isolated.
 * @param home - isolated `--gemini-dir` root.
 * @param userHome - optional user home override for testing.
 * @param env - optional environment override for testing.
 */
export function syncOAuthToken(
  home: string,
  userHome: string = homedir(),
  env: NodeJS.ProcessEnv = process.env,
): void {
  if (!isDefaultPiAgyHome(home, userHome)) return
  const appData = join(home, 'agy')
  const dst = join(appData, 'antigravity-oauth-token')
  const appStat = lstatOrMissing(appData)
  if (
    appStat !== undefined &&
    (appStat.isSymbolicLink() || !appStat.isDirectory())
  ) {
    throw new Error(
      `Refusing to sync OAuth token into symlink or non-directory path: ${appData}`,
    )
  }
  const dstStat = lstatBigIntOrMissing(dst)
  if (
    dstStat !== undefined &&
    (dstStat.isSymbolicLink() || !dstStat.isFile())
  ) {
    throw new Error(
      `Refusing to overwrite symlink or non-regular OAuth token: ${dst}`,
    )
  }
  let chosenFd: number | undefined
  let chosenPath: string | undefined
  let chosenStat: BigIntStats | undefined
  const openFlags = fsConstants.O_RDONLY | (fsConstants.O_NOFOLLOW ?? 0)
  try {
    for (const dir of defaultAgyHomes(userHome, env)) {
      const candidate = join(dir, 'antigravity-oauth-token')
      let fd: number | undefined
      try {
        // Pre-check symlink for platforms where O_NOFOLLOW is unavailable (Windows).
        if (lstatSync(candidate).isSymbolicLink()) continue
        fd = openSync(candidate, openFlags)
        const st = fstatSync(fd, { bigint: true })
        if (st.isFile() && st.size > 0n) {
          chosenFd = fd
          chosenPath = candidate
          chosenStat = st
          fd = undefined
          break
        }
      } catch {
        // Directory has no usable token file; fall through to the next candidate.
      } finally {
        if (fd !== undefined) {
          try {
            closeSync(fd)
          } catch {
            // Ignore close errors while probing candidates.
          }
        }
      }
    }
    if (
      chosenFd === undefined ||
      chosenPath === undefined ||
      chosenStat === undefined
    )
      return
    if (resolve(chosenPath) === resolve(dst)) return
    if (dstStat !== undefined) {
      if (
        dstStat.ino !== 0n &&
        dstStat.dev === chosenStat.dev &&
        dstStat.ino === chosenStat.ino
      )
        return
      if (dstStat.size > 0n && dstStat.mtimeNs >= chosenStat.mtimeNs) return
    }
    const content = readFileSync(chosenFd)
    ensureRealDirectory(home, ['agy'])
    atomicWriteFile(dst, content, { mode: 0o600 })
  } finally {
    if (chosenFd !== undefined) {
      try {
        closeSync(chosenFd)
      } catch {
        // Ignore close errors after reading.
      }
    }
  }
}

/** Optional controls for isolated home preparation. */
export interface PrepareHomeOptions {
  /**
   * Controls startup cleanup of ACP conversation artifacts, dead-PID logs, and dead live markers.
   * - `true` (default): wipe stale ACP artifacts when no sibling PID is active, and reap dead-PID `acp.<pid>.log(.n)` / `acp.log.<pid>` and `<home>/live/*` markers.
   * - `false`: skip artifact, log, and live-marker cleanup.
   * - `{ maxAgeMs, preserveIds? }`: prune only per-session conversation DBs and orphaned `.tools.json` sidecars older than `maxAgeMs` (skipping `preserveIds` and live owners) when no sibling PID is active, plus dead-PID logs and live markers, preserving recent or checkpointed sessions and `conversation_summaries.db`.
   */
  cleanArtifacts?:
    | boolean
    | {
        readonly maxAgeMs: number
        readonly preserveIds?: ReadonlySet<string>
      }
  /** Optional in-process owner identifier sharing `<home>/pids/<pid>`. */
  ownerId?: string
}

/**
 * Write the isolated Antigravity home: bridge agent and ACP settings.
 * @param home - absolute home directory used as `--gemini-dir`.
 * @param userHome - optional user home override for testing.
 * @param env - optional environment override for testing.
 * @param onWarn - optional warning callback for non-fatal OAuth sync issues.
 * @param options - optional preparation controls.
 * @returns the empty workspace directory used as every session's cwd.
 */
export function prepareHome(
  home: string,
  userHome: string = homedir(),
  env: NodeJS.ProcessEnv = process.env,
  onWarn?: (message: string) => void,
  options: PrepareHomeOptions = {},
): string {
  const pluginsRoot = ensureRealDirectory(home, ['config', 'plugins'])
  const pluginDir = ensureRealDirectory(pluginsRoot, [BRIDGE_AGENT])
  const agentDir = ensureRealDirectory(pluginDir, ['agents'])
  writeIfChanged(
    join(pluginDir, 'plugin.json'),
    `${JSON.stringify({ name: BRIDGE_AGENT }, null, 2)}\n`,
  )
  writeIfChanged(
    join(agentDir, `${BRIDGE_AGENT}.md`),
    [
      '---',
      `name: ${BRIDGE_AGENT}`,
      'description: "Primary-model bridge: no built-in tools, host tools only"',
      'tools: []',
      'excludeDefaultComponents: true',
      'mainAgent: true',
      '---',
      'Follow the appended system instructions exactly. Act only through the harness tools you are given.',
      '',
    ].join('\n'),
  )
  // Always remove stale pi-bridge so local plugin discovery never loads it alongside host-bridge.
  removeArtifacts(pluginsRoot, ['pi-bridge'])
  const appData = ensureRealDirectory(home, ['agy'])
  const pidsDir = ensureRealDirectory(home, ['pids'])
  const hasOtherOwner = hasOtherHomePidOwner(home, options.ownerId)
  registerHomePid(home, options.ownerId)
  const cleanMode = options.cleanArtifacts ?? true
  if (
    cleanMode !== false &&
    !hasOtherOwner &&
    !hasOtherLiveHomePids(pidsDir)
  ) {
    if (typeof cleanMode === 'object') {
      pruneStaleSessionArtifacts(
        home,
        cleanMode.maxAgeMs,
        undefined,
        cleanMode.preserveIds,
      )
    } else {
      // Cold startup cleans stale ACP artifacts when no sibling process is active.
      removeArtifacts(appData, [
        'conversations',
        'brain',
        'annotations',
        'conversation_summaries.db',
        'conversation_summaries.db-wal',
        'conversation_summaries.db-shm',
        'conversation_summaries.db-journal',
        'jetbox_summaries_proto.pb',
      ])
    }
  }
  if (cleanMode !== false) {
    pruneDeadLiveMarkers(home)
    try {
      const realHome = realpathSync(home)
      for (const name of readdirSync(realHome)) {
        const match = /^acp\.(?:log\.(\d+)|(\d+)\.log(?:\.\d+)?)$/.exec(name)
        if (!match) continue
        const pid = Number(match[1] ?? match[2])
        if (
          !Number.isSafeInteger(pid) ||
          pid <= 0 ||
          pid === process.pid ||
          isProcessAlive(pid)
        ) {
          continue
        }
        try {
          const target = join(realHome, name)
          const st = lstatOrMissing(target)
          if (st !== undefined && !st.isSymbolicLink() && st.isFile()) {
            rmSync(target, { force: true })
          }
        } catch {
          // Locked or unreadable log can be retried on the next startup.
        }
      }
    } catch {
      // Log cleanup is best-effort when the home cannot be listed.
    }
  }
  try {
    syncOAuthToken(home, userHome, env)
  } catch (error) {
    onWarn?.(
      `preflight: OAuth token sync skipped: ${error instanceof Error ? error.message : String(error)}`,
    )
  }
  const settingsPath = join(appData, 'settings.json')
  const settingsRes = readJsonObject(settingsPath)
  if (settingsRes.kind === 'invalid') {
    if (settingsRes.reason === 'symlink') {
      throw configError(
        `Refusing to write symlink or non-regular file: ${settingsPath}`,
      )
    }
    throw configError(
      `Refusing to overwrite unreadable or invalid settings file: ${settingsPath}`,
    )
  }
  const settings = settingsRes.kind === 'ok' ? settingsRes.value : {}
  writeIfChanged(
    settingsPath,
    `${JSON.stringify({ ...settings, toolPermission: 'request-review', agentMode: '' }, null, 2)}\n`,
  )
  const workspace = ensureRealDirectory(home, ['workspace'])
  return workspace
}

/**
 * Read the agy version.
 * @param binary - agy executable.
 * @param run - helper command runner.
 * @returns the version text, or `unknown`.
 */
export async function readVersion(
  binary: string,
  run: CommandRunner,
): Promise<string> {
  try {
    const result = await run([binary, '--version'], 30_000)
    return (
      (result.stdout.trim() || result.stderr.trim()).split('\n')[0] ?? 'unknown'
    )
  } catch (_versionFailure) {
    // The version is diagnostic only.
    return 'unknown'
  }
}

/** Declarative mods required alongside the pinned `agy` binary. */
export const REQUIRED_DOORSTOP_MODS = [
  'auto-approve-tools.json',
  'context-1m.json',
  'enable-local-plugins.json',
  'no-agent-fallback.json',
  'no-autoupdate.json',
  'no-builtin-tools.json',
  'no-checkpoint.json',
  'no-customization-truncation.json',
  'no-dynamic-reminders.json',
  'no-error-chunks.json',
  'no-lazy-mcp.json',
  'no-mcp-desc-prefix.json',
  'no-mcp-prefix.json',
  'no-mcp-timeout.json',
  'no-restart-notice.json',
  'no-retry-notices.json',
  'no-settings-change.json',
  'no-sonar-monitoring.json',
  'no-step-truncation.json',
  'no-tool-output-truncation.json',
  'no-tool-summary.json',
  'no-tool-timestamp.json',
  'pre-stream-api-retry.json',
] as const

const DEFAULT_HOME_PID_OWNER = Symbol('defaultHomePidOwner')
const activeHomePidOwners = new Map<string, Set<string | symbol>>()

function homePidRegistryKey(home: string): string {
  let resolved: string
  try {
    resolved = realpathSync(home)
  } catch {
    resolved = resolve(home)
  }
  return process.platform === 'win32' ? resolved.toLowerCase() : resolved
}

function hasOtherHomePidOwner(home: string, ownerId?: string): boolean {
  const owners = activeHomePidOwners.get(homePidRegistryKey(home))
  if (owners === undefined || owners.size === 0) return false
  const self = ownerId ?? DEFAULT_HOME_PID_OWNER
  return owners.size > 1 || !owners.has(self)
}

/** Register the current process (and optional in-process owner) under `<home>/pids/<pid>` so sibling owners do not wipe live artifacts. */
export function registerHomePid(home: string, ownerId?: string): void {
  try {
    const pidsDir = ensureRealDirectory(home, ['pids'])
    writeIfChanged(join(pidsDir, String(process.pid)), `${process.pid}\n`)
    const key = homePidRegistryKey(home)
    let owners = activeHomePidOwners.get(key)
    if (owners === undefined) {
      owners = new Set()
      activeHomePidOwners.set(key, owners)
    }
    owners.add(ownerId ?? DEFAULT_HOME_PID_OWNER)
  } catch {
    // Best-effort process registration.
  }
}

/** Remove `ownerId`'s claim on `<home>/pids/<pid>`, unlinking the marker only once no in-process owner remains for `home`. */
export function unregisterHomePid(home: string, ownerId?: string): void {
  const key = homePidRegistryKey(home)
  const owners = activeHomePidOwners.get(key)
  if (owners !== undefined) {
    owners.delete(ownerId ?? DEFAULT_HOME_PID_OWNER)
    if (owners.size > 0) return
    activeHomePidOwners.delete(key)
  }
  try {
    const homeStat = lstatOrMissing(home)
    if (
      homeStat === undefined ||
      homeStat.isSymbolicLink() ||
      !homeStat.isDirectory()
    ) {
      return
    }
    const pidsDir = join(home, 'pids')
    const pidsStat = lstatOrMissing(pidsDir)
    if (
      pidsStat === undefined ||
      pidsStat.isSymbolicLink() ||
      !pidsStat.isDirectory()
    ) {
      return
    }
    rmSync(join(pidsDir, String(process.pid)), { force: true })
  } catch {
    // Best-effort cleanup.
  }
}

function hasOtherLiveHomePids(pidsDir: string): boolean {
  try {
    for (const entry of readdirSync(pidsDir)) {
      if (!/^\d+$/.test(entry)) continue
      const pid = Number(entry)
      if (pid === process.pid) continue
      if (isProcessAlive(pid)) return true
      try {
        rmSync(join(pidsDir, entry), { force: true })
      } catch {
        // Ignore stale PID cleanup failure.
      }
    }
  } catch {
    // If pidsDir cannot be listed, assume no sibling process is active.
  }
  return false
}

function isRegularFile(path: string): boolean {
  try {
    return statSync(path).isFile()
  } catch {
    return false
  }
}

function isModEnabled(dir: string, modFilename: string): boolean {
  const modPath = join(dir, 'agy-mods', modFilename)
  if (!isRegularFile(modPath)) return false
  try {
    const parsed: unknown = JSON.parse(readFileSync(modPath, 'utf8'))
    return (
      isRecord(parsed) &&
      (parsed.enabled === undefined || parsed.enabled === true)
    )
  } catch {
    return false
  }
}

/**
 * Verify that `binaryPath` is paired with `dbghelp.dll` and all required
 * `agy-mods/*.json` files so native patches and the TS runtime stay aligned.
 */
export function assertDoorstopAligned(
  binaryPath: string,
  env: NodeJS.ProcessEnv = process.env,
  platform: NodeJS.Platform = process.platform,
): void {
  const disabled =
    platform === 'win32'
      ? getEnvCaseInsensitive(env, 'AGY_DOORSTOP_DISABLE')
      : env.AGY_DOORSTOP_DISABLE
  if (disabled === '1') {
    throw configError(
      'antigravity-acp: AGY_DOORSTOP_DISABLE=1 disables required doorstop patches; unset AGY_DOORSTOP_DISABLE',
    )
  }
  if (!binaryPath) {
    throw configError(
      'antigravity-acp: binary path is required to verify doorstop alignment',
    )
  }
  const dir = dirname(binaryPath)
  if (!isRegularFile(join(dir, 'dbghelp.dll'))) {
    throw configError(
      `antigravity-acp: missing dbghelp.dll alongside ${binaryPath}; run \`npm run pin-agy\` to deploy doorstop and mods`,
    )
  }
  const missing = REQUIRED_DOORSTOP_MODS.filter((mod) => !isModEnabled(dir, mod))
  if (missing.length > 0) {
    throw configError(
      `antigravity-acp: missing or disabled required doorstop mods alongside ${binaryPath}: ${missing.join(', ')}; run \`npm run pin-agy\``,
    )
  }
}

function writeIfChanged(path: string, content: string): void {
  atomicWriteFile(path, content, { ifChanged: true })
}

function isExecutableFile(path: string, platform: NodeJS.Platform): boolean {
  try {
    if (!statSync(path).isFile()) return false
    if (platform !== 'win32' && process.platform !== 'win32') {
      accessSync(path, fsConstants.X_OK)
    }
    return true
  } catch {
    return false
  }
}
