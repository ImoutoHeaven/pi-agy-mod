/**
 * Plan quota read through the official CLI's local `agy usage` command and
 * login-log email lookup without starting a conversation or sending a model
 * request.
 * @module pi-agy-acp/quota
 */

import {
  closeSync,
  fstatSync,
  openSync,
  readdirSync,
  readSync,
  realpathSync,
  statSync,
} from 'node:fs'
import { join } from 'node:path'
import { redactStderr } from './host.ts'
import type { CommandRunner } from './preflight.ts'
import { isPathContained, isRecord, lstatOrMissing } from './util.ts'

/** Best-effort identity from local logs and ACP subscription metadata. */
export interface AccountInfo {
  email?: string
  plan?: string
  tierId?: string
}

const LOG_SCAN_WINDOW = 64 * 1024
const MAX_ROTATED_LOGS = 10
const ROTATED_LOG_FILE = /^(?:cli|acp-server)-.+\.log$/
const AUTH_EMAIL_PATTERN =
  /(?:applyAuthResult:\s*email=|OAuth:\s*authenticated successfully as\s+)([^\s,]+)/g
const AUTH_REQUIRED_STDERR = /Authentication required\b/i
const USAGE_MAX_STDOUT_BYTES = 1024 * 1024
const MAX_QUOTA_ERROR_DETAIL_CHARS = 240

function sanitizeQuotaErrorDetail(stderr: string): string {
  const cleaned = redactStderr(stderr).replace(/\s+/g, ' ').trim()
  if (cleaned.length <= MAX_QUOTA_ERROR_DETAIL_CHARS) return cleaned
  return `${cleaned.slice(0, MAX_QUOTA_ERROR_DETAIL_CHARS - 3)}...`
}

function lastEmailInText(text: string): string | undefined {
  let email: string | undefined
  for (const match of text.matchAll(AUTH_EMAIL_PATTERN)) email = match[1]
  return email
}

function readLoggedEmailFromFile(path: string): string | undefined {
  let fd: number | undefined
  try {
    fd = openSync(path, 'r')
    const st = fstatSync(fd)
    if (!st.isFile() || st.size <= 0) return undefined
    const tailSize = Math.min(st.size, LOG_SCAN_WINDOW)
    const buf = Buffer.alloc(tailSize)
    const tailLength = readSync(fd, buf, 0, tailSize, st.size - tailSize)
    const fromTail = lastEmailInText(buf.toString('utf8', 0, tailLength))
    if (fromTail) return fromTail
    if (st.size > LOG_SCAN_WINDOW) {
      const headLength = readSync(fd, buf, 0, LOG_SCAN_WINDOW, 0)
      return lastEmailInText(buf.toString('utf8', 0, headLength))
    }
  } catch {
    // Missing or unreadable logs do not prevent quota checks.
  } finally {
    if (fd !== undefined) closeSync(fd)
  }
  return undefined
}

interface LogCandidate {
  realPath: string
  mtimeMs: number
  name: string
}

function resolveContainedLog(
  realRoot: string,
  candidatePath: string,
  name: string,
): LogCandidate | undefined {
  try {
    const realPath = realpathSync(candidatePath)
    if (!isPathContained(realRoot, realPath)) return undefined
    const st = statSync(realPath)
    if (!st.isFile()) return undefined
    return { realPath, mtimeMs: st.mtimeMs, name }
  } catch {
    return undefined
  }
}

function compareLogCandidates(a: LogCandidate, b: LogCandidate): number {
  if (b.mtimeMs !== a.mtimeMs) return b.mtimeMs - a.mtimeMs
  return a.name < b.name ? 1 : a.name > b.name ? -1 : 0
}

function collectDirectoryLogs(dir: string): string[] {
  let realRoot: string
  try {
    realRoot = realpathSync(dir)
  } catch {
    return []
  }
  const rotated: LogCandidate[] = []
  const logDir = join(realRoot, 'log')
  try {
    const realLogDir = realpathSync(logDir)
    if (isPathContained(realRoot, realLogDir) && statSync(realLogDir).isDirectory()) {
      for (const name of readdirSync(realLogDir)) {
        if (!ROTATED_LOG_FILE.test(name)) continue
        const entry = resolveContainedLog(realRoot, join(realLogDir, name), name)
        if (entry !== undefined) rotated.push(entry)
      }
    }
  } catch {
    // Missing or unreadable rotated log directory.
  }
  rotated.sort(compareLogCandidates)
  const candidates: LogCandidate[] = rotated.slice(0, MAX_ROTATED_LOGS)
  const direct = resolveContainedLog(realRoot, join(realRoot, 'cli.log'), 'cli.log')
  if (direct !== undefined) candidates.push(direct)
  candidates.sort(compareLogCandidates)
  const seen = new Set<string>()
  const unique: string[] = []
  for (const item of candidates) {
    if (seen.has(item.realPath)) continue
    seen.add(item.realPath)
    unique.push(item.realPath)
  }
  return unique
}

const MAX_HOME_PID_LOGS = 4
const HOME_PID_LOG_FILE = /^acp\.(\d+)\.log$/

/**
 * Build symlink-safe, `isPathContained`-verified log candidates under `home`:
 * current `acp.<pid>.log`, up to 4 newest `acp.<otherPid>.log`, legacy `acp.log`,
 * then `<home>/agy`.
 */
export function collectHomeLogCandidates(
  home: string,
  currentPid: number = process.pid,
): string[] {
  let homeStat
  try {
    homeStat = lstatOrMissing(home)
  } catch {
    return []
  }
  if (
    homeStat === undefined ||
    homeStat.isSymbolicLink() ||
    !homeStat.isDirectory()
  ) {
    return []
  }
  let realHome: string
  try {
    realHome = realpathSync(home)
  } catch {
    return []
  }
  const resolveHomeLog = (name: string): LogCandidate | undefined => {
    try {
      const candidatePath = join(realHome, name)
      const st = lstatOrMissing(candidatePath)
      if (st === undefined || st.isSymbolicLink() || !st.isFile()) {
        return undefined
      }
      return resolveContainedLog(realHome, candidatePath, name)
    } catch {
      return undefined
    }
  }
  const results: string[] = []
  const seen = new Set<string>()
  const addCandidate = (entry: LogCandidate | undefined): void => {
    if (entry === undefined || seen.has(entry.realPath)) return
    seen.add(entry.realPath)
    results.push(entry.realPath)
  }

  addCandidate(resolveHomeLog(`acp.${currentPid}.log`))

  const others: LogCandidate[] = []
  try {
    for (const name of readdirSync(realHome)) {
      const match = HOME_PID_LOG_FILE.exec(name)
      if (!match) continue
      const pid = Number(match[1])
      if (pid === currentPid) continue
      const entry = resolveHomeLog(name)
      if (entry !== undefined) others.push(entry)
    }
  } catch {
    // Missing or unreadable home directory entries.
  }
  others.sort(compareLogCandidates)
  for (const item of others.slice(0, MAX_HOME_PID_LOGS)) {
    addCandidate(item)
  }

  addCandidate(resolveHomeLog('acp.log'))

  try {
    const agyDir = join(realHome, 'agy')
    const agyStat = lstatOrMissing(agyDir)
    if (
      agyStat !== undefined &&
      !agyStat.isSymbolicLink() &&
      agyStat.isDirectory()
    ) {
      const realAgy = realpathSync(agyDir)
      if (isPathContained(realHome, realAgy)) results.push(realAgy)
    }
  } catch {
    // Ignore unreadable agy directory.
  }
  return results
}

/**
 * Read the latest login email across candidate log files and directories.
 * Directory entries scan `cli.log` plus the newest 10 `log/cli-*.log` and
 * `log/acp-server-*.log` files contained within that directory (sorted newest
 * first and deduplicated). Each file scans its tail 64 KiB first, falling back
 * to its head 64 KiB when larger than 64 KiB.
 */
export function readLoggedEmail(paths: readonly string[]): string | undefined {
  const seen = new Set<string>()
  for (const path of paths) {
    let st
    try {
      st = statSync(path)
    } catch {
      continue
    }
    if (st.isDirectory()) {
      for (const filePath of collectDirectoryLogs(path)) {
        if (seen.has(filePath)) continue
        seen.add(filePath)
        const email = readLoggedEmailFromFile(filePath)
        if (email) return email
      }
      continue
    }
    if (!st.isFile()) continue
    let realPath: string
    try {
      realPath = realpathSync(path)
    } catch {
      continue
    }
    if (seen.has(realPath)) continue
    seen.add(realPath)
    const email = readLoggedEmailFromFile(realPath)
    if (email) return email
  }
  return undefined
}

/** One quota window. */
export interface QuotaBucket {
  id: string
  name: string
  window: string
  remainingFraction?: number
  resetTime: string
}

/** One model group sharing its windows. */
export interface QuotaGroup {
  name: string
  description: string
  buckets: QuotaBucket[]
}

/** Quota snapshot. */
export interface QuotaSnapshot {
  status: 'ok' | 'error'
  updatedAt: string
  groups: QuotaGroup[]
  error?: string
  account?: AccountInfo
}

function parseBucket(raw: unknown): QuotaBucket | undefined {
  if (!isRecord(raw)) return undefined
  if (raw.disabled === true) return undefined
  const id = String(raw.id ?? '').trim()
  const window = String(raw.window ?? '').trim()
  if (id.length === 0 || window.length === 0) return undefined
  return {
    id,
    name: String(raw.name ?? ''),
    window,
    remainingFraction:
      typeof raw.remaining_fraction === 'number' &&
      Number.isFinite(raw.remaining_fraction)
        ? raw.remaining_fraction
        : undefined,
    resetTime: String(raw.reset_time ?? ''),
  }
}

/**
 * Parse `agy usage --output-format json` output.
 * @param stdout - command stdout.
 * @returns the quota groups.
 */
export function parseUsage(stdout: string): QuotaGroup[] {
  let parsed: unknown
  try {
    parsed = JSON.parse(stdout)
  } catch {
    throw new Error('agy usage returned invalid JSON')
  }
  const command = isRecord(parsed) ? parsed.command : undefined
  const data = isRecord(command) ? command.data : undefined
  const groups = isRecord(data) ? data.groups : undefined
  if (!Array.isArray(groups))
    throw new Error('agy usage returned no quota groups')
  return groups.filter(isRecord).map((group) => ({
    name: String(group.name ?? ''),
    description: String(group.description ?? ''),
    buckets: (Array.isArray(group.buckets) ? group.buckets : [])
      .map(parseBucket)
      .filter((bucket): bucket is QuotaBucket => bucket !== undefined),
  }))
}

/** Clamp a finite fraction to `0..1`, returning `undefined` otherwise. */
export function clampFraction(value: number | undefined): number | undefined {
  return typeof value === 'number' && Number.isFinite(value)
    ? Math.max(0, Math.min(1, value))
    : undefined
}

/** Cached quota reader with request coalescing. */
export class QuotaReader {
  private cached: QuotaSnapshot | undefined
  // Monotonic `performance.now()` starts near 0, so `-Infinity` guarantees an empty cache is never fresh.
  private cachedAtMs = -Infinity
  private inflight: Promise<QuotaSnapshot> | undefined
  private readonly binary: () => string
  private readonly run: CommandRunner
  private readonly ttlMs: number
  private readonly now: () => number

  /**
   * @param binary - returns the agy executable.
   * @param run - helper command runner.
   * @param ttlMs - cache lifetime.
   * @param now - monotonic clock in milliseconds.
   */
  constructor(
    binary: () => string,
    run: CommandRunner,
    ttlMs: number,
    now: () => number = () => performance.now(),
  ) {
    this.binary = binary
    this.run = run
    this.ttlMs = ttlMs
    this.now = now
  }

  /** Fresh successful data only; never starts a command. */
  peek(): QuotaSnapshot | undefined {
    return this.cached?.status === 'ok' &&
      this.now() - this.cachedAtMs < this.ttlMs
      ? this.cached
      : undefined
  }

  /**
   * Read the quota snapshot.
   * @param force - bypass the cache.
   * @returns the snapshot; failures resolve as `status: 'error'`.
   */
  async read(force = false): Promise<QuotaSnapshot> {
    if (
      !force &&
      this.cached !== undefined &&
      this.now() - this.cachedAtMs < this.ttlMs
    )
      return this.cached
    this.inflight ??= this.fetch().finally(() => {
      this.inflight = undefined
    })
    return this.inflight
  }

  private async fetch(): Promise<QuotaSnapshot> {
    try {
      const binary = this.binary()
      const result = await this.run(
        [binary, 'usage', '--output-format', 'json'],
        45_000,
        {
          maxStdoutBytes: USAGE_MAX_STDOUT_BYTES,
          abortOnStderr: AUTH_REQUIRED_STDERR,
        },
      )
      if (
        result.abortedBy === 'stderr' ||
        AUTH_REQUIRED_STDERR.test(result.stderr)
      ) {
        throw new Error(
          'Antigravity requires sign-in: run `agy` once in a terminal or `agy acp --login` for headless/SSH setups (Authentication required)',
        )
      }
      if (result.abortedBy === 'maxStdout') {
        throw new Error(
          `agy usage stdout exceeded ${USAGE_MAX_STDOUT_BYTES} bytes`,
        )
      }
      if (result.code !== 0) {
        const detail = sanitizeQuotaErrorDetail(result.stderr)
        throw new Error(
          detail.length > 0
            ? `agy usage failed (exit ${result.code}): ${detail}`
            : `agy usage failed (exit ${result.code})`,
        )
      }
      const snapshot: QuotaSnapshot = {
        status: 'ok',
        updatedAt: new Date().toISOString(),
        groups: parseUsage(result.stdout),
      }
      this.cached = snapshot
      this.cachedAtMs = this.now()
      return snapshot
    } catch (error) {
      const snapshot: QuotaSnapshot = {
        status: 'error',
        updatedAt: new Date().toISOString(),
        groups: this.cached?.groups ?? [],
        error: error instanceof Error ? error.message : String(error),
      }
      // Apply the same TTL to failures so settled events cannot hammer an unavailable CLI.
      this.cached = snapshot
      this.cachedAtMs = this.now()
      return snapshot
    }
  }
}
