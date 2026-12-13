import { lstatSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { atomicWriteFile, ensureRealDirectory, isRecord } from './util.ts'

/** Unified 1M context window enforced natively by `agy-mods/context-1m.json`. */
export const CONTEXT_WINDOW_1M = 1_000_000

/** Reasoning effort ids accepted by the Antigravity ACP `thought_level` option. */
export const EFFORTS = ['low', 'medium', 'high', 'xhigh', 'max'] as const
/** One Antigravity reasoning effort. */
export type Effort = (typeof EFFORTS)[number]

/** Supported quota percentage display conventions. */
const QUOTA_DISPLAY_MODES = ['used', 'remaining'] as const
/** Quota percentage display convention (`used` counts up from 0%, `remaining` counts down from 100%). */
export type QuotaDisplay = (typeof QUOTA_DISPLAY_MODES)[number]
/** Default quota percentage display convention when no env var or saved preference is set. */
export const DEFAULT_QUOTA_DISPLAY: QuotaDisplay = 'used'

/** Validated plugin configuration. */
export interface Config {
  /** Provider route id shown in the model picker. */
  provider: string
  /** Display name of the provider group. */
  displayName: string
  /** Absolute path of the `agy` executable; empty resolves pinned/PATH `agy`. */
  command: string
  /** Isolated Antigravity home for ACP sessions; empty uses `~/.cache/antigravity-acp`. */
  home: string
  /** Effort applied when a request carries none. */
  defaultEffort: Effort
  /** Maximum concurrent ACP sessions kept alive across conversations, subagents, and auxiliary calls. */
  maxLiveSessions: number
  /** Idle time after which inactive ACP sessions and an otherwise idle ACP process are closed. */
  idleSessionTtlMs: number
  /** Window that groups parallel tool calls into one Pi step. */
  parkSettleMs: number
  /** SSE keepalive interval for parked tool calls. */
  keepAliveMs: number
  /** Automatic continuations after an output-length stop (long decode). */
  longDecodeContinuations: number
  /** Minimum interval between quota refreshes through `agy usage`. */
  quotaTtlMs: number
  /** Inactivity stall timeout (ms) while waiting for model output (paused during parked tool calls); `0` disables. */
  turnInactivityTimeoutMs: number
  /** Timeout (ms) awaiting `agy` acknowledgement of a mid-turn steer prompt before failing closed. */
  steerAckTimeoutMs: number
  /**
   * @internal Test-harness-only opt-out for running offline `tests/fake-agy.mjs`
   * suites without `dbghelp.dll`; production always requires `agy-doorstop`.
   */
  requireDoorstop: boolean
}

export const DEFAULT_CONFIG: Config = {
  provider: 'antigravity-acp',
  displayName: 'Antigravity ACP',
  command: '',
  home: '',
  defaultEffort: 'high',
  maxLiveSessions: 16,
  idleSessionTtlMs: 1800000,
  parkSettleMs: 250,
  keepAliveMs: 15000,
  longDecodeContinuations: 3,
  quotaTtlMs: 120000,
  turnInactivityTimeoutMs: 300000,
  steerAckTimeoutMs: 10000,
  requireDoorstop: true,
}

export function asEffort(value: string | undefined): Effort | undefined {
  return EFFORTS.includes(value as Effort) ? (value as Effort) : undefined
}

export function asQuotaDisplay(
  value: string | undefined,
): QuotaDisplay | undefined {
  const normalized = value?.trim().toLowerCase()
  return QUOTA_DISPLAY_MODES.includes(normalized as QuotaDisplay)
    ? (normalized as QuotaDisplay)
    : undefined
}

const SETTINGS_FILE = 'settings.json'

export type ReadJsonObjectResult =
  | { kind: 'missing' }
  | { kind: 'ok'; value: Record<string, unknown> }
  | { kind: 'invalid'; reason: 'symlink' | 'unreadable' | 'invalid_json' }

/**
 * Inspect and parse a regular JSON object file without following symlinks,
 * stripping a single leading UTF-8 BOM when present.
 */
export function readJsonObject(path: string): ReadJsonObjectResult {
  let st: ReturnType<typeof lstatSync> | undefined
  try {
    st = lstatSync(path, { throwIfNoEntry: false })
  } catch {
    return { kind: 'invalid', reason: 'unreadable' }
  }
  if (st === undefined) return { kind: 'missing' }
  if (st.isSymbolicLink() || !st.isFile()) {
    return { kind: 'invalid', reason: 'symlink' }
  }
  let raw: string
  try {
    raw = readFileSync(path, 'utf8')
  } catch {
    return { kind: 'invalid', reason: 'unreadable' }
  }
  const text = raw.startsWith('\uFEFF') ? raw.slice(1) : raw
  try {
    const parsed: unknown = JSON.parse(text)
    return isRecord(parsed)
      ? { kind: 'ok', value: parsed }
      : { kind: 'invalid', reason: 'invalid_json' }
  } catch {
    return { kind: 'invalid', reason: 'invalid_json' }
  }
}

/** Read a JSON file as a plain object, returning `{}` when missing or invalid. */
export function readJson(path: string): Record<string, unknown> {
  const res = readJsonObject(path)
  return res.kind === 'ok' ? res.value : {}
}

/** Read the last remembered quota display preference from `home/settings.json`. */
export function readQuotaDisplayPreference(
  home: string,
): QuotaDisplay | undefined {
  const settings = readJson(join(home, SETTINGS_FILE))
  return typeof settings.quotaDisplay === 'string'
    ? asQuotaDisplay(settings.quotaDisplay)
    : undefined
}

/** Persist the user's quota display preference in `home/settings.json`. */
export function writeQuotaDisplayPreference(
  home: string,
  quotaDisplay: QuotaDisplay,
): void {
  const path = join(home, SETTINGS_FILE)
  try {
    ensureRealDirectory(home, [])
    const res = readJsonObject(path)
    if (res.kind === 'invalid') return
    const existing = res.kind === 'ok' ? res.value : {}
    const content = `${JSON.stringify({ ...existing, quotaDisplay }, null, 2)}\n`
    atomicWriteFile(path, content)
  } catch {
    // Best-effort preference persistence.
  }
}
