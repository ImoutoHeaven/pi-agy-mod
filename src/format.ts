import type { QuotaDisplay } from './config.ts'
import {
  clampFraction,
  type AccountInfo,
  type QuotaBucket,
  type QuotaSnapshot,
} from './quota.ts'
import {
  EXPLICIT_MEMBERS_PREFIX,
  quotaForModel,
  type QuotaModelRef,
} from './quota-match.ts'
import type { RuntimeStatus } from './runtime.ts'

export interface FormattedNotice {
  text: string
  level: 'info' | 'warning' | 'error'
}

function formatAccount(account?: AccountInfo): string {
  return [account?.email, account?.plan].filter(Boolean).join(' · ')
}

/** Convert a remaining fraction (`0..1`) into the fraction shown for `display`. */
export function displayFraction(
  remainingFraction: number,
  display: QuotaDisplay = 'used',
): number {
  return display === 'used' ? 1 - remainingFraction : remainingFraction
}

export function formatQuotaStatus(
  snapshot: QuotaSnapshot,
  model?: QuotaModelRef,
  display: QuotaDisplay = 'used',
): string | undefined {
  const quota = quotaForModel(snapshot, model)
  if (!quota) return undefined
  return `AGY ${Math.round(displayFraction(quota.fraction, display) * 100)}%`
}

const WINDOW_DURATION = /^(\d+)([mhdw])$/
const WINDOW_UNIT_SECONDS: Record<string, number> = {
  m: 60,
  h: 3600,
  d: 86400,
  w: 7 * 86400,
}

function windowSeconds(window: string): number | undefined {
  const normalized = window.trim().toLowerCase()
  if (normalized === 'weekly') return 7 * 86400
  if (normalized === 'daily') return 86400
  const match = WINDOW_DURATION.exec(normalized)
  if (!match) return undefined
  const count = Number(match[1])
  const unit = WINDOW_UNIT_SECONDS[match[2]!]
  return count > 0 && unit !== undefined ? count * unit : undefined
}

function isUntouchedRollingReset(
  bucket: QuotaBucket,
  fraction: number | undefined,
  now: number,
): boolean {
  if (fraction === undefined || fraction < 1) return false
  const resetMs = Date.parse(bucket.resetTime)
  if (!Number.isFinite(resetMs)) return false
  const windowSecs = windowSeconds(bucket.window)
  if (windowSecs === undefined) return false
  return Math.abs((resetMs - now) / 1000 - windowSecs) <= 60
}

function resetCountdown(resetTime: string, now: number): string {
  const reset = Date.parse(resetTime)
  if (!Number.isFinite(reset)) return 'reset time unavailable'
  if (reset <= now) return 'resetting soon'
  const minutes = Math.floor((reset - now) / 60_000)
  if (minutes === 0) return 'resets in <1m'
  const hours = Math.floor(minutes / 60)
  if (hours >= 24) return `resets in ${Math.floor(hours / 24)}d ${hours % 24}h`
  if (hours > 0) return `resets in ${hours}h ${minutes % 60}m`
  return `resets in ${minutes}m`
}

export function formatQuota(
  snapshot: QuotaSnapshot,
  now = Date.now(),
  display: QuotaDisplay = 'used',
): FormattedNotice {
  const stale = snapshot.status === 'error' && snapshot.groups.length > 0
  const lines = [`Antigravity Quota${stale ? ' (stale)' : ''}`]
  const account = formatAccount(snapshot.account)
  if (account) lines.push(`  Account:  ${account}`)
  let level: FormattedNotice['level'] =
    snapshot.status === 'error' ? 'error' : 'info'
  if (snapshot.status === 'error')
    lines.push(`✖ Error: ${snapshot.error || 'Quota request failed.'}`)
  if (snapshot.groups.length === 0 && snapshot.status !== 'error') {
    lines.push('No quota data available.')
  }
  for (const group of snapshot.groups) {
    lines.push('', `  ${group.name || 'Unnamed model group'}`)
    const description = group.description
      .replace(EXPLICIT_MEMBERS_PREFIX, '')
      .trim()
    if (description) {
      lines.push(`    ${description}`)
    }
    if (group.buckets.length === 0)
      lines.push('    No quota windows available.')
    for (const bucket of group.buckets) {
      const fraction = clampFraction(bucket.remainingFraction)
      const shown =
        fraction === undefined ? undefined : displayFraction(fraction, display)
      const filled = shown === undefined ? 0 : Math.round(shown * 12)
      const bar = '█'.repeat(filled) + '░'.repeat(12 - filled)
      const percent =
        shown === undefined ? 'n/a' : `${Math.round(shown * 100)}%`
      const label = (
        bucket.window ||
        bucket.name ||
        bucket.id ||
        'quota'
      ).padEnd(7)
      const reset =
        bucket.resetTime && !isUntouchedRollingReset(bucket, fraction, now)
          ? ` · ${resetCountdown(bucket.resetTime, now)}`
          : ''
      lines.push(`    ${label} [${bar}] ${percent.padStart(4)}${reset}`)
      if (fraction !== undefined) {
        if (fraction <= 0.05) level = 'error'
        else if (fraction <= 0.2 && level !== 'error') level = 'warning'
      }
    }
  }
  return { text: lines.join('\n'), level }
}

export function formatStatus(status: RuntimeStatus): FormattedNotice {
  const badges = {
    ready: '● ready',
    idle: '○ idle (lazy — starts on first turn)',
    starting: '◐ starting',
    error: '✖ error',
  }
  const binary = status.binary
    ? `${status.version || 'unknown version'} (${status.binary})`
    : 'not probed yet (lazy init on first turn)'
  const account = formatAccount(status.account)
  const lines = [
    `Antigravity ACP · ${badges[status.state]}`,
    `  Binary:   ${binary}`,
    `  Home:     ${status.home}`,
    ...(account ? [`  Account:  ${account}`] : []),
    `  Sessions: ${status.liveSessions} live · ${status.activeTurns} active turn(s)`,
    `  Context:  ${status.contextWindow ? `${Math.round(status.contextWindow / 1024)}K tokens` : 'dynamic (unprobed)'} · default effort: ${status.defaultEffort}${status.efforts.length > 0 ? ` (${status.efforts.join(', ')})` : ''}`,
    '  Models:',
  ]
  if (status.models.length === 0) lines.push('    No models available.')
  for (const model of status.models) {
    const efforts =
      model.efforts.length > 0
        ? `[${model.efforts.join(', ')}]`
        : model.fixedEffort
          ? `[${model.fixedEffort}] (fixed)`
          : 'no effort selector'
    const ctx = model.contextWindow
      ? ` · ${Math.round(model.contextWindow / 1024)}K`
      : ''
    lines.push(`    ${model.id} (${model.name}) — ${efforts}${ctx}`)
  }
  if (status.lastTurn) {
    const turn = status.lastTurn
    const duration =
      turn.durationMs < 1000
        ? `${Math.round(turn.durationMs)}ms`
        : `${(turn.durationMs / 1000).toFixed(1)}s`
    const retries =
      turn.retryNotices > 0 ? ` · ${turn.retryNotices} retries` : ''
    lines.push(
      `  Last turn: ${turn.model} · effort: ${turn.effort} · ${turn.outcome} · ${duration}${retries}`,
    )
  }
  if (status.error) lines.push(`✖ Error: ${status.error}`)
  return {
    text: lines.join('\n'),
    level:
      status.state === 'error'
        ? 'error'
        : status.lastTurn?.outcome === 'error'
          ? 'warning'
          : 'info',
  }
}
