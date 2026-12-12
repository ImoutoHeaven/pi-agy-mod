/**
 * SQLite session database access for read-only telemetry and hidden upstream
 * error classification, protobuf context-window decoding, offline forked DB
 * truncation (`truncateSessionDb`) for checkpoint-backed fork/revert/resume,
 * stale artifact pruning (`pruneStaleSessionArtifacts`), and scoped cleanup.
 * @module pi-agy-acp/session-db
 */

import { randomBytes } from 'node:crypto'
import {
  closeSync,
  constants as fsConstants,
  fstatSync,
  lutimesSync,
  openSync,
  readdirSync,
  readSync,
  realpathSync,
  rmSync,
  unlinkSync,
  type BigIntStats,
} from 'node:fs'
import { join } from 'node:path'
import { DatabaseSync } from 'node:sqlite'
import { isValidBridgeTools, type BridgeTool } from './mcp-bridge.ts'
import type {
  FailureDisposition,
  FailureKind,
  LlmErrorCode,
} from './protocol.ts'
export type { FailureKind } from './protocol.ts'
import {
  atomicWriteFile,
  ensureRealDirectory,
  isPathContained,
  isProcessAlive,
  isRecord,
  isValidSessionId,
  sameSessionName,
  lstatBigIntOrMissing,
  lstatOrMissing,
} from './util.ts'

const EMPTY_BYTES = new Uint8Array(0)
const MAX_VARINT_SHIFT = 63n
const DEFAULT_MAX_META_ROWS = 64
export const MAX_TOOLS_SIDECAR_BYTES = 8 * 1024 * 1024
const LIVE_MARKER_RE = /^(.+)\.([1-9]\d*)\.([0-9a-f]{16})$/
const INSTANCE_ID_RE = /^[0-9a-f]{16}$/

/** Context window telemetry decoded from `gen_metadata.data`. */
export interface ContextWindowMetadata {
  maxContextTokens?: number
  estimatedTokensUsed?: number
}

/** Result of validating and statting one session's SQLite database and sidecars. */
export type ResolvedSessionDb =
  | { kind: 'ok'; dbPath: string; stamp: string }
  | { kind: 'missing' }
  | { kind: 'invalid' }

/** Per-table high-water marks read before a prompt segment begins or at a clean turn boundary. */
export interface SessionCursors {
  nextMetaIdx: number
  lastStepIdx: number
  lastExecMetaIdx: number
}

/** Inclusive high-water marks used to truncate a cloned offline session DB back to a checkpoint. */
export interface TruncateSessionCursors {
  readonly lastStepIdx: number
  readonly lastGenMetaIdx: number
  readonly lastExecMetaIdx: number
}

export interface ClassifiedFailure {
  readonly kind: FailureKind
  readonly code: LlmErrorCode
  readonly disposition: FailureDisposition
  readonly message: string
  readonly needsRebuild?: boolean
  readonly poisonedSignature?: boolean
  readonly resetTimestamp?: string
  readonly retryAfterSeconds?: number
}

export interface FailureClassifyInput {
  readonly source: 'sqlite_step' | 'rpc' | 'transport' | 'error'
  readonly payload?: string
  readonly rpc?: {
    readonly method?: string
    readonly code?: number
    readonly message?: string
    readonly data?: unknown
  }
  readonly errorName?: string
  readonly message?: string
  readonly isClosedError?: boolean
  readonly reachedModel?: boolean
  readonly runtimeDisposing?: boolean
}

/** Options for one merged `readSessionTurnData` query. */
export interface ReadSessionTurnDataOptions {
  metaFloorIdx: number | null
  turnMetaFloorIdx?: number | null
  lastStepIdx?: number | null
  checkStepsError?: boolean
  ifChangedSince?: string
  maxMetaRows?: number
}

/** Telemetry and optional hidden API error observed from one session DB read. */
export interface SessionTurnData {
  unchanged?: boolean
  stamp: string
  maxContextTokens?: number
  estimatedTokensUsed?: number
  hiddenError?: ClassifiedFailure
}

function isRealDirectory(path: string): boolean {
  try {
    const st = lstatOrMissing(path)
    return st !== undefined && !st.isSymbolicLink() && st.isDirectory()
  } catch {
    return false
  }
}

/**
 * Remove named entries inside a non-symlinked directory.
 * Never follows a replaced parent directory into paths outside the isolated home.
 */
export function removeArtifacts(
  directory: string,
  names: readonly string[],
): void {
  if (!isRealDirectory(directory)) return
  for (const name of names) {
    try {
      rmSync(join(directory, name), { recursive: true, force: true })
    } catch {
      // Locked or unreadable leftovers can be retried on the next startup.
    }
  }
}

function scanLiveMarkers(
  home: string,
  sessionId: string,
  selfInstanceId?: string,
): boolean {
  if (!isValidSessionId(sessionId)) return true
  try {
    const homeStat = lstatOrMissing(home)
    if (homeStat === undefined) return false
    if (homeStat.isSymbolicLink() || !homeStat.isDirectory()) return true
    const liveDir = join(home, 'live')
    const liveStat = lstatOrMissing(liveDir)
    if (liveStat === undefined) return false
    if (liveStat.isSymbolicLink() || !liveStat.isDirectory()) return true
    const realHome = realpathSync(home)
    const realLive = realpathSync(liveDir)
    if (!isPathContained(realHome, realLive)) return true
    const entries = readdirSync(realLive)
    const normSid =
      process.platform === 'win32' ? sessionId.toLowerCase() : sessionId
    for (const name of entries) {
      const match = LIVE_MARKER_RE.exec(name)
      const parsedPid =
        match && match[2] !== undefined ? Number(match[2]) : Number.NaN
      if (
        match &&
        match[1] !== undefined &&
        match[3] !== undefined &&
        isValidSessionId(match[1]) &&
        Number.isSafeInteger(parsedPid) &&
        parsedPid > 0
      ) {
        if (!sameSessionName(match[1], sessionId)) continue
        const entryPath = join(realLive, name)
        const st = lstatOrMissing(entryPath)
        if (st === undefined) continue
        if (st.isSymbolicLink() || !st.isFile()) return true
        const inst = match[3]
        if (
          selfInstanceId !== undefined &&
          parsedPid === process.pid &&
          inst === selfInstanceId
        ) {
          continue
        }
        if (parsedPid === process.pid) return true
        if (isProcessAlive(parsedPid)) return true
        try {
          unlinkSync(entryPath)
        } catch {
          // Best-effort dead-marker cleanup.
        }
      } else {
        const normName =
          process.platform === 'win32' ? name.toLowerCase() : name
        if (normName === normSid || normName.startsWith(`${normSid}.`)) {
          return true
        }
      }
    }
    return false
  } catch {
    return true
  }
}

/**
 * Atomically write a per-owner live-session marker under
 * `<home>/live/<sessionId>.<pid>.<instanceId>`.
 */
export function claimLiveSession(
  home: string,
  sessionId: string,
  instanceId: string,
): boolean {
  if (!isValidSessionId(sessionId) || !INSTANCE_ID_RE.test(instanceId)) {
    return false
  }
  try {
    const liveDir = ensureRealDirectory(home, ['live'])
    const realLive = realpathSync(liveDir)
    if (!isPathContained(realpathSync(home), realLive)) {
      return false
    }
    const markerPath = join(
      realLive,
      `${sessionId}.${process.pid}.${instanceId}`,
    )
    // Publish before checking peers. Concurrent contenders can both back
    // off, but neither can miss a peer that already entered the operation.
    closeSync(openSync(markerPath, 'wx', 0o600))
    if (!isSessionLiveInOtherOwner(home, sessionId, instanceId)) return true
    releaseLiveSession(home, sessionId, instanceId)
    return false
  } catch {
    return false
  }
}

/**
 * Remove this owner's live-session marker for `sessionId` (symlink-safe).
 */
export function releaseLiveSession(
  home: string,
  sessionId: string,
  instanceId: string,
): void {
  if (!isValidSessionId(sessionId) || !INSTANCE_ID_RE.test(instanceId)) {
    return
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
    const liveDir = join(home, 'live')
    if (!isRealDirectory(liveDir)) return
    const realLive = realpathSync(liveDir)
    if (!isPathContained(realpathSync(home), realLive)) return
    const markerPath = join(realLive, `${sessionId}.${process.pid}.${instanceId}`)
    const st = lstatOrMissing(markerPath)
    if (st !== undefined && !st.isSymbolicLink() && st.isFile()) {
      unlinkSync(markerPath)
    }
  } catch {
    // Ignore ENOENT / cleanup failures.
  }
}

/**
 * Whether another runtime instance (same PID with a different `instanceId`, or
 * another live PID) currently claims `sessionId`. Fails closed on symlinks or
 * corrupt marker entries matching `sessionId`.
 */
export function isSessionLiveInOtherOwner(
  home: string,
  sessionId: string,
  selfInstanceId: string,
): boolean {
  if (!INSTANCE_ID_RE.test(selfInstanceId)) return true
  return scanLiveMarkers(home, sessionId, selfInstanceId)
}

/**
 * Whether any live owner (including the calling instance) currently claims
 * `sessionId`. Fails closed on symlinks or corrupt marker entries.
 */
export function hasAnyLiveSessionOwner(
  home: string,
  sessionId: string,
): boolean {
  return scanLiveMarkers(home, sessionId, undefined)
}

/**
 * Reap dead-PID live-session markers under `<home>/live/` without touching
 * live siblings or the current process's markers.
 */
export function pruneDeadLiveMarkers(home: string): void {
  try {
    const homeStat = lstatOrMissing(home)
    if (
      homeStat === undefined ||
      homeStat.isSymbolicLink() ||
      !homeStat.isDirectory()
    ) {
      return
    }
    const liveDir = join(home, 'live')
    if (!isRealDirectory(liveDir)) return
    const realLive = realpathSync(liveDir)
    if (!isPathContained(realpathSync(home), realLive)) return
    for (const name of readdirSync(realLive)) {
      const match = LIVE_MARKER_RE.exec(name)
      if (
        !match ||
        match[1] === undefined ||
        match[2] === undefined ||
        !isValidSessionId(match[1])
      ) {
        continue
      }
      const pid = Number(match[2])
      if (!Number.isSafeInteger(pid) || pid <= 0) continue
      if (pid === process.pid || isProcessAlive(pid)) continue
      try {
        const entryPath = join(realLive, name)
        const st = lstatOrMissing(entryPath)
        if (st !== undefined && !st.isSymbolicLink() && st.isFile()) {
          unlinkSync(entryPath)
        }
      } catch {
        // Best-effort cleanup; ignore per-entry stat/unlink errors.
      }
    }
  } catch {
    // Best-effort cleanup.
  }
}

/**
 * Persist immutable advertised tool schemas for `sessionId` to a symlink-safe
 * sidecar `<home>/agy/conversations/<sessionId>.tools.json`.
 */
export function writeSessionToolsSidecar(
  home: string,
  sessionId: string,
  tools: readonly BridgeTool[],
): boolean {
  if (!isValidSessionId(sessionId) || !isValidBridgeTools(tools)) return false
  try {
    const convDir = ensureRealDirectory(home, ['agy', 'conversations'])
    const realConv = realpathSync(convDir)
    if (!isPathContained(realpathSync(home), realConv)) {
      return false
    }
    const targetPath = join(realConv, `${sessionId}.tools.json`)
    const existing = lstatOrMissing(targetPath)
    if (
      existing !== undefined &&
      (existing.isSymbolicLink() || !existing.isFile())
    ) {
      return false
    }
    const encoded = JSON.stringify(tools)
    if (Buffer.byteLength(encoded, 'utf8') > MAX_TOOLS_SIDECAR_BYTES) {
      return false
    }
    atomicWriteFile(targetPath, encoded, { ifChanged: true })
    return true
  } catch {
    return false
  }
}

/**
 * Read and validate `<home>/agy/conversations/<sessionId>.tools.json`.
 * Rejects symlinks, path traversal, files > 8 MiB, and invalid tool payloads.
 */
export function readSessionToolsSidecar(
  home: string,
  sessionId: string,
): BridgeTool[] | undefined {
  if (!isValidSessionId(sessionId)) return undefined
  let fd: number | undefined
  try {
    const homeStat = lstatOrMissing(home)
    if (
      homeStat === undefined ||
      homeStat.isSymbolicLink() ||
      !homeStat.isDirectory()
    ) {
      return undefined
    }
    const appData = join(home, 'agy')
    if (!isRealDirectory(appData)) return undefined
    const convDir = join(appData, 'conversations')
    if (!isRealDirectory(convDir)) return undefined
    const realConv = realpathSync(convDir)
    if (!isPathContained(realpathSync(home), realConv)) {
      return undefined
    }
    const targetPath = join(realConv, `${sessionId}.tools.json`)
    const st = lstatOrMissing(targetPath)
    if (st === undefined || st.isSymbolicLink() || !st.isFile()) {
      return undefined
    }
    fd = openSync(
      targetPath,
      fsConstants.O_RDONLY |
        (fsConstants.O_NOFOLLOW ?? 0) |
        (fsConstants.O_NONBLOCK ?? 0),
    )
    const fdStat = fstatSync(fd)
    if (!fdStat.isFile() || fdStat.size > MAX_TOOLS_SIDECAR_BYTES) {
      return undefined
    }
    const chunks: Buffer[] = []
    let totalBytes = 0
    const chunkBuf = Buffer.allocUnsafe(64 * 1024)
    while (totalBytes <= MAX_TOOLS_SIDECAR_BYTES) {
      const n = readSync(fd, chunkBuf, 0, chunkBuf.length, null)
      if (n === 0) break
      totalBytes += n
      if (totalBytes > MAX_TOOLS_SIDECAR_BYTES) return undefined
      chunks.push(Buffer.from(chunkBuf.subarray(0, n)))
    }
    const rawBuf = Buffer.concat(chunks, totalBytes)
    const parsed: unknown = JSON.parse(rawBuf.toString('utf8'))
    return isValidBridgeTools(parsed) ? parsed : undefined
  } catch {
    return undefined
  } finally {
    if (fd !== undefined) {
      try {
        closeSync(fd)
      } catch {
        // Ignore close failure.
      }
    }
  }
}

/**
 * Remove the per-session database, sidecars, brain, and annotation files left
 * behind by a single ACP session inside the isolated home.
 * Refuses to delete any session currently claimed by a live owner.
 */
export function removeSessionArtifacts(home: string, sessionId: string): void {
  if (!isValidSessionId(sessionId)) return
  const appData = join(home, 'agy')
  if (!isRealDirectory(appData)) return
  const owner = randomBytes(8).toString('hex')
  if (!claimLiveSession(home, sessionId, owner)) return
  try {
    removeArtifacts(join(appData, 'conversations'), [
      `${sessionId}.db`,
      `${sessionId}.db-wal`,
      `${sessionId}.db-shm`,
      `${sessionId}.db-journal`,
      `${sessionId}.tools.json`,
    ])
    removeArtifacts(join(appData, 'brain'), [sessionId])
    removeArtifacts(join(appData, 'annotations'), [`${sessionId}.pbtxt`])
  } finally {
    releaseLiveSession(home, sessionId, owner)
  }
}

/**
 * Remove stale per-session conversation DBs (plus sidecars, brain, annotations)
 * and orphaned `.tools.json` sidecars whose last modification time is older
 * than `maxAgeMs`, skipping any session ids in `preserveIds` or claimed by live
 * owners and without wiping recent sessions or `conversation_summaries.db`.
 */
export function pruneStaleSessionArtifacts(
  home: string,
  maxAgeMs: number,
  nowMs: number = Date.now(),
  preserveIds?: ReadonlySet<string>,
): void {
  if (!Number.isFinite(maxAgeMs) || maxAgeMs < 0) return
  pruneDeadLiveMarkers(home)
  const appData = join(home, 'agy')
  if (!isRealDirectory(appData)) return
  const convDir = join(appData, 'conversations')
  if (!isRealDirectory(convDir)) return
  try {
    if (!isPathContained(realpathSync(home), realpathSync(convDir))) return
  } catch {
    return
  }
  const cutoffMs = nowMs - maxAgeMs
  let entries: string[]
  try {
    entries = readdirSync(convDir)
  } catch {
    return
  }
  const seenDbIds = new Set<string>()
  for (const name of entries) {
    if (!name.endsWith('.db')) continue
    const sessionId = name.slice(0, -3)
    if (!isValidSessionId(sessionId)) continue
    seenDbIds.add(sessionId)
    if (preserveIds?.has(sessionId)) continue
    try {
      const dbPath = join(convDir, name)
      const dbStat = lstatOrMissing(dbPath)
      if (dbStat === undefined || dbStat.isSymbolicLink() || !dbStat.isFile()) {
        continue
      }
      let newestMtimeMs = dbStat.mtimeMs
      for (const suffix of ['-wal', '-shm', '-journal'] as const) {
        const sidecar = lstatOrMissing(`${dbPath}${suffix}`)
        if (
          sidecar !== undefined &&
          !sidecar.isSymbolicLink() &&
          sidecar.isFile()
        ) {
          if (sidecar.mtimeMs > newestMtimeMs) newestMtimeMs = sidecar.mtimeMs
        }
      }
      if (newestMtimeMs < cutoffMs) {
        removeSessionArtifacts(home, sessionId)
      }
    } catch {
      continue
    }
  }
  for (const name of entries) {
    if (!name.endsWith('.tools.json')) continue
    const sessionId = name.slice(0, -'.tools.json'.length)
    if (!isValidSessionId(sessionId)) continue
    if (seenDbIds.has(sessionId)) continue
    if (preserveIds?.has(sessionId)) continue
    try {
      if (lstatOrMissing(join(convDir, `${sessionId}.db`)) !== undefined) {
        continue
      }
      const toolsPath = join(convDir, name)
      const toolsStat = lstatOrMissing(toolsPath)
      if (
        toolsStat === undefined ||
        toolsStat.isSymbolicLink() ||
        !toolsStat.isFile()
      ) {
        continue
      }
      if (toolsStat.mtimeMs < cutoffMs) {
        removeSessionArtifacts(home, sessionId)
      }
    } catch {
      continue
    }
  }
}

function readVarint(
  buf: Uint8Array,
  start: number,
): { value: bigint; next: number } | undefined {
  let value = 0n
  let shift = 0n
  let pos = start
  while (pos < buf.length && shift <= MAX_VARINT_SHIFT) {
    const byte = buf[pos++] as number
    value |= BigInt(byte & 0x7f) << shift
    if ((byte & 0x80) === 0) return { value, next: pos }
    shift += 7n
  }
  return undefined
}

function skipField(
  buf: Uint8Array,
  pos: number,
  wireType: number,
): number | undefined {
  if (wireType === 0) return readVarint(buf, pos)?.next
  if (wireType === 1) return pos + 8 <= buf.length ? pos + 8 : undefined
  if (wireType === 2) {
    const len = readVarint(buf, pos)
    if (len === undefined) return undefined
    const byteLen = Number(len.value)
    if (!Number.isSafeInteger(byteLen) || byteLen < 0) return undefined
    const end = len.next + byteLen
    return end <= buf.length ? end : undefined
  }
  if (wireType === 5) return pos + 4 <= buf.length ? pos + 4 : undefined
  return undefined
}

function scanMessage<T>(
  buf: Uint8Array,
  targetField: number,
  expectedWireType: 0 | 2,
  onMatch: (payload: Uint8Array, varint: bigint) => T | undefined,
): T | undefined {
  let pos = 0
  let result: T | undefined
  while (pos < buf.length) {
    const tag = readVarint(buf, pos)
    if (tag === undefined) break
    pos = tag.next
    const fieldNumber = Number(tag.value >> 3n)
    const wireType = Number(tag.value & 7n)
    if (fieldNumber <= 0) break
    if (fieldNumber === targetField && wireType === expectedWireType) {
      if (wireType === 0) {
        const val = readVarint(buf, pos)
        if (val === undefined) break
        pos = val.next
        const matched = onMatch(EMPTY_BYTES, val.value)
        if (matched !== undefined) result = matched
        continue
      }
      const len = readVarint(buf, pos)
      if (len === undefined) break
      const byteLen = Number(len.value)
      if (!Number.isSafeInteger(byteLen) || byteLen < 0) break
      const end = len.next + byteLen
      if (end > buf.length) break
      const matched = onMatch(buf.subarray(len.next, end), 0n)
      if (matched !== undefined) result = matched
      pos = end
      continue
    }
    const next = skipField(buf, pos, wireType)
    if (next === undefined) break
    pos = next
  }
  return result
}

function decodeCtxWindow(
  ctxWindow: Uint8Array,
): ContextWindowMetadata | undefined {
  let maxContextTokens: number | undefined
  let estimatedTokensUsed: number | undefined
  let pos = 0
  while (pos < ctxWindow.length) {
    const tag = readVarint(ctxWindow, pos)
    if (tag === undefined) break
    pos = tag.next
    const fieldNumber = Number(tag.value >> 3n)
    const wireType = Number(tag.value & 7n)
    if (fieldNumber <= 0) break
    if (wireType === 0 && (fieldNumber === 1 || fieldNumber === 4)) {
      const val = readVarint(ctxWindow, pos)
      if (val === undefined) break
      pos = val.next
      const num = Number(val.value)
      if (val.value > 0n && Number.isSafeInteger(num)) {
        if (fieldNumber === 1) estimatedTokensUsed = num
        else maxContextTokens = num
      }
      continue
    }
    const next = skipField(ctxWindow, pos, wireType)
    if (next === undefined) break
    pos = next
  }
  if (maxContextTokens === undefined && estimatedTokensUsed === undefined)
    return undefined
  return {
    ...(maxContextTokens !== undefined ? { maxContextTokens } : {}),
    ...(estimatedTokensUsed !== undefined ? { estimatedTokensUsed } : {}),
  }
}

/**
 * Decode context window telemetry from `gen_metadata.data` along protobuf wire path
 * `1 (chatModel) -> 9 (chatStart) -> 10 (ctxWindow) -> {1: estimated_tokens_used, 4: max_context_tokens}`.
 * @param blob - raw protobuf bytes from `gen_metadata.data`.
 * @returns positive token counts, or `undefined` when absent or malformed.
 */
export function extractContextWindowMetadata(
  blob: Uint8Array,
): ContextWindowMetadata | undefined {
  if (!(blob instanceof Uint8Array) || blob.length === 0) return undefined
  return scanMessage(blob, 1, 2, (chatModel) =>
    scanMessage(chatModel, 9, 2, (chatStart) =>
      scanMessage(chatStart, 10, 2, (ctxWindow) => decodeCtxWindow(ctxWindow)),
    ),
  )
}

/**
 * Validate a session's SQLite database path and sidecar files (`-wal`, `-shm`, `-journal`),
 * rejecting symlinks, non-regular files, and escapes outside `home`, and returning a
 * lightweight change stamp derived from the already-obtained `lstatSync` metadata.
 */
export function resolveSessionDbPath(
  home: string,
  sessionId: string,
): ResolvedSessionDb {
  if (!isValidSessionId(sessionId)) return { kind: 'invalid' }
  try {
    const appData = join(home, 'agy')
    const appStat = lstatOrMissing(appData)
    if (appStat === undefined) return { kind: 'missing' }
    if (appStat.isSymbolicLink() || !appStat.isDirectory())
      return { kind: 'invalid' }

    const convDir = join(appData, 'conversations')
    const convStat = lstatOrMissing(convDir)
    if (convStat === undefined) return { kind: 'missing' }
    if (convStat.isSymbolicLink() || !convStat.isDirectory())
      return { kind: 'invalid' }

    if (!isPathContained(realpathSync(home), realpathSync(convDir)))
      return { kind: 'invalid' }

    const dbPath = join(convDir, `${sessionId}.db`)
    const dbStat = lstatBigIntOrMissing(dbPath)
    if (dbStat === undefined) return { kind: 'missing' }
    if (dbStat.isSymbolicLink() || !dbStat.isFile()) return { kind: 'invalid' }

    let walStat: BigIntStats | undefined
    let journalStat: BigIntStats | undefined
    // Reject symlinked or non-regular SQLite sidecar files before opening.
    for (const suffix of ['-wal', '-shm', '-journal'] as const) {
      const sidecarStat = lstatBigIntOrMissing(`${dbPath}${suffix}`)
      if (sidecarStat === undefined) continue
      if (sidecarStat.isSymbolicLink() || !sidecarStat.isFile()) {
        return { kind: 'invalid' }
      }
      if (suffix === '-wal') walStat = sidecarStat
      else if (suffix === '-journal') journalStat = sidecarStat
    }

    const stamp = `${dbStat.mtimeNs}:${dbStat.size}|${walStat?.mtimeNs ?? 0n}:${walStat?.size ?? 0n}|${journalStat?.mtimeNs ?? 0n}:${journalStat?.size ?? 0n}`
    return { kind: 'ok', dbPath, stamp }
  } catch {
    return { kind: 'invalid' }
  }
}

const DURATION_FULL_RE =
  /^(?:(?:\d+(?:\.\d*)?|\.\d+)(?:ns|[\u00b5\u03bc]s|ms|s|m|h))+$/
const DURATION_PART_RE = /(\d+(?:\.\d*)?|\.\d+)(ns|[\u00b5\u03bc]s|ms|s|m|h)/g

const DURATION_UNIT_SECONDS: Record<string, number> = {
  h: 3600,
  m: 60,
  s: 1,
  ms: 1e-3,
  '\u00b5s': 1e-6,
  '\u03bcs': 1e-6,
  ns: 1e-9,
}

/**
 * Parse a Go-style composite duration string (e.g. `32m51.529394773s`, `500ms`,
 * `250µs`, `250μs`, `1000ns`) into seconds, or `undefined` when malformed.
 */
export function parseDurationSeconds(raw: string): number | undefined {
  if (typeof raw !== 'string') return undefined
  const trimmed = raw.trim()
  if (trimmed.length === 0 || !DURATION_FULL_RE.test(trimmed)) return undefined
  let total = 0
  for (const match of trimmed.matchAll(DURATION_PART_RE)) {
    const amount = Number(match[1])
    const unit = DURATION_UNIT_SECONDS[match[2] as string]
    if (!Number.isFinite(amount) || unit === undefined) return undefined
    total += amount * unit
  }
  return Number.isFinite(total) ? total : undefined
}

const MAX_FAILURE_TEXT_CHARS = 16_384
const SAFE_TIMESTAMP_RE = /^[0-9T:\-.Z+]{4,64}$/
const SAFE_METHOD_RE = /^[A-Za-z0-9_.:/-]{1,64}$/

function extractPayloadField(
  payload: string,
  field: string,
): string | undefined {
  const jsonMatch = new RegExp(`"${field}"\\s*:\\s*"([^"]+)"`).exec(payload)
  if (jsonMatch?.[1] !== undefined) return jsonMatch[1]
  const protoQuoted = new RegExp(`\\b${field}\\s*:\\s*"([^"]+)"`).exec(payload)
  if (protoQuoted?.[1] !== undefined) return protoQuoted[1]
  const protoBare = new RegExp(`\\b${field}\\s*:\\s*([^\\s,}"]+)`).exec(payload)
  if (protoBare?.[1] !== undefined) return protoBare[1]
  return undefined
}

const AUTH_RE =
  /authentication required|not logged in|\bunauthenticated\b|\bsign\s+in\b|\b(?:http|status|code)\s*[:=]?\s*401\b|\(code\s+401\)|"code"\s*:\s*401\b|^\s*401(?:\s|:|$)/i
const PERMISSION_DENIED_RE =
  /\b(?:http|status|code)\s*[:=]?\s*403\b|\(code\s+403\)|"code"\s*:\s*403\b|^\s*403(?:\s|:|$)|\bpermission_denied\b|\bforbidden\b/i
const CONTEXT_WINDOW_RE =
  /could not convert a single message before hitting truncation|agent max token limit error|\bmax_token_limit\b|\bcontext[_ ]length[_ ]exceeded\b|\bcontext[_ ]window[_ ]exceeded\b|\bmodel_context_window_exceeded\b|\bcontext\s+(?:window|length|size)\b.*\b(?:exceed(?:ed|s|ing)?|overflow|limit|too\s+long|capacity|full)\b|\b(?:exceed(?:ed|s|ing)?|overflow|max(?:imum)?|limit)\b.*\bcontext\s+(?:window|length|size)\b|\bcontext\s+limit\s+(?:exceeded|reached)\b|\b(?:prompt|input)\s+(?:is\s+)?too\s+long\b(?=.*?\b(?:tokens?|context)\b)|\bprompt\s+exceeds\s+max\s+length\b|\b(?:input|prompt)\s+token\s+count\b.*?\bexceeds\s+(?:the\s+)?maximum\b|\b(?:input|prompt)\s+exceeds\s+(?:the\s+)?maximum\s+(?:number\s+of\s+)?tokens\b|\bexceeds\s+(?:the\s+)?(?:model'?s\s+)?maximum\s+(?:context|prompt|input)\s+(?:length|tokens)\b|\bmaximum\s+(?:context|prompt)\s+length\s+is\s+\d+|\bexceeded\s+model\s+token\s+limit\b|\bprompt\s+has\s+[\d,]+\s+tokens?\b.*\bcontext\s+size\b/i
const SHORT_RETRY_QUOTA_CEILING_SECONDS = 60
const TIMEOUT_GUARD_RE = /\b(?:timeout|timed?\s*out|deadline)\b/i
const HARD_QUOTA_RE =
  /\b(?:quota_exhausted|insufficient_quota)\b|prepaid\s+balance|spend\s+cap|out\s+of\s+budget|insufficient\s+(?:funds|credits?|balance)|billing\s+(?:limit|exhausted|disabled|required)/i
const SOFT_QUOTA_RE =
  /quota|\b(?:usage|daily|weekly|monthly|hourly|plan|account|subscription|spend)\s+limit\s+(?:reached|exceeded)\b|\bexceeded\s+your\s+(?:current\s+)?(?:usage|quota|allowance|plan|daily|weekly|monthly)\b|\breached\s+(?:your\s+monthly|today'?s)\s+.*?(?:allowance|limit)\b/i
const QUOTA_WINDOW_RE = /\b(?:hour|day|week|month|daily|weekly|monthly)\b/i
const RATE_LIMIT_PHRASE_RE =
  /\brate[\s_-]+limit(?:_exceeded)?\b|\btoo many requests\b|\bconcurrent\b|\bthrottl(?:ed|ing)\b|\badmission ceiling\b|(?<![a-z0-9])per[\s_-]+(?:minute|second)\b|\b(?:rpm|tpm|qpm|qps)\b/i
const INVALID_THINKING_SIG_RE =
  /\bmessages\.\d+\.content\.\d+(?:\.thinking\.signature: Field required|: Invalid `signature` in `thinking` block)/
const RATE_LIMIT_429_RE =
  /(?:\b(?:http|status|code)\s*[:=]?\s*429\b|\(code\s+429\)|"code"\s*:\s*429\b|^\s*429(?:\s|:|$)|\b429\s+(?:resource_exhausted|too\s+many\s+requests|rate[\s_-]+limit)\b|\bresource[\s_-]?exhausted\b)/i
const RATE_LIMIT_RE =
  /(?:\b(?:http|status|code)\s*[:=]?\s*429\b|\(code\s+429\)|"code"\s*:\s*429\b|^\s*429(?:\s|:|$)|\b429\s+(?:resource_exhausted|too\s+many\s+requests|rate[\s_-]+limit)\b|\bresource[\s_-]?exhausted\b|\brate[\s_-]+limit(?:_exceeded)?\b|\btoo many requests\b|\boverloaded\b|\bcapacity\b)/i
const OVERLOAD_RE = /\b(?:overloaded|capacity)\b/i
const HTTP_5XX_RE =
  /(?:\b(?:http|status|code)\s*[:=]?\s*(50[0234])\b|\(code\s+(50[0234])\)|"code"\s*:\s*(50[0234])\b|^\s*(50[0234])(?:\s|:|$)|\b(50[0234])\s+(?:unavailable|bad\s+gateway|gateway\s+timeout|internal(?:\s+server)?\s+error|service\s+unavailable|server\s+error|took\s+too\s+long)\b)/i
const SERVER_STATUS_LABELS: Record<string, string> = {
  '500': '500 INTERNAL',
  '502': '502 BAD_GATEWAY',
  '503': '503 UNAVAILABLE',
  '504': '504 GATEWAY_TIMEOUT',
}
const SERVER_STATUS_PATTERNS: readonly (readonly [RegExp, string])[] = [
  [/\bBAD_GATEWAY\b/, '502 BAD_GATEWAY'],
  [/\bGATEWAY_TIMEOUT\b/, '504 GATEWAY_TIMEOUT'],
  [
    /\bDEADLINE_EXCEEDED\b|"status"\s*:\s*"DEADLINE_EXCEEDED"/,
    '504 DEADLINE_EXCEEDED',
  ],
  [/"status"\s*:\s*"INTERNAL"|\bINTERNAL\s*\(code\s+500\)/, '500 INTERNAL'],
  [
    /\bSERVICE_UNAVAILABLE\b|\bUNAVAILABLE\b(?=\s*(?:\(code\s+50[0234]\)|:|,|"|$))|"status"\s*:\s*"UNAVAILABLE"|\bcode\s*[:=]\s*Unavailable\b|\bgrpc\b[^\n]*\bunavailable\b/i,
    '503 UNAVAILABLE',
  ],
]
const NOT_FOUND_RE =
  /(?:\b(?:http|status|code)\s*[:=]?\s*404\b|\(code\s+404\)|"code"\s*:\s*404\b|^\s*404(?:\s|:|$)|\b404\s+not[\s_-]*found\b)/i
const NOT_FOUND_CODE_WORD_RE = /\bNOT_FOUND\b/
const INVALID_ARGUMENT_RE =
  /(?:\b(?:http|status|code)\s*[:=]?\s*(?:400|413)\b|\(code\s+(?:400|413)\)|"code"\s*:\s*(?:400|413)\b|^\s*(?:400|413)(?:\s|:|$)|\binvalid_argument\b|\binvalid\s+(?:image|request|argument)\b|unable to process input image|(?<![a-z0-9_])request_too_large(?![a-z0-9_])|\bdecoded\s+body\s+exceeds\s+\d+\s+bytes\b)/i
const TIMEOUT_RE =
  /\bno response within \d+ms\b|\b(?:timed?\s*out|timeout|deadline\s+exceeded)\b|\bcode\s*[:=]\s*DeadlineExceeded\b|\bDeadlineExceeded\b/i
const WORKER_EXIT_RE =
  /\bagy acp exited\b|\bACP process exited\b|\bACP link unavailable\b/i
const CONFIG_ERROR_RE =
  /\b(?:ACP unavailable|missing dbghelp\.dll|Unsupported agy version|Invalid session ID returned by|ENOENT|EACCES)\b/i
const NETWORK_EOF_RE = /\bEOF\b/
const NETWORK_TRANSPORT_RE =
  /\b(?:unexpected\s+eof|connection\s+(?:reset|refused|closed|interrupted|lost|dropped|aborted)|broken\s+pipe|wsarecv|wsasend|tls\s+handshake|rst_stream|goaway|dial\s+tcp|stream\s+(?:terminated|closed|interrupted|lost|disconnected)|client\s+connection\s+lost|context\s+cancel(?:ed|led)|network\s+error|econnreset|econnaborted|etimedout|epipe|enotfound|eai_again|socket\s+hang\s+up|fetch\s+failed|other\s+side\s+closed)\b|http2:/i

function extractFailureFacts(input: FailureClassifyInput) {
  const numericCodes: number[] = []
  const statuses: string[] = []
  const reasons: string[] = []
  const snippets: string[] = []
  let retryDelay: { rawDelay: string; retryAfterSeconds: number } | undefined
  let quotaResetDelay:
    | { rawDelay: string; retryAfterSeconds: number }
    | undefined
  let resetTimestamp: string | undefined

  const parseDelayValue = (
    value: unknown,
  ): { rawDelay: string; retryAfterSeconds: number } | undefined => {
    if (typeof value === 'string') {
      const parsed = parseDurationSeconds(value)
      return parsed !== undefined && parsed > 0
        ? { rawDelay: value.trim(), retryAfterSeconds: parsed }
        : undefined
    }
    if (typeof value === 'number' && Number.isFinite(value) && value > 0) {
      return {
        rawDelay: `${Number(value.toFixed(3))}s`,
        retryAfterSeconds: value,
      }
    }
    return undefined
  }

  const visitData = (node: unknown, depth = 0): void => {
    if (depth > 5 || node === undefined || node === null) return
    if (typeof node === 'string') {
      if (node.length > 0) snippets.push(node.slice(0, MAX_FAILURE_TEXT_CHARS))
      return
    }
    if (Array.isArray(node)) {
      for (let i = 0; i < Math.min(node.length, 16); i++) {
        visitData(node[i], depth + 1)
      }
      return
    }
    if (!isRecord(node)) return
    visitData(node.error, depth + 1)
    visitData(node.metadata, depth + 1)
    visitData(node.details, depth + 1)
    const rawCode = node.code ?? node.errorCode ?? node.error_code
    if (typeof rawCode === 'number' && Number.isSafeInteger(rawCode)) {
      numericCodes.push(rawCode)
    } else if (typeof rawCode === 'string' && rawCode.trim().length > 0) {
      const n = Number(rawCode)
      if (Number.isSafeInteger(n)) numericCodes.push(n)
      else {
        statuses.push(rawCode.trim().slice(0, 64))
        snippets.push(rawCode.trim().slice(0, 256))
      }
    }
    for (const k of ['status', 'type'] as const) {
      const v = node[k]
      if (typeof v === 'string' && v.trim().length > 0) {
        const s = v.trim().slice(0, 64)
        statuses.push(s)
        snippets.push(`status:${s}`)
      }
    }
    if (typeof node.reason === 'string' && node.reason.trim().length > 0) {
      const r = node.reason.trim().slice(0, 128)
      reasons.push(r)
      snippets.push(`reason:${r}`)
    }
    for (const k of ['message', 'detail'] as const) {
      const v = node[k]
      if (typeof v === 'string' && v.length > 0) {
        snippets.push(v.slice(0, MAX_FAILURE_TEXT_CHARS))
      }
    }
    retryDelay ??= parseDelayValue(
      node.retryDelay ??
        node.retry_delay ??
        node.retryAfter ??
        node.retry_after ??
        node.retryAfterSeconds ??
        node.retry_after_seconds,
    )
    quotaResetDelay ??= parseDelayValue(
      node.quotaResetDelay ?? node.quota_reset_delay,
    )
    const ts =
      node.quotaResetTimeStamp ??
      node.quota_reset_timestamp ??
      node.resetTime ??
      node.reset_time
    if (
      resetTimestamp === undefined &&
      typeof ts === 'string' &&
      SAFE_TIMESTAMP_RE.test(ts.trim())
    ) {
      resetTimestamp = ts.trim()
    }
  }

  if (input.source === 'sqlite_step') {
    if (typeof input.payload === 'string' && input.payload.length > 0) {
      snippets.push(input.payload.slice(0, MAX_FAILURE_TEXT_CHARS))
    }
  } else if (input.source === 'rpc' && input.rpc !== undefined) {
    if (
      typeof input.rpc.code === 'number' &&
      Number.isSafeInteger(input.rpc.code)
    ) {
      numericCodes.push(input.rpc.code)
    }
    if (typeof input.rpc.message === 'string' && input.rpc.message.length > 0) {
      snippets.push(input.rpc.message.slice(0, MAX_FAILURE_TEXT_CHARS))
    }
    visitData(input.rpc.data)
  } else if (typeof input.message === 'string' && input.message.length > 0) {
    snippets.push(input.message.slice(0, MAX_FAILURE_TEXT_CHARS))
  }

  const text = snippets.join(' ').slice(0, MAX_FAILURE_TEXT_CHARS)
  const rawTs = resetTimestamp ?? extractPayloadField(text, 'quotaResetTimeStamp')
  resetTimestamp =
    rawTs !== undefined && SAFE_TIMESTAMP_RE.test(rawTs.trim())
      ? rawTs.trim()
      : undefined
  retryDelay ??= parseDelayValue(extractPayloadField(text, 'retryDelay'))
  quotaResetDelay ??= parseDelayValue(
    extractPayloadField(text, 'quotaResetDelay'),
  )
  return {
    text,
    numericCodes,
    statuses,
    reasons,
    retryDelay,
    quotaResetDelay,
    resetTimestamp,
  }
}

function classifyTransientServerStatus(
  text: string,
  numericCodes: readonly number[] = [],
  statuses: readonly string[] = [],
): string | undefined {
  for (const code of numericCodes) {
    const label = SERVER_STATUS_LABELS[String(code)]
    if (label !== undefined) return label
  }
  for (const status of statuses) {
    const upper = status.toUpperCase()
    if (upper === 'BAD_GATEWAY') return '502 BAD_GATEWAY'
    if (upper === 'GATEWAY_TIMEOUT') return '504 GATEWAY_TIMEOUT'
    if (upper === 'DEADLINE_EXCEEDED') return '504 DEADLINE_EXCEEDED'
    if (upper === 'INTERNAL') return '500 INTERNAL'
    if (upper === 'UNAVAILABLE' || upper === 'SERVICE_UNAVAILABLE') {
      return '503 UNAVAILABLE'
    }
  }
  const http5xx = HTTP_5XX_RE.exec(text)
  const code5xx =
    http5xx?.[1] ?? http5xx?.[2] ?? http5xx?.[3] ?? http5xx?.[4] ?? http5xx?.[5]
  if (code5xx !== undefined) {
    return SERVER_STATUS_LABELS[code5xx] ?? `HTTP ${code5xx}`
  }
  for (const [pattern, label] of SERVER_STATUS_PATTERNS) {
    if (pattern.test(text)) return label
  }
  return undefined
}

/** Format a bounded debug diagnostic string containing only safe classified metadata (never raw RPC/stderr/prompt/credential text). */
export function formatSafeFailureDiagnostic(
  classified: {
    readonly code: LlmErrorCode
    readonly disposition?: FailureDisposition
    readonly retryAfterSeconds?: number
    readonly kind?: FailureKind
  },
  context?: {
    readonly source?: string
    readonly rpcCode?: number
    readonly method?: string
  },
): string {
  const safeMethod =
    context?.method !== undefined && SAFE_METHOD_RE.test(context.method)
      ? context.method
      : undefined
  const safeSource =
    context?.source !== undefined && SAFE_METHOD_RE.test(context.source)
      ? context.source
      : undefined
  const parts = [
    `failure code=${classified.code}`,
    ...(classified.kind ? [`kind=${classified.kind}`] : []),
    ...(classified.disposition ? [`disposition=${classified.disposition}`] : []),
    ...(safeSource ? [`source=${safeSource}`] : []),
    ...(safeMethod ? [`method=${safeMethod}`] : []),
    ...(context?.rpcCode !== undefined && Number.isSafeInteger(context.rpcCode)
      ? [`rpcCode=${context.rpcCode}`]
      : []),
    ...(classified.retryAfterSeconds !== undefined &&
    Number.isFinite(classified.retryAfterSeconds)
      ? [`retryAfter=${classified.retryAfterSeconds}s`]
      : []),
  ]
  return parts.join(' ')
}

/**
 * Unified failure classifier across SQLite `step_type = 17`, ACP JSON-RPC errors
 * (`code`, `message`, allowlisted `data`), transport closures, worker exits, and
 * runtime exceptions. Never pastes raw RPC, stderr, or protobuf text into decision messages.
 */
export function classifyFailure(
  input: FailureClassifyInput,
): ClassifiedFailure {
  const facts = extractFailureFacts(input)
  const { text, numericCodes, statuses, reasons, retryDelay, quotaResetDelay, resetTimestamp } =
    facts
  const reachedModel = input.reachedModel === true

  if (input.errorName === 'AbortError') {
    return {
      kind: 'aborted',
      code: 'ABORTED',
      disposition: 'aborted',
      message: 'Request aborted',
    }
  }

  if (
    input.runtimeDisposing === true ||
    /\bAntigravity ACP runtime is disposed\b/i.test(text)
  ) {
    return {
      kind: 'disposed',
      code: 'PROVIDER_ERROR',
      disposition: 'permanent',
      message: 'Antigravity ACP runtime is disposed.',
    }
  }

  if (/\bACP process stopped\b/i.test(text)) {
    return {
      kind: 'unknown_error',
      code: 'PROVIDER_ERROR',
      disposition: 'permanent',
      message: 'Antigravity ACP process stopped',
    }
  }

  if (numericCodes.includes(-32002)) {
    return {
      kind: 'stale_session',
      code: 'PROVIDER_ERROR',
      disposition: 'stale_session',
      needsRebuild: true,
      message: 'Antigravity ACP session is stale or missing; rebuilding session',
    }
  }

  if (
    INVALID_THINKING_SIG_RE.test(text) ||
    reasons.some((r) => /INVALID_THINKING_SIGNATURE/i.test(r))
  ) {
    return {
      kind: 'invalid_thinking_signature',
      code: 'PROVIDER_ERROR',
      disposition: 'stale_session',
      needsRebuild: true,
      poisonedSignature: true,
      message:
        'Antigravity rejected an invalid thinking signature; rebuilding session on the next turn',
    }
  }

  if (
    numericCodes.includes(401) ||
    statuses.some((s) => /^UNAUTHENTICATED$/i.test(s)) ||
    AUTH_RE.test(text)
  ) {
    return {
      kind: 'auth',
      code: 'AUTH',
      disposition: 'permanent',
      message:
        'Antigravity requires sign-in: run `agy` once in a terminal or `agy acp --login` for headless/SSH setups (401 UNAUTHENTICATED)',
    }
  }

  const is429 =
    numericCodes.includes(429) ||
    statuses.some((s) => /^RESOURCE_EXHAUSTED$/i.test(s))
  const isOverflowText =
    !TIMEOUT_GUARD_RE.test(text) && CONTEXT_WINDOW_RE.test(text)
  const isExplicitQuota =
    reasons.some((r) => /\bQUOTA_EXHAUSTED\b/i.test(r)) ||
    HARD_QUOTA_RE.test(text) ||
    ((SOFT_QUOTA_RE.test(text) ||
      resetTimestamp !== undefined ||
      quotaResetDelay !== undefined) &&
      !RATE_LIMIT_PHRASE_RE.test(text) &&
      !isOverflowText &&
      !(
        (is429 || RATE_LIMIT_429_RE.test(text)) &&
        !QUOTA_WINDOW_RE.test(text) &&
        resetTimestamp === undefined &&
        quotaResetDelay === undefined &&
        retryDelay !== undefined &&
        retryDelay.retryAfterSeconds <= SHORT_RETRY_QUOTA_CEILING_SECONDS
      ))
  if (isExplicitQuota) {
    const quotaDelay = quotaResetDelay ?? retryDelay
    const details: string[] = []
    if (resetTimestamp !== undefined) {
      details.push(`resets at ${resetTimestamp}`)
    }
    if (quotaDelay !== undefined) {
      details.push(`retry in ${quotaDelay.rawDelay}`)
    }
    const suffix = details.length > 0 ? ` (${details.join(', ')})` : ''
    return {
      kind: 'quota',
      code: 'QUOTA',
      disposition: 'permanent',
      message: `Antigravity quota exceeded${suffix}`,
      ...(resetTimestamp !== undefined ? { resetTimestamp } : {}),
      ...(quotaDelay !== undefined
        ? { retryAfterSeconds: quotaDelay.retryAfterSeconds }
        : {}),
    }
  }

  if (
    numericCodes.includes(403) ||
    statuses.some((s) => /^PERMISSION_DENIED$/i.test(s)) ||
    PERMISSION_DENIED_RE.test(text)
  ) {
    return {
      kind: 'permission_denied',
      code: 'PERMISSION_DENIED',
      disposition: 'permanent',
      message: 'Antigravity permission denied (403 PERMISSION_DENIED)',
    }
  }

  if (CONFIG_ERROR_RE.test(text)) {
    return {
      kind: 'config_error',
      code: 'PROVIDER_ERROR',
      disposition: 'permanent',
      message: 'Antigravity ACP configuration or protocol error',
    }
  }

  if (
    !TIMEOUT_GUARD_RE.test(text) &&
    !RATE_LIMIT_PHRASE_RE.test(text) &&
    (reasons.some((r) =>
      /^(?:CONTEXT_LENGTH_EXCEEDED|CONTEXT_WINDOW_EXCEEDED)$/i.test(r),
    ) ||
      CONTEXT_WINDOW_RE.test(text))
  ) {
    return {
      kind: 'context_window',
      code: 'CONTEXT_WINDOW_EXCEEDED',
      disposition: 'context_overflow',
      message: 'context_length_exceeded: Antigravity context window exceeded',
    }
  }

  if (
    numericCodes.includes(400) ||
    numericCodes.includes(413) ||
    statuses.some((s) => /^INVALID_ARGUMENT$/i.test(s)) ||
    INVALID_ARGUMENT_RE.test(text)
  ) {
    const isImage = /Unable to process input image/i.test(text)
    return {
      kind: isImage ? 'invalid_image' : 'invalid_request',
      code: 'INVALID_REQUEST',
      disposition: 'permanent',
      message: isImage
        ? 'Antigravity rejected the request (400 INVALID_ARGUMENT): Unable to process input image'
        : 'Antigravity rejected the request (400 INVALID_ARGUMENT)',
    }
  }

  if (
    numericCodes.includes(404) ||
    statuses.some((s) => /^NOT_FOUND$/i.test(s)) ||
    NOT_FOUND_RE.test(text) ||
    NOT_FOUND_CODE_WORD_RE.test(text)
  ) {
    if (reachedModel) {
      return {
        kind: 'transient_not_found',
        code: 'SERVER',
        disposition: 'transient',
        message:
          'Antigravity upstream stream returned 404 after reaching the model',
      }
    }
    return {
      kind: 'model_not_found',
      code: 'UNKNOWN_MODEL',
      disposition: 'permanent',
      message: 'Antigravity model is unavailable (404 NOT_FOUND)',
    }
  }

  if (
    numericCodes.some((c) => c === -32600 || c === -32601 || c === -32602)
  ) {
    return {
      kind: 'invalid_request',
      code: 'INVALID_REQUEST',
      disposition: 'permanent',
      message: 'Antigravity rejected the request (invalid RPC request)',
    }
  }

  if (
    is429 ||
    reasons.some((r) => /\bRATE_LIMIT/i.test(r)) ||
    RATE_LIMIT_RE.test(text) ||
    RATE_LIMIT_PHRASE_RE.test(text)
  ) {
    const is429Text = is429 || RATE_LIMIT_429_RE.test(text)
    const serverStatus = !is429Text
      ? classifyTransientServerStatus(text, numericCodes, statuses)
      : undefined
    const details: string[] = []
    if (serverStatus !== undefined) details.push(serverStatus)
    if (retryDelay !== undefined) details.push(`retry in ${retryDelay.rawDelay}`)
    const suffix = details.length > 0 ? ` (${details.join(', ')})` : ''
    const baseMessage = is429Text
      ? 'Antigravity rate limit exceeded (429 RESOURCE_EXHAUSTED)'
      : OVERLOAD_RE.test(text)
        ? 'Antigravity model is temporarily overloaded or at capacity'
        : 'Antigravity rate limit exceeded'
    return {
      kind: 'rate_limit',
      code: 'RATE_LIMIT',
      disposition: 'transient',
      message: `${baseMessage}${suffix}`,
      ...(retryDelay !== undefined
        ? { retryAfterSeconds: retryDelay.retryAfterSeconds }
        : {}),
    }
  }

  const serverStatus = classifyTransientServerStatus(
    text,
    numericCodes,
    statuses,
  )
  if (serverStatus !== undefined) {
    const details = [serverStatus]
    if (retryDelay !== undefined) details.push(`retry in ${retryDelay.rawDelay}`)
    return {
      kind: 'server_unavailable',
      code: 'SERVER',
      disposition: 'transient',
      message: `Antigravity upstream server error (${details.join(', ')})`,
      ...(retryDelay !== undefined
        ? { retryAfterSeconds: retryDelay.retryAfterSeconds }
        : {}),
    }
  }

  if (TIMEOUT_RE.test(text)) {
    return {
      kind: 'timeout',
      code: 'TIMEOUT',
      disposition: 'transient',
      message: 'Antigravity request timeout',
    }
  }

  if (input.isClosedError === true || WORKER_EXIT_RE.test(text)) {
    return {
      kind: 'network_error',
      code: 'TRANSPORT',
      disposition: 'transient',
      message:
        'Antigravity network error: ACP worker exited or connection closed',
    }
  }

  if (NETWORK_EOF_RE.test(text) || NETWORK_TRANSPORT_RE.test(text)) {
    return {
      kind: 'network_error',
      code: 'TRANSPORT',
      disposition: 'transient',
      message: 'Antigravity upstream network error',
    }
  }

  if (input.source === 'sqlite_step') {
    return {
      kind: 'unknown_step_error',
      code: 'PROVIDER_ERROR',
      disposition: 'permanent',
      message: 'Antigravity step failed (unclassified provider error)',
    }
  }

  return {
    kind: 'unknown_error',
    code: 'PROVIDER_ERROR',
    disposition: 'permanent',
    message: 'Antigravity provider failure',
  }
}

/**
 * Classify a terminal `steps` error payload (`step_type = 17`) into a structured
 * error for the runtime, or `undefined` when empty.
 */
export function classifyStepErrorPayload(
  payload: string,
  reachedModel: boolean,
): ClassifiedFailure | undefined {
  if (typeof payload !== 'string' || payload.length === 0) return undefined
  return classifyFailure({
    source: 'sqlite_step',
    payload,
    reachedModel,
  })
}

function presentTables(db: DatabaseSync): Set<string> {
  const rows = db
    .prepare(
      "SELECT name FROM sqlite_master WHERE type = 'table' AND name IN ('gen_metadata', 'steps', 'executor_metadata')",
    )
    .all() as Array<{ name?: unknown }>
  const tables = new Set<string>()
  for (const row of rows) {
    if (typeof row.name === 'string') tables.add(row.name)
  }
  return tables
}

/**
 * Read `gen_metadata` (`MAX(idx) + 1`, or `0`), `steps` (`MAX(idx)`, or `-1`),
 * and `executor_metadata` (`MAX(idx)`, or `-1`) cursors in a single read-only
 * SQLite open. Returns `null` when the session database path is invalid,
 * symlinked, corrupt, or unreadable.
 */
export function readSessionCursors(
  home: string,
  sessionId: string,
): SessionCursors | null {
  const resolved = resolveSessionDbPath(home, sessionId)
  if (resolved.kind === 'missing') {
    return { nextMetaIdx: 0, lastStepIdx: -1, lastExecMetaIdx: -1 }
  }
  if (resolved.kind === 'invalid') return null
  let db: DatabaseSync | undefined
  try {
    db = new DatabaseSync(resolved.dbPath, { readOnly: true, timeout: 250 })
    const tables = presentTables(db)
    let nextMetaIdx = 0
    if (tables.has('gen_metadata')) {
      const row = db
        .prepare('SELECT MAX(idx) AS maxIdx FROM gen_metadata')
        .get() as { maxIdx?: unknown } | undefined
      if (row?.maxIdx !== null && row?.maxIdx !== undefined) {
        if (typeof row.maxIdx !== 'number' || !Number.isSafeInteger(row.maxIdx))
          return null
        const next = row.maxIdx + 1
        if (!Number.isSafeInteger(next)) return null
        nextMetaIdx = Math.max(0, next)
      }
    }
    let lastStepIdx = -1
    if (tables.has('steps')) {
      const row = db
        .prepare('SELECT MAX(idx) AS maxIdx FROM steps')
        .get() as { maxIdx?: unknown } | undefined
      if (row?.maxIdx !== null && row?.maxIdx !== undefined) {
        if (typeof row.maxIdx !== 'number' || !Number.isSafeInteger(row.maxIdx))
          return null
        lastStepIdx = row.maxIdx
      }
    }
    let lastExecMetaIdx = -1
    if (tables.has('executor_metadata')) {
      const row = db
        .prepare('SELECT MAX(idx) AS maxIdx FROM executor_metadata')
        .get() as { maxIdx?: unknown } | undefined
      if (row?.maxIdx !== null && row?.maxIdx !== undefined) {
        if (typeof row.maxIdx !== 'number' || !Number.isSafeInteger(row.maxIdx))
          return null
        lastExecMetaIdx = row.maxIdx
      }
    }
    return { nextMetaIdx, lastStepIdx, lastExecMetaIdx }
  } catch {
    return null
  } finally {
    db?.close()
  }
}

/**
 * Refresh a validated session database's modification timestamp so actively
 * reused checkpoint source DBs are not aged out by `pruneStaleSessionArtifacts`.
 * Strictly symlink-safe via `resolveSessionDbPath`; returns `false` on error.
 */
export function touchSessionDb(
  home: string,
  sessionId: string,
  now: Date = new Date(),
): boolean {
  if (!(now instanceof Date) || !Number.isFinite(now.getTime())) return false
  const resolved = resolveSessionDbPath(home, sessionId)
  if (resolved.kind !== 'ok') return false
  try {
    lutimesSync(resolved.dbPath, now, now)
    return true
  } catch {
    return false
  }
}

/**
 * Resolve exact inclusive truncation cursors for rolling back a failed
 * post-tool-delivery inference step while preserving all completed `MCP_TOOL`
 * steps up to the first failed `PLANNER_RESPONSE` (`15`) or `ERROR_MESSAGE` (`17`)
 * after `baseline.lastStepIdx`.
 */
export function resolveStepRollbackCursors(
  home: string,
  sessionId: string,
  baseline: SessionCursors,
): TruncateSessionCursors | null {
  if (
    !Number.isSafeInteger(baseline.lastStepIdx) ||
    baseline.lastStepIdx < -1 ||
    !Number.isSafeInteger(baseline.nextMetaIdx) ||
    baseline.nextMetaIdx < 0 ||
    !Number.isSafeInteger(baseline.lastExecMetaIdx) ||
    baseline.lastExecMetaIdx < -1
  ) {
    return null
  }
  const resolved = resolveSessionDbPath(home, sessionId)
  if (resolved.kind !== 'ok') return null
  let db: DatabaseSync | undefined
  try {
    db = new DatabaseSync(resolved.dbPath, { readOnly: true, timeout: 250 })
    const tables = presentTables(db)
    if (!tables.has('steps')) return null
    const rows = db
      .prepare(
        'SELECT idx, step_type FROM steps WHERE idx > ? ORDER BY idx ASC',
      )
      .all(baseline.lastStepIdx) as Array<{
      idx?: unknown
      step_type?: unknown
    }>
    let lastStepIdx = baseline.lastStepIdx
    for (const row of rows) {
      if (
        typeof row.idx !== 'number' ||
        !Number.isSafeInteger(row.idx) ||
        typeof row.step_type !== 'number'
      ) {
        continue
      }
      if (row.step_type === 15 || row.step_type === 17) {
        lastStepIdx = row.idx - 1
        break
      }
      lastStepIdx = row.idx
    }
    return {
      lastStepIdx,
      lastGenMetaIdx: baseline.nextMetaIdx - 1,
      lastExecMetaIdx: baseline.lastExecMetaIdx,
    }
  } catch {
    return null
  } finally {
    db?.close()
  }
}

/**
 * Truncate an offline, closed forked session's SQLite database back to the
 * inclusive cursor bounds of a clean checkpoint. Runs inside `BEGIN IMMEDIATE`
 * and performs a best-effort `PRAGMA wal_checkpoint(TRUNCATE)`. Strictly
 * fail-closed: returns `false` on any path validation or SQLite error.
 */
export function truncateSessionDb(
  home: string,
  sessionId: string,
  cursors: TruncateSessionCursors,
): boolean {
  if (
    !Number.isSafeInteger(cursors.lastStepIdx) ||
    cursors.lastStepIdx < -1 ||
    !Number.isSafeInteger(cursors.lastGenMetaIdx) ||
    cursors.lastGenMetaIdx < -1 ||
    !Number.isSafeInteger(cursors.lastExecMetaIdx) ||
    cursors.lastExecMetaIdx < -1
  ) {
    return false
  }
  const resolved = resolveSessionDbPath(home, sessionId)
  if (resolved.kind !== 'ok') return false
  let db: DatabaseSync | undefined
  let inTx = false
  try {
    db = new DatabaseSync(resolved.dbPath, { timeout: 5_000 })
    const tables = presentTables(db)
    db.exec('BEGIN IMMEDIATE')
    inTx = true
    if (tables.has('steps')) {
      db.prepare('DELETE FROM steps WHERE idx > ?').run(cursors.lastStepIdx)
    }
    if (tables.has('gen_metadata')) {
      db.prepare('DELETE FROM gen_metadata WHERE idx > ?').run(
        cursors.lastGenMetaIdx,
      )
    }
    if (tables.has('executor_metadata')) {
      db.prepare('DELETE FROM executor_metadata WHERE idx > ?').run(
        cursors.lastExecMetaIdx,
      )
    }
    db.exec('COMMIT')
    inTx = false
    try {
      // Best-effort WAL compaction; a transient `busy: 1` from a read-only
      // summarystore reconciler is harmless once COMMIT has succeeded.
      db.prepare('PRAGMA wal_checkpoint(TRUNCATE)').get()
    } catch {
      // Non-fatal.
    }
    return true
  } catch {
    if (inTx && db !== undefined) {
      try {
        db.exec('ROLLBACK')
      } catch {
        // Ignore rollback failure on closed/errored DB.
      }
    }
    return false
  } finally {
    db?.close()
  }
}

function validMetaFloor(value: number | null | undefined): number | null {
  return typeof value === 'number' && Number.isSafeInteger(value) && value >= 0
    ? value
    : null
}

/**
 * Read bounded context-window metadata and (optionally) terminal hidden API errors
 * from one session's SQLite database in a single read-only open.
 * Skips opening SQLite completely when `ifChangedSince` matches the current file stamp.
 * Strictly fail-closed: any SQLite error returns `undefined`.
 */
export function readSessionTurnData(
  home: string,
  sessionId: string,
  options: ReadSessionTurnDataOptions,
): SessionTurnData | undefined {
  const resolved = resolveSessionDbPath(home, sessionId)
  if (resolved.kind !== 'ok') return undefined
  if (
    options.ifChangedSince !== undefined &&
    options.ifChangedSince === resolved.stamp
  ) {
    return { unchanged: true, stamp: resolved.stamp }
  }

  const metaFloor = validMetaFloor(options.metaFloorIdx)
  const turnFloor = validMetaFloor(options.turnMetaFloorIdx)
  const stepCursor =
    typeof options.lastStepIdx === 'number' &&
    Number.isSafeInteger(options.lastStepIdx) &&
    options.lastStepIdx >= -1
      ? options.lastStepIdx
      : null
  const limit =
    options.maxMetaRows === undefined
      ? DEFAULT_MAX_META_ROWS
      : Number.isSafeInteger(options.maxMetaRows) && options.maxMetaRows > 0
        ? options.maxMetaRows
        : 0

  const needMax = metaFloor !== null && limit > 0
  const needEst = turnFloor !== null && limit > 0
  const needSteps = options.checkStepsError === true && stepCursor !== null
  if (!needMax && !needEst && !needSteps) {
    return { stamp: resolved.stamp }
  }

  let db: DatabaseSync | undefined
  try {
    db = new DatabaseSync(resolved.dbPath, { readOnly: true, timeout: 250 })
    const tables = presentTables(db)

    let maxContextTokens: number | undefined
    let estimatedTokensUsed: number | undefined
    if ((needMax || needEst) && tables.has('gen_metadata')) {
      const minFloor =
        needMax && needEst
          ? Math.min(metaFloor, turnFloor)
          : needMax
            ? metaFloor
            : (turnFloor as number)
      const stmt = db.prepare(
        'SELECT idx, data FROM gen_metadata WHERE idx >= ? ORDER BY idx DESC LIMIT ?',
      )
      for (const row of stmt.iterate(minFloor, limit) as Iterable<{
        idx?: unknown
        data?: unknown
      }>) {
        if (typeof row.idx !== 'number' || !(row.data instanceof Uint8Array))
          continue
        const wantMaxHere =
          needMax && maxContextTokens === undefined && row.idx >= metaFloor
        const wantEstHere =
          needEst &&
          estimatedTokensUsed === undefined &&
          row.idx >= (turnFloor as number)
        if (!wantMaxHere && !wantEstHere) break
        const meta = extractContextWindowMetadata(row.data)
        if (meta === undefined) continue
        if (wantMaxHere && meta.maxContextTokens !== undefined)
          maxContextTokens = meta.maxContextTokens
        if (wantEstHere && meta.estimatedTokensUsed !== undefined)
          estimatedTokensUsed = meta.estimatedTokensUsed
        if (
          (!needMax || maxContextTokens !== undefined) &&
          (!needEst || estimatedTokensUsed !== undefined)
        ) {
          break
        }
      }
    }

    let hiddenError: ClassifiedFailure | undefined
    if (needSteps && tables.has('steps')) {
      const latest = db
        .prepare(
          'SELECT step_type AS type, substr(step_payload, 1, 16384) AS payload FROM steps WHERE idx > ? ORDER BY idx DESC LIMIT 1',
        )
        .get(stepCursor) as { type?: unknown; payload?: unknown } | undefined
      if (latest?.type === 17) {
        const reachedModel =
          db
            .prepare(
              'SELECT 1 FROM steps WHERE idx > ? AND step_type = 15 LIMIT 1',
            )
            .get(stepCursor) !== undefined
        const text =
          latest.payload instanceof Uint8Array
            ? Buffer.from(latest.payload).toString('utf8')
            : typeof latest.payload === 'string'
              ? latest.payload
              : ''
        hiddenError = classifyStepErrorPayload(text, reachedModel) ?? {
          kind: 'unknown_step_error',
          code: 'PROVIDER_ERROR',
          disposition: 'permanent',
          message: 'Antigravity step failed (unclassified provider error)',
        }
      }
    }

    return {
      stamp: resolved.stamp,
      ...(maxContextTokens !== undefined ? { maxContextTokens } : {}),
      ...(estimatedTokensUsed !== undefined ? { estimatedTokensUsed } : {}),
      ...(hiddenError !== undefined ? { hiddenError } : {}),
    }
  } catch {
    return undefined
  } finally {
    db?.close()
  }
}
