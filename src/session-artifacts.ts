/**
 * Symlink-safe session filesystem ownership markers, tool sidecars,
 * SQLite database path validation, and stale artifact cleanup.
 * @module pi-agy-acp/session-artifacts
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
import { isValidBridgeTools, type BridgeTool } from './mcp-bridge.ts'
import {
  atomicWriteFile,
  ensureRealDirectory,
  isPathContained,
  isProcessAlive,
  isValidSessionId,
  lstatBigIntOrMissing,
  lstatOrMissing,
  sameSessionName,
  sessionNameKey,
} from './util.ts'

export const MAX_TOOLS_SIDECAR_BYTES = 8 * 1024 * 1024
const LIVE_MARKER_RE = /^(.+)\.([1-9]\d*)\.([0-9a-f]{16})$/
const INSTANCE_ID_RE = /^[0-9a-f]{16}$/

/** Result of validating and statting one session's SQLite database and sidecars. */
export type ResolvedSessionDb =
  | { kind: 'ok'; dbPath: string; stamp: string }
  | { kind: 'missing' }
  | { kind: 'invalid' }

function isRealDirectory(path: string): boolean {
  try {
    const st = lstatOrMissing(path)
    return st !== undefined && !st.isSymbolicLink() && st.isDirectory()
  } catch {
    return false
  }
}

function resolveContainedDir(
  home: string,
  segments: readonly string[],
  checkHome = true,
):
  | { kind: 'ok'; rawDir: string; realDir: string }
  | { kind: 'missing' }
  | { kind: 'invalid' } {
  try {
    if (checkHome) {
      const homeStat = lstatOrMissing(home)
      if (homeStat === undefined) return { kind: 'missing' }
      if (homeStat.isSymbolicLink() || !homeStat.isDirectory()) {
        return { kind: 'invalid' }
      }
    }
    let cur = home
    for (const seg of segments) {
      cur = join(cur, seg)
      const st = lstatOrMissing(cur)
      if (st === undefined) return { kind: 'missing' }
      if (st.isSymbolicLink() || !st.isDirectory()) {
        return { kind: 'invalid' }
      }
    }
    const realDir = realpathSync(cur)
    if (!isPathContained(realpathSync(home), realDir)) {
      return { kind: 'invalid' }
    }
    return { kind: 'ok', rawDir: cur, realDir }
  } catch {
    return { kind: 'invalid' }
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
  const dir = resolveContainedDir(home, ['live'])
  if (dir.kind === 'missing') return false
  if (dir.kind === 'invalid') return true
  try {
    const entries = readdirSync(dir.realDir)
    const normSid = sessionNameKey(sessionId)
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
        const entryPath = join(dir.realDir, name)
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
        const normName = sessionNameKey(name)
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
  const dir = resolveContainedDir(home, ['live'])
  if (dir.kind !== 'ok') return
  try {
    const markerPath = join(
      dir.realDir,
      `${sessionId}.${process.pid}.${instanceId}`,
    )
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
  const dir = resolveContainedDir(home, ['live'])
  if (dir.kind !== 'ok') return
  try {
    for (const name of readdirSync(dir.realDir)) {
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
        const entryPath = join(dir.realDir, name)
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
    const dir = resolveContainedDir(home, ['agy', 'conversations'])
    if (dir.kind !== 'ok') return undefined
    const targetPath = join(dir.realDir, `${sessionId}.tools.json`)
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
  const dir = resolveContainedDir(home, ['agy', 'conversations'], false)
  if (dir.kind !== 'ok') return
  const convDir = dir.rawDir
  const cutoffMs = nowMs - maxAgeMs
  const preservedKeys =
    preserveIds !== undefined && preserveIds.size > 0
      ? new Set(Array.from(preserveIds, sessionNameKey))
      : undefined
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
    const sidKey = sessionNameKey(sessionId)
    seenDbIds.add(sidKey)
    if (preservedKeys?.has(sidKey)) continue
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
    const sidKey = sessionNameKey(sessionId)
    if (seenDbIds.has(sidKey)) continue
    if (preservedKeys?.has(sidKey)) continue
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
  const dir = resolveContainedDir(home, ['agy', 'conversations'], false)
  if (dir.kind !== 'ok') return { kind: dir.kind }
  try {
    const dbPath = join(dir.rawDir, `${sessionId}.db`)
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
