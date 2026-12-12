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
import {
  CLEAN_PLANNER_STOP_REASONS,
  SAFE_PLANNER_STOP_REASONS,
  STEP_STATUS,
  STEP_TYPE,
  STEPS_1529_COLUMNS,
  STOP_REASON,
  TRAJECTORY_DIGEST_RE,
  TRAJECTORY_DIGEST_VERSION,
  TrajectoryDigestHasher,
  canonicalArgumentsDigest,
  decodeErrorDetails,
  decodeErrorMessageParts,
  decodeExecutorMetadataLastStepIdx,
  decodeGenMetadataRefs,
  decodePlannerResponse,
  decodeStepMetadata,
  decodeUserInput,
  extractVerifiedToolStep,
  matchToolCallProof,
  unwrapStepPayload,
  verifyImageSequence,
  type ExpectedImageContent,
  type ExpectedToolCallProof,
  type StepDigestRow,
  type VerifiedImageEntry,
  type VerifiedToolStep,
} from './trajectory-proof.ts'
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

/** Segment-level SQLite observation state returned by `readSessionTurnData`. */
export type SegmentState =
  | 'no_new_steps'
  | 'error'
  | 'incomplete'
  | 'complete'
  | 'missing_tables'
  | 'truncated_or_undecodable'

/** Summary of the last inference-relevant step observed in a prompt segment. */
export interface SegmentStepSummary {
  readonly idx: number
  readonly stepType: number
  readonly status: number
  readonly stopReason?: number
}

/** Telemetry and optional hidden API error observed from one session DB read. */
export interface SessionTurnData {
  unchanged?: boolean
  stamp: string
  maxContextTokens?: number
  estimatedTokensUsed?: number
  hiddenError?: ClassifiedFailure
  segmentState?: SegmentState
  cursors?: SessionCursors
  hasNewSteps?: boolean
  reachedModel?: boolean
  lastSignificantStep?: SegmentStepSummary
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
const MALFORMED_ECHO_PREFIX_RE =
  /(?:(?:A response attempt was discarded because it |response )?contained an improperly formatted function call(?::\s*(?:Malformed function call:\s*)?|\s*$)|Malformed function call:\s*)/i

function sanitizeMalformedEcho(raw: string): {
  sanitized: string
  hasMalformedEcho: boolean
} {
  const match = MALFORMED_ECHO_PREFIX_RE.exec(raw)
  if (!match) return { sanitized: raw, hasMalformedEcho: false }
  return {
    sanitized: raw.slice(0, match.index),
    hasMalformedEcho: true,
  }
}

/** Specificity rank shared between settlement and SQLite step classification. */
export function failureSpecificityRank(kind: FailureKind | undefined): number {
  switch (kind) {
    case 'disposed':
      return 10
    case 'auth':
      return 9
    case 'permission_denied':
      return 8
    case 'quota':
      return 7
    case 'invalid_thinking_signature':
    case 'stale_session':
      return 6
    case 'context_window':
      return 5
    case 'invalid_image':
    case 'invalid_payload':
    case 'invalid_request':
    case 'model_not_found':
    case 'malformed_tool_call':
    case 'config_error':
      return 4
    case 'rate_limit':
    case 'server_unavailable':
    case 'transient_not_found':
      return 3
    case 'timeout':
      return 2
    case 'network_error':
    case 'stream_incomplete':
      return 1
    default:
      return 0
  }
}

function extractFailureFacts(input: FailureClassifyInput) {
  const numericCodes: number[] = []
  const statuses: string[] = []
  const reasons: string[] = []
  const snippets: string[] = []
  let hasMalformedEcho = false
  let retryDelay: { rawDelay: string; retryAfterSeconds: number } | undefined
  let quotaResetDelay:
    | { rawDelay: string; retryAfterSeconds: number }
    | undefined
  let resetTimestamp: string | undefined

  const addSnippet = (raw: string): void => {
    const { sanitized, hasMalformedEcho: echoed } = sanitizeMalformedEcho(raw)
    if (echoed) hasMalformedEcho = true
    if (sanitized.length > 0) {
      snippets.push(sanitized.slice(0, MAX_FAILURE_TEXT_CHARS))
    }
  }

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
      if (node.length > 0) addSnippet(node)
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
      } else if (
        k === 'status' &&
        typeof v === 'number' &&
        Number.isSafeInteger(v) &&
        v >= 100 &&
        v <= 599
      ) {
        numericCodes.push(v)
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
        addSnippet(v)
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
      addSnippet(input.payload)
    }
  } else if (input.source === 'rpc' && input.rpc !== undefined) {
    if (
      typeof input.rpc.code === 'number' &&
      Number.isSafeInteger(input.rpc.code)
    ) {
      numericCodes.push(input.rpc.code)
    }
    if (typeof input.rpc.message === 'string' && input.rpc.message.length > 0) {
      addSnippet(input.rpc.message)
    }
    visitData(input.rpc.data)
  } else if (typeof input.message === 'string' && input.message.length > 0) {
    addSnippet(input.message)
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
    hasMalformedEcho,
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
    facts.hasMalformedEcho ||
    reasons.some((r) => /^MALFORMED_FUNCTION_CALL$/i.test(r))
  ) {
    return {
      kind: 'malformed_tool_call',
      code: 'PROVIDER_ERROR',
      disposition: 'permanent',
      message: 'Antigravity model generated a malformed tool call',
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
  hasMalformedEcho = false,
): ClassifiedFailure | undefined {
  if (typeof payload !== 'string') return undefined
  if (payload.length === 0 && !hasMalformedEcho) return undefined
  const res =
    payload.length > 0
      ? classifyFailure({
          source: 'sqlite_step',
          payload,
          reachedModel,
        })
      : undefined
  if (
    hasMalformedEcho &&
    (res === undefined ||
      failureSpecificityRank(res.kind) <
        failureSpecificityRank('malformed_tool_call'))
  ) {
    return {
      kind: 'malformed_tool_call',
      code: 'PROVIDER_ERROR',
      disposition: 'permanent',
      message: 'Antigravity model generated a malformed tool call',
    }
  }
  return res
}

const DEFAULT_MAX_STEP_ROWS = 512
const DEFAULT_MAX_STEP_PAYLOAD_BYTES = 262_144
const MAX_PROOF_STEP_PAYLOAD_BYTES = 16 * 1024 * 1024
const MAX_SEGMENT_TOTAL_BYTES = 32 * 1024 * 1024

export {
  TRAJECTORY_DIGEST_VERSION,
  TRAJECTORY_DIGEST_RE,
  type ExpectedImageContent,
  type ExpectedToolCallProof,
  type VerifiedToolStep,
}

export interface TrajectoryTarget {
  readonly lastStepIdx: number
  readonly lastGenMetaIdx: number
  readonly lastExecMetaIdx: number
}

export interface TrajectoryDigestProof {
  readonly version: typeof TRAJECTORY_DIGEST_VERSION
  readonly target: TrajectoryTarget
  readonly stepCount: number
  readonly digest: string
}

export type TrajectoryVerifyResult =
  | { readonly ok: true; readonly proof: TrajectoryDigestProof }
  | { readonly ok: false; readonly reason: string }

export interface DurableTurnSegmentProof {
  readonly expectedInputTexts?: readonly string[]
  readonly expectedInputImages?: readonly ExpectedImageContent[]
  readonly expectedAnswerText?: string
  readonly requireNonEmptyAnswerText?: boolean
  readonly expectedToolCalls?: readonly ExpectedToolCallProof[]
}

export interface DurableTurnProofRequest extends DurableTurnSegmentProof {
  readonly afterStepIdx: number
  readonly endStepIdx: number
  readonly segments?: readonly DurableTurnSegmentProof[]
}

export type DurableProofResult =
  | {
      readonly ok: true
      readonly answerStepIdx: number
      readonly inputStepIdx?: number
    }
  | { readonly ok: false; readonly reason: string }

export interface ToolBatchProofRequest {
  readonly fromStepIdx: number
  readonly toStepIdx?: number
  readonly expectedCalls: readonly ExpectedToolCallProof[]
  readonly expectedLeadingInputTexts?: readonly string[]
  readonly expectedLeadingInputImages?: readonly ExpectedImageContent[]
}

export type ToolBatchProofResult =
  | {
      readonly ok: true
      readonly batchEndStepIdx: number
      readonly matchedSteps: readonly VerifiedToolStep[]
      readonly leadingInputStepIdx?: number
    }
  | { readonly ok: false; readonly reason: string }

function withReadSnapshot<T>(
  home: string,
  sessionId: string,
  onInvalidOrMissing: (kind: 'missing' | 'invalid') => T,
  onError: () => T,
  fn: (db: DatabaseSync, stamp: string, tables: Set<string>) => T,
): T {
  const resolved = resolveSessionDbPath(home, sessionId)
  if (resolved.kind !== 'ok') return onInvalidOrMissing(resolved.kind)
  let db: DatabaseSync | undefined
  let inTx = false
  try {
    db = new DatabaseSync(resolved.dbPath, { readOnly: true, timeout: 250 })
    db.exec('BEGIN')
    inTx = true
    return fn(db, resolved.stamp, presentTables(db))
  } catch {
    return onError()
  } finally {
    if (inTx && db !== undefined) {
      try {
        db.exec('ROLLBACK')
      } catch {}
    }
    db?.close()
  }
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

function stepsColumns(db: DatabaseSync): Set<string> {
  const rows = db.prepare('PRAGMA table_info(steps)').all() as Array<{
    name?: unknown
  }>
  const cols = new Set<string>()
  for (const row of rows) {
    if (typeof row.name === 'string') cols.add(row.name)
  }
  return cols
}

function has1529StepsColumns(cols: ReadonlySet<string>): boolean {
  return STEPS_1529_COLUMNS.every((c) => cols.has(c))
}

function asBytes(raw: unknown): Uint8Array | null {
  if (raw === null || raw === undefined) return null
  if (raw instanceof Uint8Array) return raw
  if (typeof raw === 'string') return Buffer.from(raw, 'utf8')
  return null
}

function asInt(raw: unknown): number | undefined {
  return typeof raw === 'number' && Number.isSafeInteger(raw) ? raw : undefined
}

function readCursorsInTx(
  db: DatabaseSync,
  tables: ReadonlySet<string>,
): SessionCursors | null {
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
}

function rowExistsAtIdx(
  db: DatabaseSync,
  table: 'steps' | 'gen_metadata' | 'executor_metadata',
  idx: number,
): boolean {
  if (idx < 0) return true
  const row = db
    .prepare(`SELECT 1 AS ok FROM ${table} WHERE idx = ? LIMIT 1`)
    .get(idx) as { ok?: unknown } | undefined
  return row?.ok === 1
}

function isTerminalAllowedInPrefix(status: number): boolean {
  return (
    status === STEP_STATUS.DONE ||
    status === STEP_STATUS.INVALID ||
    status === STEP_STATUS.CLEARED ||
    status === STEP_STATUS.CANCELED ||
    status === STEP_STATUS.ERROR ||
    status === STEP_STATUS.INTERRUPTED
  )
}

function computeDigestsInTx(
  db: DatabaseSync,
  tables: ReadonlySet<string>,
  targets: readonly TrajectoryTarget[],
  expectedDigests?: readonly (string | undefined)[],
  outHashers?: Map<number, TrajectoryDigestHasher>,
): TrajectoryVerifyResult[] {
  if (targets.length === 0) return []
  if (
    !tables.has('steps') ||
    !tables.has('gen_metadata') ||
    !tables.has('executor_metadata') ||
    !has1529StepsColumns(stepsColumns(db))
  ) {
    return targets.map(() => ({ ok: false, reason: 'missing_tables' }))
  }

  const results: TrajectoryVerifyResult[] = new Array(targets.length)
  const validIndices: number[] = []
  let maxStepIdx = -1
  let maxGenMetaIdx = -1
  let maxExecMetaIdx = -1

  for (let i = 0; i < targets.length; i++) {
    const t = targets[i]!
    const expected = expectedDigests?.[i]
    if (
      !Number.isSafeInteger(t.lastStepIdx) ||
      t.lastStepIdx < -1 ||
      !Number.isSafeInteger(t.lastGenMetaIdx) ||
      t.lastGenMetaIdx < -1 ||
      !Number.isSafeInteger(t.lastExecMetaIdx) ||
      t.lastExecMetaIdx < -1
    ) {
      results[i] = { ok: false, reason: 'invalid_cursors' }
      continue
    }
    if (expected !== undefined && !TRAJECTORY_DIGEST_RE.test(expected)) {
      results[i] = { ok: false, reason: 'incompatible_digest_version' }
      continue
    }
    if (
      !rowExistsAtIdx(db, 'steps', t.lastStepIdx) ||
      !rowExistsAtIdx(db, 'gen_metadata', t.lastGenMetaIdx) ||
      !rowExistsAtIdx(db, 'executor_metadata', t.lastExecMetaIdx)
    ) {
      results[i] = { ok: false, reason: 'cursor_not_found' }
      continue
    }
    validIndices.push(i)
    if (t.lastStepIdx > maxStepIdx) maxStepIdx = t.lastStepIdx
    if (t.lastGenMetaIdx > maxGenMetaIdx) maxGenMetaIdx = t.lastGenMetaIdx
    if (t.lastExecMetaIdx > maxExecMetaIdx) maxExecMetaIdx = t.lastExecMetaIdx
  }

  if (validIndices.length === 0) return results

  const seenStepIndices = new Set<number>()
  const snapshotsByStepIdx = new Map<
    number,
    { digest: string; stepCount: number }
  >()
  const wantedStepBounds = new Set(
    validIndices.map((i) => targets[i]!.lastStepIdx),
  )
  const hasher = new TrajectoryDigestHasher()
  if (wantedStepBounds.has(-1)) {
    snapshotsByStepIdx.set(-1, {
      digest: hasher.snapshotDigest(),
      stepCount: 0,
    })
    if (outHashers !== undefined) {
      outHashers.set(-1, hasher.clone())
    }
  }

  const badReasonByTarget = new Map<number, string>()
  let prevStepIdx = -1

  if (maxStepIdx >= 0) {
    const stmt = db.prepare(
      'SELECT idx, step_type, status, has_subtrajectory, metadata, error_details, task_details, step_payload FROM steps WHERE idx <= ? ORDER BY idx ASC',
    )
    for (const rawRow of stmt.iterate(maxStepIdx) as Iterable<
      Record<string, unknown>
    >) {
      const idx = asInt(rawRow.idx)
      const stepType = asInt(rawRow.step_type)
      const status = asInt(rawRow.status)
      const hasSub = asInt(rawRow.has_subtrajectory)
      if (
        idx === undefined ||
        idx < 0 ||
        idx <= prevStepIdx ||
        stepType === undefined ||
        status === undefined ||
        hasSub === undefined
      ) {
        const failFrom = prevStepIdx + 1
        for (const ti of validIndices) {
          if (targets[ti]!.lastStepIdx >= failFrom && !badReasonByTarget.has(ti)) {
            badReasonByTarget.set(ti, 'corrupt_step_row')
          }
        }
        break
      }
      prevStepIdx = idx

      const row: StepDigestRow = {
        idx,
        step_type: stepType,
        status,
        has_subtrajectory: hasSub,
        metadata: rawRow.metadata,
        error_details: rawRow.error_details,
        task_details: rawRow.task_details,
        step_payload: rawRow.step_payload,
      }
      hasher.update(row)
      seenStepIndices.add(idx)

      if (!isTerminalAllowedInPrefix(status)) {
        for (const ti of validIndices) {
          if (idx <= targets[ti]!.lastStepIdx && !badReasonByTarget.has(ti)) {
            badReasonByTarget.set(ti, 'non_terminal_step_in_prefix')
          }
        }
      }
      if (wantedStepBounds.has(idx)) {
        if (status !== STEP_STATUS.DONE) {
          for (const ti of validIndices) {
            if (targets[ti]!.lastStepIdx === idx && !badReasonByTarget.has(ti)) {
              badReasonByTarget.set(ti, 'boundary_step_not_done')
            }
          }
        }
        snapshotsByStepIdx.set(idx, {
          digest: hasher.snapshotDigest(),
          stepCount: hasher.stepCount,
        })
        if (outHashers !== undefined) {
          outHashers.set(idx, hasher.clone())
        }
      }
    }
  }

  // Validate gen_metadata references (idx <= maxGenMetaIdx).
  if (maxGenMetaIdx >= 0) {
    const genStmt = db.prepare(
      'SELECT idx, data FROM gen_metadata WHERE idx <= ? ORDER BY idx ASC',
    )
    let prevGenIdx = -1
    for (const row of genStmt.iterate(maxGenMetaIdx) as Iterable<{
      idx?: unknown
      data?: unknown
    }>) {
      const idx = asInt(row.idx)
      if (idx === undefined || idx < 0 || idx <= prevGenIdx) {
        for (const ti of validIndices) {
          if (targets[ti]!.lastGenMetaIdx > prevGenIdx && !badReasonByTarget.has(ti)) {
            badReasonByTarget.set(ti, 'corrupt_gen_metadata')
          }
        }
        break
      }
      prevGenIdx = idx
      const bytes = asBytes(row.data)
      if (bytes !== null && bytes.byteLength > 0) {
        const refs = decodeGenMetadataRefs(bytes)
        if (refs === null) {
          for (const ti of validIndices) {
            if (idx <= targets[ti]!.lastGenMetaIdx && !badReasonByTarget.has(ti)) {
              badReasonByTarget.set(ti, 'undecodable_gen_metadata')
            }
          }
          continue
        }
        for (const ti of validIndices) {
          if (idx > targets[ti]!.lastGenMetaIdx || badReasonByTarget.has(ti)) {
            continue
          }
          const maxAllowed = targets[ti]!.lastStepIdx
          for (const stepRef of refs.stepIndices) {
            if (stepRef > maxAllowed || !seenStepIndices.has(stepRef)) {
              badReasonByTarget.set(ti, 'dangling_gen_step_reference')
              break
            }
          }
          if (
            !badReasonByTarget.has(ti) &&
            refs.startStepIndex !== undefined &&
            (refs.startStepIndex > maxAllowed ||
              !seenStepIndices.has(refs.startStepIndex))
          ) {
            badReasonByTarget.set(ti, 'dangling_gen_start_reference')
          }
          if (!badReasonByTarget.has(ti)) {
            for (const stepRef of refs.stepsCoveredByCheckpoint) {
              if (stepRef > maxAllowed || !seenStepIndices.has(stepRef)) {
                badReasonByTarget.set(ti, 'dangling_gen_checkpoint_reference')
                break
              }
            }
          }
        }
      }
    }
  }

  // Validate executor_metadata references (idx <= maxExecMetaIdx).
  if (maxExecMetaIdx >= 0) {
    const execStmt = db.prepare(
      'SELECT idx, data FROM executor_metadata WHERE idx <= ? ORDER BY idx ASC',
    )
    let prevExecIdx = -1
    for (const row of execStmt.iterate(maxExecMetaIdx) as Iterable<{
      idx?: unknown
      data?: unknown
    }>) {
      const idx = asInt(row.idx)
      if (idx === undefined || idx < 0 || idx <= prevExecIdx) {
        for (const ti of validIndices) {
          if (targets[ti]!.lastExecMetaIdx > prevExecIdx && !badReasonByTarget.has(ti)) {
            badReasonByTarget.set(ti, 'corrupt_executor_metadata')
          }
        }
        break
      }
      prevExecIdx = idx
      const bytes = asBytes(row.data)
      if (bytes !== null && bytes.byteLength > 0) {
        const lastStepRef = decodeExecutorMetadataLastStepIdx(bytes)
        if (lastStepRef === null) {
          for (const ti of validIndices) {
            if (
              idx <= targets[ti]!.lastExecMetaIdx &&
              !badReasonByTarget.has(ti)
            ) {
              badReasonByTarget.set(ti, 'undecodable_executor_metadata')
            }
          }
          continue
        }
        for (const ti of validIndices) {
          if (idx > targets[ti]!.lastExecMetaIdx || badReasonByTarget.has(ti)) {
            continue
          }
          if (
            lastStepRef !== undefined &&
            lastStepRef >= 0 &&
            (lastStepRef > targets[ti]!.lastStepIdx ||
              !seenStepIndices.has(lastStepRef))
          ) {
            badReasonByTarget.set(ti, 'dangling_executor_step_reference')
          }
        }
      }
    }
  }

  for (const ti of validIndices) {
    const target = targets[ti]!
    const bad = badReasonByTarget.get(ti)
    if (bad !== undefined) {
      results[ti] = { ok: false, reason: bad }
      continue
    }
    const snap = snapshotsByStepIdx.get(target.lastStepIdx)
    if (snap === undefined) {
      results[ti] = { ok: false, reason: 'cursor_not_found' }
      continue
    }
    const expected = expectedDigests?.[ti]
    if (expected !== undefined && expected !== snap.digest) {
      results[ti] = { ok: false, reason: 'digest_mismatch' }
      continue
    }
    results[ti] = {
      ok: true,
      proof: {
        version: TRAJECTORY_DIGEST_VERSION,
        target,
        stepCount: snap.stepCount,
        digest: snap.digest,
      },
    }
  }
  return results
}

/**
 * Compute and verify cumulative length-delimited SHA-256 trajectory digests
 * and metadata reference integrity for one or more candidate boundaries on the
 * same session DB in a single ordered read snapshot.
 */
export function computeSessionTrajectoryDigests(
  home: string,
  sessionId: string,
  targets: readonly TrajectoryTarget[],
  expectedDigests?: readonly (string | undefined)[],
): TrajectoryVerifyResult[] {
  if (targets.length === 0) return []
  return withReadSnapshot(
    home,
    sessionId,
    () => targets.map(() => ({ ok: false, reason: 'invalid_or_missing_db' })),
    () => targets.map(() => ({ ok: false, reason: 'sqlite_error' })),
    (db, _stamp, tables) => computeDigestsInTx(db, tables, targets, expectedDigests),
  )
}

export interface TrajectoryIncrementalState {
  readonly cursors: TrajectoryTarget
  readonly hasher: TrajectoryDigestHasher
  readonly digest: string
}

export type TrajectoryIncrementalResult =
  | {
      readonly ok: true
      readonly proof: TrajectoryDigestProof
      readonly state: TrajectoryIncrementalState
    }
  | { readonly ok: false; readonly reason: string }

/**
 * Incrementally compute and verify a trajectory digest from a previously
 * confirmed immutable `base` boundary on the same controlled live session,
 * falling back to full computation when `base` is absent or inapplicable.
 */
export function computeSessionTrajectoryDigestIncremental(
  home: string,
  sessionId: string,
  target: TrajectoryTarget,
  base?: TrajectoryIncrementalState,
): TrajectoryIncrementalResult {
  if (
    base === undefined ||
    target.lastStepIdx < base.cursors.lastStepIdx ||
    target.lastGenMetaIdx < base.cursors.lastGenMetaIdx ||
    target.lastExecMetaIdx < base.cursors.lastExecMetaIdx
  ) {
    return withReadSnapshot<TrajectoryIncrementalResult>(
      home,
      sessionId,
      () => ({ ok: false, reason: 'invalid_or_missing_db' }),
      () => ({ ok: false, reason: 'sqlite_error' }),
      (db, _stamp, tables) => {
        const outHashers = new Map<number, TrajectoryDigestHasher>()
        const res = computeDigestsInTx(db, tables, [target], undefined, outHashers)[0]!
        if (!res.ok) return res
        const hasher = outHashers.get(target.lastStepIdx)
        if (hasher === undefined) return { ok: false, reason: 'cursor_not_found' }
        return {
          ok: true,
          proof: res.proof,
          state: { cursors: target, hasher, digest: res.proof.digest },
        }
      },
    )
  }

  return withReadSnapshot<TrajectoryIncrementalResult>(
    home,
    sessionId,
    () => ({ ok: false, reason: 'invalid_or_missing_db' }),
    () => ({ ok: false, reason: 'sqlite_error' }),
    (db, _stamp, tables) => {
      if (
        !tables.has('steps') ||
        !tables.has('gen_metadata') ||
        !tables.has('executor_metadata') ||
        !has1529StepsColumns(stepsColumns(db))
      ) {
        return { ok: false, reason: 'missing_tables' }
      }
      if (
        !Number.isSafeInteger(target.lastStepIdx) ||
        target.lastStepIdx < -1 ||
        !Number.isSafeInteger(target.lastGenMetaIdx) ||
        target.lastGenMetaIdx < -1 ||
        !Number.isSafeInteger(target.lastExecMetaIdx) ||
        target.lastExecMetaIdx < -1
      ) {
        return { ok: false, reason: 'invalid_cursors' }
      }
      if (
        !rowExistsAtIdx(db, 'steps', base.cursors.lastStepIdx) ||
        !rowExistsAtIdx(db, 'gen_metadata', base.cursors.lastGenMetaIdx) ||
        !rowExistsAtIdx(db, 'executor_metadata', base.cursors.lastExecMetaIdx) ||
        !rowExistsAtIdx(db, 'steps', target.lastStepIdx) ||
        !rowExistsAtIdx(db, 'gen_metadata', target.lastGenMetaIdx) ||
        !rowExistsAtIdx(db, 'executor_metadata', target.lastExecMetaIdx)
      ) {
        return { ok: false, reason: 'cursor_not_found' }
      }

      const hasher = base.hasher.clone()
      const seenStepIndices = new Set<number>()
      let prevStepIdx = base.cursors.lastStepIdx
      let boundaryStatus: number | undefined =
        target.lastStepIdx === base.cursors.lastStepIdx ? STEP_STATUS.DONE : undefined

      if (target.lastStepIdx > base.cursors.lastStepIdx) {
        const stmt = db.prepare(
          'SELECT idx, step_type, status, has_subtrajectory, metadata, error_details, task_details, step_payload FROM steps WHERE idx > ? AND idx <= ? ORDER BY idx ASC',
        )
        for (const rawRow of stmt.iterate(
          base.cursors.lastStepIdx,
          target.lastStepIdx,
        ) as Iterable<Record<string, unknown>>) {
          const idx = asInt(rawRow.idx)
          const stepType = asInt(rawRow.step_type)
          const status = asInt(rawRow.status)
          const hasSub = asInt(rawRow.has_subtrajectory)
          if (
            idx === undefined ||
            idx < 0 ||
            idx <= prevStepIdx ||
            stepType === undefined ||
            status === undefined ||
            hasSub === undefined
          ) {
            return { ok: false, reason: 'corrupt_step_row' }
          }
          prevStepIdx = idx
          hasher.update({
            idx,
            step_type: stepType,
            status,
            has_subtrajectory: hasSub,
            metadata: rawRow.metadata,
            error_details: rawRow.error_details,
            task_details: rawRow.task_details,
            step_payload: rawRow.step_payload,
          })
          seenStepIndices.add(idx)
          if (!isTerminalAllowedInPrefix(status)) {
            return { ok: false, reason: 'non_terminal_step_in_prefix' }
          }
          if (idx === target.lastStepIdx) {
            boundaryStatus = status
          }
        }
      }

      if (prevStepIdx !== target.lastStepIdx) {
        return { ok: false, reason: 'cursor_not_found' }
      }
      if (target.lastStepIdx >= 0 && boundaryStatus !== STEP_STATUS.DONE) {
        return { ok: false, reason: 'boundary_step_not_done' }
      }

      const isStepPresent = (stepRef: number): boolean => {
        if (stepRef < 0 || stepRef > target.lastStepIdx) return false
        if (stepRef > base.cursors.lastStepIdx) {
          return seenStepIndices.has(stepRef)
        }
        return rowExistsAtIdx(db, 'steps', stepRef)
      }

      if (target.lastGenMetaIdx > base.cursors.lastGenMetaIdx) {
        const genStmt = db.prepare(
          'SELECT idx, data FROM gen_metadata WHERE idx > ? AND idx <= ? ORDER BY idx ASC',
        )
        let prevGenIdx = base.cursors.lastGenMetaIdx
        for (const row of genStmt.iterate(
          base.cursors.lastGenMetaIdx,
          target.lastGenMetaIdx,
        ) as Iterable<{ idx?: unknown; data?: unknown }>) {
          const idx = asInt(row.idx)
          if (idx === undefined || idx < 0 || idx <= prevGenIdx) {
            return { ok: false, reason: 'corrupt_gen_metadata' }
          }
          prevGenIdx = idx
          const bytes = asBytes(row.data)
          if (bytes !== null && bytes.byteLength > 0) {
            const refs = decodeGenMetadataRefs(bytes)
            if (refs === null) return { ok: false, reason: 'undecodable_gen_metadata' }
            for (const stepRef of refs.stepIndices) {
              if (!isStepPresent(stepRef)) {
                return { ok: false, reason: 'dangling_gen_step_reference' }
              }
            }
            if (
              refs.startStepIndex !== undefined &&
              !isStepPresent(refs.startStepIndex)
            ) {
              return { ok: false, reason: 'dangling_gen_start_reference' }
            }
            for (const stepRef of refs.stepsCoveredByCheckpoint) {
              if (!isStepPresent(stepRef)) {
                return { ok: false, reason: 'dangling_gen_checkpoint_reference' }
              }
            }
          }
        }
      }

      if (target.lastExecMetaIdx > base.cursors.lastExecMetaIdx) {
        const execStmt = db.prepare(
          'SELECT idx, data FROM executor_metadata WHERE idx > ? AND idx <= ? ORDER BY idx ASC',
        )
        let prevExecIdx = base.cursors.lastExecMetaIdx
        for (const row of execStmt.iterate(
          base.cursors.lastExecMetaIdx,
          target.lastExecMetaIdx,
        ) as Iterable<{ idx?: unknown; data?: unknown }>) {
          const idx = asInt(row.idx)
          if (idx === undefined || idx < 0 || idx <= prevExecIdx) {
            return { ok: false, reason: 'corrupt_executor_metadata' }
          }
          prevExecIdx = idx
          const bytes = asBytes(row.data)
          if (bytes !== null && bytes.byteLength > 0) {
            const lastStepRef = decodeExecutorMetadataLastStepIdx(bytes)
            if (lastStepRef === null) {
              return { ok: false, reason: 'undecodable_executor_metadata' }
            }
            if (
              lastStepRef !== undefined &&
              lastStepRef >= 0 &&
              !isStepPresent(lastStepRef)
            ) {
              return { ok: false, reason: 'dangling_executor_step_reference' }
            }
          }
        }
      }

      const finalDigest = hasher.snapshotDigest()
      const proof: TrajectoryDigestProof = {
        version: TRAJECTORY_DIGEST_VERSION,
        target,
        stepCount: hasher.stepCount,
        digest: finalDigest,
      }
      return {
        ok: true,
        proof,
        state: {
          cursors: target,
          hasher,
          digest: finalDigest,
        },
      }
    },
  )
}

interface StreamedStepRow {
  readonly idx: number
  readonly stepType: number
  readonly status: number
  readonly metadataBytes: Uint8Array | null
  readonly errorDetailsBytes: Uint8Array | null
  readonly payloadBytes: Uint8Array
}

function forEachBoundedSegmentStep(
  db: DatabaseSync,
  fromIdxInclusive: number,
  toIdxInclusive: number | undefined,
  visit: (row: StreamedStepRow) => boolean | void,
): { ok: true } | { ok: false; reason: 'truncated_or_undecodable' } {
  const sql =
    toIdxInclusive !== undefined
      ? 'SELECT idx, step_type, status, length(CAST(metadata AS BLOB)) AS meta_len, substr(CAST(metadata AS BLOB), 1, ?) AS metadata, length(CAST(error_details AS BLOB)) AS err_len, substr(CAST(error_details AS BLOB), 1, ?) AS error_details, length(CAST(step_payload AS BLOB)) AS payload_len, substr(CAST(step_payload AS BLOB), 1, ?) AS step_payload FROM steps WHERE idx >= ? AND idx <= ? ORDER BY idx ASC LIMIT ?'
      : 'SELECT idx, step_type, status, length(CAST(metadata AS BLOB)) AS meta_len, substr(CAST(metadata AS BLOB), 1, ?) AS metadata, length(CAST(error_details AS BLOB)) AS err_len, substr(CAST(error_details AS BLOB), 1, ?) AS error_details, length(CAST(step_payload AS BLOB)) AS payload_len, substr(CAST(step_payload AS BLOB), 1, ?) AS step_payload FROM steps WHERE idx >= ? ORDER BY idx ASC LIMIT ?'
  const stmt = db.prepare(sql)
  const iter = (
    toIdxInclusive !== undefined
      ? stmt.iterate(
          MAX_PROOF_STEP_PAYLOAD_BYTES,
          MAX_PROOF_STEP_PAYLOAD_BYTES,
          MAX_PROOF_STEP_PAYLOAD_BYTES,
          fromIdxInclusive,
          toIdxInclusive,
          DEFAULT_MAX_STEP_ROWS + 1,
        )
      : stmt.iterate(
          MAX_PROOF_STEP_PAYLOAD_BYTES,
          MAX_PROOF_STEP_PAYLOAD_BYTES,
          MAX_PROOF_STEP_PAYLOAD_BYTES,
          fromIdxInclusive,
          DEFAULT_MAX_STEP_ROWS + 1,
        )
  ) as Iterable<Record<string, unknown>>

  let rowCount = 0
  let totalBytes = 0
  for (const r of iter) {
    rowCount++
    if (rowCount > DEFAULT_MAX_STEP_ROWS) {
      return { ok: false, reason: 'truncated_or_undecodable' }
    }
    const idx = asInt(r.idx)
    const stepType = asInt(r.step_type)
    const status = asInt(r.status)
    const metaLen = asInt(r.meta_len) ?? 0
    const errLen = asInt(r.err_len) ?? 0
    const payloadLen = asInt(r.payload_len) ?? 0
    if (
      idx === undefined ||
      stepType === undefined ||
      status === undefined ||
      metaLen > MAX_PROOF_STEP_PAYLOAD_BYTES ||
      errLen > MAX_PROOF_STEP_PAYLOAD_BYTES ||
      payloadLen > MAX_PROOF_STEP_PAYLOAD_BYTES
    ) {
      return { ok: false, reason: 'truncated_or_undecodable' }
    }
    totalBytes += metaLen + errLen + payloadLen
    if (totalBytes > MAX_SEGMENT_TOTAL_BYTES) {
      return { ok: false, reason: 'truncated_or_undecodable' }
    }
    const keepGoing = visit({
      idx,
      stepType,
      status,
      metadataBytes: asBytes(r.metadata),
      errorDetailsBytes: asBytes(r.error_details),
      payloadBytes: asBytes(r.step_payload) ?? EMPTY_BYTES,
    })
    if (keepGoing === false) break
  }
  return { ok: true }
}

function resolveConsistentExecutionId(
  colMetaBytes: Uint8Array | null,
  outerMetaBytes?: Uint8Array,
): { ok: true; executionId?: string } | { ok: false } {
  const colMeta =
    colMetaBytes && colMetaBytes.byteLength > 0
      ? decodeStepMetadata(colMetaBytes)
      : undefined
  if (colMeta === null) return { ok: false }
  const outerMeta =
    outerMetaBytes && outerMetaBytes.byteLength > 0
      ? decodeStepMetadata(outerMetaBytes)
      : undefined
  if (outerMeta === null) return { ok: false }
  if (
    colMeta?.executionId !== undefined &&
    outerMeta?.executionId !== undefined &&
    colMeta.executionId !== outerMeta.executionId
  ) {
    return { ok: false }
  }
  return { ok: true, executionId: colMeta?.executionId ?? outerMeta?.executionId }
}

function decodeValidatedUserInput(
  row: StreamedStepRow,
  allowMixedMedia = false,
):
  | {
      ok: true
      idx: number
      texts: readonly string[]
      images: readonly VerifiedImageEntry[]
    }
  | { ok: false; reason: string } {
  if (row.status !== STEP_STATUS.DONE) {
    return { ok: false, reason: 'user_input_not_done' }
  }
  if (row.errorDetailsBytes && row.errorDetailsBytes.byteLength > 0) {
    const err = decodeErrorDetails(row.errorDetailsBytes)
    if (err === null || !err.isBenign) {
      return { ok: false, reason: 'user_input_has_error_details' }
    }
  }
  const unwrapped = unwrapStepPayload(row.stepType, row.payloadBytes, row.status)
  if (unwrapped === null) {
    return { ok: false, reason: 'undecodable_user_input' }
  }
  if (unwrapped.outerErrorBytes && unwrapped.outerErrorBytes.byteLength > 0) {
    const err = decodeErrorDetails(unwrapped.outerErrorBytes)
    if (err === null || !err.isBenign) {
      return { ok: false, reason: 'user_input_has_error_details' }
    }
  }
  const execRes = resolveConsistentExecutionId(
    row.metadataBytes,
    unwrapped.outerMetadataBytes,
  )
  if (!execRes.ok) {
    return { ok: false, reason: 'contradictory_step_metadata' }
  }
  const ui = decodeUserInput(unwrapped.innerBytes)
  if (ui === null) {
    return { ok: false, reason: 'undecodable_user_input' }
  }
  if (!allowMixedMedia && ui.texts.length > 0 && ui.images.length > 0) {
    return { ok: false, reason: 'ambiguous_mixed_input_order' }
  }
  return { ok: true, idx: row.idx, texts: ui.texts, images: ui.images }
}

function decodeValidatedPlannerStep(row: StreamedStepRow) {
  if (
    row.errorDetailsBytes !== null &&
    row.errorDetailsBytes.byteLength > 0
  ) {
    const err = decodeErrorDetails(row.errorDetailsBytes)
    if (err === null || !err.isBenign) {
      return { ok: false as const, reason: 'planner_has_error_details' }
    }
  }
  const unwrapped = unwrapStepPayload(
    row.stepType,
    row.payloadBytes,
    row.status,
  )
  if (unwrapped === null) {
    return { ok: false as const, reason: 'undecodable_planner_response' }
  }
  if (
    unwrapped.outerErrorBytes &&
    unwrapped.outerErrorBytes.byteLength > 0
  ) {
    const err = decodeErrorDetails(unwrapped.outerErrorBytes)
    if (err === null || !err.isBenign) {
      return { ok: false as const, reason: 'planner_has_error_details' }
    }
  }
  const execRes = resolveConsistentExecutionId(
    row.metadataBytes,
    unwrapped.outerMetadataBytes,
  )
  if (!execRes.ok) {
    return { ok: false as const, reason: 'contradictory_step_metadata' }
  }
  const pr = decodePlannerResponse(unwrapped.innerBytes)
  if (pr === null) {
    return { ok: false as const, reason: 'undecodable_planner_response' }
  }
  return { ok: true as const, executionId: execRes.executionId, pr }
}

function matchesExpectedUserInput(
  ui: { readonly texts: readonly string[]; readonly images: readonly VerifiedImageEntry[] },
  expectedTexts: readonly string[] | undefined,
  expectedImages: readonly ExpectedImageContent[] | undefined,
): boolean {
  if (expectedTexts !== undefined) {
    if (
      ui.texts.length !== expectedTexts.length ||
      !ui.texts.every((t, idx) => t === expectedTexts[idx])
    ) {
      return false
    }
  } else if (ui.texts.length > 0) {
    return false
  }
  if (expectedImages !== undefined) {
    if (!verifyImageSequence(ui.images, expectedImages)) {
      return false
    }
  } else if (ui.images.length > 0) {
    return false
  }
  return true
}

function isToolCallPlannerStep(
  stopReason: number | undefined,
  toolCallsCount: number,
): boolean {
  return (
    stopReason === STOP_REASON.FUNCTION_CALL ||
    (stopReason === STOP_REASON.STOP_PATTERN && toolCallsCount > 0)
  )
}

function reconcilePendingPlannerCalls(
  pendingCalls: readonly { id?: string; name?: string; argumentsJson?: string }[],
  completedTools: readonly VerifiedToolStep[],
): boolean {
  if (pendingCalls.length !== completedTools.length) return false
  for (let i = 0; i < pendingCalls.length; i++) {
    const tc = pendingCalls[i]!
    const actual = completedTools[i]!
    if (!tc.id || !tc.name) return false
    if (
      actual.requiresPrecedingPlanner &&
      (tc.argumentsJson === undefined) !== (actual.argumentsJson === undefined)
    ) {
      return false
    }
    if (
      !matchToolCallProof(actual, {
        name: tc.name,
        agyToolCallId: tc.id,
        ...(tc.argumentsJson !== undefined
          ? { argumentsJson: tc.argumentsJson }
          : {}),
      })
    ) {
      return false
    }
  }
  return true
}

export interface ControlledTurnEvidenceRequest {
  readonly afterStepIdx: number
  readonly endStepIdx: number
  readonly expectInput: boolean
  readonly expectedInputText?: string
  readonly expectedInputImages?: readonly ExpectedImageContent[]
  readonly continuePromptText?: string
  readonly continuations: number
  readonly expectedAnswerText: string
}

/**
 * Verify §3 durable evidence for a completed controlled RPC turn in
 * `steps (afterStepIdx .. endStepIdx]`. Unlike §2 `verifyDurableTurnProof`, this
 * supports real `agy 1.5.29` mixed text+image `USER_INPUT`, `max_tokens`
 * continuations, and post-delivery remainder windows without synthetic rules.
 */
export function verifyControlledTurnEvidence(
  home: string,
  sessionId: string,
  request: ControlledTurnEvidenceRequest,
): DurableProofResult {
  if (
    !Number.isSafeInteger(request.afterStepIdx) ||
    request.afterStepIdx < -1 ||
    !Number.isSafeInteger(request.endStepIdx) ||
    request.endStepIdx <= request.afterStepIdx ||
    !Number.isSafeInteger(request.continuations) ||
    request.continuations < 0
  ) {
    return { ok: false, reason: 'invalid_range' }
  }
  if (request.continuations > 0 && request.continuePromptText === undefined) {
    return { ok: false, reason: 'missing_or_mismatched_input' }
  }
  return withReadSnapshot<DurableProofResult>(
    home,
    sessionId,
    () => ({ ok: false, reason: 'invalid_or_missing_db' }),
    () => ({ ok: false, reason: 'sqlite_error' }),
    (db, _stamp, tables) => {
      if (!tables.has('steps') || !has1529StepsColumns(stepsColumns(db))) {
        return { ok: false, reason: 'missing_tables' }
      }
      if (!rowExistsAtIdx(db, 'steps', request.endStepIdx)) {
        return { ok: false, reason: 'cursor_not_found' }
      }
      const state: {
        phase: 'await_input' | 'await_planner' | 'done'
        isInitialSegment: boolean
        continuationsSeen: number
        inputStepIdx: number | undefined
        lastAnswerStepIdx: number | undefined
      } = {
        phase: request.expectInput ? 'await_input' : 'await_planner',
        isInitialSegment: true,
        continuationsSeen: 0,
        inputStepIdx: undefined,
        lastAnswerStepIdx: undefined,
      }
      const answerChunks: string[] = []
      let unrecoveredError:
        | { executionId?: string; sawInputAfter: boolean }
        | undefined
      let earlyFailure: DurableProofResult | undefined

      const scan = forEachBoundedSegmentStep(
        db,
        request.afterStepIdx + 1,
        request.endStepIdx,
        (row) => {
          if (!isTerminalAllowedInPrefix(row.status)) {
            earlyFailure = { ok: false, reason: 'non_terminal_step' }
            return false
          }
          if (state.phase === 'done') {
            earlyFailure = { ok: false, reason: 'trailing_step_after_answer' }
            return false
          }
          if (row.stepType === STEP_TYPE.ERROR_MESSAGE) {
            if (state.phase === 'await_input') {
              earlyFailure = { ok: false, reason: 'reordered_or_extra_step' }
              return false
            }
            const unwrapped =
              row.payloadBytes.byteLength > 0
                ? unwrapStepPayload(row.stepType, row.payloadBytes, row.status)
                : null
            const execRes = resolveConsistentExecutionId(
              row.metadataBytes,
              unwrapped?.outerMetadataBytes,
            )
            if (!execRes.ok) {
              earlyFailure = { ok: false, reason: 'contradictory_step_metadata' }
              return false
            }
            unrecoveredError = {
              executionId: execRes.executionId,
              sawInputAfter: false,
            }
            return true
          }
          if (row.stepType === STEP_TYPE.USER_INPUT) {
            if (state.phase !== 'await_input') {
              earlyFailure = {
                ok: false,
                reason:
                  !request.expectInput &&
                  state.isInitialSegment &&
                  state.continuationsSeen === 0
                    ? 'unexpected_user_input'
                    : 'reordered_or_extra_step',
              }
              return false
            }
            const uiRes = decodeValidatedUserInput(row, true)
            if (!uiRes.ok) {
              earlyFailure = { ok: false, reason: uiRes.reason }
              return false
            }
            if (unrecoveredError !== undefined) {
              unrecoveredError.sawInputAfter = true
            }
            if (request.expectInput && state.inputStepIdx === undefined) {
              const expectedText = request.expectedInputText ?? ''
              const expectedImages = request.expectedInputImages ?? []
              if (
                uiRes.texts.join('') !== expectedText ||
                !verifyImageSequence(uiRes.images, expectedImages)
              ) {
                earlyFailure = { ok: false, reason: 'missing_or_mismatched_input' }
                return false
              }
              state.inputStepIdx = uiRes.idx
            } else {
              if (
                uiRes.texts.join('') !== request.continuePromptText ||
                uiRes.images.length > 0
              ) {
                earlyFailure = { ok: false, reason: 'missing_or_mismatched_input' }
                return false
              }
              state.continuationsSeen++
            }
            state.phase = 'await_planner'
            return true
          }
          if (
            row.stepType === STEP_TYPE.GENERIC ||
            row.stepType === STEP_TYPE.MCP_TOOL
          ) {
            earlyFailure = { ok: false, reason: 'unexpected_tool_calls' }
            return false
          }
          if (row.stepType === STEP_TYPE.PLANNER_RESPONSE) {
            if (state.phase !== 'await_planner') {
              earlyFailure = { ok: false, reason: 'reordered_or_extra_step' }
              return false
            }
            if (row.status !== STEP_STATUS.DONE) {
              earlyFailure = { ok: false, reason: 'planner_not_done' }
              return false
            }
            const decoded = decodeValidatedPlannerStep(row)
            if (!decoded.ok) {
              earlyFailure = { ok: false, reason: decoded.reason }
              return false
            }
            const { executionId, pr } = decoded
            if (pr.stopReason === undefined) {
              earlyFailure = { ok: false, reason: 'unsafe_planner_stop_reason' }
              return false
            }
            if (pr.toolCalls.length > 0 || pr.nestedToolCalls.length > 0) {
              earlyFailure = { ok: false, reason: 'unexpected_tool_calls' }
              return false
            }
            if (
              unrecoveredError !== undefined &&
              !unrecoveredError.sawInputAfter &&
              unrecoveredError.executionId === executionId
            ) {
              unrecoveredError = undefined
            }
            const answerText =
              pr.modifiedResponse ??
              pr.response ??
              (pr.nestedOutputs.length > 0 ? pr.nestedOutputs.join('') : '')
            state.isInitialSegment = false
            if (state.continuationsSeen < request.continuations) {
              if (pr.stopReason !== STOP_REASON.MAX_TOKENS) {
                earlyFailure = {
                  ok: false,
                  reason: CLEAN_PLANNER_STOP_REASONS.has(pr.stopReason)
                    ? 'reordered_or_extra_step'
                    : 'unsafe_planner_stop_reason',
                }
                return false
              }
              answerChunks.push(answerText)
              state.phase = 'await_input'
              return true
            }
            if (
              pr.stopReason !== STOP_REASON.STOP_PATTERN &&
              pr.stopReason !== STOP_REASON.CONTENT_FILTER
            ) {
              earlyFailure = { ok: false, reason: 'unsafe_planner_stop_reason' }
              return false
            }
            answerChunks.push(answerText)
            state.lastAnswerStepIdx = row.idx
            state.phase = 'done'
            return true
          }
          earlyFailure = { ok: false, reason: 'unexpected_step_type' }
          return false
        },
      )
      if (!scan.ok) return { ok: false, reason: scan.reason }
      if (earlyFailure !== undefined) return earlyFailure
      if (unrecoveredError !== undefined) {
        return { ok: false, reason: 'unrecovered_step_error' }
      }
      if (state.phase !== 'done' || state.lastAnswerStepIdx === undefined) {
        if (
          state.phase === 'await_input' &&
          ((request.expectInput && state.inputStepIdx === undefined) ||
            state.continuationsSeen < request.continuations)
        ) {
          return { ok: false, reason: 'missing_or_mismatched_input' }
        }
        return { ok: false, reason: 'missing_completed_answer' }
      }
      if (state.continuationsSeen !== request.continuations) {
        return { ok: false, reason: 'missing_or_mismatched_input' }
      }
      if (answerChunks.join('').trim() !== request.expectedAnswerText.trim()) {
        return { ok: false, reason: 'answer_text_mismatch' }
      }

      return {
        ok: true,
        answerStepIdx: state.lastAnswerStepIdx,
        ...(state.inputStepIdx !== undefined
          ? { inputStepIdx: state.inputStepIdx }
          : {}),
      }
    },
  )
}

function segmentExpectsInput(segment: DurableTurnSegmentProof): boolean {
  return (
    segment.expectedInputTexts !== undefined ||
    segment.expectedInputImages !== undefined
  )
}

interface CollectedDurableSegment {
  readonly turnState: {
    phase: 'await_input' | 'await_planner' | 'await_tools' | 'done'
    pendingPlannerCalls?: readonly {
      id?: string
      name?: string
      argumentsJson?: string
    }[]
    pendingExecutedTools: VerifiedToolStep[]
  }
  readonly userInputs: readonly {
    idx: number
    texts: readonly string[]
    images: readonly VerifiedImageEntry[]
  }[]
  readonly lastAnswer:
    | {
        idx: number
        text: string
        stopReason: number
        toolCalls: readonly { id?: string; name?: string; argumentsJson?: string }[]
      }
    | undefined
  readonly unrecoveredError:
    | { executionId?: string; sawInputAfter: boolean }
    | undefined
  readonly executedTools: readonly VerifiedToolStep[]
  readonly sawUnpairedExecutedTools: boolean
}

function verifyCollectedDurableSegment(
  request: DurableTurnSegmentProof,
  collected: CollectedDurableSegment,
): DurableProofResult {
  const {
    turnState,
    userInputs,
    lastAnswer,
    unrecoveredError,
    executedTools,
    sawUnpairedExecutedTools,
  } = collected
  const expectsInput = segmentExpectsInput(request)

  if (
    lastAnswer !== undefined &&
    lastAnswer.toolCalls.length > 0 &&
    ((request.expectedToolCalls?.length ?? 0) === 0 ||
      request.expectedAnswerText !== undefined ||
      request.requireNonEmptyAnswerText === true)
  ) {
    return { ok: false, reason: 'unexpected_tool_calls' }
  }
  if (sawUnpairedExecutedTools) {
    return { ok: false, reason: 'missing_or_mismatched_tool_proof' }
  }

  if (turnState.phase === 'await_tools') {
    if (turnState.pendingExecutedTools.length > 0) {
      if (
        turnState.pendingPlannerCalls === undefined ||
        !reconcilePendingPlannerCalls(
          turnState.pendingPlannerCalls,
          turnState.pendingExecutedTools,
        )
      ) {
        return { ok: false, reason: 'missing_or_mismatched_tool_proof' }
      }
    } else if (executedTools.length > 0) {
      return { ok: false, reason: 'missing_or_mismatched_tool_proof' }
    }
  }

  if (unrecoveredError !== undefined) {
    return { ok: false, reason: 'unrecovered_step_error' }
  }

  let inputStepIdx: number | undefined
  if (expectsInput) {
    if (userInputs.length !== 1) {
      return { ok: false, reason: 'missing_or_mismatched_input' }
    }
    const ui = userInputs[0]!
    if (request.expectedInputTexts !== undefined) {
      if (
        ui.texts.length !== request.expectedInputTexts.length ||
        !ui.texts.every((t, idx) => t === request.expectedInputTexts![idx])
      ) {
        return { ok: false, reason: 'missing_or_mismatched_input' }
      }
    } else if (ui.texts.length > 0) {
      return { ok: false, reason: 'missing_or_mismatched_input' }
    }
    if (request.expectedInputImages !== undefined) {
      if (!verifyImageSequence(ui.images, request.expectedInputImages)) {
        return { ok: false, reason: 'missing_or_mismatched_input' }
      }
    } else if (ui.images.length > 0) {
      return { ok: false, reason: 'missing_or_mismatched_input' }
    }
    inputStepIdx = ui.idx
  } else if (userInputs.length > 0) {
    return { ok: false, reason: 'unexpected_user_input' }
  }

  if (lastAnswer === undefined) {
    return { ok: false, reason: 'missing_completed_answer' }
  }
  if (
    request.expectedAnswerText !== undefined &&
    lastAnswer.text.trim() !== request.expectedAnswerText.trim()
  ) {
    return { ok: false, reason: 'answer_text_mismatch' }
  }
  if (
    request.requireNonEmptyAnswerText &&
    lastAnswer.text.trim().length === 0
  ) {
    return { ok: false, reason: 'empty_answer_text' }
  }

  const expectedTools = request.expectedToolCalls ?? []
  const needsExecutedResult = expectedTools.some(
    (e) =>
      e.requireResult ||
      e.expectedResultText !== undefined ||
      e.expectedResultImages !== undefined ||
      e.isError !== undefined,
  )
  if (expectedTools.length === 0) {
    if (executedTools.length > 0 || lastAnswer.toolCalls.length > 0) {
      return { ok: false, reason: 'unexpected_tool_calls' }
    }
  } else if (executedTools.length > 0 || needsExecutedResult) {
    if (executedTools.length !== expectedTools.length) {
      return { ok: false, reason: 'missing_or_mismatched_tool_proof' }
    }
    for (let i = 0; i < expectedTools.length; i++) {
      if (!matchToolCallProof(executedTools[i]!, expectedTools[i]!)) {
        return { ok: false, reason: 'missing_or_mismatched_tool_proof' }
      }
    }
  } else {
    if (
      !isToolCallPlannerStep(
        lastAnswer.stopReason,
        lastAnswer.toolCalls.length,
      ) ||
      lastAnswer.toolCalls.length !== expectedTools.length
    ) {
      return { ok: false, reason: 'missing_or_mismatched_tool_proof' }
    }
    for (let i = 0; i < expectedTools.length; i++) {
      const tc = lastAnswer.toolCalls[i]!
      const expected = expectedTools[i]!
      if (!tc.name || tc.name !== expected.name) {
        return { ok: false, reason: 'missing_or_mismatched_tool_proof' }
      }
      if (tc.id !== undefined && tc.id.length === 0) {
        return { ok: false, reason: 'missing_or_mismatched_tool_proof' }
      }
      if (
        expected.agyToolCallId !== undefined &&
        tc.id !== expected.agyToolCallId
      ) {
        return { ok: false, reason: 'missing_or_mismatched_tool_proof' }
      }
      if (
        tc.argumentsJson !== undefined &&
        canonicalArgumentsDigest(tc.argumentsJson) === null
      ) {
        return { ok: false, reason: 'missing_or_mismatched_tool_proof' }
      }
      if (expected.argumentsJson !== undefined) {
        const expectedDigest = canonicalArgumentsDigest(expected.argumentsJson)
        const actualDigest = canonicalArgumentsDigest(tc.argumentsJson)
        if (!expectedDigest || !actualDigest || actualDigest !== expectedDigest) {
          return { ok: false, reason: 'missing_or_mismatched_tool_proof' }
        }
      }
    }
  }

  return {
    ok: true,
    answerStepIdx: lastAnswer.idx,
    ...(inputStepIdx !== undefined ? { inputStepIdx } : {}),
  }
}

/**
 * Independently verify durable user input (including exact image content),
 * completed clean answer (`status=3`, safe clean `stop_reason`), and correlated
 * tool calls/results in `steps (afterStepIdx .. endStepIdx]` (e.g. for legacy v1
 * checkpoints lacking `trajectoryDigest`).
 */
export function verifyDurableTurnProof(
  home: string,
  sessionId: string,
  request: DurableTurnProofRequest,
): DurableProofResult {
  if (
    !Number.isSafeInteger(request.afterStepIdx) ||
    request.afterStepIdx < -1 ||
    !Number.isSafeInteger(request.endStepIdx) ||
    request.endStepIdx <= request.afterStepIdx
  ) {
    return { ok: false, reason: 'invalid_range' }
  }
  const segments: readonly DurableTurnSegmentProof[] =
    request.segments !== undefined ? request.segments : [request]
  if (segments.length === 0) {
    return { ok: false, reason: 'invalid_range' }
  }
  for (const seg of segments) {
    if (
      (seg.expectedInputTexts?.length ?? 0) > 0 &&
      (seg.expectedInputImages?.length ?? 0) > 0
    ) {
      return { ok: false, reason: 'ambiguous_mixed_input_order' }
    }
  }
  return withReadSnapshot<DurableProofResult>(
    home,
    sessionId,
    () => ({ ok: false, reason: 'invalid_or_missing_db' }),
    () => ({ ok: false, reason: 'sqlite_error' }),
    (db, _stamp, tables) => {
      if (!tables.has('steps') || !has1529StepsColumns(stepsColumns(db))) {
        return { ok: false, reason: 'missing_tables' }
      }
      if (!rowExistsAtIdx(db, 'steps', request.endStepIdx)) {
        return { ok: false, reason: 'cursor_not_found' }
      }
      let segmentIndex = 0
      const createSegmentState = (seg: DurableTurnSegmentProof) => ({
        turnState: {
          phase: (segmentExpectsInput(seg) ? 'await_input' : 'await_planner') as
            | 'await_input'
            | 'await_planner'
            | 'await_tools'
            | 'done',
          pendingPlannerCalls: undefined as
            | readonly { id?: string; name?: string; argumentsJson?: string }[]
            | undefined,
          pendingExecutedTools: [] as VerifiedToolStep[],
        },
        userInputs: [] as Array<{
          idx: number
          texts: readonly string[]
          images: readonly VerifiedImageEntry[]
        }>,
        lastAnswer: undefined as
          | {
              idx: number
              text: string
              stopReason: number
              toolCalls: readonly { id?: string; name?: string; argumentsJson?: string }[]
            }
          | undefined,
        unrecoveredError: undefined as
          | { executionId?: string; sawInputAfter: boolean }
          | undefined,
        executedTools: [] as VerifiedToolStep[],
        sawUnpairedExecutedTools: false,
      })
      let segState = createSegmentState(segments[0]!)
      let firstInputStepIdx: number | undefined
      let earlyFailure: DurableProofResult | undefined

      const scan = forEachBoundedSegmentStep(
        db,
        request.afterStepIdx + 1,
        request.endStepIdx,
        (row) => {
          const {
            turnState,
            userInputs,
            executedTools,
          } = segState
          if (!isTerminalAllowedInPrefix(row.status)) {
            earlyFailure = { ok: false, reason: 'non_terminal_step' }
            return false
          }
          if (turnState.phase === 'done') {
            earlyFailure = { ok: false, reason: 'trailing_step_after_answer' }
            return false
          }
          if (row.stepType === STEP_TYPE.ERROR_MESSAGE) {
            if (turnState.phase === 'await_input') {
              earlyFailure = { ok: false, reason: 'reordered_or_extra_step' }
              return false
            }
            const unwrapped =
              row.payloadBytes.byteLength > 0
                ? unwrapStepPayload(row.stepType, row.payloadBytes, row.status)
                : null
            const execRes = resolveConsistentExecutionId(
              row.metadataBytes,
              unwrapped?.outerMetadataBytes,
            )
            if (!execRes.ok) {
              earlyFailure = { ok: false, reason: 'contradictory_step_metadata' }
              return false
            }
            segState.unrecoveredError = {
              executionId: execRes.executionId,
              sawInputAfter: false,
            }
            return true
          }
          if (row.stepType === STEP_TYPE.USER_INPUT) {
            if (turnState.phase !== 'await_input') {
              earlyFailure = { ok: false, reason: 'reordered_or_extra_step' }
              return false
            }
            const uiRes = decodeValidatedUserInput(row)
            if (!uiRes.ok) {
              earlyFailure = { ok: false, reason: uiRes.reason }
              return false
            }
            if (segState.unrecoveredError !== undefined) {
              segState.unrecoveredError.sawInputAfter = true
            }
            userInputs.push({
              idx: uiRes.idx,
              texts: uiRes.texts,
              images: uiRes.images,
            })
            turnState.phase = 'await_planner'
            return true
          }
          if (
            row.stepType === STEP_TYPE.GENERIC ||
            row.stepType === STEP_TYPE.MCP_TOOL
          ) {
            if (turnState.phase === 'await_input') {
              earlyFailure = { ok: false, reason: 'reordered_or_extra_step' }
              return false
            }
            const verifiedTool = extractVerifiedToolStep(row)
            if (verifiedTool === null) {
              earlyFailure = { ok: false, reason: 'undecodable_or_invalid_tool_step' }
              return false
            }
            if (
              verifiedTool.requiresPrecedingPlanner &&
              turnState.phase !== 'await_tools'
            ) {
              earlyFailure = {
                ok: false,
                reason: 'missing_or_mismatched_tool_proof',
              }
              return false
            }
            executedTools.push(verifiedTool)
            if (turnState.phase === 'await_tools') {
              if (
                turnState.pendingPlannerCalls === undefined ||
                turnState.pendingExecutedTools.length >=
                  turnState.pendingPlannerCalls.length
              ) {
                earlyFailure = {
                  ok: false,
                  reason: 'missing_or_mismatched_tool_proof',
                }
                return false
              }
              turnState.pendingExecutedTools.push(verifiedTool)
            }
            return true
          }
          if (row.stepType === STEP_TYPE.PLANNER_RESPONSE) {
            if (turnState.phase === 'await_input') {
              earlyFailure = { ok: false, reason: 'reordered_or_extra_step' }
              return false
            }
            if (row.status !== STEP_STATUS.DONE) {
              earlyFailure = { ok: false, reason: 'planner_not_done' }
              return false
            }
            const decoded = decodeValidatedPlannerStep(row)
            if (!decoded.ok) {
              earlyFailure = { ok: false, reason: decoded.reason }
              return false
            }
            const { executionId, pr } = decoded
            const execRes = { executionId }
            if (
              pr.stopReason === undefined ||
              !CLEAN_PLANNER_STOP_REASONS.has(pr.stopReason)
            ) {
              earlyFailure = { ok: false, reason: 'unsafe_planner_stop_reason' }
              return false
            }
            if (turnState.phase === 'await_tools') {
              if (
                turnState.pendingPlannerCalls === undefined ||
                !reconcilePendingPlannerCalls(
                  turnState.pendingPlannerCalls,
                  turnState.pendingExecutedTools,
                )
              ) {
                earlyFailure = {
                  ok: false,
                  reason: 'missing_or_mismatched_tool_proof',
                }
                return false
              }
              turnState.pendingPlannerCalls = undefined
              turnState.pendingExecutedTools = []
            }
            if (
              segState.unrecoveredError !== undefined &&
              !segState.unrecoveredError.sawInputAfter &&
              segState.unrecoveredError.executionId === execRes.executionId
            ) {
              segState.unrecoveredError = undefined
            }
            const answerText =
              pr.modifiedResponse ??
              pr.response ??
              (pr.nestedOutputs.length > 0 ? pr.nestedOutputs.join('') : '')
            const toolCalls =
              pr.toolCalls.length > 0 ? pr.toolCalls : pr.nestedToolCalls
            const isToolCallStep = isToolCallPlannerStep(
              pr.stopReason,
              toolCalls.length,
            )
            if (isToolCallStep) {
              if (toolCalls.length === 0) {
                earlyFailure = {
                  ok: false,
                  reason: 'missing_or_mismatched_tool_proof',
                }
                return false
              }
              if (
                turnState.phase === 'await_planner' &&
                executedTools.length > 0
              ) {
                segState.sawUnpairedExecutedTools = true
              }
            } else if (
              pr.toolCalls.length > 0 ||
              pr.nestedToolCalls.length > 0
            ) {
              earlyFailure = { ok: false, reason: 'unexpected_tool_calls' }
              return false
            }
            segState.lastAnswer = {
              idx: row.idx,
              text: answerText,
              stopReason: pr.stopReason,
              toolCalls,
            }
            if (isToolCallStep) {
              turnState.pendingPlannerCalls = toolCalls
              turnState.pendingExecutedTools = []
              turnState.phase = 'await_tools'
            } else {
              turnState.pendingPlannerCalls = undefined
              turnState.pendingExecutedTools = []
              turnState.phase = 'done'
              if (segmentIndex < segments.length - 1) {
                const segRes = verifyCollectedDurableSegment(
                  segments[segmentIndex]!,
                  segState,
                )
                if (!segRes.ok) {
                  earlyFailure = segRes
                  return false
                }
                if (segmentIndex === 0) {
                  firstInputStepIdx = segRes.inputStepIdx
                }
                segmentIndex++
                segState = createSegmentState(segments[segmentIndex]!)
              }
            }
            return true
          }
          earlyFailure = { ok: false, reason: 'unexpected_step_type' }
          return false
        },
      )
      if (!scan.ok) return { ok: false, reason: scan.reason }
      if (earlyFailure !== undefined) return earlyFailure

      const finalRes = verifyCollectedDurableSegment(
        segments[segmentIndex]!,
        segState,
      )
      if (!finalRes.ok) return finalRes
      if (segmentIndex !== segments.length - 1) {
        return { ok: false, reason: 'missing_completed_answer' }
      }
      const inputStepIdx =
        segmentIndex === 0 ? finalRes.inputStepIdx : firstInputStepIdx
      return {
        ok: true,
        answerStepIdx: finalRes.answerStepIdx,
        ...(inputStepIdx !== undefined ? { inputStepIdx } : {}),
      }
    },
  )
}

/**
 * Verify that an entire delivered tool batch completed in SQLite (`132`
 * appended or updated in-place to `status=3` DONE, or `38`), matching call
 * correlation, names, arguments, error bits, and result payloads/images.
 */
export function verifyToolBatchInTrajectory(
  home: string,
  sessionId: string,
  request: ToolBatchProofRequest,
): ToolBatchProofResult {
  if (
    !Number.isSafeInteger(request.fromStepIdx) ||
    request.fromStepIdx < 0 ||
    (request.toStepIdx !== undefined &&
      (!Number.isSafeInteger(request.toStepIdx) ||
        request.toStepIdx < request.fromStepIdx)) ||
    request.expectedCalls.length === 0
  ) {
    return { ok: false, reason: 'invalid_args' }
  }
  return withReadSnapshot<ToolBatchProofResult>(
    home,
    sessionId,
    () => ({ ok: false, reason: 'invalid_or_missing_db' }),
    () => ({ ok: false, reason: 'sqlite_error' }),
    (db, _stamp, tables) => {
      if (!tables.has('steps') || !has1529StepsColumns(stepsColumns(db))) {
        return { ok: false, reason: 'missing_tables' }
      }
      if (
        request.toStepIdx !== undefined &&
        !rowExistsAtIdx(db, 'steps', request.toStepIdx)
      ) {
        return { ok: false, reason: 'cursor_not_found' }
      }
      const expectsLeadingInput =
        request.expectedLeadingInputTexts !== undefined ||
        request.expectedLeadingInputImages !== undefined
      if (
        (request.expectedLeadingInputTexts?.length ?? 0) > 0 &&
        (request.expectedLeadingInputImages?.length ?? 0) > 0
      ) {
        return { ok: false, reason: 'ambiguous_mixed_input_order' }
      }
      const candidates: VerifiedToolStep[] = []
      const seenCallIds = new Set<string>()
      const batchState: {
        atBatchStart: boolean
        leadingInputStepIdx?: number
        pendingPlannerCalls?: readonly {
          id?: string
          name?: string
          argumentsJson?: string
        }[]
        pendingExecutedTools: VerifiedToolStep[]
        sawTrailingPlainPlanner: boolean
      } = {
        atBatchStart: true,
        pendingExecutedTools: [],
        sawTrailingPlainPlanner: false,
      }
      let unrecoveredError: { executionId?: string } | undefined
      let earlyFailure: ToolBatchProofResult | undefined

      const scan = forEachBoundedSegmentStep(
        db,
        request.fromStepIdx,
        request.toStepIdx,
        (row) => {
          if (row.stepType === STEP_TYPE.SYSTEM_MESSAGE) {
            earlyFailure = { ok: false, reason: 'unexpected_prompt_in_batch' }
            return false
          }
          if (row.stepType === STEP_TYPE.USER_INPUT) {
            if (!expectsLeadingInput || !batchState.atBatchStart) {
              earlyFailure = { ok: false, reason: 'unexpected_prompt_in_batch' }
              return false
            }
            const uiRes = decodeValidatedUserInput(row)
            if (!uiRes.ok) {
              earlyFailure = { ok: false, reason: uiRes.reason }
              return false
            }
            if (
              !matchesExpectedUserInput(
                uiRes,
                request.expectedLeadingInputTexts,
                request.expectedLeadingInputImages,
              )
            ) {
              earlyFailure = { ok: false, reason: 'missing_or_mismatched_input' }
              return false
            }
            batchState.atBatchStart = false
            batchState.leadingInputStepIdx = uiRes.idx
            return true
          }
          batchState.atBatchStart = false
          if (row.stepType === STEP_TYPE.ERROR_MESSAGE) {
            const unwrapped =
              row.payloadBytes.byteLength > 0
                ? unwrapStepPayload(row.stepType, row.payloadBytes, row.status)
                : null
            const execRes = resolveConsistentExecutionId(
              row.metadataBytes,
              unwrapped?.outerMetadataBytes,
            )
            if (!execRes.ok) {
              earlyFailure = { ok: false, reason: 'contradictory_step_metadata' }
              return false
            }
            unrecoveredError = { executionId: execRes.executionId }
            return true
          }
          if (row.stepType === STEP_TYPE.PLANNER_RESPONSE) {
            let hasNonBenignError = false
            if (row.errorDetailsBytes && row.errorDetailsBytes.byteLength > 0) {
              const err = decodeErrorDetails(row.errorDetailsBytes)
              if (err === null || !err.isBenign) hasNonBenignError = true
            }
            const unwrapped = unwrapStepPayload(
              row.stepType,
              row.payloadBytes,
              row.status,
            )
            if (
              unwrapped !== null &&
              unwrapped.outerErrorBytes &&
              unwrapped.outerErrorBytes.byteLength > 0
            ) {
              const err = decodeErrorDetails(unwrapped.outerErrorBytes)
              if (err === null || !err.isBenign) hasNonBenignError = true
            }
            const execRes =
              unwrapped !== null
                ? resolveConsistentExecutionId(
                    row.metadataBytes,
                    unwrapped.outerMetadataBytes,
                  )
                : resolveConsistentExecutionId(row.metadataBytes)
            if (!execRes.ok) {
              earlyFailure = { ok: false, reason: 'contradictory_step_metadata' }
              return false
            }
            if (hasNonBenignError) {
              unrecoveredError = { executionId: execRes.executionId }
              return true
            }
            if (row.status !== STEP_STATUS.DONE) {
              earlyFailure = { ok: false, reason: 'incomplete_tool_step' }
              return false
            }
            if (unwrapped === null) {
              earlyFailure = { ok: false, reason: 'undecodable_planner_response' }
              return false
            }
            const pr = decodePlannerResponse(unwrapped.innerBytes)
            if (pr === null) {
              earlyFailure = { ok: false, reason: 'undecodable_planner_response' }
              return false
            }
            if (
              pr.stopReason === undefined ||
              !CLEAN_PLANNER_STOP_REASONS.has(pr.stopReason)
            ) {
              earlyFailure = { ok: false, reason: 'unsafe_planner_stop_reason' }
              return false
            }
            if (
              unrecoveredError !== undefined &&
              unrecoveredError.executionId === execRes.executionId
            ) {
              unrecoveredError = undefined
            }
            if (batchState.sawTrailingPlainPlanner) {
              earlyFailure = { ok: false, reason: 'unexpected_prompt_in_batch' }
              return false
            }
            const toolCalls =
              pr.toolCalls.length > 0 ? pr.toolCalls : pr.nestedToolCalls
            const isToolCallStep = isToolCallPlannerStep(
              pr.stopReason,
              toolCalls.length,
            )
            if (isToolCallStep) {
              if (
                toolCalls.length === 0 ||
                (candidates.length > 0 &&
                  batchState.pendingPlannerCalls === undefined)
              ) {
                earlyFailure = {
                  ok: false,
                  reason: 'missing_or_mismatched_tool_step',
                }
                return false
              }
              if (
                batchState.pendingPlannerCalls !== undefined &&
                !reconcilePendingPlannerCalls(
                  batchState.pendingPlannerCalls,
                  batchState.pendingExecutedTools,
                )
              ) {
                earlyFailure = {
                  ok: false,
                  reason: 'missing_or_mismatched_tool_step',
                }
                return false
              }
              batchState.pendingPlannerCalls = toolCalls
              batchState.pendingExecutedTools = []
            } else if (
              pr.toolCalls.length > 0 ||
              pr.nestedToolCalls.length > 0
            ) {
              earlyFailure = { ok: false, reason: 'unexpected_tool_calls' }
              return false
            } else {
              if (candidates.length === 0) {
                earlyFailure = {
                  ok: false,
                  reason: 'missing_or_mismatched_tool_step',
                }
                return false
              }
              if (batchState.pendingPlannerCalls !== undefined) {
                if (
                  !reconcilePendingPlannerCalls(
                    batchState.pendingPlannerCalls,
                    batchState.pendingExecutedTools,
                  )
                ) {
                  earlyFailure = {
                    ok: false,
                    reason: 'missing_or_mismatched_tool_step',
                  }
                  return false
                }
                batchState.pendingPlannerCalls = undefined
                batchState.pendingExecutedTools = []
              }
              batchState.sawTrailingPlainPlanner = true
            }
            return true
          }
          if (
            row.stepType !== STEP_TYPE.GENERIC &&
            row.stepType !== STEP_TYPE.MCP_TOOL
          ) {
            earlyFailure = { ok: false, reason: 'unexpected_step_type' }
            return false
          }
          if (batchState.sawTrailingPlainPlanner) {
            earlyFailure = { ok: false, reason: 'unexpected_prompt_in_batch' }
            return false
          }
          const verified = extractVerifiedToolStep(row)
          if (verified === null) {
            if (row.status !== STEP_STATUS.DONE) {
              earlyFailure = { ok: false, reason: 'incomplete_tool_step' }
              return false
            }
            earlyFailure = { ok: false, reason: 'undecodable_or_invalid_tool_step' }
            return false
          }
          if (
            verified.requiresPrecedingPlanner &&
            batchState.pendingPlannerCalls === undefined
          ) {
            earlyFailure = {
              ok: false,
              reason: 'missing_or_mismatched_tool_step',
            }
            return false
          }
          if (seenCallIds.has(verified.callId)) {
            earlyFailure = { ok: false, reason: 'duplicate_tool_call_id' }
            return false
          }
          seenCallIds.add(verified.callId)
          candidates.push(verified)
          if (batchState.pendingPlannerCalls !== undefined) {
            if (
              batchState.pendingExecutedTools.length >=
              batchState.pendingPlannerCalls.length
            ) {
              earlyFailure = {
                ok: false,
                reason: 'missing_or_mismatched_tool_step',
              }
              return false
            }
            batchState.pendingExecutedTools.push(verified)
          }
          return true
        },
      )
      if (!scan.ok) return { ok: false, reason: scan.reason }
      if (earlyFailure !== undefined) return earlyFailure

      if (unrecoveredError !== undefined) {
        return { ok: false, reason: 'unrecovered_step_error' }
      }
      if (
        batchState.pendingPlannerCalls !== undefined &&
        !reconcilePendingPlannerCalls(
          batchState.pendingPlannerCalls,
          batchState.pendingExecutedTools,
        )
      ) {
        return { ok: false, reason: 'missing_or_mismatched_tool_step' }
      }
      if (
        expectsLeadingInput &&
        batchState.leadingInputStepIdx === undefined
      ) {
        return { ok: false, reason: 'missing_or_mismatched_input' }
      }
      if (candidates.length !== request.expectedCalls.length) {
        return { ok: false, reason: 'missing_or_mismatched_tool_step' }
      }

      const matchedSteps: VerifiedToolStep[] = []
      let batchEndStepIdx = request.fromStepIdx - 1
      for (let i = 0; i < request.expectedCalls.length; i++) {
        const cand = candidates[i]!
        if (!matchToolCallProof(cand, request.expectedCalls[i]!)) {
          return { ok: false, reason: 'missing_or_mismatched_tool_step' }
        }
        matchedSteps.push(cand)
        if (cand.idx > batchEndStepIdx) batchEndStepIdx = cand.idx
      }

      return {
        ok: true,
        batchEndStepIdx,
        matchedSteps,
        ...(batchState.leadingInputStepIdx !== undefined
          ? { leadingInputStepIdx: batchState.leadingInputStepIdx }
          : {}),
      }
    },
  )
}

export function readSessionCursors(
  home: string,
  sessionId: string,
): SessionCursors | null {
  return withReadSnapshot(
    home,
    sessionId,
    (kind) =>
      kind === 'missing'
        ? { nextMetaIdx: 0, lastStepIdx: -1, lastExecMetaIdx: -1 }
        : null,
    () => null,
    (db, _stamp, tables) => readCursorsInTx(db, tables),
  )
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
 * post-tool-delivery inference step while preserving verified completed
 * (`status=3` DONE) tool steps up to the first non-tool or incomplete step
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
  return withReadSnapshot(
    home,
    sessionId,
    () => null,
    () => null,
    (db, _stamp, tables) => {
      if (!tables.has('steps') || !has1529StepsColumns(stepsColumns(db))) {
        return null
      }
      const baseGenIdx = baseline.nextMetaIdx - 1
      if (
        !rowExistsAtIdx(db, 'steps', baseline.lastStepIdx) ||
        (baseGenIdx >= 0 && !rowExistsAtIdx(db, 'gen_metadata', baseGenIdx)) ||
        (baseline.lastExecMetaIdx >= 0 &&
          !rowExistsAtIdx(db, 'executor_metadata', baseline.lastExecMetaIdx))
      ) {
        return null
      }
      let lastStepIdx = baseline.lastStepIdx
      const scan = forEachBoundedSegmentStep(
        db,
        baseline.lastStepIdx + 1,
        undefined,
        (row) => {
          if (
            row.stepType !== STEP_TYPE.GENERIC &&
            row.stepType !== STEP_TYPE.MCP_TOOL
          ) {
            return false
          }
          const verified = extractVerifiedToolStep(row)
          if (verified === null) return false
          lastStepIdx = row.idx
          return true
        },
      )
      if (!scan.ok) {
        return {
          lastStepIdx: baseline.lastStepIdx,
          lastGenMetaIdx: baseGenIdx,
          lastExecMetaIdx: baseline.lastExecMetaIdx,
        }
      }
      return {
        lastStepIdx,
        lastGenMetaIdx: baseGenIdx,
        lastExecMetaIdx: baseline.lastExecMetaIdx,
      }
    },
  )
}

/**
 * Truncate an offline, closed session's SQLite database back to the inclusive
 * cursor bounds of a checkpoint inside `BEGIN IMMEDIATE`. Validates expected
 * `1.5.29` tables, target cursors, metadata references, optional trajectory
 * digest, and post-delete boundary state before `COMMIT`; any failure rolls
 * back cleanly. Performs a best-effort `PRAGMA wal_checkpoint(TRUNCATE)`.
 */
export function truncateSessionDb(
  home: string,
  sessionId: string,
  cursors: TruncateSessionCursors,
  expectedTrajectoryDigest?: string,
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
  if (
    expectedTrajectoryDigest !== undefined &&
    !TRAJECTORY_DIGEST_RE.test(expectedTrajectoryDigest)
  ) {
    return false
  }
  const resolved = resolveSessionDbPath(home, sessionId)
  if (resolved.kind !== 'ok') return false
  let db: DatabaseSync | undefined
  let inTx = false
  try {
    db = new DatabaseSync(resolved.dbPath, { timeout: 5_000 })
    db.exec('BEGIN IMMEDIATE')
    inTx = true
    const tables = presentTables(db)
    const verifyRes = computeDigestsInTx(
      db,
      tables,
      [
        {
          lastStepIdx: cursors.lastStepIdx,
          lastGenMetaIdx: cursors.lastGenMetaIdx,
          lastExecMetaIdx: cursors.lastExecMetaIdx,
        },
      ],
      expectedTrajectoryDigest !== undefined
        ? [expectedTrajectoryDigest]
        : undefined,
    )[0]!
    if (!verifyRes.ok) {
      db.exec('ROLLBACK')
      inTx = false
      return false
    }

    db.prepare('DELETE FROM steps WHERE idx > ?').run(cursors.lastStepIdx)
    db.prepare('DELETE FROM gen_metadata WHERE idx > ?').run(
      cursors.lastGenMetaIdx,
    )
    db.prepare('DELETE FROM executor_metadata WHERE idx > ?').run(
      cursors.lastExecMetaIdx,
    )

    const postCursors = readCursorsInTx(db, tables)
    if (
      postCursors === null ||
      postCursors.lastStepIdx !== cursors.lastStepIdx ||
      postCursors.nextMetaIdx - 1 !== cursors.lastGenMetaIdx ||
      postCursors.lastExecMetaIdx !== cursors.lastExecMetaIdx
    ) {
      db.exec('ROLLBACK')
      inTx = false
      return false
    }

    const postVerify = computeDigestsInTx(
      db,
      tables,
      [
        {
          lastStepIdx: cursors.lastStepIdx,
          lastGenMetaIdx: cursors.lastGenMetaIdx,
          lastExecMetaIdx: cursors.lastExecMetaIdx,
        },
      ],
      [verifyRes.proof.digest],
    )[0]!
    if (!postVerify.ok) {
      db.exec('ROLLBACK')
      inTx = false
      return false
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

function extractStepErrorInfo(
  errorDetailsBytes: Uint8Array | null,
  payloadBytes: Uint8Array,
  rowStatus: number,
): { text: string; hasMalformedEcho: boolean } {
  const parts: string[] = []
  let hasMalformedEcho = false
  const pushSanitizedParts = (rawParts: readonly string[]): void => {
    for (const raw of rawParts) {
      const res = sanitizeMalformedEcho(raw)
      if (res.hasMalformedEcho) hasMalformedEcho = true
      if (res.sanitized.length > 0 && !parts.includes(res.sanitized)) {
        parts.push(res.sanitized)
      }
    }
  }
  if (errorDetailsBytes !== null && errorDetailsBytes.byteLength > 0) {
    const colErr = decodeErrorDetails(errorDetailsBytes)
    if (colErr !== null) {
      pushSanitizedParts(colErr.parts)
    }
  }
  const unwrapped = unwrapStepPayload(
    STEP_TYPE.ERROR_MESSAGE,
    payloadBytes,
    rowStatus,
  )
  if (unwrapped !== null) {
    if (unwrapped.outerErrorBytes && unwrapped.outerErrorBytes.byteLength > 0) {
      const outerErr = decodeErrorDetails(unwrapped.outerErrorBytes)
      if (outerErr !== null) {
        pushSanitizedParts(outerErr.parts)
      }
    }
    if (unwrapped.innerBytes.byteLength > 0) {
      const msgParts = decodeErrorMessageParts(unwrapped.innerBytes)
      if (msgParts !== null) {
        pushSanitizedParts(msgParts)
      }
    }
  }
  if (parts.length > 0 || hasMalformedEcho) {
    return { text: parts.join(' | '), hasMalformedEcho }
  }
  // Fallback for synthetic plain-text/JSON error payloads so errors fail closed.
  const fallback = sanitizeMalformedEcho(
    Buffer.from(payloadBytes).toString('utf8'),
  )
  return {
    text: fallback.sanitized,
    hasMalformedEcho: fallback.hasMalformedEcho,
  }
}

/**
 * Read bounded context-window metadata and coherent bounded segment step
 * outcome/errors from one session's SQLite database in a single read-only
 * `BEGIN` snapshot. Skips opening SQLite completely when `ifChangedSince`
 * matches the current file stamp. Strictly fail-closed: any SQLite error
 * returns `undefined`.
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
  let inTx = false
  try {
    db = new DatabaseSync(resolved.dbPath, { readOnly: true, timeout: 250 })
    db.exec('BEGIN')
    inTx = true
    const tables = presentTables(db)
    const cursors = readCursorsInTx(db, tables) ?? undefined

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
    let segmentState: SegmentState | undefined
    let hasNewSteps: boolean | undefined
    let reachedModel: boolean | undefined
    let lastSignificantStep: SegmentStepSummary | undefined

    if (needSteps) {
      if (
        !tables.has('steps') ||
        !tables.has('gen_metadata') ||
        !tables.has('executor_metadata') ||
        !has1529StepsColumns(stepsColumns(db))
      ) {
        segmentState = 'missing_tables'
        hasNewSteps = false
        reachedModel = false
      } else if (
        cursors === undefined ||
        (stepCursor >= 0 && cursors.lastStepIdx < stepCursor) ||
        (metaFloor !== null && metaFloor > 0 && cursors.nextMetaIdx < metaFloor)
      ) {
        segmentState = 'truncated_or_undecodable'
        hasNewSteps = false
        reachedModel = false
      } else {
        const stmt = db.prepare(
          'SELECT idx, step_type, status, length(CAST(metadata AS BLOB)) AS meta_len, substr(CAST(metadata AS BLOB), 1, ?) AS metadata, length(CAST(error_details AS BLOB)) AS err_len, substr(CAST(error_details AS BLOB), 1, ?) AS error_details, length(CAST(step_payload AS BLOB)) AS payload_len, CASE WHEN step_type IN (15, 17) THEN substr(CAST(step_payload AS BLOB), 1, ?) ELSE NULL END AS step_payload FROM steps WHERE idx > ? ORDER BY idx ASC LIMIT ?',
        )
        const iter = stmt.iterate(
          DEFAULT_MAX_STEP_PAYLOAD_BYTES,
          DEFAULT_MAX_STEP_PAYLOAD_BYTES,
          DEFAULT_MAX_STEP_PAYLOAD_BYTES,
          stepCursor,
          DEFAULT_MAX_STEP_ROWS + 1,
        ) as Iterable<Record<string, unknown>>

        let rowCount = 0
        let totalBytes = 0
        let seenModel = false
        let rowLimitExceeded = false
        let latestPlannerTruncatedOrUndecodable = false
        let sawInputSinceError = false
        let lastSignificant:
          | {
              kind: 'error'
              idx: number
              stepType: number
              status: number
              stopReason?: number
              structuredMalformedToolCall?: boolean
              hasMalformedEcho?: boolean
              errorText: string
              executionId?: string
              executionIdValid: boolean
              reachedModelAtStep: boolean
            }
          | {
              kind: 'planner_done'
              idx: number
              status: number
              stopReason: number
            }
          | undefined
        let lastIncompletePlanner: SegmentStepSummary | undefined

        for (const r of iter) {
          rowCount++
          if (rowCount > DEFAULT_MAX_STEP_ROWS) {
            rowLimitExceeded = true
            break
          }
          const idx = asInt(r.idx)
          const stepType = asInt(r.step_type)
          const status = asInt(r.status)
          const metaLen = asInt(r.meta_len) ?? 0
          const errLen = asInt(r.err_len) ?? 0
          const payloadLen = asInt(r.payload_len) ?? 0
          if (
            idx === undefined ||
            stepType === undefined ||
            status === undefined
          ) {
            latestPlannerTruncatedOrUndecodable = true
            break
          }
          const isPayloadLoaded =
            stepType === STEP_TYPE.PLANNER_RESPONSE ||
            stepType === STEP_TYPE.ERROR_MESSAGE
          totalBytes +=
            Math.min(metaLen, DEFAULT_MAX_STEP_PAYLOAD_BYTES) +
            Math.min(errLen, DEFAULT_MAX_STEP_PAYLOAD_BYTES) +
            (isPayloadLoaded
              ? Math.min(payloadLen, DEFAULT_MAX_STEP_PAYLOAD_BYTES)
              : 0)
          if (totalBytes > MAX_SEGMENT_TOTAL_BYTES) {
            rowLimitExceeded = true
            break
          }

          const metadataBytes = asBytes(r.metadata)
          const errorDetailsBytes = asBytes(r.error_details)
          const payloadBytes = asBytes(r.step_payload) ?? EMPTY_BYTES
          const metaTruncated = metaLen > DEFAULT_MAX_STEP_PAYLOAD_BYTES
          const payloadTruncated =
            isPayloadLoaded && payloadLen > DEFAULT_MAX_STEP_PAYLOAD_BYTES
          const rowTruncated =
            metaTruncated ||
            errLen > DEFAULT_MAX_STEP_PAYLOAD_BYTES ||
            payloadTruncated

          if (
            stepType === STEP_TYPE.USER_INPUT ||
            stepType === STEP_TYPE.SYSTEM_MESSAGE
          ) {
            if (lastSignificant?.kind === 'error') {
              sawInputSinceError = true
            }
            continue
          }

          if (stepType === STEP_TYPE.ERROR_MESSAGE) {
            const unwrapped =
              !rowTruncated && payloadBytes.byteLength > 0
                ? unwrapStepPayload(stepType, payloadBytes, status)
                : null
            const execRes = !rowTruncated
              ? resolveConsistentExecutionId(
                  metadataBytes,
                  unwrapped?.outerMetadataBytes,
                )
              : ({ ok: false } as const)
            const errInfo = extractStepErrorInfo(
              errorDetailsBytes,
              payloadBytes,
              status,
            )
            if (
              lastSignificant?.kind === 'error' &&
              lastSignificant.structuredMalformedToolCall === true &&
              !sawInputSinceError &&
              lastSignificant.executionIdValid &&
              execRes.ok &&
              (lastSignificant.executionId === execRes.executionId ||
                execRes.executionId === undefined)
            ) {
              const prevErr = classifyStepErrorPayload(
                lastSignificant.errorText,
                lastSignificant.reachedModelAtStep,
                lastSignificant.hasMalformedEcho === true,
              )
              const prevRank = Math.max(
                failureSpecificityRank('malformed_tool_call'),
                failureSpecificityRank(prevErr?.kind),
              )
              const nextErr = classifyStepErrorPayload(
                errInfo.text,
                seenModel,
                errInfo.hasMalformedEcho,
              )
              const nextRank =
                nextErr !== undefined
                  ? failureSpecificityRank(nextErr.kind)
                  : -1
              if (nextRank <= prevRank) {
                lastSignificant.reachedModelAtStep = seenModel
                sawInputSinceError = false
                latestPlannerTruncatedOrUndecodable = false
                continue
              }
            }
            lastSignificant = {
              kind: 'error',
              idx,
              stepType,
              status,
              ...(errInfo.hasMalformedEcho ? { hasMalformedEcho: true } : {}),
              errorText: errInfo.text,
              ...(execRes.ok && execRes.executionId !== undefined
                ? { executionId: execRes.executionId }
                : {}),
              executionIdValid: execRes.ok,
              reachedModelAtStep: seenModel,
            }
            sawInputSinceError = false
            latestPlannerTruncatedOrUndecodable = false
            continue
          }

          if (stepType === STEP_TYPE.PLANNER_RESPONSE) {
            let hasNonBenignError = false
            let plannerHasMalformedEcho = false
            const errParts: string[] = []
            const pushPlannerErrParts = (rawParts: readonly string[]): void => {
              for (const raw of rawParts) {
                const res = sanitizeMalformedEcho(raw)
                if (res.hasMalformedEcho) plannerHasMalformedEcho = true
                if (
                  res.sanitized.length > 0 &&
                  !errParts.includes(res.sanitized)
                ) {
                  errParts.push(res.sanitized)
                }
              }
            }
            if (errorDetailsBytes !== null && errorDetailsBytes.byteLength > 0) {
              const err = decodeErrorDetails(errorDetailsBytes)
              if (err === null) {
                hasNonBenignError = true
              } else if (!err.isBenign) {
                hasNonBenignError = true
                pushPlannerErrParts(err.parts)
              }
            }
            let stopReason: number | undefined
            let plannerExecId: string | undefined
            let plannerExecIdValid = false
            let decodedOk = false
            let rowUndecodable = false
            let hasPlannerContent = false
            let plannerHasToolCalls = false
            if (!rowTruncated) {
              const unwrapped = unwrapStepPayload(stepType, payloadBytes, status)
              if (unwrapped !== null) {
                if (
                  unwrapped.outerErrorBytes &&
                  unwrapped.outerErrorBytes.byteLength > 0
                ) {
                  const err = decodeErrorDetails(unwrapped.outerErrorBytes)
                  if (err === null) {
                    hasNonBenignError = true
                  } else if (!err.isBenign) {
                    hasNonBenignError = true
                    pushPlannerErrParts(err.parts)
                  }
                }
                const execRes = resolveConsistentExecutionId(
                  metadataBytes,
                  unwrapped.outerMetadataBytes,
                )
                plannerExecIdValid = execRes.ok
                if (execRes.ok) {
                  plannerExecId = execRes.executionId
                }
                const pr = decodePlannerResponse(unwrapped.innerBytes)
                if (execRes.ok && pr !== null) {
                  decodedOk = true
                  plannerHasToolCalls =
                    pr.toolCalls.length > 0 || pr.nestedToolCalls.length > 0
                  hasPlannerContent =
                    pr.stopReason !== undefined ||
                    pr.response !== undefined ||
                    pr.modifiedResponse !== undefined ||
                    plannerHasToolCalls ||
                    pr.nestedOutputs.length > 0
                  if (!hasNonBenignError || hasPlannerContent) {
                    seenModel = true
                  }
                  stopReason = pr.stopReason
                } else {
                  rowUndecodable = true
                }
              } else {
                rowUndecodable = true
              }
            }

            const hasStructuredMalformed =
              status === STEP_STATUS.ERROR &&
              decodedOk &&
              stopReason === STOP_REASON.MALFORMED_FUNCTION_CALL

            if (hasNonBenignError || hasStructuredMalformed) {
              const errorText = errParts.join(' | ')
              if (
                errorText.length > 0 ||
                lastSignificant?.kind !== 'error' ||
                lastSignificant.errorText.length === 0
              ) {
                const preservedExecValid =
                  lastSignificant?.kind === 'error' &&
                  errorText.length === 0 &&
                  (!lastSignificant.executionIdValid ||
                    !plannerExecIdValid ||
                    plannerExecId !== lastSignificant.executionId)
                    ? false
                    : plannerExecIdValid
                const preservedExecId = preservedExecValid
                  ? plannerExecId
                  : undefined
                lastSignificant = {
                  kind: 'error',
                  idx,
                  stepType,
                  status,
                  ...(decodedOk && stopReason !== undefined
                    ? { stopReason }
                    : {}),
                  ...(hasStructuredMalformed
                    ? { structuredMalformedToolCall: true }
                    : {}),
                  ...(plannerHasMalformedEcho
                    ? { hasMalformedEcho: true }
                    : {}),
                  errorText,
                  ...(preservedExecId !== undefined
                    ? { executionId: preservedExecId }
                    : {}),
                  executionIdValid: preservedExecValid,
                  reachedModelAtStep: seenModel,
                }
              } else {
                if (
                  !plannerExecIdValid ||
                  plannerExecId !== lastSignificant.executionId
                ) {
                  lastSignificant.executionIdValid = false
                  lastSignificant.executionId = undefined
                }
                if (hasStructuredMalformed) {
                  lastSignificant.structuredMalformedToolCall = true
                }
                if (plannerHasMalformedEcho) {
                  lastSignificant.hasMalformedEcho = true
                }
                if (decodedOk && stopReason !== undefined) {
                  lastSignificant.stopReason = stopReason
                }
                lastSignificant.reachedModelAtStep = seenModel
              }
              sawInputSinceError = false
              lastIncompletePlanner = undefined
              latestPlannerTruncatedOrUndecodable = false
              continue
            }

            const sameInference =
              lastSignificant?.kind !== 'error' ||
              (!sawInputSinceError &&
                lastSignificant.executionIdValid &&
                plannerExecIdValid &&
                lastSignificant.executionId === plannerExecId)

            if (
              decodedOk &&
              !rowTruncated &&
              !hasNonBenignError &&
              status === STEP_STATUS.DONE &&
              stopReason !== undefined &&
              SAFE_PLANNER_STOP_REASONS.has(stopReason) &&
              !isToolCallPlannerStep(stopReason, plannerHasToolCalls ? 1 : 0) &&
              !plannerHasToolCalls
            ) {
              if (sameInference) {
                lastSignificant = {
                  kind: 'planner_done',
                  idx,
                  status,
                  stopReason,
                }
                lastIncompletePlanner = undefined
                latestPlannerTruncatedOrUndecodable = false
              }
            } else {
              if (rowTruncated || rowUndecodable) {
                latestPlannerTruncatedOrUndecodable = true
              }
              lastIncompletePlanner = {
                idx,
                stepType,
                status,
                ...(stopReason !== undefined ? { stopReason } : {}),
              }
            }
          }
          // Auxiliary steps (132, 38, 23, etc.) never clear a prior 17.
        }

        hasNewSteps = rowCount > 0
        reachedModel = seenModel
        if (rowLimitExceeded) {
          segmentState = 'truncated_or_undecodable'
          if (lastIncompletePlanner !== undefined) {
            lastSignificantStep = lastIncompletePlanner
          }
        } else if (lastSignificant?.kind === 'error') {
          let classified = classifyStepErrorPayload(
            lastSignificant.errorText,
            lastSignificant.reachedModelAtStep,
            lastSignificant.hasMalformedEcho === true,
          )
          if (
            lastSignificant.structuredMalformedToolCall &&
            (classified === undefined ||
              failureSpecificityRank(classified.kind) <
                failureSpecificityRank('malformed_tool_call'))
          ) {
            classified = {
              kind: 'malformed_tool_call',
              code: 'PROVIDER_ERROR',
              disposition: 'permanent',
              message: 'Antigravity model generated a malformed tool call',
            }
          }
          hiddenError = classified ?? {
            kind: 'unknown_step_error',
            code: 'PROVIDER_ERROR',
            disposition: 'permanent',
            message: 'Antigravity step failed (unclassified provider error)',
          }
          segmentState = 'error'
          lastSignificantStep = {
            idx: lastSignificant.idx,
            stepType: lastSignificant.stepType,
            status: lastSignificant.status,
            ...(lastSignificant.stopReason !== undefined
              ? { stopReason: lastSignificant.stopReason }
              : {}),
          }
        } else if (latestPlannerTruncatedOrUndecodable) {
          segmentState = 'truncated_or_undecodable'
          if (lastIncompletePlanner !== undefined) {
            lastSignificantStep = lastIncompletePlanner
          }
        } else if (lastSignificant?.kind === 'planner_done') {
          segmentState =
            lastIncompletePlanner !== undefined ? 'incomplete' : 'complete'
          lastSignificantStep = lastIncompletePlanner ?? {
            idx: lastSignificant.idx,
            stepType: STEP_TYPE.PLANNER_RESPONSE,
            status: lastSignificant.status,
            stopReason: lastSignificant.stopReason,
          }
        } else if (rowCount === 0) {
          segmentState = 'no_new_steps'
        } else {
          segmentState = 'incomplete'
          if (lastIncompletePlanner !== undefined) {
            lastSignificantStep = lastIncompletePlanner
          }
        }
      }
    }

    return {
      stamp: resolved.stamp,
      ...(maxContextTokens !== undefined ? { maxContextTokens } : {}),
      ...(estimatedTokensUsed !== undefined ? { estimatedTokensUsed } : {}),
      ...(hiddenError !== undefined ? { hiddenError } : {}),
      ...(segmentState !== undefined ? { segmentState } : {}),
      ...(cursors !== undefined ? { cursors } : {}),
      ...(hasNewSteps !== undefined ? { hasNewSteps } : {}),
      ...(reachedModel !== undefined ? { reachedModel } : {}),
      ...(lastSignificantStep !== undefined ? { lastSignificantStep } : {}),
    }
  } catch {
    return undefined
  } finally {
    if (inTx && db !== undefined) {
      try {
        db.exec('ROLLBACK')
      } catch {}
    }
    db?.close()
  }
}
