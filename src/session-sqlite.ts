/**
 * Bounded SQLite snapshot, schema, cursor, and step-row streaming primitives.
 * @module pi-agy-acp/session-sqlite
 */

import { DatabaseSync } from 'node:sqlite'
import { resolveSessionDbPath } from './session-artifacts.ts'
import {
  STEPS_1529_COLUMNS,
  decodeStepMetadata,
  unwrapStepPayload,
} from './trajectory-proof.ts'

export const EMPTY_BYTES = new Uint8Array(0)
export const DEFAULT_MAX_STEP_ROWS = 512
export const DEFAULT_MAX_STEP_PAYLOAD_BYTES = 262_144
export const MAX_PROOF_STEP_PAYLOAD_BYTES = 16 * 1024 * 1024
export const MAX_SEGMENT_TOTAL_BYTES = 32 * 1024 * 1024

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

export interface StreamedStepRow {
  readonly idx: number
  readonly stepType: number
  readonly status: number
  readonly metadataBytes: Uint8Array | null
  readonly errorDetailsBytes: Uint8Array | null
  readonly payloadBytes: Uint8Array
}

export function withReadSnapshotAt<T>(
  dbPath: string,
  stamp: string,
  onError: () => T,
  fn: (db: DatabaseSync, stamp: string, tables: Set<string>) => T,
): T {
  let db: DatabaseSync | undefined
  let inTx = false
  try {
    db = new DatabaseSync(dbPath, { readOnly: true, timeout: 250 })
    db.exec('BEGIN')
    inTx = true
    return fn(db, stamp, presentTables(db))
  } catch {
    return onError()
  } finally {
    if (inTx && db !== undefined) {
      try {
        db.exec('ROLLBACK')
      } catch {
        // Ignore rollback failure on closed/errored DB.
      }
    }
    db?.close()
  }
}

export function withReadSnapshot<T>(
  home: string,
  sessionId: string,
  onInvalidOrMissing: (kind: 'missing' | 'invalid') => T,
  onError: () => T,
  fn: (db: DatabaseSync, stamp: string, tables: Set<string>) => T,
): T {
  const resolved = resolveSessionDbPath(home, sessionId)
  if (resolved.kind !== 'ok') return onInvalidOrMissing(resolved.kind)
  return withReadSnapshotAt(resolved.dbPath, resolved.stamp, onError, fn)
}

export function presentTables(db: DatabaseSync): Set<string> {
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

export function stepsColumns(db: DatabaseSync): Set<string> {
  const rows = db.prepare('PRAGMA table_info(steps)').all() as Array<{
    name?: unknown
  }>
  const cols = new Set<string>()
  for (const row of rows) {
    if (typeof row.name === 'string') cols.add(row.name)
  }
  return cols
}

export function has1529StepsColumns(cols: ReadonlySet<string>): boolean {
  return STEPS_1529_COLUMNS.every((c) => cols.has(c))
}

export function hasProofTables(
  db: DatabaseSync,
  tables: ReadonlySet<string>,
): boolean {
  return (
    tables.has('steps') &&
    tables.has('gen_metadata') &&
    tables.has('executor_metadata') &&
    has1529StepsColumns(stepsColumns(db))
  )
}

export function asBytes(raw: unknown): Uint8Array | null {
  if (raw === null || raw === undefined) return null
  if (raw instanceof Uint8Array) return raw
  if (typeof raw === 'string') return Buffer.from(raw, 'utf8')
  return null
}

export function asInt(raw: unknown): number | undefined {
  return typeof raw === 'number' && Number.isSafeInteger(raw) ? raw : undefined
}

function readMaxIdx(
  db: DatabaseSync,
  tables: ReadonlySet<string>,
  table: 'gen_metadata' | 'steps' | 'executor_metadata',
): number | null {
  if (!tables.has(table)) return -1
  const row = db
    .prepare(`SELECT MAX(idx) AS maxIdx FROM ${table}`)
    .get() as { maxIdx?: unknown } | undefined
  if (row?.maxIdx === null || row?.maxIdx === undefined) return -1
  if (typeof row.maxIdx !== 'number' || !Number.isSafeInteger(row.maxIdx)) {
    return null
  }
  return row.maxIdx
}

export function readCursorsInTx(
  db: DatabaseSync,
  tables: ReadonlySet<string>,
): SessionCursors | null {
  const maxGen = readMaxIdx(db, tables, 'gen_metadata')
  if (maxGen === null) return null
  let nextMetaIdx = 0
  if (tables.has('gen_metadata') && maxGen !== -1) {
    const next = maxGen + 1
    if (!Number.isSafeInteger(next)) return null
    nextMetaIdx = Math.max(0, next)
  }
  const lastStepIdx = readMaxIdx(db, tables, 'steps')
  if (lastStepIdx === null) return null
  const lastExecMetaIdx = readMaxIdx(db, tables, 'executor_metadata')
  if (lastExecMetaIdx === null) return null
  return { nextMetaIdx, lastStepIdx, lastExecMetaIdx }
}

export function rowExistsAtIdx(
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

export function forEachBoundedSegmentStep(
  db: DatabaseSync,
  fromIdxInclusive: number,
  toIdxInclusive: number | undefined,
  visit: (row: StreamedStepRow) => boolean | void,
): { ok: true } | { ok: false; reason: 'truncated_or_undecodable' } {
  const upperBound = toIdxInclusive === undefined ? '' : 'AND idx <= ?'
  const stmt = db.prepare(`
    SELECT idx, step_type, status,
      length(CAST(metadata AS BLOB)) AS meta_len,
      substr(CAST(metadata AS BLOB), 1, ?) AS metadata,
      length(CAST(error_details AS BLOB)) AS err_len,
      substr(CAST(error_details AS BLOB), 1, ?) AS error_details,
      length(CAST(step_payload AS BLOB)) AS payload_len,
      substr(CAST(step_payload AS BLOB), 1, ?) AS step_payload
    FROM steps WHERE idx >= ? ${upperBound} ORDER BY idx ASC LIMIT ?
  `)
  const iter = stmt.iterate(
    MAX_PROOF_STEP_PAYLOAD_BYTES,
    MAX_PROOF_STEP_PAYLOAD_BYTES,
    MAX_PROOF_STEP_PAYLOAD_BYTES,
    fromIdxInclusive,
    ...(toIdxInclusive === undefined ? [] : [toIdxInclusive]),
    DEFAULT_MAX_STEP_ROWS + 1,
  )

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

export function resolveConsistentExecutionId(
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

export function resolveErrorStepExecutionId(
  row: StreamedStepRow,
): { ok: true; executionId?: string } | { ok: false } {
  const unwrapped =
    row.payloadBytes.byteLength > 0
      ? unwrapStepPayload(row.stepType, row.payloadBytes, row.status)
      : null
  return resolveConsistentExecutionId(
    row.metadataBytes,
    unwrapped?.outerMetadataBytes,
  )
}
