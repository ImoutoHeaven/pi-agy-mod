import assert from 'node:assert/strict'
import { test } from 'node:test'
import { spawnSync } from 'node:child_process'
import {
  existsSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  statSync,
  symlinkSync,
  utimesSync,
  writeFileSync,
} from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { DatabaseSync } from 'node:sqlite'
import { isContextOverflow, isRetryableAssistantError } from '@earendil-works/pi-ai'
import { prepareHome } from '../src/preflight.ts'
import {
  claimLiveSession,
  classifyFailure,
  classifyStepErrorPayload,
  extractContextWindowMetadata,
  formatSafeFailureDiagnostic,
  hasAnyLiveSessionOwner,
  isSessionLiveInOtherOwner,
  MAX_TOOLS_SIDECAR_BYTES,
  parseDurationSeconds,
  pruneDeadLiveMarkers,
  pruneStaleSessionArtifacts,
  readSessionCursors,
  readSessionToolsSidecar,
  readSessionTurnData,
  releaseLiveSession,
  removeSessionArtifacts,
  resolveSessionDbPath,
  resolveStepRollbackCursors,
  touchSessionDb,
  truncateSessionDb,
  writeSessionToolsSidecar,
} from '../src/session-db.ts'

function makeTempHome(t) {
  const root = mkdtempSync(join(tmpdir(), 'pi-session-db-'))
  t.after(() =>
    rmSync(root, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 }),
  )
  return root
}

function pbField(tagByte, payload) {
  return Uint8Array.from([tagByte, payload.length, ...payload])
}

function makeCtxBlob(maxVarintBytes, estVarintBytes = []) {
  const inner = Uint8Array.from([
    ...estVarintBytes,
    ...maxVarintBytes,
  ])
  return pbField(0x0a, pbField(0x4a, pbField(0x52, inner)))
}

const BLOB_512K = makeCtxBlob([0x20, 0x80, 0xa0, 0x1f])
const BLOB_128K = makeCtxBlob([0x20, 0x80, 0x80, 0x08])
const BLOB_BOTH = makeCtxBlob([0x20, 0x80, 0xa0, 0x1f], [0x08, 0xd2, 0x09])
const BLOB_ONLY_EST = makeCtxBlob([], [0x08, 0xd2, 0x09])
const BLOB_UNRELATED = Uint8Array.from([0x12, 0x01, 0x00])

test('parseDurationSeconds parses Go-style composite durations including micro signs and rejects invalid input', () => {
  assert.equal(parseDurationSeconds('32m51.529394773s'), 32 * 60 + 51.529394773)
  assert.equal(parseDurationSeconds('1971.5s'), 1971.5)
  assert.equal(parseDurationSeconds('500ms'), 0.5)
  assert.equal(parseDurationSeconds('250\u00b5s'), 0.00025)
  assert.equal(parseDurationSeconds('250\u03bcs'), 0.00025)
  assert.equal(parseDurationSeconds('1h2m3s'), 3723)
  assert.equal(parseDurationSeconds('1000000ns'), 0.001)
  assert.equal(parseDurationSeconds('0.25s'), 0.25)
  assert.equal(parseDurationSeconds(''), undefined)
  assert.equal(parseDurationSeconds('   '), undefined)
  assert.equal(parseDurationSeconds('abc'), undefined)
  assert.equal(parseDurationSeconds('5x'), undefined)
  assert.equal(parseDurationSeconds('-10s'), undefined)
})

test('classifyStepErrorPayload classifies QUOTA_EXHAUSTED in both JSON and proto-text formats', () => {
  const realJsonPayload = JSON.stringify({
    error: {
      code: 429,
      message: 'You have exhausted your capacity on this model.',
      status: 'RESOURCE_EXHAUSTED',
      details: [
        {
          '@type': 'type.googleapis.com/google.rpc.ErrorInfo',
          reason: 'QUOTA_EXHAUSTED',
          metadata: {
            quotaResetTimeStamp: '2026-11-22T18:30:00Z',
            quotaResetDelay: '32m51.529394773s',
          },
        },
        {
          '@type': 'type.googleapis.com/google.rpc.RetryInfo',
          retryDelay: '1971.5s',
        },
      ],
    },
  })
  const fromJson = classifyStepErrorPayload(realJsonPayload, false)
  assert.equal(fromJson?.kind, 'quota')
  assert.equal(fromJson?.code, 'QUOTA')
  assert.equal(fromJson?.resetTimestamp, '2026-11-22T18:30:00Z')
  assert.equal(fromJson?.retryAfterSeconds, 32 * 60 + 51.529394773)
  assert.match(fromJson?.message ?? '', /quota exceeded/i)
  assert.match(fromJson?.message ?? '', /2026-11-22T18:30:00Z/)

  const protoTextMicroSign =
    'details:{reason:QUOTA_EXHAUSTED metadata:{quotaResetTimeStamp:"2026-11-22T19:00:00Z" quotaResetDelay:"250\u00b5s"}}'
  const fromProto1 = classifyStepErrorPayload(protoTextMicroSign, false)
  assert.equal(fromProto1?.kind, 'quota')
  assert.equal(fromProto1?.code, 'QUOTA')
  assert.equal(fromProto1?.resetTimestamp, '2026-11-22T19:00:00Z')
  assert.equal(fromProto1?.retryAfterSeconds, 0.00025)

  const protoTextGreekMu =
    'details:{reason:QUOTA_EXHAUSTED retryDelay:250\u03bcs}'
  const fromProto2 = classifyStepErrorPayload(protoTextGreekMu, false)
  assert.equal(fromProto2?.kind, 'quota')
  assert.equal(fromProto2?.code, 'QUOTA')
  assert.equal(fromProto2?.retryAfterSeconds, 0.00025)

  const combinedQuota = classifyStepErrorPayload(
    'HTTP 429 RESOURCE_EXHAUSTED: QUOTA_EXHAUSTED',
    false,
  )
  assert.equal(combinedQuota?.kind, 'quota')
  assert.equal(combinedQuota?.code, 'QUOTA')

  const usageLimit = classifyStepErrorPayload(
    '5-hour usage limit reached',
    false,
  )
  assert.equal(usageLimit?.kind, 'quota')
  assert.equal(usageLimit?.code, 'QUOTA')

  const usageLimitWith429 = classifyStepErrorPayload(
    'HTTP 429 RESOURCE_EXHAUSTED: 5-hour usage limit reached',
    false,
  )
  assert.equal(usageLimitWith429?.kind, 'quota')
  assert.equal(usageLimitWith429?.code, 'QUOTA')

  const bareResourceExhausted = classifyStepErrorPayload(
    'RESOURCE_EXHAUSTED',
    false,
  )
  assert.equal(bareResourceExhausted?.kind, 'rate_limit')
  assert.equal(bareResourceExhausted?.code, 'RATE_LIMIT')

  const rateLimitReached = classifyStepErrorPayload(
    'rate limit reached',
    false,
  )
  assert.equal(rateLimitReached?.kind, 'rate_limit')
  assert.equal(rateLimitReached?.code, 'RATE_LIMIT')

  const modifiedRateLimit1 = classifyStepErrorPayload(
    'You have exceeded your current rate limit',
    false,
  )
  assert.equal(modifiedRateLimit1?.kind, 'rate_limit')
  assert.equal(modifiedRateLimit1?.code, 'RATE_LIMIT')

  const modifiedRateLimit2 = classifyStepErrorPayload(
    'HTTP 429: You exceeded your API rate limit',
    false,
  )
  assert.equal(modifiedRateLimit2?.kind, 'rate_limit')
  assert.equal(modifiedRateLimit2?.code, 'RATE_LIMIT')

  const modifiedRateLimit3 = classifyStepErrorPayload(
    'HTTP 429: You exceeded your per-minute rate limit',
    false,
  )
  assert.equal(modifiedRateLimit3?.kind, 'rate_limit')
  assert.equal(modifiedRateLimit3?.code, 'RATE_LIMIT')

  // Confirmed context window limits classify as CONTEXT_WINDOW_EXCEEDED; generic "token limit" does not.
  const ctxLimit = classifyStepErrorPayload('context window limit reached', false)
  assert.equal(ctxLimit?.kind, 'context_window')
  assert.equal(ctxLimit?.code, 'CONTEXT_WINDOW_EXCEEDED')
  const tokLimit = classifyStepErrorPayload('token limit reached', false)
  assert.equal(tokLimit?.kind, 'unknown_step_error')
  assert.equal(tokLimit?.code, 'PROVIDER_ERROR')

  // RPM "quota metric" rate-limit errors must not misclassify as QUOTA.
  const rpmQuotaMetric = classifyStepErrorPayload(
    "HTTP 429 RESOURCE_EXHAUSTED: Quota exceeded for quota metric 'Generate Content API requests per minute'",
    false,
  )
  assert.equal(rpmQuotaMetric?.kind, 'rate_limit')
  assert.equal(rpmQuotaMetric?.code, 'RATE_LIMIT')
})

test('classifyStepErrorPayload classifies both INVALID_THINKING_SIGNATURE variants and marks needsRebuild', () => {
  const variant1 =
    'HTTP 400: messages.3.content.0.thinking.signature: Field required'
  assert.deepEqual(classifyStepErrorPayload(variant1, false), {
    kind: 'invalid_thinking_signature',
    code: 'PROVIDER_ERROR',
    disposition: 'stale_session',
    needsRebuild: true,
    poisonedSignature: true,
    message:
      'Antigravity rejected an invalid thinking signature; rebuilding session on the next turn',
  })

  const variant2 =
    'Bad request: messages.12.content.4: Invalid `signature` in `thinking` block'
  assert.deepEqual(classifyStepErrorPayload(variant2, true), {
    kind: 'invalid_thinking_signature',
    code: 'PROVIDER_ERROR',
    disposition: 'stale_session',
    needsRebuild: true,
    poisonedSignature: true,
    message:
      'Antigravity rejected an invalid thinking signature; rebuilding session on the next turn',
  })
})

test('classifyStepErrorPayload classifies structured 429/RESOURCE_EXHAUSTED and 404/NOT_FOUND without false positives on bare numbers', () => {
  const rateJson = '{"error":{"code":429,"status":"RESOURCE_EXHAUSTED","retryDelay":"12.5s"}}'
  const rateRes = classifyStepErrorPayload(rateJson, false)
  assert.equal(rateRes?.kind, 'rate_limit')
  assert.equal(rateRes?.code, 'RATE_LIMIT')
  assert.equal(rateRes?.retryAfterSeconds, 12.5)

  assert.equal(
    classifyStepErrorPayload('upstream failed: HTTP 429 Too Many Requests', false)?.kind,
    'rate_limit',
  )
  assert.equal(
    classifyStepErrorPayload('request rejected (code 429)', false)?.kind,
    'rate_limit',
  )

  assert.deepEqual(
    classifyStepErrorPayload('upstream failed: HTTP 404 NOT_FOUND', false),
    {
      kind: 'model_not_found',
      code: 'UNKNOWN_MODEL',
      disposition: 'permanent',
      message: 'Antigravity model is unavailable (404 NOT_FOUND)',
    },
  )
  assert.deepEqual(
    classifyStepErrorPayload('{"code": 404, "message": "stream gone"}', true),
    {
      kind: 'transient_not_found',
      code: 'SERVER',
      disposition: 'transient',
      message:
        'Antigravity upstream stream returned 404 after reaching the model',
    },
  )
  assert.equal(
    classifyStepErrorPayload('upstream error (code 404)', true)?.kind,
    'transient_not_found',
  )

  // Bare 404 / 429 in UUIDs, trace IDs, or transient EOF messages must NOT misclassify as 404/429.
  assert.equal(
    classifyStepErrorPayload(
      'API error (attempt 1): request failed: EOF trace_id=550e8400-e29b-404d-a429-446655440000',
      false,
    )?.kind,
    'network_error',
  )
  assert.equal(
    classifyStepErrorPayload('request_id=req_429_404_ok internal error', true)?.kind,
    'unknown_step_error',
  )
  assert.equal(classifyStepErrorPayload('', false), undefined)
})

test('classifyStepErrorPayload classifies INVALID_ARGUMENT (code 400) image and request failures without matching bare 400', () => {
  const corruptPngPayload =
    'Agent execution terminated due to error. INVALID_ARGUMENT (code 400): Unable to process input image. HTTP 400 Bad Request'
  assert.deepEqual(classifyStepErrorPayload(corruptPngPayload, false), {
    kind: 'invalid_image',
    code: 'INVALID_REQUEST',
    disposition: 'permanent',
    message:
      'Antigravity rejected the request (400 INVALID_ARGUMENT): Unable to process input image',
  })

  assert.deepEqual(
    classifyStepErrorPayload('{"error":{"code":400,"status":"INVALID_ARGUMENT"}}', true),
    {
      kind: 'invalid_request',
      code: 'INVALID_REQUEST',
      disposition: 'permanent',
      message: 'Antigravity rejected the request (400 INVALID_ARGUMENT)',
    },
  )

  // Invalid thinking signature (HTTP 400) must still take precedence over generic invalid_request.
  assert.equal(
    classifyStepErrorPayload(
      'HTTP 400: messages.1.content.0.thinking.signature: Field required',
      false,
    )?.kind,
    'invalid_thinking_signature',
  )

  // Bare 400 in identifiers must not false-positive as invalid_request.
  assert.equal(
    classifyStepErrorPayload('trace_id=req_400_ok transient EOF', false)?.kind,
    'network_error',
  )
})

test('classifyStepErrorPayload classifies hidden 400 context overflow, 401/UNAUTHENTICATED, 403/PERMISSION_DENIED, and overload messages accurately', () => {
  const hiddenOverflow = classifyStepErrorPayload(
    JSON.stringify({
      error: {
        code: 400,
        status: 'INVALID_ARGUMENT',
        message: 'Input exceeds the maximum number of tokens (1048576).',
      },
    }),
    false,
  )
  assert.equal(hiddenOverflow?.kind, 'context_window')
  assert.equal(hiddenOverflow?.code, 'CONTEXT_WINDOW_EXCEEDED')
  assert.equal(hiddenOverflow?.disposition, 'context_overflow')
  assert.match(hiddenOverflow?.message ?? '', /^context_length_exceeded:/)
  assert.doesNotMatch(hiddenOverflow?.message ?? '', /1048576/)

  // Context overflow mentioning "capacity" must classify as CONTEXT_WINDOW_EXCEEDED, not RATE_LIMIT.
  const ctxCapacity = classifyStepErrorPayload(
    'Input exceeds context window capacity',
    false,
  )
  assert.equal(ctxCapacity?.kind, 'context_window')
  assert.equal(ctxCapacity?.code, 'CONTEXT_WINDOW_EXCEEDED')

  // Deadline timeout mentioning "context" must not misclassify as context overflow.
  assert.equal(
    classifyStepErrorPayload('context deadline exceeded', false)?.kind,
    'timeout',
  )

  const auth401 = classifyStepErrorPayload(
    '{"error":{"code":401,"status":"UNAUTHENTICATED","message":"Invalid credentials"}}',
    false,
  )
  assert.equal(auth401?.kind, 'auth')
  assert.equal(auth401?.code, 'AUTH')
  assert.match(auth401?.message ?? '', /agy acp --login/)

  const perm403 = classifyStepErrorPayload(
    JSON.stringify({
      error: {
        code: 403,
        status: 'PERMISSION_DENIED',
        message: 'Account is not enabled for this preview model.',
      },
    }),
    false,
  )
  assert.equal(perm403?.kind, 'permission_denied')
  assert.equal(perm403?.code, 'PERMISSION_DENIED')
  assert.equal(perm403?.disposition, 'permanent')
  assert.doesNotMatch(perm403?.message ?? '', /preview model/)

  const overloaded = classifyStepErrorPayload(
    'upstream backend overloaded, please retry shortly',
    false,
  )
  assert.equal(overloaded?.kind, 'rate_limit')
  assert.equal(overloaded?.code, 'RATE_LIMIT')
  assert.doesNotMatch(overloaded?.message ?? '', /429 RESOURCE_EXHAUSTED/)
  assert.match(overloaded?.message ?? '', /overloaded|capacity/i)

  // Bare 401/403 in identifiers must not false-positive as auth/permission_denied.
  assert.equal(
    classifyStepErrorPayload('trace_id=req_401_403_ok transient EOF', false)?.kind,
    'network_error',
  )
})

test('readSessionCursors and readSessionTurnData handle missing DBs, idx=0 steps, BLOB/TEXT payloads, and stamp gating', (t) => {
  const home = makeTempHome(t)
  assert.deepEqual(readSessionCursors(home, 'missing'), {
    nextMetaIdx: 0,
    lastStepIdx: -1,
    lastExecMetaIdx: -1,
  })
  assert.equal(
    readSessionTurnData(home, 'missing', { metaFloorIdx: 0 }),
    undefined,
  )

  const convDir = join(home, 'agy', 'conversations')
  mkdirSync(convDir, { recursive: true })
  const dbPath = join(convDir, 'sess-1.db')
  const db = new DatabaseSync(dbPath)
  t.after(() => {
    try {
      db.close()
    } catch {}
  })
  db.exec(`
    PRAGMA journal_mode=WAL;
    CREATE TABLE gen_metadata (idx integer PRIMARY KEY, data blob);
    CREATE TABLE steps (idx integer PRIMARY KEY, step_type integer NOT NULL, step_payload blob);
  `)

  // Empty tables yield initial cursors (nextMetaIdx = 0, lastStepIdx = -1, lastExecMetaIdx = -1).
  assert.deepEqual(readSessionCursors(home, 'sess-1'), {
    nextMetaIdx: 0,
    lastStepIdx: -1,
    lastExecMetaIdx: -1,
  })

  // Step at idx = 0 (TEXT payload) must be caught when lastStepIdx = -1.
  db.prepare('INSERT INTO gen_metadata (idx, data) VALUES (?, ?)').run(0, BLOB_BOTH)
  db.prepare(
    'INSERT INTO steps (idx, step_type, step_payload) VALUES (?, ?, ?)',
  ).run(0, 17, '{"reason":"QUOTA_EXHAUSTED","quotaResetDelay":"500ms"}')

  const first = readSessionTurnData(home, 'sess-1', {
    metaFloorIdx: 0,
    turnMetaFloorIdx: 0,
    lastStepIdx: -1,
    checkStepsError: true,
  })
  assert.equal(first?.maxContextTokens, 512_000)
  assert.equal(first?.estimatedTokensUsed, 1234)
  assert.equal(first?.hiddenError?.kind, 'quota')
  assert.equal(first?.hiddenError?.retryAfterSeconds, 0.5)
  assert.equal(typeof first?.stamp, 'string')

  // Unchanged stamp skips opening SQLite and returns { unchanged: true, stamp }.
  const gated = readSessionTurnData(home, 'sess-1', {
    metaFloorIdx: 0,
    turnMetaFloorIdx: 0,
    ifChangedSince: first.stamp,
  })
  assert.deepEqual(gated, { unchanged: true, stamp: first.stamp })

  // Proof that stamp gate skips opening SQLite even on an unreadable/corrupt file.
  const corruptPath = join(convDir, 'corrupt-gated.db')
  writeFileSync(corruptPath, 'not-a-sqlite-file')
  const corruptResolved = resolveSessionDbPath(home, 'corrupt-gated')
  assert.equal(corruptResolved.kind, 'ok')
  assert.deepEqual(
    readSessionTurnData(home, 'corrupt-gated', {
      metaFloorIdx: 0,
      ifChangedSince: corruptResolved.stamp,
    }),
    { unchanged: true, stamp: corruptResolved.stamp },
  )
  assert.equal(
    readSessionTurnData(home, 'corrupt-gated', { metaFloorIdx: 0 }),
    undefined,
  )

  // Subsequent writes advance cursors and test BLOB payload + reachedModel distinction.
  assert.deepEqual(readSessionCursors(home, 'sess-1'), {
    nextMetaIdx: 1,
    lastStepIdx: 0,
    lastExecMetaIdx: -1,
  })
  db.prepare(
    'INSERT INTO steps (idx, step_type, step_payload) VALUES (?, ?, ?)',
  ).run(1, 15, Buffer.from('model output', 'utf8'))
  db.prepare(
    'INSERT INTO steps (idx, step_type, step_payload) VALUES (?, ?, ?)',
  ).run(2, 17, Buffer.from('upstream HTTP 404 NOT_FOUND', 'utf8'))

  const afterModel = readSessionTurnData(home, 'sess-1', {
    metaFloorIdx: 0,
    lastStepIdx: 0,
    checkStepsError: true,
  })
  assert.equal(afterModel?.hiddenError?.kind, 'transient_not_found')
  assert.equal(afterModel?.hiddenError?.code, 'SERVER')

  // Retried step_type = 17 followed by step_type = 15 yields no hiddenError.
  db.prepare(
    'INSERT INTO steps (idx, step_type, step_payload) VALUES (?, ?, ?)',
  ).run(3, 15, Buffer.from('recovered reply', 'utf8'))
  const recovered = readSessionTurnData(home, 'sess-1', {
    metaFloorIdx: 0,
    lastStepIdx: 0,
    checkStepsError: true,
  })
  assert.equal(recovered?.hiddenError, undefined)
  db.close()
})

test('readSessionTurnData bounds gen_metadata scan with LIMIT and resolves dual floors in one pass', (t) => {
  const home = makeTempHome(t)
  const convDir = join(home, 'agy', 'conversations')
  mkdirSync(convDir, { recursive: true })
  const db = new DatabaseSync(join(convDir, 'bounded.db'))
  t.after(() => {
    try {
      db.close()
    } catch {}
  })
  db.exec('CREATE TABLE gen_metadata (idx integer PRIMARY KEY, data blob);')
  const insert = db.prepare('INSERT INTO gen_metadata (idx, data) VALUES (?, ?)')

  // Row 1 holds maxContextTokens; rows 2..70 are unrelated; row 70 is outside default 64-row lookback from row 1.
  insert.run(1, BLOB_128K)
  Array.from({ length: 69 }, (_, i) => i + 2).forEach((idx) => {
    insert.run(idx, BLOB_UNRELATED)
  })

  const boundedDefault = readSessionTurnData(home, 'bounded', {
    metaFloorIdx: 0,
  })
  assert.equal(boundedDefault?.maxContextTokens, undefined)

  const boundedWide = readSessionTurnData(home, 'bounded', {
    metaFloorIdx: 0,
    maxMetaRows: 70,
  })
  assert.equal(boundedWide?.maxContextTokens, 131_072)

  // Dual floors: row 71 has maxContextTokens (for modelFloor=71), row 72 has only estimatedTokensUsed (for turnFloor=72).
  insert.run(71, BLOB_512K)
  insert.run(72, BLOB_ONLY_EST)
  const dual = readSessionTurnData(home, 'bounded', {
    metaFloorIdx: 71,
    turnMetaFloorIdx: 72,
  })
  assert.equal(dual?.maxContextTokens, 512_000)
  assert.equal(dual?.estimatedTokensUsed, 1234)
  db.close()
})

test('resolveSessionDbPath rejects -journal symlinks/dirs and artifact cleanup handles -journal and annotations', (t) => {
  const home = makeTempHome(t)
  const convDir = join(home, 'agy', 'conversations')
  const outside = join(home, 'outside')
  mkdirSync(convDir, { recursive: true })
  mkdirSync(outside, { recursive: true })

  const seedDb = (name) => {
    const db = new DatabaseSync(join(convDir, `${name}.db`))
    db.exec('CREATE TABLE gen_metadata (idx integer PRIMARY KEY, data blob);')
    db.prepare('INSERT INTO gen_metadata (idx, data) VALUES (?, ?)').run(1, BLOB_512K)
    db.close()
  }

  seedDb('sym-journal')
  const extJournal = join(outside, 'ext.db-journal')
  writeFileSync(extJournal, '')
  let createdFileSymlink = true
  try {
    symlinkSync(extJournal, join(convDir, 'sym-journal.db-journal'))
  } catch (error) {
    if (process.platform === 'win32' && error?.code === 'EPERM') {
      createdFileSymlink = false
    } else {
      throw error
    }
  }
  if (createdFileSymlink) {
    assert.equal(resolveSessionDbPath(home, 'sym-journal').kind, 'invalid')
    assert.equal(readSessionCursors(home, 'sym-journal'), null)
    assert.equal(
      readSessionTurnData(home, 'sym-journal', { metaFloorIdx: 0 }),
      undefined,
    )
  }

  seedDb('dir-journal')
  mkdirSync(join(convDir, 'dir-journal.db-journal'))
  assert.equal(resolveSessionDbPath(home, 'dir-journal').kind, 'invalid')
  assert.equal(readSessionCursors(home, 'dir-journal'), null)

  // removeSessionArtifacts cleans -journal and annotations/<sessionId>.pbtxt, scoped to sessionId.
  const targetFiles = [
    'agy/conversations/clean-me.db',
    'agy/conversations/clean-me.db-wal',
    'agy/conversations/clean-me.db-shm',
    'agy/conversations/clean-me.db-journal',
    'agy/brain/clean-me/note.md',
    'agy/annotations/clean-me.pbtxt',
  ]
  const keepFiles = [
    'agy/conversations/keep-me.db-journal',
    'agy/annotations/keep-me.pbtxt',
  ]
  ;[...targetFiles, ...keepFiles].forEach((rel) => {
    const full = join(home, rel)
    mkdirSync(join(full, '..'), { recursive: true })
    writeFileSync(full, rel)
  })
  removeSessionArtifacts(home, 'clean-me')
  targetFiles.forEach((rel) => {
    assert.equal(existsSync(join(home, rel)), false, rel)
  })
  keepFiles.forEach((rel) => {
    assert.equal(existsSync(join(home, rel)), true, rel)
  })

  // Symlinked annotations directory must never be traversed.
  const extAnnotations = join(home, 'ext-annotations')
  mkdirSync(extAnnotations, { recursive: true })
  writeFileSync(join(extAnnotations, 'linked.pbtxt'), 'keep')
  rmSync(join(home, 'agy', 'annotations'), { recursive: true, force: true })
  symlinkSync(extAnnotations, join(home, 'agy', 'annotations'), 'junction')
  removeSessionArtifacts(home, 'linked')
  assert.equal(readFileSync(join(extAnnotations, 'linked.pbtxt'), 'utf8'), 'keep')

  // prepareHome cleans annotations and conversation_summaries.db-journal on startup.
  rmSync(join(home, 'agy', 'annotations'), { recursive: true, force: true })
  mkdirSync(join(home, 'agy', 'annotations'), { recursive: true })
  writeFileSync(join(home, 'agy', 'annotations', 'stale.pbtxt'), 'stale')
  writeFileSync(join(home, 'agy', 'conversation_summaries.db-journal'), 'stale')
  prepareHome(home, join(home, 'no-user-auth'))
  assert.equal(existsSync(join(home, 'agy', 'annotations', 'stale.pbtxt')), false)
  assert.equal(
    existsSync(join(home, 'agy', 'conversation_summaries.db-journal')),
    false,
  )
  assert.equal(extractContextWindowMetadata(BLOB_512K)?.maxContextTokens, 512_000)
})

test('classifyStepErrorPayload classifies 5xx/UNAVAILABLE server errors and short-window 429 soft-quota messages accurately', () => {
  const err503 = classifyStepErrorPayload(
    'UNAVAILABLE (code 503): Service temporarily unavailable',
    false,
  )
  assert.equal(err503?.kind, 'server_unavailable')
  assert.equal(err503?.code, 'SERVER')
  assert.match(err503?.message ?? '', /503 UNAVAILABLE/)

  const err503Capacity = classifyStepErrorPayload(
    'UNAVAILABLE (code 503): No capacity available for model gemini-4-hydrogen-xhigh retryDelay:"42s"',
    false,
  )
  assert.equal(err503Capacity?.kind, 'rate_limit')
  assert.equal(err503Capacity?.code, 'RATE_LIMIT')
  assert.equal(err503Capacity?.retryAfterSeconds, 42)
  assert.match(err503Capacity?.message ?? '', /503 UNAVAILABLE/)
  assert.match(err503Capacity?.message ?? '', /retry in 42s/)

  const err500Json = classifyStepErrorPayload(
    JSON.stringify({
      error: {
        code: 500,
        status: 'INTERNAL',
        message: 'Internal error encountered.',
        details: [{ retryDelay: '8s' }],
      },
    }),
    false,
  )
  assert.equal(err500Json?.kind, 'server_unavailable')
  assert.equal(err500Json?.code, 'SERVER')
  assert.equal(err500Json?.retryAfterSeconds, 8)
  assert.match(err500Json?.message ?? '', /500 INTERNAL/)

  const badGateway = classifyStepErrorPayload('upstream BAD_GATEWAY', false)
  assert.equal(badGateway?.kind, 'server_unavailable')
  assert.match(badGateway?.message ?? '', /502 BAD_GATEWAY/)

  const gatewayTimeout = classifyStepErrorPayload('upstream GATEWAY_TIMEOUT', false)
  assert.equal(gatewayTimeout?.kind, 'server_unavailable')
  assert.match(gatewayTimeout?.message ?? '', /504 GATEWAY_TIMEOUT/)

  const deadlineExceeded = classifyStepErrorPayload('DEADLINE_EXCEEDED', false)
  assert.equal(deadlineExceeded?.kind, 'server_unavailable')
  assert.match(deadlineExceeded?.message ?? '', /504 DEADLINE_EXCEEDED/)

  // Bare 500/503 in identifiers and lowercase text must not false-positive as server_unavailable.
  assert.equal(
    classifyStepErrorPayload('trace_id=550e8400-e29b-503d-a500-446655440000', false)?.kind,
    'unknown_step_error',
  )
  assert.equal(
    classifyStepErrorPayload('service unavailable in background worker', false)?.kind,
    'unknown_step_error',
  )
  assert.equal(
    classifyStepErrorPayload('deadline_exceeded while reading cache', false)?.kind,
    'unknown_step_error',
  )

  // Short-window 429 mentioning "quota" without hard quota/reset metadata classifies as retryable rate_limit.
  const short429 = classifyStepErrorPayload(
    '{"error":{"code":429,"status":"RESOURCE_EXHAUSTED","message":"Quota exceeded, please retry shortly","details":[{"retryDelay":"15s"}]}}',
    false,
  )
  assert.equal(short429?.kind, 'rate_limit')
  assert.equal(short429?.code, 'RATE_LIMIT')
  assert.equal(short429?.retryAfterSeconds, 15)

  // Concurrent-request 429 mentioning "quota" classifies as rate_limit.
  const concurrent429 = classifyStepErrorPayload(
    'HTTP 429: Quota exceeded for concurrent requests',
    false,
  )
  assert.equal(concurrent429?.kind, 'rate_limit')
  assert.equal(concurrent429?.code, 'RATE_LIMIT')

  // Long-window 429 with quotaResetTimeStamp remains non-retryable QUOTA.
  const longQuota = classifyStepErrorPayload(
    '{"error":{"code":429,"status":"RESOURCE_EXHAUSTED","message":"Quota exceeded","details":[{"quotaResetTimeStamp":"2026-12-09T18:00:00Z","retryDelay":"15s"}]}}',
    false,
  )
  assert.equal(longQuota?.kind, 'quota')
  assert.equal(longQuota?.code, 'QUOTA')
})

test('truncateSessionDb truncates steps, gen_metadata, and executor_metadata atomically and fails closed on invalid input', (t) => {
  const home = makeTempHome(t)
  const convDir = join(home, 'agy', 'conversations')
  mkdirSync(convDir, { recursive: true })
  const dbPath = join(convDir, 'forked-1.db')
  const db = new DatabaseSync(dbPath)
  db.exec(`
    PRAGMA journal_mode=WAL;
    CREATE TABLE steps (idx integer PRIMARY KEY, step_type integer NOT NULL, step_payload blob);
    CREATE TABLE gen_metadata (idx integer PRIMARY KEY, data blob);
    CREATE TABLE executor_metadata (idx integer PRIMARY KEY, data blob);
  `)
  for (let i = 0; i < 6; i++) {
    db.prepare('INSERT INTO steps (idx, step_type, step_payload) VALUES (?, ?, ?)').run(i, 15, Buffer.from(`s${i}`))
  }
  for (let i = 0; i < 4; i++) {
    db.prepare('INSERT INTO gen_metadata (idx, data) VALUES (?, ?)').run(i, Buffer.from(`g${i}`))
  }
  for (let i = 0; i < 3; i++) {
    db.prepare('INSERT INTO executor_metadata (idx, data) VALUES (?, ?)').run(i, Buffer.from(`e${i}`))
  }
  db.close()

  assert.deepEqual(readSessionCursors(home, 'forked-1'), {
    nextMetaIdx: 4,
    lastStepIdx: 5,
    lastExecMetaIdx: 2,
  })

  // Reject negative/out-of-range cursors and missing DBs fail-closed.
  assert.equal(
    truncateSessionDb(home, 'forked-1', { lastStepIdx: -2, lastGenMetaIdx: 1, lastExecMetaIdx: 0 }),
    false,
  )
  assert.equal(
    truncateSessionDb(home, 'missing', { lastStepIdx: 1, lastGenMetaIdx: 0, lastExecMetaIdx: 0 }),
    false,
  )
  assert.equal(
    truncateSessionDb(home, '../escape', { lastStepIdx: 1, lastGenMetaIdx: 0, lastExecMetaIdx: 0 }),
    false,
  )

  // Truncate back to inclusive checkpoint cursors.
  assert.equal(
    truncateSessionDb(home, 'forked-1', { lastStepIdx: 2, lastGenMetaIdx: 1, lastExecMetaIdx: 0 }),
    true,
  )
  assert.deepEqual(readSessionCursors(home, 'forked-1'), {
    nextMetaIdx: 2,
    lastStepIdx: 2,
    lastExecMetaIdx: 0,
  })
})

test('pruneStaleSessionArtifacts removes only aged session DBs and preserves recent sessions and conversation_summaries.db', (t) => {
  const home = makeTempHome(t)
  const convDir = join(home, 'agy', 'conversations')
  const brainOld = join(home, 'agy', 'brain', 'old-sess')
  const brainNew = join(home, 'agy', 'brain', 'new-sess')
  const annDir = join(home, 'agy', 'annotations')
  mkdirSync(convDir, { recursive: true })
  mkdirSync(brainOld, { recursive: true })
  mkdirSync(brainNew, { recursive: true })
  mkdirSync(annDir, { recursive: true })

  const oldDb = join(convDir, 'old-sess.db')
  const newDb = join(convDir, 'new-sess.db')
  const summariesDb = join(home, 'agy', 'conversation_summaries.db')
  writeFileSync(oldDb, 'old')
  writeFileSync(`${oldDb}-wal`, 'old-wal')
  writeFileSync(join(brainOld, 'note.md'), 'old')
  writeFileSync(join(annDir, 'old-sess.pbtxt'), 'old')
  writeFileSync(newDb, 'new')
  writeFileSync(join(brainNew, 'note.md'), 'new')
  writeFileSync(join(annDir, 'new-sess.pbtxt'), 'new')
  writeFileSync(summariesDb, 'summaries')

  const nowMs = Date.now()
  const tenDaysAgo = new Date(nowMs - 10 * 24 * 60 * 60 * 1000)
  const oneHourAgo = new Date(nowMs - 60 * 60 * 1000)
  utimesSync(oldDb, tenDaysAgo, tenDaysAgo)
  utimesSync(`${oldDb}-wal`, tenDaysAgo, tenDaysAgo)
  utimesSync(newDb, oneHourAgo, oneHourAgo)
  utimesSync(summariesDb, tenDaysAgo, tenDaysAgo)

  pruneStaleSessionArtifacts(home, 7 * 24 * 60 * 60 * 1000, nowMs)

  assert.equal(existsSync(oldDb), false)
  assert.equal(existsSync(`${oldDb}-wal`), false)
  assert.equal(existsSync(brainOld), false)
  assert.equal(existsSync(join(annDir, 'old-sess.pbtxt')), false)
  assert.equal(existsSync(newDb), true)
  assert.equal(existsSync(brainNew), true)
  assert.equal(existsSync(join(annDir, 'new-sess.pbtxt')), true)
  assert.equal(existsSync(summariesDb), true)
})

test('touchSessionDb refreshes mtime, pruneStaleSessionArtifacts honors preserveIds, and symlinks/junctions fail closed', (t) => {
  const home = makeTempHome(t)
  const convDir = join(home, 'agy', 'conversations')
  mkdirSync(convDir, { recursive: true })
  const dbPath = join(convDir, 'reused-1.db')
  const preservedDb = join(convDir, 'pinned-1.db')
  const expiredDb = join(convDir, 'expired-1.db')
  writeFileSync(dbPath, 'data')
  writeFileSync(preservedDb, 'pinned')
  writeFileSync(expiredDb, 'expired')

  const nowMs = Date.now()
  const tenDaysAgo = new Date(nowMs - 10 * 24 * 60 * 60 * 1000)
  utimesSync(dbPath, tenDaysAgo, tenDaysAgo)
  utimesSync(preservedDb, tenDaysAgo, tenDaysAgo)
  utimesSync(expiredDb, tenDaysAgo, tenDaysAgo)

  assert.equal(touchSessionDb(home, 'missing'), false)
  assert.equal(touchSessionDb(home, '../escape'), false)
  assert.equal(touchSessionDb(home, 'reused-1', new Date(Number.NaN)), false)
  assert.equal(touchSessionDb(home, 'reused-1', new Date(nowMs)), true)

  pruneStaleSessionArtifacts(
    home,
    7 * 24 * 60 * 60 * 1000,
    nowMs,
    new Set(['pinned-1']),
  )
  assert.equal(existsSync(dbPath), true, 'touched DB must survive stale pruning')
  assert.equal(existsSync(preservedDb), true, 'preserveIds DB must survive stale pruning')
  assert.equal(existsSync(expiredDb), false, 'unpreserved aged DB must be pruned')

  // Reject junctioned/symlinked conversations directory unconditionally (works on unprivileged Windows).
  const junctionHome = makeTempHome(t)
  const outsideDir = makeTempHome(t)
  const outsideDb = join(outsideDir, 'outside-1.db')
  writeFileSync(outsideDb, 'outside')
  utimesSync(outsideDb, tenDaysAgo, tenDaysAgo)
  const outsideMtimeBefore = statSync(outsideDb).mtimeMs
  mkdirSync(join(junctionHome, 'agy'), { recursive: true })
  symlinkSync(
    outsideDir,
    join(junctionHome, 'agy', 'conversations'),
    process.platform === 'win32' ? 'junction' : 'dir',
  )
  assert.equal(touchSessionDb(junctionHome, 'outside-1', new Date(nowMs)), false)
  assert.equal(
    statSync(outsideDb).mtimeMs,
    outsideMtimeBefore,
    'junctioned target mtime must stay untouched',
  )

  // Also reject direct file symlinks when permitted by the host.
  const external = join(home, 'external.db')
  writeFileSync(external, 'external')
  utimesSync(external, tenDaysAgo, tenDaysAgo)
  const externalMtimeBefore = statSync(external).mtimeMs
  const linked = join(convDir, 'linked-1.db')
  try {
    symlinkSync(external, linked)
  } catch (err) {
    if (process.platform === 'win32' && err?.code === 'EPERM') return
    throw err
  }
  assert.equal(touchSessionDb(home, 'linked-1', new Date(nowMs)), false)
  assert.equal(
    statSync(external).mtimeMs,
    externalMtimeBefore,
    'symlinked target mtime must stay untouched',
  )
})

test('writeSessionToolsSidecar and readSessionToolsSidecar validate schema, size limit, containment, and symlinks', (t) => {
  const home = makeTempHome(t)
  const validTools = [
    { name: 'read', description: 'Read file', inputSchema: { type: 'object', properties: {} } },
  ]
  assert.equal(writeSessionToolsSidecar(home, 'sess-tools', validTools), true)
  assert.deepEqual(readSessionToolsSidecar(home, 'sess-tools'), validTools)

  // ifChanged avoids rewriting identical content.
  const sidecarPath = join(home, 'agy', 'conversations', 'sess-tools.tools.json')
  const inoBefore = statSync(sidecarPath, { bigint: true }).ino
  assert.equal(writeSessionToolsSidecar(home, 'sess-tools', validTools), true)
  assert.equal(statSync(sidecarPath, { bigint: true }).ino, inoBefore)

  // Invalid sessionIds and invalid tool arrays fail closed.
  assert.equal(writeSessionToolsSidecar(home, '../bad', validTools), false)
  assert.equal(readSessionToolsSidecar(home, '../bad'), undefined)
  assert.equal(
    writeSessionToolsSidecar(home, 'bad-tools', [{ name: '', description: 'x', inputSchema: {} }]),
    false,
  )
  writeFileSync(
    join(home, 'agy', 'conversations', 'corrupt-item.tools.json'),
    JSON.stringify([{ name: '', description: 'empty', inputSchema: {} }]),
  )
  assert.equal(readSessionToolsSidecar(home, 'corrupt-item'), undefined)

  // > 8 MiB sidecar is rejected.
  writeFileSync(
    join(home, 'agy', 'conversations', 'huge.tools.json'),
    ' '.repeat(MAX_TOOLS_SIDECAR_BYTES + 1),
  )
  assert.equal(readSessionToolsSidecar(home, 'huge'), undefined)

  // Junctioned conversations dir fails closed on write and read.
  const jHome = makeTempHome(t)
  const outsideDir = makeTempHome(t)
  writeFileSync(join(outsideDir, 'ext.tools.json'), JSON.stringify(validTools))
  mkdirSync(join(jHome, 'agy'), { recursive: true })
  symlinkSync(
    outsideDir,
    join(jHome, 'agy', 'conversations'),
    process.platform === 'win32' ? 'junction' : 'dir',
  )
  assert.equal(writeSessionToolsSidecar(jHome, 'ext', validTools), false)
  assert.equal(readSessionToolsSidecar(jHome, 'ext'), undefined)

  // Direct file symlink fails closed when host allows file symlinks.
  const externalFile = join(home, 'external.tools.json')
  writeFileSync(externalFile, JSON.stringify(validTools))
  const linkedFile = join(home, 'agy', 'conversations', 'linked-sidecar.tools.json')
  try {
    symlinkSync(externalFile, linkedFile)
  } catch (err) {
    if (process.platform === 'win32' && err?.code === 'EPERM') return
    throw err
  }
  assert.equal(readSessionToolsSidecar(home, 'linked-sidecar'), undefined)
  assert.equal(writeSessionToolsSidecar(home, 'linked-sidecar', validTools), false)
})

test('live ownership markers handle dotted IDs, sibling owners, dead-PID reaping, and artifact protection', (t) => {
  const home = makeTempHome(t)
  const instA = '0123456789abcdef'
  const instB = 'fedcba9876543210'

  // Dotted session IDs s1 vs s1.2 must NOT collide.
  assert.equal(claimLiveSession(home, 's1.2', instA), true)
  assert.equal(isSessionLiveInOtherOwner(home, 's1', instB), false)
  assert.equal(hasAnyLiveSessionOwner(home, 's1'), false)
  assert.equal(isSessionLiveInOtherOwner(home, 's1.2', instB), true)
  assert.equal(isSessionLiveInOtherOwner(home, 's1.2', instA), false)
  assert.equal(hasAnyLiveSessionOwner(home, 's1.2'), true)

  // Ambiguous / corrupt marker matching s1 fails closed.
  writeFileSync(join(home, 'live', 's1.corrupt'), 'bad')
  assert.equal(isSessionLiveInOtherOwner(home, 's1', instB), true)
  assert.equal(hasAnyLiveSessionOwner(home, 's1'), true)
  rmSync(join(home, 'live', 's1.corrupt'))

  // Dead PID marker is reaped cleanly without touching live sibling markers.
  const dead = spawnSync(process.execPath, ['-e', ''])
  const deadPid = dead.pid
  assert.ok(deadPid && deadPid > 0)
  const deadMarker = join(home, 'live', `s1.${deadPid}.${instB}`)
  writeFileSync(deadMarker, `${deadPid}\n`)
  assert.equal(isSessionLiveInOtherOwner(home, 's1', instA), false)
  assert.equal(existsSync(deadMarker), false, 'dead-PID marker should be reaped')
  assert.equal(hasAnyLiveSessionOwner(home, 's1.2'), true, 'live sibling marker remains')

  // Live parent PID marker blocks reuse and deletion.
  const liveMarker = join(home, 'live', `s1.${process.ppid}.${instB}`)
  writeFileSync(liveMarker, `${process.ppid}\n`)
  assert.equal(isSessionLiveInOtherOwner(home, 's1', instA), true)
  pruneDeadLiveMarkers(home)
  assert.equal(existsSync(liveMarker), true, 'live parent PID marker survives pruneDeadLiveMarkers')

  // removeSessionArtifacts refuses deletion while live owner holds marker, and deletes .tools.json once released.
  const convDir = join(home, 'agy', 'conversations')
  mkdirSync(convDir, { recursive: true })
  writeFileSync(join(convDir, 's1.db'), 'db')
  writeFileSync(join(convDir, 's1.tools.json'), '[]')
  removeSessionArtifacts(home, 's1')
  assert.equal(existsSync(join(convDir, 's1.db')), true)
  assert.equal(existsSync(join(convDir, 's1.tools.json')), true)
  rmSync(liveMarker)
  removeSessionArtifacts(home, 's1')
  assert.equal(existsSync(join(convDir, 's1.db')), false)
  assert.equal(existsSync(join(convDir, 's1.tools.json')), false)

  // Orphaned .tools.json sweeping in pruneStaleSessionArtifacts respects preserveIds and live ownership.
  const nowMs = Date.now()
  const tenDaysAgo = new Date(nowMs - 10 * 24 * 60 * 60 * 1000)
  writeFileSync(join(convDir, 'orphan-aged.tools.json'), '[]')
  writeFileSync(join(convDir, 'orphan-preserved.tools.json'), '[]')
  writeFileSync(join(convDir, 'orphan-live.tools.json'), '[]')
  writeFileSync(join(convDir, 'orphan-fresh.tools.json'), '[]')
  utimesSync(join(convDir, 'orphan-aged.tools.json'), tenDaysAgo, tenDaysAgo)
  utimesSync(join(convDir, 'orphan-preserved.tools.json'), tenDaysAgo, tenDaysAgo)
  utimesSync(join(convDir, 'orphan-live.tools.json'), tenDaysAgo, tenDaysAgo)
  assert.equal(claimLiveSession(home, 'orphan-live', instA), true)

  pruneStaleSessionArtifacts(
    home,
    7 * 24 * 60 * 60 * 1000,
    nowMs,
    new Set(['orphan-preserved']),
  )
  assert.equal(existsSync(join(convDir, 'orphan-aged.tools.json')), false)
  assert.equal(existsSync(join(convDir, 'orphan-preserved.tools.json')), true)
  assert.equal(existsSync(join(convDir, 'orphan-live.tools.json')), true)
  assert.equal(existsSync(join(convDir, 'orphan-fresh.tools.json')), true)
  releaseLiveSession(home, 'orphan-live', instA)
  releaseLiveSession(home, 's1.2', instA)

  // Junctioned live/ fails closed.
  const jHome = makeTempHome(t)
  const outsideLive = makeTempHome(t)
  symlinkSync(
    outsideLive,
    join(jHome, 'live'),
    process.platform === 'win32' ? 'junction' : 'dir',
  )
  assert.equal(hasAnyLiveSessionOwner(jHome, 'any'), true)
  assert.equal(isSessionLiveInOtherOwner(jHome, 'any', instA), true)
  assert.equal(claimLiveSession(jHome, 'any', instA), false)

  // Malformed PIDs (0, leading-zero, huge) fail closed instead of skipping.
  const malHome = makeTempHome(t)
  mkdirSync(join(malHome, 'live'), { recursive: true })
  for (const badName of [
    `bad.0.${instB}`,
    `bad.0123.${instB}`,
    `bad.99999999999999999999.${instB}`,
  ]) {
    writeFileSync(join(malHome, 'live', badName), 'x')
    assert.equal(hasAnyLiveSessionOwner(malHome, 'bad'), true, badName)
    assert.equal(isSessionLiveInOtherOwner(malHome, 'bad', instA), true, badName)
    rmSync(join(malHome, 'live', badName))
  }

  // Case-insensitive matching on Windows prevents bypassing markers via case variation.
  if (process.platform === 'win32') {
    assert.equal(claimLiveSession(malHome, 'CaseSess', instB), true)
    assert.equal(isSessionLiveInOtherOwner(malHome, 'casesess', instA), true)
    assert.equal(hasAnyLiveSessionOwner(malHome, 'CASESESS'), true)
    releaseLiveSession(malHome, 'CaseSess', instB)
  }
})

test('classifyStepErrorPayload classifies network/transport errors, native truncation, and fail-closed unknown step errors', (t) => {
  const networkSamples = [
    'unexpected EOF while reading stream',
    'read tcp 10.0.0.2:54321->142.250.1.1:443: wsarecv: An existing connection was forcibly closed',
    'read tcp: connection reset by peer',
    'write tcp: broken pipe',
    'http2: client connection lost',
    'stream error: stream ID 1; RST_STREAM',
    'dial tcp 142.250.1.1:443: connect: connection refused',
    'rpc error: code = Canceled desc = context canceled',
    'stream terminated unexpectedly',
  ]
  for (const sample of networkSamples) {
    const classified = classifyStepErrorPayload(sample, true)
    assert.equal(classified?.kind, 'network_error', sample)
    assert.equal(classified?.code, 'TRANSPORT', sample)
    assert.equal(classified?.disposition, 'transient', sample)
    assert.equal(
      isRetryableAssistantError({
        stopReason: 'error',
        errorMessage: classified?.message,
      }),
      true,
      `Pi must auto-retry network_error for: ${sample}`,
    )
  }

  for (const timeoutSample of [
    'Post "https://example.invalid": i/o timeout',
    'net/http: TLS handshake timeout',
    'context deadline exceeded',
  ]) {
    const classified = classifyStepErrorPayload(timeoutSample, true)
    assert.equal(classified?.kind, 'timeout', timeoutSample)
    assert.equal(classified?.code, 'TIMEOUT', timeoutSample)
    assert.equal(classified?.disposition, 'transient', timeoutSample)
    assert.equal(
      isRetryableAssistantError({
        stopReason: 'error',
        errorMessage: classified?.message,
      }),
      true,
      `Pi must auto-retry timeout for: ${timeoutSample}`,
    )
  }

  // Lowercase "eof" in normal text must not false-match case-sensitive EOF.
  const lowercaseEof = classifyStepErrorPayload('unexpected marker eof in user script', false)
  assert.equal(lowercaseEof?.kind, 'unknown_step_error')
  assert.equal(lowercaseEof?.code, 'PROVIDER_ERROR')

  // Native agy truncation errors classify as context_window.
  for (const truncation of [
    'agent executor error: could not convert a single message before hitting truncation; exceeding max_token_limit (256000)',
    'agent max token limit error: prompt exceeds budget',
  ]) {
    const classified = classifyStepErrorPayload(truncation, false)
    assert.equal(classified?.kind, 'context_window', truncation)
    assert.equal(classified?.code, 'CONTEXT_WINDOW_EXCEEDED', truncation)
    assert.equal(isContextOverflow({ stopReason: 'error', errorMessage: classified?.message }), true)
  }

  // Unclassified step_type=17 payloads do NOT leak raw payload text and do NOT trigger Pi auto-retry.
  const unknown = classifyStepErrorPayload(
    'Agent execution terminated due to error. Invalid custom plugin manifest 500 unterminated',
    false,
  )
  assert.equal(unknown?.kind, 'unknown_step_error')
  assert.equal(unknown?.code, 'PROVIDER_ERROR')
  assert.equal(unknown?.disposition, 'permanent')
  assert.doesNotMatch(unknown?.message ?? '', /plugin manifest|500|unterminated/i)
  assert.equal(
    isRetryableAssistantError({
      stopReason: 'error',
      errorMessage: unknown?.message,
    }),
    false,
  )

  // Empty step_type=17 payload in SQLite still synthesizes fail-closed unknown_step_error without retryable wording.
  const home = makeTempHome(t)
  const convDir = join(home, 'agy', 'conversations')
  mkdirSync(convDir, { recursive: true })
  const db = new DatabaseSync(join(convDir, 'empty-err.db'))
  db.exec('CREATE TABLE steps (idx integer PRIMARY KEY, step_type integer NOT NULL, step_payload blob);')
  db.prepare('INSERT INTO steps (idx, step_type, step_payload) VALUES (0, 14, ?), (1, 17, ?)').run(
    Buffer.from('hi'),
    Buffer.alloc(0),
  )
  db.close()
  const turnData = readSessionTurnData(home, 'empty-err', {
    metaFloorIdx: null,
    lastStepIdx: 0,
    checkStepsError: true,
  })
  assert.equal(turnData?.hiddenError?.kind, 'unknown_step_error')
  assert.equal(turnData?.hiddenError?.code, 'PROVIDER_ERROR')
  assert.equal(
    isRetryableAssistantError({
      stopReason: 'error',
      errorMessage: turnData?.hiddenError?.message,
    }),
    false,
  )
})

test('resolveStepRollbackCursors preserves completed MCP_TOOL steps and fails closed on missing/invalid DB', (t) => {
  const home = makeTempHome(t)
  const convDir = join(home, 'agy', 'conversations')
  mkdirSync(convDir, { recursive: true })

  // Case 1: in-place MCP_TOOL at idx=2, failed PLANNER_RESPONSE at idx=3, ERROR_MESSAGE at idx=4.
  const db1 = new DatabaseSync(join(convDir, 'rb-1.db'))
  db1.exec('CREATE TABLE steps (idx integer PRIMARY KEY, step_type integer NOT NULL, step_payload blob);')
  db1.prepare('INSERT INTO steps (idx, step_type, step_payload) VALUES (0, 14, ?), (1, 15, ?), (2, 132, ?), (3, 15, ?), (4, 17, ?)').run(
    Buffer.from('u'), Buffer.from('p1'), Buffer.from('mcp'), Buffer.from('p2-partial'), Buffer.from('err'),
  )
  db1.close()
  assert.deepEqual(
    resolveStepRollbackCursors(home, 'rb-1', { nextMetaIdx: 1, lastStepIdx: 2, lastExecMetaIdx: -1 }),
    { lastStepIdx: 2, lastGenMetaIdx: 0, lastExecMetaIdx: -1 },
  )

  // Case 2: parallel/appended MCP_TOOL at idx=3 after baseline=2, then failed PLANNER_RESPONSE at idx=4.
  const db2 = new DatabaseSync(join(convDir, 'rb-2.db'))
  db2.exec('CREATE TABLE steps (idx integer PRIMARY KEY, step_type integer NOT NULL, step_payload blob);')
  db2.prepare('INSERT INTO steps (idx, step_type, step_payload) VALUES (0, 14, ?), (1, 15, ?), (2, 132, ?), (3, 132, ?), (4, 15, ?)').run(
    Buffer.from('u'), Buffer.from('p1'), Buffer.from('m1'), Buffer.from('m2'), Buffer.from('p2'),
  )
  db2.close()
  assert.deepEqual(
    resolveStepRollbackCursors(home, 'rb-2', { nextMetaIdx: 2, lastStepIdx: 2, lastExecMetaIdx: 0 }),
    { lastStepIdx: 3, lastGenMetaIdx: 1, lastExecMetaIdx: 0 },
  )

  // Case 3: no 15/17 after baseline, preserves appended MCP_TOOL idx=3.
  const db3 = new DatabaseSync(join(convDir, 'rb-3.db'))
  db3.exec('CREATE TABLE steps (idx integer PRIMARY KEY, step_type integer NOT NULL, step_payload blob);')
  db3.prepare('INSERT INTO steps (idx, step_type, step_payload) VALUES (0, 14, ?), (1, 15, ?), (2, 132, ?), (3, 132, ?)').run(
    Buffer.from('u'), Buffer.from('p1'), Buffer.from('m1'), Buffer.from('m2'),
  )
  db3.close()
  assert.deepEqual(
    resolveStepRollbackCursors(home, 'rb-3', { nextMetaIdx: 1, lastStepIdx: 2, lastExecMetaIdx: -1 }),
    { lastStepIdx: 3, lastGenMetaIdx: 0, lastExecMetaIdx: -1 },
  )

  // Case 4: missing/invalid DB fails closed with null.
  assert.equal(
    resolveStepRollbackCursors(home, 'missing-db', { nextMetaIdx: 0, lastStepIdx: -1, lastExecMetaIdx: -1 }),
    null,
  )
  assert.equal(
    resolveStepRollbackCursors(home, '../outside', { nextMetaIdx: 0, lastStepIdx: -1, lastExecMetaIdx: -1 }),
    null,
  )
})

test('classifyFailure unifies RPC code/data, priority over wrapper transient words, 503/gRPC Unavailable, generic limits, and safe diagnostics', () => {
  // 1. RPC code/data parity with SQLite step_type=17.
  const rpcQuota = classifyFailure({
    source: 'rpc',
    rpc: {
      code: -32000,
      message: 'request failed',
      data: {
        error: {
          code: 429,
          status: 'RESOURCE_EXHAUSTED',
          details: [
            {
              reason: 'QUOTA_EXHAUSTED',
              metadata: {
                quotaResetTimeStamp: '2026-12-12T12:00:00Z',
                quotaResetDelay: '15m',
              },
            },
          ],
        },
        prompt: 'SECRET_USER_PROMPT',
        apiKey: 'sk-secret-value-123456',
      },
    },
  })
  assert.equal(rpcQuota.kind, 'quota')
  assert.equal(rpcQuota.code, 'QUOTA')
  assert.equal(rpcQuota.disposition, 'permanent')
  assert.equal(rpcQuota.resetTimestamp, '2026-12-12T12:00:00Z')
  assert.equal(rpcQuota.retryAfterSeconds, 900)
  assert.doesNotMatch(rpcQuota.message, /SECRET_USER_PROMPT|sk-secret/)

  const rpc503 = classifyFailure({
    source: 'rpc',
    rpc: {
      code: -32000,
      message: 'upstream call failed',
      data: { code: 503, status: 'UNAVAILABLE', retryDelay: '7s' },
    },
  })
  assert.equal(rpc503.kind, 'server_unavailable')
  assert.equal(rpc503.code, 'SERVER')
  assert.equal(rpc503.disposition, 'transient')
  assert.equal(rpc503.retryAfterSeconds, 7)

  const rpcStale = classifyFailure({
    source: 'rpc',
    rpc: { code: -32002, message: 'Session not found' },
  })
  assert.equal(rpcStale.kind, 'stale_session')
  assert.equal(rpcStale.disposition, 'stale_session')
  assert.equal(rpcStale.needsRebuild, true)

  const rpc404Before = classifyFailure({
    source: 'rpc',
    reachedModel: false,
    rpc: { code: 404, message: 'not found', data: { status: 'NOT_FOUND' } },
  })
  assert.equal(rpc404Before.kind, 'model_not_found')
  assert.equal(rpc404Before.code, 'UNKNOWN_MODEL')
  assert.equal(rpc404Before.disposition, 'permanent')

  const rpc404After = classifyFailure({
    source: 'rpc',
    reachedModel: true,
    rpc: { code: -32000, message: 'stream failed', data: { code: 404, status: 'NOT_FOUND' } },
  })
  assert.equal(rpc404After.kind, 'transient_not_found')
  assert.equal(rpc404After.code, 'SERVER')
  assert.equal(rpc404After.disposition, 'transient')

  // 2. Deterministic auth / permission / hard quota / overflow / 400 beat transient wrapper words.
  assert.equal(
    classifyFailure({
      source: 'sqlite_step',
      payload: '500 INTERNAL wrapper: EOF: HTTP 401 UNAUTHENTICATED',
    }).code,
    'AUTH',
  )
  assert.equal(
    classifyFailure({
      source: 'sqlite_step',
      payload: '503 UNAVAILABLE wrapper: overloaded: HTTP 403 PERMISSION_DENIED',
    }).code,
    'PERMISSION_DENIED',
  )
  assert.equal(
    classifyFailure({
      source: 'sqlite_step',
      payload: 'timeout EOF wrapper: Prepaid balance exhausted',
    }).code,
    'QUOTA',
  )
  assert.equal(
    classifyFailure({
      source: 'sqlite_step',
      payload: 'connection reset: could not convert a single message before hitting truncation',
    }).code,
    'CONTEXT_WINDOW_EXCEEDED',
  )
  assert.equal(
    classifyFailure({
      source: 'sqlite_step',
      payload: '500 INTERNAL wrapper: timeout: HTTP 400 INVALID_ARGUMENT: Unable to process input image',
    }).code,
    'INVALID_REQUEST',
  )
  assert.equal(
    classifyFailure({
      source: 'rpc',
      rpc: { code: -32602, message: '503 UNAVAILABLE timeout EOF wrapper: invalid params' },
    }).code,
    'INVALID_REQUEST',
  )
  const cfgErr = classifyFailure({
    source: 'error',
    message: 'missing dbghelp.dll: timeout 503 EOF',
  })
  assert.equal(cfgErr.code, 'PROVIDER_ERROR')
  assert.equal(cfgErr.kind, 'config_error')
  assert.equal(cfgErr.disposition, 'permanent')

  // Generic 413 transport size alone is NOT context overflow; only confirmed model input budget is overflow.
  for (const payload413 of [
    'HTTP 413 Request Entity Too Large',
    'HTTP 413: message too long',
    'HTTP 413: input too long (maximum upload size 8 MiB)',
    'HTTP 413: input exceeds maximum upload size of 8 MiB',
    '413 decoded body exceeds 50331648 bytes',
  ]) {
    const res413 = classifyFailure({ source: 'sqlite_step', payload: payload413 })
    assert.equal(res413.code, 'INVALID_REQUEST', payload413)
    assert.equal(res413.disposition, 'permanent', payload413)
  }
  assert.equal(
    classifyFailure({
      source: 'error',
      message: 'rpc error: code = DeadlineExceeded desc = deadline exceeded',
    }).code,
    'TIMEOUT',
  )
  for (const short429Msg of [
    'HTTP 429 quota exceeded per minute',
    '429 concurrent quota exceeded',
    'HTTP 429: Quota exceeded for generate_content_requests_per_minute',
    '429 RESOURCE_EXHAUSTED: tokens-per-minute quota exceeded',
  ]) {
    assert.equal(
      classifyFailure({ source: 'error', message: short429Msg }).code,
      'RATE_LIMIT',
      short429Msg,
    )
  }
  assert.equal(
    classifyFailure({
      source: 'error',
      message: 'connection interrupted',
    }).code,
    'TRANSPORT',
  )
  // Case-insensitive HTTP 404 Not Found respects reachedModel without matching lowercase "not found".
  assert.equal(
    classifyFailure({ source: 'error', message: 'http 404 not found', reachedModel: false }).code,
    'UNKNOWN_MODEL',
  )
  assert.equal(
    classifyFailure({ source: 'error', message: '404 Not Found', reachedModel: true }).code,
    'SERVER',
  )
  assert.equal(
    classifyFailure({ source: 'error', message: 'file not found', reachedModel: true }).code,
    'PROVIDER_ERROR',
  )
  // Numeric prefixes (5001, 4290, 4001, 4040, 4010, 4030) must not match status codes.
  for (const prefixJson of [
    '{"code":5001}',
    '{"code":4290}',
    '{"code":4001}',
    '{"code":4040}',
    '{"code":4010}',
    '{"code":4030}',
  ]) {
    const res = classifyFailure({ source: 'sqlite_step', payload: prefixJson })
    assert.equal(res.code, 'PROVIDER_ERROR', prefixJson)
    assert.equal(res.disposition, 'permanent', prefixJson)
  }
  assert.equal(
    classifyFailure({ source: 'rpc', rpc: { code: 413, message: 'payload too large' } }).code,
    'INVALID_REQUEST',
  )
  assert.equal(
    classifyFailure({
      source: 'sqlite_step',
      payload: '413 prompt is too long: 213462 tokens > 200000 maximum',
    }).code,
    'CONTEXT_WINDOW_EXCEEDED',
  )

  // 3. 503 took too long, gRPC Unavailable, RPC timeout, unexpected worker exit, and non-matching generic wording.
  assert.equal(
    classifyFailure({ source: 'sqlite_step', payload: '503 took too long' }).code,
    'SERVER',
  )
  assert.equal(
    classifyFailure({
      source: 'sqlite_step',
      payload: 'rpc error: code = Unavailable desc = upstream reset',
    }).code,
    'SERVER',
  )
  assert.equal(
    classifyFailure({
      source: 'error',
      message: 'session/prompt: no response within 120000ms',
    }).code,
    'TIMEOUT',
  )
  assert.equal(
    classifyFailure({
      source: 'transport',
      message: 'agy acp exited (code=1 signal=null): Bearer topsecret_token_value',
      isClosedError: true,
    }).code,
    'TRANSPORT',
  )
  for (const nonOverflow of [
    'operation took too long',
    'token limit reached',
    'row 500 failed with unterminated string',
  ]) {
    const res = classifyFailure({ source: 'sqlite_step', payload: nonOverflow })
    assert.equal(res.code, 'PROVIDER_ERROR', nonOverflow)
    assert.equal(res.disposition, 'permanent', nonOverflow)
    assert.doesNotMatch(res.message, /500|unterminated|too long|token limit/i)
  }

  // 4. Safe diagnostics contain only bounded metadata, preserve colon-qualified sources, and reject unsafe strings.
  const diag = formatSafeFailureDiagnostic(rpcQuota, {
    source: 'rpc:config',
    method: 'session/prompt',
    rpcCode: -32000,
  })
  assert.match(diag, /code=QUOTA/)
  assert.match(diag, /disposition=permanent/)
  assert.match(diag, /source=rpc:config/)
  assert.match(diag, /method=session\/prompt/)
  assert.match(diag, /rpcCode=-32000/)
  assert.equal(
    formatSafeFailureDiagnostic(rpcQuota, {
      source: 'bad source with prompt',
      method: 'Bearer secret_method',
    }),
    'failure code=QUOTA kind=quota disposition=permanent retryAfter=900s',
  )
})
