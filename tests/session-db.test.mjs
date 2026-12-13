import assert from 'node:assert/strict'
import { test } from 'node:test'
import { spawn, spawnSync } from 'node:child_process'
import {
  existsSync,
  mkdirSync,
  readFileSync,
  rmSync,
  statSync,
  symlinkSync,
  utimesSync,
  writeFileSync,
} from 'node:fs'
import { join } from 'node:path'
import { DatabaseSync } from 'node:sqlite'
import { fileURLToPath } from 'node:url'
import { isContextOverflow, isRetryableAssistantError } from '@earendil-works/pi-ai'
import { AcpProcess } from '../src/acp-process.ts'
import { McpBridge } from '../src/mcp-bridge.ts'
import { prepareHome } from '../src/preflight.ts'
import {
  claimLiveSession,
  classifyFailure,
  classifyStepErrorPayload,
  computeSessionTrajectoryDigests,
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
  TRAJECTORY_DIGEST_RE,
  truncateSessionDb,
  verifyControlledTurnEvidence,
  verifyDurableTurnProof,
  verifyToolBatchWindow,
  writeSessionToolsSidecar,
} from '../src/session-db.ts'
import {
  decodePlannerResponse,
  decodeStepMetadata,
  decodeUserInput,
  extractVerifiedToolStep,
} from '../src/trajectory-proof.ts'
import { makeTempDir } from './helpers/temp.mjs'
import {
  CREATE_STEPS_1529,
  encodeGenaiStruct,
  makeErrorDetailsPayload,
  makeErrorMessagePayload,
  makeExecutorMetadata,
  makeGenMetadataWithRefs as _makeGenMetadataWithRefs,
  makeGenericToolCallOnly,
  makeGenericToolDonePayload,
  makeMcpToolStepPayload,
  makePlannerPayload,
  makeStepOuter,
  makeUserInputPayload,
  openSessionDb,
  pbBytesField,
  pbStringField,
  pbVarintField,
} from './helpers/proto-db.mjs'

function makeTempHome(t) {
  return makeTempDir(t, 'pi-session-db-')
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

function makeGenMetadataWithRefs(stepIndices, packed = true, execId = 'exec-1') {
  return _makeGenMetadataWithRefs(stepIndices, packed, execId, BLOB_512K.subarray(0))
}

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

  const { db, dbPath, convDir } = openSessionDb(home, 'sess-1', { t, wal: true })

  // Empty tables yield initial cursors (nextMetaIdx = 0, lastStepIdx = -1, lastExecMetaIdx = -1).
  assert.deepEqual(readSessionCursors(home, 'sess-1'), {
    nextMetaIdx: 0,
    lastStepIdx: -1,
    lastExecMetaIdx: -1,
  })

  // Step at idx = 0 (TEXT payload) must be caught when lastStepIdx = -1.
  db.prepare('INSERT INTO gen_metadata (idx, data) VALUES (?, ?)').run(0, BLOB_BOTH)
  db.prepare(
    'INSERT INTO steps (idx, step_type, status, step_payload) VALUES (?, ?, ?, ?)',
  ).run(0, 17, 7, '{"reason":"QUOTA_EXHAUSTED","quotaResetDelay":"500ms"}')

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
  assert.equal(first?.segmentState, 'error')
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
    'INSERT INTO steps (idx, step_type, status, step_payload) VALUES (?, ?, ?, ?)',
  ).run(1, 15, 3, makePlannerPayload('model output', 2))
  db.prepare(
    'INSERT INTO steps (idx, step_type, status, step_payload) VALUES (?, ?, ?, ?)',
  ).run(2, 17, 7, Buffer.from('upstream HTTP 404 NOT_FOUND', 'utf8'))

  const afterModel = readSessionTurnData(home, 'sess-1', {
    metaFloorIdx: 0,
    lastStepIdx: 0,
    checkStepsError: true,
  })
  assert.equal(afterModel?.hiddenError?.kind, 'transient_not_found')
  assert.equal(afterModel?.hiddenError?.code, 'SERVER')
  assert.equal(afterModel?.reachedModel, true)

  // Retried step_type = 17 followed by verified DONE step_type = 15 (STOP_PATTERN) clears hiddenError.
  db.prepare(
    'INSERT INTO steps (idx, step_type, status, step_payload) VALUES (?, ?, ?, ?)',
  ).run(3, 15, 3, makePlannerPayload('recovered reply', 2))
  const recovered = readSessionTurnData(home, 'sess-1', {
    metaFloorIdx: 0,
    lastStepIdx: 0,
    checkStepsError: true,
  })
  assert.equal(recovered?.hiddenError, undefined)
  assert.equal(recovered?.segmentState, 'complete')
  db.close()
})

test('readSessionTurnData bounds gen_metadata scan with LIMIT and resolves dual floors in one pass', (t) => {
  const home = makeTempHome(t)
  const { db } = openSessionDb(home, 'bounded', {
    t,
    schemaSql: 'CREATE TABLE gen_metadata (idx integer PRIMARY KEY, data blob);',
  })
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
    ${CREATE_STEPS_1529}
    CREATE TABLE gen_metadata (idx integer PRIMARY KEY, data blob);
    CREATE TABLE executor_metadata (idx integer PRIMARY KEY, data blob);
  `)
  for (let i = 0; i < 6; i++) {
    db.prepare('INSERT INTO steps (idx, step_type, status, step_payload) VALUES (?, ?, 3, ?)').run(
      i,
      15,
      makePlannerPayload(`s${i}`, 2),
    )
  }
  for (let i = 0; i < 4; i++) {
    db.prepare('INSERT INTO gen_metadata (idx, data) VALUES (?, ?)').run(i, makeGenMetadataWithRefs([i]))
  }
  for (let i = 0; i < 3; i++) {
    db.prepare('INSERT INTO executor_metadata (idx, data) VALUES (?, ?)').run(i, makeExecutorMetadata(i))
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

  const caseDb = join(convDir, 'Pinned-Case.db')
  const caseSidecar = join(convDir, 'Pinned-Case.tools.json')
  const orphanAged = join(convDir, 'orphan-aged.tools.json')
  const orphanPreserved = join(convDir, 'Orphan-Keep.tools.json')
  writeFileSync(caseDb, 'pinned-case')
  writeFileSync(caseSidecar, '[]')
  writeFileSync(orphanAged, '[]')
  writeFileSync(orphanPreserved, '[]')
  utimesSync(caseDb, tenDaysAgo, tenDaysAgo)
  utimesSync(caseSidecar, tenDaysAgo, tenDaysAgo)
  utimesSync(orphanAged, tenDaysAgo, tenDaysAgo)
  utimesSync(orphanPreserved, tenDaysAgo, tenDaysAgo)

  pruneStaleSessionArtifacts(
    home,
    7 * 24 * 60 * 60 * 1000,
    nowMs,
    new Set(['pinned-1', 'pinned-case', 'orphan-keep']),
  )
  assert.equal(existsSync(dbPath), true, 'touched DB must survive stale pruning')
  assert.equal(existsSync(preservedDb), true, 'preserveIds DB must survive stale pruning')
  assert.equal(existsSync(expiredDb), false, 'unpreserved aged DB must be pruned')
  assert.equal(existsSync(orphanAged), false, 'unpreserved aged orphan sidecar must be pruned')
  if (process.platform === 'win32') {
    assert.equal(existsSync(caseDb), true, 'Windows case-mismatched preserveIds DB must survive')
    assert.equal(existsSync(caseSidecar), true, 'Windows case-mismatched companion sidecar must survive')
    assert.equal(existsSync(orphanPreserved), true, 'Windows case-mismatched orphan sidecar in preserveIds must survive')
  } else {
    assert.equal(existsSync(caseDb), false, 'POSIX preserves case-sensitive preserveIds DB pruning')
    assert.equal(existsSync(caseSidecar), false, 'POSIX preserves case-sensitive companion sidecar pruning')
    assert.equal(existsSync(orphanPreserved), false, 'POSIX preserves case-sensitive orphan sidecar pruning')
  }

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
  db.exec(`
    CREATE TABLE gen_metadata (idx integer PRIMARY KEY, data blob);
    CREATE TABLE executor_metadata (idx integer PRIMARY KEY, data blob);
    ${CREATE_STEPS_1529}
  `)
  db.prepare('INSERT INTO steps (idx, step_type, status, step_payload) VALUES (0, 14, 3, ?), (1, 17, 7, ?)').run(
    makeUserInputPayload('hi'),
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

  // Case 1: in-place MCP_TOOL at idx=2, failed PLANNER_RESPONSE at idx=3, ERROR_MESSAGE at idx=4.
  const { db: db1 } = openSessionDb(home, ('rb-1.db').replace(/\.db$/, ''), { t })
  db1.prepare('INSERT INTO gen_metadata (idx, data) VALUES (0, ?)').run(makeGenMetadataWithRefs([0, 1, 2]))
  db1.prepare('INSERT INTO steps (idx, step_type, status, step_payload) VALUES (0, 14, 3, ?), (1, 15, 3, ?), (2, 132, 3, ?), (3, 15, 8, ?), (4, 17, 7, ?)').run(
    makeUserInputPayload('u'),
    makePlannerPayload('p1', 10),
    makeGenericToolDonePayload({ callId: 'tc1', name: 'bash' }),
    makePlannerPayload('p2-partial', 9),
    Buffer.from('err'),
  )
  db1.close()
  assert.deepEqual(
    resolveStepRollbackCursors(home, 'rb-1', { nextMetaIdx: 1, lastStepIdx: 2, lastExecMetaIdx: -1 }),
    { lastStepIdx: 2, lastGenMetaIdx: 0, lastExecMetaIdx: -1 },
  )

  // Case 2: parallel/appended MCP_TOOL at idx=3 after baseline=2, then failed PLANNER_RESPONSE at idx=4.
  const { db: db2 } = openSessionDb(home, ('rb-2.db').replace(/\.db$/, ''), { t })
  db2.prepare('INSERT INTO gen_metadata (idx, data) VALUES (0, ?), (1, ?)').run(BLOB_512K, BLOB_512K)
  db2.prepare('INSERT INTO executor_metadata (idx, data) VALUES (0, ?)').run(makeExecutorMetadata(2))
  db2.prepare('INSERT INTO steps (idx, step_type, status, step_payload) VALUES (0, 14, 3, ?), (1, 15, 3, ?), (2, 132, 3, ?), (3, 132, 3, ?), (4, 15, 8, ?)').run(
    makeUserInputPayload('u'),
    makePlannerPayload('p1', 10),
    makeGenericToolDonePayload({ callId: 'tc1', name: 'bash' }),
    makeGenericToolDonePayload({ callId: 'tc2', name: 'read' }),
    makePlannerPayload('p2', 9),
  )
  db2.close()
  assert.deepEqual(
    resolveStepRollbackCursors(home, 'rb-2', { nextMetaIdx: 2, lastStepIdx: 2, lastExecMetaIdx: 0 }),
    { lastStepIdx: 3, lastGenMetaIdx: 1, lastExecMetaIdx: 0 },
  )

  // Case 3: no 15/17 after baseline, preserves appended DONE MCP_TOOL idx=3, stops before incomplete idx=4 (status=9 WAITING).
  const { db: db3 } = openSessionDb(home, ('rb-3.db').replace(/\.db$/, ''), { t })
  db3.prepare('INSERT INTO gen_metadata (idx, data) VALUES (0, ?)').run(BLOB_512K)
  db3.prepare('INSERT INTO steps (idx, step_type, status, step_payload) VALUES (0, 14, 3, ?), (1, 15, 3, ?), (2, 132, 3, ?), (3, 132, 3, ?), (4, 132, 9, ?)').run(
    makeUserInputPayload('u'),
    makePlannerPayload('p1', 10),
    makeGenericToolDonePayload({ callId: 'tc1', name: 'bash' }),
    makeGenericToolDonePayload({ callId: 'tc2', name: 'read' }),
    makeGenericToolCallOnly('tc3', 'write'),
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
  // Numeric data.status HTTP codes (429, 503, etc.) under generic -32603 match parity with string status; non-HTTP ints are ignored.
  const numStatus429 = classifyFailure({
    source: 'rpc',
    rpc: { code: -32603, message: 'internal error', data: { status: 429 } },
  })
  assert.equal(numStatus429.kind, 'rate_limit')
  assert.equal(numStatus429.code, 'RATE_LIMIT')
  assert.equal(numStatus429.disposition, 'transient')
  const numStatus503 = classifyFailure({
    source: 'rpc',
    rpc: { code: -32603, message: 'internal error', data: { status: 503 } },
  })
  assert.equal(numStatus503.kind, 'server_unavailable')
  assert.equal(numStatus503.code, 'SERVER')
  assert.equal(numStatus503.disposition, 'transient')
  assert.equal(
    classifyFailure({
      source: 'rpc',
      rpc: { code: -32603, message: 'internal error', data: { status: 14 } },
    }).kind,
    'unknown_error',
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

test('readSessionTurnData keeps 17 error across auxiliary rows and incomplete/truncated/corrupt 15, clearing only on verified DONE 15', (t) => {
  const home = makeTempHome(t)
  const { db, convDir } = openSessionDb(home, 'aux-17', { t, wal: true })

  const errDet = makeErrorDetailsPayload({
    fullError: 'UNAVAILABLE (code 503): Service temporarily unavailable',
    rpcErrorDetails: ['retryDelay:"5s"'],
  })
  db.prepare(
    'INSERT INTO steps (idx, step_type, status, error_details, step_payload) VALUES (?, ?, ?, ?, ?)',
  ).run(0, 17, 7, errDet, makeErrorMessagePayload(errDet))

  // Auxiliary steps (132 Generic, 23 Checkpoint) after 17 MUST NOT clear error.
  db.prepare('INSERT INTO steps (idx, step_type, status, step_payload) VALUES (1, 132, 3, ?), (2, 23, 3, ?)').run(
    makeGenericToolDonePayload({ callId: 'tc1', name: 'bash' }),
    makeStepOuter(23, 3, 30, Buffer.from('ckpt')),
  )
  const afterAux = readSessionTurnData(home, 'aux-17', {
    metaFloorIdx: null,
    lastStepIdx: -1,
    checkStepsError: true,
  })
  assert.equal(afterAux?.segmentState, 'error')
  assert.equal(afterAux?.hiddenError?.kind, 'server_unavailable')

  // Incomplete 15 (status=8 GENERATING, or PARTIAL stop_reason=9, or UNSPECIFIED stop_reason=0, or corrupt bytes, or >256KiB truncated) MUST NOT clear 17.
  db.prepare('INSERT INTO steps (idx, step_type, status, step_payload) VALUES (4, 15, 8, ?)').run(
    makePlannerPayload('generating', 2),
  )
  assert.equal(
    readSessionTurnData(home, 'aux-17', { metaFloorIdx: null, lastStepIdx: -1, checkStepsError: true })?.hiddenError?.kind,
    'server_unavailable',
  )
  db.prepare('INSERT INTO steps (idx, step_type, status, step_payload) VALUES (5, 15, 3, ?)').run(
    makePlannerPayload('partial', 9),
  )
  assert.equal(
    readSessionTurnData(home, 'aux-17', { metaFloorIdx: null, lastStepIdx: -1, checkStepsError: true })?.hiddenError?.kind,
    'server_unavailable',
  )
  db.prepare('INSERT INTO steps (idx, step_type, status, step_payload) VALUES (6, 15, 3, ?)').run(
    makePlannerPayload('unspecified', 0),
  )
  assert.equal(
    readSessionTurnData(home, 'aux-17', { metaFloorIdx: null, lastStepIdx: -1, checkStepsError: true })?.hiddenError?.kind,
    'server_unavailable',
  )
  db.prepare('INSERT INTO steps (idx, step_type, status, step_payload) VALUES (7, 15, 3, ?)').run(
    Buffer.from([0xff, 0xff, 0xff]),
  )
  assert.equal(
    readSessionTurnData(home, 'aux-17', { metaFloorIdx: null, lastStepIdx: -1, checkStepsError: true })?.hiddenError?.kind,
    'server_unavailable',
  )
  db.prepare('INSERT INTO steps (idx, step_type, status, step_payload) VALUES (8, 15, 3, ?)').run(
    makePlannerPayload('x'.repeat(270_000), 2),
  )
  assert.equal(
    readSessionTurnData(home, 'aux-17', { metaFloorIdx: null, lastStepIdx: -1, checkStepsError: true })?.hiddenError?.kind,
    'server_unavailable',
  )

  // Verified DONE 15 with outer Step framing and safe stop_reason=2 clears 17.
  db.prepare('INSERT INTO steps (idx, step_type, status, step_payload) VALUES (9, 15, 3, ?)').run(
    makeStepOuter(15, 3, 20, makePlannerPayload('final ok', 2)),
  )
  const cleared = readSessionTurnData(home, 'aux-17', {
    metaFloorIdx: null,
    lastStepIdx: -1,
    checkStepsError: true,
  })
  assert.equal(cleared?.hiddenError, undefined)
  assert.equal(cleared?.segmentState, 'complete')
  assert.equal(cleared?.lastSignificantStep?.idx, 9)
  assert.equal(cleared?.lastSignificantStep?.stopReason, 2)

  // Missing 1.5.29 columns yields missing_tables cleanly.
  const badDb = new DatabaseSync(join(convDir, 'bad-schema.db'))
  badDb.exec('CREATE TABLE steps (idx integer PRIMARY KEY, step_type integer, step_payload blob);')
  badDb.close()
  assert.equal(
    readSessionTurnData(home, 'bad-schema', { metaFloorIdx: null, lastStepIdx: -1, checkStepsError: true })?.segmentState,
    'missing_tables',
  )
  db.close()
})

test('computeSessionTrajectoryDigests, reference validation, and strict atomic truncateSessionDb', (t) => {
  const home = makeTempHome(t)
  const { db, dbPath, convDir } = openSessionDb(home, 'traj-1', { t, wal: true })
  db.prepare('INSERT INTO steps (idx, step_type, status, step_payload) VALUES (0, 14, 3, ?), (1, 15, 3, ?), (2, 14, 3, ?), (3, 15, 3, ?)').run(
    makeUserInputPayload('u1'),
    makePlannerPayload('a1', 2),
    makeUserInputPayload('u2'),
    makePlannerPayload('a2', 2),
  )
  db.prepare('INSERT INTO gen_metadata (idx, data) VALUES (0, ?), (1, ?)').run(
    makeGenMetadataWithRefs([0, 1], true),
    makeGenMetadataWithRefs([2, 3], false),
  )
  db.prepare('INSERT INTO executor_metadata (idx, data) VALUES (0, ?), (1, ?)').run(
    makeExecutorMetadata(1),
    makeExecutorMetadata(3),
  )

  // Multi-boundary single-scan digest computation.
  const t1 = { lastStepIdx: 1, lastGenMetaIdx: 0, lastExecMetaIdx: 0 }
  const t2 = { lastStepIdx: 3, lastGenMetaIdx: 1, lastExecMetaIdx: 1 }
  const multi = computeSessionTrajectoryDigests(home, 'traj-1', [t1, t2])
  assert.equal(multi[0]?.ok, true)
  assert.equal(multi[1]?.ok, true)
  assert.match(multi[0].proof.digest, TRAJECTORY_DIGEST_RE)
  assert.match(multi[1].proof.digest, TRAJECTORY_DIGEST_RE)
  assert.notEqual(multi[0].proof.digest, multi[1].proof.digest)

  // Version mismatch / bare hex rejected fail-closed.
  assert.equal(
    computeSessionTrajectoryDigests(home, 'traj-1', [t1], ['sha256:v0:' + 'a'.repeat(64)])[0]?.reason,
    'incompatible_digest_version',
  )

  // Tamper 1 byte in step_payload at idx=1 -> digest_mismatch even at same cursors/mtime!
  db.prepare('UPDATE steps SET step_payload = ? WHERE idx = 1').run(
    makePlannerPayload('a1-tampered', 2),
  )
  assert.equal(
    computeSessionTrajectoryDigests(home, 'traj-1', [t1], [multi[0].proof.digest])[0]?.reason,
    'digest_mismatch',
  )
  // Restore idx=1.
  db.prepare('UPDATE steps SET step_payload = ? WHERE idx = 1').run(
    makePlannerPayload('a1', 2),
  )

  // Dangling gen_metadata.step_indices reference -> rejected.
  db.prepare('INSERT INTO gen_metadata (idx, data) VALUES (2, ?)').run(
    makeGenMetadataWithRefs([0, 99], true),
  )
  assert.equal(
    computeSessionTrajectoryDigests(home, 'traj-1', [{ lastStepIdx: 3, lastGenMetaIdx: 2, lastExecMetaIdx: 1 }])[0]?.reason,
    'dangling_gen_step_reference',
  )
  db.prepare('DELETE FROM gen_metadata WHERE idx = 2').run()

  // Dangling executor_metadata.last_step_idx reference -> rejected.
  db.prepare('INSERT INTO executor_metadata (idx, data) VALUES (2, ?)').run(
    makeExecutorMetadata(42),
  )
  assert.equal(
    computeSessionTrajectoryDigests(home, 'traj-1', [{ lastStepIdx: 3, lastGenMetaIdx: 1, lastExecMetaIdx: 2 }])[0]?.reason,
    'dangling_executor_step_reference',
  )
  db.prepare('DELETE FROM executor_metadata WHERE idx = 2').run()

  // Mid-transaction trigger failure rolls back entire truncation (zero partial commit across tables).
  db.exec(`
    CREATE TRIGGER fail_exec_delete BEFORE DELETE ON executor_metadata
    BEGIN
      SELECT RAISE(ABORT, 'simulated mid-tx failure');
    END;
  `)
  assert.equal(
    truncateSessionDb(home, 'traj-1', t1, multi[0].proof.digest),
    false,
  )
  assert.deepEqual(readSessionCursors(home, 'traj-1'), {
    nextMetaIdx: 2,
    lastStepIdx: 3,
    lastExecMetaIdx: 1,
  })
  db.exec('DROP TRIGGER fail_exec_delete;')

  // Wrong expectedTrajectoryDigest refuses truncation and preserves suffix.
  assert.equal(
    truncateSessionDb(home, 'traj-1', t1, 'sha256:v1:' + '0'.repeat(64)),
    false,
  )
  assert.equal(readSessionCursors(home, 'traj-1')?.lastStepIdx, 3)

  // Valid expectedTrajectoryDigest truncates atomically.
  assert.equal(
    truncateSessionDb(home, 'traj-1', t1, multi[0].proof.digest),
    true,
  )
  assert.deepEqual(readSessionCursors(home, 'traj-1'), {
    nextMetaIdx: 1,
    lastStepIdx: 1,
    lastExecMetaIdx: 0,
  })
  db.close()
})

test('verifyDurableTurnProof and verifyToolBatchWindow prove inputs, exact images, answers, and in-place tool updates', (t) => {
  const home = makeTempHome(t)
  const { db } = openSessionDb(home, 'proof-1', { t, schemaSql: CREATE_STEPS_1529, wal: true })

  const imgBytes = Buffer.from('png-exact-bytes-1234', 'utf8')
  const imgB64 = imgBytes.toString('base64')
  const otherB64 = Buffer.from('png-different-bytes', 'utf8').toString('base64')

  // Step 0: UserInput with exact inline image (image-only, unambiguous order, outer framing).
  // Step 1: Generic 132 initially WAITING (status=9), then updated in-place to DONE (status=3) with result image!
  // Step 2: McpTool 38 DONE.
  // Step 3: PlannerResponse DONE (STOP_PATTERN=2).
  db.prepare('INSERT INTO steps (idx, step_type, status, step_payload) VALUES (0, 14, 3, ?)').run(
    makeStepOuter(14, 3, 19, makeUserInputPayload(undefined, [{ data: imgB64, mimeType: 'image/png' }])),
  )
  db.prepare('INSERT INTO steps (idx, step_type, status, step_payload) VALUES (1, 132, 9, ?)').run(
    makeGenericToolCallOnly('tc-in-place', 'read'),
  )
  // Incomplete batch must fail closed before in-place update!
  assert.equal(
    verifyToolBatchWindow(home, 'proof-1', {
      fromStepIdx: 1,
      toStepIdx: 1,
      segments: [{ sentBlocks: [], expectedCalls: [{ name: 'read' }] }],
    }).status,
    'mismatch',
  )

  // In-place update on idx=1 to DONE with correlated call_id and image result.
  const toolImgBytes = Buffer.from('tool-img-999', 'utf8')
  db.prepare('UPDATE steps SET status = 3, step_payload = ? WHERE idx = 1').run(
    makeStepOuter(
      132,
      3,
      140,
      makeGenericToolDonePayload({
        callId: 'tc-in-place',
        name: 'read',
        resultText: '',
        images: [{ bytes: toolImgBytes, mimeType: 'image/webp' }],
      }),
    ),
  )
  db.prepare('INSERT INTO steps (idx, step_type, status, step_payload) VALUES (2, 38, 3, ?)').run(
    makeMcpToolStepPayload({ id: 'tc-38', name: 'bash', argumentsJson: '{"cmd":"pwd"}', resultString: '/tmp' }),
  )
  db.prepare('INSERT INTO steps (idx, step_type, status, step_payload) VALUES (3, 15, 3, ?)').run(
    makePlannerPayload('all verified', 2),
  )

  const batchOk = verifyToolBatchWindow(home, 'proof-1', {
    fromStepIdx: 1,
    toStepIdx: 3,
    segments: [
      {
        sentBlocks: [],
        expectedCalls: [
          {
            name: 'read',
            expectedResultImages: [{ data: toolImgBytes.toString('base64'), mimeType: 'image/webp' }],
          },
          { name: 'bash', argumentsJson: '{ "cmd": "pwd" }', expectedResultText: '/tmp' },
        ],
      },
    ],
  })
  assert.equal(batchOk.status, 'proven')
  assert.equal(batchOk.batchEndStepIdx, 2)

  // Mismatched tool image bytes fail closed!
  assert.equal(
    verifyToolBatchWindow(home, 'proof-1', {
      fromStepIdx: 1,
      toStepIdx: 3,
      segments: [
        {
          sentBlocks: [],
          expectedCalls: [
            { name: 'read', expectedResultImages: [{ data: otherB64, mimeType: 'image/webp' }] },
          ],
        },
      ],
    }).status,
    'mismatch',
  )

  // v1 durable turn proof succeeds for exact image and answer.
  const turnOk = verifyDurableTurnProof(home, 'proof-1', {
    afterStepIdx: -1,
    endStepIdx: 3,
    expectedInputImages: [{ data: imgB64, mimeType: 'image/png' }],
    expectedAnswerText: 'all verified',
    expectedToolCalls: [{ name: 'read' }, { name: 'bash' }],
  })
  assert.equal(turnOk.ok, true)
  assert.equal(turnOk.inputStepIdx, 0)
  assert.equal(turnOk.answerStepIdx, 3)

  // v1 proof rejects mismatched image bytes and rejects uri/blobref-only images without inline bytes!
  assert.equal(
    verifyDurableTurnProof(home, 'proof-1', {
      afterStepIdx: -1,
      endStepIdx: 3,
      expectedInputImages: [{ data: otherB64, mimeType: 'image/png' }],
    }).reason,
    'missing_or_mismatched_input',
  )
  db.prepare('INSERT INTO steps (idx, step_type, status, step_payload) VALUES (5, 14, 3, ?), (6, 15, 3, ?)').run(
    makeUserInputPayload(undefined, [], [{ mimeType: 'image/png', uri: 'file:///tmp/x.png' }]),
    makePlannerPayload('ans2', 2),
  )
  assert.equal(
    verifyDurableTurnProof(home, 'proof-1', {
      afterStepIdx: 3,
      endStepIdx: 6,
      expectedInputImages: [{ data: imgB64, mimeType: 'image/png' }],
      expectedAnswerText: 'ans2',
    }).reason,
    'missing_or_mismatched_input',
  )

  // Mismatched internal call_id on Generic 132 fails closed!
  db.prepare('INSERT INTO steps (idx, step_type, status, step_payload) VALUES (7, 132, 3, ?)').run(
    makeGenericToolDonePayload({ callId: 'tc-a', resultCallId: 'tc-b', name: 'bash' }),
  )
  assert.equal(
    verifyToolBatchWindow(home, 'proof-1', {
      fromStepIdx: 7,
      toStepIdx: 7,
      segments: [{ sentBlocks: [], expectedCalls: [{ name: 'bash' }] }],
    }).status,
    'mismatch',
  )
  db.close()
})

test('fake-agy realistic 1.5.29 step model writes in-place tool updates, outer framing, and passes trajectory proof + atomic fork truncate', async (t) => {
  const home = makeTempHome(t)
  const fakeAgy = fileURLToPath(new URL('./fake-agy.mjs', import.meta.url))
  const bridge = new McpBridge(
    {
      authorize: () => true,
      listTools: () => [
        { name: 'read', description: 'Read', inputSchema: { type: 'object' } },
        { name: 'bash', description: 'Bash', inputSchema: { type: 'object' } },
      ],
      callTool: async (req) => ({
        content: [{ type: 'text', text: `${req.name}:ok` }],
      }),
    },
    { keepAliveMs: 5_000 },
  )
  await bridge.start()
  const proc = new AcpProcess({
    argv: [fakeAgy, '--gemini-dir', home],
    cwd: home,
    clientName: 'test',
    clientVersion: '0',
    spawn: (argv, cwd) => {
      const child = spawn(process.execPath, argv, { cwd, stdio: ['pipe', 'pipe', 'pipe'] })
      let stderr = ''
      child.stderr.on('data', (d) => { stderr += d })
      return {
        stdin: child.stdin,
        stdout: child.stdout,
        exited: new Promise((resolve) => child.on('exit', (code, signal) => resolve({ code, signal }))),
        terminate: () => child.kill(),
        stderrTail: () => stderr,
      }
    },
  })
  try {
    await proc.start(10_000)

    const mcpServers = [{
      type: 'http',
      name: 'host',
      url: `${bridge.url}/t1`,
      headers: [{ name: 'Authorization', value: 'Bearer secret' }],
    }]
    const created = await proc.newSession(
      { cwd: home, mcpServers },
      { onUpdate: () => {}, onPermission: () => ({ outcome: 'selected', optionId: 'allow-once' }) },
      10_000,
    )
    const promptText =
      'REALISTIC_TRAJECTORY\nOUTER_FRAMING\nINPLACE_CALL read {"path":"a.txt"}\nMCP38_CALL bash {"cmd":"echo 1"}'
    const res1 = await proc.prompt(created.sessionId, [
      { type: 'text', text: promptText },
    ])
    assert.equal(res1.stopReason, 'end_turn')

    const cursors1 = readSessionCursors(home, created.sessionId)
    assert.ok(cursors1 && cursors1.lastStepIdx >= 3)
    const turnData1 = readSessionTurnData(home, created.sessionId, {
      metaFloorIdx: 0,
      lastStepIdx: -1,
      checkStepsError: true,
    })
    assert.equal(turnData1?.segmentState, 'complete')

    const batch1 = verifyToolBatchWindow(home, created.sessionId, {
      fromStepIdx: 1,
      toStepIdx: cursors1.lastStepIdx,
      segments: [
        {
          sentBlocks: [],
          expectedCalls: [
            { name: 'read', expectedResultText: 'read:ok' },
            { name: 'bash', expectedResultText: 'bash:ok' },
          ],
        },
      ],
    })
    assert.equal(batch1.status, 'proven')

    const durable1 = verifyDurableTurnProof(home, created.sessionId, {
      afterStepIdx: -1,
      endStepIdx: cursors1.lastStepIdx,
      expectedInputTexts: [promptText],
      expectedAnswerText: 'RESULT(read)=read:ok | RESULT(bash)=bash:ok',
      expectedToolCalls: [
        { name: 'read', expectedResultText: 'read:ok' },
        { name: 'bash', expectedResultText: 'bash:ok' },
      ],
    })
    assert.equal(durable1.ok, true)

    // Negative checks: partial/swapped input text or extra tool step fails closed.
    assert.equal(
      verifyDurableTurnProof(home, created.sessionId, {
        afterStepIdx: -1,
        endStepIdx: cursors1.lastStepIdx,
        expectedInputTexts: ['REALISTIC_TRAJECTORY'],
      }).reason,
      'missing_or_mismatched_input',
    )
    assert.equal(
      verifyToolBatchWindow(home, created.sessionId, {
        fromStepIdx: 1,
        toStepIdx: cursors1.lastStepIdx,
        segments: [
          {
            sentBlocks: [],
            expectedCalls: [{ name: 'read', expectedResultText: 'read:ok' }],
          },
        ],
      }).reason,
      'missing_or_mismatched_tool_step',
    )

    const target1 = {
      lastStepIdx: cursors1.lastStepIdx,
      lastGenMetaIdx: cursors1.nextMetaIdx - 1,
      lastExecMetaIdx: cursors1.lastExecMetaIdx,
    }
    const digest1 = computeSessionTrajectoryDigests(home, created.sessionId, [target1])[0]
    assert.equal(digest1?.ok, true)

    // Turn 2 advances DB; fork + atomic truncate back to target1 succeeds with expectedTrajectoryDigest.
    await proc.prompt(created.sessionId, [{ type: 'text', text: 'REALISTIC_TRAJECTORY\nturn 2' }])
    const forked = await proc.forkSession(
      { sessionId: created.sessionId, cwd: home, mcpServers },
      { onUpdate: () => {}, onPermission: () => ({ outcome: 'cancelled' }) },
      10_000,
    )
    await proc.closeSession(forked.sessionId)
    assert.equal(truncateSessionDb(home, forked.sessionId, target1, digest1.proof.digest), true)
    assert.deepEqual(readSessionCursors(home, forked.sessionId), cursors1)
  } finally {
    await proc.stopAndWait()
    await bridge.close()
  }
})

test('regression: contradictory proofs, execution_id mismatches, step ordering, mixed media ambiguity, missing/shorter DBs, post-delete trigger, and multi-target isolation', (t) => {
  const home = makeTempHome(t)
  const convDir = join(home, 'agy', 'conversations')

  // 1. Contradictory tool step metadata/topCall/resCall/resTool, 38 resultUri alone, malformed args, outerErrorBytes.
  const { db: db1 } = openSessionDb(home, ('contra.db').replace(/\.db$/, ''), { t })
  const badMeta = pbBytesField(
    4,
    Buffer.concat([pbStringField(1, 'tc-meta'), pbStringField(2, 'read'), pbStringField(3, '{"a":1}')]),
  )
  // id mismatch between metadata ('tc-meta') and payload ('tc-pay').
  db1.prepare('INSERT INTO steps (idx, step_type, status, metadata, step_payload) VALUES (0, 132, 3, ?, ?)').run(
    badMeta,
    makeGenericToolDonePayload({ callId: 'tc-pay', name: 'read' }),
  )
  assert.equal(
    verifyToolBatchWindow(home, 'contra', {
      fromStepIdx: 0,
      toStepIdx: 0,
      segments: [{ sentBlocks: [], expectedCalls: [{ name: 'read' }] }],
    }).status,
    'mismatch',
  )
  // 38 resultUri alone without inline content fails closed.
  const tc38 = Buffer.concat([pbStringField(1, 'tc-uri'), pbStringField(2, 'read'), pbStringField(3, '{}')])
  db1.prepare('INSERT INTO steps (idx, step_type, status, step_payload) VALUES (1, 38, 3, ?)').run(
    Buffer.concat([pbStringField(1, 'host'), pbBytesField(2, tc38), pbStringField(8, 'file:///tmp/out.txt')]),
  )
  assert.equal(
    verifyToolBatchWindow(home, 'contra', {
      fromStepIdx: 1,
      toStepIdx: 1,
      segments: [{ sentBlocks: [], expectedCalls: [{ name: 'read' }] }],
    }).status,
    'mismatch',
  )
  // Malformed JSON args in both DB and expected MUST NOT match!
  const tcBadJson = Buffer.concat([pbStringField(1, 'tc-badj'), pbStringField(2, 'read'), pbStringField(3, '{bad')])
  db1.prepare('INSERT INTO steps (idx, step_type, status, step_payload) VALUES (2, 38, 3, ?)').run(
    Buffer.concat([pbStringField(1, 'host'), pbBytesField(2, tcBadJson), pbStringField(3, 'ok')]),
  )
  assert.equal(
    verifyToolBatchWindow(home, 'contra', {
      fromStepIdx: 2,
      toStepIdx: 2,
      segments: [{ sentBlocks: [], expectedCalls: [{ name: 'read', argumentsJson: '{bad' }] }],
    }).status,
    'mismatch',
  )
  // Non-benign outer Step:31 error_details on 132 DONE fails closed.
  const nonBenignErr = makeErrorDetailsPayload({ fullError: 'outer boom' })
  db1.prepare('INSERT INTO steps (idx, step_type, status, step_payload) VALUES (3, 132, 3, ?)').run(
    Buffer.concat([
      pbVarintField(1, 132),
      pbVarintField(4, 3),
      pbBytesField(31, nonBenignErr),
      pbBytesField(140, makeGenericToolDonePayload({ callId: 'tc-oe', name: 'read' })),
    ]),
  )
  assert.equal(
    verifyToolBatchWindow(home, 'contra', {
      fromStepIdx: 3,
      toStepIdx: 3,
      segments: [{ sentBlocks: [], expectedCalls: [{ name: 'read' }] }],
    }).status,
    'mismatch',
  )
  // Undecodable DONE 38 is never skipped in verifyToolBatchWindow.
  db1.prepare('INSERT INTO steps (idx, step_type, status, step_payload) VALUES (4, 132, 3, ?), (5, 38, 3, ?)').run(
    makeGenericToolDonePayload({ callId: 'tc-ok', name: 'read', resultText: 'ok' }),
    Buffer.from([0xff, 0xff]),
  )
  assert.equal(
    verifyToolBatchWindow(home, 'contra', {
      fromStepIdx: 4,
      toStepIdx: 5,
      segments: [{ sentBlocks: [], expectedCalls: [{ name: 'read' }] }],
    }).reason,
    'undecodable_or_invalid_tool_step',
  )
  db1.close()

  // 2. Incompatible execution_id or intervening UserInput prevents 15 from clearing 17; missing tables & shorter cursor fail closed.
  const { db: db2 } = openSessionDb(home, ('exec-id.db').replace(/\.db$/, ''), { t })
  const errDet = makeErrorDetailsPayload({ fullError: 'UNAVAILABLE (code 503): down' })
  db2.prepare('INSERT INTO steps (idx, step_type, status, metadata, error_details, step_payload) VALUES (0, 17, 7, ?, ?, ?)').run(
    pbStringField(12, 'exec-1'),
    errDet,
    makeErrorMessagePayload(errDet),
  )
  // Different execution_id ('exec-2') on DONE 15 MUST NOT clear 17 ('exec-1')!
  db2.prepare('INSERT INTO steps (idx, step_type, status, metadata, step_payload) VALUES (1, 15, 3, ?, ?)').run(
    pbStringField(12, 'exec-2'),
    makePlannerPayload('wrong-exec', 2),
  )
  assert.equal(
    readSessionTurnData(home, 'exec-id', { metaFloorIdx: null, lastStepIdx: -1, checkStepsError: true })?.hiddenError?.kind,
    'server_unavailable',
  )
  // Same execution_id ('exec-1') after an intervening 14 UserInput ALSO must not clear 17!
  db2.prepare('INSERT INTO steps (idx, step_type, status, metadata, step_payload) VALUES (2, 14, 3, ?, ?), (3, 15, 3, ?, ?)').run(
    pbStringField(12, 'exec-1'),
    makeUserInputPayload('new input'),
    pbStringField(12, 'exec-1'),
    makePlannerPayload('ans-after-input', 2),
  )
  assert.equal(
    readSessionTurnData(home, 'exec-id', { metaFloorIdx: null, lastStepIdx: -1, checkStepsError: true })?.hiddenError?.kind,
    'server_unavailable',
  )
  // Shorter cursor MAX(steps.idx)=3 when caller passes lastStepIdx=10 -> truncated_or_undecodable (never no_new_steps).
  assert.equal(
    readSessionTurnData(home, 'exec-id', { metaFloorIdx: null, lastStepIdx: 10, checkStepsError: true })?.segmentState,
    'truncated_or_undecodable',
  )
  // Missing executor_metadata -> missing_tables (never complete/no_new_steps).
  db2.exec('DROP TABLE executor_metadata;')
  assert.equal(
    readSessionTurnData(home, 'exec-id', { metaFloorIdx: null, lastStepIdx: 3, checkStepsError: true })?.segmentState,
    'missing_tables',
  )
  db2.close()

  // 3. verifyDurableTurnProof rejects reordered (15, 14), extra 15, planner-only fallback when result expected, and mixed input.
  const { db: db3 } = openSessionDb(home, ('order.db').replace(/\.db$/, ''), { t })
  db3.prepare('INSERT INTO steps (idx, step_type, status, step_payload) VALUES (0, 15, 3, ?), (1, 14, 3, ?)').run(
    makePlannerPayload('A', 2),
    makeUserInputPayload('U'),
  )
  assert.equal(
    verifyDurableTurnProof(home, 'order', { afterStepIdx: -1, endStepIdx: 1, expectedInputTexts: ['U'], expectedAnswerText: 'A' }).reason,
    'reordered_or_extra_step',
  )
  db3.prepare('INSERT INTO steps (idx, step_type, status, step_payload) VALUES (2, 14, 3, ?), (3, 15, 3, ?), (4, 15, 3, ?)').run(
    makeUserInputPayload('U2'),
    makePlannerPayload('extra', 2),
    makePlannerPayload('A2', 2),
  )
  assert.equal(
    verifyDurableTurnProof(home, 'order', { afterStepIdx: 1, endStepIdx: 4, expectedInputTexts: ['U2'], expectedAnswerText: 'A2' }).reason,
    'trailing_step_after_answer',
  )
  // Planner FUNCTION_CALL without executed tool step cannot satisfy expectedResultText!
  db3.prepare('INSERT INTO steps (idx, step_type, status, step_payload) VALUES (5, 14, 3, ?), (6, 15, 3, ?)').run(
    makeUserInputPayload('U3'),
    makePlannerPayload('call', 10, [{ id: 'c1', name: 'read', argumentsJson: '{}' }]),
  )
  assert.equal(
    verifyDurableTurnProof(home, 'order', {
      afterStepIdx: 4,
      endStepIdx: 6,
      expectedInputTexts: ['U3'],
      expectedToolCalls: [{ name: 'read', expectedResultText: 'ok' }],
    }).reason,
    'missing_or_mismatched_tool_proof',
  )
  // Ambiguous mixed text+image UserInput fails closed.
  const imgB64 = Buffer.from('img-bytes', 'utf8').toString('base64')
  db3.prepare('INSERT INTO steps (idx, step_type, status, step_payload) VALUES (7, 14, 3, ?), (8, 15, 3, ?)').run(
    makeUserInputPayload('mixed', [{ data: imgB64, mimeType: 'image/png' }]),
    makePlannerPayload('ans', 2),
  )
  assert.equal(
    verifyDurableTurnProof(home, 'order', {
      afterStepIdx: 6,
      endStepIdx: 8,
      expectedInputTexts: ['mixed'],
      expectedInputImages: [{ data: imgB64, mimeType: 'image/png' }],
      expectedAnswerText: 'ans',
    }).reason,
    'ambiguous_mixed_input_order',
  )
  db3.close()

  // 4. Multi-target computeSessionTrajectoryDigests keeps earlier valid target intact when later suffix is corrupt; DELETE trigger mutating retained row rolls back truncation.
  const { db: db4 } = openSessionDb(home, ('multi-iso.db').replace(/\.db$/, ''), { t })
  db4.prepare('INSERT INTO steps (idx, step_type, status, step_payload) VALUES (0, 14, 3, ?), (1, 15, 3, ?), (2, 14, 3, ?), (3, 15, 8, ?)').run(
    makeUserInputPayload('u1'),
    makePlannerPayload('a1', 2),
    makeUserInputPayload('u2'),
    makePlannerPayload('incomplete', 9),
  )
  db4.prepare('INSERT INTO gen_metadata (idx, data) VALUES (0, ?), (1, ?)').run(
    makeGenMetadataWithRefs([0, 1]),
    Buffer.from([0xff, 0xff]),
  )
  db4.prepare('INSERT INTO executor_metadata (idx, data) VALUES (0, ?), (1, ?)').run(
    makeExecutorMetadata(1),
    makeExecutorMetadata(99),
  )
  const resMulti = computeSessionTrajectoryDigests(home, 'multi-iso', [
    { lastStepIdx: 1, lastGenMetaIdx: 0, lastExecMetaIdx: 0 },
    { lastStepIdx: 3, lastGenMetaIdx: 1, lastExecMetaIdx: 1 },
  ])
  assert.equal(resMulti[0]?.ok, true)
  assert.equal(resMulti[1]?.ok, false)

  // DELETE trigger mutating retained step idx=1 while keeping MAX(idx)=1 fails post-delete reverification & rolls back!
  db4.exec(`
    CREATE TRIGGER mutate_retained AFTER DELETE ON steps
    BEGIN
      UPDATE steps SET step_payload = X'00' WHERE idx = 1;
    END;
  `)
  assert.equal(
    truncateSessionDb(home, 'multi-iso', { lastStepIdx: 1, lastGenMetaIdx: 0, lastExecMetaIdx: 0 }, resMulti[0].proof.digest),
    false,
  )
  assert.equal(readSessionCursors(home, 'multi-iso')?.lastStepIdx, 3)
  db4.close()
})

test('regression (#106): 101 SYSTEM_MESSAGE invalidates verification, rowLimitExceeded outranks 17, non-benign 15 errors fail, startStepIndex(-1) rejected, strict base64', (t) => {
  const home = makeTempHome(t)
  const convDir = join(home, 'agy', 'conversations')

  // 1. SYSTEM_MESSAGE=101 (outer oneof field 114) invalidates verifyDurableTurnProof, verifyToolBatchWindow, and blocks 17->15 clearing.
  const { db: db1 } = openSessionDb(home, ('sys-101.db').replace(/\.db$/, ''), { t })
  const sysPayload = makeStepOuter(101, 3, 114, pbStringField(1, 'injected system'))
  db1.prepare('INSERT INTO steps (idx, step_type, status, step_payload) VALUES (0, 14, 3, ?), (1, 101, 3, ?), (2, 15, 3, ?)').run(
    makeUserInputPayload('hi'),
    sysPayload,
    makePlannerPayload('ok', 2),
  )
  assert.equal(
    verifyDurableTurnProof(home, 'sys-101', {
      afterStepIdx: -1,
      endStepIdx: 2,
      expectedInputTexts: ['hi'],
      expectedAnswerText: 'ok',
    }).reason,
    'unexpected_step_type',
  )
  db1.prepare('INSERT INTO steps (idx, step_type, status, step_payload) VALUES (3, 132, 3, ?), (4, 101, 3, ?)').run(
    makeGenericToolDonePayload({ callId: 'tc-sys', name: 'bash' }),
    sysPayload,
  )
  assert.equal(
    verifyToolBatchWindow(home, 'sys-101', {
      fromStepIdx: 3,
      toStepIdx: 4,
      segments: [{ sentBlocks: [], expectedCalls: [{ name: 'bash' }] }],
    }).reason,
    'unexpected_prompt_in_batch',
  )
  const err503 = makeErrorDetailsPayload({ fullError: 'UNAVAILABLE (code 503): down' })
  db1.prepare('INSERT INTO steps (idx, step_type, status, metadata, error_details, step_payload) VALUES (5, 17, 7, ?, ?, ?), (6, 101, 3, ?, ?, ?), (7, 15, 3, ?, NULL, ?)').run(
    pbStringField(12, 'exec-sys'),
    err503,
    makeErrorMessagePayload(err503),
    pbStringField(12, 'exec-sys'),
    sysPayload,
    pbStringField(12, 'exec-sys'),
    makePlannerPayload('recovered?', 2),
  )
  assert.equal(
    readSessionTurnData(home, 'sys-101', { metaFloorIdx: null, lastStepIdx: 4, checkStepsError: true })?.hiddenError?.kind,
    'server_unavailable',
  )
  db1.close()

  // 2. Non-benign 15 error_details (column or outer Step:31) classifies as failure without 17, and never clears 17 in batch verification.
  const { db: db2 } = openSessionDb(home, ('err-15.db').replace(/\.db$/, ''), { t })
  const err429 = makeErrorDetailsPayload({ fullError: 'HTTP 429 RESOURCE_EXHAUSTED: rate limit' })
  // Column error_details on 15 without separate 17.
  db2.prepare('INSERT INTO steps (idx, step_type, status, error_details, step_payload) VALUES (0, 15, 7, ?, ?)').run(
    err429,
    makePlannerPayload('partial', 9),
  )
  const colErr15 = readSessionTurnData(home, 'err-15', { metaFloorIdx: null, lastStepIdx: -1, checkStepsError: true })
  assert.equal(colErr15?.segmentState, 'error')
  assert.equal(colErr15?.hiddenError?.kind, 'rate_limit')
  assert.equal(colErr15?.lastSignificantStep?.stepType, 15)

  // Outer Step:31 error_details on 15 without separate 17.
  db2.prepare('INSERT INTO steps (idx, step_type, status, step_payload) VALUES (1, 15, 3, ?)').run(
    Buffer.concat([
      pbVarintField(1, 15),
      pbVarintField(4, 3),
      pbBytesField(31, err503),
      pbBytesField(20, makePlannerPayload('outer-err', 2)),
    ]),
  )
  const outerErr15 = readSessionTurnData(home, 'err-15', { metaFloorIdx: null, lastStepIdx: 0, checkStepsError: true })
  assert.equal(outerErr15?.segmentState, 'error')
  assert.equal(outerErr15?.hiddenError?.kind, 'server_unavailable')

  // Benign error_details on 15 does not fail.
  const benignDet = makeErrorDetailsPayload({ fullError: 'benign note', isBenign: true })
  db2.prepare('INSERT INTO steps (idx, step_type, status, error_details, step_payload) VALUES (2, 15, 3, ?, ?)').run(
    benignDet,
    makePlannerPayload('clean', 2),
  )
  const benignRes = readSessionTurnData(home, 'err-15', { metaFloorIdx: null, lastStepIdx: 1, checkStepsError: true })
  assert.equal(benignRes?.segmentState, 'complete')
  assert.equal(benignRes?.hiddenError, undefined)

  // Batch verification: 15 with non-benign column or outer error MUST NOT clear 17.
  db2.prepare('INSERT INTO steps (idx, step_type, status, metadata, error_details, step_payload) VALUES (3, 17, 7, ?, ?, ?), (4, 132, 3, ?, NULL, ?), (5, 15, 3, ?, ?, ?)').run(
    pbStringField(12, 'exec-b'),
    err503,
    makeErrorMessagePayload(err503),
    pbStringField(12, 'exec-b'),
    makeGenericToolDonePayload({ callId: 'tc-b1', name: 'bash' }),
    pbStringField(12, 'exec-b'),
    err429,
    makePlannerPayload('done-with-err', 2),
  )
  assert.equal(
    verifyToolBatchWindow(home, 'err-15', {
      fromStepIdx: 3,
      toStepIdx: 5,
      segments: [{ sentBlocks: [], expectedCalls: [{ name: 'bash' }] }],
    }).reason,
    'unrecovered_step_error',
  )
  db2.prepare('INSERT INTO steps (idx, step_type, status, metadata, error_details, step_payload) VALUES (6, 17, 7, ?, ?, ?), (7, 132, 3, ?, NULL, ?), (8, 15, 3, ?, NULL, ?)').run(
    pbStringField(12, 'exec-b2'),
    err503,
    makeErrorMessagePayload(err503),
    pbStringField(12, 'exec-b2'),
    makeGenericToolDonePayload({ callId: 'tc-b2', name: 'bash' }),
    pbStringField(12, 'exec-b2'),
    Buffer.concat([
      pbVarintField(1, 15),
      pbVarintField(4, 3),
      pbBytesField(31, err429),
      pbBytesField(20, makePlannerPayload('done-outer-err', 2)),
    ]),
  )
  assert.equal(
    verifyToolBatchWindow(home, 'err-15', {
      fromStepIdx: 6,
      toStepIdx: 8,
      segments: [{ sentBlocks: [], expectedCalls: [{ name: 'bash' }] }],
    }).reason,
    'unrecovered_step_error',
  )
  db2.close()

  // 3. readSessionTurnData rowLimitExceeded outranks earlier lastSignificant=error.
  const { db: db3 } = openSessionDb(home, ('trunc-17.db').replace(/\.db$/, ''), { t })
  db3.prepare('INSERT INTO steps (idx, step_type, status, error_details, step_payload) VALUES (0, 17, 7, ?, ?)').run(
    err503,
    makeErrorMessagePayload(err503),
  )
  const insAux = db3.prepare('INSERT INTO steps (idx, step_type, status, step_payload) VALUES (?, 23, 3, ?)')
  for (let i = 1; i <= 515; i++) {
    insAux.run(i, Buffer.from('a'))
  }
  const truncOut = readSessionTurnData(home, 'trunc-17', {
    metaFloorIdx: null,
    lastStepIdx: -1,
    checkStepsError: true,
  })
  assert.equal(truncOut?.segmentState, 'truncated_or_undecodable')
  assert.equal(truncOut?.hiddenError, undefined)
  db3.close()

  // 4. computeSessionTrajectoryDigests rejects startStepIndex when lastStepIdx=-1 (no maxAllowed>=0 bypass).
  const { db: db4 } = openSessionDb(home, ('start-neg1.db').replace(/\.db$/, ''), { t })
  db4.prepare('INSERT INTO gen_metadata (idx, data) VALUES (0, ?)').run(
    pbBytesField(1, pbBytesField(9, pbVarintField(1, 0))),
  )
  assert.equal(
    computeSessionTrajectoryDigests(home, 'start-neg1', [
      { lastStepIdx: -1, lastGenMetaIdx: 0, lastExecMetaIdx: -1 },
    ])[0]?.reason,
    'dangling_gen_start_reference',
  )
  db4.close()

  // 5. Strict base64 validation rejects non-canonical/malformed encodings before decoding.
  const { db: db5 } = openSessionDb(home, ('b64-strict.db').replace(/\.db$/, ''), { t })
  const expectedGood = Buffer.from('f', 'utf8').toString('base64') // 'Zg=='
  const badBase64s = [
    'Zg==!', // non-base64 char
    'Zg', // missing padding
    'Z=g=', // misplaced '='
    'Zg ==', // whitespace
    'Zh==', // non-zero trailing padding bits decoding to same 'f'
  ]
  for (let i = 0; i < badBase64s.length; i++) {
    const uIdx = i * 2
    const aIdx = uIdx + 1
    db5.prepare('INSERT INTO steps (idx, step_type, status, step_payload) VALUES (?, 14, 3, ?), (?, 15, 3, ?)').run(
      uIdx,
      makeUserInputPayload(undefined, [{ data: badBase64s[i], mimeType: 'image/png' }]),
      aIdx,
      makePlannerPayload('ans', 2),
    )
    assert.equal(
      verifyDurableTurnProof(home, 'b64-strict', {
        afterStepIdx: uIdx - 1,
        endStepIdx: aIdx,
        expectedInputImages: [{ data: expectedGood, mimeType: 'image/png' }],
        expectedAnswerText: 'ans',
      }).reason,
      'missing_or_mismatched_input',
      `expected strict base64 rejection for ${JSON.stringify(badBase64s[i])}`,
    )
  }
  db5.close()
})

test('regression (CP2 r2): await_tools reconciliation, invalid executionId non-clearable in readSessionTurnData, and resolved Generic mixed media ambiguity', (t) => {
  const home = makeTempHome(t)
  const convDir = join(home, 'agy', 'conversations')

  // 1. verifyDurableTurnProof enforces await_tools reconciliation in order.
  const { db: db1 } = openSessionDb(home, ('await-tools.db').replace(/\.db$/, ''), { t })

  // 14(U) -> DONE 15(FUNCTION_CALL x) -> DONE 15(STOP 'A') with no execution MUST fail for both no-tools and x!
  db1.prepare('INSERT INTO steps (idx, step_type, status, step_payload) VALUES (0, 14, 3, ?), (1, 15, 3, ?), (2, 15, 3, ?)').run(
    makeUserInputPayload('U1'),
    makePlannerPayload('', 10, [{ id: 'cx', name: 'x', argumentsJson: '{"k":1}' }]),
    makePlannerPayload('A', 2),
  )
  assert.equal(
    verifyDurableTurnProof(home, 'await-tools', {
      afterStepIdx: -1,
      endStepIdx: 2,
      expectedInputTexts: ['U1'],
      expectedAnswerText: 'A',
    }).reason,
    'missing_or_mismatched_tool_proof',
  )
  assert.equal(
    verifyDurableTurnProof(home, 'await-tools', {
      afterStepIdx: -1,
      endStepIdx: 2,
      expectedInputTexts: ['U1'],
      expectedAnswerText: 'A',
      expectedToolCalls: [{ name: 'x' }],
    }).reason,
    'missing_or_mismatched_tool_proof',
  )

  // 14(U) -> DONE 15(FUNCTION_CALL x) -> 132(y) -> DONE 15(STOP 'A') MUST fail even when expectedToolCalls=[y]!
  db1.prepare('INSERT INTO steps (idx, step_type, status, step_payload) VALUES (3, 14, 3, ?), (4, 15, 3, ?), (5, 132, 3, ?), (6, 15, 3, ?)').run(
    makeUserInputPayload('U2'),
    makePlannerPayload('', 10, [{ id: 'cx', name: 'x', argumentsJson: '{}' }]),
    makeGenericToolDonePayload({ callId: 'cy', name: 'y', resultText: 'ok' }),
    makePlannerPayload('A', 2),
  )
  assert.equal(
    verifyDurableTurnProof(home, 'await-tools', {
      afterStepIdx: 2,
      endStepIdx: 6,
      expectedInputTexts: ['U2'],
      expectedAnswerText: 'A',
      expectedToolCalls: [{ name: 'y' }],
    }).reason,
    'missing_or_mismatched_tool_proof',
  )

  // 14(U) -> DONE 15(FUNCTION_CALL x) -> 132(y) without trailing 15 also fails reconciliation.
  assert.equal(
    verifyDurableTurnProof(home, 'await-tools', {
      afterStepIdx: 2,
      endStepIdx: 5,
      expectedInputTexts: ['U2'],
      expectedToolCalls: [{ name: 'y' }],
    }).reason,
    'missing_or_mismatched_tool_proof',
  )

  // Reversed execution order [x2, x1] against planner [x1, x2] fails.
  db1.prepare('INSERT INTO steps (idx, step_type, status, step_payload) VALUES (7, 14, 3, ?), (8, 15, 3, ?), (9, 132, 3, ?), (10, 132, 3, ?), (11, 15, 3, ?)').run(
    makeUserInputPayload('U3'),
    makePlannerPayload('', 10, [
      { id: 'c1', name: 'read', argumentsJson: '{}' },
      { id: 'c2', name: 'bash', argumentsJson: '{}' },
    ]),
    makeGenericToolDonePayload({ callId: 'c2', name: 'bash', resultText: 'b' }),
    makeGenericToolDonePayload({ callId: 'c1', name: 'read', resultText: 'r' }),
    makePlannerPayload('A3', 2),
  )
  assert.equal(
    verifyDurableTurnProof(home, 'await-tools', {
      afterStepIdx: 6,
      endStepIdx: 11,
      expectedInputTexts: ['U3'],
      expectedAnswerText: 'A3',
      expectedToolCalls: [{ name: 'bash' }, { name: 'read' }],
    }).reason,
    'missing_or_mismatched_tool_proof',
  )

  // FUNCTION_CALL with 0 toolCalls followed by STOP fails.
  db1.prepare('INSERT INTO steps (idx, step_type, status, step_payload) VALUES (12, 14, 3, ?), (13, 15, 3, ?), (14, 15, 3, ?)').run(
    makeUserInputPayload('U4'),
    makePlannerPayload('', 10, []),
    makePlannerPayload('A4', 2),
  )
  assert.equal(
    verifyDurableTurnProof(home, 'await-tools', {
      afterStepIdx: 11,
      endStepIdx: 14,
      expectedInputTexts: ['U4'],
      expectedAnswerText: 'A4',
    }).reason,
    'missing_or_mismatched_tool_proof',
  )

  // Valid multi-round 14 -> 15(FUNCTION_CALL [read]) -> 132(read) -> 15(FUNCTION_CALL [bash]) -> 38(bash) -> 15(STOP 'A5') passes!
  const readMeta = pbBytesField(
    4,
    Buffer.concat([pbStringField(1, 'cr'), pbStringField(2, 'read'), pbStringField(3, '{}')]),
  )
  db1.prepare('INSERT INTO steps (idx, step_type, status, metadata, step_payload) VALUES (15, 14, 3, NULL, ?), (16, 15, 3, NULL, ?), (17, 132, 3, ?, ?), (18, 15, 3, NULL, ?), (19, 38, 3, NULL, ?), (20, 15, 3, NULL, ?)').run(
    makeUserInputPayload('U5'),
    makePlannerPayload('', 10, [{ id: 'cr', name: 'read', argumentsJson: '{}' }]),
    readMeta,
    makeGenericToolDonePayload({ callId: 'cr', name: 'read', resultText: 'r-ok' }),
    makePlannerPayload('', 10, [{ id: 'cb', name: 'bash', argumentsJson: '{"cmd":"ls"}' }]),
    makeMcpToolStepPayload({ id: 'cb', name: 'bash', argumentsJson: '{ "cmd": "ls" }', resultString: 'b-ok' }),
    makePlannerPayload('A5', 2),
  )
  const validMultiRound = verifyDurableTurnProof(home, 'await-tools', {
    afterStepIdx: 14,
    endStepIdx: 20,
    expectedInputTexts: ['U5'],
    expectedAnswerText: 'A5',
    expectedToolCalls: [
      { name: 'read', agyToolCallId: 'cr', expectedResultText: 'r-ok' },
      { name: 'bash', agyToolCallId: 'cb', expectedResultText: 'b-ok' },
    ],
  })
  assert.equal(validMultiRound.ok, true)
  db1.close()

  // 2. readSessionTurnData preserves invalid executionId evidence as non-clearable across contradictory/truncated/malformed IDs.
  const errDet = makeErrorDetailsPayload({ fullError: 'UNAVAILABLE (code 503): down' })
  const checkInvalid17CannotClear = (name, rowSetup) => {
    const { db: db } = openSessionDb(home, (`${name}.db`).replace(/\.db$/, ''), { t })
    rowSetup(db)
    db.prepare('INSERT INTO steps (idx, step_type, status, metadata, step_payload) VALUES (1, 15, 3, NULL, ?)').run(
      makePlannerPayload('recovered?', 2),
    )
    const out = readSessionTurnData(home, name, {
      metaFloorIdx: null,
      lastStepIdx: -1,
      checkStepsError: true,
    })
    assert.equal(out?.segmentState, 'error', `${name} must remain error`)
    assert.equal(out?.hiddenError?.kind, 'server_unavailable', `${name} hiddenError must persist`)
    db.close()
  }

  // Contradictory col metadata vs outer Step metadata on 17.
  checkInvalid17CannotClear('exec-contra-17', (db) => {
    const outer17 = Buffer.concat([
      pbVarintField(1, 17),
      pbVarintField(4, 7),
      pbBytesField(5, pbStringField(12, 'exec-outer')),
      pbBytesField(24, makeErrorMessagePayload(errDet)),
    ])
    db.prepare('INSERT INTO steps (idx, step_type, status, metadata, error_details, step_payload) VALUES (0, 17, 7, ?, ?, ?)').run(
      pbStringField(12, 'exec-col'),
      errDet,
      outer17,
    )
  })
  // Malformed protobuf metadata on 17.
  checkInvalid17CannotClear('exec-badproto-17', (db) => {
    db.prepare('INSERT INTO steps (idx, step_type, status, metadata, error_details, step_payload) VALUES (0, 17, 7, ?, ?, ?)').run(
      Buffer.from([0xff, 0xff]),
      errDet,
      makeErrorMessagePayload(errDet),
    )
  })
  // Empty executionId string on 17.
  checkInvalid17CannotClear('exec-empty-17', (db) => {
    db.prepare('INSERT INTO steps (idx, step_type, status, metadata, error_details, step_payload) VALUES (0, 17, 7, ?, ?, ?)').run(
      pbStringField(12, ''),
      errDet,
      makeErrorMessagePayload(errDet),
    )
  })
  // Truncated metadata (>262144 bytes) on 17.
  checkInvalid17CannotClear('exec-truncmeta-17', (db) => {
    db.prepare('INSERT INTO steps (idx, step_type, status, metadata, error_details, step_payload) VALUES (0, 17, 7, ?, ?, ?)').run(
      pbStringField(12, 'x'.repeat(270_000)),
      errDet,
      makeErrorMessagePayload(errDet),
    )
  })
  // Truncated step_payload (>262144 bytes) on 17 (outer metadata unreadable).
  checkInvalid17CannotClear('exec-truncpay-17', (db) => {
    const bigErr = makeErrorDetailsPayload({ fullError: `UNAVAILABLE (code 503): ${'a'.repeat(270_000)}` })
    db.prepare('INSERT INTO steps (idx, step_type, status, metadata, error_details, step_payload) VALUES (0, 17, 7, NULL, ?, ?)').run(
      errDet,
      makeStepOuter(17, 7, 24, makeErrorMessagePayload(bigErr)),
    )
  })
  // 15 with non-benign error AND malformed metadata MUST NOT be cleared by later DONE 15 without ID.
  checkInvalid17CannotClear('exec-err15-badmeta', (db) => {
    db.prepare('INSERT INTO steps (idx, step_type, status, metadata, error_details, step_payload) VALUES (0, 15, 7, ?, ?, ?)').run(
      Buffer.from([0xff, 0xff]),
      errDet,
      makePlannerPayload('partial', 9),
    )
  })

  // Malformed/contradictory/empty executionId on DONE 15 itself never clears 17 and never yields complete.
  const { db: dbPlannerBad } = openSessionDb(home, ('exec-bad-planner.db').replace(/\.db$/, ''), { t })
  dbPlannerBad.prepare('INSERT INTO steps (idx, step_type, status, metadata, step_payload) VALUES (0, 15, 3, ?, ?)').run(
    pbStringField(12, ''),
    makePlannerPayload('ok?', 2),
  )
  assert.equal(
    readSessionTurnData(home, 'exec-bad-planner', { metaFloorIdx: null, lastStepIdx: -1, checkStepsError: true })?.segmentState,
    'truncated_or_undecodable',
  )
  dbPlannerBad.prepare('INSERT INTO steps (idx, step_type, status, metadata, error_details, step_payload) VALUES (1, 17, 7, NULL, ?, ?), (2, 15, 3, ?, NULL, ?)').run(
    errDet,
    makeErrorMessagePayload(errDet),
    Buffer.from([0xff, 0xff]),
    makePlannerPayload('bad-meta-clear?', 2),
  )
  assert.equal(
    readSessionTurnData(home, 'exec-bad-planner', { metaFloorIdx: null, lastStepIdx: 0, checkStepsError: true })?.segmentState,
    'error',
  )
  dbPlannerBad.close()

  // 3. Generic 132 mixed result across outer resText + resTool.images (or resTool.resultText/error + outer resImages) sets ambiguousMixedOrder=true and fails verification.
  const imgBytes = Buffer.from('generic-mixed-img', 'utf8')
  const imgB64 = imgBytes.toString('base64')
  const imgMedia = Buffer.concat([pbStringField(1, 'image/png'), pbBytesField(2, imgBytes)])
  const callBuf = makeGenericToolCallOnly('tc-mix', 'read')
  const genaiImgVal = pbBytesField(
    7,
    pbBytesField(11, Buffer.concat([pbBytesField(2, imgBytes), pbStringField(8, 'image/png')])),
  )

  // 3a: outer resText (field 2->1) + resTool.images (field 2->9->7->7->images).
  const payload3a = Buffer.concat([
    pbBytesField(
      2,
      Buffer.concat([
        pbStringField(1, 'caption'),
        pbBytesField(
          9,
          Buffer.concat([
            pbStringField(1, 'tc-mix'),
            pbBytesField(7, Buffer.concat([pbStringField(1, 'read'), pbStringField(2, 'host'), pbBytesField(7, genaiImgVal)])),
          ]),
        ),
      ]),
    ),
    callBuf,
  ])
  const parsed3a = extractVerifiedToolStep({
    idx: 0,
    stepType: 132,
    status: 3,
    metadataBytes: null,
    errorDetailsBytes: null,
    payloadBytes: payload3a,
  })
  assert.equal(parsed3a?.ambiguousMixedOrder, true)

  // 3b: resTool.resultText (field 2->9->7->7->text) + outer resImages (field 2->4).
  const payload3b = Buffer.concat([
    pbBytesField(
      2,
      Buffer.concat([
        pbBytesField(4, imgMedia),
        pbBytesField(
          9,
          Buffer.concat([
            pbStringField(1, 'tc-mix'),
            pbBytesField(7, Buffer.concat([pbStringField(1, 'read'), pbStringField(2, 'host'), pbBytesField(7, pbStringField(3, 'caption'))])),
          ]),
        ),
      ]),
    ),
    callBuf,
  ])
  const parsed3b = extractVerifiedToolStep({
    idx: 1,
    stepType: 132,
    status: 3,
    metadataBytes: null,
    errorDetailsBytes: null,
    payloadBytes: payload3b,
  })
  assert.equal(parsed3b?.ambiguousMixedOrder, true)

  // 3c: resTool.error (field 2->9->20) + outer resImages (field 2->4).
  const payload3c = Buffer.concat([
    pbBytesField(
      2,
      Buffer.concat([
        pbBytesField(4, imgMedia),
        pbBytesField(
          9,
          Buffer.concat([
            pbStringField(1, 'tc-mix'),
            pbBytesField(7, Buffer.concat([pbStringField(1, 'read'), pbStringField(2, 'host')])),
            pbStringField(20, 'boom'),
          ]),
        ),
      ]),
    ),
    callBuf,
  ])
  const parsed3c = extractVerifiedToolStep({
    idx: 2,
    stepType: 132,
    status: 3,
    metadataBytes: null,
    errorDetailsBytes: null,
    payloadBytes: payload3c,
  })
  assert.equal(parsed3c?.ambiguousMixedOrder, true)

  const { db: dbMix } = openSessionDb(home, ('gen-mix.db').replace(/\.db$/, ''), { t })
  dbMix.prepare('INSERT INTO steps (idx, step_type, status, step_payload) VALUES (0, 132, 3, ?), (1, 132, 3, ?), (2, 132, 3, ?)').run(
    payload3a,
    payload3b,
    payload3c,
  )
  for (const idx of [0, 1, 2]) {
    const expectedText = idx === 2 ? 'boom' : 'caption'
    assert.equal(
      verifyToolBatchWindow(home, 'gen-mix', {
        fromStepIdx: idx,
        toStepIdx: idx,
        segments: [
          {
            sentBlocks: [],
            expectedCalls: [
              {
                name: 'read',
                expectedResultText: expectedText,
                expectedResultImages: [{ data: imgB64, mimeType: 'image/png' }],
              },
            ],
          },
        ],
      }).status,
      'mismatch',
      `mixed text+image idx=${idx} must fail verification`,
    )
    assert.equal(
      verifyToolBatchWindow(home, 'gen-mix', {
        fromStepIdx: idx,
        toStepIdx: idx,
        segments: [
          {
            sentBlocks: [],
            expectedCalls: [{ name: 'read', expectedResultText: expectedText }],
          },
        ],
      }).status,
      'mismatch',
      `mixed text-only check idx=${idx} must fail verification`,
    )
    assert.equal(
      verifyToolBatchWindow(home, 'gen-mix', {
        fromStepIdx: idx,
        toStepIdx: idx,
        segments: [
          {
            sentBlocks: [],
            expectedCalls: [
              {
                name: 'read',
                expectedResultImages: [{ data: imgB64, mimeType: 'image/png' }],
              },
            ],
          },
        ],
      }).status,
      'mismatch',
      `mixed image-only check idx=${idx} must fail verification`,
    )
  }
  dbMix.close()
})

test('regression (#125): verifyToolBatchWindow verified leading DONE 14 and empty resultText matching without faking no-result', (t) => {
  const home = makeTempHome(t)
  const convDir = join(home, 'agy', 'conversations')

  // 1. Leading DONE 14 verification in verifyToolBatchWindow.
  const { db: db1 } = openSessionDb(home, ('lead-14.db').replace(/\.db$/, ''), { t })
  db1.prepare('INSERT INTO steps (idx, step_type, status, step_payload) VALUES (0, 14, 3, ?), (1, 132, 3, ?)').run(
    makeUserInputPayload('turn 1 prompt'),
    makeGenericToolDonePayload({ callId: 'tc1', name: 'read', resultText: 'ok' }),
  )
  // Without sentBlocks, leading 14 is rejected.
  assert.equal(
    verifyToolBatchWindow(home, 'lead-14', {
      fromStepIdx: 0,
      toStepIdx: 1,
      segments: [{ sentBlocks: [], expectedCalls: [{ name: 'read', expectedResultText: 'ok' }] }],
    }).reason,
    'unexpected_prompt_in_batch',
  )
  // With matching sentBlocks, leading DONE 14 succeeds and returns leadingInputStepIdx.
  const okLead = verifyToolBatchWindow(home, 'lead-14', {
    fromStepIdx: 0,
    toStepIdx: 1,
    segments: [
      {
        sentBlocks: [{ type: 'text', text: 'turn 1 prompt' }],
        expectedCalls: [{ name: 'read', expectedResultText: 'ok' }],
      },
    ],
  })
  assert.equal(okLead.status, 'proven')
  assert.equal(okLead.leadingInputStepIdx, 0)
  assert.equal(okLead.batchEndStepIdx, 1)

  // Mismatched leading text fails.
  assert.equal(
    verifyToolBatchWindow(home, 'lead-14', {
      fromStepIdx: 0,
      toStepIdx: 1,
      segments: [
        {
          sentBlocks: [{ type: 'text', text: 'wrong prompt' }],
          expectedCalls: [{ name: 'read', expectedResultText: 'ok' }],
        },
      ],
    }).reason,
    'missing_or_mismatched_input',
  )
  const imgBytes = Buffer.from('lead-img-bytes', 'utf8')
  const imgB64 = imgBytes.toString('base64')
  // Missing leading 14 (starting directly at tool idx=1) fails when sentBlocks is supplied.
  assert.equal(
    verifyToolBatchWindow(home, 'lead-14', {
      fromStepIdx: 1,
      toStepIdx: 1,
      segments: [
        {
          sentBlocks: [{ type: 'text', text: 'turn 1 prompt' }],
          expectedCalls: [{ name: 'read', expectedResultText: 'ok' }],
        },
      ],
    }).reason,
    'missing_or_mismatched_input',
  )

  // Leading image-only DONE 14 verifies exact image bytes.
  db1.prepare('INSERT INTO steps (idx, step_type, status, step_payload) VALUES (2, 14, 3, ?), (3, 132, 3, ?)').run(
    makeUserInputPayload(undefined, [{ data: imgB64, mimeType: 'image/png' }]),
    makeGenericToolDonePayload({ callId: 'tc2', name: 'bash', resultText: 'done' }),
  )
  assert.equal(
    verifyToolBatchWindow(home, 'lead-14', {
      fromStepIdx: 2,
      toStepIdx: 3,
      segments: [
        {
          sentBlocks: [{ type: 'image', data: imgB64, mimeType: 'image/png' }],
          expectedCalls: [{ name: 'bash', expectedResultText: 'done' }],
        },
      ],
    }).status,
    'proven',
  )
  assert.equal(
    verifyToolBatchWindow(home, 'lead-14', {
      fromStepIdx: 2,
      toStepIdx: 3,
      segments: [
        {
          sentBlocks: [{ type: 'image', data: Buffer.from('other', 'utf8').toString('base64'), mimeType: 'image/png' }],
          expectedCalls: [{ name: 'bash', expectedResultText: 'done' }],
        },
      ],
    }).reason,
    'missing_or_mismatched_input',
  )

  // agy 1.5.29 step 14 stores text (2, 3.1) and ordered Media (9) separately.
  const media = (bytes, extra = Buffer.alloc(0)) => pbBytesField(9, Buffer.concat([
    pbStringField(1, 'image/png'), pbBytesField(2, bytes), extra,
  ]))
  const first = { type: 'image', data: imgB64, mimeType: 'image/png' }
  const second = { ...first, data: 'Yg==' }
  const sentBlocks = [{ type: 'text', text: 'a' }, first, { type: 'text', text: 'b' }, second]
  const verifySent = (overrides = {}) => verifyToolBatchWindow(home, 'lead-14', {
    fromStepIdx: 2,
    toStepIdx: 3,
    segments: [
      {
        sentBlocks: overrides.sentBlocks ?? sentBlocks,
        expectedCalls: [{ name: 'bash', expectedResultText: 'done' }],
      },
    ],
    ...(overrides.toStepIdx !== undefined || 'toStepIdx' in overrides ? { toStepIdx: overrides.toStepIdx } : {}),
  })
  const setInput = (extra = Buffer.alloc(0), payload = Buffer.alloc(0)) => {
    db1.prepare('UPDATE steps SET step_payload = ? WHERE idx = 2').run(Buffer.concat([
      pbStringField(2, 'ab'), pbBytesField(3, pbStringField(1, 'a')),
      pbBytesField(3, pbStringField(1, 'b')), extra, media(imgBytes, payload), media(Buffer.from('b')),
    ]))
  }
  setInput()
  assert.equal(verifySent().status, 'proven')
  assert.equal(verifySent({ toStepIdx: undefined }).reason, 'invalid_args')
  for (const blocks of [
    [sentBlocks[0], second, sentBlocks[2], first],
    [{ type: 'text', text: 'changed' }, first, second],
    [...sentBlocks.slice(0, 3), { ...second, mimeType: 'image/jpeg' }],
    [...sentBlocks.slice(0, 3), { ...second, data: 'Yw==' }],
  ]) assert.equal(verifySent({ sentBlocks: blocks }).reason, 'missing_or_mismatched_input')
  setInput(pbBytesField(3, pbBytesField(2, Buffer.alloc(0))))
  assert.equal(verifySent().status, 'mismatch', 'unresolved context scope is not literal input')
  for (const field of [3, 18]) {
    setInput(undefined, pbBytesField(field, Buffer.from('other')))
    assert.equal(verifySent().status, 'mismatch', 'another Media payload overrides inline_data')
  }

  // Rejects 14 following a tool, second 14, non-DONE 14, and 101 SYSTEM_MESSAGE.
  db1.prepare('INSERT INTO steps (idx, step_type, status, step_payload) VALUES (4, 132, 3, ?), (5, 14, 3, ?)').run(
    makeGenericToolDonePayload({ callId: 'tc3', name: 'read', resultText: 'ok' }),
    makeUserInputPayload('after-tool'),
  )
  assert.equal(
    verifyToolBatchWindow(home, 'lead-14', {
      fromStepIdx: 4,
      toStepIdx: 5,
      segments: [
        {
          sentBlocks: [{ type: 'text', text: 'after-tool' }],
          expectedCalls: [{ name: 'read' }],
        },
      ],
    }).reason,
    'missing_or_mismatched_input',
  )
  db1.prepare('INSERT INTO steps (idx, step_type, status, step_payload) VALUES (6, 14, 3, ?), (7, 14, 3, ?), (8, 132, 3, ?)').run(
    makeUserInputPayload('first'),
    makeUserInputPayload('second'),
    makeGenericToolDonePayload({ callId: 'tc4', name: 'read', resultText: 'ok' }),
  )
  assert.equal(
    verifyToolBatchWindow(home, 'lead-14', {
      fromStepIdx: 6,
      toStepIdx: 8,
      segments: [
        {
          sentBlocks: [{ type: 'text', text: 'first' }],
          expectedCalls: [{ name: 'read' }],
        },
      ],
    }).reason,
    'unexpected_prompt_in_batch',
  )
  db1.prepare('INSERT INTO steps (idx, step_type, status, step_payload) VALUES (9, 14, 8, ?), (10, 132, 3, ?)').run(
    makeUserInputPayload('pending'),
    makeGenericToolDonePayload({ callId: 'tc5', name: 'read', resultText: 'ok' }),
  )
  assert.equal(
    verifyToolBatchWindow(home, 'lead-14', {
      fromStepIdx: 9,
      toStepIdx: 10,
      segments: [
        {
          sentBlocks: [{ type: 'text', text: 'pending' }],
          expectedCalls: [{ name: 'read' }],
        },
      ],
    }).reason,
    'user_input_not_done',
  )
  db1.prepare('INSERT INTO steps (idx, step_type, status, step_payload) VALUES (11, 101, 3, ?), (12, 132, 3, ?)').run(
    makeStepOuter(101, 3, 114, pbStringField(1, 'sys')),
    makeGenericToolDonePayload({ callId: 'tc6', name: 'read', resultText: 'ok' }),
  )
  assert.equal(
    verifyToolBatchWindow(home, 'lead-14', {
      fromStepIdx: 11,
      toStepIdx: 12,
      segments: [
        {
          sentBlocks: [{ type: 'text', text: 'sys' }],
          expectedCalls: [{ name: 'read' }],
        },
      ],
    }).reason,
    'unexpected_prompt_in_batch',
  )
  db1.close()

  // 2. Empty resultText matching ((actual.resultText ?? '') === expectedResultText) & rejecting faked no-result rows.
  const { db: db2 } = openSessionDb(home, ('empty-tool-res.db').replace(/\.db$/, ''), { t })
  const toolImg = Buffer.from('tool-only-img', 'utf8')
  const toolImgB64 = toolImg.toString('base64')

  // idx 0: 132 image-only (GenaiContent with image, no text -> actual.resultText is undefined).
  // idx 1: 132 explicit empty string result (GenaiValue field 3 = '').
  // idx 2: 38 image-only (no field 3, field 6 Media).
  // idx 3: 38 explicit empty string result (field 3 = '').
  // idx 4: 132 non-empty text 'extra' (must fail expectedResultText: '').
  // idx 5: 132 call-only (no resTool at all).
  // idx 6: 132 resTool with empty GenaiValue (sf=7 empty bytes).
  // idx 7: 132 resTool with null_value GenaiValue (sf=7 field 1=0).
  // idx 8: 132 resTool with empty GenaiContent (sf=7 field 7 empty bytes).
  // idx 9: 38 with no field 3 and no images.
  db2.prepare('INSERT INTO steps (idx, step_type, status, step_payload) VALUES (0, 132, 3, ?)').run(
    makeGenericToolDonePayload({
      callId: 't-img',
      name: 'read',
      resultText: '',
      images: [{ bytes: toolImg, mimeType: 'image/png' }],
    }),
  )
  db2.prepare('INSERT INTO steps (idx, step_type, status, step_payload) VALUES (1, 132, 3, ?)').run(
    makeGenericToolDonePayload({ callId: 't-empty', name: 'read', resultText: '' }),
  )
  db2.prepare('INSERT INTO steps (idx, step_type, status, step_payload) VALUES (2, 38, 3, ?)').run(
    Buffer.concat([
      pbStringField(1, 'host'),
      pbBytesField(2, Buffer.concat([pbStringField(1, 't-38img'), pbStringField(2, 'read'), pbStringField(3, '{}')])),
      pbBytesField(6, Buffer.concat([pbStringField(1, 'image/png'), pbBytesField(2, toolImg)])),
    ]),
  )
  db2.prepare('INSERT INTO steps (idx, step_type, status, step_payload) VALUES (3, 38, 3, ?)').run(
    makeMcpToolStepPayload({ id: 't-38empty', name: 'read', resultString: '' }),
  )
  db2.prepare('INSERT INTO steps (idx, step_type, status, step_payload) VALUES (4, 132, 3, ?)').run(
    makeGenericToolDonePayload({ callId: 't-extra', name: 'read', resultText: 'extra' }),
  )
  const mk132WithVal = (id, valBuf) => {
    const tr = Buffer.concat([
      pbStringField(1, id),
      pbBytesField(7, Buffer.concat([pbStringField(1, 'read'), pbStringField(2, 'host'), pbBytesField(7, valBuf)])),
    ])
    return Buffer.concat([pbBytesField(2, pbBytesField(9, tr)), makeGenericToolCallOnly(id, 'read')])
  }
  db2.prepare('INSERT INTO steps (idx, step_type, status, step_payload) VALUES (5, 132, 3, ?), (6, 132, 3, ?), (7, 132, 3, ?), (8, 132, 3, ?), (9, 38, 3, ?)').run(
    makeGenericToolCallOnly('t-nores', 'read'),
    mk132WithVal('t-emptygv', Buffer.alloc(0)),
    mk132WithVal('t-nullgv', pbVarintField(1, 0)),
    mk132WithVal('t-emptygc', pbBytesField(7, Buffer.alloc(0))),
    Buffer.concat([
      pbStringField(1, 'host'),
      pbBytesField(2, Buffer.concat([pbStringField(1, 't-38nores'), pbStringField(2, 'read'), pbStringField(3, '{}')])),
    ]),
  )

  assert.equal(
    verifyToolBatchWindow(home, 'empty-tool-res', {
      fromStepIdx: 0,
      toStepIdx: 0,
      segments: [
        {
          sentBlocks: [],
          expectedCalls: [
            {
              name: 'read',
              expectedResultText: '',
              expectedResultImages: [{ data: toolImgB64, mimeType: 'image/png' }],
            },
          ],
        },
      ],
    }).status,
    'proven',
  )
  assert.equal(
    verifyToolBatchWindow(home, 'empty-tool-res', {
      fromStepIdx: 1,
      toStepIdx: 1,
      segments: [{ sentBlocks: [], expectedCalls: [{ name: 'read', expectedResultText: '', expectedResultImages: [] }] }],
    }).status,
    'proven',
  )
  assert.equal(
    verifyToolBatchWindow(home, 'empty-tool-res', {
      fromStepIdx: 2,
      toStepIdx: 2,
      segments: [
        {
          sentBlocks: [],
          expectedCalls: [
            {
              name: 'read',
              expectedResultText: '',
              expectedResultImages: [{ data: toolImgB64, mimeType: 'image/png' }],
            },
          ],
        },
      ],
    }).status,
    'proven',
  )
  assert.equal(
    verifyToolBatchWindow(home, 'empty-tool-res', {
      fromStepIdx: 3,
      toStepIdx: 3,
      segments: [{ sentBlocks: [], expectedCalls: [{ name: 'read', expectedResultText: '', expectedResultImages: [] }] }],
    }).status,
    'proven',
  )
  assert.equal(
    verifyToolBatchWindow(home, 'empty-tool-res', {
      fromStepIdx: 4,
      toStepIdx: 4,
      segments: [{ sentBlocks: [], expectedCalls: [{ name: 'read', expectedResultText: '', expectedResultImages: [] }] }],
    }).status,
    'mismatch',
  )
  for (const noResIdx of [5, 6, 7, 8, 9]) {
    assert.equal(
      verifyToolBatchWindow(home, 'empty-tool-res', {
        fromStepIdx: noResIdx,
        toStepIdx: noResIdx,
        segments: [{ sentBlocks: [], expectedCalls: [{ name: 'read', expectedResultText: '', expectedResultImages: [] }] }],
      }).status,
      'mismatch',
      `no-result row idx=${noResIdx} must NOT pass expectedResultText: ''`,
    )
  }
  db2.close()
})

test('regression (CP2 r3): trailing unmatched FUNCTION_CALL after executed tools, STOP/CONTENT_FILTER with toolCalls, and error_details-only truncated 17 non-clearable', (t) => {
  const home = makeTempHome(t)
  const convDir = join(home, 'agy', 'conversations')

  // 1. 14(U) -> 15(FUNCTION_CALL x) -> 132(x) -> 15(FUNCTION_CALL y) MUST fail even when expectedToolCalls=[x].
  const { db: db1 } = openSessionDb(home, ('r3-trail.db').replace(/\.db$/, ''), { t })
  const xMeta = pbBytesField(
    4,
    Buffer.concat([pbStringField(1, 'cx'), pbStringField(2, 'x'), pbStringField(3, '{}')]),
  )
  db1.prepare('INSERT INTO steps (idx, step_type, status, metadata, step_payload) VALUES (0, 14, 3, NULL, ?), (1, 15, 3, NULL, ?), (2, 132, 3, ?, ?), (3, 15, 3, NULL, ?)').run(
    makeUserInputPayload('U1'),
    makePlannerPayload('', 10, [{ id: 'cx', name: 'x', argumentsJson: '{}' }]),
    xMeta,
    makeGenericToolDonePayload({ callId: 'cx', name: 'x', resultText: 'ok' }),
    makePlannerPayload('', 10, [{ id: 'cy', name: 'y', argumentsJson: '{}' }]),
  )
  assert.equal(
    verifyDurableTurnProof(home, 'r3-trail', {
      afterStepIdx: -1,
      endStepIdx: 3,
      expectedInputTexts: ['U1'],
      expectedToolCalls: [{ name: 'x', agyToolCallId: 'cx' }],
    }).reason,
    'missing_or_mismatched_tool_proof',
  )
  assert.equal(
    verifyDurableTurnProof(home, 'r3-trail', {
      afterStepIdx: -1,
      endStepIdx: 3,
      expectedInputTexts: ['U1'],
      expectedToolCalls: [{ name: 'x' }, { name: 'y' }],
    }).reason,
    'missing_or_mismatched_tool_proof',
  )

  // Also 14(U) -> 132(x) -> 15(FUNCTION_CALL y) rejects expected=[x].
  const x2Meta = pbBytesField(
    4,
    Buffer.concat([pbStringField(1, 'cx2'), pbStringField(2, 'x'), pbStringField(3, '{}')]),
  )
  db1.prepare('INSERT INTO steps (idx, step_type, status, metadata, step_payload) VALUES (4, 14, 3, NULL, ?), (5, 132, 3, ?, ?), (6, 15, 3, NULL, ?)').run(
    makeUserInputPayload('U2'),
    x2Meta,
    makeGenericToolDonePayload({ callId: 'cx2', name: 'x', resultText: 'ok' }),
    makePlannerPayload('', 10, [{ id: 'cy2', name: 'y', argumentsJson: '{}' }]),
  )
  assert.equal(
    verifyDurableTurnProof(home, 'r3-trail', {
      afterStepIdx: 3,
      endStepIdx: 6,
      expectedInputTexts: ['U2'],
      expectedToolCalls: [{ name: 'x' }],
    }).reason,
    'missing_or_mismatched_tool_proof',
  )

  // Planner-only proof still works for explicitly expected unexecuted calls, and rejects empty id / malformed args.
  db1.prepare('INSERT INTO steps (idx, step_type, status, step_payload) VALUES (7, 14, 3, ?), (8, 15, 3, ?)').run(
    makeUserInputPayload('U3'),
    makePlannerPayload('', 10, [{ id: 'cx3', name: 'x', argumentsJson: '{"a":1}' }]),
  )
  assert.equal(
    verifyDurableTurnProof(home, 'r3-trail', {
      afterStepIdx: 6,
      endStepIdx: 8,
      expectedInputTexts: ['U3'],
      expectedToolCalls: [{ name: 'x', agyToolCallId: 'cx3', argumentsJson: '{"a": 1}' }],
    }).ok,
    true,
  )
  db1.prepare('INSERT INTO steps (idx, step_type, status, step_payload) VALUES (9, 14, 3, ?), (10, 15, 3, ?)').run(
    makeUserInputPayload('U4'),
    Buffer.concat([
      pbBytesField(7, Buffer.concat([pbStringField(1, ''), pbStringField(2, 'x'), pbStringField(3, '{}')])),
      pbVarintField(12, 10),
    ]),
  )
  assert.equal(
    verifyDurableTurnProof(home, 'r3-trail', {
      afterStepIdx: 8,
      endStepIdx: 10,
      expectedInputTexts: ['U4'],
      expectedToolCalls: [{ name: 'x' }],
    }).reason,
    'missing_or_mismatched_tool_proof',
  )

  // 2. Final STOP_PATTERN=2 or CONTENT_FILTER=11 with unexpected toolCalls (or nestedToolCalls) rejected even when executedTools.length > 0.
  db1.prepare('INSERT INTO steps (idx, step_type, status, metadata, step_payload) VALUES (11, 14, 3, NULL, ?), (12, 132, 3, ?, ?), (13, 15, 3, NULL, ?)').run(
    makeUserInputPayload('U5'),
    xMeta,
    makeGenericToolDonePayload({ callId: 'cx', name: 'x', resultText: 'ok' }),
    makePlannerPayload('done', 2, [{ id: 'cy', name: 'y', argumentsJson: '{}' }]),
  )
  assert.equal(
    verifyDurableTurnProof(home, 'r3-trail', {
      afterStepIdx: 10,
      endStepIdx: 13,
      expectedInputTexts: ['U5'],
      expectedAnswerText: 'done',
      expectedToolCalls: [{ name: 'x' }],
    }).reason,
    'unexpected_tool_calls',
  )
  db1.prepare('INSERT INTO steps (idx, step_type, status, metadata, step_payload) VALUES (14, 14, 3, NULL, ?), (15, 132, 3, ?, ?), (16, 15, 3, NULL, ?)').run(
    makeUserInputPayload('U6'),
    xMeta,
    makeGenericToolDonePayload({ callId: 'cx', name: 'x', resultText: 'ok' }),
    makePlannerPayload('filtered', 11, [{ id: 'cy', name: 'y', argumentsJson: '{}' }]),
  )
  assert.equal(
    verifyDurableTurnProof(home, 'r3-trail', {
      afterStepIdx: 13,
      endStepIdx: 16,
      expectedInputTexts: ['U6'],
      expectedAnswerText: 'filtered',
      expectedToolCalls: [{ name: 'x' }],
    }).reason,
    'unexpected_tool_calls',
  )
  db1.prepare('INSERT INTO steps (idx, step_type, status, step_payload) VALUES (17, 14, 3, ?), (18, 15, 3, ?)').run(
    makeUserInputPayload('U7'),
    Buffer.concat([
      pbStringField(1, 'clean?'),
      pbVarintField(12, 2),
      pbBytesField(
        21,
        pbBytesField(4, Buffer.concat([pbStringField(1, 'nc1'), pbBytesField(3, pbStringField(1, 'y'))])),
      ),
    ]),
  )
  assert.equal(
    verifyDurableTurnProof(home, 'r3-trail', {
      afterStepIdx: 16,
      endStepIdx: 18,
      expectedInputTexts: ['U7'],
      expectedAnswerText: 'clean?',
    }).reason,
    'unexpected_tool_calls',
  )
  db1.close()

  // 3. readSessionTurnData: 17 where only error_details > 256 KiB (outerMetadataBytes has exec-A in small step_payload) MUST NOT be cleared by ID-less or same-ID DONE 15.
  const { db: db2 } = openSessionDb(home, ('r3-errdet-trunc.db').replace(/\.db$/, ''), { t })
  const bigErrDetails = makeErrorDetailsPayload({
    fullError: `UNAVAILABLE (code 503): ${'e'.repeat(270_000)}`,
  })
  const smallErrMsg = makeErrorMessagePayload(
    makeErrorDetailsPayload({ fullError: 'UNAVAILABLE (code 503): down' }),
  )
  const outer17WithExecA = Buffer.concat([
    pbVarintField(1, 17),
    pbVarintField(4, 7),
    pbBytesField(5, pbStringField(12, 'exec-A')),
    pbBytesField(24, smallErrMsg),
  ])
  db2.prepare('INSERT INTO steps (idx, step_type, status, metadata, error_details, step_payload) VALUES (0, 17, 7, NULL, ?, ?), (1, 15, 3, NULL, NULL, ?)').run(
    bigErrDetails,
    outer17WithExecA,
    makePlannerPayload('idless-clear?', 2),
  )
  const outIdless = readSessionTurnData(home, 'r3-errdet-trunc', {
    metaFloorIdx: null,
    lastStepIdx: -1,
    checkStepsError: true,
  })
  assert.equal(outIdless?.segmentState, 'error')
  assert.equal(outIdless?.hiddenError?.kind, 'server_unavailable')

  // Even a subsequent DONE 15 claiming exec-A does NOT clear truncated 17.
  db2.prepare('INSERT INTO steps (idx, step_type, status, metadata, step_payload) VALUES (2, 15, 3, ?, ?)').run(
    pbStringField(12, 'exec-A'),
    makePlannerPayload('same-id-clear?', 2),
  )
  const outSameId = readSessionTurnData(home, 'r3-errdet-trunc', {
    metaFloorIdx: null,
    lastStepIdx: -1,
    checkStepsError: true,
  })
  assert.equal(outSameId?.segmentState, 'error')
  assert.equal(outSameId?.hiddenError?.kind, 'server_unavailable')
  db2.close()
})

test('malformed_tool_call: sanitizes echoed tool args, enforces 15 ERROR/14 + 17 wrapper parity, preserves real auth/quota, and clears on completed 15', (t) => {
  const baits = [
    'redacted query',
    'HTTP 503 UNAVAILABLE',
    'HTTP 429 RESOURCE_EXHAUSTED',
    'context_length_exceeded',
    'quota exceeded QUOTA_EXHAUSTED',
    'EOF connection reset',
    'retryDelay:"12s" quotaResetDelay:"2h" quotaResetTimeStamp:"2099-01-01T00:00:00Z"',
    '-32002 INVALID_THINKING_SIGNATURE messages.0.content.0.thinking.signature: Field required',
    'HTTP 401 UNAUTHENTICATED 403 PERMISSION_DENIED HTTP 404 NOT_FOUND',
    'api_key="sk-redacted" token="tok-redacted" 550e8400-e29b-4099-a500-446655440000',
    'x } Output retries exhausted after 4 attempts HTTP 503',
    'Output retries exhausted after 4 attempts context_length_exceeded',
    'Output retries exhausted after 4 attempts {"error":{"code":401,"status":"UNAUTHENTICATED"}} HTTP 401 context_length_exceeded',
    '{"code":401,"status":"UNAUTHENTICATED"} HTTP 401 QUOTA_EXHAUSTED',
  ]
  for (const bait of baits) {
    const msg17 =
      `agent executor error: generating and executing: A response attempt was discarded because it contained an improperly formatted function call: Malformed function call: call:default_api:redacted_tool{query:"${bait}"} Output retries exhausted after 4 attempts | Agent execution terminated due to error.`
    const msg15 =
      `response contained an improperly formatted function call: Malformed function call: call:default_api:redacted_tool{query:"${bait}"}`
    for (const [label, res] of [
      ['17-sqlite', classifyStepErrorPayload(msg17, true)],
      ['15-sqlite', classifyStepErrorPayload(msg15, true)],
      ['17-rpc', classifyFailure({ source: 'rpc', reachedModel: true, rpc: { code: -32603, message: msg17 } })],
      ['15-rpc', classifyFailure({ source: 'rpc', reachedModel: true, rpc: { code: -32603, message: msg15 } })],
    ]) {
      assert.equal(res?.kind, 'malformed_tool_call', `${label} kind for ${bait}`)
      assert.equal(res?.code, 'PROVIDER_ERROR', `${label} code for ${bait}`)
      assert.equal(res?.disposition, 'permanent', `${label} disposition for ${bait}`)
      assert.equal(res?.retryAfterSeconds, undefined, `${label} retryAfterSeconds`)
      assert.equal(res?.resetTimestamp, undefined, `${label} resetTimestamp`)
      assert.equal(res?.needsRebuild, undefined, `${label} needsRebuild`)
      assert.equal(res?.poisonedSignature, undefined, `${label} poisonedSignature`)
      assert.doesNotMatch(
        res?.message ?? '',
        /redacted_tool|550e8400|sk-redacted|tok-redacted|MALFORMED_FUNCTION_CALL|Output retries exhausted|terminated|503|429|401|403|404|EOF|quota|context_length_exceeded/i,
      )
      assert.equal(isRetryableAssistantError({ stopReason: 'error', errorMessage: res?.message }), false)
      assert.equal(isContextOverflow({ stopReason: 'error', errorMessage: res?.message }), false)
    }
  }

  // Unrelated Output retries exhausted or bare numbers MUST NOT classify as malformed_tool_call.
  for (const unrelated of [
    'Output retries exhausted after 4 attempts | Agent execution terminated due to error.',
    'Agent execution terminated due to error. stop_reason=14 code=14',
  ]) {
    const stepRes = classifyStepErrorPayload(unrelated, true)
    assert.equal(stepRes?.kind, 'unknown_step_error')
    assert.equal(stepRes?.code, 'PROVIDER_ERROR')
    assert.equal(stepRes?.disposition, 'permanent')
    const rpcRes = classifyFailure({
      source: 'rpc',
      reachedModel: true,
      rpc: { code: -32603, message: unrelated },
    })
    assert.equal(rpcRes.kind, 'unknown_error')
    assert.equal(rpcRes.code, 'PROVIDER_ERROR')
    assert.equal(rpcRes.disposition, 'permanent')
  }

  // Everything after untrusted echo in a single string is untrusted; standalone trusted fields retain actual auth/quota.
  const templateWithBait =
    'agent executor error: generating and executing: A response attempt was discarded because it contained an improperly formatted function call: Malformed function call: call:default_api:redacted_tool{query:"HTTP 503"} Output retries exhausted after 4 attempts | Agent execution terminated due to error.'
  assert.equal(
    classifyStepErrorPayload(`401 UNAUTHENTICATED | ${templateWithBait}`, true)?.kind,
    'auth',
  )
  assert.equal(
    classifyStepErrorPayload(
      'agent executor error: generating and executing: A response attempt was discarded because it contained an improperly formatted function call: Malformed function call: call:default_api:redacted_tool{query:"HTTP 503"} Output retries exhausted after 4 attempts | QUOTA_EXHAUSTED',
      true,
    )?.kind,
    'malformed_tool_call',
  )
  assert.equal(
    classifyFailure({
      source: 'rpc',
      reachedModel: true,
      rpc: {
        code: -32603,
        message:
          'response contained an improperly formatted function call: Malformed function call: call:default_api:redacted_tool{query:"Output retries exhausted after 4 attempts {\\"code\\":401,\\"status\\":\\"UNAUTHENTICATED\\"} HTTP 401 context_length_exceeded"}',
        data: {
          code: 401,
          status: 'UNAUTHENTICATED',
        },
      },
    }).kind,
    'auth',
  )
  assert.equal(
    classifyFailure({
      source: 'rpc',
      reachedModel: true,
      rpc: {
        code: -32603,
        message: templateWithBait,
        data: {
          status: 'RESOURCE_EXHAUSTED',
          details: [{ reason: 'QUOTA_EXHAUSTED', metadata: { quotaResetDelay: '2h' } }],
        },
      },
    }).kind,
    'quota',
  )

  // Synthetic redacted 1.5.29 SQLite sequence:
  // 14(DONE) -> five 15(status=7 ERROR, stop_reason=14, error_details + outer 31) -> 17(DONE, error_details=NULL, outer 24)
  const home = makeTempHome(t)
  const convDir = join(home, 'agy', 'conversations')
  const { db: db } = openSessionDb(home, ('malformed-seq.db').replace(/\.db$/, ''), { t })
  const execMeta = pbStringField(12, 'exec-mal-1')
  const err15Details = makeErrorDetailsPayload({
    fullError:
      'response contained an improperly formatted function call: Malformed function call: call:default_api:redacted_tool{query:"HTTP 503 retryDelay:9s"}',
  })
  const err17Details = makeErrorDetailsPayload({
    fullError:
      'agent executor error: generating and executing: A response attempt was discarded because it contained an improperly formatted function call: Malformed function call: call:default_api:redacted_tool{query:"quota exceeded"} Output retries exhausted after 4 attempts',
    modelErrorMessage: 'Agent execution terminated due to error.',
  })
  db.prepare('INSERT INTO steps (idx, step_type, status, metadata, step_payload) VALUES (0, 14, 3, NULL, ?)').run(
    makeStepOuter(14, 3, 19, makeUserInputPayload('call tool')),
  )
  for (let i = 1; i <= 5; i++) {
    const outer15 = Buffer.concat([
      pbVarintField(1, 15),
      pbVarintField(4, 7),
      pbBytesField(5, execMeta),
      pbBytesField(20, makePlannerPayload('', 14)),
      pbBytesField(31, err15Details),
    ])
    db.prepare(
      'INSERT INTO steps (idx, step_type, status, metadata, error_details, step_payload) VALUES (?, 15, 7, ?, ?, ?)',
    ).run(i, execMeta, err15Details, outer15)
  }
  const outer17 = Buffer.concat([
    pbVarintField(1, 17),
    pbVarintField(4, 3),
    pbBytesField(5, execMeta),
    pbBytesField(24, makeErrorMessagePayload(err17Details)),
  ])
  db.prepare(
    'INSERT INTO steps (idx, step_type, status, metadata, error_details, step_payload) VALUES (6, 17, 3, ?, NULL, ?)',
  ).run(execMeta, outer17)

  const seqRes = readSessionTurnData(home, 'malformed-seq', {
    metaFloorIdx: null,
    lastStepIdx: 0,
    checkStepsError: true,
  })
  assert.equal(seqRes?.segmentState, 'error')
  assert.equal(seqRes?.reachedModel, true)
  assert.equal(seqRes?.hiddenError?.kind, 'malformed_tool_call')
  assert.equal(seqRes?.hiddenError?.code, 'PROVIDER_ERROR')
  assert.equal(seqRes?.hiddenError?.disposition, 'permanent')
  assert.deepEqual(seqRes?.lastSignificantStep, {
    idx: 5,
    stepType: 15,
    status: 7,
    stopReason: 14,
  })

  // Generic wrapper 17 (no malformed phrase) following 15/14 on same execution keeps 15/14.
  const generic17Details = makeErrorDetailsPayload({
    fullError: 'Output retries exhausted after 4 attempts',
    modelErrorMessage: 'Agent execution terminated due to error.',
  })
  const outerGeneric17 = Buffer.concat([
    pbVarintField(1, 17),
    pbVarintField(4, 3),
    pbBytesField(5, execMeta),
    pbBytesField(24, makeErrorMessagePayload(generic17Details)),
  ])
  db.prepare(
    'INSERT OR REPLACE INTO steps (idx, step_type, status, metadata, error_details, step_payload) VALUES (6, 17, 3, ?, NULL, ?)',
  ).run(execMeta, outerGeneric17)
  const keptRes = readSessionTurnData(home, 'malformed-seq', {
    metaFloorIdx: null,
    lastStepIdx: 0,
    checkStepsError: true,
  })
  assert.equal(keptRes?.segmentState, 'error')
  assert.equal(keptRes?.hiddenError?.kind, 'malformed_tool_call')
  assert.deepEqual(keptRes?.lastSignificantStep, {
    idx: 5,
    stepType: 15,
    status: 7,
    stopReason: 14,
  })

  // Even a 15(DONE, stopReason=14) MUST NOT clear or count as safe completion.
  db.prepare(
    'INSERT INTO steps (idx, step_type, status, metadata, step_payload) VALUES (7, 15, 3, ?, ?)',
  ).run(execMeta, makeStepOuter(15, 3, 20, makePlannerPayload('', 14)))
  const notCleared = readSessionTurnData(home, 'malformed-seq', {
    metaFloorIdx: null,
    lastStepIdx: 0,
    checkStepsError: true,
  })
  assert.equal(notCleared?.segmentState, 'error')
  assert.equal(notCleared?.hiddenError?.kind, 'malformed_tool_call')

  // Later actual completed 15(DONE, stopReason=2) on the same execution DOES clear.
  db.prepare(
    'INSERT INTO steps (idx, step_type, status, metadata, step_payload) VALUES (8, 15, 3, ?, ?)',
  ).run(execMeta, makeStepOuter(15, 3, 20, makePlannerPayload('recovered answer', 2)))
  const cleared = readSessionTurnData(home, 'malformed-seq', {
    metaFloorIdx: null,
    lastStepIdx: 0,
    checkStepsError: true,
  })
  assert.equal(cleared?.segmentState, 'complete')
  assert.equal(cleared?.hiddenError, undefined)
  assert.deepEqual(cleared?.lastSignificantStep, {
    idx: 8,
    stepType: 15,
    status: 3,
    stopReason: 2,
  })

  // Stronger real 17 (e.g. 401 UNAUTHENTICATED) following 15/14 on same execution wins over 15/14.
  db.prepare('DELETE FROM steps WHERE idx >= 6').run()
  const auth17Details = makeErrorDetailsPayload({
    fullError: 'HTTP 401 UNAUTHENTICATED: sign in required',
  })
  db.prepare(
    'INSERT INTO steps (idx, step_type, status, metadata, error_details, step_payload) VALUES (6, 17, 7, ?, NULL, ?)',
  ).run(
    execMeta,
    Buffer.concat([
      pbVarintField(1, 17),
      pbVarintField(4, 7),
      pbBytesField(5, execMeta),
      pbBytesField(24, makeErrorMessagePayload(auth17Details)),
    ]),
  )
  const authWins = readSessionTurnData(home, 'malformed-seq', {
    metaFloorIdx: null,
    lastStepIdx: 0,
    checkStepsError: true,
  })
  assert.equal(authWins?.segmentState, 'error')
  assert.equal(authWins?.hiddenError?.kind, 'auth')
  assert.equal(authWins?.hiddenError?.code, 'AUTH')

  // Structured 15(status=7, stopReason=14) without error_details + generic 17 still classifies as malformed_tool_call.
  db.prepare('DELETE FROM steps WHERE idx >= 1').run()
  db.prepare(
    'INSERT INTO steps (idx, step_type, status, metadata, error_details, step_payload) VALUES (1, 15, 7, ?, NULL, ?), (2, 17, 3, ?, NULL, ?)',
  ).run(
    execMeta,
    makeStepOuter(15, 7, 20, makePlannerPayload('', 14)),
    execMeta,
    Buffer.concat([
      pbVarintField(1, 17),
      pbVarintField(4, 3),
      pbBytesField(5, execMeta),
      pbBytesField(24, makeErrorMessagePayload(generic17Details)),
    ]),
  )
  const noDetails15 = readSessionTurnData(home, 'malformed-seq', {
    metaFloorIdx: null,
    lastStepIdx: 0,
    checkStepsError: true,
  })
  assert.equal(noDetails15?.segmentState, 'error')
  assert.equal(noDetails15?.hiddenError?.kind, 'malformed_tool_call')
  assert.deepEqual(noDetails15?.lastSignificantStep, {
    idx: 1,
    stepType: 15,
    status: 7,
    stopReason: 14,
  })

  // #279: 15/14 (no 17) with embedded 'Output retries exhausted after 4 attempts context_length_exceeded' + JSON HTTP 401 in echoed query -> malformed_tool_call.
  db.prepare('DELETE FROM steps WHERE idx >= 1').run()
  const trapped15Details = makeErrorDetailsPayload({
    fullError:
      'response contained an improperly formatted function call: Malformed function call: call:default_api:redacted_tool{query:"Output retries exhausted after 4 attempts context_length_exceeded {\\"code\\":401,\\"status\\":\\"UNAUTHENTICATED\\"} HTTP 401"}',
  })
  db.prepare(
    'INSERT INTO steps (idx, step_type, status, metadata, error_details, step_payload) VALUES (1, 15, 7, ?, ?, ?)',
  ).run(
    execMeta,
    trapped15Details,
    Buffer.concat([
      pbVarintField(1, 15),
      pbVarintField(4, 7),
      pbBytesField(5, execMeta),
      pbBytesField(20, makePlannerPayload('', 14)),
      pbBytesField(31, trapped15Details),
    ]),
  )
  const trapped15Res = readSessionTurnData(home, 'malformed-seq', {
    metaFloorIdx: null,
    lastStepIdx: 0,
    checkStepsError: true,
  })
  assert.equal(trapped15Res?.segmentState, 'error')
  assert.equal(trapped15Res?.hiddenError?.kind, 'malformed_tool_call')
  assert.deepEqual(trapped15Res?.lastSignificantStep, {
    idx: 1,
    stepType: 15,
    status: 7,
    stopReason: 14,
  })

  // Standalone trusted ErrorDetails field (e.g. rpcErrorDetails) in 15/17 retains actual auth even when fullError has malformed echo.
  const standaloneAuth15 = makeErrorDetailsPayload({
    fullError:
      'response contained an improperly formatted function call: Malformed function call: call:default_api:redacted_tool{query:"context_length_exceeded"}',
    rpcErrorDetails: ['HTTP 401 UNAUTHENTICATED'],
  })
  db.prepare(
    'INSERT OR REPLACE INTO steps (idx, step_type, status, metadata, error_details, step_payload) VALUES (1, 15, 7, ?, ?, ?)',
  ).run(
    execMeta,
    standaloneAuth15,
    Buffer.concat([
      pbVarintField(1, 15),
      pbVarintField(4, 7),
      pbBytesField(5, execMeta),
      pbBytesField(20, makePlannerPayload('', 14)),
      pbBytesField(31, standaloneAuth15),
    ]),
  )
  const standaloneAuthRes = readSessionTurnData(home, 'malformed-seq', {
    metaFloorIdx: null,
    lastStepIdx: 0,
    checkStepsError: true,
  })
  assert.equal(standaloneAuthRes?.hiddenError?.kind, 'auth')

  // #273: real 15(7/14) carries execution_id, generic 17 wrapper with NO execution_id (metadata=NULL) later in same interval preserves 15/14 and its execution_id.
  db.prepare('DELETE FROM steps WHERE idx >= 1').run()
  for (let i = 1; i <= 5; i++) {
    db.prepare(
      'INSERT INTO steps (idx, step_type, status, metadata, error_details, step_payload) VALUES (?, 15, 7, ?, ?, ?)',
    ).run(
      i,
      execMeta,
      err15Details,
      Buffer.concat([
        pbVarintField(1, 15),
        pbVarintField(4, 7),
        pbBytesField(5, execMeta),
        pbBytesField(20, makePlannerPayload('', 14)),
        pbBytesField(31, err15Details),
      ]),
    )
  }
  db.prepare(
    'INSERT INTO steps (idx, step_type, status, metadata, error_details, step_payload) VALUES (6, 17, 3, NULL, NULL, ?)',
  ).run(makeStepOuter(17, 3, 24, makeErrorMessagePayload(generic17Details)))
  const unstampedWrapper = readSessionTurnData(home, 'malformed-seq', {
    metaFloorIdx: null,
    lastStepIdx: 0,
    checkStepsError: true,
  })
  assert.equal(unstampedWrapper?.segmentState, 'error')
  assert.equal(unstampedWrapper?.hiddenError?.kind, 'malformed_tool_call')
  assert.deepEqual(unstampedWrapper?.lastSignificantStep, {
    idx: 5,
    stepType: 15,
    status: 7,
    stopReason: 14,
  })

  // Later completed 15(DONE, 2) with matching exec-mal-1 still clears even after unstamped generic 17 wrapper.
  db.prepare(
    'INSERT INTO steps (idx, step_type, status, metadata, step_payload) VALUES (7, 15, 3, ?, ?)',
  ).run(execMeta, makeStepOuter(15, 3, 20, makePlannerPayload('recovered after unstamped 17', 2)))
  const clearedAfterUnstamped = readSessionTurnData(home, 'malformed-seq', {
    metaFloorIdx: null,
    lastStepIdx: 0,
    checkStepsError: true,
  })
  assert.equal(clearedAfterUnstamped?.segmentState, 'complete')
  assert.equal(clearedAfterUnstamped?.hiddenError, undefined)

  // Conflicting execution_id on 17 wrapper replaces 15/14 (does not falsely keep prior execution's 15/14).
  db.prepare('DELETE FROM steps WHERE idx >= 6').run()
  const otherExecMeta = pbStringField(12, 'exec-mal-other')
  db.prepare(
    'INSERT INTO steps (idx, step_type, status, metadata, error_details, step_payload) VALUES (6, 17, 3, ?, NULL, ?)',
  ).run(
    otherExecMeta,
    Buffer.concat([
      pbVarintField(1, 17),
      pbVarintField(4, 3),
      pbBytesField(5, otherExecMeta),
      pbBytesField(24, makeErrorMessagePayload(generic17Details)),
    ]),
  )
  const conflictingExec = readSessionTurnData(home, 'malformed-seq', {
    metaFloorIdx: null,
    lastStepIdx: 0,
    checkStepsError: true,
  })
  assert.equal(conflictingExec?.segmentState, 'error')
  assert.equal(conflictingExec?.hiddenError?.kind, 'unknown_step_error')
  assert.equal(conflictingExec?.lastSignificantStep?.stepType, 17)
  db.close()
})

test('regression (#228): calibrated agy 1.5.29 outer19/outer20/outer140 schema, f7 binary sig, native ID correlation, 6MB user, and fail-closed invariants', (t) => {
  const home = makeTempHome(t)
  const convDir = join(home, 'agy', 'conversations')
  const fakeSig = Buffer.from([0x80, 0xff, 0xfe, 0x00, 0xc3, 0x28, 0xaa, 0x91])

  const makeChatToolCall = (tc) => {
    const parts = []
    if (tc.id !== undefined) parts.push(pbStringField(1, tc.id))
    if (tc.name !== undefined) parts.push(pbStringField(2, tc.name))
    if (tc.argumentsJson !== undefined) parts.push(pbStringField(3, tc.argumentsJson))
    if (tc.sig !== undefined) parts.push(pbBytesField(7, tc.sig))
    return Buffer.concat(parts)
  }

  const makeRealMeta = (execId, tc) =>
    Buffer.concat([
      pbStringField(1, 'meta-v1'),
      pbVarintField(3, 2),
      ...(tc ? [pbBytesField(4, makeChatToolCall(tc))] : []),
      pbVarintField(11, 1529),
      pbStringField(12, execId),
      pbVarintField(38, 3),
    ])

  const makeRealUser14Outer = (execId, fullText, fragments, opts = {}) => {
    const innerParts = []
    if (fullText !== undefined) innerParts.push(pbStringField(2, fullText))
    for (const frag of fragments) {
      innerParts.push(pbBytesField(3, pbStringField(1, frag)))
    }
    innerParts.push(pbStringField(4, 'user-ctx'))
    innerParts.push(pbStringField(12, 'extra-12'))
    if (opts.include13) innerParts.push(pbStringField(13, 'extra-13'))
    return Buffer.concat([
      pbVarintField(1, 14),
      pbVarintField(4, 3),
      pbBytesField(5, makeRealMeta(execId)),
      pbBytesField(19, Buffer.concat(innerParts)),
    ])
  }

  const makeRealPlanner15Outer = (execId, { response, modifiedResponse, stopReason = 2, toolCalls = [], status = 3, outerErr } = {}) => {
    const innerParts = []
    if (response !== undefined) innerParts.push(pbStringField(1, response))
    innerParts.push(pbStringField(6, 'trace-6'))
    for (const tc of toolCalls) {
      innerParts.push(pbBytesField(7, makeChatToolCall(tc)))
    }
    if (modifiedResponse !== undefined) innerParts.push(pbStringField(8, modifiedResponse))
    innerParts.push(pbVarintField(12, stopReason))
    innerParts.push(pbStringField(15, 'trace-15'))
    const outerParts = [
      pbVarintField(1, 15),
      pbVarintField(4, status),
      pbBytesField(5, makeRealMeta(execId)),
      ...(outerErr ? [pbBytesField(31, outerErr)] : []),
      pbStringField(158, 'outer-158'),
      pbBytesField(20, Buffer.concat(innerParts)),
    ]
    return Buffer.concat(outerParts)
  }

  const makeReal132Outer = (execId, tc, { status = 3, argEntries = [], resultText, includeDetails = true, outerErr, extraResultField } = {}) => {
    const innerParts = []
    for (const [k, v] of argEntries) {
      innerParts.push(pbBytesField(1, Buffer.concat([pbStringField(1, k), pbStringField(2, v)])))
    }
    const resParts = []
    if (resultText !== undefined) resParts.push(pbStringField(1, resultText))
    if (includeDetails) {
      resParts.push(
        pbBytesField(
          3,
          Buffer.concat([
            pbStringField(5, 'details5'),
            pbStringField(6, 'det6'),
            pbStringField(7, 'det7'),
            pbStringField(9, 'det9'),
            pbStringField(10, 'det10-payload'),
          ]),
        ),
      )
    }
    if (extraResultField) resParts.push(extraResultField)
    if (resParts.length > 0) innerParts.push(pbBytesField(2, Buffer.concat(resParts)))
    const outerParts = [
      pbVarintField(1, 132),
      pbVarintField(4, status),
      pbBytesField(5, makeRealMeta(execId, tc)),
      ...(outerErr ? [pbBytesField(31, outerErr)] : []),
      pbBytesField(133, pbBytesField(2, pbVarintField(2, 1))),
      pbBytesField(147, pbBytesField(2, pbVarintField(21, 4))),
      pbBytesField(140, Buffer.concat(innerParts)),
    ]
    return Buffer.concat(outerParts)
  }

  // 1. Real 14 outer19: f2 + f3.1 consistency, no double counting, fail closed on mismatch, and >6MB step_payload support.
  const uFull = 'hello fragmented user prompt'
  const uFrags = ['hello ', 'fragmented ', 'user prompt']
  const uiOk = decodeUserInput(
    Buffer.concat([
      pbStringField(2, uFull),
      ...uFrags.map((f) => pbBytesField(3, pbStringField(1, f))),
      pbStringField(4, 'meta4'),
    ]),
  )
  assert.deepEqual(uiOk?.texts, [uFull])
  assert.equal(
    decodeUserInput(
      Buffer.concat([
        pbStringField(2, uFull),
        pbBytesField(3, pbStringField(1, 'hello ')),
        pbBytesField(3, pbStringField(1, 'corrupt')),
      ]),
    ),
    null,
    'mismatched f2 vs f3.1 must fail closed',
  )
  assert.equal(
    decodeUserInput(
      Buffer.concat([
        pbStringField(2, ''),
        pbBytesField(3, pbStringField(1, 'nonempty')),
      ]),
    ),
    null,
    'empty f2 vs non-empty f3.1 must fail closed',
  )

  // ChatToolCall f7 binary signature skips without UTF-8 failure in both step 15 and step 132 metadata.
  const metaWithSig = makeRealMeta('exec-sig', {
    id: 'call_agy_000000000001',
    name: 'read',
    argumentsJson: '{"path":"a.txt"}',
    sig: fakeSig,
  })
  assert.equal(decodeStepMetadata(metaWithSig)?.toolCall?.id, 'call_agy_000000000001')
  const prWithSig = decodePlannerResponse(
    Buffer.concat([
      pbBytesField(
        7,
        makeChatToolCall({
          id: 'call_agy_000000000001',
          name: 'read',
          argumentsJson: '{"path":"a.txt"}',
          sig: fakeSig,
        }),
      ),
      pbVarintField(12, 2),
    ]),
  )
  assert.equal(prWithSig?.stopReason, 2)
  assert.equal(prWithSig?.toolCalls.length, 1)
  assert.equal(prWithSig?.toolCalls[0]?.id, 'call_agy_000000000001')

  // 2. Full real 1.5.29 workflow: 14(>6MB) -> 15(stop=2, f7=[c1]) -> 132(c1) -> 15(stop=2, f7=[c2,c3]) -> 132(c2) -> 132(c3) -> 15(stop=2, f7=[], plain)
  const { db: dbReal } = openSessionDb(home, ('real-1529.db').replace(/\.db$/, ''), { t })

  const bigPrefix = 'B'.repeat(3_050_000)
  const bigSuffix = 'tail-fragment'
  const bigFull = bigPrefix + bigSuffix
  const u14BigPayload = makeRealUser14Outer('exec-r1', bigFull, [bigPrefix, bigSuffix], { include13: true })
  assert.ok(u14BigPayload.byteLength > 6_000_000, 'synthetic 14 outer19 payload exceeds 6MB')

  const c1 = { id: 'call_agy_aaaaaaaaaaaa01', name: 'read', argumentsJson: '{"path":"src/a.ts"}', sig: fakeSig }
  const c2 = { id: 'call_agy_bbbbbbbbbbbb02', name: 'grep', argumentsJson: '{"q":"foo"}', sig: fakeSig }
  const c3 = { id: 'call_agy_cccccccccccc03', name: 'read', argumentsJson: '{"path":"src/b.ts"}' } // subsequent call omits f7

  const m1 = makeRealMeta('exec-r1', c1)
  const m2 = makeRealMeta('exec-r1', c2)
  const m3 = makeRealMeta('exec-r1', c3)

  dbReal.prepare('INSERT INTO steps (idx, step_type, status, metadata, step_payload) VALUES (0, 14, 3, ?, ?)').run(
    makeRealMeta('exec-r1'),
    u14BigPayload,
  )
  dbReal.prepare('INSERT INTO steps (idx, step_type, status, metadata, step_payload) VALUES (1, 15, 3, ?, ?)').run(
    makeRealMeta('exec-r1'),
    makeRealPlanner15Outer('exec-r1', { stopReason: 2, toolCalls: [c1] }),
  )
  dbReal.prepare('INSERT INTO steps (idx, step_type, status, metadata, step_payload) VALUES (2, 132, 3, ?, ?)').run(
    m1,
    makeReal132Outer('exec-r1', c1, { argEntries: [['path', 'src/a.ts']], resultText: 'file-a-contents' }),
  )
  dbReal.prepare('INSERT INTO steps (idx, step_type, status, metadata, step_payload) VALUES (3, 15, 3, ?, ?)').run(
    makeRealMeta('exec-r1'),
    makeRealPlanner15Outer('exec-r1', { stopReason: 2, toolCalls: [c2, c3] }),
  )
  dbReal.prepare('INSERT INTO steps (idx, step_type, status, metadata, step_payload) VALUES (4, 132, 3, ?, ?)').run(
    m2,
    makeReal132Outer('exec-r1', c2, { argEntries: [['q', 'foo']], resultText: 'grep-ok' }),
  )
  dbReal.prepare('INSERT INTO steps (idx, step_type, status, metadata, step_payload) VALUES (5, 132, 3, ?, ?)').run(
    m3,
    makeReal132Outer('exec-r1', c3, { argEntries: [['path', 'src/b.ts']], resultText: 'file-b-contents' }),
  )
  dbReal.prepare('INSERT INTO steps (idx, step_type, status, metadata, step_payload) VALUES (6, 15, 3, ?, ?)').run(
    makeRealMeta('exec-r1'),
    makeRealPlanner15Outer('exec-r1', { response: 'raw-ans', modifiedResponse: 'final calibrated answer', stopReason: 2 }),
  )
  dbReal.prepare('INSERT INTO gen_metadata (idx, data) VALUES (0, ?), (1, ?), (2, ?)').run(
    makeGenMetadataWithRefs([1, 2], true, 'exec-r1'),
    makeGenMetadataWithRefs([3, 4, 5], true, 'exec-r1'),
    makeGenMetadataWithRefs([6], true, 'exec-r1'),
  )

  const turnDataReal = readSessionTurnData(home, 'real-1529', { metaFloorIdx: 0, lastStepIdx: -1, checkStepsError: true })
  assert.equal(turnDataReal?.segmentState, 'complete')
  assert.equal(turnDataReal?.lastSignificantStep?.idx, 6)
  assert.equal(turnDataReal?.lastSignificantStep?.stopReason, 2)

  // Caller supplies Pi-like tool names/args/results (NOT agy native IDs); correlation uses 15.f7 <-> 132.metadata.4 native IDs.
  const durableReal = verifyDurableTurnProof(home, 'real-1529', {
    afterStepIdx: -1,
    endStepIdx: 6,
    expectedInputTexts: [bigFull],
    expectedAnswerText: 'final calibrated answer',
    expectedToolCalls: [
      { name: 'read', argumentsJson: '{ "path": "src/a.ts" }', isError: false, expectedResultText: 'file-a-contents' },
      { name: 'grep', argumentsJson: '{ "q": "foo" }', isError: false, expectedResultText: 'grep-ok' },
      { name: 'read', argumentsJson: '{ "path": "src/b.ts" }', isError: false, expectedResultText: 'file-b-contents' },
    ],
  })
  assert.equal(durableReal.ok, true, `expected durableReal.ok=true, got ${JSON.stringify(durableReal)}`)
  assert.equal(durableReal.inputStepIdx, 0)
  assert.equal(durableReal.answerStepIdx, 6)

  // verifyToolBatchWindow works on 14(6MB) -> 15(stop=2, f7) -> 132(s3) and on parallel batch with trailing plain 15.
  const batchR1 = verifyToolBatchWindow(home, 'real-1529', {
    fromStepIdx: 0,
    toStepIdx: 2,
    segments: [
      {
        sentBlocks: [{ type: 'text', text: bigFull }],
        expectedCalls: [
          { name: 'read', argumentsJson: '{"path":"src/a.ts"}', isError: false, expectedResultText: 'file-a-contents' },
        ],
      },
    ],
  })
  assert.equal(batchR1.status, 'proven')
  assert.equal(batchR1.leadingInputStepIdx, 0)
  assert.equal(batchR1.batchEndStepIdx, 2)

  const batchR2 = verifyToolBatchWindow(home, 'real-1529', {
    fromStepIdx: 3,
    toStepIdx: 6,
    segments: [
      {
        sentBlocks: [],
        expectedCalls: [
          { name: 'grep', argumentsJson: '{"q":"foo"}', isError: false, expectedResultText: 'grep-ok' },
          { name: 'read', argumentsJson: '{"path":"src/b.ts"}', isError: false, expectedResultText: 'file-b-contents' },
        ],
      },
    ],
  })
  assert.equal(batchR2.status, 'proven')
  assert.equal(batchR2.batchEndStepIdx, 5)

  // Trajectory digest with empty executor_metadata (lastExecMetaIdx: -1) succeeds.
  const digestReal = computeSessionTrajectoryDigests(home, 'real-1529', [
    { lastStepIdx: 6, lastGenMetaIdx: 2, lastExecMetaIdx: -1 },
  ])[0]
  assert.equal(digestReal?.ok, true)

  // 15 (stop=2, f7 toolCalls) WITHOUT final plain 15 MUST NOT be accepted as a clean answer!
  assert.equal(
    verifyDurableTurnProof(home, 'real-1529', {
      afterStepIdx: -1,
      endStepIdx: 1,
      expectedInputTexts: [bigFull],
      requireNonEmptyAnswerText: true,
    }).reason,
    'unexpected_tool_calls',
  )
  assert.equal(
    verifyDurableTurnProof(home, 'real-1529', {
      afterStepIdx: -1,
      endStepIdx: 2,
      expectedInputTexts: [bigFull],
      expectedAnswerText: '',
      expectedToolCalls: [{ name: 'read', expectedResultText: 'file-a-contents' }],
    }).reason,
    'unexpected_tool_calls',
  )
  dbReal.close()

  // 3. Fail-closed checks: native ID mismatch, 132 status=7 error, uncalibrated isError/images/f2.3-only/extra-fields, metadata contradictions.
  const { db: dbFail } = openSessionDb(home, ('real-fail.db').replace(/\.db$/, ''), { t })

  const fCallA = { id: 'call_agy_expected_1', name: 'read', argumentsJson: '{"path":"a"}', sig: fakeSig }
  const fCallWrongId = { id: 'call_agy_wrong_99', name: 'read', argumentsJson: '{"path":"a"}', sig: fakeSig }

  // 3a: Native ID mismatch between 15.f7 and 132.metadata.4 (even when caller passes no agyToolCallId!).
  dbFail.prepare('INSERT INTO steps (idx, step_type, status, metadata, step_payload) VALUES (0, 14, 3, ?, ?), (1, 15, 3, ?, ?), (2, 132, 3, ?, ?), (3, 15, 3, ?, ?)').run(
    makeRealMeta('exec-f1'),
    makeRealUser14Outer('exec-f1', 'hi', ['hi']),
    makeRealMeta('exec-f1'),
    makeRealPlanner15Outer('exec-f1', { stopReason: 2, toolCalls: [fCallA] }),
    makeRealMeta('exec-f1', fCallWrongId),
    makeReal132Outer('exec-f1', fCallWrongId, { resultText: 'ok' }),
    makeRealMeta('exec-f1'),
    makeRealPlanner15Outer('exec-f1', { response: 'ans', stopReason: 2 }),
  )
  assert.equal(
    verifyDurableTurnProof(home, 'real-fail', {
      afterStepIdx: -1,
      endStepIdx: 3,
      expectedInputTexts: ['hi'],
      expectedAnswerText: 'ans',
      expectedToolCalls: [{ name: 'read', argumentsJson: '{"path":"a"}', expectedResultText: 'ok' }],
    }).reason,
    'missing_or_mismatched_tool_proof',
  )
  assert.equal(
    verifyToolBatchWindow(home, 'real-fail', {
      fromStepIdx: 1,
      toStepIdx: 2,
      segments: [{ sentBlocks: [], expectedCalls: [{ name: 'read', argumentsJson: '{"path":"a"}', expectedResultText: 'ok' }] }],
    }).reason,
    'missing_or_mismatched_tool_step',
  )

  // 3b: Real 132 status=7 (ERROR) is unverified and stops rollback cursors before it.
  const err132Det = makeErrorDetailsPayload({ fullError: 'tool execution failed' })
  dbFail.prepare('INSERT INTO steps (idx, step_type, status, metadata, error_details, step_payload) VALUES (4, 15, 3, ?, NULL, ?), (5, 132, 7, ?, ?, ?)').run(
    makeRealMeta('exec-f2'),
    makeRealPlanner15Outer('exec-f2', { stopReason: 2, toolCalls: [fCallA] }),
    makeRealMeta('exec-f2', fCallA),
    err132Det,
    makeReal132Outer('exec-f2', fCallA, { status: 7, resultText: 'err', outerErr: err132Det }),
  )
  assert.equal(
    verifyToolBatchWindow(home, 'real-fail', {
      fromStepIdx: 4,
      toStepIdx: 5,
      segments: [{ sentBlocks: [], expectedCalls: [{ name: 'read', argumentsJson: '{"path":"a"}', isError: true, expectedResultText: 'err' }] }],
    }).reason,
    'incomplete_tool_step',
  )
  assert.equal(
    resolveStepRollbackCursors(home, 'real-fail', { nextMetaIdx: 0, lastStepIdx: 4, lastExecMetaIdx: -1 })?.lastStepIdx,
    4,
  )
  // Tool-calling 15 (stop=2, f7=[call], even with non-empty text) followed by 132(status=7) must NOT report segmentState='complete'.
  const turnDataIncompleteTool = readSessionTurnData(home, 'real-fail', {
    metaFloorIdx: null,
    lastStepIdx: 3,
    checkStepsError: true,
  })
  assert.equal(turnDataIncompleteTool?.segmentState, 'incomplete')
  assert.equal(turnDataIncompleteTool?.lastSignificantStep?.idx, 4)

  dbFail.prepare('INSERT INTO steps (idx, step_type, status, metadata, error_details, step_payload) VALUES (13, 15, 3, ?, NULL, ?), (14, 132, 7, ?, ?, ?)').run(
    makeRealMeta('exec-f5'),
    makeRealPlanner15Outer('exec-f5', { response: 'preamble text', stopReason: 2, toolCalls: [fCallA] }),
    makeRealMeta('exec-f5', fCallA),
    err132Det,
    makeReal132Outer('exec-f5', fCallA, { status: 7, resultText: 'err', outerErr: err132Det }),
  )
  assert.equal(
    readSessionTurnData(home, 'real-fail', {
      metaFloorIdx: null,
      lastStepIdx: 12,
      checkStepsError: true,
    })?.segmentState,
    'incomplete',
  )
  assert.equal(
    verifyDurableTurnProof(home, 'real-fail', {
      afterStepIdx: 12,
      endStepIdx: 14,
      expectedAnswerText: 'preamble text',
    }).reason,
    'undecodable_or_invalid_tool_step',
  )

  // 3c: Status=3 132 (f2.1 + f2.3) fails if caller expects isError=true or images, or if f2.1 missing (f2.3 only), or unknown f2 field.
  dbFail.prepare('INSERT INTO steps (idx, step_type, status, metadata, step_payload) VALUES (6, 15, 3, ?, ?), (7, 132, 3, ?, ?)').run(
    makeRealMeta('exec-f3'),
    makeRealPlanner15Outer('exec-f3', { stopReason: 2, toolCalls: [fCallA] }),
    makeRealMeta('exec-f3', fCallA),
    makeReal132Outer('exec-f3', fCallA, { resultText: 'plain-res' }),
  )
  assert.equal(
    verifyToolBatchWindow(home, 'real-fail', {
      fromStepIdx: 6,
      toStepIdx: 7,
      segments: [{ sentBlocks: [], expectedCalls: [{ name: 'read', isError: true, expectedResultText: 'plain-res' }] }],
    }).reason,
    'missing_or_mismatched_tool_step',
  )
  assert.equal(
    verifyToolBatchWindow(home, 'real-fail', {
      fromStepIdx: 6,
      toStepIdx: 7,
      segments: [
        {
          sentBlocks: [],
          expectedCalls: [
            { name: 'read', expectedResultText: 'plain-res', expectedResultImages: [{ data: Buffer.from('x').toString('base64'), mimeType: 'image/png' }] },
          ],
        },
      ],
    }).reason,
    'missing_or_mismatched_tool_step',
  )

  // f2.3 details only (no f2.1 text) -> fails closed (not tolerated as aux row).
  dbFail.prepare('INSERT INTO steps (idx, step_type, status, metadata, step_payload) VALUES (8, 132, 3, ?, ?)').run(
    makeRealMeta('exec-f3', fCallA),
    makeReal132Outer('exec-f3', fCallA, { resultText: undefined, includeDetails: true }),
  )
  assert.equal(
    verifyToolBatchWindow(home, 'real-fail', {
      fromStepIdx: 8,
      toStepIdx: 8,
      segments: [{ sentBlocks: [], expectedCalls: [{ name: 'read' }] }],
    }).reason,
    'undecodable_or_invalid_tool_step',
  )

  // Unknown f2 subfield alongside f2.1 -> fails closed.
  dbFail.prepare('INSERT INTO steps (idx, step_type, status, metadata, step_payload) VALUES (9, 132, 3, ?, ?)').run(
    makeRealMeta('exec-f3', fCallA),
    makeReal132Outer('exec-f3', fCallA, { resultText: 'ok', extraResultField: pbStringField(5, 'unknown') }),
  )
  assert.equal(
    verifyToolBatchWindow(home, 'real-fail', {
      fromStepIdx: 9,
      toStepIdx: 9,
      segments: [{ sentBlocks: [], expectedCalls: [{ name: 'read', expectedResultText: 'ok' }] }],
    }).reason,
    'undecodable_or_invalid_tool_step',
  )

  // Uncalibrated image in f2.4 without f2.9 -> fails closed.
  dbFail.prepare('INSERT INTO steps (idx, step_type, status, metadata, step_payload) VALUES (10, 132, 3, ?, ?)').run(
    makeRealMeta('exec-f3', fCallA),
    makeReal132Outer('exec-f3', fCallA, {
      resultText: undefined,
      extraResultField: pbBytesField(4, Buffer.concat([pbStringField(1, 'image/png'), pbBytesField(2, Buffer.from('img'))])),
    }),
  )
  assert.equal(
    verifyToolBatchWindow(home, 'real-fail', {
      fromStepIdx: 10,
      toStepIdx: 10,
      segments: [
        {
          sentBlocks: [],
          expectedCalls: [
            { name: 'read', expectedResultImages: [{ data: Buffer.from('img').toString('base64'), mimeType: 'image/png' }] },
          ],
        },
      ],
    }).reason,
    'undecodable_or_invalid_tool_step',
  )

  // 15.f7 without native id fails closed.
  dbFail.prepare('INSERT INTO steps (idx, step_type, status, metadata, step_payload) VALUES (11, 15, 3, ?, ?), (12, 132, 3, ?, ?)').run(
    makeRealMeta('exec-f4'),
    makeRealPlanner15Outer('exec-f4', { stopReason: 2, toolCalls: [{ name: 'read', argumentsJson: '{"path":"a"}', sig: fakeSig }] }),
    makeRealMeta('exec-f4', fCallA),
    makeReal132Outer('exec-f4', fCallA, { resultText: 'ok' }),
  )
  assert.equal(
    verifyToolBatchWindow(home, 'real-fail', {
      fromStepIdx: 11,
      toStepIdx: 12,
      segments: [{ sentBlocks: [], expectedCalls: [{ name: 'read', expectedResultText: 'ok' }] }],
    }).reason,
    'missing_or_mismatched_tool_step',
  )
  dbFail.close()

  // 4. Multi-turn verifyDurableTurnProof segments: contiguous 1.5.29 turns pass; edited A1, extra/incomplete/trailing steps fail closed.
  const { db: dbMulti } = openSessionDb(home, ('real-multi.db').replace(/\.db$/, ''), { t })
  dbMulti.prepare('INSERT INTO steps (idx, step_type, status, metadata, step_payload) VALUES (0, 14, 3, ?, ?), (1, 15, 3, ?, ?), (2, 132, 3, ?, ?), (3, 15, 3, ?, ?), (4, 14, 3, ?, ?), (5, 15, 3, ?, ?)').run(
    makeRealMeta('exec-m1'),
    makeRealUser14Outer('exec-m1', 'turn1', ['turn1']),
    makeRealMeta('exec-m1'),
    makeRealPlanner15Outer('exec-m1', { stopReason: 2, toolCalls: [fCallA] }),
    makeRealMeta('exec-m1', fCallA),
    makeReal132Outer('exec-m1', fCallA, { argEntries: [['path', 'a']], resultText: 'res1' }),
    makeRealMeta('exec-m1'),
    makeRealPlanner15Outer('exec-m1', { response: 'ans1', stopReason: 2 }),
    makeRealMeta('exec-m2'),
    makeRealUser14Outer('exec-m2', 'turn2', ['turn2']),
    makeRealMeta('exec-m2'),
    makeRealPlanner15Outer('exec-m2', { response: 'ans2', stopReason: 2 }),
  )
  const multiOk = verifyDurableTurnProof(home, 'real-multi', {
    afterStepIdx: -1,
    endStepIdx: 5,
    segments: [
      {
        expectedInputTexts: ['turn1'],
        expectedAnswerText: 'ans1',
        expectedToolCalls: [{ name: 'read', argumentsJson: '{"path":"a"}', isError: false, expectedResultText: 'res1' }],
      },
      {
        expectedInputTexts: ['turn2'],
        expectedAnswerText: 'ans2',
      },
    ],
  })
  assert.deepEqual(multiOk, { ok: true, answerStepIdx: 5, inputStepIdx: 0 })

  // Edited first answer -> answer_text_mismatch
  assert.equal(
    verifyDurableTurnProof(home, 'real-multi', {
      afterStepIdx: -1,
      endStepIdx: 5,
      segments: [
        {
          expectedInputTexts: ['turn1'],
          expectedAnswerText: 'tampered ans1',
          expectedToolCalls: [{ name: 'read', argumentsJson: '{"path":"a"}', isError: false, expectedResultText: 'res1' }],
        },
        { expectedInputTexts: ['turn2'], expectedAnswerText: 'ans2' },
      ],
    }).reason,
    'answer_text_mismatch',
  )

  // Missing second segment when DB ends at step 3 -> missing_or_mismatched_input
  assert.equal(
    verifyDurableTurnProof(home, 'real-multi', {
      afterStepIdx: -1,
      endStepIdx: 3,
      segments: [
        {
          expectedInputTexts: ['turn1'],
          expectedAnswerText: 'ans1',
          expectedToolCalls: [{ name: 'read', argumentsJson: '{"path":"a"}', isError: false, expectedResultText: 'res1' }],
        },
        { expectedInputTexts: ['turn2'], expectedAnswerText: 'ans2' },
      ],
    }).reason,
    'missing_or_mismatched_input',
  )

  // Extra trailing step after segment 2 -> trailing_step_after_answer; extra step between turns -> reordered_or_extra_step.
  dbMulti.prepare('INSERT INTO steps (idx, step_type, status, metadata, step_payload) VALUES (6, 15, 3, ?, ?)').run(
    makeRealMeta('exec-m2'),
    makeRealPlanner15Outer('exec-m2', { response: 'extra', stopReason: 2 }),
  )
  assert.equal(
    verifyDurableTurnProof(home, 'real-multi', {
      afterStepIdx: -1,
      endStepIdx: 6,
      segments: [
        {
          expectedInputTexts: ['turn1'],
          expectedAnswerText: 'ans1',
          expectedToolCalls: [{ name: 'read', argumentsJson: '{"path":"a"}', isError: false, expectedResultText: 'res1' }],
        },
        { expectedInputTexts: ['turn2'], expectedAnswerText: 'ans2' },
      ],
    }).reason,
    'trailing_step_after_answer',
  )
  assert.equal(
    verifyDurableTurnProof(home, 'real-multi', {
      afterStepIdx: -1,
      endStepIdx: 6,
      segments: [
        {
          expectedInputTexts: ['turn1'],
          expectedAnswerText: 'ans1',
          expectedToolCalls: [{ name: 'read', argumentsJson: '{"path":"a"}', isError: false, expectedResultText: 'res1' }],
        },
        { expectedInputTexts: ['turn2'], expectedAnswerText: 'ans2' },
        { expectedInputTexts: ['turn3'], expectedAnswerText: 'extra' },
      ],
    }).reason,
    'reordered_or_extra_step',
  )
  dbMulti.close()
})

test('regression (#279 part2): observed 132 metadata.4 rejects standalone without 15.f7, enforces ID/args/order, prevents unproven skips, keeps self-contained genai 132', (t) => {
  const home = makeTempHome(t)
  const convDir = join(home, 'agy', 'conversations')
  const { db: db } = openSessionDb(home, ('native2-strict.db').replace(/\.db$/, ''), { t })

  const mkMeta = (execId, tc) =>
    Buffer.concat([
      pbStringField(1, 'meta-v1'),
      ...(tc
        ? [
            pbBytesField(
              4,
              Buffer.concat([
                ...(tc.id !== undefined ? [pbStringField(1, tc.id)] : []),
                ...(tc.name !== undefined ? [pbStringField(2, tc.name)] : []),
                ...(tc.argumentsJson !== undefined ? [pbStringField(3, tc.argumentsJson)] : []),
              ]),
            ),
          ]
        : []),
      pbStringField(12, execId),
    ])
  const mk132MetaOnly = (execId, tc, resText = 'ok') =>
    Buffer.concat([
      pbVarintField(1, 132),
      pbVarintField(4, 3),
      pbBytesField(5, mkMeta(execId, tc)),
      pbBytesField(
        140,
        Buffer.concat([
          pbBytesField(2, Buffer.concat([pbStringField(1, resText), pbBytesField(3, pbStringField(5, 'det'))])),
        ]),
      ),
    ])
  const mk15Outer = (execId, { response, stopReason = 2, toolCalls = [] } = {}) =>
    Buffer.concat([
      pbVarintField(1, 15),
      pbVarintField(4, 3),
      pbBytesField(5, mkMeta(execId)),
      pbBytesField(20, makePlannerPayload(response, stopReason, toolCalls)),
    ])
  const mk14Outer = (execId, text) =>
    Buffer.concat([
      pbVarintField(1, 14),
      pbVarintField(4, 3),
      pbBytesField(5, mkMeta(execId)),
      pbBytesField(19, pbStringField(2, text)),
    ])

  const c1 = { id: 'call_agy_s1', name: 'read', argumentsJson: '{"path":"a.ts"}' }
  const c2 = { id: 'call_agy_s2', name: 'grep', argumentsJson: '{"q":"x"}' }

  // 1. Standalone observed 132 (metadata.4, 1 step and multiple steps) MUST fail without 15.f7.
  db.prepare('INSERT INTO steps (idx, step_type, status, metadata, step_payload) VALUES (0, 14, 3, ?, ?), (1, 132, 3, ?, ?), (2, 132, 3, ?, ?), (3, 15, 3, ?, ?)').run(
    mkMeta('ex1'),
    mk14Outer('ex1', 'u1'),
    mkMeta('ex1', c1),
    mk132MetaOnly('ex1', c1, 'r1'),
    mkMeta('ex1', c2),
    mk132MetaOnly('ex1', c2, 'r2'),
    mkMeta('ex1'),
    mk15Outer('ex1', { response: 'ans1' }),
  )
  assert.equal(
    verifyToolBatchWindow(home, 'native2-strict', {
      fromStepIdx: 1,
      toStepIdx: 1,
      segments: [{ sentBlocks: [], expectedCalls: [{ name: 'read', argumentsJson: '{"path":"a.ts"}', expectedResultText: 'r1' }] }],
    }).reason,
    'missing_or_mismatched_tool_step',
  )
  assert.equal(
    verifyToolBatchWindow(home, 'native2-strict', {
      fromStepIdx: 0,
      toStepIdx: 2,
      segments: [
        {
          sentBlocks: [{ type: 'text', text: 'u1' }],
          expectedCalls: [
            { name: 'read', expectedResultText: 'r1' },
            { name: 'grep', expectedResultText: 'r2' },
          ],
        },
      ],
    }).reason,
    'missing_or_mismatched_tool_step',
  )
  assert.equal(
    verifyDurableTurnProof(home, 'native2-strict', {
      afterStepIdx: -1,
      endStepIdx: 3,
      expectedInputTexts: ['u1'],
      expectedAnswerText: 'ans1',
      expectedToolCalls: [
        { name: 'read', expectedResultText: 'r1' },
        { name: 'grep', expectedResultText: 'r2' },
      ],
    }).reason,
    'missing_or_mismatched_tool_proof',
  )

  // Hybrid 132 (metadata.4 + f2.9 GenaiToolResult without f3/f2.8 GenaiToolCall) also cannot stand alone.
  const hybrid132 = pbBytesField(
    2,
    pbBytesField(
      9,
      Buffer.concat([
        pbStringField(1, c1.id),
        pbBytesField(7, Buffer.concat([pbStringField(1, 'read'), pbStringField(2, 'host'), pbBytesField(7, pbStringField(3, 'ok'))])),
      ]),
    ),
  )
  db.prepare('INSERT INTO steps (idx, step_type, status, metadata, step_payload) VALUES (4, 132, 3, ?, ?)').run(
    mkMeta('ex1', c1),
    hybrid132,
  )
  assert.equal(
    verifyToolBatchWindow(home, 'native2-strict', {
      fromStepIdx: 4,
      toStepIdx: 4,
      segments: [{ sentBlocks: [], expectedCalls: [{ name: 'read', expectedResultText: 'ok' }] }],
    }).reason,
    'missing_or_mismatched_tool_step',
  )

  // 2. Args mismatch, missing args on 15.f7, reversed order, and extra 132 fail closed.
  db.prepare('INSERT INTO steps (idx, step_type, status, metadata, step_payload) VALUES (10, 15, 3, ?, ?), (11, 132, 3, ?, ?)').run(
    mkMeta('ex2'),
    mk15Outer('ex2', { toolCalls: [{ id: c1.id, name: c1.name, argumentsJson: '{"path":"other.ts"}' }] }),
    mkMeta('ex2', c1),
    mk132MetaOnly('ex2', c1, 'r1'),
  )
  assert.equal(
    verifyToolBatchWindow(home, 'native2-strict', {
      fromStepIdx: 10,
      toStepIdx: 11,
      segments: [{ sentBlocks: [], expectedCalls: [{ name: 'read', expectedResultText: 'r1' }] }],
    }).reason,
    'missing_or_mismatched_tool_step',
  )
  db.prepare('INSERT INTO steps (idx, step_type, status, metadata, step_payload) VALUES (12, 15, 3, ?, ?), (13, 132, 3, ?, ?)').run(
    mkMeta('ex2b'),
    mk15Outer('ex2b', { toolCalls: [{ id: c1.id, name: c1.name }] }),
    mkMeta('ex2b', c1),
    mk132MetaOnly('ex2b', c1, 'r1'),
  )
  assert.equal(
    verifyToolBatchWindow(home, 'native2-strict', {
      fromStepIdx: 12,
      toStepIdx: 13,
      segments: [{ sentBlocks: [], expectedCalls: [{ name: 'read', expectedResultText: 'r1' }] }],
    }).reason,
    'missing_or_mismatched_tool_step',
  )
  db.prepare('INSERT INTO steps (idx, step_type, status, metadata, step_payload) VALUES (14, 15, 3, ?, ?), (15, 132, 3, ?, ?), (16, 132, 3, ?, ?)').run(
    mkMeta('ex3'),
    mk15Outer('ex3', { toolCalls: [c1, c2] }),
    mkMeta('ex3', c2),
    mk132MetaOnly('ex3', c2, 'r2'),
    mkMeta('ex3', c1),
    mk132MetaOnly('ex3', c1, 'r1'),
  )
  assert.equal(
    verifyToolBatchWindow(home, 'native2-strict', {
      fromStepIdx: 14,
      toStepIdx: 16,
      segments: [
        {
          sentBlocks: [],
          expectedCalls: [
            { name: 'grep', expectedResultText: 'r2' },
            { name: 'read', expectedResultText: 'r1' },
          ],
        },
      ],
    }).reason,
    'missing_or_mismatched_tool_step',
  )

  // 3. Unproven step skips prevented in verifyToolBatchWindow (23 CHECKPOINT, non-DONE 15, unsafe stop=3 15, empty 132, trailing 132 after plain 15).
  db.prepare('INSERT INTO steps (idx, step_type, status, metadata, step_payload) VALUES (20, 15, 3, ?, ?), (21, 23, 3, NULL, ?), (22, 132, 3, ?, ?)').run(
    mkMeta('ex4'),
    mk15Outer('ex4', { toolCalls: [c1] }),
    pbStringField(1, 'ckpt'),
    mkMeta('ex4', c1),
    mk132MetaOnly('ex4', c1, 'r1'),
  )
  assert.equal(
    verifyToolBatchWindow(home, 'native2-strict', {
      fromStepIdx: 20,
      toStepIdx: 22,
      segments: [{ sentBlocks: [], expectedCalls: [{ name: 'read', expectedResultText: 'r1' }] }],
    }).reason,
    'unexpected_step_type',
  )
  db.prepare('INSERT INTO steps (idx, step_type, status, metadata, step_payload) VALUES (23, 15, 3, ?, ?), (24, 15, 8, ?, ?), (25, 132, 3, ?, ?)').run(
    mkMeta('ex5'),
    mk15Outer('ex5', { toolCalls: [c1] }),
    mkMeta('ex5'),
    mk15Outer('ex5', { response: 'gen' }),
    mkMeta('ex5', c1),
    mk132MetaOnly('ex5', c1, 'r1'),
  )
  assert.equal(
    verifyToolBatchWindow(home, 'native2-strict', {
      fromStepIdx: 23,
      toStepIdx: 25,
      segments: [{ sentBlocks: [], expectedCalls: [{ name: 'read', expectedResultText: 'r1' }] }],
    }).reason,
    'incomplete_tool_step',
  )
  db.prepare('INSERT INTO steps (idx, step_type, status, metadata, step_payload) VALUES (26, 15, 3, ?, ?), (27, 132, 3, ?, ?), (28, 15, 3, ?, ?)').run(
    mkMeta('ex6'),
    mk15Outer('ex6', { toolCalls: [c1] }),
    mkMeta('ex6', c1),
    mk132MetaOnly('ex6', c1, 'r1'),
    mkMeta('ex6'),
    mk15Outer('ex6', { response: 'trunc', stopReason: 3 }),
  )
  assert.equal(
    verifyToolBatchWindow(home, 'native2-strict', {
      fromStepIdx: 26,
      toStepIdx: 28,
      segments: [{ sentBlocks: [], expectedCalls: [{ name: 'read', expectedResultText: 'r1' }] }],
    }).reason,
    'unsafe_planner_stop_reason',
  )
  db.prepare('INSERT INTO steps (idx, step_type, status, metadata, step_payload) VALUES (29, 15, 3, ?, ?), (30, 132, 3, ?, ?), (31, 132, 3, ?, ?)').run(
    mkMeta('ex7'),
    mk15Outer('ex7', { toolCalls: [c1] }),
    mkMeta('ex7', c1),
    mk132MetaOnly('ex7', c1, 'r1'),
    mkMeta('ex7'),
    pbStringField(99, 'unknown-aux-132'),
  )
  assert.equal(
    verifyToolBatchWindow(home, 'native2-strict', {
      fromStepIdx: 29,
      toStepIdx: 31,
      segments: [{ sentBlocks: [], expectedCalls: [{ name: 'read', expectedResultText: 'r1' }] }],
    }).reason,
    'undecodable_or_invalid_tool_step',
  )

  // 4. Genuinely self-contained synthetic genai 132 (f3 + f2.9) across multiple steps still works standalone.
  db.prepare('INSERT INTO steps (idx, step_type, status, step_payload) VALUES (40, 132, 3, ?), (41, 132, 3, ?)').run(
    makeGenericToolDonePayload({ callId: 'sc1', name: 'read', resultText: 's1' }),
    makeGenericToolDonePayload({ callId: 'sc2', name: 'bash', resultText: 's2' }),
  )
  const selfOk = verifyToolBatchWindow(home, 'native2-strict', {
    fromStepIdx: 40,
    toStepIdx: 41,
    segments: [
      {
        sentBlocks: [],
        expectedCalls: [
          { name: 'read', expectedResultText: 's1' },
          { name: 'bash', expectedResultText: 's2' },
        ],
      },
    ],
  })
  assert.equal(selfOk.status, 'proven')
  assert.equal(selfOk.batchEndStepIdx, 41)
  db.close()
})

test('CP3b r2: verifyControlledTurnEvidence enforces ordered steps, rejects 101/unknown/non-DONE/extra calls/unrelated content, and verifies ordered max_tokens continuations', (t) => {
  const home = makeTempHome(t)
  const convDir = join(home, 'agy', 'conversations')
  const execMeta = (execId) => pbStringField(12, execId)
  const resetSteps = (db, rows) => {
    db.exec('DELETE FROM steps')
    const ins = db.prepare(
      'INSERT INTO steps (idx, step_type, status, metadata, error_details, step_payload) VALUES (?, ?, ?, ?, ?, ?)',
    )
    for (const r of rows) {
      ins.run(r.idx, r.stepType, r.status ?? 3, r.metadata ?? null, r.errorDetails ?? null, r.payload)
    }
  }
  const sid = 'ctrl-ordered'
  const { db: db } = openSessionDb(home, (`${sid}.db`).replace(/\.db$/, ''), { t })

  // 1. Valid single turn + valid 17 -> same-execution 15 recovery.
  const err503 = makeErrorDetailsPayload({ fullError: 'UNAVAILABLE (code 503): down' })
  resetSteps(db, [
    { idx: 0, stepType: 14, metadata: execMeta('e1'), payload: makeUserInputPayload('hello') },
    { idx: 1, stepType: 17, status: 7, metadata: execMeta('e1'), errorDetails: err503, payload: makeErrorMessagePayload(err503) },
    { idx: 2, stepType: 15, metadata: execMeta('e1'), payload: makePlannerPayload('world', 2) },
  ])
  assert.equal(
    verifyControlledTurnEvidence(home, sid, {
      afterStepIdx: -1,
      endStepIdx: 2,
      expectInput: true,
      expectedInputText: 'hello',
      continuations: 0,
      expectedAnswerText: 'world',
    }).ok,
    true,
  )

  // 2. Rejects reordered 15(A), 14(U).
  resetSteps(db, [
    { idx: 0, stepType: 15, metadata: execMeta('e1'), payload: makePlannerPayload('world', 2) },
    { idx: 1, stepType: 14, metadata: execMeta('e1'), payload: makeUserInputPayload('hello') },
  ])
  assert.equal(
    verifyControlledTurnEvidence(home, sid, {
      afterStepIdx: -1,
      endStepIdx: 1,
      expectInput: true,
      expectedInputText: 'hello',
      continuations: 0,
      expectedAnswerText: 'world',
    }).reason,
    'reordered_or_extra_step',
  )

  // 3. Rejects extra DONE 15 before or after final 15.
  resetSteps(db, [
    { idx: 0, stepType: 14, metadata: execMeta('e1'), payload: makeUserInputPayload('hello') },
    { idx: 1, stepType: 15, metadata: execMeta('e1'), payload: makePlannerPayload('bogus', 2) },
    { idx: 2, stepType: 15, metadata: execMeta('e1'), payload: makePlannerPayload('world', 2) },
  ])
  assert.equal(
    verifyControlledTurnEvidence(home, sid, {
      afterStepIdx: -1,
      endStepIdx: 2,
      expectInput: true,
      expectedInputText: 'hello',
      continuations: 0,
      expectedAnswerText: 'world',
    }).reason,
    'trailing_step_after_answer',
  )

  // 4. Rejects unverified unknown steps including 101 SYSTEM_MESSAGE, 23 CHECKPOINT, and 999.
  for (const [stepType, payload] of [
    [101, makeStepOuter(101, 3, 114, pbStringField(1, 'injected sys'))],
    [23, Buffer.from('cp')],
    [999, Buffer.from('unknown')],
  ]) {
    resetSteps(db, [
      { idx: 0, stepType: 14, metadata: execMeta('e1'), payload: makeUserInputPayload('hello') },
      { idx: 1, stepType, metadata: execMeta('e1'), payload },
      { idx: 2, stepType: 15, metadata: execMeta('e1'), payload: makePlannerPayload('world', 2) },
    ])
    assert.equal(
      verifyControlledTurnEvidence(home, sid, {
        afterStepIdx: -1,
        endStepIdx: 2,
        expectInput: true,
        expectedInputText: 'hello',
        continuations: 0,
        expectedAnswerText: 'world',
      }).reason,
      'unexpected_step_type',
      `stepType=${stepType} must be rejected`,
    )
  }

  // 5. Rejects non-DONE 15 and unexplained extra tool calls (15 with toolCalls or 132 when disallowed).
  resetSteps(db, [
    { idx: 0, stepType: 14, metadata: execMeta('e1'), payload: makeUserInputPayload('hello') },
    { idx: 1, stepType: 15, status: 7, metadata: execMeta('e1'), payload: makePlannerPayload('partial', 2) },
    { idx: 2, stepType: 15, metadata: execMeta('e1'), payload: makePlannerPayload('world', 2) },
  ])
  assert.equal(
    verifyControlledTurnEvidence(home, sid, {
      afterStepIdx: -1,
      endStepIdx: 2,
      expectInput: true,
      expectedInputText: 'hello',
      continuations: 0,
      expectedAnswerText: 'world',
    }).reason,
    'planner_not_done',
  )

  const tcCall = pbBytesField(7, Buffer.concat([pbStringField(1, 'c1'), pbStringField(2, 'bash'), pbStringField(3, '{}')]))
  resetSteps(db, [
    { idx: 0, stepType: 14, metadata: execMeta('e1'), payload: makeUserInputPayload('hello') },
    {
      idx: 1,
      stepType: 15,
      metadata: execMeta('e1'),
      payload: Buffer.concat([makePlannerPayload('world', 2), tcCall]),
    },
  ])
  assert.equal(
    verifyControlledTurnEvidence(home, sid, {
      afterStepIdx: -1,
      endStepIdx: 1,
      expectInput: true,
      expectedInputText: 'hello',
      continuations: 0,
      expectedAnswerText: 'world',
    }).reason,
    'unexpected_tool_calls',
  )

  // 6. Ordered max_tokens continuations: valid ordered sequence passes; unrelated content or non-MAX_TOKENS step rejects.
  resetSteps(db, [
    { idx: 0, stepType: 14, metadata: execMeta('e1'), payload: makeUserInputPayload('hello') },
    { idx: 1, stepType: 15, metadata: execMeta('e1'), payload: makePlannerPayload('part1 ', 3) },
    { idx: 2, stepType: 14, metadata: execMeta('e2'), payload: makeUserInputPayload('CONT') },
    { idx: 3, stepType: 15, metadata: execMeta('e2'), payload: makePlannerPayload('part2', 2) },
  ])
  assert.equal(
    verifyControlledTurnEvidence(home, sid, {
      afterStepIdx: -1,
      endStepIdx: 3,
      expectInput: true,
      expectedInputText: 'hello',
      continuePromptText: 'CONT',
      continuations: 1,
      expectedAnswerText: 'part1 part2',
    }).ok,
    true,
  )

  // Unrelated content in segment 0 even when segment 1 matches expectedAnswerText must fail.
  resetSteps(db, [
    { idx: 0, stepType: 14, metadata: execMeta('e1'), payload: makeUserInputPayload('hello') },
    { idx: 1, stepType: 15, metadata: execMeta('e1'), payload: makePlannerPayload('UNRELATED ', 3) },
    { idx: 2, stepType: 14, metadata: execMeta('e2'), payload: makeUserInputPayload('CONT') },
    { idx: 3, stepType: 15, metadata: execMeta('e2'), payload: makePlannerPayload('part2', 2) },
  ])
  assert.equal(
    verifyControlledTurnEvidence(home, sid, {
      afterStepIdx: -1,
      endStepIdx: 3,
      expectInput: true,
      expectedInputText: 'hello',
      continuePromptText: 'CONT',
      continuations: 1,
      expectedAnswerText: 'part2',
    }).reason,
    'answer_text_mismatch',
  )

  // Intermediate segment with STOP_PATTERN instead of MAX_TOKENS when continuations=1 must fail.
  resetSteps(db, [
    { idx: 0, stepType: 14, metadata: execMeta('e1'), payload: makeUserInputPayload('hello') },
    { idx: 1, stepType: 15, metadata: execMeta('e1'), payload: makePlannerPayload('part1 ', 2) },
    { idx: 2, stepType: 14, metadata: execMeta('e2'), payload: makeUserInputPayload('CONT') },
    { idx: 3, stepType: 15, metadata: execMeta('e2'), payload: makePlannerPayload('part2', 2) },
  ])
  assert.equal(
    verifyControlledTurnEvidence(home, sid, {
      afterStepIdx: -1,
      endStepIdx: 3,
      expectInput: true,
      expectedInputText: 'hello',
      continuePromptText: 'CONT',
      continuations: 1,
      expectedAnswerText: 'part1 part2',
    }).reason,
    'reordered_or_extra_step',
  )
  db.close()
})

function makeToolWindowFixture(db) {
  const mkMeta = (execId, tc) =>
    Buffer.concat([
      pbStringField(1, 'meta-v1'),
      ...(tc
        ? [
            pbBytesField(
              4,
              Buffer.concat([
                ...(tc.id !== undefined ? [pbStringField(1, tc.id)] : []),
                ...(tc.name !== undefined ? [pbStringField(2, tc.name)] : []),
                ...(tc.argumentsJson !== undefined ? [pbStringField(3, tc.argumentsJson)] : []),
              ]),
            ),
          ]
        : []),
      pbStringField(12, execId),
    ])
  const mk14 = (execId, text) =>
    Buffer.concat([
      pbVarintField(1, 14),
      pbVarintField(4, 3),
      pbBytesField(5, mkMeta(execId)),
      pbBytesField(19, pbStringField(2, text)),
    ])
  const mk15 = (execId, { response, stopReason = 2, toolCalls = [] } = {}) =>
    Buffer.concat([
      pbVarintField(1, 15),
      pbVarintField(4, 3),
      pbBytesField(5, mkMeta(execId)),
      pbBytesField(20, makePlannerPayload(response, stopReason, toolCalls)),
    ])
  const mk132 = (execId, tc, resText = 'ok', status = 3) =>
    Buffer.concat([
      pbVarintField(1, 132),
      pbVarintField(4, status),
      pbBytesField(5, mkMeta(execId, tc)),
      pbBytesField(
        140,
        Buffer.concat([
          pbBytesField(2, Buffer.concat([pbStringField(1, resText), pbBytesField(3, pbStringField(5, 'det'))])),
        ]),
      ),
    ])
  const resetSteps = (rows) => {
    db.exec('DELETE FROM steps')
    const ins = db.prepare(
      'INSERT INTO steps (idx, step_type, status, metadata, error_details, step_payload) VALUES (?, ?, ?, ?, ?, ?)',
    )
    for (const r of rows) {
      ins.run(r.idx, r.stepType, r.status ?? 3, r.metadata ?? null, r.errorDetails ?? null, r.payload)
    }
  }
  const exp = (tc, res) => ({ name: tc.name, argumentsJson: tc.argumentsJson, expectedResultText: res })
  return { mkMeta, mk14, mk15, mk132, resetSteps, exp }
}

test('verifyToolBatchWindow: 3-state split progression, consecutive planner groups, mid-split steer, error fences, and fail-closed negative controls', (t) => {
  const home = makeTempHome(t)
  const sid = 'win-3state'
  const { db } = openSessionDb(home, sid, { t })
  const { mkMeta, mk14, mk15, mk132, resetSteps, exp } = makeToolWindowFixture(db)

  const c1 = { id: 'call_1', name: 'read', argumentsJson: '{"path":"a.ts"}' }
  const c2 = { id: 'call_2', name: 'grep', argumentsJson: '{"q":"foo"}' }
  const c3 = { id: 'call_3', name: 'bash', argumentsJson: '{"cmd":"ls"}' }

  // 1. 3-state progression across a 3-call PLANNER_RESPONSE: in_progress (1/3, 2/3) -> proven (3/3) with batchEndStepIdx = max(matchedSteps.idx).
  resetSteps([
    { idx: 0, stepType: 14, metadata: mkMeta('e1'), payload: mk14('e1', 'run 3 tools') },
    { idx: 1, stepType: 15, metadata: mkMeta('e1'), payload: mk15('e1', { toolCalls: [c1, c2, c3] }) },
    { idx: 2, stepType: 132, metadata: mkMeta('e1', c1), payload: mk132('e1', c1, 'r1') },
    { idx: 3, stepType: 132, metadata: mkMeta('e1', c2), payload: mk132('e1', c2, 'r2') },
    { idx: 4, stepType: 132, metadata: mkMeta('e1', c3), payload: mk132('e1', c3, 'r3') },
    { idx: 5, stepType: 15, metadata: mkMeta('e1'), payload: mk15('e1', { response: 'done' }) },
  ])
  const seg1 = { sentBlocks: [{ type: 'text', text: 'run 3 tools' }], expectedCalls: [exp(c1, 'r1')] }
  const seg2 = { sentBlocks: [], expectedCalls: [exp(c2, 'r2')] }
  const seg3 = { sentBlocks: [], expectedCalls: [exp(c3, 'r3')] }

  const p1 = verifyToolBatchWindow(home, sid, { fromStepIdx: 0, toStepIdx: 2, segments: [seg1] })
  assert.equal(p1.status, 'in_progress')
  assert.equal(p1.pendingPlannerRemaining, 2)
  assert.equal(p1.matchedSteps.length, 1)

  const p2 = verifyToolBatchWindow(home, sid, { fromStepIdx: 0, toStepIdx: 3, segments: [seg1, seg2] })
  assert.equal(p2.status, 'in_progress')
  assert.equal(p2.pendingPlannerRemaining, 1)
  assert.equal(p2.matchedSteps.length, 2)

  const p3 = verifyToolBatchWindow(home, sid, { fromStepIdx: 0, toStepIdx: 5, segments: [seg1, seg2, seg3] })
  assert.equal(p3.status, 'proven')
  assert.equal(p3.leadingInputStepIdx, 0)
  assert.equal(p3.batchEndStepIdx, 4)
  assert.equal(p3.matchedSteps.length, 3)

  // 2. Multi-segment window spanning two consecutive PLANNER_RESPONSE groups, plus planner-coupling rejection of undeclared standalone tools.
  resetSteps([
    { idx: 0, stepType: 15, metadata: mkMeta('e1'), payload: mk15('e1', { toolCalls: [c1] }) },
    { idx: 1, stepType: 132, metadata: mkMeta('e1', c1), payload: mk132('e1', c1, 'r1') },
    { idx: 2, stepType: 15, metadata: mkMeta('e1'), payload: mk15('e1', { toolCalls: [c2] }) },
    { idx: 3, stepType: 132, metadata: mkMeta('e1', c2), payload: mk132('e1', c2, 'r2') },
  ])
  const twoGroups = verifyToolBatchWindow(home, sid, {
    fromStepIdx: 0,
    toStepIdx: 3,
    segments: [
      { sentBlocks: [], expectedCalls: [exp(c1, 'r1')] },
      { sentBlocks: [], expectedCalls: [exp(c2, 'r2')] },
    ],
  })
  assert.equal(twoGroups.status, 'proven')
  assert.equal(twoGroups.batchEndStepIdx, 3)

  // Undeclared !requiresPrecedingPlanner tool (self-contained 132 or 38) after a closed planner group must fail closed.
  for (const extraRow of [
    { idx: 2, stepType: 132, payload: makeGenericToolDonePayload({ callId: 'sc-after', name: 'grep', resultText: 'r2' }) },
    { idx: 2, stepType: 38, payload: makeMcpToolStepPayload({ id: 'mcp-after', name: 'grep', argumentsJson: '{"q":"foo"}', resultString: 'r2' }) },
  ]) {
    resetSteps([
      { idx: 0, stepType: 15, metadata: mkMeta('e1'), payload: mk15('e1', { toolCalls: [c1] }) },
      { idx: 1, stepType: 132, metadata: mkMeta('e1', c1), payload: mk132('e1', c1, 'r1') },
      extraRow,
    ])
    assert.deepEqual(
      verifyToolBatchWindow(home, sid, {
        fromStepIdx: 0,
        toStepIdx: 2,
        segments: [
          { sentBlocks: [], expectedCalls: [exp(c1, 'r1')] },
          { sentBlocks: [], expectedCalls: [{ name: 'grep', expectedResultText: 'r2' }] },
        ],
      }),
      { status: 'mismatch', reason: 'missing_or_mismatched_tool_step' },
    )
  }

  // Tool-call PLANNER_RESPONSE after an unplanned self-contained tool must also fail closed.
  resetSteps([
    { idx: 0, stepType: 132, payload: makeGenericToolDonePayload({ callId: 'sc-first', name: 'read', resultText: 'r1' }) },
    { idx: 1, stepType: 15, metadata: mkMeta('e1'), payload: mk15('e1', { toolCalls: [c2] }) },
    { idx: 2, stepType: 132, metadata: mkMeta('e1', c2), payload: mk132('e1', c2, 'r2') },
  ])
  assert.deepEqual(
    verifyToolBatchWindow(home, sid, {
      fromStepIdx: 0,
      toStepIdx: 2,
      segments: [
        { sentBlocks: [], expectedCalls: [{ name: 'read', expectedResultText: 'r1' }] },
        { sentBlocks: [], expectedCalls: [exp(c2, 'r2')] },
      ],
    }),
    { status: 'mismatch', reason: 'missing_or_mismatched_tool_step' },
  )

  // 3. Mid-split USER_INPUT (steerBlocks) between c1 and c2 of an open PLANNER_RESPONSE.
  resetSteps([
    { idx: 0, stepType: 14, metadata: mkMeta('e1'), payload: mk14('e1', 'initial') },
    { idx: 1, stepType: 15, metadata: mkMeta('e1'), payload: mk15('e1', { toolCalls: [c1, c2, c3] }) },
    { idx: 2, stepType: 132, metadata: mkMeta('e1', c1), payload: mk132('e1', c1, 'r1') },
    { idx: 3, stepType: 14, metadata: mkMeta('e1'), payload: mk14('e1', 'mid steer') },
    { idx: 4, stepType: 132, metadata: mkMeta('e1', c2), payload: mk132('e1', c2, 'r2') },
    { idx: 5, stepType: 132, metadata: mkMeta('e1', c3), payload: mk132('e1', c3, 'r3') },
  ])
  const steerSegs = [
    { sentBlocks: [{ type: 'text', text: 'initial' }], expectedCalls: [exp(c1, 'r1')] },
    { sentBlocks: [{ type: 'text', text: 'mid steer' }], expectedCalls: [exp(c2, 'r2')] },
    { sentBlocks: [], expectedCalls: [exp(c3, 'r3')] },
  ]
  const midProg = verifyToolBatchWindow(home, sid, { fromStepIdx: 0, toStepIdx: 4, segments: steerSegs.slice(0, 2) })
  assert.equal(midProg.status, 'in_progress')
  assert.equal(midProg.pendingPlannerRemaining, 1)
  const midDone = verifyToolBatchWindow(home, sid, { fromStepIdx: 0, toStepIdx: 5, segments: steerSegs })
  assert.equal(midDone.status, 'proven')
  assert.equal(midDone.leadingInputStepIdx, 0)
  assert.equal(midDone.batchEndStepIdx, 5)
  assert.deepEqual(
    verifyToolBatchWindow(home, sid, {
      fromStepIdx: 0,
      toStepIdx: 5,
      segments: [
        steerSegs[0],
        { sentBlocks: [{ type: 'text', text: 'wrong steer' }], expectedCalls: [exp(c2, 'r2')] },
        steerSegs[2],
      ],
    }),
    { status: 'mismatch', reason: 'missing_or_mismatched_input' },
  )

  // 4. sawInputAfter fence & ERROR_MESSAGE before required segment USER_INPUT.
  const err503 = makeErrorDetailsPayload({ fullError: 'UNAVAILABLE (code 503): down' })
  resetSteps([
    { idx: 0, stepType: 15, metadata: mkMeta('e1'), payload: mk15('e1', { toolCalls: [c1] }) },
    { idx: 1, stepType: 132, metadata: mkMeta('e1', c1), payload: mk132('e1', c1, 'r1') },
    { idx: 2, stepType: 17, status: 7, metadata: mkMeta('e1'), errorDetails: err503, payload: makeErrorMessagePayload(err503) },
    { idx: 3, stepType: 14, metadata: mkMeta('e1'), payload: mk14('e1', 'steer after err') },
    { idx: 4, stepType: 15, metadata: mkMeta('e1'), payload: mk15('e1', { toolCalls: [c2] }) },
    { idx: 5, stepType: 132, metadata: mkMeta('e1', c2), payload: mk132('e1', c2, 'r2') },
  ])
  // ERROR_MESSAGE(e1) arrives while seg 1 awaits USER_INPUT('steer after err') -> rejected immediately before USER_INPUT!
  assert.deepEqual(
    verifyToolBatchWindow(home, sid, {
      fromStepIdx: 0,
      toStepIdx: 5,
      segments: [
        { sentBlocks: [], expectedCalls: [exp(c1, 'r1')] },
        { sentBlocks: [{ type: 'text', text: 'steer after err' }], expectedCalls: [exp(c2, 'r2')] },
      ],
    }),
    { status: 'mismatch', reason: 'unexpected_prompt_in_batch' },
  )
  // ERROR_MESSAGE(e1) mid-segment followed by USER_INPUT(steer, e1) -> PLANNER_RESPONSE(e1) MUST NOT clear unrecoveredError.
  resetSteps([
    { idx: 0, stepType: 15, metadata: mkMeta('e1'), payload: mk15('e1', { toolCalls: [c1, c2] }) },
    { idx: 1, stepType: 17, status: 7, metadata: mkMeta('e1'), errorDetails: err503, payload: makeErrorMessagePayload(err503) },
    { idx: 2, stepType: 132, metadata: mkMeta('e1', c1), payload: mk132('e1', c1, 'r1') },
    { idx: 3, stepType: 14, metadata: mkMeta('e1'), payload: mk14('e1', 'steer') },
    { idx: 4, stepType: 132, metadata: mkMeta('e1', c2), payload: mk132('e1', c2, 'r2') },
    { idx: 5, stepType: 15, metadata: mkMeta('e1'), payload: mk15('e1', { response: 'cannot clear' }) },
  ])
  assert.deepEqual(
    verifyToolBatchWindow(home, sid, {
      fromStepIdx: 0,
      toStepIdx: 5,
      segments: [
        { sentBlocks: [], expectedCalls: [exp(c1, 'r1')] },
        { sentBlocks: [{ type: 'text', text: 'steer' }], expectedCalls: [exp(c2, 'r2')] },
      ],
    }),
    { status: 'mismatch', reason: 'unrecovered_step_error' },
  )

  // 5. Negative controls:
  // 5a. Extra trailing GENERIC row after final segment -> mismatch (no TypeError / sqlite_error).
  resetSteps([
    { idx: 0, stepType: 15, metadata: mkMeta('e1'), payload: mk15('e1', { toolCalls: [c1, c2] }) },
    { idx: 1, stepType: 132, metadata: mkMeta('e1', c1), payload: mk132('e1', c1, 'r1') },
    { idx: 2, stepType: 132, metadata: mkMeta('e1', c2), payload: mk132('e1', c2, 'r2') },
  ])
  assert.deepEqual(
    verifyToolBatchWindow(home, sid, {
      fromStepIdx: 0,
      toStepIdx: 2,
      segments: [{ sentBlocks: [], expectedCalls: [exp(c1, 'r1')] }],
    }),
    { status: 'mismatch', reason: 'missing_or_mismatched_tool_step' },
  )

  // 5b. Pre-created sibling RUNNING row after final matched segment -> recoverable incomplete_tool_step.
  resetSteps([
    { idx: 0, stepType: 15, metadata: mkMeta('e1'), payload: mk15('e1', { toolCalls: [c1, c2] }) },
    { idx: 1, stepType: 132, metadata: mkMeta('e1', c1), payload: mk132('e1', c1, 'r1') },
    { idx: 2, stepType: 132, status: 8, metadata: mkMeta('e1', c2), payload: makeGenericToolCallOnly(c2.id, c2.name) },
  ])
  assert.deepEqual(
    verifyToolBatchWindow(home, sid, {
      fromStepIdx: 0,
      toStepIdx: 2,
      segments: [{ sentBlocks: [], expectedCalls: [exp(c1, 'r1')] }],
    }),
    { status: 'mismatch', reason: 'incomplete_tool_step' },
  )

  // 5c. Open PLANNER_RESPONSE with 0 executed tools -> mismatch (never in_progress).
  resetSteps([
    { idx: 0, stepType: 15, metadata: mkMeta('e1'), payload: mk15('e1', { toolCalls: [c1] }) },
    { idx: 1, stepType: 132, metadata: mkMeta('e1', c1), payload: mk132('e1', c1, 'r1') },
    { idx: 2, stepType: 15, metadata: mkMeta('e1'), payload: mk15('e1', { toolCalls: [c2, c3] }) },
  ])
  assert.deepEqual(
    verifyToolBatchWindow(home, sid, {
      fromStepIdx: 0,
      toStepIdx: 2,
      segments: [{ sentBlocks: [], expectedCalls: [exp(c1, 'r1')] }],
    }),
    { status: 'mismatch', reason: 'missing_or_mismatched_tool_step' },
  )

  // 5d. Malformed open PLANNER_RESPONSE (missing id/name, duplicate id, bad argumentsJson) -> mismatch (never in_progress).
  for (const badCalls of [
    [c1, { name: 'grep', argumentsJson: '{}' }],
    [c1, { id: 'call_2', argumentsJson: '{}' }],
    [c1, { id: c1.id, name: 'grep', argumentsJson: '{}' }],
    [c1, { id: 'call_2', name: 'grep', argumentsJson: '{not-json' }],
  ]) {
    resetSteps([
      { idx: 0, stepType: 15, metadata: mkMeta('e1'), payload: mk15('e1', { toolCalls: badCalls }) },
      { idx: 1, stepType: 132, metadata: mkMeta('e1', c1), payload: mk132('e1', c1, 'r1') },
    ])
    assert.deepEqual(
      verifyToolBatchWindow(home, sid, {
        fromStepIdx: 0,
        toStepIdx: 1,
        segments: [{ sentBlocks: [], expectedCalls: [exp(c1, 'r1')] }],
      }),
      { status: 'mismatch', reason: 'missing_or_mismatched_tool_step' },
    )
  }

  // 5e. Trailing plain PLANNER_RESPONSE while pendingPlannerCalls is still open -> mismatch.
  resetSteps([
    { idx: 0, stepType: 15, metadata: mkMeta('e1'), payload: mk15('e1', { toolCalls: [c1, c2] }) },
    { idx: 1, stepType: 132, metadata: mkMeta('e1', c1), payload: mk132('e1', c1, 'r1') },
    { idx: 2, stepType: 15, metadata: mkMeta('e1'), payload: mk15('e1', { response: 'premature' }) },
  ])
  assert.deepEqual(
    verifyToolBatchWindow(home, sid, {
      fromStepIdx: 0,
      toStepIdx: 2,
      segments: [{ sentBlocks: [], expectedCalls: [exp(c1, 'r1')] }],
    }),
    { status: 'mismatch', reason: 'missing_or_mismatched_tool_step' },
  )
  db.close()
})

test('verifyControlledTurnEvidence with toolSegments: split tools, trailing steer + max_tokens continuation, error fence, unexpected step types, and unclosed planner fail-closed', (t) => {
  const home = makeTempHome(t)
  const sid = 'ctrl-toolsegs'
  const { db } = openSessionDb(home, sid, { t })
  const { mkMeta, mk14, mk15, mk132, resetSteps, exp } = makeToolWindowFixture(db)

  const c1 = { id: 'ct_1', name: 'read', argumentsJson: '{"path":"a.ts"}' }
  const c2 = { id: 'ct_2', name: 'grep', argumentsJson: '{"q":"bar"}' }
  const c3 = { id: 'ct_3', name: 'bash', argumentsJson: '{"cmd":"pwd"}' }

  // 1. Split 3-call PLANNER_RESPONSE + trailing answer.
  resetSteps([
    { idx: 0, stepType: 14, metadata: mkMeta('e1'), payload: mk14('e1', 'do 3 tools') },
    { idx: 1, stepType: 15, metadata: mkMeta('e1'), payload: mk15('e1', { toolCalls: [c1, c2, c3] }) },
    { idx: 2, stepType: 132, metadata: mkMeta('e1', c1), payload: mk132('e1', c1, 'r1') },
    { idx: 3, stepType: 132, metadata: mkMeta('e1', c2), payload: mk132('e1', c2, 'r2') },
    { idx: 4, stepType: 132, metadata: mkMeta('e1', c3), payload: mk132('e1', c3, 'r3') },
    { idx: 5, stepType: 15, metadata: mkMeta('e1'), payload: mk15('e1', { response: 'final answer' }) },
  ])
  assert.deepEqual(
    verifyControlledTurnEvidence(home, sid, {
      afterStepIdx: -1,
      endStepIdx: 5,
      toolSegments: [
        { sentBlocks: [{ type: 'text', text: 'do 3 tools' }], expectedCalls: [exp(c1, 'r1')] },
        { sentBlocks: [], expectedCalls: [exp(c2, 'r2')] },
        { sentBlocks: [], expectedCalls: [exp(c3, 'r3')] },
      ],
      expectInput: false,
      continuations: 0,
      expectedAnswerText: 'final answer',
    }),
    { ok: true, answerStepIdx: 5, inputStepIdx: 0 },
  )

  // 2. Split tools + trailing steerBlocks + max_tokens continuation (continuations = 1).
  resetSteps([
    { idx: 0, stepType: 14, metadata: mkMeta('e1'), payload: mk14('e1', 'start') },
    { idx: 1, stepType: 15, metadata: mkMeta('e1'), payload: mk15('e1', { toolCalls: [c1, c2] }) },
    { idx: 2, stepType: 132, metadata: mkMeta('e1', c1), payload: mk132('e1', c1, 'r1') },
    { idx: 3, stepType: 132, metadata: mkMeta('e1', c2), payload: mk132('e1', c2, 'r2') },
    { idx: 4, stepType: 14, metadata: mkMeta('e1'), payload: mk14('e1', 'steer final') },
    { idx: 5, stepType: 15, metadata: mkMeta('e1'), payload: mk15('e1', { response: 'chunk1 ', stopReason: 3 }) },
    { idx: 6, stepType: 14, metadata: mkMeta('e2'), payload: mk14('e2', 'CONTINUE') },
    { idx: 7, stepType: 15, metadata: mkMeta('e2'), payload: mk15('e2', { response: 'chunk2', stopReason: 2 }) },
  ])
  assert.deepEqual(
    verifyControlledTurnEvidence(home, sid, {
      afterStepIdx: -1,
      endStepIdx: 7,
      toolSegments: [
        { sentBlocks: [{ type: 'text', text: 'start' }], expectedCalls: [exp(c1, 'r1')] },
        { sentBlocks: [], expectedCalls: [exp(c2, 'r2')] },
      ],
      expectInput: true,
      expectedInputText: 'steer final',
      continuePromptText: 'CONTINUE',
      continuations: 1,
      expectedAnswerText: 'chunk1 chunk2',
    }),
    { ok: true, answerStepIdx: 7, inputStepIdx: 0 },
  )

  // 3. Unclosed pendingPlannerCalls at end of turn fails closed (both with trailing plain 15 and at EOF).
  resetSteps([
    { idx: 0, stepType: 15, metadata: mkMeta('e1'), payload: mk15('e1', { toolCalls: [c1, c2] }) },
    { idx: 1, stepType: 132, metadata: mkMeta('e1', c1), payload: mk132('e1', c1, 'r1') },
    { idx: 2, stepType: 15, metadata: mkMeta('e1'), payload: mk15('e1', { response: 'ans' }) },
  ])
  assert.deepEqual(
    verifyControlledTurnEvidence(home, sid, {
      afterStepIdx: -1,
      endStepIdx: 2,
      toolSegments: [{ sentBlocks: [], expectedCalls: [exp(c1, 'r1')] }],
      expectInput: false,
      continuations: 0,
      expectedAnswerText: 'ans',
    }),
    { ok: false, reason: 'missing_or_mismatched_tool_step' },
  )
  assert.deepEqual(
    verifyControlledTurnEvidence(home, sid, {
      afterStepIdx: -1,
      endStepIdx: 1,
      toolSegments: [{ sentBlocks: [], expectedCalls: [exp(c1, 'r1')] }],
      expectInput: false,
      continuations: 0,
      expectedAnswerText: '',
    }),
    { ok: false, reason: 'missing_or_mismatched_tool_step' },
  )

  // 4. sawInputAfter fence across toolSegments -> trailing steer -> trailing planner, plus ERROR_MESSAGE before required USER_INPUT.
  const err503 = makeErrorDetailsPayload({ fullError: 'UNAVAILABLE (code 503): down' })
  resetSteps([
    { idx: 0, stepType: 15, metadata: mkMeta('e1'), payload: mk15('e1', { toolCalls: [c1] }) },
    { idx: 1, stepType: 17, status: 7, metadata: mkMeta('e1'), errorDetails: err503, payload: makeErrorMessagePayload(err503) },
    { idx: 2, stepType: 132, metadata: mkMeta('e1', c1), payload: mk132('e1', c1, 'r1') },
    { idx: 3, stepType: 14, metadata: mkMeta('e1'), payload: mk14('e1', 'steer') },
    { idx: 4, stepType: 15, metadata: mkMeta('e1'), payload: mk15('e1', { response: 'ans' }) },
  ])
  assert.deepEqual(
    verifyControlledTurnEvidence(home, sid, {
      afterStepIdx: -1,
      endStepIdx: 4,
      toolSegments: [{ sentBlocks: [], expectedCalls: [exp(c1, 'r1')] }],
      expectInput: true,
      expectedInputText: 'steer',
      continuations: 0,
      expectedAnswerText: 'ans',
    }),
    { ok: false, reason: 'unrecovered_step_error' },
  )
  resetSteps([
    { idx: 0, stepType: 17, status: 7, metadata: mkMeta('e1'), errorDetails: err503, payload: makeErrorMessagePayload(err503) },
    { idx: 1, stepType: 14, metadata: mkMeta('e1'), payload: mk14('e1', 'prompt') },
    { idx: 2, stepType: 15, metadata: mkMeta('e1'), payload: mk15('e1', { toolCalls: [c1] }) },
    { idx: 3, stepType: 132, metadata: mkMeta('e1', c1), payload: mk132('e1', c1, 'r1') },
    { idx: 4, stepType: 15, metadata: mkMeta('e1'), payload: mk15('e1', { response: 'ans' }) },
  ])
  assert.deepEqual(
    verifyControlledTurnEvidence(home, sid, {
      afterStepIdx: -1,
      endStepIdx: 4,
      toolSegments: [{ sentBlocks: [{ type: 'text', text: 'prompt' }], expectedCalls: [exp(c1, 'r1')] }],
      expectInput: false,
      continuations: 0,
      expectedAnswerText: 'ans',
    }),
    { ok: false, reason: 'reordered_or_extra_step' },
  )

  // 5. Unexpected step types (23, 101, 999) inside toolSegments fail closed with unexpected_step_type.
  for (const [stepType, payload] of [
    [23, Buffer.from('cp')],
    [101, makeStepOuter(101, 3, 114, pbStringField(1, 'injected'))],
    [999, Buffer.from('unknown')],
  ]) {
    resetSteps([
      { idx: 0, stepType: 15, metadata: mkMeta('e1'), payload: mk15('e1', { toolCalls: [c1] }) },
      { idx: 1, stepType, metadata: mkMeta('e1'), payload },
      { idx: 2, stepType: 132, metadata: mkMeta('e1', c1), payload: mk132('e1', c1, 'r1') },
      { idx: 3, stepType: 15, metadata: mkMeta('e1'), payload: mk15('e1', { response: 'ans' }) },
    ])
    assert.deepEqual(
      verifyControlledTurnEvidence(home, sid, {
        afterStepIdx: -1,
        endStepIdx: 3,
        toolSegments: [{ sentBlocks: [], expectedCalls: [exp(c1, 'r1')] }],
        expectInput: false,
        continuations: 0,
        expectedAnswerText: 'ans',
      }),
      { ok: false, reason: 'unexpected_step_type' },
      `stepType=${stepType} inside toolSegments must fail closed`,
    )
  }
  db.close()
})

test('unrecoveredError overwrite fence: preserves sawInputAfter and cross-execution errors across verifyToolBatchWindow, verifyControlledTurnEvidence, and verifyDurableTurnProof', (t) => {
  const home = makeTempHome(t)
  const sid = 'err-overwrite-fence'
  const { db } = openSessionDb(home, sid, { t })
  const { mkMeta, mk14, mk15, mk132, resetSteps, exp } = makeToolWindowFixture(db)
  const err503 = makeErrorDetailsPayload({ fullError: 'UNAVAILABLE (code 503): down' })
  const c1 = { id: 'ov_1', name: 'read', argumentsJson: '{"path":"a.ts"}' }
  const c2 = { id: 'ov_2', name: 'grep', argumentsJson: '{"q":"x"}' }

  // Counterexample A1 & A2 (verifyToolBatchWindow): ERROR(e1) -> USER_INPUT(steer, e1) -> second ERROR(e1) or error PLANNER(e1) MUST NOT reset sawInputAfter.
  for (const secondErrRow of [
    { idx: 4, stepType: 17, status: 7, metadata: mkMeta('e1'), errorDetails: err503, payload: makeErrorMessagePayload(err503) },
    { idx: 4, stepType: 15, status: 7, metadata: mkMeta('e1'), errorDetails: err503, payload: mk15('e1', { response: 'err' }) },
  ]) {
    resetSteps([
      { idx: 0, stepType: 15, metadata: mkMeta('e1'), payload: mk15('e1', { toolCalls: [c1, c2] }) },
      { idx: 1, stepType: 17, status: 7, metadata: mkMeta('e1'), errorDetails: err503, payload: makeErrorMessagePayload(err503) },
      { idx: 2, stepType: 132, metadata: mkMeta('e1', c1), payload: mk132('e1', c1, 'r1') },
      { idx: 3, stepType: 14, metadata: mkMeta('e1'), payload: mk14('e1', 'steer') },
      secondErrRow,
      { idx: 5, stepType: 132, metadata: mkMeta('e1', c2), payload: mk132('e1', c2, 'r2') },
      { idx: 6, stepType: 15, metadata: mkMeta('e1'), payload: mk15('e1', { response: 'cannot clear' }) },
    ])
    assert.deepEqual(
      verifyToolBatchWindow(home, sid, {
        fromStepIdx: 0,
        toStepIdx: 6,
        segments: [
          { sentBlocks: [], expectedCalls: [exp(c1, 'r1')] },
          { sentBlocks: [{ type: 'text', text: 'steer' }], expectedCalls: [exp(c2, 'r2')] },
        ],
      }),
      { status: 'mismatch', reason: 'unrecovered_step_error' },
    )
  }

  // Counterexample B (verifyToolBatchWindow): ERROR(e0) -> ERROR(e1) / error PLANNER(e1) -> PLANNER(e1) MUST NOT launder unrecovered e0.
  for (const secondErrRow of [
    { idx: 2, stepType: 17, status: 7, metadata: mkMeta('e1'), errorDetails: err503, payload: makeErrorMessagePayload(err503) },
    { idx: 2, stepType: 15, status: 7, metadata: mkMeta('e1'), errorDetails: err503, payload: mk15('e1', { response: 'err' }) },
  ]) {
    resetSteps([
      { idx: 0, stepType: 15, metadata: mkMeta('e0'), payload: mk15('e0', { toolCalls: [c1] }) },
      { idx: 1, stepType: 17, status: 7, metadata: mkMeta('e0'), errorDetails: err503, payload: makeErrorMessagePayload(err503) },
      secondErrRow,
      { idx: 3, stepType: 132, metadata: mkMeta('e0', c1), payload: mk132('e0', c1, 'r1') },
      { idx: 4, stepType: 15, metadata: mkMeta('e1'), payload: mk15('e1', { response: 'cannot launder e0' }) },
    ])
    assert.deepEqual(
      verifyToolBatchWindow(home, sid, {
        fromStepIdx: 0,
        toStepIdx: 4,
        segments: [{ sentBlocks: [], expectedCalls: [exp(c1, 'r1')] }],
      }),
      { status: 'mismatch', reason: 'unrecovered_step_error' },
    )
  }

  // Positive control (verifyToolBatchWindow): consecutive same-execution ERROR(e1) -> ERROR(e1) without USER_INPUT still recovers on PLANNER(e1).
  resetSteps([
    { idx: 0, stepType: 15, metadata: mkMeta('e1'), payload: mk15('e1', { toolCalls: [c1] }) },
    { idx: 1, stepType: 17, status: 7, metadata: mkMeta('e1'), errorDetails: err503, payload: makeErrorMessagePayload(err503) },
    { idx: 2, stepType: 17, status: 7, metadata: mkMeta('e1'), errorDetails: err503, payload: makeErrorMessagePayload(err503) },
    { idx: 3, stepType: 132, metadata: mkMeta('e1', c1), payload: mk132('e1', c1, 'r1') },
    { idx: 4, stepType: 15, metadata: mkMeta('e1'), payload: mk15('e1', { response: 'recovered' }) },
  ])
  assert.equal(
    verifyToolBatchWindow(home, sid, {
      fromStepIdx: 0,
      toStepIdx: 4,
      segments: [{ sentBlocks: [], expectedCalls: [exp(c1, 'r1')] }],
    }).status,
    'proven',
  )

  // Counterexample A (verifyControlledTurnEvidence): ERROR(e1) -> c1 -> USER_INPUT(steer, e1) -> trailing ERROR(e1) -> PLANNER(e1) stays unrecovered.
  resetSteps([
    { idx: 0, stepType: 15, metadata: mkMeta('e1'), payload: mk15('e1', { toolCalls: [c1] }) },
    { idx: 1, stepType: 17, status: 7, metadata: mkMeta('e1'), errorDetails: err503, payload: makeErrorMessagePayload(err503) },
    { idx: 2, stepType: 132, metadata: mkMeta('e1', c1), payload: mk132('e1', c1, 'r1') },
    { idx: 3, stepType: 14, metadata: mkMeta('e1'), payload: mk14('e1', 'steer') },
    { idx: 4, stepType: 17, status: 7, metadata: mkMeta('e1'), errorDetails: err503, payload: makeErrorMessagePayload(err503) },
    { idx: 5, stepType: 15, metadata: mkMeta('e1'), payload: mk15('e1', { response: 'ans' }) },
  ])
  assert.deepEqual(
    verifyControlledTurnEvidence(home, sid, {
      afterStepIdx: -1,
      endStepIdx: 5,
      toolSegments: [{ sentBlocks: [], expectedCalls: [exp(c1, 'r1')] }],
      expectInput: true,
      expectedInputText: 'steer',
      continuations: 0,
      expectedAnswerText: 'ans',
    }),
    { ok: false, reason: 'unrecovered_step_error' },
  )

  // Counterexample B (verifyControlledTurnEvidence & verifyDurableTurnProof): ERROR(e0) -> ERROR(e1) -> PLANNER(e1) stays unrecovered.
  resetSteps([
    { idx: 0, stepType: 14, metadata: mkMeta('e0'), payload: mk14('e0', 'hello') },
    { idx: 1, stepType: 17, status: 7, metadata: mkMeta('e0'), errorDetails: err503, payload: makeErrorMessagePayload(err503) },
    { idx: 2, stepType: 17, status: 7, metadata: mkMeta('e1'), errorDetails: err503, payload: makeErrorMessagePayload(err503) },
    { idx: 3, stepType: 15, metadata: mkMeta('e1'), payload: mk15('e1', { response: 'ans' }) },
  ])
  assert.deepEqual(
    verifyControlledTurnEvidence(home, sid, {
      afterStepIdx: -1,
      endStepIdx: 3,
      expectInput: true,
      expectedInputText: 'hello',
      continuations: 0,
      expectedAnswerText: 'ans',
    }),
    { ok: false, reason: 'unrecovered_step_error' },
  )
  assert.deepEqual(
    verifyDurableTurnProof(home, sid, {
      afterStepIdx: -1,
      endStepIdx: 3,
      expectedInputTexts: ['hello'],
      expectedAnswerText: 'ans',
    }),
    { ok: false, reason: 'unrecovered_step_error' },
  )
  db.close()
})

test('readSessionTurnData preserves post-input and cross-execution error fences across chained errors', (t) => {
  const home = makeTempHome(t)
  const sid = 'turn-data-error-fence'
  const { db } = openSessionDb(home, sid, { t })
  const { mkMeta, mk14, mk15, resetSteps } = makeToolWindowFixture(db)
  const err503 = makeErrorDetailsPayload({ fullError: 'UNAVAILABLE (code 503): down' })
  const mk17 = (execId, details = err503) =>
    Buffer.concat([
      pbVarintField(1, 17),
      pbVarintField(4, 7),
      pbBytesField(5, mkMeta(execId)),
      pbBytesField(24, makeErrorMessagePayload(details)),
    ])
  const mk15Err = (execId, { stopReason = 2, details } = {}) =>
    Buffer.concat([
      pbVarintField(1, 15),
      pbVarintField(4, 7),
      pbBytesField(5, mkMeta(execId)),
      pbBytesField(20, makePlannerPayload('', stopReason)),
      ...(details ? [pbBytesField(31, details)] : []),
    ])
  const read = () =>
    readSessionTurnData(home, sid, {
      metaFloorIdx: null,
      lastStepIdx: -1,
      checkStepsError: true,
    })

  // (a) 17(e1) -> 14(input) -> 17(e1) -> 15(DONE, e1) stays error.
  resetSteps([
    { idx: 0, stepType: 17, status: 7, metadata: mkMeta('e1'), errorDetails: err503, payload: mk17('e1') },
    { idx: 1, stepType: 14, status: 3, metadata: mkMeta('e1'), payload: mk14('e1', 'follow up') },
    { idx: 2, stepType: 17, status: 7, metadata: mkMeta('e1'), errorDetails: err503, payload: mk17('e1') },
    { idx: 3, stepType: 15, status: 3, metadata: mkMeta('e1'), payload: mk15('e1', { response: 'cannot clear' }) },
  ])
  assert.equal(read()?.segmentState, 'error')

  // (b) 17(e1) -> 14(input) -> 15(error_details="503", e1) -> 15(DONE, e1) stays error.
  resetSteps([
    { idx: 0, stepType: 17, status: 7, metadata: mkMeta('e1'), errorDetails: err503, payload: mk17('e1') },
    { idx: 1, stepType: 14, status: 3, metadata: mkMeta('e1'), payload: mk14('e1', 'follow up') },
    { idx: 2, stepType: 15, status: 7, metadata: mkMeta('e1'), errorDetails: err503, payload: mk15Err('e1', { details: err503 }) },
    { idx: 3, stepType: 15, status: 3, metadata: mkMeta('e1'), payload: mk15('e1', { response: 'cannot clear' }) },
  ])
  assert.equal(read()?.segmentState, 'error')

  // (b2) In-place update branch: 17(e1) -> 14(input) -> 15(ERROR, MALFORMED_FUNCTION_CALL, empty error_details, e1) -> 15(DONE, e1) stays error.
  resetSteps([
    { idx: 0, stepType: 17, status: 7, metadata: mkMeta('e1'), errorDetails: err503, payload: mk17('e1') },
    { idx: 1, stepType: 14, status: 3, metadata: mkMeta('e1'), payload: mk14('e1', 'follow up') },
    { idx: 2, stepType: 15, status: 7, metadata: mkMeta('e1'), payload: mk15Err('e1', { stopReason: 14 }) },
    { idx: 3, stepType: 15, status: 3, metadata: mkMeta('e1'), payload: mk15('e1', { response: 'cannot clear' }) },
  ])
  assert.equal(read()?.segmentState, 'error')

  // (c) 17(e0) -> 17(e1) -> 15(DONE, e1) stays error.
  resetSteps([
    { idx: 0, stepType: 17, status: 7, metadata: mkMeta('e0'), errorDetails: err503, payload: mk17('e0') },
    { idx: 1, stepType: 17, status: 7, metadata: mkMeta('e1'), errorDetails: err503, payload: mk17('e1') },
    { idx: 2, stepType: 15, status: 3, metadata: mkMeta('e1'), payload: mk15('e1', { response: 'cannot launder e0' }) },
  ])
  assert.equal(read()?.segmentState, 'error')

  // (d) 17(e0) -> 15(error_details="503", e1) -> 15(DONE, e1) stays error.
  resetSteps([
    { idx: 0, stepType: 17, status: 7, metadata: mkMeta('e0'), errorDetails: err503, payload: mk17('e0') },
    { idx: 1, stepType: 15, status: 7, metadata: mkMeta('e1'), errorDetails: err503, payload: mk15Err('e1', { details: err503 }) },
    { idx: 2, stepType: 15, status: 3, metadata: mkMeta('e1'), payload: mk15('e1', { response: 'cannot launder e0' }) },
  ])
  assert.equal(read()?.segmentState, 'error')

  // (e) Positive control: 17(e1) -> 17(e1) -> 15(DONE, e1) without intervening input still recovers cleanly.
  resetSteps([
    { idx: 0, stepType: 17, status: 7, metadata: mkMeta('e1'), errorDetails: err503, payload: mk17('e1') },
    { idx: 1, stepType: 17, status: 7, metadata: mkMeta('e1'), errorDetails: err503, payload: mk17('e1') },
    { idx: 2, stepType: 15, status: 3, metadata: mkMeta('e1'), payload: mk15('e1', { response: 'recovered' }) },
  ])
  const recovered = read()
  assert.equal(recovered?.segmentState, 'complete')
  assert.equal(recovered?.hiddenError, undefined)
  db.close()
})

test('decodeGenaiStruct preserves __proto__ tool argument keys without matching empty {}', (t) => {
  const home = makeTempHome(t)
  const sid = 'genai-proto-key'
  const { db } = openSessionDb(home, sid, { t })
  const protoStruct = pbBytesField(
    1,
    Buffer.concat([
      pbStringField(1, '__proto__'),
      pbBytesField(2, pbBytesField(5, encodeGenaiStruct({ a: 1 }))),
    ]),
  )
  const callBuf = pbBytesField(
    3,
    Buffer.concat([
      pbStringField(1, 'proto-c1'),
      pbBytesField(
        6,
        Buffer.concat([
          pbStringField(1, 'read'),
          pbStringField(2, 'host'),
          pbBytesField(3, protoStruct),
        ]),
      ),
    ]),
  )
  const resultBuf = pbBytesField(
    2,
    pbBytesField(
      9,
      Buffer.concat([
        pbStringField(1, 'proto-c1'),
        pbBytesField(
          7,
          Buffer.concat([
            pbStringField(1, 'read'),
            pbStringField(2, 'host'),
            pbBytesField(7, pbStringField(3, 'ok')),
          ]),
        ),
      ]),
    ),
  )
  db.prepare('INSERT INTO steps (idx, step_type, status, step_payload) VALUES (0, 132, 3, ?)').run(
    Buffer.concat([resultBuf, callBuf]),
  )

  assert.equal(
    verifyToolBatchWindow(home, sid, {
      fromStepIdx: 0,
      toStepIdx: 0,
      segments: [
        {
          sentBlocks: [],
          expectedCalls: [
            { name: 'read', argumentsJson: '{"__proto__":{"a":1}}', expectedResultText: 'ok' },
          ],
        },
      ],
    }).status,
    'proven',
  )
  assert.deepEqual(
    verifyToolBatchWindow(home, sid, {
      fromStepIdx: 0,
      toStepIdx: 0,
      segments: [
        {
          sentBlocks: [],
          expectedCalls: [{ name: 'read', argumentsJson: '{}', expectedResultText: 'ok' }],
        },
      ],
    }),
    { status: 'mismatch', reason: 'missing_or_mismatched_tool_step' },
  )
  assert.equal(({}).a, undefined)
  db.close()
})
