import assert from 'node:assert/strict'
import { test } from 'node:test'
import {
  mkdirSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  symlinkSync,
  truncateSync,
  writeFileSync,
} from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import {
  buildSessionProjection,
  convertToLlm,
  SessionManager,
} from '@earendil-works/pi-coding-agent'
import { checkpointDedupKey, inspectCommittedBranch } from '../src/branch.ts'
import {
  computeBranchPayloadDigest,
  computeCheckpointProjectionDigest,
  messagePrefixKey,
  splitSystem,
} from '../src/history.ts'
import { requestMessages } from '../src/pi-stream.ts'
import { parseSessionCheckpoint } from '../src/runtime.ts'
import { digest } from '../src/util.ts'

const provider = 'antigravity-acp'

function makeUser(text, timestamp = 1) {
  return { role: 'user', content: [{ type: 'text', text }], timestamp }
}

function makeAssistant(
  content,
  { stopReason = 'stop', msgProvider = provider, timestamp = 2 } = {},
) {
  return {
    role: 'assistant',
    api: 'antigravity-acp',
    provider: msgProvider,
    model: 'gemini-4-argon',
    stopReason,
    content,
    usage: {
      input: 1,
      output: 1,
      cacheRead: 0,
      cacheWrite: 0,
      totalTokens: 2,
      cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
    },
    timestamp,
  }
}

function makeToolResult(toolCallId, toolName, content, isError = false, timestamp = 3) {
  return {
    role: 'toolResult',
    toolCallId,
    toolName,
    content,
    isError,
    timestamp,
  }
}

function buildValidCp(sm, anchorId, acpSessionId, lastStepIdx, opts = {}) {
  const branch = sm.getBranch()
  const proj = buildSessionProjection(branch, anchorId)
  const confirmedOwnIndices = new Set()
  const reqMessages = []
  let seenNonSystem = false
  for (const entry of proj.entries) {
    if (entry.messages.length === 0) continue
    const converted = requestMessages(convertToLlm(entry.messages))
    const src = entry.sourceEntry
    const isConfirmed =
      src.type === 'message' &&
      src.message?.role === 'assistant' &&
      src.message?.provider === provider &&
      (src.message?.stopReason === 'stop' || src.message?.stopReason === 'toolUse')
    for (const m of converted) {
      if (!seenNonSystem && m.role === 'system') continue
      seenNonSystem = true
      if (isConfirmed) confirmedOwnIndices.add(reqMessages.length)
      reqMessages.push(m)
    }
  }
  const prefix = reqMessages.slice(0, -1)
  const anchor = reqMessages[reqMessages.length - 1]
  const knownIds = prefix.map((m, i) =>
    messagePrefixKey(m, i, provider, confirmedOwnIndices.has(i)),
  )
  const knownTools = opts.knownTools ?? { read: 'digest-read' }
  const toolsDigest = opts.toolsDigest ?? digest([])
  const systemHash = opts.systemHash ?? 'sys-hash-1'
  const branchPayloadDigest = computeBranchPayloadDigest(
    prefix,
    anchor,
    provider,
    confirmedOwnIndices,
  )
  const projectionDigest = computeCheckpointProjectionDigest({
    systemHash,
    branchPayloadDigest,
    toolsDigest,
    knownTools,
    anchorEntryId: anchorId,
  })
  return {
    version: 1,
    acpSessionId,
    lastStepIdx,
    lastGenMetaIdx: opts.lastGenMetaIdx ?? 1,
    lastExecMetaIdx: opts.lastExecMetaIdx ?? 0,
    systemHash,
    knownIds,
    issuedIds: opts.issuedIds ?? [],
    toolsDigest,
    knownTools,
    hasHistory: false,
    ...(opts.legacy
      ? {}
      : {
          anchorEntryId: anchorId,
          projectionDigest,
          trajectoryDigest: opts.trajectoryDigest ?? `sha256:v1:${'0'.repeat(64)}`,
        }),
  }
}

test('parseSessionCheckpoint enforces v0.3 digest/anchor invariants without downgrading tampered checkpoints', () => {
  const validHex = 'a'.repeat(64)
  const validDigest = `sha256:v1:${validHex}`
  const base = {
    version: 1,
    acpSessionId: 'acp-1',
    lastStepIdx: 2,
    lastGenMetaIdx: 1,
    lastExecMetaIdx: 0,
    systemHash: 'sys-1',
    knownIds: ['u1'],
    issuedIds: [],
    toolsDigest: 'tools-1',
    knownTools: { bash: 'h1' },
    hasHistory: false,
    anchorEntryId: 'a1',
    projectionDigest: validDigest,
    trajectoryDigest: validDigest,
  }

  assert.ok(parseSessionCheckpoint(base))
  assert.ok(
    parseSessionCheckpoint({
      ...base,
      anchorEntryId: undefined,
      projectionDigest: undefined,
      trajectoryDigest: undefined,
    }),
    'legacy v1 without new proof fields stays accepted',
  )

  // Any malformed, partial, or version-mismatched proof field is rejected strictly.
  assert.equal(parseSessionCheckpoint({ ...base, anchorEntryId: '' }), undefined)
  assert.equal(
    parseSessionCheckpoint({ ...base, anchorEntryId: undefined }),
    undefined,
  )
  assert.equal(
    parseSessionCheckpoint({ ...base, knownTools: undefined }),
    undefined,
  )
  assert.equal(
    parseSessionCheckpoint({ ...base, projectionDigest: `sha256:v2:${validHex}` }),
    undefined,
  )
  assert.equal(
    parseSessionCheckpoint({ ...base, trajectoryDigest: 'bad-digest' }),
    undefined,
  )
  assert.equal(
    parseSessionCheckpoint({ ...base, trajectoryDigest: undefined }),
    undefined,
  )
  assert.equal(
    parseSessionCheckpoint({ ...base, projectionDigest: undefined }),
    undefined,
  )
})

test('canonical projectionDigest preserves duplicate counts/order, ignores own reasoning, and rejects knownTools or content tamper', () => {
  const u1 = { id: 'id-u1', role: 'user', content: [{ type: 'text', text: 'repeat' }] }
  const a1 = {
    id: 'id-a1',
    role: 'assistant',
    source: { kind: 'model', provider },
    content: [
      { type: 'reasoning', text: 'first thought' },
      { type: 'text', text: 'first format' },
    ],
  }
  const a1Reordered = {
    id: 'different-id',
    role: 'assistant',
    source: { kind: 'model', provider },
    content: [
      { type: 'text', text: 'reformatted display' },
      { type: 'reasoning', text: 'reordered thought' },
    ],
  }
  const u2 = { id: 'id-u2', role: 'user', content: [{ type: 'text', text: 'repeat' }] }
  const anchor = {
    role: 'assistant',
    source: { kind: 'model', provider },
    content: [{ type: 'text', text: 'final' }],
  }

  const confirmed = new Set([1])
  const dTwice = computeBranchPayloadDigest([u1, a1, u2], anchor, provider, confirmed)
  const dReordered = computeBranchPayloadDigest([u1, a1Reordered, u2], anchor, provider, confirmed)
  assert.equal(dTwice, dReordered)

  // Unconfirmed (e.g. failed/partial) own-provider assistant must preserve its content and not collapse by provider.
  const dUnconfirmed1 = computeBranchPayloadDigest([u1, a1, u2], anchor, provider)
  const dUnconfirmed2 = computeBranchPayloadDigest([u1, a1Reordered, u2], anchor, provider)
  assert.notEqual(dUnconfirmed1, dUnconfirmed2)

  // Dropping duplicate user message changes digest.
  const dOnce = computeBranchPayloadDigest([u1, a1], anchor, provider, confirmed)
  assert.notEqual(dTwice, dOnce)

  // Changing image or tool error bit changes digest.
  const uImg1 = {
    role: 'user',
    content: [{ type: 'image', mimeType: 'image/png', data: 'AQID' }],
  }
  const uImg2 = {
    role: 'user',
    content: [{ type: 'image', mimeType: 'image/png', data: 'AQIE' }],
  }
  assert.notEqual(
    computeBranchPayloadDigest([uImg1], anchor, provider),
    computeBranchPayloadDigest([uImg2], anchor, provider),
  )

  const p1 = computeCheckpointProjectionDigest({
    systemHash: 'sys-1',
    branchPayloadDigest: dTwice,
    toolsDigest: 'tools-1',
    knownTools: { a: '1', b: '2' },
    anchorEntryId: 'anc-1',
  })
  const pMutatedTools = computeCheckpointProjectionDigest({
    systemHash: 'sys-1',
    branchPayloadDigest: dTwice,
    toolsDigest: 'tools-1',
    knownTools: { a: '1', b: '3' },
    anchorEntryId: 'anc-1',
  })
  assert.notEqual(p1, pMutatedTools)
})

test('inspectCommittedBranch keeps multiple cursors for same acpSessionId, deduplicates, and rejects tampered knownTools/anchor/pairing', (t) => {
  const dir = mkdtempSync(join(tmpdir(), 'pi-branch-multi-'))
  t.after(() => rmSync(dir, { recursive: true, force: true }))
  const sm = SessionManager.create(dir, dir)

  sm.appendMessage(makeUser('turn 1'))
  const a1Id = sm.appendMessage(
    makeAssistant([
      { type: 'toolCall', id: 'tc-1', name: 'read', arguments: { path: 'a.txt' } },
    ], { stopReason: 'toolUse' }),
  )
  sm.appendMessage(
    makeToolResult('tc-1', 'read', [{ type: 'text', text: 'file-a' }], false),
  )
  const a1DoneId = sm.appendMessage(makeAssistant([{ type: 'text', text: 'done 1' }]))
  const cp1 = buildValidCp(sm, a1DoneId, 'acp-shared', 3, {
    issuedIds: ['tc-1'],
  })
  sm.appendCustomEntry('pi-agy-checkpoint', cp1)

  sm.appendMessage(makeUser('turn 2'))
  const a2DoneId = sm.appendMessage(makeAssistant([{ type: 'text', text: 'done 2' }]))
  const cp2 = buildValidCp(sm, a2DoneId, 'acp-shared', 7, {
    issuedIds: ['tc-1'],
  })
  sm.appendCustomEntry('pi-agy-checkpoint', cp2)

  // Tampered knownTools on a third turn is rejected while cp2 and cp1 remain valid in order.
  sm.appendMessage(makeUser('turn 3'))
  const a3DoneId = sm.appendMessage(makeAssistant([{ type: 'text', text: 'done 3' }]))
  const cp3Valid = buildValidCp(sm, a3DoneId, 'acp-shared', 11, { issuedIds: ['tc-1'] })
  sm.appendCustomEntry('pi-agy-checkpoint', {
    ...cp3Valid,
    knownTools: { read: 'tampered-digest' },
  })
  // Also append an unanchored checkpoint copied from a1DoneId onto a3DoneId -> must be rejected.
  sm.appendCustomEntry('pi-agy-checkpoint', { ...cp1 })

  const inspection = inspectCommittedBranch(sm, provider)
  assert.deepEqual(
    inspection.candidates.map((c) => [c.acpSessionId, c.lastStepIdx, c.anchorEntryId]),
    [
      ['acp-shared', 7, a2DoneId],
      ['acp-shared', 3, a1DoneId],
    ],
  )
  assert.equal(inspection.state.committedToolCallIds.has('tc-1'), true)
  assert.equal(inspection.state.completedToolCallIds.has('tc-1'), true)
  assert.equal(inspection.state.pendingToolCallIds.size, 0)
  assert.equal(inspection.state.projectedToolCallIds.has('tc-1'), true)
  assert.equal(inspection.state.projectedToolResultIds.has('tc-1'), true)
  assert.equal(inspection.anchorEvidence?.anchorEntryId, a3DoneId)

  // Branch off a1 (before tc-1 result) leaves half-batch pending tool call tracked accurately.
  sm.branch(a1Id)
  const halfBatch = inspectCommittedBranch(sm, provider)
  assert.equal(halfBatch.state.committedToolCallIds.has('tc-1'), true)
  assert.equal(halfBatch.state.completedToolCallIds.has('tc-1'), false)
  assert.equal(halfBatch.state.pendingToolCallIds.has('tc-1'), true)
  assert.equal(halfBatch.candidates.length, 0)
  assert.equal(halfBatch.anchorEvidence, undefined)
})

test('inspectCommittedBranch trusted fork parent fallback enforces corroboration, directory, symlink, size, chain, and label invariance', (t) => {
  const root = mkdtempSync(join(tmpdir(), 'pi-fork-trust-'))
  t.after(() => rmSync(root, { recursive: true, force: true }))
  const trustedDir = join(root, 'sessions')
  const untrustedDir = join(root, 'outside')
  mkdirSync(trustedDir, { recursive: true })
  mkdirSync(untrustedDir, { recursive: true })

  // Build parent with label before u1->a1->cp1->u2->a2->cp2.
  const parentSm = SessionManager.create(root, trustedDir)
  const u1Id = parentSm.appendMessage(makeUser('u1'))
  parentSm.appendLabelChange(u1Id, 'marked-u1')
  const a1Id = parentSm.appendMessage(makeAssistant([{ type: 'text', text: 'a1' }]))
  const cp1 = buildValidCp(parentSm, a1Id, 'acp-parent', 3)
  parentSm.appendCustomEntry('pi-agy-checkpoint', cp1)
  const u2Id = parentSm.appendMessage(makeUser('u2'))
  const a2Id = parentSm.appendMessage(makeAssistant([{ type: 'text', text: 'a2' }]))
  const cp2 = buildValidCp(parentSm, a2Id, 'acp-parent', 6)
  parentSm.appendCustomEntry('pi-agy-checkpoint', cp2)

  const parentFile = parentSm.getSessionFile()
  assert.ok(parentFile)
  const parentBytesBefore = readFileSync(parentFile)

  // Real Pi createBranchedSession(a1Id) omits cp1 (child of a1Id) and recreates label at end.
  const reopen = SessionManager.open(parentFile, trustedDir)
  const childFile = reopen.createBranchedSession(a1Id)
  assert.ok(childFile)

  // 1. Trusted corroboration imports cp1 from parent without mutating parent file or leafId.
  const resValid = inspectCommittedBranch(reopen, provider, {
    forkPreviousSessionFile: parentFile,
  })
  assert.deepEqual(
    resValid.candidates.map((c) => [c.acpSessionId, c.lastStepIdx, c.anchorEntryId]),
    [['acp-parent', 3, a1Id]],
  )
  assert.equal(reopen.getLeafId() !== a1Id, true, 'recreated label stays leaf untouched')
  assert.deepEqual(readFileSync(parentFile), parentBytesBefore)

  // 2. Mismatched previousSessionFile vs header.parentSession rejects parent fallback.
  const otherFile = join(trustedDir, 'other.jsonl')
  writeFileSync(otherFile, parentBytesBefore)
  const resMismatch = inspectCommittedBranch(reopen, provider, {
    forkPreviousSessionFile: otherFile,
  })
  assert.equal(resMismatch.candidates.length, 0)

  // 3. Parent outside trusted session dir is rejected even if header.parentSession matches.
  const outsideParent = join(untrustedDir, 'parent.jsonl')
  writeFileSync(outsideParent, parentBytesBefore)
  const outsideChild = SessionManager.create(root, trustedDir, {
    parentSession: outsideParent,
  })
  const outsideReopen = SessionManager.open(parentFile, trustedDir)
  outsideReopen.createBranchedSession(a1Id)
  const childEntries = outsideReopen.getEntries()
  const outsideChildFile = join(trustedDir, 'outside-child.jsonl')
  writeFileSync(
    outsideChildFile,
    [
      JSON.stringify({
        type: 'session',
        version: 3,
        id: 'outside-child-id',
        timestamp: new Date().toISOString(),
        cwd: root,
        parentSession: outsideParent,
      }),
      ...childEntries.map((e) => JSON.stringify(e)),
    ].join('\n') + '\n',
  )
  const outsideChildSm = SessionManager.open(outsideChildFile, trustedDir)
  assert.equal(
    inspectCommittedBranch(outsideChildSm, provider, {
      forkPreviousSessionFile: outsideParent,
    }).candidates.length,
    0,
  )
  void outsideChild

  // 4. Symlinked parent file inside trusted dir is rejected (when OS permits symlinks).
  const symlinkParent = join(trustedDir, 'sym-parent.jsonl')
  let symlinkCreated = false
  try {
    symlinkSync(parentFile, symlinkParent)
    symlinkCreated = true
  } catch (err) {
    if (!(process.platform === 'win32' && err?.code === 'EPERM')) throw err
  }
  if (symlinkCreated) {
    const symChildFile = join(trustedDir, 'sym-child.jsonl')
    writeFileSync(
      symChildFile,
      [
        JSON.stringify({
          type: 'session',
          version: 3,
          id: 'sym-child-id',
          timestamp: new Date().toISOString(),
          cwd: root,
          parentSession: symlinkParent,
        }),
        ...childEntries.map((e) => JSON.stringify(e)),
      ].join('\n') + '\n',
    )
    const symSm = SessionManager.open(symChildFile, trustedDir)
    assert.equal(
      inspectCommittedBranch(symSm, provider, {
        forkPreviousSessionFile: symlinkParent,
      }).candidates.length,
      0,
    )
  }

  // 5. Tampered parent common chain is rejected.
  const tamperedParent = join(trustedDir, 'tampered-parent.jsonl')
  writeFileSync(
    tamperedParent,
    parentBytesBefore.toString('utf8').replace('"text":"u1"', '"text":"u1-tampered"'),
  )
  const tamperedChildFile = join(trustedDir, 'tampered-child.jsonl')
  writeFileSync(
    tamperedChildFile,
    [
      JSON.stringify({
        type: 'session',
        version: 3,
        id: 'tampered-child-id',
        timestamp: new Date().toISOString(),
        cwd: root,
        parentSession: tamperedParent,
      }),
      ...childEntries.map((e) => JSON.stringify(e)),
    ].join('\n') + '\n',
  )
  const tamperedSm = SessionManager.open(tamperedChildFile, trustedDir)
  assert.equal(
    inspectCommittedBranch(tamperedSm, provider, {
      forkPreviousSessionFile: tamperedParent,
    }).candidates.length,
    0,
  )

  // 6. Oversized parent file (>32 MiB) is rejected cleanly.
  const oversizedParent = join(trustedDir, 'oversized-parent.jsonl')
  writeFileSync(oversizedParent, parentBytesBefore)
  truncateSync(oversizedParent, 33 * 1024 * 1024)
  const oversizedChildFile = join(trustedDir, 'oversized-child.jsonl')
  writeFileSync(
    oversizedChildFile,
    [
      JSON.stringify({
        type: 'session',
        version: 3,
        id: 'oversized-child-id',
        timestamp: new Date().toISOString(),
        cwd: root,
        parentSession: oversizedParent,
      }),
      ...childEntries.map((e) => JSON.stringify(e)),
    ].join('\n') + '\n',
  )
  const oversizedSm = SessionManager.open(oversizedChildFile, trustedDir)
  assert.equal(
    inspectCommittedBranch(oversizedSm, provider, {
      forkPreviousSessionFile: oversizedParent,
    }).candidates.length,
    0,
  )
  // 7. Out-of-order tool results and missing assistant provider are rejected strictly.
  const orderDir = mkdtempSync(join(tmpdir(), 'pi-branch-order-'))
  t.after(() => rmSync(orderDir, { recursive: true, force: true }))
  const orderSm = SessionManager.create(orderDir, orderDir)
  orderSm.appendMessage(makeUser('order'))
  orderSm.appendMessage(
    makeAssistant(
      [
        { type: 'toolCall', id: 'tc-a', name: 'read', arguments: { path: 'a' } },
        { type: 'toolCall', id: 'tc-b', name: 'read', arguments: { path: 'b' } },
      ],
      { stopReason: 'toolUse' },
    ),
  )
  orderSm.appendMessage(makeToolResult('tc-b', 'read', [{ type: 'text', text: 'b' }]))
  orderSm.appendMessage(makeToolResult('tc-a', 'read', [{ type: 'text', text: 'a' }]))
  const outOfOrderDoneId = orderSm.appendMessage(makeAssistant([{ type: 'text', text: 'done' }]))
  const outOfOrderCp = buildValidCp(orderSm, outOfOrderDoneId, 'acp-order', 4, {
    issuedIds: ['tc-a', 'tc-b'],
  })
  orderSm.appendCustomEntry('pi-agy-checkpoint', outOfOrderCp)
  const orderInsp = inspectCommittedBranch(orderSm, provider)
  assert.equal(orderInsp.candidates.length, 0)
  assert.equal(orderInsp.anchorEvidence, undefined)

  // Assistant with undefined provider cannot satisfy exact provider match.
  const noProvSm = SessionManager.create(orderDir, orderDir)
  noProvSm.appendMessage(makeUser('no-prov'))
  const noProvDoneId = noProvSm.appendMessage({
    ...makeAssistant([{ type: 'text', text: 'ok' }]),
    provider: undefined,
  })
  assert.equal(inspectCommittedBranch(noProvSm, provider).anchorEvidence, undefined)
  void noProvDoneId
  void u2Id
})

test('inspectCommittedBranch tracks latest tool occurrence/batch and rejects ambiguous duplicates', (t) => {
  const dir = mkdtempSync(join(tmpdir(), 'pi-branch-tool-reuse-'))
  t.after(() => rmSync(dir, { recursive: true, force: true }))

  // 1. Reused callId x: assistant(call x) -> result(x) -> assistant(call x) at new leaf.
  const reuseSm = SessionManager.create(dir, dir)
  reuseSm.appendMessage(makeUser('reuse'))
  reuseSm.appendMessage(
    makeAssistant([{ type: 'toolCall', id: 'x', name: 'read', arguments: { p: 1 } }], {
      stopReason: 'toolUse',
    }),
  )
  reuseSm.appendMessage(makeToolResult('x', 'read', [{ type: 'text', text: 'r1' }]))
  reuseSm.appendMessage(
    makeAssistant([{ type: 'toolCall', id: 'x', name: 'read', arguments: { p: 2 } }], {
      stopReason: 'toolUse',
    }),
  )
  const reusePending = inspectCommittedBranch(reuseSm, provider)
  assert.equal(reusePending.state.committedToolCallIds.has('x'), true)
  assert.equal(reusePending.state.completedToolCallIds.has('x'), false)
  assert.equal(reusePending.state.pendingToolCallIds.has('x'), true)
  assert.equal(reusePending.state.projectedToolCallIds.has('x'), true)
  assert.equal(reusePending.state.projectedToolResultIds.has('x'), false)

  // Completing the second occurrence marks x completed cleanly.
  reuseSm.appendMessage(makeToolResult('x', 'read', [{ type: 'text', text: 'r2' }]))
  const reuseDone = inspectCommittedBranch(reuseSm, provider)
  assert.equal(reuseDone.state.completedToolCallIds.has('x'), true)
  assert.equal(reuseDone.state.pendingToolCallIds.has('x'), false)
  assert.equal(reuseDone.state.projectedToolResultIds.has('x'), true)

  // 2. Ambiguous duplicate toolResult in same batch rejects completion.
  const dupResSm = SessionManager.create(dir, dir)
  dupResSm.appendMessage(makeUser('dup-res'))
  dupResSm.appendMessage(
    makeAssistant([{ type: 'toolCall', id: 'x', name: 'read', arguments: {} }], {
      stopReason: 'toolUse',
    }),
  )
  dupResSm.appendMessage(makeToolResult('x', 'read', [{ type: 'text', text: 'r1' }]))
  dupResSm.appendMessage(makeToolResult('x', 'read', [{ type: 'text', text: 'r2' }]))
  const dupRes = inspectCommittedBranch(dupResSm, provider)
  assert.equal(dupRes.state.completedToolCallIds.has('x'), false)
  assert.equal(dupRes.state.pendingToolCallIds.has('x'), true)
  assert.equal(dupRes.state.projectedToolResultIds.has('x'), false)

  // 3. Duplicate callId within one assistant batch rejects completion.
  const dupCallSm = SessionManager.create(dir, dir)
  dupCallSm.appendMessage(makeUser('dup-call'))
  dupCallSm.appendMessage(
    makeAssistant(
      [
        { type: 'toolCall', id: 'x', name: 'read', arguments: {} },
        { type: 'toolCall', id: 'x', name: 'read', arguments: {} },
      ],
      { stopReason: 'toolUse' },
    ),
  )
  dupCallSm.appendMessage(makeToolResult('x', 'read', [{ type: 'text', text: 'r1' }]))
  const dupCall = inspectCommittedBranch(dupCallSm, provider)
  assert.equal(dupCall.state.completedToolCallIds.has('x'), false)
  assert.equal(dupCall.state.pendingToolCallIds.has('x'), true)
  assert.equal(dupCall.state.projectedToolResultIds.has('x'), false)

  // 4. Stale toolResult(x) after a subsequent user or assistant batch marks x ambiguous, not completed.
  const staleSm = SessionManager.create(dir, dir)
  staleSm.appendMessage(makeUser('stale'))
  staleSm.appendMessage(
    makeAssistant([{ type: 'toolCall', id: 'x', name: 'read', arguments: {} }], {
      stopReason: 'toolUse',
    }),
  )
  staleSm.appendMessage(makeUser('intervening'))
  staleSm.appendMessage(makeToolResult('x', 'read', [{ type: 'text', text: 'late' }]))
  const stale = inspectCommittedBranch(staleSm, provider)
  assert.equal(stale.state.completedToolCallIds.has('x'), false)
  assert.equal(stale.state.pendingToolCallIds.has('x'), true)
  assert.equal(stale.state.projectedToolResultIds.has('x'), false)
})

test('inspectCommittedBranch keeps distinct trajectoryDigest variants at same point, rejects __proto__ knownTools tamper, and rejects duplicate fork parent IDs', (t) => {
  const dir = mkdtempSync(join(tmpdir(), 'pi-branch-variants-'))
  t.after(() => rmSync(dir, { recursive: true, force: true }))
  const sm = SessionManager.create(dir, dir)
  sm.appendMessage(makeUser('u1'))
  const a1Id = sm.appendMessage(makeAssistant([{ type: 'text', text: 'a1' }]))

  const validTraj = `sha256:v1:${'1'.repeat(64)}`
  const wrongTraj = `sha256:v1:${'2'.repeat(64)}`
  const cpValid = buildValidCp(sm, a1Id, 'acp-same', 3, { trajectoryDigest: validTraj })
  const cpWrong = { ...cpValid, trajectoryDigest: wrongTraj }

  // Append valid first, identical duplicate second, and wrong trajectoryDigest variant last.
  sm.appendCustomEntry('pi-agy-checkpoint', cpValid)
  sm.appendCustomEntry('pi-agy-checkpoint', { ...cpValid })
  sm.appendCustomEntry('pi-agy-checkpoint', cpWrong)

  // JSON-parsed __proto__ tamper in knownTools must be preserved and fail projectionDigest check.
  const protoTampered = JSON.parse(
    JSON.stringify({
      ...cpValid,
      acpSessionId: 'acp-proto',
    }).replace('"read":"digest-read"', '"read":"digest-read","__proto__":"evil"'),
  )
  const parsedProto = parseSessionCheckpoint(protoTampered)
  assert.ok(parsedProto)
  assert.equal(Object.getOwnPropertyDescriptor(parsedProto.knownTools, '__proto__')?.value, 'evil')
  sm.appendCustomEntry('pi-agy-checkpoint', protoTampered)

  const inspection = inspectCommittedBranch(sm, provider)
  assert.deepEqual(
    inspection.candidates.map((c) => [c.acpSessionId, c.trajectoryDigest]),
    [
      ['acp-same', wrongTraj],
      ['acp-same', validTraj],
    ],
  )

  // Duplicate entry IDs in trusted fork parent file must fail closed before indexing.
  const trustedDir = join(dir, 'sessions')
  mkdirSync(trustedDir, { recursive: true })
  const parentSm = SessionManager.create(dir, trustedDir)
  parentSm.appendMessage(makeUser('p-u1'))
  const pA1Id = parentSm.appendMessage(makeAssistant([{ type: 'text', text: 'p-a1' }]))
  const pCp1 = buildValidCp(parentSm, pA1Id, 'acp-dup-parent', 2)
  parentSm.appendCustomEntry('pi-agy-checkpoint', pCp1)
  const parentFile = parentSm.getSessionFile()
  assert.ok(parentFile)

  const reopen = SessionManager.open(parentFile, trustedDir)
  const childFile = reopen.createBranchedSession(pA1Id)
  assert.ok(childFile)

  const dupParentFile = join(trustedDir, 'dup-parent.jsonl')
  const parentLines = readFileSync(parentFile, 'utf8').trim().split('\n')
  const a1Line = parentLines.find((line) => line.includes(`"id":"${pA1Id}"`))
  assert.ok(a1Line)
  writeFileSync(dupParentFile, `${[...parentLines, a1Line].join('\n')}\n`)

  const childLines = readFileSync(childFile, 'utf8').trim().split('\n')
  const childHeader = JSON.parse(childLines[0])
  childHeader.parentSession = dupParentFile
  const dupChildFile = join(trustedDir, 'dup-child.jsonl')
  writeFileSync(dupChildFile, `${[JSON.stringify(childHeader), ...childLines.slice(1)].join('\n')}\n`)

  const dupChildSm = SessionManager.open(dupChildFile, trustedDir)
  assert.equal(
    inspectCommittedBranch(dupChildSm, provider, {
      forkPreviousSessionFile: dupParentFile,
    }).candidates.length,
    0,
  )
})

test('checkpointDedupKey resolves toolsDigest vs inline advertisedTools and canonicalizes knownTools; fork compaction resolves parent label with >1 child via upward path', (t) => {
  const inlineTools = [
    { name: 'read', description: 'read file', inputSchema: { type: 'object' } },
  ]
  const inlineDigest = digest(inlineTools)
  const cpInline = {
    version: 1,
    acpSessionId: 'acp-t',
    lastStepIdx: 2,
    lastGenMetaIdx: 1,
    lastExecMetaIdx: 0,
    systemHash: 'sys',
    knownIds: ['u1'],
    issuedIds: [],
    advertisedTools: inlineTools,
    knownTools: { b: '2', a: '1' },
    hasHistory: false,
  }
  const cpFrozen = {
    ...cpInline,
    advertisedTools: undefined,
    toolsDigest: inlineDigest,
    knownTools: { a: '1', b: '2' },
  }
  assert.equal(
    checkpointDedupKey(cpInline, 'a1'),
    checkpointDedupKey(cpFrozen, 'a1'),
  )
  assert.notEqual(
    checkpointDedupKey(cpFrozen, 'a1'),
    checkpointDedupKey({ ...cpFrozen, knownTools: { a: '1', b: '3' } }, 'a1'),
  )

  const dir = mkdtempSync(join(tmpdir(), 'pi-fork-label-multi-'))
  t.after(() => rmSync(dir, { recursive: true, force: true }))
  const sm = SessionManager.create(dir, dir)

  // Legacy checkpoint with inconsistent advertisedTools vs toolsDigest must be rejected.
  sm.appendMessage(makeUser('u-bad'))
  const aBadId = sm.appendMessage(makeAssistant([{ type: 'text', text: 'a-bad' }]))
  const badCp = buildValidCp(sm, aBadId, 'acp-bad-tools', 1, { legacy: true })
  sm.appendCustomEntry('pi-agy-checkpoint', {
    ...badCp,
    advertisedTools: inlineTools,
    toolsDigest: 'mismatched-digest',
  })
  assert.equal(inspectCommittedBranch(sm, provider).candidates.length, 0)

  // Parent session where label L has 2 children (main branch with compaction(firstKeptEntryId=L) and side branch).
  const trustedDir = join(dir, 'sessions')
  mkdirSync(trustedDir, { recursive: true })
  const parentSm = SessionManager.create(dir, trustedDir)
  const u1Id = parentSm.appendMessage(makeUser('before-label'))
  const a1Id = parentSm.appendMessage(makeAssistant([{ type: 'text', text: 'a1' }]))
  const lblId = parentSm.appendLabelChange(a1Id, 'branch-point')
  // Child branch 1 under label: m1 -> compaction(firstKeptEntryId=lblId) -> u2 -> a2 -> cp2
  const m1Id = parentSm.appendMessage(makeUser('kept-m1'))
  const aKeptId = parentSm.appendMessage(makeAssistant([{ type: 'text', text: 'kept-a' }]))
  parentSm.appendCompaction('summary', lblId, 100)
  parentSm.appendMessage(makeUser('after-compaction'))
  const a2Id = parentSm.appendMessage(makeAssistant([{ type: 'text', text: 'a2' }]))
  const cp2 = buildValidCp(parentSm, a2Id, 'acp-post-cmp', 9)
  parentSm.appendCustomEntry('pi-agy-checkpoint', cp2)

  // Child branch 2 under the SAME label L (so L has >1 child in parent).
  parentSm.branch(lblId)
  parentSm.appendMessage(makeUser('sibling-under-label'))

  const parentFile = parentSm.getSessionFile()
  assert.ok(parentFile)
  const reopen = SessionManager.open(parentFile, trustedDir)
  const childFile = reopen.createBranchedSession(a2Id)
  assert.ok(childFile)

  // Verify real Pi rewrote compaction.firstKeptEntryId from lblId -> m1Id while parent lblId has >1 child.
  const childCompaction = reopen.getBranch().find((e) => e.type === 'compaction')
  assert.equal(childCompaction?.firstKeptEntryId, m1Id)

  const forked = inspectCommittedBranch(reopen, provider, {
    forkPreviousSessionFile: parentFile,
  })
  assert.deepEqual(
    forked.candidates.map((c) => [c.acpSessionId, c.anchorEntryId]),
    [['acp-post-cmp', a2Id]],
  )

  // Tampering child compaction firstKeptEntryId to another entry must still fail closed.
  const childLines = readFileSync(childFile, 'utf8').trim().split('\n')
  const tamperedLines = childLines.map((line) =>
    line.includes('"type":"compaction"')
      ? line.replace(`"firstKeptEntryId":"${m1Id}"`, `"firstKeptEntryId":"${aKeptId}"`)
      : line,
  )
  const badChildFile = join(trustedDir, 'bad-cmp-child.jsonl')
  writeFileSync(badChildFile, `${tamperedLines.join('\n')}\n`)
  const badChildSm = SessionManager.open(badChildFile, trustedDir)
  assert.equal(
    inspectCommittedBranch(badChildSm, provider, {
      forkPreviousSessionFile: parentFile,
    }).candidates.length,
    0,
  )
  void u1Id
})
