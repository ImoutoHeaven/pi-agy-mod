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
import { SessionManager } from '@earendil-works/pi-coding-agent'
import {
  CHECKPOINT_ENTRY_TYPE,
  RECOVERY_REF_ENTRY_TYPE,
  checkpointDedupKey,
  inspectCommittedBranch,
} from '../src/branch.ts'
import {
  parseSessionCheckpoint,
  parseSessionRecoveryRef,
} from '../src/runtime-checkpoint.ts'
import { digest } from '../src/util.ts'

const provider = 'antigravity-acp'
const VALID_TRAJ = `sha256:v1:${'0'.repeat(64)}`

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

function makeToolResult(
  toolCallId,
  toolName,
  content,
  isError = false,
  timestamp = 3,
) {
  return {
    role: 'toolResult',
    toolCallId,
    toolName,
    content,
    isError,
    timestamp,
  }
}

function makeV2Cp(anchorEntryId, acpSessionId, lastStepIdx, opts = {}) {
  return {
    version: 2,
    acpSessionId,
    lastStepIdx,
    lastGenMetaIdx: opts.lastGenMetaIdx ?? 1,
    lastExecMetaIdx: opts.lastExecMetaIdx ?? 0,
    anchorEntryId,
    systemHash: opts.systemHash ?? 'sys-hash-1',
    wirePrefixKeys: opts.wirePrefixKeys ?? ['msg:u1', `own:${anchorEntryId}`],
    toolsDigest: opts.toolsDigest ?? digest([]),
    knownTools: opts.knownTools ?? { read: 'digest-read' },
    trajectoryDigest: opts.trajectoryDigest ?? VALID_TRAJ,
    hasHistory: opts.hasHistory ?? false,
    ...(opts.model !== undefined ? { model: opts.model } : {}),
    ...(opts.effort !== undefined ? { effort: opts.effort } : {}),
  }
}

function makeV2Ref(
  piSessionId,
  anchorEntryId,
  batchToolCallIds,
  acpSessionId,
  lastStepIdx,
  opts = {},
) {
  return {
    version: 2,
    piSessionId,
    acpSessionId,
    lastStepIdx,
    lastGenMetaIdx: opts.lastGenMetaIdx ?? 1,
    lastExecMetaIdx: opts.lastExecMetaIdx ?? 0,
    ...(opts.compactionId !== undefined ? { compactionId: opts.compactionId } : {}),
    anchorEntryId,
    batchToolCallIds,
    systemHash: opts.systemHash ?? 'sys-hash-1',
    wirePrefixKeys: opts.wirePrefixKeys ?? ['msg:u1', 'own:a1', 'msg:tr1'],
    toolsDigest: opts.toolsDigest ?? digest([]),
    knownTools: opts.knownTools ?? { read: 'digest-read' },
    trajectoryDigest: opts.trajectoryDigest ?? VALID_TRAJ,
    hasHistory: opts.hasHistory ?? false,
    ...(opts.model !== undefined ? { model: opts.model } : {}),
    ...(opts.effort !== undefined ? { effort: opts.effort } : {}),
  }
}

test('inspectCommittedBranch emits CleanAnchorEvidence only for unedited own-provider stopReason=stop assistants and preserves raw joined answerText', (t) => {
  const dir = mkdtempSync(join(tmpdir(), 'pi-branch-clean-anchor-'))
  t.after(() => rmSync(dir, { recursive: true, force: true }))

  // Interleaved text -> thinking -> text keeps raw untrimmed joined answerText across trailing metadata.
  const sm = SessionManager.create(dir, dir)
  sm.appendMessage(makeUser('turn 1'))
  const a1Id = sm.appendMessage(
    makeAssistant([
      { type: 'text', text: '  part 1 ' },
      { type: 'thinking', thinking: 'internal thought' },
      { type: 'text', text: 'part 2\n' },
    ]),
  )
  const lblId = sm.appendLabelChange(a1Id, 'settled')
  const insp = inspectCommittedBranch(sm, provider)
  assert.deepEqual(insp.anchorEvidence, {
    anchorEntryId: a1Id,
    leafId: lblId,
    answerText: '  part 1 part 2\n',
    answerHasImage: false,
  })

  // Image-only clean stop assistant sets answerHasImage=true and answerText=''.
  const imgSm = SessionManager.create(dir, dir)
  imgSm.appendMessage(makeUser('draw'))
  const imgAId = imgSm.appendMessage(
    makeAssistant([{ type: 'image', data: 'AQID', mimeType: 'image/png' }]),
  )
  assert.deepEqual(inspectCommittedBranch(imgSm, provider).anchorEvidence, {
    anchorEntryId: imgAId,
    leafId: imgAId,
    answerText: '',
    answerHasImage: true,
  })

  // Negative controls: non-stop stopReason, toolCall block, foreign/missing provider, whitespace/thinking-only, edited assistant.
  const invalidCases = [
    ['length', makeAssistant([{ type: 'text', text: 'cut off' }], { stopReason: 'length' })],
    ['error', makeAssistant([{ type: 'text', text: 'failed' }], { stopReason: 'error' })],
    ['toolUse', makeAssistant([{ type: 'text', text: 'tool' }], { stopReason: 'toolUse' })],
    [
      'stop-with-toolCall',
      makeAssistant([
        { type: 'text', text: 'calling' },
        { type: 'toolCall', id: 'tc-bad', name: 'read', arguments: {} },
      ]),
    ],
    [
      'foreign-provider',
      makeAssistant([{ type: 'text', text: 'foreign' }], { msgProvider: 'other-provider' }),
    ],
    [
      'undefined-provider',
      { ...makeAssistant([{ type: 'text', text: 'no-prov' }]), provider: undefined },
    ],
    ['whitespace-only', makeAssistant([{ type: 'text', text: '  \n\t  ' }])],
    ['thinking-only', makeAssistant([{ type: 'thinking', thinking: 'only thoughts' }])],
  ]
  for (const [label, msg] of invalidCases) {
    const negSm = SessionManager.create(dir, dir)
    negSm.appendMessage(makeUser(label))
    const badId = negSm.appendMessage(msg)
    negSm.appendCustomEntry(CHECKPOINT_ENTRY_TYPE, makeV2Cp(badId, `acp-${label}`, 2))
    const negInsp = inspectCommittedBranch(negSm, provider)
    assert.equal(negInsp.anchorEvidence, undefined, `${label}: anchorEvidence must be undefined`)
    assert.equal(negInsp.candidates.length, 0, `${label}: checkpoint must be rejected`)
  }

  // Context-edited clean stop assistant is excluded from cleanAnchors and anchorEvidence.
  const editedSm = SessionManager.create(dir, dir)
  editedSm.appendMessage(makeUser('u1'))
  const editedAId = editedSm.appendMessage(makeAssistant([{ type: 'text', text: 'orig' }]))
  editedSm.appendContextEdit(editedAId, { content: [{ type: 'text', text: 'edited' }] })
  editedSm.appendCustomEntry(CHECKPOINT_ENTRY_TYPE, makeV2Cp(editedAId, 'acp-edited', 2))
  const editedInsp = inspectCommittedBranch(editedSm, provider)
  assert.equal(editedInsp.anchorEvidence, undefined)
  assert.equal(editedInsp.candidates.length, 0)
  assert.equal(editedInsp.hasRewriteAfterLastAssistant, true)
})

test('inspectCommittedBranch validates v2 checkpoints on adjacency, anchorIdx <= cpBranchIdx, metadata descendants, retainedForkCandidates, and deduplication', (t) => {
  const dir = mkdtempSync(join(tmpdir(), 'pi-branch-v2-cp-'))
  t.after(() => rmSync(dir, { recursive: true, force: true }))
  const sm = SessionManager.create(dir, dir)

  sm.appendMessage(makeUser('turn 1'))
  const a1ToolId = sm.appendMessage(
    makeAssistant(
      [{ type: 'toolCall', id: 'tc-1', name: 'read', arguments: { path: 'a.txt' } }],
      { stopReason: 'toolUse' },
    ),
  )
  sm.appendMessage(makeToolResult('tc-1', 'read', [{ type: 'text', text: 'file-a' }], false))
  const a1DoneId = sm.appendMessage(makeAssistant([{ type: 'text', text: 'done 1' }]))
  // Trailing non-turn metadata between anchor and checkpoint preserves adjacency.
  sm.appendLabelChange(a1DoneId, 'after-a1')
  const cp1 = makeV2Cp(a1DoneId, 'acp-shared', 3)
  sm.appendCustomEntry(CHECKPOINT_ENTRY_TYPE, cp1)
  // Duplicate exact checkpoint is deduplicated; distinct trajectoryDigest variant is preserved.
  sm.appendCustomEntry(CHECKPOINT_ENTRY_TYPE, cp1)
  const altTraj = `sha256:v1:${'f'.repeat(64)}`
  sm.appendCustomEntry(
    CHECKPOINT_ENTRY_TYPE,
    makeV2Cp(a1DoneId, 'acp-shared', 3, { trajectoryDigest: altTraj }),
  )

  sm.appendMessage(makeUser('turn 2'))
  const a2DoneId = sm.appendMessage(makeAssistant([{ type: 'text', text: 'done 2' }]))
  const cp2 = makeV2Cp(a2DoneId, 'acp-shared', 7)
  sm.appendCustomEntry(CHECKPOINT_ENTRY_TYPE, cp2)

  // Legacy v1 checkpoint on branch is ignored/rejected.
  sm.appendCustomEntry(CHECKPOINT_ENTRY_TYPE, {
    version: 1,
    acpSessionId: 'acp-v1',
    lastStepIdx: 7,
    lastGenMetaIdx: 1,
    lastExecMetaIdx: 0,
    anchorEntryId: a2DoneId,
    systemHash: 'sys-hash-1',
    knownIds: ['u1'],
    issuedIds: [],
    toolsDigest: digest([]),
    knownTools: { read: 'digest-read' },
    hasHistory: false,
  })

  // Own __proto__ property in knownTools stays distinct without mutating Object.prototype.
  const protoRaw = JSON.parse(
    JSON.stringify(makeV2Cp(a2DoneId, 'acp-proto', 7)).replace(
      '"read":"digest-read"',
      '"read":"digest-read","__proto__":"evil"',
    ),
  )
  const parsedProto = parseSessionCheckpoint(protoRaw)
  assert.ok(parsedProto)
  assert.equal(Object.getOwnPropertyDescriptor(parsedProto.knownTools, '__proto__')?.value, 'evil')
  assert.equal(({}).polluted, undefined)
  sm.appendCustomEntry(CHECKPOINT_ENTRY_TYPE, protoRaw)

  // Turn 3: copied cp1 (non-adjacent to a1DoneId across u2/a2/u3/a3) is rejected.
  sm.appendMessage(makeUser('turn 3'))
  const a3DoneId = sm.appendMessage(makeAssistant([{ type: 'text', text: 'done 3' }]))
  sm.appendCustomEntry(CHECKPOINT_ENTRY_TYPE, { ...cp1 })

  const inspection = inspectCommittedBranch(sm, provider)
  assert.deepEqual(
    inspection.candidates.map((c) => [c.acpSessionId, c.lastStepIdx, c.anchorEntryId, c.trajectoryDigest]),
    [
      ['acp-proto', 7, a2DoneId, VALID_TRAJ],
      ['acp-shared', 7, a2DoneId, VALID_TRAJ],
      ['acp-shared', 3, a1DoneId, altTraj],
      ['acp-shared', 3, a1DoneId, VALID_TRAJ],
    ],
  )
  assert.equal(inspection.state.committedToolCallIds.has('tc-1'), true)
  assert.equal(inspection.state.completedToolCallIds.has('tc-1'), true)
  assert.equal(inspection.state.pendingToolCallIds.size, 0)
  assert.equal(inspection.state.projectedToolCallIds.has('tc-1'), true)
  assert.equal(inspection.state.projectedToolResultIds.has('tc-1'), true)
  assert.equal(inspection.anchorEvidence?.anchorEntryId, a3DoneId)

  // Metadata-descendant lookup: checkpoint off a1 (or trailing label off a1) is discovered when active branch forks off a1.
  const metaSm = SessionManager.create(dir, dir)
  metaSm.appendMessage(makeUser('u1'))
  const mA1Id = metaSm.appendMessage(makeAssistant([{ type: 'text', text: 'a1' }]))
  const mLblId = metaSm.appendLabelChange(mA1Id, 'tag')
  const mCp1 = makeV2Cp(mA1Id, 'acp-meta-desc', 2)
  metaSm.appendCustomEntry(CHECKPOINT_ENTRY_TYPE, mCp1)
  // Branch off mLblId to continue turn 2 (mCp1 is now an off-branch metadata descendant of mLblId).
  metaSm.branch(mLblId)
  const mU2Id = metaSm.appendMessage(makeUser('u2'))
  const mA2Id = metaSm.appendMessage(makeAssistant([{ type: 'text', text: 'a2' }]))
  // Hang rogue off-branch checkpoints: under mU2Id claiming mA1Id, and under mA2Id claiming mA1Id.
  metaSm.branch(mU2Id)
  metaSm.appendCustomEntry(CHECKPOINT_ENTRY_TYPE, makeV2Cp(mA1Id, 'acp-rogue-u2', 9))
  metaSm.branch(mA2Id)
  metaSm.appendCustomEntry(CHECKPOINT_ENTRY_TYPE, makeV2Cp(mA1Id, 'acp-rogue-a2', 10))
  metaSm.branch(mA2Id)

  const metaInsp = inspectCommittedBranch(metaSm, provider, {
    retainedForkCandidates: [
      // Valid retained candidate for mA2Id
      { anchorEntryId: mA2Id, cp: makeV2Cp(mA2Id, 'acp-retained-ok', 5) },
      // Mismatched expectedAnchorId must be rejected
      { anchorEntryId: mA2Id, cp: makeV2Cp(mA1Id, 'acp-retained-mismatch', 6) },
    ],
  })
  assert.deepEqual(
    metaInsp.candidates.map((c) => [c.acpSessionId, c.anchorEntryId]),
    [
      ['acp-retained-ok', mA2Id],
      ['acp-meta-desc', mA1Id],
    ],
  )
  assert.deepEqual(
    metaInsp.retainedForkCandidates.map((r) => [r.cp.acpSessionId, r.anchorEntryId]),
    [['acp-retained-ok', mA2Id]],
  )

  // Forged future anchorEntryId (anchorIdx > cpBranchIdx) is rejected even though a2 is a valid clean anchor.
  const futureBranch = [
    { id: 'u1', parentId: null, type: 'message', message: makeUser('u1') },
    { id: 'a1', parentId: 'u1', type: 'message', message: makeAssistant([{ type: 'text', text: 'a1' }]) },
    { id: 'cp-future', parentId: 'a1', type: 'custom', customType: CHECKPOINT_ENTRY_TYPE, data: makeV2Cp('a2', 'acp-future', 2) },
    { id: 'u2', parentId: 'cp-future', type: 'message', message: makeUser('u2') },
    { id: 'a2', parentId: 'u2', type: 'message', message: makeAssistant([{ type: 'text', text: 'a2' }]) },
  ]
  const futureInsp = inspectCommittedBranch(
    {
      getSessionId: () => 'pi-future',
      getLeafId: () => 'a2',
      getEntries: () => futureBranch,
      getBranch: () => futureBranch,
    },
    provider,
  )
  assert.equal(futureInsp.anchorEvidence?.anchorEntryId, 'a2')
  assert.equal(futureInsp.candidates.length, 0)

  // Half-batch branch off a1ToolId tracks pending tool call and yields no clean or tool anchor.
  sm.branch(a1ToolId)
  const halfBatch = inspectCommittedBranch(sm, provider)
  assert.equal(halfBatch.state.committedToolCallIds.has('tc-1'), true)
  assert.equal(halfBatch.state.completedToolCallIds.has('tc-1'), false)
  assert.equal(halfBatch.state.pendingToolCallIds.has('tc-1'), true)
  assert.equal(halfBatch.candidates.length, 0)
  assert.equal(halfBatch.anchorEvidence, undefined)
  assert.equal(halfBatch.toolAnchors.length, 0)
})

test('inspectCommittedBranch emits ToolAnchorEvidence and validates v2 recovery refs across tail edits, rewrites, compaction, and batch mismatches', (t) => {
  const dir = mkdtempSync(join(tmpdir(), 'pi-branch-recovery-ref-'))
  t.after(() => rmSync(dir, { recursive: true, force: true }))
  const sm = SessionManager.create(dir, dir)
  const sid = sm.getSessionId()

  // Multi-call batch B1: [tc-1, tc-2] -> only final tr2 is a tool anchor.
  sm.appendMessage(makeUser('run tools'))
  sm.appendMessage(
    makeAssistant(
      [
        { type: 'toolCall', id: 'tc-1', name: 'read', arguments: { p: 1 } },
        { type: 'toolCall', id: 'tc-2', name: 'read', arguments: { p: 2 } },
      ],
      { stopReason: 'toolUse' },
    ),
  )
  const tr1Id = sm.appendMessage(makeToolResult('tc-1', 'read', [{ type: 'text', text: 'r1' }]))
  const tr2Id = sm.appendMessage(makeToolResult('tc-2', 'read', [{ type: 'text', text: 'r2' }]))

  // #418.2 tail-only context_edit and branch_summary strictly after tr2 preserve toolAnchor & recoveryRef.
  const partialId = sm.appendMessage(
    makeAssistant([{ type: 'text', text: 'partial' }], { stopReason: 'error' }),
  )
  sm.appendContextEdit(partialId, { content: [{ type: 'text', text: 'edited partial' }] })
  sm.branchWithSummary(sm.getLeafId(), 'summary tail')

  // Valid v2 recovery ref + duplicate + invalid variants (wrong order, wrong id, wrong piSessionId, wrong compactionId, intermediate tr1, v1).
  const validRef = makeV2Ref(sid, tr2Id, ['tc-1', 'tc-2'], 'acp-b1', 4)
  assert.ok(parseSessionRecoveryRef(validRef))
  sm.appendCustomEntry(RECOVERY_REF_ENTRY_TYPE, validRef)
  sm.appendCustomEntry(RECOVERY_REF_ENTRY_TYPE, validRef)
  sm.appendCustomEntry(RECOVERY_REF_ENTRY_TYPE, makeV2Ref(sid, tr2Id, ['tc-2', 'tc-1'], 'acp-wrong-order', 4))
  sm.appendCustomEntry(RECOVERY_REF_ENTRY_TYPE, makeV2Ref(sid, tr2Id, ['tc-1'], 'acp-short-batch', 4))
  sm.appendCustomEntry(RECOVERY_REF_ENTRY_TYPE, makeV2Ref('other-pi-sid', tr2Id, ['tc-1', 'tc-2'], 'acp-wrong-sid', 4))
  sm.appendCustomEntry(
    RECOVERY_REF_ENTRY_TYPE,
    makeV2Ref(sid, tr2Id, ['tc-1', 'tc-2'], 'acp-wrong-cmp', 4, { compactionId: 'cmp-extra' }),
  )
  sm.appendCustomEntry(RECOVERY_REF_ENTRY_TYPE, makeV2Ref(sid, tr1Id, ['tc-1'], 'acp-mid-batch', 3))
  sm.appendCustomEntry(RECOVERY_REF_ENTRY_TYPE, {
    version: 1,
    piSessionId: sid,
    acpSessionId: 'acp-v1-ref',
    lastStepIdx: 4,
    lastGenMetaIdx: 1,
    lastExecMetaIdx: 0,
    anchorEntryId: tr2Id,
    coveredCount: 4,
    systemHash: 'sys-hash-1',
    knownIds: ['a', 'b'],
    issuedIds: ['tc-1', 'tc-2'],
    toolsDigest: digest([]),
    knownTools: { read: 'digest-read' },
    projectionDigest: VALID_TRAJ,
    trajectoryDigest: VALID_TRAJ,
    hasHistory: false,
  })

  // Second batch B2 gives newest-first toolAnchors [tr3, tr2]; a ref pointing to future tr3 before tr3 is rejected.
  sm.appendMessage(
    makeAssistant([{ type: 'toolCall', id: 'tc-3', name: 'read', arguments: { p: 3 } }], {
      stopReason: 'toolUse',
    }),
  )
  const tr3Id = sm.appendMessage(makeToolResult('tc-3', 'read', [{ type: 'text', text: 'r3' }]))
  // Post-ref tail edit on a later user message keeps ref at tr2 valid.
  const uTailId = sm.appendMessage(makeUser('tail'))
  sm.appendContextEdit(uTailId, { content: [{ type: 'text', text: 'edited tail' }] })
  const refB2 = makeV2Ref(sid, tr3Id, ['tc-3'], 'acp-b2', 9)
  sm.appendCustomEntry(RECOVERY_REF_ENTRY_TYPE, refB2)

  // Synthetic ref placed BEFORE tr3 pointing forward to tr3 (anchorIdx >= refBranchIdx) is rejected while valid refs remain accepted.
  const futureRefBranch = sm.getBranch()
  const tr3Idx = futureRefBranch.findIndex((e) => e.id === tr3Id)
  const withFutureRef = [
    ...futureRefBranch.slice(0, tr3Idx),
    {
      id: 'ref-future-tr3',
      parentId: futureRefBranch[tr3Idx - 1].id,
      type: 'custom',
      customType: RECOVERY_REF_ENTRY_TYPE,
      data: makeV2Ref(sid, tr3Id, ['tc-3'], 'acp-future-ref', 9),
    },
    { ...futureRefBranch[tr3Idx], parentId: 'ref-future-tr3' },
    ...futureRefBranch.slice(tr3Idx + 1),
  ]
  const futureRefInsp = inspectCommittedBranch(
    {
      getSessionId: () => sid,
      getLeafId: () => withFutureRef.at(-1).id,
      getEntries: () => withFutureRef,
      getBranch: () => withFutureRef,
    },
    provider,
  )
  assert.deepEqual(
    futureRefInsp.recoveryRefs.map((r) => r.acpSessionId),
    ['acp-b2', 'acp-b1'],
  )

  const insp = inspectCommittedBranch(sm, provider)
  assert.deepEqual(
    insp.toolAnchors.map((a) => [a.anchorEntryId, a.batchToolCallIds]),
    [
      [tr3Id, ['tc-3']],
      [tr2Id, ['tc-1', 'tc-2']],
    ],
  )
  assert.deepEqual(
    insp.recoveryRefs.map((r) => [r.acpSessionId, r.anchorEntryId, r.batchToolCallIds]),
    [
      ['acp-b2', tr3Id, ['tc-3']],
      ['acp-b1', tr2Id, ['tc-1', 'tc-2']],
    ],
  )

  // Pre-anchor and anchor-targeting context_edit (including auto-retry omission) between anchor and ref rejects the ref.
  for (const mode of ['edit-user', 'edit-assistant', 'edit-toolResult', 'omit-error-assistant', 'unknown-between', 'unknown-trailing', 'unknown-leading']) {
    const negSm = SessionManager.create(dir, dir)
    const negSid = negSm.getSessionId()
    const uId = negSm.appendMessage(makeUser(mode))
    const aId = negSm.appendMessage(
      makeAssistant([{ type: 'toolCall', id: 'tc-n', name: 'read', arguments: {} }], {
        stopReason: mode === 'omit-error-assistant' ? 'error' : 'toolUse',
      }),
    )
    const trId = negSm.appendMessage(makeToolResult('tc-n', 'read', [{ type: 'text', text: 'ok' }]))
    if (mode === 'edit-user') {
      negSm.appendContextEdit(uId, { content: [{ type: 'text', text: 'rewritten' }] })
      negSm.appendCustomEntry(RECOVERY_REF_ENTRY_TYPE, makeV2Ref(negSid, trId, ['tc-n'], 'acp-n', 3))
      const negInsp = inspectCommittedBranch(negSm, provider)
      assert.equal(negInsp.recoveryRefs.length, 0, mode)
      assert.equal(negInsp.toolAnchors.length, 0, mode)
    } else if (mode === 'edit-assistant') {
      negSm.appendContextEdit(aId, { content: [{ type: 'text', text: 'rewritten' }] })
      negSm.appendCustomEntry(RECOVERY_REF_ENTRY_TYPE, makeV2Ref(negSid, trId, ['tc-n'], 'acp-n', 3))
      const negInsp = inspectCommittedBranch(negSm, provider)
      assert.equal(negInsp.recoveryRefs.length, 0, mode)
      assert.equal(negInsp.toolAnchors.length, 0, mode)
    } else if (mode === 'edit-toolResult') {
      negSm.appendContextEdit(trId, { content: [{ type: 'text', text: 'rewritten' }] })
      negSm.appendCustomEntry(RECOVERY_REF_ENTRY_TYPE, makeV2Ref(negSid, trId, ['tc-n'], 'acp-n', 3))
      const negInsp = inspectCommittedBranch(negSm, provider)
      assert.equal(negInsp.recoveryRefs.length, 0, mode)
      assert.equal(negInsp.toolAnchors.length, 0, mode)
    } else if (mode === 'omit-error-assistant') {
      // Auto-retry omission targeting error assistant at <= anchorIdx still invalidates ref targeting trId.
      negSm.appendContextEdit(aId, null)
      negSm.appendCustomEntry(RECOVERY_REF_ENTRY_TYPE, makeV2Ref(negSid, trId, ['tc-n'], 'acp-n', 3))
      const negInsp = inspectCommittedBranch(negSm, provider)
      assert.equal(negInsp.recoveryRefs.length, 0, mode)
      assert.equal(negInsp.toolAnchors.length, 0, mode)
    } else {
      const base = negSm.getBranch()
      const refEntry = {
        id: 'ref-u',
        parentId: trId,
        type: 'custom',
        customType: RECOVERY_REF_ENTRY_TYPE,
        data: makeV2Ref(negSid, trId, ['tc-n'], 'acp-n', 3),
      }
      const unknownEdit = {
        id: 'edit-unk',
        parentId: trId,
        type: 'context_edit',
        targetId: 'missing-id',
        replacement: { content: [{ type: 'text', text: 'unk' }] },
      }
      const synthBranch =
        mode === 'unknown-between'
          ? [...base, unknownEdit, { ...refEntry, parentId: 'edit-unk' }]
          : mode === 'unknown-trailing'
            ? [...base, refEntry, { ...unknownEdit, parentId: 'ref-u' }]
            : [
                base[0],
                { ...unknownEdit, parentId: base[0].id },
                { ...base[1], parentId: 'edit-unk' },
                ...base.slice(2),
                refEntry,
              ]
      const synthInsp = inspectCommittedBranch(
        {
          getSessionId: () => negSid,
          getLeafId: () => synthBranch.at(-1).id,
          getEntries: () => synthBranch,
          getBranch: () => synthBranch,
        },
        provider,
      )
      assert.equal(synthInsp.toolAnchors.length, 0, mode)
      if (mode !== 'unknown-leading') {
        assert.equal(synthInsp.recoveryRefs.length, 0, mode)
      }
    }
  }

  // Compaction invalidates pre-compaction refs and binds post-compaction refs/toolAnchors to compactionId.
  const cmpSm = SessionManager.create(dir, dir)
  const cmpSid = cmpSm.getSessionId()
  cmpSm.appendMessage(makeUser('pre-cmp'))
  cmpSm.appendMessage(
    makeAssistant([{ type: 'toolCall', id: 'tc-pre', name: 'read', arguments: {} }], {
      stopReason: 'toolUse',
    }),
  )
  const trPreId = cmpSm.appendMessage(makeToolResult('tc-pre', 'read', [{ type: 'text', text: 'pre' }]))
  const cmpId = cmpSm.appendCompaction('summary', trPreId, 50)
  cmpSm.appendCustomEntry(
    RECOVERY_REF_ENTRY_TYPE,
    makeV2Ref(cmpSid, trPreId, ['tc-pre'], 'acp-pre', 3, { compactionId: cmpId }),
  )
  assert.equal(inspectCommittedBranch(cmpSm, provider).recoveryRefs.length, 0)

  // Post-compaction batch with clean kept window requires matching compactionId.
  const cmpOkSm = SessionManager.create(dir, dir)
  const cmpOkSid = cmpOkSm.getSessionId()
  const u0 = cmpOkSm.appendMessage(makeUser('u0'))
  const a0 = cmpOkSm.appendMessage(makeAssistant([{ type: 'text', text: 'a0' }]))
  const cmpOkId = cmpOkSm.appendCompaction('summary', u0, 50)
  cmpOkSm.appendMessage(makeUser('u1'))
  cmpOkSm.appendMessage(
    makeAssistant([{ type: 'toolCall', id: 'tc-post', name: 'read', arguments: {} }], {
      stopReason: 'toolUse',
    }),
  )
  const trPostId = cmpOkSm.appendMessage(makeToolResult('tc-post', 'read', [{ type: 'text', text: 'post' }]))
  cmpOkSm.appendCustomEntry(
    RECOVERY_REF_ENTRY_TYPE,
    makeV2Ref(cmpOkSid, trPostId, ['tc-post'], 'acp-missing-cmp', 5),
  )
  cmpOkSm.appendCustomEntry(
    RECOVERY_REF_ENTRY_TYPE,
    makeV2Ref(cmpOkSid, trPostId, ['tc-post'], 'acp-good-cmp', 5, { compactionId: cmpOkId }),
  )
  const cmpOkInsp = inspectCommittedBranch(cmpOkSm, provider)
  assert.equal(cmpOkInsp.toolAnchors.length, 1)
  assert.equal(cmpOkInsp.toolAnchors[0].compactionId, cmpOkId)
  assert.deepEqual(
    cmpOkInsp.recoveryRefs.map((r) => [r.acpSessionId, r.compactionId]),
    [['acp-good-cmp', cmpOkId]],
  )
  void a0
})

test('inspectCommittedBranch handles auto-retry context_edit omissions, per-index minEditedAtIdx, and projected vs committed tool sets', (t) => {
  const dir = mkdtempSync(join(tmpdir(), 'pi-branch-autoretry-'))
  t.after(() => rmSync(dir, { recursive: true, force: true }))

  // 1. Auto-retry omission of Turn 1 error assistant + toolResult keeps Turn 2 clean anchor, toolAnchor, checkpoint, and recoveryRef valid.
  const sm = SessionManager.create(dir, dir)
  const sid = sm.getSessionId()
  sm.appendMessage(makeUser('turn 1'))
  const errAId = sm.appendMessage(
    makeAssistant(
      [{ type: 'toolCall', id: 'tc-err', name: 'read', arguments: { bad: true } }],
      { stopReason: 'error' },
    ),
  )
  const errTrId = sm.appendMessage(
    makeToolResult('tc-err', 'read', [{ type: 'text', text: 'err' }], true),
  )
  sm.appendContextEdit(errAId, null)
  sm.appendContextEdit(errTrId, null)

  // Before retry completes, omission leaves no anchorEvidence and is NOT treated as a real rewrite.
  const midInsp = inspectCommittedBranch(sm, provider)
  assert.equal(midInsp.hasRewriteAfterLastAssistant, false)
  assert.equal(midInsp.latestRewriteId, undefined)
  assert.equal(midInsp.anchorEvidence, undefined)
  assert.equal(midInsp.state.committedToolCallIds.has('tc-err'), true)
  assert.equal(midInsp.state.completedToolCallIds.has('tc-err'), true)
  assert.equal(midInsp.state.projectedToolCallIds.has('tc-err'), false)
  assert.equal(midInsp.state.projectedToolResultIds.has('tc-err'), false)

  // Retry succeeds with tool batch tc-ok -> recoveryRef -> final clean stop answer -> checkpoint.
  sm.appendMessage(
    makeAssistant(
      [{ type: 'toolCall', id: 'tc-ok', name: 'read', arguments: { ok: true } }],
      { stopReason: 'toolUse' },
    ),
  )
  const okTrId = sm.appendMessage(makeToolResult('tc-ok', 'read', [{ type: 'text', text: 'ok' }]))
  sm.appendCustomEntry(RECOVERY_REF_ENTRY_TYPE, makeV2Ref(sid, okTrId, ['tc-ok'], 'acp-retry-ok', 3))
  const okAId = sm.appendMessage(makeAssistant([{ type: 'text', text: 'retried answer' }]))
  sm.appendCustomEntry(CHECKPOINT_ENTRY_TYPE, makeV2Cp(okAId, 'acp-retry-ok', 5))

  const afterRetry = inspectCommittedBranch(sm, provider)
  assert.equal(afterRetry.hasRewriteAfterLastAssistant, false)
  assert.equal(afterRetry.latestRewriteId, undefined)
  assert.equal(afterRetry.anchorEvidence?.anchorEntryId, okAId)
  assert.equal(afterRetry.anchorEvidence?.answerText, 'retried answer')
  assert.deepEqual(
    afterRetry.toolAnchors.map((a) => [a.anchorEntryId, a.batchToolCallIds]),
    [[okTrId, ['tc-ok']]],
  )
  assert.deepEqual(
    afterRetry.candidates.map((c) => c.anchorEntryId),
    [okAId],
  )
  assert.deepEqual(
    afterRetry.recoveryRefs.map((r) => [r.anchorEntryId, r.batchToolCallIds]),
    [[okTrId, ['tc-ok']]],
  )
  assert.equal(afterRetry.state.committedToolCallIds.has('tc-err'), true)
  assert.equal(afterRetry.state.committedToolCallIds.has('tc-ok'), true)
  assert.equal(afterRetry.state.projectedToolCallIds.has('tc-err'), false)
  assert.equal(afterRetry.state.projectedToolCallIds.has('tc-ok'), true)
  assert.equal(afterRetry.state.projectedToolResultIds.has('tc-err'), false)
  assert.equal(afterRetry.state.projectedToolResultIds.has('tc-ok'), true)

  // 2. Real Turn 1 context_edit before Turn 2 invalidates Turn 1 checkpoint while per-index minEditedAtIdx allows Turn 2 checkpoint/anchor/ref.
  const editSm = SessionManager.create(dir, dir)
  const editSid = editSm.getSessionId()
  const u1Id = editSm.appendMessage(makeUser('u1'))
  const a1Id = editSm.appendMessage(makeAssistant([{ type: 'text', text: 'a1' }]))
  editSm.appendCustomEntry(CHECKPOINT_ENTRY_TYPE, makeV2Cp(a1Id, 'acp-t1', 2))
  editSm.appendContextEdit(u1Id, { content: [{ type: 'text', text: 'u1-edited' }] })
  editSm.appendMessage(makeUser('u2'))
  editSm.appendMessage(
    makeAssistant([{ type: 'toolCall', id: 'tc-2', name: 'read', arguments: {} }], {
      stopReason: 'toolUse',
    }),
  )
  const tr2Id = editSm.appendMessage(makeToolResult('tc-2', 'read', [{ type: 'text', text: 'r2' }]))
  editSm.appendCustomEntry(RECOVERY_REF_ENTRY_TYPE, makeV2Ref(editSid, tr2Id, ['tc-2'], 'acp-t2', 6))
  const a2Id = editSm.appendMessage(makeAssistant([{ type: 'text', text: 'a2' }]))
  editSm.appendCustomEntry(CHECKPOINT_ENTRY_TYPE, makeV2Cp(a2Id, 'acp-t2', 8))

  const editInsp = inspectCommittedBranch(editSm, provider)
  assert.equal(editInsp.hasRewriteAfterLastAssistant, false)
  assert.equal(editInsp.anchorEvidence?.anchorEntryId, a2Id)
  assert.deepEqual(
    editInsp.candidates.map((c) => [c.acpSessionId, c.anchorEntryId]),
    [['acp-t2', a2Id]],
  )
  assert.deepEqual(
    editInsp.toolAnchors.map((a) => a.anchorEntryId),
    [tr2Id],
  )
  assert.deepEqual(
    editInsp.recoveryRefs.map((r) => r.anchorEntryId),
    [tr2Id],
  )

  // 3. Turn 2 auto-retry omission after Turn 1 cp1 preserves cp1 as rollback target while suppressing anchorEvidence.
  const rollbackSm = SessionManager.create(dir, dir)
  rollbackSm.appendMessage(makeUser('u1'))
  const rbA1Id = rollbackSm.appendMessage(makeAssistant([{ type: 'text', text: 'a1' }]))
  rollbackSm.appendCustomEntry(CHECKPOINT_ENTRY_TYPE, makeV2Cp(rbA1Id, 'acp-rb1', 2))
  rollbackSm.appendMessage(makeUser('u2'))
  const rbErrId = rollbackSm.appendMessage(
    makeAssistant([{ type: 'text', text: 'boom' }], { stopReason: 'error' }),
  )
  rollbackSm.appendContextEdit(rbErrId, null)
  const rbInsp = inspectCommittedBranch(rollbackSm, provider)
  assert.equal(rbInsp.anchorEvidence, undefined)
  assert.equal(rbInsp.hasRewriteAfterLastAssistant, false)
  assert.deepEqual(
    rbInsp.candidates.map((c) => c.anchorEntryId),
    [rbA1Id],
  )

  // 4. Replacing assistant(toolCall) with plain text drops projectedToolCallIds and triggers pairingError on orphaned toolResult.
  const breakSm = SessionManager.create(dir, dir)
  breakSm.appendMessage(makeUser('u1'))
  const brkAId = breakSm.appendMessage(
    makeAssistant([{ type: 'toolCall', id: 'tc-brk', name: 'read', arguments: {} }], {
      stopReason: 'toolUse',
    }),
  )
  breakSm.appendMessage(makeToolResult('tc-brk', 'read', [{ type: 'text', text: 'orphan' }]))
  breakSm.appendContextEdit(brkAId, { content: [{ type: 'text', text: 'no tool call' }] })
  breakSm.appendMessage(makeUser('u2'))
  breakSm.appendMessage(makeAssistant([{ type: 'text', text: 'after orphan' }]))
  const breakInsp = inspectCommittedBranch(breakSm, provider)
  assert.equal(breakInsp.state.committedToolCallIds.has('tc-brk'), true)
  assert.equal(breakInsp.state.projectedToolCallIds.has('tc-brk'), false)
  assert.equal(breakInsp.state.projectedToolResultIds.has('tc-brk'), false)
  assert.equal(breakInsp.anchorEvidence, undefined)
  assert.equal(breakInsp.toolAnchors.length, 0)
})

test('inspectCommittedBranch tracks latest tool occurrence/batch and enforces projected tool pairing errors', (t) => {
  const dir = mkdtempSync(join(tmpdir(), 'pi-branch-tool-pairing-'))
  t.after(() => rmSync(dir, { recursive: true, force: true }))

  // 1. Reused callId x: assistant(call x) -> result(x) -> assistant(call x) -> result(x).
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

  reuseSm.appendMessage(makeToolResult('x', 'read', [{ type: 'text', text: 'r2' }]))
  const reuseDone = inspectCommittedBranch(reuseSm, provider)
  assert.equal(reuseDone.state.completedToolCallIds.has('x'), true)
  assert.equal(reuseDone.state.pendingToolCallIds.has('x'), false)
  assert.equal(reuseDone.state.projectedToolResultIds.has('x'), true)

  // 2. Duplicate toolResult, duplicate callId in batch, empty callId, stale toolResult, and out-of-order toolResults.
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
  dupCallSm.appendMessage(makeAssistant([{ type: 'text', text: 'done' }]))
  const dupCall = inspectCommittedBranch(dupCallSm, provider)
  assert.equal(dupCall.state.completedToolCallIds.has('x'), false)
  assert.equal(dupCall.state.pendingToolCallIds.has('x'), true)
  assert.equal(dupCall.state.projectedToolResultIds.has('x'), false)
  assert.equal(dupCall.anchorEvidence, undefined)
  assert.equal(dupCall.toolAnchors.length, 0)

  const emptyIdSm = SessionManager.create(dir, dir)
  emptyIdSm.appendMessage(makeUser('empty-id'))
  emptyIdSm.appendMessage(
    makeAssistant([{ type: 'toolCall', id: '', name: 'read', arguments: {} }], {
      stopReason: 'toolUse',
    }),
  )
  emptyIdSm.appendMessage(makeToolResult('', 'read', [{ type: 'text', text: 'r1' }]))
  const emptyDoneId = emptyIdSm.appendMessage(makeAssistant([{ type: 'text', text: 'done' }]))
  emptyIdSm.appendCustomEntry(CHECKPOINT_ENTRY_TYPE, makeV2Cp(emptyDoneId, 'acp-empty', 4))
  const emptyInsp = inspectCommittedBranch(emptyIdSm, provider)
  assert.equal(emptyInsp.anchorEvidence, undefined)
  assert.equal(emptyInsp.toolAnchors.length, 0)
  assert.equal(emptyInsp.candidates.length, 0)

  const staleSm = SessionManager.create(dir, dir)
  staleSm.appendMessage(makeUser('stale'))
  staleSm.appendMessage(
    makeAssistant([{ type: 'toolCall', id: 'x', name: 'read', arguments: {} }], {
      stopReason: 'toolUse',
    }),
  )
  staleSm.appendMessage(makeUser('interrupt'))
  staleSm.appendMessage(makeToolResult('x', 'read', [{ type: 'text', text: 'late' }]))
  const stale = inspectCommittedBranch(staleSm, provider)
  assert.equal(stale.state.completedToolCallIds.has('x'), false)
  assert.equal(stale.state.pendingToolCallIds.has('x'), true)
  assert.equal(stale.state.projectedToolResultIds.has('x'), false)

  const orderSm = SessionManager.create(dir, dir)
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
  orderSm.appendCustomEntry(CHECKPOINT_ENTRY_TYPE, makeV2Cp(outOfOrderDoneId, 'acp-order', 4))
  const orderInsp = inspectCommittedBranch(orderSm, provider)
  assert.equal(orderInsp.candidates.length, 0)
  assert.equal(orderInsp.anchorEvidence, undefined)
  assert.equal(orderInsp.toolAnchors.length, 0)

  // 3. Compaction boundary: kept orphaned toolResult fails pairing, while compacting past it restores clean post-compaction anchoring.
  const cmpBadSm = SessionManager.create(dir, dir)
  cmpBadSm.appendMessage(makeUser('u0'))
  cmpBadSm.appendMessage(
    makeAssistant([{ type: 'toolCall', id: 'tc-k', name: 'read', arguments: {} }], {
      stopReason: 'toolUse',
    }),
  )
  const keptOrphanTr = cmpBadSm.appendMessage(makeToolResult('tc-k', 'read', [{ type: 'text', text: 'r' }]))
  cmpBadSm.appendCompaction('summary', keptOrphanTr, 50)
  cmpBadSm.appendMessage(makeUser('u1'))
  const afterOrphanA = cmpBadSm.appendMessage(makeAssistant([{ type: 'text', text: 'a1' }]))
  cmpBadSm.appendCustomEntry(CHECKPOINT_ENTRY_TYPE, makeV2Cp(afterOrphanA, 'acp-orphan', 5))
  const cmpBadInsp = inspectCommittedBranch(cmpBadSm, provider)
  assert.equal(cmpBadInsp.anchorEvidence, undefined)
  assert.equal(cmpBadInsp.candidates.length, 0)

  const cmpCleanSm = SessionManager.create(dir, dir)
  cmpCleanSm.appendMessage(makeUser('u0'))
  cmpCleanSm.appendMessage(
    makeAssistant([{ type: 'toolCall', id: 'tc-old', name: 'read', arguments: {} }], {
      stopReason: 'toolUse',
    }),
  )
  const cleanKeptU = cmpCleanSm.appendMessage(makeUser('clean-start'))
  cmpCleanSm.appendCompaction('summary', cleanKeptU, 50)
  const cleanPostA = cmpCleanSm.appendMessage(makeAssistant([{ type: 'text', text: 'post-cmp' }]))
  cmpCleanSm.appendCustomEntry(CHECKPOINT_ENTRY_TYPE, makeV2Cp(cleanPostA, 'acp-clean-cmp', 5))
  const cmpCleanInsp = inspectCommittedBranch(cmpCleanSm, provider)
  assert.equal(cmpCleanInsp.anchorEvidence?.anchorEntryId, cleanPostA)
  assert.deepEqual(
    cmpCleanInsp.candidates.map((c) => c.anchorEntryId),
    [cleanPostA],
  )
})

test('inspectCommittedBranch trusted fork parent fallback enforces corroboration, directory, symlink, size, duplicate IDs, common chain, and label/compaction invariance', (t) => {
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
  const cp1 = makeV2Cp(a1Id, 'acp-parent', 3)
  parentSm.appendCustomEntry(CHECKPOINT_ENTRY_TYPE, cp1)
  parentSm.appendMessage(makeUser('u2'))
  const a2Id = parentSm.appendMessage(makeAssistant([{ type: 'text', text: 'a2' }]))
  parentSm.appendCustomEntry(CHECKPOINT_ENTRY_TYPE, makeV2Cp(a2Id, 'acp-parent', 6))

  const parentFile = parentSm.getSessionFile()
  assert.ok(parentFile)
  const parentBytesBefore = readFileSync(parentFile)

  // Real Pi createBranchedSession(a1Id) omits cp1 (child of a1Id) and recreates label at end.
  const reopen = SessionManager.open(parentFile, trustedDir)
  const childFile = reopen.createBranchedSession(a1Id)
  assert.ok(childFile)

  // 1. Trusted corroboration imports v2 cp1 from parent without mutating parent file or leafId.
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
  assert.equal(
    inspectCommittedBranch(reopen, provider, { forkPreviousSessionFile: otherFile }).candidates
      .length,
    0,
  )

  // 3. Parent outside trusted session dir is rejected even if header.parentSession matches.
  const outsideParent = join(untrustedDir, 'parent.jsonl')
  writeFileSync(outsideParent, parentBytesBefore)
  const outsideReopen = SessionManager.open(parentFile, trustedDir)
  outsideReopen.createBranchedSession(a1Id)
  const childEntries = outsideReopen.getEntries()
  const writeChildWithParent = (filename, id, parentPath) => {
    const outFile = join(trustedDir, filename)
    writeFileSync(
      outFile,
      [
        JSON.stringify({
          type: 'session',
          version: 3,
          id,
          timestamp: new Date().toISOString(),
          cwd: root,
          parentSession: parentPath,
        }),
        ...childEntries.map((e) => JSON.stringify(e)),
      ].join('\n') + '\n',
    )
    return SessionManager.open(outFile, trustedDir)
  }

  const outsideChildSm = writeChildWithParent('outside-child.jsonl', 'outside-child-id', outsideParent)
  assert.equal(
    inspectCommittedBranch(outsideChildSm, provider, {
      forkPreviousSessionFile: outsideParent,
    }).candidates.length,
    0,
  )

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
    const symSm = writeChildWithParent('sym-child.jsonl', 'sym-child-id', symlinkParent)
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
  const tamperedSm = writeChildWithParent('tampered-child.jsonl', 'tampered-child-id', tamperedParent)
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
  const oversizedSm = writeChildWithParent('oversized-child.jsonl', 'oversized-child-id', oversizedParent)
  assert.equal(
    inspectCommittedBranch(oversizedSm, provider, {
      forkPreviousSessionFile: oversizedParent,
    }).candidates.length,
    0,
  )

  // 7. Duplicate entry IDs in trusted fork parent file fail closed.
  const dupParentFile = join(trustedDir, 'dup-parent.jsonl')
  const parentLines = parentBytesBefore.toString('utf8').trim().split('\n')
  const a1Line = parentLines.find((line) => line.includes(`"id":"${a1Id}"`))
  assert.ok(a1Line)
  writeFileSync(dupParentFile, `${[...parentLines, a1Line].join('\n')}\n`)
  const dupChildSm = writeChildWithParent('dup-child.jsonl', 'dup-child-id', dupParentFile)
  assert.equal(
    inspectCommittedBranch(dupChildSm, provider, {
      forkPreviousSessionFile: dupParentFile,
    }).candidates.length,
    0,
  )

  // 8. Fork compaction resolves parent label with >1 child via upward path and rejects tampered firstKeptEntryId.
  const cmpParentSm = SessionManager.create(root, trustedDir)
  cmpParentSm.appendMessage(makeUser('before-label'))
  const cmpA1Id = cmpParentSm.appendMessage(makeAssistant([{ type: 'text', text: 'a1' }]))
  const lblId = cmpParentSm.appendLabelChange(cmpA1Id, 'branch-point')
  const m1Id = cmpParentSm.appendMessage(makeUser('kept-m1'))
  const aKeptId = cmpParentSm.appendMessage(makeAssistant([{ type: 'text', text: 'kept-a' }]))
  cmpParentSm.appendCompaction('summary', lblId, 100)
  cmpParentSm.appendMessage(makeUser('after-compaction'))
  const cmpA2Id = cmpParentSm.appendMessage(makeAssistant([{ type: 'text', text: 'a2' }]))
  cmpParentSm.appendCustomEntry(CHECKPOINT_ENTRY_TYPE, makeV2Cp(cmpA2Id, 'acp-post-cmp', 9))
  cmpParentSm.branch(lblId)
  cmpParentSm.appendMessage(makeUser('sibling-under-label'))

  const cmpParentFile = cmpParentSm.getSessionFile()
  assert.ok(cmpParentFile)
  const cmpReopen = SessionManager.open(cmpParentFile, trustedDir)
  const cmpChildFile = cmpReopen.createBranchedSession(cmpA2Id)
  assert.ok(cmpChildFile)
  const childCompaction = cmpReopen.getBranch().find((e) => e.type === 'compaction')
  assert.equal(childCompaction?.firstKeptEntryId, m1Id)

  const forked = inspectCommittedBranch(cmpReopen, provider, {
    forkPreviousSessionFile: cmpParentFile,
  })
  assert.deepEqual(
    forked.candidates.map((c) => [c.acpSessionId, c.anchorEntryId]),
    [['acp-post-cmp', cmpA2Id]],
  )

  const cmpChildLines = readFileSync(cmpChildFile, 'utf8').trim().split('\n')
  const badChildFile = join(trustedDir, 'bad-cmp-child.jsonl')
  writeFileSync(
    badChildFile,
    `${cmpChildLines
      .map((line) =>
        line.includes('"type":"compaction"')
          ? line.replace(`"firstKeptEntryId":"${m1Id}"`, `"firstKeptEntryId":"${aKeptId}"`)
          : line,
      )
      .join('\n')}\n`,
  )
  const badChildSm = SessionManager.open(badChildFile, trustedDir)
  assert.equal(
    inspectCommittedBranch(badChildSm, provider, {
      forkPreviousSessionFile: cmpParentFile,
    }).candidates.length,
    0,
  )
})

test('checkpointDedupKey canonicalizes knownTools and resists collisions across wirePrefixKeys, batchToolCallIds, and metadata fields', () => {
  const baseCp = makeV2Cp('a1', 'acp-1', 2, {
    wirePrefixKeys: ['msg:a', 'own:b,c'],
    knownTools: { b: '2', a: '1' },
    model: 'gemini-4-argon',
    effort: 'high',
  })

  // Key order in knownTools is canonicalized.
  assert.equal(
    checkpointDedupKey(baseCp, 'a1'),
    checkpointDedupKey({ ...baseCp, knownTools: { a: '1', b: '2' } }, 'a1'),
  )
  assert.notEqual(
    checkpointDedupKey(baseCp, 'a1'),
    checkpointDedupKey({ ...baseCp, knownTools: { a: '1', b: '3' } }, 'a1'),
  )

  // wirePrefixKeys boundary splits, reordering, and value edits never collide.
  assert.notEqual(
    checkpointDedupKey(baseCp, 'a1'),
    checkpointDedupKey({ ...baseCp, wirePrefixKeys: ['msg:a,own:b', 'c'] }, 'a1'),
  )
  assert.notEqual(
    checkpointDedupKey(baseCp, 'a1'),
    checkpointDedupKey({ ...baseCp, wirePrefixKeys: ['own:b,c', 'msg:a'] }, 'a1'),
  )
  assert.notEqual(
    checkpointDedupKey(baseCp, 'a1'),
    checkpointDedupKey({ ...baseCp, wirePrefixKeys: ['msg:a', 'own:b,c', 'msg:d'] }, 'a1'),
  )

  // Metadata fields and embedded NUL characters never collide.
  assert.notEqual(
    checkpointDedupKey(baseCp, 'a1'),
    checkpointDedupKey({ ...baseCp, hasHistory: true }, 'a1'),
  )
  assert.notEqual(
    checkpointDedupKey(baseCp, 'a1'),
    checkpointDedupKey({ ...baseCp, model: 'gemini-4-argon\0high', effort: undefined }, 'a1'),
  )
  assert.notEqual(
    checkpointDedupKey(baseCp, 'a1'),
    checkpointDedupKey({ ...baseCp, effort: 'low' }, 'a1'),
  )

  // SessionRecoveryRef distinguishes batchToolCallIds order/boundaries, piSessionId, compactionId, and checkpoint vs ref.
  const baseRef = makeV2Ref('pi-1', 'tr1', ['tc-1', 'tc-2'], 'acp-1', 2, {
    wirePrefixKeys: baseCp.wirePrefixKeys,
    knownTools: baseCp.knownTools,
    model: baseCp.model,
    effort: baseCp.effort,
    compactionId: 'cmp-1',
  })
  assert.notEqual(checkpointDedupKey(baseCp, 'tr1'), checkpointDedupKey(baseRef, 'tr1'))
  assert.notEqual(
    checkpointDedupKey(baseRef, 'tr1'),
    checkpointDedupKey({ ...baseRef, batchToolCallIds: ['tc-2', 'tc-1'] }, 'tr1'),
  )
  assert.notEqual(
    checkpointDedupKey(baseRef, 'tr1'),
    checkpointDedupKey({ ...baseRef, batchToolCallIds: ['tc-1,tc-2'] }, 'tr1'),
  )
  assert.notEqual(
    checkpointDedupKey(baseRef, 'tr1'),
    checkpointDedupKey({ ...baseRef, piSessionId: 'pi-2' }, 'tr1'),
  )
  assert.notEqual(
    checkpointDedupKey(baseRef, 'tr1'),
    checkpointDedupKey({ ...baseRef, compactionId: 'cmp-2' }, 'tr1'),
  )
  assert.notEqual(
    checkpointDedupKey(baseRef, 'tr1'),
    checkpointDedupKey({ ...baseRef, compactionId: undefined }, 'tr1'),
  )
})
