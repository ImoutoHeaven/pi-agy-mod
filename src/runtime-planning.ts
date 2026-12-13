import type { AcpConfigOption } from './acp-process.ts'
import {
  checkpointDedupKey,
  type BranchInspection,
  type CleanAnchorEvidence,
  type CommittedBranchState,
  type ToolAnchorEvidence,
} from './branch.ts'
import {
  findConfigOption,
  ModelCatalog,
  nearestEffort,
  offeredEffortsFrom,
} from './catalog.ts'
import type { Effort } from './config.ts'
import {
  textOf,
  trailingToolBatchIds,
  wireAnswerKey,
  wireMessageKey,
  type AcpPromptBlock,
  type MatchedPrefixOnly,
  type PrefixMatchResult,
  type WireMatchCandidate,
} from './history.ts'
import type { BridgeTool } from './mcp-bridge.ts'
import {
  LlmError,
  type ContentBlock,
  type RequestMessage,
} from './protocol.ts'
import type {
  PrefixSnapshot,
  SessionCheckpoint,
  SessionRecoveryRef,
} from './runtime-checkpoint.ts'
import type {
  ExpectedImageContent,
  ExpectedToolCallProof,
  SessionCursors,
  TruncateSessionCursors,
} from './session-db.ts'
import { digest, isCaseInsensitiveSessionPlatform, sameSessionName } from './util.ts'

export interface SnapshotSessionInfo {
  readonly advertisedTools: readonly BridgeTool[]
  readonly knownTools: ReadonlyMap<string, string>
  readonly hasHistory: boolean
  readonly model?: string
  readonly effort?: Effort
}

export interface ParkedCallWireInfo {
  readonly name: string
  readonly arguments: Record<string, unknown>
  readonly wireName?: string
  readonly wireArguments?: Record<string, unknown>
}

export interface RecoveryCandidate {
  readonly kind:
    | 'live_fast'
    | 'live_rollback'
    | 'dormant_resume'
    | 'dormant_rollback'
    | 'clean_checkpoint'
    | 'branch_checkpoint'
    | 'recovery_ref'
    | 'verified_tool_snapshot'
  readonly rank: 0 | 1 | 2 | 3
  readonly expectedCoveredCount: number
  readonly systemHash: string
  readonly acpSessionId: string
  readonly cursors: TruncateSessionCursors
  readonly getMatchCandidate: () => WireMatchCandidate | undefined
  readonly snapshotSource:
    | PrefixSnapshot
    | SessionCheckpoint
    | SessionRecoveryRef
  readonly trajectoryDigest?: string
  /** Set for unpersisted in-memory PrefixSnapshot candidates; persisted and sidecar-backed candidates load from .tools.json. */
  readonly advertisedTools?: readonly BridgeTool[]
  readonly toolsDigest: string
  readonly knownTools: Readonly<Record<string, string>>
  readonly model?: string
  readonly effort?: Effort
  readonly hasHistory: boolean
  readonly metaFloorIdx: number | null
  readonly precomputedMatch?: MatchedPrefixOnly
}

export function hasSessionName(
  set: ReadonlySet<string>,
  targetSid: string,
): boolean {
  if (set.has(targetSid)) return true
  if (isCaseInsensitiveSessionPlatform()) {
    for (const entry of set) {
      if (sameSessionName(entry, targetSid)) return true
    }
  }
  return false
}

export function hasImageBlock(blocks: readonly AcpPromptBlock[]): boolean {
  return blocks.some((b) => b.type === 'image')
}

export function hasSendablePromptContent(
  blocks: readonly AcpPromptBlock[],
): boolean {
  return blocks.some(
    (b) =>
      b.type === 'image' || (b.type === 'text' && b.text.trim().length > 0),
  )
}

export function assertSendableBlocks(
  blocks: readonly AcpPromptBlock[],
  supportsImages: boolean,
): void {
  if (!hasSendablePromptContent(blocks)) {
    throw new LlmError(
      'Request has no prompt content or tool continuation to send.',
      'INVALID_REQUEST',
      { kind: 'empty_request', disposition: 'permanent' },
    )
  }
  if (!supportsImages && hasImageBlock(blocks)) {
    throw new LlmError(
      'Target model does not support image input required by the prompt.',
      'INVALID_REQUEST',
      { kind: 'invalid_image', disposition: 'permanent' },
    )
  }
}

export function cursorsMatchBoundary(
  expected: TruncateSessionCursors | undefined,
  actual: SessionCursors | null,
  dbPathKind: 'ok' | 'missing' | 'invalid',
): boolean {
  if (expected === undefined) return true
  if (expected.lastStepIdx >= 0) {
    return (
      dbPathKind === 'ok' &&
      actual !== null &&
      actual.lastStepIdx === expected.lastStepIdx &&
      actual.nextMetaIdx - 1 === expected.lastGenMetaIdx &&
      actual.lastExecMetaIdx === expected.lastExecMetaIdx
    )
  }
  if (dbPathKind === 'invalid') return false
  return (
    actual === null ||
    (actual.lastStepIdx === -1 &&
      actual.nextMetaIdx - 1 === -1 &&
      actual.lastExecMetaIdx === -1)
  )
}

export function extractExpectedImages(
  content: readonly ContentBlock[],
): ExpectedImageContent[] {
  return content
    .filter(
      (b): b is Extract<ContentBlock, { type: 'image' }> => b.type === 'image',
    )
    .map((b) => ({ data: b.data, mimeType: b.mimeType }))
}

export function buildExpectedToolCallProofs(
  calls: readonly ParkedCallWireInfo[],
  toolResults: readonly Extract<RequestMessage, { role: 'tool' }>[],
  wireResultTexts?: readonly (string | undefined)[],
): ExpectedToolCallProof[] {
  return calls.map((c, idx) => {
    const tr = toolResults[idx]!
    return {
      name: c.wireName ?? c.name,
      argumentsJson: JSON.stringify(c.wireArguments ?? c.arguments),
      isError: tr.isError === true,
      expectedResultText: wireResultTexts?.[idx] ?? textOf(tr.content),
      expectedResultImages: extractExpectedImages(tr.content),
    }
  })
}

export function finalizePrefixSnapshot(params: {
  readonly base?: PrefixSnapshot
  readonly acpSessionId: string
  readonly cursors: TruncateSessionCursors
  readonly systemHash?: string
  readonly wirePrefixKeys?: readonly string[]
  readonly pendingAnswer?: { readonly text: string; readonly provider: string }
  readonly batchToolCallIds?: readonly string[]
  readonly compactionId?: string
  readonly anchorEntryId?: string
  readonly trajectoryDigest?: string
  readonly session: SnapshotSessionInfo
  readonly knownToolsOverride?: Readonly<Record<string, string>>
}): PrefixSnapshot {
  const { base, session, knownToolsOverride } = params
  const systemHash = params.systemHash ?? base!.systemHash
  const wirePrefixKeys = params.wirePrefixKeys ?? base!.wirePrefixKeys
  const pendingAnswer = params.pendingAnswer ?? base?.pendingAnswer
  const batchToolCallIds = params.batchToolCallIds ?? base?.batchToolCallIds
  const compactionId = params.compactionId ?? base?.compactionId
  const anchorEntryId = params.anchorEntryId ?? base?.anchorEntryId
  const trajectoryDigest = params.trajectoryDigest ?? base?.trajectoryDigest
  return {
    acpSessionId: params.acpSessionId,
    cursors: { ...params.cursors },
    systemHash,
    wirePrefixKeys: [...wirePrefixKeys],
    ...(pendingAnswer !== undefined ? { pendingAnswer } : {}),
    ...(batchToolCallIds !== undefined
      ? { batchToolCallIds: [...batchToolCallIds] }
      : {}),
    ...(compactionId !== undefined ? { compactionId } : {}),
    ...(anchorEntryId !== undefined ? { anchorEntryId } : {}),
    ...(trajectoryDigest !== undefined ? { trajectoryDigest } : {}),
    advertisedTools: session.advertisedTools,
    toolsDigest: digest(session.advertisedTools),
    knownTools:
      knownToolsOverride !== undefined
        ? { ...knownToolsOverride }
        : Object.fromEntries(session.knownTools),
    hasHistory: session.hasHistory,
    ...(session.model !== undefined ? { model: session.model } : {}),
    ...(session.effort !== undefined ? { effort: session.effort } : {}),
  }
}

export function buildPrefixSnapshot(params: {
  readonly acpSessionId: string
  readonly cursors: TruncateSessionCursors
  readonly systemHash: string
  readonly messages: readonly RequestMessage[]
  readonly coveredCount: number
  readonly provider: string
  readonly pendingAnswer?: { readonly text: string; readonly provider: string }
  readonly compactionId?: string
  readonly anchorEntryId?: string
  readonly trajectoryDigest?: string
  readonly session: SnapshotSessionInfo
  readonly knownToolsOverride?: Readonly<Record<string, string>>
}): PrefixSnapshot {
  const {
    acpSessionId,
    cursors,
    systemHash,
    messages,
    coveredCount,
    provider,
    pendingAnswer,
    compactionId,
    anchorEntryId,
    trajectoryDigest,
    session,
    knownToolsOverride,
  } = params
  const coveredSlice = messages.slice(0, coveredCount)
  const wirePrefixKeys = coveredSlice.map((m) => wireMessageKey(m, provider))
  const batchToolCallIds =
    pendingAnswer === undefined
      ? trailingToolBatchIds(coveredSlice)
      : undefined
  return finalizePrefixSnapshot({
    acpSessionId,
    cursors,
    systemHash,
    wirePrefixKeys,
    pendingAnswer,
    batchToolCallIds,
    compactionId,
    anchorEntryId,
    trajectoryDigest,
    session,
    knownToolsOverride,
  })
}

export function buildInstalledSnapshot(
  session: SnapshotSessionInfo & { readonly sessionId: string },
  cand: {
    readonly cursors: TruncateSessionCursors
    readonly snapshotSource:
      | PrefixSnapshot
      | SessionCheckpoint
      | SessionRecoveryRef
    readonly match: PrefixMatchResult
  },
  systemHash: string,
  trajectoryDigest: string | undefined,
  messages: readonly RequestMessage[],
  provider: string,
  compactionId?: string,
): PrefixSnapshot {
  const src = cand.snapshotSource
  if (!('version' in src)) {
    const coveredSlice = messages.slice(0, cand.match.coveredCount)
    const batchToolCallIds =
      src.pendingAnswer === undefined
        ? (src.batchToolCallIds ?? trailingToolBatchIds(coveredSlice))
        : undefined
    return finalizePrefixSnapshot({
      base: src,
      acpSessionId: session.sessionId,
      cursors: cand.cursors,
      ...(batchToolCallIds !== undefined ? { batchToolCallIds } : {}),
      ...(src.compactionId !== undefined ? { compactionId: src.compactionId } : {}),
      trajectoryDigest,
      session,
    })
  }
  const isRecoveryRef = 'batchToolCallIds' in src
  return buildPrefixSnapshot({
    acpSessionId: session.sessionId,
    cursors: cand.cursors,
    systemHash,
    messages,
    coveredCount: cand.match.coveredCount,
    provider,
    ...(!isRecoveryRef ? { anchorEntryId: src.anchorEntryId } : {}),
    ...(isRecoveryRef
      ? src.compactionId !== undefined
        ? { compactionId: src.compactionId }
        : {}
      : compactionId !== undefined
        ? { compactionId }
        : {}),
    ...(trajectoryDigest !== undefined ? { trajectoryDigest } : {}),
    session,
  })
}

export function evaluateParkedBranchValidity(
  handoff: {
    readonly callIds: readonly string[]
    readonly compactionId?: string
    readonly branchLeafId: string | null
  },
  branchState: CommittedBranchState | undefined,
): { readonly valid: boolean; readonly completedOnBranch: boolean } {
  if (branchState === undefined) {
    return { valid: true, completedOnBranch: false }
  }
  const allCommitted = handoff.callIds.every((id) =>
    branchState.committedToolCallIds.has(id),
  )
  const anyCommitted = handoff.callIds.some((id) =>
    branchState.committedToolCallIds.has(id),
  )
  const allCompleted = handoff.callIds.every((id) =>
    branchState.completedToolCallIds.has(id),
  )
  const anyCompleted = handoff.callIds.some((id) =>
    branchState.completedToolCallIds.has(id),
  )
  const allProjectedCalls = handoff.callIds.every((id) =>
    branchState.projectedToolCallIds.has(id),
  )
  const anyProjectedCall = handoff.callIds.some((id) =>
    branchState.projectedToolCallIds.has(id),
  )
  const allProjectedResults = handoff.callIds.every((id) =>
    branchState.projectedToolResultIds.has(id),
  )
  const anyProjectedResult = handoff.callIds.some((id) =>
    branchState.projectedToolResultIds.has(id),
  )
  const compactionChanged = handoff.compactionId !== branchState.compactionId
  const branchSwitched =
    handoff.branchLeafId !== null &&
    branchState.leafId !== handoff.branchLeafId &&
    !branchState.branchEntryIds.includes(handoff.branchLeafId)
  const completedLeftProjection =
    allCommitted &&
    allCompleted &&
    (compactionChanged || !allProjectedCalls || !allProjectedResults)
  const inheritedHalf =
    (anyCommitted && !allCommitted) ||
    (anyCompleted && !allCompleted) ||
    (anyProjectedCall && !allProjectedCalls) ||
    (anyProjectedResult && !allProjectedResults) ||
    (allCommitted &&
      !allCompleted &&
      branchState.leafId !== handoff.branchLeafId)
  const uncompletedCompacted = compactionChanged && !allCompleted
  return {
    valid: !(
      branchSwitched ||
      completedLeftProjection ||
      inheritedHalf ||
      uncompletedCompacted
    ),
    completedOnBranch: allCommitted && allCompleted,
  }
}

export function resolveEffectiveEffort(
  catalog: ModelCatalog,
  defaultEffort: Effort,
  model: string,
  requestedEffort: Effort | undefined,
  configOptions: readonly AcpConfigOption[],
  sessionEffort: Effort | undefined,
): { readonly selectable: boolean; readonly effort: Effort | undefined } {
  const catalogEfforts = catalog.effortsFor(model)
  const sessionEfforts =
    offeredEffortsFrom(findConfigOption(configOptions, 'thought_level')) ?? []
  const offered = catalogEfforts.length > 0 ? catalogEfforts : sessionEfforts
  if (!catalog.supportsEffortSelection(model) || offered.length === 0) {
    return {
      selectable: false,
      effort: catalog.fixedEffort(model) ?? sessionEffort,
    }
  }
  const desired = requestedEffort ?? defaultEffort
  return {
    selectable: true,
    effort: nearestEffort(desired, offered),
  }
}

export function verifySessionEffectiveConfig(
  catalog: ModelCatalog,
  defaultEffort: Effort,
  sessionModel: string | undefined,
  sessionEffort: Effort | undefined,
  configOptions: readonly AcpConfigOption[],
  model: string,
  requestedEffort: Effort | undefined,
): Effort {
  if (sessionModel !== model) {
    throw new LlmError(
      `Antigravity ACP session model mismatch: expected ${model}, got ${sessionModel ?? 'unset'}.`,
      'INVALID_REQUEST',
      { kind: 'invalid_request', disposition: 'permanent' },
    )
  }
  const resolved = resolveEffectiveEffort(
    catalog,
    defaultEffort,
    model,
    requestedEffort,
    configOptions,
    sessionEffort,
  )
  if (
    resolved.selectable &&
    resolved.effort !== undefined &&
    sessionEffort !== resolved.effort
  ) {
    throw new LlmError(
      `Antigravity ACP session effort mismatch: expected ${resolved.effort}, got ${sessionEffort ?? 'unset'}.`,
      'INVALID_REQUEST',
      { kind: 'invalid_request', disposition: 'permanent' },
    )
  }
  return resolved.effort ?? defaultEffort
}

export function parkedSessionMatchesConfig(
  catalog: ModelCatalog,
  defaultEffort: Effort,
  parkedSession: {
    readonly model: string | undefined
    readonly effort: Effort | undefined
    readonly configOptions: readonly AcpConfigOption[]
  },
  handoff: {
    readonly model: string
    readonly effort: Effort | undefined
    readonly effortSelectable: boolean
  },
  requestedModel: string,
  requestedEffort: Effort | undefined,
): boolean {
  if (
    requestedModel !== handoff.model ||
    parkedSession.model !== requestedModel
  ) {
    return false
  }
  const effectiveEffort = resolveEffectiveEffort(
    catalog,
    defaultEffort,
    requestedModel,
    requestedEffort,
    parkedSession.configOptions,
    parkedSession.effort,
  )
  if (effectiveEffort.selectable !== handoff.effortSelectable) {
    return false
  }
  if (
    effectiveEffort.selectable &&
    (effectiveEffort.effort !== handoff.effort ||
      parkedSession.effort !== effectiveEffort.effort)
  ) {
    return false
  }
  return true
}

export function buildCleanCheckpoint(params: {
  readonly snapshot: PrefixSnapshot
  readonly anchor: CleanAnchorEvidence
  readonly provider: string
}): SessionCheckpoint | undefined {
  const { snapshot, anchor, provider } = params
  if (
    snapshot.cursors.lastStepIdx < 0 ||
    snapshot.pendingAnswer === undefined ||
    snapshot.trajectoryDigest === undefined ||
    anchor.anchorEntryId.length === 0 ||
    anchor.answerHasImage ||
    anchor.answerText.trim().length === 0 ||
    anchor.answerText.trim() !== snapshot.pendingAnswer.text.trim()
  ) {
    return undefined
  }
  if (
    snapshot.anchorEntryId !== undefined &&
    snapshot.anchorEntryId !== anchor.anchorEntryId
  ) {
    return undefined
  }
  const answerKey = wireAnswerKey(snapshot.pendingAnswer, provider)
  return {
    version: 2,
    acpSessionId: snapshot.acpSessionId,
    lastStepIdx: snapshot.cursors.lastStepIdx,
    lastGenMetaIdx: snapshot.cursors.lastGenMetaIdx,
    lastExecMetaIdx: snapshot.cursors.lastExecMetaIdx,
    anchorEntryId: anchor.anchorEntryId,
    systemHash: snapshot.systemHash,
    wirePrefixKeys: [...snapshot.wirePrefixKeys, answerKey],
    toolsDigest: snapshot.toolsDigest,
    knownTools: { ...snapshot.knownTools },
    trajectoryDigest: snapshot.trajectoryDigest,
    hasHistory: snapshot.hasHistory,
    ...(snapshot.model !== undefined ? { model: snapshot.model } : {}),
    ...(snapshot.effort !== undefined ? { effort: snapshot.effort } : {}),
  }
}

export function findMatchingRecoveryToolAnchor(
  snap: PrefixSnapshot,
  inspection: BranchInspection,
  branchState: CommittedBranchState | undefined,
): ToolAnchorEvidence | undefined {
  const batchIds = snap.batchToolCallIds
  if (
    batchIds === undefined ||
    batchIds.length === 0 ||
    snap.wirePrefixKeys.length < 2 ||
    snap.trajectoryDigest === undefined ||
    (snap.compactionId ?? undefined) !== inspection.state.compactionId
  ) {
    return undefined
  }
  for (const toolAnchor of inspection.toolAnchors) {
    if (
      (toolAnchor.compactionId ?? undefined) !== (snap.compactionId ?? undefined)
    ) {
      continue
    }
    if (
      branchState !== undefined &&
      ((toolAnchor.leafId !== null &&
        branchState.leafId !== toolAnchor.leafId) ||
        !branchState.branchEntryIds.includes(toolAnchor.anchorEntryId) ||
        (branchState.compactionId ?? undefined) !==
          (toolAnchor.compactionId ?? undefined))
    ) {
      continue
    }
    if (
      toolAnchor.batchToolCallIds.length === batchIds.length &&
      toolAnchor.batchToolCallIds.every((id, idx) => id === batchIds[idx])
    ) {
      return toolAnchor
    }
  }
  return undefined
}

export function buildSessionRecoveryRef(params: {
  readonly piSessionId: string
  readonly snap: PrefixSnapshot
  readonly matchedAnchor: ToolAnchorEvidence
}): SessionRecoveryRef {
  const { piSessionId, snap, matchedAnchor } = params
  return {
    version: 2,
    piSessionId,
    acpSessionId: snap.acpSessionId,
    lastStepIdx: snap.cursors.lastStepIdx,
    lastGenMetaIdx: snap.cursors.lastGenMetaIdx,
    lastExecMetaIdx: snap.cursors.lastExecMetaIdx,
    ...(matchedAnchor.compactionId !== undefined
      ? { compactionId: matchedAnchor.compactionId }
      : {}),
    anchorEntryId: matchedAnchor.anchorEntryId,
    batchToolCallIds: [...matchedAnchor.batchToolCallIds],
    systemHash: snap.systemHash,
    wirePrefixKeys: [...snap.wirePrefixKeys],
    toolsDigest: snap.toolsDigest,
    knownTools: { ...snap.knownTools },
    trajectoryDigest: snap.trajectoryDigest!,
    hasHistory: snap.hasHistory,
    ...(snap.model !== undefined ? { model: snap.model } : {}),
    ...(snap.effort !== undefined ? { effort: snap.effort } : {}),
  }
}

export function snapshotWireMatchCandidate(
  snap: PrefixSnapshot,
): WireMatchCandidate {
  return {
    systemHash: snap.systemHash,
    wirePrefixKeys: snap.wirePrefixKeys,
    ...(snap.pendingAnswer !== undefined
      ? { pendingAnswer: snap.pendingAnswer }
      : {}),
    checkpointHasHistory: snap.hasHistory,
  }
}

export function collectAndSortRecoveryCandidates(params: {
  readonly branchState: CommittedBranchState | undefined
  readonly liveCandidate?: {
    readonly acpSessionId: string
    readonly snapshot: PrefixSnapshot
    readonly dirty: boolean
    readonly metaFloorIdx: number | null
    readonly precomputedMatch?: MatchedPrefixOnly
  }
  readonly resumableCandidate?: {
    readonly snapshot: PrefixSnapshot
    readonly dirty: boolean
    readonly metaFloorIdx: number | null
  }
  readonly lastCleanCheckpoint?: SessionCheckpoint
  readonly lastCleanSnapshot?: PrefixSnapshot
  readonly verifiedToolSnapshot?: PrefixSnapshot
  readonly poisonedSignature: boolean
  readonly poisonedSids: ReadonlySet<string>
  readonly excludedSids: ReadonlySet<string>
  readonly canTruncateInPlace: (acpSessionId: string) => boolean
}): RecoveryCandidate[] {
  const {
    branchState,
    liveCandidate,
    resumableCandidate,
    lastCleanCheckpoint,
    lastCleanSnapshot,
    verifiedToolSnapshot,
    poisonedSignature,
    poisonedSids,
    excludedSids,
    canTruncateInPlace,
  } = params

  const rawCandidates: RecoveryCandidate[] = []
  const seenCheckpointKeys = new Set<string>()
  const addPersistedCandidate = (
    cp: SessionCheckpoint | SessionRecoveryRef,
    kind: 'clean_checkpoint' | 'branch_checkpoint' | 'recovery_ref',
  ) => {
    if (poisonedSids.has(cp.acpSessionId)) {
      return
    }
    const dedupKey = checkpointDedupKey(cp, cp.anchorEntryId)
    if (seenCheckpointKeys.has(dedupKey)) return
    seenCheckpointKeys.add(dedupKey)
    rawCandidates.push({
      kind,
      rank: 3,
      expectedCoveredCount: cp.wirePrefixKeys.length,
      systemHash: cp.systemHash,
      acpSessionId: cp.acpSessionId,
      cursors: {
        lastStepIdx: cp.lastStepIdx,
        lastGenMetaIdx: cp.lastGenMetaIdx,
        lastExecMetaIdx: cp.lastExecMetaIdx,
      },
      getMatchCandidate: () => ({
        systemHash: cp.systemHash,
        wirePrefixKeys: cp.wirePrefixKeys,
        checkpointHasHistory: cp.hasHistory,
      }),
      snapshotSource: cp,
      trajectoryDigest: cp.trajectoryDigest,
      toolsDigest: cp.toolsDigest,
      knownTools: cp.knownTools,
      model: cp.model,
      effort: cp.effort,
      hasHistory: cp.hasHistory,
      metaFloorIdx: cp.lastGenMetaIdx + 1,
    })
  }

  if (liveCandidate !== undefined) {
    const snap = liveCandidate.snapshot
    const isLiveFast = !liveCandidate.dirty
    const rank: 0 | 2 | 3 = isLiveFast
      ? 0
      : canTruncateInPlace(snap.acpSessionId)
        ? 2
        : 3
    rawCandidates.push({
      kind: isLiveFast ? 'live_fast' : 'live_rollback',
      rank,
      expectedCoveredCount:
        snap.wirePrefixKeys.length + (snap.pendingAnswer !== undefined ? 1 : 0),
      systemHash: snap.systemHash,
      acpSessionId: snap.acpSessionId,
      cursors: snap.cursors,
      getMatchCandidate: () => snapshotWireMatchCandidate(snap),
      snapshotSource: snap,
      ...(snap.trajectoryDigest !== undefined
        ? { trajectoryDigest: snap.trajectoryDigest }
        : {}),
      advertisedTools: snap.advertisedTools,
      toolsDigest: snap.toolsDigest,
      knownTools: snap.knownTools,
      model: snap.model,
      effort: snap.effort,
      hasHistory: snap.hasHistory,
      metaFloorIdx: liveCandidate.metaFloorIdx,
      ...(isLiveFast && liveCandidate.precomputedMatch !== undefined
        ? { precomputedMatch: liveCandidate.precomputedMatch }
        : {}),
    })
  }

  if (resumableCandidate !== undefined) {
    const snap = resumableCandidate.snapshot
    const isDirect = !resumableCandidate.dirty
    const rank: 1 | 2 | 3 = isDirect
      ? 1
      : canTruncateInPlace(snap.acpSessionId)
        ? 2
        : 3
    rawCandidates.push({
      kind: isDirect ? 'dormant_resume' : 'dormant_rollback',
      rank,
      expectedCoveredCount:
        snap.wirePrefixKeys.length + (snap.pendingAnswer !== undefined ? 1 : 0),
      systemHash: snap.systemHash,
      acpSessionId: snap.acpSessionId,
      cursors: snap.cursors,
      getMatchCandidate: () => snapshotWireMatchCandidate(snap),
      snapshotSource: snap,
      ...(snap.trajectoryDigest !== undefined
        ? { trajectoryDigest: snap.trajectoryDigest }
        : {}),
      advertisedTools: snap.advertisedTools,
      toolsDigest: snap.toolsDigest,
      knownTools: snap.knownTools,
      model: snap.model,
      effort: snap.effort,
      hasHistory: snap.hasHistory,
      metaFloorIdx: resumableCandidate.metaFloorIdx,
    })
  }

  if (branchState !== undefined) {
    for (const cp of branchState.candidates) {
      addPersistedCandidate(cp, 'branch_checkpoint')
    }
    for (const ref of branchState.recoveryRefs ?? []) {
      addPersistedCandidate(ref, 'recovery_ref')
    }
  }
  if (!poisonedSignature && lastCleanCheckpoint !== undefined) {
    addPersistedCandidate(lastCleanCheckpoint, 'clean_checkpoint')
  }
  if (
    !poisonedSignature &&
    lastCleanSnapshot !== undefined &&
    !poisonedSids.has(lastCleanSnapshot.acpSessionId) &&
    lastCleanSnapshot.cursors.lastStepIdx >= 0 &&
    lastCleanSnapshot.trajectoryDigest !== undefined
  ) {
    const matchesConfirmedCheckpoint =
      lastCleanCheckpoint !== undefined &&
      lastCleanCheckpoint.acpSessionId === lastCleanSnapshot.acpSessionId &&
      lastCleanCheckpoint.lastStepIdx ===
        lastCleanSnapshot.cursors.lastStepIdx &&
      lastCleanCheckpoint.lastGenMetaIdx ===
        lastCleanSnapshot.cursors.lastGenMetaIdx &&
      lastCleanCheckpoint.lastExecMetaIdx ===
        lastCleanSnapshot.cursors.lastExecMetaIdx
    if (!matchesConfirmedCheckpoint) {
      rawCandidates.push({
        kind: 'clean_checkpoint',
        rank: 3,
        expectedCoveredCount:
          lastCleanSnapshot.wirePrefixKeys.length +
          (lastCleanSnapshot.pendingAnswer !== undefined ? 1 : 0),
        systemHash: lastCleanSnapshot.systemHash,
        acpSessionId: lastCleanSnapshot.acpSessionId,
        cursors: lastCleanSnapshot.cursors,
        getMatchCandidate: () => snapshotWireMatchCandidate(lastCleanSnapshot),
        snapshotSource: lastCleanSnapshot,
        trajectoryDigest: lastCleanSnapshot.trajectoryDigest,
        advertisedTools: lastCleanSnapshot.advertisedTools,
        toolsDigest: lastCleanSnapshot.toolsDigest,
        knownTools: lastCleanSnapshot.knownTools,
        model: lastCleanSnapshot.model,
        effort: lastCleanSnapshot.effort,
        hasHistory: lastCleanSnapshot.hasHistory,
        metaFloorIdx: lastCleanSnapshot.cursors.lastGenMetaIdx + 1,
      })
    }
  }
  if (
    !poisonedSignature &&
    verifiedToolSnapshot !== undefined &&
    !poisonedSids.has(verifiedToolSnapshot.acpSessionId) &&
    !excludedSids.has(verifiedToolSnapshot.acpSessionId)
  ) {
    const toolSnap = verifiedToolSnapshot
    if (
      toolSnap.cursors.lastStepIdx >= 0 &&
      toolSnap.wirePrefixKeys.length >= 2 &&
      toolSnap.pendingAnswer === undefined &&
      toolSnap.batchToolCallIds !== undefined &&
      toolSnap.batchToolCallIds.length > 0 &&
      toolSnap.trajectoryDigest !== undefined
    ) {
      rawCandidates.push({
        kind: 'verified_tool_snapshot',
        rank: 3,
        expectedCoveredCount: toolSnap.wirePrefixKeys.length,
        systemHash: toolSnap.systemHash,
        acpSessionId: toolSnap.acpSessionId,
        cursors: toolSnap.cursors,
        getMatchCandidate: () => {
          if (branchState !== undefined) {
            if (
              (toolSnap.compactionId ?? undefined) !==
                branchState.compactionId ||
              !toolSnap.batchToolCallIds!.every(
                (id) =>
                  branchState.projectedToolCallIds.has(id) &&
                  branchState.projectedToolResultIds.has(id),
              )
            ) {
              return undefined
            }
          }
          return {
            systemHash: toolSnap.systemHash,
            wirePrefixKeys: toolSnap.wirePrefixKeys,
            checkpointHasHistory: toolSnap.hasHistory,
          }
        },
        snapshotSource: toolSnap,
        trajectoryDigest: toolSnap.trajectoryDigest,
        toolsDigest: toolSnap.toolsDigest,
        knownTools: toolSnap.knownTools,
        model: toolSnap.model,
        effort: toolSnap.effort,
        hasHistory: toolSnap.hasHistory,
        metaFloorIdx: toolSnap.cursors.lastGenMetaIdx + 1,
      })
    }
  }

  // Order by exact known coverage and rank before matching so we only match
  // and verify candidates lazily until the highest-priority valid source wins.
  rawCandidates.sort((a, b) => {
    if (b.expectedCoveredCount !== a.expectedCoveredCount) {
      return b.expectedCoveredCount - a.expectedCoveredCount
    }
    return a.rank - b.rank
  })
  return rawCandidates
}
