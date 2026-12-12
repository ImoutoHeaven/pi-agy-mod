import type { AcpConfigOption } from './acp-process.ts'
import {
  checkpointDedupKey,
  type BranchInspection,
  type CheckpointAnchorEvidence,
  type CommittedBranchState,
} from './branch.ts'
import {
  findConfigOption,
  ModelCatalog,
  nearestEffort,
  offeredEffortsFrom,
} from './catalog.ts'
import type { Effort } from './config.ts'
import {
  computeBranchPayloadDigest,
  computeCheckpointProjectionDigest,
  inputPrompt,
  isOwnProviderAssistant,
  messagePrefixKey,
  prefixContentKey,
  replayPrompt,
  splitTrailingInput,
  textOf,
  type AcpPromptBlock,
  type MatchedPrefixOnly,
  type PrefixKeyMode,
  type PrefixMatchCandidate,
  type PrefixMatchResult,
} from './history.ts'
import type { BridgeTool } from './mcp-bridge.ts'
import {
  LlmError,
  type ContentBlock,
  type RequestMessage,
} from './protocol.ts'
import {
  type PrefixSnapshot,
  type SessionCheckpoint,
  type SessionRecoveryRef,
} from './runtime-checkpoint.ts'
import type {
  DurableTurnProofRequest,
  DurableTurnSegmentProof,
  ExpectedImageContent,
  ExpectedToolCallProof,
  SessionCursors,
  TruncateSessionCursors,
} from './session-db.ts'
import { digest, sameSessionName } from './util.ts'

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
  readonly getMatchCandidate: () => PrefixMatchCandidate | undefined
  readonly snapshotSource:
    | PrefixSnapshot
    | SessionCheckpoint
    | SessionRecoveryRef
  readonly trajectoryDigest?: string
  readonly requiresDurableProof: boolean
  readonly advertisedTools?: readonly BridgeTool[]
  readonly toolsDigest?: string
  readonly knownTools: Readonly<Record<string, string>> | undefined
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
  if (process.platform === 'win32') {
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

export function extractPromptTextAndImages(
  blocks: readonly AcpPromptBlock[],
): {
  readonly joinedText: string
  readonly images: ExpectedImageContent[]
} {
  const joinedText = blocks
    .filter(
      (b): b is Extract<AcpPromptBlock, { type: 'text' }> => b.type === 'text',
    )
    .map((b) => b.text)
    .join('')
  const images: ExpectedImageContent[] = blocks
    .filter(
      (b): b is Extract<AcpPromptBlock, { type: 'image' }> =>
        b.type === 'image',
    )
    .map((b) => ({ data: b.data, mimeType: b.mimeType }))
  return { joinedText, images }
}

export function buildExpectedToolCallProofs(
  calls: readonly ParkedCallWireInfo[],
  toolResults: readonly Extract<RequestMessage, { role: 'tool' }>[],
): ExpectedToolCallProof[] {
  return calls.map((c, idx) => {
    const tr = toolResults[idx]!
    return {
      name: c.wireName ?? c.name,
      argumentsJson: JSON.stringify(c.wireArguments ?? c.arguments),
      isError: tr.isError === true,
      expectedResultText: textOf(tr.content),
      expectedResultImages: extractExpectedImages(tr.content),
    }
  })
}

export function toMatchCandidate(
  snapshot: PrefixSnapshot,
  provider: string,
  committedStrictKeys?: readonly string[],
): PrefixMatchCandidate {
  return {
    systemHash: snapshot.systemHash,
    prefixKeys: snapshot.prefixKeys,
    prefixModes: snapshot.prefixModes,
    ...(snapshot.confirmedOwnIndices !== undefined
      ? { confirmedOwnIndices: snapshot.confirmedOwnIndices }
      : {}),
    ...(snapshot.pendingAnswer !== undefined
      ? { pendingAnswer: snapshot.pendingAnswer }
      : {}),
    ...(snapshot.anchorEntryId !== undefined
      ? { anchorEntryId: snapshot.anchorEntryId }
      : {}),
    ...(committedStrictKeys !== undefined
      ? { committedStrictKeys }
      : snapshot.sentMessages !== undefined
        ? {
            sentStrictKeys: snapshot.sentMessages.map((m) =>
              prefixContentKey(m, provider, 'strict'),
            ),
          }
        : {}),
    checkpointHasHistory: snapshot.hasHistory,
  }
}

export function buildCoveredModes(
  snapshot: PrefixSnapshot,
  priorCovered: number,
  totalCovered: number,
  parkedAssistantIdx?: number,
  sentSuffixModes?: readonly PrefixKeyMode[],
): PrefixKeyMode[] {
  const modes: PrefixKeyMode[] = []
  for (let i = 0; i < totalCovered; i++) {
    if (i < snapshot.prefixModes.length) {
      modes.push(snapshot.prefixModes[i]!)
    } else if (
      i === snapshot.prefixKeys.length &&
      snapshot.pendingAnswer !== undefined
    ) {
      modes.push(
        snapshot.anchorEntryId !== undefined ? 'confirmed_own' : 'live_own',
      )
    } else if (
      parkedAssistantIdx !== undefined &&
      sentSuffixModes !== undefined &&
      i >= priorCovered &&
      i < parkedAssistantIdx
    ) {
      modes.push(sentSuffixModes[i - priorCovered] ?? 'strict')
    } else if (parkedAssistantIdx !== undefined && i === parkedAssistantIdx) {
      // Newly completed parked tool-call assistant inside this turn.
      modes.push('live_own')
    } else {
      modes.push('strict')
    }
  }
  return modes
}

export function finalizePrefixSnapshot(params: {
  readonly base?: PrefixSnapshot
  readonly acpSessionId: string
  readonly cursors: TruncateSessionCursors
  readonly systemHash?: string
  readonly prefixKeys?: readonly string[]
  readonly prefixModes?: readonly PrefixKeyMode[]
  readonly knownIds?: readonly string[]
  readonly issuedIds?: readonly string[]
  readonly confirmedOwnIndices?: ReadonlySet<number>
  readonly pendingAnswer?: { readonly text: string; readonly provider: string }
  readonly sentBranchPayloadDigest?: string
  readonly sentMessages?: readonly RequestMessage[]
  readonly anchorEntryId?: string
  readonly projectionDigest?: string
  readonly trajectoryDigest?: string
  readonly session: SnapshotSessionInfo
  readonly knownToolsOverride?: Readonly<Record<string, string>>
}): PrefixSnapshot {
  const { base, session, knownToolsOverride } = params
  const systemHash = params.systemHash ?? base!.systemHash
  const prefixKeys = params.prefixKeys ?? base!.prefixKeys
  const prefixModes = params.prefixModes ?? base!.prefixModes
  const knownIds = params.knownIds ?? base!.knownIds
  const issuedIds = params.issuedIds ?? base?.issuedIds ?? []
  const confirmedOwnIndices =
    params.confirmedOwnIndices ?? base?.confirmedOwnIndices
  const pendingAnswer = params.pendingAnswer ?? base?.pendingAnswer
  const sentBranchPayloadDigest =
    params.sentBranchPayloadDigest ?? base?.sentBranchPayloadDigest
  const sentMessages = params.sentMessages ?? base?.sentMessages
  const anchorEntryId = params.anchorEntryId ?? base?.anchorEntryId
  const projectionDigest = params.projectionDigest ?? base?.projectionDigest
  const trajectoryDigest = params.trajectoryDigest ?? base?.trajectoryDigest
  return {
    acpSessionId: params.acpSessionId,
    cursors: { ...params.cursors },
    systemHash,
    prefixKeys: [...prefixKeys],
    prefixModes: [...prefixModes],
    knownIds: [...knownIds],
    issuedIds: [...issuedIds],
    ...(confirmedOwnIndices !== undefined ? { confirmedOwnIndices } : {}),
    ...(pendingAnswer !== undefined ? { pendingAnswer } : {}),
    ...(sentBranchPayloadDigest !== undefined
      ? { sentBranchPayloadDigest }
      : {}),
    ...(sentMessages !== undefined ? { sentMessages } : {}),
    ...(anchorEntryId !== undefined ? { anchorEntryId } : {}),
    ...(projectionDigest !== undefined ? { projectionDigest } : {}),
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
  readonly modes: readonly PrefixKeyMode[]
  readonly confirmedOwnIndices?: ReadonlySet<number>
  readonly provider: string
  readonly issuedIds?: readonly string[]
  readonly pendingAnswer?: { readonly text: string; readonly provider: string }
  readonly anchorEntryId?: string
  readonly projectionDigest?: string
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
    modes,
    confirmedOwnIndices,
    provider,
    issuedIds,
    pendingAnswer,
    anchorEntryId,
    projectionDigest,
    trajectoryDigest,
    session,
    knownToolsOverride,
  } = params
  const coveredSlice = messages.slice(0, coveredCount)
  const slicedModes = modes.slice(0, coveredCount)
  const knownConfirmedIndices = new Set<number>()
  for (let i = 0; i < coveredCount; i++) {
    if (
      confirmedOwnIndices?.has(i) === true ||
      slicedModes[i] === 'live_own'
    ) {
      knownConfirmedIndices.add(i)
    }
  }
  const prefixKeys = coveredSlice.map((m, i) =>
    prefixContentKey(
      m,
      provider,
      confirmedOwnIndices?.has(i) === true
        ? 'confirmed_own'
        : (slicedModes[i] ?? 'strict'),
    ),
  )
  const knownIds = coveredSlice.map((m, i) =>
    messagePrefixKey(m, i, provider, knownConfirmedIndices.has(i)),
  )
  let sentBranchPayloadDigest: string | undefined
  if (pendingAnswer !== undefined) {
    const anchorStub: RequestMessage = {
      role: 'assistant',
      source: { kind: 'model', provider: pendingAnswer.provider },
      content: [{ type: 'text', text: pendingAnswer.text }],
    }
    sentBranchPayloadDigest = computeBranchPayloadDigest(
      coveredSlice,
      anchorStub,
      provider,
      knownConfirmedIndices,
    )
  }
  return finalizePrefixSnapshot({
    acpSessionId,
    cursors,
    systemHash,
    prefixKeys,
    prefixModes: slicedModes,
    knownIds,
    ...(issuedIds !== undefined ? { issuedIds } : {}),
    confirmedOwnIndices,
    pendingAnswer,
    sentBranchPayloadDigest,
    sentMessages: coveredSlice,
    anchorEntryId,
    projectionDigest,
    trajectoryDigest,
    session,
    knownToolsOverride,
  })
}

export function buildInstalledSnapshot(
  session: SnapshotSessionInfo & { readonly sessionId: string },
  cand: {
    readonly cursors: TruncateSessionCursors
    readonly systemHash?: string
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
  forceStrict = false,
): PrefixSnapshot {
  const src = cand.snapshotSource
  if ('prefixKeys' in src && !forceStrict) {
    return finalizePrefixSnapshot({
      base: src,
      acpSessionId: session.sessionId,
      cursors: cand.cursors,
      trajectoryDigest,
      session,
    })
  }
  const isRecoveryRef = forceStrict || 'coveredCount' in src
  // SessionCheckpoint / SessionRecoveryRef / strict verifiedToolSnapshot restored:
  // build normalized PrefixSnapshot covering [0 .. coveredCount - 1].
  const coveredCount = cand.match.coveredCount
  const confirmedOwnIndices = new Set<number>()
  if (!isRecoveryRef) {
    for (let i = 0; i < src.knownIds.length; i++) {
      if (
        src.knownIds[i]?.startsWith('own-assistant:') &&
        i < messages.length &&
        isOwnProviderAssistant(messages[i]!, provider)
      ) {
        confirmedOwnIndices.add(i)
      }
    }
    if (
      coveredCount > src.knownIds.length &&
      src.knownIds.length < messages.length &&
      isOwnProviderAssistant(messages[src.knownIds.length]!, provider)
    ) {
      confirmedOwnIndices.add(src.knownIds.length)
    }
  }
  const anchorEntryId = 'anchorEntryId' in src ? src.anchorEntryId : undefined
  const projectionDigest =
    'projectionDigest' in src ? src.projectionDigest : undefined
  const prefixModes: PrefixKeyMode[] = messages
    .slice(0, coveredCount)
    .map((_, i) =>
      confirmedOwnIndices.has(i)
        ? anchorEntryId !== undefined
          ? 'confirmed_own'
          : 'live_own'
        : 'strict',
    )
  return buildPrefixSnapshot({
    acpSessionId: session.sessionId,
    cursors: cand.cursors,
    systemHash,
    messages,
    coveredCount,
    modes: prefixModes,
    confirmedOwnIndices,
    provider,
    issuedIds: 'coveredCount' in src ? [] : [...(src.issuedIds ?? [])],
    ...(!isRecoveryRef && anchorEntryId !== undefined ? { anchorEntryId } : {}),
    ...(!isRecoveryRef && projectionDigest !== undefined
      ? { projectionDigest }
      : {}),
    ...(trajectoryDigest !== undefined ? { trajectoryDigest } : {}),
    session,
  })
}

export function buildDurableTurnProofRequest(
  coveredSlice: readonly RequestMessage[],
  endStepIdx: number,
  hasHistory: boolean,
  provider: string,
): DurableTurnProofRequest | undefined {
  if (coveredSlice.length < 2) return undefined
  const segments: DurableTurnSegmentProof[] = []
  let idx = 0
  while (idx < coveredSlice.length) {
    const inputStart = idx
    while (
      idx < coveredSlice.length &&
      (coveredSlice[idx]!.role === 'user' ||
        coveredSlice[idx]!.role === 'system')
    ) {
      idx++
    }
    const inputs = coveredSlice.slice(inputStart, idx)
    if (inputs.length === 0 || idx >= coveredSlice.length) {
      return undefined
    }
    if (hasHistory && inputStart > 0) {
      return undefined
    }

    const expectedToolCalls: ExpectedToolCallProof[] = []
    let answerMsg: Extract<RequestMessage, { role: 'assistant' }> | undefined
    while (idx < coveredSlice.length) {
      const msg = coveredSlice[idx]!
      if (
        msg.role !== 'assistant' ||
        !isOwnProviderAssistant(msg, provider)
      ) {
        return undefined
      }
      if (msg.content.some((b) => b.type === 'image')) {
        return undefined
      }
      const calls = msg.content.filter(
        (b): b is Extract<ContentBlock, { type: 'tool-call' }> =>
          b.type === 'tool-call',
      )
      if (calls.length === 0) {
        answerMsg = msg
        idx++
        break
      }
      idx++
      for (const call of calls) {
        const tr = coveredSlice[idx]
        if (
          tr === undefined ||
          tr.role !== 'tool' ||
          tr.toolCallId !== call.id
        ) {
          return undefined
        }
        idx++
        expectedToolCalls.push({
          name: call.name,
          argumentsJson: call.arguments,
          isError: tr.isError === true,
          expectedResultText: textOf(tr.content),
          expectedResultImages: extractExpectedImages(tr.content),
        })
      }
    }
    if (answerMsg === undefined) return undefined

    const useReplay =
      hasHistory && inputStart === 0 && idx === coveredSlice.length
    if (hasHistory && !useReplay) {
      return undefined
    }
    const inputBlocks = useReplay
      ? replayPrompt(
          splitTrailingInput(inputs).history,
          splitTrailingInput(inputs).input,
        )
      : inputPrompt(inputs)
    const { joinedText: joinedInputText, images: inputImages } =
      extractPromptTextAndImages(inputBlocks)
    if (joinedInputText.length === 0 && inputImages.length === 0) {
      return undefined
    }

    const answerText = textOf(answerMsg.content).trim()
    if (idx < coveredSlice.length && answerText.length === 0) {
      return undefined
    }
    segments.push({
      ...(joinedInputText.length > 0
        ? { expectedInputTexts: [joinedInputText] }
        : {}),
      ...(inputImages.length > 0 ? { expectedInputImages: inputImages } : {}),
      ...(answerText.length > 0
        ? { expectedAnswerText: answerText }
        : { requireNonEmptyAnswerText: true }),
      ...(expectedToolCalls.length > 0 ? { expectedToolCalls } : {}),
    })
  }

  if (segments.length === 0) return undefined
  if (segments.length === 1) {
    return {
      afterStepIdx: -1,
      endStepIdx,
      ...segments[0]!,
    }
  }
  return {
    afterStepIdx: -1,
    endStepIdx,
    segments,
  }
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

export function reconcileCleanCheckpointAnchor(params: {
  readonly cp: SessionCheckpoint
  readonly snapshot: PrefixSnapshot
  readonly anchor: CheckpointAnchorEvidence
  readonly projectedStrictKeys: readonly string[] | undefined
  readonly provider: string
  readonly expectedToolsDigest: string
  readonly trajDigest: string
}):
  | { readonly cp: SessionCheckpoint; readonly snapshot: PrefixSnapshot }
  | undefined {
  const {
    cp,
    snapshot,
    anchor,
    projectedStrictKeys,
    provider,
    expectedToolsDigest,
    trajDigest,
  } = params
  if (
    snapshot.acpSessionId !== cp.acpSessionId ||
    snapshot.cursors.lastStepIdx !== cp.lastStepIdx
  ) {
    return undefined
  }
  if (cp.knownIds.length !== anchor.prefixIds.length) {
    return undefined
  }
  const sentMessages = snapshot.sentMessages
  let reconciledKnownIds = cp.knownIds
  let branchDigestToVerify = snapshot.sentBranchPayloadDigest
  let hasMismatch = false
  for (let i = 0; i < cp.knownIds.length; i++) {
    if (cp.knownIds[i] !== anchor.prefixIds[i]) {
      hasMismatch = true
      break
    }
  }
  if (hasMismatch) {
    if (
      sentMessages === undefined ||
      sentMessages.length !== cp.knownIds.length
    ) {
      return undefined
    }
    const promotedConfirmedOwn = new Set<number>()
    const nextKnownIds = [...cp.knownIds]
    for (let i = 0; i < cp.knownIds.length; i++) {
      const mode = snapshot.prefixModes[i] ?? 'strict'
      if (
        snapshot.confirmedOwnIndices?.has(i) === true ||
        mode === 'live_own'
      ) {
        promotedConfirmedOwn.add(i)
      }
      if (cp.knownIds[i] === anchor.prefixIds[i]) continue
      const sentMsg = sentMessages[i]
      const branchStrictOk =
        projectedStrictKeys === undefined ||
        (i < projectedStrictKeys.length &&
          sentMsg !== undefined &&
          prefixContentKey(sentMsg, provider, 'strict') ===
            projectedStrictKeys[i])
      if (
        mode === 'strict' &&
        anchor.prefixIds[i]?.startsWith('own-assistant:') === true &&
        sentMsg !== undefined &&
        branchStrictOk &&
        isOwnProviderAssistant(sentMsg, provider) &&
        messagePrefixKey(sentMsg, i, provider, true) === anchor.prefixIds[i]
      ) {
        promotedConfirmedOwn.add(i)
        nextKnownIds[i] = anchor.prefixIds[i]!
      } else {
        return undefined
      }
    }
    if (snapshot.pendingAnswer === undefined) {
      return undefined
    }
    const anchorStub: RequestMessage = {
      role: 'assistant',
      source: { kind: 'model', provider: snapshot.pendingAnswer.provider },
      content: [{ type: 'text', text: snapshot.pendingAnswer.text }],
    }
    branchDigestToVerify = computeBranchPayloadDigest(
      sentMessages,
      anchorStub,
      provider,
      promotedConfirmedOwn,
    )
    reconciledKnownIds = nextKnownIds
  }
  if (
    branchDigestToVerify === undefined ||
    branchDigestToVerify !== anchor.branchPayloadDigest
  ) {
    return undefined
  }
  if (snapshot.pendingAnswer !== undefined) {
    if (
      anchor.anchorText === undefined ||
      anchor.anchorHasImage === true ||
      anchor.anchorText !== snapshot.pendingAnswer.text.trim()
    ) {
      return undefined
    }
  }
  if (
    cp.anchorEntryId !== undefined &&
    cp.anchorEntryId !== anchor.anchorEntryId
  ) {
    return undefined
  }
  if (cp.knownTools === undefined) {
    return undefined
  }
  const trajectoryDigest = trajDigest
  const projectionDigest = computeCheckpointProjectionDigest({
    systemHash: cp.systemHash,
    branchPayloadDigest: anchor.branchPayloadDigest,
    toolsDigest: expectedToolsDigest,
    knownTools: cp.knownTools,
    anchorEntryId: anchor.anchorEntryId,
  })
  const updatedCp: SessionCheckpoint = {
    ...cp,
    knownIds: [...reconciledKnownIds],
    anchorEntryId: anchor.anchorEntryId,
    projectionDigest,
    trajectoryDigest,
  }
  const updatedSnapshot: PrefixSnapshot = {
    ...snapshot,
    knownIds: [...reconciledKnownIds],
    sentBranchPayloadDigest: branchDigestToVerify,
    anchorEntryId: anchor.anchorEntryId,
    projectionDigest,
    trajectoryDigest,
  }
  return { cp: updatedCp, snapshot: updatedSnapshot }
}

export function findMatchingRecoveryToolAnchor(
  snap: PrefixSnapshot,
  inspection: BranchInspection,
  branchState: CommittedBranchState | undefined,
  provider: string,
): BranchInspection['toolAnchors'][number] | undefined {
  if (snap.sentMessages === undefined) return undefined
  for (const toolAnchor of inspection.toolAnchors) {
    if (toolAnchor.coveredCount !== snap.knownIds.length) continue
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
    let strictMatch = true
    for (let i = 0; i < snap.sentMessages.length; i++) {
      if (
        messagePrefixKey(snap.sentMessages[i]!, i, provider, false) !==
        toolAnchor.prefixIds[i]
      ) {
        strictMatch = false
        break
      }
    }
    if (!strictMatch) continue
    const strictPayloadDigest = computeBranchPayloadDigest(
      snap.sentMessages.slice(0, -1),
      snap.sentMessages[snap.sentMessages.length - 1]!,
      provider,
    )
    if (strictPayloadDigest === toolAnchor.branchPayloadDigest) {
      return toolAnchor
    }
  }
  return undefined
}

export function buildSessionRecoveryRef(params: {
  readonly piSessionId: string
  readonly snap: PrefixSnapshot
  readonly matchedAnchor: BranchInspection['toolAnchors'][number]
}): SessionRecoveryRef {
  const { piSessionId, snap, matchedAnchor } = params
  const projectionDigest = computeCheckpointProjectionDigest({
    systemHash: snap.systemHash,
    branchPayloadDigest: matchedAnchor.branchPayloadDigest,
    toolsDigest: snap.toolsDigest,
    knownTools: snap.knownTools,
    anchorEntryId: matchedAnchor.anchorEntryId,
  })
  return {
    version: 1,
    piSessionId,
    acpSessionId: snap.acpSessionId,
    lastStepIdx: snap.cursors.lastStepIdx,
    lastGenMetaIdx: snap.cursors.lastGenMetaIdx,
    lastExecMetaIdx: snap.cursors.lastExecMetaIdx,
    ...(matchedAnchor.compactionId !== undefined
      ? { compactionId: matchedAnchor.compactionId }
      : {}),
    anchorEntryId: matchedAnchor.anchorEntryId,
    coveredCount: matchedAnchor.coveredCount,
    systemHash: snap.systemHash,
    knownIds: matchedAnchor.prefixIds.slice(0, matchedAnchor.coveredCount),
    toolsDigest: snap.toolsDigest,
    knownTools: { ...snap.knownTools },
    projectionDigest,
    trajectoryDigest: snap.trajectoryDigest!,
    ...(snap.model !== undefined ? { model: snap.model } : {}),
    ...(snap.effort !== undefined ? { effort: snap.effort } : {}),
    hasHistory: snap.hasHistory,
  }
}

export function collectAndSortRecoveryCandidates(params: {
  readonly messages: readonly RequestMessage[]
  readonly provider: string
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
    messages,
    provider,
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
  const addCheckpointCandidate = (
    cp: SessionCheckpoint | SessionRecoveryRef,
    kind: 'clean_checkpoint' | 'branch_checkpoint' | 'recovery_ref',
    inMemCleanSnapshot?: PrefixSnapshot,
  ) => {
    if (poisonedSids.has(cp.acpSessionId)) {
      return
    }
    const dedupKey = checkpointDedupKey(cp, cp.anchorEntryId ?? '')
    if (seenCheckpointKeys.has(dedupKey)) return
    seenCheckpointKeys.add(dedupKey)
    const useCleanSnap =
      inMemCleanSnapshot !== undefined &&
      inMemCleanSnapshot.acpSessionId === cp.acpSessionId &&
      inMemCleanSnapshot.cursors.lastStepIdx === cp.lastStepIdx &&
      inMemCleanSnapshot.cursors.lastGenMetaIdx === cp.lastGenMetaIdx &&
      inMemCleanSnapshot.cursors.lastExecMetaIdx === cp.lastExecMetaIdx
    const inMemDigest =
      cp.trajectoryDigest ??
      (useCleanSnap ? inMemCleanSnapshot.trajectoryDigest : undefined)
    const advertisedTools =
      'advertisedTools' in cp ? cp.advertisedTools : undefined
    const expectedCoveredCount = useCleanSnap
      ? inMemCleanSnapshot.prefixKeys.length +
        (inMemCleanSnapshot.pendingAnswer !== undefined ? 1 : 0)
      : cp.knownIds.length + (kind !== 'recovery_ref' ? 1 : 0)
    rawCandidates.push({
      kind,
      rank: 3,
      expectedCoveredCount,
      systemHash: useCleanSnap ? inMemCleanSnapshot.systemHash : cp.systemHash,
      acpSessionId: cp.acpSessionId,
      cursors: {
        lastStepIdx: cp.lastStepIdx,
        lastGenMetaIdx: cp.lastGenMetaIdx,
        lastExecMetaIdx: cp.lastExecMetaIdx,
      },
      getMatchCandidate: () => {
        if (useCleanSnap) {
          return toMatchCandidate(
            inMemCleanSnapshot,
            provider,
            branchState?.projectedStrictKeys,
          )
        }
        const confirmedOwnIndices = new Set<number>()
        if (kind !== 'recovery_ref') {
          for (let i = 0; i < cp.knownIds.length; i++) {
            if (
              cp.knownIds[i]?.startsWith('own-assistant:') &&
              i < messages.length &&
              isOwnProviderAssistant(messages[i]!, provider)
            ) {
              confirmedOwnIndices.add(i)
            }
          }
        }
        return {
          systemHash: cp.systemHash,
          checkpointKnownIds: cp.knownIds,
          confirmedOwnIndices,
          requireAdjacentAssistant: kind !== 'recovery_ref',
          ...(cp.projectionDigest !== undefined
            ? { projectionDigest: cp.projectionDigest }
            : {}),
          ...(cp.anchorEntryId !== undefined
            ? { anchorEntryId: cp.anchorEntryId }
            : {}),
          ...(cp.toolsDigest !== undefined
            ? { toolsDigest: cp.toolsDigest }
            : advertisedTools !== undefined
              ? { toolsDigest: digest(advertisedTools) }
              : {}),
          ...(cp.knownTools !== undefined ? { knownTools: cp.knownTools } : {}),
          ...(branchState?.projectedStrictKeys !== undefined
            ? { committedStrictKeys: branchState.projectedStrictKeys }
            : {}),
          checkpointHasHistory: cp.hasHistory,
        }
      },
      snapshotSource: useCleanSnap ? inMemCleanSnapshot : cp,
      ...(inMemDigest !== undefined ? { trajectoryDigest: inMemDigest } : {}),
      requiresDurableProof: inMemDigest === undefined,
      advertisedTools,
      toolsDigest: cp.toolsDigest,
      knownTools: useCleanSnap ? inMemCleanSnapshot.knownTools : cp.knownTools,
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
        snap.prefixKeys.length + (snap.pendingAnswer !== undefined ? 1 : 0),
      systemHash: snap.systemHash,
      acpSessionId: snap.acpSessionId,
      cursors: snap.cursors,
      getMatchCandidate: () =>
        toMatchCandidate(snap, provider, branchState?.projectedStrictKeys),
      snapshotSource: snap,
      ...(snap.trajectoryDigest !== undefined
        ? { trajectoryDigest: snap.trajectoryDigest }
        : {}),
      requiresDurableProof: false,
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
        snap.prefixKeys.length + (snap.pendingAnswer !== undefined ? 1 : 0),
      systemHash: snap.systemHash,
      acpSessionId: snap.acpSessionId,
      cursors: snap.cursors,
      getMatchCandidate: () =>
        toMatchCandidate(snap, provider, branchState?.projectedStrictKeys),
      snapshotSource: snap,
      ...(snap.trajectoryDigest !== undefined
        ? { trajectoryDigest: snap.trajectoryDigest }
        : {}),
      requiresDurableProof: false,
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
      addCheckpointCandidate(cp, 'branch_checkpoint')
    }
    for (const ref of branchState.recoveryRefs ?? []) {
      addCheckpointCandidate(ref, 'recovery_ref')
    }
  }
  if (!poisonedSignature && lastCleanCheckpoint !== undefined) {
    addCheckpointCandidate(
      lastCleanCheckpoint,
      'clean_checkpoint',
      lastCleanSnapshot,
    )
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
      toolSnap.prefixKeys.length > 0 &&
      toolSnap.sentMessages !== undefined &&
      toolSnap.sentMessages.length === toolSnap.prefixKeys.length &&
      toolSnap.trajectoryDigest !== undefined
    ) {
      rawCandidates.push({
        kind: 'verified_tool_snapshot',
        rank: 3,
        expectedCoveredCount: toolSnap.prefixKeys.length,
        systemHash: toolSnap.systemHash,
        acpSessionId: toolSnap.acpSessionId,
        cursors: toolSnap.cursors,
        getMatchCandidate: () => {
          const strictKeys = toolSnap.sentMessages!.map((m) =>
            prefixContentKey(m, provider, 'strict'),
          )
          const branchStrictKeys = branchState?.projectedStrictKeys
          const branchStrictMatches =
            branchStrictKeys === undefined ||
            (branchStrictKeys.length >= strictKeys.length &&
              strictKeys.every((k, idx) => branchStrictKeys[idx] === k))
          if (!branchStrictMatches) return undefined
          return {
            systemHash: toolSnap.systemHash,
            prefixKeys: strictKeys,
            prefixModes: strictKeys.map(() => 'strict' as const),
            checkpointHasHistory: toolSnap.hasHistory,
          }
        },
        snapshotSource: toolSnap,
        trajectoryDigest: toolSnap.trajectoryDigest,
        requiresDurableProof: false,
        advertisedTools: toolSnap.advertisedTools,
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
