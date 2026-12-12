/**
 * Pi committed branch projection, anchor validation, ordered checkpoint
 * discovery (metadata descendants + trusted read-only fork parent fallback),
 * and committed boundary rewrite detection.
 * @module pi-agy-acp/branch
 */

import {
  closeSync,
  constants as fsConstants,
  fstatSync,
  openSync,
  readSync,
  realpathSync,
} from 'node:fs'
import { isAbsolute, join, resolve } from 'node:path'
import {
  buildSessionProjection,
  convertToLlm,
  getAgentDir,
  parseSessionEntries,
  type SessionEntry,
  type SessionHeader,
  type SessionProjection,
} from '@earendil-works/pi-coding-agent'
import {
  BranchPayloadHasher,
  messagePrefixKey,
  prefixContentKey,
  PROJECTION_DIGEST_RE,
  computeCheckpointProjectionDigest,
  textOf,
} from './history.ts'
import { requestMessages } from './pi-messages.ts'
import type { ContentBlock, RequestMessage } from './protocol.ts'
import {
  parseSessionCheckpoint,
  parseSessionRecoveryRef,
  type SessionCheckpoint,
  type SessionRecoveryRef,
} from './runtime-checkpoint.ts'
import {
  digest,
  isPathContained,
  isRecord,
  lstatBigIntOrMissing,
  lstatOrMissing,
} from './util.ts'

export const CHECKPOINT_ENTRY_TYPE = 'pi-agy-checkpoint'
export const RECOVERY_REF_ENTRY_TYPE = 'pi-agy-recovery-ref'

const MAX_FORK_PARENT_BYTES = 32 * 1024 * 1024
const BOUNDARY_REWRITE_TYPES = new Set(['compaction', 'context_edit'])
const NON_TURN_METADATA_TYPES = new Set([
  'custom',
  'label',
  'model_change',
  'thinking_level_change',
  'usage',
  'session_info',
])

export interface BranchEntryLike {
  id?: unknown
  parentId?: unknown
  type?: unknown
  customType?: unknown
  data?: unknown
  targetId?: unknown
  replacement?: unknown
  firstKeptEntryId?: unknown
  summary?: unknown
  content?: unknown
  message?: {
    role?: unknown
    provider?: unknown
    stopReason?: unknown
    content?: unknown
    toolCallId?: unknown
  }
}

export interface BranchSessionManager {
  getSessionId?: () => string
  getSessionFile?: () => string | undefined
  getSessionDir?: () => string
  getHeader?: () => SessionHeader | null
  getLeafId?: () => string | null
  getEntryCount?: () => number
  getEntries?: () => readonly BranchEntryLike[]
  getBranch?: () => readonly BranchEntryLike[]
  buildSessionProjection?: () => SessionProjection
}

export interface CommittedBranchState {
  readonly sessionId: string
  readonly leafId: string | null
  readonly branchEntryIds: readonly string[]
  readonly compactionId?: string
  readonly committedToolCallIds: ReadonlySet<string>
  readonly completedToolCallIds: ReadonlySet<string>
  readonly pendingToolCallIds: ReadonlySet<string>
  readonly projectedToolCallIds: ReadonlySet<string>
  readonly projectedToolResultIds: ReadonlySet<string>
  readonly projectedStrictKeys?: readonly string[]
  readonly candidates: readonly SessionCheckpoint[]
  readonly recoveryRefs?: readonly SessionRecoveryRef[]
}

export interface CheckpointAnchorEvidence {
  readonly anchorEntryId: string
  readonly leafId: string | null
  readonly prefixIds: readonly string[]
  readonly branchPayloadDigest: string
  readonly isCleanAssistant: boolean
  readonly anchorText?: string
  readonly anchorHasImage?: boolean
}

export interface ToolAnchorEvidence {
  readonly anchorEntryId: string
  readonly leafId: string | null
  readonly compactionId?: string
  readonly coveredCount: number
  readonly prefixIds: readonly string[]
  readonly branchPayloadDigest: string
}

export interface RetainedForkCandidate {
  readonly anchorEntryId: string
  readonly cp: SessionCheckpoint
}

export interface BranchInspection {
  readonly state: CommittedBranchState
  readonly candidates: readonly SessionCheckpoint[]
  readonly recoveryRefs: readonly SessionRecoveryRef[]
  readonly anchorEvidence?: CheckpointAnchorEvidence
  readonly toolAnchors: readonly ToolAnchorEvidence[]
  readonly latestRewriteId?: string
  readonly hasRewriteAfterLastAssistant: boolean
  readonly retainedForkCandidates: readonly RetainedForkCandidate[]
}

function reconstructBranchFromEntries(
  entries: readonly BranchEntryLike[],
  leafId: string | null,
): BranchEntryLike[] {
  if (entries.length === 0 || typeof leafId !== 'string' || leafId.length === 0) {
    return []
  }
  const byId = new Map<string, BranchEntryLike>()
  for (const entry of entries) {
    if (typeof entry?.id === 'string' && entry.id.length > 0) {
      byId.set(entry.id, entry)
    }
  }
  const path: BranchEntryLike[] = []
  const visited = new Set<string>()
  let current = byId.get(leafId)
  while (current !== undefined) {
    if (typeof current.id === 'string') {
      if (visited.has(current.id)) break
      visited.add(current.id)
    }
    path.push(current)
    current =
      typeof current.parentId === 'string' ? byId.get(current.parentId) : undefined
  }
  path.reverse()
  return path
}

function extractToolCallIds(entry: BranchEntryLike | undefined): string[] {
  if (entry?.type !== 'message' || entry.message?.role !== 'assistant') return []
  const content = entry.message.content
  if (!Array.isArray(content)) return []
  const ids: string[] = []
  for (const block of content) {
    if (isRecord(block) && block.type === 'toolCall' && typeof block.id === 'string' && block.id.length > 0) {
      ids.push(block.id)
    }
  }
  return ids
}

function isErrorAssistant(entry: BranchEntryLike | undefined): boolean {
  return entry?.type === 'message' && entry.message?.role === 'assistant' && entry.message?.stopReason === 'error'
}

function onlyAttemptGapBetween(
  branch: readonly BranchEntryLike[],
  fromExclusive: number,
  toExclusive: number,
  allowedToolCallIds: ReadonlySet<string>,
): boolean {
  for (let k = fromExclusive + 1; k < toExclusive; k++) {
    const mid = branch[k]
    if (mid?.type === 'context_edit') continue
    if (typeof mid?.type === 'string' && NON_TURN_METADATA_TYPES.has(mid.type)) continue
    if (
      mid?.type === 'message' &&
      mid.message?.role === 'toolResult' &&
      typeof mid.message.toolCallId === 'string' &&
      allowedToolCallIds.has(mid.message.toolCallId)
    ) {
      continue
    }
    return false
  }
  return true
}

function isAutoRetryOmission(
  entry: BranchEntryLike,
  entryIdx: number,
  branch: readonly BranchEntryLike[],
  branchIndexById: ReadonlyMap<string, number>,
): boolean {
  if (entry.type !== 'context_edit' || entry.replacement !== null) return false
  if (typeof entry.targetId !== 'string' || entry.targetId.length === 0) return false
  const targetIdx = branchIndexById.get(entry.targetId)
  if (targetIdx === undefined || targetIdx >= entryIdx) return false
  const target = branch[targetIdx]
  if (isErrorAssistant(target)) {
    return onlyAttemptGapBetween(branch, targetIdx, entryIdx, new Set(extractToolCallIds(target)))
  }
  if (target?.type === 'message' && target.message?.role === 'toolResult' && typeof target.message.toolCallId === 'string') {
    const callId = target.message.toolCallId
    for (let k = targetIdx - 1; k >= 0; k--) {
      const prev = branch[k]
      if (prev?.type === 'context_edit' || (typeof prev?.type === 'string' && NON_TURN_METADATA_TYPES.has(prev.type))) {
        continue
      }
      if (prev?.type === 'message' && prev.message?.role === 'toolResult') continue
      if (isErrorAssistant(prev)) {
        const ids = extractToolCallIds(prev)
        return ids.includes(callId) && onlyAttemptGapBetween(branch, targetIdx, entryIdx, new Set(ids))
      }
      return false
    }
  }
  return false
}

function isRealRewrite(
  entry: BranchEntryLike | undefined,
  entryIdx: number,
  branch: readonly BranchEntryLike[],
  branchIndexById: ReadonlyMap<string, number>,
): boolean {
  if (!entry || typeof entry.type !== 'string' || !BOUNDARY_REWRITE_TYPES.has(entry.type)) {
    return false
  }
  return !(entry.type === 'context_edit' && isAutoRetryOmission(entry, entryIdx, branch, branchIndexById))
}

function projectFullBranch(
  branch: readonly BranchEntryLike[],
  sessionManager?: BranchSessionManager,
): SessionProjection | undefined {
  if (typeof sessionManager?.buildSessionProjection === 'function') {
    try {
      return sessionManager.buildSessionProjection()
    } catch {
      return undefined
    }
  }
  for (const entry of branch) {
    if (entry.type === 'message') {
      const role = entry.message?.role
      if (typeof role !== 'string') return undefined
      if ((role === 'user' || role === 'assistant' || role === 'toolResult') && entry.message?.content === undefined) {
        return undefined
      }
    } else if (
      (entry.type === 'compaction' || entry.type === 'branch_summary') &&
      typeof entry.summary !== 'string'
    ) {
      return undefined
    } else if (
      entry.type === 'custom_message' &&
      typeof entry.content !== 'string' &&
      !Array.isArray(entry.content)
    ) {
      return undefined
    }
  }
  const leafEntry = branch.at(-1)
  try {
    return buildSessionProjection(
      branch.slice() as SessionEntry[],
      typeof leafEntry?.id === 'string' ? leafEntry.id : null,
    )
  } catch {
    return undefined
  }
}

interface AnchorSnapshot {
  readonly prefixCount: number
  readonly branchPayloadDigest: string
  readonly anchorText: string
  readonly anchorHasImage: boolean
}

interface ToolAnchorSnapshot {
  readonly prefixCount: number
  readonly branchPayloadDigest: string
}

interface LinearProjectionScan {
  readonly sharedPrefixIds: readonly string[]
  readonly projectedStrictKeys: readonly string[]
  readonly strictPrefixIds: readonly string[]
  readonly anchorSnapshots: ReadonlyMap<string, AnchorSnapshot>
  readonly toolAnchorSnapshots: ReadonlyMap<string, ToolAnchorSnapshot>
  readonly lastProjectedEntryId: string | undefined
  readonly projectedToolCallIds: ReadonlySet<string>
  readonly projectedToolResultIds: ReadonlySet<string>
}

const MID_SYSTEM_SENTINEL = {
  role: 'user' as const,
  content: [{ type: 'text' as const, text: '' }],
  timestamp: 0,
}

class ToolBatchTracker {
  readonly committed = new Set<string>()
  private readonly status = new Map<string, 'pending' | 'completed' | 'ambiguous'>()
  private activeBatch: Set<string> | undefined

  recordAssistant(callIds: readonly string[]): void {
    if (callIds.length === 0) {
      this.activeBatch = undefined
      return
    }
    const counts = new Map<string, number>()
    for (const id of callIds) counts.set(id, (counts.get(id) ?? 0) + 1)
    const nextBatch = new Set<string>()
    for (const [id, count] of counts) {
      this.committed.add(id)
      nextBatch.add(id)
      const prev = this.status.get(id)
      if (count > 1 || prev === 'pending' || prev === 'ambiguous') {
        this.status.set(id, 'ambiguous')
      } else {
        this.status.set(id, 'pending')
      }
    }
    this.activeBatch = nextBatch
  }

  recordToolResult(callId: string): void {
    if (callId.length === 0 || !this.committed.has(callId)) return
    if (this.activeBatch?.has(callId)) {
      const prev = this.status.get(callId)
      this.status.set(callId, prev === 'pending' ? 'completed' : 'ambiguous')
    } else {
      this.status.set(callId, 'ambiguous')
    }
  }

  closeBatch(): void {
    this.activeBatch = undefined
  }

  completed(): Set<string> {
    const out = new Set<string>()
    for (const [id, st] of this.status) {
      if (st === 'completed') out.add(id)
    }
    return out
  }

  pending(): Set<string> {
    const out = new Set<string>()
    for (const [id, st] of this.status) {
      if (st !== 'completed') out.add(id)
    }
    return out
  }
}

function scanProjectionLinear(
  projection: SessionProjection,
  editedEntryIds: ReadonlySet<string>,
  provider: string,
): LinearProjectionScan {
  const sharedPrefixIds: string[] = []
  const projectedStrictKeys: string[] = []
  const strictPrefixIds: string[] = []
  const anchorSnapshots = new Map<string, AnchorSnapshot>()
  const toolAnchorSnapshots = new Map<string, ToolAnchorSnapshot>()
  const projectedTools = new ToolBatchTracker()
  const hasher = new BranchPayloadHasher()
  const strictHasher = new BranchPayloadHasher()

  let seenNonSystem = false
  let pendingOrder: string[] | undefined
  let pendingCursor = 0
  let pairingError = false
  let lastProjectedEntryId: string | undefined

  for (const projEntry of projection.entries) {
    if (projEntry.messages.length === 0) continue
    const sourceEntry = projEntry.sourceEntry as BranchEntryLike
    if (typeof sourceEntry.id === 'string') {
      lastProjectedEntryId = sourceEntry.id
    }

    for (const rawMsg of projEntry.messages) {
      if (rawMsg.role === 'assistant' && Array.isArray(rawMsg.content)) {
        const callIds: string[] = []
        for (const block of rawMsg.content) {
          if (
            isRecord(block) &&
            block.type === 'toolCall' &&
            typeof block.id === 'string' &&
            block.id.length > 0
          ) {
            callIds.push(block.id)
          }
        }
        projectedTools.recordAssistant(callIds)
      } else if (rawMsg.role === 'toolResult' && typeof rawMsg.toolCallId === 'string') {
        projectedTools.recordToolResult(rawMsg.toolCallId)
      } else {
        projectedTools.closeBatch()
      }
    }

    const llmMsgs = convertToLlm(projEntry.messages)
    const rawReqs = seenNonSystem
      ? requestMessages([MID_SYSTEM_SENTINEL, ...llmMsgs]).slice(1)
      : requestMessages(llmMsgs)
    const reqMsgs: RequestMessage[] = []
    for (const m of rawReqs) {
      if (!seenNonSystem && m.role === 'system') continue
      seenNonSystem = true
      reqMsgs.push(m)
    }

    const isAssistantSource =
      sourceEntry.type === 'message' && sourceEntry.message?.role === 'assistant'
    const isExactProvider =
      isAssistantSource && sourceEntry.message?.provider === provider
    const stopReason = isAssistantSource ? sourceEntry.message?.stopReason : undefined
    const isUnedited =
      typeof sourceEntry.id !== 'string' || !editedEntryIds.has(sourceEntry.id)
    const isConfirmedPrefixOwn =
      isExactProvider &&
      isUnedited &&
      (stopReason === 'stop' || stopReason === 'toolUse')

    if (
      isExactProvider &&
      isUnedited &&
      stopReason === 'stop' &&
      typeof sourceEntry.id === 'string' &&
      sourceEntry.id.length > 0 &&
      !pairingError &&
      pendingOrder === undefined &&
      reqMsgs.length === 1
    ) {
      const anchorReq = reqMsgs[0]!
      if (
        anchorReq.role === 'assistant' &&
        !anchorReq.content.some((b) => b.type === 'tool-call') &&
        anchorReq.content.some(
          (b) => (b.type === 'text' && b.text.trim().length > 0) || b.type === 'image',
        )
      ) {
        anchorSnapshots.set(sourceEntry.id, {
          prefixCount: sharedPrefixIds.length,
          branchPayloadDigest: hasher.digestWithAnchor(anchorReq, provider, true),
          anchorText: textOf(anchorReq.content).trim(),
          anchorHasImage: anchorReq.content.some((b) => b.type === 'image'),
        })
      }
    }

    for (const m of reqMsgs) {
      let completedToolAnchorDigest: string | undefined
      if (!pairingError) {
        if (m.role === 'tool') {
          if (
            pendingOrder === undefined ||
            pendingCursor >= pendingOrder.length ||
            pendingOrder[pendingCursor] !== m.toolCallId
          ) {
            pairingError = true
          } else {
            pendingCursor++
            if (pendingCursor === pendingOrder.length) {
              pendingOrder = undefined
              pendingCursor = 0
              if (
                sourceEntry.type === 'message' &&
                sourceEntry.message?.role === 'toolResult' &&
                typeof sourceEntry.id === 'string' &&
                sourceEntry.id.length > 0 &&
                !editedEntryIds.has(sourceEntry.id) &&
                reqMsgs.length === 1
              ) {
                completedToolAnchorDigest = strictHasher.digestWithAnchor(m, provider, false)
              }
            }
          }
        } else {
          if (pendingOrder !== undefined) {
            pairingError = true
          } else if (m.role === 'assistant') {
            const ids = m.content
              .filter((b): b is Extract<ContentBlock, { type: 'tool-call' }> => b.type === 'tool-call')
              .map((b) => b.id)
            if (ids.length > 0) {
              if (new Set(ids).size !== ids.length || ids.some((id) => id.length === 0)) {
                pairingError = true
              } else {
                pendingOrder = ids
                pendingCursor = 0
              }
            }
          }
        }
      }
      const key = messagePrefixKey(m, sharedPrefixIds.length, provider, isConfirmedPrefixOwn)
      sharedPrefixIds.push(key)
      projectedStrictKeys.push(prefixContentKey(m, provider, 'strict'))
      strictPrefixIds.push(messagePrefixKey(m, strictPrefixIds.length, provider, false))
      hasher.pushPrefixMessage(m, provider, isConfirmedPrefixOwn)
      strictHasher.pushPrefixMessage(m, provider, false)
      if (completedToolAnchorDigest !== undefined) {
        toolAnchorSnapshots.set(sourceEntry.id as string, {
          prefixCount: strictPrefixIds.length,
          branchPayloadDigest: completedToolAnchorDigest,
        })
      }
    }
  }

  return {
    sharedPrefixIds,
    projectedStrictKeys,
    strictPrefixIds,
    anchorSnapshots,
    toolAnchorSnapshots,
    lastProjectedEntryId,
    projectedToolCallIds: projectedTools.committed,
    projectedToolResultIds: projectedTools.completed(),
  }
}

function extractRawCheckpoint(entry: BranchEntryLike | undefined): SessionCheckpoint | undefined {
  return entry?.type === 'custom' && entry.customType === CHECKPOINT_ENTRY_TYPE
    ? parseSessionCheckpoint(entry.data)
    : undefined
}

function extractRawRecoveryRef(entry: BranchEntryLike | undefined): SessionRecoveryRef | undefined {
  return entry?.type === 'custom' && entry.customType === RECOVERY_REF_ENTRY_TYPE
    ? parseSessionRecoveryRef(entry.data)
    : undefined
}

function validateRecoveryRef(
  ref: SessionRecoveryRef,
  branch: readonly BranchEntryLike[],
  branchIndexById: ReadonlyMap<string, number>,
  refBranchIdx: number,
  compactionIdx: number,
  minEditedTargetIdx: number,
  sessionId: string,
  compactionId: string | undefined,
  scan: LinearProjectionScan | undefined,
): boolean {
  if (scan === undefined || sessionId.length === 0) return false
  if (ref.piSessionId !== sessionId) return false
  if ((ref.compactionId ?? undefined) !== compactionId) return false
  if (minEditedTargetIdx < 0) return false
  const anchorIdx = branchIndexById.get(ref.anchorEntryId)
  if (
    anchorIdx === undefined ||
    anchorIdx <= compactionIdx ||
    anchorIdx >= refBranchIdx ||
    anchorIdx >= minEditedTargetIdx
  ) {
    return false
  }
  for (let k = anchorIdx + 1; k < refBranchIdx; k++) {
    const mid = branch[k]
    if (mid?.type === 'context_edit') {
      const targetIdx =
        typeof mid.targetId === 'string' && mid.targetId.length > 0
          ? branchIndexById.get(mid.targetId)
          : undefined
      if (targetIdx === undefined || targetIdx <= anchorIdx) {
        return false
      }
    }
  }
  const anchorEntry = branch[anchorIdx]
  if (anchorEntry?.type !== 'message' || anchorEntry.message?.role !== 'toolResult') {
    return false
  }
  const snapshot = scan.toolAnchorSnapshots.get(ref.anchorEntryId)
  if (snapshot === undefined || ref.coveredCount !== snapshot.prefixCount) {
    return false
  }
  if (!prefixMatchesCount(ref.knownIds, scan.strictPrefixIds, snapshot.prefixCount)) {
    return false
  }
  const expected = computeCheckpointProjectionDigest({
    systemHash: ref.systemHash,
    branchPayloadDigest: snapshot.branchPayloadDigest,
    toolsDigest: ref.toolsDigest,
    knownTools: ref.knownTools,
    anchorEntryId: ref.anchorEntryId,
  })
  return expected === ref.projectionDigest
}

function prefixMatchesCount(
  knownIds: readonly string[],
  sharedPrefixIds: readonly string[],
  count: number,
): boolean {
  if (knownIds.length !== count) return false
  for (let i = 0; i < count; i++) {
    if (knownIds[i] !== sharedPrefixIds[i]) return false
  }
  return true
}

function validateCandidate(
  cp: SessionCheckpoint,
  branch: readonly BranchEntryLike[],
  cpBranchIdx: number,
  compactionIdx: number,
  minEditedTargetIdx: number,
  provider: string,
  scan: LinearProjectionScan | undefined,
): string | undefined {
  if (scan === undefined) return undefined
  let anchorIdx = -1
  for (let i = cpBranchIdx; i > compactionIdx; i--) {
    const entry = branch[i]
    if (!entry) return undefined
    if (
      (entry.type === 'custom' && entry.customType === CHECKPOINT_ENTRY_TYPE) ||
      (typeof entry.type === 'string' && NON_TURN_METADATA_TYPES.has(entry.type))
    ) {
      continue
    }
    anchorIdx = i
    break
  }
  if (anchorIdx <= compactionIdx || anchorIdx >= minEditedTargetIdx) return undefined
  const anchorEntry = branch[anchorIdx]
  if (!anchorEntry || typeof anchorEntry.id !== 'string' || anchorEntry.id.length === 0) {
    return undefined
  }
  if (anchorEntry.type !== 'message' || anchorEntry.message?.role !== 'assistant') {
    return undefined
  }
  if (anchorEntry.message.provider !== provider) return undefined
  if (cp.anchorEntryId !== undefined && cp.anchorEntryId !== anchorEntry.id) return undefined
  if (
    cp.trajectoryDigest !== undefined &&
    (cp.anchorEntryId === undefined || !PROJECTION_DIGEST_RE.test(cp.trajectoryDigest))
  ) {
    return undefined
  }
  if (
    cp.projectionDigest !== undefined &&
    (cp.anchorEntryId === undefined ||
      cp.knownTools === undefined ||
      !PROJECTION_DIGEST_RE.test(cp.projectionDigest))
  ) {
    return undefined
  }

  const snapshot = scan.anchorSnapshots.get(anchorEntry.id)
  if (snapshot === undefined) return undefined
  if (!prefixMatchesCount(cp.knownIds, scan.sharedPrefixIds, snapshot.prefixCount)) {
    return undefined
  }

  if (
    cp.advertisedTools !== undefined &&
    cp.toolsDigest !== undefined &&
    digest(cp.advertisedTools) !== cp.toolsDigest
  ) {
    return undefined
  }
  if (cp.projectionDigest !== undefined) {
    const toolsDigest =
      cp.toolsDigest ?? (cp.advertisedTools !== undefined ? digest(cp.advertisedTools) : undefined)
    if (toolsDigest === undefined) return undefined
    const expected = computeCheckpointProjectionDigest({
      systemHash: cp.systemHash,
      branchPayloadDigest: snapshot.branchPayloadDigest,
      toolsDigest,
      knownTools: cp.knownTools!,
      anchorEntryId: cp.anchorEntryId!,
    })
    if (expected !== cp.projectionDigest) return undefined
  }
  return anchorEntry.id
}

function buildChildrenIndex(
  entries: readonly BranchEntryLike[],
): Map<string, { entry: BranchEntryLike; index: number }[]> {
  const childrenByParent = new Map<string, { entry: BranchEntryLike; index: number }[]>()
  for (let i = 0; i < entries.length; i++) {
    const entry = entries[i]
    if (typeof entry?.parentId !== 'string') continue
    let list = childrenByParent.get(entry.parentId)
    if (list === undefined) {
      list = []
      childrenByParent.set(entry.parentId, list)
    }
    list.push({ entry, index: i })
  }
  return childrenByParent
}

function findMetadataDescendantCheckpoints(
  rootId: string,
  childrenByParent: ReadonlyMap<string, readonly { entry: BranchEntryLike; index: number }[]>,
  visited: Set<string>,
): SessionCheckpoint[] {
  const found: { cp: SessionCheckpoint; index: number }[] = []
  const stack = [rootId]
  while (stack.length > 0) {
    const children = childrenByParent.get(stack.pop()!)
    if (children === undefined) continue
    for (const { entry, index } of children) {
      if (typeof entry.type !== 'string' || !NON_TURN_METADATA_TYPES.has(entry.type)) continue
      if (typeof entry.id === 'string') {
        if (visited.has(entry.id)) continue
        visited.add(entry.id)
        stack.push(entry.id)
      }
      const cp = extractRawCheckpoint(entry)
      if (cp !== undefined) found.push({ cp, index })
    }
  }
  found.sort((a, b) => b.index - a.index)
  return found.map((item) => item.cp)
}

function normPath(pathValue: string): string {
  const resolved = resolve(pathValue)
  return process.platform === 'win32' ? resolved.toLowerCase() : resolved
}

function isUnderTrustedSessionDir(realParentFile: string, sessionManager: BranchSessionManager): boolean {
  const roots: string[] = []
  const sessionDir = sessionManager.getSessionDir?.()
  if (typeof sessionDir === 'string' && sessionDir.length > 0) roots.push(sessionDir)
  try {
    roots.push(join(getAgentDir(), 'sessions'))
  } catch {
    // Ignore when agent dir is unavailable.
  }
  for (const root of roots) {
    if (!isAbsolute(root)) continue
    try {
      const st = lstatOrMissing(root)
      if (st === undefined || st.isSymbolicLink() || !st.isDirectory()) continue
      if (isPathContained(realpathSync(root), realParentFile)) return true
    } catch {
      continue
    }
  }
  return false
}

function sameFileIdentity(
  a: { readonly ino: bigint; readonly dev: bigint },
  b: { readonly ino: bigint; readonly dev: bigint },
): boolean {
  if (a.ino !== b.ino) return false
  if (a.dev !== 0n && b.dev !== 0n && a.dev !== b.dev) return false
  return true
}

function readTrustedForkParent(
  previousSessionFile: string,
  sessionManager: BranchSessionManager,
): SessionEntry[] | undefined {
  const header = sessionManager.getHeader?.()
  if (!header || typeof header.parentSession !== 'string' || header.parentSession.length === 0) {
    return undefined
  }
  if (normPath(previousSessionFile) !== normPath(header.parentSession)) return undefined
  const childFile = sessionManager.getSessionFile?.()
  if (typeof childFile === 'string' && childFile.length > 0 && normPath(childFile) === normPath(previousSessionFile)) {
    return undefined
  }
  let fd: number | undefined
  try {
    const pathStat = lstatBigIntOrMissing(previousSessionFile)
    if (pathStat === undefined || pathStat.isSymbolicLink() || !pathStat.isFile()) return undefined
    const realParent = realpathSync(previousSessionFile)
    if (!isUnderTrustedSessionDir(realParent, sessionManager)) return undefined
    const realStat = lstatBigIntOrMissing(realParent)
    if (
      realStat === undefined ||
      realStat.isSymbolicLink() ||
      !realStat.isFile() ||
      !sameFileIdentity(pathStat, realStat)
    ) {
      return undefined
    }
    fd = openSync(
      realParent,
      fsConstants.O_RDONLY | (fsConstants.O_NOFOLLOW ?? 0) | (fsConstants.O_NONBLOCK ?? 0),
    )
    const fdStat = fstatSync(fd, { bigint: true })
    if (
      !fdStat.isFile() ||
      fdStat.size <= 0n ||
      fdStat.size > BigInt(MAX_FORK_PARENT_BYTES) ||
      !sameFileIdentity(realStat, fdStat)
    ) {
      return undefined
    }
    const chunks: Buffer[] = []
    let totalBytes = 0
    const buf = Buffer.allocUnsafe(64 * 1024)
    while (totalBytes <= MAX_FORK_PARENT_BYTES) {
      const n = readSync(fd, buf, 0, buf.length, null)
      if (n === 0) break
      totalBytes += n
      if (totalBytes > MAX_FORK_PARENT_BYTES) return undefined
      chunks.push(Buffer.from(buf.subarray(0, n)))
    }
    const parsed = parseSessionEntries(Buffer.concat(chunks, totalBytes).toString('utf8'))
    const parentHeader = parsed[0] as SessionHeader | undefined
    if (
      !parentHeader ||
      parentHeader.type !== 'session' ||
      typeof parentHeader.id !== 'string' ||
      parentHeader.id.length === 0 ||
      parentHeader.id === header.id
    ) {
      return undefined
    }
    return parsed
      .slice(1)
      .filter((e): e is SessionEntry => e !== null && typeof e === 'object' && e.type !== 'session')
  } catch {
    return undefined
  } finally {
    if (fd !== undefined) {
      try {
        closeSync(fd)
      } catch {
        // Ignore close errors.
      }
    }
  }
}

function resolveNonLabelParentId(
  entry: BranchEntryLike,
  parentById: ReadonlyMap<string, BranchEntryLike>,
): string | null | undefined {
  let currId = typeof entry.parentId === 'string' ? entry.parentId : null
  const visited = new Set<string>()
  while (currId !== null) {
    if (visited.has(currId)) return undefined
    visited.add(currId)
    const curr = parentById.get(currId)
    if (!curr) return undefined
    if (curr.type !== 'label') return curr.id as string
    currId = typeof curr.parentId === 'string' ? curr.parentId : null
  }
  return null
}

function resolveCompactionFirstKeptFromParentPath(
  parentCompaction: BranchEntryLike,
  parentById: ReadonlyMap<string, BranchEntryLike>,
): string | undefined {
  if (
    typeof parentCompaction.firstKeptEntryId !== 'string' ||
    parentCompaction.firstKeptEntryId.length === 0
  ) {
    return undefined
  }
  const targetId = parentCompaction.firstKeptEntryId
  let lastNonLabelId =
    typeof parentCompaction.id === 'string' && parentCompaction.id.length > 0
      ? parentCompaction.id
      : undefined
  let currId = typeof parentCompaction.parentId === 'string' ? parentCompaction.parentId : null
  const visited = new Set<string>()
  if (typeof parentCompaction.id === 'string') visited.add(parentCompaction.id)
  while (currId !== null) {
    if (visited.has(currId)) return undefined
    visited.add(currId)
    const curr = parentById.get(currId)
    if (!curr) return undefined
    if (curr.id === targetId) {
      return curr.type === 'label' ? lastNonLabelId : undefined
    }
    if (curr.type !== 'label') {
      lastNonLabelId = typeof curr.id === 'string' && curr.id.length > 0 ? curr.id : undefined
    }
    currId = typeof curr.parentId === 'string' ? curr.parentId : null
  }
  return undefined
}

function verifyForkCommonChain(
  childBranch: readonly BranchEntryLike[],
  parentById: ReadonlyMap<string, BranchEntryLike>,
): boolean {
  const childNonLabel = childBranch.filter((e) => e.type !== 'label')
  if (childNonLabel.length === 0) return false
  for (let i = 0; i < childNonLabel.length; i++) {
    const child = childNonLabel[i]!
    if (typeof child.id !== 'string' || child.id.length === 0) return false
    const parent = parentById.get(child.id)
    if (!parent || parent.type !== child.type) return false
    const { parentId: _cp, firstKeptEntryId: _cf, ...childBody } = child
    const { parentId: _pp, firstKeptEntryId: _pf, ...parentBody } = parent
    if (digest(childBody) !== digest(parentBody)) return false
    if (
      child.type === 'compaction' &&
      parent.firstKeptEntryId !== child.firstKeptEntryId &&
      resolveCompactionFirstKeptFromParentPath(parent, parentById) !== child.firstKeptEntryId
    ) {
      return false
    }
    const expectedPrevId = i === 0 ? null : (childNonLabel[i - 1]!.id as string)
    if (resolveNonLabelParentId(parent, parentById) !== expectedPrevId) return false
  }
  return true
}

export function checkpointDedupKey(
  cp: SessionCheckpoint | SessionRecoveryRef,
  anchorEntryId: string,
): string {
  const resolvedToolsDigest =
    cp.toolsDigest ??
    ('advertisedTools' in cp && cp.advertisedTools !== undefined
      ? digest(cp.advertisedTools)
      : '')
  const canonicalKnownTools =
    cp.knownTools !== undefined
      ? digest(
          Object.entries(cp.knownTools).sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0)),
        )
      : ''
  return [
    cp.acpSessionId,
    String(cp.lastStepIdx),
    String(cp.lastGenMetaIdx),
    String(cp.lastExecMetaIdx),
    anchorEntryId,
    cp.systemHash,
    resolvedToolsDigest,
    canonicalKnownTools,
    cp.projectionDigest ?? '',
    cp.trajectoryDigest ?? '',
    'issuedIds' in cp ? digest(cp.issuedIds) : '',
    'piSessionId' in cp ? cp.piSessionId : '',
    'compactionId' in cp ? (cp.compactionId ?? '') : '',
    cp.model ?? '',
    cp.effort ?? '',
    String(cp.hasHistory),
  ].join('\0')
}

/**
 * Inspect the committed Pi branch in O(N), track committed vs projected tool
 * state, discover and validate all ordered checkpoint candidates (with single
 * metadata traversal and optional trusted fork-parent fallback/retention), and
 * evaluate settle anchor validity.
 */
export function inspectCommittedBranch(
  sessionManager: BranchSessionManager | undefined,
  provider: string,
  options?: {
    readonly forkPreviousSessionFile?: string
    readonly retainedForkCandidates?: readonly RetainedForkCandidate[]
  },
): BranchInspection {
  const sessionId = sessionManager?.getSessionId?.() ?? ''
  const leafId = typeof sessionManager?.getLeafId === 'function' ? sessionManager.getLeafId() : null
  let rawEntries: readonly BranchEntryLike[] | undefined
  const getRawEntries = (): readonly BranchEntryLike[] =>
    (rawEntries ??=
      typeof sessionManager?.getEntries === 'function' ? sessionManager.getEntries() : [])

  const branch: readonly BranchEntryLike[] =
    typeof sessionManager?.getBranch === 'function'
      ? sessionManager.getBranch()
      : reconstructBranchFromEntries(getRawEntries(), leafId)

  const branchIndexById = new Map<string, number>()
  const branchEntryIds: string[] = []
  let compactionIdx = -1
  let compactionId: string | undefined
  let latestRewriteId: string | undefined
  let lastAssistantIdx = -1
  const committedTools = new ToolBatchTracker()
  const editedEntryIds = new Set<string>()

  for (let i = 0; i < branch.length; i++) {
    const entry = branch[i]!
    if (typeof entry.id === 'string' && entry.id.length > 0) {
      branchIndexById.set(entry.id, i)
      branchEntryIds.push(entry.id)
    }
    if (entry.type === 'compaction') {
      compactionIdx = i
      compactionId = typeof entry.id === 'string' ? entry.id : undefined
      committedTools.closeBatch()
    } else if (entry.type === 'branch_summary' || entry.type === 'custom_message') {
      committedTools.closeBatch()
    }
    if (entry.type === 'context_edit' && typeof entry.targetId === 'string') {
      editedEntryIds.add(entry.targetId)
    }
    if (entry.type === 'message') {
      if (entry.message?.role === 'assistant') {
        lastAssistantIdx = i
        committedTools.recordAssistant(extractToolCallIds(entry))
      } else if (
        entry.message?.role === 'toolResult' &&
        typeof entry.message.toolCallId === 'string'
      ) {
        committedTools.recordToolResult(entry.message.toolCallId)
      } else {
        committedTools.closeBatch()
      }
    }
  }

  for (let i = branch.length - 1; i >= 0; i--) {
    const entry = branch[i]!
    if (isRealRewrite(entry, i, branch, branchIndexById)) {
      latestRewriteId =
        typeof entry.id === 'string' && entry.id.length > 0 ? entry.id : `${i}:${String(entry.type)}`
      break
    }
  }

  const committedToolCallIds = committedTools.committed
  const completedToolCallIds = committedTools.completed()
  const pendingToolCallIds = committedTools.pending()

  let hasRewriteAfterLastAssistant = lastAssistantIdx < 0 && latestRewriteId !== undefined
  if (lastAssistantIdx >= 0) {
    for (let i = lastAssistantIdx + 1; i < branch.length; i++) {
      if (isRealRewrite(branch[i], i, branch, branchIndexById)) {
        hasRewriteAfterLastAssistant = true
        break
      }
    }
  }

  const fullProjection = projectFullBranch(branch, sessionManager)
  const scan =
    fullProjection !== undefined
      ? scanProjectionLinear(fullProjection, editedEntryIds, provider)
      : undefined

  let anchorEvidence: CheckpointAnchorEvidence | undefined
  if (!hasRewriteAfterLastAssistant && lastAssistantIdx > compactionIdx && scan !== undefined) {
    const lastEntryId = branch[lastAssistantIdx]?.id
    if (typeof lastEntryId === 'string' && scan.lastProjectedEntryId === lastEntryId) {
      const snapshot = scan.anchorSnapshots.get(lastEntryId)
      if (snapshot !== undefined) {
        anchorEvidence = {
          anchorEntryId: lastEntryId,
          leafId,
          prefixIds: scan.sharedPrefixIds.slice(0, snapshot.prefixCount),
          branchPayloadDigest: snapshot.branchPayloadDigest,
          isCleanAssistant: true,
          anchorText: snapshot.anchorText,
          anchorHasImage: snapshot.anchorHasImage,
        }
      }
    }
  }

  const allEntries = getRawEntries()
  const childrenByParent = allEntries.length > 0 ? buildChildrenIndex(allEntries) : undefined
  const dedup = new Set<string>()
  const ordered: { branchIdx: number; cp: SessionCheckpoint }[] = []
  const refDedup = new Set<string>()
  const orderedRefs: SessionRecoveryRef[] = []
  const coveredAnchors = new Set<string>()
  const visitedMetadata = new Set<string>()

  const pushValid = (cp: SessionCheckpoint, branchIdx: number, bound: number): string | undefined => {
    const anchorEntryId = validateCandidate(
      cp,
      branch,
      branchIdx,
      compactionIdx,
      bound,
      provider,
      scan,
    )
    if (anchorEntryId === undefined) return undefined
    coveredAnchors.add(anchorEntryId)
    const key = checkpointDedupKey(cp, anchorEntryId)
    if (!dedup.has(key)) {
      dedup.add(key)
      ordered.push({ branchIdx, cp })
    }
    return anchorEntryId
  }

  const minEditedAtIdx = new Array<number>(branch.length).fill(Number.POSITIVE_INFINITY)
  let minEditedTargetIdx = Number.POSITIVE_INFINITY
  let hasUnknownRewriteTarget = false
  for (let i = branch.length - 1; i > compactionIdx; i--) {
    const entry = branch[i]!
    if (entry.type === 'context_edit') {
      const targetIdx =
        typeof entry.targetId === 'string' && entry.targetId.length > 0
          ? branchIndexById.get(entry.targetId)
          : undefined
      if (targetIdx === undefined) {
        hasUnknownRewriteTarget = true
        minEditedAtIdx[i] = -1
        break
      }
      if (targetIdx < minEditedTargetIdx) minEditedTargetIdx = targetIdx
      minEditedAtIdx[i] = minEditedTargetIdx
      continue
    }
    minEditedAtIdx[i] = minEditedTargetIdx

    const directRef = extractRawRecoveryRef(entry)
    if (
      directRef !== undefined &&
      validateRecoveryRef(
        directRef,
        branch,
        branchIndexById,
        i,
        compactionIdx,
        minEditedTargetIdx,
        sessionId,
        compactionId,
        scan,
      )
    ) {
      const refKey = checkpointDedupKey(directRef, directRef.anchorEntryId)
      if (!refDedup.has(refKey)) {
        refDedup.add(refKey)
        orderedRefs.push(directRef)
      }
    }

    if (i >= minEditedTargetIdx) continue

    const directCp = extractRawCheckpoint(entry)
    if (directCp !== undefined) pushValid(directCp, i, minEditedTargetIdx)

    if (
      childrenByParent !== undefined &&
      typeof entry.id === 'string' &&
      entry.id.length > 0 &&
      (entry.type === 'message' ||
        (typeof entry.type === 'string' && NON_TURN_METADATA_TYPES.has(entry.type)))
    ) {
      for (const descCp of findMetadataDescendantCheckpoints(
        entry.id,
        childrenByParent,
        visitedMetadata,
      )) {
        pushValid(descCp, i, minEditedTargetIdx)
      }
      if (typeof entry.type === 'string' && NON_TURN_METADATA_TYPES.has(entry.type)) {
        visitedMetadata.add(entry.id)
      }
    }
  }

  const retainedForkCandidates: RetainedForkCandidate[] = []

  // Apply already-imported fork candidates without reopening parent file.
  if (options?.retainedForkCandidates && options.retainedForkCandidates.length > 0) {
    const byAnchor = new Map<string, SessionCheckpoint[]>()
    for (const item of options.retainedForkCandidates) {
      let list = byAnchor.get(item.anchorEntryId)
      if (list === undefined) {
        list = []
        byAnchor.set(item.anchorEntryId, list)
      }
      list.push(item.cp)
    }
    for (let i = branch.length - 1; i > compactionIdx; i--) {
      const bound = minEditedAtIdx[i]!
      if (bound < 0) break
      if (i >= bound) continue
      const entry = branch[i]!
      if (
        entry.type !== 'message' ||
        entry.message?.role !== 'assistant' ||
        typeof entry.id !== 'string' ||
        coveredAnchors.has(entry.id)
      ) {
        continue
      }
      const retained = byAnchor.get(entry.id)
      if (retained === undefined) continue
      for (const cp of retained) {
        if (pushValid(cp, i, bound) !== undefined) {
          retainedForkCandidates.push({ anchorEntryId: entry.id, cp })
        }
      }
    }
    ordered.sort((a, b) => b.branchIdx - a.branchIdx)
  }

  // Trusted fork-parent read-only fallback ONLY when child branch has an uncovered assistant anchor.
  if (
    typeof options?.forkPreviousSessionFile === 'string' &&
    options.forkPreviousSessionFile.length > 0 &&
    sessionManager !== undefined
  ) {
    const uncoveredIndices: number[] = []
    for (let i = branch.length - 1; i > compactionIdx; i--) {
      const bound = minEditedAtIdx[i]!
      if (bound < 0) break
      if (i >= bound) continue
      const entry = branch[i]!
      if (
        entry.type === 'message' &&
        entry.message?.role === 'assistant' &&
        typeof entry.id === 'string' &&
        !coveredAnchors.has(entry.id)
      ) {
        uncoveredIndices.push(i)
      }
    }
    if (uncoveredIndices.length > 0) {
      const parentEntries = readTrustedForkParent(options.forkPreviousSessionFile, sessionManager)
      if (parentEntries !== undefined) {
        const parentById = new Map<string, BranchEntryLike>()
        let hasDuplicateParentId = false
        for (const entry of parentEntries) {
          if (typeof entry.id === 'string' && entry.id.length > 0) {
            if (parentById.has(entry.id)) {
              hasDuplicateParentId = true
              break
            }
            parentById.set(entry.id, entry)
          }
        }
        if (!hasDuplicateParentId) {
          const parentChildren = buildChildrenIndex(parentEntries)
          if (verifyForkCommonChain(branch, parentById)) {
            const parentVisited = new Set<string>()
            for (const i of uncoveredIndices) {
              const entryId = branch[i]!.id as string
              const bound = minEditedAtIdx[i]!
              for (const parentCp of findMetadataDescendantCheckpoints(
                entryId,
                parentChildren,
                parentVisited,
              )) {
                if (pushValid(parentCp, i, bound) !== undefined) {
                  retainedForkCandidates.push({ anchorEntryId: entryId, cp: parentCp })
                }
              }
            }
            ordered.sort((a, b) => b.branchIdx - a.branchIdx)
          }
        }
      }
    }
  }

  const toolAnchors: ToolAnchorEvidence[] = []
  if (!hasUnknownRewriteTarget && scan !== undefined) {
    for (let i = branch.length - 1; i > compactionIdx; i--) {
      const bound = minEditedAtIdx[i]!
      if (bound < 0) break
      if (i >= bound) continue
      const entry = branch[i]!
      if (
        entry.type === 'message' &&
        entry.message?.role === 'toolResult' &&
        typeof entry.id === 'string'
      ) {
        const snapshot = scan.toolAnchorSnapshots.get(entry.id)
        if (snapshot !== undefined) {
          toolAnchors.push({
            anchorEntryId: entry.id,
            leafId,
            ...(compactionId !== undefined ? { compactionId } : {}),
            coveredCount: snapshot.prefixCount,
            prefixIds: scan.strictPrefixIds,
            branchPayloadDigest: snapshot.branchPayloadDigest,
          })
        }
      }
    }
  }

  const candidates = ordered.map((item) => item.cp)
  const recoveryRefs = orderedRefs
  const state: CommittedBranchState = {
    sessionId,
    leafId,
    branchEntryIds,
    ...(compactionId !== undefined ? { compactionId } : {}),
    committedToolCallIds,
    completedToolCallIds,
    pendingToolCallIds,
    projectedToolCallIds: scan?.projectedToolCallIds ?? new Set<string>(),
    projectedToolResultIds: scan?.projectedToolResultIds ?? new Set<string>(),
    ...(scan !== undefined ? { projectedStrictKeys: scan.projectedStrictKeys } : {}),
    candidates,
    recoveryRefs,
  }
  return {
    state,
    candidates,
    recoveryRefs,
    ...(anchorEvidence !== undefined ? { anchorEvidence } : {}),
    toolAnchors,
    ...(latestRewriteId !== undefined ? { latestRewriteId } : {}),
    hasRewriteAfterLastAssistant,
    retainedForkCandidates,
  }
}
