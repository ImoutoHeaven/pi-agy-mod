import {
  BorderedLoader,
  type ExtensionAPI,
  type ProviderModelConfig,
  type ExtensionContext,
} from '@earendil-works/pi-coding-agent'
import {
  AntigravityRuntime,
  parseSessionCheckpoint,
  type RuntimeHost,
  type SessionCheckpoint,
} from './src/runtime.ts'
import {
  asQuotaDisplay,
  DEFAULT_CONFIG,
  DEFAULT_QUOTA_DISPLAY,
  readQuotaDisplayPreference,
  writeQuotaDisplayPreference,
  type QuotaDisplay,
} from './src/config.ts'
import { spawnAcp, runCommand } from './src/host.ts'
import { streamPi, type StreamRuntime } from './src/pi-stream.ts'
import {
  displayFraction,
  formatQuota,
  formatStatus,
  formatQuotaStatus,
} from './src/format.ts'
import type { QuotaSnapshot } from './src/quota.ts'
import { quotaForModel } from './src/quota-match.ts'
import { abortable, deferred } from './src/util.ts'

export default function (
  pi: ExtensionAPI,
  host: Partial<Pick<RuntimeHost, 'runCommand' | 'spawnAcp' | 'quotaNow'>> & {
    createRuntime?: (runtimeHost: RuntimeHost) => AntigravityRuntime
    requireDoorstop?: boolean
  } = {},
) {
  const envQuotaDisplay = asQuotaDisplay(process.env.PI_AGY_QUOTA_DISPLAY)
  const debug = process.env.PI_AGY_DEBUG === '1'
  const config = {
    ...DEFAULT_CONFIG,
    command: process.env.PI_AGY_COMMAND || '',
    home: process.env.PI_AGY_HOME || '',
    ...(host.requireDoorstop !== undefined
      ? { requireDoorstop: host.requireDoorstop }
      : {}),
  }
  type RuntimeState =
    | { kind: 'active'; runtime: AntigravityRuntime }
    | { kind: 'resetting'; promise: Promise<void>; previous: AntigravityRuntime }
    | { kind: 'disposed' }
  let refreshDepth = 0
  let uiEpoch = 0
  let state!: RuntimeState
  const currentState = (): RuntimeState => state
  const activeRuntime = (): AntigravityRuntime | undefined =>
    state.kind === 'active' ? state.runtime : undefined
  const createRuntime = () => {
    let instance!: AntigravityRuntime
    const runtimeHost: RuntimeHost = {
      config,
      spawnAcp: host.spawnAcp ?? spawnAcp,
      runCommand: host.runCommand ?? runCommand,
      quotaNow: host.quotaNow,
      log: {
        info: () => {},
        warn: debug
          ? (message) => {
              process.stderr.write(`[pi-agy-acp] ${message}\n`)
            }
          : () => {},
      },
      onModelsChanged: () => {
        if (refreshDepth === 0 && activeRuntime() === instance) register()
      },
    }
    instance = host.createRuntime
      ? host.createRuntime(runtimeHost)
      : new AntigravityRuntime(runtimeHost)
    return instance
  }
  const initialRuntime = createRuntime()
  state = { kind: 'active', runtime: initialRuntime }
  const home = initialRuntime.status().home
  let quotaDisplay: QuotaDisplay =
    envQuotaDisplay ??
    readQuotaDisplayPreference(home) ??
    DEFAULT_QUOTA_DISPLAY
  const waitForActiveRuntime = async (
    signal?: AbortSignal,
  ): Promise<AntigravityRuntime> => {
    for (;;) {
      const current = currentState()
      if (current.kind === 'active') return current.runtime
      if (current.kind === 'disposed')
        throw new Error('Antigravity ACP runtime is disposed.')
      await abortable(current.promise, signal)
    }
  }
  const streamRuntime: StreamRuntime = {
    async *stream(request) {
      const current = await waitForActiveRuntime(request.signal)
      const ephemeral =
        request.ephemeral === true ||
        !request.sessionId ||
        (activeSessions.size > 0 && !activeSessions.has(request.sessionId))
      yield* current.stream({ ...request, ephemeral })
    },
  }
  const models = (
    target: AntigravityRuntime | undefined = activeRuntime(),
  ): ProviderModelConfig[] => {
    if (!target) return []
    const input = target.catalog.inputModalities()
    return target.catalog.list().map((m) => {
      const efforts = target.catalog.effortsFor(m.id)
      return {
        id: m.id,
        name: m.name,
        input,
        reasoning: efforts.length > 0,
        thinkingLevelMap:
          efforts.length > 0
            ? {
                off: null,
                minimal: null,
                low: efforts.includes('low') ? 'low' : null,
                medium: efforts.includes('medium') ? 'medium' : null,
                high: efforts.includes('high') ? 'high' : null,
                xhigh: efforts.includes('xhigh') ? 'xhigh' : null,
                max: efforts.includes('max') ? 'max' : null,
              }
            : undefined,
        cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
        contextWindow: target.contextWindowFor(m.id),
        maxTokens: 65536,
      }
    })
  }
  const register = () =>
    pi.registerProvider(config.provider, {
      name: config.displayName,
      api: 'antigravity-acp',
      baseUrl: 'acp://local',
      apiKey: 'local-agy',
      models: models(),
      streamSimple: (model, context, options) =>
        streamPi(streamRuntime, model, context, options),
      refreshModels: async (context) => {
        refreshDepth++
        try {
          let current = activeRuntime()
          if (context?.allowNetwork !== false && !context?.signal?.aborted) {
            current = await waitForActiveRuntime(context?.signal)
            await current.warmup({
              force: context?.force,
              signal: context?.signal,
            })
          }
          return models(current)
        } finally {
          refreshDepth--
        }
      },
    })
  register()
  interface PendingSettle {
    runtime: AntigravityRuntime
    ctx: ExtensionContext
    model: ExtensionContext['model']
  }
  let pendingSettle: PendingSettle | undefined
  const warned = new Set<string>()
  const uiSessions = new Set<string>()
  const activeSessions = new Set<string>()
  const trackSession = (ctx?: ExtensionContext) => {
    const sid = ctx?.sessionManager?.getSessionId?.()
    if (!sid) return
    activeSessions.add(sid)
    if (ctx?.hasUI) uiSessions.add(sid)
  }
  const clearStatusDisplay = (ctx?: ExtensionContext) => {
    if (currentState().kind !== 'disposed' && ctx?.hasUI)
      ctx.ui.setStatus(config.provider, undefined)
  }
  const invalidatePendingUi = () => {
    uiEpoch++
    pendingSettle = undefined
  }
  const updateStatus = (
    ctx: ExtensionContext,
    snapshot?: QuotaSnapshot,
    model = ctx.model,
  ) => {
    if (
      currentState().kind === 'active' &&
      ctx.hasUI &&
      model?.provider === config.provider
    )
      ctx.ui.setStatus(
        config.provider,
        snapshot
          ? formatQuotaStatus(snapshot, model, quotaDisplay)
          : undefined,
      )
  }
  const CHECKPOINT_ENTRY_TYPE = 'pi-agy-checkpoint'
  const BOUNDARY_REWRITE_TYPES = new Set(['compaction', 'context_edit'])
  const NON_TURN_METADATA_TYPES = new Set([
    'custom',
    'label',
    'model_change',
    'thinking_level_change',
    'usage',
    'session_info',
  ])
  const lastPersistedCheckpoint = new Map<string, string>()
  const lastHandledRewriteId = new Map<string, string>()
  const reset = (): Promise<void> => {
    invalidatePendingUi()
    warned.clear()
    lastPersistedCheckpoint.clear()
    lastHandledRewriteId.clear()
    const current = currentState()
    if (current.kind === 'disposed') return Promise.resolve()
    if (current.kind === 'resetting') return current.promise
    const previous = current.runtime
    const done = deferred<void>()
    state = { kind: 'resetting', promise: done.promise, previous }
    const finish = () => {
      const latest = currentState()
      if (latest.kind === 'resetting' && latest.promise === done.promise)
        state = { kind: 'active', runtime: createRuntime() }
    }
    try {
      void Promise.resolve(previous.dispose({ preserveArtifacts: true })).then(
        () => {
          finish()
          done.resolve()
        },
        (error) => {
          finish()
          done.reject(error instanceof Error ? error : new Error(String(error)))
        },
      )
    } catch (error) {
      finish()
      done.reject(error instanceof Error ? error : new Error(String(error)))
    }
    return done.promise
  }
  type EntryLike = {
    id?: unknown
    parentId?: unknown
    type?: unknown
    customType?: unknown
    data?: unknown
    targetId?: unknown
    replacement?: unknown
    message?: { role?: unknown; stopReason?: unknown }
  }
  const isBoundaryRewrite = (entry: EntryLike | undefined): boolean =>
    typeof entry?.type === 'string' && BOUNDARY_REWRITE_TYPES.has(entry.type)
  const trailingBoundaryRewriteId = (
    sessionManager?: ExtensionContext['sessionManager'],
  ): string | undefined => {
    if (typeof sessionManager?.getBranch !== 'function') return undefined
    const branch = sessionManager.getBranch() as readonly EntryLike[]
    let anchorIdx = -1
    for (let i = branch.length - 1; i >= 0; i--) {
      const entry = branch[i]
      if (
        entry?.type === 'message' &&
        entry.message?.role !== 'bashExecution'
      ) {
        anchorIdx = i
        break
      }
    }
    const anchor = anchorIdx >= 0 ? branch[anchorIdx] : undefined
    const isErrorAssistantAnchor =
      anchor?.message?.role === 'assistant' &&
      anchor.message?.stopReason === 'error' &&
      typeof anchor.id === 'string'
    for (let i = branch.length - 1; i > anchorIdx; i--) {
      const entry = branch[i]
      if (!isBoundaryRewrite(entry)) continue
      // Pi auto-retry appends a null-replacement context_edit to omit the failed
      // assistant attempt; preserve the live session and failedTurn tracking for it.
      if (
        entry?.type === 'context_edit' &&
        entry.replacement === null &&
        isErrorAssistantAnchor &&
        entry.targetId === anchor.id
      ) {
        continue
      }
      return typeof entry?.id === 'string' && entry.id.length > 0
        ? entry.id
        : `${i}:${String(entry?.type)}`
    }
    return undefined
  }
  const syncHandledRewrite = (
    sid: string | undefined,
    sessionManager?: ExtensionContext['sessionManager'],
  ): void => {
    if (!sid) return
    const rewriteId = trailingBoundaryRewriteId(sessionManager)
    if (rewriteId !== undefined) lastHandledRewriteId.set(sid, rewriteId)
    else lastHandledRewriteId.delete(sid)
  }
  const resetPreservingArtifacts = (
    runtime: AntigravityRuntime,
    sid?: string,
  ): Promise<void> | undefined => {
    if (sid) return runtime.resetConversation(sid, { preserveArtifacts: true })
    if (activeSessions.size <= 1) {
      return runtime.resetConversations({ preserveArtifacts: true })
    }
    return undefined
  }
  const resetAndStageCheckpoint = async (
    current: AntigravityRuntime,
    sid: string | undefined,
    sessionManager?: ExtensionContext['sessionManager'],
  ): Promise<void> => {
    await resetPreservingArtifacts(current, sid)
    if (sid && activeRuntime() === current) {
      const cp = findBranchCheckpoint(sessionManager)
      if (cp !== undefined) current.stageCheckpoint(sid, cp)
    }
  }
  const findBranchCheckpoint = (
    sessionManager?: ExtensionContext['sessionManager'],
  ): SessionCheckpoint | undefined => {
    if (!sessionManager) return undefined
    const extract = (entry: unknown): SessionCheckpoint | undefined => {
      if (
        entry !== null &&
        typeof entry === 'object' &&
        (entry as EntryLike).type === 'custom' &&
        (entry as EntryLike).customType === CHECKPOINT_ENTRY_TYPE
      ) {
        return parseSessionCheckpoint((entry as EntryLike).data)
      }
      return undefined
    }
    let entries: readonly EntryLike[] | undefined
    const getEntries = (): readonly EntryLike[] => {
      if (entries === undefined) {
        entries =
          typeof sessionManager.getEntries === 'function'
            ? (sessionManager.getEntries() as readonly EntryLike[])
            : []
      }
      return entries
    }
    let childrenByParent:
      | Map<string, { entry: EntryLike; index: number }[]>
      | undefined
    const findMetadataDescendant = (
      rootId: string,
    ): SessionCheckpoint | undefined => {
      const allEntries = getEntries()
      if (allEntries.length === 0) return undefined
      if (childrenByParent === undefined) {
        childrenByParent = new Map()
        for (let i = 0; i < allEntries.length; i++) {
          const entry = allEntries[i]
          if (typeof entry?.parentId !== 'string') continue
          let list = childrenByParent.get(entry.parentId)
          if (list === undefined) {
            list = []
            childrenByParent.set(entry.parentId, list)
          }
          list.push({ entry, index: i })
        }
      }
      let best: { cp: SessionCheckpoint; index: number } | undefined
      const visited = new Set<string>([rootId])
      const stack = [rootId]
      while (stack.length > 0) {
        const parentId = stack.pop()!
        const children = childrenByParent.get(parentId)
        if (children === undefined) continue
        for (const { entry, index } of children) {
          const cp = extract(entry)
          if (cp !== undefined && (best === undefined || index > best.index)) {
            best = { cp, index }
          }
          if (
            typeof entry.type === 'string' &&
            NON_TURN_METADATA_TYPES.has(entry.type) &&
            typeof entry.id === 'string' &&
            !visited.has(entry.id)
          ) {
            visited.add(entry.id)
            stack.push(entry.id)
          }
        }
      }
      return best?.cp
    }
    if (typeof sessionManager.getBranch === 'function') {
      const branch = sessionManager.getBranch() as readonly EntryLike[]
      let branchIndexById: Map<string, number> | undefined
      let minEditedTargetIdx = Number.POSITIVE_INFINITY
      for (let i = branch.length - 1; i >= 0; i--) {
        const entry = branch[i]
        if (entry?.type === 'compaction') break
        if (entry?.type === 'context_edit') {
          if (typeof entry.targetId !== 'string' || entry.targetId.length === 0) {
            break
          }
          if (branchIndexById === undefined) {
            branchIndexById = new Map()
            for (let j = 0; j < branch.length; j++) {
              const id = branch[j]?.id
              if (typeof id === 'string') branchIndexById.set(id, j)
            }
          }
          const targetIdx = branchIndexById.get(entry.targetId)
          if (targetIdx === undefined) break
          if (targetIdx < minEditedTargetIdx) minEditedTargetIdx = targetIdx
          continue
        }
        if (i >= minEditedTargetIdx) continue
        const cp = extract(entry)
        if (cp !== undefined) return cp
        if (
          (i === branch.length - 1 ||
            entry?.type === 'message' ||
            entry?.type === 'custom_message') &&
          typeof entry?.id === 'string'
        ) {
          const attached = findMetadataDescendant(entry.id)
          if (attached !== undefined) return attached
        }
      }
      return undefined
    }
    if (typeof sessionManager.getLeafId === 'function') {
      const leafId = sessionManager.getLeafId()
      if (typeof leafId === 'string' && leafId.length > 0) {
        const leafEntry = getEntries().find((entry) => entry?.id === leafId)
        if (isBoundaryRewrite(leafEntry)) return undefined
        const cp = extract(leafEntry)
        if (cp !== undefined) return cp
        return findMetadataDescendant(leafId)
      }
    }
    return undefined
  }
  pi.on('session_tree', async (_event, ctx) => {
    trackSession(ctx)
    const sid = ctx?.sessionManager?.getSessionId?.()
    if (sid) lastPersistedCheckpoint.delete(sid)
    syncHandledRewrite(sid, ctx?.sessionManager)
    const current = activeRuntime()
    if (!current) return
    await resetAndStageCheckpoint(current, sid, ctx?.sessionManager)
  })
  pi.on('session_compact', (_event, ctx) => {
    trackSession(ctx)
    const sid = ctx?.sessionManager?.getSessionId?.()
    if (sid) lastPersistedCheckpoint.delete(sid)
    syncHandledRewrite(sid, ctx?.sessionManager)
    const current = activeRuntime()
    if (!current) return
    return resetPreservingArtifacts(current, sid)
  })
  pi.on('before_agent_start', (_event, ctx) => {
    trackSession(ctx)
  })
  pi.on('turn_start', async (_event, ctx) => {
    trackSession(ctx)
    const sid = ctx?.sessionManager?.getSessionId?.()
    const rewriteId = trailingBoundaryRewriteId(ctx?.sessionManager)
    if (rewriteId === undefined) return
    const current = activeRuntime()
    if (!current) return
    if (sid && lastHandledRewriteId.get(sid) === rewriteId) return
    if (sid) {
      lastHandledRewriteId.set(sid, rewriteId)
      lastPersistedCheckpoint.delete(sid)
    }
    await resetAndStageCheckpoint(current, sid, ctx?.sessionManager)
  })
  pi.on('session_start', async (event, ctx) => {
    trackSession(ctx)
    if (ctx?.hasUI) {
      invalidatePendingUi()
      clearStatusDisplay(ctx)
    }
    const epoch = uiEpoch
    let current: AntigravityRuntime
    try {
      current = await waitForActiveRuntime()
    } catch {
      return
    }
    const sid = ctx?.sessionManager?.getSessionId?.()
    syncHandledRewrite(sid, ctx?.sessionManager)
    if (['new', 'resume', 'fork'].includes(event.reason)) {
      await resetPreservingArtifacts(current, sid)
    }
    if (
      sid &&
      activeRuntime() === current &&
      (event.reason === 'resume' ||
        event.reason === 'fork' ||
        event.reason === 'startup' ||
        event.reason === 'reload')
    ) {
      const cp = findBranchCheckpoint(ctx?.sessionManager)
      if (cp !== undefined) current.stageCheckpoint(sid, cp)
    }
    if (ctx?.hasUI && activeRuntime() === current && epoch === uiEpoch)
      updateStatus(ctx, current.quota.peek())
  })
  pi.on('session_shutdown', async (event, ctx) => {
    const sid = ctx?.sessionManager?.getSessionId?.()
    if (sid) {
      activeSessions.delete(sid)
      uiSessions.delete(sid)
      lastPersistedCheckpoint.delete(sid)
      lastHandledRewriteId.delete(sid)
    }
    const preserve =
      event?.reason === 'fork' ||
      event?.reason === 'resume' ||
      event?.reason === 'quit' ||
      event?.reason === 'reload' ||
      event?.reason === 'new'
    if (ctx?.hasUI === false) {
      const current = activeRuntime()
      if (
        uiSessions.size > 0 ||
        activeSessions.size > 0 ||
        (current && current.hasOtherConversations(sid ?? ''))
      ) {
        if (current && sid) {
          if (preserve) {
            await current.resetConversation(sid, { preserveArtifacts: true })
          } else {
            await current.resetConversation(sid)
          }
        }
        return
      }
    }
    invalidatePendingUi()
    clearStatusDisplay(ctx)
    const previous = currentState()
    state = { kind: 'disposed' }
    if (previous.kind === 'resetting') await previous.promise.catch(() => {})
    else if (previous.kind === 'active') {
      if (preserve) {
        await previous.runtime.dispose({ preserveArtifacts: true })
      } else {
        await previous.runtime.dispose()
      }
    }
  })
  pi.on('cache_warming_decision', (_event, ctx) =>
    ctx.model?.provider === config.provider ? { action: 'stop' } : undefined,
  )
  pi.on('model_select', (event, ctx) => {
    trackSession(ctx)
    if (!ctx.hasUI) return
    clearStatusDisplay(ctx)
    const current = activeRuntime()
    if (
      event.model?.provider === config.provider &&
      pendingSettle &&
      pendingSettle.runtime === current
    ) {
      // Advance uiEpoch so in-flight session_start or command updates cannot
      // overwrite the new model, while retargeting the active settled check.
      uiEpoch++
      pendingSettle.ctx = ctx
      pendingSettle.model = event.model
    } else {
      invalidatePendingUi()
    }
    updateStatus(ctx, current?.quota.peek(), event.model)
  })
  pi.on('agent_settled', (event, ctx) => {
    trackSession(ctx)
    // Pi 1.5.2 AgentSession._emitAgentSettled runs after tools and the run finish.
    const current = activeRuntime()
    if (!current) return
    const sid = ctx?.sessionManager?.getSessionId?.()
    if (sid) current.settleConversation(sid)
    let boundaryReset: Promise<void> | undefined
    const trailingRewriteId = trailingBoundaryRewriteId(ctx?.sessionManager)
    if (trailingRewriteId !== undefined) {
      if (sid) lastPersistedCheckpoint.delete(sid)
      if (!sid || lastHandledRewriteId.get(sid) !== trailingRewriteId) {
        if (sid) lastHandledRewriteId.set(sid, trailingRewriteId)
        boundaryReset = resetAndStageCheckpoint(current, sid, ctx?.sessionManager)
      }
    } else if (
      sid &&
      event?.aborted !== true &&
      ctx?.model?.provider === config.provider &&
      typeof pi.appendEntry === 'function'
    ) {
      const cp = current.captureCheckpoint(sid)
      if (cp !== undefined) {
        const marker = `${cp.acpSessionId}:${cp.lastStepIdx}:${cp.lastGenMetaIdx}:${cp.lastExecMetaIdx}`
        if (lastPersistedCheckpoint.get(sid) !== marker) {
          lastPersistedCheckpoint.set(sid, marker)
          pi.appendEntry(CHECKPOINT_ENTRY_TYPE, cp)
        }
      }
    }
    if (!ctx.hasUI || ctx.model?.provider !== config.provider) {
      return boundaryReset
    }
    if (pendingSettle?.runtime === current) {
      pendingSettle.ctx = ctx
      pendingSettle.model = ctx.model
      return boundaryReset
    }
    const settle: PendingSettle = {
      runtime: current,
      ctx,
      model: ctx.model,
    }
    pendingSettle = settle
    void current.quota
      .read(false)
      .then((snapshot) => {
        if (
          pendingSettle !== settle ||
          activeRuntime() !== settle.runtime ||
          snapshot.status !== 'ok'
        )
          return
        const targetCtx = settle.ctx
        const model = settle.model
        if (!targetCtx.hasUI || model?.provider !== config.provider) return
        updateStatus(targetCtx, snapshot, model)
        const quota = quotaForModel(snapshot, model)
        if (!quota || quota.fraction > 0.2) return
        const threshold = quota.fraction <= 0.05 ? 5 : 20
        const groupName = quota.group.name || 'Unnamed model group'
        const windowLabel =
          quota.bucket.window ||
          quota.bucket.name ||
          quota.bucket.id ||
          'quota'
        const key = `${groupName}:${quota.bucket.id}:${windowLabel}:${quota.bucket.resetTime || 'none'}:${threshold}`
        if (warned.has(key)) return
        warned.add(key)
        const percent = Math.round(
          displayFraction(quota.fraction, quotaDisplay) * 100,
        )
        const metric = `${percent}% ${quotaDisplay}`
        targetCtx.ui.notify(
          `Antigravity quota low: ${metric} (${groupName}, ${windowLabel}).`,
          'warning',
        )
      })
      .catch(() => {})
      .finally(() => {
        if (pendingSettle === settle) pendingSettle = undefined
      })
    return boundaryReset
  })
  const readQuotaSafe = async (
    signal?: AbortSignal,
  ): Promise<QuotaSnapshot | null> => {
    try {
      const current = activeRuntime() ?? (await waitForActiveRuntime(signal))
      return await current.readQuota(true)
    } catch (err) {
      if (signal?.aborted) return null
      return {
        status: 'error',
        updatedAt: new Date().toISOString(),
        groups: [],
        error: err instanceof Error ? err.message : String(err),
      }
    }
  }
  type RefreshOutcome =
    | { status: 'ok'; count: number }
    | { status: 'cancelled' }
    | { status: 'error'; error: string }
  const refreshModelsSafe = async (
    signal?: AbortSignal,
  ): Promise<RefreshOutcome> => {
    try {
      const current = activeRuntime() ?? (await waitForActiveRuntime(signal))
      await current.warmup({ force: true, signal })
      return { status: 'ok', count: current.catalog.list().length }
    } catch (err) {
      if (signal?.aborted) return { status: 'cancelled' }
      return {
        status: 'error',
        error: err instanceof Error ? err.message : String(err),
      }
    }
  }
  type StatusWaitOutcome =
    | { status: 'ok'; runtime: AntigravityRuntime }
    | { status: 'cancelled' }
    | { status: 'error'; error: string }
  const waitForStatusRuntime = async (
    signal?: AbortSignal,
  ): Promise<StatusWaitOutcome> => {
    try {
      return { status: 'ok', runtime: await waitForActiveRuntime(signal) }
    } catch (err) {
      if (signal?.aborted) return { status: 'cancelled' }
      return {
        status: 'error',
        error: err instanceof Error ? err.message : String(err),
      }
    }
  }
  const withLoader = <T>(
    ctx: ExtensionContext,
    label: string,
    cancelled: T,
    run: (signal?: AbortSignal) => Promise<T>,
  ): Promise<T> =>
    ctx.mode === 'tui' && typeof ctx.ui.custom === 'function'
      ? ctx.ui.custom<T>((tui, theme, _kb, done) => {
          const loader = new BorderedLoader(tui, theme, label)
          loader.onAbort = () => done(cancelled)
          void run(loader.signal).then((result) => {
            if (!loader.signal.aborted) done(result)
          })
          return loader
        })
      : run()
  pi.registerCommand('agy-acp', {
    description: 'Antigravity ACP status, quota, refresh, or reset',
    getArgumentCompletions: (prefix) => {
      const normalized = prefix.trimStart()
      const items = [
        'status',
        'quota',
        'quota used',
        'quota remaining',
        'refresh',
        'reset',
      ]
        .filter((command) => command.startsWith(normalized))
        .map((value) => ({ value, label: value }))
      return items.length > 0 ? items : null
    },
    handler: async (args, ctx) => {
      if (currentState().kind === 'disposed') return
      const tokens = args.trim().split(/\s+/).filter(Boolean)
      const command = tokens[0] ?? ''
      const requestedDisplay =
        command === 'quota' && tokens.length === 2
          ? asQuotaDisplay(tokens[1])
          : undefined
      if (command === 'refresh' && tokens.length === 1) {
        const outcome = await withLoader<RefreshOutcome>(
          ctx,
          'Refreshing Antigravity models...',
          { status: 'cancelled' },
          refreshModelsSafe,
        )
        if (currentState().kind === 'disposed') return
        if (outcome.status === 'cancelled') {
          ctx.ui.notify('Model refresh cancelled', 'info')
          return
        }
        if (outcome.status === 'error') {
          ctx.ui.notify(
            `Antigravity model refresh failed: ${outcome.error}`,
            'error',
          )
          return
        }
        ctx.ui.notify(
          `Refreshed Antigravity catalog (${outcome.count} model${outcome.count === 1 ? '' : 's'})`,
          'info',
        )
        return
      }
      if (command === 'reset' && tokens.length === 1) {
        clearStatusDisplay(ctx)
        await reset()
        if (currentState().kind !== 'disposed')
          ctx.ui.notify('Antigravity ACP sessions reset', 'info')
        return
      }
      const isStatus =
        (command === '' || command === 'status') && tokens.length <= 1
      const isQuota =
        command === 'quota' &&
        (tokens.length === 1 || requestedDisplay !== undefined)
      if (!isStatus && !isQuota) {
        ctx.ui.notify(
          'Usage: /agy-acp [status|quota [used|remaining]|refresh|reset]',
          'warning',
        )
        return
      }
      if (requestedDisplay !== undefined) {
        quotaDisplay = requestedDisplay
        writeQuotaDisplayPreference(home, quotaDisplay)
      }
      let snapshot: QuotaSnapshot | null = null
      const epoch = uiEpoch
      if (command === 'quota') {
        // readQuotaSafe converts runtime errors into snapshots so loaders always close cleanly.
        snapshot = await withLoader<QuotaSnapshot | null>(
          ctx,
          'Fetching Antigravity quota...',
          null,
          readQuotaSafe,
        )
        if (currentState().kind === 'disposed') return
        if (snapshot === null) {
          if (epoch === uiEpoch)
            updateStatus(ctx, activeRuntime()?.quota.peek())
          ctx.ui.notify('Quota check cancelled', 'info')
          return
        }
      }
      let notice: { text: string; level: 'info' | 'warning' | 'error' }
      if (snapshot) {
        notice = formatQuota(snapshot, undefined, quotaDisplay)
      } else {
        let current = activeRuntime()
        if (!current) {
          const outcome = await withLoader<StatusWaitOutcome>(
            ctx,
            'Waiting for Antigravity reset...',
            { status: 'cancelled' },
            waitForStatusRuntime,
          )
          if (currentState().kind === 'disposed') return
          if (outcome.status === 'cancelled') {
            ctx.ui.notify('Status check cancelled', 'info')
            return
          }
          if (outcome.status === 'error') {
            ctx.ui.notify(outcome.error, 'error')
            return
          }
          current = outcome.runtime
        }
        notice = formatStatus(
          current.status(
            ctx.model?.provider === config.provider ? ctx.model.id : undefined,
          ),
        )
      }
      if (epoch === uiEpoch)
        updateStatus(ctx, snapshot ?? activeRuntime()?.quota.peek())
      ctx.ui.notify(notice.text, notice.level)
    },
  })
}
