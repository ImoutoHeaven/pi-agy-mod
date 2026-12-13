import {
  BorderedLoader,
  type ExtensionAPI,
  type ProviderModelConfig,
  type ExtensionContext,
} from '@earendil-works/pi-coding-agent'
import {
  AntigravityRuntime,
  type RuntimeHost,
} from './src/runtime.ts'
import {
  CHECKPOINT_ENTRY_TYPE,
  RECOVERY_REF_ENTRY_TYPE,
  checkpointDedupKey,
  inspectCommittedBranch,
  type BranchInspection,
  type BranchSessionManager,
  type RetainedForkCandidate,
} from './src/branch.ts'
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
    /**
     * @internal Test-harness-only opt-out for offline `tests/fake-agy.mjs`
     * suites without `dbghelp.dll`; never exposed via env vars.
     */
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
  const lastPersistedCheckpoint = new Map<string, string>()
  const lastPersistedRecoveryRef = new Map<string, string>()
  const lastHandledRewriteId = new Map<string, string>()
  const retainedForkBySession = new Map<
    string,
    readonly RetainedForkCandidate[]
  >()
  const inspectionCacheBySession = new Map<
    string,
    {
      readonly sessionManager: unknown
      readonly leafId: string | null
      readonly entryCount: number
      readonly inspection: BranchInspection
    }
  >()
  const clearBranchTracking = (sid?: string): void => {
    if (!sid) {
      lastPersistedCheckpoint.clear()
      lastPersistedRecoveryRef.clear()
      lastHandledRewriteId.clear()
      retainedForkBySession.clear()
      inspectionCacheBySession.clear()
      return
    }
    lastPersistedCheckpoint.delete(sid)
    lastPersistedRecoveryRef.delete(sid)
    lastHandledRewriteId.delete(sid)
    retainedForkBySession.delete(sid)
    inspectionCacheBySession.delete(sid)
  }
  const inspectSessionBranch = (
    sid: string | undefined,
    sessionManager?: ExtensionContext['sessionManager'],
    forkPreviousSessionFile?: string,
  ): BranchInspection => {
    const sm = sessionManager as BranchSessionManager | undefined
    const retained = sid ? retainedForkBySession.get(sid) : undefined
    const canCache =
      sid !== undefined &&
      forkPreviousSessionFile === undefined &&
      sm !== undefined &&
      typeof sm.getEntryCount === 'function'
    if (canCache) {
      const leafId = typeof sm.getLeafId === 'function' ? sm.getLeafId() : null
      const entryCount = sm.getEntryCount!()
      const cached = inspectionCacheBySession.get(sid)
      if (
        cached !== undefined &&
        cached.sessionManager === sm &&
        cached.leafId === leafId &&
        cached.entryCount === entryCount
      ) {
        return cached.inspection
      }
      const inspection = inspectCommittedBranch(sm, config.provider, {
        ...(retained !== undefined ? { retainedForkCandidates: retained } : {}),
      })
      inspectionCacheBySession.set(sid, {
        sessionManager: sm,
        leafId,
        entryCount,
        inspection,
      })
      return inspection
    }
    const inspection = inspectCommittedBranch(sm, config.provider, {
      ...(forkPreviousSessionFile !== undefined
        ? { forkPreviousSessionFile }
        : {}),
      ...(retained !== undefined ? { retainedForkCandidates: retained } : {}),
    })
    if (sid !== undefined) {
      if (inspection.retainedForkCandidates.length > 0) {
        retainedForkBySession.set(sid, inspection.retainedForkCandidates)
      } else if (forkPreviousSessionFile !== undefined) {
        retainedForkBySession.delete(sid)
      }
      if (sm !== undefined && typeof sm.getEntryCount === 'function') {
        inspectionCacheBySession.set(sid, {
          sessionManager: sm,
          leafId: typeof sm.getLeafId === 'function' ? sm.getLeafId() : null,
          entryCount: sm.getEntryCount(),
          inspection,
        })
      } else {
        inspectionCacheBySession.delete(sid)
      }
    }
    return inspection
  }
  const reset = (): Promise<void> => {
    invalidatePendingUi()
    warned.clear()
    clearBranchTracking()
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
  const syncRewriteMarker = (
    sid: string | undefined,
    rewriteId: string | undefined,
  ): void => {
    if (!sid) return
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
  const resetAndSyncBranch = async (
    current: AntigravityRuntime,
    sid: string | undefined,
    sessionManager?: ExtensionContext['sessionManager'],
    options?: { readonly forkPreviousSessionFile?: string },
  ): Promise<void> => {
    if (sid) inspectionCacheBySession.delete(sid)
    await resetPreservingArtifacts(current, sid)
    if (sid && activeRuntime() === current) {
      const inspection = inspectSessionBranch(
        sid,
        sessionManager,
        options?.forkPreviousSessionFile,
      )
      syncRewriteMarker(sid, inspection.latestRewriteId)
      current.syncBranchState(sid, inspection.state)
    }
  }
  pi.on('session_tree', async (_event, ctx) => {
    trackSession(ctx)
    const sid = ctx?.sessionManager?.getSessionId?.()
    if (sid) {
      lastPersistedCheckpoint.delete(sid)
      lastPersistedRecoveryRef.delete(sid)
      inspectionCacheBySession.delete(sid)
    }
    const current = activeRuntime()
    if (!current) return
    await resetAndSyncBranch(current, sid, ctx?.sessionManager)
  })
  pi.on('session_compact', async (_event, ctx) => {
    trackSession(ctx)
    const sid = ctx?.sessionManager?.getSessionId?.()
    if (sid) {
      lastPersistedCheckpoint.delete(sid)
      lastPersistedRecoveryRef.delete(sid)
      retainedForkBySession.delete(sid)
      inspectionCacheBySession.delete(sid)
    }
    const current = activeRuntime()
    if (!current) return
    await resetAndSyncBranch(current, sid, ctx?.sessionManager)
  })
  const handleTurnBoundary = async (ctx: ExtensionContext): Promise<void> => {
    trackSession(ctx)
    const sid = ctx?.sessionManager?.getSessionId?.()
    const current = activeRuntime()
    if (!current || !sid) return
    const inspection = inspectSessionBranch(sid, ctx?.sessionManager)
    const rewriteId = inspection.latestRewriteId
    if (
      rewriteId !== undefined &&
      lastHandledRewriteId.get(sid) !== rewriteId
    ) {
      lastHandledRewriteId.set(sid, rewriteId)
      lastPersistedCheckpoint.delete(sid)
      lastPersistedRecoveryRef.delete(sid)
      await resetAndSyncBranch(current, sid, ctx?.sessionManager)
      return
    }
    current.syncBranchState(sid, inspection.state)
  }
  pi.on('before_agent_start', async (_event, ctx) => {
    await handleTurnBoundary(ctx)
  })
  pi.on('turn_start', async (_event, ctx) => {
    await handleTurnBoundary(ctx)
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
    if (['new', 'resume', 'fork'].includes(event.reason)) {
      if (sid) clearBranchTracking(sid)
      await resetPreservingArtifacts(current, sid)
    } else if (sid) {
      inspectionCacheBySession.delete(sid)
    }
    if (sid && activeRuntime() === current) {
      const inspection = inspectSessionBranch(
        sid,
        ctx?.sessionManager,
        event.reason === 'fork' ? event.previousSessionFile : undefined,
      )
      syncRewriteMarker(sid, inspection.latestRewriteId)
      if (
        event.reason === 'resume' ||
        event.reason === 'fork' ||
        event.reason === 'startup' ||
        event.reason === 'reload'
      ) {
        current.syncBranchState(sid, inspection.state)
      } else {
        current.syncBranchState(sid, {
          ...inspection.state,
          candidates: [],
          recoveryRefs: [],
        })
      }
    }
    if (ctx?.hasUI && activeRuntime() === current && epoch === uiEpoch)
      updateStatus(ctx, current.quota.peek())
  })
  pi.on('session_shutdown', async (event, ctx) => {
    const sid = ctx?.sessionManager?.getSessionId?.()
    if (sid) {
      activeSessions.delete(sid)
      uiSessions.delete(sid)
      clearBranchTracking(sid)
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
    const inspection = inspectSessionBranch(sid, ctx?.sessionManager)
    let boundaryReset: Promise<void> | undefined
    const rewriteId = inspection.latestRewriteId
    const hasUnhandledRewrite =
      rewriteId !== undefined &&
      (!sid || lastHandledRewriteId.get(sid) !== rewriteId)
    const canTryToolRef =
      Boolean(sid) &&
      ctx?.model?.provider === config.provider &&
      typeof pi.appendEntry === 'function' &&
      typeof current.captureRecoveryRef === 'function' &&
      inspection.toolAnchors.length > 0
    const tryPublishRecoveryRef = (): boolean => {
      if (!canTryToolRef || !sid) return false
      const ref = current.captureRecoveryRef(sid, inspection)
      if (ref === undefined) return false
      const alreadyOnBranch = inspection.recoveryRefs.some(
        (existing) =>
          checkpointDedupKey(existing, existing.anchorEntryId) ===
          checkpointDedupKey(ref, ref.anchorEntryId),
      )
      const marker = checkpointDedupKey(ref, ref.anchorEntryId)
      if (alreadyOnBranch || lastPersistedRecoveryRef.get(sid) === marker) {
        lastPersistedRecoveryRef.set(sid, marker)
        current.confirmRecoveryRefPublished?.(sid, ref)
        return false
      }
      pi.appendEntry(RECOVERY_REF_ENTRY_TYPE, ref)
      lastPersistedRecoveryRef.set(sid, marker)
      current.confirmRecoveryRefPublished?.(sid, ref)
      inspectionCacheBySession.delete(sid)
      return true
    }
    if (hasUnhandledRewrite || inspection.hasRewriteAfterLastAssistant) {
      if (sid) {
        lastPersistedCheckpoint.delete(sid)
        if (hasUnhandledRewrite) {
          lastPersistedRecoveryRef.delete(sid)
        }
        let syncedInPlace = false
        if (canTryToolRef) {
          current.syncBranchState(sid, inspection.state)
          syncedInPlace = !tryPublishRecoveryRef()
        }
        if (hasUnhandledRewrite) {
          if (rewriteId !== undefined) {
            lastHandledRewriteId.set(sid, rewriteId)
          }
          boundaryReset = resetAndSyncBranch(current, sid, ctx?.sessionManager)
        } else if (!syncedInPlace) {
          const refreshed = inspectSessionBranch(sid, ctx?.sessionManager)
          current.syncBranchState(sid, refreshed.state)
        }
      } else if (hasUnhandledRewrite) {
        boundaryReset = resetAndSyncBranch(current, sid, ctx?.sessionManager)
      }
    } else {
      if (sid) current.syncBranchState(sid, inspection.state)
      let capturedClean = false
      if (
        sid &&
        event?.aborted !== true &&
        ctx?.model?.provider === config.provider &&
        typeof pi.appendEntry === 'function' &&
        inspection.anchorEvidence !== undefined
      ) {
        const cp = current.captureCheckpoint(sid, inspection.anchorEvidence)
        const anchorId = inspection.anchorEvidence.anchorEntryId
        if (cp !== undefined) {
          const alreadyOnBranch = inspection.candidates.some(
            (existing) =>
              existing.anchorEntryId === anchorId &&
              checkpointDedupKey(existing, existing.anchorEntryId) ===
                checkpointDedupKey(cp, anchorId),
          )
          const marker = checkpointDedupKey(cp, anchorId)
          if (alreadyOnBranch || lastPersistedCheckpoint.get(sid) === marker) {
            capturedClean = true
            lastPersistedCheckpoint.set(sid, marker)
            current.confirmCheckpointPublished?.(sid, cp)
          } else {
            pi.appendEntry(CHECKPOINT_ENTRY_TYPE, cp)
            capturedClean = true
            lastPersistedCheckpoint.set(sid, marker)
            current.confirmCheckpointPublished?.(sid, cp)
            inspectionCacheBySession.delete(sid)
            const updated = inspectSessionBranch(sid, ctx?.sessionManager)
            current.syncBranchState(sid, updated.state)
          }
        }
      }
      if (!capturedClean && sid && tryPublishRecoveryRef()) {
        const updated = inspectSessionBranch(sid, ctx?.sessionManager)
        current.syncBranchState(sid, updated.state)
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
