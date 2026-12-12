/**
 * One long-lived `agy acp` front process. With `--process-per-session` the
 * front serves every ACP session from an isolated worker, so the main
 * conversation, each subagent, and auxiliary calls run concurrently on one
 * stdio link. This module owns the link, routes per-session notifications,
 * and refuses every agent-to-client capability Pi does not provide.
 * @module pi-agy-acp/acp-process
 */

import type { Readable, Writable } from 'node:stream'
import { JsonRpcPeer, JsonRpcRemoteError } from './jsonrpc.ts'
import { deferred, isRecord, isValidSessionId, sameSessionName } from './util.ts'

const SAFE_PROTOCOL_DETAIL_RE = /^[a-z0-9 _()-]{1,120}$/i

/** Minimal handle of a spawned ACP process. */
export interface AcpChild {
  stdin: Writable
  stdout: Readable
  /** Resolves when the process exits. */
  exited: Promise<{ code: number | null; signal: string | null }>
  /** Request termination. */
  terminate(): void
  /** Recent stderr text for diagnostics. */
  stderrTail(): string
}

/** Launches one ACP process. */
export type AcpSpawner = (argv: readonly string[], cwd: string) => AcpChild

/** Per-session observer of agent notifications and requests. */
export interface AcpSessionListener {
  onUpdate(update: AcpSessionUpdate): void
  onPermission?(request: AcpPermissionRequest): AcpPermissionOutcome | undefined
}

/** One `session/update` payload. */
export interface AcpSessionUpdate {
  sessionUpdate: string
  content?: { type: string; text?: string }
  toolCallId?: string
  name?: string
  title?: string
  status?: string
  kind?: string
  mcpServerName?: string
  mcpToolName?: string
  _meta?: AcpToolCallMeta
  configOptions?: AcpConfigOption[]
  used?: number
  size?: number
  [key: string]: unknown
}

/** Structured MCP metadata the agent reports for one tool call. */
export interface AcpToolCallMeta {
  mcpServerName?: string
  serverName?: string
  server?: string
  mcpToolName?: string
  toolName?: string
  tool?: string
  [key: string]: unknown
}

/** One selectable option entry inside an ACP select config option. */
export interface AcpConfigOptionValue {
  value: string
  name?: string
  description?: string
}

/** One grouped list of selectable option entries inside an ACP select config option. */
export interface AcpConfigOptionGroup {
  group: string
  name?: string
  options: AcpConfigOptionValue[]
}

/** One select-type session configuration option. */
export interface AcpConfigOption {
  id: string
  name?: string
  category?: string
  type?: string
  currentValue?: string
  options?: (AcpConfigOptionValue | AcpConfigOptionGroup)[]
}

/** `initialize` result. */
export interface AcpInitializeResult {
  protocolVersion?: number
  agentInfo?: {
    name?: string
    version?: string
  }
  agentCapabilities?: {
    promptCapabilities?: {
      image?: boolean
      audio?: boolean
      embeddedContext?: boolean
    }
    sessionCapabilities?: {
      resume?: Record<string, unknown>
      fork?: Record<string, unknown>
    }
  }
}

/** `session/request_permission` parameters. */
export interface AcpPermissionRequest {
  sessionId: string
  toolCall?: {
    toolCallId?: string
    name?: string
    title?: string
    kind?: string
    rawInput?: unknown
    mcpServerName?: string
    mcpToolName?: string
    _meta?: AcpToolCallMeta
  }
  options: { optionId: string; name?: string; kind: string }[]
}

/** `session/request_permission` outcome. */
export type AcpPermissionOutcome =
  { outcome: 'selected'; optionId: string } | { outcome: 'cancelled' }

/** Subscription metadata advertised by Antigravity. */
export interface AcpTierInfo {
  id?: string
  name?: string
  upgradeUri?: string
}

/** `session/new` and `session/resume` result. */
export interface AcpSessionResult {
  sessionId: string
  configOptions?: AcpConfigOption[]
  /** Full model inventory, including one entry per effort variant. */
  models?: {
    availableModels?: { modelId: string; name?: string }[]
    currentModelId?: string
  }
  _meta?: { antigravity?: { tier?: AcpTierInfo } }
}

/** `session/prompt` result. */
export interface AcpPromptResult {
  stopReason: string
  usage?: {
    inputTokens?: number
    outputTokens?: number
    cachedReadTokens?: number
    cachedWriteTokens?: number
    thoughtTokens?: number
    totalTokens?: number
  }
}

/** Launch parameters of the front process. */
export interface AcpProcessOptions {
  argv: readonly string[]
  cwd: string
  spawn: AcpSpawner
  clientName: string
  clientVersion: string
  log?: (message: string) => void
}

/** One running `agy acp` front with its initialized link. */
export class AcpProcess {
  private readonly listeners = new Map<string, AcpSessionListener>()
  private child: AcpChild | undefined
  private peer: JsonRpcPeer | undefined
  private childExited = false
  private childTerminated = false
  private exitError: Error | undefined
  private readonly exitListeners = new Set<(error: Error) => void>()
  private readonly exitedDeferred = deferred<void>()
  readonly exited: Promise<void> = this.exitedDeferred.promise
  private readonly options: AcpProcessOptions

  /** @param options - launch parameters. */
  constructor(options: AcpProcessOptions) {
    this.options = options
  }

  /** Whether the underlying OS child process has exited. */
  get hasExited(): boolean {
    return this.childExited
  }

  /** Whether the process is running with an initialized link. */
  get alive(): boolean {
    return (
      this.peer !== undefined &&
      !this.peer.isClosed &&
      this.exitError === undefined
    )
  }

  /**
   * Observe process exit or link closure.
   * @param listener - receives the cause.
   * @returns a disposer.
   */
  onExit(listener: (error: Error) => void): () => void {
    this.exitListeners.add(listener)
    return () => this.exitListeners.delete(listener)
  }

  /**
   * Spawn the process and complete the ACP `initialize` handshake.
   * @param timeoutMs - handshake deadline.
   */
  async start(timeoutMs: number): Promise<AcpInitializeResult | undefined> {
    let child: AcpChild
    try {
      child = this.options.spawn(this.options.argv, this.options.cwd)
    } catch (error) {
      this.childExited = true
      this.exitedDeferred.resolve()
      throw error
    }
    this.child = child
    this.childExited = false
    this.childTerminated = false
    const peer = new JsonRpcPeer(child.stdout, child.stdin, {
      onRequest: (method, params) => this.onRequest(method, params),
      onNotification: (method, params) => this.onNotification(method, params),
      onClose: (error) => {
        if (!this.childExited) this.terminateChild()
        this.fail(error)
      },
      onProtocolError: (detail) =>
        this.options.log?.(
          SAFE_PROTOCOL_DETAIL_RE.test(detail)
            ? `acp: dropped frame: ${detail}`
            : 'acp: dropped frame',
        ),
    })
    this.peer = peer
    void child.exited.then(
      ({ code, signal }) => {
        this.childExited = true
        try {
          const error = new Error(
            `agy acp exited (code=${code ?? 'null'} signal=${signal ?? 'null'})`,
          )
          peer.close(error)
          this.fail(error)
        } catch {
          // Ensure exitedDeferred always resolves and no unhandled rejection escapes.
        } finally {
          this.exitedDeferred.resolve()
        }
      },
      (err) => {
        this.childExited = true
        try {
          const error = err instanceof Error ? err : new Error(String(err))
          peer.close(error)
          this.fail(error)
        } catch {
          // Ensure exitedDeferred always resolves and no unhandled rejection escapes.
        } finally {
          this.exitedDeferred.resolve()
        }
      },
    )
    return peer.request<AcpInitializeResult | undefined>(
      'initialize',
      {
        protocolVersion: 1,
        clientCapabilities: {},
        clientInfo: {
          name: this.options.clientName,
          version: this.options.clientVersion,
        },
      },
      { timeoutMs },
    )
  }

  /** Terminate the process. */
  stop(): void {
    const error = new Error('ACP process stopped')
    this.fail(error)
    this.peer?.close(error)
    this.terminateChild()
  }

  /** Terminate the process and await child exit (bounded) so OS handles and locks release cleanly. */
  async stopAndWait(timeoutMs = 5_000): Promise<void> {
    this.stop()
    const child = this.child
    if (!child || this.childExited) return
    let timer: ReturnType<typeof setTimeout> | undefined
    try {
      await Promise.race([
        this.exited,
        new Promise<void>((resolve) => {
          timer = setTimeout(resolve, timeoutMs)
          timer.unref?.()
        }),
      ])
    } finally {
      if (timer !== undefined) clearTimeout(timer)
    }
  }

  private terminateChild(): void {
    if (this.childTerminated || this.childExited) return
    this.childTerminated = true
    this.child?.terminate()
  }

  private async requestSession(
    method: 'session/new' | 'session/resume' | 'session/fork',
    params: Record<string, unknown>,
    listener: AcpSessionListener,
    timeoutMs: number,
  ): Promise<AcpSessionResult> {
    return this.link().request<AcpSessionResult>(method, params, {
      timeoutMs,
      onResult: (raw) => {
        const res = raw as AcpSessionResult | undefined
        if (
          !res ||
          !isValidSessionId(res.sessionId) ||
          [...this.listeners.keys()].some((id) =>
            sameSessionName(id, res.sessionId),
          ) ||
          (method === 'session/resume' && res.sessionId !== params.sessionId)
        ) {
          this.stop()
          throw new Error(`Invalid session ID returned by ${method}`)
        }
        // JsonRpcPeer can resolve a buffered reply before stop; leave its rollback to the owner.
        if (this.alive) this.listeners.set(res.sessionId, listener)
      },
    })
  }

  /**
   * Create one ACP session.
   * @param params - `session/new` parameters.
   * @param listener - observer bound to the new session id.
   * @param timeoutMs - setup deadline.
   * @returns the session result.
   */
  async newSession(
    params: Record<string, unknown>,
    listener: AcpSessionListener,
    timeoutMs: number,
  ): Promise<AcpSessionResult> {
    return this.requestSession('session/new', params, listener, timeoutMs)
  }

  /**
   * Resume one persisted ACP session.
   * @param params - `session/resume` parameters.
   * @param listener - observer bound to the resumed session id.
   * @param timeoutMs - setup deadline.
   * @returns the session result.
   */
  async resumeSession(
    params: Record<string, unknown>,
    listener: AcpSessionListener,
    timeoutMs: number,
  ): Promise<AcpSessionResult> {
    return this.requestSession('session/resume', params, listener, timeoutMs)
  }

  /**
   * Fork one persisted ACP session into a new independent session.
   * @param params - `session/fork` parameters (must include source `sessionId`).
   * @param listener - observer bound to the forked session id.
   * @param timeoutMs - setup deadline.
   * @returns the forked session result.
   */
  async forkSession(
    params: Record<string, unknown>,
    listener: AcpSessionListener,
    timeoutMs: number,
  ): Promise<AcpSessionResult> {
    return this.requestSession('session/fork', params, listener, timeoutMs)
  }

  /**
   * Select one configuration option value.
   * @param sessionId - ACP session.
   * @param configId - option id (`model`, `thought_level`).
   * @param value - option value.
   * @returns the complete resulting option list.
   */
  async setConfigOption(
    sessionId: string,
    configId: string,
    value: string,
    onOptions?: (options: AcpConfigOption[]) => void,
  ): Promise<AcpConfigOption[]> {
    const result = await this.link().request<{
      configOptions?: AcpConfigOption[]
    }>(
      'session/set_config_option',
      { sessionId, configId, value },
      {
        timeoutMs: 60_000,
        onResult: onOptions
          ? (res) => {
              const opts =
                isRecord(res) && Array.isArray(res.configOptions)
                  ? (res.configOptions as AcpConfigOption[])
                  : []
              onOptions(opts)
            }
          : undefined,
      },
    )
    return result?.configOptions ?? []
  }

  /**
   * Send one prompt; resolves when the agent ends the turn.
   * @param sessionId - ACP session.
   * @param prompt - prompt content blocks.
   * @returns the prompt result.
   */
  prompt(
    sessionId: string,
    prompt: readonly unknown[],
  ): Promise<AcpPromptResult> {
    return this.link().request<AcpPromptResult>('session/prompt', {
      sessionId,
      prompt,
    })
  }

  /**
   * Request cancellation of the running turn.
   * @param sessionId - ACP session.
   */
  cancel(sessionId: string): void {
    this.peer?.notify('session/cancel', { sessionId })
  }

  /**
   * Close one session and detach its listener.
   * @param sessionId - ACP session.
   * @returns `true` if `session/close` succeeded, `false` otherwise.
   */
  async closeSession(sessionId: string): Promise<boolean> {
    try {
      if (!this.alive) return false
      await this.link().request(
        'session/close',
        { sessionId },
        { timeoutMs: 15_000 },
      )
      return true
    } catch (_closeFailure) {
      // A session that cannot close cleanly is released with its worker on process exit.
      return false
    } finally {
      this.listeners.delete(sessionId)
    }
  }

  /**
   * Detach the listener for `sessionId` immediately so late `session/update`
   * notifications and `session/request_permission` requests are ignored.
   */
  detachListener(sessionId: string): void {
    this.listeners.delete(sessionId)
  }

  private link(): JsonRpcPeer {
    if (
      this.peer === undefined ||
      this.peer.isClosed ||
      this.exitError !== undefined
    ) {
      throw new Error(
        `ACP link unavailable${this.exitError ? `: ${this.exitError.message}` : ''}`,
      )
    }
    return this.peer
  }

  private fail(error: Error): void {
    if (this.exitError !== undefined) return
    this.exitError = error
    this.listeners.clear()
    for (const listener of this.exitListeners) {
      try {
        listener(error)
      } catch {
        // Ignore faulty exit observers so peer cleanup and other listeners still run.
      }
    }
  }

  private onNotification(method: string, params: unknown): void {
    if (method !== 'session/update') return
    if (!isRecord(params)) return
    if (typeof params.sessionId !== 'string' || !isRecord(params.update)) return
    this.listeners
      .get(params.sessionId)
      ?.onUpdate(params.update as AcpSessionUpdate)
  }

  private onRequest(method: string, params: unknown): unknown {
    if (method === 'session/request_permission') {
      if (!isRecord(params) || typeof params.sessionId !== 'string')
        return { outcome: { outcome: 'cancelled' } }
      const request = params as unknown as AcpPermissionRequest
      const outcome = this.listeners
        .get(request.sessionId)
        ?.onPermission?.(request)
      return { outcome: outcome ?? { outcome: 'cancelled' } }
    }
    // File-system, terminal, and elicitation capabilities are not advertised.
    this.options.log?.('acp: refused unsupported agent request')
    throw new JsonRpcRemoteError(method, {
      code: -32601,
      message: `${method} is not supported by client`,
    })
  }
}
