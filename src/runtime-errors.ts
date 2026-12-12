import { JsonRpcClosedError, JsonRpcRemoteError } from './jsonrpc.ts'
import { LlmError } from './protocol.ts'
import { classifyFailure } from './failure-classify.ts'
import { toLlmError } from './turn-settlement.ts'

export class SessionBlockedError extends Error {
  constructor(sessionId: string) {
    super(`Could not claim session ${sessionId}`)
  }
}

export class SourceRecoveryError extends Error {
  readonly reasonTag: string

  constructor(message: string, reasonTag = 'source_recovery_failed') {
    super(message)
    this.reasonTag = reasonTag
  }
}

export interface MapErrorContext {
  readonly reachedModel?: boolean
  readonly runtimeDisposing?: boolean
}

export function mapError(err: unknown, context?: MapErrorContext): LlmError {
  if (err instanceof LlmError) return err
  if (err instanceof SessionBlockedError) {
    return new LlmError(err.message, 'PROVIDER_ERROR', {
      disposition: 'permanent',
    })
  }
  if (err instanceof JsonRpcRemoteError) {
    return toLlmError(
      classifyFailure({
        source: 'rpc',
        rpc: {
          method: err.method,
          code: err.rpc.code,
          message: err.rpc.message,
          data: err.rpc.data,
        },
        reachedModel: context?.reachedModel,
        runtimeDisposing: context?.runtimeDisposing,
      }),
    )
  }
  if (err instanceof JsonRpcClosedError) {
    return toLlmError(
      classifyFailure({
        source: 'transport',
        message: err.message,
        isClosedError: true,
        reachedModel: context?.reachedModel,
        runtimeDisposing: context?.runtimeDisposing,
      }),
    )
  }
  const msg = err instanceof Error ? err.message : String(err)
  const errorName = err instanceof Error ? err.name : undefined
  return toLlmError(
    classifyFailure({
      source: 'error',
      errorName,
      message: msg,
      reachedModel: context?.reachedModel,
      runtimeDisposing: context?.runtimeDisposing,
    }),
  )
}

export function safeRecoveryReason(error: unknown): string {
  if (error instanceof SessionBlockedError) return 'ownership_blocked'
  if (error instanceof SourceRecoveryError) return error.reasonTag
  if (error instanceof LlmError) return error.kind ?? error.code
  if (error instanceof JsonRpcRemoteError) return `rpc_${error.rpc.code}`
  if (error instanceof JsonRpcClosedError) return 'rpc_closed'
  const mapped = mapError(error)
  return mapped.kind ?? mapped.code
}

export function formatEliminatedSummary(
  eliminations: readonly string[],
): string {
  const maxItems = 8
  const shown = eliminations.slice(0, maxItems).map((entry) => {
    const idx = entry.indexOf(':')
    if (idx === -1) return entry.replace(/[^a-zA-Z0-9_.:-]/g, '_').slice(0, 64)
    const sid = entry
      .slice(0, idx)
      .replace(/[^a-zA-Z0-9_.-]/g, '_')
      .slice(0, 48)
    const reason = entry
      .slice(idx + 1)
      .replace(/[^a-zA-Z0-9_.-]/g, '_')
      .slice(0, 48)
    return `${sid}:${reason}`
  })
  if (eliminations.length > maxItems) {
    shown.push(`+${eliminations.length - maxItems}_more`)
  }
  return shown.join(',')
}
