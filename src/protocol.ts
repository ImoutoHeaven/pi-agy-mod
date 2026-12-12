// Internal bridge protocol adapted from the MIT-licensed upstream implementation (see NOTICE).
export type ContentBlock =
  | { type: 'text'; text: string }
  | { type: 'reasoning'; text: string }
  | { type: 'tool-call'; id: string; name: string; arguments: string }
  | { type: 'image'; data: string; mimeType: string }
type Base = { id?: string; content: readonly ContentBlock[] }
export type RequestMessage = Base &
  (
    | { role: 'user' | 'system' }
    | { role: 'assistant'; source: { kind: string; provider: string } }
    | { role: 'tool'; toolCallId: string; isError?: boolean }
  )
export interface ToolSchema {
  name: string
  description: string
  parameters: Record<string, unknown>
}
export interface GenerateOptions {
  model: string
  messages: readonly RequestMessage[]
  system?: string
  tools?: readonly ToolSchema[]
  signal?: AbortSignal
  sessionId?: string
  reasoningEffort?: string
  readonly ephemeral?: boolean
}
export interface TokenUsage {
  inputTokens: number
  outputTokens: number
  cacheReadTokens?: number
  cacheWriteTokens?: number
  reasoningTokens?: number
  totalTokens: number
}
export type LlmErrorCode =
  | 'ABORTED'
  | 'AUTH'
  | 'CONTEXT_WINDOW_EXCEEDED'
  | 'EMPTY_RESPONSE'
  | 'INVALID_PAYLOAD'
  | 'INVALID_REQUEST'
  | 'PERMISSION_DENIED'
  | 'PROVIDER_ERROR'
  | 'QUOTA'
  | 'RATE_LIMIT'
  | 'REFUSAL'
  | 'SERVER'
  | 'TIMEOUT'
  | 'TRANSPORT'
  | 'UNKNOWN_MODEL'

export type FailureDisposition =
  | 'transient'
  | 'context_overflow'
  | 'permanent'
  | 'stale_session'
  | 'aborted'

export type FailureKind =
  | 'aborted'
  | 'disposed'
  | 'config_error'
  | 'stale_session'
  | 'invalid_thinking_signature'
  | 'quota'
  | 'auth'
  | 'permission_denied'
  | 'context_window'
  | 'invalid_request'
  | 'empty_request'
  | 'invalid_image'
  | 'invalid_payload'
  | 'model_not_found'
  | 'transient_not_found'
  | 'rate_limit'
  | 'server_unavailable'
  | 'timeout'
  | 'network_error'
  | 'stream_incomplete'
  | 'empty_response'
  | 'refusal'
  | 'session_db_unreadable'
  | 'malformed_tool_call'
  | 'unknown_tool_execution'
  | 'unknown_step_error'
  | 'unknown_error'

export interface LlmErrorOptions extends ErrorOptions {
  readonly kind?: FailureKind
  readonly disposition?: FailureDisposition
  readonly retryAfterSeconds?: number
  readonly resetTimestamp?: string
  readonly needsRebuild?: boolean
  readonly poisonedSignature?: boolean
}

export type StreamChunk =
  | {
      type: 'block-start'
      index: number
      blockType: 'text' | 'reasoning' | 'tool-call'
    }
  | { type: 'text-delta' | 'reasoning-delta'; index: number; text: string }
  | {
      type: 'tool-call-delta'
      index: number
      id: string
      name: string
      argumentsDelta: string
    }
  | { type: 'block-end'; index: number; block: ContentBlock }
  | { type: 'tool-calls-offer'; toolCallIds: readonly string[] }
  | { type: 'usage'; usage: TokenUsage }
  | {
      type: 'finish'
      reason: {
        kind: 'stop' | 'tool-calls' | 'max-tokens' | 'aborted' | 'error'
        failure?: {
          message: string
          code: LlmErrorCode
          kind?: FailureKind
          disposition?: FailureDisposition
        }
        toolCallIds?: readonly string[]
      }
    }
export class LlmError extends Error {
  readonly code: LlmErrorCode
  readonly kind?: FailureKind
  readonly disposition?: FailureDisposition
  readonly retryAfterSeconds?: number
  readonly resetTimestamp?: string
  readonly needsRebuild?: boolean
  readonly poisonedSignature?: boolean
  constructor(
    message: string,
    code: LlmErrorCode,
    options?: LlmErrorOptions,
  ) {
    super(message, options)
    this.code = code
    if (options?.kind !== undefined) {
      this.kind = options.kind
    }
    if (options?.disposition !== undefined) {
      this.disposition = options.disposition
    }
    if (options?.retryAfterSeconds !== undefined) {
      this.retryAfterSeconds = options.retryAfterSeconds
    }
    if (options?.resetTimestamp !== undefined) {
      this.resetTimestamp = options.resetTimestamp
    }
    if (options?.needsRebuild !== undefined) {
      this.needsRebuild = options.needsRebuild
    }
    if (options?.poisonedSignature !== undefined) {
      this.poisonedSignature = options.poisonedSignature
    }
  }
}
