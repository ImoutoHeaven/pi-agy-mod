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
  | 'PROVIDER_ERROR'
  | 'QUOTA'
  | 'RATE_LIMIT'
  | 'REFUSAL'
  | 'SERVER'
  | 'TIMEOUT'
  | 'TRANSPORT'
  | 'UNKNOWN_MODEL'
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
        failure?: { message: string; code: LlmErrorCode }
        toolCallIds?: readonly string[]
      }
    }
export class LlmError extends Error {
  readonly code: LlmErrorCode
  constructor(message: string, code: LlmErrorCode, options?: ErrorOptions) {
    super(message, options)
    this.code = code
  }
}
