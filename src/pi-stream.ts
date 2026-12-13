import {
  createAssistantMessageEventStream,
  calculateCost,
  getCurrentTools,
  ToolCallArgumentsStream,
} from '@earendil-works/pi-ai'
import type {
  AssistantMessage,
  Model,
  Api,
  SimpleStreamOptions,
  TranscriptContext,
} from '@earendil-works/pi-ai'
import { requestMessages } from './pi-messages.ts'
import type {
  ContentBlock,
  FailureDisposition,
  FailureKind,
  GenerateOptions,
  LlmErrorCode,
  RequestMessage,
  StreamChunk,
  ToolSchema,
} from './protocol.ts'
import { LlmError } from './protocol.ts'
import { mapError } from './runtime-errors.ts'
import { isRecord } from './util.ts'

export { requestMessages }

const VALID_MESSAGE_ROLES = new Set(['system', 'user', 'assistant', 'tool'])

function isValidContentBlock(block: unknown): block is ContentBlock {
  if (!isRecord(block) || typeof block.type !== 'string') return false
  switch (block.type) {
    case 'text':
    case 'reasoning':
      return typeof block.text === 'string'
    case 'image':
      return typeof block.data === 'string' && typeof block.mimeType === 'string'
    case 'tool-call':
      return (
        typeof block.id === 'string' &&
        typeof block.name === 'string' &&
        typeof block.arguments === 'string'
      )
    default:
      return false
  }
}

function validatePayloadMessages(
  messages: readonly unknown[],
): asserts messages is RequestMessage[] {
  for (const m of messages) {
    if (!isRecord(m)) {
      throw new PayloadValidationError(
        'onPayload replacement messages entries must be objects',
      )
    }
    if (typeof m.role !== 'string' || !VALID_MESSAGE_ROLES.has(m.role)) {
      throw new PayloadValidationError(
        'onPayload replacement message role must be system, user, assistant, or tool',
      )
    }
    if (!Array.isArray(m.content) || !m.content.every(isValidContentBlock)) {
      throw new PayloadValidationError(
        'onPayload replacement message content must be an array of valid content blocks',
      )
    }
    if (
      m.role === 'tool' &&
      (typeof m.toolCallId !== 'string' || m.toolCallId.trim().length === 0)
    ) {
      throw new PayloadValidationError(
        'onPayload replacement tool message must include a non-empty string toolCallId',
      )
    }
    if (
      m.role === 'assistant' &&
      (!isRecord(m.source) ||
        typeof m.source.kind !== 'string' ||
        typeof m.source.provider !== 'string')
    ) {
      throw new PayloadValidationError(
        'onPayload replacement assistant message must include a source object with string kind and provider',
      )
    }
  }
}

function validatePayloadTools(
  tools: readonly unknown[],
): asserts tools is ToolSchema[] {
  for (const t of tools) {
    if (!isRecord(t)) {
      throw new PayloadValidationError(
        'onPayload replacement tools entries must be objects',
      )
    }
    if (typeof t.name !== 'string' || t.name.trim().length === 0) {
      throw new PayloadValidationError(
        'onPayload replacement tool must include a non-empty string name',
      )
    }
    if (typeof t.description !== 'string') {
      throw new PayloadValidationError(
        'onPayload replacement tool must include a string description',
      )
    }
    if (!isRecord(t.parameters)) {
      throw new PayloadValidationError(
        'onPayload replacement tool must include an object parameters schema',
      )
    }
  }
}

function clonePayloadMessages(
  messages: readonly RequestMessage[],
): RequestMessage[] {
  return messages.map((message) => {
    const content = Array.isArray(message.content)
      ? message.content.map((block) => ({ ...block }))
      : message.content
    if (message.role === 'assistant' && message.source) {
      return {
        ...message,
        source: { ...message.source },
        content,
      }
    }
    return { ...message, content }
  })
}

function cloneToolParameters(
  parameters: Record<string, unknown>,
): Record<string, unknown> {
  let serialized: string | undefined
  try {
    serialized = JSON.stringify(parameters)
  } catch {
    throw new PayloadValidationError(
      'onPayload replacement tool parameters must be JSON-serializable',
    )
  }
  if (serialized === undefined) {
    throw new PayloadValidationError(
      'onPayload replacement tool parameters must serialize to a JSON object',
    )
  }
  const cloned: unknown = JSON.parse(serialized)
  if (!isRecord(cloned)) {
    throw new PayloadValidationError(
      'onPayload replacement tool parameters must serialize to a JSON object',
    )
  }
  return cloned
}

function clonePayloadTools(tools: readonly ToolSchema[]): ToolSchema[] {
  return tools.map((t) => ({
    ...t,
    parameters:
      t.parameters !== undefined
        ? cloneToolParameters(t.parameters)
        : t.parameters,
  }))
}

const SAFE_TIMESTAMP_RE = /^[0-9T:\-.Z+]{4,64}$/

const PI_ERROR_MESSAGES: Record<LlmErrorCode, string> = {
  ABORTED: 'Request aborted',
  AUTH: 'Antigravity authentication required (sign in with `agy` or `agy acp --login`)',
  CONTEXT_WINDOW_EXCEEDED:
    'context_length_exceeded: Antigravity context window exceeded',
  EMPTY_RESPONSE: 'Antigravity returned an empty response',
  INVALID_PAYLOAD: 'Antigravity rejected invalid payload',
  INVALID_REQUEST: 'Antigravity rejected invalid request',
  PERMISSION_DENIED: 'Antigravity permission denied (403 PERMISSION_DENIED)',
  PROVIDER_ERROR: 'Antigravity provider failure',
  QUOTA: 'Antigravity quota exceeded',
  RATE_LIMIT: 'Antigravity rate limit exceeded',
  REFUSAL: 'Antigravity refused the request',
  SERVER: 'Antigravity upstream service unavailable',
  TIMEOUT: 'Antigravity request timeout',
  TRANSPORT: 'Antigravity network error',
  UNKNOWN_MODEL: 'Antigravity model not found (404 NOT_FOUND)',
}

const PI_KIND_MESSAGES: Partial<Record<FailureKind, string>> = {
  disposed: 'Antigravity ACP runtime is disposed.',
  config_error: 'Antigravity ACP configuration or protocol error',
  stream_incomplete:
    'Antigravity network error: stream ended without a finish event',
  transient_not_found:
    'Antigravity upstream service unavailable (404 after reaching the model)',
  invalid_thinking_signature:
    'Antigravity rejected an invalid thinking signature',
  session_db_unreadable: 'Antigravity session DB could not be read',
  unknown_tool_execution:
    'Antigravity pending tool handoff interrupted without tool results; execution state is unknown',
  empty_request:
    'Antigravity rejected empty request: no prompt content or tool continuation to send',
  invalid_image:
    'Antigravity rejected request: unsupported image or unable to process input image',
  // shortcut: relies on Pi RETRYABLE_PROVIDER_ERROR_PATTERN matching "provider stopped with: malformed_response" (Pi 1.9.1/1.10.0), update if Pi adds a dedicated retryable error code.
  malformed_tool_call:
    'Antigravity provider stopped with: malformed_response (malformed tool call)',
}

class PayloadValidationError extends LlmError {
  constructor(message: string) {
    super(message, 'INVALID_PAYLOAD', {
      kind: 'invalid_payload',
      disposition: 'permanent',
    })
  }
}

function formatDelaySuffix(options?: {
  resetTimestamp?: string
  retryAfterSeconds?: number
}): string {
  const details: string[] = []
  if (
    options?.resetTimestamp !== undefined &&
    SAFE_TIMESTAMP_RE.test(options.resetTimestamp)
  ) {
    details.push(`resets at ${options.resetTimestamp}`)
  }
  if (
    options?.retryAfterSeconds !== undefined &&
    Number.isFinite(options.retryAfterSeconds) &&
    options.retryAfterSeconds > 0
  ) {
    details.push(`retry in ${Number(options.retryAfterSeconds.toFixed(3))}s`)
  }
  return details.length > 0 ? ` (${details.join(', ')})` : ''
}

function formatPiErrorMessage(
  code: LlmErrorCode,
  options?: {
    kind?: FailureKind
    resetTimestamp?: string
    retryAfterSeconds?: number
  },
): string {
  const kindMsg =
    options?.kind !== undefined ? PI_KIND_MESSAGES[options.kind] : undefined
  if (kindMsg !== undefined) return kindMsg
  const base = PI_ERROR_MESSAGES[code]
  if (code === 'QUOTA' || code === 'RATE_LIMIT' || code === 'SERVER') {
    return `${base}${formatDelaySuffix(options)}`
  }
  return base
}

function mapPiFailure(input: {
  aborted: boolean
  failure?: {
    message: string
    code: LlmErrorCode
    kind?: FailureKind
    disposition?: FailureDisposition
  }
  error?: unknown
  isCallback?: boolean
}): { reason: 'aborted' | 'error'; errorMessage: string | undefined } {
  if (input.aborted) {
    return {
      reason: 'aborted',
      errorMessage:
        input.failure !== undefined || input.error !== undefined
          ? 'Request aborted'
          : undefined,
    }
  }
  if (input.failure !== undefined) {
    if (
      input.failure.code === 'ABORTED' ||
      input.failure.disposition === 'aborted'
    ) {
      return { reason: 'aborted', errorMessage: 'Request aborted' }
    }
    return {
      reason: 'error',
      errorMessage: formatPiErrorMessage(input.failure.code, {
        kind: input.failure.kind,
      }),
    }
  }
  if (input.isCallback) {
    return {
      reason: 'error',
      errorMessage: 'Antigravity extension callback failed',
    }
  }
  const err = input.error
  if (err instanceof PayloadValidationError) {
    return { reason: 'error', errorMessage: err.message }
  }
  const mapped = mapError(err)
  if (mapped.code === 'ABORTED' || mapped.disposition === 'aborted') {
    return { reason: 'aborted', errorMessage: 'Request aborted' }
  }
  return {
    reason: 'error',
    errorMessage: formatPiErrorMessage(mapped.code, {
      kind: mapped.kind,
      resetTimestamp: mapped.resetTimestamp,
      retryAfterSeconds: mapped.retryAfterSeconds,
    }),
  }
}
export interface StreamRuntime {
  stream(options: GenerateOptions): AsyncIterable<StreamChunk>
}
export function streamPi(
  runtime: StreamRuntime,
  model: Model<Api>,
  context: TranscriptContext,
  options: SimpleStreamOptions = {},
) {
  const stream = createAssistantMessageEventStream()
  const message: AssistantMessage = {
    role: 'assistant',
    api: model.api,
    provider: model.provider,
    model: model.id,
    timestamp: Date.now(),
    stopReason: 'pending',
    content: [],
    usage: {
      input: 0,
      output: 0,
      cacheRead: 0,
      cacheWrite: 0,
      totalTokens: 0,
      cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
    },
  }
  const signal = options.signal
  const toolArguments = new Map<number, ToolCallArgumentsStream>()
  let published = false
  const scrubToolCalls = (
    allowToolCalls: boolean,
    allowedIds?: ReadonlySet<string>,
  ): void => {
    const seenIds = new Set<string>()
    message.content = message.content.filter((block, idx) => {
      if (block === undefined) return false
      if (block.type !== 'toolCall') return true
      if (!allowToolCalls) return false
      if (toolArguments.has(idx)) return false
      if (allowedIds !== undefined && !allowedIds.has(block.id)) {
        return false
      }
      if (
        typeof block.id !== 'string' ||
        block.id.trim().length === 0 ||
        typeof block.name !== 'string' ||
        block.name.trim().length === 0 ||
        !isRecord(block.arguments)
      ) {
        return false
      }
      if (seenIds.has(block.id)) return false
      seenIds.add(block.id)
      return true
    })
  }
  const publishDone = (reason: 'stop' | 'length' | 'toolUse'): void => {
    published = true
    message.stopReason = reason
    stream.push({ type: 'done', reason, message })
  }
  const publishError = (
    reason: 'aborted' | 'error',
    errMsg?: string,
  ): void => {
    published = true
    message.stopReason = reason
    message.errorMessage = errMsg
    stream.push({ type: 'error', reason, error: message })
  }
  void (async () => {
    let inCallback = false
    try {
      const sessionId = options.sessionId
      const ephemeral =
        options.disableContinuation === true ||
        options.cacheRetention === 'none'
      const initialTools: GenerateOptions['tools'] = getCurrentTools(
        context.messages,
      ).map((t) => ({
        name: t.name,
        description: t.description,
        parameters: t.parameters as Record<string, unknown>,
      }))
      let request: GenerateOptions = {
        model: model.id,
        messages: requestMessages(context.messages),
        tools: initialTools,
        sessionId,
        signal,
        ephemeral,
        reasoningEffort: {
          off: undefined,
          minimal: 'low',
          low: 'low',
          medium: 'medium',
          high: 'high',
          xhigh: 'xhigh',
          max: 'max',
        }[options.reasoning ?? 'off'],
      }
      // onPayload may replace or mutate request content, but harness-owned routing/lifecycle
      // metadata (sessionId, signal, ephemeral) is always preserved. Omitting `tools` inherits
      // the original tools; passing `tools: []` explicitly disables them.
      let replacement: unknown
      if (options.onPayload !== undefined) {
        const hookPayload: GenerateOptions = {
          ...request,
          messages: clonePayloadMessages(request.messages),
          tools: clonePayloadTools(initialTools ?? []),
        }
        inCallback = true
        replacement = await options.onPayload(hookPayload, model)
        inCallback = false
        request = hookPayload
      }
      const candidate: unknown = replacement !== undefined ? replacement : request
      if (!isRecord(candidate)) {
        throw new PayloadValidationError(
          'onPayload must return a payload object or undefined',
        )
      }
      if (
        typeof candidate.model !== 'string' ||
        candidate.model.trim().length === 0
      ) {
        throw new PayloadValidationError(
          'onPayload replacement must include a non-empty string model',
        )
      }
      if (!Array.isArray(candidate.messages)) {
        throw new PayloadValidationError(
          'onPayload replacement must include a messages array',
        )
      }
      if (candidate.tools !== undefined && !Array.isArray(candidate.tools)) {
        throw new PayloadValidationError(
          'onPayload replacement tools must be an array when provided',
        )
      }
      if (
        candidate.system !== undefined &&
        typeof candidate.system !== 'string'
      ) {
        throw new PayloadValidationError(
          'onPayload replacement system must be a string when provided',
        )
      }
      if (
        candidate.reasoningEffort !== undefined &&
        typeof candidate.reasoningEffort !== 'string'
      ) {
        throw new PayloadValidationError(
          'onPayload replacement reasoningEffort must be a string when provided',
        )
      }
      if (options.onPayload !== undefined) {
        validatePayloadMessages(candidate.messages)
        if (candidate.tools !== undefined) {
          validatePayloadTools(candidate.tools)
        }
      }
      request = {
        model: candidate.model,
        messages:
          options.onPayload !== undefined
            ? clonePayloadMessages(
                candidate.messages as GenerateOptions['messages'],
              )
            : (candidate.messages as GenerateOptions['messages']),
        system: candidate.system,
        tools:
          candidate.tools === undefined
            ? initialTools
            : options.onPayload !== undefined
              ? clonePayloadTools(candidate.tools as readonly ToolSchema[])
              : (candidate.tools as GenerateOptions['tools']),
        reasoningEffort: candidate.reasoningEffort,
        sessionId,
        signal,
        ephemeral,
      }
      stream.push({ type: 'start', partial: message })
      let finish: Extract<StreamChunk, { type: 'finish' }> | undefined
      let responseReported = false
      for await (const chunk of runtime.stream(request)) {
        if (chunk.type === 'finish') {
          finish = chunk
          if (chunk.reason.kind === 'tool-calls') {
            const allowedIds =
              chunk.reason.toolCallIds !== undefined
                ? new Set(chunk.reason.toolCallIds)
                : undefined
            if (!signal?.aborted) {
              scrubToolCalls(true, allowedIds)
              if (message.content.some((b) => b.type === 'toolCall')) {
                publishDone('toolUse')
                // Invoke finish observer after publication so sync throw/abort cannot undo handoff or leak.
                try {
                  void Promise.resolve(
                    options.onProviderStreamEvent?.(chunk, model),
                  ).catch(() => {})
                } catch {
                  // Ignore synchronous observer errors after toolUse is already published.
                }
                return
              }
            }
            if (options.onProviderStreamEvent !== undefined) {
              inCallback = true
              await options.onProviderStreamEvent(chunk, model)
              inCallback = false
            }
            break
          }
        }
        if (
          !responseReported &&
          !(chunk.type === 'finish' && chunk.reason.kind === 'aborted')
        ) {
          // ACP has no HTTP headers; report a synthetic response before its first event.
          if (options.onResponse !== undefined) {
            inCallback = true
            await options.onResponse({ status: 200, headers: {} }, model)
            inCallback = false
          }
          responseReported = true
        }
        if (options.onProviderStreamEvent !== undefined) {
          inCallback = true
          await options.onProviderStreamEvent(chunk, model)
          inCallback = false
        }
        if (chunk.type === 'finish') {
          continue
        }
        if (chunk.type === 'usage') {
          const u = chunk.usage
          Object.assign(message.usage, {
            input: u.inputTokens,
            output: u.outputTokens,
            cacheRead: u.cacheReadTokens ?? 0,
            cacheWrite: u.cacheWriteTokens ?? 0,
            reasoning: u.reasoningTokens,
            totalTokens: u.totalTokens,
          })
          calculateCost(model, message.usage)
        } else if (chunk.type === 'block-start') {
          const contentIndex = chunk.index
          if (chunk.blockType === 'tool-call') continue // Identity arrives with the first tool delta.
          const thinking = chunk.blockType === 'reasoning'
          message.content[contentIndex] = thinking
            ? { type: 'thinking', thinking: '' }
            : { type: 'text', text: '' }
          stream.push({
            type: thinking ? 'thinking_start' : 'text_start',
            contentIndex,
            partial: message,
          })
        } else if (
          chunk.type === 'text-delta' ||
          chunk.type === 'reasoning-delta'
        ) {
          const block = message.content[chunk.index]!
          if (block.type === 'text') block.text += chunk.text
          if (block.type === 'thinking') block.thinking += chunk.text
          stream.push({
            type: chunk.type === 'text-delta' ? 'text_delta' : 'thinking_delta',
            contentIndex: chunk.index,
            delta: chunk.text,
            partial: message,
          })
        } else if (chunk.type === 'tool-call-delta') {
          let args = toolArguments.get(chunk.index)
          if (!args) {
            args = new ToolCallArgumentsStream()
            toolArguments.set(chunk.index, args)
            message.content[chunk.index] = {
              type: 'toolCall',
              id: chunk.id,
              name: chunk.name,
              arguments: {},
            }
            stream.push({
              type: 'toolcall_start',
              contentIndex: chunk.index,
              partial: message,
            })
          }
          const block = message.content[chunk.index]!
          if (block.type === 'toolCall')
            block.arguments = args.append(chunk.argumentsDelta)
          stream.push({
            type: 'toolcall_delta',
            contentIndex: chunk.index,
            delta: chunk.argumentsDelta,
            partial: message,
          })
        } else if (chunk.type === 'block-end') {
          const block = message.content[chunk.index]!
          if (block.type === 'toolCall') {
            const args = toolArguments.get(chunk.index)!
            if (chunk.block.type === 'tool-call')
              args.replace(chunk.block.arguments)
            Object.assign(block, args.finish())
            toolArguments.delete(chunk.index)
            stream.push({
              type: 'toolcall_end',
              contentIndex: chunk.index,
              toolCall: block,
              partial: message,
            })
          } else
            stream.push({
              type: block.type === 'thinking' ? 'thinking_end' : 'text_end',
              contentIndex: chunk.index,
              content: block.type === 'thinking' ? block.thinking : block.text,
              partial: message,
            })
        }
      }
      // Drain the generator before publishing non-toolUse completions so runtime cleanup finishes first.
      if (finish) {
        const reason = finish.reason.kind
        if (reason === 'aborted' || reason === 'error' || signal?.aborted) {
          scrubToolCalls(false)
          const mapped = mapPiFailure({
            aborted: reason === 'aborted' || signal?.aborted === true,
            failure: finish.reason.failure,
          })
          publishError(mapped.reason, mapped.errorMessage)
        } else if (reason === 'tool-calls') {
          scrubToolCalls(false)
          publishError('error', 'Tool call batch had no valid tool calls')
        } else {
          scrubToolCalls(false)
          publishDone(reason === 'max-tokens' ? 'length' : 'stop')
        }
        return
      }
      throw new LlmError(
        'Antigravity network error: stream ended without a finish event',
        'TRANSPORT',
        { kind: 'stream_incomplete', disposition: 'transient' },
      )
    } catch (error) {
      if (published) return
      scrubToolCalls(false)
      const mapped = mapPiFailure({
        aborted: signal?.aborted === true,
        error,
        isCallback: inCallback,
      })
      publishError(mapped.reason, mapped.errorMessage)
    } finally {
      stream.end()
    }
  })()
  return stream
}
