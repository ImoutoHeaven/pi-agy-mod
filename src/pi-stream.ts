import {
  createAssistantMessageEventStream,
  calculateCost,
  getCurrentTools,
  getSystemMessageText,
  renderSystemMessageUpdate,
  ToolCallArgumentsStream,
} from '@earendil-works/pi-ai'
import type {
  AssistantMessage,
  Message,
  Model,
  Api,
  SimpleStreamOptions,
  TranscriptContext,
} from '@earendil-works/pi-ai'
import type {
  ContentBlock,
  GenerateOptions,
  LlmErrorCode,
  RequestMessage,
  StreamChunk,
} from './protocol.ts'
import { LlmError } from './protocol.ts'
import { digest, isRecord } from './util.ts'

export function requestMessages(messages: Message[]): RequestMessage[] {
  let leadingSystem = true
  return messages.flatMap<RequestMessage>((message) => {
    if (message.role === 'system') {
      const text = leadingSystem
        ? getSystemMessageText(message)
        : renderSystemMessageUpdate(message)
      if (!leadingSystem && text.trim().length === 0) return []
      const content: ContentBlock[] = [{ type: 'text', text }]
      return {
        id: digest({ role: 'system', content }),
        role: 'system',
        content,
      }
    }
    leadingSystem = false
    const content: ContentBlock[] =
      typeof message.content === 'string'
        ? [{ type: 'text', text: message.content }]
        : message.content.map((block) => {
            switch (block.type) {
              case 'thinking':
                return { type: 'reasoning', text: block.thinking }
              case 'toolCall':
                return {
                  type: 'tool-call',
                  id: block.id,
                  name: block.name,
                  arguments: JSON.stringify(block.arguments),
                }
              default:
                return block
            }
          })
    if (message.role === 'toolResult') {
      return {
        id: digest({
          role: 'tool',
          toolCallId: message.toolCallId,
          isError: message.isError,
          content,
        }),
        role: 'tool',
        toolCallId: message.toolCallId,
        isError: message.isError,
        content,
      }
    }
    if (message.role === 'assistant') {
      return {
        id: digest({ role: 'assistant', content }),
        role: 'assistant',
        source: { kind: 'model', provider: message.provider },
        content,
      }
    }
    return {
      id: digest({ role: 'user', content }),
      role: 'user',
      content,
    }
  })
}

function errorMessage(
  message: string | undefined,
  code?: LlmErrorCode,
): string | undefined {
  if (
    code === 'CONTEXT_WINDOW_EXCEEDED' &&
    !/context_length_exceeded/i.test(message ?? '')
  )
    return `context_length_exceeded: ${message ?? ''}`
  if (
    code === 'QUOTA' &&
    !/quota exceeded|insufficient_quota/i.test(message ?? '')
  )
    return `quota exceeded: ${message ?? ''}`
  return message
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
      const replacement = await options.onPayload?.(request, model)
      const candidate: unknown = replacement !== undefined ? replacement : request
      if (!isRecord(candidate)) {
        throw new LlmError(
          'onPayload must return a payload object or undefined',
          'INVALID_PAYLOAD',
        )
      }
      if (
        typeof candidate.model !== 'string' ||
        candidate.model.trim().length === 0
      ) {
        throw new LlmError(
          'onPayload replacement must include a non-empty string model',
          'INVALID_PAYLOAD',
        )
      }
      if (!Array.isArray(candidate.messages)) {
        throw new LlmError(
          'onPayload replacement must include a messages array',
          'INVALID_PAYLOAD',
        )
      }
      if (candidate.tools !== undefined && !Array.isArray(candidate.tools)) {
        throw new LlmError(
          'onPayload replacement tools must be an array when provided',
          'INVALID_PAYLOAD',
        )
      }
      if (
        candidate.system !== undefined &&
        typeof candidate.system !== 'string'
      ) {
        throw new LlmError(
          'onPayload replacement system must be a string when provided',
          'INVALID_PAYLOAD',
        )
      }
      if (
        candidate.reasoningEffort !== undefined &&
        typeof candidate.reasoningEffort !== 'string'
      ) {
        throw new LlmError(
          'onPayload replacement reasoningEffort must be a string when provided',
          'INVALID_PAYLOAD',
        )
      }
      request = {
        model: candidate.model,
        messages: candidate.messages as GenerateOptions['messages'],
        system: candidate.system,
        tools:
          candidate.tools === undefined
            ? initialTools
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
            await options.onProviderStreamEvent?.(chunk, model)
            break
          }
        }
        if (
          !responseReported &&
          !(chunk.type === 'finish' && chunk.reason.kind === 'aborted')
        ) {
          // ACP has no HTTP headers; report a synthetic response before its first event.
          await options.onResponse?.({ status: 200, headers: {} }, model)
          responseReported = true
        }
        await options.onProviderStreamEvent?.(chunk, model)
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
          const terminalReason =
            reason === 'error' && !signal?.aborted ? 'error' : 'aborted'
          publishError(
            terminalReason,
            terminalReason === 'aborted' && reason !== 'aborted'
              ? 'Request aborted'
              : errorMessage(
                  finish.reason.failure?.message,
                  finish.reason.failure?.code,
                ),
          )
        } else if (reason === 'tool-calls') {
          scrubToolCalls(false)
          publishError('error', 'Tool call batch had no valid tool calls')
        } else {
          scrubToolCalls(false)
          publishDone(reason === 'max-tokens' ? 'length' : 'stop')
        }
        return
      }
      throw new Error('ACP stream ended without a finish event')
    } catch (error) {
      if (published) return
      scrubToolCalls(false)
      publishError(
        signal?.aborted ? 'aborted' : 'error',
        errorMessage(
          error instanceof Error ? error.message : String(error),
          error instanceof LlmError ? error.code : undefined,
        ),
      )
    } finally {
      stream.end()
    }
  })()
  return stream
}
