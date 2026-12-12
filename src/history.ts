/**
 * Projection of Pi request history into Antigravity ACP prompts.
 *
 * With `no-step-truncation.json` and `no-lazy-mcp.json` active natively in
 * `agy.exe`, opening prompts send `<conversation_history>` and trailing live input in a
 * single shot with no prelude round-trips or 160 KB budget truncation, while
 * system instructions travel natively via `session/new` `systemPrompt.append`.
 * @module pi-agy-acp/history
 */

import { createHash } from 'node:crypto'
import {
  LlmError,
  type ContentBlock,
  type GenerateOptions,
  type RequestMessage,
} from './protocol.ts'
import { CALL_TOOL_NAME } from './mcp-bridge.ts'
import { digest } from './util.ts'

/** Live input for a rebuild whose trailing messages are all tool results. */
export const EMPTY_INPUT_CONTINUATION =
  'Continue the task from the latest tool results above.'

/** One ACP prompt content block. */
export type AcpPromptBlock =
  | { type: 'text'; text: string }
  | { type: 'image'; data: string; mimeType: string }

/** System prompt and conversation messages split from one request. */
export interface SplitRequest {
  system: string
  messages: readonly RequestMessage[]
}

/** Split leading system messages (and the one-shot `system` field) from history. */
export function splitSystem(options: GenerateOptions): SplitRequest {
  const parts: string[] = []
  if (options.system !== undefined && options.system.length > 0)
    parts.push(options.system)
  let index = 0
  for (const message of options.messages) {
    if (message.role !== 'system') break
    if (message.content.some((b) => b.type === 'image')) {
      throw new LlmError(
        'Leading system messages do not support image content.',
        'INVALID_REQUEST',
        { kind: 'invalid_image', disposition: 'permanent' },
      )
    }
    parts.push(textOf(message.content))
    index++
  }
  return {
    system: parts.filter(Boolean).join('\n\n'),
    messages: options.messages.slice(index),
  }
}

/** Join the text blocks of one message. */
export function textOf(content: readonly ContentBlock[]): string {
  return content
    .filter(
      (b): b is Extract<ContentBlock, { type: 'text' }> => b.type === 'text',
    )
    .map((b) => b.text)
    .join('')
}

/** Bridge protocol instructions (appended after any Pi system prompt) sent via native `session/new` systemPrompt.append. */
export function bridgeSystemPrompt(
  system?: string,
  options?: { hasHistory?: boolean; hasTools?: boolean },
): string {
  const protocolLines: string[] = []
  if (options?.hasTools !== false) {
    protocolLines.push(
      `Every harness tool is declared directly by name. If a tool named \`X\` is absent from your direct tool declarations, invoke it via \`${CALL_TOOL_NAME}\` with \`{"name":"X","arguments":{...}}\`. Use only these tools; pass arguments as their schemas define.`,
    )
  }
  if (options?.hasHistory !== false) {
    protocolLines.push(
      'When the opening user message contains a <conversation_history> block, treat it as the earlier part of this conversation; continue from the newest input after it without repeating completed actions.',
    )
  }
  const protocol = protocolLines.join('\n')
  const trimmed = system?.trim() ?? ''
  if (protocol.length === 0) return trimmed
  return trimmed.length > 0 ? `${trimmed}\n\n${protocol}` : protocol
}

function pushText(blocks: AcpPromptBlock[], text: string): void {
  if (text.length === 0) return
  const prev = blocks.at(-1)
  if (prev?.type === 'text') prev.text += text
  else blocks.push({ type: 'text', text })
}

function pushBlock(blocks: AcpPromptBlock[], block: AcpPromptBlock): void {
  if (block.type === 'text') pushText(blocks, block.text)
  else blocks.push({ type: 'image', data: block.data, mimeType: block.mimeType })
}

function appendMessageBlocks(
  blocks: AcpPromptBlock[],
  content: readonly ContentBlock[],
): void {
  let emitted = false
  for (const block of content) {
    if (block.type !== 'text' && block.type !== 'image') continue
    if (emitted) pushText(blocks, '\n')
    emitted = true
    if (block.type === 'text') pushText(blocks, block.text)
    else blocks.push({ type: 'image', data: block.data, mimeType: block.mimeType })
  }
}

function renderTagged(
  openTag: string,
  closeTag: string,
  content: readonly ContentBlock[],
): AcpPromptBlock[] {
  const blocks: AcpPromptBlock[] = []
  pushText(blocks, `${openTag}\n`)
  appendMessageBlocks(blocks, content)
  pushText(blocks, `\n${closeTag}`)
  return blocks
}

/** Render earlier conversation messages as ordered multimodal ACP prompt blocks. */
export function renderTranscript(
  messages: readonly RequestMessage[],
): AcpPromptBlock[] {
  const items: AcpPromptBlock[][] = []
  for (const message of messages) {
    switch (message.role) {
      case 'user':
        items.push(renderTagged('<user>', '</user>', message.content))
        break
      case 'assistant': {
        let pendingBody: ContentBlock[] = []
        const flushBody = () => {
          const hasBody = pendingBody.some(
            (b) =>
              b.type === 'image' || (b.type === 'text' && b.text.length > 0),
          )
          if (hasBody) {
            items.push(renderTagged('<assistant>', '</assistant>', pendingBody))
          }
          pendingBody = []
        }
        for (const block of message.content) {
          if (block.type === 'tool-call') {
            flushBody()
            items.push([
              {
                type: 'text',
                text: `<tool_call id="${block.id}" name="${block.name}">\n${block.arguments}\n</tool_call>`,
              },
            ])
          } else if (block.type !== 'reasoning') {
            pendingBody.push(block)
          }
        }
        flushBody()
        break
      }
      case 'tool':
        items.push(
          renderTagged(
            `<tool_result id="${message.toolCallId}"${message.isError === true ? ' error="true"' : ''}>`,
            '</tool_result>',
            message.content,
          ),
        )
        break
      case 'system':
        if (
          message.content.some((b) => b.type === 'image') ||
          textOf(message.content).trim().length > 0
        ) {
          items.push(
            renderTagged('<system_update>', '</system_update>', message.content),
          )
        }
        break
      default:
        break
    }
  }
  const blocks: AcpPromptBlock[] = []
  for (let i = 0; i < items.length; i++) {
    if (i > 0) pushText(blocks, '\n\n')
    for (const block of items[i]!) pushBlock(blocks, block)
  }
  return blocks
}

/** Whether `messages` ends with an assistant tool-call batch matched 1:1 in order by trailing tool results. */
export function endsWithCompleteToolGroup(
  messages: readonly RequestMessage[],
): boolean {
  if (messages.length === 0 || messages[messages.length - 1]!.role !== 'tool') {
    return false
  }
  let i = messages.length - 1
  const actualIds: string[] = []
  while (i >= 0 && messages[i]!.role === 'tool') {
    actualIds.push((messages[i] as Extract<RequestMessage, { role: 'tool' }>).toolCallId)
    i--
  }
  actualIds.reverse()
  if (i < 0 || messages[i]!.role !== 'assistant') return false
  const assistant = messages[i] as Extract<
    RequestMessage,
    { role: 'assistant' }
  >
  const expectedIds: string[] = []
  for (const block of assistant.content) {
    if (block.type === 'tool-call') expectedIds.push(block.id)
  }
  if (
    expectedIds.length === 0 ||
    expectedIds.length !== actualIds.length ||
    new Set(expectedIds).size !== expectedIds.length
  ) {
    return false
  }
  for (let k = 0; k < expectedIds.length; k++) {
    if (expectedIds[k] !== actualIds[k]) return false
  }
  return true
}

function promptBlocks(content: readonly ContentBlock[]): AcpPromptBlock[] {
  const blocks: AcpPromptBlock[] = []
  for (const block of content) {
    if (block.type === 'text') {
      if (block.text.length > 0) blocks.push({ type: 'text', text: block.text })
    } else if (block.type === 'image') {
      blocks.push({ type: 'image', data: block.data, mimeType: block.mimeType })
    }
  }
  return blocks
}

/** Build the single opening prompt for a fresh or rebuilt ACP session. */
export function replayPrompt(
  history: readonly RequestMessage[],
  input: readonly RequestMessage[],
): AcpPromptBlock[] {
  const blocks: AcpPromptBlock[] = []
  const inputBlocks = inputPrompt(input)
  const continueAfterTools =
    input.length === 0 && endsWithCompleteToolGroup(history)
  if (history.length > 0) {
    const transcript = renderTranscript(history)
    if (transcript.length > 0) {
      const hasTrailing = inputBlocks.length > 0 || continueAfterTools
      pushText(blocks, '<conversation_history>\n')
      for (const block of transcript) pushBlock(blocks, block)
      pushText(
        blocks,
        hasTrailing
          ? '\n</conversation_history>\n\n'
          : '\n</conversation_history>',
      )
    }
  }
  if (inputBlocks.length > 0) {
    blocks.push(...inputBlocks)
  } else if (continueAfterTools) {
    blocks.push({ type: 'text', text: EMPTY_INPUT_CONTINUATION })
  }
  return blocks
}

/** Convert new input messages (user and system notices) into live prompt blocks. */
export function inputPrompt(
  input: readonly RequestMessage[],
): AcpPromptBlock[] {
  const blocks: AcpPromptBlock[] = []
  for (const message of input) {
    if (message.role === 'user') blocks.push(...promptBlocks(message.content))
    else blocks.push(...renderTranscript([message]))
  }
  return blocks
}

// --- Canonical Checkpoint Projection Identity (§2) ---

export const PROJECTION_DIGEST_PREFIX = 'sha256:v1:'
export const PROJECTION_DIGEST_RE = /^sha256:v1:[0-9a-f]{64}$/

export function isOwnProviderAssistant(
  message: RequestMessage,
  provider: string,
): boolean {
  return (
    message.role === 'assistant' &&
    message.source.kind === 'model' &&
    message.source.provider === provider
  )
}

export function messagePrefixKey(
  message: RequestMessage,
  index: number,
  provider: string,
  confirmedOwn = true,
): string {
  if (confirmedOwn && isOwnProviderAssistant(message, provider)) {
    const toolCalls = message.content
      .filter(
        (b): b is Extract<ContentBlock, { type: 'tool-call' }> =>
          b.type === 'tool-call',
      )
      .map((b) => ({ id: b.id, name: b.name, arguments: b.arguments }))
    return `own-assistant:${digest(toolCalls)}`
  }
  return message.id ?? `idx-${index}`
}

function normalizeProjectionContentBlocks(
  content: readonly ContentBlock[],
  includeReasoning: boolean,
): Record<string, unknown>[] {
  const out: Record<string, unknown>[] = []
  for (const block of content) {
    if (block.type === 'text') {
      out.push({ type: 'text', text: block.text })
    } else if (block.type === 'image') {
      out.push({ type: 'image', mimeType: block.mimeType, data: block.data })
    } else if (block.type === 'tool-call') {
      out.push({
        type: 'tool-call',
        id: block.id,
        name: block.name,
        arguments: block.arguments,
      })
    } else if (includeReasoning && block.type === 'reasoning') {
      out.push({ type: 'reasoning', text: block.text })
    }
  }
  return out
}

function normalizeProjectionMessage(
  message: RequestMessage,
  provider: string,
  confirmedOwn: boolean,
): Record<string, unknown> {
  if (message.role === 'assistant') {
    if (confirmedOwn && isOwnProviderAssistant(message, provider)) {
      const toolCalls = message.content
        .filter(
          (b): b is Extract<ContentBlock, { type: 'tool-call' }> =>
            b.type === 'tool-call',
        )
        .map((b) => ({ id: b.id, name: b.name, arguments: b.arguments }))
      return { role: 'assistant', own: true, toolCalls }
    }
    return {
      role: 'assistant',
      own: false,
      source: { kind: message.source.kind, provider: message.source.provider },
      content: normalizeProjectionContentBlocks(message.content, true),
    }
  }
  if (message.role === 'tool') {
    return {
      role: 'tool',
      toolCallId: message.toolCallId,
      isError: message.isError === true,
      content: normalizeProjectionContentBlocks(message.content, false),
    }
  }
  return {
    role: message.role,
    content: normalizeProjectionContentBlocks(message.content, false),
  }
}

export function canonicalMessageKey(
  message: RequestMessage,
  provider: string,
  confirmedOwn = false,
): string {
  return digest(normalizeProjectionMessage(message, provider, confirmedOwn))
}

export class BranchPayloadHasher {
  private readonly hasher = createHash('sha256')

  constructor() {
    this.hasher.update('pi-agy-branch-payload:v1\0')
  }

  pushPrefixMessage(
    message: RequestMessage,
    provider: string,
    confirmedOwn: boolean,
  ): this {
    const encoded = JSON.stringify(
      normalizeProjectionMessage(message, provider, confirmedOwn),
    )
    this.hasher.update(`P${encoded.length}:`)
    this.hasher.update(encoded)
    this.hasher.update('\0')
    return this
  }

  digestWithAnchor(
    anchorMessage: RequestMessage,
    provider: string,
    confirmedOwn = true,
  ): string {
    const clone = this.hasher.copy()
    const encoded = JSON.stringify(
      normalizeProjectionMessage(anchorMessage, provider, confirmedOwn),
    )
    clone.update(`A${encoded.length}:`)
    clone.update(encoded)
    clone.update('\0')
    return `${PROJECTION_DIGEST_PREFIX}${clone.digest('hex')}`
  }
}

export function computeBranchPayloadDigest(
  prefixMessages: readonly RequestMessage[],
  anchorMessage: RequestMessage,
  provider: string,
  confirmedOwnIndices?: ReadonlySet<number>,
): string {
  const hasher = new BranchPayloadHasher()
  for (let i = 0; i < prefixMessages.length; i++) {
    hasher.pushPrefixMessage(
      prefixMessages[i]!,
      provider,
      confirmedOwnIndices?.has(i) === true,
    )
  }
  return hasher.digestWithAnchor(anchorMessage, provider, true)
}

export function computeCheckpointProjectionDigest(input: {
  systemHash: string
  branchPayloadDigest: string
  toolsDigest: string
  knownTools: Readonly<Record<string, string>>
  anchorEntryId: string
}): string {
  const sortedKnownTools = Object.entries(input.knownTools).sort(([a], [b]) =>
    a < b ? -1 : a > b ? 1 : 0,
  )
  return `${PROJECTION_DIGEST_PREFIX}${createHash('sha256')
    .update(
      JSON.stringify({
        v: 1,
        systemHash: input.systemHash,
        branchPayloadDigest: input.branchPayloadDigest,
        toolsDigest: input.toolsDigest,
        knownTools: sortedKnownTools,
        anchorEntryId: input.anchorEntryId,
      }),
    )
    .digest('hex')}`
}
