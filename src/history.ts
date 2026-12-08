/**
 * Projection of Pi request history into Antigravity ACP prompts.
 *
 * With `no-step-truncation.json` and `no-lazy-mcp.json` active natively in
 * `agy.exe`, opening prompts send `<system_instructions>`, `<pi_history>`, and
 * trailing live input in a single shot with no prelude round-trips or 160 KB
 * budget truncation.
 * @module pi-agy-acp/history
 */

import type {
  ContentBlock,
  GenerateOptions,
  RequestMessage,
} from './protocol.ts'
import { AGENT_TOOL_PREFIX, CALL_TOOL_NAME } from './mcp-bridge.ts'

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

/** Static bridge instructions appended to the agent's system prompt. */
export function bridgeSystemPrompt(): string {
  return [
    'You are the primary model of a Pi coding agent session. The harness owns the conversation, the tools, and their permissions.',
    `Every harness tool is available to you under the prefix \`${AGENT_TOOL_PREFIX}\`: a tool named \`X\` in the harness instructions is the tool \`${AGENT_TOOL_PREFIX}X\`. If \`${AGENT_TOOL_PREFIX}X\` is absent from your direct tool declarations, invoke it via \`${AGENT_TOOL_PREFIX}${CALL_TOOL_NAME}\` with \`{"name":"X","arguments":{...}}\`. Use only these tools; pass arguments exactly as their schemas define.`,
    'When the opening user message contains <system_instructions> or <pi_history> blocks, treat <system_instructions> as harness instructions for the entire session and <pi_history> as the earlier part of this conversation; continue from the newest input after them without repeating completed actions.',
  ].join('\n')
}

/** Render the harness system prompt for delivery at the head of an opening prompt. */
export function renderSessionInstructions(system: string): string {
  return system.length > 0
    ? `<system_instructions>\n${system}\n</system_instructions>\n\n`
    : ''
}

/** Render earlier conversation messages as transcript text. */
export function renderTranscript(messages: readonly RequestMessage[]): string {
  const lines: string[] = []
  for (const message of messages) {
    switch (message.role) {
      case 'user':
        lines.push(`<user>\n${renderBlocks(message.content)}\n</user>`)
        break
      case 'assistant': {
        const text = renderBlocks(
          message.content.filter(
            (b) => b.type !== 'tool-call' && b.type !== 'reasoning',
          ),
        )
        if (text.length > 0) lines.push(`<assistant>\n${text}\n</assistant>`)
        for (const block of message.content) {
          if (block.type === 'tool-call') {
            lines.push(
              `<tool_call id="${block.id}" name="${AGENT_TOOL_PREFIX}${block.name}">\n${block.arguments}\n</tool_call>`,
            )
          }
        }
        break
      }
      case 'tool':
        lines.push(
          `<tool_result id="${message.toolCallId}"${message.isError === true ? ' error="true"' : ''}>\n${renderBlocks(message.content)}\n</tool_result>`,
        )
        break
      case 'system':
        lines.push(
          `<system_update>\n${renderBlocks(message.content)}\n</system_update>`,
        )
        break
      default:
        break
    }
  }
  return lines.join('\n\n')
}

function renderBlocks(content: readonly ContentBlock[]): string {
  const parts: string[] = []
  for (const block of content) {
    if (block.type === 'text') parts.push(block.text)
    else if (block.type === 'image') parts.push('[image]')
  }
  return parts.join('\n')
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
  options: { system?: string } = {},
): AcpPromptBlock[] {
  const blocks: AcpPromptBlock[] = []
  const preamble = renderSessionInstructions(options.system ?? '')
  if (preamble.length > 0) blocks.push({ type: 'text', text: preamble })
  if (history.length > 0) {
    const transcript = renderTranscript(history)
    if (transcript.length > 0) {
      blocks.push({
        type: 'text',
        text: `<pi_history>\n${transcript}\n</pi_history>\n\n`,
      })
    }
  }
  blocks.push(
    ...(input.length > 0
      ? inputPrompt(input)
      : [{ type: 'text' as const, text: EMPTY_INPUT_CONTINUATION }]),
  )
  return blocks
}

/** Convert new input messages (user and system notices) into live prompt blocks. */
export function inputPrompt(
  input: readonly RequestMessage[],
): AcpPromptBlock[] {
  const blocks: AcpPromptBlock[] = []
  for (const message of input) {
    if (message.role === 'user') blocks.push(...promptBlocks(message.content))
    else {
      const text = renderTranscript([message])
      if (text.length > 0) blocks.push({ type: 'text', text })
    }
  }
  if (blocks.length === 0) blocks.push({ type: 'text', text: 'Continue.' })
  return blocks
}
