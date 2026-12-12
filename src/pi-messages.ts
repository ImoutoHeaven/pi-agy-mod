/**
 * Pi transcript message conversion into provider-neutral ACP request messages.
 * @module pi-agy-acp/pi-messages
 */

import {
  getSystemMessageText,
  renderSystemMessageUpdate,
} from '@earendil-works/pi-ai'
import type { Message } from '@earendil-works/pi-ai'
import type { ContentBlock, RequestMessage } from './protocol.ts'
import { digest } from './util.ts'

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
                return { ...block }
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
