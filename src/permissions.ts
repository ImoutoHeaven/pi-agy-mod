/**
 * Pure permission-identity helpers that reconcile structured MCP metadata
 * reported by the agent across `session/update` and `session/request_permission`.
 * @module pi-agy-acp/permissions
 */

import type {
  AcpPermissionRequest,
  AcpSessionUpdate,
  AcpToolCallMeta,
} from './acp-process.ts'
import { MCP_SERVER_NAME } from './mcp-bridge.ts'
import { isRecord } from './util.ts'

/** Structured MCP metadata the agent reported for one tool call. */
export interface ReportedToolCall {
  kind?: string
  serverName?: string
  toolName?: string
  /** Set when later updates contradicted an already established field. */
  conflict?: boolean
}

/** Read a non-empty string field. */
function nonEmpty(value: unknown): string | undefined {
  return typeof value === 'string' && value.length > 0 ? value : undefined
}

/**
 * Resolve one explicit metadata field across candidate aliases, flagging when
 * any two non-empty candidates disagree.
 */
function reconcileCandidates(values: readonly unknown[]): {
  value?: string
  conflict: boolean
} {
  let value: string | undefined
  let conflict = false
  for (const raw of values) {
    const candidate = nonEmpty(raw)
    if (candidate === undefined) continue
    if (value === undefined) value = candidate
    else if (value !== candidate) conflict = true
  }
  return { ...(value !== undefined ? { value } : {}), conflict }
}

/**
 * Extract tool identity `(serverName, toolName)` from `session/update`
 * (`recordReportedToolCall`) or `session/request_permission` (`answerPermission`).
 * Reads top-level `mcpServerName`/`mcpToolName` or `_meta`, and reconciles flat
 * `name` (`mcp_<server>_<tool>` or unprefixed under `no-mcp-prefix`). Foreign
 * `mcp_<other>_` flat names map to a `non-host:<name>` server sentinel, while
 * unprefixed flat names without an explicit server return `{ toolName }` so the
 * permission gate can verify `mcpSeen`, MCP `kind`, and advertised tools.
 * Contradictions across explicit fields or `name` set `conflict: true`.
 * `title` and `rawInput` are deliberately not consulted.
 */
export function structuredToolMeta(
  toolCall: AcpPermissionRequest['toolCall'],
): {
  serverName?: string
  toolName?: string
  conflict?: boolean
} {
  const meta: AcpToolCallMeta | undefined = toolCall?._meta
  const server = reconcileCandidates([
    toolCall?.mcpServerName,
    meta?.mcpServerName,
    meta?.serverName,
    meta?.server,
  ])
  const tool = reconcileCandidates([
    toolCall?.mcpToolName,
    meta?.mcpToolName,
    meta?.toolName,
    meta?.tool,
  ])
  const explicitServer = server.value
  const explicitTool = tool.value
  const flat = nonEmpty(toolCall?.name)
  if (flat === undefined) {
    const conflict = server.conflict || tool.conflict
    return {
      ...(explicitServer !== undefined ? { serverName: explicitServer } : {}),
      ...(explicitTool !== undefined ? { toolName: explicitTool } : {}),
      ...(conflict ? { conflict: true } : {}),
    }
  }
  const candidateServer = explicitServer ?? MCP_SERVER_NAME
  const prefix = `mcp_${candidateServer}_`
  const hasPrefixedTool =
    flat.startsWith(prefix) && flat.length > prefix.length
  const unprefixed = !flat.startsWith('mcp_')
  const flatTool = hasPrefixedTool ? flat.slice(prefix.length) : flat
  const flatServer = hasPrefixedTool
    ? candidateServer
    : unprefixed
      ? explicitServer
      : `non-host:${flat}`
  const hasExplicit = explicitServer !== undefined || explicitTool !== undefined
  const conflict =
    server.conflict ||
    tool.conflict ||
    (hasExplicit &&
      ((!hasPrefixedTool && !unprefixed) ||
        (explicitTool !== undefined && explicitTool !== flatTool)))
  return {
    ...(explicitServer !== undefined || flatServer !== undefined
      ? { serverName: explicitServer ?? flatServer }
      : {}),
    toolName: explicitTool ?? flatTool,
    ...(conflict ? { conflict: true } : {}),
  }
}

/**
 * Record the structured metadata of one agent-reported tool-call update.
 * The first report establishes the identity; later updates merge only the
 * fields actually present, so a status-only `tool_call_update` never wipes an
 * established `server`/`tool`/`kind`. A later field that contradicts the
 * established identity keeps the original value and marks the record
 * anomalous — the permission gate refuses every further request for that call.
 * @returns 'created' | 'merged' | 'conflict', or undefined for ignored updates.
 */
export function recordReportedToolCall(
  conv: { reportedToolCalls: Map<string, ReportedToolCall> },
  update: AcpSessionUpdate,
): 'created' | 'merged' | 'conflict' | undefined {
  if (
    update.sessionUpdate !== 'tool_call' &&
    update.sessionUpdate !== 'tool_call_update'
  )
    return
  if (typeof update.toolCallId !== 'string' || update.toolCallId.length === 0)
    return
  const {
    serverName,
    toolName,
    conflict: metaConflict,
  } = structuredToolMeta(update)
  const kind = typeof update.kind === 'string' ? update.kind : undefined
  const existing = conv.reportedToolCalls.get(update.toolCallId)
  const merged: ReportedToolCall = existing === undefined ? {} : { ...existing }
  let conflict = metaConflict === true
  if (kind !== undefined) {
    if (merged.kind !== undefined && merged.kind !== kind) conflict = true
    else merged.kind = kind
  }
  if (serverName !== undefined) {
    if (merged.serverName !== undefined && merged.serverName !== serverName)
      conflict = true
    else merged.serverName = serverName
  }
  if (toolName !== undefined) {
    if (merged.toolName !== undefined && merged.toolName !== toolName)
      conflict = true
    else merged.toolName = toolName
  }
  if (conflict) merged.conflict = true
  conv.reportedToolCalls.set(update.toolCallId, merged)
  if (conflict) return 'conflict'
  return existing === undefined ? 'created' : 'merged'
}

/** Whether `rawInput` carries no arguments at all (MCP server loading probes). */
export function isEmptyInput(rawInput: unknown): boolean {
  if (rawInput === undefined || rawInput === null) return true
  if (typeof rawInput === 'string') return rawInput.trim().length === 0
  if (Array.isArray(rawInput)) return rawInput.length === 0
  if (isRecord(rawInput)) return Object.keys(rawInput).length === 0
  return false
}
