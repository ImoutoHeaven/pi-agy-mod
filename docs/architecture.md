# Architecture

Subsystem contracts, native doorstop design, and security boundaries for
`pi-agy-mod`.

## Two-sided alignment (`agy-doorstop` + TS runtime)

`pi-agy-mod` pairs a C11 Windows `dbghelp.dll` proxy loader (`agy-doorstop/`)
with a streamlined TypeScript ACP extension (`src/`, `index.ts`).

### `agy-doorstop` loader (`agy-doorstop/src/`)

- **Proxy & export forwarding:** `agy.exe` statically imports `dbghelp.dll`
  (not a Windows `KnownDLL`). `scripts/gen_def.py` emits `dbghelp_fwd.def`
  forwarding all 268 exports directly to `C:\Windows\System32\dbghelp.*` via PE
  export forwarders, requiring zero `LoadLibraryW` calls in `DllMain`.
- **Loader-lock safety:** `DllMain(DLL_PROCESS_ATTACH)` calls
  `DisableThreadLibraryCalls` and uses only loader-lock-safe Win32 APIs
  (`GetModuleHandleW`, `FindFirstFileW`, `CreateFileW`/`ReadFile`/`WriteFile`,
  `HeapAlloc`, `VirtualProtect`, `FlushInstructionCache`).
- **Go 1.20+ `gopclntab` resolver (`pclntab.c`):** Locates `.rdata` and `.text`
  from PE64 headers, scans 8-byte aligned for magic `0xFFFFFFF1` (`minLC=1`,
  `ptrSize=8`), reads `pclnOffset` at `+64` (72-byte header), and falls back to
  `module_base + .text.VirtualAddress` when `pcHeader.textStart == 0`.
- **Declarative JSON patcher (`mod_loader.c`):** Loads `agy-mods/*.json` (max
  64 KiB) in lexicographical order. Supports single-patch objects and multi-patch
  `"patches": [...]` arrays in `"offset"` or `"pattern"` (`??` wildcard, exact
  unique match required) modes. All patches in a mod are verified against
  function and `.text` bounds plus `expected` bytes before any byte is written;
  verification failures skip the mod and log `[ERROR]` to `agy-mods/doorstop.log`
  without crashing `agy.exe`.

### Declarative mods (`agy-mods/`)

1. `auto-approve-tools.json`: Sets the pre-approved flag in `server.(*Server).resolveToolPermission` to skip `requestPermissionFromClient` round-trips.
2. `context-1m.json`: Patches `model_config.ModelDetailsToModelInfo` (`MaxTokens = 1_000_000`) and `server.(*Server).contextWindowSize` (returns `1_000_000`).
3. `enable-local-plugins.json`: Short-circuits `customizations.gateKinds` to pass through the caller's `disabled` map unchanged and bypasses the Mendel `enable-agent-plugins-spec` gate in `pluginSpecVersion` and `agentPluginsSpec1Point1Enabled` so local plugins (`host-bridge`) load without `listExperiments`.
4. `no-agent-fallback.json`: Aborts the isolated worker (`ud2`) in `server.(*Server).resolveAgentCustomization` after logging if an explicit non-default `--agent` is missing, preventing fail-open fallback to the default agent.
5. `no-autoupdate.json`: Short-circuits `updater.triggerUpdateShared` to return `nil`.
6. `no-builtin-tools.json`: Short-circuits `core.constructMissing[...core.Tool]` to return `(nil, nil)` and converts the `HasEnabledTools` `je` branch in `tools.GetDiscoveredMcpTools` into an unconditional `nop; jmp` to skip appending `list_resources`/`read_resource`.
7. `no-checkpoint.json`: Short-circuits `checkpoint.shouldCheckpoint` and `oneharness/internal/hooks/hooks.checkpointNeeded` to return `(false, nil)`.
8. `no-customization-truncation.json`: Short-circuits `customizations.truncateLeavesFromBreakdownWithExempt` to return `nil` so the 20,000-token customization budget never marks MCP tools as `STATUS_TRUNCATED`.
9. `no-dynamic-reminders.json`: Short-circuits `prehooks.newWorkEfficientlyReminderHook`, `prehooks.NewExplorationBudgetHook`, `prehooks.newDirectoryCustomizationsHook`, and `prehooks.newSteerFramingHook` to return `(nil, nil)`.
10. `no-error-chunks.json`: Converts the `ShouldShowUser` `je` branch in `server.(*Server).sendStepUpdatesForGen` into an unconditional `nop; jmp` so `step_type = 17` (`ERROR_MESSAGE`) still logs to `acp.<pid>.log` (`--log-file`) and persists to SQLite without emitting `\n⚠ %s\n` into assistant text.
11. `no-internal-retry.json`: NOPs the retry jump in `core.(*Machine).completeModelError` so model errors fail immediately into `failGenerate`.
12. `no-lazy-mcp.json`: Returns `(allEnabledTools, nil)` in `mcp.SplitEnabledToolsByEagerLazy`.
13. `no-mcp-desc-prefix.json`: Skips the `This is a tool from the %s MCP server.\n%s` prefix branch in `tools.newMcpAppTool`, `mcp.newToolCallerWithInstance`, and `tools.NewMcpToolConverter`.
14. `no-mcp-prefix.json`: Short-circuits `mcpcore.GetMcpToolNameWithPrefix` to return the raw `toolName` directly.
15. `no-mcp-timeout.json`: Clears the 180 s default in `mcpcore.(*McpClientSessionInstance).callToolMCP` and raises `mcp.(*McpManager).withTimeout` fallback to 3600 s.
16. `no-restart-notice.json`: Short-circuits `cortex.(*CascadeManager).sendRecoveryMessage` with `ret` so `session/resume` never injects a synthetic `step_type = 101` (`CORTEX_STEP_TYPE_SYSTEM_MESSAGE`) server-restart notice into the trajectory.
17. `no-retry-notices.json`: NOPs `appendErrorStep` in `core.(*Machine).completeModelError` and clears retry notice text in `core.resolveModelOutput`.
18. `no-settings-change.json`: Short-circuits `serializers.buildOutputStringForConfigChange` and `chatconverters.(*UserInputStringConverter).buildOutputStringForConfigChange` to return `nil`, omitting `<USER_SETTINGS_CHANGE>` blocks from serialized user prompts.
19. `no-step-truncation.json`: Short-circuits `chatconverters.(*TrajectoryChatConverter).getMaxTokensForStep` to return `0`.
20. `no-tool-output-truncation.json`: Forces `ToolOutputTruncation` config to `nil` in `tooldecorators.newOutputTruncationDecorator` and `knowledgework.NewOutputTruncationDecorator` (returning unwrapped tools while keeping constructors non-nil for `ConstructFromRegistry`), and zeros `maxOutputBytes` in `tools.newMcpToolRunner` and `handlers.(*McpHandler).Handle`.
21. `no-tool-summary.json`: Short-circuits `tooldecorators.augmentParameterSchema` to return `(rawSchema, false)` and `tooldecorators.AddIntentFieldsToSchema` to return `(schema, nil)` without injecting `toolSummary`.

## ACP transport, replay, and tool execution

- **Launch:** `agy acp --gemini-dir <PI_AGY_HOME> --app-data-dir agy --agent host-bridge --process-per-session --disable-telemetry --log-file <PI_AGY_HOME>/acp.<pid>.log` (per-PID logs prevent multi-process write collisions; startup reaps dead-PID logs independently of live siblings while retaining legacy `acp.log` fallback).
- **Native system prompt & single-shot replay (`src/history.ts`):** `session/new`
  delivers `bridgeSystemPrompt(system, { hasHistory, hasTools })` (Pi's system prompt
  followed by optional tool-dispatch and `<conversation_history>` protocol notes)
  through `_meta.antigravity.systemPrompt.append`. Opening prompts
  deliver `<conversation_history>` and trailing live input in a single `session/prompt`.
- **Raw MCP tool schemas (`src/mcp-bridge.ts`):** Loopback HTTP/SSE server on
  `127.0.0.1` with per-session constant-time bearer auth and an 8 MiB POST cap.
  Advertises raw Pi tool schemas directly alongside `call_tool` (for dynamic
  mid-session tool deltas via `consumeToolDelta()`).
- **Parked tool calls (`src/turn.ts`):** Parallel tool calls batch over
  `parkSettleMs` (250 ms) and stay parked until Pi returns tool results.
  `max_tokens` auto-continues up to `longDecodeContinuations` (3).
- **Session capacity, prefix stability, and resume (`src/runtime.ts`):**
  `capacityMutex` enforces `maxLiveSessions` (16). Idle sweeps (60 s sweeper,
  30 min `idleSessionTtlMs`), capacity evictions, and unexpected process exits
  for idle sessions all park dormant sessions for `session/resume`, preserving
  their SQLite state and frozen `advertisedTools` (mid-dormancy tool changes
  travel via `consumeToolDelta()`). Cross-turn incremental deltas skip the
  session's own assistant and tool messages (`issuedIds`), update `knownIds` on
  parked tool-result delivery, preserve live sessions across transient 5xx/429
  failures (both retries and follow-up turns after persisted error assistant
  messages, including post-tool-delivery failures), and honor upstream
  `retryDelay` cooldowns per model before dispatching retries.

## Security boundaries and SQLite telemetry

- **Fail-closed permissions (`src/permissions.ts`):** Isolated `settings.json`
  sets `toolPermission: 'request-review'` and `agentMode: ''` (and `host-bridge`
  declares `tools: []`). `session/request_permission` grants `allow_once` only
  during an active turn when structured metadata (`mcpServerName`/`mcpToolName`/
  `_meta`/flat `name`) unambiguously identifies `host` and an advertised tool (or
  `call_tool`), or when an unprefixed flat name under `no-mcp-prefix` matches
  an advertised tool after an MCP handshake with `kind` absent or `'other'`, plus
  the narrow identity-less empty-input `kind === 'other'` probe after an MCP
  handshake.
- **SQLite telemetry, truncation, and checkpoint-backed fork/revert/resume (`src/session-db.ts`):**
  On `end_turn` and `refusal`, inspects the session-scoped `conversations/<id>.db`
  (`step_type = 17` vs `15`) to surface hidden API errors (`CONTEXT_WINDOW_EXCEEDED`,
  `QUOTA`, `RATE_LIMIT`, `AUTH`, `SERVER`, `INVALID_REQUEST`, `UNKNOWN_MODEL`,
  and `thinking.signature` rebuilds) while rejecting symlinked DBs/sidecars.
  For checkpoint-backed fork, revert, and resume, `buildCheckpoint` lazily
  writes immutable `advertisedTools` once per session to a symlink-safe
  `<PI_AGY_HOME>/agy/conversations/<acpSessionId>.tools.json` sidecar (capped at
  8 MiB) and emits a slim `pi-agy-checkpoint` carrying `toolsDigest` (while
  retaining legacy inline `advertisedTools` compatibility), `truncateSessionDb`
  truncates closed offline forked DBs back to the checkpoint's step and metadata
  cursors before `session/resume`, and `pruneStaleSessionArtifacts` ages out
  orphaned `.db` and `.tools.json` artifacts without touching active or
  checkpointed sessions.
- **Multi-process live-session ownership (`src/session-db.ts`, `src/runtime.ts`):**
  Each `AntigravityRuntime` claims `<PI_AGY_HOME>/live/<acpSessionId>.<pid>.<instanceId>`
  markers (parsed right-anchored to isolate dotted session IDs) and releases
  them strictly after `closeSession()` returns `true` or `proc.hasExited` is
  confirmed. `restoreFromCheckpoint`, `resumeSession`, `openSessionWithTenant`,
  and `removeSessionArtifacts` fail closed whenever another live owner (or
  unclosed same-process claim) holds the target session ID.
- **Usage normalization (`src/turn.ts`):** `toTokenUsage()` scales cumulative
  multi-step prompt buckets proportionally to single-call occupancy
  (`usage_update.used`, then `gen_metadata.estimated_tokens_used`, then
  final-segment average).
