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
19. `no-step-truncation.json`: Short-circuits `chatconverters.(*TrajectoryChatConverter).getMaxTokensForStep` to return `0` and converts the `jle` branch in `oneharness/internal/core/serializers/serializers.DefaultSerializer.stepToMessage` into an unconditional `nop; jmp` to bypass `TokenCounter.TruncateToLimit`.
20. `no-tool-output-truncation.json`: Forces `ToolOutputTruncation` config to `nil` in `tooldecorators.newOutputTruncationDecorator`, `tooldecorators.newOutputTruncationDecoratorV2026_10`, and `knowledgework.NewOutputTruncationDecorator` (returning unwrapped tools while keeping constructors non-nil for `ConstructFromRegistry`), and zeros `maxOutputBytes` in `tools.newMcpToolRunner` and `handlers.(*McpHandler).Handle`.
21. `no-tool-summary.json`: Short-circuits `tooldecorators.augmentParameterSchema` to return `(rawSchema, false)` and `tooldecorators.AddIntentFieldsToSchema` to return `(schema, nil)` without injecting `toolSummary`.
22. `no-tool-timestamp.json`: Forces `tooldecorators.newToolTimestampDecorator` onto its identity pass-through branch (`func1`) while keeping the constructor non-nil for `ConstructFromRegistry`, preventing `"Duration: <N>s\n"` prefixes on `>= 10s` tool results.

## ACP transport, replay, and tool execution

- **Launch:** `agy acp --gemini-dir <PI_AGY_HOME> --app-data-dir agy --agent host-bridge --process-per-session --disable-telemetry --log-file <PI_AGY_HOME>/acp.<pid>.log` (per-PID logs prevent multi-process write collisions; startup reaps dead-PID logs independently of live siblings while retaining legacy `acp.log` fallback).
- **Native system prompt & ordered multimodal projection (`src/history.ts`):**
  `session/new` sends `bridgeSystemPrompt` (marking `<conversation_history>`
  and historical tool records as non-executable) via
  `_meta.antigravity.systemPrompt.append`; leading system messages reject
  images. `matchPrefixAndProjectTail` aligns the Pi projection to a verified
  prefix snapshot, `pi-agy-checkpoint`, or `pi-agy-recovery-ref`. Pure
  `user`/`system` tails use `inputPrompt`; mixed tails and openings use
  `replayPrompt`, interleaving `<tool_call ... historical="true">`,
  `<tool_result ... historical="true">`, escaped attributes/boundary tags,
  and real ACP `image` blocks (failing explicitly if the target model lacks
  image support). Empty tails continue only after a complete tool-result group
  (`RETRY_TOOL_CONTINUATION_PROMPT` when covered, `EMPTY_INPUT_CONTINUATION`
  when replayed). `ephemeral` calls (`cacheRetention=none`,
  `disableContinuation`, or untracked/missing `sessionId`) skip checkpoint
  reuse/persistence and omit MCP servers when toolless.
- **Raw MCP tool schemas & ingress binding (`src/mcp-bridge.ts`, `src/runtime.ts`):**
  Loopback HTTP/SSE server on `127.0.0.1` with per-session constant-time bearer
  auth and an 8 MiB POST cap. Advertises raw Pi tool schemas directly alongside
  `call_tool` (for mid-session tool deltas via `consumeToolDelta()`). `tools/call`
  binds the current tenant, session, and active turn synchronously (`bindCall`)
  right after HTTP bearer authorization and before async body parsing, then
  re-validates that binding and SSE abort state before dispatching to
  `turn.invokeTool`; `initialize` and `tools/list` require no active turn.
- **Segment observation, pure settlement, and parked handoff (`src/stream-text.ts`, `src/turn.ts`, `src/pi-stream.ts`):**
  `SegmentTextObserver` classifies post-filter text at packet ingress
  (distinguishing substantive assistant output from whitespace and recognized
  `agy` system warning banners without a length cap), and `AcpTurn` preserves
  observed segment facts even when output guards suppress buffer emission.
  `settleSegment` resolves every prompt end path in priority order: local abort
  > unrecovered SQLite `17`/RPC/transport/timeout failure > active pending MCP
  batch (`tool_use`, publishing only still-live valid calls at final `toolUse`
  and stripping cancelled previews) > legal `max_tokens` continuation
  (`longDecodeContinuations`, 3) > `end_turn` substantive output or displayable
  `refusal` > remaining transient or permanent failures. `streamPi` delegates
  retries to Pi by mapping normalized `LlmError`/`finish.failure` states to
  stable Pi-compatible retry, context-overflow, and hard-quota messages without
  leaking raw RPC, stderr, or protobuf text. Parked parallel tool batches
  (`parkSettleMs`, 250 ms) are the only state suspended across Pi calls, bound to
  the originating session, branch leaf/compaction, model/effort, and pre-tool
  `PrefixSnapshot`; branch divergence, disconnect, or model/effort change
  isolates the parked handoff without re-executing tools (halting permanently
  with `unknown_tool_execution` if ACP disconnects before tool results reach
  the committed branch).
- **Prefix recovery, capacity, and session lifecycle (`src/runtime.ts`, `src/branch.ts`):**
  `capacityMutex` enforces `maxLiveSessions` (16) serially per Pi session
  across replacements and rollbacks. Idle sweeps (60 s sweeper, 30 min
  `idleSessionTtlMs`), capacity evictions, and idle worker exits park dormant
  sessions with their snapshot and frozen `advertisedTools`. Recovery picks the
  longest covered prefix then lowest open cost (live reuse > dormant resume >
  exclusive in-place truncation > fork + truncate + resume, with
  `pi-agy-recovery-ref` and verified post-tool snapshots fork-only under strict
  matching), falling back to `session/new` only when no candidate applies (never
  masking capacity, process, auth, timeout, or abort errors). Prefix coverage
  advances only on verified turn completion or SQLite confirmation of every
  delivered tool call and result; non-poisoned verified tool batches persist
  their `.tools.json` sidecar and protect their DB across abnormal exits and
  session resets until superseded. Clean `no_new_steps` failures without
  isolation keep live sessions reusable, while dirty suffixes roll back via
  `truncateSessionDb` or fork + truncate + resume. Timeouts, disconnects,
  unconfirmed cancels, steer-ack timeouts, and out-of-order updates isolate the
  ACP session and hold ownership claims until confirmed close or process exit.
  Explicit `stale_session` errors before output or side effects allow one
  transparent reopen; transient errors honor per-model `retryDelay` cooldowns.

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
- **Failure classification, SQLite telemetry, and trajectory proof (`src/session-db.ts`, `src/trajectory-proof.ts`, `src/branch.ts`, `index.ts`):**
  `classifyFailure` unifies SQLite `step_type = 17`, JSON-RPC, transport, and
  runtime errors into `FailureDisposition` and `FailureKind`. Single-snapshot
  DB reads (`readSessionTurnData`, rechecking once after `setImmediate` when
  evidence is missing or contradictory) inspect `conversations/<id>.db` while
  rejecting symlinks. On Pi branch changes and `agent_settled`, branch
  inspection tracks reachable `pi-agy-checkpoint` candidates (including
  metadata descendants and read-only fork parent lookup via
  `previousSessionFile`) without crossing messages, edits, or compactions. Clean
  settle publishes `pi-agy-checkpoint` v1 anchored to that turn's settled
  snapshot, storing `advertisedTools` once in a symlink-safe
  `<PI_AGY_HOME>/agy/conversations/<acpSessionId>.tools.json` sidecar (8 MiB
  cap) plus `projectionDigest` and `trajectoryDigest` (`src/trajectory-proof.ts`),
  and `verifyDurableTurnProof` verifies multi-turn legacy v1 checkpoints
  lacking `trajectoryDigest` across contiguous segments in one snapshot. When
  `agent_settled` writes no clean checkpoint after a strictly verified
  tool-result group (`endsWithCompleteToolGroup`), it appends one idempotent
  non-clean `pi-agy-recovery-ref` custom entry tied to the Pi session,
  compaction, and final `toolResult` anchor; on restart or reload, lookup
  validates it along the current ancestor path only (allowing post-anchor
  `context_edit` omissions, rejecting prefix edits, compactions, and sibling
  branches). `truncateSessionDb` verifies tables, cursors, metadata, and
  `trajectoryDigest` inside `BEGIN IMMEDIATE` and re-verifies after deleting
  suffix rows before `COMMIT`; artifact pruning protects reachable
  checkpoints, `pi-agy-recovery-ref` entries, and active verified tool DBs.
- **Multi-process live-session ownership (`src/session-db.ts`, `src/runtime.ts`):**
  Each `AntigravityRuntime` claims `<PI_AGY_HOME>/live/<acpSessionId>.<pid>.<instanceId>`
  markers before resume, source fork, or deletion. Each contender publishes its
  marker exclusively, then checks for other owners. A failed claim blocks the
  operation. A new session that cannot be claimed is closed immediately.
  Deletion and source forks release their claims on completion. Open and
  isolated sessions keep theirs until confirmed close or process exit.
- **Usage normalization (`src/turn.ts`):** `toTokenUsage()` scales cumulative
  multi-step prompt buckets proportionally to single-call occupancy
  (`usage_update.used`, then `gen_metadata.estimated_tokens_used`, then
  final-segment average).
