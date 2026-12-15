# Architecture

Subsystem contracts, native doorstop design, and security boundaries for
`pi-agy-mod`.

## Two-sided alignment (`agy-doorstop` + TS runtime)

`pi-agy-mod` pairs a C11 Windows `dbghelp.dll` proxy loader (`agy-doorstop/`)
with a TypeScript ACP extension (`src/`, `index.ts`).

### `agy-doorstop` loader (`agy-doorstop/src/`)

- `agy.exe` statically imports `dbghelp.dll` (not a Windows `KnownDLL`).
  `scripts/gen_def.py` emits `dbghelp_fwd.def` forwarding all 268 exports
  directly to `C:\Windows\System32\dbghelp.*` via PE export forwarders, so
  `DllMain` makes no `LoadLibraryW` calls.
- `DllMain(DLL_PROCESS_ATTACH)` calls `DisableThreadLibraryCalls` and uses only
  loader-lock-safe Win32 APIs (`GetModuleHandleW`, `FindFirstFileW`,
  `CreateFileW`/`ReadFile`/`WriteFile`, `HeapAlloc`, `VirtualProtect`,
  `FlushInstructionCache`).
- `pclntab.c` locates `.rdata` and `.text` from PE64 headers, scans 8-byte
  aligned for Go 1.20+ `gopclntab` magic `0xFFFFFFF1` (`minLC=1`, `ptrSize=8`),
  reads `pclnOffset` at `+64` (72-byte header), and falls back to
  `module_base + .text.VirtualAddress` when `pcHeader.textStart == 0`.
- `mod_loader.c` loads `agy-mods/*.json` (max 64 KiB) in lexicographical order,
  supporting single-patch objects and multi-patch `"patches": [...]` arrays in
  `"offset"` or `"pattern"` (`??` wildcard, exact unique match required) modes.
  All patches in a mod are verified against function bounds, `.text` bounds, and
  `expected` bytes before any byte is written; verification failures skip the
  mod and log `[ERROR]` to `agy-mods/doorstop.log` without crashing `agy.exe`.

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
11. `no-lazy-mcp.json`: Returns `(allEnabledTools, nil)` in `mcp.SplitEnabledToolsByEagerLazy`.
12. `no-mcp-desc-prefix.json`: Skips the `This is a tool from the %s MCP server.\n%s` prefix branch in `tools.newMcpAppTool`, `mcp.newToolCallerWithInstance`, and `tools.NewMcpToolConverter`.
13. `no-mcp-prefix.json`: Short-circuits `mcpcore.GetMcpToolNameWithPrefix` to return the raw `toolName` directly.
14. `no-mcp-timeout.json`: Clears the 180 s default in `mcpcore.(*McpClientSessionInstance).callToolMCP` and raises `mcp.(*McpManager).withTimeout` fallback to 3600 s.
15. `no-restart-notice.json`: Short-circuits `cortex.(*CascadeManager).sendRecoveryMessage` with `ret` so `session/resume` never injects a synthetic `step_type = 101` (`CORTEX_STEP_TYPE_SYSTEM_MESSAGE`) server-restart notice into the trajectory.
16. `no-retry-notices.json`: NOPs `appendErrorStep` in `core.(*Machine).completeModelError` and sets `maxOutputRetries = 0` (`xor ecx, ecx`) at `core.(*Machine).finishModelOutput` so malformed or empty output stops immediately without silent retry loops or model-visible error steps.
17. `no-settings-change.json`: Short-circuits `serializers.buildOutputStringForConfigChange` and `chatconverters.(*UserInputStringConverter).buildOutputStringForConfigChange` to return `nil`, omitting `<USER_SETTINGS_CHANGE>` blocks from serialized user prompts.
18. `no-sonar-monitoring.json`: Short-circuits the three `agent_monitoring/jetski` evaluator entry points (`(*PreToolEvaluator).EvaluateToolCall`, `(*PostToolEvaluator).EvaluateToolResult`, `(*PostInvocationEvaluator).EvaluateFinalResponse`) to a zeroed-register `ret`, so every Sonar pre-tool/post-tool/post-invocation evaluation returns "no decision" and no monitor (heuristic tool-safety or cloud LLM) ever runs.
19. `no-step-truncation.json`: Short-circuits `chatconverters.(*TrajectoryChatConverter).getMaxTokensForStep` to return `0` and converts the `jle` branch in `oneharness/internal/core/serializers/serializers.DefaultSerializer.stepToMessage` into an unconditional `nop; jmp` to bypass `TokenCounter.TruncateToLimit`.
20. `no-tool-output-truncation.json`: Forces `ToolOutputTruncation` config to `nil` in `tooldecorators.newOutputTruncationDecorator`, `tooldecorators.newOutputTruncationDecoratorV2026_10`, and `knowledgework.NewOutputTruncationDecorator` (returning unwrapped tools while keeping constructors non-nil for `ConstructFromRegistry`), and zeros `maxOutputBytes` in `tools.newMcpToolRunner` and `handlers.(*McpHandler).Handle`.
21. `no-tool-summary.json`: Short-circuits `tooldecorators.augmentParameterSchema` to return `(rawSchema, false)` and `tooldecorators.AddIntentFieldsToSchema` to return `(schema, nil)` without injecting `toolSummary`.
22. `no-tool-timestamp.json`: Forces `tooldecorators.newToolTimestampDecorator` onto its identity pass-through branch (`func1`) while keeping the constructor non-nil for `ConstructFromRegistry`, preventing `"Duration: <N>s\n"` prefixes on `>= 10s` tool results.
23. `pre-stream-api-retry.json`: Bounds internal API retries in `core.(*Machine).completeModelError` to pre-stream failures (`[r9] == 0`), zero server `retryDelay` (`[rsp+0x70] <= 0`), and at most 2 native retries (`r13 < 2`), failing fast on mid-stream drops and server-directed 429 cooldowns.

## ACP transport, replay, and tool execution

### Launch and logging

Workers launch with
`agy acp --gemini-dir <PI_AGY_HOME> --app-data-dir agy --agent host-bridge --process-per-session --disable-telemetry --log-file <PI_AGY_HOME>/acp.<pid>.log`.
Per-PID logs avoid multi-process write collisions; startup reaps dead-PID logs
independently of live siblings while retaining legacy `acp.log` fallback.

### Native system prompt, outbound wire matching, and prose transcript (`src/history.ts`)

`session/new` sends `bridgeSystemPrompt` (marking `<conversation_history>` and
prior action records as completed non-executable records) via
`_meta.antigravity.systemPrompt.append`; leading system messages reject images.
Outbound post-transform (`context` and `context_with_system`) wire requests
match against a verified `PrefixSnapshot`, v2 `pi-agy-checkpoint`, or v2
`pi-agy-recovery-ref` using `wireMessageKey` (which ignores `message.id` and
coalesces adjacent text blocks across omitted `reasoning` for own-provider
assistant messages), `wireAnswerKey`, `matchWirePrefix`, and
`matchPrefixAndProjectTail`.

Pure `user` and `system` tails use `inputPrompt`; mixed tails and openings use
`replayPrompt`. Inside `<conversation_history>`, historical tool calls and
outcomes render as plain prose records (`[Prior action #N: ...]`,
`[Outcome of prior action #N (...):]`, `[End of outcome #N]`) with prose-marker
and case-insensitive boundary-tag escaping in `renderTranscript` (including
`<harness_tool_update>` across `<conversation_history>` replays and
`<system_update>` notices), omitting XML `<tool_call>` tags and JSON argument
blobs, interleaved with `<user>`, `<assistant>`, `<system_update>`, and real
ACP `image` blocks (failing explicitly if the target model lacks image
support). When replaying a mixed tail after a covered prefix whose checkpoint
has `hasHistory: false`, `projectMatchedTail` prepends a framing line marking
`<conversation_history>` as a verbatim non-compaction transcript of turns after
the resumed session cursor. Empty tails continue only after a complete
tool-result group (`RETRY_TOOL_CONTINUATION_PROMPT` when covered,
`EMPTY_INPUT_CONTINUATION` when replayed). Ephemeral calls
(`cacheRetention=none`, `disableContinuation`, or an untracked or missing
`sessionId`) skip checkpoint reuse and persistence and omit MCP servers when
toolless.

### Native eager MCP, tool deltas, and ingress binding (`src/mcp-bridge.ts`, `src/runtime.ts`)

The bridge runs a loopback HTTP/SSE server on `127.0.0.1` with per-session
constant-time bearer auth and an 8 MiB POST cap. When exposing MCP on
`session/new`, `session/resume`, and `session/fork`, the runtime sends
`_meta.antigravity.eagerMcpServers: ['host']` alongside
`mcpServers[0]._meta.antigravity.forceAllToolsEager: true` (paired with
`no-lazy-mcp.json` as binary fallback) so every Pi tool schema is exposed
eagerly alongside `call_tool`.

Each session hashes `advertisedToolDigests` (full `BridgeTool`) and
`advertisedToolSchemaDigests` (`inputSchema` only) from `advertisedTools` on
open. `consumeToolDelta()` keeps direct tool invocation when only `description`
changes, routing via `call_tool` only on `inputSchema` drift or newly added
tools. `tools/call` binds the request via `bindCall` and dispatches through
`invokeBoundCall` (see the `McpBridge` trust boundary below); `initialize` and
`tools/list` require no active turn.

### Segment settlement, layered retries, and parked handoff (`src/stream-text.ts`, `src/turn.ts`, `src/failure-classify.ts`, `src/pi-stream.ts`)

`SegmentTextObserver` classifies post-filter text at packet ingress (separating
substantive assistant output from whitespace and recognized `agy` system
warning banners without a length cap), and `AcpTurn` keeps observed segment
facts even when output guards suppress buffer emission. `settleSegment`
resolves prompt completion in priority order: local abort, unrecovered SQLite
`17`/RPC/transport/timeout failure, active pending MCP batch (`tool_use`,
publishing only still-live valid calls at final `toolUse` and stripping
cancelled previews), legal `max_tokens` continuation (`longDecodeContinuations`,
3), `end_turn` substantive output or displayable `refusal`, then remaining
transient or permanent failures.

`pre-stream-api-retry.json` absorbs pre-stream transient transport and API
errors inside `agy.exe` (bounded to 2 native retries with zero SQLite or
stream pollution). Mid-stream drops, server-directed 429 cooldowns
(`retryDelay > 0`), and malformed or empty output stops
(`no-retry-notices.json`) fail fast to the TypeScript bridge and Pi.
`classifyFailure` classifies `malformed_tool_call` as `transient`, and
`streamPi` maps normalized `LlmError` and `finish.failure` states to stable
Pi-compatible retry, context-overflow, and hard-quota messages (including
`provider stopped with: malformed_response` for `malformed_tool_call` so Pi
runs bounded outer retry) without leaking raw RPC, stderr, or protobuf text.

Parked parallel tool batches (`parkSettleMs`, 250 ms) are the only state
suspended across Pi calls, bound to the originating session, branch leaf and
compaction, model and effort, and pre-tool `PrefixSnapshot`. Branch divergence,
disconnect, or model/effort change isolates the parked handoff without
re-executing tools, halting permanently with `unknown_tool_execution` if ACP
disconnects before tool results reach the committed branch. When tools change
during a non-steered parked batch, `attachToolDeltaToParkedResults` embeds
`<harness_tool_update>` into one eligible non-image, non-error `CallToolResult`
(`wireResultTexts`) and advances post-delta `knownTools`, verified via SQLite
`verifyToolBatchWindow` and `verifyControlledTurnEvidence` (gated on
`ParkedDelivery.delivered === true`); mid-turn `session/prompt` steering runs only
when trailing user or system input is present or every parked result contains an
image or `isError === true`.

### Prefix recovery, session metadata updates, and lifecycle (`src/runtime.ts`, `src/runtime-planning.ts`, `src/branch.ts`)

`capacityMutex` enforces `maxLiveSessions` (16) serially per Pi session across
replacements and rollbacks. Idle sweeps (60 s sweeper, 30 min
`idleSessionTtlMs`), capacity evictions, and idle worker exits park dormant
sessions with their `PrefixSnapshot` and frozen `advertisedTools`. Recovery
(`collectAndSortRecoveryCandidates`) selects the longest covered outbound wire
prefix and then the lowest open cost: live reuse, dormant resume, exclusive
in-place truncation, then fork + truncate + resume (with `pi-agy-recovery-ref`
and verified post-tool snapshots fork-only under strict matching), falling back
to `session/new` only when no candidate applies while never masking capacity,
process, auth, timeout, or abort errors.

Prefix coverage advances only on verified turn completion or SQLite
confirmation of every delivered tool call and result. Clean pre-settle state
stays in memory on `lastCleanSnapshot` until `agent_settled` confirms a
published v2 checkpoint; non-poisoned verified tool batches persist their
`.tools.json` sidecar and protect their DB across abnormal exits and session
resets until superseded. Clean `no_new_steps` failures without isolation keep
live sessions reusable, while dirty suffixes roll back via `truncateSessionDb`
or fork + truncate + resume.

Session-scoped ACP metadata updates (`config_option_update`,
`available_commands_update`, `usage_update`, `session_info_update`,
`current_mode_update`) are accepted outside active turns without isolating the
session (`config_option_update` still updates session config options and the
model catalog). Turn-scoped stream updates outside an active turn isolate the
ACP session, as do timeouts, disconnects, unconfirmed cancels, and steer-ack
timeouts, holding ownership claims until confirmed close or process exit.
Pre-dispatch isolation during model/effort selection or cursor drift triggers a
clean replan (`startSegmentWithPrecheck`) while preserving `AbortSignal`,
epoch/reset sequence, and runtime disposal precedence. Explicit `stale_session`
errors before output or side effects allow one transparent reopen; transient
errors honor per-model `retryDelay` cooldowns.

## Security boundaries and SQLite telemetry

### Doorstop-only execution and `McpBridge` trust boundary (`src/preflight.ts`, `src/runtime.ts`, `src/mcp-bridge.ts`)

Tool execution relies unconditionally on `agy-doorstop` native isolation plus
loopback `McpBridge` authorization:

- **Native isolation**: `auto-approve-tools.json` bypasses
  `requestPermissionFromClient` round-trips, `no-builtin-tools.json` strips
  built-in and MCP resource tools, `no-agent-fallback.json` aborts (`ud2`) if
  `host-bridge` is missing, and `host-bridge` declares `tools: []` while
  isolated `settings.json` sets `toolPermission: 'request-review'` and
  `agentMode: ''`.
- **Preflight re-verification**: `runPreflight` re-runs `assertDoorstopAligned`
  across worker launches and ACP respawns, rejecting `AGY_DOORSTOP_DISABLE=1`,
  missing `dbghelp.dll`, or disabled required mods.
- **`McpBridge` ingress binding**: `tools/call` verifies per-session
  constant-time bearer tokens, binds tenant, session, and active turn
  synchronously in `bindCall` before async body parsing, and re-validates
  binding, `acpSessionId` (when supplied as a string), `conv.toolNames`, and SSE
  abort state in `invokeBoundCall` before dispatching to `turn.invokeTool`.
- **ACP `onPermission` lifecycle**: The minimal `onPermission` listener checks
  that the runtime is active and the request matches the active tenant and live
  `sessionId`, selecting `allow_once` during an active turn or `reject_once`
  when inactive via `pickPermission` (falling back to `cancelled` when options
  are missing or malformed); mismatched, disposed, toolless ephemeral sessions,
  and `warmup` return `cancelled`.

### Branch topology, v2 checkpoints, and SQLite proof (`src/branch.ts`, `src/runtime-checkpoint.ts`, `src/session-db.ts`, `src/session-proof.ts`, `src/trajectory-proof.ts`, `index.ts`)

`classifyFailure` unifies SQLite `step_type = 17`, JSON-RPC, transport, and
runtime errors into `FailureDisposition` and `FailureKind`. Single-snapshot DB
reads (`readSessionTurnData`, rechecking once after `setImmediate` when
evidence is missing or contradictory) inspect `conversations/<id>.db` while
rejecting symlinks.

`src/branch.ts` inspects Pi branch topology structurally
(`inspectCommittedBranch`, `projectFullBranch`, tool-call pairing, per-index
`minEditedAtIdx` rewrite bounds, `CleanAnchorEvidence`, and
`ToolAnchorEvidence`) without hashing raw JSONL message text, and validates v2
`pi-agy-checkpoint` and `pi-agy-recovery-ref` entries (including metadata
descendants and read-only fork parent lookup via `previousSessionFile`) without
crossing messages, edits, or compactions. Outbound wire identity lives in
`src/history.ts`, `src/runtime-checkpoint.ts`, and `src/runtime-planning.ts`.

Clean settle publishes a v2 `pi-agy-checkpoint` anchored to the settled turn's
`lastCleanSnapshot`, recording `wirePrefixKeys`, `systemHash`, `toolsDigest`,
`knownTools`, `trajectoryDigest`, `anchorEntryId`, `hasHistory`, cursors, and
optional `model`/`effort`, while storing `advertisedTools` solely in the
symlink-safe `<PI_AGY_HOME>/agy/conversations/<acpSessionId>.tools.json`
sidecar (8 MiB cap). When `agent_settled` writes no clean checkpoint after a
verified tool-result group (`ToolAnchorEvidence`), it appends one idempotent
non-clean v2 `pi-agy-recovery-ref` custom entry bound to the Pi session,
compaction, final `toolResult` anchor, `batchToolCallIds`, `wirePrefixKeys`,
`systemHash`, `toolsDigest`, `knownTools`, and `trajectoryDigest`; on restart
or reload, lookup validates recovery refs along the current ancestor path only
(allowing post-anchor `context_edit` omissions via `minEditedAtIdx` while
rejecting prefix edits, compactions, and sibling branches).

`src/session-proof.ts` verifies completed controlled RPC turns via
`verifyControlledTurnEvidence` (covering mixed text/image inputs, multi-segment
tool windows, and `max_tokens` continuations) and delivered tool batches via
`verifyToolBatchWindow`, paired with SHA-256 `trajectoryDigest` proofs
(`src/trajectory-proof.ts`). `truncateSessionDb` verifies tables, cursors,
metadata, and `trajectoryDigest` inside `BEGIN IMMEDIATE` and re-verifies after
deleting suffix rows before `COMMIT`. Artifact pruning protects reachable
checkpoints, `pi-agy-recovery-ref` entries, active `lastCleanSnapshot`
sessions, and active verified tool DBs.

### Multi-process live-session ownership (`src/session-db.ts`, `src/runtime.ts`)

Each `AntigravityRuntime` claims
`<PI_AGY_HOME>/live/<acpSessionId>.<pid>.<instanceId>` markers before resume,
source fork, or deletion. Each contender publishes its marker exclusively, then
checks for other owners. A failed claim blocks the operation. A new session
that cannot be claimed is closed immediately. Deletion and source forks release
their claims on completion. Open and isolated sessions keep theirs until
confirmed close or process exit.

### Usage normalization (`src/turn.ts`)

`toTokenUsage()` scales cumulative multi-step prompt buckets proportionally to
single-call occupancy (`usage_update.used`, then
`gen_metadata.estimated_tokens_used`, then final-segment average).
