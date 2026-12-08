# Architecture

Implementation invariants, transport boundaries, and subsystem contracts for
contributors working on `pi-agy-acp`. For setup and verification, start with
[development](development.md).

## Request, history, and tool routing

### ACP spawn and RPC timeouts

The runtime launches `agy` with:

```text
agy acp --gemini-dir <PI_AGY_HOME> --app-data-dir agy --agent pi-bridge \
  --process-per-session --disable-telemetry --log-file <PI_AGY_HOME>/acp.log
```

Working directory is `<PI_AGY_HOME>/workspace`. ACP JSON-RPC timeouts:

| Method | Timeout |
| --- | --- |
| `initialize` | 120 s |
| `session/new` | 120 s |
| `session/resume` | 120 s |
| `session/set_config_option` | 60 s |
| `session/close` | 15 s |
| `session/prompt` | None (bounded by turn/abort lifecycle) |

### Opening prompt and replay budget

- `session/new` attaches only a static MCP routing preamble
  (`bridgeSystemPrompt()`). Live sessions register the local `pi` MCP server;
  discovery (`warmup`) sessions pass `mcpServers: []`.
- Pi's system prompt (`<system_instructions>`), supplemental tool schemas
  (`<harness_tool_instructions>`), and trailing live input are always emitted
  complete. `<pi_history>` fills the remaining bytes of the 160,000-byte replay
  budget (`REPLAY_BUDGET_BYTES`, kept under `agy`'s 192,000-byte single
  `USER_INPUT` limit) newest-first. When `<system_instructions>` +
  `<harness_tool_instructions>` + live input would starve non-empty history to
  `<= 1,024` bytes or exceed `PRELUDE_CHUNK_BYTES` (`184,000` bytes),
  `openingPrompts()` sends the instructions first as one or more prelude prompts
  (asking for `OK` with no bound turn, while still inspecting SQLite hidden
  errors and marking the conversation `needsRebuild` on abort/failure) so
  `<pi_history>` and the live input stay intact in the final prompt. On resumed
  turns (`session/resume`), oversized `<harness_tool_instructions>` combined
  with live input likewise split into prelude prompt(s) so resumed inputs stay
  under `agy`'s single-input cap.
- If the single newest history item is an oversized tool result and remaining
  budget exceeds 1,024 bytes, it is head-truncated on UTF-8 code-point
  boundaries. Historical images render as `[image]`; trailing user images and
  live tool-result images pass through as native image blocks.

### Tool schemas and dynamic deltas

- `tools/list` always includes `pi_await_result` and `pi_call_tool`.
- Tool schemas larger than `1,350` UTF-8 bytes (`MAX_EAGER_BRIDGE_TOOL_BYTES`,
  below `agy`'s ~1,500-byte lazy threshold) are compacted in up to two passes
  (shortening descriptions while preserving parameter names, types, `required`,
  and `enum`), with full schemas emitted in `<harness_tool_instructions>`.
- Subsequent turns compare 24-hex SHA-256 tool digests and emit
  `<harness_tool_update>` lines (restored, updated, added, disabled) prepended
  to the prompt or attached to deferred tool-result suffixes. Newly added or
  updated tools route through `pi_call_tool`.

### Parked tool calls, continuations, and relay

- Parallel tool calls batch over `parkSettleMs` (250 ms). Resuming a parked
  turn requires an intact history prefix plus matching model and clamped effort;
  otherwise the session rebuilds cleanly.
- If `session/prompt` settles while Pi is running tools, delivering tool results
  abandons the old turn, clears `reportedToolCalls`, and opens a continuation
  prompt without executing zombie queued calls.
- Long-running tools time out into relay mode after `relayAfterMs` (85 s),
  marking the call `waiting` and instructing the model to poll via
  `pi_await_result`:
  - While any relay is `waiting`, streamed text/thought chunks buffer up to
    65,536 chars (`MAX_RELAY_BUFFER_CHARS`).
  - If the model moves on to a new tool call or another awaited result,
    `waiting` relays become `unawaited`, buffered output flushes in order, and
    the next delivered tool result carries deferred suffixes plus a one-time
    `<harness_relay_update>` hint (`notified`).
  - Completing (`end_turn`/`max_tokens`) while `waiting` fails with
    `PROVIDER_ERROR`; completing with only `unawaited`/`notified` entries appends
    an unretrieved-result note and finishes normally.
  - `ToolCallEntry.delivery` (`idle` | `waiting` | `delivered`) inside
    `AcpTurn.calls` guards against concurrent or duplicate `pi_await_result`
    calls.
  - The MCP bridge passes a synchronous `commit(finalize)` callback into
    `handleCall` so `deliverCallResult()` mutates `ToolCallEntry.delivery`,
    relay state, and deferred suffixes only while the SSE stream is still
    writable and unaborted.
- `max_tokens` auto-continues up to `longDecodeContinuations` (3) when not
  relaying, resetting per-segment usage counters. Transient `agy` retry and
  output-limit notices (`src/turn.ts`) are buffered across chunk boundaries,
  suppressed without double-counting in `retryNotices` (stripping leading
  notices when real model text follows in the same chunk), while terminal
  `Retries remaining: 0` passes through.

## Model discovery and catalog caching

- Cold startup without `catalog.json` starts with an empty catalog and launches
  no processes, sockets, or timers. `catalog.json` is written atomically and
  stores models, per-model efforts, `supportsImage` (defaults optimistically to
  `['text', 'image']` until `promptCapabilities.image === false` is observed),
  `tier`, `contextWindows`, and the subprocess-free binary fingerprint
  (`${realpath}:${dev}:${ino}:${size}:${mtimeNs}`).
- Both `agy --version` (30 s timeout) and ACP `initialize` (`agentInfo.version`)
  enforce `MIN_AGY_VERSION` (`1.5.23`, which adds `agy usage`, standardizes
  `-32002` unknown-session errors across ACP methods, and updates combined
  reasoning+output retry guidance).
- Non-forced refreshes reuse `catalog.json` without spawning `agy` whenever
  cached models match the current binary fingerprint. Loading a cache with a
  mismatched fingerprint drops cached `contextWindows` while keeping models
  visible until re-probed without advancing the persisted fingerprint.
- `reconcileBinaryFingerprint()` runs during `warmup()` and `runPreflight()`:
  when the binary fingerprint changes and either no ACP process is alive or the
  front is idle and can restart, it invalidates `preflight` and
  `resumableSessions`, detaches any stale process, closes the bridge, removes
  stale session artifacts, and marks idle conversations `needsRebuild` before
  probing the new binary. If an ACP process is already alive and active turns or
  streams prevent a restart, invalidation is deferred so `status()` metadata and
  session working directories stay intact until the front can restart cleanly.
- Concurrent refreshes share a single discovery session; `/agy-acp refresh`
  (`force: true`) bypasses the cache. Standalone discovery tears down an
  ephemeral front process, bridge, and sweeper afterward unless a concurrent
  `stream()` adopted them. Provider re-registration is suppressed during refresh
  so refresh cannot cancel itself.

## Session and process lifecycle

- **Capacity, atomic `LiveSession` state, and ephemeral sessions:** Each
  conversation stores its live binding in an atomic `LiveSession` object
  (`sessionId`, `tenantKey`, `process`) so a conversation is either bound to one
  complete session or cleanly unbound (MCP bearer secrets and advertised tool
  snapshots live exclusively on `TenantBinding`). `capacityMutex` enforces
  `maxLiveSessions` (16), evicting the oldest idle conversation first and
  failing fast with `CAPACITY_EXCEEDED` (`RATE_LIMIT`) to avoid parent/subagent
  deadlocks. Requests without a `sessionId` use ephemeral `anon-*` keys torn
  down immediately after each idle step.
- **Idle sweeper and `session/resume`:** Runs every 60 s (`.unref()`) with a
  monotonic delta capped at 120 s per tick for sleep resilience. Idle
  conversations expire after `idleSessionTtlMs` (30 min): `sweep()` serializes
  eviction per conversation key under `mutex`, awaiting `session/close` before
  parking clean, named conversations into a bounded `resumableSessions` map
  (`maxLiveSessions * 2`, LRU-evicted with artifact cleanup) and removing the
  live conversation entry inside the lock so an incoming `stream()` cannot race
  `session/resume` against an in-flight `session/close`. Conversations marked
  `needsRebuild` or ephemeral `anon-*` sessions delete their artifacts
  immediately. Once no live sessions or in-flight streams remain and the front
  has been idle past `idleSessionTtlMs`, the sweeper stops the ACP process, MCP
  bridge, and itself (waiting for evicted sessions to close first). On an idle
  front restart (`prepareHome(..., { cleanArtifacts: false })`), retained DBs
  survive; `stream()` checks `resumableSessions` before computing a rebuild
  plan, and when the next turn arrives with an intact system prompt and history
  prefix, the runtime calls `session/resume` with a fresh MCP tenant, re-applies
  model/effort via `select()`, and sends only the delta input. Any
  `JsonRpcRemoteError` from `session/resume` (including `-32603` and `-32002`)
  or history divergence cleans the dormant DB and falls back to `session/new` +
  `replayPrompt()`. Unknown-session `-32002` errors from
  `session/set_config_option` or `session/prompt` mark the conversation
  `needsRebuild` so the next turn rebuilds cleanly. Explicit teardown
  (`resetConversations()`, `dispose()`, binary upgrade, LRU eviction) deletes
  dormant DBs immediately.
- **Pi lifecycle resets:** Compaction, tree navigation, and `session_start`
  (`new`, `resume`, `fork`) perform a light reset (closing conversation sessions
  and artifacts while keeping the ACP process, bridge, and caches).
  `session_shutdown` and `/agy-acp reset` dispose the full runtime.
- **Turn ownership and disposal (`src/turn.ts`):** Disposal is idempotent,
  drains in-flight startup/bridge binding, cancels waiters, and rolls back late
  session replies from obsolete processes or conversations. `AcpTurn` tracks
  liveness through a single `terminal` state (`completed` | `cancelled` |
  `failed`): `fail()` immediately ends liveness for `status().activeTurns`,
  permission grants, tool calls, `park()`, and `dropTurn()` without waiting for
  a consumer to drain the error, while normal completion calls `complete()` to
  release waiters without marking the turn cancelled. A turn owns cancellation
  through streaming and parked execution until drained, `agent_settled`
  (`settleConversation()`) runs, or the process exits (aborted/undrained turns
  wait up to 5 s for `promptSettled`); only a fully drained `tool-calls` handoff
  preserves parked calls. First interruption wins (`abandon` vs `fail`), and
  cancellation takes precedence over buffered output.
- **Subprocess hardening (`src/host.ts`, `src/preflight.ts`):**
  - Unix spawns `agy` in detached process groups (`-pid` `SIGTERM` → `SIGKILL`
    after 5 s for ACP or 1 s for helper commands); Windows terminates process
    trees via `taskkill /T /F /PID`. Helper commands wait up to 250 ms
    (`EXIT_DRAIN_MS`) after exit to avoid hangs from inherited stdio handles.
  - Subprocess environments strip `GEMINI_API_KEY`, `GOOGLE_API_KEY`,
    `GEMINI_HOME`, `ELECTRON_RUN_AS_NODE`, and `CHROME_CRASHPAD_PIPE_NAME`,
    force `AGY_CLI_DISABLE_AUTO_UPDATE=1` and `PYTHONUNBUFFERED=1`, and default
    `AGY_CLI_AUTO_COMPACT_OVERRIDE=100%` when unset (case-insensitively on
    Windows) so Pi owns compaction while preserving explicit user overrides.
  - Binary auto-discovery checks `~/.local/bin/agy` and `PATH` on Unix, and
    `%LOCALAPPDATA%\agy\bin\agy.exe`, `~/.local/bin/agy.exe`, then `PATH`
    (`.exe` prioritized ahead of `PATHEXT` wrappers) on Windows.
  - Captured stderr tails (capped at 64 KiB) redact Google OAuth URL queries,
    `Bearer` tokens, `ya29.*`, `AIza*`, and secret query parameters.

## Transport, MCP bridge, and permissions

### MCP HTTP/SSE bridge (`src/mcp-bridge.ts`)

- Owns the centralized MCP bridge constants (`MCP_SERVER_NAME`,
  `AGENT_TOOL_PREFIX`, `CALL_TOOL_NAME`, `AWAIT_TOOL_NAME`).
- Binds `127.0.0.1` on an ephemeral port with per-session bearer credentials
  checked in constant time (`timingSafeEqual`).
- Enforces Node HTTP parser deadlines of 10 s for headers and 30 s for
  whole-request reception (checked every 1 s); reception deadlines do not cap
  completed SSE tool streams. SSE streams emit `: keepalive` (and optional
  `notifications/progress`) every 15 s.
- Caps authenticated POST bodies at 8 MiB (`8,388,608` bytes) across both
  `Content-Length` and chunked streams, closing the connection on rejection.
- Status behavior: `400` invalid URL (or JSON-RPC `-32700` parse error), `401`
  missing/invalid tenant auth, `404` wrong path, `405` non-`POST`/`DELETE`,
  `413` oversized body, `202` notifications-only, `200` JSON or
  `text/event-stream`, `500` unexpected pre-header failure (or socket destroy if
  headers were already sent). `close()` immediately destroys all open responses
  and sockets without waiting on tool promises. Bridge listener errors route to
  `host.log.info` (discarded in the Pi extension to protect TUI rendering).

### JSON-RPC framing (`src/jsonrpc.ts`)

- Newline-delimited JSON-RPC 2.0 over UTF-8 stdio streams.
- Frames (or unterminated buffers) exceeding 16 MiB chars (`MAX_LINE_CHARS`)
  close the peer with `JsonRpcClosedError`, triggering child termination.
- Partial remainders are re-materialized via UTF-16LE buffer copy to detach V8
  `SlicedString` backing memory.
- Malformed/non-object lines are dropped via `onProtocolError` without closing
  the link; malformed `message.error` objects reject the pending request with
  `-32603`; unknown incoming agent requests return `-32601`.

### Fail-closed permission policy (`src/permissions.ts`)

- Isolated `<PI_AGY_HOME>/agy/settings.json` sets
  `toolPermission: 'request-review'` and `agentMode: ''`.
- `session/request_permission` is fail-closed: `cancelled` before `session/new`
  completes (or on owner/tenant mismatch), and `reject_once` whenever no active
  turn owns the session.
- Active-turn grants issue `allow_once` (never `allow_always`) only after
  verifying non-conflicting structured tool metadata (`mcpServerName` /
  `mcpToolName`, `_meta.*`, flat `name` — never `title` or `rawInput`) against
  `reportedToolCalls`, `serverName === 'pi'`, and an advertised tool name (or
  `pi_await_result`/`pi_call_tool`). A narrow exception allows an identity-less
  `kind === 'other'` probe with empty input only after an MCP handshake on that
  tenant.

## Session SQLite telemetry and usage

### Read-only SQLite inspection (`src/session-db.ts`)

- Uses `node:sqlite` (`DatabaseSync`, `readOnly: true`, `timeout: 50`).
- Validates `sessionId` (`[A-Za-z0-9._-]+`), verifies `realpath` containment
  within `<PI_AGY_HOME>/agy/conversations`, and rejects symlinks or non-regular
  files across `.db`, `.db-wal`, `.db-shm`, and `.db-journal`.
- Gates streaming reads with cached context window / positive `usage_update`
  checks and `(mtimeNs, size)` stamps across `.db`, `.db-wal`, and
  `.db-journal`. `gen_metadata.data` remains the authoritative per-model
  `max_context_tokens` source in `agy` 1.5.23 because `usage_update.size` still
  reports a fixed `1048576` rather than per-model limits. `gen_metadata` scans
  are bounded (`LIMIT 64`) and advance `metaFloorIdx` on mid-session model
  switches so prior context windows cannot bleed across models.
- On `end_turn` and `refusal`, inspects the newest terminal `steps` row
  (`step_type = 17`, cross-checked against `step_type = 15` model reachability)
  to surface hidden API errors while preserving pure safety refusals. This
  remains necessary in `agy` 1.5.23 because certain API errors (such as
  `INVALID_ARGUMENT (code 400)` on malformed images) still complete
  `session/prompt` with `stopReason: "end_turn"`:
  - Context-window overflow phrases (checked before `INVALID_ARGUMENT`) →
    `CONTEXT_WINDOW_EXCEEDED` so hidden `400` context overflows still trigger Pi
    compaction
  - `QUOTA_EXHAUSTED` / explicit quota exhaustion → `QUOTA` (extracts reset
    timestamp/delay)
  - Thinking signature validation errors (`thinking.signature: Field required`
    or `Invalid \`signature\` in \`thinking\` block`) → `PROVIDER_ERROR` and
    marks `HiddenTurnError.needsRebuild` for clean rebuild
  - `429` / `RESOURCE_EXHAUSTED` / `overloaded` / capacity / rate-limit errors
    (without explicit quota exhaustion) → `RATE_LIMIT` (shared regexes across
    both RPC `mapError()` and SQLite hidden errors)
  - `401` / `UNAUTHENTICATED` → `AUTH`; `403` / `PERMISSION_DENIED` → `SERVER`
    (preserving actionable detail instead of falling through to
    `EMPTY_RESPONSE`)
  - `400` / `INVALID_ARGUMENT` (including malformed-image rejections) →
    `INVALID_REQUEST`
  - `404` / `NOT_FOUND` → `SERVER` if the model was reached, else
    `UNKNOWN_MODEL`
- Scoped artifact cleanup removes `conversations/<id>.db*`, `brain/<id>`, and
  `annotations/<id>.pbtxt` without traversing symlinks.

### Usage and `totalTokens` priority

`toTokenUsage()` emits usage only when `session/prompt` includes a `usage`
object. Raw cumulative multi-call ACP usage is retained on
`RuntimeStatus.lastTurn.usage`, while the `AssistantMessage.usage` sent to Pi
normalizes prompt buckets to single-call occupancy so Pi's `isContextOverflow()`
(`input + cacheRead > contextWindow` on `stop` turns) does not false-positive on
tool-heavy or continued turns:

1. `totalTokens` resolves final-call context occupancy in priority order:
   1. Positive `usage_update.used` from the current continuation segment.
   2. Positive `estimated_tokens_used` from `gen_metadata` in the current segment.
   3. Final-segment average fallback:
      `round((input + cacheRead + cacheWrite) / max(1, segmentCalls)) + round(output)`.
2. Prompt buckets (`inputTokens`, `cacheReadTokens`, `cacheWriteTokens`) are
   taken from the final segment (falling back to accumulated usage when the
   final segment reports zero prompt tokens) and capped proportionally with
   largest-remainder allocation so their sum never exceeds the resolved
   single-call prompt budget (`totalTokens` for live/metadata occupancy, or the
   averaged `segPrompt` fallback). Single-call turns that already fit remain
   unscaled, and cache-hit ratios are preserved.
3. `outputTokens` and `reasoningTokens` remain cumulative across `max_tokens`
   continuations.

## Quota reader and Pi stream contracts

- **Quota reader (`src/quota.ts`) and model matching (`src/quota-match.ts`):**
  `src/quota.ts` runs `agy usage --output-format json` with closed `stdin`, a
  1 MiB `stdout` cap, a 45 s timeout, and early abort if `stderr` matches
  `Authentication required`. Uses a monotonic clock (`performance.now()`) for
  its 2-minute TTL, filters `disabled === true` buckets, and shares concurrent
  in-flight queries. `src/quota-match.ts` owns model-to-group quota matching
  (`quotaForModel`, explicit member lists, effort/thinking qualifiers, and
  fail-closed ambiguity rejection), leaving `src/format.ts` focused on TUI
  notice formatting.
- **Account email scan (`src/quota.ts`):** Checks `cli.log` plus the newest 10
  contained `log/cli-*.log` and `log/acp-server-*.log` files (newest-first,
  realpath-deduplicated), reading the tail 64 KiB first and falling back to the
  head 64 KiB when larger, cached for 10 s by path stat signatures.
- **Warning keys, UI freshness, and unified `RuntimeState` (`index.ts`):**
  Visual status clearing (`clearStatusDisplay`) is decoupled from invalidating
  pending async UI work (`invalidatePendingUi`), so intra-provider
  `model_select` retargets an in-flight settled check while discarding stale
  `session_start` or command updates. Low-quota warning keys include group,
  bucket ID, window label, reset time, and threshold (`20` or `5`). Runtime
  lifecycle is held in a single `RuntimeState` discriminated union
  (`active` | `resetting` | `disposed`): `streamSimple`, network
  `refreshModels`, `session_start`, and `/agy-acp status|quota|refresh` all wait
  on an in-flight `/agy-acp reset` via `waitForActiveRuntime(signal)` (abortable
  via TUI loader signal) and only treat the runtime as disposed when
  `state.kind === 'disposed'`, while `models()` reads only when
  `state.kind === 'active'`.
- **Pi stream hooks (`src/pi-stream.ts`):**
  - `onPayload` can replace the request (strictly validated; invalid shapes
    throw `INVALID_PAYLOAD`; `sessionId` and `signal` are always preserved;
    omitted `tools` inherits original while `tools: []` disables tools).
  - `onResponse` receives synthetic `{ status: 200, headers: {} }` once on the
    first stream chunk (skipped on startup failure or an immediate aborted
    finish), before `onProviderStreamEvent` and Pi event normalization.
  - `CONTEXT_WINDOW_EXCEEDED` and `QUOTA` errors receive
    `context_length_exceeded:` and `quota exceeded:` prefixes for Pi's
    compaction and retry heuristics; transport timeouts remain distinct.
  - `streamPi` drains the runtime generator in `finally` before emitting the
    terminal Pi event.
