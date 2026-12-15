# pi-agy-mod

Google Antigravity ACP provider extension for Pi Coding Agent, paired with a
declarative `agy-doorstop` (`dbghelp.dll`) runtime patcher on Windows x86_64.

Pi owns context compaction, full MCP tool schemas, long-running tool execution,
and 1M context windows while running an unmodified, read-only pinned `agy.exe`.

## Prerequisites

- Windows x86_64 (for `agy-doorstop` native patches; TypeScript runtime is cross-platform).
- Node.js >= 22.19.0 and Pi (`@earendil-works/pi-coding-agent`) >= 1.9.1.
- MinGW-w64 (`x86_64-w64-mingw32-gcc`) and Python 3 (required on first `npm run pin-agy` to build `dbghelp.dll`).
- Official `agy` CLI (`>= 1.5.29`, mods verified on `1.5.30`), signed in once with `agy` (or `agy acp --login`).

## Quickstart (OOBE)

```sh
npm install
npm run pin-agy
pi -e ./index.ts
```

`npm run pin-agy` checks that your installed `agy.exe` meets `>= 1.5.29`,
stages `agy.exe` (read-only), `dbghelp.dll`, and all 23 `agy-mods/*.json`
files in a private sibling directory to verify every patch with
`AGY_DOORSTOP_LOG=1 <staged>/agy.exe --version` before replacing `vendor/agy/`,
and rolls back managed files on install failure (preserving remaining backups
under the reported `.backup` path if rollback itself fails).

When `PI_AGY_COMMAND` is unset on Windows, the extension resolves
`vendor/agy/agy.exe` automatically.

## Included native mods (`agy-mods/`)

| Mod | Effect |
| --- | --- |
| `auto-approve-tools.json` | Auto-approves tool permissions in `server.(*Server).resolveToolPermission`, skipping `request_permission` round-trips while `host-bridge` disables all built-in tools. |
| `context-1m.json` | Sets all models to a 1,000,000-token context window in `agy`. |
| `enable-local-plugins.json` | Unlocks local customization/plugin discovery in `customizations.gateKinds`, `pluginSpecVersion`, and `agentPluginsSpec1Point1Enabled` so `host-bridge` loads even when `listExperiments` fails. |
| `no-agent-fallback.json` | Fails closed (`ud2`) in `server.(*Server).resolveAgentCustomization` after logging if an explicit non-default `--agent` is not found, preventing silent fallback to the default agent. |
| `no-autoupdate.json` | Disables background self-updates in `updater.triggerUpdateShared`. |
| `no-builtin-tools.json` | Blocks force-injected fundamental built-in tools (`manage_task`) and auto-appended MCP resource tools (`list_resources`, `read_resource`) so only Pi harness tools are exposed. |
| `no-checkpoint.json` | Disables internal checkpointing/compaction in `checkpoint.shouldCheckpoint`. |
| `no-customization-truncation.json` | Disables the 20,000-token customization/MCP-tool truncation budget in `customizations.truncateLeavesFromBreakdownWithExempt` so large tool schemas are never silently dropped (`STATUS_TRUNCATED`). |
| `no-dynamic-reminders.json` | Disables mid-turn dynamic reminder/context prehooks (`work_efficiently_reminder`, `exploration_budget_v2`, `directory_customizations`, `steer_framing`) that inject `<SYSTEM_MESSAGE>` steps. |
| `no-error-chunks.json` | Suppresses `⚠ ...` `agent_message_chunk` emission for `ERROR_MESSAGE` steps in `server.(*Server).sendStepUpdatesForGen` while keeping SQLite `step_type = 17` and `acp.log` error logging intact. |
| `no-lazy-mcp.json` | Exposes all enabled MCP tools eagerly without 1.5 KB lazy truncation. |
| `no-mcp-desc-prefix.json` | Skips the `This is a tool from the <server> MCP server.` description prefix in MCP tool constructors. |
| `no-mcp-prefix.json` | Returns raw MCP tool names in `mcpcore.GetMcpToolNameWithPrefix` without `mcp_host_` prefixing. |
| `no-mcp-timeout.json` | Removes the 180 s MCP tool call deadline and raises manager fallback to 3600 s. |
| `no-restart-notice.json` | Suppresses the synthetic `[Notice] All your subagents and background tasks have been stopped due to server restart...` (`step_type = 101`) step injected on `session/resume`. |
| `no-retry-notices.json` | NOPs `appendErrorStep` in `core.(*Machine).completeModelError` and sets `maxOutputRetries = 0` in `core.(*Machine).finishModelOutput` so malformed or empty output stops immediately without silent retry loops or model-visible error steps. |
| `no-settings-change.json` | Short-circuits `buildOutputStringForConfigChange` in `serializers` and `chatconverters` so `<USER_SETTINGS_CHANGE>` notices are not injected into user prompts. |
| `no-sonar-monitoring.json` | Short-circuits the three `agent_monitoring` evaluator entry points (`jetski.(*PreToolEvaluator).EvaluateToolCall`, `(*PostToolEvaluator).EvaluateToolResult`, `(*PostInvocationEvaluator).EvaluateFinalResponse`) so Sonar monitor config never blocks tool calls or runs cloud LLM monitors. |
| `no-step-truncation.json` | Disables per-step string truncation in both legacy `TrajectoryChatConverter` and `oneharness` `DefaultSerializer.stepToMessage`. |
| `no-tool-output-truncation.json` | Disables `outputTruncationTool` decorator wrapping and MCP `maxOutputBytes` file-offload truncation so tool results pass through intact without `.system_generated/.../output.txt` notices. |
| `no-tool-summary.json` | Short-circuits `tooldecorators.augmentParameterSchema` and `tooldecorators.AddIntentFieldsToSchema` so `toolSummary` is not injected into tool schemas. |
| `no-tool-timestamp.json` | Disables `toolTimestampTool` decorator wrapping so tools running `>= 10s` return results without `"Duration: <N>s\n"` prefixes. |
| `pre-stream-api-retry.json` | Bounds internal API retries in `core.(*Machine).completeModelError` to pre-stream failures with zero server `retryDelay` and at most 2 native retries, failing fast on mid-stream drops and server-directed 429 cooldowns. |

Preflight verifies that `dbghelp.dll` and all 23 mods are enabled alongside the
resolved `agy` binary. Set `AGY_DOORSTOP_DISABLE=1` to bypass patching only when
running `agy.exe` standalone.

## Commands

| Command | Purpose |
| --- | --- |
| `/agy-acp` or `/agy-acp status` | Show runtime state, account details, models, sessions, and last turn. |
| `/agy-acp quota [used\|remaining]` | Show account details, grouped quota bars, and reset countdowns. |
| `/agy-acp refresh` | Force a live model catalog refresh from `agy`. |
| `/agy-acp reset` | Dispose the ACP runtime, clear sessions, quota cache, and warning history. |

## Documentation

- [Reference](docs/reference.md): commands, quota UI, environment variables, and limits.
- [Development](docs/development.md): source layout, building `agy-doorstop`, and verification.
- [Architecture](docs/architecture.md): doorstop loader design, ACP/MCP transport, trust boundaries, and SQLite telemetry.
- [Attribution](NOTICE) and [MIT license](LICENSE).
