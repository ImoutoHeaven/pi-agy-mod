# Reference

See [README](../README.md) for quickstart setup and
[architecture](architecture.md) for internal invariants.

## Commands

| Command | Behavior |
| --- | --- |
| `/agy-acp` or `/agy-acp status` | Show runtime state, binary path, account details, live sessions, models, and last turn. |
| `/agy-acp quota [used\|remaining]` | Show account details, grouped quota bars, and reset countdowns; persists display mode to `<PI_AGY_HOME>/settings.json`. |
| `/agy-acp refresh` | Force a live model catalog refresh from `agy` and update `catalog.json`. |
| `/agy-acp reset` | Dispose the ACP runtime, clear sessions, status indicator, quota cache, and warning history. |

In TUI mode, `/agy-acp quota` and `/agy-acp refresh` show cancellable loaders
(Escape cancels).

## Configuration

| Variable | Purpose | Default |
| --- | --- | --- |
| `PI_AGY_COMMAND` | Absolute path to `agy.exe`. | `<repo>/vendor/agy/agy.exe` (Windows), then standard install paths and `PATH`. |
| `PI_AGY_HOME` | Isolated directory for `catalog.json`, `settings.json`, `acp.<pid>.log` logs, `live/` ownership markers, and `agy/` state (including `.tools.json` checkpoint sidecars). | `~/.cache/antigravity-acp` |
| `PI_AGY_QUOTA_DISPLAY` | Startup quota display mode (`used` or `remaining`). | Saved `settings.json`, then `used`. |
| `PI_AGY_DEBUG` | Set to `1` to emit runtime warnings on `stderr`. | Unset (silent). |
| `AGY_DOORSTOP_LOG` | Set to `1` to log `[OK]`/`[SKIP]` mod status to `agy-mods/doorstop.log` (errors always log). | Unset (errors only). |
| `AGY_DOORSTOP_DISABLE` | Set to `1` to bypass `agy-doorstop` patching at `agy.exe` standalone startup; preflight rejects `1` unconditionally. | Unset (enabled). |

## Doorstop alignment

Preflight enforces that `dbghelp.dll` and all 23 required `agy-mods/*.json` files
exist and are enabled alongside the resolved `agy` binary:

`auto-approve-tools.json`, `context-1m.json`, `enable-local-plugins.json`,
`no-agent-fallback.json`, `no-autoupdate.json`, `no-builtin-tools.json`,
`no-checkpoint.json`, `no-customization-truncation.json`,
`no-dynamic-reminders.json`, `no-error-chunks.json`, `no-lazy-mcp.json`,
`no-mcp-desc-prefix.json`, `no-mcp-prefix.json`, `no-mcp-timeout.json`,
`no-restart-notice.json`, `no-retry-notices.json`, `no-settings-change.json`,
`no-sonar-monitoring.json`, `no-step-truncation.json`,
`no-tool-output-truncation.json`, `no-tool-summary.json`,
`no-tool-timestamp.json`, `pre-stream-api-retry.json`.

If any file is missing or disabled, startup fails with instructions to run
`npm run pin-agy`.

## Models, context, and usage

- All models advertise a `1,000,000`-token context window (`CONTEXT_WINDOW_1M`),
  enforced natively by `context-1m.json`.
- `/model` exposes each model's offered reasoning efforts (`low`, `medium`,
  `high`, `xhigh`, `max`); requests clamp to the nearest offered level.
- Prompt token buckets (`input`, `cacheRead`, `cacheWrite`) normalize to
  single-call context occupancy so multi-step tool turns do not false-trigger
  Pi's overflow check, while `output` and `reasoning` stay cumulative across
  `max_tokens` continuations.
- Default model prices are `0`; Pi pricing overrides apply when configured.

## Retries

Pre-stream transient transport and API errors retry up to 2 times inside
`agy.exe` (`pre-stream-api-retry.json`) when the server returns no `retryDelay`.
Mid-stream drops, server-directed 429 cooldowns, and malformed or empty model
outputs (`no-retry-notices.json`) fail fast to the TypeScript bridge and Pi,
where `malformed_tool_call` is classified as `transient` and mapped to
`provider stopped with: malformed_response` for bounded outer retry.

## Compatibility limits

- Requires Node.js >= 22.19.0, Pi >= 1.9.1, and `agy` >= 1.5.29 (mods verified on `1.5.30` Windows x86_64).
- Sampling parameters, output limits, and forced `toolChoice` are not mapped to ACP.
- `agy usage` reads the global `agy` account (it does not accept `--gemini-dir`).
- `call_tool` is reserved by the Antigravity ACP bridge; Pi tools must choose another name.
