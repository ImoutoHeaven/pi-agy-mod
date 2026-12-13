# Repository Guide

## Contextual Docs

- `README.md`: OOBE quickstart, included native mods, and `/agy-acp` commands.
- `docs/architecture.md`: `agy-doorstop` loader design, ACP/MCP transport, trust boundaries, and SQLite telemetry.
- `docs/development.md`: Source layout, local setup, and verification commands.
- `docs/reference.md`: Commands, environment variables, doorstop alignment, and compatibility limits.

## Local Verification

- `npm run check` (`tsc --noEmit`), `npm run test:doorstop` (C11 unit tests), and `npm test` (`node --test tests/*.test.mjs`) run offline against `tests/fake-agy.mjs` and ephemeral `127.0.0.1` sockets with no account quota usage.
- `npm run pin-agy` deploys `vendor/agy/` (read-only `agy.exe`, `dbghelp.dll`, and all 22 `agy-mods/*.json`) and runs live `--version` smoke verification.

## Intentional Non-Bugs

- `.npmrc` sets `package-lock=false` and `peerDependencies` remain `*` per Pi package conventions.
- Cold startup without `catalog.json` starts with an empty model catalog and launches no processes, sockets, or timers until first use or `/agy-acp refresh`.
- Model pricing entries default to `0` because Antigravity uses account quota rather than per-token API billing.
- `vendor/agy/agy.exe` is gitignored (~281 MB) and materialized locally via `npm run pin-agy`.
