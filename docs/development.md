# Development

See [README](../README.md) for quickstart setup, [reference](reference.md) for
user-facing behavior and settings, and [architecture](architecture.md) for
protocol and doorstop invariants.

## Local setup

```sh
npm install
npm run build:doorstop
npm run pin-agy
pi -e ./index.ts
```

## Source layout

| Path | Responsibility |
| --- | --- |
| `index.ts` | Pi provider registration (`antigravity-acp`), `/agy-acp` commands, TUI loaders/warnings, branch inspection/checkpoint persistence, and lifecycle hooks. |
| `src/runtime.ts`, `src/turn.ts`, `src/stream-text.ts`, `src/history.ts`, `src/permissions.ts` | ACP session orchestration, verified prefix recovery, parked tool-call handoff & pure segment settlement (`settleSegment`), stream sanitization & text/banner classification (`SegmentTextObserver`), ordered multimodal prefix matching/projection (`matchPrefixAndProjectTail`, `replayPrompt`), token-usage normalization, and fail-closed permission checks. |
| `src/branch.ts` | Pi committed branch inspection (`inspectCommittedBranch`), anchor evidence validation, metadata-descendant and trusted fork-parent checkpoint discovery, and rewrite/compaction detection. |
| `src/acp-process.ts`, `src/jsonrpc.ts`, `src/mcp-bridge.ts` | ACP stdio transport (`session/new`, `session/resume`, `session/fork`, `session/close`, listener detachment), NDJSON JSON-RPC peer, loopback MCP HTTP/SSE bridge with ingress call binding (`bindCall`), and dynamic tool deltas (`call_tool`). |
| `src/preflight.ts`, `src/host.ts`, `src/session-db.ts`, `src/trajectory-proof.ts` | OOBE `vendor/agy/` discovery, 21-mod doorstop alignment check, subprocess hardening, unified failure classification (`classifyFailure`), single-snapshot SQLite telemetry (`readSessionTurnData`), `agy 1.5.29` protobuf trajectory decoding & SHA-256 proof verification, atomic DB truncation (`truncateSessionDb`), live ownership claims, and stale artifact pruning. |
| `src/config.ts`, `src/catalog.ts`, `src/quota.ts`, `src/quota-match.ts`, `src/format.ts`, `src/pi-stream.ts`, `src/protocol.ts`, `src/util.ts`, `src/version.ts` | Configuration (`CONTEXT_WINDOW_1M`), model catalog cache, `agy usage` quota reader, formatting, Pi stream adaptation & error/tool-call publication (`streamPi`), and protocol/utility helpers. |
| `agy-doorstop/` | C11 (MinGW x86_64) `dbghelp.dll` proxy loader, Go 1.20+ `gopclntab` resolver, declarative JSON patcher, and standalone C unit tests. |
| `agy-mods/` | 21 declarative JSON mod specs loaded at `agy.exe` startup. |
| `scripts/pin-agy.mjs` | Pins `agy.exe` (read-only) + deploys `dbghelp.dll` and `agy-mods/*.json` into `vendor/agy/` with smoke verification. |
| `tests/` | Scripted local `agy` fixture (`fake-agy.mjs`), doorstop alignment tests, and offline unit/integration tests. |

## Verification

```sh
npm run check          # TypeScript type check (tsc --noEmit)
npm run test:doorstop  # Compile and run C11 doorstop unit tests
npm test               # Run all Node tests offline
npm run pin-agy        # Deploy vendor/agy/ and verify all 21 mods on real agy.exe
```

`npm test` runs offline against `tests/fake-agy.mjs` and ephemeral `127.0.0.1`
sockets with no account quota usage. On Linux or Docker (`node:22-slim`), all
Node tests run read-only against the repository.

## Package hygiene

- `.npmrc` sets `package-lock=false` (lockfile-free installs).
- `peerDependencies` remain `*` per Pi package conventions.
- `vendor/agy/agy.exe` (~281 MB) and `agy-doorstop/dist/` are gitignored; run
  `npm run pin-agy` on the target Windows host to materialize `vendor/agy/`.
