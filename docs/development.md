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
| `src/runtime.ts`, `src/runtime-planning.ts`, `src/runtime-checkpoint.ts`, `src/runtime-errors.ts` | ACP session lifecycle and session-scoped metadata update routing, outbound wire-prefix recovery planning, v2 checkpoint and recovery-ref parsing (`parseSessionCheckpoint`, `parseSessionRecoveryRef`), and runtime error mapping (`mapError`). |
| `src/turn.ts`, `src/turn-settlement.ts`, `src/failure-classify.ts`, `src/stream-text.ts`, `src/history.ts`, `src/permissions.ts` | Parked tool-call handoff (`AcpTurn`) and token-usage normalization, pure segment settlement (`settleSegment`), unified failure classification (`classifyFailure`), stream sanitization and banner classification (`SegmentTextObserver`), outbound wire-key prefix matching and prose multimodal transcript projection (`wireMessageKey`, `wireAnswerKey`, `matchWirePrefix`, `matchPrefixAndProjectTail`, `replayPrompt`), and fail-closed permission checks. |
| `src/branch.ts` | Pure structural Pi committed branch topology inspection (`inspectCommittedBranch`, `projectFullBranch`), tool-call pairing, per-index `minEditedAtIdx` rewrite bounds, `CleanAnchorEvidence` and `ToolAnchorEvidence` extraction, and v2 checkpoint/recovery-ref discovery across metadata descendants and trusted fork parents. |
| `src/acp-process.ts`, `src/jsonrpc.ts`, `src/mcp-bridge.ts` | ACP stdio transport (`session/new`, `session/resume`, `session/fork`, `session/close`, listener detachment), NDJSON JSON-RPC peer, loopback MCP HTTP/SSE bridge with ingress call binding (`bindCall`), and dynamic tool deltas (`call_tool`). |
| `src/preflight.ts`, `src/agy-version.mjs`, `src/host.ts` | OOBE `vendor/agy/` discovery and 22-mod doorstop alignment check, minimum `agy` version gate (`MIN_AGY_VERSION`), and subprocess hardening. |
| `src/session-db.ts`, `src/session-sqlite.ts`, `src/session-proof.ts`, `src/session-artifacts.ts`, `src/trajectory-proof.ts` | Single-snapshot SQLite telemetry (`readSessionTurnData`) and atomic DB truncation (`truncateSessionDb`), bounded snapshot/cursor streaming, SHA-256 trajectory and controlled-turn/tool-batch proof verification (`verifyControlledTurnEvidence`, `verifyToolBatchWindow`), live ownership claims, `.tools.json` sidecars, stale artifact pruning, and `agy 1.5.29` protobuf trajectory decoding. |
| `src/config.ts`, `src/catalog.ts`, `src/quota.ts`, `src/quota-match.ts`, `src/format.ts`, `src/pi-stream.ts`, `src/pi-messages.ts`, `src/protocol.ts`, `src/util.ts`, `src/version.ts` | Configuration (`CONTEXT_WINDOW_1M`), model catalog cache, `agy usage` quota reader and model matching, formatting, Pi stream adaptation and error/tool-call publication (`streamPi`), Pi transcript conversion (`requestMessages`), and protocol/utility helpers. |
| `agy-doorstop/` | C11 (MinGW x86_64) `dbghelp.dll` proxy loader, Go 1.20+ `gopclntab` resolver, declarative JSON patcher, and standalone C unit tests. |
| `agy-mods/` | 22 declarative JSON mod specs loaded at `agy.exe` startup. |
| `scripts/pin-agy.mjs` | Pins `agy.exe` (read-only) + deploys `dbghelp.dll` and `agy-mods/*.json` into `vendor/agy/` with smoke verification. |
| `tests/` | Scripted local `agy` fixture (`fake-agy.mjs`), doorstop alignment tests, and offline unit/integration tests. |

## Verification

```sh
npm run check          # TypeScript type check (tsc --noEmit)
npm run test:doorstop  # Compile and run C11 doorstop unit tests
npm test               # Run all Node tests offline
npm run pin-agy        # Deploy vendor/agy/ and verify all 22 mods on real agy.exe
```

`npm test` runs offline against `tests/fake-agy.mjs` and ephemeral `127.0.0.1`
sockets with no account quota usage. On Linux or Docker (`node:22-slim`), all
Node tests run read-only against the repository.

## Package hygiene

- `.npmrc` sets `package-lock=false` (lockfile-free installs).
- `peerDependencies` remain `*` per Pi package conventions.
- `vendor/agy/agy.exe` (~281 MB) and `agy-doorstop/dist/` are gitignored; run
  `npm run pin-agy` on the target Windows host to materialize `vendor/agy/`.
