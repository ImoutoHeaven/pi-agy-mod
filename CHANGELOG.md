# Changelog

## [0.2.9](https://github.com/fdkevin0/pi-agy-acp/compare/v0.2.8...v0.2.9) (2026-12-06)


### Bug Fixes

* **runtime:** harden residual lifecycle, error classification, and module boundaries ([#69](https://github.com/fdkevin0/pi-agy-acp/issues/69)) ([9e4ac7f](https://github.com/fdkevin0/pi-agy-acp/commit/9e4ac7fc4cc963f2a85873cf3c786587ba012e6f))

## [0.2.8](https://github.com/fdkevin0/pi-agy-acp/compare/v0.2.7...v0.2.8) (2026-12-06)


### Bug Fixes

* **runtime:** unify error classification, session/turn state, and module naming ([#67](https://github.com/fdkevin0/pi-agy-acp/issues/67)) ([bc52ba9](https://github.com/fdkevin0/pi-agy-acp/commit/bc52ba9eabf08c3321d8cf9d5a642008c2e34070))

## [0.2.7](https://github.com/fdkevin0/pi-agy-acp/compare/v0.2.6...v0.2.7) (2026-12-03)


### Bug Fixes

* **history:** split oversized opening instructions into prelude prompts ([#65](https://github.com/fdkevin0/pi-agy-acp/issues/65)) ([adebbb2](https://github.com/fdkevin0/pi-agy-acp/commit/adebbb2816901b8fe4f3b5f427ec9867026bd713))

## [0.2.6](https://github.com/fdkevin0/pi-agy-acp/compare/v0.2.5...v0.2.6) (2026-12-03)


### Features

* **agy:** adapt to agy 1.5.23 usage subcommand, retry notices, and -32002 errors ([#62](https://github.com/fdkevin0/pi-agy-acp/issues/62)) ([5f9c705](https://github.com/fdkevin0/pi-agy-acp/commit/5f9c705e83ecc4798cb6d7b705dddd33464f1b2e))

## [0.2.5](https://github.com/fdkevin0/pi-agy-acp/compare/v0.2.4...v0.2.5) (2026-11-28)


### Bug Fixes

* **usage:** cap Pi prompt usage buckets to single-call occupancy ([#57](https://github.com/fdkevin0/pi-agy-acp/issues/57)) ([74a3e2e](https://github.com/fdkevin0/pi-agy-acp/commit/74a3e2e6887f9ee6cbadb17339f5537b340dfe80)), closes [#47](https://github.com/fdkevin0/pi-agy-acp/issues/47)

## [0.2.4](https://github.com/fdkevin0/pi-agy-acp/compare/v0.2.3...v0.2.4) (2026-11-26)


### Features

* default AGY_CLI_AUTO_COMPACT_OVERRIDE=100% and idle session/resume ([#54](https://github.com/fdkevin0/pi-agy-acp/issues/54)) ([bf7c1f4](https://github.com/fdkevin0/pi-agy-acp/commit/bf7c1f45eb19d39b2a1c1fcf56fdbfa756187ab2))
* **preflight:** raise agy minimum to 1.5.18, add headless login hints, and sync 1.5.18 fixtures ([#48](https://github.com/fdkevin0/pi-agy-acp/issues/48)) ([fe3b58e](https://github.com/fdkevin0/pi-agy-acp/commit/fe3b58e2c7f1a3782ca6e4512e0560a72b6e11e4))


### Bug Fixes

* **runtime:** classify hidden 400 INVALID_ARGUMENT and billing/prepaid quota errors ([#50](https://github.com/fdkevin0/pi-agy-acp/issues/50)) ([d0ddc3d](https://github.com/fdkevin0/pi-agy-acp/commit/d0ddc3d8d426049bd7e36f7d437d3cb33b1aa241))

## [0.2.3](https://github.com/fdkevin0/pi-agy-acp/compare/v0.2.2...v0.2.3) (2026-11-23)


### Bug Fixes

* **runtime:** skip warm-cache startup spawn, reap idle ACP fronts, and add /agy-acp refresh ([#44](https://github.com/fdkevin0/pi-agy-acp/issues/44)) ([b5b0952](https://github.com/fdkevin0/pi-agy-acp/commit/b5b09520a989bb3c79bafcbb243330304dfc1da1))

## [0.2.2](https://github.com/fdkevin0/pi-agy-acp/compare/v0.2.1...v0.2.2) (2026-11-22)


### Bug Fixes

* **host:** harden process lifecycle, OAuth/settings atomic writes, and JSON-RPC framing ([#40](https://github.com/fdkevin0/pi-agy-acp/issues/40)) ([c468085](https://github.com/fdkevin0/pi-agy-acp/commit/c4680859c9b407f6729382484c26dea2340423fe))
* **quota:** filter disabled buckets, suppress untouched rolling resets, and use monotonic TTL ([#38](https://github.com/fdkevin0/pi-agy-acp/issues/38)) ([707eb80](https://github.com/fdkevin0/pi-agy-acp/commit/707eb80bfec3505b1634ee51f1f55ab9b9636000))
* **runtime:** atomic MCP relay delivery, re-entry guard, and catalog/sweep hardening ([#42](https://github.com/fdkevin0/pi-agy-acp/issues/42)) ([4016234](https://github.com/fdkevin0/pi-agy-acp/commit/40162349b432746646ed4adfc0d084cac5f390dd))

## [0.2.1](https://github.com/fdkevin0/pi-agy-acp/compare/v0.2.0...v0.2.1) (2026-11-22)


### Features

* sync agy 1.5.10+ features, dynamic catalog, and process hardening ([#34](https://github.com/fdkevin0/pi-agy-acp/issues/34)) ([44d2d36](https://github.com/fdkevin0/pi-agy-acp/commit/44d2d3690f927adacda8c37ae281714992736844)), closes [#28](https://github.com/fdkevin0/pi-agy-acp/issues/28) [#31](https://github.com/fdkevin0/pi-agy-acp/issues/31) [#32](https://github.com/fdkevin0/pi-agy-acp/issues/32)


### Bug Fixes

* encapsulate turn prompt liveness and relay lifecycle ([#33](https://github.com/fdkevin0/pi-agy-acp/issues/33)) ([#36](https://github.com/fdkevin0/pi-agy-acp/issues/36)) ([f661d8d](https://github.com/fdkevin0/pi-agy-acp/commit/f661d8d49564a83aada3617936e564f9b352eb44))


### Miscellaneous Chores

* **release:** prepare 0.2.1 ([#37](https://github.com/fdkevin0/pi-agy-acp/issues/37)) ([5ca8a16](https://github.com/fdkevin0/pi-agy-acp/commit/5ca8a164e0b40e4040401ff7455cb34c54d0b9c9))

## [0.2.0](https://github.com/fdkevin0/pi-agy-acp/compare/v0.1.4...v0.2.0) (2026-11-17)


### Features

* discover model context windows dynamically from session metadata ([#29](https://github.com/fdkevin0/pi-agy-acp/issues/29)) ([c29277f](https://github.com/fdkevin0/pi-agy-acp/commit/c29277ff3e8c64b9549444b14177bcfd283ef50a))

## [0.1.4](https://github.com/fdkevin0/pi-agy-acp/compare/v0.1.3...v0.1.4) (2026-11-15)


### Bug Fixes

* accept the flat mcp_pi_&lt;tool&gt; name agy 1.5.8 reports for Pi tools ([#23](https://github.com/fdkevin0/pi-agy-acp/issues/23)) ([d202134](https://github.com/fdkevin0/pi-agy-acp/commit/d2021349a4886ae34c5d4de7510da102f0e0c655))
* deliver harness system prompt in opening ACP prompt ([#24](https://github.com/fdkevin0/pi-agy-acp/issues/24)) ([#26](https://github.com/fdkevin0/pi-agy-acp/issues/26)) ([b8679b0](https://github.com/fdkevin0/pi-agy-acp/commit/b8679b0baa171d6447a1cb11195d82a949bb2adf))
* match quota groups to specific models and scope cache-warming veto ([#21](https://github.com/fdkevin0/pi-agy-acp/issues/21)) ([4f5bc7b](https://github.com/fdkevin0/pi-agy-acp/commit/4f5bc7b82f4e232ba36e2fcd3aa1e9ea5483e88b))
* preserve turn usage totals, pin CI baseline, and test permission probe timing ([#10](https://github.com/fdkevin0/pi-agy-acp/issues/10)) ([#27](https://github.com/fdkevin0/pi-agy-acp/issues/27)) ([148fb6a](https://github.com/fdkevin0/pi-agy-acp/commit/148fb6a2f9bf12b31cac4e854d22a652a72c4f3b))

## [0.1.3]

- Default quota display to `used` across the status bar, quota panel, and warnings, with `/agy-acp quota [used|remaining]` persistence in `settings.json` and `PI_AGY_QUOTA_DISPLAY` startup override.
- Harden MCP HTTP request boundaries, runtime disposal, conversation turn ownership, and tool continuation/cancellation handling.
- Correct the minimum Node.js version to 22.19.0 to match Pi 1.5.x requirements.
- Add contribution and security policies, issue templates, dependency updates, and CI coverage for Node.js 22.19.0 and 24.

## [0.1.2]

- Fix model refresh self-cancellation and support forced or cancelled refreshes.
- Keep ACP running during compaction and tree navigation while clearing conversation sessions.
- Report context overflow and exhausted quota in the format Pi uses for recovery and retry decisions.
- Handle fragmented tool arguments and skip empty system updates.
- Show cached quota in the status bar and check quota after settled Antigravity runs, with deduplicated low-quota warnings.
- Stop automatic prompt-cache warming and keep runtime warnings out of the TUI.
- Report the package version in ACP and MCP handshakes.

## [0.1.1]

- Add CI and release workflows, with tag validation and safe release retries.
- Deduplicate model discovery and clean up temporary ACP session files and rotated logs.

## [0.1.0]

- Add the Antigravity ACP provider for Pi, including streaming, images, and parallel tool calls.
- Discover account models and reasoning levels through ACP.
- Add status and quota panels with account details, remaining-quota bars, and reset countdowns.
