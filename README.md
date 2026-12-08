# pi-agy-acp

[![CI](https://github.com/fdkevin0/pi-agy-acp/actions/workflows/ci.yml/badge.svg)](https://github.com/fdkevin0/pi-agy-acp/actions/workflows/ci.yml)
[![npm](https://img.shields.io/npm/v/pi-agy-acp)](https://www.npmjs.com/package/pi-agy-acp)

Use Google Antigravity in Pi through the official, locally installed `agy` CLI.
This extension registers the `antigravity-acp` provider and lets Pi execute the
model's tool calls. It supports streaming text and reasoning, images, and
parallel tool calls.

## Prerequisites

- Node.js >= 22.19.0.
- Pi (`@earendil-works/pi-coding-agent`) 1.5.x.
- The official `agy` CLI >= 1.5.23, signed in with your Google account.
  Run `agy` (or `agy acp --login` in headless/SSH terminals) to complete sign-in
  before using the extension.

## Install

Install from GitHub (recommended) or npm:

```sh
pi install git:github.com/fdkevin0/pi-agy-acp
# Or:
pi install npm:pi-agy-acp
```

Add `-l` to install only for the current project (`.pi/settings.json`). To try,
update, or remove the extension:

```sh
pi -e git:github.com/fdkevin0/pi-agy-acp
pi update --extensions
pi remove git:github.com/fdkevin0/pi-agy-acp
```

For npm, remove `npm:pi-agy-acp` instead. Add `-l` when removing a project-local
installation. See [development setup](docs/development.md) for local testing.

## Usage

Start `pi`, then use `/model` to select a model under `antigravity-acp` (or run
`/agy-acp refresh` to force a live catalog refresh). Available models and
reasoning levels are discovered dynamically from your Antigravity account and
cached locally in `catalog.json`.

| Command | Purpose |
| --- | --- |
| `/agy-acp` or `/agy-acp status` | Show runtime state, account details, models, sessions, and the last turn. |
| `/agy-acp quota [used\|remaining]` | Show account details, grouped quota bars, and reset countdowns (remembers the last selected mode). |
| `/agy-acp refresh` | Force a live model catalog refresh from `agy` without starting a conversation. |
| `/agy-acp reset` | Dispose the ACP runtime and clear sessions, quota cache, and warning history; the next request rebuilds from Pi's history. |

After an Antigravity turn settles, the status bar shows quota usage (for example,
`AGY 20%`, or `AGY 80%` in `remaining` mode) and warns when quota is low; see
[quota status](docs/reference.md#quota-status-and-warnings).

Default prices are zero, not a promise of free calls. Pi pricing overrides are
used when configured.

## More information

- [Reference](docs/reference.md): commands, quota UI, configuration, stored data, model discovery, and limits.
- [Development](docs/development.md): local setup, source layout, verification, and CI.
- [Architecture](docs/architecture.md): runtime, transport, security boundaries, and SQLite telemetry internals.
- [Changelog](CHANGELOG.md): release history and upcoming changes.
- [Attribution](NOTICE) and [MIT license](LICENSE).

For contributions, see [CONTRIBUTING.md](https://github.com/fdkevin0/pi-agy-acp/blob/main/CONTRIBUTING.md). Report vulnerabilities through the [security policy](https://github.com/fdkevin0/pi-agy-acp/blob/main/SECURITY.md).
