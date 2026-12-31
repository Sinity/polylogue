# Polylogue

Polylogue is a local, searchable archive of your work with AI assistants. Find a decision you made in Claude Code, follow the implementation into Codex, and read the command output behind a claim that the tests passed.

It reads local session files and hooks from tools such as Claude Code, Codex and Gemini CLI. You can also import ChatGPT and claude.ai exports or [capture browser conversations](docs/extension.md). Polylogue keeps the original bytes so you can trace a search result back to its source.

Use the [terminal](docs/terminal.md), [web interface](docs/web.md) or [MCP tools](docs/agents.md#mcp-server) to work with the same archive. The daemon runs locally with SQLite and a rebuildable search index.

## Install

With Nix flakes enabled on x86-64 Linux, run

```sh
nix profile install github:Sinity/polylogue
```

To build from source, install Git, a C compiler and [rustup](https://rustup.rs/), then run

```sh
git clone https://github.com/Sinity/polylogue
cd polylogue
cargo install --locked --path crates/polylogue
```

See [installation](docs/installing.md) for Home Manager and service setup. The Python wheels on the releases page belong to an earlier implementation.

## A tour on the Morrow archive

**What did we decide about date parsing?** Try answering that question in Morrow, a fictional Rust project with a week of conversations across four tools. You can run the demo without connecting any accounts or collecting your own sessions.

```sh
polylogue demo ./morrow
```

Choose a directory that doesn't exist yet. The demo builds an archive, walks through it and stops its temporary daemon. Open [the sample inputs](examples/morrow/) to see what went in, or read the commands and results in `./morrow/transcript.md`.

To explore it yourself, **change into the new `morrow` directory in both terminals**. In the first, start the sample daemon. Leave it running while you try the queries.

```sh
polylogue --archive ./archive daemon --no-sources
```

## First commands

In the second terminal, check the archive and narrow the list by repository and date. You should see six sessions, or eight when counting subagents and resumes separately. The filtered list contains one session, **Review parser**.

```sh
polylogue --archive ./archive
polylogue --archive ./archive 'repo:morrow since:2026-10-05'
```

Search for the library name. Four sessions match. Read the first result in the same terminal, where `@1` refers to the first row of the latest list.

```sh
polylogue --archive ./archive chrono
polylogue --archive ./archive @1 read
```

The first match, **README wording**, records what the library promises users.

> morrow parses human-written dates into chrono types and rejects ambiguous input.

You can save that decision alongside the conversation. The first command below writes a note to the sample archive. The second shows which tools supplied its records.

```sh
polylogue --archive ./archive @1 note 'We reject ambiguous dates.' --as decision
polylogue --archive ./archive sources
```

Stop the sample daemon with Ctrl+C in the first terminal.

## Where to read next

| I want to… | Start here |
| --- | --- |
| Collect my own sessions | [Start a personal daemon](docs/installing.md#getting-started) and [check what it collects](docs/capture.md) |
| Investigate a failed tool call | [Select calls](docs/query.md), then [read the trace](docs/reading.md) |
| Give an agent context from earlier work | [Connect an agent](docs/agents.md) and [prepare a brief](docs/agent-context.md) |
| Understand token counts and API-equivalent cost | [What usage measures include](docs/measures.md) |
| Query from a script | [CLI JSON](docs/interfaces.md) or the [Python client](clients/python/README.md) |
| Work on Polylogue | [Architecture](docs/architecture.md), [development](docs/development.md) and [repository instructions](AGENTS.md) |

[Documentation index](docs/README.md) · [MIT licence](LICENSE)
