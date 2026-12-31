# Polylogue

Polylogue is a local archive and web UI for AI work. It captures every
session you have with AI tools (Claude Code, Codex, Gemini CLI and other coding
agents through their own files and hooks; ChatGPT, claude.ai, AI Studio and
other web chats through their exports and a browser extension), keeps the
original bytes, parses them into one model of sessions and their lineage, and
lets you and your agents search, read, measure and annotate that history from
the command line, over MCP or in a web UI. Agents are first-class users:
they get the same powers as you, and every session can start with a brief
drawn from the archive.

Polylogue runs locally in standalone mode, with SQLite and its own byte store.
The planned [primary mode](docs/primary-mode.md) stores bytes through Sinex
and ships Polylogue's record after local commit. Both designs build the local
search index from that record.

## Install

Three paths, each ending at the same first run
([getting started](docs/installing.md#getting-started)):

```sh
cargo install --locked --path crates/polylogue   # Cargo, from a checkout
nix profile install github:Sinity/polylogue      # Nix
```

or the flake's Home Manager module `homeModules.polylogue` (the package and
one user service per named archive). A NixOS module provides the system
service. [Getting the package](docs/installing.md#getting-the-package) says
what each path needs, with a complete Home Manager example. Then:

```sh
polylogue demo ~/morrow                  # a sample archive and a ten-step walk
polylogue install claude-code --dry-run  # what wiring Claude Code would write
polylogue install claude-code
```

Without the Home Manager module, the daemon runs as a systemd user unit
([running the daemon without Nix](docs/installing.md#running-the-daemon-without-nix)).
Other harnesses, Chrome and shells are installed the same way
([installing](docs/installing.md#installing)). See
[development](docs/development.md#deployment-modules) for the modules and
[deployment](docs/installing.md#deployment) for the deployment contract. The
two published GitHub releases are of the earlier Python Polylogue.

Polylogue reads each tool's data where the tool writes it, so a running daemon
needs no configuration to start collecting. Exports you download (a ChatGPT or
claude.ai data export) are brought in with `polylogue import`.

## A tour on the Morrow archive

Morrow is a synthetic week of work on a fictional Rust library, in Claude Code,
Codex, ChatGPT and claude.ai, built-in with Polylogue for examples and tests
([`examples/morrow/`](examples/morrow/)). `demo` builds a separate archive
from it in a new directory and writes a ten-step walkthrough to
`transcript.md` there. A terminal shows the first commands. A pipe receives
the full walkthrough. Run the printed daemon command in a second terminal.
The commands select the example archive, including the step that writes a
note. The tour refuses a directory that exists,
so skip this line if you ran `demo` above:

```sh
polylogue demo ./morrow
```

## First commands

These lines search for things in the Morrow archive. To run them there, put
`--archive ~/morrow/archive` after `polylogue` on each line and add
`--no-sources` to the daemon line, so that it reads none of your own files.
On your own archive, use your own words:

```sh
polylogue daemon                          # run the daemon (normally a user service)
polylogue                                 # what is waiting, running and recent, with the lines to type next
polylogue 'repo:morrow since:2026-10-05'  # a query: a repository's sessions since a date
polylogue chrono                          # a plain word searches for it
polylogue @1 read                         # read row 1 of the last list
polylogue @1 note 'chrono parsing fixed' --as decision
polylogue sources                         # which origins supplied the archive
```

The quotes hold which rows; the words after them say what to do. Tab completes
every position, `polylogue help` is one screen, and `--explain` on any line says
how it is read without running it ([interfaces](docs/interfaces.md),
[terminal](docs/terminal.md)). Agents use the same grammar through three MCP
tools ([agents](docs/agents.md#mcp-server)).

## Where to read next

- [`docs/`](docs/README.md): the design, one page per area, starting with
  [architecture](docs/architecture.md).
- `polylogue help derived`: the derived-data reference, rendered
  from the declarations. Use `polylogue --help` and the MCP schemas for the
  commands in the current build.
- [`AGENTS.md`](AGENTS.md): how work is done in this repository, its layout and
  its commands.
- [Python client](clients/python/README.md): the declared commands through CLI
  JSON and the daemon, with unknown values and opaque IDs preserved.

## Licence

See [LICENSE](LICENSE).

Cloud setup and shell startup, including the explicit `native` backend, are described in
[the shared setup guide](https://github.com/Sinity/polylogue-sinex-common/blob/master/dev/cloud/README.md).
