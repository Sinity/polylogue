# Corpora

A corpus is an archive for traces that are not yours: a public dataset, a
colleague's export, a benchmark run. It lives in a directory of its own, and
`--corpus` selects it for one invocation. Everything Polylogue does with an
archive (search, reading, measures, SQL, notes, the MCP server) works on it
unchanged. The personal archive, its daemon and its settings are not touched.

```sh
polylogue corpus datasets                 # public datasets with a known recipe
polylogue corpus datasets trace-commons   # its license, size, digests and commands
polylogue corpus create trace-commons --dataset trace-commons
polylogue --corpus trace-commons import trace-commons --origin claude-code
polylogue --corpus trace-commons 'sessions | limit 10'
polylogue --corpus trace-commons dev sql 'SELECT count(*) FROM v1_messages'
polylogue corpus list
```

`import --dry-run` inspects files and stores nothing. To sample, import some
of the files first; importing more later adds them, and a file already stored
is not stored again. An interrupted import is finished by running it again.

## Selecting one

`--corpus NAME` is a directory under `$XDG_DATA_HOME/polylogue-corpora`. A name has up
to 64 lowercase letters, digits, `-`, `_` and `.`. A value with a `/` is the
path of a corpus anywhere else. Nothing remembers a selection: every
invocation names its corpus, and without the option it is the personal archive.
Commands Polylogue prints to run next name the corpus they came from.
Briefs also name it at the top for examples that omit the selector.
To compare several corpora, run the same query on each, with `--json` for a
typed answer.

A corpus that does not exist is `not_found`, with the names there are and the
command that would make it. A damaged one is `invalid`: a missing or
unreadable `corpus.json`, a layout of another version, or a part that is a
symbolic link. Neither ever opens the personal archive instead.

`--corpus` replaces `--archive`, `--config`, `--state-home` and the web
credentials' options, and refuses them beside it.

## What is separate

| Part | In the corpus |
|---|---|
| Archive, index, notes, saved queries, read history | `archive/` |
| Home, configuration, data, state and cache | `home/`, `config/`, `data/`, `state/`, `cache/` |
| Provenance: repository, revision, license, attribution | `corpus.json` |
| Runtime socket | a directory of its own under `$XDG_RUNTIME_DIR/polylogue`, as for every archive |
| Web port | none, unless the invocation gives a loopback `--listen` |

The caller's environment does not reach a corpus: no API key, token,
notification bus, tool directory or `POLYLOGUE_LISTEN`. Settings for one go in
its own `config/polylogue/polylogue.toml`.

A corpus stores what it is given and discovers nothing. Its daemon does not
capture tool files or embed in the background, and reads no notice rules.
Requests that would leave it are `refused`: sending to an agent, starting or
resuming one, importing from a provider, paid services. So are the commands
that change this account, such as `install`. Notes, tags and judgments are the
corpus's own and stay possible.

The first client starts the corpus's daemon. It stops once no client is left
and what they imported is parsed and searchable, also after a client is
killed. Its messages are in `state/daemon.log`.
For many queries in a row, `polylogue --corpus NAME daemon` keeps one running
until it is stopped. An agent's MCP server, `polylogue --corpus NAME mcp`,
keeps it for as long as the server runs.

To remove a corpus, delete its directory.

## Dataset files are data

Importing reads the files named and those under a directory named. It runs
nothing and opens no path a trace mentions. A symbolic link inside a named
directory is refused by itself, and the rest is imported. The Hugging Face
cache consists of such links: download with `--local-dir`, or name the files.

The files are copied into the archive, so the corpus opens without them and
without a network. Polylogue downloads nothing. `corpus datasets NAME` prints the
commands that fetch a pinned revision and check its digests; for a gated
dataset it leaves out the download.

## Datasets

| Name | Traces | License | Text |
|---|---|---|---|
| `trace-commons` | [Trace Commons](https://huggingface.co/datasets/trace-commons/agent-traces): donated sessions in the harnesses' formats | CC-BY-4.0 for the compilation | included |
| `tracelab` | [TraceLab](https://huggingface.co/datasets/UW-SyFI/TraceLab): each model call of Claude Code and Codex sessions, with tokens, timing and tools | CC-BY-4.0 | omitted by the publisher |
| `swe-chat` | [SWE-chat](https://huggingface.co/datasets/SALT-NLP/SWE-chat): sessions from public repositories, in the harnesses' formats | ODC-BY-1.0, gated: accept the terms first | included |

Attribution is due wherever results are published. A license on a compilation
does not cover the code and text quoted in it, and anonymization can miss
things: publish figures, not sessions.

### TraceLab

Origin `tracelab`: a JSONL file with one round (one model call) on each line.
A round is an assistant message with its model, token counts, timing and tool
calls, after the user messages and tool results it followed. The publisher
removed the text and kept its length. Such a place reads as an omission with
its count of characters, never as empty text, and a tool call keeps the
outline of its command. The file does not state how a session's rounds
continue each other, so they have times and no parents.

### ATIF

Origin `atif`: a trajectory in the
[Agent Trajectory Interchange Format](https://github.com/harbor-framework/harbor/blob/main/rfcs/0001-trajectory-format.md),
versions 1.0 to 1.8, recognized by its `schema_version`. The session is named
by the trajectory's ID, else its session ID, else its steps. Embedded
subagents are sessions of their own, linked to the call that started them.
Steps copied as context count no usage again. Images and other files a step
refers to are stated, not opened. A trajectory that Hermes wrote in its own
layout stays with origin `hermes`.
