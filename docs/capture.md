# Capture

Where Polylogue's inputs come from: the location model and every live origin, side files and the sessions they belong to, hooks, tool databases, exports imported by hand and how they are parsed, AI Studio through Drive, and capture status. What happens to the bytes once collected is in [archive.md](archive.md); the parsed model is in [sessions.md](sessions.md). The browser extension's capture and provider import are in [extension.md](extension.md). Capture is the same code in both modes; where the collected bytes are kept in primary mode is in [primary-mode.md](primary-mode.md#bytes).

## Principles

- **Every relevant origin, at full fidelity.** Every AI harness whose sessions the user has is captured, with every side file that carries conversation content, context or harness-side state, even before a parser for it exists, because harnesses prune their own files and a pruned file is lost. A degraded form (a flattened transcript, a page scrape where the provider's data is available) is never the stored record.
- **Nothing disappears silently.** Every file under a declared root is collected, ignored with a recorded reason, or reported unrecognized.
- **Fixed locations, strict recognition, fail closed.** Polylogue reads data where each harness writes it; there are no path settings and no custom roots. Input that does not match its declared shape is refused, never reinterpreted.
- **A leading UTF-8 byte order mark is ignored.** A text input saved with one (common from Windows tools) is recognized and parsed as without it. The stored bytes and every recorded byte offset still count the mark.
- **Live is the normal case.** A live origin needs no import step. When a file grows, capture checks its stored prefix before keeping its suffix ([archive](archive.md#stored-inputs)).
- **Exports arrive by hand.** Provider exports are brought in with `polylogue import PATH`; nothing is picked up from a download or inbox directory.
- **Databases are captured as rows, not images** ([Tool databases](#tool-databases)).
- **No size limit on valid input.** Payloads, attachments and export members of any size stream through.

## Locations

### Roots, locations and the ignored list

- Each origin declares its **root**, a fixed set of **location** patterns, and an **ignored list** with one reason per entry (secret or account state, program files, cache, derived pile, the tool's lock files).
- The root honours the harness's own home variable where the harness defines one (`CLAUDE_CONFIG_DIR`, `CODEX_HOME`, `HERMES_HOME`); otherwise it is the harness's fixed path under `$HOME`. Polylogue has no setting of its own for any path.
- Where a harness lets its own configuration file move a root, Polylogue reads that setting the way the harness does. Codex keeps its databases in its SQLite home: `sqlite_home` in `$CODEX_HOME/config.toml` (relative to that file's directory), else `$CODEX_SQLITE_HOME`, else `$CODEX_HOME`. The daemon resolves this once at start; a changed setting takes effect at the next start.
- Ignoring a harness's credential files is not filtering content: they are account state, not AI work.

### Every file in one class

| Class | Meaning | What happens |
|---|---|---|
| `collected` | matched by a location and claimed by its origin | stored as bytes (or row dumps), and parsed when the origin has a parser |
| `ignored` | matched by an ignored entry | not stored; counted with its reason |
| `declined` | matched by a location, but its origin does not claim it: its first bytes are not the origin's, or could not be read | not stored; counted per location with the reason, and a read failure is reported with its path; the next walk or watcher event classifies it again, so a repaired file becomes `collected` |
| `unrecognized` | matched by neither | not stored, not parsed; counted per root, top directory and extension (`plugins/**/*.js`, `*.txt`; a top directory with a digit in its name counts as `*`), and shown in status |

- **One decision per file.** The walk decides a file's class with the same rule capture uses to track it (`OriginSpec::claims`): a row dump or a file its provider names by a recorded ID (a Codex rollout) is claimed by its location, any other file by its origin's recognizer on its first bytes. A tool file at a location of the tool's home that the tool's parser does not claim is kept as the tool's context instead (a side file).
- **Collecting does not wait for a parser.** An origin has two separate switches: *collect*, on for every declared location, and *parse*. A declared origin without a parser stores its bytes from the first day and is shown as `no_parser` ([archive.md](archive.md#parsing)).
- **Fail closed.** A collected file that fails its origin's shape check is `refused`, with the reason, as a parse-state fact; it is never read as another origin's file. A Claude Code transcript found in Drive is not ingested as a Claude Code session, because it would duplicate the real one.
- **Unreadable content is said, not hidden.** A collected file whose content its reader cannot read is kept and counted in `status` (unreadable records, by kind, with the most common reason) with what a person can do: an encrypted Antigravity conversation waits for the language server; a SQLite database handed to a row-dump reader is named as a database the database capture reads where the tool keeps it; a format version the reader does not know (ATOF, ATIF, Hermes verification schemas, OpenRouter message parts) is named with the version it reads; a file that ends inside its JSON is said to be cut short or still being written.
- **A bad record is not a bad file.** A malformed line in a JSONL file is counted unreadable and the complete records after it are still read; a message whose role its reader does not know is an unreadable record (`unknown role <role>`), never skipped and never given a guessed role, and a message below it takes the nearest stored message above it as its parent; a parser error stops that parser's rows at its last good record while the bytes keep being collected.
- A location or ignored pattern is a glob over the whole path below its root: `*` matches within one component, `**` across any number. Hidden directories are entered only when a location names them. Symlinked roots resolve once. An unreadable directory is a reported state, never an empty result. A `.git` directory inside a root is ignored with its reason.
- When a watched file appears under another spelling of the same location, discovery can reuse the stored revision if its recorded device, inode, size, modification time and change time all match. The archive records the newly observed path without rereading the stored prefix.
- Discovery restores each watched path's last observation and stored byte position from the archive. The parse planner reads a chain's checkpoint when it needs to continue that chain.
- **Discovery follows source changes.** Full walks run at startup, when the watcher reports overflow or an error, and every five minutes to recover changes the watcher missed. Other events schedule only affected paths. When the loop itself fails twice the same way, it is not tried again at once: it waits for a change (a file event, a request, a stop), and a run until idle ends with the failure reported. Collector schedules continue independently.
- **Live files go first; then everything else, newest first.** A file that changes is stored ahead of every file not read yet, and what the archive just committed is parsed ahead of any stored chain the walk found. Files never read are stored newest first, whatever tool wrote them, and storing them takes turns with parsing at the workers, so on a first start the newest sessions can be read while older files are still being stored ([architecture](architecture.md#one-path)). Catch-up takes every input in order of its activity time, newest first across all origins: a file's modification time, an export's newest time once its scan has found it ([sessions](sessions.md#one-conversation-through-several-routes)). An input's older chains come right after its current one. File modification time orders work only; it never dates messages or says a time range is complete. A file that changes while it is being stored is compared again when that capture ends.
- **One file never stops the others.** A file that changes after it was compared with the archive is compared again from what it holds then. A file that grew is stored as an append only when it still begins with its stored bytes. The capture loop compares a stored prefix of up to 4 MiB itself; a longer one is compared by a capture worker, so other files go on being captured meanwhile, and nothing more of that file is captured until its comparison has ended. Capture hashes the source bytes of each complete blob, decoding compressed rollouts as it goes. It compares this hash with the blob's name and checks that the stored range exists. For rollouts it also hashes the encoded range against its committed digest, so damage is detected without decompressing prior records. The capture counters separate source bytes, decoded bytes compared with the source and encoded bytes checked for damage. For a slice of a blob, including a copy that ends inside an extent, it reads the corresponding stored bytes to compare hashes. A missing segment prevents reuse. Ordinary files are stored whole again and rollout capture reports the archive failure. When the same file grows during a read, capture checks the full stored prefix against a new view of the file before it keeps the range it compared. Where the filesystem supports reflinks between the source and archive, capture clones the open file into anonymous staging and trims the clone to the compared end. Otherwise a fresh read can complete when the file stays unchanged through comparison and reading. Other changes, or a mismatch in the reused prefix, leave the range to be compared again, without an error. Sustained writes can delay capture on a filesystem without reflinks. A file that cannot be read is that file's failure, shown in `status` while it lasts; every other file is stored and parsed.
- A plain Codex rollout pins the planned file version before comparing and staging it when a reflink is available. The comparison and new bytes come from the same sample, so a later source write does not require comparing that sample twice. The anonymous sample can match the source's copy-on-write setting while the archive's database and segments keep theirs.
- **The file walk** `(root, class, pattern or reason, files, bytes, newest mtime)` is computed from the discovery walk the daemon already performs (startup, watcher recovery and the five-minute walk), and kept in the index (`file_walk`); there is no separate scan. An entry is its class with its pattern or reason: the built-in ignore rules that match any path (symbolic links, special files, user projects under a tool's home) share the pattern `**` and are separate entries by reason. A walk that cannot be recorded is that walk's error; the files it found are still stored and read.

### Live origins

Provider roots come from the daemon's absolute `HOME`, tool location
variables and supported tool configuration. Changing the archive alone
leaves those roots available for capture. Polylogue's own spools and
collector state follow the selected archive's
[state directory](installing.md#several-archives-on-one-machine).

Paths are relative to each root. "Parse" says what becomes sessions, documents or events; everything collected is stored as bytes whether or not it is parsed.

**Claude Code** (root `$CLAUDE_CONFIG_DIR`, default `~/.claude`)

| Location | Parse |
|---|---|
| `projects/*/*.jsonl`; `projects/*/*/subagents/**/agent-*.jsonl`; `subagents/workflows/*/journal.jsonl` | transcripts, subagents, workflow journals |
| `*.meta.json`, `tool-results/*`, `memory/*`, `todos/`, `tasks/`, `plans/`, `file-history/`, `jobs/**` | side files of their session ([side files](#side-files)); todo and plan items in full |
| `projects/*/*/workflows/*.json`, `workflows/scripts/*.js` | workflow run snapshots as facts; scripts as documents |
| `projects/*/sessions-index.json` | competing title snapshots |
| `projects/*/bridge-pointer.json`, `projects/*/*/remote-agents/*.meta.json` | remote-run events and spawn links |
| `history.jsonl` | prompt events and paste records |
| `paste-cache/*.txt` | paste bodies |
| `teams/**/*.json` | team membership and messages as events |
| `usage-data/*`, `history-summaries/*.md` | documents attached to sessions |
| `shell-snapshots/*.sh` | session context documents |
| `sessions/*.json` | live-state records (process to session) |
| `debug/*`, `mcp-logs/**` | bytes only |

Ignored: `.credentials.json`, `.claude.json`, `mcp-needs-auth-cache.json` (secrets or account state); `plugins/`, `skills/`, `agents/`, `hooks/`, `statsig/`, `telemetry/`, `cache/`, `ccusage/`, `stats-cache.json`, `backups/`, `chrome/`, `ide/` (configuration, program files, caches); the user's own projects that happen to sit under the root. A user project is a file no location names that lies inside a git working tree below the root (a `.git` in the root itself does not count). A file a location names is collected whatever git metadata sits above it, so a projects folder kept as a git repository is still collected; only its `.git` is ignored.

**Codex** (root `$CODEX_HOME`, default `~/.codex`)

| Location | Parse |
|---|---|
| `sessions/**/rollout-*.jsonl` and `rollout-*.jsonl.zst`; `archived_sessions/**` | sessions. A compressed rollout is the same input as its plain form: identity is the native session ID and the machine, never the path or the content ([archive.md](archive.md#stored-inputs)). Codex splits a long thread across files (`history_mode: paginated`): a later page (`rollout-<time>-<thread>_<page>.jsonl`) starts with a header naming the same thread and, in `history_base`, the number of the thread's records and the byte offset its history continues from. Each page is its own input, named by the thread and that record number, so two files of one thread are never rewrites of one input. A page copies no earlier records: the thread's session is composed from the messages of every page, each stated once, and records the first file holds past the base (a turn the continuation left out) stay that file's. When Codex replaces a plain rollout with its `.zst`, the decoded bytes continue the stored input if they hold its stored prefix, with any further bytes appended. A differing byte starts a new chain of the same input. Capture stores the exact decoded bytes across all zstd frames and records the whole encoded file's hash and length, including after an append or recompression ([containers](archive.md#stored-inputs)). A truncated or undecodable file is reported and stores nothing until a complete file is there |
| `history.jsonl`, `session_index.jsonl` | prompt events, titles |
| rows of the `state_*`, `goals_*`, `memories_*` and `queue_*` databases, in Codex's SQLite home | goals and memories as events; queue rows stay in the stored export |
| `memories/**/*.md` (not `memories/.git`) | memory documents |
| `attachments/**`, `shell_snapshots/**`, `ambient-suggestions/**` | attachments, context documents |
| files named by `local_images` in a rollout line | attachment bytes, read when the line is observed; the opened descriptor must be a regular file, and a nonregular source is reported unreadable without waiting for a pipe writer ([sessions.md](sessions.md#attachments)) |

The capture that stores a rollout's new bytes also notes the local files those bytes name, and collects them before it hands the bytes to the writer: it reads the bytes it is storing, never parsed rows, so a file named in a line is collected while it still exists however far behind parsing is, and a crash before the commit repeats the capture and the collection together. A path that is absent then is recorded in the manifest as missing and is not looked for again: the file a line names is the one that existed when the line was written, and a file appearing later at that path is another one. A file that exists but cannot be read then (not a regular file, changed while it was read, an I/O error) is recorded in the manifest as unreadable with its reason; it is not read again, and nothing but the manifest shows it. Parsing a rollout never reads other files.

A rollout whose first complete record does not state a session ID is kept under its location and reported as refused. Its bytes and the refusal remain available after the source disappears. An incomplete first record waits for another read when the file grows.

Ignored, in the Codex home and in its SQLite home alike: `logs_*.sqlite` and `log/` (diagnostic logs); `thread_history_*.sqlite` (a derived copy of the rollouts); the databases' `-wal`, `-shm` and `-journal` files (read through their database); `sqlite/codex-dev.db` (developer database); `worktrees/`, `packages/`, `plugins/`, `vendor_imports/`, `skills/`, `cache/`, `tmp/`, `.tmp/`, lock directories; `auth.json`; configuration files; backup tarballs left in the tree (importable by hand).

**Gemini CLI** (root `~/.gemini`): `tmp/*/chats/*.json` and subagent `tmp/*/chats/<id>/*.json` are read as sessions, regardless of where the top-level `sessionId` field appears. Native recordings live at `tmp/*/chats/session-*.jsonl` and `tmp/*/chats/<id>/*.jsonl`. The recording header names the session. Later records with the same message ID replace that message in place; `$set` updates session metadata, and `$set.messages` replaces the message list. A `$rewindTo` removes the named message and the messages after it. Message citations point to the final supplying object, including an object inside a checkpoint. An unreadable line leaves the remaining records available. A recording with no surviving conversation turns keeps its bytes and reports the missing turns. `tool-outputs/session-*/*` holds overflow sidecars, whose full text replaces the truncated inline text. `logs.json` is the prompt log. `history/*` checkpoints are kept as git refs and objects, so a checkpoint ID in a transcript resolves, with checkpoint commits as events. Ignored: credential files, `skills/`, settings, `*.partial`. The `antigravity*` subtrees belong to Antigravity.

**Antigravity**: everything under `~/.gemini/antigravity/` (the earlier app's data folder) and `~/.gemini/antigravity-ide/` (the renamed IDE's, same layout) (`conversations/*.pb`, `brain/**` including `.system_generated/**`, `annotations/*.pbtxt`, `implicit/*`, `code_tracker/**`, `knowledge/**`, `user_settings.pb`); `~/.gemini/antigravity-cli/` (`conversations/*.db` and `conversation_summaries.db` as rows, `history.jsonl`, `brain/**` including `.system_generated/**`, `annotations/`, `implicit/`, `knowledge/`, `jetski_state.pbtxt`); and `~/.config/Antigravity/User/{globalStorage,workspaceStorage/*}/state.vscdb` as rows. Ignored: the OAuth token, `bin/`, `builtin/`, `cache/`, `updater/`, lock files, `crashes/`, MCP schema caches, `log/`. Its readers, from the plainest format to the hardest:
1. CLI and IDE transcripts `brain/<id>/.system_generated/logs/transcript_full.jsonl`: native step numbers identify messages within their conversation (`<id>:step-<idx>`), so different conversations cannot collide. User prompts, model identity, prose, thinking and tool calls and results come from the cited lines; system steps remain events. Results pair in source order with the latest planner's calls, and incomplete or orphan results remain explicit;
2. CLI trajectory stores, decoded with descriptors from the installed language server;
3. summaries and prompts (`conversation_summaries.db`, `history.jsonl`): summary rows offer their titles, workspace directories and explicit parent links; the complete row remains a source-timed event. Summary previews are not messages, and last modification is not session start. Parent links remain independent of the session-kind label: under the shared merge rules, a timed transcript's `main` label can coexist with the summary's explicit `spawn` link;
4. brain artifacts, as versioned documents of their conversation;
5. IDE `.pb` conversations, which are encrypted: their transcript is read from the language server's export, through its own RPC with its per-run token, never an unauthenticated loopback port. The server is the IDE's `language_server_linux_x64`, and it reads only the conversations of its own data folder (`--app_data_dir`): the installed IDE's server reads `~/.gemini/antigravity-ide`, so conversations the earlier app wrote under `~/.gemini/antigravity` wait for that app's server. A server is found by its discovery file (`<data folder>/daemon/ls_*.json`, written in persistent mode) or, while the IDE is open in its default mode, by its process (its `--app_data_dir`, its token and its loopback ports, of which the one answering the conversation listing, `{}` when it is empty, is used). Every collector pass converts what still waits. Until then the session exists with its metadata and an event saying the transcript waits for conversion, and each waiting conversation is counted in `status` under unreadable records with that reason;
6. `state.vscdb` rows.

**Hermes** (root `$HERMES_HOME`, default `~/.hermes`, and each `profiles/<name>/` as a full home): `state.db` and `verification_evidence.db` as rows, every column. `sessions/session_*.json` and `sessions/saved/*.json` retain the original files and read their messages as snapshots. A snapshot and the state database name the same session `<native>@profile-<name>`, where the home itself has the profile `default`. Moving the home or renaming the machine keeps the session ID. The database supplies the current path and session kind. A snapshot-only message remains readable, with unknown placement on the database's current path. [Repeated messages](measures.md#session-structure) explains how overlapping readings are shown.

`observability/nemo-relay/atif/*.json` holds trajectories. `observability/nemo-relay/atof/*.jsonl` holds relay run events with no Hermes session assignment. `sessions/request_dump_*.json`, `observability/nemo-relay/usage.json`, `pastes/*`, `.hermes_history`, `memories/*`, `checkpoints/*`, `cron/*`, `SOUL.md` and `config.yaml` are kept as context. Ignored: `.env`, `auth*`, `hermes-agent/` (the program's checkout), `bin/`, `skills/`, caches, `logs/`, `sandboxes/`, `processes.json`.

**Grok CLI** (root `~/.grok`): every file of each session directory `sessions/<cwd>/<id>/` (`chat_history.jsonl`, `updates.jsonl`, `events.jsonl`, `rewind_points.jsonl`, `usage.json`, `summary.json`, `signals.json`, `tool_definitions.json`, `prompt_context.json`, `resources_state.json`, `plan_mode.json`, `subagents/*/*.json`, `recap_requests/*.json`, `goal/*.md`, `terminal/*.log`); `sessions/*/prompt_history.jsonl`; `memory-v2/**` (Markdown, and SQLite as rows); `memtrace/**`; `worktrees.db` as rows. Rewind points are branch events, subagents are linked sessions, terminal logs are tool-output sidecars. Ignored: auth files, program and plugin directories, caches, docs, lock files.

The opening `type` field identifies a Grok CLI `chat_history.jsonl` even when its value names a future record kind. A known record also establishes the format when earlier lines are malformed or its `type` field appears after its body. The history is stored in full. Malformed lines are counted as unreadable, and unknown record kinds are counted as skipped.

**`llm` CLI** (`~/.config/io.datasette.llm/logs.db`, as rows): `conversations` names sessions. `responses` supplies the recorded system text, prompt and reply in response ID order, with the response time, model, duration and token counts when present. Request and response JSON and other tables, including attachments, fragments and tool data, remain in the captured rows.

**Direct provider API calls** (origin `direct-llm-api`; root `$SINNIX_LLM_CAPTURE_DIR`, default `~/.local/state/sinnix-llm`): the `sinnix-llm` client's daily capture files, `*.jsonl`, sinnix-capture-v1 records with the call in `payload`. Ignored: the capture writer's `*-index.jsonl`, `*.hw`, `*.seq` and `*.lock`. The client writes one record before it sends a request (`phase: request`, with the serialized body) and one with what came back (`phase: result`: HTTP status, completeness, transport error, the complete or partial body); a retry repeats the call's `call_id` with the next `attempt`. Anthropic Messages, OpenAI Responses and OpenAI Decisions are read; a call to another endpoint is an unreadable record.
- A run, the calls sharing the client's `run` identifier, is one session `direct-llm-api:<run>`, and each call is a turn in time order; a call with no run is a session of its own, named by its call ID. When the record names the calling agent session (`caller`: `claude-code` or `codex` and its session ID), that session spawned the run ([sessions.md](sessions.md#session-links)).
- The prompt side is a system message (system text or instructions, then the declared tools and output format as blocks), then the request's messages; a Decisions request is one message holding its input, each question's instructions, and the questions as a block. The answer is one assistant message with the response's content blocks, model, stop reason (`stop_reason`, or a Responses or Decisions `status`) and usage, priced like any response ([measures.md](measures.md#cost-and-usage)); a Decisions answer holds one block per answer, a refusal as a refusal. These messages name no parent, since the record states none.
- Each record is also an event of the run's session: `api_request` (call, attempt, endpoint, model) and `api_result` (call, attempt, HTTP status, completeness, transport error, the provider's error type and message, and a partial body as observed). Only a complete 2xx result states the answer, named by the call, so a retried call is one turn whose attempts are its events. An HTTP error or a transport error is a turn with that error and no answer; a request with no result is a turn with no answer and no result event, its outcome unknown. Every name is the call's, so a call whose request and result lie in different daily files is still one turn.
- Headers stay in the stored record and never become text. A capture file outside the client's directory is imported only with `--origin direct-llm-api`, since every capture route shares the record's shape.

**`pi`** (`~/.pi/agent/sessions/**/*.jsonl`): reads Pi version 3 session files. Import recognizes the native header anywhere a `.jsonl` file is kept. Recognized headers for other versions keep their original bytes and report the unsupported version. See the [Pi session format](https://docs.pi.dev/latest/session-format).

- A session is `session:pi:<header-id>`. A message is `message:pi:<header-id>:<entry-id>`. Messages follow the recorded `parentId` through aliases for metadata entries. Every branch stays in the archive. Copies that Pi gives a new header ID have their own message identities. A header's `parentSession` is a file path, kept in the header event. It gives neither the parent's header ID nor the entry the child branched from.
- Assistant entries carry the recorded model, stop reason, usage, cost and duration when present. Calls and results pair by Pi's call ID. An absent tool status stays unknown. Inline images keep their bytes and use the usual attachment records. A Pi user-role entry can come from the terminal, RPC or the SDK, so the archive leaves its authorship unknown.
- System prompt revisions and extension context keep their native metadata. Compaction entries carry a context boundary and its summary. Context edits, labels and extension state are events. Unknown entry types and message roles are reported as unreadable records, with their payloads and tree positions kept.
- Pi RPC `get_state` returns the session ID and native file path when a session persists. `get_entries` returns the session entries, including their IDs. Streaming deltas and runs started with `--no-session` supply no persisted session evidence.

**Other producers.** Claude Code web runs are their own origin, `claude-code-web`, once a real transcript file exists. Codex Cloud tasks are origin `codex-cloud` with their own ID namespace (`task_e_…`), from `codex.json` in ChatGPT exports and from the extension.

## Side files

A harness writes files beside its transcripts: tool outputs too long to keep inline, file-history snapshots, todo lists and task records, plans, shell snapshots, debug logs; Codex writes memories and attachments. Every one is collected, whether or not a reader turns it into rows, because harnesses prune these files ([principles](#principles)).

- **Every side file has a kind.** The kind is declared once, beside the location pattern of the tool that writes it (`sources/src/locations.rs`), or by the origin when all its files are one kind. The kinds are a closed set: `tool output`, `file history`, `todo list`, `task`, `plan`, `memory`, `agent metadata`, `background job`, `workflow`, `workflow script`, `session index`, `remote run`, `paste`, `team`, `usage data`, `history summary`, `shell snapshot`, `live session state`, `debug log`, `MCP server log`, `prompt history`, `session file` (a session file of a layout no reader reads), `compressed rollout`, `attachment`, `suggestion`, `agent artifact`, `annotation`, `knowledge`, `settings`, `tool state`, `database`, `request dump`, `trace`, `instructions`, `attached local file` and `export attachment`.
- **A side file belongs to its session.** Where the path names the session, the index records the side file with that session (`side_file`), so a session's read can list its side files and `status` counts them under it. Claude Code's side files use the reader's own rule (`tool-results/`, `file-history/<session>/`, `todos/<session>-agent-*.json`, `tasks/<session>/`, subagent metadata); a tool location declares which directory or file name names the session where it does (Claude Code's `debug/<session>.txt`, workflow and remote-agent files under a session's directory; Antigravity's `brain/<conversation>/`; Grok CLI's `sessions/<project>/<session>/`). The link comes from the path alone, so it holds whether the side file or the transcript arrived first.
- **Which tool a file is.** `tool-context` and `tool-database` hold every tool's files, so the index records the tool's name (`claude-code`, `codex`, `hermes`, ...) as the side file's origin. The tool is the one whose location the stored path matches below its default home or one of its profiles; a home moved by its variable is recognized by the location alone.
- **What cannot be linked is still accounted for.** A side file whose path names no session is counted by tool and kind. `status` shows these as stored as they are, which is expected. Side files also include local files Codex records refer to (`attached local file`) and assets an export carries (`export attachment`, no one tool's). The `compressed rollout` location identifies a zstd container whose decoded member is the Codex transcript. Capture stores no separate encoded side file.
- **Files of a tool with no reader yet** (`llm` when not read as rows) are shown apart from side files, as stored with no reader yet; they are kept until a reader exists. A file of a kind its origin's reader does not read is a problem `status` names.

## Hooks

Hooks are a capture channel: every event each harness emits is recorded whole. Hook-only facts (permission answers, pre-compaction context, paste bodies as typed, process identity) exist nowhere else. Which events are declared and how they are installed (`polylogue install HARNESS`) is in [installing.md](installing.md#installing); what context hooks bring to a session is in [agent-context.md#brief](agent-context.md#brief).

- **The declared events are installed and spooled.** `polylogue install` registers the events declared with each harness in `polylogue_model::live::channel`; [live-sessions.md](live-sessions.md) lists them. Claude Code's newer events (`PermissionRequest`, `PermissionDenied`, `StopFailure`, `SubagentStart`, `Elicitation`) are registered only when a `--version` probe shows a version that has them. The remaining events each harness emits (Claude Code's `PostToolUseFailure`, `PostCompact`, `ElicitationResult`, `CwdChanged`, `FileChanged`, `WorktreeCreate`, `Setup`; Codex's `PermissionRequest`) are planned and not registered yet.
- **Recording.** `polylogue internal hook EVENT --harness HARNESS`, the entry `install` writes into each harness's settings, appends the payload as one complete line to one spool file per harness process lifetime under `$XDG_STATE_HOME/polylogue/hooks/` named `{boot_id}-{pid}-{harness_start}.ndjson` (falling back to `{pid}.ndjson` only when boot or process start identity is unavailable) and syncs it before returning. Exclusive file locking serializes concurrent hooks for the same process. If a previous hook process died mid-write leaving a non-newline-terminated tail, the next append writes a single `\n` before its line so the partial bytes are preserved verbatim and subsequent complete events remain readable. For live same-inode appends inside its own hook spool directory, the engine verifies continuity via the trailing 4 KiB boundary rather than re-reading the whole prefix; external transcripts and imported `.ndjson` files always verify the full prefix. If stdin cannot be read or parsed as JSON, the line keeps the bytes read in base64 with the reason. The reader counts the line as unreadable. That invocation produces no context or permission response. Recording opens no database and contacts nothing. A harness treats a non-zero hook exit as a refusal (Claude Code blocks the tool call on exit 2), so the hook always exits 0: an unwritable spool, an unreadable configuration file, a deleted working directory or an unknown harness name writes nothing to stdout and one line to stderr. A failed spool write sends one native journal entry naming the event and session without waiting for an answer. If the initial event cannot be recorded, the hook returns before requesting context. Session-start context outcomes use this same spool, with the cause when no brief was given ([agent context](agent-context.md#the-brief-for-a-directory)). A recording entry takes under 5 ms typically and 15 ms at p95 when the state directory is on a disk that is not saturated by bulk writes; a sync behind heavy writeback can take hundreds of milliseconds, so deployments keep the state directory off bulk storage.
- **The spool line** is the payload plus:

  ```json
  {"event_id": "…", "at_ns": "1791588190000000000", "event": "PreToolUse", "provider": "claude-code",
   "harness_pid": 41237, "harness_start": 98213377, "boot_id": "7b1e…", "session_id": "…",
   "payload": {…}}
  ```

  - `event_id` names this invocation, so equal payloads at the same time stay two events; `at_ns` is when the hook ran, in nanoseconds; `provider` is the harness's origin.
  - `harness_pid`, `harness_start` and `boot_id` are the **process identity**: the hook's parent (the harness runs the hook directly), the process start time, and the kernel's boot ID. PID reuse and reboots never let a new process inherit an old session.
  - `payload` is the hook's input as the harness sent it. An input that is not JSON is kept instead as `unreadable_payload` with its bytes in base64 and the reason.
  - When the harness runs in a terminal Polylogue can identify, the line carries `terminal_identity` (host, adapter, process and window).
  - At session start the line carries `git_identity` (`common_dir`, `root_commits`, `head`, `branch`) and `repository`, read by common's `git-identity` within the hook's one 1.5 s context deadline: the roots are every root reachable from `HEAD`, sorted, shallow-clone boundaries left out (the set Polylogue's repository lookup and Sinex's shell-session capture also record), and `repository` is the `origin` URL with any user and password removed. Roots are cached per working tree under the cache directory. An unchanged HEAD and shallow state reuse them; a fast-forward adds only new roots, and unrelated history or changed shallow boundaries require a full walk. Branch and remote metadata are read afresh. The cache is disposable and a failed write never discards the observation. A shallow clone whose history reaches no root, a missed deadline, or no `git` on the hook's PATH records the reason in `unstated` instead.
  - At each prompt and end of turn (`UserPromptSubmit`, `Stop`; Gemini CLI `BeforeAgent`, `AfterAgent`; Hermes `pre_llm_call`) the line carries `repo_state`: `head` (null before the first commit), `branch` (null when detached), `changed_paths` and `status_digest` (the BLAKE3 hex of the status entries), from `git --no-optional-locks status --porcelain=v2 -z --branch` in the payload's `cwd`, so Git refreshes no index and writes nothing to the repository. The read shares the hook's 1.5 s context deadline; a missed deadline, a directory outside a repository or no `cwd` records the reason in `unstated`. What these events cost to record has not been measured yet.
  - Hermes's `conversation_history` is left out of the line, because its transcript is read from `state.db`.
- **A hook event belongs to its session and never creates one.** The daemon reads spool files like any growing file, including older numbered segments. A hook line keeps its identity across re-storage. Live tool-call attribution looks at the process-lifetime spool and its current PID fallback; a fallback line, recorded when the hook could not identify its process, counts for that process only when it was recorded after the process started.
- **Hooks complete transcripts** where the transcript is incomplete: `PreCompact` gives the pre-compaction context and `UserPromptSubmit` gives paste bodies as typed. `PostToolUse` records the reported tool event.

## Tool databases

- **A tool's SQLite database is captured as committed rows, never as a database image.** Each capture keeps rows the tool later deleted (a row seen once stays in the archive) and writes no export side file. Uncommitted write-ahead-log rows are not read.
- Captured: Codex `state`, `goals`, `memories`, `queue`; Hermes `state.db`, `verification_evidence.db` and each profile's `state.db`; Antigravity `conversations/*.db`, `conversation_summaries.db` and each `state.vscdb`; Grok `memory-v2/**/*.sqlite` and `worktrees.db`; `llm` `logs.db`.
- Each row-dump header keeps the table's SQL and, from the same read transaction, its column names and order, declared types, nullability, primary-key order, hidden or generated columns and `WITHOUT ROWID`. The schema tools report this separately from the JSON types seen in rows, and leave SQL and default expressions out ([archive.md](archive.md#schema-tools)).
- A table whose schema no parser knows keeps its raw rows readable and is reported as [format drift](archive.md#format-drift).
- **A database read again only when it changed.** A read compares every row with the rows already captured and stores only those that changed. Each completed read, including one that found no changed row, records an observation with the database file's facts and its write-ahead log's (or that it had none); while the files keep those facts, the database is not read again, after a restart too. Another machine, another path or changed facts mean a full comparison.
- **Each completed database snapshot is progress for its own source path.** The database worker takes one due snapshot per origin before its next database from the same origin. It uses stable path order because database file times do not order the rows' activity. The snapshot records when it was observed, the file and log facts, and the rows seen together in one committed view. Catch-up uses the archived bytes and the index's parse state to decide what to parse. A read stores the rows that differ from what the input's newest stored dump last stated, compared row by row with that dump's header and row hashes. Those are kept in `tool-database-comparison.db` beside the run state ([architecture](architecture.md#stores)), stamped with the archive and the revision, chain and length of the input's newest stored revision they were built from. A read uses them only while the stamp is the archive's newest revision of that input; otherwise it first rebuilds them by replaying the stored chain once. It updates them with what it stored only after the writer has committed those bytes, and only when the archive then holds exactly the stamped chain grown by them; anything else drops that input's entry. So what a read stores depends only on the archive: a rebuilt index, a parse that is behind or failed, or a deleted comparison file changes nothing, and a read never waits for parsing. A daemon start reads no stored dump: recalling a database's last read takes its header from the comparison file when that is current, and when it is not, the header is compared at the database's next read.
- **A stored dump that ends inside a record stays capturable.** Bytes cut inside a record (a write that stopped) state nothing to the comparison; a complete record lacking only its newline states its row. The next read begins its bytes with a newline, so the cut record stays one line of its own and no record is ever joined to it. A row the cut record named is stored again by the next read if the database's value differs from the last one stated. Row-dump readers count a cut record as one unreadable record and continue with the next line. Capture never writes a cut record itself; one can only come from bytes stored some other way. Row timestamps, when supplied by the source, keep their own meaning.

## Browser host

Chrome starts `polylogue internal browser-host` for the extension IDs in its native messaging manifest. Each frame carries `version: 2`. A different version gets a typed `native_version_mismatch` refusal. Requests and final answers larger than 64 KiB travel as ordered `part` frames with `sequence`, base64 `data` and `last`. Each final `answer` carries the shared answer type.

- `status` reports the host revision. `call {operation, arguments, request_id}` forwards a shared request to the daemon ([interfaces.md](interfaces.md#operation-table)).
- `capture {capture}` carries the exact JSON text. The first field of a new envelope is `capture_id`, the extension instance and a fresh observation UUID. For a confirmed chat action this UUID is the originating claim request ID, so the acknowledged frame names that exact run. Under the conversation log lock, an exact resend returns the original receipt even after intervening frames. Reusing an ID for different bytes in that stream fails. The host syncs the file and directories before acknowledging the spool-relative input, provider, conversation, observation ID, half-open payload interval and BLAKE3 digest. The archive assigns the chain and revision later.
- Before recording a chat submission, the daemon reads the addressed frame from its own spool with the same check as `inspect`. The log signature, frame boundary, length, BLAKE3 digest and observation ID must match. The captured provider response must contain the named user turn in the granted account and conversation with the requested normalized text. The writer accepts only a verified report bound to the authenticated claim and submit grant. It keeps the receipt and evidence unchanged. An exact retry after a lost reply returns the committed result even if the spool has since gone away. A missing or mismatched frame cannot establish a new submission.
- `inspect {receipt}` checks the addressed frame and uses the ordinary capture parser to list files, without a daemon. An unreadable capture keeps its receipt. A file slot identifies a field and occurrence in the stored response and binds the interpreted descriptor. The same interpretation records the supplying message and original block and attachment positions.
- `file {id, result, length}` opens a separate transfer. The host grants one part at the next offset with `ready`. Each `data` carries that offset and up to 64 KiB of base64-transported raw bytes. `finish` supplies the final offset and checksum, starting at 32 zero bytes and applying SHA-256 to the preceding checksum followed by each part. The host checks the declared length when available. The page waits for each chunk to reach the host before sending another.
- The host stages outside the watched spool and publishes a synced immutable `.pfile` beside the log without replacement. Origin `browser-file` holds `POLYLOGUE-FILE/1\n`, a checked JSON descriptor frame and a checked raw body frame. Both use the capture log's length and BLAKE3 header. The descriptor carries the receipt, slot, observed scope and optional refusal. A refusal has no body bytes. A successful empty body has its own checked frame. After an interrupted reply, `file_receipt {id, result}` verifies the descriptor and complete body and syncs the file and directory again before acknowledging it.
- `spooled {provider, ids}` reports which conversation logs exist, in request order. The extension combines this with `internal conversations` for archive state. File arrival changes availability independently of the conversation text. A result needs the matching stream, receipt, source slot, scope and size evidence. Conflicting eligible bodies remain ambiguous. Unverified scope leaves the retrieval stored but unavailable. A retrieval records what was returned at fetch time and cannot by itself establish an earlier body version.

Provider imports need the daemon. An internal claim returns the accepted job, a new generation and the first listing's scope if known. Before fetching conversations the browser verifies the scope through an accepted `verified` report. Reports name the generation and carry counts and coverage. Earlier records keep any list positions they recorded. [Provider import](extension.md#importing-a-provider) describes checkpoint loss and unavailable identity.

The host can store and inspect captures and receive files while the daemon is offline. A setting read supplies the extension's daemon and chat-action state. `internal reader-url` supplies the running reader's authenticated address for Open in Polylogue. When no reader is served, it refuses with `reader_unavailable` and the typed reason `reader_not_running`; the extension shows the refusal's sentence.

## Import

`polylogue import PATH… [--origin NAME]` takes files, directories, ZIPs and tar, tgz and tar.zst archives, including nested containers and multi-part Takeouts (each part is its own container; members join by path). The CLI, MCP (`import` with `paths`, in `polylogue_write`) and HTTP all take paths on the daemon's host. Every member streams; there is no size limit. A provider name instead of a path (`polylogue import chatgpt`) has the browser extension fetch that web chat's history ([extension.md#importing-a-provider](extension.md#importing-a-provider)); a file literally named like a provider is written `./chatgpt`, and `--wait D` returns when that job finishes or the time passes (`polylogue import chatgpt --wait 10m`; [interfaces.md](interfaces.md#steps)). Files of annotation lines are imported the same way ([annotations.md#annotation-lines](annotations.md#annotation-lines)). A page's working copy (`flaky-ci.md`, written by `read --to`) is checked in with `polylogue import flaky-ci.md`, with `--withdraw-missing` (planned, not built) to withdraw the slots whose markers were deleted from it ([page-working-copy.md](page-working-copy.md#check-in)).

- **Recognition by declared export structure, never by sniffing.** A package is recognized by its structure and its members are parsed by that package's origin; nothing is guessed across origins. A tool's file is recognized outside the tool's root when its path keeps one of the origin's locations (`.codex/sessions/2026/11/21/rollout-….jsonl`); a Codex rollout is also recognized wherever it lies, in a copied folder under any name or on its own, when its file name is a rollout's and its first record states the session ID (structure `Codex rollout`). A file with a rollout's name and no such record is refused unless its path keeps Codex's layout or `--origin codex` names it; those are kept with a refusal, as the live path keeps them. Each origin declares one recognition rule, used by import and by the live path alike; an import gives it the file's whole top-level structure, so field order and a long first value do not change the answer. A path that matches no declared structure is refused, with the structures tried, and is not stored: the command replies at once, so refusing loses nothing, while a stored unknown file would have no origin and no reader. Members of a recognized package that no parser reads (`chat.html`, `.dat` assets) are stored as package members. A file whose layout or `--origin` names a declared origin that has no parser yet is stored as that origin's input, as the live path stores it, and reported as `no parser yet`; it is read when the origin gains a parser.
- **Containers are recorded, their members stored.** Members stream straight from the container, conversations first and newest first where the container states their times, attachments after, and are stored as they come. The serving daemon schedules their parses once the archive accepts them. An offline import can dispatch an earlier conversation group while it reads later attachments. A ZIP archive is read twice: the first pass reads its directory, prepares its conversations and other non-attachment members and reads each attachment through to check it; the second prepares each attachment from the archive and stores it, so the attachments are never held together. Prepared bytes are held in memory, up to 256 MiB at once, and in a scratch file past that. Each member is stored decoded as its own input; the container itself is kept as a record of its names, order, sizes, checksums and times and its own hash, not as bytes ([archive.md](archive.md)). A provider export member named by its provider file ID is kept as an attachment, including when the attachment itself is an archive. An extensionless ZIP member in a folder download is also kept whole when its recognized siblings are AI Studio files and the folder has no explicit export package. Entries that share a name keep their own original positions. Members deduplicate across overlapping exports; containers do not.
- **An exact receiving retry adds no observation.** The receiver, author, import path, ordered top-level bytes, member bytes, format and container positions identify the occurrence. Each occurrence can share the same stored bytes. A receipt without positions keeps its existing reference. A new reading records the actual positions once, without assigning them to the earlier observation. A newer export merges by field ([sessions.md](sessions.md#one-conversation-through-several-routes)), so a field only the older export had survives.
- **An import has no parse path of its own.** It commits its inputs to the archive, and they are parsed into the index like any other stored input, by catch-up ([architecture.md](architecture.md#one-path)). History brought in as hundreds of thousands of small files, or as one very large export, is ordinary input.
- **An export is parsed without holding other sources.** An export is stored like any file, then parsed on one worker; at most a quarter of the workers parse exports at once, and live files and other origins keep their turns. Where the scan gives item times, conversations are delivered newest first, so a large export's recent conversations are readable before its old ones. Each delivery commits like any other batch, recording how far the export's parse has reached; a stop repeats the scan and continues after the last committed delivery, writing nothing twice. The scan's working files live in `scratch/` and are not kept.
- An encrypted or corrupt member refuses its whole container before anything of that container is stored. A member that starts like a ZIP archive but cannot be read as one (a damaged download kept in a Drive folder) is not a corrupt member: its container read it whole, and it is kept as its bytes; a container nested in another is read when its turn comes, so the members stored before it stay. In a directory import, a file that cannot be read or a corrupt container among its files is refused on its own, and the directory's other files are imported. The files named in one request and their directory or container members are committed in groups. A group closes at 4,096 files or when its decoded size reaches 64 MiB. Each submitted path keeps its own result and observations, and an interrupted import keeps the groups it committed. A file opened as a ZIP package by name must start with ZIP magic. Import also refuses a member whose decoded size is more than its container declared, a container that holds its own bytes (directly or through containers inside it), and a container whose declared decoded size does not fit in the free staging space. An identical container is recorded once by its digest. All its positions in an import supply their own member observations, including positions that share a name.
- In an export, one element the parser cannot read (nested deeper than the 128 levels the JSON reader builds into a value, for example) is counted as unreadable on its own; the other elements still parse, and the export's bytes stay stored. A key an element repeats is counted as an unread field (`path (repeated key; earlier value)`): readers see only its last value.
- The report lists `imported`, `already_stored` and `refused`, including on a retry that stores no new bytes. A refusal has a code and a reason. A missing path is `not_found` and a path the machine cannot read is `io`. The member classifications identify each container entry by its container hash and original position. Each committed member also has an `accepted` receipt with its input digest, revision chain and byte length. Package counts describe the sessions and documents observed in the serving index and the recognized assets. `position` is the archive position covering the import's commits. The request waits until the archive accepts the files. Once they are committed, it can wait up to two more seconds for those exact inputs to become readable, using the normal scheduler for parsing and the summary worker for their summaries; `readable` is `now` when every accepted input with a reader is parsed with no unreadable records and its session summaries and imported attachment associations are ready, and otherwise `pending` with the position a client can wait on (`status --wait`, or a read with that position). `record_outcomes` gives counts and reasons per path with skipped or unreadable records. Known skips leave the parse complete. With `--dry-run` the daemon recognizes and classifies every member and stores nothing. `--explain` says how the line is read and which structures it would try, reading no file ([terminal.md#explain](terminal.md#explain)).

A package for a file imported on its own includes the BLAKE3 content address of its bytes in `original`, including when those bytes were already stored. A container is recorded rather than stored, so a container's package, a directory import and a dry run omit this field.

`polylogue dev import-status DIGEST… --json` reads accepted inputs by their BLAKE3 addresses from the serving daemon. Its reply gives the read position, the stored length and chain, the daemon's current parser version, the version the chain's parse state was written under, and whether that input's parse and session summaries are ready. Its `records` field gives the parse state's counts and reasons. A parse can reach the end of the input and report `state` of `done` while unreadable records left it partial. An absent `stored` value means the archive has no imported revision for that address. The command can recover readability evidence after a lost reply without reopening the original file or submitting another import.

When importing files into the archive, the reply and command exit status follow what was stored.

| Result | Outcome | Exit status |
|---|---|---|
| All named files stored or already present, with new files stored | `ok` | 0 |
| Everything already stored | `ok` with a note | 0 |
| Some files stored or already present and some refused or failed | `degraded` with the import report and a reason for each refused or failed path | 5 |
| No files stored or already present and at least one path refused or failed | `error` with the paths and reasons | 2 for an input the caller must change, 4 for `not_found` or `io` |
| Accepted files with `readable` of `pending`, or with parse failures or unreadable records | `degraded` with the pending paths and the position to wait on, parse failures or unreadable record counts and reasons | 5 |

A mistyped `--origin` gives one `bad_value` error listing the importable origins. Failed and partial file imports appear in the daemon's recent log. The text output names the stored paths and gives the reasons for refusals. With `--json`, these facts are in the reply. When an import has a next call, the text output gives a command that runs it.

| Structure | Recognized by | Origin |
|---|---|---|
| ChatGPT export, every vintage | `conversations.json` or `conversations-NNN.json` shards, with `chat.html`, `user.json`, asset members, `conversation_asset_file_names.json`, `library_files.json`, `codex.json` | `chatgpt`, `codex-cloud` |
| ChatGPT single conversation | the conversation API shape (`mapping`, `current_node`, `conversation_id`) | `chatgpt` |
| ChatGPT Space connector capture | a `*.chatgpt-space.json` file with the versioned response envelope described below | `chatgpt-space` |
| claude.ai export | `conversations.json`, `users.json`, `projects/`, `memories.json`, `design_chats/` | `claude-ai`, `claude-design` |
| claude.ai single conversation | the `chat_messages` and `uuid` shape | `claude-ai` |
| Grok account export | a top-level `conversations` array whose first element holds a `conversation` object and a `responses` array, under any file name; `prod-grok-backend.json` with an empty array | `grok` |
| Google Takeout | `Takeout/My Activity/Gemini Apps/`; `Drive/Google AI Studio/*`; `Gemini/` (Gems); `NotebookLM/` | `gemini-app`, a session named by the conversation ID stated by its caption or adjacent anchor (an entry without an unambiguous ID is a session of its own, named by a hash of the entry); `ai-studio`, each prompt named by its content (its first chunk), never by its file name, which is its title; Gems as documents; NotebookLM stored without a parser. Other Takeout products are refused members with the reason “Google Takeout product outside Polylogue's capture scope” |
| AI Studio archive | prompt JSON members, extensionless ones included | `ai-studio` |
| OpenRouter chat-room export | its JSON shape | `openrouter` |
| OpenTelemetry GenAI | OTLP-JSON `resourceSpans` | `otel-genai` |
| OpenAI chat array | only with `--origin openai-chat`, since the shape has no reliable structure | `openai-chat` |
| aider | `.aider.llm.history` and `.aider.chat.history.md`, together or each on its own (by name and first line) | `aider`: the LLM history is the session, the Markdown a companion document |
| Polylogue bundle | the bundle manifest ([reading.md](reading.md#writing-out)) | the bundle's own records |
| Browser captures in the older envelope | only with `--origin browser-capture`: `browser_llm_session` v1 envelopes | the payload's origin |
| A live-origin file outside its root | only with `--origin NAME`, or when the path keeps the harness's own layout; an origin with no parser yet is stored and waits for one | that origin |

### Earlier stores

There is no importer for a store written by an earlier build of Polylogue or by Python Polylogue ([archive.md](archive.md#evolution)). Whole originals with no surviving source copy are written out as ordinary files in each tool's own folder layout and brought in with `polylogue import FOLDER`: a tool file outside its root is recognized by its layout and stored as an imported copy, one more route of its session ([sessions.md](sessions.md#one-conversation-through-several-routes)). The newest bytes of a file that only grew include its earlier contents. If the move includes an earlier version of a rewritten file, that version is a separate input. See [moving to a new layout](installing.md#moving-to-a-new-layout) for how authored records move and where earlier query runs stay readable.

Aider's LLM log holds snapshots of the context sent and the response returned, with no native session or message IDs: the first recorded request fixes a content-derived session ID, messages are named by their content, and a prefix sent again is not read again. Its times carry no zone, so they stay unknown with the original strings kept. The paired Markdown is a companion document.

Hand-made Markdown chat dumps are not a structure: a flattened transcript is a degraded form of a conversation that has a real source.

## ChatGPT Spaces and Pages

An authenticated ChatGPT Pages connector can export its accessible response
objects to Polylogue. Save an ordinary `*.chatgpt-space.json` file and hand it
to `polylogue import`. This is a file import. The importer reads the supplied
capture and neither logs into ChatGPT nor mutates a Page. The archive keeps
the exact file bytes and each document's source range identifies the response
record. Connector data may expose a structured response without its HTTP
encoding, so the archive keeps the returned structure in the capture file.
The fixture in [examples/sources/chatgpt-space](../examples/sources/chatgpt-space)
shows a complete example.

```json
{
  "provider": "chatgpt-space",
  "version": 1,
  "responses": [
    {
      "tool": "read_page",
      "arguments": {"page_id": "page_notebook", "view": "editing"},
      "structured_content": {}
    }
  ]
}
```

Replace the empty object in the example with the complete returned structured
response. Keep the arguments that produced it. A connector that returns MCP
content blocks can also preserve them in a response record's `content` array,
with `is_error` when reported. No secrets belong in capture files. Importing
the same file bytes reuses the input. The archive keeps different captures even
when their projected document versions compare equal.

A full canonical text Page read makes one ordinary document named by its
provider Page ID and stream, such as
`document:chatgpt-space:page_notebook:content`. A captured Back of page, when
permission and the provider support it, has a separate `:scratch` document.
The Page document keeps its title, ordered Markdown blocks, canonical
block IDs and hashes, parent, native links and source metadata. Instructions
returned by the provider are inert source blocks. The displayed document
follows the provider's reported source-record time. A same-time tie uses the
returned content sequence or, for a complete Front of page, an observed
current revision whose projection counter agrees. Only an explicit content
sequence establishes the captured content guard.

The archive retains separate captured versions. The raw reading returns the
original response for the shown document, with its input and exact byte
range. The typed JSON read preserves bytes; follow its continuation when the
record spans multiple pages. A selected or excerpt read, a stale or conflicting content projection, a metadata-only or
deleted Page read, a native document without canonical text, or a denied
request is separate evidence and cannot replace a complete Page. A missing
Page from an inventory does not establish deletion. Follow a listing's
cursor and each relevant parent outside Polylogue to capture every
accessible inventory batch. Space IDs, root Page IDs, nested Page IDs and
opaque sibling positions retain their provider meanings.

Change batches, comment threads, automation listings, and reference reads
are separate evidence records when supplied. A change batch records its
actual cursor and any omissions or resync requirement. It does not invent
snapshots or prove complete provider history. Native Sheets, Slides, Canvas
and Docs front content remains outside the canonical text reader. Keep
their accessible metadata or inspection evidence without calling it a
complete file. A disabled or uncollected stream or attachment remains
unavailable or unobserved according to the captured response.

A reference response marked as source text stores its actual UTF-8 bytes
and checks any reported size and SHA-256. HTML remains inert evidence.
An extracted Office or PDF text response supplies text only. Retain the
reference metadata and raw capture even if the provider withholds the
original, or if the supplied bytes fail an integrity check. Captured MCP
image and resource bodies can supply decoded bytes as distinct MCP evidence.
The single image body in a native reference reply is checked against the
same reference's reported integrity metadata before it becomes source bytes.
Widget state and original native artifact files require their own returned
evidence. A source HTML response alone does not establish them. Read the
ordinary response document or use its raw record to recover the checked
HTML. The generic attachment-open route currently addresses attachments
in messages.

```console
polylogue import capture.chatgpt-space.json
polylogue 'documents where origin:chatgpt-space'
polylogue document:chatgpt-space:page_notebook:content read
polylogue --json document:chatgpt-space:page_notebook:content read --view raw
polylogue document:chatgpt-space:page_notebook:content read --format jsonl --to bundle/
```

The imported documents are provider evidence. They do not change the
contents, ownership or history of Polylogue-authored Pages.

## AI Studio through Drive

AI Studio stores its prompts in Google Drive, which is a known location like a harness’s home directory. Drive sync and revision acknowledgment run together on a worker, so local capture and imports continue while Drive responds.

- The collector follows Drive's changes feed from a start page token, not folder relisting, and writes downloadable Drive revisions of each prompt, oldest first, into the spool. The listing retains the folder metadata, including assets. Only prompt MIME types and JSON filenames enter the prompt revision walk. Its first sync, and the first after the folder itself is removed, takes a start page token and then lists the folder once; every later sync reads the changes since the saved token and applies them to its listing (`files.json`, each prompt's Drive metadata by file ID). A prompt added to or changed in the folder takes its current metadata; one deleted, trashed or moved out keeps its entry, marked `removed`. The token is saved only once the sync has applied its changes and fetched the revisions they call for, so a sync that fails reads the same changes again. A prompt whose revision request fails leaves the token in place while the worker continues with the other prompts.
- The revision list is read through every page and ordered by each revision's modification time read as an instant (Drive writes fractions of varying width). A revision list reply without its `revisions`, or with a time that does not read, is an unreadable reply and the sync fails; it is never an empty list. The cursor holds the accepted revision and its Drive modification time; when Drive has pruned that revision, the walk continues at the first revision newer than it. When Drive gives a revision-specific download denial and confirms a later head, the collector tries the next revision and saves the gap and its modification time in `.revisions.json` before making later bytes pending. The gap write leaves the change token and accepted revision in place. Status shows the number of recorded gaps as a note. Permission errors, rate limits, and a denied or unconfirmed head remain retryable.
- A fetched revision's bytes are kept until the record holds the complete body at that prompt's stable input path; the revision cursor advances only after that. A retry or a restart stores the same bytes again and changes nothing.
- `driveDocument` and `driveImage` attachments are fetched by Drive ID as attachment bytes. Revision lineage and `branchParent` edges are recorded; a Drive mode that cannot give lineage fails closed.
- **Sign-in.** `polylogue install drive` runs the one-time Google OAuth consent. It needs a Desktop OAuth client registered under the operator's Google account, read from the settings `drive.client_id` and `drive.client_secret` ([installing.md](installing.md#installing)); until the ID is set it refuses with the instruction and the lines that set them, `polylogue set drive.client_id CLIENT_ID`.
- The collector reads only `$XDG_STATE_HOME/polylogue/drive/token.json`, written by `install drive`. The collector is on whenever the user has authorized that token; the one-time consent is the only gate, because a known location is never dark behind a setting. Without a token, collection stays idle and status shows "not authorized" with the line to run, `polylogue install drive`; that absence is not an ingestion fault. An unreadable or invalid token remains a collector error.
- A prompt deleted in Drive keeps its archived revisions and is marked gone ([archive.md](archive.md#no-deletion)): the newest listing that names it marks it `removed`, and its session reads `source: gone`. A prompt restored to the folder is present again.
- The collector's prompts are named by Drive file ID, which the listing and `branchParent` also use. A Takeout or downloaded copy carries no file ID and is named by its content (its first chunk). Each Drive revision records, as an alias of its session, the content name a copy of that revision would carry (`session_alias`), so a copy taken at any revision the collector saw joins its Drive session.
- **A copy is one session with its Drive prompt.** A copy's parse states its own content session and messages, and stays as parsed. The Drive prompt records the copy's content name as an alias, so the copy's session, its messages (each the one with the same content and place in the Drive prompt), its tool calls and the events it names by their content are the Drive session's: the session is `ai-studio:<file id>` with the copy's parses composed by route precedence ([sessions.md](sessions.md#sessions)). This is decided from the alias rows present, so the Drive prompt arriving before or after its copies gives the same rows, and nothing is read again or moved. A content name that two Drive prompts record (a copied prompt) names neither, and its copies are a session of their own, whichever prompt arrived first.

### AI Studio attachments from Drive

When the collector reads a prompt at its current Drive revision, it follows the attachment IDs the prompt records. The collector checks the file's byte count and version across the download and confirms the prompt is still at that revision. It writes the body separately from the prompt, and the ordinary watcher keeps the original bytes. A read resolves only from the exact watched prompt bytes and the corresponding observed attachment. If the same prompt bytes refer to different observed bodies, the resolution is ambiguous.

A replayed older prompt without exact attachment revision evidence leaves its attachment unresolved. A native Workspace document also remains unresolved until an export rendition can be identified.

### AI Studio attachments in a Takeout

Takeout prompts can name an attachment only by Drive file ID while the original ZIP keeps the body under a filename. Import the original ZIP normally. If you also hold independent evidence of the exact bodies fetched by Drive ID, import `ai-studio-drive-assets.jsonl` as a separate file. Its first record is `{"ai_studio_drive_assets":{"container":"BLAKE3"}}`, with the BLAKE3 of the original ZIP. Each following record has `id` (the Drive file ID), `blob` (the body's BLAKE3), and `size` (the byte count).

The mapping is evidence beside the export. It adds neither a prompt nor an attachment body. An attachment on a prompt from that Takeout can use an accepted member of the same ZIP when its whole stored body matches the claimed hash and size. A separate Drive revision retains its own attachment sources. Several member names for the same body give one result. Different verified bodies stay separate candidates. The original messages, original member names, and ZIP member positions remain available. Without exact evidence and an accepted matching body, the attachment remains unavailable.

## Source clocks

Parsers keep each source time with its quality, its precision and any interval end the source declares. Whole epoch seconds and offset timestamps without fractions have second precision; fractional timestamps, epoch milliseconds and nanoseconds keep their subsecond instants. A missing or unreadable time has no instant and unknown quality. Capture observations and file times keep their own quality and never fill in a missing message time.

Where a format records events rather than a session creation time, the earliest record or activity time is the session's start, and says so. An OpenTelemetry span event keeps its start and end as an interval; its output message uses the call's start and records that choice with both original fields in `otel_span_clock`. Input history without message times stays unknown.

OpenTelemetry assigns a span to its explicit conversation, then checks the recorded parents in the same trace for a conversation. If none names one, the trace identifies the session. A GenAI span with the same trace and span IDs and the same content projects once. A conflicting copy remains evidence and does not add tool calls. The projected copy is chosen consistently from the recorded spans, independent of export order. An `execute_tool` span records a tool call with its source start time and a paired result with its source end time, when present. Only an explicit successful status establishes success.

Gemini activity times keep their original text and zone. Explicit offsets are resolved without the host's time zone. Ambiguous zone abbreviations stay unknown. A Takeout reply includes the complete body cell, including nested markup. The sibling caption or the conversation anchor directly after the body supplies the conversation ID. If the links disagree, the entry keeps its own session.

AI Studio chunk times belong to the chunks. The Drive listing's file time is file metadata, separate from message times. Chunk parts keep their recorded order, including text, thoughts, code calls, results, and attachments. Chunk-level effects have no position in that array and appear after its leading prose. Adjacent text parts of the same kind join when their thought signatures are compatible.

## Capture status

`polylogue status` (CLI, MCP, HTTP and web) reports the source observations it can substantiate. Its report of what capture read is separate from the archive and index totals. A walk reports its roots, timestamp and accessible, absent, unavailable and incomplete scopes. Its discovery counts reflect matching files seen on the walk. The Drive collector reports whether a credential is missing and how many revision bodies Drive declined to serve in its recorded scope. Missing or unreadable observation state is explicit. None of these observations is a provider-wide inventory.

The capture status design also includes:
- **per origin:** state (`live`, `not authorized`, `no parser yet`), newest input time, input and session counts, and refusals;
- **per root:** the file classes with their reasons and counts, from the last file walk;
- **side files:** per origin and kind, linked to their sessions or not;
- **hooks:** per harness and event, whether it is wired and whether events arrived recently;
- **extension:** the native-messaging host manifest present and pointing at this binary; per provider, the last capture and its state; running provider imports;
- **Drive:** token state, last change token, pending revisions;
- **imports:** packages imported and paths refused by the last import;
- **field accounting:** `unused` paths per origin and parser version ([archive.md](archive.md#parsing)).

Its figures and verdicts use the shared status format of [command-surface](https://github.com/Sinity/polylogue-sinex-common/blob/master/crates/command-surface/README.md); the rest of status is in [operations.md](operations.md#status). The health report raises an item for every non-empty `unrecognized` class, every refusal, every unwired hook event, and every origin silent for longer than its own usual gap. Status reads the latest daemon observations. A status request does not initiate a filesystem walk or contact a provider.
