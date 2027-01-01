# Query

Start with the kind of result you want. A word like `chrono` finds sessions. Start with `messages` to see who wrote something, or `tool_calls` to see what ran. Quote the selection so your shell passes filters and pipes to Polylogue together.

Try these from the [Morrow demo directory](../README.md#a-tour-on-the-morrow-archive) with its daemon running.

```sh
polylogue --archive ./archive 'messages where written_by:human chrono'
polylogue --archive ./archive 'tool_calls where outcome:error | fields command,exit_code,block'
```

The first query finds the human decision to use chrono. The second separates two failures. An early `cargo test` exited with 101. A later `cargo clippy -- -D warnings` exited with 1 in another session. Follow the [block reference](reading.md#trace) to see the evidence for one call.

Use [defaults](#defaults) to understand which sessions are included, [paging](#paging) to continue a list and [deadlines](#deadlines) to tell a partial answer from an empty one. Reports, briefs, watches and facets use the same query language.

Designs not built are in [unbuilt.md](unbuilt.md#query-language).

The grammar, its spelling, the AST's three-valued semantics, time expressions, the logical day and the cursor type are shared with Sinex and owned by the common [`query-language`](https://github.com/Sinity/polylogue-sinex-common/blob/master/crates/query-language/README.md) crate, whose tests run against Polylogue's catalog. How a line is read, verbs, chains and exit codes are [interfaces.md](interfaces.md); queries, runs, saved queries, saved results and watches are [saved-queries.md](saved-queries.md); text and semantic search are [search.md](search.md); references are [references.md](references.md); measures are [measures.md](measures.md); queries that mix Polylogue and Sinex data are [primary-mode.md](primary-mode.md#cross-system-queries).

## Selections

A selection is the first argument of a line and says which rows the verbs after it act on. It is always one shell argument; which form a first word is, and in what order the forms are tried, is [interfaces.md](interfaces.md#the-first-word). A selection is one of:

- **a quoted query** in the language on this page, transforms included: `polylogue 'repo:polylogue since:7d'`, `polylogue 'tool_calls where outcome:error | group by tool | count'`;
- **a reference** ([references.md](references.md#forms)): `polylogue codex:019d0f2a read`, a bare ID prefix, a pasted provider URL, `annotation:<id>`, `query:NAME`, `result:<id>`, `run:<id>`, `role:NAME`;
- **a reserved word**: `latest`, `self` or `here` ([references.md](references.md#reserved-words));
- **a row number or range** on a terminal, such as `@3`, `@2-5` or `@all` ([terminal.md](terminal.md#row-numbers));
- **a saved query name** as the whole selection, your own first, then the built-in ones: `polylogue waiting` runs `query:waiting`, and so does `{"selection": "waiting"}` over MCP ([saved-queries.md](saved-queries.md#built-in-saved-queries));
- **a unit name** as the first word: `polylogue tool_calls` lists every tool call, with the unit's defaults;
- **a single plain word**, which searches for that word in prose and tool input and output, ranked: `polylogue chrono` is the search for "chrono", and its footer says `searched the word "chrono"` ([search.md](search.md#the-plain-word));
- **`-`**: references read from standard input, one per line, so `grep`, `fzf` and `xargs` compose (`polylogue 'tool_calls where outcome:error' --fields id`, cut with `head`, then piped into `polylogue - read`).

A reference alone drops the query defaults, because it names exactly that thing; how short a reference may be typed and how replies print it is [references.md](references.md#forms).

## Principles

- **One expressive language instead of small features.** No surface re-implements filtering, totals or paging; a new need is met by the language or a transform, not by a command.
- **Unknown is not zero; scopes are strict.** An unknown value matches neither a condition nor its `NOT`. A query never widens itself, and never falls back to searching its own text.
- **No arbitrary limits.** Page sizes are defaults, deadlines can be lifted by any caller, and nothing truncates a valid reply.
- **Discoverable without shrinking the language.** `--explain`, `read_as`, completion and runnable corrections teach the language; every string an agent might pass returns rows, a refusal with a correction, or a typed error.
- **Agents are callers like the operator,** with the same powers, deadlines and replies.

## Grammar

Polylogue uses the shared grammar. The shapes it accepts:

```
[UNIT [where CONDITIONS]] [with ATTACHED] [| TRANSFORM]...    tool_calls where outcome:error | group by session | count
CONDITIONS [with ATTACHED] [| TRANSFORM]...                   origin:codex since:7d with messages(id,role)[last:1]
SESSION-CONDITIONS | UNIT [where CONDITIONS] [| TRANSFORM]... tag:project:morrow | tool_calls where action:shell
```

- Conditions side by side are AND; parentheses group everywhere; without a unit, the unit is `sessions`.
- **Atoms:** `field:value`; `field OP scalar`; `field between A and B`; `field in PERIOD` (a time within a period: `at in last 2d`, `at in 2026-10`; a bare duration such as `at:2d` is refused for one); `field:(a|b)` on any field, a number, time or flag included; `field ~ "text"` (contains); a text term (bare word or `"phrase"`, `word*` prefix, see [search.md](search.md)); `exists UNIT(…)`; `count(UNIT [where …]) OP N`; `FIELD in (QUERY)`; `in:result:<id>`; `seq(step -> [next|within D] step …)`; `query:<hash>` or `query:NAME[(p=v,…)]`; `similar:TEXT`; a reference.
- **Values:** `word`, `"quoted"` with backslash escapes, `(a|b|c)`, `*` (names the field without restricting it and drops its default), `unknown`. A value written in a condition is a value whatever its case or quoting: `title:Unknown` and `title:"unknown"` look for the text "unknown" in the title. Only the lowercase keyword `unknown`, unquoted and alone, asks for a missing value: `title:unknown` is a session without a title.
- **Comparisons:** `> >= < <= = !=`; durations `ms s m h d w`; money `2.90` or `2.90usd`. An amount is read exactly from its decimal spelling into signed 64-bit nano-USD, half ties rounded away from zero; an amount outside that range is refused, never saturated. There is one spelling: the compact `field:>=N` is refused with `field >= N` as its suggestion.
- **Depth:** nesting has no limit. Parsing, binding, compiling and evaluation grow their stack as a query nests (`query_language::depth::deeper`), so a deep query is answered or refused for what it says. How many conditions AND or OR joins does not matter either, in one group or in groups of the same kind inside each other. SQLite sets one limit: it refuses a statement in which AND and OR alternate, each inside the other, some hundred levels deep. Two negations cancel, and a set inside a set adds its values. Saved-query expansion refuses a cycle and names the chain.

### Errors

Every query error carries `kind`, `message`, `position` (byte offset, shown with a caret), `suggestion` (a corrected query that runs as given, whenever one can be formed), `hint`, `candidates` (the matches of an ambiguous reference, or the known fields close to an unknown one) and `retryable`. Polylogue's error kinds and their exit codes are [interfaces.md](interfaces.md#exit-codes). An error found inside a saved query's body is reported at the position of its name, and its message names the position in the saved query's text. A unit or field that is part of the design but has no producer yet is refused `not_built`, never an empty result.

### References inside queries

A reference names exactly one thing and drops the reachability defaults (subagent, hidden, duplicate, active path) for that match. A query that is only an exact annotation revision (`annotation:01JB7Q2M@2`) reads the `annotations` unit, since the revision is one row; every other lone reference is a condition on the default unit. An ID-shaped word or unique prefix resolves to exactly one session or message, or is `not_found` or `ambiguous` naming the matches; it never silently becomes search text. A field condition on a session ID (`id:`, `parent:`, `root:` and the other session-reference fields) names at most one session: a prefix two share is `ambiguous`, and an ID no session has is a condition no row meets, so `sessions where id:X` answers `empty` (exit 1), its negation keeps every session, and a waiting listing on it keeps waiting until the session arrives. `self` is the calling session; `latest` is the most recently active main session that also meets the query's other session conditions (`repo:x latest` is the newest session in `x`), never the calling session; both resolve inside the query when it runs, so a saved query using them follows new sessions. Row numbers never reach a query: the command line resolves them to references first ([terminal.md](terminal.md#row-numbers)).

A lone `repo:NAME` or `cwd:PATH` filters sessions in a listing, a read or a brief. Its explanation shows the same query. Verbs that annotate a scope can still name the repository or directory itself.

## Units and fields

Each unit declares, once, its rows, key and identity, default filters, default order, search behaviour and relations (`session.`, `message.`, `call.`, `child.`, `next.`, `parent.`, `recipient.`). Each field declares its kind (match, substring, words, subtree, number, money, time, duration, bool, ref), its closed value set taken from the model's stored names (a condition on it compares the stored value, so the column's indexes serve it), its unknown word, a one-line help and the phrase `read_as` uses. Entity-reference fields declare their target independently of their storage unit. A raw provider ID or mixed-reference value has no fixed entity target. An ID list holds its list shape and declares only its members' target. `help units` and `help fields [UNIT]` page the declarations.

| Unit | Rows |
|---|---|
| `sessions` | logical sessions by default ([sessions.md](sessions.md#logical-sessions)); `physical:true` lists physical sessions |
| `messages`, `blocks`, `tool_calls`, `documents`, `events`, `session_links`, `turns`, `files` | as parsed ([sessions.md](sessions.md)); `session_links` are the links between sessions ([sessions.md](sessions.md#session-links)) |
| `attachments` | one image or file per original message block and attachment position, including files returned by tools |
| `pastes` | one recorded text entry per Claude Code prompt history event and slot |
| `drift` | one format change per field, parser version and kind of change in the [schema report](archive.md#format-drift) |
| `orders` | one row per instruction to a subagent, up to the next one ([sessions.md](sessions.md#orders)) |
| `annotations` | annotations ([annotations.md](annotations.md)) |
| `alternates` | alternates and their parts ([annotations.md](annotations.md#alternates)) |
| `deliveries` | deliveries ([agent-context.md](agent-context.md#deliveries)) |
| `feed` | the change feed as rows ([operations.md](operations.md#the-change-feed)) |
| `pages`, `slots` | current pages and the slots placed on them ([pages.md](pages.md)); a slot row is its annotation, so `read` and `withdraw` take it |
| `links` | every reference a current annotation makes to a target, with its role |
| `queries`, `runs`, `results` | queries and saved queries, runs and saved results ([saved-queries.md](saved-queries.md#query-objects)) |
| `import_jobs` | the provider imports the browser extension was asked to do ([extension.md](extension.md)) |
| `sources` | one row per configured or observed origin, with `name`, `state`, `reason`, `failed`, `files`, `bytes`, `newest`, `sessions`, `newest_active`, `unrecognized` and `roots` ([coverage](operations.md#status)). Try `polylogue sources` or `polylogue 'sources where state:stalled'`. |
| `prices` | model, effective date, rates and source for each price catalog row ([measures.md](measures.md#the-price-catalog)) |
| `live_intervals` | the intervals of each session's activity, wait and stall, with the event that closed each ([live-sessions.md](live-sessions.md)) |
| `processes` | harness processes |

A unit the build does not have is refused, with the units that exist, and completion does not offer it.

`import_jobs` (id, provider, changed_since, state, listed, captured, unchanged, failed, detail, created_at, updated_at, claimed_by) reads the archive's job rows, newest first. A turn for a web chat is a row of `deliveries`, whose `chat` is an object: provider, conversation, model, `submit` (false for a draft), state, claimed_by, detail, text, and attachments, the name, media type and size of each file the turn sends before its text. The field `chat_state` selects turns by where they stand; both are absent for another delivery. A job's or turn's state is computed from its events at the query's `now`, by the same rule the writer applies. A claim held past its lifetime (3 minutes without a report) reads as `waiting` for an import job and `queued` for a turn, or `outcome_unknown` once that turn may have been sent. Live import jobs and turns apply events in archive commit order, even when wall-clock times tie or move backward. Historical events use their recorded times and request IDs. `claimed_by` names the extension instance holding an unexpired claim. `detail` comes from the latest event. Import counts describe distinct conversations in the current listing. The browser keeps its own traversal checkpoint. Try `polylogue 'import_jobs where state:running'` or `polylogue 'deliveries where chat_state:awaiting_approval'`.

Use `polylogue help tool_calls` to see the fields of a call. For a monthly count, try `tool_calls where mcp_server:demo since:30d | group by tool | count`. A tool-name pattern is written `glob(tool, "mcp__demo*") = true`. A current session count can rule out a tool. For a possible match the time window still tests each call and its result, including a result that arrived after the window opened.

Raw tool-call failures are queryable as recorded outcomes: `tool_calls where outcome:error`. These rows report tool results without classifying a command as a verification check.

Field rules:

- **Session-field shorthand.** In a row query, a session field without `session.` means `session.<field>` when the row unit has no field of that name; `--explain` shows the full form.
- **`pastes`** reads `pastedContents` on session-bound Claude Code `prompt_history` events. `event` and `slot` identify an occurrence. Two slots with equal text count twice. `pastes | group by hash` groups exact UTF-8 bytes under `blake3:…` and provider-only keys under `claude-code:…`. A search word matches the recorded text. `pastes where state:hash_only` finds entries with only a cache key. Neither a key nor a repeated phrase identifies a transcript message. This query does not infer a paste from a marker, read cache files or recover entries from history without a session ID.
- **`drift`** reads the same changes as `dev schema unread`. Try `drift | group by origin` or `drift where kind:type_changed`. A search word matches the field path. The identity combines `origin`, `parse_version`, `record_kind`, `source_table`, `path` and `kind`. `coverage` reports parse completeness. `reason:maybe_optional` marks a field that stopped appearing in comparable complete records. No rows alone cannot establish complete coverage.
- **`alternates`** searches alternate text. `alternates where to_lang:pl` lists current Polish renderings. Add `current:false` for earlier revisions or use `alternates where withdrawn:true to_lang:pl` for withdrawals.
- **`attachments`** identifies each slot by `message`, the original zero-based `block` number and the zero-based `position` within it. A search word matches the file name. `size` is the stored body length when known, otherwise the stated byte count. Try `attachments where size:unknown` for missing lengths or `attachments where size = 0` for empty files. `availability` reports `present`, `unavailable` or `failed`. Use `availability:unknown` for missing or ambiguous evidence. `reason` gives the cause. `supplied_by` identifies uploads, model output and tool results ([attachment fields](sessions.md#attachments)). A slot uses the same import and capture evidence as a reading of its message. Open the message to request the bytes and check their integrity. Block numbers and sizes above the signed 64-bit range are displayed as decimal strings to preserve every digit.
- **`has:attachments`** selects messages and sessions with images or files attached directly or returned by a tool. A tool's separate file holding its full output does not count as an attachment.
- **String matching** is case-insensitive in every script (`Écho` matches `écho`), page names included. `title`, `path`, `command` and `input` match substrings; `output` and `thinking` match words; `cwd` matches subtrees (whole path components, case-sensitive, `_` and `%` literal, a trailing slash ignored, `/` matching every absolute path); everything else matches whole values.
- **Session tree fields** on `sessions`: `parent:X` (the sessions X links to as children), `root:X` and `depth` (the explicit lineage), `link:` (the kind or reason of an incoming link), `connected:X` (every session linked to X, in any direction) and `family:X` (X's parent and the parent's other children, never X; a mention is not a child). Each is a structure field and lifts the merging into logical sessions. From a subagent, `polylogue 'family:self'` lists its parent and its siblings.
- **`block` on `tool_calls`** gives the exact call site for `read --view trace`, even without a provider call ID. Use `tool_calls where outcome:error | fields tool,command,block` to copy a reference from each failed call.
- **`id` on `tool_calls` and `blocks`** is the row's own reference (`tool:SESSION#CALL`, `block:MESSAGE#N`), so a column of them can be cited or read; a call recorded without a call ID has none. `session` names the session.
- **Two models in one session** match either; `group by model` counts the session under each.
- `harness` names Claude Code or the originating client recorded by a Codex thread’s own headers. An absent or conflicting client is unknown. Use `origin` for the provider.
- **Counts and content fields** include `repo` and `project` on sessions and tool calls, `repo_basis` on sessions, `worked_in` and `work_basis` on messages, `started_in` on both sessions and messages ([places](measures.md#session-structure); `repo:unknown` where nothing says which repository a directory was; a tag `project:morrow` is matched by `tag:project:morrow`), `has:code` and `code_lang`, per-role counts (`human_words`, `model_words`, `thinking_messages`), and `time_quality` and `precision` on every time. Repository filters seek the recorded checkout directories and their descendants, then check the repository at the time of each record. A nested checkout can therefore match a different repository from its parent.
- **Live and open fields on sessions:** `running`, `waiting`, `live_rank`, `live_since` and `last_event_at` ([session-control.md](session-control.md)); `ends_open` (an unanswered prompt, an unfinished tool call, an open todo or handoff, a partial outcome); `triage_score` ([saved-queries.md](saved-queries.md#built-in-saved-queries)).
- **Triage contributions:** `unrecovered_failures`, `failure_streak`, `outlier`, `corrections` and `open_items` expose the facts summed by `triage_score`; `unrecovered_failures` counts commands whose latest run failed, a command being recovered only by a later run of it that passed. `corrections` and `open_items` count annotations about the session or anything inside it: a message, a block, a tool call, or a span of a message or block. The outlier comparison uses the same repository's preceding 30 days, excluding future sessions. A `triaged` tag suppresses the score only while it is newer than the session's activity.
- **Cost fields:** every assistant message carries its cost and its tokens per token kind; sessions carry `cost` (their own responses) and `cost_with_parents` (what the session shows, inherited responses included) ([measures.md](measures.md#cost-and-usage)). A day's usage or one model's responses are queries over these: `polylogue 'messages where role:assistant model:gpt-5 since:today'`.
- **`month_day`** on every timed unit (`11-09`) selects one logical day of the year across years, using the request's day zone and day start: `polylogue 'sessions where month_day:11-09'`. A sequence number in `feed` is a position, not a date.
- **Annotation fields**, on `annotations`: `kind`, `key`, `value`, `author` (`operator`, `unattributed`, a session ID), `agent`, `via`, `about`, `current`, `conflict`, `withdrawn`, `judged`, `on` (a comparison's dimension), `applies`, `answered` (a question with a current reply), `open` (a question, goal or problem whose work is open), `request` (the request that wrote it, for the undo line of a many-row write), `root` (its first revision, so `root:X withdrawn:*` is a note's history) `links_to` (what links to a reference), `scope` (what it belongs to: `scope:study:NAME`), `rests_on` and `basis_of` (what was built on a reference, and what a record was built on, through any number of steps) and `standing` (whether it still stands, see [studies.md](studies.md)). On sessions and other units with a title or tags: `tag:<name>[:<value>]`, `title:`, `hidden:`. Grain is strict: an annotation about a session never matches its messages.
- **Page fields** on `pages`: `name`, `reference` (`page:NAME`), `title`, `layout`, `template`, `brief`, `shows` (a reference a slot shows), `slots` (a count), `last_change` (the newest write of the page record or one of its slots), `root` (the first revision of the page record, which stored references hold) and `author`. On `slots`: `id`, `reference` and `root` (the slot's annotation), `page` (the page's name), `parent` (the heading slot it sits under), `pos`, `mode` (`current` or `fixed`), `form`, `shows`, `shows_kind` (the kind of target), `heading`, `is_query`, `query` (the live or kept query), `author` and `created_at`. A page a slot or a link names prints by the page's current name; the stored reference holds its root, so a rename changes what prints and nothing stored. `polylogue 'pages where shows:codex:019d0f2a'` lists the pages that place a session; `polylogue 'pages where "zone change"'` matches page titles ([pages.md](pages.md#finding-pages)).
- **What links to a thing.** Every link of a current annotation to a target, with its role, is a row of the unit `links` (columns `record`, `record_kind`, `role`, `target`, `target_kind`, `page`, `author` and `at`; roles `about`, `evidence`, `mentions`, `cites`, `embeds`, `slot_of`, …): `polylogue 'links where target:codex:019d0f2a role:cites'`. `page` names the pages that place the link's record: the page itself for a page record, a slot's page, and the pages whose slots show the record. The `revises` and `withdraws` links are the revision graph, which decides which annotations are current, and are not rows.
- **`applies:REF`** on method annotations is computed: `applicable`, `not_applicable` or `unassessed` for the scope REF names ([annotations.md](annotations.md#memory)).
- **`since:seen`** matches sessions, annotations and feed changes after this reader's mark on their target ([reading.md](reading.md#ranges)). A feed annotation change uses the mark on its annotation family. A feed session change or removal uses the mark on its session. Rows without a mark still match.
- **Query fields** on `queries`: `name` (set on saved queries) and `saved_at`.
- **Alternate fields:** `alternate:true` includes alternate text into text search; `lang:<code>` matches alternate parts in that language and the messages they render.
- **Names shared with Sinex** retain their meaning per product: `seen_by:` is Polylogue's as-of field, and Sinex's "as of" is a different concept. Polylogue does not store historical query membership at earlier read positions: `| as of POSITION|TIME` replies `not_yet_available`. `seen_by:` selects records received by then (annotations by their authored `created_at`, [annotations.md](annotations.md#reading)), read with current parsers and prices.

Readings that are queries rather than views, and the rule that a session a word search finds is read from the hit its listing shows, are listed in [reading.md](reading.md#views).

## Defaults

Each unit binds its default filters once, when its source is bound (a unit, `query:…` or `result:<id>`). A default is dropped only by a top-level AND condition on its field, or by `F:*`; a condition under OR, NOT, `exists`, `seq` or a saved query never drops one. After binding, everything further only narrows. A saved relation binds the unit's defaults by its own top-level conditions wherever it stands. As the source, or as a top-level condition, it stands in for the unit's defaults, so the caller's conditions only narrow it, written inline or in a `| where` straight after it: neither `query:x hidden:*` nor `query:x | where hidden:*` can show a session `x` hid. A field whose value is unknown, such as `active` for a message whose path is unknown, matches neither `active:true` nor `active:false`; `active:unknown` names it. A row shows no value for an unknown field (a stored `unknown` author or call outcome included), and a projection, sort or grouping reads it as the condition does: `| fields written_by | where written_by:unknown` keeps the rows `written_by:unknown` selects, and an open call groups under `pending`.

| Unit | Default |
|---|---|
| `sessions` | Continuations, subagents and forks merge into their logical root. Measures include the whole logical session. A top-level `physical:true`, `kind:`, `id:` or structure field, or a reference, lifts that grouping. A top-level `source:` or a reference can include sessions known only from events. |
| listings and search over every unit with a session | not `hidden`; measures and population counts include hidden sessions and say how many |
| `messages`, `blocks`, `attachments`, `tool_calls` | not duplicate copies; on the active path, or path unknown |
| `tool_calls` | a code cell whose commands are counted is excluded: its commands are the script-run calls recorded after the cell's call and before its result; a cell without a result counts itself |
| `annotations` | current and not withdrawn; withdrawal records and read marks stay out unless `kind:` explicitly selects them |
| `alternates` | current and not withdrawn; `current:`, `root:` or `withdrawn:` selects revision history |
| `feed` | read marks stay out unless `annotation_kind:` explicitly selects them |

`queries where name:*` selects named queries; unnamed queries remain available in `queries` without that condition.

A reference drops the reachability defaults for its own match. A group or sort key naming a field leaves its default in place. Rows included because their path is unknown are counted in `notes`. No default concerns deletion, because Polylogue has none ([architecture.md](architecture.md#deletion)). A footer names every default that removed rows ([terminal.md](terminal.md#footers-and-next-lines)).

Session conditions match physical sessions before their matches merge into logical roots. `why` counts each condition on that physical population; the logical-session default separately shows the logical count against the physical count. A root with unresolved ancestry stands on its own until its original relationship evidence resolves it.
Different physical sessions can make one logical session match both `cwd:/a` and `NOT cwd:/a`. Use `physical:true` when comparing complementary populations of physical rows. A session's directories are the list of working directories it recorded, so `cwd:` is membership in a known list: a session that recorded none, such as a web chat, has the empty list, matches no `cwd:` condition and matches its `NOT`, and over physical sessions `cwd:/a` and `NOT cwd:/a` partition the rows. `repo:` is a single value instead: without repository metadata it is unknown, so neither `repo:x` nor `NOT repo:x` matches and `repo:unknown` does.

## Times

Time expressions (relative, calendar, natural-language dates, bounds, daylight-saving rules) and the logical day are the shared language's. Polylogue's use of them:

- Session-window bounds passed to measurement reads are rounded as time conditions round them (to the first whole millisecond at or after the bound), so a measure reads the messages inside the sessions it selects.
- A query resolves its times once, against one `now` and zone, recorded in `resolved`. A cursor carries them and a saved result records them; a saved query and a watch resolve them again on each run.
- Every time Polylogue reads carries `time_quality` and `precision` ([sessions.md](sessions.md#times)), in the closed sets shared with Sinex.
- A tool call without a result has no known end: `since:T` holds for it when it began at or after T and is otherwise unknown, so neither `since:T` nor its `NOT` keeps an unanswered call from before T.
- `since:` and `until:` in one AND ask for overlap with one window, whichever stored times they test (a session's `last_active` and `started`); a window whose start is not before its end holds no row.
- A tool call's `result_at` is the time of its result or completion notice. `reported_duration` is the harness's own duration in milliseconds, unknown when absent; it is separate from the elapsed `duration` of [measures](measures.md), which needs both times on one clock.
- **Coarse times.** A coarse or bounded time satisfies a time condition only when its whole period does, fails when none of its period does, and is otherwise `unknown`. A row whose time is unknown never matches a time condition, is counted in `notes`, and `group by day` puts it in an `unknown` group.
- A simple projection of a stored time keeps its source period for later comparisons, `between`, and `F:T` matches in the same pipeline, including after a rename. A computed time, such as `max(at)` after a grouping, is an instant compared with a written period as a stored time is: `last = 2026-10-01` is any time that day, `last <= 2026-10-01` includes it, `last > 2026-10-01` starts after it.
- Period groups (`day()`, `week()`, `month()`) follow the logical day, and each says `period: complete|partial`. Their labels are common's, the same as Sinex's: `2026-11-09`, the ISO week `2026-W46`, `2026-11`.
- Time columns in replies are RFC 3339 in the logical-day zone with its offset (`2026-11-09T09:12:00+01:00`), so tables show local clock times and the instant stays exact.
- `last_active` is the latest of the messages' known source times; on a logical session row it is the latest of its sessions' ([sessions.md](sessions.md#logical-sessions)), and `since:`/`until:` keep a logical session when one of its sessions overlaps the window. Its possible period is the maximum of their whole periods: a recorded period `[0,10)` and a point at 5 give `[5,10)`. Its source quality is known only when every possible latest message has that quality; a combination of different source qualities leaves the derived quality unknown. Calendar bounds are never inferred from the reader's zone.
- **Stored as columns.** Every time a condition tests is stored as its start in milliseconds, the exclusive end of its period, and its precision, on the row it belongs to (a session keeps `started` and `last_active` this way). An instant has no end; a second or a minute ends one second or one minute after it starts; a bounded time ends at its stated bound; a calendar grain without a bound has no known end, so a condition its start alone decides holds or fails (a day that begins after a window ends is outside it) and every other condition on it is unknown. `F:unknown` and `F:known` test whether the time is known at all: the rows `F:unknown` names are the rows every condition on `F` skips. A condition compares these columns and reads no stored content, and a query bound is rounded to the millisecond that decides the same comparison. A lower bound on the end of a period reads the starts from the bound less the longest stored period, which one index gives, so a time-bounded page seeks the time index instead of reading from the oldest row; a single very long period widens that range for every lower bound on its table.
- An order relation's `at when` and `at start` anchor the outer row at its start; `at end` anchors it at its end. The inner row retains its source period and start. `match.distance` is the signed time from that outer point to the inner start, in seconds. Coarse periods still have to satisfy the whole-period relation and window.
- An order condition chooses its nearest satisfying matching row by default. `pick first by E [asc|desc], …` chooses by explicit inner-row sort keys instead, with unknown values last and identity as the final tie-breaker; the outer row appears once, in its existing order. `abs(match.distance)` compares exact nanosecond distances between source times when choosing a time matching row; the public signed distance remains seconds. All operands of a condition read the relation entering it. After the complete predicate filters those rows, exactly one positive order condition in its top-level AND exposes its matching row; OR, NOT, and multiple positive order conditions preserve the input matching row namespace.

## Related rows and transforms

What a query can say beyond conditions on one unit: conditions over related rows, transforms after `|`, attached rows and combining queries. The query language itself is the shared one; Polylogue's units, fields and defaults are above.

### Conditions over related rows

- `exists child(C)`: one child satisfies all of C; three-valued. `exists child()` is true when any related child exists, and false when there is none.
- `count(UNIT [where C]) OP N`: a count is always known, so it and its `NOT` partition the rows.
- `FIELD in (QUERY | group by F)`: the value is one of the other query's grouped values of the same type.
- `seq(A -> [next] B -> [within 5m] C)`: tool calls in session order. Matches are the earliest non-overlapping; a step's own conditions narrow before matches are chosen; `within` needs both times, the later strictly after; `| matches` returns each match as rows.

### Transforms

A transform is a step after `|` inside a query. Transforms apply in the order written; `help transforms` lists them:

- `sort by F [asc|desc], …`: unknowns last in either direction; row identity is the final tie-break. A sort by the unit's own order key continues in the unit's order, forwards or backwards (messages at the same time keep, or reverse, their session order). `sort by random[(seed)]` carries its seed in the cursor.
- `group by K1, K2 | count` or `| agg …`: keys are fields and `day()`, `week()`, `month()`. Group keys and `min` or `max` of a reference retain that field's reference metadata. The group or summary has its own row identity and no entity target. Computed aggregate values carry no entity reference.
- Token sums and averages over sessions and turns report `partial_FIELD` for non-null row totals missing that component on some own model responses. A wholly unknown total contributes to `unknown_FIELD` instead. Independent usage reports and estimates are separate from response totals. A prompt or an item with no known response boundary is not a response.
- `agg count(), sum(E), avg(E), min(E), max(E), pNN(E), count_distinct(E), histogram(E), corr(E, F), covered(start, end), share(C)`: expressions are evaluated at the input row's grain; unknown and partial values are reported as `unknown_F` and `partial_F`, a total or average of costs that leaves out responses without a price counts them as `unpriced_F` and reads as a lower bound (`≥ $1.50 (3 unpriced)`), values not yet derived as `pending_F`, and tool time over calls without a timestamp as `unmeasured_calls_F`; a `sum` over no rows is 0, and a `sum` whose members are all unknown stays unknown; percentiles are nearest-rank. `covered` measures the union of intervals, so overlap is counted once. `histogram` returns ordered JSON bins with `value` and `count`; `corr` is Pearson correlation over complete known pairs and stays unknown for fewer than two pairs or constant input. A numeric total or average is unknown only when it has no known inputs; a nonfinite total over known inputs fails rather than returning unknown. Money is integer nano-USD through every condition, expression and aggregate. An amount scaled by a fraction and an average amount round once to the nano-USD, with half ties away from zero. A money sum checks the 64-bit range on the final total, and an average can fit even when that sum would overflow. Replies carry an amount as its exact decimal dollars (`0.000123456`), and a saved result reads them back exactly. Default and explicit field selections carry the same kinds, including turn cost, latency and booleans. Arithmetic preserves dimensions; division by zero and operations on unknown inputs stay unknown.
- `share(C)` is the part of the rows for which the condition C holds, among the rows where C is known. `share_low` and `share_high` beside it are its bounds with every unknown row counted as false, then as true, and `share_unknown` counts those rows; with `share(C) as NAME` they are `NAME_low`, `NAME_high` and `NAME_unknown`. C combines field conditions with `AND`, `OR` and `NOT`. `polylogue 'tool_calls where since:7d | group by tool | agg count(), share(outcome:error)'` gives each tool's failure rate and how sure it is.
- `text(E)` treats a string value as plain text and clears entity-reference metadata. It propagates unknown values and refuses numbers, times, booleans, lists and objects; a JSON string is decoded as a string. Natural `FIELD:value` matching follows the bound field kind after field selection: plain text uses Unicode lowercase substring matching with accents preserved, references and exact fields use equality, and paths respect whole-component boundaries. Explicit `=` remains equality.
- `| where C` straight after the source narrows its selection as one conjunction with it: `A | where B` selects, ranks and marks snippets as `A B` does, and binds the unit's defaults as `A B` does: a condition that sets a default aside (one that names a session, `hidden:`, a kind) does so in such a stage as in the source. It stays a separate step where the conjunction would mean something else: beside an order condition or `latest`, or with a later `| matches`; and a `| where` after any other stage (a sort, a cut, a projection, a grouping) filters the rows that stage produced and leaves the defaults as the selection bound them. `| where C` after grouping filters groups. Field selection, filtering, sorting, row selection, grouping and aggregation execute at their written relation boundaries. An output alias may use any accepted name, including `_pk`; internal row keys and ordering slots occupy a separate namespace.
- `| group by K | first N` returns the first N input rows of each stored group, in the input order. It and `| group by K | agg …` read the grouping's input rows once. A key join returns every matching pair, with the right-hand columns under `match.`. When a single summary joins to ordinary rows, the pairs are rows too. An order condition returns an outer row once and exposes its nearest satisfying matching row under `match.` when it is the one positive order condition in the predicate's top-level AND; `OR`, `NOT` and several order conditions preserve the input `match.` namespace ([query.md](query.md#times)).
- `limit N`, `offset N` are selections and change the query; there is no maximum. They are not the page size (`--page-size`, [Paging](query.md#paging)).
- **Sorts and cuts are how the selection is read.** `sort`, `limit`, `first` and `offset` stages that directly follow a selection of stored rows reorder or cut its rows without changing what a row is, so they are read as a page is: the selection's keys in the order asked for, then only the rows the cut keeps. A sort by the unit's own order key, in either direction, reads the index that holds that order and stops at the cut; any other sort orders the keys and reads the kept rows. A word search under a cut runs by its search plans. Several cuts compose (`limit 9 | limit 3` is `limit 3`; `limit 5 | offset 2` is `offset 2 | limit 3`), the last sort before the first cut is the order, and a `fields` stage among them runs on the rows the cuts keep. A sort after a cut orders the cut rows and is a stage like any other, as is a sort that follows a `fields` stage, whose columns it may name. Every spelling of the same cut costs the same. One `fields` stage beside them that names only fields of the unit means what `--fields` means: it reads a page of rows, not the whole selection.
- `sample N [seed S] [within F]` keeps N rows drawn at random, or N for each value of F. It is `sort by random(S) | limit N` (or `| group by F | first N`) and reads as that. Each row's place depends only on the row and the seed, so the same line draws the same rows, a larger sample holds the smaller one, and a selection that has grown keeps most of its sample. Without `seed` the seed is 1. `polylogue 'sessions where repo:sinex | sample 20 seed 7' save` keeps a sample for blind comparison and judging ([judging.md](judging.md)).
- `diff (Q)` compares two answers of one unit row by row: `change` is `joined`, `left`, `changed` or `moved`, `changed_fields` names the columns whose values differ, and `old_rank` and `new_rank` give the places. When an answer repeats a row, including a pair from a join, the first copy is compared with the first copy on the other side, then the second with the second, and so on. Extra copies join or leave. Saved groups compare by their recorded grouping fields. Saving a projection that omits any grouping field leaves the saved rows without a comparable key. A saved row without a recorded identity or grouping fields can be paged, but cannot be compared, including as either side of a join. Between saved results it also says which prices, wordings and derivations differ ([studies.md](studies.md#comparing-results)).
- `distinct` removes repeated row identities. Saved positions distinguish copies for paging and limits, but do not make a repeated session or pair distinct. A field selection changes visible fields while preserving row identity, so equal selected values from different rows remain separate.
- `matches` carries the entering row's visible columns under `parent.` with their types and reference metadata; projected aliases retain their names. Its matched child fields are under `step.`. Parent rows stay in their entering order, followed by each parent's match and step order.
- `| UNIT [where C]` returns rows of another unit within the matched sessions; `fields a,b` projects columns (`--fields` on the command line).
- **The listing's `fields` either name every column or add to the unit's own.** `--fields id,title` (the `fields` argument over MCP and HTTP) shows exactly those. Written with `+` on every name, `--fields +messages,+cost`, it keeps the unit's own columns and adds each named field where the unit has one of that name, after them; a name the unit lacks, already shows, or an attached list has is left out without a refusal. That is the form for a caller that does not know the unit before the reply: a single plain word is a sessions search by the first-word rule, and the same request over another unit still answers. A list that mixes the two forms is refused. The sessions unit's own columns do not include message count or cost: a column `messages` would take the name of the attached `messages` list, and cost is read per listed session.
- `| measure WHAT` hands the selection to a measure ([measures.md](measures.md)); it is the last transform.
- Any other transform is refused.

The compiler carries each relation's ordered output declarations with their SQL
slots and source evidence. A projected alias can share a name with a private
coordinate without changing row identity. A kept result can retain native row
identities while exposing only the values it captured. Empty results still
carry the declared columns in order.

### Attached rows

`QUERY with messages(id, role, text)[role:assistant, last:2], tool_calls(…)` returns each parent row with one list per child spec. Inside the brackets, conditions filter first, then `first:` and `last:` take that many per parent in the child's order. An empty field list, `with messages()`, attaches the child unit's own columns. A page's attached rows are read in one statement per child spec over that page's parents. Attaching never changes which parents are returned. A parent row repeated by a join carries the same list on each copy, and a column named like an attached list (`fields title as messages`) is refused. There is no page-wide ceiling, and attached text is never cut.

To follow a decision from earlier wording, try
`annotations where kind:decision current:* value:parser with links(record,role,target,record_value)`.
The hit stays at its exact revision. For that revision and each reachable
non-withdrawn revision, the list gives current replies, challenges, corrections,
qualifications, support, revisions and withdrawals that name it exactly.
Each `record` names the revision making the link, and `target` is the revision
it actually names. Ask for `record_value` to read what the writer said in
that revision. It is omitted by default. Several branches can stand at once.
A challenge leaves the decision in place. A `seen_by:` cutoff applies to this
traversal too. Try [comparing the evidence before and after a challenge](saved-queries.md#what-changed-if-the-count-stayed-the-same).

### Combining queries

- `Q | union (R)`, `| intersect (R)` and `| except (R)` combine two queries of the same unit; `| fuse (R)` adds R's order as one more ranking without adding rows.
- A chain containing `| fuse` or a ranked operand is one reciprocal-rank fusion over all original operands ([search.md](search.md#fusion)); an unranked operand contributes its captured order. A fuse operand's ranks are taken over its full input before membership restriction. Values come from the first membership operand that supplies a row; compatible stored representations are converted to the output column's units. A member without an optional matching row has unknown matching row values and coordinates. `found_in` names the membership lists that ranked it. Unranked unions remove duplicate identities and order by identity. `intersect` and `except` follow the left order.
- Grains must match; a mismatch is `invalid_query` suggesting the explicit lift (`| sessions`). Set operands with selected fields require compatible field declarations, including reference targets; a reference and `text(reference)` need the same explicit field selection on both sides. Combining applies before a terminal aggregate.

## Reading a query back

- `--explain` on a line ([terminal.md](terminal.md#explain)) compiles the selection without reading rows and returns the parsed query with spans; the defaults applied and which conditions dropped them; units; definitions; resolved times; the ranking in effect (none, relevance, similarity, fused, and which lists); `query:<hash>`; and `read_as`, the selection description in the program. With `--json` the reply also carries the compiled plan.
- `--why`, a listing option, also counts within the aggregate deadline: first each default the unit applied, as `{clause, matches, of}` where `clause` names the conditions that lift it and `matches of of` is the rows it retains of the rows without it; then per condition `{clause, group, matches, of, hint}`, nested by OR, NOT and parenthesis group, with no limit on entries; for a ranked reply, each session row's rank in each list and its contribution. For an empty reply it adds the nearest relaxation: the time bound that would let rows in, the closed-set values present, the closest field values. The counts run after the page, like the optional exact count: one the deadline stops is `null` (unknown, never zero), the page is kept, and a note gives the line that runs them with `--deadline none`.
- Listings carry `read_as` from the same bound query as the explanation program. A single word names the searched unit and word. A single field match adds the catalog phrase where declared. Compound predicates retain the original operators and grouping.
- `--plan` and `--run` are refused. SQLite can merge stages and supplies no per-stage estimates. Counting each intermediate relation would execute different queries. Use `--explain` for the plan or `--why` for condition counts.
- On a semantic listing, `unknown.similar` is the count of selected rows without vectors. It is null when that count was deferred or skipped. Zero means all were ranked.
- `--explain` and completion never write, build, embed or call a model.

## Paging

A listing's answer counts what matched (`count`) and what the page shows (`shown`), and its `next` carries labelled ready calls: `next page`, and on a later page `previous page` and, unless that is already the first page, `first page`, then the `why` explanation from the first page (`explain these rows`, `explain from the first page`, or `without the explanation` when `why` is on), left out while the listing waits for rows. They retain the accepted request options. A page's native targets follow the order of its cells independently of the projected fields. Its zero-based `offset` plus the position on the page identifies a displayed occurrence. Search hits point at the message that supplied each snippet, keyed by position within the page. A reference-valued cell alone never makes a row actionable.

An explicit list of native references supplies its own order and count. Each occurrence is a separate row, including repeated references. Its cursor binds the ordered population and uses the occurrence number as its key. Only the current page needs projected values. Save, pick and other steps over the list accept the same occurrences in the same order; their unit only supplies the projection. Accepted occurrences are read back by address, so redefining a saved question they came from never changes them. A saved question that joins references with `OR` retains ordinary union semantics.

- **Four bounds stay apart.** Selection (`limit`, `[last:k]`) is in the query. The page size (`--page-size`) is how much travels now (default 20 sessions or 50 other rows, the same on every surface). A presentation budget (`--budget`) cuts display, never a figure's population. The deadline bounds execution.
- **Default order.** A unit's default order puts rows without a time after the dated ones. A page reads the dated rows and then the undated ones as two ordered parts, so one index on the time and the order's later terms serves both, in either direction, for sessions, messages and events; their first page and every continuation read only their own rows. Tool calls at the same time are ordered by their message ID and block position, which the time index does not hold, so a page sorts only the calls that share a time. `sort by at desc` is the default order read backwards, ties included.
- **Links between sessions have no time of their own**, so `session_links` reads in the order of their identity: parent, child, kind, `reason`, branch point, spawning call. A parent's links are listed together, and an index holds that order. To see recent lineage first, sort by the parent's activity, which sorts the links it reads.
- **Key first.** A page of a unit's rows is read in two steps: the selection's keys and order values are ordered and paged, then only the page's rows are read. Sorting and paging touch keys, never the columns of rows off the page.
- For tool-call queries, a named session resolves to one indexed session key.
- **Cursors** (`--cursor`) hold one row's total order key, which side of that row the page lies on, the row offset, the index instance, and the identity of the recorded run. The run holds the original query, a resolved clock, a random seed, the definitions and options, and the first page's read position. A continuation uses those recorded definitions and options. It checks that the index, read authority, and ranking context still agree, and skips the optional population count. A `similar:` ranking's cursor also holds the newest stored vector row its first page ranked by, and later pages rank by the vectors stored up to that row, so vectors the embedding fill stores between pages neither move rows nor refuse the cursor. Cursors are opaque and integrity-checked.
- **Continuing a query.** Each page starts from a sort key. Polylogue releases the read transaction between pages. Rows whose keys stay the same appear once as you read forward. If you sort by title and someone renames a session from Zebra to Apple after you pass A, you can miss it.
- **Changes between pages.** Check `notes` for "the archive changed since the first page". A session listing names changed sessions that now sort before the page, including changes to annotations or any member of a logical session. If none qualify, there is no warning. Other listings with mutable sort keys give a general warning. Fixed orders such as recorded message time need none. Restart for a fresh view or save the results first for a stable list.
- **Refusals.** An invalid seal or a cursor from another query gives `invalid_query`. After authentication with the archive key, an earlier index instance, an obsolete compiler version, missing ranked vectors, or a change in semantic ranking availability gives `stale_cursor`. A full-text query that can use relevance to select or order rows requires the same search publication. This includes applying a relevance-based cut before sorting by another field. A text search ordered directly by a stable field can continue at its key over the current publication. Restart the query to obtain a fresh cursor. Only the page size may change between pages.
- **A page goes both ways.** A page of rows carries `next`, the cursor of the page after it, and `previous`, the cursor of the page before it; either is used with the same request. The page read with `previous` ends just before the first row of the page that gave it, so going back shows the page that was shown, and it carries its own `previous` and `next`. `previous` is null on the first page. `offset` is the number of rows the listing showed before the page's first row (0 on the first page), counted as the pages were read: it is exact while the archive does not change between pages, and after a change it still says how many rows the pages before this one showed. A client can return to the previous listing page using its ready call alone. A paged measure is read forward only.
- A page may be empty and still carry a cursor; only a page without `next` is the end. An enumeration that must not change is saved first ([saved-queries.md](saved-queries.md#saved-results)), then paged.
- The optional [count](search.md#counts) is computed on the first page. Later pages report that run's observed count and `count_exact` from the same page, even if new rows arrive. The listing's `read_position.search` reports the publication of the page being served. Its `cursor` still names the archive and index counters used by the change feed.
- A listing that should wait for rows takes the line option `--wait D` ([interfaces.md](interfaces.md#steps)).
- On a terminal the pager requests each page as it consumes the last; elsewhere every page ends with the line or call that continues it ([terminal.md](terminal.md#output)).

## Deadlines

- Every request carries a deadline from its latency class ([operations.md](operations.md#latency-classes)). Deadlines are defaults for interactive display, not limits on what may be asked.
- **Any caller can lift the deadline,** agents included: `--deadline MS` or `--deadline none` on the command line, `deadline: null` over MCP and HTTP. No valid query is refused for time.
- A read past its deadline ends `timeout`, never `ok` with a partial page. The reply names the running transform and rows scanned, a narrower query when one exists ([operations.md](operations.md#writes-and-deadlines)), and the same query with the deadline lifted, unless the read ran a query that ranks its rows (by words or `similar:`), which without a deadline can rank its whole selection, or stopped before its query was lowered (waiting for a read connection), when what the retry would run is not known. Such a read is told to narrow to one session or a shorter time range instead. A command-line read that its own socket timeout stops offers the lifted line only when the line selects by references or row numbers or is a command, since it cannot tell whether a query, or a verb's usual rows, would rank. The command line prints that as a line to type: the options that were given and `--deadline none`, with no flag written at `false`, and a request ID only when the caller chose one (each invocation makes its own).
- A read stops within 100 ms when its deadline passes or its caller cancels or disconnects (MCP cancellation, a closed HTTP connection or socket, Ctrl-C); no abandoned read goes on running in the daemon.
- Waiting for vectors is part of the request's read, bounded by its deadline and cancellation ([the daemon's cache](operations.md#the-daemons-cache)).
- A read's deadline covers the whole read, from waiting for a read connection and opening it through the last statement. A deadline that passes before any statement runs ends the read the same way, past its deadline.
- Background work never blocks an interactive read; one read connection is reserved for latency-bound requests (hook briefs, `status`, completion) ([operations.md](operations.md#idle-and-steady-state-work)).

## Replies

For a CLI listing, check `outcome` first. A failed request has an `error`.
On success, `value.kind` is `listing` and **`value.reply` holds the page**.
The outer `shown` counts rows on this page. The total can be unknown or
a lower bound. Check `count_exact` before using it as a denominator.

Try paging through the two failures in [Morrow](../README.md#a-tour-on-the-morrow-archive).
Run this in the demo directory with its daemon running and `jq` available.

```sh
query='tool_calls where outcome:error'
first=$(polylogue --archive ./archive --json "$query" --page-size 1)
printf '%s\n' "$first" | jq '.value.reply | {count, count_exact, offset, rows, references}'

cursor=$(printf '%s\n' "$first" | jq -er '.value.reply.next')
second=$(polylogue --archive ./archive --json "$query" --page-size 1 --cursor "$cursor")
printf '%s\n' "$second" | jq '.value.reply | {offset, rows, references}'
```

The first page shows the call that exited with 101. The second shows the
one that exited with 1. Both belong to the same selection of two calls.
Keep the query unchanged when passing a cursor.

| Inside `value.reply` | How to use it |
| --- | --- |
| `unit`, `shape`, `columns`, `rows` | Read the column declarations even when the page is empty. A measure carries `measure` and `data` instead. |
| `references` | When present, `references[i]` identifies `rows[i]` on this page. A tool call gives a [block you can trace](reading.md#trace). Groups can have no native reference. |
| `count`, `count_exact` | A null count means unknown. A count with `count_exact: false` is a lower bound. |
| `offset`, `previous`, `next` | The number of rows before the page and the cursors for moving backward and forward. For [MCP](agents.md#next-calls), use the runnable calls in the outer `next` array. |
| `resolved`, `read_position` | Identify the query, run, time bounds and archive snapshot behind the answer. |
| `notes`, `incomplete` | Check the limits of the evidence before treating an absence as a finding. |

- `read_position.cursor` is the [change feed](operations.md#the-change-feed) position of the same snapshot as the numeric fields. Use it with `feed where after:POSITION` or `dev feed --after POSITION` to see later changes. It includes the authored commit identity when that counter is nonzero. A plain read position with a nonzero authored counter cannot establish the same history, so it replays the authored side.
- The document carries no outcome of its own: the reply's outcome ([terminal.md](terminal.md#output)) says `ok`, `empty` or `degraded`, and a measurement is the document with `measure` and `data` in place of the row fields. Errors are `{"outcome":"error","error":{…}}`. `positions` is filled only for cross-system replies ([primary-mode.md](primary-mode.md#cross-system-queries)).
- `origin:` takes the daemon's declared origins. An unknown value is refused with the known origins nearest first. The diagnostic for `near:` points to `similar:`; an unknown measurement is refused with the available measurements.
- `empty` comes only from a read that succeeded and matched nothing; a failure never produces `empty`. A paged reading with no matching rows says "no rows matched" and exits 1, as a streaming reading does.
- An `empty` first page names what emptied it. `emptied_by` lists each top-level condition whose removal alone gives rows, with the count of rows the other conditions keep; for `since:` it adds the latest time among those rows, and for `until:` the earliest, as the nearest bound that matches. The counts come from the plan the query already compiled, after the page and within its deadline; a count the deadline stops names nothing. When only removing two conditions together would give rows, the list is empty. `notes` carries the same in a sentence, and MCP and HTTP carry the same field.
- A reply assembled from parts (the two sides of a hybrid search, the lists fused in the brief of a search, cross-system parts) is `incomplete` if any part failed, naming each. The reply's notes name those parts first, then what explains the rows, as the text under a table does.
- `missing` lists, in plain sentences, the work the daemon has not finished that this reply depends on: files stored but not parsed yet, files being parsed again by an updated reader, sessions whose summaries are still being computed, texts not yet searchable, groups being recomputed after an upgrade. Each sentence names its count and, when known, the time left ("42,220 files are stored but not parsed yet; they are being parsed now, newest first (about 9 min left)"). The stored files not parsed yet are one sentence whatever their origins, and so are those with new lines not parsed yet; `status` lists them by origin ([operations](operations.md#status)). A pending summary counts only once its session has not changed for a few seconds (its newest activity, or the last background write to it): a live session is current as far as it has been written, so a running agent does not keep every reply degraded. `status` counts a summary left out this way once it falls due, even when nothing has committed since, and stays caught up while its snapshot is a few seconds behind the writer's latest commit. The brief at the start of a session leaves that session's own summary out. A reply with a list is `degraded`; when only new lines of files read before are missing, `notes` says so instead ([exit codes](interfaces.md#exit-codes)).
- **While the index is filled from empty** (a new archive or a rebuild, [architecture](architecture.md#one-path)), replies report the progress of the newest-first scan. For example, “the index is filling newest first and has reached files dated 2 Dec 2026 11:53 UTC, but results for any period may be incomplete (118,733 files left to parse)”. A file's modification time orders pending work but cannot bound the dates inside it. A listing, count or search can still miss a recent message in an older file. Before the first batch, the reply says it covers only the part indexed so far. A restart walks from the newest file again and skips work already committed. An `empty` answer becomes `degraded` with the note “nothing matched in the part of the archive indexed so far”. Files that failed to read and origins without a reader appear separately in [status](operations.md#status).
- When a named session cannot be found yet, `not_yet_available` identifies pending candidate inputs, chains and half-open byte ranges (`start..end`) when known. A path match before the first parse does not prove which sessions a file contains. A name with no identified candidate still gets the overall progress while other files remain unread.
- `unknown.unparsed_inputs` counts stored files the query's origins have no reader for yet; a reply that would be `empty` says so in `notes`.

## Facets

A facet count is `group by F | count` over the same filtered population as the reply, never the visible page, in two views: `scoped` (under the query) and `global` (under the defaults alone), with IDF and lift per value computed from the two (`| measure facets`, [measures.md](measures.md#sessions-work-and-comparison)). A facets request runs several in one read transaction, after the first page; a count past its deadline is reported deferred, never zero. Presentation is the web's ([web.md](web.md)).

## Acting on rows

A list of references keeps its order and repetitions. A query uses its own ordering and membership rules. A range opened as an address is one source, while a query over the range can select multiple messages. Verbs after the selection act on its resolved rows in order, including reading, briefing, notes, tags, judgments, saving and acts on live sessions ([interfaces.md](interfaces.md#verbs), [interfaces.md](interfaces.md#steps)). A write over several rows of a query needs `--all`, writes one annotation per row in one request, and reports the committed count with `query:<hash>` and its undo line; a reviewed population is named with `in:result:<id>`. There is no export verb, because writing out is `read --to`, and no delete verb, because Polylogue has no deletion.

## Read-only SQL

The JSON row reader rejects non-finite real numbers and text that is
not UTF-8. To inspect arbitrary bytes, select their hexadecimal encoding.

`polylogue dev sql STATEMENT` runs one read-only statement against the index with the archive files attached (`inputs`, `authored`, `queries`), through versioned views (`v1_sessions`, `v1_messages`, `v1_tool_calls`, `v1_links` and `v1_annotations`, whose `about` is a JSON array of the references in order): `polylogue dev sql 'select count(*) from v1_sessions'`. It is an escape hatch outside the language: a need met repeatedly only through `dev sql` is a gap in the language. Over MCP it is the `dev sql` operation of every tool ([agents.md](agents.md#mcp-server)).

`intervals where party:tool` selects individual calls. Use `session`,
`start` and `end` to narrow the results, and `coverage` to distinguish
completed intervals from missing or reversed clocks. An edit's `next_check`
names the next check starting after it finishes, as message ID and position.
Turns expose recorded `thinking_ms` and text length in Unicode characters
as `chars`. Unrecorded thinking time stays unknown.

On `turns`, request `source_errors` for the recorded error payloads. An explicit provider turn ID takes precedence over transcript position. Without it, the event follows its recorded message. The `errors` count covers failed tool calls only.
