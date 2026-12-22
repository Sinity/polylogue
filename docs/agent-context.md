# Agent context

How Polylogue packages context for an agent: the one `brief` verb and its forms, the brief for a directory that hooks inject at session start, the brief of a session (its takeover), of a search (its recall) and of a page (a context bundle), briefs for the operator, budgets, deliveries, and advisories. Briefs use the [trust rendering](agents.md#trust-rendering) of the agent pages and the shared [reading pipeline](reading.md); sending text to a session is `send` ([session-control.md](session-control.md#send)), and continuing a session's work in another harness is `resume --in` ([session-control.md](session-control.md#resume)).

## Brief

One verb packages context under a budget, and the selection's form, never its row count, chooses what is packaged. Help and completion describe the forms as "brief of a session: take it over" and "brief of a search: recall", and `polylogue help takeover` or `help recall` lands on `brief`.

| Line | Form | What is packaged |
|---|---|---|
| `polylogue brief` (`--cwd DIR` for another directory) | the brief for a directory | the operator's notes here, other agents working here now, open work, what recent sessions did, failing checks with no later pass, notices ([below](#the-brief-for-a-directory)) |
| `polylogue SESSION brief`, where SESSION is a session reference, `latest`, `self`, or a row number whose row is a session | the brief of a session: its takeover | goal, effective context, state, the last exchange, files touched, failed calls, what it left open and what was left out ([below](#the-brief-of-a-session)) |
| `polylogue 'WORDS' brief`, where the query holds only search words or quoted phrases (no field, unit or transform), a single plain word included | the brief of a search: its recall | what is already known: hits from several ranked searches fused, grouped by session, with their annotations and judgments, the operator's decisions first ([below](#the-brief-of-a-search)) |
| `polylogue page:NAME brief` | the brief of a page (not built yet: refused as unbuilt) | the page's contents view, open items and decision box, then its text with its citations and its slots' targets in budgeted depth; a page from the `bundle` template is a named context bundle ([pages.md](pages.md#pages-elsewhere)) |
| `polylogue SELECTION brief`, any other selection | the brief of selected archive rows | selected passages and references, associated operator decisions, findings and open issues, and the unjudged annotation count |

- **The first line of every brief names its form and its delivery**: `[polylogue takeover delivery:<id>: refs in entry map]`, and likewise `brief`, `session index` and `recall`. Three or more sessions named together get the session index. A session chosen by `latest`, `self` or a bare ID gets its takeover.
- **`--for SESSION`** names who will receive the brief, so what that session has already been delivered is left out. A context bundle will be built for its recipient the same way (a brief of a page is planned, not built): `polylogue page:release-context brief --for codex:019d0f2a`. **`--cwd DIR`** sets the directory of the first form and the ranking of the third (default the current directory). **`--budget N|none`** sets the budget ([Budgets](#budgets)). **`--to`** writes the brief to a destination such as a file ([reading.md](reading.md#formats-and-destinations)): `polylogue codex:019d0f2a brief --to brief.md`; `--to clipboard` is planned, not built.
- **`--for operator`** (not built yet) writes the brief for the operator to read rather than for a model ([Briefs for the operator](#briefs-for-the-operator)).
- **Briefs a caller asks for itself record no delivery**, on any surface, MCP included. The hooks' injected briefs (session start, a prompt naming an archived session, compaction) are deliveries once the hook has written them ([Deliveries](#deliveries)). Handing a brief to another session is `send`, and starting a briefed session in another harness is `resume --in`.
- Over MCP, `brief` is a step of every tool; with no selection it needs `cwd`:

```json
polylogue_read {"arguments": {"steps": [{"verb": "brief", "cwd": "/home/op/morrow"}]}}
polylogue_read {"arguments": {"selection": "codex:019d0f2a", "steps": [{"verb": "brief"}]}}
polylogue_read {"arguments": {"selection": "flaky attachment test", "steps": [{"verb": "brief"}]}}
polylogue_read {"arguments": {"selection": "page:release-context", "steps": [{"verb": "brief", "for": "codex:019d0f2a"}]}}
```

### What every brief holds

- passages as written, with the annotations on them and each one's author and judgment state;
- open questions and problems, and whatever a current annotation `blocks`;
- **contrary annotations:** current operator or operator-accepted agent annotations with a `challenges` or `corrects` link to an included item come before its text; other authors' contrary annotations are counted with references and the lines that read them, without their bodies;
- the repository state of the sessions it covers ("HEAD is N commits past <recorded commit>");
- **the left-out list**, last: what is whole, what is shortened, what can be read further and with which line, what was left out and why.

A brief for continuing work lets its recipient recover the goal, the constraints, the approaches already rejected, the current candidate, the limits of what is known and the next useful check.

**Fitting.**
- Figures (counts, totals) are computed over every candidate before fitting, so they do not depend on the budget.
- Candidate entries are fitted across all sections before any passage is expanded. Each entry carries its references and source outside a JSON-quoted source prefix, on a datamarked `┃` line. Useful first-line prefixes share the remaining space before further expansion in stable order; a last expansion is shortened on a UTF-8 boundary, with its quote closed. The left-out list counts whole, shortened and omitted candidates and names the lines that read them.
- A section whose read failed or ran past its deadline renders "not available (reason)", never "none".
- **Stable prefixes:** section order is fixed, items within a section are ordered by a stable key, and the skill file comes first, so a later delivery to the same session adds a difference and earlier text keeps its prompt-cache reuse.
- Large relevant documents are legitimate context; a table of contents is never mandatory.
- No model calls.

### The brief for a directory

`polylogue brief` packages what an agent starting work in a directory needs. The `SessionStart` hook (and Hermes's first `pre_llm_call`) injects it, by source:

| Source | Content |
|---|---|
| `startup`, `clear` | the brief for the payload's `cwd` |
| `resume` | what changed since the last session-start, resume or compaction delivery this session received with outcome `delivered` |
| `compact` | the session's own brief: every prompt its operator typed, verbatim while the budget holds them; otherwise the newest whole and the others shortened, each with the command that reads it; the latest todo list and plan; annotations on the session; failures not later fixed; what the compaction dropped ([sessions.md](sessions.md#compaction-boundaries)) |
| `fork` | nothing |

A directory with no recorded sessions says `No session is recorded for this directory: DIR.` This check uses the last recorded working directory before excluding the recipient and applying the delivery cutoff. Incomplete reads cannot establish absence.

**"Here" is the repository, not the directory:** the current directory, its repository root, every worktree sharing its Git directory, the project home, and every repository name recorded for sessions there. Sessions in sibling worktrees are labelled with their worktree.

An unanswered prompt is the last active message written by a human, excluding commands. An unfinished tool call is any active, nonduplicate call without a result. Session summaries, open items and resume selection use these same definitions.

**Sections, in order.** Each item carries its reference and its time in the logical-day zone, to the minute; each section names what it left out and the line that shows it. Built today: sections 1, 2, 3, 5, 6, 7, 13 and 16, and on `compact` every prompt the operator typed, after the skill file. Sections 4, 8, 9, 10, 11, 12, 14 and 15 are not built yet. Recent sessions are logical sessions: a subagent, fork, continuation or resume that worked here lists its root once, ordered by the logical session's latest activity, with its other sessions counted by kind (`with: 2 subagents`); an entry from a sibling worktree says `[worktree NAME]`. They carry their commits, pull requests, changed files, task, open state, latest request and last answer; a last answer that is one JSON object, or ends in a fenced `json` block holding one, prints its top-level scalar fields as `key: value` lines and the line that reads the rest. Their tool-call status is not built yet. After them come the recorded command durations and the checks that failed in a checkout here with no later pass there, from devkit's run history (`$XDG_STATE_HOME/devkit/runs.db`, read-only; never re-run). The header says whether the archive had caught up when the brief was made, what it had not caught up on, or that this was not read.

1. Header ([trust rendering](agents.md#trust-rendering)).
2. The skill file ([agents.md](agents.md)), on `startup`, `clear` and `compact` only.
3. **Annotations:** the operator's annotations and operator-accepted agent annotations (corrections, decisions, lessons, handoffs, problems, goals, questions, findings) scoped to the repository, the directory and the listed sessions. Unjudged agent, script and unattributed annotations are counted, with the query that lists them, and not inlined; judgment is what inlines them ([judging.md](judging.md)).
4. **Pages in full:** the text of pages here whose `brief` is `full` ([below](#pages-here)).
5. **Other agents working in this repository now** ([live sessions](live-sessions.md#live-state)): directory, live state and wait, task, uncommitted-edit count, last event; the caller left out; "⚠ 2 agents in this worktree" when a peer shares the worktree.
6. **Observed task claims here:** last-observed claims with no observed close or release, without an age cutoff. Their observation time and the unknown state of the outside tracker are labelled; Polylogue does not infer that the work is still active.
7. **Recent sessions**, newest first, until the budget is full: title; time and harness; tool-call status; commits, pull requests and files changed; the task it still holds open; the latest observed prose request with its recorded authorship and message reference, before the stored model reply; the first lines of the last model message, datamarked. After them, the recorded command durations of those sessions per time key (`| measure time` `commands`): calls timed from start to result, total and longest, with calls without a result counted apart.
8. **Plan and todo list** of the most recent session, as stored, with the reference of the tool call that set it.
9. **Claims** made here since the last brief, with author, judgment state and any check result.
10. **Methods that apply here:** method annotations whose conditions all hold in this repository (`applies:here` is `applicable`), each with its name and the line that reads it; unassessed ones are counted with the query that lists them ([annotations.md](annotations.md#memory)).
11. **Pages here:** the listing of pages here whose `brief` is `contents` ([below](#pages-here)).
12. **Open items here** ([measures.md](measures.md#catalog)): todo and plan items left open, sessions ending on an unanswered prompt, calls without results in ended sessions, with what later resolved any of them.
13. **Pending notices** addressed to this session or in its directory scope, without an age cutoff; any recorded outcome removes a notice, including an uncertain or failed send. Records with unknown scope or an older signal state are counted with the line that reads them; no global target or unsent state is inferred ([notices to sessions](session-control.md#notices-to-sessions)).
14. **Code may have moved:** "HEAD is N commits past <recorded commit>" or "<recorded commit> is not in HEAD's history".
15. **Machine section**, in primary mode only: read from a stored Sinex context under a 100 ms deadline, within a declared share of the budget. Standalone, the section is absent.
16. **Left out:** each group with the line that lists it.

### A compact directory brief

`polylogue --json brief --cwd DIR --compact --budget 512` returns a bounded list of recent session references with the archive read position and any missing coverage. It leaves conversation text and annotations to separate, scoped reads. The assistant can keep these references in the local interface and expand only the information the operator chose to send.

### Pages here

Not built yet: no page enters the brief for a directory today.

The pages that bear on a session are those whose `scope` links name this repository or directory, and those that name the session's role as a member ([pages.md](pages.md#members)). Agents use a page when it is in their scope or named to them. Each page's `brief` setting (`note --as page --brief full` when the page is made, or the `brief` key of its [working copy](page-working-copy.md#the-format); [pages.md](pages.md#pages-elsewhere)) decides how it enters the brief for a directory:

- **`full`**: the page's text goes in as section 4, after the operator's annotations and before recent sessions, with each paragraph's citations as footnotes and the [trust rendering](agents.md#trust-rendering) of authored text. Text an agent wrote follows the rule of section 3: an accepted revision is inlined, and where a later revision is proposed the accepted text is carried with `1 proposed change`; text with no accepted revision is counted with the line that reads the page. A page that does not fit the budget is given as its contents view plus the line that reads it whole (`polylogue page:polylogue/how-we-land read`).
- **`contents`** (the default): one line in the Pages here section (name, title, template, last change), followed by its open items, each with its reference, what changed on the page since this role last looked, `N sources changed` when cited sources changed ([page-text.md](page-text.md#when-a-source-changes)), and the line that reads the page's contents (`polylogue page:flaky-ci read --view contents`, planned, not built).
- **`off`**: the page is left out of the brief for a directory; `page:NAME brief` (planned, not built) will still give its own brief.

Where the recipient's role wrote text on a page here, the page's line also reports what became of it: `your 6 paragraphs on page:flaky-ci: 4 accepted, 1 rejected, 1 proposed` ([pages.md](pages.md#authorship-and-proposals)). Listed pages are ordered by their last change, newest first, and the budget decides how many are listed; the rest are counted with the query that lists them (`polylogue 'pages where scope:here'`). When no page matches, the block is absent.

**Latency.** Every form of `brief` replies within the brief latency class ([operations.md](operations.md#latency-classes)), at any directory (`/` and a directory nobody worked in included); the hook shares one 1.5 s deadline across Git observation, mailbox/permission requests and context, including connection. Multiple takeover requests share the remaining allowance; an expired deadline starts no further request. Delivery acknowledgements keep their separate 20 ms allowance.
- **Directory reads.** A brief uses one pinned reader for selection, titles, notes, bodies and the supplying position. The daemon checks queued receipts before opening that reader, including when the line already wrote an annotation. Recent work, repository names and observed claims use the latest working directory. Live peers may have recorded the directory at any time. The live section excludes hidden sessions and the receiver, then orders peers by state, newest hook event and session identity.
- **Recent references.** Compact briefs take up to eight references. A bounded scan in global activity order can prove the result when it finds nine matches. Otherwise the reader searches the directory ranges in the same order. Ties sort by origin and native ID ascending, with unknown activity last. Counting older work is separate and may time out after the references are ready. Broad directory metadata and exact counts can cost more than narrow reads.
- **Archive coverage.** A directory brief carries the read position it was made at and what that read was missing. It names known gaps or unmeasured coverage in the text sent to the harness. During the first index, committed recent sessions can appear while older sources are still waiting. The brief waits for neither older work nor the archive-wide parsing count.
- **Session summaries.** What a brief says about a session (its last model message, files changed, commits, pull requests, an unanswered prompt, an unfinished tool call) is composed when the brief is read, from the session's rows through their indexes, so metadata entries need no session-body read. Only fitted expansions read the summary, the latest active prose request that is not a duplicate, and the session's annotations; scoped annotations and pending notices likewise select metadata before reading their fitted bodies.
- **Deadline.** Compaction prompts and base annotation selection precede optional directory work. Sections stop a fifth of the remaining time, at most a second, before the request's deadline. A section that meets it is left out with reason `deadline`, the brief names it and the line that prints the whole brief (`polylogue brief --cwd ~/morrow --deadline none`), and the hook injects the sections that are ready. A deadline never yields an empty brief while a section has items.
- **Delivery off the reply path.** Preparing a brief writes nothing. The hook writes the text to its harness, then hands the daemon its receipt within 20 ms and exits; the receipt carries the delivery's record from the answer and enters the archive writer's queue without waiting for room, and the writer commits the delivery and its `delivered` outcome together, a repeated receipt once. It is recorded even when the hook has already exited. A `resume` or `compact` brief reads the recipient's latest delivered brief from the writer's pending receipts and committed rows, so a brief right after a delivery reports only what changed since.

Every session-start attempt except a fork records whether context was given in a `SessionContext` hook spool event. When none was given, it names the cause: an unreachable daemon, the archive path, timeout, refusal, unusable answer, exchange failure, a missing working directory, empty context or failed output. `polylogue 'events where kind:hook_session_context'` lists these events with their details. Status counts starts without context by cause since the last start given context, and names the earliest failure in that interval. A wrong archive path is reported as such, rather than as a stopped daemon. When a spool write fails, one native journal entry names the failed write ([capture](capture.md#hooks)).

Status counts delivery outcomes in the archive writer's pending deliveries. Shutdown stops producers and the writer finishes every accepted write before it stops ([operations](operations.md#the-daemon)).

On a whole-brief timeout, the hook injects one unreferenced line: "Polylogue context timed out; continue with the current task and local instructions." It exits 0. Nothing prepared was written, so no delivery is recorded; the failure line is no delivery either. A brief the hook wrote whose receipt never reached the daemon (the hook was killed, or the daemon was down) is not recorded: the next brief repeats what it held rather than leave out what may never have arrived.

The hook asks for the brief through `internal hook` with the payload's source, directory and session, so the recipient is the `--for` session.

### The brief of a session

A prompt (`UserPromptSubmit`, Gemini `BeforeAgent`, Hermes `pre_llm_call`) that contains session references gets the brief of those sessions injected. A reference is an origin-prefixed ID, a bare UUID (a session of each origin whose IDs are UUIDs) or a supported provider conversation URL. Unique prefixes and lookup through the reference parser ([references.md](references.md)) are not built yet.

- **Exact or nothing.** Plain words never trigger a lookup. A session not in the archive injects "session <ref> is not in the archive (yet)"; a provider URL not yet captured also names `polylogue import chatgpt` (or the provider's name). A session never receives its own takeover. Injecting the candidates of an ambiguous prefix is not built yet.
- **Lineage** (not built yet). A resumed or continued session is taken over through its newest successor, and the brief says so.
- **Prompt times.** The prompts section opens with `Times are in ZONE.`, naming the logical-day zone. Each prompt carries its stored message time with the offset at that instant, or `unknown time`, in session order even when the clock moves backward.

**Built today**, in order: a header (title, working directory, messages available, unjudged annotations by other authors, what it left open), the operator's notes on the session, each once, with any contrary note before the note it contradicts; every operator prompt, oldest first; the last model answer; then the entry map and the lines that read the session's dialogue and changes. Tool calls are left out.

**Content, in order** (the design; goal labels, effective context, files touched, failed tool calls and the provider link are not built yet):
1. **Goal:** the first prompt, verbatim, labelled with its `written_by`; a session an orchestrator started shows its first message as "written by <parent session>, not the operator".
2. **Effective context at the end:** read through the [context view](transcripts.md#the-context-view), so what precedes the last compaction appears as the compaction summary plus what the boundary kept.
3. **State:** latest todo and plan; what was left open (unanswered prompt, unfinished tool call, open todo, what it waits on, open questions); open claims with author and judgment state.
4. **Last exchange:** the last operator prompt and the last model message.
5. **Files touched**, most edited first, with branch, recorded commit and how far HEAD has moved.
6. **Annotations** on the session and its lineage.
7. **Failed tool calls** of the last exchange, by their recorded status.
8. **Provider link** for web-chat sessions, so an agent can point the operator at the conversation.
9. **Left out**, with the lines that read it (`polylogue codex:019d0f2a read --view dialogue`, `polylogue codex:019d0f2a read --view changes`, `polylogue codex:019d0f2a read --view context`).

**Several references in one prompt share one budget.** One or two sessions each get a full takeover, split evenly. Three or more inject an index: one line per session (title, harness, directory, last activity, open state, reference) and "`polylogue REF brief` for any of these"; the budget decides how many lines, and the rest are counted. This also bounds prompts that harnesses write themselves, without detecting them.

### The brief of a search

`polylogue 'WORDS' brief` replies to "what is already known that bears on this". It fuses ranked lists ([search.md](search.md#recall)): messages holding every word in prose, every word in tool output, similarity to the whole text when vectors exist, and the word hits in sessions of the `--cwd` directory once more.

- **What people wrote comes before what agents wrote about it.** The entries are messages, in two groups: messages a person submitted (`written_by: human`), then messages by agents and tool output, with the notes on the sessions found between the two (the operator's as they are; others' datamarked and labelled with their author and judgment). Within a group a message holding more of the distinct query words comes before one holding fewer, however often it repeats them, then the search's fused order ([search.md](search.md#recall)).
- **The prompt before a hit.** An agent restating what a person said outranks the person's own shorter message, and the lists of what people wrote need three words ([search.md](search.md#recall)). So for each hit an agent wrote, the brief reads back along its session to the last prompt a person submitted. When that prompt holds query words (two of them when the query has three or more) it is an entry of its own among what people wrote, found in "the prompt before a hit"; in any case it is shown as the turn before the agent's message.
- **Repeated quotations collapse to the earliest.** An agent's message that holds an earlier entry's matching passage word for word (the stretch with the query words, and six words in a row or more in common around it) is not shown: the earlier entry says in how many later messages its passage is repeated and names them. A person's message is always shown, whatever it quotes, since their own words may follow the quotation.
- **Each entry is a passage an agent can answer from,** in the [trust rendering](agents.md#trust-rendering): a source line with the message reference, its time, who wrote it, its session and title, the query words it holds and the lists that found it; then the part of the message that holds the most distinct query words (the whole message when it is short, else about 1,600 bytes around that part, and for what a person wrote up to 8,000 once every entry has its passage, with the byte range named), every line datamarked with `┃ `; and the turn before and the turn after it in its session (the nearest prose on each side, tool results and notices passed over), each with its own reference and writer. A hit found only in tool output shows the search's snippet of that output. There are no JSON lines.
- **Fitting.** Entries are taken on a short passage, in order, into half the room, so a long first message cannot crowd out the rest; then each grows to its passage, then to its neighbouring turns, then what people wrote to its longer passage, then each to its whole text, in order; what that leaves takes further entries on their short passage. Neighbouring turns are read only for entries the budget can show. The entry map counts whole, shortened and omitted messages and names the line that prints the brief without a budget.
- The reply states how it searched (indexes, hits, sessions, more) and counts unjudged agent annotations. Recall omits the recipient’s recorded continuation chain and harness-injected context. With vectors off and no exact hit it says so, in the words of [search.md](search.md#recall).
- It pages by cursor with no fixed cap. The next command retains the resolved directory, recipient and budget.
- The brief of a search is not injected at the first prompt; it is added there only when its precision on real first prompts is shown to help.
- The first page arrives within the brief latency class. The search runs from indexes; the brief then reads the bodies of the messages it found and of the turns around those it shows, never other message bodies.

### Briefs for the operator

`polylogue brief --for operator` (and `--for operator` on any form) writes the same brief for the operator to read in a terminal or the web rather than for a model to take in:
- no skill file, no trust header and no datamarking of quoted text; the wording addresses the operator, and items read as a list to act on;
- nothing is left out as already delivered, and no left-out list of agent context is printed; each shortened section ends with the line that reads it whole;
- unjudged agent annotations are listed, not only counted, each with its `judge` line, since the operator is who judges them; questions waiting on the operator and held web-chat turns come first, each with its `answer` line;
- no delivery is recorded.

## Budgets

A budget is a request field (`budget_tokens` on the socket, HTTP and MCP, `--budget N` on the CLI), with a default per form; the defaults are in [reading.md](reading.md#paging-and-budgets). They are product values, not settings, adjusted by measured exploration saved. The startup manual counts toward the budget and stays whole. The operator's prompts at compaction count too: when they do not fit, the newest stay whole, longer or older ones are shortened with the command that reads each, and the other sections keep a quarter of the room. If the required header cannot fit, the brief asks for a larger budget. The hook's brief of several sessions named in one prompt shares 10,000 tokens among them.

A missing budget uses the form's default. JSON `budget_tokens: null` or CLI `--budget none` lifts the token limit; a number, zero included, stays explicit. A budget too small for the required header, left-out list and one candidate entry is refused.

Each harness's inline cap is declared with its hooks. A brief larger than the cap is injected as whole sections up to the cap, then a line naming the line that prints the whole delivery (`polylogue delivery:01JD9K2P read`); the delivery stores every byte, and text is never silently cut.

## Deliveries

A **delivery** records each time prepared content is handed to a session or a person: the hooks' injected briefs, advisories, notices to sessions, sent messages, live-session acts, the first turn of a session Polylogue starts, and turns written into web chats. It is recorded only when the text is handed over or queued to be: a hook's brief or advisory from the hook's receipt after it wrote the text, so a brief prepared and never written leaves no row; a message or notice when its sender queues it for the mailbox; an act just before it is attempted, so an attempt whose outcome is lost stays visible. A delivery records:
- `delivery:<id>`; sender (`hook`, `notice`, `send`, `act`); event (`session_start`, `resume`, `compaction`, `session_brief`, `search_brief`, `signal`, `advice`, `message`, `notice`, `control`, `first_turn`);
- its computed author; recipient kind and reference (session, role instance, web conversation, or the operator when a brief names no recipient session; the operator has no reference); `cwd`;
- the delivered bytes, `refs`, `left_out` (each an `item` and its `reason`), `content_hash`, the read position it was prepared at (`read_position`), and its outcome events;
- for an act, the channel it chose when it was accepted (`protocol`, `hook`, `resume`, `inbox`; none for an act refused before any channel took it), and for a `control` delivery its act as a typed value: an answer (the request, allow or deny, its text, whether it stands, and the tool and input it answers) or an interrupt.

Each outcome event records its `outcome`, the channel that handed the delivery over (a hook's claim and receipt, a headless resume, a hosted connection, an inbox write; none for evidence such as `in_conversation`), for `not_sent` its reason as a typed value with a `kind` and the details that belong to it, and an optional detail. Tracking events carry the transcript boundary. Other details are explanatory text. The reply to an act and to every repeat of its request are derived from these stored facts alone, by one rule; no note is read back as data. Deliveries recorded before these facts were typed had them set once from their events' text and bodies where that text decides them; where it does not, the channel or reason stays unrecorded, the event keeps its text as its note, and a reply says the channel or reason is not recorded.

A message prepared for the mailbox has sender `send`. A direct hosted message has sender `act`.

**Outcomes** (one vocabulary for briefs, messages, notices, claims and answers):

| Outcome | Meaning |
|---|---|
| `prepared` | recorded and waiting to be handed over: a message or notice in the mailbox, a message waiting for a hosted session's running prompt. A brief or advisory is never `prepared` |
| `unknown` | handed toward the recipient with no acknowledgement: claimed by its hook with no receipt yet, written to a Claude Code inbox (which acknowledges nothing), submitted to a Codex thread queue pending its turn, or written to a hosted connection that failed before confirming. It may have arrived, so it is never sent again |
| `not_sent:<reason>` | known never to have reached the recipient, the reason one of: `failed` with the cause, `unsupported` with the cause, `session_missing`, `session_not_live` with the session's live state (`ended` and `stale` from the sweep of sessions that stopped running), `session_unsettled`, `directory_unknown`, `directory_missing` with the directory, `cancelled` with the option kinds a hosted harness offered when an answer matched none of them, `already_answered` with the delivery that won |
| `delivered` | handed over and acknowledged: the hook wrote the text, the hosted connection accepted it (for a stdio-hosted session, its host process took it), a Codex turn started from the queued submission, or the headless harness process started with the text as its prompt |
| `in_conversation` | the daemon committed evidence of the delivery in a complete native item of the addressed Claude Code transcript after the recorded boundary. A stopped session with a fully read transcript needs no further observation. If the transcript is unavailable or incomplete, or the caught-up index lacks the session, observation ends after an hour of continuous absence or stoppage. The last supported outcome stands. |
| `failed` | a handed-over run that then failed, recorded after `delivered` with the exit status and the end of standard error when the process exited unsuccessfully |

Each outcome is an event on the delivery. Its outcome is the deciding event, the furthest stage of the hand-over in the order of the table (`unknown`, `not_sent`, `delivered`, `in_conversation`, `failed`), whatever the events' times, so events at the same millisecond and a receipt arriving after a later event give one state; `prepared` means no deciding event yet. The `deliveries` unit, the latest-brief lookup, the repeat of a send and the first-answer check all use that one rule; the latest-brief lookup also reads receipts still queued for the writer. The events `used`, `routed` (queue or transfer), `tracking` (transcript boundary) and `closed` (observation ended) do not decide the outcome.

**A delivery acknowledges a handing over.** A harness may store a tool result outside its inline output, apply its own output cap, or later compact the context. The `delivered` outcome alone does not show that the whole text remains in the model's current context. The [context view](transcripts.md#the-context-view) reconstructs what the captured harness records show, and a caller can read any passage again.

- The delivery reference appears in the delivered text.
- **Uncertain sends are never resent.** An `unknown` outcome stays `unknown` until evidence resolves it: the hook's late receipt, or a hosted relay that reports the prompt. A repeated receipt changes nothing.
- **Evidence is a set of separate facts**, each shown as far as the route provides it: recorded (the delivery row), submitted to the transport (`unknown` until acknowledged), accepted by the harness (`delivered`), present in the recipient's conversation (`in_conversation`), acknowledged or used by the recipient (`used`), and responded (an annotation whose `replies_to` names the delivery or its message). A route that gives no acknowledgement leaves the delivery `unknown`; it is never reported as delivered. The daemon records a Claude Code transcript boundary in the same transaction that spends the hook or inbox attempt. The boundary includes the path, file generation, original end offset and a fingerprint of up to 4096 bytes ending there. A record already in progress there cannot qualify. When the expected file does not yet exist, the observer binds the first generation it finds before accepting evidence. A relocated project or workflow transcript must identify the original native session and, for a child, the agent. Replacement of a pinned file never transfers its deliveries to the new file.
- A single daemon observer reads complete native records. The first line of an inserted message must carry Polylogue's header `Message from AUTHOR (delivery:ID, MESSAGE):`. For hook delivery it must start a block in a `hook_additional_context` attachment. For a Claude Code inbox message it must start the message of a user turn, or of the queued-command attachment a running turn takes, from a verified socket peer. For a Codex thread queue, the evidence is the user message item Codex completes in the thread's rollout with the delivery's client ID. A quoted reference, tool result, queued prompt, side conversation, compaction summary or transcript-only record does not qualify. The observer commits the evidence before advancing past it. After restart it reopens unresolved local observations from the archive. A later hook can wake that worker and wait for publication. No hook or sender scans a second copy of the transcript.
- A delivery records the read position its content was prepared from (`read_position`, `INDEX_INSTANCE:INDEX:INPUTS:AUTHORED:QUERIES`), and the next brief's delta starts at its `authored.db` commit number, because notes are counted by that file's commits; this holds whether the delivery is still queued or committed: annotations committed after the brief was prepared remain in the next brief. A delivery recorded without a read position starts its delta at its own commit number.
- High-frequency deliveries (advisories) are recorded once per session, advisory and target.
- **Following deliveries.** Each delivery is a change on the archive side of the [change feed](operations.md#the-change-feed), numbered by the latest authored commit of the delivery and its events, so a program follows `polylogue dev feed --after POSITION` (or the unit `feed where kind:delivery`) and sees a delivery when it is recorded and again when its outcome moves. Its number comes from authored.db, which an index rebuild leaves as it is, so a position taken before a rebuild still continues the delivery side after it. Acting on deliveries never searches the parsed transcripts for recent messages, so a rebuild or a parser change cannot make a consumer miss or repeat one.
- Deliveries are user state: they survive rebuilds, travel in `read --to` bundles, and in primary mode go to Sinex as `polylogue.delivery` ([primary-mode.md](primary-mode.md)).

**Delivery use.** A derivation over the recipient session records `used` when a later message written by the recipient's model, or a tool call it made, contains the delivery's ID or one of its `refs`; that message or call is the record of use. There is no window: it runs on the recipient's new messages through the one derivation path ([measures.md](measures.md#rules)). `used` shows the content was referred to, not that it was understood or accepted, and it is never a session link.

**Query:** the `deliveries` unit, with fields `id`, `sender`, `event`, `author`, `recipient`, `recipient_kind`, `cwd`, `outcome`, `used`, `at`, `bytes`, `refs`. For example `polylogue 'deliveries where outcome:unknown since:1d'` lists hand-overs no one confirmed.

## Advisories

One kind of advisory exists: a prompt naming a file path (a token with `/` or a file extension) that an operator-judged decision or correction targets gets one pointer line.

- Only current, unexpired decisions and corrections whose latest operator judgment of that revision accepts them trigger it. Annotation text is not injected: the pointer names the file and a ready `read` line.
- A relative file target needs an explicit matching directory or repository scope. An absolute target matches a normalized prompt path token, a relative token being resolved against the prompt's working directory first. Choosing an advisory makes no filesystem or Git probes.
- At most one advisory appears per prompt, with a 10-minute cooldown per recipient session, held in daemon memory. The receiving session may not have been captured yet: history matching uses its supplied identity, not a lookup of captured sessions. The annotation revision and file target of an advisory are recorded in its delivery's `refs`; that pair is offered only once to that session among its recorded advisories, including one whose receipt is still queued. An advisory whose receipt never arrived is not recorded, and its pair may be offered again after the cooldown. After the cooldown a different pair may trigger; a newly judged revision is a different pair.
- Hooks call the hidden `internal advisory` operation with the prompt, directory and session ([interfaces.md](interfaces.md#operation-table)). Its delivery event is `advice`. Preparation records nothing and starts the cooldown; the hook's receipt for output it wrote records the advisory as `delivered`.
- Advisories never block: preparation is capped at 20 ms, intersected with the caller's bound, or the hook says nothing. Cold or incomplete selection also fails open. Prompts without file path tokens make no advisory request; archived-session references take precedence and get the brief of a session.
