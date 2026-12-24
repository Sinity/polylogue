# Unbuilt designs

Designs for behaviour Polylogue does not have. Every other page here describes the current build; [primary-mode.md](primary-mode.md) is a design of its own. The parts are grouped by the page they extend. A passage may repeat built behaviour where the design needs it to make sense; the page it extends says what is built. A command or option named here is refused until it is built. When a design is built, its text moves to its page.

| Extends | Designs |
|---|---|
| [agent-context](agent-context.md) | [Agent context](#agent-context) |
| [agents](agents.md) | [Agents](#agents) |
| [annotations](annotations.md) | [Annotations](#annotations) |
| [archive](archive.md) | [Archive](#archive) |
| [capture](capture.md) | [Capture](#capture) |
| [completion](completion.md) | [Completion](#completion) |
| [interfaces](interfaces.md) | [Interfaces](#interfaces) |
| [judging](judging.md) | [Judging](#judging) |
| [live-sessions](live-sessions.md) | [Live sessions](#live-sessions) |
| [measures](measures.md) | [Measures](#measures) |
| [operations](operations.md) | [Operations](#operations) |
| [page-text](page-text.md) | [Page text](#page-text) |
| [pages](pages.md) | [Page templates and built-in pages](#page-templates-and-built-in-pages) |
| [page-working-copy](page-working-copy.md) | [Page working copy](#page-working-copy) |
| [pages](pages.md) | [Pages](#pages) |
| [query](query.md) | [Query language](#query-language) |
| [reading](reading.md) | [Reading](#reading) |
| [references](references.md) | [References](#references) |
| [saved-queries](saved-queries.md) | [Saved queries](#saved-queries) |
| [search](search.md) | [Search](#search) |
| [session-control](session-control.md) | [Session control](#session-control) |
| [sessions](sessions.md) | [Sessions](#sessions) |
| [terminal](terminal.md) | [Terminal interface](#terminal-interface) |
| [transcripts](transcripts.md) | [Transcripts](#transcripts) |
| [web](web.md) | [Web](#web) |
| [web-views](web-views.md) | [Web views](#web-views) |

## Agent context

| Line | Form | What is packaged |
|---|---|---|
| `polylogue page:NAME brief` | the brief of a page | the page's contents view, open items and decision box, then its text with its citations and its slots' targets in budgeted depth; a page from the `bundle` template is a named context bundle ([pages.md](pages.md#pages-elsewhere)) |

- **`--to clipboard`** writes the brief to the clipboard.
- **`--for operator`** writes the brief for the operator to read rather than for a model ([Briefs for the operator](#briefs-for-the-operator)).
- the repository state of the sessions it covers ("HEAD is N commits past <recorded commit>");

### Sections of the brief for a directory

These extend the numbered sections of the [brief for a directory](agent-context.md#the-brief-for-a-directory). Recent sessions also carry their tool-call status.

8. **Plan and todo list** of the most recent session, as stored, with the reference of the tool call that set it.

9. **Claims** made here since the last brief, with author, judgment state and any check result.

12. **Open items here** ([measures.md](measures.md#catalog)): todo and plan items left open, sessions ending on an unanswered prompt, calls without results in ended sessions, with what later resolved any of them.

14. **Code may have moved:** "HEAD is N commits past <recorded commit>" or "<recorded commit> is not in HEAD's history".

15. **Machine section**, in primary mode only: read from a stored Sinex context under a 100 ms deadline, within a declared share of the budget. Standalone, the section is absent.

The pages that bear on a session are also those that name the session's role as a member ([pages.md](pages.md#members)). The `brief` key of a page's [working copy](page-working-copy.md#the-format) sets how it enters the brief, as `note --as page --brief` does.

- **`full`**: the page's text goes in as section 4, after the operator's annotations and before recent sessions, with each paragraph's citations as footnotes and the [trust rendering](agents.md#trust-rendering) of authored text. Text an agent wrote follows the rule of section 3: an accepted revision is inlined, and where a later revision is proposed the accepted text is carried with `1 proposed change`; text with no accepted revision is counted with the line that reads the page. A page that does not fit the budget is given as its contents view plus the line that reads it whole (`polylogue page:polylogue/how-we-land read`).
- **`contents`** (the default): one line in the Pages here section (name, title, template, last change), followed by its open items, each with its reference, what changed on the page since this role last looked, `N sources changed` when cited sources changed ([page-text.md](page-text.md#when-a-source-changes)), and the line that reads the page's contents (`polylogue page:flaky-ci read --view contents`).

Where the recipient's role wrote text on a page here, the page's line also reports what became of it: `your 6 paragraphs on page:flaky-ci: 4 accepted, 1 rejected, 1 proposed` ([pages.md](pages.md#authorship-and-proposals)). Listed pages are ordered by their last change, newest first, and the budget decides how many are listed; the rest are counted with the query that lists them (`polylogue 'pages where scope:here'`). When no page matches, the block is absent.

### Content of the brief of a session

**Content, in order:**
1. **Goal:** the first prompt, verbatim, labelled with its `written_by`; a session an orchestrator started shows its first message as "written by <parent session>, not the operator".
2. **Effective context at the end:** read through the [context view](transcripts.md#the-context-view), so what precedes the last compaction appears as the compaction summary plus what the boundary kept.
3. **State:** latest todo and plan; what was left open (unanswered prompt, unfinished tool call, open todo, what it waits on, open questions); open claims with author and judgment state.
4. **Last exchange:** the last operator prompt and the last model message.
5. **Files touched**, most edited first, with branch, recorded commit and how far HEAD has moved.
6. **Annotations** on the session and its lineage.
7. **Failed tool calls** of the last exchange, by their recorded status.
8. **Provider link** for web-chat sessions, so an agent can point the operator at the conversation.
9. **Left out**, with the lines that read it (`polylogue codex:019d0f2a read --view dialogue`, `polylogue codex:019d0f2a read --view changes`, `polylogue codex:019d0f2a read --view context`).

### Briefs for the operator

`polylogue brief --for operator` (and `--for operator` on any form) writes the same brief for the operator to read in a terminal or the web rather than for a model to take in:
- no skill file, no trust header and no datamarking of quoted text; the wording addresses the operator, and items read as a list to act on;
- nothing is left out as already delivered, and no left-out list of agent context is printed; each shortened section ends with the line that reads it whole;
- unjudged agent annotations are listed, not only counted, each with its `judge` line, since the operator is who judges them; questions waiting on the operator and held web-chat turns come first, each with its `answer` line;
- no delivery is recorded.

## Agents

4. **Quoting is shown.** A block quote, fenced paste, or text byte-identical to an earlier archived message renders as "quoted by <author> from <ref, author>", or "quoted (source not found)". Matching is by identical bytes, never by similarity.

5. **Polylogue's own injected text is never authored text.** A message with `prompt_kind: injected_context` ([sessions.md#message-authorship](sessions.md#message-authorship)) that matches a recorded delivery renders as "Polylogue delivery:<id>", so a brief never quotes an earlier brief as anyone's words.

- **Reading.** `view: "changes"` with `from: "seen"` is the re-entry read of a page.
- **Writing with citations.** The flow the tool descriptions teach: `brief` of the topic, read the hits, `read` with `format: "citation"` on what the text will rest on, write prose whose every statement carries a footnote, then write it: `note` steps with `section` on the page, or a working copy written with the agent's file tools and checked in with `import` ([page-working-copy.md](page-working-copy.md#check-in)). A footnote may give a session and a quotation instead of a span; the write finds the exact span ([page-text.md](page-text.md#cite-by-quote)). The reply lists the citations pinned, the quotes refused (`this text is not in codex:01a20000-0005`) and the paragraphs left uncited ([page-text.md](#grounding)). Nothing is blocked for lack of citations; the page shows each paragraph's grounding to the operator.
- **Proposed until judged.** The agent sees what became of its text in its next brief: `your 6 paragraphs on page:flaky-ci: 4 accepted, 1 rejected, 1 proposed`.

```text
polylogue_read  {"arguments": {"selection": "messages where \"next friday\" repo:morrow", "steps": [{"verb": "read", "format": "citation"}]}}
```

## Annotations

- **Key/value conditions.** `kv:<kind>.<key>=<value>` works on any unit, matched through `about` links at that unit's grain or through a span inside it.
- **Grain.** An annotation about a block matches its message only through `kv:` at message grain with `within:`.
- **Backlinks.** Reading any reference lists what links to it: annotations by role, pages that place, link, cite or include it, saved results, deliveries and alternates (`referenced_by:` and `cited_by` in queries, the `links` unit; [page-text.md](#backlinks)).
- **Re-anchored links.** When a re-parse moved the cited text's offsets, the stored quote and its context are found again in the new reading and the link stays `current`, shown `✓ re-anchored`; the stored reference stays as written.

**Grounding** (field `grounding` on annotations and on text slots: `cited`, `changed`, `uncited` or `none`) says whether text rests on citations. It is computed from the `cites` and `evidence` links and their target states when read, and marks text without gating any write ([page-text.md](#grounding)).

**Work-item state** also covers goals:

| State | Rule |
|---|---|
| goal **achieved** | an `accepted` judgment, by the judges the reader counts, of an annotation that `replies_to` it |

### Options and kinds of `note`

| Kinds | Rows | `TEXT` | Example |
|---|---|---|---|
| `translation:LANG`, `transliteration:LANG`, `simplification`, `summary` | a message, or a session or page with `--parts FILE\|-` (one part per message or per annotation the page shows, as lines) | the text, or `''` with `--parts` | `polylogue @3 note '' --as translation:pl --parts parts.jsonl` |
| `page` | a `page:NAME` reference | the title; `--template`, `--param`, `--layout`, `--about`, `--scope`, `--brief` set the rest | `polylogue page:flaky-ci note 'Why is CI flaky on Fridays?' --as page --template investigation` |
| `member` | a session | the alias; `--page P`, `--role R` | `polylogue codex:019d0f2a note reviewer --as member --page flaky-ci --role reviewer` |

- **On a page.** On any selection that is not a page, `--page NAME --section S` writes the note about its rows and places it on the page too.
- **Renaming a web chat.** `polylogue chatgpt:6a2e91c0 note 'New title' --as title --rename` writes the title and asks the browser extension to rename the conversation in the provider, an act recorded like every act ([extension.md](extension.md#chat-actions)); without `--rename` the title is Polylogue's alone.
- `status` counts operator-accepted claims whose check now fails.

**The memory-tool adapter** maps a harness's memory tool onto `memory` annotations: key = path, value = text, `scope` = the repository or directory (none for global). `view` is a query; `create` is a write or revision; `str_replace` and `insert` are a revision on the current base, refused as `conflict` when the base moved; `delete` is a withdrawal; `rename` is a revision with the new key. It is a thin mapping on the MCP side, so an agent's memories become queryable across sessions, machines and agents with no second store. Harness memory files (`CLAUDE.md`, `AGENTS.md`, a harness's memory directory) are captured inputs with their revision history ([capture.md](capture.md)); Polylogue does not inject them, and an annotation cites one by its `document:` reference.

### Writing alternates

Alternates are written with `note --as` ([annotations.md](annotations.md#note)).

- **Writing.** Agents write alternates with `note TEXT --as translation:LANG|transliteration:LANG|simplification|summary`: on a message the text is the alternate; on a session or a page `--parts FILE|-` gives one part per line as JSON (`{of, relation, text}`), with `''` as the text. `edit` on an alternate writes a revision (`base`); `withdraw` withdraws it. Polylogue never calls a model to produce or judge content: alternates, labels and summaries are written by agents in their own harnesses.
- **Pages.** Translating a page is one request on the page selection: `polylogue page:flaky-ci note '' --as translation:pl --parts parts.jsonl`, each part's `of` naming an annotation the page shows.
- **Detected language.** A message's detected language is a derived field (`message.lang`), not an alternate.
- A marker that replies to a delivery sent with `--page` and `--section`, and names no page itself, is placed in that section ([pages.md](#reply-placement)).

## Archive

- **Quote and paste origin index.** Each message's text is cut into overlapping windows, normalized (case, whitespace) and fingerprinted, stored with the message. A span's origin is the earliest message holding the same fingerprints, by source time with commit order breaking ties; every later occurrence is listed too, paged. A candidate is confirmed by comparing the text itself, so a fingerprint collision never names a false origin. The window length is the declared constant and is printed. Paste spans ([sessions.md](#pastes)) are traced the same way, so a paste is traced to the message its text first appeared in.
- **File-line lineage.** The trace of a file line also names the earlier calls that touched the line.

## Capture

`polylogue import flaky-ci.md --withdraw-missing` withdraws the slots whose markers were deleted from a page's working copy ([page-working-copy.md](page-working-copy.md#check-in)).

## Completion

### All positions

| Typing after `polylogue ` | Candidates, with descriptions |
|---|---|
| the first word | under headings: **commands**, each with its one line; **verbs on their default selection** (`read  pick from recent sessions`, `brief  for this directory`, `resume  pick a session that ended open`); **saved queries** (`waiting  sessions waiting on you · 2`, yours marked `yours`); **units**; **recent sessions** (`7f3a2c10  Back off on 429 · 2h · sinex`) |
| `'` | units (`tool_calls  every tool call, with outcome`), fields for sessions, references (`here`, `latest`, `self`, `query:`, `result:`, `page:`) |
| `'repo:` | values with counts (`sinex  4,927 sessions`): origins that have sessions, repository, project (distinct sessions tagged `project:NAME`), cwd by path component, model, harness, tool, MCP server (calls across all its tools), tag and `tag:key:`, branch; closed sets; after `query:`, saved names with parameters and their one line; after `result:`, saved result IDs with names |
| `'repo:sinex ` | fields valid for the unit, `session.` fields, `exists`, `count(`, `seq(`, `query:`, `result:`, `similar:`, `NOT`, `\|`, and the count preview `→ 212 sessions` |
| after a comparison field | operators; time words (`today`, `7d`, `this week`, month names) |
| `'repo:sinex \| ` | transforms (`group by  one row per value of a field`); after `group by` and `sort by`, the unit's fields and aggregate columns |
| inside `with` | child units and their fields |
| `'repo:sinex since:7d' ` | the verbs valid for the selection's unit, grouped **look** (`read`, `pick`, `brief`, with the brief's form as its description: `brief  take this session over` or `brief  recall what is known`), **annotate** (`note`, `tag`, `save`; on annotations, pages among them, also `edit  open in your editor, or give the new text`, `withdraw`, `judge`), **act** (`send`, `answer`, `interrupt`, `resume`); then the listing options |
| `… note 'x' --as ` | kinds with what each is for (`decision  a choice made, with the alternatives`) |
| `… tag ` | tags in use with counts (`rate-limits  14`) |
| `… judge ` | `accept`, `reject`, also over several rows |
| `… save ` | your saved names, to save again |
| `… save page:NAME --as ` | the forms valid for the selection's rows, one line each (`card  title, origin, when, cost, outcome`; `excerpt  the exact text with its source line`; `value  one number with its denominator`) ([pages.md](pages.md#forms)) |
| `… --brief ` | `off`, `contents`, `full`, one line each (`full  the page's text goes into briefs for its scope`) |
| `… answer ` | `allow`, `deny`, and for a waiting question its text as the description |
| `… --section ` | the headings of the page named in the line, in page order |
| `… --template ` | templates with their sections (`investigation  Goal, Assumptions, …`) |
| `… resume --` | the resume options, `--fork` and `--anyway` included |
| `… resume --in ` | harnesses installed (`codex  continue this work in a new Codex session`) |
| `… read --` | the read options, `--follow  keep printing what happens, like tail -f` among them |
| `… read --view ` | views valid for the unit, one line each: `contents` on a page, `trace` on a message, span, block, tool call or file line |
| `… --to ` | file paths, `clipboard` and `browser` |
| any position, `--` | the line options, `--explain  how this line is read; runs nothing` among them |
| `@` | rows of the last list on this terminal, with their titles; beside them, member aliases with their sessions and roles (`reviewer  codex:019d0f2a · reviewer`) |
| `page:` | current page names with their titles and open-item counts (a renamed page's earlier names still resolve but are not offered); after `page:template/`, templates |
| `page:NAME#` | the page's heading slugs in page order, then its slots by short ID with their kind and first words (`7q2m  finding · weekday_offset() compared…`) |
| a reference position | sessions by short ID with title; typed prefixes |
| `set ` | keys with current values, then the key's allowed values |
| `start 'x' --in ` | harnesses and web chats with what each does |
| `start 'x' --` | the start options, `--submit  send the new web chat rather than draft it` among them |
| `import ` | providers first, then file paths |
| `install ` | targets: harnesses, `chrome`, shells, `drive` |
| `help ` | verbs, commands and topics |

- **Which rule a first word meets.** When the typed first word matches no command, verb, saved query, unit or reference shape, zsh and fish show the message line `→ searches the word "chro"`; when it equals a name, the message says which rule took it (`→ saved query waiting (built-in): sessions waiting on you`). The rules are [interfaces.md](interfaces.md#the-first-word).
- **Count preview:** when the text before the cursor is a complete query, zsh and fish show one line that is not inserted, `→ 1,234 sessions`. The count is asked with a 30 ms deadline and left out when not available in time, never estimated.
- **Title matching** at a reference position (zsh, fish): a word that is not a prefix of any ID is matched against session titles with the fuzzy matcher, and those sessions' IDs are offered with the title as description.

## Interfaces

### Page anchors as a first word

A reference shape (rule 7 of [the first word](interfaces.md#the-first-word)) also takes `page:` with an optional `#ANCHOR` such as `page:flaky-ci#findings`.

### Options of verbs

Every surface refuses these as unknown options until they are built.

| Verb | Options |
|---|---|
| `read` | `--until-idle` |
| `brief` | `--for operator` |
| `note` | `--parts FILE\|-`, `--page`, `--template`, `--param`, `--about`, `--role`, `--rename` |
| `save` | `--after`, `--kept`, `--saved`, `--template` |
| `send` | `--page`, `--section` |
| `resume` | `--anyway` |

### Citing, opening in the browser and pinning

Citing will be `read --format citation`, opening in the browser `read --to browser`, and pinning `save page:pinned`.

### Options of help

`help` takes `--to FILE`, `--to browser` and `--format html|markdown`.

### Option names not built

| Concept | Name | Where |
|---|---|---|
| where the CLI writes | `--to clipboard\|browser` | the listing, `read`, `brief`, `help` |
| document encoding | `--format F` | `help` |
| keep printing until the session is idle | `--until-idle` | `read --follow` |

| Concept | Name | Where |
|---|---|---|
| other compare alignments | `--align lineage\|time\|file` | `read --view compare` |
| a page's place | `--page NAME`, `--section S`, `--after SLOT`, `--level N` | `note`, `save`, `send` |
| a page's shape | `--template T`, `--param KEY=VALUE`, `--layout linear\|board\|table` | `note --as page`; `--template` also on `save page:NAME` |
| slot modes | `--fixed`, `--live`, `--saved` | `save page:NAME` |
| the subject or topic | `--about REF` | `note --as page`, `send` |
| check-in deletions | `--withdraw-missing` | `import` of a page's working copy |
| reopen in a second client | `--anyway` | `resume` |
| rename in the provider | `--rename` | `note --as title` on a web-chat session |

## Judging

### Whose judgments count

`judged:` reads the operator's judgments and `judged_by:` defaults to them; `judged_by:agent:<…>` and `judged_by:*` widen it. The review queue `review` holds the annotations not by the operator that the counted judges have not judged.

## Live sessions

`polylogue running read --follow --until-idle` follows sessions until they settle.

Each harness also declares whether it lets a running session be reopened in a second client for `resume --anyway`.

## Measures

### Validity kinds

A parameterized product also ships a sensitivity figure: the value at the constant and at one other value on a real-shaped sample.

| Kind | What it is | Evidence required before it ships |
|---|---|---|
| **extracted** | read from tool output or command text by declared per-tool patterns | coverage (share of candidates recognized) and precision and recall on a hand-checked real sample, with `n` and date, recorded in the declaration |
| **judged** | a label, segment or ranking standing for something the records do not state | agreement with operator-labelled examples or a structural ground truth, with `n`, recorded before shipping; without it the product is not exposed |

Labelled samples are private judgment notes and saved results in the operator's archive; only the figures appear in declarations and docs.

- A registration test refuses an `Extracted` or `Judged` declaration without a recorded figure, and an `Exact` or `Parameterized` one without a named test.
- Built-in figure definitions (cost, tokens by token kind, tool error rate, turn latency) are saved queries.

### Products of the catalog

| Product | Fields or unit | Store | Validity |
|---|---|---|---|
| Concurrency | sessions active at once | read | parameterized |
| Operator interventions | row marks and events; sums | row, read | extracted |
| Cost of a failure | per fail-then-pass pair | read | exact |
| Landed work | landed and not landed commits | read | exact |
| Delegations | per `spawn` link | read | exact |
| Hook coverage | `measure hooks` | read | exact |
| Open items | the `open_items` unit | read | exact or extracted per item kind |
| Repeated instructions | repeated sentences | read | exact |
| Rework | re-edits, re-reads | read | parameterized |
| Related sessions | `related:REF` | read | judged |
| Experiment intervals | `measure experiment` | read | exact |
| Command class | `command_class` | row | extracted |
| Failure-rate bounds | `agg failure_rate` | read | exact |
| Cache economics | cache shares and costs | read | exact |

- **Spend at past limit hits:** when no sample in the window carries a percent, the API-equivalent spend in earlier windows of the same limit at the moment a rejection was recorded, with `n` and range; absent when `n = 0`. The name says what is measured, not a capacity.
- **Context pressure.** Per session, the responses above declared fractions of the model's context window (from the catalog).
- **Cache economics.** Per selection: the cache-read share of input tokens; the cost of cache writes (default and longer-lived) and of the reads that followed in the same session; reads per write. Labelled API-equivalent, since on subscriptions cache reads are not billed.

| Column | Definition | Unknown |
|---|---|---|
| `first_check_pass_at` | first `ok` run of a `test`-class command | NULL |

**Turn fields** also hold `reply_gap` (turn end to next human prompt), `interrupted` (the harness's interrupt record), `corrected` (a current correction annotation), and `unanswered` (the turn ended the session with no reply).

**Concurrency.** For each instant, the number of sessions whose clustered intervals contain it, split by main and spawned sessions and by repository; per hour, the time-weighted mean and the maximum. Sessions without intervals are counted apart. Parameterized by the clustering gap.

**Command class.** `command_class` comes from one declared table mapping normalized prefixes and subcommands, per tool family (cargo, nix, make and just, npm and pnpm, pytest, go, git, gh, bd, read-only probes), to `test`, `build`, `lint`, `format`, `vcs`, `package`, `probe` or `other`. A call with no command has NULL. The table is general. It is Polylogue's one command classifier, labelled **extracted**, and it serves only the analysis of agent tool use (outcome counts, reruns, failing checks, survival, cost of a failure, `group by command_class`). No brief section, advisory, notice or verification state reads it, because deciding what a command means from its name is brittle. A row column whose version is the table's hash. **Precision evidence** is required before any class-based figure ships and is shown with it: coverage weighted by time, and precision on the 200 most frequent normalized commands, checked by hand. Each class-based figure is labelled "by command class (extracted)".

**Failure-rate bounds.** `| agg failure_rate` returns `[error/n, (error + unknown + pending)/n]` with all counts; `n = 0` is unmeasured.

**Transitions.** Common three-call sequences are listed with the counts of what follows a failure.

An origin that records no tool calls shows "no tool data", never 0.

**Failing checks.** `| measure failing` covers only the check-class runs, labelled extracted through the command class.

**Survival.** `| measure survival` gives Kaplan-Meier estimates with Greenwood error over session spans, with one option naming the event: `survival:failure` (the default; time to the first failed tool call, in minutes), `survival:failure-turns` (the same, in human prompts) and `survival:unanswered` (time to ending on an unanswered prompt: `ends_with: human_prompt` and quiet for 6 hours at reading, censored otherwise). Time to the first passing test-class run is, labelled "first ok run of a test command", never "solved". Live sessions are censored at now; untimed sessions are unmeasured.

**Operator interventions.** Per turn and session: interrupts (harness interrupt records), rejected tool calls (with the operator's typed reason when present), prompts queued while the agent was busy (Claude Code `queue-operation` enqueue records), permission answers (hook events) and corrections (correction annotations, at read). Each marker is a row flag or event kind set by the parser, declared per harness version beside it; sums are computed at read. Rates are per clustered agent hour and per 100 model turns, each named; they are figures in reports and on the web cost and contrast pages, not brief content. A harness that records none of the markers reports "not recorded" from its origin declaration. Evidence: a recorded example of each marker per harness, and marker counts by harness version, so a version that stopped writing one shows as a gap rather than a quiet month.

**Service interruptions.** Per session, the wall time from each `api_error` event to the next successful model message. They feed spend at past limit hits.

**Cost of a failure.** For each fail-then-pass pair: the API-equivalent cost and the time per party between the failing and the passing run, with unpriced counts.

**Landed work.** For each linked commit, whether it is reachable from the repository's default branch at the time of reading, and each pull request's state from a captured forge record; per session and repository, commits landed and not yet landed. Read-time, cached per commit hash with the default-branch head it was checked against. Polylogue reads the repository itself.

**Delegations.** Per `spawn` link: the parent and its spawning call, the child, the instruction, the model requested and used, the child's final message and the parent's tool result, the outcome, the child's cost and wall time, `retry_of`, `result_use`, and how the link was made. Read-time; [agents.md](agents.md) and the delegation card read it.

**Hook coverage.** `| measure hooks`: per harness and hook event, whether the event is declared in the harness's settings, whether it was seen recently, and when it was last seen, so a hook that stopped firing shows as a gap. How hooks are installed is [installing.md](installing.md#installing).

**Open items.** Per repository: tasks claimed and not closed (task linkage, [agents.md](agents.md)); todo and plan items whose last recorded state is not completed; sessions ending on an unanswered prompt; calls without results in ended sessions; background tasks never reported. Each item has `opened_by`, `state` (`open`, `resolved`, `superseded`) and `resolved_by` (the later structural record: the explicit task close or release, the later todo state, the reply to the prompt). Read-time, so a later arrival resolves an item with nothing to invalidate. Every form of the brief reads this one unit. Each item kind declares its own validity.

**Repeated instructions.** Human prose prompts split into sentences and normalized (case, whitespace, punctuation, numbers); a sentence of at least six words seen in at least three logical sessions is listed with its sessions, first and last dates and repositories. Only normalized matches count.

**Rework.** *Re-edit*: a repository-relative path edited in a session and again in a different logical session within 7 days. *Re-read*: a path read again in one session with no edit between. Labelled a count of edits, never wasted work, because a planned follow-up is also a re-edit.

**Related sessions.** One query term `related:REF`, ranked by a declared weighted sum over named reasons, each reported in `why` with its value: same logical session; same task; shared edited files (count and Jaccard); same repository; shared attachment identity; same display title; start times within 24 hours; an explicit link (shown, never needed). Every eligible session is scored before paging. Semantic similarity is `similar:session:REF` ([search.md](search.md#semantic-ranking)); `fuse` combines them. Judged: the term is exposed only with a recorded recall at 10 over held-out pairs joined by a continuation link or one task (each held-out reason removed from scoring), followed by a second figure from operator-judged rankings when they exist.

**Contrast.** `| measure contrast[:FIELDS]` renders chosen fields of two or more sessions with a "varies" mark per field; reading the sessions themselves side by side is the `compare` view ([reading.md](reading.md)). With a second population in parentheses, `| measure contrast (QUERY)`, it puts the two populations side by side, each component (cost per session median and p90, failure bounds, clustered time, prompts, the `ends_with` distribution) with its own denominator and unknown count, labelled with both populations: never one score, and no component can be hidden.

| Report | Query |
|---|---|
| two selections | `\| measure contrast (QUERY)` |

### Experiment

`polylogue 'slots where page:exp-1 | measure experiment'` reads the page's assignment and the outcomes of its units ([experiments](#experiments)). For each arm, with n the units assigned to it, satisfied the units whose current outcome meets the declared outcome, and unresolved the units with no current outcome, an abstention or a conflict, the result is the interval `[satisfied/n, (satisfied+unresolved)/n]`. Unresolved units stay in the denominator: there is no point estimate that drops them. An arm with n = 0 is unmeasured. Units whose recorded exposure differs from their assignment are counted per arm. Causal words ("caused", "because of the arm") appear only for a page whose assignment was written before any exposure and never revised after it; otherwise the reply speaks of association.

## Operations

### Built-in notice rules

Rules beside those in [operations.md](operations.md#notices). A rule about a stalled daemon must not be evaluated by the work that stalls.

| Rule | Condition | Fires | Default channel |
|---|---|---|---|
| daemon stalled | a unit has work pending and no committed step | `on_new`, `for: 10m` | interrupting |
| source unreadable | a declared location cannot be read | `on_new`, `for: 1h` | interrupting |
| Sinex blocked | primary mode: Sinex unreachable or refusing this producer | `on_new`, `for: 10m` | interrupting |
| unit halted | a unit entered its halt state | `on_new` | passive |
| stored bytes mismatch | a read or `status --verify` found a hash mismatch | `on_new` | passive |
| new parse failures | chains failing that did not fail at the previous parser version | `on_change` (`membership`) | passive |
| Claude Code cleanup short | Claude Code's transcript cleanup period would delete transcripts before collection | `on_new` | passive |
| format drift | parsing met a path, type or record kind the parser does not declare ([archive.md](archive.md#format-drift)) | `on_new` | passive, in briefs of agents working in Polylogue's own repository |

## Page text

A note's text, and so a text slot's, is CommonMark with footnotes, in which four existing Markdown forms carry the meanings below, plus the product's markup prefix for kinds (`::decision: …`, [annotations.md](annotations.md#markup)). The same text is accepted by `note TEXT`, `edit TEXT`, the MCP `note` and `edit` steps, marker bodies, the working copy and the web editor, and it is what `read --format markdown` prints. One grammar and one parser serve every writer and renderer.

- **Citations travel with their text.** A note's footnote definitions are part of its stored text, so the note carries its sources wherever it is shown or included. Stored labels are local to the note (`[^1]`); a page rendering or working copy numbers them page-wide and maps them back on check-in.
- **Any reference form** can appear: a session, message, span, block, tool call, saved result or row, annotation, page or section, `file:`, `url:`, `sinex:<kind>/<id>` ([references.md](references.md#forms)).

### The four relations

| | Link | Citation | Embed | Inclusion |
|---|---|---|---|---|
| **Means** | go there | this sentence rests on that passage | show that thing here, rendered at read | include that text here, in step with its source |
| **Holds** | any reference | an exact place in a source: a span, message, block, tool call, result row, file lines, an annotation revision, a document, `url:`, `sinex:<kind>/<id>` | captured things, queries, saved results, figures, cards of anything | authored text: an annotation, a page section, a whole page |
| **Markdown** | `[text](REF)` or `<REF>` | `[^1]` in the sentence, `[^1]: "quote" <REF>` below it | `![caption](REF "form")`; a value in a sentence `![…](REF "value")`; a question as a ```` ```query ```` cell | `![](REF "text")` on its own line, REF an annotation or `page:X[#anchor]` |
| **Stored** | link row `mentions` | link row `cites` with quote, context and hash | a slot (`about` or `query`, a form); inside text, link row `embeds` | a slot whose `about` is the annotation or page, form `text` |
| **Terminal** | the text underlined, its short reference dimmed after it, a terminal hyperlink to the web UI | `¹` in the text; the slot's footnotes under it: quote, source line, state mark | a boxed card, table or value with its reference line | the text flowing with a `┃` bar and a dimmed `— from page:morrow/architecture#parser` |
| **Web** | underlined, an icon per kind of target, a nested hover popup; a wanted page in red | superscript; a sidenote in the right margin, or at the section's end on narrow screens; quote and source on hover; a click opens the reader at the highlighted span | a framed card, table or chart, its footer with the reference, run and position | text in the column with a tinted margin bar; origin and "also on 2 pages" on hover; a pin glyph when fixed |
| **When the source changes** | the target's state only | re-anchored, or `source changed` with both texts | live: shows the new; kept: never changes | current: follows; fixed: `source revised` with a diff |

What separates them is what the reader is meant to do: follow a link, trust or check a citation, look at an embed, read an inclusion as part of the page. A link never draws content; a citation always shows the exact words it rests on; an embed is framed as an object; included text is not framed, because it reads as the page's own prose, and its origin is one hover away.

A working-copy paragraph using all four:

```markdown
The parser was reviewed in [the review session](codex:01a20000-0005); see <page:morrow/architecture#parser>.
weekday_offset() compared with >= instead of >.[^1] Errors fell to ![34 of 1,210](result:01JD7Q4M "value").

[^1]: "uses >= where it should use >" — model, codex:01a20000-0005, 5 Oct 2026 16:25 CEST <span:message:codex:01a20000-0005:msg_01a20000a11#c=88-121> b3:9c1e2f4a
```

`[text](REF)` or `<REF>` links to anything with a reference. A link to a page that does not exist is a red link: it is stored waiting and attaches when the page is created, and the built-in query `wanted` lists such names with how many link to each ([pages.md](pages.md#finding-pages)). A link to a section (`page:X#anchor`) is stored by the section's slot root, so renaming the heading breaks nothing. Pasting a bare reference or a provider URL into the web editor makes a link, or a card when it is pasted alone on a line ([web-views.md](#copy-and-paste)).

A citation says a sentence rests on an exact source passage: `[^1]` in the sentence and a footnote definition below the paragraph giving the quoted words and the source. One link row is stored per cited place: role `cites`, the reference as written (normally a `span:`), the quoted text with up to 32 characters of context either side, the BLAKE3 hash of the cited text when written, and the parse version of the container at that time. The quote and context are what let a citation be found again after a re-parse moves offsets.

The write finds the quotation in the container's text and stores the exact span. Matching treats any run of whitespace as one space, straight and curly quotes as equal, and `…` (or `...`) as a gap whose pieces must appear in order; nothing else is folded. One match is pinned and the footnote is rewritten with the span reference, the source label and the hash. Several matches are refused with the first candidates as span references; none is refused with `this text is not in codex:01a20000-0005` and the closest passage. The container may be a session, message, message range, tool call, document or saved result row.

### The quote check

A quotation inside prose ("…" of four words or more) followed directly by a citation marker must occur in the cited source. The reader marks it `✓`, or `≠ these words are not in the source`. It catches a sentence that misquotes what it cites, which no structural check otherwise would.

Numbering is page-wide; a source cited several times is one footnote marked `cited 3×`. The footnote shows the quote, the source line (author, origin, local time with zone, reference) and a state mark:

| Mark | `target_state` | Means |
|---|---|---|
| `✓` | `current` | the cited text is there as cited |
| `✓ re-anchored` | `current` | a re-parse moved the text and the quote and context were found again; the stored reference stays as written |
| `≠ source changed` | `changed` | the source's text differs from what was cited; both texts are shown |
| `? waiting` | `waiting` | the target is not stored yet; the citation attaches and gets its hash when it arrives |
| `✗ not found` | `missing` | the target never appeared, and its session is complete |
| `withdrawn` | `withdrawn` | the cited annotation was withdrawn; the quote stays |
| `○ outside, not checked` | `outside` | a `url:` or other source Polylogue does not hold |

### Printing citation lines

`read --format citation` prints, for any selection, footnote definitions ready to paste: one line per item, and a query of messages one line per hit.

```text
[^1]: "next friday evaluated on a Friday returns the same day" — model, codex:01a20000-0005, 5 Oct 2026 16:25 CEST <span:message:codex:01a20000-0005:msg_01a20000a11#c=12-66> b3:71c3e0a8
```

`polylogue @2-4 read --format citation --to clipboard` puts three on the clipboard; `polylogue 'messages where "zone" repo:morrow' read --format citation` gives one per hit, which is how an agent gathers what it will cite ([reading.md](reading.md#formats-and-destinations)).

### Embeds in text

An embed shows a thing in place, rendered from the archive at read.

- **An embed on its own line is a slot.** A paragraph holding only `![caption](REF "form")` is a slot with `about` REF and that form; the caption is shown above it. A question written out in full is a query cell, live by default:

  ````markdown
  ```query table
  tool_calls where outcome:error command~"cargo test" since:7d | group by session | count
  ```
  ````

  A saved query with parameters embeds as `![](query:failing(repo=$repo) "table")`. Forms are [pages.md](pages.md#forms); cells are [pages.md](pages.md#queries-on-pages).
- **What is live and what is fixed follows the reference.** `query:` is run at read (live); `result:` is the stored rows (fixed); a captured thing renders from the archive and shows `source changed` when re-parsed; a session card shows the session's current state. A query slot can be kept (`save page:X --kept`, or **Keep** on the web) and keeps its query beside the result so it can run again.
- **Budgets.** Each embed renders within its own share of the page budget: a table shows its first page (20 sessions or 50 other rows) and `N more · open as search` with the line; a transcript range pages like any reading. Nothing is cut silently.

### Values in sentences

`![](query:errors-30d "value")` inside a sentence is kept when the sentence is written: the write keeps a result, stores `result:<id>` in the text, and the reply says `fixed 1 value as result:01JD7Q4M`. A sentence states a fact at a time; a number that moves under it would make the sentence false without anyone editing it. `"live value"` keeps it live, and the reader tags it `live`. In the working copy the alt text of a value is the value Polylogue rendered (`![34 of 1,210 (2.8%)](result:01JD7Q4M "value")`), readable in any Markdown viewer and ignored on check-in; for every other form the alt text is the caption.

A report states its numbers this way: `First builds fell from ![41 min](result:01JD7Q4M "value") to ![17 min](result:01JE2B9C "value").`, with the live version of the same query in its own slot below, labelled live.

### Inclusions

An inclusion shows another annotation's or page section's text as part of this page, in step with its source.

- **What can be included:** one annotation (`![](annotation:01JE4K8P "text")`), a page section (`![](page:morrow/architecture#parser "text")`, the heading and everything under it), a whole page (`![](page:morrow/glossary "text")`). A span of an annotation revision (`span:annotation:<root>@<rev>#c=…`) is an excerpt, not an inclusion, since a span is fixed.
- **Placing a note that lives elsewhere is an inclusion.** The mechanism is the slot; the form `text` and a home other than this page make it one. Its home is shown: `from page:morrow/architecture`, or `note about codex:01a20000-0005` for a note written about a session.
- **Current or fixed.** `current` follows the source's current revision and marks `revised since you looked` from the reader's seen mark. `fixed` shows the named revision and, once the source moves on, `source revised (r3 → r5) · show diff · take r5`.
- **Editing included text edits its source.** The editor says `this text is also on page:morrow/architecture (2 pages)` before saving; the revision changes it everywhere it is included. A fixed inclusion is read-only: editing one is refused with the two choices, switch it to current or edit the source.
- **Citations come along**, because they are in the included text. Included headings are shifted below the including heading's level. Alternates apply to included text like any other.
- **Cycles.** A section that would include itself, directly or through other pages, renders `(included above: page:morrow/architecture#parser)` at the first repeat. Nesting is otherwise unlimited and pages within the budget.
- **Withdrawn sources never vanish.** An included annotation that is withdrawn shows its last text dimmed with `withdrawn by codex:01a20000-0006 on 12 Nov: "superseded"` until someone withdraws the slot.

### Backlinks

Every object's reading ends with a **Cited and linked** block, and the web UI has a **Backlinks** panel ([web-views.md](#the-page-view)): the pages that place it, the notes and pages that link to it, the citations of it or inside it, and its inclusions. Exact rows come first, then rows inside it: a citation of a span in a message is listed on the message and, rolled up, on its session as `2 citations inside this session`. A session's overview lists `cited on page:flaky-ci (2)`.

The query form is the unit `links` (record, role, target, target_kind, target_state, page), and every unit has `cited_by` beside `pages` and `referenced_by:` ([query.md](query.md#units-and-fields)):

- `polylogue 'links where target:codex:019d0f2a role:cites'`
- `polylogue 'links where role:cites target_state:changed'`
- `polylogue 'links where page:flaky-ci target_state:changed'` is where fixing a page's citations starts.

### When a source changes, for every relation

Polylogue deletes nothing, so a source never disappears: it changes, is revised or withdrawn, or turns out never to exist.

| Event | Link | Citation | Live cell | Kept answer | Current inclusion | Fixed inclusion |
|---|---|---|---|---|---|---|
| a re-parse moves the text's offsets | — | the quote and context are found again: `✓ re-anchored` | shows the new reading | rows unchanged; `computed under reading X, now Y` | — | — |
| a re-parse changes the text | — | `≠ source changed`: the text as cited and the text now | the new text | unchanged | — | — |
| the annotation is revised | — | a citation names an exact revision: `✓`, plus `newer revision exists` | — | — | follows; `revised since you looked` | `source revised (r3 → r5)` with a diff and **take r5** |
| the annotation is withdrawn | marked `withdrawn` | `cited text withdrawn by …`; the quote stays | — | — | the last text dimmed with the withdrawal line | the same |
| a target never appears (its session complete) | `✗ not found` | `✗ not found`; the quote stays | `not found` | — | `not found` | — |
| a target is not stored yet | waiting (for a page, a red link) | `? waiting`; attaches and gets its hash on arrival | `waiting` | — | `waiting` | — |
| a query's rows change | — | — | shows the new rows | unchanged; **compare with now** lists rows added and gone | — | — |
| a page is renamed or withdrawn | still resolves; the old name redirects; withdrawn is marked | — | — | — | follows; withdrawn dimmed | — |

A citation of a target that is not stored yet gets its hash when the target arrives. Changes reach people through what already exists: the page header's counts, `read --view changes` ([pages.md](pages.md#time-and-checkpoints)), a page watch (a citation whose source changed is one of its events), the built-in query `changed-sources`, and the brief of any session in the page's scope (`1 source changed`, listed under the page).

### Grounding

A page cannot judge whether text is true; it shows which text is grounded.

- **`grounding`** is a field on text slots and annotations: `cited` (has citations, all current), `changed` (a cited source changed, went missing or was withdrawn), `uncited` (no citation and no `evidence` link, written by anyone but the operator, of a kind that states something: note, claim, finding, decision, lesson, correction, handoff), or `none` (headings, questions, goals and the operator's own text).
- **Shown**: an `uncited` paragraph ends with a small `citation needed`; the page header counts `14 citations · 1 source changed · 2 need citations`; anyone may mark a particular paragraph, the operator's included, with `tag citation-needed`.
- **Queries**: `polylogue uncited` (agent text on pages with no citation) and `polylogue changed-sources` (citations whose source changed, went missing or was withdrawn, grouped by page) are built-in ([saved-queries.md](saved-queries.md#built-in-saved-queries)).
- **Never a gate.** Uncited text is written, shown and briefed, marked. Removing a citation is allowed and the reply reports it ([page-working-copy.md](page-working-copy.md#check-in)).

An agent drafting a page works so that its grounding is visible: `brief` of the topic, read the hits, `read --format citation` on what it relies on, write prose whose every statement carries a footnote, check in. The reply lists the citations pinned, the quotations refused (`not in the source`) and the paragraphs left uncited ([agents.md](agents.md)).

### Laws of page text

Each law is a property with a test on the Morrow archive through the real daemon.

| Law | Property |
|---|---|

| Law | Property |
|---|---|
| cite-by-quote | a footnote giving a session and a quotation stores the exact span; an ambiguous quotation is refused with candidates; a quotation not in the source is refused |
| quote-check | a quoted phrase before a citation marker is marked `✓` when it occurs in the cited span and `≠` when it does not |
| citation-reanchors | a re-parse that shifts offsets leaves the citation `✓ re-anchored`; one that changes the text shows `≠` with both texts |
| hash-on-arrival | a citation of a not-yet-stored message is `waiting`, and gets its hash and state when the message arrives |
| value-fixed-in-prose | a `value` embed of a query inside a paragraph is stored as a saved result; `live value` stays live |
| citations-travel | a note with footnotes included on a second page shows the same footnotes there |
| inclusion-edits-source | editing included text revises its source, which changes on every page including it; a fixed inclusion refuses the edit |
| withdrawn-inclusion-visible | withdrawing an included note shows its last text dimmed with the withdrawal on every page including it |
| inclusion-cycle-cut | a page including itself through another page renders `included above` at the first repeat and terminates |
| backlinks-everywhere | a citation of a span in a message is listed in that message's and, rolled up, its session's backlinks |
| grounding-computed | agent prose with no citation is `uncited`; adding a citation makes it `cited`; a changed source makes it `changed`; operator text is `none` |

## Page templates and built-in pages

A template gives a new page its sections and query cells; built-in pages are the pages every archive starts with. Investigations and experiments are pages from their templates. The page model is [pages.md](pages.md).

### Templates

A template is a page named `template/<name>`. Instantiating it (`--template T` on `note --as page` or `save page:NAME`, or `template:` in a new working copy's header) copies its heading and query slots into the new page, each copy linked `derived_from` its template slot at that revision, and records the template's exact revision on the new page. Copies never follow later template edits, so there is one source of structure per page. **Parameters** are the saved-query parameters ([saved-queries.md](saved-queries.md#query-objects)): a template declares `params: {repo: null, since: "30d"}`, its query slots use `$repo` and `$since`, and a page binds them with `--param repo=morrow`. Empty sections render `empty — add`; a filled Checks section is not a test result.

### Built-in pages and templates

Built-in pages and templates are built into the binary and resolved by name, with no write at daemon start. Revising one writes an ordinary page under the same name, which then wins; the built-in stays readable as `page:NAME@builtin`.

| Template | Sections (t: text written by people or agents; q: live query cell; k: kept) |
|---|---|
| `investigation` | Goal (t), Assumptions (t), Alternatives considered (t), Plan (t), Evidence (excerpts, q), Findings (t), Open questions (t), Decision (the decision box) |
| `decision-record` | Context (t, excerpts), Options (t), Decision (the decision box), Consequences (t), Revisit when (the decision's `reverse_if` check, shown holding or not) |
| `plan` | Goal, Assumptions, Alternatives considered, Plan, Steps, Checks, Expected artifacts, Decision |
| `project-understanding` | Overview (t), Components (t), Decisions (q: decisions scoped to `$repo`), Open questions (q), Recent work (q: sessions in `$repo` since `$since`) |
| `guide` | Summary (t), Steps (t), Rules (t, each citing the ruling it states), Exceptions (t), Changes (q: revisions of this page's text); made for `brief: full` |
| `report` | Question (t), Method (t, the queries as cells), Results (k: figures, charts), Findings (t, cited), Caveats (t: coverage, unknowns) |
| `comparison` | Question (t), Answers (k: the compared rows), Side by side (`compare` of the fixed query cell), Verdicts (q: comparisons on those rows), Decision |
| `reading-list` | Items (cards, each `unread` until the reader's seen mark passes it), Notes (t) |
| `day`, `week` | parameter `day` or `week`: Sessions (q, by repository and harness), Decisions (q), Findings (q), Failing checks with no later pass (q), Cost (q, unknown costs hatched), Notices (q), Account (t, cited prose) |
| `project-story`, `feature-story` | `$repo` or `$feature`: per logical week, sessions, what happened (cited lines), decisions, outcomes from operator-sampled passes |
| `experiment` | Hypothesis, Units, Arms, Assignment, Exposure, Outcomes, Analysis, Decision |
| `workspace` | the web's saved tabs and columns ([web.md](#workspaces)) |
| `bundle` | a context bundle: the slots a recipient should read, with the page's title as its purpose and the manifest the brief prints |

| Page | What it is |
|---|---|
| `page:home` | the start screen: bare `polylogue` is this page rendered for a terminal ([terminal.md](terminal.md#the-start-screen)); sections Waiting, Running, Recent here, Pages changed since you looked (`edits` with `since:seen`), Open items (`open`) |
| `page:index` | every page grouped by name prefix and tag, with recent edits and wanted pages |
| `page:pinned` | what `save page:pinned` collects; pinning a row is saving it here |
| `page:cost` | the Cost view as a page ([web-views.md](web-views.md#cost)) |

Adding a section to a built-in page is an ordinary write that makes the page the operator's: `polylogue questions save page:home --live --section 'Open questions'`.

### Investigations

An investigation is a page from the `investigation` template whose subject is a `question`; it may start as a question and a selection of sessions and messages (on the web, **New page from these**). There is no separate investigation record. Four facts stay separate on it: whether a citation still matches the text it cited (its state), whether something supports a claim (`supports` links), the editorial choice to place it (the slot), and standing acceptance (an accepted judgment of a `lesson` or `method`). An intact citation does not show that a claim is true; it shows what the claim rests on.

### Experiments

An experiment is a page from the `experiment` template, for real comparisons only.

- Its assignment is a `decision` on the page with value `{units: result:<id>, arms, method: list|seeded:<seed>, assignment: {unit: arm}}`, written before any exposure. A revision of the assignment after any assigned unit's exposure is refused.
- Outcomes are `outcome` annotations or judgments per unit. `polylogue 'slots where page:exp-1 | measure experiment'` reports, per arm, the interval `[satisfied/n, (satisfied+unresolved)/n]`, never a point estimate that drops unresolved units ([measures.md](#experiment)).
- Polylogue's own output uses causal words only about a page with a fixed assignment.

### Pages in use

Each of these is a page from a built-in template, built with the ordinary verbs on the Morrow sample archive.

- **A project's living summary.** `polylogue page:morrow/architecture note 'How Morrow is put together' --as page --template project-understanding --param repo=morrow --scope repo:morrow` makes Overview, Components and the live Decisions, Open questions and Recent work. Asked with `polylogue @reviewer send 'write the Overview and Components from the last month of sessions, citing each claim' --page morrow/architecture --section Overview`, an agent reads the page, gathers citation lines with `polylogue 'messages where "zone" repo:morrow' read --format citation`, writes the sections into a working copy and checks it in. The page reads with each paragraph footnoted and marked proposed until judged, and the header counts `14 citations · 0 sources changed · 2 need citations · 6 proposals`.
- **A decision record.** `polylogue page:catalog-store edit` on a new name opens a working copy listing the templates; `template: decision-record` gives Context, Options, Decision, Consequences and Revisit when. A footnote that quotes a session is pinned to its exact span on check-in. The decision itself is `polylogue page:catalog-store note 'The catalog stays SQLite' --as decision --section Decision --evidence message:codex:01a20000-0005:msg_01a20000a11`, and the decision box shows it with its revisit check.
- **A report.** `polylogue page:report/first-build note 'First build after the index rewrite' --as page --template report`; figures go on kept (`polylogue 'sessions where repo:morrow since:30d | measure time' save page:report/first-build --kept --as chart --section Results`), and the prose states numbers as values fixed when written ([page-text.md](#values-in-sentences)).
- **A guide agents read at session start.** `polylogue page:morrow/how-we-land note 'How changes land in Morrow' --as page --template guide --scope repo:morrow --brief full`. Every session that starts in `repo:morrow` gets its text in the brief, every rule citing the message that set it. An agent that finds it wrong edits it, and its revision shows as a tracked change until the operator accepts it; briefs carry the accepted text with `1 proposed change`.
- **A weekly account.** `polylogue page:week/2026-W46 note 'Week 46' --as page --template week --param week=2026-W46`. The live sections fill from the archive; the Account is prose an agent writes from them, every sentence cited. The operator corrects a sentence with `edit` or rejects it; `polylogue 'pages where template:week'` lists every week, and `polylogue page:week/2026-W46 read --at 2026-11-23` shows the account as it stood.
- **An investigation notebook.** From a search in the web UI, **New page from these** with template `investigation` places the marked hits in Evidence; with the page active, each further `+` adds an excerpt ([web-views.md](#citing-while-reading)). Agents add findings by markup in their own output (`::finding(page=flaky-ci, section=Findings, evidence=tool:codex:01a20000-0005#call_7): …`).
- **A comparison.** `polylogue '@1,2,3' save page:retry-design --template comparison --section Answers` places three sessions and keeps them as the page's comparison set, shown side by side, with verdicts recorded by `judge`.
- **A reading list.** `polylogue @1-6 save page:reading/agents --as card` places six sessions as cards, each `unread` until the reader's seen mark passes it; `polylogue page:reading/agents read --view changes --from seen` shows what is new.
- **The home page.** Bare `polylogue` is `page:home`; `polylogue questions save page:home --live --section 'Open questions'` adds a section to it.

### Laws of templates

| Law | Property |
|---|---|
| template-params | `project-story` with `--param repo=morrow` and with `--param repo=other` gives two pages whose live slots answer different populations; editing the template changes neither |
| experiment-interval | an arm with 1 satisfied, 1 unsatisfied and 2 unresolved of 4 reports [1/4, 3/4]; revising the assignment after an exposure is refused |

## Page working copy

A page's working copy is the page as one Markdown file: what `read --format markdown` prints for a page, what `read --to FILE.md` writes, what `edit` opens in your editor, and what `import FILE.md` checks in. It reads as plain Markdown (GitHub, Obsidian and static site tools show it sensibly), diffs line by line, survives any editor and any agent's file tools, and round-trips exactly. The file is a working copy, never a second store. This page owns editing in your editor, the format and its grammar, check-in and its conflicts, importing other Markdown, and writing pages out as files. The page model is [pages.md](pages.md); the text grammar inside the file is [page-text.md](page-text.md).

### Editing a page that does not exist

| Selection | The file |
|---|---|
| a page name that does not exist | a new working copy whose header lists the templates; saving creates the page |

### Refusals beside their elements

- **Refused parts reopen.** When any part is refused, the editor opens the file again with the refusal beside each refused element and your text kept below it:

  ```markdown
  <!-- refused: conflict, the current revision is r4 by codex:01a20000-0006; your text is kept below -->
  ```

  The parts that were not refused are already committed; closing the file unchanged leaves the refused ones unwritten.

### The full working-copy format

````markdown
---
page: flaky-ci
title: Why is CI flaky on Fridays?
template: investigation
about: annotation:01JA7Q2MXK4V9R3T8N6P0WZ5C1
layout: linear
brief: contents
scope: [repo:morrow]
base: page 01JA9XK2MV revision 4 position 48390
---

<!-- slot 1ab2 heading -->
## Evidence

<!-- slot 9kd2 excerpt fixed -->
> Found a bug: "next friday" evaluated on a Friday returns the same day instead of a week later.
> — model, codex:01a20000-0005, 5 Oct 2026 16:25 CEST <span:message:codex:01a20000-0005:msg_01a20000a11#c=0-96> b3:4be1c07d

<!-- slot 3fq7 query -->
```query table
tool_calls where command~"cargo test" outcome:error repo:morrow since:7d
```
<!-- generated: run 01JE5M2Q at position 48390, 3 rows; not checked in -->
| time | session | command | outcome |
|---|---|---|---|
| Oct 05 16:14 | codex:01a20000-0005 | cargo test | error · exit 101 |
<!-- /generated -->

<!-- slot 1ab3 heading -->
## Findings

<!-- slot 7q2m r3 · finding · by codex:01a20000-0006 · proposed -->
::finding: weekday_offset() compared with `>=` where it should use `>`; strict mode fixes it.[^1]

[^1]: "uses >= where it should use >" — model, codex:01a20000-0005, 5 Oct 2026 16:25 CEST <span:message:codex:01a20000-0005:msg_01a20000a11#c=88-121> b3:9c1e2f4a

<!-- slot 4hq1 r2 · note · by operator · also on page:morrow/architecture -->
The parser has no clock of its own; every relative date goes through [`weekday_offset()`](file:src/parse.rs@4e1d2c9#L40-L58).

<!-- slot 2mn8 text -->
![](page:morrow/architecture#parser "text")
<!-- generated: page:morrow/architecture#parser at position 48390; edit it there -->
### Parser
The parser turns phrases into dates…
<!-- /generated -->

<!-- slot 1ab4 heading -->
## Open questions

::question: Does the parser cache survive a zone change?
````

The last paragraph has no slot comment: someone just wrote it, and check-in makes it a question and its slot.

- Changing `fixed` or `current` and editing conflict regions work in a working copy.

### Grammar of the full format

- **Header.** YAML front matter with `page` (the name; changing it renames the page), `title`, `template` (honoured only when creating), `about`, `layout`, `brief`, `scope`, `params` and `tags`; `base` is written by Polylogue and names the page root, its revision and the position the file was read at. A file without `base` creates a page, named by `page`, else by the file name; naming a page that exists is refused with its `edit` line. Unknown keys are refused, listing the known ones. The title lives in the header, so the body's top-level sections are `##`; a `#` line is refused with that reason.
- **Slot comments.** An HTML comment on its own line directly before an element: `<!-- slot ID [rN] [WORD]… -->`. Check-in reads the slot ID (a short prefix unique within the page), the base revision `rN`, `fixed` or `current`, and `N parts` (the element count of a note with several elements); every other word (kind, author, `proposed`, `also on …`) is written for the reader and ignored. Comments are invisible in rendered Markdown.
- **Text.** A paragraph, list, quotation, table or fenced block is one element, and one element is one slot unless its slot comment says `N parts`. A paragraph may open with the markup prefix `::kind(args): ` for kinds other than `note`; the arguments are the markup's (`reverse_if=`, `replies_to=`, `evidence=` …, [annotations.md](annotations.md#markup)).
- **Links, citations, embeds and inclusions** are the Markdown forms of [page-text.md](#the-four-relations). A slot's footnote definitions follow its element, before the next slot comment; labels are unique within the file and numbered page-wide.
- **Excerpt.** A quotation followed by `— LABEL · REF · STATE`. The slot owns the reference and hash. Its printed source line is for the reader.
- **Embed or inclusion.** A paragraph holding only `![caption](REF "form")`.
- **Query.** A fenced block whose info string is `query [FORM] [saved result:ID]`; its content is the question.
- **Generated regions.** `<!-- generated: … -->` … `<!-- /generated -->` after an embed, query or section inclusion: rows, cards and included sections, written for reading and never checked in.
- **Conflicts.** [Conflicts](#conflicts) have their own region form.

### Check-in of the full format

`polylogue import .page/flaky-ci.md` recognises the header and checks the file in as one request, committed or refused element by element, with one undo line for everything it wrote. `edit` does the same when the editor exits.

| In the file | Check-in |
|---|---|
| text under a slot comment changed | a revision on `rN`; if `rN` is no longer current, that element alone is refused `conflict`, naming the current revision |
| a `::kind` prefix changed | a revision with the new kind |
| an element with no slot comment | a new annotation (kind from its prefix) and a slot, under the heading above, between its neighbours |
| a heading line added, renamed or re-levelled | a heading slot written or revised |
| a slot comment in a new place | a slot move: new parent and position from its neighbours |
| a slot comment gone | nothing; the reply lists `2 slots missing, not withdrawn`; `--withdraw-missing` will withdraw those slots, and what they showed survives |
| `fixed` ↔ `current` changed | a slot revision of its mode |
| an excerpt's quote trimmed | the excerpt narrows to the trimmed text's span (contiguous, or with `…` gaps in order); text that is not in the source is refused: `this text is not in codex:01a20000-0005` |
| a new quotation with a source line | cite by quote ([page-text.md](page-text.md#cite-by-quote)): a new excerpt slot |
| a footnote's quote edited, or a footnote giving a container and a quote | resolved by quote within that container |
| a footnote reference removed from text | committed; the reply lists `slot 7q2m: removed citation [^1] (codex:01a20000-0005)`, and the paragraph's grounding is computed again |
| an embed's form changed | a slot revision |
| a query's text changed; `saved result:ID` removed; `kept` added | a new question; back to live; a new saved result now |
| a value's alt text | ignored: it is the rendered value |
| a generated region edited | ignored; the reply says so and names where to edit (the source page) |
| a conflict region left with one text | one revision revising both heads |
| the header edited | a revision of the page record (a changed `page` renames it) |

The reply lists what was written and what was not:

```text
page:flaky-ci · 4 revisions, 1 move, 1 new question · 3 citations pinned
refused 1: slot 4hq1 conflict, the current revision is r3 by codex:01a20000-0006
removed citation: slot 7q2m [^1] (codex:01a20000-0005)
1 paragraph has no citation (shown as citation needed)
ignored: edits in 1 generated region; edit page:morrow/architecture#parser there
```

The reply also prints an undo command carrying the exact written references on standard input to `polylogue - withdraw --all`.

Reading a page out and checking it in unchanged writes nothing. Per-element refusal is the same per-line refusal annotation lines get ([annotations.md](annotations.md#annotation-lines)).

### Conflicts

Two current revisions of one annotation (written on two machines from one base, [annotations.md](annotations.md#current-revisions)) are written into the working copy as a conflict region:

```markdown
<!-- slot 7q2m conflict: keep one text -->
<!-- r3 by operator -->
weekday_offset() compares with `>=`; strict mode fixes it.
<!-- r3 by codex:01a20000-0006 -->
weekday_offset() compared with `>=` where it should use `>`.
<!-- /conflict -->
```

Leaving one text (edited or not) and checking in writes one revision that revises both heads. A conflict region left with both texts is refused for that slot.

### Writing pages out

- **A static site.** `read --to DIR --format html` of one or more pages writes each page as a self-contained HTML file (inline CSS, no scripts): links between written pages are relative; citations are footnotes carrying the quote, source label, reference and hash; included sections are inlined; popups for written targets are CSS-only disclosures. Links to anything not written stay as their references in text, and cited sessions are not written unless they are selected. `polylogue 'pages where name:morrow/*' read --to site/ --format html`.
- **A Markdown folder.** `read --to DIR --format markdown` writes each page's working copy with relative links between written pages. The front matter (`title`, `tags`) is what Quartz, Obsidian and other static site tools read, so one Markdown form serves editing and publishing, and pages can be written into an existing Markdown site as a folder of it: `polylogue 'pages where name:morrow/*' read --to site/polylogue/ --format markdown`.
- **Local files only.** Writing pages out writes files in the named directory and nowhere else; nothing is uploaded or sent. Each file is named after its page (`morrow/architecture` becomes `morrow/architecture.html`) and carries no session ID, user name or machine name in its name. Labels follow `--neutral-names` ([reading.md](reading.md#neutral-names)): the human is shown as `you`, or as `user` with the flag. The text is quoted as stored, with nothing masked, as in every reading; publishing the files anywhere is a separate act of whoever holds them.
- Agents and scripts check a page out with `read --to .page/` and back in with `import .page/flaky-ci.md`; a page exported as Markdown can be checked in the same way while its header carries `base`.

### Laws of the working copy

Each law is a property with a test on the Morrow archive through the real daemon.

| Law | Property |
|---|---|
| checkout-checkin | `read --to`, an edit of one element and `import` write one revision; with that element's base moved it alone is refused `conflict`; a moved slot comment becomes a move, a new paragraph a note slot |
| working-copy-roundtrip | reading a page to Markdown and checking it in unchanged writes nothing; every form in [The format](#the-full-working-copy-format) survives the round trip |
| excerpt-trim-narrows | trimming an excerpt's quote in the working copy narrows the span; adding a word not in the source is refused |
| edit-opens-editor | `edit` with no text on a terminal checks in what the editor saved and reopens refused elements with their reasons; off a terminal it is refused with the `read --to` and `import` lines |
| markdown-import | a plain Markdown file with headings, a wikilink and a footnote becomes a page with sections, a red link and an outside citation |

## Pages

A page is a named, ordered arrangement of the archive: sections, and under them slots, each holding one thing. A slot holds a paragraph of text, an excerpt of captured text, a live or kept query, a figure, a session or tool call shown as a card, or another page's text. Text is Markdown, and inside it a sentence can link, cite the exact words it rests on, show a value from a query, or include another note or section. A page is how the current state of a piece of work reads without scrolling back through transcripts: a project overview, an investigation, a decision record, a guide agents read at session start, a weekly account, a comparison, a reading list and a context bundle are the same arrangement under different templates.

- **The record.** `page` is an annotation keyed by the page's name, with value `{title, layout: linear|board|table, template?: page:<root>@<rev>, params?: {name: value}, brief: off|contents|full}`. It may link `about` its **subject** (a `question` for an investigation, a `decision` for a decision record, `repo:` or `cwd:` for a project page, a session or a file) and carry `scope` links (`repo:`, `cwd:`) that briefs use to find pages for a session. One page is current per name.

| Slot | Fields | Holds | Shown as (default form) |
|---|---|---|---|
| text | `about` an authored annotation, form `text` | a note, finding, decision, question, claim … written on or brought to the page | a paragraph in the reading column, with its citations |
| heading | `heading` | a section title | a heading; the section is the heading and what sits under it |
| excerpt | `about` a span, message, block, tool call output or file lines | captured text quoted exactly | a quotation with its source line and check mark |
| embed | `about` a session, message range, tool call, attachment, saved result, figure, `url:`, `sinex:<kind>/<id>` reference or page | a thing shown in place | a card, a table, a value, a chart, a transcript range |
| live question | `query`: query text, `query:<hash>` or `query:NAME(params)` | a question evaluated using the reader's context | a table, list, count, value or chart |
| kept result | `about` an exact `result:<id>` | previously kept rows, with their accepted query origin | a table, list, count, value or chart, with its run |
| included text | `about` another annotation, a page section or a page, form `text`, its home elsewhere | text that lives elsewhere, in step with its source | text flowing in the column, its origin in the margin |

- **Anchors.** `page:NAME#ANCHOR` addresses a section or slot: ANCHOR is a heading's slug (`#open-questions`) or a slot's short ID (`#7q2m`). It is stored as `page:<root>#<slot root>` and printed with the current slug, so renaming a heading breaks no link ([references.md](references.md#forms)).

### Every form

A form says how a slot shows what it holds. Each kind of target has a default and a closed set of forms. `save page:NAME --as FORM` and the title part of an embed (`![…](REF "FORM")`) set it. A page never cuts silently: a form that shows part of something says how much it left out and links the rest.

| Target | Default form | Other forms | Shows |
|---|---|---|---|
| annotation (note, finding, decision, question …) | `text` | `card` | `text` flows in the column with its citations; `card` frames it with kind, author and state |
| span, block | `excerpt` | `card` | the exact text, a source line, the quote check |
| message | `excerpt` | `card`, `full` | the whole message text; over 40 lines, head and tail with the exact omitted count and **read whole** |
| message range | `full` | `card` | a dialogue reading of the range (`--view dialogue`), within the slot's share of the budget |
| session | `card` | `full`, `excerpt` | card: title, origin, when, cost, outcome, notes, live state; `full` the dialogue view; `excerpt` its first prompt and last reply |
| tool call | `card` | `full` | the one-line form; `full` the family body ([transcripts.md](transcripts.md)) |
| attachment | `full` | `card` | images inline; other files as a chip with **Download** |
| saved result, `result:<id>#<row>` | `table` | `list`, `count`, `chart`, `compare`, `value` | the stored rows, marked `stored rows, not run again` |
| query (live) | `table` | `list`, `count`, `chart`, `value` | the rows at this read, its run and position; `pending` until it answers |
| figure (a saved query with a denominator) | `value` | `chart`, `table` | value, denominator, unknown count, exactness ([saved-queries.md](saved-queries.md#figures)) |
| page | `card` | `text` | `card`: title, open items, last change; `text` includes the whole page |
| page section `page:X#anchor` | `text` | `card` | the heading and what sits under it |
| `file:PATH@COMMIT#La-Lb` | `excerpt` | `card` | the lines with their numbers |
| `url:` | `card` | — | the stored text of the link; reading never fetches it |
| `sinex:<kind>/<id>` | `card` | `excerpt` | resolved through Sinex in primary mode, `unavailable` otherwise |

`compare` is the side-by-side view ([reading.md](reading.md#compare-and-blind)); on a saved result it may be read `--blind`.

| To | Line |
|---|---|
| open a page in your editor (a new name makes a new page) | `polylogue page:flaky-ci edit` |
| make a page from a template without the editor | `polylogue page:flaky-ci note 'Why is CI flaky on Fridays?' --as page --template investigation` |
| put a saved chart on it | `polylogue 'tool_calls since:30d \| measure usage' save page:report/first-build --saved --as chart --section Results` |
| get citation lines to paste | `polylogue @2-4 read --format citation --to clipboard` |
| move a slot | `polylogue page:flaky-ci#7q2m save page:flaky-ci --section Findings --after page:flaky-ci#4hq1` |

- **`edit`** with no text, on a terminal, writes the selection to a private temporary file as its working copy (a page; one note as its text; several notes as one file), opens `$VISUAL` or `$EDITOR`, and checks the file in when the editor exits. On a page name that does not exist, it opens a new working copy whose header lists the templates. Refused parts reopen with their reasons. Off a terminal and over MCP it is refused with the `read --to` and `import` lines ([page-working-copy.md](page-working-copy.md#editing-in-your-editor)). With text, `edit` revises each selected annotation as everywhere ([annotations.md](annotations.md#edit)).
- **`note TEXT --as page`** on `page:NAME` writes the page record: TEXT is its title; `--template T`, `--param KEY=VALUE` (repeatable), `--layout linear|board|table`, `--about REF` (the subject), `--scope REF` and `--brief off|contents|full` set the rest. It creates the page, filling a red link, or revises it.
- On any other selection, `note … --page NAME --section S` writes the note about its rows and also places it.
- **TEXT is Markdown with references.** Links, footnote citations, embeds, values and query cells written in a note's text become link rows in the same write; a citation may give a source and a quotation instead of a span, and the write finds the exact span ([page-text.md](page-text.md)). `-` reads the text from standard input.
- **`save page:NAME`** on a selection writes one slot per row. `--as FORM` sets the [form](pages.md#forms); `--fixed` shows exact revisions; `--section S` and `--after SLOT` place them; `--live` places the selection's question as one live query slot instead; `--kept` keeps the rows as a new saved result and places that as one slot; `--x`, `--y`, `--w` and `--h` give the slot's place in the board layout, in grid cells. `@N.M` selects the `span:` of hit M of row N, so a search hit goes on as an excerpt of exactly the matched text. Each occurrence gets an independent slot, even when the same row already appears in the section. Withdrawing one occurrence leaves the others in place. A page that does not exist is created with its name as its title, from `--template T` when given. The word `page:NAME` after `save` is never a saved query's name, since saved names cannot contain `:` ([saved-queries.md](saved-queries.md#saving-to-a-page)).

Discussion is annotations about a page or its parts that are not placed on it: challenges, caveats, questions and replies. `note` on `page:X` without `--section` (and not `--as heading` or `--as page`) writes about the page and places nothing; on `page:X#ANCHOR` it writes about that section or slot. Discussion shows in the margin beside what it is about and in the page's discussion panel ([web-views.md](#the-page-view)), and in the terminal as a count under the slot with the line that reads it.

- `polylogue page:flaky-ci#7q2m note 'which test?' --as question`
- **`read`** of a page renders it in the linear layout: the header (title, template, subject, the counts `14 citations · 1 source changed · 2 need citations · 6 proposals`), then headings and slots in order with what each shows in its form, the decision box, open items, members with their live state, and the **Cited and linked** block of everything that places, links, cites or includes the page ([page-text.md](#backlinks)). Citations show as footnotes under their slot; included text flows with its origin; stubs render `empty — add`. Alternates follow the reader's setting for every shown and included annotation ([annotations.md](annotations.md#alternates)).
- **`--view contents`** is the generated contents, an agent's starting point on a page the way `AGENTS.md` is for a repository: the title, the members, each slot with its anchor, reference and one line (kind, author, state, grounding, title or first line), the open items, the lines that read further, and the position it read at. It is computed at each read, never stored or written by hand. Over MCP it is also the resource `polylogue://page/<root>/contents` ([agents.md](agents.md#resources)).
- **Paging.** A page reads within its budget like any reading; each embed and inclusion renders within its own share of the page budget and says what it left out; over MCP a page read pages at 4,000 tokens with a cursor. A cursor resumes a slot or the next one under the same read cut. A changed archive requires a fresh Page read. A page with 50,000 slots pages its contents and its rendering by cursor.
- Every page read reports the position it read at, so the next `--from POSITION` is cheap. `polylogue page:flaky-ci read --to browser` will open it in the web UI in its own layout ([web-views.md](#pages-on-the-web)).

### Drawn layouts

One set of slots renders in three layouts, chosen by the page's `layout`:

- **linear**: slots in tree order under their headings, like a wiki article; the terminal always renders this layout;
- **board**: slots as cards placed by `x`, `y`, `w`, `h`, headings as frames, which only this layout reads; every reading returns them with the slot;
- **table**: slots as rows with kind, target, form, mode, target state, author, grounding and last change.

### Open items and the decision box

Both are computed when the page is read, from links ([annotations.md](annotations.md#reading)), never stored.

- **Open items** are the `question`, `goal` and `problem` annotations the page's slots show, or that are scoped to the page, whose work-item state is open (not answered, achieved, decided or withdrawn), plus anything blocked through a `blocks` link. Each carries "unresolved since T" with how far capture reaches. The built-in saved query `open` lists them across every page ([saved-queries.md](saved-queries.md#built-in-saved-queries)).
- **The decision box** shows the current `decision` annotations about the page's subject, or about the page itself when it has no subject. Each shows its value, alternatives, constraints and `reverse_if`, its author, the judgments of the judges the reader counts, its revision history, its circle marker and whether its revisit check currently matches. With no decision it shows `no decision yet`. A decision does not answer the subject question.

### Staleness and circle markers

Reading a page marks two things from stored revisions, with no model involved:

- **Staleness.** A `current`-mode note whose shown revision was written before later findings or decisions were placed on the same page is marked `written before 2 findings and 1 decision on this page`. Revising the note clears the mark. A cited text that changed is the separate state `source changed`.
- **Circle marker.** A decision or note whose current value equals an earlier, non-adjacent revision of the same root is marked `returned to the position of revision 1 (Nov 06)`. A → B → A is marked; A → B → C is not.

A query on a page is a slot: the question as text (a ```` ```query FORM ```` fenced code block in Markdown, [page-text.md](#embeds-in-text)) or a saved query with parameters (`![](query:failing(repo=$repo) "table")`).

- **Forms**: `table` (the default), `list` (references with one line each), `count`, `value` (a figure: value, denominator, unknown count, exactness), `chart` (measures and aggregates drawn as the Analysis view draws them; on a terminal a one-line spark of the series and the table) and `compare` (saved results only). A measure or figure on a page is a cell: `polylogue errors-30d save page:report/first-build --as value` places it kept, since a figure's rows are not archive things, and `--live` keeps it running ([saved-queries.md](saved-queries.md#saving-to-a-page)).
- **A value inside a sentence is fixed when the sentence is written**, so the sentence keeps saying what it said ([page-text.md](#values-in-sentences)).
- **The page's review queue** is `review` narrowed to the page: `polylogue 'annotations where referenced_by:page:flaky-ci NOT author:operator judged:unknown' pick judge accept`, where the picker's judge keys record accept, reject and defer row by row ([terminal.md](terminal.md#keys)). The web header's `6 proposals` walks the same set ([web-views.md](#proposals)).
- **The operator's own text** is never marked proposed and never flagged uncited: his statements are the record ([page-text.md](#grounding)).

An agent sees how its text fared in `read` and in its next brief: `your 6 paragraphs on page:flaky-ci: 4 accepted, 1 rejected, 1 proposed` ([agent-context.md](agent-context.md#pages-here)).

- **`--view changes --from POSITION|seen [--until POSITION]`** is the page diff: slots added, moved (old and new heading and neighbours), withdrawn and restored; shown annotations revised (with a word diff), judged or withdrawn; citations whose source changed; and live query slots whose rows changed where a baseline exists (a watch or a kept result). It is a function of the records between two positions, and an empty diff is empty. `seen` is the reader's seen mark ([reading.md](reading.md#ranges)).
- **Staleness against new findings** is the marker above; a page's text written before a source changed shows the source change on its citation ([page-text.md](page-text.md#when-a-source-changes)).
- **Watching a page.** `polylogue page:flaky-ci save --watch` writes a watch named after the page over `annotations where referenced_by:page:flaky-ci`: slots and shown annotations, compared by kind, target, key and value, so revisions count as changes, and a citation whose source changed is one of its events. It delivers notices like any watch ([operations.md](operations.md#notices)) and never starts or resumes an agent.
- **Renaming in the working copy:** change `page:` in the working copy's header (`polylogue page:old-name edit`).

### Finding pages by built-in queries

| To | Line |
|---|---|
| every page, by prefix and tag, with recent edits and wanted pages | `polylogue page:index read` |
| list pages | `polylogue pages` |
| recent changes to pages, newest first, with author and page | `polylogue edits` · `polylogue 'annotations where referenced_by:page:* since:seen | sort by at desc'` |
| wanted pages: names linked or placed that no page carries, with how many link to each | `polylogue wanted` |
| orphaned pages: no page places, includes or links them | `polylogue 'pages where linked_from:0'` |
| pages whose citations changed, and agent text with no citation | `polylogue changed-sources` · `polylogue uncited` |
| pages that mention words, in titles or in the text they show | `polylogue 'pages where "zone change"'` |
| what links to, places or cites a page or anything else | `polylogue 'links where target:page:flaky-ci'` · `polylogue 'pages where shows:codex:019d0f2a'` |
| templates | `polylogue 'pages where name:template/*'` |

`edits`, `wanted`, `changed-sources` and `uncited` are built-in saved queries ([saved-queries.md](saved-queries.md#built-in-saved-queries)). A plain-word search also names the pages that match ([search.md](search.md)). The watchlist is a watch on each page, and the home page's section Pages changed since you looked is the same query with `since:seen`.

### More of pages elsewhere

- **Briefs.** `polylogue page:NAME brief` is the page as a brief: its contents view, open items and decision box, then its text and its slots' targets in budgeted depth. Pages in a session's scope enter its session-start brief by their `brief` setting: `full` pages as their text, every line cited, after the operator's own notes and before recent sessions (a page that does not fit is given as its contents plus the line that reads it); `contents` pages listed with open items, changes since that role last looked and `N sources changed`; `off` pages not at all ([agent-context.md](agent-context.md#pages-here)). Briefs carry accepted text, with `N proposed changes` where an agent's revision is waiting.
- **Agents.** An agent uses a page when the page is in its scope or named to it (in a send, a brief or the task it was given). It writes with the same steps as everything else (`note` with Markdown text, `page` and `section`; `save` with `name: "page:X"`, `section` and `as`; `import` of a working copy it wrote with its file tools), drafts by citing what it relies on, and sees its text proposed until judged ([agents.md](agents.md), [page-text.md](#grounding)). `polylogue://page/<root>/contents` is its starting point on any page; `--view changes --from seen` is the re-entry read.
- **Context bundles.** A page from the `bundle` template is a named context bundle, so `polylogue page:release-context brief --for codex:019d0f2a` builds it for that session.
- **Queries.** The units `pages`, `slots` and `links` list pages, their slots and every reference written in text or placed; `referenced_by:page:X` on any unit matches the rows a page places, at that unit's grain (nested pages followed, cycles cut); `pages` and `cited_by` on every unit list the pages that place a row and the citations of it or inside it ([query.md](query.md#units-and-fields)).
- **Judgments** act on text slots' annotations; a judging pass over a page's text is a pass whose population is `polylogue 'annotations where referenced_by:page:flaky-ci' save` ([judging.md](judging.md)).
- **Alternates.** A page read follows the enabled alternates for every shown and included annotation, marked where they replace the original. Translating a page is one request: `polylogue page:flaky-ci note '' --as translation:pl --parts parts.jsonl`, each part's `of` a shown annotation. A page in two languages is one page with alternates, never two pages ([annotations.md](annotations.md#alternates)).
- **Sends.** `send … --page P --section S` asks for the reply in that section ([Reply placement](#reply-placement)).
- **Primary mode.** Pages, slots and their notes travel to Sinex as authored records like every annotation, applied from the confirmed stream; `sinex:<kind>/<id>` references link, cite and embed Sinex events and materials, resolved through Sinex ([primary-mode.md](primary-mode.md)).

### Members of pages with roles

A **member** is an alias for a session: a `member` annotation whose key is the alias, `about` the session, optionally linked `role_of role:<root>` and `member_of page:<root>`. Without a page it is a global alias. Roles are [session-control.md](session-control.md#roles).

- `polylogue codex:019d0f2a note reviewer --as member --page flaky-ci --role reviewer` names the session `@reviewer` on `flaky-ci` as an instance of `role:reviewer`; the note's text is the alias, so aliases stay keys.
- On a page, each member shows its resolved session's live state, its role, and its last activity on the page (the newest slot or shown annotation it wrote).

### Reply placement

`polylogue @reviewer send 'fold the findings into the overview' --page flaky-ci --section Overview` records, on the delivery, the page and heading where a reply belongs. An annotation that replies to that delivery (`--replies-to delivery:<id>`, or `replies_to=` in a marker) and names no page of its own is placed in that section by the same request, authored by the reply's author. A marker's explicit `page=` wins. One reply is placed once: the slot's ID derives from the reply's ID, so re-parsing writes nothing new.

| Operation | Budget | How |
|---|---|---|
| a query cell | within the Page read's deadline | bounded preview, with a fresh listing action |
| `changed-sources` over all citations | the search class | each message stores the hash of its text when written and each citation the hash of the cited text (`seen_hash`), so changed citations are found by comparison and only those are read |
| `--at` and the page diff | 300 ms, plus 100 ms per 1,000 changes | revisions current at a position, from the revision graph |

### Laws of pages

Each law is a property with a test on the Morrow archive through the real daemon.

| Law | Property |
|---|---|
| page-holds-references | an investigation built from the template with a message slot, a saved result, a live query and a `::finding(page=…, section=Findings)` marker stores one page record, heading slots, slots and the finding, and no copy of the quoted message text |

| Law | Property |
|---|---|
| page-diff | `read --view changes --from POSITION` lists exactly the changes after that position |
| anchor-survives-rename | `page:X#findings` written before the heading is renamed still opens that section |
| subject-decision-box | the decision box shows exactly the current decisions about the subject; recording one does not answer the subject question |
| open-items-computed | answering a question on a page removes it from open items, and withdrawing the answer brings it back, with nothing stored about the page |
| circle-marker | a decision revised A → B → A shows `returned to the position of revision 1`; A → B → C shows nothing |
| staleness | a `current`-mode note written before a later finding was placed on its page shows `written before 1 finding`; revising the note clears it |
| reply-placement | a marker replying to a delivery sent with `--section Findings`, without `page=`, writes one slot under Findings; re-parsing writes none |
| watch-never-starts | a page watch firing while its member's session has ended produces a notice and no harness process |
| referenced-by-grain | `messages where referenced_by:page:X` returns the messages of a message-range slot and none of a session slot's messages; a page that nests itself terminates |

## Query language

- `word~` is an approximate text term ([search.md](search.md)), and `similar:REF` ranks by a reference's own stored vectors.

### Units

| Unit | Rows |
|---|---|
| `attachments` | the files attached to messages, as parsed ([sessions.md](sessions.md)) |
| `pastes` | paste spans: content hash, source of the span, state, message and session; `group by hash` gives repeats |
| `commits` | commit and pull-request links |

- **Counts and content fields** include `since_session:<ref>`.

### Fields

- **Annotation fields**, on `annotations` and as conditions on any unit through `kv:`: `kind`, `key`, `value`, `author` (`operator`, `unattributed`, a session ID), `agent`, `via`, `about`, `evidence`, `scope`, `origin`, `current`, `conflict`, `withdrawn`, `judged`, `judged_by`, `expired`, `changed_since`, `waiting`, `pass`, `rubric`, `on` (a comparison's dimension), `answered` (a question with a current reply), `open` (a question, goal or problem whose work is open, or anything blocked; [pages.md](#open-items-and-the-decision-box)), `request` (the request that wrote it, for the undo line of a many-row write), `root` (its first revision, so `root:X withdrawn:*` is a note's history), `links_to` (what links to a reference) and `grounding` (`cited`, `changed`, `uncited` or `none`; [page-text.md](#grounding)). On any unit: `tag:<name>[:<value>]`, `title:`, `kv:<kind>.<key>=<value>`, `hidden:`, `referenced_by:<ref>`. Grain is strict: an annotation about a session never matches its messages.
- **Page fields** on `pages`: `name`, `reference` (`page:NAME`), `title`, `layout`, `template`, `about` (the subject), `scope`, `brief`, `shows` (a reference a slot shows), `slots` and `sessions` (counts), `open_items`, `last_change` (the newest write of the page record or one of its slots), `root` (the first revision of the page record, which stored references hold), `author`, `linked_from` (how many pages place, include or link to it; `linked_from:0` finds orphaned pages), `citations`, `changed_sources` (citations whose source changed, went missing or was withdrawn), `uncited` (paragraphs that need a citation) and `proposals` (text awaiting the operator's judgment; [pages.md](pages.md#authorship-and-proposals)). On `slots`: `id`, `reference` and `root` (the slot's annotation), `page` (the page's name), `parent` (the heading slot it sits under), `pos`, `mode` (`current` or `fixed`), `form`, `shows`, `shows_kind` (the kind of target), `heading`, `is_query`, `query` (the live or kept query), `author`, `created_at`, `target_state` and `grounding`. A page a slot or a link names prints by the page's current name; the stored reference holds its root, so a rename changes what prints and nothing stored. `polylogue 'pages where shows:codex:019d0f2a'` lists the pages that place a session; `polylogue 'pages where "zone change"'` matches page titles and the text of the annotations a page shows ([pages.md](pages.md#finding-pages)).
- **Where a row is placed, linked or cited.** On every unit, the field `pages` lists the pages that place a row, `cited_by` the citations of the row or of something inside it (a citation of a span counts on its message and, rolled up, its session), and `group by page` counts a row under each page. `referenced_by:page:X` matches the rows page X places, at the unit's grain: `polylogue 'messages where referenced_by:page:flaky-ci'` gives the messages its slots show. Nested pages are followed and cycles cut; a live query slot places its query, not the rows it shows. Every link of a current annotation to a target, with its role, is a row of the unit `links` (columns `record`, `record_kind`, `role`, `target`, `target_kind`, `target_state`, `page`, `author` and `at`; roles `about`, `evidence`, `mentions`, `cites`, `embeds`, `slot_of`, …): `polylogue 'links where target:codex:019d0f2a role:cites'`, `polylogue 'links where role:cites target_state:changed'`. `page` names the pages that place the link's record: the page itself for a page record, a slot's page, and the pages whose slots show the record. The `revises` and `withdraws` links are the revision graph, which decides which annotations are current, and are not rows.
- **Sequences.** `seq all(…)` gives every, overlapping match, and match rows carry `gap_steps` and `gap_time`.
- **Further transforms** of the language: derived keys (`program(command)`, `fingerprint(text)`), `| series`, `| extract number before "MB/s" as rate`, `| cluster by similar [k:20]`, and `let` names within one query.

## Reading

- **Cited and linked.** Every object's reading ends with a block listing the pages that place it, the notes and pages that link to it, the citations of it or inside it, and its inclusions: exact matches first, then those inside it rolled up (`2 citations inside this session`) ([page-text.md](#backlinks)).

On a page, `changes` is the page diff between two positions, `--from POSITION|seen [--until POSITION]` ([pages.md](pages.md#reading)).

The neighbouring sessions of a session are a query too, not a view: the query term `related:REF` ([measures.md](measures.md#sessions-work-and-comparison)).

### Formats and destinations of `read`

| Format | For |
|---|---|
| `citation` | footnote definitions ready to paste into page text, one per item (a query of messages gives one per hit): `[^1]: "exact text" — author, origin, local time with zone <span:…> b3:HASH`, the BLAKE3 hash of the quoted text ([page-text.md](page-text.md#citation-lines)) |

| Destination | Delivers |
|---|---|
| `clipboard` | Markdown, through the host's tool: `wl-copy` first on Wayland, then `xclip` or `xsel` on X11, `pbcopy` on macOS; with none available it fails naming the tools tried and the session type detected |
| `browser` | HTML: the live web UI page for the reading when the daemon serves the web (`/s/SESSION?view=…`), otherwise a self-contained file under `$XDG_RUNTIME_DIR/polylogue/<key>/read/`, opened in the browser; Polylogue removes its own files there older than one day at the next use. The chosen view carries over |

### Alignments of the compare view

The `compare` view shows facts in its column headers and takes three more alignments: `lineage` (shared ancestry: a fork and its parent from the branch point), `time` (wall-clock time) or `file` (edits to the same file side by side): `polylogue '@1,2' read --view compare --align file`.

### Further traces

- for a quote or paste, the earlier messages the same text first appeared in, and its later occurrences;
- for a file line, the diff of the edit that last wrote it, and the calls before it that touched the line.

## References

| Form | Names |
|---|---|
| `page:<name>@builtin` | the built-in page of that name |
| `page:template/<name>` | a template |

| Form | Names |
|---|---|
| `page:<name>#<anchor>` | a section or slot of a page. The anchor is a heading's slug (`page:flaky-ci#open-questions`) or a slot's short ID (`page:flaky-ci#7q2m`). It is stored as `page:<root>#<slot root>` when written and printed with the heading's current slug, so renaming the page or the heading breaks no reference |

A source may be given as any container and a quotation, a session included (`[^1]: "returns the same day" <codex:01a20000-0005>`).

## Saved queries

"Which queries use this one" and "what did this run depend on" are queries over `queries`.

- **Pinning** a row is saving it to the built-in page `pinned` (`polylogue @2 save page:pinned`).

`save page:NAME` places the selection's rows on page NAME, one slot per row, creating the page when it does not exist; `--section S` and `--after SLOT` place them, `--fixed` shows exact revisions, `--live` places the query as one live query cell, `--kept` places a newly saved result as one fixed query cell that keeps its query beside it so it can run again, and `--template T` shapes a new page. `--as FORM` says how the slots show what they hold (`card`, `excerpt`, `text`, `full`, `table`, `list`, `count`, `value`, `chart`, `compare`); without it each kind of target takes its default form ([pages.md](pages.md#forms)). Saving a row the page already shows in that section moves its slot. The rules are [pages.md](pages.md#writing); live and fixed query cells are [pages.md](pages.md#queries-on-pages).

```console
$ polylogue 'tool_calls since:30d | measure usage' save page:report --saved --as chart --section Results
```

A [figure](saved-queries.md#figures) on a page is saved as a value: `polylogue errors-30d save page:report --as value` shows its value, denominator, unknown count and exactness. A figure's rows are not archive things, so without `--live` it goes on as a fixed query cell showing the figure as it stood when saved; with `--live` it runs each time the page is read.

A page's earlier version is read with `--at`, not saved: nothing is stored for it ([pages.md](pages.md#time-and-checkpoints)). `polylogue page:flaky-ci save --watch` watches the page's changes, named after the page ([Watches](saved-queries.md#watches)). So one verb keeps a query, its rows and rows on a page.

The built-in saved queries about pages:

| Name | Text |
|---|---|
| `edits` | `annotations where referenced_by:page:* \| sort by at desc` (changes to pages, their slots and the annotations they show, newest first, with author and page; what changed since you looked is `polylogue 'annotations where referenced_by:page:* since:seen \| sort by at desc'`) |
| `wanted` | `links where target_kind:page target_state:waiting \| group by target \| count` (page names linked or placed that do not exist, with how many link to each) |
| `changed-sources` | `links where role:cites target_state:(changed missing withdrawn) \| group by page` (citations whose source changed, went missing or was withdrawn) |
| `uncited` | `annotations where referenced_by:page:* grounding:uncited` (text on pages written by anyone but the operator with no citation) |

Pages add grouping by page to `open`; the page-specific queries below `open` join it when page links and slots are available.

Built-in pages (`home`, `index`, `pinned`, `cost`) and page templates sit beside the built-in saved queries, built in and overridden the same way ([pages.md](#page-templates-and-built-in-pages)).

- **A page watch**, `polylogue page:flaky-ci save --watch`, is named after the page and watches `annotations where referenced_by:page:flaky-ci`: its slots and the annotations they show, so a revision counts as a change, and so does a citation on the page whose source changed ([pages.md](pages.md#time-and-checkpoints)).

## Search

### Lines around a plain word search

The footer says `searched the word "chrono"` and names the ranking. When pages match the word, one line above the hits names them with the line that lists them: `2 pages mention "chrono": polylogue 'pages where "chrono"'` ([pages.md](pages.md#finding-pages)).

- When a term matches fewer than three prose messages, `notes` give counts and runnable queries for the same words in commands, tool output and thinking (`also in 14 tool commands: tool_calls where command ~ "nextest --partition"`).

### Fragments of prose

`text ~ "…"` is a substring match on prose, through a trigram index over prose texts, for fragments a word tokenizer destroys (`7/10`, `v2.3.1`, `C++`, `--no-verify`). It filters; it does not rank.

### Lists of a search brief

Recall is the brief of a search: `polylogue 'WORDS' brief`, where the query holds only search words or quoted phrases (no field, unit or transform), a single plain word included. It replies to "what do I already know that bears on this", across every repository, ranked toward `--cwd DIR` (default the current directory). Over MCP it is the `brief` step with that selection: `polylogue_read {"arguments": {"selection": "retry after rate limit", "steps": [{"verb": "brief"}]}}`. What the brief contains, its budget and `--for` are [agent-context.md](agent-context.md#brief); this section owns the search under it. It is one plain query the daemon builds and shows in the reply, paged by its cursor, fusing five lists:

1. prose messages containing any of the words, by bm25 over an OR, so more words rank higher;
2. tool output, the same way;
3. annotations (claims, decisions, findings, lessons) whose value has any of the words;
4. `similar:` to the whole text, when a vector for it exists;
5. the hits of lists 1 and 2 that lie in sessions of the `--cwd` directory, as one `fuse` list each. A directory list ranks hits only, so its cost follows the hits and not the directory's history.

Words found in more than 20% of texts are dropped from the OR lists when the text has other words, and `notes` name them.

### Fuzzy recall

Fuzzy recall locates a half-remembered conversation by explicit, explained tolerances:

- `word~` also matches index words within edit distance 1 (4–6 letters) or 2 (7 or more), and words sharing its first four letters, from the daemon's vocabulary. Exact matches outrank approximate ones; `notes` list each substitution (`backpu → backup (312 texts)`). A `word~` term is a search word, so `polylogue 'backpu~ restic' brief` is still the brief of a search.
- `around:<date|month|"spring 2026">` adds closeness to a time window as one more fusion list; `since:` and `until:` stay filters. `around:` is a field condition, so `polylogue 'backpu~ around:"spring 2026"'` lists ranked sessions, and its brief is the brief of those rows.
- `similar:` on the text, when vectors exist.

Field names and values never match approximately; a mistyped field is an error with a suggestion.

## Session control

### Where the reply goes

```console
$ polylogue @reviewer send 'look at the findings' --page flaky-ci --section Findings
```

- **Where the reply goes.** `--page P --section S` records on the delivery the page and heading where a reply belongs; an annotation replying to the delivery that names no page of its own is placed there ([pages.md](#reply-placement)).
- **Attachments to a harness session.** `send --attach FILE` attaches files to a message to a harness session.

`answer 'TEXT'` replies in quoted text to a question the session asked:

```console
$ polylogue @3 answer 'use the staging bucket'
```

- **`--anyway`** reopens a running session in a second client where the harness lets a running session be resumed again, as its origin declaration says; where it does not, the refusal `session_running` stands.
- **`--until-idle`** ends it when every selected session settles: nothing new arrives and the session's live state (the query field `live`; for `root:REF`, of its newest physical session) is neither `working` nor `waiting`.

```console
$ polylogue @2 read --follow --until-idle --hide thinking
```

- `--attach FILE`, `--model`, `--effort`, `--project` and `--submit` of `start` reach harness sessions too.

The `delegations` unit holds, per row: parent session and spawning tool call; child session; instruction (the child's first message); model requested and used; result (the child's final message and the parent's tool result); outcome (`completed`, `failed`, `interrupted`, `running`); child cost, tokens and wall time; `how` (`harness`, `inherited_env`, `process`).

Deliveries and delegations together are the context-transfer edges between sessions, which the web context-flow view reads.

## Sessions

### Pastes

- Paste spans come from transcript markers, `history.jsonl` `pastedContents` (exact text or a hash only), `UserPromptSubmit` hook payloads, and `paste-cache/*.txt` bodies for hash-only references. They are never found by pattern-matching text.
- Each span has a boundary state: `exact`, `projected`, `whole_message_fallback` or `hash_only`.
- Polylogue owns the span; in primary mode Sinex owns the join between a clipboard event and a paste.

## Terminal interface

### The designed start screen
Bare `polylogue` on a terminal answers within the status budget, from the daemon's status snapshot:

```console
$ polylogue
polylogue · healthy · 41,212 sessions · up to date 3 s ago · claude 5h 61 % (resets 16:40) · codex week 34 %
waiting on you
  @1  codex        sinex      permission: apply_patch crates/store/src/writer.rs   4m
running
  @2  claude-code  polylogue  working · Bash cargo xtask check --changed           12m
  @3  claude-code  sinnix     idle                                                  2m
recent here (polylogue)
  @4  10:02      Replace opaque vocabulary in one pass   claude-code  $4.10
  @5  yesterday  Store text bodies compressed in groups  codex        —
next: polylogue @1 answer allow · polylogue @2 read --follow · polylogue 'repo:here since:7d'
Tab completes every position · polylogue help is one screen
```

- The screen is the built-in page `page:home` rendered for a terminal ([pages.md](#page-templates-and-built-in-pages)); revising that page changes the screen. Rows new since the reader's seen mark ([reading.md](reading.md#ranges)) are marked.
- **Pages changed since you looked** (`edits` with `since:seen`) and **Open items** (`open`) follow `recent here` when they have rows ([page-templates.md](#built-in-pages-and-templates)).
- Each section is a built-in saved query's listing (`waiting`, `running` and `recent`, the last narrowed to `here`; [saved-queries.md](saved-queries.md#built-in-saved-queries)), so the same rows are one word away; rows are numbered, so row numbers work at once.
- The `next:` line is built from what is on screen: answer the first waiting session, follow the first running one, this repository this week. With nothing waiting it offers a recent session's `read` and the `brief` of a recent phrase.
- The last line shows while the archive has recorded fewer than about twenty runs by the operator, counted from the `runs` unit with no separate state.
- **Daemon down:** one line naming the service and how to start it, then `polylogue demo DIR`; exit 6.
- **Empty archive:** which harness locations are watched and found, a `polylogue install HARNESS` line for each harness found but not wired, `polylogue import PATH` and `polylogue demo DIR`.
- **Off a terminal**, bare `polylogue` prints the `status` block ([operations.md](operations.md#status)).

### Printable help

`polylogue help --to browser` (or `--format html|markdown --to FILE`) gives a printable page.

### Explaining a line in words

```console
$ polylogue 'repo:sinex since:7d' tag needs-tests --explain
first word: query text, rule 8
selection:  sessions in repository sinex active in the last 7 days, main sessions only, hidden ones excluded
defaults:   main sessions only (lift with 'kind:*'), hidden excluded (lift with 'hidden:*')
unit:       sessions · verbs: read pick brief note tag save send answer interrupt resume
step 1:     would tag each matched session needs-tests; needs --all if more than one matches; undo with withdraw
```

- It names the rule that read the first word ([interfaces.md](interfaces.md#the-first-word)), reads the selection back in words, lists the defaults it applied and how to lift each, names the unit and the verbs valid on it, and says per step what it would do with its words.
- A daemon line explanation gives each step an `access` word in JSON (`read`, `write`, or `act`). It names the smallest MCP tool that can run the step.
- For the two optional words it says which reading the line got: `polylogue page:flaky-ci edit read --explain` prints `step 1: edit with no text: opens page:flaky-ci in your editor` and `step 2: read`, and `polylogue annotation:01JB7Q2M edit 'read.' --explain` prints `step 1: edit with the text "read."`.
- On a command it says what the command would do with its arguments: `polylogue import chatgpt --explain` prints `would ask the browser extension to fetch chatgpt conversations the archive lacks`.
- A line that does not parse is explained up to where it fails, with the refusal's `did you mean:` line.
- The grammar part needs no daemon; reading the selection back in words asks the daemon's compiler without running the query. For a single plain word the grammar part says it is searched unless a saved query has that name, and the daemon's part adds `read as: saved query NAME, rule 5` when one has; with `--json` the explanation carries the name as `saved_query`.

### The first five minutes

For a person, on the Morrow archive:

1. `polylogue` shows the start screen with numbered rows and a `next:` line of three commands.
2. Running the third, `polylogue 'repo:here since:7d'`, gives a numbered table whose footer offers `polylogue @1 read`.
3. `polylogue @1 read` shows the transcript in the pager; `q` leaves it.
4. Typing `polylogue 'repo:here since:7d' ` and pressing Tab lists the verbs with one line each; choosing `pick read` opens the picker with its keys in the footer.
5. `polylogue help` shows the one screen, with examples drawn from this archive; Tab after an opening quote then teaches the fields with their values and counts.

Nothing in this sequence needs a word the screen did not show. An agent's first minute is in [agents.md](agents.md#how-agents-get-going).

## Transcripts

### Items of the layout

```text
     | Inclusion{origin, mode, Item*}
     | Footnote{label, quote, source, state, count}
     | Cell{query, form, run?, rows | pending}
```

- **Pages** lay out as a `PageHeader` (title, template, counts of citations, changed sources, uncited paragraphs and proposals) followed by one `Slot` per placed item in section order, each wrapping the item its [form](pages.md#forms) shows. A text slot's footnotes follow it, numbered page-wide, a source cited several times being one footnote with its count ([page-text.md](page-text.md#how-a-citation-shows)); a live query cell is `pending` until it answers and never holds the page back. The `markdown` encoder writes a page as its [working copy](page-working-copy.md#the-format); the terminal and HTML encoders draw each relation as [page-text.md](#the-four-relations) describes.
- **The footer** of every reading is the **Cited and linked** block, headed `Cited and linked` in the text, Markdown and HTML formats: the pages that place the object, the notes and pages that link to it, citations of it or inside it, and inclusions of it, exact rows first, then rows inside it rolled up ([page-text.md](#backlinks)).
- **Human text authorship:** typed text has a plain left rule; a paste span is shaded with one line saying where it came from (`pasted · <source of the span>`); unknown authorship is hatched. In the terminal these are a left bar, a `▒` gutter mark and `?`.

## Web

The interface below is the design of the whole web UI. [web.md](web.md) and [web-views.md](web-views.md) say which parts of it are served. A passage that mixes built and unbuilt behaviour is kept whole.

The web UI is the web interface the daemon serves: reading, searching, measuring and annotating the archive, arranging work on [pages](pages.md), and reading and answering live agent sessions as they run. It is one more client of the [operation table](interfaces.md#operation-table) and adds no behaviour of its own: every view is a line or a command. This page owns its principles, frame, workspaces, key bindings, inspector, live behaviour, state matrix, access and routes. [Web designs](#visual-design) owns the visual baselines; [Web reader](web-views.md#session-reading) and [Web views](web-views.md) describe every view. Shared web mechanics (visual tokens, the shared key table, palette and copy mechanics, the frame) belong to the common [`web-shell`](https://github.com/Sinity/polylogue-sinex-common/blob/master/crates/web-shell/README.md) crate. The browser extension's own interface is [extension.md](extension.md); rendering rules for messages and read views are [reading.md](reading.md); live sessions and the acts on them are [session-control.md](session-control.md); status figures are [operations.md](operations.md#status).

### Principles

- **A full designed interface, built from the designs.** Every view is specified to the fidelity its board draws; the [visual baselines](#visual-baselines) are built faithfully, and views without a board are drawn before they are built.
- **A shell over the same operations.** Every view is a line or a command, and every action is a verb or command reachable from the CLI and MCP; there is no web-only endpoint. Every view shows the CLI line and the MCP call that reproduce it ([footer line](web.md#frame)).
- **Where the operator works with agents.** Live sessions are read as they happen (`read --follow`), answered (`answer`), sent to (`send`), interrupted (`interrupt`) and resumed (`resume`, `resume --in`) from the web ([Running and Waiting](#running-and-waiting-running-waiting), [live-session control](#live-session-control-panel)).
- **Pages are where work is arranged, and optional.** The model is [pages.md](pages.md); the page view, citing while reading and editing in the browser are [web-views.md](#pages-on-the-web). Every other view works the same with no page in the archive.
- **Live, never polling.** Views update from the daemon's committed changes ([live behaviour](#live-behaviour)).
- **Every visible fact shows its source.** A chip, figure or line opens where it came from ([inspector](#inspector-and-source)).
- **State that must last lives in the archive.** The browser holds only view state in progress ([what the browser holds](#what-the-browser-holds)).
- **Verified by running it.** Checks drive a real browser against the real daemon.
- **Stored text is shown as it is.** No view masks, flags or reveals spans, and there is no delete action, because Polylogue has no deletion ([architecture.md](architecture.md#deletion)).
- **No dependency on one desktop.** Desktop integration (opening an editor, a file manager, a terminal, the clipboard) goes through the desktop's own services; a desktop or window manager named on this page is an example of a deployment.

### Technology
Each view is HTML rendered by the daemon with `maud` from the same typed reply the CLI renders as text, so a reloaded row and a live row come from one function. One TypeScript shell from `web-shell`, and no second library, handles keys, the palette, copying, forms, server-sent-event fragments, windowed lists for long readers, and the timeline. `web-shell` has only the keys, the palette and copying; the mechanism for posted forms, for fragments, for windowed lists and for the timeline is each built with the first page that uses it. There is no single-page application, no WebAssembly and no third-party runtime script, and every route carries a strict content security policy (`script-src 'self'`, `style-src 'self'`). Web comes first and there is no native application: an installed app window gets the desktop's notification, shortcut and window services, and the typed replies keep a native or terminal front end a thin later addition.

### Web frame
```
┌ header ──────────────────────────────────────────────────────────────────────────────────┐
│ Polylogue  Home  Running(2·1 waiting)  Search  Notes  Pages  Review  Saved  Cost  Status [query…] │
├─ left rail (optional) ─┬─ main ───────────────────────────────┬─ inspector ───────────────┤
│ outline / facets /     │ view content                          │ facts · lineage ·         │
│ filters                │                                       │ notes · source …          │
├────────────────────────┴───────────────────────────────────────┴───────────────────────────┤
│ ● daemon 4h 12m · claude-code 0.4 s · codex 1.1 s · extension connected · index 1,210 pending · : palette  e query  ? keys │
└──────────────────────────────────────────────────────────────────────────────────────────────┘
```

- **Header:** wordmark; navigation Home · Running · Search · Notes · Pages · Review · Saved · Cost · Status (Review opens [Review and compare](#review-and-compare-review-compare)); the persistent query field with completion on every view. The Running item carries `running · waiting` counts, so "waiting on you" is visible from every page. While the tab has an [active page](#citing-while-reading), the header ends with `Collecting to page:flaky-ci › Evidence ✕`: the page and section that `+` places into, and the control that stops collecting.
- **Status strip:** daemon state and uptime; **live lag per source** (time from the newest byte a live source wrote to its commit in the archive, per origin; `—` when the source is idle; a figure state when not measured); the extension's connection (from the host's last contact); index work pending; in primary mode, the Sinex position lag. Each item links to its Status section. The strip is the daemon state indicator: `live`, `catching up · N inputs waiting`, `disconnected · retrying`, `stopped (start: <service command>)`.
- **Main column** up to 1,200 px; transcript text 75–90 characters per line.
- **Inspector** (right rail, 280–320 px): the view's own facts by default, switching to the focused target with a "back to session" link.
- **Left rail** only where it earns its width: session outline, search facets, a page's contents, timeline filters.
- **Narrow widths** (under 900 px): rails become disclosures above the main column; tables scroll inside their box; there is no horizontal page scroll. Every view stays usable at 390 px.
- **Footer line** on every view: the CLI line and the MCP call that reproduce what is shown, each with a copy button; a view with several tables has one pair per table. Both are computed from the request arguments that produced the view, so the CLI line, the MCP call and the HTTP request carry the same selection, steps and argument names:

  ```
  polylogue 'repo:sinex since:7d' read --view dialogue
  polylogue_read {"arguments": {"selection": "repo:sinex since:7d", "steps": [{"verb": "read", "view": "dialogue"}]}}
  ```

- **Query handle:** every query-backed view shows its `query:<hash>` (and `result:<id>` when the rows are kept) beside the footer line ([saved-queries.md](saved-queries.md)).

### Visual use

The tokens, marks of meaning, value states and chips are `web-shell`'s. Polylogue's use of them:
- **Grounds:** the operator's own messages and nested blocks sit on `--surface-sunk`.
- **Accent:** Polylogue blue `--accent-polylogue` for links, focus ring and primary buttons; it never carries a state.
- **Palette from the desktop theme:** on by default when a palette file exists (pywal; the `theme.palette` setting names another file). Grounds and ink derive from it while semantic colours and contrast checks stay; a palette that fails the contrast checks falls back to the designed one, and the theme setting says why.
- **Values:** the value-state table of [reading.md](reading.md); missing values in charts use the missing-value hatch, never a zero-height bar.
- **Notes:** `◆` plus the kind word, `--note` ink on `--note-bg`.
- **Check states:** `holds`, `fails`, `unknown`, `unchecked` badges; `unchecked` outlined.
- **Live states:** the six states of [live-sessions.md](live-sessions.md#live-state), always as the word: `waiting` on `--pending-bg`, `working` on `--observed-bg`, `idle` and `unknown` on `--surface-sunk`, `stale` in `--failure-ink`, `ended` plain.
- **Authorship:** typed text plain; a pasted span shaded with one line saying where it came from; unknown authorship hatched. Annotations show their author (`operator`, `agent:<session>` as a link, `agent:<origin>`, `script:<unit>`, `unattributed` shown as "author unknown") and `via` ([annotations.md](annotations.md#authorship)).
- **Density:** comfortable (default), compact, dense; a setting.
- **Motion:** none except the live tick and progress; off under `prefers-reduced-motion`.
- **Chips:** text first, ordered origin or harness · live state · repository, working directory, branch · lineage state · counts · cost · notes and tags; at most one row in a header.

### Workspaces

A workspace is several targets open at once: sessions, pages, saved results and searches side by side. A saved workspace is a page from the `workspace` template ([pages.md](#page-templates-and-built-in-pages)): its slots are the open targets in order, each slot's `w` the width of its column, and the page's parameters record the mode and the focused target, so saving a workspace is saving a page and reopening it is reading that page (`/page/NAME`). An unsaved workspace lives in the URL (`/w/columns?ids=codex:019d0f2a,claude-code:7f3a2c10&focus=claude-code:7f3a2c10`); **Save workspace** writes the page (`polylogue 'codex:019d0f2a OR claude-code:7f3a2c10' save page:morrow/desk --template workspace`).
- **Tabs** (`/w/tabs`): open targets as tabs; `Ctrl`-click opens in the background; each tab shows its live state and a short title.
- **Columns** (`/w/columns`): two to five columns, each a compact reader with its own scroll and live chip, and one inspector following the active column. Columns are filled by column builders: parent chain, siblings and forks, subagents, recent sessions in the same repository, the marked search results, sessions sharing a file. Opening more columns folds the oldest into tabs.
- **Compare** (`/w/compare`): the open columns read with the `compare` view ([Compare](#review-and-compare-review-compare)).
- **Timeline** (`/w/timeline`): the columns' messages, tool calls, notes and lineage events merged by time or grouped by session; clock gaps and provider-relative times flagged; tool bursts collapsed (`… tool burst · 42 runs · 22m · expand`).

### Web keys

Navigation, the palette, help and the copy menu keys come from the shared key table in `web-shell`; the key that marks rows (`x`) is added to it with the selection bar. The picker and the web use the same letter for the same act wherever both offer it, except marking and rejecting ([terminal.md](terminal.md#keys)): the picker's `Ctrl-r` read, `Ctrl-y` copy and `Ctrl-e` query are the web's `r`, `y` and `e` ([terminal.md](terminal.md#keys)). The picker needs the Ctrl forms because its prompt takes letters; the web binds the bare letters. Single-character keys can be switched off (a setting), are ignored in inputs and while text is selected, and move real DOM focus, which live updates never steal.

| Key | Action | Line it runs | Scope |
|---|---|---|---|
| `g h` `g r` `g s` `g n` `g p` `g v` `g k` `g c` `g t` | go to Home, Running, Search, Notes, Pages, Review, Saved, Cost, Status | — | everywhere |
| `+` | place the focused target or the marked rows on the active page's current section (a message as an excerpt, a text selection as a span excerpt, a tool call as its card, a result row as the row); with no active page, or with `Shift-+`, a picker of page (or a new one from a template), section, form and **cite in a paragraph…** ([web-views.md](#citing-while-reading)) | `REF save page:NAME --section S` (`--as FORM`, `--fixed`, `--live`) | everywhere |
| `P` | pin the focused target | `REF save page:pinned` | reader, lists |
| `e` | focus the query field | — | everywhere |
| `r`, `Enter` | read the focused row | `REF read` | lists |
| `x` | mark the focused row; the selection bar acts on the marked rows | — | lists, reader |
| `y` | the copy menu; `y c` copies the view's CLI line, `y m` its MCP call | — | everywhere |
| `o` | open in the editor at the session's working directory, or a tool line's file at its line | — | reader |
| `a` / `A` | write a note / a decision on the focused target; on a page, in the focused section | `REF note TEXT`, `… --as decision`; `page:NAME note TEXT --section S` | reader, search, notes, page |
| `t` | tag the focused target | `REF tag NAME` | reader, lists |
| `s` | star or unstar the focused session or message | `REF tag star`, or the star's `withdraw` | reader, lists |
| `n` / `N` | next / previous match of the search in the session | — | reader |
| `m` `w` `p` | inspector tab Outline / Raw / Source | — | reader |
| `v` then a letter | read view: `t` transcript (linear on a page), `d` dialogue, `o` overview, `c` context, `e` tree, `g` changes, `l` live, `w` raw, `x` trace, `n` contents; `f` opens the flow panel | `REF read --view VIEW` | reader, page |
| `v b` `v a` `v h` | page layout board / table, and the page's history | `page:NAME read`, `--at POSITION` | page |
| `i` | edit the focused slot in place: its Markdown source with a live preview, saved with `Ctrl-Enter` ([web-views.md](#editing)) | `REF edit TEXT` | page |
| `m` | move the focused slot: arrows, then `Enter` ([web-views.md](#moving-and-layouts)) | `SLOT save page:NAME --after SLOT` | page |
| `Alt-↑` `Alt-↓` | move the focused slot before its previous or after its next sibling; on the board, the arrow keys move the focused card | `SLOT save page:NAME --after SLOT` | page |
| `z` then a letter | show or hide: `t` tools in full, `k` thinking in full, `h` harness messages, `i` inherited, `b` branches, `s` spawns, `a` annotations, `u` turns, `c` the context meter | `REF read --show WORD` | reader |
| `c` | compare: with one target opens the chooser, with two or more opens Compare | `'QUERY' read --view compare` | lists, reader |
| `l` | read live on or off | `REF read --follow` | reader |
| `i` | focus the live-session composer | `REF send TEXT` | reader, Running |
| `1` `2` `3` | outcome `solved` / `partial` / `abandoned` | `REF note solved --as outcome` | reader, review |

Inside a review card, `a`, `r` and `d` mean accept, reject and defer (`REF judge accept`), and the card shows them on its buttons. On a page, `i` edits the focused slot and `m` moves it, since a page has no live-session composer and no Outline tab; the page's other keys are [web-views.md](#keys-of-the-page-view). No other key changes meaning by view. The show/hide letters name the closed word table of [reading.md](reading.md#show-and-hide); `z` with Shift hides the word instead of showing it.

**Palette** (`:` or `Ctrl-K`): every action available for the current selection, generated from the operation table's verbs and commands plus the view's navigation. Each entry shows its key, its CLI line and, when disabled, the reason from the operation's availability answer. It never holds an action the operation table lacks.

**Copy menu** (`y`), per target:

| Target | Default | Other forms |
|---|---|---|
| view | CLI line | MCP call; URL; HTTP request (`/api/v1/rows`) |
| session | its reference | title and reference; Markdown of the current view; the `resume` line; provider URL when the origin records one |
| message | Markdown with header (`## 10:56 you`) | plain text; typed-only (when paste spans are known); reference; permalink; **as context** |
| tool call | the command or target | input JSON; output as stored; reference |
| annotation | body | `annotation:<root>@<rev>`; the `edit` line |
| page | `page:NAME` | the contents view as Markdown; the page's brief (**as prompt**); the page as Markdown; the working-copy line |
| result row | its reference | the row as TSV |
| selection | Markdown | **as context**: the selection's `brief` in Markdown |

Copied text in the reader also carries its span reference, so pasting it into a page paragraph offers to cite it ([web-views.md](#copy-and-paste)).

When the browser cannot carry the bytes (exact bytes, non-text types), the menu offers **Put on the desktop clipboard**, which the daemon writes through the desktop's clipboard service.

### Inspector and source

The inspector shows, for the view or the focused target:
- **Facts:** ID, models, tools with counts and errors, tokens, cost with its money kind.
- **Lineage:** the compact tree of linked sessions (the `tree` view).
- **Notes:** every annotation on the target, newest first, each with author, `via`, judgments and check state; **Write a note**.
- **Views:** links to the read views, the report and share.
- **Backlinks:** the pages that place this target, the notes and pages that link to it, citations of it or inside it, and inclusions of it, exact rows first and rows inside it rolled up (`links where target:REF`; [page-text.md](#backlinks)).
- **Tabs Outline · Raw · Source:**
  - *Outline:* the session outline (the `turns` of the session).
  - *Raw:* the stored input records behind the focused messages, as inert text, with each record's outcome (used, skipped with reason, unreadable); the line is `REF read --view raw`.
  - *Source:* the origin and route (`live`, `capture`, `recorded`, `export`, `copy`, `page_text`); the source location (the provider-side path, never the archive directory); the input, revision and chain; the record's byte range in its chain and, for a live input, the committed length against the file's length; the blob hash; the parser and its parse version; the observations (machine, when found); which of the row's stored versions is its main route and which input each other field group came from; for derived values, the derivation, its rule version and the rows it read; for annotations, author, `via`, revision and relations; in primary mode, the Sinex material and position. Each line links where a target exists.
- **Every chip and figure opens its source:** a cost chip opens the usage records and price entry it came from; a live-state chip opens the live events behind it; a count opens the query that produced it.

### Live behaviour

- **Transport:** one server-sent-event stream per visible tab: the view's own line with `follow`, in the shared framing ([routes](web.md#routes)). A reader or Running streams what its sessions do, as `read --follow` does; a page streams changes to its slots and the annotations it shows; a listing streams each row that starts matching, as `read --follow` does on rows that are not sessions. The event ID is the change position; events are sent after commit and carry rendered fragments (`append`, `replace`) or changed references (`ref`), never whole sessions. A reconnect resumes from `Last-Event-ID`; an unknown position or a new index sends `reload`. A selection the daemon cannot follow is refused by name.
- **Clock-driven changes:** a live state carries `until`, and the view recomputes at `until` without an event.
- **Never moves the reader:** lists hold reordering while a row has focus and show "N updates · apply"; the reader appends only while reading live and at the end, and otherwise shows "N new messages ↓"; a page shows "N changes · show" for a change above the viewport; an update never removes text selection or focus.
- **Hidden tabs** close the stream and refresh on return.
- **Superseded requests:** a newer selection aborts the older request, and a stale reply never overwrites a newer selection.

### Writes, actions and errors

- **Writes are POSTs of lines**: the `rows` arguments (selection and steps) with a client `request_id` reused on retry, so a retried write never writes twice. The view shows the committed annotations the daemon returns and the undo line from the reply; a failed write keeps the editor text. Every write from the web carries `via: web` and the author the daemon computes from the process at the other end of the connection: the operator for a browser, the agent for a process with a harness identity, `unattributed` when the process cannot be found. The web sends no author, and a calling session in the request does not become one ([annotations.md](annotations.md#authorship)). A write over several rows of a query carries `all`, and the web says how many rows before sending it, as the CLI's `needs_all` refusal does.
- **Actions after a reply** come from the verb's next-call table, the same table the CLI prints as `next:` and MCP returns as `next` ([terminal.md](terminal.md#footers-and-next-lines)). No view offers an action outside it.
- **Availability:** every action carries `enabled`, `disabled (reason)`, `partial (reason)`, `loading` or `unavailable (reason)`, answered by the operation. A disabled action stays visible with its reason ("harness cannot interrupt this session", "needs a recorded paste", "Sinex not configured").
- **Errors** say what failed, what still works and the next step, which is a line the operator could run (the refusal's `try:` line). A failed optional panel shows `unavailable: <reason>`, never zero or empty.

### State matrix

Every view renders four states as a persistent line in the view, never a modal, each with a recovery that is a line.

| View | Empty | Loading | Degraded | Failure |
|---|---|---|---|---|
| Home | "No sessions yet" with the sources Polylogue watches, `polylogue import PATH` and `polylogue demo DIR` | sections `pending` until the status reply | "catching up · N inputs waiting · ETA" from the measured rate | daemon unreachable: the view says so and names the service command |
| Running, Waiting | "Nothing running" with the last ended session | rows `pending` | a source's live lag above its normal range, named | no hooks installed for a harness: rows `unknown (no hooks)` with `polylogue install HARNESS` |
| Search | "0 rows" with the rows each condition kept and the nearest line that returns rows | results stream in; the coverage line says `partial` | `up_to_date: false` banner naming what is behind | a refused query: kind, the submitted text, the corrected query |
| Reader | "No messages" (only harness records) with the raw view link | first-page skeleton | session behind its derived products: values computed on the spot or `pending` | not found: the reference and the nearest match by prefix |
| Pages | "No pages yet" with the templates and the line that makes one (`polylogue page:NAME note TITLE --as page --template investigation`) | slots `pending` independently | a slot whose target is gone from the index: `unresolved reference` with the reference text; a `sinex:<kind>/<id>` slot standalone: `unresolved: Sinex not configured` | a write refused on a moved base: the current revision shown beside the edit; two current revisions shown as a conflict; an `import` of a working copy lists each refused block |
| Rubric runs | "No rubric runs" with the built-in rubrics and the line that saves a result | figures `pending` | agreement `not measured` until a sample is judged | a refused value or judgment: the reason and the revision it needs |
| Review | "Nothing to review" with the judged count | rows `pending` | judgments by other authors shown apart when the operator's are missing | a refused judgment: the reason and the revision it needs |
| Cost, Analysis | "No priced sessions in this range" | figures `pending` | `≥ X (N unknown)`, sessions behind counted | measure refused: reason and a narrower query |
| Timeline, Day | "No activity on this day" | rows `pending` | undated records listed apart | — |
| Status | — | figures `not_measured` | each degraded item with its reason | daemon down (only the strip can say it) |

In primary mode every view adds the Sinex state: `Sinex blocked` (writes waiting, reads from the local index) as a degraded line. The extension's states are in [extension.md](extension.md#states).

### What the browser holds

Only view state in progress: focus, open disclosures within a view, live reading on or off, marked rows, the tab's active page and section, and unsent editor text (in page memory, kept across live updates). Everything a person expects to persist (density, show/hide defaults, rail and panel state per view, the key switch, theme) is a setting in the archive, written with `set`, authored and with history ([Settings](#status-and-settings-status-settings)). Browser storage is not used for product state.

The HTTP API carries the same operations as the CLI and MCP, with the same argument names ([interfaces.md](interfaces.md#operation-table)):

| Route | Carries |
|---|---|
| `POST /api/v1/rows` | the `rows` arguments (`selection`, `steps`, `all`, `dry_run`, `explain`) in the shared envelope with a client `request_id`; any line, writes and acts included |
| `GET /api/v1/rows?selection=…&steps=read&view=…` | a listing or a single `read` or `brief` with its own named fields (`show`, `around`, `cwd`, …). A complete request can carry several ordered read steps in the JSON `arguments` field |
| `/api/v1/<command>` | a command: `status`, `help`, `set`, `import`, `start`, `embed`, `dev/sql`, `dev/schema/infer`, `dev/schema/unread`, `dev/feed`; GET for those that only read, POST for the rest |

- **One reply, two renderings.** The API returns the typed reply as JSON, or as a stream once it has events. The reader route `/rows?…` executes the same complete request as `GET /api/v1/rows`, including its request ID, deadline, budget, freshness and continuation. It renders a finite reply and its `next` calls as links and buttons: a read page in the reader, any other line as its text in the frame. A ready call is a link only when a GET runs it (its steps read); a call that writes, such as a saved query's re-save, is shown as its command. References in a reading link to their pages (`/s/`, `/d/`, `/m/`, `/a/`, or the reference read as a line). A search whose reply is not rows (a measure) shows the report the command line prints. A listing asked at `/rows` renders as the search page's table. Result pages go both ways from the reply alone: the page shows `Rows N–M` from the listing's `offset` with **First**, **Previous** and **Next**, where **Previous** and **Next** are the same request with the reply's `previous` and `next` cursor ([query.md](query.md#paging)); a results link carries one cursor and no record of the pages before it. A section of another view (Home's sessions, a day's sessions) continues in the search page with the listing options its cursor was issued with (`why`, `page_size`). A view's HTML is that rendering inside the frame.
- **Actions on results.** Open follows the reference of that row, even when its columns show only projected text. A cell links independently when its column declares a reference. A group or aggregate can have linked cells without a row action.
- **Restarting.** A stale listing restarts with its original selection, fields, page size, explanation and envelope options. A stale authored Page restarts the read step alone. Both start with a new request ID and no expired cursor.
- **Live reading.** A GET with `follow=true` on a `read` step streams `read --follow` with the shared server-sent-event framing until the client closes it; it is the transport of [live behaviour](#live-behaviour).
- **The calling session** for HTTP callers is an envelope field, not a query argument. HTTP callers follow MCP's rule for request IDs: a POST without one gets an ID derived from its arguments ([agents.md](agents.md#mcp-server)).
- **Not over HTTP**, as over MCP: `pick` and row numbers (they need a terminal), `--to` (the browser saves what the route returns), `status --verify`, `web`, `install`, `demo`, `daemon`, `mcp`. Each is refused with the CLI line that does it.

The web UI's view routes are presentation over those operations. A **reader route** (`/s/SESSION`, `/d/DOCUMENT`, `/a/REFERENCE` for an annotation by its natural reference, `/page/NAME`) passes its selection and read options as the `read` step's argument names in the query string (`/s/codex:019d0f2a?view=dialogue&show=tools:full&around=message:…`); the reader renders the typed read reply, with no message selection, parent walk or cursor handling of its own, and its next and previous links are that reply's `next` calls. Changing the view starts a new read with a fresh request ID and no cursor. It keeps the selection and request options and removes any read options that the new view cannot display. When switching between transcript, dialogue, raw and changes, a continued page keeps its starting message (`--from`). Context ends at the selected message even if the neighborhood has paged past it. Whole-session views and trace take no range. Trace reads original evidence for a message, block, tool call or a span within one of them. A named alternate excludes trace. Runs offer their card and raw record. Authored Pages and readable spans link through the ordinary `/rows` read. The query field holds the selection exactly as sent, so sending it unchanged asks the same question; only a character a field cannot show is written as its `\uXXXX` escape. `/m/MESSAGE` reads the message the same way. A **collection route** (`/`, `/running`, `/waiting`, `/search`, `/notes`, `/review`, `/judge`, `/pages`, `/saved`, `/cost`, …) renders a listing; a **workspace route** (`/w/MODE`) holds its open targets in the query string until saved as a page ([Workspaces](#workspaces)); its `layout` parameter (list, table, chart, calendar) changes the presentation and never the rows. Each view's line is in the table of [Web views](#web-views-and-routes). Every view uses the common `web-shell` frame, styles and browser script.

Facet editing in Search and the query field uses the parsed query with spans that `explain: true` returns: editing a facet rewrites the span of its condition and leaves the rest of the query as typed ([terminal.md](terminal.md#explain)).

Unknown view paths answer with HTTP 404 in the reader frame, naming the path and linking the available pages through the navigation. Every view shows the answer's missing reasons, notes and next calls together above its content. Degraded answers label their results as partial. Failed reads use the failure's HTTP status and show its code, message, hint, suggestion and the command that reproduces the view. A next call or suggested request that a GET runs, such as the same read without its deadline, is a link to follow with its command line beside it. Home reports the status reply's index rebuild state or the reason archive totals could not be read.

### Web performance targets

| Target | Budget |
|---|---|
| A view's first readable paint, warm | ≤ 1 s; reads within the `read` class (≤ 100 ms to the first screen) |
| Reader first, middle and last page of a 100,000-message session | each within the `read` class, scrolling without loading the whole session |
| Search view | the `search` class (≤ 250 ms) |
| Cost, analysis and report figures | the `aggregate` class (≤ 400 ms by default); a figure that times out offers **Run without the time limit** (`--deadline none`), never a refusal |
| Heatmap counts by logical day, warm | ≤ 50 ms |
| From a harness's file append or hook line to its fragment in an open reader or Running; a note written from the CLI or MCP to an open view | ≤ 1 s at p95 on a warm daemon |
| Keyboard and local interaction | ≤ 100 ms |

A missed budget is a defect. Figures are paired benchmark runs ([testing.md](testing.md#benchmarks)); no test asserts elapsed time.

### Visual design

#### Visual baselines

The boards and mockups in [`web/`](web/) are the visual baselines, drawn on the synthetic Morrow archive (clock 2026-10-08 12:00 Europe/Warsaw; the live set at 2026-10-09 15:00). The canvas boards and mockups use the joint visual tokens (IBM Plex Sans and Mono, light and dark). Where a board and this page disagree, this page wins and the board is redrawn. A visual baseline match is a review beside the named board, not a pixel test.

#### MK3.1 artboards

| Artboard | Governs |
|---|---|
| [01 Home](web/boards/mk3/index.html#a01) | Home's operational panels: sources with their state, quick filters, live sessions, saved queries, the archive digest and derived freshness, the last-hour feed. Card layout and grouped results: the canvas home board |
| [02 Search cockpit](web/boards/mk3/index.html#a02) | hit rows with score components, facets scoped to the query, the selection bar with bulk actions and their disabled reasons, the query shown as its CLI command. Summary, defaults line and Refine: the search mockup |
| [03 Reader](web/boards/mk3/index.html#a03), [05 Message card](web/boards/mk3/index.html#a05) | paste spans inside a prompt, attachment cards, tool output cut to head and tail with a match window, the copy menu and its forms, the inspector following the selection. Message cards, rails and lineage: the canvas reader board |
| [04 Huge session](web/boards/mk3/index.html#a04) | virtualized reading with windows above and below, scroll restore to a message, show/hide defaults, search matches always visible, the minimap. The outline lists the session's turns rather than phases |
| [06 Pastes](web/boards/mk3/index.html#a06), [07 Attachments](web/boards/mk3/index.html#a07) | how each paste kind and each attachment state renders; the pastes and attachments views |
| [08 Inspector](web/boards/mk3/index.html#a08) | the inspector for each selection context |
| [09 Topology](web/boards/mk3/index.html#a09) | the lineage view over the closed set of session links ([sessions.md](sessions.md#session-links)), with unresolved parents shown as unresolved |
| [10 Flows](web/boards/mk3/index.html#a10) | resuming from a message in another harness (`resume --in`), forking (`resume --fork`) and a bundle from a selection (a `bundle` page), each explicit and previewed ([Web reader](#session-reader-ssession)) |
| [11 Tabs](web/boards/mk3/index.html#a11), [12 Columns](web/boards/mk3/index.html#a12) | the workspace modes, saved as `workspace` pages ([Workspaces](#workspaces)) |
| [13 Compare](web/boards/mk3/index.html#a13), [14 Timeline](web/boards/mk3/index.html#a14) | compare with its four alignments, the timeline, and the matching workspace modes |
| [15 User state](web/boards/mk3/index.html#a15) | marks, notes, saved queries, bundles and workspaces as the notes list shows them; marks are tags ([annotations.md](annotations.md#kinds)) |
| [16 Palette](web/boards/mk3/index.html#a16) | the palette scoped by selection, with disabled reasons, and the keyboard help |
| [17 State matrix](web/boards/mk3/index.html#a17) | populated, empty, partial, degraded and failed for every view ([state matrix](#state-matrix)) |
| [18 Settings](web/boards/mk3/index.html#a18) | density, show/hide defaults, keyboard, sources and access settings |

Parts of MK3.1 that do not bind: the redaction policy, redacted paths and "copy requires confirm" (stored text is shown as it is, with nothing masked); the "needs attention" repair suggestion (`index rebuild`), since derived data converges by itself; the "repaired" topology edge (links come only from explicit markers); the "insights" label (derived data has no umbrella name, [measures.md](measures.md#principles)); and the phase outline of 04.

#### MK2 elements

| Element | Governs now |
|---|---|
| three panes (facet rail, result list, reader) with a side panel | MK2, for the wide search layout with a reading pane; MK3.1 02 for the hit rows |
| facets `provider`, `repo`, `has: tool_use · thinking · paste`, saved queries in the facet rail | MK2; scoped counts from MK3.1 02 |
| side panel tabs messages · raw · source | MK2 for the tab set (Outline · Raw · Source); MK3.1 08 for the panels inside |
| source panel: arrival route, source path, byte cursor, hash, derived facts | MK2. The privacy line reads "local archive only"; derived facts never include guessed phases |
| reader header actions star and note, with the equivalent CLI line beside them | MK2; starring is `tag star`; the keys are the [keys](web.md#keys) table's |
| status strip: daemon uptime, live lag per source, capture connection, index pending, key hints | MK2 |
| `⌘K` and `:` palette, `g a` for annotations | MK2 for the palette keys; the go-to keys are the [keys](web.md#keys) table's (`g n` is Notes); MK3.1 16 for the palette |
| one keymap across web, CLI picker and palette ("Same verbs, same letters") | MK2 keymap, as the [keys](web.md#keys) table. A delete key does not exist (Polylogue has no deletion) |
| empty, loading, degraded and failure states on every surface; calm persistent status, never a blocking modal; the way out is always a line the user could run | MK2 for the rule; MK3.1 17 for the matrix. The ways out are everyday lines; there are no repair commands ([architecture.md](architecture.md#principles)) |
| the daemon counting its own use, local only, readable from every surface: query runs, reader opens by surface, time spent per session, per-component lag | MK2 telemetry, as Status's own-use panel. The counters live with the query runs in `archive/queries.db`, and nothing is purged |
| status panels: archive counts, sources with lag, capture, recent, diagnostics | MK2's terminal cockpit, as the [Status](#status-and-settings-status-settings) view and the status strip. No terminal UI is built now, and diagnostics suggest everyday commands only |
| fuzzy selector: descriptor-driven, preview pane, multi-select, print or open the choice | MK2, for the CLI picker ([terminal.md](terminal.md#the-picker)) |
| CLI: bare overview with source bars, completion popup with counts, opening the latest session in the web reader | MK2, for the CLI ([terminal.md](terminal.md#the-start-screen), [completion.md](completion.md)) |
| data-flow invariants: any surface renders anything by reference alone; nothing leaves the machine unless the user writes it out or configures a listen address | MK2 |
| context from multi-select, message references without copied payloads | MK2, as **Copy as context**: the `brief` of the marked rows ([web reader](#session-reader-ssession)) |

#### Views

| View | Baseline |
|---|---|
| [Home](web-views.md#home-) | [boards/home.html](web/boards/home.html) (cards and grouped search results); [mockups/index.html](web/mockups/index.html) (recent sessions with links column, recent notes, sources) |
| [Search](web-views.md#search-searchq) | [mockups/search.html](web/mockups/search.html) (summary, defaults line, Refine, hits grouped by session); grouped results also on [boards/home.html](web/boards/home.html) |
| [Session reader](#session-reader-ssession) | [boards/reader.html](web/boards/reader.html) (message cards, collapsed tool lines, delegation card, lineage, notes and views rails); [mockups/session.html](web/mockups/session.html) (toggles, compaction, branch and inherited-prefix lines) |
| [Running](#running-and-waiting-running-waiting) | [boards/running.html](web/boards/running.html) |
| [Session report](#session-report-ssessionreport) | [boards/report.html](web/boards/report.html) |
| [Share an excerpt](#share-an-excerpt-ssessionshare) | [boards/share.html](web/boards/share.html) |
| [Claims](#notes-claims-and-triage-notes-claims-triage), [Review](#review-and-compare-review-compare) | [boards/claims.html](web/boards/claims.html) |
| [Pages](#the-page-view): a page | [boards/page.html](web/boards/page.html) (sections, slots, sessions on the page); [mockups/page.html](web/mockups/page.html) (members, the send composer, decision box, saved result, live query) |
| [Pages](#the-page-routes): the page list | [boards/pages.html](web/boards/pages.html) |
| [Project story](#project-story) | [boards/story.html](web/boards/story.html) |
| [Rubric runs](#rubric-runs-judge) | [boards/claims.html](web/boards/claims.html) (sampled items, agreement so far) |
| [Workspaces](#workspaces) | MK3.1 11–14 |
| [Cost](web-views.md#cost) | [mockups/cost.html](web/mockups/cost.html), chosen where it differs from [boards/cost.html](web/boards/cost.html) (cost by origin, most expensive sessions, the Codex observation subset priced apart) |
| Extension popup | [boards/extension-popup.html](web/boards/extension-popup.html) |
| [Compare](#review-and-compare-review-compare), [Timeline](#timeline-days-firehose) | MK3.1 13–14 |
| [Pastes and attachments](#pastes-attachments-topics) | MK3.1 06–07 |
| [Notes](#notes-claims-and-triage-notes-claims-triage) | MK3.1 15 |
| [Status](#status-and-settings-status-settings) | MK2 status panels and own-use counters |
| [Settings](#status-and-settings-status-settings) | MK3.1 18 |

Parts of the canvas boards and mockups that do not bind, because the text decides otherwise:
- The navigation on the boards lists Home, Running, Cost and Pages; the full navigation is in the [frame](web.md#frame).
- On the page boards, the composer that addresses a session and its list of sent messages are the send composer (`send … --page --section`), and the table of contents is the contents view ([Pages](#the-page-routes)). The boards draw no citations, margin, Backlinks panel, proposals or in-place editing; those follow [web-views.md](#pages-on-the-web).
- The share board flags paths under the home directory and lists `has:secret` blocks; sharing writes stored text unchanged with nothing flagged ([share](#share-an-excerpt-ssessionshare)).
- Tool durations show on shell and subagent calls only; a duration on a file read in a mockup does not bind.
- The mockups' "export JSON" link is `read --format json`; there is no export verb ([reading.md](reading.md#formats-and-destinations)).
- The boards' footers show a CLI line only; every view's footer also shows its MCP call ([frame](web.md#frame)).

### Views without a board

Views that no board draws are drawn in Claude Design before they are built, with at least two versions wherever layout is a real choice; the operator picks one, and the chosen board becomes that view's baseline.

The views without a board: the heatmap, the firehose, the note page, triage, analysis, saved and kept, the live-session control panel, the flow panel, a page's board and table layouts and its contents view and history panel, the page's margin with citation sidenotes and discussion, the Backlinks panel, in-place Markdown editing with its pickers, proposals and tracked changes, the active-page header and **+ page** while reading, the bundle composer, the judging-pass rankings and calibration panels, the trace view, and the extension's in-page UI. Their behaviour in [Web views](web-views.md) and [Web reader](web-views.md#session-reading) binds; their layout does not until the board exists.

## Web views

These views use the [web UI frame](web.md#frame). Session and document reading is described in [Web reader](#session-reading); the page model the Pages views draw is [pages.md](pages.md). Every view is a line or a command, and its footer shows that CLI line and the MCP call that reproduce it ([web.md](web.md#frame)); the HTTP routes behind the views are in [web.md](web.md#routes).

### Web views and routes

| View | Route | Line or command |
|---|---|---|
| [Home](#home-) | `/` | the sections of bare `polylogue`: `polylogue waiting`, `polylogue running`, `polylogue recent`; `polylogue status` |
| [Running, Waiting](#running-and-waiting-running-waiting) | `/running`, `/waiting` | `polylogue running`, `polylogue waiting`; `read --follow`; `answer`, `interrupt`, `send` |
| [Search](#search-searchq) | `/search?q=QUERY` | the listing `polylogue 'QUERY'` with `polylogue 'QUERY \| measure facets'` for the rail; `save` |
| [Session reader](#session-reader-ssession) | `/s/SESSION` | `polylogue SESSION read` with every view and show/hide word; `note`, `tag`, `edit`, `withdraw`, `send`, `resume` (with `--in`), `brief` |
| [Notes, claims, triage](#notes-claims-and-triage-notes-claims-triage) | `/notes`, `/claims`, `/triage` | `polylogue annotations`, `polylogue 'annotations where kind:claim'`, `polylogue triage` |
| [Review and compare](#review-and-compare-review-compare) | `/review`, `/compare` | `polylogue review`; `judge`; `polylogue result:01JD7Q4M read --view compare --blind` on a saved result; `read --view compare --align prompt\|lineage\|time\|file` |
| [Rubric runs](#rubric-runs-judge) | `/judge` | `\| sample`, `\| measure agreement`, forecasts' calibration, rubric runs ([judging.md](judging.md)) |
| [Pages](#the-page-routes) | `/pages`, `/page/NAME` | `polylogue pages`; `polylogue page:NAME read` with its views and `--at`; `save page:NAME`, `note --section`, `edit`, `judge`, `withdraw`, `import` of a working copy; `polylogue 'links where target:REF'` for backlinks |
| [Project story](#project-story) | `/page/NAME` | a page from the `project-story` template |
| [Workspaces](#workspaces) | `/w/MODE`, `/page/NAME` | a page from the `workspace` template |
| [Timeline, days, firehose](#timeline-days-firehose) | `/timeline`, `/day/DATE`, `/firehose` | time conditions and `\| group by day(at)`; `polylogue recent read --follow` |
| [Cost](#cost) | `/cost` | `\| measure usage`, `responses`, `quota`, `outlook`, `daily`; the built-in page `page:cost` |
| [Analysis](#analysis-analysisq) | `/analysis?q=QUERY` | any `\| measure` or `\| agg` query |
| [Pastes, attachments, topics](#pastes-attachments-topics) | `/pastes`, `/attachments`, `/topic?q=QUERY` | `polylogue pastes`, `polylogue attachments`, `polylogue 'QUERY' read` |
| [Status, Settings](#status-and-settings-status-settings) | `/status`, `/settings` | `polylogue status`; `polylogue set` (listing and writing) |
| [Saved and kept](#saved-and-kept-saved-rresult) | `/saved`, `/r/RESULT` | `polylogue saved`; `polylogue result:01JD7Q4M read`; "run again" is `query:<hash>` |

### Home `/`

The sections of bare `polylogue` ([terminal.md](terminal.md#the-start-screen)), as a view, from the same status snapshot. Both render the built-in page `page:home` ([pages.md](#page-templates-and-built-in-pages)), so revising that page changes the terminal's start screen and this view together:
1. **The status line:** health, session count, how up to date, the quota windows (`claude 5h 61 % (resets 16:40) · codex week 34 %`). Its words and state are the status reply's `headline` ([operations.md](operations.md#what-it-shows)), the one the terminal's start screen shows, and the sections below it read the same reply's `running`, `quota`, `missing` and `notices`. The query field above it is focused on load.
2. **Waiting on you** (the rows of `waiting`), when not empty: one row per waiting session with what it waits for and the [live-session controls](#live-session-control-panel); a permission request shows **Allow** and **Deny** directly.
3. **Running** (the rows of `running`): state word and since, what it is doing, repository.
4. **Recent** (the rows of `recent`): logical sessions ([sessions.md](sessions.md#logical-sessions)), each expandable into its physical sessions; columns last active · session · title · links (`fork of …`, `continues …`, `1 subagent`, `⑂ 1 abandoned branch`) · messages · cost (own cost, with `+ $X sub` muted beside it; the header names the money kind) · notes and tags · the provider URL when known. A browser has no working directory, so where the terminal shows recent sessions *here*, the web shows all recent ones with a repository filter.
5. **Next:** the actions bare `polylogue` offers as `next:` (answer the first waiting session, read the first running one live, this week's sessions), as buttons.

Below the sections, **Pages changed since you looked** and **Open items** (`page:home`'s remaining sections, [page-templates.md](#built-in-pages-and-templates)) show when they have rows; then cards **Last 14 days** (prompts, tool calls, errors), **Known cost** (with its money kind and the unknown count) and **Notices** (the rows of `notices`, only when there is one); **Recent notes** (time · kind · text · author · target); **Sources** (source · location · inputs · sessions · last new; unrecognised record types and parse problems). On wide screens the inspector lists saved queries.

Every number links to the query that produced it.

### Running and Waiting `/running`, `/waiting`

**Running** shows the rows of the built-in saved query `running`.
- Title `Running now · 2 sessions · 1 waiting on you · 15:00`.
- **Window line:** `Anthropic 5h: $X API-equivalent so far · resets HH:MM · week N% (reported)`.
- One section per repository (worktrees grouped under their repository), headed by its path, with a peer warning (`⚠ 2 agents in /home/op/morrow`) when several live sessions share it.
- One row per session: state word and since; title; reference, start, pid; what it is doing (`waiting on you: permission for Bash: cargo test --all`, or `open tool call: exec, since 14:58:30`); the **process tree** (`codex (pid 5202) → cargo test parser (pid 5230, 14:58:32)`), each child linked to the tool call whose pre and post hook events bracket its start; model; cost so far; task (the live task a `TaskClaimed` event set, [live-sessions.md](live-sessions.md)); subagents nested as a tree.
- Order: waiting, working, idle, unknown. **Stopped** lists `stale` sessions with the reason (`process gone at 13:40, no end event`).
- Footer: the state legend and the line `polylogue running`.

**Work tree and context flow.** A row expands into its logical session's physical sessions (subagents, forks, continuations) with what flowed on each edge: subagent instruction and final reply; briefs (a takeover included) and sent messages, each with its delivery state (prepared, delivered, used), size, references and what was left out; compaction boundaries with what they evicted. The same graph is the reader's flow panel.

A row opens the reader at the latest message, reading live (`read --follow`). Each live row carries the [live-session controls](#live-session-control-panel) inline. **Open in terminal** appears when the harness's terminal is known through the desktop's services; otherwise the `resume` line is offered to copy. `x` marks rows; the selection bar offers **Send** (`send` to each; ended sessions are listed as skipped, each with the line that sends to it alone) and **Interrupt**. The view updates in place, recomputes at each state's `until`, reorders only when no row has focus, and announces "1 session now waiting" to screen readers.

**Waiting** shows the rows of `waiting`, the longest wait first, each with what it waits for and its answer in place:
- a permission request: the tool and its input in full, **Allow**, **Deny** with an optional reason, and **Always allow** where the harness has one (`answer allow --standing`);
- a question the session asked: the question and a text field whose submit is `answer 'TEXT'`;
- a held web-chat turn: the turn's text, **Allow** to release it and **Deny** to cancel it.

The first answer wins, from any surface; a late one shows what won. Lines: `polylogue waiting`, `polylogue codex:019d0f2a answer allow`, `polylogue codex:019d0f2a answer 'use the staging database'`.

### Search `/search?q=…`

- **Left rail:** facets for the unit from `| measure facets` in the listing's reply, with whole-population counts, scoped and global (sessions: origin, repository, harness, model, date, live state, tag, outcome, `has:` tool_use · thinking · paste; messages add author; tool calls add tool family and outcome), with **saved queries ★** below them. Editing a facet rewrites its condition's span in the parsed query ([web.md](web.md#routes)), keeping the rest of the query as typed.
- **Summary line** (`3 sessions · 8 matching messages for chrono`; a single plain word adds `searched the word "chrono"`); the **read as** line, the selection read back in words as `--explain` gives it; the **defaults line** (`Excluded by default: inherited copies (#4 repeats #2), messages on abandoned branches (1 hit in chatgpt:68f0a1b2). include them · explain this line`), where **include them** adds the conditions that lift those defaults. The view asks its line as every client asks it, without `--why`; **Explain these rows** asks the same line with `--why` and shows the rows each condition kept. On later pages, **Explain from the first page** starts a new listing with those explanations.
- **Session and message results** group by session: title; `id · date · N msgs · tags`, the id being the session's short reference with the whole one as its title, and the message count asked for beside the unit's own columns (`fields` with `+`; a line that names `+cost` adds the cost, which reads every response of each listed session until sessions keep their cost); hits `HH:MM · author — snippet` with the match marked; subagent hits as `↳ subagent claude-code:… (Explore)` under the parent; notes on a hit inline; `N more hits in this session`. Opening a hit reads its message with the messages around it (`/m/MESSAGE?around=3`); a hit in a session the row folds in (a subagent, a continuation) names that session beside the snippet.
- Other units use the shared results table with reference columns linked.
- **Also in tool output: N hits · show them** when the defaults exclude tool output.
- **Refine:** suggestions from the parsed query (narrower origin, author, a grouped count, related notes) that come in the listing's reply, each a link; never a model call.
- **Coverage line:** `exact`, or `ranked (semantic): candidates exact, order by similarity` ([search.md](search.md#semantic-ranking)).
- **Wide layout** (1,600 px and wider): results, a reading pane with the focused result in the reader's compact form, and the inspector. `Enter` opens the full reader.

The query field is the selection of a line and completes through the daemon ([completion.md](completion.md#positions)), with the count as preview. The daemon reads it by the first-word rules of the command line ([interfaces.md](interfaces.md#the-first-word)): a saved name (`running`, `waiting`, `recent`, one of your own) is that saved query, a unit name lists the unit, and any other single plain word searches for that word. `x` marks hits or sessions; the selection bar offers **Note** (`note`), **Tag** (`tag`), **Save rows** (`save` with no name, giving `result:<id>`), **Compare** (`read --view compare`, two or more sessions), **Add to page** (`save page:NAME`, one slot per row, with the section, form and mode chosen in the `+` picker), **Pin** (`save page:pinned`) and **Copy as context** (the marked rows' `brief`). **Save query** names the question and keeps today's rows (`save NAME`); **Save and watch** adds notices of rows that start matching (`save NAME --watch`) ([saved-queries.md](saved-queries.md#save)). **Note all matches** and **Tag all matches** show the count and the first rows, then send the step with `all`. A page of results says which rows it shows (`Rows 51–100`) and links **First**, **Previous** and **Next** from the listing reply's `offset`, `previous` and `next`; each link keeps the options the listing was asked with. Results are a snapshot with a read position; a banner "N new matches since this view was read · refresh" appears when the stream reports rows that start matching.

Lines: `polylogue 'rate limit'`, `polylogue 'rate limit | measure facets'`, `polylogue 'rate limit' save rate-limits --watch`, `polylogue 'repo:sinex rate limit' tag rate-limits --all`.

### Notes, claims and triage `/notes`, `/claims`, `/triage`

- **`/notes`:** the `annotations` listing, its filters written as conditions: kind, author (operator, agents, a session, `unattributed`, `via`), target, judged state (unjudged by the operator, accepted, rejected), conflict, stale (target text changed since its `seen_hash`) and withdrawn (`withdrawn:*`). Rows: kind badge, body, target, author, time, judgments, check badge. Marked rows take **Judge**, **Withdraw** and **Tag**. Any author's judgment is shown as that author's opinion; acceptance means an operator judgment ([judging.md](judging.md#verdicts-on-annotations)). A note opens its page ([Web reader](#document-message-and-note-pages)).
- **`/claims`:** the `claim` annotations. Each shows its **check** badge (`holds`, `fails`, `unknown` with the reason, `unchecked`) with the check query, `expects rows · got N` and the failing rows linked; the verification it rests on is shown as the check command and exit status the transcript records (`cargo test · exit 101`, or a declared wrapper's `job 1234 · cargo test · exit 101`), never as the agent's words. The header reads `checks evaluated now, at read time · never stored · never a verdict`. An accepted claim that the archive now contradicts says so. "Claimed done, last check failed" is one filter here.
- **`/triage`:** the rows of the built-in saved query `triage`, sessions ordered by the sum of named facts, each with its contribution; tagging a row `triaged` (`tag triaged`) removes it.
- **Marks:** starring is a tag (`tag star`), shown as a toggle on every session and message.

Lines: `polylogue annotations`, `polylogue 'annotations where kind:claim'`, `polylogue triage`, `polylogue annotation:01JB7Q2M withdraw`.

### Review and compare `/review`, `/compare`

**`/review`** shows the rows of the built-in saved query `review`: annotations by agents and programs that the operator has not judged, newest first ([judging.md](judging.md#verdicts-on-annotations)). Each row is a card: kind, text, author and `via`, target with its last messages, relations, check state. **Accept** and **Reject** (`a`, `r`) and Defer, each with an optional reason, judge the exact revision shown. A selector chooses whose judgments count (`judged_by:`, by default the operator). Marked cards are judged in one step, as `polylogue review pick judge accept` does on the command line. A judgment is never a gate, and the queue may stay long.

**`/compare`** reads two or more rows with the `compare` view ([reading.md](reading.md#compare-and-blind)): headers per side (title, origin, relation such as `fork @ msg 42`, counts); paired rows aligned by the chosen rule, with a gutter naming the row type (`same`, `shared paste`, `divergent`, `shared file`, `decision`) and tool outcomes per side; a **metadata diff** above (model, harness, duration, tool calls, errors, cost, outcome); a footer with the alignment rule and counts. The alignment switcher **by prompt · by lineage · by time · by shared file** is `--align prompt|lineage|time|file` ([reading.md](reading.md#compare-and-blind)): by prompt (the default) pairs matching prompts; by lineage pairs a fork and its parent from the branch point; by time interleaves by wall-clock time; by shared file puts edits to the same file side by side. Shared message identity and the recorded branch point are exact; any other pairing is labelled as the alignment rule, never "same message". A missing side stays visible (`missing on right`). For more than two rows, a metadata table with one column per row, compared on matched tasks with denominators. **Prefer** on a dimension records a comparison (`judge REF --on DIMENSION`); **Tie**, **Incomparable**, **Abstain** and **Insufficient evidence** record the other verdicts ([judging.md](judging.md)). **Add both to page** places the sides on a page (`save page:NAME`), and **Fix paired messages on a page** places the paired messages with `--fixed`.

**Compare blind** first saves the rows (`save` with no name, giving a saved result), then reads the saved result with `--view compare --blind`: the sides are labelled `A`, `B` with identifying fields removed and tool names shown by family, and the view shows the seed. **Prefer A** and **Prefer B** on a dimension send `judge A --on DIMENSION --seed N` on the saved result; the daemon maps the label back. Once the comparison is recorded, **Reveal** reads the same saved result without `--blind`. Blind reading of anything but a saved result is not offered.

Lines: `polylogue review`, `polylogue annotation:01JB7Q2M@2 judge accept`, `polylogue 'session:codex:019d0f2a OR session:claude-code:7f3a2c10' read --view compare --align file`, `polylogue 'session:codex:019d0f2a OR session:claude-code:7f3a2c10' save`, `polylogue result:01JD7Q4M read --view compare --blind`, `polylogue result:01JD7Q4M judge A --on correctness --seed 7`.

### Rubric runs `/judge`

This view shows how an agent applied a rubric to a saved result. Its rows are annotations. See [Rubrics and rubric runs](judging.md#rubrics-and-rubric-runs).

- **Rubric runs:** each run with its rubric and exact revision, author, population (`result:<id>`), coverage (rows with a value or an abstention against the saved rows), abstentions with their reasons, and refused values; **Withdraw the rubric run** withdraws its whole set in one step.
- **Sample to judge:** **Draw a sample** keeps a seeded, reproducible sample of the rubric run's values (`polylogue 'annotations where rubric_run:outcomes-r2 | sample 20 seed 7' save`), and the view prints the seed so the same sample can be drawn again. The sample is then judged one card at a time: the card shows the value, its target with its last messages, and the rubric's field and allowed values, with the annotator's identity hidden until the verdict; **Accept** and **Reject** (`a`, `r`) and Defer judge the exact revision shown, as on [Review](#review-and-compare-review-compare). Pairs of rows from a sample go to [Compare blind](#review-and-compare-review-compare).
- **Agreement:** the rubric run against the operator's judgments (`| measure agreement`), with its denominator and the excluded, incompatible and conflicting counts; a selector chooses whose judgments it is measured against (`judged_by:`). A rubric run with no judged sample shows `not measured`, never a figure.
- **Rankings:** over comparisons on one dimension, `| measure ranking` gives win rates and a fitted order, each rank with its number of comparisons; the uncertain pairs are listed as **Compare these** buttons, each the ready `judge` line.
- **Forecasts' calibration:** forecasts grouped by stated probability against how often they came true, counting only forecasts written before their event resolved, with the count beside every bucket ([judging.md](judging.md#forecasts)).
- **Run the rubric again:** after the rubric is revised, the same saved result is offered for a new run, with the line that starts an agent on it; the new run's values derive from the new revision, and agreement is shown per revision side by side.

Lines: `polylogue 'annotations where rubric_run:outcomes-r2 | sample 20 seed 7' save`, `polylogue 'annotations where rubric_run:outcomes-r2 | measure agreement'`, `polylogue 'annotations where kind:comparison on:correctness | measure ranking'`, `polylogue annotation:01JB7Q2M judge accept`.

### The page routes

The routes are `/pages` (the page list) and `/page/NAME` (one page). The model is [pages.md](pages.md); the page view, citing while reading, editing, moving, proposals and history are [pages on the web](#pages-on-the-web).

**`/pages`** is the page list: the unit `pages` with its grounding counts, grouped by name prefix and tag, with **New page** ([pages on the web](#the-page-list)).

**`/page/NAME`** is the page's `read`; its query string carries the `read` step's argument names (`/page/flaky-ci?view=contents`, `/page/flaky-ci?at=48390`, `/page/flaky-ci?view=changes&from=seen`). It shows the page in its layout with citations as sidenotes, the Backlinks panel, the decision box, members and history ([pages on the web](#the-page-view)); `+` in every other view places what is focused on the tab's active page ([pages on the web](#citing-while-reading)).

Lines: `polylogue pages`, `polylogue page:flaky-ci read --view changes --from seen`, `polylogue page:flaky-ci read --at 2026-11-10`, `polylogue 'messages where "flaky" repo:morrow since:7d' save page:flaky-ci --section Evidence --fixed`, `polylogue annotation:01JC7Q2M withdraw`, `polylogue import flaky-ci.md`.

### Project story

A page from the `project-story` template, bound to a repository (`polylogue page:morrow/story note 'Morrow story' --as page --template project-story --param repo=morrow`) and read at `/page/morrow/story`. Its slots are live queries over `$repo`, so it shows stored facts and checked notes; any prose on it is written by people or agents and cited, never generated by Polylogue: the repository's identity (its root commit); **Sessions per logical week** (week, Claude Code, Codex, web chats, models, cost), with delegated work beside it and never mixed in; **What happened** per session (date, link, title, cost, a finding with its check state, decisions, commits); **Outcomes** from sampled judging passes with the sampling stated, an unsampled pass labelled unsampled. Commits and pull requests come from captured git data, or from Sinex in primary mode. The `feature-story` template renders the same way over a feature, and the `week` and `day` templates over a week or a day, with an **Account** section of cited prose an agent writes from the live sections ([pages.md](#page-templates-and-built-in-pages)).

Lines: `polylogue page:morrow/story read`, `polylogue page:morrow/story save`.

### Timeline, days, firehose

- **`/timeline`:** a year **calendar heatmap** (sessions, prompts, cost or tool errors per logical day, with an accessible table equivalent); below it a **scrubbable time axis** with rows per repository or harness, sessions as bars, tool errors as marks and notes as `◆`; drag selects a window, the wheel zooms hour ↔ day ↔ week; the table below lists the window's sessions and events. Timeline, table and measures share three bindings: the time window (the line's `since:` and `until:`), the focused item (opened at its neighbourhood with `--around`, never by loading every earlier message), and the file at a moment. The header names the zone and the logical day start ([installing.md](installing.md#configuration)).
- **`/day/DATE`:** the logical day's activity by time (each with its time source), notes and decisions, cost and usage, previous and next, **This day in other years** (a `month_day` condition), **Undated records**. In primary mode a wake-to-wake view of the day, read from Sinex, appears beside it.
- **File at a moment:** a file's state graded by what is recorded: known (after a successful edit), possible (after a failed one), unknown; never by re-running commands. It comes from the `changes` view's data.
- **`/firehose`:** the timeline reading new rows live with no window end, over AI-session records (messages, tool calls, notes, deliveries) at full detail. The cross-source firehose is Sinex's, a query read live over its confirmed stream; in primary mode `/firehose` links to it.

Lines: `polylogue 'messages where since:365d | group by day(at) | count'`; for `/day/2026-10-08`, `polylogue 'sessions where since:2026-10-08 until:2026-10-08'`, `polylogue 'sessions where since:2026-10-08 until:2026-10-08 | measure usage'`, `polylogue 'messages where since:2026-10-01 until:2026-10-31 active:* | group by day(at) | count'` and `polylogue 'sessions where month_day:10-08'`; `polylogue 'messages where at:unknown'`, `polylogue recent read --follow`.

### Cost

`/cost`, the built-in page `page:cost` ([pages.md](#page-templates-and-built-in-pages)) rendered in the web UI; revising that page changes this view.

- Title `Cost · since Oct 01` and its line; group by **day · model · origin · repository**.
- **Subscription windows** (`| measure quota`): window, API-equivalent so far, reset, reported percentage; history with rate-limit events. **Billing-cycle outlook** (`| measure outlook`).
- Cards: **Known cost** with its money kind and the exact value in a tooltip; **Unknown** (`4 sessions — item-only Codex rollouts and subscription chats`); **Price table** in use; **Most expensive**.
- **By day** with a bar column; unknown days hatched with the word `unknown`; the total `$5.86 + 4 sessions unknown`; sessions count logical sessions, and cost includes subagents.
- **By model** (input, output, cache read, cache write, cost; a `(not recorded)` row; the Codex observation subset priced apart); **By origin**; **By repository**.
- **Most expensive sessions:** own cost, `+ $X subagent`, tool errors; paged, never a fixed top N; sessions of unknown cost listed after, counted, never ranked as zero.

Every table has its own line in the footer. Dollars show two decimals in tables and the exact value in the tooltip. Unknown is never `$0` and never a zero-height bar, and a column never mixes money kinds ([measures.md](measures.md#cost-and-usage)).

Lines: `polylogue 'sessions since:2026-10-01 | measure usage'`, `polylogue 'sessions since:2026-10-01 | measure daily:api_cost'`, `polylogue 'sessions since:2026-10-01 | measure responses'`, `polylogue 'sessions since:30d | measure quota'`, `polylogue 'sessions | measure outlook'`.

### Analysis `/analysis?q=…`

Renders any `| measure` or `| agg` query, or a saved figure, as **a chart and its table**. The chart form follows the reply's shape: a series over time → bars per grain (lines for cumulative measures); a grouped count or sum → horizontal bars sorted by value; a distribution → a histogram or a percentile strip (nearest-rank percentiles); survival → a step curve; a comparison across groups → paired bars with denominators. Every chart shows its unit, denominator query, scope, the count of unknowns (hatched, never zero) and the product's validity note ([measures.md](measures.md#rules)); each bar or point opens the rows behind it. Charts are SVG rendered by the daemon from the typed reply, with the shell adding hover and selection; there is no charting script. **Save as figure** saves the shown query under a name with its denominator (`save NAME --denominator 'QUERY'`), so it can be cited.

Lines: `polylogue 'tool_calls since:30d | measure survival'`, `polylogue 'tool_calls where outcome:error since:30d | group by tool | count' save tool-errors --denominator 'tool_calls since:30d | group by tool | count'`.

### Pastes, attachments, topics

- **`/pastes`:** paste spans across the archive grouped by content hash, with repeat counts, first and last use, and sessions; **repeats only** narrows to spans pasted more than once. Backed by the `pastes` unit.
- **`/attachments`:** a grid and list of attachments with who supplied them, availability state, size and session; filters by media type and origin. Backed by the `attachments` unit; an attachment's bytes open through `read`.
- **`/topic?q=…`:** one reading of every message matching a query across sessions, oldest first, grouped by session with one line of context on each side (`read --around 1`).

Lines: `polylogue pastes`, `polylogue attachments`, `polylogue 'messages where chrono' read --around 1`.

### Status and Settings `/status`, `/settings`

**Status.** The figures, states and verdicts are [operations.md](operations.md#status)'s; this is their view.
- **Verdict** (`healthy`, `degraded`, `unknown`) with its reasons.
- **Daemon** (pid, since, up to date); **archive** (path as `[archive]`, sizes); **inputs** (stored, waiting, failed); sessions and messages with abandoned and inherited counts; a per-source table (location, inputs, sessions, last new, **live lag**); unrecognised record types; parse problems; markers not applied; notes with missing targets; conflicts; accepted claims whose check fails; settings whose current value someone other than the operator set; watches with their authors; vectors; primary-mode position and lag.
- Every figure carries its state (`measured`, `none_found`, `not_measured`, `unavailable`); an unmeasured figure is never shown as zero or healthy.
- **Catching up:** inputs waiting, rate, and an ETA from the measured rate.
- **Own use:** runs by surface and latency class, p50 and p95 per class against its [budget](operations.md#latency-classes), most-run queries and fields, reader opens by surface, time spent reading per session; local only, from the recorded runs and the daemon's counters.
- **Notices** with their channel and delivery state ([operations.md](operations.md#notices)).

The storage check `status --verify` runs from the command line only; the view shows the line.

**Settings** are annotations with history and author, listed by `set` with their values, scopes and who set them; opening one shows its allowed values and history (`set KEY`), and a change writes it (`set KEY VALUE`). This view edits those a person sets through the web:
- **View preferences:** density; show/hide defaults (tool output and pastes over N lines); single-key shortcuts on or off; theme (system, light, dark) and the palette source; rail and panel state per view.
- **The operator's facts and open choices** ([installing.md](installing.md#configuration)): logical day (read from Sinex in primary mode), subscription plan and price table, enabled alternates (`reading.alternates`), quiet hours and interrupt budget (Sinex's in primary mode), listen address and authentication, the optional away command.

Every change shows who made it and when. Lines: `polylogue status`, `polylogue set`, `polylogue set reading.alternates translation:pl`.

### Saved and kept `/saved`, `/r/RESULT`

**`/saved`** shows the rows of the built-in saved query `saved`: name, revision, text, the newest saved result and whether it is watched ([saved-queries.md](saved-queries.md)). Each opens `/search?q=query:NAME`, run at the time of reading. Actions: **Save again** (`query:NAME save NAME`, which stores today's rows as a new saved result and moves `result:NAME` to it), **Save and watch** (`query:NAME save NAME --watch`), **Open in analysis** and **Withdraw** (the saved query's annotation withdrawn; a built-in name comes back). `polylogue query:NAME read` gives the saved query's page: text, revisions, saved results, watch and dependents.

**`/r/RESULT`** shows a saved result: its stored rows, never re-run, with when they were kept, the question and the read position. **Run again** runs its question (`query:<hash>`) now, as a separate act, beside the stored rows.

Lines: `polylogue saved`, `polylogue query:failing read`, `polylogue result:01JD7Q4M read`, `polylogue query:3f9a1c2e`.

### Session reading

Session, document and note views use the [web UI frame](web.md#frame) and the shared [reading pipeline](reading.md). Each is the `read` verb on its selection: the route passes the `read` step's argument names in its query string, and the footer shows the CLI line and the MCP call that give the same reading ([web.md](web.md#routes)).

### Session reader `/s/SESSION`

The most important surface. Message rendering, views and show/hide are [reading.md](reading.md)'s; this section gives their web forms.

**Header.** Title (a derived title dimmed with its structural label); a mono line `claude-code:7f3a2c10-0002 · Oct 02 10:00–11:15 (1h 15m) · /home/op/morrow · branch main`; a line `claude-fable-5-1 · 18 messages · 3 prompts · 13 tool calls (1 error) · $2.85 (+ $0.16 in 1 subagent) · tag project:morrow`; a live chip when live; the **provider link** (`open in chatgpt.com`) when the origin records the session's URL. These come from the `figures` of the `read` reply's header ([transcripts.md](transcripts.md#message-headers)), the same ones the terminal's header shows. Actions: **Star** `s` (`tag star`), **Pin** `P` (`save page:pinned`), **Add to page** `+` (`save page:NAME`, onto the tab's [active page](#citing-while-reading)), **Note** `a` (`note`), **Tag** `t` (`tag`), **Brief** (`brief`), **Copy as prompt**, **Resume** (`resume`), **Fork** (`resume --fork`), **Resume in another harness** (`resume --in`), **Copy CLI line**, **Copy MCP call**. The view switcher lists the views of [reading.md](reading.md#views) that read the page's target (transcript · dialogue · overview · context · tree · changes · live · raw for a session; transcript and raw for a document; trace for a message), plus the flow panel, the report and share; a target with one view shows no switcher. The show/hide bar has one toggle per word of the closed table ([reading.md](reading.md#show-and-hide)): tools, thinking, harness, inherited, branches, spawns, annotations, turns, context; a toggle cycles a word's levels (`tools:line`, `tools:full`) where it has them. An alternate select appears when alternates exist ([reading.md](reading.md#alternates)).

**Rails.** The inspector, with the **Backlinks** panel (the pages that place the session or something in it, the notes and pages that link to it, citations of it or inside it, rolled up as `2 citations inside this session`; `links where target:REF`, [page-text.md](#backlinks)), and a left rail, shown by `m` or automatically above 200 messages, with the **outline** (the session's `turns` listing, one entry per human prompt, paged) and a **minimap** beside the scrollbar built from time buckets, authors and errors; click to jump. The outline shows no guessed phases.

**Message forms.**

| Element | Web form |
|---|---|
| Message header | `HH:MM` (a date line before the first message and each new day) · author (`you`, model name, `[claude-code]`, `injected context` with its delivery link, `unknown author`) · the first note right-aligned (`◆ decision: decided: chrono, not time · operator`) with `+N`; clicking expands all notes inline; at 1,440 px and wider notes also sit as margin sidenotes. The operator's messages on `--surface-sunk`. Permalink on the time; hover and focus show the action rail and **+ page**. Each header carries **Permalink** (`/m/MESSAGE`), **In conversation** (the message with its neighbours, `read --around`) and **Copy** (the message's text on this page, its reference, its `read` line). A note reads as its text, in the Markdown it was written in, with **open note** leading to its page. |
| Text | Markdown rendered, code highlighted, archived HTML inert. A link whose destination a browser cannot follow from the reader (`sandbox:`, `attachment:`, a script URL) is its text with the destination beside it, never a link to nowhere. A text continued from the page before reads inside the code fence or table it continues ([reading.md](reading.md#paging-and-budgets)) |
| Thinking | one dim line `thinking (N words)` with the first sentence and **show**, which reads the message with its thinking; full text with `thinking:full`; `thinking (encrypted)` or `(redacted)` |
| Tool call | one line, outcome first: `▸ Tool  target  outcome  [exit N]  [duration]`; on error, the first output line naming the failure beneath; the harness's result message joins the call line, and a footer says how many were joined. A call shown as its line alone is a line, not a disclosure, with **input and output** reading its message at `tools:full`. `tools:full` shows the family body below. Output cut to head and tail marks the omitted middle with its exact line count and a link that reads it whole |
| Durations | shell and subagent calls, when known; never file or search tools |
| Subagent call | `▸ Agent  Explore: Survey date crates  ok  7m  → claude-code:…/a7f3a2c1 (6 msgs)`; with `spawns:card`, the **delegation card**: child, type, counts, own and tree cost, instruction, final reply, the parent's next message, earlier attempts; `spawns:full` reads the child inline |
| Harness messages | one dim line; full with `harness:full` |
| Compaction | in place: `⟲ compacted (182.0k → 14.5k tokens) · manual · show summary`; the summary is a message shown on request, and the boundary lists what it evicted and kept ([sessions.md](sessions.md#compaction-boundaries)) |
| Branches | `⑂ 2 other versions of this reply · show`; `branches` indents them under the split |
| Inherited prefix | `↳ continues claude-code:7f3a2c10-0002 (18 earlier messages; show)`; `inherited` shows them |
| Continuation | `↪ continued by claude-code:7f3a2c10-0004 (Oct 03 14:00, resume — repeats these 18 messages, adds 10)` |
| Other events | dim lines: rate limit, away summary, model switch |
| Turns | with `turns`, dividers with burst size, latency, tool calls and cost; abandoned turns say so |
| Pastes | typed text plain; a pasted span shaded with its line saying where it came from; unknown authorship hatched; a paste over 20 lines shows as `paste · 214 lines · copy · copy typed-only` |
| Attachments | images inline; other files `▣ name (media type, size)` with **Download** (the attachment's `read` as bytes) and **Reveal in file manager** (through the desktop's services); SVG and HTML as links, never inline; the availability state and who supplied it ([sessions.md](sessions.md#attachments)) |
| Context meter | with `context`, the model's context size at each response against its window |

**Tool families.** Each recognised tool family has its own expanded body, and every family still collapses to the one line above. A call's family comes from its stored action ([sessions.md](sessions.md#messages)); an unrecognised tool uses the generic body.

| Family | Expanded body |
|---|---|
| Shell (`Bash`, `exec_command`, …) | the command highlighted, working directory, exit code, duration, stdout and stderr each whole at `tools:full` (with `tools:N`, the first and last N lines and `… N lines skipped (read whole)`); when the command ran through a declared wrapper (a job or task runner named in configuration), the wrapped command, the wrapper's job ID as the transcript shows it, and the exit status. This command and exit status are the verification record |
| File read | path (opens in the editor at the range), line range, line count, the first lines |
| File edit, write, patch | path; a unified diff with context; whether the edit applied; a failed edit says "may have changed the file" |
| Search (`Grep`, `Glob`, ripgrep in a shell) | pattern, path scope, hit count, hits as `file:line` links with the matching line |
| Web fetch, web search | URL with title and status; for a search, the query and the result list |
| Subagent, task | the delegation card |
| Todo, plan | a checklist with each item's state and which items changed |
| MCP call | server and tool, arguments and result summarised; calls to Polylogue's own MCP server link the objects they returned |
| Notebook edit | cell, kind, diff |
| Image view, screenshot | the image inline |
| Ask user, permission | the question, the reply and who answered (`operator` via web, terminal or harness) |

**Views on the web.** *overview* is a definition list (when, where, model, tools with errors, cost, how it ended, files, failing checks, notes); *context* shows what the model had at a selected message (parents → boundaries → tail), and its **What changed** control reads with `--diff` against an earlier message or a compaction; *tree* is the tree of the session's continuations, subagents and forks with own and tree cost; *changes* lists files edited (graded known, possible, unknown), commands with outcomes, commits and pull requests; *live* is this session's Running row with follow and controls; *raw* is the stored input records, inert; *trace* shows where a selected message, span, block, tool call or file line came from ([reading.md](reading.md#trace)), each step a link. The **flow panel** renders the `delegations` and `deliveries` units as the work tree of [Running](#running-and-waiting-running-waiting), and the **report** composes overview, changes, the session's tool calls and its claims; neither is a view, because both are compositions of query units.

**Reading pages.** The reader reads a session in pages through `read` with a budget ([reading.md](reading.md#paging-and-budgets)); a page is that table's default size. Paging links are First · Previous · Next · Latest, taken from the reply's `next` calls; a message's permalink is `/s/SESSION?from=message:MID`; changing the view or a show/hide word starts a new read at the page's first message. The content cursor and the flow panel's cursor are independent URL parameters; the outline is the session's `turns` listing, and the failure of an optional panel is shown beside the content. A stale cursor offers "Read changed · refresh from this message"; pages are never joined across a stale cursor. Long sessions keep a window of the DOM and read by position when scrolling past it.

Switching from a message's neighborhood to **Context** anchors the context at that message.

**Interactions.**
- **Action rail** per message on hover and focus: **Copy**, **Note**, **Decision** (`note --as decision`), **Tag**, **Star**, **Pin** (`save page:pinned`), **+ page** (`+`: the message as an excerpt on the active page's current section), **Add to page or context bundle** (`save page:NAME --section S`, choosing page, section and form), **Compare from here**, **Resume from here in another harness** (`resume --in HARNESS --at MESSAGE`), **Trace** (`read --view trace`), **Raw**, **Source**, **Permalink**.
- **Text selection:** selecting text in a message opens the selection toolbar: **Highlight**, **Note**, **Claim**, **Send** and **+ page**, which places the selected text as a span excerpt on the active page (`polylogue 'span:message:codex:01a20000-0005:msg_01a20000a11#c=0-96' save page:flaky-ci --section Evidence`). Copying a selection also carries its span reference, so pasting it into a page paragraph offers to cite it ([pages on the web](#copy-and-paste)).
- **Tool calls and rows:** **+ page** on a tool call line places its card; with part of its output selected, a span of the output. On a result row it places the row, keeping a live query's rows first ([pages on the web](#citing-while-reading)).
- **Range selection** (shift-click two headers, or `x` on each): **Share excerpt**, **Add range to page** (`save page:NAME`, one slot per message), **Copy range as Markdown**, **Copy as context** (the range's `brief`, in Markdown).
- **Places in the session:** above the reading, **Start**, **Latest** (`read --last 20`), **Turns** (`turns where session:REF`), **From date** (`read --from DATE`) and **Find in session**. **Start**, **Latest** and **From date** keep the reading's annotation cutoff (`at`).
- **Search in the session:** a field in the view bar runs a message query scoped to the session (`messages where session:REF …`; today the field is prefilled with that query and opens its results), jumps by position and steps with `n`/`N`; a match inside a collapsed block opens a window around it. The browser's own search sees only loaded pages.
- **Outcome:** `1`/`2`/`3` and a select in the facts (`note solved --as outcome`).
- **Open in editor** (`o`): the session's working directory, or a tool line's file at its line, through the desktop's services; disabled with a reason when the path does not exist on this machine.

**Resume and brief** ([session-control.md](session-control.md#resume), [agent-context.md](agent-context.md#brief)):
- **Resume** reopens the session in its own harness in the directory where it ran. The browser is not a terminal, so the reader shows the command `resume` would run, with **Copy** and **Open in terminal** (through the desktop's services). A running session is not reopened: the reader offers live reading and the composer instead.
- **Fork** (`resume --fork`) will open the harness's own fork of the session, a new session sharing its history up to now that the archive links to it as a `fork`; like Resume, the reader shows the command with **Copy** and **Open in terminal**, and works on running and ended sessions. A harness with no fork of its own disables it with the reason and offers **Resume in another harness**. Where the harness allows a running session to be opened in a second client, **Resume anyway** (`resume --anyway`) will be offered beside live reading.
- **Resume in another harness** (`resume --in HARNESS`, from a message with `--at MESSAGE`; **Directory** sets `--cwd`; **Stop the source** sets `--stop-source`) starts a new hosted session of that harness briefed with this session's brief and the message to continue from. It first shows what it would send and through which channel (the step's dry run), then starts on confirmation. The new session records what it was briefed from; it is never labelled a resume and creates no lineage link by itself.
- **Brief** shows this session's brief in the form that takes it over (`brief of a session: takeover of …`), with **For** to name the session that will continue (`--for SESSION`) and **Copy as prompt**. Copy as prompt copies the brief's text (`brief --to clipboard` on the CLI): in the browser the view reads the brief and copies its text. A brief the operator asks for records no delivery.

**Context bundles.** A context bundle is a page from the `bundle` template ([pages.md](pages.md#pages-elsewhere), [agent-context.md](agent-context.md#brief)): its slots are what the recipient should read, its title is the purpose, and its manifest will be the brief of the page. **Add to page or context bundle** and `+` place targets on it (`save page:NAME`), and **New context bundle** makes one from the marked rows (`save page:NAME --template bundle`). While a context bundle page is open, the inspector's **Context bundle** panel is its composer: the slots in order, `+` and drag to add, `Alt-↑`/`Alt-↓` to reorder (`save page:NAME --after SLOT`), a field that writes a note and its slot, the manifest preview (`page:NAME brief`, with every included reference, what is included in full, what can be expanded, and what was left out and why), its size in tokens, and the recipient: **For** a session (`brief --for SESSION`), **Copy as prompt** (the brief's text), or **Send** to a session (`send TEXT --about page:NAME`).

**Alternates.** When the session has alternates ([annotations.md](annotations.md#alternates)), the header shows `≈ en` and an alternate select (`--alternate KEY|none`); the enabled-alternates setting chooses the default, and every rendered alternate carries a visible mark. **Side by side** (`--beside`) aligns original and alternate message by message through the alternate's parts. Notes on an alternate are the translated notes, each linking its original.

**Related sessions.** An inspector panel lists sessions ranked by `related:REF`; while that product is unavailable (no measured quality figure, or model calls off), the panel shows `unavailable: <reason>`.

Lines: `polylogue claude-code:7f3a2c10 read --view dialogue --show tools:full`, `polylogue message:01JB7Q2M save page:pinned`, `polylogue message:01JB7Q2M read --around 5`, `polylogue claude-code:7f3a2c10 read --view context --diff compaction`, `polylogue claude-code:7f3a2c10 brief --for self`, `polylogue claude-code:7f3a2c10 resume --in codex --at message:01JB7Q2M`, `polylogue message:01JB7Q2M note 'decided: chrono, not time' --as decision`.

### Live-session control panel

Shown under the transcript's end in the reader of a live session and inline in each Running row. The acts and their per-harness channels are [session-control.md](session-control.md)'s; this is their web form.
- **Composer** (`i`): a text field with **Send** (`send TEXT`), an **About** target (`--about REF`) and the channel that will carry the text (the hosted session's connection, or its next hook event). While the session waits on a question, the composer becomes **Answer** (`answer 'TEXT'`). For an ended session, Send resumes it headlessly with the text, and the composer says that this starts a harness process.
- **Pending permission:** the request (tool, input in full) with **Allow** and **Deny** (`answer allow`, `answer deny` with an optional reason), and **Always allow** where the harness has one (`--standing`).
- **Held web-chat turn:** the turn's text with **Allow**, which releases it, and **Deny**, which cancels it.
- **Interrupt** (`interrupt`): stops the current turn of a session Polylogue hosts.
- **Read live** (`read --follow`): appends what the session does as it happens.
- **Resume** (ended or stale sessions), **Fork** (`resume --fork`) and **Resume in another harness**, as in the reader.

Each control shows its availability per harness, with the reason when disabled ("Codex: no approval channel from outside the terminal", "hooks not installed", "not hosted by Polylogue"). Every act is recorded with its author (`operator`, `via: web`), appears in the session's flow as a delivery or control event, and cannot be undone, which the control says. Each control sends the same step as its CLI and MCP form.

Lines: `polylogue codex:019d0f2a send 'rebase on master first'`, `polylogue codex:019d0f2a answer deny --reason 'not on main'`, `polylogue codex:019d0f2a interrupt`, `polylogue codex:019d0f2a read --follow`.

### Session report `/s/SESSION/report`

Header `Session report · computed from stored facts`; title; ID line; **Open transcript**, **Share an excerpt**. Cards: **Cost** (`$2.85` · `+ $0.16 in 1 subagent`), **Turns** (`3` · `3 prompts · 18 messages`), **Tool calls** (`13` · `1 error, fixed later`), **Files touched** (`3` · `all edits known`). **Timeline:** a time axis, turn bars labelled by their prompt, a subagent band, tool-call marks by outcome with labels on errors (`cargo test · exit 101 · 3m 43s`), claim marks with their state, a legend; drag to zoom. A **Tool calls** table (time, tool ×N, target, outcome, duration; error rows tinted). The rail holds **Files touched** (path, edits, certainty), **Agent notes, checked** (claim with its check badge, the check, target, author, `read why it said so`), **Lineage and notes**, and compactions and operator interventions when present. "Fixed later" is derived (a failing call followed by a success of the same command), never taken from text. Every mark and row opens the reader at its message.

Lines: `polylogue claude-code:7f3a2c10 read --view overview`, `polylogue claude-code:7f3a2c10 read --view changes`, `polylogue 'tool_calls where session:claude-code:7f3a2c10'`, `polylogue 'annotations where kind:claim about:session:claude-code:7f3a2c10'`.

### Share an excerpt `/s/SESSION/share`

A message list with a checkbox per message and note. **Before saving** lists what is included (messages, notes, their check states). The text is written as stored, with nothing flagged, masked or redacted; paths and addresses stay. **Neutral names**, on by default here, labels the human `user` instead of `you` (`--neutral-names`, [reading.md](reading.md#neutral-names)). **Save as one HTML file** is `read --to FILE` offered as a download: the view asks the read route for the selected references with `format=html` and the browser saves the reply; the confirmation names the file and counts. The file is self-contained: inline CSS, no scripts, no archive path. The same excerpt from the command line:

```console
$ polylogue 'message:01JB7Q2M OR message:01JB7Q3K' read --format html --neutral-names --to excerpt.html
```

Sharing ends at the local file; carrying an excerpt into a web chat is a `send` to that web-chat session, held for the operator's approval ([session-control.md](session-control.md#send)).

### Document, message and note pages

- `/d/DOCUMENT`: title, purpose, authorship, text, the stored inputs it was read from; the `transcript` and `raw` views (`dialogue` does not fit a document, [reading.md](reading.md)); paging; the inspector with its **Backlinks** panel.
- `/m/MESSAGE` redirects to the reader at that message.
- `/a/REFERENCE`: the annotation revision (kind, author, `via`, time, body as text, target links, relations, check state for claims), with the stored record under a disclosure; **revision history** with diffs (`annotations where root:X withdrawn:*`; today a link to `annotations where root:X`); a **conflict** view when two revisions are current ([annotations.md](annotations.md#current-revisions)), resolved by writing one revision with `edit`; withdrawn state; the **Backlinks** panel (the pages that place or include the note, the notes and pages that link to it, citations of it; `links where target:annotation:X`, [page-text.md](#backlinks)); **+ page**, which places the note on the active page as an inclusion; judgments on this revision with their authors; actions **Edit** (`edit`), **Withdraw** (`withdraw`), **Judge** (`judge accept|reject|defer`). Edited and withdrawn revisions stay readable.

Lines: `polylogue annotation:01JB7Q2M read`, `polylogue annotation:01JB7Q2M edit 'honours Retry-After'`, `polylogue annotation:01JB7Q2M@2 judge accept`.

### Pages on the web

The web UI is where reading and citing happen together: a page is built while reading sessions, and edited in place as Markdown. The routes are `/pages` (the page list) and `/page/NAME` (one page). The model is [pages.md](pages.md), the text and its relations [page-text.md](page-text.md); this page gives their web form. The frame, keys and live behaviour shared by every view are [web.md](web.md).

Every action on a page is a line: the view posts it, shows the committed records and the undo line from the reply, and the footer shows the CLI line and the MCP call of what is on screen:

```text
polylogue page:flaky-ci read
polylogue_read {"arguments": {"selection": "page:flaky-ci", "steps": [{"verb": "read"}]}}
```

### The page list

**`/pages`** is the listing of the unit `pages` (`polylogue pages`): title with `page:NAME`, template, subject, slots, members, open items, grounding counts (citations, sources changed, need citations, proposals), last change (`finding from codex:019d0f2a · 14:02`) and whether it is watched, grouped by name prefix and tag. Filters are conditions of the listing: `pages where shows:REF` finds the pages that place a row, `pages where linked_from:0` the pages nothing links to, `pages where "zone change"` the pages whose title or text holds the words ([pages.md](pages.md#finding-pages)). Built-in pages (`home`, `index`, `pinned`, `cost`) and templates (names under `template/`) are listed apart, each marked built-in until revised. **New page** asks for a title, a name and a template and writes the page record (`polylogue page:flaky-ci note 'Why is CI flaky on Fridays?' --as page --template investigation`), with **Parameters** for a parametric template (`--param repo=morrow`), **Subject** (`--about REF`), **Scope** (`--scope repo:morrow`) and **Brief** (`--brief full`).

### The page view

**`/page/NAME`** is the page's `read`; its query string carries the `read` step's argument names (`/page/flaky-ci?view=contents`, `/page/flaky-ci?at=48390`, `/page/flaky-ci?view=changes&from=seen`).

```
┌ Polylogue  Home  Running(2·1)  Search  Notes  Pages  Review  Saved  Cost  Status  [query…]   Collecting to page:flaky-ci › Evidence ✕ ┐
├─ contents ──────────┬─ investigation · page:flaky-ci · by operator · changed 2h ago ──────────────┬─ margin ─────────────────────┬─ inspector ───────┤
│ Goal             ·  │ Why is CI flaky on Fridays?                                                │                              │ Backlinks         │
│ Evidence         3  │ linear · board · table · contents · history      since seen ✕              │                              │  placed on 1 page │
│ Findings       ● 2  │ 14 citations · 1 source changed · 2 need citations · 6 proposals ▸         │                              │  linked from 3    │
│ Open questions   1  │ EVIDENCE                                                             + ⋮   │                              │ Decision          │
│ Decision            │ ┊ > Found a bug: "next friday" evaluated on a Friday returns the same day… │                              │  none yet         │
│                     │ ┊ — model · codex:…0005 · Oct 05 16:25 ✓                                   │                              │  record decision  │
│ Open items          │ ┊ ┌ live · tool_calls where command~"cargo test" outcome:error … · 3 ─┐    │                              │ Members           │
│  ? zone change      │ ┊ └──────────────────────────────────────────────────────────────────┘    │                              │  @reviewer ended  │
│                     │ FINDINGS                                                                   │                              │ History           │
│ pages/morrow        │ ╎ finding · codex:…0006 · proposed            accept  reject  edit         │ ¹ "uses >= where it should   │  r: 14 changes    │
│  architecture       │ ╎ weekday_offset() compared with >= where it should use >; strict mode¹    │   use >" — model, codex:…0005│  compare…         │
│  flaky-ci           │ ┃ The parser has no clock of its own; every relative date goes through     │   16:25 ✓                    │                   │
│                     │ ┃ weekday_offset().                       — from page:morrow/architecture  │ ◆ challenges · @parser:      │                   │
│                     │                                                                            │   strict mode breaks one test│                   │
├─────────────────────┴────────────────────────────────────────────────────────────────────────────┴──────────────────────────────┴───────────────────┤
│ polylogue page:flaky-ci read          polylogue_read {"arguments":{"selection":"page:flaky-ci","steps":[{"verb":"read"}]}}      position 48390     │
└──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┘
```

- **Header:** template, `page:NAME`, created by and when, the subject above the sections (a question, a decision, a repository, a session or a file, linked); the counts line (`14 citations · 1 source changed · 2 need citations · 6 proposals ▸`, each a link to the rows it counts); the switcher **linear · board · table** with the **contents** view and the **history** panel beside it; **Checkpoint**, **Permanent link**, **Watch**, **Brief**, **Working copy**, **Collect here** and the copy menu. The page's own `layout` is the default; the switcher changes the presentation only, and **Make this the page's layout** writes it (`note TITLE --as page --layout board`).
- **Reading column**, 75 to 90 characters wide: headings in tree order, each with **+** to add to that section; an empty section renders as one line `empty — add`. Slots render from the archive at read time in their forms ([pages.md](pages.md#forms)), each with its mode (`current`, or a pin glyph and `fixed at r3`) and its state. Text slots read as prose with superscript citation markers; an excerpt is a quotation with its source line and check mark; embeds are framed (a card, a table with `live · N rows` or `stored rows, not run again` and **Run again**, **Keep**, **Compare with now**, a chart, a code view of file lines with **History** and **Current**); included text has a tinted margin bar and its origin on hover; a red link reads `page:not-yet · waiting`. `url:` targets show their written title and are never fetched; `sinex:<kind>/<id>` targets resolve through Sinex in primary mode and show `unavailable` otherwise.
- **Margin**, at 1,440 px and wider: citations as sidenotes beside their markers, each with its quote, source line and state; and discussion (annotations about a slot's note that are not placed on the page: challenges, caveats, questions, replies) as sidenotes with author badges ([pages.md](pages.md#discussion)). Narrower, footnotes gather at each section's end and discussion opens from a count.
- **Left rail**: the contents with counts per section and the open items, then the pages sharing the name prefix.
- **Inspector**: **Backlinks** (what places, links, cites or includes this page, exact rows first, then rows inside, [page-text.md](#backlinks)); the **decision box** (`no decision yet` with **Record decision**, which writes a `decision` about the subject placed in the Decision section: `polylogue annotation:01JA9X2B note 'strict weekday mode' --as decision --page flaky-ci --section Decision`); **Members**, each alias with its resolved session, live state, role and last activity on the page (`@reviewer → codex:019d0f2a · working · reviewer · last on this page 09:50`), with **Add member** ([pages.md](pages.md#members)); **Page details** (template, subject, scope, brief, parameters); **History**.
- **References** everywhere open nested hover popups from the shared reference reader, with an icon per kind of target; a hover never runs a model or changes anything. Clicking a citation opens the reader at the highlighted span.
- **Open items** each show "unresolved since" and link to their item ([pages.md](#open-items-and-the-decision-box)). **Staleness and circle markers** are dim marks in place (`written before 2 findings on this page`, `returned to the position of revision 1`).
- **Send composer:** a member or session, the text, and the section where the reply belongs (`polylogue @reviewer send 'fold the findings into the overview' --page flaky-ci --section Overview`); delivery is [session-control.md](session-control.md#send)'s, and the reply is placed in that section ([pages.md](#reply-placement)).
- **Live.** A page view streams its slots and shown annotations; query cells, figures and text update in place, and fixed slots never change. Agents' markers aimed at the page appear under their section as they are written, authored by the message's author. Updates never move the reader: a change above the viewport shows `N changes · show`. Unsent text in an editor survives live updates.

The **Backlinks** panel is also on the session reader and on document, message and note pages ([session reading](#session-reading)), as `links where target:REF` for the object shown.

### Citing while reading

A tab can have an **active page**: set by **Collect here** on a page or from the palette, shown in the header as `Collecting to page:flaky-ci › Evidence ✕`, and held as view state in the tab, which is all the browser holds ([web.md](#what-the-browser-holds)). In every reader and listing, `+` (and **+ page** on hover) places the focused thing in the active page's current section:

| Focused | Placed |
|---|---|
| a message header | the message, as an excerpt |
| a text selection | a span excerpt; the selection toolbar has **+ page** beside highlight, note, claim and send |
| a tool call line | its card; with part of its output selected, a span of the output |
| a result row | the row; a row of a live query first keeps the rows, then places `result:<id>#<row>` |
| a session row | its card |
| a search hit | the span of its snippet |

`Shift-+` asks first: the page (recent first, and **New page from this** with a template), the section, the form, and **cite in a paragraph…**, which appends a footnote citing the focused thing to a chosen paragraph instead of placing a slot. Each act shows its line with undo: `polylogue span:message:codex:01a20000-0005:msg_01a20000a11#c=0-96 save page:flaky-ci --section Evidence`.

Several search hits marked with `+` and no active page offer **New page from these**: a template, a question, and the marked hits placed in its Evidence section.

### Copy and paste

Copying text in the reader also puts its span reference on the clipboard, as a web UI clipboard type beside the plain text. Pasting it into a page paragraph offers **cite** (the paste becomes a quotation in the sentence with a footnote citing the span) or **plain text**. Pasting a reference or a provider URL makes a link, or a card when it is pasted alone on a line.

### Editing

- **In place.** Each text slot edits in place (`i`, or a click): the paragraph's Markdown source, with a live preview beside it, saved as one revision with `Ctrl-Enter` (`polylogue annotation:01JE4K8P edit TEXT` under the hood, [annotations.md](annotations.md#edit)). The source is exactly the text people and agents edit in files ([page-working-copy.md](page-working-copy.md)).
- **A stale base** shows the current text beside yours with **apply on top**, which rebases your change onto the current revision for you to save.
- **New paragraphs.** `Enter` on an empty line after a slot starts a new text slot there; the composer at a section's end does the same, with a kind select (note, finding, question, decision, …): `polylogue page:flaky-ci note 'weekday arithmetic used >= instead of >' --as finding --section Findings`. **Add section** writes a heading (`note 'Risks' --as heading`).
- **Pickers.** `[[` opens the page and reference picker and inserts a link; `[^` opens the citation picker (the page's excerpts, what this tab collected, the current selection, or a search) and inserts the footnote with its quote; `/` inserts a heading, excerpt, query cell, embed or inclusion.
- **Included text** says `this text is also on page:morrow/architecture (2 pages)` before saving; a fixed inclusion offers **switch to current** or **edit the source** instead of an editor ([page-text.md](#inclusions)).
- **Working copy.** **Working copy** offers `read --to flaky-ci.md` as a download, and **Import** takes the edited file back as `import`: the reply's refused, removed and ignored parts are listed with their reasons, and the rest commit ([page-working-copy.md](page-working-copy.md#check-in)).

### Moving and layouts

- **Linear:** drag handles on slots, or `m` then the arrow keys and `Enter`, write one slot move (`polylogue page:flaky-ci#7q2m save page:flaky-ci --section Findings --after page:flaky-ci#4hq1`). **Remove** withdraws the slot (`withdraw`), and what it showed stays.
- **Board:** the same slots as cards placed by their `x`, `y`, `w` and `h`, headings as frames; dragging a card, or moving it with the arrow keys, writes one revision of that slot. The board exports and imports JSON Canvas files.
- **Table:** one row per slot with kind, target, form, mode, target state, author, grounding and last change, for moves and withdrawals in bulk.
- **Contents:** exactly `read --view contents`, each line a link.

### Proposals

Proposed text ([pages.md](pages.md#authorship-and-proposals)) has a dashed rule, its author badge, and **accept**, **reject** and **edit**; a tracked change shows the proposed revision as a word diff over the accepted text with the same buttons. Rejected text folds to `rejected by operator · show`. The header's `6 proposals ▸` walks them in order with the judge keys of the shared key table, each key writing `judge accept`, `judge reject` or `judge defer` on the shown revision.

### History

The history panel lists the page's change positions (each position where a slot or a shown annotation changed, with author and time). The scrubber renders the page as it stood at any of them (`read --at POSITION`); an approximate time across machines is labelled approximate. Choosing two positions shows the page diff between them (`read --view changes --from POSITION --until POSITION`): slot moves, additions, withdrawals, word diffs and sources that changed. **Since I last looked** is `--from seen`. **Permanent link** writes a checkpoint (`polylogue page:flaky-ci save`), an explicit act and never a side effect of opening a URL, and copies the URL of its `result:<id>`. **Watch** writes `polylogue page:flaky-ci save --watch`. Reading a page here moves the reader's seen mark only when the web reports that the items were on screen.

### Keys of the page view

Keys follow the shared key table ([web.md](web.md#keys)). The page view adds:

| Key | Does |
|---|---|
| `+` | place the focused thing on the active page; `Shift-+` asks for page, section, form, or a paragraph to cite in |
| `i` | edit the focused text slot |
| `m` | move the focused slot (arrows, then `Enter`) |
| `[`, `]` | previous and next section |
| `v` then a letter | layout or view: `t` linear, `b` board, `a` table, `n` contents, `h` history, the letters of the shared table |
| `Ctrl-Enter` | save the open editor as one revision |

Lines: `polylogue pages`, `polylogue page:flaky-ci read --view changes --from seen`, `polylogue page:flaky-ci read --at 2026-11-10`, `polylogue 'messages where "flaky" repo:morrow since:7d' save page:flaky-ci --section Evidence --fixed`, `polylogue page:flaky-ci#7q2m withdraw`, `polylogue import flaky-ci.md`.
