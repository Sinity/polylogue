# Web views

These views use the [web UI frame](web.md#frame). Session and document reading is described in [Web reader](#session-reading); the page model the Pages views draw is [pages.md](pages.md). Every view is a line or a command, and its footer shows that CLI line and the MCP call that reproduce it ([web.md](web.md#frame)); the HTTP routes behind the views are in [web.md](web.md#routes).

## Views

This build serves `/`, `/search`, `/cost`, `/day/DATE`, `/rows` and the readers `/s/SESSION`, `/d/DOCUMENT`, `/m/MESSAGE` and `/a/ANNOTATION`. The other routes in this table are planned and not served yet; they are marked so.

| View | Route | Line or command |
|---|---|---|
| [Home](#home-) | `/` | the sections of bare `polylogue`: `polylogue waiting`, `polylogue running`, `polylogue recent`; `polylogue status` |
| [Running, Waiting](#running-and-waiting-running-waiting) | `/running`, `/waiting` (planned) | `polylogue running`, `polylogue waiting`; `read --follow`; `answer`, `interrupt`, `send` |
| [Search](#search-searchq) | `/search?q=QUERY` | the listing `polylogue 'QUERY'` with `polylogue 'QUERY \| measure facets'` for the rail; `save` |
| [Session reader](#session-reader-ssession) | `/s/SESSION` | `polylogue SESSION read` with every view and show/hide word; `note`, `tag`, `edit`, `withdraw`, `send`, `resume` (with `--in`), `brief` |
| [Notes, claims, triage](#notes-claims-and-triage-notes-claims-triage) | `/notes`, `/claims`, `/triage` (planned) | `polylogue annotations`, `polylogue 'annotations where kind:claim'`, `polylogue triage` |
| [Review and compare](#review-and-compare-review-compare) | `/review`, `/compare` (both planned) | `polylogue review`; `judge`; `polylogue result:01JD7Q4M read --view compare --blind` on a saved result; `read --view compare --align prompt\|lineage\|time\|file` |
| [Rubric runs](#rubric-runs-judge) | `/judge` (planned) | `\| sample`, `\| measure agreement`, forecasts' calibration, rubric runs ([judging.md](judging.md)) |
| [Pages](#pages) | `/pages`, `/page/NAME` (planned) | `polylogue pages`; `polylogue page:NAME read` with its views and `--at`; `save page:NAME`, `note --section`, `edit`, `judge`, `withdraw`, `import` of a working copy; `polylogue 'links where target:REF'` for backlinks |
| [Project story](#project-story) | `/page/NAME` (planned) | a page from the `project-story` template |
| [Workspaces](web.md#workspaces) | `/w/MODE`, `/page/NAME` (planned) | a page from the `workspace` template |
| [Timeline, days, firehose](#timeline-days-firehose) | `/timeline` (planned), `/day/DATE`, `/firehose` (planned) | time conditions and `\| group by day(at)`; `polylogue recent read --follow` |
| [Cost](#cost) | `/cost` | `\| measure usage`, `responses`, `quota`, `outlook`, `daily`; the built-in page `page:cost` |
| [Analysis](#analysis-analysisq) | `/analysis?q=QUERY` (planned) | any `\| measure` or `\| agg` query |
| [Pastes, attachments, topics](#pastes-attachments-topics) | `/pastes`, `/attachments`, `/topic?q=QUERY` (planned) | `polylogue pastes`, `polylogue attachments`, `polylogue 'QUERY' read` |
| [Status, Settings](#status-and-settings-status-settings) | `/status`, `/settings` (planned) | `polylogue status`; `polylogue set` (listing and writing) |
| [Saved and kept](#saved-and-kept-saved-rresult) | `/saved`, `/r/RESULT` (planned) | `polylogue saved`; `polylogue result:01JD7Q4M read`; "run again" is `query:<hash>` |

### Home `/`

The sections of bare `polylogue` ([terminal.md](terminal.md#the-start-screen)), as a view, from the same status snapshot. Both render the built-in page `page:home` ([pages.md](pages.md#templates-and-built-in-pages)), so revising that page changes the terminal's start screen and this view together:
1. **The status line:** health, session count, how up to date, the quota windows (`claude 5h 61 % (resets 16:40) · codex week 34 %`). Its words and state are the status reply's `headline` ([operations.md](operations.md#what-it-shows)), the one the terminal's start screen shows, and the sections below it read the same reply's `running`, `quota`, `missing` and `notices`. The query field above it is focused on load.
2. **Waiting on you** (the rows of `waiting`), when not empty: one row per waiting session with what it waits for and the [live-session controls](#live-session-control-panel); a permission request shows **Allow** and **Deny** directly.
3. **Running** (the rows of `running`): state word and since, what it is doing, repository.
4. **Recent** (the rows of `recent`): logical sessions ([sessions.md](sessions.md#logical-sessions)), each expandable into its physical sessions; columns last active · session · title · links (`fork of …`, `continues …`, `1 subagent`, `⑂ 1 abandoned branch`) · messages · cost (own cost, with `+ $X sub` muted beside it; the header names the money kind) · notes and tags · the provider URL when known. A browser has no working directory, so where the terminal shows recent sessions *here*, the web shows all recent ones with a repository filter.
5. **Next:** the actions bare `polylogue` offers as `next:` (answer the first waiting session, read the first running one live, this week's sessions), as buttons.

Below the sections, **Pages changed since you looked** and **Open items** (`page:home`'s remaining sections, [page-templates.md](page-templates.md#built-in-pages-and-templates)) show when they have rows; then cards **Last 14 days** (prompts, tool calls, errors), **Known cost** (with its money kind and the unknown count) and **Notices** (the rows of `notices`, only when there is one); **Recent notes** (time · kind · text · author · target); **Sources** (source · location · inputs · sessions · last new; unrecognised record types and parse problems). On wide screens the inspector lists saved queries.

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

Planned, not built: this whole section. `/review` and `/compare` are not web routes yet, and neither the `compare` view, `--blind` nor judging rows by label exists; judging is accept or reject of one annotation from the command line or a tool ([judging.md](judging.md)).

**`/review`** shows the rows of the built-in saved query `review`: annotations by agents and programs that the operator has not judged, newest first ([judging.md](judging.md#verdicts-on-annotations)). Each row is a card: kind, text, author and `via`, target with its last messages, relations, check state. **Accept** and **Reject** (`a`, `r`; Defer planned), each with an optional reason, judge the exact revision shown. A selector chooses whose judgments count (`judged_by:`, by default the operator). Marked cards are judged in one step, as `polylogue review pick judge accept` does on the command line. A judgment is never a gate, and the queue may stay long.

**`/compare`** reads two or more rows with the `compare` view ([reading.md](reading.md#compare-and-blind)): headers per side (title, origin, relation such as `fork @ msg 42`, counts); paired rows aligned by the chosen rule, with a gutter naming the row type (`same`, `shared paste`, `divergent`, `shared file`, `decision`) and tool outcomes per side; a **metadata diff** above (model, harness, duration, tool calls, errors, cost, outcome); a footer with the alignment rule and counts. The alignment switcher **by prompt · by lineage · by time · by shared file** is `--align prompt|lineage|time|file` ([reading.md](reading.md#compare-and-blind)): by prompt (the default) pairs matching prompts; by lineage pairs a fork and its parent from the branch point; by time interleaves by wall-clock time; by shared file puts edits to the same file side by side. Shared message identity and the recorded branch point are exact; any other pairing is labelled as the alignment rule, never "same message". A missing side stays visible (`missing on right`). For more than two rows, a metadata table with one column per row, compared on matched tasks with denominators. **Prefer** on a dimension records a comparison (`judge REF --on DIMENSION`); **Tie**, **Incomparable**, **Abstain** and **Insufficient evidence** record the other verdicts ([judging.md](judging.md)). **Add both to page** places the sides on a page (`save page:NAME`), and **Fix paired messages on a page** places the paired messages with `--fixed`.

**Compare blind** first saves the rows (`save` with no name, giving a saved result), then reads the saved result with `--view compare --blind`: the sides are labelled `A`, `B` with identifying fields removed and tool names shown by family, and the view shows the seed. **Prefer A** and **Prefer B** on a dimension send `judge A --on DIMENSION --seed N` on the saved result; the daemon maps the label back. Once the comparison is recorded, **Reveal** reads the same saved result without `--blind`. Blind reading of anything but a saved result is not offered.

Lines: `polylogue review`, `polylogue annotation:01JB7Q2M@2 judge accept`, `polylogue 'session:codex:019d0f2a OR session:claude-code:7f3a2c10' read --view compare --align file`, `polylogue 'session:codex:019d0f2a OR session:claude-code:7f3a2c10' save`, `polylogue result:01JD7Q4M read --view compare --blind`, `polylogue result:01JD7Q4M judge A --on correctness --seed 7`.

### Rubric runs `/judge`

This view shows how an agent applied a rubric to a saved result. Its rows are annotations. See [Rubrics and rubric runs](judging.md#rubrics-and-rubric-runs).

- **Rubric runs:** each run with its rubric and exact revision, author, population (`result:<id>`), coverage (rows with a value or an abstention against the saved rows), abstentions with their reasons, and refused values; **Withdraw the rubric run** withdraws its whole set in one step.
- **Sample to judge:** **Draw a sample** keeps a seeded, reproducible sample of the rubric run's values (`polylogue 'annotations where rubric_run:outcomes-r2 | sample 20 seed 7' save`), and the view prints the seed so the same sample can be drawn again. The sample is then judged one card at a time: the card shows the value, its target with its last messages, and the rubric's field and allowed values, with the annotator's identity hidden until the verdict; **Accept** and **Reject** (`a`, `r`; Defer planned) judge the exact revision shown, as on [Review](#review-and-compare-review-compare). Pairs of rows from a sample go to [Compare blind](#review-and-compare-review-compare).
- **Agreement:** the rubric run against the operator's judgments (`| measure agreement`), with its denominator and the excluded, incompatible and conflicting counts; a selector chooses whose judgments it is measured against (`judged_by:`). A rubric run with no judged sample shows `not measured`, never a figure.
- **Rankings:** over comparisons on one dimension, `| measure ranking` gives win rates and a fitted order, each rank with its number of comparisons; the uncertain pairs are listed as **Compare these** buttons, each the ready `judge` line.
- **Forecasts' calibration:** forecasts grouped by stated probability against how often they came true, counting only forecasts written before their event resolved, with the count beside every bucket ([judging.md](judging.md#forecasts)).
- **Run the rubric again:** after the rubric is revised, the same saved result is offered for a new run, with the line that starts an agent on it; the new run's values derive from the new revision, and agreement is shown per revision side by side.

Lines: `polylogue 'annotations where rubric_run:outcomes-r2 | sample 20 seed 7' save`, `polylogue 'annotations where rubric_run:outcomes-r2 | measure agreement'`, `polylogue 'annotations where kind:comparison on:correctness | measure ranking'`, `polylogue annotation:01JB7Q2M judge accept`.

### Pages

The routes are `/pages` (the page list) and `/page/NAME` (one page). The model is [pages.md](pages.md); the page view, citing while reading, editing, moving, proposals and history are [pages on the web](#pages-on-the-web).

**`/pages`** is the page list: the unit `pages` with its grounding counts, grouped by name prefix and tag, with **New page** ([pages on the web](#the-page-list)).

**`/page/NAME`** is the page's `read`; its query string carries the `read` step's argument names (`/page/flaky-ci?view=contents`, `/page/flaky-ci?at=48390`, `/page/flaky-ci?view=changes&from=seen`). It shows the page in its layout with citations as sidenotes, the Backlinks panel, the decision box, members and history ([pages on the web](#the-page-view)); `+` in every other view places what is focused on the tab's active page ([pages on the web](#citing-while-reading)).

Lines: `polylogue pages`, `polylogue page:flaky-ci read --view changes --from seen`, `polylogue page:flaky-ci read --at 2026-11-10`, `polylogue 'messages where "flaky" repo:morrow since:7d' save page:flaky-ci --section Evidence --fixed`, `polylogue annotation:01JC7Q2M withdraw`, `polylogue import flaky-ci.md`.

### Project story

A page from the `project-story` template, bound to a repository (`polylogue page:morrow/story note 'Morrow story' --as page --template project-story --param repo=morrow`) and read at `/page/morrow/story`. Its slots are live queries over `$repo`, so it shows stored facts and checked notes; any prose on it is written by people or agents and cited, never generated by Polylogue: the repository's identity (its root commit); **Sessions per logical week** (week, Claude Code, Codex, web chats, models, cost), with delegated work beside it and never mixed in; **What happened** per session (date, link, title, cost, a finding with its check state, decisions, commits); **Outcomes** from sampled judging passes with the sampling stated, an unsampled pass labelled unsampled. Commits and pull requests come from captured git data, or from Sinex in primary mode. The `feature-story` template renders the same way over a feature, and the `week` and `day` templates over a week or a day, with an **Account** section of cited prose an agent writes from the live sections ([pages.md](pages.md#templates-and-built-in-pages)).

Lines: `polylogue page:morrow/story read`, `polylogue page:morrow/story save`.

### Timeline, days, firehose

- **`/timeline`:** a year **calendar heatmap** (sessions, prompts, cost or tool errors per logical day, with an accessible table equivalent); below it a **scrubbable time axis** with rows per repository or harness, sessions as bars, tool errors as marks and notes as `◆`; drag selects a window, the wheel zooms hour ↔ day ↔ week; the table below lists the window's sessions and events. Timeline, table and measures share three bindings: the time window (the line's `since:` and `until:`), the focused item (opened at its neighbourhood with `--around`, never by loading every earlier message), and the file at a moment. The header names the zone and the logical day start ([installing.md](installing.md#configuration)).
- **`/day/DATE`:** the logical day's activity by time (each with its time source), notes and decisions, cost and usage, previous and next, **This day in other years** (a `month_day` condition), **Undated records**. In primary mode a wake-to-wake view of the day, read from Sinex, appears beside it.
- **File at a moment:** a file's state graded by what is recorded: known (after a successful edit), possible (after a failed one), unknown; never by re-running commands. It comes from the `changes` view's data.
- **`/firehose`:** the timeline reading new rows live with no window end, over AI-session records (messages, tool calls, notes, deliveries) at full detail. The cross-source firehose is Sinex's, a query read live over its confirmed stream; in primary mode `/firehose` links to it.

Lines: `polylogue 'messages where since:365d | group by day(at) | count'`; for `/day/2026-10-08`, `polylogue 'sessions where since:2026-10-08 until:2026-10-08'`, `polylogue 'sessions where since:2026-10-08 until:2026-10-08 | measure usage'`, `polylogue 'messages where since:2026-10-01 until:2026-10-31 active:* | group by day(at) | count'` and `polylogue 'sessions where month_day:10-08'`; `polylogue 'messages where at:unknown'`, `polylogue recent read --follow`.

### Cost

`/cost`, the built-in page `page:cost` ([pages.md](pages.md#templates-and-built-in-pages)) rendered in the web UI; revising that page changes this view.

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

## Session reading

Session, document and note views use the [web UI frame](web.md#frame) and the shared [reading pipeline](reading.md). Each is the `read` verb on its selection: the route passes the `read` step's argument names in its query string, and the footer shows the CLI line and the MCP call that give the same reading ([web.md](web.md#routes)).


### Session reader `/s/SESSION`

The most important surface. Message rendering, views and show/hide are [reading.md](reading.md)'s; this section gives their web forms.

**Header.** Title (a derived title dimmed with its structural label); a mono line `claude-code:7f3a2c10-0002 · Oct 02 10:00–11:15 (1h 15m) · /home/op/morrow · branch main`; a line `claude-fable-5-1 · 18 messages · 3 prompts · 13 tool calls (1 error) · $2.85 (+ $0.16 in 1 subagent) · tag project:morrow`; a live chip when live; the **provider link** (`open in chatgpt.com`) when the origin records the session's URL. These come from the `figures` of the `read` reply's header ([transcripts.md](transcripts.md#message-headers)), the same ones the terminal's header shows. Actions: **Star** `s` (`tag star`), **Pin** `P` (`save page:pinned`), **Add to page** `+` (`save page:NAME`, onto the tab's [active page](#citing-while-reading)), **Note** `a` (`note`), **Tag** `t` (`tag`), **Brief** (`brief`), **Copy as prompt**, **Resume** (`resume`), **Fork** (`resume --fork`, planned, not built), **Resume in another harness** (`resume --in`), **Copy CLI line**, **Copy MCP call**. The view switcher lists the views of [reading.md](reading.md#views) that read the page's target (transcript · dialogue · overview · context · tree · changes · live · raw for a session; transcript and raw for a document; trace for a message), plus the flow panel, the report and share; a target with one view shows no switcher. The show/hide bar has one toggle per word of the closed table ([reading.md](reading.md#show-and-hide)): tools, thinking, harness, inherited, branches, spawns, annotations, turns, context; a toggle cycles a word's levels (`tools:line`, `tools:full`) where it has them. An alternate select appears when alternates exist ([reading.md](reading.md#alternates)).

**Rails.** The inspector, with the **Backlinks** panel (the pages that place the session or something in it, the notes and pages that link to it, citations of it or inside it, rolled up as `2 citations inside this session`; `links where target:REF`, [page-text.md](page-text.md#backlinks)), and a left rail, shown by `m` or automatically above 200 messages, with the **outline** (the session's `turns` listing, one entry per human prompt, paged) and a **minimap** beside the scrollbar built from time buckets, authors and errors; click to jump. The outline shows no guessed phases.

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

**Views on the web.** *overview* is a definition list (when, where, model, tools with errors, cost, how it ended, files, failing checks, notes); *context* shows what the model had at a selected message (parents → boundaries → tail), and its **What changed** control reads with `--diff` against an earlier message or a compaction; *tree* is the tree of the session's continuations, subagents and forks with own and tree cost; *changes* lists files edited (graded known, possible, unknown), commands with outcomes, commits and pull requests; *live* is this session's Running row with follow and controls; *raw* is the stored input records, inert; *trace* shows where a selected message, span, block, tool call or file line came from ([reading.md](reading.md#trace)), each step a link. The **flow panel** renders the `delegations` and `deliveries` units as the work tree of [Running](web-views.md#running-and-waiting-running-waiting), and the **report** composes overview, changes, the session's tool calls and its claims; neither is a view, because both are compositions of query units.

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
- **Fork** (`resume --fork`, planned, not built) will open the harness's own fork of the session, a new session sharing its history up to now that the archive links to it as a `fork`; like Resume, the reader shows the command with **Copy** and **Open in terminal**, and works on running and ended sessions. A harness with no fork of its own disables it with the reason and offers **Resume in another harness**. Where the harness allows a running session to be opened in a second client, **Resume anyway** (`resume --anyway`, planned, not built) will be offered beside live reading.
- **Resume in another harness** (`resume --in HARNESS`, from a message with `--at MESSAGE`; **Directory** sets `--cwd`; **Stop the source** sets `--stop-source`) starts a new hosted session of that harness briefed with this session's brief and the message to continue from. It first shows what it would send and through which channel (the step's dry run), then starts on confirmation. The new session records what it was briefed from; it is never labelled a resume and creates no lineage link by itself.
- **Brief** shows this session's brief in the form that takes it over (`brief of a session: takeover of …`), with **For** to name the session that will continue (`--for SESSION`) and **Copy as prompt**. Copy as prompt copies the brief's text (`brief --to clipboard` on the CLI is planned, not built): in the browser the view reads the brief and copies its text. A brief the operator asks for records no delivery.

**Context bundles.** A context bundle is a page from the `bundle` template ([pages.md](pages.md#pages-elsewhere), [agent-context.md](agent-context.md#brief)): its slots are what the recipient should read, its title is the purpose, and its manifest will be the brief of the page (a brief of a page is planned, not built). **Add to page or context bundle** and `+` place targets on it (`save page:NAME`), and **New context bundle** makes one from the marked rows (`save page:NAME --template bundle`). While a context bundle page is open, the inspector's **Context bundle** panel is its composer: the slots in order, `+` and drag to add, `Alt-↑`/`Alt-↓` to reorder (`save page:NAME --after SLOT`), a field that writes a note and its slot, the manifest preview (`page:NAME brief`, with every included reference, what is included in full, what can be expanded, and what was left out and why), its size in tokens, and the recipient: **For** a session (`brief --for SESSION`), **Copy as prompt** (the brief's text), or **Send** to a session (`send TEXT --about page:NAME`).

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
- **Resume** (ended or stale sessions), **Fork** (`resume --fork`, planned, not built) and **Resume in another harness**, as in the reader.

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
- `/a/REFERENCE`: the annotation revision (kind, author, `via`, time, body as text, target links, relations, check state for claims), with the stored record under a disclosure; **revision history** with diffs (`annotations where root:X withdrawn:*`; today a link to `annotations where root:X`); a **conflict** view when two revisions are current ([annotations.md](annotations.md#current-revisions)), resolved by writing one revision with `edit`; withdrawn state; the **Backlinks** panel (the pages that place or include the note, the notes and pages that link to it, citations of it; `links where target:annotation:X`, [page-text.md](page-text.md#backlinks)); **+ page**, which places the note on the active page as an inclusion; judgments on this revision with their authors; actions **Edit** (`edit`), **Withdraw** (`withdraw`), **Judge** (`judge accept|reject|defer`). Edited and withdrawn revisions stay readable.

Lines: `polylogue annotation:01JB7Q2M read`, `polylogue annotation:01JB7Q2M edit 'honours Retry-After'`, `polylogue annotation:01JB7Q2M@2 judge accept`.

## Pages on the web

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
- **Inspector**: **Backlinks** (what places, links, cites or includes this page, exact rows first, then rows inside, [page-text.md](page-text.md#backlinks)); the **decision box** (`no decision yet` with **Record decision**, which writes a `decision` about the subject placed in the Decision section: `polylogue annotation:01JA9X2B note 'strict weekday mode' --as decision --page flaky-ci --section Decision`); **Members**, each alias with its resolved session, live state, role and last activity on the page (`@reviewer → codex:019d0f2a · working · reviewer · last on this page 09:50`), with **Add member** ([pages.md](pages.md#members)); **Page details** (template, subject, scope, brief, parameters); **History**.
- **References** everywhere open nested hover popups from the shared reference reader, with an icon per kind of target; a hover never runs a model or changes anything. Clicking a citation opens the reader at the highlighted span.
- **Open items** each show "unresolved since" and link to their item ([pages.md](pages.md#open-items-and-the-decision-box)). **Staleness and circle markers** are dim marks in place (`written before 2 findings on this page`, `returned to the position of revision 1`).
- **Send composer:** a member or session, the text, and the section where the reply belongs (`polylogue @reviewer send 'fold the findings into the overview' --page flaky-ci --section Overview`); delivery is [session-control.md](session-control.md#send)'s, and the reply is placed in that section ([pages.md](pages.md#reply-placement)).
- **Live.** A page view streams its slots and shown annotations; query cells, figures and text update in place, and fixed slots never change. Agents' markers aimed at the page appear under their section as they are written, authored by the message's author. Updates never move the reader: a change above the viewport shows `N changes · show`. Unsent text in an editor survives live updates.

The **Backlinks** panel is also on the session reader and on document, message and note pages ([session reading](#session-reading)), as `links where target:REF` for the object shown.

### Citing while reading

A tab can have an **active page**: set by **Collect here** on a page or from the palette, shown in the header as `Collecting to page:flaky-ci › Evidence ✕`, and held as view state in the tab, which is all the browser holds ([web.md](web.md#what-the-browser-holds)). In every reader and listing, `+` (and **+ page** on hover) places the focused thing in the active page's current section:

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
- **Included text** says `this text is also on page:morrow/architecture (2 pages)` before saving; a fixed inclusion offers **switch to current** or **edit the source** instead of an editor ([page-text.md](page-text.md#inclusions)).
- **Working copy.** **Working copy** offers `read --to flaky-ci.md` as a download, and **Import** takes the edited file back as `import`: the reply's refused, removed and ignored parts are listed with their reasons, and the rest commit ([page-working-copy.md](page-working-copy.md#check-in)).

### Moving and layouts

- **Linear:** drag handles on slots, or `m` then the arrow keys and `Enter`, write one slot move (`polylogue page:flaky-ci#7q2m save page:flaky-ci --section Findings --after page:flaky-ci#4hq1`). **Remove** withdraws the slot (`withdraw`), and what it showed stays.
- **Board:** the same slots as cards placed by their `x`, `y`, `w` and `h`, headings as frames; dragging a card, or moving it with the arrow keys, writes one revision of that slot. The board exports and imports JSON Canvas files.
- **Table:** one row per slot with kind, target, form, mode, target state, author, grounding and last change, for moves and withdrawals in bulk.
- **Contents:** exactly `read --view contents` (planned, not built), each line a link.

### Proposals

Proposed text ([pages.md](pages.md#authorship-and-proposals)) has a dashed rule, its author badge, and **accept**, **reject** and **edit**; a tracked change shows the proposed revision as a word diff over the accepted text with the same buttons. Rejected text folds to `rejected by operator · show`. The header's `6 proposals ▸` walks them in order with the judge keys of the shared key table, each key writing `judge accept`, `judge reject` or `judge defer` (planned, not built) on the shown revision.

### History

The history panel lists the page's change positions (each position where a slot or a shown annotation changed, with author and time). The scrubber renders the page as it stood at any of them (`read --at POSITION`); an approximate time across machines is labelled approximate. Choosing two positions shows the page diff between them (`read --view changes --from POSITION --until POSITION`): slot moves, additions, withdrawals, word diffs and sources that changed. **Since I last looked** is `--from seen`. **Permanent link** writes a checkpoint (`polylogue page:flaky-ci save`), an explicit act and never a side effect of opening a URL, and copies the URL of its `result:<id>`. **Watch** writes `polylogue page:flaky-ci save --watch`. Reading a page here moves the reader's seen mark only when the web reports that the items were on screen.

### Keys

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
