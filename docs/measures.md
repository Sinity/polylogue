# Derived data and measures

Put `| measure NAME` at the end of a query. For example, run `polylogue 'sessions since:30d | measure usage'` for recorded usage in a recent selection. Run `polylogue help transforms` to see available measures. Quote an option containing commas as one value, as in `sessions | measure "contrast:origin,words"`.

Choose [cost and usage](#cost-and-usage) for tokens and pricing, [time](#time) for elapsed work or [tool behaviour](#tool-behaviour) for command outcomes. A figure includes its unit and the coverage of the underlying records. An API-equivalent price estimates what the recorded work would cost at list prices. It cannot tell you what a subscription charged.

See [session structure](#session-structure) for how related sessions count, [query transforms](query.md#related-rows-and-transforms) for grouping and [judging](judging.md) for comparisons. [Proposed measures](unbuilt.md#measures) are described separately.

## Principles

- **The outlook leads for a subscription user.** The current window, its burn and when it runs out come first in status, the overview, the cost page and `| measure outlook`. API-equivalent money follows, labelled as a comparison.
- **Unknown is never zero.** Every sum states its known part and how many items it could not count, in the items' own unit. A partial value is a lower bound ("at least"); a missing time is never placed.
- **One definition per figure, one function per rule.** One cost function prices a response; every other cost is a sum of its results. Surfaces never recompute.
- **Denominators and grain are part of the reply.** Every rate names its denominator, every count names its unit, and figures from different definitions are labelled not comparable.
- **Computed, not interpreted.** Counts, sums, durations, joins and statistics over recorded structure are in scope. Labels inferred from prose (work kind, phases, success, abandonment) are not, because they would claim what the records do not show.
- **No umbrella category.** Users see fields, units, measures and reports. The code's name for a stored or computed product is *derivation*, and the current generated reference page is `polylogue help derived`.
- **Measurement is the query language plus named computations.** Anything a pipeline can express is a pipeline. A measure exists only for what pipelines cannot express: windows, forecasts, survival, level changes, call sequences, ranking.
- **Every number reaches every surface the same way,** through the operation table; `--explain` prints the pipeline behind a report.
- **Precise accounting with existing libraries.** Use established libraries for token counting and cost tracking.
- **Reports are general.** No report is specific to one person's own tools or setup.

## Rules

### Validity

Each product has one validity kind, which decides the evidence it needs before it ships. A declaration names the first two; the [catalog](#catalog) also marks products that are read by patterns or stand for a judgment.

| Kind | What it is | Evidence required before it ships |
|---|---|---|
| **exact** | a count, sum, join or ordering over recorded fields; its name states its definition | properties checked by property tests, and hand-checked values on Morrow |
| **parameterized** | exact once a declared constant is fixed | as exact, plus the constant printed wherever the value is shown |
| **extracted** | read from tool output or command text by declared per-tool patterns | a declared product states its precision, with the sample and date; the products the catalog alone lists have no figure yet |
| **judged** | a label, segment or ranking standing for something the records do not state | no agreement figure is recorded |

### Grain and storage

Analyses are computed when their data arrives, and at read only when that cannot be done accurately.

- **Stored grains are row and session only.** A stored product is a column on a parsed row (`message`, `tool_call`, `event`), or a session column or session-keyed table.
- **Session-grain values are stored as their data arrives** when a query filters, sorts or groups on them across the archive, or when they are costly per read (graph walks, interval unions).
- **Grouped figures are computed at read** from stored session rows: logical session, day, week, repository, project. Grouping stored rows is exact, so a late import, a re-parse or a newly arrived link changes them with nothing stale to invalidate. A grouped figure measured too slow at read may be stored as well, keyed by session (for example by session and UTC quarter hour), so it changes with its session; nothing is keyed by day, repository or root.
- **Read-time products** are those that depend on the clock (live state, windows, forecasts, "quiet for 6 hours"), on a setting (logical day, plan) or on an arbitrary selection (aggregates, comparisons, rankings), and per-turn or per-pair computations no archive-wide query sorts on.
- **Stored products read only parsed rows,** never annotations, settings or the clock, so a note or a setting change never makes a stored product stale.
- **Storing a product does not make it citable.** Citation is served by [saved results](#citation-and-figures). Whether a product that is neither stored nor a field is best served as a named query is decided per product.

**Two storage forms:**

1. **Row columns,** computed with their row when it is composed, by the same function the derivation uses.
2. **Session columns and session-keyed tables:**

   ```sql
   CREATE TABLE <product> (
     session_pk INTEGER NOT NULL REFERENCES session(pk) ON DELETE CASCADE,
     <natural key columns>,
     <typed value columns>,                 -- NULL means unknown, never 0
     <sum>_unknown INTEGER NOT NULL DEFAULT 0,
     PRIMARY KEY (session_pk, <natural key columns>)
   ) STRICT, WITHOUT ROWID;
   ```

   Typed columns for every value a query filters, sorts or groups on; JSON only for display detail; no per-row copies of constants or versions.

### Session summaries

Derived data is kept current through one path, with no separate pass and no refresh or recompute command.

- **Each value has one owner.** The writer stores a normalized command with its row. A message cost is never stored: every reading prices the stored usage, model and time under its catalog ([the price catalog](#the-price-catalog)). At the end of the transaction it resolves repeated messages and active paths and publishes [transcript lines](transcripts.md#transcript-lines) for the affected sessions. A worker computes delayed figures such as session counts, spans and titles. A change must update an aggregate exactly or invalidate it in the same commit. Computing from the affected rows is the reference for equality, including ordering, missing values and source evidence.
- **Marks.** The code that composes a session's rows marks the session pending in the same transaction, with the earliest place in the session's row order that its changes reached, before or after them. When an append repeats a session’s facts, the source commit advances. If the merged facts are unchanged, that statement alone does not mark the session. Changes to its messages, events and links still mark it independently. A summary whose version moved marks every session. When that transaction commits, the daemon logs the old and new rule versions, the population already or newly pending, and the elapsed time to schedule the work. The worker finds sessions to compute through the marks, never by scanning sessions. A mark is ordinary pending work: a crash leaves marks behind and the next start works through them.
- **Cross-session causes** mark the sessions they reach in their own transaction: a link change marks the logical-session root of the child's subtree. When a result enters or leaves the active path or its duplicate mark changes, every session with a call paired to that result is marked from its earliest such call, including copies in other sessions. A statement about a directory marks no session: it is composed into `checkout` in the transaction that stores it, and readers join sessions to those rows.
- **Links.** The `links` stamp covers session page URLs, issue mentions, commits and pull requests. A rule change reads page events and paired outputs from the start without running the ordered summaries. An edit replaces evidence from the first affected key, including that key. A corrected result reaches back to its call. The earliest call in session order wins, with block position breaking ties within a message. Failed commands can mention issues but cannot establish a commit or pull request. The summary writer checks the same snapshot token before publishing the links and their stamp together.
- **Ordered summaries.** A session summary whose value depends on the rows in order is an ordered summary over the session's messages and events in row order (a row's place, then messages before events, then its ID). One ordered read serves every ordered summary: the worker starts from their state stored after the nearest row before the earliest change, reads the rows after it and stores a state at every 512th row within 4,096 rows of the last saved state, at 512 times each power of two before that window, and after the last row if its state fits in 64 KiB. Before row 512, when no periodic checkpoint exists, the limit applies to the compressed bytes. Later the uncompressed state must also fit. A fold serializes only checkpoints the store can use. An append of k rows reads k rows when the last state is available, and a change before the end starts from the nearest earlier state. The worker also keeps in memory, per session, the state after the last row of its latest published run and the state before that run's first row holding a call no result names yet: an end state too large to store is resumed from all the same, and a result that answers the last call of the run before reads again only the rows since that call, whatever the session's length. It also keeps states before trailing inactive messages and before unplaced events. If the last active call has an inactive result, the first of these states precedes the call. The worker stores this checkpoint on disk too when it fits in 64 KiB. A state in memory is used as a stored one is, only when the snapshot sees its publication and it lies before the earliest change. These states live only in the index writer's memory. Computing over the rows after a state gives what computing over every row from the start gives; an ordered summary that cannot continue from its state (a message timed before what its state already settled) retries from the latest earlier checkpoint whose settled prefix ends no later than that clock. The retry leaves its suffix unsettled until the end. Only when no compatible checkpoint remains does it need the first row. A run reads the session's rows a page at a time. Once a tool result is known and placed, a long duration alone does not pin the intervening messages. At an existing wait boundary, timing keeps just the unfinished parts of those calls in their original order. Each call counts once. The order and boundary preserve the division of remainder milliseconds among simultaneous calls. Unplaced results and clocks that reach back can still prevent settlement. The worker compresses checkpoints before sending them to the writer, and checks the 64 KiB end-state limit before compression. A publication that leaves the ordered rows unchanged (for example, updating ancestry alone) advances the publication number while keeping the matching in-memory end for the next append.
- **Shell commands.** Timing, check detection and directory attribution share a command's first parse while reading one message. Link extraction parses a successful command only when its output contains a candidate commit or pull request. Timing names the outer stages of a pipeline. The other readers can inspect the commands inside runners. Script directory attribution still stops before heredoc data. A timing checkpoint keeps the key and classifications and releases the arguments.
- **Timing replay.** A completion arriving today can change an earlier call. Once a recorded clock, coarse timestamp or script makes whole timing replay necessary, the ordered fold stops settling its separate estimate. It keeps evidence of whether the session has messages of its own. A late start then changes the replay without forcing the other summaries back to an earlier checkpoint. Removing the trigger resumes from before it. The worker applies the current timing events in session order, resolving their message links against the same snapshot. When the previous publication matches, the worker keeps item clock locations through its chosen checkpoint and replaces every clock after it with the ones the ordered reader just saw. It resolves task completions against current messages even on an append. A late event can rewind across unchanged clocks. For a session with its own messages, the worker can keep the published timing if the old and new messages and clocks all precede the change. A missing membership list cannot rule out a withdrawal. Replay keeps immutable clock bytes in pages of 256 under the same end-state budget. A different content range replaces the suffix even in the middle of a page. If a fold loses a race with capture, the next attempt under the same summary commit can still use the clock inputs before the pending change. It cannot use the rejected outputs. It can skip complete pages it already compared with that publication when the failed attempt wrote no interval rows or links. Each page digest covers every final field, including links resolved by later calls. The first changed page and any partial page go through the stored row comparison. A different commit requires fresh discovery. The worker keeps up to 16 MiB of unchanged message clocks and call classifications for replay. The first item clock requires a fresh read of turn IDs. When replay selects all counted calls, it groups them by their original tool names and outcomes for the session counts. An unnamed tool stays unnamed even if its command suggests a name.
- **Timing storage.** Event IDs, message clocks and event bytes share the worker’s end-state budget. An event’s bytes are reusable at the same ordinal only when the physical index, immutable content group, offset and length all match. On an orderly stop the writer can leave compressed timing inputs beside the selected index. The next writer consumes them once, before catch-up. It checks the file checksum, index instance, commit and ordered rules, then requires a matching summary commit with no pending edits for each session. The fold still cuts the inputs at the first change and rechecks completion links. The last message order and process boundary from that publication let a strict append extend the stored totals. A change tied with the last message forces a replay. Checksums of complete published interval pages let the writer skip reading matching rows. It compares the remaining rows with the index from the first differing page. The file contains no summary answers. Missing or invalid inputs fall back to reading the index.
- **Scheduling.** Background work starts when a live input completes or two seconds after its first pending change. For capture and catch-up, two seconds of quiet coalesce changes to a session. The worker takes the newest sessions first, by the activity time of the newest chain whose change marked each. An import's reply can request a session immediately. A separate worker handles small requests. Larger requests go to the background worker between batches. A request joins any computation in progress and checks its result after the writer commits. A caller can also wait for all summaries.
- **Repeated changes at the end.** When a fold resumes just before an unplaced event, an open call or an inactive branch, the worker keeps that starting state for the next update. A result can then reach back to its call even when the call was the first row read on the last pass.
- **Timing on append.** A session with messages of its own can keep its published intervals when the worker resumes at the exact end of that publication and reads only events other than `item_time` and `task_complete`. An earlier checkpoint cannot rule out a withdrawn clock. Without messages of its own, the session takes its endpoints from events, so even an ordinary append can change its duration.
- **Call counts and triage.** When every change follows the last published message and that message boundary still matches, the worker keeps the tool breakdown and failure streaks. It still updates the compaction count from events. For a strict message append, the worker combines the published tool groups with calls in the new messages. An open call can change triage immediately. The worker recounts failure streaks when a new command fails or a success could resolve a previous failure. A late result marks the original call’s message. For changes near the end, triage and token counts can reuse the messages strictly before the change. If a newer edit overtakes the worker, it can reuse those counts on retry only while the same summary is current and the earliest pending change still follows the saved messages. It keeps the longest streak, unresolved failures by normalized command and whether an unfinished call remains in that prefix. An earlier change or an oversized set of failures uses the full query.
- **Publication.** The worker reads a committed snapshot. A change of a row rule that alters command normalization publishes those values before the fold. Otherwise the worker publishes lineage and rule versions with the fold. For a full timing replay, the worker compares the stored intervals and sends the writer the first differing ordinal and the remaining intervals. When the previous published summary is still in memory at the same commit, the writer updates only changed party totals and active intervals, including removals. A rejected fold cannot supply that baseline. Without it, the writer replaces both sets from the new result without reading them back. On a resumed fold it also checks whether any recorded process opened or closed after the checkpoint. If none did, the writer applies new process events without scanning past processes again. The writer checks that the rows, pending mark and preceding summary commit still match before using either result. The worker keeps the final message order with the published end state in memory. When the token rule is current and the first change lies strictly after that message order, an event can keep the published token groups. Appended responses join those groups by the same pricing keys. Replacing or withdrawing an earlier message, including a change to its duplicate mark, requires the full grouping. A session that changed keeps its mark. A rejected fold can keep checkpoints only before the next change and before any evidence the retry must write or withdraw, including issue links.

  Within an index, starting a session's summary charges for messages, events, blocks, calls and decoded payload size before either phase can materialize its outputs. The foreground worker reserves one eighth of the summary allowance. The background worker uses the remaining share, including folds it runs on parse workers that would otherwise be idle. A lone session reserves the whole share. When several sessions are due, a session also runs alone once its messages, calls and events together exceed 16,384 rows or their minimum charge exceeds half the share. This avoids rereading its payloads to estimate their size. The published summary also bounds the last process change. A replay starting at or after that bound leaves earlier process rows alone, including when a late result reopens a call. Smaller sessions can share the worker budget after their payload sizes are included. Small requests can still use their reserved share. These charges estimate memory. The largest accepted session can still exceed the allowance by itself, and individual row sizes and per-session state vary. Pending marks and the earliest changed row are the correctness record throughout. The two-second rule changes when a summary is computed.
- **Grouping messages.** `messages | group by role | count` counts messages on the active path, excluding duplicate copies. A missing model has its own group, distinct from an empty name. The ordered summary keeps counts for each role and model together. The query checks visibility at read time. Time windows exclude undated messages, which the summary counts separately. For a current summary, Polylogue checks the full range of possible times, including the end of a coarse timestamp. It skips a session outside the window before reading its groups and uses the dated counts when the window covers that range. Partial overlap and pending summaries require individual rows. A selection that includes duplicates or inactive branches uses the individual rows throughout.
- **Reads of pending sessions:** an aggregate that reads session summaries counts pending sessions as `pending` and never shows their old values as current. For a session with a published transcript, rule changes run just the affected calculations. Ancestry marks can update the family without reading the transcript again. The worker checks for row edits even when the dirty position lies after every row. A row edit or missing transcript state takes the ordinary path. Tool grouping alone charges by call count and applies the same ownership and action checks. The writer checks the session token before publishing the results and stamps together. Counts over whole sessions apply the session filters and visibility once. A session with pending figures contributes its actual rows. Grouping by outcome checks the open call ID against the session’s calls. Only a matching unknown call without a result can become pending and require reading individual calls from an otherwise current session. Counts filtered by tool or MCP server can use the groups within a time window when current message times prove every call qualifies. For `since`, this proof must include result messages, even those outside the active path. Uncertain sessions contribute individual calls. Other call conditions use the ordinary selection unless they simply select errors. A pending session records the earliest affected message separately from the joint message and event walk. Hooks alone leave token, tool, triage, role, model, prompt title and work summaries current. Changes to duplicates, active branches or paired results reach their messages, even across sessions. A rejected fold may advance the joint checkpoint but only successful publication clears the message mark. Each result still needs its own current rule. Transcript reads use the lines committed with the rows, even while figures are pending. See [transcript lines](transcripts.md#transcript-lines).
- **Rule versions.** Counts, input facts, timing, values, title, live events and work each have a publication stamp. A rule change reads only the inputs of the affected calculations and discards obsolete joint checkpoints. A row edit still uses one ordered walk for all seven. A concurrent edit rejects the publication. Repeated ancestry marks leave unrelated results usable.
- **Checkpoint storage.** Only the rules determine whether an answer is current. The worker reads one compressed format from the index. Missing or undecodable hints can make it read more of the changed session. They never make an unchanged session pending. When a new representation could silently misinterpret old bytes, use a numbered step for the summary group to translate or discard affected hints before use. If the meaning of a calculation changes, move its rule version too.
- **Comparison and time.** Only a selection containing exactly one distinct session may compute a pending fold at read time. A page of one session from a larger selection keeps its pending values unknown. The row and the whole-selection summary use the same rule, separately for counts and timing. Comparison reports `cost_nusd` as integer nano-USD. A known zero and an unknown value differ.

- **Re-parse:** a chain whose parse is replaced or removed changes the rows of its sessions, which marks them pending like any other change.
- Ongoing cost is per changed session, never per archive.

### The declaration

Every stored summary declares its name, version and kind beside its code, and every product's construct is declared in `polylogue_model::derived`, from which `polylogue help derived` is generated:

```rust
struct Summary {
    name: &'static str,
    version: Version,                  // Rules(n) | Ordered: the digest of the ordered rules
    kind: Kind,                        // Row (replay a changed row rule)
                                       //   | Lineage (explicit ancestry)
                                       //   | Ordered (one entry for every OrderedSummary)
                                       //   | Messages (from message and call rows)
                                       //   | Suffix (from the first affected message or event)
                                       //   | AfterOrdered (from records and ordered summaries)
}
trait OrderedSummary {                 // a session summary over the session's rows in order
    type State: Serialize + DeserializeOwned + Default;
    const NAME: &'static str;
    const VERSION: i64;
    fn step(state: &mut Self::State, row: &SessionRow, cx: &Context, out: &mut Output) -> Result<ResumeCheck>;
    fn end(state: &Self::State, cx: &Context, out: &mut Output) -> Result<()>;
}
struct Construct {
    represents: &'static str,          // what it measures and why someone wants it
    reads: &'static [&'static str],
    unit: &'static str,
    denominator: Option<&'static str>,
    unknown: &'static str,             // how unknown and partial inputs count
    parameters: &'static [Parameter],  // printed wherever the value is shown
    validity: Validity,                // Exact | Parameterized
    tests: &'static [&'static str],     // where it is tested
    figures: &'static [&'static str],   // recorded figures
}
```

- Read-time fields, units, measures and aggregates carry the same `Construct` in their registries.
- The current derived-data reference (`polylogue help derived`) is rendered from the declarations and registries; a test fails when a stored table has no declaration or a declaration has no entry.
- A registration test refuses a declaration without a named test.
- `help fields [UNIT]` and `help --all` serve the catalog to people and agents through the CLI and MCP `help`. Each field's help is its `represents` sentence; its unknown word is its `unknown` rule. A field names its construct, and the first field computed by a construct carries its declaration (`construct_declaration`) without the test and figure references, which belong to `polylogue help derived`.

### Citation and figures

- A saved result records the query hash, resolved bounds, rows and the version of every derivation it read. Two saved results compared with `| diff` name which of these differ ([studies.md](studies.md#comparing-results)).
- A **figure** is a saved `| measure` or `| agg` query with a declared denominator query ([saved-queries.md](saved-queries.md#figures)).
- Every figure a measure or report returns names its definition (measure or pipeline text), population, unit, and its unknown, partial, pending and untimed counts.

### The default unit

[Logical sessions](sessions.md#logical-sessions) are the default unit for listings, counts and reports. A report's `sessions` column counts logical sessions, with a `physical` column beside it; per-session products are stored per physical session and grouped by root at read; `--physical` counts physical sessions. Money and tokens sum over every physical session once, whatever the grouping.

## Catalog

Store: **row** (a column on a parsed row), **session** (stored at session grain), **read** (computed at read). Compositions (every form of the brief, and the `overview`, `context` and `tree` views) are not products: they compose these at read and are stored only as deliveries.

| Product | Fields or unit | Store | Validity |
|---|---|---|---|
| Shown version of repeated turns | `duplicate_of`, `duplicate_reason` | row | extracted |
| Active path | `on_active_path` | row | exact |
| Session columns from records | kind, title, directories, branch, harness version, start | session | exact |
| Display title | `title` when none is recorded | session | exact |
| Working directories and repository | `session_directory`, `checkout`, `session_place`; `repo:`, `project:` | session, tool call | extracted |
| Where a response worked | `work_span`; `worked_in`, `work_basis`, `started_in` | response | derived |
| Logical session | `root`, `depth`, `root_pending` | session | exact |
| Session counts | messages, words, tool calls, errors, … | session | exact |
| Prompt count | `human_prompts` | session | extracted |
| Message cost | `cost` on a response | row | exact |
| Open and triage facts | `ends_open`, `unrecovered_failures`, `failure_streak`, `outlier`; `triage_score` | session, read | exact |
| Session cost | `cost`, `cost_with_parents`, `tree_cost`, `subagent_cost`, `cost_complete` | session | exact |
| Usage over a selection | `measure usage` | read | exact |
| Responses behind usage | `measure responses` | read | exact |
| Quota readings | one row for each distinct sample | row | extracted |
| Subscription windows, burn, forecast | `measure quota` | read | parameterized |
| Billing-cycle outlook | `measure outlook` | read | parameterized |
| Daily series, baselines, level changes, rhythm | `group by day(at)`, `measure daily`, `measure rhythm` | read | parameterized |
| Context pressure | `context_tokens` | row, read | exact |
| Tool-call result time and duration | `result_at`, `duration`, `reported_duration` | row | exact |
| Session span | `session_span`: `wall_span`, `clustered_time`, `ends_with`, … | session | parameterized |
| Where the time went | `intervals`; `waiting_model`, `waiting_human`; `measure time` | session | parameterized |
| Turn fields | the `turns` unit | read | exact |
| Normalized command | `command_norm` | row | extracted |
| Outcome counts, call sequences | `measure outcomes`, `measure transitions` | read | exact |
| Reruns | failed commands, next attempts and intervening edits | read | exact |
| Failing checks | `measure failing` | read | exact |
| Survival | `measure survival`, `measure survival:turns`, `measure unanswered` | read | parameterized |
| Service interruptions | `api_error` events | row, read | extracted |
| Hook coverage | `measure hooks` | read | exact |
| Commit and pull-request links | `commit_link`, `pull_request_link`; `commit:`, `pr:` | session | extracted |
| Live state | rank, waiting state, open call, task, peers | read | exact |
| Facet counts with IDF and lift | `measure facets` | read | exact |
| Comparison | `measure contrast` | read | exact |
| Distributions and correlation | `p50`, `p90`, `histogram`, `corr` | read | exact |
| Rankings over comparisons | `measure ranking` | read | parameterized |
| Agreement of a pass | `measure agreement` | read | exact |
| Reports | queries joining the above | read | exact |
| Embeddings | vectors in the embeddings store | row | judged |

Activity sessions, presence, agency, interruption and resumption, cross-day episodes and day narratives are Sinex's higher layer ([Sinex higher-layer](https://github.com/Sinity/sinex/blob/master/docs/higher-layer.md)); Polylogue supplies sessions, task linkage and session spans as its events.

## Session structure

**Copied subagent responses.** A Claude Code parent may record only a later part of a child's response in `agent_progress`. When another chain names that record as part of the same response in the same session and the complete message contains its blocks in order as one run, the partial message points to the complete one through `duplicate_of`. Both source ranges remain available. Listings, usage and tool counts use the shown response once. A repeated command or call ID alone does not establish a copy.

**Shown version of repeated turns.** Routes without shared turn IDs (a Gemini capture through the page's data calls, a Gemini capture of the page text, and the Takeout export) hold one turn more than once; without this every count, cost and search hit for those sessions doubles. Prompts match on whitespace-normalized text occurring once in each input, in the same order, with the same roles after; a repeated prompt ("continue") stays shown from both. The message of the route that records more is shown: a data-call capture (exact times, Markdown, thinking, model and provider IDs) over the export and over page text, the export (times and line breaks) over page text; a source's own record (a live file) over either capture. An export's turn pairs only with a data-call capture's. The other message names it in `duplicate_of` with `duplicate_reason`. A route's turns pair only with turns still shown, the highest route first. No match means shown. Unit: a message mark. A session derivation; the marked message is excluded from every population. Evidence: precision and recall on 50 matched and 50 unmatched hand-checked turns.

Hermes uses the platform or tool message ID when both the state database and the snapshot give one. When a snapshot message has no such ID, its role and complete ordered text and thinking blocks must match exactly, occur once in each reading, and keep the same order across the two readings. The database message is shown and the snapshot reading is marked as its duplicate. Ambiguous repeated messages and unmatched snapshot messages stay readable.

**Active path.** The path from the provider's newest marked leaf to the root. With no valid marker the value is NULL (unknown, read as on the path). Abandoned branches were run and billed, so usage counts both paths while message counts follow the active one. Evidence: Morrow #7.

**Session columns from records.** Kind, provider title, working directories, branch, harness version and start, merged from every input's session record by order-independent rules. The result is independent of input order.

**Display title.** For a session whose records name no title: the first line of the first human prose prompt. The repository is shown beside it, never inside it. NULL when there is no human prose prompt; never written out as a recorded title.

**Working directories and repository.** A session records its directories in first-use order, and `cwd:` matches those and the ones below them. What each directory *was* comes from statements with a time: Polylogue's own lookups (this directory holds a checkout of this remote and these root commits; this one is outside any) and what a harness recorded about the checkout it ran in: the remote in a Codex or Hermes session record, the Git identity on a hook line, and the branch on a Claude Code line, which names no repository. `checkout` composes them per directory:

- statements that agree (the same remote in any form, or a shared root commit) join into one stretch, from the first to the last;
- before the first stretch and after the last, the nearest answers;
- between two that disagree nothing is known;
- a record that names a branch but no repository, as Claude Code's do, carries the repository known on one side of it as far as that record, when the other side is no repository;
- a directory found outside any checkout says so of each one above it;
- statements without a time count only while none has one, and only when they agree.

The nearest directory at or above a path that these cover gives its repository at that time. A linked worktree has its own row naming its main checkout, so its work belongs to that repository. A repository is identified by its normalised remote (host, owner and name), else by the first of its root commits; the roots are common `git-identity`'s set: every root reachable from `HEAD`, sorted, shallow-clone boundaries left out. It is called by its remote's name, else by its main checkout's directory, or for `PROJECT/repo` by the directory above. An empty repository has neither and stays unknown, as does a directory nothing states: unknown is never another repository.

**Places a session worked in.** `session_place` counts, per directory, the calls that ran there or changed a file there (`calls`) and those that only read, searched or named it (`mentions`). The directories come from a call's own working directory, `cd DIR` and `git -C DIR` in its command, the absolute paths among the command's arguments, and a file tool's path. A relative path counts only from one of these. Temporary and system directories and a harness's own session files state nothing.

- `repo:` on sessions matches every repository the session recorded as its directory or worked in; reading a file there is not enough. The one shown is that of most working calls, else of the starting directory. `repo_basis` says how that one is known: `record` when statements before and after cover some of the work there, `nearest` when only an earlier or a later one does, `unknown` without a repository.
- `project:` matches where the session worked. A place's project is its repository; without one it is the directory that directly holds main checkouts, else the starting directory, else the directory itself, whichever is deepest. `project:NAME` also matches the name of a directory at or above it, and `project:/PATH` everything below the path.
- On `tool_calls` both read the call's own directories, a mention included, else those of the response that made it.

**Where a response worked.** `worked_in` on messages gives the project a model response worked on, and `work_basis` how that is known, the first that applies:

| `work_basis` | from |
|---|---|
| `stated` | its own calls: a working directory, `cd DIR`, `git -C DIR`, a file tool's path |
| `command` | absolute paths among its commands' arguments, where its calls state nothing else |
| `same_turn` | the nearest later statement in the turn, else the nearest earlier one |
| `carried` | the last statement of an earlier turn |
| `start` | the session's first directory |
| `unknown` | nothing: also when that directory is temporary |

**Projects that are several places.** `polylogue cwd:/home/op/hall/plans/lantern tag project:lantern` states that a directory belongs to a project, and `repo:glass` in its place that a repository does. The nearest stated place at or above a directory decides: a directory inside the checkout, then the repository, then the directories above. A place stated in a main checkout holds for its linked worktrees too. Tag every place of a project, the one its files left and the one they moved to: work in each counts, whenever it was done. Without a tag the project is the repository, else the directory. A place with two project tags shares its work between them; to move it, `edit` or `withdraw` the old tag. The tags are read with the query, so stating a project changes no stored row and needs no rebuild. A stated project answers to its own name: `project:hall` no longer matches the part stated as `lantern`, while `repo:hall` still does.

A response that worked on several is shown as `api + web`: the work is shared, not divided. Grouping by `worked_in` puts each response in one group, so the groups' costs, shared and unknown included, add up to the total. `worked_in:web` matches the shared ones too. `work_span` stores directories, one row where the answer changes. The span starts at the full message key, including the ID that breaks ties at the same source position. The reader decides which project a directory belongs to. `started_in` is the other question: the project where the root session of the tree started.

A lookup is written only from a read that answered and names a remote or a root: a read that fails, runs past its deadline or names neither leaves the last written lookup in place. An unchanged one is written again once a week with the time it was last confirmed.

**Logical session.** `root` is the session reached by walking parent links of kind `continuation`, `fork`, `spawn` and `resume` to a session with no such parent; `depth` counts the steps; `reference` links never join. A pending link (the parent is absent or only a stub) leaves root and depth unknown with `root_pending` set. Multiple recorded parent identities and cycles also leave root and depth unknown, with a typed conflict or cycle issue. Alternative branch points to the same parent remain distinct links and have the same structural root and depth. Links come only from source markers ([sessions.md](sessions.md#session-links)). Stored because `group by root` and logical counts run over the whole archive. The store owns one indexed ancestry walk for derivation, the current reader and root/depth query fields. Link mutations and endpoint arrival or stub resolution mark only affected descendants in the same transaction; a read while those marks are pending computes the current value through that same walk. The root also stores its logical activity: the `last_active` of the latest session whose stored root it is, written in the transaction that changes any member's activity or stored root, for the session and its roots before and after; every other session stores its own. Logical listings order and show by it. The root is independent of link arrival order; Morrow #2 and #3 share root #2, and #5 and #6 share #5. The physically copied #4 has no recorded provider relationship and remains its own root.

**Prompt count.** `human_prompts` counts the messages a person wrote as prose. Harnesses and other agents also write user messages, and those are told apart by the markers their text carries, so the count is extracted: on 2026-12-22, 191 of 197 sampled rows (0.97) were a person's. The rest were messages another agent sent without a marker.

**Session counts.** Messages, human prompts, human commands, words, words per author, thinking messages, compactions, tool calls, errors and calls by action, over the session's own rows. Stored as session columns, because they are fields sorted and grouped across the archive. A threshold such as "substantive" messages is stated in the query (`messages where words>=3`), never stored.

**Open and triage facts.** `session_triage` stores, for each session, what its own rows say for `ends_open` and `triage_score`:

- `unanswered_prompt`: its last shown message is a person's and not a command;
- `unfinished_tool_call`: a shown call has no result;
- `unrecovered_failures`: the normalized commands whose latest decided run failed;
- `failure_streak`: the most failures of one normalized command in a row.

A run of a search command that exits with 1 found nothing and is not a decided run. A reader computes these from the rows for a session whose summary is pending. The harness's open todo is read from the session's live facts.

Two parts are joined when a query reads, because one change would otherwise rewrite many rows, or rows it does not reach:

- **Annotations** (a partial outcome, an unanswered handoff, corrections, open questions and problems, the `triaged` tag) are written to `authored.db`, apart from the index. A query finds them from the session's reference, or counts them once for all sessions, starting from the annotations.
- **`outlier`** is true when the session's cost or wall span is at least three times the median of its repository's sessions last active in the 30 days before it. The repositories are those the session worked in (the remote, or the root commit where there is none); in several, one is enough. A query computes the set of outliers once, in one pass over the sessions in time order, and prices each session's own responses once for it, as the field `cost` does. Stored, each session's change would rewrite the answer of every session in the next 30 days.

## Cost and usage

### Why a list of six sessions can measure eight

For a measure filtered only by `since:`, the session activity index supplies the time and session ID together. Earlier starts qualify only when their known period ends after the bound. The selected roots retain their IDs while the reader follows structural links, so it can include each descendant once without reopening session metadata at every step.

With the [Morrow demo](../README.md#a-tour-on-the-morrow-archive) running, compare the ordinary list with `polylogue --archive ./archive 'sessions | measure usage'` from the demo directory.

| Selection | Listed | Sessions contributing to usage |
| --- | ---: | ---: |
| `sessions` | 6 | 8 |
| `sessions where kind:main` | 7 | 8 |
| `sessions where kind:*` | 8 | 8 |

The default list groups related sessions. Usage includes all eight physical sessions. The explicit main-session selection also reaches eight because usage follows structural descendants and counts each session once. Two sessions have a parent. Adding that count to the seven listed rows would count a child twice.

For JSON, inspect `session_scope` and `sessions` together. The child, compaction and hidden counts can overlap. Morrow also has nine items with unknown response boundaries, so its response total is unknown even though the number of sessions is exact.

### Token kinds and populations

- **Five token kinds** on every response a model wrote, as reported: uncached input; cache read; cache write (with its longer-lived part when reported: Anthropic's 1-hour writes, OpenAI's 12-hour writes); output excluding reasoning; reasoning. NULL means not reported, never 0. Reasoning is priced at the output rate; the token total is all five token kinds.
- **Counted tokens where no usage is recorded.** For sessions whose source records no usage (web chats), tokens of the visible text are counted with the tokenizer library for the model's family where one is published, otherwise with the shared [token estimator](reading.md#paging-and-budgets). Counted tokens are their own state (`counted`, shown `≈`), name the tokenizer, are a lower bound of billed input (hidden system prompts and tools are not visible), are never summed with reported tokens without that label, and price only to the `estimated` money kind.
- **Populations,** one per figure, named in the result:

  | Population | Contents |
  |---|---|
  | `own` (default) | each recorded response once across the archive: the shown version only (`duplicate_of` NULL), on and off the active path, in one [copy of a cloud session](#copies-of-a-cloud-session) |
  | `with_parents` | the responses in one session's [composed transcript](transcripts.md#composed-transcripts), each once, on and off the active path. Never sum this population across sessions |
  | `tree` | a session's own responses plus those of every session below it through `spawn` links |
  | `recorded_reports` | usage a source reports without naming its response (Codex `token_count`); its own unit and denominator: validated, unconfirmed and untimed reports |

- For `with_parents`, cut at the branch point in the parent's composed order, including the copying input's order when it differs from the original. Cut before selecting responses, so a prompt or an unpriced item can end the prefix. A repeated message contributes once, at its shown revision.
- A parent issue makes the population incomplete. Strict reads and per-session usage return `incomplete_parents`. The query field `cost_with_parents` is NULL for that session, including in filters and sorts. For a complete population it gives the known priced sum, NULL if nothing is priced. The usage breakdown reports unpriced responses and unknown boundaries separately.
- Display filters from annotations (tags, `hidden`) never change a population; a measure states how many hidden sessions it includes.
- A source that cannot assign usage to responses makes the response count and response-based totals of that scope unknown; its recorded reports are still summed as a known part.
- **Codex per-response usage:** a rollout that records each response's usage (`token_usage_record`, with its response ID) is counted from those records, one report per response ID, so a response a fork inherits in its copied history is counted once, in the session that made it. From the first such record on, the rollout's running-total reports add nothing. A model the catalog does not price leaves that response's cost unknown.
- **Codex completeness by reconciliation:** `token_count` reports are validated per request (the running total grew by exactly the last counts). A session whose validated reports cover its final running total, with no unconfirmed report, has complete usage and an API-equivalent cost at grain "usage reports"; otherwise it is partial, with the gap in tokens.
- **Time bounds** select response times (`timed_by: source_record_time`), not session activity. Untimed rows are counted as `untimed` and excluded from bounded sums.
- A measure that counts messages (`usage`, `outcomes`, `failing`, `transitions`, `daily`, `rhythm`) counts only the messages inside the query's top-level `since:` and `until:`, and a selected session's figures include its whole logical session; each response still counts once.
- For a session measure bounded only by `since:` and `until:`, a short range of last activity or start times supplies candidate session keys. When both ranges are long, the query intersects their keys before reading session rows. It checks both bounds, including the precision of the last activity, before folding matching sessions into roots.
- `measure responses` lists the responses `measure usage` sums over the same selection and bounds, one row each (ID, session, time, model, tokens per token kind, API-equivalent and provider-reported cost), in time order with untimed responses last, paged like any listing; `responses:MODEL` narrows the rows to one model and `responses:unknown` to responses naming none.
- Usage counts physical sessions with a message or event in the window. The default listing folds related sessions together. Usage includes all session kinds by default. A filtered set of roots includes their structural descendants once, even if a descendant also matches directly. `child_sessions` counts included sessions with a structural parent. `compaction_sessions` counts sessions of that kind. The two counts can overlap.
- `measure usage` returns: population, `timed_by`, sessions, responses (known, and items with unknown boundaries), tokens per token kind (known, and unknown responses), money by kind and by model, unpriced models with counts and the reason ([unpriced responses](#unpriced-responses)), recorded reports, the price catalog hash and label, and untimed items.
- The model breakdown includes responses with no model name. Its groups add up to the known response totals, even when some responses lack a price. A reported charge of zero counts as a known amount. If no charge was reported, the amount stays unknown.
- A provider's own total for a child (Claude `toolUseResult.totalTokens`) is kept for comparison only and is never added. A token kind the provider does not charge is NULL, adds nothing and does not make the response partial (`n/a`).

#### Copies of a cloud session

A cloud session can be in the archive more than once: the transcript copied out of its VM, and each copy `claude --teleport` wrote ([capture.md](capture.md#live-origins)). Copied records that keep their UUIDs are one message each, stored once. A copy that gives its records other UUIDs holds other messages, and its responses are found again by the provider's name for a response (`message.id`, else `requestId`).

- **Which sessions are compared.** Main sessions connect through the pages they state (`session_url`). If A shares one page with B and B shares another with C, A and C can hold the same response even when B lacks it. A child citing its parent’s page stays separate. Equal text, titles, times or model names connect nothing.
- **Which copy counts a response.** A record marked `remoteSourced` (copied out of the cloud) gives way to one without the mark; then the earlier time, the session ID and the message ID decide. The order of arrival changes nothing.
- **What the rule covers.** Every token and cost figure: `measure usage`, `responses`, `daily` and `outlook`, the fields of sessions, turns and orders, and aggregates over messages. Each copy keeps its messages and is read whole, so a count of messages holds the rows of every copy.
- It is decided when a figure is read, and nothing of it is stored. A session that shares its page is priced from its messages rather than from `session_tokens`.

[Hosted receipts](cloud-sessions.md#usage-on-a-session-read) have their own
coverage and API equivalent on the session header. These receipts can overlap
transcript usage and are excluded from the measures above.

### The price catalog

- One catalog ships with Polylogue: the providers' list prices, maintained by hand with a source note per row, as `prices.toml`. The user may override rows in `$XDG_CONFIG_HOME/polylogue/prices.toml`; an override replaces the built-in row with the same model and effective date.
- A row has `name` (normalized model), `effective` (applies at or after), `input`, `cached_input`, `cache_write`, `cache_write_long`, `output` (USD per million tokens, held exactly as integer pico-USD per token, so `0.01875` is 18 750; a rate finer than that is refused); optional long-context rates above a prompt size; optional modes and tiers; an optional per-search price; and `source` (URL and the date it was read).
- **Model names are normalized per origin,** beside its parser (prefixes, aliases, date suffixes). The catalog matches exact names; a versionless alias (`opus`) stays unpriced, never guessed.
- **The version is the content hash** of the effective built-in table plus overrides. A human label is shown beside it, never used as the key.
- Costs are priced on read. The index stores each response's usage, model and time and the provider-reported charge, never a catalog price; one SQL function (`pl_cost`, `crates/store/src/cost.rs`) prices a response under the catalog fixed at archive open, and every cost figure (message and turn fields, session costs and inherited costs, `measure usage`, `responses`, `daily`, `outlook`, `compare` and the `v1_messages` view) sums its results. `session_tokens` holds each session's own responses summed over those one price row prices alike (model, UTC day, tier, speed and side of every price limit, `crates/store/src/summary/tokens.rs`), and the session and tree costs price those sums, exactly, rounding once at the end. A session whose summaries are pending, or an override that changes its price at another prompt size, is priced from its messages instead. A later open with different prices reports different costs with no index write. Provider-reported costs stay with the source observations.
- A late tool result can reopen the last few messages. The worker keeps command streaks and token sums through the same earlier message boundary. When that boundary advances, it folds only the messages between the two cuts, including all ties at the new cut. A changed publication or an edit at or before the cut invalidates it. If the groups exceed the SQLite parameter budget, pricing falls back to the full query.
- A query cursor or a measure page binds the catalog hash it began under; continuing it under another catalog is a stale cursor, never a total mixing two catalogs. Saved results keep the values they recorded.
- No row on or before the response time, a tier or mode without a rate, or a cache token kind with tokens but no rate leaves the cost unknown; zero tokens need no rate. Cache writes with no reported lifetime use the 5-minute rate and are counted as `assumed_cache_lifetime`.
- A malformed override file is refused with line and field; the built-in table stays in force and status shows the error. Status and usage reports list every model seen with no price, with counts and newest time.
- The unit `prices` lists the rows with their sources (`polylogue 'prices where name:claude-opus-4-1'`); `--why` on it names the row a model resolves to at a time and why; `status` shows the active hash.

### Money

- **One kind per figure,** never added across kinds:

  | Kind | Meaning |
  |---|---|
  | `api_equivalent` | list price of the recorded tokens; the default cost |
  | `provider_reported` | a total the harness or provider recorded |
  | `subscription_share` | a plan's price for a cycle spread over its responses in proportion to their API-equivalent cost |
  | `manual` | an amount the user entered (a `cost` annotation) |
  | `estimated` | computed from incomplete or counted data, with what it assumed |

- A separate type per kind makes adding across kinds a type error.
- **Integer nano-USD** in storage, every sum and every price computation: a response's cost is the tokens of each token kind times their pico-USD rates and tier multipliers in 128-bit integers, rounded once to the nano-USD. Decimal dollars in input (query literals, provider-reported amounts) convert exactly. JSON carries an amount as `{nusd, usd}`, `usd` being the exact decimal dollars; a daily series of cost counts nano-USD (`unit: nusd`). Rounding for people happens once, after summing, in text and HTML: whole cents from one cent up, three significant digits below a cent, so a known small cost never reads as `$0.00`.
- **Completeness travels with the value:** `{nusd, complete, priced, unpriced}`, one of `complete`, `partial` (a lower bound) or `unknown` (null). Query fields `cost`, `cost_complete`, `unpriced_responses`; `agg sum(cost)` reports `unknown_cost` (rows without a known cost), `partial_cost` (rows whose cost is a lower bound) and `unpriced_cost` (the responses it leaves out). A listing that shows `cost` or `tree_cost` carries `unpriced_responses` or `tree_unpriced_responses` beside it and prints a partly priced amount as `≥ $66.06 (2171 unpriced)`. `output_tokens` never includes reasoning; `reasoning_tokens` is its own field.
- A provider-reported zero is a measured zero. Each response of a multi-model session is priced under its own model. A session view shows API-equivalent and provider-reported side by side, with their difference labelled "not in transcript".

**Message cost.** One function prices a response from its token counts by kind and its model's catalog row at its time. Unknown when any billed token kind is unreported or the model is unpriced. A row column whose version is the catalog hash. Every stored message cost equals the function applied to its usage.

#### Unpriced responses

`polylogue status` lists catalog gaps for the last seven days. It groups responses by model and reason, with a count and the time of the newest example. Use `measure usage` to check a different selection.

A model may be missing from the catalog, or its first price may come after the response. A known model can also lack a multiplier for the service tier or speed, or a rate for a cache read, write or longer-lived write. If the provider omitted input or output counts, a new price alone cannot supply the cost. Such a response appears only if its model is unknown.

Status uses current token summaries to rule out sessions with no possible gap. It reads recent sessions first to find each unknown model’s newest response. For a fully selected day in a session without a provider page, the stored count suffices once the current session’s latest message start is at or before that response. Status reads individual responses to resolve partial days, possible copies across pages, uncertain prices and stale token summaries. A price override that splits a stored prompt band also uses individual responses.

**Turn cost and tokens.** Turn structure follows the active path. Turn cost and tokens use the same own-response population as session totals, including responses off the active path: rows in session order before the next turn's first message, with all earlier rows included in the first turn. A turn exposes `cost_complete` and `unpriced_responses`; a partial cost is a lower bound, and `agg sum(cost)` and `agg avg(cost)` report `partial_cost` and `unpriced_cost`.

**Session cost.** `own` (the sum of message cost over the own population), `own_unpriced`, `complete` (no unpriced response; for Codex, reconciled), `tree` (own plus every session below through `spawn` links), `tree_unpriced` and `tree_missing_children` (children a spawning call names that are not in the archive, with those calls' references). A partial value shows "at least". A child belongs to exactly one tree. Cross-session cause: a change in a session marks the tree cost of each ancestor. Fields `cost`, `cost_with_parents` (the `with_parents` population: what the session shows, inherited responses included), `tree_cost`, `subagent_cost` (tree minus own, partial if either is) and `cost_complete`; every assistant message also carries its own cost and tokens per token kind as fields. Continuations, forks and resumes are not trees: a logical session's cost is the sum of its sessions' own costs, once each. Stored so that sorting by cost and tree sums are indexed reads.

### Subscription quota

- **Quota samples.** One row per distinct sample: origin, account, limit, window length, used percent, reset time, status, plan, credits, observed time, source row. Sources: Codex `rate_limits` on `token_count` events; Claude Code refusals (`quotaLimits`, 100% only when rejected); Claude Code status-line samples (`rate_limits.five_hour` and `seven_day`) through a status-line hook tap, which is official and local and needs no credential. A sample copied into a forked session is not new (deduplicated by report ID). A relative reset without an observed time cannot be placed. Written with its source row. The status snapshot reads each limit's newest sample within the longest window after each commit, so `status --line` shows it with no read at answer time ([operations.md#status](operations.md#status)).
- **Windows** are computed at read per account and limit: *reported* (a sample gives its reset), *projected* (whole window lengths from the last reported reset, for fixed schedules), *inferred* (a limit that starts at the first response after the previous window ended, labelled `≈`). Window usage: start, end, source, usage by token kind, API-equivalent cost and active sessions; "at least" when it holds unknown usage.
- **Burn and forecast:** percent burn per hour between the first and last samples at least 5 minutes apart; the exhaustion time if before the reset, else "lasts to reset", labelled as a linear projection; token and money burn per hour; projected tokens at reset. A sample lower than the previous one restarts burn; samples whose reset precedes their observation time are ignored and counted in `stale_samples`; quota at 0% or 100% at the first sample never divides by zero.
- Each rejected sample is an event (`events where kind:rate_limit`). `| measure quota` lists past windows newest first, with usage, peak percent and whether the limit was hit.
- Untimed reports are listed as `unplaced` and affect only windows they could belong to. Accounts are separated by recorded identity, else stated as one.
- **Lead position:** status and the overview show, per subscribed account, one line per active limit: used percent or tokens, reset, burn, exhaustion or "lasts to reset", with inferred values marked.

### Plans and billing cycles

- **Plan setting** `plan.<provider>` (archive scope, shared across hosts): the plan name in the provider's terms (`pro`, `max-5x`, `max-20x`; `plus`, `pro`; a bare `max` is refused as ambiguous), an optional monthly price (else the built-in plan table, with its source), the cycle anchor day and an optional budget, dated from when it was set; a new value starts a new span. The plan table never states allowances the provider does not publish.
- A session counts against a subscription only when its records show it: a quota sample in its files, or the plan setting in force at its time; otherwise its billing is `unknown`.
- **Cycle outlook:** a calendar month from the anchor day (days 29–31 clamp to the month's end; UTC dates). Projections per unit (API-equivalent, provider-reported, each token kind), each method named: `linear` (used ÷ elapsed × total) and `trailing-7d-mean`. Each carries coverage, missing days and untimed or incomplete usage. Observations after the as-of instant are excluded, so the outlook is reproducible.
- **Observed credits:** `observed_credits_used` sums decreases between successive reported balances of the plan origin in each span, ordered by record time. Refills do not cancel earlier use. Conflicting simultaneous or invalid balances interrupt the series. Without a comparable pair the result is unknown. These are approximate subscription-wide changes visible in the selection, expressed in credits and independent of session charges in USD.
- **Subscription value:** per cycle, API-equivalent cost against the plan price, as a ratio; `subscription_share` derives from it. An optional user budget gives used and projected ratios, a breach day and overage at a user rate, labelled "your budget". A plan changed mid-cycle splits the cycle.
- Interfaces: `| measure outlook[:PLAN[:METHOD]]`, the cost report, the web cost page.

### Daily series and rhythm

- A daily series of any summable metric over the one logical day (the shared `DaySetting`, [query-language](https://github.com/Sinity/polylogue-sinex-common/blob/master/crates/query-language/README.md)): logical sessions, physical sessions, prompts, responses, tool calls, tool errors with denominator, tokens per token kind, API-equivalent cost, recorded-report tokens and cost, clustered time, or any field through `group by day(at) | agg sum:F`.
- Each day carries `complete`, `unknown_items` and `untimed_items` for that metric; untimed items go to an `unknown day` row. A session crossing midnight contributes by each item's own time.
- `baseline_7d` is computed only over 7 complete previous days. **Level changes** are found by binary segmentation with a BIC-style penalty, minimum segment 7 days, over runs of at least 14 complete days, each with means before and after, and labelled "level change", never "trend".
- **Rhythm:** a 7 × 24 grid by logical weekday and clock hour, of any countable unit.
- For daily session counts, each day needs a shown message inside the requested window. A current summary can establish the first day and, when its last timestamp is exact, the last day. Polylogue seeks a shown message on every remaining day, including partial days at either end, and checks its recorded time against the window. For a logical session, any selected part can witness the day. A physical session needs its own witness. When long parts of one logical session have the same single day left in doubt, they share one check of that day. After checking positions inside the window, Polylogue looks for messages recorded inside it but ordered outside it. Both the position and the exact message row must belong to a selected part. A busy day, many displaced positions or several unresolved days can require reading individual messages. For a narrow window it can intersect session and recorded-time keys before fetching those messages. An old message count may guide the plan, but never determines which messages count. A span alone never fills a gap. Logical sessions still count once per day across continuations.
- Calendar and this-day views read the same series. Nothing per day is stored, so a setting change re-buckets at the next read. A 23- or 25-hour day is one day. One daily path serves outlooks, `| measure daily`, the web cost and calendar pages and reports by day. A day's activity and usage are queries with a time condition (`polylogue 'sessions where since:today | measure usage'`); the same day across years uses `month_day` ([query.md](query.md#units-and-fields)). The records of a month by logical day are `polylogue 'messages where since:2026-11-01 until:2026-11-30 active:* | group by day(at) | count'` (any timed unit: `events`, `annotations`); the known cost of a selection per day is `| measure daily:api_cost`; the responses behind a selection's usage, with their tokens and cost, are `polylogue 'repo:morrow since:2026-11-09 until:2026-11-09 | measure responses'`, narrowed to one model with `responses:MODEL` or to responses naming none with `responses:unknown`; records with no representable time are `messages where at:unknown`.

### Context pressure

- **Context pressure.** `context_tokens` per response is uncached input + cache read + cache write, as reported (a row column; NULL when a token kind is unreported). Per session at read: the maximum, the series, compactions with tokens before and after (from the boundary event), and the operator prompts before each compaction. Evidence: Morrow #4 (182,000 → 14,500).

## Time

**Tool-call result time and duration.** `result_at` is the time of the message holding the call's result; `duration = result_at − call time` when both exist and the result is strictly later, else NULL with reason `same_timestamp`, `result_before_call` or `no_result`. `reported_duration` is the harness's own figure, kept apart. A background call ends at the notification naming its task. For Codex processes and script cells, a poll that reports the same handle still running leaves the original call waiting for its terminal result. Times from two clocks are never subtracted unless the source declares them one clock. Row columns, written when the writer pairs the result with its call.

**Session span.** One stored row per session:

| Column | Definition | Unknown |
|---|---|---|
| `first_at`, `last_at`, `time_source` | earliest and latest own message time (events when there are no messages), with time quality | NULL; never the import time |
| `wall_ms` | `last_at − first_at` | NULL with no timed item |
| `clustered_ms` | union of intervals between consecutive own active-path messages at most 5 minutes apart, extended across any tool call to its result | NULL with fewer than two timed messages; `unordered_gaps` counted |
| `tool_sum_ms`, `tool_union_ms` | sum and union of tool-call durations | `tool_untimed` counted |
| `first_failure_at`, `prompts_before_failure` | earliest timed tool call with outcome `error` and human prose prompts up to it | no timestamp when no failure has a known start |
| `ends_with`, `last_stop_reason` | kind of the last own item: `human_prompt`, `human_command`, `model_text`, `tool_call_open`, `tool_result`, `harness`; the last model message's recorded stop reason | `unknown` for an empty or untimed session |

A failed call with no recorded start, even on its message, leaves the first failure indeterminate. The first-failure survival curves count that session as unmeasured on both axes. It contributes no failure-free interval.

The clustered intervals themselves are stored per session (`session_active`, sorted and disjoint). `| measure time` reports `together` for each logical session of the page, over its members by stored root: `active_ms`, each moment any selected session was active counted once; `summed_ms`, the per-session sum; `overlap_ms`, their difference; and how many members are timed, untimed (fewer than two timed messages) or pending, which add nothing rather than zero. Concurrent subagents therefore never double a logical session's time. It also reports `commands`: per time key over the page's sessions, the calls timed from start to recorded result, their total and longest, and those without a result or with unusable clocks, counted apart. A compound call stays one interval under its stages' names; no stage is given a duration of its own. Briefs list the same figures for their recent sessions.

`ends_with` describes the last item and never claims success, failure or abandonment. Only times of quality `intrinsic` or `captured` ([sessions.md](sessions.md#times)) enter these clocks; others are counted apart. Fields `wall_span`, `clustered_time`, `tool_time`, `tool_time_union`, `ends_with`, `last_stop_reason`. Parameterized: the 5-minute gap is printed in field help and read headers.

**Where the time went.** The stored `session_party_time` rows allocate
each millisecond of `wall_ms` once. Concurrent tools divide each shared
segment equally, with any remaining milliseconds assigned in transcript
order. A segment ends whenever a tool or wait starts or stops. Changes
at the same instant share one boundary. A shell pipeline or compound
command gets one key for the whole
call, such as `cd && cargo test`. Other tools use the action as their key.

Outside tools a single observed wait contributes to `model` or `human`.
The latter measures the wait for input after a recorded turn end
(`end_turn` or a Codex `task_complete`). Without turn-end evidence,
`waiting_human` is unknown. Uncovered and ambiguous spans are
`unattributed`. The read header shows up to four leading parties from
`| measure time`, rendering `human` as “awaiting input”. It omits the
figures while the session span is behind.

**Turn fields** (the `turns` unit, at read): `chars` (text characters), `thinking_ms` (unknown without recorded timing), `source_errors` (including usage limits), `latency` (last prompt to first model message), `attempts` (replies under the last prompt, branches included), `burst`, tool calls, errors, tokens and cost, and `abandoned` (off the active path). Per-session latency medians are aggregates (`turns where session:X | agg p50(latency)`).

**Censoring.** A call or session with no observed end is unfinished as of its last observation; its duration is censored and shown apart, never averaged as ended.

## Tool behaviour

**Normalized command and command class.** `command_norm` is the shell command normalized for comparison across sessions. Inline function headers and calls through a defined function name or shell variable are removed, leaving the commands in the function body. A call with no command has NULL. No brief section, advisory, notice or verification state reads it, because deciding what a command means from its name is brittle.

**Submitted shell stages.** `sessions | measure shell-stages` extracts the normalized stages in recorded shell calls over the selected sessions and message times. A supported wrapper contributes the stages inside it. Each occurrence counts, including repeated commands and conditional branches. Each stage also reports its distinct call and session counts. The report gives the total recorded shell calls and how many yielded no recognized stages, including missing command text and unsupported scripts. The counts describe submitted text. A call's outcome and timing belong to the call as a whole. A stage has its own duration only when the archive has timing evidence for its execution.

**Outcome counts and call sequences.** Run `polylogue 'sessions | measure outcomes'` to count recorded calls, including wrappers. The time filter selects calls by the call’s clock. Evidence after the cutoff can still settle an earlier call.

| Count | Evidence |
| --- | --- |
| `ok` or `error` | The paired result or background process reports the outcome. |
| `passed_without_result` | No result arrived and a later model response proves the original response ended. Both response boundaries must be known. |
| `no_result` | No result arrived and the transcript leaves open whether one still can. |
| `unknown` | The outcome is unresolved for another reason, such as an unreadable result. |

Polylogue checks later responses at read time. Pairing alone writes the stored outcome and reason. The harness verdict and the process exit code answer different questions. An explicit Codex exit of zero is stored as `exit_zero` in the result block and reported as `ok` with `exit_code` 0. Success without a recorded code leaves that field null.

For a broad selection with few exceptions, Polylogue counts all selected calls and reads the non-successes in the same snapshot. For a dated selection, it seeks directly to the requested times for errors and unknowns. If the selected count equals the number of calls in that window across the archive, every call in the window is selected. Polylogue can then count errors from the index alone. It still checks individual unknowns and subtracts all selected non-successes from the total to count successes. A narrow or failure-heavy selection reads its calls directly. Use `| measure transitions` to see which call comes next and what follows a failure.

**Reruns.** `| measure reruns` pairs each failed normalized command with its next decided attempt in the same session. It shows the session directory when recorded. Consecutive failures form a chain. A pass ends it. The report cites both calls and the message, block position and path of each intervening edit. It makes no claim about what fixed a failure.

Transcript order decides even when clocks are equal or missing. Missing or reversed clocks leave elapsed time and its party breakdown unknown. The same interval rules as session time divide concurrent calls. The model charge covers responses after the failed call through the next attempt, with unpriced responses counted separately. Overlapping pairs can include the same work and must not be summed.

An optional argument supplies words to match against the normalized command and failure line of attempts that later passed. For example, `| measure reruns:tomorrow_at_noon` looks up the failing Morrow test. The report ranks by the number of distinct case-insensitive words shared with the normalized command and failure line, then by most recent failure. The query selection sets the population and time bounds.

On Morrow the independent label for this query is #2, `toolu_0206` followed by `toolu_0208`, with one edit of `src/parse.rs`. The CLI, socket and MCP returned that one pair at rank 1. Precision at 5 is 1/5 with four unfilled places. This single case checks attribution and gives no broader estimate of retrieval quality.

**Failing checks.** Per repository, the commands whose latest run failed with no later `ok` run of the same normalized command, with the failures since the last success. Exit code 1 from `grep`, `egrep`, `fgrep`, `rg`, `ag`, `which`, `test`, `[`, or `git grep` means no match: that run counts as neither success nor failure and does not resolve an earlier failure. Other nonzero exit codes remain failures, including `cargo test` exit code 101. Read by `| measure failing`.

**Survival.** Three measures give Kaplan-Meier estimates with Greenwood error over session spans: `| measure survival` (time to the first failed tool call, in minutes), `| measure survival:turns` (the same, in human prompts) and `| measure unanswered` (time to ending on an unanswered prompt: `ends_with: human_prompt` and quiet for 6 hours at reading, censored otherwise). Live sessions are censored at now; untimed sessions are unmeasured.

**Service interruptions.** Events of kind `api_error` with the provider's error kind (overload, rate-limit refusals, API errors).

**Hook coverage.** `| measure hooks` lists each harness's hook events over the selected sessions: whether Polylogue's installer declares the event, how often it was seen at all and in the last seven days, when it was last seen, and in how many of the harness's sessions. An event the installer declares is listed even when it was never seen, so a hook that stopped firing shows as a gap. Whether the event stands in the harness's settings is not read.

## Sessions, work and comparison

**Issue links.** `issue:42`, `issue:example/morrow#42` and the full GitHub issue URL select sessions whose tool output mentions the issue. The first call in transcript order supplies the evidence, even for a failed command. A mention establishes neither authorship nor completion. Recent-session briefs show the repository and number.

**Commit and pull-request links.** Candidate IDs and URLs from paired successful command output containing a `git commit` or `gh pr create` stage. Compound output may come from another stage. These are reports, with no inference about Git author, committer, human involvement or surviving contributions. See [trace](reading.md#trace) for call and object evidence. A quiet commit prints no ID and has no such link; [commits during a call](live-sessions.md#live-state) says which calls it appeared in. The links are session-keyed, behind the `commit:` and `pr:` filters. A commit several calls report keeps the earliest call in session order as its source, and a pull request's URL is its normal `https://github.com/<owner>/<repo>/pull/<number>`, so neither depends on the order the calls arrived in. Comparing against Git history can check object existence, but cannot establish who initiated a queued merge or wrote its content.

**Live state.** From the live columns the writer holds and the time of reading: rank, waiting state, open call, live task, peers. Never stored, because it depends on the clock.

A terminal measure uses the sessions left by the preceding pipeline, including any sort and window. Hidden sessions remain eligible. Transfer pages preserve the selected order and share the population used for the summary. A change to the supplying index, inputs or authored state requires starting the measurement again. Message measures count each structural descendant once even when several selected sessions reach it. Source-time bounds include the lower endpoint and exclude the upper endpoint.

**What distinguishes these sessions?**

`sessions where since:2026-06-01 | measure facets:models` compares the models in the selection with those in the default session listing. Each row gives the number of sessions with that value in each population. If a model appears in 6 of 20 selected sessions and 10 of 100 default sessions, its **lift** is 3. Its **IDF** is ln(100 / 10), about 2.30. Lift compares the two shares. IDF measures how rare the value is in the default population.

Even a narrow date filter compares against the full default population. To identify logical sessions with transcripts, the reader combines indexed transcript keys with session IDs and resolves pending ancestry from the current links.

A logical session counts once per distinct value across its parts. Two children using the same model contribute one session. A session using two models counts toward both, so shares can add up to more than 100%. A physical session selected with `physical:true` counts for itself. For several families, the reader maps each physical session to its selected and default session IDs once for that request. Each family groups its values separately before paging. A single family such as tags can look up only the sessions with matching values. Model names count on messages written by a model, including user turns authored by another model. A name on a human turn or harness notice does not count.

Repository facets use the session start time for each directory the session recorded. For work in a directory they use the first recorded call time there, falling back to the session start if no call time is known. A checkout that moves can therefore count for different sessions at different times.

Token groups include assistant responses on abandoned branches. If current groups name just one model, a single active, nonduplicate response establishes its membership. A missing model name is a distinct value in this check. Marked sessions with several models and sessions with pending token groups use their messages directly. Delegated user turns still count independently.

- `measure facets` returns `origins`, `models`, `repositories`, `tags`, `months` and `ends_with`.
- `measure facets:deep` also returns `roles`, `written_by`, `block_kinds`, `actions` and `flags`.
- Name one family after `facets:` to request just that family.

Pages follow family and value order. Each page uses counts for the full populations. An empty selection keeps the global counts, reports zero selected sessions and returns `null` for lift. If a value has no global count, both weights are `null`.

**Comparison.** `| measure contrast[:FIELDS]` renders chosen fields of two or more sessions with a "varies" mark per field; reading the sessions themselves side by side is the `compare` view ([reading.md](reading.md)).

**Distributions and correlation.** Aggregates over any numeric field: `p50(F)`, `p90(F)`, `max(F)`, `histogram(F)` (equal-width or explicit edges, with the unknown count), `corr(X, Y)` (Pearson r with pairs, missing pairs, and a reason below 2 pairs or at zero variance). Percentiles are nearest-rank, one definition. Unknowns are excluded and counted; zeros take part.

**Reports.** A report is a query: plain pipelines and measures over a selection, grouped by a key, which `--explain` prints. Keys: `origin`, `model`, `day`, `week`, `month`, `repo`, `project`, `root`, `tool`, `action`. Rows carry unknown, partial and pending counts and a `total` row computed before rounding; a two-model session counts under each model and once in the total. Counting is by item time within `since:` and `until:`.

| Report | Query |
|---|---|
| sessions, prompts, tool calls and API-equivalent cost per key | `'repo:sinex since:30d \| group by origin \| agg count(), sum(prompts), sum(tool_calls), sum(cost)'` |
| direct API spend by calendar month and model, against a monthly allowance | `'messages where origin:direct-llm-api role:assistant \| group by month(at), model \| agg sum(cost)'` |
| cost | `\| measure outlook` for the quota and plan outlook first, then `\| measure usage`: per key the five token kinds, API-equivalent and provider-reported; recorded reports apart |
| tools | `\| measure outcomes`: calls by outcome, never one rate |
| time | `\| measure time`: wall span, clustered time, tool time by command, waiting for model, waiting for human |
| windows | `\| measure quota`: window history |
| sessions side by side | `\| measure contrast` |

An empty selection gives zero counts with outcome `empty`; a failed component gives `degraded` with that component's error while the other columns stay. Any report can be saved like any query (`save NAME`, [saved-queries.md](saved-queries.md#save)); a kept report records its pipelines, scope, clock, unknowns and derivation versions, and renders to a file through `read --to` like any saved result ([reading.md](reading.md#formats-and-destinations)).

**Embeddings.** A vector per prose text or chunk, used as a ranking score, never as a filter. While model calls are on (`polylogue set embed.calls on`) the daemon embeds prose that has no vector, newest first, within each model's one-time free tokens and then the monthly limit ([search.md](search.md#spending)); turning calls on is the user's one authorization. Model calls are off by default; stored and purchased vectors are kept and used. What the measure costs is itself measured: `status` and the preview of `polylogue embed` show the tokens sent to each model against its free allowance and the month's spending against the limit, from the requests recorded in the archive. **Which model a text is sent to** follows from that count: a text of one chunk and a query go to `embed.model` while its free tokens cover the request, then to the cheapest model of the space while its free tokens do; a longer text goes to the cheapest model's free tokens first and then to `embed.model`'s; a request neither covers is sent to the cheapest model at its price, within the monthly limit. So no paid token is sent while a free one would do. An answer that was paid for is counted even when its vectors cannot be stored, and the fill then stops rather than pay for the same text again ([search.md](search.md#model-calls)). The month is the UTC calendar month by the daemon's clock, which need not be the provider's billing period, and a clock set back across a month's start counts the earlier month again. The free allowance is the one figure that is not measured: it is the provider account's state, stated by `embed.free_tokens.MODEL` or else assumed (the published amount for `voyage-4-large` and `voyage-4-lite`, zero for `voyage-4` and every other model, whose earlier use cannot be known), and `status` says which. Judged: recall at 10 on known pairs before it is relied on. Search behaviour and providers are search.md's.

## Judging

### Rankings and agreement

Both measures use current annotation revisions in the selection.

**Ranking.** `| measure ranking` reads current comparisons ([judging.md](judging.md#the-better-of-several-rows)); a selection holding several dimensions is ranked per dimension. Each comparison adds pairwise outcomes: `prefer:X` is a win for X over each other row; an order is a win for each row over every row after it; `tie` is half a win each way for every pair; `incomparable`, `abstain` and `insufficient_evidence` add none and are counted per row. A row's win rate is its wins over its pairwise outcomes, with that count. Bradley-Terry strengths are fitted by maximum likelihood with a weak prior, so a row that won every comparison still gets a finite strength; the result reports the prior variance of four on each independent, zero-centred log strength. Intervals use a conservative 95% normal approximation on log strength, retaining each row’s direct comparisons and the prior when estimating its uncertainty. Each rank shows its strength with an interval and the number of comparisons behind it; rows the comparisons do not connect are ranked in separate groups, never against each other. **Uncertain pairs** are neighbouring ranks whose intervals overlap, fewest direct comparisons first, each given as a ready `judge` line that selects the two rows with the dimension.

**Agreement.** `| measure agreement` compares answers to fields with a reference judge: the operator unless the option names another judge, in the forms `judged_by:` takes ([query.md](query.md#units-and-fields)). A value's reference item is the reference judge's current judgment of that exact revision (accept agrees, reject disagrees) or the judge's own value for the same row and field under a wording of the same meaning (equal values agree). **Excluded:** abstentions, deferrals and values with no reference item. **Incompatible:** a reference item about another revision of the value or under a wording whose meaning has changed since. **Conflicting:** two current reference items that differ. Agreement is agreeing items over compared items, overall and per field, with the compared count as its denominator and the three other counts beside it.

### Interval evidence and overlap

`intervals` lists calls and adjacent message gaps in transcript order.
Within a session, message ID and block position identify a call. A gap
names the preceding message and its successor. Recorded item times take
precedence over inferred message pairs. A completion followed by a human
prompt measures time awaiting input. It says nothing about operator effort.
An unpaired call is censored. Absent, reversed and coincident clocks stay
visible without contributing a completed duration.

`sessions | measure time:hour` and `time:day` add a window for the selected
page. Buckets start at logical-day boundaries or elapsed hours from them.
Time bounds clip the edge buckets. Each counts sessions intersecting it,
messages and calls starting in it, including empty buckets between sessions.
Runs join adjacent buckets with the same unique leading party. Dense bands
join buckets tied for the most message and call starts. The full sequence
remains available. Lane sums count concurrent intervals separately. Union
counts covered time once, and overlap is the difference. Clustered time describes proximity of recorded activity. It cannot establish attention.

`command_class` is an optional label for a whole normalized command.
The operator can override a label in the archive setting `command.classes`,
for example `{"cargo test":"review"}`. Unmatched commands keep their key,
timed runs and coverage counts. A label never changes a duration.
