# Saved queries

Save a query to ask the same question again. Read its saved result to see
what you knew when you asked it. Each has a reference you can cite.

## What changed if the count stayed the same?

Someone challenges a decision. A count of decisions still shows one.
To see the objection, include the links when you save the evidence.

Start a fresh [Morrow demo](../README.md) and run these commands from its
`morrow` directory with the sample daemon running. They write to the sample
archive. The example uses `jq` to take the exact revision from the reply.

```sh
session=session:claude-code:7f3a2c10-0002-4000-8000-000000000002
question='annotations where kind:decision current:* value:retired with links(record,role,target,record_value)'
polylogue --archive ./archive "$session" note 'retired wording' --as decision
revision=$(polylogue --archive ./archive --json "$question" | jq -er '.value.reply.rows[0].reference')
polylogue --archive ./archive "$question" save firstset --all

polylogue --archive ./archive "$session" note 'contrary evidence' --challenges "$revision"
polylogue --archive ./archive "$question" save lastset --all
polylogue --archive ./archive 'result:lastset | diff (result:firstset)'
```

Both results contain the same decision. The diff reports one changed row
and names `links` as the changed field. Read `result:lastset` to see the
challenge, its wording and the revision it targets. Even after a restart,
`result:firstset` still shows the decision before the challenge.
[Attached rows](query.md#attached-rows) explains how to follow later revisions.

For syntax see [queries](query.md), [references](references.md) and
[when to use `--all`](interfaces.md#steps). For watch delivery see
[notices](operations.md#notices).

Designs not built are in [unbuilt.md](unbuilt.md#saved-queries).

## Query objects

| Object | Reference | What it is | Unit |
|---|---|---|---|
| query | `query:<hash>` | the normal form of a query; every query has one | `queries` |
| run | `run:<id>` | one evaluation: query, read position, author, count; holds no rows | `runs` |
| saved query | `query:NAME`, `query:NAME@N` | a name for a query, with revisions | `queries` (field `name`) |
| saved result | `result:<id>`, `result:NAME`, `result:<id>#<row>`, `result:<id>.matches` | the rows of one run, stored, never run again | `results` |

Composition edges are recorded at compile time in `query_dependency(query, depends_on, kind, detail)`: the saved queries and saved results a query names, with what each name resolved to.

## Identity

- **`query:<hash>`** is the BLAKE3 hash of the query's normal form and declared parameter types. The normal form resolves surface references to their stored forms and saved-query names to the hashes they resolved to, sorts operands where order carries no meaning, and removes spelling differences. Its explicit encoding is independent of the Rust AST's serialization layout. Equal normal forms and parameter declarations have equal hashes. The normal form and the hash function belong to the shared language, so Sinex hashes its queries the same way.
- `query:<hash>` accepts the full 64-hex hash or a unique prefix of at least eight hex characters, in lowercase as replies print them; replies print the shortest unique prefix, as footers do (`query:3f9a1c2e`).
- Relative times stay as expressions in the normal form (`since:7d`, not an instant); each run records what they resolved to in its stored body.
- `queries.query(hash, text, normal_form, parameters)` holds each distinct query once. `text` is the canonical text, in which a saved query is named by its hash; it is the only stored form a query is run again from. A build that reads the text as a query with another hash, or cannot read it, refuses to run it and says so. Its first run is the run with the least start time, then the least run ID.

## Runs

- Executed queries and their computed authorship are permanent records in `archive/queries.db`. Saving a result is a separate action that keeps the selected rows. Explaining a query and completing an input line create no run.
- A listing commits the question and the run's beginning together before evaluating its first page. The outcome commits before the reply returns. A listing with `--wait` keeps one run open from its first evaluation. Archive changes can prompt it to see whether that same query now has rows, including when the query searches query history. The run's read position marks its start, and the reply reports the read position that supplied the rows. A continuation uses the same run identity and creates no new run. The reply exposes the query and run references in `resolved.query` and `resolved.run`. Refusals during preparation create no run. A failed execution records its error. If the writer cannot acknowledge the history, the caller receives an error. An interruption after the beginning commits can leave a pending run.
- A query evaluated to accept a Save, picker selection, or other line population records that evaluation. A saved result identifies the run that selected its population, when there was one, and records the position of its stored rows. Hydrating accepted identities and copying an already saved result do not begin another query run. A kept reply refers to its stored rows as `result:<id>`.
- A query that reads a population, streams records, or starts a follow records the accepted evaluation. When the run begins before reading, its question and beginning commit together. Data frames can arrive while the query is running. The stream's completion frame follows the archive's acknowledgement. Follow refreshes and watch checks observe changing data for an existing subscription. They do not start new user runs. A completed direct paged reading records its exact source and outcome together. It has no executable query. Existing query runs keep their original replay inputs.
- A run is read as `polylogue run:01934f2a-5c1e-7b3d-9a40-6e2f8c7d1b05 read`: its query ID (`query_id`), read position (`read_position`), author, outcome and count. A run holds no rows; reading the rows again is running its query, and reading the same rows is reading a saved result. A normal run read returns one run card. Its next command runs the immutable query only when that query object is available; an object-read run has no invented query ID. A beginning without a completion is pending, an absent run is not found, and a completion whose beginning has not arrived is unavailable. `--view raw` shows the checked original beginning and optional completion instead of a card.
- The unit `runs` lists them: `polylogue 'runs where author:operator since:1d'`. Its columns are `id`, `query`, `started_at`, `finished_at` (empty while the run has no outcome), `read_position` (`INDEX_INSTANCE:INDEX:INPUTS:AUTHORED:QUERIES`), `author`, `via`, `count`, `exact` and `outcome`. Filter completed runs with `outcome:ok` or `outcome:error`. The outcome object carries `state` with the same word and, for an error, its `kind`.
- The shared language's `answer:<id>` form is refused with `did you mean: polylogue run:<id> read`.

## Save

`save [NAME]` acts on the query as well as the rows: it names the selection's query and stores the rows this line resolved as a saved result, in one act.

One Save step has one request and one authored transaction. Its name, saved result and optional watch commit together; a failure leaves none of those effects. A retry returns the original saved result and the actual definition and watch revisions accepted by that request, including revisions reused from earlier Saves. Undo names only revisions that the Save created. The saved result uses the request ID; new annotations use that ID when there is one, or its numbered parts when there are several. Reused revisions retain their original IDs.

The authored writer applies a step once. A query prefix must identify one distinct hash across the stored questions at the start of that read and the definitions prepared earlier in the step. Result dependencies must already be published. Before the authored transaction commits, the independent query writer checks the immutable bodies and stores all new questions together at one query position. It acknowledges them after syncing. If the authored commit then fails, those questions can remain unreferenced. Retrying the same definitions leaves the query position unchanged.

**What `save NAME` writes**, on any selection (a reference or row numbers become their references' query text, `session:a OR session:b`):

1. the saved query `NAME`, pointing at the selection's query (an annotation of kind `saved_query`; a new revision when `NAME` exists and the query differs);
2. a saved result of the rows this line resolved (the same rows every other step of the line sees), labelled `NAME`, recording the query, the read position and the time;
3. with `--watch`, a watch on `query:NAME` ([Watches](#watches)), with this saved result as its baseline. `--hold D` and `--notify` refine it.

Save keeps each occurrence in the order accepted before the first step. Repeated references occupy separate positions. A join keeps each matching pair of positions through limits and paging. Membership counts a repeated reference only once and treats an absent session link component as equal only to another absence. A name given to an explicit list still denotes the OR query, so rerunning the name can return fewer rows than opening the kept result.

A native selection keeps exact references and fetches its current native fields at the Save step. An earlier title edit can therefore be visible alongside the accepted rank, snippet, attached children and match rows. Save does not evaluate the original predicate again. The run records the selection position and the result records the position used to read its fields. An empty selection keeps its original declarations and stays empty. Explicit projections, aggregates and stored result rows keep the accepted cells, including equal rows and projections that still carry native keys. A later `read` can open the current source of a genuine reference.

A named measurement is kept as one summary row with its actual `measure` text and `data` value. A paged measurement follows its normal authenticated cursor to completion under the original binding and request deadline; the kept data contains every page, with each global summary recorded once.

`--denominator 'QUERY'` makes the saved query a [figure](#figures).

It prints every part, with the line that undoes it:

```console
$ polylogue 'tool_calls where outcome:error command:"cargo test" since:7d' save failing --watch --all
saved   query:failing (revision 1): runs again each time you use it
rows    result:01JD7Q4M (34 rows, 2026-11-16T14:02:00Z), now result:failing
watch   notices when a row starts matching query:failing
undo: printf '%s\n' 'annotation:01JD7Q4M.1@01JD7Q4M.1' 'annotation:01JD7Q4M.2@01JD7Q4M.2' | polylogue --all --request-id 01JD7Q4M-undo - withdraw
```

Over MCP the same step is `polylogue_write {"arguments": {"selection": "tool_calls where outcome:error since:7d", "steps": [{"verb": "save", "name": "failing", "watch": true}]}}`.

**`save` with no name** stores the rows only and prints `result:<id>`; this is how a set of rows is fixed for later use, for blind judging ([judging.md](judging.md#blind)) or a pass's population. `--watch` without a name is refused: `a watch needs a name: polylogue 'QUERY' save NAME --watch`.

**`save NAME --table -`** keeps a table that a program outside made, with the program's hash and what it read ([studies.md](studies.md#work-done-outside)). It has no query and saves none; `NAME` only labels the result.

**Saving a saved query by its own name.** When the selection is `query:NAME` (or `NAME` as the first word) and the name given is the same `NAME`, the query is the saved query's current definition, so no revision is written and only a new saved result is: `polylogue failing save failing` records today's rows under the same name. Saving `query:NAME` under another name saves a query that uses `NAME`, fixed to the revision it resolved to ([Saved definitions](#saved-definitions)).

**What later references mean.**

| Reference | Means | Changes over time? |
|---|---|---|
| `query:NAME` | the saved query's current revision, run at the read position of the line that uses it | yes: it runs again, and follows re-saves |
| `query:NAME@N` | revision N's query, run now | rows change; the text does not |
| `result:<id>` | the stored rows of one saved result | never |
| `result:NAME` | the newest saved result saved under `NAME`, resolved when the line runs; the reply prints the `result:<id>` it resolved to | moves on each re-save |
| `in:query:NAME`, `in:result:<id>` (conditions) | membership in the query now, or in the stored rows | as above |

Inside a saved query's definition, `result:NAME` is fixed at save time to the `result:<id>` it meant then.

`query:NAME@N` selects revision N in the uniquely current annotation family for NAME. A name recreated after withdrawal has a new family; older families remain addressable by their exact annotation references and query hashes. Without a unique current family, colliding historical revision numbers are ambiguous.

**Listing.** `polylogue saved` (a [built-in saved query](#built-in-saved-queries)) lists saved queries with name, revision, text, newest saved result and whether each is watched. `polylogue 'results where name:failing'` lists every saved result of that name, newest first. `polylogue query:failing read` identifies the selected definition in its header, then pages its text, revisions, saved results, watch and dependents before the selected rows, with the line that re-saves each named dependent. Long texts continue through the normal read fragments.

**Re-saving `NAME`.** A different query writes a new revision (earlier ones stay readable as `query:NAME@N`); the same query writes no revision. Either way a new saved result is written and `result:NAME` moves to it; earlier saved results stay listed, since nothing is deleted. A watch on the name stays on, follows the new revision, and takes the new saved result as its baseline, so a re-save never floods notices.

**Withdrawing** the saved query (`polylogue query:failing withdraw`) makes the name unknown again, or restores the built-in query of that name, and withdraws its watch with it. This selects the authored family rather than its result rows ([annotations.md](annotations.md#withdraw)). Saved results are immutable records and stay readable by ID.

**Built-in names.** A saved query of your own with a built-in name takes precedence; withdrawing yours restores the built-in one.

**Freezing and starring.** Freezing rows is `save` with no name; starring a row is `tag star` ([annotations.md](annotations.md#tag)).

### Saving to a page

`save page:NAME` places the selection's rows on page NAME, one slot per row, creating the page when it does not exist; `--section S` places them under a section, `--fixed` shows exact revisions, and `--live` places the query as one live query cell. `--as FORM` says how the slots show what they hold; without it each kind of target takes its default form, and [pages.md](pages.md#forms) lists the forms. The rules are [pages.md](pages.md#writing); live and fixed query cells are [pages.md](pages.md#queries-on-pages).

```console
$ polylogue 'sessions where repo:morrow since:7d' save page:flaky-ci --live --section 'Recent work'
$ polylogue @1-6 save page:reading/agents --as card
```

## Saved names

A name is lowercase letters, digits and `-`, starting with a letter. Saving a name is refused when it equals a command, a verb, a unit, a reserved word (`latest`, `self`, `here`) or a typed reference prefix, or when it has the shape of a pasted ID (eight or more hexadecimal digits and dashes, which also covers a question hash and its prefixes), or contains `:`: each would be read by an earlier first-word rule or as an ID ([interfaces.md](interfaces.md#the-first-word)), so a saved name is always reachable as a first word, and `page:NAME` after `save` is never a name. A built-in name may be reused, and yours wins. Two current revisions under one name are a conflict ([annotations.md](annotations.md#current-revisions)), and `query:NAME` is then refused as `ambiguous`, listing both.

## Built-in saved queries

Built-in saved queries are data in the code (`crates/model/src/saved_queries.rs`), listed beside your own without an author, resolved by name, completed by the shell ([completion.md](completion.md#positions)), shown in `help`, and overridden by a saved query of your own with the same name. Their plans are compiled ahead of the first use ([operations.md](operations.md#the-daemons-cache)).

| Name | Text |
|---|---|
| `running` | `sessions where running:true \| sort by live_rank, last_event_at desc` |
| `waiting` | `sessions where waiting:true \| sort by live_since` (a permission request, a question, or a held web-chat turn) |
| `recent` | `sessions \| sort by last_active desc` |
| `unfinished` | `sessions where repo:here ends_open:true \| sort by last_event_at desc` (an unanswered prompt, an unfinished tool call, an open todo or handoff, a partial outcome) |
| `notices` | `deliveries where sender:notice \| sort by at desc` |
| `review` | `annotations where NOT author:operator judged:unknown \| sort by at desc` |
| `questions` | `annotations where kind:question answered:false` |
| `triage` | `sessions where triage_score > 0 \| sort by triage_score desc` |
| `saved` | `queries where name:* \| sort by saved_at desc` |
| `open` | `annotations where kind:(question|goal|problem) open:true` (open questions, goals and problems) |

The built-in `recent` follows the ordinary `sessions` listing. Home, `recent pick` and the CLI and MCP listings use the same named query. The latest known message time across a logical conversation determines `last_active`, including work in its forks and continuations. Equal times use descending session ID. Undated rows come last. Importing old history, receiving a hook or lacking a title does not make a conversation newer.

Use `running` and `waiting` for current state, `unfinished` for open work here and `sessions | sort by last_event_at desc` for live event order. Use `sessions where source:missing` to include only sessions without a stored transcript. A saved definition of `recent` still takes precedence. Saved dependencies and kept results retain the definitions they used.

`recent` and `unfinished` are the default selection of `read` and `resume` with no selection ([interfaces.md](interfaces.md#a-verb-with-no-selection)).

**`triage_score`** orders sessions across all repositories by a visible sum of named facts, each shown with its contribution: a failed command never followed by a success of the same command; three or more consecutive failures of one normalized command; cost or duration at least three times the repository's 30-day median; three or more operator corrections; open questions and problems. Tagging a session `triaged` removes it; later activity brings it back. The session's own part of each fact is stored ([measures.md](measures.md#session-structure)).
The repository comparison is shared by filtering, ranking, displaying and counting rows within one read snapshot. One reader at a time computes the comparison for a pool. Waiting readers keep their own deadlines. A new snapshot shares the finished comparison only if all its inputs still agree under the reader’s prices. Within one reader pool, unchanged sessions can reuse their repository memberships, activity times, costs and durations. After an interruption the pool keeps completed inputs, but no session is ranked until the comparison is complete. The reader refreshes each session when its rows or published summaries change, when it enters or leaves replay, when the reason for pending work changes between rule replay and row changes, or when partial work spans change whether it used its starting directory. Wall time remains unknown during replay. A deletion, changed checkout history, new index or change of access scope requires a fresh population. Sorting by `triage_score` or `outlier` counts the matching sessions during the sort, before paging.

## Saved definitions

- **Names point at hashes.** A saved query is a `saved_query` annotation ([annotations.md](annotations.md#kinds)) with key = name and value `{text, hash, denominator?}`; `query:NAME` resolves to the hash of the current revision.
- **Shapes.** A saved query whose text is a relation (a unit and conditions, no transforms) can stand where a condition can, over the same unit: at the top level it is the source, bound with its own defaults and times; under OR or NOT it means membership. A saved query with transforms or `similar:` is a shaped result, which can be read and followed by transforms only.
- **Parameters:** `$word` in the text is a parameter, given as `'query:NAME(word=VALUE)'`. Values substitute in the parsed tree, never as text; a missing or unused parameter is an error naming it.
- **A stored query names its dependencies by hash.** Every saved query it names is a stored query of its own. Running a saved hash loads its text and theirs; it does not resolve its old dependency names against their current revisions. Saving `query:mine` again therefore never changes a saved query that uses it. Execution requires the query and every query it names to be stored.
- **Only named definitions are read.** A query reads the saved queries and saved results it names (and those their definitions name), never the others, so its cost does not grow with how many are stored. A damaged stored definition fails the queries that name it with its storage error; it is never read as empty.
- **Recorded definitions:** every reply and saved result names each name it used, with the hash and revision it resolved to (`definitions`). A new revision never changes what an earlier saved result says it ran.

## Saved results

A saved result stores a reply as it is now under `result:<uuidv7>`. It records:

- `query:<hash>`, the run and the definitions;
- the resolved bounds (`now`, zone, day start, resolved times) and the read position (`read_position`);
- **exactness**: whether `count` was exact, and whether the reply was complete or `incomplete`, with the missing parts;
- columns with kinds and references, each row's values and references, and annotations pinned to their revisions;
- for `exists` or `seq`, the match rows; for a ranked reply, each row's rank and per-list contributions;
- the version of every derivation the reply read.

Rules:

- **The ranking is stored whole, or `save` is refused.** Saving a ranked reply whose ranking is incomplete is `refused` before anything is written, naming the missing list; removing the ranking term saves the unranked membership.
- **Reading back** `result:<id>` (or `#<row>`, `.matches`) reads the stored rows. A listing over those rows records its own run and can apply transforms (`polylogue 'result:01JD7Q4M | group by origin | count'`). Running the original query again is running `query:<hash>`. To see what a later run changed, save it too and compare the two ([studies.md](studies.md#comparing-results)).
- A saved result stores the producer's bound logical declarations alongside its physical columns, so same-name `text(id) as id` and `text(cwd) as cwd` go on matching as text. Declarations do not grant access to source fields, periods or positions. A stored query that reads a saved result takes its declarations from that immutable result.
- Transforms over a saved result use its captured shape, columns and values, including a shaped result with no unit rows. Missing fields and source times or positions are not fetched from current rows. Captured row identity is used when present (a session link without a reason, branch point or spawning call is identified by having none); otherwise each stored item has an identity from the result, part and stored ordinal, so equal values remain distinct when paged.
- **Membership:** `in:result:<id>` restricts any query of the result's unit to its rows; a write over a reviewed population uses it, and a saved result as the selection needs no `--all`, because its rows are a set the user named.
- **One saved result, many uses:** annotations, briefs, watch baselines, blind comparisons and written-out bundles cite the same `result:<id>`; nothing copies rows.
- **Every row is stored** as its own row of `authored.saved_result_row(result, part, ordinal, identity_json, values_json)` (`part` is `rows` or `matches`), beside one `saved_result` row with the unit, shape, columns, output metadata, coverage and row count, so a page of a large result reads its rows by ordinal. A count of the saved rows uses that stored total. Match rows and filtered subsets are counted separately. The reply text it was saved from stays in the Save request. Saving a reply that cannot be read within one deadline stores it in steps, each its own read transaction, recording every position read.
- An annotation about `result:<id>` is about the saved result itself, not about its rows.
- Saved results are user state, not annotations; in primary mode they travel inside the `polylogue.request` record of the save that made them, and queries and runs as `polylogue.query` and `polylogue.query_run` records ([primary-mode.md](primary-mode.md)).

## Figures

A **figure** is a saved `| measure` or `| agg` query with a declared denominator query: a `saved_query` annotation whose value carries `denominator: query:<hash>`. Running a figure replies with the value, its denominator count, its unknown count and its exactness; a saved result of it records all three. Saving a `| measure` or `| agg` query with `--denominator` and no name is refused, since a figure is a named query.

```console
$ polylogue 'tool_calls where outcome:error since:30d | agg count()' save errors-30d --denominator 'tool_calls where since:30d'
$ polylogue errors-30d save errors-30d
```

The second line records today's figure under the same name with no new revision.

## Findings

A **finding** is an annotation of kind `finding` that cites the `result:` or `query:` it rests on through a `derived_from` link. `polylogue result:01JD7Q4M note 'retries cluster after deploys' --as finding` writes one about the saved result, with that link; `polylogue 'annotations where kind:finding links_to:result:01JD7Q4M'` lists the findings resting on it.

## Pre-registration

A run or saved result is **pre-registered** when a query naming its `query:<hash>` was written before the hash's first run on this archive: a `claim` or `finding` whose `--check` names it ([annotations.md](annotations.md#checked-claims)), or a `saved_query` annotation brought in through `import` of annotation lines. `save` registers its query in the same act as its first run, so a save is not a pre-registration. A listing's `resolved.registration` and a kept result's `registration` give the exact question and the earliest registering revision (`registered_by`). A question is pre-registered exactly when that revision is present. Only a strictly earlier authored time qualifies. A tied or unknown time proves no precedence. A kept result whose original question hash was not captured omits registration. A later meaning of the same saved name cannot supply it. A hash's first run is its run with the least start time, then the least run ID, both carried in the run's record, so every host that holds the same records names the same first run; the archive's commit order orders only its change feed.

## Watches

A watch is a saved query that tells you when rows start matching: `save NAME --watch` writes a notice rule (an annotation of kind `notice_rule`) on `query:NAME`, which puts a notice in `status`, in the next briefs and in `polylogue notices` for each row that starts matching, with the line's saved result as the baseline. `--hold 20m` means a row must go on matching that long before it counts; `--notify` also sends a desktop notification. Both options require `--watch`. A rule the options cannot state is written with `note --as notice_rule` on the saved query ([annotations.md](annotations.md#note)). The rule schema, routing and the evaluator's behaviour (changes, baselines, cooldowns, thresholds, catching up, downtime) are [operations.md](operations.md#notices) and the common [signals](https://github.com/Sinity/polylogue-sinex-common/blob/master/crates/signals/README.md) design. What the query side supplies:

- The watch evaluates `query:NAME` again as data arrives, resolving relative times each time, and follows re-saves of the name.
- Changes are reported as `membership` (rows joined or left), `ranking` or `top_k`, never one for another.
- A reading taken while the index catches up, or an incomplete reply, is held as incomplete, never reported as a change.
- Occurrences are keyed by logical session, so a re-parse never fires a watch again and one logical session fires once.
- A watch over annotations compares by kind, target, key and value.
- A watch only notifies; it never starts or resumes a session ([session-control.md](session-control.md)).
- Withdrawing the saved query withdraws its watch; withdrawing only the `notice_rule` annotation stops the watch and leaves the name.
