# Annotations

Everything people and agents write about the archive is an annotation: notes, tags, judgments, comparisons, saved queries, watches and settings. This page owns the record and its tables, kinds, links and current revisions, reading annotations, the one write path and the write verbs `note`, `tag`, `edit` and `withdraw`, annotation lines, checked claims, memory and methods. Neighbouring pages own the rest: who wrote a record is [authorship](#authorship); `judge`, comparisons, forecasts, rubrics and passes are [judging.md](judging.md); alternates (translations and other renderings, written with `note --as`) are [alternates](#alternates); annotations written inside messages are [markup](#markup); `save` and saved queries are [saved-queries.md](saved-queries.md#save); pages, slots and members are [pages.md](pages.md); settings are [installing.md](installing.md#configuration); the reference grammar is [references.md](references.md); how briefs read annotations is [agent-context.md](agent-context.md#the-brief-for-a-directory).

Annotations are the one record of everything authored; there are no separate tables per kind of mark.

## The record

An annotation is an authored statement that a **key** has a **value** for what it is **about**. It records its author and the channel it came through ([authorship](#authorship)), may carry evidence, a scope and an origin, may carry an expiry, and has revisions and a reference (`annotation:<id>[@revision]`), so other annotations can be about it.

Captured content (sessions, messages, blocks, tool calls, bytes) is what annotations point at, never an annotation. Derived values (costs, detected language) are not annotations; neither are settings' defaults, saved results, deliveries or alternates. "Note" names only the free-text kind. The query unit is `annotations`.

The tables live in `archive/authored.db` ([archive files](archive.md#the-archive-files)):

```sql
CREATE TABLE annotation (
  id          TEXT PRIMARY KEY,  -- request ID (UUIDv7) or a derived ID (markup); '<request>.<n>' for the n-th row of one request
  root        TEXT NOT NULL,     -- the first revision of this annotation; equals id for a first revision
  kind        TEXT NOT NULL,     -- closed list, see Kinds
  key         TEXT,              -- meaning per kind
  value       TEXT,              -- text, or JSON checked against the kind's shape
  author      TEXT NOT NULL,     -- computed, see Authorship below
  via         TEXT NOT NULL,     -- mcp | cli | web | extension | desktop | hook | markup | import | daemon
  machine     TEXT NOT NULL,
  created_at  INTEGER,           -- original authored time; NULL when unknown; never revision order
  valid_until INTEGER,           -- optional; after it the annotation is shown as expired and left out of briefs
  commit_number INTEGER NOT NULL -- authored.db's commit counter: change feed and send order only
) STRICT;

CREATE TABLE annotation_link (
  annotation  TEXT NOT NULL REFERENCES annotation(id),
  role        TEXT NOT NULL,     -- see Links
  ref         TEXT NOT NULL,     -- a reference in its stored form
  seen_hash   BLOB,              -- BLAKE3 of the referenced text when written; filled on arrival for a waiting target
  quote       TEXT,              -- JSON, links to a span and citations: the exact text with up to 32 characters before and after, and the container's parse version when written
  PRIMARY KEY (annotation, role, ref)
) STRICT, WITHOUT ROWID;
CREATE INDEX annotation_link_ref ON annotation_link(ref, role, annotation);

CREATE TABLE revision_standing (
  kind        TEXT NOT NULL,    -- annotation or alternate
  id          TEXT NOT NULL,
  root        TEXT NOT NULL,
  state       TEXT NOT NULL,    -- current, superseded or withdrawn
  PRIMARY KEY (kind, id)
) STRICT, WITHOUT ROWID;
CREATE INDEX revision_standing_root ON revision_standing(kind, root, state, id);

CREATE TABLE annotation_key (    -- the unique keys each revision holds, by digest
  key_hash    BLOB NOT NULL,
  id          TEXT NOT NULL REFERENCES annotation(id),
  PRIMARY KEY (key_hash, id)
) STRICT, WITHOUT ROWID;
CREATE INDEX annotation_kind_key ON annotation(kind, key);
CREATE INDEX annotation_root     ON annotation(root);
```

- **One link table.** What it is about, evidence, scope, origin and every relation are the same kind of row: this annotation points at that reference, in this role.
- **Nothing derived is stored except two indexes.** `revision_standing` holds the standing of each annotation and alternate revision, and `annotation_key` which unique keys each revision holds. The write that adds a record recomputes them for exactly the roots it can affect, in the same transaction, so they always equal the rule over the links. Conflicts, judgment state, target state and work-item state are computed when read.
- **Nothing expires by itself.** `valid_until` changes how an annotation is shown; it deletes nothing. Polylogue has no deletion ([architecture.md](architecture.md#deletion)); withdrawal is itself an authored statement.
- **Original authored time is optional.** Other writes use the accepting request's captured time; imports keep the recorded time, or `null` when none was recorded. An undated annotation is current by the same link and slot rules as a dated one. Time-filtered and as-of reads exclude undated annotations, whose standing at that instant cannot be established; unbounded reads include them and show an unknown time. An import's observed time describes arrival, not authorship.

## Kinds

Kinds are one closed declaration in the `model` crate. Each states the key's meaning, the value's shape, how many current values it allows, what it may be about, whether markup may write it, whether briefs read it, and which verb writes it. An unknown kind is refused; a new kind is a change to that declaration. Annotation is constrained by these declared shapes so that it is useful rather than free-form. After `note … --as`, completion lists the kinds with what each is for ([completion.md](completion.md#positions)).

| Kind | Key | Value | Current values | About | Written by | Markup |
|---|---|---|---|---|---|---|
| `note` | — | text | many | anything | `note` | `::note` |
| `tag` | tag name | optional `{value?, confidence?}` | one per (about, key, value) | anything | `tag` | `::tag` |
| `highlight` | colour name | optional text | many | a `span:` | `note --as highlight` | `::highlight` |
| `title` | — | text | one per about | a session | `note --as title` (with `--rename`, also renamed in the provider for a web chat) | `::title` |
| `outcome` | — | `solved`, `partial` or `abandoned` | one per about | a session or the exact revision it answers with `replies_to` ([forecasts](judging.md#forecasts)) | `note --as outcome` | `::outcome` |
| `hidden` | — | optional reason | one per about | a session | `note --as hidden` | — |
| `claim` | optional label | text, optional `check` ([Checked claims](#checked-claims)) | many | anything | `note --as claim` | `::claim` |
| `finding` | optional label | text | many | anything; `derived_from` the `result:` or `query:` it rests on | `note --as finding` | `::finding` |
| `decision` | optional label | text, optional `{alternatives, constraints, reverse_if}` | many | anything | `note --as decision` | `::decision` |
| `lesson`, `question`, `goal`, `problem`, `handoff`, `correction` | optional label | text | many | anything (`correction`: exactly what it corrects) | `note --as KIND` | `::<kind>` |
| `forecast` | event name | `{probability, horizon, resolves_by}` | many | anything | `note --as forecast` | `::forecast` |
| `judgment` | `accepted`, `rejected` or `deferred` | optional reason | one per about and author | exactly one annotation at an exact revision | `judge` | — |
| `comparison` | dimension | `{verdict, blind?}` | many | two or more references | `judge` | — |
| `rubric` | name | `{instructions, unit_query, fields, abstain, confidence, rationale}` | one per name | — | `import` | — |
| `rubric_run` | — | `{rubric, population: result:<id>, counts}` | many | — | `import` | — |
| `rubric_value` | a rubric field, or `abstain` | `{value, confidence?, rationale?}`: the field's value, or the reason for abstaining | one per (about, rubric revision, key, author) | one row of the rubric run's population | `import` | `::rubric_value(rubric=…, pass=…, key=…)` |
| `memory` | path | file text | one per (scope, key) | — (`scope` link) | `note --as memory`, the memory-tool adapter | — |
| `method` | name | `{inputs, conditions: [{name, check}], steps, expected, stop}` | one per name | — (optional scope) | `import` | — |
| `seen` | the target's reference | `{position}` | one per (key, author) | — | reads shown to their reader ([reading.md](reading.md#ranges)) | — |
| `role` | name | `{instructions, harness}` ([session-control.md](session-control.md#roles)) | one per name | — | `import` | — |
| `page` | page name | `{title, layout: linear\|board\|table, template?, params?, brief: off\|contents\|full}` ([pages.md](pages.md#page)) | one per name | its subject (optional) | `note --as page`, `save page:NAME`, `edit` and `import` of its working copy | — |
| `slot` | — | `{parent?, position, mode: current\|fixed, form?, heading?, query?, caption?, x?, y?, w?, h?}` ([pages.md](pages.md#slot)) | many (`slot_of` one page) | what it shows (absent for headings and live queries) | `save page:NAME`, `note --section`, `note --as heading`, `edit` and `import` of the page's working copy | `page=`, `section=`, `::heading`, `::slot` |
| `member` | alias | — | one per (key, page) | a session | `note ALIAS --as member` | — |
| `saved_query` | name | `{text, hash, denominator?}` | one per name | — | `save` | — |
| `notice_rule` | name | a notice rule ([operations.md](operations.md#notices)) | one per name | — | `save --watch`, `note --as notice_rule` | — |
| `withdrawal` | — | optional reason | many | — (`withdraws` links) | `withdraw` | — |
| `setting` | setting name | `{machine, value}` ([installing.md](installing.md#configuration)) | one per (name, host) for a host-scoped key, one per name for an archive-scoped key | — | `set` | — |

- **Kinds keyed by name** (`rubric`, `method`, `role`, `rubric_run`) have a name as their identity and come in through `import` of annotation lines ([Annotation lines](#annotation-lines)); names are keys, never selections. Pages are written by verbs (`note`, `save`, `edit`) and by `import` of a working copy: the page's name comes from its `page:NAME` reference or the working copy's header, and a member's alias is the note's text, so names stay keys there too ([pages.md](pages.md#writing)).
- **Settings.** A setting's `machine` is its target host for a host-scoped key and null for an archive-scoped key; `value` has the catalog's type for that key. The machine that wrote the setting stays the annotation's own `machine`. Two current revisions for one key and host are a conflict, shown with both references; the default does not resolve it.
- **Marks.** Starring and other marks are tags: starring is `tag star`.
- **`hidden`** takes a session and its rows out of default listings, search results, briefs and the `unfinished` list; `hidden:true` or `hidden:*` brings them back. Measures and population counts still include hidden sessions and say how many ("includes 3 hidden sessions"), because a display preference never changes a measured population. It is written with `note 'why' --as hidden` and taken back with `withdraw`.
- **A summary is an alternate,** not a kind ([alternates](#alternates)). A rubric run is the one way to group bulk annotation.

Seen marks contain `{position: {item, at}}`, where `item` is the last displayed item's reference or null, and `at` is the captured read position (`INDEX_INSTANCE:INDEX:INPUTS:AUTHORED:QUERIES`). A mark belongs to one target and computed author. Within the current index instance it advances by the archive files' commit numbers, then the index's, then the actual item's reading order. Repeating or moving backward writes no request or mark. A mark from the current index instance replaces one from an earlier instance; a late write from an earlier instance is refused. Reading marks provide no undo command and are omitted from normal annotation and feed listings. Displaying readers submit them; a read that merely writes a pipe or file does not.

## Links

| Role | Meaning | Option |
|---|---|---|
| `about` | what the annotation is about (one or more): the selected row | — |
| `evidence` | what supports it, kept apart from what it is about | `--evidence` |
| `scope` | where it applies (`repo:`, `cwd:`) | `--scope` |
| `origin` | where it came from: the message a marker was in, the rubric run or import it belongs to | — |
| `revises` | it is a new revision of the named revision | written by `edit` |
| `withdraws` | it withdraws the named revision, root, alternate or withdrawal | written by `withdraw` |
| `replies_to`, `challenges`, `supports`, `qualifies`, `corrects`, `derived_from`, `blocks` | typed relations between annotations; `replies_to` may also name the `delivery:` of a sent message | `--replies-to`, `--challenges`, `--supports`, `--qualifies`, `--corrects`, `--derived-from`, `--blocks` |
| `slot_of`, `member_of`, `role_of` | a slot's page; a member's page and role ([pages.md](pages.md#the-model)) | `save page:NAME`, `--page`, `--role` |
| `mentions` | the annotation's text links to the reference (`[text](REF)`, `<REF>`) | written from the text |
| `cites` | a sentence of the text rests on that exact place (a footnote `[^1]: "quote" <REF>`); `quote` holds the cited words with their context and `seen_hash` their hash | written from the text |
| `embeds` | the text shows a value or includes other text from the reference (`![caption](REF "form")`) | written from the text |

**References in text become link rows.** A note's text is Markdown with references ([page-text.md](page-text.md)). The write that stores the text parses it and writes one `mentions`, `cites` or `embeds` row per reference in the same transaction, so the link rows always equal what the text says; the text stays the source of truth. A reference that does not resolve yet is a waiting link; an ambiguous one refuses that write. `evidence` says what supports the annotation as a whole; `cites` says which sentence rests on which words.

**Stacks.** An annotation may be about another annotation at an exact revision, through one typed relation, so a claim, a question about it and a reply that challenges it form a stack. What links to a note is a query: `polylogue 'annotations where links_to:annotation:01JB7Q2M'` lists everything that links to any revision of it, each with author, revision, whether it is current, and relation.

**Repetition is not corroboration.** `supports` counts distinct roots reached through `derived_from`: three summaries of one source are one source, and alternates never count.

## Current revisions

- **Current revision.** Revision R of root X is current when R is not withdrawn and no revision reachable from R through incoming `revises` links (its descendants, transitively) is not withdrawn. Withdrawn revisions are thus transparent: in R1←R2←R3, withdrawing R2 leaves R3 current and R1 not. It is a pure function of the `revises` and `withdraws` links, never of `commit_number` or time, so every machine computes the same answer from the same links. The rule and its functions are shared with Sinex through polylogue-sinex-common's `authored` crate.
- **Standing.** Annotations and alternates have separate family and revision identities, even when their names coincide. Both use the same rule. An alternate's base is its predecessor. A withdrawal annotation can name either kind, and another withdrawal can undo it; its target must exist among the revisions of the kind it names, so `annotation:X` never reaches an alternate `X`. The writer indexes each affected family's standing in the same transaction. Searches filter the indexed parts by the standing visible at the read position. Historical annotation reads apply the rule to the links visible at their cutoff and give the same three standings. Restoring records in any order, a revision before its base included, leaves the same standing as computing it over the whole graph.
- **Conflict.** Two current revisions of one root are a conflict. Both are shown with their authors; a single-valued read matches neither value; `conflict:true` finds them; `status` counts them. A revision that `revises` both resolves it.
- **Several families in one slot are a conflict too.** Records that arrive through the stream or a bundle skip the write-time uniqueness check, so two hosts can each write the first `title`, setting or mark for one target. Every reader treats that slot as conflicting (`conflict:true`, `has:conflict`, the displayed title, settings and their history, which reports the interval as unknown, saved queries and marks). The next write into the slot without bases revises every head of every family, and a revision whose bases name every head of every family is accepted; either resolves the conflict into the first family by root. A revision of only one of them is refused as `conflict`, naming the others.
- **Stale base.** An `edit` whose base is no longer current is refused for that row as `conflict`, naming the current revision or revisions; the other rows commit. Standalone, the check runs inside the write's transaction. In primary mode it runs against the head as of the applied stream position plus this host's writes that are prepared but not yet confirmed, so two quick revisions on one host, or the memory adapter's `create` followed by `str_replace`, see each other ([primary-mode.md](primary-mode.md)).
- **Markup and imports never refuse; they fork** into a visible conflict, so the order of arrival cannot change the result.
- **Across machines** no host sees another's unconfirmed writes; concurrent revisions become two heads by the same rule. No winner is chosen by timestamp.
- **A revision inherits** the kind, key and links of its base unless the write gives new ones.
- A restored revision can arrive before its base. When both ends of a revision link have arrived, they must have the same kind and the link must not close a cycle. An alternate and its base must also agree on family, source, source digest and languages.

**Withdrawal.** A `withdrawal` links `withdraws` to one or more annotation revisions, roots (all their revisions), alternate revisions or roots, or other withdrawals. An annotation is withdrawn while a non-withdrawn withdrawal names it or its root. Withdrawing the newest revision makes the one it revised current again; restoring is withdrawing the withdrawal. A withdrawal is never edited: an edited withdrawal would go on withdrawing what the old one named, so `edit` of a withdrawal is refused. One withdrawal may name many annotations, so a whole pass or a whole request is withdrawn at once. Withdrawn annotations leave results, briefs and current revisions unless a query asks for them (`withdrawn:true`, `withdrawn:*`).

**Exact references hold.** Judgments, questions, saved results and deliveries store `annotation:X@R`. A new revision never moves them, and a judgment of R says nothing about R+1.

**Uniqueness is enforced at write** from the kind declaration. Each kind declares a uniqueness key, a list of components (`about`, `key`, `value`, `scope`, `author`, `rubric`, `machine`; the kind is always part of it), or none for a kind that may have many values; a write without bases goes into the slot its key gives, as a revision of every current head of the record that holds it. Writing a single-valued kind (`title`, `outcome`, `hidden`, `rubric`, `saved_query`, `memory` per scope) revises the current one instead of adding a second root. Markup of a single-valued kind never revises: a value written by a verb beats every marker, and among markers in force the latest in message order along the session's lineage wins, then block index, then byte offset. A `tag` write is skipped when the row already has a current tag with that key and value; the reply says "already tagged". A write over more than one row never writes a single-valued kind (`title`, `outcome`, `hidden`): it is refused as `single_valued_bulk`, and systematic labelling goes through a rubric field instead.

## Reading

- **Key/value reads.** `kv(about, kind, key)` is the set of current, non-withdrawn values; a single-valued kind gives one value or `conflict`. In the query language: `tag:<name>`, `title:`, `kv:<kind>.<key>=<value>` on any unit, matched through `about` links at that unit's grain or through a span inside it, and the `annotations` unit ([query.md](query.md#units-and-fields)).
- **Grain is strict.** An annotation about a session does not match its messages or tool calls; one about a block matches its message only through `kv:` at message grain with `within:`. A session-level `correction` marks no tool call corrected.
- **History and links are queries.** A note's history is `polylogue 'annotations where root:annotation:01JB7Q2M withdrawn:*'`: revisions, withdrawals, judgments and conflicts in the order of the `revises` graph, ties shown by `(created_at, id)`. The undo command carries the exact revisions a request created.
- **Backlinks.** Reading any reference lists what links to it: annotations by role, pages that place, link, cite or include it, saved results, deliveries and alternates (`referenced_by:` and `cited_by` in queries, the `links` unit; [page-text.md](page-text.md#backlinks)).
- **As-of.** `seen_by:T` reads each annotation at the revision current among records with `created_at ≤ T`. Its `current` and `withdrawn` fields and conditions read that same standing. `created_at` is the writer's clock, so as-of reads across machines are approximate and say so.

**Target state.** Each link to a target (`about`, `evidence`, `mentions`, `cites`, `embeds`) is shown in one of six states, computed when read and never stored:
- **current**: the target exists and its text hash equals `seen_hash`. When a re-parse moved the cited text's offsets, the stored quote and its context are found again in the new reading and the link stays `current`, shown `✓ re-anchored`; the stored reference stays as written;
- **changed**: the hash differs and the quote is not found again (a better version merged, a re-parse produced different text), shown `≠ source changed` with the text as cited and the text now;
- **waiting**: well formed, not stored yet, its session live or incomplete; it attaches on arrival with no rewrite and fills `seen_hash` then;
- **missing**: the session is complete and the ID never appeared; `status` counts these;
- **withdrawn**: the target is a withdrawn annotation; the quote stays shown;
- **outside**: a `url:` or other target outside the archive, which is never fetched and so never checked.

How each state shows on a page, per relation, is [page-text.md](page-text.md#when-a-source-changes).

**Grounding** (field `grounding` on annotations and on text slots: `cited`, `changed`, `uncited` or `none`) says whether text rests on citations. It is computed from the `cites` and `evidence` links and their target states when read, and marks text without gating any write ([page-text.md](page-text.md#grounding)).

**Proposals and tracked changes** are readings of judgments, never a state of the record or a gate. Text whose current revision is by anyone but the operator and has no judgment by the counted judges shows as proposed; an unjudged revision of text whose earlier revision was accepted shows as a tracked change over the accepted text. The current revision is still the newest one for every query and view ([pages.md](pages.md#authorship-and-proposals)).

**Work-item state** is computed from links, never from text:

| State | Rule |
|---|---|
| question **answered** (field `answered`) | a current annotation `replies_to` it |
| goal **achieved** | an `accepted` judgment, by the judges the reader counts, of an annotation that `replies_to` it |
| item **blocked** | a current annotation `blocks` it; the block ends when the blocking annotation is replied to or withdrawn; blocked never closes a goal |
| **decided** | a current `decision` is about it; deciding does not answer an open question |
| **withdrawn** | see [Current revisions](#current-revisions) |
| **unresolved since T** | none of the above, stated with how far capture reaches |

A later reply is tied to an earlier item only by an explicit link (a marker argument or `--replies-to`); similar wording never ties them. The built-in saved query `questions` lists the open ones.

## The write path

Every write step is a request `{id, machine, at, write}`, executed by the daemon's writer in its own small transaction:

1. **Idempotency.** The same request ID with the same content hash returns the original reply (`repeat: true`); with other content it is refused as `conflict`. The CLI makes a fresh request ID per invocation; an MCP or HTTP call without one gets an ID derived from its author, tool, operation and arguments, so a re-issued call never writes twice ([agents.md](agents.md#retries-never-write-twice)).
2. **Author**, computed as [authorship](#authorship) describes.
3. **Resolution.** References resolve; the selection was resolved once for the whole line ([interfaces.md](interfaces.md#steps)).
   A selection preserves repeated occurrences. A note or tag about each
   target applies once per distinct reference after Page names resolve.
   The first occurrence determines its place in the receipt.
   Edits carry exact bases. A Page append carries an existing root or a name
   to create if absent. The writer resolves the section and order in the transaction.
4. **Validation and insertion.** The writer checks each statement's shape, cardinality, rubric and bases against the actual preceding facts. It records the resulting family, revision links and the texts it quoted before resolving the next statement. A reused tag or Page consumes its numbered position without creating a revision.
5. **Commit.** One step commits its numbered revisions (`<request>.1`, `<request>.2`, …), current states and receipt together. A refusal rolls them all back. The writer applies the step once. When it defines saved queries, the authored transaction stays open until the independent query writer commits and acknowledges the immutable definitions together. A later refusal can leave those definitions unreferenced.
6. **Reply** with the committed references, the count, the recorded author and channel, and **the undo line**: a declared `withdraw` command over the exact created revisions, passed on standard input for a bulk write. Existing annotations reused by the write get no new undo; a retry retains the original undo. Refusals carry their kind: `conflict`, `ambiguous` and `needs_all` as codes, and as typed reasons ([interfaces.md](interfaces.md#exit-codes)) `bad_value` with the kind and the shape it broke, `not_allowed_by_rubric` with the field and the part refused (the value, an abstention, a confidence or a rationale), `single_valued_bulk` with the kind and the row count, and `slot_taken` with the holders.

Undo is the safety for named rows; a query matching several rows also needs `--all` first ([interfaces.md](interfaces.md#steps)). An annotation **about** `result:<id>` is about the saved result itself, which is different from annotations on its rows. Markup annotations are the only ones the parse step writes, and only for derived IDs not already present.

The archive commits each authored step and its association to the accepted line in the same transaction. The association records the exact effect, including its resolved targets or kept rows. A retry returns that receipt after changes to names, sections or annotation revisions. Imported lines can replay the receipts they carry once the corresponding effects have arrived. They cannot execute missing authored steps or resume live actions. Earlier records without an association remain readable. They can replay an older authored effect where the original intent and targets can be reconstructed, and otherwise the retry fails.

### note

`note TEXT [--as KIND]` writes text about each selected row; `--as` names the kind (default `note`). `TEXT` is one shell argument, or `-` for standard input. It is Markdown with references: links, footnote citations, embeds and values, whose references become link rows in the same write ([page-text.md](page-text.md#markdown-with-references)).

| Kinds | Rows | `TEXT` | Example |
|---|---|---|---|
| `note`, `claim`, `finding`, `decision`, `lesson`, `question`, `goal`, `problem`, `handoff`, `correction` | what it is about | the text | `polylogue @2 note 'flaky because the clock is real' --as finding` |
| `title` | a session | the title | `polylogue latest note 'Back off on 429' --as title` |
| `outcome` | a session or the exact revision it answers | `solved`, `partial` or `abandoned` | `polylogue latest note solved --as outcome` |
| `hidden` | a session | why it is hidden | `polylogue @4 note 'test run' --as hidden` |
| `highlight` | a `span:` reference | the colour | `polylogue span:message:01JB7Q2M#c=10-80 note yellow --as highlight` |
| `translation:LANG`, `transliteration:LANG`, `simplification`, `summary` | a message, or a session or page with `--parts FILE\|-` (one part per message or per annotation the page shows, as lines) | the text, or `''` with `--parts` | `polylogue @3 note '' --as translation:pl --parts parts.jsonl` |
| `notice_rule` | the selection's query, not its rows (one rule; no `--all`) | the rule as JSON, any shape the shared signals schema accepts | `polylogue query:waiting note '{"for":"20m","notify":true}' --as notice_rule` |
| `page` | a `page:NAME` reference | the title; `--template`, `--param`, `--layout`, `--about`, `--scope`, `--brief` set the rest | `polylogue page:flaky-ci note 'Why is CI flaky on Fridays?' --as page --template investigation` |
| `heading` (a heading slot) | a page | the section's title; `--level N`, `--section S` | `polylogue page:flaky-ci note 'Risks' --as heading` |
| `member` | a session | the alias; `--page P`, `--role R` | `polylogue codex:019d0f2a note reviewer --as member --page flaky-ci --role reviewer` |
| `forecast`, `memory` (the row is the scope), `rubric_value` | as declared | JSON | — |

- Relation options take references: `--evidence`, `--replies-to`, `--supports`, `--challenges`, `--qualifies`, `--corrects`, `--derived-from`, `--blocks`, `--scope`; `--valid-until TIME`; `--check QUERY --expect E` for a checked claim; `--key KEY` for kinds keyed by name.
- The four alternate kinds write an alternate record, not an annotation ([alternates](#alternates)).
- **On a page.** `note` on a `page:` selection writes discussion about the page, placing nothing, unless `--section S` places the note on the page or it is `--as heading` or `--as page`; on `page:NAME#ANCHOR` it writes about that section or slot (`polylogue page:flaky-ci#7q2m note 'which test?' --as question`). On any other selection `--page NAME --section S` writes the note about its rows and places it too. A placed note and its slot are one request ([pages.md](pages.md#discussion)).
- **Renaming a web chat.** `polylogue chatgpt:6a2e91c0 note 'New title' --as title --rename` writes the title and asks the browser extension to rename the conversation in the provider, an act recorded like every act ([extension.md](extension.md#chat-actions)); without `--rename` the title is Polylogue's alone.

### tag

`tag NAME` or `tag NAME:VALUE` writes the `tag` kind on each selected row.
The first colon separates the name from a text value, including any later
colons; without a colon the value is absent.

A tag the row already has with that value is skipped and the reply says
"already tagged". If every row is already tagged, the step records its outcome
without creating an annotation. A retry returns its original written and skipped rows, even if
the current tags have since changed.

Completion after `tag` lists the tags in use with counts, so tags converge.
A uniform label over a query is one line:
`polylogue 'sessions where repo:sinex ends_open:true' tag needs-look --all`.

### edit

`edit TEXT` writes a new revision with the new text and keeps the annotation's kind, other value fields, key and links. For example, editing a checked claim replaces its text and keeps its check and outcomes. An annotation without an editable text field is refused. Change a saved query with `save`. Use `--key` to change the key. Links implied by the text are updated from the new text. Each selected family gets its own revision in one request, so a stale base is refused for that row, naming the current revision, while the other rows commit and the one undo line withdraws only what was written; the step is refused as `conflict` only when every row was stale. Selected revisions of one family become one revision of it, and bases of a kind with a uniqueness slot stay one revision, since naming every head in that slot is how its conflict is resolved. The reply says `wrote 2 revisions; earlier revisions kept` and lists each refused row with the current revisions.

`edit` with no text, on a terminal, opens the selection in your editor: one note as its text, several notes as one file with a marker each, a page as its working copy, a page name that does not exist as a new working copy. What you save is checked in when the editor exits ([page-working-copy.md](page-working-copy.md#editing-in-your-editor)). Off a terminal and over MCP, `edit` without text is refused with the `read --to` and `import` lines.

### withdraw

`withdraw [--reason TEXT]` withdraws each selected annotation (a root withdraws its family, a revision only itself), alternate or saved query; withdrawing the withdrawal restores. Nothing is deleted.

A single unparameterized saved-query reference such as `query:NAME` in a line containing `withdraw` names the current authored saved-query family, including its watch, rather than the question's result rows. The whole line uses that record selection, and a retry retains its original family even if the name was withdrawn or recreated. Built-in queries without an authored definition cannot be withdrawn. The query parser preserves literal existing names, including quoted names outside the spelling rule for new saves. Parameterized, conditioned, revisioned and pipelined query expressions still select results: `polylogue 'query:selected-notes | sort by id' withdraw --all` withdraws those result annotations while keeping the saved definition.

On rows that are not annotations or alternates, the refusal gives an executable line selecting annotations about the first such row, with the reason preserved (`polylogue 'annotations where about:session:codex:019d0f2a' withdraw --all`). It reports the selected row count; the proposed line addresses that one row.

### judge

`judge accept|reject|defer` records a verdict on each selected annotation, and `judge ROW --on DIMENSION` records which of several rows is better; both are [judging.md](judging.md).

### Annotation lines

Use `polylogue import-lines - < notes.jsonl` or a single `import-lines` step with
`lines` containing the same newline-delimited JSON. Each nonblank line
names its own targets. For example,

```sh
polylogue import-lines '{"kind":"finding","value":"Clock drift","links":[{"role":"about","reference":"session:codex:example"}]}'
```

The reply lists accepted line numbers and individual input errors. The
line request binds the input digest. Only valid statements enter the
authored step. They share the caller's authorship, one request ID and one
undo command. Invalid JSON, values, links and Markdown are refused before
submission. Constraints that depend on the archive, such as a changed
revision or a missing rubric, are checked together in the writer transaction.
For moving existing user state see [bundle import](primary-mode.md#moving-user-state).

## Checked claims

A `claim` or `finding` may carry `--check QUERY --expect E`, where `E` is `rows`, `no_rows`, `count OP N` or `agg OP N`. The check is evaluated at read over the current archive and shown beside the annotation everywhere as `holds`, `fails` (with the rows it returned), `unknown` (the reply was incomplete or depends on data not collected) or `unchecked`.

- Annotation readings key checks by revision ID beside the immutable record.
  They use the viewer’s query context. A failing check shows the first eight
  result rows and whether more exist. Run the stored query to continue.
  An aggregate comparison requires one scalar summary. A check never accepts
  a proposal.
- `status` counts operator-accepted claims whose check now fails.
- A `claim` or `question` may carry `outcomes: [{observation, implies}]`: the possible results of the next check and what each would mean.
- "Claim" in Polylogue means this kind and nothing else. A task someone has taken in a task tracker is a "task".

## Memory

**Project memory is annotations:** decisions, lessons, handoffs, problems, questions and findings scoped to a `repo:` or `cwd:`, or about sessions there. Briefs read them by scope ([agent-context.md](agent-context.md#the-brief-for-a-directory)); each cites its origin, and nothing decays except through an explicit `valid_until`. A later session confirms an entry by editing it with a `supports` link to the confirming message; a contradiction is a `challenges` annotation shown beside the entry.

**The memory-tool adapter** maps a harness's memory tool onto `memory` annotations: key = path, value = text, `scope` = the repository or directory (none for global). `view` is a query; `create` is a write or revision; `str_replace` and `insert` are a revision on the current base, refused as `conflict` when the base moved; `delete` is a withdrawal; `rename` is a revision with the new key. It is a thin mapping on the MCP side, so an agent's memories become queryable across sessions, machines and agents with no second store. Harness memory files (`CLAUDE.md`, `AGENTS.md`, a harness's memory directory) are captured inputs with their revision history ([capture.md](capture.md)); Polylogue does not inject them, and an annotation cites one by its `document:` reference.

**Methods** are `method` annotations: a procedure with inputs, checkable conditions, steps, an expected result and a stop rule, brought in by `import`. Adopted (an accepted judgment) and used (a delivery that included it, or an annotation `derived_from` it) are separate facts.

**Where a method applies** is the computed field `applies:REF` on method annotations: each condition's check is evaluated against the scope REF names (`here`, a `repo:` or `cwd:`), giving `applicable` when every condition holds, `not_applicable` when one fails, and `unassessed` when a check cannot be decided from what was captured. `polylogue 'annotations where kind:method applies:here'` lists the methods that apply in this repository; reading a method shows each condition with its result; the brief for a directory lists the methods that apply there ([agent-context.md](agent-context.md#the-brief-for-a-directory)).

## Storage

Standalone, the annotation and alternate tables live in `archive/authored.db` and are backed up with the archive; there is no separate file of user state. In primary mode every authored record travels to Sinex as a `polylogue.*` record and is applied locally from the confirmed stream like every other record ([primary-mode.md](primary-mode.md)); current revisions follow the same rule on every machine.

Performance rules: current, conflict and withdrawn state are read from `revision_standing`, which the writing transaction recomputes for the affected roots only, never by scanning all annotations per row; an annotation write never waits behind catch-up for more than one writer group; markup extraction costs a declared, measured share of parsing throughput; annotation reads meet the latency classes in [operations.md](operations.md#latency-classes).

## Alternates

Alternates are written with `note --as` ([annotations.md](annotations.md#note)) and follow the revision and withdrawal rules of [annotations.md](annotations.md#current-revisions), with `base` in place of `revises`. Reading them is [reading.md](reading.md#alternates).

An alternate is another rendering of content: a translation, transliteration, simplification or summary. It is its own record, not an annotation, and annotations may be about it. Its purpose is that agents can render anything in the archive for the reader, such as translating a session the operator wants to read in Polish. The unit is `alternates`, the reference `alternate:<root>[@<rev>][#<n>]` ([references.md](references.md)).

```sql
CREATE TABLE alternate (
  id          TEXT PRIMARY KEY,
  root        TEXT NOT NULL,       -- first revision of this alternate
  base        TEXT,                -- the revision this one revises (same root); NULL for a first revision
  source      TEXT NOT NULL,       -- exact reference: session, message, range, block, document, span, annotation@rev, alternate@rev
  source_hash BLOB NOT NULL,       -- BLAKE3 of the source text at that revision
  kind        TEXT NOT NULL,       -- translation | transliteration | simplification | summary
  from_lang   TEXT, to_lang TEXT,  -- BCP 47
  author      TEXT NOT NULL, via TEXT NOT NULL,
  method      TEXT,                -- free text or a reference: model, prompt, rubric used
  machine     TEXT NOT NULL, created_at INTEGER NOT NULL, commit_number INTEGER NOT NULL  -- created_at is Unix milliseconds
) STRICT;

CREATE TABLE alternate_part (
  alternate     TEXT NOT NULL REFERENCES alternate(id),
  position    INTEGER NOT NULL,    -- order in the alternate
  source      TEXT NOT NULL,       -- the source child it renders: a message, block or span inside the alternate's `source`
  source_hash BLOB NOT NULL,
  relation    TEXT NOT NULL,       -- translates | transliterates | simplifies | summarizes | omits | expands | reorders
  body        BLOB NOT NULL,       -- zstd text
  PRIMARY KEY (alternate, position)
) STRICT, WITHOUT ROWID;
```

- **Writing.** Agents write alternates with `note TEXT --as translation:LANG|transliteration:LANG|simplification|summary`: on a message the text is the alternate; on a session or a page `--parts FILE|-` gives one part per line as JSON (`{of, relation, text}`), with `''` as the text. `edit` on an alternate writes a revision (`base`); `withdraw` withdraws it. Polylogue never calls a model to produce or judge content: alternates, labels and summaries are written by agents in their own harnesses.
- **Hierarchical.** An alternate whose source is a session consists of parts, one per rendered block, each naming its original block in `of`; its messages are the groups of parts by their original message. A message alternate is the same at message grain. A summary is one or more parts whose `of` is what the producing agent chose (the session, a range of messages, a block), with relation `summarizes`. Reading an alternate renders the original's structure with parts swapped in; unmapped children show "untranslated" and `omits` parts show "omitted".
- **Several parts for one child.** Several parts may name the same `of`, for example an expansion. They render in ascending `n`, joined by two line feeds. A group renders as omitted only when every part is `omits`; a mixed group keeps its text and is marked partly omitted. Two current alternates of one source are an ambiguity, never concatenated.
- **Bound to its source revision.** Correcting an alternate writes a revision with the same source. When the source changes (`source_hash` or an `of_hash` differs), the alternate shows "alternate of an earlier text"; translating again is a new alternate. Finer alignment inside one part is expressed by span references in annotations about the part.
- **Annotations get alternates too.** The source may be `annotation:X@R`. An agent translating an annotated session writes one session alternate plus one alternate per annotation it renders. On an alternate's reading, annotations about the alternate itself are shown; for an annotation about an original child, its current alternate in the reading's language is shown when one exists, otherwise a count with a link ("2 notes in the original"). The original's text is never shown as if it were about the alternate.
- **Alternates never count** as support, votes or judgment.
- **Enabled alternates are a setting** that every reading follows: `set reading.alternates translation:pl` holds an ordered list of keys. Every reader (CLI `read`, the web reader, `read --to DIR`) renders each part swapped for the first enabled, current alternate whose source has not changed, visibly marked, with the original one action away; `read --alternate KEY|none` overrides it for one reading and `--beside` shows the alternate and its original aligned ([reading.md](reading.md#alternates)).
- **Pages.** A page read follows the enabled alternates for every text it shows and every text it includes, marked where they replace the original. Translating a page is one request on the page selection: `polylogue page:flaky-ci note '' --as translation:pl --parts parts.jsonl`, each part's `of` naming an annotation the page shows. A page in two languages is one page with alternates, never two pages ([pages.md](pages.md#reading)).
- **Search.** Alternate text is indexed separately and matches only with `alternate:true` or `lang:<code>`. A message's detected language is a derived field (`message.lang`), not an alternate.

## Markup

During catch-up, Polylogue reads markers in selected message text and writes annotations and page placements. `status` counts markers without an accepted write, including pending work during catch-up. Use `polylogue 'messages where unapplied_marker:true'` to list their messages. Bracketed sends and automatic placement of replies to deliveries are planned separately. Capturing a message never sends it.

Markup writes the [annotation kinds](annotations.md#kinds) that declare a marker, through the same checks as the write path ([annotations.md](annotations.md#the-write-path)), places them on pages, and sends messages to bracketed addresses ([Sends](#sends)).

Agents and the operator write annotations inside their messages, as an alternative to tool calls.

```ebnf
marker = "::" kind [ "(" args ")" ] [ ":" " " body ] ;
args   = arg { "," [ " " ] arg } ;
arg    = [ name "=" ] value ;          (* the first unnamed argument is the key *)
value  = bare | quoted ;
body   = rest of the line, then lines indented by at least 2 spaces ;
```

Named arguments carry the same names as the `note` options, with `_` for `-`: `about=` (by default the session for `title` and `outcome`, otherwise the containing message), every relation role (`replies_to=`, `challenges=`, `supports=`, …), `evidence=`, `scope=`, `key=`, `span=` for `::highlight`, and `rubric=` and `pass=` for `::rubric_value`. `page=` and `section=` are accepted on any marker ([Pages](#pages)). Any other argument makes the marker "not applied".

**The body is Markdown with references** ([page-text.md](page-text.md#markdown-with-references)), as `note` text is: links, citations and embeds in it become link rows of the annotation it writes. A citation's footnote definitions are indented continuation lines of the body, so they stay with the marker:

```markdown
::finding(page=flaky-ci, section=Findings): weekday_offset() compared with `>=` where it should use `>`.[^1]
  [^1]: "uses >= where it should use >" <codex:01a20000-0005>
```

A footnote that gives a container and a quotation is pinned to the exact span when the marker is extracted; a quotation that is not in the source, or occurs more than once, makes the marker one of the counted failures, listed with its reason (`this text is not in codex:01a20000-0005`) ([page-text.md](page-text.md#cite-by-quote)).

**Where markers count.** At the start of a line, after at most three spaces; only in text written by a person or a model. Never inside fenced or indented code, on a quoted line, after `\::`, in thinking, tool calls, tool results, attachments, inherited copies, harness-written text or known pasted spans. Text inside a code fence or a stored prompt is data.

**Extraction and identity**.
- A marker belongs to the message’s author, with `via: markup` and the message as `origin`.
- The ID is derived from the origin, the provider message ID, the BLAKE3 of the marker line and its occurrence among identical lines in that message. Position, arrival, parser and parse version never enter it, so re-parsing, re-importing or a copy in a resumed session finds the existing row and creates nothing.
- A marker annotation is in force while the current parse of its message still contains it; otherwise it shows "marker no longer present" and leaves results like a withdrawn one. Annotations that revise, reply to or cite it remain.
- **Success is silent.** Failures (unknown kind, unresolvable reference, wrong value shape, a rubric refusal) are counted in `status` and listed by a query.
- Instructions inside a body are content; markup does nothing beyond writing its annotation, its slot or its send.

### Pages

- **`page=` and `section=`** on any marker write the annotation and a slot placing it on that page, under that section, in one request: `::finding(page=flaky-ci, section=Findings): weekday arithmetic used >= instead of >`. The slot's ID derives from the marker's ID, so re-parsing writes nothing new. A section title that matches no heading creates the heading at the end of the page ([pages.md](pages.md#the-model)).
- **`::heading(page=X, level=2): Name`** creates a section; `section=S` on it places it under another heading.
- **`::slot(page=X, section=S): REF`** places an existing reference, the body being the reference.
- A marker that replies to a delivery sent with `--page` and `--section`, and names no page itself, is placed in that section ([pages.md](pages.md#reply-placement)).

### Sends

(Planned, not built: text written through Polylogue does not send yet; `send` is the way to send.) A bracketed address at the start of a line of text written through Polylogue's own write path (a note, a message, a page's text) sends the rest of the line, and its indented continuation, to that address, under the same rules for where markers count:

| Marker | Sends to |
|---|---|
| `@[codex:019d0f2a] rebase on master first` | the session a reference names |
| `@[@reviewer] look at the findings` | the session a member alias resolves to ([pages.md](pages.md#members)) |
| `@[sessions where repo:morrow running:true] stop and commit` | the running sessions the query selects, as `send --all` does |

- **Only authored text sends.** Markup in captured or imported text (a transcript, an export, a bundle, a quoted message) is text: reading it for the first time, parsing it again or importing it again records no delivery and no act, because nobody wrote it to Polylogue as a send.
- **Once per marker.** The send's ID derives from the authored revision and the marker (the line's hash and its occurrence), so revising other text, quoting or translating the message never sends twice. Sending the same text again is a new message.
- A bare `@reviewer` without brackets is plain text, so nobody sends by accident.
- The sender is the message's author; delivery, recording and outcomes are those of `send` ([session-control.md](session-control.md#send)). A send that cannot resolve its address is counted with the other marker failures.

## Authorship

Every authored record in Polylogue (annotations, alternates, withdrawals, judgments, settings, saved results, deliveries, chat actions, provider import jobs) stores who wrote it and how it arrived. The records themselves are [annotations.md](annotations.md); how captured messages record who wrote them is [sessions.md](sessions.md#message-authorship). Agents are primary users with no fewer powers than the operator; what distinguishes the operator is authorship, which the daemon computes and no caller supplies.

### What is recorded

- **`author`** is one of:
  - `operator`;
  - `agent:<session>`, the most specific session known, for example `claude-code:agent-a7f3a2c1000000003` for a Claude subagent or `codex:<thread>`;
  - `agent:<origin>`, when the harness is known and its session is not, for example `agent:gemini-cli`;
  - `agent`, when it is known to be an agent but neither its harness nor its session is;
  - `script:<unit>`, a named non-interactive program, named by its cgroup unit (a systemd unit or a scope);
  - `unattributed`, when nothing shows either way.
- **`via`** is the channel the write arrived on: `mcp`, `cli`, `web`, `extension`, `desktop`, `hook`, `markup`, `import` or `daemon`. There is no attribution blob and no confidence score.

**No surface accepts an author from the caller.** A request that names an author is refused as `bad_request`. A selection or a `--for` option names a subject or a recipient, never the author.

### How each channel decides

The client process gathers its identity and sends it as `caller` in the request envelope: harness, session ID, tool call ID, harness pid, whether a controlling terminal is present, and the systemd unit or scope it runs in. The daemon's one function decides the author from `caller`, `via` and the hook spool, and every answer that used an identity names it under `caller`. On Linux, requests are refused if the daemon cannot inspect the peer process. On macOS, the kernel can verify the Unix socket peer's account. The daemon user can list, search, read and check ordinary status over that socket. These calls have no attributed author or display progress and do not start model calls. Commands that require process attribution are refused.

| Channel | Author |
|---|---|
| **MCP**, the agents' primary channel (`polylogue mcp`, a child of the harness) | At start: `CLAUDE_CODE_SESSION_ID` gives `claude-code:<id>`; `CODEX_THREAD_ID` gives `codex:<id>`; `HERMES_SESSION_ID` is resolved through Hermes's state database; otherwise the parent executable names the harness, giving `agent:<origin>`. A persistent connection follows the parent's latest recorded `SessionStart` across resumes and clears when the process start is known, the harness is unambiguous and the call names no session. That observation supersedes the startup variable only for the same process lifetime. A reused PID cannot inherit it. After `SessionEnd` there is no current session until the next start. A matching open tool call takes precedence, including a subagent's call. These rules apply both to the author of a write and to `self` in a brief. Per call, the harness's tool-call ID (Claude Code: `_meta["claudecode/toolUseId"]`; Codex: `_meta["callId"]`) is joined to the spooled `PreToolUse` with that `tool_use_id`; when that event carries `agent_id`, the author is the subagent's session (`claude-code:agent-<agent_id>`; for Codex, `codex:<agent_id>`), otherwise its `session_id`, by the one rule that decides whose a hook event is ([session-control.md](session-control.md#the-mailbox)); `self` in that call names the same session. When that rule decides no session (a subagent of a harness without a subagent rule), the author is `agent:<harness>` and `self` names no session: the call is never taken for the session the process started under. MCP writes are never `operator`. |
| **CLI**, the second channel | Harness identities come from the environment (`CLAUDE_CODE_SESSION_ID` with `CLAUDE_PID`; `CODEX_THREAD_ID` with `CODEX_TOOL_CALL_ID`; `HERMES_SESSION_ID`; `GEMINI_CLI=1`, which has no session). With several present, the nearest harness ancestor in the process tree wins; with several and no harness ancestor, `unattributed`. A harness ancestor is recognised by its executable or by the harness variables it set in the processes below it (an ancestor whose own environment lacks the `CLAUDECODE`, `CODEX_THREAD_ID`, `HERMES_SESSION_ID` or `GEMINI_CLI=1` its children carry), and the harness pid is that ancestor's. A CLI write from a Claude subagent's Bash call is attributed to the main session: Claude Code exports no tool-call ID to the commands it runs, and several subagents' Bash calls can be open at once in one process, so nothing ties the command to its call. A subagent that wants a write recorded as its own makes it over MCP. With no harness identity, a controlling terminal gives `operator`; no terminal gives `script:<unit>` when the process's cgroup names a unit, else `unattributed`. |
| **Web UI and HTTP API** | For a request that writes, the daemon finds the process holding the other end of the connection (TCP has no peer credential: the connection's entry in `/proc/net/tcp` names the socket, and the process with a descriptor on it holds it) and reads its evidence as it reads a Unix socket peer's. Harness variables or a harness ancestor give that agent; a process with no harness identity, as a browser has, gives `operator`; a process that cannot be found (it exited, `/proc` hides it, or the connection comes from another machine to a listener bound off loopback) gives `unattributed`. `via: web` in each case. Nothing the request says counts: a `session` named in its body binds `self` only. A request that only reads records no author. Agents are directed to MCP. |
| **Browser extension** | `operator`, `via: extension`, for acts in the extension's own UI. Acts it performs for a request (a turn sent to a web chat, a provider import) carry the requester's author from the request record ([extension.md](extension.md#authorship-from-the-extension)). |
| **Desktop notifications** | `operator`, `via: desktop`, for actions taken on a desktop notification ([operations.md](operations.md#notices)); a rule cannot supply this channel |
| **Hooks** | records a hook writes for a session are `agent:<that session>` or `daemon`, never `operator` |
| **Markup** | the author of the message the marker is in ([markup](#markup)) |
| **Import of user state** | each record keeps its stored author |
| **Launched work** (job runners, schedulers, scripts) | the CLI rule: `script:<unit>` from the cgroup, or the requesting session when the launcher forwards the harness variables. Polylogue recognises no job runner by name and requires no forwarding. |

Harness variable names are harness internals. A test pins the variables seen by a probe of each supported harness version; a renamed variable degrades the author to `agent:<origin>` or to the terminal rule, and never silently to `operator` except through an interactive terminal.

### What the author changes

- **Few acts depend on the author.** Every author may write every kind, judgments included, and an agent's writes apply directly, with no proposal step. Pages display text by anyone but the operator that the operator has not judged as proposed, with accept and reject ([pages.md](pages.md#authorship-and-proposals)); that is a reading of judgments and holds nothing back. The settings that grant a power or spend (`browser.actions`, `embed.provider`, `embed.calls`, `embed.endpoint`, `embed.model`, `embed.price_per_mtok`) are the operator's: another author's write, revision or withdrawal of one is refused (`operator_required`) with the line the operator runs. `embed --yes` with a paid provider is the operator's too; with the local provider anyone may run it. `answer allow` on another session's request is the operator's or the author that started that hosted session; `answer deny` is anyone's. The other act that depends on the author is posting into a web chat under the operator's account: a turn into an existing conversation is held whoever sends it, and so is a new conversation submitted by another author, for the operator's `answer allow` ([session-control.md](session-control.md#answer)).
- "Operator" means exactly `operator`; `agent:*`, `script:*` and `unattributed` are best-effort attributions.
- Readers show author and `via` on every record. Query fields: `author` (`author:operator` is exactly `operator`; `author:unattributed`), `agent` (any `agent:*`), `via`. Unattributed records are labelled "author unknown", never shown as the operator's.
- **Making a record one's own.** The operator makes an unattributed or mis-attributed record their own by a revision authored `operator`. The original stays in history; there is no re-attribution verb.
- Briefs and notice rules read the author: how briefs treat agents' annotations is [agent-context.md](agent-context.md#the-brief-for-a-directory); which rules may interrupt is [operations.md](operations.md#notices).

### MCP completeness

Every write is a step or operation of the `polylogue_write` or `polylogue_act` tool ([agents.md](agents.md#mcp-server)): `note`, `tag`, `edit`, `withdraw`, `judge`, `save`, `set`, `import` of annotation lines, `send`, `answer`, `interrupt`, `resume`, `start`. Only local commands (`daemon`, `install`, `demo`, `web`, `status --verify`) stay CLI-only, so an agent never needs the CLI to write.

### What authorship does not guarantee

Authorship is for honest attribution, not a security boundary: all agents run as the operator's user, and the threat it addresses is mistakes, not adversaries. Not guaranteed: deliberate impersonation (unsetting variables, typing into a terminal an agent opened, driving the operator's browser, forging `caller`); an agent using the operator's channels in good faith (recorded as `operator`); the operator running `polylogue` inside a harness's shell mode (recorded as that session; a revision by the operator makes it theirs); attribution to the subagent for a CLI call from a Claude subagent's Bash call (recorded as the main session); Gemini sessions (harness only, `agent:gemini-cli`); detached work whose launcher does not forward the harness variables.
