# Pages

A page is a named, ordered arrangement of the archive: sections, and under them slots, each holding one thing. A slot holds a paragraph of text, an excerpt of captured text, a live or kept query, or a session, tool call or other record shown as a card. Text is Markdown, and inside it a sentence can link to a reference or cite the exact words it rests on. A page is how the current state of a piece of work reads without scrolling back through transcripts: a project overview, an investigation, a decision record, a guide agents read at session start or a reading list.

People and agents build pages with the same verbs. Pages are optional: someone who never makes one loses nothing but the arrangement, and nothing else in Polylogue needs one. Reading a page never calls a model, so a page costs nothing to read.

This page owns the page model (pages, slots, sections, order, modes, forms), writing and reading pages with the verbs, query cells, authorship and proposals, time, names and renames, finding pages, members and the laws. [page-text.md](page-text.md) owns the text of a page: Markdown with references, links, citations and their checks. [page-working-copy.md](page-working-copy.md) owns the page as one Markdown file: editing it in your editor, check-in and importing Markdown. Designs beyond the build (templates, built-in pages, more forms, inclusions, page diffs, reply placement) are in [unbuilt.md](unbuilt.md#pages).

Everything on a page is an annotation ([annotations.md](annotations.md)); there are no page tables. The units `pages`, `slots` and `links` and their fields are [query.md](query.md#units-and-fields); the views are listed in [reading.md](reading.md#views); the page markers are [annotations.md](annotations.md#pages).

## The model

A page holds references, never copies of captured text. Its content is the archive itself, shown in place, and when a cited source changes the page shows it ([page-text.md](page-text.md#when-a-source-changes)). Every page, slot and shown note is an annotation with revisions and a computed author ([annotations.md](annotations.md#authorship)); nothing on a page is deleted.

### Page

- **The record.** `page` is an annotation keyed by the page's name, with value `{title, layout: linear|board|table, brief: off|contents|full}`. It may carry `scope` links (`repo:`, `cwd:`) that briefs use to find pages for a session. One page is current per name.
- **Names** are lowercase words joined by `-`, with `/` to group names (`morrow/architecture`). The title is free text and is what readers see. A name is resolved when a line is read; stored references hold the root (`page:<root>`), so renaming a page breaks no reference ([Names and renames](#names-and-renames)).
- **`brief`** says how the page enters briefs for its scope: `off`, `contents` (the default: listed with its open items and changes) or `full` (its text, within the brief budget) ([Pages elsewhere](#pages-elsewhere)).
- **Lifecycle.** A page is created, revised and withdrawn. Withdrawing takes it out of listings; every reference to it still resolves, shown as withdrawn; withdrawing the withdrawal restores it, and until then the page takes no writes. Only a current page holds its name. A withdrawn page still resolves by its name while no current page carries it, and the name is free, as a name a page was renamed away from is: `note TITLE --as page` on it makes a new page, and another page may be renamed to it. A withdrawal that would then give one name two current pages is refused, naming the page that holds the name, which is renamed first: restoring a withdrawn page whose name was taken, and withdrawing a rename whose earlier name was taken. `page:<root>@<rev>` names a revision of the page record itself (title, name, layout, brief): reading it shows that revision of the record, says which revision is current, and shows the slots the page places now, since slots have revisions of their own. While two revisions of the record compete, the page itself is refused as `ambiguous`, listing each competing revision, and each of those references reads its revision and names the others.
- **Red links.** A page name not yet created is a waiting reference. A link or slot naming `page:not-yet` shows as a red link and attaches, with no rewrite, when the page is created.

### Slot

`slot` is one placed item: an annotation linked `slot_of page:<root>` with its position and display options. It holds a heading, a live question, a placed reference, a kept result, or an empty stub. The existing annotation format stores a heading in `heading`, a live question in `query`, and a placed reference or kept result in the `about` link. A new slot takes one content source unless it is an empty stub. A stored slot with conflicting sources remains available as authored evidence. Its page shows the reason the body is unsupported, and placement queries count only unambiguous targets.

| Slot | Fields | Holds | Shown as (default form) |
|---|---|---|---|
| text | `about` an authored annotation, form `text` | a note, finding, decision, question, claim … written on or brought to the page | a paragraph in the reading column, with its citations |
| heading | `heading` | a section title | a heading; the section is the heading and what sits under it |
| excerpt | `about` a span, message or block | captured text quoted exactly | a quotation with its source line |
| embed | `about` a session, tool call or any other reference | a thing shown in place | a card |
| live question | `query`: query text, `query:<hash>` or `query:NAME(params)` | a question evaluated using the reader's context | a table |
| kept result | `about` an exact `result:<id>` | previously kept rows, with their accepted query origin | a table, with its run |

- **Writing on a page** writes the note and its slot in one request; the note carries `scope page:<root>`, so the page is its home. A note written elsewhere and placed on a page keeps its home and shows there too.
- **One paragraph, one slot.** A paragraph, list, quotation, table or fenced block is one top-level Markdown element, and a page's prose is a sequence of text slots each holding one element. Each paragraph can then be cited, judged, revised and moved on its own. A note with several elements (a long handoff note placed on a page) stays one slot.
- **Modes.** `current` shows the current revision of what the slot holds, and a waiting reference once it arrives. `fixed` shows exactly the revision in `about` (`annotation:<root>@<rev>`). Captured content has no revisions, so its mode records the writer's intent; it still shows `source changed` when a re-parse changed the cited text.
- **Edits are annotation edits.** Editing the text a slot shows revises that annotation, so it changes on every page that shows it, and the reply says so. Moving a slot revises the slot; removing a slot withdraws the slot only, and what it showed survives. A move and a text edit by two writers both survive, because they touch different roots; two edits of one root on one base are a conflict ([annotations.md](annotations.md#current-revisions)). One annotation can appear on several pages.

### Sections and order

- **The section tree.** A slot's `parent` is the heading slot it sits under, named by its root (`annotation:<root>`); no parent means the top of the page. Renaming a section is one revision of its heading; moving a heading carries its children in order; two sections may share a title without becoming one. Withdrawing a heading withdraws that slot only: what sat under it reads at the top of the page, in its own order, until it is placed elsewhere.
- **Naming a section.** Lines and markers name a section by its heading text (`--section Findings`, `section=Findings`), resolved when written to the current heading slot with that text, case-insensitively. A title that matches no heading creates one at the end of the page, at level 2; two matches are refused `ambiguous`, listing both.
- **Order.** `position` is a fractional key from the common `authored::order`, so inserting between two siblings never rewrites either. Two writers inserting into the same gap get distinct keys; equal keys, which only imports can produce, sort by slot root.

### Forms

A form says how a slot shows what it holds. Each kind of target has a default and a closed set of forms. `save page:NAME --as FORM` sets it. A form that shows part of something says how much it left out.

| Form | For | Shows |
|---|---|---|
| `text` | any target; the default of a note, finding, decision, question or other annotation | its text in the column, with its citations |
| `card` | any target; the default of a session and a tool call | the record framed with its kind, author and state, or its title, origin and time |
| `excerpt` | a message, block or span, and their default | the exact text and a source line |
| `table` | a query or a whole saved result, and their default | the rows |

Any other form is refused as not built.

## Writing

Page work uses the same verbs as everything else. `edit` opens a page in your editor; `save` keeps rows, and a page is one more place to keep them; `note` writes on a page; files go out with `read --format markdown` and in with `import`; the contents is a view. No verb or command group exists for pages alone: every page act is a verb on a `page:` selection.

| To | Line |
|---|---|
| open a page in your editor | `polylogue page:flaky-ci edit` |
| edit one note, or several, in your editor | `polylogue annotation:01JE4K8P edit` · `polylogue 'annotations where kind:lesson repo:here' edit` |
| make a page without the editor | `polylogue page:flaky-ci note 'Why is CI flaky on Fridays?' --as page` |
| put a search hit on it as an excerpt | `polylogue 'next friday'` then `polylogue @2.1 save page:flaky-ci --section Evidence` |
| put rows on it, chosen in the picker | `polylogue 'messages where "flaky" repo:morrow since:7d' pick save page:flaky-ci --section Evidence` |
| put sessions on it as cards | `polylogue @1-6 save page:reading/agents --as card` |
| put a live question on it | `polylogue 'sessions where repo:morrow since:7d' save page:flaky-ci --live --section 'Recent work'` |
| put a saved result on it | `polylogue result:01JD7Q4M save page:report/first-build --fixed --section Results` |
| write a short paragraph on it | `polylogue page:flaky-ci note 'weekday arithmetic used >= instead of >' --as finding --section Findings --evidence span:message:codex:01a20000-0005:msg_01a20000a11#c=88-121` |
| write cited prose from a file | `polylogue page:flaky-ci note - --section Findings` with the Markdown on standard input |
| add a section | `polylogue page:flaky-ci note 'Risks' --as heading` |
| remove a slot (what it showed stays) | `polylogue annotation:<root> withdraw`, the slot's annotation |
| check out and in (agents, scripts) | `polylogue page:flaky-ci read --format markdown > flaky-ci.md` then `polylogue import flaky-ci.md` |

- **`edit`** with no text, on a terminal, writes the selection to a private temporary file as its working copy (a page; one note as its text; several notes as one file), opens `$VISUAL` or `$EDITOR`, and checks the file in when the editor exits. Refused parts reopen with their reasons ([page-working-copy.md](page-working-copy.md#editing-in-your-editor)). With text, `edit` revises each selected annotation as everywhere ([annotations.md](annotations.md#edit)); on a page the text is its new title and `--key` its new name.
- **`note TEXT --as page`** on `page:NAME` writes the page record: TEXT is its title; `--layout linear|board|table`, `--scope REF` and `--brief off|contents|full` set the rest. It creates the page, filling a red link, or revises it.
- **`note` on a page selection** writes on the page when `--section S` names where it goes: the note, which is about the page and has it as its scope, and its slot, in one request, so the undo line withdraws both. Like `save page:NAME`, it makes a page that does not exist, with its name as its title. Whether the page exists is decided when the request is written, not when it was prepared: if another request made a page of that name meanwhile, the placement goes on that page and that page's record stands as its writer left it. A placement never changes a page's title, layout or brief. An append already bound to a root follows it through a rename and fails if it has been withdrawn. The writer checks the current headings and appends after the last sibling in the same transaction. If another writer has just created the page or section, both appends share it. Undo covers only the revisions the append wrote. Without `--section` it writes about the page, which is [discussion](#discussion). `--as heading` writes a heading slot, TEXT being its title, with `--level N` (default 2) and `--section S` for the heading it sits under. `--as member` is [Members](#members).
- **TEXT is Markdown with references.** Links and footnote citations written in a note's text become link rows in the same write; a citation may give a source and a quotation instead of a span, and the write finds the exact span ([page-text.md](page-text.md)). `-` reads the text from standard input.
- **`save page:NAME`** on a selection writes one slot per row. `--as FORM` sets the [form](#forms); `--fixed` shows exact revisions; `--section S` places them; `--live` places the selection's question as one live query slot instead; `--x`, `--y`, `--w` and `--h` give the slot's place in the board layout, in grid cells. `@N.M` selects the `span:` of hit M of row N, so a search hit goes on as an excerpt of exactly the matched text. Each occurrence gets an independent slot, even when the same row already appears in the section. Withdrawing one occurrence leaves the others in place. A page that does not exist is created with its name as its title. The word `page:NAME` after `save` is never a saved query's name, since saved names cannot contain `:` ([saved-queries.md](saved-queries.md#saving-to-a-page)).
- **`withdraw`** on a slot removes it from its page; on the page record it withdraws the page. A slot is an annotation, so a reading names each slot by its annotation's root (`annotation:<root>`), and withdrawing that takes the slot off the page whatever revisions moved it.
- **Agents write the same way**, attributed and reversible like every write; their writes apply directly, and the page marks their text proposed until the operator judges it ([Authorship and proposals](#authorship-and-proposals)). A marker aimed at a page in an agent's own output is placed there ([annotations.md](annotations.md#pages)).

### Discussion

Discussion is annotations about a page that are not placed on it: challenges, caveats, questions and replies. `note` on `page:X` without `--section` (and not `--as heading` or `--as page`) writes about the page and places nothing; `note` on a slot's annotation writes about that note.

- `polylogue page:flaky-ci note 'should this cover Codex too?' --as question`

## Reading

- **`read`** of a page renders it in the linear layout: the header (its name, title, record, layout, brief, number of slots, the position it was read at, whether it was renamed, and what of it awaits review), then headings and slots in order with what each shows in its form. Citations show as footnotes under their slot, and in the typed reply each cited place in a session carries its author, session and time. A statement's record is kept with it: when it was written, a decision's alternatives, constraints and reversal, what supports it as a whole, and its relations. `--at` is the one range a page read takes: other ranges, show and hide words and `--to FILE` are refused as not built.
- **`--view contents`** is the generated contents, an agent's starting point on a page the way `AGENTS.md` is for a repository: each slot with one line (kind, author, title or first line), its review state, its citations and how many of them changed, and the line that reads it. It is computed at each read, never stored or written by hand. Over MCP it is also the resource `polylogue://page/<root>/contents` ([agents.md](agents.md#resources)).
- **`--format markdown`** of a page is its working copy ([page-working-copy.md](page-working-copy.md#the-format)). `--to DIR` writes the page's records as a bundle, which `import` takes into another archive.
- **Paging.** A page reads within its budget like any reading; over MCP a page read pages at 4,000 tokens with a cursor. A cursor resumes a slot or the next one. It outlives writes elsewhere in the archive; a changed slot, a changed annotation in one, or a changed page record requires a fresh read of the page. A page with 50,000 slots pages its contents and its rendering by cursor.

### Layouts

A page's `layout` is `linear`, `board` or `table`, and a slot may carry a place on the board (`x`, `y`, `w`, `h`). Every reading renders the page linearly, slots in tree order under their headings, and returns the places with the slots. The web UI draws the same linear content [by section, by time or as a list](web-views.md#page-pagename); that is a look of the reader, not the page's layout.

## Queries on pages

A query on a page is a slot holding the question as text or a saved query with parameters.

- **A live query cell** visits a bounded preview when its slot is read. The preview carries native row references and reports omitted or incomplete rows. Relative terms such as `repo:here` use the viewer's working directory when supplied. A viewer without that binding sees the reason the query could not run. An explicit repository or directory in the question works across viewers. **Run a fresh search** opens a new listing in the caller's context. Only that explicit listing records a public run.
- **A saved result cell** holds an exact `result:<id>`. Place it with `polylogue result:ID save page:X --fixed`. Its preview and **Open saved result** use the kept values even after the source changes. Keep new values with the ordinary `save` operation, then place that result as another exact reference.
- **Cost and speed.** Only slots reached by the pager resolve their content. A preview has its own row, byte and database-work bounds. A query that needs embeddings reports the unavailable preview. Spending stays an explicit act.
- **Saved queries.** Revising a saved query changes every query cell that names it, as it changes every other use; a cell that must not move names `query:NAME@N` or shows a kept result. `polylogue 'links where target:query:failing'` lists the pages that show it.

## Authorship and proposals

Authorship is computed and shown on every slot ([annotations.md](annotations.md#authorship)). Agents may write anything the operator may; their writes apply directly, nothing waits for a judgment, and a judgment is never a gate. What a page adds is a display of what the operator has not yet shaped:

- **Proposed.** A text slot whose current revision is authored by anyone but the operator and has no judgment from the operator renders **proposed**: a dashed rule, the author badge, **accept** (`judge accept` on that revision), **reject** (`judge reject`) and **edit** (an operator revision, which makes the text his; the agent's stays in history). This includes text the operator asked an agent to write: his judgment, not his request, is the record of acceptance.
- **Tracked change.** When an earlier revision of the same annotation was accepted and the current one is proposed, the page shows the accepted text with the proposed change as an inline word diff, with accept and reject beside it. Briefs carry the accepted text and count the proposals. This is a reading of existing judgments, not a second current revision: the current revision is still the newest, and queries see it.
- **Rejected** text folds to one line (`rejected by operator · show`) and stays in history and in `withdrawn:false` queries; withdrawing it is a separate act.

## Time and checkpoints

Every slot and every shown annotation has its own revisions; a page's history is computed from them, never stored.

- **`--at TIME|POSITION`** renders the page from the revisions current then: the page record, its slots and the revision each `current` slot showed, read from the revision links written by that position. Notes, judgments and pages are read at a past position the same way. A position is exact on one archive; a time uses each writer's clock, so across machines it is approximate and says so. The read names its position in the header (`at`). Captured text has no revisions, so a citation's state is checked against the text the index holds now. One slot's history is `annotation:<root> read`.
- **Versions.** A version of a page is the page at a position: `polylogue page:flaky-ci read --at POSITION` reads it again, and a finding can rest on that line. No checkpoint is stored; a kept query slot keeps its own rows.

## Names and renames

- **One name per page.** Renaming is a revision of the page record with a new key: revise the record with `--key`, its text being the title (`polylogue page:old-name edit 'Why is CI flaky on Fridays?' --key flaky-ci`); without text the title stays. `note TITLE --as page` on a new name is never a rename; it makes a second page.
- **Old names keep working.** A name that a page carried in an earlier revision, and that no current page carries, resolves to that page, and the reply says `page:old-name was renamed to page:flaky-ci`. This is the name's history, not an alias: there is no second name per page.
- **Namespaces.** `/` groups names for listing; it carries no access rule and no inheritance (`polylogue 'pages where name ^ "morrow/"'`).
- **Categories** are tags on pages; a category's index is a query: `polylogue page:flaky-ci tag topic:parsing`, `polylogue 'annotations where kind:tag key:topic value:parsing'`.

## Finding pages

| To | Line |
|---|---|
| list pages | `polylogue pages` |
| pages that mention words, in titles or in the text they show | `polylogue 'pages where "zone change"'` |
| what links to or places a page or anything else | `polylogue 'links where target:page:flaky-ci'` · `polylogue 'pages where shows:codex:019d0f2a'` |

## Pages elsewhere

- **Briefs.** `polylogue page:NAME brief` is the page as a brief. Pages in a session's scope enter its session-start brief by their `brief` setting: `full` pages as their text, `contents` pages listed with their open items, changed sources and changes since that session last looked, `off` pages not at all ([agent-context.md](agent-context.md#pages-here)). Briefs carry accepted text and count the proposals.
- **Agents.** An agent uses a page when the page is in its scope or named to it (in a send, a brief or the task it was given). It writes with the same steps as everything else (`note` with Markdown text and `section`; `save` with `name: "page:X"`, `section` and `as`; `import` of a working copy it wrote with its file tools), drafts by citing what it relies on, and sees its text proposed until judged ([agents.md](agents.md)). `polylogue://page/<root>/contents` is its starting point on any page.
- **Queries.** The units `pages`, `slots` and `links` list pages, their slots and every reference written in text or placed ([query.md](query.md#units-and-fields)).
- **Markup.** `page=` and `section=` on any marker write the annotation and its slot in one request; `::heading` and `::slot` place sections and references; a marker's body is Markdown with references, its footnote definitions as indented continuation lines ([annotations.md](annotations.md#pages)).

## Members

A **member** is an alias for a session: a `member` annotation whose key is the alias, `about` the session. A member may also be stored with a `member_of page:<root>` link, and is then an alias on that page; without one it is a global alias.

- `polylogue codex:019d0f2a note reviewer --as member` names the session `@reviewer`; the note's text is the alias, so aliases stay keys.
- **`@reviewer` is a selection** ([interfaces.md](interfaces.md#the-first-word)): it resolves to the global member of that alias, else to the one page member of it; several page members with one alias and no global one are refused `ambiguous`, listing their sessions. In a bracketed send written by a session that is itself a member of pages, those pages' members are tried first ([annotations.md](annotations.md#sends)).
- **An alias follows the session's successor.** It resolves to the newest session reached from its session through `continuation` and `resume` links, never across a fork ([sessions.md](sessions.md#session-links)), at the moment something is sent. Rebinding the alias later never changes the recipient of an earlier send.

## Speed

Budgets of page operations on a warm daemon, at the 95th percentile, beside the classes of [operations.md](operations.md#latency-classes):

| Operation | Budget | How |
|---|---|---|
| contents view of a 300-slot page | 50 ms | one range read of the page's `slot_of` links, the in-memory map of current revisions, one batched title read per kind |
| page open to first paint, 300 slots, 60 citations | 150 ms | the same, plus batched text reads of the cited and excerpted messages, from which citation states are computed; query cells stream in after |
| a paragraph write with five references | 30 ms to commit | the text is parsed and its link rows written in the write's transaction |
| cite by quote within one session | 100 ms | the session's text index narrows to candidate messages, then an exact match over their text |
| check-in of a 300-slot working copy with 20 changed elements | 500 ms | parse, compare with `base` by slot ID, one request with numbered writes |
| a marker with `page=` during ingest | 1 ms | the page's heading map in memory |

Nothing is hashed on a read except the cited spans themselves, and no citation state is stored.

## Laws

Each law is a property with a test on the Morrow archive through the real daemon.

| Law | Property |
|---|---|
| page-holds-references | an investigation with a message slot, a saved result, a live query and a `::finding(page=…, section=Findings)` marker stores one page record, heading slots, slots and the finding, and no copy of the quoted message text |
| pages-optional | with no page in the archive every other behaviour is unchanged, the brief has no "Pages here" block, and the index has no table or index for pages alone |
| slot-edits | moving a slot writes one slot revision; removing the Evidence slot keeps the annotation it showed; editing a note through one page changes it on every page that shows it |
| section-tree | renaming a section writes one revision; moving a heading carries its children in order |
| section-on-demand | `::finding(page=X, section=Nope)` creates heading `Nope` at the end of X and places the finding under it; a second marker with `section=nope` reuses it |
| order-stable | a thousand random concurrent inserts from two writers, including into one gap, give a total order and rewrite no existing slot's position |
| contents-generated | `--view contents` lists every slot with its reference and one line, changes when a slot is added, ends with the position, and is never stored |
| page-as-of | `read --at` a position before the finding shows Findings empty; `--at TIME` is labelled approximate when records from two machines are involved |
| page-version | `page:X read --at POSITION` reproduces the page as it stood after later edits to its slots and notes, and nothing about the version is stored |
| rename-keeps-references | renaming a page leaves every stored `page:` reference and slot resolving to it |
| rename-redirects | a page's earlier name resolves to it with `renamed to` |
| red-link | a slot showing `page:not-yet` is waiting, and attaches when that page is created, with no rewrite |
| discussion-not-placed | `note` on `page:X` without `--section` writes about the page and places nothing |
| proposal-tracked-change | an agent revision of an accepted paragraph renders as a tracked change over the accepted text; accepting it renders plain |
| alias-follows-successor | an alias whose session was resumed resolves to the resumed session, never across a fork; an earlier send keeps its recipient |
| same-on-every-surface | each page write through the CLI, MCP and markup produces the same records apart from `via` |

The laws of page text are in [page-text.md](page-text.md#laws); those of the working copy and the editor in [page-working-copy.md](page-working-copy.md#laws).
