# Architecture

Polylogue is an archive and web UI for AI work. This page says what it is
for, the principles every area follows, the words with a fixed meaning, the
two modes it runs in, how data flows from a file on disk to a reply, where it
is stored, what a stop can leave behind, what the path from stored bytes to
index rows guarantees, and how configuration and time reach the code. Each
area's behaviour is on its own page (see the [index](README.md)); the crates
and how to build them are in [`AGENTS.md`](../AGENTS.md).

## Purpose and users

Polylogue captures every session its user has with AI tools (coding agents
such as Claude Code, Codex and Gemini CLI; web chats such as ChatGPT and
claude.ai; AI Studio), keeps the original bytes, parses them into one model of
sessions and their lineage, and lets people and agents search, read, measure
and annotate that history. On top of the parsed sessions it holds what its
users author about them: notes, tags, judgments, claims, saved queries,
watches and saved results.

It has two kinds of users with the same powers:
- **the operator**, the person whose sessions these are, who works mostly in
  the web UI and the CLI;
- **agents**, who work mostly through MCP and the CLI, start every session
  with a brief from the archive, and write into it as they work.

## Principles

**The archive keeps the original inputs, and holds what cannot be
recomputed.** Every revision of every captured file, export and tool database
is stored as bytes; everything parsed from them is an index that can be built
again by reading the bytes. Exports and compressed rollouts keep their
decoded member bytes and a record of the container. A file a tool later
deletes or rewrites stays in the archive.

**Agents are primary users.** Agents get every power the operator has: every
command, every kind of authored record, every setting. What distinguishes the
operator is authorship, which the daemon computes from the channel a write
arrives on and which no caller supplies ([authorship](annotations.md#authorship)).

**Valid input is never refused or truncated for size.** Page sizes are
defaults, transfer units continue, and memory is bounded by streaming and
read-ahead rather than by caps on what may be stored or asked for. A query
that runs past its deadline names a narrower query and the same command with
the deadline lifted ([deadlines](query.md#deadlines)).

**Invariants, not repair.** A stop at any instant leaves only states that the
open path treats as normal ([durability](#durability)). Reads of content-addressed
bytes check their hashes as they read. An index can be rebuilt from the archive
while the installed index serves.

**Overlap everything.** No stage waits on another that has nothing to do with
its data. Whatever can be done for one input alone is done on every core at
once, and the serial work only commits ([pipeline](#pipeline)).

**One path.** Each index takes in pending chains newest first with the same
parser and writer. The result does not depend on the order in which inputs
arrived or how many times their bytes were read ([one path](#one-path)).

**Configuration only where the choice is open.** A behaviour with a dominant
option is not configurable. Polylogue reads each tool's data where the tool
writes it, and recognises inputs by their declared structure; there are no
custom roots and no guessing ([capture](capture.md)).

**Polylogue's concepts are its own.** Sessions, lineage, annotations and
measures are Polylogue's. Code is shared with Sinex only where the mechanics
are identical (bytes and segments, the query grammar, the operation and failure
types, the web shell, notices), and neither product's concepts are bent to fit
the other's.

## Terms

These words have one meaning everywhere in Polylogue. Every other word is used
in its ordinary sense and explained where it is used.

- **Archive**: the files that cannot be rebuilt: `archive/inputs.db`, `authored.db`, `queries.db`, `vectors.db` and the segment files ([stores](#stores)).
- **Index**: `index/index.db`, its content file ([archive](archive.md#content)) and its search files: everything parsed and derived, rebuilt from the archive ([stores](#stores)).
- **Segment**: an append-only file of compressed frames holding blobs ([archive](archive.md#stored-inputs)).
- **Blob**: bytes stored once under their hash ([archive](archive.md#stored-inputs)).
- **Input**: one file as Polylogue tracks it: one location's history, or one imported file ([archive](archive.md#stored-inputs)).
- **Revision**: one distinct content of an input; an annotation's versions are "annotation revisions" ([archive](archive.md#stored-inputs)).
- **Chain**: revisions of an input where each appends to the one before ([archive](archive.md#stored-inputs)).
- **Extent**: a range of a blob placed at an offset in a chain ([archive](archive.md#stored-inputs)).
- **Observation**: one time a file was found at a path; a file that disappears is an observation, never a deletion ([archive](archive.md#stored-inputs)).
- **Origin**: the tool, export or site a file comes from (`claude-code`, `chatgpt`) ([capture](capture.md)).
- **Harness**: the program that runs a model and writes session files (Claude Code, Codex) ([capture](capture.md)).
- **Route**: one way a conversation reached the archive (`live`, `capture`, `export`, ...) ([sessions](sessions.md#one-conversation-through-several-routes)).
- **Parse**: what a parser, at its parser version, makes of one chain ([archive](archive.md#parses)).
- **Chain state**: no parse yet, parsed to a length, or failed with a reason; a chain whose state differs from its stored length or parser version is pending ([archive](archive.md#parser-versions)).
- **Catch-up**: parsing pending chains into the serving index, newest first ([one path](#one-path)).
- **Rebuilding the index**: catch-up started from an empty index, or from an emptied table group ([index groups](#the-indexs-table-groups)).
- **Logical session**: a session together with its forks, spawns, continuations and resumes; the default unit ([sessions](sessions.md#logical-sessions)).
- **Reference**: a name for exactly one thing (`session:codex:…`, `query:NAME`) ([references](references.md)).
- **Selection**: the first argument of a line: a query in quotes, a reference, a row number or a saved name ([query](query.md)).
- **Unit**: what a query's rows are (`sessions`, `messages`, `tool_calls`, ...) ([query](query.md)).
- **Saved query** and **saved result**: a query kept under a name and re-run on use; the rows of one run kept as they were (`result:<id>`) ([saved queries](saved-queries.md)).
- **Annotation**: anything a person or agent wrote about the archive: notes, tags, judgments, settings ([annotations](annotations.md)).
- **Page** and **slot**: a named arrangement of the archive, and one placed item on it ([pages](pages.md)).
- **Brief**: context packaged under a token budget for an agent ([agent context](agent-context.md)).

The Morrow example archive and goldens are defined in [testing](testing.md#test-data); the
words of Polylogue on Sinex are defined in [primary mode](primary-mode.md).

## Modes

**Standalone**: Polylogue alone, on SQLite and its own segment files. It is a
complete product: capture, archive, index, authored records, every surface.

**Primary** (not built): Polylogue on Sinex. Polylogue keeps the same archive
files and the same index, written by the same code. Three parts are added
beside them: its bytes are handed to Sinex's store and read from there, so
they exist once; its archive rows are shipped to Sinex in commit order and can
be restored from it; and one reader of Sinex's committed log applies what
other hosts recorded and what Sinex's lifecycle decided. Every operation is
the same in both modes; what differs is listed in
[primary-mode.md](primary-mode.md#the-rule). This build refuses to start in
primary mode.

## Data flow

1. **Capture.** The daemon watches each tool's own locations, reads the
   browser extension's captures and hook events as they arrive, and takes
   exports when a user runs `polylogue import PATH`
   ([capture](capture.md), [extension](extension.md)).
2. **Store.** Each new revision of an input is hashed and compressed, and
   its bytes are stored: appended to a segment, synced, and recorded as
   blobs. Its extents and the input's revision and chain rows then commit
   together to `inputs.db` ([archive](archive.md#stored-inputs)); nothing
   parsed from those bytes reaches the index before that commit.
3. **Parse.** A per-origin parser reads each pending chain into a parse:
   the sessions, messages, blocks, tool calls and attachments its records
   state ([archive](archive.md#parsing)).
   Capture commits what it observed without reading parse state, and tells
   catch-up nothing but that the archive committed. Catch-up reads only
   stored bytes, so a file that is gone, moved or being rewritten is parsed
   the same. What is pending is the difference between the archive's chains
   and the index's chain states, read again whenever it is needed; nothing
   else records it, so a stop at any point loses no work. One chain of an
   input is parsed at a time in each index.
4. **Compose and summarize.** A session's rows are composed from every parse
   that states it ([sessions](sessions.md)), and its session summary (counts,
   spans, titles, transcript lines) is computed from those rows
   ([measures](measures.md#rules)).
5. **Serve.** The daemon serves the CLI, MCP, HTTP and the web UI from one
   operation table ([interfaces](interfaces.md#operation-table)). Queries
   compile to a plan the store executes; every run is recorded
   ([saved queries](saved-queries.md#query-objects)).
6. **Author.** Users and agents write annotations (notes, tags, judgments,
   saved queries, settings) and alternates through one write path
   ([annotations](annotations.md#the-write-path)).

The daemon is the only process that opens the archive. It holds the archive
lock, runs the writers (one per archive file, and the index writer) and serves
every client over its socket; a command that needs the archive with no daemon
running fails with `not_running`, naming the archive and `polylogue daemon`
([exit codes](interfaces.md#exit-codes)).

Between requests the daemon keeps the sessions most likely to be read next
prepared in memory, within a byte budget; a request uses a prepared session
only at the version its own read sees, so preparation changes how fast a read
answers and never what it answers ([the daemon's cache](operations.md#the-daemons-cache)).

## Stores

An archive home (`$XDG_DATA_HOME/polylogue`, or the configured archive path)
holds three directories, the run state, the tool-database comparison cache and the lock:

| Path | Holds | Can be rebuilt from |
|---|---|---|
| `archive/` | everything that cannot be recomputed: `archive.json` (the archive's identity, mode and the format of each file), `inputs.db`, `authored.db`, `queries.db`, `vectors.db`, and `segments/` | nothing: it is the source |
| `index/` | `index.db` and the generation it selects, containing the catalog, content and full-text files; `vectors/`, the compact search form of the stored vectors | the archive |
| `scratch/` | work files: prepared encodings before they are stored (`staging/`), an export's scan while it is parsed | nothing needed; emptied at open |
| `run-state.json` | what the daemon saw of the files in its runs: the last count of stored files by state, which replies show as from the previous run until this run has counted, and each machine's last completed walk of its watched folders | the next count and walk; neither is a function of the archive, so neither is in the index. A missing or damaged file reads as empty, and a backup of `archive/` does not hold it |
| `tool-database-comparison.db` | for each tool-database input, what its newest stored dump states (the header, and each row's key and hash), stamped with the stored revision it was built from ([capture](capture.md#tool-databases)) | the archive, one replay of each database's stored dump at that database's next read. Deleting it is always safe, while the daemon runs too; it is run state, not archive content, and a backup or copy of `archive/` does not hold it |
| `lock` | the daemon's pid, under an exclusive file lock | — |

A backup is `archive/`. Deleting `index/` while the daemon is stopped is how
the index is rebuilt from nothing. `scratch/` may be deleted at any time while
the daemon is stopped. Runtime files (the socket, web tokens, hosted-session
records) live in `$XDG_RUNTIME_DIR/polylogue/<archive key>/`, where the archive
key is the first 12 hex digits of BLAKE3 over the home's resolved path
([installing](installing.md#several-archives-and-machines)).

The archive files, each written by exactly one writer
([archive](archive.md#the-archive-files)):

| File | Holds | Writer |
|---|---|---|
| `segments/NNNNNNNN.seg` | the bytes of every input revision, as content-addressed blobs in seekable zstd frames; a new segment starts after about 4 GiB | the inputs writer |
| `inputs.db` | the capture record: segments and blobs, inputs, revisions, chains, extents, observations, container members, machines | the inputs writer |
| `authored.db` | everything people and agents wrote: requests, annotations and their links, alternates, saved results, deliveries, notices, chat actions and import jobs | the authored writer |
| `queries.db` | query objects, their dependencies, and every query run | the query writer |
| `vectors.db` | paid embedding vectors, the texts a provider refused and the requests sent to paid providers | the vector writer |

Each archive file has its own commit counter (meta `commit_number`), raised
once by each committed transaction; every row records the number of the
transaction that wrote it. No transaction writes two files. Where one action
writes several files in turn (a bundle import, a saved query), each step is
idempotent and a stop between steps leaves a state the next start completes
([durability](#durability)).

The index (`index/index.db`) is one SQLite file, so that a chain's parse rows,
the session rows composed from them, the texts they name and the chain's
state commit in one transaction. Its tables are in groups, each with its own
identity, so a release that changes one group recomputes that group alone
([index groups](#the-indexs-table-groups)). The full-text files beside it are
named by the index and replaced with it.

The index retains the statements each parse made about a message or event,
including their source positions. The selection names the winning statement
and any other statements supplying individual fields. Physical placement
is independent of the selected body. Replacing a parse removes its claims
and recomputes the affected selections ([composition](#composition)).

The segment container, blob hashing and member access are the common
[`hashed-blobs`](https://github.com/Sinity/polylogue-sinex-common/blob/master/crates/hashed-blobs/README.md)
crate. In primary mode (not built) the stores are the same except for the
bytes, which live in Sinex's store, with a holding directory on the host for
bytes Sinex has not acknowledged yet ([primary mode](primary-mode.md#local-state)).

## Durability

Writes reach disk in one order:

1. The inputs writer takes a bounded group of queued submissions. It stops
   taking more when the queue is empty, the group reaches 64 MiB or a live
   submission joins it. It appends the new bodies and syncs the segments
   before committing any references to those bytes.
2. One `inputs.db` transaction records the synced blobs, the committed
   segment lengths and the accepted sources. A savepoint protects each
   source unit. Refusing a unit leaves its synced blobs in the catalog and
   rolls back all of that unit's source rows. A successful receipt identifies
   the committed original independently of any serving index.
   Authored facts and query definitions commit on their respective writers.
3. `index.db` commits a parse's rows, read from bytes `inputs.db` already
   names, together with the state of the chain they were read from, the
   session rows they change, and the `inputs.db` commit number the index has
   taken in.
4. Source cursors (how far a growing file has been read) are kept only for
   committed bytes.

Three invariants hold at every commit. No row of the archive names bytes that
are not durable, and no store returns before `inputs.db` knows its blob. Every
parse in the index is the parse of its chain's bytes up to the length its
state names. A session's rows equal the composition of the parses present
([composition](#composition)).

A stop at any instant, a crash or a kill, leaves at most these states, and
the normal start continues from each:

| Left by a stop | The start |
|---|---|
| a segment tail past the last recorded blob | cuts it when the segment opens; a segment holding more than that tail past the length `inputs.db` names means `inputs.db` is older than its segment (put back from a copy), and the open stops, naming both lengths, without cutting anything ([operations](operations.md#restoring-one-archive-file)) |
| a blob recorded that no extent cites yet | keeps it: the resumed store finds the blob and does not store it again |
| the archive ahead of the index: a chain stored further than its parse, or archive rows the index has not taken in | catch-up parses on from where each parse ends; a parse is a function of the bytes, so the rows are those an uninterrupted run would have written |
| sessions waiting for their session summary, texts waiting for their search entries | the summary worker and the search writer continue, newest first |
| a source cursor behind its committed bytes | re-reads and finds the bytes already stored |
| one step of a multi-file action done, the next not (a bundle's records partly restored, a query object no request cites yet) | the next start repeats the action; each step finds what it already wrote and writes nothing twice |
| an export's parse between deliveries | the scan is repeated and deliveries continue after the last committed one |
| a table group being recomputed | the recompute continues where its committed rows end, newest first |

Nothing is saved only so that work can be resumed: work commits in small
steps and simply continues.

Those states cover a process crash. A power loss or kernel panic also drops
writes the kernel had not yet flushed, so the files that hold irreplaceable
data sync every commit: each archive database commits with SQLite's
`synchronous=FULL`, its log synced before the commit is acknowledged or
anything is written after it, and segments sync before their blob rows
commit. `index.db` is rebuilt from those, so it commits with `NORMAL`, in
batches, and its log is copied into its file between two batches
([Index commits](#index-commits)). A
writer's sync happens after the commit is visible and outside the lock
readers take to start a read, so a read never waits for a disk sync; a power
loss during that sync loses only that commit, which nothing was written
after. A writer also syncs its file and log when it starts, so what an
earlier process committed and the kernel still holds is written before it
replies to anything. A failed sync stops writing for the rest of the boot:
the commit is visible, so a retry would find it stored and report success,
and the kernel may have marked the unwritten pages clean, so no later sync in
that boot shows that they reached the disk. Recovery starts with a reboot
([operations.md#storage-failure](operations.md#storage-failure)).

**The index file.** An index belongs to the archive it was built from: its
meta holds the archive's identity and the commit numbers of `inputs.db` and
`authored.db` it has taken in. At open the daemon reads it as one of:

| The index | The daemon |
|---|---|
| none | creates the empty current index, every group present and empty, and catch-up fills it newest first |
| of another archive, or past its archive's commit numbers (an archive put back from an older copy) | sets it aside and starts from an empty index, with the reason in `status` |
| a group whose identity differs from this build's | recomputes that group and the groups that depend on it, while the others serve ([index groups](#the-indexs-table-groups)) |
| current | serves it, and catch-up takes in what the archive committed after it |

A new index is created empty in its own directory under `index/`.
The daemon syncs the catalog and its full-text set, then atomically replaces
`index/index.db` with a relative link to the catalog. The content file, WAL
and full-text files are beside that catalog. Healthy flat indexes remain in
use until they need replacement.

The index writer and its parser's reads use the same files for the life of
the writer. A serving read opens the selected files, and an unused
connection or a restarted read follows a newer selection. A read that has
started keeps its original files when the selection changes. The writer
and open connections pin the files they use. Summary requests and cached
parsing counts stay with those files. Archive open collects unselected
directories once those pins are released.

Its full-text file set is checked at open as well; a mismatch recomputes the
search group. A temporary access failure leaves the index in place and
returns the error. An archive and its index moved or copied together stay
paired by identity and commit numbers.

**Stopping.** A process has one stop request, carried by the archive it
opened; the daemon makes it on `SIGTERM`. Each request's cancellation is a
child of it. Every reader checks it and every blocking wait wakes on it. Work
in progress stops at its next cancellation check. Captured bytes in hand and
writes already handed to a writer commit. The next open continues parses,
summaries and search entries from their last commits
([operations](operations.md#the-daemon)).

## Pipeline

What the path from a stored byte to an index row guarantees. Each rule below
is one a caller could see broken or an invariant the code holds, with its
reason. How the code meets them is the business of the engine's and the
store's module documentation, not of this page.

### The archive and the index

- **The archive is the one account of what was captured and authored.** It
  is the archive files with the bytes they cite. Each file has one writer, on
  its own thread. The same code writes it in both modes through four
  operations: store bytes (durable on this host before the call returns),
  read bytes by hash and range, commit a group of captured inputs or authored
  writes, and read what was committed after a commit number. Nothing above
  those operations knows where bytes are kept or whether Sinex is present, so
  the engine, the parsers, the index, queries and every surface are the same
  code in both modes ([primary mode](primary-mode.md)).
- **The index is a function of the archive.** `index.db` is what the parsers,
  at their current parser versions, make of the stored bytes, together with
  what follows from authored records (alternate text and its search
  entries). The same archive gives the same index whatever order its inputs
  arrived in, in however many steps their bytes were read, and on whichever
  host. "The same index" means every reply a reader can give: the rows, their
  values and their order. Arrival order is an accident of capture; an index
  that depended on it could be made right only by repairing it.
- **The index holds nothing that cannot be computed again.** Beside its rows
  it keeps each chain's state and the commit numbers it has taken in, each
  committed with the rows it describes. Row keys local to one index never
  appear in a reply, in a reference or in an order a reader returns: where
  rows tie, a natural key breaks the tie. Two indexes of one archive may
  therefore differ in their local keys and in nothing a reader can see, and an
  index can be replaced at any time.

### Parses

- **A parse is the parsed form of one chain under one parser version.**
  It is a function of the chain's bytes up to a length and of its parser's
  version, and of nothing else. It is owned by its chain: every statement it
  makes names its input and chain; replacing or removing a parse changes
  exactly the statements that name it, and what readers see of a thing
  follows from the statements that remain. Only text and equal content are
  shared, stored once ([text](archive.md#text)).
- **One row for each thing a chain states.** A parse holds, for each
  session, message, event, link, document and alias its records state, what
  those records say about it, taken together in byte order. Parsing a chain
  further changes only the things the added records state, so the work an
  append causes is in proportion to the records appended, never to the size
  of the session, the input or the archive.
- **A chain is in one of three states**: no parse; parsed to a length under a
  parser version; or failed at a version, with the reason
  ([parser versions](archive.md#parser-versions)). A chain is pending when its
  stored length or its parser's version differs from what its state names,
  or when it is finished and its state still waits at a suffix, and for no
  other cause. The state is one row; every reader judges it, with
  what the archive says of the chain, through the same function. A part of a
  parse commits only where the stored state ends; one planned from an earlier
  state is refused and changes nothing, so no plan's memory of a position can
  disagree with the index. The state is the only record of parsing progress.
- **A repeated chain has no parse.** A chain whose bytes a newer chain of its
  input begins with has no parse of its own, and a chain that begins like a
  newer one holds rows only for the records the newer one lacks
  ([parses](archive.md#parses)).
- **Readers see a parse appear whole.** The first parse of a chain and the
  replacement of a parse under a new parser version each commit in one
  transaction; a chain that grows commits record by record, each record whole
  and together with the length it advances. A session is never shown half
  through one parse and half through its replacement.
- **Appends and replacements follow the same dependencies.** A replacement
  compares messages and events against the chain's own saved statements
  and withdraws keys missing after its last part. A changed claim reaches
  its own key and the facts it added or removed. A newly resolvable parent
  can affect a message shown in another session, even when the claim that
  names the parent supplies the displayed content. A changed ancestry edge
  can also decide between competing parents in the same session. Sharing
  a session alone does not require composing it again. Ordered summaries
  resume from before the earliest affected row.
  A change to wider facts such as session aliases can require composing
  whole sessions and restarting their summaries. Each replacement owns
  a unit inside the batch and its reply waits for the outer commit.
- **Capture diagnostics follow their chain evidence.** Each chain keeps
  its own counts, including skipped records and zero counts. In the same
  transaction, its changes adjust the positive totals for unread fields,
  unreadable records and field faults. Status reads the ranked totals
  from its index snapshot.

### Parsers

- **Parsers are pure.** The rows a record yields depend on the bytes of its
  chain up to the end of that record, and on nothing else: no stored state,
  no other input, no lookup in the index. What a parser carries from one
  record to the next is bounded by what is still open (an unfinished
  record, the session a file's header names, the message before this one),
  not by how much it has read. Two consequences are relied on everywhere: any
  chain can be parsed alone, on any host, in any order; and a chain parsed
  in pieces gives the parse it gives parsed at once.
- **Rows name things as the source names them.** A message names its parent
  by the source's parent ID, a tool result names its call by the call ID, a
  link names its ends by their session IDs, and a record that is not a
  message but stands in a chain of parents yields an alias row saying which
  name it stands for. No row a parser yields depends on whether the thing it
  names is in the archive.
- **Names are resolved by joining rows, never by writing into them.** Three
  scopes, each resolved from rows alone: names that belong to one chain (a
  response written as several records, the number that tells equal
  content-named messages apart) when that chain's parse is formed; names
  within a session (a parent, an alias, a tool call) when the session is
  composed, from every input that carries it; names of other sessions (a
  link's ends, a branch point) when they are read. A name whose item is not
  in the archive reads as unresolved and is shown as such; when the item
  arrives, from any input and in any order, the name resolves and no row
  that held it is changed.

### Composition

- **Composition is a deterministic function of the retained statements at
  an accepted cut.** [Session composition](sessions.md#one-conversation-through-several-routes)
  defines identity, ownership, field provenance, order and missingness.
  A fresh build and an incremental update at the same cut give the same
  results, including original byte ranges and cross-session links.
- **Follow the affected dependencies.** Additions, removals, changed claims,
  and changed interpretation rules can each change a result. Use the
  stable keys they affect and follow their dependencies, including alias
  and parent lookups and consumers in other sessions. Reuse a result when
  its inputs and rules still agree. A scope that cannot be proved smaller
  can be recomposed as a whole. The current writer has both a changed-row
  path and a whole-session fallback.
- **Give all execution strategies the same composition rules.** The
  model selects message placement, field provenance and the winning
  document, event or link statement from supplied claims. The store
  supplies retained claims and supporting facts from the accepted cut
  and publishes the result. A transactional update can reconcile
  changed keys, defer shared work to
  the end of a bounded batch, or consume results prepared in parallel.
  An empty generation can build through bounded ordered runs and resolve
  shared keys before publication. The work commits its results and the
  parse positions they describe together. Preparation against an earlier
  cut must be validated against the changed keys or advanced to the
  accepted cut before it can serve. Temporary construction state is
  disposable and uses the ordinary catch-up and publication authority.
- **A contribution keeps its recorded identity whichever row stores it.**
  Sharing storage between a primary statement and the composed output is
  a layout choice. Compare layouts on working set, access locality and
  the cost of retaining and replacing competing statements. Both the
  original contribution and the composed value must remain independently
  readable with exact provenance.
- **What a chain can state is declared once**
  (`crates/store/src/writer/statements.rs`): each table of chain rows with
  what its rows are and the columns that name its input, its chain and the
  sessions a row is about. The changes that are not appends, and the readers
  that ask which sessions an input states, read that declaration. A test
  over the schema fails for a table that refers to an input, a chain or a
  declared table and is neither declared nor listed with the reason it
  holds no chain's rows.
- **The rows are the same however many parses state a message** and in
  whatever order they arrived: with every message composed from its
  statements, the same inputs give the same index, row for row
  ([testing](testing.md#properties)).
- **A session and its transcript commit together.** Once the writer has
  composed the transaction's rows it resolves duplicates and active paths,
  including any paths through changed messages in other sessions. It writes
  the affected [lines](transcripts.md#transcript-lines), counts and cursor
  versions before commit. A reader can page through that snapshot while
  delayed figures are pending. The schema maintains search membership and
  the tool-call trigram index ([search](search.md#index-maintenance)).
- **Session summaries use declared dependencies.** Each has one versioned
  definition over the session's rows. An exact aggregate can update from
  the removed and added contributions when its saved state supports both
  operations, including unknowns and ties, and the result commits at the
  same position as the change. An ordered summary or a value that needs
  other facts is invalidated from the earliest affected dependency.
  Until it settles, reads disclose that it is pending. The current summary
  worker resumes ordered folds from before that point
  ([measures](measures.md#session-summaries)).

### One path

Catch-up owns how an index reaches the archive. A file that grew, a new
archive, a release upgrade and a new generation all use the same pending
chain rules, source interpretation and publication contract. Catch-up may
use different physical strategies for a small change and a large
population. All publish through the same archive cut and reader fence.

- **Pending is computed, never recorded.** A chain is pending when its
  state in the index differs from what the archive says of it
  ([Parses](#parses)). Catch-up finds such chains two ways and judges each
  with the one function: the inputs the archive committed after the commit
  number it has looked through, and a walk of every input. A chain made
  pending by a new parser version needs no signal: its state row names the
  version it was parsed under, and the walk meets it. Catch-up sets the
  walk's archive cutoff when it requests the walk. New captures can commit
  while the index reaches that cutoff and still enter through the commit path.
- **Capture and catch-up share only the archive.** Catch-up never reads a
  source. A capture that commits is found by its commit; a lost wake-up loses
  nothing. Capture reads the serving index in one place: repository lookups
  read the directories the indexed sessions name. The local files a rollout
  names are collected from the bytes being stored, and a read of a tool
  database compares with the input's newest stored dump
  ([capture](capture.md#tool-databases)), so the bytes stored of a source
  never depend on what an index holds.
- **Newest first.** The walk reads the archive's inputs in order of their
  activity time, newest first: a file's modification time, an export's newest
  message time once its scan has found it. That time is kept with the
  export's parse, so the order is the same when it is computed again. Inputs
  with the same time are read
  in descending ID order, and inputs with no recorded time come last. An
  input's older chains follow right after its current one. `status` says how
  far back the walk has reached.
- **An empty index is filled by the same walk.** Replies describe partial
  results while catch-up runs. A restart keeps the completed parses and walks
  again from the newest input; a chain already parsed costs one read of its
  state.
- **One order at the workers.** A file that changed is stored before
  anything else. Of the pending chains, one the archive committed while
  catch-up runs (a file being written now, an import) is parsed before any
  the walk found, and within each of the two the newest activity goes
  first. Files never read are stored newest first, whatever tool wrote
  them. An activity time is never later than when Polylogue read the bytes
  or last looked at the file, so a file dated in the future counts as
  written when it was seen. Of every nine parts begun while tasks wait,
  one is the longest-waiting task's, whatever its rank: no task waits
  without bound, and a chain begun is not always finished before another
  is begun.
- **Making room.** A parse that extends what the index holds of a chain,
  and a long file stored range by range, work in parts and are set aside
  between two when a task that goes before them waits; a file being
  written now waits for at most the part in hand. A task set aside holds
  no worker; a parse keeps its parser's state, and the rows it has settled,
  which later records name, while they fit beside what the other tasks set
  aside keep (below). Otherwise it lets go of them and reads them from the
  chain's committed rows when it goes on. A re-parse under a new
  parser version keeps the parts it has staged for its one transaction,
  and an export's parse keeps its scan, so neither is set aside once
  begun; nor is a task of one part (a document, a compressed rollout, an
  export file being stored). With two workers or more one worker is
  always free of such tasks, and takes a file written now at once. With
  one worker that file waits for the task in hand to end.
- **Memory at the workers.** Three sums are counted against the workers'
  share of the memory budget (a sixteenth, at most 512 MiB), and each
  stays within it or is one holder alone. One is the bytes of parts,
  running or handed to a writer that has not taken them in, each byte
  once: a part's bytes are the writer's from its hand-over. The second is
  the stored length of each chain being parsed again and of each export
  being parsed, from its first part until a writer has committed what it
  made: what a re-parse stages, on the archive's disk, and an export's
  scan wait that long. The third is the rows the parses set aside keep,
  counted at about two and a half times the bytes they were read from,
  which is at least what they hold. A task whose bytes do not fit waits
  for room; a chain to be parsed again that waits holds no other task up,
  so a file written now never waits for one. Not counted: the rows a
  running parse has settled.
- **A stop.** After a stop request no task is let in, none is given to a
  worker, waiting ones are answered as stopped and running ones end after
  their part; the loop then takes results and begins or publishes nothing.
- **Storing and parsing take turns.** Storing files never read and parsing
  what is stored share the workers turn by turn: neither waits for the other
  to finish. On a first start the newest sessions can be read while older
  files are still being stored, and files are stored while a long session is
  parsed. A chain is parsed from whatever length is stored of it, so a file
  that keeps changing is parsed while it changes. Nothing of this blocks the
  loop that watches files and answers requests. Capture continues while a
  replacement index catches up and settles.
- **An import is a capture.** File preparation runs outside the service loop.
  The inputs writer returns the receipt for each original. The caller can
  then wait up to two seconds within its deadline to observe those exact
  members in the serving index. The reply distinguishes accepted originals
  from what is already readable. The ordinary scheduler follows any remaining
  work.
- **Exports do not hold up other sources.** An export is stored like any file,
  then parsed on one worker, its conversations delivered newest first where
  the scan gives their times, each delivery committed like any other batch.
  At most a quarter of the workers parse exports at once.
- **Session summaries follow the rows, newest first.** Each commit marks the
  sessions it touched; the summary worker computes them while the index
  serves.
- **Rebuilding the index is catch-up from empty.** With no index, or with a
  table group emptied by a release, the same path fills it while reads are
  served from what is already committed. Replies say what they are missing
  until it is done ([query](query.md#replies)). `rebuild-index` on a running
  daemon is a second catch-up, on a new index beside the serving one, with
  its own writer and the same workers. Each parse belongs to one generation.
  Prepared startup and online replacement share one publication rule.
  Once the candidate covers the input and authored commits, it stops
  dispatching parses for that generation, finishes derived work, verifies
  archive history and search identity, then syncs its files. These steps run
  outside the publication lock. Under that lock it checks both commit
  positions again. If either advanced, the candidate resumes catch-up.
  Otherwise the selector changes and new reads use the new generation.
  Existing readers finish on the files they pinned. A queued capture
  neither blocks selection nor loses its place when the generation changes.
  Cancellation or expiry before selection abandons the online build.
  Retryable parse failures remain visible in status and follow the selected
  generation until those chains succeed.
- **A part read from an earlier state changes nothing.** The writer commits
  a part only where the chain's state ends ([Parses](#parses)). A part
  refused for that is not a failure and is not reported: the chain is still
  pending by its state and is judged again.
- **What fails is said where it stands, and only while it does.** A chain
  whose bytes its parser cannot read is failed in its state, with the
  reason. Anything else that fails (a busy file, an I/O error, a collector)
  is tried again, and `status` shows it only while it is failing: nothing
  keeps a failure that something else must clear. A failure ends when its
  cause is gone: a step's when the step next works, a file's when a capture
  of it works or the file is no longer there (it is gone, or a directory or
  a link is at its path), whatever its origin and whether or not anything
  of it was ever stored. A read that failed for a cause that may pass (too
  many open files, a full disk) is tried again after a minute; one that was
  denied waits for the file to change.
- **They give the same index.** For any set of inputs, bringing them in in any
  order, in any division into steps, newest first or not, gives the same
  replies. This is the property the write path is tested by: property tests
  over generated inputs and schedules, comparing replies and not tables
  ([testing](testing.md#properties)).

A writer's transactions are sized by the bytes and rows they cover, not by
input boundaries: a growing file is read and committed in steps, and each
record lies whole inside one transaction ([Index commits](#index-commits)). A user's write
shares the short publication fence with readers and full-text shard commits.
It does not wait for an open main index batch. What
follows in the index from archive commits alone (alternate text and its
search entries, import membership, the inputs' activity order) is applied by
the index writer from the rows committed after the commit numbers it keeps,
which it advances. Bytes stored without parsed rows change nothing in the
index: whether their chain is pending is judged from its state and the
archive's facts.

The index writer owns changes visible in the parse group. Independent
decode, composition and ordering can run before publication when they use
an exact cut. The publication fence checks the cut and chooses what serves.
Session summaries and full-text entries are computed beside it.
[Search publication](search.md#index-maintenance) describes how full-text
commits and reader startup share the fence.

**Memory is bounded by streaming.** Memory does not grow with the number of
chains, sessions or texts: the largest single record, text or message is the
largest thing held whole. A session composed whole is read statement by
statement: the writer keeps the IDs of its messages and events and reads
their statements again a page at a time as it composes them. No valid input is refused or cut for its size. The
process's allowance is the memory the system has available when it starts,
at most the smallest memory limit in its control group and its ancestors.
Parse workers follow the physical cores the process may use, capped by the
smallest CPU quota in that group or its ancestors.

### Index commits

The index writer keeps one transaction of `index.db` open across the work it
takes: a batch. Each group of parsed rows, each summary write and each
settled search entry is a unit inside it, undone alone when it fails, so one
refused input costs only itself. The first parse can roll back its whole
empty transaction. Later units use savepoints to preserve earlier writes.
A single live append can be a batch of one group. Catch-up and construction
of a private replacement use the same bounded batches.

Each unit writes its statements, checks overlapping sparse views and
withdraws missing claims inside its savepoint. A sparse view must agree
with the other statements of its version even after their blocks form a
complete message. Every message or event statement has one row with the
names, coordinates and content its chain supplied. The writer can display
an uncontested message immediately. It can also replace or withdraw a
statement while a projection still names it inside the transaction. Later
units read the current statements directly. They need no record of previous
withdrawals.

Only successful units contribute changed names and the earliest affected
positions to the batch. Before commit the writer resolves the final aliases,
combines direct changes with dependent keys and whole sessions, and composes
each affected message once from the standing statements. It settles each
affected session once and marks summaries pending in that transaction.
The batch retains keys and positions while the ordinary index tables hold
the statements. No work crosses the commit on behalf of a later batch.

**What a reader sees.** Nothing of the open batch until it commits, then all
of it at once. A reader never sees part of a group, and never rows without
the session rows composed from them. Summaries and search entries are
computed from committed rows, so they follow a batch by one commit.

**When a batch commits.** At once, when somebody waits to read what it
holds: a live capture, a write a caller waits on, a flush, a read that waits
for the index to follow the archive or for a session's summary, a stop. As
soon as the writer has taken everything that was waiting, when a sender
waits for the commit before sending more (an export hands over a delivery
after the one before it committed, a database capture its next batch, a
parser its next part after releasing the names it kept between parts), or
when a group brought no rows and is answered once the index has followed the
archive commit that stored it. Otherwise, during catch-up, when the last parse
for this index returns and dispatch has no more ready work, when no group
has come for 250 ms, or when the batch covers 200,000 rows, 512 MB of
input, 20 seconds, or the rows that
at the previous batch's pages per row write 256 MiB of log. A commit writes
every page the batch changed, so without that last bound a batch's log is as
large as the writer's page cache (a quarter of the memory budget), and its
commit and the copy after it hold the writer for as long. A part that
waits for room ends no batch: the writer makes that room by taking in what
it holds. A live change
arriving while a catch-up batch is open is written into it and commits it,
so it is readable as fast as with no catch-up running.

The parser for stored bytes is selected from the archive's format and
recorded path, never from what a source holds now.

**The log.** A page that many groups of a batch write goes to the index's
write-ahead log once, when the batch commits. After a commit that leaves the
log at 64 MiB or more (of a batch, or of the replacements of chains parsed
again, which come with no batch between them), a thread copies the whole log
into the index file while the writer holds back the work nobody waits for,
those replacements among it; nothing is written to the log during the copy,
so each page in it is copied once, and the writer then truncates the wholly
copied log on its own connection, so the next batch or replacement appends
to an empty file. Writing a large log again from its start in place would
read it back from the drive once it has left memory: a frame (a page and its
header) never covers whole pages of the file, so each write fills part of a
page the file system must read first. The copy thread does not truncate:
starting the log over rewrites its header, and a connection that finds the
header rewritten by another drops its whole page cache. The truncation waits
up to 250 ms for readers still on the log; readers that begin after a whole
copy read the index file and never block it. Work somebody waits for is
written during a copy all the same, and the log is then truncated after a
later copy. A reader still on an earlier state of the log keeps the copy
from reaching its end: the copy takes what no reader holds and returns
without waiting, since the writer and every worker behind it wait for the
copy, and the log is truncated after a later copy. Once the log holds 1 GiB
the writer goes on holding back the work nobody waits for, and copies
again, each copy waiting up to two seconds for those readers, until the log
is wholly copied and truncated: the log then stays under 1 GiB plus one
batch and the work somebody waits for. The readers it waits for are summary
folds and search batches, which hold their state for seconds and never wait
for the writer meanwhile, and queries. After a minute the writer goes on
and logs why; a reader that lasts longer (a query run with no deadline)
leaves the log growing by every commit until it ends. Polylogue does not
end such a reader. The writer counts copies a reader stopped short,
truncations a reader refused, the largest log a batch left and the time it
held its work for the log. Each full-text file's thread copies its own log
on its own thread and truncates it (a TRUNCATE copy) with the same
two-second wait, which holds back only its own work.

**The archive files inside a batch.** The writer's connection has
`inputs.db` and `authored.db` attached, and a transaction that reads an
attached file keeps the state it first saw for its whole length. So inside
a batch nothing reads them: what a group needs from `inputs.db` (the commit
that stored its bytes, its input's activity time, its chain's latest
revision) is read on a separate connection, and the index follows the
archive between two batches.

**After a crash or a failed commit.** A crash leaves the index at its last
committed batch; a batch that fails to commit is rolled back whole, its
waiting callers are told, the next flush reports it, and nothing it wrote
is remembered. Either way the
inputs it covered are still pending by their chains' parse positions, which
committed with the rows they describe, and catch-up reads them again from
their stored bytes; what earlier batches committed is not read again.

### The index's table groups

The index's tables are in groups. Each group has its SQL and a rule version
kept beside the code that writes it; the pair is the group's identity,
recorded in the index's meta. A release changes what a group needs, and the
open path does only that work:

| Group | Holds | Depends on |
|---|---|---|
| `base` | the index's meta, the key of each input, earlier runs' stage rates | — |
| `parse` | each chain's state and what its parse states, texts and content groups, field shapes, and the sessions, messages, blocks, tool calls, events, documents and links composed from the parses, including duplicate marks, active paths and their cross-session dependencies, transcript lines and cursor state | `base` |
| `summary` | delayed session summaries and fold checkpoints | `parse` |
| `live` | live intervals and processes | `parse` |
| `search` | search membership, the tool-call trigram index, alternate text, and the full-text files | `parse` |
| `capture_facts` | inputs' activity order, side files and the sessions they belong to, repositories, import members | `base` |

What a change costs:

| Change in a release | Cost | Reads meanwhile |
|---|---|---|
| a parser fix (one origin's parser version) | that origin's chains are parsed again, newest first | the earlier parses serve until each chain's new parse replaces it |
| a session summary rule | that summary is computed again for every session, newest first | sessions show without that value until computed; replies say so |
| a group's tables or what its rows mean (its SQL or its rule version) | the group and the groups that depend on it are ordinarily emptied and recomputed, newest first | the other groups serve; replies name what is missing |
| the `base` or the `parse` group | rebuilding the index: catch-up from empty, in a new index file | sessions appear newest first as their rows commit |
| a table added to an archive file | added in place at open; stored rows are untouched | down for the restart |
| anything else in an archive file | not done: archive files only gain tables, indexes and nullable columns | — |

A message statement is keyed by input, chain, stated message and stated
conversation. Two ChatGPT conversations can name the same node in one
export and both statements survive. An event statement is keyed by input,
chain and stated event. When a session or message alias changes the
content-derived event ID, the statement also records the name it is shown
under. Election and source tracing use the same index over displayed names.
A statement retains that membership even when a different session supplies
the winner. Moving a statement reopens both names for election.
The displayed row selects one statement. Its session, position and names
can differ from those the source stated.
The message's selected statement and the sources of fields supplied by
other statements must all belong to that message when the transaction
commits. Reassigning the display leaves the original evidence in place.

On an explicit reread the old parser's
version remains attached to the visible rows until their replacement
commits. A parser change can also change which conversation owns a shared
node even when the underlying statements compare equal.

Every group but `base` and `capture_facts` depends on `parse`, so a changed
`parse` group would leave only rows computed again from inputs.db, at the
price of dropping most of the index: SQLite frees a dropped table's pages one
by one, minutes for an index of a few GB. A new index file costs nothing and
fills the same way. A group recompute runs at idle priority after live
inputs. A stop during it leaves the group partly filled, and the next start
continues it. The `parse` group owns the chain statements and their
projections together. Both are reconstructed from stored originals. An
emptied `search` group starts with a new, empty set of full-text files; its
entries name text rows, and the rows of an emptied `parse` group are
numbered again from the start.

### Targets

Measure elapsed wall time on the reference workstation. Use a fixed
population and identify the inputs, revision, memory and CPU limits, and
cache state. Two different starting points matter.

* **Reconstruction from retained blobs** should take about one hour,
  ideally 45 minutes. Start with the stored originals and an empty derived
  index. Exclude acquisition. Time ordinary catch-up through publication.
* **Cold ingestion from sources** can take 90 minutes end to end. Start
  before discovering and reading the actual files, session logs and other
  source material into an empty archive. Include acquisition into the
  blobstore, interpretation and publication. Report acquisition separately
  where it overlaps other work.

Stop both clocks when the expected messages are visible, search covers the
population and session summaries have settled. Ten-minute evaluations are
obsolete as full-convergence targets. An early cutoff records the elapsed
time and work observed at that boundary. Identify any failures or exclusions.
Make recent sessions readable within the first minutes,
measure foreground latency and verify that new arrivals remain
safe and catch up. Report the live tail separately from the frozen population.

The former ten-minute full-convergence target and its pass/fail evaluations
are obsolete. Keep earlier measured durations with their original workloads
and timing boundaries.

Compare matched representative inputs before a costly full run. Report
absolute times and coverage for each sample. A sample or a rate projection
cannot establish a full-population time. Use throughput, including the
40 MB/s fresh-file benchmark, to diagnose stages. Release decisions use the
end-to-end measurements above alongside correctness, custody and latency.

For parser changes that invalidate a substantial population, compare ordinary
replacement from a complete predecessor index against fresh construction
over the same originals. Check stable rows, source ranges, search and
summaries. Report the measured costs of composing, committing and copying
the log separately, with the population and limits of the comparison.

The [benchmarks](testing.md#benchmarks) exercise both paths. Report CPU
seconds per logical input GB, physical reads and writes per input byte on
each device, time by stage, foreground read latency and peak memory. Memory
must stay bounded as the corpus grows. Name the stage that limits the rate
when the run misses its target.

The index may be larger than its input. What the design excludes is a second
copy of anything in it: each text once, each message body once for each
parse, and no table that restates another. No test asserts elapsed time.

## Configuration and clocks

Each binary's `main` loads one typed configuration (the configuration file,
then flags, then environment variables where meaningful), validates it there
and passes it, with a `Clock`, to every component. Libraries never read the
environment or the system time zone, and no component has a default
constructor for a setting. A time zone is resolved to a named zone or the
daemon refuses to start; paths are absolute.

- **The logical day** is one `DaySetting`, a named zone and a start time
  (default 04:00), with one implementation in the common
  [`query-language`](https://github.com/Sinity/polylogue-sinex-common/blob/master/crates/query-language/README.md)
  crate. Dates, `today` and `group by day` all mean it. In primary mode
  Polylogue reads Sinex's day setting and has none of its own.
- **Two homes for settings.** Deployment configuration (the Nix modules, the
  configuration file, environment variables) holds what is set per machine:
  mode, archive path, the logical day, listen address and authentication, the
  optional away command, the Sinex endpoint. The changeable settings
  catalog holds what any author may change at run time (quiet hours, the
  interrupt budget, enabled alternates, briefing switches), each key with a
  type, default and scope; unknown keys are refused. How they are loaded is in
  [installing](installing.md#configuration).
- **Derived outputs and cursors record the settings they were made under**, so
  a changed setting re-derives them through the usual version mechanism.
- **One instant type, one clock, one error type** whose kind names are stable
  on the wire; conversions happen only at the storage boundary. Unknown times
  stay unknown.

## Store boundary

A query resolves to a closed `Plan`, which the store executes. All SQL lives in
the `store` crate; no other crate opens SQLite. Clients of the daemon receive typed
replies, never connections or SQL.

An archive location names the files and the native lock. Opening the archive
under that lock gives the owner shared read-scope and index-publication state.
Every serving pool uses a clone of that owner, so a scope reset invalidates
its prepared reads across pools, including reads on a pinned older generation.
A local operator observation opens the installed index under the normal disk
publication fences with its own leases. It cannot supply a serving scope
or write vectors. Releasing the native archive lock cancels the owner's
remaining reads.

Every connection names an archive table by its file: `inputs.observation`,
`authored.annotation`, `queries.query_run`, `vectors.vector`. The archive files
are attached under those names on every connection that reads them; index
tables are unqualified, because the index is the main database of every
connection that reads it.

A row the store reads or writes is a **row struct**: plain data with named
fields, declared once, whose field list is the statement's column list, the
reading of a result row and the binding of an insert. Statements are declared
beside their row struct; one test prepares every declared statement against a
fresh index and archive and compares its columns with the struct's fields, so
a statement and its struct cannot drift apart unnoticed. A row struct is named
after its table. Store keys are typed by their table (`SessionPk`, `MessagePk`
and the others) and bind as SQLite integers.

## Deletion

Polylogue has no deletion. Re-parse is not deletion: it replaces a chain's
parse with a new parse of the same stored bytes, which stay, so any parse can
be produced again; the parses of other chains and other inputs stay as they
are ([parses](archive.md#parses)). A secret that matters is edited out of its
source by the operator or an agent, as an exceptional act; both revisions stay
in the archive. In primary mode, Sinex's lifecycle (archive, restore,
tombstone) applies to Polylogue's materials as to any other source's, and
reaches Polylogue through its archive rows
([primary mode](primary-mode.md#what-sinex-decides);
[Sinex lifecycle](https://github.com/Sinity/sinex/blob/master/docs/lifecycle.md)).
