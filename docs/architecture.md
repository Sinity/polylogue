# Architecture

Polylogue keeps the evidence behind a conversation separate from the index that makes it searchable. If a parser learns to recognise another kind of message, it can read the stored input again. A rebuild must preserve both the source bytes and the notes people wrote about them.

## Purpose and users

A developer may remember a conversation about a parser. An agent taking over the work needs the exact command, its output and the revision it ran against. Both start with the same [query](query.md) and can follow a [trace](reading.md#trace) back to a source record. A missing record limits what either caller can establish.

[Capture](capture.md) collects files and exports from supported tools. [Sessions](sessions.md) connects messages, tool calls and related conversations across those inputs. Users can add [annotations](annotations.md), save a query or preserve a result. A saved query runs against changing data. A saved result records what the query returned at a particular point.

To follow a write, start with [data flow](#data-flow). For recovery, see [stores](#stores) and [durability](#durability). For implementation details, see the [pipeline](#pipeline), [crate layout](../AGENTS.md) and [development guide](development.md).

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

**One path.** Each index takes in pending chains with the same parser and
writer: what a reader waits for, then what just arrived, then the newest. The result does not depend on the order in which inputs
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

These are the words the docs, help and replies use as Polylogue terms. Other
words keep their ordinary sense and are explained where they are used.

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
- **Parser version**: the combination of the named components that determine a parser's output. A `ParserPart` names one component and its version. A `ParsePart` holds the rows and byte range from one step of a parse.
- **Chain state**: no parse yet, parsed to a length, or failed with a reason; a chain whose state differs from its stored length or parser version is pending ([archive](archive.md#parser-versions)).
- **Statement**: what one parse says about one message, event, document or link; several inputs can state the same message, and composition chooses one statement to show, the **chosen statement**, with other statements supplying individual fields ([composition](#composition)).
- **Stated** means recorded directly by the source, as with a working directory supplied by a tool. A **restated** message appears again in another history (`CopyMode::Restated`). During reparse the writer also tracks which old message and event keys the replacement states again (`Restated`), so it can withdraw the missing ones.
- **Commit position**: the commit numbers of `inputs.db` and `authored.db` an index has taken in; two builds at the same commit position give the same replies ([durability](#durability)).
- **Snapshot lock**: the short lock that lets a read start on one consistent set of files: archive commits, full-text commits and an index switch take it while becoming visible, and a read takes it only to start. Index commits take no lock ([index commits](#index-commits)).
- **Index generation**: one index directory under `index/`; a rebuild makes a new generation beside the serving one and switches to it when caught up ([the index file](#durability)).
- **Catch-up**: parsing pending chains into the serving index, newest first ([one path](#one-path)).
- **Rebuilding the index**: catch-up started from an empty index, or from an emptied table group ([index groups](#the-indexs-table-groups)).
- **Input state** during catch-up: idle, parsing or publishing. A worker can take another input while the writer finishes publishing the first. The same input waits for the outcome.
- **Host incarnation**: the ID of one launch of a stdio host. Reattachment checks it along with the session ID so an old permission cannot reach a new process ([session control](session-control.md)).
- **Logical session**: a session together with its forks, spawns, continuations and resumes; the default unit ([sessions](sessions.md#logical-sessions)).
- **Reference**: a name for exactly one thing (`session:codex:…`, `query:NAME`) ([references](references.md)).
- **Selection**: the first argument of a line: a query in quotes, a reference, a row number or a saved name ([query](query.md)).
- **Unit**: what a query's rows are (`sessions`, `messages`, `tool_calls`, ...) ([query](query.md)).
- **Saved query** and **saved result**: a query kept under a name and re-run on use; the rows of one run kept as they were (`result:<id>`) ([saved queries](saved-queries.md)).
- **Annotation**: anything a person or agent wrote about the archive: notes, tags, judgments, settings ([annotations](annotations.md)).
- **Receipt**: the record that something was accepted, kept with what it did, so a repeated request gets the same answer: an authored step's, a browser capture's, a hook delivery's ([annotations](annotations.md), [browser host](capture.md#browser-host), [agent context](agent-context.md)).
- **Settled**: with nothing left to compute: a settled index has taken in every stored input and written its summaries and search entries; a session's settled live state follows its last stored event.
- **Resident set**: the immutable content groups shared after a reader decodes them. `daemon.resident_memory` budgets those groups in bytes, subject to the process allowance ([the daemon's cache](operations.md#the-daemons-cache)).
- **Page** and **slot**: a named arrangement of the archive, and one placed item on it ([pages](pages.md)).
- **Brief**: context packaged under a token budget for an agent ([agent context](agent-context.md)).

To **admit** work is to accept it for processing. A receipt can acknowledge
that step before the result is visible. A **proof** is the evidence for a
specific check, such as a matching request digest. A **witness** is one
record that establishes a condition, such as an earlier owner of a message.
A **lease** on a browser turn is a temporary claim to execute it. In Claude
Code records the **carrier** is the session whose file contains a record.
Its ID alone cannot establish which nested agent did the work.

The Morrow example archive and goldens are defined in [testing](testing.md#test-data); the
words of Polylogue on Sinex are defined in [primary mode](primary-mode.md).

## Modes

The current build runs **standalone**. SQLite databases and local segment files hold the archive. Capture, indexing and reads all work without Sinex.

[Primary mode](primary-mode.md#the-rule) is a proposal to store bytes in Sinex, replicate archive rows in commit order and apply changes from other hosts. The current build refuses to start in that mode.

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
| `archive/` | everything that cannot be recomputed: `archive.json` (the archive's identity, mode and which files it has), `inputs.db`, `authored.db`, `queries.db`, `vectors.db`, and `segments/` | nothing: it is the source |
| `index/` | `index.db` and the generation it selects, containing the catalog, content and search files; `vectors/`, the mapped search form of the stored vectors | the archive |
| `scratch/` | work files: prepared encodings before they are stored (`staging/`), an export's scan while it is parsed | nothing needed; emptied at open |
| `run-state.json` | each machine's last completed walk of its watched folders, as the daemon's runs saw it | the next walk; it is not a function of the archive, so it is not in the index. A missing or damaged file reads as empty, and a backup of `archive/` does not hold it |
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
| `authored.db` | everything people and agents wrote: requests, annotations and their links, alternates, saved results, deliveries, notices and import jobs | the authored writer |
| `queries.db` | query objects, their dependencies, and every query run | the query writer |
| `vectors.db` | paid embedding vectors, the texts a provider refused and the requests sent to paid providers | the vector writer |

On btrfs a new home has copy-on-write off, which also turns the file system's
checksums off: segments and `inputs.db` are read against the hashes they are
named by, and the index can be computed again. `authored.db` alone is created
with copy-on-write on, because nothing else would notice a changed byte in it.

Each archive file has its own commit counter (meta `commit_number`), raised
once by each committed transaction; every row records the number of the
transaction that wrote it. No transaction writes two files. Where one action
writes several files in turn (a bundle import, a saved query), each step is
idempotent and a stop between steps leaves a state the next start completes
([durability](#durability)).

The index (`index/index.db`) is one SQLite file, so that a chain's parse rows,
the session rows composed from them, the texts they name and the chain's
state commit in one transaction. Its tables are in groups, each with its own
version, so a release that changes one group recomputes that group alone
([index groups](#the-indexs-table-groups)). The search files beside it (the
prose index and the tool output database, [search](search.md#index-maintenance))
are named by the index and replaced with it.

For each message or event the index keeps every statement a parse made
about it, with its source positions. One statement is selected to supply
what readers see, and other statements can supply individual fields.
Replacing a parse removes its statements and selects again for the
messages and events it touched ([composition](#composition)).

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
   rolls back all of that unit's source rows. The reply for a committed
   unit names the stored original, whatever the index holds.
   Authored facts and query definitions commit on their respective writers.
3. `index.db` commits a parse's rows, read from bytes `inputs.db` already
   names, together with the state of the chain they were read from, the
   session rows they change, and the `inputs.db` commit number the index has
   taken in.
4. Source cursors (how far a growing file has been read) are kept only for
   committed bytes.

Three invariants hold at every commit. No row of the archive names bytes that
are not yet synced to disk, and no store returns before `inputs.db` knows its blob. Every
parse in the index is the parse of its chain's bytes up to the length its
state names. A session's rows equal the composition of the parses present:
every composed row names a statement present and content still stored
([composition](#composition)). An index nobody reads yet has composed rows
only from the end of its fill.

A stop at any instant, a crash or a kill, leaves at most these states, and
the normal start continues from each:

| Left by a stop | The start |
|---|---|
| a segment tail past the last recorded blob | cuts it when the segment opens; a segment holding more than that tail past the length `inputs.db` names means `inputs.db` is older than its segment (put back from a copy), and the open stops, naming both lengths, without cutting anything ([operations](operations.md#restoring-one-archive-file)) |
| a blob recorded that no extent cites yet | keeps it: the resumed store finds the blob and does not store it again |
| the archive ahead of the index: a chain stored further than its parse, or archive rows the index has not taken in | catch-up parses on from where each parse ends; a parse is a function of the bytes, so the rows are those an uninterrupted run would have written |
| sessions waiting for their session summary, or texts for their search entries | the summary worker and the search writer continue, newest first |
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
| none | creates the empty current index, every group present and empty, and catch-up fills it newest first, a large backlog in a second index beside it |
| of another archive, or past its archive's commit numbers (an archive put back from an older copy) | sets it aside and starts from an empty index, with the reason in `status` |
| a group with another rule than this build's | recomputes that group and the groups that depend on it, while the others serve ([index groups](#the-indexs-table-groups)) |
| current | serves it, and catch-up takes in what the archive committed after it |

A new index is created empty in its own directory under `index/`.
The daemon syncs the catalog and its search files, then atomically replaces
`index/index.db` with a relative link to the catalog. The content file, WAL
and search files are beside that catalog. A clean stop may also leave a
disposable [timing input file](measures.md) there for the next writer.
It needs no sync and never participates in recovery.

The index writer and its parser's reads use the same files for the life of
the writer. A serving read opens the selected files, and an unused
connection or a restarted read follows a newer selection. A read that has
started keeps its original files when the selection changes. The writer
and open connections pin the files they use. Summary requests and cached
parsing counts stay with those files. Archive open collects unselected
directories once those pins are released.

Its search files are checked at open as well; a mismatch recomputes the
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
  operations: store bytes (synced to disk on this host before the call returns),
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
  A queued parse refreshes its plan if the file grows. Once decoding starts,
  a pure append at the same location leaves the planned prefix valid. The
  suffix remains pending. A new observation or rewrite invalidates the plan.
- **Repeating bytes does not retire a parse.** A record can end differently
  at the end of an input, and later records can amend earlier messages, so
  an older chain keeps its parse. When chains of one input state the same
  thing, the writer keeps the newest chain's statement as that parse
  commits. See [parses](archive.md#parses).
- **Readers see committed prefixes.** A first parse can publish in parts.
  Each part commits whole records together with its checkpoint. A writer
  checking a byte append needs the parse offset and version. Only a
  continuation of an export needs to read the old checkpoint for its
  delivery number. The parser still resumes with the complete checkpoint.
  Between parts an extending record parser budgets its estimated name state against
  an equal share of the parse pool’s byte allowance. At that threshold it
  releases its names and reader.
  Catch-up waits for publication before resolving earlier references from
  committed rows. An individual part can exceed the budget. A replacement
  publishes all its parts in one transaction. Readers cannot see statements
  from a partially replaced parse.
- **Appends and replacements follow the same dependencies.** A replacement
  compares messages and events against the chain's own saved statements
  and withdraws keys missing after its last part. A changed statement reaches
  its own key and the facts it added or removed. A newly resolvable parent
  can affect a message shown in another session, even when the statement that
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

- **Composition is a deterministic function of the statements present at a
  commit position.** [Session composition](sessions.md#one-conversation-through-several-routes)
  defines identity, ownership, which statement supplies each field, order
  and missing values. A fresh build and an incremental update at the same
  commit position give the same results, including original byte ranges and
  links across sessions.
- **Only what a change affects is composed again.** Added, removed or
  changed statements and changed rules can each change a result. The writer
  follows the keys they affect and their dependencies, including alias and
  parent lookups and readers in other sessions, and reuses a result whose
  inputs and rules still agree. Where a smaller scope cannot be proved, it
  composes the whole session. When a tool result arrives late, only a
  copy of the message containing the call can inherit it. The writer
  seeks changed call IDs in sessions showing copies and checks the
  original message, without walking the original conversation.
  A shared message whose owner supplies a
  parent cannot borrow one from another session. Appending a prompt in
  that other session therefore leaves this message alone. The statement
  still counts toward the messages shown elsewhere. A change to the
  message itself, including removal of its local parent claim, chooses
  its sources and records its dependencies again. When another message
  could affect a borrowed parent, the writer checks the parent and its
  credited source before restarting the owner's summaries.
- **Every way of building uses the same rules.** The model chooses message
  placement, field sources and the selected document, event or link
  statement from the statements it is given; the store supplies the
  statements and commits the result. Work prepared in parallel, or against
  an earlier commit position, is checked against the keys changed since, or
  brought up to date, before it can serve. Results commit together with the
  parse positions they describe; temporary build state can be thrown away.
- **A statement keeps its identity whichever row stores it.** Both the
  original statement and the composed value stay readable with their exact
  source.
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
- **Composition commits with its statements.** The writer composes the
  session rows a transaction's statements change in that transaction,
  incrementally from what changed, before it commits. No composed row
  trails its statements, so no read reports a session as being composed.
  The one exception is an index nobody reads yet, which is composed once
  at the end of its fill ([one path](#one-path)).
- **A session and its transcript commit together.** Once the writer has
  composed a session's rows it resolves duplicates and active paths,
  including any paths through changed messages in other sessions. It writes
  the affected [lines](transcripts.md#transcript-lines), counts and cursor
  versions in the same commit. A reader can page through that snapshot while
  delayed figures are pending. The schema maintains search membership and
  the tool-call trigram index ([search](search.md#index-maintenance)).
- **Session summaries use declared dependencies.** Each has one versioned
  definition over the session's rows. An exact aggregate can update from
  the removed and added contributions when its saved state supports both
  operations, including unknowns and ties, and the result commits at the
  same position as the change. An ordered summary or a value that needs
  other facts is invalidated from the earliest affected dependency.
  Until it is computed, reads say that it is pending. The current summary
  worker resumes ordered folds from before that point
  ([measures](measures.md#session-summaries)).

### One path

Catch-up brings an index up to the archive. A file that grew, a new
archive, a release upgrade and a rebuild all go through it, with the same
rules for what is pending and how sources are read.

- **Pending is computed, never recorded.** A chain is pending when its
  state in the index differs from what the archive says of it
  ([Parses](#parses)). At startup the index uses counts by parser version
  and chain state to identify which chains still need work. As new commits
  arrive it checks the inputs they touched. If capture is a few commits
  ahead, the reader combines the indexed chain lengths with revisions in
  that gap. During a refill or a large backlog it groups the selected
  inputs’ revisions directly. When the counts cover the full
  input history, they also let a [parser upgrade](archive.md#parser-versions)
  skip versions absent from the archive. During a refill or while commits
  remain unaccounted for, the upgrade checks the individual parses.
- **Capture and catch-up share only the archive.** Catch-up never reads a
  source, so a lost wake-up loses nothing. What capture stores never depends
  on what an index holds; its one read of the index is the repository lookup
  of directories the indexed sessions name. A read of a tool database
  compares with the input's newest stored dump
  ([capture](capture.md#tool-databases)).
- **Newest first.** Inputs are taken in order of activity time, newest
  first: a file's modification time, an export's newest message time once
  its scan has found it. Ties go by descending ID, inputs with no time come
  last, and an input's older chains follow its current one. A time later
  than when Polylogue saw the file counts as when it was seen. Of every
  five inputs taken from the list one is its last, so those with no time do
  not wait for all others. `status` says how far back the walk has reached,
  and how long the oldest pending file has waited ([waits](operations.md#stages-and-time-left)).
- **What a reader opens goes first.** For a session, follow the inputs that
  hold its messages, inherited prefixes and attachment metadata in the same
  import. Until an input holds messages, the files named after the session
  are the hint, also when a catalog such as the Codex thread database names
  it. Work that waits in the pool already moves up. A read waits, holding no
  reader, only for a session that is absent or has unread new lines. Rows of
  an earlier parser are answered at once, and a later page never waits.
  When several references share a file, the reader waits if any of them
  needs unread bytes. Later lines of a parent do not hold up a fork that
  only inherits its prefix. After publication check again for newly revealed
  parents. When the last reader leaves, unfinished inputs stay due.
- During catch-up a listing of a project, a repository or a past period may
  promote up to eight inputs before its first page: the newest unread ones
  of the period, or those of the sessions known in that place. The newest
  work needs no request. Planning has 25 ms and the wait at most 50 ms
  within the read deadline. The ordinary query decides what is returned and
  reports remaining gaps.
- **Live work goes first without starving the rest.** A changed file is
  stored before anything else, and a chain committed while catch-up runs (a
  file being written now, an import) is parsed before the chains the walk
  found. Long parses and long files are handled in parts and step aside
  between parts. In every five choices the fifth goes to the oldest
  eligible listed parse and the second to the oldest eligible other task.
  Unused turns go by priority. A continuously eligible task with q older
  tasks in its group runs within 5 × (q + 1) choices. This counts interruptible
  continuations when workers are full. A part in progress, a reserved worker
  or a byte limit can delay eligibility. Live and listed parses
  have separate waiting space even when they share workers for long
  documents and exports. Live work does not count against walk read-ahead.
- **Memory is bounded.** The workers share 512 MiB for the bytes in
  flight, chains being parsed again, export scans and the rows kept by
  parses that stepped aside. A task that does not fit waits, and a waiting
  re-parse never holds up a file being written now. Memory does not grow
  with the number of chains, sessions or texts. An extending parse can
  release message names and resume from committed rows. Replacements larger
  than one chunk keep names in temporary SQLite tables so earlier rows
  of the superseded parse cannot supply a name. An export keeps names
  across deliveries in its ordering database until the scan ends. The largest single record,
  text or message can still be held whole. Every cache and buffer
  has a fixed size, the same whatever memory the machine has
  ([memory](operations.md#memory)); parse workers follow the usable
  physical cores, capped by the CPU quota.
- **Storing and parsing take turns.** Neither waits for the other to finish.
  On a first start the newest sessions are readable while older files are
  still being stored, and a file that keeps changing is parsed while it
  changes. None of this blocks the loop that watches files and answers
  requests.
- **An import is a capture.** The reply names each accepted original. The
  command can wait up to two seconds, within its deadline, for those to
  become readable, and says which already are.
- **Exports do not hold up other sources.** An export's conversations are
  delivered newest first where the scan gives their times, each committed
  like any other batch. At most a quarter of the workers parse exports at
  once.
- **Session summaries follow the rows, newest first.** Each commit marks the
  sessions it touched; the summary worker computes them while the index
  serves. During a serving fill from empty, the writer requests summaries
  for the first batch of messages and defers further requests until the
  fill ends. Summary totals can lag behind readable rows throughout the fill.
  A single waiting session with the whole work budget available can start
  without measuring its older rows. When work shares a batch or a foreground
  request can be deferred, the worker still measures each session before it starts.
- **Rebuilding the index is catch-up from empty.** With no index, or with a
  table group emptied by a release, the same path fills it while reads are
  served from what is already committed, and replies say what is missing
  ([query](query.md#replies)). `rebuild-index` on a running daemon builds a
  new index beside the serving one. Once the new index has taken in every
  archive commit, finished summaries and search and synced its files, it
  replaces the serving one under the snapshot lock, unless the archive
  committed more meanwhile, in which case it catches up again first.
  Readers already running finish on their old files, and capture continues
  throughout. Cancelling before the switch abandons the new index, while a
  stop of the daemon leaves it to be gone on with at the next start. The
  daemon begins such a build by itself, at once, when most of the archive
  has no parse in the serving index. Until the switch the serving index takes
  in the sessions readers open, new input, and the newest twentieth of the
  missing bytes ([upgrades](installing.md#rebuilding-the-index)).
- **An index nobody reads yet is filled without what only reads need.**
  This is an index built beside the serving one.
  Its batches store statements only: they compose no session rows, publish
  no transcript lines and defer most read indexes. The message and event
  period indexes stay in place. Only times with an end enter them, saving
  a scan of each table for those few rows. To restore deferred indexes
  and triggers, the writer applies this build's ordered schema steps in an
  empty in-memory database and reads the resulting definitions from SQLite.
  The end of the fill composes
  everything once. Workers resolve ranges of messages
  and events from the stored statements with the code an update uses.
  They close the range cursor before resolving message bodies so the
  writer can checkpoint while they work. The earliest statement of each
  displayed message owns its selection. A later range stops as soon as
  it finds an earlier statement for that same message after applying aliases.
  Event workers read the statements in each range directly, close the
  cursor and look up additional statements outside it by stated and
  displayed ID. The earliest statement owns the displayed event. If the
  event table starts empty, the writer can insert these events without
  probing it for each ID. On resumption it compares any existing rows.
  The writer commits each statement range with its last key. It freezes
  link, document and session names in SQLite temporary storage and settles
  them in key order. Each transaction records its last settled name. A
  restart rebuilds the temporary list and continues after that name, even
  if an intervening update removed earlier names. New statements already
  compose their own changes. Before composition starts, hook naming can
  resume only at the same index commit, because a new statement can change
  an earlier match. The index stays private until the writer
  builds the remaining indexes and marks every session, and each session's
  fold publishes its transcript once. For this first publication the fold
  reads messages and events in bounded pages from the start. It uses each
  message's blocks for both the summary and the transcript, staging lines
  on disk until the writer validates the session. For a timed message with
  one statement the same read supplies its input. With several statements
  the fold counts every distinct contributing input. A later append can resume
  the summary and lay out only the affected suffix of the transcript.
  The index records how far such a fill
  has come, so an interrupted one goes on from there; what arrives once
  composing has begun is composed with its batch. The index cannot be
  selected before the fill has ended. The result equals an index that served
  throughout. An index that serves while it fills publishes as it goes.
- **A part parsed from an earlier state changes nothing.** Dispatch checks
  the queued plan against its input before decoding. Publication checks
  again for changes during parsing. A stale plan leaves its chain pending
  without reporting a failure.
- **Failures show only while they last.** A chain whose bytes its parser
  cannot read is failed in its state, with the reason. Anything else that
  fails (a busy file, an I/O error) is tried again and shown in `status`
  only while it is failing; it ends when its cause is gone. A read that
  failed for a passing cause (too many open files, a full disk) is tried
  again after a minute; a denied read waits for the file to change.
- **A stop.** After a stop request no task starts; running ones end after
  their part, and nothing more is published.
- **Any order gives the same index.** Bringing in the same inputs in any
  order or division into steps gives the same replies. Property tests over
  generated inputs and schedules check this by comparing replies
  ([testing](testing.md#properties)).

### Index commits

The index writer commits in batches sized by bytes and rows, not by input
boundaries; a growing file is committed in steps, and each record lies whole
inside one transaction.

- **What a reader sees.** Nothing of an open batch until it commits, then
  all of it at once: never part of a group. A batch's session rows commit
  with it or its sessions read as pending until a later commit composes
  them ([composition](#composition)). Summaries and search entries are
  computed from committed rows. A finished background summary can share
  the next batch when its rows are already queued. The writer checks
  the summary against those changes before publishing it. A flush or a
  waiting reader ends the batch as usual.
- **When a batch commits.** At once when someone waits for it: a live
  capture, an import finishing or failing, a flush, a waiting reader, a
  stop. A live change arriving during catch-up joins the open batch and
  commits it, so it is readable as fast as with no catch-up running.
  Before committing live rows, the writer takes one more group already
  waiting at the front of the queue if it has room. It never waits for a
  neighbour or crosses a flush to do so.
  Otherwise the batch is bounded in time, rows, input bytes and log size;
  the bounds are documented in `crates/store/src/writer.rs`.
- **Authored writes do not wait for a batch.** A note, tag or other authored
  write takes only the short snapshot lock that readers and full-text
  commits also take. What follows in the index from archive commits alone
  (alternate text and its search entries, import membership, the inputs'
  activity order) is applied by the index writer from the commits after the
  positions it keeps.
- **The log limit slows background writes.** Routine passive checkpoints
  run alongside writes. SQLite reuses the copied log when readers allow.
  At the pressure limit the writer holds background work and tries to
  truncate a fully copied log without waiting for readers on its last
  frame. This avoids overwriting a large cold file in place.
  The copy thread
  spaces retries at least 50 ms apart so live writes can continue. Every copy ends with a
  sync of the index file, while writes go on, so the copy that holds them has
  only its own pages to write out. When a
  commit overtook the copy, the next one, which has only that commit's pages
  left, holds back every write for half a second: captures that follow each
  other without a pause would otherwise overtake every copy. If that copy
  needed longer than its hold, the next hold lasts twice as long, up to 4
  seconds, until the log has been emptied: how long a copy and its sync take
  is up to the drive. A reader that keeps the log never lengthens a hold and
  ends it at once, since holding writes would not help. Writes that were held
  go on before the next hold begins. The archive has them already; what waits
  is their row in the index. On a drive that needs more than 4 seconds even
  for so short a copy, the log grows until a copy is faster or writes pause.
  The limit is a threshold, not a disk quota. After a minute the writer
  resumes background work too. Each later copy triggered by log growth
  still gets one brief hold on all writes if a commit overtakes it. If that
  retry also falls behind, the writer waits for the next interval of log
  growth before copying again. A read with no deadline can pin its snapshot
  indefinitely, so the log can grow by every subsequent commit until that
  read ends. Ending it or silently advancing it would either interrupt the
  query or combine answers from different commits. A new read sees the
  later commits. The thresholds are in `crates/store/src/writer/log_copy.rs`.
  A fill nobody reads uses a larger limit.
- **The parser for stored bytes** is selected from the archive's format and
  recorded path, never from what a source holds now.
- **After a crash or a failed commit** the index is at its last committed
  batch. A failed batch is rolled back whole and its waiting callers are
  told. Its inputs are still pending by their chains' parse positions and
  are read again from their stored bytes; earlier batches are not.
- **A unit joins its batch without a savepoint.** Before a unit changes a
  row it checks, read-only, the races that refuse it: its input changed
  after planning, its chain was parsed again, a part does not start where
  the stored state ends, a longer reading overtook a replacement. Those
  refusals leave the batch whole. A unit refused after it changed rows
  rolls the batch back: the units already in it are answered as stale and
  read again at once, without a failure or a retry delay, and the refused
  unit's input gets a batch of its own next time, so a unit that always
  fails takes down one batch at most. A batch that storage or SQLite ended
  (a full disk, an I/O error, a trigger's `RAISE`) is reported as the
  writer's failure, as before. `status` counts the units refused and the
  batches lost. A savepoint per unit made SQLite copy every page each
  statement changed into a statement journal that spilled to disk: during
  a rebuild from empty that journal was several times the index's growth
  and about a third of the writer's time.

### The index's table groups

The index's tables are in groups. Each group has numbered SQL files and a
rule version for what the code beside it writes. The index's meta records
the rule and how many of the files it has. A release changes what a group
needs, and the open path does only that work:

| Group | Holds | Depends on |
|---|---|---|
| `base` | the index's meta, the key of each input | — |
| `parse` | each chain's state and what its parse states, texts and content groups, unexpected fields, and the sessions, messages, blocks, tool calls, events, documents and links composed from the parses, including duplicate marks, active paths and their cross-session dependencies, transcript lines and cursor state | `base` |
| `key_blocks` | compact lookup keys for unmerged text, content group, event and event statement rows | `parse` |
| `summary` | delayed session summaries and fold checkpoints | `parse` |
| `spawn_cards` | first call position of each spawn, including links with no known call | `parse` |
| `work_indexes` | indexes for session tool counts and repository comparisons covering calls that worked, spans that used the start, wall time and pricing inputs | `summary` |
| `places` | what each directory was over time, composed from the statements about it | `parse` |
| `live` | live intervals, processes and their resource counters | `parse` |
| `search` | text folding and tokenization, search membership, the tool-call trigram index, alternate text, the prose index and the tool output database | `parse` |
| `capture_facts` | inputs' activity order, each archived chain beside how far it is parsed with totals of those rows, side files and the sessions they belong to with their totals, import members | `parse` |

What a change costs:

| Change in a release | Cost | Reads meanwhile |
|---|---|---|
| a parser fix (one origin's parser version) | that origin's chains are parsed again, newest first | the earlier parses serve until each chain's new parse replaces it |
| `spawn_cards` alone | SQLite resolves existing links against transcript lines in the opening transaction | down for the restart, no messages reparsed |
| the `key_blocks` group alone | the writer reads unmerged keys from their rows once and saves complete blocks between batches | no reparse or summary work |
| the `work_indexes` group alone | SQLite builds the indexes from existing summaries in the opening transaction | down for the restart, no summaries queued |
| a session summary rule | that summary is computed again for every session, newest first | sessions show without that value until computed; replies say so |
| a table, index or column added to a group (its next SQL file) | SQLite adds it in the opening transaction | down for the restart, nothing recomputed |
| change only how fold checkpoints are saved | convert or discard the affected resume hints in a numbered SQL step when needed | published answers stay available, a missing hint costs a longer read on the next change to that session |
| what a group's rows mean (its rule version) | the group and the groups that depend on it are ordinarily emptied and recomputed, newest first | the other groups serve; replies name what is missing |
| the rule of the `base` or the `parse` group | rebuilding the index: catch-up from empty, in a new index file | sessions appear newest first as their rows commit |
| the next SQL file of an archive file | run at open in one transaction with the file's new version | down for the restart |

A message statement is keyed by input, chain, and the message and
conversation the source names, so two ChatGPT conversations that name the
same node in one export each keep their statement. An event statement is
keyed by input, chain and event; when an alias changes an event's
content-derived ID, the statement also records the ID it is shown under.
The displayed message selects one statement, and its session, position and
names can differ from those the source stated. Moving a statement to
another message makes both the old and the new message select again. When
a transaction commits, the chosen statement and the statements supplying
other fields all belong to that message. Changing which statement is shown
leaves the original evidence in place.

The writer checks a page of incoming IDs together for existing messages.
If neither those IDs nor copies of them are displayed, it can defer the
single-statement inserts without reading each displayed row. Any immediate
publication ends that shortcut, because a conversation may have gained a
copy under another ID. Selection still considers all source statements.

During an explicit reread the visible rows keep the old parser's version
until their replacement commits. A parser change can change which
conversation owns a shared node even when the statements compare equal.
Every group but `base` depends on `parse`, so a changed
`parse` group would leave only rows computed again from inputs.db, at the
price of dropping most of the index: SQLite frees a dropped table's pages one
by one, minutes for an index of a few GB. A new index file costs nothing and
fills the same way. A group recompute runs at idle priority after live
inputs. A stop during it leaves the group partly filled, and the next start
continues it. The `parse` group holds the chain statements and the displayed rows
composed from them; both are rebuilt from stored originals. An
emptied `search` group selects fresh search files because text and block keys can
be reassigned when rebuilding the parse rows. The writer releases the old
files and attaches the selected set. Tool-call triggers need their prior
postings on the first edit, so the schema transaction rebuilds those
postings from the existing calls before any catch-up. Search threads
then fill the separate files through the usual queues.

### Targets

Measure elapsed wall time on the reference workstation. Use a fixed
population and identify the inputs, revision, memory and CPU limits, and
cache state. Two different starting points matter.

* **Rebuilding the index from the stored originals** should take about one
  hour, ideally 45 minutes: start with the archive and an empty index, and
  time ordinary catch-up until everything is visible.
* **A first capture from the sources** can take 90 minutes end to end:
  start before the tools' files and exports are found and read into an
  empty archive, and include storing, parsing and making the result
  visible. Report the time spent reading and storing sources separately
  where it overlaps other work.

Stop both clocks when the expected messages are visible, search covers the
population and session summaries are computed. A run stopped early records
the time and the work done by then. Name any failures or exclusions. Recent
sessions must be readable within the first minutes; measure foreground
latency and check that new arrivals are kept and caught up. Report files
that arrive during the run separately from the fixed population. (An
earlier ten-minute target for the whole population is withdrawn; earlier
measurements keep their original workloads and timing boundaries.)

Compare matched representative inputs before a costly full run. Report
absolute times and coverage for each sample. A sample or a rate projection
cannot establish a full-population time. Use throughput, including the
40 MB/s fresh-file benchmark, to diagnose stages. The targets are goals, not
release conditions; [release measurement](testing.md#release-measurement)
says what is measured before a release.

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

The process entry point starts thread accounting unconditionally. It also
reads [development logging switches](development.md), including
`POLYLOGUE_LOG_PERFORMANCE`, once before starting workers. That switch and the
times stamped on log records, stages and slow statements are the exception to
passing configuration and a `Clock`: they belong to process-wide diagnostics
that only `status` and the journal show, and nothing stored or queried depends
on them.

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
the `store` crate, with one deliberate exception: each query field's rule is
declared beside the published field in `crates/query/src/fields/declarations.rs`,
so a field's name and its SQL fragment change together; the store expands those
fragments. A store test runs the column SQL of every field that has one, special fields included, against an empty index; filter-only fields (such as `since` or `similar`) are covered by the query tests. No
other crate opens SQLite. Clients of the daemon receive typed
replies, never connections or SQL.

An archive location names its files and its lock. The process that opens
the archive under that lock owns the state shared by its readers and by
index switches. Every pool of serving connections shares that owner, so
resetting it invalidates prepared reads in every pool, including reads on
an older index generation still in use. A local read-only look at the
installed index (without the daemon) takes the same snapshot lock and
keeps its own files open; it cannot serve requests or write vectors.
Releasing the archive lock cancels the owner's remaining reads.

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
