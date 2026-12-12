# Archive

What Polylogue stores and how it reads it: the archive files and what each row is, stored inputs and their chains, why nothing is deleted, parses and repeated chains, text, how stored formats change, parsers and their parser versions, independent goldens, field accounting, the data the trace view reads, and format drift. Where inputs come from is in [capture.md](capture.md); the parsed model the parsers produce is in [sessions.md](sessions.md). The directories and the durability order are in [architecture.md](architecture.md#stores); the segment container that holds the bytes is the common [hashed-blobs](https://github.com/Sinity/polylogue-sinex-common/blob/master/crates/hashed-blobs/README.md) crate.

## The archive files

The archive is the directory `archive/` of the archive home. Each file has one writer, and no transaction writes two files ([architecture.md](architecture.md#stores)). Every database carries its own `meta` table with `archive_id` (equal to `archive.json`'s, so a file from another archive is refused) and `commit_number`, raised once by each committed transaction; every row records the number of the transaction that wrote it.

Readers briefly lock `archive/` itself shared while opening a snapshot across files. Archive commits, full-text publication and index installation take the same lock exclusively while becoming visible. This lock uses the directory's inode, so alternate paths to the same directory share a lock and replacing a database leaves the lock in place. A restored copy has its own directory and needs no lock file or writable directory for reads. Restore the entire directory while Polylogue processes using it are stopped.

**`archive.json`** names the archive: its random `archive_id`, written when the archive is created, its `mode` (`standalone`), and the format number of each database (`inputs`, `authored`, `queries`, `vectors`). It is written first, synced, before any database, and replaced whole (written aside, synced, renamed).

**`segments/`** holds the input bytes: `00000001.seg`, `00000002.seg` and so on, each a sequence of seekable zstd frames holding blobs. New bytes are appended to the newest segment; after about 4 GiB the next blob group starts a new one, and a group is never split across segments. `committed-length` beside them records how far the newest segment was committed, for the open path ([architecture.md](architecture.md#durability)).

**`inputs.db`**, the capture record. Its metadata holds the cursor signing key across index rebuilds. One row is:

| Table | One row is |
|---|---|
| `machine` | one host name seen with one machine ID |
| `segment_file` | one segment file and how far it is committed |
| `blob` | one blob: its hash, length, stored length and where its frames are |
| `input` | one input: a file at one location on one machine, a file a tool names by a provider ID, or an imported file named by its content; with its origin |
| `revision` | one distinct content of an input, never deleted: its number, chain, length, how it was produced (`first`, `imported`, `appended`, `rewritten`), when its bytes were read and the file's times then |
| `chain` | one chain, with the earlier chain of the same input its bytes agree with for longest and through which byte |
| `extent` | one range of a blob placed at an offset in a chain's bytes |
| `observation` | one time an input was found at a path, with its kind, the machine's host name at that time and the file's facts ([stored inputs](#stored-inputs)) |
| `container` | one container file (ZIP, tar, tgz, tar.zst, zstd) recorded without its bytes: its BLAKE3 hash, format, length and member count |
| `container_member` | one member of a container in the container's own order: its path, kind (file, directory or a nested container with its own `container` row), decoded and packed lengths, checksum and modification time when known, and the member's input |

**`authored.db`**, everything people and agents wrote. Every stored value is decided when its request is prepared and carried in the request's record, so a host that applies the same records in another order stores the same rows: the events of a delivery, chat action or import job are in order of their time, then the request that wrote them, and a file's commit numbers order only its change feed. One row is:

| Table | One row is |
|---|---|
| `request` | one authored request, with its outcome and effect |
| `line_receipt_owner` | one accepted line with portable receipt metadata, recording whether this archive accepted it for execution |
| `line_step_receipt` | one ordinal of that line and the digest of its exact authored request, outcome and effect |
| `annotation` | one annotation revision: a note, tag, setting, saved query name, rubric value or any other kind ([annotations](annotations.md)) |
| `annotation_link` | one reference an annotation revision makes, in one role |
| `annotation_current` | a revision's one state in its family (`current`, `superseded` or `withdrawn`), written with the links it follows from |
| `annotation_key` | one key a revision holds, so the write path finds a key's current holders and a conflict check finds a revision's keys |
| `annotation_source` | one input chain that carried an imported annotation, and who imported it |
| `alternate`, `alternate_part` | one alternate revision of a text, and the text that stands for one part of its source ([alternates](annotations.md#alternates)) |
| `saved_result`, `saved_result_row` | one query result kept as it was, cited as `result:<id>`, with how its rows read, and each of its rows and match rows by ordinal ([saved queries](saved-queries.md#saved-results)) |
| `delivery`, `delivery_event` | one text prepared for a model's context, with its exact bytes, and each thing that happened to it ([agent context](agent-context.md#deliveries)) |
| `notice_state`, `notice_event` | one notice evaluator's saved state, and each event it recorded against a delivery ([operations](operations.md#notices)) |
| `chat_action`, `chat_action_attachment`, `chat_action_event` | one chat turn the operator asked the extension to draft or submit, its files, and what happened to it ([extension](extension.md)) |
| `import_job`, `import_job_event` | one request to the extension to capture a web chat's older history, and its progress |

**`queries.db`**, the request log of queries. One row is:

| Table | One row is |
|---|---|
| `query` | one query object, by the hash of its normal form, with its definition; its first run is the run with the least start time, then the least run ID |
| `query_dependency` | one dependency of a query object on another query, a saved name or a result |
| `query_run` | one query execution: its begin record and, once it ended, its outcome, in either order ([saved queries](saved-queries.md#query-objects)) |

**`vectors.db`**, paid embeddings. One row is:

| Table | One row is |
|---|---|
| `vector` | one vector: one text, one embedding key, one chunk of the text |
| `vector_failure` | one text the provider permanently refused for one embedding key |
| `query_vector` | one query text's vector for one embedding key, kept so it is paid for once |
| `key_revision` | a counter per embedding key, raised by each write of that key, so a cached vector set knows it is current |
| `provider_call` | one request sent to a paid embedding provider: its model, its tokens, how many of them were inside the model's free allowance and what the rest cost ([search.md](search.md#spending)) |

Archive tables carry no `CHECK` lists of enum values: the row codecs refuse an unknown value on write and on read.

## Stored inputs

- **`input → chain → extent → blob`.** An *input* is one source object: a file, a capture log, a container member, or a row-dump stream. Each read of it that adds bytes extends its *chain*; a new chain starts only when the source holds a byte that differs from the stored byte at the same place. *Extents* name byte ranges in *blobs*. A chain only grows: a step's new bytes are placed at the chain's stored end, each revision of a chain is at least as long as the one before, and a stored extent never changes, so every revision reads back as it was stored. A step that would shorten its chain or place bytes over stored ones is refused.
- **Growth is a candidate for append.** Before reusing stored bytes for a mutable file, capture compares every byte of the proposed prefix with the stored chain. For a provider-named input this also applies to copies at other paths, including decoded copies. The inode, length, timestamps and a matching tail do not establish that the prefix stayed intact. When the prefix agrees, only the suffix is new archive data. A line input continues parsing at its committed record boundary.
- **A document its source saves whole is stored as chunks.** A document origin's file (an export, a JSON or Markdown document saved again) changes in place rather than growing, so a revision that changes it starts a new chain. Its bytes are cut into content-defined chunks (the common chunker's 16, 64 and 256 KiB minimum, target and maximum), each stored as a blob of its own, and the revision's chain has one extent per chunk in order. A revision that changes one place shares every other chunk with the revision before it, so only the chunks around the change are stored again. Bytes that make one chunk are one blob, as are appended bytes, imports (named by their whole bytes) and every other input. The bytes are cut the same way in both modes ([primary-mode.md](primary-mode.md#bytes)) and always read back exactly.
- **Blobs** are content-addressed and live in the segment files. Storing appends them and syncs once for all the stores waiting together, then records their `blob` rows, with how far the segment is committed, before it returns; the extents that cite them commit afterwards with the input's rows. A blob stored before a crash is found by the resumed store and not stored again; a tail no blob row names is cut when the segment opens. Appending checks the prepared length and encoded hash while it copies the bytes into the segment. The segments are the stored record of every captured input, not a cache of bytes that still exist at the source, because tools prune and rewrite their own files.
- **An input is named as its origin declares.** A file a tool keeps at one place, matched by a declared [location](capture.md#roots-locations-and-the-ignored-list), is named by the first 32 hex digits of BLAKE3 of the machine name, a zero byte and the real path's bytes (its directory's symlinks resolved, so a file reached through a linked directory is one input), so a move or another machine makes another input. A file the tool moves or compresses itself is named by the *provider ID* written in it and the machine: a Codex rollout that names its session is `codex:rollout:<session id>@<machine>` wherever it lives on that machine and however it is compressed. An incomplete first record is retried as the file grows. A complete first record without a session ID is kept at its location with the parse refusal described in [Capture](capture.md). An imported file is named by its *content*, the full BLAKE3 hex of its bytes, and is recorded in one commit as one chain of those bytes, the same on every machine.
- **Every input has one writer.** An input is either tied to one machine (a location, a provider ID) or is its content, which is the same bytes wherever it is imported. No two machines ever write chains of one input, so a chain's number is its writer's own and chains are never renumbered ([primary-mode.md](primary-mode.md#several-machines)).
- **Observations** record each time an input was found at a location as the location changed: `first` (a location's first revision), `appended` (growth at a different location, after a disappearance, on another inode, or in a container or tool database), `rewritten`, `deleted`, `back` (seen again holding no byte its chain lacks: a stored revision, or fewer bytes of its chain, with the length seen) and `imported`. For a plain file still present at the last observed path on the same machine, device and inode, the revision alone records the length, read time and file times. A container or tool database also needs an observation because the revision alone cannot describe the encoded file or the database log. An observation names its location by the bytes read and keeps the host name its machine had when it was made, so renaming a machine leaves earlier observations under the name they were made under. An observation stored before observations recorded the name gets it when the file gains the column: each such observation recorded its machine's name in the `machine` table with the time that name was first seen, so an observation whose machine had been seen under exactly one name by its time was made under that name; when the machine had been seen under more than one name by then, which one it was made under was never recorded and the name stays unknown; the latest one is the one with the largest ID, which begins with the commit number. **A file that disappears is an observation, never a deletion.** A file that comes back, or is replaced at its path by another inode, continues its chain while every byte it holds equals the stored byte at the same place: the same bytes, or fewer, are observed `back` with the length seen; more bytes are appended; and only a byte that differs starts a new chain. A rewrite whose bytes are exactly those of an earlier chain of the same input continues that chain with a revision of its own and no new extent, so the same bytes never make a second chain. A device number alone does not change a file's identity, because mounting assigns it (btrfs subvolumes, network and FUSE mounts).
- **Which chain of an input is newer is decided by the commit order of the machine that wrote it**, never wall-clock time. Chains are compared only within one input.
- **A new chain records where it stops agreeing with what came before.** With a new chain `inputs.db` keeps the earlier chain of the same input that the new bytes begin like for longest (the newest of equals), and through which byte, as compared when the chain was stored. The value is fixed then and never changed. How far any two chains of an input are known to agree follows from these values without reading a byte: at least as far as the shortest agreement on the way from one to the other. The known agreement is never longer than the true one. It is recorded with the bytes so that no build compares bytes to find it ([Readings](#parses)).
- **Compressed Codex rollouts.** The chain holds the exact decoded bytes across all frames. Each distinct zstd file is recorded by the BLAKE3 hash and length of the entire encoded file in `container`, with one `container_member` naming the rollout input and its decoded and packed lengths. These rows commit with the observation, including on a same-inode append. Recompression of a stored revision records a `back` observation without adding a revision. Separate copies keep their own file facts even when they share an input. The archive can replay the rollout without the source file. It cannot reproduce the original zstd encoding from the hash.
- **Export containers are recorded, not stored.** A ZIP or tar import stores each member as its own input, named by its content, and records the container in `container` and `container_member`: names, order, sizes, checksums and times, and the container's own hash, so the same file imported again is recognised. The container's bytes are not stored; identical member bytes are stored once with every observation kept. Where and when a container was imported is on its members' import observations. A repeated import at the same receiving location, with the same machine, author and member bytes, keeps its import namespace and adds no observation; a change to any of those establishes a new namespace.
- **Tool databases** are inputs of row dumps ([capture.md](capture.md#tool-databases)).
- **Keep every acquired original.** The archive holds the originals it has acquired. An index caught up with those originals says nothing about what a provider or filesystem walk exposed. Inputs that only an earlier store still holds arrive as ordinary files through `import` ([capture.md](capture.md#import)); there is no reader for an earlier store ([Evolution](#evolution)).

## No deletion

Polylogue keeps every input, and can parse it again at any time; the deletion stance is stated in [architecture.md](architecture.md#deletion).
- **Re-parse is not deletion.** It replaces a chain's parse with a new parse of the same stored bytes, in one transaction.
- **Stored text is kept as written.** Polylogue stores and serves text like a text editor does, with no secret detection or masking. If a secret in history matters, the user (or an agent asked to) edits it out of the source file; both revisions of that file stay in the archive.
- A conversation that disappears upstream (absent from a complete newer export, deleted in Drive) is marked `source: gone` and keeps its rows. Deleted in Drive is what the newest chain of the Drive collector's listing states ([capture.md](capture.md#ai-studio-through-drive)). A complete export is one that lists every conversation of its account (ChatGPT, claude.ai and Grok exports): one input, or every input of its import. It is newer than a conversation when it holds a message later than the conversation's last activity, so the mark depends on the exports' contents, never on the order they were imported.

## Recovering the historical hook inputs

The hook compaction's original maps describe immutable imports with one revision and one whole-blob extent. The offline `restore_hook_originals` example checks those maps with `--check MAPS` and can admit them to an existing, stopped archive with `--restore MAPS ARCHIVE_HOME`. Check the map files against their independent backup receipt before using them. The capture writer verifies each referenced body by size and digest before attaching it. It writes ordinary input rows and preserves the original observation IDs and paths. A later sighting gets a local position after the revision's acquisition so the revision and parse readers keep the acquisition evidence. The batch publishes both positions atomically. An exact retry writes nothing, and an interrupted run can resume by reading the same maps again.

The original hook layouts are parsed using the acquisition observation. Hook
events with a producer ID are keyed by session and invocation ID. In the
selected historical originals, an unkeyed invocation is identified by its input,
chain and record coordinates. Equal payloads and times can belong to different
invocations. Repeated sightings of the same input do not add occurrences.

Conversion provenance is established by replaying the preserved converter
against the original maps and comparing each generated carrier stream against
the exact archived revision. From that replay, `restore_hook_originals --select`
reads a JSON line per emitted record. Each line supplies `carrier` (its content
digest), `carrier_start` (its byte offset), `converted` (the full line),
`original_path` (the acquisition path), `original_start` and `original` (the
exact source line). The selection includes complete carrier ranges whose
session, event and data have original readings. The original supplies the
recorded clock when conversion computed a different wrapper timestamp.
Unreadable originals and carrier-only readings leave the carrier contribution
in place. The original and converted bytes remain individually addressable.

On a stopped **copied archive**, `restore_hook_originals --replace MAPS
CARRIER_SELECTION ARCHIVE_HOME` commits the complete original catalog and
selected carrier ranges in one capture transaction. Repeating the exact
selection writes nothing. Ordinary catch-up replaces the affected parses,
including withdrawal of carrier statements that have lost their contribution.
Only selected original and carrier identities receive an interpretation version.

Catch-up commits index work in parts. A replacement run on a disposable copy
qualifies the source mapping and resulting interpretation. Publication on
the serving archive requires the hook transaction in that archive's writer
history. The same archive ID and commit number can refer to different
evidence after a copy accepts its own writes.

Take the construction copy after the serving archive has recorded native
commit identities for inputs and authored state. It can keep accepting writes
while the new generation is built. The prepared-index handoff checks the
native identities of the prefix the new index has taken in and applies the
serving archive's later commits before selecting the generation. If the hook
transaction comes after the copy, tail qualification must include its
captures and interpretation changes. Preserve the previous matched cut until
replacement and independent restore pass readback.

## Parses

A *parse* is what a parser, at its parser version, makes of one chain: one row for each session, message, event, link, document and alias the chain's records state. The index is built from parses and from nothing else ([architecture.md](architecture.md#pipeline)).

- **A parse follows the input bytes and its parser version.** A repeat of the same bytes, framing, input context and parser version yields the same parse. A shared prefix proves the bytes within it. End-of-input can complete a record that the newer input frames differently, and later records can add blocks to a message whose cited byte range is its first statement.
- **A parse is owned by its chain.** Its statements name the input and the chain. A re-parse replaces that chain's statements; a statement the new parse makes again, unchanged, is not rewritten. Parses under older parser versions are not kept, because the bytes reproduce them.
- **Equal statements of one message share their stored content.**
- **A repeated chain needs no parse of its own.** A newer chain repeats an older one once a committed parse of the newer chain supplies the older chain's indexed contributions and source evidence. Recorded byte agreement bounds that proof. An older parse stays available while the newer one is pending or has failed. Status shows such a chain as `repeated`.
- **An older chain keeps what only it contributes.** A shared prefix is an opportunity to omit a duplicate contribution with proven equivalent framing, parser output and provenance. A byte range alone does not cover blocks or links added to its row by an older chain's later records. A document read whole needs a complete equivalent parse before its contribution can be omitted.
- **Which chain speaks for an input.** For each thing an input states, the input's parse of it is that of the newest of its chains whose parse holds it. So a natively named message that a rewrite dropped stays shown from the older chain that held it.
- **A rewrite shows only what it still holds, for content-named messages.** A message named by its content counts only from the newest chain of its input that has a parse: one that the newest chain no longer holds was deleted, or edited into a message with another ID, and stops being shown from that input.
- **Matching bytes and parses carry different evidence.** The trace can name chains which the recorded agreement proves hold the cited bytes at the same offsets. A parsed occurrence and the time a record was first seen require evidence that the source framed those bytes as that record.
- **Every identity hash reads one JSON encoding**: the shared canonical JSON (a domain tag where the identity has one, object keys sorted, numbers as spelled), so no hash depends on map order or on the features serde_json was built with.
- **Times keep their source precision.** A parsed time keeps the precision, quality and bounds the source gave it ([capture.md](capture.md#source-clocks)); millisecond columns used by queries are an index over it and never replace it.
- **Message IDs are stable across re-parse and rewrite.** A message takes the source's own ID where the source gives one. A record without one (an AI Studio chunk, a Codex item, a Gemini page turn or activity entry, a Claude Code record without `uuid`, every Grok CLI and Aider message) is named by its content: its session, a hash of its role and content, and how many earlier messages of the session in the same chain had the same role and content (`<session>~<role>-<hash>-<n>`). A position is never part of an ID, because a rewrite moves positions; an edited message gets a new ID. An unchanged message keeps its ID unless an earlier message of its session with the same role and content was removed or inserted: equal messages are numbered in order, so removing an earlier copy gives each later copy the number one lower (`A X A` rewritten as `X A` gives the remaining `A` the first `A`'s ID). Equal messages say the same thing, so a note on the removed copy then names the copy that remains, and the former ID of the last copy reads as missing; nothing rewrites the note. The kind of ID is recorded with each parse row (`id_kind`).
- **Only typed content names are numbered.** A parser marks each message it names by its content (`id_kind`); when a chain's names are resolved, only those messages are numbered and only the references that name them renamed. A provider's own ID, or text in an event, that is spelled like a content name is kept as the source wrote it; the message IDs inside an event's data are renamed only in a compaction boundary's typed fields.
- **A split response has one content occurrence.** If its first record has no native ID, that record's content names the response. The continuation records contribute blocks and leave aliases for references to them.
- **A longer statement keeps its first occurrence.** When an appended record supplies more blocks for a message already read, the re-emitted row at the first record's position keeps that message's occurrence number.
- **A stored row never reads as a default.** A stored name the model's enum does not have, an ID that does not parse, unparseable attributes or a negative count is a read error naming the row or column; it is never read as a user message, empty attributes or a skipped row.
- A complete message parse records its block count. A partial parse also records the original positions it holds. Displayed records use their blocks' positions directly and store the original count only when some blocks are missing.
- Which route's parse of a conversation is shown, field by field, is in [sessions.md](sessions.md#one-conversation-through-several-routes).

## Text

- **Each distinct text is stored once.** A text is the prose of a block, a tool's output, the body of a document. Its identity is BLAKE3 of its UTF-8 bytes. The index has one row for each distinct text and one copy of its bytes; message bodies, blocks and transcript entries hold the text's key and never its bytes. A message read through five routes, a prompt copied into fifty subagent files and a tool output a rewrite repeats each cost one copy.
- **Text is held in the index, not read back from the stored input.** A session can be read and searched when its bytes are not at hand (in primary mode, with Sinex unreachable), and reading does not depend on running a parser.
- **Texts read together are stored together.** A text's bytes are in a content group of texts ([Content](#content)): the texts of one parse one after another, up to about 64 KiB, or one longer text alone. The texts of one session lie together, and consecutive reads from one group decode it once. Bytes of a text that an earlier group already holds may stay in a later group beside new texts; they are never read.
- **Full text names a text by its key in this index; vectors name it by its hash.** There is one full-text entry for each distinct searchable text, and a hit reaches its messages through the blocks that hold the text ([search.md](search.md#index-maintenance)). A key a removed text had is never given to another text. Vectors are keyed by the text's hash and the embedding key in `vectors.db`, outside the index, so replacing the index never loses or recomputes a paid vector. Each text also records BLAKE3 of its NFC form for request lookup; several raw spellings may share it.
- **A parse holds its body's text keys by local block position.** The keys are stored with the message or document parse. The index counts a text once per holding parse, even when that parse uses it in several blocks. Within a publication transaction, the writer combines changes to the holds of alternate message statements per text, including when composition moves a statement onto or off its shown row. A text leaves with the last parse that holds it, together with its search entries, in the transaction that removes that parse's claim.

## Content

- **Each content is stored once.** A message parse's content is its fields, then each of its blocks with its text moved to its text row, and apart from each block its structured value (a tool result's data); an event parse's content is its fields, then its data. That content is stored once, in a content group, and nothing else in the index holds those bytes: the parse row and the session rows hold keys, times, hashes and small columns, and a reference to the piece. A session's block names the piece of its message's main-route parse that holds the block, and a session's event the piece of the parse it shows; the event's session and the message it follows are its own columns, since a copy's event is shown under the names its session gives.
- Complete observations of the same message version can name the same packed bytes, including across replacement of a chain's parse. The writer checks the packed value before sharing it. Each observation keeps its own chain, source range and block positions, and the bytes stay live while any observation names them.
- **Content is compressed in groups, in the order it was read.** A content group is one zstd frame of pieces laid one after another as a parse worker wrote them, up to about 64 KiB, or one longer piece alone; a group holds texts, or parses' content. A reference is the group, the start and the length in its decoded bytes, so neighbouring rows read from one decoded group, and a parse's content is read whole without its texts.
- **A block's position is its source position when they agree.** Partial messages can retain a block whose source position differs from its position among the retained blocks. Only those differing positions need a second index. Reads by source position also use the ordinary message position index.
- **An opaque payload stays in the stored bytes.** A value no search, count or read uses until it is shown, and that the input keeps byte for byte, is not copied into the index: a Codex reasoning item's encrypted content, and the history a Codex compaction restates. The parser names where it is (the record's byte range in its chain and the value's JSON pointer in the record), and the index holds that place in the value's stead. A read of whole values (an export, a message or event read as data) takes the value from the stored bytes; a text read shows that the reasoning is encrypted, or that a compaction restated history, without reading it. A message or event read while those bytes are not at hand still reads, with the value's place where the value would be; an export needs the bytes. A message's version is its content hash with the value in place, so it does not change with where the value is kept.
- **A group's bytes are in the index's content file, written once.** The groups are most of the index's bytes. Each is appended to `index.db-content`, the file beside the selected index catalog, and its row in the index says where it starts and how long it is. A row's bytes inside `index.db` go to the index's log and are then copied into the index; appended to the content file they reach the disk once. The file is synced before any index commit that names bytes in it, so a committed group's bytes are there; bytes appended by a transaction that did not commit are named by nothing and stay as unused space, as a removed group's bytes do, until the index is built again, which starts the file empty. Readers take a group through the index, which reads its bytes from the file.
- **A group never changes and its key is never given to another group.** A group is named by the hash of its compressed bytes, so a group a later step or another worker brings again with the same bytes is the same row. A group leaves, in the transaction that removed the last row naming it, once no text, message parse or event parse names it; the session rows name only pieces of the parses present, so nothing else can.

## Evolution

- **No reader for an earlier store.** There are no importers for stores written by earlier builds of Polylogue or by Python Polylogue, and no reader for an earlier version of any of Polylogue's own formats. An archive home in an earlier layout is refused at open, unchanged. History arrives as ordinary files, in each tool's own layout or as a Polylogue bundle, through the ordinary `import` ([capture.md](capture.md#import)); moving to a new layout is a fresh archive that captures and imports its inputs again ([installing.md](installing.md#upgrades)).
- **An archive file only gains.** Each archive database has a format number, recorded in `archive.json`. The format consists of a base schema and an ordered list of additions, each a new table, index, view or nullable column; an addition that adds a column may set it on existing rows from what the file already records. A released addition is never edited. At open, a supported file gains any remaining additions in one transaction before `archive.json` is rewritten. If the process stops between those steps, the next open verifies the file's schema and archive identity and updates the recorded format. Polylogue refuses to open a file older than the recorded format, newer than the build supports, or inconsistent with its declared schema (exit 78). Nothing renames, drops or changes a stored value of an archive file, because they cannot be recomputed. One exception keeps a file in one shape: an addition that gives a type to facts an earlier format held only as text also writes those facts into the stored copies of the same record (a request's write and its effect, whose content hash is computed again), in the same transaction; the text it read stays as it was. A row such a conversion cannot read (a stored value this build cannot parse) is refused by name, with the schema refusal's exit status, and the file stays at its format.
- **The index changes by group.** Each table group of the index has an identity (its SQL and the rule version of the code that writes it). At open, a group whose tables or rows changed is emptied with the groups that depend on it, and catch-up computes them again while the others serve. A change to the base or parse group starts a new generation from the originals ([architecture.md](architecture.md#the-indexs-table-groups)). A parser-version change re-parses exactly the chains it affects ([Parsing](#parsing)).
- **An index must prove the history it used.** Each numbered commit to `inputs.db` or `authored.db` records a random identity in that file's `commit_identity` table. An index transaction records the greatest position it consulted in each file and that commit's identity once the archive writer has synced it. This can be ahead of the contiguous progress that catch-up reports, especially during newest-first fill. The unfinished interval only orders the remaining work.
- Installed, observed and prepared indexes must match the archive identity and both histories through those positions. Copies can have equal counters after accepting different writes. An observer refuses an unproved generation. Ordinary open starts a fresh generation and catches up from the archive. A rejected prepared index leaves the selector unchanged. A verified candidate must finish its interval and catch up through both current positions before selection. A commit during file sync returns it to catch-up. Readers already started keep their files and snapshot ([durability](architecture.md#durability)).

### How the stored layout changes

Every released state of the stored layout is recorded as a schema snapshot in `crates/store/src/schema/snapshots/<n>/`: each archive file's SQL with its format number, and each index group's SQL with its rule version. Every snapshot lists all files and groups with their numbers in `numbers.json`. A file or group that has the same SQL as in the preceding snapshot uses that declaration again. The store's ordinary test suite opens each distinct archive file layout and every recorded combination of index groups with the current code. It passes only when each archive file opens, gains this build's additions in place with its rows intact and then equals a newly created file, and when exactly the index groups whose rule version moved, with the groups that depend on them, are recomputed, and the index schema then equals a fresh one. Any other change fails the test with the table, index or column it touched. The newest snapshot must equal the current schema files.

So a change to a schema file is one of two things: an addition appended to the archive file's format, or an index group's raised rule version, which recomputes that group and its dependents. After it, record the next snapshot:

```
cargo test -p polylogue-store --lib --features fixture -- --ignored --exact schema::tests::evolution::record_the_schema_snapshot
```

The recorder appends a snapshot only when the declarations or their numbers change. A snapshot whose index no deployment still holds may be retired; copy any SQL it supplied to the first remaining snapshot that needs it so that layout stays the same. The history only moves forward: the newest recorded snapshot is never removed, and no format number or rule version goes down. `cargo xtask schema-history --base REV` checks that against master on every pull request and staging commit.

## Parsing

### Parsers

- **One parser per origin, written from format knowledge.** Each parser carries the full knowledge of its origin's formats in every era (Claude Code todos, history and orchestration; Codex; Hermes; the Antigravity RPC; Gemini CLI sidecars; ChatGPT attachment resolution) and reads records as they are; there are no repair passes over parsed rows.
- **A malformed record is presumed to be Polylogue's bug.** It is counted per input with its reason, never skipped silently.
- **Origin, format, route and harness are separate coordinates.** A record's model field is trusted over the harness name: a DeepSeek model running under the Claude Code harness is DeepSeek.
- **Parsers are pure.** What a parser makes of a record depends on the bytes of its chain up to the end of that record and on nothing else: no stored state, no other input and no lookup in the index. What it carries from one record to the next is bounded by what is still open, never by how much it has read ([architecture.md](architecture.md#parsers)).
- **Rows name things as the source names them.** A parent, a tool call, a link's ends and a record that stands for another are written into rows by the names the source used, and are joined to what they name afterwards: within the chain when its parse is formed, within the session when it is composed, and across sessions when read ([sessions.md](sessions.md#names-and-references)). A parser never waits for, looks up or remembers the thing a record names.
- **Markup** (`::kind(args)` in transcripts) is designed and not built: no parser extracts it yet. As designed, it is extracted at parse time into annotations authored by the message's author, with IDs derived from the origin, message and marker line (never its position) so a re-parse writes the same annotations ([markup](annotations.md#markup)).

### Parser versions

- **Each part of the parsers declares a name and a version.** A part is one origin's parser (`codex`, `chatgpt`) or a piece several parsers share (`record-readers`, `content-names`, `export-reader`, `inline-bytes`). Its name and number are written beside the code it versions, in ordinary words, and never derived from where that code lives, so moving or renaming a module changes no stored version. Automatic re-parsing follows changes to the stored bytes or the version of a part the origin reads with. There is no index-wide version. A new build with the same part versions leaves the parses current. A parser fix that changes what a chain yields raises its part's version.
- **An origin declares its parts once.** Every origin with a parser includes the shared record readers, command reader, content names, export reader and origin table, then its own parts; origins without a parser include only the record readers, command reader and row-dump reader. The parser version is the ordered list of those names and numbers (`record-readers=1,…,codex=4`); source bytes are never hashed. Status and errors print that list. Every piece of code an origin's parser runs belongs to a part the origin lists. Each origin's synthetic fixtures are parsed in a test that records their output with the origin's parser version and fails when the output changes while the version does not, so an origin that leaves out a shared part it reads is found when that part changes what the fixtures yield; a change that no fixture exercises, or one outside the parsers' own code (model types, external crates), still requires the author to raise the affected part's version.
- **A chain is in one of three states**, stored in one row of the index and read back as one value by every reader; one function, from that state and what the archive says of the chain (its stored length, whether a newer chain repeats it, its origin's parser version), answers whether it is pending, and another how it is shown.

  | State | Meaning | Shown as |
  |---|---|---|
  | no parse | the chain has not been parsed, is repeated by a newer chain ([Parses](#parses)), or its origin has no parser | `parsing` while it is pending; `repeated`; `no_parser` |
  | parsed to a length, under a parser version | the parse holds every complete record within that many bytes, and the state records the stored length the parser saw | `done`; `waiting` with the length, while a record is still being written past the last complete one; `parsing` while the chain is stored further than the length the parser saw |
  | failed at a parser version, with the reason | the parser could not go on at a record; the rows of the records before it are kept and the state names the place | `refused` when the input failed its origin's shape check; `failed` with the error otherwise |

- An explicit reread (`dev reparse`) makes the origin's chains pending from the beginning. Their visible rows keep their parser version until replacement commits. Neither a byte checkpoint nor an export cursor carries over, even when the parser version is unchanged. The new scan supplies the activity time. A replacement without a scan withdraws that time regardless of route.
- Otherwise a chain is pending when its stored length differs from the length its state saw, when its parser's version differs from its state's, or when it is finished and its state still waits at a suffix (the same input was imported after it was captured with a record still being written: that record is now whole). A chain that grew past a complete state goes on from that state when the state keeps what the parser carries; otherwise it is read whole again. Without an explicit request, a failed chain is tried again only when its stored bytes or its parser version change. Restarting the daemon leaves the failure in place. A failure to read the first bytes of an input that has no stored chain is a source's failure, tried again when the file changes.
- **A part of a parse is refused unless it starts where the stored state ends.** A part read from an earlier state (the state moved while the part was parsed) changes nothing and leaves the chain pending from what is stored; it is never recorded as the chain's failure and is not reported as one.
- A re-parse prepares the new parse aside and replaces the chain's parse in one transaction; other chains stay readable throughout. It reads the stored bytes and writes only the index.
- A chain that can still grow keeps the small state its parser needs to go on from its last complete record. Without it the chain is parsed from its start, which gives the same parse.
- An incomplete suffix waits at its recorded byte length. A finished input (an import, an export member) has none: the end of its bytes ends its last record, newline or not.
- A stored import whose recorded path no parser reads (or that recorded no path) is refused with that reason, which is its chain's state.
- Session summaries carry their own versions ([measures.md](measures.md#rules)).

### Independent goldens

- **Expected outputs are written from format knowledge, independently of the parser, and never re-blessed.** No environment variable or command rewrites expected files from parser output; a golden changes only by an edit a reviewer reads.
- Each format era of each origin has goldens, as cases of input and expected outcome checked against the format knowledge.

### Field accounting and outcomes

- **Every leaf is accounted for, at any depth.** Each origin declares the paths it reads and the paths it keeps verbatim. Every leaf of a record, including leaves below a declared path, is one of: read into a column, kept verbatim in the row's attributes, or counted as `unused` with its full path. Declaring a parent path never hides its children.
- Fields that are read, not merely kept, include: Claude `thinking_tokens`, `server_tool_use`, `iterations`, every `tool_result` content part including `tool_reference`, `toolUseResult` for multi-result records, subagent messages present only inside `agent_progress`, signature-only thinking, exit codes, `structuredPatch` edits; Codex `base_instructions.text`, `git.commit_hash`, `originator`, `model_provider`, workspace roots, `context_window`, `agent_role` and `agent_path`, `phase`, `encrypted_content` as bytes, every `turn_context`; every column of Hermes `sessions`; ChatGPT citations, `content_references`, `search_result_groups`, canvas, search queries, selected sources, image results, async tasks, `weight`, inline cite marks; claude.ai `token_budget`, non-text tool results, per-block citations and timestamps, thinking summaries.
- **Record outcomes per input:** `used`, `skipped` (with a declared reason) and `unreadable` (with the reason). They sum to the records read.
- **Field faults per parse:** An attachment with an unreadable byte claim keeps its reason. Each such attachment adds one fault by kind and reason to the parse's counts. Field faults do not change the record outcome.
- **Parse state per input chain** is the chain's state ([Parser versions](#parser-versions)): no parse, parsed to a length, or failed with its reason. A failure is a fact of its chain; there is no separate failure table. Only the chain's bytes under its parser version fail it: a record the parser cannot read, counts that differ, decoded bytes that differ from their declared hash, a parser panic with its message and location, or an input its origin's shape check refuses. Anything else met while parsing the chain (a busy database, a part planned from an earlier state, a scratch file that cannot be written, a bug in the parsing code) leaves the chain pending and it is parsed again; a failure of the machine itself (permissions, a full disk) stops the work, which is tried again.


## Trace data

The `trace` view ([reading.md](reading.md#trace)) reads three derived data sets. They live in `index/index.db`, follow the derivation rules of [measures.md](measures.md#rules) (stored at row or session grain, versioned, computed again by re-parse like every derived row) and are never sources of truth: the stored bytes are. Unknown stays unknown: where the records do not show an origin, the trace says so and names nothing.

- **Quote and paste origin index.** Each message's text is cut into overlapping windows, normalized (case, whitespace) and fingerprinted, stored with the message. A span's origin is the earliest message holding the same fingerprints, by source time with commit order breaking ties; every later occurrence is listed too, paged. A candidate is confirmed by comparing the text itself, so a fingerprint collision never names a false origin. The window length is the declared constant and is printed. Paste spans ([sessions.md](sessions.md#pastes)) are traced the same way, so a paste is traced to the message its text first appeared in.
- **File-line lineage.** Each edit call (a file write, an edit with its old and new text, an applied patch) stores the repository-relative path and the line ranges it replaced and wrote, from its arguments and diff. For `polylogue 'file:crates/store/src/writer.rs#L120' read --view trace`, the line is read from the repository's file, then the edits of that path are walked back in order, the line number mapped through each change, to the call whose written text is that line; the trace names the call, its session and its diff, and the earlier calls that touched the line. A line no captured edit wrote, or one changed since by something outside capture (a shell command, an editor, a checkout), is "not written in a captured session".
- **Record-to-bytes chain.** Every parsed row cites the input record it was read from: the input, chain and byte range, the stored blob holding those bytes ([Stored inputs](#stored-inputs)), and the version of the parser that read them ([Parser versions](#parser-versions)). The trace prints the chain record → input record → stored blob → parser version, and `read --view raw` shows the bytes.

## Format drift

Providers change their formats without notice. Drift is found by field accounting during parsing, not by inferring and committing schemas.

- **The walk.** The one full-depth walk per record that parsing already does accounts for every leaf. Origin declarations carry the expected type on each path a parser reads, explicit dynamic-key maps, and the known values of `type` fields.
- **The field-shape tables.** Index tables record, per format, record kind, path and JSON type, when it was first and last seen and how often: `field_shape` holds each parse's counts per path, `field_shape_type` per JSON type, `field_shape_declaration` what a parser version declares about a path, and `field_shape_occurrence` where a shape was first and last seen. Every field declaration names its own record kind, and no two declarations of an origin share one, so a parse declares each kind and path once.
- **The counts follow the parse.** A chain's counts are of the rows its parse holds: when the parse starts again from the chain's first byte, its counts start again with it, and a step the parse takes is never refused on account of its counts. A chain whose counts do not cover its parse from its first byte is reported as partly counted, and shows no field as having stopped appearing.
- **Read drift with `dev schema unread [ORIGIN]`.** Its report gives new paths, type changes and fields that stopped appearing, per origin and parser version, newest first. It also reports unknown record kinds and database tables, and how much of each chain the comparison counted.
- **One built-in notice rule**, `format-drift`, is passive: it reaches the session-start brief of agents working in Polylogue's own repository ([operations.md](operations.md#notices)).
- **Acting on a drift notice:** compare the example input with an older one, write a golden for the new format, declare the field, and raise the parser version.

### Schema tools

The schema tools, `polylogue dev schema infer|unread|diff …`, describe the real shape of an origin's stored inputs without ingesting anything, for looking at a format by hand. They sit under `dev` because they are parser maintenance, not everyday acts ([interfaces.md#discipline](interfaces.md#discipline)). They run in the daemon at idle priority, read only stored bytes (never provider files), and write nothing into the archive or the repository. In primary mode they read the materials through Sinex.

| Command | Does |
|---|---|
| `dev schema infer [ORIGIN] [--input ID]… [--since TIME] [--revision N] [--field NAME]…` | the structure of the selected stored inputs (all of the origin's, or of every origin when no origin is named): field paths, types, presence and counts, streamed, with coverage (inputs and bytes read, what was unreadable) |
| `dev schema diff BEFORE AFTER` | added and removed paths, changed type sets, changed requiredness |
| `dev schema unread [ORIGIN]` | unread paths and drift from the current parses of one origin or every origin |

- **No values.** Values never appear as examples, lists or enums. Object member names do, except identifier-shaped keys (UUIDs, long hexadecimal hashes, long numerals, dates and timestamps, paths), which are grouped under `*`, as are members of maps with many distinct sibling names. `--field NAME` keeps a name ungrouped.
- **Paths** start at the root and use `/` between components; `[]` is an array element and `*` an unnamed member; literal `~`, `/`, `*` and `[]` in names are escaped as `~0`, `~1`, `~2`, `~3`.
- **Counts per path:** `types` (values of each JSON type), `occurrences` (all values), `present` (parents with at least one value there), `parents` (eligible parents), `missing` (`parents - present`) and `required` (every eligible parent had it). These are observations of the sample, not a guarantee about future inputs.
- **Selection.** Inference reads each input's latest revision, or the exact `--revision N`, reporting an absent revision. `--input` makes the report a sample. `--since` selects by the time an input was received; inputs whose time is unknown are left out and counted. The reply groups schemas by origin and reports the inputs selected, the bytes stored and the bytes read.
- **Background work.** One inference runs at a time and gives way to other daemon requests. There is no per-input size cutoff and no default deadline; cancellation and an explicit `--deadline MS` apply.
- **Output.** CLI, MCP and HTTP send the same daemon requests. `--to FILE` writes in the CLI process, and `dev schema diff` reads those files locally.
- **A diff** reports each kind of change separately, root fields first and then each table by name, each ordered by path, and labels populations as incomparable when their origins, revisions or reads differ, while still showing what differs.
- Observation streams records and discards scalar bodies. Memory follows schema shape and nesting depth rather than record count or scalar length; deep JSON is read without a fixed depth cutoff. Malformed input, including an unfinished array or trailing content, is refused.
- Tool databases contribute their row dumps' column shapes and table structure, reported per table: the declared column types, nullability, primary key, hidden or generated columns and `WITHOUT ROWID` ([capture.md](capture.md#tool-databases)) separately from the JSON types observed in rows, with empty tables and never-filled columns listed. SQL text and default expressions stay out. Browser captures are Polylogue's own format and have no inferred schema.
