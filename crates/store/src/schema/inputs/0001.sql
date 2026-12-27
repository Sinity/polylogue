-- archive/inputs.db: the record of captured inputs. Written only by the
-- archive writer, including the register of synced blobs and segment files.
-- Attached on every other connection as schema `inputs`.
-- Rules for this file: STRICT everywhere; no CHECK list of enum values (the
-- row codecs check them on write and refuse unknown values on read); no
-- trigger that maintains a derived value; a change is a new table or a new
-- nullable column, in the next numbered file. No row is deleted or rewritten, with one
-- exception: in primary mode (not built yet), the rows of a material that
-- Sinex tombstones are removed (docs/primary-mode.md).
-- `commit_number` in every table is the value of meta `commit_number` in the
-- transaction that inserted the row; it orders this file's commits.

-- One key of this file: `archive_id` (32 hex digits, random, written when the
-- archive is created; every index records it), `commit_number` (incremented
-- once per committed transaction), `capture_commit` (the commit number of the
-- last transaction that stored input bytes).
CREATE TABLE meta (
  key           TEXT PRIMARY KEY,
  value         TEXT NOT NULL
) STRICT;

-- A random identity for each numbered commit. Two copies of this file can
-- reach the same number by different writes; an index proves with it which
-- history it was built from.
CREATE TABLE commit_identity (
  commit_number INTEGER PRIMARY KEY,
  identity      BLOB NOT NULL CHECK(length(identity) = 16)
) STRICT;
INSERT INTO commit_identity(commit_number, identity) VALUES (0, randomblob(16));

-- One archive that recorded entries held here. This archive is pk 1; the
-- others came by packs. An entry is what one acquisition established: a
-- revision, an observation or both, which then share recorder, sequence and
-- number. Nothing else about an entry depends on when it arrived here.
CREATE TABLE recorder (
  pk            INTEGER PRIMARY KEY,
  id            TEXT NOT NULL UNIQUE,        -- the archive_id of the archive that recorded
  sequence      INTEGER NOT NULL             -- the last entry of it held here; 0 none
) STRICT;

-- One host name seen with one machine ID (/etc/machine-id).
CREATE TABLE machine (
  id            TEXT NOT NULL,
  host          TEXT NOT NULL,
  first_seen_at INTEGER NOT NULL,
  PRIMARY KEY (id, host)
) STRICT, WITHOUT ROWID;

-- One segment file under archive/segments/ and how far it is committed.
-- The row with the largest name is the segment new bytes are appended to.
CREATE TABLE segment_file (
  name              TEXT PRIMARY KEY,        -- 'segments/00000001.seg', relative to archive/
  committed_length  INTEGER NOT NULL
) STRICT, WITHOUT ROWID;

-- One content-addressed blob: its decoded and stored length and where its
-- frames are (the shared hashed-blobs extent descriptor, which names its
-- segment file).
CREATE TABLE blob (
  hash          BLOB PRIMARY KEY,
  length        INTEGER NOT NULL,
  stored_length INTEGER NOT NULL,
  location      BLOB NOT NULL
) STRICT;

-- One input: a file at one location on one machine, a file a tool names by
-- a provider ID, or an imported file named by its content.
CREATE TABLE input (
  id            TEXT PRIMARY KEY,
  origin        TEXT NOT NULL
) STRICT;

-- One distinct content of an input. Never deleted. A chain's revisions never
-- get shorter, so a chain's length is that of its latest revision
-- (source::chain_length). A rewrite back to an earlier chain's exact bytes is
-- a revision of that chain.
-- The number is when it was recorded: Unix microseconds on the recorder's
-- clock, raised where needed above the input's newest entry. It orders an
-- input's revisions in every archive alike, and a chain is cited by it.
CREATE TABLE revision (
  input         TEXT NOT NULL REFERENCES input(id),
  number        INTEGER NOT NULL,
  kind          TEXT NOT NULL,               -- first | imported | appended | rewritten
  chain         INTEGER NOT NULL,            -- the revision number that started its chain
  length        INTEGER NOT NULL,
  seen_at       INTEGER,                     -- Polylogue's clock when its bytes were read; NULL unknown
  file_mtime_ns INTEGER,
  file_ctime_ns INTEGER,
  -- How many bytes of its chain had been compared whole with the file when it
  -- was stored after a look at the end alone. NULL: all of them were
  -- compared, or only Polylogue writes the file.
  compared_length INTEGER,
  -- 1 once a whole comparison agreed with every byte later. It says nothing
  -- of the entry, so a pack does not carry it.
  agreed        INTEGER,
  recorder      INTEGER NOT NULL REFERENCES recorder(pk),
  sequence      INTEGER NOT NULL,            -- the entry's sequence number in its recorder
  commit_number INTEGER NOT NULL,
  PRIMARY KEY (input, number)
) STRICT, WITHOUT ROWID;
CREATE UNIQUE INDEX revision_entry ON revision(recorder, sequence);
CREATE INDEX revision_commit_number ON revision(commit_number);

-- One chain, by the revision that started it.
CREATE TABLE chain (
  input         TEXT NOT NULL,
  number        INTEGER NOT NULL,            -- the revision number that started it
  commit_number INTEGER NOT NULL,
  PRIMARY KEY (input, number),
  FOREIGN KEY (input, number) REFERENCES revision(input, number)
) STRICT, WITHOUT ROWID;

-- One range of a blob placed at an offset in a chain's bytes.
CREATE TABLE extent (
  input         TEXT NOT NULL,
  chain         INTEGER NOT NULL,
  chain_offset  INTEGER NOT NULL,
  length        INTEGER NOT NULL,
  blob          BLOB NOT NULL REFERENCES blob(hash),
  blob_offset   INTEGER NOT NULL,
  commit_number INTEGER NOT NULL,
  PRIMARY KEY (input, chain, chain_offset),
  FOREIGN KEY (input, chain) REFERENCES revision(input, number)
) STRICT, WITHOUT ROWID;
CREATE INDEX extent_blob ON extent(blob);
CREATE INDEX extent_commit_number ON extent(commit_number);

-- One time an input was found at a location as the location changed: first,
-- appended (at another location than the last), rewritten, deleted, back,
-- imported. The latest observation of an input has the largest id.
CREATE TABLE observation (
  id                TEXT PRIMARY KEY,        -- the number in 16 hex digits, '-', input
  number            INTEGER NOT NULL,        -- as in `revision`; the entry's revision has the same
  recorder          INTEGER NOT NULL REFERENCES recorder(pk),
  sequence          INTEGER NOT NULL,
  input             TEXT NOT NULL REFERENCES input(id),
  machine           TEXT NOT NULL,
  host              TEXT,                    -- the machine's host name then; NULL unknown
  kind              TEXT NOT NULL,
  revision          INTEGER,
  chain             INTEGER,
  length            INTEGER,
  file_device       INTEGER,
  file_inode        INTEGER,
  file_length       INTEGER,
  file_mtime_ns     INTEGER,
  file_ctime_ns     INTEGER,
  details_json      TEXT,                    -- imported: the member it was read as and its format
  seen_at           INTEGER NOT NULL,
  commit_number     INTEGER NOT NULL,
  path_bytes        BLOB NOT NULL
) STRICT, WITHOUT ROWID;
CREATE UNIQUE INDEX observation_entry ON observation(recorder, sequence);
-- With the primary key after it, an input's observations in their order.
CREATE INDEX observation_input ON observation(input);
CREATE INDEX observation_commit_number ON observation(commit_number);
CREATE INDEX observation_path_bytes ON observation(machine, path_bytes, commit_number);
CREATE INDEX observation_imported ON observation(input) WHERE kind = 'imported';

-- One container file that was imported (an archive or a compressed file),
-- recorded without its bytes: its members are stored as inputs of their own.
-- Where and when it was imported is on its members' import observations.
CREATE TABLE container (
  hash          BLOB PRIMARY KEY,            -- BLAKE3 of the file's bytes
  format        TEXT NOT NULL,               -- zip | tar | tgz | tar.zst | zstd
  length        INTEGER NOT NULL,
  member_count  INTEGER NOT NULL,
  commit_number INTEGER NOT NULL
) STRICT;

-- One member of a container, in the container's own order.
CREATE TABLE container_member (
  container     BLOB NOT NULL REFERENCES container(hash),
  position      INTEGER NOT NULL,            -- 0, 1, ... in the container's order
  path_bytes    BLOB NOT NULL,               -- the member's path inside the container
  kind          TEXT NOT NULL,               -- file | directory | container
  length        INTEGER,                     -- decoded; NULL for a directory
  stored_length INTEGER,                     -- as packed in the container
  checksum      TEXT,                        -- the container's own, as 'crc32:<hex>'; NULL when it has none
  modified_at   INTEGER,                     -- Unix ms, as the container states it; NULL unknown
  input         TEXT REFERENCES input(id),   -- the member's input; NULL for a directory or a nested container
  nested        BLOB REFERENCES container(hash), -- kind container: the nested container's row
  commit_number INTEGER NOT NULL,
  PRIMARY KEY (container, position)
) STRICT, WITHOUT ROWID;
CREATE INDEX container_member_input ON container_member(input) WHERE input IS NOT NULL;

-- An import can specialize bytes already seen in another context. Prefer
-- a recognized reading to an opaque file, then the last one recorded.
CREATE INDEX observation_reading ON observation(
  input, (json_extract(details_json, '$.import_format') = 'export-file'),
  id DESC
) WHERE kind = 'imported' AND json_valid(details_json)
    AND json_type(details_json, '$.import_format') = 'text';

CREATE VIEW input_reading AS
SELECT i.id, coalesce(json_extract(o.details_json, '$.import_format'), i.origin) AS format,
       o.id AS observation, o.path_bytes,
       json_extract(o.details_json, '$.import.not_expanded') AS not_expanded
FROM input i LEFT JOIN observation o ON o.id = (
  SELECT id FROM observation
  WHERE input = i.id AND kind = 'imported' AND json_valid(details_json)
    AND json_type(details_json, '$.import_format') = 'text'
  ORDER BY (json_extract(details_json, '$.import_format') = 'export-file'),
           id DESC
  LIMIT 1
);

-- Failed-chain reporting must not visit every successful import.
CREATE INDEX observation_not_expanded ON observation(input)
WHERE kind = 'imported' AND json_valid(details_json)
  AND json_extract(details_json, '$.import.not_expanded') IS NOT NULL;

-- What an entry says of its bytes beyond where they were found: that they
-- were put in order by a rule, or written by another program. Most have no row.
CREATE TABLE assembled (
  recorder      INTEGER NOT NULL REFERENCES recorder(pk),
  sequence      INTEGER NOT NULL,
  arrangement   TEXT NOT NULL,               -- recorded | assigned: whether the bytes stand in their recorded order
  made_by       TEXT,                        -- the program that wrote the stream; NULL when captured as it was
  recipe        TEXT,                        -- how it wrote it; set with made_by
  sources       BLOB REFERENCES blob(hash),  -- JSON lines: where each range was found; NULL when the observation says it
  commit_number INTEGER NOT NULL,
  PRIMARY KEY (recorder, sequence)
) STRICT, WITHOUT ROWID;

-- One pack imported here. Its manifest is a stored blob, named by the pack's ID.
CREATE TABLE pack (
  id            BLOB PRIMARY KEY REFERENCES blob(hash),
  complete      INTEGER NOT NULL,            -- 0 while its records are being admitted
  commit_number INTEGER NOT NULL
) STRICT;

-- One record of a pack kept as it states itself: a body named only by its
-- hash, an original the pack relies on without carrying it, or a record whose
-- identity was already here with other content (`conflict` 1). Blobs it names
-- are stored.
CREATE TABLE pack_record (
  kind          TEXT NOT NULL,               -- the record's kind
  identity      TEXT NOT NULL,               -- what names it among its kind
  hash          BLOB NOT NULL,               -- BLAKE3 of the record
  conflict      INTEGER NOT NULL,
  record        TEXT NOT NULL,               -- the record's line, canonical JSON
  pack          BLOB NOT NULL REFERENCES pack(id),
  commit_number INTEGER NOT NULL,
  PRIMARY KEY (kind, identity, hash)
) STRICT, WITHOUT ROWID;
