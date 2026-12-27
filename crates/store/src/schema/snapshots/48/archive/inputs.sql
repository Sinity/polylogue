-- archive/inputs.db: the record of captured inputs. Written only by the
-- archive writer, including the register of synced blobs and segment files.
-- Attached on every other connection as schema `inputs`.
-- Rules for this file: STRICT everywhere; no CHECK list of enum values (the
-- row codecs check them on write and refuse unknown values on read); no
-- trigger that maintains a derived value; a change is a new table or a new
-- nullable column (OPEN.md). No row is deleted or rewritten, with one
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
CREATE TABLE revision (
  input         TEXT NOT NULL REFERENCES input(id),
  number        INTEGER NOT NULL,            -- 1, 2, ... in the order stored
  kind          TEXT NOT NULL,               -- first | imported | appended | rewritten
  chain         INTEGER NOT NULL,            -- the revision number that started its chain
  length        INTEGER NOT NULL,
  seen_at       INTEGER,                     -- Polylogue's clock when its bytes were read; NULL unknown
  file_mtime_ns INTEGER,
  file_ctime_ns INTEGER,
  commit_number INTEGER NOT NULL,
  PRIMARY KEY (input, number)
) STRICT, WITHOUT ROWID;
CREATE INDEX revision_commit_number ON revision(commit_number);

-- One chain. Earlier versions recorded the earlier chain its bytes agree with
-- for longest and through which byte; nothing writes or reads those columns.
CREATE TABLE chain (
  input             TEXT NOT NULL,
  number            INTEGER NOT NULL,        -- the revision number that started it
  agrees_with_chain INTEGER,                 -- NULL: agrees with none
  agrees_through    INTEGER NOT NULL DEFAULT 0,
  commit_number     INTEGER NOT NULL,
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

-- One time an input was found at a location as the location changed: first,
-- appended (at another location than the last), rewritten, deleted, back,
-- imported. The latest observation of an input has the largest id.
CREATE TABLE observation (
  id                TEXT PRIMARY KEY,        -- commit number and position in fixed-width hex, UUID, input
  input             TEXT NOT NULL REFERENCES input(id),
  machine           TEXT NOT NULL,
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
  polylogue_version TEXT NOT NULL,
  seen_at           INTEGER NOT NULL,
  commit_number     INTEGER NOT NULL,
  path_bytes        BLOB NOT NULL
) STRICT, WITHOUT ROWID;
CREATE INDEX observation_input ON observation(input, seen_at);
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

CREATE INDEX extent_commit_number ON extent(commit_number);
ALTER TABLE observation ADD COLUMN host TEXT;
UPDATE observation SET host = (SELECT m.host FROM machine m WHERE m.id = observation.machine AND m.first_seen_at <= observation.seen_at) WHERE (SELECT count(*) FROM machine m WHERE m.id = observation.machine AND m.first_seen_at <= observation.seen_at) = 1;
CREATE TABLE hook_original_admission (
            input TEXT PRIMARY KEY REFERENCES input(id),
            commit_number INTEGER NOT NULL
        ) STRICT, WITHOUT ROWID;
CREATE INDEX hook_original_admission_commit_number ON hook_original_admission(commit_number);
CREATE TABLE hook_carrier_selection (
            input TEXT PRIMARY KEY REFERENCES input(id),
            excluded_ranges TEXT NOT NULL,
            commit_number INTEGER NOT NULL
        ) STRICT, WITHOUT ROWID;
CREATE INDEX hook_carrier_selection_commit_number ON hook_carrier_selection(commit_number);
CREATE TABLE commit_identity (
    commit_number INTEGER PRIMARY KEY,
    identity BLOB NOT NULL CHECK(length(identity) = 16)
) STRICT;
INSERT INTO commit_identity(commit_number, identity)
VALUES (coalesce((SELECT CAST(value AS INTEGER) FROM meta WHERE key='commit_number'), 0), randomblob(16));
-- An import can specialize bytes already seen in another context. Prefer
-- a recognized reading to an opaque file, then the last receiving receipt.
CREATE INDEX observation_reading ON observation(
  input, (json_extract(details_json, '$.import_format') = 'export-file'),
  commit_number DESC, id DESC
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
           commit_number DESC, id DESC
  LIMIT 1
);

-- Failed-chain reporting must not visit every successful import.
CREATE INDEX observation_not_expanded ON observation(input)
WHERE kind = 'imported' AND json_valid(details_json)
  AND json_extract(details_json, '$.import.not_expanded') IS NOT NULL;

DROP TABLE hook_carrier_selection;
DROP TABLE hook_original_admission;
ALTER TABLE revision ADD COLUMN compared_length INTEGER;
UPDATE revision SET compared_length = 0
WHERE kind = 'appended' AND length > 4194304
  AND seen_at > (SELECT max(seen_at) FROM revision) - 86400000
  AND number = (SELECT max(n.number) FROM revision n WHERE n.input = revision.input)
  AND (SELECT i.origin FROM input i WHERE i.id = revision.input) IN ('claude-code', 'claude-code-side', 'gemini-cli');