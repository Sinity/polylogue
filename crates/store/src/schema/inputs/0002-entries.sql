-- What two archives need to agree on their captures: every entry names the
-- archive that recorded it and its place there, and is numbered by its time,
-- where 0001 numbered an input's revisions 1, 2, ... in the order stored. The
-- tables with those numbers are made again from their own rows; no byte,
-- blob or extent changes. What of 0001 is not carried over: which release
-- wrote an observation (`polylogue_version`), and an observation's own ID.
-- The rules in 0001 hold for these tables.

DROP VIEW input_reading;

-- Each revision of 0001 with the observation made with it. Both are of one
-- commit; an append that found the file in its place has no observation, and
-- a repeated import adds an observation of a revision stored before.
CREATE TEMP TABLE was_pair AS
SELECT v.input, v.number, v.commit_number, v.seen_at, min(o.id) AS observation
FROM revision v LEFT JOIN observation o
  ON o.input = v.input AND o.revision = v.number
  AND o.commit_number = v.commit_number AND o.kind = v.kind
GROUP BY v.input, v.number;
CREATE UNIQUE INDEX temp.was_pair_number ON was_pair(input, number);
CREATE UNIQUE INDEX temp.was_pair_observation ON was_pair(observation)
  WHERE observation IS NOT NULL;

-- The entries, each input's in the order they were stored: an observation
-- without a revision of its own follows (`after`) the newest one before it.
-- The number is what the writer gives (input_rows.rs): microseconds, raised
-- above the entry before.
CREATE TEMP TABLE entry AS
WITH step AS (
  SELECT p.input, p.number AS revision, p.observation, p.number AS after, 0 AS alone,
         p.commit_number, coalesce(p.seen_at, o.seen_at, 0) * 1000 AS at
  FROM was_pair p LEFT JOIN observation o ON o.id = p.observation
  UNION ALL
  SELECT o.input, NULL, o.id,
         max(coalesce(o.revision, 0), coalesce(o.chain, 0), coalesce((
           SELECT p.number FROM was_pair p
           WHERE p.input = o.input AND (p.commit_number < o.commit_number
             OR (p.commit_number = o.commit_number AND p.observation < o.id))
           ORDER BY p.number DESC LIMIT 1), 0)),
         1, o.commit_number, o.seen_at * 1000
  FROM observation o
  WHERE o.id NOT IN (SELECT observation FROM was_pair WHERE observation IS NOT NULL)
), placed AS (
  SELECT *, row_number() OVER (PARTITION BY input ORDER BY after, alone, observation) AS place
  FROM step
)
SELECT input, revision, observation, place,
       place + max(0, max(at - place) OVER (PARTITION BY input ORDER BY place)) AS number,
       row_number() OVER (ORDER BY commit_number, input, place) AS sequence
FROM placed;
CREATE UNIQUE INDEX temp.entry_place ON entry(input, place);
CREATE UNIQUE INDEX temp.entry_revision ON entry(input, revision) WHERE revision IS NOT NULL;
CREATE UNIQUE INDEX temp.entry_observation ON entry(observation) WHERE observation IS NOT NULL;

CREATE TEMP TABLE was_revision AS SELECT * FROM revision;
CREATE TEMP TABLE was_chain AS SELECT * FROM chain;
CREATE TEMP TABLE was_extent AS SELECT * FROM extent;
CREATE TEMP TABLE was_observation AS SELECT * FROM observation;
DROP TABLE observation;
DROP TABLE extent;
DROP TABLE chain;
DROP TABLE revision;

-- One archive that recorded entries held here. This archive is pk 1; the
-- others came by packs. An entry is what one acquisition established: a
-- revision, an observation or both, which then share recorder, sequence and
-- number. Nothing else about an entry depends on when it arrived here.
CREATE TABLE recorder (
  pk            INTEGER PRIMARY KEY,
  id            TEXT NOT NULL UNIQUE,        -- the archive_id of the archive that recorded
  sequence      INTEGER NOT NULL             -- the last entry of it held here; 0 none
) STRICT;
-- A new file has no archive ID yet: what creates it adds this archive.
INSERT INTO recorder(pk, id, sequence)
SELECT 1, value, (SELECT count(*) FROM temp.entry) FROM meta WHERE key = 'archive_id';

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
-- A number that is not found is NULL, which stops the step.
INSERT INTO revision(input, number, kind, chain, length, seen_at, file_mtime_ns, file_ctime_ns,
  compared_length, agreed, recorder, sequence, commit_number)
SELECT v.input, e.number, v.kind, c.number, v.length, v.seen_at, v.file_mtime_ns,
  v.file_ctime_ns, v.compared_length, NULL, 1, e.sequence, v.commit_number
FROM temp.was_revision v
LEFT JOIN temp.entry e ON e.input = v.input AND e.revision = v.number
LEFT JOIN temp.entry c ON c.input = v.input AND c.revision = v.chain;

-- One chain, by the revision that started it.
CREATE TABLE chain (
  input         TEXT NOT NULL,
  number        INTEGER NOT NULL,            -- the revision number that started it
  commit_number INTEGER NOT NULL,
  PRIMARY KEY (input, number),
  FOREIGN KEY (input, number) REFERENCES revision(input, number)
) STRICT, WITHOUT ROWID;
INSERT INTO chain(input, number, commit_number)
SELECT c.input, e.number, c.commit_number
FROM temp.was_chain c LEFT JOIN temp.entry e ON e.input = c.input AND e.revision = c.number;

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
INSERT INTO extent(input, chain, chain_offset, length, blob, blob_offset, commit_number)
SELECT x.input, e.number, x.chain_offset, x.length, x.blob, x.blob_offset, x.commit_number
FROM temp.was_extent x LEFT JOIN temp.entry e ON e.input = x.input AND e.revision = x.chain;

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
-- 0001 did not say which revision was gone: the input's newest at that moment.
INSERT INTO observation(id, number, recorder, sequence, input, machine, host, kind, revision,
  chain, length, file_device, file_inode, file_length, file_mtime_ns, file_ctime_ns,
  details_json, seen_at, commit_number, path_bytes)
SELECT printf('%016x-%s', e.number, o.input), e.number, 1, e.sequence, o.input, o.machine,
  o.host, o.kind,
  CASE WHEN o.kind = 'deleted' AND o.revision IS NULL
    THEN (SELECT z.number FROM temp.entry z
          WHERE z.input = o.input AND z.revision IS NOT NULL AND z.place < e.place
          ORDER BY z.place DESC LIMIT 1)
    ELSE r.number END,
  c.number, o.length, o.file_device, o.file_inode, o.file_length, o.file_mtime_ns,
  o.file_ctime_ns, o.details_json, o.seen_at, o.commit_number, o.path_bytes
FROM temp.was_observation o
LEFT JOIN temp.entry e ON e.observation = o.id
LEFT JOIN temp.entry r ON r.input = o.input AND r.revision = o.revision
LEFT JOIN temp.entry c ON c.input = o.input AND c.revision = o.chain;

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

-- An index made before holds the old numbers. Without the history it was
-- built from it is not taken, and one is built from the originals.
UPDATE commit_identity SET identity = randomblob(16);

DROP TABLE temp.was_observation;
DROP TABLE temp.was_extent;
DROP TABLE temp.was_chain;
DROP TABLE temp.was_revision;
DROP TABLE temp.entry;
DROP TABLE temp.was_pair;
