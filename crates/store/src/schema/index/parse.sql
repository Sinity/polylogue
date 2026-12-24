-- index/index.db, group `parse`: each chain's parse, the content it owns,
-- and (session.sql) the session rows composed from the parses. Every
-- statement of a parse names the input and chain whose records make it.
-- Recomputed by making chains pending, newest first.

-- One chain's parse state: no row (not parsed), parsed to a length under a
-- parser version, or failed there with a reason.
CREATE TABLE parse_state (
  input_pk          INTEGER NOT NULL REFERENCES input_key(pk),
  chain             INTEGER NOT NULL,
  state             TEXT NOT NULL,           -- parsed | failed
  parser_version    TEXT NOT NULL,
  parsed_length     INTEGER NOT NULL CHECK (parsed_length >= 0),
  waiting           INTEGER NOT NULL CHECK (waiting >= 0),
  used              INTEGER NOT NULL DEFAULT 0,
  skipped           INTEGER NOT NULL DEFAULT 0,
  unreadable        INTEGER NOT NULL DEFAULT 0,
  -- Whether parser_checkpoint holds what the parser carries at parsed_length;
  -- without it the next parse reads the chain from its start.
  resumes           INTEGER NOT NULL DEFAULT 0 CHECK (resumes IN (0, 1)),
  failure_kind      TEXT,
  failure_detail    TEXT,
  -- The number of the chain's latest revision the index has taken in: how
  -- recent the chain is. A rewrite back to an earlier chain's bytes is a
  -- revision of that chain, so chain numbers do not order chains by recency.
  latest_revision   INTEGER,
  -- The newest message time the deliveries of an export state: the
  -- activity time of its input in the catch-up order once it is parsed,
  -- which is its file's time until then.
  stated_activity_at   INTEGER,
  commit_number     INTEGER NOT NULL DEFAULT 0, -- the index commit that last wrote this state
  -- A requested reread does not change which parser produced the visible rows.
  force_reparse     INTEGER NOT NULL DEFAULT 0 CHECK (force_reparse IN (0, 1)),
  PRIMARY KEY (input_pk, chain),
  CHECK ((failure_kind IS NULL) = (failure_detail IS NULL)),
  CHECK ((state = 'failed') = (failure_kind IS NOT NULL)),
  CHECK (resumes = 0 OR state = 'parsed')
) STRICT, WITHOUT ROWID;
CREATE INDEX parse_state_failed ON parse_state(failure_kind) WHERE state = 'failed';

-- What the parser carries at a chain's parsed_length. Apart from parse_state,
-- whose rows every count of files reads: one checkpoint can take hundreds of
-- kilobytes.
CREATE TABLE parser_checkpoint (
  input_pk          INTEGER NOT NULL REFERENCES input_key(pk),
  chain             INTEGER NOT NULL,
  state             BLOB NOT NULL,
  PRIMARY KEY (input_pk, chain)
) STRICT, WITHOUT ROWID;

-- One chain's statement of a session (model Session as JSON, merged in byte order).
CREATE TABLE session_parse (
  input_pk          INTEGER NOT NULL REFERENCES input_key(pk),
  chain             INTEGER NOT NULL,
  session_id        TEXT NOT NULL,
  session_json      TEXT NOT NULL,
  commit_number     INTEGER,                 -- inputs.db commit of the step that stated it
  PRIMARY KEY (input_pk, chain, session_id)
) STRICT, WITHOUT ROWID;
CREATE INDEX session_parse_id ON session_parse(session_id);

-- One ID a copy of a session carries, as the recording session states it.
CREATE TABLE session_alias (
  input_pk          INTEGER NOT NULL REFERENCES input_key(pk),
  chain             INTEGER NOT NULL,
  session_id        TEXT NOT NULL,
  alias             TEXT NOT NULL,
  PRIMARY KEY (input_pk, chain, session_id, alias)
) STRICT, WITHOUT ROWID;
CREATE INDEX session_alias_name ON session_alias(alias, session_id);
CREATE INDEX session_alias_session ON session_alias(session_id);

-- One record that stands in a chain of parents without being a message.
CREATE TABLE message_alias (
  input_pk          INTEGER NOT NULL REFERENCES input_key(pk),
  chain             INTEGER NOT NULL,
  name              TEXT NOT NULL,
  target            TEXT,
  source_start      INTEGER NOT NULL CHECK (source_start >= 0),
  source_length     INTEGER NOT NULL CHECK (source_length >= 0),
  PRIMARY KEY (input_pk, chain, name)
) STRICT, WITHOUT ROWID;
CREATE INDEX message_alias_name ON message_alias(name);

-- One chain's statement of a link between two sessions.
CREATE TABLE link_parse (
  input_pk          INTEGER NOT NULL REFERENCES input_key(pk),
  chain             INTEGER NOT NULL,
  statement         BLOB NOT NULL,
  parent_id         TEXT NOT NULL,
  child_id          TEXT NOT NULL,
  kind              TEXT NOT NULL,
  reason            TEXT,
  route             TEXT NOT NULL,
  hash              BLOB NOT NULL,
  link_json         BLOB NOT NULL,
  commit_number     INTEGER,
  PRIMARY KEY (input_pk, chain, statement)
) STRICT, WITHOUT ROWID;
CREATE INDEX link_parse_statement ON link_parse(statement);
CREATE INDEX link_parse_parent ON link_parse(parent_id);
CREATE INDEX link_parse_child ON link_parse(child_id);

-- One chain's parse of a document.
CREATE TABLE document_parse (
  input_pk          INTEGER NOT NULL REFERENCES input_key(pk),
  chain             INTEGER NOT NULL,
  document_id       TEXT NOT NULL,
  route             TEXT NOT NULL,
  source_start      INTEGER NOT NULL CHECK (source_start >= 0),
  source_length     INTEGER NOT NULL CHECK (source_length >= 0),
  at                INTEGER,
  at_details        BLOB NOT NULL,
  hash              BLOB NOT NULL,
  body              BLOB NOT NULL,           -- the model Document with text moved to `text`
  text_keys         TEXT NOT NULL DEFAULT '{}', -- local block positions to text keys
  PRIMARY KEY (input_pk, chain, document_id)
) STRICT, WITHOUT ROWID;
CREATE INDEX document_parse_id ON document_parse(document_id);

-- One outcome a chain learned after a background tool call's result was written.
CREATE TABLE background_outcome (
  input_pk          INTEGER NOT NULL REFERENCES input_key(pk),
  chain             INTEGER NOT NULL,
  session_id        TEXT NOT NULL,
  call_id           TEXT NOT NULL,
  position          INTEGER NOT NULL,
  body              TEXT NOT NULL,           -- the model BackgroundUpdate as JSON
  turn_id           TEXT NOT NULL,           -- empty when the source has no turn scope
  PRIMARY KEY (input_pk, chain, session_id, call_id, turn_id)
) STRICT, WITHOUT ROWID;
CREATE INDEX background_outcome_call ON background_outcome(session_id, call_id);

-- One chain of a complete export (one that lists every conversation of its
-- account): the newest message time it holds for one session origin.
CREATE TABLE complete_export (
  input_pk          INTEGER NOT NULL REFERENCES input_key(pk),
  chain             INTEGER NOT NULL,
  origin            TEXT NOT NULL,
  latest_at         INTEGER NOT NULL,
  PRIMARY KEY (input_pk, chain, origin)
) STRICT, WITHOUT ROWID;
CREATE INDEX complete_export_origin ON complete_export(origin, latest_at);

-- A copy can be recorded by a native reading or carried in another
-- input. The admitting chain owns its lifetime. Keep the original reading
-- to distinguish co-resident witnesses and give them their source order.
CREATE TABLE shared_prefix (
  pk                INTEGER PRIMARY KEY,
  input_pk          INTEGER NOT NULL REFERENCES input_key(pk),
  chain             INTEGER NOT NULL,
  parent_id         TEXT NOT NULL,
  child_id          TEXT NOT NULL,
  mode              TEXT NOT NULL,
  source_input      TEXT NOT NULL,
  source_chain      INTEGER NOT NULL,
  source_version    TEXT NOT NULL,
  expected_members  INTEGER CHECK (expected_members >= 0),
  commit_number     INTEGER,
  UNIQUE (input_pk, chain, parent_id, child_id, mode, source_input, source_chain, source_version)
) STRICT;
CREATE INDEX shared_prefix_pair ON shared_prefix(parent_id, child_id, mode);
CREATE INDEX shared_prefix_child ON shared_prefix(child_id, parent_id, mode);

-- Positions are unsigned source coordinates. Deleting the declaration
-- withdraws exactly its occurrences, including projected restatements.
CREATE TABLE shared_prefix_message (
  prefix_pk         INTEGER NOT NULL REFERENCES shared_prefix(pk) ON DELETE CASCADE,
  message_id        TEXT NOT NULL,
  position          TEXT NOT NULL,
  record_position   TEXT NOT NULL,
  agreeing_blocks   BLOB CHECK (length(agreeing_blocks) = 32),
  PRIMARY KEY (prefix_pk, message_id, position, record_position)
) STRICT, WITHOUT ROWID;
CREATE INDEX shared_prefix_message_id ON shared_prefix_message(message_id, prefix_pk);

-- One hook field a parse's message states (a declaration until its receiver
-- is authenticated).
CREATE TABLE message_hook_field (
  input_pk              INTEGER NOT NULL REFERENCES input_key(pk),
  chain                 INTEGER NOT NULL CHECK (chain > 0),
  message_id            TEXT NOT NULL,
  source_block_position TEXT NOT NULL,
  field                 TEXT NOT NULL CHECK (json_valid(field)),
  PRIMARY KEY (input_pk, chain, message_id, source_block_position, field)
) STRICT, WITHOUT ROWID;

-- One chain's count for a skipped or unreadable record, an unread
-- field or a field fault. Only positive diagnostics contribute to status.
CREATE TABLE parse_unused (
  input_pk          INTEGER NOT NULL REFERENCES input_key(pk),
  chain             INTEGER NOT NULL,
  origin            TEXT NOT NULL,
  item              TEXT NOT NULL,
  count             INTEGER NOT NULL,
  diagnostic        TEXT AS (CASE WHEN count > 0 AND (item GLOB 'field:*'
                      OR item GLOB 'unreadable:*' OR item GLOB 'fault:*') THEN item END),
  PRIMARY KEY (input_pk, chain, item)
) STRICT, WITHOUT ROWID;

-- Positive totals for status. The chain rows above still own the evidence,
-- including skips and zeros. Rank fields separately so even an unchanged
-- status read needs only the first twenty fields and the fault reasons.
CREATE TABLE capture_total (
  item              TEXT PRIMARY KEY,
  count             INTEGER NOT NULL,
  is_field          INTEGER AS (item GLOB 'field:*')
) STRICT, WITHOUT ROWID;
CREATE INDEX capture_rank ON capture_total(is_field, count DESC, item);

CREATE TRIGGER parse_unused_added AFTER INSERT ON parse_unused
WHEN NEW.diagnostic IS NOT NULL BEGIN
  INSERT INTO capture_total(item, count) VALUES (NEW.item, NEW.count)
    ON CONFLICT(item) DO UPDATE SET count = count + NEW.count;
END;
CREATE TRIGGER parse_unused_removed AFTER DELETE ON parse_unused
WHEN OLD.diagnostic IS NOT NULL BEGIN
  UPDATE capture_total SET count = count - OLD.count WHERE item = OLD.item;
  DELETE FROM capture_total WHERE item = OLD.item AND count = 0;
END;
CREATE TRIGGER parse_unused_changed AFTER UPDATE OF item, count ON parse_unused
WHEN OLD.diagnostic = NEW.diagnostic BEGIN
  UPDATE capture_total SET count = count + (NEW.count - OLD.count) WHERE item = NEW.item;
END;
-- A rename or a transition through zero withdraws one contribution and
-- may start another. A NULL diagnostic contributes nothing.
CREATE TRIGGER parse_unused_moved AFTER UPDATE OF item, count ON parse_unused
WHEN OLD.diagnostic IS NOT NEW.diagnostic BEGIN
  UPDATE capture_total SET count = count - OLD.count WHERE item = OLD.diagnostic;
  DELETE FROM capture_total WHERE item = OLD.diagnostic AND count = 0;
  INSERT INTO capture_total(item, count)
    SELECT NEW.diagnostic, NEW.count WHERE NEW.diagnostic IS NOT NULL
    ON CONFLICT(item) DO UPDATE SET count = count + NEW.count;
END;

-- One content group: a zstd frame of pieces (texts, or message and event
-- parse content) laid out in the order a parse worker wrote them. Its bytes
-- are appended to the index's content file (content.rs), so they are
-- written once and never through this file's log; `at` and `length` say
-- where. An index without a file (one in memory) keeps them in `body`.
-- Read them as `pl_group_body(body, at, length)`.
CREATE TABLE content_group (
  id                INTEGER PRIMARY KEY AUTOINCREMENT,
  hash              BLOB NOT NULL,           -- BLAKE3 of the compressed body
  at                INTEGER,                 -- where the body starts in the content file
  length            INTEGER NOT NULL,        -- the body's bytes
  body              BLOB,
  CHECK ((at IS NULL) <> (body IS NULL))
) STRICT;

-- Finding a row by its hash or its ID (row_keys.rs). Hashes and IDs arrive
-- in no order, so an index ordered by them would have each new entry dirty
-- a leaf of its own. These tables map the first eight bytes of a hash, or of
-- the hash of an ID, to the row, and are filled in the order of their keys,
-- a round at a time, from the rows added since the last round; the rows not
-- merged yet are held in memory.
CREATE TABLE text_key (
  key               INTEGER NOT NULL,        -- the first eight bytes of text.hash
  id                INTEGER NOT NULL,        -- text.id
  PRIMARY KEY (key, id)
) STRICT, WITHOUT ROWID;
CREATE TABLE content_group_key (
  key               INTEGER NOT NULL,        -- the first eight bytes of content_group.hash
  id                INTEGER NOT NULL,        -- content_group.id
  PRIMARY KEY (key, id)
) STRICT, WITHOUT ROWID;
CREATE TABLE event_key (
  key               INTEGER NOT NULL,        -- the first eight bytes of the hash of event.id
  id                INTEGER NOT NULL,        -- event.pk
  PRIMARY KEY (key, id)
) STRICT, WITHOUT ROWID;
CREATE TABLE event_parse_key (
  key               INTEGER NOT NULL,        -- the first eight bytes of the hash of event_parse.event_id
  id                INTEGER NOT NULL,        -- event_parse.pk
  PRIMARY KEY (key, id)
) STRICT, WITHOUT ROWID;

-- How far each key table of this group is filled: the last row merged into
-- it and how many entries it holds.
CREATE TABLE row_key_state (
  kind              TEXT PRIMARY KEY,        -- the table whose rows the key table finds
  through           INTEGER NOT NULL,
  entries           INTEGER NOT NULL
) STRICT, WITHOUT ROWID;

-- One distinct text: its hash and place in a content group.
-- A text stays while a block row names it or a statement lists it.
-- parse_holds counts statements, once per text per statement. Which search
-- indexes hold it follows from the blocks naming it (search.sql).
CREATE TABLE text (
  id                INTEGER PRIMARY KEY AUTOINCREMENT, -- the rowid of its full-text entries; never reused
  hash              BLOB NOT NULL,           -- BLAKE3 of the UTF-8 text; vectors are keyed by it; one row per hash (row_keys.rs)
  group_id          INTEGER NOT NULL REFERENCES content_group(id),
  start             INTEGER NOT NULL,
  length            INTEGER NOT NULL,
  parse_holds       INTEGER NOT NULL DEFAULT 0 CHECK (parse_holds >= 0)
) STRICT;
CREATE INDEX text_group_member ON text(group_id);

-- Facts parses of directories and of exports state: a recompute of
-- the parse group refills them as the chains are read again.

-- One chain's statement of what a directory was at a time: it held a
-- checkout, was inside one, or was outside any. Statements of different
-- times stand side by side; the group `places` composes them.
CREATE TABLE directory_statement (
  input_pk          INTEGER NOT NULL REFERENCES input_key(pk),
  chain             INTEGER NOT NULL,
  position          INTEGER NOT NULL,        -- its place among the chain's statements
  path              TEXT NOT NULL,           -- without a trailing '/'
  from_at           INTEGER,                 -- NULL: the source gives no time
  until_at          INTEGER,                 -- the last time the same was seen
  was               TEXT NOT NULL,                     -- checkout | inside | outside
  repository        TEXT,                    -- the normalised remote, else root:HASH; NULL: not stated
  remote            TEXT,                    -- the remote as recorded
  root              TEXT,                    -- the first of its sorted root commits
  main              TEXT,                    -- a linked worktree's main checkout
  PRIMARY KEY (input_pk, chain, position),
  CHECK (until_at IS NULL OR until_at >= from_at),
  CHECK (was <> 'outside' OR repository IS NULL)
) STRICT, WITHOUT ROWID;
CREATE INDEX directory_statement_path ON directory_statement(path);
CREATE INDEX directory_statement_outside ON directory_statement(path) WHERE was = 'outside';

-- One import's latest change: an index commit number that moves whenever its
-- members, asset metadata or sidecars change.
CREATE TABLE import_change (
  import_id         TEXT PRIMARY KEY,
  commit_number     INTEGER NOT NULL         -- was changed
) STRICT, WITHOUT ROWID;

-- One member of an import, from the import observations' details.
CREATE TABLE import_member (
  observation       TEXT PRIMARY KEY,        -- inputs.db observation.id
  import_id         TEXT NOT NULL,
  input             TEXT NOT NULL,
  member            TEXT NOT NULL,
  source_id         TEXT,
  sidecar           TEXT,
  revision          INTEGER,                 -- exact receiving revision when established
  chain             INTEGER,
  length            INTEGER,
  body_hash         BLOB                     -- digest from the receipt, including zero decoded bytes
) STRICT;
CREATE INDEX import_member_input ON import_member(input, import_id);
CREATE INDEX import_member_asset ON import_member(import_id, source_id);
CREATE INDEX import_member_sidecar ON import_member(input, revision, sidecar) WHERE sidecar IS NOT NULL;

-- One asset an import's sidecar describes.
CREATE TABLE import_asset_metadata (
  input             TEXT NOT NULL,
  revision          INTEGER NOT NULL,
  sidecar           TEXT NOT NULL,
  position          INTEGER NOT NULL,
  source_id         TEXT NOT NULL,
  name              TEXT,
  media_type        TEXT,
  size              TEXT,
  container         BLOB,                    -- exact source container claimed by an asset sidecar
  blob              BLOB,                    -- exact kept member body claimed by that sidecar
  PRIMARY KEY (input, revision, sidecar, position)
) STRICT, WITHOUT ROWID;
CREATE INDEX import_asset_metadata_id ON import_asset_metadata(input, revision, sidecar, source_id);
CREATE INDEX import_asset_metadata_container ON import_asset_metadata(container, source_id) WHERE container IS NOT NULL;

-- One sidecar of an import and the version it was read at.
CREATE TABLE import_asset_sidecar (
  input             TEXT NOT NULL,
  revision          INTEGER NOT NULL,
  sidecar           TEXT NOT NULL,
  version           INTEGER NOT NULL,
  error             TEXT,
  PRIMARY KEY (input, revision, sidecar)
) STRICT, WITHOUT ROWID;

-- How far one export's parse is applied: its last delivery, so that a
-- delivery sent again is recognised and one out of order refused
-- (export_cursor.rs).
CREATE TABLE export_cursor (
  input_pk          INTEGER NOT NULL REFERENCES input_key(pk),
  chain             INTEGER NOT NULL,
  parser_version    TEXT NOT NULL,
  length            INTEGER NOT NULL,        -- of the export the deliveries are from
  has_header        INTEGER NOT NULL CHECK (has_header IN (0, 1)),
  refused           INTEGER NOT NULL CHECK (refused IN (0, 1)),
  last              TEXT NOT NULL CHECK (json_valid(last)), -- the model ExportDelivery
  PRIMARY KEY (input_pk, chain)
) STRICT, WITHOUT ROWID;
