-- index/index.db, group `parse`: each chain's parse and the content it owns.
-- Every row carries the input and chain whose records state it; replacing a
-- chain's parse deletes its rows and inserts the new ones in one transaction.
-- Recomputed by making chains pending (GROUPS.md).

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
  parser_state      BLOB,                    -- what the parser carries at parsed_length
  failure_kind      TEXT,
  failure_detail    TEXT,
  -- The number of the chain's latest revision the index has taken in: how
  -- recent the chain is. A rewrite back to an earlier chain's bytes is a
  -- revision of that chain, so chain numbers do not order chains by recency.
  latest_revision   INTEGER,
  PRIMARY KEY (input_pk, chain),
  CHECK ((failure_kind IS NULL) = (failure_detail IS NULL))
) STRICT, WITHOUT ROWID;
CREATE INDEX parse_state_failed ON parse_state(failure_kind) WHERE state = 'failed';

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

-- One chain's parse of a message: where and in which order the chain states
-- it, and its content as a piece of a content group.
CREATE TABLE message_parse (
  input_pk          INTEGER NOT NULL REFERENCES input_key(pk),
  chain             INTEGER NOT NULL,
  message_id        TEXT NOT NULL,
  session_id        TEXT NOT NULL,
  source_start      INTEGER NOT NULL,
  source_length     INTEGER NOT NULL CHECK (source_length >= 0),
  position          INTEGER NOT NULL,
  record_position   INTEGER NOT NULL,
  order_time        INTEGER,
  at                INTEGER,
  route             TEXT NOT NULL,
  finish_state      TEXT NOT NULL,           -- complete | in_progress | ... (model Completion)
  id_kind           TEXT NOT NULL,
  hash              BLOB NOT NULL,
  response_key      TEXT,
  content_name      TEXT,
  content_group     INTEGER NOT NULL REFERENCES content_group(id),
  content_start     INTEGER NOT NULL,
  content_length    INTEGER NOT NULL,
  text_keys         TEXT NOT NULL DEFAULT '{}', -- local block positions to text keys
  block_shape       ANY NOT NULL DEFAULT 0,  -- complete block count, or sparse block layout
  PRIMARY KEY (input_pk, chain, message_id)
) STRICT;
CREATE INDEX message_parse_id ON message_parse(message_id);
CREATE INDEX message_parse_session ON message_parse(session_id);
CREATE INDEX message_parse_position ON message_parse(input_pk, chain, session_id, position, record_position);
CREATE INDEX message_parse_start ON message_parse(input_pk, chain, source_start);
CREATE INDEX message_parse_response ON message_parse(input_pk, chain, response_key) WHERE response_key IS NOT NULL;
CREATE INDEX message_parse_content ON message_parse(input_pk, chain, content_name, source_start) WHERE content_name IS NOT NULL;
CREATE INDEX message_parse_group ON message_parse(content_group);

-- The message parses an input still holds: a content-named message a more
-- recent parsed chain of its input (by latest revision) no longer holds is
-- gone from that input.
CREATE VIEW current_message_parse AS
SELECT * FROM message_parse r
WHERE NOT (r.id_kind = 'content' AND EXISTS(SELECT 1 FROM parse_state p
  WHERE p.input_pk = r.input_pk AND p.state = 'parsed'
    AND coalesce(p.latest_revision, p.chain) > coalesce(
      (SELECT q.latest_revision FROM parse_state q WHERE q.input_pk = r.input_pk AND q.chain = r.chain),
      r.chain)));

-- One record that stands in a chain of parents without being a message.
CREATE TABLE message_alias (
  input_pk          INTEGER NOT NULL REFERENCES input_key(pk),
  chain             INTEGER NOT NULL,
  name              TEXT NOT NULL,
  target            TEXT,
  source_start      INTEGER NOT NULL,
  source_length     INTEGER NOT NULL CHECK (source_length >= 0),
  PRIMARY KEY (input_pk, chain, name)
) STRICT, WITHOUT ROWID;
CREATE INDEX message_alias_name ON message_alias(name);

-- One chain's parse of an event; content is the encoded event, then its data.
CREATE TABLE event_parse (
  pk                INTEGER PRIMARY KEY AUTOINCREMENT,
  input_pk          INTEGER NOT NULL REFERENCES input_key(pk),
  chain             INTEGER NOT NULL,
  event_id          TEXT NOT NULL,
  session_id        TEXT,
  route             TEXT NOT NULL,
  position          INTEGER NOT NULL,
  source_start      INTEGER,
  source_length     INTEGER CHECK (source_length >= 0),
  after_message_id  TEXT,
  kind              TEXT NOT NULL,
  at                INTEGER,
  hash              BLOB NOT NULL,
  imported_sources  TEXT NOT NULL CHECK (json_valid(imported_sources)),
  content_group     INTEGER NOT NULL REFERENCES content_group(id),
  content_start     INTEGER NOT NULL,
  content_length    INTEGER NOT NULL,
  data_length       INTEGER NOT NULL,
  UNIQUE (input_pk, chain, event_id)
) STRICT;
CREATE INDEX event_parse_session ON event_parse(session_id) WHERE session_id IS NOT NULL;
CREATE INDEX event_parse_group ON event_parse(content_group);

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
  source_start      INTEGER NOT NULL,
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
  PRIMARY KEY (input_pk, chain, session_id, call_id)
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

-- One copied-prefix fact a chain states between two sessions.
CREATE TABLE shared_prefix (
  input_pk          INTEGER NOT NULL REFERENCES input_key(pk),
  chain             INTEGER NOT NULL,
  parent_id         TEXT NOT NULL,
  child_id          TEXT NOT NULL,
  commit_number     INTEGER,
  explicit_members  INTEGER NOT NULL CHECK (explicit_members IN (0, 1)),
  PRIMARY KEY (input_pk, chain, parent_id, child_id)
) STRICT, WITHOUT ROWID;
CREATE INDEX shared_prefix_pair ON shared_prefix(parent_id, child_id);
CREATE INDEX shared_prefix_child ON shared_prefix(child_id, parent_id);

-- One copied message occurrence of a shared prefix, with where it was seen.
CREATE TABLE shared_prefix_message (
  input_pk          INTEGER NOT NULL REFERENCES input_key(pk),
  chain             INTEGER NOT NULL,
  parent_id         TEXT NOT NULL,
  child_id          TEXT NOT NULL,
  message_id        TEXT NOT NULL,
  source_input      TEXT NOT NULL,
  source_chain      INTEGER NOT NULL,
  source_version    TEXT NOT NULL,
  position          TEXT NOT NULL,
  record_position   TEXT NOT NULL,
  commit_number     INTEGER,
  PRIMARY KEY (input_pk, chain, parent_id, child_id, message_id, source_input, source_chain, source_version, position, record_position)
) STRICT, WITHOUT ROWID;
CREATE INDEX shared_prefix_message_child ON shared_prefix_message(child_id, parent_id, message_id);
CREATE INDEX shared_prefix_message_id ON shared_prefix_message(message_id, parent_id);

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

-- One text fragment, whether or not its container's row exists.
CREATE TABLE text_fragment (
  hash              BLOB PRIMARY KEY,
  container         TEXT NOT NULL,
  version           TEXT NOT NULL CHECK (json_valid(version)),
  start             BLOB NOT NULL,
  end               BLOB NOT NULL,
  total             BLOB,
  record            BLOB NOT NULL
) STRICT, WITHOUT ROWID;

-- One place in a chain where a text fragment was read.
CREATE TABLE text_fragment_source (
  hash              BLOB NOT NULL REFERENCES text_fragment(hash),
  input_pk          INTEGER NOT NULL REFERENCES input_key(pk),
  chain             INTEGER NOT NULL,
  start             INTEGER NOT NULL,
  end               INTEGER NOT NULL,
  commit_number     INTEGER,
  PRIMARY KEY (hash, input_pk, chain, start, end)
) STRICT, WITHOUT ROWID;
CREATE INDEX text_fragment_source_chain ON text_fragment_source(input_pk, chain, hash);
CREATE TRIGGER text_fragment_source_removed AFTER DELETE ON text_fragment_source BEGIN
  DELETE FROM text_fragment WHERE hash = OLD.hash
    AND NOT EXISTS(SELECT 1 FROM text_fragment_source WHERE hash = OLD.hash);
END;

-- One attachment of a message bound to the stored bytes a stated source names.
CREATE TABLE attachment_binding (
  message            TEXT NOT NULL,
  source_version     BLOB NOT NULL,
  input              TEXT NOT NULL,
  chain              INTEGER NOT NULL CHECK (chain > 0),
  import_id          TEXT NOT NULL,
  block              TEXT NOT NULL,          -- original u64 ordinal
  attachment         TEXT NOT NULL,          -- original u64 attachment index
  declared_input     TEXT NOT NULL,
  declared_chain     INTEGER NOT NULL CHECK (declared_chain > 0),
  declared_import_id TEXT NOT NULL,
  claim              BLOB NOT NULL,
  body               BLOB NOT NULL,
  PRIMARY KEY (message, source_version, input, chain, import_id, block, attachment,
               declared_input, declared_chain, declared_import_id, claim)
) STRICT, WITHOUT ROWID;
CREATE INDEX attachment_binding_source ON attachment_binding(input, chain, import_id);

-- One count of records or fields a chain's parse did not use:
-- 'skipped:<kind>: <reason>', 'unreadable:<kind>: <reason>' or 'field:<kind>.<path>'.
CREATE TABLE parse_unused (
  input_pk          INTEGER NOT NULL REFERENCES input_key(pk),
  chain             INTEGER NOT NULL,
  origin            TEXT NOT NULL,
  item              TEXT NOT NULL,
  count             INTEGER NOT NULL,
  counted_only      INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY (input_pk, chain, item)
) STRICT, WITHOUT ROWID;

-- One tool database input's last stored dump: its length and schema.
CREATE TABLE tool_database (
  input_pk          INTEGER PRIMARY KEY REFERENCES input_key(pk) ON DELETE CASCADE,
  length            INTEGER NOT NULL,
  schema            TEXT NOT NULL
) STRICT;

-- One row of a tool database input, by table and key, with its hash, so the
-- next dump stores only changed rows.
CREATE TABLE tool_database_row (
  input_pk          INTEGER NOT NULL REFERENCES input_key(pk) ON DELETE CASCADE,
  table_name        TEXT NOT NULL,
  key               TEXT NOT NULL,
  hash              BLOB NOT NULL,
  PRIMARY KEY (input_pk, table_name, key)
) STRICT, WITHOUT ROWID;

-- One annotation written by markup in a parsed message (`via: markup`). Read
-- through the same annotation reader as authored.db's annotations; always
-- current, never revised by a later write. Nothing writes these yet: markup
-- extraction is designed (docs/markup.md) but no parser emits it.
CREATE TABLE markup_annotation (
  input_pk          INTEGER NOT NULL REFERENCES input_key(pk),
  chain             INTEGER NOT NULL,
  id                TEXT NOT NULL,           -- derived from origin, message and marker line
  message_id        TEXT NOT NULL,
  kind              TEXT NOT NULL,
  key               TEXT,
  value             TEXT,
  author            TEXT NOT NULL,
  created_at        INTEGER,
  PRIMARY KEY (input_pk, chain, id)
) STRICT, WITHOUT ROWID;
CREATE INDEX markup_annotation_id ON markup_annotation(id);
CREATE INDEX markup_annotation_kind_key ON markup_annotation(kind, key);

-- One reference a markup annotation makes, in one role.
CREATE TABLE markup_annotation_link (
  input_pk          INTEGER NOT NULL REFERENCES input_key(pk),
  chain             INTEGER NOT NULL,
  annotation        TEXT NOT NULL,
  role              TEXT NOT NULL,
  ref               TEXT NOT NULL,
  PRIMARY KEY (input_pk, chain, annotation, role, ref)
) STRICT, WITHOUT ROWID;
CREATE INDEX markup_annotation_link_ref ON markup_annotation_link(ref, role, annotation);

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

-- One distinct text: its hashes, search membership and place in a content group.
CREATE TABLE text (
  id                INTEGER PRIMARY KEY AUTOINCREMENT, -- the rowid of its full-text entries; never reused
  hash              BLOB NOT NULL,           -- BLAKE3 of the UTF-8 text; vectors are keyed by it; one row per hash (row_keys.rs)
  indexed           INTEGER NOT NULL DEFAULT 0, -- bit 1: in text_fts; bit 2: in output_fts
  group_id          INTEGER NOT NULL REFERENCES content_group(id),
  start             INTEGER NOT NULL,
  length            INTEGER NOT NULL,
  parse_holds       INTEGER NOT NULL DEFAULT 0 CHECK (parse_holds >= 0)
) STRICT;
CREATE INDEX text_group_member ON text(group_id);

-- Facts parses of repository lookups and of exports state: a recompute of
-- the parse group refills them as the chains are read again.

-- One repository directory a session worked in, from polylogue-repo-lookup inputs.
CREATE TABLE repository (
  path              TEXT PRIMARY KEY,        -- the directory holding .git
  remote            TEXT,
  root_commits      TEXT NOT NULL,           -- JSON array, sorted
  input_pk          INTEGER NOT NULL REFERENCES input_key(pk),
  chain             INTEGER NOT NULL
) STRICT, WITHOUT ROWID;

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
  sidecar           TEXT
) STRICT;
CREATE INDEX import_member_input ON import_member(input, import_id);
CREATE INDEX import_member_asset ON import_member(import_id, source_id);
CREATE INDEX import_member_sidecar ON import_member(input) WHERE sidecar IS NOT NULL;

-- One asset an import's sidecar describes.
CREATE TABLE import_asset_metadata (
  input             TEXT NOT NULL,
  sidecar           TEXT NOT NULL,
  position          INTEGER NOT NULL,
  source_id         TEXT NOT NULL,
  name              TEXT,
  media_type        TEXT,
  size              TEXT,
  container         BLOB,                    -- exact source container claimed by an asset sidecar
  blob              BLOB,                    -- exact kept member body claimed by that sidecar
  PRIMARY KEY (input, sidecar, position)
) STRICT, WITHOUT ROWID;
CREATE INDEX import_asset_metadata_id ON import_asset_metadata(input, sidecar, source_id);
CREATE INDEX import_asset_metadata_container ON import_asset_metadata(container, source_id) WHERE container IS NOT NULL;

-- One sidecar of an import and the version it was read at.
CREATE TABLE import_asset_sidecar (
  input             TEXT NOT NULL,
  sidecar           TEXT NOT NULL,
  version           INTEGER NOT NULL,
  source_version    TEXT NOT NULL,
  error             TEXT,
  PRIMARY KEY (input, sidecar)
) STRICT, WITHOUT ROWID;

-- A text belongs to a parse as long as any block in its body uses it.
-- The count is maintained from the two owning rows in their transactions.
CREATE TRIGGER message_parse_text_added AFTER INSERT ON message_parse
WHEN new.text_keys <> '{}' BEGIN
  UPDATE text SET parse_holds = parse_holds + 1 WHERE id IN (SELECT value FROM json_each(new.text_keys));
END;
CREATE TRIGGER message_parse_text_removed AFTER DELETE ON message_parse
WHEN old.text_keys <> '{}' BEGIN
  UPDATE text SET parse_holds = parse_holds - 1 WHERE id IN (SELECT value FROM json_each(old.text_keys));
END;
CREATE TRIGGER message_parse_text_changed AFTER UPDATE OF text_keys ON message_parse
WHEN old.text_keys <> new.text_keys BEGIN
  UPDATE text SET parse_holds = parse_holds - 1 WHERE id IN (
    SELECT value FROM json_each(old.text_keys) EXCEPT SELECT value FROM json_each(new.text_keys));
  UPDATE text SET parse_holds = parse_holds + 1 WHERE id IN (
    SELECT value FROM json_each(new.text_keys) EXCEPT SELECT value FROM json_each(old.text_keys));
END;

CREATE TRIGGER document_parse_text_added AFTER INSERT ON document_parse
WHEN new.text_keys <> '{}' BEGIN
  UPDATE text SET parse_holds = parse_holds + 1 WHERE id IN (SELECT value FROM json_each(new.text_keys));
END;
CREATE TRIGGER document_parse_text_removed AFTER DELETE ON document_parse
WHEN old.text_keys <> '{}' BEGIN
  UPDATE text SET parse_holds = parse_holds - 1 WHERE id IN (SELECT value FROM json_each(old.text_keys));
END;
CREATE TRIGGER document_parse_text_changed AFTER UPDATE OF text_keys ON document_parse
WHEN old.text_keys <> new.text_keys BEGIN
  UPDATE text SET parse_holds = parse_holds - 1 WHERE id IN (
    SELECT value FROM json_each(old.text_keys) EXCEPT SELECT value FROM json_each(new.text_keys));
  UPDATE text SET parse_holds = parse_holds + 1 WHERE id IN (
    SELECT value FROM json_each(new.text_keys) EXCEPT SELECT value FROM json_each(old.text_keys));
END;

-- index/index.db, group `field_shape`: what each chain's parse saw of its
-- records' fields (format drift). Written with the parse rows it describes;
-- recomputed by re-parsing (it has no other source). Was `wire_*`.

-- One chain's field-shape record under one parser version.
CREATE TABLE field_shape_parse (
  input_pk          INTEGER NOT NULL REFERENCES input_key(pk),
  chain             INTEGER NOT NULL,
  parser_version    TEXT NOT NULL,
  origin            TEXT NOT NULL,
  active            INTEGER NOT NULL CHECK (active IN (0, 1)),
  state             TEXT NOT NULL CHECK (json_valid(state)),
  -- Every path of every record kind the parse saw, packed in one JSON array
  -- (wire_shapes.rs `PackedShape`): one row per chain and parser version,
  -- written once per parse step, instead of a row per path and per type.
  -- Read through the views `field_shape` and `field_shape_type` below.
  shapes            TEXT NOT NULL DEFAULT '[]' CHECK (json_valid(shapes)),
  PRIMARY KEY (input_pk, chain, parser_version)
) STRICT, WITHOUT ROWID;
CREATE UNIQUE INDEX field_shape_parse_current ON field_shape_parse(input_pk, chain) WHERE active = 1;

-- One occurrence (where and when a shape was seen) that shapes cite by position.
CREATE TABLE field_shape_occurrence (
  input_pk          INTEGER NOT NULL,
  chain             INTEGER NOT NULL,
  parser_version    TEXT NOT NULL,
  position          INTEGER NOT NULL CHECK (position > 0),
  occurrence        TEXT NOT NULL CHECK (json_valid(occurrence)),
  PRIMARY KEY (input_pk, chain, parser_version, position),
  FOREIGN KEY (input_pk, chain, parser_version)
    REFERENCES field_shape_parse(input_pk, chain, parser_version)
) STRICT, WITHOUT ROWID;
-- An export can add thousands of distinct occurrences to one chain.
CREATE INDEX field_shape_occurrence_lookup
  ON field_shape_occurrence(input_pk, chain, parser_version, occurrence);

-- One path a parser version declares for one record kind of an origin.
CREATE TABLE field_shape_declaration (
  origin            TEXT NOT NULL,
  parser_version    TEXT NOT NULL,
  record_kind       TEXT NOT NULL,
  path              TEXT NOT NULL,
  table_key         TEXT NOT NULL CHECK (json_valid(table_key)),
  expected          TEXT NOT NULL CHECK (json_valid(expected)),
  dynamic_map       INTEGER NOT NULL CHECK (dynamic_map IN (0, 1)),
  known_kinds       TEXT NOT NULL CHECK (json_valid(known_kinds)),
  PRIMARY KEY (origin, parser_version, record_kind, path, table_key)
) STRICT, WITHOUT ROWID;

-- One path of one record kind in a chain's parse, with its counts and the
-- occurrences (positions in field_shape_occurrence) where it was first and
-- last seen.
CREATE VIEW field_shape AS
SELECT r.input_pk, r.chain, r.parser_version,
       s.value ->> '$.k' AS record_kind, s.value ->> '$.p' AS path, s.value ->> '$.t' AS table_key,
       s.value ->> '$.uk' AS unknown_kinds, s.value ->> '$.ut' AS unknown_tables,
       s.value ->> '$.u' AS unused,
       s.value ->> '$.f' AS first_position, s.value ->> '$.l' AS last_position
FROM field_shape_parse r, json_each(r.shapes) s;

-- How often one path held one JSON type in a chain's parse.
CREATE VIEW field_shape_type AS
SELECT r.input_pk, r.chain, r.parser_version,
       s.value ->> '$.k' AS record_kind, s.value ->> '$.p' AS path, s.value ->> '$.t' AS table_key,
       t.key AS json_type, t.value ->> '$[0]' AS count,
       t.value ->> '$[1]' AS first_position, t.value ->> '$[2]' AS last_position
FROM field_shape_parse r, json_each(r.shapes) s, json_each(s.value, '$.ty') t;
