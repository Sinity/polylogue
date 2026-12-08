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
  parser_state      BLOB,                    -- what the parser carries at parsed_length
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

-- Where a chain's messages of one session end: the place of the last one
-- and the order time it carries, which the chain's next message of the
-- session continues from.
CREATE TABLE chain_session_end (
  input_pk          INTEGER NOT NULL REFERENCES input_key(pk),
  chain             INTEGER NOT NULL,
  session_id        TEXT NOT NULL,
  position          INTEGER NOT NULL,
  record_position   INTEGER NOT NULL,
  order_time        INTEGER,
  PRIMARY KEY (input_pk, chain, session_id)
) STRICT, WITHOUT ROWID;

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
CREATE TABLE event_key (
  key               INTEGER NOT NULL,        -- the first eight bytes of the hash of event.id
  id                INTEGER NOT NULL,        -- event.pk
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
-- A text stays while a block row names it or a statement kept apart from
-- block rows (a document's, or a message's beside its row) lists it;
-- `parse_holds` counts the latter.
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

-- One chain's statement of which repository a directory is, from
-- polylogue-repo-lookup inputs.
CREATE TABLE repository (
  input_pk          INTEGER NOT NULL REFERENCES input_key(pk),
  chain             INTEGER NOT NULL,
  path              TEXT NOT NULL,           -- the directory holding .git
  remote            TEXT,
  root_commits      TEXT NOT NULL,           -- JSON array, sorted
  PRIMARY KEY (input_pk, chain, path)
) STRICT, WITHOUT ROWID;

-- The statement of each directory that stands: an input's is the one its
-- most recent chain that states the directory makes, and between inputs
-- the one whose ID sorts first stands.
CREATE VIEW repository_shown AS
SELECT path, remote, root_commits FROM (
  SELECT r.path, r.remote, r.root_commits,
         row_number() OVER (
           PARTITION BY r.path ORDER BY k.id,
             coalesce((SELECT p.latest_revision FROM parse_state p
                       WHERE p.input_pk = r.input_pk AND p.chain = r.chain), r.chain) DESC
         ) AS place
  FROM repository r JOIN input_key k ON k.pk = r.input_pk)
WHERE place = 1;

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

-- A text belongs to a statement kept apart from block rows as long as any
-- block of its body uses it. The count is maintained from the owning rows
-- in their transactions.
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

-- index/index.db, group `parse`, after parse.sql: the session rows composed
-- from the parses present (writer/compose.rs, writer/session_rows.rs). The
-- row of an event carries the statement it is shown from; the other
-- statements of the same event are beside it in `event_other_parse`.

-- One session as readers see it. The columns after `harness_version` up to
-- `error_count` and `prompt_title`, `repo`, `repo_root`, `last_active_*` are
-- written by session summaries; the `live_*` columns by the live group.
CREATE TABLE session (
  pk                INTEGER PRIMARY KEY AUTOINCREMENT, -- never reused: threads keep a session's state in memory under it
  id                TEXT NOT NULL UNIQUE,    -- '<origin>:<native id>'
  origin            TEXT NOT NULL,
  native_id         TEXT NOT NULL,
  kind              TEXT NOT NULL,
  has_transcript    INTEGER NOT NULL DEFAULT 1,
  title             TEXT,
  title_source      TEXT,
  prompt_title      TEXT,
  cwd_json          TEXT,
  started_time      BLOB NOT NULL DEFAULT X'5b6e756c6c2c7b227175616c697479223a22756e6b6e6f776e227d5d',
  started_at        INTEGER,
  started_until     INTEGER,
  started_precision TEXT,
  last_active_at    INTEGER,
  last_active_until INTEGER,
  last_active_precision TEXT,
  cwd               TEXT,
  repo              TEXT,
  mode              TEXT,
  record_repo       TEXT,
  repo_root         TEXT,
  branch            TEXT,
  git_commit        TEXT,
  model_provider    TEXT,
  instructions      TEXT,
  harness           TEXT,
  harness_version   TEXT,
  message_count     INTEGER,
  human_prompt_count INTEGER,
  human_command_count INTEGER,
  word_count        INTEGER,
  human_word_count  INTEGER,
  model_word_count  INTEGER,
  thinking_count    INTEGER,
  compaction_count  INTEGER,
  tool_call_count   INTEGER,
  error_count       INTEGER,
  commit_number     INTEGER NOT NULL,        -- index commit of the last change to its own rows
  summary_commit_number INTEGER,             -- index commit of the session summary transaction that last wrote it
  live_commit_number INTEGER,                -- index commit of the last change to its live columns
  live_facts        TEXT,                    -- model LiveFacts as JSON
  live_last_at      INTEGER,
  tool_error_counts TEXT,                    -- [tool or null, count] pairs from the tool failures summary
  CHECK ((title IS NULL) = (title_source IS NULL)),
  CHECK ((started_at IS NULL) = (started_precision IS NULL)),
  CHECK (started_until IS NULL OR started_until > started_at),
  CHECK ((last_active_at IS NULL) = (last_active_precision IS NULL)),
  CHECK (last_active_until IS NULL OR last_active_until > last_active_at)
) STRICT;
CREATE INDEX session_started ON session(started_at);
CREATE INDEX session_commit_number ON session(commit_number);
CREATE INDEX session_cwd ON session(cwd);
CREATE INDEX session_repo ON session(repo) WHERE repo IS NOT NULL;
CREATE INDEX session_live ON session(live_last_at) WHERE live_last_at IS NOT NULL;
CREATE INDEX session_repo_root ON session(repo_root) WHERE repo_root IS NOT NULL;
CREATE INDEX session_live_commit_number ON session(live_commit_number) WHERE live_commit_number IS NOT NULL;
CREATE INDEX session_summary_commit_number ON session(summary_commit_number) WHERE summary_commit_number IS NOT NULL;
CREATE INDEX session_last_active ON session(last_active_at, id);
CREATE INDEX session_started_period ON session(started_until - started_at) WHERE started_until IS NOT NULL;
CREATE INDEX session_last_active_period ON session(last_active_until - last_active_at) WHERE last_active_until IS NOT NULL;

-- One working directory a session recorded, kept equal to the session row
-- by the triggers below so `cwd:` is a key range.
CREATE TABLE session_directory (
  cwd               TEXT NOT NULL,
  session_pk        INTEGER NOT NULL REFERENCES session(pk),
  PRIMARY KEY (cwd, session_pk)
) STRICT, WITHOUT ROWID;
CREATE INDEX session_directory_session ON session_directory(session_pk);
CREATE TRIGGER session_directory_added AFTER INSERT ON session BEGIN
  INSERT OR IGNORE INTO session_directory(cwd, session_pk)
    SELECT d.value, NEW.pk FROM json_each(json_insert(coalesce(NEW.cwd_json, '[]'), '$[#]', NEW.cwd)) d
     WHERE d.type = 'text';
END;
CREATE TRIGGER session_directory_changed AFTER UPDATE OF cwd, cwd_json ON session BEGIN
  DELETE FROM session_directory WHERE session_pk = OLD.pk;
  INSERT OR IGNORE INTO session_directory(cwd, session_pk)
    SELECT d.value, NEW.pk FROM json_each(json_insert(coalesce(NEW.cwd_json, '[]'), '$[#]', NEW.cwd)) d
     WHERE d.type = 'text';
END;
CREATE TRIGGER session_directory_removed AFTER DELETE ON session BEGIN
  DELETE FROM session_directory WHERE session_pk = OLD.pk;
END;

-- One message as readers see it, with the statement it is shown from: the
-- input, chain, byte range, place in the chain, route, hash and content
-- piece are that statement's. Where the statement names the message or its
-- session otherwise than the row shows them, `stated_id` and
-- `stated_session` hold what it says.
CREATE TABLE message (
  pk                INTEGER PRIMARY KEY,
  id                TEXT NOT NULL,
  session_pk        INTEGER NOT NULL REFERENCES session(pk),
  session_order     BLOB NOT NULL,           -- order time, input ID, position, as sortable bytes
  role              TEXT NOT NULL,
  written_by        TEXT NOT NULL,
  prompt_kind       TEXT,
  model             TEXT,
  at_time           BLOB NOT NULL DEFAULT X'5b6e756c6c2c7b227175616c697479223a22756e6b6e6f776e227d5d',
  at                INTEGER,
  at_until          INTEGER,
  at_precision      TEXT,
  parent_id         TEXT,
  input_pk          INTEGER NOT NULL REFERENCES input_key(pk),
  version_hash      BLOB NOT NULL,           -- the statement's hash
  source_chain      INTEGER NOT NULL,
  in_progress       INTEGER NOT NULL DEFAULT 0,
  on_active_path    INTEGER,
  duplicate_of      TEXT,
  duplicate_reason  TEXT,
  attrs_json        TEXT,
  input_tokens      INTEGER,
  output_tokens     INTEGER,
  cache_read_tokens INTEGER,
  cache_write_tokens INTEGER,
  cache_write_5m_tokens INTEGER,
  cache_write_1h_tokens INTEGER,
  reasoning_tokens  INTEGER,
  speed             TEXT,
  service_tier      TEXT,
  provider_cost_nusd INTEGER,
  cost_nusd         INTEGER,
  stop_reason       TEXT,
  duration_ms       INTEGER,
  words             INTEGER NOT NULL DEFAULT 0,
  stated_id         TEXT,                    -- NULL: the statement names it by id
  original_blocks   TEXT,                    -- source count when some original blocks are absent
  source_start      INTEGER NOT NULL,
  source_length     INTEGER NOT NULL CHECK (source_length >= 0),
  position          INTEGER NOT NULL,        -- its place in its chain
  record_position   INTEGER NOT NULL,
  order_time        INTEGER,
  route             TEXT NOT NULL,
  finish_state      TEXT NOT NULL,           -- complete | in_progress | ... (model Completion)
  id_kind           TEXT NOT NULL,
  response_key      TEXT,
  content_name      TEXT,
  content_group     INTEGER NOT NULL REFERENCES content_group(id),
  content_start     INTEGER NOT NULL,
  content_length    INTEGER NOT NULL,
  block_shape       ANY NOT NULL DEFAULT 0,  -- complete block count, or sparse block layout
  text_keys         TEXT,                    -- local block positions to text keys; NULL: as its block rows name them
  stated_session    TEXT,                    -- NULL: the session of session_pk
  stated_at         INTEGER,                 -- the statement's own time, where a `time` route gives the row another's
  CHECK ((at IS NULL) = (at_precision IS NULL)),
  CHECK (at_until IS NULL OR at_until > at)
) STRICT;
CREATE UNIQUE INDEX message_id ON message(id);
CREATE INDEX message_session ON message(session_pk, session_order, id);
CREATE INDEX message_parent ON message(session_pk, parent_id) WHERE duplicate_of IS NULL;
CREATE INDEX message_time ON message(at, session_order, id);
CREATE INDEX message_period ON message(at_until - at) WHERE at_until IS NOT NULL;
CREATE INDEX message_marked ON message(session_pk) WHERE on_active_path IS NOT NULL OR duplicate_of IS NOT NULL;
CREATE INDEX message_source ON message(input_pk, source_chain, source_start);
CREATE INDEX message_content_group ON message(content_group);
CREATE INDEX message_stated_id ON message(stated_id) WHERE stated_id IS NOT NULL;
CREATE INDEX message_stated_session ON message(stated_session) WHERE stated_session IS NOT NULL;
CREATE INDEX message_response ON message(input_pk, source_chain, response_key) WHERE response_key IS NOT NULL;
CREATE INDEX message_content_name ON message(input_pk, source_chain, content_name, source_start) WHERE content_name IS NOT NULL;
CREATE TRIGGER message_text_added AFTER INSERT ON message
WHEN new.text_keys IS NOT NULL AND new.text_keys <> '{}' BEGIN
  UPDATE text SET parse_holds = parse_holds + 1 WHERE id IN (SELECT value FROM json_each(new.text_keys));
END;
CREATE TRIGGER message_text_removed AFTER DELETE ON message
WHEN old.text_keys IS NOT NULL AND old.text_keys <> '{}' BEGIN
  UPDATE text SET parse_holds = parse_holds - 1 WHERE id IN (SELECT value FROM json_each(old.text_keys));
END;
CREATE TRIGGER message_text_changed AFTER UPDATE OF text_keys ON message
WHEN old.text_keys IS NOT new.text_keys BEGIN
  UPDATE text SET parse_holds = parse_holds - 1 WHERE id IN (
    SELECT value FROM json_each(coalesce(old.text_keys, '{}'))
    EXCEPT SELECT value FROM json_each(coalesce(new.text_keys, '{}')));
  UPDATE text SET parse_holds = parse_holds + 1 WHERE id IN (
    SELECT value FROM json_each(coalesce(new.text_keys, '{}'))
    EXCEPT SELECT value FROM json_each(coalesce(old.text_keys, '{}')));
END;

-- One chain's statement of a message that the message is not shown from,
-- with the row of the message it is a statement of (none: a newer chain of
-- its input no longer holds it, and nothing else states it). Equal
-- statements of one message name the same content piece.
CREATE TABLE message_other_parse (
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
  finish_state      TEXT NOT NULL,
  id_kind           TEXT NOT NULL,
  hash              BLOB NOT NULL,
  response_key      TEXT,
  content_name      TEXT,
  content_group     INTEGER NOT NULL REFERENCES content_group(id),
  content_start     INTEGER NOT NULL,
  content_length    INTEGER NOT NULL,
  text_keys         TEXT NOT NULL DEFAULT '{}', -- local block positions to text keys
  block_shape       ANY NOT NULL DEFAULT 0,
  message_pk        INTEGER REFERENCES message(pk),
  PRIMARY KEY (input_pk, chain, message_id)
) STRICT;
CREATE INDEX message_other_parse_id ON message_other_parse(message_id);
CREATE INDEX message_other_parse_message ON message_other_parse(message_pk) WHERE message_pk IS NOT NULL;
CREATE INDEX message_other_parse_session ON message_other_parse(session_id);
CREATE INDEX message_other_parse_source ON message_other_parse(input_pk, chain, source_start);
CREATE INDEX message_other_parse_group ON message_other_parse(content_group);
CREATE INDEX message_other_parse_response ON message_other_parse(input_pk, chain, response_key) WHERE response_key IS NOT NULL;
CREATE INDEX message_other_parse_content_name ON message_other_parse(input_pk, chain, content_name, source_start) WHERE content_name IS NOT NULL;
CREATE TRIGGER message_other_parse_text_added AFTER INSERT ON message_other_parse
WHEN new.text_keys <> '{}' BEGIN
  UPDATE text SET parse_holds = parse_holds + 1 WHERE id IN (SELECT value FROM json_each(new.text_keys));
END;
CREATE TRIGGER message_other_parse_text_removed AFTER DELETE ON message_other_parse
WHEN old.text_keys <> '{}' BEGIN
  UPDATE text SET parse_holds = parse_holds - 1 WHERE id IN (SELECT value FROM json_each(old.text_keys));
END;
CREATE TRIGGER message_other_parse_text_changed AFTER UPDATE OF text_keys ON message_other_parse
WHEN old.text_keys <> new.text_keys BEGIN
  UPDATE text SET parse_holds = parse_holds - 1 WHERE id IN (
    SELECT value FROM json_each(old.text_keys) EXCEPT SELECT value FROM json_each(new.text_keys));
  UPDATE text SET parse_holds = parse_holds + 1 WHERE id IN (
    SELECT value FROM json_each(new.text_keys) EXCEPT SELECT value FROM json_each(old.text_keys));
END;

-- One route a field group of a message came from, where it is not the main route.
CREATE TABLE message_route (
  message_pk        INTEGER NOT NULL REFERENCES message(pk),
  field_group       TEXT NOT NULL,
  input_pk          INTEGER NOT NULL REFERENCES input_key(pk),
  chain             INTEGER NOT NULL,
  PRIMARY KEY (message_pk, field_group)
) STRICT, WITHOUT ROWID;

-- One content item of a message, naming a piece of its main parse's content.
CREATE TABLE block (
  pk                INTEGER PRIMARY KEY,
  message_pk        INTEGER NOT NULL REFERENCES message(pk),
  session_pk        INTEGER NOT NULL,
  position          INTEGER,
  kind              TEXT NOT NULL,
  text_id           INTEGER REFERENCES text(id),
  content_group     INTEGER NOT NULL,
  content_start     INTEGER NOT NULL,
  content_length    INTEGER NOT NULL,
  data_length       INTEGER,
  call_id           TEXT,
  blob_hash         BLOB,
  direction         TEXT,
  media_type        TEXT,
  file_name         TEXT,
  size              INTEGER,
  url               TEXT,
  encrypted         INTEGER NOT NULL DEFAULT 0,
  other_type        TEXT,
  source_position   TEXT                     -- original u64 position; NULL: the dense position the source implies
) STRICT;
CREATE UNIQUE INDEX block_message ON block(message_pk, position);
CREATE INDEX block_text ON block(text_id) WHERE text_id IS NOT NULL;
CREATE INDEX block_call ON block(session_pk, call_id) WHERE call_id IS NOT NULL;
CREATE INDEX block_sparse_source_position ON block(message_pk, source_position)
  WHERE source_position IS NOT NULL AND source_position IS NOT CAST(position AS TEXT);

-- One tool call paired with its result inside its session.
CREATE TABLE tool_call (
  pk                INTEGER PRIMARY KEY,
  session_pk        INTEGER NOT NULL,
  call_block_pk     INTEGER NOT NULL UNIQUE REFERENCES block(pk),
  call_id           TEXT,
  result_at         INTEGER,
  reported_duration_ms INTEGER,
  result_message_id TEXT,
  result_position   INTEGER,
  at                INTEGER,
  tool              TEXT,                    -- NULL when the source does not name the tool
  action            TEXT,
  command           TEXT,
  command_norm      TEXT,                    -- written by session summaries
  path              TEXT,
  outcome           TEXT NOT NULL,
  outcome_reason    TEXT,
  exit_code         INTEGER,
  run_by_script     INTEGER NOT NULL DEFAULT 0,
  CHECK ((result_message_id IS NULL) = (result_position IS NULL))
) STRICT;
CREATE INDEX tool_call_session ON tool_call(session_pk, at);
CREATE INDEX tool_call_pairing ON tool_call(session_pk, call_id) WHERE call_id IS NOT NULL;
CREATE INDEX tool_call_action ON tool_call(action, NULLIF(outcome, 'unknown'));
CREATE INDEX tool_call_failure_time ON tool_call((result_message_id IS NULL), at)
  WHERE NULLIF(outcome, 'unknown') IN ('error');
CREATE INDEX tool_call_repo_command ON tool_call(command_norm, at) WHERE command_norm IS NOT NULL;
CREATE INDEX tool_call_result ON tool_call(result_message_id) WHERE result_message_id IS NOT NULL;
CREATE INDEX tool_call_script ON tool_call(session_pk) WHERE run_by_script = 1;
CREATE INDEX tool_call_time ON tool_call(at, call_block_pk);

-- One relation between two sessions as every reader sees it.
CREATE TABLE session_link (
  pk                INTEGER PRIMARY KEY,
  parent_id         TEXT NOT NULL,
  child_id          TEXT NOT NULL,
  kind              TEXT NOT NULL,
  reason            TEXT,
  copies_prefix     INTEGER NOT NULL DEFAULT 0 CHECK (copies_prefix IN (0, 1)),
  branch_point      TEXT,
  spawning_call     TEXT,
  evidence          TEXT NOT NULL,
  source_chain      INTEGER NOT NULL DEFAULT 0,
  input_pk          INTEGER NOT NULL REFERENCES input_key(pk)
) STRICT;
CREATE INDEX session_link_key ON session_link(parent_id, child_id, kind, reason, branch_point, spawning_call);
CREATE INDEX session_link_child ON session_link(child_id, kind);

-- One event as readers see it, with the statement it is shown from: the
-- input, chain, byte range, kind, time, hash and content piece are that
-- statement's. Where the statement names the event, its session, its place or
-- the message it follows otherwise than the row shows them, the `stated_`
-- columns hold what it says.
CREATE TABLE event (
  pk                INTEGER PRIMARY KEY AUTOINCREMENT,
  id                TEXT NOT NULL,
  session_pk        INTEGER REFERENCES session(pk),
  position          INTEGER NOT NULL,
  after_message_id  TEXT,
  kind              TEXT NOT NULL,
  at                INTEGER,
  at_until          INTEGER,
  at_precision      TEXT,
  input_pk          INTEGER NOT NULL REFERENCES input_key(pk),
  source_chain      INTEGER NOT NULL,
  source_start      INTEGER,
  source_length     INTEGER CHECK (source_length >= 0),
  content_group     INTEGER NOT NULL REFERENCES content_group(id),
  content_start     INTEGER NOT NULL,
  content_length    INTEGER NOT NULL,
  data_length       INTEGER NOT NULL,
  session_order     BLOB,
  route             TEXT NOT NULL,
  hash              BLOB NOT NULL,
  imported_sources  TEXT CHECK (json_valid(imported_sources)), -- NULL: none
  stated_id         TEXT,                    -- NULL: id
  stated_session    TEXT,                    -- NULL: the session of session_pk
  stated_position   INTEGER,                 -- NULL: position
  stated_after      TEXT,                    -- NULL: after_message_id
  CHECK ((at IS NULL) = (at_precision IS NULL)),
  CHECK (at_until IS NULL OR at_until > at)
) STRICT;
CREATE INDEX event_session_order ON event(session_pk, session_order, id) WHERE session_pk IS NOT NULL;
CREATE INDEX event_path_marker ON event(session_pk) WHERE kind IN ('active_leaf', 'active_path_empty', 'active_path_unknown');
CREATE INDEX event_session ON event(session_pk, position);
CREATE INDEX event_input ON event(input_pk, source_chain, source_start);
CREATE INDEX event_after_id ON event(after_message_id) WHERE after_message_id IS NOT NULL;
CREATE INDEX event_kind ON event(kind, at);
CREATE INDEX event_time ON event(at, id);
CREATE INDEX event_period ON event(at_until - at) WHERE at_until IS NOT NULL;
CREATE INDEX event_content_group ON event(content_group);
CREATE INDEX event_stated_id ON event(stated_id) WHERE stated_id IS NOT NULL;
CREATE INDEX event_stated_session ON event(stated_session) WHERE stated_session IS NOT NULL;

-- One chain's statement of an event that the event is not shown from;
-- content is the encoded event, then its data.
CREATE TABLE event_other_parse (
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
  PRIMARY KEY (input_pk, chain, event_id)
) STRICT, WITHOUT ROWID;
CREATE INDEX event_other_parse_id ON event_other_parse(event_id);
CREATE INDEX event_other_parse_session ON event_other_parse(session_id) WHERE session_id IS NOT NULL;
CREATE INDEX event_other_parse_group ON event_other_parse(content_group);

-- Every chain's statement of an event: the one each event is shown from,
-- and the others.
CREATE VIEW event_parse AS
SELECT e.input_pk, e.source_chain AS chain, coalesce(e.stated_id, e.id) AS event_id,
       coalesce(e.stated_session, s.id) AS session_id, e.route,
       coalesce(e.stated_position, e.position) AS position, e.source_start, e.source_length,
       coalesce(e.stated_after, e.after_message_id) AS after_message_id, e.kind, e.at, e.hash,
       coalesce(e.imported_sources, '[]') AS imported_sources,
       e.content_group, e.content_start, e.content_length, e.data_length
FROM event e LEFT JOIN session s ON s.pk = e.session_pk
UNION ALL
SELECT input_pk, chain, event_id, session_id, route, position, source_start, source_length,
       after_message_id, kind, at, hash, imported_sources,
       content_group, content_start, content_length, data_length
FROM event_other_parse;

-- One document (text that is not a conversation) as readers see it.
CREATE TABLE document (
  pk                INTEGER PRIMARY KEY,
  id                TEXT NOT NULL UNIQUE,
  origin            TEXT NOT NULL,
  native_id         TEXT NOT NULL,
  purpose           TEXT NOT NULL,
  title             TEXT,
  at                INTEGER,
  at_until          INTEGER,
  at_precision      TEXT,
  authorship        TEXT NOT NULL,
  version_hash      BLOB NOT NULL,
  input_pk          INTEGER NOT NULL REFERENCES input_key(pk),
  source_chain      INTEGER NOT NULL,
  source_start      INTEGER NOT NULL,
  source_length     INTEGER NOT NULL,        -- was source_end
  fields            BLOB NOT NULL,           -- the shown version without its blocks, zstd JSON
  commit_number     INTEGER NOT NULL,        -- was changed
  CHECK ((at IS NULL) = (at_precision IS NULL)),
  CHECK (at_until IS NULL OR at_until > at)
) STRICT;
CREATE INDEX document_time ON document(at, id);

-- One block of a document.
CREATE TABLE document_block (
  document_pk       INTEGER NOT NULL REFERENCES document(pk) ON DELETE CASCADE,
  position          INTEGER NOT NULL,
  kind              TEXT NOT NULL,
  body              BLOB NOT NULL,
  text_id           INTEGER REFERENCES text(id),
  blob_hash         BLOB,
  data              BLOB,
  PRIMARY KEY (document_pk, position)
) STRICT, WITHOUT ROWID;
CREATE INDEX document_block_text ON document_block(text_id) WHERE text_id IS NOT NULL;

-- One session that is no longer shown because nothing states it any more
-- (the parse that stated it was replaced by one that does not), for the
-- change feed; emptied when a new index instance starts.
CREATE TABLE vanished_session (
  session_id        TEXT PRIMARY KEY,
  commit_number     INTEGER NOT NULL         -- was changed
) STRICT;
CREATE INDEX vanished_session_commit_number ON vanished_session(commit_number);

-- Every session ID a session is shown as: its own, unless exactly one other
-- session records it as an alias, and each alias it alone records.
CREATE VIEW session_name AS
SELECT s.pk AS session_pk, s.id AS stated_id FROM session s
WHERE (SELECT count(DISTINCT a.session_id) FROM session_alias a WHERE a.alias = s.id AND a.session_id <> s.id) <> 1
UNION ALL
SELECT s.pk, a.alias FROM session s JOIN session_alias a ON a.session_id = s.id AND a.alias <> s.id
WHERE (SELECT count(DISTINCT b.session_id) FROM session_alias b WHERE b.alias = a.alias AND b.session_id <> b.alias) = 1
GROUP BY s.pk, a.alias;

-- Every chain's statement of a message: the one each message is shown
-- from (named by the row's ID, or by the ID the statement gives where that
-- differs) and the others. A row's statement that holds every block lists
-- the texts its block rows name.
CREATE VIEW message_parse AS
SELECT m.input_pk, m.source_chain AS chain, m.id AS message_id,
       coalesce(m.stated_session, s.id) AS session_id, m.source_start, m.source_length,
       m.position, m.record_position, m.order_time,
       CASE WHEN EXISTS(SELECT 1 FROM message_route t WHERE t.message_pk = m.pk AND t.field_group = 'time')
            THEN m.stated_at ELSE m.at END AS at,
       m.route, m.finish_state, m.id_kind, m.version_hash AS hash, m.response_key, m.content_name,
       m.content_group, m.content_start, m.content_length,
       coalesce(m.text_keys, (SELECT json_group_object(b.position, b.text_id ORDER BY b.position)
                              FROM block b WHERE b.message_pk = m.pk AND b.text_id IS NOT NULL)) AS text_keys,
       m.block_shape
FROM message m JOIN session s ON s.pk = m.session_pk WHERE m.stated_id IS NULL
UNION ALL
SELECT m.input_pk, m.source_chain, m.stated_id,
       coalesce(m.stated_session, s.id), m.source_start, m.source_length,
       m.position, m.record_position, m.order_time,
       CASE WHEN EXISTS(SELECT 1 FROM message_route t WHERE t.message_pk = m.pk AND t.field_group = 'time')
            THEN m.stated_at ELSE m.at END,
       m.route, m.finish_state, m.id_kind, m.version_hash, m.response_key, m.content_name,
       m.content_group, m.content_start, m.content_length,
       coalesce(m.text_keys, (SELECT json_group_object(b.position, b.text_id ORDER BY b.position)
                              FROM block b WHERE b.message_pk = m.pk AND b.text_id IS NOT NULL)),
       m.block_shape
FROM message m JOIN session s ON s.pk = m.session_pk WHERE m.stated_id IS NOT NULL
UNION ALL
SELECT input_pk, chain, message_id, session_id, source_start, source_length, position, record_position,
       order_time, at, route, finish_state, id_kind, hash, response_key, content_name,
       content_group, content_start, content_length, text_keys, block_shape
FROM message_other_parse;

-- The message statements an input still holds: a content-named message a
-- more recent parsed chain of its input (by latest revision) no longer
-- holds is gone from that input.
CREATE VIEW current_message_parse AS
SELECT * FROM message_parse r
WHERE NOT (r.id_kind = 'content' AND EXISTS(SELECT 1 FROM parse_state p
  WHERE p.input_pk = r.input_pk AND p.state = 'parsed'
    AND coalesce(p.latest_revision, p.chain) > coalesce(
      (SELECT q.latest_revision FROM parse_state q WHERE q.input_pk = r.input_pk AND q.chain = r.chain),
      r.chain)));

-- Copied-prefix relations: from links that say a child copies its parent's
-- prefix, and from recorded shared prefixes. Never a logical-session edge.
CREATE VIEW session_prefix AS
SELECT DISTINCT l.parent_id, l.child_id, l.branch_point, 1 AS copies_prefix
FROM session_link l
WHERE l.kind <> 'reference' AND (l.copies_prefix = 1
  OR EXISTS(SELECT 1 FROM shared_prefix p WHERE p.parent_id = l.parent_id AND p.child_id = l.child_id))
UNION
SELECT DISTINCT l.parent_id, l.child_id, l.branch_point, 0
FROM session_link l
WHERE l.kind IN ('fork', 'continuation', 'resume') AND l.copies_prefix = 0
  AND NOT EXISTS(SELECT 1 FROM shared_prefix p WHERE p.parent_id = l.parent_id AND p.child_id = l.child_id)
UNION
SELECT DISTINCT p.parent_id, p.child_id, NULL, 1
FROM shared_prefix p
WHERE NOT EXISTS (
  SELECT 1 FROM session_link l
  WHERE l.parent_id = p.parent_id AND l.child_id = p.child_id AND l.kind <> 'reference');

-- A session whose statements changed by more than an append since it was
-- last composed: its rows are its last composition until composition from
-- marks composes it whole and removes the mark in the same transaction
-- (writer/marks.rs). One row per session name, stated or shown.
CREATE TABLE session_composition_due (
  session_id        TEXT PRIMARY KEY
) STRICT, WITHOUT ROWID;

-- A statement a row still carries that its chain no longer makes, until the
-- composition of its message hands the row to another statement or removes
-- it (writer/marks.rs).
CREATE TABLE statement_withdrawn (
  kind              TEXT NOT NULL CHECK (kind IN ('message', 'event')),
  input_pk          INTEGER NOT NULL REFERENCES input_key(pk),
  chain             INTEGER NOT NULL,
  id                TEXT NOT NULL,           -- the stated message or event ID
  session_id        TEXT,                    -- the session it is stated in; none for an event about its input
  PRIMARY KEY (kind, input_pk, chain, id)
) STRICT, WITHOUT ROWID;
CREATE INDEX statement_withdrawn_id ON statement_withdrawn(kind, id);
CREATE INDEX statement_withdrawn_session ON statement_withdrawn(session_id) WHERE session_id IS NOT NULL;
