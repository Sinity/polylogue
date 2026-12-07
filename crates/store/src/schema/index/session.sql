-- index/index.db, group `parse`, after parse.sql: the session rows composed
-- from the parses present (writer/compose.rs, writer/session_rows.rs). The
-- row of an event carries the statement it is shown from; the other
-- statements of the same event are beside it in `event_other_parse`.

-- One session as readers see it. The columns after `harness_version` up to
-- `error_count` and `prompt_title`, `repo`, `repo_root`, `last_active_*` are
-- written by session summaries; the `live_*` columns by the live group.
CREATE TABLE session (
  pk                INTEGER PRIMARY KEY,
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

-- One message as readers see it: its main route's parse and the derived columns.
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
  version_hash      BLOB,
  source_chain      INTEGER,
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
  source_message_id TEXT,                    -- NULL when the parse uses id
  original_blocks   TEXT,                  -- source count when some original blocks are absent
  CHECK ((at IS NULL) = (at_precision IS NULL)),
  CHECK (at_until IS NULL OR at_until > at)
) STRICT;
CREATE UNIQUE INDEX message_id ON message(id);
CREATE INDEX message_session ON message(session_pk, session_order, id);
CREATE INDEX message_parent ON message(session_pk, parent_id) WHERE duplicate_of IS NULL;
CREATE INDEX message_time ON message(at, session_order, id);
CREATE INDEX message_period ON message(at_until - at) WHERE at_until IS NOT NULL;
CREATE INDEX message_marked ON message(session_pk) WHERE on_active_path IS NOT NULL OR duplicate_of IS NOT NULL;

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

-- Each message parse a message is composed from: those naming its ID, and
-- those of a copy its session is shown for, whose session-named messages
-- carry the copy's ID where the shown one carries the session's
-- (`pl_renamed_message`, the writer's renaming rule).
CREATE VIEW composed_message_parse AS
SELECT m.pk AS message_pk, r.* FROM message m JOIN current_message_parse r ON r.message_id = m.id
UNION ALL
SELECT m.pk, r.* FROM message m JOIN session s ON s.pk = m.session_pk
JOIN session_name x ON x.session_pk = s.pk AND x.stated_id <> s.id
JOIN current_message_parse r ON r.session_id = x.stated_id
  AND r.message_id = pl_renamed_message(m.id, s.id, x.stated_id);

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
