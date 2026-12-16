-- index/index.db, group `parse`, after parse.sql: the session rows composed
-- from the parses present (writer/compose.rs, writer/session_rows.rs).

-- One session as readers see it. The columns after `harness_version` up to
-- `error_count` and `prompt_title`, `repo`, `repo_root`, `last_active_*`, `logical_active_*` are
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
  logical_active_at INTEGER,                 -- last_active of the latest session in its logical session, on a root;
  logical_active_until INTEGER,              -- its own last_active on any other session (lineage.rs)
  logical_active_precision TEXT,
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
  tool_error_counts TEXT,                    -- [tool or null, count] pairs from the counts summary
  CHECK ((title IS NULL) = (title_source IS NULL)),
  CHECK ((started_at IS NULL) = (started_precision IS NULL)),
  CHECK (started_until IS NULL OR started_until > started_at),
  CHECK ((last_active_at IS NULL) = (last_active_precision IS NULL)),
  CHECK (last_active_until IS NULL OR last_active_until > last_active_at),
  CHECK ((logical_active_at IS NULL) = (logical_active_precision IS NULL)),
  CHECK (logical_active_until IS NULL OR logical_active_until > logical_active_at)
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
-- Logical listings order roots by the activity of their whole logical session.
CREATE INDEX session_logical_active ON session(logical_active_at, id);
-- Directory briefs break activity ties by typed session ID. The resident
-- set and latest-session queries need the reverse ID order above.
CREATE INDEX session_directory_recency ON session(last_active_at DESC, origin, id)
  WHERE kind = 'main' AND has_transcript = 1 AND cwd IS NOT NULL;
CREATE INDEX session_started_period ON session(started_until - started_at) WHERE started_until IS NOT NULL;
CREATE INDEX session_last_active_period ON session(last_active_until - last_active_at) WHERE last_active_until IS NOT NULL;

CREATE INDEX session_origin_activity ON session(origin, last_active_at) WHERE has_transcript = 1;
CREATE INDEX session_live_root ON session(id)
  WHERE json_extract(live_facts, '$.root') IS NOT NULL
    AND json_extract(live_facts, '$.root_gone_at') IS NULL
    AND json_extract(live_facts, '$.ended_at') IS NULL;

-- Status counts include the summaries already present on stubs. Count all
-- rows separately so removing the last stub also removes its origin.
CREATE TABLE session_totals (
  origin       TEXT PRIMARY KEY,
  sessions     INTEGER NOT NULL CHECK (sessions >= 0),
  transcripts  INTEGER NOT NULL CHECK (transcripts BETWEEN 0 AND sessions),
  messages     INTEGER NOT NULL CHECK (messages >= 0),
  tool_calls   INTEGER NOT NULL CHECK (tool_calls >= 0)
) STRICT, WITHOUT ROWID;

CREATE TRIGGER session_totals_added AFTER INSERT ON session BEGIN
  INSERT INTO session_totals VALUES
    (NEW.origin, 1, NEW.has_transcript, coalesce(NEW.message_count,0), coalesce(NEW.tool_call_count,0))
  ON CONFLICT(origin) DO UPDATE SET
    sessions = sessions + 1,
    transcripts = transcripts + excluded.transcripts,
    messages = messages + excluded.messages,
    tool_calls = tool_calls + excluded.tool_calls;
END;

CREATE TRIGGER session_totals_removed AFTER DELETE ON session BEGIN
  UPDATE session_totals SET
    sessions = sessions - 1,
    transcripts = transcripts - OLD.has_transcript,
    messages = messages - coalesce(OLD.message_count,0),
    tool_calls = tool_calls - coalesce(OLD.tool_call_count,0)
  WHERE origin = OLD.origin;
  SELECT raise(ABORT, 'missing session totals') WHERE changes() <> 1;
  DELETE FROM session_totals WHERE origin = OLD.origin AND sessions = 0;
END;

-- A session's native identity stays with its row and everything that
-- references its primary key. Another identity needs its own row.
CREATE TRIGGER session_identity BEFORE UPDATE OF id, origin, native_id ON session
WHEN (OLD.id, OLD.origin, OLD.native_id) IS NOT (NEW.id, NEW.origin, NEW.native_id)
BEGIN
  SELECT raise(ABORT, 'a session row cannot change identity');
END;

CREATE TRIGGER session_totals_changed
AFTER UPDATE OF has_transcript, message_count, tool_call_count ON session
WHEN (OLD.has_transcript, coalesce(OLD.message_count,0), coalesce(OLD.tool_call_count,0))
  IS NOT (NEW.has_transcript, coalesce(NEW.message_count,0), coalesce(NEW.tool_call_count,0))
BEGIN
  UPDATE session_totals SET
    transcripts = transcripts - OLD.has_transcript + NEW.has_transcript,
    messages = messages - coalesce(OLD.message_count,0) + coalesce(NEW.message_count,0),
    tool_calls = tool_calls - coalesce(OLD.tool_call_count,0) + coalesce(NEW.tool_call_count,0)
  WHERE origin = OLD.origin;
  SELECT raise(ABORT, 'missing session totals') WHERE changes() <> 1;
END;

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

-- A stated session whose composed rows (session, message, message_route,
-- block, tool_call, event, session_link and its transcript) may trail its
-- statements since commit from_counter. The component is keyed by session:
-- the writer marks every session, by its stated and shown IDs, that a
-- deferred change can reach through aliases, shared message IDs, links,
-- copied prefixes and call outcomes, and composing a marked session
-- composes it whole. Reads of a marked session report it pending.
-- marked_at is the last commit that marked it: a composition read at a
-- snapshot applies only while the marks it read are unchanged.
CREATE TABLE compose_pending (
  session_id        TEXT PRIMARY KEY,
  from_counter      INTEGER NOT NULL,
  marked_at         INTEGER NOT NULL
) STRICT, WITHOUT ROWID;

-- Content groups a withdrawn or replaced statement named while composition
-- was deferred: stale block rows can still name them, so they are freed
-- when composition applies, once nothing names them.
CREATE TABLE compose_released (
  content_group     INTEGER PRIMARY KEY
) STRICT;

-- A chain's statement keeps its own names, coordinates and body even
-- when it stops supplying the displayed message. message_pk links every
-- associated statement, including the selected one, to the displayed row.
-- A superseded content-named statement can have no displayed row.
CREATE TABLE message_parse (
  pk                INTEGER PRIMARY KEY AUTOINCREMENT,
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
  blocks_hash       BLOB,                    -- the hash of its blocks alone; NULL: it holds none
  response_key      TEXT,
  content_name      TEXT,
  content_group     INTEGER NOT NULL REFERENCES content_group(id),
  content_start     INTEGER NOT NULL,
  content_length    INTEGER NOT NULL,
  text_keys         TEXT NOT NULL DEFAULT '{}', -- local block positions to text keys
  block_shape       ANY NOT NULL DEFAULT 0,
  message_pk        INTEGER REFERENCES message(pk) ON DELETE SET NULL,
  -- How the statement stands apart from its message's shown row: 2 when
  -- that row is in a session other than the one the statement's session is
  -- shown as, or there is none; 1 when it states other content than the
  -- selected statement; NULL otherwise. Kept equal to the view
  -- `statement_apart` by its triggers once the index has filled; a fill
  -- from empty leaves it NULL and sets it in one pass at its end.
  apart             INTEGER CHECK (apart IN (1, 2)),
  UNIQUE (input_pk, chain, message_id, session_id)
) STRICT;
CREATE INDEX message_parse_id ON message_parse(pl_id_key(message_id));
CREATE INDEX message_parse_sparse ON message_parse(message_id) WHERE typeof(block_shape)='blob';
CREATE UNIQUE INDEX message_parse_message ON message_parse(message_pk, pk);
CREATE INDEX message_parse_session ON message_parse(session_id,input_pk,chain,position,record_position);
CREATE INDEX message_parse_source ON message_parse(input_pk, chain, source_start);
CREATE INDEX message_parse_group ON message_parse(content_group);
CREATE INDEX message_parse_response ON message_parse(input_pk, chain, response_key) WHERE response_key IS NOT NULL;
CREATE INDEX message_parse_content_name ON message_parse(input_pk, chain, content_name, source_start) WHERE content_name IS NOT NULL;
-- The statements a change to their session's parent facts can reach.
CREATE INDEX message_parse_apart ON message_parse(session_id, apart) WHERE apart IS NOT NULL;

-- The selected source and each field donor must belong to this message
-- at commit. The deferred pairs allow the owners to change places without
-- temporarily deleting an identity or inventing a placeholder source.
CREATE TABLE message (
  pk                INTEGER PRIMARY KEY,
  id                TEXT NOT NULL,
  session_pk        INTEGER NOT NULL REFERENCES session(pk),
  statement_pk      INTEGER NOT NULL,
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
  cache_write_long_tokens INTEGER,
  reasoning_tokens  INTEGER,
  speed             TEXT,
  service_tier      TEXT,
  provider_cost_nusd INTEGER,
  stop_reason       TEXT,
  duration_ms       INTEGER,
  words             INTEGER NOT NULL DEFAULT 0,
  original_blocks   TEXT,                    -- source count when some original blocks are absent
  copy_of           TEXT,                    -- the ID its source stated, shown in the origin with other content
  FOREIGN KEY (pk, statement_pk) REFERENCES message_parse(message_pk, pk) DEFERRABLE INITIALLY DEFERRED,
  CHECK ((at IS NULL) = (at_precision IS NULL)),
  CHECK (at_until IS NULL OR at_until > at)
) STRICT;
CREATE INDEX message_statement ON message(statement_pk);
CREATE UNIQUE INDEX message_id ON message(id);
CREATE INDEX message_session ON message(session_pk, session_order, id);
CREATE INDEX message_parent ON message(session_pk, parent_id) WHERE duplicate_of IS NULL;
CREATE INDEX message_time ON message(at, session_order, id);
CREATE INDEX message_period ON message(at_until - at) WHERE at_until IS NOT NULL;
CREATE INDEX message_copy ON message(copy_of, session_pk) WHERE copy_of IS NOT NULL;
CREATE INDEX message_marked ON message(session_pk) WHERE on_active_path IS NOT NULL OR duplicate_of IS NOT NULL;

-- The selected prose containing a marker, ordered by its source coordinates.
-- The original message stores the body. A changed parse replaces these rows.
CREATE TABLE message_marker (
  message_pk INTEGER NOT NULL REFERENCES message(pk) ON DELETE CASCADE,
  block INTEGER NOT NULL,
  offset INTEGER NOT NULL,
  id TEXT NOT NULL,
  problem TEXT,
  PRIMARY KEY(message_pk,block,offset)
) STRICT, WITHOUT ROWID;
CREATE INDEX message_marker_id ON message_marker(id);

-- A field group taken from a statement other than the selected one.
CREATE TABLE message_route (
  message_pk        INTEGER NOT NULL REFERENCES message(pk),
  field_group       TEXT NOT NULL,
  statement_pk      INTEGER NOT NULL,
  FOREIGN KEY (message_pk, statement_pk) REFERENCES message_parse(message_pk, pk) DEFERRABLE INITIALLY DEFERRED,
  PRIMARY KEY (message_pk, field_group)
) STRICT, WITHOUT ROWID;
CREATE INDEX message_route_source ON message_route(statement_pk);

-- One content item of a message, naming a piece of its selected statement's content.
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
  source_position   TEXT,                    -- original u64 position; NULL: the dense position the source implies
  -- The search index its text belongs to: 1 prose, 2 tool output.
  role              INTEGER GENERATED ALWAYS AS (iif(kind IN ('tool_call', 'tool_result'), 2, 1)) VIRTUAL
) STRICT;
CREATE UNIQUE INDEX block_message ON block(message_pk, position);
CREATE INDEX block_text ON block(text_id, role) WHERE text_id IS NOT NULL;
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
  -- What pairing read of the call's end; the reason of a call nothing
  -- answers is read from the rows after it (session_sql::call_reason).
  outcome_reason    TEXT,
  exit_code         INTEGER,
  run_by_script     INTEGER NOT NULL DEFAULT 0,
  CHECK ((result_message_id IS NULL) = (result_position IS NULL))
) STRICT;
CREATE INDEX tool_call_session ON tool_call(session_pk, at);
CREATE INDEX tool_call_pairing ON tool_call(session_pk, call_id) WHERE call_id IS NOT NULL;
CREATE INDEX tool_call_action ON tool_call(action, NULLIF(outcome, 'unknown'));
-- since: on calls is a range of times for calls with a result and every
-- call without one: by outcome when the query names one, else by time.
CREATE INDEX tool_call_result_time ON tool_call((result_message_id IS NULL), at);
CREATE INDEX tool_call_outcome_time ON tool_call((result_message_id IS NULL), NULLIF(outcome, 'unknown'), at);
-- Failed calls, a small part of all calls, whatever else the query asks.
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

-- The event as stated, including the original position, session and
-- preceding message. Its content holds the encoded event followed by data.
CREATE TABLE event_parse (
  pk                INTEGER PRIMARY KEY AUTOINCREMENT,
  input_pk          INTEGER NOT NULL REFERENCES input_key(pk),
  chain             INTEGER NOT NULL,
  event_id          TEXT NOT NULL,
  shown_as          TEXT CHECK (shown_as <> event_id), -- only when an alias changes the name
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
CREATE INDEX event_parse_id ON event_parse(pl_id_key(coalesce(shown_as,event_id)));
CREATE INDEX event_parse_session ON event_parse(session_id) WHERE session_id IS NOT NULL;
CREATE INDEX event_parse_source ON event_parse(input_pk, chain, source_start);
CREATE INDEX event_parse_group ON event_parse(content_group);
-- The events that follow a message: its composition places them.
CREATE INDEX event_parse_after ON event_parse(after_message_id) WHERE after_message_id IS NOT NULL;

-- Placement and fields indexed for the displayed event.
CREATE TABLE event (
  pk                INTEGER PRIMARY KEY AUTOINCREMENT,
  id                TEXT NOT NULL,
  session_pk        INTEGER REFERENCES session(pk),
  statement_pk      INTEGER NOT NULL UNIQUE REFERENCES event_parse(pk) DEFERRABLE INITIALLY DEFERRED,
  position          INTEGER NOT NULL,
  after_message_id  TEXT,
  kind              TEXT NOT NULL,
  at                INTEGER,
  at_until          INTEGER,
  at_precision      TEXT,
  session_order     BLOB,
  CHECK ((at IS NULL) = (at_precision IS NULL)),
  CHECK (at_until IS NULL OR at_until > at)
) STRICT;
-- Composition reads an event's row by the ID it is shown as.
CREATE INDEX event_id ON event(id);
CREATE INDEX event_session_order ON event(session_pk, session_order, id) WHERE session_pk IS NOT NULL;
CREATE INDEX event_path_marker ON event(session_pk) WHERE kind IN ('active_leaf', 'active_path_empty', 'active_path_unknown');
CREATE INDEX event_session ON event(session_pk, position);
CREATE INDEX event_after_id ON event(after_message_id) WHERE after_message_id IS NOT NULL;
CREATE INDEX event_kind ON event(kind, at);
CREATE INDEX event_time ON event(at, id);
CREATE INDEX event_period ON event(at_until - at) WHERE at_until IS NOT NULL;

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

-- The one rule binding a session ID to the session it is shown as: one row
-- per claim another session records on an ID as its alias (a session
-- recording its own ID claims nothing). A claim binds the ID to its
-- claimant when no other session claims it; a contested ID binds to
-- itself. An ID without a row is unclaimed and names itself. The view
-- stays flat so that a seek by alias reads only that alias's claims
-- (session_alias_name); the reverse direction takes a session's recorded
-- aliases (session_alias_session) and tests each by this rule
-- (`session_names!` in session_sql.rs).
CREATE VIEW session_binding AS
SELECT a.alias, a.session_id AS claimant,
       CASE WHEN EXISTS (SELECT 1 FROM session_alias c
                         WHERE c.alias = a.alias AND c.session_id <> a.session_id
                           AND c.session_id <> c.alias)
            THEN a.alias ELSE a.session_id END AS session_id
FROM session_alias a WHERE a.session_id <> a.alias;

-- What `message_parse.apart` holds for each statement, from the facts it
-- follows: the statement's membership, session and content, its message's
-- session and selected statement, and the binding of the statement's
-- session. The triggers below keep the column equal to it, except while
-- the index fills from empty (`meta.index_start`): composition then reads
-- the view's joins, and the fill's end sets the column in one pass.
CREATE VIEW statement_apart AS
SELECT p.pk,
       CASE WHEN m.pk IS NULL OR m.session_pk IS NOT (SELECT s.pk FROM session s WHERE s.id = coalesce(
                 (SELECT b.session_id FROM session_binding b WHERE b.alias = p.session_id LIMIT 1),
                 p.session_id))
            THEN 2
            WHEN p.hash IS NOT selected.hash THEN 1 END AS apart
FROM message_parse p
LEFT JOIN message m ON m.pk = p.message_pk
LEFT JOIN message_parse selected ON selected.pk = m.statement_pk;
CREATE TRIGGER message_parse_apart_added AFTER INSERT ON message_parse
WHEN NOT EXISTS (SELECT 1 FROM meta WHERE key = 'index_start')
BEGIN
  UPDATE message_parse SET apart = (SELECT a.apart FROM statement_apart a WHERE a.pk = NEW.pk)
  WHERE pk = NEW.pk;
END;
CREATE TRIGGER message_parse_apart AFTER UPDATE OF message_pk, session_id, hash ON message_parse
WHEN NOT EXISTS (SELECT 1 FROM meta WHERE key = 'index_start')
BEGIN
  UPDATE message_parse SET apart = (SELECT a.apart FROM statement_apart a WHERE a.pk = message_parse.pk)
  WHERE pk = NEW.pk
    AND apart IS NOT (SELECT a.apart FROM statement_apart a WHERE a.pk = message_parse.pk);
  UPDATE message_parse SET apart = (SELECT a.apart FROM statement_apart a WHERE a.pk = message_parse.pk)
  WHERE message_pk = NEW.message_pk AND OLD.hash IS NOT NEW.hash
    AND NEW.pk = (SELECT statement_pk FROM message WHERE pk = NEW.message_pk)
    AND apart IS NOT (SELECT a.apart FROM statement_apart a WHERE a.pk = message_parse.pk);
END;
CREATE TRIGGER message_apart_added AFTER INSERT ON message
WHEN NOT EXISTS (SELECT 1 FROM meta WHERE key = 'index_start')
BEGIN
  UPDATE message_parse SET apart = (SELECT a.apart FROM statement_apart a WHERE a.pk = message_parse.pk)
  WHERE message_pk = NEW.pk
    AND apart IS NOT (SELECT a.apart FROM statement_apart a WHERE a.pk = message_parse.pk);
END;
CREATE TRIGGER message_apart_moved AFTER UPDATE OF session_pk, statement_pk ON message
WHEN NOT EXISTS (SELECT 1 FROM meta WHERE key = 'index_start')
BEGIN
  UPDATE message_parse SET apart = (SELECT a.apart FROM statement_apart a WHERE a.pk = message_parse.pk)
  WHERE message_pk = NEW.pk
    AND apart IS NOT (SELECT a.apart FROM statement_apart a WHERE a.pk = message_parse.pk);
END;
-- A binding follows the distinct pairs of an alias and its claimant.
CREATE TRIGGER session_alias_apart_added AFTER INSERT ON session_alias
WHEN NOT EXISTS (SELECT 1 FROM meta WHERE key = 'index_start')
  AND (SELECT count(*) FROM session_alias WHERE alias = NEW.alias AND session_id = NEW.session_id) = 1
BEGIN
  UPDATE message_parse SET apart = (SELECT a.apart FROM statement_apart a WHERE a.pk = message_parse.pk)
  WHERE session_id = NEW.alias
    AND apart IS NOT (SELECT a.apart FROM statement_apart a WHERE a.pk = message_parse.pk);
END;
CREATE TRIGGER session_alias_apart_removed AFTER DELETE ON session_alias
WHEN NOT EXISTS (SELECT 1 FROM meta WHERE key = 'index_start')
  AND NOT EXISTS (SELECT 1 FROM session_alias WHERE alias = OLD.alias AND session_id = OLD.session_id)
BEGIN
  UPDATE message_parse SET apart = (SELECT a.apart FROM statement_apart a WHERE a.pk = message_parse.pk)
  WHERE session_id = OLD.alias
    AND apart IS NOT (SELECT a.apart FROM statement_apart a WHERE a.pk = message_parse.pk);
END;

-- Every session ID a session is shown as: its own unless it binds to
-- another session, and each alias that binds to it (`session_binding`).
CREATE VIEW session_name AS
SELECT s.pk AS session_pk, s.id AS stated_id FROM session s
WHERE NOT EXISTS (SELECT 1 FROM session_binding b WHERE b.alias = s.id AND b.session_id <> b.alias)
UNION ALL
SELECT s.pk, b.alias FROM session_binding b JOIN session s ON s.id = b.session_id
WHERE b.session_id <> b.alias
GROUP BY s.pk, b.alias;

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

-- Keep a link's own assertion for transfer. Readers can also observe a
-- separate declaration for the pair. Restating a message establishes
-- neither a relationship nor its direction.
CREATE VIEW effective_link AS
SELECT l.pk, l.parent_id, l.child_id, l.kind, l.reason,
       l.copies_prefix AS recorded_copy,
       (l.copies_prefix OR EXISTS (
         SELECT 1 FROM shared_prefix p
         WHERE p.parent_id=l.parent_id AND p.child_id=l.child_id AND p.mode <> 'restated'
       )) AS copies_prefix,
       l.branch_point, l.spawning_call, l.evidence, l.source_chain, l.input_pk
FROM session_link l;

-- A declaration may have no corresponding link. It supplies a copied
-- prefix, never a logical-session edge.
CREATE VIEW session_prefix AS
SELECT l.parent_id, l.child_id, l.branch_point, l.copies_prefix
FROM effective_link l
WHERE l.kind <> 'reference' AND (l.copies_prefix OR l.kind IN ('fork', 'continuation', 'resume'))
UNION
SELECT p.parent_id, p.child_id, NULL, 1
FROM shared_prefix p
WHERE p.mode <> 'restated' AND NOT EXISTS (
  SELECT 1 FROM session_link l
  WHERE l.parent_id = p.parent_id AND l.child_id = p.child_id AND l.kind <> 'reference');

-- A message ID that a session's active path walked through, or ended at
-- without finding its row, that is not a row of that session: when that
-- message's row arrives, goes, moves or changes its parent, the session's
-- path is computed again.
CREATE TABLE active_path_elsewhere (
  message_id        TEXT NOT NULL,
  session_pk        INTEGER NOT NULL REFERENCES session(pk) ON DELETE CASCADE,
  PRIMARY KEY (message_id, session_pk)
) STRICT, WITHOUT ROWID;
CREATE INDEX active_path_elsewhere_session ON active_path_elsewhere(session_pk);

-- One line a transcript of a session can show, in reading order.
CREATE TABLE transcript_line (
  session_pk        INTEGER NOT NULL REFERENCES session(pk),
  position          INTEGER NOT NULL,
  source_key        BLOB,
  message_pk        INTEGER,
  event_pk          INTEGER,
  time_bound        INTEGER,
  row_key           BLOB,
  body              BLOB NOT NULL,
  class             INTEGER NOT NULL,
  call_id           TEXT,
  counts            BLOB,
  PRIMARY KEY (session_pk, position)
) STRICT, WITHOUT ROWID;
CREATE INDEX transcript_line_message ON transcript_line(message_pk) WHERE message_pk IS NOT NULL;
CREATE INDEX transcript_line_event ON transcript_line(event_pk) WHERE event_pk IS NOT NULL;
CREATE INDEX transcript_line_call ON transcript_line(session_pk, call_id, position, class)
  WHERE call_id IS NOT NULL;
CREATE INDEX transcript_line_row ON transcript_line(session_pk, row_key) WHERE row_key IS NOT NULL;
CREATE INDEX transcript_line_prompt ON transcript_line(session_pk, position) WHERE class & 63 = 32;
CREATE INDEX transcript_line_compaction ON transcript_line(session_pk, position) WHERE class & 15 = 9;
CREATE INDEX transcript_line_microcompaction ON transcript_line(session_pk, position) WHERE class & 15 = 10;

-- A session with visible lines publishes its counts and cursor versions
-- in the same transaction as those lines.
CREATE TABLE transcript_state (
  session_pk        INTEGER PRIMARY KEY REFERENCES session(pk) ON DELETE CASCADE,
  state             BLOB NOT NULL
) STRICT;
