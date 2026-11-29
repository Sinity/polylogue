-- index/index.db, group `summary`: session summaries, computed per session
-- from its session rows by the summary worker, off the index writer, for the
-- sessions marked pending. Each declared session summary keeps its own rule
-- version (meta `summary_versions`, summary.rs); the group identity covers
-- the SQL below.

-- One session summary of one session: the rule version it was computed
-- under and the state it keeps beside its rows.
CREATE TABLE summary_state (
  name              TEXT NOT NULL,
  session_pk        INTEGER NOT NULL REFERENCES session(pk) ON DELETE CASCADE,
  version           TEXT NOT NULL,
  state             BLOB,
  PRIMARY KEY (name, session_pk)
) STRICT, WITHOUT ROWID;
CREATE INDEX summary_state_session ON summary_state(session_pk);

-- One saved place in a session's row order from which its ordered session
-- summaries resume, with their state there.
CREATE TABLE summary_resume (
  session_pk        INTEGER NOT NULL REFERENCES session(pk) ON DELETE CASCADE,
  after             BLOB NOT NULL,
  rows              INTEGER NOT NULL,
  state             BLOB NOT NULL,
  PRIMARY KEY (session_pk, after)
) STRICT, WITHOUT ROWID;

-- One session whose session summaries are pending, marked in the transaction
-- that made them so; `from_order` is the earliest row key the changes reached;
-- `observed_at` is the activity time of the newest chain that marked it, so
-- the summary worker drains newest first (layout/ENGINE-LOOP.md);
-- `waiting_since` is set while a chain stating the session is still being
-- parsed toward the end of its stored bytes, so the worker leaves the session
-- until that parse reaches the end or for at most a few seconds
-- (layout/WRITE-PATH.md 2.4, settled sessions first).
CREATE TABLE summary_pending (
  session_pk        INTEGER PRIMARY KEY REFERENCES session(pk) ON DELETE CASCADE,
  observed_at       INTEGER,                 -- max over the marking chains' catch_up_order.observed_at
  waiting_since     INTEGER,                 -- Unix ms; NULL when no chain of it is mid-parse
  from_order        BLOB NOT NULL,
  repo_lookup       INTEGER NOT NULL DEFAULT 0,
  lineage           INTEGER NOT NULL DEFAULT 0,
  marked            INTEGER NOT NULL DEFAULT 0
) STRICT;
CREATE INDEX summary_pending_by_activity ON summary_pending(observed_at DESC, session_pk);

-- How many of one session's rows have one value of one field (`model` of its
-- messages, `tool` of its calls); 0 keeps a removal visible to Tab completion.
CREATE TABLE session_field_count (
  session_pk        INTEGER NOT NULL REFERENCES session(pk),
  field             TEXT NOT NULL,           -- model | tool
  value             TEXT NOT NULL,
  count             INTEGER NOT NULL CHECK (count >= 0),
  commit_number     INTEGER NOT NULL,        -- index commit that last changed count
  PRIMARY KEY (session_pk, field, value)
) STRICT, WITHOUT ROWID;
CREATE INDEX session_field_count_commit_number ON session_field_count(commit_number);

-- One session's first typed prompt with text.
CREATE TABLE session_first_prompt (
  session_pk        INTEGER PRIMARY KEY REFERENCES session(pk),
  message_pk        INTEGER,
  commit_number     INTEGER NOT NULL
) STRICT;
CREATE INDEX session_first_prompt_commit_number ON session_first_prompt(commit_number);

-- One session's timing figures: clocks, tool time, gaps, how it ended.
CREATE TABLE session_timing (
  session_pk        INTEGER PRIMARY KEY REFERENCES session(pk) ON DELETE CASCADE,
  first_at          INTEGER,
  last_at           INTEGER,
  time_source       TEXT NOT NULL,
  wall_ms           INTEGER,
  clustered_ms      INTEGER,
  tool_sum_ms       INTEGER,
  tool_union_ms     INTEGER,
  tool_overlap_ms   INTEGER,
  tool_untimed      INTEGER NOT NULL,
  tool_no_result    INTEGER NOT NULL,
  tool_same_timestamp INTEGER NOT NULL,
  tool_reversed     INTEGER NOT NULL,
  timed_messages    INTEGER NOT NULL,
  untimed_messages  INTEGER NOT NULL,
  unordered_gaps    INTEGER NOT NULL,
  first_failure_at  INTEGER,
  prompts_to_failure INTEGER NOT NULL,
  prompted          INTEGER NOT NULL,
  ends_with         TEXT NOT NULL,
  ends_with_message TEXT,
  last_stop_reason  TEXT
) STRICT;

-- One time figure of one session for one party (human, model, tool).
CREATE TABLE session_party_time (
  session_pk        INTEGER NOT NULL REFERENCES session(pk) ON DELETE CASCADE,
  party             TEXT NOT NULL,
  key               TEXT NOT NULL,
  ms                INTEGER NOT NULL CHECK (ms >= 0),
  PRIMARY KEY (session_pk, party, key)
) STRICT, WITHOUT ROWID;

-- One session's place in its lineage: its root and depth.
CREATE TABLE session_lineage (
  session_pk        INTEGER PRIMARY KEY REFERENCES session(pk) ON DELETE CASCADE,
  root              TEXT,
  depth             INTEGER,
  root_pending      INTEGER NOT NULL CHECK (root_pending IN (0, 1)),
  issue             TEXT
) STRICT;
CREATE INDEX session_lineage_root ON session_lineage(root, session_pk);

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
CREATE INDEX transcript_line_row ON transcript_line(session_pk, row_key) WHERE row_key IS NOT NULL;
CREATE INDEX transcript_line_prompt ON transcript_line(session_pk, position) WHERE class & 63 = 32;
CREATE INDEX transcript_line_compaction ON transcript_line(session_pk, position) WHERE class & 15 = 9;
CREATE INDEX transcript_line_microcompaction ON transcript_line(session_pk, position) WHERE class & 15 = 10;

-- One transcript line that carries a provider call ID.
CREATE TABLE transcript_call (
  session_pk        INTEGER NOT NULL REFERENCES session(pk),
  call_id           TEXT NOT NULL,
  position          INTEGER NOT NULL,
  class             INTEGER NOT NULL,
  PRIMARY KEY (session_pk, call_id, position)
) STRICT, WITHOUT ROWID;

-- One git commit a session's records link it to.
CREATE TABLE commit_link (
  session_pk        INTEGER NOT NULL REFERENCES session(pk),
  commit_hash       TEXT NOT NULL,
  evidence_block_pk INTEGER REFERENCES block(pk) ON DELETE CASCADE,
  evidence          TEXT NOT NULL,           -- commit-output | trailer | codex-git
  row_key           BLOB,
  PRIMARY KEY (session_pk, commit_hash)
) STRICT, WITHOUT ROWID;
CREATE INDEX commit_link_block ON commit_link(evidence_block_pk) WHERE evidence_block_pk IS NOT NULL;

-- One pull request a session's records link it to.
CREATE TABLE pull_request_link (
  session_pk        INTEGER NOT NULL REFERENCES session(pk),
  repo              TEXT NOT NULL,
  number            INTEGER NOT NULL,
  url               TEXT,
  evidence          TEXT NOT NULL,
  row_key           BLOB,
  PRIMARY KEY (session_pk, repo, number)
) STRICT, WITHOUT ROWID;
