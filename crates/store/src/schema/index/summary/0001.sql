-- index/index.db, group `summary`: session summaries, computed per session
-- from its session rows by the summary worker, off the index writer, for the
-- sessions marked pending. Each independently invalidated session summary
-- keeps its own rule version; the ordered summaries, which resume, run and
-- publish together, share one stamp `ordered`, a digest of their declared
-- rules and checkpoint codec (summary/ordered.rs). Meta `summary_versions`
-- records every stamp and the rules the ordered one covers; the group
-- identity covers the SQL below.

-- The rule version used for each session summary.
CREATE TABLE summary_state (
  name              TEXT NOT NULL,
  session_pk        INTEGER NOT NULL REFERENCES session(pk) ON DELETE CASCADE,
  version           TEXT NOT NULL,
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
-- the summary worker drains newest first;
-- `waiting_since` is set while a chain stating the session is still being
-- parsed toward the end of its stored bytes, so the worker leaves the session
-- until that parse reaches the end or for at most a few seconds
-- (settled sessions first).
CREATE TABLE summary_pending (
  session_pk        INTEGER PRIMARY KEY REFERENCES session(pk) ON DELETE CASCADE,
  observed_at       INTEGER,                 -- max over the marking chains' catch_up_order.observed_at
  waiting_since     INTEGER,                 -- Unix ms; NULL when no chain of it is mid-parse
  from_order        BLOB NOT NULL,
  lineage           INTEGER NOT NULL DEFAULT 0,
  marked            INTEGER NOT NULL DEFAULT 0
) STRICT;
CREATE INDEX summary_pending_by_activity ON summary_pending(observed_at DESC, session_pk);

-- Each mark of a pending session, by its count: a summary write the rows
-- outran keeps its states before the marks made after it was taken.
CREATE TABLE summary_mark (
  session_pk        INTEGER NOT NULL REFERENCES summary_pending(session_pk) ON DELETE CASCADE,
  marked            INTEGER NOT NULL,
  from_order        BLOB NOT NULL,
  PRIMARY KEY (session_pk, marked)
) STRICT, WITHOUT ROWID;

-- How many of one session's rows have one value of one field (`model` of its
-- messages, `tool` of its calls).
CREATE TABLE session_field_count (
  session_pk        INTEGER NOT NULL REFERENCES session(pk),
  field             TEXT NOT NULL,           -- model | tool
  value             TEXT NOT NULL,
  count             INTEGER NOT NULL CHECK (count > 0),
  PRIMARY KEY (session_pk, field, value)
) STRICT, WITHOUT ROWID;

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

-- What one session's own rows say for `ends_open` and `triage_score`
-- (summary/triage.rs).
CREATE TABLE session_triage (
  session_pk        INTEGER PRIMARY KEY REFERENCES session(pk) ON DELETE CASCADE,
  unanswered_prompt INTEGER NOT NULL CHECK (unanswered_prompt IN (0, 1)),
  unfinished_tool_call INTEGER NOT NULL CHECK (unfinished_tool_call IN (0, 1)),
  unrecovered_failures INTEGER NOT NULL,
  failure_streak    INTEGER NOT NULL
) STRICT;

-- The tokens of a session's own responses (summary/tokens.rs), summed over
-- those one price row prices alike. Costs are priced from it at reading.
CREATE TABLE session_tokens (
  session_pk        INTEGER NOT NULL REFERENCES session(pk) ON DELETE CASCADE,
  state             INTEGER NOT NULL,        -- 0: measured; 1: size not reported, or inconsistent; 2: response boundary unknown
  model             TEXT,
  day               INTEGER,                 -- days since 1970-01-01 UTC; NULL: no time
  service_tier      TEXT,
  speed             TEXT,
  prompt_band       INTEGER NOT NULL,        -- the largest price limit the prompts are above, or 0
  reported          INTEGER NOT NULL,        -- which counts every response of the row states, as bits in column order
  responses         INTEGER NOT NULL,
  input             INTEGER,
  output            INTEGER,
  cache_read        INTEGER,
  cache_write       INTEGER,
  reasoning         INTEGER,
  cache_write_long  INTEGER,                 -- part of cache_write
  provider_cost_nusd INTEGER,
  provider_costs    INTEGER NOT NULL         -- responses the provider gave a cost for
) STRICT;
CREATE INDEX session_tokens_session ON session_tokens(session_pk);

-- The moments one session was active: its clustered intervals, sorted and
-- disjoint, so a selection's time unions them across sessions.
CREATE TABLE session_active (
  session_pk        INTEGER NOT NULL REFERENCES session(pk) ON DELETE CASCADE,
  start_at          INTEGER NOT NULL,
  end_at            INTEGER NOT NULL CHECK (end_at > start_at),
  PRIMARY KEY (session_pk, start_at)
) STRICT, WITHOUT ROWID;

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

-- One git commit a session's records link it to.
CREATE TABLE commit_link (
  session_pk        INTEGER NOT NULL REFERENCES session(pk),
  commit_hash       TEXT NOT NULL,
  evidence_block_pk INTEGER REFERENCES block(pk) ON DELETE CASCADE,
  evidence          TEXT NOT NULL,           -- commit-output
  row_key           BLOB,
  PRIMARY KEY (session_pk, commit_hash)
) STRICT, WITHOUT ROWID;
CREATE INDEX commit_link_block ON commit_link(evidence_block_pk) WHERE evidence_block_pk IS NOT NULL;

-- One page a session's own transcript says it has at the provider. Not an
-- alias: a session can change its page, and a resumed copy can state the same.
CREATE TABLE session_url (
  session_pk        INTEGER NOT NULL REFERENCES session(pk),
  url               TEXT NOT NULL,
  row_key           BLOB NOT NULL,
  PRIMARY KEY (session_pk, url)
) STRICT, WITHOUT ROWID;
CREATE INDEX session_url_url ON session_url(url);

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

-- First tool output mentioning a GitHub issue, including failed checks.
CREATE TABLE issue_link (
  session_pk        INTEGER NOT NULL REFERENCES session(pk),
  repo              TEXT NOT NULL,
  number            INTEGER NOT NULL,
  evidence_block_pk INTEGER NOT NULL REFERENCES block(pk) ON DELETE CASCADE,
  row_key           BLOB NOT NULL,
  PRIMARY KEY (session_pk, repo, number)
) STRICT, WITHOUT ROWID;
CREATE INDEX issue_link_block ON issue_link(evidence_block_pk);

-- Where a session's model responses worked (summary/work.rs): one row
-- where the answer changes, holding from the response at `from_order` to
-- the next row's. Directories, not projects: which directories make up a
-- project is decided at reading.
CREATE TABLE work_span (
  session_pk        INTEGER NOT NULL REFERENCES session(pk) ON DELETE CASCADE,
  from_order        BLOB NOT NULL,           -- message.session_order
  places            TEXT NOT NULL,           -- JSON array of directories, sorted; [] with basis `start`
  basis             TEXT NOT NULL,           -- stated | command | same_turn | carried | start
  PRIMARY KEY (session_pk, from_order)
) STRICT, WITHOUT ROWID;

-- One directory a session's tool calls named, with how often.
CREATE TABLE session_place (
  session_pk        INTEGER NOT NULL REFERENCES session(pk) ON DELETE CASCADE,
  directory         TEXT NOT NULL,
  calls             INTEGER NOT NULL,        -- calls that ran in it or changed a file in it
  mentions          INTEGER NOT NULL,        -- calls that only read, searched or named it
  at                INTEGER,                 -- the first such call with a time
  PRIMARY KEY (session_pk, directory)
) STRICT, WITHOUT ROWID;
CREATE INDEX session_place_directory ON session_place(directory, session_pk);

-- A call and a gap may overlap. The message and block position identify
-- the source, independently of rowids assigned on rebuild.
CREATE TABLE session_interval (
  session_pk INTEGER NOT NULL REFERENCES session(pk) ON DELETE CASCADE,
  ordinal INTEGER NOT NULL,
  message TEXT NOT NULL,
  position INTEGER,
  call TEXT,
  party TEXT NOT NULL,
  activity TEXT NOT NULL,
  mode TEXT,
  started_at INTEGER,
  ended_at INTEGER,
  evidence TEXT NOT NULL,
  cause TEXT,
  tokens INTEGER,
  coverage TEXT NOT NULL,
  next_check TEXT,
  UNIQUE(session_pk,ordinal)
) STRICT;
CREATE INDEX interval_start ON session_interval(started_at,session_pk);
