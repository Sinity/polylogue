-- index/index.db, group `capture_facts`: facts the index takes from
-- inputs.db rows and paths and from Polylogue's own capture, not from parses.
-- Recomputed by reading inputs.db again from commit 0 for this group, or (for
-- file_walk) at the next full walk. Repositories and import members come
-- from parses and are in the `parse` group.

-- One input's current chain and activity time (the newest of its files'
-- modification times, or for an import of an export the newest message time
-- its scan found), for newest-first
-- catch-up (was archive.db `replay_order`, kept by triggers there; now
-- written by catch-up as it takes in inputs.db commits).
CREATE TABLE catch_up_order (
  input             TEXT PRIMARY KEY,
  format            TEXT NOT NULL,
  chain             INTEGER NOT NULL,
  observed_at       INTEGER
) STRICT, WITHOUT ROWID;
CREATE INDEX catch_up_order_by_format ON catch_up_order(format, observed_at DESC, input, chain);
-- The sweep's order (layout/ENGINE-LOOP.md): newest activity first, then input.
CREATE INDEX catch_up_order_by_activity ON catch_up_order(observed_at DESC, input);

-- One machine's latest complete discovery walk (was `capture_coverage`).
CREATE TABLE file_walk (
  machine           TEXT PRIMARY KEY,
  observed_at       INTEGER NOT NULL,
  payload_json      TEXT NOT NULL
) STRICT, WITHOUT ROWID;

-- One side file linked to the session it belongs to: a file of an origin read
-- as stored bytes only (tool-results, file-history, todos, tasks, ...), its
-- kind from the location pattern it matched (sources/src/locations.rs), and
-- the session its path names (Claude Code writes the session ID into
-- projects/<project>/<session>/tool-results/, file-history/<session>/,
-- todos/<session>-agent-*.json and tasks/<session>/). NULL session_id: the
-- path names none; status counts it by origin and kind.
CREATE TABLE side_file (
  input             TEXT PRIMARY KEY,        -- inputs.db input.id
  origin            TEXT NOT NULL,           -- the tool whose file it is ('claude-code'), or the input's origin
  kind              TEXT NOT NULL,           -- polylogue_sources::locations::SideKind, e.g. 'tool output'
  session_id        TEXT                     -- '<origin>:<native id>' as session.id spells it
) STRICT, WITHOUT ROWID;
CREATE INDEX side_file_session ON side_file(session_id) WHERE session_id IS NOT NULL;
CREATE INDEX side_file_kind ON side_file(origin, kind);

-- One count of the last file census: how many inputs of one origin and kind
-- are in one state (read, reading, side, failed, no reader). Replaced whole
-- by each census; replies use it, marked as from the previous run, until the
-- first census after a start is in (layout/REPLY-STATE.md, decision 2).
CREATE TABLE file_census (
  origin            TEXT NOT NULL,
  kind              TEXT NOT NULL,           -- '' when the state has no kind
  state             TEXT NOT NULL,
  count             INTEGER NOT NULL CHECK (count >= 0),
  measured_at       INTEGER NOT NULL,
  PRIMARY KEY (origin, kind, state)
) STRICT, WITHOUT ROWID;
