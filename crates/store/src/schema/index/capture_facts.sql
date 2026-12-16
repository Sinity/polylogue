-- index/index.db, group `capture_facts`: facts the index takes from
-- inputs.db rows and paths and from Polylogue's own capture, not from parses.
-- Recomputed by reading inputs.db again from commit 0 for this group.
-- Repositories and import members come from parses and are in the `parse`
-- group; file walks and the file census follow the daemon's runs, not the
-- archive, and are kept outside the index (run_state.rs).

-- One input's current chain and activity time (the newest of its files'
-- modification times, or for an import of an export the newest message time
-- its scan found), for newest-first
-- catch-up (was archive.db `replay_order`, kept by triggers there; now
-- written by catch-up as it takes in inputs.db commits).
CREATE TABLE catch_up_order (
  input             TEXT PRIMARY KEY,
  format            TEXT NOT NULL,
  chain             INTEGER NOT NULL,
  observed_at       INTEGER,
  last_observation  TEXT  -- largest observation ID for origins with side files
) STRICT, WITHOUT ROWID;
CREATE INDEX catch_up_order_by_format ON catch_up_order(format, observed_at DESC, input, chain);
-- The sweep's order (layout/ENGINE-LOOP.md): newest activity first, then input.
CREATE INDEX catch_up_order_by_activity ON catch_up_order(observed_at DESC, input);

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
