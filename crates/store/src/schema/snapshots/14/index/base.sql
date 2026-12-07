-- index/index.db, group `base`: what every other group keys on. Never
-- dropped alone; a change here is a whole rebuild (GROUPS.md).
-- Rules for every index group file: STRICT everywhere; no CHECK list of enum
-- values (row codecs check them); range and JSON CHECKs are allowed;
-- `commit_number` is the index's own commit counter (meta `commit_number`).

-- One key of the index: `archive_id`, `inputs_commit` and `authored_commit`
-- (the commit numbers of inputs.db and authored.db it has taken in),
-- `commit_number`, `index_instance`, `cursor_key` (the secret that seals read
-- cursors), `boot_id`, `group_versions` (JSON map of group name to identity),
-- `in_place_steps` (JSON list of the in-place step names applied, OPEN.md),
-- `search_files`, `search_set`, `summary_versions`, `parsing_position`,
-- `import_observation_position`, `relationship_revision`,
-- `session_ancestry_revision`, `index_rebuild` (why it replaced the index
-- before it).
CREATE TABLE meta (
  key           TEXT PRIMARY KEY,
  value         TEXT NOT NULL
) STRICT;

-- One inputs.db input as the index keys it: a small integer per input.
CREATE TABLE input_key (
  pk            INTEGER PRIMARY KEY,
  id            TEXT NOT NULL UNIQUE,        -- inputs.db input.id
  origin        TEXT NOT NULL DEFAULT '',    -- the parser declaration used for this input
  route         TEXT NOT NULL DEFAULT 'live'
) STRICT;

-- One finished run of a named stage of long work (catch-up, a rebuild stage,
-- search filling): how much it did in how long, for estimates of the next
-- run. The last 20 per name are kept; a whole rebuild copies the rows from
-- the installed index into the new one before install (layout/REPLY-STATE.md).
CREATE TABLE stage_run (
  id                INTEGER PRIMARY KEY,
  name              TEXT NOT NULL,
  unit              TEXT NOT NULL,           -- files | bytes | sessions | texts | records | indexes
  done              INTEGER NOT NULL CHECK (done >= 0),
  seconds           REAL NOT NULL CHECK (seconds >= 0),
  ended_at          INTEGER NOT NULL
) STRICT;
CREATE INDEX stage_run_name ON stage_run(name, ended_at DESC);
