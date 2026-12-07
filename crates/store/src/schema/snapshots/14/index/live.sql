-- index/index.db, group `live`: what the live events of hook-spool inputs
-- say about running sessions (summary/live.rs). The `live_*` columns of
-- `session` belong to this group too. Recomputed by clearing these rows and
-- the live columns and re-reading the live events of the hook-spool parses.

-- One closed interval of a session's activity, waiting or stall.
CREATE TABLE live_interval (
  session_pk        INTEGER NOT NULL REFERENCES session(pk),
  aspect            TEXT NOT NULL,           -- activity | waiting_on | stall
  value             TEXT NOT NULL,
  started_at        INTEGER NOT NULL,
  ended_at          INTEGER NOT NULL,
  closed_by         TEXT NOT NULL,
  closed            BLOB NOT NULL,
  PRIMARY KEY (session_pk, aspect, started_at)
) STRICT;
CREATE INDEX live_interval_end ON live_interval(ended_at);
CREATE INDEX live_interval_closed ON live_interval(session_pk, closed);

-- One process of a live session: the harness root or one of its descendants.
CREATE TABLE live_process (
  session_pk        INTEGER NOT NULL REFERENCES session(pk),
  boot_id           TEXT NOT NULL,
  pid               INTEGER NOT NULL,
  start             INTEGER NOT NULL,        -- clock ticks after boot
  parent_pid        INTEGER,
  comm              TEXT,
  argv              TEXT,                    -- JSON array
  cwd               TEXT,
  started_at        INTEGER,
  ended_at          INTEGER,
  role              TEXT NOT NULL,           -- harness | child
  opened            BLOB NOT NULL,
  ended             BLOB,
  PRIMARY KEY (session_pk, boot_id, pid, start)
) STRICT;
