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
  ended_by          TEXT,                    -- exit | harness_exited | session_ended
  role              TEXT NOT NULL,           -- harness | child
  opened            BLOB NOT NULL,
  ended             BLOB,
  PRIMARY KEY (session_pk, boot_id, pid, start)
) STRICT;
-- The other sessions a process served.
CREATE INDEX live_process_identity ON live_process(boot_id, pid, start);

-- One reading of a process's counters, outside tool calls. Counters run from
-- the process's start and include the children it has waited for.
CREATE TABLE live_reading (
  session_pk        INTEGER NOT NULL REFERENCES session(pk),
  observed          BLOB NOT NULL,
  boot_id           TEXT NOT NULL,
  pid               INTEGER NOT NULL,
  start             INTEGER NOT NULL,
  at                INTEGER NOT NULL,
  logical_read_bytes    INTEGER,
  logical_write_bytes   INTEGER,
  read_calls            INTEGER,
  write_calls           INTEGER,
  storage_read_bytes    INTEGER,
  storage_write_bytes   INTEGER,
  cancelled_write_bytes INTEGER,
  cpu_ms                INTEGER,
  resident_bytes        INTEGER,
  unavailable       TEXT,                    -- why counters are absent
  PRIMARY KEY (session_pk, observed)
) STRICT, WITHOUT ROWID;
CREATE INDEX live_reading_process ON live_reading(session_pk, boot_id, pid, start);

-- What the harness process's counters grew by during one tool call.
CREATE TABLE live_call (
  session_pk        INTEGER NOT NULL REFERENCES session(pk),
  call_id           TEXT NOT NULL,
  boot_id           TEXT NOT NULL,
  pid               INTEGER NOT NULL,
  start             INTEGER NOT NULL,
  started_at        INTEGER,                 -- NULL when its start was not seen
  ended_at          INTEGER NOT NULL,
  overlapped        INTEGER NOT NULL,        -- another call of the session ran during it
  logical_read_bytes    INTEGER,
  logical_write_bytes   INTEGER,
  read_calls            INTEGER,
  write_calls           INTEGER,
  storage_read_bytes    INTEGER,
  storage_write_bytes   INTEGER,
  cancelled_write_bytes INTEGER,
  cpu_ms                INTEGER,
  unavailable       TEXT,
  finished          BLOB NOT NULL,
  PRIMARY KEY (session_pk, call_id)
) STRICT, WITHOUT ROWID;
CREATE INDEX live_call_id ON live_call(call_id);
CREATE INDEX live_call_finished ON live_call(session_pk, finished);
