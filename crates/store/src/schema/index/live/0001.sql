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

-- What the hook lines around one tool call say of one HEAD log
-- (polylogue_model::live::head_log). An empty log is a call that ran Git in
-- a directory no hook read.
CREATE TABLE live_head_window (
  session_pk        INTEGER NOT NULL REFERENCES session(pk),
  call_id           TEXT NOT NULL,
  log               TEXT NOT NULL,
  started_at        INTEGER,                 -- NULL when its start was not seen
  ended_at          INTEGER NOT NULL,
  unavailable       TEXT,                    -- why the entries during the call are not known
  finished          BLOB NOT NULL,
  PRIMARY KEY (session_pk, call_id, log)
) STRICT, WITHOUT ROWID;
CREATE INDEX live_head_window_finished ON live_head_window(session_pk, finished);
-- The calls that may hold an entry without showing it, by when they ran. The
-- few long ones apart, so a search for those at one time stays short.
CREATE INDEX live_head_window_unread ON live_head_window(log, ended_at, started_at)
  WHERE unavailable IS NOT NULL;
CREATE INDEX live_head_window_unread_long ON live_head_window(log, ended_at, started_at)
  WHERE unavailable IS NOT NULL AND ended_at - started_at >= 3600000;

-- One entry of a HEAD log that appeared during a call. The same entry in two
-- calls' rows means that neither is known to have made it.
CREATE TABLE live_head_move (
  session_pk        INTEGER NOT NULL REFERENCES session(pk),
  call_id           TEXT NOT NULL,
  log               TEXT NOT NULL,
  position          INTEGER NOT NULL,        -- the byte its line starts at
  before_id         TEXT NOT NULL,
  after_id          TEXT NOT NULL,
  at                INTEGER NOT NULL,        -- as Git wrote it: a commit's own time can be set
  action            TEXT NOT NULL,
  creates           INTEGER NOT NULL,        -- the action makes a commit, not only a move to one
  finished          BLOB NOT NULL,
  PRIMARY KEY (session_pk, call_id, log, position)
) STRICT, WITHOUT ROWID;
CREATE INDEX live_head_move_finished ON live_head_move(session_pk, finished);
CREATE INDEX live_head_move_entry ON live_head_move(log, position);
CREATE INDEX live_head_move_commit ON live_head_move(after_id);
