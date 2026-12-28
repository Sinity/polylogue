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
