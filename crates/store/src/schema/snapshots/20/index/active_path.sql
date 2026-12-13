-- index/index.db, group `active_path`: what a session's active path read
-- outside the session's own rows (summary/active_path.rs). The marks
-- themselves are `message.on_active_path`, in `parse`. Recomputed by
-- computing the active path of every session with a path marker again.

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
