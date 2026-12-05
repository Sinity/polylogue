-- The remaining sessions in a session group recompute, in activity order.
CREATE TABLE session_recompute (
  observed_at INTEGER NOT NULL,
  session_id  TEXT NOT NULL,
  PRIMARY KEY (observed_at DESC, session_id DESC)
) STRICT, WITHOUT ROWID;
