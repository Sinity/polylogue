-- A session can have a mark on every message but no duplicates.
CREATE INDEX message_duplicate ON message(session_pk) WHERE duplicate_of IS NOT NULL;
-- The first and last marker sources establish whether record order alone
-- decides the active leaf. The shown position already has event_session.
CREATE INDEX event_marker_source ON event_parse(session_id, input_pk, chain)
  WHERE kind IN ('active_leaf', 'active_path_empty', 'active_path_unknown');
