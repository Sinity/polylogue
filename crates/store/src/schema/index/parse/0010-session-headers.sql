-- A Codex append refreshes the session's originating client. Forks can
-- carry several headers. Find all of them without reading every event.
CREATE INDEX event_session_header ON event(session_pk) WHERE kind = 'session_meta';
