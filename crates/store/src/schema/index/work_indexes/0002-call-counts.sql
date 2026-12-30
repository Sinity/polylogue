-- Count tools from the session summary without paging through transcript
-- metadata. Visibility needs the id, and bounded counts test the last time.
CREATE INDEX session_call_counts ON session(
  tool_counts, id, last_active_at, last_active_until, last_active_precision
);
