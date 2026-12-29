-- RENAME checks every trigger. On a new index side_file does not yet
-- exist, so its reader moves to the group that creates it. A rebuild
-- of capture_facts in this transaction may already have removed it.
DROP TRIGGER IF EXISTS output_file_named;

-- Counts rule 5 publishes [tool or null, stored outcome, count] triples.
-- Until then the ordered stamp is stale and readers use the calls themselves.
ALTER TABLE session RENAME COLUMN tool_error_counts TO tool_counts;
