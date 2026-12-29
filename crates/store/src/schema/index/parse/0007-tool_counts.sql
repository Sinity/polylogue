-- Counts rule 5 publishes [tool or null, stored outcome, count] triples.
-- Until then the ordered stamp is stale and readers use the calls themselves.
ALTER TABLE session RENAME COLUMN tool_error_counts TO tool_counts;
