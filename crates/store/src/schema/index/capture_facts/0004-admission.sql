-- Arrival and activity are different clocks. Backdating a file changes its
-- place in catch-up, not the minute we last admitted bytes from it.
ALTER TABLE catch_up_order ADD COLUMN seen_at INTEGER;
-- An index from before has only activity. Start each origin with the time of
-- its most recently active input; the others are never read.
UPDATE catch_up_order SET seen_at = observed_at / 60000 * 60000
  WHERE input IN (SELECT input FROM (SELECT input, max(observed_at) FROM catch_up_order
    WHERE observed_at <= unixepoch() * 1000 GROUP BY format));
CREATE INDEX capture_newest ON catch_up_order(format, seen_at);

-- SQLite rewrites an index when its column appears in the upsert's SET
-- list even if the value is unchanged. Leave same-minute appends alone.
CREATE TRIGGER capture_minute BEFORE INSERT ON catch_up_order
WHEN NEW.seen_at IS NOT NULL BEGIN
  UPDATE catch_up_order SET seen_at = NEW.seen_at
    WHERE input = NEW.input AND (seen_at IS NULL OR seen_at < NEW.seen_at);
END;
