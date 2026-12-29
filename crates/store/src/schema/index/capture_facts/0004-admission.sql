-- Arrival and activity are different clocks. Backdating a file changes its
-- place in catch-up, not the minute we last admitted bytes from it.
ALTER TABLE catch_up_order ADD COLUMN seen_at INTEGER;
CREATE INDEX capture_newest ON catch_up_order(format, seen_at);

-- SQLite rewrites an index when its column appears in the upsert's SET
-- list even if the value is unchanged. Leave same-minute appends alone.
CREATE TRIGGER capture_minute BEFORE INSERT ON catch_up_order
WHEN NEW.seen_at IS NOT NULL BEGIN
  UPDATE catch_up_order SET seen_at = NEW.seen_at
    WHERE input = NEW.input AND (seen_at IS NULL OR seen_at < NEW.seen_at);
END;
