-- Sum of each item across chains for the capture diagnostics in status.
CREATE TABLE parse_item_total (
  item  TEXT PRIMARY KEY,
  count INTEGER NOT NULL
) STRICT, WITHOUT ROWID;
CREATE INDEX parse_item_total_count ON parse_item_total(count DESC, item);

CREATE TRIGGER parse_item_added AFTER INSERT ON parse_unused WHEN NEW.count <> 0 BEGIN
  INSERT INTO parse_item_total VALUES (NEW.item, NEW.count)
    ON CONFLICT(item) DO UPDATE SET count = count + excluded.count;
END;
CREATE TRIGGER parse_item_removed AFTER DELETE ON parse_unused WHEN OLD.count <> 0 BEGIN
  UPDATE parse_item_total SET count = count - OLD.count WHERE item = OLD.item;
  DELETE FROM parse_item_total WHERE item = OLD.item AND count = 0;
END;
CREATE TRIGGER parse_item_count_changed AFTER UPDATE OF count ON parse_unused
    WHEN NEW.item = OLD.item AND NEW.count <> OLD.count BEGIN
  INSERT INTO parse_item_total VALUES (NEW.item, NEW.count - OLD.count)
    ON CONFLICT(item) DO UPDATE SET count = count + excluded.count;
  DELETE FROM parse_item_total WHERE item = NEW.item AND count = 0;
END;
CREATE TRIGGER parse_item_renamed AFTER UPDATE OF item ON parse_unused
    WHEN NEW.item <> OLD.item BEGIN
  UPDATE parse_item_total SET count = count - OLD.count WHERE item = OLD.item;
  INSERT INTO parse_item_total VALUES (NEW.item, NEW.count)
    ON CONFLICT(item) DO UPDATE SET count = count + excluded.count;
  DELETE FROM parse_item_total WHERE item IN (OLD.item, NEW.item) AND count = 0;
END;
