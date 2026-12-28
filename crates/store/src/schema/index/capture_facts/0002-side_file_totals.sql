-- How many side files each origin has of each kind, and how many of them
-- name a session. Status reads this after commits instead of counting every
-- side file.
CREATE TABLE side_file_totals (
  origin       TEXT NOT NULL,
  kind         TEXT NOT NULL,
  files        INTEGER NOT NULL CHECK (files > 0),
  in_sessions  INTEGER NOT NULL CHECK (in_sessions BETWEEN 0 AND files),
  PRIMARY KEY (origin, kind)
) STRICT, WITHOUT ROWID;
INSERT INTO side_file_totals
  SELECT origin, kind, count(*), count(session_id) FROM side_file GROUP BY origin, kind;

CREATE TRIGGER side_file_totals_added AFTER INSERT ON side_file BEGIN
  INSERT INTO side_file_totals VALUES (NEW.origin, NEW.kind, 1, NEW.session_id IS NOT NULL)
  ON CONFLICT(origin, kind) DO UPDATE SET
    files = files + 1,
    in_sessions = in_sessions + excluded.in_sessions;
END;
CREATE TRIGGER side_file_totals_removed AFTER DELETE ON side_file BEGIN
  DELETE FROM side_file_totals WHERE origin = OLD.origin AND kind = OLD.kind AND files = 1;
  UPDATE side_file_totals SET
    files = files - 1,
    in_sessions = in_sessions - (OLD.session_id IS NOT NULL)
  WHERE origin = OLD.origin AND kind = OLD.kind;
END;
CREATE TRIGGER side_file_totals_changed AFTER UPDATE OF origin, kind, session_id ON side_file
WHEN (OLD.origin, OLD.kind, OLD.session_id IS NULL)
  IS NOT (NEW.origin, NEW.kind, NEW.session_id IS NULL)
BEGIN
  DELETE FROM side_file_totals WHERE origin = OLD.origin AND kind = OLD.kind AND files = 1;
  UPDATE side_file_totals SET
    files = files - 1,
    in_sessions = in_sessions - (OLD.session_id IS NOT NULL)
  WHERE origin = OLD.origin AND kind = OLD.kind;
  INSERT INTO side_file_totals VALUES (NEW.origin, NEW.kind, 1, NEW.session_id IS NOT NULL)
  ON CONFLICT(origin, kind) DO UPDATE SET
    files = files + 1,
    in_sessions = in_sessions + excluded.in_sessions;
END;
