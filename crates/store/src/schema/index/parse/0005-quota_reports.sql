-- Counts each time a stored quota report was changed or removed. While the
-- count stands, whoever has read the reports needs only the newer events.
-- A statement stored again with the same content is no change.
CREATE TRIGGER quota_report_removed AFTER DELETE ON event
WHEN OLD.kind = 'quota_report' BEGIN
  INSERT INTO meta(key, value) VALUES ('quota_reports_revision', '1')
    ON CONFLICT(key) DO UPDATE SET value = CAST(value AS INTEGER) + 1;
END;
CREATE TRIGGER quota_report_changed AFTER UPDATE OF kind, at, session_pk, statement_pk ON event
WHEN (OLD.kind = 'quota_report' OR NEW.kind = 'quota_report')
  AND ((OLD.kind, OLD.at, OLD.session_pk) IS NOT (NEW.kind, NEW.at, NEW.session_pk)
    OR (OLD.statement_pk <> NEW.statement_pk
      AND (SELECT hash FROM event_parse WHERE pk = OLD.statement_pk)
        IS NOT (SELECT hash FROM event_parse WHERE pk = NEW.statement_pk)))
BEGIN
  INSERT INTO meta(key, value) VALUES ('quota_reports_revision', '1')
    ON CONFLICT(key) DO UPDATE SET value = CAST(value AS INTEGER) + 1;
END;
CREATE TRIGGER quota_report_restated AFTER UPDATE OF hash ON event_parse
WHEN OLD.kind = 'quota_report' AND OLD.hash <> NEW.hash BEGIN
  INSERT INTO meta(key, value) VALUES ('quota_reports_revision', '1')
    ON CONFLICT(key) DO UPDATE SET value = CAST(value AS INTEGER) + 1;
END;
