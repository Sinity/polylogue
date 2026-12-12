-- Each statement holds a text once even when several positions name it.
-- Displayed block ownership is independent of these holds.
CREATE TRIGGER document_parse_text_added AFTER INSERT ON document_parse
WHEN new.text_keys <> '{}' BEGIN
  UPDATE text SET parse_holds = parse_holds + 1 WHERE id IN (SELECT value FROM json_each(new.text_keys));
END;
CREATE TRIGGER document_parse_text_removed AFTER DELETE ON document_parse
WHEN old.text_keys <> '{}' BEGIN
  UPDATE text SET parse_holds = parse_holds - 1 WHERE id IN (SELECT value FROM json_each(old.text_keys));
END;
CREATE TRIGGER document_parse_text_changed AFTER UPDATE OF text_keys ON document_parse
WHEN old.text_keys <> new.text_keys BEGIN
  UPDATE text SET parse_holds = parse_holds - 1 WHERE id IN (
    SELECT value FROM json_each(old.text_keys) EXCEPT SELECT value FROM json_each(new.text_keys));
  UPDATE text SET parse_holds = parse_holds + 1 WHERE id IN (
    SELECT value FROM json_each(new.text_keys) EXCEPT SELECT value FROM json_each(old.text_keys));
END;

CREATE TRIGGER message_parse_text_added AFTER INSERT ON message_parse
WHEN new.text_keys <> '{}' BEGIN
  UPDATE text SET parse_holds = parse_holds + 1 WHERE id IN (SELECT value FROM json_each(new.text_keys));
END;
CREATE TRIGGER message_parse_text_removed AFTER DELETE ON message_parse
WHEN old.text_keys <> '{}' BEGIN
  UPDATE text SET parse_holds = parse_holds - 1 WHERE id IN (SELECT value FROM json_each(old.text_keys));
END;
CREATE TRIGGER message_parse_text_changed AFTER UPDATE OF text_keys ON message_parse
WHEN old.text_keys <> new.text_keys BEGIN
  UPDATE text SET parse_holds = parse_holds - 1 WHERE id IN (
    SELECT value FROM json_each(old.text_keys) EXCEPT SELECT value FROM json_each(new.text_keys));
  UPDATE text SET parse_holds = parse_holds + 1 WHERE id IN (
    SELECT value FROM json_each(new.text_keys) EXCEPT SELECT value FROM json_each(old.text_keys));
END;
