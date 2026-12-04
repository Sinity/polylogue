-- The message parses an input still holds: a content-named message a more
-- recent parsed chain of its input (by latest revision) no longer holds is
-- gone from that input.
CREATE TEMP VIEW current_message_parse AS
SELECT * FROM message_parse r
WHERE NOT (r.id_kind = 'content' AND EXISTS(SELECT 1 FROM parse_state p
  WHERE p.input_pk = r.input_pk AND p.state = 'parsed'
    AND coalesce(p.latest_revision, p.chain) > coalesce(
      (SELECT q.latest_revision FROM parse_state q WHERE q.input_pk = r.input_pk AND q.chain = r.chain),
      r.chain)));

-- Each message parse a message is composed from: those naming its ID, and
-- those of a copy its session is shown for, whose session-named messages
-- carry the copy's ID where the shown one carries the session's
-- (`pl_renamed_message`, the writer's renaming rule).
CREATE TEMP VIEW composed_message_parse AS
SELECT m.pk AS message_pk, r.* FROM message m JOIN current_message_parse r ON r.message_id = m.id
UNION ALL
SELECT m.pk, r.* FROM message m JOIN session s ON s.pk = m.session_pk
JOIN session_name x ON x.session_pk = s.pk AND x.stated_id <> s.id
JOIN current_message_parse r ON r.session_id = x.stated_id
  AND r.message_id = pl_renamed_message(m.id, s.id, x.stated_id);
