-- A missing call is a visible lineage issue. Keep that case (NULL)
-- separate from calls outside a requested transcript window.
CREATE TABLE spawn_card (
  link INTEGER PRIMARY KEY,
  parent_id TEXT NOT NULL,
  call_id TEXT,
  position INTEGER
) STRICT;
CREATE INDEX spawn_window ON spawn_card(parent_id, position);
CREATE INDEX spawn_call ON spawn_card(parent_id, call_id);
CREATE INDEX other_children ON session_link(parent_id) WHERE kind <> 'spawn';

-- EntryClass 4 and 5 are calls. Several lines can name the same call.
CREATE VIEW spawn_place AS
SELECT l.pk AS link, l.parent_id, l.spawning_call AS call_id,
       (SELECT min(t.position) FROM transcript_line t
        WHERE t.session_pk=(SELECT pk FROM session WHERE id=l.parent_id)
          AND t.call_id=l.spawning_call AND t.class & 15 IN (4,5)) AS position
FROM session_link l WHERE l.kind='spawn';

INSERT INTO spawn_card SELECT * FROM spawn_place;
CREATE TRIGGER spawn_added AFTER INSERT ON session_link WHEN new.kind='spawn'
BEGIN
  INSERT INTO spawn_card SELECT * FROM spawn_place WHERE link=new.pk;
END;
CREATE TRIGGER spawn_removed AFTER DELETE ON session_link WHEN old.kind='spawn'
BEGIN
  DELETE FROM spawn_card WHERE link=old.pk;
END;

-- The writer replaces a transcript suffix by deleting and inserting
-- lines. In-place changes rebind only the message and event keys.
CREATE TRIGGER call_added AFTER INSERT ON transcript_line
WHEN new.call_id IS NOT NULL AND new.class & 15 IN (4,5)
BEGIN
  UPDATE spawn_card SET position=new.position
  WHERE parent_id=(SELECT id FROM session WHERE pk=new.session_pk)
    AND call_id=new.call_id AND (position IS NULL OR position>new.position);
END;
CREATE TRIGGER call_removed AFTER DELETE ON transcript_line
WHEN old.call_id IS NOT NULL AND old.class & 15 IN (4,5)
BEGIN
  UPDATE spawn_card SET position=(SELECT position FROM spawn_place WHERE link=spawn_card.link)
  WHERE parent_id=(SELECT id FROM session WHERE pk=old.session_pk)
    AND call_id=old.call_id AND position=old.position;
END;
