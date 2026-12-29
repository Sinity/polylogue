-- This trigger reads side_file and therefore belongs with it.
CREATE TRIGGER output_file_named AFTER INSERT ON block
WHEN NEW.kind = 'tool_result' AND NEW.file_name IS NOT NULL BEGIN
  INSERT INTO output_file(block_pk, session_pk, text_id, file, state)
    VALUES (NEW.pk, NEW.session_pk, NEW.text_id, NEW.file_name,
      iif(EXISTS(SELECT 1 FROM side_file WHERE file = NEW.file_name AND revision IS NOT NULL),
        'waiting', 'absent'));
END;
