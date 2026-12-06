ALTER TABLE message ADD COLUMN source_message_id TEXT;

-- Most messages already have the parse's name. Only look up the old byte
-- location to find the name of a selected parse stated under a different ID.
UPDATE message AS m SET source_message_id = (
  SELECT p.message_id FROM message_parse p
  WHERE p.input_pk=m.input_pk AND p.chain=m.source_chain
    AND p.source_start=m.source_start AND p.hash=m.version_hash
  LIMIT 1
)
WHERE m.source_chain IS NOT NULL AND m.source_start IS NOT NULL AND m.version_hash IS NOT NULL
AND NOT EXISTS (
  SELECT 1 FROM message_parse p
  WHERE p.input_pk=m.input_pk AND p.chain=m.source_chain AND p.message_id=m.id
    AND p.source_start=m.source_start AND p.hash=m.version_hash
);

ALTER TABLE message DROP COLUMN source_start;
ALTER TABLE message DROP COLUMN source_length;
