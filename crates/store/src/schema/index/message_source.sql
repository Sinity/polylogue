ALTER TABLE message ADD COLUMN source_message_id TEXT;

-- Only messages in a shown session's two ID namespaces can have been
-- renamed from a copy (writer/identity.rs). Seek those ranges by message_id.
-- The range ends replace the last byte of each prefix with its successor.
WITH names AS (
  SELECT DISTINCT session_id AS id, instr(session_id, ':') AS separator
  FROM session_alias WHERE alias<>session_id
), scoped AS (
  SELECT substr(id, 1, separator) || length(CAST(substr(id, separator+1) AS BLOB))
      || ':' || substr(id, separator+1) AS id
  FROM names
), ranges(lo, hi) AS (
  SELECT id || '~', id || char(127) FROM names
  UNION ALL
  SELECT id || '#', id || '$' FROM scoped
)
UPDATE message AS m SET source_message_id = (
  SELECT p.message_id FROM message_parse p
  WHERE p.input_pk=m.input_pk AND p.chain=m.source_chain
    AND p.source_start=m.source_start AND p.hash=m.version_hash
  LIMIT 1
)
WHERE m.pk IN (
  SELECT candidate.pk FROM ranges CROSS JOIN message candidate
  WHERE candidate.id >= ranges.lo AND candidate.id < ranges.hi
)
AND m.source_chain IS NOT NULL AND m.source_start IS NOT NULL AND m.version_hash IS NOT NULL
AND NOT EXISTS (
  SELECT 1 FROM message_parse p
  WHERE p.input_pk=m.input_pk AND p.chain=m.source_chain AND p.message_id=m.id
    AND p.source_start=m.source_start AND p.hash=m.version_hash
);

ALTER TABLE message DROP COLUMN source_start;
ALTER TABLE message DROP COLUMN source_length;
