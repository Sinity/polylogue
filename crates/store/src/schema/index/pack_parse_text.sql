ALTER TABLE message_parse ADD COLUMN text_keys TEXT NOT NULL DEFAULT '{}';
ALTER TABLE document_parse ADD COLUMN text_keys TEXT NOT NULL DEFAULT '{}';
ALTER TABLE text ADD COLUMN parse_holds INTEGER NOT NULL DEFAULT 0 CHECK (parse_holds >= 0);

-- The grouping follows parse_text's primary key, so it does not need a sort
-- across the whole table. The document column is constrained to zero or one.
WITH packed AS (
  SELECT input_pk, chain, item, json_group_object(position, text_id ORDER BY position) AS keys
  FROM parse_text WHERE NOT document GROUP BY input_pk, chain, document, item
)
UPDATE message_parse AS p SET text_keys=packed.keys FROM packed
WHERE p.input_pk=packed.input_pk AND p.chain=packed.chain AND p.message_id=packed.item;

WITH packed AS (
  SELECT input_pk, chain, item, json_group_object(position, text_id ORDER BY position) AS keys
  FROM parse_text WHERE document GROUP BY input_pk, chain, document, item
)
UPDATE document_parse AS p SET text_keys=packed.keys FROM packed
WHERE p.input_pk=packed.input_pk AND p.chain=packed.chain AND p.document_id=packed.item;

WITH holds AS (
  SELECT text_id, count(*) AS n FROM (
    SELECT DISTINCT text_id, input_pk, chain, document, item FROM parse_text ORDER BY text_id
  ) GROUP BY text_id
)
UPDATE text SET parse_holds=holds.n FROM holds WHERE text.id=holds.text_id;

DROP TABLE parse_text;
