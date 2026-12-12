-- Import membership is immutable evidence. Choose a recognized format
-- before an opaque file, breaking ties by newest receiving observation.
-- The path and any refusal always come from that same occurrence.
CREATE INDEX observation_reading ON observation(
  input, (json_extract(details_json, '$.import_format') = 'export-file'),
  commit_number DESC, id DESC, json_extract(details_json, '$.import_format'),
  json_extract(details_json, '$.import.not_expanded')
) WHERE kind = 'imported' AND json_valid(details_json)
    AND json_type(details_json, '$.import_format') = 'text';

CREATE VIEW import_reading AS
SELECT o.input, o.id, json_extract(o.details_json, '$.import_format') AS format,
       json_extract(o.details_json, '$.import.not_expanded') AS not_expanded
FROM observation o INDEXED BY observation_reading
WHERE o.kind = 'imported' AND json_valid(o.details_json)
  AND json_type(o.details_json, '$.import_format') = 'text'
  AND o.id = (
    SELECT id FROM observation
    WHERE input = o.input AND kind = 'imported' AND json_valid(details_json)
      AND json_type(details_json, '$.import_format') = 'text'
    ORDER BY (json_extract(details_json, '$.import_format') = 'export-file'),
      commit_number DESC, id DESC
    LIMIT 1
  );
