-- An import can specialize bytes already seen in another context. Prefer
-- a recognized reading to an opaque file, then the last receiving receipt.
CREATE INDEX observation_reading ON observation(
  input, (json_extract(details_json, '$.import_format') = 'export-file'),
  commit_number DESC, id DESC
) WHERE kind = 'imported' AND json_valid(details_json)
    AND json_type(details_json, '$.import_format') = 'text';

CREATE VIEW input_reading AS
SELECT i.id, coalesce(json_extract(o.details_json, '$.import_format'), i.origin) AS format,
       o.id AS observation, o.path_bytes,
       json_extract(o.details_json, '$.import.not_expanded') AS not_expanded
FROM input i LEFT JOIN observation o ON o.id = (
  SELECT id FROM observation
  WHERE input = i.id AND kind = 'imported' AND json_valid(details_json)
    AND json_type(details_json, '$.import_format') = 'text'
  ORDER BY (json_extract(details_json, '$.import_format') = 'export-file'),
           commit_number DESC, id DESC
  LIMIT 1
);

-- Failed-chain reporting must not visit every successful import.
CREATE INDEX observation_not_expanded ON observation(input)
WHERE kind = 'imported' AND json_valid(details_json)
  AND json_extract(details_json, '$.import.not_expanded') IS NOT NULL;
