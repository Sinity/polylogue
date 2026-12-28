-- inputs/0002 numbered every chain again. A note's source named chain N as the
-- input's Nth revision, which is still its Nth: inputs.db takes its steps
-- first, attached here as `inputs`, and no capture comes between. A source
-- whose input is not here keeps its number; a chain missing from an input
-- that is here is NULL, which stops the step.
CREATE TEMP TABLE was_source AS SELECT * FROM annotation_source;
DELETE FROM annotation_source;
INSERT INTO annotation_source(annotation, input, chain, machine, actor, imported_at, commit_number)
SELECT s.annotation, s.input,
  CASE WHEN EXISTS (SELECT 1 FROM inputs.revision v WHERE v.input = s.input)
    THEN n.number ELSE s.chain END,
  s.machine, s.actor, s.imported_at, s.commit_number
FROM temp.was_source s LEFT JOIN (
  SELECT input, number, row_number() OVER (PARTITION BY input ORDER BY number) AS place
  FROM inputs.revision WHERE input IN (SELECT input FROM temp.was_source)
) n ON n.input = s.input AND n.place = s.chain;
DROP TABLE temp.was_source;
