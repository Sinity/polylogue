-- The path each input these commits observed was last recorded at.
SELECT i.id, i.origin,
    (SELECT o.path_bytes FROM inputs.observation o INDEXED BY observation_input
     WHERE o.input = i.id ORDER BY o.id DESC LIMIT 1)
FROM (
    SELECT DISTINCT input
    FROM inputs.observation INDEXED BY observation_commit_number
    WHERE commit_number > ?1 AND commit_number <= ?2
) seen
CROSS JOIN inputs.input i ON i.id = seen.input
WHERE i.origin IN (SELECT value FROM json_each(?3))
