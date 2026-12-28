-- The path each input these commits observed or gave a revision was last
-- recorded at. An append found at the recorded path is a revision alone.
SELECT i.id, i.origin,
    (SELECT o.path_bytes FROM inputs.observation o INDEXED BY observation_input
     WHERE o.input = i.id ORDER BY o.id DESC LIMIT 1)
FROM (
    SELECT input
    FROM inputs.observation INDEXED BY observation_commit_number
    WHERE commit_number > ?1 AND commit_number <= ?2
    UNION
    SELECT input
    FROM inputs.revision INDEXED BY revision_commit_number
    WHERE commit_number > ?1 AND commit_number <= ?2
) seen
CROSS JOIN inputs.input i ON i.id = seen.input
WHERE i.origin IN (SELECT value FROM json_each(?3))
  AND EXISTS (SELECT 1 FROM inputs.observation o WHERE o.input = i.id)
