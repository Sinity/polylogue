SELECT latest.input, i.origin, o.path_bytes
FROM (
    SELECT input, max(id) AS id
    FROM inputs.observation INDEXED BY observation_commit_number
    WHERE commit_number > ?1 AND commit_number <= ?2
    GROUP BY input
) latest
CROSS JOIN inputs.input i ON i.id = latest.input
CROSS JOIN inputs.observation o ON o.id = latest.id
WHERE i.origin IN (SELECT value FROM json_each(?4))
  AND (?2 = ?3 OR (
      SELECT 1 FROM inputs.observation n INDEXED BY observation_input
      WHERE n.input = i.id AND n.id >= printf('%016x', ?2 + 1)
        AND n.id < printf('%016x', ?3 + 1)
      -- Look among recent observations first. Only the ID bound decides
      -- eligibility, even if the clock moved backwards.
      ORDER BY n.seen_at DESC LIMIT 1
  ) IS NULL)
