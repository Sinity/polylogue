WHERE e.input = ?1 AND e.chain = ?2 AND e.chain_offset < ?3
  AND e.chain_offset + e.length > ?4
  -- A shorter extent starting at or before start - 256 KiB cannot
  -- overlap. Lower the seek to include even a damaged earlier extent
  -- that reaches past that boundary. Keep the exact overlap test above.
  AND e.chain_offset >= CASE WHEN ?4 > 262144 AND EXISTS (
      SELECT 1 FROM inputs.sqlite_schema WHERE name = 'extent_long_end' AND type = 'index'
  ) THEN coalesce((
      SELECT min(+a.chain_offset) FROM inputs.extent a
      WHERE a.input = ?1 AND a.chain = ?2 AND a.length > 262144
        AND a.chain_offset + a.length > ?4
        -- Unary + keeps SQLite from walking the primary key from zero
        -- for the minimum. Seek by end in the sparse index instead.
        AND +a.chain_offset <= ?4 - 262144
  ), ?4 - 262144 + 1) ELSE -9223372036854775808 END
ORDER BY e.chain_offset
