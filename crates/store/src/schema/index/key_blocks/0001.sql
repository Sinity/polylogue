-- Complete runs of unmerged keys in row order. Each pair is the row number
-- and its lookup key, both signed 64-bit little-endian. The merge drops
-- covered blocks in the transaction advancing row_key_state.through.
CREATE TABLE row_key_block (
  kind              TEXT NOT NULL,
  through           INTEGER NOT NULL,
  pairs             BLOB NOT NULL CHECK (length(pairs) > 0 AND length(pairs) % 16 = 0),
  after_row         INTEGER NOT NULL,        -- previous block end or merge position
  PRIMARY KEY (kind, through)
) STRICT, WITHOUT ROWID;
