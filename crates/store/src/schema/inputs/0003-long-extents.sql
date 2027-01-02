CREATE INDEX IF NOT EXISTS extent_long_end ON extent(input, chain, chain_offset + length)
WHERE length > 262144;
