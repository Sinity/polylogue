-- Effective recency of the current chain, derived from the archive facts.
CREATE TABLE replay_order (
  input         TEXT PRIMARY KEY REFERENCES input(id),
  format        TEXT NOT NULL,
  chain         INTEGER NOT NULL,
  observed_at   INTEGER
) STRICT, WITHOUT ROWID;
CREATE INDEX replay_order_by_origin
  ON replay_order(format, observed_at DESC, input, chain);
CREATE INDEX replay_order_import_observations
  ON observation(input) WHERE class = 'imported';
