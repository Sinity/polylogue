-- Who sent a paid request, and its place among that archive's: an archive can
-- hold the calls of another, which a pack brought. 0001 held only its own.
CREATE TEMP TABLE was_call AS SELECT * FROM provider_call;
DROP TABLE provider_call;

-- One request sent to a paid embedding provider and what it cost. The tokens
-- a model has been sent and a month's spending are sums over these rows.
CREATE TABLE provider_call (
  id            INTEGER PRIMARY KEY AUTOINCREMENT,
  recorder      TEXT NOT NULL,               -- the ID of the archive that sent it
  sequence      INTEGER NOT NULL,            -- 1, 2, ... in its recorder
  sent_at       INTEGER NOT NULL,
  provider      TEXT NOT NULL,
  model         TEXT NOT NULL,
  input_type    TEXT NOT NULL,
  inputs        INTEGER NOT NULL,
  tokens        INTEGER NOT NULL,
  reported      INTEGER NOT NULL,            -- 0: the answer was lost, and tokens is the request's upper bound
  free_tokens   INTEGER NOT NULL,            -- of tokens, inside the model's free allowance
  cost_nusd     INTEGER NOT NULL,            -- the rest, at the model's price when it was sent
  UNIQUE (recorder, sequence)
) STRICT;
INSERT INTO provider_call(id, recorder, sequence, sent_at, provider, model, input_type, inputs,
  tokens, reported, free_tokens, cost_nusd)
SELECT id, (SELECT value FROM meta WHERE key = 'archive_id'), row_number() OVER (ORDER BY id),
  sent_at, provider, model, input_type, inputs, tokens, reported, free_tokens, cost_nusd
FROM temp.was_call;
DROP TABLE temp.was_call;
