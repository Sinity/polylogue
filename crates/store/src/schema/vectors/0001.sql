-- archive/vectors.db: paid embedding vectors. Written only by the vector
-- writer. Attached elsewhere as schema `vectors` when a read needs it.
-- Same file rules as inputs.sql.

-- One key of this file: `archive_id`, `commit_number`.
CREATE TABLE meta (
  key           TEXT PRIMARY KEY,
  value         TEXT NOT NULL
) STRICT;

-- One vector: one text, one embedding key, one chunk of the text. Chunk n
-- of a text cut at chunk_chars covers the NFC characters from
-- n * chunk_chars up to (n + 1) * chunk_chars; a text no longer than
-- chunk_chars is chunk 0, whole. A vector is
-- found by exactly this key, so none is bought twice.
CREATE TABLE vector (
  id            INTEGER PRIMARY KEY AUTOINCREMENT, -- never reused; the highest id is a read's view of this file
  text_hash     BLOB NOT NULL,               -- BLAKE3 of the NFC text
  embedding_key TEXT NOT NULL,               -- provider/model/dimensions/input type/normalization
  chunk         INTEGER NOT NULL DEFAULT 0,
  chunk_chars   INTEGER NOT NULL CHECK (chunk_chars > 0), -- characters per chunk the text was cut at
  dims          INTEGER NOT NULL,
  vector        BLOB NOT NULL,               -- dims little-endian f32 values
  embedded_at   INTEGER NOT NULL,
  UNIQUE (text_hash, embedding_key, chunk_chars, chunk)
) STRICT;

-- One text the provider permanently refused for one embedding key.
CREATE TABLE vector_failure (
  text_hash     BLOB NOT NULL,
  embedding_key TEXT NOT NULL,
  error         TEXT NOT NULL,
  failed_at     INTEGER NOT NULL,
  PRIMARY KEY (text_hash, embedding_key)
) STRICT, WITHOUT ROWID;

-- One query text's vector for one embedding key, kept so it is paid for once.
CREATE TABLE query_vector (
  embedding_key TEXT NOT NULL,
  text_hash     BLOB NOT NULL,               -- BLAKE3 of the query text's NFC bytes
  vector        BLOB NOT NULL,
  embedded_at   INTEGER NOT NULL,
  PRIMARY KEY (embedding_key, text_hash)
) STRICT, WITHOUT ROWID;

-- One embedding key's revision: raised by the vector writer in every
-- transaction that inserts, updates or deletes a `vector` or `vector_failure`
-- row of that key (vectors.rs updates vectors in place, so `max(id)` would
-- miss a change). Replaces `embedding_revision` and its eight triggers.
CREATE TABLE key_revision (
  embedding_key TEXT PRIMARY KEY,
  revision      INTEGER NOT NULL
) STRICT, WITHOUT ROWID;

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
