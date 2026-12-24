-- index/index.db, group `parse`, after parse.sql: how each chain's records
-- differ from what their parser declares (docs/archive.md, format drift).
-- Written with the parse rows of the same records.

-- The values of one JSON type at one path of one kind of record that the
-- parser's declaration does not expect or that nothing reads, in one chain.
CREATE TABLE unexpected_field (
  input_pk          INTEGER NOT NULL REFERENCES input_key(pk),
  chain             INTEGER NOT NULL,
  record_kind       TEXT NOT NULL,
  source_table      TEXT NOT NULL,           -- a row dump's table; else empty
  path              TEXT NOT NULL,
  json_type         TEXT NOT NULL,
  count             INTEGER NOT NULL,
  unused            INTEGER NOT NULL,        -- leaves nothing reads or keeps
  unknown_kinds     INTEGER NOT NULL,        -- values naming a kind not listed
  unknown_table     INTEGER NOT NULL CHECK (unknown_table IN (0, 1)),
  expected          TEXT NOT NULL CHECK (json_valid(expected)),
  dynamic_map       INTEGER NOT NULL CHECK (dynamic_map IN (0, 1)),
  known_kinds       TEXT NOT NULL CHECK (json_valid(known_kinds)),
  last_end          INTEGER NOT NULL,        -- where the last record that held one ends in the chain
  PRIMARY KEY (input_pk, chain, record_kind, source_table, path, json_type)
) STRICT, WITHOUT ROWID;

-- One declaration of a kind of record, named by its content: its paths with
-- the types each expects, as JSON.
CREATE TABLE field_declaration (
  hash              BLOB PRIMARY KEY CHECK (length(hash) = 16),
  fields            TEXT NOT NULL CHECK (json_valid(fields))
) STRICT, WITHOUT ROWID;

-- Which fields of one declaration a chain's records of one kind held: bit n
-- is the declaration's field n, from the lowest bit of the first byte. The
-- declaration is the one the bits were made with, whatever the parser
-- declares since.
CREATE TABLE held_field (
  input_pk          INTEGER NOT NULL REFERENCES input_key(pk),
  chain             INTEGER NOT NULL,
  record_kind       TEXT NOT NULL,
  source_table      TEXT NOT NULL,
  declaration       BLOB NOT NULL REFERENCES field_declaration(hash),
  held              BLOB NOT NULL,
  PRIMARY KEY (input_pk, chain, record_kind, source_table, declaration)
) STRICT, WITHOUT ROWID;
