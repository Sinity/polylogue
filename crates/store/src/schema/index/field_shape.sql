-- index/index.db, group `parse`, after parse.sql: what each chain's parse saw of its
-- records' fields (format drift). Written with the parse rows it describes;
-- recomputed by re-parsing (it has no other source). Was `wire_*`.

-- One chain's field-shape record under one parser version.
CREATE TABLE field_shape_parse (
  input_pk          INTEGER NOT NULL REFERENCES input_key(pk),
  chain             INTEGER NOT NULL,
  parser_version    TEXT NOT NULL,
  origin            TEXT NOT NULL,
  active            INTEGER NOT NULL CHECK (active IN (0, 1)),
  state             TEXT NOT NULL CHECK (json_valid(state)),
  -- Every path of every record kind the parse saw, packed in one JSON array
  -- (wire_shapes.rs `PackedShape`): one row per chain and parser version,
  -- written once per parse step, instead of a row per path and per type.
  -- Read through the views `field_shape` and `field_shape_type` below.
  shapes            TEXT NOT NULL DEFAULT '[]' CHECK (json_valid(shapes)),
  PRIMARY KEY (input_pk, chain, parser_version)
) STRICT, WITHOUT ROWID;
CREATE UNIQUE INDEX field_shape_parse_current ON field_shape_parse(input_pk, chain) WHERE active = 1;

-- One occurrence (where and when a shape was seen) that shapes cite by position.
CREATE TABLE field_shape_occurrence (
  input_pk          INTEGER NOT NULL,
  chain             INTEGER NOT NULL,
  parser_version    TEXT NOT NULL,
  position          INTEGER NOT NULL CHECK (position > 0),
  occurrence        TEXT NOT NULL CHECK (json_valid(occurrence)),
  PRIMARY KEY (input_pk, chain, parser_version, position),
  FOREIGN KEY (input_pk, chain, parser_version)
    REFERENCES field_shape_parse(input_pk, chain, parser_version)
) STRICT, WITHOUT ROWID;
-- An export can add thousands of distinct occurrences to one chain.
CREATE INDEX field_shape_occurrence_lookup
  ON field_shape_occurrence(input_pk, chain, parser_version, occurrence);

-- One path a parser version declares for one record kind of an origin.
CREATE TABLE field_shape_declaration (
  origin            TEXT NOT NULL,
  parser_version    TEXT NOT NULL,
  record_kind       TEXT NOT NULL,
  path              TEXT NOT NULL,
  table_key         TEXT NOT NULL CHECK (json_valid(table_key)),
  expected          TEXT NOT NULL CHECK (json_valid(expected)),
  dynamic_map       INTEGER NOT NULL CHECK (dynamic_map IN (0, 1)),
  known_kinds       TEXT NOT NULL CHECK (json_valid(known_kinds)),
  PRIMARY KEY (origin, parser_version, record_kind, path, table_key)
) STRICT, WITHOUT ROWID;

-- One path of one record kind in a chain's parse, with its counts and the
-- occurrences (positions in field_shape_occurrence) where it was first and
-- last seen.
CREATE VIEW field_shape AS
SELECT r.input_pk, r.chain, r.parser_version,
       s.value ->> '$.k' AS record_kind, s.value ->> '$.p' AS path, s.value ->> '$.t' AS table_key,
       s.value ->> '$.uk' AS unknown_kinds, s.value ->> '$.ut' AS unknown_tables,
       s.value ->> '$.u' AS unused,
       s.value ->> '$.f' AS first_position, s.value ->> '$.l' AS last_position
FROM field_shape_parse r, json_each(r.shapes) s;

-- How often one path held one JSON type in a chain's parse.
CREATE VIEW field_shape_type AS
SELECT r.input_pk, r.chain, r.parser_version,
       s.value ->> '$.k' AS record_kind, s.value ->> '$.p' AS path, s.value ->> '$.t' AS table_key,
       t.key AS json_type, t.value ->> '$[0]' AS count,
       t.value ->> '$[1]' AS first_position, t.value ->> '$[2]' AS last_position
FROM field_shape_parse r, json_each(r.shapes) s, json_each(s.value, '$.ty') t;
