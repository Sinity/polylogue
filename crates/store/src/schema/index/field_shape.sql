-- index/index.db, group `field_shape`: what each chain's parse saw of its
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
-- occurrences where it was first and last seen.
CREATE TABLE field_shape (
  input_pk          INTEGER NOT NULL,
  chain             INTEGER NOT NULL,
  parser_version    TEXT NOT NULL,
  record_kind       TEXT NOT NULL,
  path              TEXT NOT NULL,
  table_key         TEXT NOT NULL CHECK (json_valid(table_key)),
  unknown_kinds     INTEGER NOT NULL CHECK (unknown_kinds >= 0),
  unknown_tables    INTEGER NOT NULL CHECK (unknown_tables >= 0),
  unused            INTEGER NOT NULL CHECK (unused >= 0),
  first_position    INTEGER NOT NULL,
  last_position     INTEGER NOT NULL,
  PRIMARY KEY (input_pk, chain, parser_version, record_kind, path, table_key),
  FOREIGN KEY (input_pk, chain, parser_version, first_position)
    REFERENCES field_shape_occurrence(input_pk, chain, parser_version, position),
  FOREIGN KEY (input_pk, chain, parser_version, last_position)
    REFERENCES field_shape_occurrence(input_pk, chain, parser_version, position)
) STRICT, WITHOUT ROWID;

-- How often one path held one JSON type in a chain's parse.
CREATE TABLE field_shape_type (
  input_pk          INTEGER NOT NULL,
  chain             INTEGER NOT NULL,
  parser_version    TEXT NOT NULL,
  record_kind       TEXT NOT NULL,
  path              TEXT NOT NULL,
  table_key         TEXT NOT NULL,
  json_type         TEXT NOT NULL,
  count             INTEGER NOT NULL CHECK (count >= 0),
  first_position    INTEGER NOT NULL,
  last_position     INTEGER NOT NULL,
  PRIMARY KEY (input_pk, chain, parser_version, record_kind, path, table_key, json_type),
  FOREIGN KEY (input_pk, chain, parser_version, record_kind, path, table_key)
    REFERENCES field_shape(input_pk, chain, parser_version, record_kind, path, table_key),
  FOREIGN KEY (input_pk, chain, parser_version, first_position)
    REFERENCES field_shape_occurrence(input_pk, chain, parser_version, position),
  FOREIGN KEY (input_pk, chain, parser_version, last_position)
    REFERENCES field_shape_occurrence(input_pk, chain, parser_version, position)
) STRICT, WITHOUT ROWID;
