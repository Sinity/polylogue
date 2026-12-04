-- One chain's parse of a message: where and in which order the chain states
-- it, and its content as a piece of a content group.
CREATE TABLE message_parse (
  input_pk          INTEGER NOT NULL,
  chain             INTEGER NOT NULL,
  message_id        TEXT NOT NULL,
  session_id        TEXT NOT NULL,
  source_start      INTEGER NOT NULL,
  source_length     INTEGER NOT NULL CHECK (source_length >= 0),
  position          INTEGER NOT NULL,
  record_position   INTEGER NOT NULL,
  order_time        INTEGER,
  at                INTEGER,
  route             TEXT NOT NULL,
  finish_state      TEXT NOT NULL,           -- complete | in_progress | ... (model Completion)
  id_kind           TEXT NOT NULL,
  hash              BLOB NOT NULL,
  layout            BLOB NOT NULL,
  response_key      TEXT,
  content_name      TEXT,
  content_group     INTEGER NOT NULL,
  content_start     INTEGER NOT NULL,
  content_length    INTEGER NOT NULL,
  opened            INTEGER NOT NULL,
  closed            INTEGER,
  PRIMARY KEY (input_pk, chain, message_id, opened)
) STRICT;
CREATE INDEX message_parse_id ON message_parse(message_id);
CREATE INDEX message_parse_session ON message_parse(session_id);
CREATE INDEX message_parse_position ON message_parse(input_pk, chain, session_id, position, record_position);
CREATE INDEX message_parse_start ON message_parse(input_pk, chain, source_start);
CREATE INDEX message_parse_response ON message_parse(input_pk, chain, response_key) WHERE response_key IS NOT NULL;
CREATE INDEX message_parse_content ON message_parse(input_pk, chain, content_name, source_start) WHERE content_name IS NOT NULL;
CREATE INDEX message_parse_group ON message_parse(content_group);

-- Repair unpublished generations after an interrupted commit.
CREATE INDEX message_parse_opened ON message_parse(opened);
CREATE INDEX message_parse_closed ON message_parse(closed) WHERE closed IS NOT NULL;
