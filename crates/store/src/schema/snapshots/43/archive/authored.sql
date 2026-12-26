-- archive/authored.db: authored requests and their effects. Written only by
-- the authored writer, one transaction per request (or per restored record),
-- so a request and every row it causes commit together. Attached elsewhere as
-- schema `authored`. Same file rules as inputs.sql.
-- `commit_number` is this file's own counter (meta `commit_number`).
-- References into other files (`input`, `chain`, a query hash, a run ID, a
-- session or message ID) are plain values without foreign keys.

-- One key of this file: `archive_id` (equal to inputs.db's), `commit_number`.
CREATE TABLE meta (
  key           TEXT PRIMARY KEY,
  value         TEXT NOT NULL
) STRICT;

-- One authored request, with its outcome and effect, each as zstd JSON.
CREATE TABLE request (
  id            TEXT PRIMARY KEY,            -- UUIDv7 chosen by the client, once per user action
  content_hash  BLOB NOT NULL,               -- BLAKE3 of the request's canonical JSON without the ID
  created_at    INTEGER NOT NULL,
  request       BLOB NOT NULL,
  outcome       BLOB,                        -- set by the transaction that applies the request
  effect        BLOB,                        -- set with the outcome
  commit_number INTEGER NOT NULL
) STRICT, WITHOUT ROWID;
CREATE INDEX request_commit_number ON request(commit_number, id);

-- One annotation revision: a note, tag, setting, saved query name, answer
-- to a field or any other annotation kind.
CREATE TABLE annotation (
  id            TEXT PRIMARY KEY,            -- the request ID, or '<request>.<n>' for the n-th write of one request
  root          TEXT NOT NULL,               -- the family's first revision; equals id for a first revision
  kind          TEXT NOT NULL,
  key           TEXT,
  value         TEXT,                        -- text, or canonical JSON checked against the kind's shape
  author        TEXT NOT NULL,
  via           TEXT NOT NULL,
  machine       TEXT NOT NULL,
  created_at    INTEGER,                     -- authored Unix ms; NULL unknown
  valid_until   INTEGER,
  commit_number INTEGER NOT NULL
) STRICT;
CREATE INDEX annotation_kind_key ON annotation(kind, key);
CREATE INDEX annotation_root ON annotation(root);
CREATE INDEX annotation_commit_number ON annotation(commit_number, id);

-- One reference an annotation revision makes, in one role (target, evidence,
-- scope, origin, revises, withdraws, ...).
CREATE TABLE annotation_link (
  annotation    TEXT NOT NULL REFERENCES annotation(id),
  role          TEXT NOT NULL,
  ref           TEXT NOT NULL,               -- the stored reference form
  seen_hash     BLOB,                        -- BLAKE3 of the target text when written
  quote         TEXT,                        -- span links: exact text with up to 32 characters around it, JSON
  PRIMARY KEY (annotation, role, ref)
) STRICT, WITHOUT ROWID;
CREATE INDEX annotation_link_ref ON annotation_link(ref, role, annotation);

-- One annotation revision's place in its family: `current`, `superseded`
-- (a later revision that is not withdrawn revises it) or `withdrawn`.
-- Derived from the `revises` and `withdraws` links by the shared authored
-- crate's rule, recomputed for the affected roots in the transaction that
-- writes the links. Kept here because the rule is Rust code and about 40
-- read statements join it.
CREATE TABLE annotation_current (
  id            TEXT PRIMARY KEY,
  root          TEXT NOT NULL,
  state         TEXT NOT NULL                -- current | superseded | withdrawn
) STRICT, WITHOUT ROWID;
CREATE INDEX annotation_current_root ON annotation_current(root, state, id);

-- One unique key an annotation revision holds, by the key's digest. Derived
-- from the revision's content in the writing transaction; the write path
-- finds the current holders of a key here.
CREATE TABLE annotation_key (
  key_hash      BLOB NOT NULL,
  id            TEXT NOT NULL REFERENCES annotation(id),
  PRIMARY KEY (key_hash, id)
) STRICT, WITHOUT ROWID;
CREATE INDEX annotation_key_id ON annotation_key(id);

-- One input chain that carried an imported annotation, and who imported it.
CREATE TABLE annotation_source (
  annotation    TEXT NOT NULL REFERENCES annotation(id),
  input         TEXT NOT NULL,               -- inputs.db input.id
  chain         INTEGER NOT NULL,
  machine       TEXT NOT NULL,
  actor         TEXT NOT NULL,
  imported_at   INTEGER NOT NULL,
  commit_number INTEGER NOT NULL,
  PRIMARY KEY (annotation, input, chain, machine, actor)
) STRICT, WITHOUT ROWID;

-- One alternate revision of a text (a translation, a rewrite).
CREATE TABLE alternate (
  id            TEXT PRIMARY KEY,
  root          TEXT NOT NULL,
  base          TEXT,
  source        TEXT NOT NULL,
  source_hash   BLOB NOT NULL,
  kind          TEXT NOT NULL,
  from_lang     TEXT,
  to_lang       TEXT,
  author        TEXT NOT NULL,
  via           TEXT NOT NULL,
  method        TEXT,
  machine       TEXT NOT NULL,
  created_at    INTEGER NOT NULL,
  commit_number INTEGER NOT NULL
) STRICT;
CREATE INDEX alternate_root ON alternate(root);
CREATE INDEX alternate_source ON alternate(source, kind, to_lang);
CREATE INDEX alternate_commit_number ON alternate(commit_number);

-- One part of an alternate: the text that stands for one part of its source.
CREATE TABLE alternate_part (
  alternate     TEXT NOT NULL REFERENCES alternate(id),
  position      INTEGER NOT NULL,
  source        TEXT NOT NULL,
  source_hash   BLOB NOT NULL,
  relation      TEXT NOT NULL,
  body          BLOB NOT NULL,
  PRIMARY KEY (alternate, position)
) STRICT, WITHOUT ROWID;
CREATE INDEX alternate_part_source ON alternate_part(alternate, source, position);

-- One query result kept as it was, cited as result:<id>: what its rows are
-- and how they read. Its rows are in saved_result_row. The reply text the
-- result was saved from stays in the Save request (`request.request`).
CREATE TABLE saved_result (
  id                 TEXT PRIMARY KEY,       -- UUIDv7, the Save request's ID
  name               TEXT,
  query              TEXT NOT NULL,
  ran_at             INTEGER NOT NULL,
  read_position      TEXT NOT NULL,          -- INDEX_INSTANCE:INDEX:INPUTS:AUTHORED:QUERIES
  unit               TEXT NOT NULL,
  shape              TEXT,                   -- rows | groups | summary | matches; NULL: rows
  columns_json       TEXT NOT NULL,          -- the columns of its rows, JSON
  match_columns_json TEXT NOT NULL,          -- the columns of its match rows, JSON ('[]' for none)
  output_json        TEXT NOT NULL,          -- the reply's output metadata, JSON
  row_identity       INTEGER NOT NULL,       -- 1: each row carries its unit row's identity
  coverage_json      TEXT NOT NULL,          -- what the reply said it was missing, JSON ('[]' when complete)
  row_count          INTEGER NOT NULL,       -- rows, not match rows
  commit_number      INTEGER NOT NULL
) STRICT;
CREATE INDEX saved_result_name ON saved_result(name, ran_at, id) WHERE name IS NOT NULL;

-- One row of a saved result, or one of its match rows, by its place in the
-- reply. A page of a saved result reads its rows by ordinal.
CREATE TABLE saved_result_row (
  result        TEXT NOT NULL REFERENCES saved_result(id),
  part          TEXT NOT NULL,               -- rows | matches
  ordinal       INTEGER NOT NULL,            -- 0, 1, ... in the reply's order
  identity_json TEXT,                        -- the unit row's identity tuple, JSON; NULL without row identity
  values_json   TEXT NOT NULL,               -- the row's values by column name, JSON
  PRIMARY KEY (result, part, ordinal)
) STRICT, WITHOUT ROWID;

-- One text prepared for a model's context, with its exact bytes.
CREATE TABLE delivery (
  id                TEXT PRIMARY KEY,        -- UUIDv7; also in the injected reference line
  recipient_kind    TEXT NOT NULL,           -- session | operator
  recipient_id      TEXT,
  sender            TEXT NOT NULL,
  event             TEXT NOT NULL,
  cwd               TEXT,
  at                INTEGER NOT NULL,        -- prepared at
  content_hash      BLOB NOT NULL,
  bytes             INTEGER NOT NULL,
  body              BLOB NOT NULL,           -- zstd
  refs_json         TEXT NOT NULL,
  left_out_json     TEXT NOT NULL DEFAULT '[]',
  notice            BLOB,                    -- the notice evaluation that sent it, when a notice did
  read_position     TEXT,                    -- INDEX_INSTANCE:INDEX:INPUTS:AUTHORED:QUERIES its content was read at
  commit_number     INTEGER NOT NULL
) STRICT;
CREATE INDEX delivery_recipient ON delivery(recipient_id, at);
CREATE INDEX delivery_sender ON delivery(sender, at);
CREATE INDEX delivery_content ON delivery(content_hash);
CREATE INDEX delivery_commit_number ON delivery(commit_number);

-- One thing that happened to a delivery: delivered, failed, not_sent, used.
-- A delivery's events are in (at, request) order, both carried in the
-- request that recorded the event.
CREATE TABLE delivery_event (
  delivery      TEXT NOT NULL REFERENCES delivery(id),
  outcome       TEXT NOT NULL,
  at            INTEGER NOT NULL,
  detail        TEXT,
  request       TEXT NOT NULL,               -- the authored request that recorded it
  commit_number INTEGER NOT NULL,
  PRIMARY KEY (delivery, request)
) STRICT, WITHOUT ROWID;
CREATE INDEX delivery_event_commit_number ON delivery_event(commit_number);
CREATE INDEX delivery_event_order ON delivery_event(delivery, at, request);

-- One notice evaluator's saved state.
CREATE TABLE notice_state (
  evaluator     TEXT PRIMARY KEY,
  body          BLOB NOT NULL,
  commit_number INTEGER NOT NULL
) STRICT, WITHOUT ROWID;

-- One event a notice evaluator recorded against a delivery: the
-- `request_position`-th event of request `request`. A delivery's events are
-- in (at, request, request_position) order, all three carried in the
-- request, so the order does not depend on which request arrived first.
CREATE TABLE notice_event (
  request           TEXT NOT NULL,
  request_position  INTEGER NOT NULL,
  delivery          TEXT NOT NULL REFERENCES delivery(id),
  at                INTEGER NOT NULL,
  body              BLOB NOT NULL,
  commit_number     INTEGER NOT NULL,
  PRIMARY KEY (request, request_position)
) STRICT, WITHOUT ROWID;
CREATE INDEX notice_event_delivery ON notice_event(delivery, at, request, request_position);
CREATE INDEX notice_event_commit_number ON notice_event(commit_number);

-- One chat turn the operator asked the browser extension to draft or submit.
CREATE TABLE chat_action (
  id                TEXT PRIMARY KEY,
  request_key       TEXT NOT NULL UNIQUE,
  request_hash      BLOB NOT NULL,
  request_json      TEXT NOT NULL,
  stage_only        INTEGER NOT NULL,
  needs_approval    INTEGER NOT NULL,
  created_at        INTEGER NOT NULL,
  execution         TEXT NOT NULL DEFAULT 'live',
  commit_number     INTEGER NOT NULL
) STRICT;
CREATE INDEX chat_action_commit_number ON chat_action(commit_number);

-- One file attached to a chat action, as a blob in inputs.db.
CREATE TABLE chat_action_attachment (
  action            TEXT NOT NULL REFERENCES chat_action(id),
  id                TEXT NOT NULL,
  blob              BLOB NOT NULL,           -- inputs.db blob.hash
  name              TEXT NOT NULL,
  media_type        TEXT NOT NULL,
  size              INTEGER NOT NULL,
  PRIMARY KEY (action, id)
) STRICT, WITHOUT ROWID;
CREATE INDEX chat_action_attachment_blob ON chat_action_attachment(blob);

-- One thing that happened to a chat action, written by request `request`.
-- An action's events are in (at, request) order, both carried in the
-- request, so the order does not depend on which request arrived first.
CREATE TABLE chat_action_event (
  action            TEXT NOT NULL REFERENCES chat_action(id),
  at                INTEGER NOT NULL,
  kind              TEXT NOT NULL,
  phase             TEXT NOT NULL,
  detail            TEXT,
  by                TEXT,
  receipt_json      TEXT,
  request           TEXT NOT NULL,
  commit_number     INTEGER NOT NULL,
  PRIMARY KEY (action, request)
) STRICT, WITHOUT ROWID;
CREATE INDEX chat_action_event_commit_number ON chat_action_event(commit_number);
CREATE INDEX chat_action_event_order ON chat_action_event(action, at, request);

-- One request to the browser extension to capture a web chat's older history.
CREATE TABLE import_job (
  id                TEXT PRIMARY KEY,
  provider          TEXT NOT NULL,
  since             INTEGER,
  created_at        INTEGER NOT NULL,
  execution         TEXT NOT NULL DEFAULT 'live',
  commit_number     INTEGER NOT NULL
) STRICT;
CREATE INDEX import_job_commit_number ON import_job(commit_number);

-- One thing that happened to an import job, with running totals, written by
-- request `request`. A job's events are in (at, request) order, both carried
-- in the request.
CREATE TABLE import_job_event (
  job               TEXT NOT NULL REFERENCES import_job(id),
  at                INTEGER NOT NULL,
  kind              TEXT NOT NULL,
  by                TEXT,
  provider_position TEXT,
  listed            INTEGER NOT NULL,
  captured          INTEGER NOT NULL,
  unchanged         INTEGER NOT NULL,
  failed            INTEGER NOT NULL,
  detail            TEXT,
  request           TEXT NOT NULL,
  commit_number     INTEGER NOT NULL,
  PRIMARY KEY (job, request)
) STRICT, WITHOUT ROWID;
CREATE INDEX import_job_event_commit_number ON import_job_event(commit_number);
CREATE INDEX import_job_event_order ON import_job_event(job, at, request);

ALTER TABLE delivery ADD COLUMN execution TEXT;
UPDATE delivery SET execution = 'live';
ALTER TABLE delivery ADD COLUMN channel TEXT;
ALTER TABLE delivery ADD COLUMN control TEXT;
ALTER TABLE delivery_event ADD COLUMN channel TEXT;
ALTER TABLE delivery_event ADD COLUMN reason TEXT;
CREATE TABLE line_receipt_owner (
  line TEXT PRIMARY KEY REFERENCES request(id),
  continues_here INTEGER NOT NULL CHECK(continues_here IN (0, 1))
) STRICT, WITHOUT ROWID;
CREATE TABLE line_step_receipt (
  line TEXT NOT NULL REFERENCES line_receipt_owner(line),
  ordinal INTEGER NOT NULL CHECK(ordinal > 0 AND ordinal <= 4294967295),
  digest BLOB NOT NULL CHECK(length(digest) = 32),
  PRIMARY KEY(line, ordinal)
) STRICT, WITHOUT ROWID;
CREATE TABLE commit_identity (
    commit_number INTEGER PRIMARY KEY,
    identity BLOB NOT NULL CHECK(length(identity) = 16)
) STRICT;
INSERT INTO commit_identity(commit_number, identity)
VALUES (coalesce((SELECT CAST(value AS INTEGER) FROM meta WHERE key='commit_number'), 0), randomblob(16));
CREATE INDEX annotation_link_base ON annotation_link(
  substr(CAST(ref AS BLOB),instr(CAST(ref AS BLOB),x'40'))
) WHERE role='revises';
CREATE INDEX alternate_base ON alternate(base,root,id);
CREATE TABLE revision_standing (
  kind TEXT NOT NULL,
  id TEXT NOT NULL,
  root TEXT NOT NULL,
  state TEXT NOT NULL,
  PRIMARY KEY(kind,id)
) STRICT, WITHOUT ROWID;
CREATE INDEX revision_standing_root ON revision_standing(kind,root,state,id);
INSERT INTO revision_standing(kind,id,root,state)
  SELECT 'annotation',id,root,state FROM annotation_current;
DROP TABLE annotation_current;
ALTER TABLE annotation_link ADD COLUMN reading_version TEXT;
ALTER TABLE delivery ADD COLUMN chat TEXT;
ALTER TABLE delivery_event ADD COLUMN chat TEXT;
CREATE INDEX delivery_chat ON delivery(at, id) WHERE chat IS NOT NULL;
DROP TABLE chat_action_event;
DROP TABLE chat_action_attachment;
DROP TABLE chat_action;
CREATE TABLE value_cell (
  field      TEXT NOT NULL,
  target     TEXT NOT NULL,
  annotation TEXT NOT NULL REFERENCES annotation(id),
  author     TEXT NOT NULL,
  state      TEXT NOT NULL,
  value      ANY,
  PRIMARY KEY (field, target, annotation)
) STRICT, WITHOUT ROWID;
ALTER TABLE saved_result ADD COLUMN origin_json TEXT;
CREATE TABLE request_before_text (
  id      TEXT PRIMARY KEY REFERENCES request(id),
  request BLOB NOT NULL
) STRICT, WITHOUT ROWID;