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

-- One annotation revision: a note, tag, setting, saved query name, rubric
-- value or any other annotation kind.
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

-- One annotation revision's place in its family: whether it is current and
-- whether it is withdrawn. Derived from the `revises` and `withdraws` links
-- by the shared authored crate's rule, recomputed for the affected roots in
-- the transaction that writes the links. Kept here because the rule is Rust
-- code and about 40 read statements join it.
CREATE TABLE annotation_current (
  id            TEXT PRIMARY KEY,
  root          TEXT NOT NULL,
  current       INTEGER NOT NULL,
  withdrawn     INTEGER NOT NULL
) STRICT, WITHOUT ROWID;
CREATE INDEX annotation_current_root ON annotation_current(root, current, id);

-- One unique key an annotation revision holds, by the key's digest. Derived
-- from the revision's content in the writing transaction; the write path
-- finds the current holders of a key here.
CREATE TABLE annotation_key (
  key_hash      BLOB NOT NULL,
  id            TEXT NOT NULL REFERENCES annotation(id),
  PRIMARY KEY (key_hash, id)
) STRICT, WITHOUT ROWID;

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

-- One query result kept as it was, cited as result:<id>.
CREATE TABLE saved_result (
  id            TEXT PRIMARY KEY,            -- UUIDv7
  name          TEXT,
  query         TEXT NOT NULL,
  ran_at        INTEGER NOT NULL,
  read_position TEXT NOT NULL,               -- INDEX_INSTANCE:INDEX:INPUTS:AUTHORED:QUERIES
  rows_json     TEXT NOT NULL,
  commit_number INTEGER NOT NULL
) STRICT;
CREATE INDEX saved_result_name ON saved_result(name, ran_at, id) WHERE name IS NOT NULL;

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
  inputs_commit     INTEGER,                 -- inputs.db commit number its content was read at
  commit_number     INTEGER NOT NULL
) STRICT;
CREATE INDEX delivery_recipient ON delivery(recipient_id, at);
CREATE INDEX delivery_sender ON delivery(sender, at);
CREATE INDEX delivery_content ON delivery(content_hash);
CREATE INDEX delivery_commit_number ON delivery(commit_number);

-- One thing that happened to a delivery: delivered, failed, not_sent, used.
CREATE TABLE delivery_event (
  delivery      TEXT NOT NULL REFERENCES delivery(id),
  outcome       TEXT NOT NULL,
  at            INTEGER NOT NULL,
  detail        TEXT,
  request       TEXT NOT NULL,               -- the authored request that recorded it
  commit_number INTEGER NOT NULL,
  PRIMARY KEY (delivery, outcome, at)
) STRICT, WITHOUT ROWID;
CREATE INDEX delivery_event_commit_number ON delivery_event(commit_number);
CREATE UNIQUE INDEX delivery_event_request ON delivery_event(delivery, request);

-- One notice evaluator's saved state.
CREATE TABLE notice_state (
  evaluator     TEXT PRIMARY KEY,
  body          BLOB NOT NULL,
  commit_number INTEGER NOT NULL
) STRICT, WITHOUT ROWID;

-- One event a notice evaluator recorded against a delivery.
CREATE TABLE notice_event (
  request           TEXT NOT NULL,
  request_position  INTEGER NOT NULL,
  delivery          TEXT NOT NULL REFERENCES delivery(id),
  position          INTEGER NOT NULL,
  at                INTEGER NOT NULL,
  body              BLOB NOT NULL,
  commit_number     INTEGER NOT NULL,
  PRIMARY KEY (delivery, position),
  UNIQUE (request, request_position)
) STRICT, WITHOUT ROWID;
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

-- One thing that happened to a chat action, in order.
CREATE TABLE chat_action_event (
  action            TEXT NOT NULL REFERENCES chat_action(id),
  position          INTEGER NOT NULL,
  at                INTEGER NOT NULL,
  kind              TEXT NOT NULL,
  phase             TEXT NOT NULL,
  detail            TEXT,
  by                TEXT,
  receipt_json      TEXT,
  request           TEXT NOT NULL,
  commit_number     INTEGER NOT NULL,
  PRIMARY KEY (action, position)
) STRICT, WITHOUT ROWID;
CREATE INDEX chat_action_event_commit_number ON chat_action_event(commit_number);
CREATE UNIQUE INDEX chat_action_event_request ON chat_action_event(action, request);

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

-- One thing that happened to an import job, in order, with running totals.
CREATE TABLE import_job_event (
  job               TEXT NOT NULL REFERENCES import_job(id),
  position          INTEGER NOT NULL,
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
  PRIMARY KEY (job, position)
) STRICT, WITHOUT ROWID;
CREATE INDEX import_job_event_commit_number ON import_job_event(commit_number);
CREATE UNIQUE INDEX import_job_event_request ON import_job_event(job, request);
