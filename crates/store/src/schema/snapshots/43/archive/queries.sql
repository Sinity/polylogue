-- archive/queries.db: query objects and the history of their runs. Written
-- only by the query writer. Attached elsewhere as schema `queries`.
-- Same file rules as inputs.sql. (The layout first named this file
-- query-runs.db; query objects moved in with the runs because one
-- transaction writes an object, its run and the outcome together
-- (`write_history`), and an object's first run is read from the runs.)

-- One key of this file: `archive_id` (equal to inputs.db's), `commit_number`.
CREATE TABLE meta (
  key           TEXT PRIMARY KEY,
  value         TEXT NOT NULL
) STRICT;

-- One query object, content-addressed: its normal form and encoded definition.
-- Its first run is `SELECT id FROM query_run WHERE query = ? AND started_at
-- IS NOT NULL ORDER BY started_at, id LIMIT 1` (no stored column): values
-- each begin record carries, so every host picks the same run whatever order
-- the records arrived in. `commit_number` orders only the local change feed.
CREATE TABLE query (
  hash          TEXT PRIMARY KEY,            -- 64 hex digits
  normal_form   TEXT NOT NULL,               -- JSON
  definition    BLOB NOT NULL,
  commit_number INTEGER NOT NULL
) STRICT, WITHOUT ROWID;
CREATE INDEX query_commit_number ON query(commit_number, hash);

-- One dependency of a query object on another query, a saved name or a result.
CREATE TABLE query_dependency (
  query         TEXT NOT NULL REFERENCES query(hash),
  depends_on    TEXT NOT NULL,
  kind          TEXT NOT NULL,
  detail        BLOB NOT NULL,
  PRIMARY KEY (query, depends_on, kind)
) STRICT, WITHOUT ROWID;
CREATE INDEX query_dependency_depends_on ON query_dependency(depends_on, query);

-- One query execution: its begin record and, once it ended, its outcome.
-- Either record can arrive first (a run read from a filtered stream).
CREATE TABLE query_run (
  id              TEXT PRIMARY KEY,
  binding_hash    TEXT NOT NULL,             -- 64 hex digits
  run_hash        TEXT NOT NULL,             -- 64 hex digits
  query           TEXT,                      -- query.hash; NULL for a run of a request or of another run
  query_reference TEXT,                      -- 'request:<id>' or 'run:<id>' when query is NULL
  started_at      INTEGER,
  read_position   TEXT,                      -- INDEX_INSTANCE:INDEX:INPUTS:AUTHORED:QUERIES
  author          TEXT,                      -- JSON
  via             TEXT,
  outcome         TEXT,                      -- JSON
  count           TEXT,                      -- u64 as decimal text
  exact           INTEGER,
  finished_at     INTEGER,
  begin_record    BLOB,
  outcome_record  BLOB,
  commit_number   INTEGER,                   -- of the begin record; NULL while only the outcome is stored
  CHECK (begin_record IS NOT NULL OR outcome_record IS NOT NULL)
) STRICT, WITHOUT ROWID;
CREATE INDEX query_run_query ON query_run(query, started_at, id);

CREATE TABLE query_before_text (
  hash       TEXT PRIMARY KEY REFERENCES query(hash),
  definition BLOB NOT NULL
) STRICT, WITHOUT ROWID;
INSERT INTO query_before_text SELECT hash, definition FROM query;
CREATE TABLE query_run_before_text (
  id           TEXT PRIMARY KEY REFERENCES query_run(id),
  begin_record BLOB NOT NULL
) STRICT, WITHOUT ROWID;
INSERT INTO query_run_before_text SELECT id, begin_record FROM query_run WHERE query IS NOT NULL AND begin_record IS NOT NULL;
ALTER TABLE query DROP COLUMN definition;
ALTER TABLE query ADD COLUMN text TEXT;
ALTER TABLE query ADD COLUMN parameters TEXT;
ALTER TABLE query ADD COLUMN unreadable TEXT;
ALTER TABLE query_run ADD COLUMN unreadable TEXT;