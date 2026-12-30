-- search/<id>/output.db. One posting list per word, one entry per
-- distinct tool output, keyed by text.id. Only blocks determine membership.
CREATE TABLE search_file (
  id                TEXT PRIMARY KEY,
  revision          INTEGER NOT NULL DEFAULT 0 CHECK (revision >= 0),
  -- SQLite 3.53.2 leaves removed entries in a contentless-delete table's
  -- totals. Publish counts of live entries and tokens with each revision.
  entries           INTEGER NOT NULL DEFAULT 0 CHECK (entries >= 0),
  tokens            INTEGER NOT NULL DEFAULT 0 CHECK (tokens >= 0)
) STRICT, WITHOUT ROWID;
CREATE VIRTUAL TABLE output_fts USING fts5(body, content='', contentless_delete=1,
                                           tokenize='unicode61 remove_diacritics 2');
-- Batch small segments and merge less eagerly during a first fill.
INSERT INTO output_fts(output_fts, rank) VALUES ('automerge', 16);
INSERT INTO output_fts(output_fts, rank) VALUES ('hashsize', 67108864);
