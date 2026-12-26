-- index/search/<id>/N.db (N = 0..3): one full-text file. Unchanged from
-- crates/store/src/schema/search.sql except this header and the path. Attached
-- on readers and the search thread as search_0 .. search_3.
-- One row: this file's set ID and number (search_file); one entry per text
-- key in output_fts; totals: one row.

-- One full-text file. The index's texts are split among several of these by
-- text key (search/files.rs), each written by one connection at a time.
-- A contentless index keyed by text.id, holding the folded text of tool
-- output (tool_result blocks, and bodies written through file-writing and
-- file-editing tool calls). Membership follows the blocks (index/search.sql).
-- Prose is in the prose index beside these files (search/prose.rs).
CREATE TABLE search_file (
  id                TEXT PRIMARY KEY,
  number            INTEGER NOT NULL,
  revision          INTEGER NOT NULL DEFAULT 0 CHECK (revision >= 0)
) STRICT, WITHOUT ROWID;
CREATE VIRTUAL TABLE output_fts USING fts5(body, content='', contentless_delete=1,
                                           tokenize='unicode61 remove_diacritics 2');
-- Merge segments less eagerly than the default (4), and buffer 16 MiB of
-- pending terms before writing a segment instead of the default
-- 1 MiB: with the default, flushing tiny segments and merging them was over
-- half of a first build's full-text time (perf, 2026-10-19). Over the files
-- that is the 64 MiB one file had.
INSERT INTO output_fts(output_fts, rank) VALUES ('automerge', 16);
INSERT INTO output_fts(output_fts, rank) VALUES ('hashsize', 16777216);
-- The statistics row: key 0, holding one private-use character. A search
-- reads each file's statistics through it, so a file where nothing matches
-- still counts its texts (search/rank.rs); the statistics leave it out.
INSERT INTO output_fts(rowid, body) VALUES (0, char(57344));
-- The entries and tokens the index holds, the statistics row aside. FTS5
-- does not take a removed entry out of a contentless-delete table's own
-- totals, so every entry written or removed adjusts these in the same
-- transaction (text_rows::write_entries), and ranking reads them.
CREATE TABLE totals (
  name              TEXT PRIMARY KEY,       -- output_fts
  entries           INTEGER NOT NULL,
  tokens            INTEGER NOT NULL
) STRICT, WITHOUT ROWID;
INSERT INTO totals(name, entries, tokens) VALUES ('output_fts', 0, 0);
