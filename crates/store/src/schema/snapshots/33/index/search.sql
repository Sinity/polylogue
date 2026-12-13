-- index/index.db, group `search`: what keeps the full-text files, the
-- trigram index and the alternate search current. Recomputed by refilling
-- from `text` (and `block`, `document_block`), `tool_call` and authored.db
-- alternates. The full-text files themselves are search.sql.

-- One text whose entry in its full-text file is still to be brought to its
-- membership (`fts_table` 1: text_fts, 2: output_fts).
CREATE TABLE search_pending (
  text_id           INTEGER NOT NULL,
  fts_table         INTEGER NOT NULL,
  PRIMARY KEY (text_id, fts_table)
) STRICT, WITHOUT ROWID;

-- Substring search on tool call commands and paths (content from tool_call).
-- For each sequence of three characters the index keeps only which calls
-- hold it (`detail=none`), a quarter of the size with positions: a search
-- takes the calls that hold every sequence of the wanted text and tests the
-- text itself against each (query/compile/custom_fields.rs).
-- Lower before tokenization on both incremental writes and rebuilds.
-- A Unicode letter can expand into multiple characters.
CREATE VIEW tool_call_terms AS
  SELECT pk, pl_lower(command) AS command, pl_lower(path) AS path FROM tool_call;
CREATE VIRTUAL TABLE tool_call_trigram USING fts5(command, path,
    content='tool_call_terms', content_rowid='pk', tokenize='trigram', detail=none, columnsize=0);
INSERT INTO tool_call_trigram(tool_call_trigram, rank) VALUES ('automerge', 16);
INSERT INTO tool_call_trigram(tool_call_trigram, rank) VALUES ('hashsize', 67108864);

-- One alternate taken into the alternate search, at its authored.db commit.
CREATE TABLE alternate_indexed (
  alternate         TEXT PRIMARY KEY,
  commit_number     INTEGER NOT NULL         -- authored.db commit number
) STRICT;

-- One part's text of an alternate, searchable through alternate_fts.
CREATE TABLE alternate_text (
  alternate         TEXT NOT NULL,
  position          INTEGER NOT NULL,
  body              TEXT NOT NULL,
  UNIQUE (alternate, position)
) STRICT;
CREATE VIRTUAL TABLE alternate_fts USING fts5(body, content='alternate_text', content_rowid='rowid');
CREATE TRIGGER alternate_text_insert AFTER INSERT ON alternate_text BEGIN
  INSERT INTO alternate_fts(rowid, body) VALUES (new.rowid, new.body);
END;
CREATE TRIGGER alternate_text_delete AFTER DELETE ON alternate_text BEGIN
  INSERT INTO alternate_fts(alternate_fts, rowid, body) VALUES ('delete', old.rowid, old.body);
END;

-- Membership triggers. Created after a rebuild's composition (BUILT_AT_END
-- rule unchanged), at once otherwise. A text is in the prose index while a
-- prose or document block holds it, in the tool-output index while a tool
-- call or tool result block holds it.
CREATE TRIGGER block_prose_text_added AFTER INSERT ON block
WHEN NEW.text_id IS NOT NULL AND NEW.kind NOT IN ('tool_result', 'tool_call') BEGIN
  INSERT OR IGNORE INTO search_pending(text_id, fts_table)
    SELECT id, 1 FROM text WHERE id = NEW.text_id AND indexed & 1 = 0;
  UPDATE text SET indexed = indexed | 1 WHERE id = NEW.text_id AND indexed & 1 = 0;
END;
CREATE TRIGGER block_output_text_added AFTER INSERT ON block
WHEN NEW.text_id IS NOT NULL AND NEW.kind IN ('tool_result', 'tool_call') BEGIN
  INSERT OR IGNORE INTO search_pending(text_id, fts_table)
    SELECT id, 2 FROM text WHERE id = NEW.text_id AND indexed & 2 = 0;
  UPDATE text SET indexed = indexed | 2 WHERE id = NEW.text_id AND indexed & 2 = 0;
END;
CREATE TRIGGER document_block_text_added AFTER INSERT ON document_block
WHEN NEW.text_id IS NOT NULL BEGIN
  INSERT OR IGNORE INTO search_pending(text_id, fts_table)
    SELECT id, 1 FROM text WHERE id = NEW.text_id AND indexed & 1 = 0;
  UPDATE text SET indexed = indexed | 1 WHERE id = NEW.text_id AND indexed & 1 = 0;
END;
CREATE TRIGGER block_prose_text_removed AFTER DELETE ON block
WHEN OLD.text_id IS NOT NULL AND OLD.kind NOT IN ('tool_result', 'tool_call')
  AND NOT EXISTS(SELECT 1 FROM block WHERE text_id = OLD.text_id AND kind NOT IN ('tool_result', 'tool_call'))
  AND NOT EXISTS(SELECT 1 FROM document_block WHERE text_id = OLD.text_id) BEGIN
  INSERT OR IGNORE INTO search_pending(text_id, fts_table) VALUES (OLD.text_id, 1);
  UPDATE text SET indexed = indexed & ~1 WHERE id = OLD.text_id AND indexed & 1 <> 0;
END;
CREATE TRIGGER block_output_text_removed AFTER DELETE ON block
WHEN OLD.text_id IS NOT NULL AND OLD.kind IN ('tool_result', 'tool_call')
  AND NOT EXISTS(SELECT 1 FROM block WHERE text_id = OLD.text_id AND kind IN ('tool_result', 'tool_call')) BEGIN
  INSERT OR IGNORE INTO search_pending(text_id, fts_table) VALUES (OLD.text_id, 2);
  UPDATE text SET indexed = indexed & ~2 WHERE id = OLD.text_id AND indexed & 2 <> 0;
END;
CREATE TRIGGER document_block_text_removed AFTER DELETE ON document_block
WHEN OLD.text_id IS NOT NULL
  AND NOT EXISTS(SELECT 1 FROM block WHERE text_id = OLD.text_id AND kind NOT IN ('tool_result', 'tool_call'))
  AND NOT EXISTS(SELECT 1 FROM document_block WHERE text_id = OLD.text_id) BEGIN
  INSERT OR IGNORE INTO search_pending(text_id, fts_table) VALUES (OLD.text_id, 1);
  UPDATE text SET indexed = indexed & ~1 WHERE id = OLD.text_id AND indexed & 1 <> 0;
END;
CREATE TRIGGER tool_call_trigram_added AFTER INSERT ON tool_call BEGIN
  INSERT INTO tool_call_trigram(rowid, command, path) VALUES (NEW.pk, pl_lower(NEW.command), pl_lower(NEW.path));
END;
CREATE TRIGGER tool_call_trigram_removed AFTER DELETE ON tool_call BEGIN
  INSERT INTO tool_call_trigram(tool_call_trigram, rowid, command, path)
    VALUES ('delete', OLD.pk, pl_lower(OLD.command), pl_lower(OLD.path));
END;
CREATE TRIGGER tool_call_trigram_changed AFTER UPDATE OF command, path ON tool_call
WHEN OLD.command IS NOT NEW.command OR OLD.path IS NOT NEW.path BEGIN
  INSERT INTO tool_call_trigram(tool_call_trigram, rowid, command, path)
    VALUES ('delete', OLD.pk, pl_lower(OLD.command), pl_lower(OLD.path));
  INSERT INTO tool_call_trigram(rowid, command, path) VALUES (NEW.pk, pl_lower(NEW.command), pl_lower(NEW.path));
END;
