-- index/index.db, group `search`: what keeps the full-text files, the
-- trigram index and the alternate search current. Recomputed by refilling
-- from `text` (and `block`, `document_block`), `tool_call` and authored.db
-- alternates. The full-text files themselves are search.sql.

-- One text whose entry in a full-text index (`role` 1: text_fts, 2:
-- output_fts) is still to be brought to `wanted`: 1 when a block in that
-- role names the text, 0 when the last one left. A prose or document block
-- puts its text in the prose index, a tool call or tool result block in the
-- tool-output index (`block.role`). No reference to `text`: a removal
-- outlives the text it removes. The search thread settles a row only while
-- it still asks for what was written (text_rows::settle_entries).
CREATE TABLE search_pending (
  text_id           INTEGER NOT NULL,
  role              INTEGER NOT NULL CHECK (role IN (1, 2)),
  wanted            INTEGER NOT NULL CHECK (wanted IN (0, 1)),
  PRIMARY KEY (text_id, role)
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

-- Membership triggers: the first occurrence of a text in a role asks for
-- its entry, the last one leaving asks for its removal. Each probe seeks
-- one role of one text and stops at the second occurrence it finds
-- (block_text, document_block_text). A block's kind and text are never
-- updated in place: blocks are deleted and inserted.
CREATE TRIGGER block_text_first AFTER INSERT ON block
WHEN NEW.text_id IS NOT NULL
  AND NOT EXISTS(SELECT 1 FROM block WHERE text_id = NEW.text_id AND role = NEW.role LIMIT 1 OFFSET 1)
  AND (NEW.role = 2 OR NOT EXISTS(SELECT 1 FROM document_block WHERE text_id = NEW.text_id)) BEGIN
  INSERT INTO search_pending(text_id, role, wanted) VALUES (NEW.text_id, NEW.role, 1)
    ON CONFLICT (text_id, role) DO UPDATE SET wanted = 1;
END;
CREATE TRIGGER block_text_last AFTER DELETE ON block
WHEN OLD.text_id IS NOT NULL
  AND NOT EXISTS(SELECT 1 FROM block WHERE text_id = OLD.text_id AND role = OLD.role)
  AND (OLD.role = 2 OR NOT EXISTS(SELECT 1 FROM document_block WHERE text_id = OLD.text_id)) BEGIN
  INSERT INTO search_pending(text_id, role, wanted) VALUES (OLD.text_id, OLD.role, 0)
    ON CONFLICT (text_id, role) DO UPDATE SET wanted = 0;
END;
CREATE TRIGGER document_block_text_first AFTER INSERT ON document_block
WHEN NEW.text_id IS NOT NULL
  AND NOT EXISTS(SELECT 1 FROM document_block WHERE text_id = NEW.text_id LIMIT 1 OFFSET 1)
  AND NOT EXISTS(SELECT 1 FROM block WHERE text_id = NEW.text_id AND role = 1) BEGIN
  INSERT INTO search_pending(text_id, role, wanted) VALUES (NEW.text_id, 1, 1)
    ON CONFLICT (text_id, role) DO UPDATE SET wanted = 1;
END;
CREATE TRIGGER document_block_text_last AFTER DELETE ON document_block
WHEN OLD.text_id IS NOT NULL
  AND NOT EXISTS(SELECT 1 FROM document_block WHERE text_id = OLD.text_id)
  AND NOT EXISTS(SELECT 1 FROM block WHERE text_id = OLD.text_id AND role = 1) BEGIN
  INSERT INTO search_pending(text_id, role, wanted) VALUES (OLD.text_id, 1, 0)
    ON CONFLICT (text_id, role) DO UPDATE SET wanted = 0;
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
