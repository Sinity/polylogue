-- index/index.db, group `search`: what keeps the full-text files and the prose index, the
-- trigram index and the alternate search current. Recomputed by refilling
-- from `block` and `document_block`, `tool_call` and authored.db
-- alternates. The full-text files themselves are files.sql.

-- One tool output text whose full-text entry is still to be brought to
-- `wanted`: 1 when a tool call or tool result block names the text, 0 when
-- the last one left. No reference to `text`: a removal outlives the text it
-- removes. The search thread settles a row only while it still asks for
-- what was written (text_rows::settle_entries).
CREATE TABLE output_pending (
  text_id           INTEGER PRIMARY KEY,
  wanted            INTEGER NOT NULL CHECK (wanted IN (0, 1))
) STRICT;

-- One block or document whose entries in the prose index are to be written
-- again from the rows as they then are (search/prose/queue.rs).
CREATE TABLE prose_pending (
  owner             INTEGER PRIMARY KEY,     -- block.pk * 2, or document.pk * 2 + 1
  change            INTEGER NOT NULL,        -- how often it was queued; a settle names the one it answers
  replaced          INTEGER NOT NULL CHECK (replaced IN (0, 1)) -- a text it held was removed: an entry may still hold it
) STRICT;

-- Substring search on tool call commands and paths (content from tool_call).
-- For each sequence of three characters the index keeps only which calls
-- hold it (`detail=none`), a quarter of the size with positions: a search
-- takes the calls that hold every sequence of the wanted text and tests the
-- text itself against each (query/compile/custom_fields.rs).
-- Both are folded to their comparison key before tokenization, on writes
-- and rebuilds alike: a search that ignores only case finds every call it
-- should, and so does one that ignores accents too.
CREATE VIEW tool_call_terms AS
  SELECT pk, pl_key(command) AS command, pl_key(path) AS path FROM tool_call;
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

-- Tool output membership: the first occurrence of a text asks for its entry,
-- the last one leaving asks for its removal. Each probe seeks one role of
-- one text and stops at the second occurrence it finds (block_text). A
-- block's kind and text are never updated in place: blocks are deleted and
-- inserted.
CREATE TRIGGER output_text_first AFTER INSERT ON block
WHEN NEW.role = 2 AND NEW.text_id IS NOT NULL
  AND NOT EXISTS(SELECT 1 FROM block WHERE text_id = NEW.text_id AND role = 2 LIMIT 1 OFFSET 1) BEGIN
  INSERT INTO output_pending(text_id, wanted) VALUES (NEW.text_id, 1)
    ON CONFLICT (text_id) DO UPDATE SET wanted = 1;
END;
CREATE TRIGGER output_text_last AFTER DELETE ON block
WHEN OLD.role = 2 AND OLD.text_id IS NOT NULL
  AND NOT EXISTS(SELECT 1 FROM block WHERE text_id = OLD.text_id AND role = 2) BEGIN
  INSERT INTO output_pending(text_id, wanted) VALUES (OLD.text_id, 0)
    ON CONFLICT (text_id) DO UPDATE SET wanted = 0;
END;
-- Results of one text can name different files, or none: the entry holds
-- the file of one that does, so it follows each of them.
CREATE TRIGGER output_text_file_added AFTER INSERT ON output_file
WHEN NEW.state <> 'absent' AND NEW.text_id IS NOT NULL BEGIN
  INSERT INTO output_pending(text_id, wanted) VALUES (NEW.text_id, 1)
    ON CONFLICT (text_id) DO UPDATE SET wanted = 1;
END;
CREATE TRIGGER output_text_file_removed AFTER DELETE ON output_file
WHEN OLD.state <> 'absent' AND EXISTS(SELECT 1 FROM block WHERE text_id = OLD.text_id AND role = 2) BEGIN
  INSERT INTO output_pending(text_id, wanted) VALUES (OLD.text_id, 1)
    ON CONFLICT (text_id) DO UPDATE SET wanted = 1;
END;

-- What the prose index holds of a block: its text, and the fields of its
-- message a search filters and orders by.
CREATE TRIGGER prose_block_added AFTER INSERT ON block
WHEN NEW.kind IN ('text', 'thinking') AND NEW.text_id IS NOT NULL BEGIN
  INSERT INTO prose_pending(owner, change, replaced) VALUES (NEW.pk * 2, 1, 0)
    ON CONFLICT (owner) DO UPDATE SET change = change + 1;
END;
CREATE TRIGGER prose_block_removed AFTER DELETE ON block
WHEN OLD.kind IN ('text', 'thinking') AND OLD.text_id IS NOT NULL BEGIN
  INSERT INTO prose_pending(owner, change, replaced) VALUES (OLD.pk * 2, 1, 1)
    ON CONFLICT (owner) DO UPDATE SET change = change + 1, replaced = 1;
END;
CREATE TRIGGER prose_message_changed
AFTER UPDATE OF session_pk, at, at_until, on_active_path, duplicate_of, written_by, prompt_kind ON message
WHEN OLD.session_pk IS NOT NEW.session_pk OR OLD.at IS NOT NEW.at OR OLD.at_until IS NOT NEW.at_until
  OR OLD.on_active_path IS NOT NEW.on_active_path OR OLD.duplicate_of IS NOT NEW.duplicate_of
  OR OLD.written_by IS NOT NEW.written_by OR OLD.prompt_kind IS NOT NEW.prompt_kind BEGIN
  INSERT INTO prose_pending(owner, change, replaced)
    SELECT pk * 2, 1, 0 FROM block
    WHERE message_pk = NEW.pk AND kind IN ('text', 'thinking') AND text_id IS NOT NULL
    ON CONFLICT (owner) DO UPDATE SET change = change + 1;
END;
CREATE TRIGGER prose_document_block_added AFTER INSERT ON document_block
WHEN NEW.kind = 'text' AND NEW.text_id IS NOT NULL BEGIN
  INSERT INTO prose_pending(owner, change, replaced) VALUES (NEW.document_pk * 2 + 1, 1, 0)
    ON CONFLICT (owner) DO UPDATE SET change = change + 1;
END;
CREATE TRIGGER prose_document_block_removed AFTER DELETE ON document_block
WHEN OLD.kind = 'text' AND OLD.text_id IS NOT NULL BEGIN
  INSERT INTO prose_pending(owner, change, replaced) VALUES (OLD.document_pk * 2 + 1, 1, 1)
    ON CONFLICT (owner) DO UPDATE SET change = change + 1, replaced = 1;
END;
CREATE TRIGGER prose_document_changed AFTER UPDATE OF at, at_until ON document
WHEN OLD.at IS NOT NEW.at OR OLD.at_until IS NOT NEW.at_until BEGIN
  INSERT INTO prose_pending(owner, change, replaced) VALUES (NEW.pk * 2 + 1, 1, 0)
    ON CONFLICT (owner) DO UPDATE SET change = change + 1;
END;
CREATE TRIGGER tool_call_trigram_added AFTER INSERT ON tool_call BEGIN
  INSERT INTO tool_call_trigram(rowid, command, path) VALUES (NEW.pk, pl_key(NEW.command), pl_key(NEW.path));
END;
CREATE TRIGGER tool_call_trigram_removed AFTER DELETE ON tool_call BEGIN
  INSERT INTO tool_call_trigram(tool_call_trigram, rowid, command, path)
    VALUES ('delete', OLD.pk, pl_key(OLD.command), pl_key(OLD.path));
END;
CREATE TRIGGER tool_call_trigram_changed AFTER UPDATE OF command, path ON tool_call
WHEN OLD.command IS NOT NEW.command OR OLD.path IS NOT NEW.path BEGIN
  INSERT INTO tool_call_trigram(tool_call_trigram, rowid, command, path)
    VALUES ('delete', OLD.pk, pl_key(OLD.command), pl_key(OLD.path));
  INSERT INTO tool_call_trigram(rowid, command, path) VALUES (NEW.pk, pl_key(NEW.command), pl_key(NEW.path));
END;
