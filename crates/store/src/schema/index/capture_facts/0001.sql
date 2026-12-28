-- index/index.db, group `capture_facts`: facts the index takes from
-- inputs.db rows and paths and from Polylogue's own capture, not from parses.
-- Recomputed by reading inputs.db again from commit 0 for this group.
-- Repositories and import members come from parses and are in the `parse`
-- group; file walks and the file census follow the daemon's runs, not the
-- archive, and are kept outside the index (run_state.rs).

-- One input's activity time (the newest of its files'
-- modification times, or for an import of an export the newest message time
-- its scan found), for newest-first catch-up. Catch-up writes it as it takes
-- in inputs.db commits.
CREATE TABLE catch_up_order (
  input             TEXT PRIMARY KEY,
  format            TEXT NOT NULL,
  observed_at       INTEGER
) STRICT, WITHOUT ROWID;
-- The sweep's order: newest activity first, then input.
CREATE INDEX catch_up_order_by_activity ON catch_up_order(observed_at DESC, input);

-- One side file linked to the session it belongs to: a file of an origin read
-- as stored bytes only (tool-results, file-history, todos, tasks, ...), its
-- kind from the location pattern it matched (sources/src/locations.rs), and
-- the session its path names (Claude Code writes the session ID into
-- projects/<project>/<session>/tool-results/, file-history/<session>/,
-- todos/<session>-agent-*.json and tasks/<session>/). NULL session_id: the
-- path names none; status counts it by origin and kind.
CREATE TABLE side_file (
  input             TEXT PRIMARY KEY,        -- inputs.db input.id
  origin            TEXT NOT NULL,           -- the tool whose file it is ('claude-code'), or the input's origin
  kind              TEXT NOT NULL,           -- polylogue_sources::locations::SideKind, e.g. 'tool output'
  session_id        TEXT,                    -- '<origin>:<native id>' as session.id spells it
  file              TEXT,                    -- a tool output's '<session_id>/<file name>'; NULL: another kind, or no session
  revision          INTEGER                  -- of a row with a file: its newest inputs.db revision when taken in
) STRICT, WITHOUT ROWID;
CREATE INDEX side_file_file ON side_file(file) WHERE file IS NOT NULL;
-- The search entries of the results that name a file follow its bytes.
CREATE TRIGGER side_file_added AFTER INSERT ON side_file WHEN NEW.file IS NOT NULL BEGIN
  UPDATE output_file SET state = iif(EXISTS(
      SELECT 1 FROM side_file s WHERE s.file = output_file.file AND s.revision IS NOT NULL),
      'waiting', 'absent')
    WHERE file = NEW.file;
  INSERT INTO output_pending(text_id, wanted)
    SELECT DISTINCT text_id, 1 FROM output_file WHERE file = NEW.file AND text_id IS NOT NULL
    ON CONFLICT (text_id) DO UPDATE SET wanted = 1;
END;
CREATE TRIGGER side_file_changed AFTER UPDATE OF file, revision ON side_file
WHEN OLD.file IS NOT NEW.file OR OLD.revision IS NOT NEW.revision BEGIN
  UPDATE output_file SET state = iif(EXISTS(
      SELECT 1 FROM side_file s WHERE s.file = output_file.file AND s.revision IS NOT NULL),
      'waiting', 'absent')
    WHERE file IN (OLD.file, NEW.file);
  INSERT INTO output_pending(text_id, wanted)
    SELECT DISTINCT text_id, 1 FROM output_file
    WHERE file IN (OLD.file, NEW.file) AND text_id IS NOT NULL
    ON CONFLICT (text_id) DO UPDATE SET wanted = 1;
END;
CREATE INDEX side_file_session ON side_file(session_id) WHERE session_id IS NOT NULL;
CREATE INDEX side_file_kind ON side_file(origin, kind);

-- One revision chain of the archive beside how far its parse is: what a count
-- of files and the list of lagging inputs read. The follower writes the
-- archive's side (stored_chains.rs), and the triggers below copy the parse's
-- side from parse_state, in whichever order the two come. A chain never gets
-- shorter, so its stored length is the greatest one either side has seen.
-- Whether a chain is pending is decided by model::chain, never here.
CREATE TABLE stored_chain (
  input             TEXT NOT NULL,           -- inputs.db input.id
  chain             INTEGER NOT NULL,
  format            TEXT NOT NULL,           -- the origin its bytes are read as (inputs.db input_reading)
  reads             INTEGER NOT NULL CHECK (reads IN (0, 1)),     -- 0: that origin reads other paths than this one
  refused           INTEGER NOT NULL CHECK (refused IN (0, 1)),   -- the import kept it whole instead of expanding it
  finished          INTEGER NOT NULL CHECK (finished IN (0, 1)),  -- an imported input: the end of its bytes ends its last record
  stored            INTEGER NOT NULL,
  parsed            INTEGER NOT NULL DEFAULT 0 CHECK (parsed IN (0, 1)),
  parser_version    TEXT NOT NULL DEFAULT '',  -- '': unparsed, or a reread was asked for
  failure           TEXT NOT NULL DEFAULT '',  -- parse_state.failure_kind; '': none
  parsed_to         INTEGER NOT NULL DEFAULT 0,
  seen_to           INTEGER NOT NULL DEFAULT 0,
  grew              INTEGER NOT NULL GENERATED ALWAYS AS (seen_to < stored) VIRTUAL,
  waits             INTEGER NOT NULL GENERATED ALWAYS AS (parsed_to < seen_to) VIRTUAL,
  PRIMARY KEY (input, chain)
) STRICT, WITHOUT ROWID;
CREATE INDEX stored_chain_unread ON stored_chain(input, chain) WHERE seen_to < stored;

-- How many chains are alike in everything that decides how they are shown,
-- with their bytes: some tens of rows whatever the archive's size.
CREATE TABLE chain_total (
  format            TEXT NOT NULL,
  reads             INTEGER NOT NULL,
  refused           INTEGER NOT NULL,
  finished          INTEGER NOT NULL,
  parsed            INTEGER NOT NULL,
  parser_version    TEXT NOT NULL,
  failure           TEXT NOT NULL,
  grew              INTEGER NOT NULL,
  waits             INTEGER NOT NULL,
  chains            INTEGER NOT NULL,
  stored            INTEGER NOT NULL,        -- their stored bytes
  unread            INTEGER NOT NULL,        -- those past the last complete record parsed
  PRIMARY KEY (format, reads, refused, finished, parsed, parser_version, failure, grew, waits)
) STRICT, WITHOUT ROWID;

CREATE TRIGGER stored_chain_added AFTER INSERT ON stored_chain BEGIN
  INSERT INTO chain_total VALUES (new.format, new.reads, new.refused, new.finished, new.parsed,
      new.parser_version, new.failure, new.grew, new.waits, 1, new.stored, new.stored - new.parsed_to)
    ON CONFLICT DO UPDATE SET chains = chains + 1, stored = stored + excluded.stored,
      unread = unread + excluded.unread;
END;
CREATE TRIGGER stored_chain_removed AFTER DELETE ON stored_chain BEGIN
  UPDATE chain_total SET chains = chains - 1, stored = stored - old.stored,
      unread = unread - (old.stored - old.parsed_to)
    WHERE (format, reads, refused, finished, parsed, parser_version, failure, grew, waits)
        = (old.format, old.reads, old.refused, old.finished, old.parsed, old.parser_version, old.failure, old.grew, old.waits);
  DELETE FROM chain_total WHERE chains = 0
    AND (format, reads, refused, finished, parsed, parser_version, failure, grew, waits)
        = (old.format, old.reads, old.refused, old.finished, old.parsed, old.parser_version, old.failure, old.grew, old.waits);
END;
CREATE TRIGGER stored_chain_changed AFTER UPDATE ON stored_chain BEGIN
  UPDATE chain_total SET chains = chains - 1, stored = stored - old.stored,
      unread = unread - (old.stored - old.parsed_to)
    WHERE (format, reads, refused, finished, parsed, parser_version, failure, grew, waits)
        = (old.format, old.reads, old.refused, old.finished, old.parsed, old.parser_version, old.failure, old.grew, old.waits);
  INSERT INTO chain_total VALUES (new.format, new.reads, new.refused, new.finished, new.parsed,
      new.parser_version, new.failure, new.grew, new.waits, 1, new.stored, new.stored - new.parsed_to)
    ON CONFLICT DO UPDATE SET chains = chains + 1, stored = stored + excluded.stored,
      unread = unread + excluded.unread;
  DELETE FROM chain_total WHERE chains = 0
    AND (format, reads, refused, finished, parsed, parser_version, failure, grew, waits)
        = (old.format, old.reads, old.refused, old.finished, old.parsed, old.parser_version, old.failure, old.grew, old.waits);
END;

-- A chain the follower has not taken in has no row to change; the follower
-- reads the parse's side when it adds one.
CREATE TRIGGER stored_chain_parsed AFTER INSERT ON parse_state BEGIN
  UPDATE stored_chain SET parsed = 1,
      parser_version = CASE WHEN new.force_reparse = 1 THEN '' ELSE new.parser_version END,
      failure = coalesce(new.failure_kind, ''), parsed_to = new.parsed_length,
      seen_to = new.parsed_length + new.waiting, stored = max(stored, new.parsed_length + new.waiting)
    WHERE input = (SELECT id FROM input_key WHERE pk = new.input_pk) AND chain = new.chain;
END;
CREATE TRIGGER stored_chain_parsed_on
AFTER UPDATE OF parser_version, parsed_length, waiting, failure_kind, force_reparse ON parse_state BEGIN
  UPDATE stored_chain SET parsed = 1,
      parser_version = CASE WHEN new.force_reparse = 1 THEN '' ELSE new.parser_version END,
      failure = coalesce(new.failure_kind, ''), parsed_to = new.parsed_length,
      seen_to = new.parsed_length + new.waiting, stored = max(stored, new.parsed_length + new.waiting)
    WHERE input = (SELECT id FROM input_key WHERE pk = new.input_pk) AND chain = new.chain;
END;
CREATE TRIGGER stored_chain_unparsed AFTER DELETE ON parse_state BEGIN
  UPDATE stored_chain SET parsed = 0, parser_version = '', failure = '', parsed_to = 0, seen_to = 0
    WHERE input = (SELECT id FROM input_key WHERE pk = old.input_pk) AND chain = old.chain;
END;
