-- index/index.db, group `places`: what each directory a statement names was
-- over time, composed from every `directory_statement` present (places.rs).
-- Readers join a session's directories to these rows at the time of the
-- work, so a later statement changes no session's rows.

-- One stretch of time in which a directory was one thing. A directory's
-- rows are disjoint and together cover all time.
CREATE TABLE checkout (
  path              TEXT NOT NULL,
  ordinal           INTEGER NOT NULL,
  from_at           INTEGER,                 -- NULL: since ever
  until_at          INTEGER,                 -- exclusive; NULL: until now
  repository        TEXT,                    -- NULL: outside any checkout, or the statements around disagree
  name              TEXT,                    -- the repository's short name
  root              TEXT,
  main              TEXT,                    -- a linked worktree's main checkout
  holds_git         INTEGER NOT NULL,        -- the checkout's own directory, not one inside it
  holder            TEXT,                    -- the directory directly above a main checkout
  record_from       INTEGER,                 -- the first and last time a statement gives;
  record_until      INTEGER,                 -- outside them the nearest one is taken
  PRIMARY KEY (path, ordinal)
) STRICT, WITHOUT ROWID;
CREATE INDEX checkout_repository ON checkout(repository) WHERE repository IS NOT NULL;
CREATE INDEX checkout_holder ON checkout(holder) WHERE holder IS NOT NULL;
