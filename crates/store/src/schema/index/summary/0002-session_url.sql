-- One page a session's own transcript says it has at the provider. Not an
-- alias: a session can change its page, and a resumed copy can state the same.
CREATE TABLE session_url (
  session_pk        INTEGER NOT NULL REFERENCES session(pk),
  url               TEXT NOT NULL,
  row_key           BLOB NOT NULL,
  PRIMARY KEY (session_pk, url)
) STRICT, WITHOUT ROWID;
CREATE INDEX session_url_url ON session_url(url);
