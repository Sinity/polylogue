-- Marks fence concurrent writes. They do not say what changed. Treat
-- pre-existing unfinished sessions conservatively as row edits.
ALTER TABLE summary_pending ADD COLUMN rows_changed INTEGER NOT NULL DEFAULT 1;

-- Every lookup starts with the session. Build the new tree in key order.
ALTER TABLE summary_state RENAME TO previous_summary;
CREATE TABLE summary_state (
  name              TEXT NOT NULL,
  session_pk        INTEGER NOT NULL REFERENCES session(pk) ON DELETE CASCADE,
  version           TEXT NOT NULL,
  PRIMARY KEY (session_pk, name)
) STRICT, WITHOUT ROWID;

-- The shared publication proves precisely these rules. The session columns
-- also require the old session publication. Unproven results stay absent.
WITH rules(name, version) AS (
  VALUES ('counts','4'),('inputs','8'),('session_span','7'),('values','4'),
         ('title','1'),('live','3'),('work','2')
), publications AS (
  SELECT session_pk, name, version FROM previous_summary
  WHERE name IN ('command_norm','lineage','links','tool_counts','triage','tokens')
  UNION ALL
  SELECT p.session_pk, r.name, r.version
  FROM previous_summary p CROSS JOIN rules r
  WHERE p.name='ordered' AND p.version='ordered-de42fc3bf3d1812f'
    AND (r.name<>'inputs' OR EXISTS (
      SELECT 1 FROM previous_summary s WHERE s.session_pk=p.session_pk
        AND s.name='session' AND s.version='8'))
)
INSERT INTO summary_state(session_pk, name, version)
SELECT session_pk, name, version FROM publications ORDER BY session_pk, name;
DROP TABLE previous_summary;
