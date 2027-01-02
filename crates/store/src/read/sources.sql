WITH walked AS (
  SELECT value ->> 'name' AS name, json_group_array(json(value)) AS roots,
         sum(value ->> 'unrecognized') AS unrecognized,
         sum(value ->> 'unstored') AS unstored, max(value ->> 'at_ms') AS at,
         min(value ->> 'status' = 'absent') AS absent,
         max(value ->> 'status' = 'unavailable') AS unreadable,
         max(value ->> 'status' = 'incomplete') AS incomplete,
         max(value ->> '$.watch[0]') AS watch
    FROM json_each({walks}) GROUP BY value ->> 'name'
), stored AS (
  SELECT format AS name, sum(chains) AS files, sum(stored) AS bytes,
         sum(iif(failure <> '', chains, 0)) AS failed
    FROM main.chain_total WHERE chains > 0 GROUP BY format
), names AS (
  SELECT name FROM walked UNION SELECT name FROM stored
  UNION SELECT origin FROM main.session_totals WHERE transcripts > 0
), facts AS MATERIALIZED (
  SELECT n.name, coalesce(t.transcripts,0) AS sessions, w.at AS walked,
         coalesce(w.roots,'[]') AS roots, coalesce(w.unrecognized,0) AS unrecognized,
         coalesce(c.files,0) AS files, coalesce(c.bytes,0) AS bytes,
         coalesce(c.failed,0) + coalesce(w.unstored,0) AS failed,
         (SELECT max(seen_at) FROM main.catch_up_order WHERE format=n.name) AS newest,
         (SELECT max(s.last_active_at) FROM main.session s INDEXED BY session_origin_activity
           WHERE s.origin=n.name AND s.has_transcript=1) AS newest_active,
         CASE WHEN w.unreadable THEN 'unreadable' WHEN w.absent THEN 'not_present'
              WHEN w.watch IS NOT NULL THEN w.watch
              WHEN w.incomplete THEN 'incomplete' END AS problem
    FROM names n LEFT JOIN walked w USING(name) LEFT JOIN stored c USING(name)
    LEFT JOIN main.session_totals t ON t.origin=n.name
)
-- A format that changed leaves the last hour that captured something without
-- one message: its records are refused, or file after file states an empty session.
-- One new session without messages is ordinary, and an origin of metadata
-- has no sessions of its own.
SELECT f.*, row_number() OVER (ORDER BY f.name) AS pk, CASE WHEN problem IS NOT NULL THEN problem
    -- A refusal only matters here if this origin has sessions. Metadata
    -- can describe many sessions of other origins. The ID prefix is the
    -- origin (insert_session), even for a session without a transcript.
    WHEN (f.sessions > 0 OR EXISTS (
      SELECT 1 FROM main.session WHERE id >= f.name || ':' AND id < f.name || ';'
    )) AND NOT EXISTS (
      SELECT 1 FROM main.catch_up_order a CROSS JOIN main.input_key k ON k.id=a.input
      CROSS JOIN main.message_parse m ON m.input_pk=k.pk
      WHERE a.format=f.name AND a.seen_at > f.newest - 3600000
    ) AND (
      SELECT coalesce(sum(refused), 0) > 0 AND (f.sessions > 0 OR count(stated) > 0)
          OR count(DISTINCT stated) >= 5 FROM (
        -- One input can state thousands of sessions. Only its first
        -- matching session matters, and a refusal belongs to the chain.
        SELECT p.unreadable AS refused, CASE WHEN EXISTS (
          SELECT 1 FROM main.session_parse s CROSS JOIN main.session t ON t.id=s.session_id
          WHERE s.input_pk=k.pk AND s.chain=p.chain AND t.origin=f.name
        ) THEN k.pk END AS stated
        FROM main.catch_up_order a CROSS JOIN main.input_key k ON k.id=a.input
        CROSS JOIN main.parse_state p ON p.input_pk=k.pk
        WHERE a.format=f.name AND a.seen_at > f.newest - 3600000)
    ) THEN 'no_messages' END AS reason FROM facts f
