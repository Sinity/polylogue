WITH walked AS (
  SELECT value ->> 'name' AS name, json_group_array(json(value)) AS roots,
         sum(value ->> 'unrecognized') AS unrecognized,
         min(value ->> 'status' = 'absent') AS absent,
         max(value ->> 'status' = 'unavailable') AS denied,
         max(value ->> 'status' = 'incomplete') AS incomplete,
         max(value ->> '$.watch[0]') AS watch
    FROM json_each({walks}) GROUP BY value ->> 'name'
), stored AS (
  SELECT format AS name, sum(chains) AS files, sum(stored) AS bytes,
         max(failure <> '') AS failed
    FROM main.chain_total WHERE chains > 0 GROUP BY format
), names AS (
  SELECT name FROM walked UNION SELECT name FROM stored
  UNION SELECT origin FROM main.session_totals WHERE transcripts > 0
), facts AS MATERIALIZED (
  SELECT n.name, coalesce(t.transcripts,0) AS sessions,
         coalesce(w.roots,'[]') AS roots, coalesce(w.unrecognized,0) AS unrecognized,
         coalesce(c.files,0) AS files, coalesce(c.bytes,0) AS bytes,
         (SELECT max(seen_at) FROM main.catch_up_order WHERE format=n.name) AS newest,
         (SELECT max(s.last_active_at) FROM main.session s INDEXED BY session_origin_activity
           WHERE s.origin=n.name AND s.has_transcript=1) AS newest_active,
         CASE WHEN w.watch IS NOT NULL THEN w.watch
              WHEN w.denied THEN 'permission_denied' WHEN w.absent THEN 'not_present'
              WHEN w.incomplete THEN 'incomplete' WHEN c.failed THEN 'parse_failed' END AS problem
    FROM names n LEFT JOIN walked w USING(name) LEFT JOIN stored c USING(name)
    LEFT JOIN main.session_totals t ON t.origin=n.name
)
SELECT f.*, row_number() OVER (ORDER BY f.name) AS pk, CASE WHEN problem IS NOT NULL THEN problem
    WHEN newest IS NOT NULL AND EXISTS (
      SELECT 1 FROM main.catch_up_order a
      CROSS JOIN main.input_key k ON k.id=a.input
      CROSS JOIN main.parse_state p ON p.input_pk=k.pk
      WHERE a.format=f.name AND a.seen_at=f.newest AND p.state='parsed'
        AND p.waiting=0 AND p.parsed_length>0 AND p.latest_revision IS NOT NULL
        AND NOT EXISTS (SELECT 1 FROM main.side_file WHERE input=a.input)
        -- A metadata input can state sessions of another origin without
        -- holding their transcript (for example the Codex thread database).
        AND EXISTS (SELECT 1 FROM main.session_parse s
                    JOIN main.session t ON t.id=s.session_id
                    WHERE s.input_pk=k.pk AND s.chain=p.chain AND t.origin=f.name)
        AND NOT EXISTS (SELECT 1 FROM main.message_parse m WHERE m.input_pk=k.pk AND m.chain=p.chain)
    ) THEN 'no_messages' END AS reason FROM facts f
