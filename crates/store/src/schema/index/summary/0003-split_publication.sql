-- Split the existing publication into its two unchanged results. This
-- stamp covered counts 4, inputs 1, session_span 7, values 4, title 1,
-- links 5, live 3 and work 2 with checkpoint encoding 1. Only that exact
-- set proves both stamps. Leave all other rows for ordinary catch-up.
-- The links fold had unit state. No checkpoint data needs conversion.
INSERT INTO summary_state(name, session_pk, version)
SELECT 'links', session_pk, '5' FROM summary_state
WHERE name='ordered' AND version='ordered-cd128ab3d2323263'
ON CONFLICT(name, session_pk) DO UPDATE SET version=excluded.version;

UPDATE summary_state SET version='ordered-de42fc3bf3d1812f'
WHERE name='ordered' AND version='ordered-cd128ab3d2323263';
