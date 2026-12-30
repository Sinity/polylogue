-- Keep the partial index of statements shown elsewhere or nowhere and
-- statements disagreeing with their local source. Of these, 1 can read
-- parent facts; 2 is shown elsewhere with a parent credited to that row's
-- own session. Its other sessions cannot supply a parent (statement::parent).
-- Only the old exceptions need visiting. The donor can differ from the
-- content statement, and sessions may have been named by an alias.
UPDATE message_parse AS p INDEXED BY message_parse_apart
SET apart=1
WHERE p.apart=2 AND NOT EXISTS (
    SELECT 1 FROM message m JOIN session s ON s.pk=m.session_pk
    LEFT JOIN message_route r ON r.message_pk=m.pk AND r.field_group='parent'
    JOIN message_parse donor ON donor.pk=coalesce(r.statement_pk,m.statement_pk)
    LEFT JOIN session_binding b ON b.alias=donor.session_id
    WHERE m.pk=p.message_pk AND m.parent_id IS NOT NULL AND m.copy_of IS NULL
      AND s.id=coalesce(b.session_id,donor.session_id)
);
