-- An imported Claude transcript's supplied filename is not a native
-- session name. Its file-only records need the new ownership rule.
UPDATE parse_state SET force_reparse = 1
WHERE input_pk IN (SELECT pk FROM input_key WHERE origin = 'claude-code' AND route = 'copy');

-- Restate the chain that joined a later record to its response when a
-- different chain shows that record as its own message in the same child.
-- Ordinary composition checks the actual blocks before marking a repeat.
UPDATE parse_state SET force_reparse = 1
WHERE (input_pk, chain) IN (
    SELECT a.input_pk, a.chain
    FROM session s
    CROSS JOIN message part ON part.session_pk = s.pk
    CROSS JOIN message_alias a ON a.name = part.id
    CROSS JOIN message whole ON whole.id = a.target AND whole.session_pk = s.pk
    CROSS JOIN message_parse p ON p.pk = part.statement_pk
    CROSS JOIN message_parse w ON w.pk = whole.statement_pk
    WHERE s.origin = 'claude-code' AND s.kind = 'subagent'
      AND (p.input_pk, p.chain) <> (a.input_pk, a.chain)
      AND p.response_key = w.response_key
      AND EXISTS (
          SELECT 1 FROM message_parse witness
          WHERE witness.message_id = a.target AND witness.input_pk = a.input_pk
            AND witness.chain = a.chain AND witness.session_id = s.id
            AND witness.response_key = p.response_key
      )
);
