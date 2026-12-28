SELECT e.delivery
FROM authored.delivery_event e INDEXED BY delivery_event_commit_number
CROSS JOIN authored.delivery d ON d.id = e.delivery
WHERE e.commit_number > ?1 AND e.outcome = 'not_sent'
  AND d.event IN ('session_brief', 'search_brief')
