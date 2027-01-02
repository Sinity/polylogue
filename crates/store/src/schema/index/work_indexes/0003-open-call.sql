-- Only named calls can change a stored unknown outcome to pending.
CREATE INDEX session_open_call ON session(json_extract(live_facts, '$.open_call.call_id'))
  WHERE json_extract(live_facts, '$.open_call.call_id') IS NOT NULL;
