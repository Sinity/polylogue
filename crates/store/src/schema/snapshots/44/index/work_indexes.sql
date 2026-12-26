-- Only calls that did work and spans that used the starting directory
-- contribute to worked membership. Keep the call time for as-of lookup.
CREATE INDEX session_place_worked ON session_place(session_pk, directory, at, calls)
  WHERE calls > 0;
CREATE INDEX work_span_start ON work_span(session_pk, basis)
  WHERE basis = 'start';

-- The repository comparison reads only wall time and the inputs to
-- pricing. Keep them in session order without fixing a price catalog.
CREATE INDEX session_wall ON session_timing(session_pk, wall_ms);
CREATE INDEX session_pricing ON session_tokens(
  session_pk, state, model, day, input, output, cache_read, cache_write,
  reasoning, cache_write_long, service_tier, speed, prompt_band
);
