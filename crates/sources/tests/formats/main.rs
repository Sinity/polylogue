//! Parsers on bytes written in the test or kept as golden cases: the
//! format knowledge ported from the Python version's tests, and the
//! expected rows of every case under `examples/sources/`.

mod ai_studio_outcomes;
mod ai_studio_pairing;
mod attachment_direction;
mod chatgpt_export;
mod claude_code_wire;
mod codex_compaction;
mod codex_database_titles;
mod codex_rollout;
mod facts;
mod gemini_cli_tool_output;
mod golden;
mod growth;
mod hermes_exports;
mod mutations;
mod optional_numeric;
mod streaming_memory;
mod support;

mod hermes_trajectories;

mod fidelity;
