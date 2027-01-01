//! Parsing for every origin. Each origin is one declaration ([`OriginSpec`])
//! and one parser over bytes and carried state. Parsers do not open files or
//! databases; export deduplication calls the supplied first-session lookup,
//! backed by operation-scoped storage in the engine. The framework frames
//! records, accounts for every one of them,
//! reads timestamps and checks that every wire field is read or excluded
//! with a reason.

#[cfg(test)]
extern crate self as polylogue_sources;

pub mod ai_studio;
pub mod aider;
pub mod antigravity;
pub mod assistant;
pub(crate) mod atif;
pub mod browser_capture;
pub mod browser_file;
pub mod chain_names;
pub mod chatgpt;
pub(crate) mod chatgpt_space;
pub(crate) mod claude_ai;
pub mod claude_code;
pub mod cloud_session;
pub mod cloud_snapshot;
pub mod codex;
pub(crate) mod codex_cloud;
pub mod content_ids;
pub(crate) mod datasette_llm;
pub mod direct_llm_api;
pub mod document;
pub mod export;
pub mod fields;
pub(crate) mod gemini_app;
pub mod gemini_cli;
pub mod grok;
pub(crate) mod grok_cli;
pub mod harness_stream;
pub mod hermes;
pub mod hook_spool;
mod inline_bytes;
pub mod lines;
pub mod locations;
pub mod openai_chat;
pub mod openrouter;
pub mod origin;
pub(crate) mod otel_genai;
pub mod parse;
mod pi;
pub mod polylogue_bundle;
mod records;
pub mod repo_lookup;
pub mod row_dump;
pub mod schema;
pub mod session_references;
pub mod time;
mod tool_output;
pub(crate) mod tracelab;
mod walk;

pub use lines::Record;
pub use origin::{
    Arrival, Capture, Claim, InputIdentity, ORIGINS, OriginSpec, QuotaSource, Root, Support,
};
pub use parse::{
    BackgroundUpdate, DocumentParser, ExtractedBlob, MessageRow, Output, Parse, ParseError,
    ParseStep, Parser, run,
};
pub use polylogue_model::{RecordCounts, RecordOutcome};
pub use records::Records;
