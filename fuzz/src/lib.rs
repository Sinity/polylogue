//! Fuzz targets: arbitrary bytes given to import, the reference parser or
//! the command line never panic, and a refusal is an error value. The
//! targets in `fuzz_targets/` call these; `seeds/<target>/` holds their
//! starting inputs, which the ordinary tests replay.
#[cfg(feature = "import_bytes")]
use polylogue_engine::{Config, Engine};
#[cfg(feature = "import_bytes")]
use polylogue_model::{Cause, HasCause};
#[cfg(feature = "import_bytes")]
use polylogue_store::Archive;

#[cfg(feature = "import_bytes")]
/// The file names an import input is given, chosen by its first byte: the
/// places the golden cases' inputs live (`examples/sources/*/*/path`) and
/// an export package.
const NAMES: &[&str] = &[
    ".local/state/polylogue/drive/ai-studio/branching_session.json",
    "work/project/.aider.llm.history",
    ".gemini/antigravity-cli/brain/synthetic-cli/.system_generated/logs/transcript_full.jsonl",
    ".gemini/antigravity-cli/conversation_summaries.db.jsonl",
    "state/polylogue/antigravity/synthetic-clock.json",
    ".local/state/polylogue/browser-capture/chatgpt/fixture-50343e7ded1c.json",
    ".local/state/polylogue/browser-capture/chatgpt/empty.pfile",
    "Downloads/chatgpt-export/conversations.json",
    "Downloads/example.chatgpt-space.json",
    "Downloads/claude-export/conversations.json",
    ".claude/projects/p/s3/subagents/agent-acompact-5e.jsonl",
    "history.jsonl",
    "todos/synthetic.json",
    "Downloads/claude-export/design_chats/session.json",
    ".codex/sessions/2026/03/01/rollout-2026-03-01T10-00-00-019a0000-0000-7000-8000-000000000001.jsonl",
    "work/project/codex.json",
    "state_5.sqlite.jsonl",
    ".local/state/sinnix-llm/direct-llm-api-20261207.jsonl",
    "My Activity/Gemini Apps/MyActivity.html",
    ".gemini/tmp/h/chats/session-2026-08-01.json",
    "prod-grok-backend.json",
    ".grok/sessions/%2Fwork%2Fproject/synthetic/chat_history.jsonl",
    ".hermes/observability/nemo-relay/atof/events.jsonl",
    ".hermes/profiles/sample/sessions/session_s0.json",
    "polylogue/hooks/claude-code/synthetic.ndjson",
    ".config/io.datasette.llm/logs.db",
    "chat.json",
    "OpenRouter Chat 2026-10-27.json",
    "Downloads/otel/trace.json",
    ".pi/agent/sessions/--example--/2026-12-01T12-00-00-000Z_fixture.jsonl",
    "records.jsonl",
    "lookup.json",
    "native-assistant/example",
    "Downloads/export.zip",
];

#[cfg(feature = "import_bytes")]
/// The first byte names the file, the rest is its content, imported into a
/// new archive: recognition, every origin's parser and bundle import. A
/// parse that panics is reported as a bug, so a bug fails here too.
pub fn import_bytes(bytes: &[u8]) {
    let Some((&name, content)) = bytes.split_first() else {
        return;
    };
    let dir = tempfile::tempdir().expect("temporary directory");
    let path = dir
        .path()
        .join("input")
        .join(NAMES[usize::from(name) % NAMES.len()]);
    std::fs::create_dir_all(path.parent().expect("a named file has a parent"))
        .expect("input directory");
    std::fs::write(&path, content).expect("input file");
    let home = dir.path().join("home");
    std::fs::create_dir_all(&home).expect("home");
    let config = Config {
        clock: polylogue_model::WallClock::fixed(jiff::Timestamp::UNIX_EPOCH),
        roots: polylogue_engine::Roots::new(home),
        workers: 1,
        reader_memory_bytes: 32 << 20,
        bytes_in_flight: 1 << 20,
        machine: "fuzz-machine".into(),
        host: "fuzz".into(),
        chunk: 1 << 20,
        live_every: std::time::Duration::from_secs(2),
        capture_stall_after: polylogue_engine::STALLED_AFTER,
        replace_above: 1 << 30,
        captures: false,
    };
    let (archive, _lock) = Archive::open_or_create(&dir.path().join("archive")).expect("archive");
    let mut engine = Engine::new(config, archive).expect("engine");
    match engine.import(&[path]) {
        Ok(report) => {
            for failure in &report.work.errors {
                assert_ne!(failure.cause, Cause::Bug, "{failure:?}");
            }
            for refusal in &report.refused {
                assert_ne!(refusal.code, polylogue_model::Code::Internal, "{refusal:?}");
            }
        }
        Err(error) => assert_ne!(error.cause(), Cause::Bug, "{error}"),
    }
}

#[cfg(feature = "reference")]
/// Text through the reference parser: what parses prints and parses back
/// to an equal reference.
pub fn reference(bytes: &[u8]) {
    use polylogue_model::Reference;
    let Ok(text) = std::str::from_utf8(bytes) else {
        return;
    };
    if let Ok(reference) = Reference::parse(text) {
        let printed = reference.to_string();
        let again = Reference::parse(&printed)
            .unwrap_or_else(|error| panic!("{text:?} prints as {printed:?}: {error}"));
        assert_eq!(reference, again, "{text:?} prints as {printed:?}");
    }
}

#[cfg(feature = "line")]
/// Words (one per line, standard input after a NUL) through the command
/// line's parser: a request it makes prints as a command line that reads
/// back to the same request.
pub fn line(bytes: &[u8]) {
    if let Ok(text) = std::str::from_utf8(bytes) {
        polylogue::fuzz::line(text);
    }
}

#[cfg(test)]
mod tests;
