use super::*;
use polylogue_model::missing::MissingKind;
use polylogue_model::{Session, SessionId, SessionKind};
use polylogue_sources::Output;
use polylogue_testkit::{ClaudeHome, claude_user};
use std::sync::mpsc::{Sender, channel};
use std::time::Duration;

fn import(engine: &mut Engine, path: &Path) -> ImportReport {
    engine
        .import_with_options(
            &[path.to_path_buf()],
            &ImportOptions {
                origin: Some("claude-code".into()),
                ..Default::default()
            },
        )
        .unwrap()
}

/// Add a real reading without requesting its derived values. This models work
/// left pending by an earlier writer, independently of the imported selection.
/// The summary worker runs after every commit: the caller holds it first.
fn unrelated_reading(engine: &Engine, home: &ClaudeHome) {
    let output = Output {
        sessions: vec![Session::new(
            SessionId::parse("claude-code:unrelated").unwrap(),
            SessionKind::Main,
        )],
        ..Output::default()
    };
    let mut batch = polylogue_store::fixture::writer::step(
        "unrelated-input",
        "claude-code",
        "/project/unrelated.jsonl",
        output,
        0,
        1,
    );
    // The parse is at this build's parser version and reaches the stored
    // length: catch-up finds nothing pending in it.
    let version = polylogue_sources::origin::by_name("claude-code")
        .unwrap()
        .parse_version();
    for part in &mut batch.parse {
        part.parse_version.clone_from(&version);
        part.at_end = true;
    }
    let mut raw = batch.clone();
    raw.parse.clear();
    let prepared = engine.archive.prepare_bytes(&b"r\n"[..]).unwrap();
    let stored = engine.writer.store_bytes(prepared, raw).unwrap();
    batch.change = polylogue_store::Change::Reparse {
        chain: stored.chain,
    };
    batch.observation = None;
    engine.writer.send(batch).unwrap();
    let report = engine.writer.flush_rows().unwrap();
    assert!(report.errors.is_empty(), "{report:?}");
    // Its summary is pending while the index fills.
    assert_eq!(home.count("SELECT COUNT(*) AS n FROM summary_pending"), 1);
}

/// Observe whether the caller returned while the derive step was held. Always
/// release it, so the old blocking behaviour fails an annotation instead of
/// leaving the test's engine waiting forever.
fn held_derivation(engine: &Engine) -> (Sender<()>, std::thread::JoinHandle<bool>) {
    let pause = engine.writer.pause_summary_for_test();
    let (returned, receive) = channel();
    let held = std::thread::spawn(move || {
        pause.wait().expect("derivation reached its computed step");
        let returned_while_held = receive.recv_timeout(Duration::from_secs(1)).is_ok();
        pause.release();
        returned_while_held
    });
    (returned, held)
}

/// Whether some session's details are still to be computed.
fn details_pending(home: &ClaudeHome) -> bool {
    home.read(|reader| reader.missing(&[], None))
        .iter()
        .any(|item| item.kind == MissingKind::SessionDetails)
}

#[test]
fn unchanged_import_returns_while_unrelated_derivation_is_held_and_wakes_it() {
    let home = ClaudeHome::new();
    let path = home.dir.path().join("selected.jsonl");
    let original = claude_user("one", "selected", "kept original");
    std::fs::write(&path, &original).unwrap();
    let (mut engine, _lock) = engine(&home, 4096);
    let initial = import(&mut engine, &path);
    assert!(initial.work.errors.is_empty(), "{initial:?}");
    assert!(!details_pending(&home));
    let commits = engine.writer.completion_commits();
    let (returned, held) = held_derivation(&engine);
    unrelated_reading(&engine, &home);
    let revisions = home.count("SELECT COUNT(*) AS n FROM inputs.revision");
    let blobs = home.count("SELECT COUNT(*) AS n FROM inputs.blob");

    let repeat = import(&mut engine, &path);
    // The step remains held while the caller sees the durable pending state,
    // once past the quiet interval that keeps a growing input from counting.
    rusqlite::Connection::open(home.index_db())
        .unwrap()
        .execute(
            "UPDATE summary_pending SET observed_at = -1,
                   waiting_since = CASE WHEN waiting_since IS NULL THEN NULL ELSE -1 END",
            [],
        )
        .unwrap();
    let pending = details_pending(&home);
    returned.send(()).expect("derivation still held");
    assert!(
        held.join().unwrap(),
        "unchanged import waited for derivation"
    );
    assert!(repeat.work.errors.is_empty(), "{repeat:?}");
    assert_eq!(repeat.already_stored, [path]);
    assert!(repeat.imported.is_empty(), "{repeat:?}");
    assert!(repeat.work.summaries_pending, "{repeat:?}");
    assert_eq!(repeat.work.inputs_seen, 0, "{repeat:?}");
    assert_eq!(repeat.work.bytes_read, 0, "{repeat:?}");
    assert_eq!(repeat.work.bytes_stored, 0, "{repeat:?}");
    assert_eq!(repeat.work.sessions_summarized, 0, "{repeat:?}");
    assert!(pending);
    assert_eq!(
        home.count("SELECT COUNT(*) AS n FROM inputs.revision"),
        revisions
    );
    assert_eq!(home.count("SELECT COUNT(*) AS n FROM inputs.blob"), blobs);
    assert_eq!(home.texts("selected"), ["kept original"]);

    // No further import, flush or derive request: the import's ordinary wake
    // must finish the queued work and clear its durable marks.
    let deadline = Instant::now() + Duration::from_secs(5);
    while details_pending(&home) {
        commits
            .recv_timeout(deadline.saturating_duration_since(Instant::now()))
            .expect("background derivation committed");
    }
    assert_eq!(home.count("SELECT COUNT(*) AS n FROM summary_pending"), 0);
    let current = import(&mut engine, &repeat.already_stored[0]);
    assert!(!current.work.summaries_pending, "{current:?}");
}

/// The summary worker runs after every commit, so an unrelated step can be in
/// progress when an import asks for its own sessions' summaries. A reader's
/// request is answered before the next session of the pass in progress
/// (`store/src/writer/summary_thread.rs`): the import waits for at most that
/// step, then gets its summaries, and does not wait for the rest of the
/// unrelated work.
#[test]
fn changed_import_finishes_its_summaries_after_an_unrelated_wave_in_progress() {
    let home = ClaudeHome::new();
    let path = home.dir.path().join("selected.jsonl");
    let first = claude_user("one", "selected", "first");
    std::fs::write(&path, &first).unwrap();
    let (mut engine, _lock) = engine(&home, 4096);
    let initial = import(&mut engine, &path);
    assert!(initial.work.errors.is_empty(), "{initial:?}");
    // A background pass can defer a fresh reading until it settles.
    // Start the pass explicitly and hold its computation until the new
    // import publishes content, so the two really do overlap.
    let pause = engine.writer.pause_summary_for_test();
    unrelated_reading(&engine, &home);
    let writer = engine.writer.sender();
    let wave = std::thread::spawn(move || writer.summarize());
    pause.wait().expect("derivation reached its computed step");
    let commits = engine.writer.content_and_authored_commits();
    let slow_wave = std::thread::spawn(move || {
        let published = commits.recv_timeout(Duration::from_secs(5));
        pause.release();
        published.expect("import published content during the unrelated wave");
    });
    let first_input = polylogue_model::BlobHash::of(first.as_bytes()).to_string();
    let changed_bytes = first + &claude_user("two", "selected", "second");
    let second_input = polylogue_model::BlobHash::of(changed_bytes.as_bytes()).to_string();
    std::fs::write(&path, &changed_bytes).unwrap();
    let changed = import(&mut engine, &path);
    slow_wave.join().unwrap();
    wave.join().unwrap().unwrap();
    assert!(changed.work.errors.is_empty(), "{changed:?}");
    assert_eq!(
        changed.work.bytes_read,
        changed_bytes.len() as u64,
        "{changed:?}"
    );
    // The second file supplies a new message and restates the first. Equal
    // bodies select the lexically first input, even if it arrived later.
    // Moving the source rewrites that row without adding another message.
    let winner = std::cmp::min(&first_input, &second_input);
    let owners = home.read(|reader| {
        reader.query(
            "SELECT m.id,i.id AS source FROM message m
         JOIN message_parse p ON p.pk=m.statement_pk JOIN input_key i ON i.pk=p.input_pk
         ORDER BY m.id",
            &[],
        )
    });
    assert_eq!(
        owners,
        [
            serde_json::json!({"id":"claude-code:one","source":winner}),
            serde_json::json!({"id":"claude-code:two","source":second_input}),
        ]
    );
    assert_eq!(
        home.count("SELECT count(*) AS n FROM message_parse WHERE message_pk IS NOT NULL"),
        3
    );
    assert_eq!(
        changed.work.messages_written,
        1 + u64::from(winner != &first_input),
        "{changed:?}"
    );
    assert_eq!(changed.readable, crate::Readable::Now);
    // The import's own session is summarized when it returns.
    assert_eq!(
        home.count(
            "SELECT COUNT(*) AS n FROM summary_pending d JOIN session s ON s.pk = d.session_pk
             WHERE s.id = 'claude-code:selected'"
        ),
        0
    );
    assert_eq!(home.texts("selected"), ["first", "second"]);
}
