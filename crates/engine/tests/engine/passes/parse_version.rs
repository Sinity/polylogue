use super::*;

#[test]
fn changed_reading_replaces_its_chains_and_the_next_pass_is_quiet() {
    let w = ClaudeHome::new();
    w.append(
        "main.jsonl",
        &(user("one", "main", "first") + &assistant("two", "main", "second")),
    );
    let (mut engine, lock) = w.engine(64);
    assert!(engine.run_until_idle().unwrap().errors.is_empty());
    let before = w
        .reads()
        .reader()
        .unwrap()
        .messages(
            &polylogue_model::SessionId::parse("claude-code:main").unwrap(),
            false,
        )
        .unwrap();
    drop(engine);
    drop(lock);
    let (archive, lock) = Archive::open_or_create(&w.root).unwrap();
    let (chains, bytes) = polylogue_store::fixture::older_parse(&archive, "claude-code").unwrap();
    assert_eq!(chains, 1);
    assert!(bytes > 0);
    let config = w.config(64);
    let mut engine = Engine::new(config, archive).unwrap();
    let pass = engine.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{pass:?}");
    assert!(pass.bytes_read > 0);
    assert_eq!(
        w.reads()
            .reader()
            .unwrap()
            .messages(
                &polylogue_model::SessionId::parse("claude-code:main").unwrap(),
                false
            )
            .unwrap(),
        before
    );
    let quiet = engine.run_until_idle().unwrap();
    assert!(quiet.errors.is_empty());
    assert_eq!(quiet.bytes_read, 0);
    drop(engine);
    drop(lock);
}

fn chain_of(w: &ClaudeHome, name: &str) -> (String, i64, polylogue_model::chain::ChainState) {
    let reads = w.reads();
    let reader = reads.reader().unwrap();
    let known = reader
        .known_watched_input_at("test-machine", w.file(name).as_os_str().as_encoded_bytes())
        .unwrap()
        .unwrap();
    let chain = known.chain.unwrap();
    let state = reader.chain_state(&known.input_id, chain).unwrap();
    (known.input_id, chain, state)
}

/// A file whose last record is still being written is parsed again under
/// a new parser version like any other: the new parse ends at its last
/// complete record with the suffix waiting, and goes on when the record
/// is completed.
#[test]
fn a_chain_with_an_incomplete_last_record_is_parsed_again_under_a_new_version() {
    use polylogue_model::chain::ChainState;
    let w = ClaudeHome::new();
    let first = user("one", "tail", "first");
    let second = assistant("two", "tail", "second");
    let cut = second.len() / 2;
    w.append("tail.jsonl", &(first.clone() + &second[..cut]));
    let (mut engine, _lock) = w.engine(64 << 20);
    assert!(engine.run_until_idle().unwrap().errors.is_empty());
    polylogue_store::fixture::older_parse(&engine.archive, "claude-code").unwrap();

    let again = engine.run_until_idle().unwrap();
    assert!(again.errors.is_empty(), "{:?}", again.errors);
    let version = polylogue_sources::origin::by_name("claude-code")
        .unwrap()
        .parse_version();
    let (_, _, state) = chain_of(&w, "tail.jsonl");
    let ChainState::Parsed {
        version: parsed_under,
        parsed_to,
        seen_to,
        ..
    } = state
    else {
        panic!("{state:?}");
    };
    assert_eq!(parsed_under, version);
    assert_eq!(parsed_to, first.len() as u64);
    assert_eq!(seen_to, (first.len() + cut) as u64);
    assert_eq!(w.texts("tail"), ["first"]);
    assert_eq!(engine.run_until_idle().unwrap().bytes_read, 0);

    w.append("tail.jsonl", &second[cut..]);
    assert!(engine.run_until_idle().unwrap().errors.is_empty());
    assert_eq!(w.texts("tail"), ["first", "second"]);
}

/// A parse under a new parser version that fails for the chain's bytes
/// leaves the chain failed at that version, with the reason: it is not
/// read again until its bytes or the parser change.
#[test]
fn a_parse_under_a_new_version_that_fails_is_the_chains_state() {
    use polylogue_model::chain::ChainState;
    use polylogue_store::fault::{self, Action};
    fault::clear();
    let w = ClaudeHome::new();
    w.append("fails.jsonl", &user("one", "fails", "first"));
    let (mut engine, _lock) = w.engine(64 << 20);
    assert!(engine.run_until_idle().unwrap().errors.is_empty());
    polylogue_store::fixture::older_parse(&engine.archive, "claude-code").unwrap();

    fault::arm("parse", "fails.jsonl", Action::Panic, 0, 1);
    let failed = engine.run_until_idle().unwrap();
    assert_eq!(failed.errors.len(), 1, "{:?}", failed.errors);
    fault::clear();
    let version = polylogue_sources::origin::by_name("claude-code")
        .unwrap()
        .parse_version();
    let (_, _, state) = chain_of(&w, "fails.jsonl");
    let ChainState::Failed {
        version: failed_under,
        failure,
        ..
    } = state
    else {
        panic!("{state:?}");
    };
    assert_eq!(failed_under, version);
    assert!(failure.detail.contains("injected panic"), "{failure:?}");
    // Nothing is armed now, and the chain is still not read again.
    let quiet = engine.run_until_idle().unwrap();
    assert!(quiet.errors.is_empty(), "{:?}", quiet.errors);
    assert_eq!(quiet.bytes_read, 0);
}

/// A loop run until idle that is asked for a new index ends once that
/// index serves, having reported its work once or twice, not once a turn.
#[test]
fn a_loop_run_until_idle_ends_once_its_new_index_serves() {
    use polylogue_engine::{Lifetime, LoopMsg, SharedLoopStatus};
    use polylogue_store::fault::{self, Action};
    fault::clear();
    let w = ClaudeHome::new();
    w.append("main.jsonl", &user("one", "main", "first"));
    // A file whose parse fails is failed in the new index as in the old.
    w.append("broken.jsonl", &user("b1", "broken", "fails"));
    fault::arm("parse", "broken.jsonl", Action::Panic, 0, u32::MAX);
    let rollouts = w.home.join(".codex/sessions/2026/03/01");
    fs::create_dir_all(&rollouts).unwrap();
    fs::write(
        rollouts.join("rollout-2026-03-01T10-00-00-019a0000-0000-7000-8000-000000000001.jsonl"),
        polylogue_testkit::codex::observations("019a0000-0000-7000-8000-000000000001"),
    )
    .unwrap();
    let (mut engine, _lock) = w.engine(64 << 20);
    assert_eq!(engine.run_until_idle().unwrap().errors.len(), 1);
    w.append("main.jsonl", &assistant("two", "main", "second"));
    // The serving index holds a chain whose parse failed in passing: the
    // new index parses it, and nothing of the earlier failure is left.
    fault::arm("parse", "main.jsonl", Action::Fail, 0, 1);
    assert_eq!(engine.run_until_idle().unwrap().errors.len(), 1);

    // Twice: the second is built beside an index that was itself new.
    for _ in 0..2 {
        let (tx, rx) = crossbeam_channel::unbounded();
        let status = std::sync::Arc::new(SharedLoopStatus::default());
        let (reply, answer) = std::sync::mpsc::sync_channel(1);
        tx.send(LoopMsg::NewIndex {
            parent: None,
            reply,
        })
        .unwrap();
        let summary = engine
            .run(tx, rx, &status, Lifetime::UntilIdle, || {})
            .unwrap();
        assert!(summary.work.errors.is_empty(), "{:?}", summary.work.errors);
        answer.try_recv().unwrap().unwrap();
        assert!(summary.times_idle <= 4, "{}", summary.times_idle);
    }
    assert_eq!(w.texts("main"), ["first", "second"]);
    assert_eq!(engine.run_until_idle().unwrap().bytes_read, 0);
    fault::clear();
}

/// Marks every stored parse as made by another parser version, as a
/// request to parse again does (`dev reparse` writes a version no parser
/// has).
fn another_version(root: &Path) {
    let index =
        rusqlite::Connection::open(polylogue_store::paths::HomePaths::of(root).index_db()).unwrap();
    let marked = index
        .execute("UPDATE parse_state SET parser_version = 'older parse'", [])
        .unwrap();
    assert!(marked > 0, "no chain has a parse");
}

/// The chains that wait to be parsed under the current parser versions.
fn waiting(root: &Path) -> Vec<(String, i64, String)> {
    let versions: Vec<(String, String)> = polylogue_sources::origin::ORIGINS
        .iter()
        .map(|origin| (origin.name.to_owned(), origin.parse_version()))
        .collect();
    let reads = ReadPool::observe(&polylogue_store::paths::HomePaths::of(root)).unwrap();
    let reader = reads.reader().unwrap();
    let inputs = reader.pending_at_start(&versions).unwrap().unwrap();
    let inputs: Vec<&str> = inputs.iter().map(String::as_str).collect();
    reader
        .pending_chains_for(&inputs, &versions)
        .unwrap()
        .into_iter()
        .map(|chain| (chain.input, chain.chain, chain.format))
        .collect()
}

/// With every parse marked as another version's, each chain waits; after
/// one pass at the current versions none does, none keeps the other
/// version, and nothing was lost from what is read.
fn every_chain_takes_the_new_version(
    root: &Path,
    kinds: &[&str],
    engine: impl Fn() -> (Engine, polylogue_store::ArchiveLock),
) {
    let rows = |sql: &str| {
        ReadPool::observe(&polylogue_store::paths::HomePaths::of(root))
            .unwrap()
            .reader()
            .unwrap()
            .query(sql, &[])
            .unwrap()
    };
    let read = "SELECT (SELECT count(*) FROM session) AS sessions, \
                (SELECT count(*) FROM message) AS messages";
    let before = rows(read);
    assert_eq!(waiting(root), [], "chains waited before any was marked");
    another_version(root);
    let marked = waiting(root);
    for kind in kinds {
        assert!(
            marked.iter().any(|(.., format)| format == kind),
            "no {kind} chain waits: {marked:?}"
        );
    }
    let (mut engine, _lock) = engine();
    let pass = engine.run_until_idle().unwrap();
    let old = rows(
        "SELECT i.origin, p.chain, p.state, p.parser_version FROM parse_state p \
         JOIN input_key i ON i.pk = p.input_pk WHERE p.parser_version = 'older parse'",
    );
    assert!(
        old.is_empty(),
        "chains kept the other version: {old:?}\nerrors: {:?}",
        pass.errors
    );
    assert_eq!(waiting(root), [], "chains still wait after one pass");
    assert_eq!(rows(read), before);
}

/// An imported AI Studio prompt.
#[test]
fn an_imported_ai_studio_export_takes_a_new_parser_version() {
    let w = ClaudeHome::new();
    let path = w.dir.path().join("Chat.json");
    fs::write(
        &path,
        serde_json::to_vec(&serde_json::json!({
            "runSettings": {"model": "models/test"},
            "systemInstruction": {"text": "Be brief"},
            "chunkedPrompt": {"chunks": [
                {"role":"user", "id":"ask", "text":"question"},
                {"role":"model", "id":"reply", "text":"answer", "tokenCount":3}
            ]}
        }))
        .unwrap(),
    )
    .unwrap();
    {
        let (mut engine, _lock) = w.engine(64 << 20);
        let imported = engine.import(std::slice::from_ref(&path)).unwrap();
        assert!(imported.work.errors.is_empty(), "{imported:?}");
    }
    every_chain_takes_the_new_version(&w.root, &["ai-studio"], || w.engine(64 << 20));
}

/// An imported OpenRouter room.
#[test]
fn an_imported_openrouter_export_takes_a_new_parser_version() {
    let w = ClaudeHome::new();
    let path = w.dir.path().join("OpenRouter Chat example.json");
    fs::write(
        &path,
        r#"{"version":"example","messages":{
            "first":{"id":"m-kept","type":"user","content":"First","createdAt":"2026-01-01T00:00:00Z"},
            "second":{"id":"z-after","type":"assistant","characterId":"char","parentMessageId":"m-kept",
                "content":"Second","createdAt":"2026-01-02T00:00:00Z"}},
            "title":"A room","characters":{"char":{"model":"example-model"}}}"#,
    )
    .unwrap();
    {
        let (mut engine, _lock) = w.engine(64 << 20);
        let imported = engine.import(std::slice::from_ref(&path)).unwrap();
        assert!(imported.work.errors.is_empty(), "{imported:?}");
    }
    every_chain_takes_the_new_version(&w.root, &["openrouter"], || w.engine(64 << 20));
}

/// The example set's exports of claude.ai and ChatGPT and its delivered
/// records, beside its watched transcripts and side files.
#[test]
fn imported_chat_exports_take_a_new_parser_version() {
    use polylogue_testkit::{Morrow, MorrowSet};
    let m = Morrow::build(MorrowSet::Main);
    every_chain_takes_the_new_version(&m.root, &["claude-ai", "chatgpt", "claude-code"], || {
        m.engine()
    });
}

/// A tool's database, stored as a dump of its rows.
#[test]
fn a_tool_database_takes_a_new_parser_version() {
    let w = ClaudeHome::new();
    super::hermes_state::tool_database(&w.home.join(".hermes/state.db"), "native-id", "Question");
    {
        let (mut engine, _lock) = w.engine(64 << 20);
        let pass = engine.run_until_idle().unwrap();
        assert!(pass.errors.is_empty(), "{:?}", pass.errors);
    }
    every_chain_takes_the_new_version(&w.root, &["hermes"], || w.engine(64 << 20));
}

/// An input whose recorded path no parser of its origin reads: its chain
/// is refused, and the refusal is of the current parser version.
#[test]
fn a_refused_input_takes_a_new_parser_version() {
    use polylogue_store::fixture::writer::{SourceStep, WriterArchive, seen};
    let w = ClaudeHome::new();
    // A stored input can still have a suffix outside all current and
    // historical hook-spool layouts.
    WriterArchive::at(&w.root).store_step(SourceStep {
        input: "hook-spool:earlier-layout",
        format: "hook-spool",
        change: polylogue_store::Change::First,
        observation: Some(seen("test-machine", "/home/op/spool/events.txt", 1_000)),
        bytes: b"{\"event_id\":\"e1\"}\n",
        length: 18,
    });
    {
        let (mut engine, _lock) = w.engine(64 << 20);
        engine.run_until_idle().unwrap();
    }
    let states = ReadPool::observe(&polylogue_store::paths::HomePaths::of(&w.root))
        .unwrap()
        .reader()
        .unwrap()
        .query("SELECT state FROM parse_state", &[])
        .unwrap();
    assert!(
        states.iter().any(|row| row["state"] == "failed"),
        "the input was not refused: {states:?}"
    );
    every_chain_takes_the_new_version(&w.root, &["hook-spool"], || w.engine(64 << 20));
}

#[test]
fn blank_codex_names_leave_the_previous_title_across_append_restart_and_replacement() {
    use std::io::Write as _;

    for split in [false, true] {
        let home = ClaudeHome::new();
        let dir = home.home.join(".codex");
        fs::create_dir_all(&dir).unwrap();
        let mut file = fs::File::create(dir.join("session_index.jsonl")).unwrap();
        let name = |value: &str| serde_json::json!({"id":"thread", "thread_name":value});
        let check = |engine: &mut Engine, expected: &str| {
            let pass = engine.run_until_idle().unwrap();
            assert!(pass.errors.is_empty(), "{pass:?}");
            let titles =
                home.read(|r| r.query("SELECT title FROM session WHERE id='codex:thread'", &[]));
            assert_eq!(titles, [serde_json::json!({"title":expected})]);
        };

        writeln!(file, "{}", name("Alpha")).unwrap();
        if split {
            let (mut engine, _lock) = home.engine(4096);
            check(&mut engine, "Alpha");
            assert_eq!(home.count("SELECT count(*) AS n FROM parser_checkpoint"), 1);
        }
        writeln!(file, "{}", name("  \t ")).unwrap();
        let (mut engine, _lock) = home.engine(4096);
        check(&mut engine, "Alpha");
        let (chains, _) = polylogue_store::fixture::older_parse(&engine.archive, "codex").unwrap();
        assert_eq!(chains, 1);
        check(&mut engine, "Alpha");
        writeln!(file, "{}", name("Beta")).unwrap();
        check(&mut engine, "Beta");
    }
}

/// Transcripts parsed under the version before the current one take the
/// current one at the index's open, without their originals being read.
#[test]
fn claude_transcripts_of_the_version_before_are_not_read_again() {
    let w = ClaudeHome::new();
    w.append(
        "s1.jsonl",
        &(user("u1", "s1", "hello") + &assistant("a1", "s1", "hi")),
    );
    let pass = |w: &ClaudeHome| {
        let (mut e, _lock) = w.engine(64 << 20);
        let pass = e.run_until_idle().unwrap();
        assert!(pass.errors.is_empty(), "{:?}", pass.errors);
        pass.bytes_read
    };
    assert_ne!(pass(&w), 0);
    {
        let (archive, _lock) = Archive::open_or_create(&w.root).unwrap();
        polylogue_store::fixture::parse_before_narrow_change(&archive, "claude-code").unwrap();
    }
    let older =
        "SELECT count(*) AS n FROM parse_state WHERE parser_version LIKE '%claude-code=14%'";
    assert_eq!(w.count(older), 1);
    assert_eq!(pass(&w), 0);
    assert_eq!(w.count(older), 0);
}

/// A transcript that holds records copied out of a cloud session was read as
/// one local session by the version before. It is read again, and nothing
/// else is: a local session can have a page of its own.
#[test]
fn only_a_transcript_with_copied_records_is_read_again() {
    let w = ClaudeHome::new();
    let page = |session: &str| {
        serde_json::json!({"type": "attachment", "uuid": format!("{session}-page"),
            "sessionId": session, "timestamp": "2026-01-01T00:00:00Z",
            "attachment": {"type": "remote_session_change",
                "url": format!("https://claude.ai/code/session_01Synthetic{session}")}})
    };
    let copied = |record: &str| {
        let mut record: serde_json::Value = serde_json::from_str(record).unwrap();
        record["remoteSourced"] = true.into();
        format!("{record}\n")
    };
    w.append(
        "local.jsonl",
        &(user("l1", "local", "hello") + &format!("{}\n", page("local"))),
    );
    let copy = copied(&user("c1", "copy", "asked in the cloud"))
        + &copied(&page("copy").to_string())
        + &assistant("c2", "copy", "said here");
    w.append("copy.jsonl", &copy);
    let pass = |w: &ClaudeHome| {
        let (mut e, _lock) = w.engine(64 << 20);
        let pass = e.run_until_idle().unwrap();
        assert!(pass.errors.is_empty(), "{:?}", pass.errors);
        pass.bytes_read
    };
    assert_ne!(pass(&w), 0);
    {
        use polylogue_store::fixture::{parse_before_narrow_change, unknown_before};
        let (archive, _lock) = Archive::open_or_create(&w.root).unwrap();
        for kind in ["user", "assistant"] {
            let unknown = ["/remoteSourced", "/requestSessionId"];
            unknown_before(&archive, "claude-code", kind, &unknown).unwrap();
        }
        parse_before_narrow_change(&archive, "claude-code").unwrap();
    }
    assert_eq!(pass(&w), copy.len() as u64);
    assert_eq!(pass(&w), 0);
    assert_eq!(
        w.count(
            "SELECT count(*) AS n FROM parse_state WHERE parser_version LIKE '%claude-code=14%'"
        ),
        0
    );
    assert_eq!(w.texts("local"), ["hello"]);
    assert_eq!(w.texts("copy"), ["said here"]);
    assert_eq!(w.texts("session_01Syntheticcopy"), ["asked in the cloud"]);
}
