use super::*;
use polylogue_store::fault::{self, Action};

#[test]
fn a_failed_build_pass_keeps_already_flushed_archive_writes() {
    let home = ClaudeHome::new();
    let source = claude_user("one", "retained-write", "captured before the build");
    home.append("retained-write.jsonl", &source);
    let (mut engine, _lock) = open_engine(&home);
    engine.config.live_every = Duration::from_millis(1);
    let (tx, rx) = crossbeam_channel::unbounded();
    let status = Arc::new(SharedLoopStatus::default());
    fault::arm("index.build.loading", "", Action::Fail, 0, 1);
    let summary = engine.run(tx, rx, &status, Lifetime::UntilIdle, || {});
    fault::clear();
    let summary = summary.unwrap();
    assert!(
        summary.work.errors.iter().any(|error| {
            error
                .message
                .contains("injected fault at index.build.loading")
        }),
        "{summary:?}"
    );
    let work = summary.work.archive_write;
    assert_eq!(
        (
            work.blobs_prepared,
            work.decoded_bytes_prepared,
            work.blob_catalog_commits,
            work.capture_commits
        ),
        (1, source.len() as u64, 1, 1)
    );
    assert_eq!(home.texts("retained-write"), ["captured before the build"]);
}

/// The parse state a build left on the one Claude Code chain.
fn standing(engine: &Engine) -> Vec<(String, Option<String>)> {
    engine
        .reads
        .reader()
        .unwrap()
        .query(
            "SELECT CASE WHEN p.state='failed' AND p.failure_kind='refused' THEN 'refused' WHEN p.state='failed' THEN 'failed' WHEN p.waiting>0 THEN 'waiting' ELSE 'done' END AS status,p.failure_detail AS reason FROM parse_state p
             JOIN input_ref i ON i.pk=p.input_pk WHERE i.origin='claude-code'",
            &[],
        )
        .unwrap()
        .into_iter()
        .map(|row| {
            (
                row["status"].as_str().unwrap().to_owned(),
                row["reason"].as_str().map(str::to_owned),
            )
        })
        .collect()
}

/// An archive whose stored file `name` is due a reading by the next build.
fn stored_and_unbuilt(name: &str) -> ClaudeHome {
    let home = ClaudeHome::new();
    home.append(
        &format!("{name}.jsonl"),
        &claude_user("first", name, "first body"),
    );
    {
        let (mut engine, _lock) = crate::import::tests::engine(&home, 1 << 20);
        assert!(engine.run_pass().unwrap().errors.is_empty());
    }
    polylogue_testkit::delete_index(&home.root);
    home
}

/// A failure the chain's bytes did not cause (an injected I/O failure
/// while the build prepares the chain, which passes by itself) is never the
/// chain's failed parse state: the build leaves the chain out and reports
/// the failure, and the chain is read after the install
/// (docs/archive.md, field accounting and outcomes: parse state).
#[test]
fn a_store_failure_while_the_build_reads_a_chain_is_not_its_parse_failure() {
    let home = stored_and_unbuilt("busy-build");
    let path = home.file("busy-build.jsonl");
    let (mut engine, _lock) = crate::import::tests::engine(&home, 1 << 20);
    fault::clear();
    fault::arm("reparse.prepare", "", Action::Fail, 0, 1);
    let built = engine.run_pass().unwrap();
    fault::clear();
    assert_eq!(built.errors.len(), 1, "{:?}", built.errors);
    assert_eq!(
        built.errors[0].key(),
        (
            path.display().to_string().as_str(),
            polylogue_model::Cause::Transient,
            polylogue_model::Code::Io
        )
    );
    assert!(
        built.errors[0]
            .message
            .contains("injected fault at reparse.prepare"),
        "{:?}",
        built.errors
    );
    assert!(
        standing(&engine)
            .iter()
            .all(|(status, _)| status != "failed"),
        "{:?}",
        standing(&engine)
    );
    let retried = engine.run_pass().unwrap();
    assert!(retried.errors.is_empty(), "{:?}", retried.errors);
    assert_eq!(standing(&engine), [("done".to_owned(), None)]);
    assert_eq!(home.texts("busy-build"), ["first body"]);
}

/// A parser that panics while the build reads its chain fails that chain,
/// with the panic's message as the recorded reason.
#[test]
fn a_parser_panic_in_the_build_fails_the_chain_with_its_message() {
    let home = stored_and_unbuilt("panicking-build");
    let path = home.file("panicking-build.jsonl");
    let (mut engine, _lock) = crate::import::tests::engine(&home, 1 << 20);
    fault::clear();
    fault::arm("parse", "panicking-build", Action::Panic, 0, 1);
    let pass = engine.run_pass().unwrap();
    fault::clear();
    let reason = format!("panicked: injected panic at parse ({})", path.display());
    assert_eq!(
        standing(&engine),
        [("failed".to_owned(), Some(reason.clone()))]
    );
    assert_eq!(pass.errors.len(), 1, "{:?}", pass.errors);
    assert_eq!(
        (pass.errors[0].cause, pass.errors[0].code),
        (polylogue_model::Cause::Bug, polylogue_model::Code::Internal)
    );
    assert_eq!(pass.errors[0].message, reason);
}

/// Stops the engine while its loaded rows and assembly streams are sealed.
fn stop_after_load(home: &ClaudeHome) -> polylogue_store::archive::writer::Position {
    let (mut engine, lock) = crate::import::tests::engine(home, 1 << 20);
    engine.config.workers = 1;
    engine.config.reads_sources = false;
    let archive = engine.archive.clone();
    let position = engine.writer().archive().committed_position();
    fault::arm("index.build.after_load", "", Action::Hold, 0, 1);
    let build = std::thread::spawn(move || {
        let result = engine.build_index();
        drop(engine);
        drop(lock);
        result
    });
    let sealed = fault::wait_held_within(Duration::from_secs(30));
    archive.stop().cancel();
    fault::release();
    let stopped = build.join().unwrap();
    fault::clear();
    assert!(sealed, "{stopped:?}");
    assert!(matches!(stopped, Err(EngineError::Stopped)), "{stopped:?}");
    position
}

#[test]
fn a_sealed_load_skips_planning_while_new_commits_wait_for_the_installed_index() {
    let home = stored_and_unbuilt("retained");
    let cut = stop_after_load(&home);
    let (mut engine, _lock) = crate::import::tests::engine(&home, 1 << 20);
    engine.config.reads_sources = false;
    let late = home.file("late.jsonl");
    std::fs::write(&late, claude_user("late", "late", "after the cut")).unwrap();
    let import = engine
        .import_with_options(
            &[late],
            &crate::ImportOptions {
                origin: Some("claude-code".into()),
                ..Default::default()
            },
        )
        .unwrap();
    assert!(import.position > cut);
    assert!(matches!(
        import.readable,
        crate::Readable::AfterBuild { .. }
    ));

    fault::arm("read.chains_behind_index", "All:[", Action::Fail, 0, 1);
    fault::arm("index.build.loading", "", Action::Fail, 0, 1);
    fault::arm("parse", "", Action::Fail, 0, 1);
    let resumed = engine.build_index();
    fault::clear();
    let (pass, _) = resumed.unwrap();
    assert!(pass.errors.is_empty(), "{pass:?}");
    assert_eq!(pass.bytes_read, 0);
    assert_eq!(home.texts("retained"), ["first body"]);
    assert!(home.texts("late").is_empty());
    let caught_up = engine.run_pass().unwrap();
    assert!(caught_up.errors.is_empty(), "{caught_up:?}");
    assert_eq!(home.texts("late"), ["after the cut"]);
}

#[test]
fn a_damaged_parse_group_revokes_the_load_and_returns_to_planning() {
    let home = stored_and_unbuilt("damaged");
    stop_after_load(&home);
    let group = home
        .root
        .join("index-rebuild/parsed/group-00000000/group.json");
    std::fs::write(group, b"{}").unwrap();
    let (mut engine, _lock) = crate::import::tests::engine(&home, 1 << 20);
    engine.config.reads_sources = false;
    fault::arm("read.chains_behind_index", "All:[", Action::Record, 0, 10);
    let resumed = engine.build_index();
    let pages = fault::recorded("read.chains_behind_index");
    fault::clear();
    let (pass, _) = resumed.unwrap();
    assert_eq!(pages.len(), 1, "{pages:?}");
    assert!(pass.errors.is_empty(), "{pass:?}");
    assert!(pass.bytes_read > 0);
    assert_eq!(home.texts("damaged"), ["first body"]);
}

#[test]
fn a_sealed_load_with_an_outstanding_failure_still_records_its_receipt() {
    let home = stored_and_unbuilt("failed");
    fault::arm("parse", "failed.jsonl", Action::Panic, 0, 1);
    stop_after_load(&home);
    let (mut engine, _lock) = crate::import::tests::engine(&home, 1 << 20);
    engine.config.reads_sources = false;
    fault::arm("index.build.loading", "", Action::Fail, 0, 1);
    let resumed = engine.build_index();
    fault::clear();
    let (pass, _) = resumed.unwrap();
    let reason = format!(
        "panicked: injected panic at parse ({})",
        home.file("failed.jsonl").display()
    );
    assert_eq!(pass.errors.len(), 1, "{pass:?}");
    assert_eq!(pass.errors[0].message, reason);
    assert_eq!(pass.bytes_read, 0);
    assert_eq!(standing(&engine), [("failed".to_owned(), Some(reason))]);
}
