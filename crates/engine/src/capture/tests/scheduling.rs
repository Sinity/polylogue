use super::*;
use polylogue_testkit::{ClaudeHome, claude_user};

pub(super) fn admit(
    capture: &mut Capture,
    path: &Path,
    origin: &str,
    ahead: bool,
    report: &mut Report,
) {
    let facts = FileFacts::of(&std::fs::metadata(path).unwrap());
    let found = FoundFile {
        path: path.to_owned(),
        origin: polylogue_sources::origin::by_name(origin).unwrap(),
    };
    if let Some(work) = capture.compare_file(&found, facts, ahead, report).unwrap() {
        report.inputs_changed += u64::from(capture.queue(work));
    }
}

pub(super) fn offer_one(capture: &mut Capture) -> (FileCapture, Rank) {
    let mut room = true;
    let mut offered = None;
    capture
        .dispatch_with(
            |_, _| Ok(std::mem::take(&mut room)),
            |work, rank| offered = Some((work, rank)),
        )
        .unwrap();
    offered.expect("one capture ready")
}

#[test]
fn scheduling_rechecks_changes_after_failure_in_changed_file_order() {
    let home = ClaudeHome::new();
    let (mut engine, _lock) = engine_of(&home);
    assert!(engine.run_until_idle().unwrap().errors.is_empty());
    let capture = &mut engine.capture;
    let mut report = Report::default();
    let [running, waiting, older, live] =
        ["running", "waiting", "older", "live"].map(|name| home.file(&format!("{name}.jsonl")));
    for (name, path) in [
        ("running", &running),
        ("waiting", &waiting),
        ("older", &older),
    ] {
        std::fs::write(path, claude_user("first", name, "first")).unwrap();
        admit(capture, path, "claude-code", false, &mut report);
    }
    let (work, rank) = offer_one(capture);
    assert_eq!(
        (work.path.as_path(), rank),
        (running.as_path(), Rank::New(0))
    );

    for (name, path) in [("running", &running), ("waiting", &waiting)] {
        home.append(
            &format!("{name}.jsonl"),
            &claude_user("next", name, "changed"),
        );
        admit(capture, path, "claude-code", true, &mut report);
    }
    assert_eq!(report.inputs_changed, 3, "no duplicate work was admitted");
    assert!(capture.changed.is_empty(), "neither attempt has ended");

    std::fs::write(&live, claude_user("first", "live", "written now")).unwrap();
    admit(capture, &live, "claude-code", true, &mut report);
    let failed =
        FileWork::new(work).finish(Some(crate::pool::Cut::Panicked("synthetic failure".into())));
    capture
        .captured
        .0
        .send(Captured::File(Box::new(failed)))
        .unwrap();
    capture.take_results(&mut report);
    assert_eq!(report.errors.len(), 1);
    assert_eq!(capture.changed, BTreeSet::from([running.clone()]));

    let mut phases = Phases::unseen();
    capture.look(&mut report, &mut phases).unwrap();
    capture.compare(&mut report, &mut phases).unwrap();
    let mut offered = Vec::new();
    capture
        .dispatch_with(|_, _| Ok(true), |work, rank| offered.push((work, rank)))
        .unwrap();
    assert_eq!(
        offered
            .iter()
            .map(|(work, rank)| (work.path.as_path(), *rank))
            .collect::<Vec<_>>(),
        [
            (live.as_path(), Rank::Changed),
            (running.as_path(), Rank::Changed),
            (waiting.as_path(), Rank::New(3)),
            (older.as_path(), Rank::New(4)),
        ],
    );
    assert!(capture.changed.is_empty());
    for (work, _) in &offered {
        capture.ended(&work.input.id);
    }
    assert_eq!(
        capture.changed,
        BTreeSet::from([waiting]),
        "the change seen while queued follows its own attempt through dispatch",
    );
}

#[test]
fn scheduling_a_backlog_serializes_copies_and_records_each_location() {
    let home = ClaudeHome::new();
    let (mut engine, _lock) = engine_of(&home);
    assert!(engine.run_until_idle().unwrap().errors.is_empty());
    let dir = home.home.join(".codex/sessions");
    std::fs::create_dir_all(&dir).unwrap();
    let plain = dir.join("rollout-plain.jsonl");
    let first = dir.join("rollout-first.jsonl.zst");
    let second = dir.join("rollout-second.jsonl.zst");
    let bytes = concat!(
        "{\"type\":\"session_meta\",\"payload\":{\"id\":\"copies\"}}\n",
        "{\"type\":\"response_item\",\"payload\":{\"id\":\"m1\",\"type\":\"message\",",
        "\"role\":\"user\",\"content\":[{\"type\":\"input_text\",\"text\":\"one message\"}]}}\n",
    );
    let encoded = zstd::stream::encode_all(bytes.as_bytes(), 1).unwrap();
    let second_encoding = [
        &encoded[..],
        &zstd::stream::encode_all(&b""[..], 1).unwrap(),
    ]
    .concat();
    std::fs::write(&plain, bytes).unwrap();
    std::fs::write(&first, encoded).unwrap();
    std::fs::write(&second, second_encoding).unwrap();
    let mut report = Report::default();
    admit(&mut engine.capture, &plain, "codex", false, &mut report);
    for path in [&first, &second] {
        admit(
            &mut engine.capture,
            path,
            "codex-compressed",
            false,
            &mut report,
        );
    }
    for n in 0..32 {
        let name = format!("backlog-{n}");
        let file = format!("{name}.jsonl");
        home.append(&file, &claude_user("first", &name, "from the backlog"));
        admit(
            &mut engine.capture,
            &home.file(&file),
            "claude-code",
            false,
            &mut report,
        );
    }
    assert_eq!(report.inputs_changed, 35);
    let (first_work, rank) = offer_one(&mut engine.capture);
    assert_eq!(
        (first_work.path.as_path(), rank),
        (plain.as_path(), Rank::New(0))
    );
    let (next_work, next_rank) = offer_one(&mut engine.capture);
    assert_eq!(
        (next_work.path.as_path(), next_rank),
        (home.file("backlog-0.jsonl").as_path(), Rank::New(1)),
        "waiting copies of the running input do not hold up another input",
    );
    for (work, rank) in [(first_work, rank), (next_work, next_rank)] {
        assert!(engine.pool.has_room(kind(&work), rank).unwrap());
        engine
            .pool
            .submit(task(work, rank, engine.capture.captured.0.clone()));
    }
    let pass = engine.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{:?}", pass.errors);
    let reader = engine.reads.reader().unwrap();
    for path in [&plain, &first, &second] {
        let known = reader
            .known_watched_input_at("test-machine", path.as_os_str().as_encoded_bytes())
            .unwrap()
            .expect("a stored observation for each physical copy");
        assert_eq!(
            known.facts,
            Some(FileFacts::of(&std::fs::metadata(path).unwrap())),
        );
    }
    assert_eq!(
        home.count("SELECT count(*) AS n FROM inputs.container_member WHERE kind = 'file'"),
        2,
    );
    assert_eq!(
        home.count("SELECT count(*) AS n FROM inputs.revision WHERE input='codex:rollout:copies@test-machine'"),
        1,
    );
    assert_eq!(home.count("SELECT count(*) AS n FROM inputs.revision"), 33);
}
