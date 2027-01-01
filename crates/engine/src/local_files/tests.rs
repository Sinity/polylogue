use super::*;
use crate::import::tests::engine;
use polylogue_testkit::ClaudeHome;

fn codex_references(engine: &Engine) -> ReferenceCapture {
    ReferenceCapture::of(
        polylogue_sources::origin::by_name("codex").unwrap(),
        &engine.config,
        &engine.capture.references,
    )
    .unwrap()
}
fn waiting(engine: &Engine) -> std::sync::MutexGuard<'_, Retries<Reference>> {
    engine.capture.references.lock().unwrap()
}

#[test]
fn recorded_directory_captures_original_assets_and_reports_missing_and_unresolved_references() {
    let w = ClaudeHome::new();
    let cwd = w.dir.path().join("recorded");
    std::fs::create_dir_all(&cwd).unwrap();
    let image = cwd.join("image.png");
    std::fs::write(&image, b"original image").unwrap();
    let dir = w.home.join(".codex/sessions");
    std::fs::create_dir_all(&dir).unwrap();
    let row = serde_json::json!({"type":"event_msg","payload":{"type":"user_message","message":"attachment","local_images":["image.png","missing.png"]}});
    let header =
        serde_json::json!({"type":"session_meta","payload":{"id":"local-native","cwd":cwd}});
    std::fs::write(
        dir.join("rollout-images.jsonl"),
        format!("{header}\n{row}\n"),
    )
    .unwrap();
    let unresolved = serde_json::json!({"type":"event_msg","payload":{"local_images":["relative-without-cwd.png"]}});
    std::fs::write(
        dir.join("rollout-unknown.jsonl"),
        format!("{{\"type\":\"session_meta\",\"payload\":{{\"id\":\"no-cwd\"}}}}\n{unresolved}\n"),
    )
    .unwrap();
    let (mut e, _lock) = engine(&w, 64);
    let p = e.run_until_idle().unwrap();
    assert!(p.errors.is_empty(), "{p:?}");
    let id = blake3::hash(b"original image").to_hex().to_string();
    let r = e.reads.reader().unwrap();
    let progress = r.latest_chain(&id).unwrap().unwrap();
    assert_eq!(
        r.stored_range(&id, progress.chain, 0, progress.stored, &e.blobs)
            .unwrap(),
        b"original image"
    );
    let rows=r.query("SELECT DISTINCT o.input FROM inputs.observation o JOIN inputs.input i ON i.id=o.input WHERE i.origin='tool-context' AND CAST(o.path_bytes AS TEXT) LIKE 'codex-local-references/%'",&[]).unwrap();
    let mut statuses = Vec::new();
    for row in rows {
        let id = row["input"].as_str().unwrap();
        let p = r.latest_chain(id).unwrap().unwrap();
        let bytes = r.stored_range(id, p.chain, 0, p.stored, &e.blobs).unwrap();
        for line in bytes.split(|b| *b == b'\n').filter(|l| !l.is_empty()) {
            let value: Json = serde_json::from_slice(line).unwrap();
            statuses.push(value["status"].as_str().unwrap().to_owned());
        }
    }
    statuses.sort();
    assert_eq!(statuses, ["collected", "missing", "unresolved"]);
}

#[test]
fn every_reference_after_four_thousand_is_still_reported() {
    let w = ClaudeHome::new();
    let dir = w.home.join(".codex/sessions");
    std::fs::create_dir_all(&dir).unwrap();
    let images = (0..4097)
        .map(|i| format!("missing-{i}.png"))
        .collect::<Vec<_>>();
    let row = serde_json::json!({"type":"event_msg","payload":{"type":"user_message","message":"attachment list","local_images":images}});
    std::fs::write(
        dir.join("rollout-many.jsonl"),
        format!("{{\"type\":\"session_meta\",\"payload\":{{\"id\":\"many-native\"}}}}\n{row}\n"),
    )
    .unwrap();
    let (mut e, _lock) = engine(&w, 4096);
    let p = e.run_until_idle().unwrap();
    assert!(p.errors.is_empty(), "{p:?}");
    let reader = e.reads.reader().unwrap();
    let rows=reader.query("SELECT o.input FROM inputs.observation o JOIN inputs.input i ON i.id=o.input WHERE i.origin='tool-context' AND CAST(o.path_bytes AS TEXT)='codex-local-references/codex:rollout:many-native@test-machine.jsonl'",&[]).unwrap();
    assert_eq!(rows.len(), 1);
    let input = rows[0]["input"].as_str().unwrap();
    let progress = reader.latest_chain(input).unwrap().unwrap();
    let bytes = reader
        .stored_range(input, progress.chain, 0, progress.stored, &e.blobs)
        .unwrap();
    // Without a recorded cwd every reference is unresolved, in order.
    let records: Vec<Json> = bytes
        .split(|b| *b == b'\n')
        .filter(|l| !l.is_empty())
        .map(|l| serde_json::from_slice(l).unwrap())
        .collect();
    assert_eq!(records.len(), 4097);
    for (i, record) in records.iter().enumerate() {
        assert_eq!(record["reference"], format!("missing-{i}.png"));
        assert_eq!(record["status"], "unresolved");
    }
}

/// Captures a rollout on the caller's thread up to the writer's answer, as
/// a worker does: what the capture loop does with the result never runs.
fn commit_rollout(engine: &mut Engine, path: &Path) -> String {
    let found = crate::collect::FoundFile {
        path: path.to_path_buf(),
        origin: polylogue_sources::origin::by_name("codex").unwrap(),
    };
    let facts = FileFacts::of(&std::fs::metadata(path).unwrap());
    let work = engine
        .capture
        .compare_file(&found, facts, false, &mut crate::Report::default())
        .unwrap()
        .expect("a new rollout is captured");
    let captured = work.run(&engine.worker_context(), engine.pool.shared());
    captured.result.unwrap();
    let input = captured.file.input.id;
    assert_eq!(
        engine
            .reads
            .reader()
            .unwrap()
            .latest_stored_chain(&input)
            .unwrap()
            .unwrap()
            .length,
        facts.size
    );
    input
}

/// The local files a rollout's records name are collected before its bytes
/// are committed: a process killed once the commit is answered, before the
/// capture loop hears of it, has them, and the next start parses the chain
/// without reading the source again.
#[test]
fn a_rollouts_local_files_are_collected_before_its_commit() {
    for remove_source in [false, true] {
        let w = ClaudeHome::new();
        let dir = w.home.join(".codex/sessions");
        std::fs::create_dir_all(&dir).unwrap();
        let image = w.dir.path().join("kept.png");
        std::fs::write(&image, b"image after commit boundary").unwrap();
        let row = serde_json::json!({"type":"event_msg","payload":{"type":"user_message","message":"capture pending attachment","local_images":[image]}});
        let path = dir.join("rollout-crash.jsonl");
        std::fs::write(&path,format!("{{\"type\":\"session_meta\",\"payload\":{{\"id\":\"interrupted-native\"}}}}\n{row}\n")).unwrap();
        {
            let (mut e, _lock) = engine(&w, 64);
            assert_eq!(
                commit_rollout(&mut e, &path),
                "codex:rollout:interrupted-native@test-machine"
            );
            assert_eq!(
                w.count("SELECT count(*) AS n FROM inputs.input WHERE origin='codex-local-file'"),
                1
            );
        }
        if remove_source {
            std::fs::remove_file(&path).unwrap();
        }
        let (mut e, _lock) = engine(&w, 64);
        let p = e.run_until_idle().unwrap();
        assert!(p.errors.is_empty(), "{p:?}");
        let id = blake3::hash(b"image after commit boundary")
            .to_hex()
            .to_string();
        let r = e.reads.reader().unwrap();
        let progress = r.latest_chain(&id).unwrap().unwrap();
        assert_eq!(
            r.stored_range(&id, progress.chain, 0, progress.stored, &e.blobs)
                .unwrap(),
            b"image after commit boundary"
        );
        assert_eq!(
            w.count("SELECT count(*) AS n FROM inputs.input WHERE origin='codex-local-file'"),
            1
        );
        assert_eq!(
            w.count("SELECT count(*) AS n FROM session WHERE id='codex:interrupted-native'"),
            1,
            "the chain is parsed"
        );
    }
}

#[test]
fn a_loop_without_sources_reads_no_referenced_file() {
    let w = ClaudeHome::new();
    let dir = w.home.join(".codex/sessions");
    std::fs::create_dir_all(&dir).unwrap();
    let image = w.dir.path().join("kept.png");
    std::fs::write(&image, b"image that stays unread").unwrap();
    let row = serde_json::json!({"type":"event_msg","payload":{"type":"user_message","message":"capture pending attachment","local_images":[image]}});
    let path = dir.join("rollout-no-sources.jsonl");
    std::fs::write(
        &path,
        format!(
            "{{\"type\":\"session_meta\",\"payload\":{{\"id\":\"no-sources-native\"}}}}\n{row}\n"
        ),
    )
    .unwrap();
    {
        let (mut e, _lock) = engine(&w, 64);
        assert_eq!(
            commit_rollout(&mut e, &path),
            "codex:rollout:no-sources-native@test-machine"
        );
    }
    let collected = "SELECT count(*) AS n FROM inputs.input WHERE origin IN ('codex-local-file','tool-context')";
    // The file and the manifest of what the rollout names.
    assert_eq!(w.count(collected), 2);
    std::fs::remove_file(&image).unwrap();
    let (mut e, _lock) = engine(&w, 64);
    e.config.captures = false;
    let before = polylogue_store::writer::facts();
    let p = e.run_until_idle().unwrap();
    assert!(p.errors.is_empty(), "{p:?}");
    let after = polylogue_store::writer::facts();
    assert!(after.messages > before.messages, "the rollout was parsed");
    assert_eq!(
        w.count("SELECT count(*) AS n FROM inputs.input WHERE id='codex:rollout:no-sources-native@test-machine'"),
        1
    );
    assert_eq!(w.count(collected), 2);
}

#[test]
fn regular_local_files_keep_binary_bytes_empty_files_and_descriptor_facts() {
    let home = ClaudeHome::new();
    let (engine, _lock) = engine(&home, 64);
    for (name, bytes) in [
        ("binary", b"original\0bytes\xff".as_slice()),
        ("empty", b"".as_slice()),
    ] {
        let path = home.dir.path().join(name);
        std::fs::write(&path, bytes).unwrap();
        let facts = FileFacts::of(&std::fs::metadata(&path).unwrap());
        let link = home.dir.path().join(format!("{name}-link"));
        std::os::unix::fs::symlink(&path, &link).unwrap();
        for reference in [&path, &link] {
            let mut counts = ReferenceCounts::default();
            let id = Collector::new(&codex_references(&engine), &engine.worker_context())
                .capture_local_file(reference, &mut counts)
                .unwrap()
                .unwrap();
            assert_eq!(id, polylogue_model::BlobHash::of(bytes).to_string());
            assert_eq!(counts.read, bytes.len() as u64);
            let reader = engine.reads.reader().unwrap();
            let progress = reader.latest_chain(&id).unwrap().unwrap();
            assert_eq!(
                reader
                    .stored_range(&id, progress.chain, 0, progress.stored, &engine.blobs)
                    .unwrap(),
                bytes
            );
            let observation = reader
                .known_input_at("test-machine", reference.as_os_str().as_encoded_bytes())
                .unwrap()
                .unwrap();
            assert_eq!(observation.facts, Some(facts));
            assert_eq!(FileFacts::of(&std::fs::metadata(&path).unwrap()), facts);
        }
    }
}

const FIFO_CHILD_VERIFIED: &str = "POLYLOGUE_FIFO_CAPTURE_ANNOTATIONS_COMPLETE";

#[test]
fn fifo_local_reference_child() {
    let Some(path) = std::env::var_os("POLYLOGUE_LOCAL_FIFO") else {
        return;
    };
    let home = ClaudeHome::new();
    let (engine, _lock) = engine(&home, 64);
    let row = serde_json::json!({"local_images":[PathBuf::from(path)]});
    let mut counts = ReferenceCounts::default();
    Collector::new(&codex_references(&engine), &engine.worker_context())
        .scan(
            std::io::Cursor::new(format!("{row}\n")),
            0,
            &mut || Ok(None),
            "fifo-source",
            &mut counts,
        )
        .unwrap();
    assert_eq!(counts.read, 0);
    let reader = engine.reads.reader().unwrap();
    assert_eq!(
        reader
            .query(
                "SELECT count(*) AS n FROM inputs.input WHERE origin='codex-local-file'",
                &[]
            )
            .unwrap()[0]["n"],
        0
    );
    let manifests = reader
        .query(
            "SELECT id FROM inputs.input WHERE origin='tool-context'",
            &[],
        )
        .unwrap();
    assert_eq!(manifests.len(), 1);
    let id = manifests[0]["id"].as_str().unwrap();
    let progress = reader.latest_chain(id).unwrap().unwrap();
    let bytes = reader
        .stored_range(id, progress.chain, 0, progress.stored, &engine.blobs)
        .unwrap();
    let observation: Json = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(observation["status"], "unreadable");
    assert_eq!(
        observation["reason"],
        "local reference is not a regular file"
    );
    println!("\n{FIFO_CHILD_VERIFIED}");
}

#[test]
#[allow(unsafe_code)]
fn a_local_fifo_without_a_writer_is_reported_unreadable() {
    use std::os::unix::ffi::OsStrExt;
    use std::process::{Command, Stdio};
    use std::time::{Duration, Instant};
    let home = ClaudeHome::new();
    let fifo = home.dir.path().join("unwritten-image.pipe");
    let name = std::ffi::CString::new(fifo.as_os_str().as_bytes()).unwrap();
    assert_eq!(unsafe { libc::mkfifo(name.as_ptr(), 0o600) }, 0);
    let scratch = home.dir.path().join("child");
    std::fs::create_dir(&scratch).unwrap();
    let mut child = polylogue_sandbox::die_with_parent(
        Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "local_files::tests::fifo_local_reference_child",
                "--nocapture",
            ])
            .env("POLYLOGUE_LOCAL_FIFO", &fifo)
            .env("TMPDIR", &scratch)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped()),
    )
    .spawn()
    .unwrap();
    // This watchdog bounds the regression itself, not capture throughput. The
    // earlier implementation blocked in open forever because this fixture has no writer.
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        if child.try_wait().unwrap().is_some() {
            break;
        }
        if Instant::now() >= deadline {
            child.kill().unwrap();
            let output = child.wait_with_output().unwrap();
            panic!(
                "FIFO capture did not return without a writer: {}\n{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    let output = child.wait_with_output().unwrap();
    assert!(
        output.status.success(),
        "FIFO child failed: {}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert_eq!(
        stdout
            .lines()
            .filter(|line| *line == "running 1 test")
            .count(),
        1,
        "FIFO child: {output:?}"
    );
    assert!(
        stdout.contains("test result: ok. 1 passed; 0 failed; 0 ignored;"),
        "FIFO child: {output:?}"
    );
    assert_eq!(
        stdout
            .lines()
            .filter(|line| *line == FIFO_CHILD_VERIFIED)
            .count(),
        1,
        "FIFO child: {output:?}"
    );
}

fn visited(value: Json) -> Vec<String> {
    let mut found = Vec::new();
    (polylogue_sources::codex::LOCAL_REFERENCES.each)(&value, &mut |raw| {
        found.push(raw.to_owned());
        Ok(())
    })
    .unwrap();
    found
}

#[test]
fn each_local_image_reference_is_visited_once() {
    assert_eq!(
        visited(serde_json::json!({"payload":{"local_images":[
            "plain.png",
            {"path":"object.png"},
            {"type":"local_image","path":"typed.png"}
        ]}})),
        ["plain.png", "object.png", "typed.png"]
    );
    assert_eq!(
        visited(serde_json::json!({"content":[
            {"type":"input_image","image_url":"file:///abs/a.png"},
            {"type":"image","url":"file:///abs/b.png"},
            {"type":"input_image","image_url":"https://example.com/c.png"},
            {"type":"local_image","path":"d.png"}
        ]})),
        ["file:///abs/a.png", "file:///abs/b.png", "d.png"]
    );
}

#[test]
fn recorded_directory_follows_turn_context_and_ignores_relative_cwd() {
    let w = ClaudeHome::new();
    let first = w.dir.path().join("first");
    let second = w.dir.path().join("second");
    std::fs::create_dir_all(&first).unwrap();
    std::fs::create_dir_all(&second).unwrap();
    std::fs::write(first.join("shot.png"), b"from first").unwrap();
    std::fs::write(second.join("shot.png"), b"from second").unwrap();
    let image = serde_json::json!({"type":"event_msg","payload":{"local_images":["shot.png"]}});
    let lines = [
        serde_json::json!({"type":"session_meta","payload":{"cwd":first}}),
        image.clone(),
        serde_json::json!({"type":"turn_context","payload":{"cwd":second}}),
        image.clone(),
        // A mid-2025 header: no type, its fields at the top level.
        serde_json::json!({"id":"019d0f2a","cwd":"relative/dir"}),
        image,
    ];
    let text = lines.iter().map(|l| format!("{l}\n")).collect::<String>();
    let (e, _lock) = engine(&w, 64);
    Collector::new(&codex_references(&e), &e.worker_context())
        .scan(
            std::io::Cursor::new(text.into_bytes()),
            0,
            &mut || Ok(None),
            "cwd-tracking",
            &mut ReferenceCounts::default(),
        )
        .unwrap();
    let r = e.reads.reader().unwrap();
    let rows = r
        .query(
            "SELECT DISTINCT o.input FROM inputs.observation o WHERE CAST(o.path_bytes AS TEXT)='codex-local-references/cwd-tracking.jsonl'",
            &[],
        )
        .unwrap();
    assert_eq!(rows.len(), 1);
    let input = rows[0]["input"].as_str().unwrap();
    let p = r.latest_chain(input).unwrap().unwrap();
    let bytes = r
        .stored_range(input, p.chain, 0, p.stored, &e.blobs)
        .unwrap();
    let records: Vec<Json> = bytes
        .split(|b| *b == b'\n')
        .filter(|l| !l.is_empty())
        .map(|l| serde_json::from_slice(l).unwrap())
        .collect();
    let status: Vec<_> = records
        .iter()
        .map(|r| r["status"].as_str().unwrap())
        .collect();
    assert_eq!(status, ["collected", "collected", "unresolved"]);
    for (record, expected) in records
        .iter()
        .zip([b"from first".as_slice(), b"from second"])
    {
        assert_eq!(
            record["input"].as_str(),
            Some(blake3::hash(expected).to_hex().to_string().as_str())
        );
    }
}

/// An append to a stored rollout is looked through for local files from
/// where its parse resumes: a relative reference in the appended records
/// resolves against the directory recorded before them, and records read
/// before are not reported again.
#[test]
fn an_appended_rollout_reports_the_local_files_of_its_new_records() {
    appended_references(false);
}

#[test]
fn an_append_finishes_a_split_image_record_and_finds_an_earlier_directory() {
    appended_references(true);
}

fn appended_references(split: bool) {
    let w = ClaudeHome::new();
    let cwd = w.dir.path().join("recorded");
    std::fs::create_dir_all(&cwd).unwrap();
    std::fs::write(cwd.join("early.png"), b"early image").unwrap();
    std::fs::write(cwd.join("late.png"), b"late image").unwrap();
    let dir = w.home.join(".codex/sessions");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("rollout-appended-images.jsonl");
    let header =
        serde_json::json!({"type":"session_meta","payload":{"id":"appended-images","cwd":cwd}});
    let early = serde_json::json!({"type":"event_msg","payload":{"type":"user_message","message":"early","local_images":["early.png"]}});
    let mut first = format!("{header}\n{early}\n");
    for i in 0..300 {
        let filler = serde_json::json!({"type":"event_msg","payload":{"type":"agent_message","message":format!("filler {i}")}});
        first.push_str(&format!("{filler}\n"));
    }
    if split {
        // Grow past the threshold for a tail comparison. Resolving the
        // directory needs earlier bytes than the checked tail.
        first.push_str(&format!(
            "{{\"type\":\"padding\",\"text\":\"{}\"}}\n",
            "x".repeat(4 << 20)
        ));
    }
    let late = serde_json::json!({"type":"event_msg","payload":{"type":"user_message","message":"late","local_images":["late.png"]}});
    let late = format!("{late}\n");
    let cut = if split { late.len() / 2 } else { 0 };
    std::fs::write(&path, format!("{first}{}", &late[..cut])).unwrap();
    let (mut e, _lock) = engine(&w, 1 << 20);
    let p = e.run_until_idle().unwrap();
    assert!(p.errors.is_empty(), "{p:?}");
    std::fs::OpenOptions::new()
        .append(true)
        .open(&path)
        .unwrap()
        .write_all(&late.as_bytes()[cut..])
        .unwrap();
    let p = e.run_until_idle().unwrap();
    assert!(p.errors.is_empty(), "{p:?}");
    if split {
        assert_eq!(
            p.file_capture.provider_prefix_bytes,
            crate::read::OWNED_APPEND_TAIL_BYTES
        );
    }
    let r = e.reads.reader().unwrap();
    let rows = r
        .query(
            "SELECT DISTINCT o.input FROM inputs.observation o WHERE o.path_bytes=CAST('codex-local-references/codex:rollout:appended-images@test-machine.jsonl' AS BLOB)",
            &[],
        )
        .unwrap();
    let mut records = Vec::new();
    for row in rows {
        let id = row["input"].as_str().unwrap();
        let p = r.latest_chain(id).unwrap().unwrap();
        let bytes = r.stored_range(id, p.chain, 0, p.stored, &e.blobs).unwrap();
        for line in bytes.split(|b| *b == b'\n').filter(|l| !l.is_empty()) {
            records.push(serde_json::from_slice::<Json>(line).unwrap());
        }
    }
    records.sort_by_key(|record| record["source_start"].as_u64());
    let references: Vec<_> = records
        .iter()
        .map(|record| record["reference"].as_str().unwrap())
        .collect();
    assert_eq!(references, ["early.png", "late.png"], "{records:?}");
    let late = &records[1];
    assert_eq!(late["source_start"], first.len() as u64);
    assert_eq!(late["status"], "collected");
    assert_eq!(late["cwd"], cwd.to_string_lossy().as_ref());
    assert_eq!(
        late["input"].as_str(),
        Some(blake3::hash(b"late image").to_hex().as_str())
    );
}

/// A rollout prepared before selection commits afterwards through the
/// same archive handle. Its message and referenced image must both survive.
#[cfg(feature = "faults")]
#[test]
fn a_new_index_serves_before_an_already_prepared_rollout_commits() {
    use crate::{Lifetime, LoopMsg, SharedLoopStatus};
    use polylogue_store::fault::{self, Action};
    use std::sync::Arc;
    use std::time::{Duration, Instant};
    fault::clear();
    let w = ClaudeHome::new();
    let dir = w.home.join(".codex/sessions");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("rollout-race.jsonl");
    std::fs::write(
        &path,
        "{\"type\":\"session_meta\",\"payload\":{\"id\":\"race-native\"}}\n",
    )
    .unwrap();
    let (mut e, _lock) = engine(&w, 4096);
    let pass = e.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{pass:?}");

    let image = w.dir.path().join("named.png");
    std::fs::write(&image, b"image named during the selection").unwrap();
    fault::arm("capture.writer_taken", "rollout-race", Action::Hold, 0, 1);
    let before = w.read(|reader| reader.read_position()).index_instance;
    let stop = e.archive.stop().clone();
    let (tx, rx) = crossbeam_channel::unbounded();
    let status = Arc::new(SharedLoopStatus::default());
    let looping = {
        let (tx, status) = (tx.clone(), Arc::clone(&status));
        std::thread::spawn(move || e.run(tx, rx, &status, Lifetime::UntilStopped, || {}))
    };
    let row = serde_json::json!({"type":"event_msg","payload":{"type":"user_message","message":"attachment","local_images":[image]}});
    std::fs::OpenOptions::new()
        .append(true)
        .open(&path)
        .unwrap()
        .write_all(format!("{row}\n").as_bytes())
        .unwrap();
    assert!(
        fault::wait_held_within(Duration::from_secs(60)),
        "the append's capture never took a writer"
    );
    let (reply, answer) = std::sync::mpsc::sync_channel(1);
    tx.send(LoopMsg::NewIndex {
        parent: None,
        reply,
    })
    .unwrap();
    let served = answer.recv_timeout(Duration::from_secs(60));
    let selected = w.read(|reader| reader.read_position()).index_instance;
    fault::release();
    served
        .expect("selection waited for the prepared rollout")
        .unwrap()
        .sync
        .unwrap();
    assert_ne!(selected, before);
    let session = polylogue_model::SessionId::parse("codex:race-native").unwrap();
    let id = blake3::hash(b"image named during the selection")
        .to_hex()
        .to_string();
    let deadline = Instant::now() + Duration::from_secs(20);
    while w.read(|reader| reader.latest_chain(&id)).is_none()
        || !w
            .read(|reader| reader.messages(&session, false))
            .iter()
            .any(|message| message.text().contains("attachment"))
    {
        assert!(
            Instant::now() < deadline,
            "the file the appended record names was never captured"
        );
        std::thread::sleep(Duration::from_millis(20));
    }
    stop.cancel();
    let summary = looping.join().unwrap().unwrap();
    assert!(summary.work.errors.is_empty(), "{:?}", summary.work.errors);
    fault::clear();
}

/// Every manifest record stored so far, in no particular order.
fn manifest_records(engine: &Engine) -> Vec<Json> {
    let r = engine.reads.reader().unwrap();
    let rows = r
        .query(
            "SELECT DISTINCT o.input FROM inputs.observation o JOIN inputs.input i ON i.id=o.input WHERE i.origin='tool-context' AND CAST(o.path_bytes AS TEXT) LIKE 'codex-local-references/%'",
            &[],
        )
        .unwrap();
    let mut records = Vec::new();
    for row in rows {
        let id = row["input"].as_str().unwrap();
        let p = r.latest_chain(id).unwrap().unwrap();
        let bytes = r
            .stored_range(id, p.chain, 0, p.stored, &engine.blobs)
            .unwrap();
        for line in bytes.split(|b| *b == b'\n').filter(|l| !l.is_empty()) {
            records.push(serde_json::from_slice::<Json>(line).unwrap());
        }
    }
    records
}

/// Scans one line naming `path`, as a capture of transcript `t` does.
fn scan_line(engine: &Engine, path: &Path) {
    let line = serde_json::json!({"type":"event_msg","payload":{"type":"user_message","message":"m","local_images":[path]}});
    scan_bytes(engine, format!("{line}\n").as_bytes());
}

fn scan_bytes(engine: &Engine, bytes: &[u8]) {
    Collector::new(&codex_references(engine), &engine.worker_context())
        .scan(
            std::io::BufReader::new(bytes),
            0,
            &mut || Ok(None),
            "t",
            &mut ReferenceCounts::default(),
        )
        .unwrap();
}

fn statuses(engine: &Engine) -> Vec<(String, Option<u64>)> {
    let mut statuses: Vec<_> = manifest_records(engine)
        .into_iter()
        .map(|r| {
            (
                r["status"].as_str().unwrap().to_owned(),
                r["attempt"].as_u64(),
            )
        })
        .collect();
    statuses.sort();
    statuses
}

/// A file its owner may not read, or `None` where this process reads it
/// anyway (as root).
fn unreadable_file(dir: &Path, name: &str, bytes: &[u8]) -> Option<PathBuf> {
    use std::os::unix::fs::PermissionsExt;
    let path = dir.join(name);
    std::fs::write(&path, bytes).unwrap();
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o000)).unwrap();
    std::fs::File::open(&path).is_err().then_some(path)
}

fn make_readable(path: &Path) {
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o644)).unwrap();
}

#[test]
fn an_unreadable_local_file_is_collected_when_the_same_file_becomes_readable() {
    let w = ClaudeHome::new();
    let (engine, _lock) = engine(&w, 64);
    let Some(path) = unreadable_file(w.dir.path(), "late.png", b"late image") else {
        return;
    };
    scan_line(&engine, &path);
    let first = manifest_records(&engine);
    assert_eq!(first[0]["status"], "unreadable");
    // The reason depends on the kind of failure only.
    assert_eq!(first[0]["reason"], "I/O error: permission denied");
    assert_eq!(waiting(&engine).failures().count(), 1);
    // Not yet due: nothing is read again.
    make_readable(&path);
    scan_bytes(&engine, b"");
    assert_eq!(statuses(&engine), [("unreadable".to_owned(), None)]);
    waiting(&engine).due_now();
    scan_bytes(&engine, b"");
    assert_eq!(
        statuses(&engine),
        [
            ("collected".to_owned(), Some(1)),
            ("unreadable".to_owned(), None)
        ]
    );
    let id = blake3::hash(b"late image").to_hex().to_string();
    assert!(
        engine
            .reads
            .reader()
            .unwrap()
            .latest_chain(&id)
            .unwrap()
            .is_some()
    );
    assert_eq!(waiting(&engine).failures().count(), 0);
}

#[test]
fn another_file_at_the_path_or_none_is_never_taken_for_the_unreadable_one() {
    let w = ClaudeHome::new();
    let (engine, _lock) = engine(&w, 64);
    let Some(reused) = unreadable_file(w.dir.path(), "reused.png", b"first object") else {
        return;
    };
    let gone = unreadable_file(w.dir.path(), "gone.png", b"gone object").unwrap();
    scan_line(&engine, &reused);
    scan_line(&engine, &gone);
    // A different file is renamed over the first; the second is removed.
    let other = w.dir.path().join("other.png");
    std::fs::write(&other, b"another object").unwrap();
    std::fs::rename(&other, &reused).unwrap();
    std::fs::remove_file(&gone).unwrap();
    waiting(&engine).due_now();
    scan_bytes(&engine, b"");
    assert_eq!(
        statuses(&engine),
        [
            ("missing".to_owned(), Some(1)),
            ("replaced".to_owned(), Some(1)),
            ("unreadable".to_owned(), None),
            ("unreadable".to_owned(), None),
        ]
    );
    let id = blake3::hash(b"another object").to_hex().to_string();
    assert!(
        engine
            .reads
            .reader()
            .unwrap()
            .latest_chain(&id)
            .unwrap()
            .is_none()
    );
    assert_eq!(waiting(&engine).failures().count(), 0);
}

#[test]
fn a_file_that_stays_unreadable_is_given_up_after_its_attempts() {
    let w = ClaudeHome::new();
    let (engine, _lock) = engine(&w, 64);
    let Some(path) = unreadable_file(w.dir.path(), "locked.png", b"locked") else {
        return;
    };
    scan_line(&engine, &path);
    for _ in 0..ATTEMPTS {
        assert_eq!(waiting(&engine).failures().count(), 1);
        waiting(&engine).due_now();
        scan_bytes(&engine, b"");
    }
    assert_eq!(waiting(&engine).failures().count(), 0);
    let logged = polylogue_store::log::recent(usize::MAX);
    assert!(
        logged.iter().any(|line| {
            line.text.contains("in 4 further attempts") && line.text.contains("permission denied")
        }),
        "the last failure is logged"
    );
    // Only the first record: an attempt that fails again states nothing new.
    assert_eq!(statuses(&engine), [("unreadable".to_owned(), None)]);
}

#[test]
fn an_absent_file_is_missing_and_not_looked_for_again_even_across_a_restart() {
    let w = ClaudeHome::new();
    let path = w.dir.path().join("absent.png");
    {
        let (engine, _lock) = engine(&w, 64);
        scan_line(&engine, &path);
        assert_eq!(waiting(&engine).failures().count(), 0);
    }
    // A file appearing later at the path is another one.
    std::fs::write(&path, b"later object").unwrap();
    let (engine, _lock) = engine(&w, 64);
    waiting(&engine).due_now();
    scan_bytes(&engine, b"");
    assert_eq!(statuses(&engine), [("missing".to_owned(), None)]);
    let id = blake3::hash(b"later object").to_hex().to_string();
    assert!(
        engine
            .reads
            .reader()
            .unwrap()
            .latest_chain(&id)
            .unwrap()
            .is_none()
    );
}

#[test]
fn an_unreadable_reason_does_not_carry_the_systems_message() {
    let one = EngineError::Io(std::io::Error::new(
        std::io::ErrorKind::PermissionDenied,
        "Permission denied (os error 13)",
    ));
    let other = EngineError::Store(polylogue_store::StoreError::Io(std::io::Error::new(
        std::io::ErrorKind::PermissionDenied,
        "EACCES while opening",
    )));
    assert_eq!(unreadable_reason(&one), unreadable_reason(&other));
}

#[test]
fn repeated_local_media_share_extents_and_keep_their_whole_identity() {
    let home = ClaudeHome::new();
    let (engine, _lock) = engine(&home, 64);
    let capture = |name: &str, bytes: &[u8]| {
        let path = home.dir.path().join(name);
        std::fs::write(&path, bytes).unwrap();
        let id = Collector::new(&codex_references(&engine), &engine.worker_context())
            .capture_local_file(&path, &mut ReferenceCounts::default())
            .unwrap()
            .unwrap();
        assert_eq!(id, polylogue_model::BlobHash::of(bytes).to_string());
        let head = engine.archive.latest_revision(&id).unwrap().unwrap();
        let stored = engine
            .archive
            .stored_chain(&id, head.chain, head.length)
            .unwrap();
        assert!(stored.read_range(&engine.blobs, 0, head.length).unwrap() == bytes);
        let extents = stored.extents().unwrap();
        assert!(extents.len() > 2);
        for part in extents.iter().skip(1) {
            let at = part.offset;
            let end = (at + 19).min(head.length);
            assert_eq!(
                stored.read_range(&engine.blobs, at - 13, end).unwrap(),
                bytes[(at - 13) as usize..end as usize]
            );
        }
        extents
    };
    let mut bytes = vec![b'a'; (2 << 20) + 31];
    let first = capture("first.bin", &bytes);
    bytes[77] = b'b';
    let second = capture("second.bin", &bytes);
    assert!(
        first
            .iter()
            .any(|a| second.iter().any(|b| a.same_encoding(b)))
    );
    assert!(first.iter().all(|a| !a.same_encoding(&second[0])));
}
