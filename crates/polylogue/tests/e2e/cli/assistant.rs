use super::*;
use serde_json::json;
use std::process::Stdio;

fn submit(env: &crate::Fixture, frame: &serde_json::Value) -> Output {
    submit_body(env, &["--json"], &serde_json::to_vec(frame).unwrap())
}

fn submit_body(env: &crate::Fixture, options: &[&str], body: &[u8]) -> Output {
    use std::io::Write as _;

    let mut child = command(env)
        .arg("assistant-event")
        .args(options)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(body).unwrap();
    child.wait_with_output().unwrap()
}

#[test]
fn assistant_event_requires_one_bounded_stdin_frame() {
    let dir = tempfile::tempdir().unwrap();
    let env = crate::Fixture::new(
        &dir.path().join("archive"),
        &dir.path().join("home"),
        &dir.path().join("config"),
    );
    let frame = r#"{"version":1,"session":"shell-example","turn":"turn-1","attempt":"attempt-1","sequence":0,"event":{"kind":"request","prompt":"Synthetic question","provider":"example","raw_base64":"eA=="}}"#;
    let argv = cli(&env, &["--json", "assistant-event", "--request", frame]);
    assert!(!argv.status.success(), "{argv:?}");
    let error = json(&argv);
    assert_eq!(error["error"]["code"], "bad_request");
    assert!(
        error["error"]["message"]
            .as_str()
            .unwrap()
            .contains("from standard input"),
        "{error}"
    );

    let trailing = format!("{frame}\n{frame}");
    let claimed_author = frame.replacen('{', r#"{"author":"operator","#, 1);
    let oversized = vec![b' '; polylogue_sources::assistant::MAX_FRAME + 1];
    for (body, message) in [
        (b"".as_slice(), "invalid assistant frame"),
        (trailing.as_bytes(), "invalid assistant frame"),
        (claimed_author.as_bytes(), "invalid assistant frame"),
        (&oversized, "exceeds 512 KiB"),
    ] {
        let out = submit_body(&env, &["--json"], body);
        assert!(!out.status.success(), "{out:?}");
        let error = json(&out);
        assert_eq!(error["error"]["code"], "bad_request");
        assert!(
            error["error"]["message"]
                .as_str()
                .unwrap()
                .contains(message),
            "{error}"
        );
    }
}

#[test]
fn native_assistant_attempt_receipts_and_transcript_survive_restart() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("archive");
    let home = dir.path().join("home");
    std::fs::create_dir(&home).unwrap();
    let env = crate::Fixture::new(&root, &home, &dir.path().join("config"));
    let daemon = start_daemon(&env);
    let frame = |attempt: &str, sequence, at: &str, event| {
        json!({ "version": 1, "session": "shell-example", "turn": "turn-1",
            "attempt": attempt, "sequence": sequence, "at": at, "event": event })
    };
    let request = frame(
        "attempt-1",
        0,
        "2026-01-01T10:00:00Z",
        json!({
            "kind":"request", "prompt":"Synthetic shell question",
            "provider":"synthetic", "model":"example", "raw_base64":"eyJ4IjoxfQo=",
            "cwd":home,
            "evidence":[{"owner":"sinex","reference":"sinex:ev/fixture","position":4}],
        }),
    );
    let chunk = frame(
        "attempt-1",
        1,
        "2026-01-01T10:00:01Z",
        json!({
            "kind":"chunk", "raw_base64":"ZGF0YTogZml4dHVyZQoK",
        }),
    );
    let mut terminal = frame(
        "attempt-1",
        2,
        "2026-01-01T10:00:02Z",
        json!({
            "kind":"outcome", "status":"cancelled",
        }),
    );
    terminal["at"] = serde_json::Value::Null;
    let accepted = |input| {
        let out = submit(&env, input);
        assert!(out.status.success(), "{out:?}");
        json(&out)
    };
    let mut request = request;
    request["at"] = serde_json::Value::Null;
    let first = accepted(&request);
    assert_eq!(first["duplicate"], false);
    assert_eq!(
        first["request"],
        json!({"session":"shell-example", "turn":"turn-1", "attempt":"attempt-1", "sequence":0})
    );
    assert!(
        !submit(&env, &terminal).status.success(),
        "gap must be refused"
    );
    let first_chunk = accepted(&chunk);
    assert_eq!(first_chunk["input"], first["input"]);
    assert_eq!(first_chunk["chain"], first["chain"]);
    assert_ne!(first_chunk["event_id"], first["event_id"]);
    assert_eq!(first_chunk["start"], first["end"]);
    let mut changed = chunk.clone();
    changed["event"]["raw_base64"] = json!("eA==");
    assert!(
        !submit(&env, &changed).status.success(),
        "conflicting retries must be refused"
    );

    drop(daemon);
    let (archive, lock) = polylogue_store::Archive::open_or_create(&root).unwrap();
    let input = first_chunk["input"].as_str().unwrap();
    let start = first_chunk["start"].as_u64().unwrap();
    let end = first_chunk["end"].as_u64().unwrap();
    assert_eq!(end - start, first_chunk["bytes"].as_u64().unwrap());
    let body = archive
        .stored_chain(input, first_chunk["chain"].as_i64().unwrap(), end)
        .unwrap()
        .read_range(&archive.blobs().unwrap(), start, end)
        .unwrap();
    let original: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(
        original["frame"]["event"]["raw_base64"],
        chunk["event"]["raw_base64"]
    );
    assert_eq!(
        polylogue_model::BlobHash::of(&body).to_string(),
        first_chunk["hash"]
    );
    drop(lock);
    drop(archive);

    let _resumed: crate::cli::Daemon = start_daemon(&env);
    let replay = accepted(&chunk);
    let mut expected_replay = first_chunk.clone();
    expected_replay["duplicate"] = true.into();
    assert_eq!(replay, expected_replay);
    let text = submit_body(&env, &[], &serde_json::to_vec(&chunk).unwrap());
    assert!(text.status.success(), "{text:?}");
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&text.stdout).unwrap(),
        expected_replay
    );
    accepted(&terminal);
    let mut retry = request.clone();
    retry["attempt"] = json!("attempt-2");
    retry["at"] = json!("2026-01-01T10:00:03Z");
    retry["event"]["prompt"] = json!("Synthetic shell follow-up");
    retry["event"]["retry_of"] = json!({"attempt":"attempt-1", "sequence":2});
    accepted(&retry);
    accepted(&frame(
        "attempt-2",
        1,
        "2026-01-01T10:00:03Z",
        json!({
            "kind":"outcome","status":"completed", "result":{"kind":"answer","text":"Synthetic shell answer"},
            "model":"example", "usage":{"output":3},
        }),
    ));
    wait_status(&env, |status| status["store"]["messages"] == 4);
    let session = first["session"].as_str().unwrap();
    let read = cli(&env, &[session, "read", "--view", "dialogue"]);
    assert!(matches!(read.status.code(), Some(0 | 5)), "{read:?}");
    let transcript = String::from_utf8(read.stdout).unwrap();
    let positions = [
        "Synthetic shell question",
        "Model attempt cancelled",
        "Synthetic shell follow-up",
        "Synthetic shell answer",
    ]
    .map(|marker| {
        transcript
            .find(marker)
            .unwrap_or_else(|| panic!("missing {marker} in {transcript}"))
    });
    assert!(
        positions.windows(2).all(|pair| pair[0] < pair[1]),
        "{transcript}"
    );

    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    loop {
        let out = cli(
            &env,
            &[
                "--json",
                "brief",
                "--cwd",
                home.to_str().unwrap(),
                "--compact",
                "--budget",
                "512",
            ],
        );
        assert!(out.status.success(), "{out:?}");
        let answer = json(&out);
        let brief = &answer["reply"]["steps"][0]["outcome"]["reply"]["reply"];
        if brief["prepared"]["refs"] == json!([session]) {
            let text = brief["prepared"]["text"].as_str().unwrap();
            assert!(text.len() <= 512 * 4, "{text}");
            assert!(
                !text.contains("Synthetic shell question")
                    && !text.contains("Synthetic shell answer")
            );
            assert!(
                brief["coverage"]["position"]["index_instance"].is_string(),
                "{brief}"
            );
            break;
        }
        assert!(!brief["prepared"]["left_out"].is_null(), "{answer}");
        assert!(std::time::Instant::now() < deadline, "{answer}");
        std::thread::sleep(std::time::Duration::from_millis(25));
    }

    let feed = cli(&env, &["dev", "feed"]);
    assert!(feed.status.success(), "{feed:?}");
    let feed = String::from_utf8(feed.stdout).unwrap();
    let session = session.strip_prefix("session:").unwrap();
    let events: Vec<serde_json::Value> = feed
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert!(
        events.iter().any(|event| {
            event["type"] == "change"
                && event["change"]["kind"] == "session"
                && event["change"]["ref"] == session
        }),
        "{feed}"
    );
    assert_eq!(events.last().unwrap()["type"], "complete", "{feed}");
}
