use super::*;

#[test]
fn file_import_reports_what_was_stored_and_logs_failures() {
    use command_surface::{Answer, FailureKind, Outcome};

    let dir = tempfile::tempdir().unwrap();
    let env = crate::Fixture::under(dir.path());
    let export = dir.path().join("export");
    let project = export.join(".claude/projects/-p");
    std::fs::create_dir_all(&project).unwrap();
    let first = project.join("first.jsonl");
    std::fs::write(&first, line("u1", "first", "the first import")).unwrap();
    let daemon = start_daemon(&env);

    let first_path = first.to_str().unwrap();
    let out = cli(&env, &["--json", "import", first_path]);
    assert_eq!(out.status.code(), Some(0), "{out:?}");
    let answer: Answer<polylogue_engine::ImportReport> =
        serde_json::from_slice(&out.stdout).unwrap();
    let Outcome::Ok(report) = answer.outcome else {
        panic!("{answer:?}");
    };
    assert_eq!(report.imported.as_slice(), std::slice::from_ref(&first));
    assert_eq!(report.readable, polylogue_engine::Readable::Now);
    let digest = report.packages[0]
        .original
        .expect("original bytes")
        .to_string();
    let accepted = report.members[0].accepted.as_ref().unwrap();
    assert_eq!(accepted.input, digest);
    assert_eq!(accepted.bytes, std::fs::metadata(&first).unwrap().len());
    assert_eq!(report.work.bytes_read, 0);
    assert_eq!(report.work.messages_written, 0);
    let out = cli(&env, &["--json", "dev", "import-status", &digest]);
    assert_eq!(out.status.code(), Some(0), "{out:?}");
    let report = json(&out);
    assert_eq!(report["inputs"][0]["input"], digest);
    let stored = &report["inputs"][0]["stored"];
    assert_eq!(stored["state"], "done");
    assert_eq!(stored["chain"], accepted.chain);
    assert_eq!(stored["readable"], true);
    assert!(stored["parser_version"].is_string());
    assert_eq!(stored["parser_version"], stored["checkpoint_version"]);

    let out = cli(&env, &["--json", "import", first_path]);
    assert_eq!(out.status.code(), Some(0), "{out:?}");
    let answer: Answer<polylogue_engine::ImportReport> =
        serde_json::from_slice(&out.stdout).unwrap();
    let Outcome::Ok(report) = answer.outcome else {
        panic!("{answer:?}");
    };
    assert_eq!(
        report.already_stored.as_slice(),
        std::slice::from_ref(&first)
    );
    std::fs::remove_file(first).unwrap();
    assert_eq!(
        answer.envelope.notes,
        ["Everything named was already stored."]
    );

    let second = project.join("second.jsonl");
    std::fs::write(&second, line("u2", "second", "the second import")).unwrap();
    let unknown = export.join("unknown.json");
    std::fs::write(&unknown, b"{}").unwrap();
    let unknown_path = unknown.to_str().unwrap();
    let refusal = format!("refused {unknown_path}: no declared structure matched");
    let out = cli(&env, &["--json", "import", export.to_str().unwrap()]);
    assert_eq!(out.status.code(), Some(5), "{out:?}");
    let answer: Answer<polylogue_engine::ImportReport> =
        serde_json::from_slice(&out.stdout).unwrap();
    let Outcome::Degraded { value, missing } = answer.outcome else {
        panic!("{answer:?}");
    };
    assert_eq!(value.imported.as_slice(), std::slice::from_ref(&second));
    assert_eq!(value.refused.len(), 1);
    assert_eq!(value.refused[0].path, unknown);
    assert_eq!(value.refused[0].reason, "no declared structure matched");
    assert_eq!(missing.as_slice(), std::slice::from_ref(&refusal));

    let retry = || {
        let out = cli(&env, &["--json", "import", export.to_str().unwrap()]);
        assert_eq!(out.status.code(), Some(5), "{out:?}");
        let answer: Answer<polylogue_engine::ImportReport> =
            serde_json::from_slice(&out.stdout).unwrap();
        let Outcome::Degraded { value, missing } = answer.outcome else {
            panic!("{answer:?}");
        };
        assert!(value.imported.is_empty(), "{value:?}");
        assert_eq!(
            value.already_stored.as_slice(),
            std::slice::from_ref(&second)
        );
        assert_eq!(value.refused.len(), 1);
        assert_eq!(value.refused[0].path, unknown);
        assert_eq!(value.work.bytes_stored, 0);
        assert_eq!(value.readable, polylogue_engine::Readable::Now);
        assert_eq!(missing.as_slice(), std::slice::from_ref(&refusal));
    };
    retry();

    let third = project.join("third.jsonl");
    std::fs::write(&third, line("u3", "third", "the third import")).unwrap();
    let out = cli(&env, &["import", third.to_str().unwrap(), unknown_path]);
    assert_eq!(out.status.code(), Some(5), "{out:?}");
    assert_eq!(
        String::from_utf8(out.stdout).unwrap(),
        format!("stored: {}\n", third.display())
    );
    assert_eq!(
        String::from_utf8(out.stderr).unwrap(),
        format!("polylogue: note: {refusal}\n")
    );

    let out = cli(&env, &["--json", "sessions"]);
    let rows = listing(json(&out));
    let mut ids: Vec<_> = rows["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| row["id"].as_str().unwrap())
        .collect();
    ids.sort_unstable();
    assert_eq!(
        ids,
        [
            "claude-code:first",
            "claude-code:second",
            "claude-code:third"
        ]
    );

    let out = cli(&env, &["--json", "import", unknown_path]);
    assert_eq!(out.status.code(), Some(2), "{out:?}");
    let answer: Answer<serde_json::Value> = serde_json::from_slice(&out.stdout).unwrap();
    let failure = answer.failure().unwrap();
    assert_eq!(failure.kind, FailureKind::BadValue);
    assert_eq!(failure.message, format!("no files were stored\n{refusal}"));

    let absent = export.join("absent.json");
    let absent_path = absent.to_str().unwrap();
    let out = cli(&env, &["--json", "import", absent_path]);
    assert_eq!(out.status.code(), Some(4), "{out:?}");
    let answer: Answer<serde_json::Value> = serde_json::from_slice(&out.stdout).unwrap();
    let failure = answer.failure().unwrap();
    assert_eq!(failure.kind, FailureKind::NotFound);
    let cause = format!(
        "failed {absent_path}: {}",
        std::fs::File::open(&absent).unwrap_err()
    );
    assert_eq!(failure.message, cause);

    let status = cli(&env, &["--json", "status", "--log"]);
    assert_eq!(status.status.code(), Some(0), "{status:?}");
    let status = json(&status);
    let imports: Vec<_> = status["recent_log"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|record| {
            let text = record["text"].as_str().unwrap();
            text.starts_with("import ")
                .then_some((record["priority"].as_str().unwrap(), text))
        })
        .collect();
    assert_eq!(
        imports,
        [
            ("warning", format!("import incomplete: {refusal}").as_str()),
            ("warning", format!("import incomplete: {refusal}").as_str()),
            ("warning", format!("import incomplete: {refusal}").as_str()),
            (
                "error",
                format!("import failed (bad_value): no files were stored | {refusal}").as_str()
            ),
            (
                "error",
                format!("import failed (not_found): {cause}").as_str()
            ),
        ]
    );
    // Only the original directory members belong to the repeated request.
    std::fs::remove_file(third).unwrap();
    drop(daemon);
    let _daemon: crate::cli::Daemon = start_daemon(&env);
    retry();
}

#[test]
fn eof_with_unreadable_import_records_is_partial_after_restart() {
    let dir = tempfile::tempdir().unwrap();
    let env = crate::Fixture::under(dir.path());
    let partial = dir.path().join("conversations-partial.json");
    let skipped = dir.path().join("conversations-skipped.json");
    let partial_bytes = br#"[{"conversation_id":"good","current_node":null,"mapping":{}},{},{"conversation_id":"broken"}]"#;
    let skipped_bytes = br#"[{"conversation_id":"other","current_node":null,"mapping":{}},{}]"#;
    std::fs::write(&partial, partial_bytes).unwrap();
    std::fs::write(&skipped, skipped_bytes).unwrap();
    let daemon = start_daemon(&env);

    let import = |path: &Path, exit_code| {
        let out = cli(&env, &["--json", "import", path.to_str().unwrap()]);
        assert_eq!(out.status.code(), Some(exit_code), "{out:?}");
        json(&out)
    };
    let first = import(&partial, 5);
    let counts = serde_json::json!({
        "used": 1,
        "skipped": 1,
        "unreadable": 1,
        "skipped_reasons": {"conversation: empty object in the export": 1},
        "unreadable_reasons": {"conversation: no mapping": 1},
    });
    let mut immediate_counts = counts.clone();
    immediate_counts["path"] = serde_json::json!(partial);
    assert_eq!(first["readable"]["when"], "incomplete");
    assert_eq!(
        first["record_outcomes"],
        serde_json::json!([immediate_counts])
    );
    assert_eq!(first["packages"][0]["sessions"], 1);

    let known = import(&skipped, 0);
    assert_eq!(known["readable"]["when"], "now");
    assert_eq!(known["record_outcomes"][0]["skipped"], 1);
    assert_eq!(known["record_outcomes"][0]["unreadable"], 0);

    drop(daemon);
    let _daemon: crate::cli::Daemon = start_daemon(&env);
    let out = cli(
        &env,
        &[
            "--json",
            "dev",
            "import-status",
            first["packages"][0]["original"].as_str().unwrap(),
            known["packages"][0]["original"].as_str().unwrap(),
        ],
    );
    assert_eq!(out.status.code(), Some(0), "{out:?}");
    let recovered = json(&out);
    let first = &recovered["inputs"][0]["stored"];
    let known = &recovered["inputs"][1]["stored"];
    assert_eq!(first["state"], "done");
    assert_eq!(first["parser_version"], first["checkpoint_version"]);
    assert_eq!(first["records"], counts);
    assert_eq!(first["readable"], false);
    assert_eq!(known["records"]["skipped"], 1);
    assert_eq!(known["readable"], true);

    let repeat = import(&partial, 5);
    assert_eq!(repeat["work"]["bytes_stored"], 0);
    assert_eq!(repeat["readable"]["when"], "incomplete");
    assert_eq!(
        repeat["record_outcomes"],
        serde_json::json!([immediate_counts])
    );
}

#[test]
fn file_import_reports_a_mistyped_origin_once() {
    let dir = tempfile::tempdir().unwrap();
    let export = dir.path().join("export");
    std::fs::create_dir(&export).unwrap();
    for member in ["first.json", "second.json", "third.json"] {
        std::fs::write(export.join(member), b"{}").unwrap();
    }
    let env = crate::Fixture::under(dir.path());
    let _daemon: crate::cli::Daemon = start_daemon(&env);
    let args = ["import", export.to_str().unwrap(), "--origin", "nosuch"];

    let out = cli(&env, &args);
    assert_eq!(out.status.code(), Some(2), "{out:?}");
    let text = String::from_utf8(out.stderr).unwrap();
    assert_eq!(text.lines().count(), 1, "{text}");
    assert!(text.contains("--origin"), "{text}");
    assert_eq!(text.matches("nosuch").count(), 1, "{text}");

    let out = cli(
        &env,
        &["--json"].into_iter().chain(args).collect::<Vec<_>>(),
    );
    assert_eq!(out.status.code(), Some(2), "{out:?}");
    let answer: command_surface::Answer<serde_json::Value> =
        serde_json::from_slice(&out.stdout).unwrap();
    let failure = answer.failure().unwrap();
    assert_eq!(failure.kind, command_surface::FailureKind::BadValue);
    assert_eq!(failure.code.as_deref(), Some("bad_value"));
    assert!(failure.message.contains("claude-code"), "{failure:?}");
}

#[test]
fn import_prints_a_runnable_next_call() {
    let dir = tempfile::tempdir().unwrap();
    let env = crate::Fixture::under(dir.path());
    let _daemon: crate::cli::Daemon = start_daemon(&env);
    let out = cli(&env, &["import", "grok", "--wait", "1ms"]);
    assert_eq!(out.status.code(), Some(1), "{out:?}");
    let imported = String::from_utf8(out.stdout).unwrap();
    let id = imported.split_whitespace().next().unwrap();
    let text = String::from_utf8(out.stderr).unwrap();
    let next = text
        .lines()
        .find_map(|line| line.strip_prefix("polylogue: wait again: polylogue "))
        .unwrap_or_else(|| panic!("{text}"));
    let out = printed_cli(&env, &format!("polylogue --json {next}"));
    assert_eq!(out.status.code(), Some(1), "{out:?}");
    let answer: command_surface::Answer<serde_json::Value> =
        serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(answer.value().unwrap()["job"]["status"], "waiting");
    assert_eq!(answer.value().unwrap()["job"]["id"], id);
    assert_eq!(answer.envelope.next.len(), 1);
    assert_eq!(answer.envelope.next[0].request.arguments["job"], id);
    assert_eq!(answer.envelope.next[0].request.operation, "import");
    assert_eq!(
        answer.envelope.next[0].request.arguments["paths"],
        serde_json::json!(["grok"])
    );
}

/// A file no parser reads comes back byte for byte: whole to standard output
/// or a file, or from an offset. So does a stored body no input names, by its
/// hash.
#[test]
fn an_unparsed_input_reads_back_as_it_was_stored() {
    let dir = tempfile::tempdir().unwrap();
    let env = crate::Fixture::under(dir.path());
    // Several ranges long, and not text.
    let bytes: Vec<u8> = (0..200_000u32)
        .flat_map(|n| n.wrapping_mul(2_654_435_761).to_le_bytes())
        .take(200_001)
        .collect();
    let source = dir.path().join("damaged.ndjson");
    std::fs::write(&source, &bytes).unwrap();
    // A body no input names, as an earlier conversion left its originals.
    let unnamed: Vec<u8> = bytes.iter().rev().copied().collect();
    {
        let (archive, _lock) =
            polylogue_store::Archive::open_or_create(&dir.path().join("archive")).unwrap();
        let writer = polylogue_store::writer::Writer::start(&archive).unwrap();
        let body = archive.prepare_bytes(unnamed.as_slice()).unwrap();
        writer.archive().store_blobs(vec![body]).unwrap();
    }
    let _daemon: crate::cli::Daemon = start_daemon(&env);
    let unnamed_id = blake3::hash(&unnamed).to_string();
    let out = cli(&env, &["dev", "input", &unnamed_id]);
    assert_eq!(out.status.code(), Some(0), "{:?}", out.stderr);
    assert!(out.stdout == unnamed);
    let source = source.to_str().unwrap();
    // Stored, and no parser reads it, so the import waits for none.
    let out = cli(&env, &["import", source, "--origin", "tool-context"]);
    assert_eq!(out.status.code(), Some(0), "{out:?}");
    assert!(out.stdout.starts_with(b"stored: "), "{out:?}");
    let id = blake3::hash(&bytes).to_string();

    let out = cli(&env, &["dev", "input", &id]);
    assert_eq!(out.status.code(), Some(0), "{:?}", out.stderr);
    assert!(out.stdout == bytes);
    let out = cli(&env, &["dev", "input", &id, "--offset", "150000"]);
    assert!(out.stdout == bytes[150_000..]);

    let copy = dir.path().join("copy");
    let to = copy.to_str().unwrap();
    let out = cli(&env, &["dev", "input", &id, "--to", to]);
    assert_eq!(out.status.code(), Some(0), "{out:?}");
    assert!(std::fs::read(&copy).unwrap() == bytes);

    let unknown = "0".repeat(64);
    let out = cli(&env, &["dev", "input", &unknown, "--to", to]);
    assert_ne!(out.status.code(), Some(0));
    assert!(
        std::fs::read(&copy).unwrap() == bytes,
        "a refusal leaves the file alone"
    );
}

#[test]
fn file_import_dry_run_shows_the_plan_and_stores_no_bytes_or_sessions() {
    let dir = tempfile::tempdir().unwrap();
    let env = crate::Fixture::under(dir.path());
    let project = dir.path().join("export/.claude/projects/-p");
    std::fs::create_dir_all(&project).unwrap();
    let first = project.join("first.jsonl");
    let second = project.join("second.jsonl");
    let bytes = line("u2", "second", "the second import");
    let digest = blake3::hash(bytes.as_bytes()).to_string();
    std::fs::write(&first, line("u1", "first", "the first import")).unwrap();
    std::fs::write(&second, &bytes).unwrap();
    let _daemon: crate::cli::Daemon = start_daemon(&env);
    let first = first.to_str().unwrap();
    let second = second.to_str().unwrap();

    let out = cli(&env, &["import", first]);
    assert!(out.status.success(), "{out:?}");
    assert_eq!(
        String::from_utf8(out.stdout).unwrap(),
        format!("stored: {first}\n")
    );
    let sessions = || listing(json(&cli(&env, &["--json", "sessions"])))["rows"].clone();
    let before = sessions();
    assert_eq!(before[0]["id"], "claude-code:first");

    let out = cli(&env, &["import", "--dry-run", first, second]);
    assert!(out.status.success(), "{out:?}");
    assert_eq!(
        String::from_utf8(out.stdout).unwrap(),
        format!("would store: {second}\nwould reuse bytes: {first}\n")
    );
    let note = "Dry run. No new bytes or sessions were stored.";
    assert_eq!(
        String::from_utf8(out.stderr).unwrap(),
        format!("polylogue: note: {note}\n")
    );

    let out = cli(&env, &["--json", "import", "--dry-run", first, second]);
    assert!(out.status.success(), "{out:?}");
    let answer: command_surface::Answer<serde_json::Value> =
        serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(answer.envelope.notes, [note]);
    let plan = answer.value().unwrap();
    assert_eq!(plan["dry_run"], true);
    assert_eq!(plan["imported"], serde_json::json!([second]));
    assert_eq!(plan["already_stored"], serde_json::json!([first]));
    assert_eq!(plan["work"]["bytes_stored"], 0);
    assert_eq!(plan["packages"][1]["sessions"], 0);
    assert_eq!(sessions(), before);
    let input = || cli(&env, &["dev", "input", &digest]);
    assert!(!input().status.success());

    let out = cli(&env, &["--json", "import", first, second]);
    assert!(out.status.success(), "{out:?}");
    let stored = json(&out);
    assert!(stored.get("dry_run").is_none());
    assert_eq!(stored["imported"], plan["imported"]);
    assert_eq!(stored["already_stored"], plan["already_stored"]);
    assert_eq!(stored["packages"][1]["sessions"], 1);
    assert_eq!(input().stdout, bytes.as_bytes());
    assert_eq!(sessions().as_array().unwrap().len(), 2);
}
