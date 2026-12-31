use serde_json::Value;

#[test]
fn demo_steps_run_through_rows() {
    let temp = tempfile::tempdir().unwrap();
    let actual = temp.path().join("a");
    let alias = temp.path().join("b");
    std::fs::create_dir(&actual).unwrap();
    std::os::unix::fs::symlink(&actual, &alias).unwrap();
    let directory = alias.join("tour 's t\u{9b}\x7f\u{202e}");
    let operator_archive = temp.path().join("operator-archive");
    let output = crate::Fixture::new(
        &operator_archive,
        &temp.path().join("home"),
        &temp.path().join("config"),
    )
    .command()
    .args(["--json", "demo"])
    .arg(&directory)
    .output()
    .unwrap();
    assert!(!operator_archive.exists());
    assert!(output.status.success(), "{output:?}");
    let text = std::str::from_utf8(&output.stdout).unwrap();
    assert!(!text.contains(['\u{9b}', '\x7f', '\u{202e}']));
    let tour: Value = serde_json::from_slice(&output.stdout).unwrap();
    let declared_directory = directory.clone();
    let directory = directory.canonicalize().unwrap();
    let steps = tour["steps"].as_array().unwrap();
    assert_eq!(steps.len(), 10);
    let archive = declared_directory.join("archive");
    let prefix = format!(
        "polylogue --archive {} ",
        polylogue_render::shell_quote(archive.to_str().unwrap())
    );
    assert!(
        tour["transcript"]
            .as_str()
            .unwrap()
            .contains(&format!("{prefix}daemon --no-sources"))
    );
    for (index, step) in steps.iter().enumerate() {
        assert_eq!(step["command"], "rows", "step {index}");
        assert!(
            step["command_line"].as_str().unwrap().starts_with(&prefix),
            "step {index}"
        );
        assert!(step["arguments"]["selection"].is_string(), "step {index}");
        if let Some(reports) = step["result"]["reply"]["steps"].as_array() {
            for report in reports {
                assert_eq!(
                    report["outcome"]["status"], "done",
                    "step {index}: {report}"
                );
            }
        }
    }
    assert_eq!(
        steps[4]["arguments"]["steps"],
        serde_json::json!([{"verb": "read", "show": ["inherited"], "format": "markdown"}])
    );
    assert_eq!(tour["first_query_seconds"], steps[0]["seconds"]);
    // Preparation imports the bundled exports, so it takes measurable time, and
    // the transcript header reports the same figures as the tour.
    let preparation = tour["preparation_seconds"].as_f64().unwrap();
    assert!(preparation > 0.0);
    assert!(
        tour["transcript"].as_str().unwrap().contains(&format!(
            "Preparation: {preparation:.3}s. First query: {:.3}s.",
            tour["first_query_seconds"].as_f64().unwrap()
        )),
        "{}",
        tour["transcript"]
    );
    let examples: Value = serde_json::from_str(include_str!(
        "../../../../examples/morrow/expected/main/expected.json"
    ))
    .unwrap();
    let short = |row: &Value| {
        polylogue_testkit::short(
            row["session"]
                .as_str()
                .or_else(|| row["id"].as_str())
                .unwrap(),
        )
    };
    let mut chrono_sessions: Vec<_> = steps[0]["result"]["reply"]["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(short)
        .collect();
    let mut expected_chrono_sessions: Vec<_> =
        examples["queries"]["13 messages where written_by:human \"chrono\""]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| r[0].as_str().unwrap().to_owned())
            .collect();
    chrono_sessions.sort();
    expected_chrono_sessions.sort();
    assert_eq!(chrono_sessions, expected_chrono_sessions);
    let mut errors: Vec<_> = steps[2]["result"]["reply"]["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| {
            (
                short(r),
                r["command"].as_str().unwrap().to_owned(),
                r["exit_code"].as_i64().unwrap(),
            )
        })
        .collect();
    let mut expected_errors: Vec<_> = examples["queries"]["15 tool_calls where outcome:error"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| {
            (
                r[0].as_str().unwrap().to_owned(),
                r[1].as_str().unwrap().to_owned(),
                r[2].as_i64().unwrap(),
            )
        })
        .collect();
    errors.sort();
    expected_errors.sort();
    assert_eq!(errors, expected_errors);
    let mut children: Vec<_> = steps[3]["result"]["reply"]["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(short)
        .collect();
    children.sort();
    assert_eq!(children, ["#3"]);
    let unknown: Vec<_> = steps[5]["result"]["reply"]["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(short)
        .collect();
    let expected_unknown: Vec<_> = examples["queries"]["9 cost:unknown"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_owned())
        .collect();
    assert_eq!(unknown, expected_unknown);
    let notes = steps[8]["result"]["reply"]["rows"].as_array().unwrap();
    let session = "session:claude-code:7f3a2c10-0002-4000-8000-000000000002";
    assert_eq!(notes.len(), 1, "{notes:?}");
    assert_eq!(notes[0]["about"], session);
    assert_eq!(notes[0]["kind"], "decision");
    assert_eq!(notes[0]["value"], "Use chrono for date parsing.");
    // A takeover names an annotation by another author that the operator has
    // not accepted, without quoting it (docs/agents.md, Brief).
    let takeover = steps[9]["result"]["reply"]["steps"][0]["outcome"]["reply"]["reply"]["prepared"]
        ["text"]
        .as_str()
        .unwrap();
    let pointer = format!(
        "- 1 annotations by other authors, not yet accepted: `{prefix}'annotations where NOT author:operator judged:unknown about:\"{session}\"'`"
    );
    assert_eq!(
        takeover
            .lines()
            .filter(|line| line.contains("annotations by other authors, not yet accepted"))
            .collect::<Vec<_>>(),
        [polylogue_render::terminal::escape(&pointer).as_str()],
        "{takeover}"
    );
    assert!(
        !takeover.contains("Use chrono for date parsing."),
        "{takeover}"
    );
    assert_eq!(
        std::fs::read(directory.join("transcript.md")).unwrap(),
        tour["transcript"].as_str().unwrap().as_bytes()
    );
    // Bundled collected files must exactly match Testkit's Main layout.
    let main = polylogue_testkit::Morrow::lay_out(polylogue_testkit::MorrowSet::Main);
    let home = directory.join("home");
    for path in main.provider_files() {
        let relative = path.strip_prefix(&main.home).unwrap();
        assert_eq!(
            std::fs::read(home.join(relative)).unwrap(),
            std::fs::read(path).unwrap()
        );
    }
    fn files(root: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
        for entry in std::fs::read_dir(root).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                files(&path, out);
            } else {
                out.push(path);
            }
        }
    }
    let mut bundled = Vec::new();
    files(&home, &mut bundled);
    bundled.retain(|p| !p.starts_with(home.join("exports")));
    assert_eq!(bundled.len(), main.provider_files().len());

    // The README daemon uses the same declared absolute aliases as the tour.
    // Canonical paths above are only for inspecting the bundled bytes.
    let archive = declared_directory.join("archive");
    let env = crate::Fixture::under(&declared_directory);
    let before = {
        let pool =
            polylogue_store::ReadPool::observe(&polylogue_store::paths::HomePaths::of(&archive))
                .unwrap();
        let reader = pool.reader().unwrap();
        reader.status().unwrap()
    };
    let daemon = super::cli::start_daemon(&env);
    let status = super::cli::wait_status(&env, |_| true);
    // Logical sessions as `sessions` lists them, and every session: #3
    // folds into #2 and #6 into #5, while the copy #4 has no recorded
    // provider relationship and stays its own root (docs/measures.md,
    // logical session).
    assert_eq!(status["store"]["sessions"], 6);
    assert_eq!(status["store"]["sessions_physical"], 8);
    assert_eq!(status["store"]["stored_bytes"], before.stored_bytes);
    assert_eq!(status["store"]["disk_bytes"], before.disk_bytes);
    let usage = |query: &str| super::cli::query_rows(&env, &["--json", query])["data"].clone();
    let all = usage("sessions | measure usage");
    assert_eq!(all["sessions"], 8);
    assert_eq!(all["child_sessions"], 2);
    assert_eq!(all["session_scope"], "all");
    let main = usage("sessions where kind:main | measure usage");
    assert_eq!(main["session_scope"], "selected_with_descendants");
    assert_eq!(main["sessions"], 8);
    assert_eq!(main["api_cost"], all["api_cost"]);
    let reading = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/reading.md"),
    )
    .unwrap();
    let example = reading
        .split_once("## As it stood")
        .unwrap()
        .1
        .lines()
        .find_map(|line| line.strip_prefix("polylogue "))
        .unwrap();
    let past = env
        .command()
        .args(example.split_whitespace())
        .output()
        .unwrap();
    assert!(past.status.success(), "{past:?}");
    let shown = String::from_utf8(past.stdout).unwrap();
    assert!(
        shown.contains("captured ") && shown.contains("Successor:"),
        "{shown}"
    );
    // Replay the printed tour through the shell and real client. Explain
    // writes so the second pass cannot add a second decision.
    for step in steps {
        let line = step["command_line"].as_str().unwrap();
        assert!(
            tour["transcript"]
                .as_str()
                .unwrap()
                .lines()
                .any(|shown| shown == line),
            "{line}"
        );
        let verbs = step["arguments"]["steps"]
            .as_array()
            .map(Vec::as_slice)
            .unwrap_or_default();
        let explain = verbs
            .iter()
            .any(|step| !matches!(step["verb"].as_str(), Some("read" | "brief")));
        let option = if explain { "--explain" } else { "" };
        let script =
            format!("polylogue() {{ \"$POLYLOGUE_TEST_BINARY\" --json {option} \"$@\"; }}\n{line}");
        let mut shell = std::process::Command::new("sh");
        env.environment(&mut shell);
        let output = shell
            .env("POLYLOGUE_TEST_BINARY", crate::BIN)
            .args(["-c", &script])
            .output()
            .unwrap();
        assert!(output.status.success(), "{line}: {output:?}");
        let restarted: command_surface::Answer<Value> =
            serde_json::from_slice(&output.stdout).unwrap();
        let value = restarted.value().expect("query succeeded");
        if verbs.is_empty() {
            assert_eq!(value["kind"], "listing", "{line}");
            assert_eq!(
                value["reply"]["rows"], step["result"]["reply"]["rows"],
                "{line}"
            );
        } else {
            assert_eq!(
                value["kind"],
                if explain { "explained" } else { "steps" },
                "{line}"
            );
            let reports = value["reply"]["steps"].as_array().unwrap();
            assert_eq!(reports.len(), verbs.len(), "{line}");
            for (report, verb) in reports.iter().zip(verbs) {
                assert_eq!(report["verb"], verb["verb"], "{line}");
                if !explain {
                    assert_eq!(report["outcome"]["status"], "done", "{line}: {report}");
                }
            }
        }
    }
    drop(daemon);
    let marker = directory.join("keep.txt");
    std::fs::write(&marker, "keep this file").unwrap();
    let retry = crate::command(temp.path())
        .args(["demo"])
        .arg(&directory)
        .output()
        .unwrap();
    assert!(!retry.status.success());
    assert_eq!(std::fs::read_to_string(marker).unwrap(), "keep this file");
}
