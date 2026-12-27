use super::*;
use serde_json::json;

fn compared(values: &command_surface::ParsedCommand) -> ExitCode {
    let call = LocalCall {
        parsed: values,
        output: crate::config::OutputConfig::new(false, false, false, None),
        client: &|| panic!("a comparison reads no configuration"),
        startup: &|| panic!("a comparison reads no configuration"),
        hook: &|| panic!("a comparison reads no configuration"),
    };
    let arguments = serde_json::from_value(values.request.arguments.clone()).unwrap();
    diff(arguments, &call).unwrap()
}

#[test]
fn infer_and_unread_share_typed_requests_and_keep_local_output_off_remote_surfaces() {
    let arguments = |argv: &[&str]| {
        let (command, _, arguments) = crate::cli::request_arguments(argv).unwrap();
        (command, serde_json::Value::Object(arguments))
    };
    let (command, wire) = arguments(&[
        "polylogue",
        "dev",
        "schema",
        "infer",
        "claude-code",
        "--input",
        "opaque:input",
        "--revision",
        "2",
        "--field",
        "named",
        "--to",
        "schema.json",
    ]);
    assert_eq!(
        wire,
        json!({"origin":"claude-code","input":["opaque:input"],"revision":2,"field":["named"]})
    );
    assert!(command.tool == Some(crate::commands::ToolAccess::Read) && command.http);
    // MCP and HTTP requests carry the input schema's fields; `--to`
    // acts on the calling machine and is not one of them.
    let declared = crate::commands::declarations()
        .descriptions()
        .iter()
        .find(|description| description.spec.name == "dev schema infer")
        .unwrap();
    assert!(declared.input_schema["properties"].get("to").is_none());
    assert!(
        declared
            .spec
            .arguments
            .iter()
            .any(|argument| argument.name == "to" && argument.calling_process)
    );
    let daemon = crate::test_daemon::start("schema arguments");
    for args in [
        vec!["polylogue", "dev", "schema", "infer", "--revision", "0"],
        vec![
            "polylogue",
            "dev",
            "schema",
            "infer",
            "--since",
            "2026-01-01",
        ],
        vec![
            "polylogue",
            "dev",
            "schema",
            "infer",
            "claude-code",
            "--all",
        ],
    ] {
        let (_, wire) = arguments(&args);
        let answer = crate::test_daemon::call(&daemon.daemon, "dev schema infer", wire);
        assert_eq!(
            answer.failure().and_then(|failure| failure.code.as_deref()),
            Some("bad_request"),
            "{args:?}: {answer:?}"
        );
    }
    let (_, wire) = arguments(&["polylogue", "dev", "schema", "unread", "claude-code"]);
    assert_eq!(wire, json!({"origin":"claude-code"}));
}

#[test]
fn explicit_local_artifacts_are_reusable_for_diff_without_archive_access() {
    let dir = tempfile::tempdir().unwrap();
    let before = dir.path().join("before.json");
    let after = dir.path().join("after.json");
    let diff_output = dir.path().join("diff.json");
    let infer = |bytes: &[u8]| {
        let mut observer = polylogue_sources::schema::Observer::default();
        observer
            .read(
                io::Cursor::new(bytes),
                polylogue_sources::schema::Framing::Lines,
            )
            .unwrap();
        let schema = observer.finish("synthetic".into(), vec![]);
        serde_json::json!({"selection":{"origin":"synthetic","explicit_inputs":true,"revision":null,"since_ms":null,"unknown_time_inputs":null,"missing_revisions":[],"selected_inputs":1,"selected_bytes":bytes.len(),"read_bytes":bytes.len()},"origins":{"synthetic":schema}})
    };
    std::fs::write(&before, serde_json::to_vec(&infer(b"{\"a\":1}\n")).unwrap()).unwrap();
    std::fs::write(
        &after,
        serde_json::to_vec(&infer(b"{\"a\":null,\"b\":true}\n")).unwrap(),
    )
    .unwrap();
    let (_, values) = crate::cli::parse(&[
        "polylogue",
        "--json",
        "dev",
        "schema",
        "diff",
        before.to_str().unwrap(),
        after.to_str().unwrap(),
        "--to",
        diff_output.to_str().unwrap(),
    ])
    .unwrap();
    assert_eq!(compared(&values), ExitCode::SUCCESS);
    let diff: serde_json::Value =
        serde_json::from_slice(&std::fs::read(diff_output).unwrap()).unwrap();
    assert_eq!(diff["comparable"], false);
    assert!(
        diff["reasons"]
            .as_array()
            .unwrap()
            .iter()
            .any(|r| r == "different_selection_coverage")
    );
    let changes = diff["origins"]["synthetic"]["changes"].as_array().unwrap();
    assert_eq!(changes.len(), 2, "{changes:?}");
    assert!(
        changes
            .iter()
            .any(|c| c["path"] == "/a" && c["kind"] == "types")
    );
    assert!(
        changes
            .iter()
            .any(|c| c["path"] == "/b" && c["kind"] == "added")
    );
}

#[test]
fn artifact_diff_reports_type_changes_in_empty_tables() {
    let dir = tempfile::tempdir().unwrap();
    let before = dir.path().join("before.json");
    let after = dir.path().join("after.json");
    let result = dir.path().join("diff.json");
    for (path, declared) in [(&before, "TEXT"), (&after, "INTEGER")] {
        let header = json!({"schema":{"empty":"private SQL body"},"table_metadata":{"empty":{"columns":[{"cid":0,"name":"value","declared_type":declared,"not_null":false,"primary_key":0,"hidden":0}],"without_rowid":false}}});
        let mut observer = polylogue_sources::schema::Observer::default();
        observer
            .read(
                io::Cursor::new(serde_json::to_vec(&header).unwrap()),
                polylogue_sources::schema::Framing::RowDump,
            )
            .unwrap();
        let schema = observer.finish("tool-database".into(), vec![]);
        let artifact = json!({"selection":{"origin":"tool-database","explicit_inputs":true,"revision":null,"since_ms":null,"unknown_time_inputs":null,"missing_revisions":[],"selected_inputs":1,"selected_bytes":1,"read_bytes":1},"origins":{"tool-database":schema}});
        std::fs::write(path, serde_json::to_vec(&artifact).unwrap()).unwrap();
    }
    let (_, values) = crate::cli::parse(&[
        "polylogue",
        "--json",
        "dev",
        "schema",
        "diff",
        before.to_str().unwrap(),
        after.to_str().unwrap(),
        "--to",
        result.to_str().unwrap(),
    ])
    .unwrap();
    assert_eq!(compared(&values), ExitCode::SUCCESS);
    let bytes = std::fs::read(result).unwrap();
    let report: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    let origin = &report["origins"]["tool-database"];
    assert!(origin["changes"].as_array().unwrap().is_empty());
    assert_eq!(origin["tables"].as_array().unwrap().len(), 1);
    let table = &origin["tables"][0];
    assert_eq!(table["table"], "empty");
    assert_eq!(
        table["before"]["metadata"][0]["columns"][0]["declared_type"],
        "TEXT"
    );
    assert_eq!(
        table["after"]["metadata"][0]["columns"][0]["declared_type"],
        "INTEGER"
    );
    assert_eq!(
        table["after"]["unobserved_declared_columns"],
        json!(["value"])
    );
    assert!(
        !String::from_utf8(bytes)
            .unwrap()
            .contains("private SQL body")
    );
}

#[test]
fn artifact_diagnostics_keep_os_errors_and_locate_private_data_without_echoing_it() {
    let dir = tempfile::tempdir().unwrap();
    let artifact = dir.path().join("artifact");
    let path = artifact.to_str().unwrap();
    let cause = File::open(&artifact).unwrap_err();
    let Err(missing) = read_artifact("before", path) else {
        panic!("a missing artifact should fail");
    };
    assert!(
        missing.contains("before") && missing.contains(&cause.to_string()),
        "{missing}"
    );

    std::fs::write(
        &artifact,
        "{\n  \"selection\": \"synthetic private content\"}",
    )
    .unwrap();
    let Err(malformed) = read_artifact("after", path) else {
        panic!("invalid selection should fail");
    };
    assert!(
        malformed.contains("after") && malformed.contains("line 2"),
        "{malformed}"
    );
    assert!(!malformed.contains("synthetic private content"));
}
