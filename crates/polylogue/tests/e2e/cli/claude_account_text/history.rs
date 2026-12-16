use super::*;

#[test]
fn separate_immutable_exports_keep_older_text_when_new_collections_are_null_or_empty() {
    let dir = tempfile::tempdir().unwrap();
    let home = dir.path().join("home");
    let archive = dir.path().join("archive");
    let config = dir.path().join("config");
    std::fs::create_dir_all(&home).unwrap();
    let source = dir.path().join("projects/p.json");
    std::fs::create_dir_all(source.parent().unwrap()).unwrap();
    let env = crate::Fixture::new(archive.as_path(), home.as_path(), config.as_path());
    let daemon = start_daemon(&env);
    let context = "document:claude-ai:project:p:doc:d";
    let instruction = "document:claude-ai:project:p:instructions";
    let mut initial = None;
    let mut input = None;
    for (time, body, docs) in [
        (
            "2026-01-01T00:00:00Z",
            "First instruction",
            json!([{"uuid":"d","content":"Exact older stored text λ🙂"}]),
        ),
        (
            "2026-01-02T00:00:00Z",
            "Instruction beside unknown docs",
            json!(null),
        ),
        (
            "2026-01-03T00:00:00Z",
            "Instruction beside known empty docs",
            json!([]),
        ),
    ] {
        std::fs::write(
            &source,
            serde_json::to_vec(
                &json!({"uuid":"p","updated_at":time,"prompt_template":body,"docs":docs}),
            )
            .unwrap(),
        )
        .unwrap();
        let imported = cli(&env, &["--json", "import", source.to_str().unwrap()]);
        let _ = import_report(&env, &imported);
        let out = cli(&env, &["--json", instruction, "read"]);
        assert!(out.status.success(), "{out:?}");
        assert_eq!(document(&env, instruction)["blocks"][0]["text"], body);
        let out = cli(&env, &["--json", context, "read"]);
        assert!(out.status.success(), "{out:?}");
        let value = document(&env, context);
        let sources = cli(
            &env,
            &[
                "--json",
                "dev",
                "sql",
                "SELECT r.id AS input FROM document_parse s JOIN input_key r ON r.pk=s.input_pk WHERE s.document_id='claude-ai:project:p:doc:d'",
            ],
        );
        assert!(sources.status.success(), "{sources:?}");
        let sources = json(&sources);
        if initial.is_none() {
            initial = Some(value.clone());
            input = Some(sources[0]["input"].clone());
        }
        assert_eq!(&value, initial.as_ref().unwrap());
        assert_eq!(sources[0]["input"], *input.as_ref().unwrap());
        assert_eq!(sources.as_array().unwrap().len(), 1);
    }
    let inputs = cli(
        &env,
        &[
            "--json",
            "dev",
            "sql",
            "SELECT count(*) AS n FROM inputs.input WHERE origin='claude-ai'",
        ],
    );
    assert!(inputs.status.success(), "{inputs:?}");
    assert_eq!(json(&inputs)[0]["n"], 3);
    let status = cli(&env, &["--json", "status", "--details"]);
    assert!(status.status.success());
    assert!(
        json(&status)["store"]["unused"]
            .to_string()
            .contains("project_document")
    );
    let sources_sql = "SELECT s.document_id AS id,r.id AS input,s.chain,s.source_start,s.source_start+s.source_length AS source_end,hex(s.hash) AS version FROM document_parse s JOIN input_key r ON r.pk=s.input_pk ORDER BY s.document_id,r.id,s.chain,s.source_start";
    let sources = cli(&env, &["--json", "dev", "sql", sources_sql]);
    assert!(sources.status.success(), "{sources:?}");
    let sources = json(&sources);
    assert_eq!(sources.as_array().unwrap().len(), 4);
    let ids_sql = "SELECT id FROM inputs.input WHERE origin='claude-ai' ORDER BY id";
    let ids = cli(&env, &["--json", "dev", "sql", ids_sql]);
    assert!(ids.status.success(), "{ids:?}");
    let ids = json(&ids);
    drop(daemon);
    std::fs::remove_file(&source).unwrap();
    polylogue_testkit::delete_index(&archive);
    let _daemon: crate::cli::Daemon = start_daemon(&env);
    wait_status(&env, |status| {
        status["store"]["documents"] == 2 && status["store"]["search_pending"] == 0
    });
    let after = cli(&env, &["--json", "dev", "sql", sources_sql]);
    assert!(after.status.success(), "{after:?}");
    assert_eq!(json(&after), sources);
    let after = cli(&env, &["--json", "dev", "sql", ids_sql]);
    assert!(after.status.success(), "{after:?}");
    assert_eq!(json(&after), ids);
    let out = cli(&env, &["--json", context, "read"]);
    assert!(out.status.success(), "{out:?}");
    assert_eq!(&document(&env, context), initial.as_ref().unwrap());
    let out = cli(&env, &["--json", instruction, "read"]);
    assert!(out.status.success(), "{out:?}");
    assert_eq!(
        document(&env, instruction)["blocks"][0]["text"],
        "Instruction beside known empty docs"
    );
}
