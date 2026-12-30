//! Claude Code cloud sessions through the real CLI: the native transcript
//! copied out of the VM is read, a name of a hosted run alone is not
//! (docs/capture.md, Claude Code cloud sessions).
use super::*;
use polylogue_model::read::ValueState;

const SESSION: &str = "0c5b1f7e-4d21-5a63-8b90-1f2e3d4c5b6a";
const PAGE: &str = "https://claude.ai/code/session_01SyntheticHostedDemo01";
const TRANSCRIPT: &str =
    include_str!("../../../../../examples/sources/claude-code/hosted-session/input.jsonl");

fn write(path: &Path, text: &str) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, text).unwrap();
}

fn sessions(env: &crate::Fixture, query: &str) -> Vec<String> {
    query_rows(env, &["--json", query])["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| row["id"].as_str().unwrap().to_owned())
        .collect()
}

fn import(env: &crate::Fixture, path: &Path) -> polylogue_engine::ImportReport {
    let out = cli(env, &["--json", "import", path.to_str().unwrap()]);
    let answer: command_surface::Answer<polylogue_engine::ImportReport> =
        serde_json::from_slice(&out.stdout).unwrap_or_else(|error| panic!("{error}: {out:?}"));
    match answer.outcome {
        command_surface::Outcome::Ok(report)
        | command_surface::Outcome::Degraded { value: report, .. } => report,
        other => panic!("{other:?}"),
    }
}

#[test]
fn a_transcript_copied_out_of_a_cloud_vm_opens_by_its_page_and_shows_it() {
    let dir = tempfile::tempdir().unwrap();
    let env = crate::Fixture::under(dir.path());
    let copied = dir.path().join("copied/.claude");
    let transcript = copied.join(format!("projects/-home-user-demo/{SESSION}.jsonl"));
    write(&transcript, TRANSCRIPT);
    // An agent the session started repeats the session's page in its own
    // transcript, under the session's ID.
    let agent = transcript
        .with_extension("")
        .join("subagents/agent-h1.jsonl");
    write(
        &agent,
        &format!(
            "{}\n{}\n",
            serde_json::json!({"type":"user","uuid":"g1","isSidechain":true,"agentId":"h1",
                "sessionId":SESSION,"timestamp":"2026-03-04T08:00:04Z","entrypoint":"remote",
                "message":{"role":"user","content":"Read the parser."}}),
            serde_json::json!({"type":"attachment","uuid":"g2","parentUuid":"g1",
                "isSidechain":true,"agentId":"h1","sessionId":SESSION,
                "timestamp":"2026-03-04T08:00:04Z","entrypoint":"remote",
                "attachment":{"type":"remote_session_change","url":PAGE}}),
        ),
    );
    // What lies beside the transcripts in a VM's home is not all evidence.
    for name in [".credentials.json", ".claude.json", "sessions/371.demo.key"] {
        write(&copied.join(name), "{\"token\":\"synthetic-secret\"}");
    }
    let _daemon: crate::cli::Daemon = start_daemon(&env);

    let report = import(&env, &copied);
    let mut imported = report.imported.clone();
    imported.sort();
    assert_eq!(imported, [agent, transcript.clone()]);

    let id = format!("claude-code:{SESSION}");
    let environment_spelling = PAGE.replace("session_", "cse_");
    for name in [PAGE, &environment_spelling] {
        assert_eq!(sessions(&env, name), std::slice::from_ref(&id), "{name}");
    }
    let page = read_page(json(&cli(
        &env,
        &["--json", &format!("session:{id}"), "read"],
    )));
    let url = page
        .document
        .header
        .figures
        .iter()
        .find(|figure| figure.name == "url")
        .unwrap();
    assert_eq!(url.value, ValueState::known(PAGE.into()));
    let brief = cli(&env, &[&format!("session:{id}"), "brief"]);
    let brief = String::from_utf8(brief.stdout).unwrap();
    assert!(
        brief.contains(&format!("Provider conversation: {PAGE}")),
        "{brief}"
    );

    // The line cut short in the copy is counted, and what follows it is read.
    let text = read_text(&page.document.items);
    assert!(text.contains("Fix the date parser."), "{text}");
    assert!(text.contains("The parser now accepts ISO dates."), "{text}");

    let again = import(&env, &transcript);
    assert!(again.imported.is_empty(), "{again:?}");
    assert_eq!(again.already_stored.as_slice(), [transcript]);
    let mut stored = sessions(&env, "sessions");
    stored.sort();
    assert_eq!(stored, [id, "claude-code:agent-h1".to_owned()]);
}

#[test]
fn a_link_or_a_pointer_to_a_cloud_run_makes_no_session_of_it() {
    let dir = tempfile::tempdir().unwrap();
    let env = crate::Fixture::under(dir.path());
    let project = dir.path().join("home/.claude/projects/-home-me-demo");
    write(
        &project.join("local.jsonl"),
        &line("u1", "local", &format!("What came of {PAGE}?")),
    );
    write(
        &project.join("local/remote-agents/r1.meta.json"),
        &format!("{{\"url\":\"{PAGE}\"}}"),
    );
    let _daemon: crate::cli::Daemon = start_daemon(&env);

    assert_eq!(sessions(&env, "sessions"), ["claude-code:local"]);
    let found = cli(&env, &["--json", PAGE]);
    assert_eq!(json(&found)["error"]["code"], "not_found", "{found:?}");

    let link = dir.path().join("link.txt");
    write(&link, PAGE);
    let out = cli(&env, &["--json", "import", link.to_str().unwrap()]);
    assert!(!out.status.success(), "{out:?}");
    assert_eq!(sessions(&env, "sessions"), ["claude-code:local"]);
}
