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
    // What lies beside the transcripts in a VM's home is not all evidence.
    let secrets = [".credentials.json", ".claude.json", "sessions/371.demo.key"];
    for name in secrets {
        write(&copied.join(name), "{\"token\":\"synthetic-secret\"}");
    }
    let _daemon = start_daemon(&env);

    let report = import(&env, &copied);
    assert_eq!(
        report.imported.as_slice(),
        std::slice::from_ref(&transcript)
    );
    for name in secrets {
        let path = copied.join(name);
        assert!(
            !report
                .members
                .iter()
                .any(|member| { member.accepted.is_some() && Path::new(&member.path) == path })
        );
    }

    let id = format!("claude-code:{SESSION}");
    let environment_spelling = PAGE.replace("session_", "cse_");
    for name in [PAGE, &environment_spelling] {
        assert_eq!(sessions(&env, name), [id.clone()], "{name}");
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
    assert_eq!(sessions(&env, "sessions"), [id]);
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
    let _daemon = start_daemon(&env);

    assert_eq!(sessions(&env, "sessions"), ["claude-code:local"]);
    let found = cli(&env, &["--json", PAGE]);
    assert_eq!(json(&found)["code"], "not_found", "{found:?}");

    let link = dir.path().join("link.txt");
    write(&link, PAGE);
    let out = cli(&env, &["--json", "import", link.to_str().unwrap()]);
    assert!(!out.status.success(), "{out:?}");
    assert_eq!(sessions(&env, "sessions"), ["claude-code:local"]);
}
