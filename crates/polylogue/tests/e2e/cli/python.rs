//! The Python client consumes the same public answers as the CLI.
use super::*;

#[test]
fn the_python_client_reads_and_continues_the_real_daemons_answers() {
    let dir = tempfile::tempdir().unwrap();
    let home = dir.path().join("home");
    let archive = dir.path().join("archive");
    let config = dir.path().join("config");
    let project = home.join(".claude/projects/-python");
    std::fs::create_dir_all(&project).unwrap();
    std::fs::write(
        project.join("python.jsonl"),
        polylogue_testkit::claude_user("u1", "python", "a synthetic Python client session"),
    )
    .unwrap();
    std::fs::write(
        project.join("python-pages.jsonl"),
        polylogue_testkit::claude_user(
            "u-pages",
            "python-pages",
            &"Python λ🙂 continuation. ".repeat(300),
        ),
    )
    .unwrap();
    use base64::Engine as _;
    let image = serde_json::json!({"type":"user","uuid":"image","sessionId":"python-image",
        "message":{"role":"user","content":[{"type":"image","source":{"type":"base64","media_type":"image/png",
        "data":base64::engine::general_purpose::STANDARD.encode(b"synthetic Python attachment")}}]}});
    std::fs::write(project.join("python-image.jsonl"), format!("{image}\n")).unwrap();
    let env = crate::Fixture::new(archive.as_path(), home.as_path(), config.as_path());
    let _daemon: crate::cli::Daemon = start_daemon(&env);
    wait_status(&env, |s| s["store"]["messages"].as_u64() == Some(3));
    let python = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../clients/python");
    let mut command = Command::new("python3");
    env.environment(&mut command);
    command
        .arg(python.join("tests/integration.py"))
        .arg(&archive)
        .arg(crate::BIN)
        .env("PYTHONPATH", &python)
        .env("PYTHONDONTWRITEBYTECODE", "1");
    let result = command.output().unwrap();
    assert!(result.status.success(), "{result:?}");
}

#[test]
fn python_ready_self_is_bound_to_the_cli_peer_on_either_socket_route() {
    use super::live_acts::{CALLER, as_agent};
    let dir = tempfile::tempdir().unwrap();
    let home = dir.path().join("home");
    let archive = dir.path().join("archive");
    let project = home.join(".claude/projects/-python");
    std::fs::create_dir_all(&project).unwrap();
    std::fs::write(
        project.join(format!("{CALLER}.jsonl")),
        polylogue_testkit::claude_user("u1", CALLER, "synthetic caller"),
    )
    .unwrap();
    let env = crate::Fixture::new(&archive, &home, &dir.path().join("config"));
    let _daemon: crate::cli::Daemon = start_daemon(&env);
    wait_status(&env, |s| s["store"]["messages"].as_u64() == Some(1));
    let python = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../clients/python");
    for identified in [false, true] {
        let mut command = Command::new("python3");
        env.environment(&mut command);
        if identified {
            as_agent(&env, &mut command);
        }
        let result = command.env("PYTHONPATH", &python).args(["-B", "-c", r#"
import sys
from polylogue import Client, Refused
binary, archive, expected = sys.argv[1:]
client = Client(archive, executable=binary)
for socket in [None, client.status().data["value"]["socket"]]:
    target = Client(archive, executable=binary, socket=socket)
    request = {"operation": "rows", "request_id": "mcp-derived:synthetic", "arguments": {"selection": "sessions"}}
    def author(answer):
        return answer.data["value"]["reply"]["resolved"]["context"]["authorship"]
    observed = author(target.follow_read(request))
    assert observed == author(target.query("sessions")), observed
    assert observed["via"] == "cli", observed
    if expected:
        assert observed["author"] == "agent:" + expected, observed
    request["arguments"]["selection"] = "self"
    for read in (lambda: target.query("self"), lambda: target.follow_read(request)):
        try:
            rows = read().data["value"]["reply"]["rows"]
        except Refused as error:
            assert not expected and error.kind == "not_found", error.answer
        else:
            assert expected and [row["id"] for row in rows] == [expected], rows
"#]).arg(crate::BIN).arg(&archive)
            .arg(if identified {format!("claude-code:{CALLER}")} else {String::new()})
            .output().unwrap();
        assert!(result.status.success(), "{result:?}");
    }
}
