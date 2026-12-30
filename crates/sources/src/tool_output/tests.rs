use super::*;
use crate::parse::{ParseStep, run_document};

fn session(id: &str) -> SessionId {
    SessionId::parse(id).unwrap()
}

fn parsed(path: &Path, bytes: &[u8]) -> ParseStep {
    let origin = crate::origin::by_name(crate::origin::TOOL_CONTEXT).unwrap();
    let Some(Parse::Document(parser)) = origin.open_input(path, "input", 1, false) else {
        panic!("{} has a parse", path.display());
    };
    run_document(parser.as_ref(), bytes).unwrap()
}

#[test]
fn a_path_outside_the_sessions_directory_names_no_file() {
    let own = session("gemini-cli:s1");
    let named = |path: &str| named(path, &["tool-outputs", "session-s1"], own.clone());
    assert_eq!(
        named("/home/op/.gemini/tmp/ab/tool-outputs/session-s1/out.txt"),
        Some(OutputFile {
            session: own.clone(),
            name: "out.txt".into()
        })
    );
    for path in [
        "/home/op/.gemini/tmp/ab/tool-outputs/session-s2/out.txt",
        "/home/op/.gemini/tmp/ab/tool-outputs/session-s1/../session-s2/out.txt",
        "/home/op/.gemini/tmp/ab/tool-outputs/session-s1/deeper/out.txt",
        "/etc/passwd",
        "out.txt",
        "",
    ] {
        assert_eq!(named(path), None, "{path}");
    }
}

#[test]
fn sidecar_without_its_result_stays_an_event() {
    for (path, id, call) in [
        (
            "/home/op/.gemini/tmp/ab/tool-outputs/session-s1/run_shell_command_1_0.txt",
            "gemini-cli:s1",
            None,
        ),
        (
            "/home/op/.grok/sessions/%2Fwork/s2/terminal/call_7.log",
            "grok-cli:s2",
            Some("call_7"),
        ),
    ] {
        let path = Path::new(path);
        let step = parsed(path, b"every line\n");
        let event = &step.output.events[0].event;
        assert_eq!(event.session, Some(session(id)));
        assert_eq!(event.kind, "tool_output_file");
        assert_eq!(event.range, Some((0, 11)));
        assert_eq!(event.data["size"], 11);
        assert_eq!(event.data["call_id"].as_str(), call);
        assert_eq!(
            event.data["file"].as_str(),
            path.file_name().unwrap().to_str()
        );
    }
}

#[test]
fn a_workflow_run_is_an_event_of_the_session_that_ran_it() {
    let step = parsed(
        Path::new("/home/op/.claude/projects/-w/s1/workflows/wf_1.json"),
        br#"{"runId":"wf_1","timestamp":"2026-03-01T10:00:00Z","status":"completed",
            "script":"export const meta = {}","agentCount":1,"workflowProgress":[
            {"type":"workflow_phase","index":1},
            {"type":"workflow_agent","agentId":"w2","attempt":2,"state":"done","promptPreview":"count"}]}"#,
    );
    let event = &step.output.events[0].event;
    assert_eq!(event.session, Some(session("claude-code:s1")));
    assert_eq!(event.kind, "workflow_run");
    assert_eq!(
        event.data,
        serde_json::json!({"runId": "wf_1", "status": "completed", "agentCount": 1,
            "agents": [{"agentId": "w2", "attempt": 2, "state": "done"}]})
    );
}

#[test]
fn an_agents_artifact_is_a_document_of_its_conversation() {
    let path = Path::new("/home/op/.gemini/antigravity/brain/c1/plan.md");
    let step = parsed(path, b"# Plan");
    let document = &step.output.documents[0].document;
    assert_eq!(document.purpose, polylogue_model::DocumentPurpose::Context);
    assert_eq!(document.title.as_deref(), Some("plan.md"));
    assert_eq!(document.metadata["session"], "antigravity:c1");
}
