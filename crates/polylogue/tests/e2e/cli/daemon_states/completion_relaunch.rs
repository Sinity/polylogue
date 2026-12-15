//! A daemon of another protocol refuses completion as it refuses a tool
//! call, and the MCP server relaunches on either refusal.

use super::*;

/// The first request an older MCP server sends after an activation may be
/// a completion: it relaunches as the installed program, which answers it.
#[test]
fn an_mcp_server_older_than_the_daemon_relaunches_on_a_refused_completion() {
    let dir = tempfile::tempdir().unwrap();
    let env = crate::Fixture::new(
        &dir.path().join("archive"),
        &dir.path().join("home"),
        &dir.path().join("config"),
    );
    let _daemon = start_daemon(&env);
    let downgrading = Downgrading::start(&env, dir.path(), 1);
    let installed = std::fs::canonicalize(crate::BIN).unwrap();
    let mut mcp = Mcp::start_command(managed_command(&env, &downgrading, Some(&installed)));
    let pid = mcp.pid();
    mcp.write_raw(
        call(
            7,
            "completion/complete",
            json!({"ref": {"type": "ref/prompt", "name": "query"},
                "argument": {"name": "query", "value": "live: | measure count"},
                "_meta": {"polylogue/position": 5}}),
        )
        .as_bytes(),
    );
    let mut messages = Vec::new();
    while !messages.iter().any(|message: &Value| message["id"] == 7) {
        messages.push(mcp.next_message());
    }
    assert_eq!(downgrading.downgraded(), 1);
    let reply = messages.iter().find(|message| message["id"] == 7).unwrap();
    assert!(reply.get("error").is_none(), "{reply}");
    assert!(
        reply["result"]["completion"]["values"].as_array().is_some(),
        "{reply}"
    );
    assert_eq!(mcp.pid(), pid);
    assert!(relaunched(pid));
}
