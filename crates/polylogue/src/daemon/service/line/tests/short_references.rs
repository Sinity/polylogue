//! A short session reference, `origin:` and the start of a native ID, names
//! the one session whose ID starts with it, on every surface.
use super::*;

const FIRST: &str = "claude-code:7ea43111-0000-4000-8000-000000000001";
const SECOND: &str = "claude-code:7ea43222-0000-4000-8000-000000000002";

/// `s1` and two sessions whose native IDs share their first five
/// characters.
fn sessions_with_native_ids() -> TestDaemon {
    test_daemon::start_with_sources_and_workers(
        "first prompt",
        &|home| {
            for (session, prompts) in [(FIRST, 2), (SECOND, 3)] {
                let id = session.strip_prefix("claude-code:").unwrap();
                let lines: String = (0..prompts)
                    .map(|n| {
                        polylogue_testkit::claude_user(
                            &format!("{id}-u{n}"),
                            id,
                            &format!("prompt {n}"),
                        )
                    })
                    .collect();
                std::fs::write(home.join(format!(".claude/projects/-p/{id}.jsonl")), lines)
                    .unwrap();
            }
        },
        5,
        2,
    )
}

fn read(d: &TestDaemon, selection: &str) -> command_surface::Answer<Value> {
    Call::new(
        "rows",
        json!({"selection":selection,"steps":[{"verb":"read","budget":100000}]}),
    )
    .answer(&d.daemon)
}

#[test]
fn an_origin_and_id_prefix_names_its_session() {
    let d = sessions_with_native_ids();
    let page = crate::test_answers::read(read(&d, "claude-code:7ea43111"));
    assert_eq!(page.document.header.target, format!("session:{FIRST}"));
    assert_eq!(
        page.document.header.target,
        crate::test_answers::read(read(&d, FIRST))
            .document
            .header
            .target
    );
    // The typed form, and a reference a person named one by one.
    crate::test_answers::read(read(&d, "session:claude-code:7ea43222"));
    let listed = crate::test_answers::line(
        Call::new(
            "rows",
            json!({"references":["claude-code:7ea43111"],"steps":[{"verb":"tag","name":"kept"}]}),
        )
        .by_operator()
        .answer(&d.daemon),
    );
    assert_eq!(
        listed["reply"]["resolved"]["first"],
        json!([format!("session:{FIRST}")])
    );
    // An MCP tool call with the same selection reads the same session.
    let archive = polylogue_store::Archive::at(&d.daemon.archive.root);
    let mcp = crate::mcp::tests::structured_call_as(
        &archive,
        "rows",
        json!({"selection":"claude-code:7ea43111","steps":[{"verb":"read","budget":100000}]})
            .as_object()
            .unwrap()
            .clone(),
        "short-reference",
    );
    assert_eq!(
        crate::test_answers::read(mcp).document.header.target,
        format!("session:{FIRST}")
    );
    // A listing gives each row's short reference, which reads the row's
    // session when typed back.
    let listing = crate::test_answers::ok(
        Call::new(
            "rows",
            json!({"selection":"sessions | sort by id","fields":["id"]}),
        )
        .answer(&d.daemon),
    );
    assert_eq!(
        listing["reply"]["short_references"],
        json!([
            "claude-code:7ea43111",
            "claude-code:7ea43222",
            "claude-code:s1"
        ])
    );
    for (short, id) in [
        ("claude-code:7ea43111", FIRST),
        ("claude-code:7ea43222", SECOND),
    ] {
        assert_eq!(
            crate::test_answers::read(read(&d, short))
                .document
                .header
                .target,
            format!("session:{id}")
        );
    }
    // A prefix two sessions share names neither, and says which they are.
    let shared = refusal(read(&d, "claude-code:7ea43"));
    assert_eq!(shared.code.as_deref(), Some("ambiguous"), "{shared:?}");
    assert_eq!(
        shared.candidates(),
        [format!("session:{FIRST}"), format!("session:{SECOND}")]
    );
    // A prefix of no session is the reference as written, which is not found.
    let missing = crate::test_answers::refusal(read(&d, "claude-code:7ea4f"));
    assert_eq!(missing.code.as_deref(), Some("not_found"), "{missing:?}");
}
