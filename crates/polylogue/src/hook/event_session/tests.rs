use super::*;

/// Every use of every harness's hook event has a rule, written here from
/// the harnesses' payloads and the archive's session names: a subagent
/// event (`session_id` the parent `p1`, `agent_id` `a1`) and a main-thread
/// one (no `agent_id`). The table lists each pair once, so a harness or use
/// added without a rule here fails.
#[test]
fn each_harness_and_use_names_one_session() {
    use EventUse::*;
    use Harness::*;
    let expected: &[(EventUse, Harness, &str)] = &[
        (Capture, ClaudeCode, "claude-code:p1"),
        (Capture, Codex, "codex:p1"),
        (Capture, GeminiCli, "gemini-cli:p1"),
        (Capture, Hermes, "hermes:p1"),
        (Context, ClaudeCode, "claude-code:agent-a1"),
        (Context, Codex, "codex:a1"),
        (Context, GeminiCli, ""),
        (Context, Hermes, ""),
        (StandingAnswer, ClaudeCode, "claude-code:p1"),
        (StandingAnswer, Codex, "codex:p1"),
        (StandingAnswer, GeminiCli, "gemini-cli:p1"),
        (StandingAnswer, Hermes, "hermes:p1"),
        (Authorship, ClaudeCode, "claude-code:agent-a1"),
        (Authorship, Codex, "codex:a1"),
        (Authorship, GeminiCli, ""),
        (Authorship, Hermes, ""),
    ];
    let mut pairs = Vec::new();
    for purpose in EventUse::ALL {
        for harness in Harness::ALL {
            pairs.push((purpose, harness));
        }
    }
    assert_eq!(
        expected
            .iter()
            .map(|(u, h, _)| (*u, *h))
            .collect::<Vec<_>>(),
        pairs,
        "the table covers every use of every harness once"
    );
    for (purpose, harness, session) in expected {
        let root = SessionId::parse(&format!("{}:p1", harness.origin())).unwrap();
        assert_eq!(
            session_for(*purpose, *harness, root.clone(), Some("a1"))
                .map(|s| s.to_string())
                .unwrap_or_default(),
            *session,
            "{purpose:?} of a {harness:?} subagent event"
        );
        // A main-thread event, or an empty `agent_id`, is the payload's
        // session's for every use.
        for agent in [None, Some("")] {
            assert_eq!(
                session_for(*purpose, *harness, root.clone(), agent),
                Some(root.clone())
            );
        }
    }
}
