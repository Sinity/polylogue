//! What agents paste into a search: every string gets rows or an error
//! that names the problem and gives a corrected query, and a reference
//! that could name several sessions names none of them.

use super::*;

/// Bare words, a pasted session ID with and without its origin, a chat
/// URL and a quoted phrase return rows; unbalanced quotes and
/// parentheses, a misspelt field and a misspelt unit are refused with a
/// corrected query that runs.
pub(super) fn every_agent_string_gets_rows_or_a_corrected_query(w: &WriterArchive) {
    for text in [
        "chrono",
        "use chrono",
        "7f3a2c10-0002-4000-8000-000000000002",
        "claude-code:7f3a2c10-0002-4000-8000-000000000002",
        "https://chatgpt.com/c/68f0a1b2-0007-8000-8000-000000000007",
        "\"use chrono\"",
        "messages where \"tomorrow at noon\"",
    ] {
        let v =
            run_q(w, ask(text)).unwrap_or_else(|f| panic!("{text}: {} {}", f.code(), f.message));
        assert!(
            !v["rows"].as_array().unwrap().is_empty(),
            "{text}: no rows: {v}"
        );
    }
    for text in [
        "\"fix the parser",
        "fix the \"parser",
        "(origin:codex OR origin:chatgpt",
        "reop:morrow",
        "messges where cargo",
        "sesions where repo:morrow",
    ] {
        let f = run_q(w, ask(text))
            .map(|v| panic!("{text} was answered: {v}"))
            .unwrap_err();
        assert!(!f.message.is_empty(), "{text}: no message");
        let suggestion = crate::protocol::suggestion_text(&f)
            .unwrap_or_else(|| panic!("{text}: no corrected query: {} {}", f.code(), f.message))
            .into_owned();
        if let Err(again) = run_q(w, ask(&suggestion)) {
            panic!(
                "{text}: the corrected query {suggestion:?} fails too: {} {}",
                again.code(),
                again.message
            );
        }
    }
}

/// A prefix two sessions share is refused listing both, even when a note
/// names one of them; a full ID that is also the prefix of another names
/// only itself.
#[test]
fn a_reference_two_sessions_share_is_refused_listing_both() {
    let mut w = morrow();
    w.note(
        "decision",
        None,
        Some("the one meant"),
        "session:claude-code:7f3a2c10-0002-4000-8000-000000000002",
    );
    for text in [
        "7f3a2c10-000",
        "claude-code:7f3a2c10-000",
        "messages where session:claude-code:7f3a2c10-000",
        "id:claude-code:7f3a2c10-000",
        "parent:claude-code:7f3a2c10-000",
        "root:claude-code:7f3a2c10-000",
        "continues:claude-code:7f3a2c10-000",
        "continued_by:claude-code:7f3a2c10-000",
        "connected:claude-code:7f3a2c10-000",
        "tool_calls where child:claude-code:7f3a2c10-000",
        "session_links where parent:claude-code:7f3a2c10-000",
        "session_links where child:claude-code:7f3a2c10-000",
        "deliveries where recipient:claude-code:7f3a2c10-000",
    ] {
        let f = run_q(&w, ask(text))
            .map(|v| panic!("{text} was answered: {v}"))
            .unwrap_err();
        assert_eq!(f.code(), "ambiguous", "{text}: {}", f.message);
        let ids = f.candidates();
        let expected: std::collections::BTreeSet<String> = [1, 2, 4]
            .into_iter()
            .map(|n| format!("claude-code:7f3a2c10-000{n}-4000-8000-00000000000{n}"))
            .collect();
        assert_eq!(
            ids.iter()
                .cloned()
                .collect::<std::collections::BTreeSet<_>>(),
            expected,
            "{text}"
        );
        for id in ids {
            assert!(
                f.message.contains(id.as_str()),
                "{text}: {} lacks {id}",
                f.message
            );
        }
    }
    let copy = "claude-code:7f3a2c10-0002-4000-8000-000000000002-copy";
    w.write_session(
        session_with(copy, SessionKind::Main, None, None, at(9, 9)),
        vec![msg(copy, "claude-code:copy1", Role::User, "copy", at(9, 9))],
    );
    for text in [
        "claude-code:7f3a2c10-0002-4000-8000-000000000002",
        "7f3a2c10-0002-4000-8000-000000000002",
    ] {
        assert_eq!(ids(&q(&w, text)), ["#2"], "{text}");
    }
    let f = run_q(&w, ask("claude-code:7f3a2c10-9999")).unwrap_err();
    assert_eq!(f.code(), "not_found", "{}", f.message);
}
