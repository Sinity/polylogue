//! `--explain` of a named session says which step keeps it from being
//! current, from the daemon's own capture of a real file.
use crate::test_daemon::{self, Call, TestDaemon};
use polylogue_store::fault::{self, Action};
use serde_json::{Value, json};
use std::io::Write as _;

fn explained(d: &TestDaemon, selection: &str) -> Value {
    crate::protocol::into_value(
        Call::new("rows", json!({"selection": selection, "explain": true})).answer(&d.daemon),
    )
    .unwrap()["reply"]
        .take()
}

#[test]
fn explanations_agree_while_capture_is_held() {
    check("stored");
}

#[test]
fn explanations_agree_while_parsing_is_held() {
    check("parsed");
}

#[test]
fn explanations_agree_while_summaries_are_held() {
    check("summary");
}

#[test]
fn explanations_agree_while_search_is_held() {
    check("search_text");
}

fn check(step: &str) {
    let d = test_daemon::start("a question about wombats");
    let named = "session:claude-code:s1";
    let current = explained(&d, named);
    let session = &current["sessions"][0];
    assert_eq!(session["session"], "claude-code:s1", "{current}");
    assert_eq!(session["behind"], json!([]), "{current}");
    let before = &session["files"][0];
    assert_eq!(before["on_disk"], before["stored"], "{current}");
    // Never resolve matching rows just to explain a query.
    let query = explained(&d, "wombats");
    assert_eq!(query.get("sessions"), None, "{query}");

    let added = polylogue_testkit::claude_user("u2", "s1", "and one about quolls");
    fault::clear();
    let writer = d.daemon.writer();
    let commits = writer.completion_commits();
    let pause = match step {
        "summary" => Some(writer.pause_summary_for_test()),
        "stored" => {
            fault::arm("capture.writer_taken", "s1.jsonl", Action::Hold, 0, 1);
            None
        }
        "parsed" => {
            fault::arm("parse", "", Action::Hold, 0, 1);
            None
        }
        "search_text" => {
            fault::arm("search.before_apply", "", Action::Hold, 0, 1);
            None
        }
        _ => unreachable!(),
    };
    let release = fault::ReleaseOnDrop;
    std::fs::OpenOptions::new()
        .append(true)
        .open(before["path"].as_str().unwrap())
        .unwrap()
        .write_all(added.as_bytes())
        .unwrap();
    if let Some(summary) = &pause {
        summary.wait().unwrap();
        writer.finish_search().unwrap();
    } else {
        fault::wait_held();
        if step == "search_text" {
            // Search and summaries publish independently. Let only the
            // summary catch up before asking which step is behind.
            while writer.summaries_pending().unwrap() != 0 {
                commits
                    .recv_timeout(std::time::Duration::from_secs(10))
                    .unwrap();
            }
        }
    }
    let held = explained(&d, named);
    let session = &held["sessions"][0];
    assert_eq!(session["behind"], json!([step]), "{held}");
    let queries = [
        "sessions where id:claude-code:s1 | sort by last_active desc",
        "messages where session:claude-code:s1 quolls",
    ];
    for query in queries {
        assert_eq!(
            explained(&d, query)["sessions"],
            held["sessions"],
            "{query}"
        );
    }
    if matches!(step, "stored" | "parsed") {
        let old = before["stored"].as_u64().unwrap();
        let new = old + added.len() as u64;
        let file = &session["files"][0];
        assert_eq!(file["on_disk"], new, "{held}");
        assert_eq!(
            file["stored"],
            if step == "stored" { old } else { new },
            "{held}"
        );
        assert_eq!(file["parsed_to"], old, "{held}");
    }
    drop(pause);
    drop(release);
    d.wait_for(|status| status["store"]["messages"] == 2 && status["store"]["search_pending"] == 0);
    fault::clear();
    let after = explained(&d, named);
    assert_eq!(after["sessions"][0]["behind"], json!([]), "{after}");
    for query in queries {
        assert_eq!(
            explained(&d, query)["sessions"],
            after["sessions"],
            "{query}"
        );
    }
}
