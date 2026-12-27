use super::*;
use serde_json::json;

const A: &str = "1111111111111111111111111111111111111111";
const B: &str = "2222222222222222222222222222222222222222";
const C: &str = "3333333333333333333333333333333333333333";
const LOG: &str = "/r/.git/logs/HEAD";

fn entry(position: u64, before: &str, after: &str) -> HeadMove {
    HeadMove {
        position,
        before: before.into(),
        after: after.into(),
        at: 100,
        action: "commit".into(),
    }
}

fn log(size: u64, from: Option<u64>, entries: Vec<HeadMove>) -> HeadLog {
    HeadLog {
        log: LOG.into(),
        directory: "/r".into(),
        size: Some(size),
        from,
        entries,
        unavailable: None,
    }
}

fn logs(log: HeadLog) -> HeadLogs {
    HeadLogs {
        logs: vec![log],
        ..HeadLogs::default()
    }
}

fn call(start: Option<HeadLogs>, end: Option<HeadLogs>) -> Vec<HeadWindow> {
    let mut open = OpenWindows::default();
    let line = |logs: Option<HeadLogs>| {
        let mut data = json!({"tool_use_id": "call"});
        if let Some(logs) = logs {
            data[HEAD_LOG] = serde_json::to_value(logs).unwrap();
        }
        data
    };
    assert!(open.apply("hook_pre_tool_use", 1, &line(start)).is_empty());
    open.apply("hook_post_tool_use", 9, &line(end))
}

fn moved(windows: &[HeadWindow]) -> Result<Vec<&str>, &str> {
    let [window] = windows else {
        panic!("one window, not {windows:?}")
    };
    match &window.unavailable {
        Some(reason) => Err(reason),
        None => Ok(window.moves.iter().map(|m| m.after.as_str()).collect()),
    }
}

#[test]
fn only_entries_past_the_first_size_appeared_during_the_call() {
    let end = || logs(log(300, Some(0), vec![entry(0, A, B), entry(150, B, C)]));
    assert_eq!(
        moved(&call(Some(logs(log(150, None, vec![]))), Some(end()))),
        Ok(vec![C])
    );
    assert_eq!(
        moved(&call(Some(logs(log(300, None, vec![]))), Some(end()))),
        Ok(vec![])
    );
}

#[test]
fn a_window_that_was_not_fully_read_names_no_entry() {
    let cut = logs(log(900, Some(600), vec![entry(600, A, B)]));
    let shorter = logs(log(100, Some(0), vec![entry(0, A, B)]));
    let unread = logs(HeadLog {
        size: None,
        unavailable: Some("permission denied".into()),
        ..log(0, None, vec![])
    });
    let start = || logs(log(150, None, vec![]));
    for (start, end, reason) in [
        (
            Some(start()),
            Some(cut),
            "the HEAD log grew by more than one hook line reads",
        ),
        (
            Some(start()),
            Some(shorter.clone()),
            "the HEAD log got shorter during the call",
        ),
        (Some(start()), Some(unread.clone()), "permission denied"),
        (Some(unread), Some(shorter.clone()), "permission denied"),
        (
            Some(start()),
            None,
            "the HEAD log was not read at the call's end",
        ),
        (
            None,
            Some(shorter.clone()),
            "the HEAD log was not read at the call's start",
        ),
        // The call's directory was another one at its start.
        (
            Some(HeadLogs::default()),
            Some(shorter),
            "the HEAD log was not read at the call's start",
        ),
    ] {
        assert_eq!(moved(&call(start, end)), Err(reason));
    }
}

#[test]
fn a_worktree_made_during_the_call_is_new_from_its_first_entry() {
    let start = HeadLogs {
        outside: vec!["/r".into()],
        ..HeadLogs::default()
    };
    let end = logs(log(150, Some(0), vec![entry(0, A, B)]));
    assert_eq!(moved(&call(Some(start), Some(end))), Ok(vec![B]));
}

#[test]
fn lines_without_a_head_log_and_other_events_give_no_window() {
    assert!(call(None, None).is_empty());
    let mut open = OpenWindows::default();
    assert!(open.apply("hook_stop", 1, &json!({})).is_empty());
    assert!(
        open.apply("process_started", 1, &json!({"tool_use_id": "call"}))
            .is_empty()
    );
}

#[test]
fn git_in_an_unread_directory_leaves_a_window_without_a_log() {
    for (logs, reason) in [
        (
            HeadLogs {
                unresolved: true,
                ..HeadLogs::default()
            },
            UNRESOLVED,
        ),
        (
            HeadLogs {
                omitted: 2,
                ..HeadLogs::default()
            },
            CUT,
        ),
    ] {
        let windows = call(Some(logs.clone()), Some(logs));
        assert_eq!(moved(&windows), Err(reason));
        assert_eq!(windows[0].log, "");
    }
}

/// A failed call can have no end line. It may have made what other calls saw,
/// so its turn's end leaves a window that says so.
#[test]
fn a_call_without_an_end_line_is_unknown_until_its_own_turn_ends() {
    let start = |id: &str, agent: Option<&str>| json!({"tool_use_id": id, "agent_id": agent, "head_log": logs(log(150, None, vec![]))});
    let left = |windows: Vec<HeadWindow>| -> Vec<_> {
        windows
            .into_iter()
            .map(|w| (w.call_id, w.log, w.started_at, w.ended_at, w.unavailable))
            .collect()
    };
    let row = |id: &str, at: i64, until: i64| {
        (
            id.to_owned(),
            LOG.to_owned(),
            Some(at),
            until,
            Some(NO_END.to_owned()),
        )
    };
    let mut open = OpenWindows::default();
    open.apply("hook_pre_tool_use", 1, &start("own", None));
    open.apply("hook_pre_tool_use", 2, &start("inner", Some("helper")));
    let prompt = open.apply("hook_user_prompt_submit", 3, &json!({}));
    assert_eq!(prompt, [], "a prompt can arrive while a call runs");
    assert_eq!(
        left(open.apply("hook_stop", 4, &json!({}))),
        [row("own", 1, 4)]
    );
    let compacted = json!({"source": "compact"});
    assert_eq!(open.apply("hook_session_start", 5, &compacted), []);
    assert_eq!(
        left(open.apply("hook_subagent_stop", 6, &json!({"agent_id": "helper"}))),
        [row("inner", 2, 6)]
    );
    open.apply("hook_pre_tool_use", 7, &start("last", Some("helper")));
    assert_eq!(
        left(open.apply("hook_session_end", 8, &json!({}))),
        [row("last", 7, 8)]
    );
    assert_eq!(open, OpenWindows::default());
}

#[test]
fn a_log_line_is_read_without_its_name_address_and_subject() {
    let line =
        format!("{A} {B} A > Name <a@example.org> 1700000000 +0100\tcommit (amend): Fix: it");
    let read = HeadMove::parse(7, &line).unwrap();
    assert_eq!(
        (
            read.position,
            read.before.as_str(),
            read.after.as_str(),
            read.at,
            read.action.as_str()
        ),
        (7, A, B, 1_700_000_000, "commit (amend)")
    );
    // A linked worktree's first entry has no message.
    let line = format!("{A} {B} N <a@example.org> 5 +0000");
    assert_eq!(HeadMove::parse(0, &line).unwrap().action, "");
    assert_eq!(HeadMove::parse(0, "not a log line"), None);
    assert_eq!(HeadMove::parse(0, &line[1..]), None);
}

#[test]
fn a_move_to_a_commit_that_was_there_creates_none() {
    let creates = |action: &str| {
        HeadMove {
            action: action.into(),
            ..entry(0, A, B)
        }
        .creates()
    };
    for action in [
        "commit",
        "commit (amend)",
        "commit (initial)",
        "commit (merge)",
        "cherry-pick",
        "revert",
        "am",
        "rebase (pick)",
        "rebase (reword)",
    ] {
        assert!(creates(action), "{action}");
    }
    for action in [
        "",
        "checkout",
        "reset",
        "pull",
        "rebase (start)",
        "rebase (finish)",
        "merge topic",
    ] {
        assert!(!creates(action), "{action}");
    }
}
