use super::*;
use serde_json::json;

fn hook(event: &str, call: &str, start: u64, read: Option<u64>) -> (String, Json) {
    let mut data = json!({"boot_id": "b", "harness_pid": 7, "harness_start": start});
    if !call.is_empty() {
        data["tool_use_id"] = json!(call);
    }
    if let Some(read) = read {
        data[HARNESS_READING] = json!({"logical_read_bytes": read, "cpu_ms": 1});
    }
    (format!("hook_{event}"), data)
}

fn run(lines: &[(String, Json)]) -> Vec<CallUsage> {
    let mut calls = RunningCalls::default();
    lines
        .iter()
        .zip(1..)
        .filter_map(|((kind, data), at)| calls.apply(kind, at, data))
        .collect()
}

#[test]
fn a_call_used_what_the_counters_grew_by_between_its_start_and_its_end() {
    let used = run(&[
        hook("pre_tool_use", "a", 5, Some(100)),
        hook("post_tool_use", "a", 5, Some(175)),
        hook("pre_tool_use", "b", 5, Some(200)),
        hook("post_tool_use_failure", "b", 5, Some(200)),
    ]);
    assert_eq!(used[0].used.logical_read_bytes, Some(75));
    // Read and unchanged is zero; a counter no reading held stays unknown.
    assert_eq!(used[1].used.logical_read_bytes, Some(0));
    assert_eq!(used[1].used.storage_read_bytes, None);
    assert_eq!((used[0].started_at, used[0].ended_at), (Some(1), 2));
    assert!(used.iter().all(|call| !call.overlapped));
}

#[test]
fn calls_running_together_are_overlapped_and_a_finished_turn_leaves_none_running() {
    let used = run(&[
        hook("pre_tool_use", "a", 5, Some(0)),
        hook("pre_tool_use", "b", 5, Some(1)),
        hook("post_tool_use", "a", 5, Some(2)),
        hook("post_tool_use", "b", 5, Some(3)),
        // The operator stopped this one: no end is ever reported.
        hook("pre_tool_use", "stopped", 5, Some(4)),
        hook("interrupt", "", 5, None),
        hook("pre_tool_use", "c", 5, Some(5)),
        hook("post_tool_use", "c", 5, Some(6)),
    ]);
    assert_eq!(
        used.iter()
            .map(|call| (call.call_id.as_str(), call.overlapped))
            .collect::<Vec<_>>(),
        [("a", true), ("b", true), ("c", false)]
    );
}

#[test]
fn a_call_without_two_readings_of_one_process_states_why_it_has_no_figures() {
    let used = run(&[
        hook("post_tool_use", "unseen", 5, Some(9)),
        hook("pre_tool_use", "resumed", 5, Some(1)),
        // The same pid with another start time is another process.
        hook("post_tool_use", "resumed", 6, Some(9)),
        hook("pre_tool_use", "unread", 5, None),
        hook("post_tool_use", "unread", 5, Some(9)),
        // Lines from before counters were recorded.
        hook("pre_tool_use", "old", 5, None),
        hook("post_tool_use", "old", 5, None),
    ]);
    assert_eq!(used.len(), 3);
    for call in &used {
        assert_eq!(call.used, Counters::default(), "{}", call.call_id);
        assert!(call.unavailable.is_some(), "{}", call.call_id);
    }
}
