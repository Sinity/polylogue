//! Figures against answers worked out by hand.
use crate::fixture::writer::{WriterArchive, event, message, result_block, sid};
use polylogue_model::{
    Block, ErrorReason, Json, Output, Role, Session, SessionKind, ToolAction, ToolOutcome,
};
use serde_json::json;

const MINUTE: i64 = 60_000;

fn call(id: &str, tool: &str, action: ToolAction, run_by_script: bool) -> Block {
    Block::ToolCall {
        written_text: None,
        run_by_script,
        call_id: Some(id.into()),
        tool: Some(tool.into()),
        action,
        input: Json::Null,
        command: None,
        path: None,
    }
}

/// A code cell counts through the commands it ran, so it does not count
/// itself; one that ran none before its result, or has no result, does.
#[test]
fn a_code_cell_counts_unless_a_command_it_ran_does() {
    let failed = || ToolOutcome::Error {
        reason: Some(ErrorReason::ExitCode(1)),
    };
    let model = |id: &str, at: i64, block: Block| {
        message(id, "s", Role::Assistant, at * MINUTE, vec![block])
    };
    let results =
        |id: &str, at: i64, blocks: Vec<Block>| message(id, "s", Role::User, at * MINUTE, blocks);
    let mut w = WriterArchive::new();
    w.write(
        "s",
        vec![
            message(
                "prompt",
                "s",
                Role::User,
                MINUTE,
                vec![Block::Text { text: "go".into() }],
            ),
            // Ran `one` before its result.
            model("a", 2, call("cell-1", "exec", ToolAction::Code, false)),
            model("b", 3, call("one", "shell", ToolAction::Shell, true)),
            results(
                "c",
                4,
                vec![
                    result_block("cell-1", failed(), "failed"),
                    result_block("one", failed(), "failed"),
                ],
            ),
            // Its result came before `two` ran.
            model("d", 5, call("cell-2", "exec", ToolAction::Code, false)),
            results("e", 6, vec![result_block("cell-2", failed(), "failed")]),
            model("f", 7, call("two", "shell", ToolAction::Shell, true)),
            results("g", 8, vec![result_block("two", ToolOutcome::Ok, "fine")]),
            // Never answered.
            model("h", 9, call("cell-3", "exec", ToolAction::Code, false)),
        ],
    );
    assert_eq!(
        w.rows("SELECT tool_call_count, error_count, tool_counts FROM session"),
        [json!({
            "tool_call_count": 4,
            "error_count": 2,
            "tool_counts": r#"[["exec","error",1],["exec","unknown",1],["shell","error",1],["shell","ok",1]]"#,
        })]
    );
    // Completion offers every tool named, whether its calls count or not.
    assert_eq!(
        w.rows("SELECT value, count FROM session_field_count WHERE field = 'tool' ORDER BY value"),
        [
            json!({"value": "exec", "count": 3}),
            json!({"value": "shell", "count": 2}),
        ]
    );
    assert_eq!(
        w.rows("SELECT tool_sum_ms, tool_no_result FROM session_timing"),
        [json!({"tool_sum_ms": 3 * MINUTE, "tool_no_result": 1})]
    );
    assert_eq!(
        w.rows("SELECT key, ms FROM session_party_time WHERE party = 'tool' ORDER BY key"),
        [
            json!({"key": "code", "ms": MINUTE}),
            json!({"key": "shell", "ms": 2 * MINUTE}),
        ]
    );
}

fn live_lines(w: &mut WriterArchive, lines: &[(&str, i64, Json)]) {
    let lines = lines.to_vec();
    w.append_output(
        "spool",
        "hook-spool",
        "/spool",
        lines.len() as u64,
        |start| Output {
            sessions: vec![Session::new(sid("p"), SessionKind::Main)],
            events: lines
                .into_iter()
                .zip(start..)
                .map(|((kind, at, data), offset)| {
                    let mut event = event("claude-code:p", kind, at * MINUTE, None);
                    event.range = Some((offset, offset + 1));
                    event.data = data;
                    event.into()
                })
                .collect(),
            ..Output::default()
        },
    );
}

/// A process keeps its first start, its first end and the facts of its
/// latest start line; the session's end closes only what still ran.
#[test]
fn a_process_has_one_row_whatever_its_lines_arrive_in() {
    let process = |pid: i64, more: Json| {
        let mut data = json!({"boot_id": "boot-a", "pid": pid, "start": 7});
        data.as_object_mut()
            .unwrap()
            .extend(more.as_object().unwrap().clone());
        data
    };
    let earlier = [
        (
            "process_started",
            1,
            process(
                10,
                json!({"role": "harness", "comm": "claude", "cwd": "/w", "argv": ["claude", "-c"]}),
            ),
        ),
        (
            "process_started",
            2,
            process(11, json!({"ppid": 10, "comm": "sh"})),
        ),
        ("process_ended", 3, process(11, json!({}))),
        ("process_ended", 4, process(11, json!({}))),
    ];
    let later = [
        // The same process after it changed parent and replaced its program.
        (
            "process_started",
            5,
            process(11, json!({"ppid": 27, "comm": "bash"})),
        ),
        ("process_ended", 6, process(99, json!({}))),
        ("process_started", 7, json!({"pid": 13, "start": 7})),
        ("process_root_gone", 8, process(10, json!({}))),
        ("process_started", 9, process(12, json!({"ppid": 1}))),
        ("hook_session_end", 10, json!({})),
    ];
    let expected = [
        json!({"pid": 10, "parent_pid": null, "comm": "claude", "argv": r#"["claude","-c"]"#,
               "cwd": "/w", "role": "harness", "started": 1, "ended": 8}),
        json!({"pid": 11, "parent_pid": 27, "comm": "bash", "argv": null,
               "cwd": null, "role": "child", "started": 2, "ended": 3}),
        json!({"pid": 12, "parent_pid": 1, "comm": null, "argv": null,
               "cwd": null, "role": "child", "started": 9, "ended": 10}),
    ];
    for steps in [[&earlier[..], &later[..]], [&later[..], &earlier[..]]] {
        let mut w = WriterArchive::new();
        for step in steps {
            live_lines(&mut w, step);
        }
        assert_eq!(
            w.rows(&format!(
                "SELECT pid, parent_pid, comm, argv, cwd, role, started_at / {MINUTE} AS started,
                        ended_at / {MINUTE} AS ended
                 FROM live_process ORDER BY pid"
            )),
            expected
        );
    }
}

/// Readings and finished calls are the same rows whichever lines come first,
/// and a pid used again is another process.
#[test]
fn counter_rows_do_not_depend_on_the_order_lines_arrive_in() {
    let line = |start: i64, name: &str, key: &str, bytes: u64, call: Option<&str>| {
        let mut data = json!({"boot_id": "boot-a", (name): 11,
            (if name == "pid" { "start" } else { "harness_start" }): start,
            (key): {"logical_read_bytes": bytes, "storage_read_bytes": 0}});
        if let Some(call) = call {
            data["tool_use_id"] = json!(call);
        }
        data
    };
    let hook = |bytes, call| line(7, "harness_pid", "harness_usage", bytes, Some(call));
    let earlier = [
        ("process_started", 1, line(7, "pid", "usage", 10, None)),
        ("hook_pre_tool_use", 2, hook(20, "a")),
        ("hook_pre_tool_use", 3, hook(30, "b")),
    ];
    let later = [
        ("hook_post_tool_use", 4, hook(100, "a")),
        ("hook_post_tool_use", 5, hook(130, "b")),
        ("process_ended", 6, line(7, "pid", "usage", 140, None)),
        ("process_started", 7, line(9, "pid", "usage", 1, None)),
    ];
    for steps in [[&earlier[..], &later[..]], [&later[..], &earlier[..]]] {
        let mut w = WriterArchive::new();
        for step in steps {
            live_lines(&mut w, step);
        }
        assert_eq!(
            w.rows("SELECT start, logical_read_bytes AS read FROM live_reading ORDER BY at"),
            [
                json!({"start": 7, "read": 10}),
                json!({"start": 7, "read": 140}),
                json!({"start": 9, "read": 1}),
            ]
        );
        assert_eq!(
            w.rows(
                "SELECT call_id, logical_read_bytes AS read, storage_read_bytes AS stored,
                        cpu_ms, overlapped, unavailable FROM live_call ORDER BY call_id"
            ),
            [
                json!({"call_id": "a", "read": 80, "stored": 0, "cpu_ms": null,
                       "overlapped": 1, "unavailable": null}),
                json!({"call_id": "b", "read": 100, "stored": 0, "cpu_ms": null,
                       "overlapped": 1, "unavailable": null}),
            ]
        );
    }
}

/// An interval is closed by the next line in time, also when that line was
/// stored first.
#[test]
fn an_interval_ends_at_the_next_line_in_time() {
    let mut w = WriterArchive::new();
    live_lines(&mut w, &[("hook_stop", 2, json!({}))]);
    live_lines(&mut w, &[("hook_permission_request", 1, json!({}))]);
    assert_eq!(
        w.rows(&format!(
            "SELECT aspect, value, started_at / {MINUTE} AS started, ended_at / {MINUTE} AS ended,
                    closed_by
             FROM live_interval ORDER BY aspect"
        )),
        [
            json!({"aspect": "activity", "value": "waiting", "started": 1, "ended": 2,
                   "closed_by": "hook_stop"}),
            json!({"aspect": "waiting_on", "value": "permission", "started": 1, "ended": 2,
                   "closed_by": "hook_stop"}),
        ]
    );
}

#[test]
fn damaged_process_arguments_are_not_an_empty_command() {
    let mut w = WriterArchive::new();
    live_lines(
        &mut w,
        &[(
            "process_started",
            1,
            json!({"boot_id":"boot-a","pid":11,"start":7,"argv":["bash"]}),
        )],
    );
    let index = rusqlite::Connection::open(w.archive.paths.index_db()).unwrap();
    assert_eq!(
        index
            .execute("UPDATE live_process SET argv='['", [])
            .unwrap(),
        1
    );
    let pool = w.reads().unwrap();
    let reader = pool.reader().unwrap();
    assert!(reader.live_detail("claude-code:p", MINUTE).is_err());
}

#[test]
fn unavailable_process_arguments_do_not_break_the_live_card() {
    let mut w = WriterArchive::new();
    live_lines(
        &mut w,
        &[(
            "process_started",
            1,
            json!({"boot_id":"boot-a","pid":11,"start":7,"argv":null}),
        )],
    );
    let pool = w.reads().unwrap();
    let reader = pool.reader().unwrap();
    assert_eq!(
        reader
            .live_detail("claude-code:p", MINUTE)
            .unwrap()
            .unwrap()
            .processes[0]
            .argv,
        None
    );
}
