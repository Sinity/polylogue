//! Sequences follow session order, not provider time.

use super::*;

/// A session whose provider times run backwards: two failing and
/// succeeding `cargo test` pairs written in that order, each call stamped
/// earlier than the one before it.
fn backwards() -> WriterArchive {
    let s = "claude-code:backwards";
    let calls = [
        ("cargo test", 101, 18),
        ("src/date.rs", 0, 17),
        ("cargo test", 0, 16),
        ("cargo test", 101, 15),
        ("cargo test", 0, 14),
    ];
    let mut messages = vec![];
    for (n, (what, exit_code, hour)) in calls.into_iter().enumerate() {
        // The call is the message's second block, after its text.
        let id = scoped(s, &format!("b{n}"));
        let edit = what.starts_with("src/");
        let mut call = msg(s, &id, Role::Assistant, "on it", at(1, hour));
        call.blocks.push(call_block(
            &format!("{id}-c"),
            if edit { "Edit" } else { "Bash" },
            (!edit).then_some(what),
            edit.then_some(what),
        ));
        messages.push(call);
        messages.push(results(
            s,
            &id,
            at(1, hour),
            vec![(format!("{id}-c"), outcome(Some(exit_code)), "done")],
        ));
    }
    written(vec![(
        session_with(s, SessionKind::Main, None, None, at(1, 9)),
        messages,
    )])
}

/// `seq(...)` and "a later success of the same command" match by order in
/// the session, and their match rows are listed in that order, however
/// the provider's times run.
#[test]
fn sequences_follow_session_order_when_times_run_backwards() {
    let w = backwards();
    let fail_then_pass = "sessions where seq(command:\"cargo test\" AND outcome:error -> command:\"cargo test\" AND outcome:ok)";
    assert_eq!(ids(&q(&w, fail_then_pass)), ["claude-code:backwards"]);
    let v = q(&w, &format!("{fail_then_pass} | matches"));
    let rows = v["rows"].as_array().unwrap();
    assert_eq!(rows.len(), 4, "{v}");
    let order: Vec<(u64, u64, &str)> = rows
        .iter()
        .map(|r| {
            (
                r["match"].as_u64().unwrap(),
                r["position"].as_u64().unwrap(),
                r["step"].as_str().unwrap(),
            )
        })
        .collect();
    assert_eq!(
        order,
        [
            (1, 1, "block:claude-code:b0#1"),
            (1, 2, "block:claude-code:b2#1"),
            (2, 1, "block:claude-code:b3#1"),
            (2, 2, "block:claude-code:b4#1"),
        ]
    );
    let time = |row: &Value| {
        row["step.at"]
            .as_str()
            .unwrap()
            .parse::<jiff::Timestamp>()
            .unwrap()
            .as_millisecond()
    };
    assert_eq!(time(&rows[1]) - time(&rows[0]), -2 * 3_600_000);
    // In session order a success never comes before the first failure.
    let pass_then_fail = "sessions where seq(command:\"cargo test\" AND outcome:ok -> [next] command:\"cargo test\" AND outcome:error)";
    let v = q(&w, &format!("{pass_then_fail} | matches"));
    let rows = v["rows"].as_array().unwrap();
    assert_eq!(rows.len(), 2, "{v}");
    assert_eq!(rows[0]["step"], "block:claude-code:b2#1");
    assert_eq!(rows[1]["step"], "block:claude-code:b3#1");
    // A time window needs the later call to be later in time too.
    let within = "sessions where seq(command:\"cargo test\" AND outcome:error -> [within 5h] command:\"cargo test\" AND outcome:ok)";
    assert_eq!(q(&w, within)["outcome"], "empty");
}

#[test]
fn matches_keep_only_entering_parent_columns_with_aliases_and_metadata() {
    let archive = backwards();
    let source = q(&archive, "sessions");
    let started = &source["rows"][0]["started"];
    for predicate in [
        "seq(command:\"cargo test\" AND outcome:error -> command:\"cargo test\" AND outcome:ok)",
        "exists tool_calls(outcome:error)",
    ] {
        let text =
            format!("sessions where {predicate} | fields id as source, started as began | matches");
        let matched = q(&archive, &text);
        let rows = matched["rows"].as_array().unwrap();
        assert!(!rows.is_empty(), "{matched}");
        for row in rows {
            assert_eq!(row["parent.source"], "claude-code:backwards");
            assert_eq!(&row["parent.began"], started);
            assert!(row.get("parent.title").is_none(), "{matched}");
            assert!(row.get("parent.id").is_none(), "{matched}");
        }
        let columns = matched["columns"].as_array().unwrap();
        assert!(columns.iter().any(|column| column["name"] == "parent.source"
            && column["reference"] == "session"), "{matched}");
        assert!(
            columns
                .iter()
                .any(|column| column["name"] == "parent.began" && column["kind"] == "time"),
            "{matched}"
        );
        let projected = q(
            &archive,
            &format!("{text} | fields parent.source, parent.began"),
        );
        assert_eq!(projected["count"], matched["count"]);
        for row in projected["rows"].as_array().unwrap() {
            assert_eq!(row["parent.source"], "claude-code:backwards");
            assert_eq!(&row["parent.began"], started);
        }
    }
}
