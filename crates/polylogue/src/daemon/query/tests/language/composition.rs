//! Membership and selection across query stages.

use super::*;
use proptest::prelude::*;
use std::collections::BTreeSet;

fn row_ids(value: &Value) -> BTreeSet<String> {
    value["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| row["id"].as_str().unwrap().to_owned())
        .collect()
}

pub(super) fn in_ignores_unknown_group_values_and_keeps_unknown_left_values_unknown(
    w: &WriterArchive,
) {
    let set = "sessions where origin:chatgpt | group by cwd";
    // The ChatGPT session has an unknown cwd. Known cwd values are not members.
    assert_eq!(
        q(w, &format!("sessions where kind:* cwd in ({set})"))["count"],
        0
    );
    assert_eq!(
        ids(&q(w, &format!("sessions where kind:* NOT cwd in ({set})"))),
        ["#6", "#5", "#4", "#2", "#3", "#1"]
    );
    let empty = "sessions where origin:chatgpt repo:absent | group by cwd";
    assert_eq!(
        ids(&q(
            w,
            &format!("sessions where kind:* NOT cwd in ({empty})")
        )),
        ["#6", "#5", "#4", "#2", "#3", "#1"]
    );
}

pub(super) fn a_scoped_query_keeps_the_session_selection_and_discards_its_ranking(
    w: &WriterArchive,
) {
    let expected = q(w, "messages where session:claude-code:7f3a2c10-0004");
    for query in [
        "origin:claude-code | limit 1 | messages",
        "origin:claude-code | union (origin:codex) | sort by id | limit 1 | messages",
        "origin:claude-code | fuse (origin:claude-code) | sort by last_active desc | limit 1 | messages",
    ] {
        let answer = q(w, query);
        assert_eq!(answer["ranked"], false, "{query}");
        let selected = if query.contains("sort by id") {
            q(w, "messages where session:claude-code:7f3a2c10-0001")
        } else {
            expected.clone()
        };
        assert_eq!(row_ids(&answer), row_ids(&selected), "{query}");
    }
}

#[test]
fn negated_empty_time_windows_preserve_missing_times() {
    let t = "claude-code:time";
    let w = written(vec![(
        session(t),
        vec![
            msg(t, "claude-code:dated", Role::User, "example", at(1, 0)),
            msg(t, "claude-code:undated-user", Role::User, "example", None),
            msg(
                t,
                "claude-code:undated-assistant",
                Role::Assistant,
                "example",
                None,
            ),
        ],
    )]);

    for since in ["2026-10-01T00:00:00.000Z", "2026-10-02T00:00:00.000Z"] {
        let window = format!("since:{since} AND until:2026-10-01T00:00:00.000Z");
        assert_eq!(q(&w, &format!("messages where {window}"))["count"], 0);
        let negated = format!("messages where NOT ({window})");
        assert_eq!(
            row_ids(&q(&w, &negated)),
            BTreeSet::from(["claude-code:dated".into()])
        );
        let alternative = format!("{negated} OR role:assistant");
        assert_eq!(
            row_ids(&q(&w, &alternative)),
            BTreeSet::from([
                "claude-code:dated".into(),
                "claude-code:undated-assistant".into()
            ]),
        );
    }
}

pub(super) fn offset_cases()
-> impl Strategy<Value = (i64, i64, &'static str, &'static str, &'static str)> {
    (
        0_i64..1000,
        prop::sample::select(vec![
            (-30, "2026-09-30T23:30:45", "2026-10-01T05:00:45", "+05:30"),
            (-45, "2026-09-30T23:15:45", "2026-10-01T05:00:45", "+05:45"),
            (60, "2026-10-01T01:00:45", "2026-09-30T21:30:45", "-03:30"),
            (720, "2026-10-01T12:00:45", "2026-10-01T13:00:45", "+01:00"),
        ]),
    )
        .prop_map(|(millis, (minute, utc, local, offset))| (millis, minute, utc, local, offset))
}

proptest! {
    #![proptest_config(proptest::test_runner::Config::with_cases(32))]

    #[test]
    fn equivalent_timestamp_offsets_select_the_same_instant(
        (millis, minute, utc, local, offset) in offset_cases(),
    ) {
        let t = "claude-code:time";
        let midnight = OCT1 - DAY / 2;
        let instant = midnight + minute * 60_000 + 45_000 + millis;
        let w = written(vec![(
            session(t),
            [("before", Some(instant - 1)), ("equal", Some(instant)), ("after", Some(instant + 1)), ("unknown", None)]
                .into_iter()
                .map(|(name, time)| msg(t, &format!("claude-code:{name}"), Role::User, "synthetic", time))
                .collect(),
        )]);
        let utc = format!("{utc}.{millis:03}Z");
        let local = format!("{local}.{millis:03}{offset}");
        for (operator, expected) in [
            ("=", &["equal"][..]),
            ("!=", &["before", "after"]),
            ("<", &["before"]),
            ("<=", &["before", "equal"]),
            (">", &["after"]),
            (">=", &["equal", "after"]),
        ] {
            for time in [&utc, &local] {
                let query = format!("messages where at {operator} {time} | sort by at");
                let answer = q(&w, &query);
                let ids: Vec<_> = answer["rows"].as_array().unwrap().iter()
                    .map(|row| row["id"].as_str().unwrap().trim_start_matches("claude-code:")).collect();
                prop_assert_eq!(ids, expected, "{}", query);
            }
        }
    }
}

pub(super) fn membership_refuses_group_values_of_another_type(w: &WriterArchive) {
    let query = "sessions where cwd in (sessions | group by cost)";
    let error = run_q(w, ask(query)).unwrap_err();
    assert_eq!(error.code(), "invalid_query");
    assert!(error.message.contains("same type"), "{}", error.message);
}

#[test]
fn saved_relations_bind_defaults_before_the_caller_narrows_them() {
    let w = morrow();
    for (name, text) in [
        ("children", "sessions where kind:subagent"),
        ("child-ref", "session:claude-code:agent-a7f3a2c1000000003"),
        ("abandoned", "messages where active:false"),
    ] {
        save_definition(&w, name, text);
    }
    for query in [
        "sessions where query:children",
        "sessions where query:children origin:claude-code",
        "sessions where query:child-ref",
    ] {
        assert_eq!(ids(&q(&w, query)), ["#3"], "{query}");
    }
    assert_eq!(
        q(&w, "messages where query:abandoned")["count"],
        q(&w, "messages where active:false")["count"]
    );
    assert_eq!(
        ids(&q(
            &w,
            "sessions where (query:children OR origin:claude-code)"
        )),
        ["#4", "#2", "#1"]
    );
}

fn save(w: &WriterArchive, name: &str, text: &str) {
    save_definition(w, name, text);
}

#[test]
fn parameterized_saved_references_agree_with_direct_references() {
    let w = morrow();
    w.note(
        "hidden",
        None,
        None,
        "session:claude-code:7f3a2c10-0002-4000-8000-000000000002",
    );
    save(&w, "pick", "$id");
    save(&w, "forward", "query:pick(id=$id)");
    save(&w, "nested", "query:forward(id=$id)");
    for id in [
        "claude-code:agent-a7f3a2c1000000003",
        "7f3a2c10-0002-4000-8000-000000000002",
    ] {
        let expected = row_ids(&q(&w, id));
        assert_eq!(expected.len(), 1);
        for name in ["pick", "forward", "nested"] {
            for query in [
                format!("query:{name}(id={id})"),
                format!("query:{name}(id=\"{id}\")"),
                format!("sessions where query:{name}(id={id})"),
                format!("sessions where query:{name}(id={id}) origin:claude-code"),
            ] {
                assert_eq!(row_ids(&q(&w, &query)), expected, "{query}");
            }
        }
    }
    // Each call binds its own defaults, so two calls side by side select
    // what both of their populations hold (docs/query.md#defaults): the
    // reference lifts the reachability defaults for its own call only.
    let both = row_ids(&q(
        &w,
        "sessions where query:pick(id=chrono) query:pick(id=claude-code:agent-a7f3a2c1000000003)",
    ));
    let chrono = row_ids(&q(&w, "query:pick(id=chrono)"));
    let referenced = row_ids(&q(&w, "query:pick(id=claude-code:agent-a7f3a2c1000000003)"));
    assert_eq!(referenced.len(), 1);
    assert_eq!(
        both,
        chrono
            .intersection(&referenced)
            .cloned()
            .collect::<BTreeSet<_>>()
    );
    // Calls sharing a name may bind different values in the same program.
    assert_eq!(
        row_ids(&q(
            &w,
            "sessions where query:pick(id=claude-code:agent-a7f3a2c1000000003) | union (sessions where query:pick(id=7f3a2c10-0002))"
        )),
        row_ids(&q(&w, "claude-code:agent-a7f3a2c1000000003"))
            .union(&row_ids(&q(&w, "7f3a2c10-0002")))
            .cloned()
            .collect::<BTreeSet<_>>()
    );
}

#[test]
fn saved_references_under_or_and_not_keep_outer_defaults() {
    let w = morrow();
    save(&w, "pick", "$id");
    save(&w, "either", "query:pick(id=$id) OR origin:claude-code");
    save(&w, "other", "NOT query:pick(id=$id)");
    let id = "claude-code:agent-a7f3a2c1000000003";
    for (name, condition) in [
        ("either", format!("{id} OR origin:claude-code")),
        ("other", format!("NOT {id}")),
    ] {
        let expected = row_ids(&q(&w, &format!("sessions where {condition}")));
        assert!(!expected.contains("claude-code:agent-a7f3a2c1000000003"));
        for query in [
            format!("query:{name}(id={id})"),
            format!("sessions where query:{name}(id={id})"),
        ] {
            assert_eq!(row_ids(&q(&w, &query)), expected, "{query}");
        }
    }
    for (condition, direct) in [
        (
            format!("query:pick(id={id}) OR origin:claude-code"),
            format!("{id} OR origin:claude-code"),
        ),
        (format!("NOT query:pick(id={id})"), format!("NOT {id}")),
    ] {
        assert_eq!(
            row_ids(&q(&w, &format!("sessions where {condition}"))),
            row_ids(&q(&w, &format!("sessions where {direct}")))
        );
    }
}

#[test]
fn saved_relation_errors_reach_the_query_error_path() {
    let w = morrow();
    save(&w, "pick", "$id");
    save(&w, "forward", "query:pick(id=$id)");
    save(&w, "twice", "origin:codex");
    // Written apart and restored: a second current definition.
    save_restored_definition(&w, "twice", "origin:claude-code");
    for (call, kind, message) in [
        ("absent", "not_found", "no saved query"),
        ("pick", "invalid_query", "needs a value"),
        ("forward", "invalid_query", "needs a value"),
        (
            "pick(id=7f3a2c10, extra=1)",
            "invalid_query",
            "has no parameter",
        ),
        ("twice", "ambiguous", "query:twice"),
    ] {
        for query in [
            format!("query:{call}"),
            format!("sessions where query:{call}"),
        ] {
            let failure = run_q(&w, ask(&query)).unwrap_err();
            assert_eq!(failure.code(), kind, "{query}: {}", failure.message);
            if call == "twice" {
                let rows = q(&w, "annotations where kind:saved_query key:twice");
                let expected: std::collections::BTreeSet<_> = rows["rows"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|row| {
                        polylogue_model::Reference::parse(row["reference"].as_str().unwrap())
                            .unwrap()
                            .to_string()
                    })
                    .collect();
                assert_eq!(expected.len(), 2);
                assert!(
                    failure.message.starts_with("query:twice "),
                    "{}",
                    failure.message
                );
                assert_eq!(
                    failure
                        .candidates()
                        .iter()
                        .cloned()
                        .collect::<std::collections::BTreeSet<_>>(),
                    expected
                );
            } else {
                assert!(
                    failure.message.contains(message),
                    "{query}: {}",
                    failure.message
                );
            }
        }
    }
    // Diagnostic details stay available before any definition is saved.
    for (text, kind, message) in [
        (
            "sessions where invented_field:true",
            "unknown_field",
            "invented_field",
        ),
        (
            "sessions where cost > nonsense",
            "bad_value",
            "amount in dollars",
        ),
    ] {
        let failure = run_q(&w, ask(text)).unwrap_err();
        assert_eq!(failure.code(), kind, "{text}");
        assert!(failure.message.contains(message), "{}", failure.message);
    }
}

#[test]
fn a_saved_source_is_its_rows_whether_narrowed_inline_or_piped() {
    let w = morrow();
    w.note(
        "hidden",
        None,
        None,
        "session:claude-code:7f3a2c10-0002-4000-8000-000000000002",
    );
    save(&w, "answers", "messages where role:assistant");
    save(&w, "mine", "sessions where origin:claude-code");
    // The saved relation excludes abandoned and hidden rows; no caller
    // condition brings them back, written inline or in a `where` stage.
    assert!(q(&w, "messages where active:false")["count"].as_u64() > Some(0));
    for query in [
        "query:answers active:false",
        "query:answers | where active:false",
        "query:answers | where active:false | sort by at",
    ] {
        assert_eq!(q(&w, query)["outcome"], "empty", "{query}");
    }
    let saved = row_ids(&q(&w, "query:mine"));
    assert!(!saved.is_empty());
    for query in [
        "query:mine hidden:*",
        "query:mine | where hidden:*",
        "query:mine | where hidden:* | sort by id",
    ] {
        assert_eq!(row_ids(&q(&w, query)), saved, "{query}");
    }
    // Narrowing inline or piped is the same narrowing.
    for (inline, piped) in [
        ("query:mine repo:morrow", "query:mine | where repo:morrow"),
        ("query:answers model:*", "query:answers | where model:*"),
    ] {
        assert_eq!(
            q(&w, inline)["count"],
            q(&w, piped)["count"],
            "{inline} / {piped}"
        );
    }
}
