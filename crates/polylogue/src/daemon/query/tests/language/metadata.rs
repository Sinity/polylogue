use super::*;

#[test]
fn selected_money_field_keeps_the_declared_dollar_unit() {
    let archive = morrow();
    let fields = vec!["id".into(), "cost".into()];
    let answer = run_q(
        &archive,
        QueryRequest {
            fields: &fields,
            ..ask("sessions where id:claude-code:7f3a2c10-0001-4000-8000-000000000001")
        },
    )
    .unwrap();
    assert_eq!(answer["count"], 1);
    assert_eq!(answer["rows"][0]["cost"], 1.26);
    assert_eq!(answer["columns"][1]["kind"], "money");
}

#[test]
fn empty_exists_and_scoped_matches_use_real_child_fields() {
    let mut archive = morrow();
    // A session whose one message calls no tool.
    archive.write_session(
        session("codex:empty-exists"),
        vec![msg(
            "codex:empty-exists",
            "codex:empty-exists-prompt",
            Role::User,
            "a prompt",
            at(1, 1),
        )],
    );
    let session = "sessions where id:claude-code:7f3a2c10-0001-4000-8000-000000000001";
    for (target, present) in [
        (session, true),
        ("sessions where id:codex:empty-exists", false),
    ] {
        assert_eq!(
            q(
                &archive,
                &format!("{target} AND exists tool_calls() | count")
            )["rows"][0]["count"],
            u64::from(present)
        );
        assert_eq!(
            q(
                &archive,
                &format!("{target} AND NOT exists tool_calls() | count")
            )["rows"][0]["count"],
            u64::from(!present)
        );
    }
    assert_eq!(
        q(
            &archive,
            "sessions where id:codex:empty-exists AND exists tool_calls() | matches"
        )["count"],
        0
    );
    let matched = q(
        &archive,
        &format!("{session} AND exists tool_calls() | matches"),
    );
    assert_eq!(matched["count"], 6);
    assert!(
        matched["rows"]
            .as_array()
            .unwrap()
            .iter()
            .all(|row| row["step.session"] == "claude-code:7f3a2c10-0001-4000-8000-000000000001")
    );
    let scoped = q(
        &archive,
        &format!("{session} | messages where exists tool_calls(action:shell) | matches | count"),
    );
    assert_eq!(scoped["rows"][0]["count"], 6);
}

#[test]
fn grouped_aggregate_keeps_partial_count_and_nullable_key_order() {
    let mut fx = WriterArchive::new();
    for (id, repo, cost) in [
        ("a", Some("east"), Some(1_000_000_000)),
        ("b", Some("east"), None),
        ("c", Some("west"), Some(5_000_000_000)),
        ("d", None, Some(2_000_000_000)),
    ] {
        let s = format!("claude-code:{id}");
        let response = msg(
            &s,
            &format!("claude-code:{id}-priced"),
            Role::Assistant,
            "synthetic",
            at(1, 1),
        );
        // A response naming no model is unpriced.
        let mut messages = vec![match cost {
            Some(nusd) => priced(response, HAIKU, nusd),
            None => response,
        }];
        if id == "a" {
            messages.push(msg(
                &s,
                "claude-code:a-unpriced",
                Role::Assistant,
                "synthetic unpriced",
                at(1, 2),
            ));
        }
        fx.write_session(
            session_with(&s, SessionKind::Main, None, repo, None),
            messages,
        );
    }
    let archive = fx;
    let implicit = q(
        &archive,
        "sessions | group by repo | where count > 1 | sort by count",
    );
    assert_eq!(implicit["rows"].as_array().unwrap().len(), 1);
    assert_eq!(implicit["rows"][0]["repo"], "east");
    assert_eq!(implicit["rows"][0]["count"], 2);
    for direction in ["asc", "desc"] {
        let text = format!("sessions | group by repo | agg sum(cost) | sort by repo {direction}");
        let whole = q(&archive, &text);
        let expected = whole["rows"].as_array().unwrap();
        assert_eq!(expected.len(), 3);
        assert!(
            expected.last().unwrap()["repo"].is_null(),
            "unknown group keys stay last in both directions"
        );
        for row in expected {
            assert_eq!(
                row.as_object()
                    .unwrap()
                    .keys()
                    .cloned()
                    .collect::<std::collections::BTreeSet<_>>(),
                [
                    "repo",
                    "count",
                    "sum_cost",
                    "unknown_cost",
                    "partial_cost",
                    "unpriced_cost"
                ]
                .map(str::to_owned)
                .into_iter()
                .collect()
            );
        }
        let east = expected.iter().find(|row| row["repo"] == "east").unwrap();
        assert_eq!(east["count"], 2);
        assert_eq!(east["sum_cost"], 1.0);
        assert_eq!(east["unknown_cost"], 1);
        assert_eq!(east["partial_cost"], 1);
        let pool = archive.reads().unwrap();
        let reader = pool.reader().unwrap();
        for page_size in 1..=3 {
            let (rows, _) = every_page(
                &reader,
                QueryRequest {
                    page_size: Some(page_size),
                    ..ask(&text)
                },
            );
            assert_eq!(&rows, expected, "{direction} page size {page_size}");
        }
    }
}

#[test]
fn aggregate_counts_report_pending_and_compute_current_rows() {
    let mut archive = morrow();
    // A prompt appended to #8 while the summary worker is held: #8 is
    // pending until the worker folds it.
    let pause = archive.writer.sender().pause_summary_for_test();
    let c8 = "claude-ai:abc-8";
    archive.write_from_underived(
        "input-abc-8",
        session_with(c8, SessionKind::Main, None, None, at(7, 9)),
        vec![msg(
            c8,
            &scoped(c8, "m8p1"),
            Role::User,
            "And shorter still.",
            at(7, 10),
        )],
    );
    pause.wait().unwrap();
    let answer = q(&archive, "sessions | agg sum(messages)");
    assert!(answer["rows"][0]["sum_messages"].as_i64().unwrap() > 0);
    assert!(answer["rows"][0]["pending_messages"].as_i64().unwrap() > 0);
    pause.release();
}

#[test]
fn unknown_session_endings_and_clock_sources_match_unknown_conditions() {
    let mut archive = morrow();
    // A session whose one message has no time and states no author.
    let mut untimed = msg(
        "codex:untimed",
        "codex:untimed-m",
        Role::User,
        "a note",
        None,
    );
    untimed.prompt_kind = None;
    archive.write_session(session("codex:untimed"), vec![untimed]);
    archive.writer.summarize().unwrap();
    // Each condition selects the untimed session and not every session.
    let total = q(&archive, "sessions where kind:*")["count"]
        .as_u64()
        .unwrap();
    for condition in [
        "ends_with:unknown",
        "time_source:unknown",
        // The stored word for an untimed session is also accepted as a value.
        "time_source:absent",
    ] {
        let result = q(&archive, &format!("sessions where kind:* {condition}"));
        assert!(
            ids(&result).contains(&"codex:untimed".to_owned()),
            "{condition}: {result}"
        );
        assert!(result["count"].as_u64().unwrap() < total, "{condition}");
    }
}

#[test]
fn stored_counts_match_morrow_after_the_real_loop() {
    let archive = polylogue_testkit::Morrow::build(polylogue_testkit::MorrowSet::Main);
    let pool = archive.reads();
    let reader = pool.reader().unwrap();
    let fields = vec![
        "messages".into(),
        "human_prompts".into(),
        "tool_calls".into(),
        "errors".into(),
        "wall_span".into(),
        "clustered_time".into(),
    ];
    let mut request =
        ask(r#"sessions where id:"claude-code:7f3a2c10-0002-4000-8000-000000000002""#);
    request.fields = &fields;
    let answer = run(&reader, request).unwrap();
    assert_eq!(answer["rows"][0]["messages"], 18);
    assert_eq!(answer["rows"][0]["human_prompts"], 3);
    assert_eq!(answer["rows"][0]["tool_calls"], 13);
    assert_eq!(answer["rows"][0]["errors"], 1);
}

#[test]
fn tool_time_aggregates_report_unmeasured_calls() {
    use polylogue_store::fixture::writer::bash;
    let mut archive = WriterArchive::new();
    let mut measured = bash("tool-times", 1, 0, "cargo test", true, "ok");
    measured[1].at = polylogue_model::Timestamp::from_unix_ms(120);
    let mut unmeasured = bash("tool-times", 2, 180, "cargo build", true, "ok");
    unmeasured[1].at = polylogue_model::Timestamp::from_unix_ms(180);
    measured.extend(unmeasured);
    archive.write("tool-times", measured);
    let pool = polylogue_store::ReadPool::open(&archive.archive).unwrap();
    let reader = pool.reader().unwrap();
    for projection in ["", "| fields tool_time, tool_time_union"] {
        let answer = run(
            &reader,
            ask(&format!(
                "sessions {projection} | agg sum(tool_time), sum(tool_time_union)"
            )),
        )
        .unwrap();
        assert_eq!(
            answer["rows"],
            serde_json::json!([{
                "sum_tool_time": 120,
                "unknown_tool_time": 0,
                "pending_tool_time": 0,
                "unmeasured_calls_tool_time": 1,
                "sum_tool_time_union": 120,
                "unknown_tool_time_union": 0,
                "pending_tool_time_union": 0,
                "unmeasured_calls_tool_time_union": 1,
            }])
        );
    }
}

#[test]
fn text_matches_fold_case_in_every_script() {
    const S: &str = "claude-code:unicode-model";
    let mut answer = msg(S, "claude-code:a1", Role::Assistant, "an answer", at(1, 13));
    answer.model = Some("Écho".into());
    let w = written(vec![(
        session(S),
        vec![
            msg(S, "claude-code:p1", Role::User, "a prompt", at(1, 12)),
            answer,
        ],
    )]);
    for spelling in ["\"Écho\"", "écho", "ÉCHO"] {
        assert_eq!(
            q(&w, &format!("messages where model:{spelling}"))["count"],
            1,
            "{spelling}"
        );
        assert_eq!(
            q(
                &w,
                &format!("messages where role:assistant NOT model:{spelling}")
            )["outcome"],
            "empty",
            "{spelling}"
        );
        assert_eq!(
            q(
                &w,
                &format!("sessions where physical:true model:{spelling}")
            )["count"],
            1,
            "{spelling}"
        );
    }
}

#[test]
fn a_set_on_a_number_time_or_bool_field_matches_any_member() {
    const A: &str = "claude-code:set-a";
    const B: &str = "claude-code:set-b";
    const C: &str = "claude-code:set-c";
    let w = written(vec![
        (
            session(A),
            vec![msg(A, "claude-code:a1", Role::User, "one", at(1, 13))],
        ),
        (
            session(B),
            vec![
                msg(B, "claude-code:b1", Role::User, "one", at(2, 13)),
                msg(B, "claude-code:b2", Role::User, "two", at(2, 14)),
            ],
        ),
        (
            session(C),
            (1..=3)
                .map(|i| {
                    msg(
                        C,
                        &format!("claude-code:c{i}"),
                        Role::User,
                        "many",
                        at(3, 12 + i),
                    )
                })
                .collect(),
        ),
    ]);
    let ids = |text: &str| -> Vec<String> {
        q(&w, text)["rows"]
            .as_array()
            .unwrap_or_else(|| panic!("{text}"))
            .iter()
            .map(|row| row["id"].as_str().unwrap().to_owned())
            .collect()
    };
    for (set, either) in [
        (
            "sessions where messages:(1|3) | sort by id",
            "sessions where (messages:1 OR messages:3) | sort by id",
        ),
        (
            "messages where at:(2026-10-01|2026-10-03) | sort by id",
            "messages where (at:2026-10-01 OR at:2026-10-03) | sort by id",
        ),
        (
            "messages where active:(true|false) | sort by id",
            "messages where (active:true OR active:false) | sort by id",
        ),
    ] {
        // `active` is unknown on a session without branches: both are empty.
        let expected = ids(either);
        assert!(!expected.is_empty() || set.contains("active"), "{either}");
        assert_eq!(ids(set), expected, "{set}");
    }
    assert_eq!(ids("sessions where messages:(1|3) | sort by id"), [A, C]);
}

/// `code_lang:` matches a fence's language tag and a language the source
/// declares for a code part; untagged code names no language, and
/// `has:code` still finds it.
#[test]
fn code_lang_reads_fence_tags_and_declared_languages() {
    let mut w = morrow();
    let s = "claude-code:code-langs";
    let fenced = msg(
        s,
        "claude-code:fenced",
        Role::Assistant,
        "Try:\n```Rust\nfn main() {}\n```\n",
        Some(1_000),
    );
    let untagged = msg(
        s,
        "claude-code:untagged",
        Role::Assistant,
        "```\nplain\n```",
        Some(2_000),
    );
    let mut declared = msg(
        s,
        "claude-code:declared",
        Role::Assistant,
        "see the cell",
        Some(3_000),
    );
    declared.attrs.insert(
        "code_languages".into(),
        json!([{"block": 0, "language": "python"}]),
    );
    w.write_session(session(s), vec![fenced, untagged, declared]);
    let ids = |text: &str| -> Vec<String> {
        q(&w, &format!("messages where session:{s} {text}"))["rows"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| row["id"].as_str().unwrap().to_owned())
            .collect()
    };
    assert_eq!(ids("code_lang:rust"), ["claude-code:fenced"]);
    assert_eq!(ids("has:code code_lang:rust"), ["claude-code:fenced"]);
    assert_eq!(ids("code_lang:python"), ["claude-code:declared"]);
    assert!(ids("code_lang:plain").is_empty());
    assert_eq!(ids("has:code").len(), 2);
}
