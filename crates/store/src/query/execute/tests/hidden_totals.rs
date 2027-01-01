use super::*;

/// Status's message total, the `messages` listing and its count agree when a
/// session is hidden: each is of the visible sessions.
#[test]
fn status_and_the_messages_unit_agree_on_a_hidden_session() {
    let mut f = WriterArchive::new();
    for (name, messages) in [("one", 3), ("two", 2)] {
        let id = format!("claude-code:{name}");
        f.write_session(
            Session::new(SessionId::parse(&id).unwrap(), SessionKind::Main),
            (0..messages)
                .map(|i| {
                    message_in(
                        &id,
                        &format!("{id}-{i}"),
                        Role::User,
                        1_000 + i,
                        vec![Block::Text {
                            text: "text".into(),
                        }],
                    )
                })
                .collect(),
        );
    }
    let figures = |f: &WriterArchive| {
        let pool = f.reads().unwrap();
        let reader = pool.reader().unwrap();
        let mut options = options();
        options.fields = vec!["id".into()];
        options.page_size = Some(20);
        let program = crate::query::compile("messages", &options).unwrap();
        (
            reader.status().unwrap().totals.unwrap().messages,
            reader.query_page(&program, None).unwrap().rows.len() as u64,
            reader.query_count(&program).unwrap().map(|counts| counts.0),
        )
    };
    assert_eq!(figures(&f), (5, 5, Some(5)));
    f.note("hidden", None, None, "session:claude-code:two");
    assert_eq!(figures(&f), (3, 3, Some(3)));
}

/// Status's two session totals, the `sessions` listings with no filter and
/// their counts agree: logical sessions as the default lists them, every
/// session as `sessions where physical:true` does; each with a transcript and not
/// hidden (docs/operations.md, figures).
#[test]
fn status_and_the_sessions_unit_agree() {
    let mut f = WriterArchive::new();
    // A subagent folds into the session that spawned it.
    f.links.push(crate::fixture::writer::link(
        polylogue_model::LinkKind::Spawn,
        "test:one",
        "test:helper",
    ));
    for (id, kind) in [
        ("test:one", SessionKind::Main),
        ("test:two", SessionKind::Main),
        ("test:helper", SessionKind::Subagent),
    ] {
        f.write_session(
            Session::new(SessionId::parse(id).unwrap(), kind),
            vec![prompt(id, &format!("{id}-prompt"), 1000)],
        );
    }
    // A session a hook named but no transcript holds is not listed.
    f.write_output(
        "input-named",
        "claude-code",
        "/p/named",
        polylogue_model::Output {
            events: vec![crate::fixture::writer::event(
                "test:named",
                "synthetic",
                1000,
                None,
            )]
            .into_iter()
            .map(Into::into)
            .collect(),
            ..Default::default()
        },
        1,
    );
    let figures = |f: &WriterArchive| {
        let pool = f.reads().unwrap();
        let reader = pool.reader().unwrap();
        let mut options = options();
        options.fields = vec!["id".into()];
        options.page_size = Some(20);
        let status = reader.status().unwrap();
        let listed = |text: &str| {
            let program = crate::query::compile(text, &options).unwrap();
            (
                reader.query_page(&program, None).unwrap().rows.len() as u64,
                reader.query_count(&program).unwrap().map(|counts| counts.0),
            )
        };
        (
            (status.sessions, listed("sessions")),
            (
                status.sessions_physical,
                listed("sessions where physical:true"),
            ),
        )
    };
    assert_eq!(figures(&f), ((2, (2, Some(2))), (3, (3, Some(3)))));
    f.note("hidden", None, None, "session:test:two");
    assert_eq!(figures(&f), ((1, (1, Some(1))), (2, (2, Some(2)))));
}

/// Only the messages in the requested period and visible sessions enter
/// the groups, including the group with no known model.
#[test]
fn message_groups_count_visible_rows() {
    use polylogue_model::{Reference, user::UserWrite};
    let mut f = WriterArchive::new();
    let mut batch = Vec::new();
    for n in 0..32 {
        let id = format!("test:s{n}");
        let mut messages = vec![prompt(&id, &format!("{id}-user"), 1_000)];
        for i in 0..32 {
            let at = if i == 0 { 2_000 } else { 1_785_628_800_000 + i };
            let mut answer = message_in(&id, &format!("{id}-{i}"), Role::Assistant, at, vec![]);
            if i != 1 {
                answer.model = Some("model-a".into());
            }
            messages.push(answer);
        }
        batch.push((
            Session::new(SessionId::parse(&id).unwrap(), SessionKind::Main),
            messages,
        ));
    }
    f.write_many(batch);
    let check = |sessions: u64| {
        let pool = f.reads().unwrap();
        let reader = pool.reader().unwrap();
        let read = |q| crate::fixture::steps(reader.conn().unwrap(), |_| group_rows(&reader, q));
        let (roles, role_steps) = read("messages | group by role | count");
        let (models, model_steps) =
            read("messages where role:assistant since:2026-08-01 | group by model | count");
        println!("visible {sessions}, role steps {role_steps}, model steps {model_steps}");
        // A per-message session and annotation lookup took over 37,000
        // and 47,000 steps respectively on this same population.
        assert!(role_steps < 33_000 && model_steps < 44_000);
        let (whole, whole_steps) =
            read("messages where role:assistant since:1969-12-01 | group by model | count");
        assert_eq!(
            whole,
            group_rows(
                &reader,
                "messages where origin:test role:assistant since:1969-12-01 | group by model | count"
            )
        );
        assert!(
            whole_steps < model_steps,
            "whole {whole_steps}, crossing {model_steps}"
        );
        // Asking for the origin requires the ordinary session join.
        assert_eq!(
            roles,
            group_rows(&reader, "messages where origin:test | group by role")
        );
        assert_eq!(
            models,
            group_rows(
                &reader,
                "messages where origin:test role:assistant since:2026-08-01 | group by model | count"
            )
        );
        assert_eq!(
            roles,
            [
                serde_json::json!({"role":"assistant","count":32*sessions}),
                serde_json::json!({"role":"user","count":sessions}),
            ]
        );
        assert_eq!(
            models,
            [
                serde_json::json!({"model":"model-a","count":30*sessions}),
                serde_json::json!({"model":null,"count":sessions}),
            ]
        );
        assert_eq!(
            group_rows(&reader, "messages | group by role, written_by"),
            group_rows(
                &reader,
                "messages where origin:test | group by role, written_by"
            )
        );
        // A cut must still read the first three messages in transcript order.
        assert_eq!(
            group_rows(&reader, "messages | first 3 | group by role | count"),
            [serde_json::json!({"role":"user","count":3})]
        );
    };
    check(32);
    let hidden = f.note("hidden", None, None, "session:test:s1");
    check(31);
    f.user(UserWrite::WithdrawAnnotations {
        targets: vec![Reference::parse(&format!("annotation:{hidden}@{hidden}")).unwrap()],
        reason: None,
    })
    .unwrap();
    check(32);
}

#[test]
fn hidden_membership_is_exact_and_false_for_a_missing_session() {
    let f = WriterArchive::new();
    f.note("hidden", None, None, "session:test:two");
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    let sql = format!(
        "WITH s(id) AS (VALUES(NULL),('test:two'),('test:two-longer'),('test:tw'))
         SELECT {} AS hidden FROM s",
        crate::query::fields::hidden("s")
    );
    let rows = reader.query(&sql, &[]).unwrap();
    let hidden: Vec<_> = rows.iter().map(|r| r["hidden"].as_i64()).collect();
    assert_eq!(hidden, [Some(0), Some(1), Some(0), Some(0)]);
}

#[test]
fn message_counts_mix_whole_sessions_with_unsettled_and_partial_ones() {
    use crate::fixture::writer::message;
    let mut f = WriterArchive::new();
    let answer = |id, session, at, model: Option<&str>| {
        let mut row = message(id, session, Role::Assistant, at, vec![]);
        row.model = model.map(str::to_owned);
        row
    };
    let compare = |f: &WriterArchive| {
        let pool = f.reads().unwrap();
        let reader = pool.reader().unwrap();
        for tail in [
            "| group by role, model | count",
            "where role:assistant since:2026-08-01 | group by model | count",
            "where until:2026-08-01 | group by role",
            "where since:2026-09-01 | group by role",
            "where since:2026-07-01 until:2026-08-01 | group by role",
            "where since:2026-08-01 until:2026-09-01 | group by model",
        ] {
            let ordinary = tail.strip_prefix("where ").unwrap_or(tail);
            assert_eq!(
                group_rows(&reader, &format!("messages {tail}")),
                group_rows(
                    &reader,
                    &format!("messages where origin:claude-code {ordinary}")
                ),
                "{tail}"
            );
        }
    };
    let recent = 1_785_628_800_000;
    let mut coarse = answer("day", "uncertain", recent, Some("day"));
    coarse.at_precision = Some(polylogue_model::Precision::Day);
    let mut undated = answer("unknown", "uncertain", 0, Some("undated"));
    undated.at = None;
    undated.at_precision = None;
    undated.at_quality = polylogue_model::TimeQuality::Unknown;
    let mut missing = answer("missing", "no-clock", 0, Some("no-clock"));
    missing.at = None;
    missing.at_precision = None;
    missing.at_quality = polylogue_model::TimeQuality::Unknown;
    f.write("no-clock", vec![missing]);
    let dated = answer("dated", "uncertain", recent, Some("undated"));
    f.write("uncertain", vec![coarse, undated, dated]);
    let mut crossing = answer("period", "period", 0, Some("interval"));
    crossing.at_precision = Some(polylogue_model::Precision::Bounded);
    crossing.at_until =
        Some(polylogue_model::Timestamp::parse_rfc3339("2026-08-03T00:00:00Z").unwrap());
    f.write("period", vec![crossing]);
    assert_eq!(
        f.rows("SELECT count(*) AS n FROM session_field_count WHERE field='own_window'")[0]["n"],
        2
    );
    f.write("earlier", vec![answer("a", "earlier", 1, None)]);
    f.write(
        "mixed",
        vec![
            answer("b", "mixed", 2, Some("old")),
            answer("c", "mixed", recent, Some("")),
        ],
    );
    f.write(
        "later",
        vec![
            answer("d", "later", recent, Some("new")),
            answer("e", "later", recent + 1, None),
        ],
    );
    compare(&f);
    f.write_underived(
        "earlier",
        vec![answer(
            "newer",
            "earlier",
            recent + 1,
            Some("newly-in-range"),
        )],
    );
    compare(&f);
    f.write_underived(
        "later",
        vec![answer("f", "later", recent + 2, Some("append"))],
    );
    compare(&f);
    f.writer.summarize().unwrap();
    compare(&f);
    f.write_snapshot(
        "mixed",
        vec![answer("c", "mixed", recent, Some("replacement"))],
    );
    compare(&f);
}

#[test]
fn an_outside_session_never_opens_its_model_groups() {
    let mut f = WriterArchive::new();
    let id = "test:outside";
    let rows = (0..256)
        .map(|i| {
            let mut m = message_in(id, &format!("{id}-{i}"), Role::Assistant, 1000 + i, vec![]);
            m.model = Some(format!("model-{i}"));
            m
        })
        .collect();
    f.write_many(vec![(
        Session::new(SessionId::parse(id).unwrap(), SessionKind::Main),
        rows,
    )]);
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    let run = |start: &str| {
        crate::fixture::steps(reader.conn().unwrap(), |_| {
            group_rows(
                &reader,
                &format!("messages where since:{start} | group by role | count"),
            )
        })
    };
    let (all, inside) = run("1969-12-01");
    let (none, outside) = run("2026-08-01");
    assert_eq!(all, [serde_json::json!({"role":"assistant","count":256})]);
    assert!(none.is_empty());
    eprintln!("256 distinct models: {inside} VM steps inside, {outside} outside");
    assert!(outside * 3 < inside);
}
