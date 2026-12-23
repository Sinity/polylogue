use super::*;

#[test]
fn session_rows_keep_source_meaning_and_retained_identity() {
    let definitions = named(&[("work", "sessions where repo:morrow")]);
    for query in [
        "sessions | sort by id | limit 1",
        "query:work | limit 1",
        "sessions | union (sessions where repo:morrow)",
        "sessions | fuse (sessions where physical:true)",
    ] {
        assert_eq!(
            compile_named(query, &definitions).unwrap().session_rows,
            SessionRows::Logical,
            "{query}"
        );
    }
    for query in [
        "sessions where physical:true",
        "sessions where id:claude-code:one",
        "sessions where kind:main",
        "sessions where physical:true | fuse (sessions)",
    ] {
        assert_eq!(
            compile_named(query, &definitions).unwrap().session_rows,
            SessionRows::Physical,
            "{query}"
        );
    }
    for query in [
        "sessions | union (sessions where physical:true)",
        "sessions where physical:true | union (sessions)",
        "sessions | union (sessions where physical:true) | fields id | sort by id | limit 1",
    ] {
        assert!(
            matches!(
                compile_named(query, &definitions).unwrap().session_rows,
                SessionRows::PerRow(_)
            ),
            "{query}"
        );
    }
    let mut definitions = definitions;
    definitions.saved_results.insert(
        "captured".into(),
        SavedResultSource {
            output_metadata: Default::default(),
            shape: Some(Shape::Rows),
            row_identity: true,
            unit: "sessions".into(),
            columns: c("sessions").columns,
            match_columns: vec![],
        },
    );
    assert_eq!(
        compile_named("result:captured", &definitions)
            .unwrap()
            .session_rows,
        SessionRows::Physical
    );
}

#[test]
fn mixed_session_coordinates_survive_projection_nesting_and_keyset_pages() {
    let mut fixture = WriterArchive::new();
    for (parent, child) in [("a", "a-tail"), ("b", "b-tail")] {
        fixture.links.push(polylogue_store::fixture::writer::link(
            polylogue_model::LinkKind::Continuation,
            &format!("claude-code:{parent}"),
            &format!("claude-code:{child}"),
        ));
    }
    for (id, cwd) in [("a", "/a"), ("a-tail", "/a"), ("b", "/b"), ("b-tail", "/b")] {
        let session = format!("claude-code:{id}");
        fixture.write_session(
            Session {
                cwd: vec![cwd.into()],
                ..session_of(&session)
            },
            vec![prompt_in(&session, &format!("{session}-prompt"), 1_000)],
        );
    }
    let options = Options {
        page_size: Some(1),
        ..opts()
    };
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let source = "sessions where cwd:/a | union (sessions where id:claude-code:b)";
    for query in [
        format!("{source} | fields id | sort by id | limit 2"),
        format!(
            "{source} | fields id | union (sessions where id:claude-code:a | fields id) | sort by id | limit 2"
        ),
        format!("{source} | intersect (sessions where physical:true) | sort by id"),
    ] {
        let program = compile(&query, &options).unwrap();
        let mut selected = Vec::new();
        let mut after = None;
        loop {
            let page = reader.query_page(&program, after.as_deref()).unwrap();
            for row in &page.rows {
                let reference = polylogue_store::selection::row_reference(&program, row).unwrap();
                selected.push((
                    reference.to_string(),
                    program.session_rows.logical(row).unwrap(),
                ));
            }
            if !page.more {
                break;
            }
            let last = page.rows.last().unwrap();
            after = Some(
                program
                    .order
                    .iter()
                    .map(|key| last[&key.column].clone())
                    .collect::<Vec<_>>(),
            );
        }
        // A position with fewer values than the order has keys is refused,
        // not read with the limit bound in a key's place.
        let short = &after.as_deref().unwrap()[1..];
        assert!(matches!(
            reader.query_page(&program, Some(short)),
            Err(polylogue_store::StoreError::Selection {
                code: polylogue_model::Code::InvalidQuery,
                ..
            })
        ));
        assert_eq!(
            selected,
            [
                ("session:claude-code:a".into(), true),
                ("session:claude-code:b".into(), false)
            ],
            "{query}"
        );
    }
    let grouped = compile(
        &format!("{source} | group by origin | count | fields origin, count"),
        &options,
    )
    .unwrap();
    assert_eq!(reader.query_rows(&grouped).unwrap().len(), 1);
}

fn ids(fixture: &WriterArchive, definitions: &Bindings, text: &str) -> Vec<String> {
    let program =
        compile_named(text, definitions).unwrap_or_else(|error| panic!("{text}: {error}"));
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let mut ids: Vec<String> = reader
        .query_rows(&program)
        .unwrap_or_else(|error| panic!("{text}: {error}"))
        .into_iter()
        .map(|row| row["id"].as_str().unwrap().to_owned())
        .collect();
    ids.sort();
    ids
}

#[test]
fn active_unknown_matches() {
    let mut fixture = WriterArchive::new();
    // A session whose source marks `on` as the active leaf, which leaves
    // `off` off the path; another session without a marker, whose message's
    // place is unknown.
    let answer = |session: &str, id: &str| {
        message_in(
            session,
            id,
            Role::Assistant,
            1_000,
            vec![Block::Text {
                text: "an answer".into(),
            }],
        )
    };
    fixture.write_output(
        "input-paths",
        "claude-code",
        "/p/paths",
        polylogue_model::Output {
            sessions: vec![session_of("claude-code:paths")],
            messages: [
                answer("claude-code:paths", "claude-code:on"),
                answer("claude-code:paths", "claude-code:off"),
            ]
            .into_iter()
            .enumerate()
            .map(|(n, message)| polylogue_model::MessageRow {
                response: None,
                page_text: false,
                id_kind: polylogue_model::IdKind::Native,
                offset: n as u64,
                end: n as u64 + 1,
                message,
                attributes: Default::default(),
            })
            .collect(),
            events: vec![polylogue_model::Event {
                session: Some(SessionId::parse("claude-code:paths").unwrap()),
                kind: "active_leaf".into(),
                at: polylogue_model::Timestamp::from_unix_ms(2_000),
                at_quality: polylogue_model::TimeQuality::Intrinsic,
                at_precision: Some(polylogue_model::Precision::Instant),
                at_until: None,
                after: Some(polylogue_model::MessageId::parse("claude-code:on").unwrap()),
                range: None,
                data: serde_json::Value::Null,
            }]
            .into_iter()
            .map(Into::into)
            .collect(),
            ..Default::default()
        },
        3,
    );
    fixture.write_session(
        session_of("claude-code:other"),
        vec![answer("claude-code:other", "claude-code:unknown")],
    );
    let definitions = opts().bindings();
    let ids = |text| ids(&fixture, &definitions, text);
    // The default keeps the active path and the messages whose path is unknown.
    assert_eq!(ids("messages"), ["claude-code:on", "claude-code:unknown"]);
    assert_eq!(ids("messages where active:true"), ["claude-code:on"]);
    assert_eq!(ids("messages where active:false"), ["claude-code:off"]);
    assert_eq!(
        ids("messages where active:unknown"),
        ["claude-code:unknown"]
    );
    // Unknown matches neither a condition nor its NOT.
    assert_eq!(
        ids("messages where active:* NOT active:true"),
        ["claude-code:off"]
    );
    assert_eq!(
        ids("messages where active:*"),
        ["claude-code:off", "claude-code:on", "claude-code:unknown"]
    );
}

#[test]
fn saved_query_hidden_condition_cannot_widen() {
    let mut fixture = WriterArchive::new();
    for id in ["claude-code:shown", "claude-code:hidden"] {
        fixture.write_session(
            Session {
                cwd: vec!["/checkouts/morrow".into()],
                repo: Some("morrow".into()),
                ..session_of(id)
            },
            vec![prompt_in(id, &format!("{id}-prompt"), 1_000)],
        );
    }
    fixture.note("hidden", None, None, "session:claude-code:hidden");
    let definitions = named(&[
        ("morrow", "sessions where repo:morrow"),
        ("hidden-morrow", "sessions where repo:morrow hidden:true"),
        ("over-morrow", "query:morrow"),
    ]);
    let ids = |text| ids(&fixture, &definitions, text);
    // Inline, a top-level condition on `hidden` lifts the default.
    assert_eq!(
        ids("sessions where repo:morrow hidden:true"),
        ["claude-code:hidden"]
    );
    // A saved relation bound its own defaults; the caller only narrows it,
    // as the source and as a top-level condition alike.
    assert_eq!(ids("query:morrow"), ["claude-code:shown"]);
    assert!(ids("query:morrow hidden:true").is_empty());
    assert_eq!(ids("query:morrow hidden:*"), ["claude-code:shown"]);
    assert!(ids("sessions where query:morrow hidden:true").is_empty());
    assert!(ids("query:over-morrow hidden:true").is_empty());
    // A saved relation that lifts a default itself keeps what it lifted.
    assert_eq!(ids("query:hidden-morrow"), ["claude-code:hidden"]);
    assert_eq!(
        ids("sessions where query:hidden-morrow"),
        ["claude-code:hidden"]
    );
    // Under OR it is membership in its own population; the outer defaults
    // still apply around it.
    assert_eq!(
        ids("sessions where query:morrow OR repo:none"),
        ["claude-code:shown"]
    );
    assert!(ids("sessions where query:hidden-morrow OR repo:none").is_empty());
}
