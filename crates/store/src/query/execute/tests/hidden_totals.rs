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
