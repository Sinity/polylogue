use super::*;
use crate::fixture::writer::{WriterArchive, message_in, result_block};
use polylogue_model::{Block, Message, Role, Session, SessionId, SessionKind, ToolOutcome};

mod attachments;
mod every_field;
mod growth;
mod hidden_totals;
mod lineage;
mod many_conditions;
mod orders;
mod output_files;
mod saved_fields;
mod search;
mod shared_rules;
mod shares;

fn options() -> crate::query::Options {
    crate::query::Options {
        page_size: Some(1),
        random_seed: Some(7),
        fields: vec!["id".into(), "at".into()],
        ..crate::fixture::options::query_options("2026-10-29T12:00:00Z", "Etc/UTC", 0, &["test"])
    }
}

/// A person's prompt in `session` (full IDs).
fn prompt(session: &str, id: &str, at: i64) -> Message {
    message_in(
        session,
        id,
        Role::User,
        at,
        vec![Block::Text {
            text: "synthetic".into(),
        }],
    )
}

/// An archive holding `sessions` (full IDs with their messages), each
/// written through the real writer.
fn archive_of(sessions: Vec<(&str, Vec<Message>)>) -> WriterArchive {
    let mut w = WriterArchive::new();
    for (id, messages) in sessions {
        w.write_session(
            Session::new(SessionId::parse(id).unwrap(), SessionKind::Main),
            messages,
        );
    }
    w
}

/// A session holding one prompt, for tests that count sessions.
fn one_prompt(id: &str) -> (&str, Vec<Message>) {
    (id, vec![prompt(id, &format!("{id}-prompt"), 1_000)])
}

fn group_rows(reader: &crate::Reader<'_>, query: &str) -> Vec<Value> {
    let mut options = options();
    options.fields.clear();
    options.page_size = Some(20);
    options
        .origins
        .extend(["codex".to_owned(), "claude-code".to_owned()]);
    let program = crate::query::compile(query, &options).unwrap();
    let mut page = reader.query_page(&program, None).unwrap();
    assert!(!page.more);
    let columns: std::collections::BTreeSet<_> = program
        .columns
        .iter()
        .map(|column| column.name.as_str())
        .collect();
    for row in &mut page.rows {
        present(&program, row).unwrap();
        let keys: std::collections::BTreeSet<_> = row
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        assert_eq!(keys, columns, "{query}");
    }
    page.rows
}

#[test]
fn group_rows_carry_only_declared_columns() {
    let fixture = archive_of(vec![
        one_prompt("test:first"),
        one_prompt("test:second"),
        one_prompt("codex:third"),
    ]);
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    assert_eq!(
        group_rows(&reader, "sessions | group by origin"),
        [
            serde_json::json!({"origin": "test", "count": 2}),
            serde_json::json!({"origin": "codex", "count": 1}),
        ]
    );
}

#[test]
fn sort_by_count_after_group() {
    let paths = [
        "src/a.rs", "src/b.rs", "src/c.rs", "src/b.rs", "src/c.rs", "src/b.rs",
    ];
    let calls = message_in(
        "test:paths",
        "test:reads",
        Role::Assistant,
        1_000,
        paths
            .iter()
            .enumerate()
            .map(|(n, path)| Block::ToolCall {
                written_text: None,
                run_by_script: false,
                call_id: Some(format!("read{n}")),
                tool: Some("Read".into()),
                action: polylogue_model::ToolAction::FileRead,
                input: serde_json::Value::Null,
                command: None,
                path: Some((*path).into()),
            })
            .collect(),
    );
    let results = message_in(
        "test:paths",
        "test:results",
        Role::User,
        1_001,
        (0..paths.len())
            .map(|n| result_block(&format!("read{n}"), ToolOutcome::Ok, "synthetic contents"))
            .collect(),
    );
    let fixture = archive_of(vec![("test:paths", vec![calls, results])]);
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    assert_eq!(
        group_rows(&reader, "tool_calls | group by path | sort by count desc"),
        [
            serde_json::json!({"path": "src/b.rs", "count": 3}),
            serde_json::json!({"path": "src/c.rs", "count": 2}),
            serde_json::json!({"path": "src/a.rs", "count": 1}),
        ]
    );
}
#[test]
fn stored_pages_keep_total_count_and_format_only_declared_values() {
    let fixture = archive_of(vec![(
        "test:session",
        vec![
            prompt("test:session", "test:c", 3000),
            prompt("test:session", "test:a", 1000),
            prompt("test:session", "test:b", 2000),
        ],
    )]);
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let program = crate::query::compile("messages | sort by id", &options()).unwrap();
    let mut after = None;
    let mut ids = vec![];
    loop {
        let mut page = reader.query_page(&program, after.as_deref()).unwrap();
        assert_eq!(reader.query_count(&program).unwrap(), Some((3, 0)));
        assert_eq!(page.rows.len(), 1);
        let raw = page.rows.last().unwrap();
        after = Some(
            program
                .order
                .iter()
                .map(|key| raw[&key.column].clone())
                .collect::<Vec<_>>(),
        );
        let row = &mut page.rows[0];
        present(&program, row).unwrap();
        assert_eq!(row.as_object().unwrap().len(), 2);
        ids.push(row["id"].as_str().unwrap().to_owned());
        let expected = match row["id"].as_str().unwrap() {
            "test:a" => "1970-01-01T00:00:01Z",
            "test:b" => "1970-01-01T00:00:02Z",
            "test:c" => "1970-01-01T00:00:03Z",
            other => panic!("unexpected id {other}"),
        };
        assert_eq!(row["at"], expected);
        if !page.more {
            break;
        }
    }
    assert_eq!(ids, ["test:a", "test:b", "test:c"]);
    assert_eq!(reader.query_keys(&program).unwrap().len(), 3);
}
/// A stored instant the model cannot represent is a stored-data error, not an
/// unknown time.
#[test]
fn a_stored_instant_out_of_range_is_an_error() {
    let zone = jiff::tz::TimeZone::get("Etc/UTC").unwrap();
    let mut valid = serde_json::json!(1_000);
    shape_value(ColKind::Time, &zone, &mut valid).unwrap();
    assert_eq!(valid, "1970-01-01T00:00:01Z");
    let mut broken = serde_json::json!(i64::MAX);
    let error = shape_value(ColKind::Time, &zone, &mut broken).unwrap_err();
    assert_eq!(error.code(), polylogue_model::Code::Store);
}

#[test]
fn zero_transfer_size_is_a_typed_refusal() {
    let fixture = WriterArchive::new();
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let mut options = options();
    options.page_size = Some(0);
    let program = crate::query::compile("messages", &options).unwrap();
    let error = reader.query_page(&program, None).err().unwrap();
    assert_eq!(error.code(), polylogue_model::Code::BadRequest);
}

#[test]
fn run_namespace_never_falls_back_to_an_origin() {
    let mut options = options();
    options.origins.push("run".into());
    assert_eq!(
        crate::query::compile("run:not-a-run", &options)
            .unwrap_err()
            .kind(),
        polylogue_model::Code::InvalidQuery
    );
    assert_eq!(
        crate::query::compile("run:019a2f20-1234-7000-8000-0123456789ab", &options)
            .unwrap_err()
            .kind(),
        polylogue_model::Code::NotBuilt
    );
}

#[test]
fn source_time_tests_accept_a_fixture_event_instant() {
    let mut fixture = WriterArchive::new();
    let session = SessionId::parse("test:session").unwrap();
    fixture.write_output(
        "input-session",
        "claude-code",
        "/p/session",
        polylogue_model::Output {
            sessions: vec![Session::new(session.clone(), SessionKind::Main)],
            events: vec![polylogue_model::Event {
                session: Some(session),
                kind: "synthetic".into(),
                at: polylogue_model::Timestamp::from_unix_ms(1000),
                at_quality: polylogue_model::TimeQuality::Intrinsic,
                at_precision: Some(polylogue_model::Precision::Instant),
                at_until: None,
                after: None,
                range: None,
                data: serde_json::Value::Null,
            }]
            .into_iter()
            .map(Into::into)
            .collect(),
            ..Default::default()
        },
        1,
    );
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let program =
        crate::query::compile("events where at = 1970-01-01T00:00:01Z", &options()).unwrap();
    let mut page = reader.query_page(&program, None).unwrap();
    assert_eq!(reader.query_count(&program).unwrap(), Some((1, 0)));
    assert_eq!(page.rows.len(), 1);
    present(&program, &mut page.rows[0]).unwrap();
    assert_eq!(page.rows[0]["at"], "1970-01-01T00:00:01Z");
}

/// A time bound on a session or message keeps a period that reaches past
/// the bound though it starts before it, keeps an instant after it and
/// drops an instant before it, sub-millisecond digits included.
#[test]
fn a_time_bound_tests_periods_by_their_end_and_instants_by_their_time() {
    use polylogue_model::{Precision, TimeAccuracy, TimeQuality, Timestamp};
    let ms = |text: &str| Timestamp::parse_rfc3339(text).unwrap().unix_ms();
    let mut fixture = WriterArchive::new();
    let message = |fixture: &mut WriterArchive, name: &str, at: &str, until: Option<&str>| {
        let session = format!("test:{name}");
        let mut message = message_in(
            &session,
            &format!("test:{name}-message"),
            Role::Assistant,
            ms(at),
            vec![Block::Text {
                text: "synthetic".into(),
            }],
        );
        // The source's own time, sub-millisecond digits included.
        message.at = Some(Timestamp::parse_rfc3339(at).unwrap());
        let accuracy = TimeAccuracy {
            quality: TimeQuality::Intrinsic,
            precision: Some(if until.is_some() {
                Precision::Bounded
            } else {
                Precision::Instant
            }),
            until: until.map(|until| Timestamp::parse_rfc3339(until).unwrap()),
        };
        message.at_quality = accuracy.quality;
        message.at_precision = accuracy.precision;
        message.at_until = accuracy.until;
        fixture.write_session(
            Session::new(SessionId::parse(&session).unwrap(), SessionKind::Main),
            vec![message],
        );
    };
    message(&mut fixture, "before", "2026-10-01T00:00:00Z", None);
    message(&mut fixture, "after", "2026-10-20T00:00:00Z", None);
    message(
        &mut fixture,
        "period",
        "2026-10-01T00:00:00Z",
        Some("2026-10-25T00:00:00Z"),
    );
    // Half a millisecond short of the bound, in the bound's own millisecond.
    message(
        &mut fixture,
        "just-before",
        "2026-10-09T23:59:59.9995Z",
        None,
    );
    message(
        &mut fixture,
        "just-after",
        "2026-10-10T00:00:00.0005Z",
        None,
    );
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let mut options = options();
    options.fields = vec!["id".into()];
    options.page_size = Some(20);
    let ids = |query: &str| {
        let program = crate::query::compile(query, &options).unwrap();
        let page = reader.query_page(&program, None).unwrap();
        let mut ids: Vec<String> = page
            .rows
            .iter()
            .map(|row| row["id"].as_str().unwrap().to_owned())
            .collect();
        ids.sort();
        assert_eq!(
            reader.query_count(&program).unwrap().map(|counts| counts.0),
            Some(ids.len() as u64),
            "{query}"
        );
        ids
    };
    assert_eq!(
        ids("sessions where since:2026-10-10"),
        ["test:after", "test:just-after", "test:period"]
    );
    assert_eq!(
        ids("messages where since:2026-10-10"),
        [
            "test:after-message",
            "test:just-after-message",
            "test:period-message"
        ]
    );
    assert_eq!(
        ids("sessions where last_active < 2026-10-10"),
        ["test:before", "test:just-before"]
    );
    // The bound names a whole second, which `just-after` falls inside.
    assert_eq!(
        ids("sessions where last_active > 2026-10-10T00:00:00Z"),
        ["test:after"]
    );
}

#[test]
fn source_time_without_metadata_stays_unknown() {
    let mut fixture = WriterArchive::new();
    fixture.links.push(crate::fixture::writer::link(
        polylogue_model::LinkKind::Spawn,
        "test:parent",
        "test:missing-child",
    ));
    let (id, messages) = one_prompt("test:parent");
    fixture.write_session(
        Session::new(SessionId::parse(id).unwrap(), SessionKind::Main),
        messages,
    );
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let mut options = options();
    options.fields.clear();
    for (text, count) in [
        ("session_links where child.started >= 2026-10-01", 0),
        ("session_links where NOT child.started >= 2026-10-01", 0),
        ("session_links where child.started:unknown", 1),
    ] {
        let program = crate::query::compile(text, &options).unwrap();
        assert_eq!(
            reader.query_count(&program).unwrap().map(|counts| counts.0),
            Some(count),
            "{text}"
        );
    }
}

#[test]
fn delivery_filters_read_string_refs_and_structured_omissions_without_reparsing_strings() {
    use polylogue_model::user::{Delivery, LeftOut, UserWrite};
    let archive = crate::fixture::writer::WriterArchive::new();
    for (id, refs, left_out) in [
        (
            "advice-with-refs",
            vec![
                "annotation:subject@revision".into(),
                "file:src/parser.rs@commit".into(),
                r#"a literal \"quote\" and slash\"#.into(),
            ],
            vec![LeftOut {
                item: "session:codex:other".into(),
                reason: "budget".into(),
            }],
        ),
        ("advice-without-refs", vec![], vec![]),
    ] {
        archive
            .writer
            .archive()
            .user(crate::fixture::authored::operator_request(
                id.into(),
                UserWrite::Deliver(Delivery {
                    recipient_kind: "session".into(),
                    recipient_id: Some("codex:not-yet-captured".into()),
                    sender: polylogue_model::DeliverySender::Hook,
                    event: polylogue_model::DeliveryEvent::Advice,
                    cwd: None,
                    text: "synthetic pointer".into(),
                    refs,
                    left_out,
                    read_position: None,
                    channel: None,
                    control: None,
                    chat: None,
                }),
            ))
            .unwrap();
    }
    let pool = crate::ReadPool::open(&archive.archive).unwrap();
    let reader = pool.reader().unwrap();
    let mut options = options();
    options.fields = vec!["id".into()];
    for (query, expected) in [
        (r#"deliveries where refs:"annotation:subject@revision""#, 1),
        (r#"deliveries where refs:"src/parser.rs""#, 1),
        (r#"deliveries where refs:"quote""#, 1),
        (r#"deliveries where refs:"missing""#, 0),
        (r#"deliveries where left_out:"codex:other""#, 1),
        (r#"deliveries where left_out:"budget""#, 0),
        (r#"deliveries where refs:"codex:other""#, 0),
    ] {
        let program = crate::query::compile(query, &options).unwrap();
        let page = reader
            .query_page(&program, None)
            .unwrap_or_else(|error| panic!("{query}: {error:?}"));
        assert_eq!(
            reader.query_count(&program).unwrap().map(|counts| counts.0),
            Some(expected),
            "{query}"
        );
        assert_eq!(page.rows.len() as u64, expected, "{query}");
        assert!(!page.more, "{query}");
        if expected == 1 {
            assert_eq!(page.rows[0]["id"], "advice-with-refs", "{query}");
        }
    }
}

/// `root = "…"` is an exact comparison that keeps case; `root:…` is a prefix.
#[test]
fn explicit_identity_equality_is_exact_and_a_bare_value_is_a_prefix() {
    use polylogue_model::annotation::{AnnotationFact, AnnotationKind, AnnotationLink, LinkRole};
    let fixture = archive_of(vec![one_prompt("test:a")]);
    for (n, root) in ["Root:Case", "root:case", "Root:CaseExtra"]
        .into_iter()
        .enumerate()
    {
        fixture
            .writer
            .archive()
            .restore_annotation(
                AnnotationFact {
                    id: root.into(),
                    root: root.into(),
                    kind: AnnotationKind::from_name("note").unwrap(),
                    key: None,
                    value: Some(serde_json::json!("synthetic note")),
                    author: polylogue_model::Author::Operator,
                    via: polylogue_model::authorship::Channel::Cli,
                    machine: "another-machine".into(),
                    created_at: Some(
                        polylogue_model::Timestamp::from_unix_ms(1_000 + n as i64).unwrap(),
                    ),
                    valid_until: None,
                    links: vec![AnnotationLink {
                        role: LinkRole::About,
                        reference: polylogue_model::Reference::parse("session:test:a").unwrap(),
                        seen_hash: None,
                        quote: None,
                        reading_version: None,
                    }],
                },
                None,
            )
            .unwrap();
    }
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let mut options = options();
    options.page_size = None;
    options.fields = vec!["root".into()];
    let roots = |text: &str| -> Vec<String> {
        let program = crate::query::compile(text, &options).unwrap();
        reader
            .query_page(&program, None)
            .unwrap()
            .rows
            .iter()
            .map(|row| row["root"].as_str().unwrap().to_owned())
            .collect()
    };
    assert_eq!(
        roots(r#"annotations where root = "Root:Case" current:true"#),
        ["Root:Case"]
    );
    assert_eq!(
        roots(r#"annotations where root = "Root:CaseE" current:true"#),
        Vec::<String>::new()
    );
    assert_eq!(
        roots(r#"annotations where root:"Root:CaseE" current:true"#),
        ["Root:CaseExtra"]
    );
}

/// `via` filters annotations by the channel they were written through, as
/// it does runs and alternates.
#[test]
fn annotations_are_filtered_by_the_channel_they_were_written_through() {
    use polylogue_model::annotation::{AnnotationFact, AnnotationKind, AnnotationLink, LinkRole};
    use polylogue_model::authorship::Channel;
    let fixture = archive_of(vec![one_prompt("test:a")]);
    for (id, via) in [
        ("by-mcp", Channel::Mcp),
        ("by-cli", Channel::Cli),
        ("by-web", Channel::Web),
    ] {
        fixture
            .writer
            .archive()
            .restore_annotation(
                AnnotationFact {
                    id: id.into(),
                    root: id.into(),
                    kind: AnnotationKind::from_name("note").unwrap(),
                    key: None,
                    value: Some(serde_json::json!("synthetic note")),
                    author: polylogue_model::Author::Operator,
                    via,
                    machine: "another-machine".into(),
                    created_at: Some(polylogue_model::Timestamp::from_unix_ms(1_000).unwrap()),
                    valid_until: None,
                    links: vec![AnnotationLink {
                        role: LinkRole::About,
                        reference: polylogue_model::Reference::parse("session:test:a").unwrap(),
                        seen_hash: None,
                        quote: None,
                        reading_version: None,
                    }],
                },
                None,
            )
            .unwrap();
    }
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let mut options = options();
    options.page_size = None;
    options.fields = vec!["id".into()];
    let ids = |text: &str| -> Vec<String> {
        let program = crate::query::compile(text, &options).unwrap();
        let mut ids: Vec<String> = reader
            .query_page(&program, None)
            .unwrap()
            .rows
            .iter()
            .map(|row| row["id"].as_str().unwrap().to_owned())
            .collect();
        ids.sort();
        ids
    };
    for kind in AnnotationKind::NAMES {
        assert_eq!(*kind, kind.to_lowercase());
    }
    assert_eq!(
        ids("annotations where kind:(NoTe|not_a_kind)"),
        ["by-cli", "by-mcp", "by-web"]
    );
    let rules = crate::query::compile("annotations where kind:notice_rule", &options).unwrap();
    let sql = rules.statements.count(false);
    let plan = reader
        .query(&format!("EXPLAIN QUERY PLAN {sql}"), &rules.params)
        .unwrap();
    assert!(
        plan.iter().any(|row| row["detail"]
            .as_str()
            .unwrap()
            .contains("annotation_kind_key (kind=?)")),
        "{plan:?}"
    );
    assert!(ids("annotations where kind:notice_rule").is_empty());
    assert_eq!(ids("annotations where via:mcp"), ["by-mcp"]);
    assert_eq!(ids("annotations where via:web"), ["by-web"]);
    assert_eq!(ids("annotations where via:hook"), Vec::<String>::new());
}

/// A feed after a position holds the changes numbered past each part of it:
/// the index's sessions and removals and authored.db's annotations. A change
/// at the position itself was already delivered.
#[test]
fn a_feed_after_a_position_holds_exactly_the_changes_beyond_it() {
    let fixture = archive_of(vec![one_prompt("test:a")]);
    let before = fixture
        .reads()
        .unwrap()
        .reader()
        .unwrap()
        .feed_position()
        .unwrap();
    fixture.note("note", None, Some("synthetic note"), "session:test:a");
    fixture.writer.summarize().unwrap();
    let pool = fixture.reads().unwrap();
    let after = pool.reader().unwrap().feed_position().unwrap();
    let position = &after.read;
    // A removal numbered after everything the position names.
    let removed = position.index + 1;
    let index = rusqlite::Connection::open(fixture.archive.index_db()).unwrap();
    index
        .execute(
            "INSERT INTO vanished_session(session_id, commit_number) VALUES('test:gone', ?1)",
            [removed],
        )
        .unwrap();
    let session_seq: i64 = index
        .query_row(
            "SELECT MAX(commit_number, COALESCE(live_commit_number, 0), COALESCE(summary_commit_number, 0)) FROM session",
            [],
            |row| row.get(0),
        )
        .unwrap();
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let mut options = options();
    options.page_size = None;
    options.fields = vec!["kind".into(), "ref".into()];
    let rows = |after: String| -> Vec<(String, String)> {
        let program = crate::query::compile(
            &format!("feed where after:{after} | sort by kind"),
            &options,
        )
        .unwrap();
        reader
            .query_page(&program, None)
            .unwrap()
            .rows
            .iter()
            .map(|row| {
                (
                    row["kind"].as_str().unwrap().to_owned(),
                    row["ref"].as_str().unwrap().to_owned(),
                )
            })
            .collect()
    };
    let at = |index: i64, saved: &polylogue_model::FeedPosition| {
        let mut read = saved.read.clone();
        read.index = index;
        polylogue_model::FeedPosition {
            read,
            authored_identity: saved.authored_identity.clone(),
        }
        .to_string()
    };
    let kinds = |rows: Vec<(String, String)>| -> Vec<String> {
        rows.into_iter().map(|(kind, _)| kind).collect()
    };
    assert!(position.authored > 0 && position.index > 0);
    // Everything numbered at or before the position is delivered; only the
    // later removal is news.
    assert_eq!(
        rows(at(position.index, &after)),
        [("removed".to_owned(), "test:gone".to_owned())]
    );
    // A legacy cursor proves no authored prefix. Re-deliver the note even
    // when its counter happens to equal the current one.
    assert_eq!(kinds(rows(position.to_string())), ["annotation", "removed"]);
    // One step earlier on each counter returns what it numbers.
    assert_eq!(kinds(rows(at(removed, &before))), ["annotation"]);
    assert_eq!(
        kinds(rows(at(session_seq - 1, &after))),
        ["removed", "session"]
    );
    assert_eq!(kinds(rows(at(session_seq, &after))), ["removed"]);
    assert_eq!(kinds(rows(at(removed, &after))), Vec::<String>::new());
}

/// A delivery's outcome is the event that went furthest in the hand-over
/// whatever the events' order; `used` never decides, and a delivery with no
/// deciding event is `prepared`.
#[test]
fn a_deliverys_outcome_is_its_furthest_event_not_its_latest() {
    use polylogue_model::user::{Delivery, UserWrite};
    use polylogue_model::{DeliveryEvent, DeliveryOutcome, DeliverySender};
    let archive = crate::fixture::writer::WriterArchive::new();
    let user = |id: &str, write| {
        archive
            .writer
            .archive()
            .user(crate::fixture::authored::operator_request(id.into(), write))
            .unwrap();
    };
    for id in ["failed-then-delivered", "delivered-then-used", "waiting"] {
        user(
            id,
            UserWrite::Deliver(Delivery {
                recipient_kind: "session".into(),
                recipient_id: Some("codex:not-yet-captured".into()),
                sender: DeliverySender::Hook,
                event: DeliveryEvent::Advice,
                cwd: None,
                text: "synthetic pointer".into(),
                refs: vec![],
                left_out: vec![],
                read_position: None,
                channel: None,
                control: None,
                chat: None,
            }),
        );
    }
    for (event, delivery, outcome) in [
        ("event-1", "failed-then-delivered", DeliveryOutcome::Failed),
        (
            "event-2",
            "failed-then-delivered",
            DeliveryOutcome::Delivered,
        ),
        ("event-3", "delivered-then-used", DeliveryOutcome::Delivered),
        ("event-4", "delivered-then-used", DeliveryOutcome::Used),
    ] {
        user(
            event,
            UserWrite::DeliveryEvent {
                delivery: delivery.into(),
                outcome,
                channel: None,
                reason: None,
                detail: None,
            },
        );
    }
    let pool = crate::ReadPool::open(&archive.archive).unwrap();
    let reader = pool.reader().unwrap();
    let mut options = options();
    options.page_size = None;
    options.fields = vec!["id".into(), "outcome".into()];
    let program = crate::query::compile("deliveries | sort by id", &options).unwrap();
    let page = reader.query_page(&program, None).unwrap();
    let outcomes: Vec<(&str, &str)> = page
        .rows
        .iter()
        .map(|row| {
            (
                row["id"].as_str().unwrap(),
                row["outcome"].as_str().unwrap(),
            )
        })
        .collect();
    assert_eq!(
        outcomes,
        [
            ("delivered-then-used", "delivered"),
            ("failed-then-delivered", "failed"),
            ("waiting", "prepared"),
        ]
    );
}

/// The count cache keeps its newest 64 answers at one read position and
/// every count still comes from its own query.
#[test]
fn the_count_cache_holds_at_most_64_answers() {
    let fixture = archive_of(vec![one_prompt("test:a")]);
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let mut options = options();
    options.fields = vec!["id".into()];
    for number in 0..70 {
        let program = crate::query::compile(
            &format!("sessions where id:\"test:none{number}\""),
            &options,
        )
        .unwrap();
        assert_eq!(
            reader.query_count(&program).unwrap().map(|counts| counts.0),
            Some(0),
            "{number}"
        );
    }
    assert_eq!(reader.count_cache().lock().unwrap().entries.len(), 64);
}

#[test]
fn a_cached_count_is_reused_by_the_next_reader_and_page() {
    let fixture = archive_of(vec![one_prompt("test:a"), one_prompt("test:b")]);
    let mut options = options();
    options.fields = vec!["id".into()];
    let program = crate::query::compile("sessions | sort by id", &options).unwrap();
    let pool = fixture.reads().unwrap();
    let first_reader = pool.reader().unwrap();
    let first = first_reader.query_page(&program, None).unwrap();
    assert_eq!(first_reader.query_count(&program).unwrap(), Some((2, 0)));
    let after = program
        .order
        .iter()
        .map(|key| first.rows[0][&key.column].clone())
        .collect::<Vec<_>>();
    drop(first_reader);
    crate::fault::arm("query.count", "", crate::fault::Action::Panic, 0, 1);
    let next_reader = pool.reader().unwrap();
    let next = next_reader.query_page(&program, Some(&after)).unwrap();
    assert_eq!(next_reader.query_count(&program).unwrap(), Some((2, 0)));
    crate::fault::clear();
    assert_eq!(next.rows.len(), 1);
    assert_eq!(next.rows[0]["id"], "test:b");
    drop(next_reader);
    let new_pool = fixture.reads().unwrap();
    assert_eq!(
        new_pool.reader().unwrap().query_count(&program).unwrap(),
        Some((2, 0))
    );
}

#[test]
fn recorded_history_only_invalidates_counts_that_read_it() {
    use crate::{ConnectionClass, cancellation::Cancellation, read::limit::ReadLimit};

    let fixture = archive_of(vec![one_prompt("test:a")]);
    let pool = fixture.reads().unwrap();
    let count = |query, opts: &crate::query::Options, expected| {
        let program = crate::query::compile(query, opts).unwrap();
        let limit = ReadLimit::without_deadline(Cancellation::default());
        let reader = pool.checkout(ConnectionClass::Interactive, &limit).unwrap();
        assert_eq!(reader.query_count(&program).unwrap(), Some((expected, 0)));
        limit
            .stage_timings()
            .iter()
            .any(|(stage, _)| *stage == "count")
    };
    let opts = crate::query::Options {
        fields: vec![],
        ..options()
    };
    assert!(count("sessions", &opts, 1));
    assert!(count("queries", &opts, 0));

    let object = polylogue_query::plan::prepare("sessions", &polylogue_query::Bindings::default())
        .unwrap()
        .query_object()
        .unwrap();
    fixture
        .writer
        .archive()
        .query_objects(vec![object], None)
        .unwrap();

    let mut fresh = opts;
    fresh.clock.now = "2026-10-29T12:00:01Z".parse().unwrap();
    assert!(!count("sessions", &fresh, 1));
    assert!(count("queries", &fresh, 1));
    let bounded = "messages where since:1d";
    assert!(count(bounded, &fresh, 0));
    fresh.clock.now = "1970-01-01T12:00:00Z".parse().unwrap();
    assert!(count(bounded, &fresh, 1));
}

#[test]
fn cached_counts_follow_the_resolved_calendar() {
    let fixture = WriterArchive::new();
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let mut options = options();
    options.fields = vec!["id".into()];
    let mut program = crate::query::compile("sessions", &options).unwrap();
    let before: jiff::Timestamp = "2026-01-01T23:30:00Z".parse().unwrap();
    let after: jiff::Timestamp = "2026-01-02T00:30:00Z".parse().unwrap();
    match &mut program.statements {
        rows if rows.hydration.is_some() => {
            rows.count = Some(format!(
                "SELECT count(DISTINCT pl_day(at)), 0 FROM (SELECT {} AS at UNION ALL SELECT {})",
                before.as_millisecond(),
                after.as_millisecond()
            ));
        }
        _ => panic!("session selection"),
    }
    assert_eq!(reader.query_count(&program).unwrap(), Some((2, 0)));
    program.clock.day = query_language::time::DaySetting::new(
        jiff::tz::TimeZone::get("Europe/Warsaw").unwrap(),
        jiff::civil::time(0, 0, 0, 0),
    )
    .unwrap();
    assert_eq!(reader.query_count(&program).unwrap(), Some((1, 0)));
}

#[test]
fn slow_count_still_returns_rows() {
    use crate::{cancellation::Cancellation, read::limit::ReadLimit};
    let fixture = archive_of(vec![one_prompt("test:only")]);
    let mut options = options();
    options.fields = vec!["id".into()];
    let mut program = crate::query::compile("sessions", &options).unwrap();
    match &mut program.statements {
        rows if rows.hydration.is_some() => rows.count = Some("WITH RECURSIVE slow(n) AS (SELECT 0 UNION ALL SELECT n+1 FROM slow WHERE n<1000000000) SELECT count(*), 0 FROM slow".into()),
        _ => panic!("session selection"),
    }
    let pool = fixture.reads().unwrap();
    let limit = ReadLimit::new(std::time::Duration::from_secs(1), Cancellation::default());
    limit.scope(|| {
        let reader = pool.reader().unwrap();
        let answer = reader.query_page(&program, None).unwrap();
        assert_eq!(reader.query_count(&program).unwrap(), None);
        assert_eq!(answer.rows.len(), 1);
        assert_eq!(answer.rows[0]["id"], "test:only");
        assert!(matches!(
            limit.check(),
            Err(crate::StoreError::ReadDeadlineExceeded)
        ));
    });
}

#[test]
fn cancellation_is_not_a_deferred_count() {
    use crate::{cancellation::Cancellation, read::limit::ReadLimit};
    let fixture = archive_of(vec![one_prompt("test:only")]);
    let pool = fixture.reads().unwrap();
    let cancellation = Cancellation::default();
    let limit = ReadLimit::without_deadline(cancellation.clone());
    limit.scope(|| {
        let reader = pool.reader().unwrap();
        let mut options = options();
        options.fields = vec!["id".into()];
        let program = crate::query::compile("sessions", &options).unwrap();
        assert_eq!(reader.query_page(&program, None).unwrap().rows.len(), 1);
        cancellation.cancel();
        assert!(matches!(
            reader.query_count(&program),
            Err(crate::StoreError::ReadCancelled)
        ));
    });
}

#[test]
fn cached_counts_follow_the_vector_snapshot() {
    use std::sync::Arc;
    let mut stored = prompt("test:only", "test:message", 1_000);
    stored.blocks = vec![Block::Text {
        text: "synthetic stored text".into(),
    }];
    let fixture = archive_of(vec![("test:only", vec![stored])]);
    let pool = fixture.reads().unwrap();
    let old_reader = pool.reader().unwrap();
    let key = "local/count-test/2/document/unit";
    let old = Arc::new(old_reader.vectors().unwrap().load(key).unwrap());
    let old_similarity = Arc::new(old.similarity(&[1.0, 0.0]).unwrap());
    let hash: Vec<u8> = old_reader
        .conn()
        .unwrap()
        .query_row("SELECT hash FROM text", [], |row| row.get(0))
        .unwrap();
    old_reader
        .vectors_writer()
        .unwrap()
        .put(
            key,
            &[crate::vectors::Vector {
                text_hash: hash.clone(),
                chunk: 0,
                values: vec![1.0, 0.0],
            }],
            &polylogue_model::WallClock::fixed(jiff::Timestamp::UNIX_EPOCH),
        )
        .unwrap();
    let mut options = options();
    options.fields = vec!["id".into()];
    let mut program = crate::query::compile("messages", &options).unwrap();
    program.near = Some(crate::query::compile::SemanticMatch {
        text: "synthetic seed".into(),
        text_ranked: false,
    });
    program.counts_near = true;
    let hex = hash
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<String>();
    match &mut program.statements {
        rows if rows.hydration.is_some() => {
            rows.count = Some(format!(
                "SELECT count(*), count(*) FILTER (WHERE pl_similarity(hash) IS NULL) FROM text WHERE hash=x'{hex}'"
            ))
        }
        _ => panic!("message selection"),
    }
    // Both counts run after the write notification, but their vectors differ.
    assert_eq!(
        old_reader
            .with_similarity(Some(old_similarity), || old_reader.query_count(&program))
            .unwrap(),
        Some((1, 1))
    );
    let new_reader = pool.reader().unwrap();
    let loaded = Arc::new(new_reader.vectors().unwrap().load(key).unwrap());
    let similarity = Arc::new(loaded.similarity(&[1.0, 0.0]).unwrap());
    assert_eq!(
        new_reader
            .with_similarity(Some(similarity), || new_reader.query_count(&program))
            .unwrap(),
        Some((1, 0))
    );
}
