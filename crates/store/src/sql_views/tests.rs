use crate::fixture::writer::{WriterArchive, link, message_in, result_block, shell_block};
use polylogue_model::{
    Block, ErrorReason, LinkKind, Reference, Role, Session, SessionId, SessionKind, Title,
    TitleSource, ToolOutcome, Usage, user::UserWrite,
};

fn session(id: &str) -> Session {
    Session::new(SessionId::parse(id).unwrap(), SessionKind::Main)
}

fn said(session: &str, id: &str, role: Role, text: &str) -> polylogue_model::Message {
    message_in(
        session,
        id,
        role,
        1_000,
        vec![Block::Text { text: text.into() }],
    )
}

/// A view's columns are part of its version: changing them means a new
/// version beside it.
#[test]
fn each_view_keeps_its_columns() {
    let fixture = WriterArchive::new();
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let conn = reader.conn().unwrap();
    for (view, columns) in [
        (
            "v1_sessions",
            "id origin kind title cwd repo branch harness started_at last_active_at",
        ),
        (
            "v1_messages",
            "id session role written_by model at text input_tokens output_tokens cache_read_tokens cache_write_tokens cost_nusd duplicate_of on_active_path",
        ),
        (
            "v1_tool_calls",
            "session call_id at tool action command path outcome exit_code",
        ),
        ("v1_links", "parent child kind reason"),
        (
            "v1_annotations",
            "id root kind key value author via machine created_at valid_until about current withdrawn conflict",
        ),
        (
            "v2_annotations",
            "id root kind key value author via machine created_at valid_until about current withdrawn conflict",
        ),
    ] {
        let stmt = conn.prepare(&format!("SELECT * FROM {view}")).unwrap();
        assert_eq!(stmt.column_names().join(" "), columns, "{view}");
    }
}

#[test]
fn the_views_read_sessions_messages_and_annotations() {
    let mut f = WriterArchive::new();
    f.write_session(
        Session {
            title: Some(Title {
                text: "parser work".into(),
                source: TitleSource::Custom,
            }),
            ..session("test:s1")
        },
        vec![said("test:s1", "test:m1", Role::User, "fix the parser")],
    );
    f.note("tag", Some("research"), None, "session:test:s1");
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    let sessions = reader
        .query("SELECT id, title FROM v1_sessions", &[])
        .unwrap();
    assert_eq!(sessions.len(), 1);
    assert_eq!(sessions[0]["id"], "test:s1");
    assert_eq!(sessions[0]["title"], "parser work");
    let messages = reader
        .query("SELECT session, text FROM v1_messages", &[])
        .unwrap();
    assert_eq!(messages.len(), 1);
    assert_eq!(messages[0]["session"], "test:s1");
    assert_eq!(messages[0]["text"], "fix the parser");
    let annotations = reader
        .query(
            "SELECT key, value, about, current, withdrawn FROM v1_annotations",
            &[],
        )
        .unwrap();
    assert_eq!(annotations[0]["about"], "session:test:s1");
    assert_eq!(annotations[0]["key"], "research");
    assert!(annotations[0]["value"].is_null());
    assert_eq!(
        (&annotations[0]["current"], &annotations[0]["withdrawn"]),
        (&1.into(), &0.into())
    );
}

/// An unknown token count or cost is NULL, never 0; known values pass through.
#[test]
fn the_views_keep_unknown_values_null_and_read_calls_and_links() {
    let mut f = WriterArchive::new();
    // A priced response making one failing call, and a prompt with no usage.
    let mut priced = message_in(
        "test:s1",
        "test:m1",
        Role::Assistant,
        1_000,
        vec![shell_block("call-1", "ls")],
    );
    priced.model = Some("claude-opus-4-1".into());
    priced.usage = Usage {
        input: Some(100),
        output: Some(10),
        ..Usage::default()
    };
    let result = message_in(
        "test:s1",
        "test:m1-result",
        Role::User,
        1_001,
        vec![result_block(
            "call-1",
            ToolOutcome::Error {
                reason: Some(ErrorReason::ExitCode(2)),
            },
            "ls: cannot access",
        )],
    );
    let prompt = said("test:s1", "test:m2", Role::User, "and now");
    f.write_session(session("test:s1"), vec![priced, result, prompt]);
    f.links.push(link(LinkKind::Fork, "test:s1", "test:s2"));
    f.write_session(
        session("test:s2"),
        vec![said("test:s2", "test:s2-m", Role::User, "forked")],
    );
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    let messages = reader
        .query(
            "SELECT id, input_tokens, output_tokens, cost_nusd FROM v1_messages
             WHERE id IN ('test:m1','test:m2') ORDER BY id",
            &[],
        )
        .unwrap();
    assert_eq!(messages.len(), 2);
    let stored_cost = reader
        .query("SELECT cost_nusd FROM message WHERE id = 'test:m1'", &[])
        .unwrap()[0]["cost_nusd"]
        .clone();
    assert!(stored_cost.as_i64().is_some_and(|cost| cost > 0));
    assert_eq!(messages[0]["cost_nusd"], stored_cost);
    assert_eq!(messages[0]["input_tokens"], 100);
    assert_eq!(messages[0]["output_tokens"], 10);
    assert!(messages[1]["input_tokens"].is_null());
    assert!(messages[1]["cost_nusd"].is_null());
    let calls = reader
        .query(
            "SELECT session, tool, command, outcome, exit_code FROM v1_tool_calls",
            &[],
        )
        .unwrap();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0]["session"], "test:s1");
    assert_eq!(calls[0]["tool"], "Bash");
    assert_eq!(calls[0]["command"], "ls");
    assert_eq!(calls[0]["outcome"], "error");
    assert_eq!(calls[0]["exit_code"], 2);
    let links = reader
        .query("SELECT parent, child, kind, reason FROM v1_links", &[])
        .unwrap();
    assert_eq!(links.len(), 1);
    assert_eq!(links[0]["parent"], "test:s1");
    assert_eq!(links[0]["child"], "test:s2");
    assert_eq!(links[0]["kind"], "fork");
    assert!(links[0]["reason"].is_null());
}

#[test]
fn a_withdrawn_annotation_shows_as_withdrawn_in_its_view() {
    let mut f = WriterArchive::new();
    f.write_session(
        session("test:s1"),
        vec![said("test:s1", "test:s1-m", Role::User, "work")],
    );
    let kept = f.note("tag", Some("keep"), None, "session:test:s1");
    let dropped = f.note("tag", Some("drop"), None, "session:test:s1");
    f.writer
        .archive()
        .user(crate::fixture::authored::operator_request(
            crate::user_writes::new_request_id(),
            UserWrite::WithdrawAnnotations {
                targets: vec![
                    Reference::parse(&format!("annotation:{dropped}@{dropped}")).unwrap(),
                ],
                reason: None,
            },
        ))
        .unwrap();
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    let rows = reader
        .query(
            "SELECT id, withdrawn, conflict FROM v1_annotations WHERE key IN ('keep','drop') ORDER BY key DESC",
            &[],
        )
        .unwrap();
    assert_eq!(rows[0]["id"], kept);
    assert_eq!(rows[0]["withdrawn"], 0);
    assert_eq!(rows[1]["id"], dropped);
    assert_eq!(rows[1]["withdrawn"], 1);
    assert_eq!(rows[1]["conflict"], 0);
}

/// A stub is a hook-named session with no transcript yet; the view lists
/// sessions only.
#[test]
fn the_sessions_view_leaves_out_stubs() {
    let mut f = WriterArchive::new();
    f.write_session(
        session("test:real"),
        vec![said("test:real", "test:real-m", Role::User, "work")],
    );
    // A session only an event names (a hook's), before any transcript.
    f.write_output(
        "input-stub",
        "claude-code",
        "/p/stub",
        polylogue_model::Output {
            events: vec![polylogue_model::Event {
                session: Some(SessionId::parse("test:stub").unwrap()),
                kind: "synthetic".into(),
                at: polylogue_model::Timestamp::from_unix_ms(1_000),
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
    let pool = f.reads().unwrap();
    let sessions = pool
        .reader()
        .unwrap()
        .query("SELECT id FROM v1_sessions", &[])
        .unwrap();
    assert_eq!(sessions.len(), 1);
    assert_eq!(sessions[0]["id"], "test:real");
}

/// `v2_annotations` gives an annotation's references as a JSON array in
/// order, each exactly as written: a reference may hold spaces, which v1's
/// space-joined text cannot tell from the separator. The array decodes to
/// the references the annotation's links hold.
#[test]
fn the_second_annotation_view_keeps_each_reference_whole_and_in_order() {
    use polylogue_model::annotation::{AnnotationFact, AnnotationKind, AnnotationLink, LinkRole};
    let f = WriterArchive::new();
    let targets = ["session:test:s1", "cwd:/work space/project"];
    // One annotation about both, as another archive wrote it.
    let id = crate::user_writes::new_request_id();
    f.writer
        .archive()
        .restore_annotation(
            AnnotationFact {
                id: id.clone(),
                root: id.clone(),
                kind: AnnotationKind::Tag,
                key: Some("both".into()),
                value: None,
                author: polylogue_model::Author::Operator,
                via: polylogue_model::authorship::Channel::Cli,
                machine: "another-machine".into(),
                created_at: polylogue_model::Timestamp::from_unix_ms(1_000),
                valid_until: None,
                links: targets
                    .iter()
                    .map(|target| AnnotationLink {
                        role: LinkRole::About,
                        reference: Reference::parse(target).unwrap(),
                        seen_hash: None,
                        quote: None,
                    })
                    .collect(),
            },
            None,
        )
        .unwrap();
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    let rows = reader
        .query(
            "SELECT about FROM v2_annotations WHERE id = ?1",
            &[crate::read::SqlValue::Text(id.clone())],
        )
        .unwrap();
    let about: Vec<Reference> = serde_json::from_str(rows[0]["about"].as_str().unwrap()).unwrap();
    assert_eq!(
        about,
        [
            Reference::parse("cwd:/work space/project").unwrap(),
            Reference::parse("session:test:s1").unwrap()
        ]
    );
    let v1 = reader
        .query(
            "SELECT about FROM v1_annotations WHERE id = ?1",
            &[crate::read::SqlValue::Text(id)],
        )
        .unwrap();
    assert_eq!(v1[0]["about"], "cwd:/work space/project session:test:s1");
}
