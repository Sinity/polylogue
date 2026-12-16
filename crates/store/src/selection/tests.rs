mod kept;
mod pages;
mod plans;

use super::*;
use crate::fixture::writer::{WriterArchive, message_in, result_block, shell_block};
use polylogue_model::{Block, Message, Role, Session, SessionKind, ToolOutcome};
pub(super) fn options() -> Options {
    Options {
        page_size: Some(1),
        random_seed: Some(7),
        ..crate::fixture::options::query_options(
            "2026-10-29T12:00:00Z",
            "Europe/Warsaw",
            4,
            &["test"],
        )
    }
}
fn save_definition(f: &WriterArchive, name: &str, text: &str) -> String {
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    let plan = reader.prepare_query_plan(text, &options()).unwrap();
    drop(reader);
    f.saved_query(name, &plan)
}
/// The session `id` (a full ID).
pub(super) fn session_of(id: &str) -> Session {
    Session::new(SessionId::parse(id).unwrap(), SessionKind::Main)
}
/// A message of `session` (full IDs) written at `at` ms with `text`;
/// `None` leaves it untimed, a person's message being a prompt.
pub(super) fn said(
    session: &str,
    id: &str,
    role: Role,
    at: Option<i64>,
    text: Option<&str>,
) -> Message {
    let mut message = message_in(
        session,
        id,
        role,
        at.unwrap_or(0),
        text.map(|text| Block::Text { text: text.into() })
            .into_iter()
            .collect(),
    );
    if at.is_none() {
        message.at = None;
        message.at_quality = polylogue_model::TimeQuality::Unknown;
        message.at_precision = None;
    }
    message
}
/// The session `id` working in `cwd`, holding one prompt at `at` ms.
pub(super) fn in_directory(id: &str, cwd: &str, at: i64) -> (Session, Vec<Message>) {
    let mut session = session_of(id);
    session.cwd = vec![cwd.into()];
    (
        session,
        vec![said(
            id,
            &format!("{id}:p"),
            Role::User,
            Some(at),
            Some("a prompt"),
        )],
    )
}
/// Three sessions, `test:one` to `test:three`, last active at 1, 2 and 3
/// ms, each holding one model answer `<id>:m`.
fn fixture() -> WriterArchive {
    let mut f = WriterArchive::new();
    for (id, last) in [("test:one", 1), ("test:two", 2), ("test:three", 3)] {
        f.write_session(
            session_of(id),
            vec![said(
                id,
                &format!("{id}:m"),
                Role::Assistant,
                Some(last),
                Some("synthetic body"),
            )],
        );
    }
    f
}
#[test]
fn prepared_selection_streams_total_answer_and_stops_at_callback() {
    let f = fixture();
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    let prepared = reader
        .prepare_query_selection("sessions", &options())
        .unwrap();
    let mut refs = vec![];
    let mut after = None;
    reader
        .visit_selection::<StoreError>(&prepared, crate::read::VisitFrom::First, None, |row| {
            refs.push(row.target.unwrap().to_string());
            after = Some(row.position);
            Ok(ControlFlow::Break(()))
        })
        .unwrap();
    assert_eq!(refs, ["session:test:three"]);
    reader
        .visit_selection::<StoreError>(
            &prepared,
            after
                .as_ref()
                .map_or(crate::read::VisitFrom::First, crate::read::VisitFrom::After),
            None,
            |row| {
                refs.push(row.target.unwrap().to_string());
                Ok(ControlFlow::Continue(()))
            },
        )
        .unwrap();
    assert_eq!(
        refs,
        ["session:test:three", "session:test:two", "session:test:one"]
    );
}
/// Every row `selection` selects, from its first.
pub(super) fn all_rows(
    reader: &crate::Reader<'_>,
    selection: &PreparedSelection<'_>,
) -> Vec<SelectionRow> {
    let mut rows = Vec::new();
    reader
        .visit_selection::<StoreError>(selection, crate::read::VisitFrom::First, None, |row| {
            rows.push(row);
            Ok(ControlFlow::Continue(()))
        })
        .unwrap();
    rows
}
fn targets(reader: &crate::Reader<'_>, text: &str, options: &Options) -> Vec<String> {
    let prepared = reader.prepare_query_selection(text, options).unwrap();
    all_rows(reader, &prepared)
        .into_iter()
        .map(|row| row.target.unwrap().to_string())
        .collect()
}
#[test]
fn latest_is_the_newest_session_and_its_identity_ignores_execution() {
    let f = fixture();
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    assert_eq!(
        targets(&reader, "latest", &options()),
        ["session:test:three"]
    );
    let latest = reader
        .prepare_query_selection("latest", &options())
        .unwrap();
    let mut changed = options();
    changed.page_size = Some(300);
    changed.random_seed = Some(999);
    assert_eq!(
        latest.query_id(),
        reader
            .prepare_query_selection("latest", &changed)
            .unwrap()
            .query_id()
    );
}
#[test]
fn latest_excludes_the_calling_session() {
    let f = fixture();
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    let mut caller = options();
    caller.self_session = Some("test:three".into());
    assert_eq!(targets(&reader, "latest", &caller), ["session:test:two"]);
}
#[test]
fn self_without_a_calling_session_is_not_found() {
    let f = fixture();
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    let refused = reader
        .prepare_query_selection("self", &options())
        .err()
        .unwrap();
    assert_eq!(refused.code(), polylogue_model::Code::NotFound);
}
/// A saved query's `self` is the session that runs it, not the one that
/// saved it, and the saved definition is the same for every caller.
#[test]
fn a_saved_self_is_each_callers_own_session() {
    let f = fixture();
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    let mut saver = options();
    saver.self_session = Some("test:three".into());
    let plan = reader.prepare_query_plan("self", &saver).unwrap();
    assert!(plan.text().contains("self"), "{}", plan.text());
    let mut bindings = polylogue_query::Bindings::default();
    bindings
        .add_saved("mine", &plan, "rev-1", "root-1")
        .unwrap();
    let caller = |session: Option<&str>| {
        let mut caller = options();
        caller.self_session = session.map(str::to_owned);
        caller.saved = bindings.saved.clone();
        caller
    };
    let ids = |session: Option<&str>| {
        let program = crate::query::compile("query:mine", &caller(session))?;
        Ok::<_, crate::query::QueryError>(
            reader
                .query_page(&program, None)
                .unwrap()
                .rows
                .iter()
                .map(|row| row["id"].as_str().unwrap().to_owned())
                .collect::<Vec<_>>(),
        )
    };
    assert_eq!(ids(Some("test:two")).unwrap(), ["test:two"]);
    assert_eq!(ids(Some("test:three")).unwrap(), ["test:three"]);
    assert_eq!(
        ids(None).unwrap_err().kind(),
        polylogue_model::Code::NotFound
    );
}
#[test]
fn latest_respects_scope() {
    let f = fixture();
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    // The newest session that also meets the other conditions, not the
    // newest session overall.
    assert_eq!(
        targets(&reader, "latest AND NOT session:test:three", &options()),
        ["session:test:two"]
    );
    let mut caller = options();
    caller.self_session = Some("test:two".into());
    assert_eq!(
        targets(&reader, "latest AND NOT session:test:three", &caller),
        ["session:test:one"]
    );
}
fn address<'a>(reader: &'a Reader<'_>, text: &str, options: &Options) -> FixedSelection<'a> {
    let ReadInput::Address(address) = reader.prepare_read(text, options).unwrap() else {
        panic!("expected an exact address for {text}");
    };
    address
}

#[test]
fn prepared_selection_keeps_block_reference() {
    let f = fixture();
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    let target = "block:test:one:m#0";
    let prepared = address(&reader, target, &options());
    let refs: Vec<_> = prepared
        .references()
        .iter()
        .map(ToString::to_string)
        .collect();
    assert_eq!(refs, [target]);
}

#[test]
fn selected_reference_survives_and_membership_keeps_offset() {
    let f = fixture();
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    let mut options = options();
    options.fields = vec!["title".into()];
    let prepared = reader
        .prepare_query_selection("sessions | offset 1 | limit 1", &options)
        .unwrap();
    let rows = all_rows(&reader, &prepared);
    assert_eq!(rows.len(), 1);
    assert_eq!(
        rows[0].target.as_ref().unwrap().to_string(),
        "session:test:two"
    );
    assert!(
        reader
            .selection_contains(
                &prepared,
                &Reference::Message(MessageId::parse("test:two:m").unwrap()),
                None,
            )
            .unwrap()
    );
    assert!(
        !reader
            .selection_contains(
                &prepared,
                &Reference::Message(MessageId::parse("test:three:m").unwrap()),
                None,
            )
            .unwrap()
    );
}
#[test]
fn group_identity_excludes_counts_and_unknown_observation_stays_unknown() {
    let f = fixture();
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    let prepared = reader
        .prepare_query_selection("sessions | group by origin", &options())
        .unwrap();
    let rows = all_rows(&reader, &prepared);
    assert_eq!(rows.len(), 1);
    assert_eq!(
        rows[0].identity,
        Some(RowIdentity::Group {
            keys: BTreeMap::from([("origin".into(), Value::String("test".into()))])
        })
    );
    assert_eq!(
        rows[0].aggregates,
        BTreeMap::from([("count".into(), Some(3.))])
    );
    assert!(rows[0].target.is_none());
}
#[test]
fn pure_bindings_preserve_closed_group_values_without_a_clock() {
    let mut bindings = polylogue_query::Bindings::default();
    let plan =
        polylogue_query::plan::prepare("tool_calls | group by outcome", &bindings, |_| Ok(()))
            .unwrap();
    bindings
        .add_saved("by-outcome", &plan, "rev", "root")
        .unwrap();
    let schema = bindings.output_schema("query:by-outcome").unwrap();
    let outcome = schema
        .fields
        .iter()
        .find(|field| field.name == "outcome")
        .unwrap();
    assert_eq!(outcome.kind, query_language::catalog::FieldKind::Exact);
    assert!(outcome.values.iter().any(|value| value == "error"));
    let kept = polylogue_query::compile::columns_schema(
        "tool_calls",
        &[polylogue_query::Column {
            name: "outcome".into(),
            kind: polylogue_query::ColKind::Text,
            reference: None,
        }],
    );
    assert_eq!(
        kept.fields[0].kind,
        query_language::catalog::FieldKind::Text
    );
    assert!(kept.fields[0].values.is_empty());
}

#[test]
fn no_hook_or_activity_events_means_unknown_live_state() {
    let mut f = WriterArchive::new();
    f.write_session(
        session_of("test:timeless"),
        vec![said(
            "test:timeless",
            "test:timeless:m",
            Role::User,
            None,
            Some("synthetic"),
        )],
    );
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    let mut options = options();
    options.fields = vec!["id".into(), "live".into()];
    let selected = reader
        .prepare_query_selection("sessions", &options)
        .unwrap();
    let rows = all_rows(&reader, &selected);
    assert_eq!(rows[0].values["live"], "unknown");
}
#[test]
fn saved_aliases_bind_to_definition_hashes_and_keep_revision_metadata() {
    let f = fixture();
    // The writer resolves saved text against the archive's origins, among
    // which the synthetic `test` is not; a condition on a directory serves.
    let first = save_definition(&f, "alpha", "sessions where cwd:/work");
    let second = save_definition(&f, "beta", "sessions where cwd:/work");
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    let a = reader
        .prepare_query_selection("query:alpha", &options())
        .unwrap();
    let b = reader
        .prepare_query_selection("query:beta", &options())
        .unwrap();
    assert_eq!(a.query_id(), b.query_id());
    assert_eq!(a.definitions()[0].revision, first);
    assert_eq!(b.definitions()[0].revision, second);
    assert!(
        matches!(&a.bound_query().query().source,polylogue_query::ast::Source::Saved{name,..} if name=="alpha")
    );
}

/// docs/saved-queries.md, Identity and Saved definitions: a query names
/// a saved query by the hash it resolved to, so a new revision of the name
/// never changes what a prepared query runs.
#[test]
fn a_saved_query_used_as_a_condition_runs_the_body_its_plan_identity_hashed() {
    let f = fixture();
    let first = save_definition(&f, "mine", "sessions where id:test:one");
    let ids = |reader: &crate::Reader<'_>, plan: &polylogue_query::plan::Plan| {
        let program = reader.lower_plan(plan, &options()).unwrap();
        let mut ids = reader
            .query_rows(&program)
            .unwrap()
            .into_iter()
            .map(|row| row["id"].as_str().unwrap().to_owned())
            .collect::<Vec<_>>();
        ids.sort();
        ids
    };
    let queries = [
        "sessions where query:mine",
        "sessions where query:mine OR id:test:three",
        "sessions where NOT query:mine",
    ];
    let plans = {
        let pool = f.reads().unwrap();
        let reader = pool.reader().unwrap();
        queries.map(|text| reader.prepare_query_plan(text, &options()).unwrap())
    };
    let revised = {
        let pool = f.reads().unwrap();
        let reader = pool.reader().unwrap();
        reader
            .prepare_query_plan("sessions where id:test:two", &options())
            .unwrap()
    };
    // Saving the name again revises its definition.
    assert_ne!(f.saved_query("mine", &revised), first);
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    let expected = [
        vec!["test:one"],
        vec!["test:one", "test:three"],
        vec!["test:three", "test:two"],
    ];
    for ((text, plan), expected) in queries.iter().zip(&plans).zip(&expected) {
        assert_eq!(&ids(&reader, plan), expected, "{text}");
        // The name now resolves to the revision, and a new query runs it.
        let current = reader.prepare_query_plan(text, &options()).unwrap();
        assert_ne!(current.query_id(), plan.query_id(), "{text}");
    }
    let current = reader.prepare_query_plan(queries[0], &options()).unwrap();
    assert_eq!(ids(&reader, &current), ["test:two"]);
}

#[test]
fn model_authored_user_task_does_not_answer_a_turn() {
    let mut f = WriterArchive::new();
    let human = said("test:turn", "test:turn:human", Role::User, Some(1000), None);
    let mut task = said("test:turn", "test:turn:task", Role::User, Some(2000), None);
    task.prompt_kind = Some(polylogue_model::PromptKind::Model);
    task.parent = Some(MessageId::parse("test:turn:human").unwrap());
    f.write_session(session_of("test:turn"), vec![human, task]);
    let options = Options {
        fields: vec![
            "id".into(),
            "answer".into(),
            "latency".into(),
            "attempts".into(),
        ],
        ..options()
    };
    let read = |f: &WriterArchive| {
        let pool = f.reads().unwrap();
        let reader = pool.reader().unwrap();
        let mut rows = vec![];
        let selection = reader.prepare_query_selection("turns", &options).unwrap();
        reader
            .visit_selection::<StoreError>(&selection, crate::read::VisitFrom::First, None, |row| {
                rows.push(row.values);
                Ok(ControlFlow::Continue(()))
            })
            .unwrap();
        rows
    };
    let before = read(&f);
    assert_eq!(before.len(), 1);
    assert!(before[0]["answer"].is_null());
    assert!(before[0]["latency"].is_null());
    assert_eq!(before[0]["attempts"], 0);
    let mut answer = said(
        "test:turn",
        "test:turn:answer",
        Role::Assistant,
        Some(3000),
        None,
    );
    answer.parent = Some(MessageId::parse("test:turn:human").unwrap());
    f.write_session(session_of("test:turn"), vec![answer]);
    let after = read(&f);
    assert_eq!(after[0]["answer"], "test:turn:answer");
    assert_eq!(after[0]["latency"], 2000);
    assert_eq!(after[0]["attempts"], 1);
}

#[test]
fn annotation_reference_keeps_its_family_and_revision() {
    let fixture = fixture();
    // Another archive's fork with no revises link, brought in through the
    // restore path: both revisions of `first`'s family stay current.
    let first = fixture.restore_note("note", None, Some("first"), "session:test:one");
    let second = crate::user_writes::new_request_id();
    fixture
        .writer
        .archive()
        .restore_annotation(
            polylogue_model::annotation::AnnotationFact {
                id: second.clone(),
                root: first.clone(),
                kind: polylogue_model::annotation::AnnotationKind::Note,
                key: None,
                value: Some(Value::String("second".into())),
                author: polylogue_model::Author::Operator,
                via: polylogue_model::authorship::Channel::Cli,
                machine: "another-machine".into(),
                created_at: polylogue_model::Timestamp::from_unix_ms(2),
                valid_until: None,
                links: vec![polylogue_model::annotation::AnnotationLink {
                    role: polylogue_model::annotation::LinkRole::About,
                    reference: Reference::parse("session:test:one").unwrap(),
                    seen_hash: None,
                    quote: None,
                    reading_version: None,
                }],
            },
            None,
        )
        .unwrap();
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let mut options = options();
    options.fields = vec!["value".into()];
    let selected = reader
        .prepare_query_selection("annotations where current:* | sort by id", &options)
        .unwrap();
    let rows: Vec<_> = all_rows(&reader, &selected)
        .into_iter()
        .map(|row| (row.target.unwrap().to_string(), row.values))
        .collect();
    assert_eq!(
        rows,
        vec![
            (
                format!("annotation:{first}@{first}"),
                serde_json::json!({"value":"first"})
            ),
            (
                format!("annotation:{first}@{second}"),
                serde_json::json!({"value":"second"})
            )
        ]
    );
    let exact = reader
        .prepare_query_selection(
            &format!("annotations where annotation:{first}@{first}"),
            &options,
        )
        .unwrap();
    let exact_values: Vec<_> = all_rows(&reader, &exact)
        .into_iter()
        .map(|row| row.values)
        .collect();
    assert_eq!(exact_values, vec![serde_json::json!({"value":"first"})]);
    assert_eq!(
        reader
            .prepare_read(&format!("annotation:{first}"), &options)
            .err()
            .unwrap()
            .code(),
        polylogue_model::Code::Ambiguous
    );
    let family = reader
        .prepare_query_selection(
            &format!("annotations where annotation:{first} | sort by id"),
            &options,
        )
        .unwrap();
    assert!(matches!(
        reader
            .prepare_read(
                &format!("annotations where annotation:{first} | sort by id"),
                &options
            )
            .unwrap(),
        ReadInput::Query(_)
    ));
    let count = all_rows(&reader, &family).len();
    assert_eq!(count, 2);
}

#[test]
fn direct_reads_keep_opaque_ids_and_ranges_whole() {
    let mut fixture = WriterArchive::new();
    let opaque_id = "test:native with | sort by id\nquote\"slash\\tab\t";
    let body = "exact stored body\nquotes \"and\" slash\\ and Łódź";
    let mut synthetic = crate::fixture::writer::event("test:session", "synthetic", 0, None);
    synthetic.at = None;
    synthetic.at_quality = polylogue_model::TimeQuality::Unknown;
    synthetic.at_precision = None;
    fixture.events = vec![synthetic];
    fixture.write_session(
        session_of("test:session"),
        ["test:a", "test:b", opaque_id]
            .into_iter()
            .map(|id| said("test:session", id, Role::User, None, Some(body)))
            .collect(),
    );
    let event_id = fixture.rows("SELECT id FROM event")[0]["id"]
        .as_str()
        .unwrap()
        .to_owned();
    save_definition(&fixture, "literal-target", "messages where message:test:a");
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let options = options();
    let reference = Reference::Message(MessageId::parse(opaque_id).unwrap());
    let opaque = address(&reader, &reference.to_string(), &options);
    assert_eq!(
        opaque.direct_target().map(ReadTarget::reference),
        Some(reference.clone())
    );
    let messages = reader
        .messages(&SessionId::parse("test:session").unwrap(), false)
        .unwrap();
    let message = messages
        .iter()
        .find(|message| message.id.to_string() == opaque_id)
        .unwrap();
    assert_eq!(message.text(), body);
    let quoted = address(
        &reader,
        &reference_atom(&ReadTarget::try_from(reference.clone()).unwrap()),
        &options,
    );
    assert_eq!(
        quoted.direct_target().map(ReadTarget::reference),
        Some(reference.clone())
    );
    assert_eq!(opaque.query_id(), quoted.query_id());
    let explicit = reader
        .prepare_query_selection(
            &format!(
                "messages where {} | sort by id",
                reference_atom(&ReadTarget::try_from(reference.clone()).unwrap())
            ),
            &options,
        )
        .unwrap();
    for address in [&opaque, &quoted] {
        let mut found = Vec::new();
        reader
            .visit_fixed_selection::<StoreError>(address, crate::read::VisitFrom::First, |row| {
                found.push(row.target.unwrap().reference());
                Ok(ControlFlow::Continue(()))
            })
            .unwrap();
        assert_eq!(found.as_slice(), std::slice::from_ref(&reference));
    }
    let rows = all_rows(&reader, &explicit);
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].values["id"], opaque_id);
    assert_eq!(rows[0].target.as_ref().unwrap().reference(), reference);
    let missing = Reference::Message(MessageId::parse(&format!("{opaque_id}missing")).unwrap());
    for target in [
        missing.to_string(),
        reference_atom(&ReadTarget::try_from(missing.clone()).unwrap()),
    ] {
        assert_eq!(
            reader.prepare_read(&target, &options).err().unwrap().code(),
            polylogue_model::Code::NotFound
        );
    }
    let saved = reader
        .prepare_query_selection("query:literal-target", &options)
        .unwrap();
    assert!(matches!(
        reader
            .prepare_read("query:literal-target", &options)
            .unwrap(),
        ReadInput::Query(_)
    ));
    let saved_ids: Vec<_> = all_rows(&reader, &saved)
        .into_iter()
        .map(|row| row.target.unwrap().to_string())
        .collect();
    assert_eq!(saved_ids, ["message:test:a"]);
    let object = explicit.query_object().unwrap();
    polylogue_query::plan::validate_object(&object).unwrap();
    let event = address(&reader, &format!("event:{event_id}"), &options);
    assert_eq!(
        event.direct_target(),
        Some(&ReadTarget::Event(event_id.clone()))
    );
    assert_eq!(
        reader
            .prepare_read("block:test:a#999", &options)
            .err()
            .unwrap()
            .code(),
        polylogue_model::Code::NotFound
    );
    let sorted = reader
        .prepare_query_selection(
            "messages where message:test:a..test:b | sort by id",
            &options,
        )
        .unwrap();
    let selected: Vec<_> = all_rows(&reader, &sorted)
        .into_iter()
        .map(|row| row.target.unwrap().to_string())
        .collect();
    assert_eq!(selected, ["message:test:a", "message:test:b"]);
    let query_rows = reader
        .prepare_query_selection("messages where message:test:a..test:b", &options)
        .unwrap();
    let query_count = all_rows(&reader, &query_rows).len();
    assert_eq!(query_count, 2);
    let range = address(&reader, "message:test:a..test:b", &options);
    assert_eq!(range.references().len(), 1);
    assert!(
        reader
            .fixed_selection_contains(&range, &Reference::parse("message:test:b").unwrap())
            .unwrap()
    );
    assert!(matches!(
        range.direct_target(),
        Some(ReadTarget::MessageRange { .. })
    ));
}

#[test]
fn direct_authored_reference_uses_family_revision_membership() {
    let fixture = fixture();
    let first = fixture.note("lesson", None, Some("first"), "session:test:one");
    let second = fixture.note("lesson", None, Some("second"), "session:test:two");
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let reference = format!("annotation:{first}@{first}");
    let prepared = address(&reader, &reference, &options());
    let selected: Vec<_> = prepared
        .references()
        .iter()
        .map(ToString::to_string)
        .collect();
    assert_eq!(selected, [reference]);
    let missing = format!("annotation:{first}@{second}");
    assert!(
        matches!(reader.prepare_read(&missing, &options()), Err(StoreError::Selection { code, .. }) if code == polylogue_model::Code::NotFound)
    );
    let wrong_family = reader
        .prepare_query_selection(&missing, &options())
        .unwrap();
    let count = all_rows(&reader, &wrong_family).len();
    assert_eq!(count, 0);
}

#[test]
fn event_read_target_uses_event_grain() {
    use crate::fixture::writer::WriterArchive;
    use polylogue_model::{Event, Output, TimeQuality};
    let mut archive = WriterArchive::new();
    let output = Output {
        events: vec![Event {
            session: None,
            kind: "synthetic_event".into(),
            at: None,
            at_quality: TimeQuality::Unknown,
            at_precision: None,
            at_until: None,
            after: None,
            range: Some((0, 1)),
            data: serde_json::json!({"synthetic":true}),
        }]
        .into_iter()
        .map(Into::into)
        .collect(),
        ..Default::default()
    };
    archive.write_output(
        "synthetic-event",
        "claude-code",
        "synthetic/event",
        output,
        1,
    );
    let pool = crate::ReadPool::open(&archive.archive).unwrap();
    let reader = pool.reader().unwrap();
    let query_rows = reader
        .prepare_query_selection("events", &options())
        .unwrap();
    let references: Vec<_> = all_rows(&reader, &query_rows)
        .into_iter()
        .map(|row| row.target.unwrap())
        .collect();
    assert_eq!(references.len(), 1);
    assert!(matches!(references[0], ReadTarget::Event(_)));
    let target = references[0].to_string();
    let direct = address(&reader, &target, &options());
    assert_eq!(direct.direct_target(), Some(&references[0]));
    assert_eq!(
        direct.references(),
        references
            .iter()
            .map(ReadTarget::reference)
            .collect::<Vec<_>>()
    );
    let plan = reader.prepare_query_plan(&target, &options()).unwrap();
    assert!(matches!(&plan.bound_query().query().source,
        polylogue_query::ast::Source::Unit { unit, implicit: true, .. } if unit == "sessions"));
}

#[test]
fn annotation_values_are_decoded_once_and_predicates_match_recorded_text() {
    let fixture = fixture();
    for text in ["", "quoted \"body\"\nnext"] {
        fixture.note("note", None, Some(text), "session:test:one");
    }
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let mut opts = options();
    opts.fields = vec!["value".into()];
    let selected = reader
        .prepare_query_selection("annotations | sort by id", &opts)
        .unwrap();
    let values: Vec<_> = all_rows(&reader, &selected)
        .into_iter()
        .map(|row| row.values["value"].clone())
        .collect();
    assert_eq!(
        values,
        vec![
            serde_json::json!(""),
            serde_json::json!("quoted \"body\"\nnext")
        ]
    );
    let selected = reader
        .prepare_query_selection("annotations where value:quoted", &opts)
        .unwrap();
    let values: Vec<_> = all_rows(&reader, &selected)
        .into_iter()
        .map(|row| row.values["value"].clone())
        .collect();
    assert_eq!(values, vec![serde_json::json!("quoted \"body\"\nnext")]);
}

/// The prepared selection that annotation writes use and the listing the query
/// command shows must select the same rows for one query.
#[test]
fn selection_and_listing_agree_when_every_row_is_committed() {
    let f = fixture();
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    let mut options = options();
    options.page_size = Some(10);
    let selected = |text: &str| {
        let prepared = reader.prepare_query_selection(text, &options).unwrap();
        all_rows(&reader, &prepared)
            .into_iter()
            .map(|row| row.target.unwrap().to_string())
            .collect::<Vec<_>>()
    };
    let listed = |text: &str| {
        let plan = reader.prepare_query_plan(text, &options).unwrap();
        let program = crate::query::lower(&plan, &options).unwrap();
        reader
            .query_page(&program, None)
            .unwrap()
            .rows
            .iter()
            .map(|row| row_target(&program, row).unwrap().to_string())
            .collect::<Vec<_>>()
    };
    for (text, expected) in [
        (
            "messages where id:\"test:two:m\" active:* duplicate:* hidden:*",
            vec!["message:test:two:m"],
        ),
        (
            "messages where message:\"test:two:m\"",
            vec!["message:test:two:m"],
        ),
        // A typed reference is not a native ID; the message reference form
        // above is how a caller holding a reference names the message.
        (
            "messages where id:\"message:test:two:m\" active:* duplicate:* hidden:*",
            vec![],
        ),
    ] {
        assert_eq!(selected(text), expected, "{text}");
        assert_eq!(listed(text), expected, "{text}");
    }
}

/// `cwd:` finds sessions through a key range over the directories sessions
/// recorded, never by reading every session row, at a deep directory and at
/// `/`; and it matches whole path components.
#[test]
fn cwd_searches_recorded_directories_and_never_scans_sessions() {
    let mut f = WriterArchive::new();
    for (id, cwd) in [
        ("test:here", "/work/morrow"),
        ("test:below", "/work/morrow/sub"),
        ("test:sibling", "/work/morrow-old"),
        ("test:elsewhere", "/elsewhere"),
    ] {
        let (session, messages) = in_directory(id, cwd, 1);
        f.write_session(session, messages);
    }
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    for text in [
        "sessions where cwd:/work/morrow",
        "sessions where cwd:/",
        "sessions where cwd:/work/morrow OR cwd:/elsewhere",
    ] {
        let program = crate::query::compile(text, &options()).unwrap();
        let plan: Vec<String> = reader
            .query(
                &format!(
                    "EXPLAIN QUERY PLAN {}",
                    program.statements.page(
                        &program.order,
                        program.params.len(),
                        None,
                        false,
                        crate::query::PageColumns::All,
                    )
                ),
                &[],
            )
            .unwrap()
            .into_iter()
            .map(|row| row["detail"].as_str().unwrap().to_owned())
            .collect();
        assert!(
            plan.iter()
                .any(|step| step.starts_with("SEARCH session_directory")),
            "{text}: {plan:#?}"
        );
        assert!(
            !plan
                .iter()
                .any(|step| step == "SCAN s" || step.starts_with("SCAN s ")),
            "{text}: {plan:#?}"
        );
    }
    let mut options = options();
    options.page_size = None;
    options.fields = vec!["id".into()];
    let ids = |text: &str| {
        let selected = reader.prepare_query_selection(text, &options).unwrap();
        let mut ids: Vec<_> = all_rows(&reader, &selected)
            .into_iter()
            .map(|row| row.values["id"].as_str().unwrap().to_owned())
            .collect();
        ids.sort();
        ids
    };
    assert_eq!(
        ids("sessions where cwd:/work/morrow"),
        ["test:below", "test:here"]
    );
    assert_eq!(ids("sessions where cwd:/").len(), 4);
}

#[test]
fn unseeded_random_windows_keep_rows_and_their_order() {
    let fixture = fixture();
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let mut options = options();
    options.random_seed = None;
    for count in 1..=3 {
        let selection = reader
            .prepare_query_selection(
                &format!("sessions | sort by random() | limit {count}"),
                &options,
            )
            .unwrap();
        let rows = all_rows(&reader, &selection);
        assert_eq!(rows.len(), count);
        let targets = rows
            .iter()
            .map(|row| row.target.as_ref().unwrap().to_string())
            .collect::<std::collections::BTreeSet<_>>();
        assert_eq!(targets.len(), count);
        assert!(rows.windows(2).all(|pair| {
            pair[0].position.values[1].as_i64().unwrap()
                <= pair[1].position.values[1].as_i64().unwrap()
        }));
    }
}

#[test]
fn matches_evaluate_selected_parents_once_and_keep_their_order() {
    let fixture = fixture();
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let mut options = options();
    options.random_seed = None;
    for order in ["id desc", "random()"] {
        for _ in 0..8 {
            let selection = reader.prepare_query_selection(
                &format!("sessions where exists messages(role:assistant) | sort by {order} | limit 2 | matches"),
                &options
            ).unwrap();
            let rows = all_rows(&reader, &selection);
            assert_eq!(rows.len(), 2, "{order}");
            let parents = rows
                .iter()
                .map(|row| row.values["parent"].as_str().unwrap())
                .collect::<Vec<_>>();
            assert_ne!(parents[0], parents[1]);
            if order == "id desc" {
                assert_eq!(parents, ["session:test:two", "session:test:three"]);
            } else {
                assert!(
                    rows[0].position.values[1].as_i64().unwrap()
                        <= rows[1].position.values[1].as_i64().unwrap()
                );
            }
            for row in &rows {
                assert_eq!(
                    row.values["parent"],
                    format!("session:{}", row.values["parent.id"].as_str().unwrap())
                );
            }
        }
    }
}

/// Two sessions, each with two tool calls.
fn sessions_with_calls() -> WriterArchive {
    let mut f = WriterArchive::new();
    for id in ["test:one", "test:two"] {
        let calls = message_in(
            id,
            &format!("{id}-m"),
            Role::Assistant,
            1,
            (0..2)
                .map(|n| shell_block(&format!("{id}-{n}"), "true"))
                .collect(),
        );
        let results = message_in(
            id,
            &format!("{id}-r"),
            Role::User,
            1,
            (0..2)
                .map(|n| result_block(&format!("{id}-{n}"), ToolOutcome::Ok, ""))
                .collect(),
        );
        f.write_session(session_of(id), vec![calls, results]);
    }
    f
}

#[test]
fn session_field_uses_session_index() {
    let f = sessions_with_calls();
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    let program = crate::query::compile("tool_calls where session:test:one", &options()).unwrap();
    let plan: Vec<String> = reader
        .query(
            &format!(
                "EXPLAIN QUERY PLAN {}",
                program.statements.page(
                    &program.order,
                    program.params.len(),
                    None,
                    false,
                    crate::query::PageColumns::All,
                )
            ),
            &values(&program.params),
        )
        .unwrap()
        .into_iter()
        .map(|row| row["detail"].as_str().unwrap().to_owned())
        .collect();
    assert!(
        plan.iter()
            .any(|step| step.contains("USING INDEX tool_call_session")),
        "{plan:#?}"
    );
    assert!(
        !plan
            .iter()
            .any(|step| step == "SCAN t" || step.starts_with("SCAN t ")),
        "{plan:#?}"
    );
}

#[test]
fn session_field_and_reference_return_same_rows() {
    let f = sessions_with_calls();
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    let mut options = options();
    options.page_size = None;
    let rows = |text: &str| {
        let program = crate::query::compile(text, &options).unwrap();
        let mut keys: Vec<i64> = reader
            .query_rows(&program)
            .unwrap()
            .into_iter()
            .map(|row| row["_pk"].as_i64().unwrap())
            .collect();
        keys.sort_unstable();
        keys
    };
    let by_field = rows("tool_calls where session:test:one");
    assert_eq!(by_field.len(), 2);
    assert_eq!(by_field, rows("test:one | tool_calls"));
}

#[test]
fn fixed_populations_keep_zero_one_many_grains_and_cursor_order() {
    use crate::read::VisitFrom;
    let fixture = fixture();
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    for references in [
        vec![],
        vec!["session:test:two"],
        vec![
            "message:test:three:m",
            "session:test:one",
            "message:test:two:m",
        ],
    ] {
        let references: Vec<Reference> = references
            .into_iter()
            .map(|reference| Reference::parse(reference).unwrap())
            .collect();
        let selected = reader
            .prepare_fixed_selection("sessions", &references, &options(), None)
            .unwrap();
        let mut rows = Vec::new();
        reader
            .visit_fixed_selection::<StoreError>(&selected, VisitFrom::First, |row| {
                rows.push(row);
                Ok(ControlFlow::Continue(()))
            })
            .unwrap();
        assert_eq!(
            rows.iter()
                .map(|row| row.target.as_ref().unwrap().reference())
                .collect::<Vec<_>>(),
            references
        );
        if let Some(first) = rows.first() {
            let mut later = Vec::new();
            reader
                .visit_fixed_selection::<StoreError>(
                    &selected,
                    VisitFrom::After(&first.position),
                    |row| {
                        later.push(row.target.unwrap().reference());
                        Ok(ControlFlow::Continue(()))
                    },
                )
                .unwrap();
            assert_eq!(later, references[1..]);
        }
        if let Some(last) = rows.last() {
            let mut earlier = Vec::new();
            reader
                .visit_fixed_selection::<StoreError>(
                    &selected,
                    VisitFrom::Before(&last.position),
                    |row| {
                        earlier.push(row.target.unwrap().reference());
                        Ok(ControlFlow::Continue(()))
                    },
                )
                .unwrap();
            assert_eq!(
                earlier,
                references[..references.len() - 1]
                    .iter()
                    .rev()
                    .cloned()
                    .collect::<Vec<_>>()
            );
        }
        for reference in &references {
            assert!(
                reader
                    .fixed_selection_contains(&selected, reference)
                    .unwrap()
            );
        }
    }
}

#[test]
fn fixed_identity_commits_to_order_and_multiplicity_independently_of_query_or() {
    let fixture = fixture();
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let references = [
        Reference::parse("session:test:two").unwrap(),
        Reference::parse("message:test:three:m").unwrap(),
    ];
    let text = format!("{} OR {}", references[0], references[1]);
    let union = reader.prepare_query_plan(&text, &options()).unwrap();
    let fixed = reader
        .prepare_fixed_selection(&text, &references, &options(), None)
        .unwrap();
    let ordered = fixed.query_id();
    assert_ne!(ordered, union.query_id());
    assert_ne!(
        ordered,
        FixedReadPopulation::identity(&[references[1].clone(), references[0].clone()]).unwrap()
    );

    let many: Vec<_> = references.iter().cycle().take(1_100).cloned().collect();
    let fixed = reader
        .prepare_fixed_selection("ordered references", &many, &options(), None)
        .unwrap();
    assert_ne!(fixed.query_id(), ordered);
    let mut visited = Vec::new();
    reader
        .visit_fixed_selection::<StoreError>(&fixed, crate::read::VisitFrom::Last, |row| {
            visited.push(row.target.unwrap().reference());
            Ok(ControlFlow::Continue(()))
        })
        .unwrap();
    assert_eq!(visited, many.into_iter().rev().collect::<Vec<_>>());
}

/// An unlimited reading must show exactly the listing's fields, even when
/// the completion counts still describe a previous version of the session.
#[test]
fn session_response_fields_follow_the_snapshot_and_the_listing() {
    use crate::fixture::writer::{event, link, message, sid};
    use polylogue_model::LinkKind;
    use serde_json::json;

    let response = |session: &str, n: i64, model: &str| {
        let mut m = message(&format!("m{n}"), session, Role::Assistant, n, vec![]);
        m.model = Some(model.into());
        m.usage.input = Some(3);
        m.usage.output = Some(5);
        m
    };
    let check = |f: &WriterArchive, session: &str| {
        let pool = f.reads().unwrap();
        let reader = pool.reader().unwrap();
        let id = sid(session);
        let clock = options().clock;
        let grouped = reader
            .session_fields(&id, SESSION_RESPONSE_FIELDS, &clock)
            .unwrap();
        let separate: Vec<_> = SESSION_RESPONSE_FIELDS
            .iter()
            .flat_map(|name| reader.session_fields(&id, &[*name], &clock).unwrap())
            .collect();
        assert_eq!(grouped, separate);
        assert_eq!(grouped.len(), 4);
        grouped
            .into_iter()
            .map(|field| field.value)
            .collect::<Vec<_>>()
    };
    const PRICED: &str = "claude-3-haiku-20240307";
    let mut f = WriterArchive::new();
    f.write("parent", vec![response("parent", 1, PRICED)]);
    let priced = check(&f, "parent");
    assert_eq!(priced[0], PRICED);
    assert_eq!(priced[1].as_f64(), Some(0.000007));
    assert_eq!(priced[2].as_f64(), Some(0.0));
    assert_eq!(priced[3], true);

    let pause = f.writer.sender().pause_summary_for_test();
    f.write_underived(
        "parent",
        vec![
            response("parent", 2, "other"),
            response("parent", 3, "other"),
        ],
    );
    pause.wait().unwrap();
    assert_eq!(
        f.rows("SELECT count(*) AS n FROM summary_pending"),
        [json!({"n":1})]
    );
    let pending = check(&f, "parent");
    assert_eq!(pending[0], "other");
    assert_eq!(pending[1], priced[1]);
    assert_eq!(pending[3], false);
    pause.release();
    f.writer.summarize().unwrap();
    assert_eq!(check(&f, "parent"), pending);
    // A settled row with an obsolete summary version is equally unusable.
    let index =
        crate::archive::open_write(&f.archive.index_db(), crate::archive::cache::SETUP).unwrap();
    index.execute_batch(
        "UPDATE summary_state SET version='0' WHERE name='ordered';
         UPDATE session_field_count SET count=99 WHERE field='model' AND value='claude-3-haiku-20240307';"
    ).unwrap();
    drop(index);
    assert_eq!(check(&f, "parent"), pending);

    f.links.push(link(
        LinkKind::Spawn,
        "claude-code:parent",
        "claude-code:child",
    ));
    f.write("child", vec![response("child", 1, PRICED)]);
    assert_eq!(check(&f, "parent")[2], priced[1]);

    f.write(
        "tie",
        vec![response("tie", 1, "a"), response("tie", 2, "b")],
    );
    check(&f, "tie");
    f.write(
        "empty",
        vec![
            response("empty", 1, ""),
            response("empty", 2, ""),
            response("empty", 3, "other"),
        ],
    );
    assert_eq!(
        check(&f, "empty"),
        [json!(""), Value::Null, Value::Null, json!(false)]
    );
    let mut unknown = response("unknown", 1, PRICED);
    unknown.production.response_boundary_unknown = Some(true);
    f.write("unknown", vec![unknown]);
    assert_eq!(
        check(&f, "unknown"),
        [json!(PRICED), Value::Null, Value::Null, json!(false)]
    );
    f.events.push(event(
        "claude-code:boundary",
        "response_boundaries_unknown",
        1,
        None,
    ));
    f.write("boundary", vec![]);
    assert_eq!(
        check(&f, "boundary"),
        [Value::Null, Value::Null, Value::Null, json!(false)]
    );
}

#[test]
fn session_response_fields_reach_event_only_sessions_by_exact_reference() {
    use crate::fixture::writer::{event, sid};
    let mut f = WriterArchive::new();
    let mut output = polylogue_model::Output::default();
    output.push_event(event("claude-code:stub", "hook_notification", 1, None));
    f.write_output("events", "claude-code", "/p/events", output, 1);
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    let id = sid("stub");
    assert!(reader.session(&id).unwrap().is_some());
    let clock = options().clock;
    // A listing omits an event-only stub. The header names this session
    // explicitly, so the response fields remain available (docs/query.md).
    let grouped = reader
        .session_fields(&id, SESSION_RESPONSE_FIELDS, &clock)
        .unwrap();
    let individual: Vec<_> = SESSION_RESPONSE_FIELDS
        .iter()
        .flat_map(|field| reader.session_fields(&id, &[*field], &clock).unwrap())
        .collect();
    assert_eq!(grouped, individual);
    assert_eq!(grouped.len(), 4);
    assert!(grouped[0].value.is_null());
    assert!(grouped[1].value.is_null());
    assert!(grouped[2].value.is_null());
    assert_eq!(grouped[3].value, true);
}

#[test]
fn unlimited_session_response_fields_share_the_message_scan() {
    use crate::fixture::writer::{message, sid};
    use crate::read::limit::ReadLimit;
    use std::time::Instant;

    let mut f = WriterArchive::new();
    f.write(
        "long",
        (1..=4096)
            .map(|n| {
                let mut m = message(&format!("m{n}"), "long", Role::Assistant, n, vec![]);
                m.model = Some("claude-3-haiku-20240307".into());
                m.usage.input = Some(3);
                m.usage.output = Some(5);
                m
            })
            .collect(),
    );
    let pool = f.reads().unwrap();
    let clock = options().clock;
    let id = sid("long");
    let limit = ReadLimit::without_deadline(Default::default());
    limit.scope(|| {
        let reader = pool.reader().unwrap();
        let measured = |grouped: bool| {
            let start = limit.sqlite_steps();
            let began = Instant::now();
            let values = if grouped {
                reader.session_fields(&id, SESSION_RESPONSE_FIELDS, &clock).unwrap()
            } else {
                SESSION_RESPONSE_FIELDS.iter().flat_map(|name| {
                    reader.session_fields(&id, &[*name], &clock).unwrap()
                }).collect()
            };
            (values, limit.sqlite_steps() - start, began.elapsed())
        };
        // Warm both statement sets before comparing the same pinned rows.
        measured(false);
        measured(true);
        let (listing, separate, before) = measured(false);
        let (header, together, after) = measured(true);
        assert_eq!(header, listing);
        assert_eq!(header.len(), 4);
        eprintln!("4096 responses: separate {separate} steps in {before:?}, together {together} steps in {after:?}");
        assert!(together * 3 < separate * 2, "{together} vs {separate} steps");
    });
}

#[test]
fn applies_field_marks_each_method_state() {
    use polylogue_model::{
        annotation::{AnnotationKind, LinkRole, NewAnnotation, NewAnnotationLink},
        read::Applicability,
        user::UserWrite,
    };
    let mut archive = WriterArchive::new();
    for (id, cwd) in [("test:one", "/project/a"), ("test:two", "/project/b")] {
        let mut session = session_of(id);
        session.cwd = vec![cwd.into()];
        archive.write_session(
            session,
            vec![said(
                id,
                &format!("{id}:m"),
                Role::Assistant,
                Some(1),
                Some("example"),
            )],
        );
    }
    let method = serde_json::json!({
        "inputs":["one case"],"conditions":[{"name":"case observed","check":{"query":"sessions where id:test:one","expect":"rows"}}],
        "steps":["Compare the original and corrected counts"],"expected":"counts agree","stop":["evidence unavailable"]
    });
    let id = archive
        .user(UserWrite::Assert {
            annotations: vec![NewAnnotation {
                kind: AnnotationKind::Method,
                key: Some("compare_counts".into()),
                value: Some(method.clone()),
                valid_until: None,
                links: vec![NewAnnotationLink {
                    role: LinkRole::About,
                    reference: Reference::parse("session:test:one").unwrap(),
                }],
            }],
        })
        .unwrap();
    let pool = archive.reads().unwrap();
    let reader = pool.reader().unwrap();
    let opts = options();
    let method = serde_json::from_value(method).unwrap();
    for (scope, want) in [
        ("cwd:/project/a", Applicability::Applicable),
        ("cwd:/project/b", Applicability::NotApplicable),
        ("here", Applicability::Unassessed),
    ] {
        let state = reader.assess_method(&method, scope, &opts).unwrap();
        assert_eq!(state.state, want);
        let selected = targets(
            &reader,
            &format!("annotations where kind:method applies:{scope}"),
            &opts,
        );
        if want == Applicability::Applicable {
            assert_eq!(selected, [format!("annotation:{id}@{id}")]);
        } else {
            assert!(selected.is_empty());
        }
    }
}
