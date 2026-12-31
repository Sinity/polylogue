use super::originating_client;
use crate::fixture::writer::WriterArchive;
use crate::read::limit::ReadLimit;
use polylogue_model::{Event, Output, Session, SessionId, SessionKind};
use serde_json::json;

#[test]
fn originating_client_reads_headers_only_and_refuses_conflicts() {
    let mut archive = WriterArchive::new();
    let id = SessionId::parse("codex:thread").unwrap();
    let event = |kind, data| Event::new(Some(id.clone()), kind, None, data);
    let meta =
        |thread: &str, name: &str| event("session_meta", json!({"id": thread, "originator": name}));
    let append = |archive: &mut WriterArchive, events: Vec<Event>| {
        archive.append_output(
            "rollout",
            "codex",
            "/p/rollout.jsonl",
            events.len() as u64,
            |at| Output {
                sessions: vec![Session::new(id.clone(), SessionKind::Main)],
                events: events
                    .into_iter()
                    .zip(at..)
                    .map(|(mut e, i)| {
                        e.range = Some((i, i + 1));
                        e.into()
                    })
                    .collect(),
                ..Output::default()
            },
        );
    };
    let measure = |archive: &WriterArchive, expected: Option<&str>| {
        let pool = archive.reads().unwrap();
        let limit = ReadLimit::without_deadline(Default::default()).with_statement_costs();
        limit.scope(|| {
            let reader = pool.reader().unwrap();
            let conn = reader.conn().unwrap();
            let pk = conn
                .query_row("SELECT pk FROM session WHERE id='codex:thread'", [], |r| {
                    r.get(0)
                })
                .unwrap();
            let before = limit.statement_steps();
            assert_eq!(originating_client(conn, pk).unwrap().as_deref(), expected);
            limit.statement_steps() - before
        })
    };
    append(
        &mut archive,
        vec![meta("parent", "other"), meta("thread", "cli")],
    );
    let small = measure(&archive, Some("cli"));
    append(
        &mut archive,
        (0..1024)
            .map(|i| event("turn_context", json!({"n":i})))
            .collect(),
    );
    let large = measure(&archive, Some("cli"));
    assert!(small > 0 && large <= small + 50, "{small} → {large}");
    append(&mut archive, vec![meta("thread", "other")]);
    measure(&archive, None);
}
