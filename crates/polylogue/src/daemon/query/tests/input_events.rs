use super::*;
use polylogue_model::{Event, Output, Session, SessionId, SessionKind};
use polylogue_store::ReadPool;
use polylogue_store::fixture::writer::WriterArchive;

#[test]
fn kept_input_observations_keep_their_data_and_their_missing_session() {
    let mut w = WriterArchive::new();
    let sid = SessionId::parse("hermes:conversation").unwrap();
    let data = json!({"approved":false,"exit_code":null,"paths":[" λ.rs "],"nested":{"count":0}});
    let event = |session| Event {
        session,
        kind: "hermes_verification_event".into(),
        at: None,
        at_quality: polylogue_model::TimeQuality::Unknown,
        at_precision: None,
        at_until: None,
        after: None,
        range: Some((0, 100)),
        data: data.clone(),
    };
    w.write_output(
        "ledger",
        "hermes",
        "/neutral/verification_evidence.db.jsonl",
        Output {
            sessions: vec![Session::new(sid.clone(), SessionKind::Main)],
            events: vec![event(None), event(Some(sid.clone()))]
                .into_iter()
                .map(Into::into)
                .collect(),
            ..Output::default()
        },
        100,
    );
    let pool = ReadPool::open(&w.archive).unwrap();
    let reader = pool.reader().unwrap();
    let kept = save_rows(&reader, ask("events")).unwrap();
    let kept_rows = kept["rows"].as_array().unwrap();
    assert_eq!(kept_rows.len(), 2);
    for row in kept_rows {
        assert_eq!(row["data"], data);
    }
    assert_eq!(
        kept_rows.iter().filter(|r| r["session"].is_null()).count(),
        1
    );
}
