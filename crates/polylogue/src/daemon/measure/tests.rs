use super::run;
use polylogue_model::{Block, Role, Session, SessionId, SessionKind, Usage};
use polylogue_store::fixture::writer::{WriterArchive, message_in};
use query_language::time::DaySetting;

#[test]
fn measures_on_a_fresh_reader_see_current_tags_without_a_preceding_query() {
    let mut f = WriterArchive::new();
    for id in ["codex:shown", "codex:hidden"] {
        // 20 000 input tokens at 250 nano-USD each: a known cost of 5 000 000
        // nano-USD from a priced model's usage.
        let mut reply = message_in(
            id,
            &format!("{id}:reply"),
            Role::Assistant,
            1_700_000_000_000,
            vec![Block::Text {
                text: "reply".into(),
            }],
        );
        reply.model = Some("claude-3-haiku-20240307".into());
        reply.usage = Usage {
            input: Some(20_000),
            output: Some(0),
            ..Usage::default()
        };
        f.write_session(
            Session::new(SessionId::parse(id).unwrap(), SessionKind::Main),
            vec![reply],
        );
    }
    f.note("hidden", None, None, "session:codex:hidden");
    let day = DaySetting::new(jiff::tz::TimeZone::UTC, "00:00:00".parse().unwrap()).unwrap();
    let pool = f.reads().unwrap();

    let reader = pool.reader().unwrap();
    let usage = run(
        &reader,
        "usage",
        None,
        (None, None),
        1_700_000_100_000,
        &day,
    )
    .unwrap();
    assert_eq!(usage["known_response_messages"], 2);
    assert_eq!(usage["hidden_sessions"], 1);
    drop(reader);

    let reader = pool.reader().unwrap();
    let quota = run(
        &reader,
        "quota",
        None,
        (None, None),
        1_700_000_100_000,
        &day,
    )
    .unwrap();
    assert_eq!(quota["now"], 1_700_000_100_000_i64);
    assert!(quota["tools"].is_array(), "{quota}");
}
