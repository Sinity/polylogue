use super::*;
use crate::test_daemon;
use polylogue_model::read::{Format, ReadBudget, ReadDelivery, ReadOptions};

const SESSION: &str = "claude-code:s1";

/// The first page of the session as JSON text, as a client receives it,
/// without the run's own time and read position, which differ between any
/// two runs.
fn first_page(daemon: &Daemon) -> String {
    let answer = test_daemon::read_call(polylogue_reading::ReadRequest {
        start: Default::default(),
        references: None,
        accepted_question: None,
        fixed_run: None,
        target: SESSION.into(),
        options: ReadOptions::default(),
        delivery: ReadDelivery::Page,
        format: Format::Json,
        budget: ReadBudget::Tokens(4_000),
        alternates: Vec::new(),
        cursor: None,
    })
    .answer(daemon);
    serde_json::to_string(&crate::test_answers::read(answer).document).unwrap()
}

fn resident(daemon: &Daemon) -> crate::protocol::status::Resident {
    daemon
        .warm
        .summary(true)
        .resident
        .expect("a preparation ran")
}

#[test]
fn a_prepared_session_reads_from_memory_as_it_reads_from_the_index() {
    // The session was active in March and is not live, so nothing holds it
    // until a read names it.
    let test = test_daemon::start("a question to read twice");
    let daemon = &test.daemon;
    let pk = daemon
        .reads
        .reader()
        .unwrap()
        .item_state(&polylogue_model::SessionId::parse(SESSION).unwrap())
        .unwrap()
        .unwrap()
        .session_pk;
    let cold = first_page(daemon);
    assert!(cold.contains("a question to read twice"));

    let order = order(daemon, false).unwrap();
    assert!(!order.recent.contains(&pk) && !order.live.contains(&pk));
    assert_eq!(order.named, vec![pk]);
    assert_eq!(
        prepare(daemon, &order, 64 << 20).unwrap(),
        Prepared::Complete
    );
    let prepared = resident(daemon);
    assert_eq!(prepared.sessions, 1);
    assert!(prepared.session_bytes > 0 && prepared.session_bytes <= prepared.budget_bytes);

    let warm = first_page(daemon);
    assert_eq!(warm, cold);
    let read = resident(daemon);
    assert!(read.session_hits > prepared.session_hits, "{read:?}");
    assert!(read.group_hits > prepared.group_hits, "{read:?}");
}

#[test]
fn a_budget_of_nothing_gives_every_session_back() {
    let test = test_daemon::start("a question to forget");
    let daemon = &test.daemon;
    first_page(daemon);
    let order = order(daemon, false).unwrap();
    prepare(daemon, &order, 64 << 20).unwrap();
    assert_eq!(resident(daemon).sessions, 1);
    test.set("daemon.resident_memory", "0");
    assert_eq!(budget(daemon, false), 0);
    prepare(daemon, &order, budget(daemon, false)).unwrap();
    let emptied = resident(daemon);
    assert_eq!(
        (
            emptied.sessions,
            emptied.session_bytes,
            emptied.groups,
            emptied.group_bytes
        ),
        (0, 0, 0, 0)
    );
}
