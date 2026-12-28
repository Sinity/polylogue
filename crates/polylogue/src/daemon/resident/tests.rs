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

fn resident(daemon: &Daemon) -> polylogue_store::ResidentSummary {
    daemon.warm.summary().resident.expect("a preparation ran")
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

    let order = order(daemon, false, None, false).unwrap();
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
    let order = order(daemon, false, None, false).unwrap();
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

/// What following one commit costs the resident set and the status snapshot,
/// in steps, on an archive with this many old query runs and side files.
fn steps_after_a_commit(old: u32) -> u64 {
    let test = test_daemon::start("a question asked often");
    let daemon = &test.daemon;
    first_page(daemon);
    let paths = daemon.archive.paths();
    let copies = |sql: String| {
        format!(
            "WITH RECURSIVE n(x) AS (VALUES(1) UNION ALL SELECT x+1 FROM n WHERE x<{old}) {sql}"
        )
    };
    let queries = rusqlite::Connection::open(paths.queries_db()).unwrap();
    let added = queries
        .execute(
            &copies(
                "INSERT INTO query_run SELECT 'old-'||x,binding_hash,run_hash,query,
                    query_reference,started_at,read_position,author,via,outcome,count,exact,
                    finished_at,begin_record,outcome_record,commit_number
                 FROM n CROSS JOIN (SELECT * FROM query_run WHERE begin_record IS NOT NULL
                    AND query_reference IS NULL LIMIT 1)"
                    .into(),
            ),
            [],
        )
        .unwrap();
    assert_eq!(added, old as usize);
    rusqlite::Connection::open(paths.index_db())
        .unwrap()
        .execute(
            &copies(
                "INSERT INTO side_file(input,origin,kind) SELECT 'old-'||x,'synthetic','task' FROM n"
                    .into(),
            ),
            [],
        )
        .unwrap();

    let snapshot = || {
        let commits = daemon.writer().commits_made();
        let reader = daemon.reads.reader().unwrap();
        daemon.status_snapshot.refresh(daemon, &reader, commits);
    };
    snapshot();
    let first = order(daemon, false, None, false).unwrap();
    assert!(!first.named.is_empty());
    let limit = ReadLimit::without_deadline(Default::default()).with_statement_costs();
    let (kept, unasked) = limit.scope(|| {
        snapshot();
        (
            order(daemon, false, Some(&first), true).unwrap(),
            order(daemon, false, Some(&first), false).unwrap(),
        )
    });
    // No query ran in between, so the names stand however old they are.
    assert_eq!((&kept, &unasked), (&first, &first));
    limit.statement_steps()
}

#[test]
fn old_runs_and_side_files_are_not_read_again_after_a_commit() {
    let (few, many) = (steps_after_a_commit(100), steps_after_a_commit(10_000));
    assert!(few > 0);
    assert!(
        many < 2 * few,
        "{few} steps with 100 old rows of each kind, {many} with 10,000"
    );
}
