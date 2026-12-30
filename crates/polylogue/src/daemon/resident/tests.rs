use super::*;
use crate::test_daemon;
use polylogue_model::read::{Format, ReadBudget, ReadDelivery, ReadOptions};
use polylogue_store::read::limit::ReadLimit;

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
    daemon
        .warm
        .summary()
        .resident
        .expect("a cache budget was applied")
}

#[test]
fn repeated_reads_reuse_only_the_requested_content() {
    let test = test_daemon::start("a question to read twice");
    let daemon = &test.daemon;
    let configure_now = || configure(daemon, &daemon.reads.reader().unwrap(), false);
    configure_now();
    let cold = first_page(daemon);
    assert!(cold.contains("a question to read twice"));
    let first = resident(daemon);
    assert_eq!(first.sessions, 0);
    assert!(first.groups > 0);
    assert_eq!(first_page(daemon), cold);
    assert!(resident(daemon).group_hits > first.group_hits);
    test.set("daemon.resident_memory", "0");
    configure_now();
    let emptied = resident(daemon);
    assert_eq!(
        (emptied.budget_bytes, emptied.groups, emptied.group_bytes),
        (0, 0, 0)
    );
    assert_eq!(first_page(daemon), cold);
}

/// The status refresh must not read prior queries to choose what to retain.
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
    let limit = ReadLimit::without_deadline(Default::default()).with_statement_costs();
    limit.scope(snapshot);
    assert!(resident(daemon).budget_bytes > 0);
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
