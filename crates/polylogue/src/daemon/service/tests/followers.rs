//! What the threads that follow commits cost together on an archive with
//! much history, counted by the threads themselves.
use crate::test_daemon::{self, TestDaemon};
use polylogue_store::activity::{KeptStatements, kept_statements};
use serde_json::json;
use std::io::Write;
use std::time::{Duration, Instant};

const DELIVERIES: u32 = 10_000;
const QUERY_RUNS: u32 = 5_000;
const QUOTA_REPORTS: u32 = 5_000;
const SIDE_FILES: u32 = 10_000;

/// A Codex rollout that states the limits' use `QUOTA_REPORTS` times over
/// the last six days, each time with another figure.
fn write_quota_reports(test: &TestDaemon) {
    const ID: &str = "0199a000-0000-7000-8000-000000000001";
    let now = test.daemon.clock.now();
    let step = Duration::from_secs(6 * 86_400) / QUOTA_REPORTS;
    let at = |n: u32| (now - step * (QUOTA_REPORTS - n)).to_string();
    let mut lines = vec![
        json!({"timestamp": at(0), "type": "session_meta", "payload": {
            "id": ID, "timestamp": at(0), "cwd": "/home/op/morrow",
            "originator": "codex_cli_rs", "cli_version": "0.130.0"}}),
        json!({"timestamp": at(0), "type": "response_item", "payload": {
            "type": "message", "role": "user",
            "content": [{"type": "input_text", "text": "Keep a record of the limits."}]}}),
    ];
    let resets = now.as_second() + 90_000;
    lines.extend((0..QUOTA_REPORTS).map(|n| {
        json!({"timestamp": at(n), "type": "event_msg", "payload": {
            "type": "token_count", "info": null, "rate_limits": {"secondary": {
                "used_percent": f64::from(n) / 100.0, "window_minutes": 10_080,
                "resets_at": resets}}}})
    }));
    let text: String = lines.iter().map(|line| format!("{line}\n")).collect();
    let directory = test.home.join(".codex/sessions/2026/12/21");
    std::fs::create_dir_all(&directory).unwrap();
    let name = format!("rollout-2026-12-21T00-00-00-{ID}.jsonl");
    std::fs::write(directory.join(name), text).unwrap();
}

/// Old rows of the other kinds, written while no daemon has the archive.
fn write_old_rows(paths: &polylogue_store::paths::HomePaths) {
    let numbers = |to: u32| {
        format!("WITH RECURSIVE n(x) AS (VALUES(1) UNION ALL SELECT x+1 FROM n WHERE x<{to})")
    };
    let deliveries = numbers(DELIVERIES);
    let runs = numbers(QUERY_RUNS);
    let files = numbers(SIDE_FILES);
    let run = |path: std::path::PathBuf, sql: String| {
        rusqlite::Connection::open(path)
            .unwrap()
            .execute_batch(&sql)
            .unwrap();
    };
    run(
        paths.authored_db(),
        format!(
            "BEGIN;
             {deliveries}
             INSERT INTO delivery(id,recipient_kind,sender,event,at,content_hash,bytes,body,
                 refs_json,execution,commit_number)
               SELECT 'old-'||x,'operator','hook','session_brief',x,x'00',0,x'00','[]','live',
                 (SELECT CAST(value AS INTEGER) FROM meta WHERE key='commit_number') FROM n;
             INSERT INTO delivery_event(delivery,outcome,at,request,commit_number)
               SELECT id,'delivered',at,'request-'||id,commit_number FROM delivery
               WHERE id LIKE 'old-%';
             COMMIT;"
        ),
    );
    run(
        paths.queries_db(),
        format!(
            "{runs}
             INSERT INTO query_run SELECT 'old-'||x,binding_hash,run_hash,query,
                 query_reference,started_at,read_position,author,via,outcome,count,exact,
                 finished_at,begin_record,outcome_record,commit_number
               FROM n CROSS JOIN (SELECT * FROM query_run WHERE begin_record IS NOT NULL
                 AND query_reference IS NULL LIMIT 1);"
        ),
    );
    run(
        paths.index_db(),
        format!(
            "{files}
             INSERT INTO side_file(input,origin,kind) SELECT 'old-'||x,'synthetic','task' FROM n;"
        ),
    );
}

/// Only notices and status follow commits. The one-shot vector preload
/// can exit before the first sample, and demand reads run on their callers.
fn steps() -> (u64, Vec<KeptStatements>) {
    const THREADS: [&str; 2] = ["polylogue-notices", "polylogue-status"];
    let kept: Vec<_> = kept_statements()
        .into_iter()
        .filter(|thread| THREADS.contains(&thread.thread.as_str()))
        .collect();
    assert_eq!(
        kept.iter().map(|t| t.thread.as_str()).collect::<Vec<_>>(),
        THREADS,
        "{kept:?}"
    );
    (kept.iter().map(|thread| thread.steps).sum(), kept)
}

/// Notices and the status snapshot together stay within
/// 10 million steps for 600 commits a minute and within 20,000 for a minute
/// without one. A twentieth of that minute is run; a busy machine makes the
/// threads do less in it, never more.
#[test]
fn following_commits_costs_little_however_much_is_stored() {
    let mut test = test_daemon::start("a question asked often");
    write_quota_reports(&test);
    let count = |test: &TestDaemon, sql: &str| -> u32 {
        rusqlite::Connection::open(test.daemon.archive.paths().index_db())
            .unwrap()
            .query_row(sql, [], |row| row.get(0))
            .unwrap()
    };
    const REPORTS: &str = "SELECT count(*) FROM event WHERE kind='quota_report'";
    test.wait_for(|_| count(&test, REPORTS) == QUOTA_REPORTS);
    // One recorded query, for the old runs to repeat.
    let rows = json!({"selection": "sessions", "page_size": 5});
    let answer = test_daemon::Call::new("rows", rows).answer(&test.daemon);
    assert_eq!(answer.exit_code(), 0, "{answer:?}");
    let paths = test.daemon.archive.paths().clone();
    test.restart_after_stop(|| write_old_rows(&paths));
    test.wait_for(|_| true);
    assert_eq!(count(&test, "SELECT count(*) FROM side_file"), SIDE_FILES);

    let part = Duration::from_secs(3);
    std::thread::sleep(part);
    let (before, _) = steps();
    std::thread::sleep(part);
    let (idle, kept) = steps();
    assert!(
        idle - before <= 20_000,
        "{} steps idle: {kept:#?}",
        idle - before
    );

    let mut transcript = std::fs::OpenOptions::new()
        .append(true)
        .open(test.home.join(".claude/projects/-p/s1.jsonl"))
        .unwrap();
    let made = test.daemon.writer().commits_made();
    let start = Instant::now();
    for n in 0..30u32 {
        let line = polylogue_testkit::claude_assistant(&format!("a{n}"), "s1", "another line");
        transcript.write_all(line.as_bytes()).unwrap();
        std::thread::sleep((part / 30 * (n + 1)).saturating_sub(start.elapsed()));
    }
    let (busy, kept) = steps();
    let commits = test.daemon.writer().commits_made() - made;
    assert!(commits >= 5, "only {commits} commits were followed");
    assert!(
        busy - idle <= 10_000_000 / 20,
        "{} steps for {commits} commits: {kept:#?}",
        busy - idle
    );
}
