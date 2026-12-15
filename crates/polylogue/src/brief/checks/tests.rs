use super::*;

fn history(rows: &[(&str, &str, &str, i64)]) -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    let conn = Connection::open(dir.path().join("runs.db")).unwrap();
    conn.execute_batch(
        "CREATE TABLE runs (id INTEGER PRIMARY KEY AUTOINCREMENT, project TEXT NOT NULL,
         checkout TEXT NOT NULL, command TEXT NOT NULL, args TEXT NOT NULL, started_ms INTEGER NOT NULL,
         status TEXT NOT NULL, failure TEXT)",
    )
    .unwrap();
    for (checkout, args, status, at) in rows {
        conn.execute(
            "INSERT INTO runs(project,checkout,command,args,started_ms,status,failure)
             VALUES('p',?1,'test',?2,?3,?4,CASE ?4 WHEN 'failed' THEN 'exit 100' END)",
            params![checkout, args, at, status],
        )
        .unwrap();
    }
    dir
}

#[test]
fn a_check_fails_here_until_a_later_pass() {
    let dir = history(&[
        ("/w/a", "[\"x\"]", "failed", 1),
        ("/w/a", "[\"x\"]", "passed", 2),
        ("/w/a", "[\"x\"]", "failed", 3),
        ("/w/a", "[\"x\"]", "failed", 4),
        ("/w/a", "[\"y\"]", "failed", 5),
        ("/w/a", "[\"y\"]", "passed", 6),
        ("/w/b", "[\"x\"]", "failed", 7),
        ("/elsewhere", "[\"x\"]", "failed", 8),
        ("/w/a", "[\"z\"]", "running", 9),
    ]);
    let found = failing(&dir.path().join("runs.db"), &["/w/a".into(), "/w/b".into()]).unwrap();
    let summary: Vec<_> = found
        .iter()
        .map(|c| {
            (
                c.checkout.as_str(),
                c.args.as_str(),
                c.failures,
                c.latest_at_ms,
            )
        })
        .collect();
    assert_eq!(
        summary,
        [("/w/b", "[\"x\"]", 1, 7), ("/w/a", "[\"x\"]", 2, 4)]
    );
    assert_eq!(found[1].failure.as_deref(), Some("exit 100"));
    // No history file: nothing has failed, and nothing is created.
    let none = dir.path().join("absent.db");
    assert!(failing(&none, &["/w/a".into()]).unwrap().is_empty());
    assert!(!none.exists());
}
