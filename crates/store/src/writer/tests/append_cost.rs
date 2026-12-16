//! What a live append costs in the index: rows written grow with what was
//! appended, never with how long the session already is.
use crate::fixture::writer::{WriterArchive, prose};

/// Counts every row inserted, updated or deleted in index.db's regular
/// tables from here on, through triggers on each table.
fn count_index_writes(w: &WriterArchive) {
    let conn = rusqlite::Connection::open(w.archive.index_db()).unwrap();
    conn.execute_batch("CREATE TABLE test_index_writes (n INTEGER NOT NULL); INSERT INTO test_index_writes VALUES (0);")
        .unwrap();
    let tables: Vec<String> = conn
        .prepare(
            "SELECT name FROM sqlite_schema WHERE type='table' AND sql NOT LIKE 'CREATE VIRTUAL%'
             AND name NOT LIKE 'sqlite_%' AND name <> 'test_index_writes'
             AND name NOT IN (SELECT name FROM sqlite_schema s WHERE EXISTS
               (SELECT 1 FROM sqlite_schema v WHERE v.type='table' AND v.sql LIKE 'CREATE VIRTUAL%'
                AND s.name LIKE v.name || '_%'))",
        )
        .unwrap()
        .query_map([], |r| r.get(0))
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    for table in tables {
        for event in ["INSERT", "UPDATE", "DELETE"] {
            conn.execute_batch(&format!(
                "CREATE TRIGGER \"test_count_{table}_{event}\" AFTER {event} ON \"{table}\"
                 BEGIN UPDATE test_index_writes SET n = n + 1; END;"
            ))
            .unwrap();
        }
    }
}

fn index_writes(w: &WriterArchive) -> i64 {
    rusqlite::Connection::open(w.archive.index_db())
        .unwrap()
        .query_row("SELECT n FROM test_index_writes", [], |r| r.get(0))
        .unwrap()
}

/// Index rows one appended prompt writes to a session already `length`
/// prompts long.
fn rows_for_one_append(length: u32) -> i64 {
    let mut w = WriterArchive::new();
    let mut messages = Vec::new();
    for n in 0..length {
        messages.extend(prose("s", n, 1_000 + i64::from(n) * 20, "a question"));
    }
    w.write("s", messages);
    count_index_writes(&w);
    let before = index_writes(&w);
    w.write("s", prose("s", length, 900_000, "one more question"));
    index_writes(&w) - before
}

#[test]
fn index_rows_written_per_live_append() {
    let short = rows_for_one_append(5);
    let long = rows_for_one_append(400);
    assert!(short > 0);
    assert_eq!(
        long, short,
        "rows one append writes to a 5- and a 400-prompt session"
    );
}

/// The writer's SQLite steps and the session rows summaries fold for one
/// appended prompt to a session already `length` prompts long, once its
/// summaries are current.
fn work_for_one_append(length: u32) -> (u64, u64) {
    crate::activity::enable_writer_profile();
    let mut w = WriterArchive::new();
    let mut messages = Vec::new();
    for n in 0..length {
        messages.extend(prose("s", n, 1_000 + i64::from(n) * 20, "a question"));
    }
    w.write("s", messages);
    w.writer.summarize().unwrap();
    let before = crate::writer::record();
    let initial = crate::activity::writer_profile()
        .statements
        .into_iter()
        .map(|row| (row.sql, row.vm_steps))
        .collect::<std::collections::HashMap<_, _>>();
    w.write("s", prose("s", length, 900_000, "one more question"));
    w.writer.summarize().unwrap();
    let after = crate::writer::record();
    let mut by: Vec<_> = crate::activity::writer_profile()
        .statements
        .into_iter()
        .map(|row| {
            let steps = row.vm_steps - initial.get(&row.sql).copied().unwrap_or_default();
            (row.sql, steps)
        })
        .collect();
    by.sort_by_key(|(_, steps)| std::cmp::Reverse(*steps));
    for (sql, steps) in by.iter().take(8) {
        eprintln!(
            "length {length}: {steps} steps: {}",
            &sql[..sql.len().min(160)]
        );
    }
    (
        after.vm_steps - before.vm_steps,
        after.fold_rows - before.fold_rows,
    )
}

/// A long live session is appended to many times an hour: summarizing
/// one append folds what changed, not the session again.
#[test]
fn summarizing_an_append_folds_the_tail_not_the_session() {
    let (_, short_folded) = work_for_one_append(5);
    let (_, long_folded) = work_for_one_append(400);
    assert!(
        long_folded <= short_folded.max(1) * 2,
        "rows folded for one append: {short_folded} at 5 prompts, {long_folded} at 400"
    );
}

/// Composing one append reads what changed, not the session again.
#[test]
fn composing_an_append_reads_the_tail_not_the_session() {
    let (short_steps, _) = work_for_one_append(5);
    let (long_steps, _) = work_for_one_append(400);
    // An 80 times longer session; B-tree depth may add a few steps.
    assert!(
        long_steps <= short_steps * 2,
        "writer steps for one append: {short_steps} at 5 prompts, {long_steps} at 400"
    );
}
