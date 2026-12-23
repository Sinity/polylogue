//! What a live append costs in the index: rows written grow with what was
//! appended, never with how long the session already is.
use super::{Change, Route};
use crate::fixture::writer::{WriterArchive, call, event, link, message, prose};
use polylogue_model::{Block, LinkKind, Message, MessageId, Role};

/// Counts every row inserted, updated or deleted in index.db's regular
/// tables from here on, through triggers on each table. The key tables of
/// [`crate::row_keys`] are left out: they are merged in rounds between
/// batches, a cost per entry over the index's life that lands on whichever
/// append a round step follows, whatever the session's length.
fn count_index_writes(w: &WriterArchive) {
    let conn = rusqlite::Connection::open(w.archive.index_db()).unwrap();
    conn.execute_batch(
        "CREATE TABLE test_index_writes (t TEXT PRIMARY KEY, n INTEGER NOT NULL) WITHOUT ROWID;",
    )
    .unwrap();
    let tables: Vec<String> = conn
        .prepare(
            "SELECT name FROM sqlite_schema WHERE type='table' AND sql NOT LIKE 'CREATE VIRTUAL%'
             AND name NOT LIKE 'sqlite_%' AND name <> 'test_index_writes'
             AND name NOT IN ('text_key', 'content_group_key', 'event_key', 'event_parse_key', 'row_key_state')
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
                 BEGIN INSERT INTO test_index_writes VALUES ('{table}', 1)
                   ON CONFLICT DO UPDATE SET n = n + 1; END;"
            ))
            .unwrap();
        }
    }
}

fn index_writes(w: &WriterArchive) -> i64 {
    rusqlite::Connection::open(w.archive.index_db())
        .unwrap()
        .query_row(
            "SELECT coalesce(sum(n), 0) FROM test_index_writes",
            [],
            |r| r.get(0),
        )
        .unwrap()
}

/// The rows written so far, by table.
fn index_writes_by_table(w: &WriterArchive) -> std::collections::BTreeMap<String, i64> {
    let conn = rusqlite::Connection::open(w.archive.index_db()).unwrap();
    let mut statement = conn.prepare("SELECT t, n FROM test_index_writes").unwrap();
    statement
        .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))
        .unwrap()
        .collect::<Result<_, _>>()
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

/// The shapes a live session takes in the archive. Each turn's messages
/// name the previous message as their parent, as an agent's log does.
#[derive(Debug, Clone, Copy)]
enum Shape {
    /// A prompt and a prose answer.
    Prose,
    /// A prompt, a shell call, its result and an answer.
    Tools,
    /// A prose turn followed by an event naming its last message.
    Events,
    /// A resumed session: it starts with copies of its predecessor's
    /// messages, and the append goes to the resumed session.
    Resumed,
    /// The appended session has spawned a child session it links to.
    Spawned,
}

const SESSION: &str = "claude-code:s";

/// One turn `n` of session `session` (a short name) at `at`, its messages
/// chained after `previous`.
fn turn(
    shape: Shape,
    session: &str,
    n: u32,
    at: i64,
    previous: &mut Option<String>,
) -> Vec<Message> {
    let text = |id: &str, role: Role, at: i64, text: &str| {
        message(
            id,
            session,
            role,
            at,
            vec![Block::Text { text: text.into() }],
        )
    };
    let mut messages = vec![text(&format!("p{n}"), Role::User, at, "a question")];
    if matches!(shape, Shape::Tools) {
        messages.extend(call(
            session,
            n,
            at + 1,
            "Bash",
            Some("ls"),
            serde_json::Value::Null,
            Ok("out"),
        ));
    }
    messages.push(text(&format!("a{n}"), Role::Assistant, at + 2, "an answer"));
    for message in &mut messages {
        message.parent = previous.as_deref().map(|id| MessageId::parse(id).unwrap());
        *previous = Some(message.id.to_string());
    }
    messages
}

/// The writer's SQLite steps, the rows summaries folded and the index rows
/// written for one appended turn of `shape` to a session already `length`
/// turns long, once its summaries are current.
fn append_work(shape: Shape, length: u32) -> (u64, u64, i64) {
    crate::activity::enable_writer_profile();
    let mut w = WriterArchive::new();
    let mut previous = None;
    let mut history = Vec::new();
    for n in 0..length {
        history.extend(turn(
            shape,
            "s",
            n,
            1_000 + i64::from(n) * 20,
            &mut previous,
        ));
    }
    let appended = match shape {
        Shape::Resumed => {
            // The predecessor, then its successor holding copies of every
            // message before its own first turn.
            w.write("s", history.clone());
            let mut resumed = history;
            resumed.extend(turn(shape, "r", 0, 500_000, &mut previous));
            w.write("r", resumed);
            "r"
        }
        Shape::Spawned => {
            w.write("s", history);
            w.links = vec![link(LinkKind::Spawn, SESSION, "claude-code:k")];
            let mut child_previous = None;
            w.write(
                "k",
                turn(Shape::Prose, "k", 0, 400_000, &mut child_previous),
            );
            "s"
        }
        Shape::Events => {
            for message in &history {
                if message.role == Role::Assistant {
                    let id = message.id.to_string();
                    let at = message.at.map_or(0, |t| t.unix_ms());
                    w.events.push(event(SESSION, "active_leaf", at, Some(&id)));
                }
            }
            w.write("s", history);
            "s"
        }
        Shape::Prose | Shape::Tools => {
            w.write("s", history);
            "s"
        }
    };
    w.writer.summarize().unwrap();
    count_index_writes(&w);
    let rows_before = index_writes(&w);
    let before = crate::writer::record();
    let messages = turn(shape, appended, length + 1, 900_000, &mut previous);
    if matches!(shape, Shape::Events) {
        let last = messages.last().unwrap().id.to_string();
        w.events
            .push(event(SESSION, "active_leaf", 900_002, Some(&last)));
    }
    w.write(appended, messages);
    w.writer.summarize().unwrap();
    let after = crate::writer::record();
    eprintln!(
        "{shape:?} at {length} turns, rows by table: {:?}",
        index_writes_by_table(&w)
    );
    (
        after.vm_steps - before.vm_steps,
        after.fold_rows - before.fold_rows,
        index_writes(&w) - rows_before,
    )
}

/// An append to a session of any shape costs about the same whether the
/// session is 5 or 400 turns long: VM steps, rows folded and rows written
/// within a quarter, the allowance for deeper B-trees.
#[test]
fn an_append_costs_the_same_at_5_and_400_turns_in_every_session_shape() {
    let mut failures = Vec::new();
    for shape in [
        Shape::Prose,
        Shape::Tools,
        Shape::Events,
        Shape::Resumed,
        Shape::Spawned,
    ] {
        let short = append_work(shape, 5);
        let long = append_work(shape, 400);
        eprintln!("{shape:?}: (steps, folded, written) {short:?} at 5 turns, {long:?} at 400");
        let within = |short: f64, long: f64| long <= (short.max(1.0) * 1.25).ceil();
        if !(within(short.0 as f64, long.0 as f64)
            && within(short.1 as f64, long.1 as f64)
            && within(short.2 as f64, long.2 as f64))
        {
            failures.push(format!("{shape:?}: {short:?} at 5 turns, {long:?} at 400"));
        }
    }
    assert!(
        failures.is_empty(),
        "append cost grows with the session:\n{}",
        failures.join("\n")
    );
}

/// The writer's record of one appended prompt to a session already
/// `length` prompts long, with summaries current: the bucket it counted
/// and what that bucket gained.
fn recorded_append(length: u32) -> crate::writer::AppendBucket {
    let mut w = WriterArchive::new();
    let mut messages = Vec::new();
    for n in 0..length {
        messages.extend(prose("s", n, 1_000 + i64::from(n) * 20, "a question"));
    }
    w.write("s", messages);
    w.writer.summarize().unwrap();
    let before = crate::writer::append_cost();
    w.write("s", prose("s", length, 900_000, "one more question"));
    let after = crate::writer::append_cost();
    assert_eq!(after.several_sessions, before.several_sessions);
    let gained: Vec<_> = after
        .buckets
        .into_iter()
        .filter_map(|bucket| {
            let earlier = before
                .buckets
                .iter()
                .find(|b| b.session_messages == bucket.session_messages)
                .cloned()
                .unwrap_or_default();
            (bucket.batches > earlier.batches).then(|| {
                let minus = |now: &crate::writer::PerMessage, then: &crate::writer::PerMessage| {
                    crate::writer::PerMessage {
                        total: now.total - then.total,
                        median: None,
                        bins: Vec::new(),
                    }
                };
                crate::writer::AppendBucket {
                    batches: bucket.batches - earlier.batches,
                    messages: bucket.messages - earlier.messages,
                    vm_steps: minus(&bucket.vm_steps, &earlier.vm_steps),
                    pages_read: minus(&bucket.pages_read, &earlier.pages_read),
                    rows_written: minus(&bucket.rows_written, &earlier.rows_written),
                    session_messages: bucket.session_messages,
                }
            })
        })
        .collect();
    assert_eq!(gained.len(), 1, "one bucket counts the append: {gained:?}");
    gained.into_iter().next().unwrap()
}

/// Status's append cost puts an append in the bucket of the session's
/// length before it, with the one message appended, and shows the same
/// flat cost the index counts above establish.
#[test]
fn the_append_cost_record_buckets_an_append_by_the_sessions_length() {
    let short = recorded_append(5);
    let long = recorded_append(400);
    assert_eq!(
        (
            short.session_messages.as_str(),
            short.batches,
            short.messages
        ),
        ("1-10", 1, 1)
    );
    assert_eq!(
        (long.session_messages.as_str(), long.batches, long.messages),
        ("100-1k", 1, 1)
    );
    assert!(short.vm_steps.total > 0 && short.pages_read.total > 0);
    assert_eq!(long.rows_written.total, short.rows_written.total);
    assert!(
        long.vm_steps.total <= short.vm_steps.total * 2,
        "steps for one append: {} at 5 prompts, {} at 400",
        short.vm_steps.total,
        long.vm_steps.total
    );
}

/// The writer's SQLite steps, the rows summaries folded and the index rows
/// written when a small file is saved back to its earlier contents. Each of
/// its two contents states an event of session `s` and that `s` spawned
/// `k`, both sessions `length` prompts long.
fn work_for_a_file_saved_back(length: u32) -> (u64, u64, i64) {
    crate::activity::enable_writer_profile();
    let mut w = WriterArchive::new();
    for session in ["s", "k"] {
        let mut messages = Vec::new();
        for n in 0..length {
            messages.extend(prose(session, n, 1_000 + i64::from(n) * 20, "a question"));
        }
        w.write(session, messages);
    }
    let contents = |kind: &str| {
        let mut stated = super::batch("meta", Route::Live, 0, vec![], &[]);
        let output = &mut stated.parse[0].output;
        output.push_event(event(SESSION, kind, 1_000, None));
        output
            .links
            .push(link(LinkKind::Spawn, SESSION, "claude-code:k"));
        stated
    };
    w.store_reading(contents("first"), Some(&[b'a'; 100]))
        .unwrap();
    let mut second = contents("second");
    second.change = Change::Rewritten;
    w.store_reading(second, Some(&[b'b'; 100])).unwrap();
    assert!(w.writer.flush().unwrap().errors.is_empty());
    w.writer.summarize().unwrap();
    count_index_writes(&w);
    let rows_before = index_writes(&w);
    let steps_before = crate::activity::writer_profile().vm_steps;
    let before = crate::writer::record();
    let mut back = super::batch("meta", Route::Live, 0, vec![], &[]);
    back.change = Change::Rewritten;
    back.parse.clear();
    let stored = w.store_reading(back, Some(&[b'a'; 100])).unwrap();
    assert_eq!(stored.chain, 1);
    assert!(w.writer.flush().unwrap().errors.is_empty());
    w.writer.summarize().unwrap();
    let after = crate::writer::record();
    eprintln!(
        "saved back at {length} prompts, rows by table: {:?}",
        index_writes_by_table(&w)
    );
    (
        // The record counts batches; this follows the archive alone.
        crate::activity::writer_profile().vm_steps - steps_before,
        after.fold_rows - before.fold_rows,
        index_writes(&w) - rows_before,
    )
}

/// A tool that saves a small file about a session back and forth costs
/// what the file states each time, not the sessions it names.
#[test]
fn a_file_saved_back_costs_the_same_at_5_and_400_prompts() {
    let short = work_for_a_file_saved_back(5);
    let long = work_for_a_file_saved_back(400);
    eprintln!("(steps, folded, written): {short:?} at 5 prompts, {long:?} at 400");
    assert!(
        short.0 > 0 && long.0 <= short.0 * 5 / 4 && long.1 <= short.1 && long.2 <= short.2,
        "(steps, folded, written): {short:?} at 5 prompts, {long:?} at 400"
    );
}
