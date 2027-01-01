//! What a live append costs in the index: rows written grow with what was
//! appended, never with how long the session already is.
mod growth;

use super::{Change, Route};
use crate::fixture::writer::{WriterArchive, call, event, link, message, prose};
use polylogue_model::{Block, LinkKind, Message, MessageId, Role};

/// A new endpoint, without a parent edge, can unlock a foreign claim
/// but cannot settle a disagreement between two local statements.
#[test]
fn a_parentless_append_leaves_local_disagreements_alone() {
    use crate::fixture::writer::sid;
    use polylogue_model::{Session, SessionKind};

    let mut w = WriterArchive::new();
    w.write("s", prose("s", 0, 1000, "first account"));
    w.write_from(
        "other",
        Session::new(sid("s"), SessionKind::Main),
        prose("s", 0, 1000, "second account"),
    );
    let before = crate::writer::facts().messages;
    w.write("s", prose("s", 1, 2000, "one more"));
    assert_eq!(crate::writer::facts().messages - before, 1);
}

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

/// The writer's SQLite steps and the session rows summaries folded, so far.
fn work() -> (u64, u64) {
    (
        crate::activity::writer_profile().vm_steps,
        crate::summary::rows_summarized(),
    )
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
    let before = work();
    let initial = crate::activity::writer_profile()
        .statements
        .into_iter()
        .map(|row| ((row.sql, row.operation), row.vm_steps))
        .collect::<std::collections::HashMap<_, _>>();
    w.write("s", prose("s", length, 900_000, "one more question"));
    w.writer.summarize().unwrap();
    let after = work();
    let mut by: Vec<_> = crate::activity::writer_profile()
        .statements
        .into_iter()
        .map(|row| {
            let steps = row.vm_steps;
            let key = (row.sql, row.operation);
            let steps = steps - initial.get(&key).copied().unwrap_or_default();
            (key.0, steps)
        })
        .collect();
    by.sort_by_key(|(_, steps)| std::cmp::Reverse(*steps));
    for (sql, steps) in by.iter().take(8) {
        eprintln!(
            "length {length}: {steps} steps: {}",
            &sql[..sql.len().min(160)]
        );
    }
    (after.0 - before.0, after.1 - before.1)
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
    /// Tool calls interleaved with prose, leaf events and a spawned session.
    Mixed,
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
    if matches!(shape, Shape::Tools) || (matches!(shape, Shape::Mixed) && n % 3 != 1) {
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
fn append_work(shape: Shape, length: u32) -> (u64, u64, i64, [i64; 2]) {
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
        Shape::Spawned | Shape::Mixed => {
            if matches!(shape, Shape::Mixed) {
                // Both histories end two messages beyond the last
                // active leaf. Advancing it makes those two visible.
                for answer in history
                    .iter()
                    .rev()
                    .skip(2)
                    .step_by(7)
                    .collect::<Vec<_>>()
                    .into_iter()
                    .rev()
                {
                    w.events.push(event(
                        SESSION,
                        "active_leaf",
                        answer.at.unwrap().unix_ms(),
                        Some(&answer.id.to_string()),
                    ));
                }
            }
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
    let before = work();
    let messages = turn(shape, appended, length + 1, 900_000, &mut previous);
    if matches!(shape, Shape::Events | Shape::Mixed) {
        let last = messages.last().unwrap().id.to_string();
        w.events
            .push(event(SESSION, "active_leaf", 900_002, Some(&last)));
    }
    w.write(appended, messages);
    w.writer.summarize().unwrap();
    let after = work();
    let writes = index_writes_by_table(&w);
    eprintln!("{shape:?} at {length} turns, rows by table: {writes:?}");
    (
        after.0 - before.0,
        after.1 - before.1,
        index_writes(&w) - rows_before,
        ["block", "tool_call"].map(|table| writes.get(table).copied().unwrap_or_default()),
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
        Shape::Mixed,
    ] {
        let short = append_work(shape, 5);
        let long = append_work(shape, 400);
        if matches!(shape, Shape::Tools) {
            // Extra block or tool rewrites can hide in the total row allowance.
            assert!(short.3.iter().all(|&writes| writes > 0));
            assert_eq!(short.3, long.3);
        }
        eprintln!(
            "{shape:?}: (steps, folded, written, [blocks, calls]) {short:?} at 5 turns, {long:?} at 400"
        );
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
    let before = work();
    let mut back = super::batch("meta", Route::Live, 0, vec![], &[]);
    back.change = Change::Rewritten;
    back.parse.clear();
    let stored = w.store_reading(back, Some(&[b'a'; 100])).unwrap();
    assert_eq!(stored.chain, 1);
    assert!(w.writer.flush().unwrap().errors.is_empty());
    w.writer.summarize().unwrap();
    let after = work();
    eprintln!(
        "saved back at {length} prompts, rows by table: {:?}",
        index_writes_by_table(&w)
    );
    (
        after.0 - before.0,
        after.1 - before.1,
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

/// The statements the writer runs to append to a long session, by text and
/// operation, with their steps and whether their plan names `index`.
fn steps_with(
    index: &str,
    dropped: bool,
) -> std::collections::HashMap<(String, String), (u64, bool)> {
    let mut w = WriterArchive::new();
    let messages = |from: u32, to: u32| {
        (from..to)
            .flat_map(|n| prose("s", n, 1_000 + i64::from(n) * 20, "a question"))
            .collect::<Vec<_>>()
    };
    w.write("s", messages(0, 400));
    w.writer.summarize().unwrap();
    w.restart();
    if dropped {
        // Opening the index checks its schema, so the index goes after it.
        assert!(w.writer.flush().unwrap().errors.is_empty());
        let conn = rusqlite::Connection::open(w.archive.index_db()).unwrap();
        conn.execute_batch(&format!("DROP INDEX {index}")).unwrap();
    }
    for n in 400..404 {
        w.write("s", messages(n, n + 1));
    }
    w.writer.summarize().unwrap();
    assert!(w.writer.flush().unwrap().errors.is_empty());
    let profile = crate::activity::writer_profile();
    assert_eq!(
        profile
            .statements
            .iter()
            .map(|row| row.vm_steps)
            .sum::<u64>(),
        profile.vm_steps
    );
    assert!(
        profile
            .statements
            .iter()
            .filter_map(|row| row.call_site.as_deref())
            .any(|site| site.starts_with("polylogue_store::writer::")),
        "no statement names the function that ran it"
    );
    profile
        .statements
        .into_iter()
        .map(|row| {
            let plan = row.plan.unwrap_or_default();
            let named = plan.iter().any(|step| step.contains(index));
            ((row.sql, row.operation), (row.vm_steps, named))
        })
        .collect()
}

/// Without an index the writer needs, the statement whose steps rise most
/// between two profiles is one that had searched it.
#[test]
fn a_dropped_index_leads_the_difference_of_two_profiles() {
    const INDEX: &str = "message_parse_session";
    crate::activity::enable_writer_profile();
    let with = steps_with(INDEX, false);
    let without = steps_with(INDEX, true);
    let (statement, (before, after)) = without
        .iter()
        .map(|(key, (after, _))| (key, (with.get(key).map_or(0, |row| row.0), *after)))
        .max_by_key(|(_, (before, after))| after.saturating_sub(*before))
        .unwrap();
    assert!(
        after > 2 * before,
        "{statement:?}: {before} to {after} steps"
    );
    assert!(with[statement].1, "{statement:?} did not search {INDEX}");
}

/// Check a multi-page fresh append with older rows already visible. Count
/// statements by the indexes the planner uses, independently of SQL spelling.
#[test]
fn fresh_messages_probe_the_displayed_rows_in_pages() {
    crate::activity::enable_writer_profile();
    let mut w = WriterArchive::new();
    w.write("s", prose("s", 0, 1000, "earlier"));
    let counts = || {
        let profile = crate::activity::writer_profile();
        let mut probes = 0;
        let mut steps = 0;
        let mut statements = 0;
        for row in &profile.statements {
            statements += row.executions;
            if row.plan.iter().flatten().any(|line| {
                line.contains("INDEX message_id ") || line.contains("INDEX message_copy ")
            }) {
                probes += row.executions;
                steps += row.vm_steps;
            }
        }
        (probes, steps, statements, profile.vm_steps)
    };
    let before = counts();
    let messages = (1..=513)
        .flat_map(|n| prose("s", n, 1000 + i64::from(n), "one more"))
        .collect();
    w.write("s", messages);
    let after = counts();
    let work = (
        after.0 - before.0,
        after.1 - before.1,
        after.2 - before.2,
        after.3 - before.3,
    );
    assert_eq!(
        w.rows(
            "SELECT count(*) AS joined FROM message m JOIN message_parse p
                ON p.pk=m.statement_pk AND p.message_pk=m.pk AND p.message_id=m.id"
        )[0]["joined"],
        514
    );
    assert!(
        work.0 < 128,
        "(probes, probe steps, statements, steps) {work:?}"
    );
    eprintln!("(probes, probe steps, statements, steps) {work:?}");
}

/// A second input states some old messages among new ones, crossing
/// two page boundaries. Each old claim must join its own displayed row.
#[test]
fn repeated_messages_in_an_append_keep_both_statements() {
    use crate::fixture::writer::sid;
    use polylogue_model::{Session, SessionKind};

    let mut w = WriterArchive::new();
    let message = |n: u32| prose("s", n, 1000 + i64::from(n), "question");
    let repeated = [0, 127, 255, 256, 511, 512];
    w.write("s", repeated.into_iter().flat_map(message).collect());
    w.restart();
    w.write_from(
        "other",
        Session::new(sid("s"), SessionKind::Main),
        (0..=512).flat_map(message).collect(),
    );
    let rows = w.rows(
        "SELECT m.at,count(p.pk) AS claims FROM message m
         LEFT JOIN message_parse p ON p.message_pk=m.pk AND p.message_id=m.id
         GROUP BY m.pk ORDER BY m.at",
    );
    assert_eq!(rows.len(), 513);
    for (n, row) in (0..=512).zip(rows) {
        assert_eq!(row["at"], 1000 + n);
        assert_eq!(row["claims"], if repeated.contains(&n) { 2 } else { 1 });
    }
}

#[test]
fn advancing_the_leaf_classifies_siblings_and_can_switch_branches() {
    let mut w = WriterArchive::new();
    let mut previous = None;
    let mut append = |messages: Vec<Message>, at: i64, expected: &[i64]| {
        let leaf = messages.last().unwrap().id.to_string();
        w.events
            .push(event(SESSION, "active_leaf", at, Some(&leaf)));
        w.write("s", messages);
        let marks = w.rows("SELECT on_active_path FROM message ORDER BY session_order");
        assert_eq!(
            marks
                .iter()
                .map(|m| m["on_active_path"].as_i64().unwrap())
                .collect::<Vec<_>>(),
            expected
        );
    };
    append(
        turn(Shape::Events, "s", 0, 1000, &mut previous),
        1002,
        &[1, 1],
    );
    let mut branch = previous.clone();
    append(
        turn(Shape::Events, "s", 1, 2000, &mut previous),
        2002,
        &[1, 1, 1, 1],
    );
    // The chosen leaf extends the current path, but the same append
    // introduced another branch. Those messages must be marked off.
    let mut both = turn(Shape::Events, "s", 2, 3000, &mut branch);
    both.extend(turn(Shape::Events, "s", 3, 4000, &mut previous));
    append(both, 4002, &[1, 1, 1, 1, 0, 0, 1, 1]);
    append(
        turn(Shape::Events, "s", 4, 5000, &mut branch),
        5002,
        &[1, 1, 0, 0, 1, 1, 0, 0, 1, 1],
    );
}
