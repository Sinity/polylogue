//! Session rows may trail the statements they are composed from
//! (docs/architecture.md, composition): a transaction that commits
//! statements with their composition pending leaves every composed row
//! naming a statement present and every content it names stored, reads of
//! its sessions report them pending, and a later composition gives the rows
//! of composing each transaction in turn.
use super::*;

const EXPORT_RECORD: [u8; 100] = [b'e'; 100];

fn export_batch(message: Message) -> Batch {
    batch(
        &polylogue_model::BlobHash::of(&EXPORT_RECORD).to_string(),
        Route::Export,
        0,
        vec![row(3, message)],
        &["s"],
    )
}

/// Withdraws everything input `a`'s chain stated.
fn withdraw_a(w: &TestArchive) {
    let mut parse = Replacement::new().unwrap();
    parse
        .push(ParsePart::new(
            Output::default(),
            RecordCounts::default(),
            0..200,
            true,
        ))
        .unwrap();
    w.writer
        .replace_chain(
            InputKey {
                id: "a".into(),
                format: "claude-code".into(),
                route: Route::Live,
            },
            1,
            200,
            parse,
        )
        .unwrap();
}

fn flushed(w: &TestArchive) {
    let report = w.writer.flush().unwrap();
    assert!(report.errors.is_empty(), "{:?}", report.errors);
}

/// Every composed row names a statement present, and every content group a
/// block names is stored.
fn assert_rows_name_stored_statements(w: &TestArchive) {
    let pool = ReadPool::open(&w.archive).unwrap();
    let reader = pool.reader().unwrap();
    assert_eq!(
        reader
            .query(
                "SELECT \"table\", rowid, parent FROM pragma_foreign_key_check",
                &[]
            )
            .unwrap(),
        Vec::<Json>::new()
    );
    assert_eq!(
        reader
            .query(
                "SELECT b.pk FROM block b
                 WHERE NOT EXISTS(SELECT 1 FROM content_group g WHERE g.id=b.content_group)",
                &[]
            )
            .unwrap(),
        Vec::<Json>::new()
    );
}

fn is_composing<T: std::fmt::Debug>(result: Result<T>, session: &str) {
    match result {
        Err(StoreError::Composing(id)) => assert_eq!(id, sid(session).to_string()),
        other => panic!("{session} reads as {other:?}, not pending"),
    }
}

/// A message stated by a live file and an export, a session stated by the
/// live file alone, the live file restating its message longer, then the
/// live file's chain withdrawn: with `deferred`, the last two transactions
/// leave their composition pending.
fn stored(deferred: bool) -> TestArchive {
    let w = test_archive();
    let shown = text_message("m", "s", Role::Assistant, "shown", None);
    let exported = text_message("m", "s", Role::Assistant, "exported", Some("end_turn"));
    w.store_reading(
        batch("a", Route::Live, 0, vec![row(0, shown)], &["s"]),
        Some(&SOURCE_RECORD),
    )
    .unwrap();
    w.store_reading(export_batch(exported), Some(&EXPORT_RECORD))
        .unwrap();
    flushed(&w);
    w.writer.summarize().unwrap();

    w.writer.defer_composition_for_test(deferred);
    // The same record sent longer restates the message in place, in
    // another content group, beside a session only it states.
    let longer = text_message("m", "s", Role::Assistant, "shown longer", None);
    let other = text_message("n", "t", Role::User, "only here", None);
    w.store_reading(
        batch(
            "a",
            Route::Live,
            100,
            vec![row(0, longer), row(50, other)],
            &["s", "t"],
        ),
        Some(&SOURCE_RECORD),
    )
    .unwrap();
    flushed(&w);
    assert_rows_name_stored_statements(&w);
    if deferred {
        let pool = ReadPool::open(&w.archive).unwrap();
        let reader = pool.reader().unwrap();
        is_composing(reader.item_index(&sid("s")), "s");
        is_composing(reader.item_state(&sid("t")), "t");
        is_composing(reader.messages(&sid("s"), false), "s");
        is_composing(reader.session(&sid("s")), "s");
        is_composing(reader.session_header(&sid("s")), "s");
        is_composing(reader.display_title(&sid("t")), "t");
        is_composing(reader.child_links(&sid("s")), "s");
        is_composing(reader.parent_links(&sid("t")), "t");
        is_composing(reader.own_message_count(&sid("s")), "s");
        // A reply over many sessions says which are being composed.
        let missing = reader.missing(&[]).unwrap();
        assert!(
            missing.iter().any(
                |m| m.kind == polylogue_model::missing::MissingKind::Composition
                    && m.count.is_some_and(|n| n >= 2)
            ),
            "{missing:?}"
        );
    }
    // The live file's statements, which belong to the shown message, are
    // withdrawn.
    withdraw_a(&w);
    flushed(&w);
    w.writer.summarize().unwrap();
    assert_rows_name_stored_statements(&w);
    w.writer.defer_composition_for_test(false);
    if deferred {
        let pool = ReadPool::open(&w.archive).unwrap();
        is_composing(pool.reader().unwrap().messages(&sid("s"), false), "s");
        drop(pool);
        // The next open composes what was left pending.
        let w = w.reopen_after(|_| {});
        w.writer.wait_for_composition().unwrap();
        super::recompute::settled(&w);
        assert_rows_name_stored_statements(&w);
        return w;
    }
    super::recompute::settled(&w);
    w
}

#[test]
fn a_pending_session_reads_as_pending_and_a_later_composition_gives_the_rows_composed_at_once() {
    let at_once = stored(false);
    let deferred = stored(true);
    assert_eq!(texts(&deferred, "s"), ["exported"]);
    let found = super::arrival_orders::differences(&at_once, &deferred);
    assert!(found.is_empty(), "{found}");
}

/// A transaction composed at once composes only the marked components it
/// reaches; an unrelated one stays pending for the composition thread.
#[test]
fn marks_an_unrelated_transaction_does_not_reach_wait_for_the_composition_thread() {
    let w = test_archive();
    w.writer.defer_composition_for_test(true);
    w.store_reading(
        batch(
            "a",
            Route::Live,
            0,
            vec![row(0, text_message("m", "s", Role::User, "first", None))],
            &["s"],
        ),
        Some(&SOURCE_RECORD),
    )
    .unwrap();
    flushed(&w);
    w.writer.defer_composition_for_test(false);
    w.store_reading(
        batch(
            "b",
            Route::Live,
            0,
            vec![row(0, text_message("o", "u", Role::User, "second", None))],
            &["u"],
        ),
        Some(&SOURCE_RECORD),
    )
    .unwrap();
    flushed(&w);
    assert_eq!(texts(&w, "u"), ["second"]);
    is_composing(
        ReadPool::open(&w.archive)
            .unwrap()
            .reader()
            .unwrap()
            .messages(&sid("s"), false),
        "s",
    );
    w.writer.wait_for_composition().unwrap();
    assert_eq!(texts(&w, "s"), ["first"]);
}

/// The marks pending now: (session, from_counter, marked_at).
fn marks(w: &TestArchive) -> Vec<Json> {
    ReadPool::open(&w.archive)
        .unwrap()
        .reader()
        .unwrap()
        .query(
            "SELECT session_id,from_counter,marked_at FROM compose_pending ORDER BY session_id",
            &[],
        )
        .unwrap()
}

/// A malformed result with current marks reaches the commit. Its missing
/// source must roll back the whole component, including the cleared mark.
#[test]
fn composition_rolls_back_a_route_to_a_missing_statement() {
    use crate::writer::session_rows::component::{ComposeInput, compose_component};
    let w = test_archive();
    w.writer.defer_composition_for_test(true);
    let message = text_message("m", "s", Role::Assistant, "shown", None);
    w.store_reading(
        batch("a", Route::Live, 0, vec![row(0, message)], &["s"]),
        Some(&SOURCE_RECORD),
    )
    .unwrap();
    flushed(&w);
    let pending = marks(&w);
    let mut rows = {
        let read = w.archive.open_index_read().unwrap();
        let snapshot = read.unchecked_transaction().unwrap();
        let inputs = ComposeInput::marked(&snapshot).unwrap();
        compose_component(&inputs[0]).unwrap()
    };
    let id = rows.messages.keys().next().unwrap().clone();
    let mut message = rows.messages.get(&id).unwrap();
    message.routes.push(("text".into(), -1));
    rows.messages
        .insert(&w.archive.open_index_read().unwrap(), id, message)
        .unwrap();
    let error = w
        .writer
        .sender()
        .index
        .ask(|reply| IndexWriterMessage::ComposeWrite(Box::new(rows), reply))
        .unwrap_err();
    assert!(error.to_string().contains("FOREIGN KEY"), "{error}");
    assert_eq!(marks(&w), pending);
    assert_rows_name_stored_statements(&w);
    w.writer.wait_for_composition().unwrap();
    assert!(marks(&w).is_empty());
    assert_eq!(texts(&w, "s"), ["shown"]);
}

/// A composition read at a snapshot before a later transaction withdrew the
/// statements it selected is discarded when applied: its marks stay, no
/// row names a withdrawn statement, and the next composition gives the
/// rows of composing at once.
#[test]
fn a_composition_read_before_a_withdrawal_is_discarded_and_its_marks_stay() {
    use crate::writer::session_rows::component::{ComposeInput, apply, compose_component};
    let w = test_archive();
    let shown = text_message("m", "s", Role::Assistant, "shown", None);
    let exported = text_message("m", "s", Role::Assistant, "exported", Some("end_turn"));
    w.store_reading(
        batch("a", Route::Live, 0, vec![row(0, shown)], &["s"]),
        Some(&SOURCE_RECORD),
    )
    .unwrap();
    w.store_reading(export_batch(exported), Some(&EXPORT_RECORD))
        .unwrap();
    flushed(&w);
    w.writer.defer_composition_for_test(true);
    let longer = text_message("m", "s", Role::Assistant, "shown longer", None);
    w.store_reading(
        batch("a", Route::Live, 100, vec![row(0, longer)], &["s"]),
        Some(&SOURCE_RECORD),
    )
    .unwrap();
    flushed(&w);
    let index_db = w.archive.index_db();
    let composed = {
        let read = crate::archive::open_read(&index_db).unwrap();
        let snapshot = read.unchecked_transaction().unwrap();
        let inputs = ComposeInput::marked(&snapshot).unwrap();
        assert!(!inputs.is_empty());
        inputs
            .iter()
            .map(|input| compose_component(input).unwrap())
            .collect::<Vec<_>>()
    };
    // The statements the composition selected leave after its snapshot.
    withdraw_a(&w);
    flushed(&w);
    let pending = marks(&w);
    {
        let mut conn = rusqlite::Connection::open(&index_db).unwrap();
        crate::sql_functions::register_index(&conn).unwrap();
        conn.busy_timeout(std::time::Duration::from_secs(10))
            .unwrap();
        let tx = conn.transaction().unwrap();
        let changes = crate::change_summary::ChangeSummary::default();
        let context = crate::writer::session_rows::Context {
            tx: &tx,
            counter: crate::archive::bump_counter(&tx).unwrap(),
            changes: &changes,
        };
        for rows in composed {
            assert!(
                !apply(&context, rows).unwrap(),
                "a stale composition applied"
            );
        }
        tx.commit().unwrap();
    }
    assert_eq!(marks(&w), pending);
    assert_rows_name_stored_statements(&w);
    w.writer.defer_composition_for_test(false);
    let w = w.reopen_after(|_| {});
    w.writer.wait_for_composition().unwrap();
    super::recompute::settled(&w);
    assert!(marks(&w).is_empty());
    assert_eq!(texts(&w, "s"), ["exported"]);
    assert_rows_name_stored_statements(&w);
}

/// A writer lent parse workers commits every batch with its composition
/// pending; the composition thread composes the components on those
/// workers, the writer applies them, and the rows are the rows of composing
/// each transaction at once.
#[test]
fn a_writer_lent_workers_composes_on_them_and_gives_the_rows_composed_at_once() {
    let at_once = stored(false);
    let w = test_archive();
    let lent = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let counted = Arc::clone(&lent);
    w.writer.lend_summary_workers(2, move |job| {
        counted.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        std::thread::spawn(job);
        true
    });
    // Every batch here is waited for; commit it as catch-up would.
    w.writer.defer_composition_for_test(true);
    let before = crate::writer::record();
    let shown = text_message("m", "s", Role::Assistant, "shown", None);
    let exported = text_message("m", "s", Role::Assistant, "exported", Some("end_turn"));
    w.store_reading(
        batch("a", Route::Live, 0, vec![row(0, shown)], &["s"]),
        Some(&SOURCE_RECORD),
    )
    .unwrap();
    w.store_reading(export_batch(exported), Some(&EXPORT_RECORD))
        .unwrap();
    flushed(&w);
    let longer = text_message("m", "s", Role::Assistant, "shown longer", None);
    let other = text_message("n", "t", Role::User, "only here", None);
    w.store_reading(
        batch(
            "a",
            Route::Live,
            100,
            vec![row(0, longer), row(50, other)],
            &["s", "t"],
        ),
        Some(&SOURCE_RECORD),
    )
    .unwrap();
    flushed(&w);
    assert_rows_name_stored_statements(&w);
    withdraw_a(&w);
    flushed(&w);
    w.writer.wait_for_composition().unwrap();
    assert!(marks(&w).is_empty());
    assert_rows_name_stored_statements(&w);
    let after = crate::writer::record();
    assert!(after.components_applied > before.components_applied);
    assert!(lent.load(std::sync::atomic::Ordering::Relaxed) > 0);
    super::recompute::settled(&w);
    assert_eq!(texts(&w, "s"), ["exported"]);
    let found = super::arrival_orders::differences(&at_once, &w);
    assert!(found.is_empty(), "{found}");
}

#[test]
fn a_call_pairs_across_pages_and_matches_the_stored_rows() {
    let w = test_archive();
    w.writer.defer_composition_for_test(true);
    let call = call_message("a", "c");
    let mut middle = text_message("b", "s", Role::Assistant, "middle", None);
    middle
        .attrs
        .insert("detail".into(), Json::String("x".repeat(2 << 20)));
    let mut answer = text_message("c", "s", Role::User, "", None);
    answer.blocks = vec![Block::ToolResult {
        reported_duration_ms: None,
        call_id: Some("c".into()),
        outcome: ToolOutcome::Error {
            reason: Some(ErrorReason::ExitCode(101)),
        },
        output: Some("test failed".into()),
        data: None,
        attachments: vec![],
    }];
    w.store_reading(
        batch(
            "a",
            Route::Live,
            0,
            vec![row(0, call), row(1, middle), row(2, answer)],
            &["s"],
        ),
        Some(&SOURCE_RECORD),
    )
    .unwrap();
    flushed(&w);
    w.writer.defer_composition_for_test(false);
    w.writer.wait_for_composition().unwrap();
    assert!(marks(&w).is_empty());
    let pool = ReadPool::open(&w.archive).unwrap();
    assert_eq!(
        pool.reader()
            .unwrap()
            .query("SELECT exit_code,result_message_id FROM tool_call", &[])
            .unwrap(),
        vec![serde_json::json!({"exit_code":101,"result_message_id":"claude-code:c"})]
    );
    let diff = super::arrival_orders::composed_apart_differences(&w, false, false);
    assert!(diff.is_empty(), "{diff}");
    assert_rows_name_stored_statements(&w);
}
