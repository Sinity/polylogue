//! Session rows may trail the statements they are composed from
//! (docs/architecture.md, composition): a transaction that commits
//! statements with their composition pending leaves every composed row
//! naming a statement present and every content it names stored, reads of
//! its sessions report them pending, and a later composition gives the rows
//! of composing each transaction in turn.
use super::*;
use crate::writer::session_rows::set_composition_deferred;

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

    set_composition_deferred(deferred);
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
    }
    // The live file's statements, which belong to the shown message, are
    // withdrawn.
    withdraw_a(&w);
    flushed(&w);
    w.writer.summarize().unwrap();
    assert_rows_name_stored_statements(&w);
    set_composition_deferred(false);
    if deferred {
        let pool = ReadPool::open(&w.archive).unwrap();
        is_composing(pool.reader().unwrap().messages(&sid("s"), false), "s");
        drop(pool);
        // The next open composes what was left pending.
        let w = w.reopen_after(|_| {});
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

#[test]
fn a_transaction_composed_at_once_composes_what_earlier_ones_left_pending() {
    let w = test_archive();
    set_composition_deferred(true);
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
    set_composition_deferred(false);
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
    assert_eq!(texts(&w, "s"), ["first"]);
    assert_eq!(texts(&w, "u"), ["second"]);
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
    set_composition_deferred(true);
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
    set_composition_deferred(false);
    let w = w.reopen_after(|_| {});
    super::recompute::settled(&w);
    assert!(marks(&w).is_empty());
    assert_eq!(texts(&w, "s"), ["exported"]);
    assert_rows_name_stored_statements(&w);
}
