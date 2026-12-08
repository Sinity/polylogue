//! Composition from marks (docs/architecture.md, composition): a change
//! that is not a plain append marks its session, whose rows stay its last
//! composition until the writer composes it whole once it goes quiet.
use super::*;
use polylogue_model::missing::MissingKind;

fn said(id: &str, text: &str, at: i64) -> Message {
    said_in("s", id, text, at)
}

fn said_in(session: &str, id: &str, text: &str, at: i64) -> Message {
    let mut message = text_message(id, session, Role::User, text, Some("end_turn"));
    message.at = Timestamp::from_unix_ms(at);
    message
}

/// The first reading of `input`, stating `messages` of `session`.
fn stating(input: &str, route: Route, session: &str, messages: Vec<Message>) -> Batch {
    let rows = messages
        .into_iter()
        .enumerate()
        .map(|(n, message)| row(10 * n as u64, message))
        .collect();
    batch(input, route, 0, rows, &[session])
}

/// Stores `batch` as capture does while other work keeps the parse pool
/// busy: its batch commits and nothing says that nothing more is coming.
fn stored_busy(w: &TestArchive, mut batch: Batch) {
    let (blob, files) = w.archive.prepare_blob(&SOURCE_RECORD).unwrap();
    batch.new_blob = Some(blob);
    let stored = w
        .writer
        .store_group(vec![crate::staging::PreparedBatch {
            batch,
            files: files.into_iter().collect(),
        }])
        .unwrap();
    assert!(stored.iter().all(Result::is_ok), "{stored:?}");
}

fn marked(w: &TestArchive) -> Vec<String> {
    let pool = ReadPool::open(&w.archive).unwrap();
    pool.reader()
        .unwrap()
        .query(
            "SELECT session_id FROM session_composition_due ORDER BY 1",
            &[],
        )
        .unwrap()
        .into_iter()
        .map(|row| row["session_id"].as_str().unwrap().to_owned())
        .collect()
}

fn texts(w: &TestArchive) -> Vec<String> {
    let pool = ReadPool::open(&w.archive).unwrap();
    pool.reader()
        .unwrap()
        .messages(&sid("s"), false)
        .unwrap()
        .iter()
        .map(|message| message.text())
        .collect()
}

/// Whether a reply now says that sessions are not put together yet.
fn says_sessions_wait(w: &TestArchive) -> bool {
    let pool = ReadPool::open(&w.archive).unwrap();
    pool.reader()
        .unwrap()
        .missing_during_catch_up(&[])
        .unwrap()
        .iter()
        .any(|item| item.kind == MissingKind::SessionsToCompose)
}

fn live(start: u64, messages: Vec<Message>) -> Batch {
    let rows = messages
        .into_iter()
        .enumerate()
        .map(|(n, message)| row(start + 10 * n as u64, message))
        .collect();
    batch("live", Route::Live, start, rows, &["s"])
}

/// A page capture that restates the conversation from its start in each
/// record.
fn capture(start: u64, messages: Vec<Message>) -> Batch {
    let rows = messages
        .into_iter()
        .map(|message| row(start, message))
        .collect();
    let mut read = batch("capture", Route::Capture, start, rows, &["s"]);
    read.parse[0].repeats_whole_conversations = true;
    read
}

/// The same inputs stored with nothing else going on: one build.
fn built_once(batches: Vec<Batch>) -> TestArchive {
    let w = test_archive();
    for read in batches {
        w.store_reading(read, Some(&SOURCE_RECORD)).unwrap();
    }
    super::recompute::settled(&w);
    w
}

/// Another chain marks the session once; the live file then appends in
/// every batch while the pool stays busy. The appends wait beside the
/// marked session without naming it, so the end of the next batch composes
/// it: it shows the appends, and the rows equal one build.
#[test]
fn a_session_marked_once_is_composed_at_the_next_batch_and_shows_the_appends() {
    let first = live(
        0,
        vec![
            said("t0", "as the tool wrote it", 1_000),
            said("t1", "second", 2_000),
        ],
    );
    let page = capture(0, vec![said("t0", "as the page showed it", 1_000)]);
    let append = live(100, vec![said("t2", "third", 3_000)]);
    let w = test_archive();
    stored_busy(&w, first.clone());
    let composed_before = texts(&w);
    assert_eq!(composed_before, ["as the tool wrote it", "second"]);
    stored_busy(&w, page.clone());
    // The capture states a message the live file states: the session is
    // marked and shows what was composed before, and replies say so.
    assert_eq!(marked(&w), ["claude-code:s"]);
    assert_eq!(texts(&w), composed_before);
    assert!(says_sessions_wait(&w));
    stored_busy(&w, append.clone());
    assert_eq!(
        marked(&w),
        Vec::<String>::new(),
        "the append did not hold it back"
    );
    assert!(!says_sessions_wait(&w));
    assert_eq!(texts(&w).last().map(String::as_str), Some("third"));
    super::recompute::settled(&w);
    let found = super::arrival_orders::differences(&built_once(vec![first, page, append]), &w);
    assert!(found.is_empty(), "{found}");
}

/// A capture that restates the conversation in every batch keeps naming
/// the session, which stays marked, showing its last composition, until a
/// batch comes without it.
#[test]
fn a_session_restated_in_every_batch_stays_marked_until_the_restating_stops() {
    let first = live(0, vec![said("t0", "as the tool wrote it", 1_000)]);
    let w = test_archive();
    stored_busy(&w, first.clone());
    let mut all = vec![first];
    for n in 0..3u64 {
        let page = capture(
            100 * n,
            vec![said("t0", &format!("as the page showed it {n}"), 1_000)],
        );
        stored_busy(&w, page.clone());
        all.push(page);
        assert_eq!(marked(&w), ["claude-code:s"], "after restatement {n}");
        assert_eq!(texts(&w), ["as the tool wrote it"], "after restatement {n}");
    }
    let append = live(100, vec![said("t1", "second", 2_000)]);
    stored_busy(&w, append.clone());
    all.push(append);
    assert_eq!(marked(&w), Vec::<String>::new());
    super::recompute::settled(&w);
    let found = super::arrival_orders::differences(&built_once(all), &w);
    assert!(found.is_empty(), "{found}");
}

/// A session never composed since it was marked shows only the plain
/// appends of its first chain from before the mark: what one build shows
/// before it reads the chain that marked it.
#[test]
fn a_session_marked_before_its_first_composition_shows_its_plain_appends() {
    let w = test_archive();
    w.writer.hold_composition();
    stored_busy(&w, live(0, vec![said("t0", "as the tool wrote it", 1_000)]));
    stored_busy(
        &w,
        capture(
            0,
            vec![
                said("t0", "as the page showed it", 1_000),
                said("t1", "only the page has it", 2_000),
            ],
        ),
    );
    assert_eq!(texts(&w), ["as the tool wrote it"]);
    assert!(says_sessions_wait(&w));
}

/// Composition held back while the marks exist, then the writer stops and
/// starts again as after a crash: the marks and withdrawals are in the
/// index, replies say the sessions wait, and the restarted writer composes
/// them before a reply says otherwise. The rows then equal one build.
#[test]
fn marks_left_by_a_crash_are_composed_after_the_start() {
    let first = live(
        0,
        vec![
            said("t0", "as the tool wrote it", 1_000),
            said("t1", "second", 2_000),
        ],
    );
    let page = capture(0, vec![said("t0", "as the page showed it", 1_000)]);
    let w = test_archive();
    w.writer.hold_composition();
    stored_busy(&w, first.clone());
    stored_busy(&w, page.clone());
    assert_eq!(marked(&w), ["claude-code:s"]);
    assert!(says_sessions_wait(&w));
    // The restarted writer composes what is marked as soon as it has
    // nothing else to do; a flush waits for that, since nothing has come
    // from a parse pool since the start.
    let w = w.restarted();
    w.writer.flush_rows().unwrap();
    assert_eq!(marked(&w), Vec::<String>::new());
    assert!(!says_sessions_wait(&w));
    super::recompute::settled(&w);
    let found = super::arrival_orders::differences(&built_once(vec![first, page]), &w);
    assert!(found.is_empty(), "{found}");
}

/// Each of `sessions` is marked while composition is held back; with
/// neighbours sharing a message (`c~x` is stated in `s` and in `c`, `d~y`
/// in `c` and in `d`), none of them can be composed alone. The writer,
/// once nothing is coming, composes them as one group, once, and the rows
/// equal one build. (Composed one at a time, each re-marked the other for
/// ever.)
fn sessions_sharing_messages_compose_as_one_group(sessions: &[&str]) {
    let mut readings = vec![
        stating(
            "live-s",
            Route::Live,
            "s",
            vec![said("s~a", "first", 1_000), said("c~x", "shared", 2_000)],
        ),
        stating(
            "live-c",
            Route::Live,
            "c",
            vec![
                said_in("c", "c~x", "shared", 2_000),
                said_in("c", "d~y", "second shared", 3_000),
            ],
        ),
    ];
    if sessions.contains(&"d") {
        readings.push(stating(
            "live-d",
            Route::Live,
            "d",
            vec![said_in("d", "d~y", "second shared", 3_000)],
        ));
    }
    // A capture restates the first message of `s`.
    readings.push(stating(
        "capture-s",
        Route::Capture,
        "s",
        vec![said("s~a", "first, as the page showed it", 1_000)],
    ));
    let w = test_archive();
    w.writer.hold_composition();
    for reading in readings.clone() {
        stored_busy(&w, reading);
    }
    let expected: Vec<String> = sessions
        .iter()
        .map(|s| format!("claude-code:{s}"))
        .collect();
    assert_eq!(marked(&w), expected);
    w.writer.release_composition();
    let (groups_before, _, again_before) = super::record::groups();
    w.writer.nothing_coming();
    w.writer.flush_rows().unwrap();
    assert_eq!(marked(&w), Vec::<String>::new());
    // One group, found from the stored messages before it is composed, and
    // composed once. (The test process composes nothing else meanwhile.)
    let (groups, largest, again) = super::record::groups();
    assert_eq!(
        (groups - groups_before, largest, again - again_before),
        (1, sessions.len() as u64, 0)
    );
    super::recompute::settled(&w);
    let found = super::arrival_orders::differences(&built_once(readings), &w);
    assert!(found.is_empty(), "{found}");
}

#[test]
fn two_sessions_sharing_a_message_compose_as_one_group() {
    sessions_sharing_messages_compose_as_one_group(&["c", "s"]);
}

#[test]
fn three_sessions_sharing_messages_pairwise_compose_as_one_group() {
    sessions_sharing_messages_compose_as_one_group(&["c", "d", "s"]);
}

/// `c` is marked once and shares a message with `s`, which a capture
/// restates in every batch. A batch end composes `c` only together with
/// `s`, so `c` waits while `s` is named, and both are composed at the end
/// of the first batch that names neither.
#[test]
fn a_group_waits_while_a_batch_names_one_of_its_sessions() {
    let first = stating(
        "live-s",
        Route::Live,
        "s",
        vec![said("s~a", "first", 1_000), said("c~x", "shared", 2_000)],
    );
    let other = stating(
        "live-c",
        Route::Live,
        "c",
        vec![said_in("c", "c~x", "shared", 2_000)],
    );
    let w = test_archive();
    stored_busy(&w, first.clone());
    stored_busy(&w, other.clone());
    // The unit that states the shared message marks both sessions.
    assert_eq!(marked(&w), ["claude-code:c", "claude-code:s"]);
    let mut all = vec![first, other];
    for n in 0..3u64 {
        let page = capture(
            100 * n,
            vec![said("s~a", &format!("first, seen {n}"), 1_000)],
        );
        stored_busy(&w, page.clone());
        all.push(page);
        assert_eq!(
            marked(&w),
            ["claude-code:c", "claude-code:s"],
            "after restatement {n}"
        );
    }
    let append = batch(
        "live-c",
        Route::Live,
        100,
        vec![row(100, said_in("c", "c~z", "later", 4_000))],
        &["c"],
    );
    stored_busy(&w, append.clone());
    all.push(append);
    assert_eq!(marked(&w), Vec::<String>::new());
    super::recompute::settled(&w);
    let found = super::arrival_orders::differences(&built_once(all), &w);
    assert!(found.is_empty(), "{found}");
}
