//! Historical hook files share a session's summary work while their rows
//! continue to arrive. Transcript reads see the committed rows immediately.
//! Live changes and explicit summary requests can bypass the quiet window.
use super::*;
use crate::fixture::changes::PreparedBatch;
use polylogue_model::read::{EntryKey, IndexEntry};

fn opening(w: &TestArchive, messages: u64) {
    let rows = (0..messages)
        .map(|n| {
            let id = format!("m{n}");
            let mut message = text_message(
                &id,
                "s",
                Role::Assistant,
                &format!("earlier work {n}"),
                None,
            );
            message.at = Timestamp::from_unix_ms(1_000 + n as i64 * 10);
            row(n * 100 / messages, message)
        })
        .collect();
    w.store_reading(
        batch("messages", Route::Live, 0, rows, &["s"]),
        Some(&SOURCE_RECORD),
    )
    .unwrap();
}

fn hooks(input: &str, ids: impl IntoIterator<Item = u64>) -> Batch {
    let mut input = batch(input, Route::Copy, 0, Vec::new(), &[]);
    input.input.format = "hook-spool".into();
    for (position, id) in ids.into_iter().enumerate() {
        input.parse[0].output.push_event(Event {
            session: Some(sid("s")),
            kind: "hook_run".into(),
            at: Timestamp::from_unix_ms(1_005 + id as i64 * 10),
            at_quality: polylogue_model::TimeQuality::Captured,
            at_precision: None,
            at_until: None,
            after: None,
            range: Some((position as u64, position as u64 + 1)),
            data: serde_json::json!({"hook": "synthetic"}),
        });
        input.parse[0].output.events[position].id = Some(format!("hook-{id}"));
        input.parse[0].counts.add("hook_run", &RecordOutcome::Used);
    }
    input.parse[0].counts.records = input.parse[0].output.events.len() as u64;
    input
}

/// Each complete synthetic hook file has its own bytes. Imported input
/// identities name those bytes, as they do in an ordinary capture commit.
fn commit_hooks(w: &TestArchive, mut input: Batch) -> Batch {
    let bytes: Vec<u8> = input
        .input
        .id
        .bytes()
        .cycle()
        .take(input.length as usize)
        .collect();
    if input.input.route.is_imported() {
        input.input.id = polylogue_model::BlobHash::of(&bytes).to_string();
    }
    w.commit_source(input, &bytes).unwrap()
}

fn background(w: &TestArchive, input: Batch) -> String {
    let stored = commit_hooks(w, input);
    let id = stored.input.id.clone();
    w.writer.send(stored).unwrap();
    assert!(w.writer.flush_rows().unwrap().errors.is_empty());
    id
}

fn write_summary(
    sender: &WriterSender,
    write: crate::summary::Write,
) -> Result<crate::summary::Applied> {
    sender
        .index
        .ask(|reply| IndexWriterMessage::SummaryWrite(Box::new(write), false, reply))
}

fn summaries(w: &TestArchive, waiting: bool) -> u64 {
    summary_pass(w, waiting, None)
}

/// Mark the selected session after the pass fixes its quiet-window cutoff
/// and before it reads the first page. A future mark means clock rollback.
fn summary_pass(w: &TestArchive, waiting: bool, mut settling: Option<&str>) -> u64 {
    let read = crate::archive::open_read(&w.archive.index_db()).unwrap();
    let sender = w.writer.sender();
    let done = crate::summary::Pass::for_archive(&w.archive)
        .run(
            &read,
            &mut |write| write_summary(&sender, write),
            &|| false,
            waiting,
            &mut || {
                if let Some(session) = settling.take() {
                    set_waiting_since(w, session, jiff::Timestamp::now().as_millisecond());
                }
                Ok(())
            },
        )
        .unwrap();
    assert!(w.writer.flush_rows().unwrap().errors.is_empty());
    done
}

fn waiting_since(w: &TestArchive) -> Option<i64> {
    let read = crate::archive::open_read(&w.archive.index_db()).unwrap();
    read.query_row(
        "SELECT waiting_since FROM summary_pending
         WHERE session_pk = (SELECT pk FROM session WHERE id = 'claude-code:s')",
        [],
        |row| row.get(0),
    )
    .unwrap()
}

/// Place a pending mark at a deterministic settling boundary. Only the mark
/// changes; the next input still goes through the capture and index writers.
fn set_waiting_since(w: &TestArchive, session: &str, at: i64) {
    let index = Connection::open(w.archive.index_db()).unwrap();
    assert_eq!(
        index
            .execute(
                "UPDATE summary_pending SET waiting_since = ?1
                 WHERE session_pk = (SELECT pk FROM session WHERE id = ?2)",
                params![at, session],
            )
            .unwrap(),
        1
    );
}

fn entries(w: &TestArchive) -> Vec<IndexEntry> {
    let pool = ReadPool::open(&w.archive).unwrap();
    pool.reader()
        .unwrap()
        .item_index(&sid("s"))
        .unwrap()
        .expect("the stored session")
        .entries
}

fn assert_counts(w: &TestArchive, messages: i64, events: i64) {
    let read = crate::archive::open_read(&w.archive.index_db()).unwrap();
    let counts: (i64, i64, i64) = read
        .query_row(
            "SELECT message_count,
                    (SELECT count(*) FROM message WHERE session_pk = session.pk),
                    (SELECT count(*) FROM event WHERE session_pk = session.pk)
             FROM session WHERE id = 'claude-code:s'",
            [],
            |row| <(i64, i64, i64)>::try_from(row),
        )
        .unwrap();
    assert_eq!(counts, (messages, messages, events));
}

#[test]
fn historical_hook_files_share_a_summary_after_their_last_change() {
    const MESSAGES: u64 = 1_024;
    const HOOKS: u64 = 32;
    let many = test_archive();
    let sender = many.writer.sender();
    let pause = sender.pause_summary_for_test();
    opening(&many, MESSAGES);
    pause.wait().unwrap();
    assert_eq!(summaries(&many, true), 1);

    for n in (0..HOOKS).rev() {
        if n + 1 < HOOKS {
            set_waiting_since(&many, "claude-code:s", -1);
        }
        background(&many, hooks(&format!("file-{n}"), [n]));
        assert!(
            waiting_since(&many).is_some_and(|at| at >= 0),
            "a complete event-only file waits from its latest background write"
        );
        assert_eq!(summary_pass(&many, false, Some("claude-code:s")), 0);
    }
    // A caller waiting for the result does not wait for the quiet window.
    assert_eq!(summaries(&many, true), 1);
    assert_counts(&many, MESSAGES as i64, HOOKS as i64);
    let found = entries(&many);
    let units: Vec<String> = found
        .iter()
        .filter_map(|entry| match &entry.key {
            EntryKey::Message {
                message,
                block: None,
            } => Some(message.native().to_string()),
            EntryKey::Message { .. } => None,
            EntryKey::Event { event } => Some(event.clone()),
        })
        .collect();
    let mut expected = Vec::new();
    for n in 0..MESSAGES {
        expected.push(format!("m{n}"));
        if n < HOOKS {
            expected.push(format!("hook-{n}"));
        }
    }
    assert_eq!(units, expected);
    pause.release();

    // The same hook records in one file must produce the same transcript
    // as independently completed files, including counters and placement.
    let together = test_archive();
    let pause = together.writer.pause_summary_for_test();
    opening(&together, MESSAGES);
    pause.wait().unwrap();
    assert_eq!(summaries(&together, true), 1);
    background(&together, hooks("all-hooks", 0..HOOKS));
    assert_eq!(summaries(&together, true), 1);
    assert_counts(&together, MESSAGES as i64, HOOKS as i64);
    assert_eq!(entries(&together), found);
    pause.release();
}

#[test]
fn requested_summaries_and_live_hooks_do_not_wait_for_background_hooks() {
    let w = test_archive();
    let sender = w.writer.sender();
    let pause = sender.pause_summary_for_test();
    w.store_reading(
        batch(
            "blocker",
            Route::Live,
            0,
            vec![row(
                0,
                text_message("blocked", "blocker", Role::Assistant, "other work", None),
            )],
            &["blocker"],
        ),
        Some(&SOURCE_RECORD),
    )
    .unwrap();
    pause.wait().unwrap();
    opening(&w, 4);
    assert_eq!(summaries(&w, true), 2);

    let old = [background(&w, hooks("old-hook", [0]))];
    assert!(waiting_since(&w).is_some());
    assert_eq!(summary_pass(&w, false, Some("claude-code:s")), 0);

    let mut unrelated = hooks("unrelated-hook", [3]);
    unrelated.parse[0].output.events[0].event.session = Some(sid("blocker"));
    let unrelated = [background(&w, unrelated)];

    let reads = ReadPool::open(&w.archive).unwrap();
    let read = reads.reader().unwrap();
    let layout = read.item_index(&sid("s")).unwrap().unwrap();
    assert_eq!(
        layout
            .entries
            .iter()
            .map(|entry| entry.key.reference())
            .collect::<Vec<_>>(),
        [
            "message:claude-code:m0",
            "block:claude-code:m0#0",
            "event:hook-0",
            "message:claude-code:m1",
            "block:claude-code:m1#0",
            "message:claude-code:m2",
            "block:claude-code:m2#0",
            "message:claude-code:m3",
            "block:claude-code:m3#0",
        ]
    );
    drop(read);
    assert_eq!(sender.summaries_pending().unwrap(), 2);
    assert_counts(&w, 4, 1);

    let read = reads.reader().unwrap();
    let live = read.live_state("claude-code:s", 1_100).unwrap().unwrap();
    assert!(live.summary_pending);
    assert_eq!(live.facts.last_at, None);
    assert_eq!(read.summarize_import(&old).unwrap(), 1);
    let live = read.live_state("claude-code:s", 1_100).unwrap().unwrap();
    assert!(!live.summary_pending);
    assert_eq!(live.facts.last_at, Some(1_005));
    assert_eq!(
        read.import_inputs_with_pending_summaries(&unrelated)
            .unwrap(),
        BTreeSet::from(unrelated)
    );
    assert_eq!(sender.summaries_pending().unwrap(), 1);
    drop(read);

    background(&w, hooks("another-old-hook", [1]));
    assert!(waiting_since(&w).is_some());
    let mut live = hooks("live-hook", [2]);
    live.input.route = Route::Recorded;
    w.store_reading(live, Some(&SOURCE_RECORD)).unwrap();
    assert_eq!(
        waiting_since(&w),
        None,
        "a live completion makes the whole session eligible immediately"
    );
    assert_eq!(summary_pass(&w, false, Some("claude-code:blocker")), 1);
    assert_counts(&w, 4, 3);
    assert_eq!(
        entries(&w)
            .iter()
            .filter_map(|entry| match &entry.key {
                EntryKey::Event { event } => Some(event.as_str()),
                EntryKey::Message { .. } => None,
            })
            .collect::<Vec<_>>(),
        ["hook-0", "hook-1", "hook-2"]
    );
    let read = reads.reader().unwrap();
    let live = read.live_state("claude-code:s", 1_100).unwrap().unwrap();
    assert!(!live.summary_pending);
    assert_eq!(live.facts.last_at, Some(1_025));
    assert_eq!(sender.summaries_pending().unwrap(), 1);
    pause.release();
}

#[test]
fn an_event_only_live_chain_keeps_its_first_wait_until_its_last_part() {
    let w = test_archive();
    let pause = w.writer.pause_summary_for_test();
    opening(&w, 4);
    pause.wait().unwrap();
    assert_eq!(summaries(&w, true), 1);

    let mut first = hooks("growing-hook", [0]);
    first.input.route = Route::Recorded;
    first.parse[0].parsed_upto = 50;
    first.parse[0].at_end = false;
    let first = commit_hooks(&w, first);
    let change = first.change.clone();
    w.store_reading(first, None).unwrap();
    assert!(waiting_since(&w).is_some());
    set_waiting_since(&w, "claude-code:s", -1);

    for (from, through, at_end, event) in [(50, 75, false, 1), (75, 100, true, 2)] {
        let mut next = hooks("growing-hook", [event]);
        next.input.route = Route::Recorded;
        next.change = change.clone();
        next.observation = None;
        next.parse[0].start = from;
        next.parse[0].parsed_upto = through;
        next.parse[0].at_end = at_end;
        next.parse[0].reset = false;
        next.parse[0].output.events[0].event.range = Some((from, from + 1));
        w.store_reading(next, None).unwrap();
        assert_eq!(
            waiting_since(&w),
            if at_end { None } else { Some(-1) },
            "an unfinished live chain keeps its first wait, and completion clears it"
        );
    }
    assert_eq!(summaries(&w, false), 1);
    assert_counts(&w, 4, 3);
    pause.release();
}

#[test]
fn combined_live_and_background_groups_keep_each_sessions_summary_timing() {
    use crate::fault::{self, Action};
    use std::time::Duration;

    let w = test_archive();
    let sender = w.writer.sender();
    let pause = sender.pause_summary_for_test();
    opening(&w, 4);
    pause.wait().unwrap();
    assert_eq!(summaries(&w, true), 1);
    w.store_reading(
        batch(
            "other-messages",
            Route::Live,
            0,
            vec![row(
                0,
                text_message("other-message", "other", Role::User, "live work", None),
            )],
            &["other"],
        ),
        Some(&SOURCE_RECORD),
    )
    .unwrap();
    assert_eq!(summaries(&w, true), 1);
    w.writer.finish_search().unwrap();

    let blocker = commit_hooks(&w, hooks("first-background", [0]));
    let background = commit_hooks(&w, hooks("more-background", [1]));
    let mut live = hooks("mixed-live", [2]);
    live.input.route = Route::Recorded;
    live.parse[0].output.events[0].event.session = Some(sid("other"));
    let live = commit_hooks(&w, live);
    assert!(w.writer.flush_rows().unwrap().errors.is_empty());

    // Put both groups next to each other before the writer can take
    // either. Their rows are combined, but their summary timing differs.
    fault::arm("write.index_commit", "", Action::Hold, 0, 1);
    let release = fault::ReleaseOnDrop;
    sender.send(blocker).unwrap();
    assert!(fault::wait_held_within(Duration::from_secs(30)));
    sender.send(background).unwrap();
    let answer = sender
        .enqueue_group(vec![PreparedBatch::new(live, vec![])], Waits::Reader)
        .unwrap();
    drop(release);
    answer.recv().unwrap().pop().unwrap().unwrap();
    assert!(w.writer.flush_rows().unwrap().errors.is_empty());
    fault::clear();

    let read = crate::archive::open_read(&w.archive.index_db()).unwrap();
    let states: Vec<(String, Option<i64>, i64)> = read
        .prepare(
            "SELECT s.native_id, p.waiting_since, s.commit_number
             FROM summary_pending p JOIN session s ON s.pk = p.session_pk
             ORDER BY s.native_id",
        )
        .unwrap()
        .query_map([], |row| <(String, Option<i64>, i64)>::try_from(row))
        .unwrap()
        .collect::<rusqlite::Result<_>>()
        .unwrap();
    assert_eq!(states.len(), 2);
    assert_eq!(states[0].0, "other");
    assert_eq!(states[0].1, None);
    assert_eq!(states[1].0, "s");
    assert!(states[1].1.is_some());
    assert_eq!(
        states[0].2, states[1].2,
        "the two groups were written in the same combined transaction"
    );
    assert_eq!(summaries(&w, true), 2);
    pause.release();
}

#[test]
fn background_hooks_do_not_restart_an_unfinished_live_sessions_wait() {
    let w = test_archive();
    let pause = w.writer.pause_summary_for_test();
    opening(&w, 4);
    pause.wait().unwrap();
    assert_eq!(summaries(&w, true), 1);

    let mut first = hooks("growing-live", [0]);
    first.input.route = Route::Recorded;
    first.parse[0].parsed_upto = 50;
    first.parse[0].at_end = false;
    let stored = w.store_reading(first, Some(&SOURCE_RECORD)).unwrap();
    assert!(waiting_since(&w).is_some());
    set_waiting_since(&w, "claude-code:s", -1);

    background(&w, hooks("interleaved-background", [1]));
    assert_eq!(
        waiting_since(&w),
        Some(-1),
        "a later background transaction preserves the unfinished live chain's first deadline"
    );

    let mut next = hooks("growing-live", [2]);
    next.input.route = Route::Recorded;
    next.change = Change::Reparse {
        chain: stored.chain,
    };
    next.observation = None;
    next.parse[0].start = 50;
    next.parse[0].parsed_upto = 75;
    next.parse[0].at_end = false;
    next.parse[0].reset = false;
    next.parse[0].output.events[0].event.range = Some((50, 51));
    w.store_reading(next, None).unwrap();
    assert_eq!(
        waiting_since(&w),
        Some(-1),
        "another live part still uses the first deadline after the background write"
    );

    assert_eq!(summaries(&w, false), 1);
    assert_counts(&w, 4, 3);
    pause.release();
}

#[test]
fn a_completed_live_change_stays_ready_through_later_background_and_live_parts() {
    let w = test_archive();
    let pause = w.writer.pause_summary_for_test();
    opening(&w, 4);
    pause.wait().unwrap();
    assert_eq!(summaries(&w, true), 1);

    let mut live = hooks("completed-live", [0]);
    live.input.route = Route::Recorded;
    w.store_reading(live, Some(&SOURCE_RECORD)).unwrap();
    assert_eq!(waiting_since(&w), None);

    background(&w, hooks("background-after-completion", [1]));
    assert_eq!(
        waiting_since(&w),
        None,
        "background work must not postpone a completed foreground change"
    );

    let mut growing = hooks("later-unfinished-live", [2]);
    growing.input.route = Route::Recorded;
    growing.parse[0].parsed_upto = 50;
    growing.parse[0].at_end = false;
    w.store_reading(growing, Some(&SOURCE_RECORD)).unwrap();
    assert_eq!(
        waiting_since(&w),
        None,
        "another unfinished live chain must not postpone the still-pending completed change"
    );

    assert_eq!(summaries(&w, false), 1);
    assert_counts(&w, 4, 3);
    pause.release();
}

#[test]
fn a_finished_foreground_summary_releases_its_priority_for_background_hooks() {
    let w = test_archive();
    let pause = w.writer.pause_summary_for_test();
    opening(&w, 4);
    pause.wait().unwrap();
    let mut names = batch("session-alias", Route::Live, 0, Vec::new(), &["s"]);
    names.parse[0].output.sessions[0].aliases.push(sid("copy"));
    w.store_reading(names, Some(&SOURCE_RECORD)).unwrap();
    assert_eq!(summaries(&w, true), 1);

    let mut live = hooks("live-under-alias", [0]);
    live.input.route = Route::Recorded;
    live.parse[0].output.events[0].event.session = Some(sid("copy"));
    w.store_reading(live, Some(&SOURCE_RECORD)).unwrap();
    assert_eq!(waiting_since(&w), None);

    background(&w, hooks("background-under-canonical-name", [1]));
    assert_eq!(
        waiting_since(&w),
        None,
        "foreground priority belongs to the canonical session, including its aliases"
    );
    assert_eq!(summaries(&w, false), 1);

    background(&w, hooks("background-after-final-summary", [2]));
    assert!(
        waiting_since(&w).is_some_and(|at| at >= 0),
        "a successful final summary releases foreground priority for the next pending cycle"
    );
    assert_eq!(summary_pass(&w, false, Some("claude-code:s")), 0);
    assert_eq!(summaries(&w, true), 1);
    assert_counts(&w, 4, 3);
    pause.release();
}

fn details_missing(w: &TestArchive, leaving_out: Option<&str>) -> Option<u64> {
    details(w, leaving_out).and_then(|item| item.count)
}

fn details(
    w: &TestArchive,
    leaving_out: Option<&str>,
) -> Option<polylogue_model::missing::Missing> {
    use polylogue_model::missing::MissingKind;
    let reads = ReadPool::open(&w.archive).unwrap();
    let read = reads.reader().unwrap();
    let own = leaving_out.map(sid);
    read.missing(&[], own.as_ref())
        .unwrap()
        .into_iter()
        .find(|item| item.kind == MissingKind::SessionDetails)
}

/// docs/interfaces.md, Exit codes: a session that never had figures leaves a
/// gap in a reply; one that had them and got a line does not.
#[test]
fn figures_due_only_for_new_lines_leave_no_gap() {
    let w = test_archive();
    let pause = w.writer.pause_summary_for_test();
    opening(&w, 4);
    pause.wait().unwrap();
    age_marks(&w);
    assert!(details(&w, None).unwrap().leaves_gap());
    assert_eq!(summaries(&w, true), 1);
    assert_eq!(details(&w, None), None);
    background(&w, hooks("later-hook", [0]));
    age_marks(&w);
    assert!(!details(&w, None).unwrap().leaves_gap());
    pause.release();
}

/// Make every pending mark's session last change long ago.
fn age_marks(w: &TestArchive) {
    Connection::open(w.archive.index_db())
        .unwrap()
        .execute(
            "UPDATE summary_pending SET observed_at = -1,
               waiting_since = CASE WHEN waiting_since IS NULL THEN NULL ELSE -1 END",
            [],
        )
        .unwrap();
}

/// A background write restarts the quiet interval: the mark is not missing
/// work until the interval has passed.
#[test]
fn a_summary_waiting_for_background_growth_is_not_missing() {
    let w = test_archive();
    let pause = w.writer.pause_summary_for_test();
    opening(&w, 4);
    pause.wait().unwrap();
    assert_eq!(summaries(&w, true), 1);
    background(&w, hooks("growing-hook", [0]));
    assert!(waiting_since(&w).is_some());
    assert_eq!(details_missing(&w, None), None);
    age_marks(&w);
    assert_eq!(details_missing(&w, None), Some(1));
    pause.release();
}

/// A live agent's transcript is captured as the reader waits: its mark is
/// settled at once (no `waiting_since`), and the agent marks it again with
/// every write. It counts only once the session has not changed for the
/// quiet interval, and never in a reply to the session itself.
#[test]
fn a_live_capture_counts_only_once_its_session_stops_changing() {
    let w = test_archive();
    let pause = w.writer.pause_summary_for_test();
    let now = polylogue_model::Timestamp::from(jiff::Timestamp::now()).unix_ms();
    let mut message = text_message("live-0", "s", Role::Assistant, "working", None);
    message.at = Timestamp::from_unix_ms(now);
    let mut live = batch("messages", Route::Live, 0, vec![row(0, message)], &["s"]);
    live.observation.as_mut().unwrap().seen_at_ms = now;
    w.store_reading(live, Some(&SOURCE_RECORD)).unwrap();
    pause.wait().unwrap();
    assert_eq!(waiting_since(&w), None, "a live capture settles its mark");
    assert_eq!(details_missing(&w, None), None);
    let reads = ReadPool::open(&w.archive).unwrap();
    let reader = reads.reader().unwrap();
    let status = reader.status().unwrap();
    assert!(status.totals.is_none());
    assert_eq!(status.summaries_pending, 1);
    let gaps = reader
        .status_missing(
            &reader.file_counts(&[]).unwrap(),
            Some(status.summaries_pending),
        )
        .unwrap();
    assert!(gaps.iter().any(|gap| gap.kind
        == polylogue_model::missing::MissingKind::SessionDetails
        && gap.count == Some(1)));
    drop(reader);
    drop(reads);

    age_marks(&w);
    assert_eq!(details_missing(&w, None), Some(1));
    assert_eq!(details_missing(&w, Some("s")), None);
    pause.release();
}
