//! A message its part's plan composed is written as composition from the
//! parses present writes it (docs/architecture.md, the write path): the
//! same arrivals give the same index rows with plans and with every message
//! composed, whether the plan was made on a worker or on the writer, and
//! whether or not what it read was written again before it was taken.
use super::*;
use crate::fault::{self, Action};
use crate::index_rows;

fn call(id: &str, call: &str, parent: Option<&str>, at: i64) -> Message {
    let mut message = text_message(id, "s", Role::Assistant, "running it", Some("tool_use"));
    message.at = Timestamp::from_unix_ms(at);
    message.parent = parent.map(|id| MessageId::parse(&format!("claude-code:{id}")).unwrap());
    message.blocks.push(Block::ToolCall {
        written_text: None,
        run_by_script: false,
        call_id: Some(call.into()),
        tool: Some("Bash".into()),
        action: polylogue_model::ToolAction::Shell,
        input: serde_json::json!({"command": format!("cargo test {call}")}),
        command: Some(format!("cargo test {call}")),
        path: None,
    });
    message
}

fn result(id: &str, call: &str, parent: Option<&str>, at: i64) -> Message {
    let mut message = text_message(id, "s", Role::User, "", None);
    message.at = Timestamp::from_unix_ms(at);
    message.parent = parent.map(|id| MessageId::parse(&format!("claude-code:{id}")).unwrap());
    message.blocks = vec![Block::ToolResult {
        reported_duration_ms: Some(1_250),
        call_id: Some(call.into()),
        outcome: ToolOutcome::Error {
            reason: Some(ErrorReason::ExitCode(101)),
        },
        output: Some(format!("{call} failed")),
        data: None,
        attachments: vec![],
    }];
    message
}

/// An event of session `s` over `range` of its input, following `after`.
fn event(kind: &str, at: Option<i64>, after: Option<&str>, range: (u64, u64)) -> Event {
    Event {
        session: Some(sid("s")),
        kind: kind.into(),
        at: at.and_then(Timestamp::from_unix_ms),
        at_quality: if at.is_some() {
            polylogue_model::TimeQuality::Captured
        } else {
            polylogue_model::TimeQuality::Unknown
        },
        at_precision: None,
        at_until: None,
        after: after.map(|id| MessageId::parse(&format!("claude-code:{id}")).unwrap()),
        range: Some(range),
        data: serde_json::json!({"kind": kind, "at": at}),
    }
}

fn said(id: &str, session: &str, role: Role, text: &str, parent: Option<&str>, at: i64) -> Message {
    let mut message = text_message(id, session, role, text, Some("end_turn"));
    message.at = Timestamp::from_unix_ms(at);
    message.parent = parent.map(|id| MessageId::parse(&format!("claude-code:{id}")).unwrap());
    message
}

/// Arrivals that meet every case a plan decides: messages only one input
/// states, with calls answered in their own part, in a later part and
/// never; a message two inputs state; replies to a message another input
/// brings later; a second reply to a stored message; a repeated text; a
/// second session in a file of its own; and events with a time of their
/// own, and without one following a message of their own part, a stored
/// message, a message two inputs state, and a message that never arrives.
fn arrivals() -> Vec<(Batch, [u8; 100])> {
    let mut shared = said(
        "shared",
        "s",
        Role::Assistant,
        "from the capture",
        None,
        9_000,
    );
    shared.model = Some("capture-model".into());
    let capture = batch(
        "capture",
        Route::Capture,
        0,
        vec![
            row(10, shared),
            row(
                20,
                said("late-parent", "s", Role::User, "asked elsewhere", None, 500),
            ),
        ],
        &["s"],
    );
    let first = batch(
        "live",
        Route::Live,
        0,
        vec![
            row(
                10,
                said("p1", "s", Role::User, "run the tests", None, 1_000),
            ),
            row(20, call("a1", "c1", Some("p1"), 2_000)),
            row(30, result("r1", "c1", Some("a1"), 3_000)),
            row(40, call("a2", "c2", Some("r1"), 4_000)),
            row(50, call("a3", "never", Some("a2"), 5_000)),
            row(
                60,
                said(
                    "branch",
                    "s",
                    Role::Assistant,
                    "another answer",
                    Some("p1"),
                    6_000,
                ),
            ),
            row(
                70,
                said(
                    "orphan",
                    "s",
                    Role::Assistant,
                    "run the tests",
                    Some("late-parent"),
                    7_000,
                ),
            ),
            row(
                80,
                said(
                    "shared",
                    "s",
                    Role::Assistant,
                    "from the live file",
                    Some("p1"),
                    9_000,
                ),
            ),
        ],
        &["s"],
    );
    let mut first = first;
    first.parse[0].output.events = vec![
        event("hook_run", Some(2_500), None, (21, 22)),
        event("progress", None, Some("r1"), (31, 32)),
        event("progress", None, Some("shared"), (81, 82)),
        event("progress", None, Some("never"), (91, 92)),
    ];
    let second = batch(
        "live",
        Route::Live,
        100,
        vec![
            row(110, result("r2", "c2", Some("a2"), 10_000)),
            row(
                120,
                said("p2", "s", Role::User, "and again", Some("r2"), 11_000),
            ),
            row(
                130,
                said(
                    "second-reply",
                    "s",
                    Role::Assistant,
                    "to a stored message",
                    Some("a3"),
                    12_000,
                ),
            ),
            row(
                140,
                said(
                    "third-reply",
                    "s",
                    Role::Assistant,
                    "also to it",
                    Some("a3"),
                    13_000,
                ),
            ),
            row(150, call("a4", "c4", Some("p2"), 14_000)),
            row(160, result("r4", "c4", Some("a4"), 15_000)),
        ],
        &["s"],
    );
    let other = batch(
        "other",
        Route::Live,
        0,
        vec![
            row(
                10,
                said("o1", "t", Role::User, "run the tests", None, 1_000),
            ),
            row(
                20,
                said("o2", "t", Role::Assistant, "done", Some("o1"), 2_000),
            ),
        ],
        &["t"],
    );
    let mut second = second;
    second.parse[0].output.events = vec![
        event("progress", None, Some("a3"), (141, 142)),
        event("file_snapshot", Some(14_500), Some("a4"), (151, 152)),
    ];
    vec![
        (first, [b'a'; 100]),
        (capture, [b'b'; 100]),
        (second, [b'c'; 100]),
        (other, [b'd'; 100]),
    ]
}

fn written(arrivals: Vec<(Batch, [u8; 100])>) -> TestArchive {
    let w = test_archive();
    for (batch, bytes) in arrivals {
        w.store_reading(batch, Some(&bytes)).unwrap();
        let report = w.writer.flush().unwrap();
        assert!(report.errors.is_empty(), "{report:?}");
    }
    w
}

fn assert_same_rows(planned: &TestArchive, composed: &TestArchive) {
    let comparison =
        index_rows::compare(&planned.archive.index_db(), &composed.archive.index_db(), 8).unwrap();
    let differences: String = comparison
        .differences
        .iter()
        .map(ToString::to_string)
        .collect();
    assert!(differences.is_empty(), "{differences}");
    let rows = |table: &str| {
        comparison
            .tables
            .iter()
            .find(|(name, _)| name == table)
            .map_or(0, |(_, rows)| *rows)
    };
    assert_eq!(rows("message"), 17);
    assert_eq!(rows("tool_call"), 4);
    assert_eq!(rows("event"), 6);
}

#[test]
fn planned_rows_equal_rows_composed_from_the_parses_present() {
    fault::clear();
    let before = crate::writer::record();
    let planned = written(arrivals());
    let after = crate::writer::record();
    // Each of the seventeen messages is first stated by one input and goes
    // in as planned; the one the capture states too is then composed from
    // both parses.
    assert_eq!(after.planned_messages - before.planned_messages, 17);
    assert_eq!(after.composed_messages - before.composed_messages, 1);
    // Every event but the one following a message that never arrives
    // goes in with its step: that one has no message to be placed by.
    assert_eq!(after.planned_events - before.planned_events, 5);
    fault::arm("write.unplanned", "", Action::Fail, 0, u32::MAX);
    let composed = written(arrivals());
    assert_eq!(
        crate::writer::record().planned_messages,
        after.planned_messages
    );
    fault::clear();
    assert_same_rows(&planned, &composed);
}

/// A plan a worker made is taken when nothing it read was written since,
/// and made again when another input stated one of its messages meanwhile;
/// either way the rows are those of composition.
#[test]
fn a_plan_read_before_its_message_was_stated_elsewhere_is_made_again() {
    fault::clear();
    let w = test_archive();
    let mut arrivals = arrivals();
    let (other, other_bytes) = arrivals.pop().unwrap();
    let (second, second_bytes) = arrivals.pop().unwrap();
    let (capture, capture_bytes) = arrivals.pop().unwrap();
    let (mut first, first_bytes) = arrivals.pop().unwrap();
    // The live file's first part is planned against the empty index.
    first.parse[0].prepare();
    crate::writer::plan::plan_batch(&w.writer.sender.index, &mut first).unwrap();
    assert_eq!(first.parse[0].planned.as_ref().unwrap().fresh.len(), 8);
    // A file of another session is planned at the same read and written
    // first: nothing the live plan read has changed.
    let mut other = other;
    other.parse[0].prepare();
    crate::writer::plan::plan_batch(&w.writer.sender.index, &mut other).unwrap();
    let start = crate::writer::record();
    w.store_reading(other, Some(&other_bytes)).unwrap();
    let taken = crate::writer::record();
    assert_eq!(
        (
            taken.plans_taken - start.plans_taken,
            taken.plans_made_again - start.plans_made_again
        ),
        (1, 0)
    );
    // The capture states `shared` before the live part reaches the writer.
    w.store_reading(capture, Some(&capture_bytes)).unwrap();
    let before = crate::writer::record();
    w.store_reading(first, Some(&first_bytes)).unwrap();
    let after = crate::writer::record();
    assert_eq!(
        (
            after.plans_taken - before.plans_taken,
            after.plans_made_again - before.plans_made_again
        ),
        (0, 1),
        "the plan read before the capture's commit is not taken"
    );
    assert_eq!(after.planned_messages - before.planned_messages, 7);
    assert_eq!(
        after.reused_planned_messages - before.reused_planned_messages,
        7
    );
    w.store_reading(second, Some(&second_bytes)).unwrap();
    assert!(w.writer.flush().unwrap().errors.is_empty());

    fault::arm("write.unplanned", "", Action::Fail, 0, u32::MAX);
    let mut order = self::arrivals();
    order.swap(0, 3);
    order.swap(1, 3);
    order.swap(2, 3);
    let composed = written(order);
    fault::clear();
    assert_same_rows(&w, &composed);
}

/// A transaction that fails leaves nothing behind, in the index or in what
/// the writer remembers of its writes: the part sent again is written as
/// if for the first time.
#[test]
fn a_failed_commit_leaves_no_planned_rows_and_its_retry_writes_them_once() {
    fault::clear();
    let w = test_archive();
    let (first, bytes) = arrivals().remove(0);
    fault::arm("write.index_commit", "", Action::Fail, 0, 1);
    assert!(w.store_reading(first.clone(), Some(&bytes)).is_err());
    fault::clear();
    let conn = crate::archive::open_read(&w.archive.index_db()).unwrap();
    let messages: i64 = conn
        .query_row("SELECT count(*) FROM message", [], |row| row.get(0))
        .unwrap();
    assert_eq!(messages, 0);
    let mut retry = first;
    retry.change = Change::Reparse { chain: 1 };
    retry.observation = None;
    w.writer.send(retry).unwrap();
    assert!(w.writer.flush().unwrap().errors.is_empty());
    let once = written(vec![arrivals().remove(0)]);
    assert_same_rows_of(&w, &once, 8);
}

fn assert_same_rows_of(first: &TestArchive, second: &TestArchive, messages: u64) {
    let comparison =
        index_rows::compare(&first.archive.index_db(), &second.archive.index_db(), 8).unwrap();
    let differences: String = comparison
        .differences
        .iter()
        .map(ToString::to_string)
        .collect();
    assert!(differences.is_empty(), "{differences}");
    assert!(
        comparison
            .tables
            .contains(&("message".to_owned(), messages))
    );
}

/// Two files in one transaction: a copy holding a call, then the original
/// holding the call and its result. The original's part is planned again
/// after the copy's rows are in, so the result finds the call stored and
/// pairs with it.
#[test]
fn a_result_written_after_its_call_in_the_same_transaction_pairs_with_it() {
    fault::clear();
    let files = || {
        let copy = batch(
            "copy",
            Route::Live,
            0,
            vec![
                row(
                    10,
                    said("p1", "s", Role::User, "run the tests", None, 1_000),
                ),
                row(20, call("a1", "c1", Some("p1"), 2_000)),
            ],
            &["s"],
        );
        let original = batch(
            "original",
            Route::Live,
            0,
            vec![
                row(
                    10,
                    said("p1", "s", Role::User, "run the tests", None, 1_000),
                ),
                row(20, call("a1", "c1", Some("p1"), 2_000)),
                row(30, result("r1", "c1", Some("a1"), 3_000)),
            ],
            &["s"],
        );
        vec![(copy, [b'a'; 100]), (original, [b'b'; 100])]
    };
    let together = |files: Vec<(Batch, [u8; 100])>| {
        let w = test_archive();
        let group = files
            .into_iter()
            .map(|(mut batch, bytes)| {
                let (blob, file) = w.archive.prepare_blob(&bytes).unwrap();
                batch.new_blob = Some(blob);
                crate::staging::PreparedBatch {
                    batch,
                    files: file.into_iter().collect(),
                }
            })
            .collect();
        for answer in w.writer.store_group(group).unwrap() {
            answer.unwrap();
        }
        assert!(w.writer.flush().unwrap().errors.is_empty());
        w
    };
    let planned = together(files());
    let conn = crate::archive::open_read(&planned.archive.index_db()).unwrap();
    let outcome: (String, Option<String>) = conn
        .query_row(
            "SELECT outcome, result_message_id FROM tool_call",
            [],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .unwrap();
    assert_eq!(
        outcome,
        ("error".to_owned(), Some("claude-code:r1".to_owned()))
    );
    fault::arm("write.unplanned", "", Action::Fail, 0, u32::MAX);
    let composed = together(files());
    fault::clear();
    assert_same_rows_of(&planned, &composed, 3);
}

/// A recompute step with nothing queued writes no row, so a plan read
/// before it is still taken: the loop asks for a step on every pass.
#[test]
fn a_recompute_step_with_nothing_queued_leaves_plans_standing() {
    fault::clear();
    let w = test_archive();
    let (mut first, bytes) = arrivals().remove(0);
    first.parse[0].prepare();
    crate::writer::plan::plan_batch(&w.writer.sender.index, &mut first).unwrap();
    assert!(w.writer.recompute_step(1_000).unwrap().is_none());
    let before = crate::writer::record();
    w.store_reading(first, Some(&bytes)).unwrap();
    let after = crate::writer::record();
    assert_eq!(
        (
            after.plans_taken - before.plans_taken,
            after.plans_made_again - before.plans_made_again
        ),
        (1, 0)
    );
}

/// Two parts of one chain that state different sessions, both planned
/// before either is written, as an export's deliveries are while the one
/// before commits: writing the first changes nothing the second's plan
/// read, so both plans are taken. Two files that each state one event of
/// one session are planned together likewise.
#[test]
fn a_part_of_a_parsed_chain_or_of_events_alone_leaves_other_plans_standing() {
    fault::clear();
    let w = test_archive();
    let first = batch(
        "deliveries",
        Route::Live,
        0,
        vec![row(
            10,
            said("d1", "s", Role::User, "the first conversation", None, 1_000),
        )],
        &["s"],
    );
    let second = batch(
        "deliveries",
        Route::Live,
        100,
        vec![row(
            110,
            said(
                "d2",
                "t",
                Role::User,
                "the second conversation",
                None,
                2_000,
            ),
        )],
        &["t"],
    );
    let mut first = w.commit_source(first, &[b'a'; 100]).unwrap();
    let mut second = w.commit_source(second, &[b'b'; 100]).unwrap();
    let side = |input: &str, range: (u64, u64)| {
        let mut side = batch(input, Route::Live, 0, Vec::new(), &["u"]);
        let mut stated = event("tool_result_file", None, None, range);
        stated.session = Some(sid("u"));
        stated.data = serde_json::json!({"file": input});
        side.parse[0].output.events = vec![stated];
        w.commit_source(side, &[input.as_bytes()[5]; 100]).unwrap()
    };
    let mut sides = [side("side-a", (0, 50)), side("side-b", (0, 60))];
    for part in [&mut first, &mut second].into_iter().chain(&mut sides) {
        part.parse[0].prepare();
        crate::writer::plan::plan_batch(&w.writer.sender.index, part).unwrap();
    }
    let before = crate::writer::record();
    let [side_a, side_b] = sides;
    for part in [first, second, side_a, side_b] {
        w.writer.send(part).unwrap();
        assert!(w.writer.flush().unwrap().errors.is_empty());
    }
    let after = crate::writer::record();
    assert_eq!(
        (
            after.plans_taken - before.plans_taken,
            after.plans_made_again - before.plans_made_again
        ),
        (4, 0)
    );
    assert_eq!(after.planned_messages - before.planned_messages, 2);
    assert_eq!(after.planned_events - before.planned_events, 2);
}
