//! The session span fold kept at any rows gives what one fold over every
//! row gives, and a message stamped a few rows before the messages stored
//! before it continues the fold instead of starting it over.
use super::{State, UNSETTLED_TAIL};
use crate::measure::time::{PartyTime, Span};
use crate::summary::ordered::{BlockRow, CallRow, Key, MessageRow, ResultRow, ResumeCheck};
use proptest::prelude::*;
use proptest::test_runner::FileFailurePersistence;

/// One generated message: who wrote it, how many rows before its place its
/// clock is stamped (0: in order), and its calls.
#[derive(Debug, Clone)]
struct Generated {
    author: u8,
    /// `None`: no clock.
    back: Option<u32>,
    calls: Vec<GeneratedCall>,
}

#[derive(Debug, Clone)]
struct GeneratedCall {
    /// How long before its message's clock it starts; `None`: no clock.
    before: Option<i64>,
    code: bool,
    script: bool,
    failed: bool,
    /// How many messages later its result is; `None`: no result.
    result_after: Option<usize>,
}

fn call() -> impl Strategy<Value = GeneratedCall> {
    (
        prop::option::weighted(0.9, 0i64..3_000),
        prop::bool::weighted(0.2),
        prop::bool::weighted(0.05),
        prop::bool::weighted(0.2),
        prop::option::weighted(0.95, 1usize..4),
    )
        .prop_map(
            |(before, code, script, failed, result_after)| GeneratedCall {
                before,
                code,
                script,
                failed,
                result_after,
            },
        )
}

/// Messages mostly in clock order; some stamped up to 8 rows early, fewer
/// up to `reach` rows early.
fn messages(reach: u32) -> impl Strategy<Value = Vec<Generated>> {
    let message = (
        0u8..3,
        prop::option::weighted(
            0.95,
            prop_oneof![40 => Just(0u32), 4 => 1..=8u32, 1 => 1..=reach],
        ),
        prop::collection::vec(call(), 0..3),
    )
        .prop_map(|(author, back, calls)| Generated {
            author,
            back,
            calls,
        });
    prop::collection::vec(message, 1..400)
}

fn order(i: usize) -> Vec<u8> {
    (i as u64).to_be_bytes().to_vec()
}

/// The fold's rows for the generated messages: message `i` at
/// `1_000 * (i + 1)`, less `back` rows.
fn rows(generated: &[Generated]) -> Vec<MessageRow> {
    let at = |i: usize| -> Option<i64> {
        generated[i]
            .back
            .map(|back| 1_000_000 + 1_000 * (i as i64 + 1) - 1_000 * i64::from(back) - 7)
    };
    generated
        .iter()
        .enumerate()
        .map(|(i, g)| {
            let author = ["human", "model", "harness"][usize::from(g.author)];
            let mut blocks = vec![BlockRow {
                pk: (i as i64) * 10,
                kind: "text".into(),
            }];
            let calls = g
                .calls
                .iter()
                .enumerate()
                .map(|(n, c)| {
                    let block_pk = (i as i64) * 10 + 1 + n as i64;
                    blocks.push(BlockRow {
                        pk: block_pk,
                        kind: "tool_call".into(),
                    });
                    let result = c
                        .result_after
                        .map(|after| i + after)
                        .filter(|&r| r < generated.len());
                    CallRow {
                        background: false,
                        poll: false,
                        block_pk,
                        position: n as i64,
                        call_id: None,
                        result_at: None,
                        tool: Some(if c.code { "run" } else { "Bash" }.into()),
                        action: Some(if c.code { "code" } else { "shell" }.into()),
                        directory: None,
                        path: None,
                        command: (!c.code).then(|| format!("cmd{}", n % 2).into()),
                        command_norm: (!c.code).then(|| format!("cmd{}", n % 2)),
                        run_by_script: c.script,
                        at: match (c.before, at(i)) {
                            (Some(before), Some(at)) => Some(at - before),
                            _ => at(i),
                        },
                        outcome: if c.failed { "error" } else { "ok" }.into(),
                        missing_result_message: result.is_none(),
                        paired: result.is_some(),
                        counted: true,
                        result: result.map(|r| ResultRow {
                            inactive: false,
                            order: order(r),
                            id: format!("m{r}"),
                            own_at: at(r),
                        }),
                    }
                })
                .collect();
            MessageRow {
                key: Key(order(i)),
                output_tokens: None,
                pk: i as i64,
                id: format!("m{i}"),
                order: order(i),
                role: if author == "model" {
                    "assistant"
                } else {
                    "user"
                }
                .into(),
                written_by: author.into(),
                prompt_kind: (author == "human").then(|| "prose".into()),
                model: None,
                at: at(i),
                at_until: None,
                at_precision: None,
                words: 1,
                stop_reason: (author == "model").then(|| "end_turn".into()),
                duplicate: false,
                own: true,
                blocks,
                calls,
                sole_input: None,
            }
        })
        .collect()
}

/// Adds one message as the fold's step does; whether it could continue.
fn add(state: &mut State, m: &MessageRow) -> bool {
    matches!(state.with_code.add(m, |_| true), ResumeCheck::Continue)
}

/// The fold's value over `rows`, keeping (settling) its state after each
/// row in `kept`, and starting over from the first row without keeping as
/// the driver does when it cannot continue; and how often it started over.
fn fold(rows: &[MessageRow], kept: &[usize]) -> ((Span, Vec<PartyTime>), usize) {
    let mut state = State::default();
    let mut restarts = 0;
    for (i, m) in rows.iter().enumerate() {
        if !add(&mut state, m) {
            restarts += 1;
            state = State::default();
            for m in &rows[..=i] {
                assert!(add(&mut state, m), "a fold from the first row continues");
            }
        }
        if kept.contains(&i) {
            state.with_code.settle();
        }
    }
    // A session a script ran calls in is read whole at the end; the fold's
    // own calculation is what must survive keeping.
    (state.with_code.whole().finish(), restarts)
}

proptest! {
    #![proptest_config(ProptestConfig {
        cases: 256,
        failure_persistence: Some(Box::new(FileFailurePersistence::Off)),
        ..ProptestConfig::default()
    })]

    /// Kept after any rows, with clocks reaching back anywhere in the
    /// session, the fold gives what one fold over every row gives.
    #[test]
    fn a_fold_kept_after_any_rows_equals_one_fold(
        generated in messages(400),
        kept in prop::collection::vec(0usize..400, 0..200),
    ) {
        let rows = rows(&generated);
        let (whole, _) = fold(&rows, &[]);
        let (pieces, _) = fold(&rows, &kept);
        prop_assert_eq!(pieces, whole);
    }

    /// A message stamped no more than a few rows before the messages stored
    /// before it continues a fold kept after any rows.
    #[test]
    fn a_message_stamped_a_few_rows_early_continues_the_fold(
        generated in messages(8),
        kept in prop::collection::vec(0usize..400, 1..200),
    ) {
        let rows = rows(&generated);
        let (whole, _) = fold(&rows, &[]);
        let (pieces, restarts) = fold(&rows, &kept);
        prop_assert_eq!(restarts, 0);
        prop_assert_eq!(pieces, whole);
    }
}

/// A long session kept after every row settles all but its latest rows:
/// the state stays bounded while a late message still continues it.
#[test]
fn a_kept_state_holds_only_the_latest_rows_unsettled() {
    let generated: Vec<Generated> = (0..1_000)
        .map(|i| Generated {
            author: (i % 3) as u8,
            back: Some(0),
            calls: Vec::new(),
        })
        .collect();
    let rows = rows(&generated);
    let mut state = State::default();
    for m in &rows {
        assert!(add(&mut state, m));
        state.with_code.settle();
    }
    assert_eq!(state.with_code.pending.len(), UNSETTLED_TAIL);
}

#[test]
fn replay_discards_the_unused_settlement_even_from_an_older_checkpoint() {
    use super::{OrderedSummary, SessionSpan};

    let generated = (0..256)
        .map(|i| Generated {
            author: (i % 3) as u8,
            back: Some(0),
            calls: Vec::new(),
        })
        .collect::<Vec<_>>();
    let mut legacy = State::default();
    for row in rows(&generated) {
        assert!(add(&mut legacy, &row));
    }
    legacy.with_code.settle();
    assert!(!legacy.can_resume(0), "an ordinary fold must rewind");
    legacy.whole_from = Some(Key(order(1)));
    let before = serde_json::to_vec(&legacy).unwrap();
    let mut restored: State = serde_json::from_slice(&before).unwrap();
    assert!(restored.can_resume(0));
    SessionSpan::rest(&mut restored);
    let after = serde_json::to_vec(&restored).unwrap();
    let mut previous: State = serde_json::from_slice(&after).unwrap();
    assert_eq!(previous.whole_from, legacy.whole_from);
    assert!(previous.with_code.prefix.is_empty());
    assert_eq!(previous.with_code.pending.len(), 1);
    assert!(previous.with_code.has_messages());
    // An older reader continues the ordinary calculation. The replay
    // trigger still determines its answer, even after it settles again.
    for row in rows(&generated) {
        assert!(add(&mut previous, &row));
    }
    previous.with_code.settle();
    assert!(previous.whole_from.is_some());
    assert!(previous.with_code.has_messages());
    eprintln!(
        "replayed span checkpoint {} -> {} bytes",
        before.len(),
        after.len()
    );
    assert!(after.len() < before.len());
}

#[test]
fn a_late_start_does_not_restart_the_other_folds_during_timing_replay() {
    use crate::fixture::writer::{WriterArchive, event, prose};
    use crate::summary::ordered::{OrderedSummaryDriver, RunStart};

    let mut w = WriterArchive::new();
    w.events.push(event(
        "claude-code:s",
        "task_complete",
        1005,
        Some("claude-code:s-p0"),
    ));
    w.write(
        "s",
        (0..512)
            .flat_map(|i| prose("s", i, 1000 + i64::from(i) * 20, "prompt"))
            .collect(),
    );
    let pk = w.session_pk("claude-code:s");
    w.writer.stop();
    let db = crate::archive::open_write(&w.archive.index_db(), 1).unwrap();
    // Move just the last clock before every settled message, keeping the
    // order and the full timing replay requirement at the checkpoint.
    let from = db
        .query_row(
            "UPDATE message SET at=1 WHERE id='claude-code:s-p511' RETURNING session_order,id",
            [],
            |r| {
                Ok(Key::message(
                    &r.get::<_, Vec<u8>>(0)?,
                    &r.get::<_, String>(1)?,
                ))
            },
        )
        .unwrap();
    let driver = OrderedSummaryDriver {
        conn: &db,
        end_states: None,
    };
    let (tail, fast) = crate::fixture::steps(&db, |_| driver.session(pk, &from).unwrap());
    let (full, all) = crate::fixture::steps(&db, |_| driver.session(pk, &Key::start()).unwrap());
    eprintln!(
        "ordered rows {} -> {}, VM {all} -> {fast}",
        full.read, tail.read
    );
    assert_eq!(tail.began, RunStart::Kept { rows: 512 });
    assert_eq!((full.read, tail.read), (513, 1));
    assert!(full.output.whole_intervals.is_some());
    assert_eq!(tail.output.whole_intervals, full.output.whole_intervals);
    assert_eq!(tail.output.counts, full.output.counts);
    assert_eq!(tail.output.span, full.output.span);
    assert!(fast < all);
}

#[test]
fn interval_replay_reads_only_own_messages_across_pages() {
    use crate::fixture::writer::{WriterArchive, prose};
    use crate::summary::ordered::Rows;

    let mut archive = WriterArchive::new();
    archive.write(
        "s",
        (0..640)
            .flat_map(|i| prose("s", i, 1000 + i64::from(i), "question"))
            .collect(),
    );
    archive.writer.summarize().unwrap();
    archive.writer.flush().unwrap();
    let pk = archive.session_pk("claude-code:s");
    let conn = crate::archive::open_write(&archive.archive.paths.index_db(), 1).unwrap();
    conn.execute_batch(
        "UPDATE message SET on_active_path = CASE pk % 4 WHEN 0 THEN 0 WHEN 1 THEN 1 END;
         UPDATE message SET duplicate_of = (SELECT id FROM message ORDER BY pk LIMIT 1)
         WHERE pk % 4 = 2;",
    )
    .unwrap();
    let collect = |mut rows: Rows| {
        crate::fixture::steps(&conn, |db| {
            let mut ids = Vec::new();
            while let Some(m) = rows.next_message(db).unwrap() {
                if m.own {
                    ids.push(m.id);
                }
            }
            ids
        })
    };
    let (all, full) = collect(Rows::after(pk, &Key::start()));
    let (active, replay) = collect(Rows::for_timing(pk));
    assert_eq!(all.len(), 320);
    assert_eq!(all, active);
    assert!(replay < full, "timing {replay} vs all {full}");
}

fn compare_call_groups(
    db: &rusqlite::Connection,
    pk: i64,
    groups: crate::summary::counts::CallGroups,
) {
    use crate::summary::{Kind, Output, counts, ordered::MessageChange};
    let (expected, full) = crate::fixture::steps(db, |_| counts::refresh_tools(db, pk).unwrap());
    let mut projection = counts::refresh_tools(db, pk).unwrap();
    counts::replayed_calls(&mut projection, groups).unwrap();
    assert_eq!(projection, expected);
    let mut output = Output {
        counts: Some(projection),
        ..Output::default()
    };
    let Kind::Messages(compute) = counts::TOOL_COUNTS.kind else {
        unreachable!()
    };
    let (_, reused) = crate::fixture::steps(db, |_| {
        compute(db, pk, &mut output, &MessageChange::Replay).unwrap()
    });
    assert_eq!(output.counts, Some(expected));
    assert_eq!(
        reused, 0,
        "grouping the same calls again cost {reused} of {full} steps"
    );
}

#[test]
fn timing_script_bounds_match_the_independent_call_population() {
    use crate::fixture::writer::{WriterArchive, bash};
    use crate::summary::ordered::Rows;

    let mut w = WriterArchive::new();
    w.write(
        "s",
        (0..256)
            .flat_map(|i| bash("s", i, 1000 + 10 * i64::from(i), "echo ok", true, "ok"))
            .collect(),
    );
    w.write(
        "other",
        crate::fixture::writer::prose("other", 0, 8000, "later"),
    );
    let pk = w.session_pk("claude-code:s");
    w.writer.stop();
    let db = crate::archive::open_write(&w.archive.index_db(), 64).unwrap();
    // Alternate calls are scripts. Every other script has its inner
    // command between the call and result. A missing result and a result
    // belonging to another session must leave the script counted.
    db.execute_batch(
        "UPDATE tool_call SET action='code',
             result_message_id='claude-code:s-r'||(cast(substr(call_id,2) AS INTEGER)+1)
         WHERE cast(substr(call_id,2) AS INTEGER)%2=0;
         UPDATE tool_call SET run_by_script=1 WHERE cast(substr(call_id,2) AS INTEGER)%4=1;
         UPDATE tool_call SET result_message_id='absent' WHERE call_id='t254';
         UPDATE tool_call SET result_message_id='claude-code:other-p0' WHERE call_id='t2';",
    )
    .unwrap();
    let expected = db
        .prepare(&format!(
            "SELECT t.call_block_pk, {} FROM tool_call t ORDER BY t.call_block_pk",
            crate::session_sql::counts_as_action("t")
        ))
        .unwrap()
        .query_map([], |r| Ok((r.get::<_, i64>(0)?, r.get::<_, bool>(1)?)))
        .unwrap()
        .collect::<rusqlite::Result<Vec<_>>>()
        .unwrap();
    assert_eq!(expected.iter().filter(|(_, counted)| !counted).count(), 64);
    let (mut actual, steps) = crate::fixture::steps(&db, |conn| {
        let mut rows = Rows::for_timing(pk);
        let mut calls = Vec::new();
        while let Some(m) = rows.next_message(conn).unwrap() {
            calls.extend(m.calls.into_iter().map(|c| (c.block_pk, c.counted)));
        }
        calls
    });
    actual.sort_unstable();
    assert_eq!(actual, expected);
    db.execute_batch(
        "UPDATE tool_call SET tool=NULL, outcome='error' WHERE call_id='t2';
        UPDATE tool_call SET tool='other' WHERE call_id='t254';",
    )
    .unwrap();
    let mut groups = crate::summary::counts::CallGroups::new();
    let _rows = super::replay_with_calls(&db, pk, None, Some(&mut groups)).unwrap();
    assert_eq!(groups.get(&(None, "error".to_owned())), Some(&1));
    compare_call_groups(&db, pk, groups);
    eprintln!("timing script walk: {steps} steps");
}

#[test]
fn replay_continues_after_the_last_message_that_fit() {
    use super::{ClockMessage, ClockMessages, ReplayData, replay_rows};
    use crate::fixture::writer::{WriterArchive, prose};
    let mut w = WriterArchive::new();
    w.write(
        "s",
        (1..=8)
            .flat_map(|i| prose("s", i, 1000 + i64::from(i), "question"))
            .collect(),
    );
    let pk = w.session_pk("claude-code:s");
    let db = w.archive.open_index_read().unwrap();
    let mut saved = ReplayData::default();
    let full = replay_rows(&db, pk, Some(&mut saved)).unwrap();
    let mut prefix = ClockMessages::default();
    let mut source = crate::summary::ordered::Rows::for_timing(pk);
    let first = source.next_message(&db).unwrap().unwrap();
    let second = source.next_message(&db).unwrap().unwrap();
    assert!(prefix.keep(
        &ClockMessage::new(&first, None, true),
        first.key.clone(),
        4096
    ));
    let bytes = prefix.size();
    assert!(!prefix.keep(&ClockMessage::new(&second, None, true), second.key, bytes));
    assert_eq!(prefix.after.as_ref(), Some(&first.key));
    assert_eq!(prefix.size(), bytes);
    saved.messages = prefix;
    saved.resume(&crate::summary::Key::past_every_row(), Vec::new());
    let continued = replay_rows(&db, pk, Some(&mut saved)).unwrap();
    assert_eq!(continued.facts, full.facts);
    assert_eq!(continued.messages.len(), 8);
}

#[test]
fn a_timing_edit_reuses_only_pages_whose_calls_and_results_precede_it() {
    use super::{ReplayData, replay_rows};
    use crate::fixture::writer::{WriterArchive, bash};

    let mut w = WriterArchive::new();
    w.write(
        "s",
        (1..=528)
            .flat_map(|i| bash("s", i, 1000 + i64::from(i) * 20, "cargo test", true, "ok"))
            .collect(),
    );
    let pk = w.session_pk("claude-code:s");
    let db = crate::archive::open_write(&w.archive.paths.index_db(), 1).unwrap();
    let mut saved = ReplayData::default();
    let initial = replay_rows(&db, pk, Some(&mut saved)).unwrap();
    assert_eq!(saved.messages.pages.len(), 1);
    let at = |offset| {
        db.query_row(
            "SELECT session_order,id FROM message ORDER BY session_order,id LIMIT 1 OFFSET ?1",
            [offset],
            |r| {
                Ok(Key::message(
                    &r.get::<_, Vec<u8>>(0)?,
                    &r.get::<_, String>(1)?,
                ))
            },
        )
        .unwrap()
    };
    let late = at(1040);
    db.execute(
        "UPDATE message SET on_active_path=0 WHERE id=?1",
        [late.id()],
    )
    .unwrap();
    saved.messages.before(&late);
    assert_eq!(saved.messages.pages.len(), 1);
    saved.resume(&crate::summary::Key::start(), Vec::new());
    let mut groups = crate::summary::counts::CallGroups::new();
    let (actual, fast) = crate::fixture::steps(&db, |_| {
        super::replay_with_calls(&db, pk, Some(&mut saved), Some(&mut groups)).unwrap()
    });
    compare_call_groups(&db, pk, groups);
    let (full, all) = crate::fixture::steps(&db, |_| replay_rows(&db, pk, None).unwrap());
    assert_ne!(initial.facts, full.facts);
    assert_eq!(actual.facts, full.facts);
    assert!(fast < all / 3, "tail {fast} vs whole {all}");
    // A result outside the page can change membership inside it.
    saved.messages.pages[0].through = late.order().to_vec();
    saved.messages.before(&late);
    assert!(saved.messages.after.is_none());
}

fn overlapping_calls(clocks: &[Option<i64>], end: i64) -> Vec<MessageRow> {
    let mut data = vec![
        Generated {
            author: 1,
            back: Some(0),
            calls: vec![]
        };
        clocks.len() + UNSETTLED_TAIL
    ];
    data[0].calls = vec![
        GeneratedCall {
            before: None,
            code: false,
            script: false,
            failed: false,
            result_after: None,
        };
        2
    ];
    let mut data = rows(&data);
    for (i, row) in data.iter_mut().enumerate() {
        row.at = clocks.get(i).copied().unwrap_or(Some(end));
    }
    for call in &mut data[0].calls {
        call.at = Some(0);
        call.background = true;
        call.paired = true;
        call.result_at = Some(end);
    }
    data
}

#[test]
fn untimed_neighbors_do_not_create_a_new_remainder_boundary() {
    // No wait ends at 1. Cutting there would give the first call both ms.
    let data = overlapping_calls(&[Some(0), None, Some(1), None], 2);
    let ((_, parties), _) = fold(&data, &[data.len() - 1]);
    let shares: Vec<_> = parties
        .iter()
        .filter(|p| p.party == crate::measure::time::Party::Tool)
        .map(|p| p.ms)
        .collect();
    assert_eq!(shares, [1, 1]);
}

#[test]
fn background_calls_crossing_a_checkpoint_keep_each_waits_remainder() {
    let data = overlapping_calls(&[Some(0), Some(1)], 4);
    let mut state = State::default();
    for row in &data {
        assert!(add(&mut state, row));
    }
    state.with_code.settle();
    let packed = crate::encoding::pack_json(&state).unwrap();
    let resumed: State = crate::encoding::unpack_json(&packed).unwrap();
    assert!(
        matches!(resumed.with_code.pending.first(), Some(super::UnsettledRow::Running(rest)) if rest.len() == 2)
    );
    assert_eq!(resumed.with_code.pending.len(), UNSETTLED_TAIL + 1);
    assert_eq!(resumed.with_code.whole().finish(), fold(&data, &[]).0);
    let fresh = fold(&data, &[]).0;
    let ((span, parties), restarts) = fold(&data, &[data.len() - 1]);
    assert_eq!(restarts, 0);
    assert_eq!(span.tool_sum_ms, Some(8));
    assert_eq!(span.tool_union_ms, Some(4));
    let shares: Vec<_> = parties
        .iter()
        .filter(|p| p.party == crate::measure::time::Party::Tool)
        .map(|p| p.ms)
        .collect();
    assert_eq!(shares, [3, 1]);
    assert_eq!((span, parties), fresh);
}

#[test]
fn repeated_checkpoints_remember_only_the_remaining_intervals() {
    let clocks: Vec<_> = (0..2048).map(Some).collect();
    let data = overlapping_calls(&clocks, 3000);
    let mut state = State::default();
    for (n, row) in data.iter().enumerate() {
        assert!(add(&mut state, row));
        if n > UNSETTLED_TAIL && n % 64 == 0 {
            state.with_code.settle();
            assert!(state.with_code.pending.len() <= UNSETTLED_TAIL + 1);
            let packed = crate::encoding::pack_json(&state).unwrap();
            state = crate::encoding::unpack_json(&packed).unwrap();
        }
    }
    assert!(!state.can_resume(1));
    assert_eq!(state.with_code.whole().finish(), fold(&data, &[]).0);
}
