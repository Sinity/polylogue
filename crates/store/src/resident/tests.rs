use super::*;
use crate::fixture::writer::{WriterArchive, message_in};
use polylogue_model::{Block, MessageRow, Output, Role, Session, SessionId, SessionKind};
use std::time::Duration;

fn limit() -> ReadLimit {
    ReadLimit::new(Duration::from_secs(10), Default::default())
}

/// Message `n` of `session`: a prompt, or a reply with a text and a tool
/// call, so a session's lines mix headers and later lines.
fn message_row(session: &str, n: usize) -> MessageRow {
    let (role, blocks) = if n.is_multiple_of(2) {
        (
            Role::User,
            vec![Block::Text {
                text: format!("Question {n}"),
            }],
        )
    } else {
        (
            Role::Assistant,
            vec![
                Block::Text {
                    text: format!("Answer {n}"),
                },
                Block::ToolCall {
                    call_id: Some(format!("call-{n}")),
                    tool: Some("Read".into()),
                    action: Default::default(),
                    input: serde_json::json!({"file_path": format!("/home/op/{n}.txt")}),
                    written_text: None,
                    command: None,
                    path: Some(format!("/home/op/{n}.txt")),
                    run_by_script: false,
                },
            ],
        )
    };
    MessageRow {
        response: None,
        page_text: false,
        id_kind: polylogue_model::IdKind::Native,
        offset: 0,
        end: 1,
        message: message_in(
            session,
            &format!("{session}-m{n}"),
            role,
            1_000 + n as i64,
            blocks,
        ),
        attributes: Default::default(),
    }
}

/// Writes `messages` more messages of `session`, from message `from`.
fn write_messages(fixture: &mut WriterArchive, session: &str, from: usize, messages: usize) {
    fixture.write_output(
        &format!("input-{session}"),
        "claude-code",
        &format!("/p/{session}"),
        Output {
            sessions: vec![Session::new(
                SessionId::parse(session).unwrap(),
                SessionKind::Main,
            )],
            messages: (from..from + messages)
                .map(|n| message_row(session, n))
                .collect(),
            ..Default::default()
        },
        1,
    );
}

fn archive_with(messages: usize) -> (WriterArchive, SessionId) {
    let mut fixture = WriterArchive::new();
    write_messages(&mut fixture, "claude-code:resident", 0, messages);
    (fixture, SessionId::parse("claude-code:resident").unwrap())
}

fn order_of(reads: &ReadPool, session: &SessionId) -> ResidentOrder {
    let reader = reads.reader().unwrap();
    let pk = reader.session_pk(session).unwrap().unwrap().0;
    ResidentOrder {
        recent: vec![pk],
        ..Default::default()
    }
}

#[test]
fn named_sessions_follow_actual_populations_and_question_fields_by_start_time() {
    use crate::query_objects::tests::{run, sample_object};
    use polylogue_model::{
        Reference,
        query_objects::{ExecutionPresentation, FixedReadPopulation, RunBinding},
        read::{Format, ReadDelivery},
    };

    let mut fixture = WriterArchive::new();
    let by_id = "claude-code:by-id";
    let by_message = "claude-code:by-message";
    let fixed = "claude-code:fixed";
    let incidental = "claude-code:incidental";
    for session in [by_id, by_message, fixed, incidental] {
        write_messages(&mut fixture, session, 0, 2);
    }
    let reads = fixture.reads().unwrap();
    let position = reads.reader().unwrap().read_position().unwrap();
    let writer = fixture.writer.archive();
    let question = sample_object("sessions where id:claude-code:by-id since:7d");
    let words = sample_object(r#"sessions where title:"session:claude-code:incidental""#);
    for (label, at, object) in [
        ("first", 200, &question),
        ("latest", 400, &question),
        ("title", 600, &words),
    ] {
        let mut begin = run(object, label, at, position.clone());
        begin
            .binding
            .original_mut()
            .unwrap()
            .query_options
            .self_session = Some(SessionId::parse(incidental).unwrap());
        writer
            .begin_query_run(Some(object.clone()), begin, None)
            .unwrap();
    }
    let mut accepted = run(&words, "accepted", 300, position.clone());
    let inputs = accepted.binding.original_mut().unwrap();
    inputs.presentation = ExecutionPresentation::Read {
        options: Box::default(),
        delivery: ReadDelivery::Page,
        format: Format::Json,
        page_budget: Some(Default::default()),
    };
    inputs.query_options.references = Some(vec![
        Reference::parse("span:message:claude-code:by-message-m0#c=1-3").unwrap(),
    ]);
    writer
        .begin_query_run(Some(words.clone()), accepted, None)
        .unwrap();

    let session = |id| Reference::Session(SessionId::parse(id).unwrap());
    for (label, at, references) in [
        ("outside", 99, vec![session(incidental)]),
        (
            "boundary",
            100,
            vec![session(fixed), session(by_id), session(fixed)],
        ),
    ] {
        let mut begin = run(&words, label, at, position.clone());
        begin.query_id = None;
        begin.binding = RunBinding::FixedRead {
            population: FixedReadPopulation {
                identity: FixedReadPopulation::identity(&references).unwrap(),
                references,
            },
        };
        writer.begin_query_run(None, begin.clone(), None).unwrap();
        assert_eq!(
            reads
                .reader()
                .unwrap()
                .query_run(&begin.id)
                .unwrap()
                .unwrap(),
            begin
        );
    }

    let order = reads.resident_order(700, 100, &limit()).unwrap();
    assert_eq!(
        order.named,
        [by_id, by_message, fixed].map(|id| fixture.session_pk(id))
    );
    assert!(
        reads
            .resident_order(700, 401, &limit())
            .unwrap()
            .named
            .is_empty()
    );
}

#[test]
fn a_message_id_names_its_own_session_even_when_another_session_has_that_id() {
    use crate::query_objects::tests::{run, sample_object};
    let mut fixture = WriterArchive::new();
    write_messages(&mut fixture, "claude-code:thread", 0, 2);
    write_messages(&mut fixture, "claude-code:thread-m0", 0, 1);
    let reads = fixture.reads().unwrap();
    let position = reads.reader().unwrap().read_position().unwrap();
    let object = sample_object(r#"sessions where exists messages(id:"claude-code:thread-m0")"#);
    let begin = run(&object, "message", 300, position);
    fixture
        .writer
        .archive()
        .begin_query_run(Some(object), begin, None)
        .unwrap();
    assert_eq!(
        reads.resident_order(700, 100, &limit()).unwrap().named,
        [fixture.session_pk("claude-code:thread")]
    );
}

#[test]
fn held_lines_answer_every_window_as_the_table_does() {
    let (fixture, session) = archive_with(9);
    let reads = fixture.reads().unwrap();
    let order = order_of(&reads, &session);
    let (prepared, view) = reads
        .prepare_resident(&order, 64 << 20, &limit(), || true)
        .unwrap();
    assert_eq!(prepared, Prepared::Complete);
    assert_eq!(view.summary().unwrap().sessions, 1);
    let reader = reads.reader().unwrap();
    let pk = order.recent[0];
    let count = reader.item_state(&session).unwrap().unwrap().entries;
    assert!(count > 9);
    let wanted: [fn(EntryClass) -> bool; 2] = [|_| true, EntryClass::is_header];
    for start in 0..=count + 1 {
        for end in start..=count + 1 {
            for forward in [true, false] {
                for limit in [1, 3, usize::MAX] {
                    for which in wanted {
                        let held = reader.item_window(pk, start..end, forward, limit, which);
                        let table = read_entries(
                            reader.conn().unwrap(),
                            pk,
                            start as i64..end as i64,
                            forward,
                            limit,
                            which,
                        );
                        assert_eq!(
                            held.unwrap(),
                            table.unwrap(),
                            "{start}..{end} {forward} {limit}"
                        );
                    }
                }
            }
        }
    }
    let summary = view.summary().unwrap();
    assert_eq!((summary.session_hits, summary.session_misses), (1, 0));
}

#[test]
fn prepared_groups_are_used_by_another_reader() {
    use rusqlite::trace::{TraceEvent, TraceEventCodes};
    use std::cell::Cell;

    thread_local! { static GROUP_READS: Cell<usize> = const { Cell::new(0) }; }
    let (fixture, session) = archive_with(1);
    let reads = fixture.reads().unwrap();
    let read = |reader: &Reader<'_>| {
        GROUP_READS.set(0);
        reader.conn().unwrap().trace_v2(
            TraceEventCodes::SQLITE_TRACE_STMT,
            Some(|event| {
                if let TraceEvent::Stmt(statement, _) = event
                    && statement.sql()
                        == "SELECT pl_group_body(body,at,length) FROM content_group WHERE id=?1"
                {
                    GROUP_READS.set(GROUP_READS.get() + 1);
                }
            }),
        );
        let messages = reader.messages(&session, false).unwrap();
        reader
            .conn()
            .unwrap()
            .trace_v2(TraceEventCodes::empty(), None);
        (messages, GROUP_READS.get())
    };
    let (cold, loads) = read(&reads.reader().unwrap());
    assert_eq!(cold.len(), 1);
    assert!(loads > 0);
    let order = order_of(&reads, &session);
    reads
        .prepare_resident(&order, 64 << 20, &limit(), || true)
        .unwrap();
    let (warm, loads) = read(&reads.reader().unwrap());
    assert_eq!(warm, cold);
    assert_eq!(loads, 0);
}

#[test]
fn lines_changed_by_a_commit_after_preparation_are_read_from_the_index() {
    let (mut fixture, session) = archive_with(3);
    let reads = fixture.reads().unwrap();
    let order = order_of(&reads, &session);
    let pk = order.recent[0];
    let (_, view) = reads
        .prepare_resident(&order, 64 << 20, &limit(), || true)
        .unwrap();
    let lines = |reader: &Reader<'_>| {
        let count = reader.item_state(&session).unwrap().unwrap().entries;
        let held = reader
            .item_window(pk, 0..count, true, usize::MAX, |_| true)
            .unwrap();
        let table = read_entries(
            reader.conn().unwrap(),
            pk,
            0..count as i64,
            true,
            usize::MAX,
            |_| true,
        )
        .unwrap();
        assert_eq!(held, table);
        held
    };
    let before = lines(&reads.reader().unwrap());
    assert_eq!(view.summary().unwrap().session_hits, 1);

    write_messages(&mut fixture, "claude-code:resident", 3, 1);
    let after = lines(&reads.reader().unwrap());
    let added = polylogue_model::MessageId::parse("claude-code:resident-m3").unwrap();
    assert!(
        !before
            .iter()
            .any(|line| line.entry.key == EntryKey::header(&added))
    );
    assert!(
        after
            .iter()
            .any(|line| line.entry.key == EntryKey::header(&added))
    );
    let stale = view.summary().unwrap();
    assert_eq!((stale.session_hits, stale.session_misses), (1, 1));

    // The next turn reads what was appended, and reads use it again.
    reads
        .prepare_resident(&order, 64 << 20, &limit(), || true)
        .unwrap();
    assert_eq!(lines(&reads.reader().unwrap()), after);
    assert_eq!(view.summary().unwrap().session_hits, 2);
}

#[test]
fn the_budget_bounds_what_is_held_when_more_sessions_qualify_than_fit() {
    let mut fixture = WriterArchive::new();
    let names: Vec<String> = (0..6)
        .map(|n| format!("claude-code:qualifies-{n}"))
        .collect();
    for name in &names {
        write_messages(&mut fixture, name, 0, 40);
    }
    let reads = fixture.reads().unwrap();
    let pks: Vec<i64> = {
        let reader = reads.reader().unwrap();
        names
            .iter()
            .map(|name| {
                reader
                    .session_pk(&SessionId::parse(name).unwrap())
                    .unwrap()
                    .unwrap()
                    .0
            })
            .collect()
    };
    let order = ResidentOrder {
        recent: pks.clone(),
        ..Default::default()
    };
    let (_, view) = reads
        .prepare_resident(&order, 64 << 20, &limit(), || true)
        .unwrap();
    let all = view.summary().unwrap();
    assert_eq!(all.sessions, 6);
    let each = all.session_bytes / 6;

    // Room for three and a half sessions' lines: the groups take a quarter.
    let budget = each * 7 / 2 * 4 / 3;
    let room = budget - budget / 4;
    reads
        .prepare_resident(&order, budget, &limit(), || true)
        .unwrap();
    let shrunk = view.summary().unwrap();
    assert_eq!(shrunk.sessions, 3);
    assert!(shrunk.session_bytes <= room);
    assert!(shrunk.group_bytes <= budget / 4);

    // Refilled from empty in turns cut short after every few steps, the
    // first sessions in the order end up held and the bound holds after
    // every turn.
    reads
        .prepare_resident(&order, 0, &limit(), || true)
        .unwrap();
    assert_eq!(view.summary().unwrap().session_bytes, 0);
    let mut turns = 0;
    loop {
        let steps = std::cell::Cell::new(0);
        let (prepared, _) = reads
            .prepare_resident(&order, budget, &limit(), || {
                steps.set(steps.get() + 1);
                steps.get() < 4
            })
            .unwrap();
        let held = view.summary().unwrap();
        assert!(held.session_bytes <= room, "{held:?}");
        turns += 1;
        if prepared == Prepared::Complete {
            break;
        }
        assert!(turns < 100, "the fill did not finish");
    }
    let reader = reads.reader().unwrap();
    for (n, pk) in pks.iter().enumerate() {
        assert_eq!(
            reader.resident_session(*pk).unwrap().is_some(),
            n < 3,
            "{n}"
        );
    }
}

/// `status` reads the set's summary while a fill gives sessions back and
/// takes them in, each under the write lock. The summary holds the read
/// lock once: holding it and asking again, it would wait behind a fill
/// waiting to write, and both would wait for ever. Run against fills that
/// write as fast as they can, every summary comes back.
#[test]
fn a_summary_read_while_fills_write_always_returns() {
    let set = Arc::new(ResidentSet::default());
    let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let fills: Vec<_> = (0..2)
        .map(|_| {
            let (set, stop) = (Arc::clone(&set), Arc::clone(&stop));
            std::thread::spawn(move || {
                while !stop.load(Relaxed) {
                    set.sessions
                        .write()
                        .unwrap_or_else(|e| e.into_inner())
                        .clear();
                }
            })
        })
        .collect();
    let (done, finished) = std::sync::mpsc::channel();
    let reading = Arc::clone(&set);
    std::thread::spawn(move || {
        for _ in 0..200_000 {
            reading.summary();
        }
        let _receiver_gone = done.send(());
    });
    let returned = finished.recv_timeout(Duration::from_secs(30));
    stop.store(true, Relaxed);
    assert!(
        returned.is_ok(),
        "a summary did not return while fills were writing"
    );
    for fill in fills {
        fill.join().unwrap();
    }
}

/// Commits after a large session is held: each turn reads only what was
/// appended, and the held lines stay what the table holds. Run with
/// `--ignored --nocapture` for the per-turn timing.
fn appends_to_a_large_held_session(messages: usize, commits: usize) -> Vec<Duration> {
    let (mut fixture, session) = archive_with(messages);
    let reads = fixture.reads().unwrap();
    let order = order_of(&reads, &session);
    let pk = order.recent[0];
    let budget = 1 << 30;
    reads
        .prepare_resident(&order, budget, &limit(), || true)
        .unwrap();
    let mut turns = Vec::new();
    for n in 0..commits {
        write_messages(&mut fixture, "claude-code:resident", messages + n, 1);
        let started = std::time::Instant::now();
        let (prepared, _) = reads
            .prepare_resident(&order, budget, &limit(), || true)
            .unwrap();
        turns.push(started.elapsed());
        assert_eq!(prepared, Prepared::Complete);
    }
    let reader = reads.reader().unwrap();
    let count = reader.item_state(&session).unwrap().unwrap().entries;
    let held = reader.resident_session(pk).unwrap().expect("held");
    assert_eq!(
        held.window(0..count, true, usize::MAX, |_| true),
        read_entries(
            reader.conn().unwrap(),
            pk,
            0..count as i64,
            true,
            usize::MAX,
            |_| true
        )
        .unwrap()
    );
    turns
}

#[test]
fn held_lines_after_several_commits_are_the_table_lines() {
    // Spans several chunks so commits reopen and reseal them.
    appends_to_a_large_held_session(LINES_PER_CHUNK + 7, 5);
}

#[test]
#[ignore = "timing"]
fn commit_turn_time_on_a_large_held_session() {
    let turns = appends_to_a_large_held_session(8_000, 10);
    let mut sorted = turns.clone();
    sorted.sort();
    eprintln!(
        "turns={} median={:?} max={:?} total={:?}",
        turns.len(),
        sorted[sorted.len() / 2],
        sorted.last().unwrap(),
        turns.iter().sum::<Duration>()
    );
}

/// The last message has more lines than a chunk, so the next commit cuts
/// the held lines back to its first line, inside a full shared chunk. The
/// lines held afterwards are the table's, and the copy that was held
/// before keeps its own lines.
#[test]
fn a_commit_cut_inside_a_full_chunk_keeps_the_table_lines() {
    let session = "claude-code:resident";
    let mut fixture = WriterArchive::new();
    let mut long = message_row(session, 3);
    long.message.blocks = (0..LINES_PER_CHUNK + 100)
        .map(|n| Block::Text {
            text: format!("part {n}"),
        })
        .collect();
    fixture.write_output(
        &format!("input-{session}"),
        "claude-code",
        &format!("/p/{session}"),
        Output {
            sessions: vec![Session::new(
                SessionId::parse(session).unwrap(),
                SessionKind::Main,
            )],
            messages: (0..3)
                .map(|n| message_row(session, n))
                .chain([long])
                .collect(),
            ..Default::default()
        },
        1,
    );
    let id = SessionId::parse(session).unwrap();
    let reads = fixture.reads().unwrap();
    let order = order_of(&reads, &id);
    let pk = order.recent[0];
    reads
        .prepare_resident(&order, 1 << 30, &limit(), || true)
        .unwrap();
    let before = reads
        .reader()
        .unwrap()
        .resident_session(pk)
        .unwrap()
        .expect("held");
    let unit = (0..before.lines.len())
        .rev()
        .find(|&place| starts_unit(&before.lines.get(place).entry))
        .unwrap();
    assert!(
        unit < before.lines.chunks.len() * LINES_PER_CHUNK,
        "the cut at {unit} lies inside a full chunk"
    );
    let held_before: Vec<_> = (0..before.lines.len())
        .map(|place| before.lines.get(place).seq)
        .collect();

    write_messages(&mut fixture, session, 4, 1);
    let (prepared, _) = reads
        .prepare_resident(&order, 1 << 30, &limit(), || true)
        .unwrap();
    assert_eq!(prepared, Prepared::Complete);
    let reader = reads.reader().unwrap();
    let count = reader.item_state(&id).unwrap().unwrap().entries;
    let held = reader.resident_session(pk).unwrap().expect("held");
    assert!(held.lines.len() > before.lines.len());
    assert_eq!(
        held.window(0..count, true, usize::MAX, |_| true),
        read_entries(
            reader.conn().unwrap(),
            pk,
            0..count as i64,
            true,
            usize::MAX,
            |_| true
        )
        .unwrap()
    );
    let still: Vec<_> = (0..before.lines.len())
        .map(|place| before.lines.get(place).seq)
        .collect();
    assert_eq!(still, held_before, "the earlier copy is unchanged");
}
