use super::*;
use std::collections::BTreeSet;
use std::ops::ControlFlow;

fn copied_event(copy: &SessionId) -> Event {
    Event {
        session: Some(copy.clone()),
        kind: "permission_mode".into(),
        at: None,
        at_quality: polylogue_model::TimeQuality::Unknown,
        at_precision: None,
        at_until: None,
        after: None,
        range: Some((7, 8)),
        data: serde_json::json!({"mode":"plan"}),
    }
}

type SessionEvents = Vec<(String, Vec<(String, Event)>)>;

fn selected(w: &TestArchive, sessions: &[SessionId]) -> SessionEvents {
    let pool = ReadPool::open(&w.archive).unwrap();
    let reader = pool.reader().unwrap();
    sessions
        .iter()
        .map(|session| {
            let mut events = Vec::new();
            reader
                .visit_event_records(session, 0, |record| {
                    events.push((record.reference, record.event));
                    ControlFlow::Continue(())
                })
                .unwrap();
            (session.to_string(), events)
        })
        .collect()
}

fn event_reference(event: &Event) -> String {
    format!(
        "event:{}",
        crate::encoding::event_content_id(event).unwrap()
    )
}

fn move_events(restart: bool) -> SessionEvents {
    let mut w = test_archive();
    let copy = SessionId::parse("ai-studio:content-copy").unwrap();
    let known = SessionId::parse("ai-studio:drive-file").unwrap();
    let ambiguous = SessionId::parse("ai-studio:other-file").unwrap();
    let mut input = batch("copied", Route::Capture, 0, vec![], &[]);
    input.parse[0]
        .output
        .sessions
        .push(Session::new(copy.clone(), SessionKind::Main));
    input.parse[0].output.push_event(copied_event(&copy));
    w.store_reading(input, Some(&SOURCE_RECORD)).unwrap();
    w.writer.summarize().unwrap();
    if restart {
        w.writer.stop();
        w.archive = w.archive.reopened();
        w.writer = Writer::start(&w.archive).unwrap();
    }
    let declare = |input: &str, id: &SessionId| {
        let mut input = batch(input, Route::Live, 0, vec![], &[]);
        let mut session = Session::new(id.clone(), SessionKind::Main);
        session.aliases.push(copy.clone());
        input.parse[0].output.sessions.push(session);
        input
    };
    w.store_reading(declare("native", &known), Some(&SOURCE_RECORD))
        .unwrap();
    assert!(w.writer.flush().unwrap().errors.is_empty());
    let moved = selected(&w, &[copy.clone(), known.clone()]);
    assert!(moved[0].1.is_empty());
    let mut expected = copied_event(&copy);
    expected.session = Some(known.clone());
    assert_eq!(moved[1].1, [(event_reference(&expected), expected)]);
    w.store_reading(declare("ambiguous", &ambiguous), Some(&SOURCE_RECORD))
        .unwrap();
    assert!(w.writer.flush().unwrap().errors.is_empty());
    w.writer.summarize().unwrap();
    let released = selected(&w, &[copy.clone(), known, ambiguous]);
    let original = copied_event(&copy);
    assert_eq!(released[0].1, [(event_reference(&original), original)]);
    assert!(released[1].1.is_empty());
    assert!(released[2].1.is_empty());
    released
}

#[test]
fn a_restarted_writer_moves_copy_events_as_one_that_kept_running() {
    assert_eq!(move_events(false), move_events(true));
}

#[test]
fn reading_an_aliased_session_again_keeps_unchanged_and_rewritten_event_ids() {
    let w = test_archive();
    let copy = SessionId::parse("ai-studio:content-copy").unwrap();
    let known = SessionId::parse("ai-studio:drive-file").unwrap();
    let prompt = |session: &SessionId, id: &str, text: &str| {
        let mut message = text_message("prompt", "prompt", Role::User, text, None);
        message.id = MessageId::parse(id).unwrap();
        message.session = session.clone();
        message
    };
    let copied_prompt = prompt(&copy, "ai-studio:content-copy~prompt", "copied prompt");
    let mut copied = copied_event(&copy);
    copied.after = Some(copied_prompt.id.clone());
    let mut source = batch(
        "copied",
        Route::Capture,
        0,
        vec![MessageRow {
            id_kind: polylogue_model::IdKind::Content,
            ..row(1, copied_prompt)
        }],
        &[],
    );
    source.parse[0]
        .output
        .sessions
        .push(Session::new(copy.clone(), SessionKind::Main));
    source.parse[0].output.push_event(copied.clone());

    let native_prompt = prompt(
        &known,
        "ai-studio:drive-file~native-prompt",
        "native prompt",
    );
    let mut unchanged = copied_event(&known);
    unchanged.after = Some(native_prompt.id.clone());
    unchanged.range = Some((12, 13));
    unchanged.data = serde_json::json!({"mode":"default"});
    let mut native = batch("native", Route::Live, 0, vec![row(2, native_prompt)], &[]);
    let mut facts = Session::new(known.clone(), SessionKind::Main);
    facts.aliases.push(copy.clone());
    native.parse[0].output.sessions.push(facts);
    native.parse[0].output.push_event(unchanged.clone());
    let inputs = [source, native].map(|batch| {
        let chain = w
            .store_reading(batch.clone(), Some(&SOURCE_RECORD))
            .unwrap()
            .chain;
        (batch, chain)
    });
    w.writer.summarize().unwrap();
    let sessions = [copy, known.clone()];
    let before = selected(&w, &sessions);
    assert!(before[0].1.is_empty());
    let mut rewritten = copied;
    rewritten.session = Some(known);
    rewritten.after = Some(MessageId::parse("ai-studio:drive-file~prompt").unwrap());
    assert_eq!(
        before[1]
            .1
            .iter()
            .map(|(id, _)| id.clone())
            .collect::<BTreeSet<_>>(),
        [event_reference(&rewritten), event_reference(&unchanged)]
            .into_iter()
            .collect()
    );

    // From an empty index the ordinary writer reads each chain whole again,
    // both in one transaction and the declaring input first: the alias is
    // known before the copy's rows arrive, the reverse of the order above.
    let w = w.reopened_without_index();
    let group = inputs
        .into_iter()
        .rev()
        .map(|(mut batch, chain)| {
            batch.change = Change::Reparse { chain };
            batch.observation = None;
            crate::fixture::changes::PreparedBatch::new(batch, Vec::new())
        })
        .collect();
    let results = w.writer.store_group(group).unwrap();
    assert!(results.iter().all(Result::is_ok), "{results:?}");
    w.writer.summarize().unwrap();
    assert_eq!(selected(&w, &sessions), before);
}

/// A copy's messages are named in both forms `writer/identity.rs` renames:
/// `<origin>:<session>~<rest>` and the session-scoped native
/// `<origin>:<length>:<session>#<rest>`. Shown in the session that records
/// the copy as an alias, each is shown from the copy's statement, which
/// trace and message times read.
#[test]
fn a_copied_session_finds_its_parses_through_both_renamed_id_forms() {
    let w = test_archive();
    let copy = SessionId::parse("ai-studio:content-copy").unwrap();
    let known = SessionId::parse("ai-studio:drive-file").unwrap();
    let message = |id: &str, text: &str| {
        let mut message = text_message("m", "m", Role::User, text, None);
        message.id = MessageId::parse(id).unwrap();
        message.session = copy.clone();
        message
    };
    let mut copied = batch(
        "copied",
        Route::Capture,
        0,
        vec![
            MessageRow {
                id_kind: polylogue_model::IdKind::Content,
                ..row(1, message("ai-studio:content-copy~tilde", "tilde form"))
            },
            MessageRow {
                id_kind: polylogue_model::IdKind::Scoped,
                ..row(
                    2,
                    message("ai-studio:12:content-copy#scoped", "scoped form"),
                )
            },
        ],
        &[],
    );
    copied.parse[0]
        .output
        .sessions
        .push(Session::new(copy.clone(), SessionKind::Main));
    w.store_reading(copied, Some(&SOURCE_RECORD)).unwrap();
    let mut native = batch("native", Route::Live, 0, vec![], &[]);
    let mut facts = Session::new(known.clone(), SessionKind::Main);
    facts.aliases.push(copy.clone());
    native.parse[0].output.sessions.push(facts);
    w.store_reading(native, Some(&SOURCE_RECORD)).unwrap();
    w.writer.summarize().unwrap();

    let index = crate::archive::open_read(&w.archive.index_db()).unwrap();
    let found: Vec<(String, String, i64)> = index
        .prepare(
            "SELECT m.id, s.id, (SELECT count(*) FROM message_parse c WHERE c.message_pk = m.pk)
             FROM message m JOIN session s ON s.pk = m.session_pk ORDER BY m.id",
        )
        .unwrap()
        .query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))
        .unwrap()
        .collect::<rusqlite::Result<_>>()
        .unwrap();
    assert_eq!(
        found,
        [
            (
                "ai-studio:10:drive-file#scoped".to_owned(),
                known.to_string(),
                1
            ),
            (
                "ai-studio:drive-file~tilde".to_owned(),
                known.to_string(),
                1
            ),
        ]
    );
    let pool = ReadPool::open(&w.archive).unwrap();
    let reader = pool.reader().unwrap();
    for (id, _, _) in found {
        let shown = MessageId::parse(&id).unwrap();
        let (message, selection) = reader
            .message_with_block_selection(&shown)
            .unwrap()
            .unwrap();
        assert_eq!(message.content_hash().unwrap(), selection.source_version);
        assert!(reader.message_commit(&shown).unwrap().is_some());
        let (time, _) = reader
            .message_header(&message.id, selection.source_version)
            .unwrap()
            .unwrap();
        assert_eq!(time.at, Timestamp::from_unix_ms(1_000));
        let expected = if id.ends_with("#scoped") {
            "scoped form"
        } else {
            "tilde form"
        };
        assert_eq!(
            crate::encoding::block_text(&message.blocks[0]),
            Some(expected)
        );
        assert_eq!(selection.block_ordinals, [0]);
    }
}

/// A session whose last line moves to another session keeps no line state
/// and reads as an empty item index, the same as a session that never had a
/// line (plnext-o54o).
#[test]
fn a_session_that_loses_its_last_line_reads_like_one_that_never_had_one() {
    let first = batch(
        "a",
        Route::Live,
        0,
        vec![row(1, text_message("m", "x", Role::User, "moving", None))],
        &["x", "y"],
    );
    let mut moved = first.clone();
    moved.parse[0].output.messages[0].message.session = sid("y");
    let read = |w: &TestArchive| {
        w.writer.summarize().unwrap();
        let pool = ReadPool::open(&w.archive).unwrap();
        let r = pool.reader().unwrap();
        let items = r.item_index(&sid("x")).unwrap().map(|items| items.entries);
        let state = r
            .query(
                "SELECT NOT EXISTS(SELECT 1 FROM transcript_state d WHERE d.session_pk = s.pk) AS empty
                 FROM session s WHERE s.id = 'claude-code:x'",
                &[],
            )
            .unwrap();
        (items, state)
    };
    // The line leaves: the chain is read again with the message in `y`.
    let lost = test_archive();
    let chain = lost
        .store_reading(first, Some(&SOURCE_RECORD))
        .unwrap()
        .chain;
    lost.writer.summarize().unwrap();
    let mut parse = Replacement::new().unwrap();
    let mut replacement = moved.clone();
    parse.push(replacement.parse.remove(0)).unwrap();
    lost.writer
        .replace_chain(replacement.input, chain, replacement.length, parse)
        .unwrap();
    let after_loss = read(&lost);
    // Never had one: the same reading from the start.
    let never = test_archive();
    never.store_reading(moved, Some(&SOURCE_RECORD)).unwrap();
    assert_eq!(after_loss, read(&never));
    assert_eq!(after_loss.0, Some(Vec::new()));
    assert_eq!(after_loss.1, vec![serde_json::json!({"empty": 1})]);
}
