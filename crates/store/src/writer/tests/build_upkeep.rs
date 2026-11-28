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

fn move_events(restart_after_install: bool) -> SessionEvents {
    let mut w = test_archive();
    let copy = SessionId::parse("ai-studio:content-copy").unwrap();
    let known = SessionId::parse("ai-studio:drive-file").unwrap();
    let ambiguous = SessionId::parse("ai-studio:other-file").unwrap();
    let mut input = batch("copied", Route::Capture, 0, vec![], &[]);
    input.parse[0]
        .output
        .sessions
        .push(Session::new(copy.clone(), SessionKind::Main));
    input.parse[0].output.events.push(copied_event(&copy));
    w.store_reading(input, Some(&SOURCE_RECORD)).unwrap();
    w.writer.derive().unwrap();
    if restart_after_install {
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
    w.writer.derive().unwrap();
    let released = selected(&w, &[copy.clone(), known, ambiguous]);
    let original = copied_event(&copy);
    assert_eq!(released[0].1, [(event_reference(&original), original)]);
    assert!(released[1].1.is_empty());
    assert!(released[2].1.is_empty());
    released
}

#[test]
fn installed_build_moves_copy_events_like_a_restarted_writer() {
    assert_eq!(move_events(false), move_events(true));
}

#[test]
fn rebuilding_an_aliased_session_keeps_unchanged_and_rewritten_event_ids() {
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
        vec![row(1, copied_prompt)],
        &[],
    );
    source.parse[0]
        .output
        .sessions
        .push(Session::new(copy.clone(), SessionKind::Main));
    source.parse[0].output.events.push(copied.clone());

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
    native.parse[0].output.events.push(unchanged.clone());
    let inputs = [source, native].map(|batch| {
        let chain = w
            .store_reading(batch.clone(), Some(&SOURCE_RECORD))
            .unwrap()
            .chain;
        (batch, chain)
    });
    w.writer.derive().unwrap();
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

    // Aliases require both sessions to be assembled from the loaded index.
    let w = w.reopened_without_index();
    let writer = w.writer.sender();
    let mut run = crate::index::rebuild::RebuildWorker::create(&w.archive, 0, 32 << 20).unwrap();
    for (mut input, chain) in inputs {
        let mut reading = run
            .begin(&writer, &input.input, chain, input.length)
            .unwrap();
        for part in std::mem::take(&mut input.parse) {
            crate::parse::ParseSink::part(&mut reading, part).unwrap();
        }
        crate::parse::ParseSink::end(Box::new(reading)).unwrap();
    }
    crate::fixture::rebuild_from_runs(&w.archive, &writer, run.finish().unwrap()).unwrap();
    assert_eq!(selected(&w, &sessions), before);
}
