use super::*;

pub(super) fn event(range: (u64, u64), name: &str) -> Event {
    Event {
        at_quality: polylogue_model::TimeQuality::Intrinsic,
        at_precision: Some(polylogue_model::Precision::Instant),
        at_until: None,
        session: None,
        kind: "hermes_observer".into(),
        at: Timestamp::from_unix_ms(1000),
        after: None,
        range: Some(range),
        data: serde_json::json!({"name":name,"result":null,"approved":false}),
    }
}

fn unbound(input: &str, from: u64, events: Vec<Event>) -> Batch {
    let mut b = batch(input, Route::Live, from, vec![], &[]);
    b.input.format = "hermes".into();
    b.parse[0].output.events = events.into_iter().map(Into::into).collect();
    b
}

fn send(w: &TestArchive, b: Batch) -> StoredInput {
    let bytes = match b.change {
        Change::Reparse { .. } => None,
        Change::Rewritten => Some(&[b'w'; 100][..]),
        _ => Some(&SOURCE_RECORD[..]),
    };
    let stored = w.store_reading(b, bytes).unwrap();
    assert!(w.writer.flush().unwrap().errors.is_empty());
    stored
}

fn rows(archive: &Archive) -> Vec<Json> {
    ReadPool::open(archive)
        .unwrap()
        .reader()
        .unwrap()
        .query(
            "SELECT e.id,r.id AS input,s.id AS session,(SELECT pl_text_at(pl_group_body(g.body,g.at,g.length),p.content_start+p.content_length,p.data_length) FROM content_group g WHERE g.id=p.content_group) AS data
         FROM event e JOIN event_parse p ON p.pk=e.statement_pk JOIN input_key r ON r.pk=p.input_pk
         LEFT JOIN session s ON s.pk=e.session_pk ORDER BY r.id,e.id",
            &[],
        )
        .unwrap()
}

#[test]
fn input_event_occurrences_survive_preparation_replay_restart_and_input_separation() {
    let mut w = test_archive();
    let observed = event((0, 100), "same observation");
    let stored = send(
        &w,
        unbound("a", 0, vec![observed.clone(), observed.clone()]),
    );
    let first = rows(&w.archive);
    assert_eq!(
        first.len(),
        2,
        "one frame emitted two genuinely repeated observations"
    );
    assert_ne!(first[0]["id"], first[1]["id"]);
    assert!(first.iter().all(|r| r["session"].is_null()));
    let mut replay = unbound("a", 0, vec![observed.clone(), observed.clone()]);
    replay.change = Change::Reparse {
        chain: stored.chain,
    };
    send(&w, replay);
    assert_eq!(rows(&w.archive), first);
    w.restart();
    let mut replay = unbound("a", 0, vec![observed.clone(), observed.clone()]);
    replay.change = Change::Reparse {
        chain: stored.chain,
    };
    send(&w, replay);
    assert_eq!(rows(&w.archive), first);
    send(&w, unbound("b", 0, vec![observed.clone(), observed]));
    assert_eq!(
        rows(&w.archive).len(),
        4,
        "unrelated inputs cannot coalesce observer facts"
    );
    send(
        &w,
        unbound("a", 100, vec![event((100, 200), "same observation")]),
    );
    assert_eq!(
        rows(&w.archive).len(),
        5,
        "a later record is another occurrence"
    );
    let pool = ReadPool::open(&w.archive).unwrap();
    let r = pool.reader().unwrap();
    assert_eq!(
        r.query("SELECT count(*) AS n FROM session", &[]).unwrap()[0]["n"],
        0
    );
    assert!(r.events(&sid("missing")).unwrap().is_empty());
    for row in rows(&w.archive) {
        let body: Json = serde_json::from_str(row["data"].as_str().unwrap()).unwrap();
        assert_eq!(
            body,
            serde_json::json!({"name":"same observation","result":null,"approved":false})
        );
    }
}

#[test]
fn input_events_require_record_coordinates_and_cannot_claim_after_message_association() {
    for shape in ["after", "missing_range", "empty_range", "missing_input"] {
        let w = test_archive();
        let mut invalid = event((0, 100), "private observation");
        match shape {
            "after" => invalid.after = Some(MessageId::parse("hermes:m").unwrap()),
            "missing_range" => invalid.range = None,
            "empty_range" => invalid.range = Some((1, 1)),
            _ => {}
        }
        let input = if shape == "missing_input" {
            ""
        } else {
            "invalid"
        };
        let mut reading = w
            .commit_source(unbound("invalid", 0, vec![invalid]), &SOURCE_RECORD)
            .unwrap();
        reading.input.id = input.into();
        assert!(matches!(
            w.writer.send(reading),
            Err(StoreError::Internal(_))
        ));
        assert!(w.writer.flush().unwrap().errors.is_empty());
        assert!(rows(&w.archive).is_empty());
        let pool = ReadPool::open(&w.archive).unwrap();
        let r = pool.reader().unwrap();
        assert_eq!(
            r.query("SELECT count(*) AS n FROM session", &[]).unwrap()[0]["n"],
            0
        );
    }
}

#[test]
fn input_event_identity_includes_the_stored_revision_chain() {
    let w = test_archive();
    let observed = event((0, 100), "same recorded bytes");
    send(&w, unbound("rewritten", 0, vec![observed.clone()]));
    let original = rows(&w.archive);
    let mut rewritten = unbound("rewritten", 0, vec![observed]);
    rewritten.change = Change::Rewritten;
    send(&w, rewritten);
    let after = rows(&w.archive);
    assert_eq!(
        after.len(),
        2,
        "equal offsets in different stored chains are different source occurrences"
    );
    assert!(after.iter().any(|row| row["id"] == original[0]["id"]));
    assert_ne!(after[0]["id"], after[1]["id"]);
}

/// A session's events come in display order also when two inputs state
/// them: by their time, not by the place each has in its own input.
#[test]
fn a_sessions_events_of_two_inputs_read_in_display_order() {
    let w = test_archive();
    let of_session = |at: i64, range, name: &str| Event {
        session: Some(sid("s")),
        at: Timestamp::from_unix_ms(at),
        ..event(range, name)
    };
    send(
        &w,
        unbound("b", 0, vec![of_session(3000, (0, 100), "third")]),
    );
    let first_two = vec![
        of_session(1000, (0, 50), "first"),
        of_session(2000, (50, 100), "second"),
    ];
    send(&w, unbound("a", 0, first_two));
    let events = ReadPool::open(&w.archive)
        .unwrap()
        .reader()
        .unwrap()
        .events(&sid("s"))
        .unwrap();
    let names: Vec<_> = events.iter().map(|e| e.data["name"].as_str()).collect();
    assert_eq!(names, [Some("first"), Some("second"), Some("third")]);
}
