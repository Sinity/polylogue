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

fn unbound(input: &str, from: u64, events: Vec<Event>, prepared: bool) -> Batch {
    let mut b = batch(input, Route::Live, from, vec![], &[]);
    b.input.format = "hermes".into();
    b.parse[0].output.events = events.into_iter().map(Into::into).collect();
    if prepared {
        b.parse[0].prepare();
    }
    b
}

fn send(archive: &Archive, writer: &Writer, mut b: Batch) {
    let files = if matches!(b.change, Change::Reparse { .. }) {
        Vec::new()
    } else {
        // A rewrite stores other bytes: equal bytes continue the stored chain.
        let body = if matches!(b.change, Change::Rewritten) {
            [b'w'; 100]
        } else {
            SOURCE_RECORD
        };
        let (blob, file) = archive.prepare_blob(&body).unwrap();
        b.new_blob = Some(blob);
        file.into_iter().collect()
    };
    let mut stored = writer
        .store_group(vec![crate::staging::PreparedBatch { batch: b, files }])
        .unwrap();
    stored.pop().expect("one source parse").unwrap();
    assert!(writer.flush().unwrap().errors.is_empty());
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
    for prepared in [false, true] {
        let TestArchive {
            archive,
            writer,
            _dir,
            _lock,
        } = test_archive();
        let observed = event((0, 100), "same observation");
        send(
            &archive,
            &writer,
            unbound("a", 0, vec![observed.clone(), observed.clone()], prepared),
        );
        let first = rows(&archive);
        assert_eq!(
            first.len(),
            2,
            "one frame emitted two genuinely repeated observations"
        );
        assert_ne!(first[0]["id"], first[1]["id"]);
        assert!(first.iter().all(|r| r["session"].is_null()));
        let mut replay = unbound("a", 0, vec![observed.clone(), observed.clone()], prepared);
        replay.change = Change::Reparse { chain: 1 };
        send(&archive, &writer, replay);
        assert_eq!(rows(&archive), first);
        drop(writer);
        let writer = Writer::start(&archive).unwrap();
        let mut replay = unbound("a", 0, vec![observed.clone(), observed.clone()], prepared);
        replay.change = Change::Reparse { chain: 1 };
        send(&archive, &writer, replay);
        assert_eq!(rows(&archive), first);
        send(
            &archive,
            &writer,
            unbound("b", 0, vec![observed.clone(), observed], prepared),
        );
        assert_eq!(
            rows(&archive).len(),
            4,
            "unrelated inputs cannot coalesce observer facts"
        );
        send(
            &archive,
            &writer,
            unbound(
                "a",
                100,
                vec![event((100, 200), "same observation")],
                prepared,
            ),
        );
        assert_eq!(
            rows(&archive).len(),
            5,
            "a later record is another occurrence"
        );
        let pool = ReadPool::open(&archive).unwrap();
        let r = pool.reader().unwrap();
        assert_eq!(
            r.query("SELECT count(*) AS n FROM session", &[]).unwrap()[0]["n"],
            0
        );
        assert!(r.events(&sid("missing")).unwrap().is_empty());
        for row in rows(&archive) {
            let body: Json = serde_json::from_str(row["data"].as_str().unwrap()).unwrap();
            assert_eq!(
                body,
                serde_json::json!({"name":"same observation","result":null,"approved":false})
            );
        }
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
        assert!(
            w.writer
                .send(unbound(input, 0, vec![invalid], true))
                .is_err()
        );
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
    send(
        &w.archive,
        &w.writer,
        unbound("rewritten", 0, vec![observed.clone()], true),
    );
    let original = rows(&w.archive);
    let mut rewritten = unbound("rewritten", 0, vec![observed], true);
    rewritten.change = Change::Rewritten;
    send(&w.archive, &w.writer, rewritten);
    let after = rows(&w.archive);
    assert_eq!(
        after.len(),
        2,
        "equal offsets in different stored chains are different source occurrences"
    );
    assert!(after.iter().any(|row| row["id"] == original[0]["id"]));
    assert_ne!(after[0]["id"], after[1]["id"]);
}
