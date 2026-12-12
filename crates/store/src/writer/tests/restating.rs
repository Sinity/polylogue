use super::*;

fn restating(input: &str, at: u64, texts: &[(&str, &str)]) -> Batch {
    let rows = texts
        .iter()
        .map(|(id, text)| MessageRow {
            response: None,
            page_text: false,
            id_kind: polylogue_model::IdKind::Native,
            offset: at,
            end: at + 100,
            message: text_message(id, "s", Role::User, text, None),
            attributes: Default::default(),
        })
        .collect();
    let mut b = batch(input, Route::Live, at, rows, &["s"]);
    b.parse[0].repeats_whole_conversations = true;
    b.parse[0].at_end = true;
    b
}
fn read(w: &TestArchive) -> Vec<String> {
    let pool = ReadPool::open(&w.archive).unwrap();
    pool.reader()
        .unwrap()
        .messages(&sid("s"), false)
        .unwrap()
        .iter()
        .flat_map(|m| {
            m.blocks
                .iter()
                .filter_map(|b| b.text().map(ToOwned::to_owned))
        })
        .collect()
}

fn active(w: &TestArchive) -> Vec<Json> {
    let pool = ReadPool::open(&w.archive).unwrap();
    pool.reader()
        .unwrap()
        .query("SELECT id FROM message WHERE on_active_path=1", &[])
        .unwrap()
}

#[test]
fn a_replaced_chain_recomputes_only_the_marks_its_changes_affect() {
    let w = test_archive();
    let mut messages = restating("messages", 0, &[("a", "A"), ("b", "B"), ("c", "C")]);
    messages.parse[0].output.messages[1].message.parent =
        Some(MessageId::parse("claude-code:a").unwrap());
    let stored_messages = w
        .store_reading(messages.clone(), Some(&SOURCE_RECORD))
        .unwrap();

    let mut hooks = batch("hooks", Route::Recorded, 0, vec![], &[]);
    hooks.input.format = "hook-spool".into();
    let stored_hooks = w
        .store_reading(hooks.clone(), Some(&SOURCE_RECORD))
        .unwrap();
    let event = |kind: &str, after: Option<&str>, at| polylogue_model::Event {
        at_quality: polylogue_model::TimeQuality::Intrinsic,
        at_precision: Some(polylogue_model::Precision::Instant),
        at_until: None,
        session: Some(sid("s")),
        kind: kind.into(),
        at: Timestamp::from_unix_ms(at),
        after: after.map(|id| MessageId::parse(id).unwrap()),
        range: Some((0, 100)),
        data: Json::Null,
    };
    let marker = event("active_leaf", Some("claude-code:b"), 1);
    let replace = |batch: &Batch, chain| {
        let mut replacement = Replacement::new().unwrap();
        replacement.push(&mut batch.parse[0].clone()).unwrap();
        w.writer
            .replace_chain(batch.input.clone(), chain, batch.length, replacement)
            .unwrap();
        w.writer.summarize().unwrap();
    };
    hooks.parse[0].output.events = vec![marker.clone(), event("hook_run", None, 2)]
        .into_iter()
        .map(Into::into)
        .collect();
    replace(&hooks, stored_hooks.chain);

    let conn = rusqlite::Connection::open(w.archive.index_db()).unwrap();
    let path = || {
        conn.prepare("SELECT on_active_path FROM message ORDER BY id")
            .unwrap()
            .query_map([], |row| row.get::<_, Option<i64>>(0))
            .unwrap()
            .collect::<rusqlite::Result<Vec<_>>>()
            .unwrap()
    };
    assert_eq!(path(), [Some(1), Some(1), Some(0)]);
    conn.execute_batch(
        "CREATE TABLE recomputed_marks(name TEXT NOT NULL);
         CREATE TRIGGER inserted_mark AFTER INSERT ON summary_state
         WHEN new.name IN ('duplicates','active_path') BEGIN
           INSERT INTO recomputed_marks(name) VALUES (new.name);
         END;
         CREATE TRIGGER updated_mark AFTER UPDATE OF version ON summary_state
         WHEN new.name IN ('duplicates','active_path') BEGIN
           INSERT INTO recomputed_marks(name) VALUES (new.name);
         END;",
    )
    .unwrap();

    hooks.parse[0].output.events[1] = event("hook_run", None, 3).into();
    replace(&hooks, stored_hooks.chain);
    assert_eq!(
        conn.query_row("SELECT at FROM event WHERE kind='hook_run'", [], |row| row
            .get::<_, i64>(
            0
        ))
        .unwrap(),
        3
    );
    assert_eq!(
        conn.query_row("SELECT count(*) FROM recomputed_marks", [], |row| row
            .get::<_, i64>(0))
            .unwrap(),
        // A hook timestamp affects neither repeated messages nor the path.
        0
    );
    assert_eq!(path(), [Some(1), Some(1), Some(0)]);

    hooks.parse[0].output.events.remove(0);
    replace(&hooks, stored_hooks.chain);
    assert_eq!(path(), [None, None, None]);
    assert_eq!(
        conn.query_row(
            "SELECT count(*) FROM recomputed_marks WHERE name = 'active_path'",
            [],
            |row| row.get::<_, i64>(0)
        )
        .unwrap(),
        1
    );
    assert_eq!(
        conn.query_row(
            "SELECT count(*) FROM recomputed_marks WHERE name='duplicates'",
            [],
            |row| row.get::<_, i64>(0)
        )
        .unwrap(),
        0
    );

    hooks.parse[0].output.push_event(marker);
    replace(&hooks, stored_hooks.chain);
    assert_eq!(path(), [Some(1), Some(1), Some(0)]);
    messages.parse[0].output.messages[0].message.parent =
        Some(MessageId::parse("claude-code:c").unwrap());
    replace(&messages, stored_messages.chain);
    assert_eq!(path(), [Some(1), Some(1), Some(1)]);
}

// A complete reparse orders its collected observations by their source records.
fn replace_observations(w: &TestArchive, observations: &std::collections::BTreeMap<u64, Batch>) {
    let mut replacement = Replacement::new().unwrap();
    for mut b in observations.values().cloned() {
        replacement.push(&mut b.parse[0]).unwrap();
    }
    w.writer
        .replace_chain(
            InputKey {
                id: "a".into(),
                format: "claude-code".into(),
                route: polylogue_model::Route::Live,
            },
            1,
            300,
            replacement,
        )
        .unwrap();
}

#[test]
fn repeated_active_leaf_uses_record_order_in_both_replay_orders() {
    for reverse in [false, true] {
        let w = test_archive();
        let mut seed = batch("a", Route::Live, 0, vec![], &[]);
        seed.length = 300;
        seed.parse.clear();
        w.store_reading(seed, Some(&[b'r'; 300])).unwrap();
        w.writer.flush().unwrap();
        let mut observations = Vec::new();
        for (at, leaf) in [(0, "a"), (100, "b"), (200, "a")] {
            let mut b = restating("a", at, &[("a", "A"), ("b", "B")]);
            b.change = Change::Reparse { chain: 1 };
            b.length = 300;
            b.parse[0].output.push_event(polylogue_model::Event {
                at_quality: polylogue_model::TimeQuality::Unknown,
                at_precision: None,
                at_until: None,
                session: Some(sid("s")),
                kind: "active_leaf".into(),
                at: None,
                after: Some(MessageId::parse(&format!("claude-code:{leaf}")).unwrap()),
                range: None,
                data: Json::Null,
            });
            observations.push(b);
        }
        if reverse {
            observations.reverse();
        }
        let mut received = std::collections::BTreeMap::new();
        for (index, b) in observations.into_iter().enumerate() {
            if reverse {
                received.insert(b.parse[0].start, b);
            } else {
                w.writer.send(b).unwrap();
                w.writer.summarize().unwrap();
                let expected = ["claude-code:a", "claude-code:b", "claude-code:a"][index];
                assert_eq!(
                    active(&w),
                    [serde_json::json!({"id": expected})],
                    "observation {index}"
                );
            }
        }
        if reverse {
            replace_observations(&w, &received);
            w.writer.summarize().unwrap();
        }
        assert_eq!(
            active(&w),
            [serde_json::json!({"id": "claude-code:a"})],
            "reverse replay: {reverse}"
        );
    }
}

#[test]
fn active_leaf_across_inputs_uses_known_time_and_stable_content_ties() {
    for timed in [false, true] {
        let mut forward = None;
        for reverse in [false, true] {
            let w = test_archive();
            let mut observations = [("a", "a", 200), ("z", "b", 100)];
            if reverse {
                observations.reverse();
            }
            for (input, leaf, at) in observations {
                let mut b = restating(input, 0, &[("a", "A"), ("b", "B")]);
                b.parse[0].output.push_event(polylogue_model::Event {
                    at_quality: if timed {
                        polylogue_model::TimeQuality::Intrinsic
                    } else {
                        polylogue_model::TimeQuality::Unknown
                    },
                    at_precision: timed.then_some(polylogue_model::Precision::Instant),
                    at_until: None,
                    session: Some(sid("s")),
                    kind: "active_leaf".into(),
                    at: timed.then(|| Timestamp::from_unix_ms(at).unwrap()),
                    after: Some(MessageId::parse(&format!("claude-code:{leaf}")).unwrap()),
                    range: None,
                    data: Json::Null,
                });
                w.store_reading(b, Some(&SOURCE_RECORD)).unwrap();
            }
            w.writer.summarize().unwrap();
            let selected = active(&w);
            assert_eq!(selected.len(), 1);
            if timed {
                assert_eq!(selected, [serde_json::json!({"id": "claude-code:a"})]);
            }
            if let Some(expected) = &forward {
                assert_eq!(&selected, expected, "timed: {timed}");
            } else {
                forward = Some(selected);
            }
        }
    }
}

#[test]
fn empty_and_nonempty_path_markers_replace_each_other_in_both_replay_orders() {
    for last_empty in [false, true] {
        for reverse in [false, true] {
            let w = test_archive();
            let mut seed = batch("a", Route::Live, 0, vec![], &[]);
            seed.length = 300;
            seed.parse.clear();
            w.store_reading(seed, Some(&[b'r'; 300])).unwrap();
            w.writer.flush().unwrap();
            let mut observations = Vec::new();
            for (at, empty) in [(0, last_empty), (100, !last_empty), (200, last_empty)] {
                let mut b = restating("a", at, &[("a", "A"), ("b", "B")]);
                b.change = Change::Reparse { chain: 1 };
                b.length = 300;
                b.parse[0].output.push_event(polylogue_model::Event {
                    at_quality: polylogue_model::TimeQuality::Unknown,
                    at_precision: None,
                    at_until: None,
                    session: Some(sid("s")),
                    kind: if empty {
                        "active_path_empty"
                    } else {
                        "active_leaf"
                    }
                    .into(),
                    at: None,
                    after: (!empty).then(|| MessageId::parse("claude-code:a").unwrap()),
                    range: None,
                    data: Json::Null,
                });
                observations.push(b);
            }
            if reverse {
                observations.reverse();
            }
            let mut received = std::collections::BTreeMap::new();
            for b in observations {
                if reverse {
                    received.insert(b.parse[0].start, b);
                } else {
                    w.writer.send(b).unwrap();
                    w.writer.summarize().unwrap();
                }
            }
            if reverse {
                replace_observations(&w, &received);
                w.writer.summarize().unwrap();
            }
            let pool = ReadPool::open(&w.archive).unwrap();
            let reader = pool.reader().unwrap();
            let rows = reader
                .query("SELECT id,on_active_path FROM message ORDER BY id", &[])
                .unwrap();
            assert_eq!(
                rows,
                vec![
                    serde_json::json!({"id":"claude-code:a","on_active_path":if last_empty {0}else{1}}),
                    serde_json::json!({"id":"claude-code:b","on_active_path":0})
                ],
                "empty:{last_empty}, reverse:{reverse}"
            );
            assert_eq!(read(&w), ["A", "B"]);
        }
    }
}

#[test]
fn absent_or_malformed_leaf_is_unknown_and_rule_upgrade_rederives_an_empty_path() {
    for invalid in [
        None,
        Some(("active_leaf", None)),
        Some(("active_path_empty", Some("a"))),
    ] {
        let w = test_archive();
        let mut b = restating("a", 0, &[("a", "A")]);
        if let Some((kind, after)) = invalid {
            b.parse[0].output.push_event(polylogue_model::Event {
                at_quality: polylogue_model::TimeQuality::Unknown,
                at_precision: None,
                at_until: None,
                session: Some(sid("s")),
                kind: kind.into(),
                at: None,
                after: after.map(|id| MessageId::parse(&format!("claude-code:{id}")).unwrap()),
                range: None,
                data: Json::Null,
            });
        }
        w.store_reading(b, Some(&SOURCE_RECORD)).unwrap();
        w.writer.summarize().unwrap();
        let pool = ReadPool::open(&w.archive).unwrap();
        let activity = || {
            pool.reader()
                .unwrap()
                .query("SELECT on_active_path FROM message", &[])
                .unwrap()[0]["on_active_path"]
                .clone()
        };
        assert!(activity().is_null());
        let mut b = restating("a", 100, &[("a", "A")]);
        b.parse[0].output.push_event(polylogue_model::Event {
            at_quality: polylogue_model::TimeQuality::Unknown,
            at_precision: None,
            at_until: None,
            session: Some(sid("s")),
            kind: "active_path_empty".into(),
            at: None,
            after: None,
            range: None,
            data: Json::Null,
        });
        w.store_reading(b, Some(&SOURCE_RECORD)).unwrap();
        w.writer.summarize().unwrap();
        assert_eq!(activity(), 0);
        let conn = rusqlite::Connection::open(w.archive.index_db()).unwrap();
        // As after a rule change: the last pass derived at the earlier version.
        conn.execute_batch("UPDATE message SET on_active_path=NULL; UPDATE summary_state SET version='6' WHERE name='active_path'; UPDATE meta SET value=json_set(value,'$.active_path','6') WHERE key='summary_versions';").unwrap();
        w.writer.summarize().unwrap();
        assert_eq!(activity(), 0);
        assert_eq!(
            pool.reader()
                .unwrap()
                .query(
                    "SELECT version FROM summary_state WHERE name='active_path'",
                    &[]
                )
                .unwrap()[0]["version"],
            "7"
        );
    }
}

#[test]
fn empty_path_uses_the_same_cross_input_marker_order_as_an_active_leaf() {
    for timed in [false, true] {
        let mut forward = None;
        for reverse in [false, true] {
            let w = test_archive();
            let mut inputs = [("empty", true, 200), ("leaf", false, 100)];
            if reverse {
                inputs.reverse();
            }
            for (input, empty, at) in inputs {
                let mut b = restating(input, 0, &[("a", "A")]);
                b.parse[0].output.push_event(polylogue_model::Event {
                    at_quality: if timed {
                        polylogue_model::TimeQuality::Intrinsic
                    } else {
                        polylogue_model::TimeQuality::Unknown
                    },
                    at_precision: timed.then_some(polylogue_model::Precision::Instant),
                    at_until: None,
                    session: Some(sid("s")),
                    kind: if empty {
                        "active_path_empty"
                    } else {
                        "active_leaf"
                    }
                    .into(),
                    at: timed.then(|| Timestamp::from_unix_ms(at).unwrap()),
                    after: (!empty).then(|| MessageId::parse("claude-code:a").unwrap()),
                    range: None,
                    data: Json::Null,
                });
                w.store_reading(b, Some(&SOURCE_RECORD)).unwrap();
            }
            w.writer.summarize().unwrap();
            let pool = ReadPool::open(&w.archive).unwrap();
            let value = pool
                .reader()
                .unwrap()
                .query("SELECT on_active_path FROM message", &[])
                .unwrap()[0]["on_active_path"]
                .clone();
            if timed {
                assert_eq!(value, 0);
            }
            if let Some(expected) = &forward {
                assert_eq!(&value, expected);
            } else {
                forward = Some(value);
            }
        }
    }
}

#[test]
fn a_later_restating_record_replaces_the_earlier_version_and_keeps_absent_messages() {
    let w = test_archive();
    w.store_reading(
        restating("a", 0, &[("a", "old A"), ("b", "old B")]),
        Some(&SOURCE_RECORD),
    )
    .unwrap();
    w.store_reading(restating("a", 100, &[("b", "new B")]), Some(&SOURCE_RECORD))
        .unwrap();
    w.writer.flush().unwrap();
    assert_eq!(read(&w), ["old A", "new B"]);
    // A later observation may carry earlier content again.
    w.store_reading(restating("a", 200, &[("b", "old B")]), Some(&SOURCE_RECORD))
        .unwrap();
    w.writer.flush().unwrap();
    assert_eq!(read(&w), ["old A", "old B"]);
}

/// A replacement dropped without its end discards its parts: the writer
/// never hears of it and the chain keeps what it had.
#[test]
fn a_replacement_dropped_without_its_end_changes_nothing() {
    let w = test_archive();
    let mut seed = batch("a", Route::Live, 0, vec![], &[]);
    seed.length = 300;
    seed.parse.clear();
    w.store_reading(seed, Some(&[b'r'; 300])).unwrap();
    w.writer.flush().unwrap();
    let input = InputKey {
        id: "a".into(),
        format: "claude-code".into(),
        route: polylogue_model::Route::Live,
    };
    let (mut replacement, committed) = Replacement::of(&w.writer.sender(), input, 1, 300).unwrap();
    let mut b = restating("a", 0, &[("a", "A")]);
    replacement.part(b.parse.remove(0)).unwrap();
    drop(replacement);
    assert!(committed.recv().is_err());
    w.writer.flush().unwrap();
    assert!(active(&w).is_empty());
}
