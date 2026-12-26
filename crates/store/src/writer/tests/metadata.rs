use super::*;

#[test]
fn corrupt_stored_session_facts_refuse_without_erasure_and_can_retry_after_repair() {
    for corrupt in ["{", "null", "{\"id\":17}"] {
        let w = test_archive();
        let mut first = batch(
            "input",
            Route::Live,
            0,
            vec![row(10, text_message("a", "s", Role::User, "kept", None))],
            &["s"],
        );
        first.parse[0].output.sessions[0].tool_version = Some("previous version".into());
        w.store_reading(first, Some(&SOURCE_RECORD)).unwrap();
        w.writer.summarize().unwrap();
        assert!(w.writer.flush().unwrap().errors.is_empty());
        let conn = crate::archive::open_write(&w.archive.index_db(), crate::archive::cache::SETUP)
            .unwrap();
        let saved: String = conn
            .query_row("SELECT session_json FROM session_parse", [], |r| r.get(0))
            .unwrap();
        conn.execute("UPDATE session_parse SET session_json=?1", [corrupt])
            .unwrap();
        let next = batch(
            "input",
            Route::Live,
            100,
            vec![row(130, text_message("b", "s", Role::User, "new", None))],
            &["s"],
        );
        let (_, next) = w.commit_reading(next, &SOURCE_RECORD).unwrap();
        assert!(
            w.store_reading(next.clone(), None).is_err(),
            "malformed stored facts must refuse, not become absent: {corrupt}"
        );
        assert!(w.writer.flush().unwrap().errors.is_empty());
        assert_eq!(
            conn.query_row("SELECT session_json FROM session_parse", [], |r| r
                .get::<_, String>(0))
                .unwrap(),
            corrupt
        );
        assert_eq!(texts(&w, "s"), ["kept"]);
        conn.execute("UPDATE session_parse SET session_json=?1", [saved])
            .unwrap();
        w.store_reading(next, None).unwrap();
        assert!(w.writer.flush().unwrap().errors.is_empty());
        assert_eq!(texts(&w, "s"), ["kept", "new"]);
        let reads = ReadPool::open(&w.archive).unwrap();
        assert_eq!(
            reads
                .reader()
                .unwrap()
                .query("SELECT harness_version FROM session", &[])
                .unwrap()[0]["harness_version"],
            "previous version"
        );
    }
}

/// Whether a response's boundary is unknown has three values: a source that
/// states it is known (false) is read back as stating that, not as silent,
/// alone and after a route that is silent about it joins the message.
#[test]
fn a_stated_known_response_boundary_is_read_back_as_stated() {
    let w = test_archive();
    let stated = |id: &str, value: Option<bool>| {
        let mut message = text_message(id, "s", Role::Assistant, id, Some("end_turn"));
        message.production.response_boundary_unknown = value;
        message
    };
    w.store_reading(
        batch(
            "live",
            Route::Live,
            0,
            vec![
                row(10, stated("known", Some(false))),
                row(20, stated("unknown", Some(true))),
                row(30, stated("silent", None)),
            ],
            &["s"],
        ),
        Some(&SOURCE_RECORD),
    )
    .unwrap();
    let boundaries = |w: &TestArchive| -> Vec<Option<bool>> {
        assert!(w.writer.flush().unwrap().errors.is_empty());
        let pool = ReadPool::open(&w.archive).unwrap();
        pool.reader()
            .unwrap()
            .messages(&sid("s"), false)
            .unwrap()
            .iter()
            .map(|message| message.production.response_boundary_unknown)
            .collect()
    };
    assert_eq!(boundaries(&w), [Some(false), Some(true), None]);
    // A capture of the same messages says nothing about their boundaries.
    w.store_reading(
        batch(
            "capture",
            Route::Capture,
            0,
            vec![
                row(10, stated("known", None)),
                row(20, stated("unknown", None)),
                row(30, stated("silent", None)),
            ],
            &["s"],
        ),
        Some(&[b'e'; 100]),
    )
    .unwrap();
    assert_eq!(boundaries(&w), [Some(false), Some(true), None]);
}

#[test]
fn restating_a_title_index_advances_source_commits_but_only_summarizes_changes() {
    let w = test_archive();
    let names = (0..600).map(|i| format!("thread-{i}")).collect::<Vec<_>>();
    let ids = names.iter().map(String::as_str).collect::<Vec<_>>();
    let mut first = batch("titles", Route::Live, 0, vec![], &ids);
    for session in &mut first.parse[0].output.sessions {
        session.offer_title("original", TitleSource::Generated);
    }
    let mut next = batch(
        "titles",
        Route::Live,
        100,
        vec![row(
            120,
            text_message("new", ids[1], Role::User, "appended", None),
        )],
        &ids,
    );
    next.parse[0]
        .output
        .sessions
        .clone_from(&first.parse[0].output.sessions);
    next.parse[0].output.sessions[0].offer_title("renamed", TitleSource::Generated);

    w.store_reading(first, Some(&SOURCE_RECORD)).unwrap();
    w.writer.summarize().unwrap();
    let pool = w.reads().unwrap();
    let commit = || {
        pool.reader()
            .unwrap()
            .session_commit(&sid(ids[2]))
            .unwrap()
            .unwrap()
    };
    let prior = commit();
    let index = crate::archive::open_read(&w.archive.index_db()).unwrap();
    let latest = || {
        index
            .query_row("SELECT max(summary_commit_number) FROM session", [], |r| {
                r.get::<_, i64>(0)
            })
            .unwrap()
    };
    let before = latest();
    w.store_reading(next, Some(&[b'n'; 100])).unwrap();
    w.writer.summarize().unwrap();
    assert!(commit() > prior);
    let changed = index
        .query_row(
            "SELECT count(*) FROM session WHERE summary_commit_number > ?1",
            [before],
            |r| r.get::<_, i64>(0),
        )
        .unwrap();
    assert_eq!(changed, 2);
    assert_eq!(texts(&w, ids[1]), ["appended"]);
    let reader = pool.reader().unwrap();
    for (id, expected) in [(ids[0], "renamed"), (ids[2], "original")] {
        assert_eq!(
            reader
                .session(&sid(id))
                .unwrap()
                .unwrap()
                .title
                .unwrap()
                .text,
            expected
        );
    }
}
