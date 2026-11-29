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
        w.writer.derive().unwrap();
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
        assert!(
            w.store_reading(next.clone(), Some(&SOURCE_RECORD)).is_err(),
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
        w.store_reading(next, Some(&SOURCE_RECORD)).unwrap();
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
