use super::*;
use crate::fixture::options::query_options;
use crate::fixture::writer::{SourceStep, WriterArchive, seen, sid};
use polylogue_model::capture::{Accessibility, PatternFileCount, RootFileCounts};

fn store(archive: &WriterArchive, origin: &str, at: i64, from: u64) {
    archive.store_step(SourceStep {
        input: origin,
        format: origin,
        change: if from == 0 {
            crate::Change::First
        } else {
            crate::Change::Appended { from }
        },
        observation: Some(seen("host", &format!("/{origin}/input"), at)),
        bytes: b"{}\n",
        length: from + 3,
    });
}

fn walk(at: i64) -> FileWalk {
    let root = |name: &str, status| RootFileCounts {
        path_bytes: format!("/{name}").into_bytes(),
        status,
        origins: vec![name.into()],
        entries: vec![],
        watch_errors: vec![],
        unstored: 0,
        unavailable_paths: vec![],
    };
    let mut active = root("codex", Accessibility::Accessible);
    active.entries.push(PatternFileCount {
        class: Classification::Unrecognized,
        pattern: "*.unknown".into(),
        origin: None,
        reason: None,
        example: Some("a.unknown".into()),
        files: 2,
        bytes: 42,
        newest_mtime_ms: None,
    });
    FileWalk {
        version: 1,
        machine: "host".into(),
        observed_at: Timestamp::from_unix_ms(at).unwrap(),
        roots: vec![
            active,
            root("claude-code", Accessibility::Accessible),
            root("gemini-cli", Accessibility::Absent),
        ],
    }
}

#[test]
fn status_and_sources_unit_agree_per_origin() {
    let archive = WriterArchive::new();
    let options = query_options("2026-01-01T10:00:00Z", "UTC", 0, &[]);
    let now = options.clock.now.as_millisecond();
    let program = crate::query::compile("sources", &options).unwrap();
    let walk = walk(now - 1);
    crate::run_state::record_walk(&archive.archive.paths().run_state(), &walk).unwrap();
    store(&archive, "claude-code", now - 7_200_000, 0);
    store(&archive, "codex", now - 1, 0);
    let pool = archive.reads().unwrap();
    let check = |updated: bool| {
        let reader = pool.reader().unwrap();
        let status = reader.sources(std::slice::from_ref(&walk), now).unwrap();
        let rows = reader.query_rows(&program).unwrap();
        assert_eq!(rows.len(), 3);
        assert_eq!(rows.len(), status.len());
        for (row, source) in rows.iter().zip(&status) {
            assert_eq!(row["name"], source.origin);
            assert_eq!(row["state"], source.state);
            assert_eq!(row["reason"], serde_json::json!(source.reason));
            assert_eq!(row["files"], source.files);
            assert_eq!(row["bytes"], source.bytes);
            assert_eq!(
                row["newest"],
                serde_json::json!(source.newest.map(|t| t.unix_ms()))
            );
            assert_eq!(row["unrecognized"], source.unrecognized);
            assert_eq!(row["failed"], source.failed);
        }
        assert_eq!(status[0].state, if updated { "capturing" } else { "quiet" });
        assert_eq!(status[0].bytes, if updated { 6 } else { 3 });
        assert_eq!(status[1].state, "capturing");
        assert_eq!(status[1].newest.unwrap().unix_ms(), now - 60_000);
        assert_eq!(status[1].unrecognized, 2);
        assert_eq!(status[2].state, "unavailable");
        assert_eq!(status[2].reason.as_deref(), Some("not_present"));
    };
    check(false);
    store(&archive, "claude-code", now, 3);
    check(true);
}

fn rows(archive: &WriterArchive, walk: FileWalk, now: i64) -> Vec<OriginSessions> {
    let pool = archive.reads().unwrap();
    pool.reader().unwrap().sources(&[walk], now).unwrap()
}

#[test]
fn a_source_that_is_not_looked_at_or_only_in_part_says_so() {
    let archive = WriterArchive::new();
    let mut walk = walk(1_000);
    walk.roots[1].status = Accessibility::Unavailable;
    walk.roots[0]
        .watch_errors
        .push("cannot watch /codex, retry at noon".to_owned());
    let shown = |walk: FileWalk, now| -> Vec<(String, Option<String>)> {
        let rows = rows(&archive, walk, now);
        rows.into_iter().map(|r| (r.state, r.reason)).collect()
    };
    let states = shown(walk.clone(), 1_000);
    assert_eq!(states[0].1.as_deref(), Some("unreadable"));
    assert_eq!(states[1].0, "degraded");
    assert!(states[1].1.as_deref().unwrap().contains("retry at noon"));
    // Nothing walked for a quarter of an hour: what it last found is old.
    assert!(
        shown(walk, 901_001)
            .iter()
            .all(|row| *row == ("stalled".into(), Some("not_walked".into())))
    );
}

#[test]
fn a_failed_file_is_counted_beside_an_origin_that_captures() {
    let mut archive = WriterArchive::new();
    archive.write(
        "read",
        crate::fixture::writer::prose("read", 1, 1_000, "found"),
    );
    let mut walk = walk(60_000);
    walk.roots[1].unstored = 2;
    let row = &rows(&archive, walk, 60_000)[0];
    assert_eq!((row.origin.as_str(), row.failed), ("claude-code", 2));
    assert_eq!(row.state, "capturing");
}

#[test]
fn an_origin_without_messages_is_degraded_but_not_by_one_empty_session() {
    let mut archive = WriterArchive::new();
    archive.write_session(
        polylogue_model::Session::new(sid("empty"), polylogue_model::SessionKind::Main),
        vec![],
    );
    let walked = || {
        let mut walk = walk(60_000);
        walk.roots.remove(0);
        walk
    };
    assert_eq!(rows(&archive, walked(), 60_000)[0].state, "capturing");
    crate::archive::open_write(&archive.archive.index_db(), 1)
        .unwrap()
        .execute("UPDATE parse_state SET unreadable = 3", [])
        .unwrap();
    let row = &rows(&archive, walked(), 60_000)[0];
    assert_eq!(row.state, "degraded");
    assert_eq!(row.reason.as_deref(), Some("no_messages"));
    // Five empty sessions in a row, though no record was refused.
    let mut archive = WriterArchive::new();
    for n in 0..5 {
        assert_eq!(rows(&archive, walked(), 60_000)[0].reason, None, "{n}");
        archive.write_session(
            polylogue_model::Session::new(
                sid(&format!("empty-{n}")),
                polylogue_model::SessionKind::Main,
            ),
            vec![],
        );
    }
    let row = &rows(&archive, walked(), 60_000)[0];
    assert_eq!(row.reason.as_deref(), Some("no_messages"));
    // The same five declarations from a single export count as one input.
    let db = crate::archive::open_write(&archive.archive.index_db(), 1).unwrap();
    let moved = db
        .execute(
            "UPDATE session_parse SET input_pk=(SELECT min(input_pk) FROM session_parse)",
            [],
        )
        .unwrap();
    assert_eq!(moved, 5);
    assert_eq!(rows(&archive, walked(), 60_000)[0].reason, None);
    db.execute("UPDATE parse_state SET unreadable=1 WHERE input_pk=(SELECT min(input_pk) FROM session_parse)", []).unwrap();
    assert_eq!(
        rows(&archive, walked(), 60_000)[0].reason.as_deref(),
        Some("no_messages")
    );
}

#[test]
fn metadata_about_other_origins_cannot_trigger_a_missing_message_warning() {
    let mut archive = WriterArchive::new();
    for n in 0..8 {
        archive.write_session(
            polylogue_model::Session::new(
                sid(&format!("other-{n}")),
                polylogue_model::SessionKind::Main,
            ),
            vec![],
        );
    }
    let db = crate::archive::open_write(&archive.archive.index_db(), 1).unwrap();
    db.execute_batch(
        "UPDATE catch_up_order SET format='codex';
        UPDATE parse_state SET unreadable=1",
    )
    .unwrap();
    let result = rows(&archive, walk(60_000), 60_000);
    let metadata = result.iter().find(|r| r.origin == "codex").unwrap();
    assert_eq!(metadata.sessions, 0);
    assert_eq!(metadata.reason, None);
}
