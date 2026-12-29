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

fn walk() -> FileWalk {
    let root = |name: &str, status| RootFileCounts {
        path_bytes: format!("/{name}").into_bytes(),
        status,
        origins: vec![name.into()],
        entries: vec![],
        watch_errors: vec![],
        unrecognized_paths: Vec::new(),
        unavailable_paths: vec![],
    };
    let mut active = root("codex", Accessibility::Accessible);
    active.entries.push(PatternFileCount {
        class: Classification::Unrecognized,
        pattern: "*.unknown".into(),
        origin: None,
        reason: None,
        files: 2,
        bytes: 42,
        newest_mtime_ms: None,
    });
    FileWalk {
        version: 1,
        machine: "host".into(),
        observed_at: Timestamp::from_unix_ms(1000).unwrap(),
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
    let walk = walk();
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

#[test]
fn sources_unit_states_from_coverage() {
    let archive = WriterArchive::new();
    let pool = archive.reads().unwrap();
    let reader = pool.reader().unwrap();
    let mut walk = walk();
    walk.roots[1].status = Accessibility::Unavailable;
    walk.roots[0]
        .watch_errors
        .push("cannot watch /codex, retry at noon".to_owned());
    let rows = reader.sources(&[walk], 1_000).unwrap();
    assert_eq!(rows[0].reason.as_deref(), Some("permission_denied"));
    assert_eq!(rows[1].state, "stalled");
    assert!(rows[1].reason.as_deref().unwrap().contains("retry at noon"));
}

#[test]
fn origin_is_degraded_when_recent_captures_hold_no_messages() {
    let mut archive = WriterArchive::new();
    archive.write_session(
        polylogue_model::Session::new(sid("empty"), polylogue_model::SessionKind::Main),
        vec![],
    );
    let pool = archive.reads().unwrap();
    let rows = pool.reader().unwrap().sources(&[], 0).unwrap();
    assert_eq!(rows[0].state, "degraded");
    assert_eq!(rows[0].reason.as_deref(), Some("no_messages"));
}
