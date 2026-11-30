use super::*;
use polylogue_store::fixture::{Fixture, SessionFacts};

fn lines(mut file: File) -> Vec<Value> {
    use std::io::Read;
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes).unwrap();
    command_surface::SseDecoder::new()
        .push(&bytes)
        .unwrap()
        .into_iter()
        .map(|frame| serde_json::from_str(&frame.data).unwrap())
        .collect()
}

/// Sets the index's and authored.db's commit numbers.
fn fixture_counters(fixture: &Fixture, index: i64, authored: i64) {
    for (path, counter) in [
        (fixture.archive.paths.index_db(), index),
        (fixture.archive.paths.authored_db(), authored),
    ] {
        rusqlite::Connection::open(path).unwrap().execute("INSERT INTO meta VALUES ('commit_number',?1) ON CONFLICT(key) DO UPDATE SET value=excluded.value",[counter.to_string()]).unwrap();
    }
}

fn batch(fixture: &Fixture, since: Option<&str>) -> Vec<Value> {
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    lines(prepare(&reader, since, 0, tempfile::tempfile().unwrap()).unwrap())
}

#[test]
fn replacement_delivers_every_reference_and_policy_before_its_only_new_checkpoint() {
    let dir = tempfile::tempdir().unwrap();
    let mut fixture = Fixture::new(&dir.path().join("archive")).unwrap();
    for n in 0..300 {
        fixture
            .session(SessionFacts {
                id: &format!("test:{n:03}"),
                ..Default::default()
            })
            .unwrap();
    }
    fixture
        .note("note", None, Some("synthetic note"), "session:test:000")
        .unwrap();
    fixture_counters(&fixture, 1, 3);
    let result = batch(&fixture, Some("old-generation:8:9:9:9"));
    assert_eq!(result[0]["type"], "begin");
    assert_eq!(result[0]["index_instance_changed"], true);
    assert_eq!(result[0]["replacement"], true);
    assert_eq!(result.last().unwrap()["type"], "complete");
    assert_eq!(result.last().unwrap()["count"], 301);
    assert_eq!(result.len(), 303);
    let target = fixture
        .reads()
        .unwrap()
        .reader()
        .unwrap()
        .read_position()
        .unwrap();
    assert_eq!((target.index, target.authored), (1, 3), "{target}");
    assert_eq!(result.last().unwrap()["position"], target.to_string());
    let events = &result[1..result.len() - 1];
    assert!(
        events
            .iter()
            .all(|line| line["position"] == "old-generation:8:9:9:9")
    );
    assert_eq!(
        events
            .iter()
            .filter(|line| line["component"] == "index")
            .count(),
        300
    );
    let archive: Vec<_> = events
        .iter()
        .filter(|line| line["component"] == "archive")
        .collect();
    assert_eq!(
        archive
            .iter()
            .map(|line| line["change"]["seq"].as_u64().unwrap())
            .collect::<Vec<_>>(),
        vec![1]
    );
}

#[test]
fn an_output_failure_never_returns_a_deliverable_file() {
    let dir = tempfile::tempdir().unwrap();
    let fixture = Fixture::new(&dir.path().join("archive")).unwrap();
    let pool = fixture.reads().unwrap();
    // A read-only file fails the first write (the begin line), never delivery.
    let path = dir.path().join("read-only");
    std::fs::write(&path, []).unwrap();
    assert_eq!(
        prepare(&pool.reader().unwrap(), None, 0, File::open(path).unwrap())
            .unwrap_err()
            .code(),
        "io"
    );
}

#[test]
fn delta_uses_both_counters_keeps_peers_and_repeats_a_completed_checkpoint_idempotently() {
    use polylogue_model::{Output, Session, SessionKind};
    use polylogue_store::fixture::writer::{WriterArchive, sid};
    let mut fixture = WriterArchive::new();
    let reads = polylogue_store::ReadPool::open(&fixture.archive).unwrap();
    let initial = reads.reader().unwrap().read_position().unwrap().to_string();
    fixture.write_output(
        "group",
        "claude-code",
        "/synthetic",
        Output {
            sessions: ["a", "b", "c"]
                .iter()
                .map(|id| Session::new(sid(id), SessionKind::Main))
                .collect(),
            ..Default::default()
        },
        3,
    );
    let reader = reads.reader().unwrap();
    let result = lines(prepare(&reader, Some(&initial), 0, tempfile::tempfile().unwrap()).unwrap());
    assert_eq!(result[0]["replacement"], false);
    assert_eq!(result.last().unwrap()["count"], 3);
    let events = &result[1..result.len() - 1];
    assert_eq!(events.len(), 3);
    assert!(events.iter().all(|line| line["position"] == initial));
    assert!(
        events
            .iter()
            .all(|line| line["change"]["seq"] == events[0]["change"]["seq"])
    );
    let completed = result.last().unwrap()["position"]
        .as_str()
        .unwrap()
        .to_owned();
    assert_eq!(completed, reader.read_position().unwrap().to_string());
    drop(reader);
    let reader = reads.reader().unwrap();
    let repeated =
        lines(prepare(&reader, Some(&completed), 0, tempfile::tempfile().unwrap()).unwrap());
    assert_eq!(repeated.len(), 2);
    assert_eq!(repeated[1]["count"], 0);
    assert_eq!(repeated[1]["position"], completed);
    let target = reader.read_position().unwrap();
    let future = polylogue_model::ReadPosition {
        index: target.index + 1,
        ..target.clone()
    }
    .to_string();
    assert_eq!(
        prepare(&reader, Some(&future), 0, tempfile::tempfile().unwrap())
            .unwrap_err()
            .code(),
        "bad_request"
    );
    assert_eq!(
        prepare(
            &reader,
            Some("not-a-position"),
            0,
            tempfile::tempfile().unwrap()
        )
        .unwrap_err()
        .code(),
        "bad_value"
    );
}

#[test]
fn archive_counter_peers_arrive_in_local_order_without_cross_component_clock_claims() {
    let dir = tempfile::tempdir().unwrap();
    let fixture = Fixture::new(&dir.path().join("archive")).unwrap();
    let initial = batch(&fixture, None).last().unwrap()["position"]
        .as_str()
        .unwrap()
        .to_owned();
    // A synthetic archive transaction with two annotations sharing one counter.
    let mut db = rusqlite::Connection::open(fixture.archive.paths.authored_db()).unwrap();
    let tx = db.transaction().unwrap();
    for id in ["a", "b"] {
        tx.execute("INSERT INTO annotation(id,root,kind,value,author,via,machine,created_at,commit_number) VALUES (?1,?1,'note',json_quote('synthetic'),'operator','cli','test',0,1)",[id]).unwrap();
    }
    tx.execute(
        "INSERT INTO meta VALUES ('commit_number','1') ON CONFLICT(key) DO UPDATE SET value='1'",
        [],
    )
    .unwrap();
    tx.commit().unwrap();
    let result = batch(&fixture, Some(&initial));
    assert_eq!(result.last().unwrap()["count"], 2);
    // Equal counters, so the fixed query's `sort by seq, kind, ref` orders
    // the two lines by ref.
    let refs: Vec<&str> = result[1..3]
        .iter()
        .map(|line| line["change"]["ref"].as_str().unwrap())
        .collect();
    assert!(refs[0] < refs[1], "{refs:?}");
    assert!(
        result[1..3]
            .iter()
            .all(|line| line["component"] == "archive"
                && line["position"] == initial
                && line["change"]["seq"] == 1)
    );
    let next = result.last().unwrap()["position"].as_str().unwrap();
    assert_eq!(batch(&fixture, Some(next)).last().unwrap()["count"], 0);
}

fn prepare(
    reader: &Reader<'_>,
    since: Option<&str>,
    now: i64,
    file: File,
) -> Result<File, Failure> {
    prepare_with(
        reader,
        since,
        &query_language::time::Clock::new(
            jiff::Timestamp::from_millisecond(now).unwrap(),
            query_language::time::DaySetting::new(
                jiff::tz::TimeZone::get("Etc/UTC").unwrap(),
                jiff::civil::Time::midnight(),
            )
            .unwrap(),
        ),
        file,
    )
}
