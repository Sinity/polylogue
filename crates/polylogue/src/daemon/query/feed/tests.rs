use super::*;
use crate::test_daemon::archives::{WriterArchive, message_in};
use serde_json::Value;

fn frames(mut file: File) -> Vec<command_surface::SseEvent> {
    use std::io::Read;
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes).unwrap();
    command_surface::SseDecoder::new().push(&bytes).unwrap()
}

fn lines(file: File) -> Vec<Value> {
    frames(file)
        .into_iter()
        .map(|frame| serde_json::from_str(&frame.data).unwrap())
        .collect()
}

/// Session `id` (a full ID) with one prompt.
fn prompted(id: &str) -> (polylogue_model::Session, Vec<polylogue_model::Message>) {
    (
        polylogue_model::Session::new(
            polylogue_model::SessionId::parse(id).unwrap(),
            polylogue_model::SessionKind::Main,
        ),
        vec![message_in(
            id,
            &format!("{id}-prompt"),
            polylogue_model::Role::User,
            1_000,
            vec![polylogue_model::Block::Text {
                text: "a prompt".into(),
            }],
        )],
    )
}

fn batch(fixture: &WriterArchive, since: Option<&str>) -> Vec<Value> {
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    lines(prepare(&reader, since, 0, tempfile::tempfile().unwrap()).unwrap())
}

#[test]
fn native_feed_frames_keep_the_existing_change_wire_shape() {
    let fixture = WriterArchive::new();
    let id = fixture.note("note", None, Some("synthetic note"), "session:test:a");
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let file = prepare(&reader, None, 0, tempfile::tempfile().unwrap()).unwrap();
    let frames = frames(file);
    let [begin, record, complete] = frames.as_slice() else {
        panic!("expected one reference between the markers, got {frames:?}");
    };
    assert_eq!(begin.event, "begin");
    assert_eq!(record.event, "record");
    assert_eq!(complete.event, "complete");
    assert_eq!(
        record.data,
        r#"{"type":"change","position":null,"component":"archive","change":{"kind":"annotation","ref":"EXPECTED_ID","seq":1,"live_changed":null,"annotation_kind":"note"}}"#
            .replace("EXPECTED_ID", &id)
    );
}

#[test]
fn replacement_delivers_every_reference_and_policy_before_its_only_new_checkpoint() {
    let mut fixture = WriterArchive::new();
    fixture.write_many(
        (0..300)
            .map(|n| prompted(&format!("test:{n:03}")))
            .collect(),
    );
    fixture.note("note", None, Some("synthetic note"), "session:test:000");
    // The note's summaries and search work commit after it; the target
    // position is read once they have.
    fixture.writer.summarize().unwrap();
    // A position from an index that was since rebuilt, before any authored
    // commit.
    let result = batch(&fixture, Some("old-generation:8:0:0:0"));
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
        .feed_position()
        .unwrap();
    assert_eq!(result.last().unwrap()["position"], target.to_string());
    let events = &result[1..result.len() - 1];
    assert!(
        events
            .iter()
            .all(|line| line["position"] == "old-generation:8:0:0:0")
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

/// Annotations and deliveries are numbered by authored.db's commits, which
/// an index rebuild leaves as they are: a consumer that followed them up to
/// a position taken on the old index gets none of them again, from the SSE
/// feed or from the `feed` unit, while the index side is listed whole.
#[test]
fn the_archive_side_continues_across_an_index_rebuild() {
    let mut fixture = WriterArchive::new();
    fixture.write_many(vec![prompted("test:a"), prompted("test:b")]);
    fixture.note("note", None, Some("synthetic note"), "session:test:a");
    fixture.writer.summarize().unwrap();
    let mut previous = fixture
        .reads()
        .unwrap()
        .reader()
        .unwrap()
        .feed_position()
        .unwrap();
    previous.read.index_instance = "old-generation".into();
    previous.read.index = 8;
    // A conversion may also reset counters that do not order feed rows.
    previous.read.inputs += 100;
    previous.read.queries += 100;
    let old = previous.to_string();
    let result = batch(&fixture, Some(&old));
    assert_eq!(result[0]["replacement"], true);
    let components: Vec<&str> = result[1..result.len() - 1]
        .iter()
        .map(|line| line["component"].as_str().unwrap())
        .collect();
    assert_eq!(components, ["index", "index"]);
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    assert_eq!(result[0]["archive_replacement"], false);
    let rows = |text: &str| query_refs(&reader, text);
    assert!(rows(&format!("feed where kind:annotation after:{old}")).is_empty());
    assert_eq!(
        rows("feed where kind:annotation after:old-generation:8:0:0:0").len(),
        1
    );
    assert_eq!(
        rows(&format!("feed where kind:session after:{old}")).len(),
        2,
        "a position from another index names every session again"
    );
}

#[test]
fn an_output_failure_never_returns_a_deliverable_file() {
    let dir = tempfile::tempdir().unwrap();
    let fixture = WriterArchive::new();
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
    use crate::test_daemon::archives::{WriterArchive, sid};
    use polylogue_model::{Output, Session, SessionKind};
    let mut fixture = WriterArchive::new();
    let reads = polylogue_store::ReadPool::open(&fixture.archive).unwrap();
    let initial = reads.reader().unwrap().feed_position().unwrap().to_string();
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
    assert_eq!(completed, reader.feed_position().unwrap().to_string());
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
    let mut fixture = WriterArchive::new();
    let (session, messages) = prompted("test:noted");
    fixture.write_session(session, messages);
    let initial = batch(&fixture, None).last().unwrap()["position"]
        .as_str()
        .unwrap()
        .to_owned();
    // One authored transaction with two annotations sharing one counter.
    let note = |text: &str| polylogue_model::annotation::NewAnnotation {
        kind: polylogue_model::annotation::AnnotationKind::Note,
        key: None,
        value: Some(Value::String(text.into())),
        valid_until: None,
        links: vec![polylogue_model::annotation::NewAnnotationLink {
            role: polylogue_model::annotation::LinkRole::About,
            reference: polylogue_model::Reference::parse("session:test:noted").unwrap(),
        }],
    };
    fixture
        .user(polylogue_model::user::UserWrite::Assert {
            annotations: vec![note("synthetic a"), note("synthetic b")],
        })
        .unwrap();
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
    .map(|(file, _)| file)
}

fn query_refs(reader: &Reader<'_>, text: &str) -> Vec<String> {
    let opts = Options {
        clock: query_language::time::Clock::new(
            jiff::Timestamp::from_millisecond(0).unwrap(),
            query_language::time::DaySetting::new(
                jiff::tz::TimeZone::get("Etc/UTC").unwrap(),
                jiff::civil::Time::midnight(),
            )
            .unwrap(),
        ),
        origins: Vec::new(),
        page_size: None,
        random_seed: Some(0),
        embeddings: false,
        self_session: None,
        here: None,
        seen_marks_of: None,
        fields: Vec::new(),
        conversation_session: None,
    };
    let program = polylogue_store::query::compile(text, &opts).unwrap();
    reader.validate_selection(&program).unwrap();
    let mut refs = Vec::new();
    reader
        .visit_query_values(&program, |change| -> Result<_, Failure> {
            refs.push(change["ref"].as_str().unwrap().to_owned());
            Ok(std::ops::ControlFlow::Continue(()))
        })
        .unwrap();
    refs
}

#[test]
fn deliveries_after_a_restored_backup_are_not_skipped() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("archive");

    let fixture = WriterArchive::at(&root);
    let authored = fixture.archive.paths().authored_db();
    let before = fixture.note("note", None, Some("before the backup"), "session:test:a");
    drop(fixture);
    // A closed archive can still have committed pages in its log.
    // Restore both files together, discarding the abandoned branch's
    // shared-memory index so SQLite rebuilds it from the restored log.
    let wal = authored.with_extension("db-wal");
    let shm = authored.with_extension("db-shm");
    let backup = std::fs::read(&authored).unwrap();
    let log = wal
        .try_exists()
        .unwrap()
        .then(|| std::fs::read(&wal).unwrap());

    let fixture = WriterArchive::at(&root);
    fixture.note("note", None, Some("discarded branch"), "session:test:a");
    let passed = {
        let pool = fixture.reads().unwrap();
        let reader = pool.reader().unwrap();
        let position = crate::daemon::query::read_position(&reader).unwrap();
        let stream = lines(prepare(&reader, None, 0, tempfile::tempfile().unwrap()).unwrap());
        assert_eq!(stream.last().unwrap()["position"], position.cursor);
        position.cursor
    };
    drop(fixture);

    for path in [&wal, &shm] {
        if path.try_exists().unwrap() {
            std::fs::remove_file(path).unwrap();
        }
    }
    std::fs::write(&authored, backup).unwrap();
    if let Some(log) = log {
        std::fs::write(wal, log).unwrap();
    }
    polylogue_testkit::delete_index(&root);
    let fixture = WriterArchive::at(&root);
    assert_eq!(
        batch(&fixture, Some(&passed))[0]["archive_replacement"],
        true
    );
    let deliver = |name| {
        let signal =
            polylogue_store::fixture::notices::pending_delivery("restore", name, 100, false);
        fixture
            .user(polylogue_model::user::UserWrite::Deliver(signal.record))
            .unwrap()
    };
    let first = deliver("first");
    let second = deliver("second");
    let result = batch(&fixture, Some(&passed));
    assert_eq!(result[0]["archive_replacement"], true);
    let refs: Vec<_> = result
        .iter()
        .filter(|line| line["component"] == "archive")
        .map(|line| line["change"]["ref"].as_str().unwrap())
        .collect();
    assert_eq!(refs, [before.as_str(), first.as_str(), second.as_str()]);
    let next = result.last().unwrap()["position"].as_str().unwrap();
    let repeated = batch(&fixture, Some(next));
    assert_eq!(repeated[0]["archive_replacement"], false);
    assert_eq!(repeated.last().unwrap()["count"], 0);

    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let rows = |after: &str| {
        query_refs(
            &reader,
            &format!("feed where (kind:annotation OR kind:delivery) after:{after} | sort by seq"),
        )
    };
    assert_eq!(rows(&passed), refs);
    assert!(rows(next).is_empty());
    let plain = reader.read_position().unwrap().to_string();
    assert_eq!(rows(&plain), refs);
    assert_eq!(
        batch(&fixture, Some(&plain))[0]["archive_replacement"],
        true
    );
}
