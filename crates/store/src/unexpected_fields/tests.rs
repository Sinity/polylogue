use super::*;
use crate::fixture::writer::{WriterArchive, step};
use crate::{Change, Reader};
use polylogue_model::{ChainFailure, JsonType, Output, RecordCounts};

/// One chain's records from byte `start`, one byte each and all at the end
/// of what is stored, and what they held.
#[derive(Clone)]
struct Records {
    input: &'static str,
    start: u64,
    count: u64,
    version: &'static str,
    fields: Vec<UnexpectedField>,
    held: Vec<HeldFields>,
}

fn records(input: &'static str, start: u64, count: u64) -> Records {
    Records {
        input,
        start,
        count,
        version: "v1",
        fields: vec![],
        held: vec![held(&["", "/x", "/y"], 0b001)],
    }
}

fn held(declared: &[&str], bits: u8) -> HeldFields {
    let declared: Vec<_> = declared
        .iter()
        .map(|path| (path, [JsonType::Null, JsonType::String]))
        .collect();
    HeldFields {
        record_kind: "message".into(),
        table: None,
        declaration: serde_json::to_string(&declared).unwrap(),
        held: vec![bits],
    }
}

/// One unread value of `json_type` that the declaration does not mention.
fn field(path: &str, json_type: JsonType, last_end: u64) -> UnexpectedField {
    UnexpectedField {
        record_kind: "message".into(),
        table: None,
        path: path.into(),
        json_type,
        count: 1,
        unused: 1,
        unknown_kinds: 0,
        unknown_table: false,
        expected: vec![],
        dynamic_map: false,
        known_kinds: vec![],
        last_end: Some(last_end),
    }
}

/// Stores the records' bytes, or reads those stored again, and commits what
/// `adjust` makes of their parse.
fn commit(w: &WriterArchive, records: Records, reparse: bool, adjust: impl Fn(&mut RecordCounts)) {
    commit_step(w, records, reparse, |step| adjust(&mut step.counts));
}

fn commit_step(
    w: &WriterArchive,
    records: Records,
    reparse: bool,
    adjust: impl Fn(&mut crate::ParsePart),
) {
    let origin = if records.input == "other" {
        "codex"
    } else {
        "claude-code"
    };
    let path = format!("/p/{}", records.input);
    let output = Output::default();
    let mut batch = step(
        records.input,
        origin,
        &path,
        output,
        records.start,
        records.count,
    );
    let part = &mut batch.parse[0];
    part.parse_version = records.version.into();
    part.counts.unexpected_fields = records.fields;
    part.counts.held_fields = records.held;
    adjust(part);
    let batch = if reparse {
        batch.change = Change::Reparse { chain: 1 };
        batch.observation = None;
        batch
    } else {
        let mut bytes = vec![b'r'; usize::try_from(records.count).unwrap()];
        bytes.push(b'\n');
        let file = w.archive.prepare_bytes(bytes.as_slice()).unwrap();
        let mut stored = w.commit_readings([(batch, file)]).unwrap();
        stored.pop().unwrap().1
    };
    w.writer.send(batch).unwrap();
    let flushed = w.writer.flush().unwrap();
    assert!(flushed.errors.is_empty(), "{flushed:?}");
}

fn write(w: &WriterArchive, records: Records) {
    commit(w, records, false, |_| {});
}

fn with_reader<T>(w: &WriterArchive, read: impl FnOnce(&Reader<'_>) -> T) -> T {
    let pool = w.reads().unwrap();
    read(&pool.reader().unwrap())
}

fn report(w: &WriterArchive) -> Report {
    with_reader(w, |reader| {
        reader.unexpected_fields(Some("claude-code")).unwrap()
    })
}

fn drift(report: &Report) -> Vec<(DriftKind, &str, &str)> {
    let mut drift: Vec<_> = report
        .drift
        .iter()
        .map(|drift| {
            let last = drift.field.last.input.as_str();
            (drift.kind, drift.field.path.as_str(), last)
        })
        .collect();
    drift.sort_unstable();
    drift
}

/// The rows, and when each field was last seen, follow from the stored
/// inputs: not from the steps their parses took, the order they were parsed
/// in, or how often.
#[test]
fn fields_do_not_depend_on_how_the_index_was_built() {
    let new = |end| field("/new", JsonType::String, end);
    let mut first = records("a", 0, 2);
    first.fields = vec![new(1)];
    first.held = vec![held(&["", "/x", "/y"], 0b011)];
    let mut second = records("a", 3, 2);
    second.fields = vec![new(5), field("/new", JsonType::Number, 4)];
    second.held = vec![held(&["", "/x", "/y"], 0b101)];
    let mut whole = records("a", 0, 5);
    whole.fields = vec![
        UnexpectedField {
            count: 2,
            unused: 2,
            ..new(5)
        },
        field("/new", JsonType::Number, 4),
    ];
    whole.held = vec![held(&["", "/x", "/y"], 0b111)];
    let mut other = records("b", 0, 1);
    other.fields = vec![new(1)];

    let grown = WriterArchive::new();
    write(&grown, first);
    write(&grown, other.clone());
    write(&grown, second);
    let before = report(&grown);
    let [found] = &before.fields[..] else {
        panic!("{:?}", before.fields)
    };
    // The second step of `a` was captured after `b`.
    assert_eq!((found.last.input.as_str(), found.last.end), ("a", 5));
    assert_eq!(found.types[&JsonType::String].count, 3);
    assert_eq!(found.types[&JsonType::Number].count, 1);
    assert_eq!((found.parses, found.unused_count), (2, 4));

    // Parsed again from the stored bytes, in one step and the other order.
    commit(&grown, other.clone(), true, |_| {});
    commit(&grown, whole.clone(), true, |_| {});
    assert_eq!(report(&grown), before);

    // Another archive that captured the same bytes in another order.
    let built = WriterArchive::new();
    write(&built, other);
    write(&built, whole);
    let index = |w: &WriterArchive| w.archive.paths.index_db();
    let compared = crate::index_rows::compare(&index(&grown), &index(&built), 5).unwrap();
    for table in ["unexpected_field", "held_field"] {
        assert!(
            compared
                .tables
                .iter()
                .any(|(name, rows)| name == table && *rows > 0)
        );
        let differs = compared
            .differences
            .iter()
            .find(|found| found.table == table);
        assert!(differs.is_none(), "{}", differs.unwrap());
    }
}

/// Which fields a chain held is said in the declaration it was read with: a
/// build that declares another field first, under the same parser version,
/// neither moves the earlier sets nor loses them.
#[test]
fn a_changed_declaration_does_not_change_what_earlier_sets_say() {
    let w = WriterArchive::new();
    let mut old = records("a", 0, 1);
    old.held = vec![held(&["", "/x", "/y"], 0b011)];
    write(&w, old);
    let mut now = records("b", 0, 1);
    now.held = vec![held(&["", "/added", "/x", "/y"], 0b1001)];
    write(&w, now);
    let report = report(&w);
    assert_eq!(drift(&report), [(DriftKind::StoppedField, "/x", "a")]);
    let stopped = &report.drift[0];
    assert_eq!(stopped.reason, DriftReason::MaybeOptional);
    assert_eq!(stopped.field.expected, [JsonType::Null, JsonType::String]);
    assert_eq!(stopped.compared_with[0].last.input, "b");
}

#[test]
fn each_kind_of_drift_is_told_with_its_last_record() {
    let w = WriterArchive::new();
    let mut seen = records("a", 0, 3);
    seen.fields = vec![
        field("/new", JsonType::Object, 2),
        UnexpectedField {
            expected: vec![JsonType::Null, JsonType::String],
            unused: 0,
            ..field("/x", JsonType::Number, 1)
        },
        UnexpectedField {
            expected: vec![JsonType::String],
            known_kinds: vec!["message".into()],
            unknown_kinds: 1,
            unused: 0,
            ..field("/type", JsonType::String, 3)
        },
        UnexpectedField {
            table: Some("facts".into()),
            unknown_table: true,
            expected: vec![JsonType::Object],
            unused: 0,
            ..field("", JsonType::Object, 3)
        },
        // Unread, but its map's member names are data.
        UnexpectedField {
            dynamic_map: true,
            ..field("/map/*", JsonType::String, 3)
        },
    ];
    write(&w, seen);
    let report = report(&w);
    assert_eq!(
        drift(&report),
        [
            (DriftKind::NewPath, "/new", "a"),
            (DriftKind::TypeChanged, "/x", "a"),
            (DriftKind::UnknownKind, "/type", "a"),
            (DriftKind::UnknownTable, "", "a"),
        ]
    );
    let new = report.fields.iter().find(|field| field.path == "/new");
    let last = &new.unwrap().last;
    assert_eq!((last.end, last.observed_at), (2, Some(0)));
    assert!(last.observation.is_some());
    assert_eq!(report.fields.len(), 5);
}

/// A field is said to have stopped only when every chain of the version was
/// read whole, and the kind of record that held it still comes.
#[test]
fn absence_needs_complete_parses_of_the_same_kind_of_record() {
    let mut old = records("a", 0, 1);
    old.held = vec![held(&["", "/x"], 0b11)];
    old.fields = vec![field("/new", JsonType::String, 1)];
    let stopped = [
        (DriftKind::NewPath, "/new", "a"),
        (DriftKind::StoppedField, "/new", "a"),
        (DriftKind::StoppedField, "/x", "a"),
    ];
    let after = |adjust: &dyn Fn(&mut crate::ParsePart)| {
        let w = WriterArchive::new();
        write(&w, old.clone());
        let mut latest = records("b", 0, 2);
        latest.held = vec![held(&["", "/x"], 0b01)];
        commit_step(&w, latest, false, adjust);
        report(&w)
    };
    let complete = after(&|_| {});
    assert_eq!(drift(&complete), stopped);
    assert_eq!(complete.coverage[0].status(), ParseStatus::Complete);

    let other_kind = after(&|step| step.counts.held_fields[0].record_kind = "other".into());
    assert_eq!(drift(&other_kind), stopped[..1]);

    for (status, report) in [
        (
            ParseStatus::Unreadable,
            after(&|step| {
                step.counts.used.clear();
                step.counts.unreadable.insert("message: bad".into(), 2);
            }),
        ),
        (
            // The last record's bytes are stored and not yet parsed.
            ParseStatus::Partial,
            after(&|step| step.parsed_upto -= 1),
        ),
        (
            ParseStatus::Refused,
            after(&|step| step.failure = Some(ChainFailure::refused("not this format"))),
        ),
    ] {
        assert_eq!(drift(&report), stopped[..1], "{status:?}");
        let coverage = &report.coverage[0];
        assert_eq!(coverage.status(), ParseStatus::Incomplete);
        assert_eq!(coverage.states[&status], 1);
        assert_eq!(coverage.states[&ParseStatus::Complete], 1);
        assert_eq!(coverage.known_source_bytes, 5);
    }
}

#[test]
fn parser_versions_and_origins_are_reported_apart() {
    let w = WriterArchive::new();
    let mut old = records("a", 0, 1);
    old.fields = vec![field("/old", JsonType::String, 1)];
    write(&w, old.clone());
    let mut second = records("b", 0, 1);
    second.version = "v2";
    second.fields = vec![field("/new", JsonType::String, 1)];
    write(&w, second);
    let mut other = records("other", 0, 1);
    other.fields = vec![field("/other", JsonType::String, 1)];
    write(&w, other);
    let names = |report: &Report| -> Vec<_> {
        let fields = report.fields.iter();
        fields
            .map(|field| (field.parse_version.clone(), field.path.clone()))
            .collect()
    };
    let named = |version: &str, path: &str| (version.to_owned(), path.to_owned());
    assert_eq!(
        names(&report(&w)),
        [named("v1", "/old"), named("v2", "/new")]
    );
    let all = with_reader(&w, |reader| reader.unexpected_fields(None).unwrap());
    assert_eq!(all.coverage.len(), 3);
    assert_eq!(all.fields.len(), 3);
    // The chain read again under the later version leaves nothing behind.
    old.version = "v2";
    old.fields.clear();
    commit(&w, old, true, |_| {});
    let report = report(&w);
    assert_eq!(names(&report), [named("v2", "/new")]);
    assert_eq!(report.coverage.len(), 1);
}

/// A parse worker leaves out messages and events the chain already states
/// (`writer/compare.rs`), never the fields: a reread that differs only in
/// them replaces them, and the event keeps its row.
#[test]
fn a_reread_that_differs_only_in_fields_replaces_them() {
    let w = WriterArchive::new();
    let mut first = records("a", 0, 1);
    first.fields = vec![field("/gone", JsonType::String, 1)];
    let event = || {
        let mut event = crate::fixture::writer::event("claude-code:s", "synthetic", 1000, None);
        event.range = Some((0, 1));
        event
    };
    commit_step(&w, first.clone(), false, |step| {
        step.output.push_event(event());
    });
    let events = || w.rows("SELECT * FROM event_parse");
    let stored = events();
    assert_eq!(stored.len(), 1);

    let mut batch = step("a", "claude-code", "/p/a", Output::default(), 0, 1);
    let mut part = batch.parse.remove(0);
    part.output.push_event(event());
    part.parse_version = "v2".into();
    part.counts.unexpected_fields = vec![field("/new", JsonType::Number, 1)];
    part.counts.held_fields = vec![held(&["", "/x"], 0b11)];
    let checkpoint = with_reader(&w, |reader| {
        reader
            .parse_checkpoint(&batch.input, 1, batch.length, "v2")
            .unwrap()
    });
    let (replacement, committed) =
        crate::writer::Replacement::of(&w.writer.sender(), batch.input, 1, batch.length).unwrap();
    let mut replacement = replacement.continuing(checkpoint);
    replacement.push(part).unwrap();
    replacement.end().unwrap();
    committed.recv().unwrap().unwrap();

    assert_eq!(events(), stored);
    assert_eq!(
        w.rows("SELECT path, json_type, count FROM unexpected_field"),
        [serde_json::json!({"path": "/new", "json_type": "number", "count": 1})]
    );
    assert_eq!(
        w.rows("SELECT hex(held) AS held FROM held_field"),
        [serde_json::json!({"held": "03"})]
    );
}

#[test]
fn held_fields_without_their_declaration_are_stored_data_damage() {
    let w = WriterArchive::new();
    let mut input = records("a", 0, 1);
    input.held = vec![held(&["", "/x"], 0b11)];
    write(&w, input);
    let conn = rusqlite::Connection::open(w.archive.paths.index_db()).unwrap();
    conn.pragma_update(None, "foreign_keys", false).unwrap();
    assert_eq!(
        conn.execute("DELETE FROM field_declaration", []).unwrap(),
        1
    );
    with_reader(&w, |reader| {
        assert!(matches!(
            reader.unexpected_fields(Some("claude-code")),
            Err(crate::StoreError::StoredValue { .. })
        ))
    });
}

#[test]
fn drift_unit_matches_schema_unread() {
    let archive = WriterArchive::new();
    for input in ["a", "other"] {
        let mut seen = records(input, 0, 1);
        seen.fields = vec![field("/new", JsonType::Object, 1)];
        write(&archive, seen);
    }
    with_reader(&archive, |reader| {
        let opts = crate::fixture::options::query_options(
            "2026-10-29T12:00:00Z",
            "Etc/UTC",
            0,
            &["claude-code", "codex"],
        );
        let report = reader.unexpected_fields(None).unwrap();
        let query = crate::query::compile("drift", &opts).unwrap();
        let rows = reader.query_rows(&query).unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows.len(), report.drift.len());
        for item in report.drift {
            let row = rows
                .iter()
                .find(|r| r["origin"] == item.field.format)
                .unwrap();
            assert_eq!(row["path"], item.field.path);
            assert_eq!(row["kind"], serde_json::json!(item.kind));
            assert_eq!(row["coverage"], serde_json::json!(item.coverage));
            assert_eq!(row["reason"], serde_json::json!(item.reason));
        }
        let query = crate::query::compile("drift where origin:codex kind:new_path", &opts).unwrap();
        assert_eq!(reader.query_rows(&query).unwrap().len(), 1);
    });
}
