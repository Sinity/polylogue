//! What a pack carries of authored.db, queries.db and vectors.db.

use super::*;
use crate::query_objects::tests::{outcome, run, sample_object};
use crate::source::ArchiveSchema;
use crate::vectors::{ProviderCall, Vector, Vectors};
use polylogue_model::authored::ImportAttribution;
use polylogue_model::user::{UserRequest, UserWrite};
use polylogue_model::{Timestamp, WallClock};

const KEY: &str = "synthetic/model/2/document/unit";
const TARGET: &str = "session:claude-code:target";

fn clock(ms: i64) -> WallClock {
    WallClock::fixed(jiff::Timestamp::from_millisecond(ms).unwrap())
}

fn vector(text: &[u8], values: [f32; 2]) -> Vector {
    Vector {
        text_hash: blake3::hash(text).as_bytes().to_vec(),
        chunk: 0,
        values: values.to_vec(),
    }
}

fn call(query: bool) -> ProviderCall {
    ProviderCall {
        provider: "synthetic".into(),
        model: "model".into(),
        query,
        inputs: 1,
        tokens: 7,
        reported: true,
        free_allowance: 10,
        pico_usd_per_token: 20_000,
    }
}

fn deliver() -> UserWrite {
    UserWrite::Deliver(polylogue_model::user::Delivery {
        recipient_kind: "session".into(),
        recipient_id: Some("claude-code:recipient".into()),
        sender: polylogue_model::DeliverySender::Hook,
        event: polylogue_model::DeliveryEvent::SessionStart,
        cwd: None,
        text: "a synthetic brief".into(),
        refs: Vec::new(),
        left_out: Vec::new(),
        read_position: None,
        channel: None,
        control: None,
        chat: None,
    })
}

/// An archive with one of each kind of record its other files hold.
fn written() -> WriterArchive {
    let w = WriterArchive::new();
    w.setting("browser.actions", "on");
    w.setting("browser.actions", "off");
    w.note("note", None, Some("a synthetic remark"), TARGET);
    w.user(deliver()).unwrap();
    w.keep_result(
        "018f0000-0000-7000-8000-000000000001",
        "sessions",
        r#"{"unit":"sessions","columns":[{"name":"id","kind":"text"}],"rows":[{"id":"test:work"}]}"#,
    );
    let writer = w.writer.archive();
    writer
        .restore_authored(crate::archive::writer::tests::alternate())
        .unwrap();
    let note = w.restore_note("note", None, Some("written elsewhere"), TARGET);
    let held = Connection::open_in_memory().unwrap();
    crate::source::attach(&held, w.archive.paths(), &[ArchiveSchema::Authored]).unwrap();
    let fact = crate::annotations::get(&held, &note).unwrap().unwrap().fact;
    let import = ImportAttribution {
        input: "bundle:synthetic".into(),
        chain: 1,
        machine: "m".into(),
        actor: polylogue_model::authorship::Author::Operator,
        at: Timestamp::from_unix_ms(5).unwrap(),
    };
    writer.restore_annotation(fact, Some(import)).unwrap();

    let object = sample_object("sessions");
    let position = polylogue_model::ReadPosition {
        index_instance: "synthetic".into(),
        index: 1,
        inputs: 1,
        authored: 1,
        queries: 1,
    };
    let ended = run(&object, "ended", 3, position.clone());
    let begun = run(&object, "begun", 4, position);
    writer
        .begin_query_run(vec![object], ended.clone(), None)
        .unwrap();
    writer.begin_query_run(vec![], begun, None).unwrap();
    let wait = writer.finish_query_run(outcome(&ended, 2)).unwrap();
    wait.recv().unwrap().unwrap();

    let mut vectors = Vectors::writer(&w.archive, 256).unwrap();
    vectors
        .put_bought(
            KEY,
            &[vector(b"one", [1., 0.]), vector(b"two", [0., 1.])],
            Some(&call(false)),
            &clock(6),
        )
        .unwrap();
    // The values of a query vector can be those of a text.
    vectors
        .put_bought_query_vector(KEY, "a question", &[1., 0.], Some(&call(true)), &clock(7))
        .unwrap();
    vectors
        .fail(KEY, blake3::hash(b"three").as_bytes(), "refused", &clock(8))
        .unwrap();
    w
}

/// Every row of the three files, without what says when it arrived here.
/// Stored JSON is compared by what it says: a pack writes object keys sorted.
fn rows(w: &WriterArchive) -> Vec<String> {
    use rusqlite::types::ValueRef;

    let paths = w.archive.paths();
    let mut rows = Vec::new();
    for path in [paths.authored_db(), paths.queries_db(), paths.vectors_db()] {
        let db = crate::archive::open_read(&path).unwrap();
        let list = |sql: &str| {
            db.prepare(sql)
                .unwrap()
                .query_map([], |row| row.get::<_, String>(0))
                .unwrap()
                .collect::<rusqlite::Result<Vec<_>>>()
                .unwrap()
        };
        for table in list(
            "SELECT name FROM sqlite_schema WHERE type = 'table' AND name NOT LIKE 'sqlite_%'
             AND name NOT IN ('meta', 'commit_identity', 'notice_state', 'key_revision')",
        ) {
            let columns = list(&format!(
                "SELECT name FROM pragma_table_info('{table}')
                 WHERE name NOT IN ('commit_number', 'execution')
                 AND NOT (name = 'id' AND type = 'INTEGER')"
            ));
            let mut statement = db
                .prepare(&format!("SELECT {} FROM {table}", columns.join(", ")))
                .unwrap();
            let mut found = statement.query([]).unwrap();
            while let Some(row) = found.next().unwrap() {
                let mut text = table.clone();
                for (at, column) in columns.iter().enumerate() {
                    let value = row.get_ref(at).unwrap();
                    let json = match value {
                        ValueRef::Blob(bytes) => {
                            crate::encoding::unpack_json::<serde_json::Value>(bytes).ok()
                        }
                        _ => None,
                    };
                    let value = json.map_or_else(
                        || format!("{value:?}"),
                        |json| {
                            let bytes = canonical_json::canonical_json(&json).unwrap();
                            String::from_utf8_lossy(&bytes).into_owned()
                        },
                    );
                    text.push_str(&format!(" {column}={value}"));
                }
                rows.push(text);
            }
        }
    }
    rows.sort_unstable();
    rows
}

fn count(w: &WriterArchive, sql: &str) -> i64 {
    let db = crate::archive::open_read(&w.archive.paths().authored_db()).unwrap();
    db.query_row(sql, [], |row| row.get(0)).unwrap()
}

/// Requests, annotations, queries, runs, vectors and what was paid for them
/// come back whole, and nothing among them runs here.
#[test]
fn an_archive_restores_what_was_written_asked_and_paid_for() {
    let w = written();
    let pack = export(&w, "all.pack", &[]);
    let restored = WriterArchive::new();
    let first = import_at(&restored, &pack).unwrap();
    assert_eq!(
        first.outcomes.keys().collect::<Vec<_>>(),
        [&Outcome::Accepted]
    );
    assert_eq!(rows(&restored), rows(&w));
    assert_eq!(
        count(
            &restored,
            "SELECT count(*) FROM delivery WHERE execution = 'live'"
        ),
        0
    );
    assert_eq!(count(&restored, "SELECT count(*) FROM delivery"), 1);
    // The blob the vectors came in is not an original of this archive.
    assert_eq!(
        held(&restored)
            .iter()
            .filter(|row| row.ends_with(" 24"))
            .count(),
        0
    );
    let again = import_at(&restored, &pack).unwrap();
    assert_eq!(
        again.outcomes.keys().collect::<Vec<_>>(),
        [&Outcome::Repeated]
    );
    assert_eq!(rows(&restored), rows(&w));
}

/// What a later pack adds is only what the earlier ones lack, and either
/// order of the two gives the same rows.
#[test]
fn a_later_pack_carries_only_what_is_new_and_either_can_come_first() {
    let w = written();
    let base = export(&w, "base.pack", &[]);
    w.setting("browser.actions", "on");
    let mut vectors = Vectors::writer(&w.archive, 256).unwrap();
    vectors
        .put(KEY, &[vector(b"four", [0.6, 0.8])], &clock(9))
        .unwrap();
    let rest = w.archive.paths().home().join("rest.pack");
    let selection = Selection {
        since: vec![base.clone()],
        ..Selection::default()
    };
    let written = w
        .archive
        .export_pack(&rest, &selection, "test", 1, &|| Ok(()))
        .unwrap();
    assert_eq!(
        written.counts,
        BTreeMap::from([
            ("blob".into(), 1),
            ("request".into(), 1),
            ("vector".into(), 1)
        ])
    );
    let after = WriterArchive::new();
    import_at(&after, &base).unwrap();
    import_at(&after, &rest).unwrap();
    assert_eq!(rows(&after), rows(&w));

    // Whole packs of both states, the later one first.
    let whole = export(&w, "whole.pack", &[]);
    let reversed = WriterArchive::new();
    import_at(&reversed, &whole).unwrap();
    import_at(&reversed, &base).unwrap();
    assert_eq!(rows(&reversed), rows(&w));
}

/// How many packs count as here.
fn complete(w: &WriterArchive) -> i64 {
    let db = crate::archive::open_read(&w.archive.paths().inputs_db()).unwrap();
    db.query_row("SELECT count(*) FROM pack WHERE complete = 1", [], |row| {
        row.get(0)
    })
    .unwrap()
}

/// Stopped before any of the files commits, an import is completed by the
/// next, and no pack counts as here before all of its records are.
#[test]
fn an_import_stopped_between_files_is_completed_by_the_next() {
    let w = written();
    let pack = export(&w, "all.pack", &[]);
    for file in ["queries", "authored", "vectors"] {
        let restored = WriterArchive::new();
        crate::fault::arm("pack.restored", file, crate::fault::Action::Fail, 0, 1);
        let stopped = import_at(&restored, &pack);
        crate::fault::clear();
        stopped.unwrap_err();
        assert_eq!(complete(&restored), 0, "{file}");
        import_at(&restored, &pack).unwrap();
        assert_eq!(rows(&restored), rows(&w), "{file}");
        assert_eq!(complete(&restored), 1, "{file}");
    }
}

/// Two archives that paid for the same text hold different values. The one
/// here stays in use, the other is kept and travels on as a conflict.
#[test]
fn another_purchase_of_the_same_text_is_kept_as_a_conflict() {
    let bought = |values, at| {
        let w = WriterArchive::new();
        let mut vectors = Vectors::writer(&w.archive, 256).unwrap();
        vectors
            .put(KEY, &[vector(b"one", values)], &clock(at))
            .unwrap();
        w
    };
    let (here, there) = (bought([1., 0.], 1), bought([0., 1.], 2));
    let before = rows(&here);
    let pack = export(&there, "there.pack", &[]);
    for _ in 0..2 {
        let report = import_at(&here, &pack).unwrap();
        assert_eq!(report.outcomes, BTreeMap::from([(Outcome::Conflicting, 1)]));
        assert_eq!(report.conflicts.len(), 1);
        assert_eq!(rows(&here), before);
    }
    let on = export(&here, "on.pack", &[]);
    let last = WriterArchive::new();
    let report = import_at(&last, &on).unwrap();
    assert_eq!(
        report.outcomes,
        BTreeMap::from([(Outcome::Accepted, 1), (Outcome::Conflicting, 1)])
    );
    assert_eq!(rows(&last), before);
    let disputed = |w: &WriterArchive| {
        let mut rows = held(w);
        rows.retain(|row| row.starts_with("vector "));
        rows
    };
    assert_eq!(disputed(&here).len(), 1);
    assert_eq!(disputed(&last), disputed(&here));
}

/// A revision whose base is not here yet is reported, and takes its place
/// when the base arrives.
#[test]
fn a_revision_waits_for_the_one_it_revises() {
    let w = WriterArchive::new();
    w.setting("browser.actions", "off");
    let base = export(&w, "base.pack", &[]);
    w.setting("browser.actions", "on");
    let whole = export(&w, "whole.pack", &[]);
    // The same later request, in a pack that does not name what it lacks.
    let mut later = Vec::new();
    let read = Pack::open(&whole).unwrap();
    for group in &read.manifest.groups {
        for line in read.group(group, "test").unwrap().split(|b| *b == b'\n') {
            if !line.is_empty() {
                later.push(serde_json::from_slice::<Record>(line).unwrap());
            }
        }
    }
    let alone = w.archive.paths().home().join("alone.pack");
    let mut pack = PackWriter::create(&alone, &w.archive.paths().scratch_dir()).unwrap();
    pack.record(later.last().unwrap()).unwrap();
    pack.finish(exporter(), Vec::new(), Vec::new()).unwrap();

    let restored = WriterArchive::new();
    let report = import_at(&restored, &alone).unwrap();
    assert_eq!(report.outcomes, BTreeMap::from([(Outcome::Unresolved, 1)]));
    import_at(&restored, &base).unwrap();
    assert_eq!(rows(&restored), rows(&w));
}

/// A request that differs from the one here with its ID writes nothing.
#[test]
fn another_request_under_a_known_id_is_kept_beside_it() {
    let request = |w: &WriterArchive, value: &str| {
        let write = UserWrite::Assert {
            annotations: vec![polylogue_model::annotation::NewAnnotation {
                kind: polylogue_model::annotation::AnnotationKind::Note,
                key: None,
                value: Some(serde_json::Value::String(value.into())),
                valid_until: None,
                links: vec![polylogue_model::annotation::NewAnnotationLink {
                    role: polylogue_model::annotation::LinkRole::About,
                    reference: polylogue_model::Reference::parse(TARGET).unwrap(),
                }],
            }],
        };
        let request: UserRequest =
            crate::fixture::authored::operator_request("synthetic-request".into(), write);
        w.writer.archive().user(request).unwrap();
    };
    let (here, there) = (WriterArchive::new(), WriterArchive::new());
    request(&here, "one");
    request(&there, "two");
    let before = rows(&here);
    let report = import_at(&here, &export(&there, "there.pack", &[])).unwrap();
    assert_eq!(report.outcomes, BTreeMap::from([(Outcome::Conflicting, 1)]));
    assert_eq!(rows(&here), before);
    // What is kept as a conflict already is not written again either.
    let committed = commits(&here);
    import_at(&here, &export(&there, "again.pack", &[])).unwrap();
    assert_eq!(commits(&here), committed);
    assert_eq!(
        held(&here)
            .iter()
            .filter(|row| row.starts_with("request synthetic-request 1"))
            .count(),
        1
    );
}

/// Two archives revised one note apart. Joined either way, and with the same
/// packs brought again, both revisions stand with their authors beside the
/// one they revise. The note is about a session no archive holds.
#[test]
fn two_revisions_written_apart_both_stand_in_every_order() {
    use polylogue_model::annotation::{AnnotationKind, LinkRole, NewAnnotation, NewAnnotationLink};
    use polylogue_model::authorship::{Author, Authorship, Channel};
    let first = WriterArchive::new();
    let root = first.note("note", None, Some("first"), TARGET);
    let base = export(&first, "base.pack", &[]);
    let revised = |author: Author, text: &str| {
        let w = WriterArchive::new();
        import_at(&w, &base).unwrap();
        let links = [
            (LinkRole::About, TARGET.to_owned()),
            (LinkRole::Revises, format!("annotation:{root}@{root}")),
        ];
        let write = UserWrite::Assert {
            annotations: vec![NewAnnotation {
                kind: AnnotationKind::Note,
                key: None,
                value: Some(serde_json::Value::String(text.into())),
                valid_until: None,
                links: links
                    .map(|(role, target)| NewAnnotationLink {
                        role,
                        reference: polylogue_model::Reference::parse(&target).unwrap(),
                    })
                    .into(),
            }],
        };
        let authorship = Authorship {
            author,
            via: Channel::Cli,
        };
        let request =
            crate::fixture::authored::request(format!("request-{text}"), write, authorship);
        w.writer.archive().user(request).unwrap();
        let pack = export(&w, "revised.pack", &[&base]);
        (w, pack)
    };
    let (left, left_pack) = revised(Author::Operator, "left");
    let (right, right_pack) = revised(Author::Script("importer".into()), "right");
    let empty = WriterArchive::new();
    for (archive, packs) in [
        (&left, vec![&right_pack]),
        (&right, vec![&left_pack]),
        (&empty, vec![&base, &right_pack, &left_pack, &right_pack]),
    ] {
        for pack in packs {
            let report = import_at(archive, pack).unwrap();
            assert_eq!(report.conflicts, Vec::<String>::new());
        }
        let db = crate::archive::open_read(&archive.archive.paths().authored_db()).unwrap();
        let standing: Vec<(String, String)> = db
            .prepare(
                "SELECT json_extract(a.value, '$'), s.state FROM annotation a
                 JOIN revision_standing s ON s.kind = 'annotation' AND s.id = a.id ORDER BY 1",
            )
            .unwrap()
            .query_map([], |row| Ok((row.get(0)?, row.get(1)?)))
            .unwrap()
            .collect::<rusqlite::Result<_>>()
            .unwrap();
        let states: Vec<_> = standing
            .iter()
            .map(|(text, state)| (text.as_str(), state.as_str()))
            .collect();
        assert_eq!(
            states,
            [
                ("first", "superseded"),
                ("left", "current"),
                ("right", "current")
            ]
        );
    }
    assert_eq!(rows(&left), rows(&right));
    assert_eq!(rows(&left), rows(&empty));
}
