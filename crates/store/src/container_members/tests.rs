use super::*;
use crate::staging::PreparedBatch;
use crate::writer::{InFlight, InputKey};
use crate::{Archive, Change, ContainerDirectory, ImportMember, Observation, Writer};
use polylogue_model::BlobHash;
use std::sync::Arc;

const ORIGINAL: &[u8] = b"synthetic container byte representation";
const MEMBER: &[u8] = b"synthetic independently stored member";

// Store checks how members are stored and linked to their container, which
// is recorded and not stored; ZIP decoding is tested in Engine.
fn in_zip(container: &[u8], position: u64, name: &str) -> InContainer {
    InContainer {
        container: BlobHash::of(container),
        format: "zip".into(),
        container_length: container.len() as u64,
        member_count: 2,
        position,
        kind: "file".into(),
        path_bytes: name.as_bytes().to_vec(),
        stored_length: None,
        checksum: Some("crc32:00000000".into()),
        modified_at: Some(1),
        within: None,
        directories: Vec::new(),
    }
}

fn stage(
    archive: &Archive,
    body: &[u8],
    import_id: &str,
    member: &str,
    zip: Option<InContainer>,
) -> PreparedBatch {
    stage_as(archive, body, import_id, member, zip, "export-file")
}

fn stage_as(
    archive: &Archive,
    body: &[u8],
    import_id: &str,
    member: &str,
    zip: Option<InContainer>,
    format: &str,
) -> PreparedBatch {
    let prepared = archive.prepare_bytes(body).unwrap();
    let batch = Batch {
        input: InputKey {
            id: prepared.hash().to_string(),
            format: format.into(),
            route: polylogue_model::Route::Export,
        },
        change: Change::First,
        observation: Some(Observation {
            machine: "synthetic-machine".into(),
            host: "synthetic-host".into(),
            path: format!("/synthetic/{member}"),
            path_bytes: format!("/synthetic/{member}").into_bytes(),
            facts: None,
            seen_at_ms: 1,
            container: zip,
            database: None,
            import: Some(ImportMember {
                not_expanded: None,
                version: 1,
                import_id: import_id.into(),
                member: member.into(),
                format: Some(format.into()),
                authorship: None,
            }),
        }),
        continues: false,
        new_blob: None,
        blobs: vec![],
        length: prepared.len(),
        parse: vec![],
        capture_read: None,
        release: InFlight::default(),
    };
    PreparedBatch::new(batch, vec![prepared])
}

fn linked(archive: &Archive, import_id: &str, duplicates: bool) -> Vec<PreparedBatch> {
    let mut group = vec![stage(
        archive,
        MEMBER,
        import_id,
        "first.dat",
        Some(in_zip(ORIGINAL, 0, "first.dat")),
    )];
    if duplicates {
        group.push(stage(
            archive,
            MEMBER,
            import_id,
            "second.dat",
            Some(in_zip(ORIGINAL, 1, "second.dat")),
        ));
    }
    group
}

#[test]
fn linked_duplicate_bytes_keep_every_observation_and_member_position() {
    let dir = tempfile::tempdir().unwrap();
    let (archive, _lock) = Archive::open_or_create(dir.path()).unwrap();
    let writer = Writer::start(&archive).unwrap();
    for import_id in ["one", "two"] {
        let outcomes = writer
            .store_group(linked(&archive, import_id, true))
            .unwrap();
        assert!(outcomes.iter().all(Result::is_ok), "{outcomes:?}");
    }
    let db = crate::archive::open_read(&archive.paths.inputs_db()).unwrap();
    let count = |table: &str| {
        db.query_row(&format!("SELECT count(*) FROM {table}"), [], |r| {
            r.get::<_, i64>(0)
        })
        .unwrap()
    };
    assert_eq!(
        (
            count("input"),
            count("revision"),
            count("extent"),
            count("blob")
        ),
        (1, 1, 1, 1)
    );
    // Each import observes both members; the container and its two members
    // are recorded once.
    assert_eq!(
        (
            count("observation"),
            count("container"),
            count("container_member")
        ),
        (4, 1, 2)
    );
    assert_eq!(
        db.query_row(
            "SELECT count(*) FROM container_member WHERE input = ?1",
            [BlobHash::of(MEMBER).to_string()],
            |r| r.get::<_, i64>(0)
        )
        .unwrap(),
        2
    );
}

mod durability;

#[test]
fn a_containers_directory_entries_are_recorded_without_inputs() {
    let dir = tempfile::tempdir().unwrap();
    let (archive, _lock) = Archive::open_or_create(dir.path()).unwrap();
    let writer = Writer::start(&archive).unwrap();
    let mut place = in_zip(ORIGINAL, 1, "folder/first.dat");
    place.directories = vec![ContainerDirectory {
        position: 0,
        path_bytes: b"folder/".to_vec(),
        modified_at: Some(1),
    }];
    let member = stage(&archive, MEMBER, "one", "first.dat", Some(place));
    let outcomes = writer.store_group(vec![member]).unwrap();
    assert!(outcomes.iter().all(Result::is_ok), "{outcomes:?}");
    let db = crate::archive::open_read(&archive.paths.inputs_db()).unwrap();
    let rows: Vec<(i64, String, Option<String>)> = db
        .prepare("SELECT position, kind, input FROM container_member ORDER BY position")
        .unwrap()
        .query_map([], |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)))
        .unwrap()
        .collect::<rusqlite::Result<_>>()
        .unwrap();
    assert_eq!(
        rows,
        [
            (0, "directory".to_owned(), None),
            (1, "file".to_owned(), Some(BlobHash::of(MEMBER).to_string()))
        ]
    );
}

#[test]
fn a_container_in_one_import_can_be_a_real_member_in_another() {
    let dir = tempfile::tempdir().unwrap();
    let (archive, _lock) = Archive::open_or_create(dir.path()).unwrap();
    let writer = Writer::start(&archive).unwrap();
    let outer = b"synthetic outer container representation";
    // The inner container is an attachment member of the outer one, and in
    // another import a container read directly: its own member is stored.
    let group = vec![
        stage(
            &archive,
            ORIGINAL,
            "outer",
            "file-Native.dat",
            Some(in_zip(outer, 0, "file-Native.dat")),
        ),
        stage(
            &archive,
            MEMBER,
            "inner",
            "first.dat",
            Some(in_zip(ORIGINAL, 0, "first.dat")),
        ),
    ];
    let results = writer.store_group(group).unwrap();
    assert!(results.iter().all(Result::is_ok), "{results:?}");
    let pool = crate::ReadPool::open(&archive).unwrap();
    writer
        .followed(writer.archive().committed_position(), None)
        .unwrap();
    let reader = pool.reader().unwrap();
    let names = reader
        .conn()
        .unwrap()
        .prepare("SELECT member FROM import_member ORDER BY member")
        .unwrap()
        .query_map([], |r| r.get::<_, String>(0))
        .unwrap()
        .collect::<rusqlite::Result<Vec<_>>>()
        .unwrap();
    assert_eq!(names, ["file-Native.dat", "first.dat"]);
}

#[test]
fn historical_observation_requires_the_stored_revision_point_and_has_no_new_bytes() {
    let dir = tempfile::tempdir().unwrap();
    let (archive, _lock) = Archive::open_or_create(dir.path()).unwrap();
    let writer = Writer::start(&archive).unwrap();
    let result = writer
        .store_group(vec![stage(&archive, ORIGINAL, "one", "source", None)])
        .unwrap();
    assert!(result[0].is_ok());
    let mut observed = stage(&archive, ORIGINAL, "two", "copy", None).into_batch();
    observed.change = Change::Observed {
        revision: 1,
        chain: 1,
    };
    observed.new_blob = None;
    let observed = PreparedBatch::new(observed, Vec::new());
    let result = writer.store_group(vec![observed]).unwrap();
    assert!(result[0].as_ref().unwrap().stored.already_stored);
    let mut wrong = stage(&archive, ORIGINAL, "three", "wrong", None).into_batch();
    wrong.change = Change::Observed {
        revision: 1,
        chain: 2,
    };
    wrong.new_blob = None;
    let wrong = PreparedBatch::new(wrong, Vec::new());
    let result = writer.store_group(vec![wrong]).unwrap();
    assert!(matches!(
        &result[0],
        Err(crate::StoreError::Invalid(message)) if message == "observed revision point is not stored"
    ));
    let db = crate::archive::open_read(&archive.paths.inputs_db()).unwrap();
    // One stored input: observing it again adds no extent and no blob.
    for table in ["extent", "blob"] {
        assert_eq!(
            db.query_row(&format!("SELECT count(*) FROM {table}"), [], |r| r
                .get::<_, i64>(0))
                .unwrap(),
            1,
            "{table}"
        );
    }
    assert_eq!(
        db.query_row("SELECT count(*) FROM revision", [], |r| r.get::<_, i64>(0))
            .unwrap(),
        1
    );
    assert_eq!(
        db.query_row("SELECT count(*) FROM observation", [], |r| r
            .get::<_, i64>(0))
            .unwrap(),
        2
    );
}

#[test]
fn a_standalone_file_has_no_member_and_only_one_receipt() {
    let dir = tempfile::tempdir().unwrap();
    let (archive, _lock) = Archive::open_or_create(dir.path()).unwrap();
    let writer = Writer::start(&archive).unwrap();
    for _ in 0..2 {
        let mut item = stage(&archive, MEMBER, "unused", "standalone", None);
        item.batch_mut().observation.as_mut().unwrap().import = None;
        let answers = writer.archive().commit_group(vec![item]).unwrap();
        answers.outcome.into_iter().next().unwrap().unwrap();
    }
    let db = crate::archive::open_read(&archive.paths.inputs_db()).unwrap();
    let (count, membership): (i64, i64) = db
        .query_row(
            "SELECT count(*),count(json_type(details_json,'$.import')) FROM observation",
            [],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .unwrap();
    assert_eq!((count, membership), (1, 0));
}

#[test]
fn parallel_admissions_write_one_receipt_per_equal_occurrence() {
    let dir = tempfile::tempdir().unwrap();
    let (archive, _lock) = Archive::open_or_create(dir.path()).unwrap();
    let writer = Writer::start(&archive).unwrap();
    let left = writer.sender();
    let right = writer.sender();
    let group = || {
        [0, 1]
            .map(|position| {
                stage(
                    &archive,
                    MEMBER,
                    "parallel",
                    "same.dat",
                    Some(in_zip(ORIGINAL, position, "same.dat")),
                )
            })
            .into()
    };
    let first = group();
    let second = group();
    let barrier = std::sync::Barrier::new(2);
    std::thread::scope(|scope| {
        let submit = |sender: crate::WriterSender, prepared| {
            barrier.wait();
            let results = sender.archive().commit_group(prepared).unwrap();
            assert_eq!(results.outcome.len(), 2);
            assert!(results.outcome.iter().all(Result::is_ok), "{results:?}");
        };
        let other = scope.spawn(move || submit(left, first));
        submit(right, second);
        other.join().unwrap();
    });
    let db = crate::archive::open_read(&archive.paths.inputs_db()).unwrap();
    let positions: Vec<i64> = db
        .prepare(
            "SELECT json_extract(details_json,'$.import_container[0][1]') AS position
             FROM observation ORDER BY position",
        )
        .unwrap()
        .query_map([], |row| row.get(0))
        .unwrap()
        .collect::<rusqlite::Result<_>>()
        .unwrap();
    assert_eq!(positions, [0, 1]);
}

#[test]
fn incompatible_formats_conflict_inside_one_package_and_after_commit() {
    let dir = tempfile::tempdir().unwrap();
    let (archive, _lock) = Archive::open_or_create(dir.path()).unwrap();
    let writer = Writer::start(&archive).unwrap();
    let first = || stage_as(&archive, MEMBER, "one", "same.dat", None, "claude-code");
    let competing = || stage_as(&archive, MEMBER, "one", "same.dat", None, "codex");
    for prepared in [vec![first(), competing()], vec![competing()]] {
        let outcomes = writer.store_group(prepared).unwrap();
        assert!(
            outcomes.iter().all(|outcome| outcome
                .as_ref()
                .is_err_and(|error| error.code() == polylogue_model::Code::Conflict)),
            "{outcomes:?}"
        );
        let accepted = writer.store_group(vec![first()]).unwrap();
        assert!(accepted[0].is_ok(), "{accepted:?}");
    }
    let db = crate::archive::open_read(&archive.paths.inputs_db()).unwrap();
    let formats: Vec<String> = db
        .prepare("SELECT json_extract(details_json,'$.import_format') FROM observation")
        .unwrap()
        .query_map([], |row| row.get(0))
        .unwrap()
        .collect::<rusqlite::Result<_>>()
        .unwrap();
    assert_eq!(formats, ["claude-code"]);
}

#[test]
fn old_ambiguous_positions_keep_their_ids_when_a_new_read_binds_each_position() {
    let dir = tempfile::tempdir().unwrap();
    let (archive, _lock) = Archive::open_or_create(dir.path()).unwrap();
    let group = || {
        let nested = b"synthetic identical inner archive";
        let nested_member = |position| {
            let mut place = in_zip(nested, 0, "same.dat");
            place.member_count = 1;
            let mut outer = in_zip(ORIGINAL, position, "same.zip");
            outer.kind = "container".into();
            place.within = Some(Box::new(outer));
            stage(&archive, MEMBER, "nested", "same.dat", Some(place))
        };
        vec![nested_member(0), nested_member(1)]
    };
    {
        let writer = Writer::start(&archive).unwrap();
        assert!(
            writer
                .store_group(group())
                .unwrap()
                .iter()
                .all(Result::is_ok)
        );
    }
    let db = rusqlite::Connection::open(archive.paths.inputs_db()).unwrap();
    db.execute(
        "UPDATE observation SET details_json=json_remove(details_json,'$.import_container')",
        [],
    )
    .unwrap();
    let receipts = || {
        db.prepare(
            "SELECT id, json_type(details_json,'$.import_container') FROM observation ORDER BY id",
        )
        .unwrap()
        .query_map([], |row| {
            Ok((row.get::<_, String>(0)?, row.get::<_, Option<String>>(1)?))
        })
        .unwrap()
        .collect::<rusqlite::Result<Vec<_>>>()
        .unwrap()
    };
    let original = receipts();
    assert_eq!(original.len(), 2);
    let writer = Writer::start(&archive).unwrap();
    for _ in 0..2 {
        assert!(
            writer
                .store_group(group())
                .unwrap()
                .iter()
                .all(Result::is_ok)
        );
    }
    let current = receipts();
    assert_eq!(&current[..2], original.as_slice());
    assert_eq!(current.len(), 4);
    assert!(current[2..].iter().all(|(_, place)| place.is_some()));
}
