use super::*;
use crate::staging::PreparedBatch;
use crate::writer::{InFlight, InputKey};
use crate::{Archive, Change, ImportMember, NewBlob, Observation, Writer};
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
    }
}

fn stage(
    archive: &Archive,
    body: &[u8],
    import_id: &str,
    member: &str,
    zip: Option<InContainer>,
) -> PreparedBatch {
    let prepared = archive.prepare_bytes(body).unwrap();
    let batch = Batch {
        input: InputKey {
            id: prepared.hash().to_string(),
            format: "export-file".into(),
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
                version: 1,
                import_id: import_id.into(),
                member: member.into(),
                format: Some("export-file".into()),
                authorship: None,
            }),
        }),
        continues: false,
        new_blob: Some(NewBlob::whole(prepared.hash(), prepared.len())),
        blobs: vec![],
        length: prepared.len(),
        parse: vec![],
        capture_read: None,
        release: InFlight::default(),
    };
    PreparedBatch {
        batch,
        files: vec![prepared],
    }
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

#[cfg(feature = "faults")]
mod durability;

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
    let (members, _) = pool.reader().unwrap().unindexed_import_members().unwrap();
    let mut names: Vec<_> = members
        .into_iter()
        .map(|member| member.membership.member)
        .collect();
    names.sort();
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
    let mut observed = stage(&archive, ORIGINAL, "two", "copy", None);
    observed.batch.change = Change::Observed {
        revision: 1,
        chain: 1,
    };
    observed.batch.new_blob = None;
    observed.files.clear();
    let result = writer.store_group(vec![observed]).unwrap();
    assert!(result[0].as_ref().unwrap().stored.already_stored);
    let mut wrong = stage(&archive, ORIGINAL, "three", "wrong", None);
    wrong.batch.change = Change::Observed {
        revision: 1,
        chain: 2,
    };
    wrong.batch.new_blob = None;
    wrong.files.clear();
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
