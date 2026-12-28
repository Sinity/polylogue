use super::*;
use crate::index::file::ArchiveId;

fn home() -> (tempfile::TempDir, HomePaths) {
    let dir = tempfile::tempdir().unwrap();
    let paths = HomePaths::of(dir.path());
    std::fs::create_dir_all(paths.archive_dir()).unwrap();
    (dir, paths)
}

fn created(paths: &HomePaths, schema: ArchiveSchema) -> Connection {
    let file = crate::schema::ARCHIVE_FILES
        .into_iter()
        .find(|file| file.schema == schema)
        .unwrap();
    let id = ArchiveId("a".repeat(32));
    crate::schema::archive_file::inspect(&schema.path(paths), file, false, &id)
        .unwrap()
        .finish(&id)
        .unwrap();
    let conn = Connection::open_in_memory().unwrap();
    attach_writable(&conn, paths, schema).unwrap();
    conn
}

#[test]
fn a_reader_names_every_archive_file_by_its_schema_and_pins_their_commits() {
    let (_dir, paths) = home();
    for schema in [
        ArchiveSchema::Inputs,
        ArchiveSchema::Authored,
        ArchiveSchema::Queries,
    ] {
        let writer = created(&paths, schema);
        writer
            .execute(
                &format!(
                    "UPDATE {}.meta SET value='7' WHERE key='commit_number'",
                    schema.name()
                ),
                [],
            )
            .unwrap();
    }
    let reader = Connection::open_in_memory().unwrap();
    attach(
        &reader,
        &paths,
        &[
            ArchiveSchema::Inputs,
            ArchiveSchema::Authored,
            ArchiveSchema::Queries,
        ],
    )
    .unwrap();
    let position = pin(&reader).unwrap();
    assert_eq!(
        (position.inputs, position.authored, position.queries),
        (7, 7, 7)
    );
    assert!(
        reader
            .execute("INSERT INTO inputs.input(id, origin) VALUES ('x', 'y')", [])
            .is_err()
    );
}

#[test]
fn the_commit_through_a_prefix_is_the_commit_of_the_extent_holding_its_last_byte() {
    let (_dir, paths) = home();
    let conn = created(&paths, ArchiveSchema::Inputs);
    conn.execute_batch(
        "INSERT INTO inputs.input(id, origin) VALUES ('i', 'synthetic');
         INSERT INTO inputs.revision(input, number, kind, chain, length, recorder, sequence, commit_number) VALUES ('i', 1, 'first', 1, 10, 1, 1, 3);
         INSERT INTO inputs.blob(hash, length, stored_length, location) VALUES (x'01', 10, 10, x'');
         INSERT INTO inputs.blob(hash, length, stored_length, location) VALUES (x'02', 10, 10, x'');
         INSERT INTO inputs.extent(input, chain, chain_offset, length, blob, blob_offset, commit_number) VALUES ('i', 1, 0, 10, x'01', 0, 3);
         INSERT INTO inputs.extent(input, chain, chain_offset, length, blob, blob_offset, commit_number) VALUES ('i', 1, 10, 10, x'02', 0, 5);",
    )
    .unwrap();
    assert_eq!(committed_through(&conn, "i", 1, 0).unwrap(), Some(3));
    assert_eq!(committed_through(&conn, "i", 1, 10).unwrap(), Some(3));
    assert_eq!(committed_through(&conn, "i", 1, 11).unwrap(), Some(5));
    assert_eq!(committed_through(&conn, "i", 1, 21).unwrap(), None);
}
