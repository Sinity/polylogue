use super::*;
use polylogue_testkit::ClaudeHome;
use std::io::Write;

fn archive(w: &ClaudeHome) -> (PathBuf, Vec<u8>) {
    let path = w.dir.path().join("export.zip");
    let mut zip = zip::ZipWriter::new(std::fs::File::create(&path).unwrap());
    zip.set_comment("synthetic original container metadata")
        .unwrap();
    for (name, body) in [
        ("file-one.dat", b"first member".as_slice()),
        ("file-two.dat", b"second member".as_slice()),
    ] {
        zip.start_file(
            name,
            zip::write::SimpleFileOptions::default()
                .compression_method(zip::CompressionMethod::Stored),
        )
        .unwrap();
        zip.write_all(body).unwrap();
    }
    zip.start_file(
        "conversations.json",
        zip::write::SimpleFileOptions::default(),
    )
    .unwrap();
    zip.write_all(br#"[{"conversation_id":"marker","mapping":{},"current_node":null}]"#)
        .unwrap();
    zip.finish().unwrap();
    let bytes = std::fs::read(&path).unwrap();
    (path, bytes)
}

/// A ZIP is recorded by its hash, format and member count and not stored;
/// each member is stored as its own input, and its bytes survive the
/// provider file's removal and an index rebuilt from the archive.
#[test]
fn a_zip_is_recorded_and_its_members_survive_provider_removal_and_rebuild() {
    let w = ClaudeHome::new();
    let (path, original) = archive(&w);
    let id = blake3::hash(&original).to_hex().to_string();
    for rebuild in [false, true] {
        if rebuild {
            std::fs::remove_file(&path).unwrap();
            polylogue_testkit::delete_index(&w.root);
        }
        let (mut engine, _lock) = engine(&w, 1024);
        if rebuild {
            assert!(engine.run_until_idle().unwrap().errors.is_empty());
        } else {
            assert!(
                engine
                    .import(std::slice::from_ref(&path))
                    .unwrap()
                    .work
                    .errors
                    .is_empty()
            );
        }
        assert_eq!(
            w.count(&format!(
                "SELECT count(*) AS n FROM inputs.container
                 WHERE hash = x'{id}' AND format = 'zip' AND member_count = 3 AND length = {}",
                original.len()
            )),
            1
        );
        assert_eq!(
            w.count(&format!(
                "SELECT count(*) AS n FROM inputs.container_member
                 WHERE container = x'{id}' AND kind = 'file' AND input IS NOT NULL"
            )),
            3
        );
        let reader = engine.reads.reader().unwrap();
        assert!(
            reader.latest_chain(&id).unwrap().is_none(),
            "the ZIP itself is no input"
        );
        for member in [b"first member".as_slice(), b"second member".as_slice()] {
            let input = blake3::hash(member).to_hex().to_string();
            let stored = reader
                .latest_chain(&input)
                .unwrap()
                .expect("a stored member");
            let bytes = reader
                .stored_range(&input, stored.chain, 0, stored.stored, &engine.blobs)
                .unwrap();
            assert_eq!(bytes, member);
        }
    }
}

#[test]
fn unreadable_or_encrypted_zip_population_refuses_before_any_public_install() {
    for encrypted in [false, true] {
        let w = ClaudeHome::new();
        let (path, mut original) = archive(&w);
        if encrypted {
            // The declared traditional-encryption flag requires a password.
            original[6] |= 1;
            let directory = original
                .windows(4)
                .position(|bytes| bytes == b"PK\x01\x02")
                .unwrap();
            original[directory + 8] |= 1;
        } else {
            let start = original
                .windows(b"second member".len())
                .position(|bytes| bytes == b"second member")
                .unwrap();
            original[start] ^= 1; // preserve the declared CRC, making this member unreadable.
        }
        std::fs::write(&path, &original).unwrap();
        let (mut engine, _lock) = engine(&w, 1024);
        assert_eq!(engine.import(&[path]).unwrap().refused.len(), 1);
        for table in [
            "input",
            "revision",
            "extent",
            "blob",
            "observation",
            "container",
            "container_member",
        ] {
            assert_eq!(
                w.count(&format!("SELECT count(*) AS n FROM inputs.{table}")),
                0,
                "{table}"
            );
        }
        for bytes in [original.as_slice(), b"first member".as_slice()] {
            assert!(matches!(
                engine.blobs.extent(&hashed_blobs::Hash::of(bytes)),
                Err(polylogue_store::StoreError::NotFound(_))
            ));
        }
    }
}

#[test]
fn raw_name_bytes_stay_apart_from_the_decoded_name() {
    let w = ClaudeHome::new();
    let (path, mut original) = archive(&w);
    original[7] &= !8;
    original[30] = 0xff;
    let central = original
        .windows(4)
        .position(|bytes| bytes == b"PK\x01\x02")
        .unwrap();
    original[central + 9] &= !8;
    original[central + 46] = 0xff;
    std::fs::write(&path, &original).unwrap();
    let (mut e, _lock) = engine(&w, 1024);
    assert!(e.import(&[path]).unwrap().work.errors.is_empty());
    let mut container = zip::ZipArchive::new(std::io::Cursor::new(&original)).unwrap();
    let raw = container.by_index(0).unwrap().name_raw().to_vec();
    assert_eq!(raw[0], 0xff);
    assert!(std::str::from_utf8(&raw).is_err());
    let id = blake3::hash(&original).to_hex().to_string();
    let rows = e
        .reads
        .reader()
        .unwrap()
        .query(
            &format!(
                "SELECT lower(hex(m.path_bytes)) AS raw, json_extract(o.details_json, '$.import.member') AS name
                 FROM inputs.container_member m JOIN inputs.observation o ON o.input = m.input
                 WHERE m.container = x'{id}' AND m.position = 0"
            ),
            &[],
        )
        .unwrap();
    // The record keeps the raw name bytes; the import member's name writes
    // every byte of a name that is not UTF-8 as %XX.
    let lower: String = raw.iter().map(|byte| format!("{byte:02x}")).collect();
    assert_eq!(rows[0]["raw"], lower);
    let shown: String = raw.iter().map(|byte| format!("%{byte:02X}")).collect();
    assert_eq!(rows[0]["name"], shown);
}

#[test]
fn duplicate_zip_names_keep_every_attachment_at_its_original_position() {
    let w = ClaudeHome::new();
    let (path, mut bytes) = archive(&w);
    // The ZIP writer requires distinct names. Both name fields have the same
    // width, so change the second entry's name in its local and central headers.
    let original = b"file-two.dat";
    let copies: Vec<_> = bytes
        .windows(original.len())
        .enumerate()
        .filter_map(|(at, name)| (name == original).then_some(at))
        .collect();
    assert_eq!(copies.len(), 2);
    for at in copies {
        bytes[at..at + original.len()].copy_from_slice(b"file-one.dat");
    }
    std::fs::write(&path, &bytes).unwrap();
    let archive_hash = polylogue_model::BlobHash::of(&bytes);
    let (mut e, _lock) = engine(&w, 1024);
    let report = e.import(&[path]).unwrap();
    assert!(report.refused.is_empty(), "{:?}", report.refused);
    assert!(report.work.errors.is_empty(), "{:?}", report.work.errors);
    assert_eq!(report.imported.len(), 3);
    let positions: Vec<_> = report
        .members
        .iter()
        .filter(|member| member.path.ends_with("file-one.dat"))
        .map(|member| {
            let entry = member.container_member.as_ref().unwrap();
            assert_eq!(entry.container, archive_hash);
            entry.position
        })
        .collect();
    assert_eq!(positions, [0, 1]);
    let reader = e.reads.reader().unwrap();
    let rows = reader
        .query(
            &format!(
                "SELECT position, CAST(path_bytes AS TEXT) AS name, input
                 FROM inputs.container_member WHERE container = x'{archive_hash}' AND position < 2
                 ORDER BY position"
            ),
            &[],
        )
        .unwrap();
    for (position, bytes) in [b"first member".as_slice(), b"second member"]
        .into_iter()
        .enumerate()
    {
        let id = polylogue_model::BlobHash::of(bytes).to_string();
        assert_eq!(
            rows[position],
            serde_json::json!({"position": position, "name": "file-one.dat", "input": id})
        );
        let chain = reader.latest_chain(&id).unwrap().unwrap();
        assert_eq!(
            reader
                .stored_range(&id, chain.chain, 0, chain.stored, &e.blobs)
                .unwrap(),
            bytes
        );
    }
}

#[test]
fn identical_and_changed_containers_keep_imports_while_sharing_member_bytes() {
    let w = ClaudeHome::new();
    let (path, original) = archive(&w);
    let other = w.dir.path().join("second.zip");
    let (mut e, _lock) = engine(&w, 1024);
    assert!(
        e.import(std::slice::from_ref(&path))
            .unwrap()
            .work
            .errors
            .is_empty()
    );
    let observed = w.count("SELECT count(*) AS n FROM inputs.observation");
    assert!(e.import(&[path]).unwrap().work.errors.is_empty());
    assert_eq!(
        w.count("SELECT count(*) AS n FROM inputs.observation"),
        observed
    );
    std::fs::write(&other, &original).unwrap();
    assert!(
        e.import(std::slice::from_ref(&other))
            .unwrap()
            .work
            .errors
            .is_empty()
    );
    let mut changed = original;
    *changed.last_mut().unwrap() ^= 1;
    std::fs::write(&other, changed).unwrap();
    assert!(e.import(&[other]).unwrap().work.errors.is_empty());
    // Three members stored once; the two containers recorded, not stored.
    // The changed container is another import of the same members.
    assert_eq!(w.count("SELECT count(*) AS n FROM inputs.input"), 3);
    assert_eq!(w.count("SELECT count(*) AS n FROM inputs.revision"), 3);
    assert_eq!(w.count("SELECT count(*) AS n FROM inputs.observation"), 9);
    assert_eq!(w.count("SELECT count(*) AS n FROM inputs.container"), 2);
    assert_eq!(
        w.count("SELECT count(*) AS n FROM inputs.container_member"),
        6
    );
    assert_eq!(
        w.count("SELECT count(DISTINCT json_extract(details_json,'$.import.import_id')) AS n FROM inputs.observation"),
        3
    );
}
