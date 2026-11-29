use super::*;
use polylogue_testkit::ClaudeHome;
use std::io::Write;

fn archive(w: &ClaudeHome) -> (PathBuf, Vec<u8>) {
    let path = w.dir.path().join("export.zip");
    let mut zip = zip::ZipWriter::new(std::fs::File::create(&path).unwrap());
    zip.set_comment("synthetic original container metadata");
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

#[test]
fn original_zip_bytes_survive_provider_removal_and_rebuild() {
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
            assert!(engine.run_pass().unwrap().errors.is_empty());
        } else {
            assert!(
                engine
                    .import(std::slice::from_ref(&path))
                    .unwrap()
                    .pass
                    .errors
                    .is_empty()
            );
        }
        let reader = engine.reads.reader().unwrap();
        let stored = reader
            .latest_chain(&id)
            .unwrap()
            .expect("original ZIP input must be stored");
        let bytes = reader
            .stored_range(&id, stored.chain, 0, stored.stored, &engine.blobs)
            .unwrap();
        assert_eq!(
            bytes, original,
            "regenerating equal members does not preserve original ZIP metadata"
        );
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
            "observation_container",
        ] {
            assert_eq!(
                w.count(&format!("SELECT count(*) AS n FROM a.{table}")),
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
    assert!(e.import(&[path]).unwrap().pass.errors.is_empty());
    let reader = e.reads.reader().unwrap();
    let id = blake3::hash(&original).to_hex().to_string();
    let input = reader.latest_chain(&id).unwrap().unwrap();
    let stored = reader
        .stored_range(&id, input.chain, 0, input.stored, &e.blobs)
        .unwrap();
    assert_eq!(stored, original);
    let mut container = zip::ZipArchive::new(std::io::Cursor::new(stored)).unwrap();
    let member = container.by_index(0).unwrap();
    assert_eq!(member.name_raw()[0], 0xff);
    assert!(std::str::from_utf8(member.name_raw()).is_err());
    let names=reader.query("SELECT json_extract(o.details_json,'$.import.member') AS name FROM a.observation_container c JOIN inputs.observation o ON o.id=c.observation_id WHERE c.member_position=0",&[]).unwrap();
    assert_eq!(
        names[0]["name"],
        member.name(),
        "the scalar is a decoded display value, not raw name bytes"
    );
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
            .pass
            .errors
            .is_empty()
    );
    let observed = w.count("SELECT count(*) AS n FROM inputs.observation");
    assert!(e.import(&[path]).unwrap().pass.errors.is_empty());
    assert_eq!(
        w.count("SELECT count(*) AS n FROM inputs.observation"),
        observed
    );
    std::fs::write(&other, &original).unwrap();
    assert!(
        e.import(std::slice::from_ref(&other))
            .unwrap()
            .pass
            .errors
            .is_empty()
    );
    let mut changed = original;
    *changed.last_mut().unwrap() ^= 1;
    std::fs::write(&other, changed).unwrap();
    assert!(e.import(&[other]).unwrap().pass.errors.is_empty());
    assert_eq!(w.count("SELECT count(*) AS n FROM inputs.input"), 5);
    assert_eq!(w.count("SELECT count(*) AS n FROM inputs.revision"), 5);
    assert_eq!(w.count("SELECT count(*) AS n FROM inputs.observation"), 12);
    assert_eq!(
        w.count("SELECT count(*) AS n FROM a.observation_container"),
        9
    );
    assert_eq!(
        w.count("SELECT count(DISTINCT container_input) AS n FROM a.observation_container"),
        2
    );
    assert_eq!(w.count("SELECT count(DISTINCT json_extract(o.details_json,'$.import.import_id')) AS n FROM a.observation_container c JOIN inputs.observation o ON o.id=c.observation_id"),3);
}
