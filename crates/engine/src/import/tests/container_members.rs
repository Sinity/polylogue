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

#[test]
fn equal_nested_positions_keep_separate_empty_receipts_across_mixed_retry_and_restart() {
    let w = ClaudeHome::new();
    let nested = w.dir.path().join("nested.zip");
    let mut zip = zip::ZipWriter::new(std::fs::File::create(&nested).unwrap());
    zip.start_file(
        "conversations.json",
        zip::write::SimpleFileOptions::default(),
    )
    .unwrap();
    zip.write_all(br#"[{"conversation_id":"nested","mapping":{},"current_node":null}]"#)
        .unwrap();
    zip.start_file("file-Empty.dat", zip::write::SimpleFileOptions::default())
        .unwrap();
    zip.finish().unwrap();
    let nested = std::fs::read(nested).unwrap();
    let path = w.dir.path().join("outer.tar");
    let mut tar = tar::Builder::new(std::fs::File::create(&path).unwrap());
    for _ in 0..2 {
        let mut header = tar::Header::new_gnu();
        header.set_size(nested.len() as u64);
        header.set_mode(0o600);
        header.set_cksum();
        tar.append_data(&mut header, "same.zip", nested.as_slice())
            .unwrap();
    }
    tar.finish().unwrap();

    let outer_hash = polylogue_model::BlobHash::of(&std::fs::read(&path).unwrap()).to_string();
    let nested_hash = polylogue_model::BlobHash::of(&nested).to_string();
    let empty_hash = polylogue_model::BlobHash::of(b"").to_string();
    let empty_observations = || {
        w.read(|reader| {
            reader.query(
                "SELECT id, json_extract(details_json, '$.import_container') AS positions
                 FROM inputs.observation WHERE input=?1 ORDER BY id",
                &[polylogue_store::read::SqlValue::Text(empty_hash.clone())],
            )
        })
    };
    let initial;
    {
        let (mut engine, _lock) = engine(&w, 1024);
        let report = engine.import(std::slice::from_ref(&path)).unwrap();
        assert!(report.work.errors.is_empty(), "{report:?}");
        assert!(report.refused.is_empty(), "{report:?}");
        assert_eq!(report.members.len(), 4);
        let empty_paths: Vec<_> = report
            .members
            .iter()
            .filter(|member| member.path.ends_with("file-Empty.dat"))
            .map(|member| &member.path)
            .collect();
        assert_eq!(empty_paths.len(), 2);
        assert_eq!(empty_paths[0], empty_paths[1]);
        initial = empty_observations();
        let mut positions: Vec<serde_json::Value> = initial
            .iter()
            .map(|row| serde_json::from_str(row["positions"].as_str().unwrap()).unwrap())
            .collect();
        positions.sort_by_key(|place| place[0][1].as_u64().unwrap());
        assert_eq!(
            positions,
            [
                serde_json::json!([[outer_hash, 0], [nested_hash, 1]]),
                serde_json::json!([[outer_hash, 1], [nested_hash, 1]]),
            ]
        );
        assert_eq!(
            w.count(&format!(
                "SELECT count(*) AS n FROM inputs.blob WHERE length=0 AND hash=x'{empty_hash}'"
            )),
            1
        );
        assert_eq!(
            w.count(&format!(
                "SELECT count(*) AS n FROM inputs.extent WHERE input='{empty_hash}'"
            )),
            0
        );
    }

    let extra = w.dir.path().join("extra.zip");
    std::fs::write(&extra, &nested).unwrap();
    let new = w.dir.path().join("new.json");
    let body = br#"{"conversation_id":"new","mapping":{},"current_node":null}"#;
    std::fs::write(&new, body).unwrap();
    let (mut engine, _lock) = engine(&w, 1024);
    engine.config.clock =
        polylogue_model::WallClock::fixed("2026-10-08T10:00:00Z".parse().unwrap());
    let report = engine.import(&[path, extra, new.clone()]).unwrap();
    assert!(report.work.errors.is_empty(), "{report:?}");
    assert!(report.refused.is_empty(), "{report:?}");
    assert_eq!(report.already_stored.len(), 6);
    assert_eq!(report.imported, [new]);
    assert_eq!(report.work.bytes_stored, body.len() as u64);
    let observed = empty_observations();
    assert_eq!(&observed[..2], initial.as_slice());
    assert_eq!(observed.len(), 3);
    assert_eq!(w.count("SELECT count(*) AS n FROM inputs.revision"), 3);
    assert_eq!(w.count("SELECT count(*) AS n FROM inputs.observation"), 7);
}

#[test]
fn a_package_refusal_rolls_back_its_members_while_another_path_commits() {
    let w = ClaudeHome::new();
    let (path, original) = archive(&w);
    let neighbor = w.dir.path().join("neighbor.json");
    std::fs::write(
        &neighbor,
        br#"{"conversation_id":"neighbor","mapping":{},"current_node":null}"#,
    )
    .unwrap();
    let hash = blake3::hash(b"second member").to_hex();
    let (mut engine, _lock) = engine(&w, 1024);
    let conn = rusqlite::Connection::open(w.root.join("archive/inputs.db")).unwrap();
    conn.execute_batch(&format!(
        "CREATE TRIGGER reject_member BEFORE INSERT ON input WHEN NEW.id='{hash}'
         BEGIN SELECT RAISE(ABORT,'synthetic package refusal'); END;"
    ))
    .unwrap();
    let report = engine.import(&[path.clone(), neighbor.clone()]).unwrap();
    assert_eq!(report.imported, [neighbor]);
    assert_eq!(report.work.errors.len(), 3, "{report:?}");
    assert!(
        report
            .work
            .errors
            .iter()
            .all(|error| error.code == polylogue_model::Code::Conflict)
    );
    assert_eq!(
        w.count(&format!(
            "SELECT count(*) AS n FROM inputs.blob WHERE hash=x'{hash}'"
        )),
        1
    );
    assert_eq!(w.count("SELECT count(*) AS n FROM inputs.input"), 1);
    assert_eq!(w.count("SELECT count(*) AS n FROM inputs.observation"), 1);
    assert_eq!(w.count("SELECT count(*) AS n FROM inputs.container"), 0);
    let zip = blake3::hash(&original).to_hex();
    assert_eq!(
        w.count(&format!(
            "SELECT count(*) AS n FROM inputs.container_member WHERE container=x'{zip}'"
        )),
        0
    );
    conn.execute_batch("DROP TRIGGER reject_member").unwrap();
    let retry = engine.import(&[path]).unwrap();
    assert!(retry.work.errors.is_empty(), "{retry:?}");
    assert_eq!(retry.imported.len(), 3);
    assert_eq!(w.count("SELECT count(*) AS n FROM inputs.observation"), 4);
}

#[test]
fn sidecar_receipts_in_either_order_share_bytes_but_not_interpretations() {
    use polylogue_store::assets::ImportAssetState;
    const NAMES: &str = "conversation_asset_file_names.json";
    const LIBRARY: &str = "library_files.json";
    let body = br#"{"file-First.dat":"first.png"}"#;
    for roles in [[NAMES, LIBRARY], [LIBRARY, NAMES]] {
        let w = ClaudeHome::new();
        let input = polylogue_model::BlobHash::of(body).to_string();
        {
            let (mut engine, _lock) = engine(&w, 1024);
            engine.run_until_idle().unwrap();
            for (index, member) in ["ordinary.dat", roles[0], roles[1], NAMES]
                .into_iter()
                .enumerate()
            {
                let namespace = format!("scope-{index}");
                let staged = engine.archive.prepare_bytes(body.as_slice()).unwrap();
                let batch = engine.file_import().import_batch(
                    &w.dir.path().join(member),
                    polylogue_sources::origin::by_name(KEPT).unwrap(),
                    Some(polylogue_store::ImportMember {
                        version: 1,
                        import_id: namespace.clone(),
                        member: member.into(),
                        format: None,
                        authorship: None,
                        not_expanded: None,
                    }),
                    None,
                    staged.hash(),
                    staged.len(),
                );
                let mut admitted = engine
                    .writer
                    .archive()
                    .commit_group(vec![PreparedBatch::new(batch, vec![staged])])
                    .unwrap();
                let stored = admitted.outcome.pop().unwrap().unwrap();
                assert_eq!(stored.input, input);
                engine.writer.followed(admitted.position, None).unwrap();
                let role = (index != 0).then_some(member);
                let state = |engine: &Engine| {
                    engine
                        .reads
                        .reader()
                        .unwrap()
                        .import_asset_state(&stored, &namespace, member, role)
                        .unwrap()
                };
                if index == 1 || index == 2 {
                    assert!(matches!(state(&engine), ImportAssetState::Pending));
                } else {
                    assert!(matches!(state(&engine), ImportAssetState::Ready));
                }
                let report = engine.run_until_idle().unwrap();
                if member == LIBRARY {
                    assert!(
                        matches!(state(&engine),ImportAssetState::Failed(error) if error.contains("asset sidecar"))
                    );
                } else {
                    assert!(report.errors.is_empty(), "{report:?}");
                    assert!(matches!(state(&engine), ImportAssetState::Ready));
                }
            }
        }
        for reset in [false, true] {
            if reset {
                polylogue_testkit::delete_index(&w.root);
            }
            let (mut engine, _lock) = engine(&w, 1024);
            engine.run_until_idle().unwrap();
            assert_eq!(w.count("SELECT count(*) AS n FROM inputs.revision"), 1);
            assert_eq!(w.count("SELECT count(*) AS n FROM import_member"), 4);
            assert_eq!(w.count("SELECT count(*) AS n FROM import_asset_sidecar"), 2);
            assert_eq!(
                w.count("SELECT count(*) AS n FROM import_asset_sidecar WHERE sidecar='library_files.json' AND error IS NOT NULL"),
                1
            );
            assert_eq!(
                w.count("SELECT count(*) AS n FROM import_asset_metadata WHERE sidecar='conversation_asset_file_names.json' AND name='first.png'"),
                1
            );
            // The bytes are no Library list: read as one, they give nothing.
            assert_eq!(w.count("SELECT count(*) AS n FROM document"), 0);
        }
    }
}

#[test]
fn malformed_sidecar_after_a_valid_entry_never_publishes_the_prefix() {
    let w = ClaudeHome::new();
    let export = w.dir.path().join("export");
    std::fs::create_dir(&export).unwrap();
    std::fs::write(
        export.join("conversations.json"),
        br#"[{"id":"synthetic","current_node":"a","mapping":{"a":{"id":"a","parent":null,
             "children":[],"message":{"id":"one","author":{"role":"user"},"metadata":{},
             "content":{"content_type":"text","parts":["example"]}}}}}]"#,
    )
    .unwrap();
    std::fs::write(
        export.join("conversation_asset_file_names.json"),
        br#"{"file-First.dat":"must-not-leak.png"} trailing"#,
    )
    .unwrap();
    let (mut engine, _lock) = engine(&w, 1024);
    let report = engine.import(&[export]).unwrap();
    assert!(matches!(
        &report.readable,
        Readable::Incomplete { pending, failed }
            if pending.is_empty() && !failed.is_empty()
    ));
    assert_eq!(
        w.count("SELECT count(*) AS n FROM import_asset_metadata"),
        0
    );
    assert_eq!(
        w.count("SELECT count(*) AS n FROM import_asset_sidecar WHERE error IS NOT NULL"),
        1
    );
    assert!(engine.run_until_idle().unwrap().errors.is_empty());
}

/// A container's directory entries are recorded even when the member
/// handed on first is refused, each at its own position, and the refused
/// member keeps its place in the listing with no input.
#[test]
fn directories_survive_a_refused_first_member() {
    let w = ClaudeHome::new();
    let path = w.dir.path().join("takeout.zip");
    let mut zip = zip::ZipWriter::new(std::fs::File::create(&path).unwrap());
    let at = |year| {
        zip::write::SimpleFileOptions::default()
            .last_modified_time(zip::DateTime::from_date_and_time(year, 1, 1, 0, 0, 0).unwrap())
    };
    zip.add_directory("Takeout/", at(2025)).unwrap();
    zip.add_directory("Takeout/Mail/", at(2025)).unwrap();
    zip.start_file("Takeout/Mail/message.json", at(2026))
        .unwrap();
    zip.write_all(b"{\"synthetic\":true}").unwrap();
    zip.add_directory("Takeout/NotebookLM/", at(2025)).unwrap();
    zip.start_file("Takeout/NotebookLM/data.bin", at(2020))
        .unwrap();
    zip.write_all(b"synthetic notebook bytes").unwrap();
    zip.finish().unwrap();
    let (mut engine, _lock) = engine(&w, 1024);
    let report = engine.import(std::slice::from_ref(&path)).unwrap();
    assert_eq!(
        report
            .members
            .iter()
            .map(|member| member.class.as_str())
            .filter(|class| *class == "refused")
            .count(),
        1
    );
    let reader = engine.reads.reader().unwrap();
    let directories: Vec<(i64, String)> = reader
        .query(
            "SELECT position, CAST(path_bytes AS TEXT) AS path FROM inputs.container_member
             WHERE kind = 'directory' ORDER BY position",
            &[],
        )
        .unwrap()
        .into_iter()
        .map(|row| {
            (
                row["position"].as_i64().unwrap(),
                row["path"].as_str().unwrap().to_owned(),
            )
        })
        .collect();
    assert_eq!(
        directories,
        [
            (0, "Takeout/".to_owned()),
            (1, "Takeout/Mail/".to_owned()),
            (3, "Takeout/NotebookLM/".to_owned()),
        ]
    );
    drop(reader);
    let files: Vec<(i64, bool)> = listing(&engine)
        .into_iter()
        .filter(|(_, kind, _, _)| kind == "file")
        .map(|(position, _, _, stored)| (position, stored))
        .collect();
    assert_eq!(files.len(), 2);
    assert_eq!(files.iter().filter(|(_, stored)| !stored).count(), 1);
}

/// Every entry of a container's listing, in order: kind, path and whether
/// an input carries it.
fn listing(engine: &Engine) -> Vec<(i64, String, String, bool)> {
    engine
        .reads
        .reader()
        .unwrap()
        .query(
            "SELECT position, kind, CAST(path_bytes AS TEXT) AS path, input IS NOT NULL AS stored
             FROM inputs.container_member ORDER BY container, position",
            &[],
        )
        .unwrap()
        .into_iter()
        .map(|row| {
            (
                row["position"].as_i64().unwrap(),
                row["kind"].as_str().unwrap().to_owned(),
                row["path"].as_str().unwrap().to_owned(),
                row["stored"].as_i64().unwrap() == 1,
            )
        })
        .collect()
}

fn containers(engine: &Engine) -> i64 {
    engine
        .reads
        .reader()
        .unwrap()
        .query("SELECT count(*) AS n FROM inputs.container", &[])
        .unwrap()[0]["n"]
        .as_i64()
        .unwrap()
}

/// A container none of whose members is stored is still recorded, with its
/// directories and its refused members, and the same bytes imported again
/// add nothing.
#[test]
fn a_container_with_no_stored_member_keeps_its_listing() {
    let w = ClaudeHome::new();
    let directories_only = w.dir.path().join("folders.zip");
    let mut zip = zip::ZipWriter::new(std::fs::File::create(&directories_only).unwrap());
    zip.add_directory("Export/", zip::write::SimpleFileOptions::default())
        .unwrap();
    zip.add_directory("Export/Empty/", zip::write::SimpleFileOptions::default())
        .unwrap();
    zip.finish().unwrap();
    let refused_only = w.dir.path().join("refused.tar");
    let mut tar = tar::Builder::new(std::fs::File::create(&refused_only).unwrap());
    let mut header = tar::Header::new_gnu();
    header.set_entry_type(tar::EntryType::Directory);
    header.set_size(0);
    header.set_mode(0o755);
    header.set_mtime(0);
    tar.append_data(&mut header, "Notes/", std::io::empty())
        .unwrap();
    let body = b"synthetic unrecognised bytes";
    let mut header = tar::Header::new_gnu();
    header.set_size(body.len() as u64);
    header.set_mode(0o644);
    header.set_mtime(0);
    tar.append_data(&mut header, "Notes/data.bin", body.as_slice())
        .unwrap();
    tar.into_inner().unwrap();

    let (mut engine, _lock) = engine(&w, 1024);
    let paths = [directories_only, refused_only];
    let report = engine.import(&paths).unwrap();
    assert_eq!(
        report
            .members
            .iter()
            .filter(|member| member.class == "refused")
            .count(),
        1
    );
    assert_eq!(containers(&engine), 2);
    let mut recorded = listing(&engine);
    recorded.sort();
    assert_eq!(
        recorded,
        [
            (0, "directory".to_owned(), "Export/".to_owned(), false),
            (0, "directory".to_owned(), "Notes/".to_owned(), false),
            (1, "directory".to_owned(), "Export/Empty/".to_owned(), false),
            (1, "file".to_owned(), "Notes/data.bin".to_owned(), false),
        ]
    );
    let length: i64 = engine
        .reads
        .reader()
        .unwrap()
        .query(
            "SELECT length FROM inputs.container_member WHERE kind = 'file'",
            &[],
        )
        .unwrap()[0]["length"]
        .as_i64()
        .unwrap();
    assert_eq!(length, body.len() as i64);

    engine.import(&paths).unwrap();
    assert_eq!(containers(&engine), 2);
    let mut again = listing(&engine);
    again.sort();
    assert_eq!(again, recorded);
}
