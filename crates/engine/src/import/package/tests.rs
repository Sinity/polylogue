use super::*;
use std::io::Write;
const CHAT: &str =
    r#"[{"title":"Example","conversation_id":"one","current_node":"root","mapping":{}}]"#;

fn zip(path: &Path, files: &[(&str, &[u8])]) {
    let mut zip = zip::ZipWriter::new(std::fs::File::create(path).unwrap());
    for (name, body) in files {
        zip.start_file(*name, zip::write::SimpleFileOptions::default())
            .unwrap();
        zip.write_all(body).unwrap();
    }
    zip.finish().unwrap();
}

/// What a whole walk found, collected: the members, and the files of a
/// directory refused on their own.
struct Staged {
    members: Vec<Member>,
    refused: Vec<(PathBuf, std::io::Error)>,
}

/// Walks `path` and collects every member.
fn stage(path: &Path, archive: &HomePaths, origin: Option<&str>) -> std::io::Result<Staged> {
    let mut members = Vec::new();
    let options = crate::ImportOptions {
        origin: origin.map(str::to_owned),
        ..Default::default()
    };
    let refused = walk(path, archive, &options, &mut |walked| {
        if let Walked::Member(member) = walked {
            members.push(*member);
        }
        Ok(())
    })?;
    Ok(Staged { members, refused })
}

/// The members `stage` finds, refusing the whole import on any refusal.
fn staged(path: &Path, archive: &HomePaths, origin: Option<&str>) -> std::io::Result<Vec<Member>> {
    let staged = stage(path, archive, origin)?;
    if let Some((file, reason)) = staged.refused.first() {
        return Err(std::io::Error::other(format!(
            "{}: {reason}",
            file.display()
        )));
    }
    Ok(staged.members)
}

/// The origin of the member whose path ends in `suffix`.
fn origin_of(members: &[Member], suffix: &str) -> Option<&'static str> {
    members
        .iter()
        .find(|member| member.path.to_string_lossy().ends_with(suffix))
        .expect("a member with that path")
        .origin
        .map(|origin| origin.name)
}

/// A member's raw name in its container.
fn path_bytes(member: &Member) -> Option<Vec<u8>> {
    member
        .in_container
        .as_ref()
        .map(|container| container.path_bytes.clone())
}

#[test]
fn declared_bodies_remain_opaque_even_when_they_are_containers() {
    use polylogue_model::BlobHash;
    use polylogue_model::bundle::{
        BlobRecord, Counts, FileDescriptor, InventoryRecord, MemberKind, Record,
    };
    use serde_json::json;

    let scratch = tempfile::tempdir().unwrap();
    let archive = HomePaths::of(&scratch.path().join("encoded"));
    let root = scratch.path().join("bundle");
    std::fs::create_dir_all(root.join("blobs")).unwrap();
    let upload = scratch.path().join("upload.zip");
    zip(&upload, &[("conversations.json", CHAT.as_bytes())]);
    let body = std::fs::read(upload).unwrap();
    let hash = BlobHash::of(&body);
    let file = FileDescriptor {
        path: format!("blobs/{hash}"),
        hash,
        size: body.len() as u64,
    };
    std::fs::write(root.join(&file.path), &body).unwrap();
    let record = Record::Blob(BlobRecord {
        reference: format!("blob:{hash}"),
        file: file.clone(),
    });
    let deliver = |kind: Option<MemberKind>| {
        let inventory = kind.map(|kind| {
            let bytes = serde_json::to_vec(&InventoryRecord {
                kind,
                reference: None,
                file: file.clone(),
            })
            .unwrap();
            std::fs::write(root.join("inventory.jsonl"), &bytes).unwrap();
            FileDescriptor {
                path: "inventory.jsonl".into(),
                hash: BlobHash::of(&bytes),
                size: bytes.len() as u64,
            }
        });
        let manifest = json!({"record":"manifest","data":{
            "format":"polylogue-bundle","version":polylogue_model::bundle::VERSION,
            "selection":{"kind":"query","query":"0".repeat(64)},"selector":"synthetic",
            "ran_at":"2026-01-01T00:00:00Z",
            "read_position":{"index_instance":"synthetic","index":1,"inputs":1,"authored":0,"queries":0},
            "counts":Counts { blobs: 1, ..Counts::default() },
            "flags":{"format":"jsonl","with_blobs":true,"read":{"view":"transcript"}},
            "enabled_alternates":[],"author":"operator","inventory":inventory
        }});
        let primary = format!("{manifest}\n{}\n", serde_json::to_string(&record).unwrap());
        std::fs::write(root.join("records.jsonl"), primary).unwrap();
        staged(&root, &archive, None)
    };
    for kind in [None, Some(MemberKind::Blob)] {
        let members = deliver(kind).unwrap();
        assert_eq!(members.len(), if kind.is_some() { 3 } else { 2 });
        let kept = members
            .iter()
            .find(|m| m.path == root.join(&file.path))
            .unwrap();
        assert_eq!(kept.origin.unwrap().name, KEPT);
        let mut received = Vec::new();
        kept.bytes
            .reader()
            .unwrap()
            .read_to_end(&mut received)
            .unwrap();
        assert_eq!(received, body);
    }
    let error = deliver(Some(MemberKind::Rendered)).err().unwrap();
    assert!(error.to_string().contains("non-blob member"), "{error}");
    std::fs::write(root.join(&file.path), b"different bytes").unwrap();
    let error = deliver(Some(MemberKind::Blob)).err().unwrap();
    assert!(error.to_string().contains("hash or size"), "{error}");
}

#[test]
fn import_every_structure_keeps_package_assets_and_refuses_unknown() {
    let scratch = tempfile::tempdir().unwrap();
    let source = scratch.path().join("export.zip");
    zip(
        &source,
        &[
            ("conversations.json", CHAT.as_bytes()),
            ("chat.html", b"<html>archive</html>"),
            ("asset.dat", b"asset"),
        ],
    );
    let members = staged(
        &source,
        &HomePaths::of(&scratch.path().join("encoded")),
        None,
    )
    .unwrap();
    let names: Vec<_> = members.iter().map(|m| m.origin.map(|o| o.name)).collect();
    assert_eq!(
        names,
        [Some("chatgpt"), Some("export-file"), Some("export-file")]
    );
    let unknown = scratch.path().join("unknown.jsonl");
    std::fs::write(&unknown, "{\"type\":\"user\",\"message\":{}}\n").unwrap();
    assert!(
        staged(
            &unknown,
            &HomePaths::of(&scratch.path().join("encoded")),
            None
        )
        .unwrap()[0]
            .origin
            .is_none()
    );
    assert_eq!(
        staged(
            &unknown,
            &HomePaths::of(&scratch.path().join("encoded")),
            Some("claude-code")
        )
        .unwrap()[0]
            .origin
            .unwrap()
            .name,
        "claude-code"
    );
}

/// A container is recorded, not stored, so its import names no stored
/// original; a file imported on its own is its own original.
#[test]
fn the_import_reply_names_a_stored_original_only_for_a_file_imported_alone() {
    let home = polylogue_testkit::ClaudeHome::new();
    let path = home.dir.path().join("export.zip");
    zip(&path, &[("conversations.json", CHAT.as_bytes())]);
    let container = polylogue_model::BlobHash::of(&std::fs::read(&path).unwrap());
    let (mut engine, _lock) = crate::import::tests::engine(&home, 64);
    let paths = std::slice::from_ref(&path);

    let preview = engine
        .import_with_options(
            paths,
            &crate::ImportOptions {
                dry_run: true,
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(preview.packages[0].original, None);

    let first = engine.import(paths).unwrap();
    assert!(first.work.errors.is_empty(), "{first:?}");
    assert_eq!(first.packages[0].original, None);
    let member = PathBuf::from(format!("{}!/conversations.json", path.display()));
    assert_eq!(first.imported, std::slice::from_ref(&member));
    assert_eq!(
        home.count(&format!(
            "SELECT count(*) AS n FROM inputs.container WHERE hash = x'{container}'"
        )),
        1
    );

    let repeated = engine.import(paths).unwrap();
    assert!(repeated.work.errors.is_empty(), "{repeated:?}");
    assert_eq!(repeated.already_stored, [member]);
    assert_eq!(repeated.packages[0].original, None);

    let alone = home.dir.path().join("conversations.json");
    std::fs::write(&alone, CHAT).unwrap();
    let file = engine.import(std::slice::from_ref(&alone)).unwrap();
    assert_eq!(
        file.packages[0].original,
        Some(polylogue_model::BlobHash::of(CHAT.as_bytes()))
    );
}

#[test]
fn nested_tar_and_compressed_tar_keep_originals_and_decoded_members() {
    let scratch = tempfile::tempdir().unwrap();
    let source = scratch.path().join("nested.zip");
    let mut tar = tar::Builder::new(Vec::new());
    let mut header = tar::Header::new_gnu();
    header.set_size(CHAT.len() as u64);
    header.set_mode(0o600);
    header.set_cksum();
    tar.append_data(&mut header, "conversations.json", CHAT.as_bytes())
        .unwrap();
    let bytes = tar.into_inner().unwrap();
    let zst = zstd::stream::encode_all(bytes.as_slice(), 1).unwrap();
    zip(
        &source,
        &[
            ("bundle/file_example-import.tar.zst", &zst),
            ("account/conversations.json", CHAT.as_bytes()),
        ],
    );
    let members = staged(
        &source,
        &HomePaths::of(&scratch.path().join("encoded")),
        None,
    )
    .unwrap();
    // Only files are members; the zip and the tar inside it are records.
    assert_eq!(members.len(), 2);
    let nested = members
        .iter()
        .find(|member| {
            member
                .in_container
                .as_ref()
                .is_some_and(|container| container.format == "tar.zst")
        })
        .unwrap();
    assert_eq!(nested.origin.unwrap().name, "chatgpt");
    let within = nested
        .in_container
        .as_ref()
        .and_then(|container| container.within.as_deref())
        .unwrap();
    assert_eq!(
        (within.format.as_str(), within.kind.as_str()),
        ("zip", "container")
    );
}

/// A ZIP's members are staged conversations first, the newest first by the
/// times the container states, and attachments after, whatever their order
/// in the container; each records where it sits in the container.
#[test]
fn zip_members_are_staged_newest_first_with_attachments_last() {
    let scratch = tempfile::tempdir().unwrap();
    let source = scratch.path().join("export.zip");
    let at = |year| {
        zip::write::SimpleFileOptions::default()
            .last_modified_time(zip::DateTime::from_date_and_time(year, 1, 1, 0, 0, 0).unwrap())
    };
    let mut zip = zip::ZipWriter::new(std::fs::File::create(&source).unwrap());
    for (name, year, body) in [
        ("file-abc123.png", 2026, b"image bytes".as_slice()),
        ("old/conversations.json", 2020, CHAT.as_bytes()),
        ("new/conversations.json", 2025, CHAT.as_bytes()),
    ] {
        zip.start_file(name, at(year)).unwrap();
        zip.write_all(body).unwrap();
    }
    zip.finish().unwrap();
    let members = staged(
        &source,
        &HomePaths::of(&scratch.path().join("encoded")),
        None,
    )
    .unwrap();
    let order: Vec<_> = members
        .iter()
        .map(|member| {
            let place = member.in_container.as_ref().unwrap();
            (
                String::from_utf8(place.path_bytes.clone()).unwrap(),
                place.position,
            )
        })
        .collect();
    assert_eq!(
        order,
        [
            ("new/conversations.json".to_owned(), 2),
            ("old/conversations.json".to_owned(), 1),
            ("file-abc123.png".to_owned(), 0),
        ]
    );
    let place = members[0].in_container.as_ref().unwrap();
    assert_eq!(place.format, "zip");
    assert_eq!(place.member_count, 3);
    assert_eq!(
        place.container,
        polylogue_model::BlobHash::of(&std::fs::read(&source).unwrap())
    );
    assert!(
        place
            .checksum
            .as_deref()
            .is_some_and(|crc| crc.starts_with("crc32:"))
    );
    assert_eq!(place.modified_at, Some(1_735_689_600_000));
}

/// In a directory import a corrupt file is refused alone; the directory's
/// other files are staged.
#[test]
fn a_corrupt_file_of_a_directory_is_refused_alone() {
    let scratch = tempfile::tempdir().unwrap();
    let source = scratch.path().join("exports");
    std::fs::create_dir(&source).unwrap();
    std::fs::write(source.join("conversations.json"), CHAT).unwrap();
    std::fs::write(source.join("broken.zip"), b"not a zip archive").unwrap();
    let staged = stage(
        &source,
        &HomePaths::of(&scratch.path().join("encoded")),
        None,
    )
    .unwrap();
    assert_eq!(staged.members.len(), 1);
    assert!(staged.members[0].path.ends_with("conversations.json"));
    assert_eq!(staged.refused.len(), 1);
    assert!(staged.refused[0].0.ends_with("broken.zip"));
    assert_eq!(staged.refused[0].1.kind(), std::io::ErrorKind::InvalidData);
}

#[test]
fn a_container_inside_its_own_bytes_is_refused() {
    let scratch = tempfile::tempdir().unwrap();
    let source = scratch.path().join("export.zip");
    zip(&source, &[("conversations.json", CHAT.as_bytes())]);
    let archive = HomePaths::of(&scratch.path().join("encoded"));
    let hash = polylogue_model::BlobHash::of(&std::fs::read(&source).unwrap());
    let pending = prepare_source(source, &archive).unwrap();
    // As if this container had been reached through a chain of containers
    // that starts with these same bytes.
    let mut seen = Expansion {
        ancestors: vec![hash],
    };
    let error = expand(pending, &archive, None, &mut seen, &mut |_| Ok(())).unwrap_err();
    assert_eq!(error.kind(), std::io::ErrorKind::InvalidData);
}

#[test]
fn identical_nested_containers_keep_each_receiving_path() {
    let scratch = tempfile::tempdir().unwrap();
    let inner = scratch.path().join("inner.zip");
    zip(&inner, &[("conversations.json", CHAT.as_bytes())]);
    let inner = std::fs::read(&inner).unwrap();
    let source = scratch.path().join("outer.zip");
    zip(&source, &[("a/inner.zip", &inner), ("b/inner.zip", &inner)]);
    let members = staged(
        &source,
        &HomePaths::of(&scratch.path().join("encoded")),
        None,
    )
    .unwrap();
    let paths: Vec<_> = members
        .iter()
        .map(|member| {
            assert!(member.origin.is_some());
            let inner = member.in_container.as_ref().unwrap();
            assert_eq!(inner.position, 0);
            let outer = inner.within.as_ref().unwrap();
            (outer.position, outer.path_bytes.as_slice())
        })
        .collect();
    assert_eq!(paths, [(0, b"a/inner.zip".as_slice()), (1, b"b/inner.zip")]);
}

#[test]
fn replacing_a_container_after_its_receiving_hash_refuses_the_walk() {
    let scratch = tempfile::tempdir().unwrap();
    let source = scratch.path().join("export.zip");
    let replacement = scratch.path().join("replacement.zip");
    zip(&source, &[("conversations.json", CHAT.as_bytes())]);
    zip(&replacement, &[("conversations.json", b"[]")]);
    let archive = HomePaths::of(&scratch.path().join("encoded"));
    let error = walk(&source, &archive, &Default::default(), &mut |walked| {
        match walked {
            Walked::Top(_) => std::fs::rename(&replacement, &source)?,
            Walked::Member(_) | Walked::Listing(_) => {
                panic!("a different container supplied a member")
            }
        }
        Ok(())
    })
    .unwrap_err();
    assert!(matches!(
        error.get_ref().and_then(|error| error.downcast_ref()),
        Some(polylogue_store::StoreError::SourceChanged(_))
    ));
}

#[test]
fn fits_in_staging_refuses_only_sizes_beyond_free_space() {
    let scratch = tempfile::tempdir().unwrap();
    let archive = HomePaths::of(&scratch.path().join("encoded"));
    assert!(fits_in_staging(&archive, 1).is_ok());
    assert_eq!(
        fits_in_staging(&archive, u64::MAX).unwrap_err().kind(),
        std::io::ErrorKind::StorageFull
    );
}

#[test]
fn fragmented_container_signatures_keep_the_exact_staged_bytes() {
    struct OneByte<'a>(&'a [u8]);
    impl Read for OneByte<'_> {
        fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
            let limit = buffer.len().min(1);
            self.0.read(&mut buffer[..limit])
        }
    }

    let scratch = tempfile::tempdir().unwrap();
    let archive = HomePaths::of(&scratch.path().join("encoded"));
    for (name, bytes, kind) in [
        ("empty", b"".as_slice(), None),
        ("one", b"P", None),
        ("two", b"PK", None),
        ("three", b"PK\x03", None),
        ("zip", b"PK\x03\x04tail", Some("zip")),
        ("gzip.tar.gz", b"\x1f\x8btail", Some("tgz")),
        ("zstd.tar.zst", b"\x28\xb5\x2f\xfdtail", Some("tar.zst")),
        ("plain.tar", b"plain", Some("tar")),
    ] {
        let pending = PendingMember::prepare(
            name.into(),
            &archive,
            OneByte(bytes),
            None,
            bytes.len() as u64,
        )
        .unwrap();
        let Received::Prepared(staged) = &pending.body else {
            panic!("expected prepared bytes")
        };
        assert_eq!(staged.hash(), polylogue_model::BlobHash::of(bytes));
        let mut decoded = Vec::new();
        staged.reader().unwrap().read_to_end(&mut decoded).unwrap();
        assert_eq!(decoded, bytes);
        assert_eq!(pending.format.unwrap().map(Container::format), kind);
    }

    let mut source = OneByte(b"PK\x03\x04");
    let pending = PendingMember::prepare(
        "truncated.zip".into(),
        &archive,
        source.by_ref().take(3),
        None,
        3,
    )
    .unwrap();
    assert_eq!(source.0, b"\x04");
    assert_eq!(pending.identity().1, 3);
    assert_eq!(
        pending.format.err().unwrap().kind(),
        std::io::ErrorKind::InvalidData
    );
}

#[test]
fn a_zip_member_larger_than_its_declared_size_is_refused() {
    let scratch = tempfile::tempdir().unwrap();
    let source = scratch.path().join("export.zip");
    zip(&source, &[("conversations.json", CHAT.as_bytes())]);

    let mut bytes = std::fs::read(&source).unwrap();
    let central = bytes
        .windows(4)
        .position(|prefix| prefix == b"PK\x01\x02")
        .unwrap();
    bytes[22..26].copy_from_slice(&2u32.to_le_bytes());
    bytes[central + 24..central + 28].copy_from_slice(&2u32.to_le_bytes());
    std::fs::write(&source, bytes).unwrap();

    let archive = HomePaths::of(&scratch.path().join("encoded"));
    let Err(error) = staged(&source, &archive, None) else {
        panic!("member larger than its declaration was accepted");
    };
    assert_eq!(error.kind(), std::io::ErrorKind::InvalidData);
    assert_eq!(
        error.to_string(),
        format!(
            "member conversations.json of {} declares 2 decoded bytes: File is larger than its declared uncompressed size",
            source.display()
        )
    );
}

#[test]
fn a_corrupt_member_refuses_the_whole_container() {
    let scratch = tempfile::tempdir().unwrap();
    let source = scratch.path().join("broken.zip");
    zip(
        &source,
        &[
            ("conversations.json", CHAT.as_bytes()),
            ("broken.tar.zst", b"not a compressed tar"),
        ],
    );
    assert!(
        staged(
            &source,
            &HomePaths::of(&scratch.path().join("encoded")),
            None
        )
        .is_err()
    );
}

#[test]
fn takeout_routes_only_declared_products() {
    let scratch = tempfile::tempdir().unwrap();
    let source = scratch.path().join("takeout.zip");
    zip(
        &source,
        &[
            ("Takeout/NotebookLM/data.bin", b"bytes"),
            ("Takeout/Mail/message.json", CHAT.as_bytes()),
            ("Takeout/Mail/export/conversations.json", CHAT.as_bytes()),
        ],
    );
    let members = staged(
        &source,
        &HomePaths::of(&scratch.path().join("encoded")),
        None,
    )
    .unwrap();
    assert_eq!(members.len(), 3);
    assert_eq!(
        origin_of(&members, "NotebookLM/data.bin"),
        Some("export-file")
    );
    assert_eq!(origin_of(&members, "Mail/message.json"), None);
    assert_eq!(
        origin_of(&members, "Mail/export/conversations.json"),
        Some("chatgpt")
    );
    assert_eq!(
        members
            .iter()
            .find(|member| member.path.ends_with("Mail/message.json"))
            .unwrap()
            .refusal
            .as_deref(),
        Some("Google Takeout product outside Polylogue's capture scope")
    );
}

#[test]
fn structure_checks_field_types_and_reads_past_long_values() {
    let scratch = tempfile::tempdir().unwrap();
    let source = scratch.path().join("one.json");
    std::fs::write(
        &source,
        br#"{"mapping":"not a tree","current_node":"one","conversation_id":"one"}"#,
    )
    .unwrap();
    assert!(
        staged(
            &source,
            &HomePaths::of(&scratch.path().join("encoded")),
            None
        )
        .unwrap()[0]
            .origin
            .is_none()
    );
    std::fs::write(
        &source,
        format!(
            r#"{{"title":"{}","mapping":{{}},"current_node":null,"conversation_id":"one"}}"#,
            "a".repeat(128 * 1024)
        ),
    )
    .unwrap();
    assert_eq!(
        staged(
            &source,
            &HomePaths::of(&scratch.path().join("encoded")),
            None
        )
        .unwrap()[0]
            .origin
            .unwrap()
            .name,
        "chatgpt"
    );
    std::fs::write(&source, br#"{"uuid":"one","chat_messages":[]}"#).unwrap();
    assert_eq!(
        staged(
            &source,
            &HomePaths::of(&scratch.path().join("encoded")),
            None
        )
        .unwrap()[0]
            .origin
            .unwrap()
            .name,
        "claude-ai"
    );
}

#[test]
fn sibling_packages_route_only_their_declared_origin() {
    let scratch = tempfile::tempdir().unwrap();
    let source = scratch.path().join("mixed.zip");
    zip(
        &source,
        &[
            ("chatgpt/conversations.json", CHAT.as_bytes()),
            (
                "chatgpt/foreign.json",
                br#"{"uuid":"foreign","chat_messages":[]}"#,
            ),
            (
                "claude/conversations.json",
                br#"[{"uuid":"claude","chat_messages":[]}]"#,
            ),
        ],
    );
    let members = staged(
        &source,
        &HomePaths::of(&scratch.path().join("encoded")),
        None,
    )
    .unwrap();
    assert_eq!(
        origin_of(&members, "chatgpt/conversations.json"),
        Some("chatgpt")
    );
    assert_eq!(
        origin_of(&members, "chatgpt/foreign.json"),
        Some("export-file")
    );
    assert_eq!(
        origin_of(&members, "claude/conversations.json"),
        Some("claude-ai")
    );
}

#[test]
/// Either Aider file is recognized on its own by its name and first line,
/// as well as the pair together (docs/capture.md, Import); a file of that
/// name with other content is not.
fn aider_files_are_recognized_alone_or_paired_and_codex_cloud_keeps_its_namespace() {
    let scratch = tempfile::tempdir().unwrap();
    let source = scratch.path().join("pair.zip");
    zip(
        &source,
        &[(
            ".aider.chat.history.md",
            b"# aider chat started at 2026-01-01 10:00:00\n",
        )],
    );
    let alone = staged(
        &source,
        &HomePaths::of(&scratch.path().join("encoded")),
        None,
    )
    .unwrap();
    assert_eq!(origin_of(&alone, ".aider.chat.history.md"), Some("aider"));
    zip(&source, &[(".aider.chat.history.md", b"# my own notes\n")]);
    assert!(
        staged(
            &source,
            &HomePaths::of(&scratch.path().join("encoded")),
            None
        )
        .unwrap()
        .iter()
        .all(|member| member.origin.is_none())
    );
    zip(&source,&[(".aider.llm.history",b"TO LLM 2026-01-01T10:00:00\n-------\nUSER hello\nLLM RESPONSE 2026-01-01T10:00:01\nASSISTANT hi\n"),(".aider.chat.history.md",b"# aider chat started at 2026-01-01 10:00:00\n")]);
    let members = staged(
        &source,
        &HomePaths::of(&scratch.path().join("encoded")),
        None,
    )
    .unwrap();
    assert_eq!(origin_of(&members, ".aider.llm.history"), Some("aider"));
    assert_eq!(origin_of(&members, ".aider.chat.history.md"), Some("aider"));
    let cloud = scratch.path().join("codex.json");
    std::fs::write(&cloud,br#"[{"id":"task_e_one","turns":[{"id":"task_e_one~usertrn_e_one","role":"user","input_items":[]}]}]"#).unwrap();
    assert_eq!(
        staged(
            &cloud,
            &HomePaths::of(&scratch.path().join("encoded")),
            None
        )
        .unwrap()[0]
            .origin
            .unwrap()
            .name,
        "codex-cloud"
    );
}

#[cfg(unix)]
#[test]
fn non_utf8_container_names_keep_distinct_original_bytes() {
    use std::os::unix::ffi::OsStringExt;
    let scratch = tempfile::tempdir().unwrap();
    let source = scratch.path().join("names.tar");
    let mut tar = tar::Builder::new(std::fs::File::create(&source).unwrap());
    for (name, bytes) in [
        (b"conversations.json".to_vec(), CHAT.as_bytes()),
        (vec![b'a', 0xff], b"one".as_slice()),
        (vec![b'a', 0xfe], b"two".as_slice()),
    ] {
        let mut header = tar::Header::new_gnu();
        header.set_size(bytes.len() as u64);
        header.set_mode(0o600);
        header.set_cksum();
        tar.append_data(
            &mut header,
            PathBuf::from(std::ffi::OsString::from_vec(name)),
            bytes,
        )
        .unwrap();
    }
    tar.finish().unwrap();
    drop(tar);
    let members = staged(
        &source,
        &HomePaths::of(&scratch.path().join("encoded")),
        None,
    )
    .unwrap();
    assert_eq!(path_bytes(&members[1]), Some(vec![b'a', 0xff]));
    assert_eq!(path_bytes(&members[2]), Some(vec![b'a', 0xfe]));
    assert_ne!(members[1].path, members[2].path);
}

#[test]
fn member_names_are_never_filesystem_paths() {
    let root = tempfile::tempdir().unwrap();
    let scratch = root.path().join("scratch");
    std::fs::create_dir(&scratch).unwrap();
    let marker = root.path().join("asset.bin");
    std::fs::write(&marker, b"untouched").unwrap();
    let source = root.path().join("names.zip");
    zip(
        &source,
        &[
            ("../conversations.json", CHAT.as_bytes()),
            ("../asset.bin", b"archive asset"),
            ("/absolute/conversations.json", CHAT.as_bytes()),
        ],
    );
    let members = staged(&source, &HomePaths::of(&scratch), None).unwrap();
    let mut names: Vec<_> = members.iter().filter_map(path_bytes).collect();
    names.sort();
    assert_eq!(
        names,
        [
            b"../asset.bin".to_vec(),
            b"../conversations.json".to_vec(),
            b"/absolute/conversations.json".to_vec()
        ]
    );
    assert_eq!(std::fs::read(&marker).unwrap(), b"untouched");
    assert!(!root.path().join("conversations.json").exists());
    assert!(!Path::new("/absolute/conversations.json").exists());
    let source = root.path().join("names.tar");
    let mut tar = tar::Builder::new(std::fs::File::create(&source).unwrap());
    for name in ["../conversations.json", "/absolute/conversations.json"] {
        let mut header = tar::Header::new_gnu();
        header.as_mut_bytes()[..name.len()].copy_from_slice(name.as_bytes());
        header.set_size(CHAT.len() as u64);
        header.set_mode(0o600);
        header.set_cksum();
        tar.append(&header, CHAT.as_bytes()).unwrap();
    }
    tar.finish().unwrap();
    drop(tar);
    let members = staged(&source, &HomePaths::of(&scratch), None).unwrap();
    assert_eq!(members.len(), 2);
    assert_eq!(
        path_bytes(&members[0]),
        Some(b"../conversations.json".to_vec())
    );
    assert_eq!(
        path_bytes(&members[1]),
        Some(b"/absolute/conversations.json".to_vec())
    );
    assert_eq!(std::fs::read(&marker).unwrap(), b"untouched");
    assert!(!root.path().join("conversations.json").exists());
    assert!(!Path::new("/absolute/conversations.json").exists());
}

#[test]
fn package_preflight_releases_refused_members() {
    use std::io::Read;
    let root = tempfile::tempdir().unwrap();
    let archive = HomePaths::of(&root.path().join("archive"));
    let source = root.path().join("export.zip");
    let asset = vec![b'q'; 4 * 1024 * 1024];
    zip(
        &source,
        &[
            ("conversations.json", CHAT.as_bytes()),
            ("asset.bin", &asset),
        ],
    );
    let members = staged(&source, &archive, None).unwrap();
    assert_eq!(members.len(), 2);
    let mut restored = Vec::new();
    members
        .iter()
        .find(|member| member.path.ends_with("asset.bin"))
        .unwrap()
        .bytes
        .reader()
        .unwrap()
        .read_to_end(&mut restored)
        .unwrap();
    assert_eq!(restored, asset);
    // Small members are encoded in memory: nothing is staged on disk, no
    // expanded asset or tar stream either.
    let parts = archive.staging_dir();
    let staged_files = || std::fs::read_dir(&parts).map_or(0, |entries| entries.count());
    assert_eq!(staged_files(), 0);
    drop(members);
    assert_eq!(staged_files(), 0);
    let broken = root.path().join("broken.zip");
    std::fs::write(&broken, b"PK\x03\x04broken synthetic archive").unwrap();
    assert!(staged(&broken, &archive, None).is_err());
    assert_eq!(staged_files(), 0);
}

const ATTACHMENT_SIZE: usize = 1 << 20;

fn zip_export(home: &polylogue_testkit::ClaudeHome, attachments: u64) -> PathBuf {
    let source = home.dir.path().join("export.zip");
    let conversation = serde_json::json!([{
        "id": "streamed", "conversation_id": "streamed", "title": "Streamed",
        "current_node": "m1", "create_time": 1_700_000_000.0,
        "mapping": {"m1": {"id": "m1", "parent": null, "children": [], "message": {
            "id": "m1", "author": {"role": "user"}, "create_time": 1_700_000_000.0,
            "content": {"content_type": "text", "parts": ["read before its attachments"]},
            "status": "finished_successfully", "recipient": "all", "metadata": {}
        }}}
    }]);
    let mut writer = zip::ZipWriter::new(std::fs::File::create(&source).unwrap());
    let stored =
        zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
    writer.start_file("conversations.json", stored).unwrap();
    writer
        .write_all(&serde_json::to_vec(&conversation).unwrap())
        .unwrap();
    // A small generator of incompressible bytes, different for each member.
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    for index in 0..attachments {
        writer
            .start_file(format!("file-Synthetic{index}.bin"), stored)
            .unwrap();
        let mut body = vec![0u8; ATTACHMENT_SIZE];
        for chunk in body.chunks_mut(8) {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            chunk.copy_from_slice(&state.to_le_bytes()[..chunk.len()]);
        }
        writer.write_all(&body).unwrap();
    }
    writer.finish().unwrap();
    source
}

fn wait_for_conversation(home: &polylogue_testkit::ClaudeHome) {
    assert!(
        polylogue_store::fault::wait_held_within(Duration::from_secs(30)),
        "the reader never reached the held attachment"
    );
    let until = Instant::now() + Duration::from_secs(15);
    while home.count("SELECT count(*) AS n FROM session WHERE id = 'chatgpt:streamed'") != 1 {
        assert!(
            Instant::now() < until,
            "first group not visible while reading later attachments"
        );
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// A ZIP export's members are stored as they are read: its conversation is
/// readable while its attachments are still being read, and scratch never
/// holds the whole archive. The attachments are incompressible, so scratch
/// holds about their own size; at most one group of them is held at once.
#[test]
fn a_zip_export_is_readable_member_by_member_with_bounded_scratch() {
    use polylogue_store::fault::{self, Action};
    const ATTACHMENTS: u64 = 160;
    let home = polylogue_testkit::ClaudeHome::new();
    let source = zip_export(&home, ATTACHMENTS);
    let (mut engine, _lock) = crate::import::tests::engine(&home, 1024);
    fault::clear();
    // Held at the hundredth attachment of the second pass.
    fault::arm("import.member", "", Action::Hold, 99, 1);
    let report = std::thread::scope(|scope| {
        let importing = scope.spawn(|| engine.import(std::slice::from_ref(&source)));
        let resume = polylogue_store::fault::ReleaseOnDrop;
        wait_for_conversation(&home);
        let attachments =
            home.count("SELECT count(*) AS n FROM inputs.input WHERE origin = 'export-file'");
        let scratch = polylogue_store::staging::held_bytes();
        drop(resume);
        let report = importing.join().unwrap().unwrap();
        assert!(
            attachments > 0 && (attachments as u64) < ATTACHMENTS,
            "{attachments} attachments stored while the archive was being read"
        );
        let whole = ATTACHMENTS * ATTACHMENT_SIZE as u64;
        assert!(
            scratch < whole / 2,
            "scratch held {scratch} of {whole} bytes at once"
        );
        report
    });
    fault::clear();
    assert!(report.work.errors.is_empty(), "{:?}", report.work.errors);
    assert_eq!(report.imported.len() as u64, ATTACHMENTS + 1);
}

/// A request holds neither the scheduler nor the serving writer while it
/// reads a file. Cancelling after a group keeps exactly what it committed, so
/// retrying the package only needs to store the rest.
#[test]
fn a_held_import_allows_live_capture_and_retry_after_a_committed_group() {
    use polylogue_store::fault::{self, Action};
    use std::sync::atomic::{AtomicBool, Ordering};
    struct StopLoop(crossbeam_channel::Sender<LoopMsg>);
    impl Drop for StopLoop {
        fn drop(&mut self) {
            // A loop that already exited needs no stop signal during teardown.
            self.0.send(LoopMsg::Stop).ok();
        }
    }
    let home = polylogue_testkit::ClaudeHome::new();
    let source = zip_export(&home, 70);
    let (mut engine, _lock) = crate::import::tests::engine(&home, 1024);
    let importer = engine.file_import();
    let (tx, rx) = crossbeam_channel::unbounded();
    let cancelled = AtomicBool::new(false);
    let submit = || {
        importer.submit(
            std::slice::from_ref(&source),
            &ImportOptions::default(),
            &tx,
            || {
                if cancelled.load(Ordering::Acquire) {
                    Err(polylogue_store::StoreError::Stopped)
                } else {
                    Ok(())
                }
            },
        )
    };
    fault::clear();
    fault::arm("import.member", "", Action::Hold, 67, 1);
    std::thread::scope(|scope| {
        let serving = scope.spawn(|| {
            let status = Arc::new(SharedLoopStatus::default());
            engine.run(tx.clone(), rx, &status, Lifetime::UntilStopped, || {})
        });
        let stop = StopLoop(tx.clone());
        let importing = scope.spawn(submit);
        let resume = polylogue_store::fault::ReleaseOnDrop;
        wait_for_conversation(&home);
        std::fs::write(
            home.file("live.jsonl"),
            polylogue_testkit::claude_user("f", "live", "reading in parallel"),
        )
        .unwrap();
        let until = Instant::now() + Duration::from_secs(15);
        while home.texts("live") != ["reading in parallel"] {
            assert!(
                Instant::now() < until,
                "live input stalled behind package preparation"
            );
            std::thread::sleep(Duration::from_millis(5));
        }
        let revisions =
            || home.count("SELECT count(*) AS n FROM inputs.revision WHERE kind='imported'");
        let accepted = revisions();
        assert!(accepted > 1 && accepted < 71, "{accepted} admitted so far");
        cancelled.store(true, Ordering::Release);
        drop(resume);
        assert!(matches!(
            importing.join().unwrap(),
            Err(EngineError::Stopped)
        ));
        assert_eq!(revisions(), accepted, "a cancelled group was handed on");
        cancelled.store(false, Ordering::Release);
        let report = submit().unwrap().into_report();
        assert_eq!(report.already_stored.len() as i64, accepted);
        assert_eq!(report.imported.len() as i64, 71 - accepted);
        assert_eq!(revisions(), 71);
        drop(stop);
        serving.join().unwrap().unwrap();
    });
    fault::clear();
}

/// A Takeout part whose Drive folder holds a damaged ZIP download (local
/// headers, no end-of-central-directory record) is read whole: the damaged
/// member is kept as its bytes, and the part is not refused for it.
#[test]
fn a_damaged_zip_inside_a_container_is_kept_as_its_bytes() {
    let scratch = tempfile::tempdir().unwrap();
    let inner = scratch.path().join("inner.zip");
    zip(&inner, &[("data.csv", b"synthetic,row\n".as_slice())]);
    let mut damaged = std::fs::read(&inner).unwrap();
    let end = damaged
        .windows(4)
        .rposition(|window| window == b"PK\x05\x06")
        .unwrap();
    damaged.truncate(end);
    let source = scratch.path().join("takeout.zip");
    zip(
        &source,
        &[
            ("Takeout/Drive/health-export.zip", &damaged),
            ("account/conversations.json", CHAT.as_bytes()),
        ],
    );
    let members = staged(
        &source,
        &HomePaths::of(&scratch.path().join("encoded")),
        None,
    )
    .unwrap();
    assert_eq!(
        members.len(),
        2,
        "{:?}",
        members.iter().map(|m| &m.path).collect::<Vec<_>>()
    );
    let kept = members
        .iter()
        .find(|member| member.path.ends_with("health-export.zip"))
        .expect("the damaged archive is a member");
    assert_eq!(kept.origin.map(|origin| origin.name), Some(KEPT));
    assert_eq!(kept.bytes.len(), damaged.len() as u64);
    assert!(
        kept.not_expanded
            .as_deref()
            .is_some_and(|reason| reason.starts_with("not a readable ZIP archive")),
        "{:?}",
        kept.not_expanded
    );
    // Through the import, the report says the download is broken.
    let home = polylogue_testkit::ClaudeHome::new();
    let (mut engine, _lock) = crate::import::tests::engine(&home, 1024);
    let report = engine.import(std::slice::from_ref(&source)).unwrap();
    let said = report
        .members
        .iter()
        .find(|member| member.path.ends_with("health-export.zip"))
        .unwrap();
    assert_eq!(said.class, "kept as a file, not expanded");
    assert!(
        said.reason
            .as_deref()
            .is_some_and(|reason| reason.contains("ZIP"))
    );
    assert!(
        report
            .work
            .errors
            .iter()
            .any(|error| error.to_string().contains("kept as a file, not expanded")),
        "{report:?}"
    );
    // A refusal belongs to the retained import, not to a synthetic parse.
    // It remains visible without a parser, with its actual name and reason.
    let accepted = said.accepted.as_ref().unwrap();
    let read = engine.reads.reader().unwrap();
    let stored = read.imported_input(&accepted.input).unwrap().unwrap();
    assert_eq!(stored.origin, KEPT);
    assert_eq!(stored.not_expanded, said.reason);
    assert!(matches!(
        stored.chain.state,
        polylogue_model::chain::ChainState::Unparsed
    ));
    let failures = read.failed_chains(10).unwrap();
    let [failure] = failures.as_slice() else {
        panic!("{failures:?}")
    };
    assert_eq!(failure.input, accepted.input);
    assert_eq!(Some(&failure.detail), said.reason.as_ref());
    assert_eq!(failure.path.as_ref(), Some(&said.path));
    drop(read);
    // Status counts it with the inputs refused, with the reader's reason.
    let files = engine
        .reads
        .reader()
        .unwrap()
        .file_counts(&crate::parser_contracts())
        .unwrap();
    assert_eq!(
        files.total(polylogue_store::read::FileState::Refused),
        1,
        "{files:?}"
    );
}

/// Run only by `package_import_respects_a_bounded_descriptor_window`.
#[test]
#[ignore = "child process of package_import_respects_a_bounded_descriptor_window"]
#[allow(unsafe_code)]
fn descriptor_window_child() {
    if std::env::var_os("POLYLOGUE_PACKAGE_FD_CHILD").is_none() {
        return;
    }
    let home = polylogue_testkit::ClaudeHome::new();
    let source = home.dir.path().join("many.zip");
    let mut zip = zip::ZipWriter::new(std::fs::File::create(&source).unwrap());
    zip.start_file(
        "conversations.json",
        zip::write::SimpleFileOptions::default(),
    )
    .unwrap();
    zip.write_all(CHAT.as_bytes()).unwrap();
    for index in 0..512 {
        zip.start_file(
            format!("asset-{index}.txt"),
            zip::write::SimpleFileOptions::default(),
        )
        .unwrap();
        write!(zip, "synthetic asset {index}").unwrap();
    }
    zip.finish().unwrap();
    let (mut engine, _lock) = crate::import::tests::engine(&home, 1024);
    // The store opens its connections and search files on first use: a
    // small import first leaves the engine with what it holds at rest.
    let warm = home.dir.path().join("conversations.json");
    std::fs::write(&warm, CHAT).unwrap();
    assert!(engine.import(&[warm]).unwrap().work.errors.is_empty());
    // The package import may open at most this many descriptors beyond
    // that. The limit applies only to this child process.
    let at_rest = std::fs::read_dir("/proc/self/fd").unwrap().count() as u64;
    eprintln!("descriptors open with the engine at rest: {at_rest}");
    let limit = libc::rlimit {
        rlim_cur: at_rest + 64,
        rlim_max: at_rest + 64,
    };
    assert_eq!(unsafe { libc::setrlimit(libc::RLIMIT_NOFILE, &limit) }, 0);
    let report = engine.import(&[source]).unwrap();
    assert!(report.refused.is_empty(), "{:?}", report.refused);
    assert!(report.work.errors.is_empty(), "{:?}", report.work.errors);
    // The zip's conversations hold the warm-up's bytes: stored already.
    assert_eq!(report.imported.len(), 512);
    assert_eq!(report.already_stored.len(), 1);
}

#[test]
fn package_import_respects_a_bounded_descriptor_window() {
    let result = polylogue_sandbox::die_with_parent(
        std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "import::package::tests::descriptor_window_child",
                "--ignored",
                "--nocapture",
            ])
            .env("POLYLOGUE_PACKAGE_FD_CHILD", "1"),
    )
    .output()
    .unwrap();
    assert!(
        result.status.success(),
        "descriptor child failed: {}\n{}",
        String::from_utf8_lossy(&result.stdout),
        String::from_utf8_lossy(&result.stderr)
    );
    // A renamed child would match no test and still exit successfully.
    assert!(
        String::from_utf8_lossy(&result.stdout).contains("1 passed"),
        "descriptor child did not run: {}",
        String::from_utf8_lossy(&result.stdout)
    );
}

mod declarations;
mod projects;

#[test]
fn ai_studio_folder_keeps_extensionless_zip_upload_with_its_original_locator() {
    let home = polylogue_testkit::ClaudeHome::new();
    let nested = home.dir.path().join("nested.zip");
    zip(&nested, &[("conversations.json", CHAT.as_bytes())]);
    let export = std::fs::read(nested).unwrap();
    let upload = home.dir.path().join("upload.zip");
    zip(&upload, &[("src/main.ts", b"export const sample = 1;")]);
    let upload = std::fs::read(upload).unwrap();
    let mut tar = tar::Builder::new(Vec::new());
    let prompt = br#"{"chunkedPrompt":{"chunks":[{"role":"user","text":"Synthetic prompt"}]}}"#;
    for (name, bytes) in [
        ("Prompts/Example", prompt.as_slice()),
        ("Prompts/Example upload", upload.as_slice()),
        ("Prompts/Separate export.zip", export.as_slice()),
    ] {
        let mut header = tar::Header::new_gnu();
        header.set_size(bytes.len() as u64);
        header.set_mode(0o600);
        header.set_cksum();
        tar.append_data(&mut header, name, bytes).unwrap();
    }
    let outer = zstd::stream::encode_all(tar.into_inner().unwrap().as_slice(), 1).unwrap();
    let path = home.dir.path().join("folder.tar.zst");
    std::fs::write(&path, &outer).unwrap();
    let (mut engine, _lock) = crate::import::tests::engine(&home, 64);
    let report = engine.import(std::slice::from_ref(&path)).unwrap();
    assert!(report.refused.is_empty(), "{:?}", report.refused);
    assert!(report.work.errors.is_empty(), "{:?}", report.work.errors);
    assert_eq!(report.packages[0].assets, 1);
    assert_eq!(report.members.len(), 3);

    let outer_hash = polylogue_model::BlobHash::of(&outer);
    let upload_hash = polylogue_model::BlobHash::of(&upload);
    let export_hash = polylogue_model::BlobHash::of(&export);
    let classification = report
        .members
        .iter()
        .find(|member| member.path.ends_with("Prompts/Example upload"))
        .unwrap();
    assert_eq!(classification.origin.as_deref(), Some(KEPT));
    let locator = classification.container_member.as_ref().unwrap();
    assert_eq!((locator.container, locator.position), (outer_hash, 1));
    assert!(report.members.iter().any(|member| {
        member.path.ends_with("conversations.json")
            && member.origin.as_deref() == Some("chatgpt")
            && member.container_member.as_ref().unwrap().container == export_hash
    }));

    let rows = home.read(|reader| {
        reader.query(
            &format!(
                "SELECT m.input FROM inputs.container_member m JOIN inputs.extent e ON e.input=m.input
                 WHERE m.container=x'{outer_hash}' AND m.position=1 AND m.kind='file'
                   AND CAST(m.path_bytes AS TEXT)='Prompts/Example upload' AND m.length={}
                   AND m.nested IS NULL AND e.blob=x'{upload_hash}'",
                upload.len()
            ),
            &[],
        )
    });
    let [row] = rows.as_slice() else {
        panic!("expected one original upload membership");
    };
    let input = row["input"].as_str().unwrap();
    let chain = home.count(&format!(
        "SELECT min(number) AS n FROM inputs.chain WHERE input='{input}'"
    ));
    let blobs = HomePaths::of(&home.root).blobs();
    assert_eq!(
        home.read(|reader| reader.stored_range(input, chain, 0, upload.len() as u64, &blobs)),
        upload
    );
    assert_eq!(
        home.count(&format!(
            "SELECT count(*) AS n FROM inputs.container WHERE hash=x'{upload_hash}'"
        )),
        0
    );
}
