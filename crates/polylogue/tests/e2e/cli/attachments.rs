//! Stored attachment metadata and checked byte pages through the real CLI.
use super::*;
use polylogue_model::read::{ItemKind, ReadItem, ReadPage};
use serde_json::{Value, json};

const MESSAGE: &str = "chatgpt:asset-message";
const ATTACHMENT: &str = "attachment:chatgpt:asset-message#0";
const SESSION: &str = "session:chatgpt:asset-session";
const CAPTION: &str = "caption λ🙂字";
const SECRET: &[u8] =
    b"-----BEGIN PRIVATE KEY-----\nsynthetic-private-file-value\n-----END PRIVATE KEY-----\n\0\xff";

struct TestArchive {
    _daemon: Daemon,
    _dir: tempfile::TempDir,
    home: std::path::PathBuf,
    archive: std::path::PathBuf,
    config: std::path::PathBuf,
}
fn conversation() -> Vec<u8> {
    serde_json::to_vec(&json!([{"id":"asset-session","title":"Synthetic export attachment","mapping":{"node":{"id":"node","parent":null,"children":[],"message":{"id":"asset-message","author":{"role":"user"},"create_time":1700000000,"content":{"content_type":"multimodal_text","parts":[{"content_type":"image_asset_pointer","asset_pointer":"file-service://file-Native"},CAPTION]},"metadata":{}}}},"current_node":"node"}])).unwrap()
}

impl TestArchive {
    fn env(&self) -> crate::Fixture {
        crate::Fixture::new(&self.archive, &self.home, &self.config)
    }
    fn new(zip: bool) -> Self {
        Self::with_bytes(zip, SECRET)
    }
    fn with_bytes(zip: bool, bytes: &[u8]) -> Self {
        Self::with_label(zip, bytes, "supplied λ🙂.png")
    }
    fn with_label(zip: bool, bytes: &[u8], label: &str) -> Self {
        Self::with_source_name(zip, bytes, label, if zip { "export.zip" } else { "export" })
    }
    fn with_source_name(zip: bool, bytes: &[u8], label: &str, source_name: &str) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path().join("home");
        let archive = dir.path().join("archive");
        let config = dir.path().join("config");
        std::fs::create_dir_all(&home).unwrap();
        let env = crate::Fixture::under(dir.path());
        let daemon = start_daemon(&env);
        let conversation = conversation();
        let naming = serde_json::to_vec(&json!({"file-Native.dat":label})).unwrap();
        let members = [
            ("conversations.json", conversation.as_slice()),
            ("file-Native.dat", bytes),
            ("conversation_asset_file_names.json", naming.as_slice()),
            ("notes-file-Native.dat", b"basename decoy".as_slice()),
        ];
        let source = dir.path().join(source_name);
        if zip {
            let mut output = zip::ZipWriter::new(std::fs::File::create(&source).unwrap());
            for (name, bytes) in members {
                output
                    .start_file(name, zip::write::SimpleFileOptions::default())
                    .unwrap();
                output.write_all(bytes).unwrap();
            }
            output.finish().unwrap();
        } else {
            std::fs::create_dir_all(&source).unwrap();
            for (name, bytes) in members {
                std::fs::write(source.join(name), bytes).unwrap();
            }
        }
        let imported = cli(&env, &["--json", "import", source.to_str().unwrap()]);
        assert!(imported.status.success(), "{imported:?}");
        assert_eq!(json(&imported)["work"]["errors"], json!([]));
        // The import answers once its bytes are stored; reads need the parse.
        wait_status(&env, |status| status["store"]["messages"] == 1);
        if zip {
            std::fs::remove_file(source).unwrap();
        } else {
            std::fs::remove_dir_all(source).unwrap();
        }
        Self {
            _daemon: daemon,
            _dir: dir,
            home,
            archive,
            config,
        }
    }
    fn descriptor(&self) -> Value {
        let output = cli(&self.env(), &["--json", ATTACHMENT, "read"]);
        assert!(output.status.success(), "{output:?}");
        attachment_page(&json(&output))["descriptor"].clone()
    }
}

fn typed_page(output: &Output) -> ReadPage {
    assert!(output.status.success(), "{output:?}");
    read_page(json(output))
}
fn one_attachment(items: &[ReadItem]) -> &ReadItem {
    let attachments: Vec<_> = items
        .iter()
        .filter(|item| matches!(item.kind, ItemKind::Attachment { .. }))
        .collect();
    assert_eq!(attachments.len(), 1);
    attachments[0]
}
fn assert_available(env: &crate::Fixture, item: &ReadItem, descriptor: &Value) {
    assert_eq!(item.source.reference, format!("block:{MESSAGE}#0"));
    assert_eq!(item.source.block, Some(0));
    let ItemKind::Attachment {
        attachment,
        availability,
        open,
        ..
    } = &item.kind
    else {
        panic!("attachment expected");
    };
    assert!(
        attachment.blob.is_none(),
        "presentation must keep the original descriptor"
    );
    assert_eq!(attachment.source_id.as_deref(), Some("file-Native"));
    assert_eq!(availability.value().map(String::as_str), Some("present"));
    let answer = follow(
        env,
        open.as_deref()
            .expect("available stored attachment needs its typed open action"),
    );
    assert_eq!(answer.exit_code(), 0, "{answer:?}");
    let page = &attachment_page(answer.value().unwrap());
    assert_eq!(page["descriptor"], *descriptor);
    use base64::Engine as _;
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(page["content_base64"].as_str().unwrap())
        .unwrap();
    assert_eq!(page["offset"], 0);
    assert!(
        page["next"].is_null(),
        "the small fixture's exact bytes must fit"
    );
    assert_eq!(page["size"], bytes.len());
    assert_eq!(page["blob"], json!(polylogue_model::BlobHash::of(&bytes)));
    assert_eq!(descriptor["matches"][0]["size"], page["size"]);
    assert_eq!(descriptor["matches"][0]["blob"], page["blob"]);
}

#[test]
fn directory_and_zip_imports_describe_stored_attachment_bytes() {
    use polylogue_model::bundle::Record;
    for zip in [false, true] {
        let fixture = TestArchive::new(zip);
        let descriptor = fixture.descriptor();
        assert_eq!(descriptor["state"], "available");
        assert_eq!(descriptor["matches"][0]["size"], SECRET.len());
        assert_eq!(
            descriptor["matches"][0]["names"],
            json!(["supplied λ🙂.png"])
        );
        assert!(
            !descriptor
                .to_string()
                .contains("synthetic-private-file-value")
        );
        let read = cli(&fixture.env(), &["--json", SESSION, "read"]);
        assert!(read.status.success(), "{read:?}");
        let page = typed_page(&read);
        let item = one_attachment(&page.document.items);
        assert_available(&fixture.env(), item, &descriptor);
        let text = cli(&fixture.env(), &[SESSION, "read"]);
        let stdout = String::from_utf8_lossy(&text.stdout);
        let open = stdout
            .lines()
            .find(|line| line.starts_with("polylogue --archive ") && line.contains("attachment:"))
            .unwrap_or_else(|| panic!("{stdout}"));
        let opened = printed_command(&fixture.env(), open)
            .current_dir(&fixture.home)
            .output()
            .unwrap();
        assert!(opened.status.success(), "{opened:?}");
        let destination = fixture._dir.path().join("exported");
        std::fs::create_dir(&destination).unwrap();
        let delivered = cli(
            &fixture.env(),
            &[
                "--json",
                SESSION,
                "read",
                "--format",
                "jsonl",
                "--to",
                destination.to_str().unwrap(),
            ],
        );
        assert_eq!(delivered.status.code(), Some(0), "{delivered:?}");
        let records: Vec<Record> = std::fs::read_to_string(destination.join("records.jsonl"))
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        let Some(Record::Manifest(manifest)) = records.first() else {
            panic!("bundle must start with its manifest");
        };
        let messages: Vec<_> = records
            .iter()
            .filter_map(|record| match record {
                Record::Message(message) => Some(message),
                _ => None,
            })
            .collect();
        assert_eq!(messages.len(), 1);
        let message = messages[0];
        assert_eq!(message.reference, format!("message:{MESSAGE}"));
        assert!(
            matches!(&message.message.blocks[0], polylogue_model::Block::Image(attachment) if attachment.blob.is_none() && attachment.source_id.as_deref()==Some("file-Native"))
        );
        assert!(
            !message.bindings.is_empty(),
            "attachment membership must survive export"
        );
        for binding in &message.bindings {
            assert_eq!(binding.source_version, message.source_version);
            assert_eq!((binding.block, binding.attachment), (0, 0));
            assert_eq!(binding.source_id, "file-Native");
            assert_eq!(binding.candidates.len(), 1);
            assert_eq!(
                binding.candidates[0].hash,
                polylogue_model::BlobHash::of(SECRET)
            );
            assert_eq!(binding.candidates[0].size, SECRET.len() as u64);
            binding.validate().unwrap();
        }
        let hash = polylogue_model::BlobHash::of(SECRET);
        let blobs = destination.join("blobs");
        assert_eq!(std::fs::read(blobs.join(hash.to_string())).unwrap(), SECRET);
        let file_count = std::fs::read_dir(&blobs).unwrap().count();
        assert_eq!(manifest.counts.blobs, file_count as u64);
        assert_eq!(file_count, 1);
        let blob_records: Vec<_> = records
            .iter()
            .filter_map(|record| match record {
                Record::Blob(blob) => Some(&blob.file),
                _ => None,
            })
            .collect();
        assert_eq!(blob_records.len(), 1);
        assert_eq!(blob_records[0].path, format!("blobs/{hash}"));
        assert_eq!(blob_records[0].hash, hash);
        assert_eq!(blob_records[0].size, SECRET.len() as u64);

        let receiving_root = fixture._dir.path().join("receiving-archive");
        let receiver = crate::Fixture::new(&receiving_root, &fixture.home, &fixture.config);
        let receiving_daemon = start_daemon(&receiver);
        let imported = cli(
            &receiver,
            &["--json", "import", destination.to_str().unwrap()],
        );
        assert!(imported.status.success(), "{imported:?}");
        assert_eq!(json(&imported)["work"]["errors"], json!([]));
        wait_status(&receiver, |status| status["store"]["messages"] == 1);
        let target = fixture._dir.path().join("restored.bin");
        let restored = cli(
            &receiver,
            &[
                "--json",
                ATTACHMENT,
                "read",
                "--to",
                target.to_str().unwrap(),
            ],
        );
        assert!(restored.status.success(), "{restored:?}");
        assert_eq!(std::fs::read(&target).unwrap(), SECRET);

        let exported_again = fixture._dir.path().join("exported-again");
        std::fs::create_dir(&exported_again).unwrap();
        let reexport = cli(
            &receiver,
            &[
                "--json",
                SESSION,
                "read",
                "--format",
                "json",
                "--to",
                exported_again.to_str().unwrap(),
            ],
        );
        assert!(reexport.status.success(), "{reexport:?}");
        assert_eq!(
            std::fs::read(exported_again.join("blobs").join(hash.to_string())).unwrap(),
            SECRET
        );

        // A fresh reader of the same message with only its claims must not
        // borrow a hash already stored by a different explicit import.
        if !zip {
            let claims_only = fixture._dir.path().join("claims-only");
            std::fs::create_dir(&claims_only).unwrap();
            let files_only = fixture._dir.path().join("files-only");
            std::fs::create_dir_all(files_only.join("blobs")).unwrap();
            std::fs::copy(
                blobs.join(hash.to_string()),
                files_only.join("blobs").join(hash.to_string()),
            )
            .unwrap();
            let inventory = serde_json::to_vec(&polylogue_model::bundle::InventoryRecord {
                kind: polylogue_model::bundle::MemberKind::Blob,
                reference: None,
                file: blob_records[0].clone(),
            })
            .unwrap();
            std::fs::write(files_only.join("members.jsonl"), &inventory).unwrap();
            let mut claims = std::fs::File::create(claims_only.join("records.jsonl")).unwrap();
            let mut files = std::fs::File::create(files_only.join("records.jsonl")).unwrap();
            let mut inline = None;
            for mut record in records {
                match &mut record {
                    Record::Blob(_) => {
                        serde_json::to_writer(&mut files, &record).unwrap();
                        writeln!(files).unwrap();
                        continue;
                    }
                    Record::Manifest(manifest) => {
                        manifest.inventory = None;
                        let mut files_manifest = manifest.clone();
                        files_manifest.inventory = Some(polylogue_model::bundle::FileDescriptor {
                            path: "members.jsonl".into(),
                            hash: polylogue_model::BlobHash::of(&inventory),
                            size: inventory.len() as u64,
                        });
                        files_manifest.counts = polylogue_model::bundle::Counts {
                            blobs: 1,
                            ..Default::default()
                        };
                        serde_json::to_writer(&mut files, &Record::Manifest(files_manifest))
                            .unwrap();
                        writeln!(files).unwrap();
                        manifest.counts.blobs = 0;
                    }
                    Record::Message(row) => {
                        // Even a direct digest in a portable descriptor needs
                        // a receiving body from this same import.
                        inline = Some(format!("attachment:{MESSAGE}#{}", row.block_count));
                        row.block_ordinals.push(row.block_count);
                        row.block_count += 1;
                        row.message.blocks.push(polylogue_model::Block::File(
                            polylogue_model::Attachment {
                                blob: Some(hash),
                                size: Some(SECRET.len() as u64),
                                ..Default::default()
                            },
                        ));
                        row.source_version = row.message.content_hash().unwrap();
                        for binding in &mut row.bindings {
                            binding.source_version = row.source_version;
                        }
                        row.validate().unwrap();
                    }
                    _ => {}
                }
                serde_json::to_writer(&mut claims, &record).unwrap();
                writeln!(claims).unwrap();
            }
            let separate_root = fixture._dir.path().join("archive-with-claims-only");
            let separate = crate::Fixture::new(&separate_root, &fixture.home, &fixture.config);
            let _separate_daemon: crate::cli::Daemon = start_daemon(&separate);
            for path in [files_only, claims_only] {
                let report = cli(&separate, &["--json", "import", path.to_str().unwrap()]);
                assert!(report.status.success(), "{report:?}");
                let report = json(&report);
                assert_eq!(report["work"]["errors"], json!([]), "{report}");
                assert_eq!(report["refused"], json!([]), "{report}");
            }
            wait_status(&separate, |status| status["store"]["messages"] == 1);
            let not_written = fixture._dir.path().join("unavailable.bin");
            for target in [ATTACHMENT, inline.as_deref().unwrap()] {
                let absent = cli(
                    &separate,
                    &[
                        "--json",
                        target,
                        "read",
                        "--to",
                        not_written.to_str().unwrap(),
                    ],
                );
                assert_eq!(absent.status.code(), Some(4), "{absent:?}");
                assert!(
                    String::from_utf8_lossy(&[absent.stdout, absent.stderr].concat())
                        .contains("attachment_unavailable")
                );
                assert!(!not_written.exists());
            }
        }
        drop(receiving_daemon);

        let shown = cli(&fixture.env(), &[SESSION, "read", "--format", "markdown"]);
        assert!(shown.status.success(), "{shown:?}");
        let shown = String::from_utf8(shown.stdout).unwrap();
        assert!(!shown.contains("synthetic-private-file-value"));
    }
}

#[test]
fn attachment_out_writes_the_file_and_prints_only_its_path() {
    let fixture = TestArchive::new(true);
    let target = fixture._dir.path().join("exact.bin");
    let args = [
        "--json",
        ATTACHMENT,
        "read",
        "--to",
        target.to_str().unwrap(),
        "--budget",
        "3",
    ];
    std::fs::write(&target, b"previous complete output").unwrap();
    let output = cli(&fixture.env(), &args);
    assert!(output.status.success(), "{output:?}");
    assert_eq!(std::fs::read(&target).unwrap(), SECRET);
    assert_eq!(json(&output)["written"], target.to_str().unwrap());
}

#[test]
fn changed_attachment_between_ranges_does_not_replace_existing_output() {
    let bytes = vec![b'Q'; 64 * 1024];
    let fixture = TestArchive::with_bytes(false, &bytes);
    let directory = fixture._dir.path().join("output");
    std::fs::create_dir(&directory).unwrap();
    let destination = directory.join("exact.bin");
    std::fs::write(&destination, b"existing complete output").unwrap();
    let args = [
        "--json",
        ATTACHMENT,
        "read",
        "--to",
        destination.to_str().unwrap(),
        "--budget",
        "1",
    ];
    let operator = std::thread::scope(|scope| {
        let operator = scope.spawn(|| cli(&fixture.env(), &args));
        let deadline = std::time::Instant::now() + Duration::from_secs(60);
        loop {
            assert!(
                std::time::Instant::now() < deadline,
                "no partial output file appeared within 60s"
            );
            let partial = std::fs::read_dir(&directory)
                .unwrap()
                .filter_map(Result::ok)
                .any(|entry| {
                    entry.path() != destination
                        && entry
                            .metadata()
                            .is_ok_and(|m| m.len() > 0 && m.len() < bytes.len() as u64)
                });
            if partial {
                break;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        let conflicting = fixture._dir.path().join("conflicting-export");
        std::fs::create_dir(&conflicting).unwrap();
        std::fs::write(conflicting.join("conversations.json"), conversation()).unwrap();
        std::fs::write(
            conflicting.join("file-Native.dat"),
            b"a different stored file",
        )
        .unwrap();
        let imported = cli(
            &fixture.env(),
            &["--json", "import", conflicting.to_str().unwrap()],
        );
        assert!(imported.status.success(), "{imported:?}");
        assert_eq!(json(&imported)["work"]["errors"], json!([]));
        operator.join().unwrap()
    });
    assert!(!operator.status.success(), "{operator:?}");
    assert!(
        String::from_utf8_lossy(&[operator.stdout.clone(), operator.stderr.clone()].concat())
            .contains("stale_cursor"),
        "{operator:?}"
    );
    assert_eq!(
        std::fs::read(&destination).unwrap(),
        b"existing complete output"
    );
    assert_eq!(
        std::fs::read_dir(directory).unwrap().count(),
        1,
        "failed output must discard its private temporary file"
    );
}

#[test]
fn attachment_pages_reconstruct_credential_shaped_binary_bytes() {
    use base64::Engine as _;
    let fixture = TestArchive::new(false);
    let mut bytes = Vec::new();
    let mut cursor = None::<String>;
    loop {
        let mut args = vec!["--json", ATTACHMENT, "read", "--budget", "3"];
        if let Some(cursor) = &cursor {
            args.extend(["--cursor", cursor]);
        }
        let output = cli(&fixture.env(), &args);
        assert!(output.status.success(), "{output:?}");
        let page = attachment_page(&json(&output));
        assert_eq!(page["offset"], bytes.len());
        let part = base64::engine::general_purpose::STANDARD
            .decode(page["content_base64"].as_str().unwrap())
            .unwrap();
        bytes.extend(part);
        cursor = page["next"].as_str().map(str::to_owned);
        if cursor.is_none() {
            break;
        }
    }
    assert_eq!(bytes, SECRET);
}

#[test]
fn unicode_attachment_pages_check_the_descriptor_and_refuse_a_changed_file() {
    let label = "label λ🙂字 ".repeat(120);
    let fixture = TestArchive::with_label(false, SECRET, &label);
    let whole = cli(
        &fixture.env(),
        &["--json", SESSION, "read", "--budget", "100000"],
    );
    assert!(whole.status.success(), "{whole:?}");
    let whole = typed_page(&whole);
    let expected = one_attachment(&whole.document.items);
    let descriptor = fixture.descriptor();
    assert_available(&fixture.env(), expected, &descriptor);
    assert_eq!(descriptor["matches"][0]["names"], json!([label]));
    let mut reconstructed = Items::default();
    let args = [
        "--json".to_owned(),
        SESSION.into(),
        "read".into(),
        "--budget".into(),
        "3".into(),
    ];
    let mut original_next = None;
    let mut seen = std::collections::BTreeSet::new();
    let mut complete = false;
    let encoded = serde_json::to_vec(&whole.document.items).unwrap().len();
    let output = cli(
        &fixture.env(),
        &args.iter().map(String::as_str).collect::<Vec<_>>(),
    );
    let mut page = typed_page(&output);
    for index in 0..=encoded {
        assert!(
            !page.document.items.is_empty(),
            "page made no item progress"
        );
        if index == 0 {
            assert!(
                !page
                    .document
                    .items
                    .iter()
                    .any(|item| matches!(item.kind, ItemKind::Attachment { .. })),
                "header-only page revealed attachment metadata"
            );
        }
        reconstructed.extend(&page.document.items);
        let Some(next) = page.document.footer.next else {
            complete = true;
            break;
        };
        assert!(
            seen.insert(serde_json::to_string(&next.request).unwrap()),
            "repeated continuation"
        );
        original_next.get_or_insert_with(|| next.clone());
        page = followed_page(&fixture.env(), &next);
    }
    assert!(complete, "finite attachment reading did not finish");
    let joined = reconstructed.finish();
    assert_eq!(joined.len(), whole.document.items.len());
    assert!(
        joined
            .iter()
            .any(|item| matches!(&item.kind, ItemKind::Text { text } if text == CAPTION))
    );
    for (actual, expected) in joined.iter().zip(&whole.document.items) {
        if !matches!(expected.kind, ItemKind::Attachment { .. }) {
            assert_eq!(actual, expected, "paging changed a source item");
        }
    }
    let actual = one_attachment(&joined);
    assert_eq!(actual.source, expected.source);
    let (
        ItemKind::Attachment {
            attachment: actual,
            availability: actual_state,
            ..
        },
        ItemKind::Attachment {
            attachment: expected,
            availability: expected_state,
            ..
        },
    ) = (&actual.kind, &expected.kind)
    else {
        unreachable!()
    };
    assert_eq!(
        actual, expected,
        "fragment reconstruction changed the complete attachment descriptor"
    );
    assert_eq!(actual_state, expected_state);
    let conflict = fixture._dir.path().join("later-export");
    std::fs::create_dir(&conflict).unwrap();
    std::fs::write(conflict.join("conversations.json"), conversation()).unwrap();
    std::fs::write(conflict.join("file-Native.dat"), b"a changed stored file").unwrap();
    assert!(
        cli(
            &fixture.env(),
            &["--json", "import", conflict.to_str().unwrap()]
        )
        .status
        .success()
    );
    let next = original_next.expect("small page must continue");
    let refused = read_failure(follow(&fixture.env(), &next));
    assert_eq!(
        serde_json::to_value(refused).unwrap()["kind"],
        "stale_cursor"
    );
}

#[test]
fn an_available_empty_attachment_installs_an_empty_verified_file() {
    let fixture = TestArchive::with_bytes(false, b"");
    assert_eq!(fixture.descriptor()["state"], "available");
    let destination = fixture._dir.path().join("empty.bin");
    let result = cli(
        &fixture.env(),
        &[
            "--json",
            ATTACHMENT,
            "read",
            "--to",
            destination.to_str().unwrap(),
        ],
    );
    assert!(result.status.success(), "{result:?}");
    assert!(std::fs::read(destination).unwrap().is_empty());
}

mod empty;
mod export_folder;

#[test]
fn original_container_name_is_not_a_member_attachment_identity() {
    let fixture =
        TestArchive::with_source_name(true, SECRET, "actual member.png", "file-Native.dat");
    let descriptor = fixture.descriptor();
    assert_eq!(descriptor["matches"].as_array().unwrap().len(), 1);
    assert_eq!(
        descriptor["matches"][0]["blob"],
        json!(polylogue_model::BlobHash::of(SECRET))
    );
}

#[test]
fn sparse_attachment_suppliers_keep_empty_and_conflicting_claims_through_transfer() {
    use polylogue_model::{BlobHash, attachment_binding::AttachmentCandidate, bundle::Record};
    let fixture = TestArchive::new(false);
    let root = fixture._dir.path();
    let export = |env: &crate::Fixture, target: &str, name: &str| {
        let path = root.join(name);
        std::fs::create_dir(&path).unwrap();
        let out = cli(
            env,
            &[
                "--json",
                target,
                "read",
                "--format",
                "jsonl",
                "--to",
                path.to_str().unwrap(),
            ],
        );
        assert!(out.status.success(), "{out:?}");
        std::fs::read_to_string(path.join("records.jsonl"))
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str::<Record>(line).unwrap())
            .collect::<Vec<_>>()
    };
    let original = export(&fixture.env(), SESSION, "complete");
    let hash = BlobHash::of(SECRET);
    let missing = AttachmentCandidate {
        hash: BlobHash::of(b"missing second body"),
        size: b"missing second body".len() as u64,
        sources: vec![],
    };
    let receive = |env: &crate::Fixture, name: &str| {
        let out = cli(
            env,
            &["--json", "import", root.join(name).to_str().unwrap()],
        );
        assert!(out.status.success(), "{out:?}");
        assert_eq!(json(&out)["work"]["errors"], json!([]));
        assert_eq!(json(&out)["refused"], json!([]));
    };
    let receiver =
        crate::Fixture::new(&root.join("sparse-archive"), &fixture.home, &fixture.config);
    let _daemon: crate::cli::Daemon = start_daemon(&receiver);
    // The message header can have only one supplier. Each disjoint
    // fragment carries independent evidence for the same native file ID.
    for (ordinal, name) in [(2, "empty-claim"), (7, "two-claims")] {
        let path = root.join(name);
        std::fs::create_dir(&path).unwrap();
        let mut records = std::fs::File::create(path.join("records.jsonl")).unwrap();
        for mut record in original.clone() {
            match &mut record {
                Record::Manifest(manifest) => {
                    manifest.inventory = None;
                    if ordinal == 2 {
                        manifest.counts.blobs = 0;
                    }
                }
                Record::Message(row) => {
                    let mut full = row.message.clone();
                    full.blocks = vec![full.blocks[0].clone(); 9];
                    row.source_version = full.content_hash().unwrap();
                    row.block_count = full.blocks.len() as u64;
                    row.block_ordinals = vec![ordinal];
                    row.message.blocks.truncate(1);
                    for binding in &mut row.bindings {
                        binding.source_version = row.source_version;
                        binding.block = ordinal;
                        binding.prior_exports.push(binding.exported_from.clone());
                        if ordinal == 2 {
                            binding.candidates.clear();
                        } else {
                            binding.candidates.push(missing.clone());
                        }
                    }
                    row.validate().unwrap();
                }
                Record::Blob(_) if ordinal == 2 => continue,
                Record::Blob(blob) => {
                    std::fs::create_dir(path.join("blobs")).unwrap();
                    std::fs::write(path.join(&blob.file.path), SECRET).unwrap();
                }
                _ => {}
            }
            serde_json::to_writer(&mut records, &record).unwrap();
            writeln!(records).unwrap();
        }
        drop(records);
        receive(&receiver, name);
    }
    let check = |env: &crate::Fixture| {
        for target in [
            "attachment:chatgpt:asset-message#2",
            "attachment:chatgpt:asset-message#7",
        ] {
            let refused = cli(env, &["--json", target, "read"]);
            assert_eq!(refused.status.code(), Some(4), "{refused:?}");
            assert!(
                String::from_utf8_lossy(&[refused.stdout, refused.stderr].concat())
                    .contains("attachment_unavailable")
            );
        }
        let out = cli(
            env,
            &[
                "--json",
                "attachment:chatgpt:asset-message#7",
                "read",
                "--input",
                &hash.to_string(),
            ],
        );
        assert!(out.status.success(), "{out:?}");
        let reply = json(&out);
        let page = attachment_page(&reply);
        assert_eq!(page["descriptor"]["state"], "ambiguous");
        assert_eq!(page["blob"], json!(hash));
        assert_eq!(page["size"], SECRET.len());
    };
    check(&receiver);
    let hidden = export(&receiver, "block:chatgpt:asset-message#2", "just-empty");
    assert!(
        !hidden
            .iter()
            .any(|record| matches!(record, Record::Blob(_)))
    );
    let received = export(&receiver, SESSION, "joined");
    let row = received
        .iter()
        .find_map(|r| {
            if let Record::Message(row) = r {
                Some(row)
            } else {
                None
            }
        })
        .unwrap();
    assert_eq!(row.block_ordinals, [2, 7]);
    assert_eq!(row.bindings.len(), 2);
    let first = &row.bindings[0];
    let second = &row.bindings[1];
    assert_eq!((first.block, second.block), (2, 7));
    assert_ne!(first.exported_from.input, second.exported_from.input);
    assert!(first.candidates.is_empty());
    assert_eq!(second.candidates[0].hash, hash);
    assert_eq!(second.candidates[1], missing);
    assert_eq!(
        second.prior_exports,
        std::slice::from_ref(&second.namespace)
    );
    assert_eq!(
        std::fs::read_dir(root.join("joined/blobs"))
            .unwrap()
            .count(),
        1
    );
    assert_eq!(
        std::fs::read(root.join("joined/blobs").join(hash.to_string())).unwrap(),
        SECRET
    );
    let next = crate::Fixture::new(&root.join("joined-archive"), &fixture.home, &fixture.config);
    let _next_daemon: crate::cli::Daemon = start_daemon(&next);
    receive(&next, "joined");
    check(&next);
    let rows = export(&next, "message:chatgpt:asset-message", "again");
    let again = rows
        .iter()
        .find_map(|r| {
            if let Record::Message(row) = r {
                Some(row)
            } else {
                None
            }
        })
        .unwrap();
    assert_eq!(again.bindings[1].candidates, second.candidates);
    assert_eq!(again.bindings[1].prior_exports, second.prior_exports);
    assert_eq!(
        std::fs::read(root.join("again/blobs").join(hash.to_string())).unwrap(),
        SECRET
    );
}

/// A capture can name a body the archive never received, and state a wrong
/// size beside a hash. Every reading, an exported bundle and a pack say so
/// for the first and show the stored length of the second.
#[test]
fn an_absent_body_and_a_wrong_size_read_alike_through_every_route() {
    use base64::Engine as _;
    use polylogue_model::{BlobHash, Block, bundle::Record, read::ValueState};
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let (absent, stored) = (
        BlobHash::of(b"never stored"),
        BlobHash::of(b"fetched file bytes"),
    );
    let responses: Vec<_> = ["lantern", "harbour", "compass"]
        .iter()
        .map(|word| {
            json!({"responseId":word, "sender":"human", "message":format!("the {word} file"),
                "fileAttachmentsMetadata":[{"fileMetadataId":format!("id-{word}"),
                    "fileName":format!("{word}.txt"), "fileMimeType":"text/plain"}]})
        })
        .collect();
    let receipt = |word: &str, body: Value| {
        let mut receipt = body;
        receipt["provider_attachment_id"] = json!(format!("id-{word}"));
        receipt["message_provider_id"] = json!(word);
        receipt
    };
    let capture = root.join("capture.json");
    let bytes = base64::engine::general_purpose::STANDARD.encode(b"fetched file bytes");
    std::fs::write(
        &capture,
        json!({"polylogue_capture_kind":"browser_llm_session", "schema_version":1,
            "provenance":{"captured_at":"2026-03-01T10:00:00Z"},
            "session":{"provider":"grok", "provider_session_id":"files", "turns":[], "attachments":[
                receipt("lantern", json!({"blob":absent.to_string(), "size_bytes":7})),
                receipt("harbour", json!({"blob":stored.to_string(), "size_bytes":99})),
                receipt("compass", json!({"content_base64":bytes})),
            ]},
            "raw_provider_payload":{"conversation":{"conversationId":"files","title":"Files"},
                "responses":{"responses":responses}}})
        .to_string(),
    )
    .unwrap();

    // Name, stated or stored size, and availability of each file shown.
    let shown = |env: &crate::Fixture| -> Vec<(String, Option<u64>, ValueState<String>)> {
        let page = typed_page(&cli(env, &["--json", "session:grok:files", "read"]));
        page.document
            .items
            .into_iter()
            .filter_map(|item| match item.kind {
                ItemKind::Attachment {
                    attachment,
                    availability,
                    open,
                    ..
                } => {
                    assert_eq!(
                        open.is_some(),
                        availability.value().is_some_and(|state| state == "present")
                    );
                    Some((attachment.name.unwrap(), attachment.size, availability))
                }
                _ => None,
            })
            .collect()
    };
    let why = polylogue_store::assets::not_stored(&absent);
    let present = || ValueState::known("present".to_owned());
    let expected = [
        (
            "lantern.txt".to_owned(),
            Some(7),
            ValueState::Unavailable {
                reason: why.clone(),
            },
        ),
        ("harbour.txt".to_owned(), Some(18), present()),
        ("compass.txt".to_owned(), Some(18), present()),
    ];
    let check = |env: &crate::Fixture| {
        assert_eq!(shown(env), expected);
        for format in ["markdown", "html"] {
            let out = cli(env, &["session:grok:files", "read", "--format", format]);
            assert_eq!(out.status.code(), Some(0), "{out:?}");
            assert!(
                String::from_utf8_lossy(&out.stdout).contains(&why),
                "{out:?}"
            );
        }
        let found = cli(env, &["--json", "lantern"]);
        assert_eq!(found.status.code(), Some(0), "{found:?}");
        assert!(String::from_utf8_lossy(&found.stdout).contains("grok:lantern"));
        let bytes = cli(env, &["--json", "attachment:grok:lantern#1", "read"]);
        assert_eq!(bytes.status.code(), Some(4), "{bytes:?}");
        let said = [bytes.stdout, bytes.stderr].concat();
        assert!(String::from_utf8_lossy(&said).contains(&why));
        let bytes = cli(env, &["--json", "attachment:grok:harbour#1", "read"]);
        assert_eq!(attachment_page(&json(&bytes))["size"], 18);
    };
    let import = |env: &crate::Fixture, path: &std::path::Path| {
        let mut args = vec!["--json", "import", path.to_str().unwrap()];
        if path == capture {
            args.extend(["--origin", "browser-capture"]);
        }
        let out = cli(env, &args);
        // What a pack brings is stored when the import answers, and read after.
        let code = if path.extension().is_some_and(|kind| kind == "pack") {
            5
        } else {
            0
        };
        assert_eq!(out.status.code(), Some(code), "{out:?}");
        assert_eq!(json(&out)["work"]["errors"], json!([]));
        assert_eq!(json(&out)["refused"], json!([]));
        wait_status(env, |status| status["store"]["messages"] == 3);
    };

    let first = crate::Fixture::under(&root.join("first"));
    let _daemon: Daemon = start_daemon(&first);
    import(&first, &capture);
    check(&first);

    // The version, body and sizes of each file an archive writes out.
    let export = |env: &crate::Fixture, name: &str| {
        let bundle = root.join(name);
        std::fs::create_dir(&bundle).unwrap();
        let to = bundle.to_str().unwrap();
        let read = ["--json", "session:grok:files", "read", "--format", "jsonl"];
        let out = cli(env, &[&read[..], &["--to", to]].concat());
        assert_eq!(out.status.code(), Some(0), "{out:?}");
        let names: Vec<_> = std::fs::read_dir(bundle.join("blobs"))
            .unwrap()
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .collect();
        assert_eq!(names, [stored.to_string()]);
        let mut files = Vec::new();
        for line in std::fs::read_to_string(bundle.join("records.jsonl"))
            .unwrap()
            .lines()
        {
            if let Record::Message(row) = serde_json::from_str(line).unwrap() {
                for block in row.message.blocks {
                    if let Block::File(file) = block {
                        let body = (file.blob, file.size, file.stated_size);
                        files.push((row.source_version, body));
                    }
                }
            }
        }
        files
    };
    let written = export(&first, "bundle");
    let bodies: Vec<_> = written.iter().map(|(_, body)| *body).collect();
    assert_eq!(
        bodies,
        [
            (Some(absent), Some(7), Some(Some(7))),
            (Some(stored), Some(18), Some(Some(99))),
            (Some(stored), Some(18), None)
        ]
    );
    let pack = root.join("evidence.pack");
    let out = cli(&first, &["--json", "dev", "pack", pack.to_str().unwrap()]);
    assert_eq!(out.status.code(), Some(0), "{out:?}");
    for (name, source) in [("bundle", root.join("bundle")), ("pack", pack)] {
        let env = crate::Fixture::under(&root.join(format!("from-{name}")));
        let _daemon: Daemon = start_daemon(&env);
        import(&env, &source);
        check(&env);
        assert_eq!(export(&env, &format!("again-{name}")), written);
    }
}
