use super::*;
use polylogue_model::{Author, ReadPosition, Timestamp};
use std::io::{BufRead, BufReader};
fn begin() -> ReadHeader {
    ReadHeader {
        target: "query:synthetic".into(),
        view: View::Transcript,
        title: ValueState::known("Synthetic bundle".into()),
        kind: HeaderKind::Query {
            query: "sessions".into(),
        },
        figures: vec![],
        zone: None,
        snapshot: Some(Box::new(ReadSnapshot {
            selection: BundleSelection::Query {
                query: polylogue_model::BlobHash([170; 32]),
            },
            execution: None,
            selector: "sessions".into(),
            ran_at: Timestamp::from_unix_ms(1).unwrap(),
            read_position: ReadPosition {
                index_instance: "synthetic".into(),
                index: 1,
                inputs: 1,
                authored: 1,
                queries: 1,
            },
            missing: Vec::new(),
            enabled_alternates: vec![],
            author: Author::Operator,
            notes: vec![],
            incomplete: vec![],
        })),
        options: Some(Box::new(ReadOptions::default())),
    }
}
fn session(native_id: &str) -> ReadRecord {
    let session = serde_json::from_value(
        serde_json::json!({"id":format!("codex:{native_id}"),"kind":"main"}),
    )
    .unwrap();
    ReadRecord::Original {
        record: Box::new(Record::Session(SessionRecord {
            copy_sources: Vec::new(),
            reference: format!("session:codex:{native_id}"),
            commit: 1,
            session,
        })),
        parts: vec![ReadPart::Item(ReadItem {
            source: Source::record(format!("session:codex:{native_id}")),
            kind: ItemKind::Text {
                text: "archived <script>text</script>".into(),
            },
        })],
    }
}
fn complete(sessions: u64) -> ReadFooter {
    ReadFooter {
        counts: Counts {
            sessions,
            ..Default::default()
        },
        ..Default::default()
    }
}
fn manifest(path: &Path) -> Manifest {
    let file = File::open(path.join("manifest.json"))
        .or_else(|_| File::open(path.join("records.jsonl")))
        .unwrap();
    match serde_json::Deserializer::from_reader(file)
        .into_iter::<Record>()
        .next()
        .unwrap()
        .unwrap()
    {
        Record::Manifest(manifest) => *manifest,
        _ => panic!("manifest first"),
    }
}

#[test]
fn bundle_selection_keeps_repeated_occurrences_when_records_are_deduplicated() {
    let root = tempfile::tempdir().unwrap();
    let destination = root.path().join("bundle");
    let mut begin = begin();
    let references = ["session:codex:b", "session:codex:a", "session:codex:b"];
    begin.snapshot.as_mut().unwrap().selection = BundleSelection::fixed(
        references
            .iter()
            .map(|text| polylogue_model::Reference::parse(text).unwrap())
            .collect(),
    )
    .unwrap();
    let mut sink = Bundle::new(&destination, begin, Format::Jsonl).unwrap();
    for id in ["b", "a", "b"] {
        sink.push(session(id)).unwrap();
    }
    sink.finish(complete(3)).unwrap();
    let file = File::open(destination.join("records.jsonl")).unwrap();
    let manifest = polylogue_sources::polylogue_bundle::manifest(file)
        .unwrap()
        .unwrap();
    assert_eq!(manifest.counts.sessions, 2);
    let BundleSelection::Fixed {
        references: actual, ..
    } = manifest.selection
    else {
        panic!("fixed selection missing")
    };
    assert_eq!(
        actual.iter().map(ToString::to_string).collect::<Vec<_>>(),
        references
    );
}
/// A file of the bundle links to the files of the sessions it can open, and
/// leaves the command for one that is not in it.
#[test]
fn rendered_files_link_to_the_sessions_beside_them() {
    let open = |id: &str| ItemKind::Indicator {
        time: None,
        indicator: IndicatorKind::Compacted,
        text: String::new(),
        expand: Some(Box::new(ReadyCall {
            request: command_surface::RunnableRequest::new(
                "rows",
                serde_json::json!({"selection": format!("session:codex:{id}"),
                    "steps": [{"verb": "read"}]}),
                "open",
            ),
        })),
    };
    for (format, extension) in [(Format::Markdown, "md"), (Format::Html, "html")] {
        let root = tempfile::tempdir().unwrap();
        let destination = root.path().join("bundle");
        let mut sink = Bundle::new(&destination, begin(), format).unwrap();
        let mut first = session("first");
        let ReadRecord::Original { parts, .. } = &mut first else {
            unreachable!("a session is an original record")
        };
        for id in ["a/../b", "elsewhere"] {
            parts.push(ReadPart::Item(ReadItem {
                source: Source::record("session:codex:first"),
                kind: open(id),
            }));
        }
        sink.push(first).unwrap();
        sink.push(session("a/../b")).unwrap();
        sink.finish(complete(2)).unwrap();

        assert!(
            destination
                .join(format!("codex/a%2F%2E%2E%2Fb.{extension}"))
                .is_file()
        );
        let url = format!("codex/a%252F%252E%252E%252Fb.{extension}");
        let page =
            fs::read_to_string(destination.join(format!("codex/first.{extension}"))).unwrap();
        let index = fs::read_to_string(destination.join(format!("index.{extension}"))).unwrap();
        let link = |url: &str| match format {
            Format::Html => format!("href=\"{url}\""),
            _ => format!("]({url})"),
        };
        assert!(page.contains(&link(&format!("../{url}"))), "{page}");
        assert!(index.contains(&link(&url)), "{index}");
        assert!(page.contains("session:codex:elsewhere"), "{page}");
        assert!(!page.contains("elsewhere."), "{page}");
    }
}
#[test]
fn bundle_formats_pin_inventory_and_keep_source_records() {
    for format in [Format::Json, Format::Jsonl, Format::Markdown, Format::Html] {
        let root = tempfile::tempdir().unwrap();
        let destination = root.path().join("bundle");
        let mut sink = Bundle::new(&destination, begin(), format).unwrap();
        sink.push(session("a/../b")).unwrap();
        sink.push(session("last")).unwrap();
        sink.finish(complete(2)).unwrap();
        let manifest = manifest(&destination);
        assert_eq!(manifest.counts.sessions, 2);
        let pin = manifest.inventory.unwrap();
        assert_eq!(describe(&destination, &pin.path).unwrap(), pin);
        // Every inventory member is a published file with the bytes it names.
        let members = fs::read_to_string(destination.join("members.jsonl")).unwrap();
        for member in members.lines() {
            let item: InventoryRecord = serde_json::from_str(member).unwrap();
            assert_eq!(describe(&destination, &item.file.path).unwrap(), item.file);
        }
        if format == Format::Json {
            let records: Vec<Record> = serde_json::from_reader(
                File::open(destination.join("codex/a%2F%2E%2E%2Fb.json")).unwrap(),
            )
            .unwrap();
            assert_eq!(records.len(), 1);
            assert_eq!(records[0].reference(), Some("session:codex:a/../b"));
        }
        if format == Format::Jsonl {
            let file = File::open(destination.join("records.jsonl")).unwrap();
            assert_eq!(BufReader::new(file).lines().count(), 3);
            let inventory = fs::read_to_string(destination.join("members.jsonl")).unwrap();
            assert_eq!(inventory, "");
        }
        if format == Format::Html {
            let html = fs::read_to_string(destination.join("codex/last.html")).unwrap();
            assert!(html.contains("&lt;script&gt;"));
            assert!(!html.contains("<script>"));
        }
    }
}
#[test]
fn final_count_failure_and_disconnect_preserve_previous_bundle_and_staging() {
    let root = tempfile::tempdir().unwrap();
    let destination = root.path().join("bundle");
    let mut first = Bundle::new(&destination, begin(), Format::Json).unwrap();
    first.push(session("previous")).unwrap();
    first.finish(complete(1)).unwrap();
    let original = fs::read(destination.join("manifest.json")).unwrap();
    let mut failed = Bundle::new(&destination, begin(), Format::Json).unwrap();
    let staging = failed.staging().to_owned();
    failed.push(session("new")).unwrap();
    assert_eq!(
        failed.finish(complete(2)).unwrap_err().message,
        "final read counts differ from received records"
    );
    assert!(staging.exists());
    let kept = ExportItems::in_directory(&staging.join("_staging")).unwrap();
    let recovered: ReadRecord = serde_json::from_reader(
        kept.source_item("session:codex:new")
            .unwrap()
            .unwrap()
            .reader,
    )
    .unwrap();
    assert_eq!(
        recovered.record().unwrap().reference(),
        Some("session:codex:new")
    );
    drop(kept);
    assert_eq!(
        fs::read(destination.join("manifest.json")).unwrap(),
        original
    );
    let mut disconnected = Bundle::new(&destination, begin(), Format::Json).unwrap();
    let staging = disconnected.staging().to_owned();
    disconnected.push(session("disconnected")).unwrap();
    drop(disconnected);
    assert!(staging.exists());
    let kept = ExportItems::in_directory(&staging.join("_staging")).unwrap();
    assert!(
        kept.source_item("session:codex:disconnected")
            .unwrap()
            .is_some()
    );
    assert_eq!(
        fs::read(destination.join("manifest.json")).unwrap(),
        original
    );
}
#[test]
fn replacement_atomically_exchanges_complete_directories() {
    let root = tempfile::tempdir().unwrap();
    let destination = root.path().join("bundle");
    for name in ["old", "new"] {
        let mut sink = Bundle::new(&destination, begin(), Format::Json).unwrap();
        let staging = sink.staging().to_owned();
        sink.push(session(name)).unwrap();
        sink.finish(complete(1)).unwrap();
        if name == "new" {
            assert!(staging.join("codex/old.json").exists());
        }
    }
    assert!(destination.join("codex/new.json").exists());
    assert!(!destination.join("codex/old.json").exists());
}
#[test]
fn unrelated_directories_and_symlinks_are_refused() {
    let root = tempfile::tempdir().unwrap();
    let destination = root.path().join("unrelated");
    fs::create_dir(&destination).unwrap();
    fs::write(destination.join("keep"), b"operator bytes").unwrap();
    let refused = Bundle::new(&destination, begin(), Format::Json)
        .err()
        .unwrap();
    assert_eq!(
        refused.message,
        "destination is not a current bundle directory"
    );
    assert_eq!(
        fs::read(destination.join("keep")).unwrap(),
        b"operator bytes"
    );
    // A link to a valid bundle is refused for being a link.
    let real = root.path().join("real");
    let mut sink = Bundle::new(&real, begin(), Format::Json).unwrap();
    sink.push(session("kept")).unwrap();
    sink.finish(complete(1)).unwrap();
    let manifest_bytes = fs::read(real.join("manifest.json")).unwrap();
    let link = root.path().join("link");
    std::os::unix::fs::symlink(&real, &link).unwrap();
    let refused = Bundle::new(&link, begin(), Format::Json).err().unwrap();
    assert_eq!(refused.message, "destination must be a bundle directory");
    assert_eq!(
        fs::read(real.join("manifest.json")).unwrap(),
        manifest_bytes
    );
}
#[test]
fn blob_hash_failure_writes_nothing_and_offsets_are_checked() {
    let root = tempfile::tempdir().unwrap();
    let destination = root.path().join("bundle");
    let mut sink = Bundle::new(&destination, begin(), Format::Json).unwrap();
    let hash = BlobHash::of(b"correct");
    sink.blob_chunk(hash, 0, b"altered").unwrap();
    sink.push(ReadRecord::Original {
        record: Box::new(Record::Blob(BlobRecord {
            reference: format!("blob:{hash}"),
            file: FileDescriptor {
                path: format!("blobs/{hash}"),
                hash,
                size: 7,
            },
        })),
        parts: vec![],
    })
    .unwrap();
    assert_eq!(
        sink.finish(ReadFooter {
            counts: Counts {
                blobs: 1,
                ..Default::default()
            },
            ..Default::default()
        })
        .unwrap_err()
        .message,
        "blob bytes do not match descriptor"
    );
    assert!(!destination.exists());
    let mut sink = Bundle::new(&destination, begin(), Format::Json).unwrap();
    sink.blob_chunk(hash, 0, b"c").unwrap();
    sink.blob_chunk(hash, 1, b"orrect").unwrap();
    assert_eq!(
        sink.blob_chunk(hash, 8, b"!").unwrap_err().message,
        "noncontiguous blob chunk"
    );
}
#[test]
fn duplicate_frames_deduplicate_content_and_conflicts_poison_delivery() {
    let root = tempfile::tempdir().unwrap();
    let destination = root.path().join("bundle");
    let mut sink = Bundle::new(&destination, begin(), Format::Json).unwrap();
    sink.push(session("one")).unwrap();
    sink.push(session("one")).unwrap();
    sink.finish(complete(2)).unwrap();
    assert_eq!(manifest(&destination).counts.sessions, 1);
    let mut sink = Bundle::new(&destination, begin(), Format::Json).unwrap();
    sink.push(session("one")).unwrap();
    let mut changed = session("one");
    if let ReadRecord::Original { record, .. } = &mut changed
        && let Record::Session(record) = &mut **record
    {
        record.commit = 2;
    }
    assert_eq!(
        sink.push(changed).unwrap_err().message,
        "conflicting duplicate bundle reference"
    );
    assert_eq!(
        sink.finish(complete(2)).unwrap_err().message,
        "bundle delivery already failed"
    );
}
#[test]
fn long_opaque_names_have_bounded_distinct_components() {
    let native_id = "x/".repeat(1000);
    let a = SessionId::parse(&format!("codex:{native_id}")).unwrap();
    let b = SessionId::parse(&format!("codex:{native_id}b")).unwrap();
    assert_eq!(
        session_path(&a),
        format!("codex/~{}", blake3::hash(native_id.as_bytes()).to_hex())
    );
    assert_ne!(session_path(&a), session_path(&b));
}

#[test]
fn sparse_records_union_in_the_physical_session_and_preserve_the_body_source() {
    let message:polylogue_model::Message=serde_json::from_value(serde_json::json!({"id":"codex:message","session":"codex:session","role":"assistant","blocks":[{"type":"text","text":"first"},{"type":"text","text":"second"}]})).unwrap();
    let full = MessageRecord {
        injections: Vec::new(),
        bindings: Vec::new(),
        copied_for: Vec::new(),
        reference: "message:codex:message".into(),
        commit: 2,
        owner: SessionId::parse("codex:owner").unwrap(),
        order: 0,
        source_version: message.content_hash().unwrap(),
        block_count: 2,
        block_ordinals: vec![0, 1],
        message,
    };
    let mut first = full.clone();
    first.message.blocks.pop();
    first.block_ordinals.pop();
    let mut second = full.clone();
    second.message.blocks.remove(0);
    second.block_ordinals.remove(0);
    let root = tempfile::tempdir().unwrap();
    let destination = root.path().join("bundle");
    let mut sink = Bundle::new(&destination, begin(), Format::Json).unwrap();
    sink.push(session("owner")).unwrap();
    for record in [second, first.clone(), full.clone(), first] {
        sink.push(ReadRecord::Original {
            record: Box::new(Record::Message(Box::new(record))),
            parts: vec![],
        })
        .unwrap();
    }
    sink.finish(ReadFooter {
        counts: Counts {
            sessions: 1,
            messages: 4,
            ..Default::default()
        },
        ..Default::default()
    })
    .unwrap();
    let records: Vec<Record> =
        serde_json::from_reader(File::open(destination.join("codex/owner.json")).unwrap()).unwrap();
    assert_eq!(records.len(), 2);
    assert_eq!(records[1], Record::Message(Box::new(full)));
    assert_eq!(manifest(&destination).counts.messages, 1);
}

#[test]
fn blob_chunks_are_pinned_and_unclaimed_bytes_are_refused() {
    let root = tempfile::tempdir().unwrap();
    let destination = root.path().join("bundle");
    let hash = BlobHash::of(b"complete");
    let mut sink = Bundle::new(&destination, begin(), Format::Jsonl).unwrap();
    sink.blob_chunk(hash, 0, b"com").unwrap();
    sink.blob_chunk(hash, 3, b"plete").unwrap();
    sink.push(ReadRecord::Original {
        record: Box::new(Record::Blob(BlobRecord {
            reference: format!("blob:{hash}"),
            file: FileDescriptor {
                path: format!("blobs/{hash}"),
                hash,
                size: 8,
            },
        })),
        parts: vec![],
    })
    .unwrap();
    sink.finish(ReadFooter {
        counts: Counts {
            blobs: 1,
            ..Default::default()
        },
        ..Default::default()
    })
    .unwrap();
    assert_eq!(
        fs::read(destination.join(format!("blobs/{hash}"))).unwrap(),
        b"complete"
    );
    let mut sink = Bundle::new(&destination, begin(), Format::Jsonl).unwrap();
    sink.blob_chunk(hash, 0, b"unclaimed").unwrap();
    assert_eq!(
        sink.finish(complete(0)).unwrap_err().message,
        "blob bytes have no stored descriptor"
    );
    assert_eq!(manifest(&destination).counts.blobs, 1);
}

#[test]
fn injected_member_write_failure_keeps_previous_destination() {
    let root = tempfile::tempdir().unwrap();
    let destination = root.path().join("bundle");
    let mut sink = Bundle::new(&destination, begin(), Format::Json).unwrap();
    sink.push(session("old")).unwrap();
    sink.finish(complete(1)).unwrap();
    let mut sink = Bundle::new(&destination, begin(), Format::Json).unwrap();
    let staging = sink.staging().to_owned();
    sink.push(session("new")).unwrap();
    fs::write(staging.join("codex"), b"fault: directory cannot be created").unwrap();
    let error = sink.finish(complete(1)).unwrap_err();
    assert_eq!(error.staging, staging);
    assert!(destination.join("codex/old.json").exists());
    assert!(!destination.join("codex/new.json").exists());
}

#[test]
fn presentation_omissions_render_without_source_payload() {
    for format in [Format::Json, Format::Jsonl, Format::Markdown, Format::Html] {
        let root = tempfile::tempdir().unwrap();
        let destination = root.path().join("bundle");
        let mut sink = Bundle::new(&destination, begin(), format).unwrap();
        sink.push(ReadRecord::Presentation {
            parts: vec![ReadPart::Item(ReadItem {
                source: Source::record("document:omitted"),
                kind: ItemKind::Omission {
                    count: ValueState::known(1),
                    unit: "document".into(),
                    why: "view excludes document content".into(),
                    continue_call: None,
                },
            })],
        })
        .unwrap();
        let summary = sink.finish(complete(0)).unwrap();
        assert_eq!(summary.counts, Counts::default());
        assert_eq!(manifest(&destination).counts, Counts::default());
        if matches!(format, Format::Markdown | Format::Html) {
            let path = format!(
                "_records/{}.{}",
                blake3::hash(b"document:omitted").to_hex(),
                if format == Format::Html { "html" } else { "md" }
            );
            assert!(
                fs::read_to_string(destination.join(path))
                    .unwrap()
                    .contains("view excludes document content")
            );
            assert!(
                fs::read(destination.join("records.jsonl"))
                    .unwrap()
                    .is_empty()
            );
        }
        if format == Format::Jsonl {
            let records: Vec<Record> = serde_json::Deserializer::from_reader(
                File::open(destination.join("records.jsonl")).unwrap(),
            )
            .into_iter()
            .map(|r| r.unwrap())
            .collect();
            assert_eq!(records.len(), 1);
        }
    }
}

/// A bundle names each session's directory by its origin and the encoded
/// native ID, so names on disk are fixed: ASCII letters, digits, `-` and `_`
/// stay, every other UTF-8 byte is `%XX` in uppercase. Every byte value a
/// string can hold (each character up to U+00FF) and hand-written mixed IDs.
#[test]
fn session_paths_keep_their_names_on_disk() {
    let path = |native: &str| {
        session_path(&polylogue_model::SessionId::parse(&format!("codex:{native}")).unwrap())
    };
    for code in 0u32..=0xFF {
        let text = char::from_u32(code).unwrap().to_string();
        let expected: String = text
            .bytes()
            .map(|byte| match byte {
                b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'-' | b'_' => {
                    char::from(byte).to_string()
                }
                _ => format!("%{byte:02X}"),
            })
            .collect();
        assert_eq!(path(&text), format!("codex/{expected}"), "U+{code:04X}");
    }
    for (native, name) in [
        ("abcXYZ019-_", "codex/abcXYZ019-_"),
        ("100%", "codex/100%25"),
        ("%2F", "codex/%252F"),
        ("a/b..c", "codex/a%2Fb%2E%2Ec"),
        ("x y:z~", "codex/x%20y%3Az%7E"),
        ("é", "codex/%C3%A9"),
        ("日本", "codex/%E6%97%A5%E6%9C%AC"),
        ("🙂", "codex/%F0%9F%99%82"),
    ] {
        assert_eq!(path(native), name, "{native:?}");
    }
}
