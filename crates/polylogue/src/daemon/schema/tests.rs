use super::*;
use polylogue_store::read::limit::ReadLimit;
use polylogue_store::{Archive, ArchiveLock, Batch, Change, InputKey, Observation, Writer};
use std::sync::mpsc::channel;
use std::time::Duration;

struct Stored {
    writer: Option<Writer>,
    archive: Archive,
    _lock: ArchiveLock,
    _dir: tempfile::TempDir,
}
impl Stored {
    fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let (archive, lock) = Archive::open_or_create(&dir.path().join("archive")).unwrap();
        let writer = Writer::start(&archive).unwrap();
        Self {
            writer: Some(writer),
            archive,
            _lock: lock,
            _dir: dir,
        }
    }
    fn put(
        &self,
        input: &str,
        format: &str,
        revision: bool,
        path: &str,
        seen: i64,
        bytes: &[u8],
    ) -> i64 {
        self.writer
            .as_ref()
            .unwrap()
            .store_bytes(
                self.archive.prepare_bytes(bytes).unwrap(),
                Batch {
                    input: InputKey {
                        id: input.into(),
                        format: format.into(),
                        route: polylogue_model::Route::Live,
                    },
                    change: if revision {
                        Change::Rewritten
                    } else {
                        Change::First
                    },
                    observation: Some(Observation {
                        machine: "synthetic".into(),
                        host: "synthetic".into(),
                        path: path.into(),
                        path_bytes: path.as_bytes().to_vec(),
                        facts: None,
                        seen_at_ms: seen,
                        import: None,
                        container: None,
                        database: None,
                    }),
                    length: bytes.len() as u64,
                    parse: vec![],
                    release: Default::default(),
                },
            )
            .unwrap()
            .revision
    }
    fn read(&self, selection: InferArguments) -> Inference {
        observe(
            &ReadPool::open(&self.archive).unwrap(),
            &Requests::default(),
            selection,
        )
        .unwrap()
    }
}
fn selection(origin: Option<&str>, inputs: &[&str], revision: Option<i64>) -> InferArguments {
    InferArguments {
        origin: origin.map(str::to_owned),
        inputs: inputs.iter().map(|s| (*s).into()).collect(),
        revision,
        since: None,
        fields: BTreeSet::new(),
    }
}

fn inventory(root: &Path) -> BTreeMap<std::path::PathBuf, Option<blake3::Hash>> {
    fn visit(
        root: &Path,
        path: &Path,
        files: &mut BTreeMap<std::path::PathBuf, Option<blake3::Hash>>,
    ) {
        for entry in std::fs::read_dir(path).unwrap() {
            let entry = entry.unwrap();
            let path = entry.path();
            // SQLite's shared memory holds reader coordination, not archive rows.
            if path
                .file_name()
                .unwrap()
                .to_string_lossy()
                .ends_with("-shm")
            {
                continue;
            }
            if path.is_dir() {
                files.insert(path.strip_prefix(root).unwrap().to_owned(), None);
                visit(root, &path, files);
            } else {
                files.insert(
                    path.strip_prefix(root).unwrap().to_owned(),
                    Some(blake3::hash(&std::fs::read(path).unwrap())),
                );
            }
        }
    }
    let mut files = BTreeMap::new();
    visit(root, root, &mut files);
    files
}

#[test]
fn schema_tools_no_values_stored_revisions_and_unreadable_records() {
    let mut stored = Stored::new();
    let first = stored.put(
        "selected",
        "claude-code",
        false,
        "/absent/provider.jsonl",
        10,
        b"{\"id\":\"private scalar\"}\nmalformed\n",
    );
    let second = stored.put(
        "selected",
        "claude-code",
        true,
        "/absent/provider.jsonl",
        20,
        b"{\"count\":2}\n",
    );
    // The segment writer publishes its length marker after the capture
    // commit. Finish that work before taking the byte-for-byte baseline.
    drop(stored.writer.take());
    let before = inventory(&stored.archive.root);
    let report = stored.read(selection(
        Some("claude-code"),
        &["selected", "missing"],
        Some(first),
    ));
    assert_eq!(inventory(&stored.archive.root), before);
    let schema = &report.origins["claude-code"];
    assert_eq!(
        (
            schema.records,
            schema.unreadable_records,
            schema.unreadable_inputs
        ),
        (1, 1, 0)
    );
    // The record root and its one field; the malformed line adds none.
    assert_eq!(
        schema.fields.keys().map(String::as_str).collect::<Vec<_>>(),
        ["", "/id"]
    );
    assert_eq!(schema.selection[0].revision, Some(first));
    assert_eq!(report.selection.missing_revisions, ["missing"]);
    assert_eq!(report.selection.selected_inputs, 1);
    // The first revision holds 24 bytes of JSON and 10 of an unreadable line.
    assert_eq!(report.selection.read_bytes, 34);
    assert_eq!(report.selection.selected_bytes, 34);
    let text = serde_json::to_string(&report).unwrap();
    for secret in ["private scalar", "/absent", "provider.jsonl"] {
        assert!(!text.contains(secret));
    }
    let latest = stored.read(selection(Some("claude-code"), &["selected"], None));
    assert_eq!(
        latest.origins["claude-code"].selection[0].revision,
        Some(second)
    );
    assert!(latest.origins["claude-code"].fields.contains_key("/count"));
    let wrong = stored.read(selection(Some("codex"), &["selected"], None));
    assert_eq!(
        wrong.origins["claude-code"].selection[0]
            .unreadable
            .as_deref(),
        Some("different_origin")
    );
    let absent = stored.read(selection(Some("claude-code"), &["selected"], Some(8)));
    assert_eq!(absent.selection.missing_revisions, ["selected"]);
    assert_eq!(absent.selection.selected_inputs, 0);
}

#[test]
fn browser_captures_are_refused_without_reading_their_bytes() {
    let stored = Stored::new();
    let origin = polylogue_sources::browser_capture::ORIGIN;
    stored.put(
        "capture",
        origin,
        false,
        "/absent/capture.log",
        10,
        b"{\"id\":\"synthetic\"}",
    );
    let report = stored.read(selection(Some(origin), &["capture"], None));
    let schema = &report.origins[origin];
    assert_eq!(
        schema.selection[0].unreadable.as_deref(),
        Some("browser_capture_format")
    );
    assert_eq!((schema.records, schema.unreadable_inputs), (0, 1));
    assert_eq!(report.selection.read_bytes, 0);
}

#[test]
fn schema_selection_continues_every_page_and_time_bound_is_observation_time() {
    let stored = Stored::new();
    for i in 0..130 {
        stored.put(
            &format!("input-{i:03}"),
            "claude-code",
            false,
            "/absent/session.jsonl",
            100,
            b"{\"a\":null}\n",
        );
    }
    stored.put(
        "latest",
        "claude-code",
        false,
        "/absent/session.jsonl",
        200,
        b"{\"later\":true}\n",
    );
    let all = stored.read(selection(Some("claude-code"), &[], None));
    assert_eq!(all.origins["claude-code"].selection.len(), 131);
    assert_eq!(all.origins["claude-code"].records, 131);
    assert!(!all.origins["claude-code"].sample);
    let mut since = selection(Some("claude-code"), &[], None);
    since.since = Some("1970-01-01T00:00:00.150Z".into());
    let recent = stored.read(since);
    assert_eq!(recent.origins["claude-code"].selection.len(), 1);
    assert_eq!(recent.origins["claude-code"].selection[0].input, "latest");
    assert!(recent.origins["claude-code"].sample);
}

#[test]
fn inference_selections_are_validated_before_any_read() {
    let mut unknown_origin = selection(Some("no-such-origin"), &[], None);
    assert_eq!(unknown_origin.validate(), Err("unknown origin".to_owned()));
    unknown_origin.origin = None;
    assert_eq!(unknown_origin.validate(), Ok(()));
    assert_eq!(
        selection(None, &[], Some(0)).validate(),
        Err("revision must be positive".to_owned())
    );
    let mut naive = selection(None, &[], None);
    naive.since = Some("2026-01-01T00:00:00".into());
    assert_eq!(
        naive.validate(),
        Err("since needs RFC 3339 with a UTC offset".to_owned())
    );
    naive.since = Some("2026-01-01T00:00:00Z".into());
    assert_eq!(naive.validate(), Ok(()));
    let mut both = selection(None, &["input"], None);
    both.since = Some("2026-01-01T00:00:00Z".into());
    assert_eq!(
        both.validate(),
        Err("select explicit inputs or --since".to_owned())
    );
}

#[test]
fn explicit_inputs_make_the_report_a_sample() {
    let stored = Stored::new();
    stored.put(
        "first",
        "claude-code",
        false,
        "/absent/session.jsonl",
        10,
        b"{\"a\":1}\n",
    );
    let explicit = stored.read(selection(Some("claude-code"), &["first"], None));
    assert!(explicit.selection.missing_revisions.is_empty());
    assert!(explicit.origins["claude-code"].sample);
    let everything = stored.read(selection(Some("claude-code"), &[], None));
    assert!(!everything.origins["claude-code"].sample);
}

#[test]
fn compressed_containers_and_decoded_revisions_use_their_stored_framing() {
    let stored = Stored::new();
    let plain = b"{\"native\":\"private value\"}\n";
    let compressed = zstd::stream::encode_all(&plain[..], 1).unwrap();
    stored.put(
        "container",
        "codex-compressed",
        false,
        "/absent/rollout-synthetic.jsonl.zst",
        1,
        &compressed,
    );
    stored.put(
        "native",
        "codex",
        false,
        "/absent/rollout-synthetic.jsonl.zst",
        1,
        plain,
    );
    stored.put(
        "db",
        "tool-database",
        false,
        "/absent/tool.sqlite",
        1,
        b"{\"schema\":{\"empty\":\"private SQL\"}}\n",
    );
    stored.put(
        "binary",
        "zip-member",
        false,
        "/absent/image.png",
        1,
        b"binary bytes",
    );
    let report = stored.read(selection(None, &[], None));
    for origin in ["codex", "codex-compressed"] {
        assert_eq!(report.origins[origin].records, 1);
        assert!(report.origins[origin].fields.contains_key("/native"));
        assert_eq!(report.origins[origin].unreadable_inputs, 0);
    }
    assert!(report.origins["tool-database"].tables["empty"].unobserved_columns);
    assert_eq!(report.origins["zip-member"].unreadable_inputs, 1);
    assert!(!serde_json::to_string(&report).unwrap().contains("private"));
}

/// A file an origin keeps beside its database (a Hermes trajectory) is read
/// in its own framing; only the database's input is a row dump.
#[test]
fn a_file_beside_a_row_dump_database_is_read_in_its_own_framing() {
    let stored = Stored::new();
    stored.put(
        "trajectory",
        "hermes",
        false,
        "/absent/.hermes/observability/nemo-relay/atif/run.json",
        1,
        b"{\"steps\":[{\"role\":\"user\"}]}",
    );
    let report = stored.read(selection(Some("hermes"), &[], None));
    let hermes = &report.origins["hermes"];
    assert_eq!((hermes.records, hermes.unreadable_inputs), (1, 0));
    assert!(hermes.fields.contains_key("/steps"));
}

#[test]
fn idle_inference_yields_at_stream_reads_and_cancellation_releases_its_lease() {
    let gate = Requests::default();
    let foreground = gate.enter().unwrap();
    foreground.foreground(true);
    let cancellation = polylogue_store::cancellation::Cancellation::default();
    let limit = ReadLimit::without_deadline(cancellation.clone());
    std::thread::scope(|scope| {
        let (started, waiting) = channel();
        let (done, finished) = channel();
        let gate = &gate;
        scope.spawn(move || {
            limit.scope(|| {
                started.send(()).unwrap();
                done.send(gate.background().map(drop)).unwrap();
            })
        });
        waiting.recv().unwrap();
        cancellation.cancel();
        assert!(matches!(
            finished.recv_timeout(Duration::from_secs(2)).unwrap(),
            Err(StoreError::ReadCancelled)
        ));
    });
    drop(foreground);
    let _turn = gate.background().unwrap();
    let stored = Stored::new();
    stored.put("a", "claude-code", false, "/a.jsonl", 1, b"abcdef");
    // Frames written after the chain is loaded, still in the log: a
    // transaction begun after them would keep a truncating checkpoint out.
    stored.put("b", "claude-code", false, "/b.jsonl", 1, b"ghijkl");
    let pool = ReadPool::open(&stored.archive).unwrap();
    let source = {
        let reader = pool.reader().unwrap();
        let input = reader.schema_input("a", None).unwrap().unwrap();
        let chain = reader
            .stored_chain(&input.input, input.chain, input.length)
            .unwrap();
        chain.reader(Arc::new(reader.blob_reader().unwrap()))
    };
    let archive = rusqlite::Connection::open(stored.archive.paths.inputs_db()).unwrap();
    archive.busy_timeout(Duration::ZERO).unwrap();
    let checkpoint = || -> i64 {
        archive
            .query_row("PRAGMA wal_checkpoint(TRUNCATE)", [], |r| r.get(0))
            .unwrap()
    };
    std::thread::scope(|scope| {
        let (first, started) = channel();
        let (next, proceed) = channel();
        let (done, finished) = channel();
        let gate_ref = &gate;
        scope.spawn(move || {
            let count = std::cell::Cell::new(0);
            let mut stream = IdleRead {
                source,
                gate: gate_ref,
                read: &count,
            };
            let mut byte = [0];
            stream.read_exact(&mut byte).unwrap();
            first.send(byte).unwrap();
            proceed.recv().unwrap();
            stream.read_exact(&mut byte).unwrap();
            done.send((byte, count.get())).unwrap();
        });
        assert_eq!(started.recv().unwrap(), [b'a']);
        stored.put("c", "claude-code", false, "/c.jsonl", 1, b"mnopqr");
        let foreground = gate.enter().unwrap();
        foreground.foreground(true);
        next.send(()).unwrap();
        assert_eq!(
            finished.recv_timeout(Duration::from_millis(40)),
            Err(std::sync::mpsc::RecvTimeoutError::Timeout)
        );
        // The read waiting for foreground work holds no read transaction.
        assert_eq!(
            checkpoint(),
            0,
            "a checkpoint is busy behind a waiting read"
        );
        drop(foreground);
        assert_eq!(
            finished.recv_timeout(Duration::from_secs(2)).unwrap(),
            (*b"b", 2)
        );
    });
}

#[test]
fn schema_infer_and_unread_use_the_real_daemon_socket() {
    let daemon = crate::test_daemon::start("private scalar");
    let provider = daemon.home.join(".claude/projects/-p/s1.jsonl");
    let mut row: serde_json::Value = serde_json::from_str(&polylogue_testkit::claude_user(
        "u2",
        "s1",
        "private second",
    ))
    .unwrap();
    row["unknown_nested"] = serde_json::json!({"unused":"private unseen"});
    use std::io::Write;
    std::fs::OpenOptions::new()
        .append(true)
        .open(&provider)
        .unwrap()
        .write_all(format!("{row}\n").as_bytes())
        .unwrap();
    // Explicit imports use content identity, independently of the watched path.
    let imported_input = daemon
        .daemon
        .archive
        .prepare_bytes(&std::fs::read(&provider).unwrap()[..])
        .unwrap()
        .hash()
        .to_string();
    let imported =
        crate::test_daemon::Call::new("import", serde_json::json!({"paths": [provider]}))
            .id("schema-extra-row")
            .answer(&daemon.daemon);
    crate::test_answers::ok(imported);
    daemon.wait_for(|status| status["store"]["messages"] == 2);
    std::fs::remove_file(provider).unwrap();
    let request = command_surface::RunnableRequest::new(
        "dev schema infer",
        serde_json::json!({"origin": "claude-code", "input": [imported_input]}),
        "schema-infer",
    );
    let socket = daemon.daemon.address().socket;
    let response = crate::client::call(&socket, &request).unwrap();
    let Some(data) = response.value().cloned() else {
        panic!("{response:?}");
    };
    let report: Inference = serde_json::from_value(data).unwrap();
    assert_eq!(report.origins["claude-code"].records, 2);
    assert_eq!(
        report.origins["claude-code"].selection[0].input,
        imported_input
    );
    assert_eq!(report.selection.selected_inputs, 1);
    assert!(
        !serde_json::to_string(&report)
            .unwrap()
            .contains("private scalar")
    );
    let unread = command_surface::RunnableRequest::new(
        "dev schema unread",
        serde_json::json!({"origin": "claude-code"}),
        "schema-unread",
    );
    let response = crate::client::call(&socket, &unread).unwrap();
    let Some(data) = response.value().cloned() else {
        panic!("{response:?}");
    };
    let fields = data["fields"].as_array().unwrap();
    assert!(
        fields
            .iter()
            .any(|s| s["path"] == "/unknown_nested/unused"
                && s["unused_count"].as_u64().unwrap() > 0)
    );
    assert!(!fields.iter().any(|s| s["path"] == "/type"));
    assert!(
        !serde_json::to_string(&data)
            .unwrap()
            .contains("private unseen")
    );
    assert!(!data["coverage"].as_array().unwrap().is_empty());
}
