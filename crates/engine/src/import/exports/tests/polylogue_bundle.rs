use super::*;

fn authored_bundle() -> Vec<u8> {
    // Independent wire literals: the manifest's stated operator is unrelated
    // to the current program accepting this historical setting.
    let manifest = json!({"record":"manifest","data":{
        "format":"polylogue-bundle","version":3,"selection":{"kind":"query","query":"0".repeat(64)},"selector":"synthetic",
        "ran_at":"2026-01-01T00:00:00Z","read_position":{"index_instance":"synthetic","index":100,"inputs":100,"authored":100,"queries":0},
        "counts":{"sessions":1,"messages":0,"documents":0,"events":0,"links":0,"authored":1,"annotations":0,"text_fragments":0,"alternates":0,"alternate_parts":0,"blobs":0},
        "flags":{"format":"jsonl","with_blobs":false,"read":{"view":"transcript"}},"enabled_alternates":[],"author":"operator"}});
    let session = json!({"record":"session","data":{"ref":"session:claude-code:bundle-session","commit":1,"session":{"id":"claude-code:bundle-session","kind":"main","cwd":[]}}});
    let authored = json!({"record":"authored","data":{"ref":"request:setting-request","commit":2,"prepared":{
        "request":{"id":"setting-request","machine":"exported-machine","at":"2026-01-01T00:00:00Z","authorship":{"author":"operator","via":"cli"},"write":{"write":"set_setting","key":"browser.actions","value":"on","machine":null}},
        "outcome":{"id":"setting-request","repeat":false},
        "effect":{"annotations":[{"id":"setting-request","root":"setting-request","kind":"setting","key":"browser.actions","value":{"machine":null,"value":{"type":"boolean","value":true}},"author":"operator","via":"cli","machine":"exported-machine","created_at":"2026-01-01T00:00:00Z","valid_until":null,"links":[]}],"alternates":{"alternates":[],"alternate_parts":[]},"saved_rows":[],"deliveries":[],"chats":[],"import_jobs":[]}}}});
    [manifest, session, authored]
        .into_iter()
        .flat_map(|record| {
            let mut raw = serde_json::to_vec(&record).unwrap();
            raw.push(b'\n');
            raw
        })
        .collect()
}

#[test]
fn bundle_keeps_authorship_apart_from_import_observation() {
    let w = ClaudeHome::new();
    let path = w.dir.path().join("records.jsonl");
    fs::write(&path, authored_bundle()).unwrap();
    let (mut engine, _lock) = engine(&w, 64);
    let report = engine.import(std::slice::from_ref(&path)).unwrap();
    assert!(report.refused.is_empty(), "{report:?}");
    assert!(report.work.errors.is_empty(), "{report:?}");
    assert_eq!(report.packages[0].sessions, 1);
    assert_eq!(report.work.authored.applied, 1);
    assert_eq!(w.count("SELECT count(*) AS n FROM authored.request"), 1);
    assert_eq!(w.count("SELECT count(*) AS n FROM authored.annotation WHERE id='setting-request' AND kind='setting' AND key='browser.actions' AND json_extract(value,'$.value.value')=1 AND author='operator' AND via='cli' AND machine='exported-machine' AND created_at=1767225600000"),1);
    assert_eq!(import_actors(&engine), ["script:polylogue-import"]);
    let again = engine.import(std::slice::from_ref(&path)).unwrap();
    assert!(again.work.errors.is_empty(), "{again:?}");
    assert_eq!(
        (again.work.authored.applied, again.work.authored.present),
        (0, 1)
    );
    assert_eq!(w.count("SELECT count(*) AS n FROM authored.request"), 1);
}

/// Imports `bytes` as a fresh input and checks that exactly that file is
/// refused and nothing is written.
fn assert_refused_before_writes(bytes: Vec<u8>) -> String {
    let w = ClaudeHome::new();
    let path = w.dir.path().join("input.jsonl");
    fs::write(&path, bytes).unwrap();
    let (mut engine, _lock) = engine(&w, 64);
    let report = engine.import(std::slice::from_ref(&path)).unwrap();
    assert_eq!(report.refused.len(), 1, "{report:?}");
    assert_eq!(report.refused[0].path, path);
    assert_eq!(w.count("SELECT count(*) AS n FROM inputs.input"), 0);
    assert_eq!(w.count("SELECT count(*) AS n FROM authored.request"), 0);
    report.refused[0].reason.clone()
}

#[test]
fn malformed_bundle_suffix_is_refused_before_writes() {
    assert_refused_before_writes(
        [
            authored_bundle(),
            b"{\"record\":\"session\",\"data\":false}\n".to_vec(),
        ]
        .concat(),
    );
}

#[test]
fn forged_fixed_bundle_proof_is_refused_before_writes() {
    let original = authored_bundle();
    let boundary = original.iter().position(|byte| *byte == b'\n').unwrap();
    let mut manifest: serde_json::Value = serde_json::from_slice(&original[..boundary]).unwrap();
    manifest["data"]["selection"] = json!({
        "kind":"fixed", "identity":"0".repeat(64),
        "references":["session:claude-code:bundle-session"]
    });
    let mut forged = serde_json::to_vec(&manifest).unwrap();
    forged.extend_from_slice(&original[boundary..]);
    let reason = assert_refused_before_writes(forged);
    assert!(
        reason.contains("fixed read identity does not match its ordered references"),
        "{reason}"
    );
}

#[cfg(feature = "faults")]
#[test]
#[ignore = "child process of interrupt_authored_import"]
fn authored_crash_child() {
    let Some(base) = std::env::var_os("POLYLOGUE_BUNDLE_CRASH_BASE") else {
        return;
    };
    let base = std::path::PathBuf::from(base);
    let point = std::env::var("POLYLOGUE_BUNDLE_CRASH_POINT").unwrap();
    let (archive, _lock) = Archive::open_or_create(&base.join("archive")).unwrap();
    let config = Config {
        clock: polylogue_model::WallClock::fixed("2026-01-01T00:00:00Z".parse().unwrap()),
        roots: crate::Roots::new(base.join("home")),
        workers: 1,
        reader_memory_bytes: 8 << 20,
        bytes_in_flight: 1 << 20,
        machine: "test-machine".into(),
        host: "test".into(),
        chunk: 64,
        // An import here answers once what it started is parsed, however
        // slow the machine: these tests assert parse outcomes, not the
        // reply deadline (`passes::import_reply` tests that).
        live_every: std::time::Duration::from_secs(3600),
        capture_stall_after: crate::STALLED_AFTER,
        replace_above: 1 << 30,
        captures: true,
    };
    let mut engine = Engine::new(config, archive).unwrap();
    engine.run_until_idle().unwrap();
    polylogue_store::fault::arm(
        &point,
        "",
        polylogue_store::fault::Action::StopProcess,
        0,
        1,
    );
    let report = engine.import(&[base.join("records.jsonl")]).unwrap();
    assert!(report.refused.is_empty(), "{report:?}");
    assert!(report.work.errors.is_empty(), "{report:?}");
    panic!("the configured crash point was not reached");
}

#[cfg(feature = "faults")]
#[allow(unsafe_code)]
fn interrupt_authored_import(w: &ClaudeHome, point: &str) {
    let mut child = polylogue_sandbox::die_with_parent(
        std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "import::exports::tests::polylogue_bundle::authored_crash_child",
                "--ignored",
                "--nocapture",
            ])
            .env("POLYLOGUE_BUNDLE_CRASH_BASE", w.dir.path())
            .env("POLYLOGUE_BUNDLE_CRASH_POINT", point),
    )
    .spawn()
    .unwrap();
    let mut status = 0;
    assert_eq!(
        unsafe { libc::waitpid(child.id() as libc::pid_t, &mut status, libc::WUNTRACED) },
        child.id() as libc::pid_t
    );
    assert!(
        libc::WIFSTOPPED(status),
        "child exited before {point}: {status}"
    );
    child.kill().unwrap();
    assert!(!child.wait().unwrap().success());
}

#[cfg(feature = "faults")]
#[test]
fn importing_again_finishes_an_interrupted_import() {
    for (point, restored) in [
        ("import.before_authored_restore", 0),
        ("import.after_authored_restore", 1),
    ] {
        let w = ClaudeHome::new();
        let path = w.dir.path().join("records.jsonl");
        fs::write(&path, authored_bundle()).unwrap();
        interrupt_authored_import(&w, point);
        let (mut engine, _lock) = engine(&w, 64);
        let pass = engine.run_until_idle().unwrap();
        assert!(pass.errors.is_empty(), "{pass:?}");
        let requests = || w.count("SELECT count(*) AS n FROM authored.request");
        assert_eq!(requests(), restored, "{point}: a start restores nothing");
        let report = engine.import(&[path]).unwrap();
        assert!(report.refused.is_empty(), "{report:?}");
        assert!(report.work.errors.is_empty(), "{report:?}");
        assert_eq!(report.work.authored.applied, 1 - restored as u64);
        assert_eq!(requests(), 1);
        assert_eq!(
            w.count(
                "SELECT count(*) AS n FROM authored.annotation WHERE id='setting-request' AND kind='setting' AND author='operator' AND via='cli' AND machine='exported-machine' AND json_extract(value,'$.value.value')=1"
            ),
            1
        );
        assert_eq!(import_actors(&engine), ["script:polylogue-import"]);
    }
}

#[cfg(feature = "faults")]
#[test]
fn explicit_receiver_after_interruption_does_not_rewrite_historical_authorship() {
    let w = ClaudeHome::new();
    let path = w.dir.path().join("records.jsonl");
    fs::write(&path, authored_bundle()).unwrap();
    interrupt_authored_import(&w, "import.after_authored_restore");
    let (mut engine, _lock) = engine(&w, 64);
    let report = engine
        .import_with_options(
            &[path],
            &ImportOptions {
                authorship: Some(polylogue_model::authorship::Authorship {
                    author: polylogue_model::Author::Script("receiver-b".into()),
                    via: polylogue_model::authorship::Channel::Import,
                }),
                ..Default::default()
            },
        )
        .unwrap();
    assert!(report.refused.is_empty(), "{report:?}");
    assert!(report.work.errors.is_empty(), "{report:?}");
    assert_eq!(report.work.authored.present, 1);
    assert_eq!(w.count("SELECT count(*) AS n FROM authored.request"), 1);
    assert_eq!(w.count("SELECT count(*) AS n FROM authored.annotation WHERE id='setting-request' AND kind='setting' AND author='operator' AND via='cli' AND machine='exported-machine' AND json_extract(value,'$.value.value')=1"), 1);
    assert_eq!(
        import_actors(&engine),
        ["script:polylogue-import", "script:receiver-b"]
    );
    assert!(engine.run_until_idle().unwrap().errors.is_empty());
    assert_eq!(w.count("SELECT count(*) AS n FROM authored.request"), 1);
    assert_eq!(
        w.count("SELECT count(*) AS n FROM authored.annotation WHERE kind='setting'"),
        1
    );
}

fn import_actors(engine: &Engine) -> Vec<String> {
    engine.reads.reader().unwrap().query(
        "SELECT DISTINCT json_extract(details_json,'$.import.authorship.author') AS actor FROM inputs.observation WHERE kind='imported' ORDER BY actor", &[]
    ).unwrap().into_iter().map(|row| row["actor"].as_str().unwrap().to_owned()).collect()
}

#[test]
fn import_collision_reported_and_rest_restored() {
    let w = ClaudeHome::new();
    let path = w.dir.path().join("first.jsonl");
    let original = String::from_utf8(authored_bundle()).unwrap();
    fs::write(&path, &original).unwrap();
    let (mut engine, _lock) = engine(&w, 64);
    assert_eq!(engine.import(&[path]).unwrap().work.authored.applied, 1);
    let mut lines = original.lines();
    let mut manifest: serde_json::Value = serde_json::from_str(lines.next().unwrap()).unwrap();
    manifest["data"]["counts"]["authored"] = json!(2);
    let session = lines.next().unwrap();
    let setting = lines.next().unwrap();
    let conflicting = setting.replace("exported-machine", "other-machine");
    let later = setting
        .replace("setting-request", "independent-setting")
        .replace("\"commit\":2", "\"commit\":3");
    let path = w.dir.path().join("second.jsonl");
    fs::write(
        &path,
        format!("{manifest}\n{session}\n{conflicting}\n{later}\n"),
    )
    .unwrap();
    let report = engine.import(&[path]).unwrap();
    assert_eq!(report.work.errors.len(), 1, "{report:?}");
    let failure = &report.work.errors[0];
    assert_eq!(failure.code, polylogue_model::Code::Conflict);
    assert_eq!(failure.subject, "setting-request");
    assert_eq!(report.work.authored.applied, 1);
    assert_eq!(w.count("SELECT count(*) AS n FROM authored.request"), 2);
    assert_eq!(w.count("SELECT count(*) AS n FROM authored.annotation WHERE id='setting-request' AND machine='exported-machine'"),1);
}

#[test]
fn stored_unsupported_bundle_is_refused_until_reader_changes() {
    let w = ClaudeHome::new();
    let raw = [
        json!({
            "record": "manifest",
            "data": {
                "format": "polylogue-bundle",
                "version": 2,
                "query": {"limit": 10},
                "ran_at": "2026-01-01T00:00:00Z"
            }
        }),
        json!({
            "record": "annotation",
            "data": {"id": "legacy-note"}
        }),
    ]
    .into_iter()
    .flat_map(|record| {
        let mut line = serde_json::to_vec(&record).unwrap();
        line.push(b'\n');
        line
    })
    .collect::<Vec<u8>>();
    let path = w.dir.path().join("legacy-bundle.jsonl");
    fs::write(&path, &raw).unwrap();
    let (mut engine, _lock) = engine(&w, 64);
    let captured = engine
        .archive
        .prepare_bytes(&mut fs::File::open(&path).unwrap())
        .unwrap();
    let origin = polylogue_sources::origin::by_name("polylogue-bundle").unwrap();
    let due = engine
        .import_pending(&path, origin, captured, &mut ImportReport::default())
        .unwrap()
        .unwrap();
    let input_id = due.input.id.clone();
    fs::remove_file(&path).unwrap();

    let first = engine.run_until_idle().unwrap();
    assert!(first.errors.is_empty(), "{first:?}");
    assert!(!first.more_work, "{first:?}");
    let details: Vec<String> = engine
        .reads
        .reader()
        .unwrap()
        .query(
            "SELECT failure_detail FROM parse_state WHERE failure_kind='refused' AND state='failed'",
            &[],
        )
        .unwrap()
        .into_iter()
        .map(|row| row["failure_detail"].as_str().unwrap().to_owned())
        .collect();
    assert_eq!(details.len(), 1, "{details:?}");
    assert!(details[0].contains("query"), "{}", details[0]);

    let (progress, stored) = {
        let reader = engine.reads.reader().unwrap();
        let progress = reader.latest_chain(&input_id).unwrap().unwrap();
        let stored = reader
            .stored_chain(&input_id, progress.chain, progress.stored)
            .unwrap();
        (progress, stored)
    };
    assert_eq!(progress.stored, raw.len() as u64);
    let mut kept = Vec::new();
    std::io::Read::read_to_end(&mut stored.reader(Arc::clone(&engine.blobs)), &mut kept).unwrap();
    assert_eq!(kept, raw);

    let idle = engine.run_until_idle().unwrap();
    assert!(idle.errors.is_empty(), "{idle:?}");
    assert!(!idle.more_work, "{idle:?}");
    assert_eq!(idle.bytes_read, 0);

    assert_eq!(
        polylogue_store::fixture::older_parse(&engine.archive, "polylogue-bundle")
            .unwrap()
            .0,
        1
    );
    let again = engine.run_until_idle().unwrap();
    assert!(again.errors.is_empty(), "{again:?}");
    assert!(!again.more_work, "{again:?}");
    assert_eq!(again.bytes_stored, 0);
    assert_eq!(
        w.count(
            "SELECT count(*) AS n FROM parse_state WHERE failure_kind='refused' AND state='failed' AND failure_detail LIKE '%query%'"
        ),
        1
    );
}
