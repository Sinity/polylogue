use super::*;
use std::collections::BTreeSet;
use std::io::Read;

fn hook(ordinal: usize) -> Vec<u8> {
    let mut bytes = serde_json::to_vec(&serde_json::json!({
        "at_ns": (1_792_400_000_123_456_789_u64 + ordinal as u64).to_string(),
        "event": "PreToolUse", "provider": "claude-code", "harness_pid": 4242,
        "session_id": "synthetic-hooks",
        "payload": {"session_id":"synthetic-hooks", "tool_name":"Bash",
                    "tool_input":{"command":format!("printf synthetic-{ordinal}")}}
    }))
    .unwrap();
    bytes.push(b'\n');
    bytes
}

fn tar(path: &Path, members: &[(String, Vec<u8>)]) {
    let mut archive = tar::Builder::new(std::fs::File::create(path).unwrap());
    for (name, bytes) in members {
        let mut header = tar::Header::new_gnu();
        header.set_size(bytes.len() as u64);
        header.set_mode(0o600);
        header.set_cksum();
        archive
            .append_data(&mut header, name, bytes.as_slice())
            .unwrap();
    }
    archive.finish().unwrap();
}

fn membership(home: &polylogue_testkit::ClaudeHome) -> Vec<(String, i64, Vec<u8>, String)> {
    let db = rusqlite::Connection::open(home.root.join("archive/inputs.db")).unwrap();
    db.prepare("SELECT lower(hex(container)),position,path_bytes,input FROM container_member WHERE kind='file' ORDER BY position,input")
        .unwrap().query_map([], |row| Ok((row.get(0)?,row.get(1)?,row.get(2)?,row.get(3)?)))
        .unwrap().collect::<rusqlite::Result<_>>().unwrap()
}

#[test]
fn hook_carrier_batches_keep_bytes_duplicate_paths_members_and_repeat() {
    let home = polylogue_testkit::ClaudeHome::new();
    let path = home.dir.path().join("hooks.tar");
    let mut members: Vec<_> = (0..259)
        .map(|i| (format!("polylogue/hooks/{i:04}.ndjson"), hook(i)))
        .collect();
    // The same input at distinct paths and distinct inputs at one path must
    // retain separate member provenance without concurrent chain readers.
    members[64].1 = members[63].1.clone();
    members[129].0 = members[128].0.clone();
    members[1].0 = "polylogue/hooks/two words-żółw.ndjson".into();
    tar(&path, &members);
    let original = std::fs::read(&path).unwrap();
    let parent = blake3::hash(&original).to_hex().to_string();
    let expected: Vec<_> = members
        .iter()
        .enumerate()
        .map(|(i, (name, bytes))| {
            (
                parent.clone(),
                i as i64,
                name.as_bytes().to_vec(),
                blake3::hash(bytes).to_hex().to_string(),
            )
        })
        .collect();
    let unique: BTreeSet<_> = members
        .iter()
        .map(|(_, bytes)| blake3::hash(bytes).to_hex().to_string())
        .collect();
    let (mut engine, _lock) = engine(&home, 64);
    let options = ImportOptions {
        origin: Some("hook-spool".into()),
        ..Default::default()
    };
    let first = engine
        .import_with_options(std::slice::from_ref(&path), &options)
        .unwrap();
    assert!(first.work.errors.is_empty(), "{:?}", first.work.errors);
    assert_eq!(membership(&home), expected);
    assert_eq!(
        home.count("SELECT count(*) AS n FROM event WHERE kind='hook_pre_tool_use'"),
        unique.len() as i64
    );
    // The tar is recorded, not stored; each member is stored.
    for bytes in members.iter().map(|(_, bytes)| bytes) {
        let id = blake3::hash(bytes).to_hex().to_string();
        let number = home.count(&format!(
            "SELECT min(number) AS n FROM inputs.chain WHERE input='{id}'"
        ));
        let chain = engine
            .reads
            .reader()
            .unwrap()
            .stored_chain(&id, number, bytes.len() as u64)
            .unwrap();
        let mut restored = Vec::new();
        chain
            .reader(Arc::clone(&engine.blobs))
            .read_to_end(&mut restored)
            .unwrap();
        assert_eq!(restored, *bytes);
    }
    let counter =
        home.count("SELECT CAST(value AS INTEGER) AS n FROM inputs.meta WHERE key='commit_number'");
    let repeat = engine
        .import_with_options(std::slice::from_ref(&path), &options)
        .unwrap();
    assert!(repeat.work.errors.is_empty(), "{:?}", repeat.work.errors);
    assert_eq!(membership(&home), expected);
    assert_eq!(
        home.count("SELECT count(*) AS n FROM event WHERE kind='hook_pre_tool_use'"),
        unique.len() as i64
    );
    assert_eq!(
        home.count("SELECT CAST(value AS INTEGER) AS n FROM inputs.meta WHERE key='commit_number'"),
        counter
    );
}

#[test]
fn individually_named_hook_files_share_a_commit_and_keep_their_paths() {
    let home = polylogue_testkit::ClaudeHome::new();
    let mut paths = Vec::new();
    let mut hashes = Vec::new();
    for ordinal in 0..128 {
        let path = home.dir.path().join(format!("{ordinal:032x}.ndjson"));
        let bytes = format!(
            r#"{{"event_id":"{ordinal:032x}","event":"PreToolUse","provider":"claude-code","session_id":"synthetic-hooks","at_ns":"{}"}}"#,
            1_789_815_097_000_000_000_u64 + ordinal
        );
        std::fs::write(&path, &bytes).unwrap();
        paths.push(path);
        hashes.push(polylogue_model::BlobHash::of(bytes.as_bytes()));
    }
    let missing = home.dir.path().join("missing.ndjson");
    paths.insert(17, missing.clone());
    let (mut engine, _lock) = engine(&home, 64);
    let options = ImportOptions {
        origin: Some("hook-spool".into()),
        ..Default::default()
    };
    let first = engine.import_with_options(&paths, &options).unwrap();
    let expected_paths: Vec<_> = paths
        .iter()
        .filter(|path| **path != missing)
        .cloned()
        .collect();
    assert_eq!(first.imported, expected_paths);
    assert_eq!(first.refused.len(), 1);
    assert_eq!(first.refused[0].path, missing);
    assert!(first.work.errors.is_empty(), "{:?}", first.work.errors);
    assert_eq!(first.work.segment_syncs, 1);
    assert_eq!(first.packages.len(), expected_paths.len());
    for ((package, path), hash) in first.packages.iter().zip(&expected_paths).zip(&hashes) {
        assert_eq!(package.path, *path);
        assert_eq!(package.original, Some(*hash));
    }
    let repeat = engine.import_with_options(&paths, &options).unwrap();
    assert_eq!(repeat.already_stored, expected_paths);
    assert_eq!(repeat.work.segment_syncs, 0);
    assert_eq!(
        home.count("SELECT count(*) AS n FROM event WHERE kind='hook_pre_tool_use'"),
        128
    );
}

fn spool_tree(root: &Path) {
    let write = |path: &str, text: &str| {
        let path = root.join(path);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap();
    };
    write(
        "hooks/codex/2026-09-19.ndjson",
        "{\"event_id\":\"0002\",\"event\":\"SessionStart\",\"provider\":\"codex\",\"at_ns\":\"1789815097000000000\",\"payload\":{\"session_id\":\"t1\",\"hook_event_name\":\"SessionStart\"}}\n",
    );
    write(
        "hooks/claude-code/2026-08-14.ndjson",
        "{\"event_id\":\"0003\",\"event\":\"Stop\",\"provider\":\"claude-code\",\"session_id\":\"s1\",\"at_ns\":\"1786665600000000000\"}\n",
    );
    write(
        "browser-capture/gemini/files.json",
        &serde_json::json!({"polylogue_capture_kind":"browser_llm_session", "schema_version":1,
            "provenance":{"captured_at":"2026-08-01T00:00:00Z"},
            "session":{"provider":"gemini", "provider_session_id":"files",
                "turns":[{"provider_turn_id":"m1", "role":"user", "text":"a captured turn"}]}})
        .to_string(),
    );
}

/// Canonical hook spool files and a `browser_llm_session` v1 capture
/// import when named with `--origin`.
#[test]
fn hook_spool_and_browser_captures_import_when_named() {
    let options = |format: &str| ImportOptions {
        origin: Some(format.into()),
        ..Default::default()
    };
    let w = polylogue_testkit::ClaudeHome::new();
    let old = w.dir.path().join("old");
    spool_tree(&old);
    let (mut engine, _lock) = engine(&w, 64);
    // Unnamed, a spool is no declared export structure: nothing is stored.
    let unnamed = engine.import(&[old.join("hooks")]).unwrap();
    assert!(unnamed.imported.is_empty(), "{unnamed:?}");
    assert_eq!(unnamed.refused.len(), 2);

    let hooks = engine
        .import_with_options(&[old.join("hooks")], &options("hook-spool"))
        .unwrap();
    assert_eq!(hooks.imported.len(), 2, "{hooks:?}");
    assert!(hooks.refused.is_empty(), "{hooks:?}");
    assert!(hooks.work.errors.is_empty(), "{:?}", hooks.work.errors);
    let captures = engine
        .import_with_options(&[old.join("browser-capture")], &options("browser-capture"))
        .unwrap();
    assert_eq!(captures.imported.len(), 1, "{captures:?}");
    assert_eq!(
        w.count("SELECT COUNT(*) AS n FROM inputs.input WHERE origin = 'hook-spool'"),
        2
    );
    assert_eq!(
        w.count("SELECT COUNT(*) AS n FROM inputs.input WHERE origin = 'browser-capture'"),
        1
    );
    assert_eq!(
        w.count("SELECT COUNT(*) AS n FROM session WHERE id = 'gemini-app:files'"),
        1
    );

    // Importing the same trees again stores nothing new.
    let again = engine
        .import_with_options(&[old.join("hooks")], &options("hook-spool"))
        .unwrap();
    assert!(again.work.errors.is_empty(), "{:?}", again.work.errors);
    assert!(again.imported.is_empty(), "{again:?}");
    assert_eq!(again.already_stored.len(), 2, "{again:?}");
}

#[test]
fn copied_hook_spool_reads_legacy_and_current_records_without_a_carrier_directory() {
    let home = polylogue_testkit::ClaudeHome::new();
    let path = home.dir.path().join("copied.ndjson");
    let records = concat!(
        r#"{"event_id":"a","provider":"claude-code","session_id":"red","event_type":"PreToolUse","timestamp":"2026-02-01T00:00:00.123Z","observed_at_ms":9}"#,
        "\n",
        r#"{"event_id":"b","provider":"claude-code","event_type":"Stop","payload":{"session_id":"red"},"observed_at_ms":1769904001000}"#,
        "\n",
        r#"{"event_id":"c","provider":"claude-code","session_id":"red","event":"SessionEnd","event_type":"Stop","at_ns":"1769904002000000000","observed_at_ms":9}"#,
        "\n"
    );
    std::fs::write(&path, records).unwrap();
    let events = "SELECT count(*) AS n FROM event e JOIN session s ON s.pk=e.session_pk
                  WHERE s.id='claude-code:red' AND (e.kind, e.at) IN
                  (('hook_pre_tool_use',1769904000123), ('hook_stop',1769904001000),
                   ('hook_session_end',1769904002000))";
    {
        let (mut e, _lock) = engine(&home, 64);
        let paths = std::slice::from_ref(&path);
        let unnamed = e.import(paths).unwrap();
        assert_eq!(unnamed.refused.len(), 1);
        let mut options = ImportOptions {
            origin: Some("hook-spool".into()),
            dry_run: true,
            ..Default::default()
        };
        let plan = e.import_with_options(paths, &options).unwrap();
        assert_eq!(plan.imported, paths);
        assert_eq!(home.count("SELECT count(*) AS n FROM inputs.input"), 0);
        options.dry_run = false;
        let stored = e.import_with_options(paths, &options).unwrap();
        assert_eq!(stored.imported, plan.imported);
        assert!(stored.record_outcomes.is_empty(), "{stored:?}");
        assert_eq!(home.count(events), 3);
        assert_eq!(
            e.import_with_options(paths, &options)
                .unwrap()
                .already_stored,
            paths
        );
    }
    // A previous parser counted the first two lines as unreadable. Reopen
    // must read that chain again from its archive, even after the copy goes.
    std::fs::remove_file(path).unwrap();
    let origin = polylogue_sources::origin::by_name("hook-spool").unwrap();
    let (version, _) = origin.narrow_predecessors().last().unwrap();
    rusqlite::Connection::open(home.index_db())
        .unwrap()
        .execute(
            "UPDATE parse_state SET parser_version=?1, unreadable=2, used=1",
            [version],
        )
        .unwrap();
    let (mut e, _lock) = engine(&home, 64);
    let pass = e.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{pass:?}");
    assert_eq!(
        home.count("SELECT sum(unreadable) AS n FROM parse_state"),
        0
    );
    assert_eq!(home.count(events), 3);
}
