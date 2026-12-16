use super::*;
use polylogue_testkit::ClaudeHome;

#[test]
fn unknown_import_refuses_and_a_dry_run_stores_nothing() {
    let w = ClaudeHome::new();
    let path = w.dir.path().join("unrelated.jsonl");
    std::fs::write(&path, b"{\"type\":\"arbitrary\"}\n").unwrap();
    let (mut e, _lock) = engine(&w, 64);
    let report = e.import(std::slice::from_ref(&path)).unwrap();
    assert_eq!(report.refused.len(), 1);
    assert!(!report.refused[0].structures_tried.is_empty());
    assert!(report.imported.is_empty());
    assert_eq!(w.count("SELECT COUNT(*) AS n FROM inputs.input"), 0);
    std::fs::write(
        &path,
        br#"[{"conversation_id":"example","current_node":null,"mapping":{}}]"#,
    )
    .unwrap();
    let report = e
        .import_with_options(
            std::slice::from_ref(&path),
            &ImportOptions {
                origin: None,
                dry_run: true,
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(report.members.len(), 1);
    assert_eq!(report.members[0].origin.as_deref(), Some("chatgpt"));
    assert_eq!(w.count("SELECT COUNT(*) AS n FROM inputs.input"), 0);
}

#[test]
fn reimport_changes_nothing_in_archive_rows() {
    let w = ClaudeHome::new();
    let path = w.dir.path().join("conversations.json");
    std::fs::write(
        &path,
        br#"[{"conversation_id":"example","current_node":null,"mapping":{}}]"#,
    )
    .unwrap();
    let (mut e, _lock) = engine(&w, 64);
    assert_eq!(
        e.import(std::slice::from_ref(&path))
            .unwrap()
            .imported
            .len(),
        1
    );
    let before = ["input", "revision", "extent", "observation"]
        .map(|table| w.count(&format!("SELECT COUNT(*) AS n FROM inputs.{table}")));
    let report = e.import(std::slice::from_ref(&path)).unwrap();
    assert_eq!(report.already_stored, std::slice::from_ref(&path));
    let after = ["input", "revision", "extent", "observation"]
        .map(|table| w.count(&format!("SELECT COUNT(*) AS n FROM inputs.{table}")));
    assert_eq!(before, after);
}

#[test]
fn conversations_recognized_by_shape_are_read_without_a_filename_extension() {
    for (origin, expected, bytes) in [
        (
            "chatgpt",
            "chatgpt:standalone",
            r#"{"conversation_id":"standalone","title":"A saved chat","current_node":null,"mapping":{}}"#,
        ),
        (
            "claude-ai",
            "claude-ai:standalone",
            r#"{"uuid":"standalone","name":"A saved chat","chat_messages":[]}"#,
        ),
    ] {
        let w = ClaudeHome::new();
        let path = w.dir.path().join("saved-chat");
        std::fs::write(&path, bytes).unwrap();
        let (mut e, _lock) = engine(&w, 64);
        let report = e.import(std::slice::from_ref(&path)).unwrap();
        assert!(report.work.errors.is_empty(), "{report:?}");
        assert_eq!(report.imported, [path]);
        assert_eq!(report.members[0].origin.as_deref(), Some(origin));
        assert_eq!(report.members[0].class, "parsed");
        assert_eq!(
            w.count(&format!(
                "SELECT count(*) AS n FROM session WHERE id = '{expected}'"
            )),
            1
        );
    }
}

#[test]
fn declared_export_signatures_reach_scanners_unshaped() {
    for (name, raw, origin, complete) in [
        (
            "conversations.json",
            "[{\"id\":\"synthetic\",\"mapping\":{},\"current_node\":null},",
            "chatgpt",
            false,
        ),
        (
            "OpenRouter Chat synthetic.json",
            "{\"version\":1,\"messages\":{}} false",
            "openrouter",
            false,
        ),
        (
            "traces.jsonl",
            "{\"resourceSpans\":[]}\n{\"resourceSpans\":[]}\n",
            "otel-genai",
            true,
        ),
    ] {
        let w = ClaudeHome::new();
        let path = w.dir.path().join(name);
        std::fs::write(&path, raw).unwrap();
        let (mut e, _lock) = engine(&w, 64);
        let report = e.import(std::slice::from_ref(&path)).unwrap();
        assert!(report.refused.is_empty(), "{report:?}");
        assert!(report.work.errors.is_empty(), "{report:?}");
        assert_eq!(report.imported, [path]);
        assert_eq!(report.members.len(), 1);
        assert_eq!(report.members[0].origin.as_deref(), Some(origin));
        assert_eq!(report.members[0].class, "parsed");
        assert_eq!(
            w.count("SELECT sum(length) AS n FROM inputs.extent"),
            raw.len() as i64
        );
        assert_eq!(
            w.count("SELECT parsed_length AS n FROM parse_state"),
            if complete { raw.len() as i64 } else { 0 }
        );
        if !complete {
            assert_eq!(w.count("SELECT sum(unreadable) AS n FROM parse_state"), 1);
            assert_eq!(
                w.count("SELECT count(*) AS n FROM parse_state WHERE parser_state IS NOT NULL"),
                0
            );
        }
    }
}

#[test]
fn export_names_lacking_a_signature_are_refused() {
    let w = ClaudeHome::new();
    let path = w.dir.path().join("conversations.json");
    std::fs::write(&path, br#"[{"arbitrary":true}]"#).unwrap();
    let (mut e, _lock) = engine(&w, 64);
    let report = e.import(std::slice::from_ref(&path)).unwrap();
    assert_eq!(report.refused.len(), 1, "{report:?}");
    assert!(report.imported.is_empty(), "{report:?}");
    assert_eq!(report.members[0].class, "refused");
    assert_eq!(w.count("SELECT count(*) AS n FROM inputs.input"), 0);
}

#[test]
fn a_refusal_names_the_origin_the_operator_asked_for() {
    let w = ClaudeHome::new();
    let path = w.dir.path().join("unrelated.jsonl");
    std::fs::write(&path, b"{\"type\":\"arbitrary\"}\n").unwrap();
    let (mut e, _lock) = engine(&w, 64);
    let report = e
        .import_with_options(
            std::slice::from_ref(&path),
            &ImportOptions {
                origin: Some("no-such-origin".into()),
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(report.refused.len(), 1);
    assert!(report.refused[0].reason.contains("no-such-origin"));
    assert_eq!(w.count("SELECT COUNT(*) AS n FROM inputs.input"), 0);
}

#[test]
fn a_directory_import_skips_links_that_lead_to_no_file() {
    let w = ClaudeHome::new();
    let dir = w.dir.path().join("export");
    std::fs::create_dir_all(dir.join("sub")).unwrap();
    std::fs::write(dir.join("real.txt"), b"x").unwrap();
    // The link's target is outside the walked directory and holds a file.
    let elsewhere = w.dir.path().join("elsewhere");
    std::fs::create_dir_all(&elsewhere).unwrap();
    std::fs::write(elsewhere.join("inside.txt"), b"y").unwrap();
    std::os::unix::fs::symlink(&elsewhere, dir.join("to-directory")).unwrap();
    std::os::unix::fs::symlink(dir.join("missing"), dir.join("broken")).unwrap();
    let mut found = Vec::new();
    files_under(&dir, &mut found).unwrap();
    assert_eq!(found, [dir.join("real.txt")]);
}

#[test]
#[allow(unsafe_code)]
fn import_refuses_unwritten_pipes_and_keeps_regular_links() {
    use std::os::unix::ffi::OsStrExt as _;
    use std::os::unix::fs::symlink;

    let fixture = ClaudeHome::new();
    let dir = fixture.dir.path().join("export");
    std::fs::create_dir(&dir).unwrap();
    let fifo = dir.join("unwritten");
    let name = std::ffi::CString::new(fifo.as_os_str().as_bytes()).unwrap();
    assert_eq!(unsafe { libc::mkfifo(name.as_ptr(), 0o600) }, 0);
    let linked_fifo = dir.join("linked-pipe");
    symlink(&fifo, &linked_fifo).unwrap();
    let source = fixture.dir.path().join("source.json");
    std::fs::write(
        &source,
        br#"[{"conversation_id":"example","current_node":null,"mapping":{}}]"#,
    )
    .unwrap();
    let linked_file = dir.join("conversations.json");
    symlink(&source, &linked_file).unwrap();

    let (done, result) = std::sync::mpsc::channel();
    let worker = std::thread::spawn(move || {
        let (mut engine, _lock) = engine(&fixture, 64);
        let direct = engine.import(std::slice::from_ref(&fifo)).unwrap();
        assert_eq!(direct.refused.len(), 1);
        assert_eq!(direct.refused[0].path, fifo);
        assert!(direct.imported.is_empty());
        assert_eq!(fixture.count("SELECT COUNT(*) AS n FROM inputs.input"), 0);
        let directory = engine.import(&[dir]).unwrap();
        assert_eq!(
            directory.imported.as_slice(),
            std::slice::from_ref(&linked_file)
        );
        assert_eq!(directory.refused.len(), 2);
        assert_eq!(directory.refused[0].path, linked_fifo);
        assert_eq!(directory.refused[1].path, fifo);
        // Losing the source path after a successful commit does not
        // withdraw the archive's existing input.
        std::fs::remove_file(&linked_file).unwrap();
        symlink(&fifo, &linked_file).unwrap();
        let retry = engine.import(&[linked_file]).unwrap();
        assert!(retry.imported.is_empty());
        assert_eq!(retry.refused.len(), 1);
        assert_eq!(fixture.count("SELECT COUNT(*) AS n FROM inputs.input"), 1);
        for refusal in direct
            .refused
            .into_iter()
            .chain(directory.refused)
            .chain(retry.refused)
        {
            assert_eq!(refusal.code, polylogue_model::Code::Refused);
            assert_eq!(refusal.reason, "import source is not a regular file");
        }
        done.send(()).unwrap();
    });
    match result.recv_timeout(std::time::Duration::from_secs(30)) {
        Ok(()) => worker.join().unwrap(),
        Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => worker.join().unwrap(),
        Err(std::sync::mpsc::RecvTimeoutError::Timeout) => panic!("an unwritten pipe held import"),
    }
}

#[test]
fn cancelled_import_does_not_admit_a_new_source() {
    use polylogue_store::cancellation::{Cancellation, under};

    let fixture = ClaudeHome::new();
    let path = fixture.dir.path().join("conversations.json");
    std::fs::write(
        &path,
        br#"[{"conversation_id":"example","current_node":null,"mapping":{}}]"#,
    )
    .unwrap();
    let (mut engine, _lock) = engine(&fixture, 64);
    let cancellation = Cancellation::default();
    cancellation.cancel();
    let outcome = under(&cancellation, || engine.import(&[path]));
    assert!(matches!(
        outcome,
        Err(EngineError::Store(
            polylogue_store::StoreError::ReadCancelled
        ))
    ));
    assert_eq!(fixture.count("SELECT COUNT(*) AS n FROM inputs.input"), 0);
}

#[test]
fn a_malformed_member_is_refused_with_its_attempts_and_syntax_position_beside_stored_neighbours() {
    let w = ClaudeHome::new();
    let dir = w.dir.path().join("staged");
    let session = dir.join(".pi/agent/sessions/2026/11/run.jsonl");
    std::fs::create_dir_all(session.parent().unwrap()).unwrap();
    std::fs::write(&session, br#"{"type":"session","version":3,"id":"run","timestamp":"2026-11-01T00:00:00Z","cwd":"/example"}"#).unwrap();
    let malformed = dir.join("broken.json");
    let text = br#"{"a": [1, 2,}"#;
    std::fs::write(&malformed, text).unwrap();
    let fake = dir.join("x.zip");
    std::fs::write(&fake, b"not a zip archive at all").unwrap();
    let (mut e, _lock) = engine(&w, 64);
    let report = e.import(std::slice::from_ref(&dir)).unwrap();
    assert_eq!(report.imported, [session]);
    let refusal = |path: &Path| {
        report
            .refused
            .iter()
            .find(|r| r.path == path)
            .unwrap_or_else(|| panic!("{} not refused: {report:?}", path.display()))
    };
    let broken = refusal(&malformed);
    let syntax = broken.syntax.as_ref().expect("a syntax position");
    assert_eq!(text[syntax.byte as usize], b'}', "{syntax:?}");
    assert_eq!(syntax.line, 1);
    // The structures named are those recognition tried on these bytes,
    // not the whole catalogue: no tool layout ends in `broken.json`.
    assert!(!broken.structures_tried.is_empty());
    assert!(
        !broken
            .structures_tried
            .iter()
            .any(|tried| tried.starts_with("live tool layout")),
        "{:?}",
        broken.structures_tried
    );
    assert!(refusal(&fake).syntax.is_none());
}
