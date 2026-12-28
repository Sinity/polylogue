use super::*;
use command_surface::{Answer, Outcome};

/// A pack another archive wrote brings its sessions and notes, twice is
/// once, and a damaged copy brings nothing.
#[test]
fn a_pack_carries_sessions_and_notes_to_another_archive() {
    let dir = tempfile::tempdir().unwrap();
    let first = crate::Fixture::under(&dir.path().join("first"));
    let second = crate::Fixture::under(&dir.path().join("second"));
    let project = dir.path().join("export/.claude/projects/-p");
    std::fs::create_dir_all(&project).unwrap();
    let transcript = project.join("moved.jsonl");
    std::fs::write(&transcript, line("u1", "moved", "the tide tables")).unwrap();
    let pack = dir.path().join("evidence.pack");
    let file = pack.to_str().unwrap();

    let daemon = start_daemon(&first);
    for args in [
        &["import", transcript.to_str().unwrap()][..],
        &["claude-code:moved", "note", "Ask the harbour office"],
        &["dev", "pack", file],
    ] {
        let out = cli(&first, args);
        assert_eq!(out.status.code(), Some(0), "{args:?}: {out:?}");
    }
    let again = cli(&first, &["dev", "pack", file]);
    assert_eq!(again.status.code(), Some(2), "{again:?}");
    drop(daemon);

    let _daemon: Daemon = start_daemon(&second);
    let damaged = dir.path().join("damaged.pack");
    let mut bytes = std::fs::read(&pack).unwrap();
    let middle = bytes.len() / 2;
    bytes[middle] ^= 1;
    std::fs::write(&damaged, bytes).unwrap();
    let out = cli(&second, &["import", damaged.to_str().unwrap()]);
    assert_eq!(out.status.code(), Some(2), "{out:?}");
    let import = |args: &[&str]| -> polylogue_engine::ImportReport {
        let out = cli(&second, &[&["--json", "import", file], args].concat());
        let answer: Answer<polylogue_engine::ImportReport> =
            serde_json::from_slice(&out.stdout).unwrap();
        match answer.outcome {
            Outcome::Ok(report) => report,
            Outcome::Degraded { value, .. } => value,
            other => panic!("{other:?}"),
        }
    };
    let checked = import(&["--dry-run"]);
    assert!(checked.imported.is_empty() && checked.packs[0].outcomes.is_empty());
    let report = import(&[]);
    assert_eq!(report.imported, std::slice::from_ref(&pack));
    assert_eq!(report.packs[0].records, checked.packs[0].records);
    assert_eq!(report.packs[0].records["entry"], 1);
    // The note command and the write it made.
    assert_eq!(report.packs[0].records["request"], 2);
    assert_eq!(
        report.packs[0].outcomes.keys().collect::<Vec<_>>(),
        ["accepted"]
    );
    wait_caught_up(&second);
    let out = cli(&second, &["claude-code:moved", "read"]);
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(text.contains("the tide tables"), "{text}");
    let out = cli(&second, &["annotations", "read"]);
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(text.contains("Ask the harbour office"), "{text}");
    let repeated = import(&[]);
    assert_eq!(repeated.already_stored, [pack]);
    assert_eq!(
        repeated.packs[0].outcomes.keys().collect::<Vec<_>>(),
        ["repeated"]
    );
}
