use super::*;

fn now() -> jiff::Timestamp {
    jiff::Timestamp::from_second(1_790_000_000).unwrap()
}

fn git_in(repo: &Path, args: &[&str]) {
    let output = std::process::Command::new("git")
        .arg("-C")
        .arg(repo)
        .args([
            "-c",
            "user.name=Example",
            "-c",
            "user.email=example@example.invalid",
            "-c",
            "commit.gpgsign=false",
        ])
        .args(args)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

/// A commit in a session's worktree that contains files the session edited
/// writes one line naming exactly those files; a file the commit does not
/// contain stays, and a step with no commit writes nothing.
#[test]
fn commit_in_the_worktree_names_its_edited_files() {
    let dir = tempfile::tempdir().unwrap();
    let repo = dir.path().join("repo");
    std::fs::create_dir_all(repo.join("src")).unwrap();
    git_in(&repo, &["init", "--initial-branch=main"]);
    git_in(&repo, &["commit", "--allow-empty", "-m", "root"]);
    let a = repo.join("src/a.rs");
    let b = repo.join("src/b.rs");
    std::fs::write(&a, "a").unwrap();
    std::fs::write(&b, "b").unwrap();
    let edited = polylogue_store::LiveEditedFiles {
        session: "claude-code:edits".into(),
        cwd: repo.join("src").display().to_string(),
        // One absolute path, one relative to the working directory.
        files: vec![a.display().to_string(), "b.rs".into()],
    };
    let mut watcher = CommitWatcher::default();
    // First sight records HEAD; nothing has been committed since.
    assert!(
        watcher
            .read(std::slice::from_ref(&edited), now())
            .is_empty()
    );
    assert!(
        watcher
            .read(std::slice::from_ref(&edited), now())
            .is_empty()
    );
    git_in(&repo, &["add", "src/a.rs"]);
    git_in(&repo, &["commit", "-m", "a"]);
    let lines = watcher.read(std::slice::from_ref(&edited), now());
    assert_eq!(lines.len(), 1);
    assert_eq!(lines[0]["route"], "git");
    assert_eq!(lines[0]["event"], "Commit");
    assert_eq!(
        lines[0]["payload"]["files"],
        json!([a.display().to_string()])
    );
    assert!(
        watcher
            .read(std::slice::from_ref(&edited), now())
            .is_empty()
    );
    git_in(&repo, &["add", "src/b.rs"]);
    git_in(&repo, &["commit", "-m", "b"]);
    let lines = watcher.read(std::slice::from_ref(&edited), now());
    assert_eq!(lines[0]["payload"]["files"], json!(["b.rs"]));
    // Applying the line removes the named files from the edited files.
    let mut facts = polylogue_model::live::LiveFacts::default();
    facts.edited_files.insert("b.rs".into());
    facts.edited_files.insert("c.rs".into());
    polylogue_model::live::apply_live_event(&mut facts, "git_commit", 1, &lines[0]["payload"]);
    assert_eq!(facts.edited_files.into_iter().collect::<Vec<_>>(), ["c.rs"]);
}

#[test]
fn commit_lists_parse_into_commits_and_files() {
    // The raw-byte path in the first commit is skipped; its other paths stay.
    let output =
        b"\x01aaa 1790000000\0\nsrc/a.rs\0src/raw-\xff.rs\0src/b \"c\".rs\0\x01bbb 1790000060\0";
    assert_eq!(
        parse_commits(output),
        vec![
            (
                "aaa".to_owned(),
                1_790_000_000,
                vec!["src/a.rs".to_owned(), "src/b \"c\".rs".to_owned()]
            ),
            ("bbb".to_owned(), 1_790_000_060, vec![])
        ]
    );
}

/// A commit that also touches a filename that is not UTF-8 still names the
/// session's edited file, and a range Git cannot read yet is applied once
/// it can be, rather than skipped.
#[test]
fn raw_byte_paths_and_failed_reads_keep_the_commit_range() {
    use std::os::unix::ffi::OsStrExt;
    let dir = tempfile::tempdir().unwrap();
    let repo = dir.path().join("repo");
    std::fs::create_dir_all(&repo).unwrap();
    git_in(&repo, &["init", "--initial-branch=main"]);
    git_in(&repo, &["commit", "--allow-empty", "-m", "root"]);
    let a = repo.join("a.rs");
    let edited = polylogue_store::LiveEditedFiles {
        session: "claude-code:edits".into(),
        cwd: repo.display().to_string(),
        files: vec![a.display().to_string()],
    };
    let mut watcher = CommitWatcher::default();
    assert!(
        watcher
            .read(std::slice::from_ref(&edited), now())
            .is_empty()
    );

    std::fs::write(&a, "a").unwrap();
    std::fs::write(repo.join(std::ffi::OsStr::from_bytes(b"raw-\xff.rs")), "r").unwrap();
    git_in(&repo, &["add", "-A"]);
    git_in(&repo, &["commit", "-m", "a and a raw-byte name"]);
    let lines = watcher.read(std::slice::from_ref(&edited), now());
    assert_eq!(lines.len(), 1);
    assert_eq!(
        lines[0]["payload"]["files"],
        json!([a.display().to_string()])
    );

    // The new commit's object is briefly unreadable: HEAD still names it,
    // but listing the range fails.
    std::fs::write(&a, "b").unwrap();
    git_in(&repo, &["commit", "-am", "b"]);
    let head = String::from_utf8(
        std::process::Command::new("git")
            .arg("-C")
            .arg(&repo)
            .args(["rev-parse", "HEAD"])
            .output()
            .unwrap()
            .stdout,
    )
    .unwrap();
    let head = head.trim();
    let object = repo.join(".git/objects").join(&head[..2]).join(&head[2..]);
    let aside = dir.path().join("object");
    std::fs::rename(&object, &aside).unwrap();
    assert!(
        watcher
            .read(std::slice::from_ref(&edited), now())
            .is_empty()
    );
    std::fs::rename(&aside, &object).unwrap();
    let lines = watcher.read(std::slice::from_ref(&edited), now());
    assert_eq!(lines.len(), 1);
    assert_eq!(lines[0]["payload"]["commit"], head);
}
