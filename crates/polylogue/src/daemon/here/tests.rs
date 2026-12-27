use super::*;

#[test]
fn here_matches_main_and_linked_worktree_paths() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().canonicalize().unwrap();
    let main = root.join("main");
    let branch = root.join("branch");
    let common = main.join(".git");
    let gitdir = common.join("worktrees/branch");
    std::fs::create_dir_all(&gitdir).unwrap();
    std::fs::create_dir_all(branch.join("src")).unwrap();
    std::fs::write(
        branch.join(".git"),
        format!("gitdir: {}\n", gitdir.display()),
    )
    .unwrap();
    std::fs::write(gitdir.join("commondir"), "../..\n").unwrap();
    std::fs::write(
        gitdir.join("gitdir"),
        format!("{}\n", branch.join(".git").display()),
    )
    .unwrap();
    let expected = BTreeSet::from([
        main.to_str().unwrap().to_string(),
        branch.to_str().unwrap().to_string(),
    ]);
    assert_eq!(
        paths(&main).unwrap().into_iter().collect::<BTreeSet<_>>(),
        expected
    );
    assert_eq!(
        paths(&branch.join("src"))
            .unwrap()
            .into_iter()
            .collect::<BTreeSet<_>>(),
        expected
    );
    let alias = root.join("branch-alias");
    std::os::unix::fs::symlink(&branch, &alias).unwrap();
    let mut with_alias = expected;
    with_alias.insert(text(&alias).unwrap());
    assert_eq!(
        paths(&alias.join("src"))
            .unwrap()
            .into_iter()
            .collect::<BTreeSet<_>>(),
        with_alias
    );
    let plain = root.join("plain");
    std::fs::create_dir(&plain).unwrap();
    assert_eq!(paths(&plain).unwrap(), vec![plain.to_str().unwrap()]);
}

#[test]
fn here_names_the_repositories_recorded_at_the_worktree_paths() {
    let temp = tempfile::tempdir().unwrap();
    let main = temp.path().canonicalize().unwrap().join("main");
    std::fs::create_dir_all(main.join(".git")).unwrap();
    let mut archive = polylogue_store::fixture::writer::WriterArchive::new();
    archive
        .directories
        .push(polylogue_store::fixture::writer::checkout(
            main.to_str().unwrap(),
            None,
            &[&"b".repeat(40), &"a".repeat(40)],
        ));
    archive.write("reader", vec![]);
    let pool = polylogue_store::ReadPool::open(&archive.archive).unwrap();
    let reader = pool.reader().unwrap();
    let scoped = scope(&main, &reader).unwrap();
    assert_eq!(scoped.paths, vec![main.to_str().unwrap()]);
    assert_eq!(
        scoped.repositories,
        vec![format!("root:{}", "a".repeat(40))]
    );
}

#[test]
fn here_refuses_a_relative_working_directory() {
    let error = paths(Path::new("relative")).unwrap_err();
    assert_eq!(error.error.code.as_deref(), Some("bad_request"));
}

#[test]
fn here_refuses_a_git_file_that_is_not_a_directory_pointer() {
    let temp = tempfile::tempdir().unwrap();
    std::fs::write(temp.path().join(".git"), "worktree: x\n").unwrap();
    let error = paths(temp.path()).unwrap_err();
    assert_eq!(error.error.code.as_deref(), Some("bad_value"));
}

#[test]
fn inaccessible_scope_does_not_fall_back_to_an_alias() {
    let temp = tempfile::tempdir().unwrap();
    let looping = temp.path().join("loop");
    std::os::unix::fs::symlink(&looping, &looping).unwrap();
    assert!(paths(&looping).is_err());
}
