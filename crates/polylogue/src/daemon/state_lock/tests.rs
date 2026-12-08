use super::*;

#[test]
fn a_second_archive_is_refused_the_held_state_directory_by_name() {
    let root = tempfile::tempdir().unwrap();
    let state = root.path().join("state/polylogue");
    let live = root.path().join("live/polylogue");
    let scratch = root.path().join("scratch");
    let held = take(&state, &live).unwrap();

    let refused = take(&state, &scratch).unwrap_err();
    let in_use = refused
        .get_ref()
        .and_then(|inner| inner.downcast_ref::<StateInUse>())
        .expect("refused as a state directory in use");
    assert_eq!(in_use.state, state);
    assert_eq!(in_use.holder.as_deref(), Some(live.as_path()));
    assert_eq!(
        refused.to_string(),
        format!(
            "{}: the daemon of {} reads its sources from this state directory; start this daemon with --state-home set to a directory of its own, or with --no-sources",
            state.display(),
            live.display()
        )
    );

    drop(held);
    take(&state, &scratch).expect("free once the holder stops");
}

#[test]
fn a_second_daemon_of_the_held_archive_is_refused_as_the_archive_lock_refuses_it() {
    let root = tempfile::tempdir().unwrap();
    let state = root.path().join("state/polylogue");
    let archive = root.path().join("archive");
    let _held = take(&state, &archive).unwrap();

    let refused = take(&state, &archive).unwrap_err();
    match refused
        .get_ref()
        .and_then(|inner| inner.downcast_ref::<polylogue_store::StoreError>())
    {
        Some(polylogue_store::StoreError::Locked { path, holder }) => {
            assert_eq!(path, &archive);
            assert_eq!(*holder, Some(std::process::id()));
        }
        other => panic!("expected the archive lock's refusal, got {other:?}"),
    }
}

#[test]
fn the_held_archive_under_another_spelling_is_refused_as_the_archive_lock_refuses_it() {
    let root = tempfile::tempdir().unwrap();
    let state = root.path().join("state/polylogue");
    let archive = root.path().join("archive");
    std::fs::create_dir(&archive).unwrap();
    let link = root.path().join("link");
    std::os::unix::fs::symlink(&archive, &link).unwrap();
    let _held = take(&state, &archive).unwrap();

    let refused = take(&state, &link).unwrap_err();
    assert!(
        matches!(
            refused
                .get_ref()
                .and_then(|inner| inner.downcast_ref::<polylogue_store::StoreError>()),
            Some(polylogue_store::StoreError::Locked { .. })
        ),
        "{refused}"
    );
}
