use super::*;

fn fresh() -> String {
    fingerprint(
        crate::commands::declarations().descriptions(),
        schemars::schema_for!(super::super::OutgoingRequest<'static>).to_value(),
        native_events(),
        accepted_options(),
    )
}

#[test]
fn without_a_cache_the_identity_is_computed() {
    assert_eq!(load(None), fresh());
}

#[test]
fn the_cache_is_written_private_and_read_back() {
    use std::os::unix::fs::PermissionsExt as _;
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("polylogue/protocol-key");
    assert_eq!(load(Some(&file)), fresh());
    assert_eq!(std::fs::read_to_string(&file).unwrap(), fresh());
    let mode = std::fs::metadata(file.parent().unwrap())
        .unwrap()
        .permissions()
        .mode();
    assert_eq!(mode & 0o777, 0o700);
    // What the file holds is what a later process uses.
    std::fs::write(&file, "0123456789abcdef").unwrap();
    assert_eq!(load(Some(&file)), "0123456789abcdef");
}

#[test]
fn a_damaged_cache_is_computed_again_and_replaced() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("polylogue/protocol-key");
    std::fs::create_dir_all(file.parent().unwrap()).unwrap();
    std::fs::write(&file, "not an identity").unwrap();
    assert_eq!(load(Some(&file)), fresh());
    assert_eq!(std::fs::read_to_string(&file).unwrap(), fresh());
}
