use super::*;

fn append(path: &Path, bytes: &[u8]) -> io::Result<bool> {
    super::append(path, bytes, "synthetic").map(|frame| frame.new)
}

fn frame(bytes: &[u8]) -> Vec<u8> {
    let mut frame = Header::of(bytes).encode();
    frame.extend(bytes);
    frame
}

#[test]
fn retries_complete_partial_headers_and_bodies_without_changing_accepted_prefix() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("capture.json");
    let a = br#"{"observed":"accepted-a"}"#;
    let b = br#"{"observed":"pending-b"}"#;
    append(&path, a).unwrap();
    let accepted = fs::read(&path).unwrap();
    // The layout is the documented one: magic line, 20-digit decimal length,
    // a space, a 64-digit hex digest, a newline, then the submitted bytes.
    assert_eq!(accepted.len(), 21 + 20 + 1 + 64 + 1 + 25);
    assert!(accepted.starts_with(b"POLYLOGUE-CAPTURES/1\n00000000000000000025 "));
    assert!(accepted.ends_with(&[b"\n".as_slice(), a.as_slice()].concat()));
    let pending = frame(b);
    let mut expected = accepted.clone();
    expected.extend(&pending);
    for cut in [
        1,
        20,
        21,
        HEADER_LEN - 1,
        HEADER_LEN,
        HEADER_LEN + 1,
        pending.len() - 1,
    ] {
        let mut interrupted = accepted.clone();
        interrupted.extend(&pending[..cut]);
        fs::write(&path, &interrupted).unwrap();
        assert!(append(&path, b).unwrap(), "cut {cut}");
        let completed = fs::read(&path).unwrap();
        assert!(completed.starts_with(&interrupted), "cut {cut}");
        assert_eq!(completed, expected, "cut {cut}");
        assert!(!append(&path, b).unwrap());
        assert_eq!(fs::read(&path).unwrap(), expected);
    }
}

#[test]
fn initial_magic_prefix_can_complete_without_discarding_any_bytes() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("capture.json");
    let a = br#"{"observed":"a"}"#;
    let mut expected = MAGIC.to_vec();
    expected.extend(frame(a));
    for cut in 1..MAGIC.len() {
        fs::write(&path, &MAGIC[..cut]).unwrap();
        assert!(append(&path, a).unwrap());
        assert_eq!(fs::read(&path).unwrap(), expected);
        assert!(!append(&path, a).unwrap());
    }
}

/// docs/extension.md, Live capture: an incomplete last frame was never
/// acknowledged, so a different capture replaces it instead of being refused
/// for good.
#[test]
fn a_torn_frame_of_another_capture_is_replaced_by_the_new_one() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("capture.json");
    let a = br#"{"observed":"a"}"#;
    let b = br#"{"observed":"b"}"#;
    append(&path, a).unwrap();
    let accepted = fs::read(&path).unwrap();
    let pending = frame(a);
    let mut expected = accepted.clone();
    expected.extend(frame(b));
    for cut in [1, HEADER_LEN - 1, HEADER_LEN + 1, pending.len() - 1] {
        let mut torn = accepted.clone();
        torn.extend(&pending[..cut]);
        fs::write(&path, &torn).unwrap();
        assert!(append(&path, b).unwrap(), "cut {cut}");
        assert_eq!(fs::read(&path).unwrap(), expected, "cut {cut}");
        assert!(!append(&path, b).unwrap(), "cut {cut}");
    }
}

#[test]
fn a_foreign_file_and_a_damaged_accepted_length_keep_every_byte() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("capture.json");
    let a = br#"{"observed":"a"}"#;
    let b = br#"{"observed":"b"}"#;
    fs::write(&path, b"POLYX").unwrap();
    assert_eq!(
        append(&path, b).unwrap_err().to_string(),
        "capture file is not a capture log"
    );
    assert_eq!(fs::read(&path).unwrap(), b"POLYX");
    fs::remove_file(&path).unwrap();
    append(&path, a).unwrap();
    let mut corrupt = fs::read(&path).unwrap();
    let mut header = Header::of(a);
    header.length += 1;
    corrupt[MAGIC.len()..MAGIC.len() + HEADER_LEN].copy_from_slice(&header.encode());
    for submitted in [&a[..], &b[..]] {
        fs::write(&path, &corrupt).unwrap();
        assert_eq!(
            append(&path, submitted).unwrap_err().to_string(),
            "a capture frame's length disagrees with its digest"
        );
        assert_eq!(fs::read(&path).unwrap(), corrupt);
    }
}

#[test]
fn a_torn_body_that_differs_is_written_again_whole() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("capture.json");
    append(&path, br#"{"observed":"accepted"}"#).unwrap();
    let accepted = fs::read(&path).unwrap();
    let body = format!("{{\"observed\":\"{}\"}}", "x".repeat(20_000));
    let pending = frame(body.as_bytes());
    let mut interrupted = accepted.clone();
    interrupted.extend(&pending[..HEADER_LEN + 9_000]);
    let mut mismatched = interrupted.clone();
    mismatched[accepted.len() + HEADER_LEN + 8_500] = b'y';
    let mut expected = accepted;
    expected.extend(pending);
    for tail in [mismatched, interrupted] {
        fs::write(&path, &tail).unwrap();
        assert!(append(&path, body.as_bytes()).unwrap());
        assert_eq!(fs::read(&path).unwrap(), expected);
    }
}

/// A damaged length in the middle of the log must not cut the frames after
/// it: they were acknowledged. Only a genuinely incomplete last frame is
/// replaced.
#[test]
fn a_damaged_length_before_later_frames_cuts_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("capture.json");
    let a = br#"{"observed":"a"}"#;
    let b = br#"{"observed":"b"}"#;
    let c = br#"{"observed":"c"}"#;
    append(&path, a).unwrap();
    append(&path, b).unwrap();
    let mut damaged = fs::read(&path).unwrap();
    let mut header = Header::of(a);
    header.length = 10_000;
    damaged[MAGIC.len()..MAGIC.len() + HEADER_LEN].copy_from_slice(&header.encode());
    fs::write(&path, &damaged).unwrap();
    let refused = append(&path, c).unwrap_err();
    assert_eq!(refused.kind(), io::ErrorKind::InvalidData);
    assert!(
        refused.to_string().contains("its length is damaged"),
        "{refused}"
    );
    assert_eq!(fs::read(&path).unwrap(), damaged);
}
