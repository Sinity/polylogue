use super::*;

#[test]
fn a_flag_is_raised_once_and_lowered_idempotently() {
    let dir = tempfile::tempdir().unwrap();
    let session = SessionId::parse("claude-code:0199a1b2-3c4d-7e8f-9012-345678901234").unwrap();
    assert!(!raised(dir.path(), &session));
    raise(dir.path(), &session).unwrap();
    raise(dir.path(), &session).unwrap();
    assert!(raised(dir.path(), &session));
    assert_eq!(
        flag(dir.path(), &session),
        dir.path()
            .join("claude-code")
            .join("0199a1b2-3c4d-7e8f-9012-345678901234")
    );
    lower(dir.path(), &session).unwrap();
    lower(dir.path(), &session).unwrap();
    assert!(!raised(dir.path(), &session));
}

#[test]
fn a_native_id_with_path_characters_stays_one_file_in_its_harness_directory() {
    let dir = tempfile::tempdir().unwrap();
    let mail = dir.path().join("mail");
    let names = || -> Vec<std::ffi::OsString> {
        std::fs::read_dir(mail.join("claude-code"))
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .collect()
    };
    for (native, file) in [
        ("../../outside", "%2E%2E%2F%2E%2E%2Foutside"),
        ("a/b", "a%2Fb"),
        ("..", "%2E%2E"),
        ("50%:off", "50%25%3Aoff"),
        ("zażółć", "za%C5%BC%C3%B3%C5%82%C4%87"),
    ] {
        let session = SessionId::parse(&format!("claude-code:{native}")).unwrap();
        raise(&mail, &session).unwrap();
        assert_eq!(flag(&mail, &session), mail.join("claude-code").join(file));
        assert_eq!(names(), [file]);
        assert!(raised(&mail, &session));
        assert_eq!(flagged(&mail).unwrap(), std::slice::from_ref(&session));
        lower(&mail, &session).unwrap();
        assert!(names().is_empty());
        assert!(flagged(&mail).unwrap().is_empty());
    }
    // Nothing was written beside the mailbox directory.
    let beside: Vec<_> = std::fs::read_dir(dir.path())
        .unwrap()
        .map(|entry| entry.unwrap().file_name())
        .collect();
    assert_eq!(beside, ["mail"]);
}

#[test]
fn only_files_the_mailbox_wrote_count_as_flags() {
    let dir = tempfile::tempdir().unwrap();
    assert!(flagged(&dir.path().join("absent")).unwrap().is_empty());
    let origin = dir.path().join("claude-code");
    std::fs::create_dir_all(&origin).unwrap();
    // Lowercase hex and raw punctuation are not names `flag` produces.
    for name in ["a%2fb", "a.b", "a b"] {
        std::fs::write(origin.join(name), "").unwrap();
    }
    assert!(flagged(dir.path()).unwrap().is_empty());
    std::fs::write(origin.join("a%2Fb"), "").unwrap();
    let session = SessionId::parse("claude-code:a/b").unwrap();
    assert_eq!(flagged(dir.path()).unwrap(), [session]);
}

/// Mailbox flags are files on disk, so a native ID's file name is fixed: ASCII
/// letters, digits, `-` and `_` stay, every other byte of its UTF-8 is `%XX`
/// in uppercase. Every byte value a string can hold (each character up to
/// U+00FF, whose UTF-8 holds the bytes 0x80 to 0xBF after 0xC2 or 0xC3) and
/// hand-written mixed strings.
#[test]
fn file_names_keep_their_bytes_on_disk() {
    for code in 0u32..=0xFF {
        let text = char::from_u32(code).unwrap().to_string();
        let expected: String = text
            .bytes()
            .map(|byte| match byte {
                b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'-' | b'_' => {
                    char::from(byte).to_string()
                }
                _ => format!("%{byte:02X}"),
            })
            .collect();
        assert_eq!(file_name(&text), expected, "U+{code:04X}");
    }
    for (native, name) in [
        ("", ""),
        ("abcXYZ019-_", "abcXYZ019-_"),
        ("100%", "100%25"),
        ("%2F", "%252F"),
        ("a/b..c", "a%2Fb%2E%2Ec"),
        ("x y:z~", "x%20y%3Az%7E"),
        ("é", "%C3%A9"),
        ("日本", "%E6%97%A5%E6%9C%AC"),
        ("🙂", "%F0%9F%99%82"),
        ("0199a1b2-3c4d", "0199a1b2-3c4d"),
    ] {
        assert_eq!(file_name(native), name, "{native:?}");
    }
}
