use super::*;

#[test]
fn session_id_splits_at_first_colon() {
    let id = SessionId::parse("chatgpt:a:b:c").unwrap();
    assert_eq!(id.origin().as_str(), "chatgpt");
    assert_eq!(id.native().as_str(), "a:b:c");
    assert_eq!(id.to_string(), "chatgpt:a:b:c");
}

#[test]
fn ids_round_trip_through_json() {
    let id = MessageId::parse("claude-code:7f0c-1").unwrap();
    let json = serde_json::to_string(&id).unwrap();
    assert_eq!(json, "\"claude-code:7f0c-1\"");
    assert_eq!(serde_json::from_str::<MessageId>(&json).unwrap(), id);
}

#[test]
fn bad_ids_are_refused() {
    assert_eq!(
        Origin::new("Claude"),
        Err(IdError::BadOrigin("Claude".to_owned()))
    );
    assert_eq!(Origin::new(""), Err(IdError::BadOrigin(String::new())));
    assert_eq!(
        SessionId::parse("no-colon"),
        Err(IdError::NoOrigin("no-colon".to_owned()))
    );
    assert_eq!(SessionId::parse("codex:"), Err(IdError::EmptyNative));
    let origin_error = serde_json::from_str::<Origin>("\"Claude\"").unwrap_err();
    assert!(
        origin_error
            .to_string()
            .starts_with(&IdError::BadOrigin("Claude".to_owned()).to_string())
    );
    let native_error = serde_json::from_str::<NativeId>("\"\"").unwrap_err();
    assert!(
        native_error
            .to_string()
            .starts_with(&IdError::EmptyNative.to_string())
    );
}

#[test]
fn streamed_blob_identity_counts_all_bytes_and_propagates_read_failure() {
    use std::io::{self, Read};

    struct Broken;
    impl Read for Broken {
        fn read(&mut self, _: &mut [u8]) -> io::Result<usize> {
            Err(io::ErrorKind::UnexpectedEof.into())
        }
    }

    let bytes = b"abc".repeat(100_000);
    let stream = bytes[..1].chain(&bytes[1..]);
    assert_eq!(
        BlobHash::of_reader(stream).unwrap(),
        (BlobHash::of(&bytes), 300_000)
    );
    let interrupted = bytes.as_slice().chain(Broken);
    assert_eq!(
        BlobHash::of_reader(interrupted).unwrap_err().kind(),
        io::ErrorKind::UnexpectedEof
    );
}

#[test]
fn blob_hash_round_trips_hex() {
    let h = BlobHash::of(b"abc");
    assert_eq!(BlobHash::parse(&h.to_string()).unwrap(), h);
    let full = "0".repeat(64);
    assert_eq!(BlobHash::parse(&full), Ok(BlobHash([0; 32])));
    assert_eq!(BlobHash::parse("00"), Err(IdError::BadHash("00".into())));
    let nonhex = format!("zz{}", &full[2..]);
    assert_eq!(
        BlobHash::parse(&nonhex),
        Err(IdError::BadHash(nonhex.clone()))
    );
    let signed = format!("+f{}", &h.to_string()[2..]);
    assert!(matches!(BlobHash::parse(&signed), Err(IdError::BadHash(_))));
}

#[test]
fn run_ids_keep_one_uuid_spelling() {
    let text = "019a2f20-1234-7000-8000-0123456789ab";
    let id = RunId::parse(text).unwrap();
    assert_eq!(id.as_str(), text);
    assert_eq!(id.to_string(), text);
    assert_eq!(
        serde_json::from_value::<RunId>(serde_json::json!(text)).unwrap(),
        id
    );
    assert_eq!(serde_json::to_value(&id).unwrap(), serde_json::json!(text));
    for invalid in [
        "",
        "019a2f201234700080000123456789ab",
        "019A2F20-1234-7000-8000-0123456789AB",
        "urn:uuid:019a2f20-1234-7000-8000-0123456789ab",
    ] {
        assert_eq!(RunId::parse(invalid), Err(IdError::BadRun(invalid.into())));
        assert_eq!(
            serde_json::from_value::<RunId>(serde_json::json!(invalid))
                .unwrap_err()
                .to_string(),
            format!("run id {invalid:?} must be a lowercase hyphenated UUID")
        );
    }
}

/// A UUID's shape is its hyphen positions and hexadecimal groups; case is
/// the provider's. A run ID adds Polylogue's own lowercase spelling.
#[test]
fn uuid_shape_is_groups_of_hexadecimal_digits_in_either_case() {
    for (text, shaped, run) in [
        ("019a2f20-1234-7000-8000-0123456789ab", true, true),
        ("019A2F20-1234-7000-8000-0123456789AB", true, false),
        ("019a2f2-01234-7000-8000-0123456789ab", false, false),
        ("019a2f20-1234-7000-8000-0123456789a-", false, false),
        ("019a2f20-1234-7000-8000-0123456789ag", false, false),
        ("019a2f20-1234-7000-8000-0123456789abc", false, false),
    ] {
        assert_eq!(crate::is_uuid(text), shaped, "{text}");
        assert_eq!(RunId::parse(text).is_ok(), run, "{text}");
    }
}

#[test]
fn canonical_v4_run_ids_roundtrip_as_opaque_identities() {
    let run = RunId::parse("7f564f3c-0d2b-4d43-91ae-c07dd4e521d9").unwrap();
    assert_eq!(
        serde_json::from_value::<RunId>(serde_json::to_value(&run).unwrap()).unwrap(),
        run
    );
}
