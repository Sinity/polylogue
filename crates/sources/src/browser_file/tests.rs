use super::*;

fn file(refusal: Option<&str>, body: &[u8]) -> Vec<u8> {
    let result = FileResult {
        receipt: Receipt {
            provider: "example".into(),
            conversation: "c".into(),
            input: "example/c.json".into(),
            start: 120,
            end: 200,
            digest: Header::of(b"capture").digest,
            observation_id: "item".into(),
        },
        slot: Slot {
            field: "/files/0".into(),
            occurrence: 0,
            descriptor: Header::of(b"metadata").digest,
        },
        scope: Some("workspace".into()),
        refusal: refusal.map(str::to_owned),
    };
    let descriptor = serde_json::to_vec(&result).unwrap();
    [
        FILE_MAGIC,
        &Header::of(&descriptor).encode(),
        &descriptor,
        &Header::of(body).encode(),
        body,
    ]
    .concat()
}

#[test]
fn raw_bytes_cross_partial_reads_and_only_the_suffix_is_the_body() {
    struct Parts<'a>(&'a [u8]);
    impl Read for Parts<'_> {
        fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
            let n = out.len().min(17);
            self.0.read(&mut out[..n])
        }
    }
    let raw = [0, 255, b'\n', 1].repeat(100_000);
    let bytes = file(None, &raw);
    let got = verify(Parts(&bytes)).unwrap();
    assert_eq!(got.body, Header::of(&raw));
    assert_eq!(&bytes[got.body_offset as usize..], raw);
    assert!(!has_body(&bytes[..], got.body_offset - 1, &got.body).unwrap());
}

#[test]
fn refusals_are_not_empty_successes() {
    let empty = file(None, b"");
    let refused = file(Some("scope_changed"), b"");
    let zero = verify(&empty[..]).unwrap();
    assert_eq!(zero.body_offset as usize, empty.len());
    assert_eq!(zero.body, Header::of(b""));
    assert!(zero.result.refusal.is_none());
    let failure = verify(&refused[..]).unwrap();
    assert_eq!(failure.result.refusal.as_deref(), Some("scope_changed"));
    assert!(!has_body(&refused[..], failure.body_offset, &failure.body).unwrap());
    assert!(verify(&file(Some("not_found"), b"x")[..]).is_err());
    assert!(verify(&file(Some(""), b"")[..]).is_err());
}

#[test]
fn incomplete_tampered_reordered_and_overlong_frames_fail_closed() {
    let bytes = file(None, b"abcd");
    for end in 0..bytes.len() {
        assert!(
            verify(&bytes[..end]).is_err(),
            "accepted prefix of {end} bytes"
        );
    }
    let mut wrong = bytes.clone();
    wrong.push(0);
    assert!(verify(&wrong[..]).is_err());
    for i in [0, FILE_MAGIC.len() + 21, bytes.len() - 5 - 1] {
        let mut wrong = bytes.clone();
        wrong[i] = if wrong[i] == b'f' { b'0' } else { b'f' };
        assert!(verify(&wrong[..]).is_err());
    }
    let mut wrong = bytes.clone();
    let end = wrong.len();
    wrong.swap(end - 1, end - 2);
    assert!(verify(&wrong[..]).is_err());
    let mut oversized = Header::of(b"");
    oversized.length = u64::MAX;
    assert!(verify(&[FILE_MAGIC, &oversized.encode()].concat()[..]).is_err());
}
