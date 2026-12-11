use super::*;
use polylogue_model::Role;

fn range(group: i64, start: i64, length: i64) -> ContentRange {
    ContentRange {
        group,
        start,
        length,
    }
}

fn decode(id: &str) -> Result<(Message, usize)> {
    Ok((
        crate::fixture::writer::message(id, "s", Role::User, 1, vec![]),
        0,
    ))
}

#[test]
fn repeated_headers_keep_values_separate_by_extent_and_after_eviction() {
    let mut headers = MessageHeaders::new(8_192, 2);
    let first = range(1, 10, 80);
    let second = range(1, 90, 80);
    let third = range(2, 10, 80);

    let pinned = headers.read(first, || decode("a")).unwrap();
    let shared = headers
        .read(first, || panic!("a retained header must not decode"))
        .unwrap();
    assert!(Rc::ptr_eq(&pinned, &shared));
    assert_eq!(
        headers
            .read(second, || decode("b"))
            .unwrap()
            .message
            .id
            .native()
            .as_str(),
        "b"
    );
    headers.read(third, || decode("c")).unwrap();
    let reread = headers.read(first, || decode("a")).unwrap();
    assert_eq!(reread.message, pinned.message);
    assert!(!Rc::ptr_eq(&reread, &pinned));
    assert_eq!(headers.work.header_decodes, 4);
    assert_eq!(headers.work.header_hits, 1);
    assert_eq!(headers.work.header_evictions, 2);
    assert!(headers.work.peak_header_charge <= 8_192);
}

#[test]
fn large_or_refused_headers_do_not_displace_reusable_values() {
    let mut headers = MessageHeaders::new(8_192, 8);
    let first = range(1, 0, 80);
    let large = range(2, 0, 70_000);
    let failed = range(3, 0, 80);
    headers.read(first, || decode("a")).unwrap();
    let oversized = headers.read(large, || decode("b")).unwrap();
    assert!(!Rc::ptr_eq(
        &oversized,
        &headers.read(large, || decode("b")).unwrap()
    ));
    assert!(
        headers
            .read(failed, || Err(StoreError::stored(
                0,
                "unreadable test header"
            )))
            .is_err()
    );
    headers.read(failed, || decode("c")).unwrap();
    headers
        .read(first, || {
            panic!("uncached claims must keep retained headers")
        })
        .unwrap();
    assert_eq!(headers.work.header_evictions, 0);
    assert_eq!(headers.work.header_hits, 1);
    assert_eq!(headers.work.header_decodes, 5);
}

#[test]
fn header_bytes_limit_eviction_independently_of_the_entry_count() {
    let mut headers = MessageHeaders::new(64 * 1024, 128);
    let first = range(1, 0, 10_000);
    let second = range(2, 0, 10_000);
    headers.read(first, || decode("a")).unwrap();
    headers.read(second, || decode("b")).unwrap();
    headers.read(first, || decode("a")).unwrap();
    assert_eq!(headers.work.header_decodes, 3);
    assert_eq!(headers.work.header_evictions, 2);
    assert!(headers.work.peak_header_charge <= 64 * 1024);
}
