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
    let other = headers.read(second, || decode("b")).unwrap();
    assert_eq!(
        other.message.id,
        MessageId::parse("claude-code:s-b").unwrap(),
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

#[test]
fn equivalent_claims_keep_both_parent_ranks_until_their_sources_withdraw() {
    let source = |input: &str, hash: u8, start: i64| MessageStatement {
        kept: Kept::Beside(None),
        input_pk: i64::from(hash),
        input: input.to_owned(),
        chain: 1,
        id: "claude-code:s-m".to_owned(),
        session: "claude-code:s".to_owned(),
        position: 1,
        record_position: 1,
        order_time: None,
        at: None,
        route: Route::Export,
        completion: FinishState::Finished,
        content_named: false,
        hash: vec![hash],
        blocks_hash: Some(vec![1]),
        stored: range(1, start, 16),
        layout: ParseLayout::Complete(1),
        text_keys: None,
        start: 0,
        length: 16,
        response_key: None,
        content_name: None,
    };
    let standing = [
        source("a", 1, 0),
        source("b", 4, 0),
        source("c", 3, 0),
        source("z", 2, 16),
    ];
    let keys = std::array::from_fn::<_, 4, _>(|_| r#"{"0":1}"#.to_owned());
    let facts = [
        (0, None, Some(1)),
        (1, None, Some(3)),
        (2, None, Some(2)),
        (3, None, Some(1)),
    ];

    let mut a = decode("m").unwrap().0;
    a.parent = Some(MessageId::parse("claude-code:s-parent-a").unwrap());
    let mut b = a.clone();
    b.parent = Some(MessageId::parse("claude-code:s-parent-b").unwrap());
    let reduce = |positions: &[usize]| {
        let claims: Vec<_> = positions
            .iter()
            .map(|&i| {
                let held = &standing[i];
                compose::MessageClaim {
                    input: &held.input,
                    route: held.route,
                    main: true,
                    session: &held.session,
                    observed: facts[i].2,
                    completion: held.completion,
                    hash: &held.hash,
                    blocks: held.blocks_hash.as_deref(),
                    has_content: true,
                    message: if i == 3 { &b } else { &a },
                }
            })
            .collect();
        let composed = compose::message::<StoreError>(
            &claims,
            None,
            |_| Ok(false),
            |_, _| Ok(false),
            |_| Ok(false),
            |_, _| Ok(false),
            |_, _| Ok(Vec::new()),
        )
        .unwrap()
        .unwrap();
        let groups: Vec<_> = composed
            .groups
            .into_iter()
            .map(|(group, n)| (group, positions[n]))
            .collect();
        (positions[composed.main], groups, composed.message.parent)
    };

    let kept = equivalent_sources(&standing, &keys, &facts);
    assert_eq!(kept, [0, 1, 3]);
    let before = reduce(&kept);
    assert_eq!(before, reduce(&[0, 1, 2, 3]));
    assert_eq!(before.0, 1);
    assert_eq!(before.2, a.parent);

    let after_facts = &facts[1..];
    let kept: Vec<_> = equivalent_sources(&standing, &keys, after_facts)
        .into_iter()
        .map(|n| after_facts[n].0)
        .collect();
    let after = reduce(&kept);
    assert_eq!(after, reduce(&[1, 2, 3]));
    assert_eq!(after.0, 1);
    assert_eq!(after.1, [(FieldGroup::Parent, 3)]);
    assert_eq!(after.2, b.parent);

    let mut changed_texts = keys;
    changed_texts[2] = r#"{"0":987}"#.to_owned();
    assert_eq!(
        equivalent_sources(&standing, &changed_texts, &facts),
        [0, 1, 2, 3]
    );
}
