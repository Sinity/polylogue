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
        pk: i64::from(hash),
        message_pk: None,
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
        text_keys: r#"{"0":1}"#.to_owned(),
        start: 0,
        length: 16,
        response_key: None,
        content_name: None,
    };
    let mut standing = [
        source("a", 1, 0),
        source("b", 4, 0),
        source("c", 3, 0),
        source("z", 2, 16),
    ];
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

    let kept = equivalent_sources(&standing, &facts);
    assert_eq!(kept, [0, 1, 3]);
    let before = reduce(&kept);
    assert_eq!(before, reduce(&[0, 1, 2, 3]));
    assert_eq!(before.0, 1);
    assert_eq!(before.2, a.parent);

    let after_facts = &facts[1..];
    let kept: Vec<_> = equivalent_sources(&standing, after_facts)
        .into_iter()
        .map(|n| after_facts[n].0)
        .collect();
    let after = reduce(&kept);
    assert_eq!(after, reduce(&[1, 2, 3]));
    assert_eq!(after.0, 1);
    assert_eq!(after.1, [(FieldGroup::Parent, 3)]);
    assert_eq!(after.2, b.parent);

    standing[2].text_keys = r#"{"0":987}"#.to_owned();
    assert_eq!(equivalent_sources(&standing, &facts), [0, 1, 2, 3]);
}

#[test]
fn a_late_alias_resolves_a_foreign_parent_without_rewriting_the_source() {
    use crate::fixture::writer::{WriterArchive, message_in, sid};
    use polylogue_model::Session;
    use serde_json::json;

    let reply = message_in(
        "claude-code:s",
        "claude-code:reply",
        Role::Assistant,
        2000,
        vec![Block::Text {
            text: "A reply".into(),
        }],
    );
    let mut donor = message_in(
        "claude-code:r",
        "claude-code:reply",
        Role::Assistant,
        2000,
        vec![],
    );
    donor.parent = Some(MessageId::parse("claude-code:c~parent").unwrap());
    let parent = message_in(
        "claude-code:r",
        "claude-code:r~parent",
        Role::User,
        1000,
        vec![],
    );
    let session = |id| Session::new(sid(id), SessionKind::Main);
    let mut naming = session("r");
    naming.aliases.push(sid("c"));
    let shown = "SELECT m.parent_id, i.id AS donor
        FROM message m
        LEFT JOIN message_route r ON r.message_pk=m.pk AND r.field_group='parent'
        LEFT JOIN message_parse p ON p.pk=r.statement_pk LEFT JOIN input_key i ON i.pk=p.input_pk
        WHERE m.id='claude-code:reply'";

    for alias_first in [true, false] {
        let mut archive = WriterArchive::new();
        if alias_first {
            archive.write_from_underived("alias", naming.clone(), vec![]);
        }
        archive.write_from_underived("main", session("s"), vec![reply.clone()]);
        archive.write_from_underived("other", session("r"), vec![parent.clone(), donor.clone()]);
        let source = "SELECT p.pk,p.hash,p.source_start,p.source_length
             FROM message_parse p JOIN input_key i ON i.pk=p.input_pk
             WHERE i.id='other' AND p.message_id='claude-code:reply'";
        let claim = archive.rows(source);
        assert_eq!(claim.len(), 1);
        if !alias_first {
            assert_eq!(
                archive.rows(shown),
                [json!({"parent_id":null,"donor":null})]
            );
            archive.write_from_underived("alias", naming.clone(), vec![]);
        }
        assert_eq!(
            archive.rows(shown),
            [json!({"parent_id":"claude-code:r~parent","donor":"other"})]
        );
        assert_eq!(archive.rows(source), claim);
    }
}

#[test]
fn restating_one_claim_keeps_its_identity_when_it_moves_to_another_session() {
    use crate::fixture::writer::{WriterArchive, message_in, sid};
    use polylogue_model::Session;
    use serde_json::json;

    let mut archive = WriterArchive::new();
    let mut message = message_in(
        "claude-code:before",
        "claude-code:message",
        Role::User,
        1000,
        vec![Block::Text {
            text: "Retained text".into(),
        }],
    );
    let before = Session::new(sid("before"), SessionKind::Main);
    archive.write_from_underived("source", before.clone(), vec![message.clone()]);
    let sql = "SELECT p.pk AS statement_pk, m.pk AS message_pk, s.id AS shown_session,
                      p.session_id AS stated_session, t.parse_holds
               FROM message_parse p JOIN message m ON m.statement_pk=p.pk AND m.pk=p.message_pk
               JOIN session s ON s.pk=m.session_pk JOIN block b ON b.message_pk=m.pk
               JOIN text t ON t.id=b.text_id AND json_extract(p.text_keys,'$.0')=t.id
               WHERE m.id='claude-code:message'";
    let original = archive.rows(sql);
    assert_eq!(original.len(), 1);
    archive.reparse_session_underived("source", before, vec![message.clone()]);
    assert_eq!(archive.rows(sql), original);

    let after = Session::new(sid("after"), SessionKind::Main);
    message.session = after.id.clone();
    archive.reparse_session_underived("source", after, vec![message]);
    assert_eq!(
        archive.rows(sql),
        [json!({
            "statement_pk": original[0]["statement_pk"],
            "message_pk": original[0]["message_pk"],
            "shown_session": "claude-code:after",
            "stated_session": "claude-code:after",
            "parse_holds": 1,
        })]
    );
    assert!(
        archive
            .rows("SELECT id FROM session WHERE id='claude-code:before'")
            .is_empty()
    );
}

#[test]
fn equal_message_bytes_with_a_different_response_key_can_unlock_compaction() {
    use crate::fixture::writer::{WriterArchive, message_in, sid};
    use polylogue_model::{MessageRow, Output, Session};
    use serde_json::json;

    let mut archive = WriterArchive::new();
    let main = Session::new(sid("main"), SessionKind::Main);
    let replay = Session::new(sid("replay"), SessionKind::Compaction);
    let reading = |session: &Session, key: &str, text: &str, stop: Option<&str>| {
        let mut message = message_in(
            &session.id.to_string(),
            "claude-code:reply",
            Role::Assistant,
            1000,
            vec![Block::Text { text: text.into() }],
        );
        message.stop_reason = stop.map(str::to_owned);
        Output {
            sessions: vec![session.clone()],
            messages: vec![MessageRow {
                message,
                response: Some(key.to_owned()),
                id_kind: IdKind::Native,
                offset: 0,
                end: 1,
                page_text: false,
                attributes: Default::default(),
            }],
            ..Output::default()
        }
    };
    let check = |archive: &WriterArchive, body: &str, selected: &str| {
        let pool = archive.reads().unwrap();
        let reader = pool.reader().unwrap();
        let shown = reader.messages(&main.id, false).unwrap();
        assert_eq!(shown.len(), 1);
        assert_eq!(shown[0].text(), body);
        assert_eq!(
            archive.rows(
                "SELECT i.id AS selected FROM message m JOIN message_parse p ON p.pk=m.statement_pk
                 JOIN input_key i ON i.pk=p.input_pk WHERE m.id='claude-code:reply'"
            ),
            [json!({"selected":selected})]
        );
    };

    archive.write_output(
        "z",
        "claude-code",
        "/fixture/z",
        reading(&main, "one", "Hi", None),
        1,
    );
    archive.write_output(
        "replay",
        "claude-code",
        "/fixture/replay",
        reading(&replay, "two", "Hi!", Some("end_turn")),
        1,
    );
    check(&archive, "Hi", "z");

    archive.write_output(
        "a",
        "claude-code",
        "/fixture/a",
        reading(&main, "two", "Hi", None),
        1,
    );
    let original =
        "SELECT i.id AS input, p.response_key, p.content_group, p.content_start, p.content_length
                    FROM message_parse p JOIN input_key i ON i.pk=p.input_pk
                    WHERE p.session_id='claude-code:main' ORDER BY i.id";
    let main_claims = archive.rows(original);
    assert_eq!(main_claims.len(), 2);
    assert_eq!(main_claims[0]["input"], "a");
    assert_eq!(main_claims[1]["input"], "z");
    assert_eq!(main_claims[0]["response_key"], "two");
    assert_eq!(main_claims[1]["response_key"], "one");
    for extent in ["content_group", "content_start", "content_length"] {
        assert_eq!(main_claims[0][extent], main_claims[1][extent]);
    }
    check(&archive, "Hi!", "replay");

    archive.reparse_output(
        "a",
        Output {
            sessions: vec![main.clone()],
            ..Output::default()
        },
        false,
    );
    check(&archive, "Hi", "z");
    assert_eq!(archive.rows(original), [main_claims[1].clone()]);

    // A lower-ranked copy of the finished body is the only extension
    // compatible with the remaining partial response.
    archive.write_output(
        "replay-later",
        "claude-code",
        "/fixture/replay-later",
        reading(&replay, "one", "Hi!", Some("end_turn")),
        1,
    );
    check(&archive, "Hi!", "replay-later");
    archive.reparse_output(
        "replay-later",
        Output {
            sessions: vec![replay],
            ..Output::default()
        },
        false,
    );
    check(&archive, "Hi", "z");
}
