use super::*;
use polylogue_model::MessageId;

fn event(kind: &str, session: Option<&str>, data: &str) -> Event {
    Event {
        session: session.map(|id| polylogue_model::SessionId::parse(id).unwrap()),
        kind: kind.into(),
        at: None,
        at_quality: polylogue_model::TimeQuality::Unknown,
        at_precision: None,
        at_until: None,
        after: None,
        range: None,
        data: serde_json::from_str(data).unwrap(),
    }
}

fn check_event(
    mut event: Event,
    stored: &[StoredField],
    id: blake3::Hash,
    canonical: &str,
    fields: &str,
    data: &str,
) {
    assert_eq!(event_content_id(&event).unwrap(), id.to_hex().as_str());
    let before = event.clone();
    let mut packer = crate::content::Packer::default();
    let prepared = PreparedEvent::new(&mut event, stored, &mut packer).unwrap();
    let content = packer.finish().unwrap().read(prepared.content).unwrap();
    assert_eq!(prepared.content_id, id.to_hex().as_str());
    assert_eq!(
        prepared.hash,
        *blake3::hash(canonical.as_bytes()).as_bytes()
    );
    assert_eq!(prepared.fields_length, fields.len() as u64);
    assert_eq!(prepared.data_length(), data.len() as u64);
    assert_eq!(content, [fields.as_bytes(), data.as_bytes()].concat());
    assert_eq!(event, before);
}

#[test]
fn ordinary_event_keeps_canonical_hashes_and_source_order_in_the_stored_piece() {
    let data = r#"{"z":[-0.0,1.50,2e+03,18446744073709551616],"a":{"β":"a\n\u0000","b":true}}"#;
    let canonical =
        r#"{"a":{"b":true,"β":"a\n\u0000"},"z":[-0.0,1.50,2e+03,18446744073709551616]}"#;
    let mut event = event("settings", Some("chatgpt:example"), data);
    event.at = Timestamp::from_unix_ms(1234);
    event.after = Some(MessageId::parse("chatgpt:item:1").unwrap());
    event.range = Some((20, 40));
    let id = blake3::hash(
        &[
            b"chatgpt:example\0settings\0\xd2\x04\0\0\0\0\0\0",
            canonical.as_bytes(),
            b"\0after\0chatgpt:item:1",
        ]
        .concat(),
    );
    check_event(
        event,
        &[],
        id,
        canonical,
        r#"{"session":"chatgpt:example","kind":"settings","at":"1970-01-01T00:00:01.234Z","at_quality":"unknown","after":"chatgpt:item:1","range":[20,40],"data":null}"#,
        data,
    );
}

#[test]
fn input_event_hashes_the_full_value_even_when_the_piece_leaves_a_marker() {
    let canonical = r#"{"a":null,"z":{"a":1.00,"b":2}}"#;
    let id = blake3::hash(
        &[
            b"\0input-event-content-v1\0\0compaction\0\0\0\0\0\0\0\0\x80",
            canonical.as_bytes(),
        ]
        .concat(),
    );
    check_event(
        event("compaction", None, r#"{"z":{"b":2,"a":1.00},"a":null}"#),
        &[StoredField {
            block: None,
            field: "/z".into(),
            start: 20,
            end: 40,
            pointer: "/payload/history".into(),
        }],
        id,
        canonical,
        r#"{"kind":"compaction","at_quality":"unknown","data":null}"#,
        r#"{"z":"\u0000stored 20 40 /payload/history","a":null}"#,
    );
}

#[test]
fn named_event_ids_keep_their_domains_and_their_own_revision_hashes() {
    // These preimages include 64-bit little-endian byte lengths, then UTF-8.
    let names = [
        (
            "hook_stop",
            "polylogue hook event v1",
            b"\x0e\0\0\0\0\0\0\0claude-code:s1\x03\0\0\0\0\0\0\0e:1".as_slice(),
            r#""event_id":"e:1""#,
            r#"{"session":"claude-code:s1","kind":"hook_stop","at_quality":"unknown","data":null}"#,
        ),
        (
            "usage_report",
            "polylogue reading v1",
            b"\x0c\0\0\0\0\0\0\0usage_report\x0b\0\0\0\0\0\0\0claude-code\x03\0\0\0\0\0\0\0e:1",
            r#""report_id":"e:1""#,
            r#"{"session":"claude-code:s1","kind":"usage_report","at_quality":"unknown","data":null}"#,
        ),
        (
            "quota_report",
            "polylogue reading v1",
            b"\x0c\0\0\0\0\0\0\0quota_report\x0b\0\0\0\0\0\0\0claude-code\x03\0\0\0\0\0\0\0e:1",
            r#""report_id":"e:1""#,
            r#"{"session":"claude-code:s1","kind":"quota_report","at_quality":"unknown","data":null}"#,
        ),
    ];
    for (kind, domain, identity, member, fields) in names {
        let id = blake3::Hash::from_bytes(blake3::derive_key(domain, identity));
        for amount in ["1.50", "1.5"] {
            let data = format!(r#"{{"z":{amount},{member}}}"#);
            let canonical = format!(r#"{{{member},"z":{amount}}}"#);
            check_event(
                event(kind, Some("claude-code:s1"), &data),
                &[],
                id,
                &canonical,
                fields,
                &data,
            );
        }
    }
}
