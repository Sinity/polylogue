use super::*;
use crate::fields::ExpectedType as T;
use crate::fields::Rule;
use serde_json::json;

static KNOWN: Fields = Fields::new("known", &[("known", Rule::Read(T::String))]);
static EMPTY: Fields = Fields::new("empty", &[]);

#[test]
fn line_and_document_records_keep_the_same_classifications_and_field_counts() {
    let mut lines = Records::lines(4);
    let mut document = Records::default();
    for records in [&mut lines, &mut document] {
        records.record("message", &RecordOutcome::Used);
        records.record("message", &RecordOutcome::Used);
        records.record("metadata", &RecordOutcome::skipped("kept only as bytes"));
        records.record("message", &RecordOutcome::unreadable("missing identity"));
        records.fields(
            "message",
            &json!({"known":1,"extra":2,"nested":{"extra":3}}),
            &KNOWN,
        );
        records.fields("message", &json!({"extra":4}), &EMPTY);
    }
    let lines = lines.finish().unwrap();
    assert_eq!(lines, document.finish().unwrap());
    assert_eq!(lines.records, 4);
    assert_eq!(lines.used["message"], 2);
    assert_eq!(lines.skipped["metadata: kept only as bytes"], 1);
    assert_eq!(lines.unreadable["message: missing identity"], 1);
    assert_eq!(lines.unread_fields["message.extra"], 2);
    assert_eq!(lines.unread_fields["message.nested.extra"], 1);
}

#[test]
fn independent_line_framing_refuses_missing_and_extra_classifications() {
    for count in [1, 3] {
        let mut records = Records::lines(2);
        for _ in 0..count {
            records.record("row", &RecordOutcome::Used);
        }
        assert_eq!(
            records.finish(),
            Err(CountMismatch {
                records: 2,
                counted: count
            })
        );
    }
}

#[test]
fn unused_leaf_counted_without_changing_record_outcomes() {
    let mut records = Records::default();
    let value = json!({
        "read": 1,
        "kept": {"extra": 2},
        "excluded": 3,
        "items": [{"known": 1, "extra": 2}, {"known": 2, "extra": 3}],
    });
    static FIELDS: Fields = Fields::new(
        "record",
        &[
            ("read", Rule::Read(T::String)),
            ("kept", Rule::Kept("kept as event data")),
            ("excluded", Rule::Excluded("not parsed")),
            ("items[].known", Rule::Read(T::String)),
        ],
    );
    records.fields("event", &value, &FIELDS);
    let counts = records.finish().unwrap();
    assert_eq!(counts.records, 0);
    assert!(counts.used.is_empty());
    assert_eq!(
        counts.unread_fields,
        std::collections::BTreeMap::from([
            ("event.items[].extra".into(), 2),
            ("event.excluded".into(), 1)
        ])
    );
}

#[test]
fn public_shape_kind_uses_declarations_not_wire_type_fields() {
    static FIELDS: Fields = Fields::new("unlisted_item", &[("type", Rule::Read(T::String))]).shape(
        &[],
        &[crate::fields::KnownKinds {
            path: "type",
            values: &["message"],
        }],
    );
    let mut records = Records::default();
    records.fields(
        "response_item/distinctive-private-kind",
        &json!({"type":"distinctive-private-kind"}),
        &FIELDS,
    );
    let got = records.finish().unwrap();
    let shape = &got.wire_shapes[&serde_json::to_string(&("unlisted_item", "/type")).unwrap()];
    assert_eq!(
        *shape,
        polylogue_model::WireShape {
            record_kind: "unlisted_item".into(),
            path: "/type".into(),
            types: [("string".to_owned(), 1)].into(),
            expected: vec!["null".into(), "string".into()],
            dynamic_map: false,
            known_kinds: vec!["message".into()],
            unknown_kind_count: 1,
            unused_count: 0,
            table: None,
            unknown_table_count: 0,
        }
    );
    assert!(
        !serde_json::to_string(&got.wire_shapes)
            .unwrap()
            .contains("distinctive-private-kind")
    );
}

#[test]
fn a_repeated_key_counts_its_earlier_value_as_unread() {
    let mut records = Records::default();
    records.record("message", &RecordOutcome::Used);
    records.repeated_key("message", "a.b");
    records.repeated_key("message", "a.b");
    let counts = records.finish().unwrap();
    assert_eq!(
        counts.unread_fields["message.a.b (repeated key; earlier value)"],
        2
    );
}

#[test]
fn heterogeneous_records_share_shapes_but_keep_their_own_unread_paths() {
    static DECLARED: Fields = Fields::new(
        "other",
        &[
            ("type", Rule::Read(T::String)),
            ("value", Rule::Read(T::StringOrNumber)),
            ("attrs", Rule::Kept("metadata")),
        ],
    )
    .shape(
        &["attrs"],
        &[crate::fields::KnownKinds {
            path: "type",
            values: &["known"],
        }],
    );
    let rows = [
        ("one", json!({"type":"new","value":null,"extra":[false,4]})),
        (
            "provider/known",
            json!({"type":"known","value":1,"extra":"unknown"}),
        ),
        (
            "two",
            json!({"type":"other","attrs":{"a":[1,null]},"extra":null}),
        ),
        ("one", json!({"type":"new","value":"ok","attrs":{"b":true}})),
        ("two", json!(false)),
        ("one", json!({"value":[],"~/*[]":{}})),
    ];
    let mut records = Records::default();
    records.set_wire_origin(Some("example"));
    for (kind, value) in &rows {
        records.fields(kind, value, &DECLARED);
    }
    assert_eq!(records.field_checks(), rows.len() as u64);
    let expected = records.finish().unwrap();
    assert_eq!(expected.unread_fields["one.extra[]"], 2);
    assert_eq!(expected.unread_fields["two.extra"], 1);
    let value = &expected.wire_shapes[r#"["example:other","/value"]"#];
    assert_eq!(
        value.types,
        [
            ("null".into(), 1),
            ("string".into(), 1),
            ("array".into(), 1)
        ]
        .into()
    );
    assert_eq!(
        expected.wire_shapes[r#"["example:other","/type"]"#].unknown_kind_count,
        3
    );
    assert_eq!(
        expected.wire_shapes[r#"["example:known","/value"]"#].types["number"],
        1
    );
    let mut reverse = Records::default();
    reverse.set_wire_origin(Some("example"));
    for (kind, value) in rows.iter().rev() {
        reverse.fields(kind, value, &DECLARED);
    }
    assert_eq!(reverse.finish().unwrap(), expected);
}

#[test]
fn shared_public_kinds_use_the_declaration_of_each_occurrence() {
    use crate::fields::KnownKinds;
    static FIRST: Fields = Fields::new("shared", &[("value", Rule::Read(T::Number))]).shape(
        &["map"],
        &[KnownKinds {
            path: "mode",
            values: &["a"],
        }],
    );
    static SECOND: Fields = Fields::new("shared", &[("value", Rule::Read(T::String))]).shape(
        &[],
        &[KnownKinds {
            path: "mode",
            values: &["b"],
        }],
    );

    let mut records = Records::default();
    // The first declaration to observe a path can differ from the first
    // declaration to observe the record kind.
    records.fields("first", &json!({"mode":"a","map":{"x":1}}), &FIRST);
    records.fields(
        "second",
        &json!({"mode":"b","map":{"y":2},"value":"ok"}),
        &SECOND,
    );
    records.fields("first", &json!({"mode":"b","value":3}), &FIRST);
    let counts = records.finish().unwrap();
    let shapes = counts.wire_shapes;
    assert_eq!(
        shapes[r#"["shared","/value"]"#].expected,
        ["null", "string"]
    );
    assert_eq!(shapes[r#"["shared","/mode"]"#].known_kinds, ["a"]);
    assert_eq!(shapes[r#"["shared","/mode"]"#].unknown_kind_count, 1);
    assert!(shapes[r#"["shared","/map"]"#].dynamic_map);
    assert_eq!(shapes[r#"["shared","/map/*"]"#].unused_count, 1);
    assert_eq!(shapes[r#"["shared","/map/y"]"#].unused_count, 1);
    assert_eq!(counts.unread_fields["first.map.x"], 1);
    assert_eq!(counts.unread_fields["second.map.y"], 1);
}

#[test]
fn table_and_origin_belong_to_each_observation() {
    let mut records = Records::default();
    for (origin, table) in [
        (Some("a"), "t"),
        (Some("b"), "t"),
        (None, "u"),
        (Some("a"), "t"),
        (None, "t"),
    ] {
        records.set_wire_origin(origin);
        records.unknown_table("row", table, &json!({"x":1}));
    }
    let counts = records.finish().unwrap();
    assert_eq!(counts.unread_fields["row.x"], 5);
    for (kind, table, count) in [
        ("a:row", "t", 2),
        ("b:row", "t", 1),
        ("row", "u", 1),
        ("row", "t", 1),
    ] {
        let shape =
            |path: &str| &counts.wire_shapes[&serde_json::to_string(&(kind, table, path)).unwrap()];
        assert_eq!(shape("").table.as_deref(), Some(table));
        assert_eq!(shape("").record_kind, kind);
        assert_eq!(shape("").unknown_table_count, count);
        assert_eq!(shape("/x").unknown_table_count, 0);
        assert_eq!(shape("/x").unused_count, count);
    }
}

#[test]
fn fallback_uses_only_events_and_declarations_from_the_current_record() {
    struct Lines;
    impl crate::Parser for Lines {
        type ParserState = usize;
        fn kind(&self, _: &Json) -> String {
            "item".into()
        }
        fn parse_record(
            &self,
            index: &mut usize,
            _: crate::Record<'_>,
            value: &Json,
            out: &mut crate::Output,
            records: &mut Records,
        ) -> RecordOutcome {
            *index += 1;
            let data = match *index {
                1 => value,
                2 => &value["payload"],
                3 => return RecordOutcome::Used,
                _ => {
                    records.fields("item", &value["payload"], &KNOWN);
                    return RecordOutcome::Used;
                }
            };
            out.push_event(serde_json::from_value(json!({"kind":"item","data":data})).unwrap());
            RecordOutcome::Used
        }
    }

    // Identical bytes can be kept whole, kept in part, unread, or explicitly
    // accounted for. Reusing a scope must still suppress fallback each time.
    let line = b"{\"type\":\"item\",\"payload\":{\"known\":1},\"extra\":true}\n";
    let mut index = 0;
    let step = crate::run(&Lines, &mut index, &line.repeat(5), 0).unwrap();
    assert_eq!(index, 5);
    assert_eq!(
        step.counts.unread_fields,
        BTreeMap::from([
            ("item.extra".into(), 2),
            ("item.payload.known".into(), 1),
            ("item.type".into(), 1),
        ])
    );
    let shapes = step.counts.wire_shapes;
    for kind in ["event", "event_payload", "unread"] {
        assert_eq!(shapes[&format!(r#"["{kind}",""]"#)].types["object"], 1);
    }
    assert_eq!(shapes[r#"["known","/known"]"#].types["number"], 2);
}
