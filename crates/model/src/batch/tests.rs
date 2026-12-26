use super::*;

#[test]
fn counts_must_add_up() {
    let mut a = RecordCounts {
        records: 3,
        ..RecordCounts::default()
    };
    a.add("user", &RecordOutcome::Used);
    a.add("progress", &RecordOutcome::skipped("tick"));
    assert_eq!(
        a.check(),
        Err(CountMismatch {
            records: 3,
            counted: 2
        })
    );
    a.add("?", &RecordOutcome::unreadable("malformed JSON"));
    assert_eq!(a.check(), Ok(()));
}

#[test]
fn merge_adds_every_map() {
    let mut a = RecordCounts {
        records: 1,
        ..RecordCounts::default()
    };
    a.add("user", &RecordOutcome::Used);
    let mut b = a.clone();
    b.unread("user", "x");
    a.merge(&b);
    assert_eq!(a.records, 2);
    assert_eq!(a.used["user"], 2);
    assert_eq!(a.unread_fields["user.x"], 1);
}

#[test]
fn order_key_sorts_by_input_then_offset() {
    let mut keys = [
        OrderKey {
            input: 2,
            offset: 0,
        },
        OrderKey {
            input: 1,
            offset: 90,
        },
        OrderKey {
            input: 1,
            offset: 10,
        },
    ];
    keys.sort();
    assert_eq!(
        keys[0],
        OrderKey {
            input: 1,
            offset: 10
        }
    );
    assert_eq!(
        keys[2],
        OrderKey {
            input: 2,
            offset: 0
        }
    );
}

#[test]
fn fields_survive_scratch_serialization_and_add_up() {
    let field = |json_type, last_end| UnexpectedField {
        record_kind: "record.kind".into(),
        table: None,
        path: "/a.b/[]/~1".into(),
        json_type,
        count: 2,
        unused: 1,
        unknown_kinds: 0,
        unknown_table: false,
        expected: vec![JsonType::Null],
        dynamic_map: true,
        known_kinds: vec!["message".into()],
        last_end,
    };
    let held = |held| HeldFields {
        record_kind: "record.kind".into(),
        table: None,
        declaration: r#"[["",[]],["/a",["null"]],["/b",[]]]"#.into(),
        held: vec![held],
    };
    let mut counts = RecordCounts {
        unexpected_fields: vec![field(JsonType::String, Some(9))],
        held_fields: vec![held(0b001)],
        ..RecordCounts::default()
    };
    let decoded: RecordCounts =
        serde_json::from_slice(&serde_json::to_vec(&counts).unwrap()).unwrap();
    assert_eq!(decoded, counts);
    counts.merge(&RecordCounts {
        unexpected_fields: vec![
            field(JsonType::String, Some(4)),
            field(JsonType::Number, None),
        ],
        held_fields: vec![held(0b100)],
        ..RecordCounts::default()
    });
    assert_eq!(
        counts.unexpected_fields,
        [
            field(JsonType::Number, None),
            UnexpectedField {
                count: 4,
                unused: 2,
                ..field(JsonType::String, Some(9))
            },
        ]
    );
    assert_eq!(counts.held_fields, [held(0b101)]);
}

/// Kinds serialize as their stored names; a row written before scoped IDs
/// existed (no `id_kind`, or `content`) reads as it did.
#[test]
fn id_kinds_keep_their_names_and_an_absent_kind_is_native() {
    for (kind, name) in [
        (IdKind::Native, "native"),
        (IdKind::Content, "content"),
        (IdKind::Scoped, "scoped"),
    ] {
        assert_eq!(serde_json::to_value(kind).unwrap(), serde_json::json!(name));
        assert_eq!(serde_json::from_value::<IdKind>(name.into()).unwrap(), kind);
    }
    #[derive(serde::Deserialize)]
    struct Written {
        #[serde(default)]
        id_kind: IdKind,
    }
    let old: Written = serde_json::from_str("{}").unwrap();
    assert_eq!(old.id_kind, IdKind::Native);
}

/// Producers and the writer spell a session's prefix the same way: content
/// names `<session>~`, scoped IDs `<length>:<session>#`; native IDs have none.
#[test]
fn session_prefixes_are_the_producers_spellings() {
    assert_eq!(
        IdKind::Content.session_prefix("p#1").as_deref(),
        Some("p#1~")
    );
    assert_eq!(
        IdKind::Scoped.session_prefix("p#1").as_deref(),
        Some("3:p#1#")
    );
    assert_eq!(IdKind::Native.session_prefix("p"), None);
}
