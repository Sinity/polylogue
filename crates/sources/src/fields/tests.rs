use super::*;
use crate::fields::ExpectedType as T;
use serde_json::json;

struct Observed {
    unused: Vec<String>,
    unexpected: Vec<UnexpectedField>,
    held: Vec<String>,
}

impl Observed {
    /// The unexpected values at `path`, as (type, count).
    fn at(&self, path: &str) -> Vec<(JsonType, u64)> {
        self.unexpected
            .iter()
            .filter(|field| field.path == path)
            .map(|field| (field.json_type, field.count))
            .collect()
    }
}

/// One record's unused leaves, its unexpected values and the declared paths
/// it held.
fn inspect(value: &Json, fields: &Fields) -> Observed {
    let mut found = Found::default();
    let mut unused = Vec::new();
    let source = Source {
        end: None,
        unknown_table: false,
    };
    found.walk(value, fields, source, |path| unused.push(path.to_owned()));
    unused.sort();
    let mut counts = RecordCounts::default();
    found.finish(fields, "record", None, &mut counts);
    let held = &counts.held_fields[0];
    Observed {
        unused,
        unexpected: counts.unexpected_fields,
        held: crate::records::tests::held_paths(held),
    }
}

#[test]
fn unused_leaf_counted_below_declared_containers_and_unknown_arrays() {
    static FIELDS: Fields = Fields::new(
        "record",
        &[
            ("message", Rule::Read(T::Object)),
            ("message.content", Rule::Read(T::StringOrArray)),
            ("message.content[].text", Rule::Read(T::String)),
            ("saved", Rule::Kept("copied into row attrs")),
            ("ignored", Rule::Excluded("known but not indexed")),
        ],
    );
    assert_eq!(
        inspect(
            &json!({
                "message":{"content":[{"text":"a","future":{"x":1}},{"text":"b","future":{"x":2}}]},
                "saved":{"nested":[1,2]},"ignored":{"reason":true},"unknown":[[3],{"leaf":4}]
            }),
            &FIELDS
        )
        .unused,
        [
            "ignored.reason",
            "message.content[].future.x",
            "message.content[].future.x",
            "unknown[].leaf",
            "unknown[][]"
        ]
    );
}

#[test]
fn kept_attributes_copy_wire_values_not_unknown_siblings() {
    static FIELDS: Fields = Fields::new(
        "record",
        &[("message.meta", Rule::Kept("provider metadata"))],
    );
    let source = json!({"message":{"meta":{"nested":[{"text":"given"}]},"other":{"x":1}}});
    assert_eq!(
        attributes(&source, &FIELDS),
        serde_json::from_value::<serde_json::Map<String, Json>>(
            json!({"message.meta":{"nested":[{"text":"given"}]}})
        )
        .unwrap()
    );
    assert_eq!(inspect(&source, &FIELDS).unused, ["message.other.x"]);
}

#[test]
fn kept_pointer_paths_decode_escaped_names() {
    static FIELDS: Fields = Fields::new("record", &[("/a~1b/~3", Rule::Kept("odd names"))]);
    let source = json!({"a/b":{"[]":1},"other":2});
    assert_eq!(
        attributes(&source, &FIELDS),
        serde_json::from_value::<serde_json::Map<String, Json>>(json!({"/a~1b/~3":1})).unwrap()
    );
}

#[test]
fn header_empties_listed_containers_and_keeps_everything_else() {
    assert_eq!(
        header(
            &json!({"a":{"x":1},"rows":[{"t":1}],"n":2,"scalar":3,"other":{"y":1}}),
            &["a", "rows", "scalar"]
        ),
        json!({"a":{},"rows":[],"n":2,"scalar":3,"other":{"y":1}})
    );
    assert_eq!(header(&json!([1]), &["a"]), json!([1]));
}

#[test]
fn empty_containers_and_null_are_values_at_their_own_paths() {
    static FIELDS: Fields = Fields::new("record", &[("read", Rule::Read(T::String))]);
    assert_eq!(
        inspect(&json!({"a":[],"b":{},"c":null,"read":[]}), &FIELDS).unused,
        ["a", "b", "c"]
    );
}

#[test]
fn only_what_the_declaration_does_not_expect_is_counted() {
    static FIELDS: Fields = Fields::new(
        "test_record",
        &[
            ("type", Rule::Read(T::String)),
            ("items", Rule::Read(T::Array)),
            ("items[]", Rule::Read(T::Object)),
            ("items[].n", Rule::Read(T::Number)),
            ("absent", Rule::Read(T::Number)),
            ("map", Rule::Kept("complete map in attrs")),
        ],
    )
    .shape(
        &["map"],
        &[KnownKinds {
            path: "type",
            values: &["message"],
        }],
    );
    let observed = inspect(
        &json!({"type":"message","items":[{"n":1},{"n":"distinctive-secret"},{"n":null}],"map":{"first":true}}),
        &FIELDS,
    );
    let [field] = &observed.unexpected[..] else {
        panic!("{:?}", observed.unexpected)
    };
    assert_eq!(field.path, "/items/[]/n");
    assert_eq!((field.json_type, field.count), (JsonType::String, 1));
    assert_eq!(field.expected, [JsonType::Null, JsonType::Number]);
    assert_eq!(
        observed.held,
        ["", "/type", "/items", "/items/[]", "/items/[]/n", "/map"]
    );
}

#[test]
fn observed_paths_distinguish_literal_keys_arrays_and_nested_fields() {
    static EMPTY: Fields = Fields::new("empty", &[]);
    let observed = inspect(
        &json!({"a.b":1,"a":{"b":2},"[]":3,"*":4,"/":5,"~":6,"list":[7]}),
        &EMPTY,
    );
    assert_eq!(
        observed
            .unexpected
            .iter()
            .map(|field| field.path.as_str())
            .collect::<Vec<_>>(),
        [
            "/a", "/a.b", "/a/b", "/list", "/list/[]", "/~0", "/~1", "/~2", "/~3"
        ]
    );
}

#[test]
fn literal_keys_do_not_impersonate_declared_nested_or_array_paths() {
    static FIELDS: Fields = Fields::new(
        "record",
        &[
            ("a.b", Rule::Read(T::Number)),
            ("list[].n", Rule::Read(T::Number)),
        ],
    );
    let source = json!({"a.b":1,"a":{"b":2},"list[].n":3,"list":[{"n":4}]});
    assert_eq!(inspect(&source, &FIELDS).unused, ["a.b", "list[].n"]);
    let observed = inspect(&source, &FIELDS);
    assert_eq!(observed.at("/a.b"), [(JsonType::Number, 1)]);
    assert_eq!(observed.at("/a/b"), []);
}

/// Whatever a value holds that the parser takes whole is expected, except
/// where the declaration names something in it.
#[test]
fn keys_in_a_value_taken_whole_are_expected() {
    static FIELDS: Fields = Fields::new(
        "record",
        &[
            ("saved", Rule::Kept("raw attributes")),
            ("saved.id", Rule::Read(T::String)),
            ("ignored", Rule::Excluded("not indexed")),
            ("calls", Rule::Read(T::Array)),
            ("calls[]", Rule::Read(T::Object)),
            ("calls[].input", Rule::ReadWhole("the call's input")),
        ],
    )
    .shape(&["map"], &[]);
    let got = inspect(
        &json!({
            "saved":{"new_field":{"deep":[1]},"id":7},
            "ignored":{"new_field":true},
            "calls":[{"input":{"command":"ls"},"new_field":{}}],
            "map":{"id":{"n":2}},
        }),
        &FIELDS,
    );
    let found: Vec<_> = got
        .unexpected
        .iter()
        .map(|field| (field.path.as_str(), field.unused, field.expected.is_empty()))
        .collect();
    assert_eq!(
        found,
        [
            ("/calls/[]/new_field", 1, true),
            ("/ignored/new_field", 1, true),
            ("/map/*/n", 1, false),
            ("/saved/id", 0, false),
        ]
    );
}

#[test]
fn new_kind_is_counted_without_keeping_its_scalar_value() {
    static FIELDS: Fields = Fields::new("test_record", &[("type", Rule::Read(T::String))]).shape(
        &[],
        &[KnownKinds {
            path: "type",
            values: &["message"],
        }],
    );
    let got = inspect(&json!({"type":"distinctive-new-kind"}), &FIELDS);
    assert_eq!(got.at("/type"), [(JsonType::String, 1)]);
    assert_eq!(got.unexpected[0].unknown_kinds, 1);
    assert_eq!(got.unexpected[0].known_kinds, ["message"]);
    assert!(
        !serde_json::to_string(&got.unexpected)
            .unwrap()
            .contains("distinctive-new-kind")
    );
}

#[test]
fn typed_dynamic_members_override_open_map_expectations() {
    static FIELDS: Fields = Fields::new(
        "record",
        &[
            ("mapping", Rule::Kept("native key map")),
            ("mapping.*.role", Rule::Read(T::String)),
            ("/literal/~2", Rule::Read(T::Number)),
        ],
    )
    .shape(&["mapping"], &[]);
    let got = inspect(
        &json!({"mapping":{"first":{"role":"assistant"},"second":{"role":1}},"literal":{"*":2}}),
        &FIELDS,
    );
    assert_eq!(got.at("/mapping/*/role"), [(JsonType::Number, 1)]);
    assert_eq!(got.at("/literal/~2"), []);
    assert!(got.held.contains(&"/literal/~2".to_owned()));
}

#[test]
fn kept_declarations_with_array_paths_are_refused_or_resolved() {
    // A kept path names one attribute value; one under an array element or a
    // map wildcard names many and is refused.
    for path in [
        "content[].citations",
        "turns[]",
        "map.*.value",
        "/a/[]/b",
        "*",
    ] {
        assert_eq!(
            check(&[(path, Rule::Kept("many values"))]),
            Err(
                "a kept field path holds `[]` or `*`; declare it ReadWhole where the parser stores it"
            ),
            "{path}"
        );
        assert_eq!(check(&[(path, Rule::ReadWhole("many values"))]), Ok(()));
    }
    // The same values read whole by the element's parser are accepted, and
    // literal names that only contain the characters are one value each.
    for (path, rule) in [
        (
            "content[].citations",
            Rule::ReadWhole("in the block's attributes"),
        ),
        ("/a~3b/~2", Rule::Kept("escaped literal names")),
        ("a*b", Rule::Kept("a name holding an asterisk")),
    ] {
        assert_eq!(check(&[(path, rule)]), Ok(()), "{path}");
    }
    // A value read whole accounts for its descendants, and is not an attribute.
    static FIELDS: Fields = Fields::new(
        "record",
        &[
            ("content", Rule::Read(T::Array)),
            (
                "content[].input",
                Rule::ReadWhole("tool input in the call block"),
            ),
            ("meta", Rule::Kept("provider metadata")),
        ],
    );
    let source = json!({"content":[{"input":{"cmd":["ls"]}}],"meta":{"k":1}});
    assert!(inspect(&source, &FIELDS).unused.is_empty());
    assert_eq!(
        attributes(&source, &FIELDS),
        serde_json::from_value::<serde_json::Map<String, Json>>(json!({"meta":{"k":1}})).unwrap()
    );
}

/// Restating what an earlier declaration stored gives what comparing the
/// records with the new one gives, for every record a chain can hold.
#[test]
fn restated_fields_equal_those_of_reading_the_records_again() {
    const KINDS: &[KnownKinds] = &[KnownKinds {
        path: "item.type",
        values: &["UserMessage"],
    }];
    static BEFORE: Fields = Fields::new(
        "record",
        &[
            ("thread", Rule::Excluded("the header names it")),
            ("turn", Rule::Read(T::String)),
            ("item.type", Rule::Read(T::String)),
            ("item.input", Rule::Kept("copied into row attrs")),
        ],
    )
    .shape(&[], KINDS);
    static NOW: Fields = Fields::new(
        "record",
        &[
            ("thread", Rule::Read(T::String)),
            ("item.client", Rule::Read(T::String)),
            ("item.content", Rule::Read(T::Array)),
            ("item.content[].text", Rule::Read(T::String)),
            ("turn", Rule::Read(T::String)),
            ("item.type", Rule::Read(T::String)),
            ("item.input", Rule::Kept("copied into row attrs")),
        ],
    )
    .shape(&[], KINDS);
    let read = |records: &[Json], fields: &Fields| {
        let mut found = Found::default();
        for (end, record) in records.iter().enumerate() {
            let source = Source {
                end: Some(end as u64),
                unknown_table: false,
            };
            found.walk(record, fields, source, |_| {});
        }
        let mut counts = RecordCounts::default();
        found.finish(fields, "record", None, &mut counts);
        counts
            .unexpected_fields
            .sort_by_key(|field| (field.path.clone(), field.json_type));
        (counts.held_fields.remove(0), counts.unexpected_fields)
    };
    let records = [
        json!({"thread":"a","turn":"b","item":{"type":"UserMessage","client":"c",
            "content":[{"text":"d","marks":[]},{"text":4,"marks":[{"x":1}]}]}}),
        json!({"thread":null,"item":{"type":"Other","client":null,"content":[]}}),
        json!({"turn":1,"item":{"type":"UserMessage","input":{"kept":[1]},"content":"whole"}}),
        json!({"thread":7,"new":{"deep":true}}),
        json!({"item":{"content":[["nested"],"plain"]}}),
        json!({}),
    ];
    for chosen in 1_u32..1 << records.len() {
        let some: Vec<Json> = records
            .iter()
            .enumerate()
            .filter(|(at, _)| chosen & (1 << at) != 0)
            .map(|(_, record)| record.clone())
            .collect();
        let (held, unexpected) = read(&some, &BEFORE);
        let (held, mut unexpected) = NOW.restate(&held, unexpected).expect("only reads more");
        unexpected.sort_by_key(|field| (field.path.clone(), field.json_type));
        assert_eq!((held, unexpected), read(&some, &NOW), "{some:?}");
    }
    // What an excluded container held besides its leaves is not stored, and
    // a declaration that reads less cannot be told from the stored facts.
    let (held, unexpected) = read(&[json!({"thread":{"id":"a"}})], &BEFORE);
    assert_eq!(NOW.restate(&held, unexpected), None);
    let (held, unexpected) = read(&records, &NOW);
    assert_eq!(BEFORE.restate(&held, unexpected), None);
}

/// A field only the new declaration keeps whole: records without it are
/// restated, and a record that held it has to be read again.
#[test]
fn a_newly_kept_field_is_restated_only_where_no_record_held_it() {
    static BEFORE: Fields = Fields::new(
        "record",
        &[
            ("event", Rule::Read(T::String)),
            ("payload", Rule::Kept("kept whole")),
        ],
    );
    static NOW: Fields = Fields::new(
        "record",
        &[
            ("event", Rule::Read(T::String)),
            ("usage", Rule::Kept("counters")),
            ("payload", Rule::Kept("kept whole")),
        ],
    );
    static INSIDE: Fields = Fields::new(
        "record",
        &[
            ("event", Rule::Read(T::String)),
            ("payload", Rule::Kept("kept whole")),
            ("payload.usage", Rule::Kept("counters")),
        ],
    );
    let read = |record: Json, fields: &Fields| {
        let mut found = Found::default();
        let source = Source {
            end: Some(1),
            unknown_table: false,
        };
        found.walk(&record, fields, source, |_| {});
        let mut counts = RecordCounts::default();
        found.finish(fields, "record", None, &mut counts);
        (counts.held_fields.remove(0), counts.unexpected_fields)
    };
    let without = || json!({"event":"a","payload":{"usage":1},"new":[2]});
    let (held, unexpected) = read(without(), &BEFORE);
    assert_eq!(
        NOW.restate(&held, unexpected.clone()),
        Some(read(without(), &NOW))
    );
    // Whether a value kept whole held it is not stored.
    assert_eq!(INSIDE.restate(&held, unexpected), None);
    for usage in [json!(null), json!({}), json!([]), json!({"read":4096})] {
        let (held, unexpected) = read(json!({"event":"a","usage":usage}), &BEFORE);
        assert_eq!(NOW.restate(&held, unexpected), None, "{usage}");
    }
}
