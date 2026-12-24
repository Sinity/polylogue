use super::*;

#[test]
fn query_identity_is_only_a_full_query_hash() {
    let hash = crate::BlobHash([0xab; 32]);
    assert_eq!(
        Reference::parse(&format!("query:{hash}"))
            .unwrap()
            .query_id(),
        Some(query_language::identity::QueryId(hash.0))
    );
    for reference in [
        "query:recent".to_owned(),
        "query:ab".to_owned(),
        format!("query:{}", hash.to_string().to_uppercase()),
        format!("query:{hash}(repo=morrow)"),
    ] {
        assert_eq!(
            Reference::parse(&reference).unwrap().query_id(),
            None,
            "{reference}"
        );
    }
}

/// A question hash or its prefix is 8 to 64 lowercase hexadecimal digits;
/// only the full 64 make a query identity.
#[test]
fn a_question_hash_is_eight_to_sixty_four_lowercase_hex_digits() {
    let full = "ab".repeat(32);
    for (text, shaped, identity) in [
        ("abcdef1", false, false),
        ("abcdef12", true, false),
        ("ABCDEF12", false, false),
        (&full[..], true, true),
        (&format!("{full}a")[..], false, false),
        (&full.to_uppercase()[..], false, false),
        ("abcdefg1", false, false),
    ] {
        assert_eq!(is_query_hash(text), shaped, "{text}");
        let reference = Reference::parse(&format!("query:{text}")).unwrap();
        assert_eq!(reference.query_id().is_some(), identity, "{text}");
    }
}

#[test]
fn reference_full_forms_round_trip_without_losing_source_names() {
    for text in [
        "session:codex:thread:opaque",
        "message:codex:message:opaque",
        "message:codex:first..codex:last",
        "block:codex:message#2",
        "tool:codex:thread#call:opaque",
        "document:codex:document",
        "event:origin:event:1",
        "run:019a2f20-1234-7000-8000-0123456789ab",
        "attachment:codex:message#2",
        "attachment:codex:message#2.1",
        "annotation:root",
        "annotation:root@revision",
        "alternate:root",
        "alternate:root@revision",
        "alternate:root@revision#3",
        "page:name",
        "page:root@revision",
        "role:reviewer",
        "role:root@revision",
        "query:abc123",
        "query:work(p=value,q=other)",
        "result:opaque",
        "result:opaque#0",
        "delivery:opaque:1",
        "file:src/file.rs@abc123",
        "file:docs/%40types/a%23b.md@4e1d2c9#L4-L8",
        "url:HTTPS://Example.test/%2f?a=b%25#Page",
        "repo:project",
        "cwd:/home/op/project",
        "url:https://example.test/a?q=1#part",
        "sinex:ev/019a2f20-1234-7000-8000-0123456789ab",
        "span:message:codex:message#b=0-4",
        "span:document:claude-ai:document#u16=1-5",
        "span:block:codex:message#2#c=0-3",
        "span:tool:codex:session#call#u16=1-3",
        "span:annotation:root@revision#u16=0-5",
        "span:alternate:root@revision#3#b=0-4",
    ] {
        let reference = Reference::parse(text).unwrap_or_else(|error| panic!("{text}: {error}"));
        assert_eq!(reference.to_string(), text);
        assert_eq!(
            serde_json::from_str::<Reference>(&serde_json::to_string(&reference).unwrap()).unwrap(),
            reference
        );
    }
}
#[test]
fn ids_holding_separators_print_escaped_and_parse_back() {
    let message = |text| crate::MessageId::parse(text).unwrap();
    let session = |text| SessionId::parse(text).unwrap();
    let exact = |root: &str, revision: &str| RevisionReference::exact(root.into(), revision.into());
    // An AI Studio call ID repeats its message's native, which holds `#`.
    let ai_studio_call = "5:notes#id:3:c1a:code1";
    for (reference, printed) in [
        (
            Reference::Message(message("codex:019d0f2a-0005")),
            "message:codex:019d0f2a-0005",
        ),
        (
            Reference::Message(message("claude-code:s1~user-0123456789abcdef")),
            "message:claude-code:s1~user-0123456789abcdef",
        ),
        (
            Reference::ToolCall(session("ai-studio:notes"), ai_studio_call.into()),
            "tool:ai-studio:notes#5:notes#id:3:c1a:code1",
        ),
        (
            Reference::ToolCall(session("ai-studio:a#b"), "c#d".into()),
            "tool:ai-studio:a%23b#c#d",
        ),
        (
            Reference::Session(session("ai-studio:a#b@c..d")),
            "session:ai-studio:a#b@c..d",
        ),
        (
            Reference::Message(message("cursor:/home/op/a..b")),
            "message:cursor:/home/op/a%2E.b",
        ),
        (
            Reference::MessageRange {
                first: message("codex:a."),
                last: message("codex:b...c"),
            },
            "message:codex:a%2E..codex:b%2E%2E.c",
        ),
        (
            Reference::Message(message("codex:50%41 and 7%")),
            "message:codex:50%2541 and 7%",
        ),
        (
            Reference::Block {
                message: message("openai-chat:conv#3"),
                n: 0,
            },
            "block:openai-chat:conv#3#0",
        ),
        (
            Reference::Annotation(exact("request@1", "request@1.2")),
            "annotation:request%401@request@1.2",
        ),
        (
            Reference::Alternate {
                revision: exact("r#1", "v#2"),
                part: Some(3),
            },
            "alternate:r%231@v%232#3",
        ),
        (
            Reference::Query {
                key: "by-repo".into(),
                parameters: vec![("repo".into(), "a,b(c)=d".into())],
            },
            "query:by-repo(repo=a%2Cb(c)=d)",
        ),
        (
            Reference::Result {
                id: "kept#2".into(),
                row: Some(0),
            },
            "result:kept%232#0",
        ),
        (
            Reference::File {
                path: "docs/@types/a#b.md".into(),
                commit: "4e1d2c9".into(),
            },
            "file:docs/%40types/a%23b.md@4e1d2c9",
        ),
        (
            Reference::Span {
                container: Box::new(Reference::ToolCall(
                    session("ai-studio:notes"),
                    ai_studio_call.into(),
                )),
                unit: SpanUnit::Utf16,
                start: 0,
                end: 4,
            },
            "span:tool:ai-studio:notes#5:notes#id:3:c1a:code1#u16=0-4",
        ),
    ] {
        assert_eq!(reference.to_string(), printed);
        assert_eq!(Reference::parse(printed), Ok(reference), "{printed}");
    }
}

#[test]
fn escapes_read_in_either_case_and_must_decode_to_text() {
    assert_eq!(
        Reference::parse("tool:x:a%23b%2ec#c").unwrap(),
        Reference::ToolCall(SessionId::parse("x:a#b.c").unwrap(), "c".into())
    );
    assert_eq!(
        Reference::parse("result:%FF"),
        Err(ReferenceError::Invalid(
            "result:%FF".into(),
            "escapes do not decode to UTF-8 text"
        ))
    );
}

#[test]
fn malformed_references_are_typed_errors() {
    const SPAN_CONTAINER: &str = "span container must be a message, document, block, tool call, exact annotation or exact alternate part";
    let invalid = |text: &str, why| ReferenceError::Invalid(text.into(), why);
    let incomplete = |text: &str| ReferenceError::Incomplete(text.into());
    for (text, expected) in [
        ("work:7", ReferenceError::UnknownKind("work:7".into())),
        ("note:old", ReferenceError::UnknownKind("note:old".into())),
        (
            "alternate:root#-1",
            invalid("alternate:root#-1", "expected a nonnegative integer"),
        ),
        ("alternate:root@", incomplete("alternate:root@")),
        ("role:", incomplete("role:")),
        ("role:root@", incomplete("role:root@")),
        (
            "result:id#x",
            invalid("result:id#x", "expected a nonnegative integer"),
        ),
        (
            "block:codex:m#18446744073709551616",
            invalid(
                "block:codex:m#18446744073709551616",
                "integer is out of range",
            ),
        ),
        (
            "span:session:codex:s#b=0-2",
            invalid("span:session:codex:s#b=0-2", SPAN_CONTAINER),
        ),
        (
            "span:annotation:root#b=0-2",
            invalid("span:annotation:root#b=0-2", SPAN_CONTAINER),
        ),
        (
            "span:alternate:root@revision#b=0-2",
            invalid("span:alternate:root@revision#b=0-2", SPAN_CONTAINER),
        ),
        (
            "span:message:codex:m#b=5-1",
            invalid("span:message:codex:m#b=5-1", "span end precedes its start"),
        ),
        (
            "span:message:codex:m#bytes=1-2",
            invalid("span:message:codex:m#bytes=1-2", "unknown span unit"),
        ),
        ("file:path", incomplete("file:path")),
        (
            "url:/relative",
            invalid("url:/relative", "URL must be absolute"),
        ),
        (
            "query:name(p=1,p=2)",
            invalid("query:name(p=1,p=2)", "query parameter is repeated"),
        ),
    ] {
        assert_eq!(Reference::parse(text), Err(expected), "{text}");
    }
}

#[test]
fn nested_spans_are_refused_before_the_inner_address_is_read() {
    let outer = format!(
        "{}message:codex:m{}",
        "span:".repeat(20_000),
        "#b=0-1".repeat(20_000)
    );
    assert!(matches!(
        Reference::parse(&outer),
        Err(ReferenceError::Invalid(text, reason))
            if text == outer && reason.starts_with("span container must be")
    ));
}

#[test]
fn a_stored_result_suffix_is_part_of_its_opaque_identity() {
    let text = "result:kept%23id.matches";
    let reference = Reference::parse(text).unwrap();
    assert_eq!(
        reference,
        Reference::Result {
            id: "kept#id.matches".into(),
            row: None
        }
    );
    assert_eq!(reference.to_string(), text);
    assert_eq!(reference.selection_text(), r#"result:"kept#id.matches""#);
}

#[test]
fn containers_preserve_identity_without_guessing_message_sessions() {
    let parse = |text| Reference::parse(text).unwrap();
    let mut reference = parse("span:block:codex:message#9#u16=0-2");
    for expected in ["block:codex:message#9", "message:codex:message"] {
        reference = reference.container().unwrap();
        assert_eq!(reference, parse(expected));
    }
    assert_eq!(reference.container(), None);
    for (child, parent) in [
        (
            "span:document:claude-ai:document#b=1-2",
            "document:claude-ai:document",
        ),
        ("alternate:root@revision#3", "alternate:root@revision"),
        ("result:kept#0", "result:kept"),
        ("tool:codex:session#call", "session:codex:session"),
    ] {
        assert_eq!(parse(child).container(), Some(parse(parent)));
    }
    assert_eq!(parse("annotation:root@revision").container(), None);
}

#[test]
fn run_references_name_one_run_id() {
    let id = RunId::parse("019a2f20-1234-7000-8000-0123456789ab").unwrap();
    let reference = Reference::parse(&format!("run:{id}")).unwrap();
    assert_eq!(reference, Reference::Run(id));
    assert_eq!(reference.session(), None);
    for text in [
        "run:",
        "run:codex:session",
        "run:caller-key",
        "run:019a2f201234700080000123456789ab",
        "run:019A2F20-1234-7000-8000-0123456789AB",
        "run:019a2f20-1234-7000-8000-0123456789ab#0",
    ] {
        assert!(
            matches!(
                Reference::parse(text),
                Err(ReferenceError::Id(_, IdError::BadRun(_)))
            ),
            "{text}"
        );
    }
}

#[test]
fn authored_link_reference_forms_preserve_their_opaque_source_names() {
    for text in [
        "session:claude-code:abc",
        "message:codex:m:1",
        "tool:claude-code:abc#toolu_01",
        "result:018f",
        "annotation:018f.1",
        "repo:polylogue",
        "cwd:/workspace/project",
    ] {
        assert_eq!(Reference::parse(text).unwrap().to_string(), text);
    }
    assert!(matches!(
        Reference::parse("session"),
        Err(ReferenceError::NoKind(_))
    ));
    assert!(matches!(
        Reference::parse("tool:claude-code:abc"),
        Err(ReferenceError::Incomplete(_))
    ));
}

#[test]
fn accepted_request_reference_preserves_the_existing_opaque_identity() {
    for id in [
        "accepted-request",
        "a:b@revision#part..suffix",
        " spaces remain opaque ",
        "\0",
    ] {
        let text = format!("request:{id}");
        let reference = Reference::parse(&text).unwrap();
        assert_eq!(reference, Reference::Request(id.into()));
        assert_eq!(reference.to_string(), text);
        assert_eq!(
            serde_json::from_str::<Reference>(&serde_json::to_string(&reference).unwrap()).unwrap(),
            reference
        );
        assert_eq!(reference.container(), None);
    }
    assert_eq!(
        Reference::parse("request:"),
        Err(ReferenceError::Incomplete("request:".into()))
    );
}

#[test]
fn sinex_global_reference_round_trips() {
    for text in [
        "sinex:record/machine/origin/type/0",
        "sinex:key/opaque%23key",
        "sinex:future-kind/opaque:identity",
    ] {
        let reference = Reference::parse(text).unwrap();
        let Reference::Sinex(object) = &reference else {
            panic!("not a Sinex object")
        };
        assert_eq!(object.product(), references::Product::Sinex);
        assert_eq!(reference.to_string(), text);
        assert_eq!(
            serde_json::to_string(&reference).unwrap(),
            serde_json::to_string(text).unwrap()
        );
        assert_eq!(
            serde_json::from_str::<Reference>(&serde_json::to_string(text).unwrap()).unwrap(),
            reference
        );
    }
}

#[test]
fn sinex_local_form_refused_with_global() {
    for kind in SINEX_LOCAL_KINDS {
        let text = format!("{kind}:opaque");
        assert_eq!(
            Reference::parse(&text).unwrap_err(),
            ReferenceError::SinexLocal {
                text: text.clone(),
                global: format!("sinex:{kind}/opaque")
            },
        );
        assert_eq!(
            Reference::parse(&text).unwrap_err().to_string(),
            format!("{text} is a Sinex reference; write sinex:{kind}/opaque")
        );
    }
}

#[test]
fn sinex_reference_with_selector_refused() {
    for text in [
        "sinex:ev/opaque#c=0-4",
        "sinex:ev/opaque@revision",
        "sinex:ev/",
        "sinex:ev",
    ] {
        assert!(
            matches!(Reference::parse(text), Err(ReferenceError::Invalid(_, _))),
            "{text}"
        );
    }
}

#[test]
fn sinex_read_names_its_reader() {
    let reference = Reference::parse("sinex:ev/opaque").unwrap();
    let error = crate::read::ReadTarget::try_from(reference).unwrap_err();
    assert_eq!(error.reference, "sinex:ev/opaque");
    assert_eq!(
        error.reason,
        "reading a Sinex object needs the Sinex reader"
    );
}

#[test]
fn unknown_reference_prefix_is_refused() {
    let text = "sx:ev/opaque";
    assert_eq!(
        Reference::parse(text),
        Err(ReferenceError::UnknownKind(text.into()))
    );
}

#[test]
fn authored_references_round_trip_through_text_and_serde() {
    for text in [
        "annotation:root",
        "annotation:root@revision",
        "alternate:root@revision#2",
        "span:annotation:root@revision#c=0-3",
        "span:alternate:root@revision#2#b=0-3",
        "url:https://example.test/annotation:kept",
    ] {
        let reference = Reference::parse(text).unwrap();
        assert_eq!(reference.to_string(), text);
        assert_eq!(
            serde_json::to_value(&reference).unwrap(),
            serde_json::json!(text)
        );
        assert_eq!(
            serde_json::from_value::<Reference>(serde_json::json!(text)).unwrap(),
            reference
        );
    }
}

#[test]
fn read_targets_refuse_what_has_no_selected_row_reading() {
    use crate::read::ReadTarget;
    let session = || crate::SessionId::parse("test:one").unwrap();
    let message = || crate::MessageId::parse("test:one:m1").unwrap();
    for (text, expected) in [
        ("session:test:one", ReadTarget::Session(session())),
        ("message:test:one:m1", ReadTarget::Message(message())),
        (
            "block:test:one:m1#0",
            ReadTarget::Block {
                message: message(),
                n: 0,
            },
        ),
        (
            "annotation:root@revision",
            ReadTarget::Annotation {
                root: "root".into(),
                revision: "revision".into(),
            },
        ),
    ] {
        assert_eq!(
            ReadTarget::try_from(Reference::parse(text).unwrap()),
            Ok(expected),
            "{text}"
        );
    }
    for (text, reason) in [
        (
            "annotation:root",
            "an annotation family is read through its current revision",
        ),
        (
            "span:block:test:one:m1#0#u16=0-2",
            "a span addresses text inside a record; read its container",
        ),
        ("tool:test:one#call", "it has no selected-row reading"),
    ] {
        let refused = ReadTarget::try_from(Reference::parse(text).unwrap()).unwrap_err();
        assert_eq!(refused.reason, reason, "{text}");
    }
}

mod round_trip {
    use super::*;
    use proptest::prelude::*;

    /// IDs over every character an origin's IDs hold, and the shapes the
    /// parsers in `crates/sources` write.
    fn native() -> impl Strategy<Value = String> {
        prop_oneof![
            "[a-z0-9:#@.~%(),=/ _é-]{1,16}",
            "[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}",
            // AI Studio: `<len>:<prompt>#<kind>:<len>:<value>`, calls add `:code<n>`.
            ("[a-z #@.]{1,8}", "[a-z0-9#:.]{0,8}", 0u8..4).prop_map(|(prompt, value, n)| {
                format!(
                    "{}:{prompt}#id:{}:{value}:code{n}",
                    prompt.len(),
                    value.len()
                )
            }),
            // Content names and copies: `<session>~<role>-<hash>`, `~<hash>-<n>`.
            ("[a-z0-9.]{0,8}", "[0-9a-f]{16}")
                .prop_map(|(head, hash)| format!("{head}~user-{hash}")),
            ("[0-9a-f]{16}", 0u8..9).prop_map(|(hash, n)| format!("~{hash}-{n}@{n}")),
            // Paths and `<conversation>#<n>`.
            "(/[a-z.]{1,6}){1,4}(\\.\\.)?",
            ("[a-z0-9-]{4,12}", 0u8..9).prop_map(|(conversation, n)| format!("{conversation}#{n}")),
        ]
    }

    fn origin() -> impl Strategy<Value = crate::Origin> {
        "[a-z][a-z0-9-]{0,10}".prop_map(|name| crate::Origin::new(&name).unwrap())
    }

    fn session() -> impl Strategy<Value = SessionId> {
        (origin(), native()).prop_map(|(origin, native)| {
            SessionId::new(origin, crate::NativeId::new(&native).unwrap())
        })
    }

    fn message() -> impl Strategy<Value = crate::MessageId> {
        (origin(), native()).prop_map(|(origin, native)| {
            crate::MessageId::new(origin, crate::NativeId::new(&native).unwrap())
        })
    }

    fn revision() -> impl Strategy<Value = RevisionReference> {
        (native(), proptest::option::of(native()))
            .prop_map(|(root, revision)| RevisionReference { root, revision })
    }

    fn exact() -> impl Strategy<Value = RevisionReference> {
        (native(), native()).prop_map(|(root, revision)| RevisionReference::exact(root, revision))
    }

    fn container() -> impl Strategy<Value = Reference> {
        prop_oneof![
            message().prop_map(Reference::Message),
            (origin(), native()).prop_map(|(origin, native)| Reference::Document(DocumentId::new(
                origin,
                crate::NativeId::new(&native).unwrap()
            ))),
            (message(), any::<u64>()).prop_map(|(message, n)| Reference::Block { message, n }),
            (session(), native()).prop_map(|(session, call)| Reference::ToolCall(session, call)),
            exact().prop_map(Reference::Annotation),
            (exact(), any::<u64>()).prop_map(|(revision, n)| Reference::Alternate {
                revision,
                part: Some(n),
            }),
        ]
    }

    fn reference() -> impl Strategy<Value = Reference> {
        let parameters = proptest::collection::btree_map(native(), native(), 0..3)
            .prop_map(|map| map.into_iter().collect::<Vec<_>>());
        prop_oneof![
            session().prop_map(Reference::Session),
            message().prop_map(Reference::Message),
            (message(), message())
                .prop_map(|(first, last)| Reference::MessageRange { first, last }),
            container(),
            native().prop_map(Reference::Event),
            "[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
                .prop_map(|id| Reference::Run(RunId::parse(&id).unwrap())),
            native().prop_map(Reference::Request),
            (message(), any::<u64>(), any::<u64>()).prop_map(|(message, block, attachment)| {
                Reference::Attachment {
                    message,
                    block,
                    attachment,
                }
            }),
            revision().prop_map(Reference::Annotation),
            (revision(), proptest::option::of(any::<u64>()))
                .prop_map(|(revision, part)| Reference::Alternate { revision, part }),
            revision().prop_map(Reference::Page),
            revision().prop_map(Reference::Role),
            revision().prop_map(Reference::Study),
            (native(), parameters)
                .prop_map(|(key, parameters)| Reference::Query { key, parameters }),
            (native(), proptest::option::of(any::<u64>()))
                .prop_map(|(id, row)| Reference::Result { id, row }),
            native().prop_map(Reference::Delivery),
            (native(), native()).prop_map(|(path, commit)| Reference::File { path, commit }),
            native().prop_map(Reference::Repo),
            native().prop_map(Reference::Cwd),
            native().prop_map(|tail| Reference::Url(format!("https://example.test/{tail}"))),
            (
                container(),
                prop_oneof![
                    Just(SpanUnit::Bytes),
                    Just(SpanUnit::CodePoints),
                    Just(SpanUnit::Utf16)
                ],
                any::<u64>(),
                any::<u64>()
            )
                .prop_map(|(container, unit, a, b)| Reference::Span {
                    container: Box::new(container),
                    unit,
                    start: a.min(b),
                    end: a.max(b),
                }),
        ]
    }

    proptest! {
        #![proptest_config(ProptestConfig { cases: 4096, ..ProptestConfig::default() })]

        /// docs/references.md#escapes: a printed reference parses back to
        /// itself for any ID, in every form.
        #[test]
        fn reference_round_trips(reference in reference()) {
            let printed = reference.to_string();
            prop_assert_eq!(Reference::parse(&printed), Ok(reference), "{}", printed);
        }
    }
}
