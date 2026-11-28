use super::*;

#[test]
fn saved_denominator_is_a_query_hash_not_a_name() {
    let mut value = serde_json::json!({"text":"sessions","hash":BlobHash([2;32]),"denominator":format!("query:{}",BlobHash([3;32]))});
    value["predecessor"] = serde_json::json!({"denominator":format!("query:{}",BlobHash([3;32]))});
    assert_eq!(
        decode(
            super::super::AnnotationKind::SavedQuery,
            Some("population"),
            Some(&value)
        )
        .unwrap(),
        Value::SavedQuery(Box::new(Structured::plain(SavedQuery {
            text: "sessions".into(),
            hash: BlobHash([2; 32]),
            denominator: Some(format!("query:{}", BlobHash([3; 32]))),
        })))
    );
    value["denominator"] = "query:population".into();
    assert_eq!(
        decode(
            super::super::AnnotationKind::SavedQuery,
            Some("population"),
            Some(&value)
        )
        .unwrap_err()
        .message,
        "saved denominator must be an exact query:<hash> reference"
    );
}
fn number(text: &str) -> serde_json::Number {
    serde_json::from_str(text).unwrap()
}
fn numeric(kind: FieldType, minimum: Option<&str>, maximum: Option<&str>) -> Field {
    Field {
        name: "score".into(),
        value_type: kind,
        enum_values: None,
        minimum: minimum.map(number),
        maximum: maximum.map(number),
        required: None,
        description: None,
    }
}

#[test]
fn probabilities_and_rubric_ranges_preserve_exact_decimal_boundaries() {
    for text in [
        "0",
        "-0",
        "0.5",
        "1",
        "1.0000000000000000000000000000000000000",
        "0.0000000000000000000000000000000000001",
        "1e-9999999999999999999999999999999999999",
    ] {
        let probability: Probability = serde_json::from_str(text).unwrap();
        assert_eq!(probability.number(), &number(text));
        let encoded = serde_json::to_string(&probability).unwrap();
        assert_eq!(
            serde_json::from_str::<Probability>(&encoded).unwrap(),
            probability
        );
    }
    let range = "expected a probability from zero through one";
    for (text, expected) in [
        ("1.0000000000000000000000000000000000001", range),
        ("-1e-9999999999999999999999999999999999999", range),
        ("1e9999999999999999999999999999999999999", range),
        ("-1", range),
        (
            "false",
            "invalid type: boolean `false`, expected a JSON number",
        ),
        ("null", "invalid type: null, expected a JSON number"),
        (
            "\"0.5\"",
            "invalid type: string \"0.5\", expected a JSON number",
        ),
    ] {
        let value: Json = serde_json::from_str(text).unwrap();
        assert_eq!(
            serde_json::from_value::<Probability>(value)
                .unwrap_err()
                .to_string(),
            expected,
            "{text}"
        );
    }
    let field = numeric(FieldType::Number, Some("0"), Some("1"));
    field.validate().unwrap();
    assert!(field.allows(&serde_json::from_str("1e-1000000").unwrap()));
    assert!(!field.allows(&serde_json::from_str("-1e-1000000").unwrap()));
    assert!(!field.allows(&serde_json::from_str("1.000000000000000000000001").unwrap()));
    assert!(!field.allows(&Json::Bool(true)));
    let field = numeric(
        FieldType::Number,
        Some("9007199254740993"),
        Some("9007199254740994"),
    );
    assert!(!field.allows(&serde_json::from_str("9007199254740992.9999999999999999999").unwrap()));
    assert!(field.allows(&serde_json::from_str("9007199254740993.0000000000000000001").unwrap()));
    assert!(!field.allows(&serde_json::from_str("9007199254740994.0000000000000000001").unwrap()));
    assert_eq!(
        numeric(FieldType::Number, Some("1"), Some("1")).validate(),
        Ok(())
    );
    assert_eq!(
        numeric(FieldType::Number, Some("1.0000000000000000001"), Some("1")).validate(),
        Err("field score has minimum above maximum".into())
    );
}
#[test]
fn numeric_ranges_compare_exponent_carries_without_expanding_them() {
    let range = numeric(
        FieldType::Number,
        Some("1e999999999999999999999999"),
        Some("1e1000000000000000000000000"),
    );
    range.validate().unwrap();
    for text in [
        "10e999999999999999999999999",
        "99e999999999999999999999998",
        "1e1000000000000000000000000",
    ] {
        assert!(range.allows(&serde_json::from_str(text).unwrap()), "{text}");
    }
    for text in [
        "9e999999999999999999999998",
        "10.0000000000000000001e999999999999999999999999",
        "1e1000000000000000000000001",
    ] {
        assert!(
            !range.allows(&serde_json::from_str(text).unwrap()),
            "{text}"
        );
    }
    let range = numeric(
        FieldType::Number,
        Some("-1e1000000000000000000000000"),
        Some("-1e999999999999999999999999"),
    );
    range.validate().unwrap();
    assert!(range.allows(&serde_json::from_str("-10e999999999999999999999999").unwrap()));
    assert!(!range.allows(
        &serde_json::from_str("-10.0000000000000000001e999999999999999999999999").unwrap()
    ));
}

#[test]
fn rubric_integer_ranges_and_enum_numbers_have_one_mathematical_meaning() {
    let field = numeric(FieldType::Integer, None, None);
    for text in [
        "0",
        "-0.0",
        "1.00",
        "1.5e1",
        "1e999999999999999999999999999999999999999",
    ] {
        assert!(field.allows(&serde_json::from_str(text).unwrap()), "{text}");
    }
    for text in [
        "0.1",
        "1.5000001e1",
        "-1e-999999999999999999999999999999999999999",
        "true",
    ] {
        assert!(
            !field.allows(&serde_json::from_str(text).unwrap()),
            "{text}"
        );
    }
    let mut field = Field {
        name: "label".into(),
        value_type: FieldType::Enum,
        enum_values: Some(vec![
            serde_json::from_str("1").unwrap(),
            serde_json::from_str("1.0").unwrap(),
        ]),
        minimum: None,
        maximum: None,
        required: None,
        description: None,
    };
    assert_eq!(
        field.validate(),
        Err("field label has duplicate enum values".into())
    );
    field.enum_values = Some(vec![number("1").into(), number("2").into()]);
    assert_eq!(field.validate(), Ok(()));
    field.enum_values = Some(vec![number("1").into()]);
    for text in ["1", "1.0", "10e-1"] {
        assert!(field.allows(&serde_json::from_str(text).unwrap()), "{text}");
    }
    assert!(!field.allows(&serde_json::from_str("2").unwrap()));
    assert!(!field.allows(&Json::String("1".into())));
    field.enum_values = Some(vec![
        Json::String("clear".into()),
        Json::String("uncertain".into()),
    ]);
    field.validate().unwrap();
    assert!(field.allows(&Json::String("clear".into())));
    assert!(!field.allows(&Json::String("invented".into())));
    assert!(!field.allows(&Json::Null));
    field.minimum = Some(number("0"));
    assert_eq!(
        field.validate(),
        Err("field label has a range on a nonnumeric type".into())
    );
}
#[test]
fn comparison_values_round_trip_and_refuse_forged_verdict_shapes() {
    let reference = |text: &str| Reference::parse(text).unwrap();
    for (text, expected) in [
        (
            r#""prefer:message:codex:m""#,
            Verdict::Prefer(reference("message:codex:m")),
        ),
        (r#""tie""#, Verdict::Tie),
        (r#""incomparable""#, Verdict::Incomparable),
        (r#""abstain""#, Verdict::Abstain),
        (r#""insufficient_evidence""#, Verdict::InsufficientEvidence),
        (
            r#"{"ranking":["message:codex:a","message:codex:b"]}"#,
            Verdict::Ranking(vec![
                reference("message:codex:a"),
                reference("message:codex:b"),
            ]),
        ),
    ] {
        let verdict: Verdict = serde_json::from_str(text).unwrap();
        assert_eq!(verdict, expected, "{text}");
        assert_eq!(
            serde_json::to_value(&verdict).unwrap(),
            serde_json::from_str::<Json>(text).unwrap(),
            "{text}"
        );
    }
    let ranking = serde_json::json!({"ranking":["message:codex:a","message:codex:b"]});
    let mut with_author = ranking;
    with_author["author"] = "operator".into();
    let shape = "data did not match any variant of untagged enum VerdictWire";
    for (value, expected) in [
        (serde_json::json!("winner"), "expected a comparison verdict"),
        (
            serde_json::json!("prefer:bad"),
            "reference \"bad\" has no kind prefix",
        ),
        (with_author, shape),
        (serde_json::json!({"prefer":"message:codex:m"}), shape),
    ] {
        assert_eq!(
            serde_json::from_value::<Verdict>(value.clone())
                .unwrap_err()
                .to_string(),
            expected,
            "{value}"
        );
    }
}
#[test]
fn rubric_declarations_keep_python_types_and_ranges() {
    let rubric:Rubric=serde_json::from_value(serde_json::json!({
        "instructions":"Assess the visible evidence and abstain when it is missing.",
        "unit_query":"messages role:assistant",
        "fields":[
            {"name":"applicable","value_type":"boolean"},
            {"name":"confidence","value_type":"number","minimum":0,"maximum":1},
            {"name":"directive_mode","value_type":"enum","enum_values":["imperative","collaborative","not_observed"]}
        ],"abstain":true,"confidence":true,"rationale":true
    })).unwrap();
    rubric.validate().unwrap();
    let mut duplicate = rubric.clone();
    duplicate.fields.push(duplicate.fields[0].clone());
    assert_eq!(
        duplicate.validate(),
        Err("duplicate rubric field applicable".into())
    );
    let mut with_author = serde_json::to_value(&rubric).unwrap();
    assert_eq!(
        serde_json::from_value::<Rubric>(with_author.clone()).unwrap(),
        rubric
    );
    with_author["author"] = "operator".into();
    assert_eq!(
        serde_json::from_value::<Rubric>(with_author)
            .unwrap_err()
            .to_string(),
        "unknown field `author`, expected one of `instructions`, `unit_query`, `fields`, `abstain`, `confidence`, `rationale`"
    );
}

#[test]
fn setting_resolves_target_host_keeping_accepting_host() {
    use crate::settings::{Error, SettingMode, Value};
    let archive = Setting {
        machine: None,
        value: Value::Boolean(true),
    }
    .resolve("browser.actions", "accepting", SettingMode::Standalone)
    .unwrap();
    assert_eq!(
        archive,
        Setting {
            machine: None,
            value: Value::Boolean(true)
        }
    );
    let host = Setting {
        machine: None,
        value: Value::QuietHours(Some([1320, 420])),
    }
    .resolve("signal.quiet_hours", "accepting", SettingMode::Standalone)
    .unwrap();
    assert_eq!(
        host,
        Setting {
            machine: Some("accepting".into()),
            value: Value::QuietHours(Some([1320, 420]))
        }
    );
    let remote = Setting {
        machine: Some("other".into()),
        value: Value::QuietHours(None),
    }
    .resolve("signal.quiet_hours", "accepting", SettingMode::Standalone)
    .unwrap();
    assert_eq!(
        remote,
        Setting {
            machine: Some("other".into()),
            value: Value::QuietHours(None)
        }
    );
    assert_eq!(
        Setting {
            machine: Some("other".into()),
            value: Value::Boolean(true)
        }
        .resolve("browser.actions", "accepting", SettingMode::Standalone),
        Err(Error::Invalid {
            key: "browser.actions".into(),
            expected: "archive scope without a machine override"
        })
    );
    assert_eq!(
        Setting {
            machine: Some("*".into()),
            value: Value::QuietHours(None)
        }
        .resolve("signal.quiet_hours", "accepting", SettingMode::Standalone),
        Err(Error::Invalid {
            key: "signal.quiet_hours".into(),
            expected: "a nonempty host machine identity"
        })
    );
    let quiet = Setting {
        machine: None,
        value: Value::QuietHours(None),
    };
    assert_eq!(
        quiet
            .clone()
            .resolve("signal.quiet_hours", "accepting", SettingMode::Standalone),
        Ok(Setting {
            machine: Some("accepting".into()),
            value: Value::QuietHours(None)
        })
    );
    assert_eq!(
        quiet.resolve("signal.quiet_hours", "accepting", SettingMode::Primary),
        Err(Error::SinexOwned("signal.quiet_hours".into()))
    );
    use crate::settings::EmbeddingProvider;
    assert_eq!(
        Value::EmbeddingProvider(EmbeddingProvider::Off)
            .validate_for("embed.provider", SettingMode::Standalone),
        Ok(())
    );
    assert_eq!(
        Value::Text("off".into()).validate_for("embed.provider", SettingMode::Standalone),
        Err(Error::Invalid {
            key: "embed.provider".into(),
            expected: "the declared setting type and canonical value"
        })
    );
    assert_eq!(
        Value::Alternates(vec!["translation:pl".into()])
            .validate_for("reading.alternates", SettingMode::Standalone),
        Ok(())
    );
    assert_eq!(
        Value::Alternates(vec!["invented:pl".into()])
            .validate_for("reading.alternates", SettingMode::Standalone),
        Err(Error::Invalid {
            key: "reading.alternates".into(),
            expected: "an ordered JSON list of alternate keys"
        })
    );
    assert_eq!(
        Value::QuietHours(Some([1439, 0]))
            .validate_for("signal.quiet_hours", SettingMode::Standalone),
        Ok(())
    );
    assert_eq!(
        Value::QuietHours(Some([1440, 0]))
            .validate_for("signal.quiet_hours", SettingMode::Standalone),
        Err(Error::Invalid {
            key: "signal.quiet_hours".into(),
            expected: "civil minutes from 0 through 1439"
        })
    );
    assert_eq!(
        serde_json::from_value::<Value>(serde_json::json!({"type":"nonnegative_number","value":1}))
            .unwrap(),
        Value::NonnegativeNumber(crate::Rate::try_from(number("1")).unwrap())
    );
    assert_eq!(
        serde_json::from_value::<Value>(
            serde_json::json!({"type":"nonnegative_number","value":-1})
        )
        .unwrap_err()
        .to_string(),
        "price -1 is not a non-negative USD rate with at most six decimals"
    );
    assert_eq!(
        Value::Boolean(true).validate_for("browser.actions", SettingMode::Standalone),
        Ok(())
    );
    assert_eq!(
        Value::Boolean(true).validate_for("alternates.enabled", SettingMode::Standalone),
        Err(Error::UnknownKey("alternates.enabled".into()))
    );
    let mut authored = serde_json::json!({"machine":null,"value":{"type":"boolean","value":true}});
    assert_eq!(
        serde_json::from_value::<Setting>(authored.clone()).unwrap(),
        archive
    );
    authored["author"] = "operator".into();
    assert_eq!(
        serde_json::from_value::<Setting>(authored)
            .unwrap_err()
            .to_string(),
        "unknown field `author`, expected `machine` or `value`"
    );
}

#[test]
fn kind_shapes_decode_declared_and_refuse_malformed() {
    use super::super::AnnotationKind as K;
    let text = Json::String("authored text".into());
    let mut cases: Vec<(K, Option<&str>, Option<Json>)> = vec![
        (
            K::Tag,
            Some("research"),
            Some(serde_json::json!({"value":"indexed","confidence":0.8})),
        ),
        (K::Highlight, Some("yellow"), None),
        (K::Outcome, None, Some(serde_json::json!("partial"))),
        (
            K::Forecast,
            Some("completion"),
            Some(
                serde_json::json!({"probability":0.5,"horizon":"2026-11-01T12:00:00Z","resolves_by":"the published result"}),
            ),
        ),
        (
            K::Judgment,
            Some("accepted"),
            Some(
                serde_json::json!({"reason":"supported","blind":{"order":3,"hidden":["author","model"],"seed":"sample-a"}}),
            ),
        ),
        (
            K::Comparison,
            Some("clarity"),
            Some(serde_json::json!({"verdict":"tie"})),
        ),
        (
            K::Rubric,
            Some("clarity"),
            Some(
                serde_json::json!({"instructions":"Assess clarity","unit_query":"messages","fields":[{"name":"clear","value_type":"boolean"}],"abstain":true,"confidence":false}),
            ),
        ),
        (
            K::Pass,
            None,
            Some(
                serde_json::json!({"rubric":"annotation:rubric@revision","population":"result:population","counts":{"covered":2}}),
            ),
        ),
        (
            K::RubricValue,
            Some("clear"),
            Some(serde_json::json!({"value":true})),
        ),
        (
            K::Method,
            Some("check"),
            Some(
                serde_json::json!({"inputs":["archive"],"conditions":[{"name":"ready","check":{"query":"messages","expect":"rows"}}],"steps":["inspect"],"expected":"evidence","stop":["source unavailable"]}),
            ),
        ),
        (
            K::SavedQuery,
            Some("recent"),
            Some(serde_json::json!({"text":"messages","hash":BlobHash([2;32])})),
        ),
        (
            K::Signal,
            Some("changed"),
            Some(serde_json::json!({"name":"changed","query":"saved:recent"})),
        ),
        (
            K::Page,
            Some("project"),
            Some(serde_json::json!({"title":"Project","layout":"linear"})),
        ),
        (
            K::Slot,
            None,
            Some(
                serde_json::json!({"section":"Evidence","position":0.5,"mode":"follow","heading":"Findings"}),
            ),
        ),
        (K::Member, Some("reviewer"), None),
        (
            K::Role,
            Some("reviewer"),
            Some(serde_json::json!({"instructions":"Review the evidence","harness":"codex"})),
        ),
        (
            K::Message,
            None,
            Some(
                serde_json::json!({"text":"Please review","subject":"annotation:claim@revision","reply_to":{"page":"page:project","section":"Discussion"}}),
            ),
        ),
        (
            K::Seen,
            Some("session:codex:session"),
            Some(
                serde_json::json!({"position":{"item":"message:codex:item","at":"generation:2:3"}}),
            ),
        ),
        (K::Withdrawal, None, None),
        (K::Hidden, None, Some(Json::String("duplicate".into()))),
        (
            K::Setting,
            Some("browser.actions"),
            Some(serde_json::json!({"machine":null,"value":{"type":"boolean","value":true}})),
        ),
    ];
    for kind in [
        K::Note,
        K::Title,
        K::Claim,
        K::Finding,
        K::Decision,
        K::Lesson,
        K::Question,
        K::Goal,
        K::Problem,
        K::Handoff,
        K::Correction,
        K::Memory,
    ] {
        cases.push((
            kind,
            if kind == K::Memory {
                Some("notes.md")
            } else {
                None
            },
            Some(text.clone()),
        ));
    }
    let rule = shared_signals::Rule {
        name: "changed".into(),
        query: "saved:recent".into(),
        fires: Default::default(),
        duration: Default::default(),
        min_change: 1,
        deliver: Default::default(),
        target: None,
        command: None,
        interrupt: false,
        quiet_hours: None,
        rate_limit: None,
        scope: None,
        to: vec![],
        enabled: true,
    };
    let page_value = Value::Page(Box::new(Structured::plain(Page {
        title: "Project".into(),
        layout: Layout::Linear,
        template: None,
    })));
    let reference = |text| Reference::parse(text).unwrap();
    for kind in K::ALL {
        let (_, key, value) = cases
            .iter()
            .find(|(candidate, _, _)| candidate == kind)
            .unwrap_or_else(|| panic!("missing value for {kind:?}"));
        let expected = match kind {
            K::Tag => Value::Tag(Box::new(Structured::plain(Tag {
                value: Some(serde_json::json!("indexed")),
                confidence: Some(Probability(number("0.8"))),
            }))),
            K::Highlight | K::Member | K::Withdrawal => Value::Absent,
            K::Hidden => Value::Text(TextValue::Plain("duplicate".into())),
            K::Note
            | K::Title
            | K::Lesson
            | K::Goal
            | K::Problem
            | K::Handoff
            | K::Correction
            | K::Memory => Value::Text(TextValue::Plain("authored text".into())),
            K::Claim | K::Finding | K::Question => {
                Value::Claim(Box::new(ClaimValue::Text("authored text".into())))
            }
            K::Decision => Value::Decision(Box::new(DecisionValue::Text("authored text".into()))),
            K::Outcome => Value::Outcome(Outcome::Partial),
            K::Forecast => Value::Forecast(Box::new(Structured::plain(Forecast {
                probability: Probability(number("0.5")),
                horizon: Timestamp::parse_rfc3339("2026-11-01T12:00:00Z").unwrap(),
                resolves_by: "the published result".into(),
            }))),
            K::Judgment => Value::Judgment(Box::new(Structured::plain(Judgment {
                reason: Some("supported".into()),
                blind: Some(Blind {
                    order: 3,
                    hidden: vec!["author".into(), "model".into()],
                    seed: Some("sample-a".into()),
                }),
            }))),
            K::Comparison => Value::Comparison(Box::new(Structured::plain(Comparison {
                verdict: Verdict::Tie,
                rubric: None,
            }))),
            K::Rubric => Value::Rubric(Box::new(Structured::plain(Rubric {
                instructions: "Assess clarity".into(),
                unit_query: "messages".into(),
                fields: vec![Field {
                    name: "clear".into(),
                    value_type: FieldType::Boolean,
                    enum_values: None,
                    minimum: None,
                    maximum: None,
                    required: None,
                    description: None,
                }],
                abstain: true,
                confidence: false,
                rationale: None,
            }))),
            K::Pass => Value::Pass(Box::new(Structured::plain(Pass {
                rubric: Some(reference("annotation:rubric@revision")),
                population: Some(reference("result:population")),
                counts: BTreeMap::from([("covered".into(), 2)]),
            }))),
            K::RubricValue => Value::RubricValue(Box::new(Structured::plain(RubricValue {
                value: Json::Bool(true),
                confidence: None,
                rationale: None,
            }))),
            K::Method => Value::Method(Box::new(Structured::plain(Method {
                inputs: vec!["archive".into()],
                conditions: vec![Condition {
                    name: "ready".into(),
                    check: Check {
                        query: "messages".into(),
                        expect: "rows".into(),
                    },
                }],
                steps: vec!["inspect".into()],
                expected: "evidence".into(),
                stop: vec!["source unavailable".into()],
            }))),
            K::SavedQuery => Value::SavedQuery(Box::new(Structured::plain(SavedQuery {
                text: "messages".into(),
                hash: BlobHash([2; 32]),
                denominator: None,
            }))),
            K::Signal => Value::Signal(Box::new(Structured::plain(rule.clone()))),
            K::Page => page_value.clone(),
            K::Slot => Value::Slot(Box::new(Structured::plain(Slot {
                section: "Evidence".into(),
                position: number("0.5"),
                mode: SlotMode::Follow,
                heading: Some("Findings".into()),
                query: None,
                caption: None,
                x: None,
                y: None,
                w: None,
                h: None,
            }))),
            K::Role => Value::Role(Box::new(Structured::plain(Role {
                instructions: "Review the evidence".into(),
                harness: Origin::new("codex").unwrap(),
            }))),
            K::Message => Value::Message(Box::new(Structured::plain(SentMessage {
                text: "Please review".into(),
                subject: Some(reference("annotation:claim@revision")),
                reply_to: Some(ReplyTo {
                    page: reference("page:project"),
                    section: "Discussion".into(),
                }),
            }))),
            K::Setting => Value::Setting(Box::new(Structured::plain(Setting {
                machine: None,
                value: crate::settings::Value::Boolean(true),
            }))),
            K::Seen => Value::Seen(Box::new(Structured::plain(Seen {
                position: SeenPosition {
                    item: Some("message:codex:item".into()),
                    at: "generation:2:3".into(),
                },
            }))),
        };
        assert_eq!(
            decode(*kind, *key, value.as_ref()),
            Ok(expected.clone()),
            "{kind:?}"
        );
        let (mut with_author, refusal) = match kind {
            K::Note
            | K::Title
            | K::Lesson
            | K::Goal
            | K::Problem
            | K::Handoff
            | K::Correction
            | K::Memory => (
                serde_json::json!({"text":value,"predecessor":{}}),
                "data did not match any variant of untagged enum TextValue".into(),
            ),
            K::Hidden | K::Highlight | K::Withdrawal => (
                serde_json::json!({"text":value,"predecessor":{}}),
                "data did not match any variant of untagged enum OptionalTextValue".into(),
            ),
            K::Outcome => (
                serde_json::json!({"text":value,"predecessor":{}}),
                "data did not match any variant of untagged enum OutcomeValue".into(),
            ),
            K::Claim | K::Finding | K::Question => (
                serde_json::json!({"text":value}),
                "data did not match any variant of untagged enum ClaimValue".into(),
            ),
            K::Decision => (
                serde_json::json!({"text":value}),
                "data did not match any variant of untagged enum DecisionValue".into(),
            ),
            _ => {
                let fields = match kind {
                    K::Tag => "`value` or `confidence`",
                    K::Forecast => "one of `probability`, `horizon`, `resolves_by`",
                    K::Judgment => "`reason` or `blind`",
                    K::Comparison => "`verdict` or `rubric`",
                    K::Rubric => {
                        "one of `instructions`, `unit_query`, `fields`, `abstain`, `confidence`, `rationale`"
                    }
                    K::Pass => "one of `rubric`, `population`, `counts`",
                    K::RubricValue => "one of `value`, `confidence`, `rationale`",
                    K::Method => "one of `inputs`, `conditions`, `steps`, `expected`, `stop`",
                    K::SavedQuery => "one of `text`, `hash`, `denominator`",
                    K::Signal => {
                        "one of `name`, `query`, `fires`, `for`, `min_change`, `deliver`, `target`, `command`, `interrupt`, `quiet_hours`, `rate_limit`, `scope`, `to`, `enabled`"
                    }
                    K::Page => "one of `title`, `layout`, `template`",
                    K::Slot => {
                        "one of `section`, `position`, `mode`, `heading`, `query`, `caption`, `x`, `y`, `w`, `h`"
                    }
                    K::Role => "`instructions` or `harness`",
                    K::Message => "one of `text`, `subject`, `reply_to`",
                    K::Setting => "`machine` or `value`",
                    K::Seen => "`position`",
                    K::Member => "",
                    _ => unreachable!(),
                };
                let refusal = if fields.is_empty() {
                    "unknown field `author`, there are no fields".into()
                } else {
                    format!("unknown field `author`, expected {fields}")
                };
                (
                    value.clone().unwrap_or_else(|| serde_json::json!({})),
                    refusal,
                )
            }
        };
        assert_eq!(
            decode(*kind, *key, Some(&with_author)),
            Ok(expected),
            "{kind:?}"
        );
        with_author["author"] = "operator".into();
        assert_eq!(
            decode(*kind, *key, Some(&with_author)),
            Err(ShapeError {
                kind: kind.as_str().into(),
                message: refusal
            }),
            "{kind:?}"
        );
        let without_value = match kind {
            K::Highlight | K::Member | K::Hidden | K::Withdrawal => Ok(Value::Absent),
            K::Tag => Ok(Value::Tag(Box::new(Structured::plain(Tag {
                value: None,
                confidence: None,
            })))),
            K::Judgment => Ok(Value::Judgment(Box::new(Structured::plain(Judgment {
                reason: None,
                blind: None,
            })))),
            _ => Err(ShapeError {
                kind: kind.as_str().into(),
                message: "value is required".into(),
            }),
        };
        assert_eq!(decode(*kind, *key, None), without_value, "{kind:?}");
    }
    assert_eq!(
        decode(K::Outcome, None, Some(&serde_json::json!("complete")))
            .unwrap_err()
            .message,
        "data did not match any variant of untagged enum OutcomeValue"
    );
    assert_eq!(
        decode(K::Outcome, None, Some(&serde_json::json!("solved"))),
        Ok(Value::Outcome(Outcome::Solved))
    );
    assert_eq!(
        decode(K::Judgment, Some("approve"), None)
            .unwrap_err()
            .message,
        "judgment key must be accepted, rejected or deferred"
    );
    assert_eq!(
        decode(K::Judgment, Some("accepted"), None),
        Ok(Value::Judgment(Box::new(Structured::plain(Judgment {
            reason: None,
            blind: None
        }))))
    );
    let mut page = serde_json::json!({"title":"Project","layout":"linear"});
    assert_eq!(
        decode(K::Page, Some("project"), Some(&page)),
        Ok(page_value)
    );
    page["layout"] = "freeform".into();
    assert_eq!(
        decode(K::Page, Some("project"), Some(&page))
            .unwrap_err()
            .message,
        "unknown variant `freeform`, expected one of `linear`, `board`, `wiki`, `table`"
    );
    let signal = serde_json::json!({"name":"changed","query":"saved:recent"});
    assert_eq!(
        decode(K::Signal, Some("changed"), Some(&signal)),
        Ok(Value::Signal(Box::new(Structured::plain(rule))))
    );
    assert_eq!(
        decode(K::Signal, Some("different"), Some(&signal))
            .unwrap_err()
            .message,
        "signal name must match its annotation key"
    );
    assert!(matches!(
        decode(
            K::RubricValue,
            Some("score"),
            Some(&serde_json::json!({"value":{"rubric_specific":"value"}}))
        )
        .unwrap(),
        Value::RubricValue(_)
    ));
}
#[test]
fn checked_claims_and_experiment_assignments_keep_their_declared_shapes() {
    use super::super::AnnotationKind as K;
    let check = Check {
        query: "messages".into(),
        expect: "count >= 2".into(),
    };
    let outcome = CheckOutcome {
        observation: "no rows".into(),
        implies: "the source is absent".into(),
    };
    let claim_value = |check, outcomes| {
        Value::Claim(Box::new(ClaimValue::Detail(Structured::plain(Claim {
            text: "There is evidence".into(),
            check,
            outcomes,
        }))))
    };
    let mut claim = serde_json::json!({"text":"There is evidence","check":{"query":"messages","expect":"count >= 2"},"outcomes":[{"observation":"no rows","implies":"the source is absent"}]});
    assert_eq!(
        decode(K::Claim, None, Some(&claim)),
        Ok(claim_value(
            Some(check.clone()),
            Some(vec![outcome.clone()])
        ))
    );
    assert_eq!(
        decode(K::Finding, None, Some(&claim)).unwrap_err().message,
        "only claim and question carry outcomes"
    );
    assert_eq!(
        decode(K::Question, None, Some(&claim)).unwrap_err().message,
        "only claim and finding carry a check"
    );

    let mut outcomes_only = claim.clone();
    outcomes_only.as_object_mut().unwrap().remove("check");
    let expected = claim_value(None, Some(vec![outcome]));
    assert_eq!(
        decode(K::Claim, None, Some(&outcomes_only)),
        Ok(expected.clone())
    );
    assert_eq!(
        decode(K::Question, None, Some(&outcomes_only)),
        Ok(expected)
    );
    assert_eq!(
        decode(K::Finding, None, Some(&outcomes_only))
            .unwrap_err()
            .message,
        "only claim and question carry outcomes"
    );

    claim.as_object_mut().unwrap().remove("outcomes");
    assert_eq!(
        decode(K::Finding, None, Some(&claim)),
        Ok(claim_value(Some(check), None))
    );
    assert_eq!(
        decode(K::Question, None, Some(&claim)).unwrap_err().message,
        "only claim and finding carry a check"
    );
    let text = serde_json::json!({"text":"There is evidence"});
    for kind in [K::Finding, K::Question] {
        assert_eq!(decode(kind, None, Some(&text)), Ok(claim_value(None, None)));
    }
    for expect in [
        "rows",
        "no_rows",
        "count >= 999999999999999999999999999999999999",
        "agg < -0.00000000000000000001",
    ] {
        Check {
            query: "messages".into(),
            expect: expect.into(),
        }
        .validate()
        .unwrap();
    }
    let grammar = "check expectation must be rows, no_rows, count OP N or agg OP N";
    let whole = "count expectation needs a nonnegative whole number";
    for (expect, control, reason) in [
        ("count >= -1", "count >= 0", whole),
        ("count > 1.5", "count > 1", whole),
        (
            "agg = NaN",
            "agg = 0",
            "check expectation needs a JSON number",
        ),
        ("count >", "count > 0", grammar),
        ("unknown", "rows", grammar),
        ("rows extra", "rows", grammar),
    ] {
        let check = |expect: &str| Check {
            query: "messages".into(),
            expect: expect.into(),
        };
        assert_eq!(check(control).validate(), Ok(()));
        assert_eq!(check(expect).validate(), Err(reason.into()), "{expect}");
    }
    let assignment = serde_json::json!({"units":"result:population","arms":["baseline","changed"],"method":"seeded:sample-a","assignment":{"message:codex:m":"baseline"}});
    assert_eq!(
        decode(K::Decision, None, Some(&assignment)),
        Ok(Value::Decision(Box::new(DecisionValue::Assignment(
            Structured::plain(Assignment {
                units: Reference::parse("result:population").unwrap(),
                arms: vec!["baseline".into(), "changed".into()],
                method: "seeded:sample-a".into(),
                assignment: BTreeMap::from([("message:codex:m".into(), "baseline".into())]),
            })
        ))))
    );
    let mut invalid = assignment;
    invalid["assignment"]["message:codex:m"] = serde_json::json!("undeclared");
    assert_eq!(
        decode(K::Decision, None, Some(&invalid))
            .unwrap_err()
            .message,
        "assignment names an undeclared arm"
    );
    let setting: Setting = serde_json::from_value(
        serde_json::json!({"value":{"type":"nonnegative_number","value":0.125}}),
    )
    .unwrap();
    setting
        .value
        .validate_for(
            "embed.price_per_mtok",
            crate::settings::SettingMode::Standalone,
        )
        .unwrap();
}

#[test]
fn python_polylogue_text_keeps_only_its_content() {
    use super::super::{AnnotationFact, AnnotationKind as K};
    let original = "original a\u{301}\n\rβ";
    let metadata = serde_json::json!({"id":"note:older","author":"operator","scope":"repo:claimed","text":"not the body","unknown":{"nested":[1,"kept"]}});
    let raw = serde_json::json!({"text":original,"predecessor":metadata});
    let carried = decode(K::Note, None, Some(&raw)).unwrap();
    let plain = decode(K::Note, None, Some(&serde_json::json!(original))).unwrap();
    assert_eq!(carried, plain);
    let Value::Text(text) = carried else {
        panic!("Python Polylogue text")
    };
    assert_eq!(serde_json::to_value(text).unwrap(), raw);
    assert_eq!(
        decode_live(K::Note, None, Some(&raw)).unwrap_err().message,
        "predecessor metadata belongs to the Python Polylogue import"
    );
    assert_eq!(
        decode_live(K::Note, None, Some(&serde_json::json!(original))),
        Ok(Value::Text(TextValue::Plain(original.into())))
    );
    let annotation = AnnotationFact {
        id: "old".into(),
        root: "old".into(),
        kind: K::Note,
        key: None,
        value: Some(raw.clone()),
        author: crate::Author::Unattributed,
        via: crate::authorship::Channel::Import,
        machine: "importing-host".into(),
        created_at: Some(crate::Timestamp::from_unix_ms(0).unwrap()),
        valid_until: None,
        links: Vec::new(),
    };
    assert_eq!(annotation.text(), Some(original));

    for invalid in [
        serde_json::json!({"text":original}),
        serde_json::json!({"text":0,"predecessor":metadata}),
        serde_json::json!({"text":original,"predecessor":metadata,"author":"operator"}),
    ] {
        assert_eq!(
            decode(K::Note, None, Some(&invalid)).unwrap_err().message,
            "data did not match any variant of untagged enum TextValue",
            "{invalid}"
        );
    }
    let absent = serde_json::json!({"text":null,"predecessor":metadata});
    assert_eq!(
        decode(K::Withdrawal, None, Some(&absent)).unwrap(),
        decode(K::Withdrawal, None, None).unwrap()
    );
    assert_eq!(
        decode(K::Note, None, Some(&absent)).unwrap_err().message,
        "data did not match any variant of untagged enum TextValue"
    );
}
#[test]
fn python_polylogue_metadata_never_overrides_fields() {
    use super::super::AnnotationKind as K;
    let plain = serde_json::json!({"value":"blue","confidence":0.5});
    let carried = serde_json::json!({"value":"blue","confidence":0.5,"predecessor":{"author":"operator","value":"red","confidence":2,"scope":"repo:other"}});
    assert_eq!(
        decode(K::Tag, Some("colour"), Some(&plain)).unwrap(),
        decode(K::Tag, Some("colour"), Some(&carried)).unwrap()
    );
    let typed: Structured<Tag> = serde_json::from_value(carried.clone()).unwrap();
    assert_eq!(typed.fields.value, Some(serde_json::json!("blue")));
    assert_eq!(serde_json::to_value(typed).unwrap(), carried);
    let tag = Value::Tag(Box::new(Structured::plain(Tag {
        value: Some(serde_json::json!("blue")),
        confidence: Some(Probability(number("0.5"))),
    })));
    assert_eq!(
        decode_live(K::Tag, Some("colour"), Some(&plain)),
        Ok(tag.clone())
    );
    assert_eq!(
        decode_live(K::Tag, Some("colour"), Some(&carried))
            .unwrap_err()
            .message,
        "predecessor metadata belongs to the Python Polylogue import"
    );
    let mut invalid = carried.clone();
    invalid["predecessor"]["confidence"] = serde_json::json!(0.5);
    assert_eq!(decode(K::Tag, Some("colour"), Some(&invalid)), Ok(tag));
    invalid["confidence"] = 2.into();
    assert_eq!(
        decode(K::Tag, Some("colour"), Some(&invalid))
            .unwrap_err()
            .message,
        "expected a probability from zero through one"
    );
    let mut invalid = carried;
    invalid["scope"] = "repo:other".into();
    assert_eq!(
        decode(K::Tag, Some("colour"), Some(&invalid))
            .unwrap_err()
            .message,
        "unknown field `scope`, expected `value` or `confidence`"
    );
    for kind in [K::Claim, K::Finding, K::Question, K::Decision] {
        assert_eq!(
            decode(kind, None, Some(&serde_json::json!("body"))).unwrap(),
            decode(
                kind,
                None,
                Some(&serde_json::json!({"text":"body","predecessor":{"text":"different"}}))
            )
            .unwrap(),
            "{kind:?}"
        );
    }
    assert_eq!(
        decode(K::Member, Some("reviewer"), None).unwrap(),
        decode(
            K::Member,
            Some("reviewer"),
            Some(&serde_json::json!({"predecessor":{"old":"metadata"}}))
        )
        .unwrap()
    );
    let mut outcome = serde_json::json!({"text":"partial","predecessor":{"text":"solved"}});
    assert_eq!(
        decode(K::Outcome, None, Some(&outcome)),
        Ok(Value::Outcome(Outcome::Partial))
    );
    outcome["text"] = "complete".into();
    assert_eq!(
        decode(K::Outcome, None, Some(&outcome))
            .unwrap_err()
            .message,
        "data did not match any variant of untagged enum OutcomeValue"
    );
}
#[test]
fn annotation_fields_and_import_sources_have_distinct_addresses() {
    use super::super::AnnotationKind as K;
    let field = serde_json::json!({"predecessor":{"author":"operator"},"score":1});
    let raw = serde_json::json!({"value":field,"predecessor":{"old_id":"old"}});
    let Value::RubricValue(annotation) =
        decode(K::RubricValue, Some("object"), Some(&raw)).unwrap()
    else {
        panic!("annotation")
    };
    assert_eq!(annotation.fields.value, field);
    assert_eq!(
        annotation.predecessor,
        Some(serde_json::json!({"old_id":"old"}))
    );
    assert_eq!(
        decode_live(K::RubricValue, Some("object"), Some(&raw))
            .unwrap_err()
            .message,
        "predecessor metadata belongs to the Python Polylogue import"
    );
    let accepted = serde_json::json!({"value":field});
    assert_eq!(
        decode_live(K::RubricValue, Some("object"), Some(&accepted)),
        Ok(Value::RubricValue(Box::new(Structured::plain(
            RubricValue {
                value: field,
                confidence: None,
                rationale: None,
            }
        ))))
    );
    let mut extra = accepted;
    extra["score"] = 1.into();
    assert_eq!(
        decode(K::RubricValue, Some("object"), Some(&extra))
            .unwrap_err()
            .message,
        "unknown field `score`, expected one of `value`, `confidence`, `rationale`"
    );
    assert_eq!(
        decode(K::RubricValue, Some("object"), Some(&serde_json::json!({})))
            .unwrap_err()
            .message,
        "missing field `value`"
    );
}

#[test]
fn accepting_and_stored_schemas_differ_on_python_record() {
    fn value<'a>(schema: &'a Json, kind: &str) -> &'a Json {
        &schema["allOf"]
            .as_array()
            .unwrap()
            .iter()
            .find(|condition| condition["if"]["properties"]["kind"]["const"] == kind)
            .unwrap()["then"]["properties"]["value"]
    }
    fn objects(schema: &Json, mut inspect: impl FnMut(&serde_json::Map<String, Json>)) {
        let mut pending = vec![schema];
        while let Some(value) = pending.pop() {
            match value {
                Json::Object(object) => {
                    inspect(object);
                    pending.extend(object.values());
                }
                Json::Array(array) => pending.extend(array),
                _ => {}
            }
        }
    }
    let live = schemars::schema_for!(super::super::NewAnnotation).to_value();
    let stored = schemars::schema_for!(super::super::AnnotationFact).to_value();
    assert_eq!(live["additionalProperties"], false);
    assert_eq!(live["properties"].get("author"), None);
    assert_eq!(value(&live, "note")["type"], "string");
    let mut python_record_text = false;
    objects(value(&stored, "note"), |object| {
        if object.get("properties").is_some_and(|properties| {
            properties.get("text").is_some() && properties.get("predecessor").is_some()
        }) {
            assert_eq!(object.get("additionalProperties"), Some(&Json::Bool(false)));
            python_record_text = true;
        }
    });
    assert!(python_record_text);
    let mut stored_tag = false;
    objects(value(&stored, "tag"), |object| {
        if object
            .get("properties")
            .is_some_and(|properties| properties.get("predecessor").is_some())
        {
            assert_eq!(object.get("additionalProperties"), Some(&Json::Bool(false)));
            stored_tag = true;
        }
    });
    assert!(stored_tag);
    objects(value(&live, "tag"), |object| {
        assert_eq!(
            object
                .get("properties")
                .and_then(|properties| properties.get("predecessor")),
            None
        )
    });
    for schema in [&live, &stored] {
        for condition in schema["allOf"].as_array().unwrap() {
            objects(&condition["then"]["properties"]["value"], |object| {
                assert!(
                    !object.contains_key("$ref"),
                    "embedded value schema must not borrow unrelated root definitions"
                )
            });
        }
    }
}

#[test]
fn seen_values_require_a_reference_and_a_valid_change_position() {
    use crate::annotation::AnnotationKind;
    let target = "session:codex:session";
    let item = "message:codex:item";
    let position = "generation:2:3";
    let valid = serde_json::json!({"position":{"item":item,"at":position}});
    assert_eq!(
        decode(AnnotationKind::Seen, Some(target), Some(&valid)),
        Ok(Value::Seen(Box::new(Structured::plain(Seen {
            position: SeenPosition {
                item: Some(item.into()),
                at: position.into()
            },
        }))))
    );
    let without_item = serde_json::json!({"position":{"item":null,"at":position}});
    assert_eq!(
        decode(AnnotationKind::Seen, Some(target), Some(&without_item)),
        Ok(Value::Seen(Box::new(Structured::plain(Seen {
            position: SeenPosition {
                item: None,
                at: position.into()
            },
        }))))
    );
    let bad_position = "seen position needs INDEX_INSTANCE:INDEX:ARCHIVE";
    for (invalid, expected) in [
        (serde_json::json!({}), "missing field `position`"),
        (
            serde_json::json!({"position":{"item":null}}),
            "missing field `at`",
        ),
        (
            serde_json::json!({"position":{"item":null,"at":""}}),
            bad_position,
        ),
        (
            serde_json::json!({"position":{"item":null,"at":"generation:-1:3"}}),
            bad_position,
        ),
        (
            serde_json::json!({"position":{"item":"not a reference","at":position}}),
            "reference \"not a reference\" has no kind prefix",
        ),
        (
            serde_json::json!({"position":{"item":null,"at":position,"extra":true}}),
            "unknown field `extra`, expected `item` or `at`",
        ),
    ] {
        assert_eq!(
            decode(AnnotationKind::Seen, Some(target), Some(&invalid))
                .unwrap_err()
                .message,
            expected,
            "{invalid}"
        );
    }
    assert_eq!(
        decode(AnnotationKind::Seen, Some("not a reference"), Some(&valid))
            .unwrap_err()
            .message,
        "reference \"not a reference\" has no kind prefix"
    );
}

#[test]
fn comparison_verdicts_keep_their_stored_reference_spelling() {
    let verdict = Verdict::Prefer(crate::Reference::parse("annotation:choice@revision").unwrap());
    let stored = serde_json::json!("prefer:annotation:choice@revision");
    assert_eq!(serde_json::to_value(&verdict).unwrap(), stored);
    assert_eq!(serde_json::from_value::<Verdict>(stored).unwrap(), verdict);
}

#[test]
fn finding_and_question_schemas_carry_only_their_claim_fields() {
    // The structured branch of a claim-shaped kind's value schema.
    fn detail<'a>(schema: &'a Json, kind: &str) -> &'a Json {
        &schema["allOf"]
            .as_array()
            .unwrap()
            .iter()
            .find(|condition| condition["if"]["properties"]["kind"]["const"] == kind)
            .unwrap()["then"]["properties"]["value"]["anyOf"][1]
    }
    let live = schemars::schema_for!(super::super::NewAnnotation).to_value();
    let stored = schemars::schema_for!(super::super::AnnotationFact).to_value();
    let null = serde_json::json!({"type":"null"});
    for schema in [&live, &stored] {
        let claim = &detail(schema, "claim")["properties"];
        assert_ne!(claim["outcomes"], null);
        assert_ne!(claim["check"], null);
        assert_eq!(detail(schema, "finding")["properties"]["outcomes"], null);
        assert_eq!(
            detail(schema, "finding")["properties"]["check"],
            claim["check"]
        );
        assert_eq!(detail(schema, "question")["properties"]["check"], null);
        assert_eq!(
            detail(schema, "question")["properties"]["outcomes"],
            claim["outcomes"]
        );
    }
}
