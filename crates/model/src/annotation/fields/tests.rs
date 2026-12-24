use super::*;
use serde_json::json;

fn field(definition: Json) -> Result<Field, String> {
    let mut whole = json!({"on": ["sessions"], "instruction": "Say which."});
    for (key, value) in definition.as_object().unwrap() {
        whole[key] = value.clone();
    }
    let field: Field = serde_json::from_value(whole).map_err(|error| error.to_string())?;
    field.validate().map(|()| field)
}

#[test]
fn a_name_has_a_group_and_a_name() {
    for name in ["delegation/scope_control", "tide/gauge-2", "a/b"] {
        assert!(valid_name(name), "{name}");
    }
    for name in [
        "cost",
        "session.cost",
        "a/b/c",
        "/b",
        "a/",
        "A/b",
        "a/2b",
        "a/b c",
        "a/b__c",
    ] {
        assert!(!valid_name(name), "{name}");
    }
}

#[test]
fn a_definition_that_nothing_could_answer_is_refused() {
    for refused in [
        json!({"type":"enum"}),
        json!({"type":"set","values":[]}),
        json!({"type":"enum","values":["a","a"]}),
        json!({"type":"bool","values":["yes"]}),
        json!({"type":"text","minimum":1}),
        json!({"type":"number","minimum":2,"maximum":1}),
        json!({"type":"bool","on":[]}),
        json!({"type":"bool","on":["days"]}),
        json!({"type":"bool","instruction":" "}),
        json!({"type":"bool","confidence":true}),
    ] {
        assert!(field(refused.clone()).is_err(), "{refused}");
    }
}

#[test]
fn an_answer_has_the_type_and_range_of_its_field() {
    for (definition, fits, refused) in [
        (
            json!({"type":"bool"}),
            vec![json!(true)],
            vec![json!("true"), json!(1)],
        ),
        (
            json!({"type":"integer","minimum":1,"maximum":5}),
            vec![json!(1), json!(5), json!(3.0)],
            vec![json!(0), json!(6), json!(2.5)],
        ),
        (
            json!({"type":"money","minimum":0}),
            vec![json!(1.25)],
            vec![json!(-1), json!("$1")],
        ),
        (
            json!({"type":"enum","values":["good","bad"]}),
            vec![json!("good")],
            vec![json!("fine"), json!(["good"])],
        ),
        (
            json!({"type":"set","values":["wind","moon"]}),
            vec![json!([]), json!(["moon", "wind"])],
            vec![json!(["moon", "moon"]), json!(["sun"]), json!("moon")],
        ),
        (
            json!({"type":"text"}),
            vec![json!("x")],
            vec![json!(""), json!(null)],
        ),
        (
            json!({"type":"time"}),
            vec![json!("2026-10-29T12:00:00Z")],
            vec![json!("yesterday")],
        ),
        (
            json!({"type":"ref"}),
            vec![json!("session:codex:01a20000-0005")],
            vec![json!("somewhere")],
        ),
    ] {
        let field = field(definition.clone()).unwrap();
        for value in fits {
            assert_eq!(field.accepts(&value), Ok(()), "{definition} {value}");
        }
        for value in refused {
            let told = field.accepts(&value).unwrap_err();
            assert!(
                told.ends_with(&field.takes()),
                "{definition} {value}: {told}"
            );
        }
    }
}

#[test]
fn an_abstention_says_why_and_is_no_answer() {
    let read = |value: Json| serde_json::from_value::<FieldValue>(value);
    assert!(matches!(
        read(json!({"value":false})),
        Ok(FieldValue::Answer { .. })
    ));
    assert!(matches!(
        read(json!({"abstain":"the brief was not captured"})),
        Ok(FieldValue::Abstained { .. })
    ));
    assert!(read(json!({"value":1,"abstain":"unsure"})).is_err());
    assert!(read(json!({"value":1,"confidence":0.5})).is_err());
}

#[test]
fn every_shipped_field_can_be_asked() {
    assert_eq!(shipped().len(), 29);
    for (name, field) in shipped() {
        assert!(valid_name(name), "{name}");
        assert_eq!(field.validate(), Ok(()), "{name}");
        assert!(field.evidence, "{name}");
    }
    let scope = &shipped()["delegation/scope_control"];
    assert!(scope.accepts(&json!("bounded")).is_ok());
    assert!(scope.accepts(&json!("wide")).is_err());
}

/// A definition with the exact decimals `minimum` and `maximum`.
fn ranged(kind: &str, minimum: &str, maximum: &str) -> Field {
    let text = format!(
        r#"{{"type":"{kind}","minimum":{minimum},"maximum":{maximum},"on":["sessions"],"instruction":"Say how much."}}"#
    );
    serde_json::from_str(&text).unwrap()
}

#[test]
fn a_range_compares_exact_decimals_of_any_size() {
    let answer = |text: &str| -> Json { serde_json::from_str(text).unwrap() };
    for (range, inside, outside) in [
        (
            ranged("number", "0", "1"),
            vec!["1e-1000000"],
            vec!["-1e-1000000", "1.000000000000000000000001"],
        ),
        (
            ranged("number", "9007199254740993", "9007199254740994"),
            vec!["9007199254740993.0000000000000000001"],
            vec![
                "9007199254740992.9999999999999999999",
                "9007199254740994.0000000000000000001",
            ],
        ),
        (
            ranged(
                "number",
                "1e999999999999999999999999",
                "1e1000000000000000000000000",
            ),
            vec!["10e999999999999999999999999", "99e999999999999999999999998"],
            vec!["9e999999999999999999999998", "1e1000000000000000000000001"],
        ),
        (
            ranged("integer", "0", "20"),
            vec!["-0.0", "1.00", "1.5e1"],
            vec!["0.1", "1.5000001e1"],
        ),
    ] {
        range.validate().unwrap();
        for text in inside {
            assert_eq!(range.accepts(&answer(text)), Ok(()), "{text}");
        }
        for text in outside {
            assert!(range.accepts(&answer(text)).is_err(), "{text}");
        }
    }
    assert!(
        ranged("number", "1.0000000000000000001", "1")
            .validate()
            .is_err()
    );
}

#[test]
fn a_typed_text_reads_as_its_fields_type() {
    for (definition, text, stored) in [
        (json!({"type":"bool"}), "yes", json!(true)),
        (json!({"type":"integer"}), " 3 ", json!(3)),
        (json!({"type":"money"}), "$1.25", json!(1.25)),
        (
            json!({"type":"time"}),
            "2026-10-29T14:00:00+02:00",
            json!("2026-10-29T12:00:00Z"),
        ),
        (
            json!({"type":"set","values":["wind","moon"]}),
            "moon, wind",
            json!(["wind", "moon"]),
        ),
    ] {
        let field = field(definition).unwrap();
        assert_eq!(field.read(&json!(text)), Ok(stored), "{text}");
    }
    let integer = field(json!({"type":"integer"})).unwrap();
    assert!(integer.read(&json!("three")).is_err());
}

#[test]
fn a_wording_can_add_an_answer_but_not_take_one_away() {
    let two = field(json!({"type":"enum","values":["good","bad"]})).unwrap();
    let three = field(json!({"type":"enum","values":["good","fair","bad"]})).unwrap();
    assert!(three.reads_answers_of(&two));
    assert!(!two.reads_answers_of(&three));
    let text = field(json!({"type":"text"})).unwrap();
    assert!(!text.reads_answers_of(&two));
}
