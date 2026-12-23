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
