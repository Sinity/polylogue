use super::*;
use serde_json::json;

#[test]
fn shipped_fields_preserve_choices_types_and_confidence_bounds() {
    for (name, field, choice) in [
        ("delegation.discourse", "autonomy", "bounded"),
        ("seed.activity", "activity", "procurement"),
        ("seed.goal-event", "event_type", "opened"),
        ("seed.outcome-evidence", "outcome_type", "test_passed"),
        ("seed.knowledge-artifact", "artifact_type", "decision"),
        ("seed.reusability", "purpose", "recipe"),
    ] {
        let rubric = named(name).unwrap();
        rubric.validate().unwrap();
        let field = rubric.fields.iter().find(|f| f.name == field).unwrap();
        assert!(field.allows(&json!(choice)), "{name}");
        assert!(!field.allows(&json!("not-a-choice")));
        assert!(!field.allows(&json!(false)));
        let confidence = rubric
            .fields
            .iter()
            .find(|f| f.name == "confidence")
            .unwrap();
        for value in [json!(0), json!(0.6), json!(1)] {
            assert!(confidence.allows(&value));
        }
        for value in [json!(-0.1), json!(1.01), json!(true)] {
            assert!(!confidence.allows(&value));
        }
    }
}
