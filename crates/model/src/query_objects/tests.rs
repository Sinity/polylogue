use super::*;

#[test]
fn run_outcomes_keep_their_tagged_wire_shape() {
    let cases = [
        (RunOutcome::Ok, r#"{"state":"ok"}"#),
        (
            RunOutcome::Error {
                kind: "query".into(),
            },
            r#"{"state":"error","kind":"query"}"#,
        ),
    ];
    for (outcome, wire) in cases {
        assert_eq!(serde_json::to_string(&outcome).unwrap(), wire);
        assert_eq!(serde_json::from_str::<RunOutcome>(wire).unwrap(), outcome);
    }
    for wire in [
        r#"{"state":"pending"}"#,
        r#"{"state":"error"}"#,
        r#"{"state":"error","kind":"query","extra":true}"#,
    ] {
        assert!(serde_json::from_str::<RunOutcome>(wire).is_err(), "{wire}");
    }
}

#[test]
fn absent_here_and_seen_options_preserve_the_recorded_execution_shape() {
    let original = serde_json::json!({
        "references":null,"fields":[],"self_session":null,"embeddings":false,
        "why":false,"ranking_identity":null,
    });
    let decoded: super::QueryExecutionOptions = serde_json::from_value(original.clone()).unwrap();
    assert_eq!(decoded.here, None);
    assert_eq!(decoded.seen_marks_of, None);
    assert_eq!(serde_json::to_value(decoded).unwrap(), original);
}
