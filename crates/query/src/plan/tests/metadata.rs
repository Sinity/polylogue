use super::*;

#[test]
fn saved_outputs_ignore_parser_atoms() {
    let mut previous = None;
    for origins in [vec![], vec!["claude-code".into(), "codex".into()]] {
        let mut bindings = Bindings {
            origins,
            ..Bindings::default()
        };
        let definition =
            prepare("sessions where exists tool_calls(outcome:error)", &bindings).unwrap();
        bindings
            .add_saved(
                "qualified",
                &definition,
                "synthetic-revision",
                "synthetic-root",
            )
            .unwrap();
        let plan = prepare(
            "query:qualified | matches | sort by step.outcome",
            &bindings,
        )
        .unwrap();
        let output = bindings.output_schema("query:qualified").unwrap();
        assert!(output.fields.iter().any(|field| field.name == "title"));
        assert!(!output.fields.iter().any(|field| field.name == "codex"));
        let objects = plan.query_objects().unwrap();
        let restored = stored_again(&plan);
        assert_eq!(restored.query_id(), plan.query_id());
        assert_eq!(
            restored.output_schema().unwrap(),
            plan.output_schema().unwrap()
        );
        if let Some(previous) = &previous {
            assert_eq!(previous, &objects);
        }
        previous = Some(objects);
    }
}

#[test]
fn metadata_preparation_uses_shared_binding_before_value_and_reference_formatting() {
    let mut bindings = Bindings::default();
    for (name, text) in [
        ("pick", "$id"),
        ("forward", "query:pick(id=$id)"),
        ("nested", "query:forward(id=$id)"),
        ("by-outcome", "tool_calls where outcome:$outcome"),
    ] {
        let plan = prepare(text, &bindings).unwrap();
        bindings
            .add_saved(
                name,
                &plan,
                &format!("{name}-revision"),
                &format!("{name}-root"),
            )
            .unwrap();
    }
    let id = "7f3a2c10-0003-4000-8000-000000000003";
    let direct = prepare(id, &bindings).unwrap();
    for name in ["pick", "forward", "nested"] {
        for text in [
            format!("query:{name}(id={id})"),
            format!("query:{name}(id=\"{id}\")"),
        ] {
            let saved = prepare(&text, &bindings).unwrap();
            assert_eq!(
                identity::normal_form(saved.expanded_query().query(), saved.catalog()).unwrap(),
                identity::normal_form(direct.expanded_query().query(), direct.catalog()).unwrap(),
                "{text}"
            );
            let replayed = stored_again(&saved);
            assert_eq!(
                identity::normal_form(replayed.expanded_query().query(), replayed.catalog())
                    .unwrap(),
                identity::normal_form(direct.expanded_query().query(), direct.catalog()).unwrap(),
                "replayed {text}"
            );
        }
    }
    let failure = prepare(
        "query:by-outcome(outcome=\"error OR outcome:ok\")",
        &bindings,
    )
    .unwrap_err();
    assert_eq!(failure.kind(), polylogue_model::Code::BadValue);
    let QueryError::Language { error, .. } = failure else {
        panic!("shared typed refusal")
    };
    assert_eq!(error.kind, query_language::ErrorKind::BadValue);

    // The fast path inspects the whole tree, including nested compiled bodies.
    let nested = prepare(
        "sessions | fields id | union (sessions where exists tool_calls() | matches | fields parent as id)",
        &bindings)
    .unwrap();
    assert!(nested.bound_query().typing().queries.len() > 1);
    assert_eq!(stored_again(&nested).query_id(), nested.query_id());
}

#[test]
fn a_missing_prefix_operand_cannot_silently_select_text_matching() {
    use crate::{
        bound::TypingAt,
        predicate::{ScalarComparison, ScalarPredicate},
    };
    use query_language::scope::NodePath;
    let plan = prepare("sessions where cwd ^ /work", &Bindings::default()).unwrap();
    let bound = plan.expanded_query();
    let Source::Unit {
        condition: Some(condition),
        ..
    } = &bound.query().source
    else {
        panic!("expected a source condition");
    };
    let bind = |base| {
        ScalarPredicate::bind(
            &condition.kind,
            Some(&TypingAt {
                typing: bound.typing(),
                base,
            }),
        )
    };
    assert!(matches!(
        bind(NodePath::default().field("source").field("condition")),
        Ok(Some(ScalarPredicate::Compare {
            op: ScalarComparison::Under,
            ..
        }))
    ));
    assert!(matches!(
        bind(NodePath::default()),
        Err(QueryError::Unavailable { .. })
    ));
}
