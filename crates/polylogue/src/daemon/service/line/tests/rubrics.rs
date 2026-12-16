use super::*;
use crate::{protocol::line::StepAnswer, test_answers::step};
use polylogue_model::read::ItemKind;

fn population(d: &TestDaemon) -> String {
    let StepAnswer::Saved(kept) = step(line(
        d,
        "keep",
        json!({"selection":"sessions","all":true,"steps":[{"verb":"save"}]}),
    )) else {
        panic!("expected saved population")
    };
    kept.saved_rows.result.to_string()
}

#[test]
fn pass_coverage_is_kept_rows_minus_answered() {
    let d = two_sessions();
    let result = population(&d);
    let start = json!({"selection":result,"steps":[{"verb":"note","as":"rubric_run","text":"seed.activity"}]});
    for repeat in [false, true] {
        let StepAnswer::Wrote(outcome) = step(line(&d, "begin", start.clone())) else {
            panic!("expected run")
        };
        assert_eq!(outcome.repeat, repeat);
    }
    let run = "annotation:begin-1.2@begin-1.2";
    let answer = |n: u64, key: &str, value: Value| {
        json!({"kind":"rubric_value","key":key,"value":{"value":value},"links":[{"role":"about","reference":format!("{result}#{n}")},{"role":"origin","reference":run},{"role":"derived_from","reference":"annotation:begin-1.1@begin-1.1"}]}).to_string()
    };
    let progress = |id: &str| {
        let StepAnswer::Read(page) = step(line(
            &d,
            id,
            json!({"selection":run,"steps":[{"verb":"read"}]}),
        )) else {
            panic!("expected reading")
        };
        page.document
            .items
            .iter()
            .find_map(|item| match &item.kind {
                ItemKind::Other { data, .. } => data
                    .get("rubric_progress")
                    .map(|progress| progress["begin-1.2"].clone()),
                _ => None,
            })
            .unwrap()
    };
    assert_eq!(
        progress("empty"),
        json!({"rows":2,"answered":0,"remaining":2})
    );
    let input = [
        answer(0, "activity", json!("debugging")),
        answer(0, "confidence", json!(0.85)),
        answer(1, "activity", json!("absent")),
        answer(2, "activity", json!("writing")),
        answer(1, "abstain", json!(" ")),
    ]
    .join("\n");
    let StepAnswer::Annotated {
        accepted, refused, ..
    } = step(line(
        &d,
        "values",
        json!({"steps":[{"verb":"import-lines","lines":input}]}),
    ))
    else {
        panic!("expected answer lines")
    };
    assert_eq!(accepted, [1, 2]);
    assert_eq!(
        refused.iter().map(|e| e.line).collect::<Vec<_>>(),
        [3, 4, 5]
    );
    assert_eq!(
        progress("partial"),
        json!({"rows":2,"answered":1,"remaining":1})
    );
    step(line(
        &d,
        "abstain",
        json!({"steps":[{"verb":"import-lines","lines":answer(1,"abstain",json!("missing context"))}]}),
    ));
    assert_eq!(
        progress("complete"),
        json!({"rows":2,"answered":2,"remaining":0})
    );
    assert_eq!(count(&d, "annotations where kind:rubric_value"), 3);
    let replies = steps(
        &d,
        "withdraw-run",
        json!({"selection":run,"steps":[{"verb":"withdraw"}]}),
    );
    assert_eq!(replies[0]["outcome"]["undo"].as_array().unwrap().len(), 1);
    assert_eq!(count(&d, "annotations where kind:rubric_value"), 0);
    assert_eq!(count(&d, "annotations where kind:rubric_run"), 0);
    assert_eq!(count(&d, "annotations where kind:rubric"), 1);
}

#[test]
fn shipped_rubric_resolves_by_name_and_own_rubric_wins() {
    let d = two_sessions();
    let result = population(&d);
    let custom = json!({"kind":"rubric","key":"seed.activity","value":{"instructions":"Local question","unit_query":"sessions","fields":[{"name":"local","value_type":"boolean"}],"confidence":false,"abstain":false},"links":[]});
    step(line(
        &d,
        "local",
        json!({"steps":[{"verb":"import-lines","lines":custom.to_string()}]}),
    ));
    step(line(
        &d,
        "local-run",
        json!({"selection":result,"steps":[{"verb":"note","as":"rubric_run","text":"seed.activity"}]}),
    ));
    let stored = d
        .daemon
        .reads
        .reader()
        .unwrap()
        .annotation(&polylogue_model::RevisionReference::exact(
            "local-run-1".into(),
            "local-run-1".into(),
        ))
        .unwrap()
        .unwrap();
    assert_eq!(
        stored.fact.value.unwrap()["rubric"],
        "annotation:local-1@local-1"
    );
    assert_eq!(count(&d, "annotations where kind:rubric"), 1);
}
