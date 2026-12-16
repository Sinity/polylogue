use super::*;
use crate::{
    protocol::line::StepAnswer,
    test_answers::{read, step},
};
use polylogue_model::{RevisionReference, read::ItemKind};

#[test]
fn blind_compare_shows_labels_and_maps_a_judgment_to_the_kept_rows() {
    let d = two_sessions();
    let StepAnswer::Saved(kept) = step(line(
        &d,
        "population",
        json!({"selection":"sessions","steps":[{"verb":"save"}]}),
    )) else {
        panic!("expected saved sessions")
    };
    let result = kept.saved_rows.result;
    let request = json!({"selection":result,"steps":[{"verb":"read","view":"compare","blind":true,"seed":7}]});
    let answer = line(&d, "compare", request.clone());
    let wire = serde_json::to_string(answer.value().unwrap()).unwrap();
    assert!(!wire.contains("claude-code"), "{wire}");
    let first = read(answer);
    assert_eq!(first.document.items.len(), 2);
    let ItemKind::Comparison { columns, .. } = &first.document.items[0].kind else {
        panic!("expected comparison")
    };
    assert_eq!(
        columns.iter().map(|c| c.label.as_str()).collect::<Vec<_>>(),
        ["A", "B"]
    );
    let again = read(line(&d, "repeat", request));
    assert_eq!(first.document.items, again.document.items);
    let judge = json!({"selection":result,"steps":[{"verb":"judge","verdict":"A","on":"correctness","seed":7}]});
    let StepAnswer::Wrote(written) = step(line(&d, "choose", judge)) else {
        panic!("expected comparison")
    };
    let row = d
        .daemon
        .reads
        .reader()
        .unwrap()
        .annotation(&RevisionReference::exact(written.id.clone(), written.id))
        .unwrap()
        .unwrap()
        .fact;
    let value = row.value.unwrap();
    let labels = &value["blind"]["labels"];
    let mut selected = [labels["A"].as_str().unwrap(), labels["B"].as_str().unwrap()];
    selected.sort();
    assert_eq!(
        selected,
        ["session:claude-code:s1", "session:claude-code:s2"]
    );
    assert_eq!(
        value["verdict"],
        format!("prefer:{}", labels["A"].as_str().unwrap())
    );
    assert_eq!(value["blind"]["result"], result);
    assert_eq!(value["blind"]["seed"], 7);
    assert!(
        value["blind"]["hidden"]
            .as_array()
            .unwrap()
            .contains(&json!("model"))
    );
}

#[test]
fn blind_refused_without_kept_result() {
    let d = two_sessions();
    let error = refusal(line(
        &d,
        "blind-live",
        json!({"selection":"sessions","steps":[{"verb":"read","view":"compare","blind":true}]}),
    ));
    assert!(error.message.contains("save"), "{error:?}");
}

#[test]
fn compare_aligns_by_prompt() {
    let d = test_daemon::start_with_sources_and_workers(
        "same prompt",
        &|home| {
            std::fs::write(
                home.join(".claude/projects/-p/s2.jsonl"),
                polylogue_testkit::claude_user("u2", "s2", "same prompt"),
            )
            .unwrap();
        },
        1,
        2,
    );
    let page = read(line(
        &d,
        "compare",
        json!({"references":["session:claude-code:s1","session:claude-code:s2"],"steps":[{"verb":"read","view":"compare","align":"prompt"}]}),
    ));
    let [item] = page.document.items.as_slice() else {
        panic!("{:?}", page.document.items)
    };
    let ItemKind::Comparison { prompt, columns } = &item.kind else {
        panic!("expected comparison")
    };
    assert_eq!(prompt.as_deref(), Some("same prompt"));
    assert_eq!(columns.len(), 2);
    assert!(columns.iter().all(|c| c.answer.is_none()));
}
