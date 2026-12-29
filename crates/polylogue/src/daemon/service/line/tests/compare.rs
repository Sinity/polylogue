use super::*;
use crate::{
    protocol::line::StepAnswer,
    test_answers::{read, step},
};
use polylogue_model::{RevisionReference, read::ItemKind};

#[test]
fn blind_compare_shows_labels_and_maps_a_judgment_to_the_kept_rows() {
    let d = repeated();
    let StepAnswer::Saved(kept) = step(line(
        &d,
        "population",
        json!({"selection":"sessions","all":true,"steps":[{"verb":"save"}]}),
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
    let again = read(line(&d, "repeat", request.clone()));
    assert_eq!(first.document.items, again.document.items);
    let mut paged = request;
    paged["steps"][0]["budget"] = json!(1);
    let small = read(line(&d, "small", paged));
    let next = small.document.footer.next.unwrap().request;
    let judge = json!({"selection":result,"steps":[{"verb":"judge","verdict":"A","on":"correctness","seed":7}]});
    let StepAnswer::Wrote(written) = step(line(&d, "choose", judge)) else {
        panic!("expected comparison")
    };
    // The judgment changes the read position. Restart the same blind
    // comparison without replaying the cursor or choosing new labels.
    let error = crate::test_answers::refusal(Call::from_request(&next).answer(&d.daemon));
    assert_eq!(error.code.as_deref(), Some("stale_cursor"));
    let Some(command_surface::Suggestion::Request(restart)) = error.suggestion() else {
        panic!("{error:?}")
    };
    assert_ne!(restart.request_id, next.request_id);
    let step = &restart.arguments["steps"][0];
    assert!(step["cursor"].is_null());
    assert_eq!(step["seed"], 7);
    assert_eq!(step["blind"], true);
    let restarted = read(Call::from_request(restart).answer(&d.daemon));
    assert_eq!(restarted.document.items, small.document.items);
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
    let winner = match columns[0].answer.as_deref() {
        Some("red") => "session:claude-code:s1",
        Some("blue") => "session:claude-code:s2",
        answer => panic!("unexpected first answer {answer:?}"),
    };
    assert_eq!(labels["A"], winner);
    assert_eq!(value["verdict"], format!("prefer:{winner}"));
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

fn repeated() -> TestDaemon {
    use polylogue_testkit::{claude_assistant, claude_user};
    test_daemon::start_with_sources_and_workers(
        "same prompt",
        &|home| {
            for (id, first, second) in [("s1", "red", "orange"), ("s2", "blue", "green")] {
                let records = [
                    claude_user(&format!("{id}u1"), id, "same prompt"),
                    claude_assistant(&format!("{id}a1"), id, first),
                    claude_user(&format!("{id}u2"), id, "same prompt")
                        .replace("10:00:00", "10:00:02"),
                    claude_assistant(&format!("{id}a2"), id, second)
                        .replace("10:00:01", "10:00:03"),
                ];
                std::fs::write(
                    home.join(format!(".claude/projects/-p/{id}.jsonl")),
                    records.concat(),
                )
                .unwrap();
            }
        },
        7,
        2,
    )
}

#[test]
fn compare_aligns_by_prompt() {
    let d = repeated();
    let page = read(line(
        &d,
        "compare",
        json!({"references":["session:claude-code:s1","session:claude-code:s2"],"steps":[{"verb":"read","view":"compare","align":"prompt"}]}),
    ));
    assert_eq!(page.document.items.len(), 2);
    for (item, expected) in page
        .document
        .items
        .iter()
        .zip([["red", "blue"], ["orange", "green"]])
    {
        let ItemKind::Comparison { prompt, columns } = &item.kind else {
            panic!("expected comparison")
        };
        assert_eq!(prompt.as_deref(), Some("same prompt"));
        assert_eq!(
            columns
                .iter()
                .map(|c| c.answer.as_deref().unwrap())
                .collect::<Vec<_>>(),
            expected
        );
    }
}

#[test]
fn judge_defer_on_revision_and_disagreement_after_import() {
    use polylogue_model::{
        Author, Origin,
        authorship::{Authorship, Channel},
    };
    let d = two_sessions();
    let StepAnswer::WroteEach(written)=step(Call::new("rows",json!({"selection":"session:claude-code:s1","steps":[{"verb":"note","text":"proposal"}]})).id("proposal").authorship(Authorship{author:Author::AgentOrigin(Origin::new("codex").unwrap()),via:Channel::Mcp}).answer(&d.daemon)) else {panic!("expected note")};
    let id = written.id.unwrap();
    let exact = format!("annotation:{id}@{id}");
    let StepAnswer::Wrote(judged)=step(Call::new("rows",json!({"selection":exact,"steps":[{"verb":"judge","verdict":"defer","reason":"missing evidence"}]})).id("opinion").authorship(test_daemon::operator()).answer(&d.daemon)) else {panic!("expected judgment")};
    assert_eq!(count(&d, "annotations where kind:note judged:deferred"), 1);
    let mut other = d
        .daemon
        .reads
        .reader()
        .unwrap()
        .annotation(&RevisionReference::exact(judged.id.clone(), judged.id))
        .unwrap()
        .unwrap()
        .fact;
    assert_eq!(other.key.as_deref(), Some("deferred"));
    assert_eq!(other.about().next().unwrap().to_string(), exact);
    other.id = "independent".into();
    other.root = other.id.clone();
    other.machine = "another".into();
    other.key = Some("accepted".into());
    other.value = None;
    d.daemon
        .writer()
        .archive()
        .restore_annotation(other, None)
        .unwrap();
    assert_eq!(count(&d, "annotations where kind:note judged:conflict"), 1);
    assert_eq!(count(&d, "annotations where kind:judgment key:conflict"), 0);
    assert_eq!(count(&d, "annotations where kind:judgment"), 2);
}

#[test]
fn judge_accepts_multiple_proposals_without_comparing_them() {
    use polylogue_model::{
        Author, Origin,
        authorship::{Authorship, Channel},
    };
    let d = two_sessions();
    let notes = ["s1","s2"].map(|id| {
        let request=json!({"selection":format!("session:claude-code:{id}"),"steps":[{"verb":"note","text":"proposal"}]});
        let answer=Call::new("rows",request).id(id).authorship(Authorship{author:Author::AgentOrigin(Origin::new("codex").unwrap()),via:Channel::Mcp}).answer(&d.daemon);
        let StepAnswer::WroteEach(written)=step(answer) else {panic!("expected note")};
        let root=written.id.unwrap();
        format!("annotation:{root}@{root}")
    });
    let request = json!({"references":notes,"steps":[{"verb":"judge","verdict":"accept"}]});
    let answer = Call::new("rows", request)
        .id("accept-both")
        .authorship(test_daemon::operator())
        .answer(&d.daemon);
    assert!(matches!(step(answer), StepAnswer::Wrote(_)));
    assert_eq!(count(&d, "annotations where kind:note judged:accepted"), 2);
}
