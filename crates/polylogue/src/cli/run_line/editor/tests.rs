use super::*;

fn edit_line(operation: &str, arguments: Value, id: &str) -> Request<Rows> {
    let sent = RunnableRequest::new(operation, arguments, id);
    Request {
        operation: sent.operation,
        arguments: serde_json::from_value(sent.arguments).unwrap(),
        request_id: sent.request_id,
        deadline: sent.deadline,
        budget_tokens: sent.budget_tokens,
        cursor: sent.cursor,
        fresh: sent.fresh,
        format: sent.format,
    }
}

#[test]
fn retry_only_changed_refusals_and_never_rewrite_a_success() {
    let mut notes = vec![note("annotation:a@a", "one"), note("annotation:b@b", "two")];
    let original = print_notes(&notes);
    assert!(changes(&notes, &original).unwrap().is_empty());
    let edited = original.replace("one", "ONE").replace("two", "TWO");
    let changed = changes(&notes, &edited).unwrap();
    assert_eq!(changed.len(), 2);
    let refused = polylogue_model::user::StaleBase {
        reference: "annotation:b@b".into(),
        current: vec!["annotation:b@new".into()],
    };
    notes = retry(changed, &[refused]).unwrap();
    let copy = print_notes(&notes);
    assert!(!copy.contains("ONE"));
    assert!(copy.contains("TWO"));
    assert!(changes(&notes, &copy).unwrap().is_empty());
    assert_eq!(
        changes(&notes, &copy.replace("TWO", "resolved")).unwrap(),
        [("annotation:b@new".into(), "resolved".into())]
    );
    assert!(changes(&notes, &copy.replace("annotation:b@new", "annotation:a@a")).is_err());
}

#[test]
fn editor_writes_only_changed_notes_through_the_socket() {
    let d = crate::test_daemon::start("review");
    let mut client =
        crate::config::Startup::for_test(d.config.clone(), &d.dir.path().join("archive")).client;
    let reply = crate::test_answers::step(
        crate::test_daemon::Call::new(
            "rows",
            json!({
                "selection":"session:claude-code:s1","steps":[{"verb":"note","text":"draft"}]
            }),
        )
        .id("create")
        .answer(&d.daemon),
    );
    let StepAnswer::WroteEach(written) = reply else {
        panic!("{reply:?}")
    };
    let target = format!("annotation:{}", written.id.unwrap());
    let request = edit_line(
        "rows",
        json!({"selection":target,"steps":[{"verb":"edit"}]}),
        "editor-test",
    );
    client.editor = Some("true".into());
    run(request.clone(), &client).unwrap();
    assert!(
        d.daemon
            .reads
            .reader()
            .unwrap()
            .user_request("editor-test")
            .unwrap()
            .is_none()
    );
    client.editor = Some("sed -i s/draft/final/g".into());
    run(request, &client).unwrap();
    let Reference::Annotation(base) = Reference::parse(&target).unwrap() else {
        panic!()
    };
    let stored = d
        .daemon
        .reads
        .reader()
        .unwrap()
        .annotation(&base)
        .unwrap()
        .unwrap();
    assert_eq!(stored.fact.text(), Some("final"));
}

#[test]
fn editor_reopens_with_refusals_and_writes_nothing_unchanged() {
    use crate::test_daemon::Call;
    for resolve in [false, true] {
        let d = crate::test_daemon::start("review");
        let client =
            crate::config::Startup::for_test(d.config.clone(), &d.dir.path().join("archive"))
                .client;
        let StepAnswer::WroteEach(written) = crate::test_answers::step(
            Call::new(
                "rows",
                json!({
                    "selection":"session:claude-code:s1","steps":[{"verb":"note","text":"draft"}]
                }),
            )
            .id("create")
            .answer(&d.daemon),
        ) else {
            panic!("missing note")
        };
        let target = format!("annotation:{}", written.id.unwrap());
        let request = edit_line(
            "rows",
            json!({"selection":target,"steps":[{"verb":"edit"}]}),
            "stale",
        );
        let mut opens = 0;
        edit(request,&client,|_,before|{
            opens+=1;
            match opens {
                1=>{
                    let reply=crate::test_answers::step(Call::new("rows",json!({"selection":target,"steps":[{"verb":"edit","text":"concurrent"}]})).id("other").answer(&d.daemon));
                    assert!(matches!(reply,StepAnswer::Revised(_)));
                    Ok(before.replace("draft","proposal"))
                }
                2=>{
                    assert!(before.contains("proposal") && before.contains("refused"),"{before}");
                    Ok(if resolve {before.replace("proposal","resolved")}else{before.to_owned()})
                }
                _=>panic!("unexpected retry {before}"),
            }
        }).unwrap();
        assert_eq!(opens, 2);
        let Reference::Annotation(root) = Reference::parse(&target).unwrap() else {
            panic!()
        };
        let reader = d.daemon.reads.reader().unwrap();
        // The line records its resolved selection. Its refused edit step
        // must never commit, even when a subsequent edit succeeds.
        assert!(matches!(
            reader.user_request("stale").unwrap().unwrap().write,
            polylogue_model::user::UserWrite::ResolveLine { .. }
        ));
        assert!(reader.user_request("stale-1").unwrap().is_none());
        assert_eq!(
            reader.annotation(&root).unwrap().unwrap().fact.text(),
            Some(if resolve { "resolved" } else { "concurrent" })
        );
    }
}

#[test]
fn edit_opens_editor_and_reopens_only_the_refused_page_note() {
    use crate::test_daemon::Call;
    for insert in [false, true] {
        let test = crate::test_daemon::start("review");
        let client =
            crate::config::Startup::for_test(test.config.clone(), &test.dir.path().join("archive"))
                .client;
        let apply = |step: serde_json::Value| {
            crate::test_answers::step(
                Call::new("rows", json!({"selection":"page:plan","steps":[step]}))
                    .answer(&test.daemon),
            )
        };
        apply(json!({"verb":"note","text":"Plan","as":"page"}));
        apply(json!({"verb":"note","text":"draft","section":"Steps"}));
        let req = edit_line(
            "rows",
            json!({"selection":"page:plan","steps":[{"verb":"edit"}]}),
            "edit-plan",
        );
        let mut opens = 0;
        edit(req, &client, |_, before| {
            opens += 1;
            match opens {
                1 => {
                    apply(json!({"verb":"edit","text":before.replace("draft","concurrent")}));
                    let mut proposal = before.replace("draft", "proposal");
                    if insert {
                        proposal = proposal.replace("## Steps\n", "## Steps\n\nInserted once\n");
                    }
                    Ok(proposal)
                }
                2 => {
                    assert!(
                        before.contains("refused") && before.contains("proposal"),
                        "{before}"
                    );
                    assert_eq!(before.matches("Inserted once").count(), usize::from(insert));
                    Ok(before.replace("proposal", "resolved"))
                }
                _ => panic!("unexpected retry {before}"),
            }
        })
        .unwrap();
        assert_eq!(opens, 2);
        let StepAnswer::Read(result) = apply(json!({"verb":"read"})) else {
            panic!("expected a page")
        };
        let current = crate::print::read(&result, command_surface::Via::Cli);
        assert!(current.contains("resolved"), "{current}");
        assert_eq!(
            current.matches("Inserted once").count(),
            usize::from(insert),
            "{current}"
        );
    }
}

#[test]
fn editor_reopens_a_refused_move_without_reinserting_the_new_note() {
    use crate::test_daemon::Call;
    use polylogue_model::markdown::{parse_working_copy, print_working_copy};
    let test = crate::test_daemon::start("review");
    let client =
        crate::config::Startup::for_test(test.config.clone(), &test.dir.path().join("archive"))
            .client;
    let apply = |step: serde_json::Value| {
        crate::test_answers::step(
            Call::new("rows", json!({"selection":"page:plan","steps":[step]})).answer(&test.daemon),
        )
    };
    apply(json!({"verb":"note","text":"Plan","as":"page"}));
    for text in ["First", "Second", "Third"] {
        apply(json!({"verb":"note","text":text,"section":"Steps"}));
    }
    let req = edit_line(
        "rows",
        json!({"selection":"page:plan","steps":[{"verb":"edit"}]}),
        "move-plan",
    );
    let mut opens = 0;
    edit(req, &client, |_, before| {
        opens += 1;
        let mut copy = parse_working_copy(before).unwrap();
        match opens {
            1 => {
                let mut other = copy.clone();
                other.blocks[1..].rotate_left(1);
                apply(json!({"verb":"edit","text":print_working_copy(&other)}));
                copy.blocks.swap(1, 2);
                copy.blocks.insert(
                    1,
                    Block {
                        slot: None,
                        body: BlockBody::New {
                            text: "Inserted once".into(),
                        },
                    },
                );
            }
            2 => {
                assert!(before.contains("refused"), "{before}");
                assert!(copy.blocks.iter().all(|block| block.slot.is_some()));
                assert_eq!(before.matches("Inserted once").count(), 1);
                assert!(
                    before.find("Second").unwrap() < before.find("First").unwrap()
                        && before.find("First").unwrap() < before.find("Third").unwrap(),
                    "{before}"
                );
            }
            _ => panic!("unexpected retry {before}"),
        }
        Ok(print_working_copy(&copy))
    })
    .unwrap();
    assert_eq!(opens, 2);
    let StepAnswer::Read(result) = apply(json!({"verb":"read"})) else {
        panic!("expected a page")
    };
    let current = crate::print::read(&result, command_surface::Via::Cli);
    assert_eq!(current.matches("Inserted once").count(), 1);
    assert!(
        current.find("Second").unwrap() < current.find("First").unwrap()
            && current.find("First").unwrap() < current.find("Third").unwrap(),
        "{current}"
    );
}
