use super::*;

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
    let request = RunnableRequest::new(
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
        let request = RunnableRequest::new(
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
