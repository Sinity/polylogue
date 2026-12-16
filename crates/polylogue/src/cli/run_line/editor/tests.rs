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
