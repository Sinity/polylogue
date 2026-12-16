use super::*;
use crate::{cli::picker::Source as _, test_daemon::Call};
use polylogue_model::{
    Author, Origin,
    authorship::{Authorship, Channel},
};

#[test]
fn picker_judges_the_listed_revision_through_the_daemon() {
    let d = crate::test_daemon::start("review");
    let client =
        crate::config::Startup::for_test(d.config.clone(), &d.dir.path().join("archive")).client;
    let created = Call::new(
        "rows",
        json!({"selection":"session:claude-code:s1","steps":[{"verb":"note","text":"proposal"}]}),
    )
    .authorship(Authorship {
        author: Author::AgentOrigin(Origin::new("codex").unwrap()),
        via: Channel::Mcp,
    })
    .answer(&d.daemon);
    let StepAnswer::WroteEach(note) = crate::test_answers::step(created) else {
        panic!("expected a note")
    };
    let root = note.id.unwrap();
    let selection = "annotations where kind:note";
    let arguments = json!({"selection":selection});
    let page = candidates(&Call::new("rows", arguments.clone()).answer(&d.daemon), 0).unwrap();
    let reference = &page.rows[0].reference;
    assert_eq!(reference, &format!("annotation:{root}@{root}"));
    let source = Source {
        client,
        selection: selection.into(),
        request: RunnableRequest::new("rows", arguments, "pick"),
        frozen: false,
        spool: Arc::default(),
        gather: Arc::default(),
    };
    for (action, state) in [
        ("accept", "accepted"),
        ("reject", "rejected"),
        ("defer", "deferred"),
    ] {
        let reply = source.judge(reference, action).unwrap();
        assert!(reply.contains("undo"), "{reply}");
        let listed = Call::new(
            "rows",
            json!({"selection":format!("{selection} judged:{state}")}),
        )
        .answer(&d.daemon);
        assert_eq!(listed.value().unwrap()["reply"]["count"], 1, "{listed:?}");
    }
}
