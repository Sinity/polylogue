use super::*;

fn authored(d: &TestDaemon, id: &str, text: &str) -> command_surface::Answer<Value> {
    Call::new(
        "rows",
        json!({"selection":"session:claude-code:s1","steps":[{"verb":"note","text":text}]}),
    )
    .id(id)
    .by_operator()
    .answer(&d.daemon)
}

fn listing(d: &TestDaemon) -> command_surface::Answer<Value> {
    crate::test_answers::listing(test_daemon::call(
        &d.daemon,
        "rows",
        json!({"selection":"deliveries","fields":["id"]}),
    ))
}
fn deliveries(d: &TestDaemon) -> Vec<Value> {
    let answer = crate::test_answers::ok(listing(d));
    answer["rows"].as_array().unwrap().clone()
}

#[test]
fn markup_send_once_per_marker() {
    let d = test_daemon::start("send an authored note");
    let text =
        "@[claude-code:absent] first\n  second line\n@[claude-code:absent] first\n  second line";
    let first = authored(&d, "markers", text);
    let sent = deliveries(&d);
    assert_eq!(sent.len(), 2, "{first:?}");
    assert_ne!(sent[0]["id"], sent[1]["id"]);
    let again = authored(&d, "markers", text);
    assert_eq!(deliveries(&d), sent, "{again:?}");
    let another = authored(&d, "another", text);
    assert_eq!(deliveries(&d).len(), 4, "{another:?}");
}

#[test]
fn bare_alias_text_sends_nothing() {
    let d = test_daemon::start("plain text");
    let answer = authored(
        &d,
        "plain",
        "@reviewer look here\n> @[claude-code:absent] quote\n\n    @[claude-code:absent] example\n\n```\n@[claude-code:absent] fenced\n```",
    );
    assert!(answer.value().is_some(), "{answer:?}");
    assert_eq!(crate::test_answers::empty(listing(&d))["rows"], json!([]));
}

#[test]
fn markup_send_requires_act_access_even_inside_a_note() {
    let access = |text: &str| {
        let request = command_surface::RunnableRequest::new(
            "rows",
            json!({"selection":"session:claude-code:s1","steps":[{"verb":"note","text":text}]}),
            "marker",
        );
        crate::commands::declarations().request_access(&request)
    };
    assert_eq!(
        access("@[sessions] hello"),
        Some(command_surface::Access::Permanent)
    );
    assert_eq!(
        access("@[@member] hello"),
        Some(command_surface::Access::Permanent)
    );
    assert_eq!(
        access("a note\n> @[sessions] hello"),
        Some(command_surface::Access::Write)
    );
}

#[test]
fn editing_the_surrounding_prose_does_not_repeat_a_send() {
    use crate::protocol::line::StepAnswer;
    let d = test_daemon::start("message editing");
    let StepAnswer::WroteEach(written) =
        crate::test_answers::step(authored(&d, "draft", "@[claude-code:absent] review this"))
    else {
        panic!("expected a written note")
    };
    let target = format!("annotation:{}", written.id.unwrap());
    let edit = |id: &str, text: &str| {
        Call::new(
            "rows",
            json!({"selection":target,"steps":[{"verb":"edit","text":text}]}),
        )
        .id(id)
        .by_operator()
        .answer(&d.daemon)
    };
    let first = deliveries(&d);
    assert_eq!(first.len(), 1);
    let changed = edit(
        "reword",
        "new introduction\n@[claude-code:absent] review this",
    );
    assert!(!changed.is_error(), "{changed:?}");
    assert_eq!(deliveries(&d), first);
    let added = edit(
        "add",
        "new introduction\n@[claude-code:absent] review this\n@[claude-code:absent] one more",
    );
    assert_eq!(deliveries(&d).len(), 2, "{added:?}");
}

#[test]
fn member_address_prefers_shared_pages_then_global_and_lists_ambiguity() {
    use polylogue_model::{
        Reference, SessionId,
        annotation::{AnnotationKind, LinkRole, NewAnnotation, NewAnnotationLink},
        user::UserWrite,
    };
    let d = two_sessions();
    let sender = SessionId::parse("claude-code:s1").unwrap();
    let other = SessionId::parse("claude-code:s2").unwrap();
    let bind = |name: &str, alias: &str, session: &SessionId, page: Option<&str>| {
        let mut links = vec![NewAnnotationLink {
            role: LinkRole::About,
            reference: Reference::Session(session.clone()),
        }];
        if let Some(page) = page {
            links.push(NewAnnotationLink {
                role: LinkRole::MemberOf,
                reference: Reference::parse(page).unwrap(),
            });
        }
        let invocation =
            d.daemon
                .invocation(&polylogue_reading::operation::Context::worker_authorship(
                    "test",
                ));
        d.daemon
            .writer()
            .archive()
            .user(invocation.request(
                name.into(),
                UserWrite::Assert {
                    annotations: vec![NewAnnotation {
                        kind: AnnotationKind::Member,
                        key: Some(alias.into()),
                        value: None,
                        valid_until: None,
                        links,
                    }],
                },
            ))
            .unwrap();
    };
    let resolve = |sender: Option<&SessionId>| {
        d.daemon
            .reads
            .reader()
            .unwrap()
            .member_session("reviewer", sender)
    };
    bind("me", "author", &sender, Some("page:design"));
    bind("peer", "reviewer", &other, Some("page:design"));
    assert_eq!(resolve(None).unwrap(), other);
    bind(
        "elsewhere",
        "reviewer",
        &SessionId::parse("claude-code:s3").unwrap(),
        Some("page:tests"),
    );
    let Err(polylogue_store::StoreError::Ambiguous { candidates, .. }) = resolve(None) else {
        panic!("expected two possible recipients")
    };
    assert_eq!(
        candidates,
        ["session:claude-code:s2", "session:claude-code:s3"]
    );
    bind("global", "reviewer", &sender, None);
    assert_eq!(resolve(None).unwrap(), sender);
    assert_eq!(resolve(Some(&sender)).unwrap(), other);
}

#[test]
fn a_member_note_names_the_session_its_alias_reaches() {
    let d = two_sessions();
    let note = |id: &str, step: Value| {
        line(
            &d,
            id,
            json!({"selection":"session:claude-code:s2","steps":[step]}),
        )
    };
    let named = note(
        "alias",
        json!({"verb":"note","text":"reviewer","as":"member"}),
    );
    assert!(!named.is_error(), "{named:?}");
    let reached = d
        .daemon
        .reads
        .reader()
        .unwrap()
        .member_session("reviewer", None)
        .unwrap();
    assert_eq!(reached.to_string(), "claude-code:s2");
    let twice = note(
        "two names",
        json!({"verb":"note","text":"reviewer","as":"member","key":"other"}),
    );
    assert!(
        matches!(
            &twice.outcome,
            command_surface::Outcome::ErrorAfter { error, .. }
                if error.to_string().contains("takes its key from its text")
        ),
        "{twice:?}"
    );
}
