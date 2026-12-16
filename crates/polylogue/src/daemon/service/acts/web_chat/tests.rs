//! Web chats as recipients of `send`, `answer` and `start`
//! (docs/extension.md, Chat actions; docs/session-control.md).
use crate::test_daemon::{self, Call, TestDaemon};
use command_surface::Via;
use polylogue_model::authorship::{Authorship, Channel};
use polylogue_model::{Author, Origin};
use serde_json::{Value, json};

fn operator() -> Authorship {
    Authorship {
        author: Author::Operator,
        via: Channel::Cli,
    }
}

fn agent() -> Authorship {
    Authorship {
        author: Author::AgentOrigin(Origin::new("codex").unwrap()),
        via: Channel::Mcp,
    }
}

fn daemon() -> TestDaemon {
    let d = test_daemon::start("web chats");
    d.set("browser.actions", "on");
    d
}

/// One act step on `selection`; its acted value.
#[track_caller]
fn step(
    d: &TestDaemon,
    selection: &str,
    step: Value,
    surface: Via,
) -> Result<Value, command_surface::Failure> {
    let answer = Call::new("rows", json!({"selection": selection, "steps": [step]}))
        .authorship(operator())
        .channel(surface)
        .answer(&d.daemon);
    let report = crate::test_answers::line(answer);
    let outcome = &report["reply"]["steps"][0]["outcome"];
    if outcome["status"] == "failed" {
        return Err(serde_json::from_value(outcome["error"].clone()).unwrap());
    }
    Ok(outcome["reply"]["reply"].clone())
}

fn send(d: &TestDaemon, selection: &str, text: &str) -> Value {
    let sent = step(
        d,
        selection,
        json!({"verb": "send", "text": text}),
        Via::Cli,
    )
    .unwrap();
    sent["reached"][0]["action"].clone()
}

fn action(d: &TestDaemon, id: &str) -> polylogue_model::user::ChatAction {
    d.daemon
        .reads
        .reader()
        .unwrap()
        .chat_action(id)
        .unwrap()
        .unwrap()
}

fn claim(d: &TestDaemon, by: &str) -> Value {
    crate::test_answers::ok(Call::new("internal chat claim", json!({"by": by})).answer(&d.daemon))["action"].clone()
}

#[test]
fn send_to_web_chat_is_held_for_approval() {
    let d = test_daemon::start("web chats off");
    let refused = step(
        &d,
        "session:chatgpt:conv-9",
        json!({"verb": "send", "text": "and the same for the 2023 export"}),
        Via::Cli,
    )
    .unwrap_err();
    assert_eq!(refused.code.as_deref(), Some("browser_actions_off"));
    assert_eq!(
        refused.message,
        "chat actions are off; turn them on with `polylogue set browser.actions on`"
    );
    d.set("browser.actions", "on");

    let held = send(
        &d,
        "session:chatgpt:conv-9",
        "and the same for the 2023 export",
    );
    assert_eq!(held["status"], "awaiting_approval", "{held}");
    assert_eq!(held["conversation"], "conv-9");
    assert_eq!(held["submit"], true);
    assert_eq!(held["needs_approval"], true);
    assert!(
        held.get("model").is_none(),
        "the conversation keeps its own model"
    );
    // Held turns are not handed to the extension.
    assert_eq!(claim(&d, "ext-1"), Value::Null);

    // A pasted conversation URL the archive does not hold names its session.
    let pasted = send(
        &d,
        "https://chatgpt.com/c/conv-10",
        "a first turn from a link",
    );
    assert_eq!(pasted["status"], "awaiting_approval", "{pasted}");
    assert_eq!(pasted["conversation"], "conv-10");
    assert_eq!(pasted["provider"], "chatgpt");
}

#[test]
fn answer_allow_releases_held_turn() {
    let d = daemon();
    let held = send(&d, "session:chatgpt:conv-9", "go on");
    let id = held["id"].as_str().unwrap().to_owned();
    let allowed = step(
        &d,
        "session:chatgpt:conv-9",
        json!({"verb": "answer", "value": "allow"}),
        Via::Cli,
    )
    .unwrap();
    assert_eq!(allowed[0]["action"]["id"], id.as_str(), "{allowed}");
    assert_eq!(allowed[0]["action"]["status"], "queued");
    let decided = action(&d, &id);
    let event = decided
        .events
        .iter()
        .find(|e| e.kind == "approved")
        .unwrap();
    assert_eq!(event.by.as_deref(), Some("operator"));
    // Released: the extension takes it.
    assert_eq!(claim(&d, "ext-1")["id"], id.as_str());

    // The first answer wins; a late one is refused with what won.
    let late = step(
        &d,
        "session:chatgpt:conv-9",
        json!({"verb": "answer", "value": "deny"}),
        Via::Cli,
    )
    .unwrap_err();
    assert_eq!(late.code.as_deref(), Some("conflict"));
    assert_eq!(
        late.message,
        format!("already_answered: the held turn {id} was allowed by operator")
    );

    // deny cancels a held turn.
    let other = send(&d, "session:chatgpt:conv-11", "drop this");
    step(
        &d,
        "session:chatgpt:conv-11",
        json!({"verb": "answer", "value": "deny", "reason": "not now"}),
        Via::Cli,
    )
    .unwrap();
    let declined = action(&d, other["id"].as_str().unwrap());
    assert_eq!(
        declined.status(i64::MAX).0,
        polylogue_model::user::ChatStatus::Cancelled
    );
}

#[test]
fn mcp_answer_on_held_turn_refused() {
    let d = daemon();
    let held = send(&d, "session:chatgpt:conv-9", "post this");
    let refused = step(
        &d,
        "session:chatgpt:conv-9",
        json!({"verb": "answer", "value": "allow"}),
        Via::Mcp,
    )
    .unwrap_err();
    assert_eq!(refused.code.as_deref(), Some("refused"));
    assert_eq!(
        refused.message,
        "a held web chat turn is the operator's to answer: approve it in the browser or terminal"
    );
    let still = action(&d, held["id"].as_str().unwrap());
    assert_eq!(
        still.status(0).0,
        polylogue_model::user::ChatStatus::AwaitingApproval
    );
}

#[test]
fn web_chat_answer_retry_keeps_the_original_turn() {
    let d = daemon();
    let session = "session:chatgpt:conv-9";
    let first = send(&d, session, "first");
    let second = send(&d, session, "second");
    let answer = |id: &str, value: &str| {
        Call::new(
            "rows",
            json!({"selection": session, "steps": [{"verb": "answer", "value": value}]}),
        )
        .authorship(operator())
        .channel(Via::Cli)
        .id(id)
        .answer(&d.daemon)
    };
    let decided = |reply| match crate::test_answers::step(reply) {
        crate::protocol::line::StepAnswer::Acted(replies) => {
            serde_json::to_value(replies).unwrap()[0]["action"].clone()
        }
        other => panic!("expected an answer to a held turn, got {other:?}"),
    };
    let initial = decided(answer("same-answer", "deny"));
    assert_eq!(initial["id"], first["id"]);
    assert_eq!(initial["status"], "cancelled");
    assert_eq!(decided(answer("same-answer", "deny")), initial);
    let conflict = crate::test_answers::refusal(answer("same-answer", "allow"));
    assert_eq!(conflict.code.as_deref(), Some("conflict"));
    let next = action(&d, second["id"].as_str().unwrap());
    assert_eq!(
        next.status(0).0,
        polylogue_model::user::ChatStatus::AwaitingApproval
    );
    assert_eq!(decided(answer("fresh-answer", "deny"))["id"], second["id"]);
}

#[test]
fn restored_web_chat_answer_cannot_decide_a_local_held_turn() {
    let source = daemon();
    let session = "session:chatgpt:conv-9";
    let answer = || {
        Call::new(
            "rows",
            json!({"selection": session, "steps": [{"verb": "answer", "value": "deny"}]}),
        )
        .authorship(operator())
        .channel(Via::Cli)
        .id("portable-answer")
    };
    send(&source, session, "source turn");
    crate::test_answers::step(answer().answer(&source.daemon));
    let mut parent = None;
    source
        .daemon
        .reads
        .reader()
        .unwrap()
        .visit_authored(&mut |request| {
            if request.request.id == "portable-answer" {
                parent = Some(request.clone());
            }
            Ok(())
        })
        .unwrap();

    let target = daemon();
    let held = send(&target, session, "different local turn");
    target
        .daemon
        .writer()
        .archive()
        .restore_authored(parent.unwrap())
        .unwrap();
    let refusal = crate::test_answers::refusal(answer().answer(&target.daemon));
    assert_eq!(refusal.code.as_deref(), Some("conflict"));
    assert_eq!(refusal.message, "this archive did not accept the live line");
    assert_eq!(
        action(&target, held["id"].as_str().unwrap()).status(0).0,
        polylogue_model::user::ChatStatus::AwaitingApproval
    );
}

#[test]
fn web_chat_previews_check_eligibility_without_writing() {
    let d = test_daemon::start("web chat previews");
    let session = "session:chatgpt:conv-9";
    let preview = |step: Value, via: Via| {
        let line = crate::test_answers::ok(
            Call::new(
                "rows",
                json!({"selection": session, "dry_run": true, "steps": [step]}),
            )
            .authorship(operator())
            .channel(via)
            .answer(&d.daemon),
        );
        line["reply"]["steps"][0]["outcome"]["would"]
            .as_str()
            .unwrap()
            .to_owned()
    };
    let send_step = json!({"verb": "send", "text": "preview only"});
    let answer_step = json!({"verb": "answer", "value": "deny"});
    assert!(preview(send_step.clone(), Via::Cli).contains("refused: browser_actions_off:"));
    assert!(preview(answer_step.clone(), Via::Cli).contains("has no held turn to answer"));

    d.set("browser.actions", "on");
    assert!(preview(send_step, Via::Cli).contains("held for the operator's answer"));
    assert!(
        d.daemon
            .reads
            .reader()
            .unwrap()
            .chat_actions()
            .unwrap()
            .is_empty()
    );
    let held = send(&d, session, "awaiting approval");
    assert!(preview(answer_step.clone(), Via::Mcp).contains("is the operator's to answer"));
    assert!(preview(answer_step, Via::Cli).ends_with("its held web chat turn"));
    let still = action(&d, held["id"].as_str().unwrap());
    assert_eq!(
        still.status(0).0,
        polylogue_model::user::ChatStatus::AwaitingApproval
    );
}

fn start(d: &TestDaemon, arguments: Value, authorship: Authorship) -> Value {
    crate::test_answers::ok(
        Call::new("start", arguments)
            .authorship(authorship)
            .answer(&d.daemon),
    )["action"]
        .clone()
}

#[test]
fn start_in_chatgpt_leaves_draft() {
    let d = daemon();
    let draft = start(
        &d,
        json!({"text": "Summarise the attached notes", "in": "chatgpt", "model": "GPT X", "project": "g-p-morrow"}),
        operator(),
    );
    assert_eq!(draft["status"], "queued", "{draft}");
    assert_eq!(draft["submit"], false);
    assert_eq!(draft["conversation"], Value::Null);
    assert_eq!(draft["project"], "g-p-morrow");
    let id = draft["id"].as_str().unwrap().to_owned();
    let claimed = crate::test_answers::ok(
        Call::new("internal chat claim", json!({"by":"ext-1"})).answer(&d.daemon),
    );
    assert_eq!(claimed["action"]["id"], id.as_str());
    let report = |update: Value| {
        Call::new(
            "internal chat report",
            json!({"id": id, "claim": claimed["grant"]["claim"], "update": update}),
        )
        .answer(&d.daemon)
    };
    assert!(matches!(
        report(json!({"outcome":"begin_submit", "binding":{"tab":1,"document":"doc","scope":"account"}})).outcome,
        command_surface::Outcome::Error(_)
    ));
    assert_eq!(
        crate::test_answers::ok(report(
            json!({"outcome":"drafted","model":"GPT X","url":"https://chatgpt.com/","attachment_count":0})
        ))["action"]["status"],
        "drafted"
    );
}

#[test]
fn start_submit_sends_new_conversation() {
    let d = daemon();
    let sent = start(
        &d,
        json!({"text": "compare these two retry strategies", "in": "chatgpt", "submit": true}),
        operator(),
    );
    assert_eq!(sent["status"], "queued", "{sent}");
    assert_eq!(sent["submit"], true);
    assert_eq!(sent["needs_approval"], false);
    assert_eq!(claim(&d, "ext-1")["id"], sent["id"]);

    let via_model = start(
        &d,
        json!({"text":"model request","in":"chatgpt","submit":true}),
        Authorship {
            author: Author::Operator,
            via: Channel::Mcp,
        },
    );
    assert_eq!(via_model["status"], "awaiting_approval", "{via_model}");
    assert!(claim(&d, "ext-2").is_null());

    // Anyone else's submit is held for the operator's answer.
    let held = start(
        &d,
        json!({"text": "an agent's new conversation", "in": "chatgpt", "submit": true}),
        agent(),
    );
    assert_eq!(held["status"], "awaiting_approval", "{held}");
    assert_eq!(held["needs_approval"], true);
}
