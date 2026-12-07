use super::*;
use crate::test_daemon;

fn at(text: &str) -> polylogue_model::WallClock {
    polylogue_model::WallClock::fixed(text.parse().unwrap())
}

fn s1() -> SessionId {
    SessionId::parse("claude-code:s1").unwrap()
}

fn invocation(d: &test_daemon::TestDaemon) -> Invocation {
    d.daemon
        .invocation(&polylogue_reading::operation::Context::worker_authorship(
            "acts-test",
        ))
}

/// A prepared message to `s1`, as a message to a running session leaves it.
fn prepared(d: &test_daemon::TestDaemon, id: &str, text: &str) {
    author(
        &d.daemon,
        &invocation(d),
        id.into(),
        UserWrite::Deliver(Delivery {
            recipient_kind: "session".into(),
            recipient_id: Some("claude-code:s1".into()),
            sender: DeliverySender::Send,
            event: DeliveryEvent::Message,
            cwd: None,
            text: text.into(),
            refs: vec![],
            left_out: vec![],
            read_position: None,
        }),
    )
    .unwrap();
}

fn claim_ids(d: &test_daemon::TestDaemon) -> Vec<String> {
    let answer =
        crate::test_daemon::Call::new("internal mail-claim", serde_json::json!({"session": s1()}))
            .authorship(invocation(d).authorship)
            .channel(command_surface::Via::Hook)
            .answer(&d.daemon);
    crate::test_answers::json(answer)["deliveries"]
        .as_array()
        .unwrap()
        .iter()
        .map(|i| i["id"].as_str().unwrap().to_owned())
        .collect()
}

/// Concurrent claims of one session hand each pending delivery over
/// exactly once and lower the flag.
#[test]
fn concurrent_claims_hand_each_delivery_over_once() {
    let d = test_daemon::start_with_clock("mailbox", at("2026-03-01T10:05:00Z"));
    prepared(&d, "message-a", "first");
    prepared(&d, "message-b", "second");
    crate::mailbox::raise(d.daemon.acts.mail(), &s1()).unwrap();
    let claimed: Vec<String> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..4).map(|_| scope.spawn(|| claim_ids(&d))).collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().unwrap())
            .collect()
    });
    let mut sorted = claimed.clone();
    sorted.sort();
    assert_eq!(sorted, ["message-a", "message-b"]);
    assert!(!crate::mailbox::raised(d.daemon.acts.mail(), &s1()));
    assert!(
        claim_ids(&d).is_empty(),
        "a claimed delivery is never sent again"
    );
    // The hook records `delivered` once it has written the text; until
    // then the claim is `unknown`, and nothing hands it out again.
    let reader = d.daemon.reads.reader().unwrap();
    let (row, _) = reader.delivery("message-a").unwrap().unwrap();
    assert_eq!(row.events, ["unknown"]);
}

/// The `deliveries` unit's outcome of one delivery.
fn outcome(d: &test_daemon::TestDaemon, id: &str) -> serde_json::Value {
    let answer = crate::test_daemon::Call::new(
        "rows",
        serde_json::json!({"selection": format!("deliveries where id:{id}"), "fields": ["id", "outcome"]}),
    )
    .answer(&d.daemon);
    // Right after a restart the answer is degraded while folders are checked.
    let rows = crate::test_answers::listing(answer)
        .value()
        .expect("the deliveries listing answers")["rows"]
        .clone();
    assert_eq!(rows.as_array().map(Vec::len), Some(1), "{rows}");
    rows[0]["outcome"].clone()
}

/// A claim is committed before the hook gets the text: after a restart
/// between the hand-over and the receipt, the message is neither handed out
/// again nor marked `not_sent` by the start's sweep of pending messages, and
/// stays `unknown` until the late receipt resolves it.
#[test]
fn a_claimed_message_survives_a_restart_unresolved_and_is_not_offered_again() {
    let mut d = test_daemon::start_with_clock("mailbox", at("2026-03-01T10:05:00Z"));
    prepared(&d, "message-a", "first");
    crate::mailbox::raise(d.daemon.acts.mail(), &s1()).unwrap();
    assert_eq!(claim_ids(&d), ["message-a"]);
    assert_eq!(outcome(&d, "message-a"), "unknown");
    d.restart();
    crate::mailbox::raise(d.daemon.acts.mail(), &s1()).unwrap();
    assert!(
        claim_ids(&d).is_empty(),
        "a claim is never handed out twice"
    );
    assert_eq!(outcome(&d, "message-a"), "unknown");
    // The hook's receipt, late; a repeat of it changes nothing.
    for request in ["receipt-a", "receipt-a"] {
        crate::test_answers::ok(
            crate::test_daemon::Call::new(
                "internal delivery-event",
                serde_json::json!({"delivery": "message-a", "outcome": "delivered"}),
            )
            .id(request)
            .channel(command_surface::Via::Hook)
            .answer(&d.daemon),
        );
    }
    crate::test_answers::ok(
        crate::test_daemon::Call::new(
            "set",
            serde_json::json!({"key":"drive.client_id","value":"synthetic-client"}),
        )
        .answer(&d.daemon),
    );
    assert_eq!(outcome(&d, "message-a"), "delivered");
    let reader = d.daemon.reads.reader().unwrap();
    let (row, _) = reader.delivery("message-a").unwrap().unwrap();
    assert_eq!(row.events.len(), 2, "{:?}", row.events);
    assert_eq!(row.outcome(), Some(DeliveryOutcome::Delivered));
}

/// A message is refused, and the refusal recorded, when no channel reaches
/// the session: a live message to a session that ended, or a session whose
/// harness shows no hook.
#[test]
fn a_message_with_no_channel_is_refused_and_recorded() {
    let send = |d: &test_daemon::TestDaemon, live: bool| {
        crate::test_answers::json(
            super::send(
                &d.daemon,
                &invocation(d),
                &polylogue_store::user_writes::new_request_id(),
                "@[claude-code:s1]",
                "rebase after my commit",
                live,
                None,
            )
            .unwrap(),
        )
    };
    let ended = test_daemon::start_with_clock("ended", at("2026-03-02T10:00:00Z"));
    let answer = send(&ended, true);
    assert_eq!(answer["deliveries"][0]["outcome"], "not_sent");
    assert_eq!(
        answer["deliveries"][0]["reason"],
        json!({"kind": "session_not_live", "state": "ended"})
    );
    let delivery = answer["deliveries"][0]["delivery"].as_str().unwrap();
    ended.wait_for(|status| status["pending_writes"]["delivery_outcomes"] == 0);
    let reader = ended.daemon.reads.reader().unwrap();
    let (row, text) = reader.delivery(delivery).unwrap().unwrap();
    assert_eq!(row.events, ["not_sent"]);
    assert!(text.contains("rebase after my commit"));
    assert!(text.contains(&format!("delivery:{delivery}")));
    drop(reader);
    // Running by its transcript's growth, but no hook event: no channel.
    let running = test_daemon::start_with_clock("running", at("2026-03-01T10:05:00Z"));
    let answer = send(&running, false);
    assert_eq!(
        answer["deliveries"][0]["reason"],
        json!({"kind": "unsupported", "message": "claude-code has no hook installed to take a message"})
    );
    assert!(!crate::mailbox::raised(running.daemon.acts.mail(), &s1()));
}

/// A broadcast resolves its query once, when sent: one message annotation
/// about each recipient and one delivery each.
#[test]
fn a_broadcast_resolves_its_recipients_when_sent() {
    let d = test_daemon::start_with_clock("broadcast", at("2026-03-02T10:00:00Z"));
    let answer = crate::test_answers::json(
        super::send(
            &d.daemon,
            &invocation(&d),
            &polylogue_store::user_writes::new_request_id(),
            "@[sessions]",
            "pause pushes",
            true,
            None,
        )
        .unwrap(),
    );
    let deliveries = answer["deliveries"].as_array().unwrap();
    assert_eq!(deliveries.len(), 1);
    assert_eq!(deliveries[0]["session"], "claude-code:s1");
    assert!(answer["message"].as_str().is_some());
}

/// Without a pending permission request there is nothing to answer.
#[test]
fn an_answer_needs_a_pending_request() {
    let d = test_daemon::start_with_clock("answer", at("2026-03-01T10:05:00Z"));
    let answer = super::answer(
        &d.daemon,
        &invocation(&d),
        &polylogue_store::user_writes::new_request_id(),
        &s1(),
        true,
        None,
        true,
    )
    .unwrap();
    let value = serde_json::to_value(&answer).unwrap();
    assert_eq!(value["error"]["kind"], "refused");
}

/// A Codex app-server in its own directory: each `thread/start` makes
/// thread `t<N>`; each `turn/start` is written to `turns` there.
struct CodexFixture {
    dir: tempfile::TempDir,
    _server: crate::live_events::fake_codex::FakeCodex,
}

impl CodexFixture {
    fn path(&self) -> &std::path::Path {
        self.dir.path()
    }
}

fn fake_codex() -> CodexFixture {
    use crate::live_events::fake_codex::FakeCodex;
    use std::io::Write as _;
    let dir = tempfile::tempdir().unwrap();
    let files = dir.path().to_owned();
    let threads = std::sync::atomic::AtomicU64::new(0);
    let server = FakeCodex::start(
        &dir.path().join("app-server-control.sock"),
        Vec::new(),
        move |request| {
            match request["method"].as_str() {
                Some("thread/start") => {
                    let n = threads.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1;
                    return json!({"thread": {"id": format!("t{n}")}});
                }
                Some(method @ ("turn/start" | "thread/archive")) => {
                    let log = if method == "turn/start" {
                        "turns"
                    } else {
                        "archived"
                    };
                    let mut lines = std::fs::OpenOptions::new()
                        .create(true)
                        .append(true)
                        .open(files.join(log))
                        .unwrap();
                    writeln!(lines, "{request}").unwrap();
                }
                _ => {}
            }
            json!({})
        },
    );
    CodexFixture {
        dir,
        _server: server,
    }
}

/// The first turns the fixture app-server was given, in order.
fn turns(dir: &std::path::Path) -> Vec<String> {
    std::fs::read_to_string(dir.join("turns"))
        .unwrap_or_default()
        .lines()
        .map(|l| {
            let v: Value = serde_json::from_str(l).unwrap();
            v["params"]["input"][0]["text"].as_str().unwrap().to_owned()
        })
        .collect()
}

fn hosted_codex(d: &test_daemon::TestDaemon) -> CodexFixture {
    let fixture = fake_codex();
    d.daemon
        .acts
        .set_codex(fixture.path().join("app-server-control.sock"));
    fixture
}

/// `resume --in` starts a new hosted session in another harness, never a
/// resume or fork of the source: its first turn opens with the brief's
/// delivery reference, and names the source it was briefed from and the
/// message it continues from. Preparing the briefing starts nothing, and a
/// harness with no control protocol is refused.
#[test]
fn resume_in_starts_a_new_session_briefed_from_the_source() {
    let d = test_daemon::start_with_clock("hand-off source text", at("2026-03-01T10:05:00Z"));
    let fixture = hosted_codex(&d);
    let work = tempfile::tempdir().unwrap();
    let request_id = polylogue_store::user_writes::new_request_id();
    let source = s1();
    let continuation = |harness| Continuation {
        request_id: &request_id,
        source: &source,
        harness,
        cwd: Some(work.path()),
        at: Some("message:claude-code:u1"),
        stop_source: false,
    };
    let printed = super::briefing(&d.daemon, &invocation(&d), &continuation("codex")).unwrap();
    assert!(printed.text.starts_with("Hand-off from claude-code:s1"));
    assert_eq!(printed.cwd.as_deref(), Some(work.path()));
    assert!(
        turns(fixture.path()).is_empty(),
        "a briefing starts nothing"
    );
    let refused = serde_json::to_value(
        super::resume_in(&d.daemon, &invocation(&d), &continuation("chatgpt")).unwrap(),
    )
    .unwrap();
    assert_eq!(refused["error"]["kind"], "refused");
    let answer = crate::test_answers::json(
        super::resume_in(&d.daemon, &invocation(&d), &continuation("codex")).unwrap(),
    );
    assert_eq!(answer["session"], "codex:t1");
    assert_eq!(answer["briefed_from"], "claude-code:s1");
    let delivery = answer["delivery"].as_str().unwrap();
    let first = turns(fixture.path());
    assert_eq!(first.len(), 1);
    assert!(first[0].starts_with(&format!(
        "delivery:{delivery}\nHand-off from claude-code:s1"
    )));
    d.wait_for(|status| status["pending_writes"]["delivery_outcomes"] == 0);
    let reader = d.daemon.reads.reader().unwrap();
    let (row, _) = reader.delivery(delivery).unwrap().unwrap();
    assert_eq!(
        (row.event.as_str(), row.sender.as_str()),
        ("first_turn", "act")
    );
    assert_eq!(row.recipient_id.as_deref(), Some("codex:t1"));
    assert_eq!(row.events, ["delivered"]);
    drop(reader);
    assert!(
        d.daemon
            .acts
            .is_hosted(&SessionId::parse("codex:t1").unwrap())
    );
    assert!(
        crate::hosting::records(&d.daemon.acts.hosts)
            .into_iter()
            .map(Result::unwrap)
            .any(|(_, r)| r.session == "codex:t1")
    );
    // A repeat asking to continue from another message is another request.
    let other_at = Continuation {
        at: Some("message:claude-code:u2"),
        ..continuation("codex")
    };
    let refused = serde_json::to_value(
        super::resume_in(&d.daemon, &invocation(&d), &other_at)
            .unwrap_or_else(|failure| failure.answer()),
    )
    .unwrap();
    assert!(refused.get("error").is_some(), "{refused}");
    // A repeat that asks to stop the source, when the first call never got
    // to its interrupt, interrupts nothing now and says so.
    let stop = Continuation {
        stop_source: true,
        ..continuation("codex")
    };
    let repeated =
        crate::test_answers::json(super::resume_in(&d.daemon, &invocation(&d), &stop).unwrap());
    assert_eq!(repeated["session"], "codex:t1");
    assert_eq!(
        repeated["stop_source"]["error"]["kind"], "refused",
        "{repeated}"
    );
    assert!(
        super::accepted_act(&d.daemon, &invocation(&d), &format!("{request_id}-stop"))
            .unwrap()
            .is_none()
    );
    assert_eq!(turns(fixture.path()).len(), 1);
}

/// A role address resolves to a running instance, else starts one where
/// the role last ran; a role that does not exist is not found, and a
/// role never seen running has no directory to start in.
#[test]
fn role_addresses_and_role_starts() {
    use polylogue_model::annotation::{AnnotationKind, NewAnnotation};
    let d = test_daemon::start_with_clock("roles", at("2026-03-01T10:05:00Z"));
    let fixture = hosted_codex(&d);
    let work = tempfile::tempdir().unwrap();
    let send = |target: &str| {
        serde_json::to_value(
            super::send(
                &d.daemon,
                &invocation(&d),
                &polylogue_store::user_writes::new_request_id(),
                target,
                "review my diff",
                false,
                None,
            )
            .unwrap_or_else(|failure| failure.answer()),
        )
        .unwrap()
    };
    assert_eq!(send("@[role:reviewer]")["error"]["kind"], "not_found");
    author(
        &d.daemon,
        &invocation(&d),
        polylogue_store::user_writes::new_request_id(),
        UserWrite::Assert {
            annotations: vec![NewAnnotation {
                kind: AnnotationKind::Role,
                key: Some("reviewer".into()),
                value: Some(
                    json!({"instructions": "Review diffs for data safety.", "harness": "codex"}),
                ),
                valid_until: None,
                links: vec![],
            }],
        },
    )
    .unwrap();
    let refused = send("@[role:reviewer]");
    assert_eq!(refused["error"]["kind"], "refused");
    assert_eq!(
        refused["error"]["message"],
        "no_live_instance: the role reviewer has no running session and none ran before to take a directory from; start one with `polylogue start --role reviewer --cwd DIR TEXT`"
    );
    let started = crate::test_answers::ok(crate::test_daemon::Call::new("start", serde_json::json!({"role": Some("reviewer"), "cwd": work.path(), "text": "look at the store"})).authorship(invocation(&d).authorship).answer(&d.daemon));
    assert_eq!(started["session"], "codex:t1");
    assert_eq!(started["role"], "reviewer");
    let first = &turns(fixture.path())[0];
    assert!(first.contains("You run as the role `reviewer`"));
    assert!(first.contains("Review diffs for data safety.") && first.contains("look at the store"));
    let reader = d.daemon.reads.reader().unwrap();
    let instances = reader.sessions_started_with("role:reviewer").unwrap();
    assert_eq!(instances.len(), 1);
    assert_eq!(instances[0].session, "codex:t1");
    drop(reader);
    // The instance runs on its hosted connection (no live events have
    // arrived yet), so a message reaches it rather than starting another.
    let pinged = crate::test_answers::json(
        super::send(
            &d.daemon,
            &invocation(&d),
            &polylogue_store::user_writes::new_request_id(),
            "@[role:reviewer]",
            "review my diff",
            false,
            None,
        )
        .unwrap(),
    );
    assert_eq!(pinged["deliveries"][0]["session"], "codex:t1");
    assert_eq!(pinged["deliveries"][0]["channel"], "protocol");
    assert_eq!(pinged["deliveries"][0]["outcome"], "delivered");
    assert!(turns(fixture.path())[1].contains("review my diff"));
    // Once the daemon lets go of it, the role has no running instance, and
    // a message starts one where the last one ran.
    d.daemon
        .acts
        .release_host(&SessionId::parse("codex:t1").unwrap());
    let restarted = crate::test_answers::json(
        super::send(
            &d.daemon,
            &invocation(&d),
            &polylogue_store::user_writes::new_request_id(),
            "@[role:reviewer]",
            "one more",
            false,
            None,
        )
        .unwrap(),
    );
    assert_eq!(restarted["deliveries"][0]["session"], "codex:t2");
    assert!(turns(fixture.path())[2].contains("one more"));
    // A role's harness and an explicit other harness conflict.
    let conflict = serde_json::to_value(crate::test_daemon::Call::new("start", serde_json::json!({"in": Some("hermes"), "role": Some("reviewer"), "cwd": work.path(), "text": "x"})).authorship(invocation(&d).authorship).answer(&d.daemon))
    .unwrap();
    assert_eq!(conflict["error"]["kind"], "bad_value");
}

/// A retried role send repeats what it did the first time: the instance
/// it started, with no second first turn, even once that instance runs and
/// the address alone would now reach it as an existing session.
#[test]
fn retrying_a_role_send_repeats_the_instance_it_started() {
    use polylogue_model::annotation::{AnnotationKind, NewAnnotation};
    let d = test_daemon::start_with_clock("role-retry", at("2026-03-01T10:05:00Z"));
    let fixture = hosted_codex(&d);
    let work = tempfile::tempdir().unwrap();
    author(
        &d.daemon,
        &invocation(&d),
        polylogue_store::user_writes::new_request_id(),
        UserWrite::Assert {
            annotations: vec![NewAnnotation {
                kind: AnnotationKind::Role,
                key: Some("reviewer".into()),
                value: Some(json!({"instructions": "Review diffs.", "harness": "codex"})),
                valid_until: None,
                links: vec![],
            }],
        },
    )
    .unwrap();
    // An earlier instance gives the role a directory, then stops running.
    crate::test_answers::ok(
        crate::test_daemon::Call::new(
            "start",
            serde_json::json!({"role": Some("reviewer"), "cwd": work.path(), "text": "warm up"}),
        )
        .authorship(invocation(&d).authorship)
        .answer(&d.daemon),
    );
    d.daemon
        .acts
        .release_host(&SessionId::parse("codex:t1").unwrap());
    let request = polylogue_store::user_writes::new_request_id();
    let send = || {
        crate::test_answers::json(
            super::send(
                &d.daemon,
                &invocation(&d),
                &request,
                "@[role:reviewer]",
                "review my diff",
                false,
                None,
            )
            .unwrap(),
        )
    };
    let first = send();
    assert_eq!(first["deliveries"][0]["session"], "codex:t2");
    assert_eq!(first["deliveries"][0]["started"], "reviewer");
    assert!(
        d.daemon
            .acts
            .is_hosted(&SessionId::parse("codex:t2").unwrap())
    );
    d.wait_for(|status| status["pending_writes"]["delivery_outcomes"] == 0);
    let turns_before = turns(fixture.path()).len();
    let mut repeated = send();
    let note = repeated["deliveries"][0]
        .as_object_mut()
        .unwrap()
        .remove("note")
        .unwrap();
    assert!(
        note.as_str().unwrap().starts_with("repeats the act"),
        "{note}"
    );
    assert_eq!(repeated, first);
    assert_eq!(turns(fixture.path()).len(), turns_before);
}

/// Markup is not parsed yet, so the pack names the MCP operation that
/// records an answer.
#[test]
fn message_text_names_the_write_tool() {
    let answer = "Answer with Polylogue's MCP `rows` operation (tool `polylogue_write`): `selection` and `replies_to` both name `annotation:p1@p1`; use a `note` step with `as: finding` and your answer as `text`. Reach the sender with a `send` step (tool `polylogue_act`).";
    assert_eq!(
        message_text("d1", "p1", "operator", "rebase please", None),
        format!("Message from operator (delivery:d1, annotation:p1):\nrebase please\n{answer}")
    );
    assert_eq!(
        message_text("d1", "p1", "operator", "rebase please", Some("session:x")),
        format!(
            "Message from operator (delivery:d1, annotation:p1):\nrebase please\nAbout: session:x\n{answer}"
        )
    );
}

/// A message that starts a new role instance tells it how to answer.
#[test]
fn new_instance_ping_text_says_how_to_reply() {
    let text = new_instance_message_text("d1", "operator", "rebase please", Some("session:x"));
    assert_eq!(
        text,
        "Message from operator:\nrebase please\nAbout: session:x\nAnswer with a note replying to `delivery:d1` (`replies_to`, tool `polylogue_write`), or reach the sender with a `send` step (tool `polylogue_act`)."
    );
}

/// An answer written the way the pack says is an annotation linked to the message.
#[test]
fn an_authored_finding_replies_to_the_message() {
    use polylogue_model::annotation::{AnnotationKind, LinkRole, NewAnnotation, NewAnnotationLink};
    let d = test_daemon::start_with_clock("answer through assert", at("2026-03-02T10:00:00Z"));
    let sent = crate::test_answers::json(
        super::send(
            &d.daemon,
            &invocation(&d),
            &polylogue_store::user_writes::new_request_id(),
            "@[claude-code:s1]",
            "is the rebase done?",
            true,
            None,
        )
        .unwrap(),
    );
    let message = sent["message"].as_str().unwrap().to_owned();
    let delivery = sent["deliveries"][0]["delivery"].as_str().unwrap();
    let reader = d.daemon.reads.reader().unwrap();
    let (_, text) = reader.delivery(delivery).unwrap().unwrap();
    drop(reader);
    let instruction =
        format!("`selection` and `replies_to` both name `annotation:{message}@{message}`");
    assert!(text.contains(&instruction), "{text}");
    let answer = NewAnnotation {
        kind: AnnotationKind::Finding,
        key: None,
        value: Some(serde_json::json!("rebased onto master")),
        valid_until: None,
        links: [LinkRole::About, LinkRole::RepliesTo]
            .into_iter()
            .map(|role| NewAnnotationLink {
                role,
                reference: polylogue_model::Reference::parse(&format!(
                    "annotation:{message}@{message}"
                ))
                .unwrap(),
            })
            .collect(),
    };
    let written = author(
        &d.daemon,
        &invocation(&d),
        "answer".into(),
        UserWrite::Assert {
            annotations: vec![answer],
        },
    )
    .unwrap();
    let id = written.id.as_str();
    let reader = d.daemon.reads.reader().unwrap();
    let stored = reader
        .annotation(&polylogue_model::RevisionReference::exact(
            id.into(),
            id.into(),
        ))
        .unwrap()
        .unwrap();
    assert!(
        stored.fact.links.iter().any(|link| link.role == LinkRole::RepliesTo
            && matches!(&link.reference, polylogue_model::Reference::Annotation(target) if target.root == message)),
        "{:?}",
        stored.fact.links
    );
}

/// A headless resume runs only in the session's recorded directory: with
/// none recorded, or one that no longer exists, it is `not_sent` by name
/// and nothing runs in the daemon's own directory.
#[test]
fn resume_with_missing_directory_is_refused_by_name() {
    let d = test_daemon::start_with_clock("no directory", at("2026-03-02T10:00:00Z"));
    std::fs::write(
        d.home.join(".claude/projects/-p/s9.jsonl"),
        format!(
            "{}\n",
            serde_json::json!({
                "type": "user", "uuid": "u9", "sessionId": "s9",
                "timestamp": "2026-03-01T10:00:00Z", "cwd": "/home/op/gone",
                "message": {"role": "user", "content": "plan the otter release"}
            })
        ),
    )
    .unwrap();
    d.wait_for(|status| status["store"]["messages"] == 2);
    let detail = |session: &str, request: &str| {
        let answer = crate::test_answers::ok(
            super::send(
                &d.daemon,
                &invocation(&d),
                request,
                session,
                "rebase",
                false,
                None,
            )
            .unwrap(),
        );
        let row = &answer.deliveries[0];
        assert_eq!(row.outcome, ActOutcome::NotSent);
        let delivery = row.delivery.as_deref().unwrap();
        d.wait_for(|status| status["pending_writes"]["delivery_outcomes"] == 0);
        let reader = d.daemon.reads.reader().unwrap();
        let rows = reader
            .query(
                "SELECT outcome, detail FROM delivery_event WHERE delivery=?1",
                &[polylogue_store::SqlValue::Text(delivery.into())],
            )
            .unwrap();
        assert_eq!(rows.len(), 1, "{rows:?}");
        assert_eq!(rows[0]["outcome"], "not_sent");
        rows[0]["detail"].as_str().unwrap().to_owned()
    };
    assert_eq!(
        detail("claude-code:s1", "resume-unknown"),
        "directory_unknown"
    );
    assert_eq!(
        detail("claude-code:s9", "resume-missing"),
        "directory_missing(/home/op/gone)"
    );
}

/// Allowing a request is the operator's, or the starter's of that hosted
/// session; an observed session's requests (no starter) are the operator's.
#[test]
fn only_the_operator_or_the_starter_allows_a_request() {
    use polylogue_model::{Author, SessionId};
    let agent = |id: &str| Author::Agent(Some(SessionId::parse(id).unwrap()));
    let starter = agent("claude-code:starter");
    assert!(super::may_allow(&Author::Operator, None));
    assert!(super::may_allow(&Author::Operator, Some(&starter)));
    assert!(super::may_allow(&starter, Some(&starter)));
    assert!(!super::may_allow(&agent("codex:other"), Some(&starter)));
    assert!(!super::may_allow(&starter, None));
    assert!(!super::may_allow(&Author::Unattributed, None));
    // An unknown starter matches no one, unknown callers included.
    assert!(!super::may_allow(
        &Author::Unattributed,
        Some(&Author::Unattributed)
    ));
}

/// A standing answer to `s1` for `tool` with `input`, as `answer --standing`
/// records it.
fn standing_answer(d: &test_daemon::TestDaemon, id: &str, tool: &str, input: Value) {
    author(
        &d.daemon,
        &invocation(d),
        id.into(),
        UserWrite::Deliver(Delivery {
            recipient_kind: "session".into(),
            recipient_id: Some("claude-code:s1".into()),
            sender: DeliverySender::Act,
            event: DeliveryEvent::Control,
            cwd: None,
            text:
                json!({"request": "request:claude-code:s1#1", "decision": "approve", "text": null,
                "standing": true, "tool": tool, "input": input, "channel": "hook"})
                .to_string(),
            refs: vec!["request:claude-code:s1#1".into()],
            left_out: vec![],
            read_position: None,
        }),
    )
    .unwrap();
}

fn decision(d: &test_daemon::TestDaemon, tool: &str, input: Value) -> Value {
    crate::test_answers::json(
        crate::test_daemon::Call::new(
            "internal permission",
            json!({"session": s1(), "tool": tool, "input": input}),
        )
        .authorship(invocation(d).authorship)
        .channel(command_surface::Via::Hook)
        .answer(&d.daemon),
    )
}

/// What a bundle restores is history: a message still pending when it was
/// exported and an untaken standing answer reach no hook and approve
/// nothing here, and the start's sweep leaves them as they were, while the
/// same acts accepted here are taken.
#[test]
fn restored_acts_are_history_and_never_run() {
    let source = test_daemon::start_with_clock("bundle source", at("2026-03-01T10:05:00Z"));
    prepared(&source, "message-a", "first");
    standing_answer(&source, "answer-a", "Bash", json!({"command": "make"}));
    let exported: Vec<_> = ["message-a", "answer-a"]
        .iter()
        .map(|id| {
            source
                .daemon
                .writer()
                .archive()
                .committed_for(id)
                .unwrap()
                .unwrap()
        })
        .collect();
    let mut d = test_daemon::start_with_clock("bundle target", at("2026-03-01T10:05:00Z"));
    for request in exported {
        d.daemon
            .writer()
            .archive()
            .restore_authored(request)
            .unwrap();
    }
    crate::mailbox::raise(d.daemon.acts.mail(), &s1()).unwrap();
    assert!(
        claim_ids(&d).is_empty(),
        "a restored message is sent to no one"
    );
    assert_eq!(
        decision(&d, "Bash", json!({"command": "make"}))["decision"],
        Value::Null,
        "a restored standing answer approves nothing"
    );
    d.restart();
    let reader = d.daemon.reads.reader().unwrap();
    for id in ["message-a", "answer-a"] {
        let (row, _) = reader.delivery(id).unwrap().unwrap();
        assert!(row.events.is_empty(), "{id}: {:?}", row.events);
    }
    drop(reader);
    // The same acts accepted here run.
    prepared(&d, "message-b", "second");
    standing_answer(&d, "answer-b", "Bash", json!({"command": "make"}));
    crate::mailbox::raise(d.daemon.acts.mail(), &s1()).unwrap();
    assert_eq!(claim_ids(&d), ["message-b"]);
    assert_eq!(
        decision(&d, "Bash", json!({"command": "make"})),
        json!({"decision": "approve", "delivery": "answer-b"})
    );
}

/// A session's mail and standing answers are its own hook's: the claim and
/// the permission lookup refuse any other channel.
#[test]
fn only_a_hook_takes_mail_or_standing_answers() {
    let d = test_daemon::start_with_clock("hook only", at("2026-03-01T10:05:00Z"));
    prepared(&d, "message-a", "first");
    crate::mailbox::raise(d.daemon.acts.mail(), &s1()).unwrap();
    for (operation, arguments) in [
        ("internal mail-claim", json!({"session": s1()})),
        (
            "internal permission",
            json!({"session": s1(), "tool": "Bash", "input": {}}),
        ),
    ] {
        let answer = serde_json::to_value(
            crate::test_daemon::Call::new(operation, arguments)
                .channel(command_surface::Via::Cli)
                .answer(&d.daemon),
        )
        .unwrap();
        assert_eq!(answer["error"]["kind"], "refused", "{operation}: {answer}");
    }
    assert_eq!(claim_ids(&d), ["message-a"]);
}

fn send_as(
    d: &test_daemon::TestDaemon,
    request: &str,
    target: &str,
    text: &str,
) -> Result<Value, Value> {
    let answer = super::send(
        &d.daemon,
        &invocation(d),
        request,
        target,
        text,
        false,
        None,
    )
    .unwrap_or_else(|failure| failure.answer());
    let value = serde_json::to_value(&answer).unwrap();
    if value.get("error").is_some() {
        Err(value)
    } else {
        Ok(crate::test_answers::json(answer))
    }
}

/// A subagent cannot be addressed on its own yet: a send to one is refused
/// with that reason and recorded, never reported started or delivered, and
/// nothing is resumed or flagged.
#[test]
fn a_send_to_a_subagent_is_refused_as_such() {
    let d = test_daemon::start_with_clock("subagent", at("2026-03-01T10:05:00Z"));
    let subagent = SessionId::parse("claude-code:agent-a1").unwrap();
    let sent = send_as(&d, "to-subagent", "claude-code:agent-a1", "hello").unwrap();
    let row = &sent["deliveries"][0];
    assert_eq!(row["outcome"], "not_sent");
    assert_eq!(
        row["reason"],
        json!({"kind": "unsupported", "message": "the session is a subagent, which Polylogue cannot address on its own yet; act on its parent session"})
    );
    assert!(!crate::mailbox::raised(d.daemon.acts.mail(), &subagent));
    let reader = d.daemon.reads.reader().unwrap();
    let (stored, _) = reader
        .delivery(row["delivery"].as_str().unwrap())
        .unwrap()
        .unwrap();
    assert_eq!(stored.events, ["not_sent"]);
}

/// One accepted send per request ID: a recipient missing from the archive
/// is recorded `not_sent:session_missing`, and the repeat repeats that
/// record rather than sending once the session appears; the same ID with
/// another text is a conflict; a message waiting in the mailbox repeats as
/// `prepared`, never `unknown`.
#[test]
fn a_send_request_id_names_one_accepted_act() {
    let d = test_daemon::start_with_clock("send replay", at("2026-03-01T10:05:00Z"));
    let missing = send_as(&d, "to-ghost", "claude-code:ghost", "hello").unwrap();
    assert_eq!(missing["deliveries"][0]["outcome"], "not_sent");
    assert_eq!(
        missing["deliveries"][0]["reason"],
        json!({"kind": "session_missing"})
    );
    let again = send_as(&d, "to-ghost", "claude-code:ghost", "hello").unwrap();
    assert_eq!(
        again["deliveries"][0]["delivery"],
        missing["deliveries"][0]["delivery"]
    );
    assert_eq!(
        again["deliveries"][0]["reason"],
        json!({"kind": "session_missing"})
    );
    assert!(
        again["deliveries"][0]["note"]
            .as_str()
            .unwrap()
            .contains("repeats the act"),
        "{again}"
    );
    let conflict = send_as(&d, "to-ghost", "claude-code:ghost", "goodbye").unwrap_err();
    assert_eq!(conflict["error"]["kind"], "conflict", "{conflict}");
    // A message waiting in the mailbox.
    prepared(&d, "waiting-0", "unused");
    let waiting = super::previous_send(&d.daemon, "waiting-0", &s1())
        .unwrap()
        .unwrap();
    assert_eq!(waiting.outcome, ActOutcome::Prepared);
    assert_eq!(waiting.channel, Some(Channel::Hook));
}

/// The sender is never its own recipient.
#[test]
fn a_session_never_sends_to_itself() {
    let d = test_daemon::start_with_clock("self", at("2026-03-01T10:05:00Z"));
    let mut me = invocation(&d);
    me.authorship.author = polylogue_model::Author::Agent(Some(s1()));
    let answer = serde_json::to_value(
        super::send(
            &d.daemon,
            &me,
            "to-self",
            "claude-code:s1",
            "hi",
            false,
            None,
        )
        .unwrap(),
    )
    .unwrap();
    assert_eq!(answer["error"]["kind"], "refused", "{answer}");
    assert_eq!(
        answer["error"]["message"],
        "the sender is never its own recipient"
    );
}

/// A start request ID names one start: the same ID asking for another text
/// is a conflict, the same start repeats its record and starts nothing, and
/// a hosted session whose start was never accepted (the daemon stopped
/// between creating it and recording its first turn) is ended at the next
/// start.
#[test]
fn a_start_request_id_names_one_start_and_unaccepted_sessions_end() {
    let d = test_daemon::start_with_clock("start replay", at("2026-03-01T10:05:00Z"));
    let fixture = hosted_codex(&d);
    let work = tempfile::tempdir().unwrap();
    let start = |text: &str| {
        crate::test_daemon::Call::new(
            "start",
            json!({"in": "codex", "cwd": work.path(), "text": text}),
        )
        .id("one-start")
        .authorship(invocation(&d).authorship)
        .answer(&d.daemon)
    };
    let first = crate::test_answers::ok(start("look at the store"));
    assert_eq!(first["session"], "codex:t1", "{first}");
    let repeated = crate::test_answers::ok(start("look at the store"));
    assert_eq!(repeated["session"], "codex:t1", "{repeated}");
    assert_eq!(repeated["outcome"], "delivered", "{repeated}");
    assert_eq!(turns(fixture.path()).len(), 1);
    let conflict = serde_json::to_value(start("look at something else")).unwrap();
    assert_eq!(conflict["error"]["kind"], "conflict", "{conflict}");
    // A thread created for a start that was never accepted.
    let socket = d.daemon.acts.codex();
    let orphan = crate::live_acts::HostedCodex::create(&socket, "/home/op").unwrap();
    d.daemon
        .acts
        .record_codex(
            &orphan,
            &polylogue_model::Author::Operator,
            "never-accepted",
        )
        .unwrap();
    drop(orphan);
    super::recover_host_submissions(&d.daemon);
    assert!(
        !d.daemon
            .acts
            .is_hosted(&SessionId::parse("codex:t2").unwrap())
    );
    assert!(
        crate::hosting::records(&d.daemon.acts.hosts)
            .into_iter()
            .map(Result::unwrap)
            .all(|(_, record)| record.session != "codex:t2")
    );
    let archived = std::fs::read_to_string(fixture.path().join("archived")).unwrap();
    assert!(archived.contains("\"t2\""), "{archived}");
}

/// A role start repeated after the role was edited repeats the start it
/// accepted, which ran the revision of then, and starts nothing.
#[test]
fn a_role_start_repeats_after_the_role_is_edited() {
    use polylogue_model::annotation::{AnnotationKind, NewAnnotation};
    let d = test_daemon::start_with_clock("role edit", at("2026-03-01T10:05:00Z"));
    let fixture = hosted_codex(&d);
    let work = tempfile::tempdir().unwrap();
    let define = |instructions: &str| {
        author(
            &d.daemon,
            &invocation(&d),
            polylogue_store::user_writes::new_request_id(),
            UserWrite::Assert {
                annotations: vec![NewAnnotation {
                    kind: AnnotationKind::Role,
                    key: Some("reviewer".into()),
                    value: Some(json!({"instructions": instructions, "harness": "codex"})),
                    valid_until: None,
                    links: vec![],
                }],
            },
        )
        .unwrap();
    };
    define("Review diffs.");
    let start = || {
        crate::test_answers::ok(
            crate::test_daemon::Call::new(
                "start",
                json!({"role": "reviewer", "cwd": work.path(), "text": "look at the store"}),
            )
            .id("role-start")
            .authorship(invocation(&d).authorship)
            .answer(&d.daemon),
        )
    };
    let first = start();
    define("Review diffs for data safety.");
    let repeated = start();
    assert_eq!(repeated["session"], first["session"]);
    assert_eq!(repeated["role"], "reviewer");
    assert_eq!(turns(fixture.path()).len(), 1);
}

/// A registry record of this test process running `claude-code:s1`, idle,
/// with its messaging socket listening; returns the received lines.
fn inbox_fixture(
    d: &test_daemon::TestDaemon,
) -> (tempfile::TempDir, std::sync::mpsc::Receiver<String>) {
    use std::io::Read as _;
    let dir = tempfile::tempdir().unwrap();
    let (registry, sockets) = (dir.path().join("sessions"), dir.path().join("cc-socks"));
    std::fs::create_dir_all(&registry).unwrap();
    std::fs::create_dir_all(&sockets).unwrap();
    let me = crate::live_events::identity(std::process::id()).unwrap();
    let socket = sockets.join(format!("{}.sock", me.pid));
    let listener = std::os::unix::net::UnixListener::bind(&socket).unwrap();
    let (lines, received) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let mut text = String::new();
            let _ = stream.unwrap().read_to_string(&mut text);
            if lines.send(text).is_err() {
                return;
            }
        }
    });
    std::fs::write(
        registry.join("a.json"),
        json!({"pid": me.pid, "sessionId": "s1", "procStart": me.start.to_string(),
            "updatedAt": jiff::Timestamp::now().as_millisecond(), "status": "idle",
            "messagingSocketPath": socket})
        .to_string(),
    )
    .unwrap();
    d.daemon.acts.set_inbox(registry, vec![sockets]);
    (dir, received)
}

/// A message to an idle session without a hook goes to its inbox when the
/// caller is the operator's command line or an agent session on this
/// machine: `unknown`, since the socket acknowledges nothing. From the web,
/// or from a caller that is no identified local session, the inbox route is
/// refused with the reason and nothing is written.
#[test]
fn only_local_callers_wake_a_session_through_its_inbox() {
    use polylogue_model::authorship::{Authorship, Channel as Via};
    let d = test_daemon::start_with_clock("inbox", at("2026-03-01T10:05:00Z"));
    let (_fixture, received) = inbox_fixture(&d);
    let send = |author: polylogue_model::Author, via: Via| {
        let mut caller = invocation(&d);
        caller.authorship = Authorship { author, via };
        crate::test_answers::json(
            super::send(
                &d.daemon,
                &caller,
                &polylogue_store::user_writes::new_request_id(),
                "claude-code:s1",
                "pick up the release notes",
                false,
                None,
            )
            .unwrap(),
        )["deliveries"][0]
            .clone()
    };
    let operator = send(polylogue_model::Author::Operator, Via::Cli);
    assert_eq!(operator["channel"], "inbox", "{operator}");
    assert_eq!(operator["outcome"], "unknown", "{operator}");
    let written = received
        .recv_timeout(std::time::Duration::from_secs(5))
        .unwrap();
    let line: Value = serde_json::from_str(written.trim()).unwrap();
    assert_eq!(line["type"], "user");
    assert!(
        line["message"]["content"]
            .as_str()
            .unwrap()
            .contains(&format!(
                "delivery:{}",
                operator["delivery"].as_str().unwrap()
            )),
        "{line}"
    );
    let agent = send(
        polylogue_model::Author::Agent(Some(SessionId::parse("codex:peer").unwrap())),
        Via::Mcp,
    );
    assert_eq!(agent["outcome"], "unknown", "{agent}");
    received
        .recv_timeout(std::time::Duration::from_secs(5))
        .unwrap();
    for (author, via) in [
        (polylogue_model::Author::Operator, Via::Web),
        (polylogue_model::Author::Unattributed, Via::Cli),
        (
            polylogue_model::Author::Script("gateway.service".into()),
            Via::Cli,
        ),
    ] {
        let refused = send(author, via);
        assert_eq!(refused["outcome"], "not_sent", "{refused}");
        assert_eq!(
            refused["reason"],
            json!({"kind": "unsupported", "message": super::WAKE_REFUSED})
        );
    }
    assert!(
        received
            .recv_timeout(std::time::Duration::from_millis(200))
            .is_err(),
        "a refused caller wrote nothing"
    );
}

/// A message to a Codex thread goes into its queue on the shared
/// app-server under its delivery ID. Queued is not delivered: the queue's
/// answer is recorded `unknown` and the reply says `queued`, until the
/// app-server reports a turn that carries the delivery's reference, which
/// is `delivered`. A refusal is `not_sent`.
#[test]
fn a_codex_queue_records_queued_and_delivered_apart() {
    use crate::live_events::fake_codex::{FakeCodex, Reply};
    let d = test_daemon::start_with_clock("codex queue", at("2026-03-01T10:05:00Z"));
    let dir = tempfile::tempdir().unwrap();
    let server = FakeCodex::start(&dir.path().join("control.sock"), Vec::new(), |request| {
        let text = request["params"]["input"][0]["text"]
            .as_str()
            .unwrap_or("")
            .to_owned();
        match request["method"].as_str() {
            Some("thread/queue/add") if text.contains("refuse") => Reply {
                answer: Err(json!({"code": -32600, "message": "thread not loaded"})),
                then: Vec::new(),
            },
            Some("thread/queue/add") => Reply {
                answer: Ok(json!({"queuedSubmission": {"id": "q1", "input": []}})),
                // An idle thread starts a turn with it; a busy one keeps it.
                then: if text.contains("busy") {
                    Vec::new()
                } else {
                    vec![
                        json!({"method": "turn/started", "params": {"threadId": "t9",
                        "turn": {"id": "u1", "status": "inProgress",
                            "items": [{"type": "userMessage", "content": [{"type": "text", "text": text}]}]}}}),
                    ]
                },
            },
            _ => json!({}).into(),
        }
    });
    d.daemon.acts.set_codex(server.socket.clone());
    let session = SessionId::parse("codex:t9").unwrap();
    let send = |text: &str| {
        let delivery = polylogue_store::user_writes::new_request_id();
        let pack = format!("delivery:{delivery}\n{text}");
        author(
            &d.daemon,
            &invocation(&d),
            delivery.clone(),
            UserWrite::Deliver(Delivery {
                recipient_kind: "session".into(),
                recipient_id: Some(session.to_string()),
                sender: DeliverySender::Act,
                event: DeliveryEvent::Message,
                cwd: None,
                text: pack.clone(),
                refs: Vec::new(),
                left_out: Vec::new(),
                read_position: None,
            }),
        )
        .unwrap();
        let row = super::codex_queue_send(&d.daemon, &invocation(&d), &session, &delivery, &pack)
            .unwrap();
        let reader = d.daemon.reads.reader().unwrap();
        let (stored, _) = reader.delivery(&delivery).unwrap().unwrap();
        (row, stored.events)
    };
    let (started, events) = send("check the parser");
    assert_eq!(started.outcome, ActOutcome::Delivered);
    assert_eq!(started.channel, Some(Channel::Inbox));
    assert_eq!(events, ["unknown", "delivered"]);
    let (queued, events) = send("while busy");
    assert_eq!(queued.outcome, ActOutcome::Queued);
    assert_eq!(events, ["unknown"]);
    let (refused, events) = send("refuse this");
    assert_eq!(refused.outcome, ActOutcome::NotSent);
    assert_eq!(events, ["not_sent"]);
}
