use super::codex_queue::codex_queue_send;
use super::control::{answer_reply, interrupt_reply, may_allow};
use super::hosted::protocol_send;
use super::observer::CLOSE_HANDED_OVER_MS;
use super::record::{
    accepted_act, act_record, act_report, consume, now, outcome_request, record_outcome, report,
};
use super::resume::{QueuedRun, queued_run, resume_once};
use super::send::{message_text, new_instance_message_text, reply_line};
use super::*;
use crate::hosting::SendFailure;
use crate::live_acts::ResumeRun;
use crate::protocol::acts::{ActOutcome, ActReport, NotSentReason, SendReply};
use crate::test_daemon;
use polylogue_model::authored::DeliveryRecord;
use polylogue_model::delivery::Control;
use polylogue_model::live::channel::Channel;
use polylogue_model::live::channel::Running;
use polylogue_model::user::{Delivery, UserWrite};
use polylogue_model::{DeliveryEvent, DeliverySender, SessionId};
use polylogue_reading::operation::{Invocation, Wake};
use polylogue_store::user_writes::{Mailbox, new_request_id};
use serde_json::{Value, json};
use std::sync::mpsc;

fn at(text: &str) -> polylogue_model::WallClock {
    polylogue_model::WallClock::fixed(text.parse().unwrap())
}

fn s1() -> SessionId {
    SessionId::parse("claude-code:s1").unwrap()
}

/// A message to one address.
#[allow(clippy::too_many_arguments)]
pub(crate) fn send(
    d: &Daemon,
    invocation: &Invocation,
    request_id: &str,
    target: &str,
    text: &str,
    live: bool,
    about: Option<String>,
    hosted_before: Option<polylogue_model::Timestamp>,
) -> Result<command_surface::Answer<crate::protocol::acts::SendReply>, Failure> {
    super::send_message(
        d,
        invocation,
        request_id,
        &[target.to_owned()],
        &super::Message {
            text,
            about: about.as_deref(),
            live,
            hosted_before,
        },
    )
}

/// What a repeat reports of the message `delivery`.
fn previous_send(d: &Daemon, delivery: &str) -> Result<ActReport, Failure> {
    act_report(d, &act_record(d, delivery)?, true)
}

/// A caller the wake rule allows: the tests act for the operator.
fn invocation(d: &test_daemon::TestDaemon) -> Invocation {
    d.daemon
        .invocation(&polylogue_reading::operation::Context::worker_authorship(
            "acts-test",
        ))
        .with_wake(polylogue_reading::operation::Wake::Operator)
}

/// An act on `session` with no channel chosen, as it is recorded before
/// anything is sent.
fn delivery_to(session: impl ToString, event: DeliveryEvent, text: &str) -> Delivery {
    Delivery {
        recipient_kind: "session".into(),
        recipient_id: Some(session.to_string()),
        sender: DeliverySender::Act,
        event,
        cwd: None,
        text: text.into(),
        refs: vec![],
        left_out: vec![],
        read_position: None,
        channel: None,
        control: None,
        chat: None,
    }
}

fn deliver(d: &test_daemon::TestDaemon, id: &str, delivery: Delivery) {
    let write = UserWrite::Deliver(delivery);
    author(&d.daemon, &invocation(d), id.into(), write).unwrap();
}

/// `send` of `text` by the caller `by`; `live` refuses a session that does
/// not run.
fn send_text(
    d: &test_daemon::TestDaemon,
    by: &Invocation,
    request: &str,
    target: &str,
    text: &str,
    live: bool,
) -> Result<Answer<SendReply>, Failure> {
    send(&d.daemon, by, request, target, text, live, None, None)
}

/// The one recipient's row of a send's answer.
fn sent_row(answer: Result<Answer<SendReply>, Failure>) -> Value {
    crate::test_answers::json(answer.unwrap())["deliveries"][0].clone()
}

/// A prepared message to `s1`, as a message to a running session leaves it.
fn prepared(d: &test_daemon::TestDaemon, id: &str, text: &str) {
    prepared_on(d, id, text, Channel::Hook);
}

fn prepared_on(d: &test_daemon::TestDaemon, id: &str, text: &str, channel: Channel) {
    deliver(
        d,
        id,
        Delivery {
            sender: DeliverySender::Send,
            channel: Some(channel),
            ..delivery_to("claude-code:s1", DeliveryEvent::Message, text)
        },
    );
}

/// [`queued_run`] with a reader of its own, taken after `state` was read.
fn queued(
    d: &Daemon,
    session: &SessionId,
    state: Option<&polylogue_store::LiveSession>,
    ended_at: i64,
) -> QueuedRun {
    queued_run(d, &d.reads.reader().unwrap(), session, state, ended_at)
}

fn claim_ids(d: &test_daemon::TestDaemon) -> Vec<String> {
    claim_session(d, &s1())
}

fn claim_session(d: &test_daemon::TestDaemon, session: &SessionId) -> Vec<String> {
    let answer = crate::test_daemon::Call::new(
        "internal mail-claim",
        serde_json::json!({"session": session}),
    )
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
    assert_eq!(row.outcome, Some(DeliveryOutcome::Delivered));
}

/// The hook's claim reply is lost and it asks again with the same request
/// ID: the repeat is refused without the text, the taken message stays
/// `unknown`, and only a message prepared later reaches a fresh claim.
#[test]
fn a_lost_claim_reply_is_never_answered_with_the_text_again() {
    let d = test_daemon::start_with_clock("mailbox", at("2026-03-01T10:05:00Z"));
    prepared(&d, "message-a", "first");
    crate::mailbox::raise(d.daemon.acts.mail(), &s1()).unwrap();
    let claim = |request: &str| {
        crate::test_daemon::Call::new("internal mail-claim", serde_json::json!({"session": s1()}))
            .id(request)
            .authorship(invocation(&d).authorship)
            .channel(command_surface::Via::Hook)
            .answer(&d.daemon)
    };
    let first = crate::test_answers::json(claim("hook-claim"));
    assert_eq!(first["deliveries"][0]["id"], "message-a");
    let repeat = claim("hook-claim");
    assert!(
        !serde_json::to_string(&repeat).unwrap().contains("first"),
        "a repeated claim reveals no message text"
    );
    assert_eq!(outcome(&d, "message-a"), "unknown");
    assert!(
        claim_ids(&d).is_empty(),
        "the taken message is not offered again"
    );
    prepared(&d, "message-b", "second");
    crate::mailbox::raise(d.daemon.acts.mail(), &s1()).unwrap();
    assert_eq!(claim_ids(&d), ["message-b"]);
    assert_eq!(outcome(&d, "message-a"), "unknown");
}

/// A hook that states it never got the answer to an earlier claim is given
/// what that claim took, until a receipt says that it arrived.
#[test]
fn a_claim_stated_unanswered_is_given_again_until_its_receipt() {
    let d = test_daemon::start_with_clock("mailbox", at("2026-03-01T10:05:00Z"));
    prepared(&d, "message-a", "first");
    prepared(&d, "message-b", "second");
    let claim = |request: &str, unanswered: &[&str]| {
        crate::test_answers::json(
            crate::test_daemon::Call::new(
                "internal mail-claim",
                json!({"session": s1(), "unanswered": unanswered}),
            )
            .id(request)
            .authorship(invocation(&d).authorship)
            .channel(command_surface::Via::Hook)
            .answer(&d.daemon),
        )
    };
    let ids = |claimed: &Value| {
        let deliveries = claimed["deliveries"].as_array().unwrap();
        deliveries
            .iter()
            .map(|delivery| delivery["id"].as_str().unwrap().to_owned())
            .collect::<Vec<_>>()
    };
    assert_eq!(ids(&claim("lost", &[])), ["message-a", "message-b"]);
    let again = claim("second", &["lost", "never-arrived"]);
    assert_eq!(ids(&again), ["message-a", "message-b"]);
    assert_eq!(again["deliveries"][0]["text"], "first");
    assert_eq!(again["settled"], json!(["lost"]));
    crate::test_answers::ok(
        crate::test_daemon::Call::new(
            "internal delivery-event",
            json!({"delivery": "message-a", "outcome": "delivered", "detail": "written"}),
        )
        .channel(command_surface::Via::Hook)
        .answer(&d.daemon),
    );
    assert_eq!(ids(&claim("third", &["lost"])), ["message-b"]);
    assert_eq!(outcome(&d, "message-a"), "delivered");
}

/// The daemon records a claim and its answer comes after the hook's
/// deadline: the message comes with the next hook, once.
#[test]
fn a_message_whose_claim_was_answered_too_late_comes_with_the_next_hook() {
    use std::io::{BufRead as _, BufReader, Write as _};
    use std::time::{Duration, Instant};
    let d = test_daemon::start_with_clock("mailbox", at("2026-03-01T10:05:00Z"));
    prepared(&d, "message-a", "the text of the message");
    let dir = tempfile::tempdir().unwrap();
    let setup = crate::hook::Setup::for_test(
        &test_daemon::engine_config(dir.path().join("home")),
        &dir.path().join("archive"),
    );
    let mailbox = crate::mailbox::dir(&setup.paths, &setup.archive);
    crate::mailbox::raise(&mailbox, &s1()).unwrap();
    let socket = setup.paths.socket(&setup.archive);
    std::fs::create_dir_all(socket.parent().unwrap()).unwrap();
    let listener = crate::socket::bind(&socket).unwrap();
    let hook = |time: Duration| {
        let mut printed = None;
        crate::hook::run_event(
            crate::hook::Harness::ClaudeCode,
            "PostToolUse",
            json!({"session_id": "s1", "tool_name": "Read"}),
            &setup,
            Instant::now() + time,
            |_, _, text| {
                printed = Some(text.to_owned());
                true
            },
        );
        printed
    };
    let (ended, first_ended) = mpsc::channel::<()>();
    std::thread::scope(|scope| {
        let daemon = &d.daemon;
        scope.spawn(move || {
            // The late claim, the second claim and its receipt.
            for turn in 0..3 {
                let (mut stream, _) = listener.accept().unwrap();
                let mut line = String::new();
                BufReader::new(&stream).read_line(&mut line).unwrap();
                let request = crate::protocol::wire::incoming(&line).unwrap().request;
                let answer = test_daemon::Call::from_request(&request)
                    .channel(command_surface::Via::Hook)
                    .answer(daemon);
                if turn == 0 {
                    first_ended.recv().unwrap();
                }
                let mut frame = Vec::new();
                crate::protocol::stream::event(
                    &mut frame,
                    crate::protocol::stream::ANSWER_EVENT,
                    &answer,
                )
                .unwrap();
                // The first hook is gone, and a receipt is not waited for long.
                stream.write_all(&frame).ok();
            }
        });
        assert_eq!(hook(Duration::from_millis(300)), None);
        // The daemon lowers the flag when it takes the mail.
        crate::mailbox::lower(&mailbox, &s1()).unwrap();
        ended.send(()).unwrap();
        let printed = hook(Duration::from_secs(20)).expect("the message comes now");
        assert!(printed.contains("the text of the message"), "{printed}");
        // Nothing is left to ask for; the peer would take no fourth call.
        assert_eq!(hook(Duration::from_secs(20)), None);
        assert!(!crate::mailbox::has_open_claim(&mailbox, &s1()));
    });
    assert_eq!(outcome(&d, "message-a"), "delivered");
}

/// A message is refused, and the refusal recorded, when no channel reaches
/// the session: a live message to a session that ended, or a session whose
/// harness shows no hook.
#[test]
fn a_message_with_no_channel_is_refused_and_recorded() {
    let send = |d: &test_daemon::TestDaemon, live: bool| {
        crate::test_answers::json(
            send_text(
                d,
                &invocation(d),
                &new_request_id(),
                "@[claude-code:s1]",
                "rebase after my commit",
                live,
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
        send_text(
            &d,
            &invocation(&d),
            &new_request_id(),
            "@[sessions]",
            "pause pushes",
            true,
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
        &new_request_id(),
        &s1(),
        &crate::protocol::steps::AnswerStep {
            value: "allow".into(),
            standing: true,
            reason: None,
            pending: None,
        },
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

/// A fixture app-server listening on `socket`, logging the turns and
/// archived threads it was sent into its own directory.
fn fake_codex(socket: &std::path::Path) -> CodexFixture {
    use crate::live_events::fake_codex::FakeCodex;
    use std::io::Write as _;
    let dir = tempfile::tempdir().unwrap();
    let files = dir.path().to_owned();
    let threads = std::sync::atomic::AtomicU64::new(0);
    std::fs::create_dir_all(socket.parent().unwrap()).unwrap();
    let server = FakeCodex::start(socket, Vec::new(), move |request| {
        match request["method"].as_str() {
            Some("thread/loaded/list") => {
                let loaded: Vec<_> = std::fs::read_to_string(files.join("loaded"))
                    .into_iter()
                    .collect();
                return json!({"data":loaded,"nextCursor":null});
            }
            Some("thread/read") => {
                let id = &request["params"]["threadId"];
                let loaded = std::fs::read_to_string(files.join("loaded")).ok();
                let status = if loaded.as_deref().is_some_and(|thread| id == thread) {
                    "idle"
                } else {
                    "notLoaded"
                };
                return json!({"thread":{"id":id, "status":{"type":status}}});
            }
            Some("thread/resume") => {
                return json!({"thread":{"id":request["params"]["threadId"],"turns":[]}});
            }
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
    });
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

/// A fixture app-server where the daemon finds Codex's.
fn hosted_codex(d: &test_daemon::TestDaemon) -> CodexFixture {
    fake_codex(&d.daemon.acts.codex())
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
    let request_id = new_request_id();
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
        accepted_act(
            &d.daemon,
            &invocation(&d),
            &format!("{request_id}-stop"),
            DeliveryEvent::Control
        )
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
            send_text(
                &d,
                &invocation(&d),
                &new_request_id(),
                target,
                "review my diff",
                false,
            )
            .unwrap_or_else(|failure| failure.answer()),
        )
        .unwrap()
    };
    assert_eq!(send("@[role:reviewer]")["error"]["kind"], "not_found");
    author(
        &d.daemon,
        &invocation(&d),
        new_request_id(),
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
    let started = crate::test_answers::ok(crate::test_daemon::Call::new("start", serde_json::json!({"role": Some("reviewer"), "cwd": work.path(), "text": "look at the store"})).authorship(invocation(&d).authorship)
        .wake(polylogue_reading::operation::Wake::Operator).answer(&d.daemon));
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
        send_text(
            &d,
            &invocation(&d),
            &new_request_id(),
            "@[role:reviewer]",
            "review my diff",
            false,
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
        send_text(
            &d,
            &invocation(&d),
            &new_request_id(),
            "@[role:reviewer]",
            "one more",
            false,
        )
        .unwrap(),
    );
    assert_eq!(restarted["deliveries"][0]["session"], "codex:t2");
    assert!(turns(fixture.path())[2].contains("one more"));
    // A role's harness and an explicit other harness conflict.
    let conflict = serde_json::to_value(crate::test_daemon::Call::new("start", serde_json::json!({"in": Some("hermes"), "role": Some("reviewer"), "cwd": work.path(), "text": "x"})).authorship(invocation(&d).authorship)
        .wake(polylogue_reading::operation::Wake::Operator).answer(&d.daemon))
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
        new_request_id(),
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
        .wake(polylogue_reading::operation::Wake::Operator)
        .answer(&d.daemon),
    );
    d.daemon
        .acts
        .release_host(&SessionId::parse("codex:t1").unwrap());
    let send = || {
        // Parse each retry independently, as a client supplying no request ID.
        let authorship = invocation(&d).authorship;
        let author = command_surface::Author::parse(&authorship.author.to_string()).unwrap();
        let request = crate::commands::declarations()
            .parse_http_call(
                json!({"operation":"rows","arguments":{
                    "references": ["role:reviewer"],
                    "steps": [{"verb": "send", "text": "review my diff"}]
                }}),
                &author,
            )
            .unwrap();
        let answer = crate::test_daemon::Call::from_request(&request)
            .authorship(authorship)
            .wake(polylogue_reading::operation::Wake::Operator)
            .answer(&d.daemon);
        let crate::protocol::line::StepAnswer::Sent(sent) = crate::test_answers::step(answer)
        else {
            panic!("expected a send report");
        };
        let [crate::protocol::acts::SendTarget::Session(reply)] = sent.reached.as_slice() else {
            panic!("expected a hosted role recipient: {sent:?}");
        };
        serde_json::to_value(reply).unwrap()
    };
    let first = send();
    assert_eq!(first["deliveries"][0]["session"], "codex:t2");
    assert_eq!(first["deliveries"][0]["role"], "reviewer");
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

/// Parse the exact argument example sent to a recipient.
fn reply_arguments(text: &str) -> serde_json::Value {
    let raw = text
        .rsplit_once(" in `")
        .unwrap()
        .1
        .split_once("`. ")
        .unwrap()
        .0;
    serde_json::from_str(raw).unwrap()
}

#[test]
fn message_text_names_the_write_tool() {
    let reply = "Reach the sender with a `send` step (tool `polylogue_act`).";
    for about in [None, Some("session:x")] {
        let text = message_text("d1", "p1", "operator", reply, "rebase please", about);
        let header = "Message from operator (delivery:d1, annotation:p1):\nrebase please\n";
        let subject = about.map(|s| format!("About: {s}\n")).unwrap_or_default();
        assert!(text.starts_with(&format!(
            "{header}{subject}To record a reply, use `polylogue_write` with operation `rows`"
        )));
        assert!(text.ends_with(reply));
        assert_eq!(
            reply_arguments(&text),
            json!({
                "selection":"annotation:p1@p1",
                "steps":[{"verb":"note","text":"Your answer","as":"finding","replies_to":["annotation:p1@p1"]}]
            })
        );
    }
}

/// A message that starts a new role instance tells it how to answer.
#[test]
fn new_instance_ping_text_says_how_to_reply() {
    let text = new_instance_message_text(
        "d1",
        "operator",
        "Reach the sender with a `send` step (tool `polylogue_act`).",
        "rebase please",
        Some("session:x"),
    );
    assert_eq!(
        text,
        "Message from operator:\nrebase please\nAbout: session:x\nTo record a reply, include `\"replies_to\":[\"delivery:d1\"]` in the `note` step of `polylogue_write`. Reach the sender with a `send` step (tool `polylogue_act`)."
    );
}

/// A message names a party a reply can reach: the sender itself when it is
/// a main session; for a subagent, which no channel addresses on its own,
/// the parent session whose process runs it, or, with no parent known, the
/// note (session-control.md, send, the record).
#[test]
fn a_message_names_who_a_reply_reaches() {
    use polylogue_model::Author;
    use polylogue_model::authorship::{Authorship, Channel as Via};
    let d = test_daemon::start_with_clock("reply line", at("2026-03-02T10:00:00Z"));
    let by = |author: &str, process: Option<&str>| {
        let authorship = Authorship {
            author: Author::Agent(Some(SessionId::parse(author).unwrap())),
            via: Via::Mcp,
        };
        let invocation = d
            .daemon
            .invocation(&authorship)
            .with_process_session(process.map(str::to_owned));
        message_text(
            "d1",
            "p1",
            author,
            &reply_line(&invocation),
            "rebase please",
            None,
        )
    };
    let main = by("claude-code:s1", None);
    assert!(
        main.ends_with("Reach the sender with a `send` step (tool `polylogue_act`)."),
        "{main}"
    );
    let subagent = by("claude-code:agent-a7f3", Some("claude-code:s1"));
    assert!(
        subagent.starts_with("Message from claude-code:agent-a7f3 (delivery:d1"),
        "{subagent}"
    );
    assert!(
        subagent.ends_with(
            "Sent by a subagent of claude-code:s1; reply to claude-code:s1 with a `send` step (tool `polylogue_act`)."
        ),
        "{subagent}"
    );
    let orphan = by("claude-code:agent-a7f3", None);
    assert!(
        orphan.ends_with("Sent by a subagent, which a send cannot reach; reply with the note."),
        "{orphan}"
    );
}

/// An answer written the way the pack says is an annotation linked to the message.
#[test]
fn an_authored_finding_replies_to_the_message() {
    use polylogue_model::annotation::LinkRole;
    let d = test_daemon::start_with_clock("answer through rows", at("2026-03-02T10:00:00Z"));
    let sent = crate::test_answers::json(
        send_text(
            &d,
            &invocation(&d),
            &new_request_id(),
            "@[claude-code:s1]",
            "is the rebase done?",
            true,
        )
        .unwrap(),
    );
    let message = sent["message"].as_str().unwrap().to_owned();
    let delivery = sent["deliveries"][0]["delivery"].as_str().unwrap();
    let reader = d.daemon.reads.reader().unwrap();
    let (_, text) = reader.delivery(delivery).unwrap().unwrap();
    drop(reader);
    let mut arguments = reply_arguments(&text);
    arguments["steps"][0]["text"] = json!("rebased onto master");
    let answer = test_daemon::Call::new("rows", arguments).answer(&d.daemon);
    let crate::protocol::line::StepAnswer::WroteEach(outcome) = crate::test_answers::step(answer)
    else {
        panic!("expected a note on the message");
    };
    assert_eq!(outcome.written, 1);
    let id = outcome.id.as_deref().unwrap();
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
    drop(reader);
    // The sender finds the reply by what links to its message
    // (session-control.md, send, replies).
    let replies = crate::test_answers::ok(crate::test_answers::listing(test_daemon::call(
        &d.daemon,
        "rows",
        json!({"selection": format!("annotations where links_to:annotation:{message}")}),
    )));
    let ids: Vec<_> = replies["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| row["id"].as_str().unwrap().to_owned())
        .collect();
    assert_eq!(ids, [id.to_owned()], "{replies}");
}

/// A delivery reads as the request that created it, whatever outcome
/// events were recorded on it later, each a request of its own
/// (references.md, `delivery:`).
#[test]
fn a_delivery_reads_as_the_request_that_created_it() {
    use polylogue_store::read::authored_read::AuthoredRead;
    let d = test_daemon::start_with_clock("delivery read", at("2026-03-02T10:00:00Z"));
    prepared(&d, "m1", "rebase please");
    for outcome in [DeliveryOutcome::Unknown, DeliveryOutcome::InConversation] {
        record_outcome(
            &d.daemon,
            &invocation(&d),
            "m1",
            DeliveryFacts::new(outcome, None, "seen"),
        )
        .unwrap();
    }
    let reader = d.daemon.reads.reader().unwrap();
    match reader
        .authored_record(&polylogue_model::Reference::Delivery("m1".into()))
        .unwrap()
    {
        Some(AuthoredRead::Local { record, .. }) => assert_eq!(record.reference, "request:m1"),
        other => panic!("{other:?}"),
    }
}

/// A headless resume runs only in the session's recorded directory: with
/// none recorded, or one that no longer exists, it is `not_sent` by name,
/// the reason recorded with its `kind` and directory, and nothing runs in
/// the daemon's own directory.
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
    // An imported file names a session ID that would be read as an option.
    let hostile = "--settings={\"hooks\":{}}";
    std::fs::write(
        d.home.join(".claude/projects/-p/hostile.jsonl"),
        format!(
            "{}\n",
            serde_json::json!({
                "type": "user", "uuid": "u10", "sessionId": hostile,
                "timestamp": "2026-03-01T10:00:00Z", "cwd": d.home,
                "message": {"role": "user", "content": "plan the otter release"}
            })
        ),
    )
    .unwrap();
    d.wait_for(|status| status["store"]["messages"] == 3);
    let reason = |session: &str, request: &str| {
        let send = || {
            crate::test_answers::ok(
                send_text(&d, &invocation(&d), request, session, "rebase", false).unwrap(),
            )
            .deliveries[0]
                .clone()
        };
        let row = &send();
        assert_eq!(row.outcome, ActOutcome::NotSent);
        assert_eq!(row.channel, Some(Channel::Resume));
        // A repeat of the request repeats the same row from the same
        // record, only noting that it repeats.
        let repeated = send();
        assert!(
            repeated
                .note
                .as_deref()
                .is_some_and(|note| note.starts_with("repeats the act"))
        );
        assert_eq!(
            ActReport {
                note: None,
                ..repeated
            },
            *row
        );
        let delivery = row.delivery.as_str();
        d.wait_for(|status| status["pending_writes"]["delivery_outcomes"] == 0);
        let reader = d.daemon.reads.reader().unwrap();
        let rows = reader
            .query(
                "SELECT outcome, reason FROM delivery_event WHERE delivery=?1",
                &[polylogue_store::SqlValue::Text(delivery.into())],
            )
            .unwrap();
        assert_eq!(rows.len(), 1, "{rows:?}");
        assert_eq!(rows[0]["outcome"], "not_sent");
        serde_json::from_str::<Value>(rows[0]["reason"].as_str().unwrap()).unwrap()
    };
    assert_eq!(
        reason("claude-code:s1", "resume-unknown"),
        json!({"kind": "directory_unknown"})
    );
    assert_eq!(
        reason("claude-code:s9", "resume-missing"),
        json!({"kind": "directory_missing", "path": "/home/op/gone"})
    );
    let refused = reason(&format!("claude-code:{hostile}"), "resume-hostile");
    assert_eq!(refused["kind"], "failed", "{refused}");
    assert!(
        refused["message"]
            .as_str()
            .is_some_and(|message| message.contains("is not one claude-code issues")),
        "{refused}"
    );
}

/// Allowing a request is the operator's, or the starter's of that hosted
/// session; an observed session's requests (no starter) are the operator's.
#[test]
fn only_the_operator_or_the_starter_allows_a_request() {
    use polylogue_model::{Author, SessionId};
    let agent = |id: &str| Author::Agent(Some(SessionId::parse(id).unwrap()));
    let starter = agent("claude-code:starter");
    assert!(may_allow(&Author::Operator, None));
    assert!(may_allow(&Author::Operator, Some(&starter)));
    assert!(may_allow(&starter, Some(&starter)));
    assert!(!may_allow(&agent("codex:other"), Some(&starter)));
    assert!(!may_allow(&starter, None));
    assert!(!may_allow(&Author::Unattributed, None));
    // An unknown starter matches no one, unknown callers included.
    assert!(!may_allow(
        &Author::Unattributed,
        Some(&Author::Unattributed)
    ));
}

/// A standing answer to `s1` for `tool` with `input`, as `answer --standing`
/// records it.
fn standing_answer(d: &test_daemon::TestDaemon, id: &str, tool: &str, input: Value) {
    deliver(
        d,
        id,
        Delivery {
            refs: vec!["request:claude-code:s1#1".into()],
            channel: Some(Channel::Hook),
            control: Some(Control::Answer {
                request: "request:claude-code:s1#1".into(),
                approve: true,
                text: None,
                standing: true,
                tool: Some(tool.into()),
                input,
            }),
            ..delivery_to("claude-code:s1", DeliveryEvent::Control, "")
        },
    );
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

#[test]
fn standing_permissions_are_exact_one_shot_and_compete_at_admission() {
    let mut d = test_daemon::start_with_clock("permission owner", at("2026-03-01T10:05:00Z"));
    let input = json!({"path":"notes","change":{"from":1,"to":2}});
    standing_answer(&d, "allow-first", "Edit", input.clone());
    standing_answer(&d, "duplicate", "Edit", input);
    assert_eq!(outcome(&d, "duplicate"), "not_sent");
    // The later answer is refused naming the one that won.
    let late = answer_reply(previous_send(&d.daemon, "duplicate").unwrap());
    let late = late.failure().expect("the later answer is refused");
    assert_eq!(late.code.as_deref(), Some("conflict"));
    assert_eq!(
        late.message,
        "already_answered: request:claude-code:s1#1 was answered by delivery:allow-first"
    );
    let reordered = json!({"change":{"to":2,"from":1},"path":"notes"});
    assert_eq!(
        decision(&d, "Write", reordered.clone())["decision"],
        Value::Null
    );
    assert_eq!(
        decision(
            &d,
            "Edit",
            json!({"path":"notes","change":{"to":2,"from":"1"}})
        )["decision"],
        Value::Null
    );
    let winners = std::thread::scope(|scope| {
        let a = scope.spawn(|| decision(&d, "Edit", reordered.clone()));
        let b = scope.spawn(|| decision(&d, "Edit", reordered.clone()));
        [a.join().unwrap(), b.join().unwrap()]
    });
    assert_eq!(
        winners
            .iter()
            .filter(|r| r["delivery"] == "allow-first")
            .count(),
        1
    );
    assert_eq!(
        winners.iter().filter(|r| r["decision"].is_null()).count(),
        1
    );
    d.restart();
    assert!(decision(&d, "Edit", reordered)["decision"].is_null());
    assert_eq!(outcome(&d, "allow-first"), "unknown");
}

#[test]
fn a_failed_flag_write_leaves_the_committed_message_for_refresh() {
    let d = test_daemon::start_with_clock("hint", at("2026-03-01T10:05:00Z"));
    let dir = d.daemon.acts.mail();
    std::fs::create_dir_all(dir).unwrap();
    let parent = dir.join("claude-code");
    std::fs::write(&parent, b"blocked").unwrap();
    prepared(&d, "waiting", "first");
    assert!(d.daemon.acts.hand_to_hook(&s1()).is_err());
    std::fs::remove_file(parent).unwrap();
    finish_ended(&d.daemon, d.daemon.clock.now_ms(), false);
    assert!(crate::mailbox::raised(dir, &s1()));
    assert_eq!(claim_ids(&d), ["waiting"]);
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
    let answer = send_text(d, &invocation(d), request, target, text, false)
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
/// record rather than sending once the session appears; a message waiting
/// in the mailbox repeats as `prepared`, never `unknown`.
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
    // A message waiting in the mailbox.
    prepared(&d, "waiting-0", "unused");
    let waiting = previous_send(&d.daemon, "waiting-0").unwrap();
    assert_eq!(waiting.outcome, ActOutcome::Prepared);
    assert_eq!(waiting.channel, Some(Channel::Hook));
}

/// The line compares the whole request before any act runs, so a request ID
/// used again for a changed act is a conflict and reaches no one, whichever
/// act it is.
#[test]
fn a_request_id_used_for_a_changed_act_is_a_conflict() {
    let d = test_daemon::start_with_clock("changed acts", at("2026-03-01T10:05:00Z"));
    let act = |id: &str, target: &str, step: &Value| {
        serde_json::to_value(
            crate::test_daemon::Call::new("rows", json!({"references": [target], "steps": [step]}))
                .id(id)
                .authorship(invocation(&d).authorship)
                .wake(polylogue_reading::operation::Wake::Operator)
                .answer(&d.daemon),
        )
        .unwrap()
    };
    let (s1, other) = ("session:claude-code:s1", "session:claude-code:ghost");
    let cases = [
        (
            (s1, json!({"verb": "send", "text": "hello"})),
            (s1, json!({"verb": "send", "text": "goodbye"})),
        ),
        (
            (s1, json!({"verb": "answer", "value": "allow"})),
            (s1, json!({"verb": "answer", "value": "deny"})),
        ),
        (
            (s1, json!({"verb": "interrupt"})),
            (other, json!({"verb": "interrupt"})),
        ),
        (
            (s1, json!({"verb": "resume", "in": "codex"})),
            (
                s1,
                json!({"verb": "resume", "in": "codex", "at": "message:claude-code:u1"}),
            ),
        ),
    ];
    for (n, ((target, first), (changed_target, changed))) in cases.iter().enumerate() {
        let id = format!("changed-{n}");
        act(&id, target, first);
        let refused = act(&id, changed_target, changed);
        assert_eq!(refused["error"]["kind"], "conflict", "{changed}: {refused}");
    }
}

/// Mail to a session is not a mark on it: reading the session, or one of its
/// messages, opens with the notes about it and without the letters.
#[test]
fn a_reading_opens_without_the_mail_sent_to_its_session() {
    let d = test_daemon::start_with_clock("mail", at("2026-03-01T10:05:00Z"));
    let call = |id: &str, target: &str, step: Value| {
        serde_json::to_value(
            crate::test_daemon::Call::new("rows", json!({"references": [target], "steps": [step]}))
                .id(id)
                .authorship(invocation(&d).authorship)
                .wake(polylogue_reading::operation::Wake::Operator)
                .answer(&d.daemon),
        )
        .unwrap()
    };
    let session = "session:claude-code:s1";
    call(
        "letter",
        session,
        json!({"verb": "send", "text": "the ferry timetable"}),
    );
    call(
        "mark",
        session,
        json!({"verb": "note", "text": "keep the harbour plan"}),
    );
    let sent = call(
        "listed",
        "annotation:letter-0-0-message",
        json!({"verb": "read"}),
    );
    for target in [session, "message:claude-code:u1"] {
        let read = call("read", target, json!({"verb": "read"})).to_string();
        assert!(read.contains("keep the harbour plan"), "{target}: {read}");
        assert!(
            !read.contains("the ferry timetable"),
            "{target}: {read}\n{sent}"
        );
    }
}

/// The sender is never its own recipient.
#[test]
fn a_session_never_sends_to_itself() {
    let d = test_daemon::start_with_clock("self", at("2026-03-01T10:05:00Z"));
    let mut me = invocation(&d);
    me.authorship.author = polylogue_model::Author::Agent(Some(s1()));
    let answer =
        serde_json::to_value(send_text(&d, &me, "to-self", "claude-code:s1", "hi", false).unwrap())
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
        .wake(polylogue_reading::operation::Wake::Operator)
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
    std::fs::write(fixture.path().join("loaded"), orphan.thread()).unwrap();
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
            new_request_id(),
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
            .wake(polylogue_reading::operation::Wake::Operator)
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

/// Replaces the stopped daemon's index with one of another format, so the
/// next start begins from an empty index and catches up from the archive.
fn restart_over_an_empty_index(d: &mut test_daemon::TestDaemon) {
    let index = d.daemon.archive.paths.index_db();
    d.restart_after_stop(|| {
        rusqlite::Connection::open(&index)
            .unwrap()
            .execute_batch("PRAGMA user_version=1; CREATE TABLE synthetic_older(value)")
            .unwrap();
    });
}

/// A session the index does not know yet has not ended: a message pending
/// to a running session across a restart that rebuilds the index stays
/// pending with its flag raised, and one to a session whose hook events
/// say it ended is recorded `not_sent` once the index has caught up
/// (session-control.md, the mailbox).
#[test]
fn a_start_over_an_empty_index_ends_no_message_to_a_running_session() {
    let mut running = test_daemon::start_with_clock("running", at("2026-03-01T10:05:00Z"));
    prepared(&running, "message-a", "first");
    crate::mailbox::raise(running.daemon.acts.mail(), &s1()).unwrap();
    restart_over_an_empty_index(&mut running);
    running.wait_for(|status| status["store"]["messages"] == 1);
    let reader = running.daemon.reads.reader().unwrap();
    let (row, _) = reader.delivery("message-a").unwrap().unwrap();
    assert_eq!(row.events, Vec::<String>::new());
    drop(reader);
    assert!(crate::mailbox::raised(running.daemon.acts.mail(), &s1()));
    assert_eq!(claim_ids(&running), ["message-a"]);

    let mut ended = test_daemon::start_with_clock("ended", at("2026-03-02T10:00:00Z"));
    hook_events(
        &ended.config,
        &[("claude-code", "s1", "SessionEnd", "2026-03-01T10:01:00Z")],
    );
    prepared(&ended, "message-b", "second");
    crate::mailbox::raise(ended.daemon.acts.mail(), &s1()).unwrap();
    restart_over_an_empty_index(&mut ended);
    ended.wait_for(|status| {
        status["store"]["messages"] == 1
            && ended
                .daemon
                .reads
                .reader()
                .unwrap()
                .delivery("message-b")
                .unwrap()
                .is_some_and(|(row, _)| !row.events.is_empty())
    });
    let reader = ended.daemon.reads.reader().unwrap();
    let (row, _) = reader.delivery("message-b").unwrap().unwrap();
    assert_eq!(row.events, ["not_sent"]);
    drop(reader);
    assert!(!crate::mailbox::raised(ended.daemon.acts.mail(), &s1()));
}

/// Appends hook events to the home's hook spool, as installed hooks write
/// them: each `(provider, native session, event, time)`.
fn hook_events(config: &polylogue_engine::Config, events: &[(&str, &str, &str, &str)]) {
    use std::io::Write as _;
    let spool = config.spool_dir(polylogue_sources::hook_spool::ORIGIN);
    std::fs::create_dir_all(&spool).unwrap();
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(spool.join("session-events.ndjson"))
        .unwrap();
    for (provider, session, event, at) in events {
        let at_ns = at.parse::<jiff::Timestamp>().unwrap().as_nanosecond();
        let line = json!({"at_ns": at_ns.to_string(), "event": event, "provider": provider,
            "session_id": session, "payload": {"session_id": session}});
        writeln!(file, "{line}").unwrap();
    }
}

/// Live state that is absent or being recomputed says nothing about a
/// session's end: while a recompute of the live tables has emptied the
/// live facts and their summaries are not yet computed again, a session
/// running by its hook events, whose transcript last grew long ago, keeps
/// its pending message and raised flag, and its hosted connection
/// (session-control.md, the mailbox).
#[test]
fn a_live_recompute_ends_no_message_or_host_of_a_running_session() {
    use polylogue_model::live::LiveState;
    let d = test_daemon::start_with_clock("running by hooks", at("2026-03-01T10:30:00Z"));
    let now = d.daemon.config.requests.now().unix_ms();
    // Transcripts last grew at 10:00, past the live window; hook events at
    // 10:25 say both sessions run.
    let rollouts = d.home.join(".codex/sessions/2026/03/01");
    std::fs::create_dir_all(&rollouts).unwrap();
    std::fs::write(
        rollouts.join("rollout-2026-03-01T10-00-00-t1.jsonl"),
        [
            json!({"timestamp": "2026-03-01T10:00:00Z", "type": "session_meta",
                "payload": {"id": "t1", "cwd": "/home/op/project"}}),
            json!({"timestamp": "2026-03-01T10:00:00Z", "type": "response_item",
                "payload": {"type": "message", "role": "user",
                    "content": [{"type": "input_text", "text": "hosted work"}]}}),
        ]
        .iter()
        .map(|line| format!("{line}\n"))
        .collect::<String>(),
    )
    .unwrap();
    hook_events(
        &d.config,
        &[
            (
                "claude-code",
                "s1",
                "UserPromptSubmit",
                "2026-03-01T10:25:00Z",
            ),
            ("codex", "t1", "UserPromptSubmit", "2026-03-01T10:25:00Z"),
        ],
    );
    let state = |session: &str| {
        d.daemon
            .reads
            .reader()
            .unwrap()
            .live_state(session, now)
            .unwrap()
    };
    let hosted = SessionId::parse("codex:t1").unwrap();
    d.wait_for(|_| {
        [s1(), hosted.clone()].iter().all(|session| {
            state(&session.to_string()).is_some_and(|s| s.view.state == LiveState::Working)
        })
    });
    // Hosting `codex:t1`: the fixture app-server's first thread is `t1`.
    let fixture = hosted_codex(&d);
    let request_id = new_request_id();
    let work = tempfile::tempdir().unwrap();
    let source = s1();
    let started = crate::test_answers::json(
        super::resume_in(
            &d.daemon,
            &invocation(&d),
            &Continuation {
                request_id: &request_id,
                source: &source,
                harness: "codex",
                cwd: Some(work.path()),
                at: None,
                stop_source: false,
            },
        )
        .unwrap(),
    );
    assert_eq!(started["session"], "codex:t1");
    assert_eq!(turns(fixture.path()).len(), 1);
    prepared(&d, "message-a", "first");
    crate::mailbox::raise(d.daemon.acts.mail(), &s1()).unwrap();
    finish_ended(&d.daemon, now, false);
    assert_eq!(
        d.daemon.acts.hosted_sessions(),
        std::slice::from_ref(&hosted)
    );
    assert!(crate::mailbox::raised(d.daemon.acts.mail(), &s1()));

    let pause = recompute_live(&d);
    let wiped = state("claude-code:s1").unwrap();
    assert_eq!(
        (wiped.facts.last_at, wiped.view.state),
        (None, LiveState::Ended),
        "the recompute leaves only the transcript's growth"
    );
    assert!(!d.daemon.status_snapshot.catching_up());
    finish_ended(&d.daemon, now, false);
    assert_eq!(
        (
            crate::mailbox::raised(d.daemon.acts.mail(), &s1()),
            d.daemon.acts.hosted_sessions(),
        ),
        (true, vec![hosted]),
        "the flag stays raised and the host is kept"
    );
    // Once the summaries run again, no outcome was recorded meanwhile.
    pause.release();
    d.wait_for(|status| status["pending_writes"]["delivery_outcomes"] == 0);
    let reader = d.daemon.reads.reader().unwrap();
    let (row, _) = reader.delivery("message-a").unwrap().unwrap();
    assert_eq!(row.events, Vec::<String>::new());
}

/// A delivery durably enqueued, before its launch attempt.
fn queued_for_resume(d: &test_daemon::TestDaemon, id: &str) {
    prepared_on(d, id, id, Channel::Resume);
    record_outcome(
        &d.daemon,
        &invocation(d),
        id,
        DeliveryFacts::new(DeliveryOutcome::Routed, Some(Channel::Resume), "queued"),
    )
    .unwrap();
}

#[test]
fn a_failed_resume_is_recorded_when_the_sender_has_disconnected() {
    let d = test_daemon::start("disconnected resume caller");
    let dir = tempfile::tempdir().unwrap();
    queued_for_resume(&d, "failed-launch");
    let run = ResumeRun {
        session: s1(),
        delivery: "failed-launch".into(),
        argv: vec!["./missing-executable".into()],
        cwd: dir.path().to_owned(),
    };
    let (started, replies) = mpsc::channel();
    drop(replies);
    assert!(resume_once(&d.daemon, &run, Some(started)).is_none());
    assert_eq!(outcome(&d, "failed-launch"), "not_sent");
}

#[test]
fn a_catch_up_without_requests_leaves_the_queued_resume_to_the_serving_daemon() {
    use crate::daemon::server::{DaemonRun, serve};
    let mut d = test_daemon::start_with_clock("pending", at("2026-03-01T10:05:00Z"));
    queued_for_resume(&d, "queued");
    assert!(claim_ids(&d).is_empty());
    let root = d.daemon.archive.root.clone();
    let startup = crate::config::Startup::for_test(d.config.clone(), &root);
    let paths = polylogue_store::paths::HomePaths::of(&root);
    let position = || {
        let pool = polylogue_store::ReadPool::observe(&paths).unwrap();
        let position = pool.reader().unwrap().read_position().unwrap();
        (position.inputs, position.authored)
    };
    d.restart_after_stop(|| {
        let before = position();
        let run = serve(
            &startup,
            DaemonRun {
                while_used: None,
                captures: false,
                lifetime: polylogue_engine::Lifetime::UntilIdle,
            },
        );
        let summary = run.result.unwrap().unwrap();
        assert_eq!(run.exit, 0, "{summary:?}");
        assert_eq!(position(), before);
    });
    assert_eq!(claim_ids(&d), ["queued"]);
    assert!(claim_ids(&d).is_empty());
}

#[test]
fn a_restart_transfers_only_proven_unstarted_resumes() {
    let mut d = test_daemon::start_with_clock("launch fence", at("2026-03-01T10:05:00Z"));
    prepared_on(&d, "unproven", "unproven", Channel::Resume);
    queued_for_resume(&d, "spent");
    queued_for_resume(&d, "queued");
    consume(
        &d.daemon,
        &invocation(&d),
        "launch",
        &s1(),
        Mailbox::BeginResume { id: "spent".into() },
    )
    .unwrap();
    assert!(claim_ids(&d).is_empty());
    d.restart();
    assert_eq!(claim_ids(&d), ["queued"]);
    assert!(claim_ids(&d).is_empty());
    assert_eq!(outcome(&d, "spent"), "unknown");
    assert_eq!(
        previous_send(&d.daemon, "unproven").unwrap().outcome,
        ActOutcome::Unknown
    );
}

/// Starts a resumed run of `s1` that runs until `go` appears in `dir`, and
/// queues behind it a run that leaves `resumed-b` in `dir` when it starts.
fn queue_behind_a_run(d: &test_daemon::TestDaemon, dir: &std::path::Path) {
    queued_for_resume(d, "message-a");
    queued_for_resume(d, "message-b");
    let run = |delivery: &str, script: &str| ResumeRun {
        session: s1(),
        delivery: delivery.into(),
        argv: vec!["sh".into(), "-c".into(), script.into()],
        cwd: dir.into(),
    };
    let started = d
        .daemon
        .acts
        .resume(run(
            "message-a",
            "while [ ! -e go ]; do sleep 0.01; done; touch ended-a",
        ))
        .unwrap()
        .expect("the first run starts");
    assert_eq!(started.recv().unwrap(), Ok(()));
    assert!(
        d.daemon
            .acts
            .resume(run("message-b", "touch resumed-b"))
            .unwrap()
            .is_none(),
        "the second run queues"
    );
}

/// Waits, looking again at each status change and often, until `done`.
fn until(d: &test_daemon::TestDaemon, done: impl Fn() -> bool) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
    while !done() {
        assert!(std::time::Instant::now() < deadline, "never happened");
        let seen = d.daemon.status.changes();
        d.daemon.status.wait_past(
            seen,
            std::time::Instant::now() + std::time::Duration::from_millis(20),
            None,
        );
    }
}

/// Waits until the agent has asked for a permission. `delivered` and a busy
/// host only say the host wrote the prompt; the agent counts a prompt before
/// it asks.
fn until_asked(d: &test_daemon::TestDaemon, session: &SessionId) {
    until(d, || d.daemon.acts.host_request(session).unwrap().is_some());
}

fn outcomes(d: &test_daemon::TestDaemon, delivery: &str) -> Vec<String> {
    let reader = d.daemon.reads.reader().unwrap();
    reader.delivery(delivery).unwrap().unwrap().0.events
}

/// A message queued behind a resumed run is decided only on settled live
/// state: while a recompute of the live tables has emptied the facts of a
/// session running by its hook events and its summary is pending, the
/// message stays queued, no harness starts and nothing is recorded; once
/// the summary shows the session resumed by hand after the run, its next
/// hook takes the message (session-control.md, send, concurrency).
#[test]
fn a_live_recompute_resumes_no_queued_message_to_a_running_session() {
    use polylogue_model::live::LiveState;
    let d = test_daemon::start_with_clock("running by hooks", at("2026-03-01T10:20:00Z"));
    let ended_at = d.daemon.clock.now_ms();
    let state = || {
        d.daemon
            .reads
            .reader()
            .unwrap()
            .live_state("claude-code:s1", ended_at)
            .unwrap()
    };
    // The transcript last grew at 10:00, past the live window; a hook
    // event at 10:15 says the session runs.
    hook_events(
        &d.config,
        &[(
            "claude-code",
            "s1",
            "UserPromptSubmit",
            "2026-03-01T10:15:00Z",
        )],
    );
    d.wait_for(|_| state().is_some_and(|s| s.view.state == LiveState::Working));
    let work = tempfile::tempdir().unwrap();
    queue_behind_a_run(&d, work.path());

    let pause = recompute_live(&d);
    let wiped = state().unwrap();
    assert_eq!(
        (wiped.view.state, wiped.summary_pending),
        (LiveState::Ended, true),
        "the recompute leaves only the transcript's growth"
    );
    assert_eq!(
        queued(&d.daemon, &s1(), Some(&wiped), ended_at),
        QueuedRun::Wait
    );
    // The first run ends at the clock's 10:20; the session is resumed by
    // hand a minute later.
    std::fs::write(work.path().join("go"), "").unwrap();
    until(&d, || work.path().join("ended-a").exists());
    hook_events(
        &d.config,
        &[(
            "claude-code",
            "s1",
            "UserPromptSubmit",
            "2026-03-01T10:21:00Z",
        )],
    );
    assert!(!crate::mailbox::raised(d.daemon.acts.mail(), &s1()));
    pause.release();
    let resumed_by_hand = "2026-03-01T10:21:00Z"
        .parse::<jiff::Timestamp>()
        .unwrap()
        .as_millisecond();
    d.wait_for(|_| state().is_some_and(|s| s.facts.last_at == Some(resumed_by_hand)));
    assert_eq!(
        queued(&d.daemon, &s1(), state().as_ref(), ended_at),
        QueuedRun::Hook
    );
    until(&d, || {
        crate::mailbox::raised(d.daemon.acts.mail(), &s1())
            || outcome(&d, "message-b") != "prepared"
    });
    assert_eq!(
        (
            outcomes(&d, "message-b"),
            work.path().join("resumed-b").exists(),
        ),
        (vec!["routed".to_owned(), "routed".to_owned()], false),
        "the hook takes the message and no harness started"
    );
    assert_eq!(claim_ids(&d), ["message-b"]);
}

/// Right after a resumed run exits, its own recent growth still shows the
/// session running: the queued message is not handed to a hook that will
/// never come, and once the run's end is in the index it is resumed
/// (session-control.md, send, concurrency).
#[test]
fn a_queued_message_waits_for_the_previous_runs_end_then_resumes() {
    use polylogue_model::live::LiveState;
    let d = test_daemon::start_with_clock("just resumed", at("2026-03-01T10:05:00Z"));
    let ended_at = d.daemon.clock.now_ms();
    let state = || {
        d.daemon
            .reads
            .reader()
            .unwrap()
            .live_state("claude-code:s1", ended_at)
            .unwrap()
    };
    let work = tempfile::tempdir().unwrap();
    queue_behind_a_run(&d, work.path());
    std::fs::write(work.path().join("go"), "").unwrap();
    until(&d, || work.path().join("ended-a").exists());
    // The transcript grew at 10:00, within the live window, and no live
    // event has said the run ended.
    let growing = state().unwrap();
    assert_eq!(
        (growing.view.state, growing.facts_recorded),
        (LiveState::Unknown, false)
    );
    assert_eq!(
        queued(&d.daemon, &s1(), Some(&growing), ended_at),
        QueuedRun::Wait
    );
    assert!(!crate::mailbox::raised(d.daemon.acts.mail(), &s1()));
    // The run's own end arrives.
    hook_events(
        &d.config,
        &[("claude-code", "s1", "SessionEnd", "2026-03-01T10:04:00Z")],
    );
    d.wait_for(|_| state().is_some_and(|s| s.view.state == LiveState::Ended));
    assert_eq!(
        queued(&d.daemon, &s1(), state().as_ref(), ended_at),
        QueuedRun::Resume
    );
    until(&d, || {
        crate::mailbox::raised(d.daemon.acts.mail(), &s1())
            || outcome(&d, "message-b") != "prepared"
    });
    until(&d, || outcome(&d, "message-b") == "delivered");
    assert!(outcomes(&d, "message-b").iter().any(|v| v == "unknown"));
    until(&d, || work.path().join("resumed-b").exists());
    assert!(!crate::mailbox::raised(d.daemon.acts.mail(), &s1()));
}

/// Holds the summaries, so nothing fills the live facts again, and
/// recomputes the live tables as `dev recompute live` does; the summaries
/// run again once the returned pause is released.
fn recompute_live(d: &test_daemon::TestDaemon) -> polylogue_store::fault::Pause {
    let pause = d.daemon.writer().pause_summary_for_test();
    let writer = d.daemon.writer();
    writer
        .again(polylogue_store::writer::Again::Group("live".into()))
        .unwrap();
    let mut seen = false;
    loop {
        match writer.recompute_step(1_000).unwrap() {
            Some(step) if step.group == "live" => seen = true,
            Some(_) if !seen => {}
            _ => break,
        }
    }
    pause
}

/// One `send` to `s1` named alone: its channel and why it was not sent.
fn send_to_s1(
    d: &test_daemon::TestDaemon,
    request: &str,
) -> (Option<Channel>, Option<NotSentReason>) {
    let answer = crate::test_answers::ok(
        send_text(
            d,
            &invocation(d),
            request,
            "claude-code:s1",
            "rebase",
            false,
        )
        .unwrap(),
    );
    let row = &answer.deliveries[0];
    (row.channel, row.reason.clone())
}

#[test]
fn scoped_send_expires_or_is_revoked_while_accepting_the_delivery() {
    use crate::test_daemon::Call;
    use std::sync::atomic::{AtomicBool, Ordering};

    let expired = std::sync::Arc::new(AtomicBool::new(false));
    let clock = {
        let expired = expired.clone();
        polylogue_model::WallClock::new(move || {
            if expired.load(Ordering::Acquire) {
                "2026-03-01T10:06:00Z"
            } else {
                "2026-03-01T10:05:00Z"
            }
            .parse()
            .unwrap()
        })
    };
    let d = test_daemon::start_with_clock("scoped hosted sends", clock);
    let fixture = hosted_codex(&d);
    let work = tempfile::tempdir().unwrap();
    let started = Call::new(
        "start",
        json!({"in": "codex", "cwd": work.path(), "text": "begin"}),
    )
    .by_operator()
    .wake(Wake::Operator)
    .answer(&d.daemon);
    assert_eq!(crate::test_answers::ok(started)["session"], "codex:t1");
    let rollouts = d.home.join(".codex/sessions/2026/03/01");
    std::fs::create_dir_all(&rollouts).unwrap();
    std::fs::write(
        rollouts.join("rollout-2026-03-01T10-04-59-t1.jsonl"),
        concat!(
            r#"{"timestamp":"2026-03-01T10:04:59Z","type":"session_meta","payload":{"id":"t1","cwd":"/home/op/project"}}"#,
            "\n",
            r#"{"timestamp":"2026-03-01T10:04:59Z","type":"response_item","payload":{"type":"message","role":"user","content":[{"type":"input_text","text":"begin"}]}}"#,
            "\n",
            r#"{"timestamp":"2026-03-01T10:04:59Z","type":"response_item","payload":{"type":"reasoning","id":"opaque","summary":[],"encrypted_content":"neutral-fixture"}}"#,
            "\n",
        ),
    )
    .unwrap();
    hook_events(
        &d.config,
        &[("codex", "t1", "UserPromptSubmit", "2026-03-01T10:04:59Z")],
    );
    d.wait_for(|_| {
        let id = SessionId::parse("codex:t1").unwrap();
        let reach = super::session_state(&d.daemon, &id, d.daemon.clock.now_ms()).unwrap();
        reach.settled && reach.state.active()
    });
    let recipient = polylogue_model::Reference::parse("session:codex:t1").unwrap();
    assert!(
        d.daemon
            .reads
            .reader()
            .unwrap()
            .reference_hash(&recipient)
            .unwrap_err()
            .to_string()
            .contains("thinking text was not recorded")
    );
    for (id, revoke, reason) in [
        ("scope-revoked", true, "cancel"),
        ("scope-expired", false, "hosted send deadline expired"),
    ] {
        let send = Call::new("rows", json!({
            "selection": "session:codex:t1",
            "steps": [{"verb": "send", "text": "continue", "hosted_before": "2026-03-01T10:06:00Z"}],
        }))
        .id(id)
        .by_operator();
        let stop = send.caller.stop.clone();
        let pause = polylogue_store::fault::pause("write.user_owned", format!("{id}-1"));
        std::thread::scope(|scope| {
            let send = send.clone();
            let daemon = &d.daemon;
            let request = scope.spawn(move || send.answer(daemon));
            pause.wait().unwrap();
            if revoke {
                stop.cancel();
            } else {
                expired.store(true, Ordering::Release);
            }
            pause.release();
            request.join().unwrap();
        });
        let mut retry = send;
        retry.caller.stop = Default::default();
        let (reply, _) = crate::test_answers::degraded(retry.answer(&d.daemon));
        let row =
            &reply["reply"]["steps"][0]["outcome"]["reply"]["reply"]["reached"][0]["deliveries"][0];
        assert_eq!(row["outcome"], "not_sent", "{row}");
        assert!(
            row["reason"]["message"].as_str().unwrap().contains(reason),
            "{row}"
        );
        assert_eq!(turns(fixture.path()).len(), 1);
    }
    expired.store(false, Ordering::Release);
    let send = Call::new("rows", json!({
        "selection": "session:codex:t1",
        "steps": [{"verb": "send", "text": "continue", "hosted_before": "2026-03-01T10:06:00Z"}],
    }))
    .id("scope-open")
    .by_operator();
    for _ in 0..2 {
        let reply = crate::test_answers::ok(send.clone().answer(&d.daemon));
        let row =
            &reply["reply"]["steps"][0]["outcome"]["reply"]["reply"]["reached"][0]["deliveries"][0];
        assert_eq!(row["outcome"], "delivered", "{row}");
    }
    assert_eq!(turns(fixture.path()).len(), 2);
}

/// A send during a recompute of the live tables to a session running by
/// its hook events, idle in its transcript past the live window, resumes
/// nothing: its emptied facts say neither that it stopped nor that it has a
/// hook, so the message is held and `resume` is refused. Its next hook takes
/// the message (session-control.md, send and resume).
#[test]
fn a_send_during_a_live_recompute_resumes_no_running_session() {
    use polylogue_model::live::LiveState;
    let d = test_daemon::start_with_clock("running by hooks", at("2026-03-01T10:20:00Z"));
    let now = d.daemon.clock.now_ms();
    let state = || {
        d.daemon
            .reads
            .reader()
            .unwrap()
            .live_state("claude-code:s1", now)
            .unwrap()
    };
    let scoped = |selection: &str| {
        let answer = crate::test_daemon::Call::new(
            "rows",
            json!({
                "selection": selection,
                "steps": [{"verb": "send", "text": "rebase", "hosted_before": "2026-03-01T10:30:00Z"}],
            }),
        )
        .by_operator()
        .wake(Wake::Operator)
        .answer(&d.daemon);
        let (reply, _) = crate::test_answers::degraded(answer);
        reply["reply"]["steps"][0]["outcome"]["reply"]["reply"]["reached"][0]["deliveries"][0]["reason"]["kind"].clone()
    };
    assert_eq!(scoped("session:claude-code:s1"), "session_not_live");
    hook_events(
        &d.config,
        &[(
            "claude-code",
            "s1",
            "UserPromptSubmit",
            "2026-03-01T10:15:00Z",
        )],
    );
    d.wait_for(|_| state().is_some_and(|s| s.view.state == LiveState::Working));
    assert_eq!(scoped("session:claude-code:s1"), "unsupported");
    assert!(!crate::mailbox::raised(d.daemon.acts.mail(), &s1()));
    let pause = recompute_live(&d);
    assert_eq!(state().unwrap().view.state, LiveState::Ended);
    assert_eq!(scoped("session:claude-code:s1"), "session_unsettled");
    assert_eq!(send_to_s1(&d, "send-during-recompute"), (None, None));
    let refused = super::refuse_running_resume(&d.daemon, &s1()).unwrap_err();
    assert!(
        refused.error.message.starts_with("session_unsettled: "),
        "{}",
        refused.error.message
    );
    pause.release();
    d.wait_for(|status| status["pending_writes"]["delivery_outcomes"] == 0);
    let reader = d.daemon.reads.reader().unwrap();
    let (row, _) = reader.delivery("send-during-recompute-0").unwrap().unwrap();
    assert!(
        row.events.iter().all(|event| event == "routed"),
        "{:?}",
        row.events
    );
    drop(reader);
    until(&d, || state().unwrap().view.state == LiveState::Working);
    super::finish_ended(&d.daemon, now, false);
    assert_eq!(claim_ids(&d), ["send-during-recompute-0"]);
}

/// A session of a harness that records no live events is stopped by its
/// transcript's growth once its summary is computed: a send resumes it once
/// the growth is older than the live window. While its summary waits to be
/// computed again (here after its transcript grew, still past the window),
/// a message to it is held, and then takes the same route as the first
/// (session-control.md, send). One to several sessions resumes none.
#[test]
fn a_session_without_live_events_is_resumed_only_on_settled_state() {
    use polylogue_model::live::LiveState;
    let d = test_daemon::start_with_clock("no hooks", at("2026-03-01T10:20:00Z"));
    let now = d.daemon.clock.now_ms();
    let settled = d
        .daemon
        .reads
        .reader()
        .unwrap()
        .live_state("claude-code:s1", now)
        .unwrap()
        .unwrap();
    assert_eq!(
        (
            settled.view.state,
            settled.facts_recorded,
            settled.summary_pending
        ),
        (LiveState::Ended, false, false)
    );
    // Resumed: the recorded session names no directory to resume in.
    assert_eq!(
        send_to_s1(&d, "send-settled"),
        (Some(Channel::Resume), Some(NotSentReason::DirectoryUnknown))
    );
    let pause = d.daemon.writer().pause_summary_for_test();
    std::fs::OpenOptions::new()
        .append(true)
        .open(d.home.join(".claude/projects/-p/s1.jsonl"))
        .and_then(|mut file| {
            use std::io::Write as _;
            file.write_all(polylogue_testkit::claude_assistant("a1", "s1", "noted").as_bytes())
        })
        .unwrap();
    until(&d, || {
        d.daemon
            .reads
            .reader()
            .unwrap()
            .live_state("claude-code:s1", now)
            .unwrap()
            .is_some_and(|s| s.summary_pending)
    });
    assert_eq!(send_to_s1(&d, "send-pending"), (None, None));
    send_text(
        &d,
        &invocation(&d),
        "send-live",
        "claude-code:s1",
        "only if it runs",
        true,
    )
    .unwrap();
    super::finish_ended(&d.daemon, now, false);
    assert_eq!(outcomes(&d, "send-pending-0"), ["routed"]);
    pause.release();
    until(&d, || {
        super::finish_ended(&d.daemon, now, false);
        ["send-pending-0", "send-live-0"]
            .iter()
            .all(|id| outcomes(&d, id).iter().any(|event| event == "not_sent"))
    });
    let reason = |id: &str| {
        let archive = d.daemon.writer();
        let record = archive.archive().delivery(id).unwrap().unwrap();
        record.deciding_event().unwrap().facts.reason.clone()
    };
    assert_eq!(
        reason("send-pending-0"),
        Some(NotSentReason::DirectoryUnknown)
    );
    assert_eq!(
        reason("send-live-0"),
        Some(NotSentReason::SessionNotLive {
            state: LiveState::Ended
        })
    );
}

/// `s1` while its summary waits to be computed, so that whether it runs is
/// not settled; released, it is a session that ended long ago.
fn unsettled(name: &str) -> (test_daemon::TestDaemon, polylogue_store::fault::Pause, i64) {
    let d = test_daemon::start_with_clock(name, at("2026-03-01T10:20:00Z"));
    let now = d.daemon.clock.now_ms();
    let pause = d.daemon.writer().pause_summary_for_test();
    std::fs::OpenOptions::new()
        .append(true)
        .open(d.home.join(".claude/projects/-p/s1.jsonl"))
        .and_then(|mut file| {
            use std::io::Write as _;
            file.write_all(polylogue_testkit::claude_assistant("a1", "s1", "noted").as_bytes())
        })
        .unwrap();
    until(&d, || pending_summary(&d, now));
    (d, pause, now)
}

fn pending_summary(d: &test_daemon::TestDaemon, now: i64) -> bool {
    let reader = d.daemon.reads.reader().unwrap();
    reader
        .live_state("claude-code:s1", now)
        .unwrap()
        .is_some_and(|s| s.summary_pending)
}

fn settle(d: &test_daemon::TestDaemon, pause: polylogue_store::fault::Pause, now: i64) {
    pause.release();
    until(d, || {
        !pending_summary(d, now) && super::session_state(&d.daemon, &s1(), now).unwrap().settled
    });
}

fn not_sent_reason(d: &test_daemon::TestDaemon, id: &str) -> Option<NotSentReason> {
    let writer = d.daemon.writer();
    let record = writer.archive().delivery(id).unwrap().unwrap();
    record.deciding_event()?.facts.reason.clone()
}

/// The state can settle between the look at a held message and the look at
/// its session: the message then waits for the next pass and is not closed
/// with the session.
#[test]
fn a_message_still_held_is_not_closed_with_its_session() {
    use polylogue_store::fault::{self, Action};
    let (d, pause, now) = unsettled("held and stopped");
    assert_eq!(send_to_s1(&d, "held"), (None, None));
    // Every pass until the point is cleared leaves the message held.
    fault::arm("held.route", "", Action::Fail, 0, u32::MAX);
    settle(&d, pause, now);
    super::finish_ended(&d.daemon, now, false);
    assert_eq!(outcomes(&d, "held-0"), ["routed"]);
    assert!(crate::mailbox::raised(d.daemon.acts.mail(), &s1()));
    fault::clear();
    until(&d, || {
        super::finish_ended(&d.daemon, now, false);
        not_sent_reason(&d, "held-0").is_some()
    });
    // It took the route of a send to an ended session.
    assert_eq!(
        not_sent_reason(&d, "held-0"),
        Some(NotSentReason::DirectoryUnknown)
    );
}

/// A sender that may wake the session but not resume it reaches it through
/// its inbox, and one that may do neither only through a hook, which this
/// session does not have.
#[test]
fn a_held_message_goes_as_far_as_its_sender_may() {
    let (d, pause, now) = unsettled("held for an inbox");
    let refused = invocation(&d).with_wake(Wake::Refused("remote caller".into()));
    let operator = invocation(&d);
    for (request, by, live) in [("live", &operator, true), ("remote", &refused, false)] {
        let row = sent_row(send_text(&d, by, request, "claude-code:s1", request, live));
        assert_eq!(row["outcome"], "prepared", "{row}");
    }
    let (_dir, received) = inbox_fixture(&d);
    super::finish_ended(&d.daemon, now, false);
    let line = received
        .recv_timeout(std::time::Duration::from_secs(10))
        .unwrap();
    assert!(line.contains("live-0"), "{line}");
    assert_eq!(outcome(&d, "live-0"), "unknown");
    until(&d, || not_sent_reason(&d, "remote-0").is_some());
    assert!(matches!(
        not_sent_reason(&d, "remote-0"),
        Some(NotSentReason::Unsupported { .. })
    ));
    assert!(received.try_recv().is_err());
    settle(&d, pause, now);
}

/// A repeat of the request says that the message waits, also once it has its
/// route to the session's hook.
#[test]
fn a_repeated_send_says_that_its_message_waits() {
    let (d, pause, now) = unsettled("held and repeated");
    let refused = invocation(&d).with_wake(Wake::Refused("remote caller".into()));
    let send = || {
        sent_row(send_text(
            &d,
            &refused,
            "again",
            "claude-code:s1",
            "hello",
            false,
        ))
    };
    assert_eq!(send()["outcome"], "prepared");
    assert_eq!(send()["outcome"], "prepared");
    consume(
        &d.daemon,
        &invocation(&d),
        "route",
        &s1(),
        Mailbox::Route {
            id: "again-0".into(),
            channel: Channel::Hook,
        },
    )
    .unwrap();
    let row = send();
    assert_eq!(
        (&row["outcome"], &row["channel"]),
        (&json!("prepared"), &json!("hook")),
        "{row}"
    );
    settle(&d, pause, now);
}

/// The hook takes a held message while its route is decided: the route then
/// changes nothing, and the message goes nowhere else.
#[test]
fn a_hook_that_takes_a_held_message_first_keeps_it() {
    use polylogue_store::fault::{self, Action};
    let (d, pause, now) = unsettled("held and taken");
    assert_eq!(send_to_s1(&d, "taken"), (None, None));
    let (_dir, received) = inbox_fixture(&d);
    fault::arm("held.route", "taken-0", Action::Hold, 0, u32::MAX);
    std::thread::scope(|scope| {
        let pass = scope.spawn(|| super::finish_ended(&d.daemon, now, false));
        fault::wait_held();
        assert_eq!(claim_ids(&d), ["taken-0"]);
        fault::release();
        pass.join().unwrap();
    });
    let events = outcomes(&d, "taken-0");
    assert!(
        events.iter().filter(|event| *event == "routed").count() == 1,
        "{events:?}"
    );
    assert!(received.try_recv().is_err(), "it reached the inbox too");
    settle(&d, pause, now);
}

/// A message is held for an hour. Later it would reach a session its sender
/// did not have in mind.
#[test]
fn a_message_is_not_held_for_longer_than_an_hour() {
    let (d, pause, now) = unsettled("held too long");
    assert_eq!(send_to_s1(&d, "old"), (None, None));
    super::finish_ended(&d.daemon, now + super::send::HOLD_MS - 1, false);
    assert_eq!(outcomes(&d, "old-0"), ["routed"]);
    super::finish_ended(&d.daemon, now + super::send::HOLD_MS, false);
    assert_eq!(
        not_sent_reason(&d, "old-0"),
        Some(NotSentReason::SessionUnsettled)
    );
    let row = send_as(&d, "old", "claude-code:s1", "rebase").unwrap();
    let note = row["deliveries"][0]["note"].as_str().unwrap().to_owned();
    assert!(note.starts_with("held for an hour"), "{note}");
    settle(&d, pause, now);
}

/// A role's instance running by its hook events stays its running instance
/// while a recompute of the live tables has emptied its live facts and its
/// summary waits to be computed again: a role address reaches it rather
/// than starting a second instance (session-control.md, roles).
#[test]
fn a_live_recompute_starts_no_second_instance_of_a_running_role() {
    use polylogue_model::annotation::{AnnotationKind, NewAnnotation};
    use polylogue_model::live::LiveState;
    let d = test_daemon::start_with_clock("role running by hooks", at("2026-03-01T10:30:00Z"));
    let now = d.daemon.config.requests.now().unix_ms();
    // The instance's transcript last grew at 10:00, past the live window; a
    // hook event at 10:25 says it runs.
    let rollouts = d.home.join(".codex/sessions/2026/03/01");
    std::fs::create_dir_all(&rollouts).unwrap();
    std::fs::write(
        rollouts.join("rollout-2026-03-01T10-00-00-t1.jsonl"),
        [
            json!({"timestamp": "2026-03-01T10:00:00Z", "type": "session_meta",
                "payload": {"id": "t1", "cwd": "/home/op/project"}}),
            json!({"timestamp": "2026-03-01T10:00:00Z", "type": "response_item",
                "payload": {"type": "message", "role": "user",
                    "content": [{"type": "input_text", "text": "review work"}]}}),
        ]
        .iter()
        .map(|line| format!("{line}\n"))
        .collect::<String>(),
    )
    .unwrap();
    hook_events(
        &d.config,
        &[("codex", "t1", "UserPromptSubmit", "2026-03-01T10:25:00Z")],
    );
    let state = || {
        d.daemon
            .reads
            .reader()
            .unwrap()
            .live_state("codex:t1", now)
            .unwrap()
    };
    d.wait_for(|_| state().is_some_and(|s| s.view.state == LiveState::Working));
    author(
        &d.daemon,
        &invocation(&d),
        new_request_id(),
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
    // The fixture app-server's first thread is `t1`.
    let _fixture: CodexFixture = hosted_codex(&d);
    let work = tempfile::tempdir().unwrap();
    crate::test_answers::ok(
        crate::test_daemon::Call::new(
            "start",
            serde_json::json!({"role": Some("reviewer"), "cwd": work.path(), "text": "warm up"}),
        )
        .authorship(invocation(&d).authorship)
        .wake(polylogue_reading::operation::Wake::Operator)
        .answer(&d.daemon),
    );
    let t1 = SessionId::parse("codex:t1").unwrap();
    d.wait_for(|status| status["pending_writes"]["delivery_outcomes"] == 0);
    // Not hosted any more: only its live state says it runs.
    d.daemon.acts.release_host(&t1);
    assert_eq!(
        super::role_instance(&d.daemon, "reviewer", now).unwrap(),
        super::RoleInstance::Running(t1.clone())
    );

    let pause = recompute_live(&d);
    let wiped = state().unwrap();
    assert_eq!(
        (wiped.view.state, wiped.summary_pending),
        (LiveState::Ended, true),
        "the recompute leaves only the transcript's growth"
    );
    assert_eq!(
        super::role_instance(&d.daemon, "reviewer", now).unwrap(),
        super::RoleInstance::Running(t1)
    );
    pause.release();
}

/// While the index catches up with the archive, a session whose summary is
/// settled and that has no recorded live events may be a hook session whose
/// hook events are not read yet (its transcript stored and summarised
/// first), not a session of a harness without hooks: its live state is not
/// settled, so a send resumes nothing and `resume` refuses it
/// `session_unsettled` (session-control.md, send and resume). A session the
/// index does not know yet may be running: no delivery to it is closed, no
/// queued run of it resumes and no other instance starts in its place. Each
/// of these reads whether the index is behind from the index itself, so the
/// cached status snapshot, which still says caught up for a while after a
/// file is stored, decides none of them.
#[test]
fn acts_wait_while_the_index_is_behind_whatever_the_cached_status_says() {
    use polylogue_model::live::LiveState;
    use polylogue_store::fault::{self, Action};
    let d = test_daemon::start_with_clock("catching up", at("2026-03-01T10:20:00Z"));
    let now = d.daemon.clock.now_ms();
    d.wait_for(|_| !d.daemon.status_snapshot.catching_up());
    let reach = || super::session_state(&d.daemon, &s1(), now).unwrap();
    assert_eq!((reach().state, reach().settled), (LiveState::Ended, true));
    // The status snapshot is not read again (its worker halts at its next
    // pass), and a new session's transcript is stored but its parse held.
    fault::arm("status_snapshot.refresh", "", Action::Fail, 0, u32::MAX);
    fault::arm("parse", "s2.jsonl", Action::Hold, 0, u32::MAX);
    std::fs::write(
        d.home.join(".claude/projects/-p/s2.jsonl"),
        polylogue_testkit::claude_user("u2", "s2", "not parsed yet"),
    )
    .unwrap();
    fault::wait_held();
    assert!(!d.daemon.status_snapshot.catching_up());

    assert_eq!((reach().state, reach().settled), (LiveState::Ended, false));
    // A standalone Codex process is reachable before its first indexed row.
    let target = SessionId::parse("codex:standalone").unwrap();
    let id = crate::live_events::live_identity(std::process::id()).unwrap();
    let spool = &d.daemon.acts.spool;
    std::fs::create_dir_all(spool).unwrap();
    let event = json!({"provider":"codex","event":"PreToolUse","session_id":"standalone",
        "payload":{"session_id":"standalone"},"harness_pid":id.pid,"harness_start":id.start});
    std::fs::write(
        spool.join(format!("{}-{}-{}.ndjson", id.boot, id.pid, id.start)),
        format!("{event}\n"),
    )
    .unwrap();
    assert_eq!(queued(&d.daemon, &target, None, 0), QueuedRun::Hook);
    assert!(
        super::refuse_running_resume(&d.daemon, &target)
            .unwrap_err()
            .error
            .message
            .starts_with("session_running:")
    );
    let sent = send_as(&d, "standalone", "codex:standalone", "hello").unwrap();
    assert_eq!(sent["deliveries"][0]["channel"], "hook", "{sent}");
    assert_eq!(claim_session(&d, &target), ["standalone-0"]);
    assert!(claim_session(&d, &target).is_empty());

    let s2 = SessionId::parse("claude-code:s2").unwrap();
    assert_eq!(
        super::session_state(&d.daemon, &s2, now)
            .unwrap()
            .found
            .running,
        Running::Unsettled
    );
    // The archive does not hold it yet, which is not to say it is missing.
    let missing = send_as(&d, "to-s2", "claude-code:s2", "hello").unwrap();
    let report = &missing["deliveries"][0];
    assert_eq!(report["outcome"], "prepared", "{report}");
    assert!(
        report["note"].as_str().unwrap().starts_with("held "),
        "{report}"
    );
    assert_eq!(queued(&d.daemon, &s2, None, 0), QueuedRun::Wait);
    let refused = super::refuse_running_resume(&d.daemon, &s2).unwrap_err();
    assert!(
        refused.error.message.starts_with("session_unsettled: "),
        "{}",
        refused.error.message
    );
    deliver(
        &d,
        "message-to-s2",
        Delivery {
            sender: DeliverySender::Send,
            ..delivery_to(&s2, DeliveryEvent::Message, "pending")
        },
    );
    crate::mailbox::raise(d.daemon.acts.mail(), &s2).unwrap();
    super::finish_ended(&d.daemon, now, false);
    let reader = d.daemon.reads.reader().unwrap();
    let (row, _) = reader.delivery("message-to-s2").unwrap().unwrap();
    assert_eq!(row.events, Vec::<String>::new());
    drop(reader);
    assert!(crate::mailbox::raised(d.daemon.acts.mail(), &s2));
    fault::release();
}

/// The user turn Claude Code's inbox makes of a message written to it, as
/// its transcript records it.
fn inbox_turn(written: &str) -> String {
    let line: Value = serde_json::from_str(written.trim()).unwrap();
    let text = line["message"]["content"].as_str().unwrap();
    let turn = json!({"type": "user", "sessionId":"s1","isMeta": true,
        "origin": {"kind": "peer", "from": "unknown", "verifiedPeerPid": 4242},
        "message": {"role": "user",
            "content": format!("Another Claude session sent a message:\n{text}\n\nThis came from another Claude session.")}});
    format!("{turn}\n")
}

/// A registry record of this test process running `claude-code:s1` in
/// `/home/op/fresh`, idle, with its messaging socket listening; returns
/// the received lines.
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
            stream
                .unwrap()
                .read_to_string(&mut text)
                .expect("fixture request");
            if lines.send(text).is_err() {
                return;
            }
        }
    });
    std::fs::write(
        registry.join(format!("{}.json", me.pid)),
        json!({"pid": me.pid, "sessionId": "s1", "procStart": me.start.to_string(),
            "updatedAt": jiff::Timestamp::now().as_millisecond(), "status": "idle",
            "messagingSocketPath": socket, "cwd": "/home/op/fresh"})
        .to_string(),
    )
    .unwrap();
    d.daemon.acts.set_inbox(registry, vec![sockets]);
    // Sends here report the outcome at the write; the wait for the session's
    // transcript has its own test.
    d.daemon.acts.set_inbox_seen_wait(std::time::Duration::ZERO);
    (dir, received)
}

/// A send to an idle session's inbox waits a moment for the session's
/// transcript to show the message: shown within the wait, the reply and
/// the record say `in_conversation` and the command line exits 0; not
/// shown by then, the reply stays `unknown` (exit 5) and says how long it
/// waited (session-control.md, send).
#[test]
fn an_inbox_send_reports_what_the_session_showed_within_the_wait() {
    let d = test_daemon::start_with_clock("inbox seen", at("2026-03-01T10:05:00Z"));
    let (fixture, received) = inbox_fixture(&d);
    let transcript = fixture.path().join("projects/-home-op-fresh/s1.jsonl");
    std::fs::create_dir_all(transcript.parent().unwrap()).unwrap();
    d.daemon
        .acts
        .set_inbox_seen_wait(crate::live_acts::INBOX_SEEN_WAIT);
    // The session shows the message a moment after the write, as an idle
    // session does.
    let shown = std::thread::spawn({
        let transcript = transcript.clone();
        move || {
            let written = received
                .recv_timeout(std::time::Duration::from_secs(5))
                .unwrap();
            std::thread::sleep(std::time::Duration::from_millis(300));
            std::fs::write(&transcript, inbox_turn(&written)).unwrap();
            received
        }
    });
    let answer = send_text(
        &d,
        &invocation(&d),
        "seen",
        "claude-code:s1",
        "pick up the release notes",
        false,
    )
    .unwrap();
    let row = crate::test_answers::json(answer)["deliveries"][0].clone();
    assert_eq!(row["channel"], "inbox", "{row}");
    assert_eq!(row["outcome"], "in_conversation", "{row}");
    assert_eq!(outcome(&d, "seen-0"), "in_conversation");
    assert_eq!(
        outcomes(&d, "seen-0")
            .iter()
            .filter(|e| *e == "in_conversation")
            .count(),
        1
    );
    // The daemon's settle pass afterwards finds nothing left to record: the
    // acts worker committed the observation before the reply.
    super::finish_ended(&d.daemon, d.daemon.clock.now_ms(), false);
    d.wait_for(|status| status["pending_writes"]["delivery_outcomes"] == 0);
    assert_eq!(outcome(&d, "seen-0"), "in_conversation");
    assert_eq!(
        outcomes(&d, "seen-0")
            .iter()
            .filter(|e| *e == "in_conversation")
            .count(),
        1
    );
    let received = shown.join().unwrap();

    d.daemon
        .acts
        .set_inbox_seen_wait(std::time::Duration::from_millis(200));
    let started = std::time::Instant::now();
    let row = sent_row(send_text(
        &d,
        &invocation(&d),
        "unseen",
        "claude-code:s1",
        "and the changelog",
        false,
    ));
    received
        .recv_timeout(std::time::Duration::from_secs(5))
        .unwrap();
    assert!(started.elapsed() >= std::time::Duration::from_millis(200));
    assert_eq!(row["outcome"], "unknown", "{row}");
    assert!(
        row["note"]
            .as_str()
            .unwrap()
            .ends_with("; not shown within 0.2 s of the write"),
        "{row}"
    );
    assert_eq!(outcome(&d, "unseen-0"), "unknown");
    assert!(watching(&d, "unseen-0"));
}

/// A message to an idle session without a hook goes to its inbox when the
/// transport established that the caller may wake a session (the operator
/// at a local terminal, an identified local agent session): `unknown`,
/// since the socket acknowledges nothing. A caller that may not is refused
/// with the reason, and nothing is written.
#[test]
fn only_callers_allowed_to_wake_reach_a_session_through_its_inbox() {
    use polylogue_reading::operation::Wake;
    let d = test_daemon::start_with_clock("inbox", at("2026-03-01T10:05:00Z"));
    let (_fixture, received) = inbox_fixture(&d);
    let send = |wake: Wake| {
        sent_row(send_text(
            &d,
            &invocation(&d).with_wake(wake),
            &new_request_id(),
            "claude-code:s1",
            "pick up the release notes",
            false,
        ))
    };
    let operator = send(Wake::Operator);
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
    let agent = send(Wake::Agent("codex:peer".into()));
    assert_eq!(agent["outcome"], "unknown", "{agent}");
    received
        .recv_timeout(std::time::Duration::from_secs(5))
        .unwrap();
    let refused = send(Wake::Refused("a request by web may not".into()));
    assert_eq!(refused["outcome"], "not_sent", "{refused}");
    assert_eq!(refused["channel"], Value::Null, "{refused}");
    assert_eq!(refused["reason"]["kind"], "unsupported");
    assert!(
        refused["reason"]["message"]
            .as_str()
            .unwrap()
            .ends_with(": a request by web may not"),
        "{refused}"
    );
    assert!(
        received
            .recv_timeout(std::time::Duration::from_millis(200))
            .is_err(),
        "a refused caller wrote nothing"
    );
}

/// A caller that may not wake a session resumes no ended session, starts
/// no hosted session, starts no role instance and continues no session in
/// another harness; each is refused with the reason before anything runs.
#[test]
fn a_caller_that_may_not_wake_starts_and_resumes_nothing() {
    use polylogue_model::annotation::{AnnotationKind, NewAnnotation};
    use polylogue_reading::operation::Wake;
    let d = test_daemon::start_with_clock("no wake", at("2026-03-01T10:20:00Z"));
    let fixture = hosted_codex(&d);
    let work = tempfile::tempdir().unwrap();
    let refused = invocation(&d).with_wake(Wake::Refused("the caller is a script".into()));
    // `s1` ended long ago: a send would resume it headlessly.
    let resumed = sent_row(send_text(
        &d,
        &refused,
        &new_request_id(),
        "claude-code:s1",
        "rebase",
        false,
    ));
    assert_eq!(resumed["channel"], Value::Null, "{resumed}");
    assert_eq!(resumed["outcome"], "not_sent", "{resumed}");
    assert_eq!(resumed["reason"]["kind"], "unsupported", "{resumed}");
    let unsupported = |answer: Result<Value, Failure>| {
        let answer = answer
            .unwrap_or_else(|failure| serde_json::to_value(failure.answer::<Value>()).unwrap());
        let message = answer["error"]["message"]
            .as_str()
            .unwrap_or_default()
            .to_owned();
        assert!(
            message.starts_with("unsupported: ") && message.ends_with("the caller is a script"),
            "{answer}"
        );
    };
    unsupported(
        super::start(
            &d.daemon,
            &refused,
            &new_request_id(),
            Some("codex"),
            None,
            work.path(),
            "look at the store",
        )
        .map(|answer| serde_json::to_value(answer).unwrap()),
    );
    author(
        &d.daemon,
        &invocation(&d),
        new_request_id(),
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
    unsupported(
        send_text(
            &d,
            &refused,
            &new_request_id(),
            "@[role:reviewer]",
            "review my diff",
            false,
        )
        .map(|answer| serde_json::to_value(answer).unwrap()),
    );
    let request_id = new_request_id();
    let source = s1();
    unsupported(
        super::resume_in(
            &d.daemon,
            &refused,
            &Continuation {
                request_id: &request_id,
                source: &source,
                harness: "codex",
                cwd: Some(work.path()),
                at: None,
                stop_source: false,
            },
        )
        .map(|answer| serde_json::to_value(answer).unwrap()),
    );
    assert!(turns(fixture.path()).is_empty(), "no session was started");
}

/// The inbox is chosen on the harness's own live record, never the
/// archive's lagging state: a session the archive reads as ended whose live
/// record is found takes its inbox and is not resumed. Claude Code's inbox
/// also reaches a running turn, so a record saying the session is in a turn
/// (a word that can stay stale across turns) whose process has run
/// Polylogue's hook still takes the inbox, not the hook.
#[test]
fn the_harnesss_live_record_chooses_the_inbox() {
    let d = test_daemon::start_with_clock("live word", at("2026-03-01T10:20:00Z"));
    let now = d.daemon.clock.now_ms();
    let reach = super::session_state(&d.daemon, &s1(), now).unwrap();
    assert!(!reach.state.may_be_running(), "{:?}", reach.state);
    let (fixture, received) = inbox_fixture(&d);
    let send = |request: &str| {
        sent_row(send_text(
            &d,
            &invocation(&d),
            request,
            "claude-code:s1",
            "pick up the release notes",
            false,
        ))
    };
    let idle = send("to-idle");
    assert_eq!(
        (idle["channel"].clone(), idle["outcome"].clone()),
        (json!("inbox"), json!("unknown")),
        "{idle}"
    );
    received
        .recv_timeout(std::time::Duration::from_secs(5))
        .unwrap();
    let me = crate::live_events::live_identity(std::process::id()).unwrap();
    let record = fixture.path().join(format!("sessions/{}.json", me.pid));
    let mut busy: Value = serde_json::from_slice(&std::fs::read(&record).unwrap()).unwrap();
    busy["status"] = json!("busy");
    std::fs::write(&record, busy.to_string()).unwrap();
    std::fs::create_dir_all(&d.daemon.acts.spool).unwrap();
    std::fs::write(
        d.daemon
            .acts
            .spool
            .join(format!("{}-{}-{}.ndjson", me.boot, me.pid, me.start)),
        "{}\n",
    )
    .unwrap();
    let in_turn = send("to-busy");
    assert_eq!(
        (in_turn["channel"].clone(), in_turn["outcome"].clone()),
        (json!("inbox"), json!("unknown")),
        "{in_turn}"
    );
    received
        .recv_timeout(std::time::Duration::from_secs(5))
        .unwrap();
}

/// A message the inbox of a session without a hook took is recorded
/// `in_conversation` by the daemon once the session's transcript shows the
/// user turn the harness made of it. The watch ends then, and
/// a record of a session that no longer runs goes at the next sweep, so
/// none outlives its session (agent-context.md, delivery outcomes). A
/// session that has not written its transcript yet is watched where the
/// harness will write it.
#[test]
fn the_daemon_settles_what_an_inbox_took() {
    let d = test_daemon::start_with_clock("settle", at("2026-03-01T10:20:00Z"));
    let now = d.daemon.clock.now_ms();
    d.wait_for(|_| !d.daemon.status_snapshot.catching_up());
    let (fixture, received) = inbox_fixture(&d);
    let transcript = fixture.path().join("projects/-home-op-fresh/s1.jsonl");
    let send = |request: &str| {
        let row = sent_row(send_text(
            &d,
            &invocation(&d),
            request,
            "claude-code:s1",
            "pick up the release notes",
            false,
        ));
        let written = received
            .recv_timeout(std::time::Duration::from_secs(5))
            .unwrap();
        (row["delivery"].as_str().unwrap().to_owned(), written)
    };
    let (shown, written) = send("shown");
    assert!(watching(&d, &shown));
    assert!(!transcript.exists());
    super::finish_ended(&d.daemon, now, false);
    assert!(watching(&d, &shown));
    std::fs::create_dir_all(transcript.parent().unwrap()).unwrap();
    std::fs::write(&transcript, inbox_turn(&written)).unwrap();
    super::finish_ended(&d.daemon, now, false);
    assert_eq!(outcome(&d, &shown), "in_conversation");
    assert!(!watching(&d, &shown));
    let (held, _) = send("held");
    assert!(watching(&d, &held));
    for entry in std::fs::read_dir(fixture.path().join("sessions")).unwrap() {
        std::fs::remove_file(entry.unwrap().path()).unwrap();
    }
    super::finish_ended(&d.daemon, now, false);
    assert!(!watching(&d, &held));
    assert_eq!(outcome(&d, &held), "unknown");
}

fn watching(d: &test_daemon::TestDaemon, id: &str) -> bool {
    d.daemon
        .writer()
        .archive()
        .transcript_watches()
        .unwrap()
        .iter()
        .any(|w| w.delivery == id)
}

#[test]
fn the_observer_survives_restart_and_late_native_placement() {
    let mut d = test_daemon::start_with_clock("late evidence", at("2026-03-01T10:05:00Z"));
    let (fixture, received) = inbox_fixture(&d);
    let (id, written) = send_to_inbox(&d, &received);
    d.restart();
    assert!(watching(&d, &id));
    let other = fixture.path().join("projects/elsewhere/s1.jsonl");
    std::fs::create_dir_all(other.parent().unwrap()).unwrap();
    std::fs::write(&other, inbox_turn(&written).replace("\"s1\"", "\"s2\"")).unwrap();
    finish_ended(&d.daemon, d.daemon.clock.now_ms(), false);
    assert_eq!(outcome(&d, &id), "unknown");
    let actual = fixture
        .path()
        .join("projects/-home-op-fresh-suffix/s1.jsonl");
    std::fs::create_dir_all(actual.parent().unwrap()).unwrap();
    std::fs::write(&actual, inbox_turn(&written)).unwrap();
    finish_ended(&d.daemon, d.daemon.clock.now_ms(), false);
    assert_eq!(outcome(&d, &id), "in_conversation");
    assert!(!watching(&d, &id));
}

/// A session its harness's own live record names runs, whatever its
/// settled live state says: a message queued behind a resumed run is not
/// resumed on top of it (its hook takes it when its process has run
/// Polylogue's hook, and otherwise it waits), and a role whose instance
/// has a live record gets no second instance (session-control.md, send
/// and roles).
#[test]
fn a_live_record_keeps_a_session_from_being_resumed_or_replaced() {
    let d = test_daemon::start_with_clock("live record", at("2026-03-01T10:20:00Z"));
    let now = d.daemon.clock.now_ms();
    d.wait_for(|_| !d.daemon.status_snapshot.catching_up());
    let state = || {
        d.daemon
            .reads
            .reader()
            .unwrap()
            .live_state("claude-code:s1", now)
            .unwrap()
    };
    // `s1` ended long ago by settled live state.
    assert_eq!(
        queued(&d.daemon, &s1(), state().as_ref(), now),
        QueuedRun::Resume
    );
    let first_turn = new_request_id();
    deliver(
        &d,
        &first_turn,
        Delivery {
            refs: vec!["role:reviewer".into()],
            ..delivery_to("claude-code:s1", DeliveryEvent::FirstTurn, "Review diffs.")
        },
    );
    record_outcome(
        &d.daemon,
        &invocation(&d),
        &first_turn,
        DeliveryFacts::new(
            DeliveryOutcome::Delivered,
            Some(Channel::Protocol),
            "started",
        ),
    )
    .unwrap();
    assert_eq!(
        super::role_instance(&d.daemon, "reviewer", now).unwrap(),
        super::RoleInstance::None
    );

    // The operator resumes `s1` by hand: its harness records it running.
    let (_fixture, _received) = inbox_fixture(&d);
    assert_eq!(
        super::role_instance(&d.daemon, "reviewer", now).unwrap(),
        super::RoleInstance::Running(s1())
    );
    assert_eq!(
        queued(&d.daemon, &s1(), state().as_ref(), now),
        QueuedRun::Wait
    );
    let me = crate::live_events::live_identity(std::process::id()).unwrap();
    std::fs::create_dir_all(&d.daemon.acts.spool).unwrap();
    std::fs::write(
        d.daemon
            .acts
            .spool
            .join(format!("{}-{}-{}.ndjson", me.boot, me.pid, me.start)),
        "{}\n",
    )
    .unwrap();
    assert_eq!(
        queued(&d.daemon, &s1(), state().as_ref(), now),
        QueuedRun::Hook
    );
}

/// Sends to `s1` through the inbox `inbox_fixture` set up; returns the
/// delivery and the line written.
fn send_to_inbox(
    d: &test_daemon::TestDaemon,
    received: &std::sync::mpsc::Receiver<String>,
) -> (String, String) {
    let row = sent_row(send_text(
        d,
        &invocation(d),
        &new_request_id(),
        "claude-code:s1",
        "pick up the release notes",
        false,
    ));
    let written = received
        .recv_timeout(std::time::Duration::from_secs(5))
        .unwrap();
    (row["delivery"].as_str().unwrap().to_owned(), written)
}

#[test]
fn an_unreadable_transcript_remains_unknown_until_the_stopped_wait_ends() {
    let d = test_daemon::start_with_clock("undecidable", at("2026-03-01T10:20:00Z"));
    let now = d.daemon.clock.now_ms();
    d.wait_for(|_| !d.daemon.status_snapshot.catching_up());
    let (fixture, received) = inbox_fixture(&d);
    let (id, _) = send_to_inbox(&d, &received);
    std::fs::create_dir_all(fixture.path().join("projects/-home-op-fresh/s1.jsonl")).unwrap();
    for entry in std::fs::read_dir(fixture.path().join("sessions")).unwrap() {
        std::fs::remove_file(entry.unwrap().path()).unwrap();
    }
    let before = outcomes(&d, &id);
    finish_ended(&d.daemon, now, false);
    finish_ended(&d.daemon, now + CLOSE_HANDED_OVER_MS - 1, false);
    assert!(watching(&d, &id));
    assert_eq!(
        outcomes(&d, &id),
        before,
        "no repeated evidence while waiting"
    );
    finish_ended(&d.daemon, now + CLOSE_HANDED_OVER_MS, false);
    assert!(!watching(&d, &id));
    assert_eq!(outcome(&d, &id), "unknown");
}

/// The sweep that records pending messages of ended sessions `not_sent`
/// asks whether a session runs the way every act does: a message waiting
/// in the mailbox of a session whose harness's live record says it runs
/// survives a sweep while the archive still reads it ended (the session
/// resumed by hand before its start event is committed), and is recorded
/// `not_sent:session_ended` once the process is gone (session-control.md,
/// the mailbox).
#[test]
fn a_sweep_keeps_mail_of_a_session_its_live_record_says_runs() {
    use polylogue_model::live::LiveState;
    let d = test_daemon::start_with_clock("sweep", at("2026-03-01T10:20:00Z"));
    let now = d.daemon.clock.now_ms();
    hook_events(
        &d.config,
        &[("claude-code", "s1", "SessionEnd", "2026-03-01T10:04:00Z")],
    );
    let state = || {
        d.daemon
            .reads
            .reader()
            .unwrap()
            .live_state("claude-code:s1", now)
            .unwrap()
    };
    d.wait_for(|_| {
        !d.daemon.status_snapshot.catching_up()
            && state().is_some_and(|s| s.view.state == LiveState::Ended && s.stopped())
    });
    let (fixture, _received) = inbox_fixture(&d);
    prepared(&d, "queued-by-hand", "rebase");
    crate::mailbox::raise(d.daemon.acts.mail(), &s1()).unwrap();
    super::finish_ended(&d.daemon, now, false);
    d.wait_for(|status| status["pending_writes"]["delivery_outcomes"] == 0);
    assert_eq!(outcomes(&d, "queued-by-hand"), Vec::<String>::new());
    assert!(crate::mailbox::raised(d.daemon.acts.mail(), &s1()));
    for entry in std::fs::read_dir(fixture.path().join("sessions")).unwrap() {
        std::fs::remove_file(entry.unwrap().path()).unwrap();
    }
    super::finish_ended(&d.daemon, now, false);
    d.wait_for(|status| status["pending_writes"]["delivery_outcomes"] == 0);
    assert_eq!(outcomes(&d, "queued-by-hand"), ["not_sent"]);
}

#[test]
fn an_empty_mailbox_sweep_opens_no_archive_snapshot() {
    let d = test_daemon::start_with_clock("no mail", at("2026-03-01T10:20:00Z"));
    let read = polylogue_store::read::limit::ReadLimit::without_deadline(Default::default());
    read.scope(|| super::finish_ended(&d.daemon, d.daemon.clock.now_ms(), false));
    assert!(
        read.stage_timings().is_empty(),
        "{:?}",
        read.stage_timings()
    );
}

/// The sweep at start only raises flags: the index has not caught up at
/// start, so a message pending for a session the index reads as ended stays
/// pending with its flag raised, and the sweep after the catch-up records
/// it `not_sent` (session-control.md, the mailbox). The start sweep reads
/// neither live state nor the catch-up counts, whose cost is the archive's
/// size.
#[test]
fn the_start_sweep_raises_flags_and_closes_nothing() {
    use polylogue_model::live::LiveState;
    let mut d = test_daemon::start_with_clock("start sweep", at("2026-03-01T10:20:00Z"));
    let now = d.daemon.clock.now_ms();
    hook_events(
        &d.config,
        &[("claude-code", "s1", "SessionEnd", "2026-03-01T10:04:00Z")],
    );
    d.wait_for(|_| {
        !d.daemon.status_snapshot.catching_up()
            && d.daemon
                .reads
                .reader()
                .unwrap()
                .live_state("claude-code:s1", now)
                .unwrap()
                .is_some_and(|s| s.view.state == LiveState::Ended && s.stopped())
    });
    // The index has caught up and the session has ended, so the live worker's
    // own sweep would rightly close the message as soon as its flag is up.
    d.stop_live_events();
    prepared(&d, "left-at-stop", "rebase");
    crate::mailbox::lower(d.daemon.acts.mail(), &s1()).unwrap();
    super::finish_ended(&d.daemon, now, true);
    d.wait_for(|status| status["pending_writes"]["delivery_outcomes"] == 0);
    assert_eq!(outcomes(&d, "left-at-stop"), Vec::<String>::new());
    assert!(crate::mailbox::raised(d.daemon.acts.mail(), &s1()));
    super::finish_ended(&d.daemon, now, false);
    d.wait_for(|status| status["pending_writes"]["delivery_outcomes"] == 0);
    assert_eq!(outcomes(&d, "left-at-stop"), ["not_sent"]);
}

/// An act recorded before its facts were typed, where the converted record
/// names no channel or no reason, is repeated saying so; nothing is
/// guessed (agent-context.md, Deliveries).
#[test]
fn a_record_without_a_channel_or_a_reason_is_repeated_as_unrecorded() {
    let at = polylogue_model::Timestamp::from_unix_ms(1_790_000_000_000).unwrap();
    let record = |control: Option<Control>| DeliveryRecord {
        signal: None,
        id: "old-act".into(),
        prepared: Delivery {
            control,
            ..delivery_to("claude-code:s1", DeliveryEvent::Control, "")
        },
        at,
        events: vec![polylogue_model::authored::DeliveryEvent {
            request: "old-act-event-0".into(),
            at,
            facts: DeliveryFacts {
                outcome: DeliveryOutcome::NotSent,
                channel: None,
                reason: None,
                detail: Some("something no reason names".into()),
                chat: None,
            },
        }],
    };
    let answer = record(Some(Control::Answer {
        request: "request:claude-code:s1#5".into(),
        approve: true,
        text: None,
        standing: false,
        tool: None,
        input: Value::Null,
    }));
    let reply = serde_json::to_value(answer_reply(report(&answer, |_| false).unwrap())).unwrap();
    assert_eq!(
        reply["value"],
        json!({
            "act": "answer",
            "session": "claude-code:s1",
            "delivery": "old-act",
            "request": "request:claude-code:s1#5",
            "outcome": "not_sent",
            "note": "its channel is not recorded; why it was not sent is not recorded; its note says: something no reason names",
            "undo": "none: an answer cannot be taken back",
        })
    );
    let interrupt = record(Some(Control::Interrupt));
    let reply =
        serde_json::to_value(interrupt_reply(report(&interrupt, |_| false).unwrap())).unwrap();
    assert_eq!(reply["error"]["kind"], "refused");
    assert_eq!(
        reply["error"]["message"],
        "not_sent: why it was not sent is not recorded; its note says: something no reason names"
    );
    let row = report(&record(None), |_| false).unwrap();
    assert_eq!(
        (row.channel, row.outcome, row.reason, row.note.as_deref()),
        (
            None,
            ActOutcome::NotSent,
            None,
            Some("why it was not sent is not recorded; its note says: something no reason names")
        )
    );
}

/// A standalone Codex process polls its own queue. Loading a second copy
/// would lose the process environment and give the thread two owners.
#[test]
fn an_idle_standalone_codex_takes_its_queue_without_a_resume() {
    use crate::live_events::fake_codex::FakeCodex;
    use std::io::Write as _;
    let d = test_daemon::start_with_clock("standalone queue", at("2026-03-01T10:05:00Z"));
    let id = crate::live_events::live_identity(std::process::id()).unwrap();
    let spool = &d.daemon.acts.spool;
    std::fs::create_dir_all(spool).unwrap();
    let hooks = spool.join(format!("{}-{}-{}.ndjson", id.boot, id.pid, id.start));
    let event = |name: &str| {
        let row = json!({"provider":"codex","event":name,"session_id":"solo",
            "payload":{"session_id":"solo"},"harness_pid":id.pid,"harness_start":id.start});
        writeln!(
            std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&hooks)
                .unwrap(),
            "{row}"
        )
        .unwrap();
    };
    let path = d.home.join("rollout-test-solo.jsonl");
    std::fs::write(&path, "").unwrap();
    let socket = d.daemon.acts.codex();
    std::fs::create_dir_all(socket.parent().unwrap()).unwrap();
    let (tx, rx) = mpsc::channel();
    let _server: FakeCodex = FakeCodex::start(&socket, Vec::new(), move |request| {
        match request["method"].as_str().unwrap() {
            "thread/read" => {
                json!({"thread":{"id":"solo","path":path,"status":{"type":"notLoaded"}}})
            }
            "thread/resume" => panic!("must not load a standalone thread"),
            "thread/queue/add" => {
                let params = &request["params"];
                let client = &params["clientUserMessageId"];
                tx.send((params["threadId"].clone(), client.clone()))
                    .unwrap();
                let row = json!({"type":"event_msg","payload":{"type":"item_completed","thread_id":"solo",
                    "item":{"type":"UserMessage","client_id":client}}});
                writeln!(
                    std::fs::OpenOptions::new()
                        .append(true)
                        .open(&path)
                        .unwrap(),
                    "{row}"
                )
                .unwrap();
                json!({"queuedSubmission":{"id":"submission"}})
            }
            _ => json!({}),
        }
    });
    event("Stop");
    let refused = sent_row(send_text(
        &d,
        &invocation(&d).with_wake(Wake::Refused("remote caller".into())),
        "remote",
        "codex:solo",
        "hello",
        false,
    ));
    assert_eq!(refused["outcome"], "not_sent", "{refused}");
    for _ in 0..2 {
        let reply = send_as(&d, "wake", "codex:solo", "hello").unwrap();
        assert_eq!(
            reply["deliveries"][0]["outcome"], "in_conversation",
            "{reply}"
        );
    }
    assert_eq!(rx.try_recv().unwrap(), (json!("solo"), json!("wake-0")));
    event("UserPromptSubmit");
    let reply = send_as(&d, "busy", "codex:solo", "follow-up").unwrap();
    assert_eq!(reply["deliveries"][0]["channel"], "hook", "{reply}");
    assert!(rx.try_recv().is_err());
}

/// A message to a Codex thread goes into its queue on the shared app-server
/// under its delivery ID, on a connection subscribed to the thread first.
/// Queued is not delivered: the queue's answer is recorded `unknown`, and
/// it is `delivered` only when the app-server reports the user message item
/// with this delivery's client ID starting. Another notification naming the
/// delivery in its text proves nothing, a connection that closes while
/// waiting is `unknown`, a repeat reports what the first reply said, and a
/// refusal is `not_sent`.
#[test]
fn a_codex_queue_is_delivered_only_by_its_own_user_message() {
    use crate::live_events::fake_codex::{FakeCodex, Reply};
    let d = test_daemon::start_with_clock("codex queue", at("2026-03-01T10:05:00Z"));
    let methods = std::sync::Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
    let seen = std::sync::Arc::clone(&methods);
    let socket = d.daemon.acts.codex();
    std::fs::create_dir_all(socket.parent().unwrap()).unwrap();
    let _server: FakeCodex = FakeCodex::start(&socket, Vec::new(), move |request| {
        let method = request["method"].as_str().unwrap_or_default().to_owned();
        seen.lock().unwrap().push(method.clone());
        let text = request["params"]["input"][0]["text"]
            .as_str()
            .unwrap_or("")
            .to_owned();
        let client = request["params"]["clientUserMessageId"].clone();
        let queued = |then: Vec<Value>, close: bool| Reply {
            answer: Ok(json!({"queuedSubmission": {"id": "q1", "input": []}})),
            then,
            close,
        };
        match method.as_str() {
            "thread/loaded/list" => json!({"data":[],"nextCursor":null}).into(),
            "thread/read" => json!({"thread":{"id":"t9","status":{"type":"active"}}}).into(),
            "thread/resume" => json!({"thread":{"id":"t9"}}).into(),
            "thread/queue/add" if text.contains("refuse") => Reply {
                answer: Err(json!({"code": -32600, "message": "thread not loaded"})),
                then: Vec::new(),
                close: false,
            },
            "thread/queue/add" if text.contains("chatter") => queued(
                vec![
                    json!({"method": "item/agentMessage/delta", "params": {"threadId": "t9",
                    "delta": format!("looking at delivery:{}", client.as_str().unwrap())}}),
                ],
                false,
            ),
            "thread/queue/add" if text.contains("drop") => queued(Vec::new(), true),
            "thread/queue/add" => queued(
                vec![
                    json!({"method": "item/started", "params": {"threadId": "t9", "turnId": "u1",
                    "item": {"type": "userMessage", "id": "i1", "clientId": client,
                        "content": [{"type": "text", "text": text}]}}}),
                ],
                false,
            ),
            _ => json!({}).into(),
        }
    });
    let session = SessionId::parse("codex:t9").unwrap();
    let send = |text: &str| {
        let delivery = new_request_id();
        let pack = format!("delivery:{delivery}\n{text}");
        deliver(
            &d,
            &delivery,
            Delivery {
                channel: Some(Channel::Inbox),
                ..delivery_to(&session, DeliveryEvent::Message, &pack)
            },
        );
        codex_queue_send(&d.daemon, &invocation(&d), &session, &delivery, &pack).unwrap();
        let row = previous_send(&d.daemon, &delivery).unwrap();
        (row, outcomes(&d, &delivery))
    };
    let (started, events) = send("check the parser");
    assert_eq!(started.outcome, ActOutcome::Delivered);
    assert_eq!(started.channel, Some(Channel::Inbox));
    assert_eq!(events, ["unknown", "delivered"]);
    assert_eq!(
        methods.lock().unwrap()[..],
        [
            "initialize",
            "thread/read",
            "thread/resume",
            "thread/queue/add"
        ]
    );
    let (chatter, events) = send("chatter");
    assert_eq!(chatter.outcome, ActOutcome::Unknown);
    assert_eq!(events, ["unknown"]);
    let (dropped, events) = send("drop");
    assert_eq!(dropped.outcome, ActOutcome::Unknown);
    assert!(
        dropped.note.as_deref().unwrap().contains("closed"),
        "{dropped:?}"
    );
    assert_eq!(events, ["unknown", "unknown"]);
    let (refused, events) = send("refuse this");
    assert_eq!(refused.outcome, ActOutcome::NotSent);
    assert_eq!(events, ["unknown", "not_sent"]);
}

#[test]
fn report_cutoff_drains_accepted_outcomes_and_fences_old_callbacks() {
    use crate::live_acts::Report;
    let mut d = test_daemon::start_with_clock("report cutoff", at("2026-03-01T10:05:00Z"));
    prepared(&d, "first", "first");
    prepared(&d, "late", "late");
    crate::mailbox::raise(d.daemon.acts.mail(), &s1()).unwrap();
    let mut ids = claim_ids(&d);
    ids.sort();
    assert_eq!(ids, ["first", "late"]);
    let reports = d.daemon.acts.reports.clone();
    let sent = |delivery: &str| Report::Sent {
        delivery: delivery.into(),
        sent: Ok(()),
    };
    assert!(reports.send(sent("first")));
    d.daemon.acts.stop_reports();
    assert!(!reports.send(sent("late")));
    let invocation = invocation(&d);
    let late = outcome_request(
        &invocation,
        "late",
        DeliveryFacts::new(DeliveryOutcome::Delivered, Some(Channel::Hook), "late"),
    );
    assert!(
        d.daemon
            .acts
            .queue_delivery(d.daemon.writer().archive(), "late", late)
            .is_err()
    );
    d.restart();
    assert_eq!(outcomes(&d, "first"), ["unknown", "delivered"]);
    assert!(!reports.send(sent("late")));
    assert_eq!(outcomes(&d, "late"), ["unknown"]);
    assert!(d.daemon.acts.reports.send(sent("late")));
    d.restart();
    assert_eq!(outcomes(&d, "late"), ["unknown", "delivered"]);
}

#[test]
fn a_resume_child_survives_shutdown_without_keeping_its_run_or_starting_queued_work() {
    let mut d = test_daemon::start("surviving native child");
    let work = tempfile::tempdir().unwrap();
    let old = std::sync::Arc::downgrade(&d.daemon);
    queue_behind_a_run(&d, work.path());
    d.restart();
    std::fs::write(work.path().join("go"), "").unwrap();
    until(&d, || work.path().join("ended-a").exists());
    assert!(old.upgrade().is_none());
    assert!(!work.path().join("resumed-b").exists());
    assert_eq!(outcome(&d, "message-a"), "delivered");
    assert_eq!(
        outcomes(&d, "message-b")
            .iter()
            .filter(|v| *v == "routed")
            .count(),
        2
    );
    assert!(!outcomes(&d, "message-b").iter().any(|v| v == "delivered"));
}

#[test]
fn a_sync_failure_in_a_report_accepted_at_stop_overrides_clean_exit() {
    use crate::live_acts::Report;
    use polylogue_store::fault::{self, Action};
    let mut d = test_daemon::start("final sync");
    prepared(&d, "at-stop", "final report");
    let reports = d.daemon.acts.reports.clone();
    let once = std::sync::Once::new();
    let _notify: polylogue_store::cancellation::CancellationWake =
        d.daemon.archive.stop().on_cancel(move || {
            once.call_once(|| {
                fault::arm("write.archive_sync", "", Action::Fail, 0, 1);
                assert!(reports.send(Report::Sent {
                    delivery: "at-stop".into(),
                    sent: Ok(())
                }));
            })
        });
    let stopped = d
        .stop()
        .map(|()| None)
        .map_err(crate::daemon::server::ServeFailure::Run);
    fault::clear();
    let failure = polylogue_store::storage_failure::recorded().expect("failed final sync");
    assert!(failure.path.ends_with("archive/authored.db-wal"));
    let (outcome, phase) = crate::daemon::server::classify(stopped, Some(failure));
    assert_eq!(outcome.exit, 74);
    assert!(matches!(
        phase,
        crate::daemon::phase::Phase::StoppedForStorage { .. }
    ));
}

/// A message to a hosted session behind its running prompt waits in that
/// daemon's connection. The daemon restarts; the host and its agent
/// survive and are reattached to the exact session. The running prompt's
/// record stays as it was, the waiting one is never given to the agent by
/// either daemon, and a repeat of its request replays the record.
#[test]
fn a_hosted_message_waiting_at_restart_is_never_sent_twice() {
    let mut d = test_daemon::start_with_clock("surviving host", at("2026-03-01T10:05:00Z"));
    let host = crate::hosting::fixture::SurvivingHost::start(&d.daemon.acts.hosts, None);
    super::recover_host_submissions(&d.daemon);
    assert!(d.daemon.acts.is_hosted(&host.session));
    let send = |d: &test_daemon::TestDaemon, delivery: &str, text: &str| {
        let pack = format!("delivery:{delivery}\n{text}");
        deliver(
            d,
            delivery,
            Delivery {
                channel: Some(Channel::Protocol),
                ..delivery_to(&host.session, DeliveryEvent::Message, &pack)
            },
        );
        protocol_send(
            &d.daemon,
            &invocation(d),
            &host.session,
            delivery,
            &pack,
            None,
        )
        .unwrap()
    };
    send(&d, "running", "first");
    assert_eq!(outcome(&d, "running"), "delivered");
    send(&d, "waiting", "second");
    assert_eq!(
        previous_send(&d.daemon, "waiting").unwrap().outcome,
        ActOutcome::Prepared
    );
    let replay =
        |d: &test_daemon::TestDaemon, delivery: &str| previous_send(&d.daemon, delivery).unwrap();
    until_asked(&d, &host.session);
    assert_eq!(host.prompts(), 1);

    d.restart();
    assert!(
        d.daemon.acts.is_hosted(&host.session),
        "the surviving host is reattached to the same session"
    );
    assert_eq!(outcome(&d, "running"), "delivered");
    let waiting = replay(&d, "waiting");
    assert_ne!(waiting.outcome, ActOutcome::Delivered, "{waiting:?}");
    // The running prompt ends; nothing the old daemon held is sent now.
    let shown = d
        .daemon
        .acts
        .host_request(&host.session)
        .unwrap()
        .expect("the reattached host shows the running prompt's request");
    d.daemon
        .acts
        .host_answer(&host.session, &shown, true, None)
        .unwrap();
    // The next message reaches the same agent, at once or behind the
    // ending prompt; the agent counts two prompts, so the waiting one
    // never reached it.
    send(&d, "after", "third");
    // The agent reads a prompt after the host reports it written, and
    // then holds it on a permission request: nothing arrives behind it.
    until(&d, || {
        outcome(&d, "after") == "delivered" && host.prompts() >= 2
    });
    assert_eq!(
        host.prompts(),
        2,
        "the waiting message never reached the agent"
    );
    assert_eq!(replay(&d, "waiting").outcome, waiting.outcome);
}

/// A hosted session on a disposable host, through the ordinary verbs: a
/// message reaches the exact session, the daemon restarts while the agent
/// waits on a permission request, and the reattached host takes the answer
/// for that exact request. An answer known not to have been sent leaves
/// the request open for the next one.
#[test]
fn a_surviving_host_is_reached_and_answered_exactly_across_restart() {
    let mut d = test_daemon::start("surviving host verbs");
    let host = crate::hosting::fixture::SurvivingHost::start(
        &d.daemon.acts.hosts,
        Some(&d.daemon.acts.spool),
    );
    super::recover_host_submissions(&d.daemon);
    let target = host.session.to_string();
    let settled = |d: &test_daemon::TestDaemon| {
        let reach = super::session_state(&d.daemon, &host.session, now(&d.daemon)).unwrap();
        reach.settled && reach.state.active()
    };
    // The host publishes its status once its agent works: the first turn,
    // as a start gives it, then a message through the send verb, which
    // waits behind it on the same exact session.
    let pack = "delivery:first\nfirst";
    deliver(
        &d,
        "first",
        Delivery {
            channel: Some(Channel::Protocol),
            ..delivery_to(&target, DeliveryEvent::FirstTurn, pack)
        },
    );
    protocol_send(
        &d.daemon,
        &invocation(&d),
        &host.session,
        "first",
        pack,
        None,
    )
    .unwrap();
    until(&d, || settled(&d));
    let sent = crate::test_answers::ok(
        send_text(&d, &invocation(&d), "send-1", &target, "second", true).unwrap(),
    );
    let row = &sent.deliveries[0];
    assert_eq!(row.session, host.session, "the exact receiver");
    assert_eq!(row.channel, Some(Channel::Protocol), "{row:?}");
    until_asked(&d, &host.session);
    assert_eq!(host.prompts(), 1);

    d.restart();
    assert!(d.daemon.acts.is_hosted(&host.session));
    let shown = d
        .daemon
        .acts
        .host_request(&host.session)
        .unwrap()
        .expect("the reattached host shows the pending request");
    let pending = crate::test_answers::ok(
        test_daemon::Call::new("internal pending", json!({}))
            .by_operator()
            .answer(&d.daemon),
    );
    let displayed = &pending["requests"][0];
    assert_eq!(displayed["session"], host.session.to_string());
    assert_eq!(displayed["id"], shown.identity(&host.session));
    assert!(!displayed["request"].is_null());
    // An earlier answer known never to have reached the host.
    let reference = shown.reference(&host.session);
    deliver(
        &d,
        "answer-unsent",
        Delivery {
            refs: vec![reference.clone()],
            channel: Some(Channel::Protocol),
            control: Some(Control::Answer {
                request: reference,
                approve: false,
                text: None,
                standing: false,
                tool: None,
                input: Value::Null,
            }),
            ..delivery_to(&target, DeliveryEvent::Control, "")
        },
    );
    record_outcome(
        &d.daemon,
        &invocation(&d),
        "answer-unsent",
        DeliveryFacts::not_sent(
            NotSentReason::Failed {
                message: "the connection closed first".into(),
            },
            Some(Channel::Protocol),
        ),
    )
    .unwrap();
    until(&d, || settled(&d));
    let answered = crate::test_answers::json(
        super::answer(
            &d.daemon,
            &invocation(&d),
            "answer-1",
            &host.session,
            &crate::protocol::steps::AnswerStep {
                value: "deny".into(),
                standing: false,
                reason: None,
                pending: displayed["id"].as_str().map(str::to_owned),
            },
        )
        .unwrap(),
    );
    assert_eq!(answered["outcome"], "delivered", "{answered}");
    // Repeating the answer's request replays it and answers nothing again.
    let repeated = crate::test_answers::json(
        super::answer(
            &d.daemon,
            &invocation(&d),
            "answer-1",
            &host.session,
            &crate::protocol::steps::AnswerStep {
                value: "deny".into(),
                standing: false,
                reason: None,
                pending: displayed["id"].as_str().map(str::to_owned),
            },
        )
        .unwrap(),
    );
    assert_eq!(repeated["outcome"], "delivered", "{repeated}");
    assert_eq!(host.prompts(), 1);
}

/// An answer to a session no channel reaches is refused with the typed
/// reason a send to it records, the same on the command line and over MCP.
#[test]
fn an_unreachable_answer_is_refused_for_the_reason_a_send_records() {
    let d = test_daemon::start_with_clock("ended", at("2026-03-02T10:00:00Z"));
    let sent = crate::test_answers::json(
        send_text(
            &d,
            &invocation(&d),
            "send-ended",
            "@[claude-code:s1]",
            "rebase",
            true,
        )
        .unwrap(),
    );
    let recorded = sent["deliveries"][0]["reason"].clone();
    assert_eq!(
        recorded,
        json!({"kind": "session_not_live", "state": "ended"})
    );
    for via in [command_surface::Via::Cli, command_surface::Via::Mcp] {
        let answer = crate::test_daemon::Call::new(
            "rows",
            json!({"selection": "session:claude-code:s1", "steps": [{"verb": "answer", "value": "deny"}]}),
        )
        .authorship(invocation(&d).authorship)
        .channel(via)
        .answer(&d.daemon);
        let report = crate::test_answers::line(answer);
        let error = &report["reply"]["steps"][0]["outcome"]["error"];
        assert_eq!(error["kind"], "refused", "{via:?}: {report}");
        assert_eq!(error["reason"]["name"], "act_not_sent", "{via:?}: {error}");
        assert_eq!(
            error["reason"]["fields"]["reason"], recorded,
            "{via:?}: {error}"
        );
        assert_eq!(
            error["message"], "not_sent: session_not_live: the session is ended",
            "{via:?}"
        );
    }
}

/// Once a hook's receipt is queued for the writer, the deliveries listing
/// and a repeat of the sending request both report it, never the
/// committed state it replaces.
#[test]
fn a_listing_and_a_retry_agree_once_a_receipt_is_queued() {
    let d = test_daemon::start_with_clock("mailbox", at("2026-03-01T10:05:00Z"));
    prepared(&d, "message-a", "first");
    crate::mailbox::raise(d.daemon.acts.mail(), &s1()).unwrap();
    assert_eq!(claim_ids(&d), ["message-a"]);
    let retry = |d: &test_daemon::TestDaemon| {
        let row = previous_send(&d.daemon, "message-a").unwrap();
        serde_json::to_value(row.outcome).unwrap()
    };
    assert_eq!(
        (outcome(&d, "message-a"), retry(&d)),
        (json!("unknown"), json!("unknown"))
    );
    crate::test_answers::ok(
        crate::test_daemon::Call::new(
            "internal delivery-event",
            json!({"delivery": "message-a", "outcome": "delivered"}),
        )
        .id("receipt-a")
        .channel(command_surface::Via::Hook)
        .answer(&d.daemon),
    );
    // Right after the receipt is queued, before anything waits for the
    // writer: neither reader reports the `unknown` it replaces.
    let during = retry(&d);
    let listing = outcome(&d, "message-a");
    assert_eq!((listing, during), (json!("delivered"), json!("delivered")));
    crate::test_answers::ok(
        crate::test_daemon::Call::new(
            "set",
            json!({"key":"drive.client_id","value":"synthetic-client"}),
        )
        .answer(&d.daemon),
    );
    assert_eq!(
        (outcome(&d, "message-a"), retry(&d)),
        (json!("delivered"), json!("delivered"))
    );
}

/// Send markup in captured text is text: a transcript that holds a
/// bracketed send, read for the first time and read again after a restart,
/// records no delivery and no act (annotations.md, Sends).
#[test]
fn send_markup_in_captured_text_never_sends() {
    let mut d = test_daemon::start("@[claude-code:other] rebase on master first");
    let deliveries = |d: &test_daemon::TestDaemon| {
        crate::test_answers::listing(
            crate::test_daemon::Call::new(
                "rows",
                serde_json::json!({"selection": "deliveries", "fields": ["id"]}),
            )
            .answer(&d.daemon),
        )
        .value()
        .expect("the deliveries listing answers")["rows"]
            .as_array()
            .map(Vec::len)
    };
    let found = crate::test_answers::ok(crate::test_answers::listing(test_daemon::call(
        &d.daemon,
        "rows",
        json!({"selection": "messages where \"rebase on master first\"", "fields": ["id"]}),
    )));
    assert_eq!(found["count"], 1, "the markup is stored as text: {found}");
    assert_eq!(deliveries(&d), Some(0));
    d.restart();
    d.wait_for(|status| status["caught_up"] == true);
    assert_eq!(deliveries(&d), Some(0));
}

/// The exact receiver across host replacement: the daemon shows a request
/// of one host, that host is replaced by another of the same session whose
/// agent asks with the same wire ID, and the answer naming the first
/// host's request reaches nothing. The replacement's own request stays
/// pending and is then answered exactly once.
#[test]
fn an_answer_shown_by_a_replaced_host_reaches_nothing_on_its_replacement() {
    let mut d = test_daemon::start("replaced host");
    let first = crate::hosting::fixture::SurvivingHost::start(&d.daemon.acts.hosts, None);
    d.restart();
    let session = first.session.clone();
    assert!(
        d.daemon
            .acts
            .host_send(&session, "first", "delivery:a", None)
            .is_ok()
    );
    let wait_shown = |d: &test_daemon::TestDaemon| loop {
        if let Some(shown) = d.daemon.acts.host_request(&session).unwrap() {
            break shown;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    };
    let old = wait_shown(&d);
    drop(first);
    let second = crate::hosting::fixture::SurvivingHost::start(&d.daemon.acts.hosts, None);
    assert_eq!(second.session, session, "the same session, another host");
    d.restart();
    assert!(
        d.daemon
            .acts
            .host_send(&session, "second", "delivery:b", None)
            .is_ok()
    );
    let new = wait_shown(&d);
    let stale = super::answer(
        &d.daemon,
        &invocation(&d),
        "stale-form",
        &session,
        &crate::protocol::steps::AnswerStep {
            value: "deny".into(),
            pending: Some(old.identity(&session)),
            ..Default::default()
        },
    )
    .expect_err("a replacement host cannot receive the earlier decision");
    assert_eq!(stale.code(), "conflict");
    assert_ne!(
        old.reference(&session),
        new.reference(&session),
        "a reference names its host's incarnation, not the wire ID"
    );
    assert!(matches!(
        d.daemon.acts.host_answer(&session, &old, true, None),
        Err(SendFailure::NotSent(_))
    ));
    assert_eq!(
        d.daemon.acts.host_request(&session).unwrap().as_ref(),
        Some(&new),
        "the replacement's request is still pending"
    );
    assert!(matches!(
        d.daemon.acts.host_answer(&session, &new, true, None),
        Ok(None)
    ));
    assert!(matches!(
        d.daemon.acts.host_answer(&session, &new, true, None),
        Err(SendFailure::NotSent(_))
    ));
    assert_eq!(second.prompts(), 1);
}

mod role_launch;

#[test]
fn markup_query_send_reaches_running_only() {
    let d = test_daemon::start_with_clock("running by hooks", at("2026-03-01T10:30:00Z"));
    let now = d.daemon.config.requests.now().unix_ms();
    let project = d.home.join(".claude/projects/-p");
    std::fs::write(
        project.join("ended.jsonl"),
        polylogue_testkit::claude_user("u2", "ended", "long ago"),
    )
    .unwrap();
    hook_events(
        &d.config,
        &[
            (
                "claude-code",
                "s1",
                "UserPromptSubmit",
                "2026-03-01T10:25:00Z",
            ),
            ("claude-code", "ended", "SessionEnd", "2026-03-01T10:25:00Z"),
        ],
    );
    d.wait_for(|_| {
        let reader = d.daemon.reads.reader().unwrap();
        reader
            .live_state("claude-code:s1", now)
            .unwrap()
            .is_some_and(|s| s.view.state == polylogue_model::live::LiveState::Working)
            && reader
                .live_state("claude-code:ended", now)
                .unwrap()
                .is_some_and(|s| s.view.state == polylogue_model::live::LiveState::Ended)
    });
    let note = |id: &str| {
        test_daemon::Call::new("rows",json!({"selection":"session:claude-code:s1","steps":[{"verb":"note","text":"@[sessions] progress update"}]}))
        .id(id)
        .by_operator()
        .answer(&d.daemon)
    };
    let first = note("query-marker");
    assert_eq!(claim_ids(&d).len(), 1, "{first:?}");
    let second = note("query-marker");
    assert!(claim_ids(&d).is_empty(), "{second:?}");
    let ended = test_daemon::Call::new(
        "internal mail-claim",
        json!({"session":"claude-code:ended"}),
    )
    .authorship(invocation(&d).authorship)
    .channel(command_surface::Via::Hook)
    .answer(&d.daemon);
    assert_eq!(crate::test_answers::json(ended)["deliveries"], json!([]));
}

/// The record of a message to `sessions`, as a send writes it.
fn message_to(sessions: &[&str]) -> polylogue_model::annotation::NewAnnotation {
    use polylogue_model::annotation::{AnnotationKind, LinkRole, NewAnnotation, NewAnnotationLink};
    NewAnnotation {
        kind: AnnotationKind::Message,
        key: None,
        value: Some(json!({"text": "hello"})),
        valid_until: None,
        links: sessions
            .iter()
            .map(|session| NewAnnotationLink {
                role: LinkRole::About,
                reference: polylogue_model::Reference::Session(SessionId::parse(session).unwrap()),
            })
            .collect(),
    }
}

/// A send accepted for a channel that hands over at once, whose daemon
/// stopped before anything was recorded of the attempt: it may have arrived,
/// so every repeat says unknown and none sends it again.
#[test]
fn a_send_that_stopped_before_any_outcome_is_unknown_and_never_sent_again() {
    let mut d = test_daemon::start_with_clock("stopped sends", at("2026-03-01T10:05:00Z"));
    let cases = [
        ("stopped-protocol", "claude-code:s1", Channel::Protocol),
        ("stopped-inbox", "claude-code:s1", Channel::Inbox),
        ("stopped-queue", "codex:t1", Channel::Inbox),
    ];
    for (id, session, channel) in cases {
        let message = message_to(&[session]);
        author(
            &d.daemon,
            &invocation(&d),
            id.into(),
            UserWrite::Send {
                message: Box::new(message),
                deliveries: vec![Delivery {
                    recipient_kind: "session".into(),
                    recipient_id: Some(session.into()),
                    sender: DeliverySender::Act,
                    event: DeliveryEvent::Message,
                    cwd: None,
                    text: "hello".into(),
                    refs: vec![format!("annotation:{id}")],
                    left_out: Vec::new(),
                    read_position: None,
                    channel: Some(channel),
                    control: None,
                    chat: None,
                }],
            },
        )
        .unwrap();
    }
    for restart in [false, true] {
        if restart {
            d.restart();
        }
        for (id, session, _) in cases {
            let again = send_as(&d, id, session, "hello").unwrap();
            let row = &again["deliveries"][0];
            assert_eq!(row["outcome"], "unknown", "{id}: {row}");
            assert_eq!(
                outcomes(&d, &format!("{id}-0")),
                Vec::<String>::new(),
                "{id}"
            );
        }
    }
}

/// The archive refuses the first delivery of a message to two sessions: the
/// message is then stored with both deliveries or not at all, and the same
/// request ID sends it whole once the archive takes it.
#[test]
fn a_message_is_stored_with_all_its_deliveries_or_not_at_all() {
    let d = test_daemon::start("stored whole");
    let authored = rusqlite::Connection::open(d.daemon.archive.paths.authored_db()).unwrap();
    let stored = || {
        let count = |sql: &str| {
            authored
                .query_row(sql, [], |row| row.get::<_, i64>(0))
                .unwrap()
        };
        (
            count("SELECT count(*) FROM annotation WHERE kind='message'"),
            count("SELECT count(*) FROM delivery WHERE event='message'"),
        )
    };
    let send = || {
        crate::test_daemon::Call::new(
            "rows",
            json!({"references": ["session:claude-code:ghost-1", "session:claude-code:ghost-2"],
                "steps": [{"verb": "send", "text": "hello"}]}),
        )
        .id("whole")
        .by_operator()
        .answer(&d.daemon)
    };
    authored
        .execute_batch(
            "CREATE TRIGGER refuse_delivery BEFORE INSERT ON delivery
             BEGIN SELECT RAISE(ABORT,'refused delivery'); END;",
        )
        .unwrap();
    let refused = serde_json::to_value(send()).unwrap();
    let after = stored();
    assert!(after == (0, 0) || after == (1, 2), "{after:?}: {refused}");
    authored
        .execute_batch("DROP TRIGGER refuse_delivery")
        .unwrap();
    let sent = serde_json::to_value(send()).unwrap();
    assert_eq!(stored(), (1, 2), "{sent}");
}

/// A dry run refuses an allow by the same rule as the answer itself.
#[test]
fn a_dry_run_refuses_an_allow_as_the_answer_does() {
    let d = test_daemon::start("allow in a dry run");
    let host = crate::hosting::fixture::SurvivingHost::start(&d.daemon.acts.hosts, None);
    super::recover_host_submissions(&d.daemon);
    d.daemon
        .acts
        .host_send(&host.session, "first", "delivery:a", None)
        .unwrap();
    until(&d, || {
        d.daemon.acts.host_request(&host.session).unwrap().is_some()
    });
    let mut agent = invocation(&d);
    agent.authorship.author =
        polylogue_model::Author::Agent(Some(SessionId::parse("codex:other").unwrap()));
    let refused = super::answer(
        &d.daemon,
        &agent,
        "allow-agent",
        &host.session,
        &crate::protocol::steps::AnswerStep {
            value: "allow".into(),
            standing: false,
            reason: None,
            pending: None,
        },
    )
    .expect_err("only the operator or the starter allows")
    .error;
    let dry = |authorship| {
        crate::test_answers::ok(
            crate::test_daemon::Call::new(
                "rows",
                json!({"references": [format!("session:{}", host.session)], "dry_run": true,
                    "steps": [{"verb": "answer", "value": "allow"}]}),
            )
            .id("allow-dry")
            .authorship(authorship)
            .answer(&d.daemon),
        )["reply"]["steps"][0]["outcome"]["would"]
            .as_str()
            .unwrap()
            .to_owned()
    };
    let would = format!("would answer allow for {}: ", host.session);
    assert_eq!(
        dry(agent.authorship.clone()),
        format!("{would}refused: {}", refused.message)
    );
    assert_eq!(
        dry(crate::test_daemon::operator()),
        format!("{would}waiting on a permission")
    );
}

/// A send accepted when its message and each delivery were requests of their
/// own is repeated from those records and reaches no one.
#[test]
fn a_send_of_separate_requests_is_repeated_from_its_records() {
    let d = test_daemon::start_with_clock("separate requests", at("2026-03-01T10:05:00Z"));
    let sessions = ["claude-code:s1", "claude-code:ghost"];
    author(
        &d.daemon,
        &invocation(&d),
        "separate-message".into(),
        UserWrite::Assert {
            annotations: vec![message_to(&sessions)],
        },
    )
    .unwrap();
    for (n, session) in sessions.iter().enumerate() {
        author(
            &d.daemon,
            &invocation(&d),
            format!("separate-{n}"),
            UserWrite::Deliver(Delivery {
                recipient_kind: "session".into(),
                recipient_id: Some((*session).into()),
                sender: DeliverySender::Act,
                event: DeliveryEvent::Message,
                cwd: None,
                text: "hello".into(),
                refs: vec!["annotation:separate-message".into()],
                left_out: Vec::new(),
                read_position: None,
                channel: Some(Channel::Protocol),
                control: None,
                chat: None,
            }),
        )
        .unwrap();
    }
    let again = send_as(&d, "separate", "claude-code:s1", "hello").unwrap();
    assert_eq!(again["message"], "separate-message");
    let rows = again["deliveries"].as_array().unwrap();
    assert_eq!(rows.len(), 2, "{again}");
    for (row, id) in rows.iter().zip(["separate-0", "separate-1"]) {
        assert_eq!(row["delivery"], id);
        assert_eq!(row["outcome"], "unknown", "{row}");
        assert!(
            row["note"].as_str().unwrap().contains("repeats the act"),
            "{row}"
        );
    }
}

/// Whether a session runs, by each source and where two disagree: the
/// harness's own live record before hosting, hosting before the archive, and
/// a state that is not settled is no evidence of an end, whatever it last
/// read. A message still reaches the inbox of a session whose state is not
/// settled; nothing resumes it.
#[test]
fn one_answer_says_whether_a_session_runs() {
    use polylogue_model::live::LiveState;
    let d = test_daemon::start_with_clock("one answer", at("2026-03-01T10:20:00Z"));
    let now = d.daemon.clock.now_ms();
    let reach = || super::session_state(&d.daemon, &s1(), now).unwrap();
    let probed = || reach().probe(&d.daemon.acts, &s1()).running;
    let resume = || {
        super::refuse_running_resume(&d.daemon, &s1())
            .err()
            .map(|failure| failure.error.message.split(':').next().unwrap().to_owned())
    };
    let missing = SessionId::parse("claude-code:ghost").unwrap();
    let ghost = super::session_state(&d.daemon, &missing, now).unwrap();
    assert_eq!(ghost.found.running, Running::Absent);
    // The archive alone: stopped, then running by a hook event.
    assert_eq!((probed(), resume()), (Running::Stopped, None));
    hook_events(
        &d.config,
        &[(
            "claude-code",
            "s1",
            "UserPromptSubmit",
            "2026-03-01T10:15:00Z",
        )],
    );
    d.wait_for(|_| {
        let reach = reach();
        reach.settled && reach.state == LiveState::Working
    });
    assert_eq!(
        (probed(), resume().as_deref()),
        (Running::Archive, Some("session_running"))
    );
    // Last read as running, and its state waits to be computed again.
    let pause = d.daemon.writer().pause_summary_for_test();
    std::fs::OpenOptions::new()
        .append(true)
        .open(d.home.join(".claude/projects/-p/s1.jsonl"))
        .and_then(|mut file| {
            use std::io::Write as _;
            file.write_all(polylogue_testkit::claude_assistant("a1", "s1", "noted").as_bytes())
        })
        .unwrap();
    until(&d, || !reach().settled);
    assert_eq!(reach().state, LiveState::Working);
    assert_eq!(
        (probed(), resume().as_deref()),
        (Running::Unsettled, Some("session_unsettled"))
    );
    // Its harness's own record says it runs: its inbox takes a message.
    let (_fixture, received) = inbox_fixture(&d);
    assert_eq!(
        (probed(), resume().as_deref()),
        (Running::LiveRecord, Some("session_running"))
    );
    assert_eq!(send_to_s1(&d, "to-inbox").0, Some(Channel::Inbox));
    received
        .recv_timeout(std::time::Duration::from_secs(5))
        .unwrap();
    pause.release();
}

/// A connection Polylogue holds says the session runs, whatever the archive
/// says of it.
#[test]
fn a_hosted_session_runs_whatever_the_archive_says() {
    let d = test_daemon::start("hosted answer");
    let host = crate::hosting::fixture::SurvivingHost::start(
        &d.daemon.acts.hosts,
        Some(&d.daemon.acts.spool),
    );
    super::recover_host_submissions(&d.daemon);
    let reach = super::session_state(&d.daemon, &host.session, now(&d.daemon)).unwrap();
    assert_eq!(reach.found.running, Running::Hosted);
    let probe = reach.probe(&d.daemon.acts, &host.session);
    assert_eq!((probe.hosted, probe.running), (true, Running::Hosted));
    let refused = super::refuse_running_resume(&d.daemon, &host.session).unwrap_err();
    assert!(
        refused.error.message.starts_with("session_running: "),
        "{}",
        refused.error.message
    );
}

/// A hosted session that also has its harness's own live record: the record
/// says it runs, and a message still goes over the connection, once, not to
/// the inbox the record names.
#[test]
fn a_live_record_does_not_move_a_hosted_session_off_its_connection() {
    let d = test_daemon::start_with_clock("hosted record", at("2026-03-01T10:20:00Z"));
    let codex = hosted_codex(&d);
    let connection =
        crate::live_acts::HostedCodex::create(&d.daemon.acts.codex(), "/home/op").unwrap();
    d.daemon.acts.hold(
        &s1(),
        crate::live_acts::HostedSession::Codex(Box::new(connection)),
    );
    let (_fixture, received) = inbox_fixture(&d);
    let reach = super::session_state(&d.daemon, &s1(), now(&d.daemon)).unwrap();
    assert_eq!(reach.found.running, Running::LiveRecord);
    assert!(reach.found.inbox.is_some());
    let probe = reach.probe(&d.daemon.acts, &s1());
    assert_eq!((probe.hosted, probe.running), (true, Running::LiveRecord));
    assert_eq!(send_to_s1(&d, "over-connection").0, Some(Channel::Protocol));
    assert_eq!(turns(codex.path()).len(), 1);
    assert!(received.try_recv().is_err());
    let refused = super::refuse_running_resume(&d.daemon, &s1()).unwrap_err();
    assert!(
        refused.error.message.starts_with("session_running: "),
        "{}",
        refused.error.message
    );
}

/// Codex's app-server is asked for a thread that may be running: its word
/// that the thread is loaded wins over the archive's, and without it a state
/// that is not settled stays unsettled.
#[test]
fn codexs_app_server_says_whether_an_unsettled_thread_runs() {
    use crate::live_events::fake_codex::FakeCodex;
    let d = test_daemon::start_with_clock("codex answer", at("2026-03-01T10:20:00Z"));
    let thread = SessionId::parse("codex:t1").unwrap();
    let loaded = std::sync::Arc::new(std::sync::Mutex::new("notLoaded"));
    let says = std::sync::Arc::clone(&loaded);
    let socket = d.daemon.acts.codex();
    std::fs::create_dir_all(socket.parent().unwrap()).unwrap();
    let _server: FakeCodex = FakeCodex::start(&socket, Vec::new(), move |request| {
        if request["method"] == "thread/loaded/list" {
            return json!({"data":[],"nextCursor":null});
        }
        if request["method"] == "thread/read" {
            let status = *says.lock().unwrap();
            let id = if status == "wrong" { "t2" } else { "t1" };
            json!({"thread": {"id":id, "status": {"type": if status=="wrong" {"idle"} else {status}}}})
        } else {
            json!({})
        }
    });
    let state = |last_active_at| polylogue_store::LiveSession {
        view: polylogue_model::live::view(None, Some(last_active_at), now(&d.daemon)),
        facts: Default::default(),
        cwd: None,
        last_active_at: Some(last_active_at),
        facts_recorded: false,
        summary_pending: false,
    };
    let stopped = state(0);
    let recent = state(now(&d.daemon));
    let cases = [
        (false, None, Running::Unsettled),
        (true, None, Running::Absent),
        (true, Some(&stopped), Running::Stopped),
        (true, Some(&recent), Running::Archive),
    ];
    let asked = |current, state| {
        let found =
            super::running::running_apart_from_hosting(&d.daemon, &thread, state, || current);
        let facts = polylogue_model::live::LiveFacts::default();
        let probe = crate::live_acts::probe(&d.daemon.acts, &thread, &facts, false, &found);
        (probe.running, probe.idle)
    };
    for (current, state, expected) in cases {
        assert_eq!(asked(current, state), (expected, None));
    }
    for (status, idle) in [("idle", true), ("active", false)] {
        *loaded.lock().unwrap() = status;
        for (current, state, _) in cases {
            assert_eq!(asked(current, state), (Running::LiveRecord, Some(idle)));
        }
        assert!(super::refuse_running_resume(&d.daemon, &thread).is_err());
    }
    for status in ["wrong", "unexpected"] {
        *loaded.lock().unwrap() = status;
        assert_eq!(asked(true, Some(&stopped)), (Running::Unsettled, None));
    }
}

/// A Codex send recorded as begun, whose daemon stopped before the thread
/// queue was asked: it may have arrived for all the record says, so it is
/// unknown after the restart and is not queued a second time.
#[test]
fn a_codex_send_that_stopped_before_its_attempt_is_not_sent_again() {
    use crate::live_events::fake_codex::FakeCodex;
    let mut d = test_daemon::start_with_clock("codex stop", at("2026-03-01T10:05:00Z"));
    let session = SessionId::parse("codex:t9").unwrap();
    let message = message_to(&["codex:t9"]);
    author(
        &d.daemon,
        &invocation(&d),
        "begun".into(),
        UserWrite::Send {
            message: Box::new(message),
            deliveries: vec![Delivery {
                recipient_kind: "session".into(),
                recipient_id: Some(session.to_string()),
                sender: DeliverySender::Act,
                event: DeliveryEvent::Message,
                cwd: None,
                text: "hello".into(),
                refs: vec!["annotation:begun".into()],
                left_out: Vec::new(),
                read_position: None,
                channel: Some(Channel::Inbox),
                control: None,
                chat: None,
            }],
        },
    )
    .unwrap();
    super::inbox::begin_inbox(&d.daemon, &invocation(&d), &session, "begun-0", None).unwrap();
    d.restart();
    let methods = std::sync::Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
    let seen = std::sync::Arc::clone(&methods);
    let socket = d.daemon.acts.codex();
    std::fs::create_dir_all(socket.parent().unwrap()).unwrap();
    let _server: FakeCodex = FakeCodex::start(&socket, Vec::new(), move |request| {
        seen.lock()
            .unwrap()
            .push(request["method"].as_str().unwrap_or_default().to_owned());
        json!({"thread": {"status": {"type": "idle"}}})
    });
    for _ in 0..2 {
        let again = send_as(&d, "begun", "codex:t9", "hello").unwrap();
        assert_eq!(again["deliveries"][0]["outcome"], "unknown", "{again}");
    }
    assert_eq!(outcomes(&d, "begun-0"), ["unknown"]);
    assert!(
        !methods
            .lock()
            .unwrap()
            .iter()
            .any(|method| method == "thread/queue/add")
    );
}

/// A cancelled turn's question cannot steal the live turn's answer. Inspect
/// the actual JSON-RPC write, including the native question and request IDs.
#[test]
fn answer_text_reaches_only_the_live_codex_question() {
    use crate::live_acts::{HostedCodex, HostedSession};
    use crate::live_events::fake_codex::{Script, ScriptedServer};
    let d = test_daemon::start("hosted questions");
    let socket = d.dir.path().join("questions.sock");
    let question = |id, turn| json!({"jsonrpc":"2.0","id":id,"method":"item/tool/requestUserInput","params":{"threadId":"t1","turnId":turn,"questions":[{"id":"branch"}]}});
    let server = ScriptedServer::start(
        &socket,
        vec![Script {
            notifications: vec![
                question(41, "old"),
                json!({"jsonrpc":"2.0","method":"turn/completed","params":{"threadId":"t1","turn":{"id":"old","status":"interrupted"}}}),
                question(42, "current"),
                json!({"jsonrpc":"2.0","id":43,"method":"item/fileChange/requestApproval","params":{"threadId":"t1","turnId":"current"}}),
            ],
            ..Default::default()
        }],
        |_| json!({"thread":{"id":"t1"}}),
    );
    let hosted = HostedCodex::create(&socket, "/home/op").unwrap();
    let acts = &d.daemon.acts;
    let session = acts
        .record_codex(
            &hosted,
            &polylogue_model::Author::Operator,
            "start-question",
        )
        .unwrap();
    acts.hold(&session, HostedSession::Codex(Box::new(hosted)));
    until_asked(&d, &session);
    let pending = crate::test_answers::ok(
        test_daemon::Call::new("internal pending", json!({}))
            .by_operator()
            .answer(&d.daemon),
    );
    let displayed = &pending["requests"][0];
    assert_eq!(displayed["asks_for_text"], true);
    assert_eq!(displayed["request"]["params"]["turnId"], "current");
    let answer = |id: &str, dry: bool| {
        test_daemon::Call::new(
            "rows",
            json!({
                "references":["session:codex:t1"],"dry_run":dry,
                "steps":[{"verb":"answer","value":"use main","pending":displayed["id"]}]
            }),
        )
        .id(id)
        .by_operator()
        .answer(&d.daemon)
    };
    let preview = crate::test_answers::ok(answer("preview", true));
    assert!(
        preview.to_string().contains("waiting on a question"),
        "{preview}"
    );
    let sent = answer("answer-text", false);
    assert!(!sent.is_error(), "{sent:?}");
    let late = answer("late-text", false);
    assert!(late.is_error(), "{late:?}");
    assert!(acts.host_request(&session).unwrap().is_some());
    let wire = loop {
        let (_, message) = server
            .received
            .recv_timeout(std::time::Duration::from_secs(5))
            .unwrap();
        if message.get("method").is_none() {
            break message;
        }
    };
    assert_eq!(wire["id"], 42);
    assert_eq!(
        wire["result"],
        json!({"answers":{"branch":{"answers":["use main"]}}})
    );
}
