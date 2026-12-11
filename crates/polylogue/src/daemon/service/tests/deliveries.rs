//! A brief is a delivery only once a hook has written it: preparing one
//! writes nothing, and the hook's receipt carries the record, which the
//! writer commits with its `delivered` outcome. A brief a caller asks for
//! itself is no delivery. Receipts are queued for the writer, so neither a
//! context answer nor a receipt waits for a writer turn.

use super::*;
use crate::brief::StartSource;

/// Returns once the writer has applied every request queued before this
/// call: it answers a synchronous write only after the queued ones.
fn after_queued_writes(d: &test_daemon::TestDaemon) {
    crate::test_answers::ok(
        crate::test_daemon::Call::new(
            "set",
            serde_json::json!({"key":"drive.client_id","value":"synthetic-client"}),
        )
        .answer(&d.daemon),
    );
}

/// The takeover of `claude-code:s1`, asked for over `via`.
fn takeover_over(
    d: &test_daemon::TestDaemon,
    request_id: &str,
    via: command_surface::Via,
) -> serde_json::Value {
    let request = crate::test_daemon::Call::new(
        "rows",
        serde_json::json!({"selection":"session:claude-code:s1","steps":[{"verb":"brief"}]}),
    )
    .id(request_id)
    .channel(via);
    match crate::test_answers::step(request.answer(&d.daemon)) {
        crate::protocol::line::StepAnswer::Brief(reply) => serde_json::to_value(reply).unwrap(),
        other => panic!("expected a brief: {other:?}"),
    }
}

fn takeover(d: &test_daemon::TestDaemon, request_id: &str) -> serde_json::Value {
    takeover_over(d, request_id, command_surface::Via::Hook)
}

fn deliveries(d: &test_daemon::TestDaemon) -> u64 {
    let request =
        crate::test_daemon::Call::new("rows", serde_json::json!({"selection": "deliveries"}));
    // No rows is an empty answer, not an ok one.
    crate::test_answers::listing(request.answer(&d.daemon))
        .value()
        .expect("the deliveries listing answers")["count"]
        .as_u64()
        .unwrap()
}

/// The hook's receipt for a brief it has written to its harness: the
/// record the daemon handed it, with outcome `delivered`.
fn delivered(d: &test_daemon::TestDaemon, brief: &serde_json::Value) {
    let answer = crate::test_answers::ok(
        crate::test_daemon::Call::new(
            "internal delivery-event",
            serde_json::json!({
                "delivery": brief["delivery"],
                "outcome": polylogue_model::DeliveryOutcome::Delivered,
                "detail": "written to the harness hook output",
                "record": brief["record"],
            }),
        )
        .channel(command_surface::Via::Hook)
        .answer(&d.daemon),
    );
    assert_eq!(answer["queued"], true);
}

#[test]
fn mcp_takeover_writes_no_delivery() {
    let d = test_daemon::start("the walrus migration");
    let reply = takeover_over(
        &d,
        &polylogue_store::user_writes::new_request_id(),
        command_surface::Via::Mcp,
    );
    assert!(
        reply["prepared"]["text"]
            .as_str()
            .unwrap()
            .contains("the walrus migration"),
        "{reply}"
    );
    assert_eq!(reply["delivery"], serde_json::Value::Null);
    assert_eq!(reply.get("record"), None);
    assert!(d.daemon.writer().archive().pending_deliveries().is_empty());
    after_queued_writes(&d);
    assert_eq!(deliveries(&d), 0);
}

/// A directory brief asked for on the command line is shown to a person:
/// no delivery, and no advisory history either.
#[test]
fn a_direct_brief_records_no_delivery() {
    let d = daemon_with_a_project();
    let request = crate::test_daemon::Call::new(
        "rows",
        serde_json::json!({"steps":[{"verb":"brief", "cwd":"/home/op/proj", "for":"claude-code:newcomer"}]}),
    );
    let reply = match crate::test_answers::step(request.answer(&d.daemon)) {
        crate::protocol::line::StepAnswer::Brief(reply) => reply,
        other => panic!("expected a directory brief: {other:?}"),
    };
    assert!(reply.prepared.text.contains("plan the otter release"));
    assert_eq!(reply.delivery, None);
    assert_eq!(reply.record, None);
    after_queued_writes(&d);
    assert_eq!(deliveries(&d), 0);
}

#[test]
fn hook_brief_records_one_delivery() {
    let d = daemon_with_a_project();
    let id = polylogue_store::user_writes::new_request_id();
    let reply = brief(&d, &id, StartSource::Startup);
    let id = format!("{id}-1");
    assert_eq!(reply["delivery"], id.as_str());
    let text = reply["prepared"]["text"].as_str().unwrap();
    assert!(text.contains(&format!("delivery:{id}")), "{text}");
    // Prepared and answered, not yet written by the hook: nothing recorded.
    after_queued_writes(&d);
    assert_eq!(deliveries(&d), 0);
    delivered(&d, &reply);
    // A repeated receipt is the same request, applied once.
    delivered(&d, &reply);
    after_queued_writes(&d);
    assert_eq!(deliveries(&d), 1);
    let reader = d.daemon.reads.reader().unwrap();
    let (row, body) = reader.delivery(&id).unwrap().unwrap();
    assert_eq!(body, text);
    assert_eq!(row.sender, polylogue_model::DeliverySender::Hook);
    assert_eq!(row.event, polylogue_model::DeliveryEvent::SessionStart);
    assert_eq!(row.recipient_id.as_deref(), Some("claude-code:newcomer"));
    assert_eq!(row.events, ["delivered"]);
    assert_eq!(
        serde_json::to_value(row.read_position).unwrap(),
        reply["record"]["read_position"]
    );
}

#[test]
fn a_resent_context_request_is_one_delivery() {
    let d = test_daemon::start("the walrus migration");
    let request_id = polylogue_store::user_writes::new_request_id();
    let first = takeover(&d, &request_id);
    let delivery = first["delivery"].as_str().unwrap().to_owned();
    let again = takeover(&d, &request_id);
    assert_eq!(again["delivery"], delivery.as_str());
    delivered(&d, &first);
    delivered(&d, &again);
    after_queued_writes(&d);
    assert_eq!(deliveries(&d), 1);
    let other = takeover(&d, &polylogue_store::user_writes::new_request_id());
    assert_ne!(other["delivery"], delivery.as_str());
    delivered(&d, &other);
    after_queued_writes(&d);
    assert_eq!(deliveries(&d), 2);
}

/// A daemon whose archive also holds `claude-code:s9`, which worked in
/// `/home/op/proj`, with the map of sessions by directory current.
fn daemon_with_a_project() -> test_daemon::TestDaemon {
    let d = test_daemon::start("the walrus migration");
    std::fs::write(
        d.home.join(".claude/projects/-p/s9.jsonl"),
        format!(
            "{}\n",
            serde_json::json!({
                "type": "user", "uuid": "u9", "sessionId": "s9",
                "timestamp": "2026-03-01T10:00:00Z", "cwd": "/home/op/proj",
                "message": {"role": "user", "content": "plan the otter release"}
            })
        ),
    )
    .unwrap();
    let started = std::time::Instant::now();
    d.wait_for(|status| {
        let ready = status["store"]["messages"] == 2 && status["store"]["search_pending"] == 0;
        assert!(
            ready || started.elapsed() < std::time::Duration::from_secs(20),
            "the second session was not stored; status: {status}"
        );
        ready
    });
    d.daemon
        .scope
        .refresh(&d.daemon.reads.reader().unwrap())
        .unwrap();
    d
}

fn brief(d: &test_daemon::TestDaemon, request_id: &str, source: StartSource) -> serde_json::Value {
    let request = crate::test_daemon::Call::new(
        "rows",
        serde_json::json!({"steps":[{"verb":"brief", "cwd":"/home/op/proj", "for":"claude-code:newcomer", "source":source}]}),
    ).id(request_id).channel(command_surface::Via::Hook);
    match crate::test_answers::step(request.answer(&d.daemon)) {
        crate::protocol::line::StepAnswer::Brief(reply) => serde_json::to_value(reply).unwrap(),
        other => panic!("expected a directory brief: {other:?}"),
    }
}

/// Holds the writer in a turn: a write with this request ID waits at its
/// dispatch until the returned guard is released.
fn hold_writer(
    d: &test_daemon::TestDaemon,
    id: &'static str,
) -> (
    polylogue_store::writer::DispatchPause,
    std::thread::JoinHandle<()>,
) {
    let writer = &d.daemon.writer();
    let pause =
        writer.pause_user_dispatch_for_test(id, polylogue_store::writer::DispatchStage::Owned);
    let daemon = std::sync::Arc::clone(&d.daemon);
    let held = std::thread::spawn(move || {
        crate::test_answers::ok(
            crate::test_daemon::Call::new(
                "set",
                serde_json::json!({"key":"drive.client_id","value":"synthetic-client"}),
            )
            .id(id)
            .answer(&daemon),
        );
    });
    pause.wait().unwrap();
    (pause, held)
}

#[test]
fn a_brief_and_its_receipt_answer_while_the_writer_is_held_and_commit_after() {
    let d = daemon_with_a_project();
    let (pause, held) = hold_writer(&d, "held-writer-turn");
    let id = polylogue_store::user_writes::new_request_id();
    let answer = brief(&d, &id, StartSource::Startup);
    let id = format!("{id}-1");
    assert_eq!(answer["delivery"], id.as_str());
    assert!(
        answer["prepared"]["text"]
            .as_str()
            .unwrap()
            .contains("plan the otter release"),
        "{answer}"
    );
    delivered(&d, &answer);
    let recorded = |d: &test_daemon::TestDaemon| {
        d.daemon
            .reads
            .reader()
            .unwrap()
            .delivery(&id)
            .unwrap()
            .is_some()
    };
    assert!(!recorded(&d), "the receipt waited for the held writer turn");
    pause.release();
    held.join().unwrap();
    after_queued_writes(&d);
    assert!(recorded(&d));
}

#[test]
fn a_compaction_brief_right_after_a_startup_brief_reports_only_what_changed_since() {
    let d = daemon_with_a_project();
    // The startup brief's receipt is still queued when the compaction brief
    // is prepared.
    let (pause, held) = hold_writer(&d, "held-before-compaction");
    let startup = brief(
        &d,
        &polylogue_store::user_writes::new_request_id(),
        StartSource::Startup,
    );
    let text = startup["prepared"]["text"].as_str().unwrap();
    assert!(text.contains("Recent sessions here"), "{text}");
    assert!(text.contains("claude-code:s9"), "{text}");
    // The hook hands over its receipt right after writing it.
    delivered(&d, &startup);
    let compact = brief(
        &d,
        &polylogue_store::user_writes::new_request_id(),
        StartSource::Compact,
    );
    let text = compact["prepared"]["text"].as_str().unwrap();
    assert!(text.contains("Changes since your last brief at"), "{text}");
    assert!(!text.contains("claude-code:s9"), "{text}");
    assert!(text.contains("Nothing changed."), "{text}");
    assert!(text.contains(&crate::manual::text()), "{text}");
    assert_eq!(compact["prepared"]["refs"], serde_json::json!([]));
    assert_eq!(compact["prepared"]["left_out"], serde_json::json!([]));
    // The protected compaction manual is still handed over without a delta.
    assert_eq!(compact["prepared"]["empty"], false, "{text}");
    pause.release();
    held.join().unwrap();
}

#[test]
fn a_receipt_sent_while_the_writer_queue_is_full_commits_once_later() {
    use polylogue_model::user::UserWrite;
    use polylogue_store::writer::SubmitOutcome;
    use std::time::{Duration, Instant};
    let d = daemon_with_a_project();
    let (pause, held) = hold_writer(&d, "held-with-a-full-queue");
    let writes = &d.daemon.writer();
    let invocation = d
        .daemon
        .invocation(&polylogue_model::authorship::Authorship {
            author: polylogue_model::Author::Operator,
            via: polylogue_model::authorship::Channel::Cli,
        });
    let mut filling = Vec::new();
    loop {
        let keep = invocation.request(
            polylogue_store::user_writes::new_request_id(),
            UserWrite::Save(Box::new(polylogue_model::user::Save {
                name: None,
                query: "sessions".into(),
                rows_json: "{\"unit\":\"sessions\",\"columns\":[],\"rows\":[]}".into(),
                read_position: "{}".into(),
                denominator: None,
                watch: None,
                outcomes: None,
            })),
        );
        match writes
            .archive()
            .try_submit(polylogue_store::writer::CheckedRequest {
                request: keep,
                scope: None,
                preparation: None,
                parent: None,
            })
            .unwrap()
        {
            SubmitOutcome::Committing(committed) => filling.push(committed),
            SubmitOutcome::Full(..) => break,
        }
        assert!(filling.len() < 10_000, "the writer's queue never filled");
    }
    let id = polylogue_store::user_writes::new_request_id();
    // The brief and its receipt answer while the writer is paused and its
    // queue full.
    let answer = brief(&d, &id, StartSource::Startup);
    let id = format!("{id}-1");
    assert_eq!(answer["delivery"], id.as_str());
    delivered(&d, &answer);
    pause.release();
    held.join().unwrap();
    for committed in filling {
        committed.recv().unwrap().unwrap();
    }
    let recorded = || {
        d.daemon
            .reads
            .reader()
            .unwrap()
            .delivery(&id)
            .unwrap()
            .map(|(row, _)| row.events)
    };
    let until = Instant::now() + Duration::from_secs(20);
    let events = loop {
        match recorded() {
            Some(events) => break events,
            None => {
                assert!(
                    Instant::now() < until,
                    "the waiting receipt never committed"
                );
                std::thread::sleep(Duration::from_millis(10));
            }
        }
    };
    assert_eq!(events, ["delivered"]);
    assert_eq!(deliveries(&d), 1);
}

/// An operator lesson about the brief's directory, written now.
fn lesson(d: &test_daemon::TestDaemon, text: &str) {
    crate::test_answers::step(
        crate::test_daemon::Call::new("rows", serde_json::json!({"selection":"cwd:/home/op/proj", "steps":[{"verb":"note","as":"lesson","text":text}]}))
            .authorship(polylogue_model::authorship::Authorship { author: polylogue_model::Author::Operator, via: polylogue_model::authorship::Channel::Cli })
            .answer(&d.daemon),
    );
}

/// A delivery of `event` a hook wrote to the brief's session.
fn other_delivery(d: &test_daemon::TestDaemon, event: polylogue_model::DeliveryEvent) -> String {
    use polylogue_model::user::{Delivery, UserWrite};
    let id = polylogue_store::user_writes::new_request_id();
    let invocation =
        d.daemon
            .invocation(&polylogue_reading::operation::Context::worker_authorship(
                "deliveries-test",
            ));
    crate::daemon::service::acts::author(
        &d.daemon,
        &invocation,
        id.clone(),
        UserWrite::Delivered(Delivery {
            recipient_kind: "session".into(),
            recipient_id: Some("claude-code:newcomer".into()),
            sender: polylogue_model::DeliverySender::Hook,
            event,
            cwd: None,
            text: "handed over".into(),
            refs: vec![],
            left_out: vec![],
            read_position: None,
            channel: None,
            control: None,
        }),
    )
    .unwrap();
    id
}

#[test]
fn a_note_can_reply_to_a_first_turn_delivery() {
    let d = test_daemon::start("delivery reply");
    let id = other_delivery(&d, polylogue_model::DeliveryEvent::FirstTurn);
    let target = format!("delivery:{id}");
    let note = |role: &str| {
        crate::test_daemon::Call::new(
            "rows",
            serde_json::json!({
                "selection": "page:fixture",
                "steps": [{"verb": "note", "text": "Acknowledged", (role): [target]}],
            }),
        )
        .by_operator()
        .answer(&d.daemon)
    };
    crate::test_answers::step(note("replies_to"));
    let list = |reference: &str| {
        crate::test_answers::listing(
            crate::test_daemon::Call::new(
                "rows",
                serde_json::json!({
                    "selection": format!("annotations where links_to:{reference}")
                }),
            )
            .answer(&d.daemon),
        )
        .value()
        .unwrap()["count"]
            .clone()
    };
    assert_eq!(list(&target), 1);
    assert_eq!(list("delivery:unrelated"), 0);
    assert!(
        crate::test_answers::refusal(note("supports"))
            .message
            .contains("cannot name")
    );
}

#[test]
fn takeover_delivery_does_not_move_the_changes_since_point() {
    let d = daemon_with_a_project();
    let startup = brief(
        &d,
        &polylogue_store::user_writes::new_request_id(),
        StartSource::Startup,
    );
    delivered(&d, &startup);
    after_queued_writes(&d);
    lesson(&d, "the otter release needs a signed tag");
    // A pasted takeover reaches the session later.
    other_delivery(&d, polylogue_model::DeliveryEvent::SessionBrief);
    let resume = brief(
        &d,
        &polylogue_store::user_writes::new_request_id(),
        StartSource::Resume,
    );
    let text = resume["prepared"]["text"].as_str().unwrap();
    assert!(text.contains("Changes since your last brief at"), "{text}");
    assert!(
        text.contains("the otter release needs a signed tag"),
        "{text}"
    );
}

#[test]
fn undelivered_brief_does_not_move_the_changes_since_point() {
    let d = daemon_with_a_project();
    let startup = brief(
        &d,
        &polylogue_store::user_writes::new_request_id(),
        StartSource::Startup,
    );
    delivered(&d, &startup);
    after_queued_writes(&d);
    lesson(&d, "the otter release needs a signed tag");
    // A second brief that never reached the harness leaves no row.
    brief(
        &d,
        &polylogue_store::user_writes::new_request_id(),
        StartSource::Startup,
    );
    after_queued_writes(&d);
    assert_eq!(deliveries(&d), 1);
    let resume = brief(
        &d,
        &polylogue_store::user_writes::new_request_id(),
        StartSource::Resume,
    );
    let text = resume["prepared"]["text"].as_str().unwrap();
    assert!(text.contains("Changes since your last brief at"), "{text}");
    assert!(
        text.contains("the otter release needs a signed tag"),
        "{text}"
    );
}

#[test]
fn a_pending_brief_does_not_hide_a_note_committed_after_it_was_prepared() {
    use polylogue_model::annotation::{AnnotationKind, LinkRole, NewAnnotation, NewAnnotationLink};
    use polylogue_store::fault::{self, Action};
    use polylogue_store::writer::{DispatchStage, SubmitOutcome};
    let d = daemon_with_a_project();
    let at = polylogue_model::Timestamp::from_unix_ms(1_800_000_000_000).unwrap();
    let brief = |request_id: &str, source: StartSource| {
        let request = crate::test_daemon::Call::new(
            "rows",
            serde_json::json!({"steps":[{"verb":"brief", "cwd":"/home/op/proj", "for":"claude-code:newcomer", "source":source}]}),
        ).id(request_id).channel(command_surface::Via::Hook).at(at);
        match crate::test_answers::step(request.answer(&d.daemon)) {
            crate::protocol::line::StepAnswer::Brief(reply) => serde_json::to_value(reply).unwrap(),
            other => panic!("expected a directory brief: {other:?}"),
        }
    };
    let (pause, held) = hold_writer(&d, "held-before-note");
    let writer = &d.daemon.writer();
    let invocation = d
        .daemon
        .invocation(&polylogue_model::authorship::Authorship {
            author: polylogue_model::Author::Operator,
            via: polylogue_model::authorship::Channel::Cli,
        });
    let note = invocation.request(
        "note-before-delivery".into(),
        UserWrite::Assert {
            annotations: vec![NewAnnotation {
                kind: AnnotationKind::Lesson,
                key: None,
                value: Some(serde_json::json!("the otter release needs release notes")),
                valid_until: None,
                links: vec![NewAnnotationLink {
                    role: LinkRole::About,
                    reference: polylogue_model::Reference::Cwd("/home/op/proj".into()),
                }],
            }],
        },
    );
    let SubmitOutcome::Committing(note) = writer.archive().try_submit(note).unwrap() else {
        panic!("the note fits in the writer queue");
    };
    // The receipt is written under the delivery's own ID.
    let delivery_pause =
        writer.pause_user_dispatch_for_test("brief-before-note-commit-1", DispatchStage::Owned);
    let startup = brief("brief-before-note-commit", StartSource::Startup);
    assert!(
        !startup["prepared"]["text"]
            .as_str()
            .unwrap()
            .contains("the otter release needs release notes")
    );
    delivered(&d, &startup);
    // Hold the optional directory scope refresh as well. Neither this lock
    // nor the held writer may hide the authored note or its queued receipt.
    fault::arm("scope_index.apply", "", Action::Hold, 0, 1);
    let observed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        pause.release();
        delivery_pause.wait().unwrap();
        let note = note.recv().unwrap().unwrap();
        fault::wait_held();
        let resume = brief("brief-after-note-commit", StartSource::Resume);
        delivered(&d, &resume);
        let compact = brief("brief-after-delivered-resume", StartSource::Compact);
        (note.position.authored, resume, compact)
    }));
    fault::release();
    delivery_pause.release();
    held.join().unwrap();
    let (note_position, resume, compact) = observed.unwrap();
    let recorded_through = |reply: &serde_json::Value| {
        reply["record"]["read_position"]["authored"]
            .as_u64()
            .unwrap()
    };
    assert!(recorded_through(&startup) < note_position);
    assert!(recorded_through(&resume) >= note_position);
    let compact_text = compact["prepared"]["text"].as_str().unwrap();
    assert!(
        compact_text.contains("Changes since your last brief at"),
        "{compact_text}"
    );
    assert!(
        !compact_text.contains("the otter release needs release notes"),
        "{compact_text}"
    );
    assert_eq!(compact["prepared"]["refs"], serde_json::json!([]));
    assert_eq!(
        compact["prepared"]["left_out"],
        serde_json::json!([{
            "item": "live sessions, open Beads, recent sessions",
            "reason": "not available (scope index has not loaded); check `polylogue status`",
        }])
    );
    let text = resume["prepared"]["text"].as_str().unwrap();
    assert!(
        text.contains("the otter release needs release notes"),
        "{text}"
    );
}

/// A brief prepared before a note committed, whose receipt commits after
/// the note, counts from the read it was prepared at: the next brief still
/// carries the note once both rows are committed.
#[test]
fn a_committed_brief_does_not_hide_a_note_committed_after_it_was_prepared() {
    use polylogue_model::annotation::{AnnotationKind, LinkRole, NewAnnotation, NewAnnotationLink};
    use polylogue_store::writer::{DispatchStage, SubmitOutcome};
    let d = daemon_with_a_project();
    let at = polylogue_model::Timestamp::from_unix_ms(1_800_000_000_000).unwrap();
    let brief = |request_id: &str, source: StartSource| {
        let request = crate::test_daemon::Call::new(
            "rows",
            serde_json::json!({"steps":[{"verb":"brief", "cwd":"/home/op/proj", "for":"claude-code:newcomer", "source":source}]}),
        ).id(request_id).channel(command_surface::Via::Hook).at(at);
        match crate::test_answers::step(request.answer(&d.daemon)) {
            crate::protocol::line::StepAnswer::Brief(reply) => serde_json::to_value(reply).unwrap(),
            other => panic!("expected a directory brief: {other:?}"),
        }
    };
    let (pause, held) = hold_writer(&d, "held-before-committed-note");
    let writer = &d.daemon.writer();
    let invocation = d
        .daemon
        .invocation(&polylogue_model::authorship::Authorship {
            author: polylogue_model::Author::Operator,
            via: polylogue_model::authorship::Channel::Cli,
        });
    let note = invocation.request(
        "note-before-committed-delivery".into(),
        UserWrite::Assert {
            annotations: vec![NewAnnotation {
                kind: AnnotationKind::Lesson,
                key: None,
                value: Some(serde_json::json!("the otter release needs a changelog")),
                valid_until: None,
                links: vec![NewAnnotationLink {
                    role: LinkRole::About,
                    reference: polylogue_model::Reference::Cwd("/home/op/proj".into()),
                }],
            }],
        },
    );
    let SubmitOutcome::Committing(note) = writer.archive().try_submit(note).unwrap() else {
        panic!("the note fits in the writer queue");
    };
    let delivery_pause =
        writer.pause_user_dispatch_for_test("brief-before-committed-note-1", DispatchStage::Owned);
    let startup = brief("brief-before-committed-note", StartSource::Startup);
    let delivery = startup["delivery"].as_str().unwrap().to_owned();
    assert!(
        !startup["prepared"]["text"]
            .as_str()
            .unwrap()
            .contains("the otter release needs a changelog")
    );
    delivered(&d, &startup);
    pause.release();
    delivery_pause.wait().unwrap();
    let note = note.recv().unwrap().unwrap();
    delivery_pause.release();
    held.join().unwrap();
    after_queued_writes(&d);
    assert!(writer.archive().pending_deliveries().is_empty());

    let reader = d.daemon.reads.reader().unwrap();
    let row = reader
        .deliveries_to("claude-code:newcomer")
        .unwrap()
        .into_iter()
        .find(|row| row.id == delivery)
        .expect("the brief's delivery is committed");
    let prepared = row
        .read_position
        .expect("the brief records its read")
        .authored;
    let note = i64::try_from(note.position.authored).unwrap();
    // The note committed between the brief's read and its receipt's commit.
    assert!(
        prepared < note && note < row.seq,
        "{prepared} {note} {}",
        row.seq
    );
    drop(reader);

    let resume = brief("brief-after-committed-note", StartSource::Resume);
    let text = resume["prepared"]["text"].as_str().unwrap();
    assert!(
        text.contains("the otter release needs a changelog"),
        "{text}"
    );
}

#[test]
fn a_queued_receipt_makes_its_brief_the_start_of_the_next_delta() {
    let d = daemon_with_a_project();
    lesson(&d, "the otter release needs a signed tag");
    let startup = brief(&d, "queued-receipt-start", StartSource::Startup);
    lesson(&d, "the otter release also needs release notes");
    let (pause, held) = hold_writer(&d, "held-before-receipt");
    delivered(&d, &startup);
    let resume = brief(&d, "queued-receipt-resume", StartSource::Resume);
    let text = resume["prepared"]["text"].as_str().unwrap();
    assert!(text.contains("Changes since your last brief at"), "{text}");
    assert!(
        text.contains("the otter release also needs release notes"),
        "{text}"
    );
    assert!(
        !text.contains("the otter release needs a signed tag"),
        "{text}"
    );
    pause.release();
    held.join().unwrap();
}

#[test]
fn a_receipt_sent_while_the_writer_is_busy_is_committed_by_the_stop_and_read_by_the_next_brief() {
    use polylogue_store::writer::SubmitOutcome;
    let mut d = daemon_with_a_project();
    lesson(&d, "the otter release needs a signed tag");
    let (pause, held) = hold_writer(&d, "busy-delivery-writer");
    let writes = &d.daemon.writer();
    let invocation =
        d.daemon
            .invocation(&polylogue_reading::operation::Context::worker_authorship(
                "delivery-test",
            ));
    let repeated = invocation.request(
        "busy-delivery-fill".into(),
        UserWrite::SetSetting {
            key: "drive.client_id".into(),
            value: "synthetic-client".into(),
            machine: None,
        },
    );
    while matches!(
        writes.archive().try_submit(repeated.clone()).unwrap(),
        SubmitOutcome::Committing(_)
    ) {}
    let startup = brief(&d, "busy-delivery-start", StartSource::Startup);
    assert!(
        startup["prepared"]["text"]
            .as_str()
            .unwrap()
            .contains("the otter release needs a signed tag")
    );
    let delivery = startup["delivery"].as_str().unwrap().to_owned();
    delivered(&d, &startup);
    let status = crate::test_answers::ok(
        crate::test_daemon::Call::new("status", serde_json::json!({})).answer(&d.daemon),
    );
    assert_eq!(status["pending_writes"]["delivery_outcomes"], 1);
    let compact = brief(&d, "busy-delivery-compact", StartSource::Compact);
    assert!(
        compact["prepared"]["text"]
            .as_str()
            .unwrap()
            .contains("Nothing changed.")
    );
    assert_eq!(compact["prepared"]["refs"], serde_json::json!([]));
    assert_eq!(compact["prepared"]["left_out"], serde_json::json!([]));
    // Release the writer only once shutdown has cancelled normal reads.
    let stop = d.daemon.archive.stop().clone();
    let pause = std::sync::Mutex::new(Some(pause));
    let release = stop.on_cancel(move || {
        if let Some(pause) = pause.lock().unwrap().take() {
            pause.release();
        }
    });
    d.restart_after_stop(|| {});
    drop(release);
    held.join().unwrap();
    let (row, body) = d
        .daemon
        .reads
        .reader()
        .unwrap()
        .delivery(&delivery)
        .unwrap()
        .unwrap();
    assert_eq!(row.events, ["delivered"]);
    assert_eq!(body, startup["prepared"]["text"].as_str().unwrap());
    // The restarted daemon goes on committing index rows (its first pass,
    // its stage records), so its scope index can be newer than the brief's
    // read; the brief then leaves the scope rows out with that reason
    // (agent-context.md, scope index). The delta from the committed
    // receipt is what this checks, and nothing else may be left out.
    d.wait_for(|_| true);
    let resume = brief(&d, "busy-delivery-resume", StartSource::Resume);
    assert_eq!(resume["prepared"]["refs"], serde_json::json!([]));
    let scope_newer = serde_json::json!({
        "item": "live sessions, open Beads, recent sessions",
        "reason": "the scope index is newer than this brief's read. Check `polylogue status`.",
    });
    let left_out = resume["prepared"]["left_out"].as_array().unwrap();
    assert!(
        left_out.iter().all(|entry| *entry == scope_newer),
        "{left_out:?}"
    );
    assert!(
        resume["prepared"]["text"]
            .as_str()
            .unwrap()
            .contains("Nothing changed.")
    );
    let status = crate::test_answers::ok(
        crate::test_daemon::Call::new("status", serde_json::json!({})).answer(&d.daemon),
    );
    assert_eq!(status["pending_writes"]["delivery_outcomes"], 0);
}
