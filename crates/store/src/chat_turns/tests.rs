use super::*;
use crate::{Archive, ReadPool, Writer};
use polylogue_model::chat::{CHAT_CLAIM_MS, ChatBinding, ChatFailure};
use polylogue_model::user::Delivery;
use polylogue_model::{DeliveryOutcome, DeliverySender};
use serde_json::json;

fn setup() -> (
    tempfile::TempDir,
    Archive,
    crate::ArchiveLock,
    Writer,
    ReadPool,
) {
    let dir = tempfile::tempdir().unwrap();
    let (archive, lock) = Archive::open_or_create(dir.path()).unwrap();
    let writer = Writer::start(&archive).unwrap();
    let reads = ReadPool::open(&archive).unwrap();
    write(&writer, setting("on")).unwrap();
    (dir, archive, lock, writer, reads)
}

fn write(writer: &Writer, write: UserWrite) -> Result<polylogue_model::user::UserOutcome> {
    writer
        .archive()
        .user(crate::fixture::authored::operator_request(
            crate::user_writes::new_request_id(),
            write,
        ))
}

/// A turn with this text, into `conversation` or a new one. A submit is held.
fn turn_with(text: &str, conversation: Option<&str>, submit: bool, held: bool) -> UserWrite {
    UserWrite::Deliver(Delivery {
        recipient_kind: "session".into(),
        recipient_id: conversation.map(|id| format!("chatgpt:{id}")),
        sender: DeliverySender::Act,
        event: match conversation {
            Some(_) => polylogue_model::DeliveryEvent::Message,
            None => polylogue_model::DeliveryEvent::FirstTurn,
        },
        cwd: None,
        text: text.into(),
        refs: Vec::new(),
        left_out: Vec::new(),
        read_position: None,
        channel: Some(Channel::Browser),
        control: None,
        chat: Some(Box::new(ChatTurn {
            provider: "chatgpt".into(),
            conversation: conversation.map(str::to_owned),
            project: None,
            model: None,
            effort: None,
            submit,
            needs_approval: held,
            attachments: Vec::new(),
        })),
    })
}

/// Queues `turn` as the delivery `id`.
fn queue(
    writer: &Writer,
    id: &str,
    at: i64,
    turn: UserWrite,
) -> Result<polylogue_model::user::UserOutcome> {
    let mut request = crate::fixture::authored::operator_request(id.into(), turn);
    request.at = polylogue_model::Timestamp::from_unix_ms(at).unwrap();
    writer.archive().user(request)
}

fn draft_turn(text: &str) -> UserWrite {
    turn_with(text, None, false, false)
}
fn held_submit(text: &str) -> UserWrite {
    turn_with(text, None, true, true)
}

fn setting(value: &str) -> UserWrite {
    UserWrite::SetSetting {
        key: "browser.actions".into(),
        value: value.into(),
        machine: None,
    }
}

fn claim(generation: &str) -> ChatClaim {
    ChatClaim {
        generation: generation.into(),
        by: "profile".into(),
    }
}

fn take(writer: &Writer, generation: &str, at: i64) -> Result<polylogue_model::user::UserOutcome> {
    let mut request = crate::fixture::authored::operator_request(
        generation.into(),
        UserWrite::ChatClaim {
            by: "profile".into(),
        },
    );
    request.at = polylogue_model::Timestamp::from_unix_ms(at).unwrap();
    writer.archive().user(request)
}

fn binding() -> ChatBinding {
    ChatBinding {
        tab: 12,
        document: "document".into(),
        scope: "workspace".into(),
    }
}

fn begin() -> ChatUpdate {
    ChatUpdate::BeginSubmit { binding: binding() }
}
fn draft() -> ChatUpdate {
    ChatUpdate::Drafted {
        url: "https://chatgpt.com/".into(),
        model: None,
        effort: None,
        project: None,
        attachment_count: 0,
    }
}
fn observation(conversation: &str) -> Vec<u8> {
    json!({
        "capture_id": "profile:run",
        "schema_version": 2,
        "provenance": {"scope": "workspace"},
        "session": {"provider":"chatgpt","provider_session_id":conversation},
        "raw_provider_payload":{"conversation_id":conversation,"current_node":"new-turn","title":"sample",
            "mapping":{"new-turn":{"message":{"id":"new-turn","author":{"role":"user"},
                "content":{"parts":["key"]}}}}}
    })
    .to_string()
    .into_bytes()
}

fn submitted(conversation: &str) -> ChatUpdate {
    use polylogue_model::capture_log::{HEADER_LEN, MAGIC, Receipt};
    let bytes = observation(conversation);
    let start = (MAGIC.len() + HEADER_LEN) as u64;
    ChatUpdate::Submitted {
        binding: binding(),
        conversation: conversation.into(),
        turn: "new-turn".into(),
        capture: Box::new(Receipt {
            provider: "chatgpt".into(),
            conversation: conversation.into(),
            input: polylogue_sources::browser_capture::capture_log_path("chatgpt", conversation),
            start,
            end: start + bytes.len() as u64,
            digest: blake3::hash(&bytes).to_hex().to_string(),
            observation_id: "profile:run".into(),
        }),
        evidence: json!({"current_node": "new-turn"}),
    }
}

fn report(id: &str, claim: ChatClaim, update: ChatUpdate) -> UserWrite {
    UserWrite::ChatUpdate {
        delivery: id.into(),
        claim,
        update: Box::new(update),
    }
}

#[test]
fn a_committed_send_cannot_be_reclaimed_after_the_clock_steps_back() {
    for sending_at in [1_000, 999] {
        let (_dir, _archive, _lock, writer, reads) = setup();
        queue(
            &writer,
            "send",
            0,
            turn_with("send once", None, true, false),
        )
        .unwrap();
        take(&writer, "z-claim", 1_000).unwrap();
        let mut grant = crate::fixture::authored::operator_request(
            "a-send".into(),
            report("send", claim("z-claim"), begin()),
        );
        grant.at = polylogue_model::Timestamp::from_unix_ms(sending_at).unwrap();
        assert!(!writer.archive().user(grant.clone()).unwrap().repeat);
        assert!(writer.archive().user(grant).unwrap().repeat);
        let expired = 1_000 + CHAT_CLAIM_MS + 1;
        assert!(matches!(
            take(&writer, "next", expired),
            Err(StoreError::NotFound(_))
        ));
        let action = reads.reader().unwrap().chat_turn("send").unwrap().unwrap();
        assert_eq!(
            action.chat_status(expired),
            (ChatStatus::OutcomeUnknown, None)
        );
        assert_eq!(action.outcome(), Some(DeliveryOutcome::Unknown));
        assert_eq!(action.events.len(), 2);
    }
}

#[test]
fn one_turn_is_out_at_a_time_and_a_resent_request_is_the_same_turn() {
    let (_dir, _archive, _lock, writer, reads) = setup();
    let first = queue(&writer, "a1", 0, draft_turn("k1")).unwrap();
    assert_eq!((first.id.as_str(), first.repeat), ("a1", false));
    let again = queue(&writer, "a1", 5, draft_turn("k1")).unwrap();
    assert_eq!((again.id.as_str(), again.repeat), ("a1", true));
    assert!(matches!(
        queue(&writer, "a1", 5, draft_turn("other content")),
        Err(StoreError::Conflict(_))
    ));
    queue(&writer, "a2", 1, draft_turn("k2")).unwrap();

    assert_eq!(take(&writer, "run", 1).unwrap().id, "a1");
    assert!(matches!(
        take(&writer, "other", 1),
        Err(StoreError::NotFound(_))
    ));
    let mut wrong = claim("run");
    wrong.by = "tab-2".into();
    assert!(matches!(
        write(&writer, report("a1", wrong, ChatUpdate::Renew {})),
        Err(StoreError::ChatAction("not_the_claimant"))
    ));
    for update in [begin(), submitted("conversation")] {
        assert!(matches!(
            write(&writer, report("a1", claim("run"), update)),
            Err(StoreError::ChatAction("stage_only_action_cannot_submit"))
        ));
    }
    write(&writer, report("a1", claim("run"), draft())).unwrap();
    assert_eq!(
        write(&writer, UserWrite::ChatClaim { by: "tab-2".into() })
            .unwrap()
            .id,
        "a2"
    );
    let r = reads.reader().unwrap();
    let a1 = r.chat_turn("a1").unwrap().unwrap();
    assert_eq!(a1.chat_status(i64::MAX / 2).0, ChatStatus::Drafted);
}

#[test]
fn a_held_submit_waits_for_the_operator() {
    let (_dir, _archive, _lock, writer, reads) = setup();
    queue(&writer, "a1", 0, held_submit("k1")).unwrap();
    assert!(matches!(
        write(&writer, UserWrite::ChatClaim { by: "tab".into() }),
        Err(StoreError::NotFound(_))
    ));
    let decide = |approve| {
        write(
            &writer,
            UserWrite::ChatDecide {
                delivery: "a1".into(),
                approve,
                by: "operator".into(),
                detail: None,
            },
        )
    };
    decide(true).unwrap();
    assert!(matches!(
        decide(false),
        Err(StoreError::Failed(failure)) if failure.code == polylogue_model::Code::Conflict
    ));
    assert_eq!(
        write(&writer, UserWrite::ChatClaim { by: "tab".into() })
            .unwrap()
            .id,
        "a1"
    );
    let r = reads.reader().unwrap();
    let turn = r.chat_turn("a1").unwrap().unwrap();
    let steps: Vec<_> = turn.chat_steps().map(|(_, step)| step.step).collect();
    assert_eq!(steps, [Kind::Approved, Kind::Claimed]);
}

fn write_at(
    writer: &Writer,
    at: i64,
    write: UserWrite,
) -> Result<polylogue_model::user::UserOutcome> {
    let mut request =
        crate::fixture::authored::operator_request(crate::user_writes::new_request_id(), write);
    request.at = polylogue_model::Timestamp::from_unix_ms(at).unwrap();
    writer.archive().user(request)
}

#[test]
fn expired_preparation_can_be_reclaimed_even_by_the_same_profile_but_old_reports_cannot() {
    let (_dir, _archive, _lock, writer, reads) = setup();
    queue(&writer, "draft", 0, draft_turn("draft")).unwrap();
    take(&writer, "before", 1).unwrap();
    let at = CHAT_CLAIM_MS + 2;
    assert_eq!(take(&writer, "after", at).unwrap().id, "draft");
    assert!(take(&writer, "before", at).unwrap().repeat);
    for update in [
        ChatUpdate::Renew {},
        begin(),
        draft(),
        submitted("conversation"),
    ] {
        assert!(matches!(
            write_at(&writer, at, report("draft", claim("before"), update)),
            Err(StoreError::ChatAction("not_the_claimant"))
        ));
    }
    let blocked = ChatUpdate::FailedBeforeTransfer {
        reason: ChatFailure::ProviderWarning,
        detail: "warning".into(),
    };
    write_at(&writer, at, report("draft", claim("after"), blocked)).unwrap();
    let action = reads.reader().unwrap().chat_turn("draft").unwrap().unwrap();
    assert_eq!(action.chat_status(at), (ChatStatus::Blocked, None));
    assert_eq!(action.outcome(), None, "the operator can still release it");
    assert_eq!(action.events.len(), 3);
}

#[test]
fn submit_is_fenced_by_present_policy_actor_and_exact_claim_even_after_unknown() {
    use crate::user_writes::PreparationContext;
    use crate::writer::CheckedRequest;
    use polylogue_model::capture_log::{Header, MAGIC};

    for late in [false, true] {
        let (dir, _archive, _lock, writer, reads) = setup();
        let turn = turn_with("key", Some("conversation"), true, true);
        queue(&writer, "send", 0, turn).unwrap();
        write(
            &writer,
            UserWrite::ChatDecide {
                delivery: "send".into(),
                approve: true,
                by: "operator".into(),
                detail: None,
            },
        )
        .unwrap();
        take(&writer, "first", 1).unwrap();
        let at = CHAT_CLAIM_MS + 2;
        take(&writer, "run", at).unwrap();
        let send = |update| report("send", claim("run"), update);
        let apply = |update| write_at(&writer, at, send(update));
        assert!(matches!(
            write_at(&writer, at, report("send", claim("first"), begin())),
            Err(StoreError::ChatAction("not_the_claimant"))
        ));
        for update in [
            submitted("conversation"),
            draft(),
            ChatUpdate::OutcomeUnknown {
                detail: "before grant".into(),
            },
        ] {
            assert!(matches!(
                apply(update),
                Err(StoreError::ChatAction("not_the_claimant"))
            ));
        }
        let mut wrong = crate::fixture::authored::operator_request("spoof".into(), send(begin()));
        wrong.authorship.author = polylogue_model::Author::Agent(None);
        wrong.at = polylogue_model::Timestamp::from_unix_ms(at).unwrap();
        assert!(matches!(
            writer.archive().user(wrong),
            Err(StoreError::ChatAction("not_the_claimant"))
        ));
        write(&writer, setting("off")).unwrap();
        assert!(matches!(
            apply(begin()),
            Err(StoreError::ChatAction("browser_actions_off"))
        ));
        write(&writer, setting("on")).unwrap();
        apply(begin()).unwrap();
        for update in [
            begin(),
            ChatUpdate::Renew {},
            draft(),
            ChatUpdate::FailedBeforeTransfer {
                reason: ChatFailure::Failed,
                detail: "lost".into(),
            },
        ] {
            assert!(matches!(
                apply(update),
                Err(StoreError::ChatAction("not_the_claimant"))
            ));
        }
        if late {
            apply(ChatUpdate::OutcomeUnknown {
                detail: "page closed".into(),
            })
            .unwrap();
        }
        let when = if late { at + CHAT_CLAIM_MS + 1 } else { at };
        assert!(matches!(
            take(&writer, "again", when),
            Err(StoreError::NotFound(_))
        ));
        queue(&writer, "next", when, draft_turn("next")).unwrap();
        if late {
            assert_eq!(take(&writer, "next-run", when).unwrap().id, "next");
        }
        write(&writer, setting("off")).unwrap();
        let spool = dir.path().join("browser-capture");
        let prepare = |update| {
            let mut request =
                crate::fixture::authored::operator_request("confirmation".into(), send(update));
            request.at = polylogue_model::Timestamp::from_unix_ms(when).unwrap();
            let preparation = PreparationContext::for_submission(&spool, &request).unwrap();
            CheckedRequest {
                request,
                preparation,
                scope: None,
                parent: None,
            }
        };
        let confirm = |update| writer.archive().user(prepare(update));
        let valid = submitted("conversation");
        // Every field matches the future frame, but it has not arrived.
        assert!(matches!(
            confirm(valid.clone()),
            Err(StoreError::ChatAction("submission_receipt_required"))
        ));
        let path = spool.join(polylogue_sources::browser_capture::capture_log_path(
            "chatgpt",
            "conversation",
        ));
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let bytes = observation("conversation");
        let mut log = MAGIC.to_vec();
        log.extend(Header::of(&bytes).encode());
        log.extend(bytes);
        // A matching header does not prove storage of the named bytes.
        let mut damaged = log.clone();
        let offset = damaged.windows(6).position(|w| w == b"sample").unwrap();
        damaged[offset] = b'S';
        std::fs::write(&path, damaged).unwrap();
        assert!(matches!(
            confirm(valid.clone()),
            Err(StoreError::ChatAction("submission_receipt_required"))
        ));
        std::fs::write(&path, &log).unwrap();
        // The serialized request alone never authorizes an event.
        let request = prepare(valid.clone()).request;
        assert!(matches!(
            writer.archive().user(request.clone()),
            Err(StoreError::ChatAction("submission_receipt_required"))
        ));
        let mut switched = prepare(valid.clone());
        let UserWrite::ChatUpdate { update, .. } = &mut switched.request.write else {
            unreachable!()
        };
        let ChatUpdate::Submitted { evidence, .. } = update.as_mut() else {
            unreachable!()
        };
        *evidence = json!({"current_node":"other"});
        assert!(matches!(
            writer.archive().user(switched),
            Err(StoreError::ChatAction("submission_receipt_required"))
        ));
        assert!(matches!(
            confirm(submitted("another")),
            Err(StoreError::ChatAction("submission_conversation_mismatch"))
        ));
        for field in [
            "scope",
            "document",
            "tab",
            "turn",
            "observation",
            "digest",
            "range",
            "input",
            "provider",
        ] {
            let mut update = submitted("conversation");
            let ChatUpdate::Submitted {
                binding,
                capture,
                turn,
                ..
            } = &mut update
            else {
                unreachable!()
            };
            match field {
                "scope" => binding.scope = "other".into(),
                "document" => binding.document = "other".into(),
                "tab" => binding.tab += 1,
                "turn" => *turn = "other".into(),
                "observation" => capture.observation_id = "profile:first".into(),
                "digest" => capture.digest = "ab".repeat(32),
                "range" => capture.end -= 1,
                "input" => capture.input = "other".into(),
                "provider" => capture.provider = "other".into(),
                _ => unreachable!(),
            }
            assert!(
                matches!(
                    confirm(update),
                    Err(StoreError::ChatAction(
                        "not_the_claimant" | "submission_receipt_required"
                    ))
                ),
                "{field}"
            );
        }
        assert!(!confirm(valid.clone()).unwrap().repeat);
        // A committed retry returns its original result, even after the
        // spool disappears. It still has to be the same authenticated write.
        std::fs::remove_file(&path).unwrap();
        assert!(confirm(valid.clone()).unwrap().repeat);
        for change_machine in [true, false] {
            let mut changed = request.clone();
            if change_machine {
                changed.machine = "another-machine".into();
            } else {
                changed.authorship.author = polylogue_model::Author::Agent(None);
            }
            assert!(matches!(
                writer.archive().user(changed),
                Err(StoreError::Conflict(_))
            ));
        }
        let action = reads.reader().unwrap().chat_turn("send").unwrap().unwrap();
        assert_eq!(action.chat_status(when), (ChatStatus::Submitted, None));
        assert_eq!(action.outcome(), Some(DeliveryOutcome::Delivered));
        let submitted: Vec<_> = action
            .chat_steps()
            .filter(|(_, step)| step.step == Kind::Submitted)
            .collect();
        assert_eq!(submitted.len(), 1);
        assert_eq!(submitted[0].1.receipt, Some(json!(valid)));
        assert!(matches!(
            write_at(&writer, when, send(valid)),
            Err(StoreError::ChatAction("action_finished"))
        ));
    }
}

#[test]
fn a_refusal_before_submission_pauses_until_the_operator_releases_it() {
    let (_dir, _archive, _lock, writer, reads) = setup();
    queue(&writer, "held", 0, held_submit("key")).unwrap();
    let decide = |approve| {
        write(
            &writer,
            UserWrite::ChatDecide {
                delivery: "held".into(),
                approve,
                by: "operator".into(),
                detail: Some("provider cleared".into()),
            },
        )
    };
    decide(true).unwrap();
    take(&writer, "first", 1).unwrap();
    write_at(
        &writer,
        2,
        report(
            "held",
            claim("first"),
            ChatUpdate::FailedBeforeTransfer {
                reason: ChatFailure::RateLimited,
                detail: "try again in an hour".into(),
            },
        ),
    )
    .unwrap();
    let status = || {
        let action = reads.reader().unwrap().chat_turn("held").unwrap().unwrap();
        let reason = action.events.last().and_then(|e| e.facts.detail.clone());
        (action.chat_status(3).0, reason)
    };
    assert_eq!(
        status(),
        (ChatStatus::Blocked, Some("try again in an hour".into()))
    );
    // Paused, not lost: no claim takes it, and the queue moves past it.
    assert!(matches!(
        take(&writer, "second", 3),
        Err(StoreError::NotFound(_))
    ));
    decide(true).unwrap();
    assert_eq!(status().0, ChatStatus::Queued);
    // The release keeps the earlier approval: the same action may submit.
    take(&writer, "run", 4).unwrap();
    write_at(&writer, 5, report("held", claim("run"), begin())).unwrap();
    write_at(
        &writer,
        6,
        report(
            "held",
            claim("run"),
            ChatUpdate::OutcomeUnknown {
                detail: "tab closed after the click".into(),
            },
        ),
    )
    .unwrap();
    // A possible submission is never released for another send.
    assert!(matches!(
        decide(true),
        Err(StoreError::Failed(failure)) if failure.code == polylogue_model::Code::Conflict
    ));
    assert!(matches!(
        take(&writer, "third", 7),
        Err(StoreError::NotFound(_))
    ));
}

#[test]
fn a_blocked_action_can_be_cancelled_instead() {
    let (_dir, _archive, _lock, writer, reads) = setup();
    queue(&writer, "draft", 0, draft_turn("key")).unwrap();
    take(&writer, "run", 1).unwrap();
    write_at(
        &writer,
        2,
        report(
            "draft",
            claim("run"),
            ChatUpdate::FailedBeforeTransfer {
                reason: ChatFailure::AuthChallenge,
                detail: "signed out".into(),
            },
        ),
    )
    .unwrap();
    write(
        &writer,
        UserWrite::ChatDecide {
            delivery: "draft".into(),
            approve: false,
            by: "operator".into(),
            detail: None,
        },
    )
    .unwrap();
    let action = reads.reader().unwrap().chat_turn("draft").unwrap().unwrap();
    assert_eq!(action.chat_status(3).0, ChatStatus::Cancelled);
}

#[test]
fn a_final_refusal_is_retried_only_by_the_operators_answer_on_its_conversation() {
    let (_dir, _archive, _lock, writer, reads) = setup();
    let turn = turn_with("key", Some("conversation"), true, true);
    queue(&writer, "turn", 0, turn).unwrap();
    let session = polylogue_model::SessionId::parse("chatgpt:conversation").unwrap();
    let answer = |approve| {
        write(
            &writer,
            UserWrite::ChatDecideConversation {
                session: session.clone(),
                approve,
                by: "operator".into(),
                detail: None,
            },
        )
    };
    answer(true).unwrap();
    take(&writer, "first", 1).unwrap();
    write_at(
        &writer,
        2,
        report(
            "turn",
            claim("first"),
            ChatUpdate::FailedBeforeTransfer {
                reason: ChatFailure::ProviderDrift,
                detail: "composer not found".into(),
            },
        ),
    )
    .unwrap();
    let status = || {
        reads
            .reader()
            .unwrap()
            .chat_turn("turn")
            .unwrap()
            .unwrap()
            .chat_status(3)
            .0
    };
    assert_eq!(status(), ChatStatus::Failed);
    // Nothing takes a final refusal on its own.
    assert!(matches!(
        take(&writer, "again", 3),
        Err(StoreError::NotFound(_))
    ));
    answer(true).unwrap();
    assert_eq!(status(), ChatStatus::Queued);
    assert_eq!(take(&writer, "retry", 4).unwrap().id, "turn");
}

/// History from another archive may add what it recorded of a turn only to
/// its own copy: it cannot allow, claim or finish a turn accepted here.
#[test]
fn transferred_steps_never_change_a_turn_accepted_here() {
    let (_dir, _archive, _lock, writer, reads) = setup();
    queue(&writer, "shared", 0, held_submit("text")).unwrap();
    write(
        &writer,
        UserWrite::ChatDecide {
            delivery: "shared".into(),
            approve: true,
            by: "operator".into(),
            detail: None,
        },
    )
    .unwrap();
    let mut records = Vec::new();
    let reader = reads.reader().unwrap();
    reader
        .visit_authored(&mut |record| {
            records.push(record.clone());
            Ok(())
        })
        .unwrap();

    // The same turn, still held where the history arrives.
    let (_dir, _archive, _lock, held, held_reads) = setup();
    queue(&held, "shared", 0, held_submit("text")).unwrap();
    let approval = records
        .iter()
        .find(|record| matches!(record.request.write, UserWrite::ChatDecide { .. }))
        .unwrap();
    assert!(matches!(
        held.archive().restore_authored(approval.clone()),
        Err(StoreError::Conflict(_))
    ));
    let turn = held_reads.reader().unwrap().chat_turn("shared").unwrap();
    assert_eq!(turn.unwrap().chat_status(1).0, ChatStatus::AwaitingApproval);

    // An archive without the turn keeps the history and never runs it.
    let (_dir, _archive, _lock, other, other_reads) = setup();
    for record in records {
        if !matches!(record.request.write, UserWrite::SetSetting { .. }) {
            other.archive().restore_authored(record).unwrap();
        }
    }
    let turn = other_reads.reader().unwrap().chat_turn("shared").unwrap();
    assert_eq!(turn.unwrap().chat_status(1).0, ChatStatus::Queued);
    assert!(matches!(
        take(&other, "run", 1),
        Err(StoreError::NotFound(_))
    ));
}
