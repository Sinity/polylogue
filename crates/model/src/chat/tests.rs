use super::*;
use crate::authored::{DeliveryEvent, DeliveryFacts};
use crate::user::Delivery;
use crate::{DeliverySender, Timestamp};

fn turn(needs_approval: bool, steps: &[(ChatStepKind, &str, i64)]) -> DeliveryRecord {
    let step = |&(step, by, at): &(ChatStepKind, &str, i64)| DeliveryEvent {
        request: format!("{}-{by}-{at}", step.as_str()),
        at: Timestamp::from_unix_ms(at).unwrap(),
        facts: DeliveryFacts {
            outcome: step.outcome(),
            channel: Some(crate::live::channel::Channel::Browser),
            reason: None,
            detail: None,
            chat: Some(Box::new(ChatStep {
                step,
                by: by.into(),
                failure: (step == ChatStepKind::Refused).then_some(ChatFailure::RateLimited),
                receipt: None,
            })),
        },
    };
    DeliveryRecord {
        signal: None,
        id: "synthetic-turn".into(),
        prepared: Delivery {
            recipient_kind: "session".into(),
            recipient_id: None,
            sender: DeliverySender::Act,
            event: crate::DeliveryEvent::FirstTurn,
            cwd: None,
            text: "synthetic turn".into(),
            refs: Vec::new(),
            left_out: Vec::new(),
            read_position: None,
            channel: Some(crate::live::channel::Channel::Browser),
            control: None,
            chat: Some(Box::new(ChatTurn {
                provider: "chatgpt".into(),
                conversation: None,
                project: None,
                model: None,
                effort: None,
                submit: true,
                needs_approval,
                attachments: Vec::new(),
            })),
        },
        at: Timestamp::from_unix_ms(0).unwrap(),
        events: steps.iter().map(step).collect(),
    }
}

use ChatStepKind as K;

#[test]
fn a_begun_submission_is_uncertain_at_once_and_never_queued_again() {
    let record = turn(
        false,
        &[
            (K::Claimed, "tab-a", 0),
            (K::BeginSubmit, "tab-a", 1),
            (K::Renewed, "tab-a", 2),
        ],
    );
    // The delivery already says it may have arrived, before any claim ends.
    assert_eq!(record.outcome(), Some(DeliveryOutcome::Unknown));
    assert_eq!(
        record.chat_status(2 + CHAT_CLAIM_MS),
        (ChatStatus::Claimed, Some("tab-a"))
    );
    assert_eq!(
        record.chat_status(3 + CHAT_CLAIM_MS),
        (ChatStatus::OutcomeUnknown, None)
    );
    let taken_again = turn(
        false,
        &[
            (K::Claimed, "tab-a", 0),
            (K::BeginSubmit, "tab-a", 1),
            (K::Claimed, "tab-b", CHAT_CLAIM_MS + 2),
        ],
    );
    assert_eq!(
        taken_again.chat_status(CHAT_CLAIM_MS + 3),
        (ChatStatus::OutcomeUnknown, None)
    );
}

#[test]
fn only_the_live_claim_holder_can_begin_a_submission() {
    for stale in [
        (K::BeginSubmit, "tab-b", 1),
        (K::BeginSubmit, "tab-a", CHAT_CLAIM_MS + 1),
    ] {
        let record = turn(false, &[(K::Claimed, "tab-a", 0), stale]);
        assert_eq!(record.chat_status(1), (ChatStatus::Claimed, Some("tab-a")));
        assert_eq!(
            record.chat_status(CHAT_CLAIM_MS + 1),
            (ChatStatus::Queued, None)
        );
    }
}

#[test]
fn a_reported_end_stays_after_the_claim_expires() {
    use DeliveryOutcome::*;
    for (end, status, outcome) in [
        (K::Submitted, ChatStatus::Submitted, Some(Delivered)),
        (K::Drafted, ChatStatus::Drafted, Some(Delivered)),
        (K::OutcomeUnknown, ChatStatus::OutcomeUnknown, Some(Unknown)),
        (K::Refused, ChatStatus::Blocked, None),
        (K::Declined, ChatStatus::Cancelled, Some(NotSent)),
    ] {
        let record = turn(
            false,
            &[
                (K::Claimed, "tab-a", 0),
                (end, "tab-a", 2),
                (K::Claimed, "tab-b", 3),
                (K::Renewed, "tab-a", 4),
            ],
        );
        assert_eq!(record.chat_status(CHAT_CLAIM_MS + 5), (status, None));
        assert_eq!(record.outcome(), outcome, "{}", end.as_str());
    }
}

#[test]
fn a_held_turn_waits_until_it_is_answered() {
    assert!(turn(true, &[]).awaits_answer(1));
    assert!(!turn(false, &[]).awaits_answer(1));
    assert!(!turn(true, &[(K::Approved, "operator", 1)]).awaits_answer(2));
    let refused = [
        (K::Approved, "operator", 1),
        (K::Claimed, "tab-a", 2),
        (K::Refused, "tab-a", 3),
    ];
    assert!(turn(true, &refused).awaits_answer(4));
}

#[test]
fn a_report_is_a_typed_decision() {
    for invalid in [
        serde_json::json!({"outcome":"renew","phase":"sending"}),
        serde_json::json!({"outcome":"submitted","conversation":"conversation","turn":"turn"}),
        serde_json::json!({"outcome":"begin_submit","binding":{"tab":4,"document":"doc"}}),
        serde_json::json!({"outcome":"failed_before_transfer","reason":"submitted","detail":""}),
    ] {
        assert!(serde_json::from_value::<ChatUpdate>(invalid).is_err());
    }
}
