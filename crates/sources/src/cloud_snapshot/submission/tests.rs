use super::read;
use crate::document::Sink;
use crate::parse::Output;
use crate::{RecordOutcome, Records};
use polylogue_model::cloud::{Submission, is_submission};
use polylogue_model::{Block, Json, Message, RecordCounts, Role, SessionId};
use serde_json::json;

const TEXT: &str = "Add the tests for the parser.";
/// The digest of [`TEXT`], from `sha256sum`.
const DIGEST: &str = "e345337946944fab27d73ab23b7ce4c7dea4eadcd160b3288b382c52c8719a29";

fn submission(changed: Json) -> Json {
    let mut submission = json!({
        "schema": "agentctl-confirmed-submission/1",
        "provider": "claude",
        "session_id": "session_01SyntheticSnapshot",
        "kind": "followup",
        "job_id": "job-01",
        "queued": "2026-03-04T09:00:00Z",
        "receipt_sha256": "0".repeat(64),
        "text": TEXT,
        "sha256": DIGEST,
    });
    let changed = changed.as_object().expect("an object").clone();
    submission
        .as_object_mut()
        .expect("an object")
        .extend(changed);
    submission
}

fn message(submission: &Json) -> (Message, RecordCounts) {
    let session = SessionId::parse("claude-code:session_01SyntheticSnapshot").expect("an ID");
    let (mut output, mut records) = (Output::default(), Records::lines(1));
    let mut sink = Sink::new(&mut output, &mut records, 0..1);
    let outcome = read(&session, submission, &mut sink).expect("a message");
    assert_eq!(outcome, RecordOutcome::Used);
    records.record("submission", &outcome);
    let message = output.messages.pop().expect("one message").message;
    assert_eq!((output.messages.len(), message.role), (0, Role::User));
    assert_eq!(message.session, session);
    (message, records.finish().expect("counted"))
}

#[test]
fn a_submission_is_a_message_whose_delivery_nothing_shows() {
    let (sent, counts) = message(&submission(json!({"turn_id": "cloud-01"})));
    assert!(is_submission(&sent.id.to_string()));
    assert_eq!(sent.blocks, [Block::Text { text: TEXT.into() }]);
    let known = Submission::of(&sent).expect("what it is known from");
    assert_eq!(known.turn_id.as_deref(), Some("cloud-01"));
    assert_eq!(
        known.describe(),
        "sent, acknowledged; delivery not shown (a follow-up; no record of the session here holds it)"
    );
    assert_eq!(counts.field_faults, Default::default());
    assert_eq!(counts.unread_fields, Default::default());
}

#[test]
fn every_kind_is_a_message_and_two_of_them_begin_a_session() {
    for (kind, launched, described) in [
        (json!("launch"), true, "(the launch;"),
        (json!("external_launch"), true, "(the launch;"),
        (json!("followup"), false, "(a follow-up;"),
        (json!("steer"), false, "(of kind `steer`;"),
        (json!(null), false, "(of no stated kind;"),
    ] {
        let (sent, _) = message(&submission(json!({"kind": kind})));
        assert_eq!(sent.blocks, [Block::Text { text: TEXT.into() }]);
        let known = Submission::of(&sent).expect("what it is known from");
        assert_eq!(known.launched(), launched, "{kind}");
        assert!(known.describe().contains(described), "{}", known.describe());
    }
}

#[test]
fn a_submission_is_the_same_message_however_its_record_is_written() {
    let (sent, _) = message(&submission(json!({})));
    for same in [
        // The same moment at another offset.
        json!({"queued": "2026-03-04T10:00:00+01:00"}),
        json!({"turn_id": "cloud-01"}),
        json!({"task": "tests", "terminal_contains": true, "terminal_normalized": false,
            "compaction_seen": false}),
        json!({"sha256": null}),
    ] {
        let (again, _) = message(&submission(same.clone()));
        assert_eq!((again.id, again.at), (sent.id.clone(), sent.at), "{same}");
    }
    for other in [
        json!({"queued": "2026-03-04T09:00:01Z"}),
        json!({"receipt_sha256": "1".repeat(64)}),
        json!({"job_id": "job-02"}),
        json!({"text": "Add the tests."}),
    ] {
        let (again, _) = message(&submission(other.clone()));
        assert_ne!(again.id, sent.id, "{other}");
    }
}

#[test]
fn what_a_record_lacks_or_contradicts_is_stated() {
    let (changed, counts) = message(&submission(json!({"text": "Add the tests."})));
    assert_eq!(
        changed.blocks,
        [Block::Text {
            text: "Add the tests.".into()
        }]
    );
    let faults: Vec<_> = counts.field_faults.into_iter().collect();
    assert_eq!(
        faults,
        [(
            "submission: sha256 is not the digest of its text".to_owned(),
            1
        )]
    );

    let (without, _) = message(&submission(json!({"text": null, "queued": "yesterday"})));
    assert_eq!(without.at, None);
    assert_eq!(
        without.blocks,
        [Block::omitted(
            "text",
            "not in the record of the submission"
        )]
    );
}
