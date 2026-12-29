//! `agentctl-confirmed-submission/1`: a message that another program sent to
//! the session, one JSON object ([`Submission`]).
//!
//! A copy of the session can lack the message, so the record makes a message
//! of its own. The store pairs it with the prompt a transcript of the
//! session has, which is then the one shown.

use super::record::scoped;
use crate::RecordOutcome;
use crate::document::Sink;
use crate::fields::{ExpectedType as T, Fields, Rule};
use crate::time::rfc3339;
use polylogue_model::cloud::{self, Submission};
use polylogue_model::{Block, IdKind, Json, JsonExt as _, Message, Role, SessionId, SourceTime};

pub(super) use cloud::SUBMISSION_SCHEMA as SCHEMA;

pub(super) const SUBMISSION: &str = "submission";

const CHECK: &str = "what a check of the session found at the time; it decides nothing";

static FIELDS: Fields = Fields::new(
    SUBMISSION,
    &[
        ("schema", Rule::Read(T::String)),
        ("provider", Rule::Read(T::String)),
        ("session_id", Rule::Read(T::String)),
        ("kind", Rule::Read(T::String)),
        ("job_id", Rule::Read(T::String)),
        ("turn_id", Rule::Read(T::String)),
        (
            "task",
            Rule::Kept("the sending program's name for the work"),
        ),
        ("queued", Rule::Read(T::String)),
        ("receipt_sha256", Rule::Read(T::String)),
        ("text", Rule::Read(T::String)),
        ("sha256", Rule::Read(T::String)),
        ("terminal_contains", Rule::Kept(CHECK)),
        ("terminal_normalized", Rule::Kept(CHECK)),
        ("compaction_seen", Rule::Kept(CHECK)),
    ],
);

/// Reads the record as a message of `session`. No outcome repeats its text.
pub(super) fn read(
    session: &SessionId,
    v: &Json,
    sink: &mut Sink<'_>,
) -> Result<RecordOutcome, String> {
    sink.records.fields(SUBMISSION, v, &FIELDS);
    let own = |key: &str| v.text(key).map(str::to_owned);
    let submission = Submission {
        kind: own("kind"),
        job_id: own("job_id"),
        turn_id: own("turn_id"),
        receipt_sha256: own("receipt_sha256"),
    };
    let queued = v.get("queued").and_then(rfc3339);
    let text = v.text("text");
    let digest = text.map(sha256);
    if let (Some(stated), Some(digest)) = (v.text("sha256"), &digest)
        && !stated
            .trim_start_matches("sha256:")
            .eq_ignore_ascii_case(digest)
    {
        sink.records
            .field_fault(SUBMISSION, "sha256 is not the digest of its text");
    }

    // A record written again can say more, or leave out what a check found.
    // What was sent, when, by which job and with which receipt stays.
    let sent = serde_json::json!([
        submission.kind,
        submission.job_id,
        submission.receipt_sha256,
        queued.map(SourceTime::unix_ms),
        digest,
    ]);
    let sent = blake3::hash(sent.to_string().as_bytes()).to_hex();
    let id = scoped(session, &cloud::submission(&sent[..16]))?;

    let mut message = Message::new(id, session.clone(), Role::User, queued);
    message.attrs = crate::fields::attributes(v, &FIELDS);
    submission.keep_with(&mut message);
    message.blocks.push(match text {
        Some(text) => Block::Text { text: text.into() },
        None => Block::omitted("text", "not in the record of the submission"),
    });
    sink.push_message(IdKind::Scoped, message);
    Ok(RecordOutcome::Used)
}

fn sha256(text: &str) -> String {
    use sha2::Digest as _;
    hex::encode(sha2::Sha256::digest(text.as_bytes()))
}

#[cfg(test)]
mod tests;
