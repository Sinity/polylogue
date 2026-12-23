//! Web-chat turns: deliveries the browser extension drafts or submits in a
//! chat web page ([`polylogue_model::chat`]). The writer applies every step
//! ([`crate::user_writes`]), so two extension instances never claim the same
//! turn, and one claim gets the single permission to submit it.

use crate::authored_records::{delivery_from, insert_delivery_event, stored_request};
use crate::{Reader, Result, StoreError};
use polylogue_model::BlobHash;
use polylogue_model::authored::{DeliveryEvent, DeliveryFacts, DeliveryRecord, RunsHere};
use polylogue_model::chat::{
    ChatAttachment, ChatClaim, ChatStatus, ChatStep, ChatStepKind as Kind, ChatTurn, ChatUpdate,
};
use polylogue_model::live::channel::Channel;
use polylogue_model::user::{UserRequest, UserWrite};
use rusqlite::{Connection, OptionalExtension, params};

impl Reader<'_> {
    /// Every web-chat turn, oldest first.
    pub fn chat_turns(&self) -> Result<Vec<DeliveryRecord>> {
        let conn = self.conn()?;
        ids(conn, "chat IS NOT NULL")?
            .iter()
            .map(|id| delivery_from(conn, id))
            .collect()
    }

    /// The delivery `id` when it carries a web-chat turn.
    pub fn chat_turn(&self, id: &str) -> Result<Option<DeliveryRecord>> {
        read(self.conn()?, id)
    }

    /// The held turn a new answer would decide.
    pub fn held_chat_turn(
        &self,
        session: &polylogue_model::SessionId,
        at: i64,
    ) -> Result<DeliveryRecord> {
        held_turn(self.conn()?, session, at)
    }

    /// The bytes of the turn's file at `position` (from 0), checked against
    /// their hash.
    pub fn chat_attachment(
        &self,
        delivery: &str,
        position: usize,
        claim: &ChatClaim,
        actor: &polylogue_model::authorship::Authorship,
        machine: &str,
        at: i64,
    ) -> Result<(ChatAttachment, Vec<u8>)> {
        use std::io::Read;
        let conn = self.conn()?;
        let record = known(conn, delivery)?;
        require_enabled(conn, machine)?;
        require_claim(conn, &record, claim, actor, machine)?;
        if record.chat_status(at).1 != Some(claim.by.as_str())
            || record.began_submission().is_some()
        {
            return Err(refused("not_the_claimant"));
        }
        let file = turn(&record)?
            .attachments
            .get(position)
            .cloned()
            .ok_or_else(|| refused("unknown_chat_action_attachment"))?;
        let mut bytes = Vec::new();
        self.blob_reader()?
            .read_plain(&hashed_blobs::Hash(file.blob.0), file.size, || Ok(()))?
            .read_to_end(&mut bytes)?;
        if BlobHash::of(&bytes) != file.blob {
            return Err(StoreError::BlobCorrupt(file.blob));
        }
        Ok((file, bytes))
    }
}

/// The deliveries that satisfy `condition`, oldest first.
fn ids(conn: &Connection, condition: &str) -> Result<Vec<String>> {
    Ok(conn
        .prepare_cached(&format!(
            "SELECT id FROM authored.delivery WHERE {condition} ORDER BY at, id"
        ))?
        .query_map([], |row| row.get(0))?
        .collect::<rusqlite::Result<_>>()?)
}

fn read(conn: &Connection, id: &str) -> Result<Option<DeliveryRecord>> {
    conn.prepare_cached("SELECT 1 FROM authored.delivery WHERE id=?1 AND chat IS NOT NULL")?
        .exists([id])?
        .then(|| delivery_from(conn, id))
        .transpose()
}

fn known(conn: &Connection, id: &str) -> Result<DeliveryRecord> {
    read(conn, id)?.ok_or_else(|| refused("unknown_chat_action"))
}

fn turn(record: &DeliveryRecord) -> Result<&ChatTurn> {
    let turn = record.prepared.chat.as_deref();
    turn.ok_or_else(|| StoreError::stored_data(format!("delivery {} is no chat turn", record.id)))
}

fn runs_here(conn: &Connection, id: &str) -> Result<bool> {
    let execution: Option<String> = conn
        .prepare_cached("SELECT execution FROM authored.delivery WHERE id=?1")?
        .query_row([id], |row| row.get(0))
        .optional()?;
    Ok(execution.as_deref() == Some(RunsHere::Live.as_str()))
}

/// A refused change to a turn, by a stable code.
fn refused(code: &'static str) -> StoreError {
    StoreError::ChatAction(code)
}

/// Transferred history cannot grant a turn accepted here a permission,
/// revoke its claim, or supply a confirmation for a different execution.
pub(crate) fn refuse_foreign_steps(
    conn: &Connection,
    id: &str,
    known: &[DeliveryEvent],
    mut steps: impl Iterator<Item = impl std::borrow::Borrow<DeliveryEvent>>,
) -> Result<()> {
    if steps.any(|step| {
        let step = step.borrow();
        step.facts.chat.is_some() && !known.contains(step)
    }) && runs_here(conn, id)?
    {
        return Err(StoreError::Conflict(id.to_owned()));
    }
    Ok(())
}

/// Appends one step `request` records of the turn `id`.
fn insert_step(
    conn: &Connection,
    id: &str,
    request: &UserRequest,
    seq: i64,
    step: ChatStep,
    detail: Option<&str>,
) -> Result<()> {
    let outcome = step.step.outcome();
    let event = DeliveryEvent {
        request: request.id.clone(),
        at: polylogue_model::Timestamp::from_unix_ms(request.at.unix_ms())
            .expect("a stored millisecond timestamp remains representable"),
        facts: DeliveryFacts {
            outcome,
            channel: Some(Channel::Browser),
            reason: (step.step == Kind::Declined)
                .then_some(polylogue_model::delivery::NotSentReason::Declined),
            detail: detail.map(str::to_owned),
            chat: Some(Box::new(step)),
        },
    };
    insert_delivery_event(conn, id, &event, seq)
}

fn step(step: Kind, by: &str) -> ChatStep {
    ChatStep {
        step,
        by: by.to_owned(),
        failure: None,
        receipt: None,
    }
}

/// Hands the oldest queued turn to `by`, unless another turn is out.
pub(crate) fn claim(tx: &Connection, by: &str, seq: i64, request: &UserRequest) -> Result<String> {
    if by.trim().is_empty() {
        return Err(refused("not_the_claimant"));
    }
    require_enabled(tx, &request.machine)?;
    let none = || StoreError::NotFound("a queued chat action".into());
    let at = request.at.unix_ms();
    let mut next = None;
    for id in ids(tx, "chat IS NOT NULL AND execution='live'")? {
        match known(tx, &id)?.chat_status(at).0 {
            ChatStatus::Claimed => return Err(none()),
            ChatStatus::Queued if next.is_none() => next = Some(id),
            _ => {}
        }
    }
    let id = next.ok_or_else(none)?;
    insert_step(tx, &id, request, seq, step(Kind::Claimed, by), None)?;
    Ok(id)
}

fn require_enabled(conn: &Connection, machine: &str) -> Result<()> {
    let setting = crate::annotations::settings::current(conn, "browser.actions", machine)?;
    if setting.value != Some(polylogue_model::settings::Value::Boolean(true)) {
        return Err(refused("browser_actions_off"));
    }
    Ok(())
}

/// A profile name alone is neither a generation nor an authenticated caller.
fn require_claim(
    conn: &Connection,
    record: &DeliveryRecord,
    claim: &ChatClaim,
    actor: &polylogue_model::authorship::Authorship,
    machine: &str,
) -> Result<()> {
    let latest = record
        .chat_steps()
        .rev()
        .find(|(_, step)| step.step == Kind::Claimed);
    if latest.is_none_or(|(event, step)| event.request != claim.generation || step.by != claim.by)
        || !runs_here(conn, &record.id)?
    {
        return Err(refused("not_the_claimant"));
    }
    let original =
        stored_request(conn, &claim.generation)?.ok_or_else(|| refused("not_the_claimant"))?;
    if original.request.machine != machine
        || &original.request.authorship != actor
        || original.outcome.id != record.id
        || !matches!(original.request.write, UserWrite::ChatClaim { by } if by == claim.by)
    {
        return Err(refused("not_the_claimant"));
    }
    Ok(())
}

/// Prepared from the configured spool before queueing a write. Bind the
/// proof to the same authenticated intent the writer uses for retries.
#[derive(Debug, Clone)]
pub(crate) struct VerifiedSubmission {
    request_hash: [u8; 32],
    text: BlobHash,
}

// Match the extension's ECMAScript whitespace normalization across text parts.
fn normalized_text_hash(text: &str) -> BlobHash {
    let words = text
        .split(|c: char| (c.is_whitespace() && c != '\u{85}') || c == '\u{feff}')
        .filter(|s| !s.is_empty());
    let mut hash = blake3::Hasher::new();
    for word in words {
        hash.update(word.as_bytes());
        hash.update(b" ");
    }
    BlobHash(*hash.finalize().as_bytes())
}

impl crate::user_writes::PreparationContext {
    /// Missing or mismatched evidence cannot authorize a new event. The
    /// writer can still return an already committed, authenticated retry.
    pub fn for_submission(spool: &std::path::Path, request: &UserRequest) -> Result<Option<Self>> {
        use polylogue_sources::browser_capture;
        use std::io::ErrorKind;
        let UserWrite::ChatUpdate { claim, update, .. } = &request.write else {
            return Ok(None);
        };
        let ChatUpdate::Submitted {
            binding,
            conversation,
            turn,
            capture,
            ..
        } = update.as_ref()
        else {
            return Ok(None);
        };
        if conversation.trim().is_empty()
            || turn.trim().is_empty()
            || capture.observation_id != format!("{}:{}", claim.by, claim.generation)
            || capture.provider != "chatgpt"
            || capture.conversation != *conversation
        {
            return Ok(None);
        }
        let bytes = match browser_capture::read_frame(spool, capture) {
            Ok(bytes) => bytes,
            Err(e)
                if matches!(
                    e.kind(),
                    ErrorKind::NotFound | ErrorKind::InvalidData | ErrorKind::UnexpectedEof
                ) =>
            {
                return Ok(None);
            }
            Err(e) => return Err(e.into()),
        };
        let Some(text) = browser_capture::submitted_text(&bytes, capture, &binding.scope, turn)
        else {
            return Ok(None);
        };
        let mut context = Self::new(Vec::new());
        context.submission = Some(VerifiedSubmission {
            request_hash: crate::authored_records::request_hash(request)?,
            text: normalized_text_hash(&text),
        });
        Ok(Some(context))
    }
}

/// Only the writer can grant a click. A lost grant reply consumes permission
/// just as a delivered reply does. Evidence may outlive that execution lease.
pub(crate) fn report(
    tx: &Connection,
    request: &UserRequest,
    seq: i64,
    submission: Option<&VerifiedSubmission>,
) -> Result<()> {
    let UserWrite::ChatUpdate {
        delivery: id,
        claim,
        update,
    } = &request.write
    else {
        return Err(refused("unknown_report"));
    };
    let update = update.as_ref();
    let record = known(tx, id)?;
    let turn = turn(&record)?;
    require_claim(tx, &record, claim, &request.authorship, &request.machine)?;
    let (status, holder) = record.chat_status(request.at.unix_ms());
    if status.finished() {
        return Err(refused("action_finished"));
    }
    let begin = record.began_submission();
    let confirmation = matches!(update, ChatUpdate::Submitted { .. });
    if holder != Some(claim.by.as_str()) && !(confirmation && status == ChatStatus::OutcomeUnknown)
    {
        return Err(refused("not_the_claimant"));
    }
    if !turn.submit
        && matches!(
            update,
            ChatUpdate::BeginSubmit { .. } | ChatUpdate::Submitted { .. }
        )
    {
        return Err(refused("stage_only_action_cannot_submit"));
    }
    let of = |kind| step(kind, &claim.by);
    let with_receipt = |kind| {
        Ok::<_, StoreError>(ChatStep {
            receipt: Some(serde_json::to_value(update)?),
            ..of(kind)
        })
    };
    let (step, detail) = match update {
        ChatUpdate::BeginSubmit { binding } if begin.is_none() => {
            require_enabled(tx, &request.machine)?;
            let approved = || {
                record
                    .chat_steps()
                    .any(|(_, step)| step.step == Kind::Approved)
            };
            if binding.scope.trim().is_empty()
                || binding.document.trim().is_empty()
                || turn.provider != "chatgpt"
                || ((turn.needs_approval || turn.conversation.is_some()) && !approved())
            {
                return Err(refused("invalid_action"));
            }
            (of(Kind::BeginSubmit), None)
        }
        ChatUpdate::Renew {} if begin.is_none() => {
            require_enabled(tx, &request.machine)?;
            (of(Kind::Renewed), None)
        }
        ChatUpdate::Drafted {
            attachment_count, ..
        } if begin.is_none() && !turn.submit => {
            if *attachment_count != turn.attachments.len() as u64 {
                return Err(refused("invalid_action"));
            }
            (with_receipt(Kind::Drafted)?, None)
        }
        ChatUpdate::FailedBeforeTransfer { reason, detail } if begin.is_none() => (
            ChatStep {
                failure: Some(*reason),
                ..of(Kind::Refused)
            },
            Some(detail.as_str()),
        ),
        ChatUpdate::OutcomeUnknown { detail } if begin.is_some() => {
            (of(Kind::OutcomeUnknown), Some(detail.as_str()))
        }
        ChatUpdate::Submitted {
            binding,
            conversation,
            ..
        } => {
            let grant = begin.ok_or_else(|| refused("not_the_claimant"))?;
            let grant =
                stored_request(tx, &grant.request)?.ok_or_else(|| refused("not_the_claimant"))?;
            let UserWrite::ChatUpdate {
                claim: owner,
                update: decision,
                ..
            } = grant.request.write
            else {
                return Err(refused("not_the_claimant"));
            };
            if &owner != claim
                || !matches!(decision.as_ref(), ChatUpdate::BeginSubmit { binding: original } if original == binding)
            {
                return Err(refused("not_the_claimant"));
            }
            if turn
                .conversation
                .as_ref()
                .is_some_and(|requested| requested != conversation)
            {
                return Err(refused("submission_conversation_mismatch"));
            }
            let proof = submission.ok_or_else(|| refused("submission_receipt_required"))?;
            if proof.request_hash != crate::authored_records::request_hash(request)?
                || normalized_text_hash(&record.prepared.text) != proof.text
            {
                return Err(refused("submission_receipt_required"));
            }
            (with_receipt(Kind::Submitted)?, None)
        }
        _ => return Err(refused("not_the_claimant")),
    };
    insert_step(tx, id, request, seq, step, detail)
}

/// The oldest turn into `session` that waits for the operator: held for
/// approval, or refused before submission. If the conversation has only
/// answered holds, the latest one explains why the new answer cannot be taken.
pub(crate) fn held_turn(
    conn: &Connection,
    session: &polylogue_model::SessionId,
    at: i64,
) -> Result<DeliveryRecord> {
    let mut query = conn.prepare_cached(
        "SELECT id FROM authored.delivery
         WHERE recipient_id=?1 AND execution='live' AND json_extract(chat,'$.needs_approval')
         ORDER BY at, id",
    )?;
    let mut latest = None;
    for id in query.query_map(params![session.to_string()], |row| row.get::<_, String>(0))? {
        let record = known(conn, &id?)?;
        if record.awaits_answer(at) {
            return Ok(record);
        }
        latest = Some(record);
    }
    let (code, message) = match latest {
        Some(record) => (polylogue_model::Code::Conflict, record.answer_conflict()),
        None => (
            polylogue_model::Code::Refused,
            format!("{session} has no held turn to answer"),
        ),
    };
    Err(StoreError::Failed(polylogue_model::Failure::stated(
        "",
        polylogue_model::Cause::Request,
        code,
        message,
    )))
}

/// The operator's answer to a turn that waits for it: held for approval, or
/// refused before submission. Allowing a refused turn queues it again
/// (`resumed`) and keeps its earlier approval; denying either ends it.
/// Nothing else retries a refused turn, and one that began submitting is
/// never released, so no answer can repeat a possible send.
pub(crate) fn decide(
    tx: &Connection,
    id: &str,
    approve: bool,
    by: &str,
    detail: Option<&str>,
    seq: i64,
    request: &UserRequest,
) -> Result<()> {
    let at = request.at.unix_ms();
    let record = known(tx, id)?;
    if !runs_here(tx, id)? {
        return Err(refused("not_awaiting_approval"));
    }
    if !record.awaits_answer(at) {
        return Err(StoreError::Failed(polylogue_model::Failure::stated(
            "",
            polylogue_model::Cause::Request,
            polylogue_model::Code::Conflict,
            record.answer_conflict(),
        )));
    }
    if !request.authorship.may_approve_chat() || by != "operator" {
        return Err(refused("operator_required"));
    }
    let kind = match (approve, record.chat_status(at).0) {
        (false, _) => Kind::Declined,
        (true, ChatStatus::AwaitingApproval) => Kind::Approved,
        (true, _) => Kind::Resumed,
    };
    insert_step(tx, id, request, seq, step(kind, by), detail)
}

#[cfg(test)]
mod tests;
