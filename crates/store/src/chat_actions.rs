//! Chat actions: turns the operator asks the browser extension to draft or
//! submit in a chat web page. The request is stored once, with its
//! attachments as blobs; what happened to it is a list of events, and its
//! state is the latest one. The writer applies every change
//! ([`crate::user_writes`]), so two extension instances never claim the
//! same action.

/// Live events take effect in archive commit order. Transferred history can
/// arrive in any order, so its event times and request IDs order its display.
macro_rules! event_order {
    ($execution:literal, $alias:literal, $direction:literal) => {
        concat!(
            "CASE WHEN ",
            $execution,
            "='live' THEN ",
            $alias,
            ".commit_number ELSE 0 END",
            $direction,
            ", ",
            $alias,
            ".at",
            $direction,
            ", ",
            $alias,
            ".request",
            $direction
        )
    };
}
pub(crate) use event_order;

use crate::{Reader, Result, StoreError};
use polylogue_model::BlobHash;
use polylogue_model::JsonExt;
use polylogue_model::authored::RunsHere;
use rusqlite::{Connection, OptionalExtension, params};

use polylogue_model::user::{
    ChatAction, ChatAttachment, ChatClaim, ChatEvent, ChatEventKind as K, ChatStatus, ChatUpdate,
    NewChatAction, UserRequest, UserWrite,
};

impl Reader<'_> {
    /// Every chat action, oldest first.
    pub fn chat_actions(&self) -> Result<Vec<ChatAction>> {
        let conn = self.conn()?;
        let ids: Vec<String> = conn
            .prepare_cached("SELECT id FROM authored.chat_action ORDER BY created_at, id")?
            .query_map([], |r| r.get(0))?
            .collect::<rusqlite::Result<_>>()?;
        ids.iter()
            .map(|id| {
                read(conn, id)?.ok_or_else(|| StoreError::NotFound(format!("chat action {id}")))
            })
            .collect()
    }

    pub fn chat_action(&self, id: &str) -> Result<Option<ChatAction>> {
        read(self.conn()?, id)
    }

    /// The held turn a new answer would decide.
    pub fn held_chat_turn(
        &self,
        session: &polylogue_model::SessionId,
        provider: &str,
        at: i64,
    ) -> Result<ChatAction> {
        held_turn(self.conn()?, session, provider, at)
    }

    /// A chat action attachment's bytes, checked against their hash.
    pub fn chat_attachment(
        &self,
        action: &str,
        attachment: &str,
        claim: &ChatClaim,
        actor: &polylogue_model::authorship::Authorship,
        machine: &str,
        at: i64,
    ) -> Result<(ChatAttachment, Vec<u8>)> {
        use std::io::Read;
        let action = self
            .chat_action(action)?
            .ok_or_else(|| refused("unknown_chat_action"))?;
        let conn = self.conn()?;
        require_enabled(conn, machine)?;
        require_claim(conn, &action, claim, actor, machine)?;
        if action.status(at).1 != Some(claim.by.as_str()) || began(&action).is_some() {
            return Err(refused("not_the_claimant"));
        }
        let a = action
            .attachments
            .into_iter()
            .find(|a| a.id == attachment)
            .ok_or_else(|| refused("unknown_chat_action_attachment"))?;
        let store = self.blob_reader()?;
        let mut bytes = Vec::new();
        store
            .read_plain(&hashed_blobs::Hash(a.blob.0), a.size, || Ok(()))?
            .read_to_end(&mut bytes)?;
        if BlobHash::of(&bytes) != a.blob {
            return Err(StoreError::BlobCorrupt(a.blob));
        }
        Ok((a, bytes))
    }
}

/// One chat action with its attachments and events.
pub(crate) fn read(conn: &Connection, id: &str) -> Result<Option<ChatAction>> {
    let row = conn
        .prepare_cached("SELECT request_key, request_hash, request_json, stage_only, needs_approval, created_at, execution
             FROM authored.chat_action WHERE id = ?1")?
        .query_row([id], |r| <(String, Vec<u8>, String, bool, bool, i64, String)>::try_from(r))
        .optional()?;
    let Some((request_key, hash, request, stage_only, needs_approval, created_at, execution)) = row
    else {
        return Ok(None);
    };
    let attachments = conn
        .prepare_cached(
            "SELECT id, blob, name, media_type, size FROM authored.chat_action_attachment
             WHERE action = ?1 ORDER BY id",
        )?
        .query_map([id], |r| {
            <(String, Vec<u8>, String, String, u64)>::try_from(r)
        })?
        .map(|row| {
            let (id, blob, name, media_type, size) = row?;
            Ok(ChatAttachment {
                id,
                blob: BlobHash(blob.try_into().map_err(|bytes: Vec<u8>| {
                    StoreError::stored(1, format!("invalid attachment blob: {} bytes", bytes.len()))
                })?),
                name,
                media_type,
                size,
            })
        })
        .collect::<Result<_>>()?;
    let events = conn
        .prepare_cached(concat!(
            "SELECT at, kind, phase, detail, by, receipt_json, request FROM authored.chat_action_event ev
             WHERE action = ?1 ORDER BY ",
            event_order!("?2", "ev", ""),
        ))?
        .query_map(params![id, execution], |r| <(i64, String, String, Option<String>, Option<String>, Option<String>, String)>::try_from(r))?
        .map(|row| {
            let (at, kind, phase, detail, by, receipt, request) = row?;
            Ok(ChatEvent {
                request,
                at,
                kind,
                phase,
                detail,
                by,
                receipt: receipt.map(|r| serde_json::from_str(&r)).transpose()?,
            })
        })
        .collect::<Result<_>>()?;
    Ok(Some(ChatAction {
        id: id.to_owned(),
        request_key,
        request_hash: BlobHash(hash.try_into().map_err(|bytes: Vec<u8>| {
            StoreError::stored(1, format!("invalid request hash: {} bytes", bytes.len()))
        })?),
        request: serde_json::from_str(&request)?,
        stage_only,
        needs_approval,
        created_at,
        execution: RunsHere::from_name(&execution)
            .ok_or_else(|| StoreError::stored(6, "unknown execution eligibility"))?,
        attachments,
        events,
    }))
}

/// A refused change to a chat action, by a stable code.
fn refused(code: &'static str) -> StoreError {
    StoreError::ChatAction(code)
}

/// Stores a new action, or finds the one a resent request made.
/// `inputs` is a connection with inputs.db attached, where the attachments'
/// blobs must already be stored.
pub(crate) fn enqueue(
    tx: &Connection,
    inputs: &Connection,
    new: &NewChatAction,
    at: i64,
    seq: i64,
    request: &str,
) -> Result<String> {
    let known: Option<(String, Vec<u8>)> = tx
        .query_row(
            "SELECT id, request_hash FROM authored.chat_action WHERE request_key = ?1",
            [&new.request_key],
            |r| <(_, _)>::try_from(r),
        )
        .optional()?;
    if let Some((id, hash)) = known {
        return if hash == new.request_hash.0 {
            Ok(id)
        } else {
            Err(refused("idempotency_key_reused"))
        };
    }
    for a in &new.attachments {
        let stored = inputs
            .prepare_cached("SELECT 1 FROM inputs.blob WHERE hash=?1 AND length=?2")?
            .exists(params![
                &a.blob.0[..],
                crate::to_i64(a.size, "attachment size is out of range")?
            ])?;
        if !stored {
            return Err(refused("unknown_attachment"));
        }
    }
    insert(
        tx,
        &ChatAction {
            id: new.id.clone(),
            request_key: new.request_key.clone(),
            request_hash: new.request_hash,
            request: new.request.clone(),
            stage_only: new.stage_only,
            needs_approval: new.needs_approval,
            created_at: at,
            execution: RunsHere::Live,
            attachments: new.attachments.clone(),
            events: Vec::new(),
        },
        seq,
    )?;
    let phase = if new.needs_approval {
        K::AwaitingApproval.as_str()
    } else {
        K::Queued.as_str()
    };
    insert_event(
        tx,
        &new.id,
        &event(request, at, phase, phase, None, None, None),
        seq,
    )?;
    Ok(new.id.clone())
}

/// Stores an action and its attachments; its events go through [`insert_event`].
pub(crate) fn insert(conn: &Connection, action: &ChatAction, counter: i64) -> Result<()> {
    conn.execute(
        "INSERT INTO authored.chat_action(id, request_key, request_hash, request_json, stage_only,
             needs_approval, created_at, execution, commit_number)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
        params![
            action.id,
            action.request_key,
            &action.request_hash.0[..],
            serde_json::to_string(&action.request)?,
            action.stage_only,
            action.needs_approval,
            action.created_at,
            action.execution.as_str(),
            counter
        ],
    )?;
    for a in &action.attachments {
        conn.execute(
            "INSERT INTO authored.chat_action_attachment(action, id, blob, name, media_type, size)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            params![
                action.id,
                a.id,
                &a.blob.0[..],
                a.name,
                a.media_type,
                crate::to_i64(a.size, "attachment size is out of range")?
            ],
        )?;
    }
    Ok(())
}

fn event(
    request: &str,
    at: i64,
    kind: &str,
    phase: &str,
    detail: Option<&str>,
    by: Option<&str>,
    receipt: Option<&serde_json::Value>,
) -> ChatEvent {
    ChatEvent {
        request: request.into(),
        at,
        kind: kind.into(),
        phase: phase.into(),
        detail: detail.map(str::to_owned),
        by: by.map(str::to_owned),
        receipt: receipt.cloned(),
    }
}

/// Hands the oldest queued action to `by`, unless another action is out.
pub(crate) fn claim(tx: &Connection, by: &str, seq: i64, request: &UserRequest) -> Result<String> {
    if by.trim().is_empty() {
        return Err(refused("not_the_claimant"));
    }
    require_enabled(tx, &request.machine)?;
    let at = request.at.unix_ms();
    let ids: Vec<String> = tx
        .prepare_cached(
            "SELECT id FROM authored.chat_action WHERE execution='live' ORDER BY created_at, id",
        )?
        .query_map([], |r| r.get(0))?
        .collect::<rusqlite::Result<_>>()?;
    let mut next = None;
    for id in ids {
        let action =
            read(tx, &id)?.ok_or_else(|| StoreError::NotFound(format!("chat action {id}")))?;
        match action.status(at).0 {
            ChatStatus::Claimed => return Err(StoreError::NotFound("a queued chat action".into())),
            ChatStatus::Queued if next.is_none() => next = Some(id),
            _ => {}
        }
    }
    let id = next.ok_or_else(|| StoreError::NotFound("a queued chat action".into()))?;
    insert_event(
        tx,
        &id,
        &event(
            &request.id,
            at,
            K::Claimed.as_str(),
            "claimed",
            None,
            Some(by),
            None,
        ),
        seq,
    )?;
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
    action: &ChatAction,
    claim: &ChatClaim,
    actor: &polylogue_model::authorship::Authorship,
    machine: &str,
) -> Result<()> {
    let latest = action
        .events
        .iter()
        .rev()
        .find(|e| e.kind == K::Claimed.as_str());
    if action.execution != RunsHere::Live
        || latest.is_none_or(|e| {
            e.request != claim.generation || e.by.as_deref() != Some(claim.by.as_str())
        })
    {
        return Err(refused("not_the_claimant"));
    }
    let original = crate::authored_records::stored_request(conn, &claim.generation)?
        .ok_or_else(|| refused("not_the_claimant"))?;
    if original.request.machine != machine
        || &original.request.authorship != actor
        || original.outcome.id != action.id
        || !matches!(original.request.write, UserWrite::ChatClaim { by } if by == claim.by)
    {
        return Err(refused("not_the_claimant"));
    }
    Ok(())
}

fn began(action: &ChatAction) -> Option<&ChatEvent> {
    action
        .events
        .iter()
        .find(|e| K::from_name(&e.kind).is_some_and(|k| k.began_submission(&e.phase)))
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
        action: id,
        claim,
        update,
    } = &request.write
    else {
        return Err(refused("unknown_report"));
    };
    let update = update.as_ref();
    let at = request.at.unix_ms();
    let action = read(tx, id)?.ok_or_else(|| refused("unknown_chat_action"))?;
    require_claim(tx, &action, claim, &request.authorship, &request.machine)?;
    let (status, holder) = action.status(at);
    if status.finished() {
        return Err(refused("action_finished"));
    }
    let begin = began(&action);
    let confirmation = matches!(update, ChatUpdate::Submitted { .. });
    if holder != Some(claim.by.as_str()) && !(confirmation && status == ChatStatus::OutcomeUnknown)
    {
        return Err(refused("not_the_claimant"));
    }
    let submit = !action.stage_only && action.request["submit"] == true;
    if !submit
        && matches!(
            update,
            ChatUpdate::BeginSubmit { .. } | ChatUpdate::Submitted { .. }
        )
    {
        return Err(refused("stage_only_action_cannot_submit"));
    }
    let (kind, phase, detail, receipt) = match update {
        ChatUpdate::BeginSubmit { binding } if begin.is_none() => {
            require_enabled(tx, &request.machine)?;
            if binding.scope.trim().is_empty()
                || binding.document.trim().is_empty()
                || action.request.str("provider") != Some("chatgpt")
                || ((action.needs_approval || action.request.str("conversation").is_some())
                    && !action.events.iter().any(|e| e.kind == K::Approved.as_str()))
            {
                return Err(refused("invalid_action"));
            }
            (K::BeginSubmit.as_str(), "sending", None, None)
        }
        ChatUpdate::Renew {} if begin.is_none() => {
            require_enabled(tx, &request.machine)?;
            (K::Renew.as_str(), "preparing", None, None)
        }
        ChatUpdate::Drafted {
            attachment_count, ..
        } if begin.is_none() && action.stage_only => {
            if *attachment_count != action.attachments.len() as u64 {
                return Err(refused("invalid_action"));
            }
            (
                K::Drafted.as_str(),
                "drafted",
                None,
                Some(serde_json::to_value(update)?),
            )
        }
        ChatUpdate::FailedBeforeTransfer { reason, detail } if begin.is_none() => {
            (reason.as_str(), "failed", Some(detail.as_str()), None)
        }
        ChatUpdate::OutcomeUnknown { detail } if begin.is_some() => (
            K::OutcomeUnknown.as_str(),
            "outcome_unknown",
            Some(detail.as_str()),
            None,
        ),
        ChatUpdate::Submitted {
            binding,
            conversation,
            ..
        } => {
            let grant = begin.ok_or_else(|| refused("not_the_claimant"))?;
            let grant = crate::authored_records::stored_request(tx, &grant.request)?
                .ok_or_else(|| refused("not_the_claimant"))?;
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
            if action
                .request
                .str("conversation")
                .is_some_and(|requested| requested != conversation)
            {
                return Err(refused("submission_conversation_mismatch"));
            }
            let proof = submission.ok_or_else(|| refused("submission_receipt_required"))?;
            if proof.request_hash != crate::authored_records::request_hash(request)?
                || action.request.str("text").map(normalized_text_hash) != Some(proof.text)
            {
                return Err(refused("submission_receipt_required"));
            }
            (
                K::Submitted.as_str(),
                "submitted",
                None,
                Some(serde_json::to_value(update)?),
            )
        }
        _ => return Err(refused("not_the_claimant")),
    };
    insert_event(
        tx,
        id,
        &event(
            &request.id,
            at,
            kind,
            phase,
            detail,
            Some(&claim.by),
            receipt.as_ref(),
        ),
        seq,
    )
}

/// Choose the oldest action waiting for the operator: held for approval,
/// or refused before submission (blocked or final). If the conversation has only answered
/// holds, the latest one explains why the new answer cannot be taken.
pub(crate) fn held_turn(
    conn: &Connection,
    session: &polylogue_model::SessionId,
    provider: &str,
    at: i64,
) -> Result<ChatAction> {
    let mut query = conn.prepare_cached(
        "SELECT id FROM authored.chat_action
         WHERE execution='live' AND needs_approval AND json_extract(request_json, '$.provider') = ?1
           AND json_extract(request_json, '$.conversation') = ?2
         ORDER BY created_at, id",
    )?;
    let ids = query.query_map(params![provider, session.native().to_string()], |row| {
        row.get::<_, String>(0)
    })?;
    let mut latest = None;
    for id in ids {
        let id = id?;
        let action = read(conn, &id)?.ok_or_else(|| refused("unknown_chat_action"))?;
        if matches!(
            action.status(at).0,
            ChatStatus::AwaitingApproval | ChatStatus::Blocked
        ) || (action.status(at).0 == ChatStatus::Failed && began(&action).is_none())
        {
            return Ok(action);
        }
        latest = Some(action);
    }
    let (code, message) = match latest {
        Some(action) => (polylogue_model::Code::Conflict, action.answer_conflict()),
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

/// The operator's answer to an action that waits for it: a held submit,
/// or one a provider blocked before submission. Allowing a blocked action
/// queues it again (`resumed`) and keeps its earlier approval; denying
/// either cancels it. A final refusal before submission is retried only
/// when the operator allows it the same way; nothing retries it on its
/// own. An action that began submitting is never released, so no answer
/// can repeat a possible send.
pub(crate) fn decide(
    tx: &Connection,
    id: &str,
    approve: bool,
    by: &str,
    detail: Option<&str>,
    seq: i64,
    request: &polylogue_model::user::UserRequest,
) -> Result<()> {
    let at = request.at.unix_ms();
    let action = read(tx, id)?.ok_or_else(|| refused("unknown_chat_action"))?;
    if action.execution != RunsHere::Live {
        return Err(refused("not_awaiting_approval"));
    }
    let never_sent = began(&action).is_none();
    let (kind, phase) = match (action.status(at).0, approve) {
        (ChatStatus::AwaitingApproval, true) => (K::Approved, "queued"),
        (ChatStatus::Blocked | ChatStatus::Failed, true) if never_sent => (K::Resumed, "queued"),
        (ChatStatus::AwaitingApproval | ChatStatus::Blocked, false) => (K::Declined, "declined"),
        _ => {
            return Err(StoreError::Failed(polylogue_model::Failure::stated(
                "",
                polylogue_model::Cause::Request,
                polylogue_model::Code::Conflict,
                action.answer_conflict(),
            )));
        }
    };
    if !request.authorship.may_approve_chat() || by != "operator" {
        return Err(refused("operator_required"));
    }
    insert_event(
        tx,
        id,
        &event(
            &request.id,
            at,
            kind.as_str(),
            phase,
            detail,
            Some(by),
            None,
        ),
        seq,
    )
}

/// Appends one event after the action's last.
pub(crate) fn insert_event(
    conn: &Connection,
    action: &str,
    event: &ChatEvent,
    counter: i64,
) -> Result<()> {
    conn.execute(
        "INSERT INTO authored.chat_action_event(action, at, kind, phase, detail, by, receipt_json, request, commit_number)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
        params![
            action,
            event.at,
            event.kind,
            event.phase,
            event.detail,
            event.by,
            event.receipt.as_ref().map(serde_json::to_string).transpose()?,
            event.request,
            counter
        ],
    )?;
    Ok(())
}

#[cfg(test)]
mod tests;
