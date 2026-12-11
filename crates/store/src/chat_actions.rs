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

/// The report fields recorded for one chat action event.
pub(crate) struct ChatEventReport<'a> {
    pub request: &'a str,
    pub id: &'a str,
    pub at: i64,
    pub kind: &'a str,
    pub phase: &'a str,
    pub detail: Option<&'a str>,
    pub by: Option<&'a str>,
    pub receipt: Option<&'a serde_json::Value>,
    pub seq: i64,
}

use crate::{Reader, Result, StoreError};
use polylogue_model::BlobHash;
use polylogue_model::JsonExt;
use polylogue_model::authored::RunsHere;
use rusqlite::{Connection, OptionalExtension, params};

use polylogue_model::user::{
    ChatAction, ChatAttachment, ChatEvent, ChatStatus, NewChatAction, chat_outcome,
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
    ) -> Result<(ChatAttachment, Vec<u8>)> {
        use std::io::Read;
        let a = self
            .chat_action(action)?
            .ok_or_else(|| refused("unknown_chat_action"))?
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
                blob: BlobHash(
                    blob.try_into()
                        .map_err(|_| StoreError::stored(1, "invalid attachment blob"))?,
                ),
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
        request_hash: BlobHash(
            hash.try_into()
                .map_err(|_| StoreError::stored(1, "invalid request hash"))?,
        ),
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
        "awaiting_approval"
    } else {
        "queued"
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
pub(crate) fn claim(tx: &Connection, by: &str, at: i64, seq: i64, request: &str) -> Result<String> {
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
        &event(request, at, "claimed", "claimed", None, Some(by), None),
        seq,
    )?;
    Ok(id)
}

/// A report from the extension instance holding the claim.
pub(crate) fn report(tx: &Connection, report: ChatEventReport<'_>) -> Result<()> {
    let ChatEventReport {
        request,
        id,
        at,
        kind,
        phase,
        detail,
        by,
        receipt,
        seq,
    } = report;
    let by = by.ok_or_else(|| refused("not_the_claimant"))?;
    let action = read(tx, id)?.ok_or_else(|| refused("unknown_chat_action"))?;
    let next = chat_outcome(kind).ok_or_else(|| refused("unknown_outcome"))?;
    let (status, holder) = action.status(at);
    if status.finished() {
        return Err(refused("action_finished"));
    }
    let late_confirmation =
        next == Some(ChatStatus::Submitted) && action.unconfirmed_submitter(at) == Some(by);
    if holder != Some(by) && !late_confirmation {
        return Err(refused("not_the_claimant"));
    }
    if action.stage_only && next == Some(ChatStatus::Submitted) {
        return Err(refused("stage_only_action_cannot_submit"));
    }
    if late_confirmation {
        // This is the existing trusted extension's captured-turn report, not
        // renewed permission to act or an independent check against the index.
        let field = |key| {
            receipt
                .and_then(|receipt| receipt.get(key))
                .and_then(|value| value.as_str())
                .filter(|value| !value.trim().is_empty())
        };
        let (Some(conversation), Some(_turn)) = (field("conversation"), field("turn")) else {
            return Err(refused("submission_receipt_required"));
        };
        if action
            .request
            .str("conversation")
            .is_some_and(|requested| requested != conversation)
        {
            return Err(refused("submission_conversation_mismatch"));
        }
    }
    insert_event(
        tx,
        id,
        &event(request, at, kind, phase, detail, Some(by), receipt),
        seq,
    )
}

/// Choose the oldest pending hold. If the conversation has only answered
/// holds, the latest one explains why the new answer cannot be taken.
pub(crate) fn held_turn(
    conn: &Connection,
    session: &polylogue_model::SessionId,
    provider: &str,
    at: i64,
) -> Result<ChatAction> {
    let mut query = conn.prepare_cached(
        "SELECT id FROM authored.chat_action
         WHERE needs_approval AND json_extract(request_json, '$.provider') = ?1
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
        if action.status(at).0 == ChatStatus::AwaitingApproval {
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

/// The operator's approval or refusal of an exact held submit.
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
    if action.status(at).0 != ChatStatus::AwaitingApproval {
        return Err(refused("not_awaiting_approval"));
    }
    record_decision(tx, id, approve, by, detail, seq, request)
}

pub(crate) fn record_decision(
    tx: &Connection,
    id: &str,
    approve: bool,
    by: &str,
    detail: Option<&str>,
    seq: i64,
    request: &polylogue_model::user::UserRequest,
) -> Result<()> {
    let (kind, phase) = if approve {
        ("approved", "queued")
    } else {
        ("declined", "declined")
    };
    insert_event(
        tx,
        id,
        &event(
            &request.id,
            request.at.unix_ms(),
            kind,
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
