//! Signal checkpoints and delivery results share the authored source
//! transaction. The evaluator and delivery worker make the decisions; this
//! module stores them unchanged.
use crate::ConnExt as _;
use crate::OptionExt as _;
use crate::{Result, StoreError};
use polylogue_model::{
    DeliverySender,
    authored::{AuthoredEffect, DeliveryChange, DeliveryRecord, RunsHere},
    notice::{Checkpoint, Commit, EventRecord, Metadata},
    user::UserRequest,
};
use rusqlite::{Connection, params};
use shared_signals::notifications::Outlets;
use std::collections::{BTreeMap, BTreeSet};

pub(crate) fn checkpoint(conn: &Connection, evaluator: &str) -> Result<Option<Checkpoint>> {
    let body: Option<Vec<u8>> = conn.scalar_optional(
        "SELECT body FROM authored.notice_state WHERE evaluator=?1",
        [evaluator],
    )?;
    body.map(|body| crate::encoding::unpack_json(&body))
        .transpose()
}
pub(crate) fn metadata(conn: &Connection, id: &str) -> Result<Option<Metadata>> {
    let body: Option<Vec<u8>> = conn
        .scalar_optional("SELECT notice FROM authored.delivery WHERE id=?1", [id])?
        .flatten();
    body.map(|body| crate::encoding::unpack_json(&body))
        .transpose()
}
pub(crate) fn events(conn: &Connection, id: &str) -> Result<Vec<EventRecord>> {
    let mut query =
        conn.prepare("SELECT body FROM authored.notice_event WHERE delivery=?1 ORDER BY at, request, request_position")?;
    let rows = query.query_map([id], |r| r.get::<_, Vec<u8>>(0))?;
    rows.map(|body| crate::encoding::unpack_json(&body?))
        .collect()
}
fn check_pending_identity(value: &Metadata) -> Result<()> {
    let fired = &value.delivery.fired;
    if fired.id != fired.trigger.delivery_id()
        || value.notice.delivery_id != fired.id
        || value.notice.product != fired.trigger.rule.product
        || value.notice.current != fired.current
        || value.notice.outlets != Outlets::of(&value.delivery.decision)
    {
        return Err(StoreError::internal(
            "pending delivery identity disagrees with its trigger",
        ));
    }
    Ok(())
}
/// What a signal commit changes: its checkpoint, the deliveries it makes and
/// the events it records, with each delivery one of them is about.
pub(crate) fn resolve(
    conn: &Connection,
    request: &UserRequest,
    commit: &Commit,
) -> Result<AuthoredEffect> {
    if commit.checkpoint.owner != request.machine {
        return Err(StoreError::internal(
            "signal checkpoint evaluator differs from the accepting machine",
        ));
    }
    let prior = checkpoint(conn, &commit.checkpoint.owner)?
        .map(|s| s.identity())
        .transpose()?;
    if prior != commit.prior {
        return Err(StoreError::internal(
            "a signal checkpoint changed under its writer",
        ));
    }
    let mut ids = BTreeSet::new();
    let mut deliveries = BTreeMap::new();
    for pending in &commit.pending_delivery {
        check_pending_identity(&pending.metadata)?;
        if pending.record.sender != DeliverySender::Signal {
            return Err(StoreError::internal(
                "signal delivery must keep its typed sender",
            ));
        }
        let id = pending.metadata.delivery.id().to_owned();
        if !ids.insert(id.clone()) || pending.metadata.execution != RunsHere::Live {
            return Err(StoreError::internal(
                "each new pending delivery must have one live identity",
            ));
        }
        let at = polylogue_model::Timestamp::from_unix_ms(pending.metadata.delivery.at)
            .or_stored("signal time is out of range")?;
        let record = DeliveryRecord {
            id: id.clone(),
            signal: Some(pending.metadata.clone()),
            prepared: pending.record.clone(),
            at,
            events: Vec::new(),
        };
        if !crate::authored_records::delivery_stored(conn, &record)? {
            deliveries.insert(id, record);
        }
    }
    let mut events = Vec::with_capacity(commit.events.len());
    for (request_position, event) in commit.events.iter().enumerate() {
        let id = event.delivery_id();
        if !deliveries.contains_key(id) {
            let stored = crate::authored_records::prepared_delivery(conn, id)?
                .ok_or_else(|| StoreError::NotFound(format!("signal delivery {id}")))?;
            deliveries.insert(id.to_owned(), stored);
        }
        let base = deliveries[id].signal.as_ref().ok_or_else(|| {
            StoreError::internal(format!("delivery {id} is not a signal delivery"))
        })?;
        if let polylogue_model::notice::Event::HostDecision { delivery } = event
            && (delivery.fired.trigger != base.delivery.fired.trigger
                || delivery.id() != base.delivery.id())
        {
            return Err(StoreError::internal(
                "host signal decision changed occurrence identity",
            ));
        }
        events.push(EventRecord {
            request: request.id.clone(),
            request_position: crate::to_u64(
                request_position,
                "signal event request position overflow",
            )?,
            at: request.at,
            event: event.clone(),
        });
    }
    // Recorded effects order the events by delivery, then as committed.
    events.sort_by(|a, b| a.event.delivery_id().cmp(b.event.delivery_id()));
    Ok(AuthoredEffect {
        notice_checkpoints: vec![commit.checkpoint.clone()],
        notice_events: events,
        deliveries: deliveries
            .into_values()
            .map(|delivery| DeliveryChange {
                delivery,
                added_events: Vec::new(),
            })
            .collect(),
        ..AuthoredEffect::default()
    })
}
pub(crate) fn store_checkpoint(conn: &Connection, value: &Checkpoint, counter: i64) -> Result<()> {
    conn.execute("INSERT INTO authored.notice_state(evaluator,body,commit_number) VALUES(?1,?2,?3) ON CONFLICT(evaluator) DO UPDATE SET body=excluded.body,commit_number=excluded.commit_number",params![value.owner,crate::authored_records::pack(value)?,counter])?;
    Ok(())
}
fn request_position(value: &EventRecord) -> Result<i64> {
    crate::to_i64(
        value.request_position,
        "signal event request position exceeds SQLite range",
    )
}
pub(crate) fn insert_event(conn: &Connection, value: &EventRecord, counter: i64) -> Result<()> {
    if value.request.is_empty() {
        return Err(StoreError::internal("signal event identity is empty"));
    }
    let id = value.event.delivery_id();
    let old: Option<Vec<u8>> = conn.scalar_optional(
        "SELECT body FROM authored.notice_event WHERE request=?1 AND request_position=?2",
        params![value.request, request_position(value)?],
    )?;
    if let Some(old) = old {
        let old: EventRecord = crate::encoding::unpack_json(&old)?;
        return if old == *value {
            Ok(())
        } else {
            Err(StoreError::internal("a signal event identity was reused"))
        };
    }
    conn.execute("INSERT INTO authored.notice_event(request,request_position,delivery,at,body,commit_number) VALUES(?1,?2,?3,?4,?5,?6)",params![value.request,request_position(value)?,id,value.at.unix_ms(),crate::authored_records::pack(value)?,counter])?;
    Ok(())
}
/// Validate imported recorded histories before any row is applied.
pub(crate) fn validate(prepared: &polylogue_model::authored::PreparedRequest) -> Result<()> {
    let effect = &prepared.effect;
    let mut identities = BTreeSet::new();
    for change in &effect.deliveries {
        if let Some(metadata) = &change.delivery.signal {
            check_pending_identity(metadata)?;
            if change.delivery.id != metadata.delivery.id() {
                return Err(StoreError::internal("signal delivery row identity differs"));
            }
        }
    }
    for event in &effect.notice_events {
        let id = event.event.delivery_id();
        if event.request.is_empty() || !identities.insert((&event.request, event.request_position))
        {
            return Err(StoreError::internal(
                "signal event identity is empty or duplicated",
            ));
        }
        let metadata = effect
            .deliveries
            .iter()
            .find(|d| d.delivery.id == id)
            .and_then(|d| d.delivery.signal.as_ref())
            .or_stored("signal event has no recorded delivery")?;
        if let polylogue_model::notice::Event::HostDecision { delivery } = &event.event
            && delivery.fired.trigger != metadata.delivery.fired.trigger
        {
            return Err(StoreError::internal("signal decision changes occurrence"));
        }
    }
    match &prepared.request.write {
        polylogue_model::user::UserWrite::NoticeCommit(commit) => {
            if effect.notice_checkpoints.as_slice() != [commit.checkpoint.clone()] {
                return Err(StoreError::internal(
                    "signal checkpoint differs from recorded request",
                ));
            }
            for (request_position, event) in commit.events.iter().enumerate() {
                if !effect.notice_events.iter().any(|e| {
                    e.request == prepared.request.id
                        && e.request_position == request_position as u64
                        && &e.event == event
                }) {
                    return Err(StoreError::internal(
                        "signal receipt differs from recorded request",
                    ));
                }
            }
            if effect
                .notice_events
                .iter()
                .filter(|e| e.request == prepared.request.id)
                .count()
                != commit.events.len()
            {
                return Err(StoreError::internal(
                    "signal receipts beyond the recorded request",
                ));
            }
            for pending in &commit.pending_delivery {
                if !effect.deliveries.iter().any(|d| {
                    d.delivery.id == pending.metadata.delivery.id()
                        && d.delivery.signal.as_ref() == Some(&pending.metadata)
                        && d.delivery.prepared == pending.record
                }) {
                    return Err(StoreError::internal(
                        "pending delivery differs from recorded request",
                    ));
                }
            }
        }
        _ => {
            if !effect.notice_checkpoints.is_empty()
                || effect
                    .notice_events
                    .iter()
                    .any(|e| e.request == prepared.request.id)
            {
                return Err(StoreError::internal("signal changes lack a signal request"));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
