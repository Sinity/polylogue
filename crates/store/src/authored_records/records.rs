//! Typed authored row codecs, and the one insertion of a resolved effect that
//! new writes and restore share.
use super::*;
use crate::row::decode_name;
use crate::row::{Rows as _, row};
use polylogue_model::Timestamp;
use polylogue_model::authored::*;
use polylogue_model::user::ImportJob;
use std::ops::ControlFlow;

row! {
    struct DeliveryEventRow {
        outcome: String,
        at: i64,
        detail: Option<String>,
        request: String,
        channel: Option<String>,
        reason: Option<String>,
        chat: Option<String>,
    }
    statements {
        const OF_DELIVERY = concat!("SELECT outcome,at,detail,request,channel,reason,chat FROM authored.delivery_event ev
            WHERE delivery=?1 ORDER BY ", event_order!("(SELECT execution FROM authored.delivery WHERE id=?1)", "ev", ""));
    }
}

row! {
    struct DeliveryRow {
        recipient_kind: String,
        recipient_id: Option<String>,
        sender: String,
        event: String,
        cwd: Option<String>,
        at: i64,
        body: Vec<u8>,
        refs_json: String,
        left_out_json: String,
        read_position: Option<String>,
        channel: Option<String>,
        control: Option<String>,
        chat: Option<String>,
    }
    statements {
        const OF_ID = "SELECT recipient_kind,recipient_id,sender,event,cwd,at,body,refs_json,left_out_json,read_position,channel,control,chat
            FROM authored.delivery WHERE id=?1";
    }
}

fn time(at: i64) -> Result<Timestamp> {
    Timestamp::from_unix_ms(at).or_stored("authored timestamp is out of range")
}
pub(crate) fn delivery_events(conn: &Connection, id: &str) -> Result<Vec<DeliveryEvent>> {
    let mut events = Vec::new();
    let _flow = conn.each(&DeliveryEventRow::OF_DELIVERY, [id], |row| {
        events.push(DeliveryEvent {
            request: row.request,
            at: time(row.at)?,
            facts: DeliveryFacts {
                outcome: decode_name(0, row.outcome)?,
                channel: row.channel.map(|name| decode_name(4, name)).transpose()?,
                reason: row
                    .reason
                    .map(|json| serde_json::from_str(&json))
                    .transpose()?,
                detail: row.detail,
                chat: row
                    .chat
                    .map(|json| serde_json::from_str(&json))
                    .transpose()?,
            },
        });
        Ok(ControlFlow::Continue(()))
    })?;
    Ok(events)
}
/// One delivery with all its events.
pub(crate) fn delivery_from(conn: &Connection, id: &str) -> Result<DeliveryRecord> {
    known_delivery(conn, id)?.ok_or_else(|| StoreError::NotFound(format!("delivery {id}")))
}
pub(crate) fn known_delivery(conn: &Connection, id: &str) -> Result<Option<DeliveryRecord>> {
    let Some(mut known) = prepared_delivery(conn, id)? else {
        return Ok(None);
    };
    known.events = delivery_events(conn, id)?;
    Ok(Some(known))
}
/// One delivery as it was prepared, without its events.
pub(crate) fn prepared_delivery(conn: &Connection, id: &str) -> Result<Option<DeliveryRecord>> {
    let Some(row) = conn.maybe(&DeliveryRow::OF_ID, [id])? else {
        return Ok(None);
    };
    let sender = decode_name(2, row.sender)?;
    let event = decode_name(3, row.event)?;
    Ok(Some(DeliveryRecord {
        signal: crate::notices::metadata(conn, id)?,
        id: id.into(),
        prepared: polylogue_model::user::Delivery {
            recipient_kind: row.recipient_kind,
            recipient_id: row.recipient_id,
            sender,
            event,
            cwd: row.cwd,
            text: crate::encoding::unpack_text(&row.body)?,
            refs: serde_json::from_str(&row.refs_json)?,
            left_out: serde_json::from_str(&row.left_out_json)?,
            read_position: row
                .read_position
                .map(|text| {
                    polylogue_model::ReadPosition::parse(&text).ok_or_else(|| {
                        StoreError::stored_data(format!(
                            "delivery {id} has an unreadable read position {text:?}"
                        ))
                    })
                })
                .transpose()?,
            channel: row.channel.map(|name| decode_name(10, name)).transpose()?,
            control: row
                .control
                .map(|json| serde_json::from_str(&json))
                .transpose()?,
            chat: row
                .chat
                .map(|json| serde_json::from_str(&json))
                .transpose()?,
        },
        at: time(row.at)?,
        events: Vec::new(),
    }))
}

/// Every saved result passes here: its reply body is taken apart by the one
/// decoder into the header row and one row per reply row, so every later
/// read pages it by ordinal.
pub(crate) fn insert_saved_result(
    conn: &Connection,
    value: &SavedResult,
    counter: i64,
    parts: Option<crate::selection::SavedParts<'_>>,
) -> Result<()> {
    let decoded = match parts {
        Some(parts) => parts,
        None => crate::selection::decode_saved_result_body(&value.id, &value.rows_json)?,
    };
    let source = &decoded.source;
    conn.execute(
        "INSERT INTO authored.saved_result(id,name,query,ran_at,read_position,unit,shape,columns_json,
             match_columns_json,output_json,row_identity,coverage_json,row_count,commit_number,origin_json)
         VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15)",
        params![
            value.id,
            value.name,
            value.query,
            value.ran_at.unix_ms(),
            value.read_position,
            source.unit,
            source.shape
                .map(|shape| serde_json::to_value(shape).map(|v| v.as_str().map(str::to_owned)))
                .transpose()?
                .flatten(),
            serde_json::to_string(&source.columns)?,
            serde_json::to_string(&source.match_columns)?,
            serde_json::to_string(&source.output_metadata)?,
            source.row_identity,
            decoded.coverage,
            crate::to_i64(decoded.rows.len(), "saved result row count is out of range")?,
            counter,
            value.origin.as_ref().map(serde_json::to_string).transpose()?
        ],
    )?;
    let mut insert = conn.prepare_cached(
        "INSERT INTO authored.saved_result_row(result,part,ordinal,identity_json,values_json)
         VALUES(?1,?2,?3,?4,?5)",
    )?;
    for (part, rows, identities) in [
        ("rows", decoded.rows, decoded.identities),
        ("matches", decoded.matches, None),
    ] {
        for (ordinal, row) in rows.iter().enumerate() {
            insert.execute(params![
                value.id,
                part,
                crate::to_i64(ordinal, "saved result row ordinal is out of range")?,
                identities.as_ref().map(|all| all[ordinal].get()),
                row.get()
            ])?;
        }
    }
    Ok(())
}
/// Whether this delivery is stored already. Another one under its ID is a
/// conflict; where it may run is this archive's own fact.
pub(crate) fn delivery_stored(conn: &Connection, value: &DeliveryRecord) -> Result<bool> {
    let Some(old) = prepared_delivery(conn, &value.id)? else {
        return Ok(false);
    };
    let mut old_signal = old.signal;
    let mut new_signal = value.signal.clone();
    for signal in [&mut old_signal, &mut new_signal].into_iter().flatten() {
        signal.execution = RunsHere::Historical;
    }
    if old.prepared != value.prepared || old.at != value.at || old_signal != new_signal {
        return Err(StoreError::Conflict(value.id.clone()));
    }
    Ok(true)
}

fn insert_delivery(
    conn: &Connection,
    value: &DeliveryRecord,
    counter: i64,
    execution: RunsHere,
) -> Result<()> {
    if delivery_stored(conn, value)? {
        return Ok(());
    }
    let d = &value.prepared;
    conn.execute("INSERT INTO authored.delivery(id,recipient_kind,recipient_id,sender,event,cwd,at,content_hash,bytes,body,refs_json,left_out_json,commit_number,read_position,execution,channel,control,chat) VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16,?17,?18)",params![value.id,d.recipient_kind,d.recipient_id,d.sender.as_str(),d.event.as_str(),d.cwd,value.at.unix_ms(),&blake3::hash(d.text.as_bytes()).as_bytes()[..],crate::to_i64(d.text.len(), "delivery size is out of range")?,crate::encoding::pack_text(&d.text)?,serde_json::to_string(&d.refs)?,serde_json::to_string(&d.left_out)?,counter,d.read_position.as_ref().map(ToString::to_string),execution.as_str(),d.channel.map(|c| c.as_str()),d.control.as_ref().map(serde_json::to_string).transpose()?,d.chat.as_ref().map(serde_json::to_string).transpose()?])?;
    if let Some(mut signal) = value.signal.clone() {
        signal.execution = execution;
        conn.execute(
            "UPDATE authored.delivery SET notice=?2 WHERE id=?1",
            params![value.id, pack(&signal)?],
        )?;
    }
    Ok(())
}
/// Inserts the events a request's change carries that `known` lacks, by
/// request identity; a known request with another event is refused. `earlier`
/// is empty except in a change stored when each still repeated its record's
/// whole history, which may be all a bundle has of those events.
fn append_new<E: PartialEq>(
    known: &[E],
    earlier: &[E],
    added: &[E],
    request: impl Fn(&E) -> &str,
    mut insert: impl FnMut(&E) -> Result<()>,
) -> Result<()> {
    let added = added.iter().filter(|event| !earlier.contains(event));
    for event in earlier.iter().chain(added) {
        match known.iter().find(|old| request(old) == request(event)) {
            Some(old) if old != event => {
                return Err(StoreError::Conflict(request(event).to_owned()));
            }
            Some(_) => {}
            None => insert(event)?,
        }
    }
    Ok(())
}

/// One delivery event row, keyed by the request that recorded it.
fn insert_delivery_event(
    conn: &Connection,
    delivery: &str,
    event: &DeliveryEvent,
    counter: i64,
) -> Result<()> {
    let facts = &event.facts;
    // A `not_sent` recorded before reasons were typed has none.
    if facts.reason.is_some() && facts.outcome != polylogue_model::DeliveryOutcome::NotSent {
        return Err(StoreError::Invalid(format!(
            "delivery {delivery}: a reason goes only with `not_sent`, not with `{}`",
            facts.outcome.as_str()
        )));
    }
    conn.execute("INSERT INTO authored.delivery_event(delivery,outcome,at,detail,request,commit_number,channel,reason,chat) VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9)",params![delivery,facts.outcome.as_str(),event.at.unix_ms(),facts.detail,event.request,counter,facts.channel.map(|c| c.as_str()),facts.reason.as_ref().map(serde_json::to_string).transpose()?,facts.chat.as_ref().map(serde_json::to_string).transpose()?])?;
    Ok(())
}
fn append_delivery(conn: &Connection, change: &DeliveryChange, counter: i64) -> Result<()> {
    let id = &change.delivery.id;
    let known = delivery_events(conn, id)?;
    let steps = change.delivery.events.iter().chain(&change.added_events);
    crate::chat_turns::refuse_foreign_steps(conn, id, &known, steps)?;
    append_new(
        &known,
        &change.delivery.events,
        &change.added_events,
        |e| &e.request,
        |event| insert_delivery_event(conn, id, event, counter),
    )
}
fn insert_import_job(
    conn: &Connection,
    value: &ImportJob,
    counter: i64,
    execution: RunsHere,
) -> Result<()> {
    if let Some(old) = crate::import_jobs::header(conn, &value.id)? {
        if old.provider != value.provider
            || old.since != value.since
            || old.created_at != value.created_at
        {
            return Err(StoreError::Conflict(value.id.clone()));
        }
        return Ok(());
    }
    let value = ImportJob {
        execution,
        ..value.clone()
    };
    crate::import_jobs::insert(conn, &value, counter)
}
fn append_import_job_events(
    conn: &Connection,
    change: &ImportJobChange,
    counter: i64,
) -> Result<()> {
    let id = &change.job.id;
    let known = crate::import_jobs::read(conn, id)?
        .ok_or_else(|| StoreError::NotFound(id.into()))?
        .events;
    append_new(
        &known,
        &change.job.events,
        &change.added_events,
        |e| &e.request,
        |event| crate::import_jobs::insert_event(conn, id, event, counter),
    )
}

/// Inserts what a resolved request changed. The rows of one accepted elsewhere
/// are history here: their actions never run, their events can be partly
/// known, and their checkpoints are not this host's. The annotations of one
/// accepted here are stored already, because each of its statements is
/// resolved against the ones before it ([`crate::annotations`]).
pub(super) fn insert(
    conn: &Connection,
    effect: &AuthoredEffect,
    counter: i64,
    execution: RunsHere,
    mut saved: Option<crate::selection::SavedParts<'_>>,
) -> Result<()> {
    let restored = execution == RunsHere::Historical;
    let annotations = if restored {
        effect.annotations.as_slice()
    } else {
        &[]
    };
    crate::annotations::apply_revisions(conn, annotations, &effect.alternates, counter)?;
    // A live Save resolved its one body to report its exact row count.
    // Restored results arrive as recorded bytes.
    for value in &effect.saved_rows {
        insert_saved_result(conn, value, counter, saved.take())?;
    }
    for change in &effect.deliveries {
        insert_delivery(conn, &change.delivery, counter, execution)?;
        if restored {
            append_delivery(conn, change, counter)?;
        } else {
            for event in &change.added_events {
                insert_delivery_event(conn, &change.delivery.id, event, counter)?;
            }
        }
    }
    for event in &effect.notice_events {
        crate::notices::insert_event(conn, event, counter)?;
    }
    if !restored {
        for checkpoint in &effect.notice_checkpoints {
            crate::notices::store_checkpoint(conn, checkpoint, counter)?;
        }
    }
    for change in &effect.import_jobs {
        insert_import_job(conn, &change.job, counter, execution)?;
        if restored {
            append_import_job_events(conn, change, counter)?;
        } else {
            for event in &change.added_events {
                crate::import_jobs::insert_event(conn, &change.job.id, event, counter)?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
pub(crate) fn declared_rows(check: &mut crate::row::Check<'_>) {
    check.row::<DeliveryEventRow>();
    check.row::<DeliveryRow>();
}
