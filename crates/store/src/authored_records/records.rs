//! Typed authored row codecs shared by new writes and restore.
use super::*;
use crate::row::decode_name;
use crate::row::{Rows as _, row};
use polylogue_model::Timestamp;
use polylogue_model::authored::*;
use polylogue_model::user::{ChatAction, ImportJob, UserWrite};
use std::collections::BTreeSet;
use std::ops::ControlFlow;

row! {
    struct AuthoredIdRow {
        id: String,
    }
    statements {
        const ANNOTATIONS_AT = "SELECT id FROM authored.annotation WHERE commit_number=?1 ORDER BY id";
        const DELIVERIES_AT = "SELECT id FROM authored.delivery WHERE commit_number=?1
            UNION SELECT delivery FROM authored.delivery_event WHERE commit_number=?1 ORDER BY 1";
        const CHATS_AT = "SELECT id FROM authored.chat_action WHERE commit_number=?1
            UNION SELECT action FROM authored.chat_action_event WHERE commit_number=?1 ORDER BY 1";
        const IMPORT_JOBS_AT = "SELECT id FROM authored.import_job WHERE commit_number=?1
            UNION SELECT job FROM authored.import_job_event WHERE commit_number=?1 ORDER BY 1";
    }
}

row! {
    struct SavedRowsRow {
        name: Option<String>,
        query: String,
        ran_at: i64,
        read_position: String,
    }
    statements {
        const OF_ID = "SELECT name,query,ran_at,read_position FROM authored.saved_result WHERE id=?1";
    }
}

row! {
    struct DeliveryEventRow {
        outcome: String,
        at: i64,
        detail: Option<String>,
        request: String,
        channel: Option<String>,
        reason: Option<String>,
    }
    statements {
        const OF_DELIVERY = "SELECT outcome,at,detail,request,channel,reason FROM authored.delivery_event
            WHERE delivery=?1 ORDER BY at,request";
        const OF_DELIVERY_AT = "SELECT outcome,at,detail,request,channel,reason FROM authored.delivery_event
            WHERE delivery=?1 AND commit_number=?2 ORDER BY at,request";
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
    }
    statements {
        const OF_ID = "SELECT recipient_kind,recipient_id,sender,event,cwd,at,body,refs_json,left_out_json,read_position,channel,control
            FROM authored.delivery WHERE id=?1";
    }
}

row! {
    /// The request that wrote an event in one commit.
    struct EventRequestRow {
        request: String,
    }
    statements {
        const OF_CHAT_AT = "SELECT request FROM authored.chat_action_event
            WHERE action=?1 AND commit_number=?2 ORDER BY at, request";
        const OF_IMPORT_JOB_AT = "SELECT request FROM authored.import_job_event
            WHERE job=?1 AND commit_number=?2 ORDER BY at, request";
    }
}

/// The events of `all` that the requests in `added` wrote, in their stored order.
fn added<T: Clone>(
    all: &[T],
    added: Vec<EventRequestRow>,
    request: impl Fn(&T) -> &str,
    what: &str,
) -> Result<Vec<T>> {
    added
        .into_iter()
        .map(|row| {
            all.iter()
                .find(|event| request(event) == row.request)
                .cloned()
                .ok_or_else(|| {
                    StoreError::stored_data(format!(
                        "{what} event {} is not read back",
                        row.request
                    ))
                })
        })
        .collect()
}
fn time(at: i64) -> Result<Timestamp> {
    Timestamp::from_unix_ms(at).or_stored("authored timestamp is out of range")
}
/// The saved result a Save request wrote, carrying the reply body the
/// request holds: the stored rows are that body taken apart.
fn saved_result(conn: &Connection, id: &str, rows_json: &str) -> Result<SavedResult> {
    let row = conn.one(&SavedRowsRow::OF_ID, [id])?;
    Ok(SavedResult {
        id: id.into(),
        name: row.name,
        query: row.query,
        ran_at: time(row.ran_at)?,
        read_position: row.read_position,
        rows_json: rows_json.to_owned(),
    })
}
fn delivery_events(
    conn: &Connection,
    id: &str,
    counter: Option<i64>,
) -> Result<Vec<DeliveryEvent>> {
    delivery_events_from(conn, id, counter)
}
pub(crate) fn delivery_events_from(
    conn: &Connection,
    id: &str,
    counter: Option<i64>,
) -> Result<Vec<DeliveryEvent>> {
    let mut events = Vec::new();
    let mut add_event = |row: DeliveryEventRow| {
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
            },
        });
        Ok(ControlFlow::Continue(()))
    };
    let _ = match counter {
        Some(counter) => conn.each(
            &DeliveryEventRow::OF_DELIVERY_AT,
            params![id, counter],
            &mut add_event,
        )?,
        None => conn.each(&DeliveryEventRow::OF_DELIVERY, [id], &mut add_event)?,
    };
    Ok(events)
}
fn delivery(conn: &Connection, id: &str) -> Result<DeliveryRecord> {
    delivery_from(conn, id)
}
pub(crate) fn delivery_from(conn: &Connection, id: &str) -> Result<DeliveryRecord> {
    let row = conn.one(&DeliveryRow::OF_ID, [id])?;
    let sender = decode_name(2, row.sender)?;
    let event = decode_name(3, row.event)?;
    Ok(DeliveryRecord {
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
        },
        at: time(row.at)?,
        events: delivery_events_from(conn, id, None)?,
    })
}

pub(crate) fn capture(
    conn: &Connection,
    request: &UserRequest,
    counter: i64,
) -> Result<AuthoredEffect> {
    let mut effect = AuthoredEffect::default();
    for AuthoredIdRow { id } in conn.all(&AuthoredIdRow::ANNOTATIONS_AT, [counter])? {
        let row = crate::annotations::get(conn, &id)?.ok_or_else(|| StoreError::NotFound(id))?;
        effect.annotations.push(row.fact);
    }
    if let UserWrite::Save(save) = &request.write {
        effect
            .saved_rows
            .push(saved_result(conn, &request.id, &save.rows_json)?);
    }
    let mut delivery_ids: BTreeSet<String> = conn
        .all(&AuthoredIdRow::DELIVERIES_AT, [counter])?
        .into_iter()
        .map(|row| row.id)
        .collect();
    delivery_ids.extend(crate::notices::capture(
        conn,
        request,
        counter,
        &mut effect,
    )?);
    for id in delivery_ids {
        effect.deliveries.push(DeliveryChange {
            delivery: delivery(conn, &id)?,
            added_events: delivery_events(conn, &id, Some(counter))?,
        });
    }
    for AuthoredIdRow { id } in conn.all(&AuthoredIdRow::CHATS_AT, [counter])? {
        let action = crate::chat_actions::read(conn, &id)?
            .ok_or_else(|| StoreError::NotFound(id.clone()))?;
        let added_events = added(
            &action.events,
            conn.all(&EventRequestRow::OF_CHAT_AT, params![id, counter])?,
            |event| &event.request,
            "chat action",
        )?;
        effect.chats.push(ChatChange {
            action,
            added_events,
        });
    }
    for AuthoredIdRow { id } in conn.all(&AuthoredIdRow::IMPORT_JOBS_AT, [counter])? {
        let job =
            crate::import_jobs::read(conn, &id)?.ok_or_else(|| StoreError::NotFound(id.clone()))?;
        let added_events = added(
            &job.events,
            conn.all(&EventRequestRow::OF_IMPORT_JOB_AT, params![id, counter])?,
            |event| &event.request,
            "import job",
        )?;
        effect
            .import_jobs
            .push(ImportJobChange { job, added_events });
    }
    effect.alternates = crate::alternates::capture(conn, request, counter)?;
    Ok(effect)
}

/// Every saved result passes here: its reply body is taken apart by the one
/// decoder into the header row and one row per reply row, so every later
/// read pages it by ordinal.
pub(crate) fn insert_saved_result(
    conn: &Connection,
    value: &SavedResult,
    counter: i64,
) -> Result<()> {
    let decoded = crate::selection::decode_saved_result_body(&value.id, &value.rows_json)?;
    let source = &decoded.source;
    conn.execute(
        "INSERT INTO authored.saved_result(id,name,query,ran_at,read_position,unit,shape,columns_json,
             match_columns_json,output_json,row_identity,coverage_json,row_count,commit_number)
         VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14)",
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
            counter
        ],
    )?;
    let mut insert = conn.prepare_cached(
        "INSERT INTO authored.saved_result_row(result,part,ordinal,identity_json,values_json)
         VALUES(?1,?2,?3,?4,?5)",
    )?;
    for (part, rows) in [("rows", &decoded.rows), ("matches", &decoded.matches)] {
        for (ordinal, row) in rows.iter().enumerate() {
            insert.execute(params![
                value.id,
                part,
                crate::to_i64(ordinal, "saved result row ordinal is out of range")?,
                row.identity,
                row.values
            ])?;
        }
    }
    Ok(())
}
pub(crate) fn insert_delivery(
    conn: &Connection,
    value: &DeliveryRecord,
    counter: i64,
    historical: bool,
) -> Result<()> {
    let d = &value.prepared;
    let existing: bool = conn
        .prepare("SELECT 1 FROM authored.delivery WHERE id=?1")?
        .exists([&value.id])?;
    if existing {
        let old = delivery(conn, &value.id)?;
        let mut old_signal = old.signal;
        let mut new_signal = value.signal.clone();
        for signal in [&mut old_signal, &mut new_signal].into_iter().flatten() {
            signal.execution = RunsHere::Historical;
        }
        if old.prepared != value.prepared || old.at != value.at || old_signal != new_signal {
            return Err(StoreError::Conflict(value.id.clone()));
        }
        return Ok(());
    }
    // A restored delivery is history: its act never runs here, whatever
    // events it lacks.
    let execution = if historical {
        RunsHere::Historical
    } else {
        RunsHere::Live
    };
    conn.execute("INSERT INTO authored.delivery(id,recipient_kind,recipient_id,sender,event,cwd,at,content_hash,bytes,body,refs_json,left_out_json,commit_number,read_position,execution,channel,control) VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16,?17)",params![value.id,d.recipient_kind,d.recipient_id,d.sender.as_str(),d.event.as_str(),d.cwd,value.at.unix_ms(),&blake3::hash(d.text.as_bytes()).as_bytes()[..],crate::to_i64(d.text.len(), "delivery size is out of range")?,crate::encoding::pack_text(&d.text)?,serde_json::to_string(&d.refs)?,serde_json::to_string(&d.left_out)?,counter,d.read_position.as_ref().map(ToString::to_string),execution.as_str(),d.channel.map(|c| c.as_str()),d.control.as_ref().map(serde_json::to_string).transpose()?])?;
    if let Some(mut signal) = value.signal.clone() {
        if historical {
            signal.execution = RunsHere::Historical;
        }
        conn.execute(
            "UPDATE authored.delivery SET notice=?2 WHERE id=?1",
            params![value.id, pack(&signal)?],
        )?;
    }
    Ok(())
}
/// Inserts the events of `events` that `known` lacks, by request identity;
/// a known request with another event is refused.
fn append_new<E: PartialEq>(
    known: &[E],
    events: &[E],
    request: impl Fn(&E) -> &str,
    mut insert: impl FnMut(&E) -> Result<()>,
) -> Result<()> {
    for event in events {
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
pub(crate) fn insert_delivery_event(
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
    conn.execute("INSERT INTO authored.delivery_event(delivery,outcome,at,detail,request,commit_number,channel,reason) VALUES(?1,?2,?3,?4,?5,?6,?7,?8)",params![delivery,facts.outcome.as_str(),event.at.unix_ms(),facts.detail,event.request,counter,facts.channel.map(|c| c.as_str()),facts.reason.as_ref().map(serde_json::to_string).transpose()?])?;
    Ok(())
}
fn append_delivery(
    conn: &Connection,
    id: &str,
    events: &[DeliveryEvent],
    counter: i64,
) -> Result<()> {
    let known = delivery_events(conn, id, None)?;
    append_new(
        &known,
        events,
        |e| &e.request,
        |event| insert_delivery_event(conn, id, event, counter),
    )
}
fn insert_chat(
    conn: &Connection,
    value: &ChatAction,
    counter: i64,
    historical: bool,
) -> Result<()> {
    if let Some(old) = crate::chat_actions::read(conn, &value.id)? {
        if old.request_key != value.request_key
            || old.request_hash != value.request_hash
            || old.request != value.request
            || old.stage_only != value.stage_only
            || old.needs_approval != value.needs_approval
            || old.created_at != value.created_at
            || old.attachments != value.attachments
        {
            return Err(StoreError::Conflict(value.id.clone()));
        }
        return Ok(());
    }
    let mut value = value.clone();
    if historical {
        value.execution = RunsHere::Historical;
    }
    crate::chat_actions::insert(conn, &value, counter)
}
fn append_chat(
    conn: &Connection,
    id: &str,
    events: &[polylogue_model::user::ChatEvent],
    counter: i64,
) -> Result<()> {
    let known = crate::chat_actions::read(conn, id)?
        .ok_or_else(|| StoreError::NotFound(id.into()))?
        .events;
    append_new(
        &known,
        events,
        |e| &e.request,
        |event| crate::chat_actions::insert_event(conn, id, event, counter),
    )
}
fn insert_import_job(
    conn: &Connection,
    value: &ImportJob,
    counter: i64,
    historical: bool,
) -> Result<()> {
    if let Some(old) = crate::import_jobs::read(conn, &value.id)? {
        if old.provider != value.provider
            || old.since != value.since
            || old.created_at != value.created_at
        {
            return Err(StoreError::Conflict(value.id.clone()));
        }
        return Ok(());
    }
    let mut value = value.clone();
    if historical {
        value.execution = RunsHere::Historical;
    }
    crate::import_jobs::insert(conn, &value, counter)
}
fn append_import_job_events(
    conn: &Connection,
    id: &str,
    events: &[polylogue_model::user::ImportJobEvent],
    counter: i64,
) -> Result<()> {
    let known = crate::import_jobs::read(conn, id)?
        .ok_or_else(|| StoreError::NotFound(id.into()))?
        .events;
    append_new(
        &known,
        events,
        |e| &e.request,
        |event| crate::import_jobs::insert_event(conn, id, event, counter),
    )
}

pub(super) fn apply(
    conn: &Connection,
    effect: &AuthoredEffect,
    counter: i64,
    historical: bool,
) -> Result<()> {
    crate::alternates::apply(conn, &effect.alternates, counter)?;
    crate::annotations::apply(conn, &effect.annotations, counter)?;
    for value in &effect.saved_rows {
        insert_saved_result(conn, value, counter)?;
    }
    for value in &effect.deliveries {
        insert_delivery(conn, &value.delivery, counter, historical)?;
        append_delivery(conn, &value.delivery.id, &value.delivery.events, counter)?;
    }
    for value in &effect.chats {
        insert_chat(conn, &value.action, counter, historical)?;
        append_chat(conn, &value.action.id, &value.action.events, counter)?;
    }
    crate::notices::apply(conn, effect, counter, historical)?;
    for value in &effect.import_jobs {
        insert_import_job(conn, &value.job, counter, historical)?;
        append_import_job_events(conn, &value.job.id, &value.job.events, counter)?;
    }
    Ok(())
}

#[cfg(test)]
pub(crate) fn declared_rows(check: &mut crate::row::Check<'_>) {
    check.row::<AuthoredIdRow>();
    check.row::<SavedRowsRow>();
    check.row::<DeliveryEventRow>();
    check.row::<DeliveryRow>();
    check.row::<EventRequestRow>();
}
