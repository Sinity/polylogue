//! Typed authored row codecs shared by preparation, confirmation and restore.
use super::*;
use crate::ConnExt as _;
use crate::encoding::decode_name;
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
        const ANNOTATIONS_AT = "SELECT id FROM @source.annotation WHERE commit_seq=?1 ORDER BY id";
        const DELIVERIES_AT = "SELECT id FROM @source.delivery WHERE commit_seq=?1
            UNION SELECT delivery FROM @source.delivery_event WHERE commit_seq=?1 ORDER BY 1";
        const CHATS_AT = "SELECT id FROM @source.chat_action WHERE commit_seq=?1
            UNION SELECT action FROM @source.chat_action_event WHERE commit_seq=?1 ORDER BY 1";
        const IMPORT_JOBS_AT = "SELECT id FROM @source.import_job WHERE commit_seq=?1
            UNION SELECT job FROM @source.import_job_event WHERE commit_seq=?1 ORDER BY 1";
        const KEPT_RESULTS = "SELECT id FROM @source.saved_rows ORDER BY id";
        const DELIVERIES = "SELECT id FROM @source.delivery ORDER BY id";
        const CHATS = "SELECT id FROM @source.chat_action ORDER BY id";
        const IMPORT_JOBS = "SELECT id FROM @source.import_job ORDER BY id";
    }
}

row! {
    struct KeptResultRow {
        name: Option<String>,
        query: String,
        ran_at: i64,
        read_position: String,
        rows_json: String,
    }
    statements {
        const OF_ID = "SELECT name,query,ran_at,read_position,rows_json FROM @source.saved_rows WHERE id=?1";
    }
}

row! {
    struct DeliveryEventRow {
        outcome: String,
        at: i64,
        detail: Option<String>,
        request: String,
    }
    statements {
        const OF_DELIVERY = "SELECT outcome,at,detail,request FROM @source.delivery_event
            WHERE delivery=?1 ORDER BY at,outcome";
        const OF_DELIVERY_AT = "SELECT outcome,at,detail,request FROM @source.delivery_event
            WHERE delivery=?1 AND commit_seq=?2 ORDER BY at,outcome";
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
        prepared_position: Option<i64>,
    }
    statements {
        const OF_ID = "SELECT recipient_kind,recipient_id,sender,event,cwd,at,body,refs_json,left_out_json,prepared_position
            FROM @source.delivery WHERE id=?1";
    }
}

row! {
    struct EventPositionRow {
        position: i64,
    }
    statements {
        const OF_CHAT_AT = "SELECT position FROM @source.chat_action_event
            WHERE action=?1 AND commit_seq=?2 ORDER BY position";
        const OF_IMPORT_JOB_AT = "SELECT position FROM @source.import_job_event
            WHERE job=?1 AND commit_seq=?2 ORDER BY position";
    }
}

row! {
    struct ClientRequestRow {
        id: String,
        content_hash: Vec<u8>,
        created_at: i64,
        request: Vec<u8>,
        outcome: Option<Vec<u8>>,
        effect: Option<Vec<u8>>,
    }
    statements {
        const ALL = "SELECT id,content_hash,created_at,request,outcome,effect FROM @source.client_request ORDER BY id";
    }
}

fn event_index(n: i64) -> Result<usize> {
    usize::try_from(n.checked_sub(1).or_stored("event order is out of range")?)
        .or_stored("event order starts at one")
}
fn time(at: i64) -> Result<Timestamp> {
    Timestamp::from_unix_ms(at).or_stored("authored timestamp is out of range")
}
fn kept(conn: &Connection, id: &str) -> Result<KeptResult> {
    let source = Source::reading(conn)?;
    let row = conn.one(&KeptResultRow::OF_ID.at_source(source), [id])?;
    Ok(KeptResult {
        id: id.into(),
        name: row.name,
        query: row.query,
        ran_at: time(row.ran_at)?,
        read_position: row.read_position,
        rows_json: row.rows_json,
    })
}
fn delivery_events(
    conn: &Connection,
    id: &str,
    counter: Option<i64>,
) -> Result<Vec<DeliveryEvent>> {
    delivery_events_from(conn, Source::reading(conn)?, id, counter)
}
pub(crate) fn delivery_events_from(
    conn: &Connection,
    source: Source,
    id: &str,
    counter: Option<i64>,
) -> Result<Vec<DeliveryEvent>> {
    let mut events = Vec::new();
    let mut add_event = |row: DeliveryEventRow| {
        events.push(DeliveryEvent {
            request: row.request,
            outcome: serde_json::from_value(serde_json::Value::String(row.outcome))?,
            at: time(row.at)?,
            detail: row.detail,
        });
        Ok(ControlFlow::Continue(()))
    };
    let _ = match counter {
        Some(counter) => conn.each(
            &DeliveryEventRow::OF_DELIVERY_AT.at_source(source),
            params![id, counter],
            &mut add_event,
        )?,
        None => conn.each(
            &DeliveryEventRow::OF_DELIVERY.at_source(source),
            [id],
            &mut add_event,
        )?,
    };
    Ok(events)
}
fn delivery(conn: &Connection, id: &str) -> Result<DeliveryRecord> {
    delivery_from(conn, Source::reading(conn)?, id)
}
pub(super) fn delivery_from(conn: &Connection, source: Source, id: &str) -> Result<DeliveryRecord> {
    let row = conn.one(&DeliveryRow::OF_ID.at_source(source), [id])?;
    let sender = decode_name(2, row.sender)?;
    let event = decode_name(3, row.event)?;
    Ok(DeliveryRecord {
        signal: crate::signals::metadata(conn, source, id)?,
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
            prepared_position: row.prepared_position,
        },
        at: time(row.at)?,
        events: delivery_events_from(conn, source, id, None)?,
    })
}

pub(super) fn capture(
    conn: &Connection,
    request: &UserRequest,
    counter: i64,
) -> Result<AuthoredEffect> {
    let source = Source::of(conn)?;
    let mut effect = AuthoredEffect::default();
    for AuthoredIdRow { id } in
        conn.all(&AuthoredIdRow::ANNOTATIONS_AT.at_source(source), [counter])?
    {
        let row = crate::annotations::get(conn, &id)?.ok_or_else(|| StoreError::NotFound(id))?;
        effect.annotations.push(row.fact);
    }
    if let UserWrite::Save(_) = &request.write {
        effect.saved_rows.push(kept(conn, &request.id)?);
    }
    let mut delivery_ids: BTreeSet<String> = conn
        .all(&AuthoredIdRow::DELIVERIES_AT.at_source(source), [counter])?
        .into_iter()
        .map(|row| row.id)
        .collect();
    delivery_ids.extend(crate::signals::capture(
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
    for AuthoredIdRow { id } in conn.all(&AuthoredIdRow::CHATS_AT.at_source(source), [counter])? {
        let action = crate::chat_actions::read(conn, source.prefix(), &id)?
            .ok_or_else(|| StoreError::NotFound(id.clone()))?;
        let positions = conn.all(
            &EventPositionRow::OF_CHAT_AT.at_source(source),
            params![id, counter],
        )?;
        let added_events = positions
            .into_iter()
            .map(|row| {
                action
                    .events
                    .get(event_index(row.position)?)
                    .cloned()
                    .or_stored("chat event order has a gap")
            })
            .collect::<Result<_>>()?;
        effect.chats.push(ChatChange {
            action,
            added_events,
        });
    }
    for AuthoredIdRow { id } in
        conn.all(&AuthoredIdRow::IMPORT_JOBS_AT.at_source(source), [counter])?
    {
        let job = crate::import_jobs::read(conn, source, &id)?
            .ok_or_else(|| StoreError::NotFound(id.clone()))?;
        let positions = conn.all(
            &EventPositionRow::OF_IMPORT_JOB_AT.at_source(source),
            params![id, counter],
        )?;
        let added_events = positions
            .into_iter()
            .map(|row| {
                job.events
                    .get(event_index(row.position)?)
                    .cloned()
                    .or_stored("import_job event order has a gap")
            })
            .collect::<Result<_>>()?;
        effect
            .import_jobs
            .push(ImportJobChange { job, added_events });
    }
    effect.alternates = crate::alternates::capture(conn, request, counter)?;
    Ok(effect)
}

/// Every stored kept result passes here, so each one can be decoded by every
/// later preparation.
pub(crate) fn insert_kept(conn: &Connection, value: &KeptResult) -> Result<()> {
    crate::kept::validate_body(&value.id, &value.rows_json)?;
    crate::selection::check_kept_body(conn, &value.id, &value.rows_json)?;
    let source = Source::of(conn)?;
    conn.execute(&source.sql("INSERT INTO @source.saved_rows(id,name,query,ran_at,read_position,rows_json) VALUES(?1,?2,?3,?4,?5,?6)"),params![value.id,value.name,value.query,value.ran_at.unix_ms(),value.read_position,value.rows_json])?;
    Ok(())
}
pub(super) fn insert_delivery(
    conn: &Connection,
    value: &DeliveryRecord,
    counter: i64,
    historical: bool,
) -> Result<()> {
    let source = Source::of(conn)?;
    let d = &value.prepared;
    let existing: bool = conn
        .prepare(&source.sql("SELECT 1 FROM @source.delivery WHERE id=?1"))?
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
    conn.execute(&source.sql("INSERT INTO @source.delivery(id,recipient_kind,recipient_id,sender,event,cwd,at,content_hash,bytes,body,refs_json,left_out_json,commit_seq,prepared_position) VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14)"),params![value.id,d.recipient_kind,d.recipient_id,d.sender.as_str(),d.event.as_str(),d.cwd,value.at.unix_ms(),&blake3::hash(d.text.as_bytes()).as_bytes()[..],crate::to_i64(d.text.len(), "delivery size is out of range")?,crate::encoding::pack_text(&d.text)?,serde_json::to_string(&d.refs)?,serde_json::to_string(&d.left_out)?,counter,d.prepared_position])?;
    if let Some(mut signal) = value.signal.clone() {
        if historical {
            signal.execution = RunsHere::Historical;
        }
        conn.execute(
            &source.sql("UPDATE @source.delivery SET signal=?2 WHERE id=?1"),
            params![value.id, pack(&signal)?],
        )?;
    }
    Ok(())
}
fn append_delivery(
    conn: &Connection,
    id: &str,
    events: &[DeliveryEvent],
    counter: i64,
) -> Result<()> {
    let source = Source::of(conn)?;
    let known = delivery_events(conn, id, None)?;
    for event in events {
        if let Some(old) = known.iter().find(|old| old.request == event.request) {
            if old != event {
                return Err(StoreError::Conflict(event.request.clone()));
            }
            continue;
        }
        conn.execute(&source.sql("INSERT INTO @source.delivery_event(delivery,outcome,at,detail,request,commit_seq) VALUES(?1,?2,?3,?4,?5,?6)"),params![id,event.outcome.as_str(),event.at.unix_ms(),event.detail,event.request,counter])?;
    }
    Ok(())
}
fn insert_chat(
    conn: &Connection,
    value: &ChatAction,
    counter: i64,
    historical: bool,
) -> Result<()> {
    let source = Source::of(conn)?;
    if let Some(old) = crate::chat_actions::read(conn, source.prefix(), &value.id)? {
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
    let execution = if historical {
        RunsHere::Historical
    } else {
        value.execution
    };
    conn.execute(&source.sql("INSERT INTO @source.chat_action(id,request_key,request_hash,request_json,stage_only,needs_approval,created_at,execution,commit_seq) VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9)"),params![value.id,value.request_key,&value.request_hash.0[..],serde_json::to_string(&value.request)?,value.stage_only,value.needs_approval,value.created_at,execution.as_str(),counter])?;
    for a in &value.attachments {
        conn.execute(&source.sql("INSERT INTO @source.chat_action_attachment(action,id,blob,name,media_type,size) VALUES(?1,?2,?3,?4,?5,?6)"),params![value.id,a.id,&a.blob.0[..],a.name,a.media_type,crate::to_i64(a.size, "attachment size is out of range")?])?;
    }
    Ok(())
}
fn append_chat(
    conn: &Connection,
    id: &str,
    events: &[polylogue_model::user::ChatEvent],
    counter: i64,
) -> Result<()> {
    let source = Source::of(conn)?;
    let mut n: i64 = conn.scalar(
        &source
            .sql("SELECT COALESCE(max(position),0) FROM @source.chat_action_event WHERE action=?1"),
        [id],
    )?;
    let known = crate::chat_actions::read(conn, source.prefix(), id)?
        .ok_or_else(|| StoreError::NotFound(id.into()))?
        .events;
    for event in events {
        if let Some(old) = known.iter().find(|old| old.request == event.request) {
            if old != event {
                return Err(StoreError::Conflict(event.request.clone()));
            }
            continue;
        }
        n = n
            .checked_add(1)
            .or_stored("chat event order is out of range")?;
        conn.execute(&source.sql("INSERT INTO @source.chat_action_event(action,position,at,kind,phase,detail,by,receipt_json,request,commit_seq) VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10)"),params![id,n,event.at,event.kind,event.phase,event.detail,event.by,event.receipt.as_ref().map(serde_json::to_string).transpose()?,event.request,counter])?;
    }
    Ok(())
}
fn insert_import_job(
    conn: &Connection,
    value: &ImportJob,
    counter: i64,
    historical: bool,
) -> Result<()> {
    let source = Source::of(conn)?;
    if let Some(old) = crate::import_jobs::read(conn, source, &value.id)? {
        if old.provider != value.provider
            || old.since != value.since
            || old.created_at != value.created_at
        {
            return Err(StoreError::Conflict(value.id.clone()));
        }
        return Ok(());
    }
    let execution = if historical {
        RunsHere::Historical
    } else {
        value.execution
    };
    conn.execute(&source.sql("INSERT INTO @source.import_job(id,provider,since,created_at,execution,commit_seq) VALUES(?1,?2,?3,?4,?5,?6)"),params![value.id,value.provider,value.since,value.created_at,execution.as_str(),counter])?;
    Ok(())
}
fn append_import_job_events(
    conn: &Connection,
    id: &str,
    events: &[polylogue_model::user::ImportJobEvent],
    counter: i64,
) -> Result<()> {
    let source = Source::of(conn)?;
    let mut n: i64 = conn.scalar(
        &source.sql("SELECT COALESCE(max(position),0) FROM @source.import_job_event WHERE job=?1"),
        [id],
    )?;
    let known = crate::import_jobs::read(conn, source, id)?
        .ok_or_else(|| StoreError::NotFound(id.into()))?
        .events;
    for event in events {
        if let Some(old) = known.iter().find(|old| old.request == event.request) {
            if old != event {
                return Err(StoreError::Conflict(event.request.clone()));
            }
            continue;
        }
        n = n
            .checked_add(1)
            .or_stored("import_job event order is out of range")?;
        let count = |value: u64| crate::to_i64(value, "import_job count is out of range");
        conn.execute(&source.sql("INSERT INTO @source.import_job_event(job,position,at,kind,by,provider_position,listed,captured,unchanged,failed,detail,request,commit_seq) VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13)"),params![id,n,event.at,event.kind,event.by,event.position,count(event.counts.listed)?,count(event.counts.captured)?,count(event.counts.unchanged)?,count(event.counts.failed)?,event.detail,event.request,counter])?;
    }
    Ok(())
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
        insert_kept(conn, value)?;
    }
    for value in &effect.deliveries {
        insert_delivery(conn, &value.delivery, counter, historical)?;
        append_delivery(conn, &value.delivery.id, &value.delivery.events, counter)?;
    }
    for value in &effect.chats {
        insert_chat(conn, &value.action, counter, historical)?;
        append_chat(conn, &value.action.id, &value.action.events, counter)?;
    }
    crate::signals::apply(conn, effect, counter, historical)?;
    for value in &effect.import_jobs {
        insert_import_job(conn, &value.job, counter, historical)?;
        append_import_job_events(conn, &value.job.id, &value.job.events, counter)?;
    }
    Ok(())
}

/// Copy authored records into private scratch. Bodies are decoded and written
/// through these same typed codecs; parser rows, captured bytes and SQL text
/// never enter the overlay.
pub(super) fn copy(from: &Connection, to: &Connection) -> Result<()> {
    let source = Source::reading(from)?;
    crate::alternates::copy(from, to)?;
    crate::annotations::copy(from, to)?;
    for (statement, copy) in [
        (
            AuthoredIdRow::KEPT_RESULTS,
            copy_kept as fn(&Connection, &Connection, &str) -> Result<()>,
        ),
        (AuthoredIdRow::DELIVERIES, copy_delivery),
        (AuthoredIdRow::CHATS, copy_chat),
        (AuthoredIdRow::IMPORT_JOBS, copy_import_job),
    ] {
        let _ = from.each(&statement.at_source(source), [], |row| {
            copy(from, to, &row.id)?;
            Ok(ControlFlow::Continue(()))
        })?;
    }
    crate::signals::copy(from, to)?;
    let target = Source::of(to)?;
    let _ = from.each(&ClientRequestRow::ALL.at_source(source), [], |row| {
        let ClientRequestRow { id, content_hash, created_at, request, outcome, effect } = row;
        // Decode complete records before adding them to the private view.
        let missing = || StoreError::internal(format!("request {id} has no recorded record"));
        let _: UserRequest = crate::encoding::unpack_json(&request)?;
        let _: UserOutcome = crate::encoding::unpack_json(outcome.as_ref().ok_or_else(missing)?)?;
        let _: AuthoredEffect = crate::encoding::unpack_json(effect.as_ref().ok_or_else(missing)?)?;
        to.execute(&target.sql("INSERT INTO @source.client_request(id,content_hash,created_at,request,outcome,effect,commit_seq) VALUES(?1,?2,?3,?4,?5,?6,0)"),params![id,content_hash,created_at,request,outcome,effect])?;
        Ok(ControlFlow::Continue(()))
    })?;
    Ok(())
}
fn copy_kept(from: &Connection, to: &Connection, id: &str) -> Result<()> {
    insert_kept(to, &kept(from, id)?)
}
fn copy_delivery(from: &Connection, to: &Connection, id: &str) -> Result<()> {
    let value = delivery(from, id)?;
    insert_delivery(to, &value, 0, false)?;
    append_delivery(to, id, &value.events, 0)
}
fn copy_chat(from: &Connection, to: &Connection, id: &str) -> Result<()> {
    let source = Source::reading(from)?;
    let value = crate::chat_actions::read(from, source.prefix(), id)?
        .ok_or_else(|| StoreError::NotFound(id.into()))?;
    insert_chat(to, &value, 0, false)?;
    append_chat(to, id, &value.events, 0)
}
fn copy_import_job(from: &Connection, to: &Connection, id: &str) -> Result<()> {
    let source = Source::reading(from)?;
    let value = crate::import_jobs::read(from, source, id)?
        .ok_or_else(|| StoreError::NotFound(id.into()))?;
    insert_import_job(to, &value, 0, false)?;
    append_import_job_events(to, id, &value.events, 0)
}

#[cfg(test)]
pub(crate) fn declared_rows(check: &mut crate::row::Check<'_>) {
    check.row::<AuthoredIdRow>();
    check.row::<KeptResultRow>();
    check.row::<DeliveryEventRow>();
    check.row::<DeliveryRow>();
    check.row::<EventPositionRow>();
    check.row::<ClientRequestRow>();
}
