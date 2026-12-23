//! Delivery records as builds of `authored.db` format 2 wrote them, before
//! deliveries had typed facts: the channel and why a `not_sent` event was
//! not sent only in each event's text, an answer's or interrupt's act as
//! JSON in its body, and requests and effects without those fields. Written
//! row by row, as those builds' writer stored them, into an authored file at
//! format 2, so the conversion to format 3 can be exercised.
use crate::Result;
use crate::authored_records::{pack, request_hash};
use crate::index::file::ArchiveId;
use crate::schema::{AUTHORED, ArchiveFile, archive_file};
use polylogue_model::authored::{
    AuthoredEffect, DeliveryChange, DeliveryEvent, DeliveryFacts, DeliveryRecord,
};
use polylogue_model::user::{Delivery, UserOutcome, UserWrite};
use polylogue_model::{DeliveryOutcome, DeliverySender, Timestamp};
use rusqlite::{Connection, params};
use std::path::Path;

/// One delivery as a format-2 build recorded it.
#[derive(Clone)]
pub struct OldDelivery<'a> {
    pub id: &'a str,
    pub sender: DeliverySender,
    pub event: polylogue_model::DeliveryEvent,
    /// For a control delivery, the JSON that build wrote.
    pub text: &'a str,
    /// Context a hook wrote itself: the delivery and its `delivered` event
    /// were one request. Otherwise the delivery was queued by one request
    /// and each of `events` recorded by a request of its own.
    pub hook_written: bool,
    /// Each event's outcome and text, in order.
    pub events: &'a [(DeliveryOutcome, &'a str)],
}

/// The authored file at format 2 (before typed delivery facts), created in
/// the file attached to `conn` as `authored`.
pub fn create_format_two(conn: &Connection, archive_id: &ArchiveId) -> Result<()> {
    let before = ArchiveFile {
        additions: &AUTHORED.additions[..1],
        ..AUTHORED
    };
    archive_file::open(conn, &before, None, archive_id)?;
    Ok(())
}

/// Replaces the authored file of the stopped archive at `home` with one at
/// format 2 holding `deliveries`, and records format 2 in `archive.json`.
pub fn replace_with_format_two(home: &Path, deliveries: &[OldDelivery<'_>]) -> Result<()> {
    let paths = crate::paths::HomePaths::of(home);
    let path = paths.authored_db();
    let archive_id: String = Connection::open(&path)?.query_row(
        "SELECT value FROM meta WHERE key = 'archive_id'",
        [],
        |row| row.get(0),
    )?;
    for suffix in ["", "-wal", "-shm"] {
        let file = std::path::PathBuf::from(format!("{}{suffix}", path.display()));
        if file.exists() {
            std::fs::remove_file(file)?;
        }
    }
    let conn = Connection::open_in_memory()?;
    conn.execute(
        "ATTACH DATABASE ?1 AS authored",
        [path.to_string_lossy().as_ref()],
    )?;
    create_format_two(&conn, &ArchiveId(archive_id))?;
    write(&conn, deliveries)?;
    drop(conn);
    let json = paths.archive_json();
    let mut recorded: serde_json::Value = serde_json::from_slice(&std::fs::read(&json)?)?;
    recorded["formats"]["authored"] = 2.into();
    std::fs::write(&json, serde_json::to_vec_pretty(&recorded)?)?;
    Ok(())
}

/// Writes `deliveries` into the format-2 authored file attached as
/// `authored`, after its last commit.
pub fn write(conn: &Connection, deliveries: &[OldDelivery<'_>]) -> Result<()> {
    let mut commit: i64 = conn.query_row(
        "SELECT CAST(value AS INTEGER) FROM authored.meta WHERE key = 'commit_number'",
        [],
        |row| row.get(0),
    )?;
    let mut clock = 1_790_000_000_000_i64;
    let mut tick = || {
        clock += 1;
        Timestamp::from_unix_ms(clock).expect("a fixture time is representable")
    };
    let old_event = |request: &str, at: Timestamp, outcome, detail: &str| DeliveryEvent {
        request: request.into(),
        at,
        facts: DeliveryFacts {
            outcome,
            channel: None,
            reason: None,
            detail: Some(detail.into()),
            chat: None,
        },
    };
    for old in deliveries {
        commit += 1;
        let at = tick();
        let delivery = Delivery {
            recipient_kind: "session".into(),
            recipient_id: Some("claude-code:s1".into()),
            sender: old.sender,
            event: old.event,
            cwd: None,
            text: old.text.into(),
            refs: Vec::new(),
            left_out: Vec::new(),
            read_position: None,
            channel: None,
            control: None,
            chat: None,
        };
        let mut record = DeliveryRecord {
            signal: None,
            id: old.id.into(),
            prepared: delivery.clone(),
            at,
            events: Vec::new(),
        };
        let write = if old.hook_written {
            record.events.push(old_event(
                old.id,
                at,
                DeliveryOutcome::Delivered,
                "written to the harness hook output",
            ));
            UserWrite::Delivered(delivery.clone())
        } else {
            UserWrite::Deliver(delivery.clone())
        };
        conn.execute(
            "INSERT INTO authored.delivery(id,recipient_kind,recipient_id,sender,event,cwd,at,content_hash,bytes,body,refs_json,left_out_json,read_position,commit_number,execution)
             VALUES(?1,'session','claude-code:s1',?2,?3,NULL,?4,?5,?6,?7,'[]','[]',NULL,?8,'live')",
            params![
                old.id,
                old.sender.as_str(),
                old.event.as_str(),
                at.unix_ms(),
                &blake3::hash(old.text.as_bytes()).as_bytes()[..],
                old.text.len() as i64,
                crate::encoding::pack_text(old.text)?,
                commit
            ],
        )?;
        insert_request(
            conn,
            old.id,
            write,
            at,
            AuthoredEffect {
                deliveries: vec![DeliveryChange {
                    delivery: record.clone(),
                    added_events: record.events.clone(),
                }],
                ..AuthoredEffect::default()
            },
            commit,
        )?;
        for event in &record.events {
            insert_event(conn, old.id, event, commit)?;
        }
        for (n, (outcome, detail)) in old.events.iter().enumerate() {
            commit += 1;
            let request = format!("{}-event-{n}", old.id);
            let event = old_event(&request, tick(), *outcome, detail);
            record.events.push(event.clone());
            insert_request(
                conn,
                &request,
                UserWrite::DeliveryEvent {
                    delivery: old.id.into(),
                    outcome: *outcome,
                    channel: None,
                    reason: None,
                    detail: Some((*detail).into()),
                },
                event.at,
                AuthoredEffect {
                    deliveries: vec![DeliveryChange {
                        delivery: record.clone(),
                        added_events: vec![event.clone()],
                    }],
                    ..AuthoredEffect::default()
                },
                commit,
            )?;
            insert_event(conn, old.id, &event, commit)?;
        }
    }
    conn.execute(
        "UPDATE authored.meta SET value = ?1 WHERE key = 'commit_number'",
        [commit.to_string()],
    )?;
    Ok(())
}

fn insert_request(
    conn: &Connection,
    id: &str,
    write: UserWrite,
    at: Timestamp,
    effect: AuthoredEffect,
    commit: i64,
) -> Result<()> {
    let mut request = super::authored::operator_request(id.into(), write);
    request.at = at;
    let outcome = UserOutcome {
        id: match &request.write {
            UserWrite::DeliveryEvent { delivery, .. } => delivery.clone(),
            _ => id.into(),
        },
        repeat: false,
    };
    conn.execute(
        "INSERT INTO authored.request(id,content_hash,created_at,request,outcome,effect,commit_number)
         VALUES(?1,?2,?3,?4,?5,?6,?7)",
        params![
            id,
            &request_hash(&request)?[..],
            at.unix_ms(),
            pack(&request)?,
            pack(&outcome)?,
            pack(&effect)?,
            commit
        ],
    )?;
    Ok(())
}

fn insert_event(
    conn: &Connection,
    delivery: &str,
    event: &DeliveryEvent,
    commit: i64,
) -> Result<()> {
    conn.execute(
        "INSERT INTO authored.delivery_event(delivery,outcome,at,detail,request,commit_number)
         VALUES(?1,?2,?3,?4,?5,?6)",
        params![
            delivery,
            event.facts.outcome.as_str(),
            event.at.unix_ms(),
            event.facts.detail,
            event.request,
            commit
        ],
    )?;
    Ok(())
}
