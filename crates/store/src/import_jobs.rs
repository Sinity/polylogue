//! Import jobs: the operator asks the browser extension to capture a web
//! chat's older conversations. The job is stored once; what happened to it
//! is a list of events, and its state is the latest one. The writer applies
//! every change ([`crate::user_writes`]), so two extension instances never
//! run the same job.
//!
//! The extension holds a job by a claim that expires, reports where in the
//! provider's conversation list it got to with running totals, and reports
//! the end. A restarted extension claims its job again and continues from
//! the reported position.

use crate::row::{Rows as _, row};
use crate::{Reader, Result, StoreError};
use rusqlite::{Connection, params};

use polylogue_model::user::{
    ImportJob, ImportJobCounts, ImportJobEvent, ImportJobReport, ImportJobStatus, NewImportJob,
    import_job_report_status,
};

row! {
    struct ImportJobIdRow {
        id: String,
    }
    statements {
        const ALL = "SELECT id FROM authored.import_job ORDER BY created_at, id";
        const LIVE_OF_PROVIDER = "SELECT id FROM authored.import_job
            WHERE provider = ?1 AND execution='live' ORDER BY created_at, id";
        const LIVE = "SELECT id FROM authored.import_job WHERE execution='live' ORDER BY created_at, id";
    }
}

row! {
    struct ImportJobRow {
        provider: String,
        since: Option<i64>,
        created_at: i64,
        execution: String,
    }
    statements {
        const OF_ID = "SELECT provider, since, created_at, execution FROM authored.import_job WHERE id = ?1";
    }
}

row! {
    struct ImportJobEventRow {
        at: i64,
        kind: String,
        by: Option<String>,
        provider_position: Option<String>,
        listed: u64,
        captured: u64,
        unchanged: u64,
        failed: u64,
        detail: Option<String>,
        request: String,
    }
    statements {
        const OF_JOB = "SELECT at, kind, by, provider_position, listed, captured, unchanged, failed, detail, request
            FROM authored.import_job_event WHERE job = ?1 ORDER BY at, request";
        const LATEST_OF_JOB = "SELECT at, kind, by, provider_position, listed, captured, unchanged, failed, detail, request
            FROM authored.import_job_event WHERE job = ?1 ORDER BY at DESC, request DESC LIMIT 1";

    }
}

impl Reader<'_> {
    /// Every import job, oldest first.
    pub fn import_jobs(&self) -> Result<Vec<ImportJob>> {
        let conn = self.conn()?;
        conn.all(&ImportJobIdRow::ALL, [])?
            .into_iter()
            .map(|row| {
                read(conn, &row.id)?
                    .ok_or_else(|| StoreError::NotFound(format!("import job {}", row.id)))
            })
            .collect()
    }

    pub fn import_job(&self, id: &str) -> Result<Option<ImportJob>> {
        read(self.conn()?, id)
    }

    pub fn current_import_job(&self, id: &str) -> Result<Option<ImportJob>> {
        current(self.conn()?, id)
    }
}

/// One import job and its events in order.
pub(crate) fn read(conn: &Connection, id: &str) -> Result<Option<ImportJob>> {
    read_events(conn, id, &ImportJobEventRow::OF_JOB)
}

fn current(conn: &Connection, id: &str) -> Result<Option<ImportJob>> {
    read_events(conn, id, &ImportJobEventRow::LATEST_OF_JOB)
}

fn read_events(
    conn: &Connection,
    id: &str,
    event_rows: &crate::row::Statement<ImportJobEventRow>,
) -> Result<Option<ImportJob>> {
    let Some(row) = conn.maybe(&ImportJobRow::OF_ID, [id])? else {
        return Ok(None);
    };
    let events = conn
        .all(event_rows, [id])?
        .into_iter()
        .map(|event| ImportJobEvent {
            request: event.request,
            at: event.at,
            kind: event.kind,
            by: event.by,
            position: event.provider_position,
            counts: ImportJobCounts {
                listed: event.listed,
                captured: event.captured,
                unchanged: event.unchanged,
                failed: event.failed,
            },
            detail: event.detail,
        })
        .collect();
    Ok(Some(ImportJob {
        id: id.to_owned(),
        provider: row.provider,
        since: row.since,
        created_at: row.created_at,
        execution: polylogue_model::authored::RunsHere::from_name(&row.execution)
            .ok_or_else(|| StoreError::stored(3, "unknown execution eligibility"))?,
        events,
    }))
}

/// A refused change to an import job, by a stable code.
fn refused(code: &'static str) -> StoreError {
    StoreError::ImportJob(code)
}

/// Starts a job, or finds the provider's job that has not ended: one runs
/// per provider at a time. Finding a paused job resumes it from its saved
/// position and totals.
pub(crate) fn start(
    tx: &Connection,
    new: &NewImportJob,
    at: i64,
    seq: i64,
    request: &str,
) -> Result<String> {
    let ids = tx.all(&ImportJobIdRow::LIVE_OF_PROVIDER, [&new.provider])?;
    for ImportJobIdRow { id } in ids {
        let Some(job) = current(tx, &id)? else {
            continue;
        };
        let status = job.status(at).0;
        if !status.ended() && new.since.is_some() && job.since != new.since {
            return Err(refused("scope_changed"));
        }
        match status {
            status if status.ended() => {}
            ImportJobStatus::Paused => {
                let (counts, position) = job.progress();
                let event = ImportJobEvent {
                    request: request.into(),
                    at,
                    kind: "resumed".into(),
                    by: None,
                    position: position.map(str::to_owned),
                    counts,
                    detail: None,
                };
                insert_event(tx, &id, &event, seq)?;
                return Ok(id);
            }
            _ => return Ok(id),
        }
    }
    insert(
        tx,
        &ImportJob {
            id: new.id.clone(),
            provider: new.provider.clone(),
            since: new.since,
            created_at: at,
            execution: polylogue_model::authored::RunsHere::Live,
            events: Vec::new(),
        },
        seq,
    )?;
    let event = ImportJobEvent {
        request: request.into(),
        at,
        kind: "started".into(),
        by: None,
        position: None,
        counts: ImportJobCounts::default(),
        detail: None,
    };
    insert_event(tx, &new.id, &event, seq)?;
    Ok(new.id.clone())
}

/// Hands `by` the job it already holds, or the oldest waiting one.
pub(crate) fn claim(
    tx: &Connection,
    by: &str,
    deferred: &[String],
    at: i64,
    seq: i64,
    request: &str,
) -> Result<String> {
    let ids = tx.all(&ImportJobIdRow::LIVE, [])?;
    let mut next = None;
    for ImportJobIdRow { id } in ids {
        let Some(job) = current(tx, &id)? else {
            continue;
        };
        if deferred.contains(&job.provider) {
            continue;
        }
        match job.status(at) {
            (ImportJobStatus::Running, Some(holder)) if holder == by => return Ok(id),
            (ImportJobStatus::Waiting, _) if next.is_none() => next = Some(job),
            _ => {}
        }
    }
    let job = next.ok_or_else(|| StoreError::NotFound("a waiting import job".into()))?;
    let (counts, position) = job.progress();
    let event = ImportJobEvent {
        request: request.into(),
        at,
        kind: "claimed".into(),
        by: Some(by.to_owned()),
        position: position.map(str::to_owned),
        counts,
        detail: None,
    };
    insert_event(tx, &job.id, &event, seq)?;
    Ok(job.id)
}

/// A report from the extension instance holding the claim.
pub(crate) fn report(
    tx: &Connection,
    id: &str,
    by: &str,
    report: &ImportJobReport,
    at: i64,
    seq: i64,
    request: &str,
) -> Result<()> {
    let job = current(tx, id)?.ok_or_else(|| refused("unknown_import_job"))?;
    if job.execution != polylogue_model::authored::RunsHere::Live {
        return Err(refused("unknown_import_job"));
    }
    if import_job_report_status(&report.kind).is_none() {
        return Err(refused("unknown_report"));
    }
    let (status, holder) = job.status(at);
    if status.ended() {
        return Err(refused("job_ended"));
    }
    if holder != Some(by) {
        return Err(refused("not_the_claimant"));
    }
    let event = ImportJobEvent {
        request: request.into(),
        at,
        kind: report.kind.clone(),
        by: Some(by.to_owned()),
        position: report.position.clone(),
        counts: report.counts,
        detail: report.detail.clone(),
    };
    insert_event(tx, id, &event, seq)
}

/// The operator stops a job.
pub(crate) fn cancel(tx: &Connection, id: &str, at: i64, seq: i64, request: &str) -> Result<()> {
    let job = current(tx, id)?.ok_or_else(|| refused("unknown_import_job"))?;
    if job.execution != polylogue_model::authored::RunsHere::Live {
        return Err(refused("unknown_import_job"));
    }
    if job.status(at).0.ended() {
        return Err(refused("job_ended"));
    }
    let (counts, position) = job.progress();
    let event = ImportJobEvent {
        request: request.into(),
        at,
        kind: "cancelled".into(),
        by: Some("operator".into()),
        position: position.map(str::to_owned),
        counts,
        detail: None,
    };
    insert_event(tx, id, &event, seq)
}

/// Stores a job; its events go through [`insert_event`].
pub(crate) fn insert(conn: &Connection, job: &ImportJob, counter: i64) -> Result<()> {
    conn.execute(
        "INSERT INTO authored.import_job(id, provider, since, created_at, execution, commit_number)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
        params![
            job.id,
            job.provider,
            job.since,
            job.created_at,
            job.execution.as_str(),
            counter
        ],
    )?;
    Ok(())
}

/// Appends one event after the job's last.
pub(crate) fn insert_event(
    conn: &Connection,
    id: &str,
    e: &ImportJobEvent,
    seq: i64,
) -> Result<()> {
    conn.execute(
        "INSERT INTO authored.import_job_event(job, at, kind, by, provider_position, listed, captured,
             unchanged, failed, detail, request, commit_number)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)",
        params![
            id,
            e.at,
            e.kind,
            e.by,
            e.position,
            e.counts.listed,
            e.counts.captured,
            e.counts.unchanged,
            e.counts.failed,
            e.detail,
            e.request,
            seq
        ],
    )?;
    Ok(())
}

#[cfg(test)]
pub(crate) fn declared_rows(check: &mut crate::row::Check<'_>) {
    check.row::<ImportJobIdRow>();
    check.row::<ImportJobRow>();
    check.row::<ImportJobEventRow>();
}

#[cfg(test)]
mod tests;
