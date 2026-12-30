//! Import jobs: the operator asks the browser extension to capture a web
//! chat's older conversations. The job is stored once; what happened to it
//! is a list of events, and its state is the latest one. The writer resolves
//! every change ([`crate::user_writes`]), so two extension instances never
//! run the same job.
//!
//! Each claim starts a generation. The first verified list response binds
//! the job to the provider scope recorded in that authored request. Only
//! the browser keeps traversal state.

use crate::row::{Rows as _, row};
use crate::{Reader, Result, StoreError};
use rusqlite::{Connection, params};

use polylogue_model::authored::ImportJobChange;
use polylogue_model::user::{
    ImportBinding, ImportClaim, ImportJob, ImportJobCounts, ImportJobEvent, ImportJobReport,
    ImportJobStatus, NewImportJob, UserWrite, import_job_report_status,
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
        const OF_REQUEST = "SELECT at, kind, by, provider_position, listed, captured, unchanged, failed, detail, request
            FROM authored.import_job_event WHERE job = ?1 AND request = ?2";
        const OF_JOB = concat!("SELECT at, kind, by, provider_position, listed, captured, unchanged, failed, detail, request
            FROM authored.import_job_event ev WHERE job = ?1 ORDER BY ", crate::authored_records::event_order!("?2", "ev", ""));
        const LATEST_OF_JOB = concat!("SELECT at, kind, by, NULL AS provider_position, listed, captured, unchanged, failed, detail, request
            FROM authored.import_job_event ev WHERE job = ?1 ORDER BY ", crate::authored_records::event_order!("?2", "ev", " DESC"), " LIMIT 1");

    }
}

// Targeted reads of one live job's claim, so checking or reporting does not
// read its whole history.
const LATEST_CLAIM: &str = concat!(
    "SELECT request FROM authored.import_job_event ev WHERE job = ?1 AND kind = 'claimed' ORDER BY ",
    crate::authored_records::event_order!("?2", "ev", " DESC"),
    " LIMIT 1"
);
const LATEST_CLAIM_OR_VERIFIED: &str = concat!(
    "SELECT kind FROM authored.import_job_event ev WHERE job = ?1 AND kind IN ('claimed', 'verified') ORDER BY ",
    crate::authored_records::event_order!("?2", "ev", " DESC"),
    " LIMIT 1"
);
const FIRST_VERIFIED: &str = concat!(
    "SELECT request FROM authored.import_job_event ev WHERE job = ?1 AND kind = 'verified' ORDER BY ",
    crate::authored_records::event_order!("?2", "ev", ""),
    " LIMIT 1"
);
const ANY_TRAVERSAL: &str = "SELECT 1 FROM authored.import_job_event WHERE job = ?1
    AND (provider_position IS NOT NULL OR listed != 0 OR captured != 0 OR unchanged != 0 OR failed != 0)
    LIMIT 1";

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

    /// Return only the claim just granted, never a successor's authority.
    pub fn import_claim(&self, id: &str, generation: &str) -> Result<ImportClaim> {
        let conn = self.conn()?;
        let job = current(conn, id)?.ok_or_else(|| refused("unknown_import_job"))?;
        check_generation(conn, &job, generation)?;
        Ok(ImportClaim {
            generation: generation.into(),
            binding: binding(conn, &job)?,
        })
    }

    /// Checks, without writing, that `by` still holds the job under this
    /// generation, and returns when the claim lapses unless renewed.
    pub fn import_claim_held(&self, id: &str, by: &str, generation: &str, at: i64) -> Result<i64> {
        let conn = self.conn()?;
        let (job, _) = held(conn, id, by, generation, at)?;
        job.claim_expires()
            .ok_or_else(|| StoreError::stored_data("a held import job without a claim event"))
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
    let Some(mut job) = header(conn, id)? else {
        return Ok(None);
    };
    job.events = conn
        .all(event_rows, [id, job.execution.as_str()])?
        .into_iter()
        .map(ImportJobEvent::from)
        .collect();
    Ok(Some(job))
}

impl From<ImportJobEventRow> for ImportJobEvent {
    fn from(event: ImportJobEventRow) -> Self {
        Self {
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
        }
    }
}

/// A receipt names its event directly, independent of later progress.
pub(crate) fn event(conn: &Connection, job: &str, request: &str) -> Result<Option<ImportJobEvent>> {
    Ok(conn
        .maybe(&ImportJobEventRow::OF_REQUEST, [job, request])?
        .map(ImportJobEvent::from))
}

/// One import job as it was started, without its events.
pub(crate) fn header(conn: &Connection, id: &str) -> Result<Option<ImportJob>> {
    let Some(row) = conn.maybe(&ImportJobRow::OF_ID, [id])? else {
        return Ok(None);
    };
    Ok(Some(ImportJob {
        id: id.to_owned(),
        provider: row.provider,
        since: row.since,
        created_at: row.created_at,
        execution: polylogue_model::authored::RunsHere::from_name(&row.execution)
            .ok_or_else(|| StoreError::stored(3, "unknown execution eligibility"))?,
        events: Vec::new(),
    }))
}

/// A refused change to an import job, by a stable code.
fn refused(code: &'static str) -> StoreError {
    StoreError::ImportJob(code)
}

/// One event `request` adds to the job.
fn change(mut job: ImportJob, event: ImportJobEvent) -> ImportJobChange {
    job.events.clear();
    ImportJobChange {
        job,
        added_events: vec![event],
    }
}

/// Starts a job, or finds the provider's job that has not ended: one runs
/// per provider at a time. Resuming preserves the job's binding and totals.
/// A job that goes on as it was has no change.
pub(crate) fn start(
    tx: &Connection,
    new: &NewImportJob,
    at: i64,
    request: &str,
) -> Result<(String, Option<ImportJobChange>)> {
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
                let counts = job.progress();
                let event = ImportJobEvent {
                    request: request.into(),
                    at,
                    kind: "resumed".into(),
                    by: None,
                    position: None,
                    counts,
                    detail: None,
                };
                return Ok((id, Some(change(job, event))));
            }
            _ => return Ok((id, None)),
        }
    }
    let job = ImportJob {
        id: new.id.clone(),
        provider: new.provider.clone(),
        since: new.since,
        created_at: at,
        execution: polylogue_model::authored::RunsHere::Live,
        events: Vec::new(),
    };
    let event = ImportJobEvent {
        request: request.into(),
        at,
        kind: "started".into(),
        by: None,
        position: None,
        counts: ImportJobCounts::default(),
        detail: None,
    };
    Ok((new.id.clone(), Some(change(job, event))))
}

/// Hands `by` the job it already holds, or the oldest waiting one.
pub(crate) fn claim(
    tx: &Connection,
    by: &str,
    deferred: &[String],
    at: i64,
    request: &str,
) -> Result<ImportJobChange> {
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
            (ImportJobStatus::Running, Some(holder)) if holder == by => {
                next = Some(job);
                break;
            }
            (ImportJobStatus::Waiting, _) if next.is_none() => next = Some(job),
            _ => {}
        }
    }
    let job = next.ok_or_else(|| StoreError::NotFound("a waiting import job".into()))?;
    let counts = job.progress();
    let event = ImportJobEvent {
        request: request.into(),
        at,
        kind: "claimed".into(),
        by: Some(by.to_owned()),
        position: None,
        counts,
        detail: None,
    };
    Ok(change(job, event))
}

/// A new claim (even from the same profile) invalidates earlier reports.
/// Return whether this generation has already verified a provider page.
fn check_generation(conn: &Connection, job: &ImportJob, generation: &str) -> Result<bool> {
    let execution = job.execution.as_str();
    let latest: Option<String> = conn.value(LATEST_CLAIM, params![job.id, execution])?;
    if generation.is_empty() || latest.as_deref() != Some(generation) {
        return Err(refused("not_the_claimant"));
    }
    let kind: Option<String> = conn.value(LATEST_CLAIM_OR_VERIFIED, params![job.id, execution])?;
    Ok(kind.as_deref() == Some("verified"))
}

fn binding(conn: &Connection, job: &ImportJob) -> Result<ImportBinding> {
    let first: Option<String> =
        conn.value(FIRST_VERIFIED, params![job.id, job.execution.as_str()])?;
    let Some(first) = first else {
        // A previously accepted traversal without a comparable first page
        // cannot be retroactively assigned to the current browser.
        let traversed: Option<i64> = conn.value(ANY_TRAVERSAL, [&job.id])?;
        return Ok(if traversed.is_some() {
            ImportBinding::Unknown
        } else {
            ImportBinding::Unbound
        });
    };
    let Some(UserWrite::ImportJobReport { by, report, .. }) =
        crate::authored_records::stored_request(conn, &first)?.map(|receipt| receipt.request.write)
    else {
        return Err(StoreError::stored_data("missing import scope receipt"));
    };
    Ok(match report.scope {
        Some(scope) => ImportBinding::Provider { scope },
        None => ImportBinding::Local { by },
    })
}

/// The live job with its latest event, held by `by` under `generation`,
/// and whether that generation has verified a provider page.
fn held(
    conn: &Connection,
    id: &str,
    by: &str,
    generation: &str,
    at: i64,
) -> Result<(ImportJob, bool)> {
    let job = current(conn, id)?.ok_or_else(|| refused("unknown_import_job"))?;
    if job.execution != polylogue_model::authored::RunsHere::Live {
        return Err(refused("unknown_import_job"));
    }
    let (status, holder) = job.status(at);
    if status.ended() {
        return Err(refused("job_ended"));
    }
    if holder != Some(by) {
        return Err(refused("not_the_claimant"));
    }
    let verified = check_generation(conn, &job, generation)?;
    Ok((job, verified))
}

/// A report from the extension instance holding the claim.
pub(crate) fn report(
    tx: &Connection,
    id: &str,
    by: &str,
    report: &ImportJobReport,
    at: i64,
    request: &str,
) -> Result<ImportJobChange> {
    if report.historical_position.is_some() || import_job_report_status(&report.kind).is_none() {
        return Err(refused("unknown_report"));
    }
    let (job, verified) = held(tx, id, by, &report.generation, at)?;
    if report.kind == "verified" || verified {
        let matches = match binding(tx, &job)? {
            ImportBinding::Unbound => report
                .scope
                .as_ref()
                .is_none_or(|scope| !scope.trim().is_empty()),
            ImportBinding::Provider { scope } => report.scope.as_ref() == Some(&scope),
            ImportBinding::Local { by: owner } => owner == by && report.scope.is_none(),
            ImportBinding::Unknown => false,
        };
        if !matches {
            return Err(refused("scope_changed"));
        }
    } else if report.kind == "finished" || report.scope.is_some() || report.counts != job.progress()
    {
        // Renewals and reports of refusal before verification must leave
        // the previous counts intact, even after checkpoint loss.
        return Err(refused("scope_changed"));
    }
    // A restart can discover a different population. Reconcile this final
    // listing, without comparing it to the previous worker's checkpoint.
    let counts = report.counts;
    if report.kind == "finished"
        && (counts.failed != 0
            || counts.captured.checked_add(counts.unchanged) != Some(counts.listed))
    {
        return Err(StoreError::Invalid(
            "a finished import must capture or confirm every listed conversation without failures"
                .into(),
        ));
    }
    let event = ImportJobEvent {
        request: request.into(),
        at,
        kind: report.kind.clone(),
        by: Some(by.to_owned()),
        position: None,
        counts: report.counts,
        detail: report.detail.clone(),
    };
    Ok(change(job, event))
}

/// The operator stops a job.
pub(crate) fn cancel(tx: &Connection, id: &str, at: i64, request: &str) -> Result<ImportJobChange> {
    let job = current(tx, id)?.ok_or_else(|| refused("unknown_import_job"))?;
    if job.execution != polylogue_model::authored::RunsHere::Live {
        return Err(refused("unknown_import_job"));
    }
    if job.status(at).0.ended() {
        return Err(refused("job_ended"));
    }
    let counts = job.progress();
    let event = ImportJobEvent {
        request: request.into(),
        at,
        kind: "cancelled".into(),
        by: Some("operator".into()),
        position: None,
        counts,
        detail: None,
    };
    Ok(change(job, event))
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
