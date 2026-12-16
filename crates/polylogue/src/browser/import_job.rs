//! Import jobs as the operator starts them and the extension runs them.
//! The daemon's writer stores them ([`polylogue_store::import_jobs`]);
//! this module checks requests and shapes the answers.

use super::actions::{ChatActionRefusal, iso, providers_where};
use polylogue_model::user::NewImportJob;
use polylogue_model::user::{ImportJob, ImportJobStatus};
use serde::{Deserialize, Serialize};

/// The providers whose conversation lists the extension can page through,
/// by the extension's names for them.
pub fn providers() -> impl Iterator<Item = &'static str> {
    providers_where(|web| web.import_job)
}

/// Checks the start request `request`: a known provider, and `since` as a
/// date or a timestamp.
pub fn new_job(
    request: &str,
    provider: &str,
    since: Option<&str>,
) -> Result<NewImportJob, ChatActionRefusal> {
    if !providers().any(|p| p == provider) {
        return Err(ChatActionRefusal(
            polylogue_model::Code::UnsupportedProvider,
        ));
    }
    let since = since
        .map(|text| {
            let Ok(at) = text.parse::<jiff::Timestamp>().or_else(|_| {
                text.parse::<jiff::civil::Date>()
                    .and_then(|d| d.to_zoned(jiff::tz::TimeZone::UTC))
                    .map(|z| z.timestamp())
            }) else {
                // Both parsers failed. Report the accepted forms, not just the last parser's error.
                return Err(ChatActionRefusal(polylogue_model::Code::SinceIsADateOrTime));
            };
            Ok(at.as_millisecond())
        })
        .transpose()?;
    Ok(NewImportJob {
        id: job_id(request),
        provider: provider.to_owned(),
        since,
    })
}

/// The job a start request creates is named by that request, so a retry
/// of the same request states the same intent and replays its receipt.
fn job_id(request: &str) -> String {
    let hash = blake3::derive_key("polylogue import job id", request.as_bytes());
    let mut bytes = [0; 16];
    bytes.copy_from_slice(&hash[..16]);
    uuid::Builder::from_custom_bytes(bytes)
        .into_uuid()
        .to_string()
}

/// One import job as the CLI and the extension read it.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct JobSummary {
    pub id: String,
    pub provider: String,
    /// Only conversations changed on or after this time.
    pub since: Option<String>,
    #[schemars(with = "String")]
    pub status: ImportJobStatus,
    /// Conversations the provider listed.
    pub listed: u64,
    /// Conversations captured and stored.
    pub captured: u64,
    /// Conversations already in the archive as the provider has them.
    pub unchanged: u64,
    /// Conversations that could not be captured.
    pub failed: u64,
    /// The latest report's detail.
    pub detail: Option<String>,
    pub created_at: Option<String>,
    pub updated_at: Option<String>,
    /// The extension instance whose claim has not expired.
    pub claimed_by: Option<String>,
    pub claim_expires_at: Option<String>,
}

/// One job as the CLI and the extension read it, at `now`.
pub fn view(job: &ImportJob, now: i64) -> JobSummary {
    let (status, holder) = job.status(now);
    let counts = job.progress();
    let last = job.events.last();
    JobSummary {
        id: job.id.clone(),
        provider: job.provider.clone(),
        since: job.since.and_then(iso),
        status,
        listed: counts.listed,
        captured: counts.captured,
        unchanged: counts.unchanged,
        failed: counts.failed,
        detail: last.and_then(|e| e.detail.clone()),
        created_at: iso(job.created_at),
        updated_at: iso(last.map_or(job.created_at, |e| e.at)),
        claimed_by: holder.map(str::to_owned),
        claim_expires_at: holder.and(job.claim_expires()).and_then(iso),
    }
}

#[cfg(test)]
mod tests;
