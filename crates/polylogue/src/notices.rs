//! The common evaluator owns firing, occurrence consumption and host policy.
//! This adapter owns archive transactions and deployment-selected effects.
mod desktop;

use crate::daemon::service::Daemon;
use polylogue_model::{
    LockExt as _,
    annotation::{Annotation, AnnotationKind, values},
    authored::RunsHere,
    notice::{Checkpoint, Commit, Event, PendingDelivery},
    user::UserWrite,
};
use serde_json::{Value, json};
use shared_signals::{DayCalendar, Evaluator, HostPolicy, HostSettings, InterruptBudget};
use std::sync::Arc;

/// A signal annotation validated into a rule for the evaluator. Validated
/// content is distinct from an active evaluator revision: neither a stated
/// historical author nor a local index counter grants activation.
#[derive(Debug, Clone, PartialEq)]
struct Definition {
    family: String,
    rule: shared_signals::Rule,
}

fn definition(
    annotation: &Annotation,
    configuration: &shared_signals::Configuration,
) -> Result<Definition, String> {
    if annotation.fact.kind != AnnotationKind::Signal {
        return Err("annotation is not a signal".into());
    }
    let values::Value::Signal(value) = annotation.fact.validate().map_err(|e| e.to_string())?
    else {
        return Err("signal annotation has another value shape".into());
    };
    value.validate(configuration).map_err(|e| e.to_string())?;
    Ok(Definition {
        family: annotation.fact.root.clone(),
        rule: *value,
    })
}

pub fn duration(text: &str) -> Option<i64> {
    query_language::time::duration_ms(text).filter(|n| *n >= 0)
}

/// How many of the day's notices status shows.
const LATEST_NOTICES: usize = 3;

pub fn recent(reader: &polylogue_store::Reader<'_>, now: i64) -> Value {
    match reader.notices_since(now.saturating_sub(86_400_000), LATEST_NOTICES) {
        Ok((count, found)) => {
            json!({"last_day":count,"latest":found.iter().map(|(row,text)|json!({"id":row.id,"at":row.at,"text":text,"events":row.events})).collect::<Vec<_>>()})
        }
        Err(error) => json!({"error":error.to_string()}),
    }
}

#[derive(Debug, serde::Serialize)]
struct HeldNoticeBody {
    reason: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    detail: Option<Box<command_surface::Answer<()>>>,
    #[serde(skip)]
    stopped: bool,
}
impl HeldNoticeBody {
    fn during_stop(&self, daemon: &Daemon) -> bool {
        self.stopped && daemon.is_stopping()
    }
}
impl From<String> for HeldNoticeBody {
    fn from(reason: String) -> Self {
        Self {
            reason,
            detail: None,
            stopped: false,
        }
    }
}
impl From<&str> for HeldNoticeBody {
    fn from(reason: &str) -> Self {
        reason.to_owned().into()
    }
}
impl From<polylogue_store::StoreError> for HeldNoticeBody {
    fn from(error: polylogue_store::StoreError) -> Self {
        let stopped = matches!(
            error,
            polylogue_store::StoreError::Stopped | polylogue_store::StoreError::ReadPoolClosed
        );
        Self {
            stopped,
            ..Self::from(error.to_string())
        }
    }
}
impl From<crate::daemon::Failure> for HeldNoticeBody {
    fn from(failure: crate::daemon::Failure) -> Self {
        Self {
            reason: "Sinex context is unavailable".into(),
            detail: Some(Box::new(failure.answer())),
            stopped: false,
        }
    }
}
fn report(d: &Daemon, hold: &HeldNoticeBody) {
    *d.notice_rules.locked() = json!({"held":[hold]});
    // `status` reports the rules: a caller waiting on it looks again.
    d.status.changed();
}

struct LocalAttention {
    quiet: Option<shared_signals::QuietHours>,
    budget: usize,
}
fn local_attention(
    reader: &polylogue_store::Reader<'_>,
    context: &polylogue_reading::operation::Context,
) -> Result<LocalAttention, HeldNoticeBody> {
    let catalog = reader.settings_catalog(&context.invocation().machine)?;
    let (quiet, budget) = polylogue_model::settings::Snapshot::new(catalog)
        .standalone_attention()
        .map_err(|e| e.to_string())?;
    Ok(LocalAttention {
        quiet: quiet.map(|[from, to]| shared_signals::QuietHours { from, to }),
        budget,
    })
}
fn initial(
    d: &Daemon,
    context: &polylogue_reading::operation::Context,
    attention: Option<&LocalAttention>,
) -> Result<Checkpoint, String> {
    let calendar = DayCalendar::new(context.clock.day.clone());
    let host = attention.map(|a| {
        HostPolicy::new(
            HostSettings {
                product: "polylogue".into(),
                quiet_hours: a.quiet,
                away_command: d.config.notices.notifications.away_command.is_some(),
                ..HostSettings::default()
            },
            InterruptBudget {
                per_hour: a.budget,
                handoffs: vec![],
            },
        )
    });
    Ok(Checkpoint {
        owner: context.invocation().machine.clone(),
        evaluator: Evaluator::new(context.clock.now.as_millisecond(), vec![], &calendar)
            .map_err(|e| e.to_string())?,
        rules: vec![],
        host,
        notifications: None,
    })
}

/// A rule held back because nothing confirms its dependencies.
fn held_rule(id: &str) -> Value {
    json!({"id":id,"reason":"confirmed rule dependencies and whether the rule may run here are unknown"})
}

/// The stored checkpoint with its identity, or the initial checkpoint when
/// none is stored yet.
fn load_or_initial(
    d: &Daemon,
    reader: &polylogue_store::Reader<'_>,
    context: &polylogue_reading::operation::Context,
) -> Result<(Option<polylogue_model::BlobHash>, Checkpoint), HeldNoticeBody> {
    let previous = reader.notice_checkpoint(&context.invocation().machine)?;
    let prior = previous
        .as_ref()
        .map(Checkpoint::identity)
        .transpose()
        .map_err(|e| e.to_string())?;
    let checkpoint = match previous {
        Some(value) => value,
        None => {
            let attention = Some(local_attention(reader, context)?);
            initial(d, context, attention.as_ref())?
        }
    };
    Ok((prior, checkpoint))
}

fn load(d: &Daemon) -> polylogue_store::Result<Option<Checkpoint>> {
    d.reads
        .reader()
        .and_then(|r| r.notice_checkpoint(d.config.requests.machine()))
}

/// Whether the checkpoint write is confirmed, as opposed to queued. Effects and
/// worker acknowledgments are released only after the request is readable.
fn persist(
    d: &Daemon,
    context: &polylogue_reading::operation::Context,
    prior: Option<polylogue_model::BlobHash>,
    checkpoint: Checkpoint,
    pending_delivery: Vec<PendingDelivery>,
    events: Vec<Event>,
) -> Result<bool, HeldNoticeBody> {
    let writes = &d.writer();
    let commit = Commit {
        prior,
        checkpoint,
        pending_delivery,
        events,
    };
    let id = canonical_json::canonical_hash("polylogue-signal-commit", &commit)
        .map_err(|e| e.to_string())?;
    let id = format!("signal:{}", id.to_hex());
    let request = context
        .invocation()
        .request(id, UserWrite::NoticeCommit(Box::new(commit)));
    writes.archive().user(request)?;
    Ok(true)
}

struct NoticeTick {
    notices: Vec<shared_signals::notifications::Notice>,
    next: Option<i64>,
}

fn tick(
    d: &Daemon,
    context: Arc<polylogue_reading::operation::Context>,
) -> Result<NoticeTick, HeldNoticeBody> {
    let clock = &context.clock;
    let reader = d.reads.reader()?;
    let (prior, checkpoint) = load_or_initial(d, &reader, &context)?;
    if clock.now.as_millisecond() < checkpoint.evaluator.now() {
        return Err("clock precedes the stored evaluator checkpoint".into());
    }
    let annotations =
        crate::daemon::query::annotations::list(&reader, "kind:notice_rule", &context)
            .map_err(|e| e.to_string())?;
    let firings = reader.last_firings().map_err(|e| e.to_string())?;
    let mut definitions = Vec::new();
    let mut unusable = Vec::new();
    let mut held_rules = Vec::new();
    for annotation in annotations {
        match definition(&annotation, &d.config.notices.rule_configuration()) {
            Ok(definition) => {
                let id = format!("authored:{}", definition.family);
                held_rules.push(held_rule(&id));
                definitions.push(json!({
                    "id":id,"name":definition.rule.name,"query":definition.rule.query,
                    "author":annotation.fact.author.to_string(),
                    "last_fired":firings.get(&definition.rule.name).copied()
                        .and_then(polylogue_model::Timestamp::from_unix_ms),
                }));
            }
            Err(reason) => unusable.push(json!({"id":annotation.fact.id,"reason":reason})),
        }
    }
    // A current-looking row set does not show the complete revision graph.
    // In particular, an empty read cannot authorize withdrawal of kept work.
    for kept in &checkpoint.rules {
        if !held_rules.iter().any(|row| row["id"] == kept.version.id) {
            held_rules.push(held_rule(&kept.version.id));
        }
    }
    *d.notice_rules.locked() = json!({"rules":definitions,"unusable":unusable,"held":held_rules});
    // `status` reports the rules: a caller waiting on it looks again.
    d.status.changed();
    drop(reader);
    let bootstrap = prior.is_none();
    if bootstrap {
        // The empty bootstrap contains no asserted rule or inferred epoch.
        // Existing checkpoints remain byte-for-byte unchanged while held.
        let confirmed = persist(d, &context, None, checkpoint, vec![], vec![])?;
        if !confirmed {
            return Err("signal checkpoint is durably pending confirmation".into());
        }
    }
    Ok(NoticeTick {
        notices: vec![],
        next: None,
    })
}

/// Runs the signal worker until `stop`, a child of the archive's stop
/// request, is cancelled.
pub fn run(
    d: Arc<Daemon>,
    stop: polylogue_store::cancellation::Cancellation,
) -> std::io::Result<()> {
    let result = (|| -> Result<(), HeldNoticeBody> {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(|error| HeldNoticeBody::from(format!("signal runtime: {error}")))?;
        let token = tokio_util::sync::CancellationToken::new();
        let _wake = {
            let token = token.clone();
            stop.on_cancel(move || token.cancel())
        };
        runtime.block_on(desktop::run(Arc::clone(&d), token))
    })();
    if let Err(error) = &result {
        report(&d, error);
    }
    result.map_err(|error| {
        // Preserve structured Sinex context failures as well as their reason.
        std::io::Error::other(serde_json::to_string(&error).unwrap_or(error.reason))
    })
}

#[cfg(test)]
mod tests;
