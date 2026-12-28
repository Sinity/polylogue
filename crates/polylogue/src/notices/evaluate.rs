//! Translate confirmed local revisions and complete selections into observations.
use super::*;
use polylogue_model::{Reference, authorship::Channel};
use polylogue_reading::operation::Context;
use polylogue_store::{Reader, read::authored_read::AuthoredRead};
use shared_signals::{
    ActiveRule, AdvanceOutput, Author, Evaluation, Occurrence, Origin, Row, RuleVersion,
};
use std::collections::BTreeSet;

/// These rules read the same facts as status, even during an index fill.
pub(super) const CAPTURE_STALLED: &str = "capture stalled";

pub(super) const SOURCE_UNREADABLE: &str = "source unreadable";

pub(super) const SLOW_FILL: &str = "slow index fill";

const BRIEF_LOST: &str = "brief lost";

pub(super) fn status_rule(id: &str) -> bool {
    matches!(
        id.strip_prefix("builtin:"),
        Some(CAPTURE_STALLED | SOURCE_UNREADABLE | SLOW_FILL)
    )
}

pub(super) fn defaults() -> Vec<ActiveRule> {
    [
        (
            "agent waiting on you",
            "sessions where waiting:true",
            300_000,
            false,
        ),
        (
            BRIEF_LOST,
            "deliveries where (event:session_brief OR event:search_brief) outcome:not_sent",
            0,
            false,
        ),
        // The check that finds a stall has waited its ten minutes.
        (CAPTURE_STALLED, "status", 0, true),
        (SOURCE_UNREADABLE, "status", 0, true),
        // The first minutes of the fill were measured before it is found.
        (SLOW_FILL, "status", 0, true),
    ]
    .into_iter()
    .map(|(name, query, delay, interrupt)| ActiveRule {
        version: RuleVersion {
            product: "polylogue".into(),
            id: format!("builtin:{name}"),
            // The first query rules used presentation hashes. Adopt native
            // references as a fresh baseline without replaying old matches.
            revision: if query == "status" { 1 } else { 2 },
        },
        rule: shared_signals::Rule {
            name: name.into(),
            query: query.into(),
            fires: Default::default(),
            duration: shared_signals::Duration(delay),
            min_change: 1,
            deliver: Default::default(),
            target: None,
            command: None,
            interrupt,
            quiet_hours: None,
            rate_limit: None,
            scope: None,
            to: vec![],
            enabled: true,
        },
        author: Author::Shipped,
        via: "builtin".into(),
        live: delay > 0 || name == SOURCE_UNREADABLE,
        shipped: Default::default(),
    })
    .collect()
}

fn confirmed(
    reader: &Reader<'_>,
    annotation: &Annotation,
    machine: &str,
) -> Result<Option<Author>, HeldNoticeBody> {
    let reference = annotation.fact.reference();
    if !reader
        .annotation_family_heads(&annotation.fact.root)?
        .is_some_and(|heads| heads.as_slice() == std::slice::from_ref(&annotation.fact.id))
    {
        return Ok(None);
    }
    let Some(AuthoredRead::Local { record, .. }) = reader.authored_record(&reference)? else {
        return Ok(None);
    };
    let request = &record.prepared.request;
    let Some(step) = polylogue_model::authored::LineStep::of_id(&request.id) else {
        return Ok(None);
    };
    if request.machine != machine
        || matches!(
            request.authorship.via,
            Channel::Import | Channel::Hook | Channel::Daemon
        )
        || !reader.owns_line_execution(&step.line)?
        || reader
            .line_step_result(&step, machine, &request.authorship)?
            .is_none()
    {
        return Ok(None);
    }
    Ok(match &request.authorship.author {
        polylogue_model::Author::Operator => Some(Author::Operator),
        polylogue_model::Author::Agent(Some(id)) => Some(Author::Agent(id.to_string())),
        polylogue_model::Author::Script(program) => Some(Author::Producer(program.clone())),
        _ => None,
    })
}

/// The stall under way, or the last one's end: each is one occurrence, so
/// each is told once.
#[derive(Default)]
pub(super) struct Health {
    unreadable: Option<polylogue_model::Timestamp>,
    running: Option<polylogue_model::Timestamp>,
    ended: Option<(polylogue_model::Timestamp, polylogue_model::Timestamp)>,
    /// The start of a fill that takes too long, and what was said of it
    /// when that was found.
    slow_fill: Option<(polylogue_model::Timestamp, String)>,
}

impl Health {
    fn look(&mut self, d: &Daemon, now: polylogue_model::Timestamp) {
        let status = d.status.get();
        if status.last_report.unreadable_roots.is_empty() {
            self.unreadable = None;
        } else {
            self.unreadable.get_or_insert(now);
        }
        match &status.slow_fill {
            None => self.slow_fill = None,
            Some(fill) => {
                if self.slow_fill.as_ref().map(|(since, _)| *since) != Some(fill.since) {
                    self.slow_fill = Some((fill.since, fill.words()));
                }
            }
        }
        let running = status.capture_stalled.map(|stall| stall.since);
        if running.is_none()
            && let Some(since) = self.running
        {
            self.ended = Some((since, now));
        }
        if running.is_some() {
            self.ended = None;
        }
        self.running = running;
    }

    fn evaluation(&self, evaluator: &Evaluator, active: &ActiveRule, at: i64) -> Evaluation {
        // Schedule the first boundary even if the source was unreadable
        // when this rule was adopted. No paths enter authored history.
        let (told, start) = if active.rule.name == SOURCE_UNREADABLE {
            (
                self.unreadable.map(|since| format!("since {since}")),
                self.unreadable
                    .map(|since| since.unix_ms().saturating_add(3_600_000)),
            )
        } else if active.rule.name == SLOW_FILL {
            (
                self.slow_fill.as_ref().map(|(_, words)| words.clone()),
                None,
            )
        } else {
            (
                match (self.running, self.ended) {
                    (Some(since), _) => Some(format!("since {since}")),
                    (None, Some((since, until))) => Some(format!("ended: from {since} to {until}")),
                    (None, None) => None,
                },
                None,
            )
        };
        let rows = told
            .into_iter()
            .map(|words| {
                let occurrence = Occurrence {
                    id: format!("{}:{words}", active.rule.name),
                    period: String::new(),
                };
                Row {
                    observed: evaluator
                        .observed_row(&active.version, &occurrence)
                        .map_or(at, |old| old.observed),
                    occurrence,
                    reference: words,
                    start,
                    end: None,
                    origin: Origin::Source,
                    evidence: serde_json::Value::Null,
                }
            })
            .collect();
        Evaluation {
            rule: active.version.clone(),
            at,
            complete: true,
            rows,
            value: None,
        }
    }
}

fn observe(
    reader: &Reader<'_>,
    context: &Arc<Context>,
    evaluator: &Evaluator,
    active: &ActiveRule,
    query: &str,
) -> Result<Evaluation, HeldNoticeBody> {
    let ask = crate::daemon::query::QueryRequest::new(query, Arc::clone(context));
    let options = crate::daemon::query::execution_options(reader, &ask, 0)?;
    let selection = reader.prepare_query_selection(query, &options)?;
    let program = selection.program();
    if !program.incomplete.is_empty() {
        return Err(program.incomplete.join(", ").into());
    }
    let at = context.clock.now.as_millisecond();
    let mut seen = BTreeSet::new();
    let mut rows = Vec::new();
    let mut value = None;
    reader.visit_occurrences(&selection, true, |_, row| -> Result<_, HeldNoticeBody> {
        use std::ops::ControlFlow::Continue;
        // The selection binds identities before display removes hidden keys.
        let target = row.target.map(|target| target.reference()).or(row.hit);
        let reference = match target {
            Some(Reference::Session(session)) => {
                Reference::Session(reader.logical_root(&session)?).to_string()
            }
            Some(Reference::Delivery(id)) => {
                if active.author != Author::Shipped
                    || reader.delivery(&id)?.is_none_or(|(record, _)| {
                        record.sender == polylogue_model::DeliverySender::Signal
                    })
                    // What another archive delivered is not news here.
                    || reader.delivery_is_history(&id)?
                {
                    return Ok(Continue(()));
                }
                Reference::Delivery(id).to_string()
            }
            Some(reference) => reference.to_string(),
            None => canonical_json::canonical_hash(
                "notice-row",
                row.identity
                    .as_ref()
                    .ok_or("notice result has no stable identity")?,
            )
            .map_err(|e| e.to_string())?
            .to_hex()
            .to_string(),
        };
        if row.values.get("kind").and_then(|v| v.as_str()) == Some("injected_context")
            || !seen.insert(reference.clone())
        {
            return Ok(Continue(()));
        }
        if rows.is_empty() && row.aggregates.len() == 1 {
            value = row.aggregates.values().next().copied().flatten()
        } else {
            value = None
        }
        let occurrence = Occurrence {
            id: reference.clone(),
            period: String::new(),
        };
        let observed = evaluator
            .observed_row(&active.version, &occurrence)
            .map_or(at, |old| old.observed);
        rows.push(Row {
            occurrence,
            reference,
            observed,
            start: None,
            end: None,
            origin: Origin::Source,
            evidence: row.values,
        });
        Ok(Continue(()))
    })?;
    Ok(Evaluation {
        rule: active.version.clone(),
        at,
        complete: true,
        rows,
        value,
    })
}

/// The shipped query for lost briefs, asked only of the briefs that can
/// match it; `None` when there are none. Its outcome condition alone would
/// decide the outcome of every delivery ever made, after each commit.
fn lost_briefs(query: &str, unsent: &BTreeSet<String>) -> Option<String> {
    if unsent.is_empty() {
        return None;
    }
    let ids = unsent
        .iter()
        .map(|id| format!("\"{}\"", id.replace('\\', "\\\\").replace('"', "\\\"")))
        .collect::<Vec<_>>();
    Some(format!("{query} id:({})", ids.join("|")))
}

pub(super) fn advance(
    checkpoint: &mut Checkpoint,
    rules: Vec<ActiveRule>,
    observations: Vec<Evaluation>,
    at: i64,
    calendar: &DayCalendar,
    resuming: bool,
) -> Result<AdvanceOutput, HeldNoticeBody> {
    let evaluator = &mut checkpoint.evaluator;
    for old in &checkpoint.rules {
        if !rules.iter().any(|r| r.version.id == old.version.id) {
            evaluator.withdraw(&old.version)
        }
    }
    for rule in &rules {
        evaluator
            .replace_rule(rule.clone(), at, calendar)
            .map_err(|e| e.to_string())?
    }
    checkpoint.rules = rules;
    for observation in observations {
        evaluator.observe(observation).map_err(|e| e.to_string())?
    }
    let host = checkpoint
        .host
        .as_mut()
        .ok_or("missing standalone host policy")?;
    if resuming {
        evaluator.resume(at, calendar, host)
    } else {
        evaluator.advance(at, calendar, host)
    }
    .map_err(|e| e.to_string().into())
}

#[derive(Default)]
pub(super) struct Worker {
    last: Option<polylogue_model::BlobHash>,
    empty: Option<Evaluator>,
    health: Health,
    firings: polylogue_store::read::LastFirings,
    unsent: polylogue_store::read::UnsentBriefs,
}

fn next_due(checkpoint: &Checkpoint) -> Option<i64> {
    checkpoint
        .evaluator
        .next_due()
        .into_iter()
        .chain(checkpoint.host.as_ref().and_then(HostPolicy::next_due))
        .min()
}

impl Worker {
    pub(super) fn refresh(
        &mut self,
        d: &Daemon,
        context: Arc<Context>,
    ) -> Result<(Option<i64>, Vec<PendingDelivery>), HeldNoticeBody> {
        let reader = d.reads.reader()?;
        let (prior, mut checkpoint) = load_or_initial(d, &reader, &context)?;
        let now = context.clock.now.as_millisecond();
        if now < checkpoint.evaluator.now() {
            return Err("clock precedes the stored evaluator checkpoint".into());
        }
        if checkpoint.rules.is_empty()
            && let Some(empty) = &self.empty
        {
            checkpoint.evaluator = empty.clone();
        }
        let attention = local_attention(&reader, &context)?;
        let host = checkpoint
            .host
            .as_mut()
            .ok_or("missing standalone host policy")?;
        host.set_settings(HostSettings {
            product: "polylogue".into(),
            quiet_hours: attention.quiet,
            away_command: d.config.notices.notifications().away_command.is_some(),
            ..HostSettings::default()
        });
        host.budget.per_hour = attention.budget;
        let annotations =
            crate::daemon::query::annotations::list(&reader, "kind:notice_rule", &context)
                .map_err(|e| e.to_string())?;
        let firings = self.firings.read(&reader)?;
        let mut rules = Vec::new();
        let mut held = Vec::new();
        let mut unusable = Vec::new();
        let mut authored = Vec::new();
        let mut overridden = BTreeSet::new();
        let mut shown = |id: String, author: String, rule: &shared_signals::Rule| {
            rules.push(NoticeRule {
                held: None,
                id,
                author,
                name: rule.name.clone(),
                query: rule.query.clone(),
                last_fired: firings
                    .get(&rule.name)
                    .copied()
                    .and_then(polylogue_model::Timestamp::from_unix_ms),
            });
        };
        for annotation in annotations {
            let id = format!("authored:{}", annotation.fact.root);
            let definition = match definition(&annotation, &d.config.notices.configuration()) {
                Ok(value) => value,
                Err(reason) => {
                    unusable.push(UnusableRule { id, reason });
                    continue;
                }
            };
            overridden.insert(definition.rule.name.clone());
            shown(
                id.clone(),
                annotation.fact.author.to_string(),
                &definition.rule,
            );
            let Some(author) = confirmed(&reader, &annotation, &checkpoint.owner)? else {
                held.push(held_rule(&id));
                continue;
            };
            let via = annotation.fact.reference().to_string();
            let mut revision = 1;
            if let Some(old) = checkpoint.rules.iter().find(|r| r.version.id == id) {
                revision = old
                    .version
                    .revision
                    .checked_add(u64::from(old.via != via))
                    .ok_or("notice revision overflow")?;
            }
            authored.push(ActiveRule {
                version: RuleVersion {
                    product: "polylogue".into(),
                    id,
                    revision,
                },
                author,
                via,
                rule: definition.rule,
                live: false,
                shipped: Default::default(),
            });
        }
        for old in &checkpoint.rules {
            if let Some(root) = old.version.id.strip_prefix("authored:")
                && !authored.iter().any(|r| r.version.id == old.version.id)
                && !held.iter().any(|h| h.id.as_ref() == Some(&old.version.id))
                && !reader
                    .annotation_family_heads(root)?
                    .is_some_and(|heads| heads.is_empty())
            {
                held.push(held_rule(&old.version.id));
            }
        }
        let mut defaults = defaults();
        for active in &defaults {
            if !overridden.contains(&active.rule.name) {
                shown(active.version.id.clone(), "built-in".into(), &active.rule)
            }
        }
        defaults.retain(|r| !overridden.contains(&r.rule.name));
        let mut effective =
            shared_signals::effective_rules(&defaults, &authored).map_err(|e| e.to_string())?;
        let mut observations = vec![];
        let filling = reader.index_filling()?;
        self.health.look(d, context.clock.now.into());
        for active in effective.iter().filter(|r| r.rule.enabled) {
            if status_rule(&active.version.id) {
                observations.push(self.health.evaluation(&checkpoint.evaluator, active, now));
                continue;
            }
            if filling {
                held.push(held_rule(&active.version.id));
                continue;
            }
            let shipped_lost = active.author == Author::Shipped && active.rule.name == BRIEF_LOST;
            let query = if shipped_lost {
                lost_briefs(&active.rule.query, self.unsent.read(&reader)?)
            } else {
                Some(active.rule.query.clone())
            };
            let Some(query) = query else {
                observations.push(Evaluation {
                    rule: active.version.clone(),
                    at: now,
                    complete: true,
                    rows: vec![],
                    value: None,
                });
                continue;
            };
            match observe(&reader, &context, &checkpoint.evaluator, active, &query) {
                Ok(observation) => observations.push(observation),
                Err(error) if error.during_stop(d) => return Err(error),
                Err(error) => held.push(HeldNotice {
                    id: Some(active.version.id.clone()),
                    reason: error.reason,
                    detail: error.detail.map(|detail| *detail),
                }),
            }
        }
        // A held revision retains its previous baseline. No incomplete
        // input can withdraw it or advance a pending duration.
        let blocked = held
            .iter()
            .filter_map(|h| h.id.clone())
            .collect::<BTreeSet<_>>();
        effective.retain(|r| !blocked.contains(&r.version.id));
        let idle = effective.iter().all(|r| r.author == Author::Shipped)
            && observations.iter().all(|o| o.rows.is_empty())
            && checkpoint
                .rules
                .iter()
                .all(|r| blocked.contains(&r.version.id));
        for old in &checkpoint.rules {
            if blocked.contains(&old.version.id) {
                effective.push(old.clone());
                observations.push(Evaluation {
                    rule: old.version.clone(),
                    at: now,
                    complete: false,
                    rows: vec![],
                    value: None,
                });
            }
        }
        // A hold qualifies the known rule. Only holds whose definition is
        // unavailable need a separate entry (e.g. a retained checkpoint).
        held.retain(|hold| !unusable.iter().any(|bad| hold.id.as_ref() == Some(&bad.id)));
        for rule in &mut rules {
            if let Some(i) = held.iter().position(|h| h.id.as_ref() == Some(&rule.id)) {
                let mut reason = held.remove(i);
                reason.id = None;
                rule.held = Some(Box::new(reason));
            }
        }
        *d.notice_rules.locked() = Some(NoticeRules::Observed {
            rules,
            unusable,
            held,
        });
        d.status.changed();
        drop(reader);
        if idle && !checkpoint.rules.is_empty() {
            return Ok((None, vec![]));
        }
        // Our own commits also wake the worker. Compare observations without
        // their sample time so a checkpoint cannot cause another checkpoint.
        let contents = observations
            .iter()
            .map(|o| (&o.rule, o.complete, &o.rows, o.value))
            .collect::<Vec<_>>();
        let key = polylogue_model::BlobHash::of(
            &serde_json::to_vec(&(&effective, contents, attention.quiet, attention.budget))
                .map_err(|e| e.to_string())?,
        );
        let due = next_due(&checkpoint);
        if self.last == Some(key) && due.is_none_or(|at| at > now) {
            return Ok((due, vec![]));
        }
        let calendar = DayCalendar::new(context.clock.day.clone());
        let mut output = advance(
            &mut checkpoint,
            effective,
            observations,
            now,
            &calendar,
            self.last.is_none(),
        )?;
        // An archive restored into this one may have told of the same
        // occurrence. The evaluator has used it up; nobody is told again.
        let reader = d.reads.reader()?;
        let mut news = Vec::with_capacity(output.deliveries.len());
        for delivery in output.deliveries {
            if !reader.delivery_is_history(delivery.id())? {
                news.push(delivery);
            }
        }
        output.deliveries = news;
        drop(reader);
        let due = next_due(&checkpoint);
        // A fresh archive with no matches need not write authored history.
        // Retain the empty baseline so the first arrival is still new.
        if idle && output.is_empty() {
            self.last = Some(key);
            self.empty = Some(checkpoint.evaluator);
            return Ok((due, vec![]));
        }
        self.empty = None;
        let pending = outlets::commit(d, &context, prior, checkpoint, output.deliveries)?;
        self.last = Some(key);
        Ok((due, pending))
    }
}
