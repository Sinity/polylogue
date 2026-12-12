//! Typed answers and the authored writes they perform.
use super::Daemon;
use crate::brief::{self, BriefRequest};
use crate::daemon::Failure;
use command_surface::{Answer, Outcome};
use polylogue_model::user::{Delivery, StepWrite, UserWrite};
use polylogue_model::{Cause, Code};
use polylogue_reading::operation::{Context, Invocation};
use polylogue_store::{StoreError, archive::writer::Committed, user_writes};
use serde_json::Value;
use std::collections::HashSet;
use std::sync::Arc;
use std::time::Instant;

/// A query's answer over a snapshot missing `missing`: degraded, with the
/// missing work's sentences, when the index has not caught up or a part is
/// incomplete; empty when it matched nothing; ok otherwise.
pub(crate) fn query_outcome(
    answer: crate::daemon::query::QueryAnswer,
    missing: &[polylogue_model::missing::Missing],
) -> Answer<crate::protocol::query::Answer> {
    let crate::daemon::query::QueryAnswer {
        value,
        outcome,
        notes,
        ..
    } = answer;
    let (gaps, missing_notes) = polylogue_model::missing::sentences(missing);
    let mut notes = notes;
    // While the index is rebuilt an empty answer covers only what it holds
    // so far; the rebuild's own sentence says how far that reaches.
    if outcome == crate::daemon::query::Outcome::Empty
        && missing
            .iter()
            .any(|item| item.kind == polylogue_model::missing::MissingKind::IndexBuilding)
    {
        notes.push("nothing matched in the part of the archive indexed so far".to_owned());
    }
    let degraded = !gaps.is_empty();
    notes.extend(gaps);
    notes.extend(missing_notes);
    if degraded || outcome == crate::daemon::query::Outcome::Incomplete {
        return Answer::degraded(value, notes);
    }
    let mut answer = if outcome == crate::daemon::query::Outcome::Empty {
        Answer::empty(value)
    } else {
        Answer::ok(value)
    };
    answer.envelope.notes = notes;
    answer
}

pub(crate) fn import_answer(
    report: polylogue_engine::ImportReport,
    dry_run: bool,
) -> Answer<polylogue_engine::ImportReport> {
    let mut missing = Vec::new();
    if !dry_run && (!report.refused.is_empty() || !report.work.errors.is_empty()) {
        missing.extend(report.refused.iter().map(|r| {
            let label = if r.code == Code::Refused {
                "refused"
            } else {
                "failed"
            };
            format!("{label} {}: {}", r.path.display(), r.reason)
        }));
        missing.extend(report.work.errors.iter().map(ToString::to_string));
        if report.imported.is_empty() && report.already_stored.is_empty() {
            let problem = missing.join("\n");
            if let Some(failure) = report.work.errors.iter().find(|failure| {
                failure.code == Code::NotFound
                    || !matches!(failure.cause, Cause::Content | Cause::Request)
            }) {
                return error(failure.code, problem);
            }
            if let Some(failure) = report
                .refused
                .iter()
                .find(|failure| failure.code != Code::Refused)
            {
                return error(failure.code, problem);
            }
            return Failure::refusal(polylogue_model::Reason::ImportRefused { problem }).answer();
        }
        polylogue_store::log!(
            warning,
            "import incomplete: {}",
            missing.join(" | ").replace('\n', " | ")
        );
    }
    match &report.readable {
        polylogue_engine::Readable::Now => {}
        polylogue_engine::Readable::Incomplete { pending, failed } => {
            missing.extend(
                pending
                    .iter()
                    .map(|path| format!("stored, not yet readable: {}", path.display())),
            );
            for failure in failed {
                let reason = failure.to_string();
                if !missing.contains(&reason) {
                    missing.push(reason);
                }
            }
        }
    }
    for outcome in &report.record_outcomes {
        let unreadable = outcome.records.counts.unreadable;
        if unreadable == 0 {
            continue;
        }
        let mut note = format!(
            "{}: {unreadable} unreadable {}",
            outcome.path.display(),
            if unreadable == 1 { "record" } else { "records" },
        );
        if !outcome.records.unreadable_reasons.is_empty() {
            use std::fmt::Write as _;
            let reasons = outcome
                .records
                .unreadable_reasons
                .iter()
                .map(|(reason, count)| format!("{count} {reason}"))
                .collect::<Vec<_>>();
            let _ = write!(note, " ({})", reasons.join(", "));
        }
        missing.push(note);
    }
    let already_stored = report.imported.is_empty() && !report.already_stored.is_empty();
    let mut answer = if missing.is_empty() {
        Answer::ok(report)
    } else {
        Answer::degraded(report, missing)
    };
    if already_stored && matches!(answer.outcome, Outcome::Ok(_)) {
        answer = answer.with_note("Everything named was already stored.");
    }
    answer
}

pub(crate) fn error<T>(code: polylogue_model::Code, message: impl ToString) -> Answer<T> {
    Failure::new(code, message).answer()
}

/// A failed store operation. Saved preparations have their operation's
/// own declared result and are handled where that preparation is made.
pub(crate) fn store_error<T>(e: &StoreError) -> Answer<T> {
    Failure::store(e).answer()
}

/// How much of a session-start brief's remaining time its sections leave
/// for the answer to reach the caller: a fifth, at most a second.
pub(crate) fn answer_reserve(left: std::time::Duration) -> std::time::Duration {
    (left / 5).min(std::time::Duration::from_secs(1))
}

/// The answer of an advisory that has nothing to offer: also its answer
/// when preparation cannot finish within its cap, on every surface.
pub(crate) fn advisory_silence() -> Answer<crate::brief::BriefReply> {
    Answer::ok(crate::brief::BriefReply {
        delivery: None,
        record: None,
        prepared: crate::advisory::empty(),
        coverage: None,
    })
}

/// Prepares context and writes nothing. For a hook (`for_hook`) the answer
/// also carries the delivery the context becomes: its ID, chosen before
/// the text is prepared and written into it, and the record the hook hands
/// back with its receipt once it has written the text to its harness
/// ([`delivery_event`]). A brief a caller asks for itself is no delivery.
/// A session-start brief stops its sections early enough to answer before
/// the request's deadline.
pub(crate) fn context(
    d: &Daemon,
    request_id: String,
    ask: &BriefRequest,
    for_hook: bool,
    budget_tokens: command_surface::TokenBudget,
    operation: &Arc<Context>,
) -> Answer<crate::brief::BriefReply> {
    use polylogue_store::read::limit::ReadLimit;
    let is_advisory = matches!(ask, BriefRequest::Advisory { .. });
    let is_compact = matches!(ask, BriefRequest::Compact { .. });
    // One advisory at a time per recipient session, and none within its
    // cooldown; other sessions' advisories go on beside it.
    let reservation = if let BriefRequest::Advisory { session, .. } = ask {
        match d
            .advisories
            .reserve(session, operation.clock.now.as_millisecond())
        {
            Some(reservation) => Some(reservation),
            None => return advisory_silence(),
        }
    } else {
        None
    };
    // Read pending records before opening the snapshot, so every accepted
    // delivery is represented here or in the committed rows we read.
    let pending_deliveries = if is_compact {
        Vec::new()
    } else {
        d.writer().archive().pending_deliveries()
    };
    let pending_refs: Vec<_> = pending_deliveries
        .iter()
        .filter_map(|pending| match (&pending.write, ask.recipient()) {
            (UserWrite::Delivered(delivery), Some(recipient))
                if delivery.event == polylogue_model::DeliveryEvent::Advice
                    && delivery.recipient_id.as_deref() == Some(recipient.to_string().as_str()) =>
            {
                Some(delivery.refs.clone())
            }
            _ => None,
        })
        .collect();
    let request_limit = ReadLimit::current();
    let brief_limit = match (ask, &request_limit) {
        (BriefRequest::SessionStart { .. }, Some(limit)) => limit.deadline().map(|deadline| {
            let left = deadline.saturating_duration_since(Instant::now());
            ReadLimit::at(
                deadline
                    .checked_sub(answer_reserve(left))
                    .unwrap_or(deadline),
                limit.cancellation.child(),
            )
        }),
        _ => None,
    };
    let prepare = || -> Result<_, Box<Answer<crate::brief::BriefReply>>> {
        let reader = d.reads.reader().map_err(|e| Box::new(store_error(&e)))?;
        // A settings error stays the reason similarity cannot rank.
        let provider = if is_advisory || is_compact {
            Ok(None)
        } else {
            let settings = reader
                .settings_snapshot(&operation.invocation().machine)
                .map_err(|error| Box::new(store_error(&error)))?;
            super::super::query::ranking_provider(
                &settings,
                &d.config,
                operation.invocation().allows_model_calls(),
            )
        };
        let near =
            |q: &str| super::super::query::ranking_similarity(&reader, &d.warm, &provider, q);
        let near: Option<&crate::daemon::query::NearFn<'_>> =
            (!matches!(provider, Ok(None))).then_some(&near);
        let ranking_identity = crate::embeddings::ranking_key(
            &reader,
            provider.as_ref().ok().and_then(Option::as_ref),
        );
        let position = reader
            .read_position()
            .map_err(|e| Box::new(store_error(&e)))?;
        let prepared_position = position.clone();
        let coverage = matches!(
            ask,
            BriefRequest::SessionStart { .. } | BriefRequest::Compact { .. }
        )
        .then(|| {
            d.missing(&reader)
                .map(|missing| brief::BriefArchiveScope { position, missing })
        })
        .transpose()
        .map_err(|e| Box::new(store_error(&e)))?;
        let prepared = brief::prepare(
            crate::brief::BriefContext {
                reader: &reader,
                pending_deliveries: &pending_deliveries,
                coverage: coverage.as_ref(),
                delivery_id: &request_id,
                context: operation,
                ranking_identity: ranking_identity.as_deref(),
                near,
            },
            &d.scope,
            &pending_refs,
            ask,
            budget_tokens,
        )
        .map_err(|e| match &request_limit {
            Some(limit) if limit.check().is_err() => {
                let text = match ask {
                    BriefRequest::Words { text, .. } => Some(text.as_str()),
                    _ => None,
                };
                Box::new(crate::daemon::execution::stopped_read(
                    &e, "context", text, limit,
                ))
            }
            _ => Box::new(store_error(&e)),
        })?;
        Ok((prepared, prepared_position, coverage))
    };
    let prepared = match &brief_limit {
        Some(limit) => limit.scope(prepare),
        None => prepare(),
    };
    // An advisory never blocks and fails open: preparation that runs out of
    // its 20 ms cap (intersected with the caller's bound), or whose
    // selection changed under it, answers with nothing on every surface. A
    // store failure is reported, never read as an empty advisory.
    let silent = advisory_silence;
    let (prepared, prepared_position, coverage) = match prepared {
        Ok(prepared) => prepared,
        Err(answer)
            if is_advisory
                && (request_limit
                    .as_ref()
                    .is_some_and(|limit| limit.check().is_err())
                    || answer.failure().is_some_and(|failure| {
                        matches!(
                            failure.code.as_deref(),
                            Some("deadline_exceeded" | "cancelled" | "scope_changed")
                        )
                    })) =>
        {
            return silent();
        }
        Err(answer) => return *answer,
    };
    if is_advisory
        && request_limit
            .as_ref()
            .is_some_and(|limit| limit.check().is_err())
    {
        return silent();
    }
    // The request's own deadline and cancellation still apply.
    if let Some(limit) = &request_limit
        && let Err(error) = limit.check()
    {
        let text = match ask {
            BriefRequest::Words { text, .. } => Some(text.as_str()),
            _ => None,
        };
        return crate::daemon::execution::stopped_read(&error, "context", text, limit);
    }
    let record = (for_hook && !prepared.empty).then(|| Delivery {
        recipient_kind: if ask.recipient().is_some() {
            "session".into()
        } else {
            "operator".into()
        },
        recipient_id: ask.recipient().map(ToString::to_string),
        sender: polylogue_model::DeliverySender::Hook,
        event: prepared.event,
        cwd: ask.cwd().map(|c| c.to_string_lossy().into_owned()),
        text: prepared.text.clone(),
        refs: prepared.refs.clone(),
        left_out: prepared.left_out.clone(),
        read_position: Some(prepared_position),
        channel: None,
        control: None,
    });
    // The advisory's cooldown starts when it is handed to the hook.
    if record.is_some()
        && let Some(reservation) = &reservation
    {
        reservation.delivered(operation.clock.now.as_millisecond());
    }
    Answer::ok(crate::brief::BriefReply {
        delivery: record.is_some().then_some(request_id),
        record,
        prepared,
        coverage,
    })
}

/// Queues what a hook reports about a delivery and answers at once; a
/// repeated request ID is applied once. The hook waits only for the
/// hand-over and may have exited before the daemon reads its request; what
/// it reports has happened, so it is recorded whether or not the caller is
/// still connected. A receipt that carries `record` (context the daemon
/// prepared for the hook) writes the delivery and its `delivered` outcome
/// together, under the delivery's own ID; a receipt without one adds an
/// outcome to a delivery already recorded (a claimed message, an answer).
pub(crate) fn delivery_event(
    d: &Daemon,
    invocation: &Invocation,
    request_id: String,
    delivery: String,
    outcome: polylogue_model::DeliveryOutcome,
    detail: Option<String>,
    record: Option<Delivery>,
) -> Answer<Value> {
    let request = match record {
        Some(record) if outcome == polylogue_model::DeliveryOutcome::Delivered => {
            invocation.request(delivery, UserWrite::Delivered(record))
        }
        Some(_) => {
            return Failure::bad_value(format!(
                "a receipt with its record reports `delivered`, not `{}`",
                outcome.as_str()
            ))
            .answer();
        }
        // A hand-over the session's hook reports went through the hook;
        // what it saw in the transcript is evidence, through no channel.
        None => invocation.request(
            request_id,
            UserWrite::DeliveryEvent {
                delivery,
                outcome,
                channel: (outcome == polylogue_model::DeliveryOutcome::Delivered
                    && invocation.authorship.via == polylogue_model::authorship::Channel::Hook)
                    .then_some(polylogue_model::live::channel::Channel::Hook),
                reason: None,
                detail,
            },
        ),
    };
    let id = request.id.clone();
    match d.writer().archive().accept_delivery(request) {
        Ok(written) => {
            d.acts.watch_delivery(&id, written);
            Answer::ok(serde_json::json!({ "id": id, "queued": true }))
        }
        Err(error) => store_error(&error),
    }
}

pub(crate) fn authored_preparation() -> user_writes::PreparationContext {
    user_writes::PreparationContext::new(
        polylogue_sources::origin::ORIGINS
            .iter()
            .map(|origin| origin.name.to_owned())
            .collect(),
    )
}

/// Submits one authored write; a write prepared from a read carries the
/// selected generation through the writer queue to its commit. A write
/// accepted locally but not yet confirmed by Sinex is a degraded answer.
pub(crate) fn submit<T: serde::Serialize>(
    d: &Daemon,
    invocation: &Invocation,
    request_id: String,
    w: UserWrite,
    selected_scope: Option<polylogue_store::ReadScopeToken>,
    present: impl FnOnce(polylogue_model::user::UserOutcome) -> T,
) -> Answer<T> {
    submit_result(d, invocation, request_id, w, selected_scope)
        .map(|committed| present(committed.outcome.outcome))
}

pub(crate) fn submit_result(
    d: &Daemon,
    invocation: &Invocation,
    request_id: String,
    w: UserWrite,
    selected_scope: Option<polylogue_store::ReadScopeToken>,
) -> Answer<Committed<user_writes::WriteResult>> {
    submit_authored(d, invocation, request_id, w.into(), selected_scope, None)
}

pub(crate) fn submit_step_result(
    call: &crate::daemon::handler::Call<'_>,
    write: impl Into<StepWrite>,
    scope: Option<polylogue_store::ReadScopeToken>,
) -> Answer<Committed<user_writes::WriteResult>> {
    let Some(line) = call.accepted_line else {
        return Failure::internal("authored step has no accepted line").answer();
    };
    match line.association(call) {
        Ok(step) => submit_authored(
            call.daemon,
            call.invocation,
            call.request_id.into(),
            write.into(),
            scope,
            Some(step),
        ),
        Err(failure) => failure.answer(),
    }
}

fn submit_authored(
    d: &Daemon,
    invocation: &Invocation,
    request_id: String,
    w: StepWrite,
    selected_scope: Option<polylogue_store::ReadScopeToken>,
    step: Option<polylogue_model::authored::LineStep>,
) -> Answer<Committed<user_writes::WriteResult>> {
    if let Err(failure) = invocation
        .check_parent_lifetime()
        .map_err(Failure::from)
        .and_then(|()| crate::daemon::handler::hand_over("write"))
    {
        return failure.answer();
    }
    let writes = d.writer();
    let request = invocation.request(request_id, w);
    let preparation = authored_preparation();
    let submission = polylogue_store::writer::CheckedRequest {
        request,
        scope: selected_scope,
        preparation: Some(preparation),
        parent: invocation.parent_lifetime(),
    };
    let committed = match step {
        Some(step) => writes.archive().submit_step(submission, step),
        None => writes.archive().submit(
            submission.map_write(|write| {
                let StepWrite::Ready(write) = write else {
                    unreachable!("independent writes are concrete")
                };
                write
            }),
            None,
        ),
    };
    match committed {
        Ok(committed) => Answer::ok(committed),
        Err(error) => store_error(&error),
    }
}

pub(crate) fn write(
    d: &Daemon,
    invocation: &Invocation,
    request_id: String,
    w: UserWrite,
) -> Answer<polylogue_model::user::UserOutcome> {
    submit(d, invocation, request_id, w, None, |outcome| outcome)
}

pub(crate) fn write_from_read(
    d: &Daemon,
    invocation: &Invocation,
    request_id: String,
    w: UserWrite,
    selected_scope: polylogue_store::ReadScopeToken,
) -> Answer<polylogue_model::user::UserOutcome> {
    submit(
        d,
        invocation,
        request_id,
        w,
        Some(selected_scope),
        |outcome| outcome,
    )
}

pub(crate) fn browser_refusal<T>(refused: crate::browser::actions::ChatActionRefusal) -> Answer<T> {
    error(refused.0, refused.0.as_str())
}

pub(crate) fn ok(data: impl serde::Serialize) -> Answer<Value> {
    match serde_json::to_value(data) {
        Ok(data) => Answer::ok(data),
        Err(cause) => error(polylogue_model::Code::Internal, cause),
    }
}

/// The immutable accepted intent, whether confirmed locally or pending in
/// primary mode. The same ID with another intent remains a conflict.
pub(crate) fn accepted_write(
    intended: &UserWrite,
    call: &crate::daemon::handler::Call<'_>,
) -> Result<Option<UserWrite>, Failure> {
    let request = call
        .invocation
        .request(call.request_id.into(), intended.clone());
    let reader = call.reader()?;
    repeated_request(&reader, &request.id, intended, call.invocation)
}

pub(crate) fn repeated_request(
    reader: &polylogue_store::Reader<'_>,
    id: &str,
    intended: &UserWrite,
    invocation: &Invocation,
) -> Result<Option<UserWrite>, Failure> {
    match reader.user_request(id)? {
        Some(previous)
            if previous.machine == invocation.machine
                && previous.authorship == invocation.authorship
                && intended.intent() == previous.write.intent() =>
        {
            Ok(Some(previous.write))
        }
        Some(_) => Err(StoreError::Conflict(id.into()).into()),
        None => Ok(None),
    }
}

/// Refuses new requests once the daemon is stopping.
pub(crate) fn accepting(d: &Daemon) -> Result<(), Failure> {
    if d.is_stopping() {
        return Err(shutting_down());
    }
    Ok(())
}

/// The refusal of a request that arrives, or was queued, while the daemon
/// stops.
pub(crate) fn shutting_down() -> Failure {
    Failure::shutting_down("the daemon has stopped accepting requests")
}

/// Resolve bulk targets through the same pinned selection and acknowledged
/// execution lifecycle used by reads. The returned references keep the rows' own grain.
pub(crate) fn query_targets(
    d: &Daemon,
    reader: &polylogue_store::Reader<'_>,
    query: &str,
    invocation: &polylogue_reading::operation::Invocation,
) -> Result<ResolvedTargets, Failure> {
    resolve_targets(d, reader, query, invocation, None)
}

/// A browser selection additionally requires one stored row in its supplied
/// conversation. The selection must resolve to exactly one message, and that
/// message's recorded session membership must be exactly the supplied session.
pub(crate) fn query_targets_in(
    d: &Daemon,
    reader: &polylogue_store::Reader<'_>,
    query: &str,
    invocation: &polylogue_reading::operation::Invocation,
    container: Option<&polylogue_model::Reference>,
) -> Result<Vec<polylogue_model::Reference>, Failure> {
    resolve_targets(d, reader, query, invocation, container).map(|(targets, _)| targets)
}

type ResolvedTargets = (
    Vec<polylogue_model::Reference>,
    Option<Box<polylogue_model::user::LineSelection>>,
);

fn resolve_targets(
    d: &Daemon,
    reader: &polylogue_store::Reader<'_>,
    query: &str,
    invocation: &polylogue_reading::operation::Invocation,
    container: Option<&polylogue_model::Reference>,
) -> Result<ResolvedTargets, Failure> {
    use polylogue_model::query_objects::{ExecutionPresentation, QueryRun, RunBinding};
    crate::daemon::query::with_ranking(
        reader,
        &d.warm,
        &d.config,
        invocation.allows_model_calls(),
        |ranking_identity, near| {
            let operation = d.resolve_operation_context(invocation.clone())?;
            let ask = crate::daemon::query::QueryRequest::new(query, Arc::clone(&operation))
                .ranked(ranking_identity.clone(), near);
            let options = crate::daemon::query::execution_options(
                reader,
                &ask,
                uuid::Uuid::new_v4().as_u128() as u64,
            )?;
            let selection = reader.prepare_query_selection(query, &options)?;
            if selection.program().shape != polylogue_query::Shape::Rows {
                return Err(Failure::bad_request(
                    "annotations require identifiable rows, not a grouped or aggregate population",
                ));
            }
            let object = selection.query_object()?;
            let query_options = polylogue_store::query::execute::options_snapshot(
                &options,
                false,
                ranking_identity,
            )?;
            let accepted = operation
                .invocation()
                .accepted_request()
                .map(serde_json::to_value)
                .transpose()
                .map_err(Failure::internal)?;
            let mut binding = selection.execution_binding(
                query_options,
                ExecutionPresentation::Query,
                accepted,
            )?;
            binding
                .replay
                .context
                .versions
                .extend(operation.cursor_versions());
            let run = QueryRun {
                id: polylogue_reading::operation::new_run_id(),
                query_id: Some(selection.query_id()),
                at: operation.invocation().at,
                read_position: reader.read_position()?,
                machine: operation.invocation().machine.clone(),
                authorship: operation.invocation().authorship.clone(),
                binding: RunBinding::Original {
                    execution: Box::new(binding),
                },
            };
            let hash = run.binding_hash().map_err(Failure::internal)?;
            let writes = &d.writer();
            operation.invocation().check_parent_lifetime()?;
            writes.archive().begin_query_run(
                Some(object),
                run.clone(),
                operation.invocation().parent_lifetime(),
            )?;
            polylogue_reading::execution::finish(
                writes,
                &run,
                hash,
                || d.config.requests.now(),
                (|| {
                    if !selection.program().incomplete.is_empty() {
                        return Err(Failure::not_yet_available(
                            "the query population is incomplete; no annotation was written",
                        ));
                    }
                    let mut row_count = 0_u64;
                    let mut targets = Vec::new();
                    let mut seen = HashSet::new();
                    reader.visit_selection::<Failure>(&selection, polylogue_store::read::VisitFrom::First, Some(near), |row| {
                        row_count = row_count
                            .checked_add(1)
                            .ok_or_else(|| Failure::internal("selected row count exceeds u64"))?;
                        let reference = row
                            .target
                            .as_ref()
                            .map(polylogue_model::read::ReadTarget::reference)
                            .ok_or_else(|| {
                                Failure::not_yet_available(
                                    "the selected row has no source reference",
                                )
                            })?;
                        if seen.insert(reference.clone()) {
                            targets.push(reference);
                        }
                        Ok(std::ops::ControlFlow::Continue(()))
                    })?;
                    if let Some(polylogue_model::Reference::Session(expected)) = container {
                        let Some(polylogue_model::Reference::Message(message)) = targets.first()
                        else {
                            return Err(Failure::conflict(match targets.first() {
                                None => "the supplied message is missing, ambiguous or belongs to another conversation; capture the conversation and retry".to_string(),
                                Some(first) => format!(
                                    "the supplied source is not a recorded message; the query selected {row_count} rows, first {first}"
                                ),
                            }));
                        };
                        let mut memberships = 0_u8;
                        let mut matches = false;
                        reader.visit_message_sessions(message, |session| {
                            memberships += 1;
                            matches = &session == expected;
                            Ok(if memberships == 2 {
                                std::ops::ControlFlow::Break(())
                            } else {
                                std::ops::ControlFlow::Continue(())
                            })
                        })?;
                        if memberships != 1 || !matches {
                            return Err(Failure::conflict(
                                "the message has missing, ambiguous or mismatching recorded conversation membership",
                            ));
                        }
                    }
                    if container.is_some() && row_count != 1 {
                        return Err(Failure::conflict(
                            "the supplied message is missing or ambiguous; capture the conversation and retry",
                        ));
                    }
                    let count = u64::try_from(targets.len())
                        .map_err(|_| Failure::internal("selected row count exceeds u64"))?;
                    Ok(polylogue_reading::execution::InvocationResult {
                        value: targets,
                        count: Some(count),
                        exact: selection.program().incomplete.is_empty(),
                        next: None,
                    })
                })().map_err(|failure: Failure| polylogue_reading::Error::Operation(failure.error)),
            )
            .map(|completed| {
                let targets = completed.value;
                let retained = if targets.is_empty() {
                    let RunBinding::Original { execution } = run.binding else {
                        unreachable!("target resolution recorded its original execution");
                    };
                    Some(Box::new(polylogue_model::user::LineSelection {
                        run: Some(run.id),
                        binding: *execution,
                        relation: None,
                        matches: None,
                    }))
                } else {
                    None
                };
                (targets, retained)
            })
            .map_err(Failure::from)
        },
    )
}
