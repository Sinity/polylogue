//! Typed answers and the authored writes they perform.
use super::Daemon;
use crate::brief::{self, BriefRequest};
use crate::daemon::Failure;
use crate::protocol::ProductCode as _;
use command_surface::{Answer, Outcome};
use polylogue_model::user::{Delivery, StepWrite, UserWrite};
use polylogue_model::{Cause, Code};
use polylogue_reading::operation::{Context, Invocation};
use polylogue_store::{StoreError, archive::writer::Committed, user_writes};
use serde_json::Value;
use std::sync::Arc;

/// A query's answer over a snapshot missing `missing`: degraded, with the
/// missing work's sentences, when the index has not caught up or a part is
/// incomplete; empty when it matched nothing; ok otherwise.
pub(crate) fn query_outcome(
    answer: crate::daemon::query::QueryAnswer,
    missing: &[polylogue_model::missing::Missing],
) -> Answer<crate::protocol::query::Answer> {
    let crate::daemon::query::QueryAnswer {
        value,
        measure_notes,
        ..
    } = answer;
    let gaps = polylogue_model::missing::sentences(missing);
    let (empty, incomplete) = (value.is_empty(), value.is_incomplete());
    // As under the rows: first what is missing from them, then what explains them.
    let mut notes = match &value {
        crate::protocol::query::Answer::Rows(rows) => {
            [&rows.incomplete[..], &rows.notes[..]].concat()
        }
        _ => measure_notes,
    };
    // While the index is rebuilt an empty answer covers only what it holds
    // so far; the rebuild's own sentence says how far that reaches.
    if empty
        && missing
            .iter()
            .any(|item| item.kind == polylogue_model::missing::MissingKind::IndexBuilding)
    {
        notes.push("nothing matched in the part of the archive indexed so far".to_owned());
    }
    let degraded = polylogue_model::missing::gaps(missing);
    notes.extend(gaps);
    if degraded || incomplete {
        return Answer::degraded(value, notes);
    }
    let mut answer = if empty {
        Answer::empty(value)
    } else {
        Answer::ok(value)
    };
    answer.envelope.notes = notes;
    answer
}

pub(crate) fn import_answer(
    report: polylogue_engine::ImportReport,
) -> Answer<polylogue_engine::ImportReport> {
    let dry_run = report.dry_run;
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
    for pack in &report.packs {
        let count = |outcome: &str| pack.outcomes.get(outcome).copied().unwrap_or_default();
        let path = pack.path.display();
        let (conflicting, unresolved) = (count("conflicting"), count("unresolved"));
        if conflicting > 0 {
            missing.push(format!(
                "{path}: {conflicting} records conflict with what is here. The incoming records are stored but unavailable to readers: {}{}",
                pack.conflicts.join(", "),
                if conflicting > pack.conflicts.len() as u64 {
                    ", ..."
                } else {
                    ""
                },
            ));
        }
        if unresolved > 0 {
            missing.push(format!(
                "{path}: {unresolved} records build on others that are not here yet; \
                 import the pack that holds those"
            ));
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
            write!(note, " ({})", reasons.join(", ")).expect("writing into a String cannot fail");
        }
        missing.push(note);
    }
    let already_stored = report.imported.is_empty() && !report.already_stored.is_empty();
    let mut answer = if missing.is_empty() {
        Answer::ok(report)
    } else {
        Answer::degraded(report, missing)
    };
    if dry_run {
        answer = answer.with_note("Dry run. No new bytes or sessions were stored.");
    } else if already_stored && matches!(answer.outcome, Outcome::Ok(_)) {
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

pub(crate) struct ContextRead<'a> {
    pub reader: polylogue_store::Reader<'a>,
    pub pending: &'a [polylogue_model::user::UserRequest],
    pub reserve: Option<&'a polylogue_store::read::limit::ReadLimit>,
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
    read: ContextRead<'_>,
) -> Answer<crate::brief::BriefReply> {
    use polylogue_store::read::limit::ReadLimit;
    let is_advisory = matches!(ask, BriefRequest::Advisory { .. });
    // What a hook is given becomes a delivery, which could not be recorded.
    if for_hook && let Err(error) = d.archive.write_hold().admit() {
        return if is_advisory {
            advisory_silence()
        } else {
            store_error(&error)
        };
    }
    let ContextRead {
        reader,
        pending: pending_deliveries,
        reserve: brief_limit,
    } = read;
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
    let prepare = || -> Result<_, Box<Answer<crate::brief::BriefReply>>> {
        // A settings error stays the reason similarity cannot rank.
        let search = matches!(ask, BriefRequest::Words { .. });
        let provider = if !search {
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
        let near = |q: &str, narrow| {
            super::super::query::ranking_similarity(&reader, &d.warm, &provider, q, narrow)
        };
        let near: Option<&crate::daemon::query::NearFn<'_>> =
            (!matches!(provider, Ok(None))).then_some(&near);
        let ranking_identity = search
            .then(|| {
                crate::embeddings::ranking_key(
                    &reader,
                    provider.as_ref().ok().and_then(Option::as_ref),
                )
            })
            .flatten();
        let position = reader
            .read_position()
            .map_err(|e| Box::new(store_error(&e)))?;
        let prepared_position = position.clone();
        let coverage = matches!(
            ask,
            BriefRequest::SessionStart { .. } | BriefRequest::Compact { .. }
        )
        .then(|| -> polylogue_store::Result<_> {
            let missing = match &ask {
                BriefRequest::SessionStart {
                    session: Some(me), ..
                } => d.missing_leaving_out(&reader, me)?,
                _ => d.missing(&reader)?,
            };
            Ok(brief::BriefArchiveScope { position, missing })
        })
        .transpose()
        .map_err(|e| Box::new(store_error(&e)))?;
        // Devkit keeps its run history beside Polylogue's state directory.
        let checks = d
            .state_dir
            .parent()
            .unwrap_or(&d.state_dir)
            .join("devkit/runs.db");
        let prepared = brief::prepare(
            crate::brief::BriefContext {
                reader: &reader,
                pending_deliveries,
                coverage: coverage.as_ref(),
                delivery_id: for_hook.then_some(request_id.as_str()),
                context: operation,
                ranking_identity: ranking_identity.as_deref(),
                near,
                checks: Some(&checks),
            },
            &pending_refs,
            ask,
            budget_tokens,
        )
        .map_err(|e| match &request_limit {
            Some(limit)
                if limit.check().is_err() || matches!(e, StoreError::ReadDeadlineExceeded) =>
            {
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
        reader
            .scope_token()
            .check()
            .map_err(|e| Box::new(store_error(&e)))?;
        Ok((prepared, prepared_position, coverage))
    };
    let prepared = match &brief_limit {
        Some(limit) => limit.scope(prepare),
        None => prepare(),
    };
    drop(reader);
    // An advisory never blocks and fails open: preparation that runs out of
    // its 20 ms cap (intersected with the caller's bound), or whose
    // selection changed under it, answers with nothing on every surface. A
    // store failure is reported, never read as an empty advisory.
    let silent = advisory_silence;
    let (mut prepared, prepared_position, coverage) = match prepared {
        Ok(prepared) => prepared,
        Err(answer)
            if is_advisory
                && (request_limit
                    .as_ref()
                    .is_some_and(|limit| limit.check().is_err())
                    || answer.failure().is_some_and(|failure| {
                        matches!(
                            failure.product_code(),
                            Some(Code::DeadlineExceeded | Code::Cancelled | Code::ScopeChanged)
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
    if for_hook {
        // Seal the same text the hook will give the harness in the receipt.
        prepared.text = polylogue_render::terminal::escape(&prepared.text);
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
        chat: None,
    });
    // The advisory's cooldown starts when it is handed to the hook.
    if record.is_some()
        && let Some(reservation) = &reservation
    {
        reservation.delivered(operation.clock.now.as_millisecond());
    }
    // A brief made before the archive caught up is degraded, as a listing
    // or a read over the same snapshot is.
    let missing = coverage
        .as_ref()
        .map_or_else(Vec::new, |coverage| coverage.missing.clone());
    let reply = crate::brief::BriefReply {
        delivery: record.is_some().then_some(request_id),
        record,
        prepared,
        coverage,
    };
    crate::protocol::read(reply, &missing, &[], false)
}

/// A claimed delivery waits for its committed receipt. Prepared context
/// queues its full record for the existing advice and brief overlay. Both
/// report output that already happened, whether or not the caller is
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
    // Only the daemon observer can attribute native transcript evidence.
    if matches!(
        outcome,
        polylogue_model::DeliveryOutcome::InConversation
            | polylogue_model::DeliveryOutcome::Tracking
            | polylogue_model::DeliveryOutcome::Closed
            | polylogue_model::DeliveryOutcome::Routed
            | polylogue_model::DeliveryOutcome::Progress
    ) {
        return Failure::bad_value("that event requires native delivery evidence").answer();
    }
    let receipt =
        record.is_none() && invocation.authorship.via == polylogue_model::authorship::Channel::Hook;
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
        // a separate observation establishes transcript inclusion.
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
    if receipt {
        return match d
            .acts
            .reports
            .while_open(|| {
                d.writer()
                    .archive()
                    .accept_delivery(request)
                    .and_then(|wait| {
                        wait.recv().map_err(|std::sync::mpsc::RecvError| {
                            polylogue_store::StoreError::WriterGone
                        })?
                    })
            })
            .unwrap_or(Err(polylogue_store::StoreError::Stopped))
        {
            Ok(_) => Answer::ok(serde_json::json!({"id": id, "queued": false})),
            Err(error) => store_error(&error),
        };
    }
    match d.acts.queue_delivery(d.writer().archive(), &id, request) {
        Ok(()) => Answer::ok(serde_json::json!({ "id": id, "queued": true })),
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
/// selected generation through the writer queue to its commit.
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
    error(refused.0, refused.message())
}

/// The accepted write of this request ID, when there is one. The same ID with another intent remains a conflict.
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

/// Resolve in the same operation as a line, with the browser's stricter
/// requirement of one message in one recorded conversation.
pub(crate) fn query_targets_in(
    d: &Daemon,
    reader: &polylogue_store::Reader<'_>,
    query: &str,
    invocation: &polylogue_reading::operation::Invocation,
    container: Option<&polylogue_model::Reference>,
) -> Result<Vec<polylogue_model::Reference>, Failure> {
    use crate::daemon::query::{QueryRequest, SelectionUse, accept_selection, with_ranking};
    with_ranking(
        reader,
        &d.warm,
        &d.config,
        invocation.allows_model_calls(),
        |identity, near| {
            let ask = QueryRequest::new(query, d.resolve_operation_context(invocation.clone())?)
                .ranked(identity, near);
            let usage = container.map_or(SelectionUse::Targets, SelectionUse::Browser);
            accept_selection(reader, &ask, Some(d), usage)?
                .references
                .ok_or_else(|| Failure::bad_request("annotations require identifiable rows"))
        },
    )
}
