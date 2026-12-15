//! The `follow` stream: lines for the sessions a query selects, as their
//! live state changes and their messages and tool calls arrive. It wakes on
//! each committed index change (the live clock commits transitions that
//! come from time alone), reads the selection again and looks again only at
//! the selected sessions whose rows or live state changed since its last
//! look. A deadline that passes ends the request with a timeout.
//!
//! Marks and the last look name rows of one index instance. When the
//! installed index is replaced while following, the stream says so with a
//! `replaced` line and follows on from the new index's present state, as
//! from a first look: row keys and commit numbers of another index prove
//! neither a gap nor a repeat.
use super::Failure;
use crate::daemon::handler::Call;
use crate::protocol::follow::{Line, Marks, step};
use polylogue_model::JsonExt as _;
use polylogue_model::SessionId;
use std::sync::Arc;

pub(crate) fn run(
    call: &Call<'_>,
    operation: &Arc<polylogue_reading::operation::Context>,
    query: &str,
    marks: Option<Marks>,
    output: &mut dyn std::io::Write,
) -> Result<Marks, Failure> {
    let d = call.daemon;
    let interests = polylogue_store::completion::CommittedParts {
        content: true,
        authored: true,
        query_records: false,
    };
    // A cancelled follow (its client gone, or the daemon stopping) stops
    // waiting for the next commit at once. The subscription is the serving
    // writer's, which a replaced index replaces.
    let subscribe =
        || super::wait::Commits::of(d.writer().completion_commits_with_wake(interests, || {}));
    let mut commits = subscribe();
    let mut marks = marks.unwrap_or_default();
    // The index commit number of the last look; before the first look every
    // selected session is looked at.
    let mut looked: Option<i64> = None;
    // The query run is recorded once, at the first look.
    let mut recorded = false;
    loop {
        commits.check(d)?;
        let now = d.config.requests.now().unix_ms();
        {
            let reader = call.reader()?;
            let instance = reader.read_position()?.index_instance;
            if marks.index_instance != instance {
                let replaced = !marks.index_instance.is_empty();
                marks = Marks {
                    index_instance: instance.clone(),
                    sessions: Default::default(),
                };
                looked = None;
                if replaced {
                    crate::protocol::stream::event(
                        output,
                        "record",
                        &Line::Replaced {
                            at: now,
                            index_instance: instance,
                        },
                    )
                    .map_err(Failure::io)?;
                    // Wait for the new writer's commits, and look with a
                    // reader taken after subscribing, so none is missed.
                    commits = subscribe();
                    continue;
                }
            }
            let (counter, changed) = reader.sessions_changed_after(looked.unwrap_or(i64::MAX))?;
            let selected = select(
                &reader,
                operation,
                query,
                now,
                (!std::mem::replace(&mut recorded, true)).then_some(call),
            )?
            .into_iter()
            .collect::<std::collections::BTreeSet<_>>();
            marks
                .sessions
                .retain(|session, _| selected.contains(session));
            for session in selected {
                let mark = marks.sessions.get(&session);
                if looked.is_some() && mark.is_some() && !changed.contains(&session) {
                    continue;
                }
                let Some(snapshot) = reader.follow_snapshot(
                    &session,
                    now,
                    mark.map(|m| (m.message, m.tool_call)),
                )?
                else {
                    continue;
                };
                let (lines, mark) = step(&session, mark, &snapshot, now);
                for line in &lines {
                    crate::protocol::stream::event(output, "record", line).map_err(Failure::io)?;
                }
                marks.sessions.insert(session, mark);
            }
            looked = Some(counter);
        }
        // Marks finish a batch before the client decides whether all sessions settled.
        crate::protocol::stream::event(
            output,
            "record",
            &Line::Marks {
                marks: marks.clone(),
            },
        )
        .map_err(Failure::io)?;
        if commits.remaining().is_some_and(|left| left.is_zero()) {
            return Err(Failure::store(
                &polylogue_store::StoreError::ReadDeadlineExceeded,
            ));
        }
        // What this batch produced reaches a client that reads again
        // before the next commit; waiting for it holds no foreground turn.
        output.flush().map_err(Failure::io)?;
        call.waiting(|| call.output.flush(None))
            .map_err(Failure::io)?;
        call.waiting(|| commits.next(None, "follow wait"));
    }
}

/// The sessions the follow selects now: a session reference names one;
/// any other text is a sessions query, read again at every step so
/// sessions that start matching are followed too.
pub(crate) fn selected(
    reader: &polylogue_store::Reader<'_>,
    operation: &Arc<polylogue_reading::operation::Context>,
    query: &str,
    now: i64,
) -> Result<Vec<String>, Failure> {
    select(reader, operation, query, now, None)
}

fn select(
    reader: &polylogue_store::Reader<'_>,
    operation: &Arc<polylogue_reading::operation::Context>,
    query: &str,
    now: i64,
    history: Option<&Call<'_>>,
) -> Result<Vec<String>, Failure> {
    if let Ok(session) = SessionId::parse(query.trim()) {
        return Ok(vec![session.to_string()]);
    }
    let fields = ["id".to_owned()];
    let ask = crate::daemon::query::QueryRequest {
        fields: &fields,
        ..crate::daemon::query::QueryRequest::new(query, Arc::clone(operation))
    };
    let mut options = crate::daemon::query::execution_options(reader, &ask, 0)?;
    options.clock = query_language::time::Clock::new(
        jiff::Timestamp::from_millisecond(now).map_err(Failure::internal)?,
        options.clock.day.clone(),
    );
    let prepared = reader.prepare_query_selection(query, &options)?;
    if prepared.program().unit != polylogue_query::ast::Unit::Sessions {
        return Err(Failure::bad_request(
            "read --follow takes a session reference or a sessions query",
        ));
    }
    let execute = || {
        let mut out = Vec::new();
        reader.visit_query_values(prepared.program(), None, |row| -> Result<_, Failure> {
            if let Some(id) = row.str("id") {
                out.push(id.to_owned());
            }
            Ok(std::ops::ControlFlow::Continue(()))
        })?;
        Ok(polylogue_reading::execution::InvocationResult {
            count: Some(out.len() as u64),
            exact: prepared.program().incomplete.is_empty(),
            value: out,
            next: None,
        })
    };
    let Some(call) = history else {
        return execute().map(|completed| completed.value);
    };
    let query_options = polylogue_store::query::execute::options_snapshot(&options, false, None)?;
    let accepted = operation
        .invocation()
        .accepted_request()
        .map(serde_json::to_value)
        .transpose()
        .map_err(Failure::internal)?;
    let binding = prepared.execution_binding(
        query_options,
        polylogue_model::query_objects::ExecutionPresentation::Query,
        accepted,
    )?;
    crate::daemon::query::history::RecordedQuery::from_binding(
        call.daemon,
        &ask,
        prepared.query_object()?,
        binding,
        reader.read_position()?,
    )
    .record(execute)
}
