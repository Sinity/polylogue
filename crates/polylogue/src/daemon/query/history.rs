//! Archive identity and acknowledged completion for an executed query.
use super::{Failure, Options, Program, QueryRequest};
use crate::daemon::handler::Call;
use polylogue_model::{
    ReadPosition, RunId,
    query_objects::{ExecutionBinding, ExecutionPresentation, QueryObject, QueryRun, RunBinding},
};
use polylogue_reading::execution::{self, InvocationResult};
use query_language::cursor::{AuthenticatedCursor, CursorContext};

pub(in crate::daemon) struct RecordedQuery<'a> {
    daemon: &'a crate::daemon::service::Daemon,
    context: std::sync::Arc<polylogue_reading::operation::Context>,
    object: QueryObject,
    run: QueryRun,
}

pub(in crate::daemon) struct StartedQuery<'a> {
    daemon: &'a crate::daemon::service::Daemon,
    run: QueryRun,
    hash: polylogue_model::BlobHash,
}

impl StartedQuery<'_> {
    pub(super) fn run(&self) -> &QueryRun {
        &self.run
    }

    pub(in crate::daemon) fn finish<T>(
        self,
        result: Result<InvocationResult<T>, Failure>,
    ) -> Result<InvocationResult<T>, Failure> {
        execution::finish(
            &self.daemon.writer(),
            &self.run,
            self.hash,
            || self.daemon.config.requests.now(),
            result.map_err(|failure| polylogue_reading::Error::Operation(failure.error)),
        )
        .map_err(Failure::from)
    }
}

impl<'a> RecordedQuery<'a> {
    pub(super) fn new(
        call: &Call<'a>,
        ask: &QueryRequest<'_>,
        options: &Options,
        plan: &polylogue_query::plan::Plan,
        program: &Program,
        context: &CursorContext,
        read_position: ReadPosition,
    ) -> Result<Self, Failure> {
        let query_options = polylogue_store::query::execute::options_snapshot(
            options,
            ask.why,
            ask.ranking_identity.clone(),
        )?;
        let accepted = ask
            .context
            .invocation()
            .accepted_request()
            .map(serde_json::to_value)
            .transpose()
            .map_err(Failure::internal)?;
        let binding = polylogue_store::selection::bind_execution(
            plan,
            program,
            context,
            query_options,
            ExecutionPresentation::Query,
            accepted,
        )?;
        Ok(Self::from_binding(
            call.daemon,
            ask,
            plan.query_object()?,
            binding,
            read_position,
        ))
    }

    pub(in crate::daemon) fn from_binding(
        daemon: &'a crate::daemon::service::Daemon,
        ask: &QueryRequest<'_>,
        object: QueryObject,
        binding: ExecutionBinding,
        read_position: ReadPosition,
    ) -> Self {
        let run = QueryRun {
            id: polylogue_reading::operation::new_run_id(),
            query_id: Some(object.id),
            at: ask.context.invocation().at,
            read_position,
            machine: ask.context.invocation().machine.clone(),
            authorship: ask.context.invocation().authorship.clone(),
            binding: RunBinding::Original {
                execution: Box::new(binding),
            },
        };
        Self {
            daemon,
            context: ask.context.clone(),
            object,
            run,
        }
    }

    pub(super) fn id(&self) -> &RunId {
        &self.run.id
    }

    pub(in crate::daemon) fn record<T>(
        self,
        execute: impl FnOnce() -> Result<InvocationResult<T>, Failure>,
    ) -> Result<T, Failure> {
        self.start()?
            .finish(execute())
            .map(|completed| completed.value)
    }

    pub(super) fn start(self) -> Result<StartedQuery<'a>, Failure> {
        let writer = &self.daemon.writer();
        let context = self.context;
        let hash = self.run.binding_hash().map_err(Failure::internal)?;
        context.invocation().check_parent_lifetime()?;
        writer.archive().begin_query_run(
            Some(self.object),
            self.run.clone(),
            context.invocation().parent_lifetime(),
        )?;
        Ok(StartedQuery {
            daemon: self.daemon,
            run: self.run,
            hash,
        })
    }
}

/// Resolve a sealed continuation against its original execution, before looking
/// up any current saved name. The caller's current read authority remains checked.
pub(super) struct ResumedQuery {
    pub plan: polylogue_query::plan::Plan,
    pub options: Options,
    pub count: Option<(u64, bool)>,
}

pub(super) fn rerun(
    reader: &polylogue_store::Reader<'_>,
    cursor: &AuthenticatedCursor,
    ask: &QueryRequest<'_>,
    current_options: &Options,
) -> Result<ResumedQuery, Failure> {
    let id = cursor
        .context()
        .versions
        .get("run")
        .ok_or_else(|| Failure::stale_cursor("the cursor has no recorded execution"))?;
    let id = RunId::parse(id).map_err(Failure::internal)?;
    let run = reader
        .query_run(&id)?
        .ok_or_else(|| Failure::stale_cursor("the original query run is unavailable"))?;
    let outcome = reader
        .query_run_outcome(&run.id)?
        .ok_or_else(|| Failure::stale_cursor("the original query run has no recorded outcome"))?;
    let (plan, options) = rerun_inputs(&run, ask, current_options)?;
    Ok(ResumedQuery {
        plan,
        options,
        count: outcome.count.map(|count| (count, outcome.exact)),
    })
}

pub(super) fn rerun_inputs(
    run: &QueryRun,
    ask: &QueryRequest<'_>,
    current_options: &Options,
) -> Result<(polylogue_query::plan::Plan, Options), Failure> {
    let binding = run
        .binding
        .original()
        .filter(|binding| matches!(binding.presentation, ExecutionPresentation::Query))
        .ok_or_else(|| Failure::invalid_query("the cursor belongs to another operation"))?;
    // A continuation replays the run's own session binding (the options
    // below come from its snapshot), so a caller that names no session, as
    // a returned next request does not, continues it; only a caller bound
    // to a different session is refused.
    let bound = binding
        .query_options
        .self_session
        .as_ref()
        .map(ToString::to_string);
    if binding.replay.original_text != ask.text
        || binding.query_options.fields != current_options.fields
        || binding.query_options.why != ask.why
        || current_options
            .self_session
            .as_ref()
            .is_some_and(|session| bound.as_ref() != Some(session))
    {
        return Err(Failure::invalid_query(
            "the cursor belongs to a different question or query options",
        ));
    }
    let clock = binding
        .replay
        .context
        .clock
        .clone()
        .resolve(current_options.clock.day.zone().clone())
        .map_err(Failure::bad_value)?;
    let mut options = polylogue_store::query::execute::options_from_snapshot(
        &binding.query_options,
        clock,
        binding.replay.context.random_seed,
        ask.page_size,
    );
    options.origins.clone_from(&current_options.origins);
    options.conversation_session = current_options.conversation_session;
    Ok((
        polylogue_query::plan::rerun_binding(&binding.replay)?,
        options,
    ))
}
