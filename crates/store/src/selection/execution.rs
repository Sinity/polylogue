//! What a run keeps of the execution it began: a prepared program's inputs.
use super::*;
use polylogue_model::query_objects::{
    ExecutionBinding, ExecutionPresentation, QueryExecutionOptions, RerunBinding,
};

impl PreparedSelection<'_> {
    /// Capture accepted inputs before exposing a continuation. Source facts and
    /// rendered headers stay tied to their original read.
    pub fn execution_binding(
        &self,
        query_options: QueryExecutionOptions,
        presentation: ExecutionPresentation,
        accepted_request: Option<Value>,
    ) -> Result<ExecutionBinding, StoreError> {
        self.scope.check()?;
        if query_options.fields != self.execution_options.fields
            || query_options.self_session != self.execution_options.self_session
            || query_options.embeddings != self.execution_options.embeddings
        {
            return Err(StoreError::selection(
                polylogue_model::Code::InvalidQuery,
                "execution options differ from the prepared selection",
            ));
        }
        if query_options.references.is_some() {
            return Err(StoreError::selection(
                polylogue_model::Code::Conflict,
                "a query execution cannot supply fixed references",
            ));
        }
        let binding = bind_execution(
            &self.plan,
            &self.program,
            &self.context,
            query_options,
            presentation,
            accepted_request,
        )?;
        self.scope.check()?;
        Ok(binding)
    }
}

/// Record the inputs of an already prepared program without compiling it again.
pub fn bind_execution(
    plan: &Plan,
    program: &Program,
    context: &CursorContext,
    query_options: QueryExecutionOptions,
    presentation: ExecutionPresentation,
    accepted_request: Option<Value>,
) -> Result<ExecutionBinding, StoreError> {
    let mut versions = context.versions.clone();
    if let Some(identity) = &query_options.ranking_identity {
        versions.insert(
            "ranking_identity".into(),
            blake3::hash(identity.as_bytes()).to_hex().to_string(),
        );
    }
    let replay = RerunBinding {
        definitions: plan.definitions().to_vec(),
        context: CursorContext {
            query: context.query,
            clock: context.clock.wire(),
            resolved_times: program.resolved_times.clone(),
            random_seed: context.random_seed,
            read_positions: context.read_positions.clone(),
            versions,
        },
        access_fingerprint: None,
        original_text: plan.text().to_owned(),
    };
    Ok(ExecutionBinding {
        replay,
        query_options,
        presentation,
        accepted_request,
    })
}
