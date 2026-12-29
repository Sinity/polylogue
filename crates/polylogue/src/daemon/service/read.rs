//! The daemon's services to the reading library: ranking, what a reply is
//! missing, and the
//! ready calls of continuations and attachments.
use super::Daemon;
use command_surface::{Deadline, RunnableRequest};
use polylogue_model::read::*;
use polylogue_reading::{
    AttachmentPlace, CompileInput, Error, ReadRequest, ReadServices, operation::Context,
};
use polylogue_store::{Reader, WriterSender};
use std::sync::Arc;

impl ReadServices for Daemon {
    fn replay_transcript<'a>(
        &self,
        source: &'a Reader<'_>,
        captures: polylogue_store::read::TranscriptCaptures,
    ) -> Result<(Reader<'a>, Vec<String>), Error> {
        use polylogue_engine::EngineError;
        polylogue_engine::replay_transcript(source, captures).map_err(|error| match error {
            EngineError::Store(error) => Error::Store(error),
            EngineError::Stopped => Error::Store(polylogue_store::StoreError::Stopped),
            EngineError::Chain(failure) => Error::NotYetAvailable(failure.to_string()),
            other => Error::Io(other.to_string()),
        })
    }

    fn assess_method(
        &self,
        reader: &Reader<'_>,
        operation: &Arc<Context>,
        method: &polylogue_model::annotation::values::Method,
    ) -> Result<MethodAssessment, Error> {
        use crate::daemon::query::{self, QueryRequest};
        let request = QueryRequest::new("", Arc::clone(operation));
        let opts = query::execution_options(reader, &request, 0)
            .map_err(|failure| query::annotations::store_error(&failure, "method conditions"))?;
        Ok(reader.assess_method(method, "here", &opts)?)
    }
    fn check_claim(
        &self,
        reader: &Reader<'_>,
        operation: &Arc<Context>,
        check: &polylogue_model::annotation::values::Check,
    ) -> ClaimCheck {
        evaluate(reader, operation, check).unwrap_or_else(|reason| ClaimCheck::Unknown { reason })
    }
    fn requests(&self) -> &polylogue_model::user::RequestMetadata {
        &self.config.requests
    }
    fn missing(
        &self,
        reader: &Reader<'_>,
    ) -> polylogue_store::Result<Vec<polylogue_model::missing::Missing>> {
        Daemon::missing(self, reader)
    }
    fn compiled<T>(
        &self,
        reader: &Reader<'_>,
        operation: &Arc<Context>,
        target: &str,
        run: impl FnOnce(CompileInput<'_>) -> Result<T, Error>,
    ) -> Result<T, Error> {
        crate::daemon::query::with_ranking(
            reader,
            &self.warm,
            &self.config,
            operation.invocation().allows_model_calls(),
            |ranking_identity, near| {
                let ask = crate::daemon::query::QueryRequest::new(target, Arc::clone(operation))
                    .ranked(ranking_identity.clone(), near);
                let options = crate::daemon::query::execution_options(
                    reader,
                    &ask,
                    polylogue_reading::seed(target),
                )
                .map_err(|failure| Error::Operation(failure.error))?;
                run(CompileInput {
                    options,
                    ranking_identity,
                    near,
                })
            },
        )
    }
    fn continuation(
        &self,
        request: &ReadRequest,
        cursor: Option<String>,
        operation: &Context,
        deadline: Deadline,
    ) -> Result<ReadyCall, Error> {
        crate::daemon::verbs::read::ready_read(request, cursor, operation, deadline)
    }
    fn attachment_call(
        &self,
        reader: &Reader<'_>,
        at: &AttachmentPlace,
    ) -> Result<ReadyCall, Error> {
        use crate::protocol::line::{Rows, Step};
        let reference = polylogue_model::Reference::Attachment {
            message: at.message.clone(),
            block: at.block as u64,
            attachment: at.attachment as u64,
        };
        let arguments = serde_json::to_value(Rows {
            selection: Some(reference.to_string()),
            steps: vec![Step::Read(Box::new(crate::protocol::steps::ReadStep {
                input: at.input.clone(),
                cursor: Some(super::super::attachment::first_cursor(reader, at)?),
                ..Default::default()
            }))],
            ..Rows::default()
        })
        .map_err(|error| Error::Internal(error.to_string()))?;
        let identity = canonical_json::canonical_hash("polylogue-attachment-call", &arguments)
            .map_err(|error| Error::Internal(error.to_string()))?;
        self.ready_call(&RunnableRequest {
            operation: "rows".into(),
            arguments,
            request_id: format!("read-attachment-{}", identity.to_hex()),
            deadline: Deadline::Default,
            budget_tokens: Default::default(),
            cursor: None,
            fresh: false,
            format: Default::default(),
        })
        .map_err(Error::Operation)
    }
    fn writer(&self) -> Option<WriterSender> {
        Some(Daemon::writer(self))
    }
}

/// Evaluate with the viewer's grants, on the same snapshot as the claim.
/// This is an internal listing, with no run, seen mark or model call.
fn evaluate(
    reader: &Reader<'_>,
    operation: &Arc<Context>,
    check: &polylogue_model::annotation::values::Check,
) -> Result<ClaimCheck, String> {
    use crate::daemon::query::{self, QueryRequest};
    use polylogue_model::annotation::values::Expectation;
    let mut ask = QueryRequest::new(&check.query, Arc::clone(operation));
    ask.page_size = Some(8);
    let expectation = check.expectation()?;
    let answer = if matches!(expectation, Expectation::Count(_)) {
        query::run(reader, ask)
    } else {
        query::page(reader, ask)
    }
    .map_err(|failure| failure.error.message)?;
    if answer.value.is_incomplete() {
        return Err("query incomplete".into());
    }
    let rows = answer
        .value
        .into_rows()
        .map_err(|failure| format!("check did not return rows: {}", failure.message))?;
    if rows.unknown.values().any(|n| *n != Some(0)) {
        return Err("unknown values in query".into());
    }
    ClaimCheck::assess(
        expectation,
        rows.rows,
        rows.next.is_some(),
        rows.count.filter(|_| rows.count_exact != Some(false)),
        rows.shape == polylogue_query::Shape::Summary,
    )
}
