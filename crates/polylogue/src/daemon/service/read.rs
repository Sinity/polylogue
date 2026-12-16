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
    if matches!(answer.outcome, query::Outcome::Incomplete) {
        return Err("query incomplete".into());
    }
    let rows = answer
        .value
        .into_rows()
        .map_err(|_| "check did not return rows")?;
    if !rows.incomplete.is_empty() {
        return Err("incomplete index".into());
    }
    if rows.unknown.values().any(|n| *n > 0) {
        return Err("unknown values in query".into());
    }
    let holds = match expectation {
        Expectation::Rows(want) => rows.rows.is_empty() != want,
        Expectation::Count(test) => {
            let count = rows
                .count
                .filter(|_| rows.count_exact != Some(false))
                .ok_or("exact count unavailable")?;
            test.holds(&count.into())
        }
        Expectation::Aggregate(test) => {
            if rows.shape != polylogue_query::Shape::Summary
                || rows.rows.len() != 1
                || rows.rows[0].len() != 1
            {
                return Err("expected one aggregate value".into());
            }
            test.holds(
                rows.rows[0]
                    .values()
                    .next()
                    .and_then(|v| v.as_number())
                    .ok_or("aggregate is not numeric")?,
            )
        }
    };
    Ok(if holds {
        ClaimCheck::Holds
    } else {
        ClaimCheck::Fails {
            rows: rows.rows,
            more: rows.next.is_some(),
        }
    })
}
