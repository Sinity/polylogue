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
        evaluate(reader, operation, check).unwrap_or(ClaimCheck::Unknown)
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
) -> Option<ClaimCheck> {
    use crate::daemon::query::{self, QueryRequest};
    use query_language::number::Decimal;
    let mut ask = QueryRequest::new(&check.query, Arc::clone(operation));
    ask.page_size = Some(8);
    let parts: Vec<_> = check.expect.split_whitespace().collect();
    let answer = if parts.first() == Some(&"count") {
        query::run(reader, ask)
    } else {
        query::page(reader, ask)
    }
    .ok()?;
    if matches!(answer.outcome, query::Outcome::Incomplete) {
        return None;
    }
    let rows = answer.value.into_rows().ok()?;
    if !rows.incomplete.is_empty() || rows.unknown.values().any(|n| *n > 0) {
        return None;
    }
    let holds = match parts.as_slice() {
        ["rows"] => !rows.rows.is_empty(),
        ["no_rows"] => rows.rows.is_empty(),
        [kind, op, bound] => {
            let observed = match *kind {
                "count" if rows.count_exact != Some(false) => rows.count?.to_string(),
                "agg"
                    if rows.shape == polylogue_query::Shape::Summary
                        && rows.rows.len() == 1
                        && rows.rows[0].len() == 1 =>
                {
                    rows.rows[0].values().next()?.as_number()?.to_string()
                }
                _ => return None,
            };
            let order = Decimal::parse(&observed)?.cmp(&Decimal::parse(bound)?);
            match *op {
                "=" | "==" => order.is_eq(),
                "!=" => !order.is_eq(),
                "<" => order.is_lt(),
                "<=" => !order.is_gt(),
                ">" => order.is_gt(),
                ">=" => !order.is_lt(),
                _ => return None,
            }
        }
        _ => return None,
    };
    Some(if holds {
        ClaimCheck::Holds
    } else {
        ClaimCheck::Fails {
            rows: rows.rows,
            more: rows.next.is_some(),
        }
    })
}
