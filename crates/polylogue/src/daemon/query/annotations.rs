//! Annotations read through the single query backend for briefings, resume and
//! signal definitions. Every caller sees the same current revisions and visibility.

use super::{QueryRequest, run};
use crate::protocol::ProductCode as _;
use polylogue_model::{Reference, RevisionReference, annotation::Annotation};
use polylogue_store::{Reader, StoreError};

/// Every annotation `annotations where CONDITIONS` selects.
pub fn list(
    reader: &Reader<'_>,
    conditions: &str,
    context: &std::sync::Arc<polylogue_reading::operation::Context>,
) -> Result<Vec<Annotation>, StoreError> {
    let mut notes = Vec::new();
    for id in ids(reader, conditions, context)? {
        if let Some(note) = reader.annotation(&id)? {
            notes.push(note);
        }
    }
    Ok(notes)
}

/// How many annotations `annotations where CONDITIONS` selects.
pub fn count(
    reader: &Reader<'_>,
    conditions: &str,
    context: &std::sync::Arc<polylogue_reading::operation::Context>,
) -> Result<u64, StoreError> {
    let page = page(reader, &text(conditions), context)?;
    page.count.ok_or(StoreError::ReadDeadlineExceeded)
}

/// Exact association with at least one of `targets`.
pub fn about(targets: &[Reference]) -> String {
    let any: Vec<String> = targets
        .iter()
        .map(|t| format!("about:{}", quoted(&t.to_string())))
        .collect();
    format!("({})", any.join(" OR "))
}

/// A value as a quoted query string.
pub use polylogue_query::quoted;

fn text(conditions: &str) -> String {
    if conditions.trim().is_empty() {
        "annotations".into()
    } else {
        format!("annotations where {conditions}")
    }
}

/// The revision of every annotation `annotations where CONDITIONS` selects,
/// read in one pass.
pub(crate) fn ids(
    reader: &Reader<'_>,
    conditions: &str,
    context: &std::sync::Arc<polylogue_reading::operation::Context>,
) -> Result<Vec<RevisionReference>, StoreError> {
    let text = text(conditions);
    let fields = FIELDS.map(str::to_owned);
    let ask = QueryRequest {
        fields: &fields,
        ..QueryRequest::new(&text, std::sync::Arc::clone(context))
    };
    let mut ids = Vec::new();
    (|| -> Result<(), crate::daemon::Failure> {
        let options = super::execution_options(reader, &ask, 0)?;
        let prepared = reader.prepare_query_selection(&text, &options)?;
        reader.visit_query_values(prepared.program(), None, |row| {
            if let (Some(root), Some(id)) = (row["root"].as_str(), row["id"].as_str()) {
                ids.push(RevisionReference::exact(root.to_owned(), id.to_owned()));
            }
            Ok::<_, crate::daemon::Failure>(std::ops::ControlFlow::Continue(()))
        })
    })()
    .map_err(|f| store_error(&f, &text))?;
    Ok(ids)
}

/// The columns an annotation's revision is read from.
const FIELDS: [&str; 2] = ["root", "id"];

/// The first page of `text`, with its exact count.
fn page(
    reader: &Reader<'_>,
    text: &str,
    context: &std::sync::Arc<polylogue_reading::operation::Context>,
) -> Result<crate::protocol::query::Rows, StoreError> {
    let fields = FIELDS.map(str::to_owned);
    run(
        reader,
        QueryRequest {
            fields: &fields,
            ..QueryRequest::new(text, std::sync::Arc::clone(context))
        },
    )
    .and_then(|answer| Ok(answer.value.into_rows()?))
    .map_err(|f| store_error(&f, text))
}

/// A failed annotations query as a store error that keeps what the caller
/// decides on: a deadline or stop request stays retryable, and any other
/// refusal keeps its product code.
pub(crate) fn store_error(f: &crate::daemon::Failure, text: &str) -> StoreError {
    let message = format!("annotations query {text:?}: {}", f.message);
    use polylogue_model::Code;
    match f.product_code() {
        Some(Code::DeadlineExceeded) => StoreError::ReadDeadlineExceeded,
        Some(Code::Cancelled) => StoreError::ReadCancelled,
        Some(code) => StoreError::Selection { code, message },
        None => StoreError::internal(message),
    }
}

#[cfg(test)]
mod tests;
