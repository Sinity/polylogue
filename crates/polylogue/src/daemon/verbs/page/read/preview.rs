//! A slot projects the normal query reply. Opening it is a separate listing.
use super::{
    Context, Failure, ReadLimit, Reader, Reference, SlotContent, ValueState, ends_the_read,
};
use crate::daemon::query::{self, QueryRequest};
use polylogue_model::BlobHash;
use polylogue_model::read::{ReadyCall, SlotQueryEvaluation, SlotRow, SlotTable};
use std::sync::Arc;

const ROWS: u64 = 8;
const ROW_BYTES: usize = 4800;
const QUERY_STEPS: u64 = 150_000;

pub(super) fn live(
    reader: &Reader<'_>,
    context: &Arc<Context>,
    limit: &ReadLimit,
    query: &str,
) -> Result<SlotContent, Failure> {
    let here = if context.invocation().working_directory().is_none() {
        ValueState::Unavailable {
            reason: "the viewer supplied no working directory".into(),
        }
    } else {
        ValueState::Unknown { reason: None }
    };
    slot(
        reader,
        context,
        limit,
        query,
        SlotQueryEvaluation::Live {
            here,
            query_id: None,
        },
    )
}

pub(super) fn saved(
    reader: &Reader<'_>,
    context: &Arc<Context>,
    limit: &ReadLimit,
    result: &Reference,
) -> Result<SlotContent, Failure> {
    slot(
        reader,
        context,
        limit,
        &result.selection_text(),
        SlotQueryEvaluation::Saved {
            result: result.clone(),
        },
    )
}

fn slot(
    reader: &Reader<'_>,
    context: &Arc<Context>,
    limit: &ReadLimit,
    text: &str,
    mut evaluation: SlotQueryEvaluation,
) -> Result<SlotContent, Failure> {
    let mut ask = QueryRequest::new(text, Arc::clone(context));
    ask.page_size = Some(ROWS);
    // A fragmented slot recomputes with the Page cursor's original clock
    // and ordering seed, so even a shuffled question has stable fragments.
    let seed = BlobHash::of(format!("{}:{text}", context.clock.now).as_bytes());
    let seed = u64::from_le_bytes(seed.0[..8].try_into().expect("eight bytes"));
    let table = match limit.with_step_budget(QUERY_STEPS, || query::preview(reader, ask, seed)) {
        Ok(Some(preview)) => {
            if let SlotQueryEvaluation::Live { here, query_id } = &mut evaluation {
                *query_id = Some(preview.query_id);
                if let Some(scope) = preview.here {
                    *here = ValueState::known(scope);
                }
            }
            match preview.answer.value {
                crate::protocol::query::Answer::Rows(rows) => project(*rows)?,
                _ => ValueState::Unavailable {
                    reason: "a Page preview shows rows; open the listing for this measure".into(),
                },
            }
        }
        Ok(None) => ValueState::Unavailable {
            reason: "the preview exceeded its work allowance".into(),
        },
        Err(failure) if ends_the_read(&failure) => return Err(failure),
        Err(failure) => ValueState::Error {
            reason: failure.error.message,
        },
    };
    // A new listing runs the query in the viewer’s context. A saved
    // selection already names the exact result that its slot opened.
    let open = ReadyCall {
        request: command_surface::RunnableRequest::new(
            "rows",
            serde_json::json!({"selection": text}),
            format!("slot-list-{}", BlobHash::of(text.as_bytes())),
        ),
    };
    Ok(SlotContent::Query {
        query: text.to_owned(),
        evaluation,
        table,
        open: Box::new(open),
    })
}

fn project(rows: crate::protocol::query::Rows) -> Result<ValueState<SlotTable>, Failure> {
    let columns: Vec<_> = rows.columns.into_iter().map(|column| column.name).collect();
    let mut references = rows.references.into_iter().flatten();
    let mut retained = Vec::new();
    let mut remaining = ROW_BYTES;
    let mut more = rows.next.is_some();
    for mut record in rows.rows {
        let row = SlotRow {
            reference: references.next(),
            cells: columns
                .iter()
                .map(|column| record.remove(column).unwrap_or_default())
                .collect(),
        };
        let bytes = polylogue_render::json_bytes(&row)
            .map_err(Failure::internal)?
            .len();
        let Some(left) = remaining.checked_sub(bytes) else {
            more = true;
            break;
        };
        remaining = left;
        retained.push(row);
    }
    Ok(ValueState::known(SlotTable {
        unit: rows.unit,
        columns,
        rows: retained,
        more,
        incomplete: rows.incomplete,
        notes: rows.notes,
    }))
}
