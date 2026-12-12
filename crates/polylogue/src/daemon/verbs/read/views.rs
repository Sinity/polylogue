//! Alternate readings of a displayed page. The viewing selection stays
//! intact even when the passage belongs to a different physical session.
use crate::protocol::line::{Rows, Step};
use command_surface::{Failure, FailureKind, RunnableRequest};
use polylogue_model::read::{ReadPage, ReadyCall, View};

/// Materialize alternatives only for a client displaying the switcher. A
/// large accepted selection need not travel with every page for every view.
pub(crate) fn calls(
    daemon: &crate::daemon::service::Daemon,
    page: &ReadPage,
    accepted: &RunnableRequest,
    rows: &Rows,
) -> Result<Vec<(View, ReadyCall)>, Failure> {
    let header = &page.document.header;
    let mut calls = Vec::new();
    for view in views_for(header) {
        if view == header.view {
            calls.push((view, daemon.ready_call(accepted)?));
            continue;
        }
        let mut alternate = rows.clone();
        let [Step::Read(read)] = alternate.steps.as_mut_slice() else {
            return Err(Failure::new(
                FailureKind::Internal,
                "a read page needs a read step",
            ));
        };
        let options = &mut read.options;
        if options.set_view(view).is_err() {
            continue;
        }
        if matches!(view, View::Overview | View::Tree | View::Live | View::Trace) {
            options.from = None;
            options.until = None;
            options.first = None;
            options.last = None;
            options.around = None;
        } else if let Some(place) = &page.document.footer.place {
            options.from = Some(polylogue_model::message_reference(&place.to_string()));
        }
        // Context ends at the selected message, even from a neighborhood
        // that showed later messages.
        if view == View::Context {
            options.around = None;
        }
        read.cursor = None;
        let arguments = serde_json::to_value(alternate)
            .map_err(|error| Failure::new(FailureKind::Internal, error.to_string()))?;
        calls.push((
            view,
            daemon.ready_call(&RunnableRequest {
                arguments,
                cursor: None,
                request_id: polylogue_store::user_writes::new_request_id(),
                ..accepted.clone()
            })?,
        ));
    }
    Ok(calls)
}

/// The views the page's target can be read in, as docs/reading.md gives
/// what each view reads, with the page's own view always among them: the
/// switcher offers no view the target would refuse.
fn views_for(header: &polylogue_model::read::ReadHeader) -> Vec<View> {
    use polylogue_model::Reference;
    use polylogue_model::read::HeaderKind;
    let fitting: &[View] = match (Reference::parse(&header.target), &header.kind) {
        (Ok(Reference::Session(_)), _) => &[
            View::Transcript,
            View::Dialogue,
            View::Overview,
            View::Context,
            View::Tree,
            View::Changes,
            View::Live,
            View::Raw,
        ],
        (Ok(Reference::Message(_)), _) => &[
            View::Transcript,
            View::Dialogue,
            View::Context,
            View::Raw,
            View::Trace,
        ],
        (Ok(Reference::Block { .. } | Reference::ToolCall(..)), _) => {
            &[View::Transcript, View::Trace]
        }
        (Ok(Reference::Document(_)), _) | (_, HeaderKind::Document { .. }) => {
            &[View::Transcript, View::Raw]
        }
        (_, HeaderKind::Query { .. } | HeaderKind::SavedQuery(_)) => {
            &[View::Transcript, View::Dialogue]
        }
        _ => &[View::Transcript],
    };
    View::ALL
        .into_iter()
        .filter(|view| fitting.contains(view) || *view == header.view)
        .collect()
}
