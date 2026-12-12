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
    let [Step::Read(original)] = rows.steps.as_slice() else {
        return Err(Failure::new(
            FailureKind::Internal,
            "a read page needs a read step",
        ));
    };
    let mut calls = Vec::new();
    for options in polylogue_reading::views(page, &original.options) {
        let view = options.view;
        if view == page.document.header.view {
            calls.push((view, daemon.ready_call(accepted)?));
            continue;
        }
        let mut read = original.clone();
        read.options = options;
        read.cursor = None;
        let mut request = accepted.clone();
        request.arguments["steps"] = serde_json::to_value([Step::Read(read)])
            .map_err(|error| Failure::new(FailureKind::Internal, error.to_string()))?;
        request.cursor = None;
        request.request_id = polylogue_store::user_writes::new_request_id();
        calls.push((view, daemon.ready_call(&request)?));
    }
    Ok(calls)
}
