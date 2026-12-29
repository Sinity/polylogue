//! A listing can promote likely inputs once, before opening its snapshot.
//! Never change the population of a continuation or run a second search.
use super::{Call, Failure, ReadLimit, Rows};
use crate::daemon::query::{QueryRequest, execution_options};
use crate::protocol::line::Step;
use std::time::{Duration, Instant};

pub(super) fn pending(rows: &Rows, call: &Call<'_>, text: &str) -> Result<Vec<String>, Failure> {
    if !call.daemon.status_snapshot.catching_up()
        || call.cursor.is_some()
        || rows.picked.is_some()
        || rows.dry_run
        || rows.explain
        || !(rows.steps.is_empty()
            || matches!(rows.steps.as_slice(), [Step::Brief(brief)] if brief.cursor.is_none()))
    {
        return Ok(Vec::new());
    }
    let schedule = || {
        let reader = call.reader()?;
        let request = QueryRequest::new(text, call.context()?);
        let options = execution_options(&reader, &request, 0)?;
        // A saved name, invalid query or unbound condition still receives
        // the normal resolution and diagnostics on the listing path.
        let Ok(plan) = reader.prepare_query_plan(text, &options) else {
            return Ok(Vec::new());
        };
        let Ok(bound) = plan.bound(&options) else {
            return Ok(Vec::new());
        };
        Ok(reader.pending_for_query(&polylogue_engine::parser_contracts(), &bound)?)
    };
    ReadLimit::during_stage("finding requested inputs", || match ReadLimit::current() {
        Some(limit) => Ok(limit
            .until(Instant::now() + Duration::from_millis(25), schedule)?
            .unwrap_or_default()),
        None => schedule(),
    })
}
