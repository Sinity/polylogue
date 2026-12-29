//! Promote pending inputs, rechecking dependencies after each publication.
mod query;

use super::super::{accepting, wait};
use super::{Failure, LineSubject, given};
use crate::commands::ToolAccess;
use crate::daemon::handler::Call;
use crate::protocol::line::Rows;
use polylogue_model::{Reference, SessionId};
use polylogue_store::read::limit::ReadLimit;
use std::time::Duration;

/// The longest a read waits for a session's files, within its deadline.
const LONGEST: Duration = Duration::from_secs(10);
/// How often a waiting read looks whether its caller has left.
const LOOK_EVERY: Duration = Duration::from_millis(100);

/// Has the files of the sessions `rows` names parsed first and, for a line
/// that only reads, waits for them. No reader is held meanwhile. The line
/// itself says what is still absent afterwards.
pub(super) fn await_named(rows: &Rows, call: &Call<'_>) -> Result<(), Failure> {
    let limit = ReadLimit::current();
    let ask = |files, until| {
        let want = call.daemon.wants.ask(files, |message| {
            polylogue_model::unpoisoned(call.daemon.loop_tx.lock())
                .send(message)
                .ok();
        });
        if rows.access() != ToolAccess::Read || rows.dry_run {
            return Ok(false);
        }
        ReadLimit::set_stage("waiting for stored inputs to be parsed");
        call.waiting(|| {
            want.wait(until, LOOK_EVERY, || {
                accepting(call.daemon)?;
                limit.as_ref().map_or(Ok(()), ReadLimit::check)?;
                Ok::<_, Failure>(())
            })
        })
    };
    let named = match given(rows) {
        Ok(LineSubject::Query(text)) => {
            let files = query::pending(rows, call, &text)?;
            if !files.is_empty() {
                ask(
                    files,
                    wait::until(Duration::from_millis(50), limit.as_ref()),
                )?;
            }
            return Ok(());
        }
        Ok(LineSubject::Reference(reference)) => vec![reference],
        Ok(LineSubject::References(references)) => references,
        // The line itself refuses what cannot be read.
        Ok(LineSubject::None) | Err(_) => return Ok(()),
    };
    let mut sessions: Vec<SessionId> = named
        .iter()
        .filter_map(Reference::session)
        .cloned()
        .collect();
    sessions.sort();
    sessions.dedup();
    if sessions.is_empty() {
        return Ok(());
    }
    let mut asked = std::collections::HashSet::new();
    let until = wait::until(LONGEST, limit.as_ref());
    loop {
        let mut files = Vec::new();
        {
            let reader = call.reader()?;
            for session in &sessions {
                files.extend(polylogue_engine::want::missing(&reader, session)?);
            }
        }
        // A failed input stays due on the ordinary retry schedule.
        files.retain(|file| asked.insert(file.clone()));
        if files.is_empty() || !ask(files, until)? {
            return Ok(());
        }
    }
}
