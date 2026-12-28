//! Sessions a line names that the index does not hold, while stored files
//! are still to be parsed: the line waits for the files that name them.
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
    let named = match given(rows) {
        Ok(LineSubject::Reference(reference)) => vec![reference],
        Ok(LineSubject::References(references)) => references,
        // The line itself refuses what cannot be read.
        Ok(LineSubject::None | LineSubject::Query(_)) | Err(_) => return Ok(()),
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
    let mut wants = Vec::new();
    {
        let reader = call.reader()?;
        for session in &sessions {
            let files = polylogue_engine::want::missing(&reader, session)?;
            if !files.is_empty() {
                wants.push(call.daemon.wants.ask(session, files, |message| {
                    let loop_tx = call.daemon.loop_tx.lock();
                    // A stopped loop answers nobody; the wait ends by itself.
                    polylogue_model::unpoisoned(loop_tx).send(message).ok();
                }));
            }
        }
    }
    if wants.is_empty() || rows.access() != ToolAccess::Read || rows.dry_run {
        return Ok(());
    }
    ReadLimit::set_stage("waiting for a stored session to be parsed");
    let limit = ReadLimit::current();
    let until = wait::until(LONGEST, limit.as_ref());
    call.waiting(|| {
        for want in &wants {
            let answered = want.wait(until, LOOK_EVERY, || {
                accepting(call.daemon)?;
                limit.as_ref().map_or(Ok(()), ReadLimit::check)?;
                Ok::<_, Failure>(())
            })?;
            if !answered {
                break;
            }
        }
        Ok(())
    })
}
