//! Promote pending inputs, rechecking dependencies after each publication.
mod query;

use super::super::{accepting, wait};
use super::{Failure, LineSubject};
use crate::commands::ToolAccess;
use crate::daemon::handler::Call;
use crate::protocol::line::{Rows, Step};
use polylogue_model::{Reference, SessionId};
use polylogue_store::read::limit::ReadLimit;
use std::collections::{BTreeMap, BTreeSet};
use std::time::Duration;

/// The longest a read waits for a session's files, within its deadline.
const LONGEST: Duration = Duration::from_secs(10);
/// How often a waiting read looks whether its caller has left.
const LOOK_EVERY: Duration = Duration::from_millis(100);

/// Has the pending inputs of what a line names parsed before others. A line
/// that only reads waits, holding no reader, for bytes no parser has read:
/// a session that is absent or has new lines. What an earlier parser read
/// is answered at once, and so is a later page, whose rows are chosen. The
/// line itself says what is still missing afterwards.
pub(super) fn prioritize(rows: &Rows, given: &LineSubject, call: &Call<'_>) -> Result<(), Failure> {
    let continued = |step: &Step| match step {
        Step::Read(read) => read.cursor.is_some(),
        Step::Brief(brief) => brief.cursor.is_some(),
        _ => false,
    };
    if call.cursor.is_some() || rows.steps.iter().any(continued) {
        return Ok(());
    }
    let limit = ReadLimit::current();
    let ask = |files| {
        call.daemon.wants.ask(files, |message| {
            // A stopped loop answers nobody; the wait ends by itself.
            polylogue_model::unpoisoned(call.daemon.loop_tx.lock())
                .send(message)
                .ok();
        })
    };
    let answered = |files, until| {
        let want = ask(files);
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
    if let Some(text) = given.query() {
        let files = query::pending(rows, call, text)?;
        if !files.is_empty() {
            answered(
                files,
                wait::until(Duration::from_millis(50), limit.as_ref()),
            )?;
        }
        return Ok(());
    }
    let sessions: BTreeSet<&SessionId> = given
        .named_rows()
        .unwrap_or_default()
        .iter()
        .filter_map(Reference::session)
        .collect();
    let mut asked = BTreeSet::new();
    let until = wait::until(LONGEST, limit.as_ref());
    while !sessions.is_empty() {
        let mut files = BTreeMap::new();
        {
            let reader = call.reader()?;
            for session in &sessions {
                files.extend(polylogue_engine::want::missing(&reader, session)?);
            }
        }
        // A failed input stays due on the ordinary retry schedule.
        files.retain(|file, _| asked.insert(file.clone()));
        let (unread, again): (Vec<_>, Vec<_>) = files.into_iter().partition(|(_, unread)| *unread);
        let names = |files: Vec<(String, bool)>| files.into_iter().map(|(file, _)| file).collect();
        if !again.is_empty() {
            ask(names(again));
        }
        if unread.is_empty() || !answered(names(unread), until)? {
            break;
        }
    }
    Ok(())
}
