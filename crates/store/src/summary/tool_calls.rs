//! A shell call's normalized command (a row value the writer writes with the
//! call). The call's action comes from its origin's parser.

use super::{RowValue, Version};
use crate::Result;
use rusqlite::{Connection, params};

pub(super) const COMMAND_NORM: RowValue = RowValue {
    name: "command_norm",
    version: Version::Rules(2),
    compute: |conn, pk, _, out| {
        out.command_norm = normalize(conn, pk)?;
        Ok(())
    },
};

/// A session's shell calls. The unary `+` keeps the planner off
/// `tool_call_action`: one action can hold most of the archive's calls, and
/// a lookup by it would visit them all for every session.
pub(super) const SHELL_CALLS: &str =
    "SELECT pk, command FROM tool_call WHERE session_pk = ?1 AND +action = 'shell'";

/// Every shell call of the session, with its normalized command.
fn normalize(conn: &Connection, session_pk: i64) -> Result<Vec<(i64, Option<String>)>> {
    let calls: Vec<(i64, Option<String>)> = conn
        .prepare_cached(SHELL_CALLS)?
        .query_map([session_pk], |r| <(_, _)>::try_from(r))?
        .collect::<rusqlite::Result<_>>()?;
    Ok(calls
        .into_iter()
        .map(|(pk, command)| {
            let norm = command
                .as_deref()
                .and_then(polylogue_model::command::normalize);
            (pk, norm)
        })
        .collect())
}

pub(super) fn apply_command_norm(tx: &Connection, calls: &[(i64, Option<String>)]) -> Result<()> {
    let mut set = tx.prepare_cached(
        "UPDATE tool_call SET command_norm = ?2 WHERE pk = ?1 AND command_norm IS NOT ?2",
    )?;
    for (pk, norm) in calls {
        set.execute(params![pk, norm])?;
    }
    Ok(())
}
