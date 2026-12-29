//! A shell call's normalized command (a row value the writer writes with the
//! call). The call's action comes from its origin's parser.

use super::{Kind, Summary};
use crate::Result;
use rusqlite::{Connection, params};

pub(super) const COMMAND_NORM: Summary = Summary {
    name: "command_norm",
    version: super::Version::Rules(2),
    kind: Kind::Row(|conn, pk, out| {
        out.command_norm = normalize(conn, pk)?;
        Ok(())
    }),
};

/// A session's shell calls. The unary `+` keeps the planner off
/// `tool_call_action`: one action can hold most of the archive's calls, and
/// a lookup by it would visit them all for every session.
pub(super) const SHELL_CALLS: &str =
    "SELECT pk, command, command_norm FROM tool_call WHERE session_pk = ?1 AND +action = 'shell'";

/// Shell calls whose stored normalized command changes under the rule.
fn normalize(conn: &Connection, session_pk: i64) -> Result<Vec<(i64, Option<String>)>> {
    let mut statement = conn.prepare_cached(SHELL_CALLS)?;
    let calls = statement.query_map([session_pk], |row| {
        <(i64, Option<String>, Option<String>)>::try_from(row)
    })?;
    let mut changed = Vec::new();
    for call in calls {
        let (pk, command, before) = call?;
        let norm = command
            .as_deref()
            .and_then(polylogue_model::command::normalize);
        if before != norm {
            changed.push((pk, norm));
        }
    }
    Ok(changed)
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
