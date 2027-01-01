//! What a session's own rows say for `ends_open` and `triage_score`
//! (docs/measures.md, Open and triage facts). Annotations are not read
//! here: they are written apart from the index, so a query joins them when
//! it reads. Nor is the comparison with the repository's other sessions,
//! which one session's change would make stale in many others, nor any
//! cost, which depends on the reader's prices.

use super::{Kind, Summary, ordered::MessageChange};
use crate::Result;
use crate::session_sql::{ROW_FACTS, RUN_ORDER, command_runs};
use rusqlite::{Connection, OptionalExtension as _, params};

/// A strict append cannot close an older call without dirtying its message.
/// Command runs, unlike open calls, include messages off the active path.
#[derive(Default)]
pub(super) struct Append {
    unfinished: bool,
    success: bool,
    failure: bool,
}

impl Append {
    pub(super) fn observe(&mut self, message: &super::ordered::MessageRow) {
        for call in &message.calls {
            self.unfinished |= message.own && call.missing_result_message;
            if call.command_norm.is_some() {
                self.failure |= call.outcome == "error";
                self.success |= call.outcome == "ok";
            }
        }
    }
}

pub(super) const SUMMARY: Summary = Summary {
    name: "triage",
    version: super::Version::Rules(1),
    kind: Kind::AfterOrdered(|conn, pk, out, messages| {
        out.triage = match messages {
            MessageChange::Unchanged => None,
            MessageChange::Appended { triage, .. } if !triage.failure => {
                // A success can end an outstanding run but cannot change
                // the maximum streak. Recount if it could have recovered one.
                let prompt = ROW_FACTS[0].1("?1");
                let published = conn
                    .prepare_cached(&format!(
                    "SELECT {prompt}, unfinished_tool_call, unrecovered_failures, failure_streak
                     FROM session_triage WHERE session_pk=?1"
                ))?
                    .query_row([pk], read)
                    .optional()?;
                match published {
                    Some(Facts([prompt, open, unrecovered, streak]))
                        if !triage.success || unrecovered == 0 =>
                    {
                        let open = open | i64::from(triage.unfinished);
                        Some(Facts([prompt, open, unrecovered, streak]))
                    }
                    _ => Some(facts(conn, pk)?),
                }
            }
            _ => Some(facts(conn, pk)?),
        };
        Ok(())
    }),
};

/// One row of `session_triage`: the values of [`ROW_FACTS`], in its order.
pub(crate) struct Facts(pub(super) [i64; ROW_FACTS.len()]);

fn read(row: &rusqlite::Row<'_>) -> rusqlite::Result<Facts> {
    Ok(Facts([row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?]))
}

pub(super) fn facts(conn: &Connection, session_pk: i64) -> Result<Facts> {
    let [(_, prompt), (_, unfinished), _, _] = ROW_FACTS;
    let runs = command_runs("t.session_pk=?1");
    // All errors of one command between two successes have the same
    // number of successes still to come. A run with none left is precisely
    // one unrecovered command. Compute both figures from one ordered scan.
    let sql = format!(
        "SELECT {}, {}, count(*) FILTER (WHERE later = 0), coalesce(max(streak),0)
         FROM (SELECT command, later, count(*) AS streak
               FROM (SELECT command, outcome, sum(outcome='ok') OVER (
                     PARTITION BY command ORDER BY {RUN_ORDER}
                     ROWS BETWEEN CURRENT ROW AND UNBOUNDED FOLLOWING) AS later
                     FROM ({runs}))
               WHERE outcome='error' GROUP BY command, later)",
        prompt("?1"),
        unfinished("?1")
    );
    Ok(conn.prepare_cached(&sql)?.query_row([session_pk], read)?)
}

pub(super) fn apply(tx: &Connection, session_pk: i64, facts: &Facts) -> Result<()> {
    let columns = ROW_FACTS.map(|(column, _)| column).join(", ");
    let [prompt, call, unrecovered, streak] = facts.0;
    tx.prepare_cached(&format!(
        "INSERT OR REPLACE INTO session_triage(session_pk, {columns}) VALUES (?1, ?2, ?3, ?4, ?5)"
    ))?
    .execute(params![session_pk, prompt, call, unrecovered, streak])?;
    Ok(())
}
