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
        if out.triage.is_some() {
            return Ok(());
        }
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

/// A pairing often dirties the last few messages. Retain the longest
/// streak and only those command failures still open before that tail.
/// Like other end states, this is local to one published session version.
#[derive(Clone, Default)]
pub(super) struct Prefix {
    through: Vec<u8>,
    unfinished: bool,
    longest: i64,
    open: std::collections::BTreeMap<String, i64>,
}

impl Prefix {
    pub(super) fn size(&self) -> usize {
        self.through.capacity() + self.open.keys().map(|s| s.capacity() + 96).sum::<usize>()
    }

    pub(super) fn precedes(&self, dirty: &[u8]) -> bool {
        self.through.as_slice() < dirty
    }

    fn extend(&mut self, conn: &Connection, pk: i64, tail: bool) -> Result<bool> {
        // A short tail is contiguous in message order. For the cold
        // prefix, start at calls to skip messages with no tools at all.
        let (cmp, source) = if tail {
            (
                ">",
                "message m INDEXED BY message_session
                CROSS JOIN block b ON b.message_pk=m.pk
                CROSS JOIN tool_call t ON t.call_block_pk=b.pk",
            )
        } else {
            (
                "<=",
                "tool_call t
                CROSS JOIN block b ON b.pk=t.call_block_pk
                CROSS JOIN message m ON m.pk=b.message_pk",
            )
        };
        let sql = format!(
            "SELECT {}, CASE WHEN {} THEN t.command_norm END, t.outcome='ok'
            FROM {source}
            WHERE m.session_pk=?1 AND m.session_order {cmp} ?2 AND t.session_pk=?1
            ORDER BY m.session_order,m.id,b.position",
            crate::session_sql::unfinished_call_on_path("?1"),
            crate::session_sql::decided_command()
        );
        let mut statement = conn.prepare_cached(&sql)?;
        let mut rows = statement.query(params![pk, self.through])?;
        while let Some(row) = rows.next()? {
            self.unfinished |= row.get::<_, bool>(0)?;
            let Some(command) = row.get::<_, Option<String>>(1)? else {
                continue;
            };
            if row.get::<_, bool>(2)? {
                self.open.remove(&command);
            } else {
                if command.len() > 4096 || self.open.len() >= 1024 {
                    return Ok(false);
                }
                let streak = self.open.entry(command).or_default();
                *streak += 1;
                self.longest = self.longest.max(*streak);
            }
        }
        Ok(true)
    }
}

/// A strict cut excludes every message tied at the dirty order. The
/// ordinary query still owns short sessions and unrestricted replays.
pub(super) fn recent(
    conn: &Connection,
    pk: i64,
    dirty: &[u8],
    prior: Option<Prefix>,
) -> Result<Option<(Prefix, Facts)>> {
    let boundary = |offset: i64| {
        conn.prepare_cached(
        "SELECT session_order FROM message WHERE session_pk=?1 ORDER BY session_order DESC LIMIT 1 OFFSET ?2"
    )?.query_row(params![pk,offset], |r| r.get::<_,Vec<u8>>(0)).optional()
    };
    let prefix = match prior {
        Some(p) if p.precedes(dirty) && boundary(512)?.is_none_or(|old| old <= p.through) => p,
        _ => {
            let Some(through) = boundary(64)? else {
                return Ok(None);
            };
            let mut p = Prefix {
                through,
                ..Default::default()
            };
            if !p.precedes(dirty) || !p.extend(conn, pk, false)? {
                return Ok(None);
            }
            p
        }
    };
    let mut current = prefix.clone();
    if !current.extend(conn, pk, true)? {
        return Ok(None);
    }
    let prompt = ROW_FACTS[0].1("?1");
    let unanswered = conn
        .prepare_cached(&format!("SELECT {prompt}"))?
        .query_row([pk], |r| r.get(0))?;
    Ok(Some((
        prefix,
        Facts([
            unanswered,
            i64::from(current.unfinished),
            current.open.len() as i64,
            current.longest,
        ]),
    )))
}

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
