//! A session's contribution to failure counts grouped by tool.
use super::{Kind, Output, Summary, Version};
use crate::Result;
use rusqlite::{Connection, params};

pub(super) const SUMMARY: Summary = Summary {
    name: "tool_failures",
    version: Version::Rules(1),
    kind: Kind::AfterUnordered(compute),
};

/// Reads only the post-mark call population, in the same snapshot as the
/// other summary inputs. The total count already rules out most sessions.
fn compute(conn: &Connection, pk: i64, out: &mut Output) -> Result<()> {
    let total = if let Some(counts) = &out.counts {
        Some(counts.errors)
    } else {
        conn.query_row("SELECT error_count FROM session WHERE pk=?1", [pk], |row| {
            row.get::<_, Option<i64>>(0)
        })?
    };
    if total == Some(0) {
        out.tool_failures = Some(None);
        return Ok(());
    }
    let population = crate::session_sql::failed_calls("t", "m");
    let counts: Vec<(Option<String>, i64)> = conn
        .prepare_cached(&format!(
            "SELECT t.tool,count(*) FROM tool_call t
             CROSS JOIN block b ON b.pk=t.call_block_pk
             CROSS JOIN message m ON m.pk=b.message_pk
             WHERE t.session_pk=?1 AND {population} GROUP BY t.tool"
        ))?
        .query_map([pk], |row| <(_, _)>::try_from(row))?
        .collect::<rusqlite::Result<_>>()?;
    out.tool_failures = Some(if counts.is_empty() {
        None
    } else {
        Some(serde_json::to_string(&counts)?)
    });
    Ok(())
}

pub(super) fn apply(conn: &Connection, pk: i64, counts: Option<&str>) -> Result<()> {
    conn.prepare_cached(
        "UPDATE session SET tool_error_counts=?2 WHERE pk=?1 AND tool_error_counts IS NOT ?2",
    )?
    .execute(params![pk, counts])?;
    Ok(())
}
