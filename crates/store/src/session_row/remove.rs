//! Remove a session's derived rows.
use crate::Result;
use rusqlite::{Transaction, params};

/// Removes a session's rows within the index transaction that composed it
/// away.
pub(crate) fn remove(i: &Transaction<'_>, pk: i64, id: &str, counter: i64) -> Result<()> {
    // The completion/change feed shares this replacement transaction's index
    // counter. It is derived index metadata, separate from source commits.
    i.execute(
        "INSERT INTO removed_session(session_id,commit_number) VALUES (?1,?2)
         ON CONFLICT(session_id) DO UPDATE SET commit_number=excluded.commit_number",
        params![id, counter],
    )?;
    // Every table that names the session, its messages or its tool calls,
    // whichever component added it.
    let tables = crate::schema::index_columns(i)?;
    for (table, cols) in &tables {
        if table == "session" || table == "message" || table == "tool_call" {
            continue;
        }
        if cols.contains("tool_call_pk") {
            i.execute(
                &format!(
                    "DELETE FROM {table} WHERE tool_call_pk IN
                     (SELECT pk FROM tool_call WHERE session_pk = ?1)"
                ),
                [pk],
            )?;
        }
        if cols.contains("message_pk") && !cols.contains("session_pk") {
            i.execute(
                &format!(
                    "DELETE FROM {table} WHERE message_pk IN
                     (SELECT pk FROM message WHERE session_pk = ?1)"
                ),
                [pk],
            )?;
        }
    }
    i.execute("DELETE FROM tool_call WHERE session_pk = ?1", [pk])?;
    for (table, cols) in &tables {
        if table == "session" || table == "message" {
            continue;
        }
        if cols.contains("session_pk") {
            i.execute(&format!("DELETE FROM {table} WHERE session_pk = ?1"), [pk])?;
        }
    }
    // Links stay: a link is shown while a reading states it, whether or
    // not the sessions it names are in the index, and leaves with its
    // statements when links are composed.
    i.execute("DELETE FROM message WHERE session_pk = ?1", [pk])?;
    i.execute("DELETE FROM session WHERE pk = ?1", [pk])?;
    Ok(())
}

#[cfg(test)]
mod tests;
