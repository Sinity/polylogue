//! The model and tool names each session contributes to completion, folded
//! over its messages and calls.
use super::Output;
use super::ordered::{Context, MessageRow, OrderedSummary, ResumeCheck, SessionRow};
use crate::Result;
use rusqlite::{Connection, params};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub(crate) struct Values;

/// The session's completion values with their counts.
#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct Value {
    /// By field (`model` or `tool`), then value.
    pub(super) counts: BTreeMap<String, BTreeMap<String, i64>>,
}

impl Value {
    pub(super) fn add(&mut self, m: &MessageRow) {
        let model = m.model.as_deref().filter(|m| !m.is_empty());
        // A call whose tool the source does not name counts under no name.
        let tools = m.calls.iter().filter_map(|call| call.tool.as_deref());
        for (field, value) in model
            .map(|model| ("model", model))
            .into_iter()
            .chain(tools.map(|tool| ("tool", tool)))
        {
            *self
                .counts
                .entry(field.into())
                .or_default()
                .entry(value.into())
                .or_default() += 1;
        }
    }
}

impl OrderedSummary for Values {
    type State = Value;
    const NAME: &'static str = "values";
    const VERSION: i64 = 2;

    fn step(
        state: &mut Value,
        row: &SessionRow,
        _: &Context<'_>,
        _: &mut Output,
    ) -> Result<ResumeCheck> {
        if let SessionRow::Message(m) = row {
            state.add(m);
        }
        Ok(ResumeCheck::Continue)
    }

    fn end(state: &Value, _: &Context<'_>, out: &mut Output) -> Result<()> {
        out.values = Some(state.clone());
        Ok(())
    }
}

/// Writes changed counts and removes values the session no longer has.
pub(super) fn apply(conn: &Connection, session_pk: i64, value: &Value) -> Result<()> {
    let stored: Vec<(String, String, i64)> = conn
        .prepare_cached(
            "SELECT field, value, count FROM session_field_count WHERE session_pk = ?1",
        )?
        .query_map([session_pk], |row| <(_, _, _)>::try_from(row))?
        .collect::<rusqlite::Result<_>>()?;
    let mut set = conn.prepare_cached(
        "INSERT INTO session_field_count(session_pk, field, value, count) VALUES (?1, ?2, ?3, ?4)
         ON CONFLICT(session_pk, field, value) DO UPDATE SET count = excluded.count",
    )?;
    let mut remove = conn.prepare_cached(
        "DELETE FROM session_field_count WHERE session_pk=?1 AND field=?2 AND value=?3",
    )?;
    let mut wanted = value.counts.clone();
    for (field, name, n) in stored {
        match wanted.get_mut(&field).and_then(|names| names.remove(&name)) {
            Some(now) if now != n => set.execute(params![session_pk, field, name, now])?,
            Some(_) => continue,
            None => remove.execute(params![session_pk, field, name])?,
        };
    }
    for (field, names) in wanted {
        for (name, n) in names {
            set.execute(params![session_pk, field, name, n])?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
