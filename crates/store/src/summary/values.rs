//! Completion names count every statement. Message groups count only
//! the session's own rows, preserving missing and empty model names.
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

/// A time filter excludes undated messages. For the rest, keep the
/// outer bounds of all possible times. Only exact extrema can also
/// establish which days contained activity.
#[derive(Default, Clone, Serialize, Deserialize)]
pub(crate) struct State {
    values: Value,
    range: Option<(i64, i64)>,
    uncertain: bool,
}

impl State {
    pub(super) fn add(&mut self, m: &MessageRow) -> Result<()> {
        if m.own {
            let key = serde_json::to_string(&(&m.role, &m.model))?;
            *self
                .values
                .counts
                .entry(if m.at.is_some() { "own" } else { "own_undated" }.into())
                .or_default()
                .entry(key)
                .or_default() += 1;
            if let Some(at) = m.at {
                let last = m.at_until.map_or(at, |until| until - 1);
                let (lo, hi) = self.range.get_or_insert((at, last));
                *lo = (*lo).min(at);
                *hi = (*hi).max(last);
            }
            self.uncertain |= m.at.is_none()
                || m.at_precision.as_deref() != Some("instant")
                || m.at_until.is_some();
        }
        let model = m.model.as_deref().filter(|m| !m.is_empty());
        // A call whose tool the source does not name counts under no name.
        let tools = m.calls.iter().filter_map(|call| call.tool.as_deref());
        for (field, value) in model
            .map(|model| ("model", model))
            .into_iter()
            .chain(tools.map(|tool| ("tool", tool)))
        {
            *self
                .values
                .counts
                .entry(field.into())
                .or_default()
                .entry(value.into())
                .or_default() += 1;
        }
        Ok(())
    }

    pub(super) fn finish(mut self) -> Result<Value> {
        if let Some(range) = self.range {
            self.values.counts.insert(
                if self.uncertain {
                    "own_window"
                } else {
                    "own_span"
                }
                .into(),
                BTreeMap::from([(serde_json::to_string(&range)?, 1)]),
            );
        }
        Ok(self.values)
    }
}

/// Version 3 emitted own_span only when every own message was an
/// instant. For those sessions every prefix has identical state under
/// version 4, including the serialized range and role/model keys. Never
/// transfer that proof across an edit or another rule or codec change.
pub(super) fn retain_exact(tx: &Connection, current: &super::Versions) -> Result<()> {
    use super::ordered;
    if Values::VERSION != 4 || current.get(ordered::NAME) != Some(&ordered::version()) {
        return Ok(());
    }
    let previous: Vec<_> = ordered::DECLARED
        .iter()
        .map(|&(name, v)| (name, if name == Values::NAME { 3 } else { v }))
        .collect();
    tx.execute(
        "UPDATE summary_state AS d SET version=?1
         WHERE d.name='ordered' AND d.version=?2
           AND NOT EXISTS(SELECT 1 FROM summary_pending p WHERE p.session_pk=d.session_pk)
           AND EXISTS(SELECT 1 FROM session_field_count v
                      WHERE v.session_pk=d.session_pk AND v.field='own_span')",
        params![
            current[ordered::NAME],
            ordered::version_of(&previous, ordered::CODEC_VERSION)
        ],
    )?;
    Ok(())
}

impl OrderedSummary for Values {
    type State = State;
    const NAME: &'static str = "values";
    const VERSION: i64 = 4;

    fn step(
        state: &mut State,
        row: &SessionRow,
        _: &Context<'_>,
        _: &mut Output,
    ) -> Result<ResumeCheck> {
        if let SessionRow::Message(m) = row {
            state.add(m)?;
        }
        Ok(ResumeCheck::Continue)
    }

    fn end(state: &State, _: &Context<'_>, out: &mut Output) -> Result<()> {
        out.values = Some(state.clone().finish()?);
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
