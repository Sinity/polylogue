//! The session count columns, folded over the same shown population the
//! query language reads ([`crate::session_sql::own_messages`]).
//!
//! A script’s result can change which earlier calls count. Use the calls
//! already selected by a full timing replay, or group them here at the end.
use super::ordered::{Context, MessageChange, MessageRow, OrderedSummary, ResumeCheck, SessionRow};
use super::{Kind, Output, Summary};
use crate::Result;
use crate::session_sql::{COUNT_COLUMNS, CountPopulation};
use rusqlite::{Connection, params};
use serde::{Deserialize, Serialize};

pub(crate) struct Counts;

/// The ten count columns of a session.
#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct Value {
    pub messages: i64,
    pub human_prompts: i64,
    pub human_commands: i64,
    pub words: i64,
    pub human_words: i64,
    pub model_words: i64,
    pub thinking_messages: i64,
    pub compactions: i64,
    pub tool_calls: i64,
    pub errors: i64,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Tools {
    total: i64,
    errors: i64,
    groups: Option<String>,
}

#[derive(Default, Serialize, Deserialize)]
pub(crate) struct State {
    value: Value,
}

impl State {
    pub(super) fn has_messages(&self) -> bool {
        self.value.messages != 0
    }
}

impl Value {
    /// Adds a message's own counts; which of its calls count depends on
    /// later rows.
    pub(super) fn add(&mut self, m: &MessageRow) {
        if !m.own {
            return;
        }
        let human = m.written_by == "human";
        self.messages += 1;
        self.human_prompts += i64::from(human && m.prompt_kind.as_deref() == Some("prose"));
        self.human_commands += i64::from(human && m.prompt_kind.as_deref() == Some("command"));
        let human_words = if human { m.words } else { 0 };
        let model_words = if m.written_by == "model" { m.words } else { 0 };
        self.human_words += human_words;
        self.model_words += model_words;
        self.words += human_words + model_words;
        self.thinking_messages += i64::from(m.blocks.iter().any(|b| b.kind == "thinking"));
    }
}

impl OrderedSummary for Counts {
    type State = State;
    const NAME: &'static str = "counts";
    const VERSION: i64 = 4;

    fn step(
        state: &mut State,
        row: &SessionRow,
        _: &Context<'_>,
        _: &mut Output,
    ) -> Result<ResumeCheck> {
        match row {
            SessionRow::Event(e) => {
                state.value.compactions += i64::from(e.kind == "compaction");
            }
            SessionRow::Message(m) => state.value.add(m),
        }
        Ok(ResumeCheck::Continue)
    }

    fn end(state: &State, _: &Context<'_>, out: &mut Output) -> Result<()> {
        out.counts = Some(state.value.clone());
        Ok(())
    }
}

/// A change to the grouped result leaves the message checkpoints valid.
pub(super) const TOOL_COUNTS: Summary = Summary {
    name: "tool_counts",
    version: 1,
    kind: Kind::Messages(|conn, pk, out, messages| {
        // Pairing a result marks the call's message, even when the result
        // came from a background event. A new rule always requests Replay.
        if out.tools.is_none() && !matches!(messages, MessageChange::Unchanged) {
            out.tools = Some(group_calls(conn, pk, messages)?);
        }
        Ok(())
    }),
};

pub(super) fn group_calls(conn: &Connection, pk: i64, messages: &MessageChange) -> Result<Tools> {
    // A published prefix includes the result of every earlier pairing.
    // The dirty key moves back to the call when a new result changes it.
    // Read only blocks of new messages, plus one row per published group.
    let groups: Vec<(Option<String>, String, i64)> =
        if let MessageChange::Appended { after, .. } = messages {
            conn.prepare_cached(&format!(
                "SELECT tool,outcome,sum(n) FROM (
                SELECT g.value ->> 0 AS tool,g.value ->> 1 AS outcome,g.value ->> 2 AS n
                FROM session s CROSS JOIN json_each(s.tool_counts) g WHERE s.pk=?1
                UNION ALL
                SELECT t.tool,t.outcome,1
                FROM message m INDEXED BY message_session
                CROSS JOIN block b ON b.message_pk=m.pk
                CROSS JOIN tool_call t ON t.call_block_pk=b.pk
                WHERE m.session_order>?2 AND t.session_pk=?1 AND {} AND {}
             ) GROUP BY tool,outcome ORDER BY tool,outcome",
                crate::session_sql::own_messages("m", Some("=?1")),
                crate::session_sql::counts_as_action("t")
            ))?
            .query_map(params![pk, after], |row| <(_, _, _)>::try_from(row))?
            .collect::<rusqlite::Result<_>>()?
        } else {
            conn.prepare_cached(&format!(
                "SELECT t.tool,t.outcome,count(*) {}
                 GROUP BY t.tool,t.outcome ORDER BY t.tool,t.outcome",
                CountPopulation::Calls.source("=?1")
            ))?
            .query_map([pk], |row| <(_, _, _)>::try_from(row))?
            .collect::<rusqlite::Result<_>>()?
        };
    tools(&groups)
}

/// Same ordering as SQLite's GROUP BY tool, outcome, including NULL tools.
pub(super) type CallGroups = std::collections::BTreeMap<(Option<String>, String), i64>;

pub(super) fn replayed_calls(calls: CallGroups) -> Result<Tools> {
    let groups: Vec<_> = calls
        .into_iter()
        .map(|((tool, outcome), n)| (tool, outcome, n))
        .collect();
    tools(&groups)
}

fn tools(groups: &[(Option<String>, String, i64)]) -> Result<Tools> {
    Ok(Tools {
        total: groups.iter().map(|g| g.2).sum(),
        errors: groups.iter().filter(|g| g.1 == "error").map(|g| g.2).sum(),
        groups: (!groups.is_empty())
            .then(|| serde_json::to_string(groups))
            .transpose()?,
    })
}

/// The counts computed from all the session's rows in SQL: what a read of a
/// session whose summaries are pending shows.
pub(crate) fn compute(conn: &Connection, pk: i64) -> Result<Value> {
    let mut columns = Vec::with_capacity(COUNT_COLUMNS.len());
    for population in [
        CountPopulation::Messages,
        CountPopulation::Events,
        CountPopulation::Calls,
    ] {
        // Bind outside the indexed predicate. With STAT4, binding directly
        // there makes SQLite recompile a cached statement for each session.
        let mut statement = conn.prepare_cached(&format!(
            "SELECT {} {}",
            population.aggregates(),
            population.source("=(SELECT ?1)")
        ))?;
        let width = statement.column_count();
        statement.query_row([pk], |r| {
            for i in 0..width {
                columns.push(r.get::<_, i64>(i)?);
            }
            Ok(())
        })?;
    }
    let [
        messages,
        human_prompts,
        human_commands,
        words,
        human_words,
        model_words,
        thinking_messages,
        compactions,
        tool_calls,
        errors,
    ] = <[i64; 10]>::try_from(columns).expect("one value per count column");
    Ok(Value {
        messages,
        human_prompts,
        human_commands,
        words,
        human_words,
        model_words,
        thinking_messages,
        compactions,
        tool_calls,
        errors,
    })
}

#[cfg(test)]
pub(crate) fn stored(conn: &Connection, pk: i64) -> Result<Value> {
    Ok(conn.query_row(
        "SELECT message_count,human_prompt_count,human_command_count,word_count,human_word_count,
                model_word_count,thinking_count,compaction_count,tool_call_count,error_count
         FROM session WHERE pk=?1",
        [pk],
        |r| {
            Ok(Value {
                messages: r.get(0)?,
                human_prompts: r.get(1)?,
                human_commands: r.get(2)?,
                words: r.get(3)?,
                human_words: r.get(4)?,
                model_words: r.get(5)?,
                thinking_messages: r.get(6)?,
                compactions: r.get(7)?,
                tool_calls: r.get(8)?,
                errors: r.get(9)?,
            })
        },
    )?)
}

pub(super) fn apply(tx: &Connection, pk: i64, out: &Output) -> Result<()> {
    if let Some(c) = &out.counts {
        tx.prepare_cached(
            "UPDATE session SET message_count=?2,human_prompt_count=?3,human_command_count=?4,
             word_count=?5,human_word_count=?6,model_word_count=?7,thinking_count=?8,
             compaction_count=?9 WHERE pk=?1",
        )?
        .execute(params![
            pk,
            c.messages,
            c.human_prompts,
            c.human_commands,
            c.words,
            c.human_words,
            c.model_words,
            c.thinking_messages,
            c.compactions
        ])?;
    } else if let Some(compactions) = out.compactions {
        tx.prepare_cached(
            "UPDATE session SET compaction_count=?2 WHERE pk=?1 AND compaction_count IS NOT ?2",
        )?
        .execute(params![pk, compactions])?;
    }
    if let Some(tools) = &out.tools {
        tx.prepare_cached(
            "UPDATE session SET tool_call_count=?2,error_count=?3,tool_counts=?4 WHERE pk=?1",
        )?
        .execute(params![pk, tools.total, tools.errors, tools.groups])?;
    }
    Ok(())
}

#[cfg(test)]
mod tests;
