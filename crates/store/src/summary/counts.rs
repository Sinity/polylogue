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
pub(crate) struct Projection {
    value: Value,
    tool_counts: Calls,
}

#[derive(Debug, PartialEq, Eq)]
enum Calls {
    Keep,
    Messages,
    Replace(Option<String>),
}

impl Projection {
    pub(super) fn replace_messages(&mut self) {
        self.tool_counts = Calls::Messages;
    }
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
        out.counts = Some(Projection {
            value: state.value.clone(),
            tool_counts: Calls::Keep,
        });
        Ok(())
    }
}

/// A change to the grouped result leaves the message checkpoints valid.
/// Compute the groups and both call totals together before publication.
pub(super) const TOOL_COUNTS: Summary = Summary {
    name: "tool_counts",
    version: 1,
    kind: Kind::Messages(|conn, pk, out, messages| {
        // Pairing a result marks the call's message, even when the result
        // came from a background event. A new rule always requests Replay.
        let Some(counts) = out.counts.as_mut() else {
            out.counts = Some(refresh_tools(conn, pk)?);
            return Ok(());
        };
        if matches!(messages, MessageChange::Unchanged) {
            counts.tool_counts = Calls::Keep;
            return Ok(());
        }
        if matches!(counts.tool_counts, Calls::Replace(_)) {
            return Ok(());
        }
        group_calls(conn, pk, counts, messages)
    }),
};

/// The ordered stamp is current, so retain every non-call count from
/// that publication. Call totals and their breakdown come from one scan.
pub(super) fn refresh_tools(conn: &Connection, pk: i64) -> Result<Projection> {
    let mut counts = Projection {
        value: read(conn, pk, true)?,
        tool_counts: Calls::Keep,
    };
    group_calls(conn, pk, &mut counts, &MessageChange::Replay)?;
    Ok(counts)
}

fn group_calls(
    conn: &Connection,
    pk: i64,
    counts: &mut Projection,
    messages: &MessageChange,
) -> Result<()> {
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
    replace_calls(counts, &groups)
}

/// Same ordering as SQLite's GROUP BY tool, outcome, including NULL tools.
pub(super) type CallGroups = std::collections::BTreeMap<(Option<String>, String), i64>;

pub(super) fn replayed_calls(counts: &mut Projection, calls: CallGroups) -> Result<()> {
    let groups: Vec<_> = calls
        .into_iter()
        .map(|((tool, outcome), n)| (tool, outcome, n))
        .collect();
    replace_calls(counts, &groups)
}

fn replace_calls(counts: &mut Projection, groups: &[(Option<String>, String, i64)]) -> Result<()> {
    counts.value.tool_calls = 0;
    counts.value.errors = 0;
    for (_, outcome, n) in groups {
        counts.value.tool_calls += n;
        if outcome == "error" {
            counts.value.errors += n;
        }
    }
    counts.tool_counts = Calls::Replace(
        (!groups.is_empty())
            .then(|| serde_json::to_string(groups))
            .transpose()?,
    );
    Ok(())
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

/// The session's counts: the stored ones when they are current, else
/// computed from its rows.
pub(crate) fn read(conn: &Connection, pk: i64, current: bool) -> Result<Value> {
    if !current {
        return compute(conn, pk);
    }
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

pub(super) fn apply(tx: &Connection, pk: i64, projection: &Projection) -> Result<()> {
    let c = &projection.value;
    if matches!(projection.tool_counts, Calls::Messages) {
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
        return Ok(());
    }
    let Calls::Replace(groups) = &projection.tool_counts else {
        // The only event-derived column. Avoid rewriting the published
        // message counts and call breakdown on ordinary event appends.
        tx.prepare_cached(
            "UPDATE session SET compaction_count=?2 WHERE pk=?1 AND compaction_count IS NOT ?2",
        )?
        .execute(params![pk, c.compactions])?;
        return Ok(());
    };
    tx.prepare_cached(
        "UPDATE session SET message_count=?2,human_prompt_count=?3,human_command_count=?4,
             word_count=?5,human_word_count=?6,model_word_count=?7,thinking_count=?8,
             compaction_count=?9,tool_call_count=?10,error_count=?11,tool_counts=?12
         WHERE pk=?1",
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
        c.compactions,
        c.tool_calls,
        c.errors,
        groups.as_deref()
    ])?;
    Ok(())
}

#[cfg(test)]
mod tests;
