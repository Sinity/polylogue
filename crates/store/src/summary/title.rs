//! A title for a session whose records name none: the first line of the
//! first prompt a person typed. A subagent forked with its parent's context
//! opens with the harness's fork instructions, not a prompt, so it has no
//! display title. Kept apart from the recorded title, which always wins when present and
//! is never replaced by this display fallback in exports.

use super::Output;
use super::ordered::{Context, MessageRow, OrderedSummary, ResumeCheck, SessionRow};
use crate::Result;
use rusqlite::{Connection, params};

pub(crate) struct Title;

/// Characters kept of the prompt's first line.
const LENGTH: usize = 80;

/// The first text block a person typed as prose, in session order, once
/// one was folded: its title, if it has one.
#[derive(Default, serde::Serialize, serde::Deserialize)]
pub(crate) enum State {
    #[default]
    Unseen,
    Seen(Option<String>),
}

impl State {
    pub(super) fn add(&mut self, conn: &Connection, m: &MessageRow) -> Result<()> {
        if matches!(self, Self::Seen(_))
            || m.duplicate
            || m.written_by != "human"
            || m.prompt_kind.as_deref().unwrap_or("prose") != "prose"
        {
            return Ok(());
        }
        let Some(block) = m.blocks.iter().find(|b| b.kind == "text") else {
            return Ok(());
        };
        let prompt = crate::ordered_blocks::one(conn, block.pk)?;
        *self = Self::Seen(match prompt.text() {
            Some(text) if !is_fork_instructions(text) => title_of(text),
            _ => None,
        });
        Ok(())
    }

    pub(super) fn title(&self) -> Option<&str> {
        match self {
            Self::Unseen => None,
            Self::Seen(title) => title.as_deref(),
        }
    }
}

impl OrderedSummary for Title {
    type State = State;
    const NAME: &'static str = "title";
    const VERSION: i64 = 1;

    fn step(
        state: &mut State,
        row: &SessionRow,
        cx: &Context<'_>,
        _: &mut Output,
    ) -> Result<ResumeCheck> {
        if let SessionRow::Message(m) = row {
            state.add(cx.conn, m)?;
        }
        Ok(ResumeCheck::Continue)
    }

    fn end(state: &State, _: &Context<'_>, out: &mut Output) -> Result<()> {
        out.title = Some(state.title().map(str::to_owned));
        Ok(())
    }
}

pub(super) fn apply(tx: &Connection, session_pk: i64, title: Option<&str>) -> Result<()> {
    tx.prepare_cached(
        "UPDATE session SET prompt_title = ?2 WHERE pk = ?1 AND prompt_title IS NOT ?2",
    )?
    .execute(params![session_pk, title])?;
    Ok(())
}

/// The harness's instructions to a context-forked subagent.
fn is_fork_instructions(text: &str) -> bool {
    text.trim_start().starts_with("<fork-boilerplate>")
}

pub(crate) fn title_of(prompt: &str) -> Option<String> {
    let line = prompt.lines().map(str::trim).find(|l| !l.is_empty())?;
    let mut t: String = line.chars().take(LENGTH).collect();
    if line.chars().count() > LENGTH {
        t.push('…');
    }
    Some(t)
}
