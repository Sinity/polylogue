//! Where each model response worked, from the directories tool calls name
//! ([`polylogue_model::place`]). A response takes the first that applies:
//! the directories its own calls work in or read with a file tool
//! (`stated`); the absolute paths among its commands' arguments
//! (`command`); the nearest later, then the
//! nearest earlier statement in the same turn (`same_turn`); the last
//! statement of an earlier turn (`carried`); and otherwise `start`, which a
//! reader resolves to the session's first directory: that comes from the
//! session's facts, which are composed after the folds.
//!
//! A response before any statement of its turn is open until one comes or
//! the turn ends. The fold keeps its place, and a run's write replaces the
//! spans from the first place its state left open. Like a checkpoint,
//! `work_span.from_order` includes the ID to distinguish messages at one place.

use super::Output;
use super::ordered::{Context, Key, MessageRow, OrderedSummary, ResumeCheck, SessionRow};
use crate::Result;
use polylogue_model::ToolAction;
use polylogue_model::place::{CallDirectories, invocation_directories};
use rusqlite::{Connection, params};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

pub(crate) struct Work;

type Places = BTreeSet<String>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) enum Basis {
    Stated,
    Command,
    SameTurn,
    Carried,
    Start,
}

impl Basis {
    pub(super) fn as_str(self) -> &'static str {
        match self {
            Self::Stated => "stated",
            Self::Command => "command",
            Self::SameTurn => "same_turn",
            Self::Carried => "carried",
            Self::Start => "start",
        }
    }
}

/// How often calls named one directory, and when first.
#[derive(Debug, Default, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct Use {
    pub(super) calls: i64,
    pub(super) mentions: i64,
    pub(super) at: Option<i64>,
}

#[derive(Debug, Default, Serialize, Deserialize)]
pub(crate) struct State {
    /// The latest statement of the current turn.
    turn: Places,
    /// The latest statement of an earlier turn.
    carried: Places,
    /// The first response since the latest statement of this turn.
    open: Option<Key>,
    /// The answer of the last span.
    last: Option<(Basis, Places)>,
    after_prompt: bool,
    used: BTreeMap<String, Use>,
}

#[derive(Debug, Clone, PartialEq)]
pub(super) struct Span {
    pub(super) from: Key,
    pub(super) places: Places,
    pub(super) basis: Basis,
}

/// What a run found: the spans from the first place it may change, and the
/// directories of the whole session.
#[derive(Debug, Default, Clone)]
pub(crate) struct Found {
    /// An open response can precede the checkpoint. All later rows are replaced anyway.
    from: Option<Key>,
    pub(super) spans: Vec<Span>,
    pub(super) used: BTreeMap<String, Use>,
}

impl State {
    fn say(&mut self, from: Key, places: &Places, basis: Basis, out: &mut Found) {
        let answer = (basis, places.clone());
        if self.last.as_ref() != Some(&answer) {
            out.spans.push(Span {
                from,
                places: places.clone(),
                basis,
            });
            self.last = Some(answer);
        }
    }

    /// Answers the open responses when no later statement of the turn will.
    fn settle(&mut self, out: &mut Found) {
        let Some(from) = self.open.take() else {
            return;
        };
        let (places, basis) = if !self.turn.is_empty() {
            (self.turn.clone(), Basis::SameTurn)
        } else if !self.carried.is_empty() {
            (self.carried.clone(), Basis::Carried)
        } else {
            (Places::new(), Basis::Start)
        };
        self.say(from, &places, basis, out);
    }

    fn end_turn(&mut self, out: &mut Found) {
        self.settle(out);
        if !self.turn.is_empty() {
            self.carried = std::mem::take(&mut self.turn);
        }
    }

    /// The directories the message's calls name, counted, and how: those
    /// only among a command's arguments answer where the calls state none.
    fn count(&mut self, message: &MessageRow) -> (Places, Basis) {
        let mut stated = Places::new();
        let mut in_arguments = Places::new();
        for call in &message.calls {
            let CallDirectories {
                worked,
                mentioned,
                arguments,
            } = invocation_directories(
                call.action
                    .as_deref()
                    .and_then(ToolAction::from_name)
                    .unwrap_or(ToolAction::Other),
                call.directory.as_deref(),
                call.path.as_deref(),
                call.command.as_ref(),
            );
            for (directories, ran, argument) in [
                (worked, true, false),
                (mentioned, false, false),
                (arguments, false, true),
            ] {
                let named = if argument {
                    &mut in_arguments
                } else {
                    &mut stated
                };
                for directory in directories {
                    let used = self.used.entry(directory.clone()).or_default();
                    if ran {
                        used.calls += 1;
                    } else {
                        used.mentions += 1;
                    }
                    used.at = match (used.at, call.at) {
                        (Some(a), Some(b)) => Some(a.min(b)),
                        (a, b) => a.or(b),
                    };
                    named.insert(directory);
                }
            }
        }
        if stated.is_empty() {
            (in_arguments, Basis::Command)
        } else {
            (stated, Basis::Stated)
        }
    }
}

impl State {
    pub(super) fn add(&mut self, m: &MessageRow, found: &mut Found) {
        if m.duplicate {
            return;
        }
        // A turn starts where the `turns` unit starts one.
        match m.written_by.as_str() {
            "human" if m.own => {
                if !self.after_prompt || m.prompt_kind.as_deref() == Some("command") {
                    self.end_turn(found);
                }
                self.after_prompt = true;
            }
            "model" if m.own => self.after_prompt = false,
            _ => {}
        }
        let (named, basis) = self.count(m);
        if !named.is_empty() {
            if let Some(open) = self.open.take() {
                self.say(open, &named, Basis::SameTurn, found);
            }
            self.say(m.key.clone(), &named, basis, found);
            self.turn = named;
        } else if m.written_by == "model" && self.open.is_none() {
            self.open = Some(m.key.clone());
        }
    }

    /// Answers what is open after the last row and gives the session's
    /// directories.
    pub(super) fn end(&self, found: &mut Found) {
        found.used.clone_from(&self.used);
        // What the open responses answer while nothing more is known. A
        // stored state keeps them open.
        State {
            turn: self.turn.clone(),
            carried: self.carried.clone(),
            open: self.open.clone(),
            last: self.last.clone(),
            ..State::default()
        }
        .settle(found);
    }
}

impl OrderedSummary for Work {
    type State = State;
    const NAME: &'static str = "work";
    const VERSION: i64 = polylogue_model::place::VERSION;

    fn step(
        state: &mut State,
        row: &SessionRow,
        _: &Context<'_>,
        out: &mut Output,
    ) -> Result<ResumeCheck> {
        let SessionRow::Message(m) = row else {
            return Ok(ResumeCheck::Continue);
        };
        let found = out.work.get_or_insert_with(|| Found {
            from: state.open.clone(),
            ..Found::default()
        });
        state.add(m, found);
        Ok(ResumeCheck::Continue)
    }

    fn end(state: &State, _: &Context<'_>, out: &mut Output) -> Result<()> {
        let found = out.work.get_or_insert_with(|| Found {
            from: state.open.clone(),
            ..Found::default()
        });
        state.end(found);
        Ok(())
    }
}

/// Replaces the session's spans after `after`, the row a run started after,
/// and from the first place the run found open. With `until`, only the
/// spans up to that row are written: the rest is folded again.
pub(super) fn apply_spans(
    tx: &Connection,
    session_pk: i64,
    after: &Key,
    until: Option<&Key>,
    found: &Found,
) -> Result<()> {
    let (delete, boundary) = match &found.from {
        Some(open) => (
            "DELETE FROM work_span WHERE session_pk = ?1 AND from_order >= ?2",
            open,
        ),
        None => (
            "DELETE FROM work_span WHERE session_pk = ?1 AND from_order > ?2",
            after,
        ),
    };
    tx.prepare_cached(delete)?
        .execute(params![session_pk, boundary.0])?;
    let mut insert = tx.prepare_cached(
        "INSERT INTO work_span(session_pk, from_order, places, basis) VALUES (?1, ?2, ?3, ?4)",
    )?;
    for span in &found.spans {
        if until.is_some_and(|until| &span.from > until) {
            continue;
        }
        insert.execute(params![
            session_pk,
            span.from.0,
            serde_json::to_string(&span.places)?,
            span.basis.as_str()
        ])?;
    }
    Ok(())
}

/// Writes the directories of the whole session, touching only rows that
/// changed.
pub(super) fn apply_places(tx: &Connection, session_pk: i64, found: &Found) -> Result<()> {
    let stored: BTreeMap<String, Use> = tx
        .prepare_cached(
            "SELECT directory, calls, mentions, at FROM session_place WHERE session_pk = ?1",
        )?
        .query_map([session_pk], |r| {
            Ok((
                r.get(0)?,
                Use {
                    calls: r.get(1)?,
                    mentions: r.get(2)?,
                    at: r.get(3)?,
                },
            ))
        })?
        .collect::<rusqlite::Result<_>>()?;
    for directory in stored.keys().filter(|d| !found.used.contains_key(*d)) {
        tx.prepare_cached("DELETE FROM session_place WHERE session_pk = ?1 AND directory = ?2")?
            .execute(params![session_pk, directory])?;
    }
    for (directory, used) in &found.used {
        if stored.get(directory) != Some(used) {
            tx.prepare_cached(
                "INSERT OR REPLACE INTO session_place(session_pk, directory, calls, mentions, at)
                 VALUES (?1, ?2, ?3, ?4, ?5)",
            )?
            .execute(params![
                session_pk,
                directory,
                used.calls,
                used.mentions,
                used.at
            ])?;
        }
    }
    Ok(())
}
