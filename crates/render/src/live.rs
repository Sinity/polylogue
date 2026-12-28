//! A live card in words: its states with how long each has lasted when the
//! card was observed.

use crate::{DurationUnit, duration};
use polylogue_model::Timestamp;
use polylogue_model::live::LiveState;
use polylogue_model::read::{LiveCard, Process, ValueState};

#[cfg(test)]
mod tests;

fn lasted(from: Timestamp, to: Timestamp) -> String {
    duration(
        u64::try_from(to.unix_ms() - from.unix_ms()).unwrap_or_default(),
        DurationUnit::Minute,
    )
}

/// The state, with what is known of how it came about.
pub(crate) fn state(card: &LiveCard, zone: &jiff::tz::TimeZone) -> ValueState<String> {
    let mut words = card.state.as_str().to_owned();
    if card.state == LiveState::Stale {
        // A stale session shows what made it stale, not how long.
        match card.process_gone_at {
            Some(at) => words.push_str(&format!(
                " · process gone at {}, no end event",
                polylogue_model::local_clock(at, zone)
            )),
            None => words.push_str(" · no end event"),
        }
    } else {
        if let Some(since) = card.since {
            words.push_str(&format!(" for {}", lasted(since, card.at)));
        }
        if card.process_alive == Some(false) {
            words.push_str(" · process gone");
        }
    }
    if let Some(word) = &card.harness_says {
        words.push_str(&format!(" · harness says {word}"));
    }
    if let Some(reason) = &card.ended_because {
        words.push_str(&format!(" · {reason}"));
    }
    ValueState::known(words)
}

/// What it waits on: the operator before anything else.
pub(crate) fn waits_on(card: &LiveCard) -> ValueState<String> {
    match (card.waiting_on, card.stall) {
        (Some(on), _) => ValueState::known(on.as_str().to_owned()),
        (None, Some(stall)) => ValueState::known(format!("stall: {}", stall.as_str())),
        (None, None) => ValueState::NotApplicable,
    }
}

pub(crate) fn call(card: &LiveCard) -> ValueState<String> {
    card.call.as_ref().map_or_else(
        || ValueState::Unknown {
            reason: Some("no tool call open".into()),
        },
        |call| {
            ValueState::known(match call.since {
                Some(since) => format!("{} for {}", call.tool, lasted(since, card.at)),
                None => call.tool.clone(),
            })
        },
    )
}

/// Which process it is and whose child.
pub(crate) fn process_name(process: &Process) -> (String, String) {
    (
        format!("{} pid {}", process.role, process.pid),
        process
            .parent
            .map_or_else(|| "unknown".into(), |pid| pid.to_string()),
    )
}

/// Whether it runs, since when, and where it was started; `at` is when its
/// card was observed.
pub(crate) fn process_state(process: &Process, at: Timestamp) -> ValueState<String> {
    let mut words = match (process.started_at, process.ended_at) {
        (_, Some(ended)) => format!(
            "{} {} ago",
            if process.exit_seen {
                "ended"
            } else {
                "last watched"
            },
            lasted(ended, at)
        ),
        (Some(started), None) => format!("running for {}", lasted(started, at)),
        (None, None) => "running".to_owned(),
    };
    if let Some(call) = &process.tool_call {
        words.push_str(&format!(" · tool call {call}"));
    }
    if let Some(cwd) = &process.cwd {
        words.push_str(&format!(" · in {cwd}"));
    }
    ValueState::known(words)
}
