//! How long inputs wait to be parsed. A wait begins when catch-up learns
//! that an input has something to parse (for a listed one, when the list
//! was read) and ends when readers see the rows. It goes on when the
//! input's place changes, and when its parse stops between parts or is
//! rolled back. A parse that failed ends it unmeasured: the next try begins
//! another.

use super::{CatchUp, Walk};
use crate::pool::Found;
use polylogue_model::Timestamp;
use std::time::{Duration, Instant};

polylogue_model::stored_names! {
    /// Why catch-up parses the input that waited.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum WaitedAs {
        /// A reader asked for a session it holds.
        Reader => "reader",
        /// The archive committed it while catch-up ran.
        New => "new",
        /// It was pending when catch-up listed what lags.
        Backlog => "backlog",
    }
}

impl From<Found> for WaitedAs {
    fn from(found: Found) -> Self {
        match found {
            Found::Wanted(_) => Self::Reader,
            Found::Committed(_) => Self::New,
            Found::Listed(_) => Self::Backlog,
        }
    }
}

/// How long one stored file waited to be parsed.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ParseWait {
    /// Why it is parsed.
    pub waited_as: WaitedAs,
    /// When catch-up learned of it, or went on with it after a start.
    pub since: Timestamp,
    /// When readers saw its rows; absent while it waits.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub until: Option<Timestamp>,
}

/// The longest waits of stored files for their parse into the serving index.
#[derive(
    Debug, Clone, Default, PartialEq, serde::Serialize, serde::Deserialize, schemars::JsonSchema,
)]
#[serde(deny_unknown_fields)]
pub struct ParseWaits {
    /// The file that waits longest now.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub waiting: Option<ParseWait>,
    /// The longest wait that ended since the daemon started.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub longest_ended: Option<ParseWait>,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct Ended {
    waited_as: WaitedAs,
    since: Instant,
    until: Instant,
}

impl Ended {
    fn took(&self) -> Duration {
        self.until.duration_since(self.since)
    }
}

impl CatchUp {
    /// The input that has waited longest, and since when.
    pub(super) fn waits_longest(&self) -> Option<(Instant, WaitedAs)> {
        let listed = match &self.walk {
            Walk::Listed { left, since, .. } if !left.is_empty() => {
                Some((*since, WaitedAs::Backlog))
            }
            _ => None,
        };
        self.inputs
            .values()
            .flat_map(|work| {
                let asked = work.after.or(work.plan.front().map(|chain| chain.found));
                [work.parsing, work.since.zip(asked)]
            })
            .flatten()
            .map(|(since, found)| (since, found.into()))
            .chain(listed)
            .min_by_key(|(since, _)| *since)
    }

    /// The waits as `status` tells them at `now_ms`.
    pub(crate) fn waits(&self, now_ms: i64) -> ParseWaits {
        let now = Instant::now();
        let time = |at: Instant| {
            let ago = now.saturating_duration_since(at).as_millis();
            Timestamp::from_unix_ms(now_ms.saturating_sub(i64::try_from(ago).ok()?))
        };
        ParseWaits {
            waiting: self.waits_longest().and_then(|(since, waited_as)| {
                Some(ParseWait {
                    waited_as,
                    since: time(since)?,
                    until: None,
                })
            }),
            longest_ended: self.longest_ended.and_then(|wait| {
                Some(ParseWait {
                    waited_as: wait.waited_as,
                    since: time(wait.since)?,
                    until: Some(time(wait.until)?),
                })
            }),
        }
    }

    /// The parse of `input` did not finish: it waits as long as before.
    pub(super) fn parse_again(&mut self, input: String, found: Found) {
        if let Some(work) = self.inputs.get_mut(&input)
            && let Some((since, _)) = work.parsing.take()
        {
            work.since = Some(work.since.map_or(since, |other| other.min(since)));
        }
        self.read_later(input, found);
    }

    /// Readers see what was parsed of `input`.
    pub(super) fn wait_ended(&mut self, input: &str) {
        let parsing = self
            .inputs
            .get_mut(input)
            .and_then(|work| work.parsing.take());
        if let Some((since, found)) = parsing {
            self.keep_longest(Some(Ended {
                waited_as: found.into(),
                since,
                until: Instant::now(),
            }));
        }
    }

    fn keep_longest(&mut self, ended: Option<Ended>) {
        self.longest_ended = [self.longest_ended, ended]
            .into_iter()
            .flatten()
            .max_by_key(Ended::took);
    }

    /// This catch-up takes the place of `before`, whose waits were the
    /// serving index's until now.
    pub(crate) fn follows(&mut self, before: &Self) {
        self.keep_longest(before.longest_ended);
    }
}
