//! Stored source times and the possible latest time of a set of source periods.
use super::Failure;
use crate::query::fields::TimeStorage;
use polylogue_model::{Event, Precision, TimeAccuracy, TimeQuality, Timestamp};
use query_language::time::Time;
use rusqlite::{
    Error,
    functions::{Aggregate, Context},
};
use serde::{Deserialize, Serialize};

/// A derived time may have several possible source-quality classes. It does
/// not turn those sources into one made-up quality class.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct SourceTime {
    pub at: Option<Timestamp>,
    pub quality: Option<TimeQuality>,
    pub precision: Option<Precision>,
    pub until: Option<Timestamp>,
}
impl SourceTime {
    pub fn period(&self) -> Option<Time> {
        let at: jiff::Timestamp = self.at?.into();
        if self.precision == Some(Precision::Instant) {
            return Some(Time::Instant { at });
        }
        let end = match self.until {
            Some(end) => end.into(),
            None => match self.precision {
                Some(Precision::Second | Precision::Minute) => {
                    let seconds = if self.precision == Some(Precision::Second) {
                        1
                    } else {
                        60
                    };
                    at.checked_add(jiff::SignedDuration::from_secs(seconds))
                        .ok()?
                }
                // A calendar grain needs the source's boundary or upper bound.
                // The operation's own zone cannot stand in for the source's.
                _ => return None,
            },
        };
        Some(Time::Span { start: at, end })
    }
    fn from_source(at: Option<Timestamp>, source: TimeAccuracy) -> Result<Self, Failure> {
        source.validate(at)?;
        Ok(Self {
            at,
            quality: Some(source.quality),
            precision: source.precision,
            until: source.until,
        })
    }
    fn validate(&self) -> Result<(), Failure> {
        if self.at.is_none() && (self.until.is_some() || self.precision.is_some()) {
            return Err("derived time bounds require a known time".into());
        }
        if self
            .until
            .is_some_and(|until| self.at.is_none_or(|at| until <= at))
        {
            return Err("derived time end must follow its start".into());
        }
        match self.precision {
            Some(Precision::Instant) if self.until.is_some() => {
                Err("a derived instant has no upper bound".into())
            }
            Some(Precision::Bounded) if self.until.is_none() => {
                Err("a derived period needs its upper bound".into())
            }
            _ => Ok(()),
        }
    }
}

pub(super) fn read(bytes: Option<&[u8]>, storage: &str) -> Result<SourceTime, Failure> {
    let storage = TimeStorage::from_name(storage).ok_or("unknown time storage")?;
    read_stored(bytes, storage)
}

fn read_stored(bytes: Option<&[u8]>, storage: TimeStorage) -> Result<SourceTime, Failure> {
    let Some(bytes) = bytes else {
        return Ok(SourceTime::default());
    };
    match storage {
        TimeStorage::Tuple => {
            let (at, source) = serde_json::from_slice(bytes)?;
            SourceTime::from_source(at, source)
        }
        TimeStorage::Event => {
            let event: Event = crate::encoding::read_json(bytes)?;
            SourceTime::from_source(event.at, event.time_accuracy())
        }
        TimeStorage::Latest => {
            let time: SourceTime = serde_json::from_slice(bytes)?;
            time.validate()?;
            Ok(time)
        }
    }
}

#[derive(Clone, Copy)]
enum UpperBound {
    Bounded { at: Timestamp, inclusive: bool },
    Unbounded,
}
impl UpperBound {
    fn merge(self, other: Self) -> Self {
        match (self, other) {
            (Self::Unbounded, _) | (_, Self::Unbounded) => Self::Unbounded,
            (
                Self::Bounded {
                    at: a,
                    inclusive: ai,
                },
                Self::Bounded {
                    at: b,
                    inclusive: bi,
                },
            ) => {
                if a > b {
                    self
                } else if a < b {
                    other
                } else {
                    Self::Bounded {
                        at: a,
                        inclusive: ai || bi,
                    }
                }
            }
        }
    }
    fn can_be_latest(self, lower: Timestamp) -> bool {
        match self {
            Self::Unbounded => true,
            Self::Bounded { at, inclusive } => at > lower || (at == lower && inclusive),
        }
    }
}

#[derive(Default)]
pub(super) struct LatestState {
    lower: Option<Timestamp>,
    upper: Option<UpperBound>,
    // There is at most one bound per member of the closed TimeQuality set.
    qualities: Vec<(TimeQuality, UpperBound)>,
}
impl LatestState {
    fn add(&mut self, time: SourceTime) {
        let Some(at) = time.at else { return };
        let upper = match time.period() {
            Some(Time::Instant { at }) => UpperBound::Bounded {
                at: at.into(),
                inclusive: true,
            },
            Some(Time::Span { end, .. }) => UpperBound::Bounded {
                at: end.into(),
                inclusive: false,
            },
            None => UpperBound::Unbounded,
        };
        self.lower = Some(self.lower.map_or(at, |old| old.max(at)));
        self.upper = Some(self.upper.map_or(upper, |old| old.merge(upper)));
        if let Some(quality) = time.quality {
            if let Some((_, bound)) = self.qualities.iter_mut().find(|(q, _)| *q == quality) {
                *bound = bound.merge(upper);
            } else {
                self.qualities.push((quality, upper));
            }
        }
    }
    fn finish(self) -> Option<SourceTime> {
        let at = self.lower?;
        let mut candidates = self
            .qualities
            .into_iter()
            .filter(|(_, bound)| bound.can_be_latest(at));
        let quality = candidates
            .next()
            .and_then(|(quality, _)| candidates.next().is_none().then_some(quality));
        let (precision, until) = match self.upper? {
            UpperBound::Unbounded => (None, None),
            UpperBound::Bounded { at: end, .. } if end > at => {
                (Some(Precision::Bounded), Some(end))
            }
            UpperBound::Bounded { .. } => (Some(Precision::Instant), None),
        };
        Some(SourceTime {
            at: Some(at),
            quality,
            precision,
            until,
        })
    }
}

pub(super) struct LatestSourceTime;
impl Aggregate<LatestState, Option<Vec<u8>>> for LatestSourceTime {
    fn init(&self, _: &mut Context<'_>) -> rusqlite::Result<LatestState> {
        Ok(LatestState::default())
    }
    fn step(&self, ctx: &mut Context<'_>, state: &mut LatestState) -> rusqlite::Result<()> {
        let bytes: Option<Vec<u8>> = ctx.get(0)?;
        state.add(
            read_stored(bytes.as_deref(), TimeStorage::Tuple).map_err(Error::UserFunctionError)?,
        );
        Ok(())
    }
    fn finalize(
        &self,
        _: &mut Context<'_>,
        state: Option<LatestState>,
    ) -> rusqlite::Result<Option<Vec<u8>>> {
        state
            .and_then(LatestState::finish)
            .map(|value| {
                serde_json::to_vec(&value).map_err(|e| Error::UserFunctionError(Box::new(e)))
            })
            .transpose()
    }
}
