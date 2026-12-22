//! Source times: a Timestamp as a source stated it, the TimeAccuracy that says
//! how well it is known (quality, precision, optional upper bound), and its
//! rendering as RFC 3339 or as a local minute.
use serde::{Deserialize, Serialize};
use std::fmt;

pub use query_language::time::{Precision, TimeQuality};

/// Evidence accompanying a source time. The timestamp stays in its domain
/// field; this value validates its quality, precision and optional upper bound.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct TimeAccuracy {
    pub quality: TimeQuality,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub precision: Option<Precision>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub until: Option<Timestamp>,
}

/// How a time is known, for readers: `captured`, `intrinsic, minute`,
/// `file_mtime, bounded until …`.
impl fmt::Display for TimeAccuracy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.quality.as_str())?;
        if let Some(precision) = self.precision {
            write!(f, ", {}", precision.as_str())?;
        }
        if let Some(until) = self.until {
            write!(f, " until {until}")?;
        }
        Ok(())
    }
}

impl Default for TimeAccuracy {
    fn default() -> Self {
        Self::UNKNOWN
    }
}

impl TimeAccuracy {
    pub const UNKNOWN: Self = Self {
        quality: TimeQuality::Unknown,
        precision: None,
        until: None,
    };

    pub const fn intrinsic(precision: Precision) -> Self {
        Self {
            quality: TimeQuality::Intrinsic,
            precision: Some(precision),
            until: None,
        }
    }

    pub fn validate(self, at: Option<Timestamp>) -> Result<(), TimeAccuracyError> {
        let Some(at) = at else {
            return if self == Self::UNKNOWN {
                Ok(())
            } else {
                Err(TimeAccuracyError::MissingTime)
            };
        };
        if self.quality == TimeQuality::Unknown {
            return Err(TimeAccuracyError::UnknownQuality);
        }
        let precision = self.precision.ok_or(TimeAccuracyError::MissingPrecision)?;
        if self.until.is_some_and(|until| until <= at) {
            return Err(TimeAccuracyError::InvalidBounds);
        }
        match precision {
            Precision::Instant if self.until.is_some() => Err(TimeAccuracyError::InstantHasBounds),
            Precision::Bounded if self.until.is_none() => Err(TimeAccuracyError::MissingBounds),
            _ => Ok(()),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum TimeAccuracyError {
    #[error("time accuracy requires a timestamp")]
    MissingTime,
    #[error("a known timestamp requires known quality")]
    UnknownQuality,
    #[error("a known timestamp requires precision")]
    MissingPrecision,
    #[error("a time upper bound must follow its timestamp")]
    InvalidBounds,
    #[error("an instant cannot carry a time upper bound")]
    InstantHasBounds,
    #[error("bounded precision requires a time upper bound")]
    MissingBounds,
}

pub(crate) const fn unknown_quality() -> TimeQuality {
    TimeQuality::Unknown
}

/// A decoded source time remains paired with its accuracy through parser state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "TimeWire", into = "TimeWire")]
pub struct SourceTime {
    at: Timestamp,
    accuracy: TimeAccuracy,
}
#[derive(Serialize, Deserialize)]
struct TimeWire {
    at: Timestamp,
    accuracy: TimeAccuracy,
}
impl TryFrom<TimeWire> for SourceTime {
    type Error = TimeAccuracyError;
    fn try_from(value: TimeWire) -> Result<Self, Self::Error> {
        Self::new(value.at, value.accuracy)
    }
}
impl From<SourceTime> for TimeWire {
    fn from(value: SourceTime) -> Self {
        Self {
            at: value.at,
            accuracy: value.accuracy,
        }
    }
}
impl SourceTime {
    pub fn new(at: Timestamp, accuracy: TimeAccuracy) -> Result<Self, TimeAccuracyError> {
        accuracy.validate(Some(at))?;
        Ok(Self { at, accuracy })
    }
    /// A time the source stated itself, to the precision it wrote.
    pub const fn intrinsic(at: Timestamp, precision: Precision) -> Self {
        Self {
            at,
            accuracy: TimeAccuracy::intrinsic(precision),
        }
    }
    pub fn timestamp(self) -> Timestamp {
        self.at
    }
    pub fn accuracy(self) -> TimeAccuracy {
        self.accuracy
    }
    /// A source-declared interval end, never a guessed rounding boundary.
    pub fn with_until(mut self, until: Timestamp) -> Option<Self> {
        self.accuracy.precision = Some(Precision::Bounded);
        self.accuracy.until = Some(until);
        Self::new(self.at, self.accuracy).ok()
    }
    pub fn unix_ms(self) -> i64 {
        self.at.unix_ms()
    }
    pub fn unix_ns(self) -> i128 {
        self.at.unix_ns()
    }
    /// Only call for a field explicitly defined as a capture observation.
    pub fn captured(mut self) -> Self {
        self.accuracy.quality = TimeQuality::Captured;
        self
    }
    /// Only call for a field explicitly defined as source file metadata time.
    pub fn file_mtime(mut self) -> Self {
        self.accuracy.quality = TimeQuality::FileMtime;
        self
    }
}
impl std::fmt::Display for SourceTime {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.at.fmt(f)
    }
}

/// The time accessors of a record that keeps a source time as four fields:
/// the timestamp, its quality, precision and upper bound.
macro_rules! source_time {
    ($ty:ty, $at:ident, $quality:ident, $precision:ident, $until:ident) => {
        impl $ty {
            pub fn time_accuracy(&self) -> crate::TimeAccuracy {
                crate::TimeAccuracy {
                    quality: self.$quality,
                    precision: self.$precision,
                    until: self.$until,
                }
            }

            /// The time with its accuracy, when the record has one.
            pub fn source_time(&self) -> Option<crate::SourceTime> {
                crate::SourceTime::new(self.$at?, self.time_accuracy()).ok()
            }

            pub fn set_time(&mut self, at: Option<crate::SourceTime>) {
                let accuracy = at.map_or(crate::TimeAccuracy::UNKNOWN, crate::SourceTime::accuracy);
                self.$at = at.map(crate::SourceTime::timestamp);
                self.$quality = accuracy.quality;
                self.$precision = accuracy.precision;
                self.$until = accuracy.until;
            }
        }
    };
}

/// A point in time as a source stated it. Unknown times are `None` at the
/// use site, never a zero or a guess.
#[derive(
    Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(transparent)]
pub struct Timestamp(#[schemars(with = "String")] jiff::Timestamp);

impl Timestamp {
    pub fn from_unix_ms(ms: i64) -> Option<Self> {
        jiff::Timestamp::from_millisecond(ms).ok().map(Self)
    }

    /// Whole seconds since the epoch; `None` when the instant does not fit.
    pub fn from_unix_seconds(s: i64) -> Option<Self> {
        s.checked_mul(1000).and_then(Self::from_unix_ms)
    }

    pub fn from_unix_ns(ns: i128) -> Option<Self> {
        // The current jiff nanosecond constructor checks i64 seconds but
        // reaches its internal unchecked constructor outside timestamp bounds.
        if !(jiff::Timestamp::MIN.as_nanosecond()..=jiff::Timestamp::MAX.as_nanosecond())
            .contains(&ns)
        {
            return None;
        }
        jiff::Timestamp::from_nanosecond(ns).ok().map(Self)
    }

    /// RFC 3339 with an offset (`2026-01-02T03:04:05.678Z`). A text without
    /// an offset is refused: its zone is unknown.
    pub fn parse_rfc3339(text: &str) -> Option<Self> {
        text.parse::<jiff::Timestamp>().ok().map(Self)
    }

    /// Milliseconds since the epoch, rounded toward the past, so an instant
    /// before 1970 never maps to a later millisecond.
    pub fn unix_ms(self) -> i64 {
        i64::try_from(self.0.as_nanosecond().div_euclid(1_000_000))
            .expect("supported instants fit in i64 milliseconds")
    }

    pub fn unix_ns(self) -> i128 {
        self.0.as_nanosecond()
    }
}

impl From<jiff::Timestamp> for Timestamp {
    fn from(value: jiff::Timestamp) -> Self {
        Self(value)
    }
}
impl From<Timestamp> for jiff::Timestamp {
    fn from(value: Timestamp) -> Self {
        value.0
    }
}

impl fmt::Display for Timestamp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.0, f)
    }
}

impl fmt::Debug for Timestamp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Timestamp({})", self.0)
    }
}

/// RFC 3339 in `zone` with that zone's offset at `t` (`2026-11-09T09:12:00+01:00`);
/// a zero offset is written `Z`. The instant is exact either way.
pub fn rfc3339_in(t: Timestamp, zone: &jiff::tz::TimeZone) -> String {
    let offset = zone.to_offset(t.0);
    if offset == jiff::tz::Offset::UTC {
        t.0.to_string()
    } else {
        t.0.display_with_offset(offset).to_string()
    }
}

/// A clock time for people: `2026-11-09 09:12 +01:00`, in `zone` and to the
/// minute, with the offset so a reader never mistakes the zone.
pub fn local_minute(t: Timestamp, zone: &jiff::tz::TimeZone) -> String {
    t.0.to_zoned(zone.clone())
        .strftime("%Y-%m-%d %H:%M %:z")
        .to_string()
}

/// The local `HH:MM` of an instant in a zone.
pub fn local_clock(t: Timestamp, zone: &jiff::tz::TimeZone) -> String {
    t.0.to_zoned(zone.clone()).strftime("%H:%M").to_string()
}

/// The local `YYYY-MM-DD` of an instant in a zone.
pub fn local_day(t: Timestamp, zone: &jiff::tz::TimeZone) -> String {
    t.0.to_zoned(zone.clone()).strftime("%Y-%m-%d").to_string()
}

#[cfg(test)]
mod tests;
