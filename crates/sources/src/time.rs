//! Decode each source's declared timestamp encoding together with its accuracy.
//! Units and precision come from the representation the source wrote, never the clock.
//!
//! Its output is versioned by [`crate::parse::PART`].

pub use polylogue_model::SourceTime;
use polylogue_model::{Json, TimeAccuracy, Timestamp};

pub(crate) fn parts(time: Option<SourceTime>) -> (Option<Timestamp>, TimeAccuracy) {
    time.map_or((None, TimeAccuracy::UNKNOWN), |time| {
        (Some(time.timestamp()), time.accuracy())
    })
}
fn decoded(time: query_language::time::DecodedTime) -> Option<SourceTime> {
    SourceTime::new(
        time.at.into(),
        TimeAccuracy {
            quality: time.accuracy.quality,
            precision: time.accuracy.precision,
            until: time.accuracy.until.map(Into::into),
        },
    )
    .ok()
}
pub(crate) fn rfc3339(value: &Json) -> Option<SourceTime> {
    decoded(query_language::time::rfc3339(value)?)
}
pub(crate) fn epoch_seconds(value: &Json) -> Option<SourceTime> {
    decoded(query_language::time::epoch_seconds(value)?)
}
pub(crate) fn epoch_millis(value: &Json) -> Option<SourceTime> {
    decoded(query_language::time::epoch_millis(value)?)
}
pub(crate) fn epoch_nanos(value: &Json) -> Option<SourceTime> {
    decoded(query_language::time::epoch_nanos(value)?)
}
#[cfg(test)]
mod tests;
