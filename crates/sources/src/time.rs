//! Decode each source's declared timestamp encoding together with its accuracy.
//! Units and precision come from the representation the source wrote, never the clock.
//!
//! Its output is versioned by [`crate::parse::PART`].

pub use polylogue_model::SourceTime;
use polylogue_model::{Json, Precision, TimeAccuracy, TimeQuality, Timestamp};

pub(crate) fn parts(time: Option<SourceTime>) -> (Option<Timestamp>, TimeAccuracy) {
    time.map_or((None, TimeAccuracy::UNKNOWN), |time| {
        (Some(time.timestamp()), time.accuracy())
    })
}
/// RFC 3339/ISO time with an explicit offset, preserving its stated resolution.
pub(crate) fn rfc3339(value: &Json) -> Option<SourceTime> {
    let text = value.as_str()?;
    let at = Timestamp::parse_rfc3339(text)?;
    let clock = text.split_once(['T', 't', ' '])?.1;
    let clock = clock.split(['Z', 'z', '+', '-', '[']).next()?;
    let precision = if clock.contains(['.', ',']) {
        Precision::Instant
    } else if clock.matches(':').count() >= 2 {
        Precision::Second
    } else if clock.contains(':') {
        Precision::Minute
    } else {
        let until = Timestamp::from_unix_ns(at.unix_ns().checked_add(3_600_000_000_000)?)?;
        return SourceTime::new(
            at,
            TimeAccuracy {
                quality: TimeQuality::Intrinsic,
                precision: Some(Precision::Bounded),
                until: Some(until),
            },
        )
        .ok();
    };
    Some(SourceTime::intrinsic(at, precision))
}

/// Integer epoch seconds state whole-second precision; a fractional encoding
/// states a subsecond instant. Decimal arithmetic keeps the nanoseconds as written.
pub(crate) fn epoch_seconds(value: &Json) -> Option<SourceTime> {
    let number = value.as_number()?;
    let text = number.to_string();
    let nanos = query_language::number::Decimal::parse(&text)?.exact_scaled_i128(9)?;
    let precision = if number.as_i64().is_some() {
        Precision::Second
    } else {
        Precision::Instant
    };
    Some(SourceTime::intrinsic(
        Timestamp::from_unix_ns(nanos)?,
        precision,
    ))
}

/// Integer epoch milliseconds are subsecond instants, including exact seconds.
pub(crate) fn epoch_millis(value: &Json) -> Option<SourceTime> {
    Some(SourceTime::intrinsic(
        Timestamp::from_unix_ms(value.as_number()?.as_i64()?)?,
        Precision::Instant,
    ))
}

/// Integer nanoseconds as written, including OTLP's decimal string representation.
pub(crate) fn epoch_nanos(value: &Json) -> Option<SourceTime> {
    let text = match value {
        Json::Number(number) => number.to_string(),
        Json::String(text) => text.clone(),
        _ => return None,
    };
    Some(SourceTime::intrinsic(
        Timestamp::from_unix_ns(text.parse().ok()?)?,
        Precision::Instant,
    ))
}

#[cfg(test)]
mod tests;
