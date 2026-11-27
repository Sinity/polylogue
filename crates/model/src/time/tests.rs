use super::*;

#[test]
fn parses_rfc3339_with_offset_only() {
    let t = Timestamp::parse_rfc3339("2026-01-02T03:04:05.678Z").unwrap();
    assert_eq!(t.unix_ms(), 1_767_323_045_678);
    assert_eq!(Timestamp::parse_rfc3339("2026-01-02T03:04:05"), None);
    assert_eq!(
        Timestamp::parse_rfc3339("2026-01-02T03:04:05Z")
            .unwrap()
            .unix_ms(),
        1_767_323_045_000
    );
    assert_eq!(
        Timestamp::parse_rfc3339("2026-01-02T04:04:05.678+01:00"),
        Some(t)
    );
}

#[test]
fn serializes_as_rfc3339() {
    let t = Timestamp::from_unix_ms(0).unwrap();
    assert_eq!(
        serde_json::to_string(&t).unwrap(),
        "\"1970-01-01T00:00:00Z\""
    );
}

#[test]
fn nanosecond_creation_refuses_values_outside_supported_instants() {
    let min = jiff::Timestamp::MIN.as_nanosecond();
    let max = jiff::Timestamp::MAX.as_nanosecond();
    assert_eq!(Timestamp::from_unix_ns(min).unwrap().unix_ns(), min);
    assert_eq!(Timestamp::from_unix_ns(max).unwrap().unix_ns(), max);
    for value in [
        i128::MIN,
        min - 1,
        max + 1,
        i128::MAX,
        1712000001000i128 * 1_000_000_000,
    ] {
        assert_eq!(Timestamp::from_unix_ns(value), None);
    }
}

#[test]
fn time_accuracy_tells_unknown_instants_from_periods() {
    let at = Timestamp::parse_rfc3339("2026-01-02T03:04:05.123456789Z").unwrap();
    assert_eq!(TimeAccuracy::UNKNOWN.validate(None), Ok(()));
    assert_eq!(
        TimeAccuracy::UNKNOWN.validate(Some(at)),
        Err(TimeAccuracyError::UnknownQuality)
    );
    let instant = TimeAccuracy::intrinsic(Precision::Instant);
    assert_eq!(instant.validate(Some(at)), Ok(()));
    assert_eq!(instant.validate(None), Err(TimeAccuracyError::MissingTime));
    let until = Timestamp::from_unix_ns(at.unix_ns() + 1).unwrap();
    let period = TimeAccuracy {
        quality: TimeQuality::Intrinsic,
        precision: Some(Precision::Bounded),
        until: Some(until),
    };
    assert_eq!(period.validate(Some(at)), Ok(()));
    assert_eq!(
        TimeAccuracy {
            until: Some(at),
            ..period
        }
        .validate(Some(at)),
        Err(TimeAccuracyError::InvalidBounds)
    );
    assert_eq!(
        TimeAccuracy {
            until: None,
            ..period
        }
        .validate(Some(at)),
        Err(TimeAccuracyError::MissingBounds)
    );
    assert_eq!(
        TimeAccuracy {
            until: Some(until),
            ..instant
        }
        .validate(Some(at)),
        Err(TimeAccuracyError::InstantHasBounds)
    );
    assert_eq!(
        TimeAccuracy {
            precision: None,
            ..instant
        }
        .validate(Some(at)),
        Err(TimeAccuracyError::MissingPrecision)
    );
    let encoded = serde_json::to_string(&(at, period)).unwrap();
    let decoded: (Timestamp, TimeAccuracy) = serde_json::from_str(&encoded).unwrap();
    assert_eq!(decoded, (at, period));
    assert_eq!(decoded.0.unix_ns(), at.unix_ns());
}

#[test]
fn times_in_a_zone_keep_the_instant_and_show_the_offset() {
    let t = Timestamp::parse_rfc3339("2026-11-09T08:12:34.5Z").unwrap();
    let warsaw = jiff::tz::TimeZone::get("Europe/Warsaw").unwrap();
    assert_eq!(super::rfc3339_in(t, &warsaw), "2026-11-09T09:12:34.5+01:00");
    assert_eq!(
        super::rfc3339_in(t, &jiff::tz::TimeZone::UTC),
        "2026-11-09T08:12:34.5Z"
    );
    assert_eq!(
        Timestamp::parse_rfc3339(&super::rfc3339_in(t, &warsaw)),
        Some(t)
    );
    assert_eq!(super::local_minute(t, &warsaw), "2026-11-09 09:12 +01:00");
    let summer = Timestamp::parse_rfc3339("2026-07-01T08:00:00Z").unwrap();
    assert_eq!(
        super::local_minute(summer, &warsaw),
        "2026-07-01 10:00 +02:00"
    );
}

#[test]
fn milliseconds_round_toward_the_past() {
    let ms = |ns: i128| Timestamp::from_unix_ns(ns).unwrap().unix_ms();
    assert_eq!(ms(1_999_999), 1);
    assert_eq!(ms(500_000), 0);
    assert_eq!(ms(-500_000), -1);
    assert_eq!(ms(-1_000_000), -1);
    assert_eq!(ms(-1_000_001), -2);
}
