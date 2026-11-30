use super::*;
fn fixture() -> Clock {
    Clock::new(
        "2026-10-07T10:00:00Z".parse().unwrap(),
        query_language::time::DaySetting::new(
            jiff::tz::TimeZone::get("Europe/Warsaw").unwrap(),
            jiff::civil::Time::constant(4, 0, 0, 0),
        )
        .unwrap(),
    )
}
fn ms(text: &str) -> i64 {
    text.parse::<jiff::Timestamp>().unwrap().as_millisecond()
}
#[test]
fn source_time_expressions_use_one_shared_clock() {
    let clock = fixture();
    for (text, expected) in [
        ("7d", "2026-09-30T10:00:00Z"),
        ("3h", "2026-10-07T07:00:00Z"),
        ("09:00", "2026-10-07T07:00:00Z"),
        ("2026-10-03T14:30", "2026-10-03T12:30:00Z"),
    ] {
        assert_eq!(
            resolve(text, &clock).unwrap().value.start_ms(),
            ms(expected),
            "{text}"
        );
    }
    let day = resolve("2026-10-05", &clock).unwrap().value;
    assert_eq!(day.start_ms(), ms("2026-10-05T02:00:00Z"));
    assert_eq!(day.end_ms().unwrap(), ms("2026-10-06T02:00:00Z"));
    assert_eq!(
        resolve("today", &clock).unwrap().value,
        resolve("2026-10-07", &clock).unwrap().value
    );
    assert_eq!(
        resolve("this week", &clock).unwrap().value.start_ms(),
        day.start_ms()
    );
    assert!(resolve("soon", &clock).is_err());
}
#[test]
fn exact_shared_durations_and_product_money_keep_storage_units() {
    for (text, expected) in [
        ("5m", 300_000),
        ("1.5h", 5_400_000),
        ("250ms", 250),
        ("2w", 1_209_600_000),
    ] {
        assert_eq!(duration_ms(text), Some(expected));
    }
    assert_eq!(duration_ms("5x"), None);
    assert_eq!(duration_ms("0.0000001ms"), None);
}

#[test]
fn fractional_query_bounds_select_exact_integer_index_instants() {
    let conn = rusqlite::Connection::open_in_memory().unwrap();
    let read = |value: Time| {
        conn.prepare("SELECT column1 FROM (VALUES(-1),(0),(1),(2)) WHERE column1>=?1 AND column1<?2 ORDER BY column1").unwrap().query_map([value.start_ms(),value.end_ms().unwrap()],|row|row.get::<_,i64>(0)).unwrap().collect::<rusqlite::Result<Vec<_>>>().unwrap()
    };
    let at = |text: &str| text.parse::<jiff::Timestamp>().unwrap();
    assert_eq!(
        read(Time::Span {
            start: at("1970-01-01T00:00:00.0002Z"),
            end: at("1970-01-01T00:00:00.0012Z")
        }),
        [1]
    );
    assert!(
        read(Time::Instant {
            at: at("1970-01-01T00:00:00.0005Z")
        })
        .is_empty()
    );
    assert!(
        read(Time::Instant {
            at: at("1969-12-31T23:59:59.9995Z")
        })
        .is_empty()
    );
    assert_eq!(
        read(Time::Instant {
            at: at("1970-01-01T00:00:00.001Z")
        }),
        [1]
    );
}

#[test]
fn fractional_compiled_since_until_and_comparisons_keep_index_boundaries_exclusive() {
    use crate::fixture::writer::{WriterArchive, message_in};
    use polylogue_model::{Block, Role, Session, SessionId, SessionKind};
    let mut fixture = WriterArchive::new();
    let prompts = [("before", -1), ("zero", 0), ("one", 1), ("two", 2)]
        .into_iter()
        .map(|(id, at)| {
            message_in(
                "test:fractional",
                &format!("test:{id}"),
                Role::User,
                at,
                vec![Block::Text {
                    text: "a prompt".into(),
                }],
            )
        })
        .collect();
    fixture.write_session(
        Session::new(
            SessionId::parse("test:fractional").unwrap(),
            SessionKind::Main,
        ),
        prompts,
    );
    let options = polylogue_query::Options {
        random_seed: Some(1),
        fields: vec!["id".into()],
        ..crate::fixture::options::query_options("2026-10-07T10:00:00Z", "UTC", 0, &["test"])
    };
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    for (text, expected) in [
        (
            "messages where since:1970-01-01T00:00:00.0005Z | sort by at",
            vec!["test:one", "test:two"],
        ),
        (
            "messages where until:1970-01-01T00:00:00.0005Z | sort by at",
            vec!["test:before", "test:zero"],
        ),
        (
            "messages where at >= 1970-01-01T00:00:00.0005Z | sort by at",
            vec!["test:one", "test:two"],
        ),
        (
            "messages where at < 1970-01-01T00:00:00.0012Z | sort by at",
            vec!["test:before", "test:zero", "test:one"],
        ),
        ("messages where at = 1970-01-01T00:00:00.0005Z", vec![]),
    ] {
        let program = crate::query::compile(text, &options).unwrap();
        let rows = reader.query_rows(&program).unwrap();
        assert_eq!(
            rows.iter()
                .map(|row| row["id"].as_str().unwrap())
                .collect::<Vec<_>>(),
            expected,
            "{text}"
        );
    }
}

#[test]
fn started_minute_matches_minute() {
    use crate::fixture::writer::{WriterArchive, message_in};
    use polylogue_model::{Block, Role, Session, SessionId, SessionKind};
    let mut fixture = WriterArchive::new();
    // Each session's source states when it started.
    for (id, started) in [
        ("test:first", "2026-10-07T10:00:30Z"),
        ("test:second", "2026-10-07T10:01:05Z"),
    ] {
        let stated = polylogue_model::Timestamp::from_unix_ms(ms(started)).unwrap();
        fixture.write_session(
            Session {
                started: Some(stated),
                started_quality: polylogue_model::TimeQuality::Intrinsic,
                started_precision: Some(polylogue_model::Precision::Instant),
                ..Session::new(SessionId::parse(id).unwrap(), SessionKind::Main)
            },
            vec![message_in(
                id,
                &format!("{id}-prompt"),
                Role::User,
                ms(started),
                vec![Block::Text {
                    text: "a prompt".into(),
                }],
            )],
        );
    }
    let options = polylogue_query::Options {
        random_seed: Some(1),
        fields: vec!["id".into()],
        ..crate::fixture::options::query_options("2026-10-07T12:00:00Z", "UTC", 0, &["test"])
    };
    let program =
        crate::query::compile("sessions where started:2026-10-07T10:00", &options).unwrap();
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let rows = reader.query_rows(&program).unwrap();
    assert_eq!(
        rows.iter()
            .map(|row| row["id"].as_str().unwrap())
            .collect::<Vec<_>>(),
        ["test:first"]
    );
}
