use super::*;
fn day(zone: &str, start: &str) -> DaySetting {
    DaySetting::new(
        jiff::tz::TimeZone::get(zone).unwrap(),
        start.parse().unwrap(),
    )
    .unwrap()
}
#[test]
fn shared_boundaries_preserve_dst_fold_and_fractional_day_start() {
    let at = |text: &str| text.parse::<Timestamp>().unwrap().as_millisecond();
    let los_angeles = day("America/Los_Angeles", "06:00:01.000000001");
    // The day starts at 14:00:01.000000001Z, so its first whole millisecond is .001.
    assert_eq!(
        day_label(&los_angeles, at("2026-03-07T14:00:01.000Z")).unwrap(),
        "2026-03-06"
    );
    assert_eq!(
        day_label(&los_angeles, at("2026-03-07T14:00:01.001Z")).unwrap(),
        "2026-03-07"
    );
    // The 23-hour day after the spring change ends at 13:00:01.000000001Z.
    assert_eq!(
        day_label(&los_angeles, at("2026-03-08T13:00:01.000Z")).unwrap(),
        "2026-03-07"
    );
    assert_eq!(
        day_label(&los_angeles, at("2026-03-08T13:00:01.001Z")).unwrap(),
        "2026-03-08"
    );
    // A start inside the autumn fold is its first occurrence.
    let fold = day("Europe/Warsaw", "02:30:01");
    assert_eq!(
        day_label(&fold, at("2026-10-25T00:30:00.999Z")).unwrap(),
        "2026-10-24"
    );
    assert_eq!(
        day_label(&fold, at("2026-10-25T00:30:01Z")).unwrap(),
        "2026-10-25"
    );
}

#[test]
fn logical_week_and_month_labels_use_the_same_shared_day() {
    let warsaw = day("Europe/Warsaw", "04:00:00");
    let instant = "2026-10-05T23:30:00Z"
        .parse::<Timestamp>()
        .unwrap()
        .as_millisecond();
    assert_eq!(day_label(&warsaw, instant).unwrap(), "2026-10-05");
    assert_eq!(week_label(&warsaw, instant).unwrap(), "2026-W41");
    assert_eq!(month_label(&warsaw, instant).unwrap(), "2026-10");
}

#[test]
fn calendar_sql_daily_series_and_pooled_reads_agree_at_fractional_dst_boundaries() {
    use crate::fixture::writer::{WriterArchive, message_in};
    let mut fixture = WriterArchive::new();
    let messages = [
        ("before", "2026-03-07T14:00:01.000Z"),
        ("first", "2026-03-07T14:00:01.001Z"),
        ("last", "2026-03-08T13:00:01.000Z"),
        ("after", "2026-03-08T13:00:01.001Z"),
    ]
    .into_iter()
    .map(|(id, at)| {
        message_in(
            "codex:calendar",
            &format!("codex:calendar-{id}"),
            polylogue_model::Role::User,
            at.parse::<Timestamp>().unwrap().as_millisecond(),
            vec![polylogue_model::Block::Text {
                text: "a prompt".into(),
            }],
        )
    })
    .collect();
    fixture.write_session(
        polylogue_model::Session::new(
            polylogue_model::SessionId::parse("codex:calendar").unwrap(),
            polylogue_model::SessionKind::Main,
        ),
        messages,
    );
    let clock = query_language::time::Clock::new(
        "2026-03-09T00:00:00Z".parse().unwrap(),
        day("America/Los_Angeles", "06:00:01.000000001"),
    );
    let pool = fixture.reads().unwrap();
    {
        let reader = pool.reader().unwrap();
        let series = crate::measure::daily::daily(
            &reader,
            &crate::measure::Selection::default(),
            "prompts",
            &clock.day,
        )
        .unwrap();
        assert_eq!(
            series.days,
            vec![
                ("2026-03-06".into(), 1),
                ("2026-03-07".into(), 2),
                ("2026-03-08".into(), 1)
            ]
        );
        let rhythm = crate::measure::daily::rhythm(
            &reader,
            &crate::measure::Selection::default(),
            &clock.day,
        )
        .unwrap();
        assert_eq!(rhythm.prompts, 4);
        // Friday's logical day, Saturday's clock hour.
        let mut grid = [[0u64; 24]; 7];
        grid[4][6] = 1;
        grid[5][6] = 2;
        grid[6][6] = 1;
        assert_eq!(rhythm.grid, grid);
        reader.with_clock(&clock, || {
            assert_eq!(
                reader
                    .query(
                        "SELECT pl_day(?1) AS day",
                        &[crate::SqlValue::Int(
                            "2026-03-08T13:00:01.000Z"
                                .parse::<Timestamp>()
                                .unwrap()
                                .as_millisecond()
                        )]
                    )
                    .unwrap()[0]["day"],
                "2026-03-07"
            )
        });
    }
    let reader = pool.reader().unwrap();
    // An idle connection retains the SQL function, never a prior user's
    // clock, including when the previous operation unwound.
    let instant = "2026-03-08T13:00:01.000Z"
        .parse::<Timestamp>()
        .unwrap()
        .as_millisecond();
    let read_day = || reader.query("SELECT pl_day(?1) AS day", &[crate::SqlValue::Int(instant)]);
    assert!(read_day().is_err());
    let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        reader.with_clock(&clock, || {
            assert_eq!(read_day().unwrap()[0]["day"], "2026-03-07");
            panic!("synthetic cancellation");
        })
    }));
    assert!(panic.is_err());
    assert!(read_day().is_err());
    let utc = query_language::time::Clock::new(clock.now, day("UTC", "00:00:00"));
    reader.with_clock(&utc, || {
        assert_eq!(read_day().unwrap()[0]["day"], "2026-03-08");
    });
}

#[test]
fn a_skipped_start_uses_the_first_valid_instant_and_a_skipped_date_is_empty() {
    let gap = day("Europe/Warsaw", "02:30:01");
    assert_eq!(
        day_label(
            &gap,
            "2026-03-29T00:59:59.999Z"
                .parse::<Timestamp>()
                .unwrap()
                .as_millisecond()
        )
        .unwrap(),
        "2026-03-28"
    );
    assert_eq!(
        day_label(
            &gap,
            "2026-03-29T01:00:00Z"
                .parse::<Timestamp>()
                .unwrap()
                .as_millisecond()
        )
        .unwrap(),
        "2026-03-29"
    );
    let apia = day("Pacific/Apia", "04:00:00");
    assert_eq!(
        day_label(
            &apia,
            "2011-12-30T12:00:00Z"
                .parse::<Timestamp>()
                .unwrap()
                .as_millisecond()
        )
        .unwrap(),
        "2011-12-29"
    );
}

#[test]
fn calendar_labels_keep_iso_years_before_the_common_era() {
    let day = day("UTC", "00:00:00");
    let at = "-000400-02-29T12:00:00Z"
        .parse::<Timestamp>()
        .unwrap()
        .as_millisecond();
    assert_eq!(day_label(&day, at).unwrap(), "-0400-02-29");
    assert_eq!(month_label(&day, at).unwrap(), "-0400-02");
    // Gregorian weekdays repeat every 400 years: this is the Tuesday of ISO week 9.
    assert_eq!(week_label(&day, at).unwrap(), "-0400-W09");
}

#[test]
fn month_labels_follow_the_logical_day_across_a_clock_change() {
    let warsaw = day("Europe/Warsaw", "04:00:00");
    let at = |text: &str| text.parse::<Timestamp>().unwrap().as_millisecond();
    assert_eq!(
        month_label(&warsaw, at("2026-10-01T01:59:59.999Z")).unwrap(),
        "2026-09"
    );
    assert_eq!(
        month_label(&warsaw, at("2026-10-01T02:00:00Z")).unwrap(),
        "2026-10"
    );
    // 02:30Z on 1 November is 03:30 local, before the 04:00 day start.
    assert_eq!(
        month_label(&warsaw, at("2026-11-01T02:30:00Z")).unwrap(),
        "2026-10"
    );
    assert_eq!(
        month_label(&warsaw, at("2026-11-01T03:00:00Z")).unwrap(),
        "2026-11"
    );
}

/// Hourly instants through March 2026 in Los Angeles with a day starting at
/// 06:00:01: the 23-hour day of the spring change (02:00 on 2026-03-08, inside logical day 03-07) and the day
/// start away from midnight give known counts, and the remembered day agrees
/// with the uncached walk in time order, in reverse, and when another
/// setting interleaves.
#[test]
fn remembered_day_matches_the_walk_across_dst_and_a_late_day_start() {
    let los_angeles = day("America/Los_Angeles", "06:00:01");
    let warsaw = day("Europe/Warsaw", "04:00:00");
    let first = "2026-03-01T00:00:00Z".parse::<Timestamp>().unwrap();
    let hours = (0..31 * 24)
        .map(|h| first.as_millisecond() + h * 3_600_000)
        .collect::<Vec<_>>();
    let mut counts = std::collections::BTreeMap::<Date, usize>::new();
    for &ms in &hours {
        let found = date(&los_angeles, ms).unwrap();
        assert_eq!(
            found,
            los_angeles
                .logical_day(Timestamp::from_millisecond(ms).unwrap())
                .unwrap()
        );
        *counts.entry(found).or_default() += 1;
        assert_eq!(
            date(&warsaw, ms).unwrap(),
            warsaw
                .logical_day(Timestamp::from_millisecond(ms).unwrap())
                .unwrap()
        );
    }
    for &ms in hours.iter().rev() {
        assert_eq!(
            date(&los_angeles, ms).unwrap(),
            los_angeles
                .logical_day(Timestamp::from_millisecond(ms).unwrap())
                .unwrap()
        );
    }
    let on = |text: &str| counts[&text.parse::<Date>().unwrap()];
    // 2026-03-01T00Z is 2026-02-28 16:00 PST, before 06:00:01 on 03-01, so
    // the first 14 hours (through 13:00Z) belong to February 28.
    assert_eq!(on("2026-02-28"), 15);
    assert_eq!(on("2026-03-01"), 24);
    // The logical day holding the spring change (02:00 on 03-08) is 03-07:
    // 14:00:01Z on 03-07 to 13:00:01Z on 03-08.
    assert_eq!(on("2026-03-07"), 23);
    assert_eq!(on("2026-03-08"), 24);
    assert_eq!(counts.values().sum::<usize>(), 31 * 24);
    // The month ends at 2026-03-31T23:00Z, 16:00 PDT on 03-31.
    assert_eq!(on("2026-03-31"), 10);
}

/// Times the remembered day against the uncached walk over a month of
/// minute-spaced instants. Run with `--ignored --nocapture`.
#[test]
#[ignore = "measurement"]
fn remembered_day_cost() {
    let setting = day("America/Los_Angeles", "06:00:01");
    let first = "2026-03-01T00:00:00Z".parse::<Timestamp>().unwrap();
    let instants = (0..31 * 24 * 60 * 3)
        .map(|n| first.as_millisecond() + n * 20_000)
        .collect::<Vec<_>>();
    let started = std::time::Instant::now();
    let walked = instants
        .iter()
        .map(|&ms| {
            setting
                .logical_day(Timestamp::from_millisecond(ms).unwrap())
                .unwrap()
        })
        .collect::<Vec<_>>();
    let walk = started.elapsed();
    let started = std::time::Instant::now();
    let remembered = instants
        .iter()
        .map(|&ms| date(&setting, ms).unwrap())
        .collect::<Vec<_>>();
    let cached = started.elapsed();
    assert_eq!(walked, remembered);
    eprintln!(
        "{} instants: logical_day {walk:?}, date {cached:?}",
        instants.len()
    );
}
