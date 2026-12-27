use super::*;

const GB: u64 = 1_000_000_000;

fn since() -> polylogue_model::Timestamp {
    polylogue_model::Timestamp::from_unix_ms(1_792_332_000_000).unwrap()
}

fn busy(reading: f64, parsing: f64, writing: f64) -> Busy {
    Busy {
        reading,
        parsing,
        writing,
    }
}

/// An hour for 100 GB: the first half of the bytes in 10 minutes, the rest
/// in 40, then 10 minutes of finishing.
fn uneven() -> Fill {
    Fill {
        seconds: 3600.,
        bytes: 100 * GB,
        reached: (1..=100)
            .map(|n| {
                if n <= 50 {
                    12. * f64::from(n)
                } else {
                    600. + 48. * f64::from(n - 50)
                }
            })
            .collect(),
    }
}

#[test]
fn a_fill_as_fast_as_the_last_one_is_no_miss_however_uneven() {
    let last = uneven();
    let mut fill = Measured::new(0, 100 * GB, Busy::default());
    for (seconds, parsed) in [(240., 20), (600., 50), (1560., 70), (3000., 100)] {
        fill.look(seconds, parsed * GB, 100 * GB);
        assert_eq!(fill.projected(Some(&last)), Some(3600.));
        assert_eq!(fill.judge(since(), Some(&last), Busy::default()), None);
    }
    // Finishing takes its ten minutes after the last byte is parsed.
    let kept = fill.finished(3600.).unwrap();
    assert_eq!((kept.seconds, kept.bytes), (3600., 100 * GB));
    assert_eq!(kept.seconds_at(0.2), Some(240.));
}

#[test]
fn a_miss_is_told_within_minutes_with_the_stage_that_limits_it() {
    let last = uneven();
    let mut fill = Measured::new(0, 100 * GB, busy(5., 5., 5.));
    // Half as fast as the last one: 5 GB took it a minute.
    fill.look(60., 5 * GB / 2, 100 * GB);
    assert_eq!(fill.judge(since(), Some(&last), Busy::default()), None);
    fill.look(150., 25 * GB / 4, 100 * GB);
    let slow = fill
        .judge(since(), Some(&last), busy(20., 35., 140.))
        .unwrap();
    assert_eq!(slow.projected_seconds, 7200);
    assert_eq!(slow.last_seconds, Some(3600));
    assert_eq!(
        slow.words(),
        "about 2 h 0 min, against a target of 1 h 0 min and 1 h 0 min last time; \
         limited by writing to the database, busy 90% of the time"
    );
    // Told, it stays until the fill is back within the hour.
    fill.look(1200., 100 * GB * 55 / 100, 100 * GB);
    assert!(
        fill.judge(since(), Some(&last), busy(500., 600., 700.))
            .is_some_and(|slow| slow.limited_by == FillStage::Parsing && slow.busy_percent == 90)
    );
}

#[test]
fn without_an_earlier_fill_the_rest_is_taken_at_the_speed_so_far() {
    let mut fill = Measured::new(0, 100 * GB, Busy::default());
    fill.look(180., 6 * GB, 100 * GB);
    assert_eq!(fill.projected(None), Some(3000.));
    assert_eq!(fill.judge(since(), None, Busy::default()), None);
    fill.look(360., 6 * GB, 100 * GB);
    let slow = fill.judge(since(), None, Busy::default()).unwrap();
    assert_eq!((slow.projected_seconds, slow.last_seconds), (6000, None));
}

/// The bytes the serving index took in first are parsed again in the index
/// beside it, whose own speed counts. The time before it counts too.
#[test]
fn an_index_begun_beside_the_serving_one_is_measured_from_its_start() {
    let mut fill = Measured::new(0, 100 * GB, Busy::default());
    fill.look(150., 2 * GB, 100 * GB);
    fill.begin_index(150., 0, 100 * GB, Busy::default());
    fill.look(210., 2 * GB, 100 * GB);
    assert_eq!(fill.projected(None), None);
    fill.look(350., 10 * GB, 100 * GB);
    assert_eq!(fill.projected(None), Some(2150.));
    assert!(fill.finished(2150.).is_some());
}

/// One gone on with after a restart was not timed from its beginning, nor
/// was one that fell back to an index already partly filled.
#[test]
fn a_fill_not_seen_from_empty_is_not_kept() {
    let resumed = Measured::new(40 * GB, 100 * GB, Busy::default());
    assert!(resumed.finished(1000.).is_none());
    let mut fell_back = Measured::new(0, 100 * GB, Busy::default());
    fell_back.begin_index(500., 30 * GB, 100 * GB, Busy::default());
    assert!(fell_back.finished(1000.).is_none());
}
