use super::*;

#[test]
fn a_level_shift_is_found_and_noise_is_not() {
    let mut xs: Vec<f64> = (0..20).map(|i| 10.0 + (i % 3) as f64).collect();
    xs.extend((0..20).map(|i| 50.0 + (i % 3) as f64));
    assert_eq!(changepoints(&xs, 7), vec![20]);
    let flat: Vec<f64> = (0..40).map(|i| 10.0 + (i % 3) as f64).collect();
    assert!(changepoints(&flat, 7).is_empty());
}

/// The daily series and the rhythm read the measure populations: a message
/// marked as a duplicate copy is neither a prompt, a failed call nor a
/// second response's tokens, and a root with its continuation is one
/// logical session (docs/measures.md, populations and the default unit).
#[test]
fn daily_series_and_rhythm_count_shown_rows_and_logical_sessions() {
    use crate::fixture::writer::{WriterArchive, bash, link, message_in, prose};
    use polylogue_model::{LinkKind, Role, Usage};
    const DAY: i64 = 86_400_000;
    const T0: i64 = 1_790_000_000_000;
    let response = |id: &str, at: i64| {
        let mut message = message_in("claude-code:p", id, Role::Assistant, at, vec![]);
        message.model = Some("claude-opus-5-5".into());
        message.usage = Usage {
            input: Some(10),
            cached_input: Some(0),
            cache_write: Some(0),
            output: Some(5),
            reasoning: Some(0),
            ..Usage::default()
        };
        message
    };
    let mut w = WriterArchive::new();
    let mut p = prose("p", 0, T0, "first prompt");
    p.extend(prose("p", 1, T0 + 1, "first prompt"));
    p.push(response("claude-code:p-a0", T0 + 2));
    p.push(response("claude-code:p-a1", T0 + 3));
    p.extend(bash("p", 0, T0 + 2 * DAY, "false", false, "failed"));
    p.extend(bash("p", 1, T0 + 2 * DAY + 2, "false", false, "failed"));
    w.write("p", p);
    w.links.push(link(
        LinkKind::Continuation,
        "claude-code:p",
        "claude-code:c",
    ));
    w.write("c", prose("c", 0, T0 + 4, "continued"));
    w.writer.stop();
    crate::archive::open_write(&w.archive.index_db(), 64)
        .unwrap()
        .execute_batch(
            "UPDATE message SET duplicate_of='claude-code:p-p0',duplicate_reason='capture' WHERE id='claude-code:p-p1';
             UPDATE message SET duplicate_of='claude-code:p-a0',duplicate_reason='capture' WHERE id='claude-code:p-a1';
             UPDATE message SET duplicate_of='claude-code:p-c0',duplicate_reason='capture' WHERE id='claude-code:p-c1';",
        )
        .unwrap();
    let pool = w.reads().unwrap();
    let r = pool.reader().unwrap();
    let utc = DaySetting::new(jiff::tz::TimeZone::UTC, jiff::civil::time(0, 0, 0, 0)).unwrap();
    let selection = Selection::default();
    let first = |metric: &str| daily(&r, &selection, metric, &utc).unwrap().days[0].1;
    let last = |metric: &str| {
        let series = daily(&r, &selection, metric, &utc).unwrap();
        series.days.last().unwrap().1
    };
    assert_eq!(first("prompts"), 2, "the duplicate prompt is not counted");
    assert_eq!(first("sessions"), 1, "a continuation joins its root");
    assert_eq!(first("physical_sessions"), 2);
    assert_eq!(first("tokens"), 15, "the duplicate response is not counted");
    assert_eq!(
        last("tool_errors"),
        1,
        "the duplicate failed call is not counted"
    );
    let rhythm = rhythm(&r, &selection, &utc).unwrap();
    let prompts: i64 = daily(&r, &selection, "prompts", &utc)
        .unwrap()
        .days
        .iter()
        .map(|day| day.1)
        .sum();
    assert_eq!(
        rhythm.prompts, prompts as u64,
        "the rhythm counts the same prompts"
    );
    assert_eq!(rhythm.grid.iter().flatten().sum::<u64>(), rhythm.prompts);
}
