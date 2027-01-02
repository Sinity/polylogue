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

#[test]
fn daily_session_spans_prove_only_occupied_days_in_the_window() {
    use crate::fixture::writer::{WriterArchive, prose};
    let at = |instant: &str| instant.parse::<jiff::Timestamp>().unwrap().as_millisecond();
    let warsaw = DaySetting::new(
        jiff::tz::TimeZone::get("Europe/Warsaw").unwrap(),
        jiff::civil::time(4, 0, 0, 0),
    )
    .unwrap();
    // At the autumn change of clock, the day ending here lasted 25 hours.
    let boundary = at("2026-10-25T03:00:00Z");
    let start = at("2026-10-24T02:00:00Z");
    let mut w = WriterArchive::new();
    let messages = (0..512)
        .flat_map(|i| prose("dense", i, start + i64::from(i), "here"))
        .chain(prose("dense", 512, boundary, "next day"))
        .collect();
    w.write("dense", messages);
    let mut sparse = prose("sparse", 0, start, "first");
    sparse.extend(prose("sparse", 1, boundary + 86_400_000, "third"));
    w.write("sparse", sparse);
    // The middle day's first instant is a real observation in this session.
    let mut three = prose("three", 0, start, "first");
    three.extend(prose("three", 1, boundary, "middle"));
    three.extend(
        (2..514).flat_map(|i| prose("three", i, boundary + 86_400_000 + i64::from(i), "third")),
    );
    w.write("three", three);
    w.writer.summarize().unwrap();
    w.writer.stop();
    let pool = w.reads().unwrap();
    let run = |selection: &Selection<'_>| {
        let r = pool.reader().unwrap();
        crate::fixture::steps(r.conn().unwrap(), |_| {
            daily(&r, selection, "sessions", &warsaw).unwrap()
        })
    };
    let mut all = Selection::default().for_origin("claude-code");
    all.since = Some(at("2026-06-01T00:00:00Z"));
    let expected = vec![
        ("2026-10-24".into(), 3),
        ("2026-10-25".into(), 2),
        ("2026-10-26".into(), 2),
    ];
    let (summarized, fast) = run(&all);
    assert_eq!(summarized.days, expected);
    let mut window = Selection::one(w.session_pk("claude-code:dense"));
    window.since = Some(start + 1);
    window.until = Some(boundary);
    let (inner, inner_steps) = run(&window);
    assert_eq!(inner.days, [("2026-10-24".into(), 1)]);
    // No endpoint proves this single day. An earlier message on the
    // same day, or one at the exclusive end, must not be its witness.
    window.since = Some(start + 10_000);
    assert!(run(&window).0.days.is_empty());
    window.since = Some(boundary);
    assert!(run(&window).0.days.is_empty());
    window.until = None;
    assert_eq!(run(&window).0.days, [("2026-10-25".into(), 1)]);
    window.since = Some(boundary + 1);
    assert!(run(&window).0.days.is_empty());
    window.since = Some(start);
    window.until = Some(boundary);
    let (clipped, clipped_steps) = run(&window);
    assert_eq!(clipped.days, [("2026-10-24".into(), 1)]);
    let db = crate::archive::open_write(&w.archive.index_db(), 64).unwrap();
    // Move one ordering hint off the true middle day and a different
    // session's hint into its gap. Neither can change which days count.
    let three = Selection::one(w.session_pk("claude-code:three"));
    let (observed, seeks) = run(&three);
    for (name, recorded, ordered) in [("three", boundary, start), ("sparse", start, boundary)] {
        db.execute(
            "UPDATE message SET session_order=?1 WHERE session_pk=?2 AND at=?3",
            rusqlite::params![
                polylogue_model::session_order::message_order(Some(ordered), "hint", 0, 0),
                w.session_pk(&format!("claude-code:{name}")),
                recorded
            ],
        )
        .unwrap();
    }
    let (reordered, scan) = run(&three);
    assert_eq!(observed, reordered);
    assert!(seeks * 4 < scan, "{seeks} vs {scan}");
    assert_eq!(run(&all).0, summarized);
    // Make the bounded plan prefer the one missing day. The session
    // estimate is only a cost hint, so the small fixture suffices.
    let three_pk = w.session_pk("claude-code:three");
    let sparse_pk = w.session_pk("claude-code:sparse");
    db.execute(
        "UPDATE session SET message_count=20000 WHERE pk IN (?1,?2)",
        [three_pk, sparse_pk],
    )
    .unwrap();
    // Two sessions share an order key. Only one of the corresponding
    // messages actually belongs to the middle day.
    db.execute(
        "UPDATE message SET session_order=(
            SELECT session_order FROM message WHERE session_pk=?1 AND at=?2)
         WHERE session_pk=?3 AND at=?4",
        [three_pk, boundary, sparse_pk, start],
    )
    .unwrap();
    let mut bounded = Selection::one(three_pk);
    bounded.since = Some(start);
    bounded.until = Some(boundary + 2 * 86_400_000);
    let (shifted, indexed) = run(&bounded);
    assert_eq!(shifted, observed);
    eprintln!("single missing day {indexed} steps, direct {scan}");
    assert!(indexed * 2 < scan);
    let mut gap = Selection::one(sparse_pk);
    gap.since = bounded.since;
    gap.until = bounded.until;
    assert_eq!(run(&gap).0.days[1].1, 0);
    bounded.since = Some(boundary + 1);
    bounded.until = Some(boundary + 86_400_000);
    assert!(run(&bounded).0.days.is_empty());
    bounded.since = Some(boundary);
    for marker in ["on_active_path=0", "duplicate_of='copy'"] {
        db.execute(
            &format!("UPDATE message SET {marker} WHERE session_pk=?1 AND at=?2"),
            [three_pk, boundary],
        )
        .unwrap();
        assert!(run(&bounded).0.days.is_empty());
        db.execute(
            "UPDATE message SET on_active_path=NULL,duplicate_of=NULL WHERE session_pk=?1 AND at=?2",
            [three_pk, boundary],
        ).unwrap();
    }
    assert_eq!(run(&bounded).0.days, [("2026-10-25".into(), 1)]);
    // A conservative end can reach the next day without any message
    // starting there. The lower bound still witnesses the first day.
    db.execute(
        "UPDATE session_field_count SET field='own_window',value=json_array(?1,?2)
                WHERE field='own_span' AND session_pk=?3",
        rusqlite::params![
            start,
            boundary + 86_400_000,
            w.session_pk("claude-code:dense")
        ],
    )
    .unwrap();
    let (bounded, bounded_steps) = run(&window);
    assert_eq!(bounded, clipped);
    let dense = Selection::one(w.session_pk("claude-code:dense"));
    assert_eq!(
        run(&dense).0.days,
        [("2026-10-24".into(), 1), ("2026-10-25".into(), 1)]
    );
    db.execute_batch(
        "INSERT INTO summary_pending(session_pk,from_order) SELECT pk,X'' FROM session;
         UPDATE session SET last_active_at=CASE WHEN pk%2=0 THEN 0 END,
             last_active_precision=CASE WHEN pk%2=0 THEN 'instant' END, last_active_until=NULL",
    )
    .unwrap();
    let (raw, raw_steps) = run(&window);
    assert_eq!(raw, clipped);
    assert!(clipped_steps.max(bounded_steps) * 4 < raw_steps);
    let mut both = window.clone();
    both.since = Some(start + 1);
    let (inner_raw, inner_raw_steps) = run(&both);
    assert_eq!(inner_raw, inner);
    assert!(inner_steps * 4 < inner_raw_steps);
    eprintln!("clipped on both sides {inner_steps} vs raw {inner_raw_steps}");
    let (direct, fallback) = run(&all);
    assert_eq!(direct, summarized);
    eprintln!("daily sessions: current {fast} steps, pending {fallback}");
    assert!(fast * 4 < fallback, "{fast} vs {fallback}");
    db.execute_batch(
        "DELETE FROM summary_pending;
        UPDATE summary_state SET version='old' WHERE name='inputs'",
    )
    .unwrap();
    assert_eq!(run(&window).0, clipped);
    db.execute_batch(
        "UPDATE summary_state SET version='old' WHERE name='values';
        UPDATE session_field_count SET value='[0,0]' WHERE field='own_span'",
    )
    .unwrap();
    assert_eq!(run(&all).0, direct);
}

#[test]
fn bounded_daily_fallback_intersects_only_a_small_recorded_window() {
    use crate::fixture::writer::{WriterArchive, prose};
    const DAY: i64 = 86_400_000;
    let start = "2026-11-20T00:00:00Z"
        .parse::<jiff::Timestamp>()
        .unwrap()
        .as_millisecond();
    let utc = DaySetting::new(jiff::tz::TimeZone::UTC, jiff::civil::time(0, 0, 0, 0)).unwrap();
    let mut w = WriterArchive::new();
    let messages = (0..2048)
        .flat_map(|i| {
            let at = if i < 3 {
                start + i64::from(i) * DAY
            } else {
                start + 7 * DAY + i64::from(i - 3)
            };
            prose("long", i, at, "message")
        })
        .collect();
    w.write("long", messages);
    w.writer.summarize().unwrap();
    w.writer.stop();
    let pk = w.session_pk("claude-code:long");
    let db = crate::archive::open_write(&w.archive.index_db(), 64).unwrap();
    // Pending counts may be out of date. The only shown message in
    // the first week has an order hint outside that week.
    db.execute_batch(
        "INSERT INTO summary_pending(session_pk,from_order) SELECT pk,X'' FROM session;
         UPDATE session SET message_count=1000000;
         UPDATE message SET attrs_json=json_object('detail',hex(zeroblob(192)));
         UPDATE message SET on_active_path=0 WHERE id='claude-code:long-p1';
         UPDATE message SET duplicate_of='claude-code:long-p0',duplicate_reason='capture'
           WHERE id='claude-code:long-p2';",
    )
    .unwrap();
    db.execute(
        "UPDATE message SET session_order=?1 WHERE id='claude-code:long-p0'",
        [polylogue_model::session_order::message_order(
            Some(start - DAY),
            "early",
            0,
            0,
        )],
    )
    .unwrap();
    let run = |days| {
        let pool = w.reads().unwrap();
        let reader = pool.reader().unwrap();
        let mut selection = Selection::one(pk);
        selection.since = Some(start);
        selection.until = Some(start + days * DAY);
        reader.take_page_reads().unwrap();
        let (series, steps) = crate::fixture::steps(reader.conn().unwrap(), |_| {
            daily(&reader, &selection, "sessions", &utc).unwrap()
        });
        (series, steps, reader.take_page_reads().unwrap())
    };
    let sparse = run(7_i64);
    let dense = run(8_i64);
    assert_eq!(sparse.0.days, [("2026-11-20".into(), 1)]);
    assert_eq!(dense.0.days.last(), Some(&("2026-11-27".into(), 1)));
    // A missing estimate keeps the direct path on the same population.
    db.execute_batch("UPDATE session SET message_count=NULL")
        .unwrap();
    for (days, (answer, steps, pages)) in [(7, sparse), (8, dense)] {
        let (raw, direct, reads) = run(days);
        assert_eq!(answer, raw);
        eprintln!(
            "{days} days direct {direct} steps/{reads} pages, planned {steps} steps/{pages} pages"
        );
        if days == 7 {
            assert!(pages * 2 < reads, "{pages} vs {reads}");
        } else {
            assert!(steps * 2 < direct * 3, "{steps} vs {direct}");
        }
    }
}

#[test]
fn a_selected_continuation_can_witness_a_gap_only_for_its_logical_session() {
    use crate::fixture::writer::{WriterArchive, link, prose};
    use polylogue_model::LinkKind;
    const DAY: i64 = 86_400_000;
    let utc = DaySetting::new(jiff::tz::TimeZone::UTC, jiff::civil::time(0, 0, 0, 0)).unwrap();
    let mut w = WriterArchive::new();
    let mut root = prose("root", 0, 0, "day one");
    root.extend((1..1024).flat_map(|i| prose("root", i, 2 * DAY + i64::from(i), "day three")));
    w.write("root", root);
    w.links.push(link(
        LinkKind::Continuation,
        "claude-code:root",
        "claude-code:next",
    ));
    let mut next = prose("next", 0, DAY, "day two");
    next.extend(prose("next", 1, 2 * DAY, "day three"));
    w.write("next", next);
    w.writer.summarize().unwrap();
    w.writer.stop();
    let pk = w.session_pk("claude-code:root");
    let run = |selection: &Selection<'_>, metric| {
        let pool = w.reads().unwrap();
        let reader = pool.reader().unwrap();
        reader.take_page_reads().unwrap();
        let (series, steps) = crate::fixture::steps(reader.conn().unwrap(), |_| {
            daily(&reader, selection, metric, &utc).unwrap()
        });
        let counts: Vec<_> = series.days.into_iter().map(|(_, count)| count).collect();
        (counts, steps, reader.take_page_reads().unwrap())
    };
    let all = Selection::default();
    let (logical, fast, pages) = run(&all, "sessions");
    assert_eq!(logical, [1, 1, 1]);
    assert_eq!(run(&all, "physical_sessions").0, [1, 1, 2]);
    assert_eq!(run(&Selection::one(pk), "sessions").0, [1, 0, 1]);
    // The pending root no longer has a trusted range. It must still be
    // read, even when the other part has a current summary.
    let db = crate::archive::open_write(&w.archive.index_db(), 64).unwrap();
    db.execute(
        "INSERT INTO summary_pending(session_pk,from_order) VALUES (?1,X'')",
        [pk],
    )
    .unwrap();
    let (raw, direct, reads) = run(&all, "sessions");
    assert_eq!(raw, logical);
    eprintln!("shared day witnesses {fast} steps/{pages} pages, raw {direct} steps/{reads} pages");
    assert!(fast * 4 < direct && pages < reads);
}

#[test]
fn one_recorded_day_can_resolve_multiple_parts_with_displaced_order_keys() {
    use crate::fixture::writer::{WriterArchive, link, prose};
    use polylogue_model::{LinkKind, session_order::message_order};
    const DAY: i64 = 86_400_000;
    let utc = DaySetting::new(jiff::tz::TimeZone::UTC, jiff::civil::time(0, 0, 0, 0)).unwrap();
    let mut w = WriterArchive::new();
    for name in ["root", "next"] {
        let mut part = prose(name, 0, 0, "start");
        if name == "next" {
            part.extend(prose(name, 1, DAY + 2000, "middle"));
        }
        part.extend(prose(name, 2, 2 * DAY, "end"));
        w.write(name, part);
    }
    w.links.push(link(
        LinkKind::Continuation,
        "claude-code:root",
        "claude-code:next",
    ));
    let other = (0..1025)
        .flat_map(|i| prose("other", i, DAY + i64::from(i), "other"))
        .collect();
    w.write("other", other);
    w.writer.summarize().unwrap();
    w.writer.stop();
    let db = crate::archive::open_write(&w.archive.index_db(), 64).unwrap();
    db.execute_batch("UPDATE session SET message_count=20000")
        .unwrap();
    db.execute(
        "UPDATE message SET session_order=?1 WHERE id='claude-code:next-p1'",
        [message_order(Some(0), "shift", 0, 0)],
    )
    .unwrap();
    let run = |metric| {
        let pool = w.reads().unwrap();
        let reader = pool.reader().unwrap();
        let selection = Selection {
            since: Some(0),
            until: Some(3 * DAY),
            ..Selection::default()
        };
        let (series, steps) = crate::fixture::steps(reader.conn().unwrap(), |_| {
            daily(&reader, &selection, metric, &utc).unwrap()
        });
        (
            series.days.into_iter().map(|(_, n)| n).collect::<Vec<_>>(),
            steps,
        )
    };
    assert_eq!(run("sessions").0, [1, 2, 1]);
    assert_eq!(run("physical_sessions").0, [2, 2, 2]);
    db.execute_batch("UPDATE message SET on_active_path=0 WHERE id='claude-code:next-p1'")
        .unwrap();
    // The unrelated session still contributes, but neither selected
    // part has a shown message on the middle day.
    let (logical, shared) = run("sessions");
    let (physical, separate) = run("physical_sessions");
    assert_eq!(logical, [1, 1, 1]);
    assert_eq!(physical, [2, 1, 2]);
    assert!(shared < separate, "shared {shared} vs separate {separate}");
    // More displaced keys than the probe can check. A hit beyond
    // the cap must still be found by the fallback.
    db.execute(
        "UPDATE message SET session_order=?1 WHERE session_pk=?2",
        rusqlite::params![
            message_order(None, "unknown", 0, 0),
            w.session_pk("claude-code:other")
        ],
    )
    .unwrap();
    db.execute_batch("UPDATE message SET on_active_path=NULL WHERE id='claude-code:next-p1'")
        .unwrap();
    assert_eq!(run("sessions").0, [1, 2, 1]);
}
