//! Day bounds in the logical day of the request's clock.
use super::*;

#[test]
fn until_date_uses_logical_day_end_and_until_instant_covers_its_precision_unit() {
    let mut fixture = WriterArchive::new();
    let session = "claude-code:time-bounds";
    // This configured logical day crosses Warsaw's autumn clock change.
    let messages = [
        ("before", "2026-10-24T01:59:59Z"),
        ("start", "2026-10-24T02:00:00Z"),
        ("inside", "2026-10-24T12:00:00Z"),
        ("last", "2026-10-25T02:59:59Z"),
        ("end", "2026-10-25T03:00:00Z"),
    ]
    .into_iter()
    .map(|(id, timestamp)| {
        msg(
            session,
            &format!("claude-code:{id}"),
            Role::User,
            "a prompt",
            Some(
                timestamp
                    .parse::<jiff::Timestamp>()
                    .unwrap()
                    .as_millisecond(),
            ),
        )
    })
    .collect();
    fixture.write_session(
        polylogue_store::fixture::query_archives::session(session),
        messages,
    );
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    for (text, expected) in [
        (
            "messages where until:2026-10-24 | sort by at",
            vec!["before", "start", "inside", "last"],
        ),
        (
            "messages where at < 2026-10-24 | sort by at",
            vec!["before"],
        ),
        (
            "messages where until:2026-10-24T12:00:00Z | sort by at",
            vec!["before", "start", "inside"],
        ),
        (
            "messages where until:2026-10-24T12:00:00.000Z | sort by at",
            vec!["before", "start"],
        ),
        (
            "messages where since:2026-10-24 until:2026-10-24 | sort by at",
            vec!["start", "inside", "last"],
        ),
    ] {
        let mut request = ask(text);
        request.context = fixture_context(OCT1 + 7 * DAY, "Europe/Warsaw", 240);
        let answer = run(&reader, request).unwrap();
        let actual: Vec<&str> = answer["rows"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| {
                row["id"]
                    .as_str()
                    .unwrap()
                    .trim_start_matches("claude-code:")
            })
            .collect();
        assert_eq!(actual, expected, "{text}");
    }
}

#[test]
fn a_computed_time_compared_with_a_period_reads_the_whole_period() {
    const A: &str = "claude-code:computed-a";
    const B: &str = "claude-code:computed-b";
    // A's last message is at 13:00 on 1 October, B's on 2 October.
    let w = written(vec![
        (
            session(A),
            vec![msg(A, "claude-code:a1", Role::User, "a prompt", at(1, 13))],
        ),
        (
            session(B),
            vec![msg(B, "claude-code:b1", Role::User, "a prompt", at(2, 15))],
        ),
    ]);
    let last = "messages | group by session | agg max(at) as last";
    for (condition, expected) in [
        ("last = 2026-10-01", vec![A]),
        ("last != 2026-10-01", vec![B]),
        ("last <= 2026-10-01", vec![A]),
        ("last < 2026-10-02", vec![A]),
        ("last > 2026-10-01", vec![B]),
        ("last >= 2026-10-02", vec![B]),
        ("last between 2026-10-01 and 2026-10-01", vec![A]),
    ] {
        let text = format!("{last} | where {condition} | sort by session");
        let v = q(&w, &text);
        let sessions: Vec<&str> = v["rows"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| row["session"].as_str().unwrap())
            .collect();
        assert_eq!(sessions, expected, "{text}: {v}");
    }
}

#[test]
fn a_time_in_a_range_is_the_field_within_it() {
    const S: &str = "claude-code:time-in-range";
    // The request's clock is 8 October 12:00.
    let w = written(vec![(
        session(S),
        vec![
            msg(S, "claude-code:first", Role::User, "a prompt", at(1, 13)),
            msg(S, "claude-code:recent", Role::User, "a prompt", at(8, 10)),
        ],
    )]);
    let texts = |text: &str| -> Vec<String> {
        q(&w, text)["rows"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| short(row["id"].as_str().unwrap()))
            .collect()
    };
    assert_eq!(
        texts("messages where at in last 2d"),
        texts("messages where at:\"last 2d\"")
    );
    assert_eq!(texts("messages where at in last 2d").len(), 1);
    assert_eq!(
        texts("messages where at in 2026-10-01"),
        texts("messages where at:2026-10-01")
    );
    assert_eq!(texts("messages where at in 2026-10-01").len(), 1);
    // The correction offered for a bare duration runs and means the range.
    let f = run_q(&w, ask("messages where at > 2d")).unwrap_err();
    let suggestion = crate::protocol::suggestion_text(&f).expect("a correction");
    assert_eq!(texts(&suggestion), texts("messages where at in last 2d"));
    // A bare duration is no instant to match either.
    for text in ["messages where at:2d", "messages where at = 2d"] {
        let f = run_q(&w, ask(text)).unwrap_err();
        assert_eq!(f.code(), "bad_value", "{text}: {}", f.message);
    }
}

#[test]
fn an_empty_window_through_session_fields_matches_nothing() {
    const S: &str = "claude-code:empty-window";
    let second = |s: i64| Some(OCT1 + s * 1000);
    let w = written(vec![(
        session_with(S, SessionKind::Main, None, None, second(1)),
        vec![
            msg(S, "claude-code:early", Role::User, "a prompt", second(1)),
            msg(S, "claude-code:late", Role::User, "a prompt", second(9)),
        ],
    )]);
    let window = "since:2026-10-01T12:00:06Z until:2026-10-01T12:00:04Z";
    assert_eq!(
        q(&w, &format!("sessions where {window}"))["outcome"],
        "empty"
    );
    let related = "session.since:2026-10-01T12:00:06Z session.until:2026-10-01T12:00:04Z";
    assert_eq!(
        q(&w, &format!("messages where {related}"))["outcome"],
        "empty"
    );
    // A window the session overlaps still selects its messages.
    assert_eq!(
        q(
            &w,
            "messages where session.since:2026-10-01T12:00:04Z session.until:2026-10-01T12:00:06Z"
        )["count"],
        2
    );
}
