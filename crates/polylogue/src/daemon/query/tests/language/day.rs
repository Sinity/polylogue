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
