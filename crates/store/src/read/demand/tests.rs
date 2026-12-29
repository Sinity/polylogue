use super::*;
use crate::fixture::options::query_options;
use crate::fixture::writer::{SourceStep, WriterArchive, checkout, prompt_in, seen, sid};
use polylogue_model::SessionKind;

// 2026-01-01 at UTC midnight.
const YEAR: i64 = 1_767_225_600_000;
const DAY: i64 = 86_400_000;

fn pending(reader: &Reader<'_>, query: &str, version: &str) -> Vec<String> {
    let options = query_options("2026-01-20T12:00:00Z", "UTC", 0, &["claude-code"]);
    let plan = reader.prepare_query_plan(query, &options).unwrap();
    let contract = ParserContract::Expected {
        origin: "claude-code".into(),
        version: version.into(),
    };
    reader
        .pending_for_query(&[contract], &plan.bound(&options).unwrap())
        .unwrap()
}

#[test]
fn the_checkout_identifies_an_opaque_input_only_while_it_needs_work() {
    let mut archive = WriterArchive::new();
    archive.directories.push(checkout(
        "/tree/code",
        Some("https://github.com/acme/morrow.git"),
        &[],
    ));
    let mut session = Session::new(sid("opaque"), SessionKind::Main);
    session.offer_cwd("/tree/code");
    archive.write_from(
        "opaque-source",
        session,
        vec![prompt_in("claude-code:opaque", "claude-code:prompt", YEAR)],
    );
    let pool = archive.reads().unwrap();
    let reader = pool.reader().unwrap();
    for query in ["error repo:morrow", "sessions where project:/tree/code"] {
        assert_eq!(pending(&reader, query, "new-parser"), ["opaque-source"]);
        assert!(pending(&reader, query, "synthetic=1").is_empty());
    }
    for query in [
        "sessions where NOT repo:morrow",
        "sessions where repo:morrow OR repo:other",
        "sessions where repo:other",
    ] {
        assert!(pending(&reader, query, "new-parser").is_empty());
    }
}

#[test]
fn an_unparsed_period_starts_at_the_requested_day_and_recent_work_is_bounded() {
    let archive = WriterArchive::new();
    let inputs: Vec<_> = (0..10).map(|day| format!("input-{day}")).collect();
    archive.store_steps(
        inputs
            .iter()
            .enumerate()
            .map(|(day, input)| SourceStep {
                input,
                format: "claude-code",
                change: crate::Change::First,
                observation: Some(seen(
                    "host",
                    &format!("/projects/area-{day}/chat.jsonl"),
                    YEAR + day as i64 * DAY,
                )),
                bytes: b"{}\n",
                length: 3,
            })
            .collect(),
    );
    let pool = archive.reads().unwrap();
    let reader = pool.reader().unwrap();
    assert_eq!(
        pending(
            &reader,
            "error since:2026-01-02 until:2026-01-03",
            "new-parser"
        ),
        ["input-2", "input-1"]
    );
    assert_eq!(
        pending(&reader, "project:area-4", "new-parser"),
        ["input-4"]
    );
    for query in ["sessions", "sessions | sort by last_active desc | limit 50"] {
        assert_eq!(
            pending(&reader, query, "new-parser"),
            [
                "input-9", "input-8", "input-7", "input-6", "input-5", "input-4", "input-3",
                "input-2"
            ]
        );
    }
    assert!(pending(&reader, "sessions | count", "new-parser").is_empty());
}
