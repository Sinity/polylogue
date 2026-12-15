//! Ordered occurrences through the receiving handler: a fixed list keeps
//! each position, its pages keep the accepted count while the archive
//! grows, a continuation runs through the same handler, and Save keeps
//! the order it was given.
use crate::protocol::line::{LineAnswer, StepAnswer, StepOutcome};
use crate::test_answers;
use crate::test_daemon::{self, Call, TestDaemon};
use serde_json::{Value, json};

const A: &str = "message:claude-code:u1";
const B: &str = "message:claude-code:u2";

/// `claude-code:s1` holds `u1` and `claude-code:s2` holds `u2`.
fn two_messages() -> TestDaemon {
    test_daemon::start_with_sources_and_workers(
        "First prompt",
        &|home| {
            std::fs::write(
                home.join(".claude/projects/-p/s2.jsonl"),
                polylogue_testkit::claude_user("u2", "s2", "Second prompt"),
            )
            .unwrap();
        },
        1,
        1,
    )
}

/// Adds `claude-code:s3` holding `u3` and waits until it is indexed.
fn insert_third(d: &TestDaemon) {
    std::fs::write(
        d.home.join(".claude/projects/-p/s3.jsonl"),
        polylogue_testkit::claude_user("u3", "s3", "Third prompt"),
    )
    .unwrap();
    d.wait_for(|status| {
        status["store"]["messages"].as_u64() == Some(3) && status["store"]["search_pending"] == 0
    });
}

/// A listing page: its document and the request of its `next` link.
fn page(
    answer: command_surface::Answer<Value>,
) -> (Value, Option<command_surface::RunnableRequest>) {
    let next = answer
        .envelope
        .next
        .iter()
        .find(|link| link.label == crate::protocol::query::paging::NEXT)
        .map(|link| link.request.clone());
    let LineAnswer::Listing(listing) = serde_json::from_value(test_answers::ok(answer)).unwrap()
    else {
        panic!("expected a listing")
    };
    (serde_json::to_value(listing).unwrap(), next)
}

fn ids(page: &Value) -> Vec<&str> {
    page["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| row["id"].as_str().unwrap())
        .collect()
}

#[test]
fn a_fixed_list_keeps_repeated_positions_and_its_count_across_pages() {
    let d = two_messages();
    let (first, next) = page(
        Call::new(
            "rows",
            json!({"references": [A, B, A], "page_size": 2, "fields": ["id"]}),
        )
        .answer(&d.daemon),
    );
    assert_eq!(first["references"], json!([A, B]));
    assert_eq!(ids(&first), ["claude-code:u1", "claude-code:u2"]);
    assert_eq!(first["count"], 3);
    // A message written between the pages is not one of the given positions.
    insert_third(&d);
    let (second, last) = page(Call::from_request(&next.expect("a second page")).answer(&d.daemon));
    assert_eq!(second["references"], json!([A]));
    assert_eq!(ids(&second), ["claude-code:u1"]);
    assert_eq!(second["offset"], 2);
    assert_eq!(second["count"], 3);
    assert!(last.is_none());
}

#[test]
fn a_continued_listing_reports_the_count_its_first_page_observed() {
    let d = two_messages();
    let (first, next) = page(
        Call::new(
            "rows",
            json!({"selection": "messages | sort by id", "page_size": 1, "fields": ["id"]}),
        )
        .answer(&d.daemon),
    );
    assert_eq!(ids(&first), ["claude-code:u1"]);
    assert_eq!(first["count"], 2);
    insert_third(&d);
    // The new message sorts after the cursor, so the continuation reads it,
    // but the count is the population the first page counted.
    let (second, _) = page(Call::from_request(&next.expect("a second page")).answer(&d.daemon));
    assert_eq!(ids(&second), ["claude-code:u2"]);
    assert_eq!(second["count"], 2);
    assert!(
        second["notes"]
            .as_array()
            .unwrap()
            .contains(&json!("count observed on the first page")),
        "{second}"
    );
}

#[test]
fn save_keeps_the_given_order_and_repeated_positions() {
    let d = two_messages();
    let saved = test_answers::ok(
        Call::new(
            "rows",
            json!({"references": [B, A, B], "steps": [{"verb": "save", "name": "order"}]}),
        )
        .answer(&d.daemon),
    );
    let LineAnswer::Steps(mut steps) = serde_json::from_value(saved).unwrap() else {
        panic!("expected Save steps")
    };
    let StepOutcome::Done {
        reply: StepAnswer::Saved(report),
        ..
    } = steps.steps.remove(0).outcome
    else {
        panic!("expected a completed Save")
    };
    insert_third(&d);
    for selection in ["result:order".to_owned(), report.saved_rows.result] {
        let (read, _) = page(
            Call::new("rows", json!({"selection": selection, "fields": ["id"]})).answer(&d.daemon),
        );
        assert_eq!(read["references"], json!([B, A, B]), "{selection}");
        assert_eq!(
            ids(&read),
            ["claude-code:u2", "claude-code:u1", "claude-code:u2"]
        );
        assert_eq!(read["count"], 3);
    }
}
