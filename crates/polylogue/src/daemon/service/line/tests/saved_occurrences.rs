//! An entity can appear more than once in a saved answer.
use super::*;
use crate::protocol::line::StepAnswer;

const FIRST: &str = "session:claude-code:s1";
const SECOND: &str = "session:claude-code:s2";

fn save(d: &TestDaemon, id: &str, mut input: Value) -> String {
    input["steps"] = json!([{"verb":"save"}]);
    let StepAnswer::Saved(report) = crate::test_answers::step(line(d, id, input)) else {
        panic!("expected saved rows")
    };
    report.saved_rows.result
}

fn joined(d: &TestDaemon) -> String {
    let result = save(d, "repeat", json!({"references":[SECOND, SECOND]}));
    format!("sessions | join ({result}) on id = id")
}

#[test]
fn limiting_a_join_selects_one_pair_even_if_the_same_session_matches_twice() {
    let d = two_sessions();
    let joined = joined(&d);
    let limited = listing_value(&d, &format!("{joined} | limit 1 | fields id"));
    assert_eq!(limited["rows"], json!([{"id":"claude-code:s2"}]));
}

fn one_row(d: &TestDaemon, query: &str, fields: &[&str], cursor: Option<&str>) -> Value {
    let answer = Call::new(
        "rows",
        json!({"selection":query,"fields":fields,"page_size":1}),
    )
    .cursor(cursor)
    .answer(&d.daemon);
    crate::test_answers::ok(crate::test_answers::listing(answer))
}

#[test]
fn a_join_pages_both_occurrences_of_the_same_pair() {
    let d = two_sessions();
    let query = joined(&d);
    let page = |cursor: Option<&str>| one_row(&d, &query, &["id"], cursor);
    let first = page(None);
    assert_eq!(first["rows"].as_array().unwrap().len(), 1);
    assert_eq!(first["rows"][0]["id"], "claude-code:s2");
    assert_eq!(first["rows"][0]["match.id"], "claude-code:s2");
    let second = page(Some(first["next"].as_str().unwrap()));
    assert_eq!(second["rows"], first["rows"]);
    assert_eq!(second["offset"], 1);
    assert!(second["next"].is_null());
    let back = page(Some(second["previous"].as_str().unwrap()));
    assert_eq!(back["rows"], first["rows"]);
    assert_eq!(back["offset"], 0);
}

#[test]
fn identical_repeated_references_have_no_moves() {
    let d = two_sessions();
    let input = json!({"references":[SECOND, FIRST, SECOND]});
    let a = save(&d, "before", input.clone());
    let b = save(&d, "after", input);
    assert_no_changes(&d, &b, &a);
}

#[test]
fn the_join_order_does_not_depend_on_the_saved_order_of_different_matches() {
    let d = two_sessions();
    let joined = |name, refs| {
        let saved = save(&d, name, json!({"references":refs}));
        format!("sessions | join ({saved}) on id = id")
    };
    let a = joined("before", [FIRST, SECOND]);
    let b = joined("after", [SECOND, FIRST]);
    assert_no_changes(&d, &b, &a);
}

#[test]
fn distinct_removes_repeated_pairs() {
    let d = two_sessions();
    let query = joined(&d);
    assert_eq!(
        listing_value(&d, &format!("{query} | distinct | fields id"))["rows"],
        json!([{"id":"claude-code:s2"}])
    );
}

#[test]
fn distinct_removes_repeated_saved_sessions() {
    let d = two_sessions();
    let saved = save(&d, "repeat", json!({"references":[SECOND, SECOND]}));
    assert_eq!(
        listing_value(&d, &format!("{saved} | distinct | fields id"))["rows"],
        json!([{"id":"claude-code:s2"}])
    );
}

#[test]
fn saving_only_part_of_a_group_key_keeps_both_rows_but_cannot_name_them() {
    let d = two_sessions();
    let groups = save(
        &d,
        "groups",
        json!({
            "selection":"sessions | group by origin, id | count", "all":true
        }),
    );
    let keep = |id, fields: &[&str]| {
        save(
            &d,
            id,
            json!({
                "selection":groups, "fields":fields, "all":true
            }),
        )
    };
    let complete = keep("complete", &["origin", "id", "count"]);
    assert_no_changes(&d, &complete, &groups);
    let partial = keep("partial", &["origin", "count"]);
    let row = json!({"origin":"claude-code", "count":1});
    assert_eq!(
        listing_value(&d, &format!("{partial} | distinct"))["rows"],
        json!([row, row])
    );
    let error = refusal(line(
        &d,
        "diff",
        json!({"selection":format!("{partial} | diff ({partial})")}),
    ));
    assert_eq!(error.code.as_deref(), Some("invalid_query"));
    assert!(
        error.message.contains("nothing that names them"),
        "{error:?}"
    );
}

fn assert_no_changes(d: &TestDaemon, b: &str, a: &str) {
    let answer = line(
        d,
        "compare",
        json!({"selection":format!("{b} | diff ({a})")}),
    );
    assert!(
        matches!(answer.outcome, command_surface::Outcome::Empty(_))
            || answer
                .value()
                .is_some_and(|v| v["reply"]["rows"] == json!([])),
        "{answer:?}"
    );
}

#[test]
fn diff_reports_real_moves_and_the_unpaired_copy_once() {
    let d = two_sessions();
    let a = save(&d, "before", json!({"references":[SECOND, FIRST, SECOND]}));
    let b = save(&d, "after", json!({"references":[FIRST, SECOND]}));
    let changes = |after: &str, before: &str| {
        listing_value(
            &d,
            &format!("{after} | diff ({before}) | fields change, old_rank, new_rank"),
        )["rows"]
            .clone()
    };
    assert_eq!(
        changes(&b, &a),
        json!([
            {"change":"moved", "old_rank":2, "new_rank":1},
            {"change":"moved", "old_rank":1, "new_rank":2},
            {"change":"left", "old_rank":3, "new_rank":null}
        ])
    );
    assert_eq!(
        changes(&a, &b),
        json!([
            {"change":"moved", "old_rank":2, "new_rank":1},
            {"change":"moved", "old_rank":1, "new_rank":2},
            {"change":"joined", "old_rank":null, "new_rank":3}
        ])
    );
}

#[test]
fn diff_pages_the_extra_occurrences_of_one_pair_in_both_directions() {
    let d = two_sessions();
    let repeated = save(&d, "repeat", json!({"references":[SECOND, SECOND, SECOND]}));
    let single = save(&d, "single", json!({"references":[SECOND]}));
    let query = format!(
        "sessions | join ({repeated}) on id = id | diff (sessions | join ({single}) on id = id) | fields change, new_rank"
    );
    let page = |cursor: Option<&str>| one_row(&d, &query, &[], cursor);
    let first = page(None);
    let second = page(Some(first["next"].as_str().unwrap()));
    assert_eq!(first["rows"][0]["change"], "joined");
    assert_eq!(first["rows"][0]["new_rank"], 2);
    assert_eq!(second["rows"][0]["change"], "joined");
    assert_eq!(second["rows"][0]["new_rank"], 3);
    assert!(second["next"].is_null());
    let back = page(Some(second["previous"].as_str().unwrap()));
    assert_eq!(back["rows"], first["rows"]);
}

#[test]
fn a_saved_query_read_cannot_continue_under_an_older_compiler() {
    use polylogue_model::read::{CursorSeal, PageCursor, PagePosition, SelectionKey};
    let d = two_sessions();
    let saved = save(&d, "ordered", json!({"references":[FIRST, SECOND]}));
    let page = crate::test_answers::read(line(
        &d,
        "read-ordered",
        json!({"selection":format!("{saved} | sort by id"), "steps":[{"verb":"read","view":"overview","budget":1}]}),
    ));
    let SelectionKey::Query { query } = page.snapshot.selection else {
        panic!("the sorted result must be a query");
    };
    let mut next = page.document.footer.next.unwrap().request;
    let reader = d.daemon.reads.reader().unwrap();
    let seal = CursorSeal {
        key: reader.cursor_key().unwrap(),
        index_instance: reader.read_position().unwrap().index_instance,
    };
    drop(reader);
    let text = &mut next.arguments["steps"][0]["cursor"];
    let mut cursor = PageCursor::open(text.as_str().unwrap(), &seal).unwrap();
    assert!(matches!(
        cursor.position,
        PagePosition::Record { within: None, .. }
    ));
    // Before compiler binding, a saved-result reading used the query ID alone.
    cursor.versions = query;
    *text = json!(cursor.seal(&seal));
    let error = crate::test_answers::refusal(Call::from_request(&next).answer(&d.daemon));
    assert_eq!(error.code.as_deref(), Some("stale_cursor"));
}

#[test]
fn membership_recognizes_a_saved_resume_link_without_a_branch_or_spawning_call() {
    let d = test_daemon::start_with_sources_and_workers(
        "first prompt",
        &|home| {
            let mut record: Value =
                serde_json::from_str(&polylogue_testkit::claude_user("u2", "s2", "resume"))
                    .unwrap();
            record["resumeSessionId"] = json!("s1");
            std::fs::write(
                home.join(".claude/projects/-p/s2.jsonl"),
                format!("{record}\n"),
            )
            .unwrap();
        },
        1,
        2,
    );
    let result = save(&d, "links", json!({"selection":"session_links"}));
    let kept = listing_value(&d, &result);
    assert_eq!(kept["rows"].as_array().unwrap().len(), 1);
    let members = listing_value(&d, &format!("session_links where in:{result}"));
    assert_eq!(members["rows"], kept["rows"]);
}
