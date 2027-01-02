//! A selection of one word that names a saved query is that saved query.
//! The daemon reads it, so these lines go in as the command line sends them.
use super::*;

/// The request the command line sends for these words.
fn typed(words: &[&str]) -> Call {
    let words: Vec<String> = words.iter().map(|word| (*word).to_owned()).collect();
    let parsed = crate::cli::line::parse(&words, false).unwrap();
    Call::from_request(&parsed.sent().unwrap())
}

fn listed(d: &TestDaemon, words: &[&str]) -> Value {
    crate::test_answers::ok(crate::test_answers::listing(typed(words).answer(&d.daemon)))
}

fn ids(listing: &Value) -> Vec<&str> {
    listing["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| row["id"].as_str().unwrap())
        .collect()
}

fn save(d: &TestDaemon, id: &str, selection: &str, name: &str) {
    crate::test_answers::step(line(
        d,
        id,
        json!({"selection":selection,"steps":[{"verb":"save","name":name}]}),
    ));
}

#[test]
fn a_shipped_saved_name_is_its_saved_query() {
    let d = two_sessions();
    // As a search, the word matches neither prompt; as the saved query it
    // lists every session, unranked.
    let recent = listed(&d, &["recent"]);
    assert_eq!(ids(&recent), ["claude-code:s2", "claude-code:s1"]);
    assert_eq!(recent["rows"], listed(&d, &["sessions"])["rows"]);
    assert_eq!(recent["ranked"], false);
    assert_eq!(recent["rows"], listed(&d, &["query:recent"])["rows"]);
    // `--` keeps a word from the command line's own rules, not the daemon's.
    assert_eq!(recent["rows"], listed(&d, &["--", "recent"])["rows"]);
    // Both words are also fields, which the query language refuses bare.
    for word in ["running", "waiting"] {
        let answer = typed(&[word]).answer(&d.daemon);
        let text = crate::test_answers::empty(answer);
        let machine = crate::test_answers::empty(typed(&["--json", word]).answer(&d.daemon));
        assert_eq!(text["reply"]["emptied_by"], machine["reply"]["emptied_by"]);
        assert!(
            text["reply"]["notes"].as_array().is_none_or(Vec::is_empty),
            "{text}"
        );
    }
}

#[test]
fn an_authored_saved_name_is_its_saved_query_and_comes_before_a_shipped_one() {
    let d = two_sessions();
    // Not saved yet, the word is searched and matches the one prompt with it.
    let searched = listed(&d, &["second"]);
    assert_eq!(ids(&searched), ["claude-code:s2"]);
    assert_eq!(searched["ranked"], true);
    let fused_note = |result: &Value| {
        result["notes"]
            .as_array()
            .into_iter()
            .flatten()
            .filter(|note| {
                note.as_str()
                    .is_some_and(|text| text.contains("reciprocal rank fusion"))
            })
            .count()
    };
    assert_eq!(fused_note(&searched), 1);
    assert_eq!(fused_note(&listed(&d, &["--json", "second"])), 1);
    for explicit in [r#""second""#, "sessions where second"] {
        assert_eq!(fused_note(&listed(&d, &[explicit])), 0);
    }
    save(
        &d,
        "save-second",
        "sessions where id:claude-code:s1",
        "second",
    );
    assert_eq!(ids(&listed(&d, &["second"])), ["claude-code:s1"]);
    save(
        &d,
        "save-recent",
        "sessions where id:claude-code:s2",
        "recent",
    );
    assert_eq!(ids(&listed(&d, &["recent"])), ["claude-code:s2"]);
}

#[test]
fn verbs_and_the_explanation_follow_the_saved_query() {
    let d = two_sessions();
    save(&d, "save-mine", "sessions where id:claude-code:s1", "mine");
    let tagged = crate::test_answers::line(typed(&["mine", "tag", "kept"]).answer(&d.daemon));
    assert_eq!(
        tagged["reply"]["resolved"],
        json!({"query":"query:mine","count":1,"named":false,"first":["session:claude-code:s1"]})
    );
    let explained = crate::test_answers::ok(typed(&["mine", "--explain"]).answer(&d.daemon));
    assert_eq!(explained["kind"], "explained");
    assert_eq!(explained["reply"]["saved_query"], "mine");
    assert_eq!(
        explained["reply"]["plan"]["explanation"]["parsed"]["source"]["kind"],
        "saved"
    );
    let searched = crate::test_answers::ok(typed(&["second", "--explain"]).answer(&d.daemon));
    assert_eq!(searched["reply"].get("saved_query"), None);
}

#[test]
fn home_uses_the_authored_recent_even_when_it_groups() {
    let d = two_sessions();
    crate::test_answers::step(line(
        &d,
        "save-group",
        json!({
            "selection":"sessions | group by origin | count",
            "steps":[{"verb":"save","name":"recent","denominator":"sessions"}]
        }),
    ));
    let expected = listed(&d, &["sessions | group by origin | count"]);
    for size in [4, 30] {
        let request = Call::new("rows", json!(crate::protocol::line::Rows::recent(size)));
        let page = crate::test_answers::ok(crate::test_answers::listing(request.answer(&d.daemon)));
        assert_eq!(page["rows"], expected["rows"]);
        assert_eq!(page["rows"].as_array().unwrap().len(), 1);
    }
}
