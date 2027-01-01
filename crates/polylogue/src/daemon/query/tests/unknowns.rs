//! Unknown never becomes a match or a zero.

use super::*;

/// `similar:` keeps the matching rows that have no vector, after the ranked
/// rows, and says how many there are.
#[test]
fn near_says_how_many_rows_have_no_vector() {
    let w = morrow();
    let s = vectors_for(&w, |session| session.contains("0002-4000"));
    let near = |_: &str, _| Ok(std::sync::Arc::clone(&s));
    let mut request = ask("kind:* similar:\"ambiguous date formats\"");
    request.embeddings = true;
    request.near = Some(&near);
    let pool = w.reads().unwrap();
    let r = pool.reader().unwrap();
    let deferred = page(&r, request.clone())
        .unwrap()
        .value
        .into_rows()
        .unwrap();
    assert_eq!(deferred.unknown.get("similar"), Some(&None));
    let v = run_q(&w, request).unwrap();
    assert_eq!(v["count"], 8, "{v}");
    // #2 has vectors; every other session follows it, unranked.
    assert_eq!(v["unknown"]["similar"], 7, "{v}");
    assert_eq!(ids(&v)[0], "#2");
    assert!(
        v["notes"].as_array().unwrap().iter().any(|n| n
            .as_str()
            .is_some_and(|n| n.starts_with("7 of 8 rows have no vector"))),
        "{v}"
    );
}

#[test]
fn hybrid_search_keeps_text_ranks_when_vectors_are_missing() {
    let w = morrow();
    let similarity = vectors_for(&w, |session| session.contains("0002-4000"));
    let near = |_: &str, _| Ok(std::sync::Arc::clone(&similarity));
    let mut request = ask(r#"messages where chrono similar:"ambiguous dates""#);
    request.embeddings = true;
    request.near = Some(&near);
    let answer = run_q(&w, request).unwrap();
    assert_eq!(answer["count"], 9);
    assert_eq!(answer["unknown"]["similar"], 6);
    assert_eq!(answer["rows"].as_array().unwrap().len(), 9, "{answer}");
    assert!(
        answer["rows"]
            .as_array()
            .unwrap()
            .iter()
            .all(|row| row["rank"].is_number()),
        "{answer}"
    );
    assert!(
        answer["notes"]
            .as_array()
            .unwrap()
            .iter()
            .any(|note| note.as_str()
                == Some("6 of 9 rows have no vector; their semantic ranking is unknown")),
        "{answer}"
    );
}

#[test]
fn near_selects_sessions_before_a_measurement() {
    let w = morrow();
    let similarity = vectors_for(&w, |session| session.contains("0002-4000"));
    let near = |_: &str, _| Ok(std::sync::Arc::clone(&similarity));
    let mut request = ask("similar:dates | limit 1 | measure time");
    request.embeddings = true;
    request.near = Some(&near);
    let answer = run_q(&w, request).unwrap();
    assert_eq!(answer["outcome"], "measure", "{answer}");
    assert_eq!(
        answer["data"]["sessions"].as_array().unwrap().len(),
        1,
        "{answer}"
    );
    assert_eq!(
        answer["data"]["sessions"][0]["session"],
        "claude-code:7f3a2c10-0002-4000-8000-000000000002",
        "{answer}"
    );
}

#[test]
fn usage_and_kept_rows_share_the_ranked_selection() {
    let w = morrow();
    let similarity = vectors_for(&w, |session| session.contains("0002-4000"));
    let near = |_: &str, _| Ok(std::sync::Arc::clone(&similarity));
    let pool = w.reads().unwrap();
    let reader = pool.reader().unwrap();
    let text = "similar:dates | limit 1";
    let mut request = ask(text);
    request.embeddings = true;
    request.near = Some(&near);
    let kept = save_rows(&reader, request).unwrap();
    assert_eq!(kept["rows"].as_array().unwrap().len(), 1);
    let id = "claude-code:7f3a2c10-0002-4000-8000-000000000002";
    assert_eq!(kept["rows"][0]["id"], id);
    // The usage measure reads the same ranked selection the kept rows hold.
    let mut request = ask("similar:dates | limit 1 | measure usage");
    request.embeddings = true;
    request.ranking_identity = Some("synthetic-provider:vectors".into());
    request.near = Some(&near);
    let usage = run_q(&w, request).unwrap();
    let named = run_q(&w, ask(&format!("id:{id} | measure usage"))).unwrap();
    assert_eq!(usage["data"], named["data"], "{usage}");
    let mut unranked = ask("similar:dates | limit 1 | measure usage");
    unranked.embeddings = true;
    assert_eq!(run_q(&w, unranked).unwrap_err().code(), "embeddings_off");
}
