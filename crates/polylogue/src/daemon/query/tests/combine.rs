//! Queries inside queries: combining stages, counted conditions, `in`, and
//! saved queries with parameters.

use super::*;

#[test]
fn fused_pages_concatenate_to_the_whole_answer() {
    let w = morrow();
    let text =
        "messages where parser | union (messages where chrono) | union (messages where continue)";
    let mut whole = ask(text);
    whole.page_size = Some(100);
    let whole = run_q(&w, whole).unwrap();
    let mut seen = vec![];
    let mut cursor: Option<String> = None;
    for pages in 1.. {
        assert!(pages <= 100, "the paging never ended");
        let mut a = ask(text);
        a.page_size = Some(2);
        a.cursor = cursor.as_deref();
        let page = run_q(&w, a).unwrap();
        seen.extend(
            page["rows"]
                .as_array()
                .unwrap()
                .iter()
                .map(|r| r["id"].clone()),
        );
        match page["next"].as_str() {
            Some(next) => cursor = Some(next.to_owned()),
            None => break,
        }
    }
    let all: Vec<Value> = whole["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["id"].clone())
        .collect();
    // At least the three "please fix the parser" prompts answer the union.
    assert!(all.len() >= 3, "{all:?}");
    assert_eq!(seen, all);
}
