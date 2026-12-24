//! Queries inside queries: combining stages, counted conditions, `in`, and
//! saved queries with parameters.

use super::*;

fn count(v: &Value) -> u64 {
    v["count"].as_u64().unwrap()
}

#[test]
fn a_union_of_ranked_rows_fuses_their_orders() {
    let w = morrow();
    let mut a = ask("messages where parser | union (messages where chrono)");
    a.page_size = Some(100);
    let v = run_q(&w, a).unwrap();
    assert_eq!(v["ranked"], true);
    let union = q(&w, "origin:claude-code | union (origin:codex)");
    assert_eq!(union["ranked"], false);
    assert_eq!(
        count(&v),
        count(&q(&w, "messages where (parser OR chrono)")),
        "{v}"
    );
    let rows = v["rows"].as_array().unwrap();
    let ranks: Vec<f64> = rows.iter().map(|r| r["rank"].as_f64().unwrap()).collect();
    assert!(ranks.windows(2).all(|p| p[0] <= p[1]), "{ranks:?}");
    // `found_in` names the lists that ranked each row.
    for r in rows {
        let text = r["id"].as_str().unwrap();
        let lists: Vec<u64> = r["found_in"]
            .as_array()
            .unwrap()
            .iter()
            .map(|n| n.as_u64().unwrap())
            .collect();
        let expected = if text.contains(":m1p") { 1 } else { 2 };
        assert_eq!(lists, [expected], "{r}");
    }
    // Both first places tie, and each list's later places follow them.
    assert_eq!(ranks[0], ranks[1]);
    // A fuse ranks without adding rows.
    let fused = q(
        &w,
        "messages where parser | fuse (messages where cwd:\"/home/op/morrow\")",
    );
    assert_eq!(count(&fused), count(&q(&w, "messages where parser")));
}

#[test]
fn an_answer_names_the_saved_queries_it_used() {
    let w = morrow();
    save_definition(&w, "failed", "tool_calls where outcome:error");
    let v = q(&w, "query:failed");
    assert_eq!(v["definitions"][0]["name"], "failed");
}
