//! Queries inside queries: combining stages, counted conditions, `in`, and
//! saved queries with parameters.

use super::*;

fn count(v: &Value) -> u64 {
    v["count"].as_u64().unwrap()
}

fn error(w: &TestArchive, text: &str) -> Failure {
    match run_q(w, ask(text)) {
        Ok(v) => panic!("{text} answered {v}"),
        Err(f) => f,
    }
}

#[test]
fn set_stages_select_what_their_conditions_would() {
    let w = morrow();
    let union = q(&w, "origin:claude-code | union (origin:codex)");
    assert_eq!(ids(&union), ["#1", "#2", "#5"]);
    assert_eq!(
        ids(&union),
        ids(&q(&w, "origin:(claude-code|codex) | sort by id"))
    );
    assert_eq!(union["ranked"], false, "unranked unions use identity order");
    assert_eq!(
        ids(&q(
            &w,
            "origin:codex | union (origin:claude-code | distinct)"
        )),
        ids(&union)
    );
    assert_eq!(
        ids(&q(&w, "origin:claude-code | intersect (cost > 2)")),
        ["#2"]
    );
    assert_eq!(
        ids(&q(&w, "origin:claude-code | except (cost > 2)")),
        ["#1"]
    );
    // Conditions without a unit are on the rows they combine with.
    assert_eq!(
        count(&q(
            &w,
            "tool_calls where outcome:error | except (command:\"cargo clippy\")"
        )),
        count(&q(
            &w,
            "tool_calls where outcome:error -command:\"cargo clippy\""
        ))
    );
    // Each side keeps its own defaults: the subagent joins only by name.
    assert_eq!(
        ids(&q(
            &w,
            "origin:codex | union (model:claude-opus-5-5 kind:*)"
        )),
        ["#3", "#5"]
    );
    // Later stages see the combined rows.
    assert_eq!(
        q(&w, "origin:claude-code | union (origin:codex) | count")["rows"][0]["count"],
        3
    );
}

#[test]
fn set_stages_refuse_what_does_not_combine() {
    let w = morrow();
    for bad in [
        "origin:codex | union (messages where chrono)",
        "origin:codex | union (origin:claude-code | count)",
        "origin:codex | count | union (origin:claude-code)",
    ] {
        assert_eq!(error(&w, bad).code(), "invalid_query", "{bad}");
    }
}

#[test]
fn a_union_of_ranked_rows_fuses_their_orders() {
    let w = morrow();
    let mut a = ask("messages where parser | union (messages where chrono)");
    a.page_size = Some(100);
    let v = run_q(&w, a).unwrap();
    assert_eq!(v["ranked"], true);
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

#[test]
fn counted_conditions_count_related_rows() {
    let w = morrow();
    let failing = "sessions where count(tool_calls where outcome:error) >= 1";
    assert_eq!(ids(&q(&w, failing)), ["#2"]);
    assert_eq!(
        ids(&q(&w, "sessions where count(tool_calls) > 2")),
        ids(&q(&w, "sessions where tool_calls > 2"))
    );
    // A count is known for every session: it and its NOT partition them.
    // Physical sessions with an error call are #2 (cargo test) and #4 (cargo
    // clippy); the NOT side is every other physical session.
    let mut failing_ids = ids(&q(
        &w,
        &failing.replace("sessions where", "sessions where physical:true"),
    ));
    failing_ids.sort();
    assert_eq!(failing_ids, ["#2", "#4"]);
    let mut passing_ids = ids(&q(
        &w,
        "sessions where physical:true NOT count(tool_calls where outcome:error) >= 1",
    ));
    passing_ids.sort();
    let mut others = ids(&q(&w, "sessions where physical:true"));
    others.retain(|id| id != "#2" && id != "#4");
    others.sort();
    assert_eq!(passing_ids, others);
    assert_eq!(passing_ids.len() + failing_ids.len(), 8);
}

#[test]
fn in_compares_with_the_values_a_query_groups_by() {
    let w = morrow();
    assert_eq!(
        ids(&q(
            &w,
            "sessions where id in (messages where chrono | group by session)"
        )),
        ids(&q(&w, "sessions where exists messages(chrono)"))
    );
    assert_eq!(
        error(&w, "sessions where id in (messages where chrono)").code(),
        "invalid_query"
    );
}

/// An independently restored current definition with its stored object.
fn saved(w: &mut TestArchive, name: &str, text: &str) {
    save_definition(w, name, text);
}

#[test]
fn saved_queries_take_their_parameters_as_values() {
    let mut w = morrow();
    saved(&mut w, "by-outcome", "tool_calls where outcome:$outcome");
    saved(&mut w, "costly", "sessions where cost > $over");
    let v = q(&w, "query:by-outcome(outcome=error)");
    assert_eq!(count(&v), count(&q(&w, "tool_calls where outcome:error")));
    assert_eq!(v["definitions"][0]["name"], "by-outcome");
    assert_eq!(
        ids(&q(
            &w,
            "query:costly(over=2) | union (query:costly(over=1.5)) | sort by id"
        )),
        ids(&q(&w, "sessions where cost > 1.5 | sort by id"))
    );
    // A value is one value: it cannot add a condition.
    assert_eq!(
        error(&w, "query:by-outcome(outcome=\"error OR outcome:ok\")").code(),
        "bad_value"
    );
    for bad in [
        "query:by-outcome",
        "query:by-outcome(outcome=error, extra=1)",
        "tool_calls where query:by-outcome(result=error)",
    ] {
        assert_eq!(error(&w, bad).code(), "invalid_query", "{bad}");
    }
    // `$word` the caller writes is a word.
    assert_eq!(q(&w, "messages where \"$HOME\"")["outcome"], "empty");
}

#[test]
fn a_name_two_saved_queries_share_is_refused() {
    let mut w = morrow();
    saved(&mut w, "twice", "origin:codex");
    // The second definition was written apart and restored: two current
    // definitions, which the operator's own writes never make.
    save_restored_definition(&w, "twice", "origin:chatgpt");
    let f = error(&w, "query:twice");
    assert_eq!(f.code(), "ambiguous");
    let expected = q(&w, "annotations where kind:saved_query key:twice");
    let references: std::collections::BTreeSet<_> = expected["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| {
            polylogue_model::Reference::parse(row["reference"].as_str().unwrap())
                .unwrap()
                .to_string()
        })
        .collect();
    assert_eq!(references.len(), 2);
    assert!(f.message.starts_with("query:twice "), "{}", f.message);
    assert_eq!(
        f.candidates()
            .iter()
            .cloned()
            .collect::<std::collections::BTreeSet<_>>(),
        references
    );
}
