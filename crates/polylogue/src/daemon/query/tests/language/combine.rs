//! Queries inside queries: combining stages, counted conditions, `in`, and
//! saved queries with parameters.

use super::*;
use crate::test_daemon::archives::{message_in, prompt_in, shell_block};

fn count(v: &Value) -> u64 {
    v["count"].as_u64().unwrap()
}

fn error(w: &WriterArchive, text: &str) -> Failure {
    match run_q(w, ask(text)) {
        Ok(v) => panic!("{text} answered {v}"),
        Err(f) => f,
    }
}

pub(super) fn set_stages_select_what_their_conditions_would(w: &WriterArchive) {
    let union = q(w, "origin:claude-code | union (origin:codex)");
    assert_eq!(ids(&union), ["#1", "#2", "#4", "#5"]);
    assert_eq!(
        ids(&union),
        ids(&q(w, "origin:(claude-code|codex) | sort by id"))
    );
    assert_eq!(union["ranked"], false, "unranked unions use identity order");
    assert_eq!(
        ids(&q(
            w,
            "origin:codex | union (origin:claude-code | distinct)"
        )),
        ids(&union)
    );
    assert_eq!(
        ids(&q(w, "origin:claude-code | intersect (cost > 1.8)")),
        ["#2"]
    );
    assert_eq!(
        ids(&q(w, "origin:claude-code | except (cost > 1.8)")),
        ["#4", "#1"]
    );
    // Conditions without a unit are on the rows they combine with.
    assert_eq!(
        count(&q(
            w,
            "tool_calls where outcome:error | except (command:\"cargo clippy\")"
        )),
        count(&q(
            w,
            "tool_calls where outcome:error -command:\"cargo clippy\""
        ))
    );
    // Each side keeps its own defaults: the subagent joins only by name.
    assert_eq!(
        ids(&q(w, "origin:codex | union (model:claude-opus-5-5 kind:*)")),
        ["#3", "#5"]
    );
    // Later stages see the combined rows.
    assert_eq!(
        q(w, "origin:claude-code | union (origin:codex) | count")["rows"][0]["count"],
        4
    );
}

pub(super) fn set_stages_refuse_what_does_not_combine(w: &WriterArchive) {
    for bad in [
        "origin:codex | union (messages where chrono)",
        "origin:codex | union (origin:claude-code | count)",
        "origin:codex | count | union (origin:claude-code)",
    ] {
        assert_eq!(error(w, bad).code(), "invalid_query", "{bad}");
    }
}

pub(super) fn a_union_of_ranked_rows_fuses_their_orders(w: &WriterArchive) {
    let mut a = ask(
        "messages where origin:claude-ai chrono | union (messages where origin:claude-code chrono)",
    );
    a.page_size = Some(100);
    let v = run_q(w, a).unwrap();
    assert_eq!(v["ranked"], true);
    assert_eq!(
        count(&v),
        count(&q(
            w,
            "messages where origin:(claude-ai|claude-code) chrono"
        )),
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
        let expected = if text.starts_with("claude-ai:") { 1 } else { 2 };
        assert_eq!(lists, [expected], "{r}");
    }
    // Both first places tie, and each list's later places follow them.
    assert_eq!(ranks[0], ranks[1]);
    // A fuse ranks without adding rows.
    let fused = q(
        w,
        "messages where chrono | fuse (messages where cwd:\"/home/op/morrow\")",
    );
    assert_eq!(count(&fused), count(&q(w, "messages where chrono")));
}

pub(super) fn counted_conditions_count_related_rows(w: &WriterArchive) {
    let failing = "sessions where count(tool_calls where outcome:error) >= 1";
    assert_eq!(ids(&q(w, failing)), ["#4", "#2"]);
    assert_eq!(
        ids(&q(w, "sessions where count(tool_calls) > 2")),
        ids(&q(w, "sessions where tool_calls > 2"))
    );
    // A count is known for every session: it and its NOT partition them.
    // Physical sessions with an error call are #2 (cargo test) and #4 (cargo
    // clippy); the NOT side is every other physical session.
    let mut failing_ids = ids(&q(
        w,
        &failing.replace("sessions where", "sessions where physical:true"),
    ));
    failing_ids.sort();
    assert_eq!(failing_ids, ["#2", "#4"]);
    let mut passing_ids = ids(&q(
        w,
        "sessions where physical:true NOT count(tool_calls where outcome:error) >= 1",
    ));
    passing_ids.sort();
    let mut others = ids(&q(w, "sessions where physical:true"));
    others.retain(|id| id != "#2" && id != "#4");
    others.sort();
    assert_eq!(passing_ids, others);
    assert_eq!(passing_ids.len() + failing_ids.len(), 8);
}

pub(super) fn in_compares_with_the_values_a_query_groups_by(w: &WriterArchive) {
    assert_eq!(
        ids(&q(
            w,
            "sessions where id in (messages where chrono | group by session)"
        )),
        ids(&q(w, "sessions where exists messages(chrono)"))
    );
    assert_eq!(
        error(w, "sessions where id in (messages where chrono)").code(),
        "invalid_query"
    );
}

/// An independently restored current definition with its stored object.
fn saved(w: &WriterArchive, name: &str, text: &str) {
    save_definition(w, name, text);
}

#[test]
fn saved_queries_take_their_parameters_as_values() {
    let w = morrow();
    saved(&w, "by-outcome", "tool_calls where outcome:$outcome");
    saved(&w, "costly", "sessions where cost > $over");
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
    // A quoted `"$word"` in a saved query is the phrase as written, never a
    // parameter: the query takes no value for it.
    saved(&w, "literal", "messages where \"$HOME\"");
    let v = q(&w, "query:literal");
    assert_eq!(v["outcome"], "empty");
    assert_eq!(
        error(&w, "query:literal(HOME=chrono)").code(),
        "invalid_query"
    );
}

/// The rows a line gives, which a kept result of it gives too.
fn live_and_kept(w: &WriterArchive, id: &str, text: &str) -> Vec<Value> {
    let live = q(w, text)["rows"].clone();
    let kept = {
        let pool = w.reads().unwrap();
        super::super::save_rows(&pool.reader().unwrap(), ask(text)).unwrap()
    };
    w.keep_result(id, text, &kept.to_string());
    assert_eq!(q(w, &format!("result:{id}"))["rows"], live, "{text}, kept");
    live.as_array().unwrap().clone()
}

/// A row found by one side alone has a snippet of that side's words, and one
/// that holds no word looked for says so with null, live and kept alike.
#[test]
fn combined_words_give_each_row_its_snippet() {
    let mut w = WriterArchive::new();
    let text = |id, role, at, words: &str| {
        let session = if id < "claude-code:w" { "talk" } else { "work" };
        let block = Block::Text { text: words.into() };
        message_in(&format!("claude-code:{session}"), id, role, at, vec![block])
    };
    let mut call = text("claude-code:w2", Role::Assistant, 2_000, "");
    call.blocks = vec![shell_block("call-1", "cargo test")];
    let prompt = text("claude-code:w1", Role::User, 1_000, "please fix the parser");
    w.write("work", vec![prompt, call]);
    let asked = text("claude-code:t1", Role::User, 1_000, "why chrono?");
    let answer = "chrono has the parser we need";
    let answered = text("claude-code:t2", Role::Assistant, 2_000, answer);
    w.write("talk", vec![asked, answered]);

    let (t1, t2, w1, w2) = (
        json!(["claude-code:t1", "why chrono", [[4, 10]]]),
        |marks: Value| json!(["claude-code:t2", answer, marks]),
        json!(["claude-code:w1", "please fix the parser", [[15, 21]]]),
        json!(["claude-code:w2", null, null]),
    );
    for (n, (line, expected)) in [
        (
            "messages where origin:claude-ai chrono | union (messages where origin:claude-code chrono) | sort by id",
            vec![t1, t2(json!([[0, 6], [15, 21]])), w1.clone()],
        ),
        (
            "messages where chrono | except (messages where chrono)",
            vec![w1.clone()],
        ),
        // Only the left query's words are looked for.
        (
            "messages where chrono | except (messages where please) | sort by id",
            vec![t2(json!([[15, 21]]))],
        ),
        (
            "messages where chrono | union (messages where role:assistant) | sort by id",
            vec![t2(json!([[15, 21]])), w1, w2],
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let rows = live_and_kept(&w, &format!("kept-{n}"), line);
        let shown: Vec<Value> = rows
            .iter()
            .map(|row| {
                let snippet = row.get("snippet").expect("a snippet or null");
                if !snippet.is_null() {
                    assert_eq!(snippet["message"], row["id"], "{line}");
                }
                json!([row["id"], snippet["text"], snippet["marks"]])
            })
            .collect();
        assert_eq!(shown, expected, "{line}");
    }
}

/// `kid` is in the archive, `gone` is only named by its link. A condition
/// takes the ID of a session in the archive: no row meets one on another ID,
/// and every row meets its NOT.
#[test]
fn a_link_names_its_child_whether_or_not_it_is_in_the_archive() {
    let mut w = WriterArchive::new();
    for child in ["claude-code:kid", "claude-code:gone"] {
        w.links
            .push(link(LinkKind::Spawn, "claude-code:top", child));
    }
    for name in ["top", "kid"] {
        let id = format!("claude-code:{name}");
        w.write(name, vec![prompt_in(&id, &format!("{id}-p"), 1_000)]);
    }
    for (n, (line, children)) in [
        ("session_links", vec!["gone", "kid"]),
        ("session_links where child:claude-code:kid", vec!["kid"]),
        (
            "session_links where NOT child:claude-code:kid",
            vec!["gone"],
        ),
        ("session_links where child:claude-code:gone", vec![]),
        (
            "session_links where NOT child:claude-code:gone",
            vec!["gone", "kid"],
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let rows = live_and_kept(&w, &format!("kept-{n}"), line);
        let found: Vec<_> = rows
            .iter()
            .map(|row| (&row["child"], &row["reason"]))
            .collect();
        let children: Vec<Value> = children
            .iter()
            .map(|child| json!(format!("claude-code:{child}")))
            .collect();
        let expected: Vec<_> = children.iter().map(|child| (child, &Value::Null)).collect();
        assert_eq!(found, expected, "{line}");
    }
}
