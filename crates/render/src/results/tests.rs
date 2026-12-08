use super::*;
use serde_json::json;

fn answer() -> Value {
    json!({
        "columns": [{"name": "id", "kind": "text"}, {"name": "cost", "kind": "money"}],
        "rows": [
            {"id": "claude-code:a", "cost": 1.5,
             "snippet": {"text": "let's use chrono, not time", "marks": [[10, 16]], "session": "s", "message": "m"}},
            {"id": "codex:b", "cost": null}
        ],
        "count": 3,
        "next": "abc",
        "notes": ["a note"],
        "incomplete": [],
    })
}

fn terminal(data: &Value) -> String {
    let mut out = vec![];
    terminal_with_color(data, false, &mut out).unwrap();
    String::from_utf8(out).unwrap()
}

#[test]
fn html_escapes_and_marks() {
    let mut a = answer();
    a["rows"][1]["id"] = json!("<b>");
    let mut out = vec![];
    linked_html(&a, &mut out, &|_, _| None).unwrap();
    assert_eq!(
        String::from_utf8(out).unwrap(),
        "<table class=\"results\">\n\
         <thead><tr><th>id</th><th>cost</th><th>snippet</th></tr></thead><tbody>\n\
         <tr class=\"hit\" tabindex=\"-1\"><td>claude-code:a</td><td>$1.50</td><td>let's use <mark>chrono</mark>, not time</td></tr>\n\
         <tr class=\"hit\" tabindex=\"-1\"><td>&lt;b&gt;</td><td>–</td><td></td></tr>\n\
         </tbody></table>\n\
         <p>2 of 3 rows</p>\n\
         <p>more: --cursor abc</p>\n\
         <p>a note</p>\n"
    );
}

#[test]
fn terminal_numbers_rows_and_indents_the_snippet() {
    assert_eq!(
        terminal(&answer()),
        "    id             cost\n\
         @1  claude-code:a  $1.50\n\
         \x20   let's use chrono, not time\n\
         @2  codex:b        –\n\
         2 of 3 rows\n\
         more: --cursor abc\n\
         a note\n"
    );
}

#[test]
fn terminal_with_color_bolds_the_match() {
    let mut out = vec![];
    terminal_with_color(&answer(), true, &mut out).unwrap();
    let t = String::from_utf8(out).unwrap();
    assert!(
        t.contains("\n    let's use \x1b[1mchrono\x1b[0m, not time\n"),
        "{t:?}"
    );
}

#[test]
fn an_empty_answer_says_no_rows_unless_a_part_failed() {
    let empty = json!({
        "columns": [], "rows": [], "count": 0, "next": null,
        "notes": [], "incomplete": [],
        "why": [{"clause": "repo:other", "matches": 0, "of": 5}]
    });
    assert_eq!(terminal(&empty), "no rows\nrepo:other → 0 of 5\n");
    // Nothing found while a part failed is not an empty answer.
    let mut incomplete = empty.clone();
    incomplete["incomplete"] = json!(["vectors"]);
    assert_eq!(
        terminal(&incomplete),
        "0 rows\nvectors\nrepo:other → 0 of 5\n"
    );
}

#[test]
fn linked_html_escapes_targets_and_keeps_links_in_their_own_cells() {
    let data = json!({"columns":[{"name":"id","reference":"document"},{"name":"title"}],"rows":[{"id":"<same>","title":"<same>"}],"count":1});
    let mut out = vec![];
    linked_html(&data, &mut out, &|column, _| {
        (column["reference"] == "document").then(|| "/d/x\"<&".into())
    })
    .unwrap();
    let html = String::from_utf8(out).unwrap();
    assert!(
        html.contains("<a href=\"/d/x&quot;&lt;&amp;\">&lt;same&gt;</a>"),
        "{html}"
    );
    assert!(html.contains("<td>&lt;same&gt;</td>"), "{html}");
}

#[test]
fn row_markup_stays_data_and_link_schemes_are_checked() {
    let data = json!({"columns":[{"name":"text"}],"rows":[{"text":"<script>stored()</script> [x](javascript:foo)"}],"count":1});
    let mut out = vec![];
    linked_html(&data, &mut out, &|_, _| None).unwrap();
    let text = String::from_utf8(out).unwrap();
    assert!(!text.contains("<script>"));
    assert!(text.contains("&lt;script&gt;"));
    let mut out = vec![];
    linked_html(&data, &mut out, &|_, _| Some("javascript:stored()".into())).unwrap();
    assert!(!String::from_utf8(out).unwrap().contains("href="));
}

#[test]
fn a_deferred_count_does_not_hide_returned_rows() {
    let mut answer = answer();
    answer["count"] = Value::Null;
    let rendered = terminal(&answer);
    assert!(
        rendered.contains("2 rows shown; count deferred"),
        "{rendered}"
    );
    assert!(!rendered.contains("no rows"), "{rendered}");
}

#[test]
fn money_cells_never_round_a_known_amount_to_zero() {
    let mut a = answer();
    a["rows"][1]["cost"] = serde_json::from_str("0.00001234").unwrap();
    let t = terminal(&a);
    assert!(t.contains("$0.0000123"), "{t}");
    let mut out = vec![];
    linked_html(&a, &mut out, &|_, _| None).unwrap();
    let t = String::from_utf8(out).unwrap();
    assert!(t.contains("$0.0000123"), "{t}");
}

/// Durations keep their unit in a table: a millisecond column and a second
/// column read differently, and an unknown duration stays a dash.
#[test]
fn duration_columns_keep_their_unit() {
    let data = json!({
        "columns": [{"name": "wall", "kind": "duration"}, {"name": "wait", "kind": "duration_seconds"}],
        "rows": [{"wall": 1250, "wait": 2.5}, {"wall": null, "wait": 3}],
        "count": 2, "next": null, "notes": [], "incomplete": [],
    });
    let mut out = vec![];
    linked_html(&data, &mut out, &|_, _| None).unwrap();
    let html = String::from_utf8(out).unwrap();
    assert!(html.contains("<td>1250 ms</td><td>2.5 s</td>"), "{html}");
    assert!(html.contains("<td>–</td><td>3 s</td>"), "{html}");
}

#[test]
fn html_opens_the_rows_a_cell_holds() {
    let data = json!({
        "columns": [{"name": "tool", "kind": "text"}, {"name": "calls", "kind": "rows"}, {"name": "tags", "kind": "rows"}],
        "rows": [{
            "tool": "Bash",
            "calls": [{"target": "ls", "outcome": "ok"}, {"target": "<b>", "exit": 2}],
            "tags": ["one", "two"],
        }],
        "count": 1,
    });
    let mut out = vec![];
    linked_html(&data, &mut out, &|_, _| None).unwrap();
    let table = String::from_utf8(out).unwrap();
    assert!(
        table.contains(concat!(
            "<td><details><summary>[2 rows]</summary><table><thead><tr>",
            "<th>target</th><th>outcome</th><th>exit</th></tr></thead><tbody>",
            "<tr><td>ls</td><td>ok</td><td>–</td></tr>",
            "<tr><td>&lt;b&gt;</td><td>–</td><td>2</td></tr>",
            "</tbody></table></details></td>"
        )),
        "{table}"
    );
    assert!(
        table.contains(
            "<td><details><summary>[2 rows]</summary><ul><li>one</li><li>two</li></ul></details></td>"
        ),
        "{table}"
    );
}

#[test]
fn html_links_a_hit_to_its_message_and_names_the_session_it_is_in() {
    let data = json!({
        "columns": [{"name": "id", "kind": "text", "reference": "session"}],
        "rows": [
            {"id": "claude-code:parent",
             "snippet": {"text": "use chrono", "marks": [[4, 10]], "session": "claude-code:parent", "message": "claude-code:m1"}},
            {"id": "claude-code:parent",
             "snippet": {"text": "survey crates", "marks": [], "session": "claude-code:child", "message": "claude-code:m2"}},
        ],
        "count": 2,
    });
    let mut out = vec![];
    linked_html(&data, &mut out, &|column, value| {
        let id = value.as_str()?;
        let id = id.replace(':', "%3A");
        match column["reference"].as_str()? {
            "session" => Some(format!("/s/{id}")),
            "hit" => Some(format!("/m/{id}?around=3")),
            _ => None,
        }
    })
    .unwrap();
    let table = String::from_utf8(out).unwrap();
    assert!(
        table.contains(
            "<td><a href=\"/m/claude-code%3Am1?around=3\">use <mark>chrono</mark></a></td>"
        ),
        "{table}"
    );
    // A hit in a session the row folds in says where it is.
    assert!(
        table.contains(concat!(
            "<td><a href=\"/m/claude-code%3Am2?around=3\">survey crates</a> ",
            "<span class=\"hit-session\">↳ in <a href=\"/s/claude-code%3Achild\">session:claude-code:child</a></span></td>"
        )),
        "{table}"
    );
}
