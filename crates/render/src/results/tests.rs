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
        "references": ["session:claude-code:a", "session:codex:b"],
        "hits": {"0":"message:test:m"},
        "count": 3,
        "next": "abc",
        "notes": ["a note"],
        "incomplete": [],
    })
}

fn terminal(data: &Value) -> String {
    let mut out = vec![];
    listing(data, false, Some(100), &mut out).unwrap();
    String::from_utf8(out).unwrap()
}

fn html(data: &Value, counted: bool) -> String {
    let mut out = vec![];
    linked_html(data, &mut out, counted, &[]).unwrap();
    String::from_utf8(out).unwrap()
}

#[test]
fn snippet_marks_use_original_character_positions_before_escaping_and_folding_spaces() {
    let snippet = json!({
        "text": "λ🙂<   e\u{301}",
        "marks": [[6, 8], [1, 3], [0, 100], [2, 4], [4, 3], [8, 8]]
    });
    assert_eq!(
        marked(&snippet, "[", "]", escape).as_deref(),
        Some("λ[🙂&lt;] [e\u{301}][]")
    );
}

/// Rows found by their text are a list of hits: the facts of each row on
/// one line, then its passage with the match marked, linked to the message
/// it is in.
#[test]
fn html_escapes_and_marks() {
    let mut a = answer();
    a["rows"][1]["id"] = json!("<b>");
    a["references"] = Value::Null;
    assert_eq!(
        html(&a, false),
        "<ol class=\"hits\">\n\
         <li class=\"hit\" tabindex=\"-1\"><div class=\"hit-head\"><span class=\"hit-facts\"><span title=\"id\">claude-code:a</span> · <span title=\"cost\">$1.50</span></span></div><p class=\"passage\"><a href=\"/m/test%3Am?around=3#focus=message%3Atest%3Am\">let's use <mark>chrono</mark>, not time</a></p></li>\n\
         <li class=\"hit\" tabindex=\"-1\"><div class=\"hit-head\"><span class=\"hit-facts\"><span title=\"id\">&lt;b&gt;</span></span></div></li>\n\
         </ol>\n\
         <p class=\"meta\">2 of 3 rows</p>\n\
         <p class=\"meta\">a note</p>\n"
    );
    // A page whose heading gives the summary leaves the count line out.
    assert_eq!(summary(&a), "2 of 3 rows");
    assert!(!html(&a, true).contains("2 of 3 rows"));
}

/// A session found by its text is headed by its title, linked to its page.
/// Activity, project and provider precede the matching passage. Exact
/// identity, source directory, start time and score remain in details.
#[test]
fn a_session_hit_is_headed_by_its_linked_title() {
    let data = json!({
        "unit": "sessions",
        "references": ["session:claude-code:s1"],
        "hits": {"0":"message:claude-code:m1"},
        "columns": [
            {"name": "id", "kind": "text", "reference": "session"},
            {"name": "origin", "kind": "text"},
            {"name": "kind", "kind": "text"},
            {"name": "title", "kind": "text"},
            {"name": "started", "kind": "time"},
            {"name": "last_active", "kind": "time"},
            {"name": "cwd", "kind": "text"},
            {"name": "repo", "kind": "text"},
            {"name": "messages", "kind": "number"},
            {"name": "rank", "kind": "number"},
        ],
        "rows": [{
            "id": "claude-code:s1", "origin": "claude-code", "kind": "main", "title": "Date <parsing>",
            "started": "2026-10-02T10:00:00+02:00", "last_active": "2026-10-02T11:15:00+02:00",
            "cwd": "/home/op/morrow", "repo": null, "messages": 18, "rank": -1.25,
            "snippet": {"text": "use chrono", "marks": [[4, 10]], "session": "claude-code:s1", "message": "claude-code:m1"},
        }],
        "count": 1,
    });
    let page = html(&data, true);
    assert!(
        page.contains(r#"class="hit-title" href="/s/claude-code%3As1">Date &lt;parsing&gt;</a>"#),
        "{page}"
    );
    assert!(page.contains(r#"<a href="/m/claude-code%3Am1?around=3#focus=message%3Aclaude-code%3Am1">use <mark>chrono</mark></a>"#),"{page}");
    let (main, details) = page.split_once("<details").unwrap();
    assert!(
        main.contains("2026-10-02 11:15")
            && main.contains("morrow · claude-code")
            && main.contains("18 messages"),
        "{main}"
    );
    assert!(!main.contains("-1.25") && !main.contains("/home/op"));
    for field in [
        "session:claude-code:s1",
        "-1.25",
        "/home/op/morrow",
        "2026-10-02T10:00:00+02:00",
    ] {
        assert!(details.contains(field), "{details}");
    }
    assert_eq!(summary(&data), "1 session");
}

#[test]
fn terminal_leads_with_the_hit_and_marks_matches() {
    assert_eq!(
        terminal(&answer()),
        "@1  let's use chrono, not time  id=claude-code:a  cost=$1.50\n@2  id=codex:b  cost=–\na note\n"
    );
    let mut out = vec![];
    listing(&answer(), true, Some(100), &mut out).unwrap();
    let t = String::from_utf8(out).unwrap();
    assert!(
        t.starts_with("@1  let's use \x1b[1mchrono\x1b[0m, not time"),
        "{t:?}"
    );
}

#[test]
fn cli_tool_listing_fits_fields_and_only_offers_usable_references() {
    let data = json!({
        "unit": "tool_calls",
        "columns": [{"name":"session"}, {"name":"tool"}, {"name":"command"}, {"name":"outcome"}, {"name":"exit_code"}],
        "rows": [{"session":"test:example", "tool":"Bash", "command":"cargo test", "outcome":"error", "exit_code":101}],
        "references": ["block:test:example#0"],
        "resolved": {"registration":{"question":format!("query:{}", "a".repeat(64)), "registered_by":null}}
    });
    let render = |width| {
        let mut out = vec![];
        listing(&data, false, width, &mut out).unwrap();
        String::from_utf8(out).unwrap()
    };
    let narrow = render(Some(48));
    assert_eq!(
        narrow,
        "@1  Bash  cargo test  error  exit 101\n  block:test:example#0  session=test:example\n"
    );
    assert_eq!(
        render(Some(152)),
        "@1  Bash  cargo test  error  exit 101  block:test:example#0  session=test:example\n"
    );
    assert_eq!(
        render(None),
        "Bash  cargo test  error  exit 101  block:test:example#0  session=test:example\n"
    );
}

#[test]
fn narrow_terminal_wraps_long_fields_and_redirects_preserve_them() {
    use unicode_width::UnicodeWidthStr;
    let command = format!("echo {}", "界e\u{301}🙂".repeat(24));
    let target = format!("block:claude-code:{}#12", "abcd".repeat(20));
    let data = json!({
        "unit":"tool_calls", "columns":[{"name":"command"}],
        "rows":[{"command":command}], "references":[target],
    });
    let render = |width| {
        let mut bytes = vec![];
        listing(&data, false, width, &mut bytes).unwrap();
        String::from_utf8(bytes).unwrap()
    };
    let narrow = render(Some(48));
    for line in narrow.lines() {
        assert!(line.width() <= 48, "{line}");
        assert!(!line.starts_with('\u{301}'));
    }
    assert_eq!(
        narrow.replace("\\\n", ""),
        format!("@1\n  {command}\n  {target}\n")
    );
    assert_eq!(render(None), format!("{command}\n  {target}\n"));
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
    assert_eq!(terminal(&incomplete), "vectors\nrepo:other → 0 of 5\n");
}

#[test]
fn linked_html_escapes_targets_and_keeps_links_in_their_own_cells() {
    let data = json!({"columns":[{"name":"id","reference":"document"},{"name":"title"}],"rows":[{"id":"<same>\"&","title":"<same>\"&"}],"count":1});
    let html = html(&data, false);
    assert!(
        html.contains("<a href=\"/d/%3Csame%3E%22%26\">&lt;same&gt;&quot;&amp;</a>"),
        "{html}"
    );
    assert!(html.contains("<td>&lt;same&gt;&quot;&amp;</td>"), "{html}");
}

/// A column that holds references links each cell to the reader's page for
/// that kind of reference, and a column that holds none links nothing.
#[test]
fn cells_link_by_their_column_reference() {
    let id = "same:opaque";
    let data = json!({"columns":[
        {"name":"session","kind":"text","reference":"session"},
        {"name":"document","kind":"text","reference":"document"},
        {"name":"message","kind":"text","reference":"message"},
        {"name":"annotation","kind":"text","reference":"annotation"},
        {"name":"run","kind":"text","reference":"run"},
        {"name":"id","kind":"text"}],
        "rows":[{"session":id,"document":id,"message":id,"annotation":id,"run":"699c3910-1175-495f-b9ca-3efad613eefd","id":id}],"count":1});
    let page = html(&data, false);
    for href in [
        "/s/same%3Aopaque",
        "/d/same%3Aopaque",
        "/m/same%3Aopaque",
        "/a/same%3Aopaque",
        "/rows?selection=run%3A699c3910-1175-495f-b9ca-3efad613eefd&amp;steps=read",
    ] {
        assert_eq!(
            page.matches(&format!("href=\"{href}\"")).count(),
            1,
            "{href} in {page}"
        );
    }
    assert_eq!(page.matches("<td>same:opaque</td>").count(), 1);
}

#[test]
fn row_markup_stays_data() {
    let data = json!({"columns":[{"name":"text"}],"rows":[{"text":"<script>stored()</script> [x](javascript:foo)"}],"count":1});
    let text = html(&data, false);
    assert!(!text.contains("<script>"));
    assert!(text.contains("&lt;script&gt;"));
    assert!(!text.contains("href="));
}

/// A page past the first says which rows it holds.
#[test]
fn a_later_page_says_its_rows() {
    let mut later = answer();
    later["offset"] = json!(4);
    later["count"] = json!(9);
    later["unit"] = json!("sessions");
    assert_eq!(summary(&later), "sessions 5–6 of 9");
    later["count"] = Value::Null;
    assert_eq!(summary(&later), "sessions 5–6; count deferred");
}

/// A session row is named by the short reference the reply gives for it:
/// in a hit's facts and in a table's cell, with the whole reference as the
/// title and in the link; the text table prints it too.
#[test]
fn a_session_row_is_named_by_its_short_reference() {
    let listed = json!({
        "unit": "sessions",
        "columns": [
            {"name": "id", "kind": "text", "reference": "session"},
            {"name": "title", "kind": "text"},
        ],
        "rows": [{"id": "claude-code:7f3a2c10-0002-4000-8000-000000000002", "title": "Date parsing"}],
        "references": ["session:claude-code:7f3a2c10-0002-4000-8000-000000000002"],
        "short_references": ["claude-code:7f3a2c10-0002"],
        "count": 1,
    });
    let table = html(&listed, true);
    assert!(
        table.contains(concat!(
            "<td><a href=\"/s/claude-code%3A7f3a2c10-0002-4000-8000-000000000002\" ",
            "title=\"claude-code:7f3a2c10-0002-4000-8000-000000000002\">claude-code:7f3a2c10-0002</a></td>"
        )),
        "{table}"
    );
    assert_eq!(
        terminal(&listed),
        "    id                         title\n@1  claude-code:7f3a2c10-0002  Date parsing\n"
    );
    let mut found = listed.clone();
    found["rows"][0]["snippet"] = json!({"text": "use chrono", "marks": [], "session": "claude-code:7f3a2c10-0002-4000-8000-000000000002", "message": "claude-code:m1"});
    let hits = html(&found, true);
    assert!(
        hits.contains("<span title=\"id claude-code:7f3a2c10-0002-4000-8000-000000000002\">claude-code:7f3a2c10-0002</span>"),
        "{hits}"
    );
    // A row of another unit keeps its own cell: the reply's reference for
    // it is its full reference, which the cell already is.
    let messages = json!({
        "columns": [{"name": "id", "kind": "text", "reference": "message"}],
        "rows": [{"id": "claude-code:m1"}],
        "short_references": ["message:claude-code:m1"],
        "count": 1,
    });
    assert!(html(&messages, true).contains(">claude-code:m1</a>"));
}

#[test]
fn a_deferred_count_does_not_hide_returned_rows() {
    let mut answer = answer();
    answer["count"] = Value::Null;
    let rendered = terminal(&answer);
    assert!(rendered.contains("@2"), "{rendered}");
    assert!(!rendered.contains("no rows"), "{rendered}");
}

#[test]
fn money_cells_never_round_a_known_amount_to_zero() {
    let mut a = answer();
    a["rows"][1]["cost"] = serde_json::from_str("0.00001234").unwrap();
    let t = terminal(&a);
    assert!(t.contains("$0.0000123"), "{t}");
    let t = html(&a, false);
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
    let html = html(&data, false);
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
    let table = html(&data, false);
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
        "references": ["session:claude-code:parent", "session:claude-code:parent"],
        "hits": {"0": "message:claude-code:m1", "1":"message:claude-code:m2"},
        "rows": [
            {"id": "claude-code:parent",
             "snippet": {"text": "use chrono", "marks": [[4, 10]], "session": "claude-code:parent", "message": "claude-code:m1"}},
            {"id": "claude-code:parent",
             "snippet": {"text": "survey crates", "marks": [], "session": "claude-code:child", "message": "claude-code:m2"}},
        ],
        "count": 2,
    });
    let list = html(&data, false);
    assert!(
        list.contains(
            "<p class=\"passage\"><a href=\"/m/claude-code%3Am1?around=3#focus=message%3Aclaude-code%3Am1\">use <mark>chrono</mark></a></p>"
        ),
        "{list}"
    );
    // A hit in a session the row folds in says where it is.
    assert!(
        list.contains(concat!(
            "<p class=\"passage\"><a href=\"/m/claude-code%3Am2?around=3#focus=message%3Aclaude-code%3Am2\">survey crates</a> ",
            "<span class=\"hit-session\">↳ in <a href=\"/s/claude-code%3Achild\">session:claude-code:child</a></span></p>"
        )),
        "{list}"
    );
}

#[test]
fn a_projected_reference_is_a_cell_not_a_row_target() {
    let mut data = json!({
        "columns":[{"name":"other","kind":"text","reference":"session"},{"name":"title","kind":"text"}],
        "rows":[{"other":"test:projected","title":"<heading>"}],
        "short_references":["test:native"],
        "references":["session:test:native-long"],
        "count":1
    });
    let table = html(&data, false);
    assert!(
        table.contains(r#"data-reference="session:test:native-long""#),
        "{table}"
    );
    assert!(
        table.find("/s/test%3Anative-long").unwrap() < table.find("/s/test%3Aprojected").unwrap()
    );
    assert!(table.contains(">test:projected</a>"));
    assert!(terminal(&data).contains("@1  test:projected"));
    data["rows"][0]["snippet"] =
        json!({"text":"excerpt", "message":"test:misleading", "session":"test:native-long"});
    data["hits"] = json!({"0":"message:test:source"});
    let hit = html(&data, false);
    assert!(
        hit.contains(r#"class="hit-title" href="/s/test%3Anative-long">&lt;heading&gt;</a>"#),
        "{hit}"
    );
    assert!(hit.contains(r#"href="/s/test%3Aprojected">test:projected</a>"#));
    assert!(
        hit.contains(
            r#"href="/m/test%3Asource?around=3#focus=message%3Atest%3Asource">excerpt</a>"#
        )
    );
    data["references"] = Value::Null;
    data["hits"] = Value::Null;
    let displayed = html(&data, false);
    assert!(displayed.contains(r#"<span class="hit-title">&lt;heading&gt;</span>"#));
    assert!(displayed.contains("/s/test%3Aprojected"));
    assert!(!displayed.contains("data-row"));
    assert!(!displayed.contains("/m/"));
    assert!(!terminal(&data).contains("@1"));
}

/// A cost that leaves responses out reads as a lower bound that says how
/// many; a total does so from the counts beside it.
#[test]
fn a_partly_priced_cost_reads_as_a_lower_bound() {
    let listed = terminal(&json!({
        "columns": [
            {"name": "id", "kind": "text"},
            {"name": "cost", "kind": "money"},
            {"name": "unpriced_responses", "kind": "number"}
        ],
        "rows": [
            {"id": "a", "cost": 1.5, "unpriced_responses": 3},
            {"id": "b", "cost": 2.0, "unpriced_responses": 0},
            {"id": "c", "cost": null, "unpriced_responses": 4}
        ],
        "count": 3,
    }));
    let lines: Vec<&str> = listed.lines().map(str::trim).collect();
    assert_eq!(lines[0], "id  cost", "{listed}");
    assert_eq!(lines[1], "a   ≥ $1.50 (3 unpriced)", "{listed}");
    assert_eq!(lines[2], "b   $2.00", "{listed}");
    assert_eq!(lines[3], "c   –", "{listed}");
    let total = terminal(&json!({
        "columns": [
            {"name": "sum_cost", "kind": "money"},
            {"name": "unpriced_cost", "kind": "number"}
        ],
        "rows": [{"sum_cost": 1.5, "unpriced_cost": 3}],
        "count": 1,
    }));
    assert!(
        total.contains("≥ $1.50") && total.contains("unpriced_cost"),
        "{total}"
    );
}

#[test]
fn linked_rows_keep_only_notes_the_page_has_not_shown() {
    let mut data = answer();
    data["notes"] = json!(["visible above", "only in rows"]);
    let mut out = Vec::new();
    linked_html(&data, &mut out, false, &["visible above".into()]).unwrap();
    let html = String::from_utf8(out).unwrap();
    assert!(!html.contains("visible above"));
    assert!(html.contains("only in rows"));
}

#[test]
fn both_table_modes_and_colored_wraps_keep_graphemes_whole() {
    let rows = json!({
        "columns":[{"name":"x"},{"name":"y"}],
        "rows":[{"x":"👩‍💻","y":"1"},{"x":"界","y":"2"},{"x":"e\u{301}","y":"3"}]
    });
    for labels in [RowLabels::References, RowLabels::Cli(Some(48), &[])] {
        let mut bytes = Vec::new();
        render_table(
            &rows,
            Format::Terminal,
            &mut bytes,
            false,
            false,
            labels,
            &[],
        )
        .unwrap();
        assert!(
            String::from_utf8(bytes)
                .unwrap()
                .starts_with("x   y\n👩‍💻  1\n界  2\ne\u{301}   3\n")
        );
    }
    let field = format!("\x1b[1m{}👩‍💻e\u{301}\x1b[0m", "a".repeat(46));
    let mut out = Vec::new();
    write_fields(&mut out, std::slice::from_ref(&field), Some(48)).unwrap();
    let wrapped = String::from_utf8(out).unwrap();
    assert!(wrapped.contains("\\\n👩‍💻e\u{301}"));
    assert_eq!(wrapped.replace("\\\n", ""), format!("{field}\n"));
}

#[test]
fn conversation_summaries_keep_the_original_target_and_wrap_narrow_rows() {
    let columns = [
        "id",
        "origin",
        "kind",
        "title",
        "started",
        "last_active",
        "cwd",
        "repo",
        "rank",
    ]
    .map(|name| json!({"name":name,"kind":"text"}));
    let data = json!({
        "unit":"sessions","count":1,"columns":columns,
        "references":["session:codex:abc"],
        "hits":{"0":"block:codex:message#2"},
        "rows":[{"id":"codex:abc","origin":"codex","title":"  ","first_prompt":"Read the calendar",
            "last_active":"2026-10-07T08:03:00Z","started":"2024-01-01T00:00:00Z",
            "repo":"morrow","rank":-19.33,
            "snippet":{"text":"A calendar entry for Wednesday repeated across many narrow columns of the original evidence.","marks":[[2,10]]}}]
    });
    for width in [40, 80, 120] {
        let mut out = vec![];
        ordered_listing(&data, false, Some(width), &[6], &mut out).unwrap();
        let text = String::from_utf8(out).unwrap();
        assert!(
            text.starts_with("@7  Read the calendar") && text.contains("2026-10-07"),
            "{text}"
        );
        assert!(
            text.lines().all(|line| display_width(line) <= width),
            "{text}"
        );
        assert!(
            !text.contains("-19.33") && text.contains("evidence."),
            "{text}"
        );
        if width >= 80 {
            assert!(text.contains("morrow · codex"), "{text}");
        }
    }
    let mut pipe = vec![];
    listing(&data, false, None, &mut pipe).unwrap();
    let pipe = String::from_utf8(pipe).unwrap();
    assert!(
        pipe.starts_with("session:codex:abc  Read the calendar"),
        "{pipe}"
    );
    let page = html(&data, true);
    assert!(
        page.contains("around=3#focus=block%3Acodex%3Amessage%232"),
        "{page}"
    );
    let mut recent = data;
    recent["rows"][0].as_object_mut().unwrap().remove("snippet");
    let page = html(&recent, true);
    assert!(
        page.contains("data-row") && page.contains("2026-10-07 08:03") && !page.contains("<table"),
        "{page}"
    );
    recent["columns"]
        .as_array_mut()
        .unwrap()
        .push(json!({"name":"extra","kind":"text"}));
    assert!(html(&recent, true).contains("<table"));
    assert_eq!(cell(&json!([1])), "[1 row]");
}
