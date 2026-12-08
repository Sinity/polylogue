//! A listing's page says where it sits (`offset`) and carries the cursor of
//! the page before it (`previous`) beside the one after (`next`), so a
//! client walks both ways without keeping the cursors it has passed.
use super::*;

/// A daemon holding five Claude Code sessions, `s1` to `s5`, each with one
/// prompt holding the word `prompt`.
fn five_sessions() -> TestDaemon {
    test_daemon::start_with_sources_and_workers(
        "first prompt",
        &|home| {
            for n in 2..=5 {
                std::fs::write(
                    home.join(format!(".claude/projects/-p/s{n}.jsonl")),
                    polylogue_testkit::claude_user(
                        &format!("u{n}"),
                        &format!("s{n}"),
                        &format!("prompt number {n}"),
                    ),
                )
                .unwrap();
            }
        },
        4,
        2,
    )
}

fn page(d: &TestDaemon, selection: &str, cursor: Option<&str>) -> Value {
    let answer = Call::new(
        "rows",
        json!({"selection":selection,"fields":["id"],"page_size":2}),
    )
    .cursor(cursor)
    .answer(&d.daemon);
    crate::test_answers::ok(crate::test_answers::listing(answer))
}

fn ids(page: &Value) -> Vec<String> {
    page["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| row["id"].as_str().unwrap().to_owned())
        .collect()
}

#[test]
fn a_sorted_listing_pages_back_to_the_pages_it_showed() {
    let d = five_sessions();
    let selection = "sessions | sort by id";
    let first = page(&d, selection, None);
    assert_eq!(ids(&first), ["claude-code:s1", "claude-code:s2"]);
    assert_eq!(first["offset"], 0);
    assert!(first["previous"].is_null(), "{first}");
    let second = page(&d, selection, first["next"].as_str());
    assert_eq!(ids(&second), ["claude-code:s3", "claude-code:s4"]);
    assert_eq!(second["offset"], 2);
    let third = page(&d, selection, second["next"].as_str());
    assert_eq!(ids(&third), ["claude-code:s5"]);
    assert_eq!(third["offset"], 4);
    assert!(third["next"].is_null(), "{third}");

    // Back from the last page, with only that page's reply in hand.
    let back = page(&d, selection, third["previous"].as_str());
    assert_eq!(ids(&back), ["claude-code:s3", "claude-code:s4"]);
    assert_eq!(back["offset"], 2);
    // A page read back leads on to the page it was read back from.
    let on = page(&d, selection, back["next"].as_str());
    assert_eq!(ids(&on), ["claude-code:s5"]);
    assert_eq!(on["offset"], 4);
    let start = page(&d, selection, back["previous"].as_str());
    assert_eq!(ids(&start), ["claude-code:s1", "claude-code:s2"]);
    assert_eq!(start["offset"], 0);
    assert!(start["previous"].is_null(), "{start}");
    assert_eq!(
        ids(&page(&d, selection, start["next"].as_str())),
        ["claude-code:s3", "claude-code:s4"]
    );
    // The second page read forward names the first as its previous page.
    assert_eq!(
        ids(&page(&d, selection, second["previous"].as_str())),
        ["claude-code:s1", "claude-code:s2"]
    );
}

/// Walks a listing forward to its end and back to its start, and compares
/// the pages met on the way back with those met on the way out.
#[track_caller]
fn walks_back_over_its_pages(d: &TestDaemon, selection: &str, rows: [&str; 5]) {
    let mut out = vec![page(d, selection, None)];
    while let Some(next) = out.last().unwrap()["next"].as_str().map(str::to_owned) {
        out.push(page(d, selection, Some(&next)));
    }
    let offsets: Vec<u64> = out
        .iter()
        .map(|page| page["offset"].as_u64().unwrap())
        .collect();
    assert_eq!(offsets, [0, 2, 4], "{selection}");
    let mut all: Vec<String> = out.iter().flat_map(ids).collect();
    all.sort();
    assert_eq!(
        all,
        rows.map(|id| format!("claude-code:{id}")),
        "{selection}"
    );
    let mut at = out.len() - 1;
    let mut current = out[at].clone();
    while let Some(previous) = current["previous"].as_str().map(str::to_owned) {
        at -= 1;
        current = page(d, selection, Some(&previous));
        assert_eq!(ids(&current), ids(&out[at]), "{selection} page {at}");
        assert_eq!(
            current["offset"], out[at]["offset"],
            "{selection} page {at}"
        );
    }
    assert_eq!(at, 0, "{selection}");
}

#[test]
fn the_default_order_and_a_ranked_search_page_back_the_same_way() {
    let d = five_sessions();
    // Most recent first, the order of a listing that names none.
    let sessions = ["s1", "s2", "s3", "s4", "s5"];
    walks_back_over_its_pages(&d, "sessions", sessions);
    // A word search, ranked, which reads its pages through the text index.
    walks_back_over_its_pages(&d, "prompt", sessions);
    // Rows of another unit.
    walks_back_over_its_pages(
        &d,
        "messages where prompt | sort by session",
        ["u1", "u2", "u3", "u4", "u5"],
    );
}
