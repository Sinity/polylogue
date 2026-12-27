use super::stored_text::{source_record, with_source};
use super::*;
use serde_json::json;

const PREFIX: &str = "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty";

#[test]
fn snippets_shorten_private_key_shaped_source_and_keep_match_offsets() {
    run("wholeprobe", false, false);
}
#[test]
fn snippets_do_not_rewrite_matches_after_an_earlier_private_key_header() {
    run("prefixprobe", true, false);
}
#[test]
fn output_snippets_preserve_tool_result_matches() {
    run("outputprobe", true, true);
}
fn run(term: &str, earlier: bool, output: bool) {
    let text = format!(
        "-----BEGIN PRIVATE KEY----- {PREFIX} {term} -----END PRIVATE KEY----- visible Łódź"
    );
    let mut records = Vec::new();
    if earlier {
        records.push(source_record(
            "earlier",
            "assistant",
            json!("-----BEGIN PRIVATE KEY----- private header"),
        ));
    }
    records.push(source_record(
        "matched",
        "user",
        if output {
            json!([{"type":"tool_result","tool_use_id":"missing","content":text}])
        } else {
            json!(text)
        },
    ));
    with_source(&records, |fixture, _| {
        wait_status(fixture, |status| status["store"]["search_pending"] == 0);
        let query = if output {
            format!("output:{term}")
        } else {
            term.to_owned()
        };
        let result = cli(fixture, &["--json", &query]);
        assert!(result.status.success(), "{result:?}");
        let result = json(&result)["reply"].clone();
        assert_eq!(result["count"], 1, "{result}");
        let snippet = &result["rows"][0]["snippet"];
        assert_eq!(snippet["session"], "claude-code:stored");
        assert_eq!(snippet["message"], "claude-code:matched");
        let shown = snippet["text"].as_str().unwrap();
        assert!(shown.contains(term), "{snippet}");
        // Only the documented edge ellipses may differ from the stored block.
        assert!(
            text.contains(shown.trim_matches('…')),
            "rewritten snippet: {snippet}"
        );
        let marks = snippet["marks"].as_array().unwrap();
        assert!(!marks.is_empty(), "{snippet}");
        for mark in marks {
            let start = mark[0].as_u64().unwrap() as usize;
            let end = mark[1].as_u64().unwrap() as usize;
            assert!(start < end && end <= shown.chars().count());
            let marked: String = shown.chars().skip(start).take(end - start).collect();
            assert_eq!(marked, term);
        }
        let unicode_query = if output {
            "messages where output:lodz"
        } else {
            "messages where lodz"
        };
        let unicode = cli(fixture, &["--json", unicode_query]);
        assert!(unicode.status.success(), "{unicode:?}");
        let unicode = json(&unicode)["reply"].clone();
        assert_eq!(unicode["count"], 1, "{unicode}");
        let snippet = &unicode["rows"][0]["snippet"];
        let unicode_text = snippet["text"].as_str().unwrap();
        assert!(
            text.contains(unicode_text.trim_matches('…')),
            "rewritten snippet: {snippet}"
        );
        let marks = snippet["marks"].as_array().unwrap();
        assert!(!marks.is_empty(), "{snippet}");
        for mark in marks {
            let start = mark[0].as_u64().unwrap() as usize;
            let end = mark[1].as_u64().unwrap() as usize;
            let marked: String = unicode_text.chars().skip(start).take(end - start).collect();
            assert_eq!(marked, "Łódź");
        }
    });
}

#[test]
fn morrow_plain_search_fuses_relevance_and_recency_and_names_the_subagent() {
    let morrow = polylogue_testkit::Morrow::build(polylogue_testkit::MorrowSet::Main);
    let env = crate::Fixture::new(
        &morrow.root,
        &morrow.home,
        &morrow.dir.path().join("config"),
    );
    let _daemon: crate::cli::Daemon = start_daemon(&env);
    let run = |selection: &str| {
        let out = cli(&env, &["--json", selection]);
        assert!(out.status.success(), "{out:?}");
        json(&out)["reply"].clone()
    };
    let child = run("leaner");
    let hit = child["rows"]
        .as_array()
        .unwrap()
        .iter()
        .find(|r| r["snippet"]["session"] == "claude-code:agent-a7f3a2c1000000003")
        .unwrap();
    assert_eq!(hit["snippet"]["via"], "subagent");
    assert_eq!(
        hit["snippet"]["message"],
        "claude-code:c3000000-0000-4000-8000-000000000006"
    );
    for word in ["chrono", "date", "morrow"] {
        let ids = |answer: &serde_json::Value| {
            answer["rows"]
                .as_array()
                .unwrap()
                .iter()
                .map(|r| r["id"].as_str().unwrap().to_owned())
                .collect::<Vec<_>>()
        };
        let relevance = ids(&run(&format!("sessions where {word}")));
        let recent = ids(&run(&format!(
            "sessions where {word} | sort by last_active desc, id desc"
        )));
        assert!(recent.len() >= 2, "{word}: {recent:?}");
        let mut expected = recent.clone();
        let score = |id: &String| {
            [&relevance, &recent]
                .into_iter()
                .map(|list| 1.0 / (61 + list.iter().position(|v| v == id).unwrap()) as f64)
                .sum::<f64>()
        };
        expected.sort_by(|a, b| score(b).total_cmp(&score(a)));
        let reply = run(word);
        assert_eq!(ids(&reply), expected, "{word}");
        assert_eq!(reply["count"], recent.len());
        assert!(
            reply["notes"]
                .as_array()
                .unwrap()
                .iter()
                .any(|n| n.as_str().unwrap().contains("relevance and recency"))
        );
    }
}
