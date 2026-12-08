use super::*;
use crate::test_daemon::embeddings::SyntheticProvider;
use polylogue_store::vectors::{CHUNK_CHARS, Vector};
use serde_json::{Value, json};
use std::sync::Arc;
use std::sync::atomic::{AtomicI64, Ordering};

const OLD_GARDEN: &str = "an old note about the garden beds";
const RIVER_GAUGE: &str = "checking the river gauge";
const TOOL_OUTPUT: &str = "gauge output: river level 3.2m";
const NEWEST_RIVER: &str = "the newest note about the river crossing";
const STORED_RIVER: &str = "a stored note about the river mouth";

fn record(kind: &str, uuid: &str, at: &str, content: Value) -> String {
    let mut message = json!({"role": kind, "content": content});
    if kind == "assistant" {
        message["id"] = json!(format!("msg_{uuid}"));
        message["stop_reason"] = json!("end_turn");
    }
    format!(
        "{}\n",
        json!({"type": kind, "uuid": uuid, "sessionId": "e", "timestamp": at, "message": message})
    )
}

/// A second session: prose at four times, one of them longer than a
/// chunk, and a tool call with its output.
fn seed(home: &std::path::Path) {
    let long = "y".repeat(CHUNK_CHARS + 10);
    let lines = [
        record("user", "e1", "2026-03-01T09:00:00Z", json!(OLD_GARDEN)),
        record(
            "assistant",
            "e2",
            "2026-03-02T09:00:00Z",
            json!([
                {"type": "text", "text": RIVER_GAUGE},
                {"type": "tool_use", "id": "toolu_1", "name": "Bash", "input": {"command": "cat gauge.txt"}},
            ]),
        ),
        record(
            "user",
            "e3",
            "2026-03-02T09:00:05Z",
            json!([{"type": "tool_result", "tool_use_id": "toolu_1", "content": TOOL_OUTPUT, "is_error": false}]),
        ),
        record("user", "e4", "2026-03-03T09:00:00Z", json!(long)),
        record("user", "e5", "2026-03-05T09:00:00Z", json!(NEWEST_RIVER)),
    ];
    std::fs::write(home.join(".claude/projects/-p/e.jsonl"), lines.concat()).unwrap();
}

/// The cosine of the synthetic provider's vectors of two texts.
fn cosine(a: &str, b: &str) -> f64 {
    let (a, b) = (SyntheticProvider::vector(a), SyntheticProvider::vector(b));
    let dot: f64 = a.iter().zip(&b).map(|(a, b)| a * b).sum();
    let length = |v: &[f64; 4]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
    dot / length(&a) / length(&b)
}

fn rows(
    daemon: &crate::test_daemon::TestDaemon,
    selection: &str,
) -> command_surface::Answer<Value> {
    crate::test_answers::listing(crate::test_daemon::call(
        &daemon.daemon,
        "rows",
        json!({"selection": selection}),
    ))
}

fn ids(listing: &Value) -> Vec<&str> {
    listing["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| row["id"].as_str().unwrap())
        .collect()
}

/// The inputs of each request with its model and input type.
fn sent(provider: &SyntheticProvider) -> Vec<(String, String, Vec<String>)> {
    provider
        .requests()
        .iter()
        .map(|request| {
            (
                request["model"].as_str().unwrap().to_owned(),
                request["input_type"].as_str().unwrap().to_owned(),
                request["input"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|input| input.as_str().unwrap().to_owned())
                    .collect(),
            )
        })
        .collect()
}

/// Turns until the fill has nothing to do or cannot go on.
fn fill(stage: &mut Stage, daemon: &crate::test_daemon::TestDaemon) -> Turn {
    loop {
        match stage.step(&daemon.daemon, &|_| false) {
            Turn::Worked => {}
            turn => return turn,
        }
    }
}

fn tokens(texts: &[&str]) -> u64 {
    texts
        .iter()
        .map(|text| SyntheticProvider::tokens(text))
        .sum()
}

#[test]
fn prose_is_embedded_newest_first_within_the_free_tokens_and_the_monthly_limit() {
    let provider = SyntheticProvider::start();
    let days = Arc::new(AtomicI64::new(0));
    let clock = {
        let days = Arc::clone(&days);
        polylogue_model::WallClock::new(move || {
            "2026-03-10T00:00:00Z".parse::<jiff::Timestamp>().unwrap()
                + jiff::SignedDuration::from_hours(24 * days.load(Ordering::Acquire))
        })
    };
    let daemon = crate::test_daemon::start_with_synthetic_voyage(
        STORED_RIVER,
        &seed,
        5,
        clock,
        &provider.origin,
        false,
    );
    let status = || daemon.daemon.warm.embedding().unwrap();
    let long = "y".repeat(CHUNK_CHARS + 10);
    let (first_chunk, second_chunk) = long.split_at(CHUNK_CHARS);

    // One vector and one query vector of the 4 series' middle model are
    // stored, as an archive that embedded with it holds them.
    {
        let reader = daemon.daemon.reads.reader().unwrap();
        let hash = reader
            .query(
                "SELECT hex(t.hash) AS h FROM text t JOIN block b ON b.text_id = t.id JOIN message m ON m.pk = b.message_pk WHERE m.id = 'claude-code:u1'",
                &[],
            )
            .unwrap()[0]["h"]
            .as_str()
            .unwrap()
            .to_owned();
        let hash: Vec<u8> = (0..hash.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&hash[i..i + 2], 16).unwrap())
            .collect();
        let unit = |text: &str| {
            let vector = SyntheticProvider::vector(text);
            let length = vector.iter().map(|x| x * x).sum::<f64>().sqrt();
            vector
                .iter()
                .map(|x| (x / length) as f32)
                .collect::<Vec<_>>()
        };
        let mut store = reader.vectors_writer().unwrap();
        store
            .put(
                "voyage/voyage-4/4/document/unit",
                &[Vector {
                    text_hash: hash,
                    chunk: 0,
                    values: unit(STORED_RIVER),
                }],
                &daemon.daemon.clock,
            )
            .unwrap();
        store
            .put_query_vector(
                "voyage/voyage-4/4/query/unit",
                "river",
                &unit("river"),
                &daemon.daemon.clock,
            )
            .unwrap();
    }
    daemon.set("embed.provider", "voyage");
    daemon.set("embed.free_tokens.voyage-4-large", "1000000");
    daemon.set("embed.free_tokens.voyage-4-lite", "1000000");
    daemon.set("embed.monthly_limit_usd", "0");

    // Model calls are off: the fill sends nothing, the stored vectors rank
    // a stored query text of another model of the space, and a new query
    // text says why it cannot be ranked.
    let mut stage = Stage::default();
    assert_eq!(
        fill(&mut stage, &daemon),
        Turn::Off("model calls are off".into())
    );
    assert_eq!(
        (status().state, status().reason),
        ("off".into(), Some("model calls are off".into()))
    );
    let stored = crate::test_answers::ok(rows(&daemon, "messages where similar:river"));
    assert_eq!(ids(&stored)[0], "claude-code:u1");
    assert_eq!(
        (
            stored["count"].clone(),
            stored["unknown"]["similar"].clone()
        ),
        (json!(6), json!(5))
    );
    let (unranked, notes) =
        crate::test_answers::degraded(rows(&daemon, "messages where similar:garden"));
    assert_eq!(unranked["count"], 6);
    assert_eq!(
        notes,
        [
            "semantic search for new text is off (model calls are off); enable it with `polylogue set embed.calls on`; rows are ordered by time and unranked",
            "6 of 6 rows have no vector; their semantic ranking is unknown",
        ]
    );
    assert_eq!(sent(&provider), []);

    // Calls on: every prose text without a vector gets one. The newest
    // message's text leads the first request; texts of one chunk go to the
    // configured model, the long text's chunks to the cheapest, its first
    // chunk before its second; the tool output and the text that already
    // has a vector are not sent.
    daemon.set("embed.calls", "on");
    assert_eq!(fill(&mut stage, &daemon), Turn::Current);
    let document = |model: &str, inputs: &[&str]| {
        (
            model.to_owned(),
            "document".to_owned(),
            inputs
                .iter()
                .map(|input| (*input).to_owned())
                .collect::<Vec<_>>(),
        )
    };
    assert_eq!(
        sent(&provider),
        [
            document("voyage-4-large", &[NEWEST_RIVER, RIVER_GAUGE, OLD_GARDEN]),
            document("voyage-4-lite", &[first_chunk]),
            document("voyage-4-lite", &[second_chunk]),
        ]
    );
    let large = tokens(&[NEWEST_RIVER, RIVER_GAUGE, OLD_GARDEN]);
    let lite = tokens(&[first_chunk, second_chunk]);
    let now = status();
    assert_eq!(
        (now.state.as_str(), now.vectors_stored, now.tokens_sent),
        ("current", 5, large + lite)
    );
    let spending = now.spending.unwrap();
    assert_eq!(
        (
            spending.month.as_str(),
            spending.spent.nusd(),
            spending.limit.nusd()
        ),
        ("2026-03", 0, 0)
    );
    assert_eq!(
        spending
            .models
            .iter()
            .map(|model| (
                model.model.as_str(),
                model.tokens_sent,
                model.free_tokens_left
            ))
            .collect::<Vec<_>>(),
        [
            ("voyage-4-large", large, 1_000_000 - large),
            ("voyage-4-lite", lite, 1_000_000 - lite),
        ]
    );
    // The same figures reach `status` and its text.
    let shown = crate::test_answers::ok(crate::test_daemon::call(
        &daemon.daemon,
        "status",
        json!({}),
    ));
    assert_eq!(shown["embedding"]["state"], "current");
    assert_eq!(
        shown["embedding"]["spending"]["models"][0]["tokens_sent"],
        large
    );

    // Every message with prose now ranks by meaning: the rows follow the
    // cosine of the provider's vectors, and the message that holds only the
    // tool output follows them, unranked.
    let ranked = crate::test_answers::ok(rows(&daemon, "messages where similar:river"));
    let mut expected = vec![
        ("claude-code:e5", cosine("river", NEWEST_RIVER)),
        ("claude-code:e2", cosine("river", RIVER_GAUGE)),
        ("claude-code:u1", cosine("river", STORED_RIVER)),
        ("claude-code:e1", cosine("river", OLD_GARDEN)),
        (
            "claude-code:e4",
            cosine("river", first_chunk).max(cosine("river", second_chunk)),
        ),
    ];
    expected.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut expected: Vec<&str> = expected.into_iter().map(|(id, _)| id).collect();
    expected.push("claude-code:e3");
    assert_eq!(ids(&ranked), expected);
    assert_eq!(ranked["unknown"]["similar"], 1);
    // Sessions rank by their best message. Words and meaning together
    // select by the words; the three notes weigh the same as words, so
    // their fused order is not asserted here.
    let sessions = crate::test_answers::ok(rows(&daemon, "sessions where similar:river"));
    assert_eq!(sessions["count"], 2);
    let fused = crate::test_answers::ok(rows(&daemon, "messages where note similar:river"));
    let mut fused = ids(&fused);
    fused.sort_unstable();
    assert_eq!(
        fused,
        ["claude-code:e1", "claude-code:e5", "claude-code:u1"]
    );
    // Ranking read stored vectors only: no query text was sent.
    assert_eq!(sent(&provider).len(), 3);

    // The free tokens are used up and the month may cost two millionths of
    // a dollar, which is 100 tokens of the cheapest model. Three texts of
    // 60 bytes arrive: a request is admitted by its bound of 92 tokens, so
    // the newest is bought (16 tokens, 320 nano-dollars) and the next no
    // longer fits.
    daemon.set("embed.free_tokens.voyage-4-large", &large.to_string());
    daemon.set("embed.free_tokens.voyage-4-lite", &lite.to_string());
    daemon.set("embed.monthly_limit_usd", "0.000002");
    let arrived = [
        "a first remark on the garden gate, written after the storm..",
        "a second remark on the river bank, written during the storm.",
        "a third remark on the garden wall, written before the storm.",
    ];
    assert!(arrived.iter().all(|text| text.len() == 60));
    let mut file = std::fs::OpenOptions::new()
        .append(true)
        .open(daemon.home.join(".claude/projects/-p/e.jsonl"))
        .unwrap();
    for (n, text) in arrived.iter().enumerate() {
        use std::io::Write as _;
        file.write_all(
            record(
                "user",
                &format!("e{}", n + 6),
                &format!("2026-03-0{}T09:00:00Z", n + 6),
                json!(text),
            )
            .as_bytes(),
        )
        .unwrap();
    }
    drop(file);
    daemon.wait_for(|data| {
        data["store"]["messages"].as_u64() == Some(9)
            && data["store"]["search_pending"].as_u64() == Some(0)
    });
    let Turn::Paused(reason) = fill(&mut stage, &daemon) else {
        panic!("the limit stops the fill");
    };
    assert_eq!(
        reason,
        "the embedding limit of $0.000002 for 2026-03 is reached ($0.00000032 spent); it resumes next month, or now with a higher `embed.monthly_limit_usd`"
    );
    assert_eq!(
        sent(&provider)[3..],
        [document("voyage-4-lite", &[arrived[2]])]
    );
    let now = status();
    assert_eq!(
        (now.state.as_str(), now.reason.as_deref()),
        ("paused", Some(reason.as_str()))
    );
    assert_eq!(now.spending.as_ref().unwrap().spent.nusd(), 320);

    // A query text needs one small request, which the same limit still
    // admits; it is recorded and never asked for again.
    let asked = crate::test_answers::ok(rows(&daemon, "messages where similar:garden"));
    assert_eq!(asked["count"], 9);
    assert_eq!(
        sent(&provider)[4..],
        [(
            "voyage-4-lite".to_owned(),
            "query".to_owned(),
            vec!["garden".to_owned()]
        )]
    );
    crate::test_answers::ok(rows(&daemon, "messages where similar:garden"));
    assert_eq!(sent(&provider).len(), 5);
    assert_eq!(fill(&mut stage, &daemon), Turn::Paused(
        "the embedding limit of $0.000002 for 2026-03 is reached ($0.00000036 spent); it resumes next month, or now with a higher `embed.monthly_limit_usd`".into()
    ));

    // With no limit left, a new query text is not sent: the rows come back
    // unranked with the reason.
    daemon.set("embed.monthly_limit_usd", "0");
    let (unranked, notes) =
        crate::test_answers::degraded(rows(&daemon, "messages where similar:\"a new question\""));
    assert_eq!(unranked["count"], 9);
    assert_eq!(
        notes,
        [
            "semantic search for new text is paused: the free tokens of `voyage-4-lite` are used up and `embed.monthly_limit_usd` is 0; rows are ordered by time and unranked",
            "9 of 9 rows have no vector; their semantic ranking is unknown",
        ]
    );
    // Words still rank a query that has them.
    let (words, notes) = crate::test_answers::degraded(rows(
        &daemon,
        "messages where remark similar:\"a new question\"",
    ));
    assert_eq!(words["count"], 3);
    assert!(
        notes[0].ends_with("rows are ranked by text relevance alone"),
        "{notes:?}"
    );
    assert_eq!(sent(&provider).len(), 5);

    // The next month the limit admits again: the next newest text is
    // bought, and the one after it waits. The free tokens did not come back.
    daemon.set("embed.monthly_limit_usd", "0.000002");
    days.store(31, Ordering::Release);
    assert!(matches!(fill(&mut stage, &daemon), Turn::Paused(_)));
    assert_eq!(
        sent(&provider)[5..],
        [document("voyage-4-lite", &[arrived[1]])]
    );
    let spending = status().spending.unwrap();
    assert_eq!(
        (spending.month.as_str(), spending.spent.nusd()),
        ("2026-04", 320)
    );
    assert_eq!(
        spending
            .models
            .iter()
            .map(|model| (model.tokens_sent, model.free_tokens_left))
            .collect::<Vec<_>>(),
        [(large, 0), (lite + 16 + 2 + 16, 0)]
    );
}

#[test]
fn the_background_fill_embeds_what_arrives_while_calls_are_on() {
    let provider = SyntheticProvider::start();
    let daemon = crate::test_daemon::start_with_synthetic_voyage(
        STORED_RIVER,
        &|_| {},
        0,
        polylogue_model::WallClock::new(jiff::Timestamp::now),
        &provider.origin,
        true,
    );
    daemon.set("embed.provider", "voyage");
    daemon.set("embed.calls", "on");
    // The setting wakes the fill; status changes when it has looked.
    daemon.wait_for(|data| data["embedding"]["state"] == "current");
    assert_eq!(
        sent(&provider),
        [(
            "voyage-4-large".to_owned(),
            "document".to_owned(),
            vec![STORED_RIVER.to_owned()]
        )]
    );
    let ranked = crate::test_answers::ok(rows(&daemon, "messages where similar:river"));
    assert_eq!(
        (ids(&ranked), ranked["unknown"]["similar"].clone()),
        (vec!["claude-code:u1"], json!(0))
    );
}
