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

/// The synthetic provider's vector of `text`, of length one.
fn unit(text: &str) -> Vec<f32> {
    let vector = SyntheticProvider::vector(text);
    let length = vector.iter().map(|x| x * x).sum::<f64>().sqrt();
    vector.iter().map(|x| (x / length) as f32).collect()
}

/// Stores the vector of the message [`STORED_RIVER`] under `model`, as an
/// archive that embedded with it holds it.
fn store_river(daemon: &crate::test_daemon::TestDaemon, model: &str) {
    let reader = daemon.daemon.reads.reader().unwrap();
    reader
        .vectors_writer()
        .unwrap()
        .put(
            &format!("voyage/{model}/4/document/unit"),
            &[Vector {
                text_hash: blake3::hash(STORED_RIVER.as_bytes()).as_bytes().to_vec(),
                chunk: 0,
                values: unit(STORED_RIVER),
            }],
            &daemon.daemon.clock,
        )
        .unwrap();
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
    store_river(&daemon, "voyage-4");
    daemon
        .daemon
        .reads
        .reader()
        .unwrap()
        .vectors_writer()
        .unwrap()
        .put_query_vector(
            "voyage/voyage-4/4/query/unit",
            "river",
            &unit("river"),
            &daemon.daemon.clock,
        )
        .unwrap();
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
    // Filling the store does not load a search space into memory.
    assert_eq!(daemon.daemon.warm.summary().vector_loads, 0);
    let ranked = crate::test_answers::ok(rows(&daemon, "messages where similar:river"));
    assert_eq!(daemon.daemon.warm.summary().vector_loads, 1);
    assert_eq!(
        (ids(&ranked), ranked["unknown"]["similar"].clone()),
        (vec!["claude-code:u1"], json!(0))
    );
}

#[test]
fn missing_startup_credential_stops_before_the_first_request() {
    let daemon = crate::test_daemon::start(STORED_RIVER);
    daemon.set("embed.provider", "voyage");
    daemon.set("embed.calls", "on");
    let mut stage = Stage::default();
    for _ in 0..2 {
        let Turn::Stopped(reason) = fill(&mut stage, &daemon) else {
            panic!("missing startup configuration cannot change on retry");
        };
        assert!(reason.contains("startup Voyage credential"));
        assert_eq!(stage.sent.requests, 0);
        assert_eq!(stage.sent.tokens, 0);
    }
    let status = crate::test_answers::degraded(crate::test_daemon::call(
        &daemon.daemon,
        "status",
        json!({}),
    ))
    .0;
    assert_eq!(status["embedding"]["state"], "stopped");
    let reason = status["embedding"]["reason"].as_str().unwrap();
    assert!(reason.contains("set `embed.calls` to `off` in this archive"));
    // The daemon cannot know which --archive or --corpus the caller selected.
    assert!(!reason.contains("polylogue set"));
    daemon.set("embed.calls", "off");
    assert!(matches!(fill(&mut stage, &daemon), Turn::Off(_)));
}

/// A daemon over the seeded session with model calls on, every free token
/// stated, and nothing embedded yet.
fn voyage_daemon(
    provider: &SyntheticProvider,
    seed: &dyn Fn(&std::path::Path),
    messages: u64,
    settings: &[(&str, &str)],
) -> crate::test_daemon::TestDaemon {
    let daemon = crate::test_daemon::start_with_synthetic_voyage(
        STORED_RIVER,
        seed,
        messages,
        polylogue_model::WallClock::new(jiff::Timestamp::now),
        &provider.origin,
        false,
    );
    daemon.set("embed.provider", "voyage");
    for (key, value) in settings {
        daemon.set(key, value);
    }
    daemon.set("embed.calls", "on");
    daemon
}

/// Appends user records holding `texts` to the seeded session, dated after
/// its other records, and waits until the daemon has read them.
fn append(daemon: &crate::test_daemon::TestDaemon, texts: &[&str], messages: u64) {
    use std::io::Write as _;
    let mut file = std::fs::OpenOptions::new()
        .append(true)
        .open(daemon.home.join(".claude/projects/-p/e.jsonl"))
        .unwrap();
    for (n, text) in texts.iter().enumerate() {
        let n = messages as usize - texts.len() + n;
        file.write_all(
            record(
                "user",
                &format!("a{n}"),
                &format!("2026-03-{:02}T09:00:00Z", 10 + n),
                json!(text),
            )
            .as_bytes(),
        )
        .unwrap();
    }
    drop(file);
    daemon.wait_for(|data| {
        data["store"]["messages"].as_u64() == Some(messages)
            && data["store"]["search_pending"].as_u64() == Some(0)
    });
}

/// The keys that hold vectors or refusals, with their counts.
fn stored(daemon: &crate::test_daemon::TestDaemon) -> Vec<(String, u64, u64)> {
    let reader = daemon.daemon.reads.reader().unwrap();
    reader
        .vectors()
        .unwrap()
        .status()
        .unwrap()
        .keys
        .into_iter()
        .map(|key| (key.key, key.vectors, key.failures))
        .collect()
}

/// A daemon start continues after the last text a finished walk covers.
/// Under other models, or before a walk has finished, it walks.
#[test]
fn a_start_continues_where_a_finished_walk_ended() {
    let provider = SyntheticProvider::start();
    let daemon = voyage_daemon(
        &provider,
        &seed,
        5,
        &[
            ("embed.free_tokens.voyage-4-large", "1000000"),
            ("embed.free_tokens.voyage-4-lite", "1000000"),
        ],
    );
    let space = "voyage/voyage-4-large/0/document/unit";
    let first_page = |space: &str| {
        let reader = daemon.daemon.reads.reader().unwrap();
        Stage::default().page(&reader, space.to_owned()).unwrap()
    };
    assert!(matches!(first_page(space), Page::Walked { .. }));

    let mut stage = Stage::default();
    assert_eq!(fill(&mut stage, &daemon), Turn::Current);
    let walked = stage.walk.as_ref().unwrap().space.clone();
    assert!(matches!(first_page(&walked), Page::Nothing));
    assert!(matches!(first_page(space), Page::Walked { .. }));

    append(&daemon, &["the ferry leaves at noon"], 7);
    let Page::Arrived { texts, .. } = first_page(&walked) else {
        panic!("the text that arrived is looked at first");
    };
    assert_eq!(texts.len(), 1);
    assert_eq!(fill(&mut Stage::default(), &daemon), Turn::Current);
    assert_eq!(
        sent(&provider).last().unwrap().2,
        ["the ferry leaves at noon"]
    );
}

#[test]
fn an_answer_that_cannot_be_stored_is_counted_and_not_asked_for_again() {
    use polylogue_store::fault::{self, Action};
    let provider = SyntheticProvider::start();
    let daemon = voyage_daemon(
        &provider,
        &|_| {},
        0,
        &[
            ("embed.free_tokens.voyage-4-large", "1000"),
            ("embed.monthly_limit_usd", "0"),
        ],
    );
    let status = || daemon.daemon.warm.embedding().unwrap();
    let large = |status: &crate::protocol::status::EmbeddingFill| {
        let model = &status.spending.as_ref().unwrap().models[0];
        (model.tokens_sent, model.free_tokens_left)
    };
    let counted = SyntheticProvider::tokens(STORED_RIVER);
    let mut stage = Stage::default();

    // The provider answers and counts the request; storing its vector fails.
    fault::clear();
    fault::arm("vectors.put", "voyage/", Action::Fail, 0, 100);
    let Turn::Stopped(reason) = fill(&mut stage, &daemon) else {
        panic!("a paid answer that is not stored stops the fill");
    };
    assert!(
        reason.starts_with("an answer of `voyage-4-large` was paid for and could not be stored ("),
        "{reason}"
    );
    assert!(reason.ends_with("; its cost is counted"), "{reason}");
    assert_eq!(sent(&provider).len(), 1);
    // Its cost is recorded by itself, and no later turn asks again.
    for _ in 0..3 {
        assert!(matches!(fill(&mut stage, &daemon), Turn::Stopped(_)));
    }
    assert_eq!(sent(&provider).len(), 1);
    let now = status();
    assert_eq!(now.state, "stopped");
    assert_eq!(
        now.reason.as_deref(),
        Some(
            format!(
                "{reason}. Retries require a restart or a change to `embed.calls`. To keep calls off, set `embed.calls` to `off` in this archive."
            )
            .as_str()
        )
    );
    assert_eq!(large(&now), (counted, 1000 - counted));
    assert_eq!(stored(&daemon), []);
    let shown = crate::test_answers::degraded(crate::test_daemon::call(
        &daemon.daemon,
        "status",
        json!({}),
    ))
    .0;
    assert_eq!(shown["embedding"]["state"], "stopped");

    // The operator switches calls off and on. This time the record cannot
    // be written either: the request stays charged at its bound in memory.
    fault::arm("vectors.call", "voyage-4-large", Action::Fail, 0, 100);
    daemon.set("embed.calls", "off");
    assert!(matches!(fill(&mut stage, &daemon), Turn::Off(_)));
    daemon.set("embed.calls", "on");
    assert!(matches!(fill(&mut stage, &daemon), Turn::Stopped(_)));
    assert!(matches!(fill(&mut stage, &daemon), Turn::Stopped(_)));
    assert_eq!(sent(&provider).len(), 2);
    let bound = STORED_RIVER.len() as u64 + 32;
    assert_eq!(large(&status()), (counted, 1000 - counted - bound));

    // With the store working again and calls switched off and on, the text
    // gets its vector.
    fault::clear();
    daemon.set("embed.calls", "off");
    assert!(matches!(fill(&mut stage, &daemon), Turn::Off(_)));
    daemon.set("embed.calls", "on");
    assert_eq!(fill(&mut stage, &daemon), Turn::Current);
    assert_eq!(sent(&provider).len(), 3);
    assert_eq!(
        stored(&daemon),
        [("voyage/voyage-4-large/4/document/unit".to_owned(), 1, 0)]
    );
    assert_eq!(large(&status()), (2 * counted, 1000 - 2 * counted - bound));
}

#[test]
fn a_provider_that_refuses_every_request_marks_no_text_and_stops_the_fill() {
    let provider = SyntheticProvider::answering(|_| 400);
    let daemon = voyage_daemon(&provider, &seed, 5, &[]);
    let mut stage = Stage::default();
    let Turn::Stopped(reason) = fill(&mut stage, &daemon) else {
        panic!("a provider that refuses everything stops the fill");
    };
    assert_eq!(
        reason,
        "`voyage-4-large` refuses every request, a plain word included (HTTP 400): the request is at fault, not a text, and no text was marked refused"
    );
    // The batch, its halves down to one text, and one plain word.
    let requests = sent(&provider);
    assert_eq!(requests.last().unwrap().2, ["probe"]);
    assert!(requests.len() <= 5, "{requests:?}");
    assert_eq!(stored(&daemon), []);
    assert!(matches!(fill(&mut stage, &daemon), Turn::Stopped(_)));
    assert_eq!(sent(&provider).len(), requests.len());
}

#[test]
fn a_refusal_is_recorded_for_the_one_text_the_provider_refuses() {
    let provider = SyntheticProvider::answering(|texts| {
        match texts.iter().any(|text| text.contains("garden")) {
            true => 400,
            false => 200,
        }
    });
    let daemon = voyage_daemon(&provider, &seed, 5, &[]);
    let mut stage = Stage::default();
    assert_eq!(fill(&mut stage, &daemon), Turn::Current);
    // The other texts of its batch were answered, so the refusal is about
    // the text and no plain word was sent.
    assert!(sent(&provider).iter().all(|request| request.2 != ["probe"]));
    assert_eq!(
        stored(&daemon),
        [
            ("voyage/voyage-4-large/4/document/unit".to_owned(), 3, 1),
            ("voyage/voyage-4-lite/4/document/unit".to_owned(), 2, 0),
        ]
    );
    let before = sent(&provider).len();
    assert_eq!(fill(&mut stage, &daemon), Turn::Current);
    assert_eq!(sent(&provider).len(), before);

    // A refused text that arrives alone is told from a refused request by
    // one plain word, which the provider answers.
    append(&daemon, &["a late remark on the garden hedge"], 7);
    assert_eq!(fill(&mut stage, &daemon), Turn::Current);
    let requests = sent(&provider);
    assert_eq!(
        requests[before..]
            .iter()
            .map(|request| request.2.clone())
            .collect::<Vec<_>>(),
        [
            vec!["a late remark on the garden hedge".to_owned()],
            vec!["probe".to_owned()]
        ]
    );
    assert_eq!(
        stored(&daemon)[0],
        ("voyage/voyage-4-large/4/document/unit".to_owned(), 3, 2)
    );
}

#[test]
fn an_answer_about_the_request_marks_nothing_and_the_same_failure_stops_the_fill() {
    // A wrong path or a withdrawn key: nothing here is about a text.
    for (status, failure) in [
        (
            404,
            "HTTP 404: the provider does not serve this request at ",
        ),
        (
            401,
            "HTTP 401: the provider refused the credentials or access",
        ),
    ] {
        let provider = match status {
            404 => SyntheticProvider::answering(|_| 404),
            _ => SyntheticProvider::answering(|_| 401),
        };
        let daemon = voyage_daemon(&provider, &seed, 5, &[]);
        let mut stage = Stage::default();
        for turn in 1..FAILURES_BEFORE_STOP {
            let Turn::Failed(reason) = fill(&mut stage, &daemon) else {
                panic!("turn {turn} fails and is tried again");
            };
            assert!(reason.starts_with(failure), "{reason}");
        }
        let Turn::Stopped(reason) = fill(&mut stage, &daemon) else {
            panic!("the same failure again stops the fill");
        };
        assert!(
            reason.starts_with(failure) && reason.ends_with(" (6 turns in a row)"),
            "{reason}"
        );
        // One request a turn, whole, never halved; nothing after the stop.
        assert!(matches!(fill(&mut stage, &daemon), Turn::Stopped(_)));
        let requests = sent(&provider);
        assert_eq!(requests.len(), FAILURES_BEFORE_STOP as usize);
        assert!(requests.iter().all(|request| request.2.len() == 4));
        assert_eq!(stored(&daemon), []);
    }
}

#[test]
fn free_tokens_of_either_model_go_before_any_paid_token() {
    let provider = SyntheticProvider::start();
    // The configured model has no free tokens, the cheapest has, and the
    // month may cost two dollars.
    let daemon = voyage_daemon(
        &provider,
        &seed,
        5,
        &[
            ("embed.free_tokens.voyage-4-large", "0"),
            ("embed.free_tokens.voyage-4-lite", "1000000"),
        ],
    );
    let spent = || {
        let spending = daemon.daemon.warm.embedding().unwrap().spending.unwrap();
        (spending.spent.nusd(), spending.limit.nusd())
    };
    let models = |from: usize| {
        sent(&provider)[from..]
            .iter()
            .map(|request| (request.0.clone(), request.2.len()))
            .collect::<Vec<_>>()
    };
    let mut stage = Stage::default();
    assert_eq!(fill(&mut stage, &daemon), Turn::Current);
    // Texts of one chunk go to the cheapest model's free tokens rather
    // than to their own model at a price.
    assert_eq!(
        models(0),
        [
            ("voyage-4-lite".to_owned(), 4),
            ("voyage-4-lite".to_owned(), 1),
            ("voyage-4-lite".to_owned(), 1),
        ]
    );
    assert_eq!(spent(), (0, 2_000_000_000));

    // The other way round: the cheapest model's free tokens are used up and
    // the configured model has some. A long text goes to those rather than
    // to its own model at a price.
    let lite = daemon
        .daemon
        .warm
        .embedding()
        .unwrap()
        .spending
        .unwrap()
        .models[1]
        .tokens_sent;
    daemon.set("embed.free_tokens.voyage-4-lite", &lite.to_string());
    daemon.set("embed.free_tokens.voyage-4-large", "1000000");
    let long = "z".repeat(CHUNK_CHARS + 5);
    let before = sent(&provider).len();
    append(&daemon, &[&long], 7);
    assert_eq!(fill(&mut stage, &daemon), Turn::Current);
    assert_eq!(models(before), [("voyage-4-large".to_owned(), 2)]);
    assert_eq!(spent(), (0, 2_000_000_000));
}

#[test]
fn an_explicit_build_waits_for_the_fills_turn() {
    let provider = SyntheticProvider::start();
    let daemon = voyage_daemon(&provider, &|_| {}, 0, &[]);
    // The background fill has the turn.
    let spending = daemon.daemon.warm.spending();
    let turn = spending.fill_turn().unwrap();
    let built = std::thread::scope(|scope| {
        let build = scope.spawn(|| {
            crate::test_daemon::Call::new("embed", json!({"yes": true}))
                .by_operator()
                .answer(&daemon.daemon)
        });
        let until = std::time::Instant::now() + Duration::from_secs(10);
        while spending.waiting() == 0 {
            if build.is_finished() {
                panic!(
                    "the build ended without waiting: {:?}",
                    build.join().unwrap()
                );
            }
            assert!(std::time::Instant::now() < until, "the build did not wait");
            std::thread::yield_now();
        }
        // Nothing is looked for or bought while it waits.
        assert_eq!(sent(&provider), []);
        drop(turn);
        crate::test_answers::ok(build.join().unwrap())
    });
    assert_eq!(
        (built["texts"].clone(), built["vectors"].clone()),
        (json!(1), json!(1))
    );
    assert_eq!(sent(&provider).len(), 1);
    // The fill finds nothing left to buy.
    assert_eq!(fill(&mut Stage::default(), &daemon), Turn::Current);
    assert_eq!(sent(&provider).len(), 1);
}

/// With a limit of 0 and no free tokens left, neither the fill nor a query
/// text is sent: not to a model with a listed price, not to one whose price
/// is unknown, and not to one the operator gave a price.
#[test]
fn a_limit_of_zero_sends_nothing_that_is_not_free_whatever_the_model() {
    for (model, price, why) in [
        ("voyage-4-large", None, "`embed.monthly_limit_usd` is 0"),
        ("voyage-unlisted", None, "its price is unknown"),
        (
            "voyage-unlisted",
            Some("0.5"),
            "`embed.monthly_limit_usd` is 0",
        ),
    ] {
        let provider = SyntheticProvider::start();
        let free = format!("embed.free_tokens.{model}");
        let mut settings = vec![
            ("embed.model", model),
            (free.as_str(), "0"),
            ("embed.free_tokens.voyage-4-lite", "0"),
            ("embed.monthly_limit_usd", "0"),
        ];
        settings.extend(price.map(|price| ("embed.price_per_mtok", price)));
        let daemon = voyage_daemon(&provider, &seed, 5, &settings);
        // A search sends its text only when there is a vector to compare with.
        store_river(&daemon, model);
        let filled = fill(&mut Stage::default(), &daemon);
        assert_eq!(sent(&provider), [], "{model}: the fill");
        let (_, notes) =
            crate::test_answers::degraded(rows(&daemon, "messages where similar:\"a question\""));
        assert_eq!(sent(&provider), [], "{model}: the search");
        assert!(
            matches!(&filled, Turn::Paused(reason) if reason.contains(why)),
            "{model}: {filled:?}"
        );
        assert!(notes[0].contains(why), "{model}: {notes:?}");
    }
}
