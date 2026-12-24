use crate::fixture::options::query_options;
use crate::fixture::writer::{WriterArchive, message};
use polylogue_model::{Catalog, Json, Message, Role, Usage};
use serde_json::json;
use std::sync::Arc;

/// 2026-10-06T00:00:00Z, the day a price changes; day 20 732.
const CHANGE: i64 = 1_791_244_800_000;

/// `tide` costs $1 a million input tokens and $2 from the change on, twice
/// that above 200 000 prompt tokens. `other` changes at the prompt size
/// `limit`, which decides whether the stored sums can be priced at all.
fn catalog(limit: u64) -> Arc<Catalog> {
    let tide = |input: i64| {
        json!({"input": input, "cached_input": 0.0375, "cache_write": input, "output": 10,
               "tiers": {"flex": 0.5},
               "long": {"above": 200_000, "input": 2 * input, "cached_input": 0.075,
                        "cache_write": 2 * input, "output": 20}})
    };
    let mut later = tide(2);
    later["effective"] = json!("2026-10-06");
    let prices = serde_json::from_value(json!({
        "tide": [tide(1), later],
        "other": {"input": 1, "output": 1, "long": {"above": limit, "input": 2, "output": 2}},
    }))
    .unwrap();
    Arc::new(Catalog::builtin().with_overrides(prices))
}

fn response(n: i64, at: i64, model: &str, usage: Usage) -> Message {
    let mut m = message(&format!("m{n}"), "s", Role::Assistant, at, vec![]);
    m.model = Some(model.into());
    m.usage = usage;
    m
}

fn tokens(input: u64, cached: Option<u64>, output: u64) -> Usage {
    Usage {
        input: Some(input),
        cached_input: cached,
        output: Some(output),
        ..Usage::default()
    }
}

fn responses() -> Vec<Message> {
    let flex = Usage {
        service_tier: Some("flex".into()),
        ..tokens(1_000, None, 0)
    };
    let mut unbounded = response(8, CHANGE, "tide", tokens(5, None, 5));
    unbounded.production.response_boundary_unknown = Some(true);
    vec![
        response(1, CHANGE - 2, "tide", tokens(100, Some(7), 1)),
        response(2, CHANGE - 1, "tide", tokens(200, Some(8), 2)),
        // Half the prompts of a day that costs twice as much.
        response(3, CHANGE, "tide", tokens(400, Some(9), 3)),
        // At the limit, and one token above it.
        response(4, CHANGE + 1, "tide", tokens(200_000, None, 0)),
        response(5, CHANGE + 2, "tide", tokens(200_001, None, 0)),
        response(6, CHANGE + 3, "tide", flex),
        // Without a price, and without a size.
        response(7, CHANGE + 4, "unlisted", tokens(1, None, 1)),
        unbounded,
        response(9, CHANGE + 5, "tide", Usage::default()),
    ]
}

fn figures(w: &WriterArchive) -> Json {
    let options = crate::query::Options {
        fields: ["cost", "unpriced_responses", "cost_complete"]
            .map(Into::into)
            .to_vec(),
        ..query_options("2026-10-29T12:00:00Z", "Etc/UTC", 0, &["claude-code"])
    };
    let program = crate::query::compile("sessions", &options).unwrap();
    let pool = w.reads().unwrap();
    let mut rows = pool.reader().unwrap().query_rows(&program).unwrap();
    crate::query::execute::present(&program, &mut rows[0]).unwrap();
    json!({
        "cost": rows[0]["cost"],
        "unpriced": rows[0]["unpriced_responses"],
        "complete": rows[0]["cost_complete"],
    })
}

#[test]
fn responses_priced_alike_share_a_row() {
    let mut w = WriterArchive::new();
    w.write("s", responses());
    let rows = w.rows(
        "SELECT state, model, day, service_tier AS tier, prompt_band AS band, reported, responses,
                input, output, cache_read FROM session_tokens
         ORDER BY state, model, day, tier, band, reported",
    );
    let row =
        |state, model: &str, day, tier: Option<&str>, band, reported, sums: [Option<i64>; 4]| {
            json!({"state": state, "model": model, "day": day, "tier": tier, "band": band,
               "reported": reported, "responses": sums[0], "input": sums[1], "output": sums[2],
               "cache_read": sums[3]})
        };
    let day = CHANGE / 86_400_000;
    assert_eq!(
        rows,
        [
            row(
                0,
                "tide",
                day - 1,
                None,
                0,
                7,
                [Some(2), Some(300), Some(3), Some(15)]
            ),
            row(
                0,
                "tide",
                day,
                None,
                0,
                7,
                [Some(1), Some(400), Some(3), Some(9)]
            ),
            // A row whose responses state no cache reads has no sum of them.
            row(
                0,
                "tide",
                day,
                None,
                100_000,
                3,
                [Some(1), Some(200_000), Some(0), None]
            ),
            row(
                0,
                "tide",
                day,
                None,
                200_000,
                3,
                [Some(1), Some(200_001), Some(0), None]
            ),
            row(
                0,
                "tide",
                day,
                Some("flex"),
                0,
                3,
                [Some(1), Some(1_000), Some(0), None]
            ),
            row(
                0,
                "unlisted",
                day,
                None,
                0,
                3,
                [Some(1), Some(1), Some(1), None]
            ),
            row(1, "tide", day, None, 0, 0, [Some(1), None, None, None]),
            row(
                2,
                "tide",
                day,
                None,
                0,
                3,
                [Some(1), Some(5), Some(5), None]
            ),
        ]
    );
}

/// The cost is the same from the stored sums and from the messages, and it
/// is rounded once: the cache reads cost 37.5 nano-USD a token, 24 of them
/// 900, though 7 and 9 alone would each round up.
#[test]
fn the_stored_sums_cost_what_the_messages_cost() {
    let day_before = 300 * 1_000 + 3 * 10_000 + 15 * 75 / 2;
    let day_of = 400 * 2_000 + 3 * 10_000 + 9 * 75 / 2;
    let whole = day_before + day_of + 1 // the two halves
        + 200_000 * 2_000 + 200_001 * 4_000 + 1_000 * 1_000;
    let expected = json!({
        "cost": whole as f64 / 1e9,
        "unpriced": 2,
        "complete": false,
    });
    for limit in [200_000, 64_000] {
        let home = tempfile::tempdir().unwrap();
        let mut w = WriterArchive::priced_at(home.path(), catalog(limit));
        w.write("s", responses());
        assert_eq!(
            w.rows("SELECT pl_prices_fit() AS fit"),
            [json!({"fit": i64::from(limit == 200_000)})]
        );
        assert_eq!(figures(&w), expected, "limit {limit}");
    }
}

/// While a session waits for its summaries its cost comes from its messages.
#[test]
fn a_pending_session_has_its_whole_cost() {
    let mut w = WriterArchive::new();
    w.write("s", responses());
    let model = crate::fixture::query_archives::HAIKU;
    let pause = w.writer.sender().pause_summary_for_test();
    let added = response(10, CHANGE + 6, model, tokens(4_000_000, None, 0));
    w.write_underived("s", vec![added]);
    pause.wait().unwrap();
    let pending = figures(&w);
    assert_eq!(pending["cost"], 1.0);
    pause.release();
    w.writer.summarize().unwrap();
    assert_eq!(figures(&w), pending);
}
