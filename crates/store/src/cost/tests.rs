use polylogue_model::{Catalog, Usage};
use rusqlite::Connection;
use serde_json::json;
use std::sync::Arc;

fn catalog(input: u32) -> Arc<Catalog> {
    Arc::new(
        serde_json::from_value(json!({
            "version": "synthetic",
            "models": {"meter": {"input": input, "output": 3,
                "cached_input": 1, "cache_write": 4, "cache_write_long": 8,
                "tiers": {"priority": 2, "fast": 3}}}
        }))
        .unwrap(),
    )
}

/// The cost `pl_cost` reports for one message row under `catalog`.
fn priced(catalog: Arc<Catalog>, model: Option<&str>, usage: &Usage) -> Option<i64> {
    let conn = Connection::open_in_memory().unwrap();
    super::register(&conn, catalog).unwrap();
    conn.execute_batch(
        "CREATE TABLE message(model TEXT, at INTEGER, input_tokens INTEGER, output_tokens INTEGER,
           cache_read_tokens INTEGER, cache_write_tokens INTEGER, reasoning_tokens INTEGER,
           cache_write_long_tokens INTEGER, service_tier TEXT, speed TEXT)",
    )
    .unwrap();
    let n = |v: Option<u64>| v.map(|v| v as i64);
    conn.execute(
        "INSERT INTO message VALUES (?1, 1000, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
        rusqlite::params![
            model,
            n(usage.input),
            n(usage.output),
            n(usage.cached_input),
            n(usage.cache_write),
            n(usage.reasoning),
            n(usage.cache_write_long),
            usage.service_tier,
            usage.speed,
        ],
    )
    .unwrap();
    conn.query_row(&format!("SELECT {} FROM message m", super::COST), [], |r| {
        r.get(0)
    })
    .unwrap()
}

/// The function agrees with the catalog's own pricing, follows the
/// catalog it was registered with, and keeps unknown apart from zero.
#[test]
fn sql_cost_follows_the_catalog_and_keeps_unknown_apart_from_zero() {
    let measured = Usage {
        input: Some(1_000_000),
        output: Some(1_000_000),
        ..Usage::default()
    };
    assert_eq!(
        priced(catalog(2), Some("meter"), &measured),
        Some(5_000_000_000)
    );
    assert_eq!(
        priced(catalog(7), Some("meter"), &measured),
        Some(10_000_000_000)
    );
    assert_eq!(priced(catalog(2), Some("not-in-catalog"), &measured), None);
    assert_eq!(priced(catalog(2), None, &measured), None);
    assert_eq!(priced(catalog(2), Some("meter"), &Usage::default()), None);
    let zero = Usage {
        input: Some(0),
        output: Some(0),
        ..Usage::default()
    };
    assert_eq!(priced(catalog(2), Some("meter"), &zero), Some(0));
    let tiered = Usage {
        input: Some(1_000_000),
        output: Some(1_000_000),
        reasoning: Some(500_000),
        cache_write: Some(1_000_000),
        cache_write_long: Some(500_000),
        service_tier: Some("priority".into()),
        speed: Some("fast".into()),
        ..Usage::default()
    };
    let expected = catalog(2).cost_nusd(Some("meter"), Some(1000), &tiered);
    assert!(expected.is_some());
    assert_eq!(priced(catalog(2), Some("meter"), &tiered), expected);
}

/// The writer stores usage and the provider's reported charge, no price.
#[test]
fn the_index_keeps_the_reported_charge_and_no_catalog_price() {
    use crate::fixture::writer::*;
    let mut w = WriterArchive::new();
    let mut messages = prose("a", 1, 1000, "hello");
    messages[0].model = Some("gpt-5".into());
    messages[0].usage = Usage {
        input: Some(1_000_000),
        output: Some(0),
        ..Usage::default()
    };
    messages[0].reported_cost_usd = Some(serde_json::Number::from_f64(0.25).unwrap());
    w.write("a", messages);
    assert_eq!(
        w.rows(&format!(
            "SELECT {} AS cost_nusd, provider_cost_nusd FROM message m",
            super::COST
        )),
        vec![json!({"cost_nusd": 1_250_000_000i64, "provider_cost_nusd": 250_000_000})]
    );
    assert_eq!(
        w.rows("SELECT count(*) AS n FROM pragma_table_info('message') WHERE name = 'cost_nusd'"),
        vec![json!({"n": 0})]
    );
}
