use crate::archive::{cache, open_write};
use crate::fixture::writer::WriterArchive;
use polylogue_model::{Catalog, Message, Role, Usage};
use rusqlite::Connection;
use serde_json::json;

fn catalog(version: &str, input: u32) -> Catalog {
    serde_json::from_value(json!({
        "version": version,
        "models": {"meter": {"input": input, "output": 3,
            "cached_input": 1, "cache_write": 4, "cache_write_1h": 8,
            "tiers": {"priority": 2, "fast": 3}}}
    }))
    .unwrap()
}

/// The response `claude-code:<session>-m` of `model` with `usage`.
fn response(session: &str, model: Option<&str>, usage: Usage) -> Message {
    let mut m = crate::fixture::writer::message("m", session, Role::Assistant, 1_000, vec![]);
    m.model = model.map(str::to_owned);
    m.usage = usage;
    m
}

fn costs(index: &Connection) -> Vec<(String, Option<i64>)> {
    index
        .prepare("SELECT id, cost_nusd FROM message ORDER BY id")
        .unwrap()
        .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))
        .unwrap()
        .collect::<rusqlite::Result<_>>()
        .unwrap()
}

fn states(index: &Connection, session: Option<i64>) -> Vec<(String, i64, String)> {
    index
        .prepare(
            "SELECT name, session_pk, version FROM summary_state
                   WHERE (?1 IS NULL OR session_pk = ?1) AND name <> 'cost'
                   ORDER BY name, session_pk",
        )
        .unwrap()
        .query_map([session], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))
        .unwrap()
        .collect::<rusqlite::Result<_>>()
        .unwrap()
}

#[test]
fn catalog_changes_reprice_cost_without_resetting_other_derivations() {
    let mut f = WriterArchive::new();
    let measured = Usage {
        input: Some(1_000_000),
        output: Some(1_000_000),
        ..Usage::default()
    };
    for (session, model, usage) in [
        ("known", "meter", measured.clone()),
        ("unknown", "not-in-catalog", measured),
        ("missing", "meter", Usage::default()),
        (
            "zero",
            "meter",
            Usage {
                input: Some(0),
                output: Some(0),
                ..Usage::default()
            },
        ),
    ] {
        let mut m = response(session, Some(model), usage);
        // A dollar the provider reported, kept apart from the catalog's cost.
        m.reported_cost_usd = Some(1.into());
        f.write(session, vec![m]);
    }
    let mut index = open_write(&f.archive.index_db(), cache::SETUP).unwrap();
    let before = states(&index, None);
    let entries = "SELECT session_pk, position, hex(source_key), hex(body), hex(counts)
                   FROM transcript_line ORDER BY session_pk, position";
    let before_entries = f.rows(entries);
    for (version, input, expected) in [
        ("first", 2, 5_000_000_000),
        ("second", 4, 7_000_000_000),
        ("second", 7, 10_000_000_000),
    ] {
        let catalog = catalog(version, input);
        assert_eq!(
            super::super::run_with_catalog(&mut index, &catalog).unwrap(),
            4
        );
        assert_eq!(
            costs(&index),
            vec![
                ("claude-code:known-m".into(), Some(expected)),
                ("claude-code:missing-m".into(), None),
                ("claude-code:unknown-m".into(), None),
                ("claude-code:zero-m".into(), Some(0))
            ]
        );
        assert_eq!(states(&index, None), before);
        assert_eq!(f.rows(entries), before_entries);
        assert_eq!(
            super::super::run_with_catalog(&mut index, &catalog).unwrap(),
            0
        );
    }
    assert_eq!(
        index
            .query_row(
                "SELECT count(*) FROM message WHERE provider_cost_nusd = 1000000000",
                [],
                |r| r.get::<_, i64>(0)
            )
            .unwrap(),
        4
    );
}

/// Cost is a row value: the writer writes it with its message, and the
/// derive step prices rows again only when the catalog changes. Here a new
/// observation of the message brings its usage, and a new catalog prices it.
#[test]
fn changed_usage_derives_only_its_session_and_preserves_cache_and_tier_fields() {
    let mut f = WriterArchive::new();
    f.write_snapshot(
        "changed",
        vec![response("changed", Some("meter"), Usage::default())],
    );
    f.write_snapshot(
        "unrelated",
        vec![response("unrelated", None, Usage::default())],
    );
    let unrelated = f.session_pk("claude-code:unrelated");
    let mut index = open_write(&f.archive.index_db(), cache::SETUP).unwrap();
    super::super::run_with_catalog(&mut index, &catalog("first", 2)).unwrap();
    let before = states(&index, Some(unrelated));
    f.write_snapshot(
        "changed",
        vec![response(
            "changed",
            Some("meter"),
            Usage {
                input: Some(1_000_000),
                output: Some(1_000_000),
                reasoning: Some(500_000),
                cache_write: Some(1_000_000),
                cache_write_1h: Some(500_000),
                service_tier: Some("priority".into()),
                speed: Some("fast".into()),
                ..Usage::default()
            },
        )],
    );
    let pk = f.message_pk("claude-code:changed-m");
    // Both sessions: the changed one for its rows, the unrelated one for
    // the catalog's moved version.
    assert_eq!(
        super::super::run_with_catalog(&mut index, &catalog("second", 2)).unwrap(),
        2
    );
    assert_eq!(
        costs(&index),
        vec![
            ("claude-code:changed-m".into(), Some(75_000_000_000)),
            ("claude-code:unrelated-m".into(), None)
        ]
    );
    assert_eq!(states(&index, Some(unrelated)), before);
    assert_eq!(
        index
            .query_row(
                "SELECT cache_write_5m_tokens FROM message WHERE pk = ?1",
                [pk],
                |r| r.get::<_, i64>(0)
            )
            .unwrap(),
        500_000
    );
}

#[test]
fn writer_uses_catalog_derivation_and_keeps_provider_reported_cost_separate() {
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
        w.rows("SELECT cost_nusd, provider_cost_nusd FROM message"),
        vec![json!({"cost_nusd": 1_250_000_000i64, "provider_cost_nusd": 250_000_000})]
    );
    assert_eq!(
        w.rows("SELECT count(*) AS n FROM summary_state WHERE name = 'cost'"),
        vec![json!({"n": 1})]
    );
    assert_eq!(w.writer.summarize().unwrap(), 0);
}
