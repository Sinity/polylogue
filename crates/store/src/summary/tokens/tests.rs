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

/// Only the published session can certify that a notification follows
/// every message. A changed rule, a replaced message at the same order,
/// or a withdrawn suffix all require fresh totals.
#[test]
fn events_after_the_messages_do_not_regroup_responses() {
    use crate::summary::{Allowance, Key, Prepared, VERSIONS, ordered::OrderedSummaryDriver};
    let mut w = WriterArchive::new();
    w.events.push(crate::fixture::writer::event(
        "claude-code:s",
        "queue",
        CHANGE + 5000,
        None,
    ));
    w.write(
        "s",
        (1..=1024)
            .map(|i| response(i, CHANGE + i, "tide", tokens(10, None, 2)))
            .collect(),
    );
    let pk = w.session_pk("claude-code:s");
    w.writer.stop();
    let db = crate::archive::open_write(&w.archive.index_db(), 64).unwrap();
    crate::sql_functions::register(&db).unwrap();
    let event = db
        .query_row(
            "SELECT session_order,id FROM event WHERE session_pk=?1 AND kind='queue'",
            [pk],
            |r| {
                Ok(Key::event(
                    &r.get::<_, Vec<u8>>(0)?,
                    &r.get::<_, String>(1)?,
                ))
            },
        )
        .unwrap();
    crate::summary::mark(
        &db,
        pk,
        &crate::summary::Impact {
            from: event,
            message_from: None,
        },
        None,
    )
    .unwrap();
    let prepare = || {
        Prepared::at(&db, pk, Allowance::Whole(16), &VERSIONS)
            .unwrap()
            .unwrap()
    };
    let fold = prepare();
    let commit = fold.token.summary.unwrap();
    let measure = |fold: Prepared, published: Option<i64>| {
        let cache = std::sync::Mutex::default();
        let driver = OrderedSummaryDriver {
            conn: &db,
            end_states: Some(&cache),
        };
        let seeded = driver.session(pk, &Key::start()).unwrap();
        if let Some(version) = published {
            cache
                .lock()
                .unwrap()
                .publish(pk, seeded.end.unwrap(), version);
        }
        crate::fixture::steps(&db, |_| {
            fold.run(&db, Some(&cache))
                .unwrap()
                .unwrap()
                .0
                .output
                .tokens
        })
    };
    let mut upgraded = fold.clone();
    upgraded.stamps.push(super::SUMMARY.name);
    let (fresh, full) = measure(upgraded.clone(), None);
    assert!(fresh.is_some());
    let (retained, fast) = measure(fold.clone(), Some(commit));
    assert!(retained.is_none());
    eprintln!("event-only token fold {full} -> {fast} VM steps");
    assert!(fast * 2 < full);
    assert_eq!(measure(upgraded, Some(commit)).0, fresh);
    assert!(measure(fold.clone(), None).0.is_none());
    assert!(measure(fold, Some(commit + 1)).0.is_none());
    let edit = db
        .query_row(
            "SELECT session_order,id FROM message WHERE session_pk=?1
         ORDER BY session_order DESC LIMIT 1",
            [pk],
            |r| {
                Ok(Key::message(
                    &r.get::<_, Vec<u8>>(0)?,
                    &r.get::<_, String>(1)?,
                ))
            },
        )
        .unwrap();
    crate::summary::mark(&db, pk, &crate::summary::Impact::messages(edit), None).unwrap();
    assert_eq!(measure(prepare(), Some(commit)).0, fresh);
}

#[test]
fn an_append_groups_new_responses_with_their_exact_prior_totals() {
    use crate::summary::{
        Key, Token,
        ordered::{MessageChange, OrderedSummaryDriver},
    };
    let mut w = WriterArchive::new();
    w.write(
        "s",
        (1..=1024)
            .map(|i| response(i, CHANGE + i, "tide", tokens(10, None, 2)))
            .collect(),
    );
    let pk = w.session_pk("claude-code:s");
    let cache = std::sync::Mutex::default();
    let db = crate::archive::open_read(&w.archive.index_db()).unwrap();
    let driver = OrderedSummaryDriver {
        conn: &db,
        end_states: Some(&cache),
    };
    let seeded = driver.session(pk, &Key::start()).unwrap();
    let commit = db
        .query_row(
            "SELECT summary_commit_number FROM session WHERE pk=?1",
            [pk],
            |row| row.get(0),
        )
        .unwrap();
    cache
        .lock()
        .unwrap()
        .publish(pk, seeded.end.unwrap(), commit);
    let mut cost = response(1025, CHANGE + 1025, "tide", tokens(4, None, 7));
    cost.reported_cost_usd = Some(1.into());
    let pause = w.writer.sender().pause_summary_for_test();
    w.write_underived(
        "s",
        vec![
            cost,
            response(1026, CHANGE + 1026, "tide", tokens(1, Some(0), 0)),
            response(1027, CHANGE + 1027, "other", Usage::default()),
        ],
    );
    pause.wait().unwrap();
    let (token, pending) = Token::read(&db, pk).unwrap().unwrap();
    let next = driver
        .resume(
            pk,
            &pending.from,
            pending.message_from.as_ref(),
            token.summary,
            None,
        )
        .unwrap();
    let MessageChange::Appended { after, .. } = next.messages else {
        panic!("expected an append")
    };
    let (expected, full) =
        crate::fixture::steps(&db, |_| super::read(&db, &super::rows_sql(), [pk]).unwrap());
    let (added, fast) = crate::fixture::steps(&db, |_| {
        super::read(
            &db,
            &super::groups(super::Input::Append),
            rusqlite::params![pk, after],
        )
        .unwrap()
    });
    assert_eq!(added, expected);
    let prefix = super::Prefix::read(&db, pk, &after).unwrap().unwrap();
    let (tail, replay) = crate::fixture::steps(&db, |_| prefix.finish(&db, pk, &after).unwrap());
    assert_eq!(tail, expected);
    eprintln!("token groups after late change {full} -> {replay} VM steps");
    assert!(replay * 10 < full);
    eprintln!("token groups after append {full} -> {fast} VM steps");
    assert!(fast * 10 < full);
    pause.release();
    w.writer.summarize().unwrap();
    assert_eq!(
        w.rows(
            "SELECT responses,input,output,cache_read,provider_cost_nusd,provider_costs
                FROM session_tokens WHERE responses>1"
        ),
        [
            json!({"responses":1025,"input":10244,"output":2055,"cache_read":null,
                "provider_cost_nusd":1000000000,"provider_costs":1})
        ]
    );

    // Turn the old prefix into a group at the integer limit. Both
    // reductions must reject the first charge beyond it.
    w.writer.stop();
    let conn = crate::archive::open_write(&w.archive.index_db(), 64).unwrap();
    let tx = conn.unchecked_transaction().unwrap();
    tx.execute("DELETE FROM session_tokens WHERE responses=1", [])
        .unwrap();
    tx.execute(
        "UPDATE session_tokens SET provider_cost_nusd=?1,provider_costs=1,
         responses=1024,input=10240,output=2048",
        [i64::MAX],
    )
    .unwrap();
    tx.execute(
        "UPDATE message SET provider_cost_nusd=?1 WHERE at=?2",
        [i64::MAX, CHANGE + 1],
    )
    .unwrap();
    // A cut before any priced message must not import published rows.
    let empty = super::Prefix::read(&tx, pk, &[]).unwrap().unwrap();
    assert!(empty.0.is_empty());
    assert!(
        empty
            .finish(&tx, pk, &[])
            .unwrap_err()
            .to_string()
            .contains("integer overflow")
    );
    let prefix = super::Prefix::read(&tx, pk, &after).unwrap().unwrap();
    for error in [
        prefix.finish(&tx, pk, &after).unwrap_err(),
        super::read(&tx, &super::rows_sql(), [pk]).unwrap_err(),
        super::read(
            &tx,
            &super::groups(super::Input::Append),
            rusqlite::params![pk, after],
        )
        .unwrap_err(),
    ] {
        assert!(error.to_string().contains("integer overflow"), "{error}");
    }
}

#[test]
fn withdrawing_an_earlier_input_removes_its_cost_with_the_same_last_message() {
    use crate::fixture::writer::sid;
    use polylogue_model::{Output, Session, SessionKind};
    let mut w = WriterArchive::new();
    let session = Session::new(sid("s"), SessionKind::Main);
    w.write_from(
        "early",
        session.clone(),
        vec![response(1, CHANGE, "tide", tokens(10, None, 1))],
    );
    w.write_from(
        "late",
        session,
        vec![response(2, CHANGE + 1, "tide", tokens(7, None, 4))],
    );
    let totals = "SELECT responses,input,output FROM session_tokens";
    assert_eq!(
        w.rows(totals),
        [json!({"responses":2,"input":17,"output":5})]
    );
    w.reparse_output("early", Output::default(), true);
    assert_eq!(
        w.rows(totals),
        [json!({"responses":1,"input":7,"output":4})]
    );
}

#[test]
fn a_long_price_history_moves_the_cut_without_regrouping_the_past() {
    let mut w = WriterArchive::new();
    w.write(
        "s",
        (1..=2048)
            .map(|i| {
                response(
                    i,
                    CHANGE + (i / 40) * super::DAY_MS + i,
                    "tide",
                    tokens(10, None, 2),
                )
            })
            .collect(),
    );
    let pk = w.session_pk("claude-code:s");
    let db = crate::archive::open_read(&w.archive.index_db()).unwrap();
    let at = |offset: i64| {
        db.query_row("SELECT session_order FROM message WHERE session_pk=?1 ORDER BY session_order DESC LIMIT 1 OFFSET ?2",rusqlite::params![pk,offset],|r|r.get::<_,Vec<u8>>(0)).unwrap()
    };
    let old = at(520);
    let new = at(64);
    let seed = super::Prefix::read(&db, pk, &old).unwrap().unwrap();
    assert!(seed.0.len() > 32);
    let (tail, short) = crate::fixture::steps(&db, |_| {
        let moved = seed.advance(&db, pk, &old, &new).unwrap().unwrap();
        moved.finish(&db, pk, &new).unwrap()
    });
    let (oracle, full) =
        crate::fixture::steps(&db, |_| super::read(&db, &super::rows_sql(), [pk]).unwrap());
    assert_eq!(tail, oracle);
    eprintln!("52 days, advance and finish {short} vs {full} VM steps");
    assert!(short * 2 < full);
}
