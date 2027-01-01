use super::{Selection, quota, survival, tool_calls, usage};
use crate::fixture::writer::{WriterArchive, link, message_in, result_block, shell_block};
use polylogue_model::price::{TokenKind, Unpriced};
use polylogue_model::{
    Block, ErrorReason, LinkKind, Message, QuotaLimit, QuotaSample, QuotaWindow, Role, Session,
    SessionId, SessionKind, ToolOutcome, Usage, money::Amount,
};
use serde_json::json;
use std::borrow::Cow;

const DAY: i64 = 86_400_000;

/// The tools with a subscription quota, as the origin table declares them.
const KNOWN: &[(&str, &[QuotaLimit])] = &[
    (
        "claude-code",
        &[
            QuotaLimit {
                limit: Cow::Borrowed("five_hour"),
                minutes: 300,
                from_first_response: true,
            },
            QuotaLimit {
                limit: Cow::Borrowed("seven_day"),
                minutes: 10_080,
                from_first_response: false,
            },
        ],
    ),
    ("codex", &[]),
];

/// A quota reading of one window, as a parser stores it.
fn sample(
    limit: &str,
    minutes: i64,
    from_first_response: bool,
    used: Option<f64>,
    resets_at: i64,
    status: Option<&str>,
) -> serde_json::Value {
    serde_json::to_value(QuotaSample {
        windows: vec![QuotaWindow {
            limit: QuotaLimit {
                limit: limit.to_owned().into(),
                minutes,
                from_first_response,
            },
            used_percent: used,
            resets_at: polylogue_model::Timestamp::from_unix_ms(resets_at),
            status: status.map(str::to_owned),
        }],
        ..QuotaSample::default()
    })
    .unwrap()
}
const T0: i64 = 1_790_000_000_000;

fn tokens(input: u64, cached: u64, write: Option<u64>, output: u64) -> Usage {
    Usage {
        input: Some(input),
        cached_input: Some(cached),
        cache_write: write,
        output: Some(output),
        ..Usage::default()
    }
}

/// A model's response in `session` with its usage, as a parser reads it.
fn model_message(session: &str, id: &str, model: &str, at: i64, u: &Usage) -> Message {
    let mut message = message_in(session, id, Role::Assistant, at, vec![]);
    message.model = Some(model.into());
    message.usage = u.clone();
    message
}

#[test]
fn usage_keeps_the_unnamed_model_and_distinguishes_zero_from_unreported() {
    let mut w = WriterArchive::new();
    let id = "claude-code:usage";
    let mut unnamed = model_message(id, "claude-code:first", "", T0, &tokens(3, 0, None, 2));
    unnamed.model = None;
    unnamed.reported_cost_usd = Some(0.into());
    let free = model_message(
        id,
        "claude-code:second",
        "claude-3-haiku-20240307",
        T0 + 1,
        &tokens(0, 0, Some(0), 0),
    );
    w.write_session(session(id), vec![unnamed, free]);
    let pool = w.reads().unwrap();
    let r = pool.reader().unwrap();
    let selected = only(&w, id);
    let u = usage(&r, &selected).unwrap();
    assert_eq!(u.by_model.len(), 2);
    assert!(u.by_model[1].model.is_none());
    assert_eq!(u.tokens.input.tokens, 3);
    assert_eq!(u.tokens.cache_write.unknown_messages, 1);
    for amount in [&u.api_cost, &u.reported_cost] {
        assert_eq!(amount.known.unwrap().nusd(), 0);
        assert_eq!((amount.priced_messages, amount.unpriced_messages), (1, 1));
    }
    let one = &super::sessions(&r, &selected).unwrap()[0].own;
    assert_eq!(u.tokens, one.tokens);
    assert_eq!(u.api_cost, one.api_cost);
}

/// Costs are priced when read: two owners of one written archive under
/// different catalogs report different costs, a reopen under another
/// catalog changes the reported cost without writing the index, and a
/// response of a model the catalog does not know has an unknown cost, not
/// zero. The provider's reported charge is a recorded fact either way.
#[test]
fn catalog_changes_reported_cost_without_an_index_write_and_unpriced_stays_unknown() {
    use polylogue_model::Catalog;
    use std::sync::Arc;

    let root = tempfile::tempdir().unwrap();
    let left_root = root.path().join("left");
    let right_root = root.path().join("right");
    let catalog = |input, output| {
        let overrides =
            serde_json::from_value(json!({"synthetic-price": {"input": input, "output": output}}))
                .unwrap();
        Arc::new(Catalog::builtin().with_overrides(overrides))
    };
    let first = catalog(1, 2);
    let second = catalog(3, 6);
    assert_ne!(first.hash(), second.hash());
    let mut left = WriterArchive::priced_at(&left_root, Arc::clone(&first));
    let mut right = WriterArchive::priced_at(&right_root, Arc::clone(&second));
    let mut response = model_message(
        "claude-code:a",
        "claude-code:answer",
        "synthetic-price",
        T0,
        &tokens(10, 0, None, 2),
    );
    response.reported_cost_usd = serde_json::Number::from_f64(0.01);
    let unpriced = model_message(
        "claude-code:a",
        "claude-code:unpriced",
        "synthetic-unlisted",
        T0 + 1,
        &tokens(10, 0, None, 2),
    );
    left.write("a", vec![response.clone(), unpriced.clone()]);
    right.write("a", vec![response, unpriced]);
    left.writer.summarize().unwrap();
    let costs = |archive: &WriterArchive| {
        archive.rows(&format!(
            "SELECT m.id, {} AS cost_nusd, m.provider_cost_nusd AS reported_cost_nusd
             FROM message m ORDER BY m.id",
            crate::cost::COST
        ))
    };
    let assert_usage = |archive: &WriterArchive, expected| {
        let readers = archive.reads().unwrap();
        let reader = readers.reader().unwrap();
        let measured = usage(&reader, &Selection::default()).unwrap();
        assert_eq!(measured.api_cost.known.unwrap().nusd(), expected);
        assert_eq!(measured.api_cost.priced_messages, 1);
        assert_eq!(measured.api_cost.unpriced_messages, 1);
        assert_eq!(measured.reported_cost.known.unwrap().nusd(), 10_000_000);
    };
    let expected = |cost: i64| {
        [
            json!({"id":"claude-code:answer","cost_nusd":cost,"reported_cost_nusd":10_000_000}),
            json!({"id":"claude-code:unpriced","cost_nusd":null,"reported_cost_nusd":null}),
        ]
    };
    assert_eq!(left.archive.price_hash(), first.hash());
    assert_eq!(costs(&left), expected(14_000));
    assert_eq!(costs(&right), expected(42_000));
    assert_usage(&left, 14_000);
    assert_usage(&right, 42_000);

    drop(left);
    let index_file = || {
        let path = crate::paths::HomePaths::of(&left_root).index_db();
        let wal = path.with_extension("db-wal");
        (std::fs::read(&path).unwrap(), std::fs::read(&wal).ok())
    };
    let before = index_file();
    {
        let (reopened, _lock) =
            crate::Archive::open_with_catalog(&left_root, Arc::clone(&second), |_| {}).unwrap();
        assert_eq!(reopened.price_hash(), second.hash());
        let readers = crate::ReadPool::open(&reopened).unwrap();
        let reader = readers.reader().unwrap();
        let measured = usage(&reader, &Selection::default()).unwrap();
        assert_eq!(measured.api_cost.known.unwrap().nusd(), 42_000);
        assert_eq!(measured.api_cost.unpriced_messages, 1);
    }
    assert!(before == index_file(), "repricing wrote the index");
}

/// As [`model_message`], with the quota state the tool reported with it.
fn quota_message(
    session: &str,
    id: &str,
    model: &str,
    at: i64,
    u: &Usage,
    quota: serde_json::Value,
) -> Message {
    let mut message = model_message(session, id, model, at, u);
    message.production.quota = Some(serde_json::from_value(quota).unwrap());
    message
}

fn session(id: &str) -> Session {
    Session::new(SessionId::parse(id).unwrap(), SessionKind::Main)
}

#[test]
fn origins_share_the_rate_in_force_when_each_response_was_written() {
    let root = tempfile::tempdir().unwrap();
    let overrides = serde_json::from_value(json!({"synthetic-price": [
        {"input": 1, "output": 2},
        {"effective": "2026-01-01", "input": 3, "output": 4}
    ]}))
    .unwrap();
    let catalog = polylogue_model::Catalog::builtin().with_overrides(overrides);
    let mut w =
        WriterArchive::priced_at(&root.path().join("archive"), std::sync::Arc::new(catalog));
    let boundary = 1_767_225_600_000;
    for (id, name) in [
        ("claude-code:a", "synthetic-price"),
        ("codex:b", "vendor/synthetic-price"),
    ] {
        let messages = [boundary - 1, boundary]
            .into_iter()
            .map(|at| model_message(id, &format!("{id}-{at}"), name, at, &tokens(10, 0, None, 2)))
            .collect();
        w.write_session(session(id), messages);
    }
    let pool = w.reads().unwrap();
    let reader = pool.reader().unwrap();
    for id in ["claude-code:a", "codex:b"] {
        let report = usage(&reader, &only(&w, id)).unwrap();
        // Ten input and two output tokens at each rate, per origin.
        assert_eq!(report.api_cost.known, Some(Amount(14_000 + 38_000)));
    }
}

#[test]
fn measured_and_visible_web_usage_stay_separate() {
    let mut w = WriterArchive::new();
    for (id, metered) in [
        ("chatgpt:estimated", false),
        ("chatgpt:measured", true),
        ("claude-code:unmeasured", false),
    ] {
        let mut answer = message_in(
            id,
            &format!("{id}-answer"),
            Role::Assistant,
            T0 + 1,
            vec![Block::Text {
                text: "cedar".into(),
            }],
        );
        answer.model = Some("claude-opus-4-1".into());
        if metered {
            answer.usage = tokens(10, 0, Some(5), 8);
        }
        w.write_session(
            session(id),
            vec![
                message_in(
                    id,
                    &format!("{id}-prompt"),
                    Role::User,
                    T0,
                    vec![Block::Text { text: "oak".into() }],
                ),
                answer,
            ],
        );
    }
    let pool = w.reads().unwrap();
    let reader = pool.reader().unwrap();
    let report = usage(&reader, &Selection::default()).unwrap();
    assert_eq!(report.tokens.input.tokens, 10);
    assert_eq!(report.tokens.output.tokens, 8);
    assert_eq!(report.assumed_cache_lifetime, 1);
    let estimate = report.estimated.unwrap();
    assert_eq!(estimate.sessions, 1);
    assert_eq!(estimate.validity, "estimated");
    assert!(!estimate.cost_complete);
    // Each one-word block has a token for the word and one for its boundary.
    assert_eq!((estimate.input, estimate.output), (2, 2));
    // $15 and $75 per million tokens. Neither side is counted twice.
    assert_eq!(estimate.api_cost, Some(Amount(180_000)));
    assert_eq!(report.api_cost.known, Some(Amount(843_750)));
    assert!(
        usage(&reader, &only(&w, "chatgpt:measured"))
            .unwrap()
            .estimated
            .is_none()
    );
}

#[test]
fn a_response_without_visible_text_ends_the_pending_prompt() {
    let mut w = WriterArchive::new();
    let id = "chatgpt:unavailable";
    let prompt = message_in(
        id,
        "chatgpt:prompt",
        Role::User,
        T0,
        vec![Block::Text { text: "oak".into() }],
    );
    let mut empty = message_in(id, "chatgpt:empty", Role::Assistant, T0 + 1, vec![]);
    empty.model = Some("unknown-model".into());
    let mut reply = message_in(
        id,
        "chatgpt:reply",
        Role::Assistant,
        T0 + 2,
        vec![Block::Text {
            text: "cedar".into(),
        }],
    );
    reply.model = Some("claude-opus-4-1".into());
    w.write_session(session(id), vec![prompt, empty, reply]);
    let pool = w.reads().unwrap();
    let estimate = usage(&pool.reader().unwrap(), &Selection::default())
        .unwrap()
        .estimated
        .unwrap();
    assert_eq!(estimate.input, 2);
    // Only the visible output has a price on the second model.
    assert_eq!(estimate.api_cost, Some(Amount(150_000)));
}

#[test]
fn a_web_alias_does_not_establish_an_api_price() {
    let mut w = WriterArchive::new();
    let mut answer = message_in(
        "chatgpt:alias",
        "chatgpt:alias-answer",
        Role::Assistant,
        T0,
        vec![Block::Text { text: "oak".into() }],
    );
    answer.model = Some("sonnet".into());
    w.write_session(session("chatgpt:alias"), vec![answer]);
    let pool = w.reads().unwrap();
    let report = usage(&pool.reader().unwrap(), &Selection::default()).unwrap();
    let estimate = report.estimated.unwrap();
    assert!(estimate.output > 0);
    assert_eq!(estimate.api_cost, None);
    assert_eq!(report.api_cost.known, None);
}

#[test]
fn an_explicit_zero_long_lifetime_is_not_an_assumption() {
    let mut w = WriterArchive::new();
    let mut counts = tokens(10, 0, Some(5), 8);
    counts.cache_write_long = Some(0);
    w.write_session(
        session("claude-code:known"),
        vec![model_message(
            "claude-code:known",
            "claude-code:answer",
            "claude-opus-4-1",
            T0,
            &counts,
        )],
    );
    let pool = w.reads().unwrap();
    assert_eq!(
        usage(&pool.reader().unwrap(), &Selection::default())
            .unwrap()
            .assumed_cache_lifetime,
        0
    );
}

fn in_dir(id: &str, cwd: &str) -> Session {
    Session {
        cwd: vec![cwd.into()],
        ..session(id)
    }
}

/// The selection of one stored session.
fn only(w: &WriterArchive, id: &str) -> Selection<'static> {
    Selection::one(w.session_pk(id))
}

/// Each response's usage counts once; archive totals equal the sum
/// over distinct messages, whatever the sessions show.
#[test]
fn usage_counts_each_response_once() {
    let mut w = WriterArchive::new();
    w.write_session(
        session("claude-code:p"),
        vec![model_message(
            "claude-code:p",
            "claude-code:a",
            "claude-opus-4-1",
            T0,
            &tokens(10, 100, Some(5), 20),
        )],
    );
    w.links.push(link(
        LinkKind::Continuation,
        "claude-code:p",
        "claude-code:c",
    ));
    w.write_session(
        session("claude-code:c"),
        vec![model_message(
            "claude-code:c",
            "claude-code:b",
            "claude-opus-4-1",
            T0 + 1,
            &tokens(1, 2, Some(3), 4),
        )],
    );
    let pool = w.reads().unwrap();
    let r = pool.reader().unwrap();
    let u = usage(&r, &Selection::default()).unwrap();
    assert_eq!(
        (u.sessions, u.child_sessions, u.compaction_sessions),
        (2, 1, 0)
    );
    assert_eq!(u.session_scope, "all");
    let child = usage(&r, &only(&w, "claude-code:c")).unwrap();
    assert_eq!(
        (child.sessions, child.child_sessions, child.session_scope),
        (1, 1, "selected")
    );
    assert_eq!(u.messages, Some(2));
    assert_eq!(u.tokens.input.tokens, 11);
    assert_eq!(u.tokens.cached_input.tokens, 102);
    assert_eq!(u.tokens.cache_write.tokens, 8);
    assert_eq!(u.tokens.output.tokens, 24);
    // Reasoning was not reported apart: unknown for both, never zero.
    assert_eq!(u.tokens.reasoning.tokens, 0);
    assert_eq!(u.tokens.reasoning.unknown_messages, 2);
    let by_session: u64 = ["claude-code:p", "claude-code:c"]
        .into_iter()
        .map(|id| usage(&r, &only(&w, id)).unwrap().tokens.output.tokens)
        .sum();
    assert_eq!(by_session, u.tokens.output.tokens);
}

/// An unpriced model's cost is unknown, never 0, and totals say how
/// many messages are unpriced; a partly priced selection is partial; credits are
/// never added to USD.
#[test]
fn unpriced_models_stay_unknown_and_credits_stay_apart() {
    let mut w = WriterArchive::new();
    w.write_session(
        session("claude-code:priced"),
        vec![model_message(
            "claude-code:priced",
            "claude-code:p1",
            "claude-opus-4-1",
            T0,
            &tokens(1_000_000, 0, Some(0), 0),
        )],
    );
    let mut credits = sample("codex", 10_080, false, Some(10.0), T0 + DAY, None);
    credits["plan"] = json!("pro");
    credits["credits"] = json!("38816.6156015000");
    w.write_session(
        session("codex:unpriced"),
        vec![quota_message(
            "codex:unpriced",
            "codex:u1",
            "gpt-9-imaginary",
            T0,
            &tokens(5, 0, None, 5),
            credits,
        )],
    );
    w.write_session(
        session("claude-code:mixed"),
        vec![
            model_message(
                "claude-code:mixed",
                "claude-code:m1",
                "claude-opus-4-1",
                T0,
                &tokens(1_000_000, 0, Some(0), 0),
            ),
            model_message(
                "claude-code:mixed",
                "claude-code:m2",
                "gpt-9-imaginary",
                T0,
                &tokens(1, 0, None, 1),
            ),
        ],
    );
    let pool = w.reads().unwrap();
    let r = pool.reader().unwrap();

    let u = usage(&r, &only(&w, "codex:unpriced")).unwrap();
    assert_eq!(u.api_cost.known, None, "unpriced must be unknown, not 0");
    assert_eq!(u.api_cost.unpriced_messages, 1);
    assert_eq!(
        u.unpriced_models,
        vec![super::UnpricedModel {
            model: "gpt-9-imaginary".into(),
            reason: Unpriced::UnknownModel,
            count: 1,
            newest_at: Some(T0),
        }]
    );

    let m = usage(&r, &only(&w, "claude-code:mixed")).unwrap();
    assert!(m.api_cost.partial());
    assert_eq!(m.api_cost.known, Some(Amount(15_000_000_000)));
    assert_eq!(m.api_cost.unpriced_messages, 1);

    let all = usage(&r, &Selection::default()).unwrap();
    assert_eq!(all.api_cost.known, Some(Amount(30_000_000_000)));
    assert_eq!(all.api_cost.unpriced_messages, 2);

    // Status names the unpriced models of a recent window and why, with how
    // many responses name each and the newest of them.
    assert_eq!(
        super::unpriced_models_since(&r, T0).unwrap(),
        vec![super::UnpricedModel {
            model: "gpt-9-imaginary".into(),
            reason: Unpriced::UnknownModel,
            count: 2,
            newest_at: Some(T0),
        }]
    );
    assert_eq!(super::unpriced_models_since(&r, T0 + 1).unwrap(), vec![]);

    // Credits are reported in their own place, never as dollars.
    let o = quota::quota(&r, T0 + 1, KNOWN).unwrap();
    let codex = o.tools.iter().find(|t| t.tool == "codex").unwrap();
    assert_eq!(codex.credits.as_ref().unwrap().balance, "38816.6156015000");
    assert_eq!(codex.plan.as_deref(), Some("pro"));
    let window = &codex.windows[0];
    assert_eq!(window.usage.as_ref().unwrap().api_cost.known, None);
}

/// A response of a model the catalog prices is still unpriced when it
/// carries a kind of token the model's row has no rate for; status and
/// usage list it under its model with that reason (docs/measures.md,
/// Unpriced responses). A response with no token counts is unmeasured and
/// is not listed under a known model.
#[test]
fn a_token_kind_without_a_rate_is_listed_with_its_reason() {
    let mut w = WriterArchive::new();
    let mut fast = tokens(1_000, 0, None, 10);
    fast.service_tier = Some("ultrafast".into());
    w.write_session(
        session("direct-llm-api:run"),
        vec![
            // gpt-6-luna has no Ultrafast multiplier.
            model_message(
                "direct-llm-api:run",
                "direct-llm-api:t1",
                "gpt-6-luna",
                T0,
                &fast,
            ),
            // A response of a priced model with no token counts is
            // unmeasured and stays unlisted.
            model_message(
                "direct-llm-api:run",
                "direct-llm-api:t2",
                "claude-3-haiku-20240307",
                T0 + 1,
                &Usage::default(),
            ),
            model_message(
                "direct-llm-api:run",
                "direct-llm-api:t3",
                "gpt-5-mini",
                T0 + 2,
                &tokens(1_000, 0, Some(500), 10),
            ),
        ],
    );
    let pool = w.reads().unwrap();
    let r = pool.reader().unwrap();
    let expected = vec![
        super::UnpricedModel {
            model: "gpt-5-mini".into(),
            reason: Unpriced::NoRate {
                tokens: TokenKind::CacheWrite,
            },
            count: 1,
            newest_at: Some(T0 + 2),
        },
        super::UnpricedModel {
            model: "gpt-6-luna".into(),
            reason: Unpriced::Tier {
                tier: "ultrafast".into(),
            },
            count: 1,
            newest_at: Some(T0),
        },
    ];
    assert_eq!(super::unpriced_models_since(&r, T0).unwrap(), expected);
    let u = usage(&r, &Selection::default()).unwrap();
    assert_eq!(u.api_cost.unpriced_messages, 3);
    assert_eq!(u.unpriced_models, expected);
}

#[test]
fn missing_counts_only_report_unknown_models_alongside_measured_responses() {
    let mut w = WriterArchive::new();
    let id = "codex:unpriced-mixed";
    let measured = tokens(100, 0, None, 10);
    let mut partial = measured.clone();
    partial.output = None;
    w.write_session(
        session(id),
        vec![
            model_message(id, "codex:a", "missing-model", T0, &measured),
            model_message(id, "codex:b", "missing-model", T0 + 1, &Usage::default()),
            model_message(id, "codex:c", "missing-model", T0 + 2, &partial),
            model_message(id, "codex:d", "gpt-6-luna", T0 + 3, &partial),
        ],
    );
    let pool = w.reads().unwrap();
    let r = pool.reader().unwrap();
    let expected = vec![super::UnpricedModel {
        model: "missing-model".into(),
        reason: Unpriced::UnknownModel,
        count: 3,
        newest_at: Some(T0 + 2),
    }];
    assert_eq!(super::unpriced_models_since(&r, T0).unwrap(), expected);
    assert_eq!(
        usage(&r, &Selection::default()).unwrap().unpriced_models,
        expected
    );
    assert_eq!(
        super::unpriced_models_since(&r, T0 + 1).unwrap()[0].count,
        2
    );
}

/// Hiding a session never changes a usage figure; the figures say
/// a hidden session is included.
#[test]
fn hiding_never_changes_a_usage_figure() {
    let mut w = WriterArchive::new();
    w.write_session(
        session("claude-code:a"),
        vec![model_message(
            "claude-code:a",
            "claude-code:a1",
            "claude-opus-4-1",
            T0,
            &tokens(100, 0, Some(0), 10),
        )],
    );
    w.write_session(
        session("claude-code:b"),
        vec![model_message(
            "claude-code:b",
            "claude-code:b1",
            "claude-opus-4-1",
            T0 + 60_000,
            &tokens(200, 0, Some(0), 20),
        )],
    );
    let now = T0 + 120_000;
    let read = |w: &WriterArchive| {
        let pool = w.reads().unwrap();
        let r = pool.reader().unwrap();
        (
            usage(&r, &Selection::default()).unwrap(),
            quota::quota(&r, now, KNOWN).unwrap(),
        )
    };
    let (u0, o0) = read(&w);
    assert_eq!(u0.hidden_sessions, 0);
    w.note("hidden", None, None, "session:claude-code:b");
    let (u1, o1) = read(&w);
    assert_eq!(u1.hidden_sessions, 1);
    assert_eq!(
        (u0.tokens, u0.api_cost, u0.messages),
        (u1.tokens.clone(), u1.api_cost.clone(), u1.messages)
    );
    let five = |o: &quota::Quota| {
        o.tools[0]
            .windows
            .iter()
            .find(|w| w.window_minutes == quota::tests::FIVE_HOURS)
            .unwrap()
            .usage
            .clone()
            .unwrap()
    };
    assert_eq!(five(&o0).tokens, five(&o1).tokens);
    assert_eq!(five(&o1).hidden_sessions, 1);
}

#[test]
fn quota_reads_reported_windows_and_projects_exhaustion() {
    let mut w = WriterArchive::new();
    let reset = T0 + 3 * 3_600_000;
    let codex = [10.0, 30.0]
        .into_iter()
        .enumerate()
        .map(|(i, pct)| {
            quota_message(
                "codex:s",
                &format!("codex:c{i}"),
                "gpt-5",
                T0 + i as i64 * 3_600_000,
                &tokens(10, 0, None, 10),
                sample("codex", 300, false, Some(pct), reset, None),
            )
        })
        .collect();
    w.write_session(session("codex:s"), codex);
    let rejected = sample(
        "seven_day",
        10_080,
        false,
        Some(100.0),
        T0 + 2 * DAY,
        Some("rejected"),
    );
    w.write_session(
        session("claude-code:s"),
        vec![quota_message(
            "claude-code:s",
            "claude-code:x",
            "claude-opus-4-1",
            T0,
            &tokens(1, 0, Some(0), 1),
            rejected,
        )],
    );
    let pool = w.reads().unwrap();
    let r = pool.reader().unwrap();
    let o = quota::quota(&r, T0 + 3_600_000 + 1, KNOWN).unwrap();

    let cw = &o.tools.iter().find(|t| t.tool == "codex").unwrap().windows[0];
    assert_eq!(cw.source, quota::WindowSource::Reported);
    assert_eq!(
        (cw.used_percent, cw.remaining_percent),
        (Some(30.0), Some(70.0))
    );
    assert_eq!(cw.burn_percent_per_hour, Some(20.0));
    // 70% left at 20%/h runs out 3.5 h after the last report, after the
    // reset 2 h later: the window lasts.
    assert!(cw.lasts_to_reset);
    assert_eq!(cw.exhausted_at, None);

    let cc = o.tools.iter().find(|t| t.tool == "claude-code").unwrap();
    let week = cc
        .windows
        .iter()
        .find(|w| w.window_minutes == quota::tests::WEEK)
        .unwrap();
    assert_eq!(week.source, quota::WindowSource::Reported);
    assert_eq!(week.status.as_deref(), Some("rejected"));
    assert_eq!(week.exhausted_at, Some(T0));
    let five = cc
        .windows
        .iter()
        .find(|w| w.window_minutes == quota::tests::FIVE_HOURS)
        .unwrap();
    assert_eq!(five.source, quota::WindowSource::Inferred);
    assert_eq!(five.used_percent, None, "nothing reported: unknown, not 0");
}

/// Responses every two hours from half past the hour of `T0`, 21 of them,
/// each block starting at the hour of the first response after the previous
/// block ended: blocks begin at hours 0, 6, 12, ... of the chain. At 40.75 h
/// the window is 36 h to 41 h, though only responses of the last two
/// windows (from 30.75 h) would put it at 38 h to 43 h.
#[test]
fn the_five_hour_block_phase_follows_the_chain_start() {
    let hour = 3_600_000;
    let h0 = T0 - T0.rem_euclid(hour);
    let mut w = WriterArchive::new();
    let responses = (0..21)
        .map(|k| {
            model_message(
                "claude-code:s",
                &format!("claude-code:r{k}"),
                "claude-opus-4-1",
                h0 + hour / 2 + 2 * hour * k,
                &tokens(1, 0, Some(0), 1),
            )
        })
        .collect();
    w.write_session(session("claude-code:s"), responses);
    let pool = w.reads().unwrap();
    let r = pool.reader().unwrap();
    let o = quota::quota(&r, h0 + 40 * hour + 3 * hour / 4, KNOWN).unwrap();
    let five = o.tools[0]
        .windows
        .iter()
        .find(|w| w.window_minutes == quota::tests::FIVE_HOURS)
        .unwrap();
    assert_eq!(five.source, quota::WindowSource::Inferred);
    assert_eq!(
        (five.starts_at, five.resets_at),
        (h0 + 36 * hour, h0 + 41 * hour)
    );
}

/// A sample whose reset is earlier than the sample is ignored and counted;
/// the window shows the last valid sample.
#[test]
fn a_stale_sample_is_counted_and_never_shown() {
    let hour = 3_600_000;
    let mut w = WriterArchive::new();
    let codex = [
        (T0 + 2 * hour, 20.0, T0 + 4 * hour),
        (T0 + 3 * hour, 90.0, T0 + hour),
    ]
    .into_iter()
    .enumerate()
    .map(|(i, (at, pct, reset))| {
        quota_message(
            "codex:s",
            &format!("codex:c{i}"),
            "gpt-5",
            at,
            &tokens(10, 0, None, 10),
            sample("codex", 300, false, Some(pct), reset, None),
        )
    })
    .collect();
    w.write_session(session("codex:s"), codex);
    let pool = w.reads().unwrap();
    let r = pool.reader().unwrap();
    let o = quota::quota(&r, T0 + 3 * hour + 1, KNOWN).unwrap();
    let tool = o.tools.iter().find(|t| t.tool == "codex").unwrap();
    assert_eq!(serde_json::to_value(tool).unwrap()["stale_samples"], 1);
    assert_eq!(tool.windows[0].used_percent, Some(20.0));
}

#[test]
fn quota_projects_exhaustion_before_the_reset() {
    let mut w = WriterArchive::new();
    let reset = T0 + 3 * 3_600_000;
    let half_hour = 30 * 60_000;
    let codex = [80.0, 90.0]
        .into_iter()
        .enumerate()
        .map(|(i, pct)| {
            quota_message(
                "codex:s",
                &format!("codex:c{i}"),
                "gpt-5",
                T0 + i as i64 * half_hour,
                &tokens(10, 0, None, 10),
                sample("codex", 300, false, Some(pct), reset, None),
            )
        })
        .collect();
    w.write_session(session("codex:s"), codex);
    let pool = w.reads().unwrap();
    let r = pool.reader().unwrap();
    let o = quota::quota(&r, T0 + half_hour + 1, KNOWN).unwrap();
    let cw = &o.tools.iter().find(|t| t.tool == "codex").unwrap().windows[0];
    // 10 points in half an hour is 20%/h; the last 10% lasts another half hour.
    assert_eq!(cw.burn_percent_per_hour, Some(20.0));
    assert_eq!(cw.exhausted_at, Some(T0 + 2 * half_hour));
    assert!(!cw.lasts_to_reset);
}

#[test]
fn outcome_counts_use_the_call_clock_and_look_past_the_selection_for_later_evidence() {
    let mut w = WriterArchive::new();
    let id = "claude-code:outcomes";
    let mut rows = shell_runs(
        id,
        "claude-code:run",
        T0,
        &[
            ("early", Some(0)),
            ("unknown", None),
            ("pending", Some(0)),
            ("later", Some(0)),
        ],
    );
    rows.pop();
    rows.remove(5);
    w.write_session(session(id), rows);
    let pool = w.reads().unwrap();
    let reader = pool.reader().unwrap();
    let mut selection = only(&w, id);
    selection.since = Some(T0 + 1);
    selection.until = Some(T0 + 3);
    for pending in [0, 1] {
        let expected = tool_calls::Outcomes {
            unknown: 1,
            no_result: pending,
            passed_without_result: 1,
            ..Default::default()
        };
        assert_eq!(tool_calls::outcomes(&reader, &selection).unwrap(), expected);
        assert_eq!(
            tool_calls::transitions(&reader, &selection, 10)
                .unwrap()
                .outcomes,
            expected
        );
        selection.until = None;
    }
}

#[test]
fn unreadable_results_do_not_revisit_the_transcript() {
    let mut w = WriterArchive::new();
    let id = "claude-code:answered";
    let mut calls = vec![("ok", Some(0)); 128];
    calls.extend([("unreadable", None); 128]);
    w.write_session(session(id), shell_runs(id, "claude-code:run", T0, &calls));
    let pool = w.reads().unwrap();
    let reader = pool.reader().unwrap();
    let run = |start| {
        let mut selection = only(&w, id);
        selection.since = Some(start);
        selection.until = Some(start + 128);
        crate::fixture::steps(reader.conn().unwrap(), |_| {
            tool_calls::outcomes(&reader, &selection).unwrap()
        })
    };
    let (ok, known) = run(T0);
    let (unknown, recorded) = run(T0 + 128);
    assert_eq!(ok.ok, 128);
    assert_eq!(unknown.unknown, 128);
    eprintln!("outcomes: ok {known} steps, unreadable {recorded}");
    assert!(recorded < known * 2, "{recorded} vs {known}");
}

#[test]
fn transitions_measure_matches_hand_count() {
    let mut w = WriterArchive::new();
    let calls = [
        ("cargo test", false),
        ("cargo build", true),
        ("cargo test", true),
    ];
    w.write_session(
        session("claude-code:p"),
        shell_calls("claude-code:p", "claude-code:m", T0, &calls),
    );
    let pool = w.reads().unwrap();
    let r = pool.reader().unwrap();
    let p = tool_calls::transitions(&r, &Selection::default(), 10).unwrap();
    assert_eq!((p.sessions, p.calls), (1, 3));
    assert_eq!(p.outcomes.error, 1);
    assert_eq!(p.outcomes.ok, 2);
    assert_eq!(p.failure_examples.len(), 1);
    assert_eq!(p.common_sequences.len(), 1);
    let s = survival::first_failure(&r, &Selection::default(), false).unwrap();
    assert_eq!((s.sessions, s.events), (1, 1));
}

/// Tokens at two grains: a fork's figures with parents include what it shows
/// from its parent; its own figures hold only its own responses, so
/// own figures over sessions still add up to the archive's.
#[test]
fn a_fork_shows_its_parents_usage_at_the_logical_grain_only() {
    let mut w = WriterArchive::new();
    w.write_session(
        session("claude-code:p"),
        vec![
            model_message(
                "claude-code:p",
                "claude-code:a",
                "claude-opus-5-5",
                T0,
                &tokens(10, 0, None, 1),
            ),
            model_message(
                "claude-code:p",
                "claude-code:b",
                "claude-opus-5-5",
                T0 + 1,
                &tokens(20, 0, None, 2),
            ),
        ],
    );
    // The fork names the parent's message it branched from.
    w.links.push(polylogue_model::Link {
        branch_point: Some(polylogue_model::MessageId::parse("claude-code:b").unwrap()),
        ..link(LinkKind::Fork, "claude-code:p", "claude-code:c")
    });
    w.write_session(
        session("claude-code:c"),
        vec![model_message(
            "claude-code:c",
            "claude-code:d",
            "claude-opus-5-5",
            T0 + 2,
            &tokens(40, 0, None, 4),
        )],
    );
    let pool = w.reads().unwrap();
    let r = pool.reader().unwrap();
    let all = super::sessions(&r, &Selection::default()).unwrap();
    let get = |id: &str| all.iter().find(|s| s.session == id).unwrap();
    let (p, c) = (get("claude-code:p"), get("claude-code:c"));
    assert_eq!(
        (p.own.messages, p.with_parents.messages),
        (Some(2), Some(2)),
        "a session with no parent shows only its own"
    );
    assert_eq!(
        (c.own.messages, c.with_parents.messages),
        (Some(1), Some(3))
    );
    assert_eq!(c.own.tokens.input.tokens, 40);
    assert_eq!(c.with_parents.tokens.input.tokens, 70);
    let own: u64 = all.iter().map(|s| s.own.tokens.input.tokens).sum();
    assert_eq!(
        own,
        usage(&r, &Selection::default())
            .unwrap()
            .tokens
            .input
            .tokens
    );
    // Priced under the current catalog, at both grains.
    assert!(c.with_parents.api_cost.known.unwrap() > c.own.api_cost.known.unwrap());
}

/// One assistant message `id` making the shell calls `calls` (command, and
/// whether it succeeded) at `at`, then one result message per call.
fn shell_calls(session: &str, id: &str, at: i64, calls: &[(&str, bool)]) -> Vec<Message> {
    shell_runs(
        session,
        id,
        at,
        &calls
            .iter()
            .map(|&(command, ok)| (command, if ok { Some(0) } else { Some(1) }))
            .collect::<Vec<_>>(),
    )
}

/// As [`shell_calls`], each call with its exit code (`None`: its result's
/// status cannot be read); call `n` is made and answered at `at + n`.
fn shell_runs(session: &str, id: &str, at: i64, calls: &[(&str, Option<i64>)]) -> Vec<Message> {
    let mut messages = vec![];
    for (n, &(command, exit)) in calls.iter().enumerate() {
        let mut call = message_in(
            session,
            &format!("{id}-c{n}"),
            Role::Assistant,
            at + n as i64,
            vec![shell_block(&format!("{id}-t{n}"), command)],
        );
        call.model = Some("claude-opus-5-5".into());
        messages.push(call);
        let outcome = match exit {
            Some(0) => ToolOutcome::Ok,
            Some(code) => ToolOutcome::Error {
                reason: Some(ErrorReason::ExitCode(code)),
            },
            None => ToolOutcome::Unknown {
                reason: polylogue_model::UnknownReason::StatusFieldUnreadable,
            },
        };
        messages.push(message_in(
            session,
            &format!("{id}-r{n}"),
            Role::User,
            at + n as i64,
            vec![result_block(
                &format!("{id}-t{n}"),
                outcome,
                "synthetic output",
            )],
        ));
    }
    messages
}

/// Failing commands: per repository, commands whose latest decided run
/// failed; a later success resolves a failure, an unknown outcome decides
/// nothing, and two repositories never mix.
#[test]
fn failing_holds_commands_whose_latest_run_failed() {
    let mut w = WriterArchive::new();
    w.write_session(
        in_dir("claude-code:a1", "/work/a"),
        shell_runs(
            "claude-code:a1",
            "claude-code:m1",
            T0,
            &[("cargo test", Some(1)), ("cargo clippy", Some(1))],
        ),
    );
    w.write_session(
        in_dir("claude-code:a2", "/work/a"),
        shell_runs(
            "claude-code:a2",
            "claude-code:m2",
            T0 + DAY,
            &[
                ("cargo test", Some(0)),
                ("cargo clippy", Some(1)),
                ("cargo clippy", None),
            ],
        ),
    );
    w.write_session(
        in_dir("claude-code:b1", "/work/b"),
        shell_runs(
            "claude-code:b1",
            "claude-code:m3",
            T0 + 5,
            &[("cargo test", Some(1))],
        ),
    );
    let pool = w.reads().unwrap();
    let r = pool.reader().unwrap();
    let got: Vec<_> = tool_calls::failing_commands(&r, &Selection::default())
        .unwrap()
        .into_iter()
        .map(|u| (u.repository, u.command, u.failures_since_ok, u.session))
        .collect();
    assert_eq!(
        got,
        [
            (
                "cwd:/work/a".into(),
                "cargo clippy".into(),
                2,
                "claude-code:a2".into()
            ),
            (
                "cwd:/work/b".into(),
                "cargo test".into(),
                1,
                "claude-code:b1".into()
            ),
        ]
    );
}

fn failing_runs(runs: &[(&str, i64)]) -> Vec<tool_calls::FailingCommand> {
    let mut w = WriterArchive::new();
    let calls: Vec<_> = runs
        .iter()
        .map(|&(command, code)| (command, Some(code)))
        .collect();
    w.write_session(
        in_dir("test:commands", "/work/morrow"),
        shell_runs("test:commands", "test:calls", T0, &calls),
    );
    let pool = w.reads().unwrap();
    let reader = pool.reader().unwrap();
    tool_calls::failing_commands(&reader, &Selection::default()).unwrap()
}

#[test]
fn failing_ignores_inline_function_names() {
    let failures = failing_runs(&[("R=x; g(){ cd a; git -C b status; }; g", 1)]);
    assert_eq!(failures.len(), 1);
    assert_eq!(failures[0].command, "git status");
    assert_eq!(failures[0].exit_code, Some(1));
    assert_eq!(failures[0].failures_since_ok, 1);
}

#[test]
fn failing_ignores_grep_no_match() {
    assert_eq!(
        failing_runs(&[
            ("grep missing file", 1),
            ("egrep missing file", 1),
            ("fgrep missing file", 1),
            ("rg missing", 1),
            ("ag missing", 1),
            ("which missing", 1),
            ("test -e missing", 1),
            ("[ -e missing ]", 1),
            ("git -C repo grep missing", 1),
        ]),
        []
    );
    let failures = failing_runs(&[
        ("/usr/bin/grep pattern unreadable", 2),
        ("grep missing file", 1),
    ]);
    assert_eq!(failures.len(), 1);
    assert_eq!(failures[0].command, "grep");
    assert_eq!(failures[0].exit_code, Some(2));
    assert_eq!(failures[0].failures_since_ok, 1);
    assert_eq!(failures[0].last_ok_at, None);
}

#[test]
fn failing_reports_cargo_test_101() {
    let failures = failing_runs(&[("cargo test -p parser", 101)]);
    assert_eq!(failures.len(), 1);
    assert_eq!(failures[0].command, "cargo test");
    assert_eq!(failures[0].exit_code, Some(101));
    assert_eq!(failures[0].failures_since_ok, 1);
}

/// Ending on an unanswered prompt: an event only once the session has been
/// quiet for the quiet period; answered and recent sessions are censored;
/// sessions no human prompted are not in the cohort.
#[test]
fn an_unanswered_last_prompt_ends_a_session_only_after_it_goes_quiet() {
    let mut w = WriterArchive::new();
    let human = |session: &str, id: &str, at| {
        message_in(
            session,
            id,
            Role::User,
            at,
            vec![Block::Text {
                text: "a prompt".into(),
            }],
        )
    };
    let answer = |session: &str, id: &str, at| {
        model_message(session, id, "claude-opus-5-5", at, &tokens(1, 0, None, 1))
    };
    let now = T0 + 10 * DAY;
    w.write_session(
        session("claude-code:answered"),
        vec![
            human("claude-code:answered", "claude-code:h1", T0),
            answer("claude-code:answered", "claude-code:a1", T0 + 60_000),
        ],
    );
    w.write_session(
        session("claude-code:left"),
        vec![
            human("claude-code:left", "claude-code:h2", T0),
            answer("claude-code:left", "claude-code:a2", T0 + 60_000),
            human("claude-code:left", "claude-code:h3", T0 + 120_000),
        ],
    );
    w.write_session(
        session("claude-code:recent"),
        vec![human("claude-code:recent", "claude-code:h4", now - 60_000)],
    );
    w.write_session(
        session("claude-code:sub"),
        vec![answer("claude-code:sub", "claude-code:a4", T0)],
    );
    let pool = w.reads().unwrap();
    let r = pool.reader().unwrap();
    let s = survival::unanswered_end(&r, &Selection::default(), now).unwrap();
    assert_eq!(
        (s.sessions, s.events, s.censored, s.unmeasured),
        (3, 1, 2, 1)
    );
}

/// Survival reads per-session facts, which carry no message times, so a
/// time-bounded selection is refused rather than silently ignored.
#[test]
fn survival_refuses_a_time_bounded_scope() {
    let w = WriterArchive::new();
    let pool = w.reads().unwrap();
    let r = pool.reader().unwrap();
    let selection = Selection {
        since: Some(T0),
        ..Selection::default()
    };
    assert!(survival::first_failure(&r, &selection, false).is_err());
}

/// Status's quota: each limit's newest reading within its window, a
/// declared limit nothing reported as `no_reading`, and a measurement whose
/// window has ended as `window_reset` (docs/operations.md#status).
#[test]
fn current_windows_hold_the_newest_reading_of_each_limit() {
    use quota::{CurrentUse, CurrentWindow, NotMeasured};
    let ts = |ms| polylogue_model::Timestamp::from_unix_ms(ms).unwrap();
    let minute = 60_000;
    let hour = 60 * minute;
    let mut w = WriterArchive::new();
    let codex = [("codex:a", T0, 10.0), ("codex:b", T0 + 30 * minute, 25.0)]
        .into_iter()
        .map(|(id, at, used)| {
            quota_message(
                "codex:s",
                id,
                "gpt-5",
                at,
                &tokens(1, 0, None, 1),
                sample("codex", 300, false, Some(used), T0 + 2 * hour, None),
            )
        })
        .collect();
    w.write_session(session("codex:s"), codex);
    let rejected = sample(
        "seven_day",
        10_080,
        false,
        Some(100.0),
        T0 + 2 * DAY,
        Some("rejected"),
    );
    w.write_session(
        session("claude-code:s"),
        vec![quota_message(
            "claude-code:s",
            "claude-code:x",
            "claude-opus-4-1",
            T0 + 10 * minute,
            &tokens(1, 0, Some(0), 1),
            rejected,
        )],
    );
    let pool = w.reads().unwrap();
    let r = pool.reader().unwrap();
    let window = |tool: &str, limit: &str, minutes, state| CurrentWindow {
        tool: tool.into(),
        limit: limit.into(),
        window_minutes: minutes,
        state,
    };
    let five_hour = window(
        "claude-code",
        "five_hour",
        300,
        CurrentUse::NotMeasured {
            reason: NotMeasured::NoSample,
        },
    );
    let seven_day = window(
        "claude-code",
        "seven_day",
        10_080,
        CurrentUse::Measured {
            used_percent: 100.0,
            measured_at: ts(T0 + 10 * minute),
            resets_at: Some(ts(T0 + 2 * DAY)),
            status: Some("rejected".into()),
        },
    );
    assert_eq!(
        quota::current_cached(&r, T0 + hour, KNOWN, &mut Default::default()).unwrap(),
        vec![
            five_hour.clone(),
            seven_day.clone(),
            window(
                "codex",
                "codex",
                300,
                CurrentUse::Measured {
                    used_percent: 25.0,
                    measured_at: ts(T0 + 30 * minute),
                    resets_at: Some(ts(T0 + 2 * hour)),
                    status: None,
                },
            ),
        ]
    );
    assert_eq!(
        quota::current_cached(&r, T0 + 3 * hour, KNOWN, &mut Default::default()).unwrap(),
        vec![
            five_hour,
            seven_day,
            window(
                "codex",
                "codex",
                300,
                CurrentUse::NotMeasured {
                    reason: NotMeasured::WindowReset,
                },
            ),
        ]
    );
    // Eight days on, nothing is within the longest window.
    assert_eq!(
        quota::current_cached(&r, T0 + 8 * DAY, KNOWN, &mut Default::default())
            .unwrap()
            .into_iter()
            .map(|window| (window.tool, window.limit, window.state))
            .collect::<Vec<_>>(),
        vec![
            (
                "claude-code".to_owned(),
                "five_hour".to_owned(),
                CurrentUse::NotMeasured {
                    reason: NotMeasured::NoSample
                }
            ),
            (
                "claude-code".to_owned(),
                "seven_day".to_owned(),
                CurrentUse::NotMeasured {
                    reason: NotMeasured::NoSample
                }
            ),
        ]
    );
}

mod reports;

#[test]
fn measured_order_seeks_the_requested_ordinal_and_releases_failed_scopes() {
    use super::{Access, Grain, Page, Paging};
    use rusqlite::StatementStatus;
    let mut archive = WriterArchive::new();
    for n in 0..6 {
        let id = format!("codex:scope-{n}");
        archive.write_session(
            crate::fixture::query_archives::session(&id),
            vec![message_in(
                &id,
                &format!("{id}-msg"),
                Role::User,
                0,
                vec![Block::Text {
                    text: "example".into(),
                }],
            )],
        );
    }
    let pool = archive.reads().unwrap();
    let reader = pool.reader().unwrap();
    let opts = crate::fixture::options::query_options("2026-10-07T10:00:00Z", "UTC", 0, &["codex"]);
    let prepared = reader
        .prepare_query_selection("sessions | sort by id desc | measure time", &opts)
        .unwrap();
    let attempt = |abort: bool| {
        reader.with_selection(&prepared, |program| {
            reader.with_measure(
                program,
                Grain::Sessions,
                Access::Page(Paging::Sessions),
                Page {
                    offset: 4,
                    size: Some(1),
                    after: Some(&[json!(4)]),
                },
                |scope| {
                    if abort {
                        return Err(crate::StoreError::ReadDeadlineExceeded);
                    }
                    let (page, params) = scope.session_page()?;
                    let mut statement = reader.conn()?.prepare(&format!("SELECT s.id {page}"))?;
                    let rows = statement
                        .query_map(rusqlite::params_from_iter(params.iter()), |r| {
                            r.get::<_, String>(0)
                        })?
                        .collect::<rusqlite::Result<Vec<_>>>()?;
                    assert_eq!(rows, ["codex:scope-1"]);
                    assert_eq!(statement.get_status(StatementStatus::FullscanStep), 0);
                    Ok(scope.page_end())
                },
            )
        })
    };
    assert!(matches!(
        attempt(true),
        Err(crate::StoreError::ReadDeadlineExceeded)
    ));
    assert_eq!(attempt(false).unwrap(), (5, 6));
    assert_eq!(attempt(false).unwrap(), (5, 6));
}

#[test]
fn recorded_retries_survive_missing_and_equal_times() {
    let mut w = WriterArchive::new();
    let s = "test:retry";
    let mut messages = shell_runs(
        s,
        "test:retry-call",
        T0,
        &[
            ("cargo test", Some(1)),
            ("cargo test", Some(0)),
            ("cargo test", Some(1)),
            ("cargo test", Some(0)),
        ],
    );
    for m in &mut messages[2..4] {
        m.at = polylogue_model::Timestamp::from_unix_ms(T0);
    }
    for m in &mut messages[6..] {
        m.at = None;
        m.at_quality = polylogue_model::TimeQuality::Unknown;
        m.at_precision = None;
        m.at_until = None;
    }
    w.write_session(in_dir(s, "/work/morrow"), messages);
    let pool = w.reads().unwrap();
    let r = pool.reader().unwrap();
    assert!(
        tool_calls::failing_commands(&r, &Selection::default())
            .unwrap()
            .is_empty()
    );
    let pairs = tool_calls::reruns(&r, &Selection::default(), "").unwrap();
    assert_eq!(pairs.len(), 2);
    assert_eq!(pairs[0].elapsed_ms, Some(0));
    assert_eq!(pairs[1].elapsed_ms, None);
    assert_eq!(pairs[1].outcome, "later passed");
}

#[test]
fn quota_tiny_burn_lasts_to_reset() {
    let mut w = WriterArchive::new();
    let reset = T0 + 3 * 3_600_000;
    let half_hour = 30 * 60_000;
    let codex = [12.3, 12.30000000000001]
        .into_iter()
        .enumerate()
        .map(|(i, pct)| {
            quota_message(
                "codex:s",
                &format!("codex:c{i}"),
                "gpt-5",
                T0 + i as i64 * half_hour,
                &tokens(10, 0, None, 10),
                sample("codex", 300, false, Some(pct), reset, None),
            )
        })
        .collect();
    w.write_session(session("codex:s"), codex);
    let pool = w.reads().unwrap();
    let r = pool.reader().unwrap();
    let o = quota::quota(&r, T0 + half_hour + 1, KNOWN).unwrap();
    let cw = &o.tools.iter().find(|t| t.tool == "codex").unwrap().windows[0];
    assert!(cw.burn_percent_per_hour.unwrap() > 0.0);
    assert_eq!(cw.exhausted_at, None);
    assert!(cw.lasts_to_reset);
}

#[test]
fn hooks_measure_lists_declared_events() {
    use crate::fixture::writer::hook_event;
    let mut archive = WriterArchive::new();
    let id = "claude-code:hooks";
    archive.write_sessions_with_events([(
        session(id),
        vec![],
        vec![
            hook_event(id, "SessionStart", T0),
            hook_event(id, "SessionStart", T0 + 8 * DAY),
        ],
    )]);
    let pool = archive.reads().unwrap();
    let reader = pool.reader().unwrap();
    let report = super::hooks::hooks(&reader, &Selection::default(), T0 + 9 * DAY).unwrap();
    let start = report
        .events
        .iter()
        .find(|row| row.harness == "claude-code" && row.event == "SessionStart")
        .unwrap();
    assert!(start.declared);
    assert_eq!(
        (
            start.seen,
            start.seen_recently,
            start.last_seen,
            start.sessions_with_event
        ),
        (2, 1, Some(T0 + 8 * DAY), 1)
    );
    for name in ["claude-code", "codex", "gemini-cli"] {
        assert!(
            report
                .events
                .iter()
                .any(|e| e.harness == name && e.declared && e.seen == 0 && e.last_seen.is_none())
        );
    }
}

#[test]
fn an_untimed_failure_is_not_a_censored_session() {
    let mut w = WriterArchive::new();
    for (id, ok) in [("claude-code:failed", false), ("claude-code:passed", true)] {
        let mut messages = shell_calls(id, id, T0, &[("cargo check", true), ("cargo test", ok)]);
        let call = &mut messages[2];
        call.at = None;
        call.at_quality = polylogue_model::TimeQuality::Unknown;
        call.at_precision = None;
        call.at_until = None;
        w.write_session(session(id), messages);
        let pool = w.reads().unwrap();
        let r = pool.reader().unwrap();
        for turns in [true, false] {
            let s = survival::first_failure(&r, &Selection::default(), turns).unwrap();
            assert_eq!(
                (s.events, s.unmeasured, s.censored, s.pending),
                (0, 1, u64::from(ok), 0)
            );
        }
    }
}

#[test]
fn status_skips_priced_sessions_but_resolves_uncertain_days_from_the_rows() {
    let mut w = WriterArchive::new();
    let measured = tokens(80, 0, None, 20);
    let missing = Usage::default();
    let known = "codex:known";
    w.write_session(
        session(known),
        (0..512)
            .map(|i| {
                model_message(
                    known,
                    &format!("codex:k{i}"),
                    "gpt-6-luna",
                    T0 + i,
                    if i % 2 == 0 { &measured } else { &missing },
                )
            })
            .collect(),
    );
    let other = "codex:unknown";
    w.write_session(
        session(other),
        vec![
            model_message(other, "codex:before", "not-priced", T0 - 1, &measured),
            model_message(
                other,
                "codex:after",
                "not-priced",
                T0 + 1,
                &Usage::default(),
            ),
        ],
    );
    let run = || {
        let pool = w.reads().unwrap();
        let r = pool.reader().unwrap();
        crate::fixture::steps(r.conn().unwrap(), |_| {
            super::unpriced_models_since(&r, T0).unwrap()
        })
    };
    let (answer, fast) = run();
    assert_eq!(answer.len(), 1);
    assert_eq!((answer[0].count, answer[0].newest_at), (1, Some(T0 + 1)));
    let db = crate::archive::open_write(&w.archive.index_db(), 64).unwrap();
    db.execute_batch(
        "DELETE FROM session_tokens;
        INSERT INTO summary_pending(session_pk,from_order) SELECT pk,X'' FROM session",
    )
    .unwrap();
    let (raw, slow) = run();
    assert_eq!(answer, raw);
    eprintln!("status pricing: current {fast}, stale {slow} steps");
    assert!(fast * 4 < slow, "{fast} vs {slow}");
}

#[test]
fn status_counts_older_unknowns_only_after_finding_an_exact_newest_response() {
    let mut w = WriterArchive::new();
    let at = T0 + DAY;
    let reply = |id: &str, suffix: &str, time| {
        model_message(
            id,
            &format!("{id}-{suffix}"),
            "missing-a",
            time,
            &Usage::default(),
        )
    };
    let bulk = "codex:bulk";
    w.write_session(
        session(bulk),
        (0..512)
            .map(|i| reply(bulk, &i.to_string(), at + i))
            .collect(),
    );

    // The latest start can come before the last row, and a coarse period
    // ending after that start does not move it. Undated rows are excluded.
    let export = "gemini:export";
    let mut coarse = reply(export, "coarse", at);
    coarse.at_precision = Some(polylogue_model::Precision::Bounded);
    coarse.at_until = polylogue_model::Timestamp::from_unix_ms(at + DAY);
    let mut missing = reply(export, "undated", at);
    missing.at = None;
    missing.at_quality = polylogue_model::TimeQuality::Unknown;
    missing.at_precision = None;
    missing.at_until = None;
    w.write_export_from(
        "export",
        "gemini-app",
        session(export),
        vec![reply(export, "latest", at + 900), coarse, missing],
    );

    let clipped = "codex:clipped";
    w.write_session(
        session(clipped),
        vec![
            reply(clipped, "before", T0 - 1),
            reply(clipped, "inside", T0),
        ],
    );
    let mixed = "codex:mixed";
    w.write_session(
        session(mixed),
        vec![
            reply(mixed, "first", at),
            model_message(
                mixed,
                "codex:other-model",
                "missing-b",
                at + 1,
                &Usage::default(),
            ),
        ],
    );
    for page in ["codex:page-a", "codex:page-b"] {
        w.write_session(session(page), vec![reply(page, "copy", at)]);
    }
    let db = crate::archive::open_write(&w.archive.index_db(), 64).unwrap();
    db.execute_batch(
        "INSERT INTO session_url(session_pk,url,row_key)
         SELECT pk,'https://example.test/conversation',X'01' FROM session WHERE id LIKE 'codex:page-%';
         UPDATE message_parse SET response_key='copied-answer' WHERE message_pk IN
           (SELECT pk FROM message WHERE id LIKE 'codex:page-%');"
    ).unwrap();
    let run = || {
        let pool = w.reads().unwrap();
        let r = pool.reader().unwrap();
        crate::fixture::steps(r.conn().unwrap(), |_| {
            super::unpriced_models_since(&r, T0).unwrap()
        })
    };
    let (answer, fast) = run();
    assert_eq!(answer.len(), 2);
    assert_eq!(
        (answer[0].count, answer[0].newest_at),
        (517, Some(at + 900))
    );
    assert_eq!((answer[1].count, answer[1].newest_at), (1, Some(at + 1)));
    db.execute_batch(
        "INSERT INTO summary_pending(session_pk,from_order) SELECT pk,X'' FROM session;
         UPDATE session SET last_active_at=0 WHERE id='gemini:export';
         DELETE FROM session_tokens;",
    )
    .unwrap();
    let (direct, slow) = run();
    assert_eq!(answer, direct);
    eprintln!("status unknowns: grouped {fast}, stale {slow} steps");
    assert!(fast * 2 < slow, "{fast} vs {slow}");
}

#[test]
fn broad_outcomes_count_only_selected_exceptions_and_keep_late_evidence() {
    let mut w = WriterArchive::new();
    let id = "claude-code:many";
    let mut calls = vec![("done", Some(0)); 1030];
    calls[0] = ("before", Some(1));
    calls[19] = ("failure", Some(1));
    calls[96] = ("unreadable", None);
    calls[1028] = ("passed", None);
    calls[1029] = ("later", Some(1));
    let mut rows = shell_runs(id, "claude-code:many-run", T0, &calls);
    rows.remove(2 * 1028 + 1);
    w.write_session(session(id), rows);
    let other = "claude-code:other";
    w.write_session(
        session(other),
        shell_runs(
            other,
            "claude-code:other-run",
            T0 + 1,
            &[("excluded", Some(1))],
        ),
    );
    // The writer knows three outcomes. Unfamiliar stored values on
    // either side of error and ok must still agree with a direct read.
    // Restore the writer's rows before another write checks its summaries.
    let pk = w.session_pk(id);
    let path = w.archive.index_db();
    let unusual = |inject: bool| {
        let db = crate::archive::open_write(&path, 64).unwrap();
        for (offset, value) in [(10, "cancelled"), (11, "lost"), (12, "skipped")] {
            assert_eq!(
                db.execute(
                    "UPDATE tool_call SET outcome=?1 WHERE session_pk=?2 AND at=?3",
                    rusqlite::params![if inject { value } else { "ok" }, pk, T0 + offset],
                )
                .unwrap(),
                1
            );
        }
    };
    let pool = w.reads().unwrap();
    unusual(true);
    let reader = pool.reader().unwrap();
    let mut narrow = only(&w, id);
    narrow.since = Some(T0 + 1);
    narrow.until = Some(T0 + 1029);
    let params = [crate::SqlValue::Int(w.session_pk(id))];
    let broad = Selection {
        members: super::Members::Query("SELECT ?1", &params),
        ..narrow.clone()
    };
    let measure = |scope| {
        crate::fixture::steps(reader.conn().unwrap(), |_| {
            tool_calls::outcomes(&reader, scope).unwrap()
        })
    };
    let (expected, full) = measure(&narrow);
    let (actual, fast) = measure(&broad);
    assert_eq!(
        expected,
        tool_calls::Outcomes {
            ok: 1022,
            error: 1,
            unknown: 4,
            passed_without_result: 1,
            no_result: 0
        }
    );
    assert_eq!(actual, expected);
    eprintln!("outcome selection {full}->{fast} VM steps");
    assert!(fast < full);
    drop(reader);
    unusual(false);

    // Even many exceptions outside the measured window must not
    // send the adaptive probe back to the full rows.
    let old = "claude-code:old";
    w.write_session(
        session(old),
        shell_runs(
            old,
            "claude-code:old-failure",
            T0 - DAY,
            &[("excluded", Some(1)); 150],
        ),
    );
    unusual(true);
    let reader = pool.reader().unwrap();
    let (bounded, steps) = crate::fixture::steps(reader.conn().unwrap(), |_| {
        tool_calls::outcomes(&reader, &broad).unwrap()
    });
    assert_eq!(bounded, expected);
    assert!(steps < full, "{steps} vs {full}");
    // Inserting 150 older errors must cost less than visiting each once.
    eprintln!("outcome selection with older errors {fast}->{steps} VM steps");
    assert!(steps < fast + 150, "{steps} vs {fast}");
    drop(reader);
    unusual(false);

    // Enough unrelated failures make the exception scan unattractive.
    // They must change neither the answer nor its time boundaries.
    let failures = "claude-code:failures";
    w.write_session(
        session(failures),
        shell_runs(
            failures,
            "claude-code:other-failure",
            T0,
            &[("excluded", Some(1)); 150],
        ),
    );
    unusual(true);
    let reader = pool.reader().unwrap();
    assert_eq!(tool_calls::outcomes(&reader, &broad).unwrap(), expected);
    let all = tool_calls::outcomes(&reader, &Selection::default()).unwrap();
    assert_eq!(all.error, 304);
    drop(reader);
    unusual(false);
}

#[test]
fn outcomes_skip_error_rows_only_when_the_whole_window_is_selected() {
    let mut w = WriterArchive::new();
    let id = "claude-code:whole";
    let command = "x".repeat(1024);
    let mut calls = vec![(command.as_str(), Some(0)); 1536];
    for i in (0..calls.len()).step_by(10) {
        calls[i].1 = Some(1);
    }
    calls[2].1 = None;
    w.write_session(
        session(id),
        shell_runs(id, "claude-code:whole-run", T0, &calls),
    );
    let other = "claude-code:late";
    w.write_session(
        session(other),
        shell_runs(
            other,
            "claude-code:late-run",
            T0 + 1400,
            &[("late", Some(1))],
        ),
    );
    w.writer.stop();
    let pk = w.session_pk(id);
    let db = crate::archive::open_write(&w.archive.index_db(), 64).unwrap();
    // Inactive and script-run calls still count. Unexpected outcomes and
    // stored reasons use the same classification as a one-session read.
    db.execute_batch(
        "UPDATE message SET on_active_path=0;
         UPDATE tool_call SET run_by_script=1,action='code';
         UPDATE tool_call SET outcome='unfamiliar' WHERE call_id='claude-code:whole-run-t3';
         UPDATE tool_call SET outcome_reason='no_result' WHERE outcome='unknown';",
    )
    .unwrap();
    let run = |stored, until| {
        let pool = w.reads().unwrap();
        let reader = pool.reader().unwrap();
        reader
            .conn()
            .unwrap()
            .execute_batch(
                "CREATE TEMP TABLE measure_member(pk INTEGER PRIMARY KEY) STRICT;
             INSERT INTO measure_member SELECT pk FROM session WHERE id='claude-code:whole';",
            )
            .unwrap();
        let selection = Selection {
            members: if stored {
                super::Members::Stored { with_ids: false }
            } else {
                super::Members::Query("SELECT pk FROM temp.measure_member", &[])
            },
            since: Some(T0),
            until: Some(until),
            ..Selection::default()
        };
        reader.take_page_reads().unwrap();
        let (answer, steps) = crate::fixture::steps(reader.conn().unwrap(), |_| {
            tool_calls::outcomes(&reader, &selection).unwrap()
        });
        (answer, steps, reader.take_page_reads().unwrap())
    };
    for size in [1400, 1536] {
        let until = T0 + size;
        let (actual, steps, pages) = run(true, until);
        let (baseline, direct, reads) = run(false, until);
        let mut one = Selection::one(pk);
        one.since = Some(T0);
        one.until = Some(until);
        let pool = w.reads().unwrap();
        let reader = pool.reader().unwrap();
        let expected = tool_calls::outcomes(&reader, &one).unwrap();
        assert_eq!(expected.unknown, 1);
        assert_eq!(expected.no_result, 1);
        assert_eq!(baseline, expected);
        assert_eq!(actual, expected);
        eprintln!(
            "{size} calls: original {direct} steps/{reads} pages, planned {steps} steps/{pages} pages"
        );
        if size == 1400 {
            assert!(pages * 2 < reads, "{pages} vs {reads}");
        } else {
            // The one omitted failure comes after the prefix probe.
            assert_eq!(actual.error, 154);
        }
    }
}
