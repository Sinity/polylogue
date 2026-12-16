use super::*;
use crate::fixture::writer::{WriterArchive, event, message_in};
use polylogue_model::{Message, Role, Session, SessionId, SessionKind, Usage};
use serde_json::json;
const START: i64 = 1_777_593_600_000;

fn plan(name: &str, budget: Option<Budget>) -> Plan {
    Plan {
        name: name.into(),
        origin: "codex".into(),
        cycle_anchor_day: Some(1),
        price_nusd: Some(31_000_000_000),
        budget,
    }
}
fn setting_at(f: &WriterArchive, at: i64, plan: &Plan) {
    setting(f, at, "plan.example", &serde_json::to_string(plan).unwrap());
}
/// A setting the operator accepted at `at` ms.
fn setting(f: &WriterArchive, at: i64, key: &str, value: &str) {
    f.user_at(
        polylogue_model::user::UserWrite::SetSetting {
            key: key.into(),
            value: value.into(),
            machine: None,
        },
        polylogue_model::Timestamp::from_unix_ms(at).unwrap(),
    )
    .unwrap();
}
/// A priced model: 250 nano-USD an input token, so every cost below is a
/// multiple of 250 nano-USD.
const PRICED: &str = "claude-3-haiku-20240307";
const TOKEN_NUSD: i64 = 250;
fn session(id: &str) -> Session {
    Session::new(SessionId::parse(id).unwrap(), SessionKind::Main)
}
/// A response `id` of `session` (full ID) at `at` ms (None: untimed) whose
/// cost is `tokens` input tokens of the priced model, or unknown when
/// `tokens` is None (no model, no usage).
fn observed(session: &str, id: &str, at: Option<i64>, tokens: Option<u64>) -> Message {
    let mut message = message_in(
        session,
        &format!("{session}-{id}"),
        Role::Assistant,
        at.unwrap_or(0),
        vec![],
    );
    if at.is_none() {
        message.at = None;
        message.at_quality = polylogue_model::TimeQuality::Unknown;
        message.at_precision = None;
        message.at_until = None;
    }
    if let Some(tokens) = tokens {
        message.model = Some(PRICED.into());
        message.usage = Usage {
            input: Some(tokens),
            output: Some(0),
            ..Usage::default()
        };
    }
    message
}
fn projection(values: &[i64], method: &str) -> Projection {
    let mut a = Amounts::default();
    for (i, n) in values.iter().enumerate() {
        a.add(i as i64 * DAY, Some(*n), 1, 0).unwrap();
    }
    project(&a, 0, 10 * DAY, 30 * DAY, method).unwrap()
}

#[test]
fn archive_plan_history_ignores_unrelated_host_settings_and_future_terms() {
    let f = WriterArchive::new();
    setting_at(&f, START, &plan("first", None));
    setting(
        &f,
        START + 5 * DAY,
        "signal.quiet_hours",
        r#"{"from":1320,"to":420}"#,
    );
    setting_at(&f, START + 10 * DAY, &plan("second", None));
    setting_at(&f, START + 20 * DAY, &plan("future", None));
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    let answer = outlook(&reader, &Selection::default(), START + 15 * DAY, "example").unwrap();
    assert_eq!(
        answer
            .segments
            .iter()
            .map(|s| (
                s.plan.name.as_str(),
                s.setting_at,
                s.from,
                s.until,
                s.active
            ))
            .collect::<Vec<_>>(),
        vec![
            ("first", START, START, START + 10 * DAY, false),
            (
                "second",
                START + 10 * DAY,
                START + 10 * DAY,
                START + 15 * DAY,
                true
            ),
        ]
    );
    assert_eq!(
        answer.window.as_ref().map(|w| (w.start, w.end)),
        Some((START, START + 31 * DAY))
    );
}

#[test]
fn projections_preserve_history_zero_elapsed_and_recent_spike() {
    assert_eq!(
        project(&Amounts::default(), 0, 0, 30 * DAY, "linear")
            .unwrap()
            .projected,
        None
    );
    let mut zero = Amounts::default();
    zero.add(0, Some(0), 1, 0).unwrap();
    assert_eq!(
        project(&zero, 0, 0, 30 * DAY, "linear").unwrap().projected,
        Some(0)
    );
    assert_eq!(projection(&[100; 10], "linear").projected, Some(3000));
    assert_eq!(
        projection(&[100; 10], "trailing-7d-mean").projected,
        Some(3000)
    );
    let mut spike = [0; 10];
    spike[9] = 700;
    assert_eq!(projection(&spike, "trailing-7d-mean").projected, Some(2700));
    assert_eq!(projection(&spike, "linear").projected, Some(2100));
    assert!(validate_method("linear").is_ok());
    assert!(validate_method("trailing-7d-mean").is_ok());
}

/// Days without usage count as zero in the trailing mean: usage of 100 on
/// days 1, 5 and 9 is 200 over the last seven days, not 300 over three.
#[test]
fn trailing_mean_counts_days_without_usage() {
    let mut a = Amounts::default();
    for day in [1, 5, 9] {
        a.add(day * DAY, Some(100), 1, 0).unwrap();
    }
    let projection = project(&a, 0, 10 * DAY, 30 * DAY, "trailing-7d-mean").unwrap();
    assert_eq!(projection.used, Some(300));
    assert_eq!(projection.projected, Some(300 + 200 * 20 / 7));
    // A segment younger than seven days averages over its own length.
    let young = project(&a, 7 * DAY, 10 * DAY, 30 * DAY, "trailing-7d-mean").unwrap();
    assert_eq!(young.projected, Some(300 + 100 * 20 / 3));
}

#[test]
fn monthly_window_clamps_anchors_and_excludes_cycle_end() {
    let w = window(START + 10 * DAY, 1).unwrap();
    assert_eq!((w.start, w.end), (START, START + 31 * DAY));
    assert_eq!(window(w.end, 1).unwrap().start, w.end);
    let feb = "2026-02-28T12:00:00Z"
        .parse::<jiff::Timestamp>()
        .unwrap()
        .as_millisecond();
    let w = window(feb, 31).unwrap();
    assert_eq!(
        jiff::Timestamp::from_millisecond(w.start)
            .unwrap()
            .to_string(),
        "2026-02-28T00:00:00Z"
    );
    assert_eq!(
        jiff::Timestamp::from_millisecond(w.end)
            .unwrap()
            .to_string(),
        "2026-03-31T00:00:00Z"
    );
}

#[test]
fn missing_configuration_anchor_and_unobserved_budget_stay_explicit() {
    let f = WriterArchive::new();
    {
        let pool = f.reads().unwrap();
        let r = pool.reader().unwrap();
        assert_eq!(
            outlook(&r, &Selection::default(), START + DAY, "")
                .unwrap()
                .reason,
            Some("provider_required")
        );
        assert_eq!(
            outlook(&r, &Selection::default(), START + DAY, "example")
                .unwrap()
                .reason,
            Some("plan_not_configured")
        );
    }
    let mut p = plan("pro", None);
    p.cycle_anchor_day = None;
    setting_at(&f, START, &p);
    {
        let pool = f.reads().unwrap();
        let r = pool.reader().unwrap();
        assert_eq!(
            outlook(&r, &Selection::default(), START + DAY, "example")
                .unwrap()
                .reason,
            Some("no_cycle_anchor")
        );
    }
    p.cycle_anchor_day = Some(1);
    p.budget = Some(Budget {
        population: Population::Responses,
        unit: "input_tokens".into(),
        amount: 10,
        overage_rate_nusd_per_unit: None,
    });
    setting_at(&f, START, &p);
    let pool = f.reads().unwrap();
    let r = pool.reader().unwrap();
    let x = outlook(&r, &Selection::default(), START + DAY, "example").unwrap();
    let pressure = x.segments[0].budget_pressure.as_ref().unwrap();
    assert_eq!(pressure.used, None);
    assert_eq!(pressure.breach_day, None);
    assert_eq!(pressure.reason, Some("budget_unit_unobserved"));
}

#[test]
fn grouped_billing_keeps_nano_usd_unknowns_and_future_rows_apart() {
    let mut f = WriterArchive::new();
    setting_at(&f, START, &plan("pro", None));
    // An odd token count gives a cost above 2^54 whose sum with 500 is not a
    // multiple of four, which a 64-bit float cannot hold.
    const TOKENS: u64 = 72_057_594_037_929;
    let s = "codex:billing";
    let mut a = observed(s, "a", Some(START), Some(TOKENS));
    a.reported_cost_usd = Some(0.into());
    f.write_session(
        session(s),
        vec![
            a,
            observed(s, "b", Some(START + 1), Some(2)),
            observed(s, "unknown", Some(START + 2), None),
            observed(s, "future", Some(START + 2 * DAY), Some(99)),
            observed(s, "untimed", None, Some(99)),
        ],
    );
    let pool = f.reads().unwrap();
    let r = pool.reader().unwrap();
    let x = outlook(&r, &Selection::default(), START + DAY, "example").unwrap();
    let seg = &x.segments[0];
    assert_eq!(seg.responses["api_nusd"].used, Some(18_014_398_509_482_750));
    assert_eq!(seg.responses["api_nusd"].unknown_items, 1);
    assert!(seg.responses["api_nusd"].lower_bound);
    assert_eq!(seg.responses["reported_nusd"].used, Some(0));
    assert_eq!(seg.responses["reported_nusd"].unknown_items, 2);
    assert_eq!(x.untimed_responses, 1);
    assert!(seg.recorded_reports.is_empty());
}

#[test]
fn missing_days_lower_coverage_and_zero_budget_never_divides() {
    let mut f = WriterArchive::new();
    let budget = Budget {
        population: Population::Responses,
        unit: "api_nusd".into(),
        amount: 30 * TOKEN_NUSD / 4,
        overage_rate_nusd_per_unit: Some(2),
    };
    setting_at(&f, START, &plan("pro", Some(budget)));
    // One token a day except day 5.
    let s = "codex:days";
    f.write_session(
        session(s),
        (0..10)
            .filter(|&day| day != 5)
            .map(|day| observed(s, &format!("m{day}"), Some(START + day * DAY), Some(1)))
            .collect(),
    );
    {
        let pool = f.reads().unwrap();
        let r = pool.reader().unwrap();
        let x = outlook(
            &r,
            &Selection::default(),
            START + 10 * DAY,
            "example:trailing-7d-mean",
        )
        .unwrap();
        let seg = &x.segments[0];
        assert_eq!(seg.responses["api_nusd"].used, Some(9 * TOKEN_NUSD));
        assert_eq!(
            seg.responses["api_nusd"].missing_days,
            vec![START + 5 * DAY]
        );
        assert_eq!(seg.responses["api_nusd"].coverage_ratio, Some(0.9));
        let p = seg.budget_pressure.as_ref().unwrap();
        assert_eq!(p.label, "your budget");
        assert_eq!(p.breach_day, Some(START + 8 * DAY));
        assert_eq!(p.actual_overage, Some(9 * TOKEN_NUSD - 30 * TOKEN_NUSD / 4));
        assert!(p.projected_overage_cost_nusd.unwrap() > 0);
    }
    let mut p = plan("pro", None);
    p.budget = Some(Budget {
        population: Population::Responses,
        unit: "api_nusd".into(),
        amount: 0,
        overage_rate_nusd_per_unit: None,
    });
    setting_at(&f, START, &p);
    let pool = f.reads().unwrap();
    let r = pool.reader().unwrap();
    let x = outlook(&r, &Selection::default(), START + 10 * DAY, "example").unwrap();
    let p = x.segments[0].budget_pressure.as_ref().unwrap();
    assert_eq!(p.breach_day, None);
    assert_eq!(p.used_ratio, None);
}

#[test]
fn a_plan_change_splits_the_cycle_and_prices_only_its_own_span() {
    let mut f = WriterArchive::new();
    setting_at(&f, START, &plan("first", None));
    setting_at(&f, START + 10 * DAY, &plan("second", None));
    let s = "codex:plans";
    f.write_session(
        session(s),
        [
            ("early", 2),
            ("boundary", 10),
            ("late", 12),
            ("after-now", 16),
        ]
        .into_iter()
        .map(|(id, day)| observed(s, id, Some(START + day * DAY), Some(1)))
        .collect(),
    );
    let pool = f.reads().unwrap();
    let r = pool.reader().unwrap();
    let x = outlook(&r, &Selection::default(), START + 15 * DAY, "example").unwrap();
    assert_eq!(x.segments.len(), 2);
    assert_eq!(x.segments[0].responses["api_nusd"].used, Some(TOKEN_NUSD));
    assert_eq!(
        x.segments[1].responses["api_nusd"].used,
        Some(2 * TOKEN_NUSD)
    );
    assert_eq!(
        x.segments[0].responses["api_nusd"].projected,
        Some(TOKEN_NUSD)
    );
    // The 31-day cycle from the first of the month splits after day 10.
    assert_eq!(
        x.segments[0].subscription_price_share_nusd,
        Some(10_000_000_000)
    );
    assert_eq!(
        x.segments[1].subscription_price_share_nusd,
        Some(21_000_000_000)
    );
    // Subscription value: 250 and 500 nano-USD of API-equivalent cost
    // against 10 and 21 USD of plan price.
    assert_eq!(
        x.segments[0].subscription_share,
        Some(250.0 / 10_000_000_000.0)
    );
    assert_eq!(
        x.segments[1].subscription_share,
        Some(500.0 / 21_000_000_000.0)
    );
    assert_eq!(
        x.segments[0].projected_subscription_share,
        Some(250.0 / 10_000_000_000.0)
    );
    let earlier = outlook(&r, &Selection::default(), START + 5 * DAY, "example").unwrap();
    assert_eq!(earlier.segments.len(), 1);
    assert_eq!(earlier.segments[0].plan.name, "first");
}

#[test]
fn usage_before_a_plan_and_other_origins_never_enter_its_projection() {
    let mut f = WriterArchive::new();
    setting_at(&f, START + DAY, &plan("pro", None));
    let s = "codex:selection";
    f.write_session(
        session(s),
        vec![
            observed(s, "before", Some(START), Some(100)),
            observed(s, "own", Some(START + DAY), Some(1)),
        ],
    );
    let other = "claude-code:other";
    f.write_session(
        session(other),
        vec![observed(other, "other", Some(START + DAY), Some(100))],
    );
    let pool = f.reads().unwrap();
    let r = pool.reader().unwrap();
    let x = outlook(&r, &Selection::default(), START + 2 * DAY, "example").unwrap();
    assert_eq!(x.segments[0].responses["api_nusd"].used, Some(TOKEN_NUSD));
    let x = outlook(
        &r,
        &Selection {
            origins: Some(vec!["claude-code".into()]),
            ..Default::default()
        },
        START + 2 * DAY,
        "example",
    )
    .unwrap();
    assert!(x.segments[0].responses.is_empty());
}

#[test]
fn recorded_reports_remain_a_separate_population_with_confirmation_counts() {
    let mut f = WriterArchive::new();
    setting_at(&f, START, &plan("pro", None));
    let s = "codex:reports";
    f.events = [
        (0, true, Some(START)),
        (1, false, Some(START)),
        (2, true, None),
        (3, true, Some(START + 2 * DAY)),
    ]
    .into_iter()
    .map(|(i, confirmed, at)| {
        let mut report = event(s, polylogue_model::reports::USAGE_REPORT, at.unwrap_or(0), None);
        if at.is_none() {
            report.at = None;
            report.at_quality = polylogue_model::TimeQuality::Unknown;
            report.at_precision = None;
        }
        report.data = json!({"report_id":format!("r{i}"),"usage":{"input":100,"cached_input":0,"cache_write":0,"output":1,"reasoning":0},"model":"gpt-6.1-sol","response":null,"measured_completion":confirmed,"measured_at":at.and_then(polylogue_model::Timestamp::from_unix_ms),"input_including_cache":null,"output_including_reasoning":null});
        report
    })
    .collect();
    f.write_session(
        session(s),
        vec![observed(s, "response", Some(START), Some(1))],
    );
    let pool = f.reads().unwrap();
    let r = pool.reader().unwrap();
    let x = outlook(&r, &Selection::default(), START + DAY, "example").unwrap();
    assert_eq!(x.untimed_reports, 1);
    assert_eq!(x.segments[0].unconfirmed_reports, 1);
    assert_eq!(x.segments[0].responses["api_nusd"].used, Some(TOKEN_NUSD));
    assert_eq!(
        x.segments[0].recorded_reports["input_tokens"].used,
        Some(100)
    );
    assert!(x.segments[0].recorded_reports["input_tokens"].lower_bound);
    assert_eq!(
        x.segments[0].recorded_reports["input_tokens"].known_items,
        1
    );
}

#[test]
fn plan_validation_refuses_ambiguous_and_mismatched_units() {
    assert!(validate_plan(&plan("max-20x", None)).is_ok());
    let mut p = plan("max", None);
    assert!(validate_plan(&p).is_err());
    p.name = "max-20x".into();
    p.price_nusd = Some(-1);
    assert!(validate_plan(&p).is_err());
    p.price_nusd = None;
    p.budget = Some(Budget {
        population: Population::Responses,
        unit: "invented credits".into(),
        amount: 10,
        overage_rate_nusd_per_unit: None,
    });
    assert!(validate_plan(&p).is_err());
}

#[test]
fn known_usage_is_a_lower_bound_when_response_boundaries_are_unknown() {
    let mut f = WriterArchive::new();
    setting_at(&f, START, &plan("pro", None));
    let s = "codex:boundaries";
    let mut unknown = observed(s, "unknown-boundary", Some(START + 1), Some(100));
    let mut untimed = observed(s, "untimed-boundary", None, Some(100));
    for message in [&mut unknown, &mut untimed] {
        message.production.response_boundary_unknown = Some(true);
    }
    f.write_session(
        session(s),
        vec![observed(s, "known", Some(START), Some(1)), unknown, untimed],
    );
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    let outlook = outlook(&reader, &Selection::default(), START + DAY, "example").unwrap();
    let segment = &outlook.segments[0];
    assert_eq!(segment.unknown_boundary_items, 1);
    assert_eq!(outlook.untimed_boundary_items, 1);
    assert_eq!(outlook.untimed_responses, 0);
    assert_eq!(segment.responses["api_nusd"].used, Some(TOKEN_NUSD));
    assert_eq!(segment.responses["api_nusd"].unknown_items, 0);
    assert!(segment.responses["api_nusd"].lower_bound);
}

#[test]
fn cycle_credits_count_observed_drops_across_sources_without_crossing_plans() {
    let mut f = WriterArchive::new();
    setting_at(&f, START, &plan("first", None));
    setting_at(&f, START + 5 * DAY, &plan("second", None));
    let s = "codex:balances";
    let mut report = event(s, polylogue_model::reports::QUOTA_REPORT, START + DAY, None);
    report.data = json!({"report_id":"drop","sample":{"credits":"7"},"measured_at":null});
    f.events = vec![report];
    f.write_session(
        session(s),
        [(0, "10"), (2, "20"), (3, "18"), (5, "4"), (6, "3")]
            .into_iter()
            .map(|(day, balance)| {
                let mut m = observed(s, &format!("d{day}"), Some(START + day * DAY), Some(1));
                m.production.quota = Some(polylogue_model::QuotaSample {
                    credits: Some(balance.into()),
                    ..Default::default()
                });
                m
            })
            .collect(),
    );
    let pool = f.reads().unwrap();
    let r = pool.reader().unwrap();
    let x = outlook(&r, &Selection::default(), START + 6 * DAY, "example").unwrap();
    assert_eq!(x.segments[0].observed_credits_used, Some(5.0));
    assert_eq!(x.segments[1].observed_credits_used, None);
}
