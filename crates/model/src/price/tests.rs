use super::*;

fn usage(input: u64, cached: Option<u64>, write: Option<u64>, output: u64) -> Usage {
    Usage {
        input: Some(input),
        cached_input: cached,
        cache_write: write,
        output: Some(output),
        ..Usage::default()
    }
}

#[test]
fn names_resolve_through_prefixes_dates_and_tags() {
    let c = Catalog::builtin();
    let rates = |model| {
        c.price(model, None).map(|price| {
            (
                price.input.pico_usd_per_token(),
                price.output.pico_usd_per_token(),
            )
        })
    };
    assert_eq!(rates("claude-opus-4-1"), Some((15_000_000, 75_000_000)));
    assert_eq!(
        c.price("anthropic/claude-opus-4-1-20250805", None),
        c.price("claude-opus-4-1", None)
    );
    assert_eq!(rates("claude-sonnet-4-5"), Some((3_000_000, 15_000_000)));
    assert_eq!(
        c.price("claude-sonnet-4-5[1m]", None),
        c.price("claude-sonnet-4-5", None)
    );
    assert_eq!(rates("gpt-5"), Some((1_250_000, 10_000_000)));
    assert_eq!(strip_date("gpt-5-2025-08-07"), "gpt-5");
    assert_eq!(strip_date("o3"), "o3");
}

#[test]
fn cost_sums_each_token_kind_at_its_rate() {
    let c = Catalog::builtin();
    // claude-opus-4-1: 15 in, 1.5 cache read, 18.75 cache write, 75 out.
    let u = usage(1_000_000, Some(1_000_000), Some(1_000_000), 1_000_000);
    assert_eq!(
        c.cost_nusd(Some("claude-opus-4-1"), None, &u),
        Some(110_250_000_000)
    );
}

#[test]
fn unknown_is_never_zero() {
    let c = Catalog::builtin();
    let u = usage(10, None, None, 10);
    assert_eq!(c.cost_nusd(Some("no-such-model"), None, &u), None);
    assert_eq!(c.cost_nusd(None, None, &u), None);
    assert_eq!(
        c.cost_nusd(Some("claude-opus-4-1"), None, &Usage::default()),
        None
    );
    // A response that really used no tokens costs exactly zero.
    assert_eq!(
        c.cost_nusd(Some("claude-opus-4-1"), None, &usage(0, None, None, 0)),
        Some(0)
    );
}

#[test]
fn reasoning_is_billed_at_the_output_rate() {
    let c = Catalog::builtin();
    let mut u = usage(0, None, None, 0);
    u.reasoning = Some(1_000_000);
    // gpt-5 output is $10 per million tokens.
    assert_eq!(c.cost_nusd(Some("gpt-5"), None, &u), Some(10_000_000_000));
}

#[test]
fn claude_thinking_is_priced_once() {
    // A response of 1M output tokens of which 400k are thinking: the parser
    // stores 600k output and 400k reasoning, billed as 1M at the output rate.
    let c = Catalog::builtin();
    let mut u = usage(0, None, None, 600_000);
    u.reasoning = Some(400_000);
    // claude-opus-4-1 output is $75 per million tokens.
    assert_eq!(
        c.cost_nusd(Some("claude-opus-4-1"), None, &u),
        Some(75_000_000_000)
    );
}

#[test]
fn the_models_in_use_are_priced() {
    let c = Catalog::builtin();
    for (model, input, output) in [
        ("claude-opus-5-6", 4_000_000, 20_000_000),
        ("claude-opus-5-5", 4_000_000, 20_000_000),
        ("claude-opus-5", 5_000_000, 25_000_000),
        ("claude-fable-5-1", 10_000_000, 50_000_000),
        ("claude-sonnet-5-6", 2_000_000, 10_000_000),
        ("claude-sonnet-5-5", 2_000_000, 10_000_000),
        ("claude-haiku-5-5", 100_000, 500_000),
        ("gpt-6.1-sol", 2_000_000, 10_000_000),
        ("gpt-6-luna", 100_000, 500_000),
        ("claude-fable-5-2", 8_000_000, 40_000_000),
        ("gpt-6.2-sol", 2_000_000, 10_000_000),
        ("gpt-6.2-astra", 8_000_000, 40_000_000),
        ("gpt-6.3-astra", 8_000_000, 40_000_000),
        ("gpt-6.1-terra", 1_000_000, 5_000_000),
        ("gemini-3.8-flash", 750_000, 3_750_000),
        ("gemini-4-carbon", 4_000_000, 20_000_000),
        ("gemini-4-neon", 3_000_000, 15_000_000),
        ("gemini-4-hydrogen", 1_500_000, 7_500_000),
    ] {
        assert_eq!(
            c.price(model, None).map(|price| (
                price.input.pico_usd_per_token(),
                price.output.pico_usd_per_token()
            )),
            Some((input, output)),
            "{model}"
        );
    }
    // An alias names no version, so no price.
    assert_eq!(c.price("opus", None), None);
}

#[test]
fn one_hour_cache_writes_cost_more_than_short_ones() {
    let c = Catalog::builtin();
    // claude-opus-5-5: 4 in, 5 short write, 8 one-hour write, 20 out.
    let mut u = usage(0, None, Some(3_000_000), 0);
    u.cache_write_long = Some(1_000_000);
    // 2M short writes at $5 and 1M one-hour writes at $8.
    assert_eq!(
        c.cost_nusd(Some("claude-opus-5-5"), None, &u),
        Some(18_000_000_000)
    );
}

#[test]
fn long_prompts_switch_to_the_long_context_rates() {
    let c = Catalog::builtin();
    let short = usage(272_000, None, None, 1_000_000);
    let long = usage(272_001, None, None, 1_000_000);
    let at = |u: &Usage| c.cost_nusd(Some("gpt-6.1-sol"), None, u);
    // 272k at $2 plus 1M out at $10; then 272 001 at $4 plus 1M out at $15.
    assert_eq!(at(&short), Some(10_544_000_000));
    assert_eq!(at(&long), Some(16_088_004_000));
    // Cached input counts toward the prompt size.
    let mut cached = usage(1_000, Some(300_000), None, 0);
    cached.output = Some(0);
    assert_eq!(at(&cached), Some(64_000_000));
}

#[test]
fn tiers_multiply_and_an_unknown_tier_is_unknown() {
    let c = Catalog::builtin();
    let base = usage(1_000_000, None, None, 0);
    let cost = |tier: Option<&str>, speed: Option<&str>, model: &str| {
        let mut u = base.clone();
        u.service_tier = tier.map(str::to_owned);
        u.speed = speed.map(str::to_owned);
        c.cost_nusd(Some(model), None, &u)
    };
    let std = cost(None, None, "gpt-6.1-sol").unwrap();
    assert_eq!(cost(Some("default"), None, "gpt-6.1-sol"), Some(std));
    assert_eq!(cost(Some("flex"), None, "gpt-6.1-sol"), Some(std / 2));
    assert_eq!(cost(Some("priority"), None, "gpt-6.1-sol"), Some(std * 2));
    assert_eq!(cost(Some("ultrafast"), None, "gpt-6.1-sol"), Some(std * 6));
    assert_eq!(cost(Some("ultrafast"), None, "gpt-6-luna"), None);
    let opus = cost(Some("standard"), Some("standard"), "claude-opus-5-5").unwrap();
    assert_eq!(
        cost(Some("standard"), Some("fast"), "claude-opus-5-5"),
        Some(opus * 2)
    );
    assert_eq!(cost(None, Some("fast"), "claude-sonnet-5-5"), None);
}

fn catalog(models: &str) -> Catalog {
    serde_json::from_str(&format!(r#"{{"version":"test","models":{models}}}"#)).unwrap()
}

#[test]
fn money_round_trips_exactly() {
    // $0.01875 and $1.23457 per million tokens are not whole nano-USD per
    // token; pico-USD holds them exactly, and the cost rounds once.
    let c = catalog(r#"{"m":{"input":0.01875,"output":1.23457,"tiers":{"half":0.5}}}"#);
    let price = c.price("m", None).unwrap();
    assert_eq!(price.input.pico_usd_per_token(), 18_750);
    assert_eq!(price.output.pico_usd_per_token(), 1_234_570);
    // 1 000 003 input tokens are 18 750 056.25 nano-USD and 7 output tokens
    // 8 641.99; their sum, 18 758 698.24, rounds to 18 758 698.
    let mut u = usage(1_000_003, None, None, 7);
    assert_eq!(c.cost_nusd(Some("m"), None, &u), Some(18_758_698));
    u.service_tier = Some("half".into());
    // Half of 18 758 698 240 pico-USD is 9 379 349.12 nano-USD.
    assert_eq!(c.cost_nusd(Some("m"), None, &u), Some(9_379_349));
    // The rates serialize back to the spelling they were read from.
    let text = serde_json::to_string(price).unwrap();
    assert_eq!(
        text,
        r#"{"input":0.01875,"cached_input":null,"cache_write":null,"cache_write_long":null,"output":1.23457,"long":null,"tiers":{"half":0.5}}"#
    );
}

#[test]
fn rates_finer_than_pico_usd_or_negative_are_refused() {
    let mut model = serde_json::json!({"version":"test","models":{"m":{"input":0.000001,"output":1,"tiers":{"x":0.000001}}}});
    let accepted = serde_json::from_value::<Catalog>(model.clone()).unwrap();
    let price = accepted.price("m", None).unwrap();
    assert_eq!(price.input.pico_usd_per_token(), 1);
    assert_eq!(price.output.pico_usd_per_token(), 1_000_000);
    assert_eq!(price.tiers["x"], Multiplier { millionths: 1 });

    model["models"]["m"]["input"] = serde_json::from_str("0.0000001").unwrap();
    assert_eq!(
        serde_json::from_value::<Catalog>(model.clone())
            .unwrap_err()
            .to_string(),
        "price 1e-7 is not a non-negative USD rate with at most six decimals"
    );
    model["models"]["m"]["input"] = (-1).into();
    assert_eq!(
        serde_json::from_value::<Catalog>(model.clone())
            .unwrap_err()
            .to_string(),
        "price -1 is not a non-negative USD rate with at most six decimals"
    );
    model["models"]["m"]["input"] = serde_json::from_str("0.000001").unwrap();
    model["models"]["m"]["tiers"]["x"] = serde_json::from_str("0.0000001").unwrap();
    assert_eq!(
        serde_json::from_value::<Catalog>(model)
            .unwrap_err()
            .to_string(),
        "multiplier 1e-7 is not a non-negative number with at most six decimals"
    );
}

#[test]
fn more_one_hour_writes_than_writes_is_unknown() {
    let c = Catalog::builtin();
    let mut u = usage(0, None, Some(1), 0);
    u.cache_write_long = Some(2);
    assert_eq!(c.cost_nusd(Some("claude-opus-5-5"), None, &u), None);
}

#[test]
fn one_hour_writes_without_the_write_total_are_unknown() {
    let c = Catalog::builtin();
    let mut u = usage(1_000_000, None, None, 0);
    assert_eq!(
        c.cost_nusd(Some("claude-opus-5-5"), None, &u),
        Some(4_000_000_000)
    );
    // No one-hour writes reported as zero changes nothing.
    u.cache_write_long = Some(0);
    assert_eq!(
        c.cost_nusd(Some("claude-opus-5-5"), None, &u),
        Some(4_000_000_000)
    );
    u.cache_write_long = Some(2);
    assert_eq!(c.cost_nusd(Some("claude-opus-5-5"), None, &u), None);
}

#[test]
fn equal_rates_from_different_sources_change_the_catalog_hash() {
    let base = Catalog::builtin();
    let mut rows: BTreeMap<String, Rows> = serde_json::from_value(serde_json::json!({
        "local-model": {"input": 1, "output": 2}
    }))
    .unwrap();
    let first = base.with_overrides(rows.clone());
    rows.insert(
        "claude-opus-4-1".into(),
        base.models["claude-opus-4-1"].clone(),
    );
    assert_ne!(first.hash(), base.with_overrides(rows).hash());
}

#[test]
fn an_override_replaces_its_models_row_and_adds_new_models() {
    let rows: BTreeMap<String, Rows> = serde_json::from_value(serde_json::json!({
        "claude-opus-4-1": {"input": 1, "output": 2},
        "local-model": {"input": 0.5, "output": 0}
    }))
    .unwrap();
    let c = Catalog::builtin().with_overrides(rows);
    // 1 USD per million tokens is 1 000 nano-USD a token.
    assert_eq!(
        c.cost_nusd(
            Some("claude-opus-4-1"),
            None,
            &usage(1_000, None, None, 1_000)
        ),
        Some(3_000_000)
    );
    assert_eq!(
        c.cost_nusd(Some("local-model"), None, &usage(2_000, None, None, 7)),
        Some(1_000_000)
    );
    // Rows the overrides do not name keep their built-in prices.
    assert_eq!(
        c.price("claude-sonnet-4-5", None),
        Catalog::builtin().price("claude-sonnet-4-5", None)
    );
    assert_ne!(c, *Catalog::builtin());
    assert_eq!(
        Catalog::builtin().with_overrides(BTreeMap::new()),
        *Catalog::builtin()
    );
}

/// A row applies from its effective day: a response is priced by the latest
/// row on or before its time, an earlier or untimed one only by a row
/// without a day, and an override replaces the row of its own day.
#[test]
fn rows_apply_from_their_effective_day() {
    let rows: BTreeMap<String, Rows> = serde_json::from_value(serde_json::json!({
        "dated": [
            {"effective": "2026-01-01", "input": 1, "output": 0},
            {"effective": "2026-07-01", "input": 2, "output": 0}
        ]
    }))
    .unwrap();
    let c = Catalog::builtin().with_overrides(rows);
    let u = usage(1_000, None, None, 0);
    let day = |text: &str| Some(text.parse::<jiff::Timestamp>().unwrap().as_millisecond());
    assert_eq!(
        c.cost_nusd(Some("dated"), day("2025-12-31T23:59:59Z"), &u),
        None
    );
    assert_eq!(c.cost_nusd(Some("dated"), None, &u), None);
    assert_eq!(
        c.cost_nusd(Some("dated"), day("2026-01-01T00:00:00Z"), &u),
        Some(1_000_000)
    );
    assert_eq!(
        c.cost_nusd(Some("dated"), day("2026-07-02T00:00:00Z"), &u),
        Some(2_000_000)
    );
    assert!(c.knows("dated"));
    let replaced: BTreeMap<String, Rows> = serde_json::from_value(serde_json::json!({
        "dated": {"effective": "2026-07-01", "input": 3, "output": 0}
    }))
    .unwrap();
    let c = c.with_overrides(replaced);
    assert_eq!(
        c.cost_nusd(Some("dated"), day("2026-08-01T00:00:00Z"), &u),
        Some(3_000_000)
    );
    assert_eq!(
        c.cost_nusd(Some("dated"), day("2026-02-01T00:00:00Z"), &u),
        Some(1_000_000)
    );
    // A row without a day prices an untimed response.
    assert_eq!(
        Catalog::builtin().cost_nusd(Some("claude-opus-4-1"), None, &u),
        Some(15_000_000)
    );
}

/// Rates from the providers' pricing pages as read on 2026-12-07.
#[test]
fn listed_cache_reads_and_dated_tier_multipliers_price_as_listed() {
    let c = Catalog::builtin();
    let day = |text: &str| Effective::try_from(text.to_owned()).unwrap().from_ms;
    // Fable 5.2 reads its cache at 0.025x input ($0.20) and Sonnet 5.5 at
    // 0.05x ($0.10).
    let cached = usage(0, Some(1_000_000), None, 0);
    assert_eq!(
        c.cost_nusd(Some("claude-fable-5-2"), None, &cached),
        Some(200_000_000)
    );
    assert_eq!(
        c.cost_nusd(Some("claude-sonnet-5-5"), None, &cached),
        Some(100_000_000)
    );
    // gpt-6.2-sol's Ultrafast is 3x until the end of February 2027 and 6x
    // after: 100K input (under the long-context size) at $2 per million.
    let mut ultrafast = usage(100_000, None, None, 0);
    ultrafast.service_tier = Some("ultrafast".into());
    let at = |when: &str| c.cost_nusd(Some("gpt-6.2-sol"), Some(day(when)), &ultrafast);
    assert_eq!(at("2026-12-07"), Some(600_000_000));
    assert_eq!(at("2027-03-01"), Some(1_200_000_000));
    // gemini-3.8-flash doubles on 2027-01-01: 1M output at $3.75, then $7.50.
    let output = usage(0, None, None, 1_000_000);
    let gemini = |when: &str| c.cost_nusd(Some("gemini-3.8-flash"), Some(day(when)), &output);
    assert_eq!(gemini("2026-12-31"), Some(3_750_000_000));
    assert_eq!(gemini("2027-01-01"), Some(7_500_000_000));
    // Gemini 4 bills cache writes from 2027-01-12, at 1.25x input ($5).
    let write = usage(0, None, Some(1_000_000), 0);
    let carbon = |when: &str| c.price_response(Some("gemini-4-carbon"), Some(day(when)), &write);
    assert_eq!(
        carbon("2027-01-11"),
        Err(Unpriced::NoRate {
            tokens: TokenKind::CacheWrite
        })
    );
    assert_eq!(carbon("2027-01-12"), Ok(5_000_000_000));
    // Gemini 3.1 Pro switches to its long-context rates above 200K.
    let long = usage(200_001, None, None, 0);
    assert_eq!(
        c.cost_nusd(Some("gemini-3.1-pro-preview"), None, &long),
        Some(800_004_000)
    );
}

/// Google lists Helium since its release on 2026-12-18 and bills its cache
/// writes from 2027-01-12 as for every Gemini 4 model
/// (aistudio.google.com/docs/pricing, docs/caching and docs/changelog, read
/// 2026-12-28). Tools used the model before its release at no known price.
#[test]
fn gemini_helium_has_a_price_from_the_day_of_its_release() {
    let c = Catalog::builtin();
    let day = |text: &str| Effective::try_from(text.to_owned()).unwrap().from_ms;
    // 1M uncached at $1.50, 2M from the cache at $0.075, 1M output at $7.50.
    let measured = usage(1_000_000, Some(2_000_000), None, 1_000_000);
    let write = usage(0, None, Some(1_000_000), 0);
    for model in [
        "gemini-helium",
        "gemini-helium-minimal",
        "gemini-helium-high",
        "gemini-helium-xhigh",
        "google/gemini-helium",
    ] {
        let price =
            |when: Option<&str>, usage: &Usage| c.price_response(Some(model), when.map(day), usage);
        assert_eq!(
            price(Some("2026-12-17"), &measured),
            Err(Unpriced::NoRowAtItsTime),
            "{model}"
        );
        assert_eq!(price(None, &measured), Err(Unpriced::NoRowAtItsTime));
        assert_eq!(price(Some("2026-12-18"), &measured), Ok(9_150_000_000));
        assert_eq!(price(Some("2027-01-12"), &measured), Ok(9_150_000_000));
        assert_eq!(
            price(Some("2027-01-11"), &write),
            Err(Unpriced::NoRate {
                tokens: TokenKind::CacheWrite
            })
        );
        assert_eq!(price(Some("2027-01-12"), &write), Ok(1_875_000_000));
    }
    let tier = |name: &str| {
        let mut measured = measured.clone();
        measured.service_tier = Some(name.into());
        c.cost_nusd(Some("gemini-helium"), Some(day("2026-12-18")), &measured)
    };
    assert_eq!(tier("flex"), Some(4_575_000_000));
    assert_eq!(tier("priority"), Some(16_470_000_000));
}

/// OpenAI's gpt-6 models price cache writes: 1.25x input for the default
/// 30-minute lifetime and 2.5x for 12 hours, both doubled above 272K prompt
/// tokens (developers.openai.com/api/docs/pricing, read 2026-12-08).
#[test]
fn gpt_6_cache_writes_are_priced_by_lifetime() {
    let c = Catalog::builtin();
    // 1,000 plain input at $0.10, 2,000 written for 30 minutes at $0.125
    // and 1,000 for 12 hours at $0.25, 100 output at $0.50 per million.
    let mut u = usage(1_000, None, Some(3_000), 100);
    u.cache_write_long = Some(1_000);
    assert_eq!(
        c.cost_nusd(Some("gpt-6-luna"), None, &u),
        Some(100_000 + 250_000 + 250_000 + 50_000)
    );
    // Above 272K prompt tokens every rate doubles except output (1.5x).
    let long = usage(300_000, None, Some(1_000), 0);
    assert_eq!(
        c.cost_nusd(Some("gpt-6-sol"), None, &long),
        Some(300_000 * 4_000 + 1_000 * 5_000)
    );
}

/// A response the catalog cannot price says why, naming the tier or the
/// kind of token that has no rate (docs/measures.md, Unpriced responses).
#[test]
fn an_unpriced_response_names_its_reason() {
    let c = catalog(
        r#"{"plain": {"input": 1, "output": 2},
            "dated": {"effective": "2026-12-01", "input": 1, "output": 2}}"#,
    );
    let day = Effective::try_from("2026-11-30".to_owned())
        .unwrap()
        .from_ms;
    let reason = |model: Option<&str>, at: Option<i64>, u: &Usage| {
        c.price_response(model, at, u).unwrap_err()
    };
    let measured = usage(10, None, None, 10);
    assert_eq!(reason(None, None, &measured), Unpriced::NoModel);
    assert_eq!(
        reason(Some("other"), None, &measured),
        Unpriced::UnknownModel
    );
    assert_eq!(
        reason(Some("dated"), Some(day), &measured),
        Unpriced::NoRowAtItsTime
    );
    assert_eq!(
        reason(Some("dated"), None, &measured),
        Unpriced::NoRowAtItsTime
    );
    let mut flex = measured.clone();
    flex.service_tier = Some("flex".into());
    assert_eq!(
        reason(Some("plain"), None, &flex),
        Unpriced::Tier {
            tier: "flex".into()
        }
    );
    for (u, tokens) in [
        (usage(10, Some(5), None, 10), TokenKind::CachedInput),
        (usage(10, None, Some(5), 10), TokenKind::CacheWrite),
    ] {
        assert_eq!(reason(Some("plain"), None, &u), Unpriced::NoRate { tokens });
    }
    let mut long_lived = usage(10, None, Some(5), 10);
    long_lived.cache_write_long = Some(5);
    assert_eq!(
        reason(Some("plain"), None, &long_lived),
        Unpriced::NoRate {
            tokens: TokenKind::CacheWriteLong
        }
    );
    assert_eq!(
        reason(Some("plain"), None, &Usage::default()),
        Unpriced::Unmeasured
    );
    assert!(!Unpriced::Unmeasured.is_catalog_gap());
    assert_eq!(c.price_response(Some("plain"), None, &measured), Ok(30_000));
}

#[test]
fn an_effort_suffix_names_the_base_model() {
    let c = Catalog::builtin();
    for (model, input) in [
        ("claude-sonnet-5-5-medium", 2_000_000),
        ("claude-sonnet-5-5-xhigh", 2_000_000),
        ("gemini-4-neon-high", 3_000_000),
        ("gemini-4-neon-xhigh", 3_000_000),
        ("gemini-4-carbon-high", 4_000_000),
        ("gemini-4-hydrogen-minimal", 1_500_000),
    ] {
        assert_eq!(
            c.price(model, None).map(|p| p.input.pico_usd_per_token()),
            Some(input),
            "{model}"
        );
    }
    // Only a known effort is removed, and only to a priced base.
    assert!(c.price("claude-sonnet-5-5-turbo", None).is_none());
    // OpenAI's chat-app names are not API models with an effort.
    assert!(c.price("gpt-6-sol-high", None).is_none());
}

#[test]
fn an_exact_effort_price_takes_precedence_even_before_its_first_day() {
    let c = catalog(
        r#"{
        "claude-example":{"input":1,"output":0},
        "claude-example-high":[{"effective":"2026-01-01","input":3,"output":0}]
    }"#,
    );
    let measured = usage(1_000, None, None, 0);
    let day = "2026-01-01T00:00:00Z"
        .parse::<jiff::Timestamp>()
        .unwrap()
        .as_millisecond();
    for model in ["claude-example-high", "vendor/claude-example-high[1m]"] {
        assert_eq!(
            c.price_response(Some(model), Some(day - 1), &measured),
            Err(Unpriced::NoRowAtItsTime)
        );
        assert_eq!(
            c.cost_nusd(Some(model), Some(day), &measured),
            Some(3_000_000)
        );
    }
    assert_eq!(
        c.cost_nusd(Some("claude-example-medium"), Some(day), &measured),
        Some(1_000_000)
    );
}

mod sums {
    use super::*;
    use proptest::prelude::*;

    const DAY_MS: i64 = 86_400_000;
    /// 2026-10-06 UTC, the day the second price row applies from.
    const CHANGE: i64 = 1_791_244_800_000;

    fn catalog() -> Catalog {
        serde_json::from_value(serde_json::json!({
            "version": "test",
            "models": {"tide-1": [
                {"input": 3, "cached_input": 0.3, "cache_write": 3.75, "cache_write_long": 6,
                 "output": 15, "tiers": {"flex": 0.5, "fast": 2.5},
                 "long": {"above": 200000, "input": 6, "cached_input": 0.6, "cache_write": 7.5,
                          "cache_write_long": 12, "output": 22.5}},
                {"effective": "2026-10-06", "input": 2, "cached_input": 0.2, "cache_write": 2.5,
                 "cache_write_long": 4, "output": 10, "tiers": {"flex": 0.5, "fast": 2.5},
                 "long": {"above": 200000, "input": 4, "cached_input": 0.4, "cache_write": 5,
                          "cache_write_long": 8, "output": 15}}
            ]}
        }))
        .unwrap()
    }

    fn response() -> impl Strategy<Value = (i64, Usage)> {
        let at = prop_oneof![
            Just(CHANGE - 1),
            Just(CHANGE),
            (CHANGE - 2 * DAY_MS)..(CHANGE + 2 * DAY_MS)
        ];
        // Prompts at and just above each limit, and anywhere.
        let prompt = prop_oneof![
            prop::sample::select(PROMPT_BANDS.to_vec()),
            prop::sample::select(PROMPT_BANDS.map(|band| band + 1).to_vec()),
            0..400_000_u64
        ];
        let tier = prop::sample::select(vec![None, Some("flex"), Some("fast")]);
        (at, prompt, 0..100_u64, 0..50_000_u64, tier).prop_map(
            |(at, prompt, share, output, tier)| {
                let cached = prompt * share / 100;
                let write = (prompt - cached) / 3;
                (
                    at,
                    Usage {
                        input: Some(prompt - cached - write),
                        cached_input: Some(cached),
                        cache_write: Some(write),
                        cache_write_long: Some(write / 2),
                        output: Some(output),
                        reasoning: Some(output / 4),
                        service_tier: tier.map(str::to_owned),
                        ..Usage::default()
                    },
                )
            },
        )
    }

    proptest! {
        /// Sums by UTC day, tier and prompt band cost what their responses
        /// cost together, to the last pico-USD.
        #[test]
        fn a_sum_costs_what_its_responses_cost(
            responses in prop::collection::vec(response(), 1..60)
        ) {
            let catalog = catalog();
            let mut each = 0;
            let mut rows: BTreeMap<(i64, Option<String>, u64), Usage> = BTreeMap::new();
            for (at, usage) in &responses {
                let prompt = usage.total_input().unwrap();
                each += catalog
                    .price_tokens(Some("tide-1"), Some(*at), usage, prompt)
                    .unwrap();
                let key = (
                    at.div_euclid(DAY_MS),
                    usage.service_tier.clone(),
                    prompt_band(prompt),
                );
                let row = rows.entry(key).or_insert_with(|| Usage {
                    service_tier: usage.service_tier.clone(),
                    ..Usage::default()
                });
                for (sum, part) in [
                    (&mut row.input, usage.input),
                    (&mut row.cached_input, usage.cached_input),
                    (&mut row.cache_write, usage.cache_write),
                    (&mut row.cache_write_long, usage.cache_write_long),
                    (&mut row.output, usage.output),
                    (&mut row.reasoning, usage.reasoning),
                ] {
                    *sum = Some(sum.unwrap_or(0) + part.unwrap());
                }
            }
            let summed: i128 = rows
                .iter()
                .map(|((day, _, band), usage)| {
                    catalog
                        .price_tokens(Some("tide-1"), Some(day * DAY_MS), usage, band + 1)
                        .unwrap()
                })
                .sum();
            prop_assert_eq!(summed, each);
        }
    }

    #[test]
    fn a_prompt_at_a_limit_is_below_it() {
        for band in PROMPT_BANDS {
            assert!(prompt_band(band) < band);
            assert_eq!(prompt_band(band + 1), band);
        }
        assert_eq!(prompt_band(0), 0);
    }

    #[test]
    fn built_in_prices_change_only_at_the_bands() {
        assert!(Catalog::builtin().fits_prompt_bands());
        let other = serde_json::from_value(serde_json::json!({
            "tide-1": {"input": 1, "output": 1, "long": {"above": 64000, "input": 2, "output": 2}}
        }))
        .unwrap();
        assert!(!Catalog::builtin().with_overrides(other).fits_prompt_bands());
    }
}
