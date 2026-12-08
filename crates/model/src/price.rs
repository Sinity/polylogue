//! One price catalog for API-equivalent cost. A model the catalog lacks is
//! unpriced, and an unpriced or unmeasured message has no cost: unknown,
//! never zero. Subscription credit is a different quantity and is never
//! derived from these prices.

use crate::Usage;
use query_language::number::Decimal;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::sync::OnceLock;

static ACTIVE: OnceLock<Catalog> = OnceLock::new();

/// A list price, written in the catalog as USD per million tokens and held
/// exactly as integer pico-USD per token (`0.01875` USD/M is 18 750 pico-USD
/// per token). A rate that pico-USD cannot hold exactly is refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(try_from = "serde_json::Number", into = "serde_json::Number")]
pub struct Rate {
    pico_usd_per_token: i128,
}

impl Rate {
    pub const ZERO: Rate = Rate {
        pico_usd_per_token: 0,
    };

    pub fn pico_usd_per_token(self) -> i128 {
        self.pico_usd_per_token
    }
}

impl TryFrom<serde_json::Number> for Rate {
    type Error = String;
    fn try_from(number: serde_json::Number) -> Result<Self, String> {
        let text = number.to_string();
        Decimal::parse(&text)
            .filter(|rate| !rate.is_negative())
            .and_then(|rate| rate.exact_scaled_i128(6))
            .map(|pico_usd_per_token| Self { pico_usd_per_token })
            .ok_or_else(|| {
                format!("price {text} is not a non-negative USD rate with at most six decimals")
            })
    }
}

impl From<Rate> for serde_json::Number {
    fn from(rate: Rate) -> Self {
        // Pico-USD per token is micro-USD per million tokens.
        let micro = rate.pico_usd_per_token;
        let fraction = format!("{:06}", micro % 1_000_000);
        let fraction = fraction.trim_end_matches('0');
        format!(
            "{}{}{fraction}",
            micro / 1_000_000,
            if fraction.is_empty() { "" } else { "." }
        )
        .parse()
        .expect("decimal rate text is a JSON number")
    }
}

impl schemars::JsonSchema for Rate {
    fn schema_name() -> std::borrow::Cow<'static, str> {
        "Rate".into()
    }
    fn json_schema(_: &mut schemars::SchemaGenerator) -> schemars::Schema {
        schemars::json_schema!({"type":"number","minimum":0,"description":"USD per million tokens"})
    }
}

/// A service-tier multiplier (`2`, `0.5`), held exactly in millionths.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(try_from = "serde_json::Number", into = "serde_json::Number")]
pub struct Multiplier {
    millionths: i128,
}

const ONE: Multiplier = Multiplier {
    millionths: 1_000_000,
};

impl TryFrom<serde_json::Number> for Multiplier {
    type Error = String;
    fn try_from(number: serde_json::Number) -> Result<Self, String> {
        let text = number.to_string();
        Decimal::parse(&text)
            .filter(|value| !value.is_negative())
            .and_then(|value| value.exact_scaled_i128(6))
            .map(|millionths| Self { millionths })
            .ok_or_else(|| {
                format!("multiplier {text} is not a non-negative number with at most six decimals")
            })
    }
}

impl From<Multiplier> for serde_json::Number {
    fn from(multiplier: Multiplier) -> Self {
        Rate {
            pico_usd_per_token: multiplier.millionths,
        }
        .into()
    }
}

impl schemars::JsonSchema for Multiplier {
    fn schema_name() -> std::borrow::Cow<'static, str> {
        "Multiplier".into()
    }
    fn json_schema(_: &mut schemars::SchemaGenerator) -> schemars::Schema {
        schemars::json_schema!({"type":"number","minimum":0})
    }
}

/// The UTC day a catalog row applies from (`2026-10-06`), held as the Unix
/// milliseconds of that day's start.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Deserialize, Serialize)]
#[serde(try_from = "String", into = "String")]
pub struct Effective {
    from_ms: i64,
}

impl TryFrom<String> for Effective {
    type Error = String;
    fn try_from(text: String) -> Result<Self, String> {
        let date: jiff::civil::Date = text
            .parse()
            .map_err(|_| format!("effective date {text:?} is not a YYYY-MM-DD day"))?;
        let start = date
            .to_zoned(jiff::tz::TimeZone::UTC)
            .map_err(|error| format!("effective date {text:?}: {error}"))?;
        Ok(Self {
            from_ms: start.timestamp().as_millisecond(),
        })
    }
}

impl From<Effective> for String {
    fn from(effective: Effective) -> Self {
        jiff::Timestamp::from_millisecond(effective.from_ms)
            .expect("an effective day is a valid time")
            .to_zoned(jiff::tz::TimeZone::UTC)
            .date()
            .to_string()
    }
}

impl schemars::JsonSchema for Effective {
    fn schema_name() -> std::borrow::Cow<'static, str> {
        "Effective".into()
    }
    fn json_schema(_: &mut schemars::SchemaGenerator) -> schemars::Schema {
        schemars::json_schema!({"type":"string","format":"date"})
    }
}

/// List prices in USD per million tokens.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Price {
    /// The day the row applies from; a row without one applies at every
    /// time, an untimed response included.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effective: Option<Effective>,
    pub input: Rate,
    #[serde(default)]
    pub cached_input: Option<Rate>,
    #[serde(default)]
    pub cache_write: Option<Rate>,
    /// Cache writes with the vendor's longer lifetime (Anthropic's one hour,
    /// OpenAI's twelve hours), where the vendor prices them apart from the
    /// default writes.
    #[serde(default)]
    pub cache_write_1h: Option<Rate>,
    pub output: Rate,
    /// Rates for a response whose prompt is longer than `above` tokens.
    #[serde(default)]
    pub long: Option<LongContext>,
    /// Multipliers for service tiers other than the standard one, by the
    /// name the tool records (`fast`, `flex`, `priority`, ...). A tier the
    /// model has no multiplier for leaves the cost unknown.
    #[serde(default)]
    pub tiers: BTreeMap<String, Multiplier>,
}

/// The long-context rates of a model whose price rises with prompt size.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LongContext {
    /// Prompt tokens (every kind of input together) above which these apply.
    pub above: u64,
    pub input: Rate,
    #[serde(default)]
    pub cached_input: Option<Rate>,
    #[serde(default)]
    pub cache_write: Option<Rate>,
    #[serde(default)]
    pub cache_write_1h: Option<Rate>,
    pub output: Rate,
}

/// Tier names that mean the standard rates.
const STANDARD_TIERS: [&str; 4] = ["standard", "default", "auto", "on_demand"];

impl Price {
    /// The multiplier for a recorded service tier, or `None` when the tier
    /// is not standard and the model has no rate for it.
    fn tier_multiplier(&self, tier: Option<&str>) -> Option<Multiplier> {
        match tier {
            None => Some(ONE),
            Some(t) if STANDARD_TIERS.contains(&t) => Some(ONE),
            Some(t) => self.tiers.get(t).copied(),
        }
    }
}

/// A model's catalog rows: one row, or several with different effective
/// days, written as one table or a list of them.
#[derive(Debug, Clone, PartialEq)]
pub struct Rows(Vec<Price>);

impl Serialize for Rows {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self.0.as_slice() {
            [one] => one.serialize(serializer),
            rows => rows.serialize(serializer),
        }
    }
}

impl<'de> Deserialize<'de> for Rows {
    /// One table or a list of them, keeping the row's own error (its field
    /// and, from a file, its line) rather than a failed guess at the shape.
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Shape;
        impl<'de> serde::de::Visitor<'de> for Shape {
            type Value = Rows;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a price row or a list of price rows")
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(self, map: A) -> Result<Rows, A::Error> {
                Price::deserialize(serde::de::value::MapAccessDeserializer::new(map))
                    .map(|row| Rows(vec![row]))
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(self, seq: A) -> Result<Rows, A::Error> {
                Vec::<Price>::deserialize(serde::de::value::SeqAccessDeserializer::new(seq))
                    .map(Rows)
            }
        }
        deserializer.deserialize_any(Shape)
    }
}

impl Rows {
    /// The row in force at `at` (Unix ms): the latest one effective on or
    /// before it. An untimed response takes only a row without a day.
    fn at(&self, at: Option<i64>) -> Option<&Price> {
        self.0
            .iter()
            .filter(|row| match (row.effective, at) {
                (None, _) => true,
                (Some(effective), Some(at)) => effective.from_ms <= at,
                (Some(_), None) => false,
            })
            .max_by_key(|row| row.effective)
    }

    /// Replaces the row with `row`'s effective day, or adds it.
    fn set(&mut self, row: Price) {
        self.0
            .retain(|existing| existing.effective != row.effective);
        self.0.push(row);
        self.0.sort_by_key(|row| row.effective);
    }
}

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
pub struct Catalog {
    /// A label shown beside the catalog's content hash. The hash, not this
    /// label, decides when stored costs are recomputed.
    pub version: String,
    models: BTreeMap<String, Rows>,
}

impl Catalog {
    /// The catalog compiled into this build.
    pub fn builtin() -> &'static Catalog {
        static CATALOG: OnceLock<Catalog> = OnceLock::new();
        CATALOG.get_or_init(|| {
            serde_json::from_str(include_str!("prices.json")).expect("prices.json is valid")
        })
    }

    /// The catalog this process prices with: the one [`Catalog::install`]
    /// set, else the built-in table. It is fixed at its first use, so every
    /// cost a process computes and every summary version it records come
    /// from one catalog.
    pub fn active() -> &'static Catalog {
        ACTIVE.get_or_init(|| Catalog::builtin().clone())
    }

    /// Makes `catalog` this process's [`Catalog::active`] one. Refused once
    /// a cost has been computed with another catalog.
    pub fn install(catalog: Catalog) -> Result<(), String> {
        let mut wanted = Some(catalog);
        let active = ACTIVE.get_or_init(|| wanted.take().expect("taken once"));
        match wanted {
            None => Ok(()),
            Some(wanted) if wanted == *active => Ok(()),
            Some(_) => Err(format!(
                "prices were already in use under catalog {:?}",
                active.version
            )),
        }
    }

    /// The catalog's version: the BLAKE3 hash of its whole content, in hex.
    /// A changed row moves it; the label beside it never decides anything.
    pub fn hash(&self) -> String {
        let bytes = serde_json::to_vec(self).expect("a catalog serializes");
        blake3::hash(&bytes).to_hex().to_string()
    }

    /// This catalog with the user's override rows: each replaces the row of
    /// the same model and effective day or adds one. The result's content
    /// hash, and so its summaries' versions, differ from this catalog's
    /// whenever a row changes.
    pub fn with_overrides(&self, overrides: BTreeMap<String, Rows>) -> Catalog {
        let mut catalog = self.clone();
        if !overrides.is_empty() {
            catalog.version = format!("{} with overrides", self.version);
        }
        for (model, rows) in overrides {
            let existing = catalog
                .models
                .entry(model)
                .or_insert_with(|| Rows(Vec::new()));
            for row in rows.0 {
                existing.set(row);
            }
        }
        catalog
    }

    /// The price for a model as a tool names it. Tools add vendor prefixes,
    /// release dates and context-size tags to the catalog's names; those are
    /// removed in turn until a name matches.
    /// The row in force at `at` (Unix ms) is the latest one effective on or
    /// before it.
    pub fn price(&self, model: &str, at: Option<i64>) -> Option<&Price> {
        self.rows(model)?.at(at)
    }

    /// Whether the catalog has any row for the model, at any time.
    pub fn knows(&self, model: &str) -> bool {
        self.rows(model).is_some()
    }

    fn rows(&self, model: &str) -> Option<&Rows> {
        let mut name = model.trim();
        if let Some(p) = self.models.get(name) {
            return Some(p);
        }
        if let Some((_, rest)) = name.rsplit_once('/') {
            name = rest;
        }
        let name = name.split('[').next().unwrap_or(name).trim();
        if let Some(p) = self.models.get(name) {
            return Some(p);
        }
        self.models.get(strip_date(name))
    }

    /// API-equivalent cost of one response at `at` (Unix ms) in nano-USD,
    /// or `None` when [`Catalog::price_response`] cannot price it.
    pub fn cost_nusd(&self, model: Option<&str>, at: Option<i64>, usage: &Usage) -> Option<i64> {
        self.price_response(model, at, usage).ok()
    }

    /// API-equivalent cost of one response at `at` (Unix ms) in nano-USD,
    /// or why it is unknown: the model has no row in force then, a tier it
    /// ran at has no multiplier, a kind of token it carries has no rate, or
    /// its size was not reported.
    pub fn price_response(
        &self,
        model: Option<&str>,
        at: Option<i64>,
        usage: &Usage,
    ) -> Result<i64, Unpriced> {
        let model = model.ok_or(Unpriced::NoModel)?;
        let price = self
            .rows(model)
            .ok_or(Unpriced::UnknownModel)?
            .at(at)
            .ok_or(Unpriced::NoRowAtItsTime)?;
        let tier_of = |tier: Option<&str>| {
            price.tier_multiplier(tier).ok_or_else(|| Unpriced::Tier {
                tier: tier.unwrap_or_default().to_owned(),
            })
        };
        let tier = tier_of(usage.service_tier.as_deref())?;
        let speed = tier_of(usage.speed.as_deref())?;
        // Input and output are reported for every response; without them
        // the response's size is unknown.
        let (input, output) = usage.input.zip(usage.output).ok_or(Unpriced::Unmeasured)?;
        // With `input` reported, an unknown total is one too large to count.
        let total_input = usage.total_input().ok_or(Unpriced::Unmeasured)?;
        let long = price.long.as_ref().filter(|l| total_input > l.above);
        let (in_rate, cached_rate, write_rate, write_1h_rate, out_rate) = match long {
            Some(l) => (
                l.input,
                l.cached_input,
                l.cache_write,
                l.cache_write_1h,
                l.output,
            ),
            None => (
                price.input,
                price.cached_input,
                price.cache_write,
                price.cache_write_1h,
                price.output,
            ),
        };
        // Longer-lived writes are part of `cache_write`; the rest are
        // written with the default lifetime. More longer-lived writes than
        // writes, or longer-lived writes without the total they are part of,
        // is an inconsistent record, priced as unknown.
        let write_1h = usage.cache_write_1h;
        let write_short = match (usage.cache_write, write_1h) {
            (None, None | Some(0)) => None,
            (None, Some(_)) => return Err(Unpriced::Unmeasured),
            (Some(w), h) => Some(w.checked_sub(h.unwrap_or(0)).ok_or(Unpriced::Unmeasured)?),
        };
        let token_cost = |tokens: u64, rate: Rate| {
            i128::from(tokens)
                .checked_mul(rate.pico_usd_per_token)
                .ok_or(Unpriced::Unmeasured)
        };
        let add = |sum: i128, part: i128| sum.checked_add(part).ok_or(Unpriced::Unmeasured);
        // Reasoning is billed at the output rate and is never part of
        // `output` (see `Usage::output`).
        let mut pico = add(token_cost(input, in_rate)?, token_cost(output, out_rate)?)?;
        pico = add(pico, token_cost(usage.reasoning.unwrap_or(0), out_rate)?)?;
        for (kind, tokens, rate) in [
            (TokenKind::CachedInput, usage.cached_input, cached_rate),
            (TokenKind::CacheWrite, write_short, write_rate),
            (TokenKind::CacheWrite1h, write_1h, write_1h_rate),
        ] {
            match (tokens, rate) {
                (None | Some(0), _) => {}
                (Some(t), Some(r)) => pico = add(pico, token_cost(t, r)?)?,
                (Some(_), None) => return Err(Unpriced::NoRate { tokens: kind }),
            }
        }
        // Pico-USD times two millionth multipliers, rounded once to nano-USD.
        let nusd = pico
            .checked_mul(tier.millionths)
            .and_then(|scaled| scaled.checked_mul(speed.millionths))
            .and_then(|scaled| {
                crate::money::rounded_quotient(scaled, 1_000 * 1_000_000 * 1_000_000)
            })
            .and_then(|nusd| i64::try_from(nusd).ok());
        nusd.ok_or(Unpriced::Unmeasured)
    }
}

/// A kind of token the catalog prices apart from plain input and output.
#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Hash,
    Serialize,
    Deserialize,
    schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum TokenKind {
    /// Input read from a cache.
    CachedInput,
    /// Input written to a cache with the default lifetime.
    CacheWrite,
    /// Input written to a cache with the vendor's longer lifetime.
    CacheWrite1h,
}

/// Why a response has no cost.
#[derive(
    Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Unpriced {
    /// The response names no model.
    NoModel,
    /// The catalog has no row for the model.
    UnknownModel,
    /// The model's rows all apply from a later day, or the response has no
    /// time and every row has a day.
    NoRowAtItsTime,
    /// The model has no multiplier for the service tier or speed it ran at.
    Tier { tier: String },
    /// The response carries tokens of a kind the model has no rate for.
    NoRate { tokens: TokenKind },
    /// Its input or output was not reported, or its counts disagree or are
    /// too large to count: its size is unknown. Such a response is
    /// unmeasured rather than unpriced.
    Unmeasured,
}

impl Unpriced {
    /// Whether the price catalog is what leaves the cost unknown, so that
    /// a row or rate added to it would price the response.
    pub fn is_catalog_gap(&self) -> bool {
        !matches!(self, Self::NoModel | Self::Unmeasured)
    }

    /// The reason in words, as status and usage print it.
    pub fn words(&self) -> String {
        match self {
            Self::NoModel => "no model named".into(),
            Self::UnknownModel => "no price for the model".into(),
            Self::NoRowAtItsTime => "no price in force at its time".into(),
            Self::Tier { tier } => format!("no price for the {tier} tier"),
            Self::NoRate { tokens } => format!(
                "no price for {}",
                match tokens {
                    TokenKind::CachedInput => "cache reads",
                    TokenKind::CacheWrite => "cache writes",
                    TokenKind::CacheWrite1h => "longer-lived cache writes",
                }
            ),
            Self::Unmeasured => "token counts not reported".into(),
        }
    }
}

/// `claude-opus-4-1-20250805` → `claude-opus-4-1`, `gpt-5-2025-08-07` →
/// `gpt-5`.
fn strip_date(name: &str) -> &str {
    let b = name.as_bytes();
    let digits = |s: &[u8]| s.iter().all(u8::is_ascii_digit);
    if b.len() > 9 && b[b.len() - 9] == b'-' && digits(&b[b.len() - 8..]) {
        return &name[..name.len() - 9];
    }
    if b.len() > 11
        && b[b.len() - 11] == b'-'
        && digits(&b[b.len() - 10..b.len() - 6])
        && b[b.len() - 6] == b'-'
        && b[b.len() - 3] == b'-'
    {
        return &name[..name.len() - 11];
    }
    name
}

#[cfg(test)]
mod tests;
