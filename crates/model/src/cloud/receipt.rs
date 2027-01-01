//! What a provider reports that a cloud session used: token counters under
//! the provider's own names, and amounts of money or allowance.
//!
//! A receipt covers one turn, or the whole session up to the end of a turn.
//! Two totals of a session overlap, and the difference between them is not
//! the later turn's use: a turn submitted elsewhere can lie between them. So
//! a session's last total counts once, without saying which turn used what.

use super::join::{CloudSession, Conflict};
use super::line::{Fields, Gaps, Turn};
use super::{CloudTime, gap};
use crate::price::{Catalog, Unpriced, nano_usd};
use crate::{Json, JsonExt as _, Usage};
use query_language::number::Decimal;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

stored_names! {
    /// What a receipt covers.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub enum Scope {
        /// One turn.
        Turn => "turn",
        /// The whole session up to the end of the turn that has it.
        SessionTotal => "session_total",
        /// The provider does not say, or says it in a word not known here.
        Unknown => "unknown",
    }
}

/// Token counts as the provider reported them.
#[derive(
    Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, schemars::JsonSchema,
)]
pub struct Receipt {
    pub scope: Scope,
    /// By the provider's names. One it did not report is absent.
    pub counters: BTreeMap<String, u64>,
    /// Which counter each one is a part of, `none` when it is counted apart,
    /// or `unknown`.
    pub included_in: BTreeMap<String, String>,
    pub reported_by: Option<String>,
}

/// An amount a provider or client reported. Kinds are never added to each
/// other or to a calculated cost.
#[derive(
    Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, schemars::JsonSchema,
)]
pub struct ReportedAmount {
    /// `billed`, `allowance` or `estimate`.
    pub kind: String,
    /// Exact decimal text.
    pub value: String,
    pub unit: String,
    pub reported_by: Option<String>,
}

impl ReportedAmount {
    pub(super) fn read(amount: &Json) -> Option<Self> {
        let value = amount.text("value")?;
        Decimal::parse(value)?;
        Some(Self {
            kind: amount.text("kind")?.to_owned(),
            value: value.to_owned(),
            unit: amount.text("unit")?.to_owned(),
            reported_by: amount.text("reported_by").map(str::to_owned),
        })
    }

    fn is_zero(&self) -> bool {
        Decimal::parse(&self.value) == Decimal::parse("0")
    }
}

const INPUT: &str = "input_tokens";
const CACHE_READ: [&str; 2] = ["cached_input_tokens", "cache_read_input_tokens"];
const CACHE_WRITE: [&str; 2] = ["cache_write_input_tokens", "cache_creation_input_tokens"];
const OUTPUT: &str = "output_tokens";
const REASONING: &str = "reasoning_output_tokens";

/// How a counter relates to a total it could be a part of.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Relation {
    Part,
    Apart,
    Unknown,
}

/// A receipt in the kinds of token Polylogue counts.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, schemars::JsonSchema)]
pub struct Measured {
    /// `input` and `output` stay unknown while it is unknown whether a cache
    /// or reasoning counter is a part of them.
    #[serde(flatten)]
    pub usage: Usage,
    /// The output with its reasoning, known when the split is not.
    pub output_including_reasoning: Option<u64>,
    /// Counters under names that are none of the kinds.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub other: BTreeMap<String, u64>,
}

/// Why a receipt has no API-equivalent price.
#[derive(
    Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Unpriceable {
    /// It is a total of the whole session, whose turns can have run on
    /// several models at several times.
    SessionTotal,
    /// What it covers is unknown.
    UnknownScope,
    /// Whether the cache counters are a part of the input is unknown, so how
    /// much input was not cached is too.
    CacheSplit,
    /// It counts tokens under a name that has no price here.
    OtherCounter,
    /// The price depends on the size of each prompt, and only their sum is
    /// reported.
    PromptSize,
    /// The model the turn ran on, its counts or the price list leave it open.
    Unpriced { reason: Unpriced },
}

impl Unpriceable {
    pub fn words(&self) -> String {
        match self {
            Self::SessionTotal => "a session total, not split between turns".into(),
            Self::UnknownScope => "what the counts cover is unknown".into(),
            Self::CacheSplit => "how much of the input was cached is unknown".into(),
            Self::OtherCounter => "counts tokens of a kind that has no price here".into(),
            Self::PromptSize => "the price depends on the size of each prompt".into(),
            Self::Unpriced {
                reason: Unpriced::NoModel,
            } => "the model that ran is not reported".into(),
            Self::Unpriced { reason } => reason.words(),
        }
    }
}

impl Receipt {
    /// Reads a receipt. One without counts, or with nothing but zeros where
    /// the provider reports none, is missing, and `gaps` says why.
    pub(super) fn read(usage: &Json, path: &str, gaps: &mut Gaps) -> Option<Self> {
        let mut fields = Fields::of(usage);
        let mut counters = BTreeMap::new();
        for (name, count) in usage.object("counters").into_iter().flatten() {
            if let Some(count) = count.as_u64() {
                counters.insert(name.clone(), count);
            } else if !count.is_null() {
                gaps.insert(format!("{path}.counters.{name}"), gap::MALFORMED.into());
            }
        }
        let missing = if counters.is_empty() {
            Some(gap::NOT_REPORTED)
        } else if counters.values().all(|count| *count == 0) {
            Some(gap::ZERO_PLACEHOLDER)
        } else {
            None
        };
        if let Some(reason) = missing {
            gaps.entry(path.to_owned())
                .or_insert_with(|| reason.to_owned());
            return None;
        }
        Some(Self {
            scope: fields
                .text("scope")
                .and_then(|scope| Scope::from_name(&scope))
                .unwrap_or(Scope::Unknown),
            counters,
            included_in: usage
                .object("included_in")
                .into_iter()
                .flatten()
                .filter_map(|(name, total)| Some((name.clone(), total.as_str()?.to_owned())))
                .collect(),
            reported_by: fields.text("reported_by"),
        })
    }

    fn named(&self, names: &[&'static str]) -> Option<(&'static str, u64)> {
        names
            .iter()
            .find_map(|name| Some((*name, *self.counters.get(*name)?)))
    }

    fn relation(&self, counter: &str, total: &str) -> Relation {
        match self.included_in.get(counter).map(String::as_str) {
            Some("none") => Relation::Apart,
            Some(of) if of == total => Relation::Part,
            _ => Relation::Unknown,
        }
    }

    /// The counters by kind. A sum or remainder is made only from counters
    /// whose relation the receipt states.
    pub fn measured(&self) -> Measured {
        let read = self.named(&CACHE_READ);
        let write = self.named(&CACHE_WRITE);
        let mut including = self.counters.get(INPUT).copied();
        // A cache count the provider did not report leaves the split unknown.
        let mut uncached = including.filter(|_| read.is_some());
        for (name, count) in read.into_iter().chain(write) {
            match self.relation(name, INPUT) {
                Relation::Part => uncached = uncached.and_then(|input| input.checked_sub(count)),
                Relation::Apart => including = including.and_then(|all| all.checked_add(count)),
                Relation::Unknown => uncached = None,
            }
        }
        let stated = self.counters.get(OUTPUT).copied();
        let reasoning = self.counters.get(REASONING).copied();
        let (output, output_including_reasoning) = match reasoning {
            None => (stated, stated),
            Some(count) => match self.relation(REASONING, OUTPUT) {
                Relation::Part => (stated.and_then(|all| all.checked_sub(count)), stated),
                Relation::Apart => (stated, stated.and_then(|own| own.checked_add(count))),
                Relation::Unknown => (None, stated),
            },
        };
        let known = |name: &str| {
            [INPUT, OUTPUT, REASONING].contains(&name)
                || read.is_some_and(|(read, _)| read == name)
                || write.is_some_and(|(write, _)| write == name)
        };
        Measured {
            usage: Usage {
                input: uncached,
                cached_input: read.map(|(_, count)| count),
                cache_write: write.map(|(_, count)| count),
                output,
                reasoning,
                input_including_cache: including,
                ..Usage::default()
            },
            output_including_reasoning,
            other: self
                .counters
                .iter()
                .filter(|(name, count)| **count > 0 && !known(name))
                .map(|(name, count)| (name.clone(), *count))
                .collect(),
        }
    }
}

impl Turn {
    /// Drops an amount of zero beside counts that are only placeholders: the
    /// provider reported neither.
    pub(super) fn without_placeholder_amounts(mut self) -> Self {
        let placeholder = |gaps: &Gaps| {
            gaps.get("usage")
                .is_some_and(|reason| reason == gap::ZERO_PLACEHOLDER)
        };
        if placeholder(&self.gaps) && self.amounts.iter().any(ReportedAmount::is_zero) {
            self.amounts.retain(|amount| !amount.is_zero());
            self.gaps
                .insert("amounts".into(), gap::ZERO_PLACEHOLDER.into());
        }
        self
    }

    /// What the turn would have cost at API list prices, in nano-USD, from
    /// the model the provider says ran. A requested model prices nothing.
    pub fn api_equivalent(&self, receipt: &Receipt, catalog: &Catalog) -> Result<i64, Unpriceable> {
        match receipt.scope {
            Scope::Turn => {}
            Scope::SessionTotal => return Err(Unpriceable::SessionTotal),
            Scope::Unknown => return Err(Unpriceable::UnknownScope),
        }
        let measured = receipt.measured();
        if !measured.other.is_empty() {
            return Err(Unpriceable::OtherCounter);
        }
        let usage = &measured.usage;
        let model = self.observed_model.as_deref();
        if model.is_some() && usage.input.is_none() && usage.input_including_cache.is_some() {
            return Err(Unpriceable::CacheSplit);
        }
        let at = self.at().map(|time| time.at.unix_ms());
        let priced = |prompt| {
            catalog
                .price_tokens(model, at, usage, prompt)
                .map_err(|reason| Unpriceable::Unpriced { reason })
        };
        // A turn can send many prompts. When all of them together stay in
        // the price of the shortest one, each of them does.
        let cost = priced(0)?;
        if priced(usage.total_input().unwrap_or(0))? != cost {
            return Err(Unpriceable::PromptSize);
        }
        nano_usd(cost).ok_or(Unpriceable::Unpriced {
            reason: Unpriced::Unmeasured,
        })
    }
}

/// What a session's receipts add up to: which of them count, by the turns
/// that have them, so that no use counts twice.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Counted {
    /// The provider's total of the session up to the end of one turn. It
    /// includes turns no line lists, and nothing says which turn used what.
    SessionTotal { turn: String },
    /// Receipts of single turns, each counted once.
    Turns { turns: Vec<String> },
    /// No receipt, or none whose scope is known.
    Nothing,
    /// Receipts that contradict each other. None is counted.
    Conflicting { conflicts: Vec<Conflict> },
}

/// A session header's separate view of provider receipts. A transcript
/// can describe the same work, so these numbers never enter its totals.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostedUsage {
    pub stores: usize,
    pub turns: usize,
    pub counted_receipts: usize,
    pub session_total: bool,
    pub uncovered_turns: usize,
    pub conflicts: usize,
    pub input_including_cache: Option<u64>,
    pub output_including_reasoning: Option<u64>,
    pub priced_turns: usize,
    /// Just the priced turns. No total or unpriced receipt contributes.
    pub api_equivalent_nusd: Option<i64>,
    pub unpriced: BTreeSet<Unpriceable>,
}

impl CloudSession {
    pub fn hosted_usage(&self, catalog: &Catalog) -> HostedUsage {
        let mut counted_receipts = 0;
        let mut priced_turns = 0;
        let mut unpriced = BTreeSet::new();
        let mut input = Some(0u64);
        let mut output = Some(0u64);
        let mut price = Some(0i64);
        for (turn, receipt) in self.counted_receipts() {
            counted_receipts += 1;
            let measured = receipt.measured();
            // The provider's named counter survives in Measured even if
            // another counter may overlap it. Don't call it an inclusive sum.
            let unsplit = |name: &str, total: &str| {
                receipt.counters.get(name).is_some_and(|count| *count > 0)
                    && receipt.relation(name, total) == Relation::Unknown
            };
            input = input
                .filter(|_| {
                    !CACHE_READ
                        .iter()
                        .chain(&CACHE_WRITE)
                        .any(|&name| unsplit(name, INPUT))
                })
                .and_then(|total| total.checked_add(measured.usage.input_including_cache?));
            output = output
                .filter(|_| !unsplit(REASONING, OUTPUT))
                .and_then(|total| total.checked_add(measured.output_including_reasoning?));
            match turn.api_equivalent(receipt, catalog) {
                Ok(amount) => {
                    priced_turns += 1;
                    price = price.and_then(|total| total.checked_add(amount));
                }
                Err(reason) => {
                    unpriced.insert(reason);
                }
            }
        }
        let conflicts = match &self.counted {
            Counted::Conflicting { conflicts } => conflicts.len(),
            _ => 0,
        };
        let covered = match &self.counted {
            Counted::SessionTotal { turn } => self
                .turns
                .iter()
                .position(|t| t.id == *turn)
                .map_or(0, |i| i + 1),
            _ => counted_receipts,
        };
        HostedUsage {
            stores: self.stores.len(),
            turns: self.turns.len(),
            counted_receipts,
            session_total: matches!(self.counted, Counted::SessionTotal { .. }),
            uncovered_turns: self.turns.len() - covered,
            conflicts: conflicts + self.conflicts.len(),
            input_including_cache: input.filter(|_| counted_receipts > 0),
            output_including_reasoning: output.filter(|_| counted_receipts > 0),
            priced_turns,
            api_equivalent_nusd: price.filter(|_| priced_turns > 0),
            unpriced,
        }
    }
}

/// Why a turn's use is in nothing counted, where its line gives no reason.
mod uncounted {
    pub const CONFLICT: &str = "conflict";
    pub const UNKNOWN_SCOPE: &str = "unknown_scope";
    pub const UNKNOWN: &str = "unknown";
}

impl CloudSession {
    /// The turns with a receipt, in the session's order of turns.
    pub fn receipts(&self) -> impl Iterator<Item = (&Turn, &Receipt)> {
        receipts(&self.turns)
    }

    /// The receipts that count.
    pub fn counted_receipts(&self) -> impl Iterator<Item = (&Turn, &Receipt)> {
        self.receipts()
            .filter(|(turn, receipt)| match &self.counted {
                Counted::SessionTotal { turn: id } => turn.id == *id,
                // In this case every single-turn receipt counts (see counted).
                Counted::Turns { .. } => receipt.scope == Scope::Turn,
                Counted::Nothing | Counted::Conflicting { .. } => false,
            })
    }

    /// Why what the turn used is in no receipt that counts, or `None` when
    /// it is. A session total covers the turns listed up to its own.
    pub fn uncounted<'s>(&'s self, turn: &'s Turn) -> Option<&'s str> {
        let place = |id: &str| self.turns.iter().position(|turn| turn.id == id);
        let covered = match &self.counted {
            Counted::SessionTotal { turn: last } => place(&turn.id) <= place(last),
            Counted::Turns { turns } => turns.contains(&turn.id),
            Counted::Nothing | Counted::Conflicting { .. } => false,
        };
        if covered {
            return None;
        }
        Some(match &turn.usage {
            Some(_) if matches!(self.counted, Counted::Conflicting { .. }) => uncounted::CONFLICT,
            Some(_) => uncounted::UNKNOWN_SCOPE,
            None => turn
                .gaps
                .get("usage")
                .map_or(uncounted::UNKNOWN, String::as_str),
        })
    }
}

fn receipts(turns: &[Turn]) -> impl Iterator<Item = (&Turn, &Receipt)> {
    turns
        .iter()
        .filter_map(|turn| Some((turn, turn.usage.as_ref()?)))
}

/// What of the receipts can be counted without counting any use twice. A turn
/// whose receipts differ has none that stands: it is a gap like any other,
/// and what its neighbours state still counts. `orders` has the turns as each
/// line lists them.
pub(super) fn counted(turns: &[Turn], orders: &BTreeSet<Vec<String>>) -> Counted {
    let of = |scope: Scope| -> Vec<(&Turn, &Receipt)> {
        receipts(turns)
            .filter(|(_, receipt)| receipt.scope == scope)
            .collect()
    };
    let ids = |of: &[(&Turn, &Receipt)]| -> Vec<String> {
        of.iter().map(|(turn, _)| turn.id.clone()).collect()
    };
    let totals = of(Scope::SessionTotal);
    let single = of(Scope::Turn);
    if totals.is_empty() {
        return if single.is_empty() {
            Counted::Nothing
        } else {
            Counted::Turns {
                turns: ids(&single),
            }
        };
    }
    let mut conflicts = Vec::new();
    if !single.is_empty() {
        conflicts.push(Conflict::Scopes {
            session_totals: ids(&totals),
            turns: ids(&single),
        });
    }
    match in_order(&totals, orders) {
        Some(ordered) => {
            conflicts.extend(decreasing(&ordered));
            if let (true, Some((turn, _))) = (conflicts.is_empty(), ordered.last()) {
                return Counted::SessionTotal {
                    turn: turn.id.clone(),
                };
            }
        }
        None => conflicts.push(Conflict::Order {
            turns: ids(&totals),
        }),
    }
    Counted::Conflicting { conflicts }
}

/// Session totals from the first to the last, when that is known: from one
/// line that lists all their turns, else from when each ended. `None` when
/// neither says, or when they contradict each other.
fn in_order<'t>(
    totals: &[(&'t Turn, &'t Receipt)],
    orders: &BTreeSet<Vec<String>>,
) -> Option<Vec<(&'t Turn, &'t Receipt)>> {
    let place = |id: &String| totals.iter().position(|(turn, _)| turn.id == *id);
    // Each line's own order of these turns.
    let listed: BTreeSet<Vec<usize>> = orders
        .iter()
        .map(|order| order.iter().filter_map(place).collect())
        .collect();
    let mut whole = listed.iter().filter(|order| order.len() == totals.len());
    let order = match (whole.next(), whole.next()) {
        (Some(order), None) => order.clone(),
        (Some(_), Some(_)) => return None,
        (None, _) => {
            let mut ended: Vec<(&CloudTime, usize)> = totals
                .iter()
                .enumerate()
                .map(|(place, (turn, _))| Some((turn.ended.as_ref()?, place)))
                .collect::<Option<_>>()?;
            ended.sort();
            if ended.windows(2).any(|pair| pair[0].0.at == pair[1].0.at) {
                return None;
            }
            ended.into_iter().map(|(_, place)| place).collect()
        }
    };
    let agrees = |listed: &Vec<usize>| {
        listed
            .iter()
            .map(|turn| order.iter().position(|place| place == turn))
            .is_sorted()
    };
    listed
        .iter()
        .all(agrees)
        .then(|| order.iter().map(|place| totals[*place]).collect())
}

/// Every counter that is smaller in a later total. A counter one of them
/// does not report is compared with the last one that does.
fn decreasing(totals: &[(&Turn, &Receipt)]) -> Vec<Conflict> {
    let mut last = BTreeMap::<&str, (&str, u64)>::new();
    let mut found = Vec::new();
    for (turn, receipt) in totals {
        for (counter, count) in &receipt.counters {
            let before = last.insert(counter, (&turn.id, *count));
            if let Some((earlier, before)) = before.filter(|(_, before)| before > count) {
                found.push(Conflict::Decreasing {
                    counter: counter.clone(),
                    earlier: earlier.to_owned(),
                    before,
                    later: turn.id.clone(),
                    after: *count,
                });
            }
        }
    }
    found
}
