//! What embedding may spend. Two limits apply to every request to a paid
//! provider, in this order:
//!
//! 1. each model's free allowance, a one-time amount for the account: the
//!    tokens the archive has recorded as sent to the model since it began
//!    are counted against it, and a month's end does not refill it;
//! 2. beyond it, the monthly limit in dollars (`embed.monthly_limit_usd`),
//!    over the UTC calendar month, at the model's price.
//!
//! Letting a request in counts committed charges plus the worst settlement order of
//! all outstanding bounds, including the proposed request. The provider
//! must respect the token bound and the configured terms. Calls can run
//! concurrently, and each commit assigns free tokens from the ledger.
//!
//! A known refusal releases its reservation. Other calls stay reserved
//! until recorded at reported usage, or at the bound for a lost answer
//! or missing usage. If even the call alone cannot be recorded, its bound
//! stays in memory. Unrecorded reservations do not survive a daemon stop.
//!
//! No paid token is sent while a model the text may go to has free tokens
//! for it: a request names whether it may use only a model's free tokens
//! or the monthly limit too ([`Tokens`]), and the callers try the free
//! tokens of every model first ([`Provider::routes`]).

use super::{EmbedError, Model, Provider};
use polylogue_model::LockExt as _;
use polylogue_model::money::{Amount, usd_display};
use polylogue_store::vectors::{ProviderCall, Vectors};
use std::collections::BTreeMap;
use std::sync::Mutex;

/// Tokens the provider may add to each input beyond its bytes.
const INPUT_OVERHEAD_TOKENS: u64 = 32;

/// An upper bound on the tokens the provider counts for `inputs`.
pub(crate) fn bound(inputs: &[String]) -> u64 {
    inputs
        .iter()
        .map(|input| input.len() as u64 + INPUT_OVERHEAD_TOKENS)
        .sum()
}

/// The UTC calendar month `clock` is in: its label and its first instant.
pub(crate) fn month(clock: &polylogue_model::WallClock) -> (String, i64) {
    let now = clock.now().to_zoned(jiff::tz::TimeZone::UTC);
    let start = jiff::civil::date(now.year(), now.month(), 1)
        .to_zoned(jiff::tz::TimeZone::UTC)
        .map_or(0, |start| start.timestamp().as_millisecond());
    (format!("{:04}-{:02}", now.year(), now.month()), start)
}

/// Requests let in and not yet recorded, so two callers cannot both be
/// let into the room of one.
#[derive(Default)]
pub struct Spending {
    in_flight: Mutex<Vec<InFlight>>,
    /// Whether a fill is finding and buying missing vectors now.
    filling: Mutex<bool>,
    fill_ended: std::sync::Condvar,
    /// Fills waiting for their turn.
    waiting: std::sync::atomic::AtomicUsize,
}

struct InFlight {
    id: u64,
    provider: &'static str,
    model: String,
    tokens: u64,
    allowance: u64,
    price: Option<i128>,
}

/// Which of a model's tokens a request may use.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Tokens {
    /// Only what is left of its free allowance.
    Free,
    /// Its free allowance and then the monthly limit.
    Paid,
}

/// An admitted request, until it is recorded or given up.
pub(crate) struct Admitted<'a> {
    spending: &'a Spending,
    /// Clear to leave an unrecordable request charged until shutdown.
    id: Option<u64>,
}

impl Drop for Admitted<'_> {
    fn drop(&mut self) {
        if let Some(id) = self.id {
            self.spending
                .in_flight
                .locked()
                .retain(|held| held.id != id);
        }
    }
}

/// What a request bought: the vectors and the record to store with them.
/// Dropping it frees the request's room, so drop it after storing, or
/// [`count`](Self::count) it when it cannot be stored.
pub(crate) struct Bought<'a> {
    pub vectors: Vec<Vec<f32>>,
    /// `None` for a provider that costs nothing.
    pub call: Option<ProviderCall>,
    admitted: Option<Admitted<'a>>,
}

impl Bought<'_> {
    /// Counts an answer whose vectors are not stored: its record is written
    /// alone, and when that fails too the request stays charged in memory.
    pub(crate) fn count(self, store: &Vectors, clock: &polylogue_model::WallClock) {
        let Some(call) = &self.call else {
            return;
        };
        if let Err(error) = store.record_call(call, clock) {
            polylogue_store::log!(
                error,
                "recording an answered embedding request: {error}; it stays charged until the daemon stops"
            );
            if let Some(mut admitted) = self.admitted {
                admitted.id = None;
            }
        }
    }
}

/// One fill's turn: the background fill and `embed --yes` find and buy
/// missing vectors one at a time, so neither buys what the other is buying.
pub(crate) struct FillTurn<'a>(&'a Spending);

impl Drop for FillTurn<'_> {
    fn drop(&mut self) {
        *self.0.filling.locked() = false;
        self.0.fill_ended.notify_all();
    }
}

/// One model's allowance, as status shows it.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ModelAccount {
    pub model: String,
    /// Tokens sent since the archive began.
    pub tokens_sent: u64,
    /// The one-time free allowance the daemon works from, whether
    /// `embed.free_tokens.MODEL` states it (otherwise it is the built-in
    /// assumption, which the account may not match), and what is left of it
    /// after the tokens sent.
    pub free_tokens: u64,
    pub free_tokens_stated: bool,
    pub free_tokens_left: u64,
    /// Dollars per million tokens beyond the allowance; absent when unknown.
    pub price_per_mtok: Option<polylogue_model::Rate>,
}

/// What has been spent and what may still be.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Account {
    /// The UTC calendar month the spending is counted over (`2026-12`).
    pub month: String,
    #[serde(deserialize_with = "super::written_amount")]
    #[schemars(with = "super::WrittenAmount")]
    pub spent: Amount,
    #[serde(deserialize_with = "super::written_amount")]
    #[schemars(with = "super::WrittenAmount")]
    pub limit: Amount,
    pub models: Vec<ModelAccount>,
}

impl Account {
    /// Why no request of `model` fits.
    fn paused(&self, model: &Model, tokens: Tokens) -> String {
        if tokens == Tokens::Free {
            return format!(
                "the free tokens of `{}` do not cover the request",
                model.name
            );
        }
        if model.price_per_mtok.is_none() {
            return format!(
                "the free tokens of `{}` are used up and its price is unknown; set `embed.price_per_mtok`",
                model.name
            );
        }
        if self.limit.nusd() == 0 {
            return format!(
                "the free tokens of `{}` are used up and `embed.monthly_limit_usd` is 0",
                model.name
            );
        }
        format!(
            "the embedding limit of {} for {} is reached ({} spent); it resumes next month, or now with a higher `embed.monthly_limit_usd`",
            usd_display(self.limit.nusd()),
            self.month,
            usd_display(self.spent.nusd()),
        )
    }
}

/// One model's unrecorded requests, including any whose write failed.
/// Keep the terms a request was let in under even if settings change between requests.
struct Reservations {
    calls: Vec<(i128, u64)>,
    free: u64,
    unknown_price: bool,
}

impl Reservations {
    fn new(free: u64) -> Self {
        Self {
            free,
            calls: Vec::new(),
            unknown_price: false,
        }
    }

    fn free_left(&self, free: u64) -> u64 {
        self.calls
            .iter()
            .fold(self.free.min(free), |left, &(_, bound)| {
                left.saturating_sub(bound)
            })
    }

    /// The ledger awards free tokens in commit order. Giving them to the
    /// cheapest calls first leaves the most expensive possible paid tokens.
    /// A smaller answer or a refusal can only reduce this bound.
    fn cost(&self) -> i128 {
        let mut free = self.free;
        let mut pico = 0_i128;
        let mut rounding = 0_i128;
        for &(price, bound) in &self.calls {
            let paid = bound.saturating_sub(free);
            free = free.saturating_sub(bound);
            pico = pico.saturating_add(i128::from(paid).saturating_mul(price));
            // Each call at a fractional rate could round up by half a
            // nano-dollar, even one that is free in this ordering.
            if price % 1_000 != 0 {
                rounding += 500;
            }
        }
        // Cover both the unrounded charge and the sum of individually
        // rounded ledger entries. Zero dollars must admit only free tokens.
        if pico == 0 {
            0
        } else {
            pico.saturating_add(rounding.max(999)) / 1_000
        }
    }

    fn room(mut self, model: &Model, tokens: Tokens, recorded: u64, remaining: i128) -> u64 {
        let free = model.free_tokens.saturating_sub(recorded);
        let budget = remaining + self.cost();
        self.free = self.free.min(free);
        let left = self.free_left(self.free);
        let Some(price) = model.price_per_mtok.map(|price| price.pico_usd_per_token()) else {
            return left;
        };
        if self.unknown_price || (tokens == Tokens::Free && price != 0) {
            return left;
        }
        // All listed rates are whole nano-dollars per token. At a
        // single such rate the excess costs the same in every order.
        if self.calls.is_empty()
            || (price % 1_000 == 0 && self.calls.iter().all(|&(rate, _)| rate == price))
        {
            if price == 0 {
                return u64::MAX;
            }
            let paid = (budget - self.cost()).max(0) * 1_000 / price;
            return left.saturating_add(u64::try_from(paid).unwrap_or(u64::MAX));
        }
        // A cheaper candidate can displace a dearer call from the free
        // allowance. Find the largest fitting bound in memory, without
        // re-reading the ledger or serializing provider calls.
        let index = self.calls.partition_point(|&(rate, _)| rate < price);
        self.calls.insert(index, (price, 0));
        let mut low = left;
        let mut high = u64::MAX;
        while low < high {
            let mid = low + (high - low).div_ceil(2);
            self.calls[index].1 = mid;
            if self.cost() <= budget {
                low = mid;
            } else {
                high = mid - 1;
            }
        }
        low
    }
}

impl Spending {
    /// The account as the archive records it, with the requests in flight
    /// counted at their bounds.
    pub(crate) fn account(
        &self,
        store: &Vectors,
        provider: &Provider,
        clock: &polylogue_model::WallClock,
    ) -> polylogue_store::Result<Account> {
        let in_flight = self.in_flight.locked();
        Self::account_with(&in_flight, store, provider, clock, None).map(|(account, _)| account)
    }

    fn account_with(
        in_flight: &[InFlight],
        store: &Vectors,
        provider: &Provider,
        clock: &polylogue_model::WallClock,
        request: Option<(&Model, Tokens)>,
    ) -> polylogue_store::Result<(Account, u64)> {
        let (month, start) = month(clock);
        let mut sent = store.sent(start)?;
        sent.retain(|sent| sent.provider == provider.name());
        let recorded = |model: &str| {
            sent.iter()
                .find(|sent| sent.model == model)
                .map_or(0, |sent| sent.tokens.max(0) as u64)
        };
        let mut spent = sent
            .iter()
            .map(|sent| i128::from(sent.month_cost_nusd))
            .sum::<i128>();
        let mut pending = BTreeMap::<&str, Reservations>::new();
        for held in in_flight
            .iter()
            .filter(|held| held.provider == provider.name())
        {
            let free = held.allowance.saturating_sub(recorded(&held.model));
            let group = pending
                .entry(&held.model)
                .or_insert_with(|| Reservations::new(free));
            // If the allowance was corrected, rely only on the portion
            // common to every outstanding call.
            group.free = group.free.min(free);
            group.unknown_price |= held.price.is_none();
            group
                .calls
                .push((held.price.unwrap_or_default(), held.tokens));
        }
        for group in pending.values_mut() {
            group.calls.sort_unstable();
            spent += group.cost();
        }
        let models = provider
            .models
            .iter()
            .map(|model| {
                let recorded = recorded(&model.name);
                let free = model.free_tokens.saturating_sub(recorded);
                let free_tokens_left = pending
                    .get(model.name.as_str())
                    .map_or(free, |group| group.free_left(free));
                ModelAccount {
                    model: model.name.clone(),
                    tokens_sent: recorded,
                    free_tokens: model.free_tokens,
                    free_tokens_stated: model.free_tokens_stated,
                    free_tokens_left,
                    price_per_mtok: model.price_per_mtok,
                }
            })
            .collect();
        let room = request.map_or(0, |(model, tokens)| {
            pending
                .remove(model.name.as_str())
                .unwrap_or_else(|| Reservations::new(model.free_tokens))
                .room(
                    model,
                    tokens,
                    recorded(&model.name),
                    i128::from(provider.monthly_limit.nusd()) - spent,
                )
        });
        Ok((
            Account {
                month,
                spent: Amount(i64::try_from(spent).unwrap_or(i64::MAX)),
                limit: provider.monthly_limit,
                models,
            },
            room,
        ))
    }

    /// Waits for the fill in progress, if any, and takes the turn. The
    /// caller's deadline and cancellation end the wait.
    pub(crate) fn fill_turn(&self) -> polylogue_store::Result<FillTurn<'_>> {
        use std::sync::atomic::Ordering;
        let limit = polylogue_store::read::limit::ReadLimit::current();
        let mut filling = self.filling.locked();
        if *filling {
            self.waiting.fetch_add(1, Ordering::AcqRel);
            while *filling {
                if let Some(Err(error)) = limit.as_ref().map(|limit| limit.check()) {
                    self.waiting.fetch_sub(1, Ordering::AcqRel);
                    return Err(error);
                }
                filling = polylogue_model::unpoisoned(
                    self.fill_ended
                        .wait_timeout(filling, std::time::Duration::from_millis(50)),
                )
                .0;
            }
            self.waiting.fetch_sub(1, Ordering::AcqRel);
        }
        *filling = true;
        Ok(FillTurn(self))
    }

    /// Fills waiting for their turn now.
    #[cfg(test)]
    pub(crate) fn waiting(&self) -> usize {
        self.waiting.load(std::sync::atomic::Ordering::Acquire)
    }

    /// The tokens a request to `model` may be bounded by now.
    pub(crate) fn room(
        &self,
        store: &Vectors,
        provider: &Provider,
        model: &Model,
        tokens: Tokens,
        clock: &polylogue_model::WallClock,
    ) -> Result<u64, EmbedError> {
        if !provider.is_paid() {
            return Ok(u64::MAX);
        }
        let in_flight = self.in_flight.locked();
        let (_, room) =
            Self::account_with(&in_flight, store, provider, clock, Some((model, tokens)))?;
        Ok(room)
    }

    /// Admits a request of at most `bound` tokens, or says why none fits.
    fn admit(
        &self,
        store: &Vectors,
        provider: &Provider,
        model: &Model,
        bound: u64,
        tokens: Tokens,
        clock: &polylogue_model::WallClock,
    ) -> Result<Admitted<'_>, EmbedError> {
        let mut in_flight = self.in_flight.locked();
        let (account, room) =
            Self::account_with(&in_flight, store, provider, clock, Some((model, tokens)))?;
        if bound > room {
            return Err(EmbedError::Paused(account.paused(model, tokens)));
        }
        let id = in_flight.last().map_or(0, |held| held.id + 1);
        in_flight.push(InFlight {
            id,
            provider: provider.name(),
            model: model.name.clone(),
            tokens: bound,
            allowance: model.free_tokens,
            price: model.price_per_mtok.map(|price| price.pico_usd_per_token()),
        });
        Ok(Admitted {
            spending: self,
            id: Some(id),
        })
    }

    /// Sends `inputs` to `model` when `tokens` of it admit them. `store` is
    /// a writable handle: a request whose answer was lost is recorded on it
    /// at its bound; a request that was answered is recorded by the caller,
    /// with the vectors it stores, or counted with [`Bought::count`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn buy(
        &self,
        store: &Vectors,
        provider: &Provider,
        model: &Model,
        tokens: Tokens,
        inputs: &[String],
        query: bool,
        clock: &polylogue_model::WallClock,
    ) -> Result<Bought<'_>, EmbedError> {
        if !provider.calls {
            return Err(EmbedError::CallsOff);
        }
        let bound = bound(inputs);
        let admitted = provider
            .is_paid()
            .then(|| self.admit(store, provider, model, bound, tokens, clock))
            .transpose()?;
        let call = |tokens: u64, reported: bool| ProviderCall {
            provider: provider.name().into(),
            model: model.name.clone(),
            query,
            inputs: inputs.len() as u64,
            tokens,
            reported,
            free_allowance: model.free_tokens,
            pico_usd_per_token: model
                .price_per_mtok
                .map_or(0, |price| price.pico_usd_per_token()),
        };
        match provider.ask(model, inputs, query) {
            Ok(embedded) => Ok(Bought {
                call: provider
                    .is_paid()
                    .then(|| call(embedded.tokens.unwrap_or(bound), embedded.tokens.is_some())),
                vectors: embedded.vectors,
                admitted,
            }),
            Err(unanswered) => {
                if provider.is_paid() && unanswered.maybe_counted {
                    Bought {
                        vectors: Vec::new(),
                        call: Some(call(bound, false)),
                        admitted,
                    }
                    .count(store, clock);
                }
                Err(unanswered.error)
            }
        }
    }
}
