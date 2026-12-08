//! What embedding may spend. Two limits apply to every request to a paid
//! provider, in this order:
//!
//! 1. each model's free allowance, a one-time amount for the account: the
//!    tokens the archive has recorded as sent to the model since it began
//!    are counted against it, and a month's end does not refill it;
//! 2. beyond it, the monthly limit in dollars (`embed.monthly_limit_usd`),
//!    over the UTC calendar month, at the model's price.
//!
//! A request is admitted before it is sent, by an upper bound on its
//! tokens (one for each byte, since a token covers at least one, and a few
//! for what the provider adds to each input), so what is sent never passes
//! a limit; what it then cost is recorded with the vectors it bought, from
//! the provider's own count (`vectors.provider_call`). A request whose
//! answer was lost is recorded at its bound. The one request in flight when
//! the daemon is killed is not recorded.

use super::{EmbedError, Model, Provider};
use polylogue_model::LockExt as _;
use polylogue_model::money::{Amount, usd_display};
use polylogue_store::vectors::{ProviderCall, Vectors};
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

/// Requests admitted and not yet recorded, so two callers cannot both be
/// admitted into the room of one.
#[derive(Default)]
pub struct Spending {
    in_flight: Mutex<Vec<InFlight>>,
}

struct InFlight {
    id: u64,
    model: String,
    tokens: u64,
    cost: i64,
}

/// An admitted request, until it is recorded or given up.
pub(crate) struct Admitted<'a> {
    spending: &'a Spending,
    id: u64,
}

impl Drop for Admitted<'_> {
    fn drop(&mut self) {
        self.spending
            .in_flight
            .locked()
            .retain(|held| held.id != self.id);
    }
}

/// What a request bought: the vectors and the record to store with them.
/// Dropping it frees the request's room, so drop it after storing.
pub(crate) struct Bought<'a> {
    pub vectors: Vec<Vec<f32>>,
    /// `None` for a provider that costs nothing.
    pub call: Option<ProviderCall>,
    _admitted: Option<Admitted<'a>>,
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
    /// The tokens of `model` a request may be bounded by.
    fn room(&self, model: &Model) -> u64 {
        let free = self
            .models
            .iter()
            .find(|account| account.model == model.name)
            .map_or(0, |account| account.free_tokens_left);
        let paid = match model.price_per_mtok.map(|price| price.pico_usd_per_token()) {
            None => 0,
            Some(0) => return u64::MAX,
            Some(price) => {
                let left = i128::from((self.limit.nusd() - self.spent.nusd()).max(0));
                u64::try_from(left * 1_000 / price).unwrap_or(u64::MAX)
            }
        };
        free.saturating_add(paid)
    }

    /// Why no request of `model` fits.
    fn paused(&self, model: &Model) -> String {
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

/// What `tokens` of `model` cost beyond `free`, rounded up to nano-USD.
fn cost(model: &Model, tokens: u64, free: u64) -> i64 {
    let price = model
        .price_per_mtok
        .map_or(0, |price| price.pico_usd_per_token());
    let pico = i128::from(tokens.saturating_sub(free)) * price;
    i64::try_from((pico + 999) / 1_000).unwrap_or(i64::MAX)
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
        Self::account_with(&in_flight, store, provider, clock)
    }

    fn account_with(
        in_flight: &[InFlight],
        store: &Vectors,
        provider: &Provider,
        clock: &polylogue_model::WallClock,
    ) -> polylogue_store::Result<Account> {
        let (month, start) = month(clock);
        let sent = store.sent(start)?;
        let sent: Vec<_> = sent
            .iter()
            .filter(|sent| sent.provider == provider.name())
            .collect();
        let spent = sent.iter().map(|sent| sent.month_cost_nusd).sum::<i64>()
            + in_flight.iter().map(|held| held.cost).sum::<i64>();
        let models = provider
            .models
            .iter()
            .map(|model| {
                let recorded = sent
                    .iter()
                    .find(|sent| sent.model == model.name)
                    .map_or(0, |sent| sent.tokens.max(0) as u64);
                let held: u64 = in_flight
                    .iter()
                    .filter(|held| held.model == model.name)
                    .map(|held| held.tokens)
                    .sum();
                ModelAccount {
                    model: model.name.clone(),
                    tokens_sent: recorded,
                    free_tokens: model.free_tokens,
                    free_tokens_stated: model.free_tokens_stated,
                    free_tokens_left: model
                        .free_tokens
                        .saturating_sub(recorded.saturating_add(held)),
                    price_per_mtok: model.price_per_mtok,
                }
            })
            .collect();
        Ok(Account {
            month,
            spent: Amount(spent),
            limit: provider.monthly_limit,
            models,
        })
    }

    /// The tokens a request to `model` may be bounded by now.
    pub(crate) fn room(
        &self,
        store: &Vectors,
        provider: &Provider,
        model: &Model,
        clock: &polylogue_model::WallClock,
    ) -> Result<u64, EmbedError> {
        if !provider.is_paid() {
            return Ok(u64::MAX);
        }
        Ok(self.account(store, provider, clock)?.room(model))
    }

    /// Admits a request of at most `bound` tokens, or says why none fits.
    fn admit(
        &self,
        store: &Vectors,
        provider: &Provider,
        model: &Model,
        bound: u64,
        clock: &polylogue_model::WallClock,
    ) -> Result<Admitted<'_>, EmbedError> {
        let mut in_flight = self.in_flight.locked();
        let account = Self::account_with(&in_flight, store, provider, clock)?;
        if bound > account.room(model) {
            return Err(EmbedError::Paused(account.paused(model)));
        }
        let free = account
            .models
            .iter()
            .find(|account| account.model == model.name)
            .map_or(0, |account| account.free_tokens_left);
        let id = in_flight.last().map_or(0, |held| held.id + 1);
        in_flight.push(InFlight {
            id,
            model: model.name.clone(),
            tokens: bound,
            cost: cost(model, bound, free),
        });
        Ok(Admitted { spending: self, id })
    }

    /// Sends `inputs` to `model` when the limits admit them. `store` is a
    /// writable handle: a request whose answer was lost is recorded on it at
    /// its bound; a request that was answered is recorded by the caller,
    /// with the vectors it stores.
    pub(crate) fn buy(
        &self,
        store: &Vectors,
        provider: &Provider,
        model: &Model,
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
            .then(|| self.admit(store, provider, model, bound, clock))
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
                _admitted: admitted,
            }),
            Err(unanswered) => {
                if provider.is_paid()
                    && unanswered.maybe_counted
                    && let Err(error) = store.record_call(&call(bound, false), clock)
                {
                    polylogue_store::log!(
                        error,
                        "recording an embedding request whose answer was lost: {error}"
                    );
                }
                Err(unanswered.error)
            }
        }
    }
}
