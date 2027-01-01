//! Finding the prose that lacks a vector and buying its vectors: the walk
//! the background stage and `polylogue embed` share, the preview of what a
//! build would buy, and the `embed` operation.

use super::spending::{Account, Spending, Tokens};
use super::{Context, EmbedError, Model, Provider, ProviderKind, optional_written_amount};
use crate::daemon::Failure;
use crate::daemon::service::error;
use command_surface::Answer as Answered;
use polylogue_model::money::Amount;
use polylogue_store::Reader;
use polylogue_store::vectors::{CHUNK_CHARS, ProseCursor, ProseText, Space, Vector, Vectors};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::time::{Duration, Instant};

/// Messages walked per page.
pub(crate) const PAGE_MESSAGES: u64 = 512;

/// A request stays under this share of the provider's bounds, which are
/// counted in tokens the request can only estimate.
const BOUND_SHARE: (u64, u64) = (3, 4);

/// Which chunks of a text a walk asks for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Chunks {
    /// The first chunk: every text becomes findable by its beginning.
    First,
    /// The chunks after the first, of texts longer than one.
    Rest,
    All,
}

/// One chunk without a vector.
pub(crate) struct Pending {
    hash: Vec<u8>,
    chunk: u32,
    text: String,
    /// Its text has more than one chunk: pasted documents, logs and long
    /// reports go to the cheapest model of the space.
    long: bool,
}

/// What a walk found.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Found {
    /// Texts with a chunk to embed, and texts with none.
    pub texts: u64,
    pub already_embedded: u64,
    pub chunks: u64,
    pub characters: u64,
}

/// What ranks together with the provider's vectors now.
struct Stored {
    /// The values in a vector; `None` until the first is stored.
    dims: Option<usize>,
    /// Every key a chunk's vector may be under.
    holding: Space,
    /// Every key a text's refusal may be under.
    refusing: Space,
}

impl Stored {
    fn of(provider: &Provider, store: &Vectors) -> Result<Self, EmbedError> {
        let space = provider.space(store)?;
        let dims = space.as_ref().and_then(|space| {
            space
                .keys
                .first()?
                .rsplit('/')
                .nth(2)?
                .parse::<usize>()
                .ok()
        });
        let name = space.map(|space| space.name).unwrap_or_default();
        let keys = |dims: usize| -> Vec<String> {
            provider
                .space
                .iter()
                .map(|model| provider.key_of(model, dims))
                .collect()
        };
        Ok(Self {
            dims,
            holding: Space {
                name: name.clone(),
                keys: dims.map(&keys).unwrap_or_default(),
            },
            // A refusal before any vector was returned has no known dimension.
            refusing: Space {
                name,
                keys: keys(0)
                    .into_iter()
                    .chain(dims.map(&keys).unwrap_or_default())
                    .collect(),
            },
        })
    }
}

/// The chunks of `texts` that have no vector and are not refused, with
/// their text. A text is read only when its stored chunks do not already
/// cover what its length in bytes allows it to have.
pub(crate) fn pending(
    reader: &Reader<'_>,
    store: &Vectors,
    provider: &Provider,
    texts: &[ProseText],
    chunks: Chunks,
    found: &mut Found,
) -> Result<Vec<Pending>, EmbedError> {
    if texts.is_empty() {
        return Ok(Vec::new());
    }
    let stored = Stored::of(provider, store)?;
    let mut hashes: Vec<&[u8]> = texts.iter().map(|text| text.hash.as_slice()).collect();
    let refused = store.rejected(&stored.refusing, &hashes)?;
    hashes.retain(|hash| !refused.contains(*hash));
    let held = match stored.dims {
        Some(_) => store.stored_chunks(&stored.holding, &hashes)?,
        None => Default::default(),
    };
    let mut out = Vec::new();
    for text in texts.iter().filter(|text| !refused.contains(&text.hash)) {
        let has = |chunk: u32| {
            held.get(&text.hash)
                .is_some_and(|held| held.contains(&chunk))
        };
        // A chunk is at least CHUNK_CHARS bytes, so a text has at most this many.
        let most = (text.bytes as usize).div_ceil(CHUNK_CHARS).max(1) as u32;
        let wanted = |chunk: u32| match chunks {
            Chunks::First => chunk == 0,
            Chunks::Rest => chunk > 0,
            Chunks::All => true,
        };
        if (0..most).all(|chunk| !wanted(chunk) || has(chunk)) {
            found.already_embedded += 1;
            continue;
        }
        let parts = super::chunks(&reader.prose_text(text.id)?);
        let long = parts.len() > 1;
        let before = out.len();
        for (chunk, part) in parts.into_iter().enumerate() {
            let chunk = u32::try_from(chunk).map_err(|error| {
                EmbedError::Transport(format!("embedding chunk identity is out of range: {error}"))
            })?;
            if !wanted(chunk) || has(chunk) {
                continue;
            }
            let characters = part.chars().count() as u64;
            found.chunks += 1;
            found.characters += characters;
            out.push(Pending {
                hash: text.hash.clone(),
                chunk,
                text: part,
                long,
            });
        }
        if out.len() == before {
            found.already_embedded += 1;
        } else {
            found.texts += 1;
        }
    }
    Ok(out)
}

/// What sending bought.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Sent {
    pub vectors: u64,
    pub failed: u64,
    pub tokens: u64,
    pub requests: u64,
}

/// Buys vectors for pending chunks and stores each request's vectors with
/// its record as soon as it is answered.
pub(crate) struct Sender<'a> {
    provider: &'a Provider,
    spending: &'a Spending,
    clock: &'a polylogue_model::WallClock,
    /// A writable handle.
    store: &'a mut Vectors,
    /// Waits between requests; true when the wait was cut short by a stop.
    wait: &'a dyn Fn(Duration) -> bool,
    pub sent: Sent,
    /// The models that answered a request of this sender: their refusal of
    /// one text is about that text.
    answered: HashSet<usize>,
}

/// A word sent alone to learn whether a model refuses a text or everything.
const PROBE: &str = "probe";

impl<'a> Sender<'a> {
    pub(crate) fn new(
        provider: &'a Provider,
        spending: &'a Spending,
        clock: &'a polylogue_model::WallClock,
        store: &'a mut Vectors,
        wait: &'a dyn Fn(Duration) -> bool,
    ) -> Self {
        Self {
            provider,
            spending,
            clock,
            store,
            wait,
            sent: Sent::default(),
            answered: HashSet::new(),
        }
    }

    /// Sends every chunk along its route ([`Provider::routes`]): free
    /// tokens of either model before any paid one.
    pub(crate) fn send(&mut self, pending: Vec<Pending>) -> Result<(), EmbedError> {
        // A missing startup credential cannot be retried. Check only
        // when there is work, before reserving tokens or counting a send.
        if self.provider.calls && self.provider.kind == ProviderKind::Voyage && !pending.is_empty()
        {
            self.provider.voyage_key()?;
        }
        if self.provider.models.len() == 1 {
            return self.send_along(&self.provider.routes(false), &pending);
        }
        let (long, short): (Vec<Pending>, Vec<Pending>) =
            pending.into_iter().partition(|pending| pending.long);
        self.send_along(&self.provider.routes(false), &short)?;
        self.send_along(&self.provider.routes(true), &long)
    }

    fn send_along(
        &mut self,
        routes: &[(usize, Tokens)],
        mut rest: &[Pending],
    ) -> Result<(), EmbedError> {
        let mut route = 0;
        while !rest.is_empty() {
            let (model, tokens) = routes[route];
            let facts = &self.provider.models[model];
            let room = self
                .spending
                .room(self.store, self.provider, facts, tokens, self.clock)?;
            let mut taken = 0;
            let (mut estimate, mut bound) = (0u64, 0u64);
            for pending in rest {
                let bytes = pending.text.len() as u64;
                let next_bound =
                    bound + super::spending::bound(std::slice::from_ref(&pending.text));
                // About three bytes a token; the provider counts exactly.
                let next_estimate = estimate + bytes / 3 + 16;
                if taken >= facts.request_inputs
                    || next_bound > room
                    || (taken > 0
                        && next_estimate * BOUND_SHARE.1 > facts.request_tokens * BOUND_SHARE.0)
                {
                    break;
                }
                taken += 1;
                (estimate, bound) = (next_estimate, next_bound);
            }
            let last = route + 1 == routes.len();
            if taken == 0 && !last {
                route += 1;
                continue;
            }
            // On the last route the limits admit nothing more: the request
            // of one text says why.
            match self.request(model, tokens, &rest[..taken.max(1)]) {
                // Another request took the room meanwhile.
                Err(EmbedError::Paused(_)) if !last => route += 1,
                Err(error) => return Err(error),
                Ok(()) => rest = &rest[taken.max(1)..],
            }
        }
        Ok(())
    }

    /// One request, halved while the provider refuses it, down to the one
    /// input it refuses, which is recorded once the model is known to
    /// answer other requests.
    fn request(
        &mut self,
        model: usize,
        tokens: Tokens,
        pending: &[Pending],
    ) -> Result<(), EmbedError> {
        let facts = &self.provider.models[model];
        let inputs: Vec<String> = pending.iter().map(|pending| pending.text.clone()).collect();
        let started = Instant::now();
        let bought = self.spending.buy(
            self.store,
            self.provider,
            facts,
            tokens,
            &inputs,
            false,
            self.clock,
        );
        self.sent.requests += 1;
        match bought {
            Ok(bought) => {
                self.answered.insert(model);
                let counted = bought.call.as_ref().map_or(0, |call| call.tokens);
                self.sent.tokens += counted;
                match self.store(facts, pending, &bought.vectors, bought.call.as_ref()) {
                    Ok(()) => {
                        drop(bought);
                        self.pace(facts, counted, started);
                        Ok(())
                    }
                    // The answer was paid for and is not kept. Its cost is
                    // counted, and asking again would pay again.
                    Err(error) if bought.call.is_some() => {
                        bought.count(self.store, self.clock);
                        Err(EmbedError::Halted(format!(
                            "an answer of `{}` was paid for and could not be stored ({error}); its cost is counted",
                            facts.name
                        )))
                    }
                    Err(error) => Err(error),
                }
            }
            Err(EmbedError::Rejected(_)) if pending.len() > 1 => {
                let (first, second) = pending.split_at(pending.len() / 2);
                self.request(model, tokens, first)?;
                self.request(model, tokens, second)
            }
            Err(EmbedError::Rejected(why)) => {
                if !self.answered.contains(&model) {
                    self.probe(model, tokens, &why)?;
                }
                let dims = Stored::of(self.provider, self.store)?.dims.unwrap_or(0);
                self.store.fail(
                    &self.provider.key_of(&facts.name, dims),
                    &pending[0].hash,
                    &why,
                    self.clock,
                )?;
                self.sent.failed += 1;
                Ok(())
            }
            Err(error) => Err(error),
        }
    }

    /// Asks `model` for one plain word after it refused a text and has
    /// answered nothing yet. An answer shows the refusal was about the text;
    /// a second refusal shows it is about the request (a model name, a
    /// parameter, an endpoint that answers 400 to everything), and then no
    /// text is marked.
    fn probe(&mut self, model: usize, tokens: Tokens, why: &str) -> Result<(), EmbedError> {
        let facts = &self.provider.models[model];
        self.sent.requests += 1;
        match self.spending.buy(
            self.store,
            self.provider,
            facts,
            tokens,
            &[PROBE.to_owned()],
            false,
            self.clock,
        ) {
            Ok(bought) => {
                self.answered.insert(model);
                self.sent.tokens += bought.call.as_ref().map_or(0, |call| call.tokens);
                bought.count(self.store, self.clock);
                Ok(())
            }
            Err(EmbedError::Rejected(_)) => Err(EmbedError::Halted(format!(
                "`{}` refuses every request, a plain word included ({why}): the request is at fault, not a text, and no text was marked refused",
                facts.name
            ))),
            Err(error) => Err(error),
        }
    }

    fn store(
        &mut self,
        model: &Model,
        pending: &[Pending],
        vectors: &[Vec<f32>],
        call: Option<&polylogue_store::vectors::ProviderCall>,
    ) -> Result<(), EmbedError> {
        let dims = vectors.first().map_or(0, Vec::len);
        if Stored::of(self.provider, self.store)?
            .dims
            .is_some_and(|held| held != dims)
        {
            return Err(EmbedError::Transport(
                "provider vector dimensions differ from the selected embedding key".into(),
            ));
        }
        let stored: Vec<Vector> = pending
            .iter()
            .zip(vectors)
            .map(|(pending, values)| Vector {
                text_hash: pending.hash.clone(),
                chunk: pending.chunk,
                values: values.clone(),
            })
            .collect();
        self.store.put_bought(
            &self.provider.key_of(&model.name, dims),
            &stored,
            call,
            self.clock,
        )?;
        self.sent.vectors += stored.len() as u64;
        Ok(())
    }

    /// Keeps the tokens sent in a minute under the provider's bound.
    fn pace(&self, model: &Model, tokens: u64, started: Instant) {
        let Some(per_minute) = model.tokens_per_minute else {
            return;
        };
        let per_second = (per_minute * BOUND_SHARE.0 / BOUND_SHARE.1 / 60).max(1);
        let due = Duration::from_millis(tokens.saturating_mul(1_000) / per_second);
        if let Some(wait) = due.checked_sub(started.elapsed()) {
            (self.wait)(wait);
        }
    }
}

/// What an embedding preview or build answers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum Answer {
    Preview(Preview),
    Built(EmbedBuild),
}

/// What a build would embed, and what it would cost.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Preview {
    pub provider: String,
    pub model: String,
    pub texts: u64,
    pub chunks: u64,
    pub characters: u64,
    /// About four characters per token; the provider counts exactly.
    pub tokens_estimate: u64,
    /// What the estimate costs beyond the free allowances, whatever the
    /// monthly limit then lets through. `None`: a price is unknown (set
    /// `embed.price_per_mtok`).
    #[serde(deserialize_with = "optional_written_amount")]
    #[schemars(with = "Option<super::WrittenAmount>")]
    pub cost_estimate: Option<Amount>,
    pub already_embedded: u64,
    /// The free allowances and the month's spending; absent for a provider
    /// that costs nothing.
    pub spending: Option<Account>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EmbedBuild {
    pub key: Option<String>,
    pub texts: u64,
    pub vectors: u64,
    pub failed: u64,
    pub seconds: f64,
    pub texts_per_second: f64,
}

/// Every page of the selected prose, newest message first, stopping on a
/// read or provider failure.
fn each_page(
    reader: &Reader<'_>,
    sessions: Option<&[String]>,
    mut f: impl FnMut(Vec<ProseText>) -> Result<(), EmbedError>,
) -> Result<(), EmbedError> {
    let mut cursor = Some(ProseCursor::default());
    // A text several messages hold is looked at once.
    let mut seen = HashSet::new();
    while let Some(at) = cursor {
        let (mut texts, next) = reader.prose_after(&at, PAGE_MESSAGES, sessions)?;
        texts.retain(|text| seen.insert(text.id));
        f(texts)?;
        cursor = next;
    }
    Ok(())
}

pub fn preview(
    clock: &polylogue_model::WallClock,
    reader: &Reader<'_>,
    provider: &Provider,
    sessions: Option<&[String]>,
) -> Result<Preview, EmbedError> {
    let store = reader.vectors()?;
    let mut found = Found::default();
    each_page(reader, sessions, |texts| {
        pending(reader, &store, provider, &texts, Chunks::All, &mut found).map(drop)
    })?;
    let account = provider
        .is_paid()
        .then(|| Spending::default().account(&store, provider, clock))
        .transpose()?;
    // Free tokens of every model the texts may go to come first; what they
    // do not cover goes to the cheapest model at its price.
    let tokens_estimate = found.characters.div_ceil(4);
    let free: u64 = account.as_ref().map_or(0, |account| {
        account
            .models
            .iter()
            .map(|model| model.free_tokens_left)
            .sum()
    });
    let cheapest = &provider.models[provider.models.len() - 1];
    let cost_estimate = match tokens_estimate.saturating_sub(free) {
        0 => Some(Amount(0)),
        paid => cheapest
            .price_per_mtok
            .and_then(|price| purchase_estimate(paid, price))
            .map(Amount),
    };
    Ok(Preview {
        provider: provider.name().into(),
        model: provider.model.clone(),
        texts: found.texts,
        chunks: found.chunks,
        characters: found.characters,
        tokens_estimate,
        cost_estimate,
        already_embedded: found.already_embedded,
        spending: account,
    })
}

/// The price of `tokens` at `price`: tokens times pico-USD per token, rounded
/// once to nano-USD.
pub(crate) fn purchase_estimate(tokens: u64, price: polylogue_model::Rate) -> Option<i64> {
    let pico = i128::from(tokens).checked_mul(price.pico_usd_per_token())?;
    let nusd = polylogue_model::money::rounded_quotient(pico, 1_000)?;
    i64::try_from(nusd).ok()
}

/// Embeds the selected prose that has no vector, newest message first,
/// within what `spending` admits.
pub fn build(
    clock: &polylogue_model::WallClock,
    reader: &Reader<'_>,
    provider: &Provider,
    spending: &Spending,
    sessions: Option<&[String]>,
) -> Result<EmbedBuild, EmbedError> {
    let started = Instant::now();
    // The background fill waits its turn, so neither buys what the other
    // is buying.
    let _turn = spending.fill_turn()?;
    let mut store = reader.vectors_writer()?;
    let mut found = Found::default();
    let mut sent = Sent::default();
    each_page(reader, sessions, |texts| {
        let pending = pending(reader, &store, provider, &texts, Chunks::All, &mut found)?;
        let wait = |wait: Duration| {
            std::thread::sleep(wait);
            false
        };
        let mut sender = Sender::new(provider, spending, clock, &mut store, &wait);
        let result = sender.send(pending);
        sent.vectors += sender.sent.vectors;
        sent.failed += sender.sent.failed;
        sent.tokens += sender.sent.tokens;
        sent.requests += sender.sent.requests;
        result
    })?;
    let seconds = started.elapsed().as_secs_f64();
    Ok(EmbedBuild {
        key: Stored::of(provider, &store)?
            .dims
            .filter(|_| sent.vectors > 0)
            .map(|dims| provider.key_of(&provider.model, dims)),
        texts: found.texts,
        vectors: sent.vectors,
        failed: sent.failed,
        seconds,
        texts_per_second: if seconds > 0.0 {
            found.texts as f64 / seconds
        } else {
            0.0
        },
    })
}

/// Physical session IDs covered by every returned session row, through all
/// pages. Each logical row includes its known structural members; retained
/// rows keep their captured physical membership.
pub(crate) fn query_sessions(
    reader: &Reader<'_>,
    query: &str,
    context: &std::sync::Arc<polylogue_reading::operation::Context>,
) -> Result<Vec<String>, Failure> {
    let mut ids = Vec::new();
    let mut roots = Vec::new();
    let mut cursor: Option<String> = None;
    loop {
        let ask = crate::daemon::query::QueryRequest {
            cursor: cursor.as_deref(),
            page_size: Some(1_000),
            ..crate::daemon::query::QueryRequest::new(query, std::sync::Arc::clone(context))
        };
        let answer = crate::daemon::query::run(reader, ask)?;
        let crate::protocol::query::Answer::Rows(page) = &answer.value else {
            return Err(Failure::bad_request("embed takes session rows"));
        };
        if page.unit != "sessions" || page.shape != polylogue_query::Shape::Rows {
            return Err(Failure::bad_request("embed takes session rows"));
        }
        if answer.value.is_incomplete() {
            return Err(Failure::not_yet_available(
                "embedding selection requires complete query results",
            ));
        }
        let references = page
            .references
            .as_ref()
            .filter(|references| references.len() == page.rows.len())
            .ok_or_else(|| {
                Failure::bad_request("embedding selection requires session identities")
            })?;
        if answer.logical_sessions.len() != references.len() {
            return Err(Failure::new(
                polylogue_model::Code::Internal,
                "embedding selection lost session coordinates",
            ));
        }
        for (reference, logical) in references.iter().zip(&answer.logical_sessions) {
            let polylogue_model::Reference::Session(id) = reference else {
                return Err(Failure::bad_request("embed takes session rows"));
            };
            if *logical {
                roots.push(id.to_string());
            } else {
                ids.push(id.to_string());
            }
        }
        match &page.next {
            Some(next) => cursor = Some(next.clone()),
            None => {
                ids.extend(reader.logical_session_members(&roots)?);
                ids.sort_unstable();
                ids.dedup();
                return Ok(ids);
            }
        }
    }
}

/// Embedding cost preview and build ([`crate::embeddings`]).
pub fn handle(
    reader: &polylogue_store::Reader<'_>,
    query: Option<&str>,
    yes: bool,
    context: Context<'_>,
) -> Answered<Answer> {
    let provider = match Provider::from_settings(context.settings, context.credentials) {
        Ok(p) => p,
        Err(e) => return error(polylogue_model::Code::BadRequest, e),
    };
    let Some(provider) = provider else {
        return crate::daemon::Failure::refusal(polylogue_model::Reason::EmbeddingsOff {}).answer();
    };
    // A query limits the work to the sessions it finds.
    let sessions: Option<Vec<String>> = match query.filter(|q| !q.trim().is_empty()) {
        None => None,
        Some(q) => match query_sessions(reader, q, context.operation) {
            Ok(ids) => Some(ids),
            Err(failure) => return failure.answer(),
        },
    };
    if yes && !provider.calls {
        return crate::daemon::Failure::refusal(polylogue_model::Reason::EmbeddingCallsOff {})
            .answer();
    }
    // A paid run spends the operator's money: only he confirms it. The
    // refusal carries what he would confirm.
    if yes
        && provider.kind != ProviderKind::Local
        && context.operation.invocation().authorship.author != polylogue_model::Author::Operator
    {
        let mut failure =
            crate::daemon::Failure::refusal(polylogue_model::Reason::PaidEmbeddingNeedsOperator {
                provider: provider.name().into(),
            });
        if let (Ok(preview), Some(reason)) = (
            preview(context.clock, reader, &provider, sessions.as_deref()),
            failure.error.reason().cloned(),
        ) {
            let preview = serde_json::to_value(preview).expect("a preview serializes");
            failure.error = failure
                .error
                .with_reason(reason.with_field("preview", preview));
        }
        return failure.answer();
    }
    let result = if yes {
        build(
            context.clock,
            reader,
            &provider,
            context.spending,
            sessions.as_deref(),
        )
        .map(Answer::Built)
    } else {
        preview(context.clock, reader, &provider, sessions.as_deref()).map(Answer::Preview)
    };
    match result {
        Ok(answer) => Answered::ok(answer),
        Err(EmbedError::Paused(problem)) => {
            crate::daemon::Failure::refusal(polylogue_model::Reason::EmbeddingLimit { problem })
                .answer()
        }
        Err(e) => error(polylogue_model::Code::Embed, e),
    }
}
