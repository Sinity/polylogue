//! Embeddings: Voyage, or a local model through an OpenAI-compatible
//! endpoint. Vectors are keyed by embedding key and the BLAKE3 hash of the
//! stored text bytes (the vector itself is computed from the NFC text) in
//! `vectors.db`, so a re-parse that yields the same text keeps them, and
//! they are never destroyed by a reindex.
//!
//! What is embedded is prose: text a person or a model wrote in a session.
//! With model calls on, the daemon embeds prose that has no vector, newest
//! first ([`crate::daemon::embedding`]), within what [`spending`] admits: each model's one-time
//! free allowance first, then a monthly limit in dollars. Every request to a
//! paid provider is admitted before it is sent and recorded with what it
//! bought.
//!
//! Settings (`polylogue set KEY VALUE`):
//! - `embed.provider`: `local` or `voyage`; unset means embeddings are off;
//! - `embed.calls`: `on` lets Polylogue send text to the provider (the
//!   background fill, `embed --yes`, embedding new `similar:` texts);
//!   default `off`, when stored vectors still rank and nothing is sent;
//! - `embed.endpoint`: default `http://127.0.0.1:11434/v1` (local) or
//!   `https://api.voyageai.com/v1`; for Voyage it must stay on Voyage's
//!   origin, because the Voyage key is sent nowhere else; for the local
//!   provider it must be a loopback address, so text never leaves the machine;
//! - `embed.model`: the model whose free tokens texts of one chunk and
//!   queries use first; default `qwen3-embedding:0.6b` (local) or
//!   `voyage-4-large`;
//! - `embed.monthly_limit_usd`: what a UTC calendar month may cost beyond
//!   the free allowances; default 2, and 0 sends free tokens only;
//! - `embed.free_tokens.MODEL`: the one-time free tokens the account had
//!   for a model when the archive's count of what it sent began; without
//!   it the provider's published amount is assumed for `voyage-4-large`
//!   and `voyage-4-lite`, and none for any other model;
//! - `embed.price_per_mtok`: dollars per million tokens of `embed.model`,
//!   for a model whose price is not listed here; a paid model without a
//!   price is sent nothing beyond its free allowance.
//!
//! Startup supplies the Voyage credential captured from `VOYAGE_API_KEY`.

use polylogue_model::JsonExt as _;
use polylogue_model::money::Amount;
use polylogue_store::Reader;
use schemars::JsonSchema;
use serde::{Deserialize, Deserializer};
use serde_json::{Value, json};
use unicode_normalization::UnicodeNormalization;

pub(crate) mod fill;
pub(crate) mod spending;

pub use fill::{Answer, handle};
#[cfg(test)]
use fill::{build, preview};
pub use spending::Spending;

use polylogue_store::vectors::CHUNK_CHARS;

/// Secrets captured once at the startup boundary; diagnostics never print them.
#[derive(Clone, PartialEq, Eq)]
pub struct Credentials {
    voyage: Option<String>,
    /// The only origin the Voyage key is sent to.
    voyage_origin: String,
}
impl Credentials {
    pub fn new(voyage: Option<String>) -> Self {
        Self {
            voyage,
            voyage_origin: VOYAGE_ORIGIN.into(),
        }
    }

    /// A synthetic key that goes to a synthetic provider at `origin`.
    #[cfg(test)]
    pub(crate) fn for_synthetic_voyage(origin: &str) -> Self {
        Self {
            voyage: Some("synthetic-voyage-key".into()),
            voyage_origin: origin.into(),
        }
    }
}
impl std::fmt::Debug for Credentials {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Credentials")
            .field("voyage", &self.voyage.as_ref().map(|_| "[redacted]"))
            .finish()
    }
}
pub struct Context<'a> {
    pub clock: &'a polylogue_model::WallClock,
    pub settings: &'a polylogue_model::settings::Snapshot,
    pub credentials: &'a Credentials,
    pub operation: &'a std::sync::Arc<polylogue_reading::operation::Context>,
    pub spending: &'a Spending,
}

/// The only origin the Voyage key is ever sent to.
const VOYAGE_ORIGIN: &str = "https://api.voyageai.com";

/// Whether `endpoint` is on Voyage's own origin (scheme, host and port).
#[cfg(test)]
fn is_voyage_origin(endpoint: &str) -> bool {
    same_origin(endpoint, VOYAGE_ORIGIN)
}

fn same_origin(endpoint: &str, origin: &str) -> bool {
    match (reqwest::Url::parse(endpoint), reqwest::Url::parse(origin)) {
        (Ok(endpoint), Ok(origin)) => endpoint.origin() == origin.origin(),
        _ => false,
    }
}

/// Whether `endpoint` names this machine (a loopback address or `localhost`).
fn is_loopback(endpoint: &str) -> bool {
    let Ok(url) = reqwest::Url::parse(endpoint) else {
        return false;
    };
    let Some(host) = url.host_str() else {
        return false;
    };
    let host = host.trim_start_matches('[').trim_end_matches(']');
    match host.parse::<std::net::IpAddr>() {
        Ok(std::net::IpAddr::V6(ip)) => {
            ip.is_loopback() || ip.to_ipv4_mapped().is_some_and(|v4| v4.is_loopback())
        }
        Ok(ip) => ip.is_loopback(),
        Err(_) => host.eq_ignore_ascii_case("localhost"),
    }
}

/// The HTTP client settings each provider needs. The local provider never
/// goes through a proxy: its text must not leave the machine, and a proxy set
/// in the environment would otherwise carry loopback requests too.
fn client_for(kind: &ProviderKind, builder: reqwest::ClientBuilder) -> reqwest::ClientBuilder {
    match kind {
        ProviderKind::Local => builder.no_proxy(),
        ProviderKind::Voyage => builder,
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProviderKind {
    Voyage,
    Local,
}

/// What the provider publishes about a model: its price, its one-time free
/// tokens, and the bounds of one request.
struct Listed {
    name: &'static str,
    usd_per_mtok: &'static str,
    free_tokens: u64,
    request_tokens: u64,
    tokens_per_minute: u64,
}

/// Voyage's 4 series, which Voyage documents as one space: a vector from
/// any of them ranks against a vector from any other. Dearest first.
const VOYAGE_4_SERIES: [Listed; 3] = [
    Listed {
        name: "voyage-4-large",
        usd_per_mtok: "0.12",
        free_tokens: 200_000_000,
        request_tokens: 120_000,
        tokens_per_minute: 3_000_000,
    },
    // Its free tokens are not assumed: an account that embedded with the
    // series' first model has spent an unknown share of them, and nothing
    // tells the daemon how many are left.
    Listed {
        name: "voyage-4",
        usd_per_mtok: "0.06",
        free_tokens: 0,
        request_tokens: 320_000,
        tokens_per_minute: 8_000_000,
    },
    Listed {
        name: "voyage-4-lite",
        usd_per_mtok: "0.02",
        free_tokens: 200_000_000,
        request_tokens: 1_000_000,
        tokens_per_minute: 16_000_000,
    },
];

/// One model text may be sent to.
#[derive(Debug, Clone, PartialEq)]
pub struct Model {
    pub name: String,
    /// `None`: unknown, so nothing is sent beyond the free allowance.
    pub price_per_mtok: Option<polylogue_model::Rate>,
    /// The one-time free tokens the account is taken to have for this
    /// model: what `embed.free_tokens.MODEL` states, else the built-in
    /// assumption.
    pub free_tokens: u64,
    /// Whether the setting states them.
    pub free_tokens_stated: bool,
    /// The provider's bounds on one request, and on a minute.
    request_tokens: u64,
    request_inputs: usize,
    tokens_per_minute: Option<u64>,
}

fn listed_price(listed: &Listed) -> polylogue_model::Rate {
    listed
        .usd_per_mtok
        .parse::<serde_json::Number>()
        .ok()
        .and_then(|number| polylogue_model::Rate::try_from(number).ok())
        .expect("a listed price is a decimal")
}

#[derive(Debug, Clone, PartialEq)]
pub struct Provider {
    pub kind: ProviderKind,
    pub endpoint: String,
    /// The model texts of one chunk and queries go to first (`embed.model`).
    pub model: String,
    /// The models text is sent to: `model`, then the cheapest model of its
    /// space when that is another one ([`Self::routes`]).
    pub models: Vec<Model>,
    /// Every model whose vectors rank together with `model`'s.
    space: Vec<String>,
    /// What a UTC calendar month may cost beyond the free allowances.
    pub monthly_limit: Amount,
    /// Model calls are on: text may be sent to the provider. Off, only
    /// stored vectors rank.
    pub calls: bool,
    credentials: Credentials,
}

/// Why a text without a stored vector cannot be embedded.
pub const CALLS_OFF: &str = "semantic search for new text is off (model calls are off)";

/// The longest one request may take.
const REQUEST_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(600);

/// What begins the problem of a query text the limits admit no request for.
pub(crate) const PAUSED: &str = "paused: ";

/// What a request answered.
pub(crate) struct Embedded {
    pub vectors: Vec<Vec<f32>>,
    /// The tokens the provider counted, when it said.
    pub tokens: Option<u64>,
}

/// A request that failed, and whether the provider may have counted it: it
/// was sent and no answer says it was refused.
pub(crate) struct Unanswered {
    pub error: EmbedError,
    pub maybe_counted: bool,
}

impl From<EmbedError> for Unanswered {
    fn from(error: EmbedError) -> Self {
        Self {
            error,
            maybe_counted: false,
        }
    }
}

impl Provider {
    /// From settings; `None` while embeddings are off.
    pub fn from_settings(
        settings: &polylogue_model::settings::Snapshot,
        credentials: &Credentials,
    ) -> Result<Option<Self>, String> {
        use polylogue_model::settings::{EmbeddingProvider, Value};
        let get = |key: &str| settings.get(key).map_err(|error| error.to_string());
        let kind = match get("embed.provider")? {
            Some(Value::EmbeddingProvider(EmbeddingProvider::Off)) => return Ok(None),
            Some(Value::EmbeddingProvider(EmbeddingProvider::Local)) => ProviderKind::Local,
            Some(Value::EmbeddingProvider(EmbeddingProvider::Voyage)) => ProviderKind::Voyage,
            _ => return Err("the typed settings snapshot lacks embed.provider".into()),
        };
        let (endpoint, model) = match kind {
            ProviderKind::Local => (
                "http://127.0.0.1:11434/v1".to_owned(),
                "qwen3-embedding:0.6b",
            ),
            ProviderKind::Voyage => (
                format!("{}/v1", credentials.voyage_origin),
                VOYAGE_4_SERIES[0].name,
            ),
        };
        let endpoint = match get("embed.endpoint")? {
            Some(Value::Endpoint(value)) => value.clone(),
            None => endpoint.as_str().into(),
            _ => return Err("invalid typed embed.endpoint".into()),
        };
        if kind == ProviderKind::Local && !is_loopback(&endpoint) {
            return Err(format!(
                "embed.endpoint {endpoint} is not on this machine; the local provider \
                 only sends text to a loopback address"
            ));
        }
        if kind == ProviderKind::Voyage && !same_origin(&endpoint, &credentials.voyage_origin) {
            return Err(format!(
                "embed.endpoint {endpoint} is not Voyage's origin ({}); \
                 the Voyage key is only sent to Voyage",
                credentials.voyage_origin
            ));
        }
        let model = match get("embed.model")? {
            Some(Value::Text(value)) => value.clone(),
            None => model.into(),
            _ => return Err("invalid typed embed.model".into()),
        };
        let price = match get("embed.price_per_mtok")? {
            Some(Value::NonnegativeNumber(value)) => Some(*value),
            None => None,
            _ => return Err("invalid typed embed.price_per_mtok".into()),
        };
        let monthly_limit = match get("embed.monthly_limit_usd")? {
            // Six decimals of a dollar, held in millionths.
            Some(Value::NonnegativeNumber(value)) => {
                i64::try_from(value.pico_usd_per_token().saturating_mul(1_000))
                    .map(Amount)
                    .map_err(|error| format!("embed.monthly_limit_usd is out of range: {error}"))?
            }
            _ => return Err("the typed settings snapshot lacks embed.monthly_limit_usd".into()),
        };
        let calls = match get("embed.calls")? {
            Some(Value::Boolean(value)) => *value,
            None => false,
            _ => return Err("invalid typed embed.calls".into()),
        };
        // The free tokens taken for a model, and whether a setting states them.
        let free_tokens = |name: &str, assumed: u64| -> Result<(u64, bool), String> {
            match get(&format!("embed.free_tokens.{name}"))? {
                Some(Value::Tokens(value)) => Ok((*value, true)),
                None => Ok((assumed, false)),
                _ => Err(format!("invalid typed embed.free_tokens.{name}")),
            }
        };
        let series: &[Listed] = if kind == ProviderKind::Voyage
            && VOYAGE_4_SERIES.iter().any(|listed| listed.name == model)
        {
            &VOYAGE_4_SERIES
        } else {
            &[]
        };
        let mut models = Vec::new();
        // The configured model, then the cheapest of its space.
        for listed in series
            .iter()
            .filter(|listed| listed.name == model)
            .chain(series.last().filter(|listed| listed.name != model))
        {
            let (free_tokens, free_tokens_stated) = free_tokens(listed.name, listed.free_tokens)?;
            models.push(Model {
                name: listed.name.into(),
                price_per_mtok: Some(
                    price
                        .filter(|_| listed.name == model)
                        .unwrap_or_else(|| listed_price(listed)),
                ),
                free_tokens,
                free_tokens_stated,
                request_tokens: listed.request_tokens,
                request_inputs: 512,
                tokens_per_minute: Some(listed.tokens_per_minute),
            });
        }
        if models.is_empty() {
            let (free_tokens, free_tokens_stated) = free_tokens(&model, 0)?;
            models.push(Model {
                price_per_mtok: match kind {
                    ProviderKind::Local => Some(price.unwrap_or(polylogue_model::Rate::ZERO)),
                    ProviderKind::Voyage => price,
                },
                free_tokens,
                free_tokens_stated,
                request_tokens: 120_000,
                request_inputs: match kind {
                    ProviderKind::Local => 32,
                    ProviderKind::Voyage => 512,
                },
                tokens_per_minute: None,
                name: model.clone(),
            });
        }
        let space = match series {
            [] => vec![model.clone()],
            series => series.iter().map(|listed| listed.name.to_owned()).collect(),
        };
        Ok(Some(Self {
            endpoint,
            model,
            models,
            space,
            kind,
            monthly_limit,
            calls,
            credentials: credentials.clone(),
        }))
    }

    /// A local provider with model calls on.
    #[cfg(test)]
    pub(crate) fn local(endpoint: String, model: &str) -> Self {
        Self {
            kind: ProviderKind::Local,
            endpoint,
            model: model.into(),
            models: vec![Model {
                name: model.into(),
                price_per_mtok: Some(polylogue_model::Rate::ZERO),
                free_tokens: 0,
                free_tokens_stated: false,
                request_tokens: 120_000,
                request_inputs: 32,
                tokens_per_minute: None,
            }],
            space: vec![model.into()],
            monthly_limit: Amount(0),
            calls: true,
            credentials: Credentials::new(None),
        }
    }

    pub(crate) fn name(&self) -> &'static str {
        match self.kind {
            ProviderKind::Voyage => "voyage",
            ProviderKind::Local => "local",
        }
    }

    /// The models a text may be sent to and which of their tokens it may
    /// use, in the order they are tried: the free tokens of its own model
    /// (`embed.model` for a text of one chunk and for a query, the cheapest
    /// model for a longer text), then the other model's free tokens, and
    /// only then the cheapest model within the monthly limit.
    pub(crate) fn routes(&self, long: bool) -> Vec<(usize, spending::Tokens)> {
        use spending::Tokens;
        let cheapest = self.models.len() - 1;
        let (own, other) = if long { (cheapest, 0) } else { (0, cheapest) };
        let mut routes = vec![(own, Tokens::Free)];
        if other != own {
            routes.push((other, Tokens::Free));
        }
        routes.push((cheapest, Tokens::Paid));
        routes
    }

    /// Whether requests are counted against an allowance and a limit: the
    /// local provider's cost nothing.
    pub(crate) fn is_paid(&self) -> bool {
        self.kind != ProviderKind::Local
    }

    /// The beginning of the embedding keys of one model, before the
    /// dimension count the first answer tells.
    fn beginning(&self, model: &str) -> String {
        format!("{}/{model}/", self.name())
    }

    /// The beginnings of the embedding keys that rank together: the
    /// configured model's first.
    pub fn key_beginnings(&self) -> Vec<String> {
        std::iter::once(self.model.as_str())
            .chain(
                self.space
                    .iter()
                    .map(String::as_str)
                    .filter(|model| *model != self.model),
            )
            .map(|model| self.beginning(model))
            .collect()
    }

    /// The space `similar:` ranks by: the stored document keys of the
    /// models that share `model`'s space, if any hold vectors.
    pub fn space(
        &self,
        vectors: &polylogue_store::vectors::Vectors,
    ) -> polylogue_store::Result<Option<polylogue_store::vectors::Space>> {
        let name = match self.space.as_slice() {
            [_] => format!("{}{{dims}}/document/unit", self.beginning(&self.model)),
            _ => format!("{}/voyage-4*/{{dims}}/document/unit", self.name()),
        };
        vectors.space(&name, &self.key_beginnings())
    }

    fn key_of(&self, model: &str, dims: usize) -> String {
        format!("{}{dims}/document/unit", self.beginning(model))
    }

    /// The models of the space and the chunk length: what a text's stored
    /// chunks are looked up under, before the dimensions are known.
    pub(crate) fn looked_up_under(&self) -> String {
        let keys: Vec<String> = self
            .space
            .iter()
            .map(|model| self.key_of(model, 0))
            .collect();
        format!("{} chunks:{CHUNK_CHARS}", keys.join(" "))
    }

    #[cfg(test)]
    pub(crate) fn key(&self, dims: usize) -> String {
        self.key_of(&self.model, dims)
    }

    /// The embedding key of a query vector of `model` with `dims` values.
    pub fn query_key(&self, model: &str, dims: usize) -> String {
        format!("{}{dims}/query/unit", self.beginning(model))
    }

    /// Embeds `inputs` with the configured model, returning one unit vector
    /// each. Nothing is sent while model calls are off.
    #[cfg(test)]
    pub(crate) fn embed(
        &self,
        inputs: &[String],
        query: bool,
    ) -> Result<Vec<Vec<f32>>, EmbedError> {
        self.ask(&self.models[0], inputs, query)
            .map(|embedded| embedded.vectors)
            .map_err(|unanswered| unanswered.error)
    }

    /// Sends `inputs` to `model`. Nothing is sent while model calls are off.
    /// A caller that spends goes through [`Spending::buy`].
    pub(crate) fn ask(
        &self,
        model: &Model,
        inputs: &[String],
        query: bool,
    ) -> Result<Embedded, Unanswered> {
        if !self.calls {
            return Err(EmbedError::CallsOff.into());
        }
        let limit = polylogue_store::read::limit::ReadLimit::current();
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(|error| EmbedError::Transport(error.to_string()))?;
        let result = runtime.block_on(async {
            let Some(limit) = limit else {
                return self.request(model, inputs, query).await;
            };
            let request = self.request(model, inputs, query);
            tokio::pin!(request);
            let mut tick = tokio::time::interval(std::time::Duration::from_millis(5));
            loop {
                tokio::select! {
                    result = &mut request => {
                        // A deadline can win just as the response arrives.
                        // Discarding an answer does not undo the purchase.
                        limit.check().map_err(|error| Unanswered {
                            error: error.into(),
                            maybe_counted: result.as_ref().err().is_none_or(|failure| failure.maybe_counted),
                        })?;
                        return result;
                    }
                    // A request given up while in flight may still be counted.
                    _ = tick.tick() => {
                        limit.check().map_err(|error| Unanswered {
                            error: error.into(),
                            maybe_counted: true,
                        })?;
                    }
                }
            }
        });
        // Name resolution can use an OS worker; it must not keep this reader
        // waiting after its request future has been cancelled.
        runtime.shutdown_background();
        result
    }

    // A later turn cannot change the credential captured at startup.
    fn voyage_key(&self) -> Result<&str, EmbedError> {
        self.credentials
            .voyage
            .as_deref()
            .filter(|key| !key.is_empty())
            .ok_or_else(|| {
                EmbedError::Halted("the startup Voyage credential is unavailable".into())
            })
    }

    async fn request(
        &self,
        model: &Model,
        inputs: &[String],
        query: bool,
    ) -> Result<Embedded, Unanswered> {
        let mut body = json!({ "model": model.name, "input": inputs });
        if self.kind == ProviderKind::Voyage {
            body["input_type"] = json!(if query { "query" } else { "document" });
        }
        let url = format!("{}/embeddings", self.endpoint.trim_end_matches('/'));
        let failed = |error: reqwest::Error| EmbedError::Transport(error.to_string());
        // A request's own bound, whatever deadline its caller has: the
        // largest batch a provider takes is answered well inside it.
        let client = client_for(&self.kind, reqwest::Client::builder())
            .timeout(REQUEST_TIMEOUT)
            .build()
            .map_err(failed)?;
        let mut request = client.post(&url).json(&body);
        if self.kind == ProviderKind::Voyage {
            // The key goes to Voyage and nowhere else, whatever endpoint the
            // provider was built with.
            if !same_origin(&self.endpoint, &self.credentials.voyage_origin) {
                return Err(EmbedError::Config(format!(
                    "refusing to send the Voyage key to {}; it only goes to {}",
                    self.endpoint, self.credentials.voyage_origin
                ))
                .into());
            }
            let key = self.voyage_key()?;
            request = request.bearer_auth(key);
        }
        if self.kind == ProviderKind::Local && !is_loopback(&self.endpoint) {
            return Err(EmbedError::Config(format!(
                "refusing to send text to {}; the local provider only uses loopback addresses",
                self.endpoint
            ))
            .into());
        }
        // A request that never connected was not counted; one that failed
        // later may have been.
        let response = request.send().await.map_err(|error| Unanswered {
            maybe_counted: !error.is_connect(),
            error: failed(error),
        })?;
        let code = response.status().as_u16();
        // Missing credentials or access refuse the whole request, whatever
        // the input; they are never a rejection of the texts sent.
        if matches!(code, 401 | 403 | 407) {
            return Err(EmbedError::Config(format!(
                "HTTP {code}: the provider refused the credentials or access"
            ))
            .into());
        }
        if code == 429 {
            return Err(EmbedError::Busy.into());
        }
        // Only these answers can be about the texts sent: their content or
        // their size. Whether one is, a second request tells
        // ([`fill::Sender`]).
        if matches!(code, 400 | 413 | 422) {
            return Err(EmbedError::Rejected(format!("HTTP {code}")).into());
        }
        // The request cannot be served here at all: a wrong path, a model
        // or an account the provider does not serve.
        if matches!(code, 402 | 404 | 405 | 410) {
            return Err(EmbedError::Config(format!(
                "HTTP {code}: the provider does not serve this request at {url}"
            ))
            .into());
        }
        if response.status().is_client_error() || response.status().is_server_error() {
            return Err(EmbedError::Transport(format!("HTTP {code}")).into());
        }
        // The provider answered with success: whatever follows, it counted.
        let counted = |error: EmbedError| Unanswered {
            error,
            maybe_counted: true,
        };
        let v: Value = response
            .json()
            .await
            .map_err(|error| counted(failed(error)))?;
        Ok(Embedded {
            vectors: batch_vectors(&v, inputs.len()).map_err(counted)?,
            tokens: v.get("usage").and_then(|usage| usage.u64("total_tokens")),
        })
    }
}

#[derive(Debug, thiserror::Error)]
pub enum EmbedError {
    #[error("{0}")]
    Config(String),
    /// The provider refused what was sent (HTTP 400, 413 or 422): one of
    /// the inputs, or the request itself.
    #[error("rejected: {0}")]
    Rejected(String),
    #[error("{0}")]
    Transport(String),
    /// The provider asked for fewer requests (HTTP 429).
    #[error("the provider is limiting requests (HTTP 429)")]
    Busy,
    #[error(transparent)]
    Store(#[from] polylogue_store::StoreError),
    #[error("{CALLS_OFF}")]
    CallsOff,
    /// The free allowance and the month's limit cover no further request.
    #[error("{0}")]
    Paused(String),
    /// Going on would repeat a cost or mark texts for a fault that is not
    /// theirs: the fill stops until someone looks.
    #[error("{0}")]
    Halted(String),
}

/// Validate the complete indexed response before any vector reaches storage.
fn batch_vectors(response: &Value, inputs: usize) -> Result<Vec<Vec<f32>>, EmbedError> {
    let invalid = |why: &str| EmbedError::Transport(format!("invalid embedding response: {why}"));
    let data = response
        .array("data")
        .ok_or_else(|| invalid("missing data array"))?;
    if data.len() != inputs {
        return Err(invalid("vector count differs from input count"));
    }
    let mut out = vec![None; inputs];
    let mut dimensions = None;
    for item in data {
        let index = item
            .u64("index")
            .ok_or_else(|| invalid("missing or invalid input index"))?;
        let slot = usize::try_from(index)
            .ok()
            .and_then(|index| out.get_mut(index))
            .ok_or_else(|| invalid("input index is out of range"))?;
        if slot.is_some() {
            return Err(invalid("duplicate input index"));
        }
        let values = item
            .array("embedding")
            .ok_or_else(|| invalid("missing embedding array"))?;
        if dimensions.is_some_and(|dimensions| dimensions != values.len()) {
            return Err(invalid("inconsistent vector dimensions"));
        }
        let mut vector = Vec::with_capacity(values.len());
        for value in values {
            let component = value
                .as_f64()
                .filter(|value| value.is_finite())
                .ok_or_else(|| invalid("a component is not a finite number"))?
                as f32;
            if !component.is_finite() {
                return Err(invalid("a component is outside finite f32 range"));
            }
            vector.push(component);
        }
        let vector = unit(vector)?;
        dimensions = Some(vector.len());
        *slot = Some(vector);
    }
    out.into_iter()
        .map(|vector| vector.ok_or_else(|| invalid("missing input index")))
        .collect()
}

fn unit(mut values: Vec<f32>) -> Result<Vec<f32>, EmbedError> {
    // Squaring finite f32 values in f64 preserves tiny and large vectors.
    let norm = values
        .iter()
        .map(|value| {
            let value = f64::from(*value);
            value * value
        })
        .sum::<f64>()
        .sqrt();
    if values.is_empty() || !norm.is_finite() || norm == 0.0 {
        return Err(EmbedError::Transport(
            "invalid embedding response: vector has no finite nonzero norm".into(),
        ));
    }
    for value in &mut values {
        *value = (f64::from(*value) / norm) as f32;
    }
    Ok(values)
}

/// The text a vector is computed from: NFC, cut into chunks.
fn chunks(text: &str) -> Vec<String> {
    let nfc: String = text.nfc().collect();
    let chars: Vec<char> = nfc.chars().collect();
    if chars.len() <= CHUNK_CHARS {
        return vec![nfc];
    }
    chars
        .chunks(CHUNK_CHARS)
        .map(|c| c.iter().collect())
        .collect()
}

/// A money amount as `money::Amount` writes it; read back to its nano-USD.
#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct WrittenAmount {
    nusd: i64,
    #[serde(rename = "usd")]
    _usd: serde_json::Number,
}

pub(crate) fn written_amount<'de, D: Deserializer<'de>>(d: D) -> Result<Amount, D::Error> {
    Ok(Amount(WrittenAmount::deserialize(d)?.nusd))
}

pub(crate) fn optional_written_amount<'de, D: Deserializer<'de>>(
    d: D,
) -> Result<Option<Amount>, D::Error> {
    Ok(Option::<WrittenAmount>::deserialize(d)?.map(|amount| Amount(amount.nusd)))
}

/// A `similar:` text as it is embedded and stored: NFC.
pub fn query_text(text: &str) -> String {
    text.nfc().collect()
}

/// The space `similar:` ranks by: the provider's models with vectors, if
/// any. `similar:` is unavailable without one.
pub fn ranking_key(reader: &Reader<'_>, provider: Option<&Provider>) -> Option<String> {
    let provider = provider?;
    reader
        .vectors()
        .and_then(|vectors| provider.space(&vectors))
        .ok()
        .flatten()
        .map(|space| space.name)
}

#[cfg(test)]
mod tests;
