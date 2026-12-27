//! Typed payloads of named measures, including the page envelopes.
use polylogue_model::money::Amount;
use polylogue_store::measure::{facets, judging, time};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

#[derive(Serialize, JsonSchema)]
pub struct Ranking {
    pub dimensions: Vec<judging::Ranking>,
}

#[derive(Serialize, JsonSchema)]
pub struct Time {
    pub window: Option<time::Window>,
    pub commands: Vec<time::CommandTime>,
    pub sessions: Vec<time::SessionTime>,
    pub pending: u64,
    pub together: Vec<time::Together>,
}

#[derive(Serialize, JsonSchema)]
pub struct Facets {
    pub summary: facets::Summary,
    pub values: Vec<Facet>,
}

#[derive(Serialize, Deserialize, JsonSchema)]
pub struct Facet {
    pub family: String,
    pub value: Option<String>,
    pub selected_count: u64,
    pub global_count: u64,
    pub idf: Option<f64>,
    pub lift: Option<f64>,
}

#[derive(Serialize, JsonSchema)]
pub struct Responses {
    pub responses: Vec<Response>,
}

#[derive(Serialize, Deserialize, JsonSchema)]
pub struct Response {
    pub id: String,
    pub session: String,
    pub at: Option<i64>,
    pub model: Option<String>,
    pub input_tokens: Option<i64>,
    pub cache_read_tokens: Option<i64>,
    pub cache_write_tokens: Option<i64>,
    pub output_tokens: Option<i64>,
    pub reasoning_tokens: Option<i64>,
    #[serde(rename(deserialize = "cost_nusd"), deserialize_with = "amount")]
    pub cost: Option<Amount>,
    #[serde(
        rename(deserialize = "provider_cost_nusd"),
        deserialize_with = "amount"
    )]
    pub provider_cost: Option<Amount>,
}

fn amount<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Option<Amount>, D::Error> {
    Ok(Option::<i64>::deserialize(d)?.map(Amount))
}
