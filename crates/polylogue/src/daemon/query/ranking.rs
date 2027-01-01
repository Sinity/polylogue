//! What ranks a `similar:` query: the configured embedding provider and the
//! vectors the daemon keeps warm.

use super::super::Failure;
use super::{NearFn, QueryRequest, execution_options};
use polylogue_store::Reader;

/// Uses the configured provider and warm vectors for every query client.
pub(crate) fn with_ranking<T>(
    reader: &Reader<'_>,
    warm: &super::super::daemon_cache::DaemonCache,
    config: &crate::config::Config,
    allows_model_calls: bool,
    run: impl FnOnce(Option<String>, &NearFn<'_>) -> T,
) -> T {
    // A settings error stays the reason a `similar:` query cannot rank.
    let provider = reader
        .settings_snapshot(config.requests.machine())
        .map_err(|error| error.to_string())
        .and_then(|settings| ranking_provider(&settings, config, allows_model_calls));
    let identity =
        crate::embeddings::ranking_key(reader, provider.as_ref().ok().and_then(Option::as_ref));
    let near = |text: &str, narrow| ranking_similarity(reader, warm, &provider, text, narrow);
    run(identity, &near)
}

pub(crate) fn ranking_provider(
    settings: &polylogue_model::settings::Snapshot,
    config: &crate::config::Config,
    allows_model_calls: bool,
) -> Result<Option<crate::embeddings::Provider>, String> {
    let mut provider =
        crate::embeddings::Provider::from_settings(settings, &config.embedding_credentials)?;
    if let Some(provider) = &mut provider {
        provider.calls &= allows_model_calls;
    }
    Ok(provider)
}

/// Classify unavailable semantic rankings without losing read control failures.
pub(crate) fn ranking_similarity(
    reader: &Reader<'_>,
    warm: &super::super::daemon_cache::DaemonCache,
    provider: &Result<Option<crate::embeddings::Provider>, String>,
    text: &str,
    narrow: bool,
) -> polylogue_store::Result<std::sync::Arc<polylogue_store::vectors::Similarity>> {
    use polylogue_model::Reason;
    reader.check()?;
    let provider = match provider {
        Ok(Some(provider)) => provider,
        Ok(None) => return Err(Reason::EmbeddingsOff {}.into()),
        Err(problem) => {
            return Err(Reason::EmbeddingConfiguration {
                problem: problem.clone(),
            }
            .into());
        }
    };
    warm.similarity(reader, provider, text, narrow)
}

/// Asks the provider for the query vector the validated `query` ranks by,
/// before the request holds a reader for its run, so the provider wait
/// holds neither a reader slot nor the request's reader; the ranking then
/// finds the vector kept. The query is prepared and validated first, as its
/// run prepares it, so a query that is refused, or that ranks by nothing,
/// asks for nothing. Failures are left to the run, which reports them.
pub(crate) fn prefetch_ranking(call: &super::super::handler::Call<'_>, query: &str) {
    if !call.invocation.allows_model_calls() {
        return;
    }
    let daemon = call.daemon;
    let wanted = (|| {
        let reader = call.reader().ok()?;
        let context = call.context().ok()?;
        let settings = reader
            .settings_snapshot(daemon.config.requests.machine())
            .ok()?;
        let provider = crate::embeddings::Provider::from_settings(
            &settings,
            &daemon.config.embedding_credentials,
        )
        .ok()
        .flatten()?;
        let ranking_identity = Some(crate::embeddings::ranking_key(&reader, Some(&provider))?);
        let ask = QueryRequest {
            embeddings: true,
            ranking_identity,
            ..QueryRequest::new(query, context)
        };
        let text = ranking_text(&reader, &ask).ok().flatten()?;
        Some((provider, text))
    })();
    if let Some((provider, text)) = wanted {
        daemon.warm.query_vector(&provider, &text).ok();
    }
}

/// The text a query's semantic ranking asks a vector for, once the query
/// is prepared and validated as its run prepares it.
fn ranking_text(reader: &Reader<'_>, ask: &QueryRequest<'_>) -> Result<Option<String>, Failure> {
    let opts = execution_options(reader, ask, 0)?;
    let plan = reader.prepare_query_plan(ask.text, &opts)?;
    if !plan.may_rank_by_similarity() {
        return Ok(None);
    }
    let prepared = reader.prepare_plan_selection(plan, &opts)?;
    Ok(prepared
        .program()
        .near
        .as_ref()
        .filter(|near| polylogue_query::selection::stored_seed(&near.text).is_none())
        .map(|near| near.text.clone()))
}
