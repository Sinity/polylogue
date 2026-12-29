//! Fixed-size commitments to replayable execution inputs.
use crate::StoreError;
use query_language::{cursor::CursorContext, time::ResolvedTime};

/// Listings and readings must resume under the same row order and identity rules.
pub const COMPILER_VERSION: &str = "shared-query-v7";

/// The supplying positions are common to query listings and reading.
pub fn context(
    query: query_language::identity::QueryId,
    position: &polylogue_model::ReadPosition,
    index_file: (u64, u64),
    program: &super::Program,
    random_seed: u64,
    versions: std::collections::BTreeMap<String, String>,
) -> crate::Result<CursorContext> {
    let mut context = CursorContext {
        query,
        clock: program.clock.clone(),
        random_seed,
        resolved_times: program.resolved_times.clone(),
        read_positions: std::collections::BTreeMap::from([
            ("index_instance".into(), position.index_instance.clone()),
            (
                "index_file".into(),
                format!("{}:{}", index_file.0, index_file.1),
            ),
            ("index".into(), position.index.to_string()),
            ("inputs".into(), position.inputs.to_string()),
            ("authored".into(), position.authored.to_string()),
            ("queries".into(), position.queries.to_string()),
        ]),
        versions,
    };
    compact_resolved_times(&mut context)?;
    Ok(context)
}

/// The full resolution vector belongs to the execution record. A continuation
/// commits to it and recomputes it from the saved query and signed clock.
pub fn resolved_times_digest(times: &[ResolvedTime]) -> Result<String, StoreError> {
    let mut digest = blake3::Hasher::new();
    digest.update(b"polylogue.query.resolved-times\0");
    serde_json::to_writer(&mut digest, times).map_err(|error| StoreError::Selection {
        code: polylogue_model::Code::Internal,
        message: format!("resolved query times cannot be encoded: {error}"),
    })?;
    Ok(digest.finalize().to_hex().to_string())
}

pub fn compact_resolved_times(context: &mut CursorContext) -> Result<(), StoreError> {
    if context.resolved_times.is_empty() && context.versions.contains_key("resolved_times") {
        return Ok(());
    }
    context.versions.insert(
        "resolved_times".into(),
        resolved_times_digest(&context.resolved_times)?,
    );
    context.resolved_times.clear();
    Ok(())
}

/// Call after restoring the authenticated clock and recompiling the same saved
/// query object. Current-clock resolution is not a replay comparison.
pub fn check_resolved_times(
    context: &CursorContext,
    times: &[ResolvedTime],
) -> Result<(), StoreError> {
    if !context.resolved_times.is_empty()
        || context.versions.get("resolved_times") != Some(&resolved_times_digest(times)?)
    {
        return Err(StoreError::Selection {
            code: polylogue_model::Code::StaleCursor,
            message: "the resolved query times changed".into(),
        });
    }
    Ok(())
}
