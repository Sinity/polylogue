//! The shared authenticated continuation binds one query to its read context.
use super::{Failure, Options, Program};
use polylogue_model::ReadPosition;
use polylogue_store::vectors::Similarity;
#[cfg(test)]
use query_language::cursor::SealedCursor;
use query_language::cursor::{
    AuthenticatedCursor, Continuation, CursorContext, CursorSeal, OrderPosition,
};
use query_language::identity::QueryId;
use query_language::{Error, ErrorKind};
use serde::Serialize;
use serde_json::Value;
use std::collections::BTreeMap;

const COMPILER_VERSION: &str = "shared-query-v6";

/// The versions of what a query reads besides its text and definitions:
/// the operation's settings, the query catalog and the ranking provider.
pub(super) fn operation_versions(
    context: &polylogue_reading::operation::Context,
    ranking_identity: Option<&str>,
) -> BTreeMap<String, String> {
    let mut versions = context.cursor_versions();
    versions.insert(
        "catalog".into(),
        polylogue_query::plan::catalog_fingerprint().to_owned(),
    );
    if let Some(identity) = ranking_identity {
        versions.insert(
            "ranking_identity".into(),
            blake3::hash(identity.as_bytes()).to_hex().to_string(),
        );
    }
    versions
}

/// A continuation or waiting listing goes on only under the operation
/// versions it began with.
pub(super) fn same_operation(
    previous: &BTreeMap<String, String>,
    current: &BTreeMap<String, String>,
) -> Result<(), Failure> {
    for key in ["operation_context", "catalog", "ranking_identity"] {
        if previous.get(key) != current.get(key) {
            return Err(Failure::stale_cursor(
                "the settings or data used by this query changed",
            ));
        }
    }
    Ok(())
}

/// Seals whether a semantic ranking was available for a listing's first
/// page. A continuation goes on only in the same state: rows scored after a
/// degraded page could otherwise move before its cursor and never be shown.
pub(super) fn ranking_state(
    context: &mut CursorContext,
    ranks: bool,
    similarity: Option<std::sync::Arc<Similarity>>,
) -> Result<Option<std::sync::Arc<Similarity>>, Failure> {
    if !ranks {
        return Ok(similarity);
    }
    let now = if similarity.is_some() {
        "ranked"
    } else {
        "unranked"
    };
    match context.versions.get("ranking_state") {
        Some(sealed) if sealed != now => {
            return Err(Failure::stale_cursor(
                "the semantic ranking became available or unavailable since the first page",
            ));
        }
        Some(_) => {}
        None => {
            context.versions.insert("ranking_state".into(), now.into());
        }
    }
    let Some(similarity) = similarity else {
        return Ok(None);
    };
    // Later pages rank the vectors the first page ranked, however many
    // the fill has stored since.
    match context.versions.get("vectors_through") {
        Some(pin) => similarity
            .pinned(pin)
            .map(|pinned| Some(std::sync::Arc::new(pinned)))
            .ok_or_else(|| Failure::stale_cursor("the cursor names no vectors of this ranking")),
        None => {
            context
                .versions
                .insert("vectors_through".into(), similarity.pin());
            Ok(Some(similarity))
        }
    }
}

fn invalid(message: &str) -> Failure {
    Failure::from(Error::new(ErrorKind::InvalidQuery, message, 0))
}

/// Whether the recorded read positions are still reachable from the current
/// ones: same index instance and index file, counters not ahead.
pub(crate) fn read_positions_unchanged<C>(
    context: &CursorContext<C>,
    position: &ReadPosition,
    index_file: (u64, u64),
) -> bool {
    let at_most = |key: &str, bound: i64| {
        context
            .read_positions
            .get(key)
            .and_then(|value| value.parse::<i64>().ok())
            .is_some_and(|value| value <= bound)
    };
    context.read_positions.get("index_instance") == Some(&position.index_instance)
        && context.read_positions.get("index_file")
            == Some(&format!("{}:{}", index_file.0, index_file.1))
        && at_most("index", position.index)
        && at_most("inputs", position.inputs)
        && at_most("authored", position.authored)
        && at_most("queries", position.queries)
}

/// Relevance keys use the entire FTS corpus, so they cannot be applied to
/// a later publication. A stable explicit order can continue on a newer cut.
pub(super) fn bind_search_position<C>(
    context: &mut CursorContext<C>,
    reader: &polylogue_store::Reader<'_>,
    continuing: bool,
    ranked: bool,
) -> Result<(), Failure> {
    let position = reader
        .search_position()?
        .map(|position| serde_json::to_string(&position))
        .transpose()
        .map_err(Failure::internal)?;
    if continuing && ranked && context.read_positions.get("search") != position.as_ref() {
        return Err(Failure::stale_cursor(
            "the full-text ranking changed since the first page",
        ));
    }
    if !continuing && let Some(position) = position {
        context.read_positions.insert("search".into(), position);
    }
    Ok(())
}

/// The caller supplies the secret from its current reader; it never enters a
/// request, answer, public Debug value, query identity or execution log.
pub(super) struct Paging<'a> {
    pub seal: &'a CursorSeal,
    pub context: CursorContext,
}

#[cfg(test)]
pub(super) fn open(
    text: &str,
    seal: &CursorSeal,
    query_id: QueryId,
    position: &ReadPosition,
    index_file: (u64, u64),
    options: &Options,
) -> Result<Continuation, Failure> {
    let authenticated = polylogue_store::read::authenticate_cursor(
        seal,
        &position.index_instance,
        &SealedCursor::from_wire(text),
    )?;
    bind(authenticated, query_id, position, index_file, options)
}

pub(super) fn bind(
    authenticated: AuthenticatedCursor,
    query_id: QueryId,
    position: &ReadPosition,
    index_file: (u64, u64),
    options: &Options,
) -> Result<Continuation, Failure> {
    authenticated
        .bind(
            query_id,
            |name| {
                if name == options.clock.day.zone_name() {
                    Ok(options.clock.day.zone().clone())
                } else {
                    Err(Error::new(
                        ErrorKind::StaleCursor,
                        "the configured query zone changed",
                        0,
                    ))
                }
            },
            |context| {
                context.clock.day == options.clock.day
                    && read_positions_unchanged(context, position, index_file)
            },
        )
        .map_err(Failure::from)
}

fn context_digest(domain: &str, value: &impl Serialize) -> Result<String, Failure> {
    let mut digest = blake3::Hasher::new();
    digest.update(b"polylogue.query.cursor-context\0");
    digest.update(domain.as_bytes());
    digest.update(b"\0");
    serde_json::to_writer(&mut digest, value)
        .map_err(|_| invalid("the query context cannot be encoded"))?;
    Ok(digest.finalize().to_hex().to_string())
}

fn binding(options: &Options, why: bool) -> Result<String, Failure> {
    context_digest(
        "options",
        &(
            &options.self_session,
            &options.fields,
            options.embeddings,
            why,
            options.clock.day.wire(),
        ),
    )
}
fn definitions(program: &Program) -> Result<String, Failure> {
    let mut definitions: Vec<_> = program.definitions.iter().collect();
    definitions.sort_by(|a, b| (&a.name, &a.revision).cmp(&(&b.name, &b.revision)));
    definitions.dedup();
    context_digest("definitions", &definitions)
}

#[cfg(test)]
pub(super) fn context(
    query_id: QueryId,
    position: &ReadPosition,
    index_file: (u64, u64),
    options: &Options,
    program: &Program,
    seed: u64,
    why: bool,
) -> Result<CursorContext, Failure> {
    let context = polylogue_store::query::continuation::context(
        query_id,
        position,
        index_file,
        program,
        seed,
        Default::default(),
    )?;
    listing_context(context, options, program, why)
}

/// A listing seals its binding and concrete definitions in addition to the
/// shared positions, clock, seed and time witnesses of the preparation.
pub(super) fn listing_context(
    mut context: CursorContext,
    options: &Options,
    program: &Program,
    why: bool,
) -> Result<CursorContext, Failure> {
    context.versions.extend([
        ("compiler".to_owned(), COMPILER_VERSION.to_owned()),
        ("binding".to_owned(), binding(options, why)?),
        ("definitions".to_owned(), definitions(program)?),
    ]);
    Ok(context)
}

/// Where a page sits in its listing: the row it is read from, on which
/// side, and how many rows the listing showed before the page it came from.
#[derive(Debug, Clone, Default, PartialEq)]
pub(super) struct Place {
    /// The order values of the row the page starts after or ends before;
    /// none on the first page.
    pub position: Option<Vec<Value>>,
    /// The page ends before the row rather than starting after it.
    pub before: bool,
    /// Rows before the page for a page after the row; rows before the row
    /// itself for a page before it.
    pub offset: u64,
}

/// The sealed keys a cursor adds to its listing's context for its own page.
const OFFSET: &str = "page_offset";
const BEFORE: &str = "page_before";

pub(super) fn check(
    cursor: &Continuation,
    program: &Program,
    options: &Options,
    why: bool,
) -> Result<Place, Failure> {
    let arity = match &program.measure {
        Some(measure) => super::super::measure::find_checked(&measure.what)?
            .0
            .paging()
            .map_or(0, |p| p.arity()),
        None if cursor.context.versions.contains_key("fixed") => 1,
        None => program.order.len(),
    };
    if cursor.context.versions.get("binding") != Some(&binding(options, why)?)
        || cursor.after.values.len() != arity
    {
        return Err(invalid(
            "the cursor belongs to different query options or ordering",
        ));
    }
    if cursor.context.versions.get("compiler").map(String::as_str) != Some(COMPILER_VERSION)
        || cursor.context.versions.get("definitions") != Some(&definitions(program)?)
    {
        return Err(Failure::stale_cursor(
            "the query compiler or saved definitions changed",
        ));
    }
    polylogue_store::query::continuation::check_resolved_times(
        &cursor.context,
        &program.resolved_times,
    )?;
    // Every cursor states its page's offset; one without it was issued
    // before pages said where they sit, and would misstate this one's.
    let offset = cursor
        .context
        .versions
        .get(OFFSET)
        .and_then(|offset| offset.parse().ok())
        .ok_or_else(|| Failure::stale_cursor("the cursor does not say where its page sits"))?;
    Ok(Place {
        position: Some(cursor.after.values.clone()),
        before: cursor.context.versions.contains_key(BEFORE),
        offset,
    })
}

/// The cursor of the page on one side of `row`: after it for the next page,
/// before it for the previous one. `offset` is the rows before the page the
/// cursor reads when it reads on, and the rows before `row` when it reads
/// back.
pub(super) fn beside_row(
    program: &Program,
    row: &Value,
    paging: &Paging<'_>,
    before: bool,
    offset: u64,
) -> Result<String, Failure> {
    let values: Vec<Value> = program
        .order
        .iter()
        .map(|key| row[&key.column].clone())
        .collect();
    beside(values, paging, before, offset)
}

pub(super) fn beside(
    values: Vec<Value>,
    paging: &Paging<'_>,
    before: bool,
    offset: u64,
) -> Result<String, Failure> {
    // The complete product key is already total, with its stable identity last.
    let row_identity =
        serde_json::to_string(&values).map_err(|_| invalid("the row key cannot be encoded"))?;
    let mut context = paging.context.clone();
    context.versions.insert(OFFSET.into(), offset.to_string());
    if before {
        context.versions.insert(BEFORE.into(), "1".into());
    } else {
        context.versions.remove(BEFORE);
    }
    let continuation = Continuation {
        context,
        after: OrderPosition {
            values,
            row_identity,
        },
    };
    paging
        .seal
        .seal(&continuation)
        .map(|cursor| cursor.as_str().to_owned())
        .map_err(Failure::from)
}

#[cfg(test)]
mod tests;
