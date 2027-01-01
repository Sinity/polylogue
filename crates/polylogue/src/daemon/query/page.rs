//! The shared authenticated continuation binds one query to its read context.
//!
//! [`bind`] opens a cursor for its query and read position, and [`go_on`]
//! decides whether the listing it belongs to may go on. Only the vectors of a
//! semantic ranking are checked later, by [`pin_ranking`], once they are
//! ranked.
use super::{Failure, Options, Program};
use polylogue_model::ReadPosition;
use polylogue_store::query::continuation::COMPILER_VERSION;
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

/// Pins a semantic ranking to the vectors its first page ranked. A first
/// page whose query vector could not be had ranks no vector, so its pin
/// names none: later pages keep that unranked order even after the provider
/// recovers, instead of moving newly scored rows before the cursor.
pub(super) fn pin_ranking(
    reader: &polylogue_store::Reader<'_>,
    context: &mut CursorContext,
    similarity: &mut Option<std::sync::Arc<Similarity>>,
) -> Result<(), Failure> {
    let Some(similarity) = similarity else {
        return Ok(());
    };
    // Later pages rank the vectors the first page ranked, however many
    // the fill has stored since.
    match context.versions.get("vectors_through") {
        Some(pin) if pin == &similarity.pin() => {}
        Some(pin) => {
            *similarity = similarity
                .pinned(reader, pin)?
                .map(std::sync::Arc::new)
                .ok_or_else(|| {
                    Failure::stale_cursor("the cursor names no vectors of this ranking")
                })?;
        }
        None => {
            context
                .versions
                .insert("vectors_through".into(), similarity.pin());
        }
    }
    Ok(())
}

fn invalid(message: &str) -> Failure {
    Failure::from(Error::new(ErrorKind::InvalidQuery, message, 0))
}

/// A newer snapshot can resume an earlier position in the same index.
/// Distinguish an index replacement from a reader behind the cursor.
pub(super) fn check_positions<C>(
    context: &CursorContext<C>,
    position: &ReadPosition,
    index_file: (u64, u64),
) -> Result<(), Failure> {
    let saved = &context.read_positions;
    if saved.get("index_instance") != Some(&position.index_instance)
        || saved.get("index_file") != Some(&format!("{}:{}", index_file.0, index_file.1))
    {
        return Err(Failure::stale_cursor("the index was replaced"));
    }
    for (name, current) in [
        ("index", position.index),
        ("inputs", position.inputs),
        ("authored", position.authored),
        ("queries", position.queries),
    ] {
        if saved
            .get(name)
            .and_then(|v| v.parse::<i64>().ok())
            .is_none_or(|v| v > current)
        {
            return Err(Failure::stale_cursor(format!(
                "the cursor's {name} position is unavailable"
            )));
        }
    }
    Ok(())
}

/// The full-text publication a listing reads, as its cursor seals it; none
/// when the listing reads no search text.
pub(super) fn search_position(
    reader: &polylogue_store::Reader<'_>,
    program: &Program,
) -> Result<Option<String>, Failure> {
    if !program.uses_search_postings() {
        return Ok(None);
    }
    reader
        .search_position()?
        .map(|position| serde_json::to_string(&position))
        .transpose()
        .map_err(Failure::internal)
}

pub(super) fn seal_search_position<C>(context: &mut CursorContext<C>, position: Option<String>) {
    if let Some(position) = position {
        context.read_positions.insert("search".into(), position);
    }
}

/// The listing a request goes on with.
#[derive(Clone, Copy)]
pub(super) enum Began<'a> {
    /// The page its cursor names, in what the first page sealed.
    Cursor(&'a Continuation),
    /// A listing that waited for rows and has shown none: the versions its
    /// run recorded.
    Waiting(&'a BTreeMap<String, String>),
}

/// What the same query reads now.
pub(super) struct Now<'a> {
    pub operation: &'a BTreeMap<String, String>,
    pub prepared: &'a CursorContext,
    /// From [`search_position`].
    pub search: Option<&'a str>,
    pub program: &'a Program,
    pub options: &'a Options,
    pub why: bool,
}

/// Whether a listing may go on over what the query reads now, and from where.
/// Each refusal says what changed; no refused listing starts again by itself.
pub(super) fn go_on(began: Began<'_>, now: &Now<'_>) -> Result<Place, Failure> {
    let versions = match began {
        Began::Cursor(cursor) => &cursor.context.versions,
        Began::Waiting(versions) => versions,
    };
    if ["operation_context", "catalog", "ranking_identity"]
        .iter()
        .any(|key| versions.get(*key) != now.operation.get(*key))
    {
        return Err(Failure::stale_cursor(
            "the settings or data used by this query changed",
        ));
    }
    // Costs, their totals and their order are priced on read, so a listing
    // goes on only under the catalog it began with. One that names no
    // catalog was issued by an earlier index generation, which priced costs
    // when they were stored.
    let prices = polylogue_store::selection::PRICES_VERSION;
    match versions.get(prices) {
        None => return Err(Failure::stale_cursor("the index generation changed")),
        Some(catalog) if Some(catalog) != now.prepared.versions.get(prices) => {
            return Err(Failure::stale_cursor("the price catalog changed"));
        }
        Some(_) => {}
    }
    let Began::Cursor(cursor) = began else {
        return Ok(Place::default());
    };
    let read = |context: &CursorContext, key: &str| context.read_positions.get(key).cloned();
    // A page of a measurement also states a full-population summary. Never
    // join pages whose supplying evidence changed under the same query.
    if now.program.measure.is_some()
        && ["index", "inputs", "authored"]
            .iter()
            .any(|key| read(&cursor.context, key) != read(now.prepared, key))
    {
        return Err(Failure::stale_cursor("the measurement population changed"));
    }
    let place = place(cursor, now.program, now.options, now.why)?;
    // Relevance keys use the entire full-text corpus, so they cannot be
    // applied to a later publication. A stable explicit order can continue.
    if now.program.uses_search_postings()
        && (now.program.measure.is_some() || now.program.cursor_depends_on_search_rank())
        && read(&cursor.context, "search").as_deref() != now.search
    {
        return Err(Failure::stale_cursor(
            "the full-text ranking changed since the first page",
        ));
    }
    Ok(place)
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
    check_positions(authenticated.context(), position, index_file)?;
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
            |context| context.clock.day == options.clock.day,
        )
        .map_err(Failure::from)
}

fn context_digest(domain: &str, value: &impl Serialize) -> Result<String, Failure> {
    let mut digest = blake3::Hasher::new();
    digest.update(b"polylogue.query.cursor-context\0");
    digest.update(domain.as_bytes());
    digest.update(b"\0");
    serde_json::to_writer(&mut digest, value)
        .map_err(|error| invalid(&format!("the query context cannot be encoded: {error}")))?;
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
/// positions, clock, seed and times the preparation read.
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

/// The place a cursor names, when its options, order, compiler, definitions
/// and times are those of the query now.
pub(super) fn place(
    cursor: &Continuation,
    program: &Program,
    options: &Options,
    why: bool,
) -> Result<Place, Failure> {
    if cursor.context.versions.get("compiler").map(String::as_str) != Some(COMPILER_VERSION)
        || cursor.context.versions.get("definitions") != Some(&definitions(program)?)
    {
        return Err(Failure::stale_cursor(
            "the query compiler or saved definitions changed",
        ));
    }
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
    let row_identity = serde_json::to_string(&values)
        .map_err(|error| invalid(&format!("the row key cannot be encoded: {error}")))?;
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
