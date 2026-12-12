//! What query texts mean: which rows, columns, notes and outcome each one
//! gives, run as the daemon runs it (its options, ranking, page, snippets,
//! attached rows, presentation and count) over small archives written row
//! by row (`polylogue_store::fixture::query_archives`), the real Morrow
//! archive and homes the real engine reads. What the daemon adds around an
//! answer (cursors, run history, kept results, measures, explanations) is
//! tested in the daemon.

mod agent_input;
mod combine;
mod composition;
mod counts;
mod day;
mod generated;
mod input_events;
mod live;
mod logical_sessions;
mod metadata;
mod morrow;
mod references;
mod reported_timing;
mod rows;
mod sequences;
mod shared_cases;
mod titles;
mod unknowns;
mod upstream;

use polylogue_model::{
    Block, ErrorReason, LinkKind, Message, PromptKind, Role, Session, SessionKind, ToolAction,
    ToolOutcome,
};
use polylogue_store::Reader;
use polylogue_store::fixture::query_archives::*;
use polylogue_store::fixture::writer::{WriterArchive, event, link, result_block};
use polylogue_store::query::execute::{attach, present, snippets};
use polylogue_store::query::{Options, QueryError, Shape};
use polylogue_store::selection::{NearFn, SelectionError};
use query_language::time::{Clock, DaySetting};
use serde_json::{Value, json};

/// What a request asks besides the text, as the daemon's request carries it.
#[derive(Clone)]
pub struct QueryRequest<'a> {
    pub text: &'a str,
    pub page_size: Option<u64>,
    /// The order values of the last row of the page before, from an
    /// answer's `next`.
    pub after: Option<Vec<Value>>,
    /// The calling session, which `self` names.
    pub session: Option<String>,
    pub clock: Clock,
    pub embeddings: bool,
    /// For `similar:`: texts' similarity to a text.
    pub near: Option<&'a NearFn<'a>>,
    /// The columns to show instead of the unit's defaults.
    pub fields: &'a [String],
}

/// `now` (ms) in `zone`, whose logical day starts `start_minutes` after
/// midnight.
pub fn clock(now: i64, zone: &str, start_minutes: u16) -> Clock {
    Clock::new(
        jiff::Timestamp::from_millisecond(now).unwrap(),
        DaySetting::new(
            jiff::tz::TimeZone::get(zone).unwrap(),
            jiff::civil::Time::constant(
                (start_minutes / 60) as i8,
                (start_minutes % 60) as i8,
                0,
                0,
            ),
        )
        .unwrap(),
    )
}

/// `text` on its first page at 2026-10-08 12:00 UTC, unranked, with the
/// unit's default columns.
pub fn ask(text: &str) -> QueryRequest<'_> {
    QueryRequest {
        text,
        page_size: None,
        after: None,
        session: None,
        clock: clock(OCT1 + 7 * DAY, "UTC", 0),
        embeddings: false,
        near: None,
        fields: &[],
    }
}

/// A refusal as every surface reports it: its code, message, the names
/// it offers and its corrected query.
#[derive(Debug)]
pub struct Failure {
    code: String,
    pub message: String,
    candidates: Vec<String>,
    suggestion: Option<String>,
    /// The byte offset in the text the refusal points at.
    pub position: Option<usize>,
}

impl Failure {
    pub fn code(&self) -> &str {
        &self.code
    }
    pub fn candidates(&self) -> &[String] {
        &self.candidates
    }
    pub fn suggestion(&self) -> Option<&str> {
        self.suggestion.as_deref()
    }
}

impl From<SelectionError> for Failure {
    fn from(error: SelectionError) -> Self {
        use polylogue_store::StoreError;
        match error.into_store_error() {
            StoreError::Query(error) => {
                let position = match &error {
                    QueryError::Language { error, .. } => Some(error.position),
                    QueryError::UnknownField { position, .. }
                    | QueryError::BadValue { position, .. }
                    | QueryError::Invalid { position, .. } => Some(*position),
                    _ => None,
                };
                let candidates = match &error {
                    QueryError::Ambiguous { candidates, .. } => candidates.clone(),
                    QueryError::UnknownField { similar, .. } => similar.clone(),
                    QueryError::Language { error, .. } => error.candidates.clone(),
                    _ => Vec::new(),
                };
                Self {
                    code: error.kind().as_str().to_owned(),
                    message: error.to_string(),
                    candidates,
                    suggestion: error.suggestion().map(str::to_owned),
                    position,
                }
            }
            StoreError::Refused(reason) => Self {
                code: reason.code().as_str().to_owned(),
                message: reason.to_string(),
                candidates: Vec::new(),
                suggestion: None,
                position: None,
            },
            error => Self {
                code: error.code().as_str().to_owned(),
                message: error.to_string(),
                candidates: match &error {
                    StoreError::Ambiguous { candidates, .. } => candidates.clone(),
                    _ => Vec::new(),
                },
                suggestion: None,
                position: None,
            },
        }
    }
}

/// The options the daemon runs a request under: every origin, the
/// conversation resolver, the request's clock, caller, columns and ranking, and
/// the request's author as the reader of seen marks.
pub fn options(request: &QueryRequest<'_>) -> Options {
    Options {
        clock: request.clock.clone(),
        origins: polylogue_sources::origin::ORIGINS
            .iter()
            .map(|origin| origin.name.to_owned())
            .collect(),
        page_size: request.page_size,
        random_seed: Some(0),
        embeddings: request.embeddings,
        self_session: request.session.clone(),
        here: None,
        seen_marks_of: Some(polylogue_model::Author::Script("query-fixture".into()).to_string()),
        saved: Default::default(),
        saved_results: Default::default(),
        fields: request.fields.to_vec(),
        conversation_session: Some(polylogue_sources::origin::conversation_query_session),
    }
}

/// One page of `request` and its exact count, as the daemon assembles them:
/// `unit`, `shape`, `columns`, `rows`, `count`, `ranked`, `notes`,
/// `incomplete`, `definitions`, `unknown.similar` when the count says how
/// many rows have no vector, `next` (the last row's order values when more
/// rows follow), `read_position` and `outcome` (`rows`, `empty` or
/// `incomplete`). A measurement is the daemon's and is not run here.
pub fn run(reader: &Reader<'_>, request: QueryRequest<'_>) -> Result<Value, Failure> {
    let options = options(&request);
    let plan = reader.prepare_query_plan(request.text, &options)?;
    let mut program = reader.lower_plan(&plan, &options)?;
    reader.validate_selection(&program)?;
    assert!(
        program.measure.is_none(),
        "{}: measurements are the daemon's",
        request.text
    );
    let similarity = program.ranking(reader, request.near)?;
    let ready = |_: &str| {
        similarity.clone().ok_or_else(|| {
            polylogue_store::StoreError::from(polylogue_model::Reason::EmbeddingsOff {})
        })
    };
    let near = request.near.map(|_| &ready as &NearFn<'_>);
    let (rows, next) = reader.with_query_context(&program, near, || {
        let page = reader.query_page(&program, request.after.as_deref())?;
        let next = match page.rows.last() {
            Some(last) if page.more => Some(
                program
                    .order
                    .iter()
                    .map(|key| last[&key.column].clone())
                    .collect::<Vec<_>>(),
            ),
            _ => None,
        };
        let mut rows = page.rows;
        if program.shape == Shape::Rows {
            snippets(reader, &program, &mut rows)?;
            attach(reader, &program, &mut rows)?;
        }
        for row in &mut rows {
            present(&program, row)?;
        }
        Ok::<_, SelectionError>((rows, next))
    })?;
    let count = || reader.query_count(&program);
    let counts = match &similarity {
        Some(similarity) => reader.with_similarity(std::sync::Arc::clone(similarity), count),
        None => count(),
    }?;
    let mut unknown = serde_json::Map::new();
    if program.counts_near
        && let Some((_, without)) = counts
    {
        unknown.insert("similar".into(), json!(without));
    }
    let outcome = if !program.incomplete.is_empty() {
        "incomplete"
    } else if rows.is_empty() && next.is_none() {
        "empty"
    } else {
        "rows"
    };
    let position = reader.read_position().map_err(SelectionError::from)?;
    Ok(json!({
        "unit": if program.shape == Shape::Matches { "matches" } else { program.unit.name() },
        "shape": program.shape,
        "columns": program.columns,
        "rows": rows,
        "count": counts.map(|(count, _)| count),
        "ranked": program.ranked,
        "notes": program.notes,
        "incomplete": program.incomplete,
        "definitions": program.definitions,
        "unknown": unknown,
        "next": next,
        "read_position": {"cursor": position.to_string(), "index": position.index},
        "outcome": outcome,
    }))
}

/// [`run`] over `archive`.
pub fn run_q(archive: &WriterArchive, request: QueryRequest<'_>) -> Result<Value, Failure> {
    let pool = archive.reads().unwrap();
    let reader = pool.reader().unwrap();
    run(&reader, request)
}

/// The answer to `text` over `archive`; a refusal fails the test.
pub fn q(archive: &WriterArchive, text: &str) -> Value {
    run_q(archive, ask(text)).unwrap_or_else(|f| panic!("{text}: {} {}", f.code(), f.message))
}

/// Every row of `request`, read page by page after each page's last row,
/// and the count every page carries.
pub fn every_page(reader: &Reader<'_>, request: QueryRequest<'_>) -> (Vec<Value>, Value) {
    let mut rows = Vec::new();
    let mut after = None;
    let mut count = None;
    loop {
        let page = run(
            reader,
            QueryRequest {
                after,
                ..request.clone()
            },
        )
        .unwrap_or_else(|f| panic!("{}: {} {}", request.text, f.code(), f.message));
        match &count {
            None => count = Some(page["count"].clone()),
            Some(count) => assert_eq!(&page["count"], count, "{}", request.text),
        }
        rows.extend(page["rows"].as_array().unwrap().iter().cloned());
        match page["next"].as_array() {
            Some(next) => after = Some(next.clone()),
            None => break,
        }
    }
    (rows, count.expect("a first page"))
}

/// Writes the saved query `name` of `text` into `archive`, compiled against
/// the definitions already saved there.
pub fn save_definition(archive: &WriterArchive, name: &str, text: &str) {
    let plan = definition(archive, text);
    archive.saved_query(name, &plan);
}

/// The saved query `name` of `text` as another archive wrote it, restored
/// beside any definition of the same name written here.
pub fn save_restored_definition(archive: &WriterArchive, name: &str, text: &str) {
    let plan = definition(archive, text);
    archive.restore_saved_query(name, &plan);
}

fn definition(archive: &WriterArchive, text: &str) -> polylogue_query::plan::Plan {
    let pool = archive.reads().unwrap();
    let reader = pool.reader().unwrap();
    let mut options = options(&ask(text));
    options.random_seed = Some(7);
    let named = reader
        .selection_definitions(text, &options.origins)
        .unwrap();
    options.saved = named.saved;
    options.saved_results = named.saved_results;
    reader.prepare_query_plan(text, &options).unwrap()
}
