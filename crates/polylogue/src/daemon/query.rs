//! Prepare a query's page, snippets, attachments and requested explanations,
//! then count its population within the same read transaction. A slow optional
//! count leaves the completed rows available.

use crate::protocol::ProductCode as _;
use polylogue_model::user::{LineMatches, LineRelation};
use polylogue_store::Reader;
use polylogue_store::measure::Page as MeasurePage;
use polylogue_store::query::{Explanations, Options, Program, RowKind, Shape};

use serde::Deserialize;
use serde_json::{Value, json};

use super::Failure;
use crate::protocol::line::Candidate;

mod accepted;
pub(crate) mod annotations;
pub(crate) mod feed;
pub(super) mod history;
mod page;
mod ranking;
pub(crate) use accepted::save_selected;
use accepted::visit_occurrences;
#[cfg(test)]
use accepted::{Accepted, check_browser_target};
pub(super) use accepted::{SelectionUse, accept_selection, picked_rows};
use query_language::cursor::CursorSeal;
#[cfg(test)]
use query_language::time::DaySetting;
pub(crate) use ranking::{prefetch_ranking, ranking_provider, ranking_similarity, with_ranking};

/// What a request asks besides the text.
#[derive(Clone)]
pub struct QueryRequest<'a> {
    pub text: &'a str,
    pub cursor: Option<&'a str>,
    pub page_size: Option<u64>,
    pub why: bool,
    pub session: Option<String>,
    /// One captured invocation and its policy for the complete operation.
    pub context: std::sync::Arc<polylogue_reading::operation::Context>,
    pub embeddings: bool,
    /// Captured provider and vector identity; never inferred from availability.
    pub ranking_identity: Option<String>,
    /// For `similar:`: texts' similarity to a text.
    pub near: Option<&'a NearFn<'a>>,
    /// The columns to show instead of the unit's defaults.
    pub fields: &'a [String],
}

impl<'a> QueryRequest<'a> {
    /// `text` under `context`, from its first page, unranked, without an
    /// explanation and with the unit's default columns.
    pub fn new(
        text: &'a str,
        context: std::sync::Arc<polylogue_reading::operation::Context>,
    ) -> Self {
        Self {
            text,
            cursor: None,
            page_size: None,
            why: false,
            session: None,
            context,
            embeddings: false,
            ranking_identity: None,
            near: None,
            fields: &[],
        }
    }

    /// The same query ranked for `similar:` by the provider whose identity
    /// is `ranking_identity`.
    pub fn ranked(self, ranking_identity: Option<String>, near: &'a NearFn<'a>) -> Self {
        Self {
            embeddings: true,
            ranking_identity,
            near: Some(near),
            ..self
        }
    }
}

/// Texts' similarity to a text, for `similar:`.
pub use polylogue_store::selection::NearFn;

/// The invocation settings `ask` runs under.
pub(crate) fn execution_options(
    reader: &Reader<'_>,
    ask: &QueryRequest<'_>,
    seed: u64,
) -> Result<Options, Failure> {
    Ok(Options {
        clock: ask.context.clock.clone(),
        origins: polylogue_sources::origin::ORIGINS
            .iter()
            .map(|o| o.name.to_owned())
            .collect(),
        page_size: ask.page_size,
        random_seed: Some(seed),
        embeddings: ask.embeddings,
        self_session: ask.session.clone().or_else(|| {
            ask.context
                .invocation()
                .calling_session()
                .map(str::to_owned)
        }),
        here: ask
            .context
            .invocation()
            .working_directory()
            .map(|cwd| super::here::scope(cwd, reader))
            .transpose()?,
        seen_marks_of: Some(ask.context.invocation().authorship.author.to_string()),
        fields: ask.fields.to_vec(),
        conversation_session: Some(polylogue_sources::origin::conversation_reference),
    })
}

/// A query's answer. What it lacks and what explains it stands in its rows.
#[derive(Debug)]
pub struct QueryAnswer {
    pub value: crate::protocol::query::Answer,
    pub logical_sessions: Vec<bool>,
    /// What explains a measure, whose value holds no notes.
    pub measure_notes: Vec<String>,
}

impl QueryAnswer {
    fn measure(value: crate::protocol::query::Answer) -> Self {
        Self {
            value,
            logical_sessions: Vec::new(),
            measure_notes: Vec::new(),
        }
    }

    fn note(&mut self, note: String) {
        match &mut self.value {
            crate::protocol::query::Answer::Rows(rows) => rows.notes.push(note),
            _ => self.measure_notes.push(note),
        }
    }
}

/// What a listing's count always gets after its page, however late the page.
const COUNT_MOMENT: std::time::Duration = std::time::Duration::from_millis(25);

/// How long an empty answer looks for the condition that emptied it when its
/// caller gave a deadline of their own.
const EMPTYING_BUDGET: std::time::Duration = std::time::Duration::from_secs(2);

/// An answer whose rows are ready before its optional explanation counts
/// and exact count run.
pub struct PreparedQuery<'read, 'pool> {
    reader: &'read Reader<'pool>,
    answer: QueryAnswer,
    query_id: query_language::identity::QueryId,
    here: Option<polylogue_model::query_objects::HereScope>,
    count_program: Option<Program>,
    /// Recorded before a complete page can discard its count program.
    uses_postings: bool,
    /// The counts that explain the answer, when `--why` or an empty first
    /// page asks for them.
    explanations: Option<Explanations>,
    /// Whether `--why` asked for each condition's count.
    why: bool,
    /// Whether the first page is empty: each condition is tried alone for
    /// the one that emptied it.
    empty: bool,
    /// An empty live queue is a useful answer in itself. Keep the
    /// structured evidence without proposing removal of its sole condition.
    quiet_live_queue: bool,
    similarity: Option<std::sync::Arc<polylogue_store::vectors::Similarity>>,
}
impl PreparedQuery<'_, '_> {
    pub(super) fn retain_relevant_gaps(&self, gaps: &mut Vec<polylogue_model::missing::Missing>) {
        if !self.uses_postings {
            gaps.retain(|gap| gap.kind != polylogue_model::missing::MissingKind::SearchText);
        }
    }

    pub(super) fn is_empty(&self) -> bool {
        self.answer.value.is_empty()
    }

    pub(super) fn without_exact_count(mut self) -> Result<QueryAnswer, Failure> {
        self.explain_answer()?;
        Ok(self.answer)
    }

    fn explain_answer(&mut self) -> Result<(), Failure> {
        let Some(explanations) = &self.explanations else {
            return Ok(());
        };
        self.reader.with_similarity(self.similarity.clone(), || {
            if self.why {
                explain_counts(self.reader, explanations, &mut self.answer)?;
            }
            if self.empty {
                name_emptying(
                    self.reader,
                    explanations,
                    &mut self.answer,
                    self.quiet_live_queue,
                )?;
            }
            Ok(())
        })
    }

    /// Completes a listing's page with its optional exact count, run on this
    /// reader after the page: under the default deadline until the page's
    /// class budget is spent, so a ready page is never held for its count;
    /// under a deadline the caller chose, or beside explanation counts,
    /// until the deadline less the time the reply needs. A count that runs out answers "count deferred" with
    /// the command that runs it without a deadline.
    pub(super) fn complete_within(
        self,
        limit: &polylogue_store::read::limit::ReadLimit,
    ) -> Result<QueryAnswer, Failure> {
        if let (Some(deadline), Some(left)) = (limit.deadline(), limit.remaining()) {
            let reply = deadline - super::service::answer_reserve(left);
            // What emptied the answer is a hint nobody asked for: without a
            // condition the rows can be the whole archive, so its counts do not
            // use up a deadline the caller gave for the rows.
            let hint = (self.empty && !self.why && self.count_program.is_none())
                .then(|| std::time::Instant::now() + EMPTYING_BUDGET);
            // Explanation counts were asked for: they keep the whole deadline.
            // A page that used up its budget still leaves the count a moment,
            // which a cached or cheap count needs and a costly one wastes.
            let optional = limit
                .optional_until()
                .filter(|_| !self.why)
                .map(|at| at.max(std::time::Instant::now() + COUNT_MOMENT))
                .or(hint);
            limit.stop_by(optional.map_or(reply, |at| at.min(reply)));
        }
        self.complete()
    }

    pub fn complete(mut self) -> Result<QueryAnswer, Failure> {
        self.explain_answer()?;
        let Self {
            reader,
            mut answer,
            count_program,
            similarity,
            ..
        } = self;
        let Some(program) = count_program else {
            return Ok(answer);
        };
        let counts = reader.with_similarity(similarity, || reader.query_count(&program))?;
        if let Some((count, without)) = counts {
            match &mut answer.value {
                crate::protocol::query::Answer::Rows(rows) => {
                    rows.count = Some(count);
                    if program.counts_near {
                        rows.unknown.insert("similar".into(), Some(without));
                        if without > 0 {
                            rows.notes.push(format!(
                                "{without} of {count} rows have no vector; their semantic ranking is unknown"
                            ));
                        }
                    }
                }
                _ => unreachable!("measures supply their own population"),
            }
        } else {
            answer.note(format!(
                "count deferred; run the exact count without a deadline: polylogue {} --deadline none",
                polylogue_render::shell_quote(&format!("{} | count", program.query))
            ));
        }
        Ok(answer)
    }
}

/// The explanation counts `--why` asked for, run after the page so that
/// counts the deadline stops are unknown and the page is kept.
fn explain_counts(
    reader: &Reader<'_>,
    explanations: &Explanations,
    answer: &mut QueryAnswer,
) -> Result<(), Failure> {
    polylogue_store::read::limit::ReadLimit::set_stage("explanation counts");
    let counted = why(reader, explanations)?;
    let stopped = counted
        .iter()
        .any(|explanation| explanation.matches.is_none() || explanation.of.is_none());
    if let crate::protocol::query::Answer::Rows(rows) = &mut answer.value {
        rows.why = Some(counted);
        if stopped {
            note_unfinished_counts(answer, &explanations.query);
        }
    }
    Ok(())
}

fn note_unfinished_counts(answer: &mut QueryAnswer, query: &str) {
    answer.note(format!(
        "some explanation counts did not finish within the deadline and are unknown; run them without one: polylogue {} --why --deadline none",
        polylogue_render::shell_quote(query)
    ));
}

/// An empty first page names each top-level condition whose removal alone
/// gives rows, and for a time bound the nearest bound that matches
/// (docs/query.md: Replies).
fn name_emptying(
    reader: &Reader<'_>,
    explanations: &Explanations,
    answer: &mut QueryAnswer,
    quiet_live_queue: bool,
) -> Result<(), Failure> {
    polylogue_store::read::limit::ReadLimit::set_stage("emptying conditions");
    let emptied_by = polylogue_store::query::execute::relaxations(reader, explanations)?;
    if !quiet_live_queue {
        for relaxation in &emptied_by {
            let mut note = format!(
                "{} emptied the answer: without it {} rows match",
                relaxation.clause, relaxation.matches
            );
            if let Some(nearest) = &relaxation.nearest {
                note.push_str(&format!("; the nearest bound that matches is {nearest}"));
            }
            answer.note(note);
        }
    }
    if let crate::protocol::query::Answer::Rows(rows) = &mut answer.value {
        rows.emptied_by = emptied_by;
    }
    Ok(())
}

/// Internal query consumers keep their enclosing operation's read phase.
pub fn run(reader: &Reader<'_>, ask: QueryRequest<'_>) -> Result<QueryAnswer, Failure> {
    prepare(reader, ask)?.complete()
}

/// One page of a query without the exact count of all its rows, for a
/// caller that reads only the page: the count can cost far more than it.
pub fn page(reader: &Reader<'_>, ask: QueryRequest<'_>) -> Result<QueryAnswer, Failure> {
    prepare(reader, ask)?.without_exact_count()
}

/// Preview identity is the resolved question and binding. It has no recorded
/// run and exposes no listing continuation.
pub(crate) struct QueryPreview {
    pub answer: QueryAnswer,
    pub query_id: query_language::identity::QueryId,
    pub here: Option<polylogue_model::query_objects::HereScope>,
}

pub(crate) fn preview(
    reader: &Reader<'_>,
    ask: QueryRequest<'_>,
    seed: u64,
) -> Result<QueryPreview, Failure> {
    let prepared = prepare_internal(reader, ask, Purpose::Preview(seed))?;
    Ok(QueryPreview {
        query_id: prepared.query_id,
        here: prepared.here.clone(),
        answer: prepared.without_exact_count()?,
    })
}

/// The handler builds the restart from the entire admitted operation.
fn cursor_failure(mut failure: Failure) -> Failure {
    const AGAIN: &str = "; run the query again without its cursor";
    if failure.is(polylogue_model::Code::StaleCursor) && !failure.message.ends_with(AGAIN) {
        failure.error.message.push_str(AGAIN);
    }
    failure
}

fn prepare<'read, 'pool>(
    reader: &'read Reader<'pool>,
    ask: QueryRequest<'_>,
) -> Result<PreparedQuery<'read, 'pool>, Failure> {
    prepare_internal(reader, ask, Purpose::Listing(None))
}

#[derive(Clone, Copy)]
enum Purpose {
    Listing(Option<usize>),
    Preview(u64),
    Candidates,
}

/// Recall and discovery supply their own passages. They need neither
/// listing snippets nor counts of which condition emptied a candidate set.
pub(crate) fn candidate_page(
    reader: &Reader<'_>,
    ask: QueryRequest<'_>,
) -> Result<QueryAnswer, Failure> {
    Ok(prepare_internal(reader, ask, Purpose::Candidates)?.answer)
}

fn prepare_internal<'read, 'pool>(
    reader: &'read Reader<'pool>,
    ask: QueryRequest<'_>,
    purpose: Purpose,
) -> Result<PreparedQuery<'read, 'pool>, Failure> {
    prepare_with(reader, ask, None, None, &mut None, purpose, |page| {
        Ok(polylogue_reading::execution::InvocationResult {
            value: page,
            count: None,
            exact: false,
            next: None,
        })
    })
    .map(|completed| completed.value)
}

/// Execute a public listing; continuations carry its initial execution identity.
pub(super) fn listing<'read, 'pool, 'daemon, T>(
    reader: &'read Reader<'pool>,
    ask: QueryRequest<'_>,
    call: &super::handler::Call<'daemon>,
    fixed: Option<&[polylogue_model::Reference]>,
    started: &mut Option<history::StartedQuery<'daemon>>,
    finish: impl FnOnce(
        PreparedQuery<'read, 'pool>,
    ) -> Result<polylogue_reading::execution::InvocationResult<T>, Failure>,
) -> Result<polylogue_reading::execution::InvocationResult<T>, Failure> {
    prepare_with(
        reader,
        ask,
        fixed.is_none().then_some(call),
        fixed,
        started,
        Purpose::Listing(match call.budget {
            command_surface::TokenBudget::Tokens(n) => Some(n as usize),
            command_surface::TokenBudget::Default
                if call.caller.channel() == polylogue_model::authorship::Channel::Mcp =>
            {
                Some(4000)
            }
            _ => None,
        }),
        finish,
    )
}

fn prepare_with<'read, 'pool, 'daemon, T>(
    reader: &'read Reader<'pool>,
    ask: QueryRequest<'_>,
    call: Option<&super::handler::Call<'daemon>>,
    fixed: Option<&[polylogue_model::Reference]>,
    started: &mut Option<history::StartedQuery<'daemon>>,
    purpose: Purpose,
    finish: impl FnOnce(
        PreparedQuery<'read, 'pool>,
    ) -> Result<polylogue_reading::execution::InvocationResult<T>, Failure>,
) -> Result<polylogue_reading::execution::InvocationResult<T>, Failure> {
    polylogue_store::read::limit::ReadLimit::set_stage("query preparation");
    let preview_seed = match purpose {
        Purpose::Preview(seed) => Some(seed),
        _ => None,
    };
    let seal = CursorSeal::new(reader.cursor_key()?);
    let position = reader.read_position()?;
    let index_file = reader.index_identity()?;
    let mut opts = execution_options(reader, &ask, 0)?;
    let mut original_count = None;
    // A waiting listing has shown nothing yet, so when the index was replaced
    // while it waited it starts again over the new index as a new run; only a
    // cursor holds a position that must not move (query.md, Refusals).
    if started.as_ref().is_some_and(|started| {
        let binding = started
            .run()
            .binding
            .original()
            .expect("a listing begins an original run");
        page::check_positions(&binding.replay.context, &position, index_file).is_err()
    }) {
        *started = None;
    }
    let waiting_run = started.as_ref().map(history::StartedQuery::run);
    let authenticated = ask
        .cursor
        .map(|cursor| {
            polylogue_store::read::authenticate_cursor(
                &seal,
                &position.index_instance,
                &query_language::cursor::SealedCursor::from_wire(cursor),
            )
            .map_err(|failure| cursor_failure(failure.into()))
        })
        .transpose()?;
    let plan = if let Some(cursor) = authenticated.as_ref().filter(|_| call.is_some()) {
        let history::ResumedQuery {
            plan,
            options,
            count,
        } = history::rerun(reader, cursor, &ask, &opts).map_err(cursor_failure)?;
        original_count = count;
        opts = options;
        plan
    } else if let Some(run) = waiting_run {
        let (plan, options) = history::rerun_inputs(reader, run, &ask, &opts)?;
        opts = options;
        plan
    } else {
        reader.prepare_query_plan(ask.text, &opts)?
    };
    let query_id = match fixed {
        Some(references) => {
            polylogue_model::query_objects::FixedReadPopulation::identity(references)
                .map_err(Failure::internal)?
        }
        None => plan.query_id(),
    };
    let cursor = authenticated
        .map(|cursor| {
            page::bind(cursor, query_id, &position, index_file, &opts).map_err(cursor_failure)
        })
        .transpose()?;
    let operation_versions =
        page::operation_versions(&ask.context, ask.ranking_identity.as_deref());
    let seed = cursor.as_ref().map_or_else(
        || {
            opts.random_seed
                .filter(|_| waiting_run.is_some())
                .or(preview_seed)
                .unwrap_or_else(|| uuid::Uuid::now_v7().as_u128() as u64)
        },
        |cursor| cursor.context.random_seed,
    );
    if let Some(cursor) = &cursor {
        opts.clock = cursor.context.clock.clone();
    }
    opts.random_seed = Some(seed);
    let (plan, mut program, mut prepared_context) =
        reader.prepare_plan_selection(plan, &opts)?.into_execution();
    if matches!(purpose, Purpose::Candidates) {
        program.snippet_terms.clear();
    }
    if fixed.is_some() {
        prepared_context.query = query_id;
        prepared_context
            .versions
            .insert("fixed".into(), "ordinal".into());
    }
    let search = page::search_position(reader, &program)?;
    let began = match (&cursor, waiting_run) {
        (Some(cursor), _) => Some(page::Began::Cursor(cursor)),
        (None, Some(run)) => Some(page::Began::Waiting(
            &run.binding
                .original()
                .expect("a listing begins an original run")
                .replay
                .context
                .versions,
        )),
        (None, None) => None,
    };
    let place = began
        .map(|began| {
            page::go_on(
                began,
                &page::Now {
                    operation: &operation_versions,
                    prepared: &prepared_context,
                    search: search.as_deref(),
                    program: &program,
                    options: &opts,
                    why: ask.why,
                },
            )
            .map_err(cursor_failure)
        })
        .transpose()?
        .unwrap_or_default();
    if let Some(measure) = &program.measure {
        let (definition, _) = super::measure::find_checked(&measure.what)?;
        if ask.page_size.is_none() {
            match definition.paging() {
                Some(super::measure::Paging::Facets) => program.page_size = 100,
                Some(super::measure::Paging::Responses) => program.page_size = 50,
                _ => {}
            }
        }
    }
    let mut context = match cursor {
        Some(cursor) => cursor.context,
        None => {
            let mut context = page::listing_context(prepared_context, &opts, &program, ask.why)?;
            page::seal_search_position(&mut context, search);
            context
        }
    };
    context.versions.extend(operation_versions);
    let evaluation = ask.context.rerun_clock(program.clock.clone())?;
    let history = call
        .filter(|_| ask.cursor.is_none() && waiting_run.is_none())
        .map(|call| {
            history::RecordedQuery::new(call, &ask, &opts, &plan, &program, &context, position)
        })
        .transpose()?;
    if let Some(id) = waiting_run
        .map(|run| &run.id)
        .or_else(|| history.as_ref().map(history::RecordedQuery::id))
    {
        context.versions.insert("run".into(), id.to_string());
    }
    let run = context
        .versions
        .get("run")
        .map(|id| polylogue_model::RunId::parse(id).map(polylogue_model::Reference::Run))
        .transpose()
        .map_err(Failure::internal)?;
    let execute = || {
        let mut context = context;
        program.ranking(reader, ask.near)?;
        page::pin_ranking(reader, &mut context, &mut program.similarity).map_err(cursor_failure)?;
        let similarity = program.similarity.clone();
        let paging = page::Paging {
            seal: &seal,
            context,
        };
        let resolved = crate::protocol::query::ResolvedQuery {
            registration: run
                .as_ref()
                .map(|_| reader.registration(query_id, evaluation.clock.now.into()))
                .transpose()?,
            context: evaluation.run_context(),
            times: program.resolved_times.clone(),
            query: run.as_ref().map(|_| polylogue_model::Reference::Query {
                key: query_id.to_string(),
                parameters: Vec::new(),
            }),
            run,
        };
        let mut answer = reader.with_query_context(&program, || {
            answer(
                reader,
                &program,
                &place,
                &paging,
                resolved,
                fixed.map(|references| (references, &opts)),
                match purpose {
                    Purpose::Listing(tokens) => tokens,
                    _ => None,
                },
            )
        })?;
        if ask.cursor.is_some() && call.is_some() {
            answer.value.restore_first_page_count(original_count);
            if original_count.is_some() {
                answer.note("count observed on the first page".into());
            }
        }
        let listed =
            fixed.is_none() && matches!(answer.value, crate::protocol::query::Answer::Rows(_));
        let why = listed && ask.why;
        let empty = listed
            && !matches!(purpose, Purpose::Candidates)
            && ask.cursor.is_none()
            && answer.value.is_empty();
        let explanations = (why || empty)
            .then(|| reader.explanations(&plan, &opts))
            .transpose()?
            .flatten();
        if why && explanations.is_none() {
            note_unfinished_counts(&mut answer, plan.text());
        }
        // A first page that holds every row counts them: the count statement
        // would read them all again. An offset without a cut leaves rows out.
        let counted = match &mut answer.value {
            crate::protocol::query::Answer::Rows(rows)
                if program.window.is_none_or(|window| window.count.is_some())
                    && !program.counts_near
                    && ask.cursor.is_none()
                    && rows.next.is_none() =>
            {
                let count = rows.rows.len() as u64;
                rows.count = Some(count);
                reader.page_counted(&program, count)?;
                true
            }
            _ => false,
        };
        let uses_postings = program.uses_search_postings();
        let count_program = if fixed.is_some()
            || (call.is_some() && ask.cursor.is_some())
            || counted
            || program.measure.is_some()
        {
            None
        } else {
            Some(program)
        };
        // The shipped binding uses the query object's own revision.
        // Authored overrides carry the annotation's revision instead.
        let quiet_live_queue = empty
            && !why
            && call
                .and_then(|call| call.invocation.accepted_request())
                .is_some_and(|request| request.format == command_surface::Format::Text)
            && plan.saved_source().is_some_and(|name| {
                matches!(name, "waiting" | "running")
                    && plan.definitions().iter().any(|definition| {
                        definition.name == name
                            && definition.revision == definition.query_id.to_string()
                            && definition.root == definition.revision
                    })
            });
        finish(PreparedQuery {
            quiet_live_queue,
            reader,
            answer,
            query_id,
            here: preview_seed.and_then(|_| opts.here.clone()),
            count_program,
            uses_postings,
            explanations,
            why,
            empty,
            similarity,
        })
    };
    if let Some(history) = history {
        *started = Some(history.start()?);
    }
    execute()
}

/// Charge projected fields, excluding hidden sort keys and the transport
/// envelope. Keep a single oversized row intact so every cursor advances.
fn row_range(
    rows: &[Value],
    program: Option<&Program>,
    tokens: Option<usize>,
    before: bool,
) -> Result<std::ops::Range<usize>, Failure> {
    let Some(mut left) = tokens else {
        return Ok(0..rows.len());
    };
    let mut shown = 0;
    for i in 0..rows.len() {
        let row = &rows[if before { rows.len() - 1 - i } else { i }];
        let projected;
        let value = if let Some(program) = program {
            let mut fields = row.clone();
            present(program, &mut fields)?;
            projected = fields;
            &projected
        } else {
            row
        };
        let cost = polylogue_model::read::estimate_tokens(&value.to_string());
        if shown > 0 && cost > left {
            break;
        }
        shown += 1;
        left = left.saturating_sub(cost);
    }
    Ok(if before {
        rows.len() - shown..rows.len()
    } else {
        0..shown
    })
}

/// Prepare the page at `place`, before its optional population count.
fn answer(
    reader: &Reader<'_>,
    program: &Program,
    place: &page::Place,
    paging: &page::Paging<'_>,
    resolved: crate::protocol::query::ResolvedQuery,
    fixed: Option<(&[polylogue_model::Reference], &Options)>,
    tokens: Option<usize>,
) -> Result<QueryAnswer, Failure> {
    use crate::protocol::query::{Answer, Measure, PagedMeasure, Rows};
    let read_position = read_position(reader)?;
    if let Some(measure) = &program.measure {
        let size = program.page_size;
        let page = MeasurePage {
            after: place.position.as_deref(),
            offset: place.offset,
            size: Some(size),
        };
        let super::measure::Output { data, count, next } =
            super::measure::run(reader, program, page)?;
        let measure = measure.what.clone();
        return Ok(QueryAnswer::measure(if let Some(count) = count {
            let next = next
                .map(|values| {
                    page::beside(values, paging, false, place.offset.saturating_add(size))
                })
                .transpose()?;
            Answer::PagedMeasure(PagedMeasure {
                offset: place.offset,
                measure,
                data,
                read_position,
                resolved,
                count: Some(count),
                count_exact: None,
                next,
            })
        } else {
            Answer::Measure(Measure {
                measure,
                data,
                read_position,
                resolved,
            })
        }));
    }
    let mut moved_note = None;
    let (
        PageRows {
            mut rows,
            offset,
            previous,
            next,
        },
        references,
        hits,
        count,
    ) = if let Some((references, options)) = fixed {
        let count = references.len() as u64;
        let (start, end) = if place.before {
            (place.offset.saturating_sub(program.page_size), place.offset)
        } else {
            (
                place.offset,
                count.min(place.offset.saturating_add(program.page_size)),
            )
        };
        let selected = references
            .get(start as usize..end as usize)
            .ok_or_else(|| Failure::stale_cursor("the requested occurrence is unavailable"))?;
        let paths = program
            .current_fields
            .as_deref()
            .ok_or_else(|| Failure::bad_request("the selected unit has no native projection"))?;
        let mut rows = Vec::with_capacity(selected.len());
        visit_occurrences(
            reader,
            program.unit,
            paths,
            &program.columns,
            options,
            selected,
            &[],
            |_, row, _| {
                rows.push(row);
                Ok(())
            },
        )?;
        let keep = row_range(&rows, None, tokens, place.before)?;
        let end = start + keep.end as u64;
        let start = start + keep.start as u64;
        let selected = &selected[keep.clone()];
        rows.truncate(keep.end);
        rows.drain(..keep.start);
        let previous = (start > 0)
            .then(|| page::beside(vec![json!(start)], paging, true, start))
            .transpose()?;
        let next = (end < count)
            .then(|| page::beside(vec![json!(end)], paging, false, end))
            .transpose()?;
        (
            PageRows {
                rows,
                offset: start,
                previous,
                next,
            },
            Some(selected.to_vec()),
            Default::default(),
            Some(count),
        )
    } else {
        let mut page = read_page(reader, program, place, paging)?;
        moved_note = moved_before(reader, program, place, paging, &read_position);
        polylogue_store::read::limit::ReadLimit::set_stage("attached rows");
        let mut hits = enrich(reader, program, &mut page.rows)?;
        let keep = row_range(&page.rows, Some(program), tokens, place.before)?;
        if keep.len() < page.rows.len() {
            page.offset += keep.start as u64;
            page.rows.truncate(keep.end);
            page.rows.drain(..keep.start);
            hits = hits
                .into_iter()
                .filter(|(i, _)| keep.contains(i))
                .map(|(i, hit)| (i - keep.start, hit))
                .collect();
            // The retained edge, not the fetched edge, resumes the query.
            if place.before {
                page.previous = Some(page::beside_row(
                    program,
                    &page.rows[0],
                    paging,
                    true,
                    page.offset,
                )?);
            } else {
                page.next = Some(page::beside_row(
                    program,
                    &page.rows[keep.len() - 1],
                    paging,
                    false,
                    page.offset + keep.len() as u64,
                )?);
            }
        }
        let references = if matches!(program.row_kind, RowKind::UnitRows { .. }) {
            page.rows
                .iter()
                .map(|row| polylogue_store::selection::row_reference(program, row))
                .collect::<Option<Vec<_>>>()
        } else {
            None
        };
        (page, references, hits, None)
    };
    let short_references = references
        .as_deref()
        .map(|references| short_references(reader, references))
        .transpose()?;
    let logical_sessions = if fixed.is_none()
        && program.unit == polylogue_query::ast::Unit::Sessions
        && program.shape == Shape::Rows
    {
        rows.iter()
            .map(|row| {
                program.session_rows.logical(row).ok_or_else(|| {
                    Failure::new(
                        polylogue_model::Code::Internal,
                        "a selected session has no physical/logical coordinate",
                    )
                })
            })
            .collect::<Result<Vec<_>, _>>()?
    } else {
        Vec::new()
    };
    if fixed.is_none() {
        for row in &mut rows {
            present(program, row)?;
        }
    }
    let rows: Vec<_> = rows
        .into_iter()
        .map(|row| match row {
            Value::Object(fields) => Ok(fields),
            _ => Err(Failure::new(
                polylogue_model::Code::Internal,
                "a query row is not a record",
            )),
        })
        .collect::<Result<_, _>>()?;
    let mut notes = program.notes.clone();
    notes.extend(moved_note);
    let mut incomplete = program.incomplete.clone();
    // What a search did not read explains rows, and leaves an answer
    // without any open.
    if let Some(unread) = unread_output(reader, program)? {
        if rows.is_empty() {
            incomplete.push(unread);
        } else {
            notes.push(unread);
        }
    }
    let mut unknown = std::collections::BTreeMap::new();
    if program.counts_near {
        unknown.insert("similar".into(), None);
    }
    Ok(QueryAnswer {
        logical_sessions,
        value: Answer::Rows(Box::new(Rows {
            read_as: program.read_as.clone(),
            read_position,
            unit: if program.shape == Shape::Matches {
                "matches".to_owned()
            } else {
                program.unit.name().to_owned()
            },
            shape: program.shape,
            columns: program.columns.clone(),
            rows,
            references,
            short_references,
            hits: hits
                .into_iter()
                .map(|(index, hit)| (index.to_string(), hit))
                .collect(),
            count,
            count_exact: None,
            offset,
            previous,
            next,
            ranked: program.ranked,
            notes,
            incomplete,
            resolved,
            definitions: program.definitions.clone(),
            unknown,
            why: None,
            emptied_by: Vec::new(),
        })),
        measure_notes: Vec::new(),
    })
}

/// The tool results whose whole output a search for words in tool output did
/// not read, where it could have been: in the session the query names, or
/// anywhere. A listing of sessions can cover others than the one it names.
pub(crate) fn unread_output(
    reader: &Reader<'_>,
    program: &Program,
) -> Result<Option<String>, Failure> {
    if !program.searches_output() {
        return Ok(None);
    }
    let named = match program.id_checks.as_slice() {
        [named]
            if program.unit != polylogue_query::ast::Unit::Sessions
                && super::execution::names_session(&program.query) =>
        {
            Some(named)
        }
        _ => None,
    };
    Ok(outputs_not_read(
        reader.unread_outputs(named)?,
        named.is_some(),
    ))
}

/// Says which tool results a search did not read whole.
pub(crate) fn outputs_not_read(
    unread: polylogue_store::read::UnreadOutputs,
    one_session: bool,
) -> Option<String> {
    let place = if one_session {
        "this session"
    } else {
        "the archive"
    };
    let one_or = |results: u64, one: &str, more: &str| match results {
        0 => None,
        1 => Some(format!("1 tool result in {place} {one}")),
        _ => Some(format!("{results} tool results in {place} {more}")),
    };
    let said: Vec<String> = [
        one_or(
            unread.absent,
            "names an output file the archive does not hold; a search reads only the part in the transcript",
            "name output files the archive does not hold; a search reads only the parts in the transcripts",
        ),
        one_or(
            unread.part,
            "has an output file of which a search reads only a part",
            "have output files of which a search reads only a part",
        ),
        one_or(
            unread.binary,
            "has an output file that is not text, which a search does not read",
            "have output files that are not text, which a search does not read",
        ),
    ]
    .into_iter()
    .flatten()
    .collect();
    (!said.is_empty()).then(|| said.join("; "))
}

/// A page read on from a cursor after the archive changed says so. Keys
/// continue the listing, so no row whose order values stayed is skipped or
/// repeated; a row whose values changed may have moved before the cursor,
/// where reading on cannot show it. A session listing names those rows:
/// the sessions whose rows or authored annotations changed since the first
/// page and now sort before it. A listing whose order values cannot change
/// says nothing. The note never fails the page: when the moved rows cannot
/// be read, it says only that rows may have moved.
fn moved_before(
    reader: &Reader<'_>,
    program: &Program,
    place: &page::Place,
    paging: &page::Paging<'_>,
    current: &crate::protocol::query::Position,
) -> Option<String> {
    let position = place.position.as_deref().filter(|_| !place.before)?;
    if program.order_fixed {
        return None;
    }
    let first = |key: &str| {
        paging
            .context
            .read_positions
            .get(key)
            .and_then(|value| value.parse::<i64>().ok())
    };
    let (index, authored) = (first("index")?, first("authored")?);
    let reached = |first: i64, now: u64| u64::try_from(first).is_ok_and(|first| first >= now);
    if reached(index, current.index) && reached(authored, current.authored) {
        return None;
    }
    let changed = "the archive changed since the first page";
    let unnamed = || {
        format!(
            "{changed}; a row whose order values changed since may have moved before this page, \
             where reading on does not show it"
        )
    };
    Some(
        match reader.moved_before(program, position, index, authored) {
            Ok(None) | Err(_) => unnamed(),
            Ok(Some(moved)) if moved.is_empty() => return None,
            Ok(Some(moved)) => {
                let ids: Vec<&str> = moved
                    .iter()
                    .filter_map(|row| row.get("id").and_then(Value::as_str))
                    .collect();
                format!(
                    "{changed}; {} {} changed since and now sort before this page, \
                 where reading on does not show {}: {}",
                    ids.len(),
                    if ids.len() == 1 {
                        "session"
                    } else {
                        "sessions"
                    },
                    if ids.len() == 1 { "it" } else { "them" },
                    ids.join(", ")
                )
            }
        },
    )
}

/// One page of rows with its place in the listing and the cursors of the
/// pages on either side.
struct PageRows {
    rows: Vec<Value>,
    /// The rows the listing showed before this page.
    offset: u64,
    previous: Option<String>,
    next: Option<String>,
}

/// Each row's reference as a person reads and types it: a session's short
/// reference, read for the page's sessions together, and any other row's
/// reference whole.
fn short_references(
    reader: &Reader<'_>,
    references: &[polylogue_model::Reference],
) -> Result<Vec<String>, Failure> {
    let sessions: Vec<polylogue_model::SessionId> = references
        .iter()
        .filter_map(|reference| match reference {
            polylogue_model::Reference::Session(session) => Some(session.clone()),
            _ => None,
        })
        .collect();
    let mut short = reader.short_session_references(&sessions)?.into_iter();
    Ok(references
        .iter()
        .map(|reference| match reference {
            polylogue_model::Reference::Session(_) => short
                .next()
                .expect("one short reference for each session asked"),
            other => other.to_string(),
        })
        .collect())
}

/// A page read back from a later one ends where that page began, so paging
/// back and forth shows the same pages while the archive stands still; no
/// caller keeps the cursors it has passed.
fn read_page(
    reader: &Reader<'_>,
    program: &Program,
    place: &page::Place,
    paging: &page::Paging<'_>,
) -> Result<PageRows, Failure> {
    let (page, offset, more_before) = match (&place.position, place.before) {
        (Some(position), true) => {
            let page = reader.query_page_before(program, position)?;
            let offset = if page.more {
                place.offset.saturating_sub(page.rows.len() as u64)
            } else {
                0
            };
            let more_before = page.more;
            // The row this page was read back from follows it.
            (
                polylogue_store::query::execute::QueryPage { more: true, ..page },
                offset,
                more_before,
            )
        }
        (position, _) => (
            reader.query_page_at(program, position.as_deref(), Some(place.offset))?,
            place.offset,
            position.is_some(),
        ),
    };
    let shown = page.rows.len() as u64;
    let previous = match page.rows.first() {
        Some(first) if more_before => Some(page::beside_row(program, first, paging, true, offset)?),
        _ => None,
    };
    let next = match page.rows.last() {
        Some(last) if page.more => Some(page::beside_row(
            program,
            last,
            paging,
            false,
            offset + shown,
        )?),
        _ => None,
    };
    Ok(PageRows {
        rows: page.rows,
        offset,
        previous,
        next,
    })
}

/// What one read transaction read: the index instance and the
/// counters, scoped to the current index.
pub(crate) fn read_position(
    reader: &Reader<'_>,
) -> Result<crate::protocol::query::Position, Failure> {
    // Keep the numeric snapshot separate from the change cursor. Only
    // the latter proves the authored prefix across a restore.
    let checkpoint = reader.feed_position()?;
    let cursor = checkpoint.to_string();
    let position = checkpoint.read;
    let counter = |value: i64| {
        u64::try_from(value).map_err(|error| {
            Failure::new(
                polylogue_model::Code::Store,
                format!("negative change counter {value}: {error}"),
            )
        })
    };
    Ok(crate::protocol::query::Position {
        cursor,
        index: counter(position.index)?,
        inputs: counter(position.inputs)?,
        authored: counter(position.authored)?,
        queries: counter(position.queries)?,
        search: reader.search_position()?,
        index_instance: position.index_instance,
    })
}

use polylogue_store::query::execute::{enrich, present, why};

#[cfg(test)]
mod tests;

/// Compile with the same archive settings and calling session as execution.
pub fn explain(
    reader: &Reader<'_>,
    ask: QueryRequest<'_>,
) -> Result<polylogue_store::query::explain::Explanation, Failure> {
    let options = execution_options(reader, &ask, uuid::Uuid::now_v7().as_u128() as u64)?;
    let bindings = reader.selection_definitions(ask.text, &options.origins)?;
    polylogue_store::query::explain::query(ask.text, &bindings, &options).map_err(Failure::from)
}
