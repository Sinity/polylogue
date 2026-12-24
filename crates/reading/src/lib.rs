//! Reads stored sessions and records as pages and streams.
mod error;
pub mod execution;
pub mod operation;
use command_surface::Deadline;
pub use error::Error;
use operation::Context;
use polylogue_model::Reason;
use polylogue_model::bundle::{BundleSelection, ReadSnapshot};
use polylogue_model::{MessageId, Reference, missing::Missing, read::*};
use polylogue_render::pager::{Frame, PageBuilder, PageError, PagerPush};
use polylogue_store::{Reader, WriterSender, selection::NearFn};
use polylogue_store::{
    selection::{FixedSelection, PreparedSelection, ReadInput},
    writer::HistorySlot,
};
use query_language::cursor::OrderPosition;
pub use session::FIGURE_STEPS;
use std::{collections::BTreeMap, io::Write, ops::ControlFlow, sync::Arc};

mod attachment_facts;
mod authored;
mod blobs;
mod documents;
mod layout_facts;
mod links;
mod live;
mod object;
mod output;
mod records;
mod rows;
mod saved_query;
mod session;
mod trace;

/// A caller's start, resolved once against its authenticated read.
#[derive(Debug, Clone, Default)]
pub enum ReadStart {
    #[default]
    Beginning,
    Seen,
    Bound(Box<SessionRead>),
}
impl ReadStart {
    pub fn uses_seen(&self) -> bool {
        match self {
            Self::Beginning => false,
            Self::Seen => true,
            Self::Bound(bound) => bound.from_seen,
        }
    }
}

/// One read: what it reads (the target, or the fixed rows a line resolved),
/// how (the options the caller wrote), where it starts, and how it is
/// delivered and paged.
#[derive(Debug, Clone)]
pub struct ReadRequest {
    pub target: String,
    pub references: Option<Vec<polylogue_model::Reference>>,
    /// The accepted population used by compact ready calls for fixed rows.
    pub fixed_run: Option<FixedRun>,
    /// The question behind an accepted empty population, when recorded.
    pub accepted_question: Option<polylogue_model::query_objects::RerunBinding>,
    pub options: ReadOptions,
    pub start: ReadStart,
    pub delivery: ReadDelivery,
    pub format: Format,
    pub budget: ReadBudget,
    pub cursor: Option<String>,
    /// The alternates the reading renders, resolved once by
    /// [`with_alternates`]; empty before.
    pub alternates: Vec<String>,
}
/// The accepted population's continuation address and presentation identity.
#[derive(Debug, Clone)]
pub struct FixedRun {
    pub id: polylogue_model::RunId,
    pub identity: query_language::identity::QueryId,
}

impl ReadRequest {
    /// A result address selects its stored rows. Only the name can move,
    /// and the plan already resolved it on the reader that visits those rows.
    fn pinned_result(&self, selection: &BundleSelection) -> Option<ReadRequest> {
        let [written @ Reference::Result { .. }] = self.references.as_deref()? else {
            return None;
        };
        let BundleSelection::Fixed { references, .. } = selection else {
            return None;
        };
        let [reference @ Reference::Result { .. }] = references.as_slice() else {
            return None;
        };
        if reference == written {
            return None;
        }
        let mut pinned = self.clone();
        pinned.target = reference.selection_text();
        pinned.references = Some(vec![reference.clone()]);
        Some(pinned)
    }

    fn row_digest(&self) -> String {
        match &self.fixed_run {
            Some(run) => options_digest(&(&self.options, self.format, &run.id)),
            None => options_digest(&(&self.options, self.format, &self.references)),
        }
    }

    /// The first page of `target` read with `options`, as JSON; `--from
    /// seen` starts where this reader stopped.
    pub fn new(target: impl Into<String>, options: ReadOptions) -> Self {
        Self {
            start: if options.from.as_deref() == Some("seen") {
                ReadStart::Seen
            } else {
                ReadStart::Beginning
            },
            target: target.into(),
            references: None,
            fixed_run: None,
            accepted_question: None,
            options,
            delivery: ReadDelivery::Page,
            format: Format::Json,
            budget: ReadBudget::Default,
            cursor: None,
            alternates: Vec::new(),
        }
    }
}
/// Resolve the authenticated session start before accepting a page or stream.
/// Composition captures logical parts' marks against this same pinned reader.
pub fn resolve_start(
    reader: &Reader<'_>,
    operation: &Context,
    request: &mut ReadRequest,
) -> Result<(), Error> {
    let from_seen = request.start.uses_seen();
    if from_seen && !request.options.view.takes_message_range() {
        return Err(Reason::FromSeenNeedsContentView {}.into());
    }
    if let Some(cursor) = &request.cursor {
        let opened = PageCursor::open(cursor, &cursor_seal(reader)?).map_err(cursor_failure)?;
        if let Some(bound) = opened.session_read {
            if bound.from_seen != from_seen {
                return Err(Error::invalid_query(
                    "the cursor belongs to another read start",
                ));
            }
            request.start = ReadStart::Bound(Box::new(bound));
            return Ok(());
        }
        if from_seen {
            return Err(Error::invalid_query(
                "the cursor has no accepted seen start",
            ));
        }
    }
    // Fixed populations retain their grains and order. Their joined display
    // question is not a single session or message selector.
    if request
        .references
        .as_ref()
        .is_some_and(|references| references.len() != 1)
    {
        return if from_seen {
            Err(Reason::FromSeenNeedsOneSession {}.into())
        } else {
            Ok(())
        };
    }
    if (request.target.starts_with("session:") || request.target.starts_with("root:"))
        && let Some(scope) = session::scope(reader, &request.target)?
    {
        let logical = scope.logical && !request.options.physical;
        let after = if from_seen && !logical {
            let target = polylogue_model::Reference::Session(scope.session.clone());
            let mut marks = reader.seen_marks(
                &operation.invocation().authorship.author.to_string(),
                std::slice::from_ref(&target),
            )?;
            if marks.len() > 1 {
                return Err(Error::conflict(format!(
                    "multiple current seen marks for {target}"
                )));
            }
            marks.pop().and_then(|mark| mark.item)
        } else {
            None
        };
        request.start = ReadStart::Bound(Box::new(SessionRead {
            from_seen,
            after,
            ..SessionRead::beginning(scope.session, logical)
        }));
    } else if from_seen {
        return Err(Reason::FromSeenNeedsOneSession {}.into());
    }
    Ok(())
}

pub trait ReadServices {
    fn assess_method(
        &self,
        _reader: &Reader<'_>,
        _operation: &Arc<Context>,
        method: &polylogue_model::annotation::values::Method,
    ) -> Result<MethodAssessment, Error> {
        Ok(MethodAssessment::new(
            method
                .conditions
                .iter()
                .map(|condition| {
                    (
                        condition.name.clone(),
                        ClaimCheck::Unknown {
                            reason: "method evaluation unavailable".into(),
                        },
                    )
                })
                .collect(),
        ))
    }
    fn check_claim(
        &self,
        _reader: &Reader<'_>,
        _operation: &Arc<Context>,
        _check: &polylogue_model::annotation::values::Check,
    ) -> ClaimCheck {
        ClaimCheck::Unknown {
            reason: "check evaluation unavailable".into(),
        }
    }
    fn requests(&self) -> &polylogue_model::user::RequestMetadata;
    /// What this reader's snapshot is missing.
    fn missing(&self, reader: &Reader<'_>) -> polylogue_store::Result<Vec<Missing>>;
    /// CompileInput options for `target` with this archive's ranking.
    fn compiled<T>(
        &self,
        reader: &Reader<'_>,
        operation: &Arc<Context>,
        target: &str,
        run: impl FnOnce(CompileInput<'_>) -> Result<T, Error>,
    ) -> Result<T, Error>;
    fn continuation(
        &self,
        request: &ReadRequest,
        cursor: Option<String>,
        operation: &Context,
        deadline: Deadline,
    ) -> Result<ReadyCall, Error>;
    fn attachment_call(
        &self,
        reader: &Reader<'_>,
        at: &AttachmentPlace,
    ) -> Result<ReadyCall, Error>;
    fn writer(&self) -> Option<WriterSender>;
}
pub struct CompileInput<'a> {
    pub options: polylogue_store::query::Options,
    pub ranking_identity: Option<String>,
    pub near: &'a NearFn<'a>,
}
pub struct AttachmentPlace {
    pub message: MessageId,
    pub block: usize,
    pub attachment: usize,
    pub input: Option<String>,
    pub binding: String,
    pub blob: Option<polylogue_model::BlobHash>,
}

/// The read with the alternates it renders resolved once: the one the
/// caller names (`none` for the originals), else those its cursor's first
/// page rendered, else the `reading.alternates` setting.
pub fn with_alternates(
    reader: &Reader<'_>,
    services: &impl ReadServices,
    mut request: ReadRequest,
) -> Result<ReadRequest, Error> {
    let named = request.options.alternate.as_deref();
    if request.options.view == View::Trace {
        if !trace_accepts_alternate(&request.options) {
            return Err(Reason::TraceTakesNoAlternates {}.into());
        }
        request.alternates.clear();
        return Ok(request);
    }
    request.alternates = match (named, &request.cursor) {
        (Some("none"), _) => Vec::new(),
        (Some(alternate), _) => vec![alternate.to_owned()],
        (None, Some(text)) => {
            PageCursor::open(text, &cursor_seal(reader)?)
                .map_err(cursor_failure)?
                .alternates
        }
        (None, None) => reader
            .settings_snapshot(services.requests().machine())?
            .reading_alternates()
            .map_err(Error::conflict)?
            .to_vec(),
    };
    Ok(request)
}

/// Stops a read whose client has gone, whose deadline has passed or whose
/// access scope has changed. SQLite steps are interrupted by the store;
/// this covers the work between them.
pub(crate) fn still_wanted(reader: &Reader<'_>) -> Result<(), Error> {
    reader.check()?;
    if let Some(limit) = polylogue_store::read::limit::ReadLimit::current() {
        limit.check()?;
    }
    Ok(())
}

/// The format, page limits and options digest a continuation cursor of a
/// session or links page must match.
fn page_terms(request: &ReadRequest) -> (Format, PageBudget, String) {
    let format = request.format;
    let limits = PageBudget::default().with_tokens(request.budget);
    let digest = options_digest(&(&request.options, format));
    (format, limits, digest)
}

fn cursor_seal(reader: &polylogue_store::Reader<'_>) -> Result<CursorSeal, Error> {
    Ok(CursorSeal {
        key: reader.cursor_key()?,
        index_instance: reader.read_position()?.index_instance,
    })
}

/// A cursor from before an index rebuild or an update is `stale_cursor`; a broken one, or
/// one of another reading, is `invalid_query` (docs/query.md, Paging).
fn cursor_failure(error: CursorError) -> Error {
    match error {
        CursorError::Stale => {
            Error::stale_cursor("the index was rebuilt since this page was issued")
        }
        CursorError::EarlierBuild => {
            Error::stale_cursor("Polylogue was updated since this page was issued")
        }
        CursorError::Invalid | CursorError::OtherReading(_) => {
            Error::InvalidQuery(error.to_string())
        }
    }
}

/// The order values of each row a page visited, by the row's number on
/// that page, so a cursor names its row by key.
#[derive(Default)]
struct RowKeys {
    keys: BTreeMap<u64, OrderPosition>,
}

/// The resolved reading of a row-path request.
struct ResolvedRead {
    options: ReadOptions,
    alternates: Vec<String>,
    format: Format,
    budget: Option<PageBudget>,
    target: String,
    references: Option<Vec<polylogue_model::Reference>>,
    accepted_question: Option<polylogue_model::query_objects::RerunBinding>,
    fixed_identity: Option<query_language::identity::QueryId>,
}

fn reading(request: &ReadRequest) -> Result<(ResolvedRead, Option<&str>), Error> {
    let ReadRequest {
        target,
        options,
        delivery,
        format,
        budget,
        cursor,
        ..
    } = request;
    options.validate().map_err(Error::Layout)?;
    if options.with_vectors && *delivery != ReadDelivery::Bundle {
        return Err(Error::invalid_query(
            "--with-vectors needs a directory bundle",
        ));
    }
    let format = *format;
    let budget = if *delivery == ReadDelivery::Page {
        Some(PageBudget::default().with_tokens(*budget))
    } else {
        None
    };
    if cursor.is_some() && budget.is_none() {
        return Err(Reason::StreamHasNoContinuation {}.into());
    }
    Ok((
        ResolvedRead {
            fixed_identity: request.fixed_run.as_ref().map(|run| run.identity),
            references: request.references.clone(),
            accepted_question: request.accepted_question.clone(),
            options: options.clone(),
            alternates: request.alternates.clone(),
            format,
            budget,
            target: target.clone(),
        },
        cursor.as_deref(),
    ))
}

/// Exact accepted positions can be presented without an executable program.
#[derive(Clone, Copy)]
enum ReadSelection<'a> {
    Query {
        selection: &'a PreparedSelection<'a>,
        options: &'a polylogue_store::query::Options,
        ranking_identity: Option<&'a str>,
    },
    Fixed(&'a FixedSelection<'a>),
}

impl ReadSelection<'_> {
    fn bundled(&self, references: Option<&[Reference]>) -> Result<BundleSelection, Error> {
        let fixed = match self {
            Self::Fixed(selection) => selection.references(),
            Self::Query { selection, .. } => {
                let Some([Reference::Result { row, .. }]) = references else {
                    return Ok(BundleSelection::Query {
                        query: polylogue_model::BlobHash(selection.query_id().0),
                    });
                };
                let query_language::ast::Source::Result { reference, .. } =
                    &selection.plan().bound_query().query().source
                else {
                    return Err(Error::internal("the accepted result has no bound source"));
                };
                let id = reference
                    .strip_prefix("result:")
                    .ok_or_else(|| Error::internal("the bound result has no identity"))?;
                vec![Reference::Result {
                    id: id.to_owned(),
                    row: *row,
                }]
            }
        };
        if fixed.is_empty() {
            return Ok(BundleSelection::Empty {
                query: polylogue_model::BlobHash(self.query_id().0),
            });
        }
        BundleSelection::fixed(fixed).map_err(Error::internal)
    }

    fn query(&self) -> Option<&PreparedSelection<'_>> {
        match self {
            Self::Query { selection, .. } => Some(selection),
            Self::Fixed(_) => None,
        }
    }

    fn question(&self) -> Option<&polylogue_store::selection::Plan> {
        match self {
            Self::Query { selection, .. } => Some(selection.plan()),
            Self::Fixed(_) => None,
        }
    }

    fn query_id(&self) -> query_language::identity::QueryId {
        match self {
            Self::Query { selection, .. } => selection.query_id(),
            Self::Fixed(selection) => selection.query_id(),
        }
    }

    fn direct_target(&self) -> Option<&ReadTarget> {
        match self {
            Self::Fixed(selection) => selection.direct_target(),
            Self::Query { .. } => None,
        }
    }

    fn clock(&self) -> &query_language::time::Clock {
        match self {
            Self::Query { selection, .. } => &selection.cursor_context().clock,
            Self::Fixed(selection) => selection.clock(),
        }
    }

    fn contains(
        &self,
        reader: &Reader<'_>,
        reference: &polylogue_model::Reference,
        near: Option<&NearFn<'_>>,
    ) -> Result<bool, Error> {
        match self {
            Self::Query { selection, .. } => reader.selection_contains(selection, reference, near),
            Self::Fixed(selection) => reader.fixed_selection_contains(selection, reference),
        }
        .map_err(Error::from)
    }

    fn visit(
        &self,
        reader: &Reader<'_>,
        from: polylogue_store::read::VisitFrom<&OrderPosition>,
        near: Option<&NearFn<'_>>,
        visit: impl FnMut(polylogue_store::selection::SelectionRow) -> Result<ControlFlow<()>, Error>,
    ) -> Result<(), Error> {
        match self {
            Self::Query { selection, .. } => reader.visit_selection(selection, from, near, visit),
            Self::Fixed(selection) => reader.visit_fixed_selection(selection, from, visit),
        }
    }
}

/// A reading's target as compiled against the reader: the selection the
/// reading visits, and what its run record is built from.
struct CompiledTarget<'a> {
    selection: &'a ReadSelection<'a>,
    history: Option<&'a saved_query::SavedQuery>,
}

impl CompiledTarget<'_> {
    fn page_version(&self) -> Result<polylogue_model::BlobHash, Error> {
        // History already includes the bound query ID. Other queries over
        // kept rows must name their result bindings even if the new
        // population has exactly the same row keys as the old one.
        if let Some(history) = self.history {
            return history.version();
        }
        if self
            .selection
            .question()
            .is_none_or(|plan| plan.bindings().saved_results.is_empty())
        {
            return Ok(PageCursor::version(&[]));
        }
        Ok(polylogue_model::BlobHash(self.selection.query_id().0))
    }
}

fn prepared<T>(
    reader: &Reader<'_>,
    services: &impl ReadServices,
    operation: &Arc<Context>,
    reading: &ResolvedRead,
    run: impl FnOnce(
        &CompiledTarget<'_>,
        ReadSnapshot,
        ReadHeader,
        Option<&NearFn<'_>>,
    ) -> Result<T, Error>,
) -> Result<T, Error> {
    polylogue_store::read::limit::ReadLimit::set_stage("read preparation");
    if let (Some(identity), Some(references)) = (reading.fixed_identity, &reading.references) {
        let selection = reader.prepare_bound_population(references, identity, &operation.clock)?;
        return present(
            reader,
            services,
            operation,
            reading,
            ReadSelection::Fixed(&selection),
            None,
            run,
        );
    }
    services.compiled(reader, operation, &reading.target, |compile| {
        let mut input = match reading.references.as_deref() {
            Some(references) if references.len() != 1 => {
                ReadInput::Address(reader.prepare_fixed_selection(
                    &reading.target,
                    references,
                    &compile.options,
                    reading.accepted_question.as_ref(),
                )?)
            }
            Some([reference @ Reference::Result { .. }]) => ReadInput::Query(Box::new(
                reader.prepare_query_selection(&reference.selection_text(), &compile.options)?,
            )),
            _ => reader.prepare_read(&reading.target, &compile.options)?,
        };
        let (selection, similarity) = match &mut input {
            ReadInput::Address(fixed) => (ReadSelection::Fixed(fixed), None),
            ReadInput::Query(query) => {
                let similarity = query.ranking(reader, Some(compile.near))?;
                (
                    ReadSelection::Query {
                        selection: query,
                        options: &compile.options,
                        ranking_identity: compile.ranking_identity.as_deref(),
                    },
                    similarity,
                )
            }
        };
        let near = |_: &str| {
            similarity.clone().ok_or_else(|| {
                polylogue_store::StoreError::from(polylogue_model::Reason::EmbeddingsOff {})
            })
        };
        present(
            reader,
            services,
            operation,
            reading,
            selection,
            Some(&near),
            run,
        )
    })
}

fn present<T>(
    reader: &Reader<'_>,
    services: &impl ReadServices,
    operation: &Context,
    reading: &ResolvedRead,
    selection: ReadSelection<'_>,
    near: Option<&NearFn<'_>>,
    run: impl FnOnce(
        &CompiledTarget<'_>,
        ReadSnapshot,
        ReadHeader,
        Option<&NearFn<'_>>,
    ) -> Result<T, Error>,
) -> Result<T, Error> {
    let program = selection.query().map(PreparedSelection::program);
    let question = reading.target.clone();
    let snapshot = ReadSnapshot {
        selection: selection.bundled(reading.references.as_deref())?,
        selector: question.clone(),
        execution: None,
        ran_at: operation.invocation().at,
        read_position: reader.read_position()?,
        missing: services.missing(reader)?,
        enabled_alternates: reading.alternates.clone(),
        author: operation.invocation().authorship.author.clone(),
        notes: program.map_or_else(Vec::new, |program| program.notes.clone()),
        incomplete: program.map_or_else(Vec::new, |program| program.incomplete.clone()),
    };
    let figures = match selection.direct_target() {
        Some(ReadTarget::Session(id)) => session::figures(reader, id, &reading.options, operation)?,
        Some(_) => Vec::new(),
        // A query's reading says how many rows the query has when a
        // listing has counted them at this position; it never counts.
        None => vec![Figure {
            name: "rows".into(),
            value: program
                .map(|program| reader.counted_query(program))
                .transpose()?
                .flatten()
                .map_or(
                    ValueState::Unknown {
                        reason: Some("not counted".into()),
                    },
                    |count| ValueState::known(count.into()),
                ),
            unit: None,
        }],
    };
    let target = match &snapshot.selection {
        BundleSelection::Query { query } | BundleSelection::Empty { query } => {
            format!("query:{query}")
        }
        BundleSelection::Fixed { references, .. } => match references.as_slice() {
            [reference] => reference.to_string(),
            _ => question.clone(),
        },
    };
    let (title, mut kind) = match selection.direct_target() {
        Some(ReadTarget::Session(id)) => session::title_and_kind(reader, id)?,
        Some(target) => (
            ValueState::NotApplicable,
            HeaderKind::Record {
                record_type: target.reference().kind().as_str().into(),
            },
        ),
        // The question in words: as written, or for a reading opened by
        // a query's reference alone, the text that reference stands for.
        None => (
            ValueState::NotApplicable,
            HeaderKind::Query {
                query: selection
                    .question()
                    .filter(|plan| plan.saved_source().is_some())
                    .map_or(question, |plan| plan.expanded_text().to_owned()),
            },
        ),
    };
    let history = saved_query::prepare(reader, &selection, operation)?;
    if let Some(saved) = &history {
        kind = HeaderKind::SavedQuery(Box::new(saved.header.clone()));
    }
    let header = ReadHeader {
        target,
        view: reading.options.view,
        title,
        kind,
        figures,
        zone: Some(operation.clock.day.zone_name().to_owned()),
        snapshot: None,
        options: None,
    };
    polylogue_store::read::limit::ReadLimit::set_stage("read records");
    run(
        &CompiledTarget {
            selection: &selection,
            history: history.as_ref(),
        },
        snapshot,
        header,
        near,
    )
}

#[allow(clippy::large_enum_variant)] // Move an owned item directly to the receiving sink.
enum Emission<'a> {
    Record(
        &'a ReadRecord,
        Option<&'a polylogue_store::assets::AttachmentExport>,
    ),
    Item(SelectionLocator, u64, ReadItem),
}
type EmitRecord<'a> = dyn FnMut(Emission<'_>) -> Result<bool, Error> + 'a;

/// Whether an item of a row's reading is in the selection. `session_messages`
/// holds the messages of the row's session once the first item asked: a
/// session's parents are the same for every message of it, so they are read
/// once for the row, not once for each message.
fn selected_source<'reader, 'pool>(
    reader: &'reader Reader<'pool>,
    selection: &ReadSelection<'_>,
    target: Option<&ReadTarget>,
    options: &ReadOptions,
    near: Option<&polylogue_store::selection::NearFn<'_>>,
    session_messages: &std::cell::OnceCell<polylogue_store::read::MessageSelection<'reader, 'pool>>,
    source: &Source,
) -> Result<bool, Error> {
    if let (Some(ReadTarget::Session(session)), Some(message)) = (target, &source.message) {
        let messages = match session_messages.get() {
            Some(messages) => messages,
            None => {
                let messages = reader.select_messages(session, options.inherited())?;
                session_messages.get_or_init(|| messages)
            }
        };
        // Whether it is there, not where: its place costs a count of the
        // messages before it.
        return Ok(messages.message_key(message)?.is_some());
    }
    let reference =
        polylogue_model::Reference::parse(&source.reference).map_err(Error::not_yet_available)?;
    selection.contains(reader, &reference, near)
}

struct Rendering<'a> {
    assess_method:
        &'a dyn Fn(&polylogue_model::annotation::values::Method) -> Result<MethodAssessment, Error>,
    check_claim: &'a dyn Fn(&polylogue_model::annotation::values::Check) -> ClaimCheck,
    alternates: &'a [String],
    at: polylogue_model::Timestamp,
    target: &'a str,
    options: &'a ReadOptions,
    near: Option<&'a polylogue_store::selection::NearFn<'a>>,
    ready_attachment: &'a attachment_facts::ReadyAttachment<'a>,
    page: bool,
    object_facts: Option<&'a LayoutFacts>,
    history_seed: Option<polylogue_model::BlobHash>,
}

/// A paged read has a budget; only page delivery sets one.
fn require_page_delivery(reading: &ResolvedRead) -> Result<(), Error> {
    if reading.budget.is_none() {
        return Err(Reason::PagedReadNeedsPageDelivery {}.into());
    }
    Ok(())
}

/// Commit the traced query and its completed presentation together.
fn record_compiled(
    reader: &Reader<'_>,
    services: &impl ReadServices,
    operation: &Arc<crate::operation::Context>,
    request: &ReadRequest,
    reading: &ResolvedRead,
    compiled: &CompiledTarget<'_>,
    history: Option<polylogue_store::writer::HistorySlot>,
) -> Result<(), Error> {
    use polylogue_model::query_objects::{QueryRunOutcome, RunOutcome};
    let Some(history) = history else {
        return Ok(());
    };
    if let ReadSelection::Fixed(fixed) = compiled.selection {
        return record_fixed(
            reader,
            services,
            operation,
            history,
            FixedRun {
                id: operation::new_run_id(),
                identity: fixed.query_id(),
            },
            fixed.references(),
            None,
        );
    }
    let (object, run) = compiled_run(reader, operation, request, reading, compiled)?;
    let outcome = QueryRunOutcome {
        run: run.id.clone(),
        binding_hash: run.binding_hash().map_err(Error::internal)?,
        run_hash: run.record_hash().map_err(Error::internal)?,
        at: services.requests().now(),
        outcome: RunOutcome::Ok,
        count: None,
        exact: false,
        next: None,
    };
    history
        .record(Some(object), run, outcome)
        .map_err(Error::from)
}

fn compiled_run(
    reader: &Reader<'_>,
    operation: &Arc<Context>,
    request: &ReadRequest,
    reading: &ResolvedRead,
    compiled: &CompiledTarget<'_>,
) -> Result<
    (
        polylogue_model::query_objects::QueryObject,
        polylogue_model::query_objects::QueryRun,
    ),
    Error,
> {
    use polylogue_model::query_objects::{ExecutionPresentation, QueryRun, RunBinding};
    let ReadRequest { delivery, .. } = request;
    let ReadSelection::Query {
        selection,
        options,
        ranking_identity,
    } = *compiled.selection
    else {
        return Err(Error::internal(
            "an accepted population cannot record a query execution",
        ));
    };
    let object = selection.query_object()?;
    let query_options = polylogue_store::query::execute::options_snapshot(
        options,
        false,
        ranking_identity.map(str::to_owned),
    )?;
    let accepted = operation
        .invocation()
        .accepted_request()
        .map(serde_json::to_value)
        .transpose()
        .map_err(Error::internal)?;
    let mut binding = selection.execution_binding(
        query_options,
        ExecutionPresentation::Read {
            options: Box::new(reading.options.clone()),
            delivery: *delivery,
            format: reading.format,
            page_budget: reading.budget,
        },
        accepted,
    )?;
    binding
        .replay
        .context
        .versions
        .extend(operation.cursor_versions());
    let run = QueryRun {
        id: crate::operation::new_run_id(),
        query_id: Some(selection.query_id()),
        at: operation.invocation().at,
        read_position: reader.read_position()?,
        machine: operation.invocation().machine.clone(),
        authorship: operation.invocation().authorship.clone(),
        binding: RunBinding::Original {
            execution: Box::new(binding),
        },
    };
    Ok((object, run))
}

/// A read execution acknowledges its inputs before producing its records.
fn record_read<T>(
    reader: &Reader<'_>,
    services: &impl ReadServices,
    operation: &Arc<Context>,
    request: &ReadRequest,
    reading: &ResolvedRead,
    compiled: &CompiledTarget<'_>,
    execute: impl FnOnce() -> Result<execution::InvocationResult<T>, Error>,
) -> Result<T, Error> {
    let writer = services
        .writer()
        .ok_or_else(|| Error::not_yet_available("the read's run record is unavailable"))?;
    let (object, run) = compiled_run(reader, operation, request, reading, compiled)?;
    let hash = run.binding_hash().map_err(Error::internal)?;
    execution::record(
        &writer,
        operation.invocation().parent_lifetime(),
        Some(object),
        run,
        hash,
        || services.requests().now(),
        execute,
    )
}

fn record_stream(
    reader: &Reader<'_>,
    services: &impl ReadServices,
    operation: &Arc<Context>,
    request: &ReadRequest,
    reading: &ResolvedRead,
    compiled: &CompiledTarget<'_>,
    execute: impl FnOnce() -> Result<ReadFooter, Error>,
) -> Result<ReadFooter, Error> {
    record_read(
        reader,
        services,
        operation,
        request,
        reading,
        compiled,
        || {
            let footer = execute()?;
            Ok(execution::InvocationResult {
                next: footer.next.clone(),
                value: footer,
                count: None,
                exact: false,
            })
        },
    )
}

fn addressed_source(scope: &session::Scope) -> polylogue_model::Reference {
    match scope.range.as_ref() {
        None => polylogue_model::Reference::Session(scope.session.clone()),
        Some((first, last)) if first == last => polylogue_model::Reference::Message(first.clone()),
        Some((first, last)) => polylogue_model::Reference::MessageRange {
            first: first.clone(),
            last: last.clone(),
        },
    }
}

fn addressed_snapshot(
    reader: &Reader<'_>,
    services: &impl ReadServices,
    request: &ReadRequest,
    operation: &Context,
    source: Reference,
) -> Result<ReadSnapshot, Error> {
    Ok(ReadSnapshot {
        selection: BundleSelection::fixed(vec![source]).map_err(Error::internal)?,
        selector: request.target.clone(),
        execution: None,
        ran_at: operation.invocation().at,
        read_position: reader.read_position()?,
        missing: services.missing(reader)?,
        enabled_alternates: request.alternates.clone(),
        author: operation.invocation().authorship.author.clone(),
        notes: Vec::new(),
        incomplete: Vec::new(),
    })
}

/// Record only the source that supplied a direct read. A completed page
/// already proved this address at this cut and needs no query preparation.
fn record_addressed_page(
    reader: &Reader<'_>,
    services: &impl ReadServices,
    operation: &Context,
    reference: Reference,
    history: Option<HistorySlot>,
) -> Result<(), Error> {
    let Some(history) = history else {
        return Ok(());
    };
    let references = vec![reference];
    let fixed = FixedRun {
        id: operation::new_run_id(),
        identity: polylogue_model::query_objects::FixedReadPopulation::identity(&references)
            .map_err(Error::internal)?,
    };
    record_fixed(
        reader, services, operation, history, fixed, references, None,
    )
}

fn record_fixed(
    reader: &Reader<'_>,
    services: &impl ReadServices,
    operation: &Context,
    slot: HistorySlot,
    fixed: FixedRun,
    references: Vec<Reference>,
    next: Option<ReadyCall>,
) -> Result<(), Error> {
    use polylogue_model::query_objects::{
        FixedReadPopulation, QueryRun, QueryRunOutcome, RunBinding, RunOutcome,
    };
    let invocation = operation.invocation();
    let run = QueryRun {
        id: fixed.id.clone(),
        query_id: None,
        at: invocation.at,
        read_position: reader.read_position()?,
        machine: invocation.machine.clone(),
        authorship: invocation.authorship.clone(),
        binding: RunBinding::FixedRead {
            population: FixedReadPopulation {
                identity: fixed.identity,
                references,
            },
        },
    };
    let outcome = QueryRunOutcome {
        run: fixed.id,
        binding_hash: run.binding_hash().map_err(Error::internal)?,
        run_hash: run.record_hash().map_err(Error::internal)?,
        at: services.requests().now(),
        outcome: RunOutcome::Ok,
        count: None,
        exact: false,
        next,
    };
    reader.scope_token().check()?;
    slot.record(None, run, outcome)?;
    reader.scope_token().check()?;
    Ok(())
}

/// A reading's seed is its target's, so a sampled or shuffled reading
/// keeps its order across pages. `ReadServices::compiled` implementations
/// compile with this seed.
pub fn seed(target: &str) -> u64 {
    u64::from_le_bytes(
        blake3::hash(target.as_bytes()).as_bytes()[..8]
            .try_into()
            .expect("eight bytes"),
    )
}

/// The deadline the caller asked for, carried to every continuation.
fn deadline(operation: &crate::operation::Context) -> command_surface::Deadline {
    operation
        .invocation()
        .accepted_request()
        .map_or(command_surface::Deadline::Default, |request| {
            request.deadline
        })
}

fn next_call(
    services: &impl ReadServices,
    request: &ReadRequest,
    cursor: String,
    operation: &Context,
) -> Result<ReadyCall, Error> {
    services.continuation(request, Some(cursor), operation, deadline(operation))
}

pub fn is_object_read(request: &ReadRequest) -> bool {
    object::target(request).is_some()
}

/// Resolve against the accepted query clock before sealing a page cursor. Ready
/// calls carry the absolute instant, so a relative time cannot drift on replay.
/// A word that names a message is refused with the line that selects it: the
/// selection, not `--at`, names the message a context is read at.
fn resolve_at<'a>(
    request: &'a ReadRequest,
    operation: &Context,
) -> Result<std::borrow::Cow<'a, ReadRequest>, Error> {
    let text = match request.options.at.as_ref() {
        Some(ReadAt::TimeExpression(text)) => text.clone(),
        Some(ReadAt::Time(at)) => at.to_string(),
        _ => return Ok(std::borrow::Cow::Borrowed(request)),
    };
    let resolved = query_language::time::resolve(&text, &operation.clock).map_err(|error| {
        match MessageId::parse(&text) {
            Ok(message) => Error::from(Reason::AtNamesAMessage {
                message: message.to_string(),
                line: message_line(&message, request.options.view),
            }),
            Err(_) => Reason::BadTime {
                text: text.clone(),
                problem: error.to_string(),
            }
            .into(),
        }
    })?;
    // A snapshot names one boundary. Query predicates still match the whole
    // written period; here its resolved lower bound is the chosen instant.
    let at = match resolved.value {
        query_language::time::Time::Instant { at } => at,
        query_language::time::Time::Span { start, .. } => start,
    };
    let mut request = request.clone();
    request.options.at = Some(ReadAt::Time(at.into()));
    Ok(std::borrow::Cow::Owned(request))
}

/// The line that reads `message` in `view`.
fn message_line(message: &MessageId, view: View) -> String {
    let reference = polylogue_model::Reference::Message(message.clone());
    match view {
        View::Transcript => format!("polylogue {reference} read"),
        view => format!("polylogue {reference} read --view {view}"),
    }
}

/// A position names this index and is not ahead of it.
fn check_position(reader: &Reader<'_>, options: &ReadOptions) -> Result<(), Error> {
    if let Some(position) = options.annotation_position() {
        let current = reader.read_position()?;
        if position.index_instance != current.index_instance {
            return Err(Reason::PositionFromAnotherIndexInstance {}.into());
        }
        if position.index > current.index
            || position.inputs > current.inputs
            || position.authored > current.authored
            || position.queries > current.queries
        {
            return Err(Reason::PositionAhead {}.into());
        }
    }
    Ok(())
}

/// `--at` of a reading of authored records (a page, its slots and the
/// annotations they show): a time expression resolved against the accepted
/// clock and a position checked against this index. The same resolution
/// every historical reading uses.
pub fn authored_at(
    reader: &Reader<'_>,
    request: &mut ReadRequest,
    operation: &Context,
) -> Result<Option<polylogue_model::read::AnnotationAt>, Error> {
    if let std::borrow::Cow::Owned(resolved) = resolve_at(request, operation)? {
        *request = resolved;
    }
    check_position(reader, &request.options)?;
    Ok(request.options.annotation_at())
}

fn validate_at(reader: &Reader<'_>, request: &ReadRequest) -> Result<(), Error> {
    if request.options.annotation_at().is_none() {
        return Ok(());
    }
    if request.options.view == View::Context && request.options.around.is_some_and(|n| n > 0) {
        return Err(Reason::HistoricalContextTakesNoAround {}.into());
    }
    check_position(reader, &request.options)?;
    let Some(scope) = session::scope(reader, &request.target)? else {
        return Err(Reason::HistoricalReadTarget {}.into());
    };
    if request.options.view == View::Context && !scope.has_context_anchor() {
        return Err(Reason::HistoricalContextTarget {}.into());
    }
    Ok(())
}

fn trace_accepts_alternate(options: &ReadOptions) -> bool {
    matches!(options.alternate.as_deref(), None | Some("none"))
}

/// Views that keep the selected object. A session-wide view of the
/// containing session would change the subject of a message read.
pub fn views(page: &ReadPage, options: &ReadOptions) -> impl Iterator<Item = ReadOptions> {
    let header = &page.document.header;
    let target = Reference::parse(&header.target).ok();
    let message = target.as_ref().is_some_and(Reference::is_message_item);
    let passage = message || matches!(target, Some(Reference::MessageRange { .. }));
    let fits = move |view: View| {
        if view == header.view || view == View::Transcript {
            return true;
        }
        if view == View::Contents {
            return matches!(target, Some(Reference::Page(_)));
        }
        // A comparison needs at least two distinct rows.
        if view == View::Compare {
            return false;
        }
        if view == View::Trace {
            return message && trace_accepts_alternate(options);
        }
        match &target {
            Some(Reference::Session(_)) => true,
            Some(Reference::MessageRange { first, last }) if view == View::Context => first == last,
            _ if passage => view.takes_message_range() && view != View::Changes,
            Some(Reference::Document(_)) => {
                view != View::Context && document_view(view, &header.target).is_ok()
            }
            Some(run @ Reference::Run(_)) => {
                matches!(&header.kind, HeaderKind::Record { record_type } if record_type == "run")
                    && object::run_view(view, run).is_ok()
            }
            _ if header.target.starts_with("root:") => {
                view.takes_message_range() || view == View::Tree
            }
            _ => {
                view == View::Dialogue
                    && matches!(
                        header.kind,
                        HeaderKind::Query { .. } | HeaderKind::SavedQuery(_)
                    )
            }
        }
    };
    View::ALL.into_iter().filter_map(move |view| {
        if !fits(view) {
            return None;
        }
        let mut switched = options.clone();
        if view != header.view {
            switched.set_view(view).ok()?;
            // A neighborhood can continue past the selected message. Its page
            // start is outside the context that ends at that message.
            if view == View::Context && passage {
                // An earlier switch within this neighborhood may already
                // have copied its page start into the request.
                if options.around.is_some_and(|n| n > 0) {
                    switched.from = None;
                }
            } else if view.takes_message_range()
                && let Some(place) = &page.document.footer.place
            {
                switched.from = Some(polylogue_model::message_reference(&place.to_string()));
            }
        }
        Some(switched)
    })
}

/// What a read reads, decided once from its target, view and delivery: a
/// trace, a stored request or run, a session reading, the links tree of a
/// session, or the rows of a selection.
enum Route {
    Trace,
    Object(polylogue_model::Reference),
    Session(session::Scope),
    Links(session::Scope),
    Rows,
}

fn route(reader: &Reader<'_>, request: &ReadRequest) -> Result<Route, Error> {
    let route = reading_route(reader, request)?;
    if !matches!(route, Route::Session(_)) {
        if request.options.from_position().is_some() {
            return Err(Error::invalid_query("--from needs a session reading"));
        }
        if request.options.until.is_some() {
            return Err(Error::invalid_query("--until needs a session reading"));
        }
    }
    Ok(route)
}

fn reading_route(reader: &Reader<'_>, request: &ReadRequest) -> Result<Route, Error> {
    let view = request.options.view;
    if view == View::Trace {
        return Ok(Route::Trace);
    }
    if let Some(reference) = object::target(request) {
        return Ok(Route::Object(reference?));
    }
    // A line's fixed population of several rows is read as those rows.
    if request
        .references
        .as_ref()
        .is_some_and(|references| references.len() != 1)
    {
        return Ok(Route::Rows);
    }
    // A bundle holds the selection's records; a context, or a reading from
    // the seen mark, is the composed session reading in a bundle too.
    if request.delivery == ReadDelivery::Bundle
        && view != View::Context
        && !request.start.uses_seen()
    {
        return Ok(Route::Rows);
    }
    if (view.takes_message_range() || view == View::Tree)
        && let Some(scope) = session::scope(reader, &request.target)?
    {
        return Ok(if view == View::Tree {
            Route::Links(scope)
        } else {
            Route::Session(scope)
        });
    }
    Ok(Route::Rows)
}

/// One page and its completed physical-session progress, from the same
/// pinned reader. The consumer decides whether this delivery acknowledges it.
pub fn page(
    reader: &Reader<'_>,
    services: &impl ReadServices,
    request: &ReadRequest,
    operation: &Arc<Context>,
    history: Option<HistorySlot>,
) -> Result<(ReadPage, Vec<polylogue_model::user::SeenMark>), Error> {
    let resolved = resolve_at(request, operation)?;
    let request = resolved.as_ref();
    validate_at(reader, request)?;
    let route = match route(reader, request)? {
        Route::Trace => {
            return trace::page(reader, services, request, operation, history)
                .map(|page| (page, vec![]));
        }
        Route::Object(reference) => {
            return object::page(reader, services, request, operation, reference)
                .map(|page| (page, vec![]));
        }
        route => route,
    };
    let (reading, cursor) = reading(request)?;
    require_page_delivery(&reading)?;
    let page = match route {
        Route::Session(scope) => {
            let (page, seen, addressed) =
                session::page(reader, services, request, operation, scope)?;
            record_addressed_page(reader, services, operation, addressed, history)?;
            (page, seen)
        }
        Route::Links(scope) => {
            let addressed = addressed_source(&scope);
            let page = links::page(reader, services, request, operation, scope)?;
            record_addressed_page(reader, services, operation, addressed, history)?;
            (page, vec![])
        }
        Route::Trace | Route::Object(_) | Route::Rows => {
            return prepared(
                reader,
                services,
                operation,
                &reading,
                |compiled, snapshot, header, near| {
                    let executes_query =
                        matches!(snapshot.selection, BundleSelection::Query { .. });
                    let execute = || {
                        rows_page(
                            reader,
                            services,
                            request,
                            operation,
                            &reading,
                            &match compiled.history {
                                Some(history) => {
                                    rows::Rows::SavedQuery(compiled.selection, history)
                                }
                                None => rows::Rows::Selection(compiled.selection),
                            },
                            snapshot,
                            header,
                            compiled.page_version()?,
                            near,
                            None,
                            ReadFooter::default(),
                        )
                    };
                    if cursor.is_none() && executes_query {
                        // The beginning and outcome use the writer's ordinary
                        // acknowledged queue. Release the completed-read slot.
                        drop(history);
                        record_read(
                            reader,
                            services,
                            operation,
                            request,
                            &reading,
                            compiled,
                            || {
                                let page = execute()?;
                                Ok(execution::InvocationResult {
                                    next: page.document.footer.next.clone(),
                                    value: page,
                                    count: None,
                                    exact: false,
                                })
                            },
                        )
                        .map(|page| (page, vec![]))
                    } else {
                        let page = execute()?;
                        if let (Some(slot), Some(fixed_run), ReadSelection::Fixed(fixed)) =
                            (history, &request.fixed_run, compiled.selection)
                            && let Some(next) = &page.document.footer.next
                        {
                            record_fixed(
                                reader,
                                services,
                                operation,
                                slot,
                                fixed_run.clone(),
                                fixed.references(),
                                Some(next.clone()),
                            )?;
                        }
                        Ok((page, vec![]))
                    }
                },
            );
        }
    };
    Ok(page)
}

#[allow(clippy::too_many_arguments)]
fn rows_page(
    reader: &Reader<'_>,
    services: &impl ReadServices,
    request: &ReadRequest,
    operation: &Arc<Context>,
    reading: &ResolvedRead,
    selected: &rows::Rows<'_>,
    snapshot: ReadSnapshot,
    header: ReadHeader,
    versions: polylogue_model::BlobHash,
    near: Option<&NearFn<'_>>,
    object_facts: Option<&LayoutFacts>,
    mut footer: ReadFooter,
) -> Result<ReadPage, Error> {
    let key = cursor_seal(reader)?;
    let digest = request.row_digest();
    let framing = match (&snapshot.selection, &snapshot.execution) {
        (_, Some(run)) => ReadFraming::Object { run: run.clone() },
        (BundleSelection::Query { query } | BundleSelection::Empty { query }, None) => {
            ReadFraming::Query {
                query_id: query_language::identity::QueryId(query.0),
            }
        }
        (
            BundleSelection::Fixed {
                identity,
                references,
            },
            None,
        ) => match references.as_slice() {
            [reference] => ReadFraming::Address {
                reference: reference.to_string(),
            },
            _ => ReadFraming::Fixed {
                identity: *identity,
            },
        },
    };
    let fixed_target;
    let target = match &framing {
        ReadFraming::Fixed { identity } => {
            fixed_target = format!("fixed:{identity}");
            &fixed_target
        }
        _ => &reading.target,
    };
    let opened = request
        .cursor
        .as_deref()
        .map(|text| {
            let opened = PageCursor::open(text, &key).map_err(cursor_failure)?;
            opened.check(target, &digest).map_err(cursor_failure)?;
            if opened.rewritten(&versions) {
                return Err(Error::stale_cursor(
                    "the stored record or result binding changed since this page was issued",
                ));
            }
            if opened.direction == ReadDirection::Past {
                return Err(Error::invalid_query(
                    "a row reading continues forward or backward only",
                ));
            }
            match opened.position {
                PagePosition::Record {
                    start_row,
                    place,
                    history_seed,
                } => Ok((start_row, place, opened.direction, history_seed)),
                _ => Err(Error::InvalidQuery(
                    "the cursor belongs to a session reading".into(),
                )),
            }
        })
        .transpose()?;
    // A continuation of a saved-query history keeps the seed of its first
    // page; a cursor from a reading without one is refused above as rewritten.
    let history_seed = if let Some(history) = selected.history() {
        Some(
            opened
                .as_ref()
                .and_then(|(_, _, _, seed)| *seed)
                .unwrap_or(history.seed),
        )
    } else {
        if opened
            .as_ref()
            .is_some_and(|(_, _, _, seed)| seed.is_some())
        {
            return Err(Error::InvalidQuery(
                "the cursor belongs to a saved-query history reading".into(),
            ));
        }
        None
    };
    let ready_attachment = |at: &AttachmentPlace| services.attachment_call(reader, at);
    let rendering = Rendering {
        assess_method: &|method| services.assess_method(reader, operation, method),
        check_claim: &|check| services.check_claim(reader, operation, check),
        alternates: &reading.alternates,
        at: operation.invocation().at,
        target: &reading.target,
        options: &reading.options,
        near,
        ready_attachment: &ready_attachment,
        page: true,
        object_facts,
        history_seed,
    };
    let scope = reader.scope_token();
    let budget = reading.budget.expect("a paged reading has a budget");
    let direction = opened
        .as_ref()
        .map_or(ReadDirection::After, |(_, _, direction, _)| *direction);
    // A forward page numbers its rows from its start; a backward page from
    // its end, the row its cursor names, counting back.
    let page_start = opened.as_ref().map(|(_, place, _, _)| {
        let mut place = *place;
        place.selection.row = 0;
        place
    });
    let frame = Frame {
        format: reading.format,
        snapshot: ReadPageSnapshot::from(&snapshot),
        header,
    };
    let mut pager = PageBuilder::new(frame, budget, direction, page_start, framing)?;
    let mut keys = RowKeys::default();
    let mut emit = |part: Emission<'_>| match part {
        Emission::Record(..) => Ok(true),
        Emission::Item(at, ordinal, item) => {
            Ok(pager.push_at(at, ordinal, item)? != PagerPush::Full)
        }
    };
    let start = rows::RowStart {
        row: opened.as_ref().and_then(|(row, _, _, _)| row.clone()),
        place: page_start,
        direction,
    };
    rows::visit_rows(
        reader,
        selected,
        &rendering,
        &start,
        &mut keys,
        &mut footer,
        &mut emit,
    )?;
    scope.check()?;
    polylogue_store::read::limit::ReadLimit::set_stage("read page footer");
    let pinned = request.pinned_result(&snapshot.selection);
    let (request, target, digest) = match &pinned {
        Some(exact) => (exact, &exact.target, exact.row_digest()),
        None => (request, target, digest),
    };
    let continue_at = |place: &ItemPlace, direction| -> Result<ReadyCall, PageError> {
        let row = keys.keys.get(&place.selection.row).cloned();
        let mut place = *place;
        place.selection.row = 0;
        let cursor = PageCursor {
            session_read: None,
            target: target.clone(),
            digest: digest.clone(),
            alternates: reading.alternates.clone(),
            versions,
            position: PagePosition::Record {
                start_row: row,
                place,
                history_seed,
            },
            direction,
        };
        next_call(services, request, cursor.seal(&key), operation)
            .map_err(|e| PageError::Serialization(e.to_string()))
    };
    let page = pager.finish_records(footer, continue_at)?;
    scope.check()?;
    Ok(page)
}

pub fn stream(
    reader: &Reader<'_>,
    services: &impl ReadServices,
    request: &ReadRequest,
    operation: &Arc<Context>,
    output: &mut dyn Write,
) -> Result<ReadFooter, Error> {
    let mut resolved = resolve_at(request, operation)?;
    if resolved.delivery == ReadDelivery::Bundle
        && let Some([Reference::Page(page)]) = resolved.references.as_deref()
    {
        let found = reader
            .page_at(page, resolved.options.annotation_at())?
            .ok_or_else(|| Error::not_found(format!("no page:{page}")))?;
        let record = found.record.fact.reference();
        let resolved = resolved.to_mut();
        resolved.target = record.selection_text();
        resolved.references = Some(vec![record]);
    }
    let request = resolved.as_ref();
    validate_at(reader, request)?;
    if !request.delivery.streams() {
        return Err(Reason::StreamNeedsStreamDelivery {}.into());
    }
    match route(reader, request)? {
        Route::Trace => return trace::stream(reader, services, request, operation, output),
        Route::Object(reference) => {
            return object::stream(reader, services, request, operation, reference, output);
        }
        Route::Session(scope) => {
            return session::stream(reader, services, request, operation, scope, output);
        }
        Route::Links(scope) => {
            return links::stream(reader, services, request, operation, scope, output);
        }
        Route::Rows => (),
    }
    let (reading, _) = reading(request)?;
    prepared(
        reader,
        services,
        operation,
        &reading,
        |compiled, snapshot, header, near| {
            let record = matches!(snapshot.selection, BundleSelection::Query { .. });
            let execute = || {
                rows_stream(
                    operation,
                    reader,
                    services,
                    request,
                    &reading,
                    &match compiled.history {
                        Some(history) => rows::Rows::SavedQuery(compiled.selection, history),
                        None => rows::Rows::Selection(compiled.selection),
                    },
                    snapshot,
                    header,
                    near,
                    None,
                    ReadFooter::default(),
                    output,
                    !record,
                )
            };
            if record {
                let footer = record_stream(
                    reader, services, operation, request, &reading, compiled, execute,
                )?;
                reader.check()?;
                output::complete(output, &footer)?;
                Ok(footer)
            } else {
                execute()
            }
        },
    )
}

/// Streams `items` made by the caller about `source`, as a page of them
/// would show them.
#[allow(clippy::too_many_arguments)]
pub fn stream_items(
    reader: &Reader<'_>,
    services: &impl ReadServices,
    request: &ReadRequest,
    operation: &Context,
    source: Reference,
    header: ReadHeader,
    items: Vec<ReadItem>,
    output: &mut dyn Write,
) -> Result<ReadFooter, Error> {
    let check = || still_wanted(reader);
    let snapshot = addressed_snapshot(reader, services, request, operation, source)?;
    let header = ReadHeader {
        snapshot: Some(Box::new(snapshot)),
        options: Some(Box::new(request.options.clone())),
        ..header
    };
    let mut stream = output::Stream::begin(output, &check, &header)?;
    for item in items {
        stream.item(item)?;
    }
    stream.finish(ReadFooter::default())
}

#[allow(clippy::too_many_arguments)]
fn rows_stream(
    operation: &Arc<Context>,
    reader: &Reader<'_>,
    services: &impl ReadServices,
    request: &ReadRequest,
    reading: &ResolvedRead,
    selected: &rows::Rows<'_>,
    snapshot: ReadSnapshot,
    header: ReadHeader,
    near: Option<&NearFn<'_>>,
    object_facts: Option<&LayoutFacts>,
    mut footer: ReadFooter,
    output: &mut dyn Write,
    complete: bool,
) -> Result<ReadFooter, Error> {
    let ready_attachment = |at: &AttachmentPlace| services.attachment_call(reader, at);
    let rendering = Rendering {
        assess_method: &|method| services.assess_method(reader, operation, method),
        check_claim: &|check| services.check_claim(reader, operation, check),
        alternates: &reading.alternates,
        at: snapshot.ran_at,
        target: &reading.target,
        options: &reading.options,
        near,
        ready_attachment: &ready_attachment,
        page: false,
        object_facts,
        history_seed: selected.history().map(|history| history.seed),
    };
    let check = || still_wanted(reader);
    let header = ReadHeader {
        snapshot: Some(Box::new(snapshot)),
        options: Some(Box::new(reading.options.clone())),
        ..header
    };
    let mut stream = output::Stream::begin(output, &check, &header)?;
    if let Some(text) = layout_facts::annotation_notice(&reading.options) {
        stream.item(ReadItem {
            source: Source::record(&reading.target),
            kind: ItemKind::Text { text },
        })?;
    }
    let mut blobs = if request.delivery == ReadDelivery::Bundle {
        let mut blobs = blobs::Blobs::new(reader)?;
        // An entire kept result includes its original Save, even if no
        // occurrence selected a row. A row address never exports its peers.
        if reading.options.annotations()
            && let Some(snapshot) = &header.snapshot
            && let BundleSelection::Fixed { references, .. } = &snapshot.selection
            && let [result @ Reference::Result { row: None, .. }] = references.as_slice()
        {
            authored::reference(reader, result, &mut |record, _facts| {
                let record = ReadRecord::Original {
                    record: Box::new(record),
                    parts: vec![],
                };
                stream.record(&record)?;
                blobs.record(&record, None, &mut stream, &check)?;
                Ok(true)
            })?;
        }
        Some(blobs)
    } else {
        None
    };
    rows::visit_rows(
        reader,
        selected,
        &rendering,
        &rows::RowStart {
            row: None,
            place: None,
            direction: ReadDirection::After,
        },
        &mut RowKeys::default(),
        &mut footer,
        &mut |part| {
            match part {
                Emission::Item(_, _, item) => stream.item(item)?,
                Emission::Record(record, attachments) => {
                    stream.record(record)?;
                    if let Some(blobs) = &mut blobs {
                        blobs.record(record, attachments, &mut stream, &check)?;
                        if let Some(original) = record.record() {
                            if reading.options.with_vectors
                                && let polylogue_model::bundle::Record::Message(message) = original
                            {
                                blobs.vectors(message, &mut stream, &check)?;
                            }
                            authored::related(reader, original, &reading.options, |related| {
                                if related.reference() == original.reference() {
                                    return Ok(());
                                }
                                let extra = ReadRecord::Original {
                                    record: Box::new(related),
                                    parts: vec![],
                                };
                                stream.record(&extra)?;
                                blobs.record(&extra, None, &mut stream, &check)
                            })?;
                        }
                    }
                }
            }
            Ok(true)
        },
    )?;
    check()?;
    if complete {
        stream.finish(footer)
    } else {
        Ok(stream.footer(footer))
    }
}
