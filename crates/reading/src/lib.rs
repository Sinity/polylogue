//! Reads stored sessions and records as pages and streams.
mod error;
pub mod execution;
pub mod operation;
use command_surface::Deadline;
pub use error::Error;
use operation::Context;
use polylogue_model::Reason;
use polylogue_model::bundle::{BundleSelection, ReadSnapshot};
use polylogue_model::query_objects::FixedReadPopulation;
use polylogue_model::{MessageId, Reference, missing::Missing, read::*};
use polylogue_render::pager::{Frame, PageBuilder, PageError, PagerPush};
use polylogue_store::{Reader, WriterSender, selection::NearFn};
use polylogue_store::{
    selection::{FixedSelection, PreparedSelection, ReadInput},
    writer::HistorySlot,
};
use query_language::cursor::OrderPosition;
pub use session::FIGURE_STEPS;
use std::{collections::HashSet, io::Write, ops::ControlFlow, sync::Arc};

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
    pub fixed_run: Option<polylogue_model::RunId>,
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
impl ReadRequest {
    /// A named row already has its original coordinates. Parse only when
    /// the request came from text. A list's label is never an address.
    fn reference(&self) -> Result<Reference, Error> {
        match self.references.as_deref() {
            Some([reference]) => Ok(reference.clone()),
            Some(_) => Err(Error::invalid_query("this view needs one reference")),
            None => Reference::parse(&self.target).map_err(|error| {
                Reason::BadReference {
                    text: self.target.clone(),
                    problem: error.to_string(),
                }
                .into()
            }),
        }
    }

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
            Some(run) => options_digest(&(&self.options, self.format, run)),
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
    if (request.target.starts_with("session:") || request.target.starts_with("root:"))
        && let Some(scope) = session::scope(reader, request)?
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
    let limits = page_budget(request);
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

/// Refuse options its delivery cannot honour.
fn validate_delivery(request: &ReadRequest) -> Result<(), Error> {
    request.options.validate().map_err(Error::Layout)?;
    if request.options.with_vectors
        && (request.delivery != ReadDelivery::Bundle || composes_bundle(request))
    {
        return Err(Error::invalid_query(
            "--with-vectors needs a directory of stored records, not a stream, a context or what is unread",
        ));
    }
    if request.cursor.is_some() && request.delivery != ReadDelivery::Page {
        return Err(Reason::StreamHasNoContinuation {}.into());
    }
    Ok(())
}

/// A bundle holds the selection's records; a context, or a reading from the
/// seen mark, is the composed session reading in a bundle too.
fn composes_bundle(request: &ReadRequest) -> bool {
    request.options.view == View::Context || request.start.uses_seen()
}

fn page_budget(request: &ReadRequest) -> PageBudget {
    PageBudget::default().with_tokens(request.budget)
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
            Self::Fixed(selection) => {
                let FixedReadPopulation {
                    identity,
                    references,
                } = selection.population();
                let identity = polylogue_model::BlobHash(identity.0);
                return Ok(if references.is_empty() {
                    BundleSelection::Empty { query: identity }
                } else {
                    BundleSelection::Fixed {
                        identity,
                        references,
                    }
                });
            }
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
    ) -> Result<bool, Error> {
        match self {
            Self::Query { selection, .. } => reader.selection_contains(selection, reference),
            Self::Fixed(selection) => reader.fixed_selection_contains(selection, reference),
        }
        .map_err(Error::from)
    }

    fn visit(
        &self,
        reader: &Reader<'_>,
        from: polylogue_store::read::VisitFrom<&OrderPosition>,
        visit: impl FnMut(polylogue_store::selection::SelectionRow) -> Result<ControlFlow<()>, Error>,
    ) -> Result<(), Error> {
        match self {
            Self::Query { selection, .. } => reader.visit_selection(selection, from, visit),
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
    fn footer(
        &self,
        reader: &Reader<'_>,
        options: &ReadOptions,
        operation: &Context,
    ) -> Result<ReadFooter, Error> {
        let target = self.selection.direct_target().map(ReadTarget::reference);
        Ok(ReadFooter {
            referenced_by: layout_facts::backlinks(reader, target.as_ref(), options, operation)?,
            ..Default::default()
        })
    }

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
    request: &ReadRequest,
    run: impl FnOnce(&CompiledTarget<'_>, ReadSnapshot, ReadHeader) -> Result<T, Error>,
) -> Result<T, Error> {
    polylogue_store::read::limit::ReadLimit::set_stage("read preparation");
    if let (Some(_), Some(references)) = (&request.fixed_run, &request.references) {
        let selection = reader.prepare_bound_population(references, &operation.clock)?;
        return present(
            reader,
            services,
            operation,
            request,
            ReadSelection::Fixed(&selection),
            run,
        );
    }
    services.compiled(reader, operation, &request.target, |compile| {
        let mut input = match request.references.as_deref() {
            Some(references) if references.len() != 1 => {
                ReadInput::Address(reader.prepare_fixed_selection(
                    &request.target,
                    references,
                    &compile.options,
                    request.accepted_question.as_ref(),
                )?)
            }
            _ => reader.prepare_read(
                &request.target,
                request.references.as_deref().and_then(|rows| rows.first()),
                &compile.options,
            )?,
        };
        let selection = match &mut input {
            ReadInput::Address(fixed) => ReadSelection::Fixed(fixed),
            ReadInput::Query(query) => {
                query.ranking(reader, Some(compile.near))?;
                ReadSelection::Query {
                    selection: query,
                    options: &compile.options,
                    ranking_identity: compile.ranking_identity.as_deref(),
                }
            }
        };
        present(reader, services, operation, request, selection, run)
    })
}

fn present<T>(
    reader: &Reader<'_>,
    services: &impl ReadServices,
    operation: &Context,
    request: &ReadRequest,
    selection: ReadSelection<'_>,
    run: impl FnOnce(&CompiledTarget<'_>, ReadSnapshot, ReadHeader) -> Result<T, Error>,
) -> Result<T, Error> {
    let program = selection.query().map(PreparedSelection::program);
    let question = request.target.clone();
    let snapshot = ReadSnapshot {
        selection: selection.bundled(request.references.as_deref())?,
        selector: question.clone(),
        execution: None,
        ran_at: operation.invocation().at,
        read_position: reader.read_position()?,
        missing: services.missing(reader)?,
        enabled_alternates: request.alternates.clone(),
        author: operation.invocation().authorship.author.clone(),
        notes: program.map_or_else(Vec::new, |program| program.notes.clone()),
        incomplete: program.map_or_else(Vec::new, |program| program.incomplete.clone()),
    };
    let mut figures = match selection.direct_target() {
        Some(ReadTarget::Session(id)) => {
            session::figures(reader, id, &request.options, operation, false)?
        }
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
        Some(ReadTarget::Document(id)) => {
            let document = reader
                .select_document(id)?
                .ok_or_else(|| Error::not_found(format!("no document {id}")))?;
            let purpose = document.purpose().as_str();
            let author = document.authorship().as_str();
            for (name, value) in [
                ("Purpose", ValueState::known(purpose.into())),
                ("Authorship", ValueState::known(author.into())),
                (
                    "Source time",
                    document
                        .source_time()
                        .map_or(ValueState::NotRecorded, |time| {
                            ValueState::known(time.to_string().into())
                        }),
                ),
            ] {
                figures.push(Figure {
                    name: name.into(),
                    value,
                    unit: None,
                });
            }
            (
                document.title().map_or(ValueState::NotRecorded, |title| {
                    ValueState::known(title.into())
                }),
                HeaderKind::Document {
                    purpose: ValueState::known(purpose.into()),
                    author: ValueState::known(author.into()),
                },
            )
        }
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
        view: request.options.view,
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
    )
}

#[allow(clippy::large_enum_variant)] // Move an owned item directly to the receiving sink.
enum Emission<'a> {
    Record(
        &'a ReadRecord,
        Option<&'a polylogue_store::assets::AttachmentExport>,
    ),
    Item(SelectionLocator, u64, ReadItem),
    /// A row read as a session reading, from a place within it when the
    /// page resumes there.
    Session {
        reading: &'a session::SessionReading,
        row: &'a OrderPosition,
        within: Option<&'a PagePosition>,
        places: &'a mut rows::Places,
    },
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
    selection.contains(reader, &reference)
}

struct Rendering<'a> {
    assess_method:
        &'a dyn Fn(&polylogue_model::annotation::values::Method) -> Result<MethodAssessment, Error>,
    check_claim: &'a dyn Fn(&polylogue_model::annotation::values::Check) -> ClaimCheck,
    request: &'a ReadRequest,
    operation: &'a Context,
    alternates: &'a [String],
    at: polylogue_model::Timestamp,
    target: &'a str,
    options: &'a ReadOptions,
    ready_attachment: &'a attachment_facts::ReadyAttachment<'a>,
    page: bool,
    object_facts: Option<&'a LayoutFacts>,
    history_seed: Option<polylogue_model::BlobHash>,
}

/// Commit the traced query and its completed presentation together.
fn record_compiled(
    reader: &Reader<'_>,
    services: &impl ReadServices,
    operation: &Arc<crate::operation::Context>,
    request: &ReadRequest,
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
            operation::new_run_id(),
            fixed.population(),
            None,
        );
    }
    let (objects, run) = compiled_run(reader, operation, request, compiled)?;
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
    history.record(objects, run, outcome).map_err(Error::from)
}

fn compiled_run(
    reader: &Reader<'_>,
    operation: &Arc<Context>,
    request: &ReadRequest,
    compiled: &CompiledTarget<'_>,
) -> Result<
    (
        Vec<polylogue_model::query_objects::QueryObject>,
        polylogue_model::query_objects::QueryRun,
    ),
    Error,
> {
    use polylogue_model::query_objects::{ExecutionPresentation, RunBinding};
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
    let objects = selection.query_objects()?;
    let query_options = polylogue_store::query::execute::options_snapshot(
        options,
        false,
        ranking_identity.map(str::to_owned),
    )?;
    let mut binding = selection.execution_binding(
        query_options,
        ExecutionPresentation::Read {
            options: Box::new(request.options.clone()),
            delivery: *delivery,
            format: request.format,
            page_budget: (*delivery == ReadDelivery::Page).then(|| page_budget(request)),
        },
        operation
            .invocation()
            .accepted_value()
            .map_err(Error::internal)?,
    )?;
    binding
        .replay
        .context
        .versions
        .extend(operation.cursor_versions());
    let run = operation.invocation().begin_run(
        crate::operation::new_run_id(),
        Some(selection.query_id()),
        reader.read_position()?,
        RunBinding::Original {
            execution: Box::new(binding),
        },
    );
    Ok((objects, run))
}

/// A read execution acknowledges its inputs before producing its records.
fn record_read<T>(
    reader: &Reader<'_>,
    services: &impl ReadServices,
    operation: &Arc<Context>,
    request: &ReadRequest,
    compiled: &CompiledTarget<'_>,
    execute: impl FnOnce() -> Result<execution::InvocationResult<T>, Error>,
) -> Result<T, Error> {
    let writer = services
        .writer()
        .ok_or_else(|| Error::not_yet_available("the read's run record is unavailable"))?;
    let (objects, run) = compiled_run(reader, operation, request, compiled)?;
    let hash = run.binding_hash().map_err(Error::internal)?;
    execution::record(
        &writer,
        operation.invocation().parent_lifetime(),
        objects,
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
    compiled: &CompiledTarget<'_>,
    execute: impl FnOnce() -> Result<ReadFooter, Error>,
) -> Result<ReadFooter, Error> {
    record_read(reader, services, operation, request, compiled, || {
        let footer = execute()?;
        Ok(execution::InvocationResult {
            next: footer.next.clone(),
            value: footer,
            count: None,
            exact: false,
        })
    })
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
    let population = FixedReadPopulation {
        identity: FixedReadPopulation::identity(&references).map_err(Error::internal)?,
        references,
    };
    record_fixed(
        reader,
        services,
        operation,
        history,
        operation::new_run_id(),
        population,
        None,
    )
}

fn record_fixed(
    reader: &Reader<'_>,
    services: &impl ReadServices,
    operation: &Context,
    slot: HistorySlot,
    id: polylogue_model::RunId,
    population: FixedReadPopulation,
    next: Option<ReadyCall>,
) -> Result<(), Error> {
    use polylogue_model::query_objects::{QueryRunOutcome, RunBinding, RunOutcome};
    let run = operation.invocation().begin_run(
        id.clone(),
        None,
        reader.read_position()?,
        RunBinding::FixedRead { population },
    );
    let outcome = QueryRunOutcome {
        run: id,
        binding_hash: run.binding_hash().map_err(Error::internal)?,
        run_hash: run.record_hash().map_err(Error::internal)?,
        at: services.requests().now(),
        outcome: RunOutcome::Ok,
        count: None,
        exact: false,
        next,
    };
    reader.scope_token().check()?;
    slot.record(vec![], run, outcome)?;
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
    let Some(scope) = session::scope(reader, request)? else {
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
    if request.delivery == ReadDelivery::Bundle && !composes_bundle(request) {
        return Ok(Route::Rows);
    }
    if (view.takes_message_range() || view == View::Tree)
        && let Some(scope) = session::scope(reader, request)?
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
    validate_delivery(request)?;
    if request.delivery != ReadDelivery::Page {
        return Err(Reason::PagedReadNeedsPageDelivery {}.into());
    }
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
                request,
                |compiled, snapshot, header| {
                    let executes_query =
                        matches!(snapshot.selection, BundleSelection::Query { .. });
                    let execute = || {
                        rows_page(
                            reader,
                            services,
                            request,
                            operation,
                            &match compiled.history {
                                Some(history) => {
                                    rows::Rows::SavedQuery(compiled.selection, history)
                                }
                                None => rows::Rows::Selection(compiled.selection),
                            },
                            snapshot,
                            header,
                            compiled.page_version()?,
                            None,
                            compiled.footer(reader, &request.options, operation)?,
                        )
                    };
                    if request.cursor.is_none() && executes_query {
                        // The beginning and outcome use the writer's ordinary
                        // acknowledged queue. Release the completed-read slot.
                        drop(history);
                        record_read(reader, services, operation, request, compiled, || {
                            let page = execute()?;
                            Ok(execution::InvocationResult {
                                next: page.document.footer.next.clone(),
                                value: page,
                                count: None,
                                exact: false,
                            })
                        })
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
                                fixed.population(),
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
    selected: &rows::Rows<'_>,
    snapshot: ReadSnapshot,
    header: ReadHeader,
    versions: polylogue_model::BlobHash,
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
        _ => &request.target,
    };
    let opened = request
        .cursor
        .as_deref()
        .map(|text| {
            let opened = PageCursor::open(text, &key).map_err(cursor_failure)?;
            opened.check(target, &digest).map_err(cursor_failure)?;
            let PagePosition::Record {
                within,
                history_seed,
                ..
            } = &opened.position
            else {
                return Err(Error::invalid_query(
                    "the cursor belongs to a session reading",
                ));
            };
            // A row read as a session also binds that session's versions,
            // compared once it is composed.
            if within.is_none() && opened.rewritten(&versions) {
                return Err(Error::stale_cursor(
                    "the stored record or result binding changed since this page was issued",
                ));
            }
            if opened.direction == ReadDirection::Past {
                return Err(Error::invalid_query(
                    "a row reading continues forward or backward only",
                ));
            }
            if history_seed.is_some() && selected.history().is_none() {
                return Err(Error::invalid_query(
                    "the cursor belongs to a saved-query history reading",
                ));
            }
            Ok(opened)
        })
        .transpose()?;
    let mut start = rows::RowStart {
        row: None,
        place: None,
        within: None,
        session_read: None,
        direction: ReadDirection::After,
    };
    // A continuation of a saved-query history keeps the seed of its first page.
    let mut history_seed = selected.history().map(|history| history.seed);
    if let Some(opened) = &opened
        && let PagePosition::Record {
            start_row,
            place,
            history_seed: seed,
            within,
        } = &opened.position
    {
        history_seed = seed.or(history_seed);
        start = rows::RowStart {
            row: start_row.clone(),
            place: Some(*place),
            within: within.clone(),
            session_read: opened.session_read.clone(),
            direction: opened.direction,
        };
    }
    let ready_attachment = |at: &AttachmentPlace| services.attachment_call(reader, at);
    let rendering = Rendering {
        assess_method: &|method| services.assess_method(reader, operation, method),
        check_claim: &|check| services.check_claim(reader, operation, check),
        request,
        operation,
        alternates: &request.alternates,
        at: operation.invocation().at,
        target: &request.target,
        options: &request.options,
        ready_attachment: &ready_attachment,
        page: true,
        object_facts,
        history_seed,
    };
    let scope = reader.scope_token();
    let budget = page_budget(request);
    let direction = start.direction;
    let frame = Frame {
        format: request.format,
        snapshot: ReadPageSnapshot::from(&snapshot),
        header,
    };
    // A forward page numbers its rows from its start; a backward page from
    // its end, the row its cursor names, counting back.
    let mut pager = PageBuilder::new(
        frame,
        budget,
        direction,
        match &start.within {
            Some(within) => within.inside(),
            None => start.place,
        },
        framing,
    )?;
    let mut places = rows::Places::default();
    let mut emit = |part: Emission<'_>| match part {
        Emission::Record(..) => Ok(true),
        Emission::Item(at, ordinal, item) => {
            Ok(pager.push_at(at, ordinal, item)? != PagerPush::Full)
        }
        Emission::Session {
            reading,
            row,
            within,
            places,
        } => {
            let own = reading.versions(reader)?;
            let versions = polylogue_model::BlobHash::of(&[versions.0, own.0].concat());
            if within.is_some()
                && opened
                    .as_ref()
                    .is_some_and(|opened| opened.rewritten(&versions))
            {
                return Err(Error::stale_cursor(
                    "a session on this page or one of its linked sessions changed since it was issued",
                ));
            }
            places.begin(rows::RowPlace {
                row: Some(row.clone()),
                session_read: reading.accepted_start().cloned(),
                versions: Some(versions),
            });
            let shown = reading.shown(reader)?;
            let from = (within, direction);
            reading.place(
                reader, services, operation, &shown, from, &mut pager, places,
            )
        }
    };
    rows::visit_rows(
        reader,
        selected,
        &rendering,
        &start,
        &mut places,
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
        // The page's other end continues from the cursor that opened it.
        let mut cursor = match &opened {
            Some(opened) if start.place.as_ref() == Some(place) => opened.clone(),
            _ => {
                let row = places.row(place);
                let mut at = *place;
                at.selection.row = 0;
                PageCursor {
                    session_read: row.session_read,
                    versions: row.versions.unwrap_or(versions),
                    position: PagePosition::Record {
                        start_row: row.row,
                        place: at,
                        history_seed,
                        within: places.within(place).map(Box::new),
                    },
                    target: String::new(),
                    digest: String::new(),
                    alternates: request.alternates.clone(),
                    direction,
                }
            }
        };
        cursor.target.clone_from(target);
        cursor.digest.clone_from(&digest);
        cursor.direction = direction;
        next_call(services, request, cursor.seal(&key), operation)
            .map_err(|e| PageError::Serialization(e.to_string()))
    };
    let page = pager.finish_records(footer, start.place, continue_at)?;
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
    validate_delivery(request)?;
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
    prepared(
        reader,
        services,
        operation,
        request,
        |compiled, snapshot, header| {
            let record = matches!(snapshot.selection, BundleSelection::Query { .. });
            let execute = || {
                rows_stream(
                    operation,
                    reader,
                    services,
                    request,
                    &match compiled.history {
                        Some(history) => rows::Rows::SavedQuery(compiled.selection, history),
                        None => rows::Rows::Selection(compiled.selection),
                    },
                    snapshot,
                    header,
                    None,
                    compiled.footer(reader, &request.options, operation)?,
                    output,
                    !record,
                )
            };
            if record {
                let footer =
                    record_stream(reader, services, operation, request, compiled, execute)?;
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
    selected: &rows::Rows<'_>,
    snapshot: ReadSnapshot,
    header: ReadHeader,
    object_facts: Option<&LayoutFacts>,
    mut footer: ReadFooter,
    output: &mut dyn Write,
    complete: bool,
) -> Result<ReadFooter, Error> {
    let ready_attachment = |at: &AttachmentPlace| services.attachment_call(reader, at);
    let rendering = Rendering {
        assess_method: &|method| services.assess_method(reader, operation, method),
        check_claim: &|check| services.check_claim(reader, operation, check),
        request,
        operation,
        alternates: &request.alternates,
        at: snapshot.ran_at,
        target: &request.target,
        options: &request.options,
        ready_attachment: &ready_attachment,
        page: false,
        object_facts,
        history_seed: selected.history().map(|history| history.seed),
    };
    let check = || still_wanted(reader);
    let header = ReadHeader {
        snapshot: Some(Box::new(snapshot)),
        options: Some(Box::new(request.options.clone())),
        ..header
    };
    let mut stream = output::Stream::begin(output, &check, &header)?;
    if let Some(text) = layout_facts::annotation_notice(&request.options) {
        stream.item(ReadItem {
            source: Source::record(&request.target),
            kind: ItemKind::Text { text },
        })?;
    }
    let mut blobs = if request.delivery == ReadDelivery::Bundle {
        let mut blobs = blobs::Blobs::new(reader)?;
        // An entire kept result includes its original Save, even if no
        // occurrence selected a row. A row address never exports its peers.
        if request.options.annotations()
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
    let mut emitted = HashSet::new();
    rows::visit_rows(
        reader,
        selected,
        &rendering,
        &rows::RowStart {
            row: None,
            place: None,
            within: None,
            session_read: None,
            direction: ReadDirection::After,
        },
        &mut rows::Places::default(),
        &mut footer,
        &mut |part| {
            match part {
                Emission::Item(_, _, item) => stream.item(item)?,
                Emission::Session { reading, .. } => {
                    reading.stream_into(
                        reader,
                        services,
                        operation,
                        &mut stream,
                        Some(&mut emitted),
                        None,
                    )?;
                }
                Emission::Record(record, attachments) => {
                    stream.record(record)?;
                    if let Some(blobs) = &mut blobs {
                        blobs.record(record, attachments, &mut stream, &check)?;
                        if let Some(original) = record.record() {
                            if request.options.with_vectors
                                && let polylogue_model::bundle::Record::Message(message) = original
                            {
                                blobs.vectors(message, &mut stream, &check)?;
                            }
                            authored::related(reader, original, &request.options, |related| {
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
