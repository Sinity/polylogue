//! Session readings over transcript lines. A reading is composed once
//! ([`SessionReading::open`]): its parts, its binding to the accepted start, the
//! entries the view shows, its header and the lines that open it. Two
//! drivers lay out its entries through the same steps: a page
//! ([`cut::page`]) reads the entries its budget holds and puts the
//! continuation in its footer; a stream reads them all in windows.
//!
//! Where a page sits among the shown entries, and the counts a reading
//! shows, come from the counts the writer stores per entry class, so a page
//! reads its own entries and the bodies of its messages and events, not the
//! entries before it. A continuation names its first entry by key and binds
//! the rewrite version of every composed session, so appends never stale it
//! and rewrites always do. Nothing is written.
use super::{ReadRequest, layout_facts, output};
use crate::{Error, ReadServices, still_wanted};
use polylogue_model::Reason;
use polylogue_model::{MessageId, Reference, SessionId, bundle::Record, read::*};
use polylogue_store::Reader;
use polylogue_store::requests::{RequestAttribution, ShapeEvidence};
use polylogue_store::selection::SESSION_RESPONSE_FIELDS;
use std::collections::HashSet;
use std::sync::Arc;

mod bind;
mod compose;
mod cut;
mod entries;
mod lay_out;
mod markdown;
mod range;
mod window;
use compose::ComposedSession;
use entries::ShownEntries;

/// What a session read covers.
pub(super) struct Scope {
    pub session: SessionId,
    /// For a message or message range: the first and last message read.
    pub range: Option<(MessageId, MessageId)>,
    /// `root:SESSION`: the logical session the root names.
    pub logical: bool,
    pub selected: Option<Source>,
}

impl Scope {
    /// A context is anchored by one selected message, or a session's latest.
    pub(super) fn has_context_anchor(&self) -> bool {
        self.range
            .as_ref()
            .is_none_or(|(first, last)| first == last)
    }
}

/// The session read a reference names, when it names one. `root:REF` names
/// the logical session whose root is REF.
pub(super) fn scope(reader: &Reader<'_>, target: &str) -> Result<Option<Scope>, Error> {
    if let Some(root) = target.strip_prefix("root:") {
        let reference =
            Reference::parse(&format!("session:{root}")).map_err(|error| Reason::BadReference {
                text: target.to_owned(),
                problem: error.to_string(),
            })?;
        let Reference::Session(session) = reference else {
            return Err(Reason::RootNamesSession {}.into());
        };
        return Ok(Some(Scope {
            session,
            range: None,
            logical: true,
            selected: None,
        }));
    }
    let Ok(reference) = Reference::parse(target) else {
        return Ok(None);
    };
    let session_of = |message: &MessageId| -> Result<SessionId, Error> {
        reader
            .message_session(message)?
            .ok_or_else(|| Error::not_found(format!("no message {message}")))
    };
    Ok(match reference {
        Reference::Session(session) => Some(Scope {
            session,
            range: None,
            logical: false,
            selected: None,
        }),
        Reference::Message(message) => {
            let message = reader.canonical_message_id(&message)?;
            Some(Scope {
                session: session_of(&message)?,
                range: Some((message.clone(), message)),
                logical: false,
                selected: None,
            })
        }
        Reference::MessageRange { first, last } => {
            let first = reader.canonical_message_id(&first)?;
            let last = reader.canonical_message_id(&last)?;
            let session = session_of(&first)?;
            if session_of(&last)? != session {
                return Err(Reason::RangeAcrossSessions {}.into());
            }
            Some(Scope {
                session,
                range: Some((first, last)),
                logical: false,
                selected: None,
            })
        }
        Reference::Block { .. } | Reference::ToolCall(..) | Reference::Span { .. } => {
            if let Reference::Span { container, .. } = &reference
                && !matches!(
                    container.as_ref(),
                    Reference::Message(_) | Reference::Block { .. } | Reference::ToolCall(..)
                )
            {
                return Ok(None);
            }
            let source = reader
                .reading_item(&reference)?
                .ok_or_else(|| Error::not_found(format!("no item {reference}")))?;
            let (Some(message), Some(session)) = (&source.message, &source.source_session) else {
                return Err(Error::internal(
                    "the selected item has no containing message",
                ));
            };
            Some(Scope {
                session: session.clone(),
                range: Some((message.clone(), message.clone())),
                logical: false,
                selected: Some(source),
            })
        }
        _ => None,
    })
}

/// The original written endpoint of a message selection. A range's ending
/// record names the context when both endpoints resolve to one message.
fn context_message(target: &str) -> Option<MessageId> {
    match Reference::parse(target).ok()? {
        Reference::Message(message) | Reference::MessageRange { last: message, .. } => {
            Some(message)
        }
        _ => None,
    }
}

/// A stored session's display title and header kind.
pub(super) fn title_and_kind(
    reader: &Reader<'_>,
    session: &SessionId,
) -> Result<(ValueState<String>, HeaderKind), Error> {
    let stored = reader
        .session(session)?
        .ok_or_else(|| Error::not_found(format!("no session {session}")))?;
    let title = reader
        .display_title(session)?
        .map(ValueState::known)
        .unwrap_or_default();
    Ok((
        title,
        HeaderKind::Session {
            session: Box::new(stored),
        },
    ))
}

/// The fields of the sessions unit a session reading's header states, in
/// the order it states them. `cost_complete` says whether `cost` is the
/// whole of it; `subagent_cost` is the sessions below it in the spawn tree,
/// so that no reader subtracts one money value from another.
const HEADER_FIELDS: &[&str] = &[
    "started",
    "last_active",
    "wall_span",
    "clustered_time",
    "model",
    "messages",
    "human_prompts",
    "tool_calls",
    "errors",
    "cost",
    "cost_complete",
    "subagent_cost",
    "live",
];

/// The header fields read from the session's stored summary, which cost
/// the same for a session of any length while it is current.
const SUMMARY_FIELDS: &[&str] = &[
    "started",
    "last_active",
    "wall_span",
    "clustered_time",
    "messages",
    "human_prompts",
    "tool_calls",
    "errors",
    "live",
];

/// The SQLite steps one header statement may spend before its figures are
/// deferred: a page of a reading costs what the page holds, not what the
/// session or its subagent tree holds. The summary's fields of a current
/// session stay far below it at any length; a field that reads every
/// response passes it at a few thousand messages.
pub const FIGURE_STEPS: u64 = 25_000;

/// The session's figures for a reading's header: its summary as the
/// sessions unit computes it, each figure under its field's name with its
/// column's unit, then its current tags and its provider page. A value the
/// summary does not hold is unknown, never zero. Every surface shows these,
/// so none computes a session's counts or cost for itself.
///
/// Under a deadline the summary and each response field have separate
/// allowances of [`FIGURE_STEPS`]. A response field that needs more and
/// those after it are deferred with the command that computes them. With
/// the deadline lifted all response fields can share one scan.
pub(super) fn figures(
    reader: &Reader<'_>,
    session: &SessionId,
    options: &ReadOptions,
    operation: &crate::operation::Context,
) -> Result<Vec<Figure>, Error> {
    let mut read: Vec<Option<polylogue_store::selection::SessionField>> =
        HEADER_FIELDS.iter().map(|_| None).collect();
    let mut deferred = vec![false; HEADER_FIELDS.len()];
    let limit = polylogue_store::read::limit::ReadLimit::current()
        .filter(|limit| limit.deadline().is_some());
    let mut groups = vec![SUMMARY_FIELDS];
    if limit.is_some() {
        groups.extend(SESSION_RESPONSE_FIELDS.iter().map(std::slice::from_ref));
    } else {
        groups.push(SESSION_RESPONSE_FIELDS);
    }
    // Once one row field needs more than its allowance, the costlier ones
    // after it would too: they are deferred without reading.
    let mut rows_deferred = false;
    for group in groups {
        let row_field = !std::ptr::eq(group, SUMMARY_FIELDS);
        let fields = if row_field && rows_deferred {
            None
        } else {
            let project = || reader.session_fields(session, group, &operation.clock);
            match &limit {
                Some(limit) => limit.within_steps(FIGURE_STEPS, project)?,
                None => Some(project()?),
            }
        };
        rows_deferred |= row_field && fields.is_none();
        for name in group {
            let at = HEADER_FIELDS
                .iter()
                .position(|field| field == name)
                .expect("a header field");
            match &fields {
                Some(fields) => {
                    read[at] = fields.iter().find(|field| field.name == *name).cloned();
                }
                None => deferred[at] = true,
            }
        }
    }
    let mut figures: Vec<Figure> = HEADER_FIELDS
        .iter()
        .zip(read)
        .zip(deferred)
        .filter_map(|((name, field), deferred)| {
            if deferred {
                return Some(Figure::deferred(name, session));
            }
            let field = field?;
            Some(Figure {
                name: field.name,
                value: if field.value.is_null() {
                    ValueState::Unknown { reason: None }
                } else {
                    ValueState::known(field.value)
                },
                unit: field.unit.map(str::to_owned),
            })
        })
        .collect();
    let tags: Vec<String> = super::layout_facts::annotations(
        reader,
        &polylogue_model::Reference::Session(session.clone()),
        operation.invocation().at,
        options.annotation_at(),
    )?
    .into_iter()
    .filter(|mark| mark.kind == "tag")
    .filter_map(|mark| {
        let name = mark.key?;
        Some(match mark.value.get("value").unwrap_or(&mark.value) {
            serde_json::Value::Null => name,
            serde_json::Value::String(value) => format!("{name}:{value}"),
            value => format!("{name}:{value}"),
        })
    })
    .collect();
    figures.push(Figure {
        name: "tags".into(),
        value: ValueState::known(serde_json::json!(tags)),
        unit: None,
    });
    let short = reader
        .short_session_references(std::slice::from_ref(session))?
        .pop();
    figures.push(Figure {
        name: "short_reference".into(),
        value: short.map_or(ValueState::Unknown { reason: None }, |short| {
            ValueState::known(short.into())
        }),
        unit: None,
    });
    figures.push(Figure {
        name: "url".into(),
        value: Reader::conversation_url(session).map_or(ValueState::NotApplicable, |url| {
            ValueState::known(url.into())
        }),
        unit: None,
    });
    Ok(figures)
}

/// A session reading's header, its clock times in the logical-day zone as
/// listings show them. A reading of one physical session adds its
/// [`figures`]; a logical reading's header counts what it joins instead.
pub(super) fn header(
    reader: &Reader<'_>,
    session: &SessionId,
    target: &str,
    options: &ReadOptions,
    operation: &crate::operation::Context,
) -> Result<ReadHeader, Error> {
    let (title, kind) = title_and_kind(reader, session)?;
    Ok(make_header(target, options, operation, title, kind))
}

fn make_header(
    target: &str,
    options: &ReadOptions,
    operation: &crate::operation::Context,
    title: ValueState<String>,
    kind: HeaderKind,
) -> ReadHeader {
    ReadHeader {
        target: target.to_owned(),
        view: options.view,
        title,
        kind,
        figures: Vec::new(),
        zone: Some(operation.clock.day.zone_name().to_owned()),
        snapshot: None,
        options: None,
    }
}

/// A session reading composed from one pinned reader, before any of its
/// entries is laid out.
pub(super) struct SessionReading {
    /// The request as accepted: its seen marks bound to every physical owner.
    request: ReadRequest,
    /// An explicit start in the prefix makes that prefix part of the layout.
    layout: Option<ReadOptions>,
    /// The request a continuation repeats: a historical context bound to
    /// its message, else the accepted request.
    continuation: ReadRequest,
    scope: Scope,
    addressed: Reference,
    composed: ComposedSession,
    runs: compose::Runs,
    header: ReadHeader,
    /// The lines that open the reading, before its first entry.
    lead: Vec<ReadItem>,
    omission: Option<PositionedItem>,
    selection: Option<PositionedItem>,
}

struct PositionedItem {
    place: (usize, usize),
    after: bool,
    item: ReadItem,
}

/// Retry before using a snapshot that had to be released for a summary.
/// The cursor and the accepted start are checked again before reading from
/// the new snapshot.
pub(super) fn with_snapshot<T>(
    reader: &Reader<'_>,
    request: &ReadRequest,
    operation: &crate::operation::Context,
    scope: Scope,
    mut read: impl FnMut(&ReadRequest, Scope) -> Result<T, Error>,
) -> Result<T, Error> {
    let mut first_scope = Some(scope);
    reader.with_transcript(
        || {
            if let Some(scope) = first_scope.take() {
                return read(request, scope);
            }
            let mut request = request.clone();
            super::resolve_start(reader, operation, &mut request)?;
            super::validate_at(reader, &request)?;
            let scope = self::scope(reader, &request.target)?
                .ok_or_else(|| Error::not_found(&request.target))?;
            read(&request, scope)
        },
        |error| match error {
            Error::Store(error) => Some(error),
            _ => None,
        },
    )
}

impl SessionReading {
    /// Compose, bind to the accepted start, choose the shown runs, and
    /// prepare the header and lead lines. `opened` is the verified cursor
    /// of a continuation page.
    pub(super) fn open(
        reader: &Reader<'_>,
        request: &ReadRequest,
        operation: &crate::operation::Context,
        resolved: Scope,
        opened: Option<&PageCursor>,
    ) -> Result<Self, Error> {
        let options = &request.options;
        // Only an authenticated continuation may carry the original root's
        // physical option onto its already-bound message selector.
        let bound_physical =
            opened.is_some() && options.view == View::Context && options.annotation_at().is_some();
        if options.physical && !request.target.starts_with("root:") && !bound_physical {
            return Err(Reason::PhysicalNeedsRoot {}.into());
        }
        polylogue_store::read::limit::ReadLimit::set_stage("read composition");
        let addressed = bind::addressed(request, &resolved, opened);
        let scope =
            match bind::session_read(request).filter(|bound| opened.is_some() && bound.logical) {
                Some(bound) => Scope {
                    session: bound.session.clone(),
                    range: None,
                    logical: true,
                    selected: None,
                },
                None => Scope {
                    logical: resolved.logical && !options.physical,
                    ..resolved
                },
            };
        let mut composed = compose::compose(reader, &scope, options)?;
        polylogue_store::read::limit::ReadLimit::set_stage("read message selection");
        let mut accepted = request.clone();
        let inherited_from = range::trim(reader, &mut accepted, operation, &scope, &mut composed)?;
        let mut accepted = bind::bind_seen(reader, accepted, operation, &composed)?;
        // An item already binds the context to its containing message.
        let bound = if scope.selected.is_none()
            && options.view == View::Context
            && options.annotation_at().is_some()
        {
            bind::bind_context(reader, &accepted, &mut composed)?
        } else {
            None
        };
        bind::trim_start(reader, &accepted, &mut composed)?;
        still_wanted(reader)?;
        let layout = (inherited_from && !options.inherited()).then(|| {
            let mut options = options.clone();
            options.hide.retain(|item| item != "inherited");
            options.show.push("inherited".into());
            options
        });
        let options = layout.as_ref().unwrap_or(options);
        let mut runs = compose::runs(
            reader,
            &composed,
            options,
            &request.target,
            scope.selected.as_ref(),
        )?;
        let omission = window::apply(reader, &composed, &mut runs, &mut accepted, &scope.session)?;
        still_wanted(reader)?;
        polylogue_store::read::limit::ReadLimit::set_stage("read header");
        let (read_session, title) = reader
            .session_header(&scope.session)?
            .ok_or_else(|| Error::not_found(format!("no session {}", scope.session)))?;
        let inherited_messages = if !options.inherited() && options.view != View::Context {
            let mut total = 0;
            for (at, part) in composed.parts.iter().enumerate() {
                if part.inherited {
                    total += composed.count(
                        reader,
                        at,
                        (part.start, part.end),
                        EntryClass::is_header,
                    )?;
                }
            }
            total
        } else {
            0
        };
        let mut lead = lay_out::lead_items(
            &composed,
            &runs,
            options,
            &request.target,
            &read_session,
            inherited_messages,
            if options.annotations() {
                layout_facts::annotations(
                    reader,
                    &Reference::Session(read_session.id.clone()),
                    operation.invocation().at,
                    options.annotation_at(),
                )?
            } else {
                vec![]
            },
        );
        let kind = if scope.logical {
            compose::logical_header(reader, &scope.session, &composed)?
        } else {
            HeaderKind::Session {
                session: Box::new(read_session),
            }
        };
        let mut header = make_header(
            &request.target,
            options,
            operation,
            title.map(ValueState::known).unwrap_or_default(),
            kind,
        );
        if !scope.logical {
            header.figures = figures(reader, &scope.session, options, operation)?;
        }
        let omission = if let Some(omission) = omission {
            let item = ReadItem {
                source: Source::record(&request.target),
                kind: ItemKind::Omission {
                    count: ValueState::known(omission.count),
                    unit: "message".into(),
                    why: "outside the requested message window".into(),
                    continue_call: None,
                },
            };
            if options.first.unwrap_or(0) == 0 {
                lead.push(item);
                None
            } else if let Some(place) = omission.next {
                Some(PositionedItem {
                    place,
                    after: false,
                    item,
                })
            } else {
                let shown = ShownEntries::new(reader, &composed, &runs, ShowProfile::of(options))?;
                shown
                    .last_before((usize::MAX, usize::MAX))?
                    .map(|entry| PositionedItem {
                        place: entry.place(),
                        after: true,
                        item,
                    })
            }
        } else {
            None
        };
        let selection = scope
            .selected
            .as_ref()
            .map(|source| selected_item(reader, &composed, &runs, options, source))
            .transpose()?
            .flatten();
        Ok(Self {
            continuation: bound.unwrap_or_else(|| accepted.clone()),
            request: accepted,
            layout,
            scope,
            addressed,
            composed,
            runs,
            header,
            lead,
            omission,
            selection,
        })
    }

    fn layout_options(&self) -> &ReadOptions {
        self.layout.as_ref().unwrap_or(&self.request.options)
    }

    /// The entries the reading shows, in order.
    fn shown<'r>(&'r self, reader: &'r Reader<'r>) -> Result<ShownEntries<'r, 'r>, Error> {
        ShownEntries::new(
            reader,
            &self.composed,
            &self.runs,
            ShowProfile::of(self.layout_options()),
        )
    }

    /// The items of `entries`, laid out and decorated in reading order, one
    /// list per entry; with `originals`, the source record each entry's
    /// message or event comes from, beside its first entry.
    #[allow(clippy::too_many_arguments)]
    fn lay_out(
        &self,
        reader: &Reader<'_>,
        services: &impl ReadServices,
        shown: &ShownEntries<'_, '_>,
        entries: &[entries::PageEntry],
        operation: &crate::operation::Context,
        cache: &mut Option<lay_out::PreparedRecord>,
        originals: bool,
    ) -> Result<lay_out::LaidOut, Error> {
        polylogue_store::read::limit::ReadLimit::set_stage("read page entries");
        let options = self.layout_options();
        let mut laid = lay_out::lay_out(
            reader,
            services,
            &self.composed,
            &self.runs,
            entries,
            options,
            operation.invocation().at,
            cache,
            self.request.start.uses_seen(),
            originals,
        )?;
        still_wanted(reader)?;
        lay_out::decorate(
            services,
            reader,
            &self.composed,
            shown,
            entries,
            &mut laid.items,
            options,
            operation,
        )?;
        for positioned in [&self.omission, &self.selection].into_iter().flatten() {
            if let Some(slot) = entries
                .iter()
                .position(|entry| entry.place() == positioned.place)
            {
                let items = &mut laid.items[slot];
                if positioned.after {
                    items.push(positioned.item.clone());
                } else {
                    items.insert(0, positioned.item.clone());
                }
            }
        }
        still_wanted(reader)?;
        Ok(laid)
    }
}

/// One page of a session reading and the seen marks its display leaves.
/// Place the mark at the selected block, or at its message header when the
/// view hides that block. Choosing the place before paging shows it once.
fn selected_item(
    reader: &Reader<'_>,
    composed: &ComposedSession,
    runs: &compose::Runs,
    options: &ReadOptions,
    source: &Source,
) -> Result<Option<PositionedItem>, Error> {
    let (Some(message), Some(session)) = (&source.message, &source.source_session) else {
        return Ok(None);
    };
    let shown = ShownEntries::new(reader, composed, runs, ShowProfile::of(options))?;
    for (part, range) in composed.parts.iter().enumerate() {
        if &range.session != session {
            continue;
        }
        for block in source.block.into_iter().map(Some).chain([None]) {
            let key = EntryKey::Message {
                message: message.clone(),
                block,
            };
            let Some(seq) = reader.item_place(composed.indexes[part].pk, &key)? else {
                continue;
            };
            let place = (part, seq as usize);
            if !shown
                .first_at(place)?
                .is_some_and(|entry| entry.place() == place)
            {
                continue;
            }
            let item = ReadItem {
                source: Source {
                    inherited: range.inherited,
                    ..source.clone()
                },
                kind: ItemKind::Indicator {
                    indicator: IndicatorKind::Selected,
                    text: format!("selected {}", source.reference),
                    expand: None,
                },
            };
            return Ok(Some(PositionedItem {
                place,
                after: block.is_none(),
                item,
            }));
        }
    }
    Ok(None)
}

pub(super) fn page(
    reader: &Reader<'_>,
    services: &impl ReadServices,
    request: &ReadRequest,
    operation: &Arc<crate::operation::Context>,
    scope: Scope,
) -> Result<(ReadPage, Vec<polylogue_model::user::SeenMark>, Reference), Error> {
    let (_, limits, digest) = super::page_terms(request);
    let key = super::cursor_seal(reader)?;
    let opened = request
        .cursor
        .as_deref()
        .map(|text| {
            let opened = PageCursor::open(text, &key).map_err(super::cursor_failure)?;
            opened
                .check(&request.target, &digest)
                .map_err(super::cursor_failure)?;
            Ok::<_, Error>(opened)
        })
        .transpose()?;
    let reading = SessionReading::open(reader, request, operation, scope, opened.as_ref())?;
    let bound = limits.bytes.get();
    let mut room = bound;
    loop {
        let result = cut::page(
            reader,
            services,
            request,
            operation,
            &reading,
            (opened.as_ref(), &key),
            room,
        )?;
        if request.options.view != View::Raw {
            return Ok((result.0, result.1, reading.addressed));
        }
        let bytes = polylogue_render::json_bytes(&result.0)
            .map_err(Error::internal)?
            .len();
        if bytes <= bound {
            return Ok((result.0, result.1, reading.addressed));
        }
        // The ready calls depend on the chosen cut. Give their actual
        // encoded size, the snapshot and JSON structure room before
        // returning a raw page. Seen marks from a trial are never applied.
        room = room
            .checked_sub(bytes - bound)
            .filter(|room| *room > 0)
            .ok_or(Reason::BudgetBelowFraming {})?;
    }
}

/// The whole session reading as a stream, laid out window by window. Only a
/// small entry window and its current source body are held; each source
/// record goes out once, before the first item it holds.
pub(super) fn stream(
    reader: &Reader<'_>,
    services: &impl ReadServices,
    request: &ReadRequest,
    operation: &Arc<crate::operation::Context>,
    mut reading: SessionReading,
    output: &mut dyn std::io::Write,
) -> Result<ReadFooter, Error> {
    let attribution = reading.runs.request.take();
    let shown = reading.shown(reader)?;
    let check = || still_wanted(reader);
    let mut header = reading.header.clone();
    header.snapshot = Some(Box::new(super::addressed_snapshot(
        reader,
        services,
        request,
        operation,
        reading.addressed.clone(),
    )?));
    header.options = Some(Box::new(request.options.clone()));
    let mut stream = output::Stream::begin(output, &check, &header)?;
    let mut emitted = HashSet::new();
    // A composed header does not replace its physical sources' metadata. The
    // main session may occur again in the parts; send its original only once.
    let session = &reading.scope.session;
    for id in
        std::iter::once(session).chain(reading.composed.parts.iter().map(|part| &part.session))
    {
        if emitted.insert(format!("session:{id}")) {
            stream.record(&ReadRecord::Original {
                record: Box::new(super::records::session_record(reader, id)?),
                parts: vec![],
            })?;
        }
    }
    if let Some((_, RequestAttribution::Recorded(request))) = attribution {
        // The source records can follow the selected response in the
        // transcript, so the ordinary context membership need not include them.
        let shape = match request.shape {
            ShapeEvidence::Recorded(shape) => Some(*shape),
            _ => None,
        };
        for event in std::iter::once(request.request).chain(shape) {
            if emitted.insert(event.reference.clone()) {
                stream.record(&ReadRecord::Original {
                    record: Box::new(Record::Event(event)),
                    parts: vec![],
                })?;
            }
        }
    }
    for item in &reading.lead {
        stream.record(&ReadRecord::Presentation {
            parts: vec![ReadPart::Item(item.clone())],
        })?;
    }
    let mut blobs = (request.delivery == ReadDelivery::Bundle)
        .then(|| super::blobs::Blobs::new(reader))
        .transpose()?;
    let mut cache = None;
    let mut from = shown.start();
    loop {
        check()?;
        let window = shown.page_after(from, u64::MAX, entries::FIRST_WINDOW)?;
        if window.entries.is_empty() {
            break;
        }
        let laid = reading.lay_out(
            reader,
            services,
            &shown,
            &window.entries,
            operation,
            &mut cache,
            true,
        )?;
        let mut records = laid.records.into_iter().peekable();
        for (slot, items) in laid.items.into_iter().enumerate() {
            if records.peek().is_some_and(|(at, _, _)| *at == slot) {
                let (_, record, attachments) =
                    records.next().expect("the slot has its prepared record");
                let reference = record
                    .record()
                    .and_then(Record::reference)
                    .ok_or_else(|| Error::internal("a composed source has no reference"))?;
                if emitted.insert(reference.to_owned()) {
                    // An inherited message can belong to a session outside
                    // the display parts. Include the header that owns its order.
                    let source_session = match record.record() {
                        Some(Record::Message(row)) => Some(&row.owner),
                        Some(Record::Event(row)) => row.event.session.as_ref(),
                        _ => None,
                    };
                    if let Some(id) = source_session
                        && emitted.insert(format!("session:{id}"))
                    {
                        stream.record(&ReadRecord::Original {
                            record: Box::new(super::records::session_record(reader, id)?),
                            parts: vec![],
                        })?;
                    }
                    stream.record(&record)?;
                    if let Some(blobs) = &mut blobs {
                        blobs.record(&record, attachments.as_deref(), &mut stream, &check)?;
                    }
                }
            }
            for item in items {
                stream.record(&ReadRecord::Presentation {
                    parts: vec![ReadPart::Item(item)],
                })?;
            }
        }
        match window.next {
            Some(next) => from = next.place(),
            None => break,
        }
    }
    check()?;
    stream.finish(ReadFooter::default())
}

#[cfg(test)]
mod tests;
