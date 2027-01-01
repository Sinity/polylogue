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
use polylogue_store::selection::ProviderPage;
use std::collections::HashSet;
use std::sync::Arc;

mod as_of;
mod bind;
mod compose;
mod cut;
mod entries;
mod lay_out;
mod range;
mod window;
use compose::ComposedSession;
pub(crate) use entries::PageEntry;
use entries::ShownEntries;

/// What a session read covers.
#[derive(Clone)]
pub(super) struct Scope {
    pub session: SessionId,
    /// For a message or message range: the first and last message read.
    pub range: Option<(MessageId, MessageId)>,
    /// `root:SESSION`: the logical session the root names.
    pub logical: bool,
    /// The items inside its message a reading marks: more than one when
    /// neighbouring rows of a selection name items of one message.
    pub selected: Vec<Source>,
}

/// The rows beside one row of a selection, when they read messages of the
/// same session, and what is known of the row itself.
#[derive(Clone, Copy, Default)]
pub(super) struct Neighbours<'a> {
    pub before: Option<&'a (MessageId, MessageId)>,
    pub after: Option<&'a (MessageId, MessageId)>,
    /// The reading starts at the hit a word search's listing shows.
    pub from_hit: bool,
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
pub(super) fn scope(reader: &Reader<'_>, request: &ReadRequest) -> Result<Option<Scope>, Error> {
    let target = request.target.as_str();
    if request.references.is_none()
        && let Some(root) = target.strip_prefix("root:")
    {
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
            selected: Vec::new(),
        }));
    }
    let Ok(reference) = request.reference() else {
        return Ok(None);
    };
    reference_scope(reader, reference)
}

pub(super) fn reference_scope(
    reader: &Reader<'_>,
    reference: Reference,
) -> Result<Option<Scope>, Error> {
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
            selected: Vec::new(),
        }),
        Reference::Message(message) => {
            let message = reader.canonical_message_id(&message)?;
            Some(Scope {
                session: session_of(&message)?,
                range: Some((message.clone(), message)),
                logical: false,
                selected: Vec::new(),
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
                selected: Vec::new(),
            })
        }
        reference if reference.is_message_item() => {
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
                selected: vec![source],
            })
        }
        _ => None,
    })
}

/// The original written endpoint of a message selection. A range's ending
/// record names the context when both endpoints resolve to one message.
fn context_message(request: &ReadRequest) -> Option<MessageId> {
    match request.reference().ok()? {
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

/// The header fields that depend on the session's responses, cheapest
/// first: costs come from its stored token sums while they are current, and
/// `model` can read every message without a proven majority.
const RESPONSE_FIELDS: &[&str] = &["cost", "cost_complete", "subagent_cost", "model"];

/// The parties of a session's time its header names. A session has one for
/// every distinct command it ran, and the header is part of every page.
const HEADER_PARTIES: usize = 8;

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
/// those after it are deferred with the command that computes them.
pub(super) fn figures(
    reader: &Reader<'_>,
    session: &SessionId,
    options: &ReadOptions,
    operation: &crate::operation::Context,
    ranged: bool,
) -> Result<Vec<Figure>, Error> {
    let mut read: Vec<Option<polylogue_store::selection::SessionField>> =
        HEADER_FIELDS.iter().map(|_| None).collect();
    let mut deferred = vec![false; HEADER_FIELDS.len()];
    let limit = polylogue_store::read::limit::ReadLimit::current()
        .filter(|limit| limit.deadline().is_some());
    let groups =
        std::iter::once(SUMMARY_FIELDS).chain(RESPONSE_FIELDS.iter().map(std::slice::from_ref));
    // Once one row field needs more than its allowance, the costlier ones
    // after it would too: they are deferred without reading.
    let mut rows_deferred = false;
    for group in groups {
        let row_field = !std::ptr::eq(group, SUMMARY_FIELDS);
        // The subtree is outside a message range. Deferring that one
        // figure says nothing about the cost of the session's own model.
        let outside = ranged
            && limit.is_some()
            && group == ["subagent_cost"]
            && !rows_deferred
            && reader.has_spawns(session)?;
        let fields = if outside || (row_field && rows_deferred) {
            None
        } else {
            let project = || reader.session_fields(session, group, &operation.clock);
            match &limit {
                Some(limit) => limit.within_steps(FIGURE_STEPS, project)?,
                None => Some(project()?),
            }
        };
        rows_deferred |= row_field && !outside && fields.is_none();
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
    // Where most of the time went, from the same stored reply `| measure
    // time` returns whole: the largest parties' milliseconds, largest first.
    // Behind is unknown.
    let parties = polylogue_store::measure::time::stored_time(reader, session)?.map(|time| {
        let mut parties = time.parties;
        parties.retain(|part| part.ms > 0);
        parties.sort_by(|a, b| b.ms.cmp(&a.ms).then_with(|| a.party.cmp(&b.party)));
        parties.truncate(HEADER_PARTIES);
        parties
    });
    figures.push(Figure {
        name: "time_parties".into(),
        value: parties.map_or(ValueState::Unknown { reason: None }, |parties| {
            ValueState::known(serde_json::json!(parties))
        }),
        unit: Some("ms".into()),
    });
    if let Some(retrieval) = reader.retrieval(session)? {
        figures.push(Figure {
            name: "retrieved".into(),
            value: ValueState::known(serde_json::json!(retrieval)),
            unit: None,
        });
    }
    if let Some(usage) = reader.hosted_usage(session)? {
        figures.push(Figure {
            name: "hosted_usage".into(),
            value: ValueState::known(serde_json::json!(usage)),
            unit: None,
        });
    }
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
        value: match reader.provider_page(session)? {
            ProviderPage::Known(url) => ValueState::known(url.into()),
            ProviderPage::None => ValueState::NotApplicable,
            ProviderPage::Pending => ValueState::Unknown {
                reason: Some("the session's summary is pending".into()),
            },
        },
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
    /// An explicit target can require an otherwise hidden prefix or branch.
    layout: Option<ReadOptions>,
    /// The request a continuation repeats: a historical context bound to
    /// its message, else the accepted request.
    continuation: ReadRequest,
    scope: Scope,
    addressed: Reference,
    composed: ComposedSession,
    runs: compose::Runs,
    membership: lay_out::Membership,
    /// The lines that open the reading, before its first entry.
    lead: Vec<ReadItem>,
    omission: Option<PositionedItem>,
    selection: Vec<PositionedItem>,
}

struct PositionedItem {
    place: (usize, usize),
    after: bool,
    item: ReadItem,
}

impl SessionReading {
    /// Compose, bind to the accepted start and choose the shown runs.
    /// `opened` is the verified cursor of a continuation page. `kept` is the
    /// reading of the row before in a joint reading.
    fn open(
        reader: &Reader<'_>,
        request: &ReadRequest,
        operation: &crate::operation::Context,
        resolved: Scope,
        opened: Option<&PageCursor>,
        neighbours: Neighbours<'_>,
        kept: Option<Self>,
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
                    selected: Vec::new(),
                },
                None => Scope {
                    logical: resolved.logical && !options.physical,
                    ..resolved
                },
            };
        let mut composed = compose::compose(
            reader,
            &scope,
            options,
            neighbours,
            kept.map(|kept| kept.composed),
        )?;
        polylogue_store::read::limit::ReadLimit::set_stage("read message selection");
        let mut accepted = request.clone();
        let inherited_from = range::trim(reader, &mut accepted, operation, &scope, &mut composed)?;
        if neighbours.from_hit {
            composed.gap = composed
                .parts
                .iter()
                .find(|part| part.session == scope.session && part.start < part.end)
                .map(|part| (0, part.start));
        }
        let mut accepted = bind::bind_seen(reader, accepted, operation, &composed)?;
        // An item already binds the context to its containing message.
        let bound = if scope.selected.is_empty()
            && options.view == View::Context
            && options.annotation_at().is_some()
        {
            bind::bind_context(reader, &accepted, &mut composed)?
        } else {
            None
        };
        bind::trim_start(reader, &accepted, &mut composed)?;
        still_wanted(reader)?;
        let explicit_message = scope
            .range
            .as_ref()
            .is_some_and(|(first, last)| first == last)
            && options.around.unwrap_or(0) == 0
            && options.view != View::Context
            && !options.hide.iter().any(|name| name == "branches")
            && !options.branches();
        let show_prefix = inherited_from && !options.inherited();
        let layout = (show_prefix || explicit_message).then(|| {
            let mut options = options.clone();
            if show_prefix {
                options.hide.retain(|item| item != "inherited");
                options.show.push("inherited".into());
            }
            if explicit_message {
                options.show.push("branches".into());
            }
            options
        });
        let options = layout.as_ref().unwrap_or(options);
        let mut runs = compose::runs(reader, &composed, options, request, scope.selected.first())?;
        let omission = window::apply(reader, &composed, &mut runs, &mut accepted, &scope.session)?;
        still_wanted(reader)?;
        // The pager hashes each item's source, including opening lines. Cite the
        // bound context message from the first page, even when the header names
        // the session or root that selected it.
        let continuation = bound.unwrap_or_else(|| accepted.clone());
        let mut lead = Vec::new();
        if let Some(gap) = composed.gap
            && let Some(part) = composed
                .parts
                .iter()
                .position(|part| part.session == scope.session)
        {
            let profile = ShowProfile::of(options);
            let count = composed.count(reader, part, gap, |class| {
                class.is_header() && profile.shows(class)
            })?;
            if count > 0 {
                lead.push(ReadItem {
                    source: Source::record(&continuation.target),
                    kind: ItemKind::Omission {
                        count: ValueState::known(count),
                        unit: "message".into(),
                        why: if neighbours.from_hit {
                            "before the hit the search lists"
                        } else {
                            "between the selected rows"
                        }
                        .into(),
                        continue_call: None,
                    },
                });
            }
        }
        let omission = if let Some(omission) = omission {
            let item = ReadItem {
                source: Source::record(&continuation.target),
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
            .iter()
            .filter_map(|source| {
                selected_item(reader, &composed, &runs, options, source).transpose()
            })
            .collect::<Result<_, _>>()?;
        Ok(Self {
            continuation,
            request: accepted,
            layout,
            scope,
            addressed,
            membership: lay_out::Membership::new(&composed, &runs),
            composed,
            runs,
            lead,
            omission,
            selection,
        })
    }

    /// One row of a selection read as its own session reading, beside its
    /// neighbours. Rows after the first of a session continue under its card.
    pub(super) fn for_row(
        reader: &Reader<'_>,
        request: &ReadRequest,
        operation: &crate::operation::Context,
        scope: Scope,
        neighbours: Neighbours<'_>,
        kept: Option<Self>,
    ) -> Result<Self, Error> {
        let mut reading = Self::open(reader, request, operation, scope, None, neighbours, kept)?;
        if neighbours.before.is_none() {
            reading.introduce(reader, operation)?;
        }
        Ok(reading)
    }

    /// Open with the session's card and what the reading leaves out of its
    /// lineage. The session as stored and its display title.
    fn introduce(
        &mut self,
        reader: &Reader<'_>,
        operation: &crate::operation::Context,
    ) -> Result<(polylogue_model::Session, Option<String>), Error> {
        polylogue_store::read::limit::ReadLimit::set_stage("read header");
        let id = &self.scope.session;
        let (session, title) = reader
            .session_header(id)?
            .ok_or_else(|| Error::not_found(format!("no session {id}")))?;
        let options = self.layout_options();
        let mut inherited_messages = 0;
        if !options.inherited() && options.view != View::Context {
            for (at, part) in self.composed.parts.iter().enumerate() {
                if part.inherited {
                    inherited_messages += self.composed.count(
                        reader,
                        at,
                        (part.start, part.end),
                        EntryClass::is_header,
                    )?;
                }
            }
        }
        let annotations = if options.annotations() {
            layout_facts::annotations(
                reader,
                &Reference::Session(session.id.clone()),
                operation.invocation().at,
                options.annotation_at(),
            )?
        } else {
            vec![]
        };
        // The read session's card opens the reading, with whether its lineage
        // composed without a problem.
        let card = ReadItem {
            source: Source::record(format!("session:{}", session.id)),
            kind: ItemKind::Card {
                card: Box::new(Card::Session {
                    annotations,
                    session: Box::new(session.clone()),
                    lineage_complete: ValueState::known(self.composed.issues.is_empty()),
                    open: None,
                }),
            },
        };
        let lead = lay_out::lead_items(
            &self.composed,
            &self.runs,
            options,
            &self.continuation.target,
            card,
            inherited_messages,
            &compose::shown_elsewhere(reader, &self.composed)?,
        );
        self.lead.splice(0..0, lead);
        Ok((session, title))
    }

    // Fetch removed prose only for the opening lines this page actually visits.
    fn opening_len(&self) -> usize {
        self.lead.len() + self.runs.left.as_ref().map_or(0, Vec::len)
    }

    fn opening_item(&self, reader: &Reader<'_>, index: usize) -> Result<ReadItem, Error> {
        if let Some(item) = self.lead.get(index) {
            return Ok(item.clone());
        }
        let source = self
            .runs
            .left
            .as_ref()
            .and_then(|left| left.get(index - self.lead.len()))
            .ok_or_else(|| Error::stale_cursor("the context difference changed"))?;
        lay_out::removed(reader, source)
    }

    /// The header of a reading of this session alone.
    fn header(
        &mut self,
        reader: &Reader<'_>,
        operation: &crate::operation::Context,
        captures: Vec<String>,
    ) -> Result<ReadHeader, Error> {
        let (session, title) = self.introduce(reader, operation)?;
        let notices = captures
            .into_iter()
            .chain(layout_facts::annotation_notice(self.layout_options()));
        self.lead.splice(
            1..1,
            notices.map(|text| ReadItem {
                source: Source::record(&self.continuation.target),
                kind: ItemKind::Text { text },
            }),
        );
        let id = &self.scope.session;
        let options = self.layout_options();
        let (kind, figures) = if self.scope.logical {
            let kind = compose::logical_header(reader, id, &self.composed)?;
            (kind, Vec::new())
        } else {
            let figures = figures(reader, id, options, operation, self.scope.range.is_some())?;
            let session = Box::new(session);
            (HeaderKind::Session { session }, figures)
        };
        Ok(ReadHeader {
            figures,
            ..make_header(
                &self.request.target,
                options,
                operation,
                title.map(ValueState::known).unwrap_or_default(),
                kind,
            )
        })
    }

    /// The rewrite versions of every session composed here.
    pub(super) fn versions(&self, reader: &Reader<'_>) -> Result<polylogue_model::BlobHash, Error> {
        Ok(PageCursor::version(&self.composed.versions(reader)?))
    }

    pub(super) fn accepted_start(&self) -> Option<&SessionRead> {
        bind::session_read(&self.request)
    }

    fn layout_options(&self) -> &ReadOptions {
        self.layout.as_ref().unwrap_or(&self.request.options)
    }

    pub(super) fn cut<'r>(&'r self, reader: &'r Reader<'r>) -> Result<SessionCut<'r>, Error> {
        let shown = ShownEntries::new(
            reader,
            &self.composed,
            &self.runs,
            ShowProfile::of(self.layout_options()),
        )?;
        Ok(SessionCut {
            reading: self,
            meter: Default::default(),
            shown,
        })
    }
}

/// A reading and the ordered entries visible in one snapshot. Pages,
/// selected rows and streams use that same reader for every record.
pub(super) struct SessionCut<'r> {
    reading: &'r SessionReading,
    meter: std::cell::Cell<Option<lay_out::MeterPrefix>>,
    shown: ShownEntries<'r, 'r>,
}

impl SessionCut<'_> {
    /// Streams keep the source record beside the first entry that uses it.
    fn lay_out(
        &self,
        services: &impl ReadServices,
        entry: &entries::PageEntry,
        operation: &crate::operation::Context,
        cache: &mut Option<lay_out::PreparedRecord>,
        originals: bool,
    ) -> Result<lay_out::LaidOut, Error> {
        polylogue_store::read::limit::ReadLimit::set_stage("read page entries");
        let reader = self.shown.reader;
        let options = self.reading.layout_options();
        let mut laid = lay_out::project(
            self,
            services,
            entry,
            operation.invocation().at,
            cache,
            originals,
        )?;
        still_wanted(reader)?;
        lay_out::decorate(self, services, entry, &mut laid.items, operation)?;
        if options.view == View::Raw {
            laid.has_payload = laid
                .items
                .iter()
                .any(|item| matches!(item.kind, ItemKind::Raw { .. }));
        }
        for positioned in self.reading.omission.iter().chain(&self.reading.selection) {
            if entry.place() == positioned.place {
                let items = &mut laid.items;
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
                    time: None,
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
    (opened, key): super::PageStart<'_>,
) -> Result<(ReadPage, Vec<polylogue_model::user::SeenMark>, Reference), Error> {
    let (_, _, digest) = super::page_terms(request);
    if let Some(opened) = opened {
        opened
            .check(&request.target, &digest)
            .map_err(super::cursor_failure)?;
    }
    let (boundary, notices) = as_of::open(reader, services, request, &scope)?;
    let reader = boundary.reader();
    let mut reading = SessionReading::open(
        reader,
        request,
        operation,
        scope,
        opened,
        Neighbours::default(),
        None,
    )?;
    // The options as executed, with a relative `at` resolved, so a page's
    // own links stay within this reading; the page budget counts them.
    let mut header = reading.header(reader, operation, notices)?;
    header.options = Some(Box::new(request.options.clone()));
    let (page, marks) = cut::page(
        &boundary,
        services,
        request,
        operation,
        &reading,
        header,
        (opened, key),
    )?;
    Ok((page, marks, reading.addressed))
}

/// The whole session reading as a stream, laid out window by window. Only a
/// small entry window and its current source body are held; each source
/// record goes out once, before the first item it holds.
pub(super) fn stream(
    reader: &Reader<'_>,
    services: &impl ReadServices,
    request: &ReadRequest,
    operation: &Arc<crate::operation::Context>,
    scope: Scope,
    output: &mut dyn std::io::Write,
) -> Result<ReadFooter, Error> {
    let (boundary, notices) = as_of::open(reader, services, request, &scope)?;
    let reader = boundary.reader();
    let mut reading = SessionReading::open(
        reader,
        request,
        operation,
        scope,
        None,
        Neighbours::default(),
        None,
    )?;
    let check = || still_wanted(reader);
    let mut header = reading.header(reader, operation, notices)?;
    header.snapshot = Some(Box::new(super::addressed_snapshot(
        boundary.source,
        services,
        request,
        operation,
        reading.addressed.clone(),
    )?));
    header.options = Some(Box::new(request.options.clone()));
    let mut stream = output::Stream::begin(output, &check, &header)?;
    let mut blobs = (request.delivery == ReadDelivery::Bundle)
        .then(|| super::blobs::Blobs::new(reader))
        .transpose()?;
    reading.stream_into(
        reader,
        services,
        operation,
        &mut stream,
        None,
        blobs.as_mut(),
    )?;
    check()?;
    stream.finish(ReadFooter {
        referenced_by: layout_facts::backlinks(
            reader,
            Some(&reading.addressed),
            &request.options,
            operation,
        )?,
        ..Default::default()
    })
}

impl SessionReading {
    /// The reading's source records and items. Only a small entry window and
    /// its current source body are held; each source record goes out once,
    /// before the first item it holds. A joint reading shares the set of
    /// physical sources across session rows, but each message row is its
    /// own occurrence, even when it names an earlier message again.
    pub(super) fn stream_into(
        &self,
        reader: &Reader<'_>,
        services: &impl ReadServices,
        operation: &crate::operation::Context,
        stream: &mut output::Stream<'_>,
        shared: Option<&mut HashSet<String>>,
        mut blobs: Option<&mut super::blobs::Blobs<'_, '_>>,
    ) -> Result<(), Error> {
        let cut = self.cut(reader)?;
        let shown = &cut.shown;
        let check = || still_wanted(reader);
        let message_row = shared.is_some()
            && self.scope.range.is_some()
            && !matches!(self.layout_options().view, View::Raw | View::Context);
        let mut local = HashSet::new();
        let emitted = if message_row {
            &mut local
        } else {
            shared.unwrap_or(&mut local)
        };
        // A composed header does not replace its physical sources' metadata. The
        // main session may occur again in the parts; send its original only once.
        let session = &self.scope.session;
        for id in
            std::iter::once(session).chain(self.composed.parts.iter().map(|part| &part.session))
        {
            if !message_row && emitted.insert(format!("session:{id}")) {
                stream.record(&ReadRecord::Original {
                    record: Box::new(super::records::session_record(reader, id)?),
                    parts: vec![],
                })?;
            }
        }
        if let Some((_, RequestAttribution::Recorded(request))) = &self.runs.request {
            // The source records can follow the selected response in the
            // transcript, so the ordinary context membership need not include them.
            if let polylogue_store::requests::History::Reconstructed { messages, .. } =
                &request.history
            {
                for message in messages {
                    if let Some(id) = message.reference.strip_prefix("event:")
                        && emitted.insert(message.reference.clone())
                    {
                        let event = reader
                            .event_record(id)?
                            .ok_or_else(|| Error::not_found(format!("no event {id}")))?;
                        stream.record(&ReadRecord::Original {
                            record: Box::new(Record::Event(event)),
                            parts: vec![],
                        })?;
                    }
                }
            }
            let shape = match &request.shape {
                ShapeEvidence::Recorded(shape) => Some(shape.as_ref()),
                _ => None,
            };
            for event in std::iter::once(&request.request).chain(shape) {
                if emitted.insert(event.reference.clone()) {
                    stream.record(&ReadRecord::Original {
                        record: Box::new(Record::Event(event.clone())),
                        parts: vec![],
                    })?;
                }
            }
        }
        for index in 0..self.opening_len() {
            stream.item(self.opening_item(reader, index)?)?;
        }
        let mut cache = None;
        shown.walk(shown.start(), ReadDirection::After, |entry| {
            check()?;
            let laid = cut.lay_out(services, entry, operation, &mut cache, true)?;
            if let Some((record, attachments)) = laid.original {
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
                    if !message_row
                        && let Some(id) = source_session
                        && emitted.insert(format!("session:{id}"))
                    {
                        stream.record(&ReadRecord::Original {
                            record: Box::new(super::records::session_record(reader, id)?),
                            parts: vec![],
                        })?;
                    }
                    stream.record(&record)?;
                    if let Some(blobs) = blobs.as_deref_mut() {
                        blobs.record(&record, attachments.as_ref(), stream, &check)?;
                    }
                }
            }
            for item in laid.items {
                stream.item(item)?;
            }
            Ok(true)
        })?;
        Ok(())
    }
}

#[cfg(test)]
mod tests;
