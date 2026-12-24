//! Hydrate stored rows lazily after the shared selector has resolved refs.
use crate::Error;
use polylogue_model::{
    SessionId,
    bundle::*,
    read::{
        BranchState, LayoutFacts, ReadOptions, ReadRecordKind, ReadRecordLocator, ReadTarget, View,
    },
};
use polylogue_store::{Reader, read::limit::ReadLimit};
use std::ops::ControlFlow;

pub(super) enum SelectedRecord {
    Original(Box<Record>),
    LinkIssue {
        session: SessionId,
        issue: Box<polylogue_model::read::ParentIssue>,
    },
}
impl From<Record> for SelectedRecord {
    fn from(record: Record) -> Self {
        Self::Original(Box::new(record))
    }
}

pub(super) type Visit<'a> =
    dyn FnMut(SelectedRecord, LayoutFacts, ReadRecordLocator) -> Result<bool, Error> + 'a;

fn locator(kind: ReadRecordKind, ordinal: u64) -> ReadRecordLocator {
    ReadRecordLocator { kind, ordinal }
}

fn stale_record() -> Error {
    Error::stale_cursor("the record this page continues from no longer matches the reading")
}

fn required_commit(commit: Option<u64>, reference: &str) -> Result<u64, Error> {
    commit.ok_or_else(|| {
        Error::not_yet_available(format!(
            "{reference} has no stored commit position for its source"
        ))
    })
}

pub(super) fn reference(
    reader: &Reader<'_>,
    target: &ReadTarget,
    options: &ReadOptions,
    start: Option<&ReadRecordLocator>,
    visit: &mut Visit<'_>,
) -> Result<bool, Error> {
    let single = |kind| {
        let at = locator(kind, 0);
        if start.is_some_and(|start| *start != at) {
            Err(stale_record())
        } else {
            Ok(at)
        }
    };
    match target {
        ReadTarget::Session(id) => session(reader, id, options, start, visit),
        ReadTarget::Message(id) => {
            let at = single(ReadRecordKind::Message)?;
            visit(
                message(reader, id, None)?.into(),
                LayoutFacts::default(),
                at,
            )
        }
        ReadTarget::Block { message: id, n } => {
            let at = single(ReadRecordKind::Message)?;
            visit(
                message(reader, id, Some(*n))?.into(),
                LayoutFacts::default(),
                at,
            )
        }
        ReadTarget::MessageRange { first, last } => {
            if start.is_some_and(|start| start.kind != ReadRecordKind::Message) {
                return Err(stale_record());
            }
            let mut ordinal = start.map_or(0, |start| start.ordinal);
            let mut seen = false;
            let mut result = Ok(true);
            reader
                .visit_message_range(first, last, ordinal, |id| {
                    seen = true;
                    let current = locator(ReadRecordKind::Message, ordinal);
                    let next = ordinal
                        .checked_add(1)
                        .ok_or_else(|| Error::internal("a reading counted more than 2^64 records"))
                        .and_then(|next| {
                            ordinal = next;
                            visit(
                                message(reader, &id, None)?.into(),
                                LayoutFacts::default(),
                                current,
                            )
                        });
                    Ok(match next {
                        Ok(true) => ControlFlow::Continue(()),
                        other => {
                            result = other;
                            ControlFlow::Break(())
                        }
                    })
                })
                .map_err(Error::from)?;
            if !seen && start.is_some() {
                return Err(stale_record());
            }
            result
        }
        ReadTarget::Document(id) => {
            let at = single(ReadRecordKind::Document)?;
            let mut document = reader
                .document(id)
                .map_err(Error::from)?
                .ok_or_else(|| Error::not_found(format!("no document {id}")))?;
            reader
                .find_document_files(&mut document)
                .map_err(Error::from)?;
            let reference = format!("document:{id}");
            let commit =
                required_commit(reader.document_commit(id).map_err(Error::from)?, &reference)?;
            visit(
                Record::Document(DocumentRecord {
                    reference,
                    commit,
                    document,
                })
                .into(),
                LayoutFacts::default(),
                at,
            )
        }
        ReadTarget::Event(id) => {
            let at = single(ReadRecordKind::Event)?;
            let record = reader
                .event_record(id)
                .map_err(Error::from)?
                .ok_or_else(|| Error::not_found(format!("no event {id}")))?;
            visit(Record::Event(record).into(), LayoutFacts::default(), at)
        }
        ReadTarget::Annotation { .. } | ReadTarget::Delivery(_) => {
            let at = single(ReadRecordKind::Authored)?;
            super::authored::reference(reader, &target.reference(), &mut |record, facts| {
                visit(record.into(), facts, at)
            })
        }
    }
}

/// One message, or one of its blocks, with its commit position and reading order.
pub(super) fn message(
    reader: &Reader<'_>,
    id: &polylogue_model::MessageId,
    block: Option<u64>,
) -> Result<Record, Error> {
    let (mut message, mut block_selection) = reader
        .message_with_block_selection(id)
        .map_err(Error::from)?
        .ok_or_else(|| Error::not_found(format!("no message {id}")))?;
    let reference = polylogue_model::message_reference(&id.to_string());
    let commit = required_commit(reader.message_commit(id).map_err(Error::from)?, &reference)?;
    let order = reader
        .message_order(id)
        .map_err(Error::from)?
        .ok_or_else(|| Error::not_yet_available(format!("{reference} has no reading position")))?;
    if let Some(n) = block {
        let Some(position) = block_selection
            .block_ordinals
            .iter()
            .position(|ordinal| *ordinal == n)
        else {
            return Err(Error::not_yet_available(format!(
                "block:{id}#{n} is not recorded in the selected source version"
            )));
        };
        message.blocks = vec![message.blocks.swap_remove(position)];
        block_selection.block_ordinals = vec![n];
    }
    message_record(reader, message, block_selection, commit, order)
}

/// A physical session's original metadata, using its own stored identity and
/// commit even when a composed reading reaches it through another session.
/// The stored link records of a session, in stored order.
pub(super) fn link_records(reader: &Reader<'_>, id: &SessionId) -> Result<Vec<Record>, Error> {
    let mut links = Vec::new();
    reader
        .visit_links(id, 0, |link| {
            links.push(link);
            ControlFlow::Continue(())
        })
        .map_err(Error::from)?;
    links
        .into_iter()
        .map(|(link, recorded_copy)| {
            let reference = LinkRecord::reference(&link);
            let commit = required_commit(reader.link_commit(&link)?, &reference)?;
            Ok(Record::Link(LinkRecord {
                reference,
                commit,
                link,
                recorded_copy,
            }))
        })
        .collect()
}

pub(super) fn session_record(reader: &Reader<'_>, id: &SessionId) -> Result<Record, Error> {
    let reference = format!("session:{id}");
    let session = reader
        .session(id)?
        .ok_or_else(|| Error::not_found(format!("no session {id}")))?;
    let commit = required_commit(reader.session_commit(id)?, &reference)?;
    Ok(Record::Session(SessionRecord {
        copy_sources: reader.copy_sources(id)?,
        reference,
        commit,
        session,
    }))
}

/// The families of a session's records `view` has a use for. An overview and
/// a live reading show one card, so they cost the same for a session of any
/// length; an exported overview still carries the session's links.
fn uses(view: View, family: ReadRecordKind) -> bool {
    match view {
        View::Overview => !matches!(family, ReadRecordKind::Message | ReadRecordKind::Event),
        View::Live => family == ReadRecordKind::Session,
        _ => true,
    }
}

fn session(
    reader: &Reader<'_>,
    id: &SessionId,
    options: &ReadOptions,
    start: Option<&ReadRecordLocator>,
    visit: &mut Visit<'_>,
) -> Result<bool, Error> {
    use ReadRecordKind::{Event, Link, LinkIssue, Message, Session};
    if start.is_some_and(|start| {
        !matches!(start.kind, Session | LinkIssue | Message | Event | Link)
            || (start.kind == Session && start.ordinal != 0)
            || !uses(options.view, start.kind)
    }) {
        return Err(stale_record());
    }
    let inherited = options.inherited();
    let used = |family| uses(options.view, family);
    let selected = reader.select_messages(id, inherited).map_err(Error::from)?;
    if start.is_none_or(|start| start.kind == Session)
        && !visit(
            session_record(reader, id)?.into(),
            LayoutFacts {
                lineage_complete: if inherited {
                    polylogue_model::read::ValueState::known(selected.parents().complete())
                } else {
                    polylogue_model::read::ValueState::NotApplicable
                },
                ..Default::default()
            },
            locator(Session, 0),
        )?
    {
        return Ok(false);
    }
    if inherited
        && used(LinkIssue)
        && start.is_none_or(|start| matches!(start.kind, Session | LinkIssue))
    {
        let from = start
            .filter(|start| start.kind == LinkIssue)
            .map_or(0, |start| start.ordinal);
        let Ok(from) = usize::try_from(from) else {
            return Err(stale_record());
        };
        if start.is_some_and(|start| start.kind == LinkIssue)
            && from >= selected.parents().issues.len()
        {
            return Err(stale_record());
        }
        for (ordinal, issue) in selected.parents().issues.iter().enumerate().skip(from) {
            if !visit(
                SelectedRecord::LinkIssue {
                    session: id.clone(),
                    issue: Box::new(issue.clone()),
                },
                LayoutFacts::default(),
                locator(
                    LinkIssue,
                    u64::try_from(ordinal).map_err(|error| {
                        Error::internal(format!("record count exceeds u64: {error}"))
                    })?,
                ),
            )? {
                return Ok(false);
            }
        }
    } else if start.is_some_and(|start| start.kind == LinkIssue) {
        return Err(stale_record());
    }
    if used(Message)
        && start.is_none_or(|start| matches!(start.kind, Session | LinkIssue | Message))
    {
        let mut ordinal = start
            .filter(|start| start.kind == Message)
            .map_or(0, |s| s.ordinal);
        let from = if start.is_some_and(|start| start.kind == Message) {
            selected
                .locate_ordinal(ordinal)
                .map_err(Error::from)?
                .ok_or_else(stale_record)?
        } else {
            Default::default()
        };
        let mut result = Ok(true);
        ReadLimit::set_stage("read records: messages");
        selected
            .visit_with_sources(
                from,
                |message,
                 polylogue_store::read::MessageParse {
                     blocks: block_selection,
                     committed: commit,
                     ordinal: order,
                     inherited,
                     on_active_path,
                 }| {
                    ReadLimit::set_stage("read records: messages");
                    let reference = polylogue_model::message_reference(&message.id.to_string());
                    let next = required_commit(commit, &reference).and_then(|commit| {
                        // The view filter hides an abandoned branch unless
                        // `--show branches`, as a session reading does.
                        let facts = LayoutFacts {
                            inherited,
                            branch: match on_active_path {
                                Some(true) => BranchState::Active,
                                Some(false) => BranchState::Abandoned {
                                    n: None,
                                    total: None,
                                },
                                None => BranchState::Unknown { versions: None },
                            },
                            ..Default::default()
                        };
                        let current = locator(Message, ordinal);
                        ordinal = ordinal.checked_add(1).ok_or_else(|| {
                            Error::internal("a reading counted more than 2^64 records")
                        })?;
                        visit(
                            message_record(reader, message, block_selection, commit, order)?.into(),
                            facts,
                            current,
                        )
                    });
                    match next {
                        Ok(true) => ControlFlow::Continue(()),
                        other => {
                            result = other;
                            ControlFlow::Break(())
                        }
                    }
                },
            )
            .map_err(Error::from)?;
        if !result? {
            return Ok(false);
        }
    }
    if used(Event) && start.is_none_or(|start| start.kind != Link) {
        let mut ordinal = start
            .filter(|start| start.kind == Event)
            .map_or(0, |s| s.ordinal);
        let mut seen = false;
        let mut result = Ok(true);
        ReadLimit::set_stage("read records: events");
        reader
            .visit_event_records(id, ordinal, |event| {
                ReadLimit::set_stage("read records: events");
                seen = true;
                let current = locator(Event, ordinal);
                let next = ordinal
                    .checked_add(1)
                    .ok_or_else(|| Error::internal("a reading counted more than 2^64 records"))
                    .and_then(|next| {
                        ordinal = next;
                        visit(Record::Event(event).into(), LayoutFacts::default(), current)
                    });
                match next {
                    Ok(true) => ControlFlow::Continue(()),
                    other => {
                        result = other;
                        ControlFlow::Break(())
                    }
                }
            })
            .map_err(Error::from)?;
        if !result? {
            return Ok(false);
        }
        if !seen && start.is_some_and(|start| start.kind == Event) {
            return Err(stale_record());
        }
    }
    if !used(Link) {
        return Ok(true);
    }
    let mut ordinal = start
        .filter(|start| start.kind == Link)
        .map_or(0, |s| s.ordinal);
    let mut seen = false;
    let mut result = Ok(true);
    ReadLimit::set_stage("read records: links");
    reader
        .visit_links(id, ordinal, |(link, recorded_copy)| {
            seen = true;
            ReadLimit::set_stage("read records: link commit");
            let reference = LinkRecord::reference(&link);
            let next = reader
                .link_commit(&link)
                .map_err(Error::from)
                .and_then(|commit| required_commit(commit, &reference))
                .and_then(|commit| {
                    let current = locator(Link, ordinal);
                    ordinal = ordinal.checked_add(1).ok_or_else(|| {
                        Error::internal("a reading counted more than 2^64 records")
                    })?;
                    visit(
                        Record::Link(LinkRecord {
                            reference,
                            commit,
                            link,
                            recorded_copy,
                        })
                        .into(),
                        LayoutFacts::default(),
                        current,
                    )
                });
            match next {
                Ok(true) => ControlFlow::Continue(()),
                other => {
                    result = other;
                    ControlFlow::Break(())
                }
            }
        })
        .map_err(Error::from)?;
    if !result? {
        return Ok(false);
    }
    if !seen && start.is_some_and(|start| start.kind == Link) {
        return Err(stale_record());
    }
    Ok(true)
}

/// Preserve sidecars independently of immutable message bytes and original ordinals.
pub(super) fn message_record(
    reader: &Reader<'_>,
    message: polylogue_model::Message,
    block_selection: ShownBlocks,
    commit: u64,
    order: u64,
) -> Result<Record, Error> {
    let mut injections = reader
        .injection_evidence(&message.id, block_selection.source_version)
        .map_err(Error::from)?;
    injections.retain(|facts| {
        block_selection
            .block_ordinals
            .binary_search(&facts.block)
            .is_ok()
    });
    Ok(Record::Message(Box::new(MessageRecord {
        reference: polylogue_model::message_reference(&message.id.to_string()),
        commit,
        owner: reader.message_session(&message.id)?.ok_or_else(|| {
            Error::not_yet_available(format!("message {} has no physical session", message.id))
        })?,
        order,
        source_version: block_selection.source_version,
        block_count: block_selection.block_count,
        block_ordinals: block_selection.block_ordinals,
        injections,
        bindings: Vec::new(),
        copied_for: reader.copied_for(&message.id).map_err(Error::from)?,
        message,
    })))
}

fn stale() -> Error {
    Error::stale_cursor("a record in this reading changed since this page was issued")
}
/// A target's record families in reading order, each with its count, read
/// once for a walk over them.
pub(super) struct Families(Vec<(ReadRecordKind, u64)>);

/// The families of `target`; `None` for a session that is not stored.
pub(super) fn families(
    reader: &Reader<'_>,
    target: &ReadTarget,
    options: &ReadOptions,
) -> Result<Option<Families>, Error> {
    use ReadRecordKind::{Authored, Document, Event, Link, LinkIssue, Message, Session};
    reader.check()?;
    let families = match target {
        ReadTarget::Session(id) => {
            let Some(physical) = reader.physical_record_counts(id)? else {
                return Ok(None);
            };
            let inherited = options.inherited();
            let selected = reader.select_messages(id, inherited)?;
            let issues = if inherited {
                u64::try_from(selected.parents().issues.len()).map_err(|error| {
                    Error::internal(format!("parent issue count exceeds u64: {error}"))
                })?
            } else {
                0
            };
            let messages = if uses(options.view, Message) {
                u64::try_from(selected.len()?).map_err(|error| {
                    Error::internal(format!("message count exceeds u64: {error}"))
                })?
            } else {
                0
            };
            [
                (Session, 1),
                (LinkIssue, issues),
                (Message, messages),
                (Event, physical.events),
                (Link, physical.links),
            ]
            .into_iter()
            .filter(|(family, _)| uses(options.view, *family))
            .collect()
        }
        ReadTarget::Message(_) | ReadTarget::Block { .. } => vec![(Message, 1)],
        ReadTarget::MessageRange { first, last } => {
            let mut count = 0_u64;
            reader.visit_message_range(first, last, 0, |_| {
                count += 1;
                Ok(std::ops::ControlFlow::Continue(()))
            })?;
            vec![(Message, count)]
        }
        ReadTarget::Document(_) => vec![(Document, 1)],
        ReadTarget::Event(_) => vec![(Event, 1)],
        ReadTarget::Annotation { .. } | ReadTarget::Delivery(_) => vec![(Authored, 1)],
    };
    Ok(Some(Families(families)))
}

impl Families {
    fn count(&self, kind: ReadRecordKind) -> Result<u64, Error> {
        self.0
            .iter()
            .find(|(family, _)| *family == kind)
            .map(|(_, count)| *count)
            .ok_or_else(stale)
    }

    /// The record before `current`, or the last record without one.
    pub(super) fn before(
        &self,
        current: Option<&ReadRecordLocator>,
    ) -> Result<Option<ReadRecordLocator>, Error> {
        let families = &self.0;
        let before = if let Some(current) = current {
            let family = families
                .iter()
                .position(|(kind, _)| *kind == current.kind)
                .ok_or_else(stale)?;
            if current.ordinal >= families[family].1 {
                return Err(stale());
            }
            if current.ordinal != 0 {
                return Ok(Some(ReadRecordLocator {
                    kind: current.kind,
                    ordinal: current.ordinal - 1,
                }));
            }
            family
        } else {
            families.len()
        };
        Ok(families[..before]
            .iter()
            .rev()
            .find(|(_, count)| *count != 0)
            .map(|(kind, count)| ReadRecordLocator {
                kind: *kind,
                ordinal: count - 1,
            }))
    }
}

/// Visits `target`'s records backward from `start`, or from its last record,
/// until `visit` stops. The families' counts are read once, and a session's
/// events and links are each read in one walk from the end, so the work grows
/// with the records passed, not with their square. `None` when the record at
/// `start` is no longer there.
pub(super) fn backward(
    reader: &Reader<'_>,
    target: &ReadTarget,
    options: &ReadOptions,
    start: Option<&ReadRecordLocator>,
    visit: &mut Visit<'_>,
) -> Result<Option<bool>, Error> {
    use ReadRecordKind::{Event, Link};
    let Some(families) = families(reader, target, options)? else {
        return if start.is_some() {
            Ok(None)
        } else {
            Ok(Some(true))
        };
    };
    let mut current = match start {
        Some(start) => {
            if start.ordinal >= families.count(start.kind)? {
                return Ok(None);
            }
            Some(*start)
        }
        None => families.before(None)?,
    };
    while let Some(position) = current {
        let walked = match (target, position.kind) {
            (ReadTarget::Session(id), kind @ (Event | Link)) => {
                let skipped = families.count(kind)? - 1 - position.ordinal;
                let mut ordinal = position.ordinal;
                let mut seen = 0_u64;
                let mut result = Ok(true);
                let mut take = |record: Result<Record, Error>| {
                    let next = record.and_then(|record| {
                        visit(
                            record.into(),
                            LayoutFacts::default(),
                            locator(kind, ordinal),
                        )
                    });
                    seen += 1;
                    match next {
                        Ok(true) if ordinal > 0 => {
                            ordinal -= 1;
                            ControlFlow::Continue(())
                        }
                        other => {
                            result = other;
                            ControlFlow::Break(())
                        }
                    }
                };
                if kind == Event {
                    ReadLimit::set_stage("read records: events");
                    reader.visit_event_records_backward(id, skipped, |event| {
                        take(Ok(Record::Event(event)))
                    })?;
                } else {
                    ReadLimit::set_stage("read records: links");
                    reader.visit_links_backward(id, skipped, |(link, recorded_copy)| {
                        let reference = LinkRecord::reference(&link);
                        take(
                            reader
                                .link_commit(&link)
                                .map_err(Error::from)
                                .and_then(|commit| required_commit(commit, &reference))
                                .map(|commit| {
                                    Record::Link(LinkRecord {
                                        reference,
                                        commit,
                                        link,
                                        recorded_copy,
                                    })
                                }),
                        )
                    })?;
                }
                if !result? {
                    return Ok(Some(false));
                }
                if seen != position.ordinal + 1 {
                    return Err(stale());
                }
                locator(kind, 0)
            }
            _ => {
                let mut observed = false;
                let mut keep = true;
                reference(
                    reader,
                    target,
                    options,
                    Some(&position),
                    &mut |record, facts, actual| {
                        if observed || actual != position {
                            return Err(Error::stale_cursor(
                                "a record on this page changed since it was issued",
                            ));
                        }
                        observed = true;
                        keep = visit(record, facts, actual)?;
                        Ok(false)
                    },
                )?;
                if !observed {
                    return if start == Some(&position) {
                        Ok(None)
                    } else {
                        Err(stale())
                    };
                }
                if !keep {
                    return Ok(Some(false));
                }
                position
            }
        };
        current = families.before(Some(&walked))?;
    }
    Ok(Some(true))
}
