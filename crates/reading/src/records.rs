//! Hydrate stored rows lazily after the shared selector has resolved refs.
use crate::Error;
use polylogue_model::{
    Block, SessionId,
    bundle::*,
    read::{BranchState, LayoutFacts, ReadOptions, ReadRecordKind, ReadTarget, View},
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
impl SelectedRecord {
    pub(super) fn kind(&self) -> ReadRecordKind {
        match self {
            Self::LinkIssue { .. } => ReadRecordKind::LinkIssue,
            Self::Original(record) => match record.as_ref() {
                Record::Session(_) => ReadRecordKind::Session,
                Record::Message(_) => ReadRecordKind::Message,
                Record::Event(_) => ReadRecordKind::Event,
                Record::Link(_) => ReadRecordKind::Link,
                Record::Document(_) => ReadRecordKind::Document,
                _ => ReadRecordKind::Authored,
            },
        }
    }
}
impl From<Record> for SelectedRecord {
    fn from(record: Record) -> Self {
        Self::Original(Box::new(record))
    }
}

pub(super) type Visit<'a> = dyn FnMut(SelectedRecord, LayoutFacts) -> Result<bool, Error> + 'a;

fn required_commit(commit: Option<u64>, reference: &str) -> Result<u64, Error> {
    commit.ok_or_else(|| {
        Error::not_yet_available(format!(
            "{reference} has no stored commit position for its source"
        ))
    })
}

/// The stored records of one row, in reading order.
pub(super) fn reference(
    reader: &Reader<'_>,
    target: &ReadTarget,
    options: &ReadOptions,
    visit: &mut Visit<'_>,
) -> Result<bool, Error> {
    match target {
        ReadTarget::Session(id) => session(reader, id, options, visit),
        ReadTarget::Message(id) => {
            let (record, facts) = message(reader, id, None)?;
            visit(record.into(), facts)
        }
        ReadTarget::Block { message: id, n } => {
            let (record, facts) = message(reader, id, Some(*n))?;
            visit(record.into(), facts)
        }
        ReadTarget::MessageRange { first, last } => {
            let mut result = Ok(true);
            reader
                .visit_message_range(first, last, 0, |id| {
                    let next = message(reader, &id, None)
                        .and_then(|(record, facts)| visit(record.into(), facts));
                    Ok(stop(next, &mut result))
                })
                .map_err(Error::from)?;
            result
        }
        ReadTarget::Document(id) => {
            let mut document = reader
                .document(id)
                .map_err(Error::from)?
                .ok_or_else(|| Error::not_found(format!("no document {id}")))?;
            reader
                .find_document_files(&mut document)
                .map_err(Error::from)?;
            show_stored_sizes(reader, &mut document.blocks)?;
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
            )
        }
        ReadTarget::Event(id) => {
            let record = reader
                .event_record(id)
                .map_err(Error::from)?
                .ok_or_else(|| Error::not_found(format!("no event {id}")))?;
            visit(Record::Event(record).into(), LayoutFacts::default())
        }
        ReadTarget::Annotation { .. } | ReadTarget::Delivery(_) => {
            super::authored::reference(reader, &target.reference(), &mut |record, facts| {
                visit(record.into(), facts)
            })
        }
    }
}

/// Continue a store's walk while `next` accepts, and keep what ended it.
fn stop(next: Result<bool, Error>, result: &mut Result<bool, Error>) -> ControlFlow<()> {
    match next {
        Ok(true) => ControlFlow::Continue(()),
        other => {
            *result = other;
            ControlFlow::Break(())
        }
    }
}

/// One message, or one of its blocks, with its commit position and reading order.
pub(super) fn message(
    reader: &Reader<'_>,
    id: &polylogue_model::MessageId,
    block: Option<u64>,
) -> Result<(Record, LayoutFacts), Error> {
    let (mut message, mut block_selection) = reader
        .message_with_block_selection(id)
        .map_err(Error::from)?
        .ok_or_else(|| Error::not_found(format!("no message {id}")))?;
    let reference = polylogue_model::message_reference(&id.to_string());
    let (commit, active_path) = reader.message_commit_and_path(id)?;
    let commit = required_commit(commit, &reference)?;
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
    Ok((
        message_record(reader, message, block_selection, commit, order)?,
        LayoutFacts {
            branch: active_path.into(),
            ..Default::default()
        },
    ))
}

fn link_record(
    reader: &Reader<'_>,
    link: polylogue_model::Link,
    recorded_copy: bool,
) -> Result<Record, Error> {
    let reference = LinkRecord::reference(&link);
    let commit = required_commit(reader.link_commit(&link)?, &reference)?;
    Ok(Record::Link(LinkRecord {
        reference,
        commit,
        link,
        recorded_copy,
    }))
}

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
        .map(|(link, recorded_copy)| link_record(reader, link, recorded_copy))
        .collect()
}

/// A physical session's original metadata, using its own stored identity and
/// commit even when a composed reading reaches it through another session.
pub(super) fn session_record(reader: &Reader<'_>, id: &SessionId) -> Result<Record, Error> {
    session_at_commit(reader, id, reader.session_commit(id)?)
}

pub(super) fn session_at_commit(
    reader: &Reader<'_>,
    id: &SessionId,
    commit: Option<u64>,
) -> Result<Record, Error> {
    let reference = format!("session:{id}");
    let session = reader
        .session(id)?
        .ok_or_else(|| Error::not_found(format!("no session {id}")))?;
    let commit = required_commit(commit, &reference)?;
    Ok(Record::Session(SessionRecord {
        copy_sources: reader.copy_sources(id)?,
        reference,
        commit,
        session,
    }))
}

fn session(
    reader: &Reader<'_>,
    id: &SessionId,
    options: &ReadOptions,
    visit: &mut Visit<'_>,
) -> Result<bool, Error> {
    let inherited = options.inherited();
    // Live cards are prepared directly from the observation in rows.
    // Overview and tree exports carry links but never the transcript.
    let transcript = !matches!(options.view, View::Overview | View::Tree);
    let selected = reader.select_messages(id, inherited).map_err(Error::from)?;
    let parents = if inherited {
        selected.parents().clone()
    } else {
        reader.parent_status(id)?.0
    };
    if !visit(
        session_record(reader, id)?.into(),
        LayoutFacts {
            lineage_complete: polylogue_model::read::ValueState::known(parents.complete()),
            ..Default::default()
        },
    )? {
        return Ok(false);
    }
    for issue in parents.issues {
        let issue = SelectedRecord::LinkIssue {
            session: id.clone(),
            issue: Box::new(issue),
        };
        if !visit(issue, LayoutFacts::default())? {
            return Ok(false);
        }
    }
    let mut result = Ok(true);
    if transcript {
        ReadLimit::set_stage("read records: messages");
        selected
            .visit_with_sources(
                Default::default(),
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
                            branch: BranchState::from(on_active_path),
                            ..Default::default()
                        };
                        visit(
                            message_record(reader, message, block_selection, commit, order)?.into(),
                            facts,
                        )
                    });
                    stop(next, &mut result)
                },
            )
            .map_err(Error::from)?;
    }
    if transcript && matches!(result, Ok(true)) {
        ReadLimit::set_stage("read records: events");
        reader
            .visit_event_records(id, 0, |event| {
                ReadLimit::set_stage("read records: events");
                let next = visit(Record::Event(event).into(), LayoutFacts::default());
                stop(next, &mut result)
            })
            .map_err(Error::from)?;
    }
    if matches!(result, Ok(true)) {
        ReadLimit::set_stage("read records: links");
        reader
            .visit_links(id, 0, |(link, recorded_copy)| {
                ReadLimit::set_stage("read records: link commit");
                let next = link_record(reader, link, recorded_copy)
                    .and_then(|link| visit(link.into(), LayoutFacts::default()));
                stop(next, &mut result)
            })
            .map_err(Error::from)?;
    }
    result
}

fn show_stored_sizes(reader: &Reader<'_>, blocks: &mut [Block]) -> Result<(), Error> {
    for file in blocks.iter_mut().flat_map(Block::attachments_mut) {
        *file = reader.sized(file).map_err(Error::from)?;
    }
    Ok(())
}

/// Preserve sidecars independently of immutable message bytes and original ordinals.
pub(super) fn message_record(
    reader: &Reader<'_>,
    mut message: polylogue_model::Message,
    block_selection: ShownBlocks,
    commit: u64,
    order: u64,
) -> Result<Record, Error> {
    show_stored_sizes(reader, &mut message.blocks)?;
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
