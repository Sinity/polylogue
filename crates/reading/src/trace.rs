//! A trace is one presentation of recorded source evidence, through normal read paging.
use super::*;
use polylogue_model::Reason;
use polylogue_model::{BlobHash, Reference};

/// The bound row already carries the call block. Stop at a second
/// occurrence, even if it happens to point at the same item.
fn selected_item(
    reader: &Reader<'_>,
    selection: &ReadSelection<'_>,
    target: &str,
) -> Result<Reference, Error> {
    use polylogue_store::read::VisitFrom;
    let mut selected = None;
    selection.visit(reader, VisitFrom::First, |row| {
        if selected.is_some() {
            return Err(Error::invalid_query(
                "trace needs one row. Select its block or message reference, or add | limit 1",
            ));
        }
        let item = row
            .target
            .as_ref()
            .map(ReadTarget::reference)
            .filter(Reference::is_message_item)
            .ok_or_else(|| Error::invalid_query("trace needs a message, block or tool call"))?;
        selected = Some(item);
        Ok(ControlFlow::Continue(()))
    })?;
    selected.ok_or_else(|| Error::not_found(target))
}

fn prepare<T>(
    reader: &Reader<'_>,
    services: &impl ReadServices,
    request: &ReadRequest,
    operation: &Arc<Context>,
    show: impl FnOnce(&CompiledTarget<'_>, ReadSnapshot, ReadHeader, TraceCard) -> Result<T, Error>,
) -> Result<T, Error> {
    let card = if let Some(file) = request.target.strip_prefix("file:") {
        let (spec, line) = file
            .rsplit_once("#L")
            .ok_or_else(|| Error::invalid_query("file trace needs a line number"))?;
        let line = line
            .parse::<usize>()
            .ok()
            .filter(|line| *line > 0)
            .ok_or_else(|| Error::invalid_query("invalid file line"))?;
        let constrained = spec
            .contains('@')
            .then(|| Reference::parse(&format!("file:{spec}")))
            .transpose()
            .map_err(|error| Reason::BadReference {
                text: request.target.clone(),
                problem: error.to_string(),
            })?;
        let (path, commit) = match &constrained {
            Some(Reference::File { path, commit }) => (path.as_str(), Some(commit.as_str())),
            _ => (spec, None),
        };
        reader
            .file_line_trace(path, commit, line)?
            .ok_or_else(|| Error::not_found(&request.target))?
    } else {
        let item = match request.reference() {
            Ok(item) => item,
            Err(error) if request.references.is_some() => return Err(error),
            Err(_) => {
                return prepared(
                    reader,
                    services,
                    operation,
                    request,
                    |compiled, snapshot, mut header| {
                        let item = selected_item(reader, compiled.selection, &request.target)?;
                        let card = reader
                            .record_chain(&item)?
                            .ok_or_else(|| Error::not_found(&item))?;
                        header.target = item.to_string();
                        header.kind = HeaderKind::Record {
                            record_type: "trace".into(),
                        };
                        show(compiled, snapshot, header, card)
                    },
                );
            }
        };
        if !item.is_message_item() {
            return Err(Error::invalid_query(format!(
                "trace reads a message, block, tool call, text span or file line, not {item}"
            )));
        }
        reader
            .record_chain(&item)?
            .ok_or_else(|| Error::not_found(&item))?
    };
    let message = card
        .chain
        .iter()
        .find_map(|step| match step {
            TraceStep::Record {
                reference: Reference::Message(message),
            } => Some(message.clone()),
            _ => None,
        })
        .ok_or_else(|| Error::internal("a record trace has no holding message"))?;
    // The message holding the item is what the caller's selection answers for.
    let holder = ReadRequest {
        target: Reference::Message(message).to_string(),
        references: None,
        ..request.clone()
    };
    prepared(
        reader,
        services,
        operation,
        &holder,
        |compiled, mut snapshot, mut header| {
            let target = compiled
                .selection
                .direct_target()
                .ok_or_else(|| Error::internal("trace has no concrete message selection"))?;
            if !compiled.selection.contains(reader, &target.reference())? {
                return Err(Error::not_found(&request.target));
            }
            snapshot.selector.clone_from(&request.target);
            header.target.clone_from(&request.target);
            header.kind = HeaderKind::Record {
                record_type: "trace".into(),
            };
            show(compiled, snapshot, header, card)
        },
    )
}

fn record(card: TraceCard) -> ReadRecord {
    // The resolved file names a commit. Its line is part of the trace
    // address too, so copying the source selects that same observation.
    let reference = match card.chain.first() {
        Some(TraceStep::FileRead { line, .. }) => format!("{}#L{line}", card.item),
        _ => card.item.to_string(),
    };
    ReadRecord::Presentation {
        parts: vec![ReadPart::Item(ReadItem {
            source: Source::record(reference),
            kind: ItemKind::Card {
                card: Box::new(Card::Trace(Box::new(card))),
            },
        })],
    }
}

pub(super) fn page(
    reader: &Reader<'_>,
    services: &impl ReadServices,
    request: &ReadRequest,
    operation: &Arc<Context>,
    history: Option<HistorySlot>,
    start: super::PageStart<'_>,
) -> Result<ReadPage, Error> {
    prepare(
        reader,
        services,
        request,
        operation,
        |compiled, snapshot, header, card| {
            let mut digest = blake3::Hasher::new();
            serde_json::to_writer(&mut digest, &card).map_err(Error::internal)?;
            let digest = BlobHash(*digest.finalize().as_bytes());
            let record = record(card);
            let page = rows_page(
                reader,
                services,
                request,
                operation,
                &rows::Rows::Object(&record, ReadRecordKind::Presentation),
                start,
                snapshot,
                header,
                digest,
                None,
                ReadFooter::default(),
            )?;
            if request.cursor.is_none() {
                record_compiled(reader, services, operation, request, compiled, history)?;
            }
            Ok(page)
        },
    )
}

pub(super) fn stream(
    reader: &Reader<'_>,
    services: &impl ReadServices,
    request: &ReadRequest,
    operation: &Arc<Context>,
    output: &mut dyn Write,
) -> Result<ReadFooter, Error> {
    prepare(
        reader,
        services,
        request,
        operation,
        |_, snapshot, header, card| {
            let record = record(card);
            rows_stream(
                operation,
                reader,
                services,
                request,
                &rows::Rows::Object(&record, ReadRecordKind::Presentation),
                snapshot,
                header,
                None,
                ReadFooter::default(),
                output,
                true,
            )
        },
    )
}
