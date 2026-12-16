//! A trace is one presentation of recorded source evidence, through normal read paging.
use super::*;
use polylogue_model::Reason;
use polylogue_model::{BlobHash, Reference};

fn prepare(
    reader: &Reader<'_>,
    request: &ReadRequest,
) -> Result<(ResolvedRead, ReadRecord, BlobHash), Error> {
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
        let item = Reference::parse(&request.target).map_err(|error| Reason::BadReference {
            text: request.target.clone(),
            problem: error.to_string(),
        })?;
        if !item.is_message_item() {
            return Err(Error::invalid_query(format!(
                "trace reads a message, block, tool call, text span or file line, not {item}"
            )));
        }
        reader
            .record_chain(&item)?
            .ok_or_else(|| Error::not_found(&item))?
    };
    let digest = BlobHash::of(&serde_json::to_vec(&card).map_err(Error::internal)?);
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
    let (mut reading, _) = reading(request)?;
    reading.target = Reference::Message(message).to_string();
    reading.references = None;
    let record = ReadRecord::Presentation {
        parts: vec![ReadPart::Item(ReadItem {
            source: Source::record(card.item.to_string()),
            kind: ItemKind::Card {
                card: Box::new(Card::Trace(Box::new(card))),
            },
        })],
    };
    Ok((reading, record, digest))
}

/// The reading's header renamed for the traced record, once the message
/// holding that record is confirmed to be in the caller's selection.
fn trace_header(
    reader: &Reader<'_>,
    request: &ReadRequest,
    compiled: &CompiledTarget<'_>,
    mut header: ReadHeader,
    near: Option<&NearFn<'_>>,
) -> Result<ReadHeader, Error> {
    let target = compiled
        .selection
        .direct_target()
        .ok_or_else(|| Error::internal("trace has no concrete message selection"))?;
    if !compiled
        .selection
        .contains(reader, &target.reference(), near)?
    {
        return Err(Error::not_found(&request.target));
    }
    header.target = request.target.clone();
    header.kind = HeaderKind::Record {
        record_type: "trace".into(),
    };
    Ok(header)
}

pub(super) fn page(
    reader: &Reader<'_>,
    services: &impl ReadServices,
    request: &ReadRequest,
    operation: &Arc<Context>,
    history: Option<HistorySlot>,
) -> Result<ReadPage, Error> {
    let (reading, record, digest) = prepare(reader, request)?;
    prepared(
        reader,
        services,
        operation,
        &reading,
        |compiled, mut snapshot, header, near| {
            snapshot.selector.clone_from(&request.target);
            let header = trace_header(reader, request, compiled, header, near)?;
            let page = rows_page(
                reader,
                services,
                request,
                operation,
                &reading,
                &rows::Rows::Object(&record, ReadRecordKind::Presentation),
                snapshot,
                header,
                digest,
                None,
                None,
                ReadFooter::default(),
            )?;
            if request.cursor.is_none() {
                record_compiled(
                    reader, services, operation, request, &reading, compiled, history,
                )?;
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
    let (reading, record, _) = prepare(reader, request)?;
    prepared(
        reader,
        services,
        operation,
        &reading,
        |compiled, mut snapshot, header, near| {
            snapshot.selector.clone_from(&request.target);
            let header = trace_header(reader, request, compiled, header, near)?;
            rows_stream(
                operation,
                reader,
                services,
                request,
                &reading,
                &rows::Rows::Object(&record, ReadRecordKind::Presentation),
                snapshot,
                header,
                None,
                None,
                ReadFooter::default(),
                output,
                true,
            )
        },
    )
}
