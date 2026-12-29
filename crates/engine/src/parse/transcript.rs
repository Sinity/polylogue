//! Reuse both parser paths for an isolated transcript. The read has no
//! capture sender: attachment bytes have already been admitted or are missing.
use super::*;
use polylogue_store::{Reader, read::TranscriptCapture, writer::TranscriptReplay};

pub fn replay_transcript<'a>(
    source: &'a Reader<'_>,
    captures: Vec<TranscriptCapture>,
) -> Result<Reader<'a>, EngineError> {
    let mut replay = TranscriptReplay::new(source)?;
    let blobs = Arc::new(source.blob_reader()?);
    for (revision, prefix) in captures.into_iter().flat_map(|capture| capture.prefixes) {
        source.check()?;
        if prefix.stored == 0 {
            continue;
        }
        let chain = Pending::of(prefix, Found::Wanted(0), crate::DEFAULT_CHUNK)
            .ok_or_else(|| ChainFailure::refused("no parser for the historical input"))?;
        if let Some(reason) = chain.refusal() {
            return Err(ChainFailure::refused(reason).into());
        }
        let stored = source.stored_chain(&chain.input.id, chain.chain, chain.stored)?;
        let mut append = |part: ParsePart| -> Result<(), EngineError> {
            source.check()?;
            if let Some(failure) = &part.failure {
                return Err(failure.clone().into());
            }
            replay.append(&chain.input, revision.point, part)?;
            Ok(())
        };
        if let Some(Parse::Export(mut parser)) = chain.parser() {
            let mut scan = exports::ExportScan::of(&chain, &stored, &mut *parser, &blobs)?;
            while let Some(mut item) = scan.next(&mut *parser)? {
                check_attachments(&mut item.output)?;
                append(item.into_parse(&chain))?;
            }
        } else {
            let chunk = chain.first_bytes;
            let mut records = Records {
                stored,
                state: None,
                names: Names::in_memory(None),
                source: None,
                chunk,
                span: chunk,
                read_to: 0,
            };
            let mut reached = Reached::default();
            loop {
                source.check()?;
                let (rows, parsed_to, more) =
                    records.next_rows(&chain, &blobs, &mut reached, |_, output| {
                        source.check()?;
                        check_attachments(output)
                    })?;
                for part in rows.parts {
                    append(part)?;
                }
                reached.at = parsed_to;
                if !more {
                    break;
                }
            }
        }
    }
    Ok(replay.finish()?)
}

fn check_attachments(output: &mut polylogue_model::Output) -> Result<(), EngineError> {
    for blob in std::mem::take(&mut output.blobs) {
        if polylogue_model::BlobHash::of(&blob.bytes) != blob.hash
            || blob.bytes.len() as u64 != blob.size
        {
            return Err(ChainFailure::bytes_differ().into());
        }
    }
    Ok(())
}
