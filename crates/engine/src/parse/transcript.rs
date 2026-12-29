//! Reuse both parser paths for an isolated transcript. The read has no
//! capture sender: attachment bytes have already been admitted or are missing.
use super::*;
use polylogue_store::{
    PendingChain, Reader,
    read::{CapturedRevision, TranscriptCaptures},
    writer::TranscriptReplay,
};
use std::collections::BTreeSet;

/// The transcript the captures state, and why files among them could not be
/// read whole. The ordinary index shows the rest of such a session as well.
pub fn replay_transcript<'a>(
    source: &'a Reader<'_>,
    captures: TranscriptCaptures,
) -> Result<(Reader<'a>, Vec<String>), EngineError> {
    let mut replay = TranscriptReplay::new(source, &captures)?;
    let blobs = Arc::new(source.blob_reader()?);
    let mut gaps = Vec::new();
    for capture in captures.inputs {
        for (revision, prefix) in capture.prefixes {
            if prefix.stored == 0 {
                continue;
            }
            let input = prefix.input.clone();
            match append(
                source,
                &mut replay,
                &blobs,
                &captures.sessions,
                revision,
                prefix,
            ) {
                Ok(()) => {}
                Err(EngineError::Chain(failure)) => {
                    gaps.push(format!("Input {input} could not be read whole: {failure}"));
                }
                Err(error) => return Err(error),
            }
        }
    }
    Ok((replay.finish()?, gaps))
}

fn append(
    source: &Reader<'_>,
    replay: &mut TranscriptReplay<'_>,
    blobs: &Arc<polylogue_store::blobs::Blobs>,
    sessions: &BTreeSet<String>,
    revision: CapturedRevision,
    prefix: PendingChain,
) -> Result<(), EngineError> {
    source.check()?;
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
        let mut scan = exports::ExportScan::of(&chain, &stored, &mut *parser, blobs)?;
        while let Some(mut item) = scan.next(&mut *parser)? {
            check_attachments(&mut item.output)?;
            keep_sessions(&mut item.output, sessions);
            append(item.into_parse(&chain))?;
        }
        return Ok(());
    }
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
            records.next_rows(&chain, blobs, &mut reached, |_, output| {
                source.check()?;
                check_attachments(output)?;
                keep_sessions(output, sessions);
                Ok(())
            })?;
        for part in rows.parts {
            append(part)?;
        }
        reached.at = parsed_to;
        if !more {
            return Ok(());
        }
    }
}

/// An export or a prompt history states many sessions. Compose only those
/// the reading is made of.
fn keep_sessions(output: &mut polylogue_model::Output, sessions: &BTreeSet<String>) {
    let of = |id: &polylogue_model::SessionId| sessions.contains(&id.to_string());
    output.sessions.retain(|session| of(&session.id));
    output.messages.retain(|row| of(&row.message.session));
    output
        .events
        .retain(|row| row.event.session.as_ref().is_none_or(of));
    output
        .links
        .retain(|link| of(&link.parent) && of(&link.child));
    output.background.retain(|update| of(&update.session));
    output.documents.clear();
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
