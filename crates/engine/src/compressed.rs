//! Rollouts share recorded identities across locations and encodings. Decoding
//! streams into compressed preparation; no plaintext transcript is staged.
use crate::*;
use polylogue_sources::origin::{InputIdentity, RecordedId};
use std::io::Read;

/// A file named by the ID it states rather than by its place (a Codex
/// rollout, plain or compressed), with how it states it. The origin's
/// other files are locations.
pub(crate) fn provider_id(
    found: &collect::FoundFile,
) -> Option<polylogue_sources::origin::ProviderId> {
    match found.origin.input_identity {
        polylogue_sources::InputIdentity::ProviderId(id)
            if is_compressed(found) || (id.named)(&found.path) =>
        {
            Some(id)
        }
        _ => None,
    }
}

const UNIDENTIFIED_ROLLOUT: &str = "codex:unidentified-rollout:";

pub(crate) fn rollout_input(
    recorded: RecordedId,
    machine: &str,
    path: &Path,
    compressed: bool,
) -> Option<String> {
    match recorded {
        RecordedId::Named(id) => Some(InputIdentity::provider_named(&id, machine)),
        RecordedId::Incomplete => None,
        RecordedId::Unrecognized => {
            let location = if compressed {
                location_id(machine, &path.with_extension(""))
            } else {
                location_id(machine, path)
            };
            Some(format!("{UNIDENTIFIED_ROLLOUT}{location}"))
        }
    }
}

/// The stored input name records that the provider did not identify it.
/// It still means the same thing when a rebuild reads the chain alone.
pub(crate) fn rollout_refusal(input: &InputKey) -> Option<&'static str> {
    input
        .id
        .starts_with(UNIDENTIFIED_ROLLOUT)
        .then_some("first complete Codex rollout record does not name a session")
}

pub(crate) fn is_compressed(found: &collect::FoundFile) -> bool {
    found.origin.compressed_form_of.is_some()
}

/// The origin whose parser reads a found file: its own, or for a compressed
/// file the origin it is a compressed form of.
pub(crate) fn read_as(found: &'static OriginSpec) -> &'static OriginSpec {
    found
        .compressed_form_of
        .and_then(polylogue_sources::origin::by_name)
        .unwrap_or(found)
}

/// The stored revision of `input` that holds exactly the bytes of `stream`.
pub(crate) fn matching_revision(
    reader: &polylogue_store::Reader<'_>,
    blobs: &Arc<polylogue_store::blobs::Blobs>,
    input: &str,
    mut stream: impl Read,
) -> polylogue_store::Result<Option<polylogue_store::read::RevisionPoint>> {
    let mut hash = blake3::Hasher::new();
    let mut length = 0u64;
    let mut buffer = [0; 65536];
    loop {
        let n = stream.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        hash.update(&buffer[..n]);
        length += n as u64;
    }
    let expected = hash.finalize();
    let mut found = None;
    reader.visit_revisions_at_length(input, length, |point| {
        let chain = reader.stored_chain(input, point.chain, point.length)?;
        let mut stream = chain.reader(Arc::clone(blobs));
        let mut actual = blake3::Hasher::new();
        loop {
            let n = stream.read(&mut buffer)?;
            if n == 0 {
                break;
            }
            actual.update(&buffer[..n]);
        }
        let matches = actual.finalize() == expected;
        if matches {
            found = Some(point);
        }
        Ok(matches)
    })?;
    Ok(found)
}

#[cfg(test)]
mod tests;
