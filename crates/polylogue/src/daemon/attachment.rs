//! Checked attachment bytes through the usual application operation.
use super::service::{Daemon, error, store_error};
use base64::Engine as _;
use command_surface::Answer;
use polylogue_model::read::{CursorError, CursorSeal};
use serde::{Deserialize, Serialize};

pub(crate) const PAGE_BYTES: usize = 64 * 1024;

#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct BytePage {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub descriptor: Option<polylogue_store::assets::AttachmentResolution>,
    /// Receiving member input; inline bytes belong to the selected source slot.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input: Option<String>,
    pub blob: polylogue_model::BlobHash,
    pub size: u64,
    pub offset: u64,
    pub content_base64: String,
    pub next: Option<String>,
}

/// Names attachment cursors in the seal, so no other cursor opens as one.
const SEAL_DOMAIN: &[u8] = b"polylogue.attachment-cursor\0";

/// Sealed with the archive's key ([`CursorSeal`]), so only a
/// cursor this archive issued can supply a byte position.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Cursor {
    binding: String,
    source: CursorSource,
    offset: u64,
    // Receiving files may need their hash computed at the first byte read.
    // Subsequent ranges always carry the verified selection's hash.
    blob: Option<polylogue_model::BlobHash>,
}

/// Where the bytes a cursor continues come from.
#[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum CursorSource {
    /// A stored file the attachment matched, named by its input.
    Input { input: String },
    /// The bytes held inline in the message's block.
    Inline {
        message: polylogue_model::MessageId,
        block: usize,
        attachment: usize,
    },
}

impl Cursor {
    fn input(&self) -> Option<&str> {
        match &self.source {
            CursorSource::Input { input } => Some(input),
            CursorSource::Inline { .. } => None,
        }
    }
}

fn seal_for(reader: &polylogue_store::Reader<'_>) -> polylogue_store::Result<CursorSeal> {
    Ok(CursorSeal {
        key: reader.cursor_key()?,
        index_instance: reader.read_position()?.index_instance,
    })
}

/// Bind an action to the exact attachment resolution shown by this read.
pub(crate) fn first_cursor(
    reader: &polylogue_store::Reader<'_>,
    at: &polylogue_reading::AttachmentPlace,
) -> polylogue_store::Result<String> {
    let source = match &at.input {
        Some(input) => CursorSource::Input {
            input: input.clone(),
        },
        None => CursorSource::Inline {
            message: at.message.clone(),
            block: at.block,
            attachment: at.attachment,
        },
    };
    Ok(seal_for(reader)?.seal(
        SEAL_DOMAIN,
        &Cursor {
            binding: at.binding.clone(),
            source,
            offset: 0,
            blob: at.blob,
        },
    ))
}

/// One checked byte range of an attachment.
pub(crate) struct Range {
    pub message: polylogue_model::MessageId,
    pub block: usize,
    pub attachment: usize,
    pub input: Option<String>,
    pub length: usize,
    pub cursor: Option<String>,
}

pub(crate) fn read(range: Range, d: &Daemon) -> Answer<BytePage> {
    let Range {
        message,
        block,
        attachment,
        input,
        length,
        cursor,
    } = range;
    if length == 0 {
        return error(
            polylogue_model::Code::BadRequest,
            "attachment range length must be positive",
        );
    }
    let reader = match d.reads.reader() {
        Ok(reader) => reader,
        Err(e) => return store_error(&e),
    };
    let scope = reader.scope_token();
    let seal = match seal_for(&reader) {
        Ok(seal) => seal,
        Err(e) => return store_error(&e),
    };
    const STALE: &str = "the selected attachment changed; reopen the transcript to choose it again";
    let decoded = match cursor {
        Some(cursor) => match seal.open::<Cursor>(SEAL_DOMAIN, &cursor) {
            Ok(decoded) => Some(decoded),
            Err(CursorError::Stale | CursorError::EarlierBuild) => {
                return error(polylogue_model::Code::StaleCursor, STALE);
            }
            Err(CursorError::Invalid | CursorError::OtherReading(_)) => {
                return error(
                    polylogue_model::Code::BadRequest,
                    "invalid attachment cursor",
                );
            }
        },
        None => None,
    };
    let resolution = match reader.attachment(&message, block, attachment) {
        Ok(value) => value,
        Err(e) if decoded.is_some() && e.code() == polylogue_model::Code::NotFound => {
            return error(polylogue_model::Code::StaleCursor, STALE);
        }
        Err(e) => return store_error(&e),
    };
    if decoded
        .as_ref()
        .is_some_and(|cursor| cursor.binding != resolution.binding)
    {
        return error(polylogue_model::Code::StaleCursor, STALE);
    }
    let initial = decoded.as_ref().is_none_or(|cursor| cursor.offset == 0);
    let inline = CursorSource::Inline {
        message,
        block,
        attachment,
    };
    if let Some(cursor) = &decoded
        && let CursorSource::Inline { .. } = &cursor.source
    {
        if cursor.source != inline || resolution.inline_blob() != cursor.blob {
            return error(
                polylogue_model::Code::StaleCursor,
                "the inline attachment source changed; read the attachment again from its start",
            );
        }
        if input.is_some() {
            return error(
                polylogue_model::Code::BadRequest,
                "an inline attachment cursor does not select an input",
            );
        }
    }
    if input.is_none()
        && resolution.inline_blob().is_some()
        && decoded.as_ref().map_or_else(
            || resolution.matches.is_empty(),
            |cursor| cursor.source == inline,
        )
    {
        return inline_page(&reader, resolution, &seal, decoded, length, inline);
    }
    let chosen = input
        .as_deref()
        .or_else(|| decoded.as_ref().and_then(Cursor::input));
    // One input can have several independently witnessed Drive revisions.
    // Never pick the first revision on an ambiguous bare input.
    let mut inputs = std::collections::HashSet::new();
    let repeated = resolution
        .matches
        .iter()
        .map(|asset| asset.input.as_str())
        .filter(|input| !inputs.insert(*input))
        .collect::<std::collections::HashSet<_>>();
    let selector = |found: &polylogue_store::assets::AssetMatch| {
        if repeated.contains(found.input.as_str()) {
            format!("{}@{}", found.input, found.observation)
        } else {
            found.input.clone()
        }
    };
    let found = match chosen {
        Some(input) => resolution
            .matches
            .iter()
            .find(|found| selector(found) == input),
        None if resolution.state == polylogue_store::assets::AttachmentState::Available
            && resolution.matches.len() == 1 =>
        {
            resolution.matches.first()
        }
        None => None,
    };
    let Some(found) = found else {
        let message = if resolution.matches.is_empty() && !resolution.refusals.is_empty() {
            format!("attachment unavailable: {}", resolution.refusals.join(", "))
        } else if resolution.matches.is_empty() {
            let availability = resolution.source.failure.map_or_else(
                || resolution.state.as_str().to_owned(),
                |failure| format!("failed: {}", failure.describe()),
            );
            format!("the attachment has no stored file (availability: {availability})")
        } else {
            "select one of the stored files with --input".to_string()
        };
        let failure =
            crate::protocol::failure(polylogue_model::Code::AttachmentUnavailable, message)
                .with_candidates(resolution.matches.iter().map(selector).collect());
        return Answer::error(failure);
    };
    let selected = selector(found);
    if decoded
        .as_ref()
        .is_some_and(|cursor| cursor.input() != Some(selected.as_str()))
    {
        return error(
            polylogue_model::Code::BadRequest,
            "the cursor selects another input",
        );
    }
    let offset = decoded.as_ref().map_or(0, |cursor| cursor.offset);
    let blob = match decoded
        .as_ref()
        .and_then(|cursor| cursor.blob)
        .or(found.blob)
    {
        Some(hash) => hash,
        None => match reader.attachment_hash(found) {
            Ok(hash) => hash,
            Err(error) => return store_error(&error),
        },
    };
    if found.blob.is_some_and(|known| known != blob) {
        return error(
            polylogue_model::Code::StaleCursor,
            "the selected attachment hash changed; read the attachment again from its start",
        );
    }
    if offset > found.size || offset == found.size && offset != 0 {
        return error(
            polylogue_model::Code::BadRequest,
            "attachment cursor is outside the stored bytes",
        );
    }
    let end = offset
        .saturating_add(length.min(PAGE_BYTES) as u64)
        .min(found.size);
    if let Err(error) = reader.check() {
        return store_error(&error);
    }
    let bytes = match reader.attachment_range(found, offset..end) {
        Ok(bytes) => bytes,
        Err(e) => return store_error(&e),
    };
    if bytes.len() as u64 != end - offset {
        return store_error(&polylogue_store::StoreError::stored_data(
            "attachment range is incomplete",
        ));
    }
    let next = (end < found.size).then(|| {
        seal.seal(
            SEAL_DOMAIN,
            &Cursor {
                binding: resolution.binding.clone(),
                source: CursorSource::Input { input: selected },
                offset: end,
                blob: Some(blob),
            },
        )
    });
    let descriptor = initial.then(|| resolution.clone());
    let page = BytePage {
        descriptor,
        input: Some(found.input.clone()),
        blob,
        size: found.size,
        offset,
        content_base64: base64::engine::general_purpose::STANDARD.encode(bytes),
        next,
    };
    if let Err(error) = scope.check() {
        return store_error(&error);
    }
    Answer::ok(page)
}

fn inline_page(
    reader: &polylogue_store::Reader<'_>,
    resolution: polylogue_store::assets::AttachmentResolution,
    seal: &CursorSeal,
    cursor: Option<Cursor>,
    length: usize,
    source: CursorSource,
) -> Answer<BytePage> {
    use std::io::{Read, Seek, SeekFrom};
    let result = (|| -> polylogue_store::Result<BytePage> {
        reader.check()?;
        let hash = resolution
            .inline_blob()
            .expect("selected inline attachment");
        let blobs = reader.blob_reader()?;
        let extent = blobs.extent(&hashed_blobs::Hash(hash.0))?;
        let size = extent.decoded_len;
        if resolution
            .source
            .size
            .is_some_and(|expected| expected != size)
        {
            return Err(polylogue_store::StoreError::internal(
                "inline attachment size differs from its source",
            ));
        }
        let offset = cursor.as_ref().map_or(0, |cursor| cursor.offset);
        if offset > size || offset == size && offset != 0 {
            return Err(polylogue_store::StoreError::internal(
                "inline attachment cursor is outside its bytes",
            ));
        }
        // Initial availability requires the complete stored body, including
        // an encoded empty body. Continuations keep the same source and hash;
        // each selected range still passes the blob reader's integrity checks.
        let initial = cursor.as_ref().is_none_or(|cursor| cursor.offset == 0);
        if initial || size == 0 {
            blobs.verify_plain::<polylogue_store::StoreError>(
                &hashed_blobs::Hash(hash.0),
                size,
                |_| reader.check(),
            )?;
        }
        reader.check()?;
        let end = offset
            .saturating_add(length.min(PAGE_BYTES) as u64)
            .min(size);
        let scope = reader.scope_token();
        let limit = polylogue_store::read::limit::ReadLimit::current();
        let mut body = match blobs.read_plain(&hashed_blobs::Hash(hash.0), size, move || {
            scope
                .check()
                .map_err(|error| hashed_blobs::Error::Io(std::io::Error::other(error)))?;
            if let Some(limit) = &limit {
                limit
                    .check()
                    .map_err(|error| hashed_blobs::Error::Io(std::io::Error::other(error)))?;
            }
            Ok(())
        }) {
            Ok(body) => body,
            Err(error) => {
                reader.check()?;
                return Err(error);
            }
        };
        if let Err(error) = body.seek(SeekFrom::Start(offset)) {
            reader.check()?;
            return Err(error.into());
        }
        let mut bytes = Vec::new();
        if let Err(error) = body.take(end - offset).read_to_end(&mut bytes) {
            reader.check()?;
            return Err(error.into());
        }
        if bytes.len() as u64 != end - offset {
            return Err(polylogue_store::StoreError::internal(
                "inline attachment range is incomplete",
            ));
        }
        let next = (end < size).then(|| {
            seal.seal(
                SEAL_DOMAIN,
                &Cursor {
                    binding: resolution.binding.clone(),
                    source,
                    offset: end,
                    blob: Some(hash),
                },
            )
        });
        reader.check()?;
        Ok(BytePage {
            descriptor: initial.then_some(resolution),
            input: None,
            blob: hash,
            size,
            offset,
            content_base64: base64::engine::general_purpose::STANDARD.encode(bytes),
            next,
        })
    })();
    match result {
        Ok(page) => {
            if let Err(e) = reader.check() {
                return store_error(&e);
            }
            Answer::ok(page)
        }
        Err(e) => store_error(&e),
    }
}

#[cfg(test)]
mod tests;
