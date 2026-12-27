//! Attachment pages use stored file metadata. The byte operation checks bodies.
//! Stored descriptors and the names their sources gave stay unchanged.
use super::{AttachmentPlace, Error};
use polylogue_model::{Attachment, AttachmentFailure, MessageId, read::*};
use polylogue_store::{Reader, StoreError, assets::AttachmentState};

pub(super) type ReadyAttachment<'a> = dyn Fn(&AttachmentPlace) -> Result<ReadyCall, Error> + 'a;

pub(super) enum Evidence<'a> {
    Page(&'a polylogue_model::bundle::MessageRecord),
    Stream(&'a polylogue_store::assets::AttachmentExport),
}

enum Availability {
    Present(AttachmentPlace),
    Unknown(&'static str),
    Unavailable(String),
    Failed(AttachmentFailure),
}

fn resolve(
    reader: &Reader<'_>,
    message: &MessageId,
    block: u64,
    index: u64,
    attachment: &Attachment,
    evidence: Option<Evidence<'_>>,
) -> polylogue_store::Result<Availability> {
    reader.check()?;
    let Ok(block_index) = usize::try_from(block) else {
        return Err(StoreError::internal(format!(
            "attachment block {block} exceeds host address space"
        )));
    };
    let Ok(attachment_index) = usize::try_from(index) else {
        return Err(StoreError::internal(format!(
            "attachment index {index} exceeds host address space"
        )));
    };
    let opened;
    let resolution = match evidence {
        Some(Evidence::Stream(export)) => export
            .slots
            .get(&(block, index))
            .ok_or_else(|| StoreError::internal("attachment missing from projected message"))?,
        Some(Evidence::Page(row)) => {
            opened = reader.displayed_attachment(row, block_index, attachment_index)?;
            &opened
        }
        None => {
            // Paired results can belong to another message than their call.
            opened = reader.attachment(message, block_index, attachment_index)?;
            &opened
        }
    };
    if resolution.source != *attachment {
        return Err(polylogue_model::Reason::AttachmentDescriptorMismatch {
            message: message.to_string(),
            block,
            attachment: index,
        }
        .into());
    }
    let place = |input, blob| {
        Availability::Present(AttachmentPlace {
            message: message.clone(),
            block: block_index,
            attachment: attachment_index,
            input,
            binding: resolution.binding.clone(),
            blob,
        })
    };
    if let Some(hash) = resolution.inline_blob() {
        reader.blob_reader()?.extent(&hashed_blobs::Hash(hash.0))?;
        return Ok(place(None, Some(hash)));
    }
    if resolution.state == AttachmentState::Unavailable && !resolution.refusals.is_empty() {
        return Ok(Availability::Unavailable(resolution.refusals.join(", ")));
    }
    if !matches!(
        resolution.state,
        AttachmentState::Available | AttachmentState::Ambiguous
    ) && let Some(failure) = attachment.failure
    {
        return Ok(Availability::Failed(failure));
    }
    match resolution.state {
        AttachmentState::Unknown => Ok(Availability::Unknown(
            "the attachment has no source identity or import scope to match stored files",
        )),
        AttachmentState::Ambiguous => Ok(Availability::Unknown(
            "several bodies are stated for this attachment",
        )),
        AttachmentState::Unavailable => Ok(Availability::Unavailable(
            "the attachment's stored file is unavailable".into(),
        )),
        AttachmentState::Available => {
            let [asset] = resolution.matches.as_slice() else {
                return Err(StoreError::internal(
                    "an available attachment must match exactly one stored file",
                ));
            };
            Ok(place(Some(asset.input.clone()), asset.blob))
        }
    }
}

pub(super) fn prepare(
    reader: &Reader<'_>,
    mut item: ReadItem,
    index: u64,
    evidence: Option<Evidence<'_>>,
    ready: &ReadyAttachment<'_>,
) -> Result<ReadItem, Error> {
    let ItemKind::Attachment {
        attachment,
        availability,
        open,
        inline_bytes,
        verified_hash,
        ..
    } = &mut item.kind
    else {
        return Ok(item);
    };
    let (Some(message), Some(block)) = (&item.source.message, item.source.block) else {
        let body = match attachment.blob {
            Some(hash) => Some((hash, reader.stored_body(&hash)?)),
            None => None,
        };
        *availability = match body {
            Some((hash, None)) => ValueState::Unavailable {
                reason: polylogue_store::assets::not_stored(&hash),
            },
            _ => ValueState::Unknown {
                reason: Some("attachment has no recorded message and block".into()),
            },
        };
        if let Some((_, Some(length))) = body {
            attachment.size = Some(length);
        }
        *inline_bytes = None;
        *verified_hash = None;
        *open = None;
        return Ok(item);
    };
    reader.check()?;
    let resolved = match resolve(reader, message, block, index, attachment, evidence) {
        Ok(resolved) => resolved,
        Err(
            error @ (StoreError::Io(_)
            | StoreError::IoAt { .. }
            | StoreError::Blobs(_)
            | StoreError::BlobCorrupt(_)
            | StoreError::NotFound(_)
            | StoreError::Refused(_)
            | StoreError::StoredValue { .. }),
        ) => {
            // A cancellation or scope change outranks a simultaneous byte error.
            reader.check()?;
            Availability::Unavailable(error.to_string())
        }
        Err(error) => return Err(Error::Store(error)),
    };
    // A page never reads a body or claims to have verified its hash. The
    // attachment operation checks the bytes when the caller asks for them.
    *verified_hash = None;
    *inline_bytes = None;
    *open = None;
    match resolved {
        Availability::Present(place) => {
            // The hash names the bytes; a size stated beside it can be wrong.
            let hash = match place.input {
                Some(_) => attachment.blob,
                None => place.blob,
            };
            if let Some(hash) = hash {
                attachment.size = reader.stored_body(&hash)?.or(attachment.size);
            }
            *availability = ValueState::known("present".into());
            *open = Some(Box::new(ready(&place)?));
        }
        Availability::Unknown(reason) => {
            *availability = ValueState::Unknown {
                reason: Some(reason.into()),
            };
        }
        Availability::Unavailable(reason) => {
            *availability = ValueState::Unavailable { reason };
        }
        Availability::Failed(failure) => {
            *availability = ValueState::known(format!("failed: {}", failure.describe()));
        }
    }
    reader.check()?;
    Ok(item)
}

#[cfg(test)]
mod tests;
