//! Attachment pages use stored file metadata. The byte operation checks bodies.
//! Stored descriptors and the names their sources gave stay unchanged.
use super::{AttachmentPlace, Error};
use polylogue_model::{Attachment, MessageId, read::*};
use polylogue_store::{
    Reader, StoreError,
    assets::{AttachmentResolution, Availability},
};

pub(super) type ReadyAttachment<'a> = dyn Fn(&AttachmentPlace) -> Result<ReadyCall, Error> + 'a;

pub(super) enum Evidence<'a> {
    Page(&'a polylogue_model::bundle::MessageRecord),
    Stream(&'a polylogue_store::assets::AttachmentExport),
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
    if resolution.source.stated() != attachment.stated() {
        return Err(polylogue_model::Reason::AttachmentDescriptorMismatch {
            message: message.to_string(),
            block,
            attachment: index,
        }
        .into());
    }
    reader.attachment_availability(resolution)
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
        *availability = match attachment.blob {
            Some(hash) if reader.stored_body(&hash)?.is_none() => ValueState::Unavailable {
                reason: polylogue_store::assets::not_stored(&hash),
            },
            _ => ValueState::Unknown {
                reason: Some("attachment has no recorded message and block".into()),
            },
        };
        **attachment = reader.sized(attachment)?;
        *inline_bytes = None;
        *verified_hash = None;
        *open = None;
        return Ok(item);
    };
    reader.check()?;
    let resolved = match resolve(reader, message, block, index, attachment, evidence) {
        Ok(resolved) => resolved,
        Err(error) if AttachmentResolution::unavailable_error(&error) => {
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
    **attachment = reader.sized(attachment)?;
    match resolved {
        Availability::Present(place) => {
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
