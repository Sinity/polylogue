/// The part of the parsers this module versions: raise its number when a
/// change here changes the rows a parser yields.
pub const PART: crate::origin::ParserPart = crate::origin::ParserPart::new("inline-bytes", 1);

use crate::parse::ExtractedBlob;
use base64::Engine as _;
use polylogue_model::{Attachment, AttachmentFailure, BlobHash, Json, JsonExt};

pub(crate) fn decode_bytes(data: Option<&str>) -> Result<Vec<u8>, AttachmentFailure> {
    let data = data.ok_or(AttachmentFailure::InvalidBase64)?;
    // A decoder error can include a byte from the original attachment.
    let Ok(bytes) = base64::engine::general_purpose::STANDARD.decode(data) else {
        return Err(AttachmentFailure::InvalidBase64);
    };
    Ok(bytes)
}

/// Anthropic image and document blocks state inline bytes in a base64 source.
pub(crate) fn decode_anthropic(source: &Json) -> Option<Result<Vec<u8>, AttachmentFailure>> {
    (source.str("type") == Some("base64")).then(|| decode_bytes(source.str("data")))
}

pub(crate) type InlineDescriptor = Result<(BlobHash, u64), AttachmentFailure>;

/// AI Studio also writes line-wrapped, unpadded and URL-safe base64.
pub(crate) fn decode_wrapped(data: Option<&str>) -> Result<Vec<u8>, AttachmentFailure> {
    use base64::engine::general_purpose::{STANDARD, STANDARD_NO_PAD, URL_SAFE, URL_SAFE_NO_PAD};
    let data = data.ok_or(AttachmentFailure::InvalidBase64)?;
    let data: String = data.chars().filter(|c| !c.is_ascii_whitespace()).collect();
    [STANDARD, STANDARD_NO_PAD, URL_SAFE, URL_SAFE_NO_PAD]
        .iter()
        .find_map(|engine| engine.decode(&data).ok())
        .ok_or(AttachmentFailure::InvalidBase64)
}

/// A claimed inline value becomes a blob only after its bytes decode.
pub(crate) fn decode(
    data: Option<&str>,
    blobs: &mut Vec<ExtractedBlob>,
) -> Result<(BlobHash, u64), AttachmentFailure> {
    Ok(keep(decode_bytes(data)?, blobs))
}

/// Fills an attachment from the decoded bytes of a claimed inline value: its
/// blob and size, or why the bytes did not decode. The caller picks the
/// decoder its source's spelling needs.
pub(crate) fn attach(
    attachment: &mut Attachment,
    decoded: Result<Vec<u8>, AttachmentFailure>,
    blobs: &mut Vec<ExtractedBlob>,
) {
    describe(attachment, decoded.map(|bytes| keep(bytes, blobs)));
}

pub(crate) fn describe(attachment: &mut Attachment, decoded: InlineDescriptor) {
    match decoded {
        Ok((hash, size)) => {
            attachment.blob = Some(hash);
            attachment.size = Some(size);
        }
        Err(failure) => attachment.failure = Some(failure),
    }
}

fn keep(bytes: Vec<u8>, blobs: &mut Vec<ExtractedBlob>) -> (BlobHash, u64) {
    let hash = BlobHash::of(&bytes);
    let size = bytes.len() as u64;
    blobs.push(ExtractedBlob { hash, size, bytes });
    (hash, size)
}
