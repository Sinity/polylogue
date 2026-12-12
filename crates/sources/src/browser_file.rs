//! One browser fetch outcome. The archive keeps the original file together.
//! Only the checked body range is an attachment, including when it is empty.
use polylogue_model::capture_log::{
    FILE_MAGIC, FileResult, HEADER_LEN, Header, Receipt, Slot, Verifier,
};
use std::io::{self, BufReader, Read};
use std::path::Path;

pub const ORIGIN: &str = "browser-file";
/// Version of the checked descriptor and body interpretation. The archive
/// keeps this input whole, so the verifier runs when its evidence is read.
pub const PART: crate::origin::ParserPart = crate::origin::ParserPart::new("browser-file", 1);
pub(crate) const LOCATIONS: &[&str] = &["polylogue/browser-capture/*/*.pfile"];

pub(crate) fn recognize(path: &Path, head: &crate::document::Head<'_>) -> bool {
    path.extension()
        .is_some_and(|extension| extension == "pfile")
        && head.bytes.starts_with(FILE_MAGIC)
}

/// All outcomes for a spool-relative log share one indexed path prefix.
pub fn stream_prefix(input: &str) -> String {
    format!("{}-", blake3::hash(input.as_bytes()))
}

/// Names narrow the search. The complete receipt, descriptor and both
/// frames still have to match, including when a retry finds an existing file.
pub fn prefix(receipt: &Receipt, slot: &Slot) -> String {
    let key = blake3::hash(
        &serde_json::to_vec(&(&receipt.digest, slot)).expect("a capture slot serializes"),
    );
    format!("{}{key}-", stream_prefix(&receipt.input))
}

#[derive(Debug)]
pub struct Verified {
    pub result: FileResult,
    pub body_offset: u64,
    pub body: Header,
}

fn invalid(reason: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, reason.into())
}

fn header(input: &mut impl Read) -> io::Result<Header> {
    let mut bytes = [0; HEADER_LEN];
    input.read_exact(&mut bytes)?;
    Header::decode(&bytes).map_err(invalid)
}

/// Never allocate from a claimed frame length. JSON consumes just the
/// descriptor, and raw body bytes go directly to the digest.
struct Frame<'a, R> {
    bytes: io::Take<R>,
    digest: Verifier<'a>,
}

impl<'a, R: Read> Frame<'a, R> {
    fn new(input: R, header: &'a Header) -> Self {
        Self {
            bytes: input.take(header.length),
            digest: header.verifier(),
        }
    }

    fn finish(self) -> io::Result<()> {
        if !self.digest.verifies() {
            return Err(invalid("browser file frame length or digest mismatch"));
        }
        Ok(())
    }
}

impl<R: Read> Read for Frame<'_, R> {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        let count = self.bytes.read(buffer)?;
        self.digest.update(&buffer[..count]);
        Ok(count)
    }
}

fn frames(mut input: impl Read) -> io::Result<(FileResult, u64, Header)> {
    let mut magic = [0; FILE_MAGIC.len()];
    input.read_exact(&mut magic)?;
    if magic != FILE_MAGIC {
        return Err(invalid("invalid browser file signature"));
    }
    let metadata = header(&mut input)?;
    let body_offset = metadata
        .length
        .checked_add((FILE_MAGIC.len() + 2 * HEADER_LEN) as u64)
        .ok_or_else(|| invalid("browser file offset overflow"))?;
    let mut descriptor = Frame::new(&mut input, &metadata);
    let result: FileResult = serde_json::from_reader(BufReader::new(&mut descriptor))?;
    descriptor.finish()?;
    let body = header(&mut input)?;
    if body_offset.checked_add(body.length).is_none()
        || result
            .refusal
            .as_ref()
            .is_some_and(|reason| reason.trim().is_empty() || body.length != 0)
    {
        return Err(invalid("invalid browser file outcome"));
    }
    Ok((result, body_offset, body))
}

/// Reopen a verified range on the same pinned source version. Recheck
/// its boundaries without streaming unrelated bytes for each range read.
pub fn has_body(input: impl Read, offset: u64, body: &Header) -> io::Result<bool> {
    let (result, start, header) = frames(input)?;
    Ok(result.refusal.is_none() && start == offset && &header == body)
}

pub fn verify(mut input: impl Read) -> io::Result<Verified> {
    let (result, body_offset, body) = frames(&mut input)?;
    let mut bytes = Frame::new(&mut input, &body);
    io::copy(&mut bytes, &mut io::sink())?;
    bytes.finish()?;
    if input.read(&mut [0])? != 0 {
        return Err(invalid("trailing browser file data"));
    }
    Ok(Verified {
        result,
        body_offset,
        body,
    })
}

#[cfg(test)]
mod tests;
