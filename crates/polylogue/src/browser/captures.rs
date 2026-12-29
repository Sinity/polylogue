//! Each conversation's captures, appended to one log file and synced. A
//! lock file beside the log serializes writers.
use polylogue_model::capture_log::{
    FILE_MAGIC, FileResult, HEADER_LEN, Header, MAGIC, Receipt, Slot,
};
use polylogue_sources::browser_capture::{check_spool_entry, observation_prefix, read_frame};
use polylogue_sources::browser_file;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;

use super::invalid;
use crate::daemon::Failure;
use command_surface::Answer;
use polylogue_model::Reason;
use serde_json::{Value, json};

#[derive(Debug)]
struct Frame {
    digest: String,
    start: u64,
    end: u64,
    new: bool,
}

fn append(path: &Path, bytes: &[u8], id: &str) -> io::Result<Frame> {
    let dir = path
        .parent()
        .ok_or_else(|| io::Error::other("capture has no parent"))?;
    fs::create_dir_all(dir)?;
    // The provider directory must also survive a power loss.
    if let Some(spool) = dir.parent() {
        File::open(spool)?.sync_all()?;
    }
    let lock_path = path.with_extension("lock");
    for target in [dir, path, &lock_path] {
        check_spool_entry(target)?;
    }
    let lock = OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .mode(0o600)
        .open(lock_path)?;
    lock.lock()?;
    let mut file = open(path)?;
    let submitted = Header::of(bytes);
    let encoded = submitted.encode();
    let identity = observation_prefix(id);
    let mut key = vec![0; identity.len()];
    let recorded = |file: &File, position: u64, new| -> io::Result<Frame> {
        file.sync_all()?;
        File::open(dir)?.sync_all()?;
        let start = position + HEADER_LEN as u64;
        Ok(Frame {
            digest: submitted.digest.clone(),
            start,
            end: start + submitted.length,
            new,
        })
    };
    let mut prefix = vec![0; MAGIC.len()];
    let read = file.read(&mut prefix)?;
    if read == 0 {
        file.write_all(MAGIC)?;
    } else if read < MAGIC.len() && MAGIC.starts_with(&prefix[..read]) {
        complete_tail(&mut file, 0, &[MAGIC, &encoded, bytes])?;
        return recorded(&file, MAGIC.len() as u64, true);
    } else if &prefix[..read] != MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "capture file is not a capture log".to_string(),
        ));
    }
    let length = file.metadata()?.len();
    let mut position = MAGIC.len() as u64;
    while position < length {
        file.seek(SeekFrom::Start(position))?;
        let mut header = [0; HEADER_LEN];
        match file.read_exact(&mut header) {
            Ok(()) => {}
            Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => {
                complete_tail(&mut file, position, &[&encoded, bytes])?;
                return recorded(&file, position, true);
            }
            Err(error) => return Err(error),
        }
        let header = Header::decode(&header)
            .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error.to_string()))?;
        let end = position
            .checked_add(HEADER_LEN as u64)
            .and_then(|start| start.checked_add(header.length))
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "capture range overflow".to_string(),
                )
            })?;
        if end > length {
            // A frame whose digest matches the bytes after it is complete and
            // acknowledged, with a damaged length: it is never truncated.
            let mut rest = blake3::Hasher::new();
            io::copy(&mut file, &mut rest)?;
            if rest.finalize().to_hex().as_str() == header.digest {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "a capture frame's length disagrees with its digest".to_string(),
                ));
            }
            // Only the last frame can be incomplete. A complete frame after
            // this one means its length was damaged, and the frames after it
            // were acknowledged: none of them is cut.
            if let Some(later) = complete_frame_after(&file, position + HEADER_LEN as u64, length)?
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "the capture frame at byte {position} runs past the end of the log, \
                         and a complete frame starts at byte {later}: its length is damaged; \
                         the log is left as it is"
                    ),
                ));
            }
            complete_tail(&mut file, position, &[&encoded, bytes])?;
            return recorded(&file, position, true);
        }
        if header == submitted {
            let mut previous = [0; 8192];
            for part in bytes.chunks(previous.len()) {
                file.read_exact(&mut previous[..part.len()])?;
                if &previous[..part.len()] != part {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "capture hash differs from the stored bytes",
                    ));
                }
            }
            return recorded(&file, position, false);
        }
        if header.length >= key.len() as u64 {
            file.read_exact(&mut key)?;
            if key == identity.as_bytes() {
                return Err(io::Error::new(
                    io::ErrorKind::AlreadyExists,
                    "observation ID already names different bytes",
                ));
            }
        }
        position = end;
    }
    file.seek(SeekFrom::End(0))?;
    file.write_all(&encoded)?;
    file.write_all(bytes)?;
    recorded(&file, position, true)
}

/// The start of the first complete frame (a header whose bytes follow it
/// whole and match its digest) at or after `from`, before `end`. Scanned in
/// bounded parts; a candidate's bytes are hashed as they are read.
fn complete_frame_after(file: &File, from: u64, end: u64) -> io::Result<Option<u64>> {
    use std::os::unix::fs::FileExt as _;
    const PART: usize = 64 << 10;
    let mut buffer = vec![0; PART + HEADER_LEN];
    let mut at = from;
    while at + HEADER_LEN as u64 <= end {
        let want = (end - at).min(buffer.len() as u64) as usize;
        file.read_exact_at(&mut buffer[..want], at)?;
        let starts = want + 1 - HEADER_LEN;
        for offset in 0..starts {
            let Ok(header) = Header::decode(&buffer[offset..offset + HEADER_LEN]) else {
                continue;
            };
            let start = at + offset as u64;
            let body = start + HEADER_LEN as u64;
            if body
                .checked_add(header.length)
                .is_none_or(|frame_end| frame_end > end)
            {
                continue;
            }
            let mut verifier = header.verifier();
            let mut read = 0;
            let mut part = vec![0; PART.min(header.length as usize)];
            while read < header.length {
                let take = (header.length - read).min(part.len() as u64) as usize;
                file.read_exact_at(&mut part[..take], body + read)?;
                verifier.update(&part[..take]);
                read += take as u64;
            }
            if verifier.verifies() {
                return Ok(Some(start));
            }
        }
        at += starts as u64;
    }
    Ok(None)
}

/// Writes `parts` as the frame that starts at `start`, where the file ends
/// in an incomplete frame. An incomplete frame was never acknowledged, so
/// the extension still holds its capture: when the tail is a prefix of the
/// submitted frame only the rest is appended, and otherwise the tail is
/// truncated before the frame is written whole.
fn complete_tail(file: &mut File, start: u64, parts: &[&[u8]]) -> io::Result<()> {
    let length = file.metadata()?.len().checked_sub(start).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            "capture tail starts beyond the end of the file".to_string(),
        )
    })?;
    let expected: usize = parts.iter().map(|part| part.len()).sum();
    let mut prefix = length <= expected as u64;
    if prefix {
        file.seek(SeekFrom::Start(start))?;
        let mut remaining = length as usize;
        let mut buffer = [0; 8192];
        'parts: for part in parts {
            let take = remaining.min(part.len());
            for chunk in part[..take].chunks(buffer.len()) {
                file.read_exact(&mut buffer[..chunk.len()])?;
                if &buffer[..chunk.len()] != chunk {
                    prefix = false;
                    break 'parts;
                }
            }
            remaining -= take;
        }
    }
    if !prefix {
        file.set_len(start)?;
        file.seek(SeekFrom::Start(start))?;
        for part in parts {
            file.write_all(part)?;
        }
        return Ok(());
    }
    file.seek(SeekFrom::End(0))?;
    let mut skip = length as usize;
    for part in parts {
        let before = skip.min(part.len());
        skip -= before;
        file.write_all(&part[before..])?;
    }
    Ok(())
}

fn open(path: &Path) -> io::Result<File> {
    OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .mode(0o600)
        .open(path)
}

/// Stores the supplied capture bytes before acknowledging them.
pub(super) fn store(
    host: &super::BrowserHost,
    bytes: &[u8],
) -> Result<command_surface::Answer<serde_json::Value>, crate::daemon::Failure> {
    use polylogue_model::JsonExt as _;
    // Capture bytes are private. Return the same refusal as for a non-object.
    let Ok(value) = serde_json::from_slice::<Value>(bytes) else {
        return Err(Failure::refusal(Reason::CaptureNotJson {}));
    };
    if !value.is_object() {
        return Err(Failure::refusal(Reason::CaptureNotJson {}));
    }
    let identity = |key| {
        value
            .pointer(key)
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
    };
    let (Some(provider), Some(conversation)) = (
        identity("/session/provider"),
        identity("/session/provider_session_id"),
    ) else {
        return Err(Failure::refusal(Reason::CaptureNamesNoConversation {}));
    };
    let raw = value
        .object("raw_provider_payload")
        .is_some_and(|o| !o.is_empty());
    let turns = value
        .pointer("/session/turns")
        .and_then(Value::as_array)
        .is_some_and(|t| !t.is_empty());
    if !raw && !turns {
        return Err(Failure::refusal(Reason::CaptureHasNoConversation {}));
    }
    let id = value["capture_id"]
        .as_str()
        .ok_or_else(|| invalid("missing observation ID"))?;
    if !id
        .strip_prefix("extension-")
        .and_then(|s| s.split_once(':'))
        .is_some_and(|(producer, item)| {
            [producer, item]
                .iter()
                .all(|s| uuid::Uuid::parse_str(s).is_ok_and(|id| id.to_string() == *s))
        })
        || !bytes.starts_with(observation_prefix(id).as_bytes())
        || value["schema_version"] != 2
        || polylogue_sources::origin::by_extension_name(provider).is_none()
        || value.pointer("/session/attachments").is_some()
    {
        return Err(invalid("invalid observation envelope"));
    }
    let frame = append(&host.capture_log(provider, conversation), bytes, id).map_err(|error| {
        if error.kind() == io::ErrorKind::AlreadyExists {
            invalid(error)
        } else {
            Failure::io(error)
        }
    })?;
    let receipt = Receipt {
        provider: provider.into(),
        conversation: conversation.into(),
        input: super::capture_log_path(provider, conversation),
        start: frame.start,
        end: frame.end,
        digest: frame.digest,
        observation_id: id.into(),
    };
    // A queued observation can predate an extension upgrade. Its producer
    // is the version on the accepted bytes, even on a retry.
    Ok(Answer::ok(json!({
        "receipt": receipt, "new": frame.new,
        "capture_version": identity("/provenance/extension_version"),
    })))
}

/// The files a stored capture names, each with the result the spool holds
/// for it: a body, or the provider's refusal while no body is held.
pub(super) fn inspect(
    host: &super::BrowserHost,
    receipt: &Receipt,
) -> Result<Answer<Value>, Failure> {
    let bytes = read_frame(&host.spool, receipt).map_err(|error| {
        if error.kind() == io::ErrorKind::InvalidData {
            invalid(error)
        } else {
            Failure::io(error)
        }
    })?;
    let mut listed = polylogue_sources::browser_capture::files(&bytes)
        .map_err(|problem| Failure::refusal(Reason::CaptureUnreadable { problem }))?;
    let log = host.spool.join(&receipt.input);
    let dir = log.parent().unwrap_or(&host.spool);
    let stream = browser_file::stream_prefix(&receipt.input);
    let mut names = Vec::new();
    for entry in fs::read_dir(dir).map_err(Failure::io)? {
        let name = entry.map_err(Failure::io)?.file_name();
        names.extend(name.into_string().ok().filter(|n| n.starts_with(&stream)));
    }
    let scope = listed["scope"].as_str().map(str::to_owned);
    for file in listed["files"].as_array_mut().into_iter().flatten() {
        let Ok(slot) = serde_json::from_value::<Slot>(file["slot"].clone()) else {
            continue;
        };
        let prefix = browser_file::prefix(receipt, &slot);
        for name in names.iter().filter(|name| name.starts_with(&prefix)) {
            let result = held(&dir.join(name))?.result;
            if result.receipt != *receipt || result.slot != slot || result.scope != scope {
                continue;
            }
            file["result"] = json!({"refusal": result.refusal});
            if result.refusal.is_none() {
                break;
            }
        }
    }
    File::open(dir)
        .and_then(|dir| dir.sync_all())
        .map_err(Failure::io)?;
    Ok(Answer::ok(listed))
}

/// Staging is a sibling of the watched spool. Only a complete, synced file
/// becomes visible, even if two native hosts finish the same request.
pub(super) struct Receiving {
    result: FileResult,
    path: std::path::PathBuf,
    temporary: tempfile::NamedTempFile,
    body_header: u64,
    hash: blake3::Hasher,
    pub(super) offset: u64,
}

/// One name for each outcome at a slot, so that storing it again finds it
/// and a body retrieved after a refusal does not collide with the refusal.
fn destination(
    host: &super::BrowserHost,
    result: &FileResult,
) -> Result<std::path::PathBuf, Failure> {
    let receipt = &result.receipt;
    if receipt.input != super::capture_log_path(&receipt.provider, &receipt.conversation)
        || blake3::Hash::from_hex(&receipt.digest).is_err()
        || receipt.start >= receipt.end
        || result.slot.field.is_empty()
        || result
            .refusal
            .as_deref()
            .is_some_and(|s| s.trim().is_empty())
    {
        return Err(invalid("invalid file receipt"));
    }
    let prefix = browser_file::prefix(receipt, &result.slot);
    let outcome = result.refusal.as_ref().map_or_else(
        || "body".to_owned(),
        |reason| blake3::hash(reason.as_bytes()).to_string(),
    );
    let path = host
        .spool
        .join(&receipt.input)
        .with_file_name(format!("{prefix}{outcome}.pfile"));
    check_spool_entry(path.parent().unwrap_or(&host.spool)).map_err(Failure::io)?;
    check_spool_entry(&path).map_err(Failure::io)?;
    Ok(path)
}

fn acknowledged(path: &Path, body: &Header, new: bool) -> Result<Answer<Value>, Failure> {
    let dir = path
        .parent()
        .ok_or_else(|| invalid("missing provider directory"))?;
    File::open(dir)
        .and_then(|d| d.sync_all())
        .map_err(Failure::io)?;
    Ok(Answer::ok(
        json!({"input":path.strip_prefix(dir.parent().unwrap_or(dir)).map_err(invalid)?,
        "digest":body.digest,"length":body.length,"new":new}),
    ))
}

/// A stored file result, verified whole and synced before it is reported.
fn held(path: &Path) -> Result<browser_file::Verified, Failure> {
    check_spool_entry(path).map_err(Failure::io)?;
    let file = File::open(path).map_err(Failure::io)?;
    let held = browser_file::verify(&file).map_err(Failure::io)?;
    file.sync_all().map_err(Failure::io)?;
    Ok(held)
}

impl Receiving {
    pub(super) fn begin(host: &super::BrowserHost, result: FileResult) -> Result<Self, Failure> {
        let path = destination(host, &result)?;
        let stage = host
            .spool
            .parent()
            .ok_or_else(|| invalid("no spool parent"))?;
        let mut temporary = tempfile::NamedTempFile::new_in(stage).map_err(Failure::io)?;
        let descriptor = serde_json::to_vec(&result).map_err(invalid)?;
        temporary.write_all(FILE_MAGIC).map_err(Failure::io)?;
        temporary
            .write_all(&Header::of(&descriptor).encode())
            .map_err(Failure::io)?;
        temporary.write_all(&descriptor).map_err(Failure::io)?;
        let body_header = temporary.stream_position().map_err(Failure::io)?;
        temporary.write_all(&[0; HEADER_LEN]).map_err(Failure::io)?;
        Ok(Self {
            result,
            path,
            temporary,
            body_header,
            hash: blake3::Hasher::new(),
            offset: 0,
        })
    }

    pub(super) fn part(&mut self, bytes: &[u8]) -> Result<(), Failure> {
        if self.result.refusal.is_some() || bytes.is_empty() {
            return Err(invalid("unexpected file data"));
        }
        self.temporary.write_all(bytes).map_err(Failure::io)?;
        self.offset = self
            .offset
            .checked_add(bytes.len() as u64)
            .ok_or_else(|| invalid("file offset overflow"))?;
        self.hash.update(bytes);
        Ok(())
    }

    pub(super) fn finish(mut self) -> Result<Answer<Value>, Failure> {
        let body = Header {
            length: self.offset,
            digest: self.hash.finalize().to_hex().to_string(),
        };
        self.temporary
            .seek(SeekFrom::Start(self.body_header))
            .map_err(Failure::io)?;
        self.temporary
            .write_all(&body.encode())
            .map_err(Failure::io)?;
        self.temporary.as_file().sync_all().map_err(Failure::io)?;
        let new = match fs::hard_link(self.temporary.path(), &self.path) {
            Ok(()) => true,
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {
                let held = held(&self.path)?;
                if held.result != self.result || held.body != body {
                    return Err(invalid("another result is stored for this file"));
                }
                false
            }
            Err(error) => return Err(Failure::io(error)),
        };
        acknowledged(&self.path, &body, new)
    }
}

#[cfg(test)]
mod tests;
