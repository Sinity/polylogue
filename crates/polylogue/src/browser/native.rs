//! Logical messages over Chrome's length-prefixed JSON frames. Large
//! messages travel as ordered base64 parts in either direction.

use super::{BrowserHost, invalid};
use crate::daemon::Failure;
use base64::Engine as _;
use command_surface::Answer;
use polylogue_model::{
    Reason,
    capture_log::{FileResult, Receipt},
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::io::{self, Read, Write};
use std::process::ExitCode;

const VERSION: u8 = 2;
const CHUNK: usize = 64 * 1024;
const B64: base64::engine::GeneralPurpose = base64::engine::general_purpose::STANDARD;

pub const CHROME_EXTENSION_ID: &str = "pcfmanpibdomhkfjiginenedmjjfgned";

// The bound is on a single transport part including the base64 and JSON
// envelope. A logical message and a streamed file can span any number.
pub(super) fn read_frame(input: &mut impl Read) -> io::Result<Option<Value>> {
    let mut len = [0u8; 4];
    match input.read_exact(&mut len) {
        Ok(()) => {}
        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(e) => return Err(e),
    }
    // Memory follows the bytes that arrive, not the length the header claims.
    let len = u32::from_ne_bytes(len);
    if len > (2 * CHUNK) as u32 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "oversized native part",
        ));
    }
    let len = u64::from(len);
    let mut buf = Vec::new();
    input.take(len).read_to_end(&mut buf)?;
    if buf.len() as u64 != len {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            format!("frame ended after {} of {len} bytes", buf.len()),
        ));
    }
    serde_json::from_slice(&buf)
        .map(Some)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}

#[derive(Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Outgoing<'a> {
    Ready {
        version: u8,
        offset: u64,
    },
    Part {
        version: u8,
        sequence: usize,
        data: String,
        last: bool,
    },
    Answer {
        version: u8,
        answer: &'a Answer<Value>,
    },
}

pub(super) fn write_frame(out: &mut impl Write, value: &impl Serialize) -> io::Result<()> {
    let bytes = serde_json::to_vec(value).map_err(io::Error::other)?;
    write_bytes(out, &bytes)
}

fn write_bytes(out: &mut impl Write, bytes: &[u8]) -> io::Result<()> {
    let len = u32::try_from(bytes.len()).map_err(io::Error::other)?;
    out.write_all(&len.to_ne_bytes())?;
    out.write_all(bytes)?;
    out.flush()
}

/// Writes a logical message, splitting its UTF-8 bytes below Chrome's limit.
pub(super) fn write_message(out: &mut impl Write, value: &impl Serialize) -> io::Result<()> {
    let bytes = serde_json::to_vec(value).map_err(io::Error::other)?;
    if bytes.len() <= CHUNK {
        return write_bytes(out, &bytes);
    }
    let count = bytes.len().div_ceil(CHUNK);
    for (sequence, part) in bytes.chunks(CHUNK).enumerate() {
        write_frame(
            out,
            &Outgoing::Part {
                version: VERSION,
                sequence,
                data: B64.encode(part),
                last: sequence + 1 == count,
            },
        )?;
    }
    Ok(())
}

fn version(frame: &Value) -> Result<(), Failure> {
    if frame["version"] == VERSION {
        Ok(())
    } else {
        Err(Failure::refusal(Reason::NativeVersionMismatch {
            version: frame["version"].as_u64(),
        }))
    }
}

fn next_frame(input: &mut impl Read, missing: &str) -> Result<Value, Failure> {
    let frame = read_frame(input)
        .map_err(invalid)?
        .ok_or_else(|| invalid(missing))?;
    version(&frame)?;
    Ok(frame)
}

// A final base64 quantum can represent up to two bytes beyond the
// transport limit even when the encoded length fits.
fn decode_part(frame: &Value) -> Result<Vec<u8>, Failure> {
    let (missing, too_long, oversized) = if frame["type"] == "data" {
        (
            "invalid file part",
            "invalid file part",
            "oversized file part",
        )
    } else {
        ("part needs data", "oversized part", "oversized part")
    };
    let data = frame["data"].as_str().ok_or_else(|| invalid(missing))?;
    if data.len() > CHUNK.div_ceil(3) * 4 {
        return Err(invalid(too_long));
    }
    let bytes = B64.decode(data).map_err(invalid)?;
    if bytes.len() > CHUNK {
        return Err(invalid(oversized));
    }
    Ok(bytes)
}

pub(super) fn read_message(input: &mut impl Read) -> Result<Option<Value>, Failure> {
    let Some(mut frame) = read_frame(input).map_err(invalid)? else {
        return Ok(None);
    };
    version(&frame)?;
    if frame["type"] != "part" {
        return Ok(Some(frame));
    }
    let mut bytes = Vec::new();
    let mut sequence = 0;
    loop {
        if frame["type"] != "part" || frame["sequence"].as_u64() != Some(sequence) {
            return Err(invalid("parts must arrive in order"));
        }
        bytes.extend(decode_part(&frame)?);
        match frame["last"].as_bool() {
            Some(true) => break,
            Some(false) => {}
            None => return Err(invalid("part needs last")),
        }
        sequence += 1;
        frame = next_frame(input, "message ended between parts")?;
    }
    let message = serde_json::from_slice(&bytes).map_err(invalid)?;
    version(&message)?;
    Ok(Some(message))
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Message {
    Status,
    Call {
        #[serde(flatten)]
        request: command_surface::RunnableRequest,
    },
    Capture {
        capture: String,
    },
    Inspect {
        receipt: Receipt,
    },
    File {
        result: FileResult,
        length: Option<u64>,
    },
    Spooled {
        provider: String,
        ids: Vec<String>,
    },
}

// Only one file part may be in flight. The sender checks every accepted
// offset, then supplies its own rolling SHA-256 over the ordered parts.
// The persisted frame uses the archive's ordinary BLAKE3 body hash.
fn receive(
    host: &BrowserHost,
    result: FileResult,
    length: Option<u64>,
    input: &mut impl Read,
    out: &mut impl Write,
) -> Result<Answer<Value>, Failure> {
    use sha2::{Digest, Sha256};
    let mut file = super::captures::Receiving::begin(host, result)?;
    let mut chain = [0u8; 32];
    loop {
        write_frame(
            out,
            &Outgoing::Ready {
                version: VERSION,
                offset: file.offset,
            },
        )
        .map_err(Failure::io)?;
        let frame = next_frame(input, "interrupted file transfer")?;
        if frame["offset"].as_u64() != Some(file.offset) {
            return Err(invalid("unexpected file offset"));
        }
        match frame["type"].as_str() {
            Some("finish") => {
                if length.is_some_and(|size| size != file.offset)
                    || frame["checksum"] != B64.encode(chain)
                {
                    return Err(invalid("file length or checksum mismatch"));
                }
                return file.finish();
            }
            Some("data") => {
                let bytes = decode_part(&frame)?;
                if length.is_some_and(|n| bytes.len() as u64 > n.saturating_sub(file.offset)) {
                    return Err(invalid("oversized file part"));
                }
                chain = Sha256::new()
                    .chain_update(chain)
                    .chain_update(&bytes)
                    .finalize()
                    .into();
                file.part(&bytes)?;
            }
            _ => return Err(invalid("invalid file transfer message")),
        }
    }
}

fn answer(
    host: &BrowserHost,
    mut message: Value,
    input: &mut impl Read,
    out: &mut impl Write,
) -> Result<Answer<Value>, Failure> {
    if let Some(object) = message.as_object_mut() {
        object.remove("version");
    }
    match serde_json::from_value(message).map_err(invalid)? {
        Message::Status => Ok(Answer::ok(json!({
            "revision": option_env!("POLYLOGUE_REVISION").filter(|revision| *revision != "unavailable"),
        }))),
        // A daemon that does not listen is answered with its reason, as on
        // every surface ([`crate::client::Exchange::call`]).
        Message::Call { request } => Ok(crate::client::Exchange::new(&request)
            .call(&host.socket)
            .unwrap_or_else(|error| {
                if error.kind() == io::ErrorKind::TimedOut {
                    Answer::error(crate::protocol::failure(
                        polylogue_model::Code::DeadlineExceeded,
                        error.to_string(),
                    ))
                } else {
                    Failure::refusal(Reason::DaemonDidNotAnswer {}).answer()
                }
            })),
        Message::Capture { capture } => super::captures::store(host, capture.as_bytes()),
        Message::Inspect { receipt } => super::captures::inspect(host, &receipt),
        Message::File { result, length } => receive(host, result, length, input, out),
        Message::Spooled { provider, ids } => {
            let spooled: Vec<_> = ids
                .iter()
                .map(|id| host.capture_log(&provider, id).exists())
                .collect();
            Ok(Answer::ok(
                json!({"provider": provider, "ids": ids, "spooled": spooled}),
            ))
        }
    }
}

/// Serves one logical request and returns the whole shared answer.
pub(super) fn serve(
    host: &BrowserHost,
    input: &mut impl Read,
    out: &mut impl Write,
) -> io::Result<()> {
    let answer = match read_message(input) {
        Ok(Some(message)) => {
            answer(host, message, input, out).unwrap_or_else(|failure| failure.answer())
        }
        Ok(None) => return Ok(()),
        Err(failure) => failure.answer(),
    };
    write_answer(out, &answer)
}

fn write_answer(out: &mut impl Write, answer: &Answer<Value>) -> io::Result<()> {
    write_message(
        out,
        &Outgoing::Answer {
            version: VERSION,
            answer,
        },
    )
}

/// The command Chrome runs for an extension allowed by the host manifest.
pub fn run(config: &polylogue_engine::Config, socket: std::path::PathBuf) -> ExitCode {
    let host = match BrowserHost::at(config, socket) {
        Ok(host) => host,
        Err(error) => {
            let answer = Failure::io(&error).answer();
            if let Err(send_error) = write_answer(&mut io::stdout().lock(), &answer) {
                eprintln!("polylogue internal browser-host: could not send refusal: {send_error}");
            }
            eprintln!("polylogue internal browser-host: {error}");
            return ExitCode::FAILURE;
        }
    };
    match serve(&host, &mut io::stdin().lock(), &mut io::stdout().lock()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("polylogue internal browser-host: {error}");
            ExitCode::FAILURE
        }
    }
}

/// The manifest Chrome reads: this binary, allowing only `extension_id`.
/// Keep the written key order so the installer still recognizes its earlier files.
pub fn manifest(binary: &std::path::Path, extension_id: &str) -> Value {
    let mut host: Value =
        serde_json::from_str(include_str!("../../../../extension/native-host.json"))
            .expect("the shared native host manifest is valid JSON");
    host["path"] = json!(binary);
    host["allowed_origins"] = json!([format!("chrome-extension://{extension_id}/")]);
    host
}
