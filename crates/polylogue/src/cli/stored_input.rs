//! `dev input ID` writes an input's stored bytes, range after range, to
//! standard output or to `--to FILE`. A file replaces its target only once
//! every byte is there and, for an input named by its content, the bytes
//! hash to its ID.
use super::Stop;
use crate::cli::calling_process::{self, StoredInputOutput};
use crate::protocol::input::Page;
use base64::Engine as _;
use command_surface::{Answer, ParsedCommand};
use polylogue_model::{BlobHash, Code};
use serde::Deserialize as _;
use serde_json::{Value, json};
use std::io::{self, Write};
use std::path::Path;
use std::process::ExitCode;

pub(crate) fn output(
    values: &ParsedCommand,
    answer: &Answer<Value>,
    client: &crate::config::Client,
    json: bool,
) -> ExitCode {
    let options: StoredInputOutput = match calling_process::options(values) {
        Ok(options) => options,
        Err(message) => return super::fail(client.output, json, Code::BadRequest, &message),
    };
    let result = match options.to {
        Some(to) => write_file(values, answer, client, Path::new(&to), json),
        None if json => return super::json_answer(answer, client.output),
        None => write_ranges(values, answer, client, &mut io::stdout().lock()),
    };
    match result {
        Ok(_) => ExitCode::SUCCESS,
        Err(stop) => super::fail_answer(client.output, json, &stop.answer(Code::Io)),
    }
}

fn write_file(
    values: &ParsedCommand,
    answer: &Answer<Value>,
    client: &crate::config::Client,
    path: &Path,
    json: bool,
) -> Result<bool, Stop> {
    let mut file = super::staged_file::StagedFile::new(path)?;
    if !write_ranges(values, answer, client, &mut file)? {
        return Err("the file was not written to its end".into());
    }
    let written = file.commit()?;
    if json {
        println!(
            "{}",
            serde_json::to_string(&Answer::ok(json!({ "written": written })))
                .expect("answer serializes")
        );
    }
    Ok(true)
}

/// Writes the ranges from the one in `answer` to the end the first one
/// named; bytes the input gains meanwhile are left out. False when whoever
/// read the output closed it before the end.
fn write_ranges(
    values: &ParsedCommand,
    answer: &Answer<Value>,
    client: &crate::config::Client,
    out: &mut impl Write,
) -> Result<bool, Stop> {
    let daemon = crate::client::Address::of(&client.paths, &client.archive);
    let mut request = values.request.clone();
    let mut page = page(answer)?;
    let (start, chain, size) = (page.offset, page.chain, page.size);
    let content = BlobHash::parse(&page.input).ok().filter(|_| start == 0);
    let mut hasher = blake3::Hasher::new();
    let mut at = start;
    loop {
        if (page.chain, page.offset) != (chain, at) {
            return Err("the stored ranges do not follow each other".into());
        }
        let mut bytes = base64::engine::general_purpose::STANDARD.decode(&page.content_base64)?;
        bytes.truncate(usize::try_from(size - at).unwrap_or(usize::MAX));
        if let Err(error) = out.write_all(&bytes) {
            return ended(error);
        }
        hasher.update(&bytes);
        at += bytes.len() as u64;
        if at == size {
            break;
        }
        if bytes.is_empty() {
            return Err("a stored range is empty".into());
        }
        request.arguments["offset"] = at.into();
        request.arguments["chain"] = chain.into();
        let answer = crate::client::call_ready(&daemon, &request)?;
        if answer.is_error() {
            return Err(Stop::Refused(Box::new(answer)));
        }
        page = self::page(&answer)?;
    }
    if let Err(error) = out.flush() {
        return ended(error);
    }
    if content.is_some_and(|content| hasher.finalize().as_bytes() != &content.0) {
        return Err("the bytes do not hash to the input's ID".into());
    }
    Ok(true)
}

fn ended(error: io::Error) -> Result<bool, Stop> {
    if error.kind() == io::ErrorKind::BrokenPipe {
        Ok(false)
    } else {
        Err(error.into())
    }
}

fn page(answer: &Answer<Value>) -> Result<Page, Stop> {
    let value = answer.value().ok_or("the daemon returned no bytes")?;
    Page::deserialize(value).map_err(Stop::from)
}
