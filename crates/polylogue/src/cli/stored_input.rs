//! `dev input ID` writes an input's stored bytes, range after range, to
//! standard output or to `--to FILE`. A file replaces its target only once
//! every byte is there and, for an input named by its content, the bytes
//! hash to its ID.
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

enum Stopped {
    /// The daemon refused a range.
    Refused(Box<Answer<Value>>),
    Output(String),
    /// Whoever read standard output has what it wanted.
    PipeClosed,
}

impl From<String> for Stopped {
    fn from(message: String) -> Self {
        Self::Output(message)
    }
}

impl From<io::Error> for Stopped {
    fn from(error: io::Error) -> Self {
        if error.kind() == io::ErrorKind::BrokenPipe {
            Self::PipeClosed
        } else {
            Self::Output(error.to_string())
        }
    }
}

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
        Ok(()) | Err(Stopped::PipeClosed) => ExitCode::SUCCESS,
        Err(Stopped::Refused(answer)) => super::fail_answer(client.output, json, &answer),
        Err(Stopped::Output(message)) => super::fail(client.output, json, Code::Io, &message),
    }
}

fn write_file(
    values: &ParsedCommand,
    answer: &Answer<Value>,
    client: &crate::config::Client,
    path: &Path,
    json: bool,
) -> Result<(), Stopped> {
    let mut file = super::staged_file::StagedFile::new(path)?;
    write_ranges(values, answer, client, &mut file)?;
    let written = file.commit()?;
    if json {
        println!(
            "{}",
            serde_json::to_string(&Answer::ok(json!({ "written": written })))
                .expect("answer serializes")
        );
    }
    Ok(())
}

/// Writes the ranges from the one in `answer` to the end the first one
/// named; bytes the input gains meanwhile are left out.
fn write_ranges(
    values: &ParsedCommand,
    answer: &Answer<Value>,
    client: &crate::config::Client,
    out: &mut impl Write,
) -> Result<(), Stopped> {
    let daemon = crate::client::Address::of(&client.paths, &client.archive);
    let mut request = values.request.clone();
    let mut page = page(answer)?;
    let (start, chain, size) = (page.offset, page.chain, page.size);
    let content = BlobHash::parse(&page.input).ok().filter(|_| start == 0);
    let mut hasher = blake3::Hasher::new();
    let mut at = start;
    loop {
        if (page.chain, page.offset) != (chain, at) {
            return Err("the stored ranges do not follow each other"
                .to_owned()
                .into());
        }
        let mut bytes = base64::engine::general_purpose::STANDARD
            .decode(&page.content_base64)
            .map_err(|error| error.to_string())?;
        bytes.truncate(usize::try_from(size - at).unwrap_or(usize::MAX));
        out.write_all(&bytes)?;
        hasher.update(&bytes);
        at += bytes.len() as u64;
        if at == size {
            break;
        }
        if bytes.is_empty() {
            return Err("a stored range is empty".to_owned().into());
        }
        request.arguments["offset"] = at.into();
        request.arguments["chain"] = chain.into();
        let answer =
            crate::client::call_ready(&daemon, &request).map_err(|error| error.to_string())?;
        if answer.is_error() {
            return Err(Stopped::Refused(Box::new(answer)));
        }
        page = self::page(&answer)?;
    }
    out.flush()?;
    if content.is_some_and(|content| hasher.finalize().as_bytes() != &content.0) {
        return Err("the bytes do not hash to the input's ID".to_owned().into());
    }
    Ok(())
}

fn page(answer: &Answer<Value>) -> Result<Page, Stopped> {
    let value = answer
        .value()
        .ok_or("the daemon returned no bytes".to_owned())?;
    Page::deserialize(value).map_err(|error| error.to_string().into())
}
