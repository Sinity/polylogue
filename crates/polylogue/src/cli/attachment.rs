//! `attachment:… read --to FILE` writes the file only after every byte range
//! and the whole BLAKE3 check out. The temporary file is private and removed
//! on failure.
use crate::protocol::line::BytePage;
use crate::protocol::line::{LineAnswer, Rows, StepAnswer, StepOutcome};
use crate::protocol::verbs::Step;
use base64::Engine as _;
use command_surface::{Answer, RunnableRequest};
use polylogue_model::Code;
use serde_json::Value;
use std::io::Write;
use std::path::Path;
use std::process::ExitCode;

/// Whether the line reads an attachment: its selection is one
/// `attachment:` reference and its one step is `read`.
pub(crate) fn reads_attachment(rows: &Rows) -> bool {
    matches!(rows.steps.as_slice(), [Step::Read(_)])
        && rows.selection.as_deref().is_some_and(|text| {
            matches!(
                polylogue_model::Reference::parse(text.trim()),
                Ok(polylogue_model::Reference::Attachment { .. })
            )
        })
}

/// Reads every range of the attachment and writes it to `path`.
pub(crate) fn write_to(
    client: &crate::config::Client,
    request: &RunnableRequest,
    path: &Path,
    json: bool,
) -> ExitCode {
    match write(client, request, path) {
        Ok(written) => {
            if json {
                println!(
                    "{}",
                    serde_json::to_string(&Answer::ok(serde_json::json!({"written":written})))
                        .expect("answer serializes")
                );
            }
            ExitCode::SUCCESS
        }
        Err(stop) => super::fail_answer(client.output, json, &stop.answer(Code::AttachmentOutput)),
    }
}

fn write(
    client: &crate::config::Client,
    request: &RunnableRequest,
    path: &Path,
) -> Result<std::path::PathBuf, Stop> {
    let daemon = crate::client::Address::of(&client.paths, &client.archive);
    let mut temporary = super::staged_file::StagedFile::new(path)?;
    let mut request = request.clone();
    let mut hasher = blake3::Hasher::new();
    let mut offset = 0;
    let mut selected = None;
    loop {
        let answer = crate::client::call_ready(&daemon, &request)?;
        let page = super::run_line::reply(answer, "attachment", |reply| match reply {
            StepAnswer::Attachment(page) => Some(*page),
            _ => None,
        })?;
        if page.offset != offset {
            return Err("attachment range is not contiguous".into());
        }
        let identity = (page.input.clone(), page.blob, page.size);
        if selected
            .as_ref()
            .is_some_and(|previous| previous != &identity)
        {
            return Err("attachment changed between ranges".into());
        }
        selected = Some(identity);
        let bytes = base64::engine::general_purpose::STANDARD.decode(page.content_base64)?;
        let end = offset
            .checked_add(bytes.len() as u64)
            .ok_or("attachment offset overflow")?;
        if end > page.size || bytes.is_empty() && page.next.is_some() {
            return Err("invalid attachment range length".into());
        }
        temporary.write_all(&bytes)?;
        hasher.update(&bytes);
        offset = end;
        match page.next {
            Some(next) => {
                request.arguments["steps"][0]["cursor"] = Value::String(next);
            }
            None => {
                if offset != page.size || hasher.finalize().as_bytes() != &page.blob.0 {
                    return Err("complete attachment length or hash differs".into());
                }
                return Ok(temporary.commit()?);
            }
        }
    }
}
