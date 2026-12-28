//! The files in which a tool keeps an output too long for its transcript:
//! which one a result names, and the text a search reads of it. The index
//! relates them by one spelling (`output_file.file`, `side_file.file`).

use crate::Result;
use polylogue_model::SessionId;
use polylogue_sources::locations::{SideFile, SideKind};

/// How the index spells the output file `name` of `session`.
pub(crate) fn key(session: &SessionId, name: &str) -> String {
    format!("{session}/{name}")
}

/// The spelling of the side file at `path`, when it holds a tool's output
/// for a known session.
pub(crate) fn key_of(side: &SideFile, path: &str) -> Option<String> {
    let session = side.session.as_ref()?;
    let name = path.rsplit('/').next()?;
    (side.kind == SideKind::ToolOutput).then(|| key(session, name))
}

/// How much of a file a search reads, from its beginning. Each search thread
/// holds the text it writes whole, and so does a read that cuts a snippet.
pub(crate) const READ_BYTES: u64 = 8 * 1024 * 1024;

/// How far into a file a NUL byte says that it is not text, as Git has it.
const PROBED_BYTES: usize = 8_000;

/// How much of a result's file its search entry holds, as
/// `output_file.state` has it. A file not stored is `absent` there, and one
/// whose entry is still to be written `waiting`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FileState {
    Whole,
    /// Only its first [`READ_BYTES`], or nothing because another result of
    /// the same text has its file in the entry.
    Part,
    /// Nothing: the file is not text.
    Binary,
}

impl FileState {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Whole => "whole",
            Self::Part => "part",
            Self::Binary => "binary",
        }
    }
}

/// The newest stored bytes of `input` as searched, and how much of the file
/// that is; `None` when the archive holds none.
pub(crate) fn read(archive: &crate::Archive, input: &str) -> Result<Option<(String, FileState)>> {
    let Some((latest, stored)) = archive.open_latest_chain(input)? else {
        return Ok(None);
    };
    let bytes = stored.read_range(&archive.blobs()?, 0, latest.length.min(READ_BYTES))?;
    if bytes.iter().take(PROBED_BYTES).any(|byte| *byte == 0) {
        return Ok(Some((String::new(), FileState::Binary)));
    }
    let state = if latest.length > READ_BYTES {
        FileState::Part
    } else {
        FileState::Whole
    };
    Ok(Some((text(&bytes), state)))
}

/// What a search entry holds of a result: the part in the transcript, then
/// its file. Snippets are cut from the same text.
pub(crate) fn joined(part: &str, file: &str) -> String {
    format!("{part}\n{file}")
}

/// The words of an output file. A tool of an MCP server keeps its result's
/// content parts as JSON, whose escapes would join a word to the line break
/// before it: their texts are read instead.
fn text(bytes: &[u8]) -> String {
    #[derive(serde::Deserialize)]
    struct Part {
        text: Option<String>,
    }
    if bytes.starts_with(b"[")
        && let Ok(parts) = serde_json::from_slice::<Vec<Part>>(bytes)
    {
        let texts: Vec<String> = parts.into_iter().filter_map(|part| part.text).collect();
        if !texts.is_empty() {
            return texts.join("\n");
        }
    }
    String::from_utf8_lossy(bytes).into_owned()
}

#[cfg(test)]
mod tests;
