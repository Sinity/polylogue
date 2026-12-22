//! Tool outputs too long for a transcript, which a tool keeps in a file
//! beside its sessions. A result names its file ([`named`]), reading shows
//! the file's text in the result's place, and the file is an event of its
//! session, so one no result names is still seen there.

/// The part of the parsers this module versions: raise its number when a
/// change here changes the rows a parser yields.
pub const PART: crate::origin::ParserPart = crate::origin::ParserPart::new("tool-output-files", 1);

use crate::RecordOutcome;
use crate::document::Sink;
use crate::locations::SideFile;
use crate::parse::{DocumentParser, Parse};
use polylogue_model::{Event, Json, OutputFile, SessionId};
use std::path::{Component, Path};

/// The output file a result names by `path`, when the path ends in the
/// directories `within` the tool gives `session`'s outputs. Any other path
/// names no stored output of the session.
pub(crate) fn named(path: &str, within: &[&str], session: SessionId) -> Option<OutputFile> {
    let mut names = Vec::new();
    for part in Path::new(path.trim()).components() {
        match part {
            Component::Normal(name) => names.push(name.to_str()?),
            Component::ParentDir => return None,
            Component::RootDir | Component::CurDir | Component::Prefix(_) => {}
        }
    }
    let (name, directories) = names.split_last()?;
    directories.ends_with(within).then(|| OutputFile {
        session,
        name: (*name).to_owned(),
    })
}

/// The path a note in a result's text gives after `marker`, to the end of
/// its line.
pub(crate) fn path_after<'a>(text: &'a str, marker: &str) -> Option<&'a str> {
    text.split_once(marker)?.1.lines().next()
}

/// The event's facts of an output file: its name, the call it names, if
/// any, and its size.
pub(crate) fn facts(name: &str, call: Option<&str>, size: usize) -> Json {
    let reference = name.rsplit_once('.').map_or(name, |(stem, _)| stem);
    serde_json::json!({"file": name, "ref": reference, "call_id": call, "size": size})
}

/// The parse of an output file found as `side` at `path`.
pub(crate) fn open(path: &Path, side: SideFile) -> Option<Parse> {
    let name = path.file_name()?.to_str()?.to_owned();
    // Grok CLI names the file by its call alone.
    let call = (side.tool == crate::grok_cli::ORIGIN)
        .then(|| name.strip_suffix(".log"))
        .flatten()
        .map(str::to_owned);
    Some(Parse::Document(Box::new(OutputParser {
        session: side.session?,
        name,
        call,
    })))
}

struct OutputParser {
    session: SessionId,
    name: String,
    call: Option<String>,
}

impl DocumentParser for OutputParser {
    /// The event cites the whole file and reports its size.
    fn strips_byte_order_mark(&self) -> bool {
        false
    }

    fn document(&self, bytes: &[u8], sink: &mut Sink<'_>) {
        sink.out.push_event(Event {
            range: Some((0, bytes.len() as u64)),
            ..Event::new(
                Some(self.session.clone()),
                "tool_output_file".to_owned(),
                None,
                facts(&self.name, self.call.as_deref(), bytes.len()),
            )
        });
        sink.records
            .record("tool_output_file", &RecordOutcome::Used);
    }
}

#[cfg(test)]
mod tests;
