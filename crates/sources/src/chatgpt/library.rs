//! The Library list of a ChatGPT export, `library_files.json`: every file
//! the account holds, whether or not a conversation still shows it. Each
//! entry is a document naming its file by the provider's file ID, so the
//! file's bytes are found among the export's members the way a message's
//! attachment is, and an entry whose bytes the export lacks is still listed.

/// The part of the parsers this module versions: raise its number when a
/// change here changes the rows a parser yields.
pub const PART: crate::origin::ParserPart = crate::origin::ParserPart::new("chatgpt-library", 1);

use crate::RecordOutcome;
use crate::document::{Sink, message_id, session_id};
use crate::parse::{DocumentParser, Parse};
use crate::time;
use polylogue_model::{
    Attachment, AttachmentDirection, Block, Document, DocumentId, DocumentPurpose, Json, JsonExt,
    NativeId, Origin,
};
use std::path::Path;

pub const FILE: &str = "library_files.json";

pub(crate) fn open(path: &Path) -> Option<Parse> {
    (path.file_name()? == FILE).then(|| Parse::Document(Box::new(Library)))
}

struct Library;

impl DocumentParser for Library {
    fn document(&self, bytes: &[u8], sink: &mut Sink<'_>) {
        let bytes = crate::document::after_byte_order_mark(bytes);
        let entries = match serde_json::from_slice::<Vec<Json>>(bytes) {
            Ok(entries) => entries,
            Err(error) => {
                let outcome = RecordOutcome::unreadable(format!("malformed JSON: {error}"));
                sink.records.record("library_file", &outcome);
                return;
            }
        };
        for entry in &entries {
            let outcome = match document(entry) {
                Some(document) => {
                    sink.push_document(document);
                    RecordOutcome::Used
                }
                None => RecordOutcome::unreadable("no file_id"),
            };
            sink.records.record("library_file", &outcome);
        }
    }
}

fn document(entry: &Json) -> Option<Document> {
    let file = entry.text("file_id")?;
    // One stored file can be listed under several entries.
    let native = NativeId::new(&format!("library:{}", entry.text("id").unwrap_or(file))).ok()?;
    let id = DocumentId::new(Origin::new(super::ORIGIN).ok()?, native);
    let mut document = Document::new(id, DocumentPurpose::Context);
    document.title = entry.text("file_name").map(str::to_owned);
    document.set_time(
        ["file_upload_time", "created_at"]
            .iter()
            .find_map(|key| entry.get(key).and_then(time::rfc3339)),
    );
    // The entry as the provider wrote it, without the fields it left empty.
    let stated: serde_json::Map<String, Json> = entry
        .as_object()?
        .iter()
        .filter(|(_, value)| !value.is_null())
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect();
    let mut metadata = serde_json::json!({"library_file": stated});
    if let Some(session) = entry
        .text("origination_thread_id")
        .and_then(|id| session_id(super::ORIGIN, id))
    {
        metadata["session"] = session.to_string().into();
    }
    if let Some(message) = entry
        .text("origination_message_id")
        .and_then(|id| message_id(super::ORIGIN, id))
    {
        metadata["message"] = message.to_string().into();
    }
    document.metadata = metadata;
    let attachment = Attachment {
        name: document.title.clone(),
        media_type: entry.text("mime_type").map(str::to_owned),
        size: entry.u64("file_size_bytes"),
        source_id: Some(file.to_owned()),
        // The list does not say who made a file.
        direction: AttachmentDirection::Unknown,
        ..Attachment::default()
    };
    let image = attachment
        .media_type
        .as_deref()
        .is_some_and(|media| media.starts_with("image/"));
    document.blocks.push(if image {
        Block::Image(attachment)
    } else {
        Block::File(attachment)
    });
    Some(document)
}

#[cfg(test)]
mod tests;
