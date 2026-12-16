//! Markdown the harness keeps outside a conversation. A rewrite is a
//! different citable document even if the file keeps the same path.
use super::*;
use crate::locations::{SideFile, SideKind};
use crate::parse::{DocumentParser, Parse};
use polylogue_model::{Block, Document, DocumentId, DocumentPurpose};
use std::path::Path;

pub const PART: crate::origin::ParserPart = crate::origin::ParserPart::new("native-documents", 1);

pub struct NativeDocument {
    tool: &'static str,
    purpose: DocumentPurpose,
    title: String,
    directory: Option<std::path::PathBuf>,
}

impl NativeDocument {
    pub fn at(path: &Path, file: SideFile) -> Option<Self> {
        let purpose = match file.kind {
            SideKind::Instructions => DocumentPurpose::Instruction,
            SideKind::Memory
                if path
                    .extension()
                    .is_some_and(|e| e.eq_ignore_ascii_case("md")) =>
            {
                DocumentPurpose::Memory
            }
            _ => return None,
        };
        Some(Self {
            tool: file.tool,
            purpose,
            title: path.file_name()?.to_str()?.into(),
            directory: path.parent().map(Path::to_path_buf),
        })
    }

    pub fn open(self, input: &str, chain: i64) -> Parse {
        Parse::Document(Box::new(NativeParser {
            file: self,
            input: input.into(),
            chain,
        }))
    }
}

struct NativeParser {
    file: NativeDocument,
    input: String,
    chain: i64,
}

impl DocumentParser for NativeParser {
    fn document(&self, bytes: &[u8], sink: &mut Sink<'_>) {
        let outcome = match std::str::from_utf8(bytes) {
            Ok(text) => {
                let origin = Origin::new(self.file.tool).expect("registered tool name");
                let native = NativeId::new(&format!("document:{}:{}", self.input, self.chain))
                    .expect("an archived input has an identity");
                let mut document =
                    Document::new(DocumentId::new(origin, native), self.file.purpose);
                document.title = Some(self.file.title.clone());
                document.metadata = serde_json::json!({"input":self.input,"chain":self.chain,"tool":self.file.tool,"directory":self.file.directory.as_deref().and_then(Path::to_str)});
                document.blocks.push(Block::Text {
                    text: text.to_owned(),
                });
                sink.push_document(document);
                crate::RecordOutcome::Used
            }
            Err(error) => {
                crate::RecordOutcome::unreadable(format!("invalid UTF-8 document: {error}"))
            }
        };
        sink.records.record("document", &outcome);
    }
}
