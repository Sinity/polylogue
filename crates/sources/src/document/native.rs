//! Text a tool keeps outside a conversation: instructions, memories, plans,
//! workflow scripts and the files an agent wrote for its conversation. A
//! rewrite is a different citable document even if the file keeps the same
//! path: both name the input, and the chain that holds each.
use super::*;
use crate::locations::{SideFile, SideKind};
use crate::parse::{DocumentParser, Parse};
use polylogue_model::{Block, Document, DocumentId, DocumentPurpose};
use std::path::Path;

pub const PART: crate::origin::ParserPart = crate::origin::ParserPart::new("native-documents", 1);

pub struct NativeDocument {
    tool: &'static str,
    /// The session the document's path names.
    session: Option<polylogue_model::SessionId>,
    purpose: DocumentPurpose,
    title: String,
    directory: Option<std::path::PathBuf>,
}

impl NativeDocument {
    pub fn at(path: &Path, file: SideFile) -> Option<Self> {
        let named = |extension: &str| {
            path.extension()
                .is_some_and(|e| e.eq_ignore_ascii_case(extension))
        };
        let purpose = match file.kind {
            SideKind::Instructions => DocumentPurpose::Instruction,
            SideKind::Memory if named("md") => DocumentPurpose::Memory,
            SideKind::AgentArtifact
            | SideKind::Plan
            | SideKind::HistorySummary
            | SideKind::Knowledge
                if named("md") =>
            {
                DocumentPurpose::Context
            }
            SideKind::WorkflowScript if named("js") => DocumentPurpose::Context,
            _ => return None,
        };
        Some(Self {
            tool: file.tool,
            session: file.session,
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
                if let Some(session) = &self.file.session {
                    document.metadata["session"] = session.to_string().into();
                }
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
