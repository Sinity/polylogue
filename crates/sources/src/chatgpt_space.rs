//! ChatGPT Space connector captures and their ordinary document readings.
use crate::document::{Head, Kind, ShapeKey, Sink};
use crate::export::{self, ExportParser, ExportState, Input, ItemSink, ScanError, ScanStats};
use crate::fields::{ExpectedType, Fields, Rule};
use crate::origin::ParserPart;
use crate::time::SourceTime;
use crate::{Parse, RecordOutcome};
use polylogue_model::{
    Attachment, AttachmentDirection, BlobHash, Block, Document, DocumentId, DocumentPurpose,
    DocumentRow, Json, JsonExt, NativeId, Origin,
};
use sha2::{Digest, Sha256};
use std::path::Path;

pub(crate) const ORIGIN: &str = "chatgpt-space";
pub(crate) const PART: ParserPart = ParserPart::new("chatgpt-space", 1);
const SUFFIX: &str = ".chatgpt-space.json";

pub(crate) fn recognize(path: &Path, head: &Head<'_>) -> bool {
    is_capture(path)
        && head.top() == Some(Kind::Object)
        && head.holds(ShapeKey::Provider, Kind::String)
        && (head.shape.is_none()
            || head.holds(ShapeKey::Version, Kind::Other)
                && head.holds(ShapeKey::Responses, Kind::Array))
}

fn is_capture(path: &Path) -> bool {
    path.file_name()
        .and_then(|name| name.to_str())
        .is_some_and(|name| name.ends_with(SUFFIX))
}

pub(crate) fn open(path: &Path) -> Option<Parse> {
    is_capture(path).then(|| Parse::Export(Box::new(SpaceCapture)))
}

struct SpaceCapture;

fn activity_at(bytes: &[u8]) -> Option<i64> {
    let record = serde_json::from_slice::<Json>(bytes).ok()?;
    let at = source_time(record.get("structured_content")?.get("metadata")?)?;
    crate::time::parts(Some(at)).0.map(|at| at.unix_ms())
}

impl ExportParser for SpaceCapture {
    fn scan(
        &mut self,
        _: &str,
        reader: &mut dyn Input,
        sink: &mut dyn ItemSink,
    ) -> Result<ScanStats, ScanError> {
        let (header, stats) = export::scan_nested_unique(reader, &["responses"], |range, raw| {
            sink.push(
                range,
                crate::export::ItemOrder {
                    newest_at: activity_at(raw.get().as_bytes()),
                    ..Default::default()
                },
                raw.get().as_bytes(),
            )
        })?;
        if header.str("provider") != Some(ORIGIN)
            || header.get("version").and_then(Json::as_u64) != Some(1)
            || !header.get("responses").is_some_and(Json::is_array)
        {
            return Err(ScanError::Malformed(serde::de::Error::custom(
                "expected a version 1 ChatGPT Space capture",
            )));
        }
        Ok(stats)
    }

    fn item(
        &mut self,
        bytes: &[u8],
        sink: &mut Sink<'_>,
        _: &mut dyn ExportState,
    ) -> Result<(), String> {
        let record = serde_json::from_slice::<Json>(bytes).map_err(|error| error.to_string())?;
        let Some(tool) = record.str("tool").filter(|tool| !tool.is_empty()) else {
            return Err("capture record has no connector tool".into());
        };
        let args = record
            .get("arguments")
            .filter(|args| args.is_object())
            .ok_or("capture record has no tool arguments object")?;
        let response = record.get("structured_content").unwrap_or(&Json::Null);
        if response.is_null() && !record.get("content").is_some_and(Json::is_array) {
            return Err("capture record has no structured response or MCP content".into());
        }

        sink.records.fields(tool, &record, &RESPONSE);
        let page = PageRead::new(args, response);
        let document = if record.get("is_error").and_then(Json::as_bool) == Some(true) {
            evidence(tool, &record, &page, "provider_refusal", sink)?
        } else if tool == "read_page" {
            match page.full_blocks() {
                Ok(blocks) => page.document(blocks)?,
                Err(coverage) => evidence(tool, &record, &page, coverage, sink)?,
            }
        } else {
            let coverage = if response.get("error").is_some_and(|error| !error.is_null()) {
                "provider_refusal"
            } else {
                "tool_response"
            };
            evidence(tool, &record, &page, coverage, sink)?
        };
        sink.out.documents.push(DocumentRow {
            offset: 0,
            end: 0,
            document,
        });
        sink.records.record(tool, &RecordOutcome::Used);
        Ok(())
    }
}

static RESPONSE: Fields = Fields::new(
    "response",
    &[
        ("tool", Rule::Read(ExpectedType::String)),
        ("arguments", Rule::Read(ExpectedType::Object)),
        (
            "structured_content",
            Rule::Kept("complete connector evidence is in the original capture"),
        ),
        (
            "content",
            Rule::Kept("MCP content blocks as supplied by the capture"),
        ),
        ("is_error", Rule::Read(ExpectedType::Boolean)),
    ],
);

struct PageRead<'a> {
    args: &'a Json,
    metadata: &'a Json,
    content: &'a Json,
    response: &'a Json,
}

impl<'a> PageRead<'a> {
    fn new(args: &'a Json, response: &'a Json) -> Self {
        Self {
            args,
            metadata: response.get("metadata").unwrap_or(&Json::Null),
            content: response.get("content").unwrap_or(&Json::Null),
            response,
        }
    }

    fn requested_page(&self) -> Option<&str> {
        self.args.str("page_id").filter(|id| !id.is_empty())
    }

    fn native_page(&self) -> Option<&str> {
        self.metadata
            .str("page_id")
            .or_else(|| self.response.str("page_id"))
            .filter(|id| !id.is_empty())
    }

    fn stream(&self) -> &str {
        self.args.str("stream_kind").unwrap_or("content")
    }

    fn full_blocks(&self) -> Result<&[Json], &'static str> {
        if self
            .response
            .get("error")
            .is_some_and(|error| !error.is_null())
        {
            return Err("provider_refusal");
        }
        if self.args.get("include_content").and_then(Json::as_bool) == Some(false) {
            return Err("metadata_only");
        }
        if self
            .metadata
            .get("deleted_at")
            .is_some_and(|at| !at.is_null())
        {
            return Err("deletion_observed");
        }
        if self
            .metadata
            .str("document_type")
            .is_some_and(|kind| kind != "page")
        {
            return Err("native_document_metadata");
        }
        if ["search", "block_ids"]
            .iter()
            .any(|key| self.args.get(*key).is_some_and(|value| !value.is_null()))
            || self.args.str("view") == Some("excerpts")
            || ["selection", "excerpt_selection", "block_excerpts"]
                .iter()
                .any(|key| {
                    self.response
                        .get(*key)
                        .is_some_and(|value| !value.is_null())
                })
        {
            return Err("selected_content");
        }
        if self.content.is_null() {
            return Err("metadata_only");
        }
        if !matches!(self.stream(), "content" | "scratch")
            || self
                .metadata
                .str("stream_kind")
                .is_some_and(|stream| stream != self.stream())
            || self.requested_page().is_none()
            || self.content.str("page_id") != self.requested_page()
            || self.native_page() != self.requested_page()
        {
            return Err("identity_mismatch");
        }
        self.check_projection()?;
        if !matches!(
            self.content.get("schema_version").and_then(Json::as_u64),
            Some(1 | 2)
        ) || self.content.str("title").is_none()
            || self.content.str("title_hash").is_none_or(str::is_empty)
        {
            return Err("unrecognized_page_content");
        }
        let blocks = self
            .content
            .get("blocks")
            .and_then(Json::as_array)
            .ok_or("unrecognized_page_content")?;
        let mut ids = std::collections::BTreeSet::new();
        for block in blocks {
            if block
                .str("id")
                .is_none_or(|id| id.is_empty() || !ids.insert(id))
                || block.str("hash").is_none_or(str::is_empty)
                || block.str("kind").is_none_or(str::is_empty)
                || block.str("markdown").is_none()
            {
                return Err("unrecognized_page_block");
            }
        }
        Ok(blocks)
    }

    fn check_projection(&self) -> Result<(), &'static str> {
        // Front projection counters do not identify the Back of page stream.
        if self.stream() == "content"
            && let Some(projected) = self
                .metadata
                .get("projection_through_sequence")
                .and_then(Json::as_u64)
        {
            if self
                .metadata
                .get("current_sequence")
                .and_then(Json::as_u64)
                .is_some_and(|current| current != projected)
            {
                return Err("projection_not_current");
            }
            if self
                .content
                .get("through_sequence")
                .and_then(Json::as_u64)
                .is_some_and(|through| through != projected)
            {
                return Err("projection_sequence_conflict");
            }
        }
        Ok(())
    }

    fn document(&self, blocks: &[Json]) -> Result<Document, String> {
        let page = self.native_page().expect("validated Page ID");
        let mut document = document(format!("{}:{}", component(page), self.stream()))?;
        let sequence = self.content.get("through_sequence").and_then(Json::as_u64);
        document.source_sequence = sequence;
        if self.stream() == "content" {
            let current = self.metadata.get("current_sequence").and_then(Json::as_u64);
            let projected = self
                .metadata
                .get("projection_through_sequence")
                .and_then(Json::as_u64);
            document.source_revision = current.filter(|current| Some(*current) == projected);
        }
        set_time(&mut document, source_time(self.metadata));
        document.title = self.content.str("title").map(str::to_owned);
        document.metadata = serde_json::json!({
            "source_kind": "chatgpt_page",
            "coverage": "complete_canonical_blocks",
            "page_id": page,
            "stream_kind": self.stream(),
            "title_hash": self.content.get("title_hash"),
            "schema_version": self.content.get("schema_version"),
            "metadata": self.metadata,
            "blocks": blocks.iter().map(block_descriptor).collect::<Vec<_>>(),
            "references": self.response.get("references"),
            "references_truncated": self.response.get("references_truncated"),
        });
        document.blocks = blocks.iter().map(page_block).collect();
        Ok(document)
    }
}

fn evidence(
    tool: &str,
    record: &Json,
    page: &PageRead<'_>,
    coverage: &str,
    sink: &mut Sink<'_>,
) -> Result<Document, String> {
    let digest = canonical_json::canonical_hash("polylogue-chatgpt-space-response-v1", record)
        .map_err(|error| error.to_string())?;
    let scope = page
        .native_page()
        .or_else(|| page.requested_page())
        .map_or_else(|| "space".into(), component);
    let id = format!(
        "{}:evidence:{}:{}",
        scope,
        component(tool),
        BlobHash(*digest.as_bytes())
    );
    let mut document = document(id)?;
    document.title = page
        .metadata
        .str("title")
        .map(str::to_owned)
        .or_else(|| Some(tool.into()));
    set_time(&mut document, source_time(page.metadata));
    document.metadata = serde_json::json!({
        "source_kind": "chatgpt_space_evidence",
        "coverage": coverage,
        "tool": tool,
        "requested_page_id": page.requested_page(),
        "observed_page_id": page.native_page(),
        "stream_kind": page.stream(),
        "metadata": page.metadata,
    });
    let evidence = match tool {
        "list_spaces" | "list_pages" => &["items", "next_cursor", "next_page_source"][..],
        "read_page_changes" => &[
            "after_sequence",
            "through_sequence",
            "changed_blocks",
            "deleted_block_ids",
            "changes",
            "comments",
            "resync_required",
            "truncated",
            "reason",
        ],
        "list_page_comments" => &["threads", "truncated"],
        "list_page_automations" => &["automations"],
        "inspect_page_reference" | "read_page_reference" => &[
            "reference",
            "mime_type",
            "byte_size",
            "sha256",
            "text_representation",
            "text_byte_size",
            "kind",
        ],
        _ => &[],
    };
    for key in evidence {
        if let Some(value) = page.response.get(*key) {
            document.metadata[*key] = value.clone();
        }
    }
    if let Some(items) = page.response.get("items").and_then(Json::as_array)
        && matches!(tool, "list_spaces" | "list_pages")
    {
        for item in items {
            let (name, id) = if tool == "list_spaces" {
                (item.str("name"), item.str("id"))
            } else {
                (item.str("title"), item.str("page_id"))
            };
            if let (Some(name), Some(id)) = (name, id) {
                document.blocks.push(Block::Text {
                    text: format!("{name} ({id})"),
                });
            }
        }
    }
    if coverage == "selected_content"
        && let Some(blocks) = page.content.get("blocks").and_then(Json::as_array)
    {
        document.blocks.extend(blocks.iter().map(page_block));
    }
    if tool == "read_page_changes"
        && let Some(diff) = page.response.str("markdown_diff")
    {
        document.blocks.push(Block::Text { text: diff.into() });
    }
    if tool == "read_page_reference" && coverage != "provider_refusal" {
        let coverage = reference_evidence(record, page, &mut document.blocks, sink);
        document.metadata["payload_coverage"] = coverage.into();
    }
    Ok(document)
}

fn reference_evidence(
    record: &Json,
    page: &PageRead<'_>,
    blocks: &mut Vec<Block>,
    sink: &mut Sink<'_>,
) -> &'static str {
    let response = page.response;
    if !response.is_null()
        && (page.requested_page().is_none()
            || page.requested_page() != page.native_page()
            || page.args.str("reference").is_none()
            || page.args.str("reference") != response.str("reference"))
    {
        return "reference_identity_mismatch";
    }
    let source_coverage = if response.str("sha256").is_some() {
        "verified_source_bytes"
    } else {
        "declared_source_bytes"
    };
    if let Some(text) = response.str("text") {
        if response.str("text_representation") != Some("source") {
            blocks.push(Block::Text { text: text.into() });
            return "supplied_text";
        }
        if let Err(reason) = verify_source_bytes(response, text.as_bytes(), true) {
            return reason;
        }
        blocks.push(Block::Other {
            type_name: "chatgpt_reference_source".into(),
            data: serde_json::json!({"text": text}),
        });
        // The actual MIME type remains in the evidence. The captured HTML
        // is a stored file and an inert source block.
        let attachment = source_attachment(response, text.as_bytes().to_vec(), None, sink);
        blocks.push(Block::File(attachment));
        return source_coverage;
    }
    if response.str("kind") == Some("image") {
        match image_source(record, response, sink) {
            Ok(Some(block)) => {
                blocks.push(block);
                return source_coverage;
            }
            Err(reason) => return reason,
            Ok(None) => {}
        }
    }
    let observed = reference_blocks(record, sink);
    if observed.is_empty() {
        "metadata_only"
    } else {
        blocks.extend(observed);
        "mcp_content"
    }
}

fn image_source(
    record: &Json,
    response: &Json,
    sink: &mut Sink<'_>,
) -> Result<Option<Block>, &'static str> {
    let mut images = record
        .get("content")
        .and_then(Json::as_array)
        .into_iter()
        .flatten()
        .filter(|item| item.str("type") == Some("image"));
    let Some(image) = images.next() else {
        return Ok(None);
    };
    if images.next().is_some() {
        return Err("ambiguous_source_image");
    }
    let mime = image.str("mimeType").ok_or("source_type_missing")?;
    if response
        .str("mime_type")
        .is_some_and(|claimed| claimed != mime)
    {
        return Err("source_type_mismatch");
    }
    let bytes =
        crate::inline_bytes::decode_bytes(image.str("data")).map_err(|_| "invalid_source_bytes")?;
    verify_source_bytes(response, &bytes, false)?;
    let inline = inline_image_type(mime).then_some(mime);
    let attachment = source_attachment(response, bytes, inline, sink);
    Ok(Some(if inline.is_some() {
        Block::Image(attachment)
    } else {
        Block::File(attachment)
    }))
}

fn inline_image_type(mime: &str) -> bool {
    matches!(
        mime,
        "image/png" | "image/jpeg" | "image/gif" | "image/webp" | "image/avif" | "image/bmp"
    )
}

fn verify_source_bytes(response: &Json, bytes: &[u8], text: bool) -> Result<(), &'static str> {
    let size = bytes.len() as u64;
    let wrong_size = |field| {
        response
            .get(field)
            .is_some_and(|value| !value.is_null() && value.as_u64() != Some(size))
    };
    if wrong_size("byte_size") || text && wrong_size("text_byte_size") {
        return Err("source_size_mismatch");
    }
    if let Some(digest) = response.get("sha256").filter(|value| !value.is_null())
        && digest.as_str().is_none_or(|expected| {
            !expected.eq_ignore_ascii_case(&hex::encode(Sha256::digest(bytes)))
        })
    {
        return Err("source_digest_mismatch");
    }
    Ok(())
}

fn source_attachment(
    response: &Json,
    bytes: Vec<u8>,
    inline_mime: Option<&str>,
    sink: &mut Sink<'_>,
) -> Attachment {
    let reference = response.str("reference").map(str::to_owned);
    let mut attachment = Attachment {
        name: reference.clone(),
        media_type: Some(inline_mime.unwrap_or("application/octet-stream").into()),
        size: None,
        blob: None,
        failure: None,
        url: None,
        source_id: reference,
        direction: AttachmentDirection::Unknown,
    };
    crate::inline_bytes::attach(&mut attachment, Ok(bytes), &mut sink.out.blobs);
    attachment
}

fn reference_blocks(record: &Json, sink: &mut Sink<'_>) -> Vec<Block> {
    record
        .get("content")
        .and_then(Json::as_array)
        .into_iter()
        .flatten()
        .filter_map(|item| {
            let (body, field, resource) = match item.str("type")? {
                "image" => (item, "data", false),
                "resource" => (item.get("resource")?, "blob", true),
                // Extracted text is evidence from this response, not the original file.
                "text" => {
                    return Some(Block::Text {
                        text: item.str("text")?.into(),
                    });
                }
                _ => return None,
            };
            let data = body.str(field)?;
            let inline_image = !resource && body.str("mimeType").is_some_and(inline_image_type);
            let mut attachment = Attachment {
                name: None,
                media_type: Some(if inline_image {
                    body.str("mimeType").expect("validated image type").into()
                } else {
                    "application/octet-stream".into()
                }),
                size: None,
                blob: None,
                failure: None,
                url: resource
                    .then(|| body.str("uri"))
                    .flatten()
                    .map(str::to_owned),
                source_id: None,
                direction: AttachmentDirection::Unknown,
            };
            crate::inline_bytes::attach(
                &mut attachment,
                crate::inline_bytes::decode_bytes(Some(data)),
                &mut sink.out.blobs,
            );
            Some(if inline_image {
                Block::Image(attachment)
            } else {
                Block::File(attachment)
            })
        })
        .collect()
}

fn page_block(block: &Json) -> Block {
    match (block.str("kind"), block.str("markdown")) {
        (Some("markdown"), Some(text)) => Block::Text { text: text.into() },
        (kind, _) => Block::Other {
            type_name: kind.unwrap_or("unknown_page_block").into(),
            data: block.clone(),
        },
    }
}

fn block_descriptor(block: &Json) -> Json {
    let mut descriptor = block.clone();
    descriptor
        .as_object_mut()
        .expect("validated block object")
        .remove("markdown");
    descriptor
}

fn component(value: &str) -> String {
    value.replace('%', "%25").replace(':', "%3A")
}

fn document(native: String) -> Result<Document, String> {
    let id = DocumentId::new(
        Origin::new(ORIGIN).expect("static origin"),
        NativeId::new(&native).map_err(|error| error.to_string())?,
    );
    Ok(Document::new(id, DocumentPurpose::Context))
}

fn source_time(metadata: &Json) -> Option<SourceTime> {
    metadata.get("updated_at").and_then(crate::time::rfc3339)
}

fn set_time(document: &mut Document, time: Option<SourceTime>) {
    let (at, accuracy) = crate::time::parts(time);
    document
        .set_time(at, accuracy)
        .expect("decoded source time");
}

#[cfg(test)]
mod tests;
