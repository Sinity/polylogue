use super::*;
use serde_json::json;

fn page(sequence: Option<u64>, text: &str) -> Json {
    let mut record = json!({
        "tool": "read_page",
        "arguments": {"page_id":"page_neutral","view":"editing"},
        "structured_content": {
            "metadata":{
                "page_id":"page_neutral","stream_kind":"content","drive_scope":"space",
                "parent":{"page_id":"page_parent"},"position":"opaque",
                "updated_at":"2026-01-02T11:00:00Z","current_sequence":18,
                "projection_through_sequence":18
            },
            "content":{
                "schema_version":1,"page_id":"page_neutral","title":"A notebook",
                "title_hash":"title-check",
                "blocks":[
                    {"id":"b1","hash":"h1","kind":"markdown","markdown":text},
                    {"id":"b2","hash":"h2","kind":"agent_instructions","markdown":"Source guidance"}
                ]
            }
        }
    });
    if let Some(sequence) = sequence {
        record["structured_content"]["content"]["through_sequence"] = sequence.into();
    }
    record
}

fn capture(responses: &[Json]) -> (Vec<u8>, crate::ParseStep) {
    let bytes = serde_json::to_vec(&json!({
        "provider": "chatgpt-space",
        "version": 1,
        "responses": responses
    }))
    .unwrap();
    let step = export::fixture::parse(
        &mut open(Path::new("observed.chatgpt-space.json")).unwrap(),
        &bytes,
    )
    .unwrap();
    (bytes, step)
}

#[test]
fn a_page_and_its_scratch_are_distinct_and_keep_exact_response_ranges() {
    let front = page(None, "An ordinary [link](https://example.test/)");
    let mut scratch = page(Some(19), "A scratch note");
    scratch["arguments"]["stream_kind"] = "scratch".into();
    scratch["structured_content"]["metadata"]["stream_kind"] = "scratch".into();
    let records = [front, scratch];
    let (bytes, step) = capture(&records);
    assert!(step.output.sessions.is_empty() && step.output.messages.is_empty());
    assert_eq!(step.output.documents.len(), 2);
    for (index, row) in step.output.documents.iter().enumerate() {
        let original: Json =
            serde_json::from_slice(&bytes[row.offset as usize..row.end as usize]).unwrap();
        assert_eq!(original, records[index]);
        let doc = &row.document;
        assert_eq!(
            doc.id.native().as_str(),
            ["page_neutral:content", "page_neutral:scratch"][index]
        );
        assert_eq!(doc.source_sequence, [None, Some(19)][index]);
        assert_eq!(doc.source_revision, [Some(18), None][index]);
        assert_eq!(doc.metadata["blocks"][0]["id"], "b1");
        assert_eq!(doc.metadata["blocks"][0]["hash"], "h1");
        assert!(doc.metadata["blocks"][0].get("markdown").is_none());
        assert!(
            matches!(&doc.blocks[1], Block::Other { type_name, .. } if type_name == "agent_instructions")
        );
        assert_eq!(doc.metadata["metadata"]["parent"]["page_id"], "page_parent");
    }
}

#[test]
fn partial_native_deleted_and_stale_results_cannot_replace_a_complete_page() {
    let front = page(Some(18), "Canonical");
    let mut selected = page(None, "Selected only");
    selected["structured_content"]["selection"] =
        json!({"selection_complete":true,"whole_page_complete":false});
    let mut native = page(None, "");
    native["structured_content"]["metadata"]["document_type"] = "granola_workbook".into();
    native["structured_content"]["content"] = Json::Null;
    let mut stale = page(None, "Stale projection");
    stale["structured_content"]["metadata"]["projection_through_sequence"] = 15.into();
    let mut deleted = page(None, "Previous");
    deleted["structured_content"]["metadata"]["deleted_at"] = "2026-01-03T00:00:00Z".into();
    let mut metadata_only = page(None, "Previous");
    metadata_only["arguments"]["include_content"] = false.into();
    let mut error = page(None, "Do not promote this body");
    error["is_error"] = true.into();
    let conflict = page(Some(17), "Conflicting sequence");
    let (bytes, step) = capture(&[
        front,
        selected,
        native,
        stale,
        deleted,
        metadata_only,
        error,
        conflict,
    ]);
    let rows = &step.output.documents;
    assert_eq!(
        rows[0].document.id.native().as_str(),
        "page_neutral:content"
    );
    for (row, coverage) in rows[1..].iter().zip([
        "selected_content",
        "native_document_metadata",
        "projection_not_current",
        "deletion_observed",
        "metadata_only",
        "provider_refusal",
        "projection_sequence_conflict",
    ]) {
        assert_ne!(row.document.id, rows[0].document.id);
        assert_eq!(row.document.metadata["coverage"], coverage);
        assert!(
            serde_json::from_slice::<Json>(&bytes[row.offset as usize..row.end as usize]).is_ok()
        );
    }
}

#[test]
fn references_keep_verified_source_bytes_but_extracted_text_is_only_an_observation() {
    let html = "<script>window.example = true;</script>λ";
    let mut reference = json!({
        "tool": "read_page_reference",
        "arguments": {"page_id":"page_neutral","reference":"visualize:neutral"},
        "structured_content": {
            "page_id":"page_neutral","reference":"visualize:neutral","mime_type":"text/html",
            "kind":"text","text":html,"text_representation":"source",
            "byte_size":html.len(),"text_byte_size":html.len(),"sha256":hex::encode(Sha256::digest(html))
        }
    });
    let exact = reference.clone();
    reference["structured_content"]["text_representation"] = "extracted".into();
    let extracted = reference.clone();
    reference["structured_content"]["text_representation"] = "source".into();
    reference["structured_content"]["sha256"] = "wrong".into();
    let mut wrong_target = exact.clone();
    wrong_target["arguments"]["reference"] = "visualize:other".into();
    let (_, step) = capture(&[exact, extracted, reference, wrong_target]);
    assert_eq!(step.output.blobs.len(), 1);
    assert_eq!(step.output.blobs[0].bytes, html.as_bytes());
    let rows = &step.output.documents;
    assert_eq!(rows[0].document.metadata["mime_type"], "text/html");
    assert_eq!(
        rows[0].document.metadata["payload_coverage"],
        "verified_source_bytes"
    );
    assert!(
        matches!(&rows[0].document.blocks[..], [Block::Other { data, .. }, Block::File(attachment)]
        if data["text"] == html
            && attachment.blob == Some(BlobHash::of(html.as_bytes()))
            && attachment.media_type.as_deref() == Some("application/octet-stream"))
    );
    assert_eq!(
        rows[1].document.metadata["payload_coverage"],
        "supplied_text"
    );
    assert!(matches!(&rows[1].document.blocks[..], [Block::Text { .. }]));
    assert_eq!(
        rows[2].document.metadata["payload_coverage"],
        "source_digest_mismatch"
    );
    assert!(rows[2].document.blocks.is_empty());
    assert_eq!(
        rows[3].document.metadata["payload_coverage"],
        "reference_identity_mismatch"
    );
    assert!(rows[3].document.blocks.is_empty());
}

#[test]
fn image_reference_requires_matching_mcp_bytes_and_native_integrity_evidence() {
    let data = concat!(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAA",
        "AAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
    );
    let bytes = crate::inline_bytes::decode_bytes(Some(data)).unwrap();
    let matching = json!({
        "tool": "read_page_reference",
        "arguments": {"page_id":"page_neutral","reference":"file:pixel"},
        "structured_content": {
            "page_id":"page_neutral","reference":"file:pixel","mime_type":"image/png",
            "kind":"image","text":null,"byte_size":bytes.len(),
            "sha256":hex::encode(Sha256::digest(&bytes))
        },
        "content": [{"type":"image","mimeType":"image/png","data":data}]
    });
    let mut wrong_size = matching.clone();
    wrong_size["structured_content"]["byte_size"] = (bytes.len() + 1).into();
    let mut wrong_digest = matching.clone();
    wrong_digest["structured_content"]["sha256"] = "not-a-digest".into();
    let (_, step) = capture(&[matching, wrong_size, wrong_digest]);
    assert_eq!(step.output.blobs.len(), 1);
    assert_eq!(step.output.blobs[0].bytes, bytes);
    let rows = &step.output.documents;
    assert_eq!(
        rows[0].document.metadata["payload_coverage"],
        "verified_source_bytes"
    );
    assert!(
        matches!(&rows[0].document.blocks[..], [Block::Image(attachment)]
        if attachment.blob == Some(BlobHash::of(&bytes)))
    );
    assert_eq!(
        rows[1].document.metadata["payload_coverage"],
        "source_size_mismatch"
    );
    assert_eq!(
        rows[2].document.metadata["payload_coverage"],
        "source_digest_mismatch"
    );
    assert!(rows[1..].iter().all(|row| row.document.blocks.is_empty()));
}
