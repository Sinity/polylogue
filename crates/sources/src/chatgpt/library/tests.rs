use super::*;
use polylogue_model::Block;

/// Entries keep their own identity when they name the same file, and one
/// naming a file the export lacks is listed with where it came from.
#[test]
fn every_entry_is_a_document_with_its_origin() {
    let bytes = serde_json::to_vec(&serde_json::json!([
        {"id": "l1", "file_id": "file_a", "file_name": "notes.txt", "mime_type": "text/plain",
         "file_size_bytes": 5, "origination_thread_id": "c1", "origination_message_id": "m1",
         "created_at": "2026-03-01T10:00:00Z", "deleted_at": null},
        {"id": "l2", "file_id": "file_a", "file_name": "copy.txt"},
        {"id": "l3", "file_name": "nameless.txt"}
    ]))
    .unwrap();
    let step = crate::parse::run_document(&Library, &bytes).unwrap();
    let documents: Vec<_> = step
        .output
        .documents
        .iter()
        .map(|row| &row.document)
        .collect();
    assert_eq!(documents.len(), 2);
    let first = documents[0];
    assert_eq!(first.id.to_string(), "chatgpt:library:l1");
    assert_eq!(first.title.as_deref(), Some("notes.txt"));
    assert_eq!(first.metadata["session"], "chatgpt:c1");
    assert_eq!(first.metadata["message"], "chatgpt:m1");
    assert!(first.metadata["library_file"].get("deleted_at").is_none());
    assert!(first.source_time().is_some());
    let [Block::File(file)] = first.blocks.as_slice() else {
        panic!("one file block");
    };
    assert_eq!(file.source_id.as_deref(), Some("file_a"));
    assert_eq!(file.size, Some(5));
    assert_eq!(documents[1].id.to_string(), "chatgpt:library:l2");
}
