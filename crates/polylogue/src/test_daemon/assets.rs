//! A synthetic ChatGPT export with one stored file attachment, for attachment tests.
use super::*;

pub const PAYLOAD: &[u8] = b"--secret=synthetic-secret-file-bytes\n-----BEGIN PRIVATE KEY-----\nsynthetic body\n-----END PRIVATE KEY-----\n\0\xff";

pub fn seed(daemon: &TestDaemon) -> &'static str {
    seed_bytes(daemon, PAYLOAD)
}

pub fn seed_bytes(daemon: &TestDaemon, bytes: &[u8]) -> &'static str {
    let source = daemon.home.join("asset-export");
    std::fs::create_dir_all(&source).unwrap();
    let conversation = serde_json::json!([{"id":"transport-session","title":"Synthetic transport attachment","mapping":{"n":{"id":"n","parent":null,"children":[],"message":{"id":"transport-message","author":{"role":"user"},"content":{"content_type":"multimodal_text","parts":[{"content_type":"image_asset_pointer","asset_pointer":"file-service://file-Transport"}]},"metadata":{}}}},"current_node":"n"}]);
    std::fs::write(
        source.join("conversations.json"),
        serde_json::to_vec(&conversation).unwrap(),
    )
    .unwrap();
    std::fs::write(source.join("file-Transport.dat"), bytes).unwrap();
    let names = serde_json::json!({"file-Transport.dat":"-----BEGIN PRIVATE KEY-----synthetic-private-label-----END PRIVATE KEY-----"});
    std::fs::write(
        source.join("conversation_asset_file_names.json"),
        serde_json::to_vec(&names).unwrap(),
    )
    .unwrap();
    let imported =
        crate::test_daemon::Call::new("import", serde_json::json!({"paths": [source.clone()]}))
            .id("synthetic-attachment-import")
            .answer(&daemon.daemon);
    let data =
        crate::protocol::into_value(imported).unwrap_or_else(|failure| panic!("{failure:?}"));
    assert_eq!(data["pass"]["errors"], serde_json::json!([]));
    std::fs::remove_dir_all(source).unwrap();
    "chatgpt:transport-message"
}
