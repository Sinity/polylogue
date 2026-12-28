//! What a program leaves on this machine that launches and follows coding
//! sessions at a provider: the lines of its own store, and the provider's
//! records it retrieved, written and replaced as it writes them.

use polylogue_model::Json;
use sha2::Digest as _;
use std::path::{Path, PathBuf};

/// Writes `bytes` at `path` as a whole: under a name nobody reads, then
/// renamed.
pub fn replace(path: &Path, bytes: &[u8]) {
    let directory = path.parent().unwrap();
    std::fs::create_dir_all(directory).unwrap();
    let name = path.file_name().unwrap().to_str().unwrap();
    let written = directory.join(format!(".{name}.tmp"));
    std::fs::write(&written, bytes).unwrap();
    std::fs::rename(written, path).unwrap();
}

/// Leaves a retrieved record at `place`, `PROVIDER/SESSION_ID/NAME` below
/// the delivery directory, and gives its path. Nothing reads it before
/// [`describe`] has said what it is.
pub fn retrieve(directory: &Path, place: &str, bytes: &[u8]) -> PathBuf {
    let path = directory.join(place);
    replace(&path, bytes);
    path
}

/// The digest a description names a record's bytes by.
pub fn digest(bytes: &[u8]) -> String {
    format!("sha256:{}", hex::encode(sha2::Sha256::digest(bytes)))
}

/// The description of the record `bytes` at `place`, with the keys of
/// `more` beside those every description has.
pub fn description(place: &str, retrieved_at: &str, bytes: &[u8], more: &Json) -> Json {
    let mut parts = place.split('/');
    let mut description = serde_json::json!({
        "schema": "hosted-snapshot/1",
        "provider": parts.next().unwrap(),
        "session_id": parts.next().unwrap(),
        "retrieved_at": retrieved_at,
        "digest": digest(bytes),
    });
    for (key, value) in more.as_object().into_iter().flatten() {
        description[key] = value.clone();
    }
    description
}

/// Writes the description beside the record at `path`.
pub fn describe(path: &Path, description: &Json) {
    let name = path.file_name().unwrap().to_str().unwrap();
    let beside = path.with_file_name(format!("{name}.json"));
    replace(&beside, description.to_string().as_bytes());
}

/// Delivers a record whole: the file, then its description.
pub fn deliver(directory: &Path, place: &str, retrieved_at: &str, bytes: &[u8], more: &Json) {
    let path = retrieve(directory, place, bytes);
    describe(&path, &description(place, retrieved_at, bytes, more));
}
