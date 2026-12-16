//! The socket protocol's identity: a hash of every operation's argument,
//! reply and event schemas, the request envelope, the accepted request
//! options and the native event frames, with descriptions left out. Two
//! builds speak the same protocol exactly when these agree; it is computed
//! from the declarations, so no one keeps it by hand.
use command_surface::schema_shape as shape;
use serde_json::{Value, json};

static CACHE: std::sync::OnceLock<std::path::PathBuf> = std::sync::OnceLock::new();

/// Keeps computed identities in `directory` (the runtime directory), one
/// file per executable. Computing one takes tens of milliseconds, more than
/// a status-bar call's whole budget; the file makes it once per binary.
pub fn cache_in(directory: std::path::PathBuf) {
    CACHE.get_or_init(|| directory);
}

/// This build's identity, computed once per process, or read from the
/// cache this executable wrote.
pub(super) fn computed() -> &'static str {
    static IDENTITY: std::sync::LazyLock<String> = std::sync::LazyLock::new(|| {
        load(
            CACHE
                .get()
                .and_then(|directory| cache_file(directory))
                .as_deref(),
        )
    });
    &IDENTITY
}

/// The identity from `cached` when it holds one, else computed and written
/// there. A cache that cannot be written only costs the next process the
/// computation again.
fn load(cached: Option<&std::path::Path>) -> String {
    if let Some(file) = cached
        && let Ok(text) = std::fs::read_to_string(file)
        && text.len() == 16
        && text.bytes().all(|byte| byte.is_ascii_hexdigit())
    {
        return text;
    }
    let identity = fingerprint();
    if let Some(file) = cached {
        let staged = file.with_extension(format!("{}.new", std::process::id()));
        let written = file
            .parent()
            .map_or(Ok(()), crate::config::create_private_dir)
            .and_then(|()| std::fs::write(&staged, &identity))
            .and_then(|()| std::fs::rename(&staged, file));
        if written.is_err() {
            // A failed cache write cannot affect the identity computed above.
            std::fs::remove_file(&staged).ok();
        }
    }
    identity
}

/// The cache file of the running executable: named by its path, inode,
/// length, modification time and recorded revision, so a binary replaced
/// in place gets a file of its own.
fn cache_file(directory: &std::path::Path) -> Option<std::path::PathBuf> {
    use std::os::unix::fs::MetadataExt as _;
    let executable = std::env::current_exe().ok()?;
    let metadata = std::fs::metadata(&executable).ok()?;
    let mut key = blake3::Hasher::new();
    key.update(executable.as_os_str().as_encoded_bytes());
    for number in [metadata.dev(), metadata.ino(), metadata.len()] {
        key.update(&number.to_le_bytes());
    }
    key.update(&metadata.mtime().to_le_bytes());
    key.update(&metadata.mtime_nsec().to_le_bytes());
    key.update(super::revision().unwrap_or_default().as_bytes());
    key.update(env!("CARGO_PKG_VERSION").as_bytes());
    Some(directory.join(format!(
        "polylogue/protocol-{}",
        &key.finalize().to_hex()[..32]
    )))
}

/// The identity of the operations the daemon serves, the request envelope
/// and the native frames ([`command_surface::OperationDeclarations::protocol_identity`]).
pub(super) fn fingerprint() -> String {
    fingerprint_of(
        crate::commands::declarations().descriptions(),
        schemars::schema_for!(super::OutgoingRequest<'static>).to_value(),
        native_events(),
    )
}

/// The identity of the rows of `descriptions` the daemon serves, with
/// `request` as the envelope and `events` as the native frames.
pub(super) fn fingerprint_of(
    descriptions: &[command_surface::OperationDescription],
    request: Value,
    events: Value,
) -> String {
    crate::commands::declarations().protocol_identity(
        "polylogue-socket",
        descriptions.iter().filter(|description| {
            crate::commands::command(&description.spec.name)
                .and_then(crate::commands::Command::operation)
                .is_some()
        }),
        request,
        events,
    )
}

/// The final answer and native frames that are sent before it.
pub(super) fn native_events() -> Value {
    use crate::protocol::{feed, stream};
    use polylogue_model::read::{ReadBlobChunk, ReadFooter, ReadHeader, ReadRecord};
    use schemars::schema_for;

    json!({
        "display": shape(schema_for!(super::Display).to_value()),
        "final": {
            "event": stream::ANSWER_EVENT,
            "payload": shape(schema_for!(command_surface::Answer<Value>).to_value()),
        },
        "rows": {
            "read": {
                "begin": shape(schema_for!(ReadHeader).to_value()),
                "record": shape(schema_for!(ReadRecord).to_value()),
                "blob": shape(schema_for!(ReadBlobChunk).to_value()),
                "complete": shape(schema_for!(ReadFooter).to_value()),
            },
            "follow": { "record": shape(schema_for!(crate::protocol::follow::Line).to_value()) },
            "steps": shape(schema_for!(command_surface::Answer<crate::protocol::line::LineAnswer>).to_value()),
        },
        "dev feed": {
            "begin": feed::BEGIN_EVENT,
            "change": feed::CHANGE_EVENT,
            "complete": feed::COMPLETE_EVENT,
            "payload": shape(schema_for!(feed::Line).to_value()),
        },
    })
}

#[cfg(test)]
mod tests;
