//! The archive path key names capture state, the runtime directory and the reader cookie.

use std::path::Path;

/// Pending capture state uses the full key, even before the home exists.
pub fn archive_key(root: &Path) -> blake3::Hash {
    let resolved = polylogue_store::paths::HomePaths::resolved_root(root);
    blake3::hash(resolved.as_os_str().as_encoded_bytes())
}

/// Keep the runtime directory name short enough for the Unix socket.
pub fn archive_path_hash(root: &Path) -> String {
    archive_key(root).to_hex()[..12].to_owned()
}

#[cfg(test)]
mod tests;
