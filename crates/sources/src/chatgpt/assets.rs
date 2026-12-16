//! Export member identities and naming sidecars. The caller supplies stored
//! bytes; this module never looks up a pathname or fetches a pointer.
use crate::export::ScanError;
use polylogue_model::Json;
use polylogue_model::JsonExt;
use serde::Deserializer as _;
use serde::de::{Error as _, MapAccess, Visitor};
use std::io::Read;

pub use crate::origin::AssetMetadata;

/// ChatGPT export assets: files named by their file ID beside the
/// conversations, and the sidecars that name them.
pub const RULES: crate::origin::ExportAssets = crate::origin::ExportAssets {
    member_id,
    keep_container: |path| member_id(path).is_some(),
    sidecar_origin: None,
    sidecar_kind,
    metadata: |member, reader, emit| metadata(member, reader, emit),
};

/// IDs are anchored at a member basename or alternate separator. An arbitrary
/// embedded ID or an original filename does not identify a member.
pub fn member_id(member: &str) -> Option<&str> {
    if member
        .split('/')
        .any(|part| matches!(part, "" | "." | ".."))
        || member.contains('\\')
    {
        return None;
    }
    let basename = member.rsplit('/').next()?;
    std::iter::once(basename)
        .chain(basename.split('#').skip(1))
        .find_map(|part| {
            let rest = part
                .strip_prefix("file-")
                .or_else(|| part.strip_prefix("file_"))?;
            let len = rest.bytes().take_while(u8::is_ascii_alphanumeric).count();
            if len == 0 || !rest[len..].starts_with(['.', '-', '#']) && len != rest.len() {
                return None;
            }
            Some(&part[..5 + len])
        })
}

pub fn sidecar_kind(member: &str) -> Option<&str> {
    if member
        .split('/')
        .any(|part| matches!(part, "" | "." | ".."))
        || member.contains('\\')
    {
        return None;
    }
    match member.rsplit('/').next()? {
        kind @ ("conversation_asset_file_names.json" | "library_files.json") => Some(kind),
        _ => None,
    }
}

/// Emit one metadata entry at a time. Callers must stage these facts until the
/// complete sidecar, including trailing bytes, has passed validation.
pub fn metadata(
    member: &str,
    reader: impl Read,
    mut emit: impl FnMut(AssetMetadata) -> Result<(), String>,
) -> Result<(), ScanError> {
    let kind = sidecar_kind(member)
        .ok_or_else(|| ScanError::Callback("unsupported asset sidecar name".into()))?;
    if kind == "library_files.json" {
        return crate::export::scan(reader, |_, raw| {
            let value: Json = serde_json::from_str(raw.get()).map_err(|e| e.to_string())?;
            let source_id = value
                .str("file_id")
                .filter(|id| !id.is_empty())
                .ok_or("library entry has no string file_id")?;
            emit(AssetMetadata {
                source_id: source_id.to_owned(),
                name: optional_text(&value, "file_name")?,
                media_type: optional_text(&value, "mime_type")?,
                target: None,
                size: match value.get("file_size_bytes") {
                    None | Some(Json::Null) => None,
                    Some(value) => Some(
                        value
                            .as_u64()
                            .ok_or("library entry file_size_bytes must be an unsigned integer")?,
                    ),
                },
            })
        })
        .map(|_| ());
    }
    // The names sidecar is read like every other input: after a UTF-8
    // byte-order mark.
    let mut reader = reader;
    let mut head = Vec::new();
    (&mut reader)
        .take(crate::document::BYTE_ORDER_MARK.len() as u64)
        .read_to_end(&mut head)
        .map_err(|e| ScanError::Input(serde_json::Error::io(e)))?;
    let reader = std::io::Cursor::new(crate::document::after_byte_order_mark(&head).to_vec())
        .chain(std::io::BufReader::new(reader));
    let mut de = serde_json::Deserializer::from_reader(reader);
    de.deserialize_map(Names(&mut emit))
        .map_err(ScanError::Malformed)?;
    de.end().map_err(ScanError::Malformed)?;
    Ok(())
}

fn optional_text(value: &Json, field: &str) -> Result<Option<String>, String> {
    match value.get(field) {
        None | Some(Json::Null) => Ok(None),
        Some(Json::String(text)) => Ok(Some(text.clone())),
        Some(_) => Err(format!("library entry {field} must be a string or null")),
    }
}

struct Names<'a, F>(&'a mut F);
impl<'de, F: FnMut(AssetMetadata) -> Result<(), String>> Visitor<'de> for Names<'_, F> {
    type Value = ();
    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("an object mapping provider file IDs to filenames")
    }
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
        while let Some(key) = map.next_key::<String>()? {
            let name = map.next_value::<String>()?;
            let source_id = key.strip_suffix(".dat").unwrap_or(&key).to_owned();
            if source_id.is_empty() {
                return Err(A::Error::custom("asset name has an empty provider file ID"));
            }
            self.0(AssetMetadata {
                source_id,
                name: Some(name),
                media_type: None,
                size: None,
                target: None,
            })
            .map_err(A::Error::custom)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
