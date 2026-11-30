//! Archived evidence that identifies Drive files inside one AI Studio Takeout.
use crate::export::ScanError;
use crate::origin::{AssetMetadata, AssetTarget, ExportAssets};
use polylogue_model::BlobHash;
use serde::Deserialize;
use std::io::{BufRead, BufReader, Read};
use std::path::Path;

pub const ORIGIN: &str = "ai-studio-drive-assets";
pub const FILE: &str = "ai-studio-drive-assets.jsonl";

pub const RULES: ExportAssets = ExportAssets {
    member_id: |_| None,
    keep_container: |path| path.starts_with("Takeout/Drive/Google AI Studio/"),
    sidecar_origin: Some(ORIGIN),
    sidecar_kind,
    metadata,
};

fn sidecar_kind(member: &str) -> Option<&str> {
    member.rsplit('/').next().filter(|name| *name == FILE)
}

pub fn recognize(path: &Path, head: &crate::document::Head<'_>) -> bool {
    path.file_name().and_then(|name| name.to_str()) == Some(FILE)
        && crate::document::first_key(head.bytes) == Some("ai_studio_drive_assets")
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Header {
    ai_studio_drive_assets: Container,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Container {
    container: BlobHash,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Asset {
    id: String,
    blob: BlobHash,
    size: u64,
}

fn metadata(
    _member: &str,
    reader: &mut dyn Read,
    emit: &mut dyn FnMut(AssetMetadata) -> Result<(), String>,
) -> Result<(), ScanError> {
    let mut lines = BufReader::new(reader).lines();
    let header = lines
        .next()
        .transpose()
        .map_err(|error| ScanError::Callback(error.to_string()))?
        .ok_or_else(|| ScanError::Callback("AI Studio asset evidence has no container".into()))?;
    let Header {
        ai_studio_drive_assets: Container { container },
    } = serde_json::from_str(&header).map_err(ScanError::Malformed)?;
    for line in lines {
        let line = line.map_err(|error| ScanError::Callback(error.to_string()))?;
        let Asset { id, blob, size } = serde_json::from_str(&line).map_err(ScanError::Malformed)?;
        if id.is_empty()
            || !id
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
        {
            return Err(ScanError::Callback("invalid Drive asset ID".into()));
        }
        emit(AssetMetadata {
            source_id: id,
            name: None,
            media_type: None,
            size: Some(size),
            target: Some(AssetTarget { container, blob }),
        })
        .map_err(ScanError::Callback)?;
    }
    Ok(())
}
