//! Captured Drive attachment bodies. The collector's path records what
//! Drive file and prompt revision the body was observed with.
use polylogue_model::{BlobHash, JsonExt};
use serde_json::Value as Json;
use std::path::{Path, PathBuf};

pub const ORIGIN: &str = "ai-studio-drive-attachment";
pub(crate) const LOCATIONS: &[&str] = &["polylogue/drive/ai-studio/attachments/**/*.body"];
pub const DIRECTORY: &str = "attachments";

#[derive(Debug)]
pub struct PromptBody {
    pub id: String,
    pub revision: String,
    pub hash: BlobHash,
    pub size: u64,
}

#[derive(Debug)]
pub struct AssetBody {
    pub prompt: PromptBody,
    pub id: String,
    pub version: String,
    pub mime: String,
    pub hash: BlobHash,
    pub size: u64,
}

fn decoded(value: &str) -> Option<String> {
    decode(value).filter(|s| !s.is_empty() && s.len() <= 127)
}

pub fn named(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 127
        && value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

fn body_key(hash: BlobHash, size: u64) -> String {
    format!("{hash}-{size}")
}

fn body_key_fields(value: &str) -> Option<(BlobHash, u64)> {
    let (hash, size) = value.split_once('-')?;
    let hash = BlobHash::parse(hash).ok()?;
    let size = size.parse().ok()?;
    (body_key(hash, size) == value).then_some((hash, size))
}

/// The stable original spool path, independent of the provider revision.
pub fn prompt_id(path: &Path) -> Option<&str> {
    let id = path.file_name()?.to_str()?.strip_suffix(".json")?;
    (path.parent()?.ends_with("polylogue/drive/ai-studio") && named(id) && id != "files")
        .then_some(id)
}

/// Prefix of the immutable observations eligible for this exact prompt and ID.
pub fn asset_prefix(prompt: &Path, hash: BlobHash, size: u64, id: &str) -> Option<PathBuf> {
    let prompt_id = prompt_id(prompt)?;
    named(id).then(|| {
        prompt
            .parent()
            .expect("checked parent")
            .join(DIRECTORY)
            .join(prompt_id)
            .join(body_key(hash, size))
            .join(id)
    })
}

impl AssetBody {
    pub fn from_path(path: &Path) -> Option<Self> {
        let path = path.to_str()?;
        let (spool, rest) = path.rsplit_once("/attachments/")?;
        if !Path::new(spool).ends_with("polylogue/drive/ai-studio") {
            return None;
        }
        let [prompt, body, id, revision, version, mime, asset] =
            <[&str; 7]>::try_from(rest.split('/').collect::<Vec<_>>()).ok()?;
        if !named(prompt) || !named(id) {
            return None;
        }
        let (prompt_hash, prompt_size) = body_key_fields(body)?;
        let (hash, size) = body_key_fields(asset.strip_suffix(".body")?)?;
        Some(Self {
            prompt: PromptBody {
                id: prompt.to_owned(),
                revision: decoded(revision)?,
                hash: prompt_hash,
                size: prompt_size,
            },
            id: id.to_owned(),
            version: decoded(version)?,
            mime: decoded(mime)?,
            hash,
            size,
        })
    }

    pub fn path(&self, spool: &Path) -> PathBuf {
        spool
            .join(DIRECTORY)
            .join(&self.prompt.id)
            .join(body_key(self.prompt.hash, self.prompt.size))
            .join(&self.id)
            .join(hex::encode(self.prompt.revision.as_bytes()))
            .join(hex::encode(self.version.as_bytes()))
            .join(hex::encode(self.mime.as_bytes()))
            .join(format!("{}.body", body_key(self.hash, self.size)))
    }
}

/// How a prompt's attachments find their bodies: captured beside the Drive
/// revision, or in the Takeout container that held the prompt.
pub const RULE: crate::origin::PromptAttachments = crate::origin::PromptAttachments {
    body_origin: ORIGIN,
    prompt_id,
    body_prefix: asset_prefix,
    body: |path| {
        AssetBody::from_path(path).map(|body| crate::origin::AttachmentBody {
            hash: body.hash,
            size: body.size,
            mime: body.mime,
        })
    },
    container_members: "Takeout/Drive/Google AI Studio/*",
};

pub fn recognize(path: &Path, _: &crate::document::Head<'_>) -> bool {
    AssetBody::from_path(path).is_some()
}

pub fn side_file(path: &Path) -> Option<crate::locations::SideFile> {
    let body = AssetBody::from_path(path)?;
    Some(crate::locations::SideFile {
        tool: super::ORIGIN,
        kind: crate::locations::SideKind::DriveAttachment,
        session: crate::document::session_id(super::ORIGIN, &body.prompt.id),
    })
}

pub fn refs(prompt: &Json) -> impl Iterator<Item = &str> {
    prompt
        .get("chunkedPrompt")
        .and_then(|p| p.array("chunks"))
        .into_iter()
        .flatten()
        .flat_map(|chunk| {
            ["driveImage", "driveDocument", "driveAudio", "driveVideo"]
                .into_iter()
                .filter_map(move |field| crate::ai_studio::drive_asset_id(chunk.get(field)?))
        })
        .filter(|id| named(id))
}

/// A path component the collector wrote as the hexadecimal of its UTF-8
/// bytes, read back.
pub fn decode(value: &str) -> Option<String> {
    if !value.len().is_multiple_of(2) {
        return None;
    }
    let bytes = value
        .as_bytes()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| {
            // `from_str_radix` also accepts a leading `+`.
            if !pair.iter().all(u8::is_ascii_hexdigit) {
                return None;
            }
            u8::from_str_radix(std::str::from_utf8(pair).ok()?, 16).ok()
        })
        .collect::<Option<Vec<_>>>()?;
    String::from_utf8(bytes).ok()
}
