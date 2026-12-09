//! Captured Drive attachment bodies. The collector's path records what
//! Drive file and prompt revision the body was observed with.
use super::*;
use polylogue_model::BlobHash;

pub const ORIGIN: &str = "ai-studio-drive-attachment";
pub(crate) const LOCATIONS: &[&str] = &["polylogue/drive/ai-studio/attachments/**/*.body"];
const DIRECTORY: &str = "attachments";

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

fn named(value: &str) -> bool {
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
            .join(polylogue_model::hex(self.prompt.revision.as_bytes()))
            .join(polylogue_model::hex(self.version.as_bytes()))
            .join(polylogue_model::hex(self.mime.as_bytes()))
            .join(format!("{}.body", body_key(self.hash, self.size)))
    }
}

pub fn recognize(path: &Path, _: &crate::document::Head<'_>) -> bool {
    AssetBody::from_path(path).is_some()
}

pub fn side_file(path: &Path) -> Option<crate::locations::SideFile> {
    let body = AssetBody::from_path(path)?;
    Some(crate::locations::SideFile {
        tool: super::super::ORIGIN,
        kind: crate::locations::SideKind::DriveAttachment,
        session: crate::document::session_id(super::super::ORIGIN, &body.prompt.id),
    })
}

fn refs(prompt: &Json) -> impl Iterator<Item = &str> {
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

impl Drive {
    /// Publish exact current bodies only while the prompt's head is known.
    /// A failure leaves that head due without holding up the prompt cursor.
    pub(super) fn collect_assets(
        &self,
        api: &Api<'_>,
        state: &mut Cursor,
        listing: &Listing,
    ) -> Result<(), DriveError> {
        let pending = self.pending_revisions()?;
        let mut first_error = None;
        for (id, file) in listing {
            check_stop(api.stop)?;
            let Some(head) = file.str("headRevisionId") else {
                continue;
            };
            if !is_prompt(file)
                || is_removed(file)
                || state.attachments.get(id).is_some_and(|known| known == head)
                || !named(id)
                || head.is_empty()
                || head.len() > 127
            {
                continue;
            }
            let bytes = match pending.get(id) {
                Some(pending)
                    if pending
                        .revision
                        .as_ref()
                        .is_some_and(|r| r.revision == head) =>
                {
                    std::fs::read(&pending.body)?
                }
                None if state.revision(id) == Some(head) => {
                    // Older cursors did not record the prompt digest. Read
                    // the pinned revision and compare it to the watched file.
                    let path = format!("/files/{id}/revisions/{head}");
                    let bytes = api.bytes(&path, &[("alt", "media")])?;
                    if std::fs::read(self.prompt_path(id)?)? != bytes {
                        continue;
                    }
                    bytes
                }
                _ => continue,
            };
            let prompt = match serde_json::from_slice::<Json>(&bytes) {
                Ok(prompt) => prompt,
                Err(_) => continue, // The prompt parser reports its own data errors.
            };
            let ids: std::collections::BTreeSet<_> = refs(&prompt).collect();
            let prompt = PromptBody {
                id: id.clone(),
                revision: head.to_owned(),
                hash: BlobHash::of(&bytes),
                size: bytes.len() as u64,
            };
            let result = ids
                .into_iter()
                .try_for_each(|asset| self.collect_asset(api, &prompt, asset));
            match result {
                Ok(()) => {
                    state.attachments.insert(id.clone(), head.to_owned());
                }
                Err(DriveError::Stopped) => return Err(DriveError::Stopped),
                Err(error) => {
                    first_error.get_or_insert(error);
                }
            }
        }
        first_error.map_or(Ok(()), Err)
    }

    fn collect_asset(
        &self,
        api: &Api<'_>,
        prompt: &PromptBody,
        id: &str,
    ) -> Result<(), DriveError> {
        let root = asset_prefix(&self.prompt_path(&prompt.id)?, prompt.hash, prompt.size, id)
            .ok_or_else(|| api.unreadable("/files", "invalid Drive attachment reference"))?
            .join(polylogue_model::hex(prompt.revision.as_bytes()));
        let mut already_copied = false;
        visit_bodies(&root, &mut |_| {
            already_copied = true;
            Ok(())
        })?;
        if already_copied {
            return Ok(());
        }
        let path = format!("/files/{id}");
        let fields = "mimeType,version,size,capabilities(canDownload)";
        let Some(metadata) = api.asset_metadata(&path, fields)? else {
            return Ok(());
        };
        let mime = metadata
            .str("mimeType")
            .filter(|s| !s.is_empty() && s.len() <= 127)
            .ok_or_else(|| api.unreadable(&path, "attachment has no media type"))?;
        if mime.starts_with("application/vnd.google-apps.")
            || metadata
                .pointer("/capabilities/canDownload")
                .and_then(Json::as_bool)
                == Some(false)
        {
            return Ok(());
        }
        let version = metadata
            .str("version")
            .filter(|s| !s.is_empty() && s.len() <= 127)
            .ok_or_else(|| api.unreadable(&path, "attachment has no version"))?;
        let Some(size) = metadata.str("size").and_then(|s| s.parse::<u64>().ok()) else {
            return Err(api.unreadable(&path, "attachment has no byte count"));
        };
        let mut response = match api.response(&path, &[("alt", "media")]) {
            Err(DriveError::Status { code: 404, .. }) => return Ok(()),
            result => result?,
        };
        let mut staged = tempfile::NamedTempFile::new_in(&self.spool)?;
        let mut hash = blake3::Hasher::new();
        let mut reader = response
            .body_mut()
            .with_config()
            .limit(size.saturating_add(1))
            .reader();
        let mut buffer = [0u8; 64 * 1024];
        let mut copied = 0u64;
        loop {
            use std::io::Read as _;
            check_stop(api.stop)?;
            let read = reader.read(&mut buffer)?;
            if read == 0 {
                break;
            }
            staged.write_all(&buffer[..read])?;
            hash.update(&buffer[..read]);
            copied += read as u64;
        }
        if copied != size || api.asset_metadata(&path, fields)?.as_ref() != Some(&metadata) {
            return Err(api.unreadable(&path, "attachment version changed during download"));
        }
        let prompt_path = format!("/files/{}", prompt.id);
        if api
            .json(&prompt_path, &[("fields", "headRevisionId")])?
            .str("headRevisionId")
            != Some(prompt.revision.as_str())
        {
            return Err(api.unreadable(&prompt_path, "prompt changed before attachment capture"));
        }
        let body = AssetBody {
            prompt: PromptBody {
                id: prompt.id.clone(),
                revision: prompt.revision.clone(),
                hash: prompt.hash,
                size: prompt.size,
            },
            id: id.to_owned(),
            version: version.to_owned(),
            mime: mime.to_owned(),
            hash: BlobHash(*hash.finalize().as_bytes()),
            size,
        };
        let destination = body.path(&self.spool);
        let parent = destination.parent().expect("body path has a directory");
        create_directories(parent)?;
        staged.as_file().sync_all()?;
        match staged.persist_noclobber(&destination) {
            Ok(_) => {}
            Err(error) if error.error.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(error) => return Err(error.error.into()),
        }
        std::fs::File::open(parent)?.sync_all()?;
        Ok(())
    }
}

/// A saved attachment cursor must survive a restart with its entire path.
fn create_directories(path: &Path) -> std::io::Result<()> {
    if path.is_dir() {
        return Ok(());
    }
    let parent = path
        .parent()
        .expect("spool paths are beneath an existing directory");
    create_directories(parent)?;
    std::fs::create_dir(path)?;
    std::fs::File::open(parent)?.sync_all()
}

/// Enumerate completed attachment bodies, excluding unfinished directories
/// and atomic-write temporary files.
fn visit_bodies(
    directory: &Path,
    visit: &mut impl FnMut(&Path) -> Result<(), DriveError>,
) -> Result<(), DriveError> {
    let entries = match std::fs::read_dir(directory) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(error.into()),
    };
    for entry in entries {
        let entry = entry?;
        let kind = entry.file_type()?;
        if kind.is_dir() {
            visit_bodies(&entry.path(), visit)?;
        } else if kind.is_file() && AssetBody::from_path(&entry.path()).is_some() {
            visit(&entry.path())?;
        }
    }
    Ok(())
}

impl Drive {
    /// Reclaim the spool copy after the ordinary watcher has confirmed this
    /// exact body. An unfinished prompt's other attachment requests can retry
    /// without downloading these same bodies again.
    pub(super) fn retire_assets(
        &self,
        state: &Cursor,
        accepted: &crate::origin::CollectorAcceptance<'_>,
    ) -> Result<(), DriveError> {
        let pending = self.pending_revisions()?;
        visit_bodies(&self.spool.join(DIRECTORY), &mut |path| {
            let Some(body) = AssetBody::from_path(path) else {
                return Ok(());
            };
            let finished = state.attachments.get(&body.prompt.id) == Some(&body.prompt.revision);
            let current = pending
                .get(&body.prompt.id)
                .and_then(|r| r.revision.as_ref().map(|r| r.revision.as_str()))
                .or_else(|| state.revision(&body.prompt.id));
            if (finished || current.is_some_and(|r| r != body.prompt.revision))
                && accepted(path, body.hash, body.size).map_err(std::io::Error::other)?
            {
                std::fs::remove_file(path)?;
                let mut dir = path.parent();
                let root = self.spool.join(DIRECTORY);
                while let Some(parent) = dir.filter(|parent| *parent != root) {
                    if std::fs::remove_dir(parent).is_err() {
                        break;
                    }
                    dir = parent.parent();
                }
            }
            Ok(())
        })
    }
}
