//! Fetching the Drive files an AI Studio prompt attaches, as exact bodies
//! of the prompt revision that names them.
use super::*;
use polylogue_sources::ai_studio::drive_attachments::{
    AssetBody, DIRECTORY, PromptBody, asset_prefix, named, refs,
};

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
                || state.complete(id, head)
                || !named(id)
                || head.is_empty()
                || head.len() > 127
            {
                continue;
            }
            let pending = pending.get(id);
            let bytes = match pending {
                Some(p) if p.revision.as_ref().is_some_and(|r| r.revision == head) => {
                    std::fs::read(&p.body)?
                }
                None if state.revision(id) == Some(head) => std::fs::read(self.prompt_path(id)?)?,
                _ => continue,
            };
            let hash = BlobHash::of(&bytes);
            let size = bytes.len() as u64;
            // Parse the bytes we checked. A watched name alone cannot prove
            // that a local edit belongs to this provider revision.
            if pending.is_none() {
                match state.attachments.get(id) {
                    Some(Attachments::Retry {
                        revision,
                        hash: expected,
                        size: length,
                    }) if revision == head => {
                        if (hash, size) != (*expected, *length) {
                            continue;
                        }
                    }
                    _ => {
                        let path = format!("/files/{id}/revisions/{head}");
                        if api.bytes(&path, &[("alt", "media")])? != bytes {
                            continue;
                        }
                        state.attachments.insert(
                            id.clone(),
                            Attachments::Retry {
                                revision: head.to_owned(),
                                hash,
                                size,
                            },
                        );
                    }
                }
            }
            let prompt = match serde_json::from_slice::<Json>(&bytes) {
                Ok(prompt) => prompt,
                Err(_) => continue, // The prompt parser reports its own data errors.
            };
            let ids: std::collections::BTreeSet<_> = refs(&prompt).collect();
            let prompt = PromptBody {
                id: id.clone(),
                revision: head.to_owned(),
                hash,
                size,
            };
            let result = ids
                .into_iter()
                .try_for_each(|asset| self.collect_asset(api, &prompt, asset));
            match result {
                Ok(()) => {
                    state
                        .attachments
                        .insert(id.clone(), Attachments::Complete(head.to_owned()));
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
            .join(hex::encode(prompt.revision.as_bytes()));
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
        let response = match api.response(&path, &[("alt", "media")]) {
            Err(DriveError::Status { code: 404, .. }) => return Ok(()),
            result => result?,
        };
        let mut staged = tempfile::NamedTempFile::new_in(&self.spool)?;
        let mut hash = blake3::Hasher::new();
        let mut reader = response.take(size.saturating_add(1));
        let mut buffer = [0u8; 64 * 1024];
        let mut copied = 0u64;
        loop {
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
        accepted: &crate::collectors::CollectorAcceptance<'_>,
    ) -> Result<(), DriveError> {
        let pending = self.pending_revisions()?;
        visit_bodies(&self.spool.join(DIRECTORY), &mut |path| {
            let Some(body) = AssetBody::from_path(path) else {
                return Ok(());
            };
            let finished = state.complete(&body.prompt.id, &body.prompt.revision);
            let current = pending
                .get(&body.prompt.id)
                .and_then(|r| r.revision.as_ref().map(|r| r.revision.as_str()))
                .or_else(|| state.revision(&body.prompt.id));
            if (finished || current.is_some_and(|r| r != body.prompt.revision))
                && accepted(path, body.hash, body.size).map_err(std::io::Error::other)?
            {
                // Acceptance read this body's hash and length back from a
                // commit the writer published after its sync.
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
