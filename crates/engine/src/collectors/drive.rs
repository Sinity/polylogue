//! The AI Studio collector: reads the prompts AI Studio
//! saves in the operator's Drive and writes them into the spool the
//! `ai-studio` origin watches. It runs only with the explicitly authorized
//! `drive/token.json` in Polylogue's state directory, in Google's
//! authorized-user format.
//!
//! The first sync takes a start page token from Drive's changes feed and
//! lists the prompts folder once; every later sync reads the changes since
//! the saved token and applies them to its listing (`files.json`). A prompt
//! deleted, trashed or moved out of the folder keeps its entry, marked
//! `removed`.
//!
//! Each prompt has one immutable pending revision. Its bytes are published at
//! `<fileId>.json` until the engine acknowledges that the archive stored them. Only
//! then does `.revisions.json` advance and another revision replace that path.
//! Hidden pending bodies survive restart; their cleanup leaves the watched
//! prompt in place.

use polylogue_model::{JsonExt, Timestamp};
use polylogue_sources::ai_studio::drive_attachments::decode;
use reqwest::blocking::{Client, Response};
use serde::{Deserialize, Serialize};
use serde_json::Value as Json;
use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

mod attachments;

/// One credential location shared by authorization and collection, in
/// Polylogue's state directory `state` (`$XDG_STATE_HOME/polylogue`), beside
/// the Drive listing and spool.
pub fn token_path(state: &Path) -> PathBuf {
    state.join("drive").join("token.json")
}
/// No credential has been published. Present but unreadable or invalid
/// credentials still reach the collector and report their actual error.
pub fn needs_authorization(state: &Path) -> bool {
    std::fs::symlink_metadata(token_path(state))
        .is_err_and(|error| error.kind() == std::io::ErrorKind::NotFound)
}
pub const SCOPE: &str = "https://www.googleapis.com/auth/drive.readonly";
const FOLDER: &str = "Google AI Studio";
const PROMPT_MIME: &str = "application/vnd.google-makersuite.prompt";
const FOLDER_MIME: &str = "application/vnd.google-apps.folder";
const STATE: &str = ".revisions.json";
const PENDING: &str = ".pending";
/// The file metadata the listing keeps.
const FILE_FIELDS: &str = "id,name,mimeType,createdTime,modifiedTime,headRevisionId";
/// Change fields: the listing's file metadata, and where the file is.
const CHANGE_FIELDS: &str = "nextPageToken,newStartPageToken,changes(changeType,fileId,removed,file(id,name,mimeType,createdTime,modifiedTime,headRevisionId,trashed,parents))";

#[derive(Debug, thiserror::Error)]
pub enum DriveError {
    #[error("Drive token {0}: {1}")]
    Token(PathBuf, String),
    #[error("Drive request {0}: {1}")]
    Http(String, String),
    #[error("Drive request {url}: HTTP {code}")]
    Status {
        url: String,
        code: u16,
        revision_download_denied: bool,
    },
    /// A reply that arrived but does not say what the request asks.
    #[error("Drive reply to {0} is unreadable: {1}")]
    Unreadable(String, String),
    #[error("no Drive folder named {FOLDER:?}")]
    NoFolder,
    #[error("Drive collector stopped")]
    Stopped,
    #[error(transparent)]
    Io(#[from] std::io::Error),
}

/// Where the collector talks to. The defaults are Google's; tests point
/// both at a local server.
#[derive(Debug, Clone)]
pub struct Endpoints {
    pub api: String,
    pub token: String,
}

impl Default for Endpoints {
    fn default() -> Self {
        Self {
            api: "https://www.googleapis.com/drive/v3".into(),
            token: "https://oauth2.googleapis.com/token".into(),
        }
    }
}

pub struct Drive {
    pub endpoints: Endpoints,
    pub token_path: PathBuf,
    pub spool: PathBuf,
}

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct SyncReport {
    /// Prompts in the folder.
    pub prompts: usize,
    /// Prompts the listing keeps marked removed.
    pub removed: usize,
    pub revisions_written: usize,
    /// Pending revisions, including further revisions observed in this sync.
    pub pending: usize,
}

#[derive(Serialize, Deserialize)]
pub struct AuthorizedUser {
    #[serde(rename = "type", default = "authorized_user")]
    kind: String,
    pub client_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub client_secret: Option<String>,
    pub refresh_token: String,
}
fn authorized_user() -> String {
    "authorized_user".into()
}
impl AuthorizedUser {
    pub fn new(client_id: String, refresh_token: String) -> Self {
        Self {
            kind: authorized_user(),
            client_id,
            client_secret: None,
            refresh_token,
        }
    }
}

/// A Drive revision of one prompt, with its `modifiedTime` as Drive wrote
/// it and as an instant.
#[derive(Debug, Clone)]
struct Revision {
    id: String,
    modified: String,
    at: Timestamp,
}

/// The prompts folder's files by ID, as the listing keeps them.
type Listing = BTreeMap<String, Json>;

fn check_stop(stop: &AtomicBool) -> Result<(), DriveError> {
    if stop.load(Ordering::Relaxed) {
        return Err(DriveError::Stopped);
    }
    Ok(())
}

/// Why a request failed, down to its first cause. The address is left out: a
/// caller that names one names the address it asked for.
pub fn http_reason(error: reqwest::Error) -> String {
    let error = error.without_url();
    let mut reason = error.to_string();
    let mut cause = std::error::Error::source(&error);
    while let Some(error) = cause {
        reason = format!("{reason}: {error}");
        cause = error.source();
    }
    reason
}

/// Drive's API with one access token.
struct Api<'a> {
    stop: &'a AtomicBool,
    client: Client,
    token: String,
    base: String,
}

impl Api<'_> {
    fn url(&self, path: &str) -> String {
        format!("{}{path}", self.base)
    }

    fn response(&self, path: &str, query: &[(&str, &str)]) -> Result<Response, DriveError> {
        check_stop(self.stop)?;
        let url = self.url(path);
        let response = self
            .client
            .get(&url)
            .bearer_auth(&self.token)
            .query(query)
            .send()
            .map_err(|error| DriveError::Http(url.clone(), http_reason(error)))?;
        let status = response.status();
        if status.is_client_error() || status.is_server_error() {
            let mut body = Vec::new();
            let revision_download_denied = status.as_u16() == 403
                && response.take(16 * 1024).read_to_end(&mut body).is_ok()
                && is_revision_download_denial(&body);
            return Err(DriveError::Status {
                url,
                code: status.as_u16(),
                revision_download_denied,
            });
        }
        Ok(response)
    }

    fn bytes(&self, path: &str, query: &[(&str, &str)]) -> Result<Vec<u8>, DriveError> {
        // Each read has the client's timeout. A large response can keep
        // making progress over many such intervals.
        let mut response = self.response(path, query)?;
        let mut bytes = Vec::new();
        let mut buffer = [0; 16384];
        loop {
            check_stop(self.stop)?;
            let n = response
                .read(&mut buffer)
                .map_err(|error| DriveError::Http(self.url(path), error.to_string()))?;
            if n == 0 {
                return Ok(bytes);
            }
            bytes.extend_from_slice(&buffer[..n]);
        }
    }

    fn json(&self, path: &str, query: &[(&str, &str)]) -> Result<Json, DriveError> {
        serde_json::from_slice(&self.bytes(path, query)?)
            .map_err(|e| DriveError::Unreadable(self.url(path), e.to_string()))
    }

    fn asset_metadata(&self, path: &str, fields: &str) -> Result<Option<Json>, DriveError> {
        match self.json(path, &[("fields", fields)]) {
            Err(DriveError::Status { code: 404, .. }) => Ok(None),
            result => result.map(Some),
        }
    }

    fn unreadable(&self, path: &str, reason: impl Into<String>) -> DriveError {
        DriveError::Unreadable(self.url(path), reason.into())
    }

    fn start_page_token(&self) -> Result<String, DriveError> {
        let path = "/changes/startPageToken";
        self.json(path, &[("fields", "startPageToken")])?
            .str("startPageToken")
            .map(str::to_owned)
            .ok_or_else(|| self.unreadable(path, "no `startPageToken`"))
    }

    fn folder(&self) -> Result<String, DriveError> {
        let query = format!("name = '{FOLDER}' and mimeType = '{FOLDER_MIME}' and trashed = false");
        let found = self.json("/files", &[("q", &query), ("fields", "files(id)")])?;
        found
            .pointer("/files/0/id")
            .and_then(Json::as_str)
            .map(str::to_owned)
            .ok_or(DriveError::NoFolder)
    }

    /// Every file in the folder, through every page.
    fn list(&self, folder: &str) -> Result<Vec<Json>, DriveError> {
        let mut files = Vec::new();
        let mut page: Option<String> = None;
        let query = format!("'{folder}' in parents and trashed = false");
        let fields = format!("nextPageToken,files({FILE_FIELDS})");
        loop {
            let mut params = vec![
                ("q", query.as_str()),
                ("fields", fields.as_str()),
                ("pageSize", "1000"),
            ];
            if let Some(p) = &page {
                params.push(("pageToken", p.as_str()));
            }
            let reply = self.json("/files", &params)?;
            // A reply without `files` is not an empty folder: reading it so
            // would mark every prompt removed.
            let batch = reply
                .array("files")
                .ok_or_else(|| self.unreadable("/files", "no `files` array"))?;
            files.extend(batch.iter().cloned());
            match reply.str("nextPageToken") {
                Some(p) => page = Some(p.to_owned()),
                None => return Ok(files),
            }
        }
    }

    /// Applies every change since `token` to the listing and returns the
    /// token to continue from, or `None` when the folder itself is gone.
    fn follow(
        &self,
        token: &str,
        folder: &str,
        listing: &mut Listing,
    ) -> Result<Option<String>, DriveError> {
        let path = "/changes";
        let mut page = token.to_owned();
        loop {
            let reply = self.json(
                path,
                &[
                    ("pageToken", page.as_str()),
                    ("fields", CHANGE_FIELDS),
                    ("pageSize", "1000"),
                    ("spaces", "drive"),
                    ("includeRemoved", "true"),
                ],
            )?;
            let changes = reply
                .array("changes")
                .ok_or_else(|| self.unreadable(path, "no `changes` array"))?;
            for change in changes {
                if !apply(change, folder, listing).map_err(|e| self.unreadable(path, e))? {
                    return Ok(None);
                }
            }
            if let Some(next) = reply.str("nextPageToken") {
                page = next.to_owned();
            } else if let Some(start) = reply.str("newStartPageToken") {
                return Ok(Some(start.to_owned()));
            } else {
                return Err(
                    self.unreadable(path, "neither `nextPageToken` nor `newStartPageToken`")
                );
            }
        }
    }

    /// Every revision of a prompt, through every page, oldest first.
    fn revisions(&self, id: &str) -> Result<Vec<Revision>, DriveError> {
        let path = format!("/files/{id}/revisions");
        let mut revisions = Vec::new();
        let mut page: Option<String> = None;
        loop {
            let mut params = vec![("fields", "nextPageToken,revisions(id,modifiedTime)")];
            if let Some(token) = &page {
                params.push(("pageToken", token.as_str()));
            }
            let reply = self.json(&path, &params)?;
            // A reply without `revisions` is not a prompt without revisions.
            let batch = reply
                .array("revisions")
                .ok_or_else(|| self.unreadable(&path, "no `revisions` array"))?;
            for revision in batch {
                let (Some(id), Some(modified)) = (revision.str("id"), revision.str("modifiedTime"))
                else {
                    return Err(self.unreadable(&path, "a revision without `id` or `modifiedTime`"));
                };
                let at = Timestamp::parse_rfc3339(modified).ok_or_else(|| {
                    self.unreadable(
                        &path,
                        format!("revision {id} has modifiedTime {modified:?}"),
                    )
                })?;
                revisions.push(Revision {
                    id: id.to_owned(),
                    modified: modified.to_owned(),
                    at,
                });
            }
            match reply.str("nextPageToken") {
                Some(token) => page = Some(token.to_owned()),
                None => break,
            }
        }
        // Instants, not texts: Drive writes fractions of varying width.
        revisions.sort_by_key(|r| r.at);
        Ok(revisions)
    }
}

/// Recognize the revision-specific denial without copying response text or
/// classifying permission, quota, or unknown errors as missing history.
fn is_revision_download_denial(body: &[u8]) -> bool {
    fn denied(error: &Json) -> bool {
        matches!(
            error.str("reason"),
            Some("cannotDownloadRevision" | "download_restricted_for_revision")
        )
    }
    let Ok(body) = serde_json::from_slice::<Json>(body) else {
        return false;
    };
    body.pointer("/error/errors")
        .and_then(Json::as_array)
        .is_some_and(|errors| !errors.is_empty() && errors.iter().all(denied))
}

/// Applies one change to the listing; false when the change removes the
/// folder itself.
fn apply(change: &Json, folder: &str, listing: &mut Listing) -> Result<bool, String> {
    if change.str("changeType").is_some_and(|kind| kind != "file") {
        return Ok(true);
    }
    let id = change.str("fileId").ok_or("a change without `fileId`")?;
    let file = change
        .get("file")
        .filter(|_| change.bool("removed") != Some(true))
        .filter(|file| file.bool("trashed") != Some(true));
    if id == folder {
        return Ok(file.is_some());
    }
    let in_folder = file.filter(|file| {
        file.array("parents")
            .is_some_and(|parents| parents.iter().any(|p| p.as_str() == Some(folder)))
    });
    match in_folder {
        Some(file) => {
            let mut entry = file.clone();
            if let Some(entry) = entry.as_object_mut() {
                entry.remove("trashed");
                entry.remove("parents");
                entry.insert("id".into(), id.into());
            }
            listing.insert(id.to_owned(), entry);
        }
        None => {
            if let Some(entry) = listing.get_mut(id) {
                mark_removed(entry);
            }
        }
    }
    Ok(true)
}

fn mark_removed(entry: &mut Json) {
    if let Some(entry) = entry.as_object_mut() {
        entry.insert("removed".into(), true.into());
    }
}

fn is_removed(entry: &Json) -> bool {
    entry.bool("removed") == Some(true)
}

/// Drive keeps uploaded assets in the same folder as the prompt documents.
fn is_prompt(entry: &Json) -> bool {
    matches!(
        entry.str("mimeType"),
        Some(PROMPT_MIME | "application/json")
    ) || entry.str("name").is_some_and(|name| {
        let name = name.to_ascii_lowercase();
        [".json", ".jsonl", ".jsonl.txt", ".ndjson"]
            .iter()
            .any(|suffix| name.ends_with(suffix))
    })
}

impl Drive {
    pub fn sync(&self, stop: &AtomicBool) -> Result<SyncReport, DriveError> {
        check_stop(stop)?;
        let client = Client::builder()
            .timeout(Duration::from_secs(30))
            .build()
            .map_err(|error| DriveError::Http(self.endpoints.api.clone(), http_reason(error)))?;
        let token = self.access_token(&client)?;
        let api = Api {
            stop,
            client,
            token,
            base: self.endpoints.api.clone(),
        };
        let mut state = self.load_state()?;
        let pending = self.pending_revisions()?;
        let mut listing = self.load_listing()?;
        let mut pending_prompts = 0;
        for (id, revision) in &pending {
            check_stop(stop)?;
            if listing.get(id).is_none_or(is_prompt) {
                self.publish(revision)?;
                pending_prompts += 1;
            }
        }
        let followed = match (&state.change_token, &state.folder) {
            (Some(token), Some(folder)) => api
                .follow(token, folder, &mut listing)?
                .map(|next| (folder.clone(), next)),
            _ => None,
        };
        let (folder, next_token) = match followed {
            Some(followed) => followed,
            None => {
                // The token comes first, so a change made during the listing
                // is read again from the feed.
                let token = api.start_page_token()?;
                let folder = api.folder()?;
                let files = api.list(&folder)?;
                let present: std::collections::BTreeSet<&str> =
                    files.iter().filter_map(|f| f.str("id")).collect();
                for (id, entry) in &mut listing {
                    if !present.contains(id.as_str()) {
                        mark_removed(entry);
                    }
                }
                for file in &files {
                    if let Some(id) = file.str("id") {
                        listing.insert(id.to_owned(), file.clone());
                    }
                }
                (folder, token)
            }
        };

        std::fs::create_dir_all(&self.spool)?;
        let files: Vec<&Json> = listing.values().collect();
        let bytes = serde_json::to_vec_pretty(&serde_json::json!({ "files": files }))
            .expect("JSON value serializes");
        write_if_changed(
            &self.spool.join(polylogue_sources::ai_studio::LISTING),
            &bytes,
        )?;

        let mut report = SyncReport {
            prompts: listing
                .values()
                .filter(|f| is_prompt(f) && !is_removed(f))
                .count(),
            removed: listing
                .values()
                .filter(|f| is_prompt(f) && is_removed(f))
                .count(),
            pending: pending_prompts,
            ..SyncReport::default()
        };
        let mut first_error = None;
        for (id, file) in &listing {
            check_stop(stop)?;
            if !is_prompt(file) || is_removed(file) || pending.contains_key(id) {
                continue;
            }
            let head = file.str("headRevisionId");
            if head.is_some() && state.revision(id) == head {
                continue;
            }
            match self.fetch_next(&api, &mut state, id) {
                Ok(0) => {}
                Ok(pending) => {
                    report.revisions_written += 1;
                    report.pending += pending;
                }
                Err(DriveError::Stopped) => return Err(DriveError::Stopped),
                Err(error) => {
                    first_error.get_or_insert(error);
                }
            }
        }
        let attachments = self.collect_assets(&api, &mut state, &listing);
        // A failed prompt sync reads the same changes again. Attachment
        // retries follow their prompt revision and need no repeated listing.
        if first_error.is_none() {
            state.folder = Some(folder);
            state.change_token = Some(next_token);
        }
        self.save_state(&state)?;
        if let Some(error) = first_error {
            return Err(error);
        }
        attachments?;
        Ok(report)
    }

    /// Fetches one prompt's next revision and returns how many are still owed.
    fn fetch_next(&self, api: &Api<'_>, state: &mut Cursor, id: &str) -> Result<usize, DriveError> {
        let revisions = api.revisions(id)?;
        let start = state.next_revision(id, &revisions);
        let mut confirmed_head = None;
        let mut recorded_gap = false;
        let mut head_is_after = |index| -> Result<bool, DriveError> {
            if index + 1 == revisions.len() {
                return Ok(false);
            }
            if confirmed_head.is_none() {
                let file = api.json(&format!("/files/{id}"), &[("fields", "headRevisionId")])?;
                confirmed_head =
                    Some(file.str("headRevisionId").and_then(|head| {
                        revisions.iter().position(|revision| revision.id == head)
                    }));
            }
            Ok(confirmed_head.flatten().is_some_and(|head| head > index))
        };

        for (index, next) in revisions.iter().enumerate().skip(start) {
            if state
                .undownloadable_revisions
                .get(id)
                .is_some_and(|gaps| gaps.contains_key(&next.id))
                && head_is_after(index)?
            {
                continue;
            }
            let bytes = match api.bytes(
                &format!("/files/{id}/revisions/{}", next.id),
                &[("alt", "media")],
            ) {
                Ok(bytes) => bytes,
                Err(DriveError::Status {
                    revision_download_denied: true,
                    ..
                }) if head_is_after(index)? => {
                    state
                        .undownloadable_revisions
                        .entry(id.to_owned())
                        .or_default()
                        .insert(next.id.clone(), next.modified.clone());
                    recorded_gap = true;
                    continue;
                }
                Err(error) => return Err(error),
            };
            if recorded_gap {
                // A restart can acknowledge the pending body without walking
                // the earlier revisions again. Save their gaps first, while
                // this cursor still holds the previously saved change token.
                self.save_state(state)?;
            }
            let revision = self.keep_revision(
                id,
                Some(DriveRevision {
                    revision: next.id.clone(),
                    modified: Some(next.modified.clone()),
                }),
                &bytes,
            )?;
            self.publish(&revision)?;
            return Ok(revisions.len() - index);
        }
        Ok(0)
    }

    /// The listing the last sync wrote; empty before the first.
    fn load_listing(&self) -> Result<Listing, DriveError> {
        let bytes = match std::fs::read(self.spool.join(polylogue_sources::ai_studio::LISTING)) {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                return Ok(Listing::new());
            }
            Err(error) => return Err(error.into()),
        };
        let invalid = |error: String| std::io::Error::new(std::io::ErrorKind::InvalidData, error);
        let saved: Json = serde_json::from_slice(&bytes).map_err(|e| invalid(e.to_string()))?;
        let files = saved
            .array("files")
            .ok_or_else(|| invalid("the saved Drive listing has no `files` array".into()))?;
        Ok(files
            .iter()
            .filter_map(|f| Some((f.str("id")?.to_owned(), f.clone())))
            .collect())
    }

    fn access_token(&self, client: &Client) -> Result<String, DriveError> {
        let err = |m: String| DriveError::Token(self.token_path.clone(), m);
        let raw = std::fs::read(&self.token_path).map_err(|error| {
            err(if error.kind() == std::io::ErrorKind::NotFound {
                "not authorized; run `polylogue install drive`".into()
            } else {
                error.to_string()
            })
        })?;
        let user: AuthorizedUser = serde_json::from_slice(&raw).map_err(|e| err(e.to_string()))?;
        let mut form = vec![
            ("client_id", user.client_id.as_str()),
            ("refresh_token", user.refresh_token.as_str()),
            ("grant_type", "refresh_token"),
        ];
        if let Some(secret) = user.client_secret.as_deref() {
            form.push(("client_secret", secret));
        }
        let reply = client
            .post(&self.endpoints.token)
            .form(&form)
            .send()
            .and_then(Response::error_for_status)
            .map_err(|error| err(format!("refresh failed: {}", http_reason(error))))?;
        let v: serde_json::Value = reply
            .json()
            .map_err(|error| err(format!("refresh reply: {}", http_reason(error))))?;
        v.str("access_token")
            .map(str::to_owned)
            .ok_or_else(|| err("refresh reply has no access_token".into()))
    }

    fn load_state(&self) -> Result<Cursor, DriveError> {
        load_cursor(&self.spool)
    }

    fn keep_revision(
        &self,
        id: &str,
        revision: Option<DriveRevision>,
        bytes: &[u8],
    ) -> Result<PendingRevision, DriveError> {
        self.prompt_path(id)?;
        let directory = self.spool.join(PENDING);
        std::fs::create_dir_all(&directory)?;
        std::fs::File::open(&self.spool)?.sync_all()?;
        let name = match &revision {
            Some(DriveRevision {
                revision,
                modified: Some(modified),
            }) => format!(
                "{}-{}-{}.json",
                hex::encode(id.as_bytes()),
                hex::encode(revision.as_bytes()),
                hex::encode(modified.as_bytes())
            ),
            Some(DriveRevision {
                revision,
                modified: None,
            }) => format!(
                "{}-{}.json",
                hex::encode(id.as_bytes()),
                hex::encode(revision.as_bytes())
            ),
            None => format!("{}.json", hex::encode(id.as_bytes())),
        };
        let pending = PendingRevision {
            file: id.to_owned(),
            revision,
            body: directory.join(name),
        };
        match std::fs::read(&pending.body) {
            Ok(original) if original == bytes => return Ok(pending),
            Ok(_) => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "pending Drive revision bytes changed",
                )
                .into());
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(error.into()),
        }
        let mut file = tempfile::NamedTempFile::new_in(&directory)?;
        file.write_all(bytes)?;
        file.as_file().sync_all()?;
        file.persist_noclobber(&pending.body).map_err(|e| e.error)?;
        std::fs::File::open(directory)?.sync_all()?;
        Ok(pending)
    }

    fn pending_revisions(&self) -> Result<BTreeMap<String, PendingRevision>, DriveError> {
        let directory = self.spool.join(PENDING);
        let entries = match std::fs::read_dir(&directory) {
            Ok(entries) => entries,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                return Ok(BTreeMap::new());
            }
            Err(error) => return Err(error.into()),
        };
        let mut pending = BTreeMap::new();
        for entry in entries {
            let entry = entry?;
            let name = entry.file_name();
            let Some(stem) = name.to_str().and_then(|name| name.strip_suffix(".json")) else {
                continue; // An unpublished atomic-write temporary file.
            };
            let revision = (|| {
                let mut parts = stem.split('-');
                let file = decode(parts.next()?)?;
                let revision = match (parts.next(), parts.next()) {
                    (Some(revision), modified) => Some(DriveRevision {
                        revision: decode(revision)?,
                        modified: match modified {
                            Some(modified) => Some(decode(modified)?),
                            None => None,
                        },
                    }),
                    (None, _) => None,
                };
                if parts.next().is_some() {
                    return None;
                }
                Some(PendingRevision {
                    file,
                    revision,
                    body: entry.path(),
                })
            })()
            .ok_or_else(|| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "invalid pending Drive revision",
                )
            })?;
            if pending.insert(revision.file.clone(), revision).is_some() {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "several pending Drive revisions for one prompt",
                )
                .into());
            }
        }
        Ok(pending)
    }

    fn publish(&self, revision: &PendingRevision) -> Result<(), DriveError> {
        let path = self.prompt_path(&revision.file)?;
        write_if_changed(&path, &std::fs::read(&revision.body)?)
    }

    fn prompt_path(&self, id: &str) -> Result<PathBuf, DriveError> {
        // Keep the provider ID as the parser's stable session identity.
        if id.is_empty() || id.contains(['/', '\\']) || id == "." || id == ".." || id == "files" {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "invalid Drive prompt ID",
            )
            .into());
        }
        Ok(self.spool.join(format!("{id}.json")))
    }

    /// Advances only after the archive accepts the pending bytes. The
    /// watched path remains present when private pending resources are removed.
    pub fn advance(&self, accepted: &super::CollectorAcceptance<'_>) -> Result<(), DriveError> {
        let mut state = self.load_state()?;
        let mut changed = false;
        let mut retired = Vec::new();
        for revision in self.pending_revisions()?.into_values() {
            if revision.revision.as_ref().is_none_or(|accepted| {
                state.revision(&revision.file) != Some(accepted.revision.as_str())
            }) {
                let body = std::fs::File::open(&revision.body)?;
                let (hash, length) = polylogue_model::BlobHash::of_reader(body)?;
                if !accepted(&self.prompt_path(&revision.file)?, hash, length)
                    .map_err(std::io::Error::other)?
                {
                    continue;
                }
                if let Some(accepted) = revision.revision {
                    state.accept(revision.file, accepted);
                    changed = true;
                }
            }
            retired.push(revision.body);
        }
        if changed {
            self.save_state(&state)?;
        }
        if !retired.is_empty() {
            polylogue_store::fault::check("drive.before_retire", "")
                .map_err(std::io::Error::other)?;
            // Each body here is either one the archive's acceptance confirmed
            // (a commit the writer published after its sync, read back from
            // the archive with this body's BLAKE3 hash and length) or one the
            // saved cursor already records as so confirmed. That stored copy
            // is now the only copy, so a removal never precedes it.
            for body in retired {
                std::fs::remove_file(body)?;
            }
            std::fs::File::open(self.spool.join(PENDING))?.sync_all()?;
        }
        self.retire_assets(&state, accepted)
    }

    fn save_state(&self, state: &Cursor) -> Result<(), DriveError> {
        let bytes = serde_json::to_vec_pretty(&RevisionState {
            version: 1,
            accepted: state.accepted.clone(),
            modified: state.modified.clone(),
            attachments: state.attachments.clone(),
            undownloadable_revisions: state.undownloadable_revisions.clone(),
            change_token: state.change_token.clone(),
            folder: state.folder.clone(),
        })
        .expect("map serializes");
        write_if_changed(&self.spool.join(STATE), &bytes)
    }
}

/// Number of prompt revisions whose bodies Drive declined to serve, if this
/// collector has recorded any revision coverage. Reading this never contacts Drive.
pub fn revision_coverage(state: &Path) -> Result<Option<usize>, DriveError> {
    Ok(read_cursor(&state.join("drive/ai-studio"))?.map(|cursor| {
        cursor
            .undownloadable_revisions
            .values()
            .map(BTreeMap::len)
            .sum()
    }))
}

fn load_cursor(spool: &Path) -> Result<Cursor, DriveError> {
    Ok(read_cursor(spool)?.unwrap_or_default())
}

fn read_cursor(spool: &Path) -> Result<Option<Cursor>, DriveError> {
    let bytes = match std::fs::read(spool.join(STATE)) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error.into()),
    };
    let invalid = |error: &str| std::io::Error::new(std::io::ErrorKind::InvalidData, error);
    let state =
        serde_json::from_slice::<RevisionState>(&bytes).map_err(|e| invalid(&e.to_string()))?;
    if state.version != 1 {
        return Err(invalid("unsupported Drive revision state version").into());
    }
    Ok(Some(Cursor {
        accepted: state.accepted,
        modified: state.modified,
        attachments: state.attachments,
        undownloadable_revisions: state.undownloadable_revisions,
        change_token: state.change_token,
        folder: state.folder,
    }))
}

/// The collector's saved cursor (`.revisions.json`).
#[derive(Serialize, Deserialize)]
struct RevisionState {
    version: u32,
    accepted: BTreeMap<String, String>,
    /// The accepted revision's Drive `modifiedTime`, per prompt, when
    /// known: it places the cursor once Drive prunes that revision.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    modified: BTreeMap<String, String>,
    /// The last prompt head whose attachment requests reached an outcome.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    attachments: BTreeMap<String, String>,
    /// Revision-specific provider denials by prompt and revision, with their
    /// Drive modification times. These are gaps, separate from accepted bytes.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    undownloadable_revisions: BTreeMap<String, BTreeMap<String, String>>,
    /// The changes-feed page token the next sync reads from.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    change_token: Option<String>,
    /// The prompts folder's Drive ID.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    folder: Option<String>,
}

/// The last revision the archive accepted for each prompt, and where the
/// changes feed continues.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
struct Cursor {
    accepted: BTreeMap<String, String>,
    modified: BTreeMap<String, String>,
    attachments: BTreeMap<String, String>,
    undownloadable_revisions: BTreeMap<String, BTreeMap<String, String>>,
    change_token: Option<String>,
    folder: Option<String>,
}

impl Cursor {
    fn revision(&self, file: &str) -> Option<&str> {
        self.accepted.get(file).map(String::as_str)
    }

    fn accept(&mut self, file: String, accepted: DriveRevision) {
        if let Some(gaps) = self.undownloadable_revisions.get_mut(&file) {
            gaps.remove(&accepted.revision);
            if gaps.is_empty() {
                self.undownloadable_revisions.remove(&file);
            }
        }
        match accepted.modified {
            Some(modified) => self.modified.insert(file.clone(), modified),
            None => self.modified.remove(&file),
        };
        self.accepted.insert(file, accepted.revision);
    }

    /// Where the walk over `revisions` (oldest first) continues for `file`:
    /// after the accepted revision, or, when Drive has pruned it, at the
    /// first revision newer than it. Without a known time for a pruned
    /// revision the walk starts again from the oldest; the archive stores
    /// repeated bytes once.
    fn next_revision(&self, file: &str, revisions: &[Revision]) -> usize {
        let Some(accepted) = self.revision(file) else {
            return 0;
        };
        if let Some(at) = revisions.iter().position(|r| r.id == accepted) {
            return at + 1;
        }
        self.modified
            .get(file)
            .and_then(|modified| Timestamp::parse_rfc3339(modified))
            .map_or(0, |modified| {
                revisions
                    .iter()
                    .position(|r| r.at > modified)
                    .unwrap_or(revisions.len())
            })
    }
}

/// A Drive revision of one prompt and its `modifiedTime`, when known.
#[derive(Debug, Clone, PartialEq, Eq)]
struct DriveRevision {
    revision: String,
    modified: Option<String>,
}

struct PendingRevision {
    file: String,
    revision: Option<DriveRevision>,
    body: PathBuf,
}

fn write_if_changed(path: &Path, bytes: &[u8]) -> Result<(), DriveError> {
    if std::fs::read(path).is_ok_and(|old| old == bytes) {
        return Ok(());
    }
    Ok(crate::atomic_write::write_atomic(path, bytes, None)?)
}

/// The origin's collector: Google's Drive, the token the operator
/// explicitly authorized, and the origin's spool.
impl Drive {
    fn at(paths: &super::CollectorPaths) -> Self {
        Self {
            endpoints: Endpoints::default(),
            token_path: token_path(&paths.state),
            spool: paths.spool.clone(),
        }
    }
}

pub(crate) const COLLECTOR: super::Collector = super::Collector {
    advance: Some(|paths, accepted| {
        if !token_path(&paths.state).is_file() {
            return Ok(());
        }
        Drive::at(paths)
            .advance(accepted)
            .map_err(|e| e.to_string())
    }),
    sync: |paths, stop| {
        if needs_authorization(&paths.state) {
            return Vec::new();
        }
        Drive::at(paths)
            .sync(stop)
            .err()
            .filter(|error| !matches!(error, DriveError::Stopped))
            .map(|e| e.to_string())
            .into_iter()
            .collect()
    },
};

#[cfg(any(test, feature = "fixture"))]
pub mod fake;
#[cfg(test)]
mod tests;
