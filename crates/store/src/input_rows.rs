//! The archive rows one stored step of an input writes: its revision, the
//! extents its new bytes fill and the observation that found them. The writer
//! builds one [`InputRows`] per step and inserts it.
use crate::{ConnExt as _, Result};
use polylogue_model::BlobHash;
use rusqlite::{Connection, params};
use serde::{Deserialize, Serialize};

/// A field this shape does not name is refused, so rows written in an
/// earlier shape never read as rows missing that field.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct InputRows {
    /// Receiver-owned evidence for the acquired body, independent of overlap trimming.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub capture_read: Option<crate::source_read::SourceRead>,
    pub input: String,
    /// The origin that parses it (`claude-code`).
    pub origin: String,
    /// A new revision, or the current one grown by a later chunk of the
    /// same read.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revision: Option<Revision>,
    /// With the first revision of a chain: the earlier chain of the input
    /// its bytes begin like, and through which byte.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chain: Option<crate::archive::writer::agreement::Agreement>,
    /// Where the step's new bytes sit in the revision chain, in order and
    /// contiguous: one extent, or one per content-defined chunk of bytes
    /// stored as chunks.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub extents: Vec<Extent>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observation: Option<ObservationRow>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Revision {
    pub number: i64,
    pub produced: RevisionKind,
    pub chain: i64,
    pub length: i64,
    /// When its bytes were read, by Polylogue's clock, and the file's
    /// modification and change times then: what the next look at an
    /// unchanged location compares with, since an append there writes no
    /// observation.
    pub seen_at: Option<i64>,
    pub mtime_ns: Option<i64>,
    pub ctime_ns: Option<i64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Extent {
    pub chain: i64,
    pub offset: i64,
    pub length: i64,
    pub blob: BlobHash,
    /// Offset into the original captured material after an exact prefix overlap.
    pub blob_offset: i64,
}

/// One look at a location that found something.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ObservationRow {
    pub id: String,
    pub machine: String,
    /// The machine's host name when the observation was made; `None` for an
    /// observation stored before observations recorded it.
    pub host: Option<String>,
    /// The location's bytes as read; shown as text where it is shown.
    pub path_bytes: Vec<u8>,
    pub seen: ObservationEffect,
    pub device: Option<i64>,
    pub inode: Option<i64>,
    pub size: Option<i64>,
    pub mtime_ns: Option<i64>,
    pub ctime_ns: Option<i64>,
    pub polylogue_version: String,
    pub seen_at: i64,
    pub details_json: Option<String>,
    /// The container the member was read from, written with the
    /// observation and not part of what is read back.
    #[serde(skip)]
    #[schemars(skip)]
    pub container: Option<crate::InContainer>,
}

polylogue_model::stored_names! {
    /// What made a revision: a location's first bytes, an imported file,
    /// bytes appended to its chain, or a rewrite that starts a chain.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
    pub enum RevisionKind {
        First => "first",
        Imported => "imported",
        Appended => "appended",
        Rewritten => "rewritten",
    }
}

impl RevisionKind {
    /// Whether a revision of this kind may start its own chain. A rewrite
    /// back to the bytes of an earlier chain continues that chain instead.
    pub fn starts_chain(self) -> bool {
        !matches!(self, Self::Appended)
    }
}

polylogue_model::stored_names! {
    /// What an observation found at a location.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
    pub enum ObservationClass {
        First => "first",
        Appended => "appended",
        Rewritten => "rewritten",
        Deleted => "deleted",
        Back => "back",
        Imported => "imported",
    }
}

/// An observation's stored class, revision, chain and length columns.
pub type ObservationColumns = (ObservationClass, Option<i64>, Option<i64>, Option<i64>);

/// What one observation saw, with the revision, chain and length it names:
/// the pairs a stored row can hold, and no others. `length` is the length of
/// the revision or prefix it names, which for a file stored in several
/// steps of one read is the revision's length after the step that made the
/// observation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "class", rename_all = "snake_case", deny_unknown_fields)]
pub enum ObservationEffect {
    /// A revision this observation stored: a location's first, an import, a
    /// rewrite, or an append found at another location than the last.
    Stored {
        produced: RevisionKind,
        revision: i64,
        length: u64,
    },
    /// ObservationEffect again holding exactly a stored revision.
    Back { revision: i64, length: u64 },
    /// ObservationEffect holding a prefix of a stored chain: no byte the chain lacks,
    /// `length` of its bytes.
    Prefix { chain: i64, length: u64 },
    /// Gone from its location.
    Deleted,
}

impl ObservationEffect {
    /// The stored columns: class, revision, chain, length. The one encoder;
    /// a length SQLite cannot hold is refused.
    pub fn columns(self) -> crate::Result<ObservationColumns> {
        let length = self
            .length()
            .map(i64::try_from)
            .transpose()
            .map_err(|_| crate::StoreError::internal("an observed length past i64"))?;
        Ok(match self {
            Self::Stored {
                produced, revision, ..
            } => (
                match produced {
                    RevisionKind::First => ObservationClass::First,
                    RevisionKind::Imported => ObservationClass::Imported,
                    RevisionKind::Appended => ObservationClass::Appended,
                    RevisionKind::Rewritten => ObservationClass::Rewritten,
                },
                Some(revision),
                None,
                length,
            ),
            Self::Back { revision, .. } => (ObservationClass::Back, Some(revision), None, length),
            Self::Prefix { chain, .. } => (ObservationClass::Back, None, Some(chain), length),
            Self::Deleted => (ObservationClass::Deleted, None, None, None),
        })
    }

    /// Reads stored columns back; a pair the writer cannot make, a revision
    /// or chain number below 1 and a negative length are refused. The one
    /// decoder.
    pub fn from_columns(
        class: &str,
        revision: Option<i64>,
        chain: Option<i64>,
        length: Option<i64>,
    ) -> crate::Result<Self> {
        let refused = || {
            crate::StoreError::stored_data(format!(
                "observation {class} with revision {revision:?}, chain {chain:?}, length {length:?}"
            ))
        };
        let class = ObservationClass::from_name(class).ok_or_else(refused)?;
        if revision.is_some_and(|n| n < 1) || chain.is_some_and(|n| n < 1) {
            return Err(refused());
        }
        let length = length
            .map(u64::try_from)
            .transpose()
            .map_err(|_| refused())?;
        Ok(match (class, revision, chain, length) {
            (ObservationClass::Deleted, None, None, None) => Self::Deleted,
            (ObservationClass::Back, Some(revision), None, Some(length)) => {
                Self::Back { revision, length }
            }
            (ObservationClass::Back, None, Some(chain), Some(length)) => {
                Self::Prefix { chain, length }
            }
            (class, Some(revision), None, Some(length)) => Self::Stored {
                produced: match class {
                    ObservationClass::First => RevisionKind::First,
                    ObservationClass::Imported => RevisionKind::Imported,
                    ObservationClass::Appended => RevisionKind::Appended,
                    ObservationClass::Rewritten => RevisionKind::Rewritten,
                    ObservationClass::Back | ObservationClass::Deleted => return Err(refused()),
                },
                revision,
                length,
            },
            _ => return Err(refused()),
        })
    }
}

impl ObservationEffect {
    /// The revision it names, if it names one.
    pub fn revision(self) -> Option<i64> {
        match self {
            Self::Stored { revision, .. } | Self::Back { revision, .. } => Some(revision),
            Self::Prefix { .. } | Self::Deleted => None,
        }
    }

    /// The length of what it names.
    pub fn length(self) -> Option<u64> {
        match self {
            Self::Stored { length, .. }
            | Self::Back { length, .. }
            | Self::Prefix { length, .. } => Some(length),
            Self::Deleted => None,
        }
    }
}

impl InputRows {
    /// Inserts the rows of one step into `inputs.db` (attached as `inputs`)
    /// at commit number `seq`. A revision already
    /// present takes the incoming length: a later chunk of the same read grew
    /// it. A stored extent never changes: the writer places a step's bytes at
    /// its chain's stored end, so an extent at a stored place is either the
    /// one stored there, which keeps its first commit, or is refused.
    /// Inserting the rows twice changes nothing.
    pub fn insert(&self, tx: &Connection, seq: i64) -> Result<()> {
        self.insert_rows(tx, seq, false)
    }

    /// The predecessor recorded machine identity but not the observed host.
    /// Its observation IDs remain the identities of the restored sightings.
    pub(crate) fn insert_historical(&self, tx: &Connection, seq: i64) -> Result<()> {
        self.insert_rows(tx, seq, true)
    }

    fn insert_rows(&self, tx: &Connection, seq: i64, historical: bool) -> Result<()> {
        self.validate_source_read()?;
        tx.prepare_cached("INSERT OR IGNORE INTO inputs.input(id, origin) VALUES (?1, ?2)")?
            .execute(params![self.input, self.origin])?;
        if let Some(r) = &self.revision {
            tx.prepare_cached(
                "INSERT INTO inputs.revision(input, number, kind, chain, length, seen_at,
                     file_mtime_ns, file_ctime_ns, commit_number)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)
                 ON CONFLICT(input, number) DO UPDATE SET length = excluded.length,
                     file_mtime_ns = coalesce(excluded.file_mtime_ns, file_mtime_ns),
                     file_ctime_ns = coalesce(excluded.file_ctime_ns, file_ctime_ns)",
            )?
            .execute(params![
                self.input,
                r.number,
                r.produced.as_str(),
                r.chain,
                r.length,
                r.seen_at,
                r.mtime_ns,
                r.ctime_ns,
                seq
            ])?;
        }
        if let (Some(r), Some(agreement)) = (&self.revision, &self.chain) {
            if r.chain != r.number || !r.produced.starts_chain() {
                return Err(crate::StoreError::internal(
                    "a chain's agreement is written with its first revision",
                ));
            }
            tx.prepare_cached(
                "INSERT INTO inputs.chain(input, number, agrees_with_chain, agrees_through, commit_number)
                 VALUES (?1, ?2, ?3, ?4, ?5) ON CONFLICT(input, number) DO NOTHING",
            )?
            .execute(params![
                self.input,
                r.number,
                agreement.begins_like,
                crate::to_i64(
                    agreement.agrees_to,
                    "agreement exceeds archive address space"
                )?,
                seq
            ])?;
        }
        // Only the extent already stored there matches; any other
        // changes no row, which is refused below.
        for e in &self.extents {
            let written = tx
                .prepare_cached(
                    "INSERT INTO inputs.extent(input, chain, chain_offset, length, blob, blob_offset,
                         commit_number)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)
                     ON CONFLICT(input, chain, chain_offset) DO UPDATE SET
                         commit_number = min(commit_number, excluded.commit_number)
                     WHERE length = excluded.length AND blob = excluded.blob
                         AND blob_offset = excluded.blob_offset",
                )?
            .execute(params![
                self.input,
                e.chain,
                e.offset,
                e.length,
                &e.blob.0[..],
                e.blob_offset,
                seq
            ])?;
            if written == 0 {
                return Err(crate::StoreError::internal(
                    "a stored extent cannot be replaced",
                ));
            }
        }
        if let Some(o) = &self.observation {
            let details = self.observation_details(o)?;
            if let ObservationEffect::Prefix { chain, length } = o.seen
                && (chain < 1
                    || crate::source::committed_through(tx, &self.input, chain, length)?.is_none())
            {
                return Err(crate::StoreError::internal(
                    "a prefix observation needs a committed chain prefix",
                ));
            }
            let (class, revision, chain, length) = o.seen.columns()?;
            if let Some(host) = &o.host {
                tx.prepare_cached(
                    "INSERT OR IGNORE INTO inputs.machine(id, host, first_seen_at) VALUES (?1, ?2, ?3)",
                )?
                .execute(params![o.machine, host, o.seen_at])?;
            } else if !historical {
                return Err(crate::StoreError::internal(
                    "a new observation needs its host name",
                ));
            }
            let written = tx.prepare_cached(
                "INSERT OR IGNORE INTO inputs.observation(id, input, machine, kind, revision, length,
                     file_device, file_inode, file_length, file_mtime_ns, file_ctime_ns,
                     polylogue_version, seen_at, commit_number, details_json, chain, path_bytes,
                     host)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17,
                     ?18)",
            )?
            .execute(params![
                o.id,
                self.input,
                o.machine,
                class.as_str(),
                revision,
                length,
                o.device,
                o.inode,
                o.size,
                o.mtime_ns,
                o.ctime_ns,
                o.polylogue_version,
                o.seen_at,
                seq,
                details,
                chain,
                o.path_bytes,
                o.host,
            ])?;
            if historical && written != 1 {
                return Err(crate::StoreError::Conflict(o.id.clone()));
            }
            // The member's container and every container it is nested in,
            // each recorded once: a repeated import adds no row.
            let mut member = Some((
                o.container.as_ref(),
                Some(self.input.as_str()),
                None,
                length,
            ));
            while let Some((Some(c), input, nested, member_length)) = member {
                let new_container = tx
                    .prepare_cached(
                        "INSERT OR IGNORE INTO inputs.container(hash, format, length, member_count,
                         commit_number)
                     VALUES (?1, ?2, ?3, ?4, ?5)",
                    )?
                    .execute(params![
                        c.container.0.as_slice(),
                        c.format,
                        c.container_length as i64,
                        c.member_count as i64,
                        seq,
                    ])?;
                let new_member = tx.prepare_cached(
                    "INSERT OR IGNORE INTO inputs.container_member(container, position, path_bytes,
                         kind, length, stored_length, checksum, modified_at, input, nested,
                         commit_number)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
                )?
                .execute(params![
                    c.container.0.as_slice(),
                    c.position as i64,
                    c.path_bytes,
                    c.kind,
                    member_length,
                    c.stored_length.map(|length| length as i64),
                    c.checksum,
                    c.modified_at,
                    input,
                    nested,
                    seq,
                ])?;
                // A native encoding can be sighted at another path or by
                // another input. Only the framing and lengths are intrinsic.
                if c.format == "zstd" && class != ObservationClass::Imported && input.is_some() {
                    let same = c.within.is_none()
                        && c.position == 0 && c.member_count == 1 && c.kind == "file"
                        && c.stored_length == Some(c.container_length)
                        && c.directories.is_empty()
                        && ((new_container == 1 && new_member == 1) || tx.scalar::<bool>(
                            "SELECT EXISTS(SELECT 1 FROM inputs.container c
                             JOIN inputs.container_member m ON m.container=c.hash
                             WHERE c.hash=?1 AND c.format='zstd' AND c.length=?2 AND c.member_count=1
                               AND m.position=0 AND m.kind='file' AND m.length=?3 AND m.stored_length=?2)",
                            params![c.container.0.as_slice(), c.container_length as i64, member_length],
                        )?);
                    if !same {
                        return Err(crate::StoreError::Conflict(
                            "inconsistent native zstd member".into(),
                        ));
                    }
                }
                for directory in &c.directories {
                    tx.prepare_cached(
                        "INSERT OR IGNORE INTO inputs.container_member(container, position,
                             path_bytes, kind, modified_at, commit_number)
                         VALUES (?1, ?2, ?3, 'directory', ?4, ?5)",
                    )?
                    .execute(params![
                        c.container.0.as_slice(),
                        directory.position as i64,
                        directory.path_bytes,
                        directory.modified_at,
                        seq,
                    ])?;
                }
                member = c.within.as_deref().map(|within| {
                    (
                        Some(within),
                        None,
                        Some(c.container.0.to_vec()),
                        Some(c.container_length as i64),
                    )
                });
            }
        }
        Ok(())
    }
    fn validate_source_read(&self) -> Result<()> {
        let Some(source_read) = &self.capture_read else {
            return Ok(());
        };
        source_read.validate_for(&crate::InputKey {
            format: self.origin.clone(),
            id: self.input.clone(),
            route: polylogue_model::Route::Live,
        })?;
        let length = source_read.range.length()?;
        let inconsistent =
            || crate::StoreError::internal("the capture read does not describe these source rows");
        if source_read.version != crate::source_read::SourceRead::VERSION
            || source_read.source.origin != self.origin
            || source_read.source.machine.is_empty()
        {
            return Err(inconsistent());
        }
        if let Some(observation) = &self.observation
            && (observation.machine != source_read.source.machine
                || observation.path_bytes != source_read.source.path_bytes)
        {
            return Err(inconsistent());
        }
        if self.extents.is_empty() && self.observation.is_none() {
            return Err(inconsistent());
        }
        // Each extent lies inside one blob of the acquired body, at its
        // place: the body itself, or the chunk the body was stored as there.
        let whole = [crate::Chunk {
            hash: source_read.hash,
            size: length,
        }];
        let blobs = if source_read.chunks.is_empty() {
            &whole[..]
        } else {
            &source_read.chunks[..]
        };
        if blobs
            .iter()
            .try_fold(0u64, |sum, chunk| sum.checked_add(chunk.size))
            != Some(length)
        {
            return Err(inconsistent());
        }
        // Placements are contiguous. Walk the acquired layout once, even
        // when the same chunk occurs at several offsets.
        let mut blobs = blobs.iter().peekable();
        let mut blob_start = 0;
        let mut next = None;
        for extent in &self.extents {
            let start = u64::try_from(extent.offset).map_err(|_| inconsistent())?;
            let size = u64::try_from(extent.length).map_err(|_| inconsistent())?;
            let offset = u64::try_from(extent.blob_offset).map_err(|_| inconsistent())?;
            let at = start
                .checked_sub(source_read.range.start)
                .ok_or_else(inconsistent)?;
            let end = at.checked_add(size).ok_or_else(inconsistent)?;
            while let Some(blob) = blobs.next_if(|blob| blob_start + blob.size <= at) {
                blob_start += blob.size;
            }
            let blob = blobs.peek().ok_or_else(inconsistent)?;
            if at < blob_start
                || blob.hash != extent.blob
                || end > blob_start + blob.size
                || offset != at - blob_start
                || next.is_some_and(|next| next != start)
            {
                return Err(inconsistent());
            }
            next = Some(start.checked_add(size).ok_or_else(inconsistent)?);
        }
        Ok(())
    }

    fn observation_details(&self, observation: &ObservationRow) -> Result<Option<String>> {
        let Some(source_read) = self
            .capture_read
            .as_ref()
            .filter(|_| self.extents.is_empty())
        else {
            return Ok(observation.details_json.clone());
        };
        let mut details = observation
            .details_json
            .as_deref()
            .map(serde_json::from_str::<serde_json::Value>)
            .transpose()?
            .unwrap_or_else(|| serde_json::json!({}));
        let object = details
            .as_object_mut()
            .ok_or_else(|| crate::StoreError::internal("observation details must be an object"))?;
        let source_read = serde_json::to_value(source_read)?;
        if object
            .get("capture_read")
            .is_some_and(|prior| prior != &source_read)
        {
            return Err(crate::StoreError::internal(
                "the observation's capture read conflicts",
            ));
        }
        object.insert("capture_read".into(), source_read);
        Ok(Some(serde_json::to_string(&details)?))
    }
}

#[cfg(test)]
mod tests;
