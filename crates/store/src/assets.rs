//! Derived import associations. The engine parses the sources; reads check
//! the archive's current state before returning any bytes.
use crate::ConnExt as _;
use crate::archive::writer::Position;
use crate::row::{Rows as _, row};
use crate::{ImportMember, Reader, Result, StoreError, export_items::ExportItems};
use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};
use std::ops::ControlFlow;

pub(crate) mod empty;
mod read;
pub use read::{AssetMatch, AttachmentResolution, AttachmentState};

pub const RULES: u32 = 1;

/// The meta key holding the archive position through which import
/// observations are projected. Observations of one commit become visible
/// together, so a position is a complete cursor.
/// The meta key holding the last inputs.db commit whose import observations
/// the import tables have taken in; a recompute of the `parse` group removes
/// it ([`crate::schema::groups`]).
pub(crate) const IMPORT_SCAN: &str = "import_observation_position";

#[derive(Debug, Clone)]
pub struct AssetSource {
    pub chain: i64,
    pub length: u64,
    pub version: String,
    pub blob: Option<polylogue_model::BlobHash>,
}

row! {
    struct AssetRevision {
        chain: i64,
        length: i64,
    }
    statements {
        const LATEST = "SELECT chain,length FROM inputs.revision WHERE input=?1 AND (?2 IS NULL OR commit_number<=?2) ORDER BY number DESC LIMIT 1";
    }
}

row! {
    struct AssetExtent {
        offset: i64,
        length: i64,
        blob: Vec<u8>,
        blob_offset: i64,
        size: Option<i64>,
    }
    statements {
        const OF_CHAIN = "SELECT e.chain_offset AS offset,e.length,e.blob,e.blob_offset,b.length AS size
            FROM inputs.extent e LEFT JOIN inputs.blob b ON b.hash=e.blob
            WHERE e.input=?1 AND e.chain=?2 AND (?3 IS NULL OR e.commit_number<=?3) ORDER BY e.chain_offset";
    }
}

row! {
    struct AssetSidecar {
        input: String,
        sidecar: String,
        version: Option<u32>,
        source_version: Option<String>,
    }
    statements {
        const WITH_REVISION = "SELECT DISTINCT m.input,m.sidecar,s.version,s.source_version FROM import_member m
            LEFT JOIN import_asset_sidecar s ON s.input=m.input AND s.sidecar=m.sidecar
            WHERE m.sidecar IS NOT NULL
              AND EXISTS(SELECT 1 FROM inputs.revision r WHERE r.input=m.input)
            ORDER BY m.input,m.sidecar";
    }
}

row! {
    struct ImportChange {
        import_id: String,
        commit_number: i64,
    }
    statements {
        const OF_SESSION = concat!("WITH ", crate::session_sql::session_names!(), ",
             stated(pk, id, origin) AS (SELECT DISTINCT i.pk, i.id, i.origin
                 FROM names JOIN session_parse r ON r.session_id=names.stated_id
                 JOIN input_key i ON i.pk=r.input_pk)
             SELECT DISTINCT im.import_id, coalesce(c.commit_number,0) AS commit_number
             FROM stated CROSS JOIN import_member im ON im.input=stated.id
             LEFT JOIN import_change c ON c.import_id=im.import_id
             UNION
             SELECT change.import_id,change.commit_number
             FROM stated CROSS JOIN inputs.container_member member ON member.input=stated.id
             JOIN import_change change ON change.import_id='container:'||lower(hex(member.container))
             WHERE stated.origin='ai-studio'
             UNION
             SELECT 'drive-attachment:'||side.input,max(observed.commit_number)
             FROM side_file side JOIN inputs.observation observed ON observed.input=side.input
             JOIN inputs.input body ON body.id=side.input AND body.origin='ai-studio-drive-attachment'
             WHERE side.session_id=?1 GROUP BY side.input
             ORDER BY import_id");
    }
}

row! {
    struct ImportObservation {
        id: String,
        input: String,
        origin: String,
        details_json: String,
    }
    statements {
        const BETWEEN = "SELECT o.id,o.input,i.origin,o.details_json FROM inputs.observation o
            JOIN inputs.input i ON i.id=o.input
            WHERE o.commit_number>?1 AND o.commit_number<=?2 AND (?3 IS NULL OR o.input=?3)
              AND o.details_json IS NOT NULL ORDER BY o.commit_number, o.id";
    }
}

/// The input's latest revision through `cut` (all of it when `None`), with a
/// fingerprint of its stored extents; `index` holds the import members.
fn asset_source(
    index: &Connection,
    conn: &Connection,
    input: &str,
    cut: Option<Position>,
) -> Result<Option<AssetSource>> {
    let through = cut.map(|position| position.inputs);
    let Some(AssetRevision { chain, length }) =
        conn.maybe(&AssetRevision::LATEST, params![input, through])?
    else {
        return Ok(None);
    };
    asset_on_chain(index, conn, input, chain, length, through)
}

fn asset_on_chain(
    index: &Connection,
    conn: &Connection,
    input: &str,
    chain: i64,
    length: i64,
    through: Option<u64>,
) -> Result<Option<AssetSource>> {
    let extents = &AssetExtent::OF_CHAIN;
    let length =
        u64::try_from(length).map_err(|_| crate::StoreError::stored(0, "negative asset length"))?;
    if length == 0 {
        return empty::source(index, conn, input, chain, None, None);
    }
    let mut hash = blake3::Hasher::new();
    hash.update(&chain.to_le_bytes());
    hash.update(&length.to_le_bytes());
    let mut end = 0u64;
    let mut count = 0;
    let mut blob = None;
    let _ = conn.each(extents, params![input, chain, through], |row| {
        let AssetExtent {
            offset,
            length: size,
            blob: bytes,
            blob_offset,
            size: blob_size,
        } = row;
        if offset < 0
            || size < 0
            || blob_offset < 0
            || offset as u64 != end
            || blob_size.is_none_or(|blob_size| {
                blob_size < 0
                    || blob_offset
                        .checked_add(size)
                        .is_none_or(|end| end > blob_size)
            })
        {
            return Err(StoreError::stored_data(
                "the asset's stored extents are incomplete",
            ));
        }
        let current = polylogue_model::BlobHash(
            bytes
                .try_into()
                .map_err(|_| crate::StoreError::stored(2, "invalid asset extent hash"))?,
        );
        count += 1;
        end = end
            .checked_add(size as u64)
            .ok_or_else(|| crate::StoreError::stored(1, "asset extent overflow"))?;
        hash.update(&offset.to_le_bytes());
        hash.update(&size.to_le_bytes());
        hash.update(&current.0);
        hash.update(&blob_offset.to_le_bytes());
        blob = if count == 1
            && offset == 0
            && blob_offset == 0
            && size as u64 == length
            && blob_size == Some(size)
        {
            Some(current)
        } else {
            None
        };
        Ok(ControlFlow::Continue(()))
    })?;
    if end != length || count == 0 {
        return Err(StoreError::stored_data(
            "the asset's stored extents are incomplete",
        ));
    }
    Ok(Some(AssetSource {
        chain,
        length,
        version: hash.finalize().to_hex().to_string(),
        blob,
    }))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ObservedMember {
    pub observation: String,
    pub input: String,
    /// The origin the member was stored under.
    pub origin: String,
    pub membership: ImportMember,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum AssetRow {
    Member {
        source: ObservedMember,
        source_id: Option<String>,
        sidecar: Option<String>,
    },
    Metadata {
        input: String,
        sidecar: String,
        ordinal: u64,
        source_id: String,
        name: Option<String>,
        media_type: Option<String>,
        size: Option<u64>,
        target: Option<polylogue_sources::origin::AssetTarget>,
    },
    Sidecar {
        input: String,
        sidecar: String,
        source_version: String,
        error: Option<String>,
    },
    ResetMetadata {
        input: String,
        sidecar: String,
    },
    Scan {
        through: i64,
    },
}

/// The attachment projection of one accepted import member.
pub enum ImportAssetState {
    Pending,
    Ready,
    Failed(String),
}

impl Reader<'_> {
    pub fn asset_source(&self, input: &str) -> Result<Option<AssetSource>> {
        asset_source(self.conn()?, self.conn()?, input, None)
    }
    /// Check the member in its receiving namespace and any sidecar read
    /// against the member's current stored bytes.
    pub fn import_asset_state(
        &self,
        input: &str,
        import_id: &str,
        member: &str,
        sidecar: Option<&str>,
    ) -> Result<ImportAssetState> {
        let conn = self.conn()?;
        let projected: bool = conn.scalar(
            "SELECT EXISTS(SELECT 1 FROM import_member
               WHERE input=?1 AND import_id=?2 AND member=?3 AND sidecar IS ?4)",
            params![input, import_id, member, sidecar],
        )?;
        if !projected {
            return Ok(ImportAssetState::Pending);
        }
        let Some(sidecar) = sidecar else {
            return Ok(ImportAssetState::Ready);
        };
        let Some(source) = asset_source(conn, conn, input, None)? else {
            return Ok(ImportAssetState::Pending);
        };
        let parsed: Option<Option<String>> = conn.scalar_optional(
            "SELECT error FROM import_asset_sidecar
             WHERE input=?1 AND sidecar=?2 AND version=?3 AND source_version=?4",
            params![input, sidecar, RULES, source.version],
        )?;
        Ok(match parsed {
            None => ImportAssetState::Pending,
            Some(None) => ImportAssetState::Ready,
            Some(Some(error)) => ImportAssetState::Failed(error),
        })
    }

    /// Only unseen import metadata is decoded. Content and observations
    /// remain separate: equal bytes can belong to several import members.
    pub fn unindexed_import_members(&self) -> Result<(Vec<ObservedMember>, Option<i64>)> {
        let conn = self.conn()?;
        let after: i64 = conn
            .scalar_optional(
                "SELECT CAST(value AS INTEGER) FROM meta WHERE key=?1",
                [IMPORT_SCAN],
            )?
            .unwrap_or(0);
        let mut out = Vec::new();
        let through = visit_import_members(conn, after, None, None, |member| {
            out.push(member);
            Ok(())
        })?;
        Ok((out, through))
    }

    /// The import members needed by a fresh index of this cut, regardless
    /// of what an older installed index has already taken in.
    pub fn import_members_through(
        &self,
        cut: Position,
    ) -> Result<(Vec<ObservedMember>, Option<i64>)> {
        let conn = self.conn()?;
        let mut out = Vec::new();
        let through = visit_import_members(conn, 0, None, Some(cut), |member| {
            out.push(member);
            Ok(())
        })?;
        Ok((out, through))
    }

    pub fn pending_asset_sidecars(&self) -> Result<Vec<(String, String, AssetSource)>> {
        pending_sidecars(self.conn()?, None)
    }
}

/// Reads the sidecars from the index being populated, and their bytes from
/// the archive at the same cut as that index.
pub(crate) fn pending_sidecars(
    conn: &Connection,
    cut: Option<Position>,
) -> Result<Vec<(String, String, AssetSource)>> {
    let mut pending = Vec::new();
    let _ = conn.each(&AssetSidecar::WITH_REVISION, [], |row| {
        let AssetSidecar {
            input,
            sidecar,
            version,
            source_version: recorded,
        } = row;
        let Some(source) = asset_source(conn, conn, &input, cut)? else {
            if cut.is_none() {
                return Err(StoreError::internal(
                    "a stored sidecar has no current revision",
                ));
            }
            return Ok(ControlFlow::Continue(()));
        };
        if version != Some(RULES) || recorded.as_deref() != Some(source.version.as_str()) {
            pending.push((input, sidecar, source));
        }
        Ok(ControlFlow::Continue(()))
    })?;
    Ok(pending)
}

impl Reader<'_> {
    /// Attachment presentation depends on every receiving namespace of the
    /// session's inputs (those whose parses state it, as its summary reads
    /// them), including newly ambiguous membership. It is read from those
    /// inputs, never from the session's messages, whose number it would grow
    /// with.
    pub fn session_attachment_version(
        &self,
        session: &polylogue_model::SessionId,
    ) -> Result<Option<polylogue_model::BlobHash>> {
        let conn = self.conn()?;
        let mut digest = blake3::Hasher::new();
        let mut any = false;
        let _ = conn.each(&ImportChange::OF_SESSION, [session.to_string()], |row| {
            any = true;
            digest.update(&(row.import_id.len() as u64).to_le_bytes());
            digest.update(row.import_id.as_bytes());
            digest.update(&row.commit_number.to_le_bytes());
            Ok(ControlFlow::Continue(()))
        })?;
        self.check()?;
        Ok(any.then(|| polylogue_model::BlobHash(*digest.finalize().as_bytes())))
    }
}

/// Visits the import members observed after commit `after` and through `cut`
/// (all when `None`), inside the caller's source snapshot.
fn visit_import_members(
    conn: &Connection,
    after: i64,
    input: Option<&str>,
    cut: Option<Position>,
    mut visit: impl FnMut(ObservedMember) -> Result<()>,
) -> Result<Option<i64>> {
    let through: i64 = match cut {
        Some(position) => conn.scalar(
            "SELECT COALESCE(max(commit_number),0) FROM inputs.observation WHERE commit_number<=?1",
            [position.inputs],
        )?,
        None => conn.scalar(
            "SELECT COALESCE(max(commit_number),0) FROM inputs.observation",
            [],
        )?,
    };
    let observations = &ImportObservation::BETWEEN;
    let _ = conn.each(observations, params![after, through, input], |row| {
        let ImportObservation {
            id: observation,
            input,
            origin,
            details_json: details,
        } = row;
        let details: serde_json::Value = serde_json::from_str(&details)?;
        if let Some(member) = details.get("import") {
            let mut membership: ImportMember = serde_json::from_value(member.clone())?;
            membership.format = details
                .get("import_format")
                .and_then(serde_json::Value::as_str)
                .map(str::to_owned);
            if !membership.is_valid() {
                return Err(StoreError::internal(
                    "unsupported or invalid import membership",
                ));
            }
            visit(ObservedMember {
                observation,
                input,
                origin,
                membership,
            })?;
        }
        Ok(ControlFlow::Continue(()))
    })?;
    Ok((through != after).then_some(through))
}

row! {
    struct StoredMember {
        import_id: String,
        input: String,
        member: String,
        source_id: Option<String>,
        sidecar: Option<String>,
    }
    statements {
        const OF_OBSERVATION = "SELECT import_id,input,member,source_id,sidecar FROM import_member WHERE observation=?1";
    }
}

/// The same member indexing is used by import refresh and confirmed replay.
pub(crate) fn project_member(
    conn: &Connection,
    source: &ObservedMember,
    source_id: Option<&str>,
    sidecar: Option<&str>,
) -> Result<()> {
    let previous = conn.maybe(&StoredMember::OF_OBSERVATION, [&source.observation])?;
    if let Some(StoredMember {
        import_id,
        input,
        member,
        source_id: known_id,
        sidecar: known_sidecar,
    }) = previous
    {
        if import_id != source.membership.import_id
            || input != source.input
            || member != source.membership.member
            || known_id
                .as_deref()
                .zip(source_id)
                .is_some_and(|(old, new)| old != new)
            || known_sidecar
                .as_deref()
                .zip(sidecar)
                .is_some_and(|(old, new)| old != new)
        {
            return Err(StoreError::internal(
                "conflicting identity or classification for one import member",
            ));
        }
        // A member seen again only changes when it learns an identity or a
        // sidecar it did not have; an identical re-import changes nothing.
        let learned = (known_id.is_none() && source_id.is_some())
            || (known_sidecar.is_none() && sidecar.is_some());
        if !learned {
            return Ok(());
        }
        conn.prepare_cached(
            "UPDATE import_member SET source_id=?2,sidecar=?3 WHERE observation=?1",
        )?
        .execute(params![
            source.observation,
            known_id.as_deref().or(source_id),
            known_sidecar.as_deref().or(sidecar)
        ])?;
    } else {
        conn.prepare_cached("INSERT INTO import_member VALUES (?1,?2,?3,?4,?5,?6)")?
            .execute(params![
                source.observation,
                source.membership.import_id,
                source.input,
                source.membership.member,
                source_id,
                sidecar
            ])?;
    }
    count_import_change(conn, &source.membership.import_id)
}

fn count_import_change(conn: &Connection, import_id: &str) -> Result<()> {
    conn.prepare_cached(
        "INSERT INTO import_change(import_id,commit_number) VALUES (?1,1)
         ON CONFLICT(import_id) DO UPDATE SET commit_number=commit_number+1",
    )?
    .execute([import_id])?;
    Ok(())
}

/// Asset metadata and sidecars are keyed by input; every import holding the
/// input sees the change.
fn count_input_change(conn: &Connection, input: &str) -> Result<()> {
    conn.prepare_cached(
        "INSERT INTO import_change(import_id,commit_number)
         SELECT DISTINCT import_id,1 FROM import_member WHERE input=?1
         ON CONFLICT(import_id) DO UPDATE SET commit_number=commit_number+1",
    )?
    .execute([input])?;
    Ok(())
}

struct MetadataRow<'a> {
    input: &'a str,
    sidecar: &'a str,
    ordinal: i64,
    source_id: &'a str,
    name: Option<&'a str>,
    media_type: Option<&'a str>,
    size: Option<String>,
    target: Option<polylogue_sources::origin::AssetTarget>,
}

/// Stores one asset metadata row; true only when the stored row changed.
fn put_metadata(conn: &Connection, row: &MetadataRow<'_>) -> Result<bool> {
    let changed = conn.execute(
        "INSERT INTO import_asset_metadata VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9)
         ON CONFLICT(input,sidecar,position) DO UPDATE SET
           source_id=excluded.source_id,name=excluded.name,
           media_type=excluded.media_type,size=excluded.size,
           container=excluded.container,blob=excluded.blob
         WHERE (source_id,name,media_type,size,container,blob)
           IS NOT (excluded.source_id,excluded.name,excluded.media_type,excluded.size,excluded.container,excluded.blob)",
        params![
            row.input,
            row.sidecar,
            row.ordinal,
            row.source_id,
            row.name,
            row.media_type,
            row.size,
            row.target.as_ref().map(|target| target.container.0.as_slice()),
            row.target.as_ref().map(|target| target.blob.0.as_slice()),
        ],
    )?;
    Ok(changed > 0)
}

/// Stores one sidecar's parse outcome; true only when it changed.
fn put_sidecar(
    conn: &Connection,
    input: &str,
    sidecar: &str,
    recorded: &str,
    error: Option<&str>,
) -> Result<bool> {
    let changed = conn.execute(
        "INSERT INTO import_asset_sidecar VALUES (?1,?2,?3,?4,?5)
         ON CONFLICT(input,sidecar) DO UPDATE SET
           version=excluded.version,source_version=excluded.source_version,
           error=excluded.error
         WHERE (version,source_version,error)
           IS NOT (excluded.version,excluded.source_version,excluded.error)",
        params![input, sidecar, RULES, recorded, error],
    )?;
    Ok(changed > 0)
}

/// Removes a sidecar's metadata rows; true only when there were any.
fn reset_metadata(conn: &Connection, input: &str, sidecar: &str) -> Result<bool> {
    let removed = conn.execute(
        "DELETE FROM import_asset_metadata WHERE input=?1 AND sidecar=?2",
        params![input, sidecar],
    )?;
    Ok(removed > 0)
}

/// Installs staged asset rows; `cut` bounds the archive revisions a sidecar
/// is checked against (a private rebuild's position), `None` reads them all.
pub(crate) fn install(
    conn: &mut Connection,
    archive: &Connection,
    mut staged: ExportItems,
    cut: Option<Position>,
) -> Result<()> {
    crate::fault::check("assets.install", "")?;
    let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
    let mut changed_containers = std::collections::BTreeSet::new();
    while let Some(item) = staged.next_item()? {
        match serde_json::from_reader(item.reader)? {
            AssetRow::Member {
                source,
                source_id,
                sidecar,
            } => {
                project_member(&tx, &source, source_id.as_deref(), sidecar.as_deref())?;
            }
            AssetRow::Metadata {
                input,
                sidecar,
                ordinal,
                source_id,
                name,
                media_type,
                size,
                target,
            } => {
                let ordinal = crate::to_i64(ordinal, "too many asset metadata entries")?;
                let row = MetadataRow {
                    input: &input,
                    sidecar: &sidecar,
                    ordinal,
                    source_id: &source_id,
                    name: name.as_deref(),
                    media_type: media_type.as_deref(),
                    size: size.map(|n| n.to_string()),
                    target,
                };
                let changed = put_metadata(&tx, &row)?;
                if changed {
                    count_input_change(&tx, &input)?;
                    if let Some(target) = target {
                        changed_containers.insert(target.container.0.to_vec());
                    }
                }
            }
            AssetRow::Sidecar {
                input,
                sidecar,
                source_version: recorded,
                error,
            } => {
                if asset_source(&tx, archive, &input, cut)?
                    .as_ref()
                    .map(|source| source.version.as_str())
                    != Some(recorded.as_str())
                {
                    return Err(StoreError::internal(
                        "asset sidecar changed while it was parsed",
                    ));
                }
                let changed = put_sidecar(&tx, &input, &sidecar, &recorded, error.as_deref())?;
                if changed {
                    count_input_change(&tx, &input)?;
                }
            }
            AssetRow::ResetMetadata { input, sidecar } => {
                let mut containers = tx.prepare_cached(
                    "SELECT DISTINCT container FROM import_asset_metadata
                     WHERE input=?1 AND sidecar=?2 AND container IS NOT NULL",
                )?;
                for container in containers.query_map(params![input, sidecar], |row| row.get(0))? {
                    changed_containers.insert(container?);
                }
                if reset_metadata(&tx, &input, &sidecar)? {
                    count_input_change(&tx, &input)?;
                }
            }
            AssetRow::Scan { through } => {
                tx.execute(
                    "INSERT OR REPLACE INTO meta VALUES (?1,?2)",
                    params![IMPORT_SCAN, through.to_string()],
                )?;
            }
        }
    }
    for container in &changed_containers {
        count_import_change(&tx, &format!("container:{}", hex::encode(container)))?;
    }
    tx.commit()?;
    Ok(())
}

#[cfg(test)]
pub(crate) fn declared_rows(check: &mut crate::row::Check<'_>) {
    check.row::<AssetRevision>();
    check.row::<AssetExtent>();
    check.row::<AssetSidecar>();
    check.row::<ImportChange>();
    check.row::<ImportObservation>();
    check.row::<StoredMember>();
}

#[cfg(test)]
mod tests;
