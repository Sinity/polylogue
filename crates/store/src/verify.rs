//! The on-demand check of stored bytes (`polylogue status --verify`). It reads every
//! committed blob and checks its encoded bytes against the committed digest
//! and, for a plain blob, its decoded bytes against its name (a sealed
//! blob is checked by digest alone: the check holds no key), checks every extent against the
//! blob it cites and every revision against its chain's extents, and runs
//! SQLite's own check on each database. [`verify_index`] checks the index
//! and its full-text files alone. It changes nothing: what it finds is reported, and
//! recovery is a restore from backup.
//!
//! With a manifest it also reads every revision's bytes through its chain
//! and writes one line per revision, `input<TAB>number<TAB>length<TAB>blake3`,
//! ordered by input and number, so that a manifest computed independently
//! from another copy of the same inputs can be compared byte for byte.

mod recovery;
pub use recovery::{Recovery, restored, restored_manifest};

use crate::ConnExt as _;
use crate::row::{Rows as _, Statement, row};
use crate::{ReadPool, Result, StoreError};
use rusqlite::params;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::io::{Read, Write};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

/// Blobs read per catalog query; the reader is released between batches so
/// a long check pins no snapshot.
const BLOB_BATCH: i64 = 256;
/// Inputs listed per query when writing a manifest.
const INPUT_BATCH: i64 = 256;

row! {
    struct OriginCount {
        origin: String,
        inputs: i64,
        revisions: i64,
        revision_bytes: i64,
    }
    statements {
        const ALL = "SELECT i.origin, count(DISTINCT i.id) AS inputs,
            count(r.number) AS revisions, coalesce(sum(r.length), 0) AS revision_bytes
            FROM inputs.input i LEFT JOIN inputs.revision r ON r.input = i.id
            GROUP BY i.origin ORDER BY i.origin";
    }
}

row! {
    struct CountByClass {
        class: String,
        count: i64,
    }
    statements {
        const OBSERVATIONS = "SELECT kind AS class, count(*) AS count FROM inputs.observation
            GROUP BY kind ORDER BY kind";
        const REVISIONS = "SELECT kind AS class, count(*) AS count FROM inputs.revision
            GROUP BY kind ORDER BY kind";
    }
}

row! {
    struct ProblemRow {
        subject: String,
        detail: String,
    }
    statements {
        const EXTENTS_WITHOUT_BLOBS = "SELECT e.input || '/' || e.chain || '@' || e.chain_offset AS subject, 'blob ' || lower(hex(e.blob)) AS detail
         FROM inputs.extent e
         WHERE NOT EXISTS (SELECT 1 FROM inputs.blob b WHERE b.hash = e.blob)
         ORDER BY e.input, e.chain, e.chain_offset";
        const BODIES_MISSING = "WITH named(owner, input_pk, chain, hash) AS (
             SELECT 'message:' || m.id, p.input_pk, p.chain, b.blob_hash
             FROM block b JOIN message m ON m.pk = b.message_pk
             JOIN message_parse p ON p.pk = m.statement_pk
             WHERE b.blob_hash IS NOT NULL
             UNION ALL
             SELECT 'document:' || d.id, d.input_pk, d.source_chain, b.blob_hash
             FROM document_block b JOIN document d ON d.pk = b.document_pk
             WHERE b.blob_hash IS NOT NULL)
         SELECT DISTINCT named.owner AS subject,
                'body ' || lower(hex(named.hash)) || ' named by ' || i.id || '/' || named.chain AS detail
         FROM named JOIN input_key i ON i.pk = named.input_pk
         WHERE NOT EXISTS (SELECT 1 FROM inputs.blob b WHERE b.hash = named.hash)
           AND lower(hex(named.hash)) NOT IN (
             SELECT record ->> '$.hash' FROM inputs.pack_record
             WHERE kind = 'external' AND record ->> '$.hash' IS NOT NULL)
         ORDER BY subject, detail";
        const EXTENTS_OUTSIDE_BLOBS = "SELECT e.input || '/' || e.chain || '@' || e.chain_offset AS subject,
                'bytes ' || e.blob_offset || '..' || (e.blob_offset + e.length)
                || ' of a blob of ' || b.length AS detail
         FROM inputs.extent e JOIN inputs.blob b ON b.hash = e.blob
         WHERE e.length <= 0 OR e.chain_offset < 0 OR e.blob_offset < 0
            OR e.blob_offset + e.length > b.length
         ORDER BY e.input, e.chain, e.chain_offset";
        const EXTENT_GAPS = "SELECT g.input || '/' || g.chain || '@' || g.start AS subject,
                CASE WHEN g.start > g.previous_end THEN 'gap after ' ELSE 'overlap with bytes before ' END
                || g.previous_end AS detail
         FROM (SELECT x.input AS input, x.chain AS chain, x.chain_offset AS start,
                      lag(x.chain_offset + x.length, 1, 0)
                        OVER (PARTITION BY x.input, x.chain ORDER BY x.chain_offset) AS previous_end
               FROM inputs.extent x) g
         WHERE g.start != g.previous_end
         ORDER BY g.input, g.chain, g.start";
        const LOST_INPUTS = "SELECT o.id AS subject, 'observation without its revision' AS detail
         FROM inputs.observation o
         WHERE NOT EXISTS (SELECT 1 FROM inputs.revision r
             WHERE r.input=o.input AND r.number=coalesce(o.revision, o.chain))
         UNION ALL
         SELECT r.input || '#' || r.number, 'revision without its chain'
         FROM inputs.revision r
         WHERE NOT EXISTS (SELECT 1 FROM inputs.chain c WHERE c.input=r.input AND c.number=r.chain)
         UNION ALL
         -- `member_count` is the file's own count. An import records the
         -- members it read, which can be fewer.
         SELECT lower(hex(c.hash)), 'members the container cannot have, or none'
         FROM inputs.container c LEFT JOIN inputs.container_member m ON m.container=c.hash
         GROUP BY c.hash
         HAVING (count(m.position) = 0 AND c.member_count > 0) OR count(m.position) > c.member_count
             OR min(m.position) < 0 OR max(m.position) >= c.member_count
         ORDER BY subject";
        const UNCOVERED_REVISIONS = "WITH coverage AS (
            SELECT input, chain, max(chain_offset + length) AS end_offset FROM inputs.extent GROUP BY input, chain
         )
         SELECT r.input || '#' || r.number AS subject,
                'length ' || r.length || ', extents of chain ' || r.chain || ' cover '
                || coalesce(c.end_offset, 0) AS detail
         FROM inputs.revision r LEFT JOIN coverage c ON c.input = r.input AND c.chain = r.chain
         WHERE r.length < 0 OR r.length > coalesce(c.end_offset, 0)
         ORDER BY r.input, r.number";
    }
}

row! {
    struct DatabaseFile {
        seq: i64,
        name: String,
        file: String,
    }
    statements {
        const ALL = "PRAGMA database_list";
    }
}

row! {
    struct QuickCheck {
        quick_check: String,
    }
    statements {
        const MAIN = "PRAGMA \"main\".quick_check";
    }
}

row! {
    struct BlobRow {
        rowid: i64,
        hash: Vec<u8>,
        size: i64,
        stored_size: i64,
        storage: Vec<u8>,
    }
    statements {
        const BATCH = "SELECT rowid, hash, length AS size, stored_length AS stored_size,
            location AS storage FROM inputs.blob
            WHERE rowid BETWEEN ?1 AND ?2 ORDER BY rowid LIMIT ?3";
    }
}

row! {
    struct ManifestInput {
        id: String,
    }
    statements {
        const BATCH = "SELECT id FROM inputs.input WHERE id > ?1 ORDER BY id LIMIT ?2";
    }
}

row! {
    struct ManifestRevision {
        chain: i64,
        number: i64,
        length: i64,
    }
    statements {
        const OF_INPUT = "SELECT chain, number, length FROM inputs.revision
            WHERE input = ?1 ORDER BY chain, length, number";
    }
}

#[cfg(test)]
pub(crate) fn declared_rows(check: &mut crate::row::Check<'_>) {
    check.row::<OriginCount>();
    check.row::<CountByClass>();
    check.row::<ProblemRow>();
    check.row::<DatabaseFile>();
    check.row::<QuickCheck>();
    check.row::<BlobRow>();
    check.row::<ManifestInput>();
    check.row::<ManifestRevision>();
}

/// What one verification found.
#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct Verification {
    /// Absent for an index-only check.
    pub recovery: Option<Recovery>,
    /// Row counts in one consistent read, taken before the bytes are read.
    pub counts: Counts,
    /// Elapsed milliseconds including waits for foreground work.
    #[serde(default)]
    pub timings: VerificationTimings,
    /// Inputs, revisions and revision bytes per input format.
    pub formats: Vec<FormatCount>,
    /// Observations per class (`first`, `appended`, `rewritten`, `deleted`, …).
    pub observation_classes: Vec<ClassCount>,
    /// Revisions per way they were produced (`first`, `appended`, `imported`, …).
    pub revision_kinds: Vec<ClassCount>,
    pub blobs: BlobCheck,
    /// SQLite's `quick_check` of each database the archive holds.
    pub databases: Vec<DatabaseCheck>,
    /// Present when a manifest was written.
    pub manifest: Option<ManifestSummary>,
    /// Everything that does not match, in the order found.
    pub problems: Vec<Problem>,
}

#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct VerificationTimings {
    pub rows_ms: u64,
    pub databases_ms: u64,
    pub blobs_ms: u64,
    pub manifest_ms: Option<u64>,
}

fn elapsed_ms(start: Instant) -> u64 {
    start.elapsed().as_millis().try_into().unwrap_or(u64::MAX)
}

#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct Counts {
    pub inputs: u64,
    pub revisions: u64,
    /// Revisions appended with only the end of the bytes before them
    /// compared with the file, that no later whole comparison confirmed.
    #[serde(default)]
    pub end_only_revisions: u64,
    pub extents: u64,
    pub observations: u64,
    pub blobs: u64,
    /// Decoded bytes of every blob in the catalog.
    pub blob_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct FormatCount {
    pub format: String,
    pub inputs: u64,
    pub revisions: u64,
    /// The sum of the revisions' lengths.
    pub revision_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ClassCount {
    pub class: String,
    pub count: u64,
}

#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct BlobCheck {
    /// Blobs whose bytes were read and checked.
    pub checked: u64,
    /// Their decoded bytes.
    pub bytes: u64,
    /// Their bytes as stored in the segment log.
    pub stored_bytes: u64,
    /// Blobs with a problem.
    pub mismatched: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct DatabaseCheck {
    /// The schema name on the reader: `main` is the index, `search_N` its
    /// full-text files, `inputs`, `authored` and `queries` the archive
    /// files; `vectors` is `vectors.db`, checked on a connection of its own.
    pub schema: String,
    pub file: String,
    /// `["ok"]`, or SQLite's messages.
    pub result: Vec<String>,
    #[serde(default)]
    pub elapsed_ms: u64,
}

#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ManifestSummary {
    pub revisions: u64,
    /// Bytes read to hash them: each chain is read once, to its longest revision.
    pub bytes_read: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct Problem {
    pub kind: ProblemKind,
    /// What it concerns: a blob hash, `input/chain@offset` or `input#number`,
    /// a counter or a database.
    pub subject: String,
    pub detail: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ProblemKind {
    /// An imported pack, parent, referenced record or original is missing.
    Incomplete,
    /// An old durable row is absent or has changed after a restart.
    Lost,
    /// A file or row belongs to another cut or has invalid contents.
    InvalidRecord,
    /// Stored bytes differ from the committed digest or the blob's name, or
    /// cannot be read.
    BlobBytes,
    /// The catalog's sizes differ from the blob's stored descriptor.
    BlobCatalog,
    /// An extent cites a blob the catalog does not hold.
    ExtentWithoutBlob,
    /// An extent's range lies outside its blob.
    ExtentOutsideBlob,
    /// A chain's extents leave a gap or overlap.
    ExtentGap,
    /// A revision is longer than its chain's extents cover.
    RevisionUncovered,
    /// A revision's bytes could not be read while writing the manifest.
    RevisionUnreadable,
    /// A shown message or document names a body that is neither stored nor
    /// recorded as kept elsewhere. Files inside tool results are not looked
    /// at.
    BodyMissing,
    /// SQLite's `quick_check` reported something.
    Database,
    /// An archive file's tables, indexes, views or triggers differ from the
    /// declared schema of the format it records.
    Schema,
}

impl Verification {
    fn problem(
        &mut self,
        kind: ProblemKind,
        subject: impl Into<String>,
        detail: impl Into<String>,
    ) {
        self.problems.push(Problem {
            kind,
            subject: subject.into(),
            detail: detail.into(),
        });
    }
}

/// Waits for foreground work and stops on cancellation. Its argument ends
/// any chain read transaction the check holds; it runs only when the wait
/// will block, so reads that need not wait keep their transaction.
pub type PaceFn<'a> = dyn FnMut(&dyn Fn()) -> Result<()> + 'a;

/// The check of the index alone: SQLite's `quick_check` of `index/index.db`
/// and its full-text files, reading no stored byte. The archive files and
/// segments are left out; `status --verify --index` runs it.
pub fn verify_index(pool: &ReadPool, pace: &mut PaceFn<'_>) -> Result<Verification> {
    let mut found = Verification::default();
    let started = Instant::now();
    pace(&|| ())?;
    databases(pool, &mut found, true)?;
    found.timings.databases_ms = elapsed_ms(started);
    Ok(found)
}

/// Runs the whole check. `pace` is called before each blob, between the
/// frames of a large blob, and before each chain and each read of a chain
/// while writing a manifest, holding no reader: the daemon
/// waits there for foreground work and stops on cancellation. A manifest,
/// when given, receives one line per revision.
pub fn verify(
    pool: &ReadPool,
    blobs: &Arc<crate::blobs::Blobs>,
    manifest: Option<&mut dyn Write>,
    pace: &mut PaceFn<'_>,
) -> Result<Verification> {
    let mut found = Verification::default();
    let rows_started = Instant::now();
    let (last_blob, required) = {
        let _checking: crate::activity::ActivityGuard =
            crate::activity::doing("checking archive rows");
        pace(&|| ())?;
        let reader = pool.reader()?;
        let conn = reader.conn()?;
        for ProblemRow { subject, detail } in conn.all(&ProblemRow::BODIES_MISSING, [])? {
            found.problem(ProblemKind::BodyMissing, subject, detail);
        }
        rows(conn, &reader.archive().paths, &mut found)?
    };
    found.timings.rows_ms = elapsed_ms(rows_started);
    crate::log!(
        info,
        "verified archive rows in {} ms",
        found.timings.rows_ms
    );
    let pages_started = Instant::now();
    pace(&|| ())?;
    databases(pool, &mut found, false)?;
    found.timings.databases_ms = elapsed_ms(pages_started);
    let blobs_started = Instant::now();
    blob_bytes(blobs.root(), last_blob, &mut found, pace, |first, last| {
        pool.reader()?
            .conn()?
            .all(&BlobRow::BATCH, params![first, last, BLOB_BATCH])
    })?;
    found.timings.blobs_ms = elapsed_ms(blobs_started);
    crate::log!(
        info,
        "verified {} blobs ({} stored bytes) in {} ms",
        found.blobs.checked,
        found.blobs.stored_bytes,
        found.timings.blobs_ms
    );
    if let Some(out) = manifest {
        let started = Instant::now();
        found.manifest = Some(write_manifest(
            &ManifestSource::Serving(pool),
            blobs,
            out,
            &mut found,
            pace,
        )?);
        let ms = elapsed_ms(started);
        found.timings.manifest_ms = Some(ms);
        crate::log!(info, "hashed archive revision manifest in {ms} ms");
    }
    found.finish(&required);
    Ok(found)
}

/// A stored count; a negative value cannot be one, and every check that could
/// meet one (blob sizes, revision lengths) reports it as a problem.
fn count(n: i64) -> u64 {
    u64::try_from(n).unwrap_or(0)
}

/// Counts, per-class counts, counters and extent structure, in one read.
fn rows(
    conn: &rusqlite::Connection,
    paths: &crate::paths::HomePaths,
    found: &mut Verification,
) -> Result<(Option<i64>, std::collections::BTreeMap<String, u64>)> {
    let required = recovery::records(conn, paths, found)?;
    let one = |sql: &str| -> Result<i64> { conn.scalar(sql, []) };
    found.counts = Counts {
        inputs: count(one("SELECT count(*) FROM inputs.input")?),
        revisions: count(one("SELECT count(*) FROM inputs.revision")?),
        end_only_revisions: count(one(
            "SELECT count(*) FROM inputs.revision r WHERE r.compared_length < r.length AND r.agreed IS NULL
             AND NOT EXISTS (SELECT 1 FROM inputs.revision l
                 WHERE l.input = r.input AND l.chain = r.chain AND l.number > r.number
                   AND (l.agreed = 1 OR coalesce(l.compared_length, l.length) >= r.length))",
        )?),
        extents: count(one("SELECT count(*) FROM inputs.extent")?),
        observations: count(one("SELECT count(*) FROM inputs.observation")?),
        blobs: count(one("SELECT count(*) FROM inputs.blob")?),
        blob_bytes: count(one("SELECT coalesce(sum(length), 0) FROM inputs.blob")?),
    };
    found.formats = conn
        .all(&OriginCount::ALL, [])?
        .into_iter()
        .map(|row| FormatCount {
            format: row.origin,
            inputs: count(row.inputs),
            revisions: count(row.revisions),
            revision_bytes: count(row.revision_bytes),
        })
        .collect();
    let classes = |statement: &Statement<CountByClass>| -> Result<Vec<ClassCount>> {
        Ok(conn
            .all(statement, [])?
            .into_iter()
            .map(|row| ClassCount {
                class: row.class,
                count: count(row.count),
            })
            .collect())
    };
    found.observation_classes = classes(&CountByClass::OBSERVATIONS)?;
    found.revision_kinds = classes(&CountByClass::REVISIONS)?;

    for (kind, statement) in [
        (
            ProblemKind::ExtentWithoutBlob,
            &ProblemRow::EXTENTS_WITHOUT_BLOBS,
        ),
        (
            ProblemKind::ExtentOutsideBlob,
            &ProblemRow::EXTENTS_OUTSIDE_BLOBS,
        ),
        (ProblemKind::ExtentGap, &ProblemRow::EXTENT_GAPS),
        (ProblemKind::Incomplete, &ProblemRow::LOST_INPUTS),
        (
            ProblemKind::RevisionUncovered,
            &ProblemRow::UNCOVERED_REVISIONS,
        ),
    ] {
        for ProblemRow { subject, detail } in conn.all(statement, [])? {
            found.problem(kind, subject, detail);
        }
    }
    Ok((
        conn.scalar("SELECT max(rowid) FROM inputs.blob", [])?,
        required,
    ))
}

/// SQLite's `quick_check` of every database a reader attaches but the
/// temporary one (the index, its full-text files and the archive files), and
/// of `vectors.db`, which holds paid vectors and is not attached to readers.
/// `index_only` checks the index and its full-text files alone.
fn databases(pool: &ReadPool, found: &mut Verification, index_only: bool) -> Result<()> {
    let paths = {
        let reader = pool.verification_reader()?;
        let conn = reader.conn()?;
        for DatabaseFile {
            name: schema, file, ..
        } in conn.all(&DatabaseFile::ALL, [])?
        {
            let archive_file = crate::source::ArchiveSchema::ALL
                .iter()
                .any(|archive| archive.name() == schema);
            if schema == "temp"
                || (index_only && archive_file)
                || !schema
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || c == '_')
            {
                continue;
            }
            quick_check(conn, &schema, schema.clone(), file, found)?;
        }
        if let Some(prose) = crate::search::files::prose(conn)? {
            prose_checksums(&prose, found)?;
        }
        if !index_only {
            for file in crate::schema::ARCHIVE_FILES {
                let attached: bool = conn.scalar(
                    "SELECT EXISTS(SELECT 1 FROM pragma_database_list WHERE name = ?1)",
                    [file.schema.name()],
                )?;
                if attached {
                    schema_check(conn, file, found)?;
                }
            }
        }
        reader.archive().paths.clone()
    };
    let vectors = paths.vectors_db();
    if !index_only {
        let conn = rusqlite::Connection::open_with_flags(
            &vectors,
            rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY | rusqlite::OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )?;
        conn.busy_timeout(crate::archive::BUSY_TIMEOUT)?;
        quick_check(
            &conn,
            "main",
            "vectors".to_owned(),
            vectors.display().to_string(),
            found,
        )?;
        let attached = rusqlite::Connection::open_in_memory()?;
        crate::source::attach(&attached, &paths, &[crate::source::ArchiveSchema::Vectors])?;
        schema_check(&attached, &crate::schema::VECTORS, found)?;
        if found.databases.last().is_some_and(|db| db.result == ["ok"]) {
            attached.execute_batch("BEGIN")?;
            recovery::vectors(&attached, found)?;
        }
    }
    Ok(())
}

/// The checksums of the prose index's files.
fn prose_checksums(prose: &crate::search::prose::Prose, found: &mut Verification) -> Result<()> {
    let _checking: crate::activity::ActivityGuard =
        crate::activity::doing_on("checking database pages", "prose");
    let started = Instant::now();
    let damaged = prose.damaged()?;
    let file = crate::search::prose::DIRECTORY.to_owned();
    let result = if damaged.is_empty() {
        vec!["ok".to_owned()]
    } else {
        let detail = format!("wrong checksum: {}", damaged.join(", "));
        found.problem(ProblemKind::Database, &file, detail.clone());
        vec![detail]
    };
    found.databases.push(DatabaseCheck {
        elapsed_ms: elapsed_ms(started),
        schema: file.clone(),
        file,
        result,
    });
    Ok(())
}

/// The structural check of one attached archive file against its declared
/// formats ([`crate::schema::archive_file::check`]).
fn schema_check(
    conn: &rusqlite::Connection,
    file: &crate::schema::ArchiveFile,
    found: &mut Verification,
) -> Result<()> {
    let _checking: crate::activity::ActivityGuard =
        crate::activity::doing_on("checking archive file schema", file.schema.name());
    if let Some(difference) = crate::schema::archive_file::check(conn, file)? {
        found.problem(
            ProblemKind::Schema,
            format!("{}.db", file.schema.name()),
            difference,
        );
    }
    Ok(())
}

/// The `quick_check` of `conn`'s database `attached`, reported under
/// `schema` and `file`. Pages SQLite cannot read are that database's problem.
fn quick_check(
    conn: &rusqlite::Connection,
    attached: &str,
    schema: String,
    file: String,
    found: &mut Verification,
) -> Result<()> {
    let _checking: crate::activity::ActivityGuard =
        crate::activity::doing_on("checking database pages", schema.clone());
    let started = Instant::now();
    let built;
    let statement = if attached == "main" {
        &QuickCheck::MAIN
    } else {
        built = Statement::built(format!("PRAGMA \"{attached}\".quick_check"));
        &built
    };
    let result: Vec<String> = match conn.all(statement, []) {
        Ok(rows) => rows.into_iter().map(|row| row.quick_check).collect(),
        Err(StoreError::Sqlite(error))
            if matches!(
                error.sqlite_error_code(),
                Some(rusqlite::ErrorCode::DatabaseCorrupt | rusqlite::ErrorCode::NotADatabase)
            ) =>
        {
            vec![error.to_string()]
        }
        Err(error) => return Err(error),
    };
    if result != ["ok"] {
        found.problem(ProblemKind::Database, &file, result.join("; "));
    }
    let elapsed_ms = elapsed_ms(started);
    crate::log!(info, "checked {schema} database pages in {elapsed_ms} ms");
    found.databases.push(DatabaseCheck {
        elapsed_ms,
        schema,
        file,
        result,
    });
    Ok(())
}

/// Reads the initial catalog in append order, sorting each page by segment and
/// offset so each segment is read forward. Checks each stored
/// descriptor against the catalog's sizes, its encoded bytes against the
/// committed digest and, for a plain blob, its decoded bytes against its name.
fn blob_bytes(
    root: &Path,
    last_blob: Option<i64>,
    found: &mut Verification,
    pace: &mut PaceFn<'_>,
    mut read: impl FnMut(i64, i64) -> Result<Vec<BlobRow>>,
) -> Result<()> {
    let _checking: crate::activity::ActivityGuard =
        crate::activity::doing("checking archive blobs");
    let segments = hashed_blobs::Reader::new(root);
    let Some(last_blob) = last_blob else {
        return Ok(());
    };
    let mut first = i64::MIN;
    loop {
        let batch = read(first, last_blob)?;
        let Some(last) = batch.last() else {
            return Ok(());
        };
        let last_rowid = last.rowid;
        let mut extents = Vec::with_capacity(batch.len());
        for BlobRow {
            hash,
            size,
            stored_size,
            storage,
            ..
        } in batch
        {
            pace(&|| ())?;
            found.blobs.checked += 1;
            let extent = match hashed_blobs::Extent::decode(&storage) {
                Ok(extent) => extent,
                Err(error) => {
                    found.blobs.mismatched += 1;
                    found.problem(
                        ProblemKind::BlobCatalog,
                        hex::encode(&hash),
                        format!("descriptor: {error}"),
                    );
                    continue;
                }
            };
            found.blobs.bytes += extent.decoded_len;
            found.blobs.stored_bytes += extent.len;
            if extent.hash.0.as_slice() != hash.as_slice()
                || u64::try_from(size).ok() != Some(extent.decoded_len)
                || u64::try_from(stored_size).ok() != Some(extent.len)
            {
                found.blobs.mismatched += 1;
                found.problem(
                    ProblemKind::BlobCatalog,
                    hex::encode(&hash),
                    format!(
                        "catalog size {size} stored {stored_size}; descriptor size {} stored {}",
                        extent.decoded_len, extent.len
                    ),
                );
                continue;
            }
            if let Some(recovery) = &found.recovery
                && !recovery.segments.get(&extent.segment).is_some_and(|end| {
                    extent
                        .offset
                        .checked_add(extent.len)
                        .is_some_and(|limit| limit <= *end)
                })
            {
                found.blobs.mismatched += 1;
                found.problem(
                    ProblemKind::BlobCatalog,
                    hex::encode(&hash),
                    "outside the committed segment",
                );
                continue;
            }
            extents.push(extent);
        }
        extents.sort_unstable_by(|a, b| (&a.segment, a.offset).cmp(&(&b.segment, b.offset)));
        let mut stopped = None;
        let scanned = segments.scan_checked(&extents, || {
            pace(&|| ()).map_err(|error| {
                stopped = Some(error);
                hashed_blobs::Error::Refused("verification stopped".into())
            })
        });
        if let Some(error) = stopped {
            return Err(error);
        }
        for mismatch in scanned? {
            found.blobs.mismatched += 1;
            found.problem(
                ProblemKind::BlobBytes,
                hex::encode(mismatch.extent.hash.0),
                mismatch.error,
            );
        }
        crate::activity::progressed();
        if last_rowid == last_blob {
            return Ok(());
        }
        first = last_rowid + 1;
    }
}

/// Live checks release each reader before pacing. A stopped archive has
/// one read-only transaction and needs no index or reader pool.
enum ManifestSource<'a> {
    Serving(&'a ReadPool),
    Stopped(&'a rusqlite::Connection, &'a crate::paths::HomePaths),
}

impl ManifestSource<'_> {
    fn read<T>(
        &self,
        read: impl FnOnce(&rusqlite::Connection, &crate::paths::HomePaths) -> Result<T>,
    ) -> Result<T> {
        match self {
            Self::Serving(pool) => {
                let reader = pool.reader()?;
                read(reader.conn()?, reader.archive().paths())
            }
            Self::Stopped(conn, paths) => read(conn, paths),
        }
    }
}

/// Hashes every revision from its chain's bytes, each chain read once.
fn write_manifest(
    source: &ManifestSource<'_>,
    blobs: &Arc<crate::blobs::Blobs>,
    out: &mut dyn Write,
    found: &mut Verification,
    pace: &mut PaceFn<'_>,
) -> Result<ManifestSummary> {
    let _hashing: crate::activity::ActivityGuard =
        crate::activity::doing("hashing archive revisions");
    let mut summary = ManifestSummary::default();
    let mut after = String::new();
    loop {
        let inputs =
            source.read(|conn, _| conn.all(&ManifestInput::BATCH, params![after, INPUT_BATCH]))?;
        let Some(last) = inputs.last() else {
            out.flush()?;
            return Ok(summary);
        };
        after = last.id.clone();
        for ManifestInput { id: input } in inputs {
            pace(&|| ())?;
            let mut lines = input_revisions(source, blobs, &input, &mut summary, found, pace)?;
            lines.sort_by_key(|line| line.0);
            for (number, length, hash) in lines {
                writeln!(out, "{input}\t{number}\t{length}\t{hash}")?;
                summary.revisions += 1;
            }
            crate::activity::progressed();
        }
    }
}

/// A chain, its revisions as `(number, length)`, and its stored extents.
type ChainRevisions = (i64, Vec<(i64, u64)>, Option<crate::blobs::StoredChain>);

/// One input's revisions as `(number, length, blake3)`; revisions whose
/// bytes cannot be read are reported as problems and left out.
fn input_revisions(
    source: &ManifestSource<'_>,
    blobs: &Arc<crate::blobs::Blobs>,
    input: &str,
    summary: &mut ManifestSummary,
    found: &mut Verification,
    pace: &mut PaceFn<'_>,
) -> Result<Vec<(i64, u64, String)>> {
    // Each chain's revisions, shortest first, and its extents checked
    // under one read; the bytes are read after the reader is released, each
    // chain in its own read transaction that it ends before waiting.
    let mut chains: Vec<ChainRevisions> = Vec::new();
    source.read(|conn, paths| {
        for ManifestRevision {
            chain,
            number,
            length,
        } in conn.all(&ManifestRevision::OF_INPUT, [input])?
        {
            let length = count(length);
            match chains.last_mut() {
                Some((current, members, _)) if *current == chain => members.push((number, length)),
                _ => chains.push((chain, vec![(number, length)], None)),
            }
        }
        for (chain, members, stored) in &mut chains {
            let longest = members.last().map_or(0, |member| member.1);
            match crate::blobs::StoredChain::checked_on(
                conn,
                &paths.inputs_db(),
                input,
                *chain,
                0..longest,
            ) {
                Ok(chain) => *stored = Some(chain),
                Err(error) => {
                    for (number, _) in members.iter() {
                        found.problem(
                            ProblemKind::RevisionUnreadable,
                            format!("{input}#{number}"),
                            error.to_string(),
                        );
                    }
                }
            }
        }
        Ok(())
    })?;
    let mut lines = Vec::new();
    for (chain, members, stored) in chains {
        let Some(stored) = stored else {
            continue;
        };
        pace(&|| ())?;
        let (hashes, read, failure) = hash_prefixes(&stored, blobs, &members, pace)?;
        summary.bytes_read += read;
        // Revisions read in full before a failure keep their hashes.
        for (&(number, length), hash) in members.iter().zip(&hashes) {
            lines.push((number, length, hash.clone()));
        }
        if let Some(error) = failure {
            for (number, _) in &members[hashes.len()..] {
                found.problem(
                    ProblemKind::RevisionUnreadable,
                    format!("{input}#{number}"),
                    format!("chain {chain}: {error}"),
                );
            }
        }
    }
    Ok(lines)
}

/// The BLAKE3 of each prefix `members` names (shortest first), from one
/// sequential read of the chain, and the bytes read. A read failure ends
/// the read: the hashes finished before it are returned with the failure.
/// Only an error from `pace` (cancellation) ends the whole check.
fn hash_prefixes(
    stored: &crate::blobs::StoredChain,
    blobs: &Arc<crate::blobs::Blobs>,
    members: &[(i64, u64)],
    pace: &mut PaceFn<'_>,
) -> Result<(Vec<String>, u64, Option<StoreError>)> {
    let mut reader = stored.reader(Arc::clone(blobs));
    let mut digest = blake3::Hasher::new();
    let mut hashes = Vec::with_capacity(members.len());
    let mut at = 0u64;
    let mut buffer = vec![0; 64 << 10];
    for &(_, length) in members {
        while at < length {
            pace(&|| reader.release())?;
            let want = usize::try_from((length - at).min(buffer.len() as u64))
                .expect("buffer length fits");
            let n = match reader.read(&mut buffer[..want]) {
                Ok(0) => {
                    let error = StoreError::stored_data(format!(
                        "stored bytes end at {at}, before {length}"
                    ));
                    return Ok((hashes, at, Some(error)));
                }
                Ok(n) => n,
                Err(error) => return Ok((hashes, at, Some(error.into()))),
            };
            digest.update(&buffer[..n]);
            at += n as u64;
        }
        hashes.push(digest.finalize().to_hex().to_string());
    }
    Ok((hashes, at, None))
}

#[cfg(test)]
mod tests;
