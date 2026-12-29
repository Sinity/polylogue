//! The durable part of verification. A restore has no derived index and
//! must never start a writer just to find out whether it can be opened.
use super::*;
use crate::pack::Record;
use crate::paths::HomePaths;
use crate::source::ArchiveSchema;
use polylogue_model::BlobHash;
use rusqlite::Connection;
use std::collections::BTreeMap;

#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct Recovery {
    pub complete: bool,
    pub archive_id: String,
    pub commit_numbers: BTreeMap<String, u64>,
    /// Committed ends, excluding unsynced or uncommitted tails.
    pub segments: BTreeMap<String, u64>,
    pub packs: u64,
    pub originals: u64,
    pub requests: u64,
    pub annotations: u64,
    pub deliveries: u64,
    pub purchases: u64,
    pub vectors: u64,
    pub query_vectors: u64,
}

impl Verification {
    pub(super) fn finish(&mut self) {
        if let Some(recovery) = &mut self.recovery {
            recovery.complete = self.problems.is_empty()
                && self.blobs.checked == self.counts.blobs
                && self.blobs.bytes == self.counts.blob_bytes;
        }
    }
}

/// Check an existing, stopped archive without opening an index, migrating,
/// collecting tails or looking for sources. The caller supplies its home.
pub fn restored(root: &Path, against: Option<&Path>) -> Result<Verification> {
    let paths = HomePaths::of(root);
    let mut found = Verification::default();
    let conn = Connection::open_in_memory()?;
    for schema in ArchiveSchema::ALL {
        let path = schema.path(&paths);
        if !path.is_file() {
            found.problem(
                ProblemKind::Incomplete,
                schema.name(),
                "missing archive file",
            );
        }
    }
    if !found.problems.is_empty() {
        return Ok(found);
    }
    crate::source::attach(&conn, &paths, &ArchiveSchema::ALL)?;
    conn.execute_batch("BEGIN")?;
    let started = Instant::now();
    for file in crate::schema::ARCHIVE_FILES {
        let name = file.schema.name();
        quick_check(
            &conn,
            name,
            name.into(),
            file.schema.path(&paths).display().to_string(),
            &mut found,
        )?;
        schema_check(&conn, file, &mut found)?;
    }
    found.timings.databases_ms = elapsed_ms(started);
    if !found.problems.is_empty() {
        return Ok(found);
    }
    let started = Instant::now();
    let last = rows(&conn, &paths, &mut found)?;
    vectors(&conn, &mut found)?;
    if let Some(before) = against {
        compare(&conn, &HomePaths::of(before), &mut found)?;
    }
    found.timings.rows_ms = elapsed_ms(started);
    let started = Instant::now();
    blob_bytes(
        &paths.archive_dir(),
        last,
        &mut found,
        &mut |_| Ok(()),
        |first, last| conn.all(&BlobRow::BATCH, params![first, last, BLOB_BATCH]),
    )?;
    found.timings.blobs_ms = elapsed_ms(started);
    found.finish();
    Ok(found)
}

fn file_cut(
    conn: &Connection,
    file: ArchiveSchema,
    recovery: &mut Recovery,
    found: &mut Verification,
) -> Result<()> {
    let name = file.name();
    let id: String = conn.scalar(
        &format!("SELECT value FROM {name}.meta WHERE key='archive_id'"),
        [],
    )?;
    if id != recovery.archive_id {
        found.problem(ProblemKind::InvalidRecord, name, "another archive's file");
    }
    recovery
        .commit_numbers
        .insert(name.into(), crate::source::commit_number(conn, file)?);
    let mut check = conn.prepare(&format!("PRAGMA {name}.foreign_key_check"))?;
    let mut missing = check.query([])?;
    while let Some(row) = missing.next()? {
        let table: String = row.get(0)?;
        let parent: String = row.get(2)?;
        // The range check names the exact input, chain and offset.
        if name == "inputs" && table == "extent" && parent == "blob" {
            continue;
        }
        found.problem(
            ProblemKind::Incomplete,
            format!("{name}.{table}"),
            format!("missing {parent} row"),
        );
    }
    Ok(())
}

pub(super) fn records(
    conn: &Connection,
    paths: &HomePaths,
    found: &mut Verification,
) -> Result<()> {
    let metadata = crate::archive::metadata::read(paths)?
        .ok_or_else(|| StoreError::stored_data("missing archive.json"))?;
    if metadata.files.len() != ArchiveSchema::ALL.len()
        || metadata.mode != crate::archive::metadata::Mode::Standalone
    {
        found.problem(
            ProblemKind::Incomplete,
            "archive.json",
            "not a complete standalone archive",
        );
    }
    let mut recovery = Recovery {
        archive_id: metadata.archive_id.0,
        requests: conn.scalar("SELECT count(*) FROM authored.request", [])?,
        annotations: conn.scalar("SELECT count(*) FROM authored.annotation", [])?,
        deliveries: conn.scalar("SELECT count(*) FROM authored.delivery", [])?,
        ..Recovery::default()
    };
    for file in [
        ArchiveSchema::Authored,
        ArchiveSchema::Queries,
        ArchiveSchema::Inputs,
    ] {
        file_cut(conn, file, &mut recovery, found)?;
    }
    // A recorder commits its sequence with its entries. A missing middle
    // entry is a hole even if every surviving blob still reads correctly.
    let mut gaps = conn.prepare(
        "WITH entries AS (
           SELECT recorder, sequence FROM inputs.revision
           UNION SELECT recorder, sequence FROM inputs.observation
           UNION SELECT n.pk, json_extract(k.record,'$.sequence')
           FROM inputs.pack_record k JOIN inputs.recorder n ON n.id=json_extract(k.record,'$.recorder')
           WHERE k.kind='entry' AND k.conflict=0
         )
         SELECT n.id FROM inputs.recorder n LEFT JOIN entries e ON e.recorder=n.pk
         GROUP BY n.pk HAVING count(e.sequence)<>n.sequence OR coalesce(max(e.sequence),0)<>n.sequence
            OR min(e.sequence)<1")?;
    for id in gaps.query_map([], |row| row.get::<_, String>(0))? {
        found.problem(ProblemKind::Incomplete, id?, "recorder sequence has a hole");
    }
    let mut segments = conn.prepare("SELECT name, committed_length FROM inputs.segment_file")?;
    let mut rows = segments.query([])?;
    while let Some(row) = rows.next()? {
        let name: String = row.get(0)?;
        let end: u64 = row.get(1)?;
        if !name
            .strip_prefix("segments/")
            .is_some_and(|file| !file.contains('/'))
            || !paths
                .archive_dir()
                .join(&name)
                .symlink_metadata()
                .is_ok_and(|m| m.is_file() && m.len() >= end)
        {
            found.problem(
                ProblemKind::Incomplete,
                &name,
                format!("missing committed bytes through {end}"),
            );
        }
        recovery.segments.insert(name, end);
    }
    if let Err(error) = crate::authored_records::visit(conn, &mut |prepared| {
        crate::authored_records::validate(prepared)?;
        for fact in &prepared.effect.annotations {
            if crate::annotations::get(conn, &fact.id)?.is_none() {
                found.problem(
                    ProblemKind::Incomplete,
                    &prepared.request.id,
                    format!("missing annotation {}", fact.id),
                );
            }
        }
        Ok(())
    }) {
        found.problem(
            ProblemKind::InvalidRecord,
            "authored.request",
            error.to_string(),
        );
    }
    let blobs = Arc::new(paths.blobs());
    let mut packs = conn.prepare("SELECT id, complete FROM inputs.pack ORDER BY id")?;
    let mut rows = packs.query([])?;
    while let Some(row) = rows.next()? {
        let id = BlobHash(row.get(0)?);
        recovery.packs += 1;
        if row.get::<_, i64>(1)? != 1 {
            found.problem(
                ProblemKind::Incomplete,
                id.to_string(),
                "pack import did not finish",
            );
        }
        match crate::pack::manifest(conn, &blobs, id) {
            Ok(manifest) => {
                for parent in manifest.requires {
                    if !conn.exists(
                        "SELECT EXISTS(SELECT 1 FROM inputs.pack WHERE id=?1 AND complete=1)",
                        [&parent.0[..]],
                    )? {
                        found.problem(
                            ProblemKind::Incomplete,
                            id.to_string(),
                            format!("requires pack {parent}"),
                        );
                    }
                }
                for omission in manifest.omissions {
                    found.problem(
                        ProblemKind::Incomplete,
                        id.to_string(),
                        omission.to_string(),
                    );
                }
            }
            Err(error) => found.problem(
                ProblemKind::InvalidRecord,
                id.to_string(),
                error.to_string(),
            ),
        }
    }
    let mut kept =
        conn.prepare("SELECT identity, hash, record, conflict FROM inputs.pack_record")?;
    let mut rows = kept.query([])?;
    while let Some(row) = rows.next()? {
        let id: String = row.get(0)?;
        let line: String = row.get(2)?;
        if BlobHash::of(line.as_bytes()) != BlobHash(row.get(1)?) || row.get::<_, bool>(3)? {
            found.problem(
                ProblemKind::InvalidRecord,
                id,
                "damaged or conflicting pack record",
            );
            continue;
        }
        let record: Record = serde_json::from_str(&line)?;
        if let Record::External(original) = &record {
            recovery.originals += 1;
            if !original_present(conn, paths, &blobs, original)? {
                found.problem(
                    ProblemKind::Incomplete,
                    id,
                    format!("missing original: {}", original.reason),
                );
            }
            continue;
        }
        let (ranges, whole) = record.blobs();
        for (hash, end) in ranges
            .iter()
            .map(|r| (r.0, r.1.checked_add(r.2)))
            .chain(whole.map(|hash| (hash, Some(0))))
        {
            if !conn.exists(
                "SELECT EXISTS(SELECT 1 FROM inputs.blob WHERE hash=?1 AND length>=?2)",
                params![&hash.0[..], end],
            )? {
                found.problem(
                    ProblemKind::BodyMissing,
                    &id,
                    format!("missing bytes of {hash}"),
                );
            }
        }
    }
    found.recovery = Some(recovery);
    Ok(())
}

/// A file can be split into many stored extents. A path or length match
/// alone cannot identify the original revision.
fn original_present(
    conn: &Connection,
    paths: &HomePaths,
    blobs: &Arc<crate::blobs::Blobs>,
    original: &crate::pack::External,
) -> Result<bool> {
    let Some(hash) = original.hash else {
        return Ok(false);
    };
    let mut revisions = conn.prepare_cached(
        "SELECT DISTINCT r.chain FROM inputs.revision r JOIN inputs.input i ON i.id=r.input
         WHERE r.input=?1 AND i.origin=?2 AND r.length=?3",
    )?;
    let mut rows = revisions.query(params![original.input, original.origin, original.length])?;
    while let Some(row) = rows.next()? {
        let stored = crate::blobs::StoredChain::load_on(
            conn,
            &paths.inputs_db(),
            &original.input,
            row.get(0)?,
            0..original.length,
        )?;
        let (actual, size) = BlobHash::of_reader(stored.reader(Arc::clone(blobs)))?;
        if size == original.length && actual == hash {
            return Ok(true);
        }
    }
    Ok(false)
}

pub(super) fn vectors(conn: &Connection, found: &mut Verification) -> Result<()> {
    let mut recovery = found.recovery.take().expect("archive rows checked first");
    file_cut(conn, ArchiveSchema::Vectors, &mut recovery, found)?;
    // Use the pack codecs and their dimension and call checks. This reads
    // the paid values without a provider, a second format or a saved pack.
    crate::pack::vectors::export(
        conn,
        |_| Ok(true),
        |_, records| {
            for record in records {
                if let Err(error) = record.check("vectors") {
                    found.problem(
                        ProblemKind::InvalidRecord,
                        record.identity(),
                        error.to_string(),
                    );
                }
                match record {
                    Record::ProviderCall(_) => recovery.purchases += 1,
                    Record::Vector(_) => recovery.vectors += 1,
                    Record::QueryVector(_) => recovery.query_vectors += 1,
                    _ => {}
                }
            }
            Ok(())
        },
    )?;
    found.recovery = Some(recovery);
    Ok(())
}

/// Check containment, not equal row counts: a new write is welcome, but
/// cannot stand in for the row it displaced. Probe the current primary key
/// for each earlier row instead of sorting two full copies of the archive.
fn compare(conn: &Connection, before: &HomePaths, found: &mut Verification) -> Result<()> {
    for file in crate::schema::ARCHIVE_FILES {
        let schema = file.schema.name();
        let old = Connection::open_in_memory()?;
        crate::source::attach(&old, before, &[file.schema])?;
        if let Some(reason) = crate::schema::archive_file::check(&old, file)? {
            found.problem(ProblemKind::Schema, schema, reason);
            continue;
        }
        let path: String = conn.scalar(
            "SELECT file FROM pragma_database_list WHERE name=?1",
            [schema],
        )?;
        crate::source::attach_as(&old, Path::new(&path), "current")?;
        let mut tables = old.prepare(&format!(
            "SELECT name FROM {schema}.sqlite_schema WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        ))?;
        let mut names = tables.query([])?;
        while let Some(row) = names.next()? {
            let table: String = row.get(0)?;
            let mut columns = old.prepare(&format!("PRAGMA {schema}.table_info(\"{table}\")"))?;
            let mut rows = columns.query([])?;
            let mut same = Vec::new();
            while let Some(row) = rows.next()? {
                let col: String = row.get(1)?;
                let equal = format!("n.\"{col}\" IS o.\"{col}\"");
                same.push(match (table.as_str(), col.as_str()) {
                    ("notice_state", "body" | "commit_number") => continue,
                    ("key_revision", "revision") | ("segment_file", "committed_length") => format!("n.{col} >= o.{col}"),
                    ("meta", "value") => format!("({equal} OR (o.key IN ('commit_number','capture_commit') AND CAST(n.value AS INTEGER)>=CAST(o.value AS INTEGER))
                        OR CASE WHEN o.key='filled' AND json_valid(n.value) THEN
                        n.value ->> 'space' = o.value ->> 'space' AND json_type(n.value,'$.text')='integer'
                        AND (n.value ->> 'text')>=0 AND json_type(n.value,'$.index_instance')='text'
                        AND length(n.value ->> 'index_instance')>0 AND ((n.value ->> 'index_instance')<>(o.value ->> 'index_instance')
                        OR (n.value ->> 'text')>=(o.value ->> 'text')) ELSE 0 END)"),
                    _ => equal,
                });
            }
            let missing: u64 = old.scalar(
                &format!(
                    "SELECT count(*) FROM {schema}.\"{table}\" o WHERE NOT EXISTS
                  (SELECT 1 FROM current.\"{table}\" n WHERE {})",
                    same.join(" AND ")
                ),
                [],
            )?;
            if missing != 0 {
                found.problem(
                    ProblemKind::Lost,
                    format!("{schema}.{table}"),
                    format!("{missing} missing or changed rows"),
                );
            }
        }
    }
    Ok(())
}
