//! Writes what an archive holds, or what it gained since other packs.

use super::container::{Exporter, GroupKind, Omission, canonical};
use super::records::{Annotation, Body, Conflict, EntryId, Extent, Query, Record, Request, Run};
use super::rows::{container_at, entry_at, member_at};
use super::{Pack, PackWriter};
use crate::source::ArchiveSchema;
use crate::{Archive, ConnExt as _, OptionExt as _, Result, StoreError};
use polylogue_model::BlobHash;
use rusqlite::{Connection, params};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::path::{Path, PathBuf};

/// What to export.
#[derive(Debug, Clone, Default)]
pub struct Selection {
    /// Packs the reader already has. What they carry is left out, and the
    /// new pack builds on them. Each comes with the packs it builds on.
    pub since: Vec<PathBuf>,
    /// A separate archive populated only from ordinary sources. Its checked
    /// revisions can supply blobs at import time.
    pub external_from: Option<PathBuf>,
    /// Evidence the caller knows of that is not in this archive. The pack
    /// states it, and so does every later pack of an archive that imports it.
    pub omissions: Vec<Omission>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Exported {
    pub pack: BlobHash,
    /// Records by kind.
    pub counts: BTreeMap<String, u64>,
    /// The size of the file.
    pub bytes: u64,
    /// What the caller or an earlier pack left out, which this archive never
    /// held.
    pub omissions: Vec<Omission>,
}

/// What authored records name is written before they are, so their file is
/// read as it was no later than the others.
const SNAPSHOTS: [ArchiveSchema; 4] = [
    ArchiveSchema::Authored,
    ArchiveSchema::Queries,
    ArchiveSchema::Inputs,
    ArchiveSchema::Vectors,
];

const TABLES: &str = "
    PRAGMA journal_mode = OFF;
    PRAGMA synchronous = OFF;
    -- What the packs named in the selection carry: blobs and records by hash.
    CREATE TABLE carried(hash BLOB PRIMARY KEY) STRICT, WITHOUT ROWID;
    CREATE TABLE acquisitions(hash BLOB PRIMARY KEY) STRICT, WITHOUT ROWID;
    -- The blobs this pack's records name.
    CREATE TABLE named(hash BLOB PRIMARY KEY) STRICT, WITHOUT ROWID;
    CREATE TABLE supplied(hash BLOB PRIMARY KEY) STRICT, WITHOUT ROWID;
    -- The annotations the requests here wrote.
    CREATE TABLE requested(id TEXT PRIMARY KEY) STRICT, WITHOUT ROWID;
    CREATE TABLE copied(
        segment TEXT NOT NULL, start INTEGER NOT NULL, location BLOB NOT NULL,
        PRIMARY KEY(segment, start)
    ) STRICT, WITHOUT ROWID;
";

mod external;

struct Export<'a> {
    /// The archive's files, each as one read transaction found it.
    inputs: &'a Connection,
    scratch: Connection,
    writer: PackWriter,
}

impl Archive {
    /// Writes one pack at `path`, which must not exist. It holds every
    /// record committed when this starts and every blob they name, or names
    /// the pack that carries them. `build` and `at` (Unix ms) state what
    /// wrote it and when. `check` answers an error when the caller no longer
    /// wants it; no file is left then.
    pub fn export_pack(
        &self,
        path: &Path,
        selection: &Selection,
        build: &str,
        at: i64,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<Exported> {
        let check = || {
            self.stop().check()?;
            check()
        };
        write_pack(
            self.paths(),
            &self.paths().scratch_dir(),
            path,
            selection,
            build,
            at,
            &check,
        )
    }
}

/// Export the four durable files of a stopped home without opening a
/// writer, initializing an index or clearing the home's scratch directory.
pub fn export_stopped(
    root: &Path,
    path: &Path,
    selection: &Selection,
    build: &str,
    at: i64,
) -> Result<Exported> {
    let paths = crate::paths::HomePaths::of(root);
    let _guard: File = paths.stopped_guard()?;
    let scratch = tempfile::tempdir()?;
    write_pack(&paths, scratch.path(), path, selection, build, at, &|| {
        Ok(())
    })
}

fn write_pack(
    paths: &crate::paths::HomePaths,
    scratch_dir: &Path,
    path: &Path,
    selection: &Selection,
    build: &str,
    at: i64,
    check: &dyn Fn() -> Result<()>,
) -> Result<Exported> {
    paths.check_output(path)?;
    if let Some(home) = &selection.external_from {
        crate::paths::HomePaths::of(home).check_output(path)?;
    }
    let metadata = crate::archive::metadata::read(paths)?
        .ok_or_else(|| StoreError::stored_data("missing archive.json"))?;
    let archive = metadata.archive_id;
    let inputs = Connection::open_in_memory()?;
    crate::source::attach(&inputs, paths, &SNAPSHOTS)?;
    inputs.execute_batch("BEGIN")?;
    // A file's snapshot is taken by its first read.
    for schema in SNAPSHOTS {
        crate::source::commit_number(&inputs, schema)?;
    }
    for file in crate::schema::ARCHIVE_FILES {
        let name = file.schema.name();
        if let Some(problem) = crate::schema::archive_file::check(&inputs, file)? {
            return Err(StoreError::Conflict(problem));
        }
        if !metadata.files.contains(&file.schema)
            || inputs.scalar::<u32>(&format!("PRAGMA {name}.user_version"), [])? != file.version()
            || inputs.scalar::<String>(
                &format!("SELECT value FROM {name}.meta WHERE key='archive_id'"),
                [],
            )? != archive.0
        {
            return Err(StoreError::Conflict(format!(
                "{name}.db does not match this archive or release"
            )));
        }
    }
    let place = tempfile::Builder::new()
        .prefix("pack-")
        .tempfile_in(scratch_dir)?
        .into_temp_path();
    let scratch = Connection::open(&place)?;
    drop(place);
    scratch.execute_batch(TABLES)?;
    scratch.execute_batch("BEGIN")?;
    let mut export = Export {
        inputs: &inputs,
        scratch,
        writer: PackWriter::create(path, scratch_dir)?,
    };
    let (requires, after) = export.carried(&selection.since)?;
    export.entries(&after, check)?;
    export.others(check)?;
    if let Some(home) = &selection.external_from {
        export.external(paths, &crate::paths::HomePaths::of(home), check)?;
    }
    export.bodies()?;
    visit_queries(&inputs, |record| {
        check()?;
        export.put_new(&record)
    })?;
    export.authored(check)?;
    export.vectors(check)?;
    export.blobs(paths.blobs().root(), check)?;
    let omissions = export.omissions(&selection.omissions, &paths.blobs())?;
    let counts = export.writer.counts().clone();
    let exporter = Exporter {
        archive: archive.0,
        build: build.to_owned(),
        at,
    };
    let (pack, bytes) = export
        .writer
        .finish(exporter, requires, omissions.clone())?;
    Ok(Exported {
        pack,
        counts,
        bytes,
        omissions,
    })
}

impl Export<'_> {
    /// Takes in what the given packs carry. Answers their IDs and the last
    /// entry they carry of each recorder.
    fn carried(&self, packs: &[PathBuf]) -> Result<(Vec<BlobHash>, BTreeMap<String, i64>)> {
        let packs: Vec<_> = packs
            .iter()
            .map(|path| Pack::open(path))
            .collect::<Result<_>>()?;
        let ids: BTreeSet<_> = packs.iter().map(|pack| pack.id.0).collect();
        let mut ranges: BTreeMap<String, Vec<(i64, i64)>> = BTreeMap::new();
        for pack in &packs {
            if let Some(id) = pack
                .manifest
                .requires
                .iter()
                .find(|id| !ids.contains(&id.0))
            {
                return Err(StoreError::Conflict(format!(
                    "pack {} builds on pack {id}, which was not given",
                    pack.id
                )));
            }
            for (recorder, range) in pack
                .manifest
                .cut
                .get(&GroupKind::Inputs)
                .into_iter()
                .flatten()
            {
                ranges.entry(recorder.clone()).or_default().push(*range);
            }
            for (number, group) in pack.manifest.groups.iter().enumerate() {
                let name = format!("group {number}");
                let bytes = pack.group(group, &name)?;
                for line in bytes
                    .split(|byte| *byte == b'\n')
                    .filter(|line| !line.is_empty())
                {
                    match canonical(line, &name)? {
                        Record::Entry(entry) => {
                            // A dispute can fill a manifest range but cannot
                            // stand in for the readable statement it names.
                            self.mark("acquisitions", entry.fingerprint()?)?;
                        }
                        Record::Blob(blob) => self.mark("carried", blob.blob)?,
                        record @ (Record::Vector(_) | Record::QueryVector(_)) => {
                            self.mark("carried", hash_of(&super::vectors::placeless(&record))?)?;
                        }
                        _ => self.mark("carried", BlobHash::of(line))?,
                    }
                }
            }
        }
        let after = ranges
            .into_iter()
            .map(|(recorder, mut ranges)| {
                ranges.sort_unstable();
                let mut last = 0;
                for (first, end) in ranges {
                    if first > last + 1 {
                        return Err(StoreError::Conflict(format!(
                            "the packs given lack entries {} to {} of {recorder}",
                            last + 1,
                            first - 1
                        )));
                    }
                    last = last.max(end);
                }
                Ok((recorder, last))
            })
            .collect::<Result<_>>()?;
        Ok((packs.iter().map(|pack| pack.id).collect(), after))
    }

    fn mark(&self, table: &str, hash: BlobHash) -> Result<()> {
        self.scratch
            .prepare_cached(&format!(
                "INSERT INTO {table} VALUES (?1) ON CONFLICT DO NOTHING"
            ))?
            .execute([&hash.0[..]])?;
        Ok(())
    }

    fn put(&mut self, record: &Record) -> Result<()> {
        let (ranges, whole) = record.blobs();
        for Extent(blob, ..) in ranges {
            self.mark("named", *blob)?;
        }
        if let Some(whole) = whole {
            self.mark("named", whole)?;
        }
        self.writer.record(record)
    }

    /// Like [`Self::put`], for a record the given packs may carry already.
    fn put_new(&mut self, record: &Record) -> Result<()> {
        if self.holds("carried", hash_of(record)?)? {
            return Ok(());
        }
        self.put(record)
    }

    fn holds(&self, table: &str, hash: BlobHash) -> Result<bool> {
        self.scratch.exists(
            &format!("SELECT EXISTS(SELECT 1 FROM {table} WHERE hash = ?1)"),
            [&hash.0[..]],
        )
    }

    /// Every request in the order written, then the annotations no request
    /// here wrote and those that imports carried.
    fn authored(&mut self, check: impl Fn() -> Result<()>) -> Result<()> {
        let conn = self.inputs;
        crate::authored_records::visit(conn, &mut |prepared| {
            check()?;
            for fact in &prepared.effect.annotations {
                self.scratch
                    .prepare_cached("INSERT INTO requested VALUES (?1) ON CONFLICT DO NOTHING")?
                    .execute([&fact.id])?;
            }
            self.put_new(&Record::Request(Request::of(prepared)?))
        })?;
        let mut annotations =
            conn.prepare("SELECT id FROM authored.annotation ORDER BY commit_number, id")?;
        let mut annotations = annotations.query([])?;
        while let Some(row) = annotations.next()? {
            check()?;
            let id: String = row.get(0)?;
            let imports = crate::annotations::imports::of(conn, &id)?;
            if imports.is_empty()
                && self.scratch.exists(
                    "SELECT EXISTS(SELECT 1 FROM requested WHERE id = ?1)",
                    [&id],
                )?
            {
                continue;
            }
            let known = crate::annotations::get(conn, &id)?.or_stored("an annotation is gone")?;
            self.put_new(&Record::Annotation(Annotation::of(&known.fact, &imports)?))?;
        }
        Ok(())
    }

    /// Every vector, what the provider refused and what was paid.
    fn vectors(&mut self, check: impl Fn() -> Result<()>) -> Result<()> {
        let mut gathered = super::vectors::Gathered::default();
        let conn = self.inputs;
        super::vectors::visit(conn, |record, values| {
            check()?;
            if !self.holds("carried", hash_of(&record)?)? {
                gathered.add(record, values, &mut |bytes, records| {
                    self.vector_blob(bytes, records)
                })?;
            }
            Ok(())
        })?;
        gathered.flush(&mut |bytes, records| self.vector_blob(bytes, records))
    }

    fn vector_blob(&mut self, values: &[u8], records: Vec<Record>) -> Result<()> {
        // A blob held for another reason is copied with the archive blobs.
        if !values.is_empty() {
            let blob = BlobHash::of(values);
            if !self.holds("named", blob)?
                || self.holds("carried", blob)?
                || self.holds("supplied", blob)?
            {
                self.writer.blob(values)?;
            }
        }
        records
            .iter()
            .try_for_each(|record| self.writer.record(record))
    }

    fn covered(&self, after: &BTreeMap<String, i64>, entry: &super::Entry) -> Result<bool> {
        if after
            .get(&entry.recorder)
            .is_none_or(|last| entry.sequence > *last)
        {
            return Ok(false);
        }
        if self.holds("acquisitions", entry.fingerprint()?)? {
            return Ok(true);
        }
        Err(StoreError::Conflict(format!(
            "{} is absent or different in the base pack. Export without --since to include both histories.",
            entry.id()
        )))
    }

    /// Every entry after those given, in the order they were recorded.
    fn entries(
        &mut self,
        after: &BTreeMap<String, i64>,
        check: impl Fn() -> Result<()>,
    ) -> Result<()> {
        let inputs = self.inputs;
        let mut entries = inputs.prepare(
            "SELECT n.id, e.sequence FROM (
                 SELECT recorder, sequence, number FROM inputs.revision
                 UNION SELECT recorder, sequence, number FROM inputs.observation
             ) e JOIN inputs.recorder n ON n.pk = e.recorder
             ORDER BY e.number, n.id, e.sequence",
        )?;
        let mut entries = entries.query([])?;
        while let Some(row) = entries.next()? {
            let id = EntryId(row.get(0)?, row.get(1)?);
            check()?;
            let entry = entry_at(inputs, &id)?.or_stored("an entry's rows are gone")?;
            if !self.covered(after, &entry)? {
                self.put(&Record::Entry(Box::new(entry)))?;
            }
        }
        // Entries no row states: they are kept as their recorder stated them.
        let mut kept = inputs.prepare(
            "SELECT record, conflict FROM inputs.pack_record WHERE kind = 'entry'
             ORDER BY identity, hash",
        )?;
        let mut kept = kept.query([])?;
        while let Some(row) = kept.next()? {
            let record: Record = serde_json::from_str(&row.get::<_, String>(0)?)?;
            let Record::Entry(entry) = &record else {
                return Err(StoreError::stored(0, "a kept entry is another record"));
            };
            if row.get::<_, bool>(1)? {
                if super::rows::resolved(inputs, &record)? {
                    continue;
                }
                self.put_new(&Record::Conflict(Conflict {
                    record: Box::new(record),
                }))?;
            } else if !self.covered(after, entry)?
                && !inputs.exists(
                    "SELECT EXISTS(SELECT 1 FROM inputs.recorder n JOIN inputs.revision v
                         ON v.recorder = n.pk AND v.sequence = ?2 WHERE n.id = ?1)
                      OR EXISTS(SELECT 1 FROM inputs.recorder n JOIN inputs.observation o
                         ON o.recorder = n.pk AND o.sequence = ?2 WHERE n.id = ?1)",
                    params![entry.recorder, entry.sequence],
                )?
                && entry_at(inputs, &entry.id())?.as_ref() == Some(entry.as_ref())
            {
                self.put(&record)?;
            }
        }
        Ok(())
    }

    /// Containers, their members, and records kept as they state themselves.
    fn others(&mut self, check: impl Fn() -> Result<()>) -> Result<()> {
        let inputs = self.inputs;
        let mut containers = inputs.prepare("SELECT hash FROM inputs.container ORDER BY hash")?;
        let containers = containers
            .query_map([], |row| row.get(0).map(BlobHash))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        for hash in &containers {
            let container = container_at(inputs, *hash)?.or_stored("a container is gone")?;
            self.put_new(&Record::Container(container))?;
        }
        for hash in containers {
            check()?;
            let mut members = inputs.prepare_cached(
                "SELECT position FROM inputs.container_member WHERE container = ?1 ORDER BY position",
            )?;
            let mut members = members.query([&hash.0[..]])?;
            while let Some(row) = members.next()? {
                let position: i64 = row.get(0)?;
                let member =
                    member_at(inputs, hash, position as u64)?.or_stored("a member is gone")?;
                self.put_new(&Record::Member(member))?;
            }
        }
        let mut kept = inputs.prepare(
            "SELECT record, conflict FROM inputs.pack_record WHERE kind <> 'entry'
             ORDER BY kind, identity, hash",
        )?;
        let mut kept = kept.query([])?;
        while let Some(row) = kept.next()? {
            let record: Record = serde_json::from_str(&row.get::<_, String>(0)?)?;
            if row.get(1)? {
                self.put_new(&Record::Conflict(Conflict {
                    record: Box::new(record),
                }))?;
            } else if !matches!(&record, Record::External(original) if original.required) {
                // Receipt of a previous pack's physical dependency. This
                // export carries the blobs again or proves its own sources.
                self.put_new(&record)?;
            }
        }
        Ok(())
    }

    /// The stored blobs nothing names. Each is an original, so it is stated
    /// as a body rather than left out.
    fn bodies(&mut self) -> Result<()> {
        let inputs = self.inputs;
        let mut blobs = inputs.prepare(
            "SELECT b.hash FROM inputs.blob b
             WHERE NOT EXISTS(SELECT 1 FROM inputs.extent e WHERE e.blob = b.hash)
               AND NOT EXISTS(SELECT 1 FROM inputs.pack p WHERE p.id = b.hash)
             ORDER BY b.hash",
        )?;
        let mut blobs = blobs.query([])?;
        while let Some(row) = blobs.next()? {
            let hash = BlobHash(row.get(0)?);
            let known = "SELECT EXISTS(SELECT 1 FROM carried WHERE hash = ?1)
                             OR EXISTS(SELECT 1 FROM named WHERE hash = ?1)";
            if self.scratch.exists(known, [&hash.0[..]])? {
                continue;
            }
            self.put(&Record::Body(Body { hash }))?;
        }
        Ok(())
    }

    /// Copies the blobs named here and carried by no pack given, in the
    /// order they are stored.
    fn blobs(&mut self, root: &Path, check: impl Fn() -> Result<()>) -> Result<()> {
        {
            let mut named = self.scratch.prepare(
                "SELECT hash FROM named n
                 WHERE NOT EXISTS(SELECT 1 FROM carried c WHERE c.hash = n.hash)
                   AND NOT EXISTS(SELECT 1 FROM supplied s WHERE s.hash = n.hash)",
            )?;
            let mut named = named.query([])?;
            while let Some(row) = named.next()? {
                let hash = hashed_blobs::Hash(row.get(0)?);
                let extent = crate::blobs::load_extent(self.inputs, &hash)?.ok_or_else(|| {
                    StoreError::NotFound(format!("blob {}, which a record names", BlobHash(hash.0)))
                })?;
                self.scratch
                    .prepare_cached("INSERT INTO copied VALUES (?1, ?2, ?3)")?
                    .execute(params![
                        extent.segment,
                        extent.offset as i64,
                        extent.encode()
                    ])?;
            }
        }
        let mut copied = self
            .scratch
            .prepare("SELECT location FROM copied ORDER BY segment, start")?;
        let mut copied = copied.query([])?;
        let mut open: Option<(String, File)> = None;
        while let Some(row) = copied.next()? {
            check()?;
            let extent = hashed_blobs::Extent::decode(&row.get::<_, Vec<u8>>(0)?)?;
            if open
                .as_ref()
                .is_none_or(|(name, _)| *name != extent.segment)
            {
                let path = root.join(&extent.segment);
                let file = File::open(&path).map_err(|source| StoreError::IoAt { path, source })?;
                open = Some((extent.segment.clone(), file));
            }
            let (_, segment) = open.as_ref().expect("the segment just opened");
            self.writer.stored(&extent, segment)?;
        }
        Ok(())
    }

    /// What the packs imported here state that they left out.
    fn omissions(&self, stated: &[Omission], blobs: &crate::blobs::Blobs) -> Result<Vec<Omission>> {
        let mut packs = self
            .inputs
            .prepare("SELECT id FROM inputs.pack ORDER BY id")?;
        let packs = packs
            .query_map([], |row| row.get(0).map(BlobHash))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        let mut omissions = stated.to_vec();
        for id in packs {
            let manifest = super::manifest(self.inputs, blobs, id)?;
            for omission in manifest.omissions {
                if !omissions.contains(&omission) {
                    omissions.push(omission);
                }
            }
        }
        omissions.sort_by(|a, b| (&a.what, &a.reason, a.count).cmp(&(&b.what, &b.reason, b.count)));
        Ok(omissions)
    }
}

fn hash_of(record: &Record) -> Result<BlobHash> {
    let line = canonical_json::canonical_json(record)
        .map_err(|error| super::malformed(record.identity(), error))?;
    Ok(BlobHash::of(&line))
}

/// Every query and every run, in the order written.
pub(crate) fn visit_queries(
    conn: &Connection,
    mut accept: impl FnMut(Record) -> Result<()>,
) -> Result<()> {
    let mut queries =
        conn.prepare("SELECT hash FROM queries.query ORDER BY commit_number, hash")?;
    let mut queries = queries.query([])?;
    while let Some(row) = queries.next()? {
        let key: String = row.get(0)?;
        let object =
            crate::query_objects::query_object_on(conn, &key)?.or_stored("a query is gone")?;
        accept(Record::Query(Query::of(&object)?))?;
    }
    let mut runs = conn.prepare(
        "SELECT id FROM queries.query_run
             ORDER BY commit_number IS NULL, commit_number, started_at, id",
    )?;
    let mut runs = runs.query([])?;
    while let Some(row) = runs.next()? {
        let id: String = row.get(0)?;
        let (run, outcome) = crate::query_objects::run_parts(conn, &id)?;
        accept(Record::Run(Run::of(&id, run.as_ref(), outcome.as_ref())?))?;
    }
    Ok(())
}
