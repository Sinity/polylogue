//! Completed parse groups of a private rebuild. The build database and the
//! merge's working runs can be discarded without discarding these groups.

use super::worker::RebuildWorker;
use super::worker::encode_row;
use crate::archive::writer::Position;
use crate::cancellation::Cancellation;
use crate::index::file::{self, ArchiveId, Paths};
use crate::sorted_runs::RunChecksum;
use crate::{Archive, Chunk, ConnExt as _, Result, StoreError};
use polylogue_model::{BlobHash, ChainFailure};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// Changes when a group's stored files or their interpretation change.
const RUN_FORMAT: u32 = 3;
const CUT_FILE: &str = "cut.json";
const GROUP_FILE: &str = "group.json";
const CHAIN_LENGTH: &str = "min(max(r.length),coalesce((
    SELECT max(e.offset+e.length) FROM extent e
    WHERE e.input=r.input AND e.chain=r.chain AND e.commit_seq<=?1
),max(r.length)))";

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Cut {
    archive: ArchiveId,
    position: Position,
    prefix: String,
    archive_version: u32,
    index_schema: String,
    run_format: u32,
    parsers: Vec<(String, String)>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Reading {
    input: String,
    chain: i64,
    length: u64,
    failure: Option<ChainFailure>,
    local_files: Option<LocalFileScan>,
}

/// The result of looking for local files in this immutable transcript range.
/// A manifest contains the archive's observations of every referenced path.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum LocalFileScan {
    Empty,
    Manifest { hash: BlobHash, retry: bool },
}

#[derive(Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct CompletedGroup {
    readings: Vec<Reading>,
    runs: Vec<RunChecksum>,
    decoded: Vec<Chunk>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    checksum: BlobHash,
    group: CompletedGroup,
}

#[derive(Clone, Copy)]
struct Recovery<'a> {
    archive: &'a rusqlite::Connection,
    position: Position,
    stop: &'a Cancellation,
}

/// The completed groups belonging to the current private rebuild.
pub struct ParseCheckpoints {
    directory: PathBuf,
    identity: String,
    position: Position,
    last_input: Option<String>,
    by_input: HashMap<String, HashMap<i64, Reading>>,
    next_group: AtomicU64,
}

/// One private worker's outputs, unpublished until all of them are durable.
pub struct ParseGroup {
    directory: PathBuf,
    identity: String,
    number: u64,
    worker: RebuildWorker,
    complete: CompletedGroup,
    stop: Cancellation,
}

impl ParseCheckpoints {
    /// A startup hint. Opening the checkpoint proves its cut and each group's contents.
    pub(crate) fn has_saved_groups(root: &Path) -> Result<bool> {
        let directory = Paths::of(root).dir.join("parsed");
        let Some(cut) = read_json::<Cut>(&directory.join(CUT_FILE))? else {
            return Ok(false);
        };
        if cut.run_format != RUN_FORMAT {
            return Ok(false);
        }
        for entry in fs::read_dir(&directory)? {
            let entry = entry?;
            if entry.file_name().to_string_lossy().starts_with("group-")
                && entry.file_type()?.is_dir()
                && entry.path().join(GROUP_FILE).try_exists()?
            {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Resumes the parse groups at their original cut if their source prefix
    /// and formats still match. Otherwise starts a new cut of durable data.
    pub fn open(
        archive: &Archive,
        durable: Position,
        parsers: &[(String, String)],
    ) -> Result<Self> {
        if !archive.index_build.building() {
            return Err(StoreError::internal("no index rebuild is being written"));
        }
        let paths = Paths::of(&archive.root);
        let directory = paths.dir.join("parsed");
        let db = crate::archive::open_read(&archive.archive_db())?;
        let stop = archive.stop().clone();
        db.progress_handler(1_000, Some(move || stop.is_cancelled()))?;
        let snapshot = db.unchecked_transaction()?;
        let (id, visible) = file::archive_identity(&snapshot)?;
        if durable > visible {
            return Err(StoreError::internal(
                "the rebuild cut is ahead of the archive",
            ));
        }
        let index_schema = crate::schema::build_index_identity()?;
        let recorded = read_json::<Cut>(&directory.join(CUT_FILE))?;
        let cut = match recorded {
            Some(cut)
                if cut.archive == id
                    && cut.position <= durable
                    && cut.archive_version == crate::schema::ARCHIVE_VERSION
                    && cut.index_schema == index_schema
                    && cut.run_format == RUN_FORMAT
                    && cut.parsers.as_slice() == parsers
                    && cut.prefix == input_prefix(&snapshot, cut.position)? =>
            {
                cut
            }
            _ => {
                let prefix = input_prefix(&snapshot, durable)?;
                file::remove_tree(&directory)?;
                fs::create_dir(&directory)?;
                file::sync_directory(&paths.dir)?;
                let cut = Cut {
                    archive: id,
                    position: durable,
                    prefix,
                    archive_version: crate::schema::ARCHIVE_VERSION,
                    index_schema,
                    run_format: RUN_FORMAT,
                    parsers: parsers.to_vec(),
                };
                let partial = directory.join("cut.partial");
                write_json(&partial, &cut)?;
                fs::rename(partial, directory.join(CUT_FILE))?;
                file::sync_directory(&directory)?;
                cut
            }
        };
        let last_input = snapshot.scalar(
            "SELECT max(input) FROM revision WHERE commit_seq <= ?1",
            [cut.position.0],
        )?;
        let identity = blake3::hash(&serde_json::to_vec(&cut)?)
            .to_hex()
            .to_string();
        let found = groups(
            &directory,
            &identity,
            Some(Recovery {
                archive: &snapshot,
                position: cut.position,
                stop: archive.stop(),
            }),
        )?;
        let conflicts = conflicting_groups(&found);
        let mut by_input = HashMap::<String, HashMap<i64, Reading>>::new();
        let mut next_group = 0;
        for (number, manifest) in found {
            next_group = number + 1;
            if conflicts.contains(&number) {
                file::remove_tree(&directory.join(group_name(number)))?;
                continue;
            }
            for reading in manifest.group.readings {
                let input = by_input.entry(reading.input.clone()).or_default();
                input.insert(reading.chain, reading);
            }
        }
        snapshot.commit()?;
        Ok(Self {
            directory,
            identity,
            position: cut.position,
            last_input,
            by_input,
            next_group: AtomicU64::new(next_group),
        })
    }

    pub fn position(&self) -> Position {
        self.position
    }

    /// Identifies the cut and its current group outputs in merge order.
    pub fn results_identity(&self) -> Result<String> {
        let mut hash = blake3::Hasher::new();
        hash.update(self.identity.as_bytes());
        for (_, manifest) in groups(&self.directory, &self.identity, None)? {
            hash.update(&manifest.checksum.0);
        }
        Ok(hash.finalize().to_hex().to_string())
    }

    pub fn last_input(&self) -> Option<&str> {
        self.last_input.as_deref()
    }

    /// The number and stored bytes of the validated chain outcomes.
    pub fn reading_totals(&self) -> (u64, u64) {
        self.by_input
            .values()
            .flat_map(HashMap::values)
            .fold((0, 0), |(chains, bytes), reading| {
                (chains + 1, bytes + reading.length)
            })
    }

    /// A sealed reading or its permanent failure. No entry leaves it due.
    pub fn reading(
        &self,
        input: &str,
        chain: i64,
        length: u64,
    ) -> Result<Option<&Option<ChainFailure>>> {
        let Some(reading) = self
            .by_input
            .get(input)
            .and_then(|chains| chains.get(&chain))
        else {
            return Ok(None);
        };
        if reading.length != length {
            return Err(StoreError::stored_data(
                "a rebuild reading's length differs from its archive cut",
            ));
        }
        Ok(Some(&reading.failure))
    }

    pub fn local_files(&self, input: &str, chain: i64) -> Option<LocalFileScan> {
        self.by_input.get(input)?.get(&chain)?.local_files
    }

    pub fn begin_group(&self, archive: &Archive, memory: usize) -> Result<ParseGroup> {
        let number = self.next_group.fetch_add(1, Ordering::Relaxed);
        let directory = self.directory.join(format!("partial-{number:08}"));
        fs::create_dir(&directory)?;
        let worker = RebuildWorker::create_for_checkpoint(archive, &directory, number, memory)?;
        Ok(ParseGroup {
            directory,
            identity: self.identity.clone(),
            number,
            worker,
            complete: CompletedGroup::default(),
            stop: archive.stop().clone(),
        })
    }

    /// The merge can remove its inputs as it goes. These are separate links
    /// to the immutable files, held until the rebuild is installed.
    pub fn working_runs(&self, archive: &Archive) -> Result<Vec<PathBuf>> {
        let sorted = Paths::of(&archive.root).sorted;
        file::remove_tree(&sorted)?;
        fs::create_dir(&sorted)?;
        let mut runs = Vec::new();
        for (number, manifest) in groups(&self.directory, &self.identity, None)? {
            let directory = self.directory.join(group_name(number));
            for run in 0..manifest.group.runs.len() {
                let name = run_name(number, run);
                let working = sorted.join(&name);
                fs::hard_link(directory.join(name), &working)?;
                runs.push(working);
            }
        }
        Ok(runs)
    }
}

impl ParseGroup {
    pub fn worker(&mut self) -> &mut RebuildWorker {
        &mut self.worker
    }

    pub fn record(
        &mut self,
        input: String,
        chain: i64,
        length: u64,
        failure: Option<ChainFailure>,
        decoded: Vec<Chunk>,
        local_files: Option<LocalFileScan>,
    ) {
        if failure.is_none() {
            self.complete.decoded.extend(decoded);
        }
        self.complete.readings.push(Reading {
            input,
            chain,
            length,
            failure,
            local_files,
        });
    }

    pub fn seal(self) -> Result<()> {
        let Self {
            directory,
            identity,
            number,
            worker,
            mut complete,
            stop,
        } = self;
        if complete.readings.is_empty() {
            drop(worker);
            return file::remove_tree(&directory);
        }
        for (run, checksum) in worker.finish_with_checksums()? {
            stop.check()?;
            File::open(run)?.sync_all()?;
            complete.runs.push(checksum);
        }
        complete.decoded.sort_unstable_by_key(|part| part.hash);
        complete.decoded.dedup_by_key(|part| part.hash);
        let manifest = Manifest {
            checksum: group_checksum(&identity, number, &complete)?,
            group: complete,
        };
        write_json(&directory.join(GROUP_FILE), &manifest)?;
        file::sync_directory(&directory)?;
        let parent = directory.parent().expect("a parse group's directory");
        fs::rename(&directory, parent.join(group_name(number)))?;
        file::sync_directory(parent)
    }
}

fn group_name(number: u64) -> String {
    format!("group-{number:08}")
}

fn run_name(number: u64, run: usize) -> String {
    format!("w{number:06}-{run:05}.run")
}

fn group_checksum(identity: &str, number: u64, group: &CompletedGroup) -> Result<BlobHash> {
    let mut hash = blake3::Hasher::new();
    hash.update(identity.as_bytes());
    hash.update(&number.to_be_bytes());
    hash.update(&serde_json::to_vec(group)?);
    Ok(BlobHash(*hash.finalize().as_bytes()))
}

/// A run is indivisible, so every group claiming a duplicate chain is due
/// again, including its otherwise unique readings.
fn conflicting_groups(groups: &[(u64, Manifest)]) -> HashSet<u64> {
    let mut owners = HashMap::new();
    let mut conflicts = HashSet::new();
    for (number, manifest) in groups {
        for reading in &manifest.group.readings {
            if let Some(previous) = owners.insert((reading.input.as_str(), reading.chain), *number)
            {
                conflicts.extend([previous, *number]);
            }
        }
    }
    conflicts
}

/// Only a renamed group with its original runs is a checkpoint.
fn groups(
    directory: &Path,
    identity: &str,
    recovering: Option<Recovery<'_>>,
) -> Result<Vec<(u64, Manifest)>> {
    let mut groups = Vec::new();
    for entry in fs::read_dir(directory)? {
        let entry = entry?;
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if recovering.is_some() && name.starts_with("partial-") {
            file::remove_tree(&entry.path())?;
        }
        let Some(number) = name
            .strip_prefix("group-")
            .and_then(|n| n.parse::<u64>().ok())
        else {
            continue;
        };
        if name != group_name(number) {
            continue;
        }
        let path = entry.path();
        if let Some(manifest) = load_group(&path, identity, number, recovering)? {
            groups.push((number, manifest));
        } else if recovering.is_some() {
            file::remove_tree(&path)?;
        } else {
            return Err(StoreError::stored_data(
                "a completed parse group's files are incomplete",
            ));
        }
    }
    groups.sort_by_key(|(number, _)| *number);
    Ok(groups)
}

fn load_group(
    path: &Path,
    identity: &str,
    number: u64,
    recovering: Option<Recovery<'_>>,
) -> Result<Option<Manifest>> {
    let Some(Manifest { checksum, group }) = read_json::<Manifest>(&path.join(GROUP_FILE))? else {
        return Ok(None);
    };
    if checksum != group_checksum(identity, number, &group)?
        || group.readings.is_empty()
        || (group.runs.is_empty()
            && group
                .readings
                .iter()
                .any(|reading| reading.failure.is_none()))
    {
        return Ok(None);
    }
    if let Some(recovery) = recovering {
        let mut lengths = recovery.archive.prepare_cached(&format!(
            "SELECT {CHAIN_LENGTH} FROM revision r
             WHERE r.commit_seq<=?1 AND r.input=?2 AND r.chain=?3",
        ))?;
        for reading in &group.readings {
            let length: Option<u64> = lengths.query_row(
                rusqlite::params![recovery.position.0, reading.input, reading.chain],
                |r| r.get(0),
            )?;
            if length != Some(reading.length) || reading.length == 0 {
                return Ok(None);
            }
        }
    }
    for (run, expected) in group.runs.iter().enumerate() {
        let run = path.join(run_name(number, run));
        if let Some(recovery) = recovering {
            if !expected.matches(&run, recovery.stop)? {
                return Ok(None);
            }
        } else {
            match fs::metadata(run) {
                Ok(stat) if stat.is_file() && stat.len() == expected.length => {}
                Ok(_) => return Ok(None),
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
                Err(error) => return Err(error.into()),
            }
        }
    }
    // Decoding can add blobs after the cut. A restored archive can have
    // the matching input prefix and still lack one of these outputs.
    if let Some(recovery) = recovering {
        let mut known = recovery
            .archive
            .prepare_cached("SELECT size FROM blob WHERE hash=?1")?;
        for part in &group.decoded {
            let mut rows = known.query([part.hash.0.as_slice()])?;
            match rows.next()? {
                Some(row) if row.get::<_, u64>(0)? == part.size => {}
                _ => return Ok(None),
            }
        }
    }
    Ok(Some(Manifest { checksum, group }))
}

fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> Result<Option<T>> {
    match fs::read(path) {
        Ok(data) => Ok(serde_json::from_slice(&data).ok()),
        Err(error)
            if matches!(
                error.kind(),
                std::io::ErrorKind::NotFound
                    | std::io::ErrorKind::IsADirectory
                    | std::io::ErrorKind::NotADirectory
            ) =>
        {
            Ok(None)
        }
        Err(error) => Err(error.into()),
    }
}

fn write_json(path: &Path, value: &impl Serialize) -> Result<()> {
    let mut file = File::create(path)?;
    serde_json::to_writer(&mut file, value)?;
    file.sync_all()?;
    Ok(())
}

/// The source rows on which a sealed reading depends. In-place continuations
/// keep the original revision's position while increasing its length and
/// changing file times. Hash the length bounded by the cut's extents as
/// planning does, and hash the original extent hashes rather than rereading
/// their content-addressed bytes. Alternate text and other projections are
/// read anew when the disposable index is built.
fn input_prefix(conn: &rusqlite::Connection, position: Position) -> Result<String> {
    let mut hash = blake3::Hasher::new();
    let mut encoded = Vec::new();
    let chain_lengths = format!(
        "SELECT r.input,r.chain,{CHAIN_LENGTH} FROM revision r
         WHERE r.commit_seq<=?1 GROUP BY r.input,r.chain ORDER BY r.input,r.chain",
    );
    for sql in [
        "SELECT i.id,i.origin FROM input i WHERE EXISTS
           (SELECT 1 FROM revision r WHERE r.input=i.id AND r.commit_seq<=?1)
         ORDER BY i.id",
        "SELECT input,number,produced,chain,seen_at,commit_seq
         FROM revision WHERE commit_seq<=?1 ORDER BY input,number",
        &chain_lengths,
        "SELECT * FROM chain WHERE commit_seq<=?1 ORDER BY input,number",
        "SELECT * FROM extent WHERE commit_seq<=?1 ORDER BY input,chain,offset",
        "SELECT * FROM observation WHERE commit_seq<=?1 ORDER BY id",
        "SELECT m.* FROM observation_container m JOIN observation o ON o.id=m.observation_id
         WHERE o.commit_seq<=?1 ORDER BY m.observation_id",
    ] {
        hash.update(sql.as_bytes());
        let mut statement = conn.prepare(sql)?;
        let columns = statement.column_count();
        let mut rows = statement.query([position.0])?;
        while let Some(row) = rows.next()? {
            encoded.clear();
            for column in 0..columns {
                encode_row(&[row.get_ref(column)?], &mut encoded);
            }
            hash.update(&(encoded.len() as u64).to_be_bytes());
            hash.update(&encoded);
        }
        hash.update(&0_u64.to_be_bytes());
    }
    Ok(hash.finalize().to_hex().to_string())
}
