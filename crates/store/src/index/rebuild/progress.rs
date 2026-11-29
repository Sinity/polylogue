//! The load boundary and assembly position of a private rebuild.

use super::load::Loaded;
use super::worker::GroupKeys;
use crate::archive::writer::Position;
use crate::cancellation::Cancellation;
use crate::index::file::{self, Paths};
use crate::sorted_runs::{Merger, RunChecksum};
use crate::{Result, StoreError};
use rusqlite::Connection;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, HashSet};
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Write as _};
use std::path::PathBuf;

/// Changes when a loaded stream or saved assembly position is interpreted differently.
const FORMAT: u32 = 1;
const LOAD: &str = "build_loaded";
const ASSEMBLY: &str = "build_assembly";
const COMPOSITION: &str = "composition.run";
const TEXTS: &str = "texts.run";
const MANIFEST: &str = "manifest.json";

#[derive(Deserialize, Serialize)]
struct Load {
    format: u32,
    cut: String,
    position: Position,
    versions: std::collections::BTreeMap<String, String>,
    groups: GroupKeys,
    fallback: BTreeSet<String>,
    shared_events: HashSet<String>,
    composition: RunChecksum,
    texts: RunChecksum,
}

#[derive(Default, Deserialize, Serialize)]
pub(super) struct Assembly {
    pub links_and_documents: bool,
    pub last_session: Option<String>,
    pub streamed: u64,
    pub fallback: usize,
    pub finished: bool,
    #[serde(default)]
    pub finalized: bool,
}

impl Assembly {
    pub fn read(index: &Connection) -> Result<Self> {
        let saved: Option<String> = crate::meta_get(index, ASSEMBLY)?;
        let assembly: Self = saved
            .as_deref()
            .map(serde_json::from_str)
            .transpose()?
            .unwrap_or_default();
        if assembly.finalized && !assembly.finished {
            return Err(StoreError::stored_data(
                "the main index was finalized before assembly finished",
            ));
        }
        Ok(assembly)
    }

    pub fn record(&self, index: &Connection) -> Result<()> {
        crate::meta_set(index, ASSEMBLY, serde_json::to_string(self)?)
    }
}

pub(super) struct SealedLoad {
    directory: PathBuf,
    load: Load,
}

impl SealedLoad {
    pub fn seal(
        index: &Connection,
        paths: &Paths,
        mut loaded: Loaded,
        position: Position,
        cut: &str,
        stop: &Cancellation,
    ) -> Result<Self> {
        let partial = paths.dir.join("loading");
        file::remove_tree(&partial)?;
        fs::create_dir(&partial)?;
        let composition = loaded.merged.seal(&partial.join(COMPOSITION), stop)?;
        let texts = loaded.texts.seal(&partial.join(TEXTS), stop)?;
        let load = Load {
            format: FORMAT,
            cut: cut.to_owned(),
            position,
            versions: crate::summary::current_versions()?,
            groups: loaded.groups,
            fallback: loaded.fallback,
            shared_events: loaded.shared_events,
            composition,
            texts,
        };
        let manifest = partial.join(MANIFEST);
        let mut write = BufWriter::new(File::create(&manifest)?);
        serde_json::to_writer(&mut write, &load)?;
        write.flush()?;
        write.get_ref().sync_all()?;
        let digest = blake3::Hasher::new()
            .update_reader(File::open(&manifest)?)?
            .finalize();
        file::sync_directory(&partial)?;
        // SQLite has committed the load with full synchronization. An open
        // needs both this record and the manifest this attempt sealed.
        crate::meta_set(index, LOAD, digest.to_hex().as_str())?;
        file::remove_tree(&paths.loaded)?;
        fs::rename(&partial, &paths.loaded)?;
        file::sync_directory(&paths.dir)?;
        Ok(Self {
            directory: paths.loaded.clone(),
            load,
        })
    }

    pub fn reopen(
        index: &Connection,
        paths: &Paths,
        position: Position,
        cut: &str,
        stop: &Cancellation,
    ) -> Result<Option<Self>> {
        let Some(saved) = crate::meta_get(index, LOAD)? else {
            return Ok(None);
        };
        let manifest = paths.loaded.join(MANIFEST);
        let open = match File::open(&manifest) {
            Ok(file) => file,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(error.into()),
        };
        let digest = blake3::Hasher::new().update_reader(open)?.finalize();
        if digest.to_hex().as_str() != saved {
            return Ok(None);
        }
        let Ok(load) = serde_json::from_reader::<_, Load>(BufReader::new(File::open(manifest)?))
        else {
            return Ok(None);
        };
        if load.format != FORMAT
            || load.cut != cut
            || load.position != position
            || load.versions != crate::summary::current_versions()?
            || !load
                .composition
                .matches(&paths.loaded.join(COMPOSITION), stop)?
            || !load.texts.matches(&paths.loaded.join(TEXTS), stop)?
        {
            return Ok(None);
        }
        Ok(Some(Self {
            directory: paths.loaded.clone(),
            load,
        }))
    }

    pub fn into_streams(
        self,
        memory: usize,
        io: std::sync::Arc<crate::sorted_runs::RunIo>,
    ) -> Result<Loaded> {
        let Self { directory, load } = self;
        Ok(Loaded {
            merged: Merger::open_with_io(
                vec![directory.join(COMPOSITION)],
                &directory,
                memory,
                Some(io.clone()),
            )?,
            texts: Merger::open_with_io(vec![directory.join(TEXTS)], &directory, memory, Some(io))?,
            fallback: load.fallback,
            shared_events: load.shared_events,
            groups: load.groups,
        })
    }
}

/// Records a not-yet-placed event in the same commit as its composition batch.
pub(super) fn defer_events(index: &Connection, events: &[(Option<String>, String)]) -> Result<()> {
    let mut insert = index.prepare_cached("INSERT INTO build_deferred_event VALUES (?1,?2)")?;
    for (session, event) in events {
        insert.execute(rusqlite::params![session, event])?;
    }
    Ok(())
}

pub(super) fn deferred_events(index: &Connection) -> Result<Vec<(Option<String>, String)>> {
    Ok(index
        .prepare_cached("SELECT session_id,event_id FROM build_deferred_event")?
        .query_map([], |row| Ok((row.get(0)?, row.get(1)?)))?
        .collect::<rusqlite::Result<_>>()?)
}

pub(super) fn open_events(index: &Connection) -> Result<()> {
    index.execute_batch(
        "CREATE TABLE IF NOT EXISTS build_deferred_event(session_id TEXT, event_id TEXT NOT NULL) STRICT;",
    )?;
    Ok(())
}

pub(super) fn clear_events(index: &Connection) -> Result<()> {
    index.execute_batch("DROP TABLE IF EXISTS build_deferred_event")?;
    Ok(())
}

/// The installed index no longer needs its private progress.
pub(crate) fn clear(index: &Connection) -> Result<()> {
    index.execute("DELETE FROM meta WHERE key IN (?1,?2)", [LOAD, ASSEMBLY])?;
    Ok(())
}
