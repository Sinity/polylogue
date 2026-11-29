//! The index rebuild (docs/architecture.md, one path): a private
//! `index-rebuild/build.db` written by its own connection on its own
//! thread, from the archive as it stood at the rebuild's start. The index
//! writer never writes it; it keeps writing the installed `index.db` when
//! there is a current one, and is stopped and started again on the new file
//! only for the install.
//!
//! A rebuild runs its stages in order ([`RebuildStage`]). The engine parses
//! stored chains on several workers ([`RebuildWorker`]), sealing the sorted
//! files in [`ParseCheckpoints`]. [`Rebuild::finish`] then keys the texts, loads
//! the parse tables, assembles every session, makes the indexes, settles
//! full text and installs the file. Each stage leaves a [`StageRecord`] in
//! the log and in `status`. On reopen, a build can reuse its sealed parse
//! groups, its completed load, and committed assembly batches.
use crate::archive::Archive;
use crate::archive::build_progress::{CountUnit, RebuildMeasurements, StepCount};
use crate::archive::writer::Position;
use crate::index::file::Paths;
use crate::{ConnExt as _, Result, StoreError};
use rusqlite::{Connection, TransactionBehavior};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::time::Instant;

mod assemble;
mod checkpoint;
mod load;
pub(crate) mod progress;
mod worker;
pub use checkpoint::{LocalFileScan, ParseCheckpoints, ParseGroup};
pub use worker::{OpenChain, RebuildWorker};

/// A stage of a rebuild, in the order the stages run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RebuildStage {
    /// Every stored chain read whole by the parse workers into sorted files.
    Parsing,
    /// Inputs, content groups and texts loaded, each text made one row.
    KeyingTexts,
    /// The parse tables loaded in key order.
    LoadingParses,
    /// The deferred indexes needed to assemble sessions from the parse tables.
    BuildingParseIndexes,
    /// Every session assembled from its parses.
    Assembling,
    /// The indexes made after assembly, full-text membership and the
    /// archive's alternate text.
    Indexing,
    /// Pending summary work after assembly and cross-session changes.
    Deriving,
    /// The full-text files finished.
    FullText,
    /// The file synced and installed as `index.db`.
    Installing,
}

impl RebuildStage {
    /// Every stage, in the order a rebuild runs them.
    pub const ALL: [Self; 9] = [
        Self::Parsing,
        Self::KeyingTexts,
        Self::LoadingParses,
        Self::BuildingParseIndexes,
        Self::Assembling,
        Self::Indexing,
        Self::Deriving,
        Self::FullText,
        Self::Installing,
    ];

    /// The stage as `status`, the log and the docs name it.
    pub fn name(self) -> &'static str {
        match self {
            Self::Parsing => "parsing",
            Self::KeyingTexts => "keying texts",
            Self::LoadingParses => "loading parses",
            Self::BuildingParseIndexes => "building parse indexes",
            Self::Assembling => "assembling",
            Self::Indexing => "indexing",
            Self::Deriving => "deriving summaries",
            Self::FullText => "full text",
            Self::Installing => "installing",
        }
    }

    /// What the stage counts as it works, if anything.
    pub fn unit(self) -> Option<CountUnit> {
        match self {
            Self::Parsing => Some(CountUnit::Bytes),
            Self::KeyingTexts | Self::LoadingParses => Some(CountUnit::Records),
            Self::BuildingParseIndexes => Some(CountUnit::Indexes),
            Self::Assembling | Self::Deriving => Some(CountUnit::Sessions),
            Self::Indexing | Self::FullText | Self::Installing => None,
        }
    }
}

/// What one stage of a rebuild did: its own record, logged when it ends and
/// kept for `status` until another rebuild starts.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StageRecord {
    pub stage: RebuildStage,
    /// Wall-clock start and end, in Unix milliseconds.
    pub started_ms: i64,
    pub ended_ms: i64,
    pub seconds: f64,
    /// What the stage handled, in its unit ([`RebuildStage::unit`]): bytes
    /// parsed, records loaded, sessions assembled; zero for a stage that
    /// counts nothing.
    pub items: u64,
    /// Bytes this process read from and wrote to storage during the stage.
    pub bytes_read: u64,
    pub bytes_written: u64,
    /// Cgroup read requests and bytes, summed across all devices and
    /// processes in the group. Separate from process storage-byte deltas.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub device_reads: Option<(u64, u64)>,
    /// The process's peak resident memory during the stage, in bytes; when
    /// `peak_is_stage` is false the system refused to reset the peak and
    /// this is the process's lifetime peak.
    pub peak_memory: u64,
    pub peak_is_stage: bool,
    /// The process's peak resident memory over its life so far.
    pub process_peak_memory: u64,
    /// All process CPU during the phase, including concurrently served work.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpu_seconds: Option<f64>,
    /// Compressed bytes from the rebuild's sorted run file buffers.
    #[serde(default)]
    pub run_bytes_read: u64,
    #[serde(default)]
    pub run_bytes_written: u64,
    /// Time waiting for room to send or for a queued batch to arrive.
    #[serde(default)]
    pub queue_seconds: f64,
    /// Explicit SQLite write transactions on the private build file.
    #[serde(default)]
    pub commits: u64,
    #[serde(default)]
    pub commit_seconds: f64,
    /// Wall time summed over summary calls, including concurrent composers.
    #[serde(default)]
    pub derive_seconds: f64,
}

/// The stage running, and what its record is measured from.
struct Running {
    stage: RebuildStage,
    started_ms: i64,
    started: Instant,
    io: (u64, u64),
    device: Option<(u64, u64)>,
    peak: crate::peak_memory::Stage,
    cpu: Option<f64>,
    run_io: (u64, u64),
    queue: (u64, u64),
    commit: (u64, u64),
    derive: (u64, u64),
    items: u64,
    total: Option<u64>,
}

/// A rebuild in progress: the build file's own connection, the archive
/// position it is built from, and its stages so far.
pub struct Rebuild {
    archive: Archive,
    conn: Connection,
    position: Position,
    cut: Option<String>,
    sealed: Option<progress::SealedLoad>,
    stages: Stages,
}

/// A rebuild's stages: the one running and the records of those ended.
struct Stages {
    archive: Archive,
    measurements: std::sync::Arc<RebuildMeasurements>,
    clock: polylogue_model::WallClock,
    running: Option<Running>,
    records: Vec<StageRecord>,
}

impl Rebuild {
    /// Starts the rebuild the archive's index files say is being written
    /// (`Rebuilding::Writing`), at the archive's present record position,
    /// with its first stage, parsing, running.
    pub fn start(archive: &Archive, clock: polylogue_model::WallClock) -> Result<Self> {
        let (_, position) = crate::index::file::archive_identity(&crate::archive::open_read(
            &archive.archive_db(),
        )?)?;
        Self::start_at(archive, clock, position)
    }

    /// Starts a private build at the given archive position.
    pub fn start_at(
        archive: &Archive,
        clock: polylogue_model::WallClock,
        position: Position,
    ) -> Result<Self> {
        Self::open_at(archive, clock, position, None)
    }

    /// Resumes reusable bulk output only after the parse cut was validated.
    pub fn start_checkpoint(
        archive: &Archive,
        clock: polylogue_model::WallClock,
        checkpoints: &ParseCheckpoints,
    ) -> Result<Self> {
        let identity = checkpoints.results_identity()?;
        Self::open_at(archive, clock, checkpoints.position(), Some(&identity))
    }

    /// Whether the build database and streams match the saved parse results.
    pub fn has_retained_load(&self) -> bool {
        self.sealed.is_some()
    }

    /// Binds the sealed load to all the outcomes of the finished parse plan.
    /// Reusing a load requires those exact results to still be present.
    pub fn prepared(&mut self, checkpoints: &ParseCheckpoints, complete: bool) -> Result<bool> {
        let identity = complete
            .then(|| checkpoints.results_identity())
            .transpose()?;
        if self.sealed.is_some() && self.cut != identity {
            return Err(StoreError::internal(
                "the retained build's parse outcomes changed while preparing it",
            ));
        }
        self.cut = identity;
        Ok(self.sealed.is_none())
    }

    fn open_at(
        archive: &Archive,
        clock: polylogue_model::WallClock,
        position: Position,
        cut: Option<&str>,
    ) -> Result<Self> {
        if !archive.index_build.building() {
            return Err(StoreError::internal("no index rebuild is being written"));
        }
        let paths = Paths::of(&archive.root);
        let (conn, sealed) = if paths.loaded.is_dir() {
            let found = match cut {
                Some(cut) => {
                    crate::archive::index_build::open_writer(archive).and_then(|index| {
                        Ok(progress::SealedLoad::reopen(
                            &index,
                            &paths,
                            position,
                            cut,
                            archive.stop(),
                        )?
                        .map(|sealed| (index, sealed)))
                    })
                }
                None => Ok(None),
            };
            match found {
                Ok(Some((index, sealed))) => (index, Some(sealed)),
                Ok(None) => {
                    crate::archive::index_build::restart(archive, "the saved load did not match")?;
                    (crate::archive::index_build::open_writer(archive)?, None)
                }
                Err(error) if crate::index::file::invalid_index_data(&error) => {
                    crate::archive::index_build::restart(archive, &error.to_string())?;
                    (crate::archive::index_build::open_writer(archive)?, None)
                }
                Err(error) => return Err(error),
            }
        } else {
            (crate::archive::index_build::open_writer(archive)?, None)
        };
        let uri = format!("file:{}?mode=ro", archive.archive_db().display());
        conn.execute("ATTACH DATABASE ?1 AS a", [uri])?;
        crate::source::views(&conn)?;
        let stop = archive.stop().clone();
        conn.progress_handler(1_000, Some(move || stop.is_cancelled()))?;
        let mut rebuild = Self {
            archive: archive.clone(),
            conn,
            position,
            cut: cut.map(str::to_owned),
            sealed,
            stages: Stages {
                archive: archive.clone(),
                measurements: archive.rebuild_measurements(),
                clock,
                running: None,
                records: Vec::new(),
            },
        };
        archive.record_build_plan(&RebuildStage::ALL.map(RebuildStage::name));
        rebuild.stage(RebuildStage::Parsing);
        Ok(rebuild)
    }

    pub fn measurements(&self) -> std::sync::Arc<RebuildMeasurements> {
        self.stages.measurements.clone()
    }

    /// The archive position the rebuild covers: what the archive had
    /// committed when it started. What it commits later reaches the index
    /// by incremental updates once the rebuild is installed.
    pub fn position(&self) -> Position {
        self.position
    }

    /// Installs an export's assets into the build file, before its
    /// sessions are assembled: messages that name an asset find it then.
    pub fn import_assets(&mut self, staged: crate::export_items::ExportItems) -> Result<()> {
        let archive = crate::archive::open_read(&self.archive.archive_db())?;
        crate::assets::install_at(&mut self.conn, &archive, staged, Some(self.position))
    }

    /// Reads this build's sidecar list and the source revisions it covers.
    pub fn pending_asset_sidecars(
        &self,
    ) -> Result<Vec<(String, String, crate::assets::AssetSource)>> {
        crate::assets::pending_sidecars(&self.conn, Some(self.position))
    }

    /// Runs every stage after parsing, from the parse workers' sorted files
    /// `runs` (`parsed` bytes of stored chains read), assembling on `assemblers`
    /// threads, and installs the rebuilt index through `writer`. Returns
    /// every stage's record. A rebuild that fails before its file is ready
    /// can be reopened after a stop from its last completed boundary.
    /// Once ready the index writer owns installation and its retries.
    pub fn finish(
        mut self,
        runs: Vec<PathBuf>,
        parsed: u64,
        assemblers: usize,
        writer: &crate::WriterSender,
    ) -> Result<Vec<StageRecord>> {
        self.stages.set_count(parsed);
        let mut search = None;
        let built = self.build(runs, assemblers, &mut search);
        // The full-text fill's threads read the build file: they end first.
        drop(search);
        let Self {
            archive,
            conn,
            mut stages,
            ..
        } = self;
        let readied = built.and_then(|()| {
            stages.start(RebuildStage::Installing);
            conn.close().map_err(|(_, error)| StoreError::from(error))?;
            crate::archive::index_build::ready(&archive)
        });
        if let Err(error) = readied {
            if archive.stop().is_cancelled() {
                return Err(StoreError::Stopped);
            }
            crate::archive::index_build::restart(&archive, &error.to_string()).map_err(
                |restart| {
                    StoreError::Invalid(format!(
                        "{error}; the failed rebuild could not be discarded: {restart}"
                    ))
                },
            )?;
            return Err(error);
        }
        writer.install()?;
        stages.end();
        Ok(stages.records)
    }

    fn build(
        &mut self,
        runs: Vec<PathBuf>,
        assemblers: usize,
        search: &mut Option<crate::text_rows::SearchFill>,
    ) -> Result<()> {
        let sealed = self.sealed.take();
        let resumed_load = sealed.is_some();
        let (indexes, after_stream) = self.prepare_indexes(!resumed_load)?;
        let mut assembly = if resumed_load {
            progress::Assembly::read(&self.conn)?
        } else {
            progress::Assembly::default()
        };
        if resumed_load {
            let mut reuse = polylogue_model::unpoisoned(self.stages.measurements.reuse.lock());
            reuse.retained_load = true;
            reuse.retained_assembled_sessions = assembly.streamed + assembly.fallback as u64;
            reuse.retained_finalization = assembly.finalized;
        }
        let loaded = if assembly.finished {
            crate::log!(info, "index: resumed after assembly");
            None
        } else {
            let memory = self.archive.memory_budget().side_merge_memory();
            let loaded = match sealed {
                Some(sealed) => {
                    crate::log!(
                        info,
                        "index: resumed loaded parses after {} assembled sessions",
                        assembly.streamed
                    );
                    sealed.into_streams(memory, self.stages.measurements.runs.clone())?
                }
                None => {
                    self.stage(RebuildStage::KeyingTexts);
                    let loaded = self.load(runs)?;
                    if let Some(cut) = &self.cut {
                        progress::SealedLoad::seal(
                            &self.conn,
                            &Paths::of(&self.archive.root),
                            loaded,
                            self.position,
                            cut,
                            self.archive.stop(),
                        )
                        .and_then(|sealed| {
                            crate::fault::check("index.build.after_load", "")?;
                            sealed.into_streams(memory, self.stages.measurements.runs.clone())
                        })?
                    } else {
                        loaded
                    }
                }
            };
            self.stage(RebuildStage::BuildingParseIndexes);
            self.total(indexes.len() as u64);
            self.conn.pragma_update(None, "foreign_keys", true)?;
            self.size_cache(
                (loaded.merged.memory() + loaded.texts.memory()) as u64,
                true,
            )?;
            for sql in &indexes {
                self.archive.stop().check()?;
                self.conn.execute(sql, [])?;
                self.count(1);
            }
            Some(loaded)
        };
        let search_memory = self.archive.memory_budget().search_fill_memory();
        *search = Some(if resumed_load {
            // The load is the only writer of these holder rows. Their
            // maximum key was allocated before any assembly snapshot;
            // AUTOINCREMENT gives later texts keys above it. The index
            // on text_id is available before any search feed starts.
            let text_through = self
                .conn
                .scalar("SELECT coalesce(max(text_id),0) FROM parse_text", [])?;
            crate::text_rows::SearchFill::resume(
                &mut self.conn,
                search_memory,
                self.archive.stop(),
                text_through,
                self.stages.measurements.clone(),
            )?
        } else {
            crate::text_rows::SearchFill::start(
                &self.conn,
                search_memory,
                self.archive.stop(),
                self.stages.measurements.clone(),
            )?
        });
        if let Some(loaded) = loaded {
            self.stage(RebuildStage::Assembling);
            crate::summary::mark_moved_versions(&mut self.conn)?;
            self.assemble(loaded, after_stream, assemblers, &mut assembly)?;
        }
        let paths = Paths::of(&self.archive.root);
        crate::archive::index_build::remove_runs(&paths)?;
        let search = search
            .as_mut()
            .ok_or_else(|| StoreError::internal("a rebuild has no full-text fill"))?;
        if assembly.finalized {
            crate::log!(info, "index: resumed after finalizing the main index");
            search.settle(&self.conn, paths.sorted)?;
        } else {
            self.finish_index(&mut assembly, search, paths.sorted)?;
        }
        self.stage(RebuildStage::FullText);
        let result = search.wait();
        let work = self.stages.measurements.search.snapshot();
        crate::log!(
            info,
            "index: search read {} group requests, decoded {} groups ({} compressed bytes) and committed {} postings in {} batches",
            work.group_requests,
            work.groups_decoded,
            work.compressed_bytes,
            work.postings_written,
            work.commits
        );
        result
    }

    fn finish_index(
        &mut self,
        assembly: &mut progress::Assembly,
        search: &mut crate::text_rows::SearchFill,
        sorted: PathBuf,
    ) -> Result<()> {
        self.stage(RebuildStage::Indexing);
        // The runs are read: what is left of the rebuild is its file's
        // indexes and full text.
        self.size_cache(0, true)?;
        {
            // Assembly wrote assembled rows only: the search membership of
            // every text comes from the blocks now, and from here on
            // membership and the trigram index follow the assembled rows as
            // they do in an installed index.
            let tx = self
                .conn
                .transaction_with_behavior(TransactionBehavior::Immediate)?;
            crate::writer::shown::mark_searched_texts(&tx)?;
            for name in crate::schema::search_trigger_names() {
                tx.execute(&format!("DROP TRIGGER IF EXISTS \"{name}\""), [])?;
            }
            tx.execute_batch(crate::schema::SEARCH_TRIGGERS)?;
            self.stages.measurements.commit.time(|| tx.commit())?;
        }
        search.settle(&self.conn, sorted)?;
        let started = Instant::now();
        self.conn.execute(
            "INSERT INTO tool_call_trigram(tool_call_trigram) VALUES ('rebuild')",
            [],
        )?;
        crate::timing::add(crate::timing::Stage::TrigramIndex, started.elapsed());
        for sql in crate::schema::built_at_end_sql()? {
            self.archive.stop().check()?;
            let started = Instant::now();
            self.conn.execute(&sql, [])?;
            crate::timing::add(crate::timing::Stage::SecondaryIndexes, started.elapsed());
            crate::fault::check("index.deferred", &self.archive.root.to_string_lossy())?;
        }
        self.stage(RebuildStage::Deriving);
        self.finish_summaries()?;
        self.take_in_archive(assembly)?;
        crate::fault::check("index.build.after_finalization", "")
    }

    /// Drops the build file's indexes the load would have to keep in no
    /// order, and returns the statements that make them again: those made
    /// after the load, and those on assembled tables made after the
    /// sessions are appended (see [`worker::SHOWN_TABLES`]).
    fn prepare_indexes(&mut self, fresh: bool) -> Result<(Vec<String>, Vec<String>)> {
        use worker::{
            COMPOSED_IN_ORDER, SHOWN_TABLES, declared_load_indexes, index_target,
            kept_while_composing, kept_while_loading, load_indexes,
        };
        let (mut indexes, mut after_stream) = (Vec::new(), Vec::new());
        // A load drops every index but the one that makes an equal group one
        // row and those it fills in key order.
        if fresh {
            for (name, sql, _) in load_indexes(&self.conn)? {
                if !kept_while_loading(&sql) {
                    self.conn.execute(&format!("DROP INDEX \"{name}\""), [])?;
                }
            }
        }
        let kept = load_indexes(&self.conn)?;
        for (name, sql, table) in declared_load_indexes()? {
            if kept.iter().any(|(held, ..)| *held == name) {
                continue;
            }
            if kept_while_loading(&sql) {
                self.conn.execute(&sql, [])?;
            } else if SHOWN_TABLES.contains(&table.as_str()) && !kept_while_composing(&sql) {
                after_stream.push(sql);
            } else {
                indexes.push(sql);
            }
        }
        // Of the indexes made at the end, those assembly fills in order are
        // made before it.
        for sql in crate::schema::built_at_end_sql()? {
            if index_target(&sql).is_some_and(|(table, first)| {
                SHOWN_TABLES.contains(&table) && COMPOSED_IN_ORDER.contains(&first)
            }) {
                indexes.push(sql);
            }
        }
        Ok((indexes, after_stream))
    }

    /// Settles fallback sessions and the summaries whose inputs reach
    /// across the composer batches, while the file is still private.
    fn finish_summaries(&mut self) -> Result<()> {
        // An interrupted rebuild may carry summaries written by older rules,
        // even when assembly itself has already finished.
        crate::summary::mark_moved_versions(&mut self.conn)?;
        let tx = self
            .conn
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        tx.execute(
            &format!(
                "INSERT INTO summary_due(session_pk,from_order,lineage)
                 SELECT DISTINCT s.pk,X'FF',1 FROM session_link l JOIN session s ON s.id=l.child_id
                 WHERE l.kind IN ({})
                 ON CONFLICT(session_pk) DO UPDATE SET lineage=1,marked=marked+1",
                crate::query::fields::STRUCTURAL_KINDS,
            ),
            [],
        )?;
        // An active path can cross a session boundary through a marker's
        // target or a message's parent. A batch may not have those rows.
        tx.execute(
            "INSERT INTO summary_due(session_pk,from_order)
             SELECT DISTINCT e.session_pk,X'' FROM event e
             JOIN message p ON p.id=e.after_message_id AND p.session_pk<>e.session_pk
             WHERE e.kind IN ('active_leaf','active_path_empty','active_path_unknown')
             UNION
             SELECT DISTINCT e.session_pk,X'' FROM event e
             JOIN message m ON m.session_pk=e.session_pk
             JOIN message p ON p.id=m.parent_id AND p.session_pk<>e.session_pk
             WHERE e.kind='active_leaf'
             ON CONFLICT(session_pk) DO UPDATE SET from_order=X'',marked=marked+1",
            [],
        )?;
        self.stages.measurements.commit.time(|| tx.commit())?;
        self.size_cache(0, false)?;
        let measurements = self.stages.measurements.clone();
        let stages = &mut self.stages;
        crate::summary::finish_build(
            &self.conn,
            self.archive.stop(),
            &measurements,
            &mut |done| stages.count(done),
        )
    }

    /// Takes in what the archive committed up to the rebuild's position
    /// that is not a chain's bytes: the text of alternates. The index writer
    /// follows the archive from that position once the file is installed.
    fn take_in_archive(&mut self, assembly: &mut progress::Assembly) -> Result<()> {
        let tx = self
            .conn
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        crate::alternates::project_through(&tx, Some(self.position))?;
        crate::meta_set(
            &tx,
            crate::index::file::ARCHIVE_POSITION,
            self.position.0.to_string(),
        )?;
        assembly.finalized = true;
        assembly.record(&tx)?;
        self.stages.measurements.commit.time(|| tx.commit())?;
        Ok(())
    }

    fn stage(&mut self, stage: RebuildStage) {
        self.stages.start(stage);
    }

    fn count(&mut self, items: u64) {
        self.stages.count(items);
    }

    fn total(&mut self, total: u64) {
        self.stages.total(total);
    }

    /// Gives the build file's cache what the budget leaves beside `held`
    /// bytes the stage holds of its own and what the process holds already
    /// outside that cache (its other connections' caches, the program, what
    /// the allocator kept). A stage that creates indexes (`sorting`) gives
    /// the cache a third of that: SQLite's sorter keeps records in memory up
    /// to the cache's size beside it, in a buffer that grows by doubling, so
    /// up to twice that while it grows.
    fn size_cache(&self, held: impl TryInto<u64>, sorting: bool) -> Result<()> {
        let held = held.try_into().unwrap_or(u64::MAX);
        let outside =
            crate::peak_memory::status_bytes("VmRSS:").saturating_sub(cache_used(&self.conn));
        let mut mib = self
            .archive
            .memory_budget()
            .build_cache_beside(held.saturating_add(outside));
        if sorting {
            mib = (mib / 3).max(32);
        }
        self.conn.pragma_update(None, "cache_size", -(mib * 1024))?;
        Ok(())
    }
}

impl Stages {
    /// Ends the stage running, if any, and starts `stage`; a stage already
    /// running goes on.
    fn start(&mut self, stage: RebuildStage) {
        if self
            .running
            .as_ref()
            .is_some_and(|running| running.stage == stage)
        {
            return;
        }
        self.end();
        let started_ms = self.clock.now_ms();
        if let Some(since) = polylogue_model::Timestamp::from_unix_ms(started_ms) {
            self.archive.record_build_step(stage.name(), since);
        }
        crate::log!(
            progress,
            "index: started {} at {started_ms} ms",
            stage.name()
        );
        self.running = Some(Running {
            stage,
            started_ms,
            started: Instant::now(),
            io: crate::timing::storage_io("/proc/self/io"),
            device: device_reads(),
            peak: crate::peak_memory::Stage::start(),
            cpu: process_cpu_seconds(),
            run_io: self.measurements.runs.snapshot(),
            queue: self.measurements.queue.snapshot(),
            commit: self.measurements.commit.snapshot(),
            derive: self.measurements.derive.snapshot(),
            items: 0,
            total: None,
        });
        self.report_count();
    }

    /// Ends the stage running: logs its record and keeps it.
    fn end(&mut self) {
        let Some(running) = self.running.take() else {
            return;
        };
        let (read, written) = crate::timing::storage_io("/proc/self/io");
        let device = device_reads()
            .zip(running.device)
            .map(|(now, then)| (now.0.saturating_sub(then.0), now.1.saturating_sub(then.1)));
        let (peak_memory, peak_is_stage) = running.peak.peak();
        let run_io = self.measurements.runs.snapshot();
        let commit = self.measurements.commit.snapshot();
        let seconds_since =
            |after: (u64, u64), before: (u64, u64)| after.1.saturating_sub(before.1) as f64 / 1e9;
        let record = StageRecord {
            stage: running.stage,
            started_ms: running.started_ms,
            ended_ms: self.clock.now_ms().max(running.started_ms),
            seconds: running.started.elapsed().as_secs_f64(),
            items: running.items,
            bytes_read: read.saturating_sub(running.io.0),
            bytes_written: written.saturating_sub(running.io.1),
            device_reads: device,
            peak_memory,
            peak_is_stage,
            process_peak_memory: crate::peak_memory::lifetime(),
            cpu_seconds: process_cpu_seconds()
                .zip(running.cpu)
                .map(|(now, then)| (now - then).max(0.0)),
            run_bytes_read: run_io.0.saturating_sub(running.run_io.0),
            run_bytes_written: run_io.1.saturating_sub(running.run_io.1),
            queue_seconds: seconds_since(self.measurements.queue.snapshot(), running.queue),
            commits: commit.0.saturating_sub(running.commit.0),
            commit_seconds: seconds_since(commit, running.commit),
            derive_seconds: seconds_since(self.measurements.derive.snapshot(), running.derive),
        };
        crate::log!(
            progress,
            "index: {} took {:.1} s; {}process storage {:.1} MB read, {:.1} MB written{}; peak memory {:.0} MB{}, process peak {:.0} MB; ended {} ms, CPU {}, {:.3} s queue wait, {:.3} s in {} private commits, {:.3} s deriving, {} run bytes read and {} written",
            record.stage.name(),
            record.seconds,
            running
                .stage
                .unit()
                .map(|unit| format!("{} {}; ", record.items, unit.word()))
                .unwrap_or_default(),
            record.bytes_read as f64 / 1e6,
            record.bytes_written as f64 / 1e6,
            record
                .device_reads
                .filter(|(reads, _)| *reads > 0)
                .map(|(reads, bytes)| format!(
                    "; cgroup across devices: {reads} reads averaging {:.0} KiB",
                    bytes as f64 / reads as f64 / 1024.
                ))
                .unwrap_or_default(),
            record.peak_memory as f64 / 1e6,
            if record.peak_is_stage {
                ""
            } else {
                " (the process's; its peak could not be reset)"
            },
            record.process_peak_memory as f64 / 1e6,
            record.ended_ms,
            record
                .cpu_seconds
                .map_or_else(|| "unavailable".into(), |cpu| format!("{cpu:.3} s")),
            record.queue_seconds,
            record.commit_seconds,
            record.commits,
            record.derive_seconds,
            record.run_bytes_read,
            record.run_bytes_written,
        );
        self.archive.record_stage(record.clone());
        self.records.push(record);
    }

    /// Adds `items` to the running stage's count.
    fn count(&mut self, items: u64) {
        if let Some(running) = &mut self.running {
            running.items += items;
        }
        crate::activity::progressed();
        self.report_count();
    }

    /// Sets the running stage's count.
    fn set_count(&mut self, items: u64) {
        if let Some(running) = &mut self.running {
            running.items = items;
        }
        self.report_count();
    }

    /// Sets the running stage's total, when it is known before it ends.
    fn total(&mut self, total: u64) {
        if let Some(running) = &mut self.running {
            running.total = Some(total);
        }
        self.report_count();
    }

    fn report_count(&self) {
        let Some(running) = &self.running else {
            return;
        };
        // Parsing is counted by the parse workers as they go.
        if running.stage == RebuildStage::Parsing {
            return;
        }
        if let Some(unit) = running.stage.unit() {
            self.archive.record_build_count(
                running.stage.name(),
                StepCount {
                    done: running.items,
                    total: running.total,
                    unit,
                },
            );
        }
    }
}

/// The bytes `conn`'s page cache holds now.
#[allow(unsafe_code)]
fn cache_used(conn: &Connection) -> u64 {
    let (mut now, mut most) = (0, 0);
    // SAFETY: the handle is `conn`'s own, used on its thread for a read of
    // its statistics, which SQLite keeps per connection.
    let status = unsafe {
        rusqlite::ffi::sqlite3_db_status(
            conn.handle(),
            rusqlite::ffi::SQLITE_DBSTATUS_CACHE_USED,
            &mut now,
            &mut most,
            0,
        )
    };
    if status == rusqlite::ffi::SQLITE_OK {
        now.max(0) as u64
    } else {
        0
    }
}

/// Reads and bytes read from devices by the process or thread's control group,
/// summed over its devices (Linux cgroup v2 `io.stat`).
fn device_reads() -> Option<(u64, u64)> {
    let group = std::fs::read_to_string("/proc/self/cgroup").ok()?;
    let path = group.lines().find_map(|line| line.strip_prefix("0::"))?;
    let stat = std::fs::read_to_string(format!("/sys/fs/cgroup{}/io.stat", path.trim())).ok()?;
    let mut total = (0, 0);
    for field in stat.split_whitespace() {
        if let Some(n) = field.strip_prefix("rios=") {
            total.0 += n.parse::<u64>().ok()?;
        } else if let Some(n) = field.strip_prefix("rbytes=") {
            total.1 += n.parse::<u64>().ok()?;
        }
    }
    Some(total)
}

/// CPU consumed by this process across all threads, independent of wall time.
#[allow(unsafe_code)]
fn process_cpu_seconds() -> Option<f64> {
    let mut usage = std::mem::MaybeUninit::<libc::rusage>::uninit();
    // SAFETY: getrusage initializes the supplied output on success.
    if unsafe { libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) } != 0 {
        return None;
    }
    let usage = unsafe { usage.assume_init() };
    let seconds = |part: libc::timeval| part.tv_sec as f64 + part.tv_usec as f64 / 1e6;
    Some(seconds(usage.ru_utime) + seconds(usage.ru_stime))
}
