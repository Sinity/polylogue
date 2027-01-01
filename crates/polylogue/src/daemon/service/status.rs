//! One typed status constructor over current archive and runtime observations.
//!
//! The log retains events after work ends. Thread guards describe nested
//! work and SQL open right now, including waits with no measurable total.
//! A progress stage can span several of those threads. Request timings
//! follow the request across readers and survive its deadline. Loop phase
//! sums cover repeated steps between idle points, including short steps
//! that the live view coalesces.
use super::Daemon;
use crate::protocol::ProductCode as _;
use polylogue_model::LockExt as _;
use polylogue_model::missing::{Missing, MissingKind, folded, stages};
use polylogue_store::activity::Stage;

/// After commits, the snapshot is read again once the reader has been free
/// for `REFRESH_PAUSES` times as long as its last read took, and at most
/// this long after that read ended. Reading it after every commit kept a
/// reader on an earlier state of the index log nearly all the time during
/// a re-parse, and the writer's copy of the log waited for it; a pause in
/// proportion to the read keeps the reader on the log for at most a fifth
/// of the time. An archive in use commits several times a second, so even a
/// read of milliseconds is followed by a pause of `REFRESH_LEAST`, unless a
/// caller waits for commits the snapshot does not show ([`StatusSnapshot::want`]).
pub(crate) const REFRESH_GAP: std::time::Duration = std::time::Duration::from_secs(5);
const REFRESH_LEAST: std::time::Duration = std::time::Duration::from_secs(1);
const REFRESH_PAUSES: u32 = 4;

/// The responses of unknown cost are read again at most this often: on a
/// large archive the read takes minutes.
const UNPRICED_EVERY: std::time::Duration = std::time::Duration::from_secs(600);

/// What the status worker reads from the index after content or authored
/// changes. A status request reads only memory and never waits for a reader,
/// the writer's lock or a query whose cost grows with the archive.
struct Snapshot {
    scope: polylogue_store::ReadScopeToken,
    read_at: polylogue_model::Timestamp,
    /// The writer's commit count loaded before its reader opened: the
    /// snapshot shows at least those commits.
    commits_read: u64,
    missing_context: Result<crate::protocol::status::MissingContext, String>,
    store: Result<polylogue_store::Status, String>,
    notices: Result<crate::protocol::status::Notices, String>,
    running: Result<polylogue_store::RunningCandidates, String>,
    /// Each subscription limit's current window as of `read_at`.
    quota: Result<Vec<polylogue_store::measure::quota::CurrentWindow>, String>,
    /// Models of the last seven days the price catalog does not know.
    unpriced_models: Result<Vec<polylogue_store::measure::UnpricedModel>, String>,
    /// When `unpriced_models` was read.
    unpriced_read: std::time::Instant,
    /// What the index has not caught up on.
    missing: polylogue_store::Result<Vec<Missing>>,
    /// Every stored file's state by origin.
    files: Result<polylogue_store::read::FileCounts, String>,
    /// The newest of the chains whose parse failed, with the reason its
    /// states hold.
    failed: Result<Option<polylogue_store::read::FailedChain>, String>,
    side_files: Result<Vec<polylogue_store::read::SideFiles>, String>,
    origins: Result<Vec<polylogue_store::read::OriginSessions>, String>,
    /// Source observations have their own read failures and no index cut.
    source_walks: Result<Vec<polylogue_model::capture::FileWalk>, String>,
    drive_token_missing: bool,
    drive_revisions: crate::protocol::status::DriveRevisions,
}

impl Snapshot {
    /// Each part is read in a read of its own (the reader restarts between
    /// them), so no read is held for longer than one part takes. Each part
    /// shows at least the `commits_read` commits.
    fn read(d: &Daemon, reader: &polylogue_store::Reader<'_>, commits_read: u64) -> Self {
        let read_at = d.clock.now();
        let now = read_at.as_millisecond();
        let contracts = polylogue_engine::parser_contracts();
        let text = |error: polylogue_store::StoreError| error.to_string();
        // These reads publish independent observations. A failed restart
        // can keep the older snapshot pinned, but it still covers commits_read.
        let restart = || {
            if let Err(error) = reader.restart() {
                polylogue_store::log!(warning, "restarting the status reader: {error}");
            }
        };
        let scope = reader.scope_token();
        let store = reader.status().map_err(text);
        let (files, missing) = match reader.file_counts(&contracts) {
            Ok(files) => {
                let pending = store.as_ref().ok().map(|s| s.summaries_pending);
                let missing = reader.status_missing(&files, pending);
                (Ok(files), missing)
            }
            Err(error) => (Err(error.to_string()), Err(error)),
        };
        restart();
        let missing_context =
            crate::hook::missing_context(reader).map_err(|error| error.to_string());
        restart();

        let notices = crate::notices::recent(reader, now).map_err(text);
        restart();
        let running = reader.running_candidates(now).map_err(text);
        restart();
        let quota = polylogue_store::measure::quota::current_cached(
            reader,
            now,
            &crate::daemon::measure::embedded_quota_limits(),
            &mut d.status_snapshot.quota.locked(),
        )
        .map_err(text);
        restart();
        let previous = match d.status_snapshot.latest() {
            LatestSnapshot::Read(previous)
                if previous.unpriced_models.is_ok()
                    && previous.unpriced_read.elapsed() < UNPRICED_EVERY =>
            {
                Some(previous)
            }
            _ => None,
        };
        let (unpriced_models, unpriced_read) = match previous {
            Some(previous) => (previous.unpriced_models.clone(), previous.unpriced_read),
            None => {
                let models = polylogue_store::measure::unpriced_models_since(
                    reader,
                    now - crate::protocol::status::UNPRICED_WINDOW_MS,
                )
                .map_err(text);
                restart();
                (models, std::time::Instant::now())
            }
        };
        let failed = reader
            .failed_chains(1)
            .map(|mut newest| newest.pop())
            .map_err(text);
        restart();
        let side_files = reader.side_files().map_err(text);
        restart();
        let source_walks = d.archive.source_walks().map_err(text);
        let origins = source_walks
            .as_ref()
            .map_err(Clone::clone)
            .and_then(|walks| reader.sources(walks, now).map_err(text));
        restart();
        Self {
            scope,
            read_at: read_at.into(),
            commits_read,
            missing_context,
            store,
            notices,
            running,
            quota,
            unpriced_models,
            unpriced_read,
            files,
            failed,
            side_files,
            origins,
            source_walks,
            drive_token_missing: polylogue_engine::collectors::drive::needs_authorization(
                &d.state_dir,
            ),
            drive_revisions: match polylogue_engine::collectors::drive::revision_coverage(
                &d.state_dir,
            ) {
                Ok(Some(undownloadable)) => {
                    crate::protocol::status::DriveRevisions::Observed { undownloadable }
                }
                Ok(None) => crate::protocol::status::DriveRevisions::NotObserved,
                Err(error) => crate::protocol::status::DriveRevisions::Unavailable {
                    error: error.to_string(),
                },
            },
            missing,
        }
    }
}

/// The latest [`Snapshot`], or since when there is none.
#[derive(Clone)]
enum LatestSnapshot {
    Read(std::sync::Arc<Snapshot>),
    NotRead(crate::protocol::status::NotReadSince),
}

/// The latest snapshot, replaced whole after content or authored changes.
pub(crate) struct StatusSnapshot {
    latest: std::sync::Mutex<LatestSnapshot>,
    quota: std::sync::Mutex<polylogue_store::measure::quota::CurrentQuotaSamples>,
    /// Each kind of pending work's samples, for the time left.
    progress: std::sync::Mutex<super::time_left::Samples>,
    /// When the last read ended, and how long it took.
    read_end: std::sync::Mutex<Option<(std::time::Instant, std::time::Duration)>>,
    /// The commits a waiting caller's answer is to show.
    wanted: std::sync::atomic::AtomicU64,
    /// Wakes the worker that reads the snapshot; none before it starts.
    worker: std::sync::OnceLock<std::sync::mpsc::SyncSender<()>>,
}

/// A stored file can still be waiting to be parsed. Until then a missing
/// session is not evidence that it ended.
fn shows_catch_up(missing: &[Missing]) -> bool {
    missing.iter().any(|item| {
        matches!(
            item.kind,
            MissingKind::FilesNotRead
                | MissingKind::FilesReadAgain
                | MissingKind::FilesBeingCounted
                | MissingKind::IndexBuilding
        )
    })
}

/// Whether stored files are still being read, as `reader`'s own snapshot
/// shows it rather than the cached status snapshot: what a decision that
/// acts on it reads (closing deliveries, resuming, starting another
/// instance). Counts that cannot be read count as catching up, which defers
/// the act.
pub(crate) fn catching_up_in(reader: &polylogue_store::Reader<'_>) -> bool {
    reader
        .missing(&polylogue_engine::parser_contracts(), None)
        .map_or(true, |missing| shows_catch_up(&missing))
}

impl Default for StatusSnapshot {
    fn default() -> Self {
        Self {
            latest: std::sync::Mutex::new(LatestSnapshot::NotRead(
                crate::protocol::status::NotReadSince::Start,
            )),
            quota: Default::default(),
            progress: Default::default(),
            read_end: Default::default(),
            wanted: Default::default(),
            worker: Default::default(),
        }
    }
}

impl StatusSnapshot {
    /// Reads a new snapshot from `reader`, opened after the writer had made
    /// `commits_read` commits, and publishes it. The lock is held only for
    /// the in-memory publication, never during the archive read.
    pub(crate) fn refresh(
        &self,
        d: &Daemon,
        reader: &polylogue_store::Reader<'_>,
        commits_read: u64,
    ) {
        let started = std::time::Instant::now();
        let snapshot = std::sync::Arc::new(Snapshot::read(d, reader, commits_read));
        {
            let mut latest = self.latest.locked();
            if snapshot.scope.check().is_err() {
                return;
            }
            let facts = polylogue_store::writer::facts();
            let store = snapshot.store.as_ref().ok();
            let mut progress = self.progress.locked();
            let measured = super::time_left::measure(
                snapshot.files.as_ref().ok(),
                store.and_then(|store| store.totals).map(|t| t.messages),
                facts.messages,
                store.map(|store| (store.summaries_pending, facts.summaries_finished)),
                store.map(|store| (store.search_pending, store.search_pending_is_minimum)),
                Some(&progress),
            );
            progress.record(std::time::Instant::now(), measured);
            *latest = LatestSnapshot::Read(snapshot);
        }
        crate::daemon::resident::configure(d, reader, self.catching_up());
        let ended = std::time::Instant::now();
        *self.read_end.locked() = Some((ended, ended - started));
        d.status.changed();
    }

    /// When the snapshot is to be read again: once the writer has made more
    /// than the `commits_made` commits the snapshot shows, `REFRESH_PAUSES`
    /// times the last read's length after it ended, at least `REFRESH_LEAST`
    /// unless a caller waits for commits it lacks ([`Self::want`]), and at
    /// most [`REFRESH_GAP`]; never while it shows them all, and at once while
    /// none is read.
    pub(crate) fn due_at(&self, commits_made: u64) -> Option<std::time::Instant> {
        match self.latest() {
            LatestSnapshot::Read(snapshot) if snapshot.commits_read >= commits_made => None,
            LatestSnapshot::Read(snapshot) => {
                let wanted = self.wanted.load(std::sync::atomic::Ordering::Acquire);
                let least = if snapshot.commits_read < wanted {
                    std::time::Duration::ZERO
                } else {
                    REFRESH_LEAST
                };
                Some(
                    self.read_end
                        .locked()
                        .map_or_else(std::time::Instant::now, |(end, took)| {
                            end + (took * REFRESH_PAUSES).clamp(least, REFRESH_GAP)
                        }),
                )
            }
            LatestSnapshot::NotRead(_) => Some(std::time::Instant::now()),
        }
    }

    /// Has a snapshot that shows `commits_made` commits read without the
    /// pause of `REFRESH_LEAST`, for a caller that waits for it. A reply
    /// that does not wait never asks.
    pub(crate) fn want(&self, commits_made: u64) {
        let before = self
            .wanted
            .fetch_max(commits_made, std::sync::atomic::Ordering::AcqRel);
        if before < commits_made
            && let Some(worker) = self.worker.get()
        {
            // A full queue already wakes the worker; a closed one has none.
            worker.try_send(()).ok();
        }
    }

    /// Names what wakes the worker that reads the snapshot.
    pub(crate) fn read_by(&self, worker: std::sync::mpsc::SyncSender<()>) {
        self.worker.set(worker).ok();
    }

    /// Whether stored files are still being read: never read, read again by
    /// an updated reader, an index being filled, or sessions put together
    /// again. Assumed until a snapshot says otherwise. A live file's new
    /// lines are not this. The snapshot can be up to [`REFRESH_GAP`] and a
    /// read old: this is for display and for planning; a decision that acts
    /// on it reads [`catching_up_in`] instead.
    pub(crate) fn catching_up(&self) -> bool {
        match self.latest() {
            LatestSnapshot::Read(snapshot) => snapshot
                .missing
                .as_ref()
                .map_or(true, |missing| shows_catch_up(missing)),
            LatestSnapshot::NotRead(_) => true,
        }
    }

    /// One row for each piece of work in hand: every one of `stages`, with
    /// its progress in the unit the samples measure it in, the work left with
    /// no stage running, and on each what `missing` says replies lack until it
    /// ends. While the index is `filling` from empty, parsing is what every
    /// reply lacks.
    pub(crate) fn work(
        &self,
        stages: Vec<Stage>,
        missing: &[Missing],
        filling: bool,
        now_ms: i64,
    ) -> Vec<Stage> {
        let mut rows = stages;
        let now = std::time::Instant::now();
        for measured in self.progress.locked().rows(now, now_ms) {
            let row = under_way(&mut rows, &measured.name);
            if measured.total.is_some() || row.unit.is_none() {
                *row = Stage {
                    reason: row.reason.take(),
                    started: row.started,
                    last_progress: row.last_progress.or(measured.last_progress),
                    subject: row.subject.take(),
                    reached: row.reached,
                    children: std::mem::take(&mut row.children),
                    ..measured
                };
            }
        }
        for item in missing {
            // A fill says itself that not every file is counted yet.
            if !(filling && item.kind == MissingKind::FilesBeingCounted) {
                let row = under_way(&mut rows, item.stage());
                row.missing.push(item.clone());
            }
        }
        if filling {
            under_way(&mut rows, stages::PARSING);
        }
        for row in rows.iter_mut().filter(|row| row.ended.is_none()) {
            let filled = (filling && row.name == stages::PARSING).then_some(row.reached);
            row.missing = folded(std::mem::take(&mut row.missing), filled);
        }
        rows
    }

    /// The index was replaced (a new empty index, or a group emptied for
    /// recompute): its figures are not read yet until the next snapshot.
    pub(crate) fn clear(&self, d: &Daemon) {
        *self.latest.locked() =
            LatestSnapshot::NotRead(crate::protocol::status::NotReadSince::Install);
        *self.progress.locked() = Default::default();
        d.status.changed();
    }

    /// Whether a snapshot has been read since the daemon started or the index was last replaced.
    #[cfg(test)]
    pub(crate) fn is_read(&self) -> bool {
        matches!(self.latest(), LatestSnapshot::Read(_))
    }

    /// The commits the latest snapshot shows; zero while none is read.
    fn commits_read(&self) -> u64 {
        match self.latest() {
            LatestSnapshot::Read(snapshot) => snapshot.commits_read,
            LatestSnapshot::NotRead(_) => 0,
        }
    }

    fn latest(&self) -> LatestSnapshot {
        let latest = self.latest.locked().clone();
        if let LatestSnapshot::Read(snapshot) = &latest
            && snapshot.scope.check().is_err()
        {
            return LatestSnapshot::NotRead(crate::protocol::status::NotReadSince::Install);
        }
        latest
    }
}

/// Status from the latest snapshot and the daemon's own state; degraded
/// when the index is not current. `vectors` are the counts a deep request
/// read, or why they could not be read.
pub(super) fn answer(
    d: &Daemon,
    vectors: Option<Result<polylogue_store::vectors::VectorStatus, String>>,
    whole_log: bool,
    details: bool,
) -> command_surface::Answer<crate::protocol::status::Answer> {
    use crate::protocol::status::FiguresFrom;
    // Counted first, so a change while the answer is composed counts after it.
    let changes = d.status.changes();
    let parts = StatusParts {
        vectors,
        whole_log,
        details,
        changes,
    };
    let mut answer = match d.status_snapshot.latest() {
        LatestSnapshot::Read(snapshot) => compose(
            d,
            FiguresFrom::Snapshot {
                read_at: snapshot.read_at,
            },
            Some(snapshot.as_ref()),
            parts,
        ),
        LatestSnapshot::NotRead(since) => {
            compose(d, FiguresFrom::NotReadYet { since }, None, parts)
        }
    };
    headline::set(&mut answer, d.clock.now_ms());
    answer
}

/// What a status request asked for beside the daemon's state.
struct StatusParts {
    /// The counts a deep request read, or why they could not be read.
    vectors: Option<Result<polylogue_store::vectors::VectorStatus, String>>,
    whole_log: bool,
    details: bool,
    /// The changes counted before the reply was composed.
    changes: u64,
}

/// The row of `rows` for the work `name` not ended yet, added when there is
/// none.
fn under_way<'a>(rows: &'a mut Vec<Stage>, name: &str) -> &'a mut Stage {
    let at = rows
        .iter()
        .position(|row| row.name == name && row.ended.is_none())
        .unwrap_or_else(|| {
            rows.push(Stage {
                name: name.to_owned(),
                ..Stage::default()
            });
            rows.len() - 1
        });
    &mut rows[at]
}

/// The problems status names from the file counts: files that could not be
/// parsed, in one sentence with the path and reason of the newest, and files
/// of an origin this version does not know. Files of a tool with no reader
/// yet are counted in `files`, not here.
fn file_problems(
    files: &polylogue_store::read::FileCounts,
    newest: Option<&polylogue_store::read::FailedChain>,
) -> Vec<String> {
    use polylogue_model::missing::thousands;
    use polylogue_store::read::FileState;
    let mut failed = std::collections::BTreeMap::<&str, u64>::new();
    let mut problems = Vec::new();
    for count in files.counts.iter().filter(|count| count.count > 0) {
        match count.state {
            FileState::Refused | FileState::Failed => {
                *failed.entry(&count.origin).or_default() += count.count;
            }
            FileState::UnknownOrigin => problems.push(format!(
                "{} stored {} of an origin this version does not know ({}); a newer Polylogue stored them",
                thousands(count.count),
                if count.count == 1 { "file is" } else { "files are" },
                count.origin
            )),
            _ => {}
        }
    }
    let total = failed.values().sum::<u64>();
    if total == 0 {
        return problems;
    }
    let named = newest.map_or_else(String::new, |failed| {
        let name = match &failed.path {
            Some(path) => path.display().to_string(),
            None => failed.input.clone(),
        };
        format!("{name}: {}", failed.detail)
    });
    let sentence = if total == 1 {
        let origin = failed.keys().next().copied().unwrap_or_default();
        let named = if named.is_empty() {
            named
        } else {
            format!(": {named}")
        };
        format!(
            "1 {origin} file could not be parsed{named}; it is parsed again when the file or its reader changes"
        )
    } else {
        let origins: Vec<_> = failed
            .iter()
            .map(|(origin, count)| format!("{} {origin}", thousands(*count)))
            .collect();
        let named = if named.is_empty() {
            named
        } else {
            format!(", the newest {named}")
        };
        format!(
            "{} files could not be parsed ({}){named}; they are parsed again when the file or its reader changes",
            thousands(total),
            origins.join(", ")
        )
    };
    problems.insert(0, sentence);
    problems
}

/// One status reply from the daemon's own state, and from `snapshot` when
/// one is read. Without a snapshot (before one is read since the daemon
/// started or the index was replaced) it holds the daemon's own state and
/// its work, has no archive figures, and is degraded.
fn compose(
    d: &Daemon,
    figures_from: crate::protocol::status::FiguresFrom,
    snapshot: Option<&Snapshot>,
    parts: StatusParts,
) -> command_surface::Answer<crate::protocol::status::Answer> {
    let StatusParts {
        vectors,
        whole_log,
        details,
        changes,
    } = parts;
    let now = d.clock.now_ms();
    let loop_status = loop_status(d, details);
    let notice_rules = d.notice_rules.locked().clone();
    let (vectors, vectors_error) = split(vectors);
    let stages = shown_work(polylogue_store::activity::stages(), details);
    let mut problems = Vec::new();
    let missing = match snapshot.map(|snapshot| &snapshot.missing) {
        Some(Ok(missing)) => d.missing_at(missing.clone(), &loop_status),
        Some(Err(problem)) => {
            problems.push(format!("what the index has not caught up on: {problem}"));
            Vec::new()
        }
        None => d.missing_at(Vec::new(), &loop_status),
    };
    problems.extend(
        loop_status
            .last_report
            .errors
            .iter()
            .map(ToString::to_string),
    );
    problems.extend(
        loop_status
            .last_report
            .unreadable_roots
            .iter()
            .map(|path| format!("{}: cannot be read", path.display())),
    );
    let prices = crate::protocol::status::Prices::in_force(
        d.archive.price_hash(),
        &d.archive.price_catalog().version,
        d.config.prices.as_ref().err().cloned(),
    );
    problems.extend(
        prices
            .error
            .as_ref()
            .map(|error| format!("price overrides refused, built-in prices in force: {error}")),
    );
    problems.extend(figures_from.words().map(str::to_owned));
    for stage in &stages {
        if let Some(seconds) = stage.seconds_without_progress(now)
            && seconds >= polylogue_store::activity::STALLED_AFTER
        {
            problems.push(format!(
                "{}: no progress for {}",
                stage.name,
                polylogue_model::missing::minutes(seconds as u64)
            ));
        }
    }
    let settled = snapshot.is_some_and(|snapshot| {
        snapshot.missing.is_ok()
            && snapshot.store.is_ok()
            && snapshot.files.is_ok()
            && missing.is_empty()
            && at_rest(&loop_status)
    });
    // The index records why it started empty until its fill ends. The record
    // is removed without a commit status follows, so a snapshot read before
    // can still hold it: with nothing left to do no fill is running.
    let filling = !settled
        && snapshot
            .and_then(|snapshot| snapshot.store.as_ref().ok())
            .is_some_and(|store| store.index_start.is_some());
    let work = d.status_snapshot.work(stages, &missing, filling, now);
    let index = match d.archive.index_status(&d.writer()) {
        Ok(index) => Some(index),
        Err(error) => {
            problems.push(format!("the installed index: {error}"));
            None
        }
    };
    if let Some(error) = &vectors_error {
        problems.push(format!("vector counts: {error}"));
    }
    let embedding = d.warm.embedding();
    if let Some(fill) = embedding.as_ref().filter(|fill| fill.stopped()) {
        problems.push(format!(
            "embedding stopped: {}",
            fill.reason.as_deref().unwrap_or_default()
        ));
    }
    let certificate_problem = d
        .web
        .locked()
        .as_ref()
        .and_then(|web| web.certificate_problem.clone());
    if let Some(problem) = certificate_problem {
        problems.push(format!("web reader: {problem}"));
    }
    if let Some(reason) = d.web_waiting.locked().clone() {
        problems.push(format!("web reader: {reason}"));
    }
    // Each of the daemon's locks is held for its own read only: a guard
    // taken inside the reply's literal would be held while every later
    // field is composed, and whatever one of those waited on would then
    // hold up everything else that takes the lock, a stop included.
    let web = d.web.locked().clone();
    let pending_writes = pending_writes(d);
    problems.extend(write_problems(&pending_writes));
    let cache = d.warm.summary();
    let memory_use = details.then(|| memory(d, &cache));
    let mut status = crate::protocol::status::Answer {
        headline: headline::unset(),
        archive: Some(d.archive.root.clone()),
        socket: Some(d.address().socket),
        web,
        pid: std::process::id(),
        uptime_seconds: d.started.elapsed().as_secs(),
        version: {
            let mut version = crate::protocol::status::Version::of_this_binary();
            if !details {
                version.parsers.clear();
            }
            version
        },
        previous_run: d.previous_run.clone(),
        prices,
        figures_from,
        changes,
        caught_up: false,
        sources: None,
        work,
        files: None,
        side_files: Vec::new(),
        origins: Vec::new(),
        store: None,
        index,
        totals_error: None,
        quota: Vec::new(),
        quota_error: None,
        vectors,
        vectors_error,
        embedding,
        verification: None,
        pending_writes,
        writes_held: d
            .archive
            .write_hold()
            .held()
            .then(|| polylogue_model::Reason::AuthoredWritesHeld {}.to_string()),
        extensions: d.extensions.locked().clone(),
        session_starts_without_context: None,
        loop_status,
        notice_rules,
        notices: None,
        running: None,
        cache,
        counters: details.then(crate::protocol::status::Counters::now),
        recent_log: recent_log(whole_log, details),
        threads: Vec::new(),
        slow_statements: Vec::new(),
        slow_reads: Vec::new(),
        flight: None,
        memory: memory_use,
    };
    if let Some(snapshot) = snapshot {
        fill_from_snapshot(d, &mut status, snapshot, details, now, &mut problems);
        // The archive can be current while a live writer is still holding
        // records in memory after a failed append.
        status.caught_up = settled
            && status.pending_writes.live_event_lines == 0
            && snapshot.commits_read >= d.writer().commits_made();
    }
    if let Some(fill) = &status.loop_status.slow_fill {
        problems.push(format!("filling the index will take {}", fill.words()));
    }
    // First, so the headline says it whatever else is wrong.
    if let Some(stall) = &status.loop_status.capture_stalled {
        problems.insert(0, headline::capture_stalled(stall, now));
    }
    finish(status, whole_log, details, problems)
}

/// The archive's figures, files, sessions and notices from the snapshot.
fn fill_from_snapshot(
    d: &Daemon,
    status: &mut crate::protocol::status::Answer,
    snapshot: &Snapshot,
    details: bool,
    now: i64,
    problems: &mut Vec<String>,
) {
    match &snapshot.store {
        Ok(store) => {
            let store = crate::protocol::status::Store::from_snapshot(store.clone(), details);
            status.store = Some(store);
        }
        Err(error) => {
            problems.push(format!("archive totals: {error}"));
            status.totals_error = Some(error.clone());
        }
    }
    use crate::protocol::status::{DriveRevisions, SourceCoverage, SourceWalks};
    let walks = SourceWalks::from_observations(
        &snapshot.source_walks,
        details,
        &status.loop_status.last_report.errors,
        &d.config.identity.machine,
        &d.config.identity.host,
    );
    if let SourceWalks::Unavailable { error } = &walks {
        problems.push(format!("source walks: {error}"));
    }
    if let DriveRevisions::Unavailable { error } = &snapshot.drive_revisions {
        problems.push(format!("Drive revision coverage: {error}"));
    }
    // Who never set Drive up lacks nothing.
    let drive_authorization_needed = snapshot.drive_token_missing
        && !matches!(snapshot.drive_revisions, DriveRevisions::NotObserved);
    if drive_authorization_needed {
        problems.push(
            "AI Studio through Drive is no longer authorized; run `polylogue install drive` to go on collecting it"
                .to_owned(),
        );
    }
    status.sources = Some(SourceCoverage {
        watching: d.captures_sources,
        walks,
        drive_authorization_needed,
        drive_revisions: snapshot.drive_revisions.clone(),
    });
    match &snapshot.files {
        Ok(files) => {
            let newest = snapshot.failed.as_ref().ok().and_then(Option::as_ref);
            problems.splice(0..0, file_problems(files, newest));
            if let Err(error) = &snapshot.failed {
                problems.push(format!("failed files: {error}"));
            }
            status.files = Some(files.clone());
        }
        Err(error) => problems.push(format!("file counts: {error}")),
    }
    match &snapshot.side_files {
        Ok(side) => status.side_files = side.clone(),
        Err(error) => problems.push(format!("side files: {error}")),
    }
    match &snapshot.origins {
        Ok(origins) => {
            // A daemon that captures nothing expects no walk.
            for origin in origins
                .iter()
                .filter(|o| o.state == "degraded" || o.state == "stalled" && d.captures_sources)
            {
                problems.push(format!(
                    "{} {} ({})",
                    origin.origin,
                    origin.state,
                    origin.reason.as_deref().unwrap_or("unknown")
                ));
            }
            status.origins = origins.clone();
        }
        Err(error) if snapshot.source_walks.is_ok() => {
            problems.push(format!("source coverage: {error}"))
        }
        Err(_) => {}
    }
    match &snapshot.quota {
        Ok(windows) => {
            status.quota = windows
                .iter()
                .cloned()
                .map(|window| window.at(now))
                .collect();
        }
        Err(error) => {
            problems.push(format!("subscription quota: {error}"));
            status.quota_error = Some(error.clone());
        }
    }
    match &snapshot.unpriced_models {
        Ok(models) => status.prices.unpriced_models = models.clone(),
        Err(error) => problems.push(format!("models without a price: {error}")),
    }
    let notices = match &snapshot.notices {
        Ok(notices) => notices.clone(),
        Err(problem) => {
            problems.push(format!("notices: {problem}"));
            crate::protocol::status::Notices::Unavailable {
                error: problem.clone(),
            }
        }
    };
    status.notices = Some(notices);
    status.running = Some(match &snapshot.running {
        Ok(candidates) => {
            let sessions = candidates.at(now);
            crate::protocol::status::RunningSessions::Measured {
                waiting: sessions
                    .iter()
                    .filter(|s| s.state == polylogue_model::live::LiveState::Waiting)
                    .count(),
                sessions,
            }
        }
        Err(error) => {
            problems.push(format!("running sessions: {error}"));
            crate::protocol::status::RunningSessions::Unavailable {
                error: error.clone(),
            }
        }
    });
    match &snapshot.missing_context {
        Ok(missing) => status.session_starts_without_context = Some(missing.clone()),
        Err(error) => problems.push(format!("sessions started without context: {error}")),
    }
}

/// Adds the threads, slow reads and slow statements to `status`, with each worker's
/// problem among the problems, and gives the reply its outcome: degraded by
/// a problem. Work still to do is no problem: `work` lists it.
fn finish(
    mut status: crate::protocol::status::Answer,
    whole_log: bool,
    details: bool,
    mut problems: Vec<String>,
) -> command_surface::Answer<crate::protocol::status::Answer> {
    status.threads = polylogue_store::activity::threads(crate::protocol::status::STATEMENTS_AFTER);
    status.flight = details.then(crate::daemon::execution::flight::snapshot);
    status.slow_reads = crate::daemon::execution::slow_reads();
    if whole_log {
        status.slow_statements = polylogue_store::activity::slow_statements();
    }
    problems.extend(
        status
            .threads
            .iter()
            .filter_map(|thread| thread.worker.as_ref()?.problem(&thread.name)),
    );
    // Without --details only the threads doing something or with a
    // worker's problem; idle threads are left out.
    if !details {
        status.threads.retain(|thread| {
            !thread.doing.is_empty()
                || !thread.statements.is_empty()
                || thread
                    .worker
                    .as_ref()
                    .is_some_and(|worker| worker.problem(&thread.name).is_some())
        });
    }
    let mut answer = if problems.is_empty() {
        command_surface::Answer::ok(status)
    } else {
        command_surface::Answer::degraded(status, problems)
    };
    if let Some(note) = answer
        .value()
        .and_then(|status| status.sources.as_ref())
        .and_then(|sources| sources.drive_revisions.note())
    {
        answer.envelope.notes.push(note);
    }
    answer
}

/// The status headline while the daemon has work running or a problem
/// stands, `None` when it is up to date: what the service manager's
/// `STATUS=Serving;` line carries (docs/operations.md, Stages).
pub(crate) fn headline(d: &Daemon) -> Option<String> {
    use crate::protocol::status::HeadlineState;
    let answer = answer(d, None, false, false);
    let headline = &answer.value()?.headline;
    (headline.state != HeadlineState::UpToDate)
        .then(|| polylogue_render::terminal::escape(&headline.in_a_line()))
}

/// Answers with `answer` once the status it composes has caught up after
/// `after` changes (any, without it), or when `wait` has passed, within
/// the request's own limit. What the archive holds when the wait begins is
/// waited for, not what live sessions add meanwhile. Each look follows a
/// change to what status reports; nothing is polled.
pub(super) fn wait(
    call: &crate::daemon::handler::Call<'_>,
    wait: std::time::Duration,
    after: Option<u64>,
    answer: impl Fn() -> command_surface::Answer<crate::protocol::status::Answer>,
) -> Result<command_surface::Answer<crate::protocol::status::Answer>, super::Failure> {
    use polylogue_model::Code;
    use polylogue_store::read::limit::ReadLimit;
    // The rule of every wait inside a request (`super::wait`); this one wakes
    // on changes to what status reports rather than on commits.
    let until = super::wait::until(wait, Some(call.limit));
    let through = call.daemon.writer().archive().committed_position();
    // Read under a limit of its own: the request is not bound to the index
    // it first looked at, which can be replaced while it waits.
    let holds = || -> Result<bool, super::Failure> {
        call.limit.child_until(until).scope(|| {
            Ok(call
                .daemon
                .reads
                .reader()?
                .holds(&polylogue_engine::parser_contracts(), &through)?)
        })
    };
    // The commits made when the index was first seen to hold it: the reply's
    // figures are to show them too.
    let mut held = None;
    loop {
        call.limit.check()?;
        let shown = call.daemon.status_snapshot.commits_read();
        let current = answer();
        let Some(status) = current.value() else {
            return Ok(current);
        };
        let seen = status.changes;
        // Lines written since are not waited for.
        let resting = at_rest(&status.loop_status)
            && status
                .missing()
                .all(|item| item.kind == MissingKind::NewLinesNotRead);
        if held.is_none() && resting {
            let made = call.daemon.writer().commits_made();
            held = match holds() {
                Ok(holds) => holds.then_some(made),
                // These pass: it is looked at again after the next change.
                Err(error)
                    if matches!(
                        error.product_code(),
                        Some(
                            Code::ScopeChanged
                                | Code::DeadlineExceeded
                                | Code::Cancelled
                                | Code::IndexBuilding
                                | Code::Busy
                        )
                    ) =>
                {
                    None
                }
                Err(error) => return Err(error),
            };
        }
        let current_enough = status.caught_up || resting && held.is_some_and(|made| shown >= made);
        if std::time::Instant::now() >= until
            || (after.is_none_or(|after| seen > after) && current_enough)
        {
            return Ok(current);
        }
        if !current_enough && at_rest(&status.loop_status) {
            let snapshot = &call.daemon.status_snapshot;
            snapshot.want(held.unwrap_or_else(|| call.daemon.writer().commits_made()));
        }
        ReadLimit::set_stage("status wait");
        call.daemon
            .status
            .wait_past(seen, until, Some(&call.limit.cancellation));
    }
}

/// The vector counts a deep request read, or why they could not be read.
fn split<T>(read: Option<Result<T, String>>) -> (Option<T>, Option<String>) {
    match read {
        Some(Ok(value)) => (Some(value), None),
        Some(Err(error)) => (None, Some(error)),
        None => (None, None),
    }
}

/// The daemon's log records an answer carries: every kept record with
/// `--log`, the newest with `--details`, otherwise the newest warnings,
/// errors and notices of long work, which are what the view shows (progress lines are in `work`).
fn recent_log(whole: bool, details: bool) -> Vec<polylogue_store::log::Record> {
    use polylogue_store::log::{KEPT, Priority, recent};
    let shown = crate::protocol::status::RECENT_LOG;
    if whole {
        return recent(KEPT);
    }
    if details {
        return recent(shown);
    }
    let mut records: Vec<_> = recent(KEPT)
        .into_iter()
        .filter(|record| record.priority != Priority::Info)
        .collect();
    records.drain(..records.len().saturating_sub(shown));
    records
}

/// The stages an answer carries: all of them with `--details`; otherwise
/// every running stage, and of those that ended in the last minute only the
/// newest of each name, without its parts (their times are in the log). A
/// running stage's parts are shown the same way: a stage that runs one part
/// per session or file shows each part name once, not one line per run.
fn shown_work(
    stages: Vec<polylogue_store::activity::Stage>,
    details: bool,
) -> Vec<polylogue_store::activity::Stage> {
    if details {
        return stages;
    }
    let mut shown = newest_ended_of_each_name(stages);
    for stage in &mut shown {
        if stage.ended.is_some() {
            stage.children.clear();
        } else {
            let children = std::mem::take(&mut stage.children);
            stage.children = newest_ended_of_each_name(children);
        }
    }
    shown
}

/// `stages` in their order, with only the newest ended stage of each name.
fn newest_ended_of_each_name(
    stages: Vec<polylogue_store::activity::Stage>,
) -> Vec<polylogue_store::activity::Stage> {
    let mut shown: Vec<polylogue_store::activity::Stage> = Vec::new();
    for stage in stages.into_iter().rev() {
        if stage.ended.is_some()
            && shown
                .iter()
                .any(|kept| kept.ended.is_some() && kept.name == stage.name)
        {
            continue;
        }
        shown.push(stage);
    }
    shown.reverse();
    shown
}

/// The archive's budgeted components with the daemon's decoded content groups,
/// and the process's memory from the kernel's own files.
fn memory(
    d: &Daemon,
    cache: &crate::protocol::status::CacheSummary,
) -> crate::protocol::status::Memory {
    let mut components = d.archive.memory();
    components.push(polylogue_store::memory::Component {
        name: "decoded content groups".into(),
        limit_bytes: Some(polylogue_store::memory::RESIDENT),
        used_bytes: cache
            .resident
            .as_ref()
            .map(|resident| resident.session_bytes + resident.group_bytes),
    });
    if let Some(vectors) = &cache.vectors {
        components.push(polylogue_store::memory::Component {
            name: "embedding vectors".into(),
            limit_bytes: None,
            used_bytes: Some(vectors.memory_bytes),
        });
    }
    crate::protocol::status::Memory {
        components,
        process: polylogue_engine::resources::ProcessMemory::read(
            std::path::Path::new("/proc"),
            std::path::Path::new("/sys/fs/cgroup"),
        ),
    }
}

/// Whether capture and catch-up have nothing in hand and no file stands
/// waiting to be captured.
fn at_rest(status: &polylogue_engine::LoopStatus) -> bool {
    !status.busy && status.capture_stalled.is_none()
}

/// The writes that failed since the daemon started, and what keeps others
/// from being made.
fn write_problems(pending: &crate::protocol::status::PendingWrites) -> Vec<String> {
    [
        (pending.delivery_write_failures, "delivery writes"),
        (pending.mailbox_failures, "mailbox operations"),
        (pending.host_reattachment_failures, "host reattachments"),
    ]
    .into_iter()
    .filter(|(failures, _)| *failures > 0)
    .map(|(failures, what)| {
        format!(
            "{} failed {what} since the daemon started",
            polylogue_render::count_words(failures)
        )
    })
    .chain(
        pending
            .codex_unreachable
            .iter()
            .map(|reason| format!("Codex's app-server does not answer: {reason}")),
    )
    .chain(pending.last_error.clone())
    .collect()
}

fn loop_status(d: &Daemon, details: bool) -> polylogue_engine::LoopStatus {
    let mut status = d.status.get();
    if !details {
        status.last_report.archive_write = Default::default();
    }
    status
}

fn pending_writes(d: &Daemon) -> crate::protocol::status::PendingWrites {
    let delivery_outcomes = d
        .writer()
        .archive()
        .pending_deliveries()
        .iter()
        .filter(|request| {
            matches!(
                request.write,
                polylogue_model::user::UserWrite::DeliveryEvent { .. }
                    | polylogue_model::user::UserWrite::Delivered(_)
            )
        })
        .count() as u64;
    // A test waits here for a status reply about to wait on the spool.
    if let Err(error) = polylogue_store::fault::check("status.live_spool", "") {
        polylogue_store::log!(error, "observing the live spool: {error}");
    }
    let spool = d.live_spool.locked().summary();
    let (live_event_lines, spool_error) = (spool.lines, spool.error);
    crate::protocol::status::PendingWrites {
        delivery_outcomes,
        delivery_write_failures: d
            .acts
            .delivery_write_failures
            .load(std::sync::atomic::Ordering::Relaxed),
        mailbox_failures: d
            .acts
            .mailbox_failures
            .load(std::sync::atomic::Ordering::Relaxed),
        host_reattachment_failures: d
            .acts
            .host_reattachment_failures
            .load(std::sync::atomic::Ordering::Relaxed),
        codex_unreachable: d.acts.codex_reach().reason(),
        live_event_lines,
        last_error: spool_error,
    }
}

/// Keep runtime incompleteness and verification problems in one status
/// answer, whose headline then counts what verification found.
pub(super) fn with_verification(
    d: &Daemon,
    mut status: command_surface::Answer<crate::protocol::status::Answer>,
    checked: command_surface::Answer<polylogue_store::verify::Verification>,
) -> command_surface::Answer<crate::protocol::status::Answer> {
    use command_surface::{Answer, Outcome};
    status.envelope.notes.extend(checked.envelope.notes);
    let (verification, problems) = match checked.outcome {
        Outcome::Ok(found) | Outcome::Empty(found) => (found, Vec::new()),
        Outcome::Degraded { value, missing } => (value, missing),
        Outcome::Error(error) | Outcome::ErrorAfter { error, .. } => {
            return Answer {
                envelope: status.envelope,
                outcome: Outcome::Error(error),
            };
        }
    };
    let (mut value, mut missing) = match status.outcome {
        Outcome::Ok(value) | Outcome::Empty(value) => (value, Vec::new()),
        Outcome::Degraded { value, missing } => (value, missing),
        Outcome::Error(error) | Outcome::ErrorAfter { error, .. } => {
            return Answer {
                envelope: status.envelope,
                outcome: Outcome::Error(error),
            };
        }
    };
    value.verification = Some(verification);
    missing.extend(problems);
    status.outcome = if missing.is_empty() {
        Outcome::Ok(value)
    } else {
        Outcome::Degraded { value, missing }
    };
    headline::set(&mut status, d.clock.now_ms());
    status
}

mod headline;
#[cfg(test)]
pub(crate) use headline::of as headline_of;

#[cfg(test)]
#[path = "status/tests.rs"]
mod tests;
