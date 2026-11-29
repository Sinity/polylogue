//! One typed status constructor over current archive and runtime observations.
use super::Daemon;
use polylogue_model::LockExt as _;

/// The daemon's mode as status reports it.
fn mode(d: &Daemon) -> crate::protocol::status::Mode {
    match &d.mode {
        super::ModeState::Standalone => crate::protocol::status::Mode::Standalone,
        super::ModeState::Blocked {
            configured,
            path,
            error,
        } => crate::protocol::status::Mode::Blocked {
            configured: configured.map(str::to_owned),
            path: path.clone(),
            error: error.clone(),
        },
    }
}

/// What the scope worker reads from the index after content or authored
/// changes. A status request reads only memory and never waits for a reader,
/// the writer's lock or a query whose cost grows with the archive.
struct Snapshot {
    scope: polylogue_store::ReadScopeToken,
    read_at: polylogue_model::Timestamp,
    /// The writer's commit count loaded before its reader opened: the
    /// snapshot shows at least those commits.
    commits_read: u64,
    missing_context: Option<crate::protocol::status::MissingContext>,
    store: Result<polylogue_store::Status, String>,
    notices: Result<crate::protocol::status::Notices, String>,
    running: Result<polylogue_store::RunningCandidates, String>,
    /// Each subscription limit's current window as of `read_at`.
    quota: Result<Vec<polylogue_store::measure::quota::CurrentWindow>, String>,
    /// The index's completeness.
    reading: polylogue_store::Result<polylogue_model::freshness::ReadCompleteness>,
}

impl Snapshot {
    fn read(d: &Daemon, reader: &polylogue_store::Reader<'_>, commits_read: u64) -> Self {
        let read_at = d.clock.now();
        let now = read_at.as_millisecond();
        let contracts = polylogue_engine::reading_contracts();
        let reading = reader.completeness(&contracts);
        Self {
            scope: reader.scope_token(),
            read_at: read_at.into(),
            commits_read,
            missing_context: crate::hook::missing_context(reader).ok(),
            store: reader.status(&contracts).map_err(|error| error.to_string()),
            notices: serde_json::from_value(crate::signals::recent(reader, now))
                .map_err(|problem| problem.to_string()),
            running: reader
                .running_candidates(now)
                .map_err(|error| error.to_string()),
            quota: polylogue_store::measure::quota::current_cached(
                reader,
                now,
                &crate::daemon::measure::quota_limits(),
                &mut d.status_snapshot.quota.locked(),
            )
            .map_err(|error| error.to_string()),
            reading,
        }
    }
}

/// The latest [`Snapshot`], or since when there is none.
#[derive(Clone)]
enum Latest {
    Read(std::sync::Arc<Snapshot>),
    NotRead(crate::protocol::status::NotReadSince),
}

/// The latest snapshot, replaced whole after content or authored changes.
pub(crate) struct StatusSnapshot {
    latest: std::sync::Mutex<Latest>,
    quota: std::sync::Mutex<polylogue_store::measure::quota::CurrentReadings>,
}

impl Default for StatusSnapshot {
    fn default() -> Self {
        Self {
            latest: std::sync::Mutex::new(Latest::NotRead(
                crate::protocol::status::NotReadSince::Start,
            )),
            quota: Default::default(),
        }
    }
}

impl StatusSnapshot {
    /// Reads a new snapshot from `reader`, opened after the writer had made
    /// `commits_read` commits, and publishes it. The lock is held only for
    /// the swap.
    pub(crate) fn refresh(
        &self,
        d: &Daemon,
        reader: &polylogue_store::Reader<'_>,
        commits_read: u64,
    ) {
        let snapshot = std::sync::Arc::new(Snapshot::read(d, reader, commits_read));
        *self.latest.locked() = Latest::Read(snapshot);
        d.status.changed();
    }

    /// No index can be read while one is built: status answers from the
    /// build's progress, and once it is installed says its figures are not
    /// read yet until the next snapshot.
    pub(crate) fn clear(&self, d: &Daemon) {
        *self.latest.locked() = Latest::NotRead(crate::protocol::status::NotReadSince::Install);
        d.status.changed();
    }

    /// Whether a snapshot has been read since the daemon started or the
    /// last index build began.
    #[cfg(test)]
    pub(crate) fn is_read(&self) -> bool {
        matches!(self.latest(), Latest::Read(_))
    }

    fn latest(&self) -> Latest {
        let latest = self.latest.locked().clone();
        if let Latest::Read(snapshot) = &latest
            && snapshot.scope.check().is_err()
        {
            return Latest::NotRead(crate::protocol::status::NotReadSince::Install);
        }
        latest
    }
}

type Build = (
    polylogue_store::archive::index_build::IndexBuild,
    polylogue_store::archive::build_progress::BuildProgress,
);

fn build_serves_no_index(d: &Daemon, build: &Option<Build>) -> bool {
    build.is_some() && !d.archive.index_files().is_ok_and(|files| files.serves())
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
    use crate::protocol::status::AnswersFrom;
    // Counted first, so a change while the answer is composed counts after it.
    let changes = d.status.changes();
    let build = d.archive.build_progress();
    let parts = Parts {
        vectors,
        whole_log,
        details,
        changes,
    };
    // A snapshot from before a build that serves no index is of an index
    // that can no longer be read.
    if build_serves_no_index(d, &build) {
        return compose(d, AnswersFrom::Build, None, build, parts);
    }
    let snapshot = match d.status_snapshot.latest() {
        Latest::Read(snapshot) => snapshot,
        Latest::NotRead(since) => {
            return compose(d, AnswersFrom::NotReadYet { since }, None, build, parts);
        }
    };
    let reply = compose(
        d,
        AnswersFrom::Snapshot {
            read_at: snapshot.read_at,
        },
        Some(snapshot.as_ref()),
        build,
        parts,
    );
    // A plain wait spans index installs, so validate the snapshot it composed
    // from instead of the scope in use when the request was accepted.
    if snapshot.scope.check().is_ok() {
        return reply;
    }
    let build = d.archive.build_progress();
    let source = if build_serves_no_index(d, &build) {
        AnswersFrom::Build
    } else {
        AnswersFrom::NotReadYet {
            since: crate::protocol::status::NotReadSince::Install,
        }
    };
    let vectors = reply.value().and_then(|status| {
        status
            .vectors
            .clone()
            .map(Ok)
            .or_else(|| status.vectors_error.clone().map(Err))
    });
    compose(
        d,
        source,
        None,
        build,
        Parts {
            vectors,
            whole_log,
            details,
            changes,
        },
    )
}

/// What a status request asked for beside the daemon's state.
struct Parts {
    /// The counts a deep request read, or why they could not be read.
    vectors: Option<Result<polylogue_store::vectors::VectorStatus, String>>,
    whole_log: bool,
    details: bool,
    /// The changes counted before the reply was composed.
    changes: u64,
}

/// One status reply from the daemon's own state, and from `snapshot` when
/// one is read. Without a snapshot (while `index.db` is built and no index
/// can be read, or before a snapshot is read since the daemon started or an
/// index was installed) it holds the daemon's own state and the build's
/// progress, has no archive figures, and is degraded.
fn compose(
    d: &Daemon,
    answers_from: crate::protocol::status::AnswersFrom,
    snapshot: Option<&Snapshot>,
    build: Option<Build>,
    parts: Parts,
) -> command_surface::Answer<crate::protocol::status::Answer> {
    use polylogue_model::freshness::{
        CompletenessDimension, CompletenessReason, CountedReason, IndexFreshness, ReadCompleteness,
        ReadFreshness,
    };
    let Parts {
        vectors,
        whole_log,
        details,
        changes,
    } = parts;
    let now = d.clock.now_ms();
    let loop_status = loop_status(d, details);
    let signals = d.signals.locked().clone();
    let (signals, signals_error) = match serde_json::from_value(signals) {
        Ok(signals) => (signals, None),
        Err(problem) => (None, Some(format!("signals: {problem}"))),
    };
    let (vectors, vectors_error) = split(vectors);
    let freshness = match snapshot.map(|snapshot| &snapshot.reading) {
        Some(Ok(local)) => d.freshness_at(local.clone(), &loop_status),
        Some(Err(_)) => {
            let mut local = ReadCompleteness::empty();
            local.parsing = CompletenessDimension::Unknown(Vec::new());
            local.kept_chains = None;
            local.raw_only_chains = None;
            local.derivation = CompletenessDimension::Unknown(Vec::new());
            local.search = CompletenessDimension::Unknown(Vec::new());
            d.freshness_at(local, &loop_status)
        }
        // Before a snapshot nothing is known; a build names itself, and its
        // session figures are one of its steps.
        None => {
            let building = answers_from == crate::protocol::status::AnswersFrom::Build;
            let dimension = || {
                if building {
                    CompletenessDimension::Incomplete(vec![CountedReason::new(
                        CompletenessReason::IndexBuilding,
                    )])
                } else {
                    CompletenessDimension::Unknown(Vec::new())
                }
            };
            ReadFreshness {
                local: ReadCompleteness {
                    parsing: dimension(),
                    derivation: dimension(),
                    search: dimension(),
                    ..ReadCompleteness::empty()
                },
                sinex: IndexFreshness::Standalone,
            }
        }
    };
    // A failed or refused parse leaves reads up to date, since waiting does
    // not end it; status names it until its bytes or its parser change.
    let mut missing = if snapshot.is_some() {
        freshness.status_notes()
    } else {
        freshness.notes()
    };
    missing.extend(loop_status.last_pass.errors.iter().map(ToString::to_string));
    missing.extend(
        loop_status
            .last_pass
            .unreadable_roots
            .iter()
            .map(|path| format!("{}: unreadable", path.display())),
    );
    if let Some(Err(problem)) = snapshot.map(|snapshot| &snapshot.reading) {
        missing.push(format!("index completeness: {problem}"));
    }
    missing.extend(signals_error);
    missing.extend(answers_from.words().map(str::to_owned));
    let blocked = if let super::ModeState::Blocked { path, error, .. } = &d.mode {
        missing.push(format!("{}: {error}", path.display()));
        true
    } else {
        false
    };
    let Some(snapshot) = snapshot else {
        let index = index_status(d, details);
        return finish(
            d,
            crate::protocol::status::Answer {
                archive: Some(d.archive.root.clone()),
                pid: std::process::id(),
                uptime_seconds: d.started.elapsed().as_secs(),
                answers_from,
                changes,
                caught_up: false,
                store: None,
                index_build: None,
                index,
                build_progress: None,
                totals_error: None,
                quota: Vec::new(),
                quota_error: None,
                vectors,
                vectors_error,
                verification: None,
                pending_writes: pending_writes(d),
                session_starts_without_context: None,
                loop_status,
                signals,
                notices: None,
                running: None,
                warm: d.warm.summary(d.scope.is_loaded()),
                mode: mode(d),
                freshness,
                recent_log: recent_log(whole_log),
                threads: Vec::new(),
                slow_statements: Vec::new(),
            },
            build,
            whole_log,
            blocked,
            missing,
        );
    };
    let (mut store, totals_error) = match &snapshot.store {
        Ok(store) => (
            Some(crate::protocol::status::Store::from_snapshot(
                store.clone(),
                details,
                &loop_status.last_pass.errors,
                &d.config.identity.machine,
            )),
            None,
        ),
        Err(error) => (None, Some(error.clone())),
    };
    if let Some(store) = &mut store {
        for coverage in &mut store.capture_coverage {
            if coverage.machine == d.config.identity.machine {
                coverage.machine.clone_from(&d.config.identity.host);
            }
        }
    }
    let (quota, quota_error) = match &snapshot.quota {
        Ok(windows) => (
            windows
                .iter()
                .cloned()
                .map(|window| window.at(now))
                .collect(),
            None,
        ),
        Err(error) => (Vec::new(), Some(error.clone())),
    };
    let notices = match &snapshot.notices {
        Ok(notices) => notices.clone(),
        Err(problem) => crate::protocol::status::Notices::Unavailable {
            error: problem.clone(),
        },
    };
    let running = match &snapshot.running {
        Ok(candidates) => {
            let sessions = candidates.at(now);
            crate::protocol::status::Running::Measured {
                waiting: sessions
                    .iter()
                    .filter(|s| s.state == polylogue_model::live::LiveState::Waiting)
                    .count(),
                sessions,
            }
        }
        Err(error) => crate::protocol::status::Running::Unavailable {
            error: error.clone(),
        },
    };
    let caught_up = build.is_none()
        && !loop_status.busy
        && !freshness.local.background_work_pending()
        && snapshot.commits_read >= d.writes.as_ref().map_or(0, |writes| writes.commits_made());
    if let Some(error) = &totals_error {
        missing.push(format!("archive totals: {error}"));
    }
    let index = index_status(d, details);
    if let Some(failure) = index
        .as_ref()
        .and_then(|index| index.install_failure.as_ref())
    {
        missing.push(format!("{}: {}", failure.subject, failure.message));
    }
    if let Some(error) = &quota_error {
        missing.push(format!("subscription quota: {error}"));
    }
    if let Some(error) = &vectors_error {
        missing.push(format!("vector counts: {error}"));
    }
    if let crate::protocol::status::Running::Unavailable { error } = &running {
        missing.push(format!("running sessions: {error}"));
    }
    if let crate::protocol::status::Notices::Unavailable { error } = &notices {
        missing.push(format!("notices: {error}"));
    }
    finish(
        d,
        crate::protocol::status::Answer {
            archive: Some(d.archive.root.clone()),
            pid: std::process::id(),
            uptime_seconds: d.started.elapsed().as_secs(),
            answers_from,
            changes,
            caught_up,
            store,
            index_build: None,
            index,
            build_progress: None,
            totals_error,
            quota,
            quota_error,
            vectors,
            vectors_error,
            verification: None,
            pending_writes: pending_writes(d),
            session_starts_without_context: snapshot.missing_context.clone(),
            loop_status,
            signals,
            notices: Some(notices),
            running: Some(running),
            warm: d.warm.summary(d.scope.is_loaded()),
            mode: mode(d),
            freshness,
            recent_log: recent_log(whole_log),
            threads: Vec::new(),
            slow_statements: Vec::new(),
        },
        build,
        whole_log,
        blocked,
        missing,
    )
}

/// Adds the build's progress, the threads and the slow statements to
/// `status`, with each worker's problem among what is `missing`, and gives
/// the reply its outcome.
fn finish(
    d: &Daemon,
    mut status: crate::protocol::status::Answer,
    build: Option<Build>,
    whole_log: bool,
    blocked: bool,
    mut missing: Vec<String>,
) -> command_surface::Answer<crate::protocol::status::Answer> {
    (status.index_build, status.build_progress) = build.unzip();
    status.threads = polylogue_store::activity::threads(crate::protocol::status::STATEMENTS_AFTER);
    if whole_log {
        status.slow_statements = polylogue_store::activity::slow_statements();
    }
    missing.extend(
        status
            .threads
            .iter()
            .filter_map(|thread| thread.worker.as_ref()?.problem(&thread.name)),
    );
    let up_to_date = !blocked && status.freshness.up_to_date() && missing.is_empty();
    capture_note(
        d,
        if up_to_date {
            command_surface::Answer::ok(status)
        } else {
            command_surface::Answer::degraded(status, missing)
        },
    )
}

/// Answers with `answer` once the status it composes has caught up after
/// `after` changes (any, without it), or when `wait` has passed, within
/// the request's own limit. Each look follows a change to what status
/// reports; nothing is polled.
pub(super) fn wait(
    call: &crate::daemon::handler::Call<'_>,
    wait: std::time::Duration,
    after: Option<u64>,
    answer: impl Fn() -> command_surface::Answer<crate::protocol::status::Answer>,
) -> Result<command_surface::Answer<crate::protocol::status::Answer>, super::Failure> {
    use polylogue_store::read::limit::ReadLimit;
    // The rule of every wait inside a request (`super::wait`); this one wakes
    // on changes to what status reports rather than on commits.
    let until = super::wait::until(wait, Some(call.limit));
    loop {
        call.limit.check()?;
        let current = answer();
        let Some(status) = current.value() else {
            return Ok(current);
        };
        let seen = status.changes;
        if (status.caught_up && after.is_none_or(|after| seen > after))
            || std::time::Instant::now() >= until
        {
            return Ok(current);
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

/// The daemon's log records an answer carries.
fn recent_log(whole: bool) -> Vec<polylogue_store::log::Record> {
    polylogue_store::log::recent(if whole {
        polylogue_store::log::KEPT
    } else {
        crate::protocol::status::RECENT_LOG
    })
}

fn loop_status(d: &Daemon, details: bool) -> polylogue_engine::LoopStatus {
    let mut status = d.status.get();
    if !details {
        status.last_pass.archive_write = Default::default();
    }
    status
}

fn capture_note(
    d: &Daemon,
    mut answer: command_surface::Answer<crate::protocol::status::Answer>,
) -> command_surface::Answer<crate::protocol::status::Answer> {
    if polylogue_sources::ai_studio::drive::needs_authorization(&d.archive.root) {
        answer.envelope.notes.push("AI Studio through Drive is not authorized; run `polylogue install drive` to collect it".into());
    }
    answer
}

fn index_status(
    d: &Daemon,
    details: bool,
) -> Option<polylogue_store::archive::index_build::IndexStatus> {
    let mut index = d.archive.index_status().ok()?;
    if !details {
        // Ordinary status reports an active build. Its retained measurements
        // can outlive it, and belong to the explicit detailed reply.
        if matches!(
            index.files.rebuilding,
            polylogue_store::index::file::Rebuilding::No
        ) {
            index.stages.clear();
        }
        index.rebuild_reuse = None;
        index.rebuild_search = None;
    }
    Some(index)
}

fn pending_writes(d: &Daemon) -> crate::protocol::status::PendingWrites {
    let delivery_outcomes = d.writes.as_ref().map_or(0, |writes| {
        writes
            .archive()
            .pending_deliveries()
            .iter()
            .filter(|request| {
                matches!(
                    request.write,
                    polylogue_model::user::UserWrite::DeliveryEvent { .. }
                )
            })
            .count() as u64
    });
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
        live_event_lines,
        last_error: spool_error,
    }
}

/// Keep runtime incompleteness and verification problems in one status answer.
pub(super) fn with_verification(
    mut status: command_surface::Answer<crate::protocol::status::Answer>,
    checked: command_surface::Answer<polylogue_store::verify::Verification>,
) -> command_surface::Answer<crate::protocol::status::Answer> {
    use command_surface::{Answer, Outcome};
    status.envelope.notes.extend(checked.envelope.notes);
    let (verification, problems) = match checked.outcome {
        Outcome::Ok(found) | Outcome::Empty(found) => (found, Vec::new()),
        Outcome::Degraded { value, missing } => (value, missing),
        Outcome::Error(error) => {
            return Answer {
                envelope: status.envelope,
                outcome: Outcome::Error(error),
            };
        }
    };
    let (mut value, mut missing) = match status.outcome {
        Outcome::Ok(value) | Outcome::Empty(value) => (value, Vec::new()),
        Outcome::Degraded { value, missing } => (value, missing),
        Outcome::Error(error) => {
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
    status
}

#[cfg(test)]
#[path = "status/tests.rs"]
mod tests;
