//! Store unit tests can arm a point to fail, panic, stop the process or
//! hold the thread. The `faults` feature exposes the same support to other
//! crates' tests. In shipped builds every check compiles to nothing.

/// Points checked by the store, engine and application.
#[cfg(any(test, feature = "faults"))]
pub const DECLARED_POINTS: &[&str] = &[
    "archive.accept_writes",
    "archive.file_ready",
    "archive.step",
    "assets.install",
    "brief.selected",
    "bytes.rows",
    "capture.after_commit",
    "capture.between_put_and_commit",
    "capture.writer_taken",
    "catch_up.list",
    "database.after_gone",
    "database.after_row",
    "drive.before_retire",
    "export.delivery",
    "import.after_authored_restore",
    "import.before_authored_restore",
    "import.member",
    "held.route",
    "import.rows",
    "index.after_creation",
    "index.after_suffix",
    "index.install.after_rename",
    "index.install.before_rename",
    "index.log_copy",
    "index.new.before_reading",
    "index.new.finished",
    "loop.summaries_pending",
    "parse",
    "parser.checkpoint",
    "pool.give_way",
    "query.count",
    "read.annotation_validity",
    "read.query",
    "read.source_range",
    "read.watched_inputs",
    "reparse.commit",
    "reparse.prepare",
    "repo_lookup.refresh",
    "search.before_apply",
    "search.before_pin",
    "search.before_queue",
    "search.read_queue",
    "search.sync",
    "search.waiting_for_snapshot",
    "search.wait_settle",
    "segment.after_append",
    "segment.after_rotation",
    "segment.after_sync",
    "source.gone",
    "source.walk",
    "staging.before_finish",
    "status.live_spool",
    "status_snapshot.refresh",
    "summary.before_apply",
    "summary.computed",
    "summary.requested_computed",
    "tool_database.replay",
    "vectors.call",
    "vectors.put",
    "vectors.read",
    "watch.event",
    "watch.roots",
    "write.archive_commit",
    "write.before_definitions",
    "write.before_publication",
    "write.definition",
    "write.source_pinned",
    "write.wait_snapshot_lock",
    "write.coverage",
    "write.index_commit",
    "write.enqueued",
    "write.unit_rows",
    "write.input",
    "write.archive_sync",
    "write.batch_answered",
    "write.batch_commit",
    "write.catch_up_rows",
    "write.fill_step",
    "write.fill_name",
    "write.fill_settled",
    "write.user",
    "write.user_owned",
    "write.user_queued",
    "pack.blobs",
    "pack.blobs_stored",
    "pack.records",
    "pack.restored",
    "pack.sealed",
];

/// What an armed point does when reached.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Action {
    /// Return an error, as a failing disk or database would.
    Fail,
    /// Refuse the step's rows, as a race with the stored state or rows
    /// that conflict would.
    Refuse,
    /// Panic, as a bug would, or as the process dying at that step would
    /// look to the transaction it leaves open.
    Panic,
    /// Stop a subprocess at the boundary so its test parent can kill it.
    StopProcess,
    /// Block the thread at the point until the test calls [`release`], so the
    /// test can act while the code is stopped at a known step ([`held`]).
    Hold,
    /// Let the thread pass and record which thread reached the point
    /// ([`recorded`]).
    Record,
}

#[cfg(any(test, feature = "faults"))]
mod armed {
    use super::Action;
    use polylogue_model::LockExt;
    use std::sync::mpsc::{Receiver, RecvTimeoutError, SyncSender, sync_channel};
    use std::sync::{Condvar, Mutex};

    const NOT_REACHED: i32 = 87;

    /// A child that finishes without hitting its stop point must be
    /// distinguishable from a failed assertion or an unrelated crash.
    pub fn missed_stop() -> ! {
        std::process::exit(NOT_REACHED)
    }

    /// Wait for a child armed with [`Action::StopProcess`], then kill and
    /// reap it without letting the writer unwind or flush anything.
    #[track_caller]
    pub fn kill_at(child: std::process::Child, point: &str) {
        assert!(
            kill_on_stop(child, point, || ()).is_some(),
            "child never reached {point}"
        );
    }

    /// Like [`kill_at`], but take a reading while the writer is stopped.
    /// Assert on the reading after the child has been reaped. Only a child
    /// reporting [`missed_stop`] can yield `None`.
    #[track_caller]
    pub fn kill_on_stop<T>(
        mut child: std::process::Child,
        point: &str,
        observe: impl FnOnce() -> T,
    ) -> Option<T> {
        use rustix::process::{Pid, WaitOptions, waitpid};
        use std::os::unix::process::ExitStatusExt as _;

        let pid = Pid::from_child(&child);
        let (_, status) = rustix::io::retry_on_intr(|| waitpid(Some(pid), WaitOptions::UNTRACED))
            .expect("wait for the writer")
            .expect("blocking wait");
        if status.exit_status() == Some(NOT_REACHED) {
            return None;
        }
        assert!(status.stopped(), "child failed before {point}: {status:?}");
        let reading = observe();
        child.kill().expect("kill the stopped writer");
        let exit = child.wait().expect("reap the writer");
        assert_eq!(exit.signal(), Some(libc::SIGKILL), "{exit}");
        assert_eq!(status.stopping_signal(), Some(libc::SIGSTOP), "{status:?}");
        Some(reading)
    }

    /// `(point, subject substring, action, reaches to let pass, hits left)`.
    #[allow(clippy::type_complexity)]
    static POINTS: Mutex<Vec<(String, String, Action, u32, u32)>> = Mutex::new(Vec::new());

    /// Arms `point` for subjects containing `subject`: the first `skip`
    /// reaches pass, the next `times` act.
    pub fn arm(point: &str, subject: &str, action: Action, skip: u32, times: u32) {
        assert!(
            super::DECLARED_POINTS.contains(&point),
            "undeclared fault point: {point}"
        );
        POINTS
            .locked()
            .push((point.to_owned(), subject.to_owned(), action, skip, times));
    }

    /// `(point, subject, thread name)` of each action fired at an armed point.
    static RECORDED: Mutex<Vec<(String, String, String)>> = Mutex::new(Vec::new());
    static RECORDED_CHANGED: Condvar = Condvar::new();

    pub(super) fn record(point: &str, subject: &str) {
        let thread = std::thread::current().name().unwrap_or("").to_owned();
        RECORDED
            .locked()
            .push((point.to_owned(), subject.to_owned(), thread));
        RECORDED_CHANGED.notify_all();
    }

    /// Blocks until the armed point is recorded.
    pub fn wait_recorded(point: &str) {
        let waiting = |records: &mut Vec<(String, String, String)>| {
            !records.iter().any(|(recorded, _, _)| recorded == point)
        };
        let records = RECORDED.locked();
        let (_records, elapsed) = polylogue_model::unpoisoned(RECORDED_CHANGED.wait_timeout_while(
            records,
            std::time::Duration::from_secs(30),
            waiting,
        ));
        assert!(!elapsed.timed_out(), "no thread reached {point}");
    }

    /// The actions fired at `point` so far, in order, as
    /// `(subject, thread name)`.
    pub fn recorded(point: &str) -> Vec<(String, String)> {
        RECORDED
            .locked()
            .iter()
            .filter(|(p, _, _)| p == point)
            .map(|(_, subject, thread)| (subject.clone(), thread.clone()))
            .collect()
    }

    /// Disarms every point and resets the hold. A thread released from a
    /// hold that has not woken yet would wait again, so a test clears only
    /// after the held thread has gone past its point (joined, or its work
    /// observed).
    pub fn clear() {
        POINTS.locked().clear();
        *HOLD.locked() = FaultHold::default();
        RECORDED.locked().clear();
    }

    #[derive(Default)]
    struct FaultHold {
        held: bool,
        released: bool,
        /// How often the threads held so far were let go.
        passed: u32,
    }
    static HOLD: Mutex<FaultHold> = Mutex::new(FaultHold {
        held: false,
        released: false,
        passed: 0,
    });
    static HOLD_CHANGED: Condvar = Condvar::new();

    pub(super) fn hold() {
        let mut state = HOLD.locked();
        state.held = true;
        let passed = state.passed;
        HOLD_CHANGED.notify_all();
        while !state.released && state.passed == passed {
            state = polylogue_model::unpoisoned(HOLD_CHANGED.wait(state));
        }
    }

    /// Whether a thread has reached a point armed with [`Action::Hold`].
    pub fn held() -> bool {
        HOLD.locked().held
    }

    /// Blocks until a thread has reached a point armed with [`Action::Hold`],
    /// or `timeout` passes. Returns whether a thread is held.
    pub fn wait_held_within(timeout: std::time::Duration) -> bool {
        let deadline = std::time::Instant::now() + timeout;
        let mut state = HOLD.locked();
        while !state.held {
            let Some(left) = deadline.checked_duration_since(std::time::Instant::now()) else {
                return false;
            };
            state = polylogue_model::unpoisoned(HOLD_CHANGED.wait_timeout(state, left)).0;
        }
        true
    }

    /// Blocks until a thread has reached a point armed with [`Action::Hold`];
    /// panics if none does within a minute, so a test never hangs.
    pub fn wait_held() {
        assert!(
            wait_held_within(std::time::Duration::from_secs(60)),
            "no thread reached the held point"
        );
    }

    /// Releases a held worker even if an assertion unwinds before shutdown.
    /// Declare this after the owner which must join that worker.
    #[must_use]
    pub struct ReleaseOnDrop;

    impl Drop for ReleaseOnDrop {
        fn drop(&mut self) {
            release();
        }
    }

    /// Lets the thread stopped at an [`Action::Hold`] point continue.
    pub fn release() {
        HOLD.locked().released = true;
        HOLD_CHANGED.notify_all();
    }

    /// Lets the thread held now continue; the next one to reach an armed
    /// [`Action::Hold`] stops again.
    pub fn release_held() {
        let mut state = HOLD.locked();
        state.held = false;
        state.passed += 1;
        HOLD_CHANGED.notify_all();
    }

    /// One pause of the next thread that reaches a point for one subject.
    /// Several can be armed at once, and dropping one lets its thread go on.
    pub struct Pause {
        reached: Receiver<()>,
        release: SyncSender<()>,
    }

    struct Paused {
        point: &'static str,
        subject: String,
        reached: SyncSender<()>,
        release: Receiver<()>,
    }

    static PAUSES: Mutex<Vec<Paused>> = Mutex::new(Vec::new());

    pub fn pause(point: &'static str, subject: impl Into<String>) -> Pause {
        assert!(
            super::DECLARED_POINTS.contains(&point),
            "undeclared fault point: {point}"
        );
        let (reached, wait) = sync_channel(1);
        let (release, resume) = sync_channel(1);
        PAUSES.locked().push(Paused {
            point,
            subject: subject.into(),
            reached,
            release: resume,
        });
        Pause {
            reached: wait,
            release,
        }
    }

    impl Pause {
        /// Waits until a thread is stopped here.
        pub fn wait(&self) -> Result<(), RecvTimeoutError> {
            self.wait_for(std::time::Duration::from_secs(5))
        }

        pub fn wait_for(&self, timeout: std::time::Duration) -> Result<(), RecvTimeoutError> {
            self.reached.recv_timeout(timeout)
        }

        pub fn release(self) {
            // The paused thread may already have ended.
            self.release.send(()).ok();
        }
    }

    pub(super) fn stop_if_paused(point: &str, subject: &str) {
        let paused = {
            let mut pauses = PAUSES.locked();
            let at = pauses
                .iter()
                .position(|pause| pause.point == point && pause.subject == subject);
            at.map(|at| pauses.remove(at))
        };
        // The list is not locked while the thread is stopped. A test that
        // dropped the pause has disconnected both ends.
        if let Some(paused) = paused
            && paused.reached.send(()).is_ok()
        {
            paused.release.recv().ok();
        }
    }

    pub fn take(point: &str, subject: &str) -> Option<Action> {
        let mut points = POINTS.locked();
        let i = points
            .iter()
            .position(|(p, s, _, _, n)| p == point && subject.contains(s.as_str()) && *n > 0)?;
        let entry = &mut points[i];
        if entry.3 > 0 {
            entry.3 -= 1;
            return None;
        }
        entry.4 -= 1;
        Some(entry.2)
    }
}

#[cfg(any(test, feature = "faults"))]
pub use armed::{
    Pause, ReleaseOnDrop, arm, clear, held, kill_at, kill_on_stop, missed_stop, pause, recorded,
    release, release_held, wait_held, wait_held_within, wait_recorded,
};

/// Reaching `point` for `subject` (a path, a table): fails, panics, stops the
/// process or holds the thread if a test armed it (a hold or stop returns only
/// once the test releases or continues it), otherwise nothing.
#[inline]
pub fn check(point: &str, subject: &str) -> crate::Result<()> {
    #[cfg(any(test, feature = "faults"))]
    {
        assert!(
            DECLARED_POINTS.contains(&point),
            "undeclared fault point: {point}"
        );
        armed::stop_if_paused(point, subject);
        let action = armed::take(point, subject);
        if action.is_some() {
            armed::record(point, subject);
        }
        match action {
            Some(Action::Fail) => {
                // An injected failure stands for a step that could not
                // complete (a sync, a commit), never a refusal of content.
                return Err(crate::StoreError::Io(std::io::Error::other(format!(
                    "injected fault at {point} ({subject})"
                ))));
            }
            Some(Action::Refuse) => {
                return Err(crate::StoreError::Invalid(format!(
                    "injected refusal at {point} ({subject})"
                )));
            }
            Some(Action::Panic) => panic!("injected panic at {point} ({subject})"),
            Some(Action::StopProcess) => {
                stop_process();
            }
            Some(Action::Hold) => armed::hold(),
            Some(Action::Record) => {}
            None => {}
        }
    }
    let _ = (point, subject);
    Ok(())
}

#[cfg(any(test, feature = "faults"))]
#[allow(unsafe_code)]
fn stop_process() {
    // SIGSTOP has no memory preconditions. The test parent owns this process
    // and kills it without running Rust destructors.
    unsafe {
        libc::raise(libc::SIGSTOP);
    }
}

#[cfg(test)]
mod tests;
