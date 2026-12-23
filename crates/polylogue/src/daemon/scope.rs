//! Independently paced status snapshots. Foreground reads never wait for this worker.

use polylogue_store::completion::CommitSubscription;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::SyncSender;
use std::thread::JoinHandle;

const TERMINATED: &str = "status worker terminated";

pub(crate) struct StatusWorker {
    stop: Arc<AtomicBool>,
    expected_exit: Arc<AtomicBool>,
    wake: Option<SyncSender<()>>,
    thread: Option<JoinHandle<()>>,
}

impl StatusWorker {
    /// Follow commit notifications and the snapshot's refresh schedule.
    pub fn start(
        daemon: Arc<super::service::Daemon>,
        subscription: Option<CommitSubscription>,
        worker_events: tokio::sync::watch::Sender<Option<&'static str>>,
    ) -> std::io::Result<Self> {
        let stop = Arc::new(AtomicBool::new(false));
        let stopped = Arc::clone(&stop);
        let expected_exit = Arc::new(AtomicBool::new(false));
        let completed = Arc::clone(&expected_exit);
        let wake = subscription.as_ref().map(CommitSubscription::wake_handle);
        let thread = polylogue_model::spawn_named("polylogue-status", move || {
            let _exit: super::lifecycle::WorkerExit = super::lifecycle::WorkerExit::new(
                worker_events,
                TERMINATED,
                Some(Arc::clone(&completed)),
            );
            let archive_stop = daemon.archive.stop();
            let expected = polylogue_store::cancellation::under(archive_stop, || {
                polylogue_store::activity::follow::follow(
                    "status snapshot",
                    subscription.as_ref(),
                    &stopped,
                    || daemon.config.requests.now(),
                    || daemon.status.changed(),
                    || {
                        daemon
                            .status_snapshot
                            .due_at(daemon.writer().commits_made())
                    },
                    || {
                        let commits_read = daemon.writer().commits_made();
                        if !daemon
                            .status_snapshot
                            .due_at(commits_read)
                            .is_some_and(|at| at <= std::time::Instant::now())
                        {
                            return Ok(());
                        }
                        polylogue_store::fault::check("status_snapshot.refresh", "")?;
                        let result = daemon.reads.reader().map(|reader| {
                            daemon.status_snapshot.show_before_counting(
                                &daemon,
                                &reader,
                                commits_read,
                            );
                            daemon
                                .status_snapshot
                                .refresh(&daemon, &reader, commits_read);
                        });
                        if matches!(result, Err(polylogue_store::StoreError::IndexBuilding(_))) {
                            daemon.status_snapshot.clear(&daemon);
                        }
                        result?;
                        Ok(())
                    },
                )
            });
            completed.store(expected, Ordering::Release);
        })?;
        Ok(Self {
            stop,
            expected_exit,
            wake,
            thread: Some(thread),
        })
    }

    /// Stops and joins the worker.
    pub(crate) fn shutdown(&mut self) -> std::io::Result<()> {
        self.stop.store(true, Ordering::Release);
        if let Some(wake) = &self.wake {
            // A queued wake suffices. A disconnected worker is joined below.
            wake.try_send(()).ok();
        }
        if let Some(thread) = self.thread.take() {
            super::lifecycle::join_worker(thread, "status worker")?;
            if !self.expected_exit.load(Ordering::Acquire) {
                return Err(std::io::Error::other(TERMINATED));
            }
        }
        Ok(())
    }
}

impl Drop for StatusWorker {
    fn drop(&mut self) {
        if let Err(error) = self.shutdown() {
            polylogue_store::log!(error, "status worker shutdown: {error}");
        }
    }
}
