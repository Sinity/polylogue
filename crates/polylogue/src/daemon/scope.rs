//! Independently paced status snapshots. Foreground reads never wait for this worker.

use polylogue_store::cancellation::Cancellation;
use polylogue_store::completion::{CommitSubscription, CommitWait};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::JoinHandle;

pub(crate) struct StatusWorker {
    stop: Cancellation,
    thread: Option<JoinHandle<()>>,
}

impl StatusWorker {
    /// Follow commit notifications and the snapshot's refresh schedule.
    pub fn start(
        daemon: Arc<super::service::Daemon>,
        subscription: CommitSubscription,
        worker_events: tokio::sync::watch::Sender<Option<&'static str>>,
    ) -> std::io::Result<Self> {
        let stop = daemon.archive.stop().child();
        let commits = CommitWait::new(subscription, &stop);
        let thread = polylogue_model::spawn_named("polylogue-status", move || {
            let ended = Arc::new(AtomicBool::new(false));
            let _exit: super::lifecycle::WorkerExit = super::lifecycle::WorkerExit::new(
                worker_events,
                "status worker terminated",
                Some(Arc::clone(&ended)),
            );
            polylogue_store::cancellation::under(daemon.archive.stop(), || {
                polylogue_store::activity::follow::follow(
                    "status snapshot",
                    &commits,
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
                );
            });
            ended.store(true, Ordering::Release);
        })?;
        Ok(Self {
            stop,
            thread: Some(thread),
        })
    }

    /// Stops and joins the worker.
    pub(crate) fn shutdown(&mut self) -> std::io::Result<()> {
        self.stop.cancel();
        match self.thread.take() {
            Some(thread) => super::lifecycle::join_worker(thread, "status worker"),
            None => Ok(()),
        }
    }
}

impl Drop for StatusWorker {
    fn drop(&mut self) {
        if let Err(error) = self.shutdown() {
            polylogue_store::log!(error, "status worker shutdown: {error}");
        }
    }
}
