//! The writer checks a new operation's producing parent after queue waits.
use super::*;
use crate::Result;

/// Captured producing-transport lifetime. This is runtime state, never wire data.
/// Unlike a read limit, it carries no SQL stages, counters, or archive scopes.
pub struct ParentLifetime {
    deadline: Option<std::time::Instant>,
    cancellation: crate::cancellation::Cancellation,
}
impl ParentLifetime {
    pub fn capture(
        deadline: Option<std::time::Instant>,
        cancellation: crate::cancellation::Cancellation,
    ) -> Arc<Self> {
        Arc::new(Self {
            deadline,
            cancellation,
        })
    }
    pub fn read_limit(
        &self,
        cancellation: crate::cancellation::Cancellation,
    ) -> crate::read::limit::ReadLimit {
        match self.deadline {
            Some(deadline) => crate::read::limit::ReadLimit::at(deadline, cancellation),
            None => crate::read::limit::ReadLimit::without_deadline(cancellation),
        }
    }
    /// The caller's bound on the whole request, when it gave one.
    pub fn deadline(&self) -> Option<std::time::Instant> {
        self.deadline
    }
    /// Whether the producer still waits for this operation. The process's
    /// stop does not withdraw it: the writer finishes what it was handed
    /// before it exits.
    pub fn check(&self) -> Result<()> {
        match self.cancellation.check() {
            Ok(()) | Err(StoreError::Stopped) => {}
            Err(error) => return Err(error),
        }
        if self
            .deadline
            .is_some_and(|deadline| std::time::Instant::now() >= deadline)
        {
            return Err(StoreError::ReadDeadlineExceeded);
        }
        Ok(())
    }
}

impl WriterThread {
    pub(super) fn check_user_parent(
        &self,
        id: &str,
        parent: Option<&ParentLifetime>,
    ) -> Result<()> {
        #[cfg(any(test, feature = "fixture"))]
        self.shared
            .dispatch
            .reach(id, DispatchStage::BeforeParentCheck)?;
        if let Some(parent) = parent {
            parent.check()?;
        }
        // This successful dispatch check transfers ownership to the writer.
        // Expiry after this point must not suppress effects or their ACK cleanup.
        #[cfg(any(test, feature = "fixture"))]
        self.shared.dispatch.reach(id, DispatchStage::Owned)?;
        let _ = id;
        Ok(())
    }
}

#[cfg(any(test, feature = "fixture"))]
mod fixture {
    use super::*;
    use std::sync::mpsc::Receiver;
    use std::time::Duration;

    #[derive(Clone, Copy, PartialEq, Eq)]
    pub enum DispatchStage {
        BeforeParentCheck,
        Owned,
    }

    struct DispatchPauseEntry {
        id: String,
        phase: DispatchStage,
        reached: SyncSender<()>,
        release: Receiver<()>,
    }

    #[derive(Clone, Default)]
    pub(crate) struct DispatchPauses(Arc<Mutex<Vec<DispatchPauseEntry>>>);

    /// One writer dispatch pause. Dropping it releases the worker thread.
    pub struct DispatchPause {
        reached: Receiver<()>,
        release: Option<SyncSender<()>>,
    }
    impl DispatchPause {
        pub fn wait(&self) -> std::result::Result<(), std::sync::mpsc::RecvTimeoutError> {
            self.reached.recv_timeout(Duration::from_secs(5))
        }
        pub fn release(mut self) {
            if let Some(sender) = self.release.take() {
                // The paused writer may already have exited.
                sender.send(()).ok();
            }
        }
    }
    impl Drop for DispatchPause {
        fn drop(&mut self) {
            // A disconnected release channel also lets the writer finish.
            self.release.take();
        }
    }
    impl DispatchPauses {
        pub(crate) fn reach(&self, id: &str, phase: DispatchStage) -> Result<()> {
            let pause = {
                let mut pauses = self
                    .0
                    .lock()
                    .map_err(|error| StoreError::internal(format!("dispatch pauses: {error}")))?;
                pauses
                    .iter()
                    .position(|pause| pause.id == id && pause.phase == phase)
                    .map(|at| pauses.remove(at))
            };
            if let Some(pause) = pause {
                if pause.reached.send(()).is_err() {
                    return Ok(());
                }
                // No registry lock is held while the writer is paused.
                // Dropping the pause releases it just like an explicit send.
                pause.release.recv().ok();
            }
            Ok(())
        }
        pub(crate) fn pause(&self, id: &str, phase: DispatchStage) -> DispatchPause {
            let (reached, wait) = sync_channel(1);
            let (release, resume) = sync_channel(1);
            self.0.lock().unwrap().push(DispatchPauseEntry {
                id: id.into(),
                phase,
                reached,
                release: resume,
            });
            DispatchPause {
                reached: wait,
                release: Some(release),
            }
        }
    }

    impl ArchiveSender {
        pub fn pause_user_dispatch_for_test(
            &self,
            id: &str,
            phase: DispatchStage,
        ) -> DispatchPause {
            self.0.dispatch.pause(id, phase)
        }
    }
}
#[cfg(any(test, feature = "fixture"))]
pub(crate) use fixture::DispatchPauses;
#[cfg(any(test, feature = "fixture"))]
pub use fixture::{DispatchPause, DispatchStage};
