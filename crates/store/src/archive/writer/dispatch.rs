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
        crate::fault::check("write.user_queued", id)?;
        if let Some(parent) = parent {
            parent.check()?;
        }
        // This successful dispatch check transfers ownership to the writer.
        // Expiry after this point must not suppress effects or their ACK cleanup.
        crate::fault::check("write.user_owned", id)
    }
}
