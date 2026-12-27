//! Saved questions are written before their asynchronous execution history.
use super::*;
use crate::completion::CommittedParts as Changed;
use polylogue_model::query_objects::{QueryObject, QueryRun, QueryRunOutcome};

/// The queries of one authored request. Only immutable bodies and the
/// selection guard cross writers.
pub(super) struct PreparedObjects {
    pub(super) selected: saved::Selection,
    pub(super) objects: Vec<QueryObject>,
}

/// Space reserved before a read, consumed by its completed execution record.
/// Dropping it returns capacity without creating a run.
pub struct HistorySlot {
    slot: super::user_queue::QueueSlot,
    writer: ArchiveSender,
}

pub(super) struct History {
    pub(super) objects: Vec<QueryObject>,
    pub(super) run: QueryRun,
    pub(super) outcome: QueryRunOutcome,
}

impl HistorySlot {
    /// Commit one whole execution record before returning a successful read.
    pub fn record(
        self,
        objects: Vec<QueryObject>,
        run: QueryRun,
        outcome: QueryRunOutcome,
    ) -> Result<()> {
        crate::read::limit::ReadLimit::during_stage("query history acknowledgement", || {
            let (reply, wait) = sync_channel(1);
            self.slot.push(UserMsg::History(
                Box::new(History {
                    objects,
                    run,
                    outcome,
                }),
                reply,
            ))?;
            self.writer.wake(super::Queue::Queries);
            wait.recv()
                .map_err(|std::sync::mpsc::RecvError| self.writer.0.gone())?
        })
    }
}

impl ArchiveSender {
    /// Reserve bounded writer capacity before preparing a read. The request's
    /// existing deadline and cancellation cover this reservation.
    pub fn reserve_history(&self) -> Result<HistorySlot> {
        crate::read::limit::ReadLimit::during_stage("query history reservation", || {
            let limit = crate::read::limit::ReadLimit::current();
            let slot = self.0.query_queue.reserve(limit.as_ref())?;
            Ok(HistorySlot {
                slot,
                writer: self.clone(),
            })
        })
    }

    /// Stores a question, after the saved ones it names, before a response
    /// exposes its reference.
    pub fn query_objects(
        &self,
        objects: Vec<QueryObject>,
        parent: Option<Arc<ParentLifetime>>,
    ) -> Result<()> {
        crate::read::limit::ReadLimit::during_stage("query question acknowledgement", || {
            let (reply, wait) = sync_channel(1);
            self.send_user(
                super::Queue::Queries,
                UserMsg::QueryObjects(objects, parent, reply),
            )?;
            wait.recv()
                .map_err(|std::sync::mpsc::RecvError| self.0.gone())?
        })
    }

    /// Commits the execution's question, when supplied, with the beginning.
    pub fn begin_query_run(
        &self,
        objects: Vec<QueryObject>,
        run: QueryRun,
        parent: Option<Arc<ParentLifetime>>,
    ) -> Result<()> {
        crate::read::limit::ReadLimit::during_stage("query start acknowledgement", || {
            let (reply, wait) = sync_channel(1);
            self.send_user(
                super::Queue::Queries,
                UserMsg::QueryRun(objects, Box::new(run), parent, reply),
            )?;
            wait.recv()
                .map_err(|std::sync::mpsc::RecvError| self.0.gone())?
        })
    }

    /// Dropping the completion answer never cancels accepted history work.
    pub fn finish_query_run(&self, outcome: QueryRunOutcome) -> Result<Receiver<Result<()>>> {
        let (reply, wait) = sync_channel(1);
        self.send_user(
            super::Queue::Queries,
            UserMsg::QueryRunOutcome(Box::new(outcome), reply),
        )?;
        Ok(wait)
    }
}

impl WriterThread {
    pub(super) fn write_prepared_objects(&mut self, prepared: PreparedObjects) -> Result<()> {
        prepared.selected.check(&self.shared.location)?;
        let tx = self.begin()?;
        let number = self.bump(&tx)?;
        let before = tx.total_changes();
        for object in &prepared.objects {
            crate::fault::check("write.definition", "")?;
            crate::query_objects::apply_objects(&tx, std::slice::from_ref(object), number)?;
        }
        if tx.total_changes() == before {
            tx.rollback()?;
        } else {
            self.commit_selected(tx, number, Changed::QUERY_RECORDS, &prepared.selected)?;
        }
        Ok(())
    }

    /// A run and any question or outcome supplied with it are one commit.
    pub(super) fn write_query_run(
        &mut self,
        objects: &[QueryObject],
        run: &QueryRun,
        outcome: Option<&QueryRunOutcome>,
    ) -> Result<()> {
        if let Some(asked) = objects.last()
            && run.query_id != Some(asked.id)
        {
            return Err(StoreError::Internal(
                "query run names another question".into(),
            ));
        }
        if let Some(outcome) = outcome {
            crate::query_objects::validate_run_outcome(outcome)?;
            if outcome.run != run.id
                || outcome.binding_hash
                    != run.binding_hash().map_err(crate::StoreError::internal)?
                || outcome.run_hash != run.record_hash().map_err(crate::StoreError::internal)?
            {
                return Err(StoreError::Internal(
                    "query history has inconsistent execution identities".into(),
                ));
            }
        }
        let tx = self.begin()?;
        let commit_number = self.bump(&tx)?;
        let before = tx.total_changes();
        crate::query_objects::apply_objects(&tx, objects, commit_number)?;
        crate::query_objects::apply_run(&tx, run, commit_number)?;
        if let Some(outcome) = outcome {
            crate::query_objects::apply_run_outcome(&tx, outcome)?;
        }
        if tx.total_changes() != before {
            self.commit(tx, commit_number, Changed::QUERY_RECORDS)?;
        } else {
            tx.rollback()?;
        }
        Ok(())
    }

    pub(super) fn write_query_objects(&mut self, objects: &[QueryObject]) -> Result<()> {
        let tx = self.begin()?;
        let commit_number = self.bump(&tx)?;
        let before = tx.total_changes();
        crate::query_objects::apply_objects(&tx, objects, commit_number)?;
        if tx.total_changes() != before {
            self.commit(tx, commit_number, Changed::QUERY_RECORDS)?;
        } else {
            tx.rollback()?;
        }
        Ok(())
    }

    pub(super) fn write_query_run_outcome(&mut self, outcome: &QueryRunOutcome) -> Result<()> {
        crate::query_objects::validate_run_outcome(outcome)?;
        let tx = self.begin()?;
        let before = tx.total_changes();
        crate::query_objects::apply_run_outcome(&tx, outcome)?;
        if tx.total_changes() != before {
            let commit_number = self.bump(&tx)?;
            self.commit(tx, commit_number, Changed::QUERY_RECORDS)?;
        } else {
            tx.rollback()?;
        }
        Ok(())
    }
}
