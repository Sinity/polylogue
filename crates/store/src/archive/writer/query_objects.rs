//! Saved questions are written before their asynchronous execution history.
use super::*;
use crate::completion::CommittedParts as Changed;
use polylogue_model::query_objects::{QueryObject, QueryRun, QueryRunOutcome};

/// A closed batch. Only immutable bodies and the selection guard cross writers.
pub(super) struct PreparedObjects {
    selected: saved::Selection,
    queries: crate::selection::ProvisionalQueries,
}
impl PreparedObjects {
    pub(super) fn validate(
        published: &rusqlite::Transaction<'_>,
        selected: &saved::Selection,
        queries: crate::selection::ProvisionalQueries,
    ) -> Result<Option<Self>> {
        if queries.objects().next().is_none() {
            return Ok(None);
        }
        for object in queries.objects() {
            crate::query_objects::validate_object(object)?;
            // A later authored refusal may leave this batch on its own.
            crate::query_objects::validate_result_bindings(published, object)?;
        }
        Ok(Some(Self {
            selected: selected.clone(),
            queries,
        }))
    }
}

/// Space reserved before a read, consumed by its completed execution record.
/// Dropping it returns capacity without creating a run.
pub struct HistorySlot {
    slot: super::user_queue::QueueSlot,
    writer: ArchiveSender,
}

pub(super) struct History {
    pub(super) object: Option<QueryObject>,
    pub(super) run: QueryRun,
    pub(super) outcome: QueryRunOutcome,
}

impl HistorySlot {
    /// Commit one whole execution record before returning a successful read.
    pub fn record(
        self,
        object: Option<QueryObject>,
        run: QueryRun,
        outcome: QueryRunOutcome,
    ) -> Result<()> {
        crate::read::limit::ReadLimit::during_stage("query history acknowledgement", || {
            let (reply, wait) = sync_channel(1);
            self.slot.push(UserMsg::History(
                Box::new(History {
                    object,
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

    /// Stores the question before a response exposes its reference.
    pub fn query_object(
        &self,
        object: QueryObject,
        parent: Option<Arc<ParentLifetime>>,
    ) -> Result<()> {
        crate::read::limit::ReadLimit::during_stage("query question acknowledgement", || {
            let (reply, wait) = sync_channel(1);
            self.send_user(
                super::Queue::Queries,
                UserMsg::QueryObject(Box::new(object), parent, reply),
            )?;
            wait.recv()
                .map_err(|std::sync::mpsc::RecvError| self.0.gone())?
        })
    }

    /// Commits the execution's question, when supplied, with the beginning.
    pub fn begin_query_run(
        &self,
        object: Option<QueryObject>,
        run: QueryRun,
        parent: Option<Arc<ParentLifetime>>,
    ) -> Result<()> {
        crate::read::limit::ReadLimit::during_stage("query start acknowledgement", || {
            let (reply, wait) = sync_channel(1);
            self.send_user(
                super::Queue::Queries,
                UserMsg::QueryRun(object.map(Box::new), Box::new(run), parent, reply),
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
    pub(super) fn write_prepared_objects(
        &mut self,
        prepared: PreparedObjects,
    ) -> Result<Vec<QueryObject>> {
        prepared.selected.check(&self.shared.location)?;
        let tx = self.begin()?;
        let number = self.bump(&tx)?;
        let before = tx.total_changes();
        let mut selected_statements = Vec::new();
        for object in prepared.queries.objects() {
            crate::fault::check("write.definition", "")?;
            if let Some(selected) = crate::query_objects::apply_object(&tx, object, number)? {
                selected_statements.push(selected);
            }
        }
        if tx.total_changes() == before {
            tx.rollback()?;
        } else {
            self.commit_selected(tx, number, Changed::QUERY_RECORDS, &prepared.selected)?;
        }
        Ok(selected_statements)
    }

    /// A run and any question or outcome supplied with it are one commit.
    pub(super) fn write_query_run(
        &mut self,
        object: Option<&QueryObject>,
        run: &QueryRun,
        outcome: Option<&QueryRunOutcome>,
    ) -> Result<()> {
        if let Some(object) = object {
            if run.query_id != Some(object.id) {
                return Err(StoreError::Invalid(
                    "query run names another question".into(),
                ));
            }
            crate::query_objects::validate_object(object)?;
            crate::query_objects::validate_result_bindings(&self.conn, object)?;
        }
        if let Some(outcome) = outcome {
            crate::query_objects::validate_run_outcome(outcome)?;
            if outcome.run != run.id
                || outcome.binding_hash != run.binding_hash().map_err(crate::StoreError::invalid)?
                || outcome.run_hash != run.record_hash().map_err(crate::StoreError::invalid)?
            {
                return Err(StoreError::Invalid(
                    "query history has inconsistent execution identities".into(),
                ));
            }
        }
        let tx = self.begin()?;
        let commit_number = self.bump(&tx)?;
        let before = tx.total_changes();
        if let Some(object) = object {
            crate::query_objects::apply_object(&tx, object, commit_number)?;
        }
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

    pub(super) fn write_query_object(&mut self, object: &QueryObject) -> Result<()> {
        crate::query_objects::validate_object(object)?;
        crate::query_objects::validate_result_bindings(&self.conn, object)?;
        let tx = self.begin()?;
        let commit_number = self.bump(&tx)?;
        let before = tx.total_changes();
        crate::query_objects::apply_object(&tx, object, commit_number)?;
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
