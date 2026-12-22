//! Runs independent folds in spare parse slots; the coordinator owns their writes.

use super::*;
use crate::archive::Archive;
use crate::cancellation::Cancellation;
use crate::writer::SummaryJob;
use std::cell::RefCell;
use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};

pub(crate) struct FoldWorkers {
    pub(crate) slots: usize,
    pub(crate) submit: Arc<dyn Fn(SummaryJob) -> bool + Send + Sync>,
    pub(crate) archive: Archive,
    pub(crate) path: PathBuf,
    pub(crate) cache_mib: i64,
    pub(crate) stop: Cancellation,
}

thread_local! {
    // A borrowed worker keeps its read connection, with its cache, between
    // folds of one index. The workers of one pool serve every index of the
    // archive (the serving one and one being built), so the connection is
    // kept with the index file it reads.
    static READ: RefCell<Option<(PathBuf, Connection)>> = const { RefCell::new(None) };
}

type FoldResult = Result<Option<(SessionWrite, u64)>>;

/// A fold owns its session until its computation ends. On an early error the
/// coordinator still joins the other computations before another pass starts.
struct Running {
    fold: Fold,
    result: Receiver<FoldResult>,
}

impl Drop for Running {
    fn drop(&mut self) {
        // After the result was received this returns as soon as the job ends.
        // Disconnection is the join signal when the fold was already collected.
        self.result.recv().ok();
    }
}

impl FoldWorkers {
    fn lend(&self, fold: &Fold, states: Option<Arc<Mutex<ordered::EndStates>>>) -> Option<Running> {
        let (done, result) = channel();
        let work = fold.clone();
        let job = self.job(done, move |read| work.run(read, states.as_deref()));
        (self.submit)(job).then(|| Running {
            fold: fold.clone(),
            result,
        })
    }

    /// `work` on a borrowed worker's read connection, its outcome sent to `done`.
    fn job<T: Send + 'static>(
        &self,
        done: Sender<Result<T>>,
        work: impl FnOnce(&Connection) -> Result<T> + Send + 'static,
    ) -> SummaryJob {
        let archive = self.archive.clone();
        let path = self.path.clone();
        let stop = self.stop.clone();
        let cache_mib = self.cache_mib;
        Box::new(move || {
            let outcome = crate::writer::records_summary(|| {
                READ.with(|slot| {
                    let mut slot = slot.borrow_mut();
                    if slot.as_ref().is_none_or(|(open, _)| *open != path) {
                        let conn = archive.open_index_connection(&path)?;
                        conn.pragma_update(None, "cache_size", -(cache_mib * 1024))?;
                        let stop = stop.clone();
                        conn.progress_handler(10_000, Some(move || stop.is_cancelled()))?;
                        *slot = Some((path, conn));
                    }
                    stop.check()?;
                    let (_, read) = slot.as_ref().expect("opened");
                    work(read)
                })
            });
            // The coordinator owns publication and may already have abandoned this pass.
            done.send(outcome).ok();
        })
    }

    /// The charge of each of `pending`; one missing here is read when its
    /// session is admitted.
    pub(super) fn charge(
        &self,
        read: &Connection,
        pending: &VecDeque<i64>,
        work_kib: u64,
        stopping: &dyn Fn() -> bool,
    ) -> Result<HashMap<i64, Option<Prepared>>> {
        let mut charged = HashMap::new();
        let mut in_flight = VecDeque::new();
        for &pk in pending {
            if stopping() {
                return Err(StoreError::WriterGone);
            }
            if in_flight.len() == self.slots {
                Self::charged(in_flight.pop_front(), &mut charged)?;
            }
            let (done, result) = channel();
            let job = self.job(done, move |read| Prepared::at(read, pk, work_kib));
            if (self.submit)(job) {
                in_flight.push_back((pk, result));
            } else {
                charged.insert(pk, Prepared::at(read, pk, work_kib)?);
            }
        }
        while !in_flight.is_empty() {
            Self::charged(in_flight.pop_front(), &mut charged)?;
        }
        Ok(charged)
    }

    fn charged(
        read: Option<(i64, Receiver<Result<Option<Prepared>>>)>,
        charged: &mut HashMap<i64, Option<Prepared>>,
    ) -> Result<()> {
        // A pool being replaced drops its queued jobs: admission reads those.
        if let Some((pk, result)) = read
            && let Ok(prepared) = result.recv()
        {
            charged.insert(pk, prepared?);
        }
        Ok(())
    }

    pub(super) fn finish(
        &self,
        pass: &Pass<'_>,
        read: &Connection,
        stopping: &dyn Fn() -> bool,
        whole: &mut FromStartCount,
        folds: impl Iterator<Item = Fold>,
        output: &mut Vec<SessionWrite>,
    ) -> Result<()> {
        let mut in_flight = VecDeque::new();
        for fold in folds {
            if stopping() {
                return Err(StoreError::WriterGone);
            }
            if in_flight.len() < self.slots
                && let Some(job) = self.lend(&fold, pass.end_states.clone())
            {
                in_flight.push_back(job);
            } else {
                finish_fold(fold.run(read, pass.end_states.as_deref())?, whole, output);
                if let Some(running) = in_flight.pop_front() {
                    finish_fold(
                        running.finish(read, pass.end_states.as_deref())?,
                        whole,
                        output,
                    );
                }
            }
        }
        for running in in_flight {
            finish_fold(
                running.finish(read, pass.end_states.as_deref())?,
                whole,
                output,
            );
        }
        Ok(())
    }
}

impl Running {
    fn finish(self, read: &Connection, states: Option<&Mutex<ordered::EndStates>>) -> FoldResult {
        match self.result.recv() {
            Ok(result) => result,
            // The parse pool may be replaced with queued jobs still in it.
            Err(_) => self.fold.clone().run(read, states),
        }
    }
}
