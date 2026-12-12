//! Runs independent folds in spare parse slots; the coordinator owns their writes.

use super::*;
use crate::archive::Archive;
use crate::cancellation::Cancellation;
use crate::writer::SummaryJob;
use std::cell::RefCell;
use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::mpsc::{Receiver, channel};
use std::sync::{Arc, Mutex};

pub(crate) struct FoldWorkers {
    pub(crate) slots: usize,
    pub(crate) submit: Arc<dyn Fn(SummaryJob) -> bool + Send + Sync>,
    pub(crate) archive: Archive,
    pub(crate) path: PathBuf,
    pub(crate) cache_mib: i64,
    pub(crate) row_budget: u64,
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
    rows: u64,
}

impl Drop for Running {
    fn drop(&mut self) {
        // After the result was received this returns as soon as the job ends.
        let _ = self.result.recv();
    }
}

impl FoldWorkers {
    fn lend(
        &self,
        fold: &Fold,
        rows: u64,
        states: Option<Arc<Mutex<ordered::EndStates>>>,
    ) -> Option<Running> {
        let (done, result) = channel();
        let archive = self.archive.clone();
        let path = self.path.clone();
        let stop = self.stop.clone();
        let cache_mib = self.cache_mib;
        let work = fold.clone();
        let job = Box::new(move || {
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
                    work.run(read, states.as_deref())
                })
            });
            let _ = done.send(outcome);
        });
        (self.submit)(job).then(|| Running {
            fold: fold.clone(),
            result,
            rows,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn finish(
        &self,
        pass: &Pass<'_>,
        read: &Connection,
        write: &mut dyn FnMut(Write) -> Result<Applied>,
        stopping: &dyn Fn() -> bool,
        whole: &mut FromStartCount,
        folds: impl Iterator<Item = Fold>,
        output: Vec<SessionWrite>,
    ) -> Result<u64> {
        let mut round = Round {
            pass,
            read,
            write,
            whole,
            in_flight: VecDeque::new(),
            output,
            rows: 0,
            done: 0,
        };
        for fold in folds {
            if stopping() {
                return Err(crate::StoreError::WriterGone);
            }
            let rows = estimate_rows(read, fold.pk, self.row_budget)?;
            if round.rows + rows > self.row_budget {
                round.drain()?;
            }
            if rows > self.row_budget {
                // A session that needs the whole allowance runs alone. Its
                // output leaves before the next session starts.
                round.fold_here(fold)?;
                round.publish()?;
                continue;
            }
            round.rows += rows;
            if round.in_flight.len() < self.slots
                && let Some(job) = self.lend(&fold, rows, pass.end_states.clone())
            {
                round.in_flight.push_back(job);
            } else {
                round.fold_here(fold)?;
                round.collect()?;
            }
        }
        round.drain()?;
        Ok(round.done)
    }
}

struct Round<'a, 'catalog> {
    pass: &'a Pass<'catalog>,
    read: &'a Connection,
    write: &'a mut dyn FnMut(Write) -> Result<Applied>,
    whole: &'a mut FromStartCount,
    in_flight: VecDeque<Running>,
    output: Vec<SessionWrite>,
    rows: u64,
    done: u64,
}

impl Round<'_, '_> {
    fn publish(&mut self) -> Result<()> {
        self.done += write_folds(self.write, &mut self.output)?;
        // Completed outputs have left; reserve only what is still running.
        self.rows = self.in_flight.iter().map(|job| job.rows).sum();
        Ok(())
    }

    fn drain(&mut self) -> Result<()> {
        while !self.in_flight.is_empty() {
            self.collect()?;
        }
        self.publish()
    }

    fn collect(&mut self) -> Result<()> {
        if let Some(running) = self.in_flight.pop_front() {
            match running.result.recv() {
                Ok(result) => finish_fold(result?, self.whole, &mut self.output),
                // The parse pool may be replaced with queued jobs still in it.
                Err(_) => self.fold_here(running.fold.clone())?,
            }
        }
        Ok(())
    }

    fn fold_here(&mut self, fold: Fold) -> Result<()> {
        finish_fold(
            fold.run(self.read, self.pass.end_states.as_deref())?,
            self.whole,
            &mut self.output,
        );
        Ok(())
    }
}

fn estimate_rows(read: &Connection, pk: i64, budget: u64) -> Result<u64> {
    // These are covering-index counts, capped at the first row that would
    // exceed the current allowance. The stored summary count can be stale.
    let rows: u64 = read
        .prepare_cached(
            "SELECT count(*) FROM (SELECT 1 FROM message WHERE session_pk = ?1 LIMIT ?2)",
        )?
        .query_row(params![pk, budget + 1], |row| row.get(0))?;
    if rows > budget {
        return Ok(rows);
    }
    let events: u64 = read
        .prepare_cached(
            "SELECT count(*) FROM (SELECT 1 FROM event WHERE session_pk = ?1 LIMIT ?2)",
        )?
        .query_row(params![pk, budget - rows + 1], |row| row.get(0))?;
    Ok(rows + events)
}
