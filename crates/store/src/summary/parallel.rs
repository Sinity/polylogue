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
    pub(crate) stop: Cancellation,
}

thread_local! {
    // A borrowed worker belongs to one engine and keeps its read cache between folds.
    static READ: RefCell<Option<Connection>> = const { RefCell::new(None) };
}

type FoldResult = Result<Option<(SessionWrite, u64)>>;

/// A fold owns its session until its computation ends. On an early error the
/// coordinator still joins the other computations before another pass starts.
struct Running {
    fold: Fold,
    id: String,
    result: Receiver<FoldResult>,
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
        id: String,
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
                    if slot.is_none() {
                        let conn = archive.open_index_connection(&path)?;
                        conn.pragma_update(None, "cache_size", -(cache_mib * 1024))?;
                        let stop = stop.clone();
                        conn.progress_handler(10_000, Some(move || stop.is_cancelled()))?;
                        *slot = Some(conn);
                    }
                    stop.check()?;
                    work.run(slot.as_ref().expect("opened"), states.as_deref())
                })
            });
            let _ = done.send(outcome);
        });
        (self.submit)(job).then(|| Running {
            fold: fold.clone(),
            id,
            result,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn finish(
        &self,
        pass: &Pass<'_>,
        read: &Connection,
        write: &mut dyn FnMut(Write) -> Result<Vec<bool>>,
        stopping: &dyn Fn() -> bool,
        asked: &dyn Fn() -> Vec<ask::SummaryRequest>,
        whole: &mut FromStartCount,
        folds: impl Iterator<Item = Fold>,
        mut output: Vec<SessionWrite>,
    ) -> Result<u64> {
        let mut in_flight = VecDeque::new();
        let mut waiting = Vec::new();
        let mut done = 0;
        for fold in folds {
            if stopping() {
                return Err(crate::StoreError::WriterGone);
            }
            if is_large(read, fold.pk)? {
                // Only one large session's transcript and fold states can
                // allocate at a time, and its result goes straight to the writer.
                while let Some(running) = in_flight.pop_front() {
                    collect(running, read, pass, whole, &mut output)?;
                }
                waiting.extend(asked());
                done += write_folds(write, &mut output, !waiting.is_empty())?;
                pass.answer(read, write, stopping, std::mem::take(&mut waiting))?;
                finish_fold(
                    fold.run(read, pass.end_states.as_deref())?,
                    whole,
                    &mut output,
                );
                done += write_folds(write, &mut output, false)?;
                continue;
            }
            done += answer_waiting(
                pass,
                read,
                write,
                stopping,
                asked,
                &in_flight,
                &mut waiting,
                &mut output,
            )?;
            while !waiting.is_empty() {
                let running = in_flight
                    .pop_front()
                    .expect("a fold a reader is waiting for");
                collect(running, read, pass, whole, &mut output)?;
                done += answer_waiting(
                    pass,
                    read,
                    write,
                    stopping,
                    asked,
                    &in_flight,
                    &mut waiting,
                    &mut output,
                )?;
            }
            if in_flight.len() < self.slots
                && let Some(running) =
                    self.lend(&fold, session_id(read, fold.pk)?, pass.end_states.clone())
            {
                in_flight.push_back(running);
            } else {
                finish_fold(
                    fold.run(read, pass.end_states.as_deref())?,
                    whole,
                    &mut output,
                );
                if let Some(running) = in_flight.pop_front() {
                    collect(running, read, pass, whole, &mut output)?;
                }
            }
        }
        while let Some(running) = in_flight.pop_front() {
            collect(running, read, pass, whole, &mut output)?;
            done += answer_waiting(
                pass,
                read,
                write,
                stopping,
                asked,
                &in_flight,
                &mut waiting,
                &mut output,
            )?;
        }
        Ok(done + write_folds(write, &mut output, false)?)
    }
}

#[allow(clippy::too_many_arguments)]
fn answer_waiting(
    pass: &Pass<'_>,
    read: &Connection,
    write: &mut dyn FnMut(Write) -> Result<Vec<bool>>,
    stopping: &dyn Fn() -> bool,
    asked: &dyn Fn() -> Vec<ask::SummaryRequest>,
    in_flight: &VecDeque<Running>,
    waiting: &mut Vec<ask::SummaryRequest>,
    output: &mut Vec<SessionWrite>,
) -> Result<u64> {
    waiting.extend(asked());
    if waiting.is_empty() {
        return Ok(0);
    }
    let mut ready = Vec::new();
    for request in std::mem::take(waiting) {
        let id = request.session.to_string();
        let busy = in_flight.iter().any(|job| job.id == id);
        let pk = if !busy && !in_flight.is_empty() {
            read.scalar_optional(
                "SELECT s.pk FROM session s JOIN summary_pending p ON p.session_pk = s.pk WHERE s.id = ?1",
                [&id],
            )?
        } else {
            None
        };
        if busy
            || pk
                .map(|pk| is_large(read, pk))
                .transpose()?
                .unwrap_or(false)
        {
            waiting.push(request);
        } else {
            ready.push(request);
        }
    }
    if ready.is_empty() {
        return Ok(0);
    }
    let done = write_folds(write, output, true)?;
    pass.answer(read, write, stopping, ready)?;
    Ok(done)
}

fn collect(
    running: Running,
    read: &Connection,
    pass: &Pass<'_>,
    whole: &mut FromStartCount,
    output: &mut Vec<SessionWrite>,
) -> Result<()> {
    let result = match running.result.recv() {
        Ok(result) => result,
        // A pool can be replaced while a job was still waiting for a worker.
        Err(_) => running.fold.clone().run(read, pass.end_states.as_deref()),
    };
    finish_fold(result?, whole, output);
    Ok(())
}

fn is_large(read: &Connection, pk: i64) -> Result<bool> {
    // Bound the scan and the amount of simultaneous transcript work. The
    // session summary's row count is stale while that summary is pending.
    Ok(read
        .prepare_cached(
            "SELECT EXISTS (SELECT 1 FROM message WHERE session_pk = ?1 LIMIT 1 OFFSET ?2)
             OR EXISTS (SELECT 1 FROM event WHERE session_pk = ?1 LIMIT 1 OFFSET ?2)",
        )?
        .query_row(params![pk, ordered::EVERY * 16 - 1], |row| row.get(0))?)
}
