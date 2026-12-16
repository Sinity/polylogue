//! An import result can wait for the worker to publish a session summary.
//! Transcript reads already have their layout in the committed snapshot.

use crate::Result;
use crate::StoreError;
use polylogue_model::{LockExt, SessionId};
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::sync::{Arc, Mutex, Weak};

/// A session a reader waits for, and where the worker answers. `true` means
/// a summary attempt released the request, so the reader checks the pending
/// mark again. `false` means the worker already saw the session as current.
pub(crate) struct SummaryRequest {
    pub session: SessionId,
    reply: Option<SyncSender<Result<bool>>>,
    waiter: Weak<()>,
}

impl SummaryRequest {
    pub(crate) fn is_waited_for(&self) -> bool {
        self.waiter.strong_count() != 0
    }

    pub(crate) fn answer(mut self, answer: Result<bool>) {
        if let Some(reply) = self.reply.take() {
            // A cancellation may have won the single reply slot.
            reply.try_send(answer).ok();
        }
    }
}

impl Drop for SummaryRequest {
    fn drop(&mut self) {
        // Cancellation listeners hold reply senders too, so dropping this
        // request alone would leave an undated read waiting.
        if let Some(reply) = self.reply.take() {
            // A cancelled reader already has its answer or has dropped the channel.
            reply.try_send(Err(StoreError::WriterGone)).ok();
        }
    }
}

type SummarySubmit = dyn Fn(SummaryRequest) + std::marker::Send;

/// The summary worker for one set of index files, set while its writer runs.
#[derive(Default)]
pub(crate) struct SummaryWorkerHandle {
    worker: Mutex<Option<(u64, Box<SummarySubmit>)>>,
}

/// A question sent to the worker, waiting for its answer.
pub(crate) struct Answer {
    reply: SyncSender<Result<bool>>,
    answer: Receiver<Result<bool>>,
    waiter: Arc<()>,
}

impl SummaryWorkerHandle {
    /// The worker from now on: `send` delivers a question to it. Returns
    /// the registration that [`Self::end`] takes back.
    pub(crate) fn serve(&self, send: impl Fn(SummaryRequest) + std::marker::Send + 'static) -> u64 {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let id = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        *self.worker.locked() = Some((id, Box::new(send)));
        id
    }

    /// The worker registered as `id` stops answering.
    pub(crate) fn end(&self, id: u64) {
        let mut worker = self.worker.locked();
        if worker.as_ref().is_some_and(|(held, _)| *held == id) {
            worker.take();
        }
    }

    /// Asks for a session by ID, since a replacement can change its row key.
    pub(crate) fn ask(&self, session: SessionId) -> Option<Answer> {
        let worker = self.worker.locked();
        let (_, send) = worker.as_ref()?;
        let (reply, answer) = sync_channel(1);
        let waiter = Arc::new(());
        send(SummaryRequest {
            session,
            reply: Some(reply.clone()),
            waiter: Arc::downgrade(&waiter),
        });
        Some(Answer {
            reply,
            answer,
            waiter,
        })
    }
}

impl Answer {
    /// Waits for the worker's answer, until `limit`'s deadline or
    /// cancellation or the process's stop.
    pub(crate) fn wait(
        self,
        limit: Option<&crate::read::limit::ReadLimit>,
        stop: &crate::cancellation::Cancellation,
    ) -> Result<bool> {
        let Self {
            reply,
            answer,
            waiter: _waiter,
        } = self;
        let wake = |reply: SyncSender<Result<bool>>| {
            move || {
                // An answer or the other cancellation listener may have won first.
                reply.try_send(Err(StoreError::Stopped)).ok();
            }
        };
        let _stop: crate::cancellation::CancellationWake = stop.on_cancel(wake(reply.clone()));
        let _cancel: Option<crate::cancellation::CancellationWake> =
            limit.map(|limit| limit.cancellation.on_cancel(wake(reply.clone())));
        drop(reply);
        let answer = loop {
            match limit.and_then(crate::read::limit::ReadLimit::remaining) {
                Some(left) => match answer.recv_timeout(left) {
                    Ok(answer) => break answer,
                    // Past the deadline the check refuses the read.
                    Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                        limit.map_or(Ok(()), crate::read::limit::ReadLimit::check)?;
                    }
                    Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                        break Err(StoreError::WriterGone);
                    }
                },
                None => match answer.recv() {
                    Ok(answer) => break answer,
                    Err(_) => break Err(StoreError::WriterGone),
                },
            }
        };
        stop.check()?;
        if let Some(limit) = limit {
            limit.check()?;
        }
        answer
    }
}
