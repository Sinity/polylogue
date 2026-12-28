//! Desktop notification delivery: the bus connection, receipt persistence,
//! recovery of undelivered notices, and the loop that drives them beside the
//! signal evaluator.
use super::*;
use shared_signals::notifications::NotificationState;
use signal_delivery::{Deliverer, NotificationRequest, NotificationUpdate};
use tokio::sync::mpsc;
use tokio::time::{Duration, Instant};
use tokio_util::sync::CancellationToken;

async fn connect(d: &Daemon) -> Option<zbus::Connection> {
    let address = d.config.notification_bus_address.as_deref()?;
    let connection = async { zbus::connection::Builder::address(address)?.build().await }.await;
    match connection {
        Ok(bus) => Some(bus),
        Err(error) => {
            polylogue_store::log!(warning, "desktop notice bus unavailable: {error}");
            None
        }
    }
}

fn persist_update(d: &Daemon, update: &NotificationUpdate) -> Result<(), HeldNoticeBody> {
    let context = d
        .resolve_operation_context(d.invocation(
            &polylogue_reading::operation::Context::worker_authorship("polylogue-notices"),
        ))
        .map_err(HeldNoticeBody::from)?;
    let reader = d.reads.reader()?;
    let (prior, mut checkpoint) = load_or_initial(d, &reader, &context)?;
    drop(reader);
    checkpoint.notifications = Some(update.state.clone());
    // Desktop acts are the operator's acts through the host policy. The
    // receipts themselves are the record of what the operator did.
    if let Some(host) = &mut checkpoint.host {
        let now = context.clock.now.as_millisecond();
        for receipt in &update.receipts {
            host.apply_receipt(receipt, now);
        }
    }
    let events = update
        .receipts
        .iter()
        .cloned()
        .map(|receipt| Event::Desktop { receipt })
        .collect();
    persist(d, &context, prior, checkpoint, vec![], events)
}

fn recover(
    d: &Daemon,
    state: &NotificationState,
    requests: &mpsc::UnboundedSender<NotificationRequest>,
) -> polylogue_store::Result<()> {
    let reader = d.reads.reader()?;
    reader.visit_notices(|stored| {
        let metadata = stored.pending_delivery.metadata;
        let attempted = state.attempt(&stored.id).is_some()
            || stored
                .events
                .iter()
                .any(|event| matches!(event.event, Event::Desktop { .. }));
        if metadata.execution == RunsHere::Live
            && metadata.delivery.decision.interrupts()
            && !attempted
        {
            requests
                .send(NotificationRequest::Deliver(Box::new(metadata.notice)))
                .map_err(|mpsc::error::SendError(_)| polylogue_store::StoreError::WriterGone)?;
        }
        Ok(())
    })
}

pub(super) async fn run(d: Arc<Daemon>, stop: CancellationToken) -> Result<(), HeldNoticeBody> {
    let writes = &d.writer();
    // The subscription precedes both startup snapshots. It carries wakeups,
    // not work counters or observation timestamps to rely on.
    let commits = writes.content_and_authored_commits();
    d.status.wake_notices(commits.wake_handle());
    let ended = polylogue_store::cancellation::Cancellation::default();
    let commits = polylogue_store::completion::CommitWait::new(commits, &ended);
    let (changed, mut changes) = mpsc::channel(1);
    let bridge = tokio::task::spawn_blocking(move || {
        while commits.wait(None) != polylogue_store::completion::Woken::Stopped {
            let forwarded = changed.try_send(());
            if matches!(forwarded, Err(mpsc::error::TrySendError::Closed(()))) {
                break;
            }
        }
    });
    let result = drive(&d, &stop, &mut changes).await;
    ended.cancel();
    let joined = bridge
        .await
        .map_err(|error| HeldNoticeBody::from(format!("signal commit bridge: {error}")));
    result.and(joined)
}

pub(super) async fn wait_until(due: Option<i64>, now: i64) {
    match due {
        None => std::future::pending::<()>().await,
        Some(at) => {
            tokio::time::sleep(std::time::Duration::from_millis(
                at.saturating_sub(now).max(0) as u64,
            ))
            .await
        }
    }
}

/// The least time between the end of one evaluation and one that follows a
/// commit. An archive in use commits several times a second, and every
/// evaluation reads each rule's rows again.
const BETWEEN_EVALUATIONS: Duration = Duration::from_secs(1);

/// When the rules are evaluated for the commits since the last evaluation.
/// A rule's own time is not held back by this.
#[derive(Default)]
struct Pace {
    ended: Option<Instant>,
    due: Option<Instant>,
}

impl Pace {
    /// A commit came at `now`: the first after a quiet time is evaluated at
    /// once, and those that come close together share one evaluation.
    fn committed(&mut self, now: Instant) {
        self.due.get_or_insert_with(|| {
            self.ended
                .map_or(now, |ended| now.max(ended + BETWEEN_EVALUATIONS))
        });
    }

    /// The time to evaluate has come, whether or not the rules can be read.
    fn taken(&mut self) {
        self.due = None;
    }

    /// An evaluation that saw every commit so far ended at `now`.
    fn evaluated(&mut self, now: Instant) {
        *self = Self {
            ended: Some(now),
            due: None,
        };
    }

    async fn wait(&self) {
        match self.due {
            Some(at) => tokio::time::sleep_until(at).await,
            None => std::future::pending().await,
        }
    }
}

async fn drive(
    d: &Arc<Daemon>,
    stop: &CancellationToken,
    changes: &mut mpsc::Receiver<()>,
) -> Result<(), HeldNoticeBody> {
    if stop.is_cancelled() {
        return Ok(());
    }
    let (requests, receiver) = mpsc::unbounded_channel();
    let (updates, mut returned) = mpsc::unbounded_channel();
    let worker = {
        let restored = loop {
            let restored = (|| -> polylogue_store::Result<NotificationState> {
                let state = load(d)?.and_then(|c| c.notifications).unwrap_or_default();
                recover(d, &state, &requests)?;
                Ok(state)
            })();
            // Nothing is readable until the index being built is installed,
            // which is a commit: restore once it is.
            if !matches!(restored, Err(polylogue_store::StoreError::IndexBuilding(_))) {
                break restored;
            }
            tokio::select! {
                _ = stop.cancelled() => return Ok(()),
                changed = changes.recv() => if changed.is_none() {
                    return Ok(());
                },
            }
        };
        let state = match restored {
            Ok(state) => state,
            // The stop request ends reads and closes the reader pool. A
            // worker starting in that same stop has no restoration left to
            // perform; corruption and other failures keep their diagnosis.
            Err(
                polylogue_store::StoreError::Stopped | polylogue_store::StoreError::ReadPoolClosed,
            ) if d.is_stopping() => return Ok(()),
            Err(error) => return Err(error.to_string().into()),
        };
        let connection = tokio::select! {
            _ = stop.cancelled() => return Ok(()),
            connection = connect(d) => connection,
        };
        let deliverer = Deliverer::new(connection, d.config.notices.notifications(), state);
        // The worker ends when the request channel closes; stopping drops it.
        tokio::spawn(signal_delivery::run(deliverer, receiver, updates))
    };
    let mut evaluator = evaluate::Worker::default();
    let mut due = None;
    let mut evaluate = true;
    let mut pace = Pace::default();
    let mut failure = None;
    let mut worker_ended = false;
    loop {
        if stop.is_cancelled() {
            break;
        }
        // Rules read the index; while it is being built with nothing to
        // serve, the next commit (its install among them) evaluates again.
        if evaluate && d.archive.index_state().is_ok_and(|files| !files.serves()) {
            evaluate = false;
        }
        if evaluate {
            let authorship =
                polylogue_reading::operation::Context::worker_authorship("polylogue-notices");
            if stop.is_cancelled() {
                break;
            }
            let context = d.resolve_operation_context(d.invocation(&authorship));
            due = None;
            let result = async {
                let context = context?;
                let (next, pending) = evaluator.refresh(d, Arc::clone(&context))?;
                due = next;
                outlets::deliver(d, &context, pending, &requests).await
            }
            .await;
            match result {
                Ok(()) => {}
                Err(error) if error.during_stop(d) => break,
                Err(error) => report(d, &error),
            }
            evaluate = false;
            pace.evaluated(Instant::now());
        }
        tokio::select! {
            update=returned.recv()=>{
                let Some(update) = update else {
                    worker_ended = true;
                    break;
                };
                match persist_update(d,&update) {
                    // Persistence is complete even if the requesting task was cancelled.
                    Ok(()) => { update.persisted.send(()).ok(); }
                    Err(error) if error.during_stop(d)=>break,
                    Err(error)=>{failure=Some(error);break;}
                }
            }
            changed=changes.recv()=>{
                if changed.is_none(){
                    if !stop.is_cancelled() && !d.is_stopping() {
                        failure=Some(HeldNoticeBody::from("signal commit subscription stopped"));
                    }
                    break;
                }
                pace.committed(Instant::now());
            }
            _=pace.wait()=>{
                pace.taken();
                evaluate=true;
            }
            _=wait_until(due, d.config.requests.now().unix_ms())=>{
                evaluate=true;
            }
            _=stop.cancelled()=>break,
        }
    }
    stop.cancel();
    drop(requests);
    if let Err(error) = drain_worker(d, &mut returned, worker).await {
        failure.get_or_insert(error);
    }
    if worker_ended {
        // Joining above keeps a delivery error; channel closure alone is
        // only the fallback when that worker returned successfully.
        failure.get_or_insert_with(|| HeldNoticeBody::from("desktop worker stopped"));
    }
    match failure {
        Some(error) => Err(error),
        None => Ok(()),
    }
}

/// Receipt persistence is cleanup after cancellation, never another effect.
async fn drain_worker(
    d: &Daemon,
    returned: &mut mpsc::UnboundedReceiver<NotificationUpdate>,
    worker: tokio::task::JoinHandle<zbus::Result<()>>,
) -> Result<(), HeldNoticeBody> {
    let mut failure = None;
    while let Some(update) = returned.recv().await {
        match persist_update(d, &update) {
            Ok(()) => {
                // Draining may outlive the task awaiting confirmation.
                update.persisted.send(()).ok();
            }
            Err(error) if error.during_stop(d) => {}
            Err(error) => {
                failure.get_or_insert(error);
            }
        }
    }
    match worker.await {
        Ok(Ok(())) => {}
        Ok(Err(error)) => {
            failure.get_or_insert_with(|| HeldNoticeBody::from(format!("desktop worker: {error}")));
        }
        Err(error) => {
            failure.get_or_insert_with(|| {
                HeldNoticeBody::from(format!("desktop worker join: {error}"))
            });
        }
    }
    failure.map_or(Ok(()), Err)
}

#[cfg(test)]
mod tests;
