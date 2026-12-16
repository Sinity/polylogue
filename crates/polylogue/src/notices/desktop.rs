//! Desktop notification delivery: the bus connection, receipt persistence,
//! recovery of undelivered notices, and the loop that drives them beside the
//! signal evaluator.
use super::*;
use shared_signals::notifications::NotificationState;
use signal_delivery::{Deliverer, NotificationRequest, NotificationUpdate};
use tokio::sync::mpsc;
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
                .map_err(|error| {
                    polylogue_store::StoreError::internal(format!(
                        "recover desktop delivery: {error}"
                    ))
                })?;
        }
        Ok(())
    })
}

pub(super) async fn run(d: Arc<Daemon>, stop: CancellationToken) -> Result<(), HeldNoticeBody> {
    let writes = &d.writer();
    // The subscription precedes both startup snapshots. It carries wakeups,
    // not work counters or observation timestamps to rely on.
    let commits = writes.content_and_authored_commits();
    let wake = commits.wake_handle();
    let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let stopped = Arc::clone(&done);
    let (changed, mut changes) = mpsc::channel(1);
    let bridge = tokio::task::spawn_blocking(move || {
        while !stopped.load(std::sync::atomic::Ordering::Acquire) {
            let Ok(_) = commits.recv() else {
                break;
            };
            if stopped.load(std::sync::atomic::Ordering::Acquire) {
                break;
            }
            let forwarded = changed.try_send(());
            if matches!(forwarded, Err(mpsc::error::TrySendError::Closed(()))) {
                break;
            }
        }
    });
    let result = drive(&d, &stop, &mut changes).await;
    done.store(true, std::sync::atomic::Ordering::Release);
    match wake.try_send(()) {
        Ok(()) => {}
        // A queued wake already releases the bridge. Disconnection means it exited.
        Err(
            std::sync::mpsc::TrySendError::Full(())
            | std::sync::mpsc::TrySendError::Disconnected(()),
        ) => {}
    }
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
        }
        tokio::select! {
            update=returned.recv()=>{
                let Some(update) = update else {
                    worker_ended = true;
                    break;
                };
                match persist_update(d,&update) {
                    Ok(())=>if update.persisted.send(()).is_err(){
                        failure=Some(HeldNoticeBody::from("desktop worker stopped before persistence acknowledgement"));
                        break;
                    }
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
                if update.persisted.send(()).is_err() {
                    failure.get_or_insert_with(|| {
                        HeldNoticeBody::from(
                            "desktop worker stopped before persistence acknowledgement",
                        )
                    });
                }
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
