use super::*;
use crate::notices::tests::operation;
use shared_signals::notifications::Notice;

fn fixture() -> crate::test_daemon::TestDaemon {
    let mut fixture = crate::test_daemon::start_with_clock(
        "synthetic",
        polylogue_model::WallClock::fixed(
            jiff::Timestamp::from_millisecond(1_792_332_000_000).unwrap(),
        ),
    );
    fixture.pause_notices();
    fixture
}

fn seed(d: &Daemon) -> Notice {
    let pending_delivery = crate::notices::tests::pending_delivery("deadline-caller");
    let notice = pending_delivery.metadata.notice.clone();
    let context = operation(d).unwrap();
    let reader = d.reads.reader().unwrap();
    let attention = local_attention(&reader, &context).unwrap();
    drop(reader);
    let previous = load(d).unwrap();
    let prior = previous
        .as_ref()
        .map(Checkpoint::identity)
        .transpose()
        .unwrap();
    let checkpoint = previous.unwrap_or_else(|| initial(d, &context, &attention).unwrap());
    // This fixture only records a pending delivery; no rule fired it.
    persist(
        d,
        &context,
        prior,
        checkpoint,
        vec![pending_delivery],
        vec![],
    )
    .unwrap();
    notice
}

#[tokio::test]
async fn a_stop_made_before_startup_prevents_signal_startup_work() {
    let fixture = fixture();
    let before = load(&fixture.daemon)
        .unwrap()
        .map(|checkpoint| checkpoint.identity().unwrap());
    let stop = CancellationToken::new();
    stop.cancel();
    run(fixture.daemon.clone(), stop).await.unwrap();
    assert_eq!(
        load(&fixture.daemon)
            .unwrap()
            .map(|checkpoint| checkpoint.identity().unwrap()),
        before
    );
}

#[tokio::test]
async fn stopping_drains_submitted_unknown_ack_before_joining_the_worker() {
    let fixture = fixture();
    let notice = seed(&fixture.daemon);
    let id = notice.delivery_id.clone();
    let mut state = NotificationState::default();
    let receipts = state.begin(notice);
    let (updates, mut returned) = mpsc::unbounded_channel();
    let (submitted, wait) = tokio::sync::oneshot::channel();
    let daemon = fixture.daemon.clone();
    let worker = tokio::spawn(async move {
        let (persisted, acknowledged) = tokio::sync::oneshot::channel();
        updates
            .send(NotificationUpdate {
                receipts,
                state,
                persisted,
            })
            .unwrap();
        submitted.send(()).unwrap();
        acknowledged.await.unwrap();
        assert_eq!(
            load(&daemon)
                .unwrap()
                .unwrap()
                .notifications
                .unwrap()
                .attempt(&id)
                .unwrap()
                .desktop,
            Some(shared_signals::AttemptResult::Unknown)
        );
        Ok::<(), zbus::Error>(())
    });
    wait.await.unwrap();
    drain_worker(&fixture.daemon, &mut returned, worker)
        .await
        .unwrap();
}

#[tokio::test]
async fn closed_startup_reader_is_no_failure_when_work_stops() {
    let mut fixture = fixture();
    fixture.stop().unwrap();
    // The daemon's stop already ended reads, but this worker's own token
    // is not cancelled. No new restoration starts.
    run(fixture.daemon.clone(), CancellationToken::new())
        .await
        .unwrap();
}

#[tokio::test]
async fn notification_cleanup_preserves_the_delivery_workers_error() {
    let fixture = fixture();
    let (updates, mut returned) = mpsc::unbounded_channel();
    let worker = tokio::spawn(async move {
        drop(updates);
        Err::<(), _>(zbus::Error::Failure("synthetic delivery failure".into()))
    });
    let error = drain_worker(&fixture.daemon, &mut returned, worker)
        .await
        .unwrap_err();
    assert_eq!(error.reason, "desktop worker: synthetic delivery failure");
}

#[tokio::test]
async fn a_stopped_receipt_read_preserves_the_desktop_workers_outcome() {
    let mut fixture = fixture();
    fixture.stop().unwrap();
    for failed in [false, true] {
        let (updates, mut returned) = mpsc::unbounded_channel();
        let worker = tokio::spawn(async move {
            let (persisted, acknowledged) = tokio::sync::oneshot::channel();
            updates
                .send(NotificationUpdate {
                    receipts: Vec::new(),
                    state: NotificationState::default(),
                    persisted,
                })
                .unwrap();
            assert!(acknowledged.await.is_err(), "the receipt was not written");
            if failed {
                Err(zbus::Error::Failure("synthetic delivery failure".into()))
            } else {
                Ok(())
            }
        });
        let result = drain_worker(&fixture.daemon, &mut returned, worker).await;
        if failed {
            assert_eq!(
                result.unwrap_err().reason,
                "desktop worker: synthetic delivery failure"
            );
        } else {
            result.unwrap();
        }
    }
}

/// Commits close together share one evaluation, a second after the last one
/// ended; the first commit after a quiet time is evaluated at once.
#[test]
fn commits_close_together_share_one_evaluation() {
    let start = Instant::now();
    let after = |ms| start + Duration::from_millis(ms);
    let mut pace = Pace::default();
    assert_eq!(pace.due, None);
    pace.committed(after(0));
    assert_eq!(pace.due, Some(after(0)));
    pace.taken();
    assert_eq!(pace.due, None);
    pace.evaluated(after(20));
    for commit in 0..100 {
        pace.committed(after(30 + commit * 9));
        assert_eq!(pace.due, Some(after(1_020)));
    }
    pace.taken();
    pace.evaluated(after(1_050));
    assert_eq!(pace.due, None);
    pace.committed(after(9_000));
    assert_eq!(pace.due, Some(after(9_000)));
}
