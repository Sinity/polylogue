use super::*;

impl Admission {
    /// The bytes admitted and not yet released.
    fn held(&self) -> u64 {
        *self.held.lock().unwrap()
    }
}

/// Four large inputs in flight at once, each holding a range's share: the
/// readings held together never exceed the allowance of two ranges, and
/// every input is read. A share above the allowance runs alone.
#[test]
fn pool_admits_by_prepared_memory() {
    let range = 64 << 20;
    let admission = Admission::new(2 * range);
    let parent = Cancellation::default();
    let stop = parent.child();
    let _wake = admission.wake_on_stop(&stop);
    let most = Mutex::new(0);
    std::thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| {
                let admitted = admission.admit(range, &stop).unwrap();
                let held = admission.held();
                let mut most = most.lock().unwrap();
                *most = (*most).max(held);
                drop(most);
                std::thread::sleep(std::time::Duration::from_millis(20));
                drop(admitted);
            });
        }
    });
    let most = *most.lock().unwrap();
    assert!((range..=2 * range).contains(&most), "{most}");
    assert_eq!(admission.held(), 0);
    let alone = admission.admit(10 * range, &stop).unwrap();
    assert_eq!(admission.held(), 2 * range);
    std::thread::scope(|scope| {
        let (finished, done) = std::sync::mpsc::sync_channel(1);
        let (admission, stop) = (&admission, &stop);
        scope.spawn(move || {
            let cancelled = matches!(admission.admit(1, stop), Err(EngineError::Stopped));
            finished.send(cancelled).unwrap();
        });
        parent.cancel();
        assert!(
            done.recv_timeout(std::time::Duration::from_secs(10))
                .unwrap()
        );
    });
    drop(alone);
}
