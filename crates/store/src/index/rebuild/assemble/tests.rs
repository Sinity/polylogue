use super::*;

#[test]
fn stopping_wakes_a_full_composition_stream() {
    let parent = crate::cancellation::Cancellation::default();
    let stop = parent.child();
    let gate = Gate::new();
    let _wake = gate.wake_on_stop(&stop);
    assert!(gate.take(10, 10));
    std::thread::scope(|scope| {
        let (result, done) = std::sync::mpsc::sync_channel(1);
        let gate = &gate;
        scope.spawn(move || result.send(gate.take(1, 10)).unwrap());
        parent.cancel();
        assert!(
            !done
                .recv_timeout(std::time::Duration::from_secs(10))
                .unwrap()
        );
    });
}
