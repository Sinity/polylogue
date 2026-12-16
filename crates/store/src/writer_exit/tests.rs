use super::*;
use std::sync::atomic::AtomicBool;

#[test]
fn the_first_failure_is_kept_and_wakes_once_registered() {
    let exits = WriterExits::default();
    let (woken, wait) = std::sync::mpsc::sync_channel(4);
    let _wake: crate::cancellation::CancellationWake = exits.on_failure(move || {
        woken.try_send(()).unwrap();
    });
    exits.record("one", Failure::bug("", "first"));
    exits.record("two", Failure::bug("", "second"));
    let recorded = exits.recorded().unwrap();
    assert_eq!(recorded.subject, "one");
    assert!(recorded.message.contains("first"), "{}", recorded.message);
    assert!(wait.try_recv().is_ok());
}

#[test]
fn a_panicking_thread_is_recorded_and_a_closed_one_is_not() {
    let exits = std::sync::Arc::new(WriterExits::default());
    let closed = std::sync::Arc::new(AtomicBool::new(true));
    {
        let (exits, closed) = (exits.clone(), closed.clone());
        std::thread::spawn(move || {
            let _guard = ExitGuard {
                exits: &exits,
                thread: "closed",
                closed: &closed,
            };
        })
        .join()
        .unwrap();
    }
    assert_eq!(exits.recorded(), None);
    let open = std::sync::Arc::new(AtomicBool::new(false));
    let panicked = {
        let exits = exits.clone();
        std::thread::spawn(move || {
            let _guard = ExitGuard {
                exits: &exits,
                thread: "panicking",
                closed: &open,
            };
            panic!("a writer bug");
        })
        .join()
    };
    assert!(panicked.is_err());
    assert_eq!(exits.recorded().unwrap().subject, "panicking");
}
