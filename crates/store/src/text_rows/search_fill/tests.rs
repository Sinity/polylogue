use super::*;

#[test]
fn stopping_wakes_search_fill_even_while_a_file_holds_its_batch() {
    for held in [0, 32] {
        let parent = Cancellation::default();
        let stop = parent.child();
        let (wake, work) = unbounded();
        let _wake = wake_on_stop(&stop, &wake);
        let (file, _blocked) = bounded(0);
        let (result, done) = bounded(1);
        std::thread::scope(|scope| {
            scope.spawn(move || {
                let mut coordinator = Coordinator {
                    held: Held {
                        measurements: Default::default(),
                        queued: Arc::new(AtomicUsize::new(held)),
                        memory: 64,
                    },
                    reader: Connection::open_in_memory().unwrap(),
                    entered: Default::default(),
                    files: vec![file],
                    wake,
                    stop,
                    wanted: Vec::new(),
                    settle: None,
                };
                let entry = Entry::Remove { id: 1, bit: 1 };
                result
                    .send(coordinator.send(0, vec![entry], &work))
                    .unwrap();
            });
            parent.cancel();
            assert!(matches!(
                done.recv_timeout(Duration::from_secs(10)).unwrap(),
                Err(StoreError::ReadCancelled)
            ));
        });
    }
}
