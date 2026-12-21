use super::*;

/// Each stage's time is kept in the slot its position in `TimedStage::ALL` names.
#[test]
fn stage_slots_follow_the_stage_list() {
    for (slot, stage) in TimedStage::ALL.iter().enumerate() {
        assert_eq!(stage.index(), slot, "{}", stage.name());
    }
    assert_eq!(TimedStage::ALL.len(), NANOS.len());
}

/// Workers of one pool count as one kind; other names stay whole.
#[test]
fn a_trailing_worker_number_is_not_part_of_the_kind() {
    assert_eq!(kind_of("polylogue-parse-11"), "polylogue-parse");
    assert_eq!(kind_of("polylogue-writer"), "polylogue-writer");
    assert_eq!(kind_of("polylogue-search-index"), "polylogue-search-index");
    assert_eq!(kind_of("collect-"), "collect-");
    assert_eq!(kind_of("-3"), "-3");
}

/// A running thread is counted with its CPU so far, and still counted with
/// its whole life once it ends.
#[test]
fn threads_are_counted_while_running_and_after_they_end() {
    record_threads();
    let kind = |name: &str| threads().into_iter().find(|t| t.kind == name);
    let (started, stop) = std::sync::mpsc::channel::<()>();
    let (go, wait) = std::sync::mpsc::channel::<()>();
    let worker = polylogue_model::spawn_named("timing-test-worker-7", move || {
        let until = Instant::now() + Duration::from_millis(30);
        while Instant::now() < until {
            std::hint::black_box(0u64);
        }
        started.send(()).unwrap();
        wait.recv().unwrap();
    })
    .unwrap();
    stop.recv().unwrap();
    let running = kind("timing-test-worker").expect("the running thread's kind");
    assert_eq!((running.started, running.running), (1, 1));
    assert!(running.cpu_seconds.is_some_and(|cpu| cpu > 0.0));
    go.send(()).unwrap();
    worker.join().unwrap();
    let ended = kind("timing-test-worker").expect("the ended thread's kind");
    assert_eq!((ended.started, ended.running), (1, 0));
    assert!(ended.cpu_seconds >= running.cpu_seconds);
    assert!(ended.seconds >= running.seconds);
}
