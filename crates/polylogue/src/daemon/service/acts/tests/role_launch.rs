//! A role address starts at most one instance while another may run:
//! sends to the role are decided one at a time, so a send that arrives
//! while the first launch is under way reaches that instance
//! (session-control.md, roles).

use super::*;

#[test]
fn a_send_during_a_role_launch_reaches_that_launch_instead_of_starting_another() {
    use crate::live_events::fake_codex::FakeCodex;
    use polylogue_model::annotation::{AnnotationKind, NewAnnotation};
    use std::sync::{Arc, Condvar, Mutex};
    let d = test_daemon::start_with_clock("role launch", at("2026-03-01T10:05:00Z"));
    // Turns wait at the app-server until the test opens the gate.
    let gate = Arc::new((Mutex::new((0_u32, false)), Condvar::new()));
    let threads = Arc::new(std::sync::atomic::AtomicU64::new(0));
    let socket = d.daemon.acts.codex();
    std::fs::create_dir_all(socket.parent().unwrap()).unwrap();
    let _server = {
        let gate = Arc::clone(&gate);
        let threads = Arc::clone(&threads);
        FakeCodex::start(&socket, Vec::new(), move |request| {
            match request["method"].as_str() {
                Some("thread/loaded/list") => return json!({"data":[],"nextCursor":null}),
                Some("thread/read") => {
                    return json!({"thread":{"id":request["params"]["threadId"], "status":{"type":"notLoaded"}}});
                }
                Some("thread/start") => {
                    let n = threads.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1;
                    return json!({"thread": {"id": format!("t{n}")}});
                }
                Some("turn/start") => {
                    let (lock, changed) = &*gate;
                    let mut state = lock.lock().unwrap();
                    state.0 += 1;
                    changed.notify_all();
                    while !state.1 {
                        state = changed.wait(state).unwrap();
                    }
                }
                _ => {}
            }
            json!({})
        })
    };
    author(
        &d.daemon,
        &invocation(&d),
        polylogue_store::user_writes::new_request_id(),
        UserWrite::Assert {
            annotations: vec![NewAnnotation {
                kind: AnnotationKind::Role,
                key: Some("reviewer".into()),
                value: Some(json!({"instructions": "Review diffs.", "harness": "codex"})),
                valid_until: None,
                links: vec![],
            }],
        },
    )
    .unwrap();
    // The role ran before, in this directory, and has since stopped.
    let work = tempfile::tempdir().unwrap();
    {
        let (lock, changed) = &*gate;
        lock.lock().unwrap().1 = true;
        changed.notify_all();
    }
    crate::test_answers::ok(
        crate::test_daemon::Call::new(
            "start",
            json!({"role": Some("reviewer"), "cwd": work.path(), "text": "warm up"}),
        )
        .authorship(invocation(&d).authorship)
        .wake(polylogue_reading::operation::Wake::Operator)
        .answer(&d.daemon),
    );
    d.daemon
        .acts
        .release_host(&SessionId::parse("codex:t1").unwrap());
    {
        let (lock, _) = &*gate;
        *lock.lock().unwrap() = (0, false);
    }
    let send = |text: &'static str| {
        let daemon = Arc::clone(&d.daemon);
        let invocation = invocation(&d);
        std::thread::spawn(move || {
            crate::test_answers::json(
                super::super::send(
                    &daemon,
                    &invocation,
                    &polylogue_store::user_writes::new_request_id(),
                    "@[role:reviewer]",
                    text,
                    false,
                    None,
                    None,
                )
                .unwrap(),
            )
        })
    };
    let first = send("first review");
    {
        let (lock, changed) = &*gate;
        let mut state = lock.lock().unwrap();
        while state.0 == 0 {
            state = changed.wait(state).unwrap();
        }
    }
    // The first send's instance exists and its first turn is under way.
    let second = send("second review");
    {
        let (lock, changed) = &*gate;
        lock.lock().unwrap().1 = true;
        changed.notify_all();
    }
    let first = first.join().unwrap();
    let second = second.join().unwrap();
    assert_eq!(first["deliveries"][0]["session"], "codex:t2", "{first}");
    assert_eq!(second["deliveries"][0]["session"], "codex:t2", "{second}");
    assert_eq!(
        threads.load(std::sync::atomic::Ordering::SeqCst),
        2,
        "the warm-up and one launch"
    );
}
