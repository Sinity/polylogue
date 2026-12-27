use super::*;
use polylogue_store::Archive;

/// A reply delivered one byte per read.
struct Trickle<'a>(&'a [u8]);
impl Read for Trickle<'_> {
    fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
        let count = output.len().min(self.0.len()).min(1);
        output[..count].copy_from_slice(&self.0[..count]);
        self.0 = &self.0[count..];
        Ok(count)
    }
}
impl DeadlineRead for Trickle<'_> {
    fn wait_until(&mut self, _: Option<Instant>) -> io::Result<()> {
        Ok(())
    }
}

fn refusal() -> Answer<Value> {
    command_surface::Answer {
        outcome: command_surface::Outcome::Error(crate::protocol::failure(
            polylogue_model::Code::ScopeChanged,
            "scope changed: λ",
        )),
        envelope: command_surface::Envelope {
            notes: vec!["acquire a new reader".into()],
            next: vec![],
            ..Default::default()
        },
    }
}

fn frames(events: &[(&str, Value)], answer: Option<&Answer<Value>>) -> Vec<u8> {
    let mut bytes = Vec::new();
    for (name, value) in events {
        crate::protocol::stream::event(&mut bytes, name, value).unwrap();
    }
    if let Some(answer) = answer {
        crate::protocol::stream::event(&mut bytes, "answer", answer).unwrap();
    }
    bytes
}

#[test]
fn a_finite_reply_is_one_answer_frame_kept_whole_across_split_reads() {
    let bytes = frames(&[], Some(&refusal()));
    let answer = receive(&mut Trickle(&bytes), None, |_| panic!("no events")).unwrap();
    assert_eq!(answer, Some(refusal()));
}

#[test]
fn a_buffered_reply_cannot_outlive_the_call_deadline() {
    let bytes = frames(&[], Some(&refusal()));
    let expired = Instant::now();
    let error = receive(&mut bytes.as_slice(), Some(expired), |_| {
        panic!("no events")
    })
    .unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::TimedOut);
}

#[test]
fn events_arrive_in_order_before_the_answer_that_ends_the_reply() {
    let bytes = frames(
        &[
            ("begin", serde_json::json!({"title":"λ"})),
            ("record", serde_json::json!({"n":1})),
        ],
        Some(&refusal()),
    );
    let mut events = Vec::new();
    let answer = receive(&mut Trickle(&bytes), None, |event| {
        events.push(event.event);
        Ok(false)
    })
    .unwrap();
    assert_eq!(events, ["begin", "record"]);
    assert_eq!(answer, Some(refusal()));
}

#[test]
fn an_incomplete_reply_reports_the_disconnect() {
    let bytes = frames(&[("begin", serde_json::json!({}))], None);
    let answer = receive(&mut Trickle(&bytes), None, |_| Ok(false))
        .unwrap()
        .unwrap();
    let failure = answer.failure().unwrap();
    assert_eq!(failure.code.as_deref(), Some("not_running"));
    assert_eq!(answer.exit_code(), 6);
}

#[test]
fn a_caller_that_stops_at_an_event_reads_no_further() {
    let bytes = frames(
        &[
            ("record", serde_json::json!(1)),
            ("record", serde_json::json!(2)),
        ],
        Some(&refusal()),
    );
    let mut seen = 0;
    let answer = receive(&mut Trickle(&bytes), None, |_| {
        seen += 1;
        Ok(true)
    })
    .unwrap();
    assert_eq!((seen, answer), (1, None));
}

#[test]
fn an_async_caller_that_cancels_hangs_up_its_connection() {
    let dir = tempfile::tempdir().unwrap();
    let address = Address {
        corpus: None,
        archive: polylogue_store::paths::HomePaths::of(dir.path()),
        socket: dir.path().join("daemon.sock"),
    };
    let listener = crate::socket::bind(&address.socket).unwrap();
    // A daemon that takes the request and never answers; its read ends when
    // the caller hangs up.
    let daemon = std::thread::spawn(move || {
        let (stream, _) = listener.accept().unwrap();
        let mut rest = Vec::new();
        (&stream).read_to_end(&mut rest).unwrap();
    });
    let request =
        command_surface::RunnableRequest::new("status", serde_json::json!({}), "cancelled-call");
    let cancelled = tokio_util::sync::CancellationToken::new();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let answer = runtime
        .block_on(async {
            let target = Target::Daemon(address);
            let connection = Default::default();
            let call = call_as_bounded(
                &target,
                &request,
                None,
                &cancelled,
                this_process(),
                None,
                &connection,
            );
            let cancel = async {
                tokio::time::sleep(Duration::from_millis(50)).await;
                cancelled.cancel();
                std::future::pending::<()>().await
            };
            tokio::select! {
                answer = call => answer,
                () = cancel => unreachable!(),
            }
        })
        .unwrap();
    assert_eq!(
        answer.failure().and_then(|failure| failure.code.as_deref()),
        Some("cancelled"),
        "{answer:?}"
    );
    daemon.join().unwrap();
}

/// A call cancelled while the archive's daemon is still opening (its lock
/// held, no socket yet) ends at once as cancelled, and the daemon that
/// publishes its socket afterwards gets nothing from it (operations.md,
/// the daemon).
#[test]
fn a_call_cancelled_before_the_daemon_listens_ends_and_never_reaches_it() {
    let dir = tempfile::tempdir().unwrap();
    let (_archive, _lock) = Archive::open_or_create(dir.path()).unwrap();
    let address = Address {
        corpus: None,
        archive: polylogue_store::paths::HomePaths::of(dir.path()),
        socket: dir.path().join("daemon.sock"),
    };
    let request =
        command_surface::RunnableRequest::new("status", serde_json::json!({}), "withdrawn-call");
    let cancelled = tokio_util::sync::CancellationToken::new();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let started = Instant::now();
    let answer = runtime
        .block_on(async {
            let target = Target::Daemon(address.clone());
            let connection = Default::default();
            let call = call_as_bounded(
                &target,
                &request,
                None,
                &cancelled,
                this_process(),
                None,
                &connection,
            );
            let cancel = async {
                tokio::time::sleep(Duration::from_millis(50)).await;
                cancelled.cancel();
                std::future::pending::<()>().await
            };
            tokio::select! {
                answer = call => answer,
                () = cancel => unreachable!(),
            }
        })
        .unwrap();
    assert_eq!(
        answer.failure().and_then(|failure| failure.code.as_deref()),
        Some("cancelled"),
        "{answer:?}"
    );
    assert!(
        started.elapsed() < Duration::from_secs(5),
        "the call waited for a daemon that never listened"
    );
    // The daemon now publishes its socket: no connection from the call comes.
    let listener = crate::socket::bind(&address.socket).unwrap();
    listener.set_nonblocking(true).unwrap();
    std::thread::sleep(Duration::from_millis(200));
    assert_eq!(
        listener.accept().map(|_| ()).unwrap_err().kind(),
        io::ErrorKind::WouldBlock
    );
}

#[test]
fn a_trickling_request_reader_cannot_renew_the_send_budget() {
    let (client, mut peer) = UnixStream::pair().unwrap();
    let until = Instant::now() + Duration::from_millis(120);
    let reader = std::thread::spawn(move || {
        let mut bytes = [0; 8192];
        while let Ok(n) = peer.read(&mut bytes) {
            if n == 0 {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
    });
    let error = crate::socket::send_until(&client, &vec![1; 8 << 20], until).unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::TimedOut);
    assert!(Instant::now() < until + Duration::from_secs(2));
    drop(client);
    reader.join().unwrap();
}

#[test]
fn an_expired_parent_prevents_sending_even_to_a_ready_socket() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("daemon.sock");
    let listener = crate::socket::bind(&path).unwrap();
    let request = command_surface::RunnableRequest::new("status", serde_json::json!({}), "expired");
    let exchange = Exchange {
        parent_deadline_ms: Some(0),
        budget: Some(Duration::from_secs(30)),
        ..Exchange::new(&request)
    };
    assert_eq!(
        exchange.call(&path).unwrap_err().kind(),
        io::ErrorKind::TimedOut
    );
    for target in [
        Target::Socket(path.clone()),
        Target::Daemon(Address {
            corpus: None,
            archive: HomePaths::of(dir.path()),
            socket: path.clone(),
        }),
    ] {
        let reply = exchange.send(&target).unwrap();
        assert_eq!(
            reply.failure().unwrap().code.as_deref(),
            Some("deadline_exceeded")
        );
    }
    listener.set_nonblocking(true).unwrap();
    assert_eq!(
        listener.accept().unwrap_err().kind(),
        io::ErrorKind::WouldBlock
    );
}

#[test]
fn brief_picker_candidates_and_writes_keep_their_bounds_on_every_channel() {
    use command_surface::{Deadline, LatencyClass, RunnableRequest};
    use polylogue_model::authorship::Channel;
    use serde_json::json;
    for (name, arguments, class, read_ms, wait_ms) in [
        (
            "rows",
            json!({"steps":[{"verb":"brief"}]}),
            LatencyClass::Brief,
            Some(2000),
            Some(2050),
        ),
        (
            "rows",
            json!({"selection":"sessions where parser", "steps":[{"verb":"pick"}]}),
            LatencyClass::Search,
            Some(2000),
            Some(2050),
        ),
        (
            "rows",
            json!({"references":["session:claude-code:s1"], "steps":[{"verb":"pick"}]}),
            LatencyClass::Read,
            Some(2000),
            Some(2050),
        ),
        (
            "set",
            json!({"key":"browser.actions","value":"on"}),
            LatencyClass::Write,
            None,
            None,
        ),
    ] {
        let row = crate::commands::command(name).unwrap();
        let mut request = RunnableRequest::new(name, arguments, "bounds");
        for channel in [Channel::Cli, Channel::Mcp, Channel::Web] {
            let policy = crate::daemon::handler::policy(row, &request.arguments, channel).unwrap();
            assert_eq!(policy.latency(row), class);
            for (deadline, expected_read, expected_wait) in [
                (Deadline::Default, read_ms, wait_ms),
                (
                    Deadline::Milliseconds(17),
                    read_ms.map(|_| 17),
                    wait_ms.map(|_| 67),
                ),
                (Deadline::None, None, None),
            ] {
                request.deadline = deadline;
                assert_eq!(
                    policy.read_duration(deadline, class),
                    expected_read.map(Duration::from_millis),
                    "{channel:?} {request:?}"
                );
                assert_eq!(
                    budget(&request, Some(policy), None),
                    expected_wait.map(Duration::from_millis),
                    "{channel:?} {request:?}"
                );
            }
        }
    }
}
