use super::*;
use polylogue_model::notice::PendingDelivery;
use serde_json::json;

pub(super) fn operation(
    d: &Daemon,
) -> Result<Arc<polylogue_reading::operation::Context>, HeldNoticeBody> {
    d.operation_context(&polylogue_reading::operation::Context::worker_authorship(
        "polylogue-notices",
    ))
    .map_err(HeldNoticeBody::from)
}

#[test]
fn rule_duration_uses_shared_parser_without_overflow() {
    assert_eq!(duration("20m"), Some(1_200_000));
    assert_eq!(duration("-1m"), None);
    assert_eq!(duration("999999999999999999999d"), None);
}

#[test]
fn signal_schema_uses_common_closed_rule_and_delivery_contract() {
    let rule: shared_signals::Rule = serde_json::from_value(
        json!({"name":"test","query":"sessions","fires":{"on_change":{"what":"membership"}}}),
    )
    .unwrap();
    rule.validate(&shared_signals::Configuration {
        value_targets: Default::default(),
        action_commands: Default::default(),
    })
    .unwrap();
    assert_eq!(
        serde_json::from_value::<shared_signals::Rule>(
            json!({"name":"forged","query":"sessions","operator":true})
        )
        .unwrap_err()
        .to_string(),
        "unknown field `operator`, expected one of `name`, `query`, `fires`, `for`, `min_change`, `deliver`, `target`, `command`, `interrupt`, `quiet_hours`, `rate_limit`, `scope`, `to`, `enabled`"
    );
}

fn annotation(author: polylogue_model::Author) -> polylogue_model::annotation::Annotation {
    use polylogue_model::annotation::{Annotation, AnnotationFact, AnnotationKind};
    Annotation {
        fact: AnnotationFact {
            id: "revision".into(),
            root: "family".into(),
            kind: AnnotationKind::Signal,
            key: Some("waiting".into()),
            value: Some(json!({"name":"waiting","query":"sessions","interrupt":true})),
            author,
            via: polylogue_model::authorship::Channel::Import,
            machine: "synthetic-host".into(),
            created_at: Some(polylogue_model::Timestamp::from_unix_ms(1).unwrap()),
            valid_until: None,
            links: vec![],
        },
        commit_number: 0,
    }
}

#[test]
fn notice_rules_refuse_unsupported_fresh_within_instead_of_silently_interrupting() {
    let config = signal_delivery::outlets::Outlets::default().configuration();
    let mut candidate = annotation(polylogue_model::Author::Operator);
    candidate.fact.value.as_mut().unwrap()["fresh_within"] = json!("15m");
    let error = definition(&candidate, &config).unwrap_err();
    assert!(error.contains("unknown field `fresh_within`"), "{error}");
}

#[test]
fn signal_annotation_claims_never_supply_an_active_author_or_revision_epoch() {
    use polylogue_model::{Author, Origin};
    let config = signal_delivery::outlets::Outlets::default().configuration();
    let expected: shared_signals::Rule =
        serde_json::from_value(json!({"name":"waiting","query":"sessions","interrupt":true}))
            .unwrap();
    for author in [
        Author::Operator,
        Author::Script("unit".into()),
        Author::Unattributed,
        Author::Agent(None),
        Author::AgentOrigin(Origin::new("codex").unwrap()),
    ] {
        let mut candidate = annotation(author);
        candidate.commit_number = 999;
        candidate.fact.id = "another-revision".into();
        assert_eq!(definition(&candidate, &config).unwrap(), expected);
    }
}

#[test]
fn signal_definition_uses_typed_fact_and_deployment_validation() {
    let config = signal_delivery::outlets::Outlets::default().configuration();
    let mut candidate = annotation(polylogue_model::Author::Operator);
    candidate.fact.key = Some("different-name".into());
    assert_eq!(
        definition(&candidate, &config).unwrap_err(),
        "invalid/notice_rule: signal name must match its annotation key"
    );
    candidate.fact.key = Some("waiting".into());
    candidate.fact.value = Some(
        json!({"name":"waiting","query":"sessions","deliver":"action","command":"unconfigured"}),
    );
    assert_eq!(
        definition(&candidate, &config).unwrap_err(),
        "action command is not configured"
    );
    let mut with_command = config.clone();
    with_command.action_commands.insert("unconfigured".into());
    assert_eq!(
        definition(&candidate, &with_command)
            .unwrap()
            .command
            .as_deref(),
        Some("unconfigured")
    );
    let mut candidate = annotation(polylogue_model::Author::Operator);
    candidate.fact.kind = polylogue_model::annotation::AnnotationKind::Note;
    candidate.fact.key = None;
    candidate.fact.value = Some(json!("ordinary note"));
    candidate
        .fact
        .links
        .push(polylogue_model::annotation::AnnotationLink {
            role: polylogue_model::annotation::LinkRole::About,
            reference: polylogue_model::Reference::parse("session:claude-code:s1").unwrap(),
            seen_hash: None,
            quote: None,
            reading_version: None,
        });
    candidate.fact.validate().unwrap();
    assert_eq!(
        definition(&candidate, &config).unwrap_err(),
        "annotation is not a signal"
    );
}

#[test]
fn refreshing_rules_on_a_new_machine_does_not_advance_authored_history() {
    use std::sync::atomic::{AtomicI64, Ordering};
    let at = Arc::new(AtomicI64::new(1_792_332_000_000));
    let sampled = Arc::clone(&at);
    let clock = polylogue_model::WallClock::new(move || {
        jiff::Timestamp::from_millisecond(sampled.load(Ordering::SeqCst)).unwrap()
    });
    let mut fixture = crate::test_daemon::start_with_clock("synthetic", clock);
    fixture.pause_notices();
    let position = || {
        fixture
            .daemon
            .reads
            .reader()
            .unwrap()
            .read_position()
            .unwrap()
            .authored
    };
    let before = position();
    evaluate::Worker::default()
        .refresh(&fixture.daemon, operation(&fixture.daemon).unwrap())
        .unwrap();
    assert!(load(&fixture.daemon).unwrap().is_none());
    at.fetch_add(30_000, Ordering::SeqCst);
    evaluate::Worker::default()
        .refresh(&fixture.daemon, operation(&fixture.daemon).unwrap())
        .unwrap();
    assert!(load(&fixture.daemon).unwrap().is_none());
    assert_eq!(position(), before);
}

pub(super) fn pending_delivery(name: &str) -> PendingDelivery {
    polylogue_store::fixture::notices::pending_delivery("synthetic", name, 0, true)
}

#[test]
fn restart_recovers_confirmed_deliveries_and_unknown_attempts() {
    use shared_signals::notifications::NotificationState;
    let mut fixture = crate::test_daemon::start_with_clock(
        "synthetic",
        polylogue_model::WallClock::fixed(
            jiff::Timestamp::from_millisecond(1_792_332_000_000).unwrap(),
        ),
    );
    fixture.pause_notices();
    let ready = polylogue_store::fixture::notices::pending_delivery(
        "synthetic",
        "confirmed-before-worker",
        1_792_332_000_000,
        true,
    );
    let unknown = pending_delivery("interrupted-after-unknown");
    let ready_id = ready.metadata.delivery.id().to_owned();
    let unknown_id = unknown.metadata.delivery.id().to_owned();
    let mut state = NotificationState::default();
    let began = state.begin(unknown.metadata.notice.clone());
    let context = operation(&fixture.daemon).unwrap();
    let reader = fixture.daemon.reads.reader().unwrap();
    let attention = local_attention(&reader, &context).unwrap();
    drop(reader);
    let mut checkpoint = load(&fixture.daemon)
        .unwrap()
        .unwrap_or_else(|| initial(&fixture.daemon, &context, &attention).unwrap());
    let prior = load(&fixture.daemon)
        .unwrap()
        .map(|c| c.identity().unwrap());
    checkpoint.notifications = Some(state);
    persist(
        &fixture.daemon,
        &context,
        prior,
        checkpoint,
        vec![ready, unknown],
        began
            .into_iter()
            .map(|receipt| Event::Desktop { receipt })
            .collect(),
    )
    .unwrap();
    fixture.restart();
    // The durable attempt can precede the status worker's next snapshot.
    // Wait for the public receipt itself, then check the recovered state.
    let failed = shared_signals::AttemptResult::NotSent("no_notification_server".into());
    let expected = json!(failed);
    fixture.wait_for(|status| {
        status["notices"]["latest"]
            .as_array()
            .is_some_and(|latest| {
                latest.iter().any(|notice| {
                    notice["id"] == ready_id.as_str()
                        && notice["outlets"].as_array().is_some_and(|outlets| {
                            outlets.iter().any(|event| {
                                event["event"] == "desktop"
                                    && event["receipt"]["outcome"] == expected
                            })
                        })
                })
            })
    });
    fixture.pause_notices();
    let state = load(&fixture.daemon)
        .unwrap()
        .unwrap()
        .notifications
        .unwrap();
    assert_eq!(state.attempt(&ready_id).unwrap().desktop, Some(failed));
    let preserved = state.attempt(&unknown_id).unwrap();
    assert_eq!(
        preserved.desktop,
        Some(shared_signals::AttemptResult::Unknown)
    );
    assert!(!preserved.retried);
    let mut receipts = Vec::new();
    fixture
        .daemon
        .reads
        .reader()
        .unwrap()
        .visit_notices(|stored| {
            if stored.id == unknown_id {
                receipts = stored.events;
            }
            Ok(())
        })
        .unwrap();
    assert_eq!(receipts.len(), 1);
}

/// The notices worker on its own thread, stopped and joined on drop.
struct Worker {
    stop: Option<polylogue_store::cancellation::Cancellation>,
    thread: Option<std::thread::JoinHandle<std::io::Result<()>>>,
}
impl Drop for Worker {
    fn drop(&mut self) {
        if let Some(stop) = self.stop.take() {
            stop.cancel();
        }
        if let Some(thread) = self.thread.take() {
            thread.join().unwrap().unwrap();
        }
    }
}
/// Reads and new content leave the stored checkpoint unchanged; an authored
/// commit makes its rule visible in status.
#[test]
fn reads_and_content_preserve_the_checkpoint_before_an_authored_rule() {
    let mut fixture = crate::test_daemon::start("synthetic");
    fixture.pause_notices();
    let context = operation(&fixture.daemon).unwrap();
    let (prior, checkpoint) = load_or_initial(
        &fixture.daemon,
        &fixture.daemon.reads.reader().unwrap(),
        &context,
    )
    .unwrap();
    assert!(prior.is_none());
    let baseline = checkpoint.identity().unwrap();
    persist(&fixture.daemon, &context, None, checkpoint, vec![], vec![]).unwrap();
    assert_eq!(
        load(&fixture.daemon).unwrap().unwrap().identity().unwrap(),
        baseline
    );
    *fixture.daemon.notice_rules.lock().unwrap() = None;
    let stop = fixture.daemon.archive.stop().child();
    let stopped = stop.clone();
    let daemon = Arc::clone(&fixture.daemon);
    let worker = Worker {
        stop: Some(stop),
        thread: Some(std::thread::spawn(move || run(daemon, stopped))),
    };
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    fixture.wait_for(|status| {
        assert!(
            std::time::Instant::now() < deadline,
            "startup did not reach status: {status}"
        );
        status["notice_rules"]["rules"].is_array()
    });
    let writes = &fixture.daemon.writer();
    let committed = writes.completion_commits();
    let read = crate::test_daemon::Call::new(
        "rows",
        json!({"selection":"messages", "steps":[{"verb":"read"}]}),
    )
    .answer(&fixture.daemon);
    assert!(read.value().is_some(), "{read:?}");
    let records = committed.recv().unwrap();
    assert!(records.query_records && !records.authored, "{records:?}");
    let source = fixture.home.join(".claude/projects/-p/s1.jsonl");
    let mut bytes = std::fs::read(&source).unwrap();
    bytes.extend_from_slice(polylogue_testkit::claude_user("u2", "s1", "later").as_bytes());
    std::fs::write(&source, bytes).unwrap();
    loop {
        if committed.recv().unwrap().content {
            break;
        }
    }
    assert_eq!(
        load(&fixture.daemon).unwrap().unwrap().identity().unwrap(),
        baseline
    );
    let write = UserWrite::Assert {
        annotations: vec![polylogue_model::annotation::NewAnnotation {
            kind: polylogue_model::annotation::AnnotationKind::Signal,
            key: Some("authored-wake".into()),
            value: Some(json!({"name":"authored-wake","query":"sessions"})),
            valid_until: None,
            links: vec![],
        }],
    };
    let context = operation(&fixture.daemon).unwrap();
    writes
        .archive()
        .user(context.invocation().request("authored-wake".into(), write))
        .unwrap();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    fixture.wait_for(|status| {
        assert!(
            std::time::Instant::now() < deadline,
            "rule did not reach status: {status}"
        );
        status["notice_rules"]["rules"]
            .as_array()
            .is_some_and(|rules| rules.iter().any(|rule| rule["name"] == "authored-wake"))
    });
    drop(worker);
    assert_eq!(
        load(&fixture.daemon).unwrap().unwrap().identity().unwrap(),
        baseline
    );
}

#[test]
fn completion_commit_wakes_rules_while_operation_clock_is_stopped() {
    const FIXED: i64 = 1_792_332_000_000;
    let mut fixture = crate::test_daemon::start_with_clock(
        "synthetic",
        polylogue_model::WallClock::fixed(jiff::Timestamp::from_millisecond(FIXED).unwrap()),
    );
    fixture.pause_notices();
    evaluate::Worker::default()
        .refresh(&fixture.daemon, operation(&fixture.daemon).unwrap())
        .unwrap();
    assert!(load(&fixture.daemon).unwrap().is_none());
    *fixture.daemon.notice_rules.lock().unwrap() = None;
    let stop = fixture.daemon.archive.stop().child();
    let stopped = stop.clone();
    let daemon = Arc::clone(&fixture.daemon);
    let worker = Worker {
        stop: Some(stop),
        thread: Some(std::thread::spawn(move || run(daemon, stopped))),
    };
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    fixture.wait_for(|status| {
        assert!(
            std::time::Instant::now() < deadline,
            "startup did not reach status: {status}"
        );
        status["notice_rules"]["rules"].is_array()
    });
    assert!(load(&fixture.daemon).unwrap().is_none());
    let writes = &fixture.daemon.writer();
    let committed = writes.completion_commits();
    let write = UserWrite::Assert {
        annotations: vec![polylogue_model::annotation::NewAnnotation {
            kind: polylogue_model::annotation::AnnotationKind::Signal,
            key: Some("completion-wake".into()),
            value: Some(json!({"name":"completion-wake","query":"sessions"})),
            valid_until: None,
            links: vec![],
        }],
    };
    let context = operation(&fixture.daemon).unwrap();
    assert_eq!(context.clock.now.as_millisecond(), FIXED);
    let outcome = writes
        .archive()
        .user(context.invocation().request("cue:rule".into(), write))
        .unwrap();
    assert!(!outcome.repeat);
    let reader = fixture.daemon.reads.reader().unwrap();
    let stored = reader
        .annotation(&polylogue_model::RevisionReference::exact(
            outcome.id.clone(),
            outcome.id.clone(),
        ))
        .unwrap()
        .expect("acknowledged rule row is visible");
    assert_eq!(
        stored.fact.value.as_ref().unwrap()["name"],
        "completion-wake"
    );
    drop(reader);
    committed
        .try_recv()
        .expect("writer acknowledgment followed its committed cue");
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    fixture.wait_for(|status| {
        assert!(
            std::time::Instant::now() < deadline,
            "completion cue did not reach status: {status}"
        );
        status["notice_rules"]["rules"]
            .as_array()
            .is_some_and(|rules| {
                rules.iter().any(|rule| {
                    rule["name"] == "completion-wake"
                        && rule["author"]
                            .as_str()
                            .is_some_and(|author| author != "unavailable")
                })
            })
    });
    drop(worker);
    let status = crate::protocol::into_value(
        crate::test_daemon::Call::new("status", json!({})).answer(&fixture.daemon),
    )
    .unwrap();
    assert!(
        status["notice_rules"]["rules"]
            .as_array()
            .unwrap()
            .iter()
            .any(|rule| rule["name"] == "completion-wake" && rule["held"]["reason"].is_string())
    );
    assert!(
        load(&fixture.daemon).unwrap().is_none(),
        "an unconfirmed annotation must not create a checkpoint"
    );
    assert_eq!(fixture.daemon.config.requests.now().unix_ms(), FIXED);
}

#[test]
fn unavailable_dependencies_keep_the_annotation_pending() {
    use shared_signals::{ActiveRule, Evaluation, Occurrence, Origin, Row, RuleVersion};
    use std::sync::atomic::{AtomicI64, Ordering};
    let at = Arc::new(AtomicI64::new(1_792_332_000_000));
    let sampled = Arc::clone(&at);
    let clock = polylogue_model::WallClock::new(move || {
        jiff::Timestamp::from_millisecond(sampled.load(Ordering::SeqCst)).unwrap()
    });
    let mut fixture = crate::test_daemon::start_with_clock("synthetic", clock);
    fixture.pause_notices();
    let context = operation(&fixture.daemon).unwrap();
    let reader = fixture.daemon.reads.reader().unwrap();
    let attention = local_attention(&reader, &context).unwrap();
    drop(reader);
    let prior = load(&fixture.daemon)
        .unwrap()
        .map(|checkpoint| checkpoint.identity().unwrap());
    let mut checkpoint = initial(&fixture.daemon, &context, &attention).unwrap();
    let calendar = DayCalendar::new(context.clock.day.clone());
    let now = context.clock.now.as_millisecond();
    let active = ActiveRule {
        version: RuleVersion {
            product: "polylogue".into(),
            id: "authored:kept".into(),
            revision: 7,
        },
        rule: serde_json::from_value(
            json!({"name":"kept","query":"sessions","for":"1h","interrupt":true}),
        )
        .unwrap(),
        author: shared_signals::Author::Operator,
        via: "historical-claim".into(),
        live: true,
        shipped: Default::default(),
    };
    checkpoint.evaluator = Evaluator::new(now, vec![active.clone()], &calendar).unwrap();
    checkpoint
        .evaluator
        .observe(Evaluation {
            rule: active.version.clone(),
            at: now,
            complete: true,
            value: None,
            rows: vec![Row {
                occurrence: Occurrence {
                    id: "waiting".into(),
                    period: "one".into(),
                },
                reference: "session:synthetic".into(),
                observed: now,
                start: Some(now),
                end: None,
                origin: Origin::Source,
                evidence: json!({"observed":now}),
            }],
        })
        .unwrap();
    assert!(
        !checkpoint
            .evaluator
            .reports(now, &calendar)
            .unwrap()
            .iter()
            .any(|report| matches!(report, shared_signals::Report::Fired(_)))
    );
    assert_eq!(checkpoint.evaluator.pending_count(), 1);
    checkpoint.rules = vec![active];
    persist(
        &fixture.daemon,
        &context,
        prior,
        checkpoint.clone(),
        vec![],
        vec![],
    )
    .unwrap();
    let before = checkpoint.identity().unwrap();
    at.fetch_add(2 * shared_signals::HOUR, Ordering::SeqCst);
    // An empty current-looking annotation read does not show a withdrawal or closure.
    evaluate::Worker::default()
        .refresh(&fixture.daemon, operation(&fixture.daemon).unwrap())
        .unwrap();
    assert_eq!(
        load(&fixture.daemon).unwrap().unwrap().identity().unwrap(),
        before
    );
    let context = operation(&fixture.daemon).unwrap();
    fixture
        .daemon
        .writer()
        .archive()
        .user(context.invocation().request(
            "asserted:signal".into(),
            UserWrite::Assert {
                annotations: vec![polylogue_model::annotation::NewAnnotation {
                    kind: polylogue_model::annotation::AnnotationKind::Signal,
                    key: Some("waiting".into()),
                    value: Some(json!({"name":"waiting","query":"sessions","interrupt":true})),
                    valid_until: None,
                    links: vec![],
                }],
            },
        ))
        .unwrap();
    evaluate::Worker::default()
        .refresh(&fixture.daemon, operation(&fixture.daemon).unwrap())
        .unwrap();
    assert_eq!(
        load(&fixture.daemon).unwrap().unwrap().identity().unwrap(),
        before
    );
    let mut delivered = 0;
    fixture
        .daemon
        .reads
        .reader()
        .unwrap()
        .visit_notices(|_| {
            delivered += 1;
            Ok(())
        })
        .unwrap();
    assert_eq!(delivered, 0);
    let status = fixture.daemon.notice_rules.lock().unwrap();
    let Some(NoticeRules::Observed { rules, held, .. }) = status.as_ref() else {
        panic!("{status:?}")
    };
    let rule = rules.iter().find(|r| r.name == "waiting").unwrap();
    assert_ne!(rule.author, "unavailable");
    assert!(rule.held.is_some());
    assert!(!held.iter().any(|h| h.id.as_ref() == Some(&rule.id)));
}

/// A rule's last firing is the latest time of any of its stored
/// deliveries, per rule name.
#[test]
fn signal_rules_report_when_they_last_fired() {
    let mut fixture = crate::test_daemon::start_with_clock(
        "synthetic",
        polylogue_model::WallClock::fixed(
            jiff::Timestamp::from_millisecond(1_792_332_000_000).unwrap(),
        ),
    );
    fixture.pause_notices();
    let context = operation(&fixture.daemon).unwrap();
    let reader = fixture.daemon.reads.reader().unwrap();
    let attention = local_attention(&reader, &context).unwrap();
    let mut history = polylogue_store::read::LastFirings::default();
    assert!(history.read(&reader).unwrap().is_empty());
    drop(reader);
    let checkpoint = load(&fixture.daemon)
        .unwrap()
        .unwrap_or_else(|| initial(&fixture.daemon, &context, &attention).unwrap());
    let prior = load(&fixture.daemon)
        .unwrap()
        .map(|c| c.identity().unwrap());
    let delivery = |rule: &str, occurrence: &str, at: i64| {
        polylogue_store::fixture::notices::pending_delivery(rule, occurrence, at, true)
    };
    persist(
        &fixture.daemon,
        &context,
        prior,
        checkpoint,
        vec![
            delivery("waiting", "first", 5_000),
            delivery("waiting", "second", 9_000),
            delivery("waiting", "third", 7_000),
            delivery("stalled", "only", 2_000),
        ],
        vec![],
    )
    .unwrap();
    let reader = fixture.daemon.reads.reader().unwrap();
    let firings = history.read(&reader).unwrap().clone();
    assert_eq!(&firings, history.read(&reader).unwrap());
    assert_eq!(
        &firings,
        polylogue_store::read::LastFirings::default()
            .read(&reader)
            .unwrap()
    );
    assert_eq!(
        firings.into_iter().collect::<Vec<_>>(),
        [("stalled".to_owned(), 2_000), ("waiting".to_owned(), 9_000)]
    );
}

#[test]
fn authored_rule_replaces_shipped_and_withdrawal_restores_it() {
    let defaults = evaluate::defaults();
    let waiting = defaults
        .iter()
        .find(|r| r.rule.name == "agent waiting on you")
        .unwrap();
    let mut edited = waiting.clone();
    edited.version.id = "authored:choice".into();
    edited.author = shared_signals::Author::Operator;
    edited.rule.enabled = false;
    let effective = shared_signals::effective_rules(&defaults, &[edited]).unwrap();
    assert!(
        !effective
            .iter()
            .any(|r| r.rule.name == waiting.rule.name && r.rule.enabled)
    );
    let restored = shared_signals::effective_rules(&defaults, &[]).unwrap();
    assert!(restored.contains(waiting));
}

#[test]
fn waiting_session_notifies_after_five_minutes_once() {
    use std::sync::atomic::{AtomicI64, Ordering};
    let at = Arc::new(AtomicI64::new(1_792_332_000_000));
    let sampled = Arc::clone(&at);
    let clock = polylogue_model::WallClock::new(move || {
        jiff::Timestamp::from_millisecond(sampled.load(Ordering::SeqCst)).unwrap()
    });
    let mut fixture = crate::test_daemon::start_with_clock("synthetic", clock);
    fixture.pause_notices();
    let d = &fixture.daemon;
    let mut worker = evaluate::Worker::default();
    let mut step = |elapsed| {
        at.fetch_add(elapsed, Ordering::SeqCst);
        worker.refresh(d, operation(d).unwrap()).unwrap().1
    };
    assert!(step(0).is_empty());
    let spool = fixture
        .config
        .spool_dir(polylogue_sources::hook_spool::ORIGIN);
    std::fs::create_dir_all(&spool).unwrap();
    let line = json!({"at_ns": "1792332000000000000", "event":"Notification",
        "provider":"claude-code","session_id":"s1",
        "payload":{"session_id":"s1","notification_type":"permission_prompt"}});
    std::fs::write(spool.join("session-events.ndjson"), format!("{line}\n")).unwrap();
    fixture.wait_for(|_| {
        d.reads
            .reader()
            .unwrap()
            .live_state("claude-code:s1", at.load(Ordering::SeqCst))
            .unwrap()
            .is_some_and(|s| s.view.state == polylogue_model::live::LiveState::Waiting)
    });
    assert!(step(1).is_empty());
    assert!(step(299_999).is_empty());
    let fired = step(1);
    assert_eq!(fired.len(), 1);
    assert_eq!(
        fired[0].record.text,
        "agent waiting on you · session:claude-code:s1"
    );
    assert!(!fired[0].metadata.delivery.decision.interrupts());
    assert!(step(300_000).is_empty());
}

/// A held edit is visible under the same name but cannot replace the
/// last confirmed policy, even when the evaluator starts again.
#[test]
fn a_watch_keeps_one_identity_across_held_and_confirmed_policy_changes() {
    use crate::test_daemon::Call;
    let mut fixture = crate::test_daemon::start("existing session");
    fixture.pause_notices();
    let d = &fixture.daemon;
    let mut worker = evaluate::Worker::default();
    let mut identity = None;
    for (hold, held, revision) in [
        ("1m", true, 0),
        ("2m", false, 1),
        ("3m", true, 1),
        ("4m", false, 2),
    ] {
        let request = Call::new("rows", json!({
            "selection":"sessions", "all":true, "steps":[{"verb":"save","name":"policy-change","watch":true,"hold":hold}]
        })).by_operator();
        let request = if held {
            request.channel(command_surface::Via::Daemon)
        } else {
            request
        };
        crate::test_answers::step(request.answer(d));
        let before = load(d).unwrap();
        if hold == "3m" {
            worker = evaluate::Worker::default();
            std::fs::write(
                fixture.home.join(".claude/projects/-p/new.jsonl"),
                polylogue_testkit::claude_user("u2", "new", "during the hold"),
            )
            .unwrap();
            fixture.wait_for(|s| s["store"]["messages"] == 2);
        }
        let (_, deliveries) = worker.refresh(d, operation(d).unwrap()).unwrap();
        assert!(deliveries.is_empty());
        let status = d.notice_rules.lock().unwrap().clone();
        let Some(NoticeRules::Observed {
            rules,
            held: separate,
            unusable,
        }) = status
        else {
            panic!("the evaluator did not report its rules")
        };
        let matching: Vec<_> = rules.iter().filter(|r| r.name == "policy-change").collect();
        let [rule] = matching.as_slice() else {
            panic!("{rules:?}")
        };
        let id = identity.get_or_insert_with(|| rule.id.clone());
        assert_eq!(&rule.id, &*id);
        assert_eq!(rule.held.is_some(), held, "{hold}: {rule:?}");
        assert!(
            !separate
                .iter()
                .any(|r| r.id.as_deref() == Some(id.as_str()))
        );
        assert!(!unusable.iter().any(|r| r.id == *id));
        let after = load(d).unwrap();
        if revision == 0 {
            assert!(before.is_none() && after.is_none());
            continue;
        }
        let checkpoint = after.unwrap();
        let version = &checkpoint
            .rules
            .iter()
            .find(|r| r.version.id == *id)
            .unwrap()
            .version;
        assert_eq!(version.revision, revision, "{hold}");
        // The shared checkpoint records that this rule is incomplete and
        // still evaluates other rules. Its last complete answer must stand.
        let occurrence = |name| shared_signals::Occurrence {
            id: format!("session:claude-code:{name}"),
            period: String::new(),
        };
        let observed = checkpoint
            .evaluator
            .observed_row(version, &occurrence("s1"))
            .unwrap();
        assert_eq!(checkpoint.evaluator.incomplete().contains(version), held);
        if held {
            assert_eq!(
                before
                    .unwrap()
                    .evaluator
                    .observed_row(version, &occurrence("s1")),
                Some(observed)
            );
        }
        assert_eq!(
            checkpoint
                .evaluator
                .observed_row(version, &occurrence("new"))
                .is_some(),
            revision == 2,
            "{hold}"
        );
    }
}

#[test]
fn watch_ignores_baseline_and_fires_once_per_logical_session() {
    let mut fixture = crate::test_daemon::start_with_sources_and_workers(
        "existing session",
        &|home| {
            std::fs::create_dir_all(home.join(".codex/sessions")).unwrap();
        },
        0,
        2,
    );
    fixture.pause_notices();
    let d = &fixture.daemon;
    // Ask for both physical rows. The default listing already groups
    // forks and would hide a missing logical-root lookup in the evaluator.
    let response = crate::test_daemon::Call::new(
        "rows",
        json!({
            "selection":"sessions where physical:true","steps":[{"verb":"save","name":"new-sessions","watch":true}]
        }),
    )
    .by_operator()
    .answer(d);
    assert!(response.value().is_some(), "{response:?}");
    let mut worker = evaluate::Worker::default();
    let (_, pending) = worker.refresh(d, operation(d).unwrap()).unwrap();
    assert!(pending.is_empty());
    let checkpoint = load(d).unwrap().expect("watch baseline installed");
    assert!(
        checkpoint
            .rules
            .iter()
            .any(|r| r.rule.name == "new-sessions"),
        "{:?}",
        d.notice_rules.lock().unwrap()
    );
    let mut restored = evaluate::Worker::default();
    assert!(
        restored
            .refresh(d, operation(d).unwrap())
            .unwrap()
            .1
            .is_empty()
    );
    assert!(
        polylogue_store::read::LastFirings::default()
            .read(&d.reads.reader().unwrap())
            .unwrap()
            .is_empty()
    );
    // Morrow #6 is a fork of #5. Both are captured after adoption.
    let morrow = polylogue_testkit::Morrow::lay_out(polylogue_testkit::MorrowSet::Main);
    let source = morrow.home.join(".codex/sessions");
    let target = fixture.home.join(".codex/sessions");
    for (day, time, suffix) in [("05", "16-00-00", "0005"), ("06", "09-30-00", "0006")] {
        let path = format!(
            "2026/10/{day}/rollout-2026-10-{day}T{time}-01a20000-{suffix}-7000-8000-00000000{suffix}.jsonl"
        );
        let file = target.join(&path);
        std::fs::create_dir_all(file.parent().unwrap()).unwrap();
        std::fs::copy(source.join(path), file).unwrap();
    }
    fixture.wait_for(|_| {
        let answer = crate::test_daemon::Call::new(
            "rows",
            json!({"selection":"sessions where physical:true origin:codex"}),
        )
        .answer(d);
        answer.value().is_some_and(|v| {
            v["reply"]["rows"]
                .as_array()
                .is_some_and(|rows| rows.len() == 2)
        })
    });
    let (_, fired) = restored.refresh(d, operation(d).unwrap()).unwrap();
    assert_eq!(fired.len(), 1);
    assert_eq!(
        fired[0].record.text,
        "new-sessions · session:codex:01a20000-0005-7000-8000-000000000005"
    );
    assert!(
        evaluate::Worker::default()
            .refresh(d, operation(d).unwrap())
            .unwrap()
            .1
            .is_empty()
    );
}

#[tokio::test]
async fn evaluation_wakes_on_commit_and_next_due_only() {
    let mut fixture = crate::test_daemon::start("existing session");
    fixture.pause_notices();
    let d = &fixture.daemon;
    let mut worker = evaluate::Worker::default();
    let (due, initial) = worker.refresh(d, operation(d).unwrap()).unwrap();
    assert!(initial.is_empty() && due.is_none());
    let deadline = std::time::Duration::from_millis(100);
    assert!(
        tokio::time::timeout(deadline, desktop::wait_until(due, 0))
            .await
            .is_err()
    );
    tokio::time::timeout(deadline, desktop::wait_until(Some(30), 30))
        .await
        .unwrap();
}

async fn run_outlet(
    settings: signal_delivery::outlets::OutletSettings,
    action: bool,
) -> (String, Vec<Event>) {
    use signal_delivery::outlets::{Loopback, Outlets};
    let mut fixture = crate::test_daemon::start_with_outlets(
        Outlets::new(settings, &["claude", "codex"], Loopback::Refused).unwrap(),
    );
    fixture.pause_notices();
    let d = &fixture.daemon;
    let context = operation(d).unwrap();
    let (prior, mut checkpoint) = load_or_initial(d, &d.reads.reader().unwrap(), &context).unwrap();
    let at = context.clock.now.as_millisecond();
    let mut delivery =
        polylogue_store::fixture::notices::pending_delivery("synthetic", "one", at, false)
            .metadata
            .delivery;
    let mut rule = evaluate::defaults().remove(0);
    rule.version = delivery.fired.trigger.rule.clone();
    rule.rule.name = "synthetic".into();
    rule.rule.duration = shared_signals::Duration(0);
    if action {
        rule.rule.deliver = shared_signals::Deliver::Action;
        rule.rule.command = Some("run".into());
        delivery.fired.channel = shared_signals::Channel::Action;
    } else {
        rule.rule.deliver = shared_signals::Deliver::Value;
        rule.rule.target = Some("result".into());
    }
    checkpoint.rules = vec![rule];
    let id = delivery.id().to_owned();
    let pending = outlets::commit(d, &context, prior, checkpoint, vec![delivery]).unwrap();
    let (requests, _receiver) = tokio::sync::mpsc::unbounded_channel();
    outlets::deliver(d, &context, pending, &requests)
        .await
        .unwrap();
    let mut events = vec![];
    d.reads
        .reader()
        .unwrap()
        .visit_notices(|stored| {
            assert_eq!(stored.id, id);
            events.extend(stored.events.into_iter().map(|e| e.event));
            Ok(())
        })
        .unwrap();
    (id, events)
}

#[tokio::test]
async fn polylogue_value_rule_writes_target() {
    use signal_delivery::outlets::{OutletSettings, ValueTarget};
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("value");
    let mut settings = OutletSettings::default();
    settings
        .values
        .insert("result".into(), ValueTarget::File { path: path.clone() });
    let (id, events) = run_outlet(settings, false).await;
    let output: shared_signals::Delivery =
        serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    assert_eq!(output.id(), id);
    assert_eq!(output.fired.value, Some(2.0));
    assert!(events.iter().any(|e|matches!(e,Event::Outlet{receipt} if receipt.outcome==shared_signals::AttemptResult::Delivered)));
}

#[tokio::test]
async fn polylogue_action_rule_runs_command_with_deadline() {
    use signal_delivery::outlets::OutletSettings;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("attempt");
    let mut settings = OutletSettings {
        deadline_ms: 500,
        ..Default::default()
    };
    settings.actions.insert(
        "run".into(),
        shared_signals::notifications::RouteCommand {
            program: "/bin/sh".into(),
            arguments: vec![
                "-c".into(),
                r#"printf '%s' "$1" >> "$0"; exec sleep 30"#.into(),
                path.display().to_string(),
            ],
        },
    );
    let (id, events) = tokio::time::timeout(
        std::time::Duration::from_secs(10),
        run_outlet(settings, true),
    )
    .await
    .unwrap();
    assert_eq!(
        std::fs::read_to_string(path).unwrap(),
        format!("delivery:{id}")
    );
    assert!(!events.is_empty());
    assert!(events.iter().all(|e|matches!(e,Event::Outlet{receipt} if receipt.outcome==shared_signals::AttemptResult::Unknown)));
}

/// A stall is told once when it is found and once when it is over, however
/// often the rules run meanwhile and though its count of files changes.
#[test]
fn stalled_capture_is_told_once_and_its_end_once() {
    let mut fixture = crate::test_daemon::start("synthetic");
    fixture.pause_notices();
    let mut worker = evaluate::Worker::default();
    let stall = |files| {
        let since = polylogue_model::Timestamp::from_unix_ms(1_792_332_000_000).unwrap();
        fixture.daemon.status.update(|status| {
            status.capture_stalled = (files > 0).then(|| polylogue_engine::CaptureStall {
                since,
                files,
                path: "/synthetic/session.jsonl".into(),
            });
        });
    };
    let mut told = |files| {
        stall(files);
        let context = operation(&fixture.daemon).unwrap();
        let (_, pending) = worker.refresh(&fixture.daemon, context).unwrap();
        pending
            .into_iter()
            .map(|pending| {
                assert!(pending.record.refs.is_empty());
                pending.record.text
            })
            .collect::<Vec<_>>()
    };
    assert!(told(0).is_empty());
    let started = told(1);
    assert_eq!(started.len(), 1, "{started:?}");
    assert!(
        started[0].starts_with("capture stalled · since "),
        "{started:?}"
    );
    assert!(told(3).is_empty());
    let ended = told(0);
    assert_eq!(ended.len(), 1, "{ended:?}");
    assert!(
        ended[0].starts_with("capture stalled · ended: from "),
        "{ended:?}"
    );
    assert!(told(0).is_empty());
}

/// A fill that will take too long is told once, with why, and again only for
/// another fill.
#[test]
fn a_slow_fill_is_told_once_with_the_stage_that_limits_it() {
    let mut fixture = crate::test_daemon::start("synthetic");
    fixture.pause_notices();
    let mut worker = evaluate::Worker::default();
    let mut told = |fill: Option<(i64, u64)>| {
        fixture.daemon.status.update(|status| {
            status.slow_fill = fill.map(|(since, projected_seconds)| polylogue_engine::SlowFill {
                since: polylogue_model::Timestamp::from_unix_ms(since).unwrap(),
                projected_seconds,
                target_seconds: 3600,
                last_seconds: Some(4620),
                limited_by: polylogue_engine::FillStage::Writing,
                busy_percent: 93,
            });
        });
        let context = operation(&fixture.daemon).unwrap();
        let (_, pending) = worker.refresh(&fixture.daemon, context).unwrap();
        pending
            .into_iter()
            .map(|pending| pending.record.text)
            .collect::<Vec<_>>()
    };
    let first = 1_792_332_000_000;
    assert!(told(None).is_empty());
    let started = told(Some((first, 15_000)));
    assert_eq!(started.len(), 1, "{started:?}");
    assert!(
        started[0].starts_with(
            "slow index fill · about 4 h 10 min, against a target of 1 h 0 min and 1 h 17 min \
             last time; limited by writing to the database, busy 93% of the time"
        ),
        "{started:?}"
    );
    assert!(told(Some((first, 16_000))).is_empty());
    assert!(told(None).is_empty());
    assert_eq!(told(Some((first + 86_400_000, 9_000))).len(), 1);
}

/// No further capture or index commit is needed to raise the alarm.
#[test]
fn watched_append_interrupts_while_ingestion_is_held() {
    use polylogue_store::fault;
    use std::io::Write;
    use std::time::{Duration, Instant};
    let mut fixture = crate::test_daemon::start("first");
    fixture.config.capture_stall_after = Duration::from_millis(300);
    fixture.restart();
    fixture.wait_for(|s| s["notice_rules"]["rules"].is_array());
    let source = fixture.home.join(".claude/projects/-p");
    let hold = fault::pause("loop.summaries_pending", "");
    std::fs::write(
        source.join("held.jsonl"),
        polylogue_testkit::claude_user("h", "held", "held"),
    )
    .unwrap();
    hold.wait().unwrap();
    let mut file = std::fs::OpenOptions::new()
        .append(true)
        .open(source.join("s1.jsonl"))
        .unwrap();
    let start = Instant::now();
    file.write_all(polylogue_testkit::claude_user("u2", "s1", "private text").as_bytes())
        .unwrap();
    drop(file);
    let daemon = &fixture.daemon;
    let until = start + Duration::from_secs(15);
    loop {
        let seen = daemon.status.changes();
        let status =
            crate::protocol::into_value(crate::test_daemon::call(daemon, "status", json!({})))
                .unwrap();
        if let Some(notice) = status["notices"]["latest"]
            .as_array()
            .and_then(|list| list.first())
            && notice["outlets"]
                .as_array()
                .is_some_and(|events| events.iter().any(|e| e["event"] == "desktop"))
        {
            assert!(start.elapsed() >= fixture.config.capture_stall_after);
            assert!(
                status["headline"]["words"]
                    .as_str()
                    .unwrap()
                    .starts_with("capture stalled")
            );
            assert!(
                notice["text"]
                    .as_str()
                    .unwrap()
                    .starts_with("capture stalled · since ")
            );
            assert!(!notice.to_string().contains("s1.jsonl"));
            assert!(!notice.to_string().contains("private text"));
            assert_eq!(status["notices"]["last_day"], 1);
            break;
        }
        assert!(
            Instant::now() < until,
            "no desktop attempt while held: {status}"
        );
        daemon.status.wait_past(seen, until, None);
    }
    hold.release();
    fixture.wait_for(|s| {
        s["store"]["messages"] == 3
            && s["notices"]["last_day"] == 2
            && s["notices"]["latest"][0]["text"]
                .as_str()
                .is_some_and(|s| s.starts_with("capture stalled · ended"))
    });
}

#[test]
fn unreadable_sources_interrupt_once_after_an_hour_and_clear_on_recovery() {
    use std::sync::atomic::{AtomicI64, Ordering};
    let at = Arc::new(AtomicI64::new(1_792_332_000_000));
    let sampled = Arc::clone(&at);
    let clock = polylogue_model::WallClock::new(move || {
        jiff::Timestamp::from_millisecond(sampled.load(Ordering::SeqCst)).unwrap()
    });
    let mut fixture = crate::test_daemon::start_with_clock("synthetic", clock);
    fixture.pause_notices();
    let d = &fixture.daemon;
    let mut worker = evaluate::Worker::default();
    let mut step = |elapsed, paths: &[&str]| {
        at.fetch_add(elapsed, Ordering::SeqCst);
        d.status.update(|s| {
            s.last_report.unreadable_roots = paths.iter().map(std::path::PathBuf::from).collect()
        });
        worker.refresh(d, operation(d).unwrap()).unwrap()
    };
    let (due, pending) = step(1, &["/private/a"]);
    assert!(pending.is_empty());
    assert_eq!(due, Some(at.load(Ordering::SeqCst) + 3_600_000));
    assert!(step(3_599_999, &[]).1.is_empty());
    assert!(step(2, &["/private/b"]).1.is_empty());
    assert!(step(3_599_999, &["/private/b"]).1.is_empty());
    let (_, pending) = step(1, &["/private/b"]);
    assert_eq!(pending.len(), 1);
    assert!(pending[0].metadata.delivery.decision.interrupts());
    assert!(
        pending[0]
            .record
            .text
            .starts_with("source unreadable · since ")
    );
    assert!(
        !serde_json::to_string(&pending)
            .unwrap()
            .contains("/private")
    );
    assert!(step(1, &["/private/b", "/private/c"]).1.is_empty());
    assert!(step(1, &[]).1.is_empty());
}

#[test]
fn recorded_brief_failure_is_passive_and_does_not_repeat() {
    use polylogue_model::{DeliveryEvent, DeliveryOutcome, DeliverySender, user::Delivery};
    let mut fixture = crate::test_daemon::start("synthetic");
    fixture.pause_notices();
    let d = &fixture.daemon;
    let mut worker = evaluate::Worker::default();
    let mut step = || worker.refresh(d, operation(d).unwrap()).unwrap().1;
    assert!(step().is_empty());
    let write = |id: &str, write| {
        d.writer()
            .archive()
            .user(operation(d).unwrap().invocation().request(id.into(), write))
            .unwrap();
    };
    write(
        "lost",
        UserWrite::Deliver(Delivery {
            recipient_kind: "session".into(),
            recipient_id: Some("claude-code:s1".into()),
            sender: DeliverySender::Hook,
            event: DeliveryEvent::SessionBrief,
            cwd: None,
            text: "private brief".into(),
            refs: vec![],
            left_out: vec![],
            read_position: None,
            channel: None,
            control: None,
            chat: None,
        }),
    );
    write(
        "failed",
        UserWrite::DeliveryEvent {
            delivery: "lost".into(),
            outcome: DeliveryOutcome::NotSent,
            channel: None,
            reason: None,
            detail: None,
        },
    );
    let pending = step();
    assert_eq!(pending.len(), 1);
    assert_eq!(pending[0].record.text, "brief lost · delivery:lost");
    assert!(!pending[0].metadata.delivery.decision.interrupts());
    assert!(step().is_empty());
}

/// Imports into `to` what `from` holds.
fn restore(from: &Daemon, to: &Daemon) {
    let pack = to.archive.paths().home().join("restored.pack");
    from.archive
        .export_pack(&pack, &Default::default(), "test", 0, &|| Ok(()))
        .unwrap();
    to.archive
        .import_pack(to.writer().archive(), &pack, &|| Ok(()))
        .unwrap();
}

/// Restoring a pack into a serving archive is not news: neither a brief the
/// other archive lost nor an occurrence it told of is told again.
#[test]
fn what_another_archive_told_or_lost_is_not_told_after_a_restore() {
    use polylogue_model::{DeliveryEvent, DeliveryOutcome, DeliverySender, user::Delivery};
    use std::sync::atomic::{AtomicI64, Ordering};
    const START: i64 = 1_792_332_000_000;
    let at = Arc::new(AtomicI64::new(START));
    let start = || {
        let sampled = Arc::clone(&at);
        let mut fixture = crate::test_daemon::start_with_clock(
            "synthetic",
            polylogue_model::WallClock::new(move || {
                jiff::Timestamp::from_millisecond(sampled.load(Ordering::SeqCst)).unwrap()
            }),
        );
        fixture.pause_notices();
        fixture
    };
    let wait_for_session = |fixture: &crate::test_daemon::TestDaemon| {
        let spool = fixture
            .config
            .spool_dir(polylogue_sources::hook_spool::ORIGIN);
        std::fs::create_dir_all(&spool).unwrap();
        let line = json!({"at_ns": "1792332000000000000", "event":"Notification",
            "provider":"claude-code","session_id":"s1",
            "payload":{"session_id":"s1","notification_type":"permission_prompt"}});
        std::fs::write(spool.join("session-events.ndjson"), format!("{line}\n")).unwrap();
        fixture.wait_for(|_| {
            let reader = fixture.daemon.reads.reader().unwrap();
            reader
                .live_state("claude-code:s1", at.load(Ordering::SeqCst))
                .unwrap()
                .is_some_and(|s| s.view.state == polylogue_model::live::LiveState::Waiting)
        });
    };
    let step = |worker: &mut evaluate::Worker, d: &Daemon, elapsed| {
        at.fetch_add(elapsed, Ordering::SeqCst);
        let pending = worker.refresh(d, operation(d).unwrap()).unwrap().1;
        pending
            .into_iter()
            .map(|told| told.record.text)
            .collect::<Vec<_>>()
    };

    let (first, second) = (start(), start());
    let (mut old, mut new) = (evaluate::Worker::default(), evaluate::Worker::default());
    assert!(step(&mut old, &first.daemon, 0).is_empty());
    assert!(step(&mut new, &second.daemon, 0).is_empty());
    let write = |id: &str, write| {
        let d = &first.daemon;
        let request = operation(d).unwrap().invocation().request(id.into(), write);
        d.writer().archive().user(request).unwrap();
    };
    write(
        "lost",
        UserWrite::Deliver(Delivery {
            recipient_kind: "session".into(),
            recipient_id: Some("claude-code:s1".into()),
            sender: DeliverySender::Hook,
            event: DeliveryEvent::SessionBrief,
            cwd: None,
            text: "a brief".into(),
            refs: vec![],
            left_out: vec![],
            read_position: None,
            channel: None,
            control: None,
            chat: None,
        }),
    );
    write(
        "failed",
        UserWrite::DeliveryEvent {
            delivery: "lost".into(),
            outcome: DeliveryOutcome::NotSent,
            channel: None,
            reason: None,
            detail: None,
        },
    );
    wait_for_session(&first);
    assert_eq!(
        step(&mut old, &first.daemon, 1),
        ["brief lost · delivery:lost"]
    );
    assert_eq!(
        step(&mut old, &first.daemon, 300_000),
        ["agent waiting on you · session:claude-code:s1"]
    );

    restore(&first.daemon, &second.daemon);
    wait_for_session(&second);
    for elapsed in [1, 300_000, 300_000] {
        assert_eq!(
            step(&mut new, &second.daemon, elapsed),
            Vec::<String>::new()
        );
    }
}

/// A query cannot use a partial index. An observed stall must still reach
/// the operator without waiting for the parser to publish another row.
#[test]
fn status_rules_remain_live_during_an_index_fill() {
    use polylogue_store::fault::{self, Action};
    use std::time::Duration;
    let mut fixture = crate::test_daemon::start_with_workers("synthetic", 1);
    let index = fixture.daemon.archive.paths.index_db();
    fault::arm("parse", "", Action::Hold, 0, 1);
    fixture.restart_after_stop(|| {
        rusqlite::Connection::open(&index)
            .unwrap()
            .execute_batch("PRAGMA user_version=1; CREATE TABLE synthetic_older(value)")
            .unwrap();
    });
    let _release: fault::ReleaseOnDrop = fault::ReleaseOnDrop;
    assert!(fault::wait_held_within(Duration::from_secs(30)));
    fixture.pause_notices();
    let d = &fixture.daemon;
    assert!(d.reads.reader().unwrap().index_filling().unwrap());
    let mut worker = evaluate::Worker::default();
    assert!(
        worker
            .refresh(d, operation(d).unwrap())
            .unwrap()
            .1
            .is_empty()
    );
    d.status.update(|status| {
        status.capture_stalled = Some(polylogue_engine::CaptureStall {
            since: polylogue_model::Timestamp::from_unix_ms(1_792_332_000_000).unwrap(),
            files: 1,
            path: "/private/held.jsonl".into(),
        })
    });
    let (_, pending) = worker.refresh(d, operation(d).unwrap()).unwrap();
    assert_eq!(pending.len(), 1);
    assert!(pending[0].metadata.delivery.decision.interrupts());
    assert_eq!(pending[0].metadata.notice.command_hint, "polylogue status");
}

fn delivery(event: polylogue_model::DeliveryEvent) -> polylogue_model::user::Delivery {
    polylogue_model::user::Delivery {
        recipient_kind: "session".into(),
        recipient_id: Some("claude-code:s1".into()),
        sender: polylogue_model::DeliverySender::Hook,
        event,
        cwd: None,
        text: "a brief".into(),
        refs: vec![],
        left_out: vec![],
        read_position: None,
        channel: None,
        control: None,
        chat: None,
    }
}

/// The rule for lost briefs asks only of briefs with a `not_sent` event.
/// That names the same deliveries as its whole query does, whatever their
/// IDs hold and whatever came after, and a restart tells nothing again.
#[test]
fn a_lost_brief_is_told_once_whatever_else_was_delivered() {
    use polylogue_model::{DeliveryEvent, DeliveryOutcome};
    let mut fixture = crate::test_daemon::start("synthetic");
    fixture.pause_notices();
    let d = &fixture.daemon;
    let write = |id: &str, write| {
        d.writer()
            .archive()
            .user(operation(d).unwrap().invocation().request(id.into(), write))
            .unwrap();
    };
    let outcome = |id: &str, delivery: &str, outcome| {
        write(
            id,
            UserWrite::DeliveryEvent {
                delivery: delivery.into(),
                outcome,
                channel: None,
                reason: None,
                detail: None,
            },
        );
    };
    let told = |worker: &mut evaluate::Worker| {
        let pending = worker.refresh(d, operation(d).unwrap()).unwrap().1;
        pending
            .into_iter()
            .map(|told| told.record.text)
            .collect::<Vec<_>>()
    };
    let mut worker = evaluate::Worker::default();
    assert!(told(&mut worker).is_empty());

    write(
        "sent",
        UserWrite::Deliver(delivery(DeliveryEvent::SessionBrief)),
    );
    outcome("sent-first", "sent", DeliveryOutcome::NotSent);
    outcome("sent-then", "sent", DeliveryOutcome::Delivered);
    write("turn", UserWrite::Deliver(delivery(DeliveryEvent::Message)));
    outcome("turn-failed", "turn", DeliveryOutcome::NotSent);
    write(
        "open",
        UserWrite::Deliver(delivery(DeliveryEvent::SearchBrief)),
    );
    assert!(told(&mut worker).is_empty());

    let odd = r#"cue:a "b" \c|d"#;
    write(
        odd,
        UserWrite::Deliver(delivery(DeliveryEvent::SearchBrief)),
    );
    outcome("odd-failed", odd, DeliveryOutcome::NotSent);
    assert_eq!(told(&mut worker), [format!("brief lost · delivery:{odd}")]);
    outcome("open-failed", "open", DeliveryOutcome::NotSent);
    assert_eq!(told(&mut worker), ["brief lost · delivery:open"]);
    assert!(told(&mut worker).is_empty());
    assert!(told(&mut evaluate::Worker::default()).is_empty());
}

/// The steps of evaluating the rules after a commit, on an archive that
/// holds this many old briefs, each one delivered.
fn steps_after_a_commit(briefs: u32) -> u64 {
    let mut fixture = crate::test_daemon::start("synthetic");
    fixture.pause_notices();
    let d = &fixture.daemon;
    rusqlite::Connection::open(d.archive.paths().authored_db())
        .unwrap()
        .execute_batch(&format!(
            "BEGIN;
             UPDATE meta SET value=CAST(value AS INTEGER)+1 WHERE key='commit_number';
             CREATE TEMP TABLE at AS SELECT CAST(value AS INTEGER) AS n FROM meta
               WHERE key='commit_number';
             WITH RECURSIVE n(x) AS (VALUES(1) UNION ALL SELECT x+1 FROM n WHERE x<{briefs})
             INSERT INTO delivery(id,recipient_kind,sender,event,at,content_hash,bytes,body,
                 refs_json,execution,commit_number)
               SELECT 'old-'||x,'operator','hook','session_brief',x,x'00',0,x'00','[]','live',
                 (SELECT n FROM temp.at) FROM n;
             INSERT INTO delivery_event(delivery,outcome,at,request,commit_number)
               SELECT id,'delivered',at,'request-'||id,commit_number FROM delivery
               WHERE id LIKE 'old-%';
             COMMIT;"
        ))
        .unwrap();
    let mut worker = evaluate::Worker::default();
    worker.refresh(d, operation(d).unwrap()).unwrap();
    let context = operation(d).unwrap();
    let limit = polylogue_store::read::limit::ReadLimit::without_deadline(Default::default())
        .with_statement_costs();
    let (_, pending) = limit.scope(|| worker.refresh(d, context)).unwrap();
    assert!(pending.is_empty());
    limit.statement_steps()
}

#[test]
fn old_deliveries_are_not_read_again_after_a_commit() {
    let (few, many) = (steps_after_a_commit(100), steps_after_a_commit(10_000));
    assert!(few > 0);
    assert!(
        many < 2 * few && many < 20_000,
        "{few} steps with 100 old briefs, {many} with 10,000"
    );
}
