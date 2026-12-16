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
fn signal_annotation_claims_never_supply_an_active_author_or_revision_epoch() {
    use polylogue_model::{Author, Origin};
    let config = crate::config::NoticeDeployment::default().rule_configuration();
    let expected = Definition {
        family: "family".into(),
        rule: serde_json::from_value(json!({"name":"waiting","query":"sessions","interrupt":true}))
            .unwrap(),
    };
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
    let config = crate::config::NoticeDeployment::default().rule_configuration();
    let mut candidate = annotation(polylogue_model::Author::Operator);
    assert_eq!(
        definition(&candidate, &config).unwrap(),
        Definition {
            family: "family".into(),
            rule: serde_json::from_value(
                json!({"name":"waiting","query":"sessions","interrupt":true})
            )
            .unwrap(),
        }
    );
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
            .rule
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
    refresh_rules(&fixture.daemon, operation(&fixture.daemon).unwrap()).unwrap();
    assert!(load(&fixture.daemon).unwrap().is_none());
    at.fetch_add(30_000, Ordering::SeqCst);
    refresh_rules(&fixture.daemon, operation(&fixture.daemon).unwrap()).unwrap();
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
    fixture.wait_for(|_| {
        load(&fixture.daemon)
            .unwrap()
            .and_then(|c| c.notifications)
            .and_then(|state| state.attempt(&ready_id).cloned())
            .is_some_and(|attempt| {
                attempt.desktop
                    == Some(shared_signals::AttemptResult::NotSent(
                        "no_notification_server".into(),
                    ))
            })
    });
    fixture.pause_notices();
    let state = load(&fixture.daemon)
        .unwrap()
        .unwrap()
        .notifications
        .unwrap();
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
    // Status shows the committed desktop outcome of each recent notice,
    // so a failed delivery reads apart from one never attempted.
    let reply = crate::test_answers::ok(
        crate::test_daemon::Call::new("status", json!({})).answer(&fixture.daemon),
    );
    let status = &reply["notices"];
    let shown = status["latest"]
        .as_array()
        .unwrap()
        .iter()
        .find(|notice| notice["id"] == ready_id.as_str())
        .unwrap_or_else(|| panic!("{status}"));
    assert!(
        shown["outlets"]
            .to_string()
            .contains("no_notification_server"),
        "{status}"
    );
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
    refresh_rules(&fixture.daemon, operation(&fixture.daemon).unwrap()).unwrap();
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
        !status["notice_rules"]["held"]
            .as_array()
            .unwrap()
            .is_empty()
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
    refresh_rules(&fixture.daemon, operation(&fixture.daemon).unwrap()).unwrap();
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
    refresh_rules(&fixture.daemon, operation(&fixture.daemon).unwrap()).unwrap();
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
    assert!(
        rules
            .iter()
            .any(|rule| rule.name == "waiting" && rule.author != "unavailable")
    );
    assert!(!held.is_empty());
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
    assert!(reader.last_firings().unwrap().is_empty());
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
    let firings = fixture
        .daemon
        .reads
        .reader()
        .unwrap()
        .last_firings()
        .unwrap();
    assert_eq!(
        firings.into_iter().collect::<Vec<_>>(),
        [("stalled".to_owned(), 2_000), ("waiting".to_owned(), 9_000)]
    );
}
