use super::*;
use crate::Engine;
use polylogue_testkit::{ClaudeHome, claude_user};
use std::time::{Duration, UNIX_EPOCH};

impl Engine {
    /// Capture one change and let the index follow its archive commit
    /// before catch-up chooses among the pending chains.
    pub(crate) fn capture_line(
        &mut self,
        home: &ClaudeHome,
        session: &str,
        message: &str,
        modified: u64,
    ) {
        let file = format!("{session}.jsonl");
        home.append(&file, &claude_user(message, session, message));
        std::fs::File::open(home.file(&file))
            .unwrap()
            .set_modified(UNIX_EPOCH + Duration::from_secs(modified))
            .unwrap();
        self.capture.walk();
        let mut report = Report::default();
        while !self.capture.quiet() {
            let again = self
                .capture
                .step(&self.pool, &mut report, &mut self.phases)
                .unwrap();
            if !again && !self.capture.in_flight.is_empty() {
                self.answered.recv_timeout(Duration::from_secs(30)).unwrap();
            }
        }
        assert!(report.errors.is_empty(), "{:?}", report.errors);
        assert_ne!(report.bytes_stored, 0);
        self.writer
            .followed(self.writer.archive().committed_position(), None)
            .unwrap();
    }
}

/// An archive larger than a page with nothing pending: capture has its turn
/// before the walk has passed every input.
#[test]
fn a_walk_that_finds_nothing_leaves_capture_its_turn() {
    use polylogue_model::SessionId;
    let home = ClaudeHome::new();
    for n in 0..2 * PAGE_INPUTS_PER_WORKER {
        let session = format!("stored-{n}");
        home.append(
            &format!("{session}.jsonl"),
            &claude_user("stored", &session, "stored"),
        );
    }
    let (mut engine, _lock) = crate::import::tests::engine_with_workers(&home, 1 << 20, 1);
    engine.run_until_idle().unwrap();
    engine.catch_up.walk_again();
    home.append("arrived.jsonl", &claude_user("arrived", "arrived", "new"));
    engine.capture.walk();

    let arrived = SessionId::parse("claude-code:arrived").unwrap();
    let mut report = Report::default();
    engine
        .catch_up
        .step(&engine.pool, false, false, &mut report, &mut engine.phases)
        .unwrap();
    assert!(!engine.catch_up.walked());
    engine.drive(&mut report, None, Engine::quiet).unwrap();
    assert!(report.errors.is_empty(), "{:?}", report.errors);
    let reader = engine.reads.reader().unwrap();
    assert_eq!(reader.messages(&arrived, false).unwrap().len(), 1);
}

/// A step that fails once, as on a locked database, costs the walk no page
/// it has read.
#[cfg(feature = "faults")]
#[test]
fn a_failed_step_leaves_the_walk_where_it_was() {
    use polylogue_store::fault::{self, Action};
    fault::clear();
    let home = ClaudeHome::new();
    for n in 0..3 * PAGE_INPUTS_PER_WORKER {
        let session = format!("stored-{n}");
        home.append(
            &format!("{session}.jsonl"),
            &claude_user("stored", &session, "stored"),
        );
    }
    let (mut engine, _lock) = crate::import::tests::engine_with_workers(&home, 1 << 20, 1);
    engine.run_until_idle().unwrap();
    let mut report = Report::default();
    let mut steps_to_walked = |engine: &mut Engine| {
        let mut steps = 0;
        while !engine.catch_up.walked() {
            engine
                .catch_up
                .step(&engine.pool, false, false, &mut report, &mut engine.phases)
                .unwrap();
            steps += 1;
        }
        steps
    };
    engine.catch_up.walk_again();
    let whole = steps_to_walked(&mut engine);
    assert!(whole > 2, "the walk takes {whole} steps");

    engine.catch_up.walk_again();
    fault::arm("catch_up.walk_page", "", Action::Fail, 2, 1);
    engine
        .drive_catch_up(&mut Report::default(), None, |engine| {
            Ok(engine.catch_up.walked())
        })
        .unwrap_err();
    fault::clear();
    assert_eq!(steps_to_walked(&mut engine), whole - 2);
}

#[cfg(feature = "faults")]
#[test]
fn a_capture_before_the_walk_opens_keeps_its_priority() {
    use crate::import::tests::engine_with_workers;
    use polylogue_model::SessionId;
    use polylogue_store::fault::{self, Action};

    fault::clear();
    let home = ClaudeHome::new();
    let (mut engine, _lock) = engine_with_workers(&home, 1 << 20, 1);
    // Open the stored walk between the two startup captures' commits.
    engine.capture_line(&home, "startup-newer", "newer", 2);
    let mut report = Report::default();
    engine.catch_up.begin_walk().unwrap();
    engine.capture_line(&home, "startup-older", "older", 1);

    fault::arm("parse", "startup-older.jsonl", Action::Hold, 0, 1);
    let release = fault::ReleaseOnDrop;
    engine
        .catch_up
        .step(&engine.pool, false, false, &mut report, &mut engine.phases)
        .unwrap();
    assert!(fault::wait_held_within(Duration::from_secs(30)));
    engine.writer.flush_rows().unwrap();
    let reader = engine.reads.reader().unwrap();
    let newer = SessionId::parse("claude-code:startup-newer").unwrap();
    assert_eq!(reader.messages(&newer, false).unwrap().len(), 1, "{newer}");

    drop(reader);
    drop(release);
    drop(engine);
    fault::clear();
}

#[cfg(feature = "faults")]
#[test]
fn publication_lease_outlives_worker_and_rollback_retries_only_after_release() {
    for fail_suffix in [false, true] {
        rolled_back_prefix(fail_suffix);
    }
}

#[cfg(feature = "faults")]
fn rolled_back_prefix(fail_suffix: bool) {
    use polylogue_store::fault::{self, Action};
    fault::clear();
    let home = ClaudeHome::new();
    let first = claude_user("first", "rollback", "prefix");
    if fail_suffix {
        home.append("rollback.jsonl", &first);
    }
    let (mut engine, _lock) =
        crate::import::tests::engine_with_workers(&home, first.len() as u64, 1);
    engine.capture_line(&home, "rollback", "once", 1);
    let input = engine.capture.locations[&home.file("rollback.jsonl")]
        .input_id
        .clone();
    let mut report = Report::default();
    engine.catch_up.begin_walk().unwrap();
    if fail_suffix {
        fault::arm("parse", "rollback.jsonl", Action::Panic, 1, 1);
    }
    fault::arm("write.batch_commit", "", Action::Fail, 0, 1);
    engine.finish_catch_up(&mut report).unwrap();
    if fail_suffix {
        assert_eq!(fault::recorded("parse").len(), 1);
    }
    fault::clear();
    assert_eq!(
        engine.catch_up.retries.keys().cloned().collect::<Vec<_>>(),
        [(input.clone(), 1, None)]
    );
    assert!(engine.catch_up.wakes_at().is_some());
    assert_eq!(engine.pending(&input).unwrap().unwrap().from, 0);
    assert!(home.texts("rollback").is_empty());
    engine.catch_up.retry_now();
    let mut retry = Report::default();
    engine.finish_catch_up(&mut retry).unwrap();
    assert!(retry.errors.is_empty(), "{retry:?}");
    assert!(engine.catch_up.retries.is_empty());
    assert!(engine.pending(&input).unwrap().is_none());
    if fail_suffix {
        assert_eq!(home.texts("rollback"), ["prefix", "once"]);
    } else {
        assert_eq!(home.texts("rollback"), ["once"]);
    }
}

#[cfg(feature = "faults")]
#[test]
fn publication_holds_input_without_holding_pool_and_coalesces_reconsideration() {
    use polylogue_store::fault::{self, Action};
    let home = ClaudeHome::new();
    let (mut engine, _lock) = crate::import::tests::engine_with_workers(&home, 1 << 20, 1);
    engine.capture_line(&home, "leased", "once", 1);
    let input = engine.capture.locations[&home.file("leased.jsonl")]
        .input_id
        .clone();
    let mut report = Report::default();
    engine.catch_up.begin_walk().unwrap();
    fault::arm("write.batch_commit", "", Action::Hold, 0, 1);
    let guard = fault::ReleaseOnDrop;
    engine
        .drive_catch_up(
            &mut report,
            Some(Instant::now() + Duration::from_secs(10)),
            |e| {
                Ok(e.pool.idle()
                    && e.catch_up
                        .inputs
                        .get(&input)
                        .is_some_and(|work| matches!(work.lease, Lease::Publishing(_))))
            },
        )
        .unwrap();
    assert!(fault::wait_held_within(Duration::from_secs(10)));
    assert!(engine.pool.idle());
    assert!(!engine.catch_up.quiet());
    assert!(engine.pending(&input).unwrap().is_some());
    engine.catch_up.judge([input.clone(), input.clone()]);
    engine
        .catch_up
        .step(&engine.pool, false, false, &mut report, &mut engine.phases)
        .unwrap();
    assert!(engine.pool.idle());
    assert!(engine.catch_up.ready.is_empty());
    assert_eq!(engine.catch_up.inputs[&input].after, Some(false));
    drop(guard);
    engine.finish_catch_up(&mut report).unwrap();
    fault::clear();
    assert!(report.errors.is_empty(), "{report:?}");
    assert_eq!(home.texts("leased"), ["once"]);
}

#[cfg(feature = "faults")]
#[test]
fn publication_delayed_failure_waits_for_the_admitted_prefix() {
    use polylogue_model::chain::ChainState;
    use polylogue_store::fault::{self, Action};

    fault::clear();
    let home = ClaudeHome::new();
    let first = claude_user("first", "delayed", "valid prefix");
    let prefix = first.len() as u64;
    home.append("delayed.jsonl", &first);
    let (mut engine, _lock) = crate::import::tests::engine_with_workers(&home, prefix, 1);
    engine.capture_line(&home, "delayed", "tail", 1);
    let input = engine.capture.locations[&home.file("delayed.jsonl")]
        .input_id
        .clone();
    let stored = std::fs::metadata(home.file("delayed.jsonl")).unwrap().len();
    assert!(engine.writer.flush_rows().unwrap().errors.is_empty());
    fault::arm("write.batch_commit", "", Action::Hold, 0, 1);
    fault::arm("parse", "delayed.jsonl", Action::Panic, 1, 1);
    let guard = fault::ReleaseOnDrop;
    let mut report = Report::default();
    engine
        .drive_catch_up(
            &mut report,
            Some(Instant::now() + Duration::from_secs(10)),
            |e| {
                let Some(work) = e.catch_up.inputs.get(&input) else {
                    return Ok(false);
                };
                Ok(e.pool.idle()
                    && matches!(&work.lease, Lease::Publishing(done) if done.chain.receipt().is_some()))
            },
        )
        .unwrap();
    assert!(fault::wait_held_within(Duration::from_secs(10)));
    let Lease::Publishing(done) = &engine.catch_up.inputs[&input].lease else {
        panic!("the failed parse must retain its input lease");
    };
    let receipt = done.chain.receipt().unwrap().clone();
    assert!(receipt.outcome().is_none());
    assert!(engine.pool.idle());
    assert!(report.errors.is_empty(), "{report:?}");
    let reader = engine.reads.reader().unwrap();
    assert_eq!(reader.chain_state(&input, 1).unwrap(), ChainState::Unparsed);
    let session = polylogue_model::SessionId::parse("claude-code:delayed").unwrap();
    assert!(reader.messages(&session, false).unwrap().is_empty());
    drop(reader);

    drop(guard);
    engine.finish_catch_up(&mut report).unwrap();
    fault::clear();
    assert!(matches!(
        receipt.outcome(),
        Some(PublicationOutcome::Visible)
    ));
    assert_eq!(report.errors.len(), 1, "{report:?}");
    let failed = engine
        .reads
        .reader()
        .unwrap()
        .chain_state(&input, 1)
        .unwrap();
    assert!(
        matches!(&failed, ChainState::Failed { failure, .. } if failure.detail.contains("injected panic")),
        "{failed:?}"
    );
    assert_eq!((failed.parsed_to(), failed.seen_to()), (prefix, stored));
    assert_eq!(failed.counts().records(), 1);
    assert_eq!(home.texts("delayed"), ["valid prefix"]);
    assert!(engine.pending(&input).unwrap().is_none());
}

/// A chain whose rows rolled back only because another unit of its batch
/// was refused is read again at once: no retry delay and no failure.
#[cfg(feature = "faults")]
#[test]
fn a_chain_lost_with_a_refused_unit_is_read_again_at_once() {
    use polylogue_store::fault::{self, Action};
    fault::clear();
    let home = ClaudeHome::new();
    let (mut engine, lock) = crate::import::tests::engine_with_workers(&home, 1 << 20, 1);
    engine.capture_line(&home, "one", "one", 1);
    engine.capture_line(&home, "two", "two", 2);
    let one = engine.capture.locations[&home.file("one.jsonl")]
        .input_id
        .clone();
    // Reopened, the stored chains are read by the walk, whose units nobody
    // waits for: they share a batch, as in a rebuild.
    drop(engine);
    drop(lock);
    let (mut engine, _lock) = crate::import::tests::engine_with_workers(&home, 1 << 20, 1);
    let before = polylogue_store::writer::facts().log;
    let mut report = Report::default();
    engine.catch_up.begin_walk().unwrap();
    // Hold the first unit after it wrote its rows until the second chain's
    // rows wait behind it, so both join one batch; refuse the second.
    fault::arm("write.unit_rows", "", Action::Hold, 0, 1);
    fault::arm("write.unit_rows", "", Action::Refuse, 0, 1);
    fault::arm("write.enqueued", "", Action::Record, 1, 1);
    let release = std::thread::spawn(|| {
        fault::wait_held();
        while fault::recorded("write.enqueued").is_empty() {
            std::thread::sleep(Duration::from_millis(10));
        }
        fault::release();
    });
    engine.finish_catch_up(&mut report).unwrap();
    release.join().unwrap();
    let units = fault::recorded("write.unit_rows");
    fault::clear();
    let after = polylogue_store::writer::facts().log;
    assert_eq!(after.batches_lost - before.batches_lost, 1);
    let innocent = &units[0].0;
    assert!(
        !engine
            .catch_up
            .retries
            .keys()
            .any(|(input, ..)| input == innocent)
    );
    let session = if innocent == &one { "one" } else { "two" };
    assert_eq!(home.texts(session), [session]);
}
