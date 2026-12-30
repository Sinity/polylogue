use super::*;
use crate::Engine;
use polylogue_testkit::{ClaudeHome, claude_user};
use std::collections::BTreeMap;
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

/// With nothing pending, a start plans no input: the first step ends it.
#[test]
fn a_start_with_nothing_pending_ends_at_its_first_step() {
    let home = ClaudeHome::new();
    for n in 0..3 * READ_AHEAD_PER_WORKER {
        let session = format!("stored-{n}");
        home.append(
            &format!("{session}.jsonl"),
            &claude_user("stored", &session, "stored"),
        );
    }
    let (mut engine, _lock) = crate::import::tests::engine_with_workers(&home, 1 << 20, 1);
    engine.run_until_idle().unwrap();
    engine.catch_up.walk_again();
    let mut report = Report::default();
    engine
        .catch_up
        .step(&engine.pool, false, &mut report, &mut engine.phases)
        .unwrap();
    assert!(engine.catch_up.walked() && engine.catch_up.quiet());
}

/// A list longer than the workers read ahead: a file captured meanwhile is
/// parsed before the rest of the list.
#[test]
fn a_long_list_leaves_capture_its_turn() {
    use polylogue_model::SessionId;
    let home = ClaudeHome::new();
    for n in 0..3 * READ_AHEAD_PER_WORKER {
        let session = format!("stored-{n}");
        home.append(
            &format!("{session}.jsonl"),
            &claude_user("stored", &session, "stored"),
        );
    }
    let (mut engine, _lock) = crate::import::tests::engine_with_workers(&home, 1 << 20, 1);
    engine.run_until_idle().unwrap();
    engine
        .writer
        .again(polylogue_store::writer::Again::Origin("claude-code".into()))
        .unwrap();
    engine.catch_up.walk_again();
    let mut report = Report::default();
    engine
        .catch_up
        .step(&engine.pool, false, &mut report, &mut engine.phases)
        .unwrap();
    engine.capture_line(&home, "arrived", "arrived", 9);
    let arrived = SessionId::parse("claude-code:arrived").unwrap();
    engine
        .drive_catch_up(&mut report, None, |engine| {
            let reader = engine.reads.reader()?;
            Ok(!reader.messages(&arrived, false)?.is_empty())
        })
        .unwrap();
    assert!(!engine.catch_up.walked());
    engine.finish_catch_up(&mut report).unwrap();
    assert!(report.errors.is_empty(), "{:?}", report.errors);
}

/// A step that fails once, as on a locked database, leaves the list wanted.
#[cfg(feature = "faults")]
#[test]
fn a_failed_listing_is_made_again() {
    use polylogue_store::fault::{self, Action};
    fault::clear();
    let home = ClaudeHome::new();
    let (mut engine, _lock) = crate::import::tests::engine_with_workers(&home, 1 << 20, 1);
    engine.capture_line(&home, "stored", "stored", 1);
    engine.catch_up.walk_again();
    fault::arm("catch_up.list", "", Action::Fail, 0, 1);
    let mut report = Report::default();
    engine.finish_catch_up(&mut report).unwrap_err();
    fault::clear();
    assert!(!engine.catch_up.walked());
    engine.finish_catch_up(&mut report).unwrap();
    assert_eq!(home.texts("stored"), ["stored"]);
}

/// After an upgrade that fills the table of stored chains again, that
/// recompute comes first: a list made before it would leave inputs out.
#[test]
fn the_list_waits_for_the_stored_chains_to_be_refilled() {
    use polylogue_store::writer::Again;
    let home = ClaudeHome::new();
    home.append("one.jsonl", &claude_user("one", "one", "one"));
    let (mut engine, _lock) = crate::import::tests::engine_with_workers(&home, 1 << 20, 1);
    engine.run_until_idle().unwrap();
    engine.capture_line(&home, "two", "two", 2);
    engine
        .writer
        .again(Again::Group("capture_facts".into()))
        .unwrap();
    engine.recomputing = true;
    engine.catch_up.walk_again();
    let mut report = Report::default();
    engine.catch_up.begin_walk().unwrap();
    assert!(!engine.catch_up.walked() && engine.catch_up.waits_for_tables());
    engine.finish_catch_up(&mut report).unwrap();
    assert!(report.errors.is_empty(), "{:?}", report.errors);
    assert_eq!(home.texts("two"), ["two"]);
    let reader = engine.reads.reader().unwrap();
    assert!(
        !reader
            .file_counts(&crate::parser_contracts())
            .unwrap()
            .counting
    );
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
        .step(&engine.pool, false, &mut report, &mut engine.phases)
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
fn publication_outlives_worker_and_rollback_retries_only_after_release() {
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
        [(
            input.clone(),
            home.count("SELECT number AS n FROM inputs.chain"),
            None
        )]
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
                        .is_some_and(|work| matches!(work.state, InputState::Publishing(_))))
            },
        )
        .unwrap();
    assert!(fault::wait_held_within(Duration::from_secs(10)));
    assert!(engine.pool.idle());
    assert!(!engine.catch_up.quiet());
    assert!(engine.pending(&input).unwrap().is_some());
    // What is parsed and not yet committed waits.
    let waiting = engine.catch_up.waits_longest();
    assert!(waiting.is_some());
    engine.catch_up.judge([input.clone(), input.clone()]);
    assert_eq!(engine.catch_up.waits_longest(), waiting);
    engine
        .catch_up
        .step(&engine.pool, false, &mut report, &mut engine.phases)
        .unwrap();
    assert!(engine.pool.idle());
    assert!(engine.catch_up.ready.is_empty());
    assert_eq!(engine.catch_up.inputs[&input].after, Some(COMMITTED));
    drop(guard);
    engine.finish_catch_up(&mut report).unwrap();
    fault::clear();
    assert!(report.errors.is_empty(), "{report:?}");
    assert_eq!(home.texts("leased"), ["once"]);
    assert_eq!(engine.catch_up.waits_longest(), None);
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
    let chain = home.count("SELECT number AS n FROM inputs.chain");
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
                    && matches!(&work.state, InputState::Publishing(done) if done.chain.receipt().is_some()))
            },
        )
        .unwrap();
    assert!(fault::wait_held_within(Duration::from_secs(10)));
    let InputState::Publishing(done) = &engine.catch_up.inputs[&input].state else {
        panic!("the input must stay busy after a failed parse");
    };
    let receipt = done.chain.receipt().unwrap().clone();
    assert!(receipt.outcome().is_none());
    assert!(engine.pool.idle());
    assert!(report.errors.is_empty(), "{report:?}");
    let reader = engine.reads.reader().unwrap();
    assert_eq!(
        reader.chain_state(&input, chain).unwrap(),
        ChainState::Unparsed
    );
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
        .chain_state(&input, chain)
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

/// The names of the ready inputs' files, the next first.
fn ready(catch: &CatchUp) -> Vec<String> {
    let reader = catch.reads.reader().unwrap();
    catch
        .ready
        .iter()
        .map(|place| {
            let input = &place.input.0;
            let pending = reader
                .pending_chains_for(&[input.as_str()], parser_versions())
                .unwrap();
            let path = pending[0].path.as_ref().unwrap();
            path.file_stem().unwrap().to_str().unwrap().to_owned()
        })
        .collect()
}

/// The list is taken newest first, and of every five inputs one from its
/// end. A session a reader waits for goes before all of it; when the reader
/// has left, its input stays due.
#[test]
fn a_wanted_session_goes_first_and_the_end_of_the_list_has_its_share() {
    let home = ClaudeHome::new();
    let (mut engine, _lock) = crate::import::tests::engine_with_workers(&home, 1 << 20, 2);
    for n in 0..10_u64 {
        engine.capture_line(&home, &format!("s{n}"), &format!("m{n}"), 100 - n);
    }
    let catch = &mut engine.catch_up;
    catch.walk_again();
    catch.begin_walk().unwrap();
    catch.read_listed(2, &mut engine.phases);
    catch.read_set_aside().unwrap();
    assert_eq!(
        ready(catch),
        ["s0", "s1", "s2", "s3", "s9", "s4", "s5", "s6"]
    );
    assert!(
        matches!(&catch.walk, Walk::Listed { reached: Some(at), .. }
            if at.unix_ms() == 94_000),
        "the input taken early counted as reached"
    );

    let wants = crate::want::Wants::default();
    let session = polylogue_model::SessionId::parse("claude-code:s8").unwrap();
    let files = {
        let reader = catch.reads.reader().unwrap();
        crate::want::missing(&reader, [&session]).unwrap()
    };
    let files: Vec<String> = files.into_keys().collect();
    assert_eq!(files.len(), 1);
    let mut sent = Vec::new();
    let want = wants.ask(files.clone(), |message| sent.push(message));
    let again = wants.ask(files, |_| panic!("one request for both"));
    assert!(Arc::ptr_eq(&want, &again));
    let [
        crate::LoopMsg::Wanted {
            want: asked,
            inputs,
        },
    ] = &sent[..]
    else {
        panic!("one message");
    };
    catch.want(asked.clone(), inputs.clone());
    catch.read_set_aside().unwrap();
    catch.answer_wants();
    assert_eq!(ready(catch)[..2], ["s8", "s0"]);
    let now = Instant::now();
    assert!(!want.wait(now, RETRY_AFTER, || Ok::<_, ()>(())).unwrap());

    drop((want, again));
    catch.answer_wants();
    catch.read_set_aside().unwrap();
    assert!(catch.wants.is_empty());
    assert!(matches!(
        catch.ready.first().unwrap().rank,
        Rank::Parse(Found::Committed(_))
    ));
    engine.run_until_idle().unwrap();
    assert_eq!(home.texts("s8"), ["m8"]);
}

/// A reader can reach the far end of an unplanned list even when the
/// serving index has used up its share. Only the requested file moves.
#[test]
fn an_old_reference_keeps_its_wait_and_opens_before_the_fill_resumes() {
    open_old_session(true);
    open_old_session(false);
}

fn open_old_session(request_first: bool) {
    let home = ClaudeHome::new();
    let (mut engine, _lock) = crate::import::tests::engine_with_workers(&home, 1 << 20, 1);
    engine.capture_line(&home, "old", "harbour", 1);
    engine.capture_line(&home, "newer", "lantern", 100_000);
    let catch = &mut engine.catch_up;
    catch.walk_again();
    catch.share_list(Some(0));
    if !request_first {
        catch.begin_walk().unwrap();
        let Walk::Listed { since, .. } = &mut catch.walk else {
            panic!("no pending files")
        };
        // Place discovery before the request without sleeping.
        *since -= Duration::from_secs(30);
    }
    let session = polylogue_model::SessionId::parse("claude-code:old").unwrap();
    let pending = |catch: &CatchUp| {
        let reader = catch.reads.reader().unwrap();
        crate::want::pending_ranges(&reader, std::iter::once(&session)).unwrap()
    };
    let ranges = pending(catch);
    let [range] = &ranges[..] else {
        panic!("expected the old input")
    };
    assert_eq!(range.parse_from, 0);
    assert_eq!(
        range.stored,
        std::fs::metadata(home.file("old.jsonl")).unwrap().len()
    );
    let wants = crate::want::Wants::default();
    let want = wants.ask(vec![range.input.clone()], |msg| {
        let crate::LoopMsg::Wanted { want, inputs } = msg else {
            unreachable!()
        };
        catch.want(want, inputs);
    });
    let first = catch.waits_longest().unwrap().0;
    catch.begin_walk().unwrap();
    let Walk::Listed { since: listed, .. } = &catch.walk else {
        panic!("no backlog")
    };
    let listed = *listed;
    assert_eq!(catch.waits_longest(), Some((first, "reader")));
    let mut report = Report::default();
    let before = first.elapsed().as_millis();
    engine
        .drive_catch_up(
            &mut report,
            Some(Instant::now() + Duration::from_secs(30)),
            |engine| Ok(engine.catch_up.wants.is_empty()),
        )
        .unwrap();
    let after = first.elapsed().as_millis();
    assert!(
        want.wait(Instant::now(), RETRY_AFTER, || Ok::<_, ()>(()))
            .unwrap()
    );
    assert!(report.errors.is_empty(), "{:?}", report.errors);
    assert_eq!(report.max_parse_wait_reason.as_deref(), Some("reader"));
    assert!((before..=after).contains(&u128::from(report.max_parse_wait_ms.unwrap())));
    assert!(pending(&engine.catch_up).is_empty());
    assert_eq!(home.texts("old"), ["harbour"]);
    assert_eq!(home.count("SELECT count(*) AS n FROM session"), 1);
    assert_eq!(engine.catch_up.waits_longest(), Some((listed, "backlog")));
    assert!(matches!(&engine.catch_up.walk, Walk::Listed { left, .. } if left.len() == 1));
    engine.catch_up.share_list(None);
    assert!(engine.run_until_idle().unwrap().errors.is_empty());
    assert_eq!(home.texts("newer"), ["lantern"]);
    assert_eq!(engine.catch_up.waits_longest(), None);
}

#[test]
fn a_commit_takes_its_place_out_of_a_held_list_in_either_order() {
    for commit_first in [false, true] {
        let home = ClaudeHome::new();
        let (mut engine, _lock) = crate::import::tests::engine_with_workers(&home, 1 << 20, 1);
        engine.capture_line(&home, "changed", "once", 1);
        let input = engine.capture.locations[&home.file("changed.jsonl")]
            .input_id
            .clone();
        let catch = &mut engine.catch_up;
        catch.walk_again();
        catch.share_list(Some(0));
        if !commit_first {
            catch.begin_walk().unwrap();
        }
        let first = catch.waits_longest();
        catch.judge([input.clone()]);
        let since = first.unwrap_or_else(|| catch.waits_longest().unwrap()).0;
        catch.begin_walk().unwrap();
        catch.judge([input]);
        assert_eq!(catch.waits_longest(), Some((since, "new")));
        assert!(matches!(&catch.walk, Walk::Listed { left, .. } if left.is_empty()));
        engine.run_until_idle().unwrap();
        assert_eq!(home.texts("changed"), ["once"]);
        assert_eq!(engine.catch_up.waits_longest(), None);
    }
}

/// A wait counts from the list or the first request, whatever becomes of the
/// input's place, and is over once its rows are read.
#[test]
fn a_wait_counts_from_its_beginning_until_the_rows_are_read() {
    let home = ClaudeHome::new();
    let (mut engine, _lock) = crate::import::tests::engine_with_workers(&home, 1 << 20, 1);
    engine.capture_line(&home, "waits", "once", 1);
    let input = engine.capture.locations[&home.file("waits.jsonl")]
        .input_id
        .clone();
    let catch = &mut engine.catch_up;
    assert_eq!(catch.parse_wait(0), None);
    catch.walk_again();
    catch.begin_walk().unwrap();
    let (since, reason) = catch.waits_longest().unwrap();
    assert_eq!(reason, "backlog");
    catch.read_listed(1, &mut engine.phases);
    catch.read_set_aside().unwrap();
    assert_eq!(catch.waits_longest(), Some((since, "backlog")));

    catch.judge([input.clone()]);
    catch.read_set_aside().unwrap();
    assert_eq!(catch.waits_longest(), Some((since, "new")));
    catch.read_later(input, Found::Wanted(1));
    catch.read_set_aside().unwrap();
    catch.dispatch(&engine.pool).unwrap();
    assert!(!catch.quiet());
    assert!(catch.ready.is_empty());
    assert_eq!(catch.waits_longest(), Some((since, "reader")));
    assert_eq!(
        catch.parse_wait(1_000_000_000_000).unwrap().reason,
        "reader"
    );

    let before = since.elapsed().as_millis();
    let report = engine.run_until_idle().unwrap();
    let after = since.elapsed().as_millis();
    assert!((before..=after).contains(&u128::from(report.max_parse_wait_ms.unwrap())));
    assert_eq!(report.max_parse_wait_reason.as_deref(), Some("reader"));
    assert_eq!(home.texts("waits"), ["once"]);
    assert_eq!(engine.catch_up.parse_wait(1_000_000_000_000), None);
}

#[test]
fn the_longest_completed_wait_keeps_its_reason_across_idle_reports() {
    let mut total = Report::default();
    for (ms, reason) in [(0, "reader"), (8, "backlog"), (3, "new"), (8, "reader")] {
        total.add(Report {
            max_parse_wait_ms: Some(ms),
            max_parse_wait_reason: Some(reason.into()),
            ..Report::default()
        });
    }
    assert_eq!(total.max_parse_wait_ms, Some(8));
    assert_eq!(total.max_parse_wait_reason.as_deref(), Some("backlog"));
}

/// Of the list, an index that another one replaces parses only its share
/// of bytes; what is committed or waited for is parsed all the same.
#[test]
fn an_index_to_be_replaced_parses_its_share_of_the_list() {
    let home = ClaudeHome::new();
    let (mut engine, _lock) = crate::import::tests::engine_with_workers(&home, 1 << 20, 1);
    for n in 0..6_u64 {
        engine.capture_line(&home, &format!("s{n}"), "text", 100 - n);
    }
    let one = std::fs::metadata(home.file("s0.jsonl")).unwrap().len();
    engine.catch_up.walk_again();
    engine.catch_up.share_list(Some(one * 5 / 2));
    let shown = |home: &ClaudeHome| home.count("SELECT count(*) AS n FROM session");
    let until = Instant::now() + Duration::from_secs(30);
    engine
        .drive_catch_up(&mut Report::default(), Some(until), |engine| {
            Ok(engine.catch_up.listed_left == Some(0) && shown(&home) == 2)
        })
        .unwrap();
    assert_eq!(shown(&home), 2);
    engine.catch_up.share_list(None);
    engine
        .drive_catch_up(&mut Report::default(), Some(until), |engine| {
            Ok(engine.quiet() && shown(&home) == 6)
        })
        .unwrap();
    assert_eq!(shown(&home), 6);
}

#[test]
fn a_full_page_of_live_parses_leaves_room_to_plan_the_walk() {
    let home = ClaudeHome::new();
    let (mut engine, _lock) = crate::import::tests::engine_with_workers(&home, 1 << 20, 1);
    engine.capture_line(&home, "listed", "first", 1);
    let catch = &mut engine.catch_up;
    catch.walk_again();
    catch.begin_walk().unwrap();
    for n in 0..READ_AHEAD_PER_WORKER {
        catch.ready.insert(Place {
            rank: Rank::Parse(Found::Committed(Reverse(None))),
            input: Reverse(format!("live-{n}")),
        });
    }
    catch.read_listed(1, &mut engine.phases);
    assert!(matches!(&catch.walk, Walk::Listed { left, .. } if left.is_empty()));
    assert_eq!(catch.inputs.len(), 1);
}

#[cfg(feature = "faults")]
#[test]
fn an_append_during_decoding_reads_each_record_once() {
    use polylogue_store::fault::{self, Action};
    fault::clear();
    let home = ClaudeHome::new();
    let (mut engine, _lock) = crate::import::tests::engine_with_workers(&home, 1 << 20, 2);
    engine.capture_line(&home, "growing", "first", 1);
    let mut report = Report::default();
    fault::arm("parse", "growing.jsonl", Action::Hold, 0, 1);
    let guard = fault::ReleaseOnDrop;
    engine
        .catch_up
        .step(&engine.pool, false, &mut report, &mut engine.phases)
        .unwrap();
    assert!(fault::wait_held_within(Duration::from_secs(10)));
    engine.capture_line(&home, "growing", "second", 2);
    drop(guard);
    engine.finish_catch_up(&mut report).unwrap();
    fault::clear();
    assert!(report.errors.is_empty(), "{report:?}");
    assert_eq!(home.texts("growing"), ["first", "second"]);
    assert_eq!(
        report.bytes_read,
        std::fs::metadata(home.file("growing.jsonl")).unwrap().len()
    );
}

#[test]
fn a_known_transcript_brings_forward_an_append_under_an_unrelated_filename() {
    let home = ClaudeHome::new();
    let (mut engine, _lock) = crate::import::tests::engine_with_workers(&home, 1 << 20, 2);
    home.append("opaque.jsonl", &claude_user("first", "actual", "before"));
    engine.run_until_idle().unwrap();
    home.append("opaque.jsonl", &claude_user("second", "actual", "after"));
    engine.capture_line(&home, "unrelated", "another", 100);
    let id = polylogue_model::SessionId::parse("claude-code:actual").unwrap();
    let pending = |engine: &Engine| {
        let reader = engine.catch_up.reads.reader().unwrap();
        crate::want::missing(&reader, [&id]).unwrap()
    };
    assert_eq!(
        pending(&engine),
        BTreeMap::from([(
            engine.capture.locations[&home.file("opaque.jsonl")]
                .input_id
                .clone(),
            true
        )])
    );
    engine.run_until_idle().unwrap();
    assert!(pending(&engine).is_empty());
}
