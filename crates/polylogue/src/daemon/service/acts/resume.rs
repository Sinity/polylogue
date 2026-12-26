//! Headless resumes: one run per session at a time, each queued run decided
//! from whether its session runs by then.
use super::mailbox::transfer;
use super::record::{consume, record_outcome, report_outcome, worker};
use super::running::{index_current, running};
use crate::daemon::service::{Daemon, Failure};
use crate::live_acts::ResumeRun;
use crate::protocol::acts::NotSentReason;
use polylogue_model::authored::DeliveryFacts;
use polylogue_model::live::channel::Channel;
use polylogue_model::live::channel::Running;
use polylogue_model::{DeliveryOutcome, SessionId};
use polylogue_reading::operation::Invocation;
use polylogue_store::user_writes::{Mailbox, new_request_id};

/// Resumes an ended session headlessly with the message: started (its
/// `delivered` is committed before the start is reported), queued behind
/// the session's running resume, or not sent for a missing harness resume
/// or directory, or a harness that would not start.
pub(super) fn resume_send(
    d: &Daemon,
    invocation: &Invocation,
    session: &SessionId,
    delivery: &str,
    pack: &str,
) -> Result<(), Failure> {
    let argv = crate::live_acts::headless_resume(session, pack);
    let cwd = d
        .reads
        .reader()
        .and_then(|reader| reader.resume_directory(session));
    let reason = match (argv, cwd) {
        (Ok(None), _) => NotSentReason::Unsupported {
            message: format!("{} has no headless resume", session.origin()),
        },
        (_, Err(error)) => NotSentReason::Failed {
            message: error.to_string(),
        },
        (_, Ok(None)) => NotSentReason::DirectoryUnknown,
        (_, Ok(Some(dir))) if !std::path::Path::new(&dir).is_dir() => {
            NotSentReason::DirectoryMissing { path: dir.into() }
        }
        // An imported file can name any ID; one the harness does not issue
        // is never put in its command line.
        (Err(unsafe_id), Ok(Some(_))) => NotSentReason::Failed {
            message: unsafe_id.to_string(),
        },
        (Ok(Some(argv)), Ok(Some(cwd))) => {
            let run = ResumeRun {
                session: session.clone(),
                delivery: delivery.to_owned(),
                argv,
                cwd: cwd.into(),
            };
            record_outcome(
                d,
                invocation,
                delivery,
                DeliveryFacts::new(
                    DeliveryOutcome::Routed,
                    Some(Channel::Resume),
                    "queued for headless resume",
                ),
            )?;
            match d.acts.resume(run) {
                Ok(None) => return Ok(()),
                Ok(Some(started)) => match started.recv() {
                    Ok(Ok(())) => return Ok(()),
                    Ok(Err(message)) => NotSentReason::Failed { message },
                    Err(error) => {
                        return record_outcome(
                            d,
                            invocation,
                            delivery,
                            DeliveryFacts::new(
                                DeliveryOutcome::Unknown,
                                Some(Channel::Resume),
                                format!(
                                    "the resume worker stopped before confirming launch: {error}"
                                ),
                            ),
                        );
                    }
                },
                Err(message) => NotSentReason::Failed { message },
            }
        }
    };
    record_outcome(
        d,
        invocation,
        delivery,
        DeliveryFacts::not_sent(reason, Some(Channel::Resume)),
    )
}

/// Runs a session's resumed run, then each run queued behind it.
pub(super) fn resume_session(
    daemon: &std::sync::Arc<Daemon>,
    run: ResumeRun,
    started: std::sync::mpsc::Sender<Result<(), String>>,
) {
    let session = run.session.clone();
    let owner = std::sync::Arc::downgrade(daemon);
    let spawned = polylogue_model::spawn_named("polylogue-resume", move || {
        let session = run.session.clone();
        let mut next = Some(run);
        let mut started = Some(started);
        while let Some(run) = next.take() {
            let Some(daemon) = owner.upgrade() else {
                return;
            };
            let Some(child) = daemon
                .acts
                .reports
                .while_open(|| resume_once(&daemon, &run, started.take()))
            else {
                return;
            };
            // Reap the native child even after a restart. It retains no
            // daemon, control socket, writer or ability to launch a successor.
            drop(daemon);
            let failure = child.and_then(resume_failure);
            let Some(daemon) = owner.upgrade() else {
                return;
            };
            if let Some(detail) = failure {
                let invocation = worker(&daemon, "resume");
                if daemon
                    .acts
                    .reports
                    .while_open(|| {
                        report_outcome(
                            &daemon,
                            &invocation,
                            &run.delivery,
                            DeliveryFacts::new(DeliveryOutcome::Failed, None, detail),
                        );
                    })
                    .is_none()
                {
                    return;
                }
            }
            let ended_at = daemon.clock.now_ms();
            // A queued message stays queued until its session's live state
            // has settled after the run that just ended: it is resumed if
            // the session stopped, or handed to the session's next hook if
            // it runs again (resumed by hand).
            while let Some(queued) = daemon.acts.queued_resume(&session) {
                let Some(next_step) = settled(&daemon, &session, ended_at) else {
                    // The daemon stops: the message stays pending, and the
                    // next start raises its session's flag.
                    return;
                };
                daemon.acts.resume_finished(&session);
                if next_step == QueuedRun::Resume {
                    next = Some(queued);
                    break;
                }
                let Some(handed) = daemon.acts.reports.while_open(|| {
                    let invocation = worker(&daemon, "resume");
                    transfer(&daemon, &invocation, &session, queued.delivery)
                }) else {
                    return;
                };
                if let Err(error) = handed {
                    daemon
                        .acts
                        .mailbox_failed("transfer resume to hook", &error.message);
                }
            }
        }
    });
    if let Err(error) = spawned {
        let invocation = worker(daemon, "resume");
        while let Some(queued) = daemon.acts.resume_finished(&session) {
            report_outcome(
                daemon,
                &invocation,
                &queued.delivery,
                DeliveryFacts::not_sent(
                    NotSentReason::Failed {
                        message: error.to_string(),
                    },
                    Some(Channel::Resume),
                ),
            );
        }
    }
}

/// What a resumed run queued behind a finished one does next.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum QueuedRun {
    /// Its session stopped running: resume it.
    Resume,
    /// Its session runs again, resumed by hand: its next hook takes the
    /// message.
    Hook,
    /// Its live state has not settled yet.
    Wait,
}

/// How often a waiting queued run looks again with nothing committed: a
/// view by transcript growth ends when its window passes, with no commit.
pub(super) const SETTLE_LOOK: std::time::Duration = std::time::Duration::from_secs(2);

/// Decides a queued run of `session` from whether it runs ([`running`]),
/// with its live state `state` read after the run before it ended at
/// `ended_at` (Unix ms). A session that stopped is resumed. One its
/// harness's own live record names runs, resumed by hand: its hook takes
/// the message when its process has run Polylogue's hook, and otherwise the
/// message waits until the process ends, so it is never resumed on top of
/// it. Live state that is absent or not settled says nothing either way. A
/// session running by its live state with no activity after `ended_at`
/// runs only by the finished run's own recent growth or events, whose end
/// the index has not taken in yet. Recorded live facts are not required: a
/// harness without hooks has only its transcript's growth, and its view
/// turns `ended` once the growth window passes, so requiring facts would
/// keep its message waiting for good.
pub(super) fn queued_run(
    d: &Daemon,
    reader: &polylogue_store::Reader<'_>,
    session: &SessionId,
    state: Option<&polylogue_store::LiveSession>,
    ended_at: i64,
) -> QueuedRun {
    let found = running(d, session, state, index_current(reader));
    match found.running {
        Running::Stopped => QueuedRun::Resume,
        Running::Hook => QueuedRun::Hook,
        Running::LiveRecord if found.hook => QueuedRun::Hook,
        Running::Unsettled | Running::Absent => QueuedRun::Wait,
        Running::LiveRecord
            if found
                .inbox
                .is_some_and(|inbox| crate::hook::ran_in(&d.acts.spool, &inbox.process)) =>
        {
            QueuedRun::Hook
        }
        Running::LiveRecord => QueuedRun::Wait,
        Running::Hosted | Running::Archive => {
            let active_since = state.is_some_and(|state| {
                state
                    .facts
                    .last_at
                    .into_iter()
                    .chain(state.last_active_at)
                    .any(|at| at > ended_at)
            });
            if active_since {
                QueuedRun::Hook
            } else {
                QueuedRun::Wait
            }
        }
    }
}

/// Waits until a queued run of `session` is decided ([`queued_run`]),
/// looking again at each change the daemon reports and every
/// [`SETTLE_LOOK`]; `None` once the daemon stops, which starts no run and
/// hands nothing to a hook. The wait has no other
/// bound: expiring would have to pick resume or hook without the evidence.
pub(super) fn settled(daemon: &Daemon, session: &SessionId, ended_at: i64) -> Option<QueuedRun> {
    let stop = daemon.archive.stop();
    loop {
        if stop.is_cancelled() {
            return None;
        }
        let seen = daemon.status.changes();
        // An unreadable index or live state establishes no launch authority.
        if let Ok(reader) = daemon.reads.reader() {
            let state = reader.live_state(&session.to_string(), daemon.clock.now_ms());
            if let Ok(state) = state {
                match queued_run(daemon, &reader, session, state.as_ref(), ended_at) {
                    QueuedRun::Wait => {}
                    decided => return Some(decided),
                }
            }
        }
        daemon
            .status
            .wait_past(seen, std::time::Instant::now() + SETTLE_LOOK, Some(stop));
    }
}

/// Spend the exact queued delivery before spawning, even if the worker
/// dies before it can report what the operating system did.
pub(super) fn resume_once(
    d: &Daemon,
    run: &ResumeRun,
    started: Option<std::sync::mpsc::Sender<Result<(), String>>>,
) -> Option<std::process::Child> {
    let invocation = worker(d, "resume");
    let record = |facts| report_outcome(d, &invocation, &run.delivery, facts);
    let resume = Some(Channel::Resume);
    if let Err(error) = consume(
        d,
        &invocation,
        &new_request_id(),
        &run.session,
        Mailbox::BeginResume {
            id: run.delivery.clone(),
        },
    ) {
        d.acts.delivery_write_failed(&run.delivery, &error.message);
        return None;
    }
    let child = std::process::Command::new(&run.argv[0])
        .args(&run.argv[1..])
        .current_dir(&run.cwd)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::piped())
        .spawn();
    let child = match child {
        Ok(child) => child,
        Err(error) => {
            let problem = format!("{} in {}: {error}", run.argv[0], run.cwd.display());
            // A listening caller records the refusal. If it left during
            // launch, the worker must record the failed delivery itself.
            if let Some(started) = started
                && started.send(Err(problem.clone())).is_ok()
            {
                return None;
            }
            record(DeliveryFacts::not_sent(
                NotSentReason::Failed { message: problem },
                resume,
            ));
            return None;
        }
    };
    // Committed before the sender hears `started`, so a repeat of its
    // request reads it back.
    record(DeliveryFacts::new(
        DeliveryOutcome::Delivered,
        resume,
        format!("resumed headlessly ({} pid {})", run.argv[0], child.id()),
    ));
    if let Some(started) = started {
        // Losing this acknowledgement cannot undo the recorded launch.
        started.send(Ok(())).ok();
    }
    Some(child)
}

pub(super) fn resume_failure(mut child: std::process::Child) -> Option<String> {
    let stderr = crate::hosting::stderr_tail(child.stderr.take().expect("piped stderr"));
    match child.wait() {
        Ok(status) if status.success() => None,
        Ok(status) => Some(crate::hosting::exit_reason(status, stderr)),
        Err(error) => Some(error.to_string()),
    }
}
