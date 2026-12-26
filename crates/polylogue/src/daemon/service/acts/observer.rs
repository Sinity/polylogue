//! Watches recipients' transcripts for the messages handed to them.
use super::record::{report_outcome, worker};
use super::running::{index_current, running};
use crate::daemon::service::Daemon;
use crate::hook::handed_over::{Progress, TranscriptOffset, Transcripts, Watch};
use polylogue_model::authored::DeliveryFacts;
use polylogue_model::live::channel::Channel;
use polylogue_model::live::channel::Running;
use polylogue_model::{DeliveryOutcome, SessionId};
use std::collections::BTreeMap;
use std::sync::mpsc;

pub(super) fn transcript_offset(
    d: &Daemon,
    session: &SessionId,
    path: &std::path::Path,
) -> Option<TranscriptOffset> {
    TranscriptOffset::before(session, path)
        .map_err(|error| {
            d.acts
                .mailbox_failed("pin the recipient's transcript", error)
        })
        .ok()
}

pub(crate) const CLOSE_HANDED_OVER_MS: i64 = 60 * 60 * 1000;

pub(crate) enum Scope {
    Refresh,
    Hook(SessionId),
    Inbox(Vec<(SessionId, String)>),
}

pub(crate) enum Observation {
    Register {
        session: SessionId,
        ids: Vec<String>,
        channel: Channel,
        anchor: TranscriptOffset,
    },
    Check {
        now: i64,
        scope: Scope,
        done: mpsc::SyncSender<Vec<(SessionId, String)>>,
    },
}

pub(super) fn register(
    d: &Daemon,
    session: &SessionId,
    channel: Channel,
    anchor: TranscriptOffset,
    ids: Vec<String>,
) {
    // Only a hint. Restart loads the actual obligations from authored rows.
    let dir = crate::mailbox::observing(d.acts.mail());
    if let Err(error) = crate::mailbox::raise(&dir, session) {
        d.acts.mailbox_failed("raise observation hint", error);
    }
    d.acts
        .reports
        .send(crate::live_acts::Report::Observe(Observation::Register {
            session: session.clone(),
            ids,
            channel,
            anchor,
        }));
}

pub(super) fn observe(
    d: &Daemon,
    now: i64,
    scope: Scope,
) -> Option<mpsc::Receiver<Vec<(SessionId, String)>>> {
    let (done, wait) = mpsc::sync_channel(1);
    d.acts
        .reports
        .send(crate::live_acts::Report::Observe(Observation::Check {
            now,
            scope,
            done,
        }))
        .then_some(wait)
}

/// The existing acts worker owns all cursors. No client reads a tail or
/// removes a watch. Restart and lost replies replay only committed transcript offsets.
#[derive(Default)]
pub(super) struct Observer {
    watches: BTreeMap<SessionId, BTreeMap<String, Watch>>,
    transcripts: Transcripts,
}

impl Observer {
    pub(super) fn start(d: &Daemon) -> Self {
        let mut observer = Self::default();
        match d.writer().archive().transcript_watches() {
            Ok(watches) => {
                for polylogue_store::user_writes::TranscriptWatch {
                    session,
                    delivery: id,
                    channel,
                    anchor: detail,
                } in watches
                {
                    let (Ok(session), Ok(anchor), Some(channel)) = (
                        SessionId::parse(&session),
                        serde_json::from_str::<TranscriptOffset>(&detail),
                        Channel::from_name(&channel),
                    ) else {
                        d.acts
                            .mailbox_failed("read transcript offset", "invalid stored identity");
                        continue;
                    };
                    observer.add(d, session, vec![id], channel, anchor);
                }
            }
            Err(error) => d.acts.mailbox_failed("read transcript offsets", error),
        }
        observer
    }

    pub(super) fn add(
        &mut self,
        d: &Daemon,
        session: SessionId,
        ids: Vec<String>,
        channel: Channel,
        anchor: TranscriptOffset,
    ) {
        let dir = crate::mailbox::observing(d.acts.mail());
        if let Err(error) = crate::mailbox::raise(&dir, &session) {
            d.acts.mailbox_failed("raise observation hint", error);
        }
        let open = self.watches.entry(session).or_default();
        for id in ids {
            open.insert(
                id,
                Watch {
                    channel,
                    anchor: anchor.clone(),
                    stopped_since: None,
                },
            );
        }
    }

    pub(super) fn check(&mut self, d: &Daemon, now: i64, scope: Scope) -> Vec<(SessionId, String)> {
        let invocation = worker(d, "transcript");
        let record = |id: &str, facts| report_outcome(d, &invocation, id, facts);
        self.watches.retain(|session, open| {
            match &scope {
                Scope::Hook(id) if id != session => return true,
                Scope::Inbox(ids) if !ids.iter().any(|(id, _)| id == session) => return true,
                _ => {}
            }
            let progress = self.transcripts.observe(
                session,
                open,
                |id, channel, anchor| {
                    anchor.encode().is_ok_and(|data| {
                        record(
                            id,
                            DeliveryFacts::new(DeliveryOutcome::Tracking, Some(channel), data),
                        )
                    })
                },
                |id, offset| {
                    record(
                        id,
                        DeliveryFacts::new(
                            DeliveryOutcome::InConversation,
                            None,
                            format!("in the recipient's transcript at byte {offset}"),
                        ),
                    )
                },
            );
            let state = if matches!(scope, Scope::Refresh)
                && progress.values().any(|v| *v != Progress::Seen)
            {
                d.reads.reader().ok().and_then(|reader| {
                    let live = reader.live_state(&session.to_string(), now).ok()?;
                    Some(running(d, session, live.as_ref(), index_current(&reader)).running)
                })
            } else {
                None
            };
            open.retain(|id, watch| {
                if progress[id] == Progress::Seen {
                    return false;
                }
                let Some(state) = &state else { return true };
                if !matches!(state, Running::Stopped | Running::Absent) {
                    watch.stopped_since = None;
                    return true;
                }
                let since = watch.stopped_since.get_or_insert(now);
                if (matches!(state, Running::Stopped) && progress[id] == Progress::Complete)
                    || (progress[id] != Progress::Pending
                        && now.saturating_sub(*since) >= CLOSE_HANDED_OVER_MS)
                {
                    return !record(
                        id,
                        DeliveryFacts::new(
                            DeliveryOutcome::Closed,
                            None,
                            "session stopped without evidence of transcript inclusion",
                        ),
                    );
                }
                true
            });
            if open.is_empty()
                && let Err(error) =
                    crate::mailbox::lower(&crate::mailbox::observing(d.acts.mail()), session)
            {
                d.acts.mailbox_failed("lower observation hint", error);
            }
            !open.is_empty()
        });
        self.transcripts
            .retain(self.watches.values().flat_map(|w| w.values()));
        match scope {
            Scope::Inbox(mut ids) => {
                ids.retain(|(session, id)| {
                    self.watches
                        .get(session)
                        .is_some_and(|open| open.contains_key(id))
                });
                ids
            }
            _ => vec![],
        }
    }
}
