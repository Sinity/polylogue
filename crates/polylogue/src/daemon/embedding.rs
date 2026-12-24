//! The background fill: with model calls on, prose without a vector gets
//! one, newest first, between requests and within what spending admits.
//!
//! The order is: texts that arrived since the last look, highest text ID
//! first; then the first chunk of every earlier text, newest message first;
//! then the further chunks of long texts, newest message first. A walk that
//! reached its end is recorded beside the vectors, with the last text it
//! covers: a daemon start continues with the texts after it. One that did
//! not is walked again, sending nothing for texts that have vectors.

use super::idle_wait::{IdleWait, Woken};
use super::service::Daemon;
use crate::embeddings::fill::{Chunks, Found, PAGE_MESSAGES, Pending, Sender, Sent, pending};
use crate::embeddings::{EmbedError, Provider};
use crate::protocol::status::EmbeddingFill;
use polylogue_store::read::limit::ReadLimit;
use polylogue_store::vectors::{Filled, ProseCursor, ProseText, Vectors};
use std::time::{Duration, Instant};

/// Texts read per page of arrivals.
const PAGE_TEXTS: u64 = 2_000;
/// Texts looked at since the last record of it before the next: a start
/// looks at up to this many again, and the record is not written for every
/// message.
const RECORD_EVERY: i64 = 1_000;
/// How long one turn keeps walking pages that need nothing.
const TURN: Duration = Duration::from_millis(150);
/// The longest a turn waits for ordinary work to pause and reads its page.
const READ_LIMIT: Duration = Duration::from_secs(300);
/// The longest wait for a commit once every text has its vectors.
const IDLE_WAIT: Duration = Duration::from_secs(60);
/// The longest wait for a setting while calls are off or the limits admit
/// nothing; the month can change meanwhile.
const PAUSED_WAIT: Duration = Duration::from_secs(600);
/// The first wait after a failed request; it doubles up to `PAUSED_WAIT`.
const FIRST_RETRY: Duration = Duration::from_secs(15);
/// The same failure this many turns in a row stops the fill: trying again
/// has stopped telling anything new.
const FAILURES_BEFORE_STOP: u32 = 6;
/// Pages of the vector file's cache.
const CACHE_KIB: i64 = 1_024;

/// How one turn ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Turn {
    /// Embeddings or model calls are off, or the settings do not read.
    Off(String),
    /// More remains.
    Worked,
    /// Every prose text has its vectors or a recorded refusal.
    Current,
    /// The limits admit no further request.
    Paused(String),
    /// A read or a request failed; it is tried again.
    Failed(String),
    /// Trying again would repeat a cost, mark texts for a fault that is not
    /// theirs, or fail the same way once more. Nothing is sent until the
    /// daemon restarts or model calls are switched off and on again.
    Stopped(String),
}

/// The texts that arrived after the walk began: IDs above `after`, down
/// from `below`.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Arrivals {
    through: i64,
    below: i64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Backlog {
    First(ProseCursor),
    Rest(ProseCursor),
    Done,
}

/// Where the fill stands in one index, under one space.
struct Walk {
    index_instance: String,
    space: String,
    /// Every text up to this ID is in the backlog or has been looked at.
    last_text: i64,
    arrivals: Option<Arrivals>,
    backlog: Backlog,
    /// The last text the recorded walk covers, 0 without one.
    recorded: i64,
}

/// The fill's state between turns.
#[derive(Default)]
pub(crate) struct Stage {
    walk: Option<Walk>,
    sent: Sent,
    /// Why the fill stopped itself.
    stopped: Option<String>,
    /// The last failure and how many turns in a row ended with it.
    failures: Option<(String, u32)>,
}

/// The next page to look at, and how to move past it.
enum Page {
    Arrived {
        texts: Vec<ProseText>,
        next: Option<Arrivals>,
        through: i64,
    },
    Walked {
        texts: Vec<ProseText>,
        chunks: Chunks,
        next: Backlog,
    },
    Nothing,
}

impl Stage {
    fn page(
        &mut self,
        reader: &polylogue_store::Reader<'_>,
        space: String,
    ) -> polylogue_store::Result<Page> {
        let index_instance = reader.read_position()?.index_instance;
        let last = reader.last_text()?;
        // Another index numbers its texts anew, and other models have other
        // vectors: the walk starts over.
        if self.walk.as_ref().is_none_or(|walk| {
            walk.index_instance != index_instance || walk.space != space || last < walk.last_text
        }) {
            let filled = reader.vectors()?.filled()?.filter(|filled| {
                filled.index_instance == index_instance
                    && filled.space == space
                    && filled.text <= last
            });
            self.walk = Some(Walk {
                index_instance,
                space,
                last_text: filled.as_ref().map_or(last, |filled| filled.text),
                arrivals: None,
                recorded: filled.as_ref().map_or(0, |filled| filled.text),
                backlog: match filled {
                    Some(_) => Backlog::Done,
                    None => Backlog::First(ProseCursor::default()),
                },
            });
        }
        let walk = self.walk.as_mut().expect("a walk");
        if walk.arrivals.is_none() && last > walk.last_text {
            walk.arrivals = Some(Arrivals {
                through: last,
                below: last + 1,
            });
        }
        if let Some(arrivals) = &walk.arrivals {
            let texts = reader.prose_between(walk.last_text, arrivals.below - 1, PAGE_TEXTS)?;
            let next = texts
                .last()
                .filter(|_| texts.len() as u64 == PAGE_TEXTS)
                .map(|lowest| Arrivals {
                    through: arrivals.through,
                    below: lowest.id,
                });
            return Ok(Page::Arrived {
                texts,
                next,
                through: arrivals.through,
            });
        }
        let (cursor, chunks) = match &walk.backlog {
            Backlog::First(cursor) => (cursor, Chunks::First),
            Backlog::Rest(cursor) => (cursor, Chunks::Rest),
            Backlog::Done => return Ok(Page::Nothing),
        };
        let (texts, after) = reader.prose_after(cursor, PAGE_MESSAGES, None)?;
        let next = match (after, chunks) {
            (Some(after), Chunks::First) => Backlog::First(after),
            (Some(after), _) => Backlog::Rest(after),
            (None, Chunks::First) => Backlog::Rest(ProseCursor::default()),
            (None, _) => Backlog::Done,
        };
        Ok(Page::Walked {
            texts,
            chunks,
            next,
        })
    }

    /// Moves past a page whose chunks all have vectors or refusals now.
    fn advance(&mut self, page: &Page) {
        let Some(walk) = self.walk.as_mut() else {
            return;
        };
        match page {
            Page::Arrived { next, through, .. } => {
                if next.is_none() {
                    walk.last_text = *through;
                }
                walk.arrivals = next.clone();
            }
            Page::Walked { next, .. } => walk.backlog = next.clone(),
            Page::Nothing => {}
        }
    }

    /// One turn: pages are walked until one needs vectors or the turn's
    /// time is up, and that page's vectors are bought. `wait` is how the
    /// sender pauses between requests.
    pub(crate) fn turn(
        &mut self,
        daemon: &Daemon,
        provider: &Provider,
        wait: &dyn Fn(Duration) -> bool,
    ) -> Turn {
        let started = Instant::now();
        loop {
            // One fill at a time: an `embed --yes` in progress has the turn.
            let found = ReadLimit::new(READ_LIMIT, daemon.archive.stop().clone()).scope(|| {
                let turn = daemon.warm.spending().fill_turn()?;
                Ok((turn, self.find(daemon, provider)?))
            });
            let (_fill, (page, pending)) = match found {
                Ok(found) => found,
                // Ordinary work kept the turn waiting: the next one continues.
                Err(EmbedError::Store(
                    polylogue_store::StoreError::ReadDeadlineExceeded
                    | polylogue_store::StoreError::ReadCancelled,
                )) => return Turn::Worked,
                Err(error) => return Turn::Failed(error.to_string()),
            };
            if matches!(page, Page::Nothing) {
                return match self.record(daemon) {
                    Ok(()) => Turn::Current,
                    Err(error) => Turn::Failed(error.to_string()),
                };
            }
            if !pending.is_empty() {
                let mut store = match Vectors::writer(&daemon.archive, CACHE_KIB) {
                    Ok(store) => store,
                    Err(error) => return Turn::Failed(error.to_string()),
                };
                let mut sender = Sender::new(
                    provider,
                    daemon.warm.spending(),
                    &daemon.clock,
                    &mut store,
                    wait,
                );
                // A stop ends a request in flight; nothing else cuts it short.
                let result = ReadLimit::without_deadline(daemon.archive.stop().clone())
                    .scope(|| sender.send(pending));
                self.sent.vectors += sender.sent.vectors;
                self.sent.failed += sender.sent.failed;
                self.sent.tokens += sender.sent.tokens;
                self.sent.requests += sender.sent.requests;
                match result {
                    Ok(()) => {}
                    Err(EmbedError::Paused(reason)) => return Turn::Paused(reason),
                    Err(EmbedError::Halted(reason)) => return Turn::Stopped(reason),
                    Err(error) => return Turn::Failed(error.to_string()),
                }
            }
            self.advance(&page);
            if started.elapsed() >= TURN || daemon.archive.stop().is_cancelled() {
                return Turn::Worked;
            }
        }
    }

    /// Records how far a finished walk reaches, once enough has come since.
    fn record(&mut self, daemon: &Daemon) -> polylogue_store::Result<()> {
        let Some(walk) = self.walk.as_mut() else {
            return Ok(());
        };
        if walk.recorded > 0 && walk.last_text - walk.recorded < RECORD_EVERY {
            return Ok(());
        }
        Vectors::writer(&daemon.archive, CACHE_KIB)?.record_filled(&Filled {
            index_instance: walk.index_instance.clone(),
            space: walk.space.clone(),
            text: walk.last_text,
        })?;
        walk.recorded = walk.last_text;
        Ok(())
    }

    /// The next page and its chunks without a vector, read at idle
    /// priority; the reader is released before anything is sent.
    fn find(
        &mut self,
        daemon: &Daemon,
        provider: &Provider,
    ) -> Result<(Page, Vec<Pending>), EmbedError> {
        let _turn = daemon.requests.background()?;
        let reader = daemon.reads.reader()?;
        let page = self.page(&reader, provider.looked_up_under())?;
        let (texts, chunks) = match &page {
            Page::Arrived { texts, .. } => (texts, Chunks::All),
            Page::Walked { texts, chunks, .. } => (texts, *chunks),
            Page::Nothing => return Ok((page, Vec::new())),
        };
        let store = reader.vectors()?;
        let pending = pending(
            &reader,
            &store,
            provider,
            texts,
            chunks,
            &mut Found::default(),
        )?;
        drop(store);
        Ok((page, pending))
    }

    fn status(
        &self,
        daemon: &Daemon,
        provider: Option<&Provider>,
        turn: &Turn,
    ) -> Option<EmbeddingFill> {
        let provider = provider?;
        let spending = provider.is_paid().then(|| {
            Vectors::snapshot(&daemon.archive, CACHE_KIB).and_then(|store| {
                daemon
                    .warm
                    .spending()
                    .account(&store, provider, &daemon.clock)
            })
        });
        let (state, reason) = match turn {
            Turn::Off(reason) => ("off", Some(reason.clone())),
            Turn::Worked => ("embedding", None),
            Turn::Current => ("current", None),
            Turn::Paused(reason) => ("paused", Some(reason.clone())),
            Turn::Failed(reason) => ("failed", Some(reason.clone())),
            Turn::Stopped(reason) => (
                "stopped",
                Some(format!(
                    "{reason}; nothing more is sent until the daemon restarts or model calls are switched off and on again"
                )),
            ),
        };
        let unread = spending
            .as_ref()
            .and_then(|spending| spending.as_ref().err())
            .map(|error| format!("the spending record cannot be read: {error}"));
        Some(EmbeddingFill {
            provider: provider.name().into(),
            model: provider.model.clone(),
            state: state.into(),
            reason: reason.or(unread),
            spending: spending.and_then(Result::ok),
            vectors_stored: self.sent.vectors,
            texts_refused: self.sent.failed,
            tokens_sent: self.sent.tokens,
            requests: self.sent.requests,
        })
    }

    /// What a turn's end means for the next: a stop is kept, and the same
    /// failure too many turns in a row becomes one.
    fn settled(&mut self, turn: Turn) -> Turn {
        let turn = match turn {
            Turn::Failed(reason) => {
                let run = match &self.failures {
                    Some((last, run)) if *last == reason => run + 1,
                    _ => 1,
                };
                self.failures = Some((reason.clone(), run));
                if run >= FAILURES_BEFORE_STOP {
                    Turn::Stopped(format!("{reason} ({run} turns in a row)"))
                } else {
                    Turn::Failed(reason)
                }
            }
            turn => {
                self.failures = None;
                turn
            }
        };
        if let Turn::Stopped(reason) = &turn {
            self.stopped = Some(reason.clone());
        }
        turn
    }

    /// The provider the settings name now, one turn with it when model
    /// calls are on, and what `status` shows afterwards.
    pub(crate) fn step(&mut self, daemon: &Daemon, wait: &dyn Fn(Duration) -> bool) -> Turn {
        let provider = daemon
            .reads
            .reader()
            .and_then(|reader| reader.settings_snapshot(daemon.config.requests.machine()))
            .map_err(|error| error.to_string())
            .and_then(|settings| {
                Provider::from_settings(&settings, &daemon.config.embedding_credentials)
            });
        let on = matches!(&provider, Ok(Some(provider)) if provider.calls);
        if !on {
            // Switching calls off is how a stopped fill is released.
            self.stopped = None;
            self.failures = None;
        }
        let turn = match &provider {
            Err(problem) => Turn::Off(problem.clone()),
            Ok(None) => Turn::Off("embeddings are off".into()),
            Ok(Some(provider)) if !provider.calls => Turn::Off("model calls are off".into()),
            Ok(Some(_)) if self.stopped.is_some() => {
                Turn::Stopped(self.stopped.clone().unwrap_or_default())
            }
            Ok(Some(provider)) => {
                let stored = self.sent.vectors;
                let turn = self.turn(daemon, provider, wait);
                // The vectors in memory and their file follow each turn, so
                // no query has more than a turn's rows to read.
                if self.sent.vectors > stored
                    && let Ok(reader) = daemon.reads.reader()
                {
                    // A cache miss can be loaded at query time. The new vectors are already stored.
                    daemon.warm.vectors(&reader, provider).ok();
                }
                self.settled(turn)
            }
        };
        let status = self.status(
            daemon,
            provider.as_ref().ok().and_then(Option::as_ref),
            &turn,
        );
        // A waiting `status` looks again.
        if daemon.warm.set_embedding(status) {
            daemon.status.changed();
        }
        turn
    }
}

/// Runs turns until the daemon stops.
pub(crate) fn run(daemon: &Daemon) {
    let stop = daemon.archive.stop();
    // New text arrives with content commits; a setting is an authored one.
    let rest = IdleWait::new(
        daemon,
        polylogue_store::completion::CommittedParts {
            query_records: false,
            ..polylogue_store::completion::CommittedParts::EVERY
        },
    );
    // Waits for a stop (true), a setting, new content when `content`, or
    // `longest`.
    let rest_for = |longest: Duration, content: bool| -> bool {
        let until = Instant::now() + longest;
        loop {
            match rest.wait(until.saturating_duration_since(Instant::now())) {
                Woken::Stopped => return true,
                Woken::TimedOut => return false,
                Woken::Committed(parts) if parts.authored || (content && parts.content) => {
                    return false;
                }
                Woken::Committed(_) => {}
            }
        }
    };
    let wait = |wait: Duration| rest.stopped_within(wait) || stop.is_cancelled();
    let mut stage = Stage::default();
    let mut retry = FIRST_RETRY;
    while !stop.is_cancelled() {
        let turn = stage.step(daemon, &wait);
        if !matches!(turn, Turn::Failed(_)) {
            retry = FIRST_RETRY;
        }
        let ended = match turn {
            Turn::Worked => false,
            Turn::Current => rest_for(IDLE_WAIT, true),
            // Only a setting or the next month lets more through.
            Turn::Off(_) | Turn::Paused(_) | Turn::Stopped(_) => rest_for(PAUSED_WAIT, false),
            Turn::Failed(reason) => {
                polylogue_store::log!(
                    warning,
                    "embedding: {reason}; trying again in {} s",
                    retry.as_secs()
                );
                let ended = rest_for(retry, false);
                retry = (retry * 2).min(PAUSED_WAIT);
                ended
            }
        };
        if ended {
            break;
        }
    }
}

#[cfg(test)]
mod tests;
