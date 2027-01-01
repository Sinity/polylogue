//! One turn of the index writer: the messages it takes together, and what
//! answers each caller among them.
//!
//! Parsed rows go into the open batch. Any other message is a request, kept
//! in [`Waiting`] by what releases its answer:
//!
//! - **The batch's commit, or its loss:** values a summary fold computed and
//!   entries a search thread wrote. With no batch open they commit by
//!   themselves and are answered at once.
//! - **A transaction of its own**, after the batch has committed: a
//!   recompute step, work queued again, a file walk, the live clock.
//! - **The rows and the archive's commits up to the request:** a flush.
//! - **The search queue's end at the request:** a wait for search
//!   ([`super::search::SearchWait`]).
//! - **A summary pass begun after the request:** a wait for summaries, and a
//!   flush that asks for them.
//!
//! The writer starts the last two and does not wait for them, so a held
//! search thread delays no answer about summaries or rows, nor the other way
//! round. A caller that has gone is found when its answer is sent, after the
//! work is done, and keeps no other caller waiting. A request that never
//! gets its turn is dropped with the queue, which its caller reads as
//! [`StoreError::WriterGone`].

use super::schedule::{Choice, Own};
use super::*;
use std::collections::VecDeque;
use std::time::Instant;

/// What waits while the index log is copied.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Hold {
    Nothing,
    /// The work nobody waits for.
    Unwaited,
    /// Every write.
    Everything,
}

/// Messages held while the index log is copied, in the order they came.
pub(super) type HeldBack = VecDeque<IndexWriterMessage>;

/// What the writer's queue gave.
pub(super) enum Next {
    Message(IndexWriterMessage),
    /// Nothing to take; the writer used the time for work of its own.
    Nothing,
    Closed,
}

pub(super) struct FlushRequest {
    pub reply: SyncSender<Result<WriteReport>>,
    pub search: Option<SearchReply>,
    pub archive_report: Option<Arc<Mutex<WriteReport>>>,
}

type SummaryWrite = (
    Box<crate::summary::Write>,
    bool,
    SyncSender<Result<crate::summary::Applied>>,
);
type Settle = (
    Box<(String, crate::text_rows::WrittenEntries)>,
    SyncSender<Result<u64>>,
);

/// The requests of one turn, each kind released by its own condition (see
/// the module's documentation).
#[derive(Default)]
pub(super) struct Waiting {
    summary_writes: Vec<SummaryWrite>,
    settles: Vec<Settle>,
    agains: Vec<(Again, SyncSender<Result<u64>>)>,
    recomputes: Vec<(usize, SyncSender<Result<Option<RecomputeProgress>>>)>,
    /// Catch-up found nothing left to read: the first fill ends.
    filled: bool,
    pending_counts: Vec<SyncSender<Result<u64>>>,
    searches: Vec<SearchReply>,
    summaries: Vec<(SyncSender<Result<u64>>, Option<SearchReply>)>,
    walks: Vec<(
        Box<polylogue_model::capture::FileWalk>,
        SyncSender<Result<()>>,
    )>,
    live_clocks: Vec<(Vec<String>, SyncSender<Result<()>>)>,
    flushes: Vec<FlushRequest>,
}

impl Waiting {
    /// Whether a caller waits for search text to be settled.
    fn for_search(&self) -> bool {
        !self.searches.is_empty()
            || self.summaries.iter().any(|(_, search)| search.is_some())
            || self.flushes.iter().any(|flush| flush.search.is_some())
    }

    /// Whether an answer needs the open batch committed first: it is about
    /// committed rows, or its work is a transaction of its own.
    pub(super) fn needs_commit(&self) -> bool {
        self.filled
            || !(self.agains.is_empty()
                && self.recomputes.is_empty()
                && self.searches.is_empty()
                && self.summaries.is_empty()
                && self.walks.is_empty()
                && self.live_clocks.is_empty()
                && self.flushes.is_empty())
    }
}

/// The messages one turn takes.
pub(super) struct Turn {
    /// What the copy of the index log holds back.
    hold: Hold,
    /// A caller already waited for search when the turn began.
    search_waited: bool,
    /// Rows for the open batch, how many they are and their input's bytes.
    pub group: Vec<Rows>,
    pub rows: usize,
    pub bytes: u64,
    /// Nothing more was waiting when the turn's messages were taken.
    pub drained: bool,
    pub stopping: bool,
    /// Archive commits are to be taken in.
    pub follow: bool,
    pub parses_ended: bool,
    pub copied: Option<log_copy::Copied>,
    pub waiting: Waiting,
}

impl Turn {
    pub(super) fn new(hold: Hold, search_waited: bool, follow: bool) -> Self {
        Self {
            hold,
            search_waited,
            group: Vec::new(),
            rows: 0,
            bytes: 0,
            drained: false,
            stopping: false,
            follow,
            parses_ended: false,
            copied: None,
            waiting: Waiting::default(),
        }
    }

    /// Whether `message` waits for the end of the log's copy. Rows written
    /// meanwhile would keep the log from starting over, and a request that
    /// follows held rows must not pass them.
    fn waits_for_copy(&self, message: &IndexWriterMessage, held_back: &HeldBack) -> bool {
        match self.hold {
            Hold::Nothing => return false,
            Hold::Unwaited => {}
            Hold::Everything => {
                return !matches!(
                    message,
                    IndexWriterMessage::LogCopied(_) | IndexWriterMessage::Stop
                );
            }
        }
        match message {
            IndexWriterMessage::ParsesDrained
            | IndexWriterMessage::Flush { .. }
            | IndexWriterMessage::Summarize(..)
            | IndexWriterMessage::FinishSearch(..) => held_back.iter().any(|held| {
                matches!(
                    held,
                    IndexWriterMessage::Batch(_) | IndexWriterMessage::ReplaceChain(..)
                )
            }),
            IndexWriterMessage::Batch(parsed) => parsed.waits != Waits::Reader,
            IndexWriterMessage::ReplaceChain(..) => true,
            IndexWriterMessage::SummaryWrite(write, waited_for, _) => {
                !waited_for && !write.is_waited_for()
            }
            IndexWriterMessage::SearchSettle(..) => !self.search_waited,
            _ => false,
        }
    }

    /// Takes `first` and, when it brings rows, the rows ready after it, up
    /// to `most_rows`. A completed background fold can also share the
    /// transaction of rows already waiting immediately behind it. The
    /// writer checks its token after writing those rows in either order.
    pub(super) fn fill(
        &mut self,
        first: IndexWriterMessage,
        most_rows: usize,
        rx: &Receiver<IndexWriterMessage>,
        held_back: &mut HeldBack,
    ) {
        if !self.take(first, held_back) {
            // Keep the order of every barrier, including a request for the
            // first step's commit. Never wait for another message here.
            if self.hold != Hold::Nothing
                || self.follow
                || !matches!(
                    self.waiting.summary_writes.as_slice(),
                    [(write,false,_)] if write.finishes() && !write.is_waited_for()
                )
            {
                return;
            }
        }
        while self.rows < most_rows && self.bytes < BYTES_PER_TRANSACTION {
            let next = (self.hold == Hold::Nothing)
                .then(|| held_back.pop_front())
                .flatten()
                .or_else(|| rx.try_recv().ok());
            let Some(next) = next else {
                self.drained = true;
                break;
            };
            if self.group.is_empty() && !matches!(next, IndexWriterMessage::Batch(_)) {
                held_back.push_front(next);
                break;
            }
            if !self.take(next, held_back) {
                break;
            }
        }
    }

    /// Takes one message; whether it brought rows.
    fn take(&mut self, message: IndexWriterMessage, held_back: &mut HeldBack) -> bool {
        if self.waits_for_copy(&message, held_back) {
            held_back.push_back(message);
            return false;
        }
        let waiting = &mut self.waiting;
        match message {
            IndexWriterMessage::Batch(parsed) => {
                for b in &parsed.batches {
                    self.rows += weight(b);
                    self.bytes += input_bytes(b);
                }
                self.group.push(Rows::Parsed(parsed));
                return true;
            }
            IndexWriterMessage::ReplaceChain(replaced) => {
                self.rows += replaced.replacement.weight();
                self.bytes += replaced.length;
                self.group.push(Rows::Replaced(replaced));
                return true;
            }
            IndexWriterMessage::Stop => self.stopping = true,
            IndexWriterMessage::Follow => self.follow = true,
            IndexWriterMessage::ParsesDrained => self.parses_ended = true,
            IndexWriterMessage::LogCopied(done) => self.copied = Some(done),
            IndexWriterMessage::Filled => waiting.filled = true,
            IndexWriterMessage::Coverage(walk, reply) => waiting.walks.push((walk, reply)),
            IndexWriterMessage::LiveClock(sessions, reply) => {
                waiting.live_clocks.push((sessions, reply));
            }
            IndexWriterMessage::Flush {
                reply,
                search,
                archive_report,
            } => waiting.flushes.push(FlushRequest {
                reply,
                search,
                archive_report,
            }),
            IndexWriterMessage::Summarize(reply, search) => {
                waiting.summaries.push((reply, search));
            }
            IndexWriterMessage::FinishSearch(reply) => waiting.searches.push(reply),
            IndexWriterMessage::SummariesPending(reply) => waiting.pending_counts.push(reply),
            IndexWriterMessage::Recompute(budget, reply) => {
                waiting.recomputes.push((budget, reply));
            }
            IndexWriterMessage::Again(again, reply) => waiting.agains.push((again, reply)),
            IndexWriterMessage::SummaryWrite(write, waited_for, reply) => {
                waiting.summary_writes.push((write, waited_for, reply));
            }
            IndexWriterMessage::SearchSettle(entries, reply) => {
                waiting.settles.push((entries, reply));
            }
        }
        false
    }

    /// Whether a caller waits for search, from before this turn or in it.
    fn search_waited(&self) -> bool {
        self.search_waited || self.waiting.for_search()
    }

    /// The settles of this turn, after those held back during a log copy
    /// when a caller now waits for search: each thread's settles keep their
    /// order.
    pub(super) fn take_settles(&mut self, held_back: &mut HeldBack) -> Vec<Settle> {
        let taken = std::mem::take(&mut self.waiting.settles);
        if self.hold == Hold::Everything || !self.search_waited() {
            return taken;
        }
        let mut settles = Vec::new();
        for message in std::mem::take(held_back) {
            match message {
                IndexWriterMessage::SearchSettle(entries, reply) => settles.push((entries, reply)),
                other => held_back.push_back(other),
            }
        }
        settles.extend(taken);
        settles
    }
}

impl IndexWriterThread {
    /// What the writer holds, for [`schedule::choose`].
    fn schedule(&mut self, held_back: &HeldBack, idle_since: Option<Instant>) -> schedule::State {
        self.behind_since = self
            .archive_behind
            .then(|| self.behind_since.unwrap_or_else(Instant::now));
        schedule::State {
            copy_until: self
                .copying
                .filter(|_| self.holds_back() != Hold::Nothing)
                .map(|since| since + log_copy::COPY_LIMIT),
            all_held_until: self.all_held.until,
            held_back: !held_back.is_empty(),
            batch_until: self.batch.as_ref().map(OpenBatch::commits_at),
            behind_since: self.behind_since,
            idle_since,
        }
    }

    /// The next message to act on, waiting for it only as long as the
    /// writer's own work allows.
    pub(super) fn next_message(
        &mut self,
        rx: &Receiver<IndexWriterMessage>,
        hold: Hold,
        held_back: &mut HeldBack,
        idle_since: &mut Option<Instant>,
    ) -> Next {
        use std::sync::mpsc::RecvTimeoutError;
        if hold == Hold::Nothing && held_back.is_empty() {
            self.all_held.end();
        }
        let now = Instant::now();
        let own = match schedule::choose(&self.schedule(held_back, *idle_since), now) {
            Choice::HeldBack => {
                return held_back.pop_front().map_or(Next::Nothing, Next::Message);
            }
            Choice::Queue(None) => return rx.recv().map_or(Next::Closed, Next::Message),
            Choice::Queue(Some((until, own))) => {
                match rx.recv_timeout(until.saturating_duration_since(now)) {
                    Ok(message) => return Next::Message(message),
                    Err(RecvTimeoutError::Disconnected) => return Next::Closed,
                    Err(RecvTimeoutError::Timeout) => own,
                }
            }
            Choice::Now(own) => own,
        };
        match own {
            Own::EndCopy => self.copying = None,
            // Taken with the hold that lets it pass, so in the next round.
            Own::Release if hold == Hold::Everything => {}
            Own::Release => {
                let turn = Turn::new(hold, self.search.has_waits(), false);
                let passes = held_back
                    .iter()
                    .position(|held| !turn.waits_for_copy(held, held_back));
                match passes.and_then(|at| held_back.remove(at)) {
                    Some(message) => return Next::Message(message),
                    None => self.all_held.end(),
                }
            }
            Own::CommitBatch => self.commit_batch(),
            Own::Follow => {
                self.behind_since = None;
                self.follow_and_report();
            }
            Own::Idle => {
                // The write-ahead logs are truncated once
                // (docs/operations.md, idle and steady-state work).
                while self.merge_row_keys() {}
                *idle_since = None;
                self.restart_logs();
                crate::archive::shrink_memory(&self.index);
            }
        }
        if idle_since.is_some() {
            *idle_since = Some(Instant::now());
        }
        Next::Nothing
    }

    /// Applies the values of summary folds. A fold reads the unordered
    /// step's marks on another connection: its acknowledgement, like a
    /// reader's, needs the outer commit.
    pub(super) fn apply_summaries(&mut self, turn: &mut Turn) {
        for (mut write, waited_for, reply) in turn.waiting.summary_writes.drain(..) {
            let needs_commit = waited_for || write.precedes_folds() || write.is_waited_for();
            let _doing: crate::activity::ActivityGuard =
                crate::activity::doing("writing session summaries");
            let result = crate::summary::apply(&self.index, &write, &crate::summary::VERSIONS);
            match &result {
                Ok(applied) => {
                    if !write.precedes_folds() {
                        for (row, applied) in write.session_rows().zip(&applied.accepted) {
                            if *applied {
                                self.foreground_summaries.remove(&row);
                            }
                        }
                    }
                    if applied.accepted.iter().any(|&applied| applied) {
                        self.after_commit(AfterCommit {
                            content: true,
                            ..AfterCommit::default()
                        });
                    }
                }
                Err(error) => self.after_failed_unit("session summaries", error, &[]),
            }
            // Moved on since it was read, and a pass asked for meanwhile
            // may have left it out because this write held it.
            let outdated = result
                .as_ref()
                .is_ok_and(|applied| applied.accepted.contains(&false));
            let claims = std::mem::take(&mut write.claims);
            // Counted once the outer transaction holding them commits.
            let finished = match &result {
                Ok(applied) if write.finishes() => {
                    applied.accepted.iter().filter(|ok| **ok).count() as u64
                }
                _ => 0,
            };
            let cache_update = result
                .as_ref()
                .ok()
                .and_then(|applied| applied.end_states(*write));
            let end_states = Arc::clone(&self.summaries.end_states);
            let publish_cache = move |lost: Option<&StoreError>| {
                if lost.is_none() {
                    facts::summaries_finished(finished);
                    if let Some(update) = cache_update {
                        update(&mut end_states.locked());
                    }
                }
                drop(claims);
            };
            if result.is_ok()
                && let Some(batch) = &mut self.batch
            {
                if needs_commit {
                    batch.waited_for = true;
                    batch.owed.push(Box::new(move |lost| {
                        publish_cache(lost);
                        let result = match lost {
                            Some(error) => Err(error.for_group_member()),
                            None => result,
                        };
                        // The summary is committed or rolled back even if its worker exited.
                        reply.send(result).ok();
                    }));
                    continue;
                }
                batch.owed.push(Box::new(publish_cache));
            } else {
                publish_cache(None);
                if outdated && !self.filling() {
                    self.ask_for_summaries();
                }
            }
            // A stopped summary worker no longer needs its answer.
            reply.send(result).ok();
        }
    }

    /// Settles the queue rows that written search entries answer.
    pub(super) fn settle_search(&mut self, turn: &mut Turn, held_back: &mut HeldBack) {
        let search_waited = turn.search_waited();
        for (entries, reply) in turn.take_settles(held_back) {
            let _doing: crate::activity::ActivityGuard =
                crate::activity::doing("settling search entries");
            let (set, written) = *entries;
            let result = crate::search::files::named(&self.index).and_then(|current| {
                if current.as_ref() == Some(&set) {
                    crate::text_rows::settle_entries(&self.index, &written)
                } else {
                    Ok(0)
                }
            });
            // Settled search text is a commit its readers see: status
            // stops saying search text is pending.
            match &result {
                Ok(applied) if *applied > 0 => {
                    self.after_commit(AfterCommit {
                        content: true,
                        ..AfterCommit::default()
                    });
                }
                Ok(_) => {}
                Err(error) => self.after_failed_unit("search entries", error, &[]),
            }
            if search_waited
                && result.is_ok()
                && let Some(batch) = &mut self.batch
            {
                batch.waited_for = true;
            }
            search::answer_settle(result, reply, self.batch.as_mut().map(|b| &mut b.owed));
        }
    }

    /// Commits the open batch unless it may go on: it stays open only while
    /// it holds rows nobody waits for, more may come, it is neither old nor
    /// full, and no request of this turn needs its commit. Then takes in the
    /// archive's commits when they are asked for.
    pub(super) fn end_batch(&mut self, turn: &mut Turn) {
        if self.unread_fill && self.batch.is_some() {
            // Nobody waits to see the archive's commits.
            self.archive_behind |= std::mem::take(&mut turn.follow);
        }
        let ended = self.batch.as_ref().is_some_and(|batch| {
            turn.stopping
                || batch.waited_for
                || turn.parses_ended
                || turn.follow
                || turn.waiting.needs_commit()
                || !batch.unwaited
                || (batch.continues && turn.drained)
                || batch.idle()
                || batch.full(self.log_per_row)
        });
        if ended {
            self.commit_batch();
            turn.follow |= self.unread_fill && self.archive_behind;
        }
        if turn.follow {
            self.follow_and_report();
        }
    }

    /// Answers what the turn's callers asked for, or hands the request to
    /// the thread whose progress answers it. The batch has committed if any
    /// of them needs that ([`Waiting::needs_commit`]).
    pub(super) fn answer(
        &mut self,
        waiting: Waiting,
        rx: &Receiver<IndexWriterMessage>,
        held_back: &mut HeldBack,
    ) {
        for (again, reply) in waiting.agains {
            // Requeue the work even if the requester disconnected.
            reply.send(self.again(&again)).ok();
        }
        for (budget, reply) in waiting.recomputes {
            let _doing: crate::activity::ActivityGuard =
                crate::activity::doing("recomputing an index group");
            let result = self.recompute_step(budget);
            if let Err(error) = &result {
                self.after_failed_unit("recompute", error, &[]);
            }
            // The unit has already settled independently of the waiter.
            reply.send(result).ok();
        }
        if waiting.filled {
            self.end_fill(rx, held_back);
        }
        for reply in waiting.pending_counts {
            // The pending count is only for the requesting reader.
            reply
                .send(
                    self.index
                        .scalar::<i64>("SELECT count(*) FROM summary_pending", [])
                        .map(|n| n.max(0) as u64),
                )
                .ok();
        }
        for reply in waiting.searches {
            self.finish_search(reply);
        }
        for (reply, search) in waiting.summaries {
            if let Some(search) = search {
                self.finish_search(search);
            }
            self.request_summary(summary_thread::SummaryWaiter::Summarize(reply));
        }
        for (walk, reply) in waiting.walks {
            // Record the walk even when its caller has disconnected.
            reply.send(self.write_file_walk(*walk)).ok();
        }
        for (sessions, reply) in waiting.live_clocks {
            // Clock updates survive cancellation of the requesting reader.
            reply.send(self.write_live_clock(&sessions)).ok();
        }
        if !waiting.flushes.is_empty()
            && let Err(error) = self.follow_archive_fully()
        {
            self.following_failed(&error);
        }
        for flush in waiting.flushes {
            let mut report = std::mem::take(&mut self.report);
            if let Some(archive_report) = flush.archive_report {
                merge_report(&mut report, std::mem::take(&mut *archive_report.locked()));
            }
            if let Some(search) = flush.search {
                self.finish_search(search);
                self.request_summary(summary_thread::SummaryWaiter::Flush(
                    flush.reply,
                    Box::new(report),
                ));
                continue;
            }
            // Only the caller of this flush can receive its report.
            flush.reply.send(Ok(report)).ok();
        }
    }
}
