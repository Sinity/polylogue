//! Runs independent folds in spare parse slots; the coordinator owns their writes.

use super::*;
use crate::archive::Archive;
use crate::cancellation::Cancellation;
use crate::writer::SummaryJob;
use std::cell::RefCell;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender, channel};

pub(crate) struct FoldWorkers {
    pub(crate) slots: usize,
    pub(crate) submit: Arc<dyn Fn(SummaryJob) -> bool + Send + Sync>,
    pub(crate) archive: Archive,
    pub(crate) path: PathBuf,
    pub(crate) cache_mib: i64,
    pub(crate) stop: Cancellation,
}

thread_local! {
    // A borrowed worker keeps its read connection, with its cache, between
    // folds of one index. The workers of one pool serve every index of the
    // archive (the serving one and one being built), so the connection is
    // kept with the index file it reads and its cache's size.
    static READ: RefCell<Option<(PathBuf, i64, Connection)>> = const { RefCell::new(None) };
}

type FoldResult = Result<Option<(SessionWrite, u64)>>;

/// What a lent worker did for one session.
enum Done {
    Charged(Result<Option<Prepared>>),
    Folded(Box<FoldResult>),
    /// The parse pool was replaced with the job still in it, or the job
    /// panicked.
    Lost,
}

/// Sends a job's outcome once, even when the job is dropped unrun. The
/// ticket tells the answer of a refused job from its successor's.
struct Answer {
    ticket: u64,
    pk: i64,
    done: Sender<(u64, i64, Done)>,
    sent: bool,
}

impl Answer {
    fn send(mut self, outcome: Done) {
        self.sent = true;
        // The coordinator owns publication and may already have abandoned this pass.
        self.done.send((self.ticket, self.pk, outcome)).ok();
    }
}

impl Drop for Answer {
    fn drop(&mut self) {
        if !self.sent {
            self.done.send((self.ticket, self.pk, Done::Lost)).ok();
        }
    }
}

impl FoldWorkers {
    /// `work` on a borrowed worker's read connection.
    pub(crate) fn job(
        &self,
        work: impl FnOnce(Result<&Connection>) + Send + 'static,
    ) -> SummaryJob {
        let archive = self.archive.clone();
        let path = self.path.clone();
        let stop = self.stop.clone();
        let cache_mib = self.cache_mib;
        Box::new(move || {
            READ.with(|slot| {
                let mut slot = slot.borrow_mut();
                let opened = (|| -> Result<()> {
                    if slot.as_ref().is_none_or(|(open, ..)| *open != path) {
                        let mut conn = archive.open_index_connection(&path)?;
                        let stop = stop.clone();
                        conn.progress_handler(10_000, Some(move || stop.is_cancelled()))?;
                        *slot = Some((path, 0, conn));
                    }
                    let (_, mib, read) = slot.as_mut().expect("opened");
                    if *mib != cache_mib {
                        read.pragma_update(None, "cache_size", -(cache_mib * 1024))?;
                        *mib = cache_mib;
                    }
                    stop.check()
                })();
                work(opened.map(|()| &slot.as_ref().expect("opened").2));
            });
        })
    }

    /// `work` on each of `items`, in the order of the items.
    pub(crate) fn map<I: Clone + Send + 'static, T: Send + 'static>(
        &self,
        read: &Connection,
        items: Vec<I>,
        work: fn(&Connection, I) -> Result<T>,
    ) -> Result<Vec<T>> {
        let mut out = Vec::with_capacity(items.len());
        let mut done = InOrder::new(Some(self), items.into_iter(), work);
        while let Some(result) = done.next(read)? {
            out.push(result);
        }
        Ok(out)
    }
}

/// `work` on each of some items on lent workers, a few items ahead of the
/// caller, who takes the results in the order of the items. The caller does
/// what no worker takes, on its own connection.
pub(crate) struct InOrder<'w, I, T, Items> {
    workers: Option<&'w FoldWorkers>,
    items: Items,
    work: fn(&Connection, I) -> Result<T>,
    in_flight: VecDeque<(I, Receiver<Result<T>>)>,
}

impl<'w, I, T, Items> InOrder<'w, I, T, Items>
where
    I: Clone + Send + 'static,
    T: Send + 'static,
    Items: Iterator<Item = I>,
{
    pub(crate) fn new(
        workers: Option<&'w FoldWorkers>,
        items: Items,
        work: fn(&Connection, I) -> Result<T>,
    ) -> Self {
        Self {
            workers,
            items,
            work,
            in_flight: VecDeque::new(),
        }
    }

    pub(crate) fn next(&mut self, read: &Connection) -> Result<Option<T>> {
        let work = self.work;
        let Some(workers) = self.workers else {
            return self.items.next().map(|item| work(read, item)).transpose();
        };
        workers.stop.check()?;
        // One more than the workers at work: each finds its next item waiting.
        while self.in_flight.len() <= workers.slots
            && let Some(item) = self.items.next()
        {
            let (done, result) = channel();
            let lent = item.clone();
            // A refused job drops its sender, and its item is done when taken.
            (workers.submit)(workers.job(move |read| {
                done.send(read.and_then(|read| work(read, lent))).ok();
            }));
            self.in_flight.push_back((item, result));
        }
        let Some((item, result)) = self.in_flight.pop_front() else {
            return Ok(None);
        };
        // A pool being replaced drops its queued jobs.
        result.recv().unwrap_or_else(|_| work(read, item)).map(Some)
    }
}

/// The charge of a due session, read ahead of its admission.
enum Charge {
    Unread,
    /// Under this ticket.
    Reading(u64),
    Read(Option<Prepared>),
}

/// Folded sessions written in one transaction, which shares the pages
/// their rows land on, and how long a finished one waits for others.
const SESSIONS_PER_WRITE: usize = 64;
const WRITE_WITHIN: std::time::Duration = std::time::Duration::from_secs(1);

/// Finished folds not written yet, with what they keep reserved.
#[derive(Default)]
struct Finished {
    sessions: Vec<SessionWrite>,
    claims: Vec<owners::Claim>,
    kib: u64,
    since: Option<std::time::Instant>,
}

impl Finished {
    fn is_empty(&self) -> bool {
        self.since.is_none()
    }

    fn age(&self) -> std::time::Duration {
        self.since
            .map_or(std::time::Duration::ZERO, |at| at.elapsed())
    }
}

struct Folding {
    ticket: u64,
    fold: Fold,
    kib: u64,
    claim: Option<owners::Claim>,
}

/// A pass over the due sessions on lent workers. Each session is admitted
/// once its charge is read and fits beside those being folded, and written
/// when its fold ends, so a long fold holds up no other session. The
/// coordinator folds only what no worker takes while none is at work.
///
/// Reading a session's charge also brings in rows its fold reads, which
/// after a fill are on storage: charges are read ahead on spare workers.
pub(super) struct Rolling<'p, 'v> {
    pass: &'p Pass<'v>,
    versions: Arc<Versions>,
    workers: &'p FoldWorkers,
    due: VecDeque<(i64, Charge)>,
    folding: HashMap<i64, Folding>,
    written: Finished,
    /// Reserved by the folds at work and by [`Self::written`].
    kib: u64,
    charging: usize,
    tickets: u64,
    done: Option<Sender<(u64, i64, Done)>>,
    finished: Receiver<(u64, i64, Done)>,
}

/// Jobs still at work own a snapshot and may own a claim's session: no
/// other pass starts before they ended.
impl Drop for Rolling<'_, '_> {
    fn drop(&mut self) {
        self.done.take();
        while self.finished.recv().is_ok() {}
    }
}

impl<'p, 'v> Rolling<'p, 'v> {
    pub(super) fn new(pass: &'p Pass<'v>, workers: &'p FoldWorkers) -> Self {
        let (done, finished) = channel();
        Self {
            pass,
            versions: Arc::new(pass.versions.clone()),
            workers,
            due: VecDeque::new(),
            folding: HashMap::new(),
            written: Finished::default(),
            kib: 0,
            charging: 0,
            tickets: 0,
            done: Some(done),
            finished,
        }
    }

    pub(super) fn run(
        &mut self,
        read: &Connection,
        write: &mut dyn FnMut(Write) -> Result<Applied>,
        stopping: &dyn Fn() -> bool,
        waiting: bool,
        between: &mut dyn FnMut() -> Result<()>,
        progress: &mut Progress,
    ) -> Result<u64> {
        let mut applied = 0;
        let mut pages_left = true;
        loop {
            if stopping() {
                return Err(StoreError::WriterGone);
            }
            while pages_left && self.due.len() < self.workers.slots {
                match self.pass.next_page(read, progress)? {
                    Some(page) => self
                        .due
                        .extend(page.into_iter().map(|pk| (pk, Charge::Unread))),
                    None => pages_left = false,
                }
            }
            if self.is_write_due() {
                let Finished {
                    sessions,
                    claims,
                    kib,
                    ..
                } = std::mem::take(&mut self.written);
                applied += write_folds(write, sessions, claims)?;
                self.kib -= kib;
                between()?;
            }
            let batch = self.admit(read, waiting, stopping)?;
            if !batch.sessions.is_empty() {
                self.start(read, write, batch, stopping, progress)?;
            }
            self.read_ahead();
            if self.folding.is_empty() && self.charging == 0 {
                if self.written.is_empty() && self.due.is_empty() && !pages_left {
                    return Ok(applied);
                }
                continue;
            }
            // Wait for one job, or until the finished folds are due, then
            // take every other that has ended.
            let mut next = if self.written.is_empty() {
                self.finished.recv().ok()
            } else {
                let left = WRITE_WITHIN.saturating_sub(self.written.age());
                self.finished.recv_timeout(left).ok()
            };
            while let Some((ticket, pk, done)) = next {
                self.take(read, (ticket, pk), done, progress)?;
                next = self.finished.try_recv().ok();
            }
        }
    }

    /// Whether the finished folds are written now: they are enough, hold a
    /// quarter of the allowance, have waited, or nothing else is at work.
    fn is_write_due(&self) -> bool {
        !self.written.is_empty()
            && (self.written.sessions.len() >= SESSIONS_PER_WRITE
                || self.written.kib >= self.pass.work_kib / 4
                || self.written.age() >= WRITE_WITHIN
                || self.folding.is_empty())
    }

    fn finish(&mut self, claim: Option<owners::Claim>, kib: u64) {
        self.written.claims.extend(claim);
        self.written.kib += kib;
        self.written
            .since
            .get_or_insert_with(std::time::Instant::now);
    }

    /// The next sessions that fit beside those being folded, claimed. One
    /// over the whole allowance is taken when nothing else is folded. One
    /// whose charge is still being read is passed over until it is.
    fn admit(
        &mut self,
        read: &Connection,
        waiting: bool,
        stopping: &dyn Fn() -> bool,
    ) -> Result<Batch> {
        let mut batch = Batch::default();
        let mut at = 0;
        while self.folding.len() + batch.sessions.len() < self.workers.slots.max(1) {
            if stopping() {
                return Err(StoreError::WriterGone);
            }
            let idle =
                self.folding.is_empty() && self.written.is_empty() && batch.sessions.is_empty();
            let allowance = if idle && self.due.len() == 1 {
                Allowance::Whole(self.pass.work_kib)
            } else {
                Allowance::Shared(self.pass.work_kib)
            };
            let Some((pk, charge)) = self.due.get_mut(at) else {
                break;
            };
            let pk = *pk;
            let prepared = match charge {
                Charge::Reading(_) => {
                    at += 1;
                    continue;
                }
                Charge::Unread if !idle => break,
                Charge::Unread => Prepared::at(read, pk, allowance, self.pass.versions)?,
                Charge::Read(prepared) => match prepared.take() {
                    // A charge covers the cut it was read at.
                    Some(prepared)
                        if Token::read(read, pk)?.map(|(token, _)| token)
                            == Some(prepared.token) =>
                    {
                        Some(prepared)
                    }
                    _ => Prepared::at(read, pk, allowance, self.pass.versions)?,
                },
            };
            let Some(prepared) = prepared else {
                self.due.remove(at);
                continue;
            };
            if !idle && self.kib + batch.kib + prepared.kib > self.pass.work_kib {
                *charge = Charge::Read(Some(prepared));
                break;
            }
            let claim = match &self.pass.owners {
                None => None,
                Some(owners) => match owners.claim(pk, &mut Vec::new()) {
                    Some(claim) => Some(claim),
                    None if waiting => {
                        // The owner folds it: its charge is read again.
                        *charge = Charge::Unread;
                        if !idle {
                            break; // Waiting holds no claim of its own.
                        }
                        owners.wait(pk);
                        continue;
                    }
                    None => {
                        self.due.remove(at);
                        continue;
                    }
                },
            };
            self.due.remove(at);
            batch.push(prepared, claim);
        }
        Ok(batch)
    }

    /// Lends the folds of admitted sessions.
    fn start(
        &mut self,
        read: &Connection,
        write: &mut dyn FnMut(Write) -> Result<Applied>,
        batch: Batch,
        stopping: &dyn Fn() -> bool,
        progress: &mut Progress,
    ) -> Result<()> {
        let charges: HashMap<i64, u64> = batch.sessions.iter().map(|p| (p.pk, p.kib)).collect();
        let mut claims: HashMap<i64, owners::Claim> = batch
            .claims
            .into_iter()
            .map(|claim| (claim.pk(), claim))
            .collect();
        let pass = self.pass;
        let (folds, cleared) = pass.begin(read, write, batch.sessions, stopping)?;
        for session in cleared {
            let claim = claims.remove(&session.pk);
            self.written.sessions.push(session);
            self.finish(claim, 0);
        }
        for fold in folds {
            let pk = fold.pk;
            let claim = claims.remove(&pk);
            if let Some(ticket) = self.lend(&fold) {
                let kib = charges[&pk];
                self.kib += kib;
                self.folding.insert(
                    pk,
                    Folding {
                        ticket,
                        fold,
                        kib,
                        claim,
                    },
                );
            } else {
                finish_fold(
                    fold.run(read, self.pass.end_states.as_deref())?,
                    &mut progress.whole,
                    &mut self.written.sessions,
                );
                self.finish(claim, 0);
            }
        }
        Ok(())
    }

    /// The ticket of the fold's job, or none when no worker takes it.
    fn lend(&mut self, fold: &Fold) -> Option<u64> {
        let answer = self.answer(fold.pk);
        let ticket = answer.ticket;
        let fold = fold.clone();
        let states = self.pass.end_states.clone();
        (self.workers.submit)(self.workers.job(move |read| {
            answer.send(Done::Folded(Box::new(
                read.and_then(|read| fold.run(read, states.as_deref())),
            )));
        }))
        .then_some(ticket)
    }

    fn answer(&mut self, pk: i64) -> Answer {
        self.tickets += 1;
        Answer {
            ticket: self.tickets,
            pk,
            done: self.done.clone().expect("open until the pass ends"),
            sent: false,
        }
    }

    /// Reads the charges of the next due sessions on workers no fold needs.
    fn read_ahead(&mut self) {
        let mut spare = self
            .workers
            .slots
            .saturating_sub(self.folding.len() + self.charging);
        for at in 0..self.due.len().min(2 * self.workers.slots) {
            if spare == 0 {
                break;
            }
            let (pk, Charge::Unread) = self.due[at] else {
                continue;
            };
            let answer = self.answer(pk);
            let ticket = answer.ticket;
            let work_kib = self.pass.work_kib;
            let versions = self.versions.clone();
            let lent = (self.workers.submit)(self.workers.job(move |read| {
                let charge = read.and_then(|read| {
                    Prepared::at(read, pk, Allowance::Shared(work_kib), &versions)
                });
                answer.send(Done::Charged(charge));
            }));
            if !lent {
                break;
            }
            self.due[at].1 = Charge::Reading(ticket);
            self.charging += 1;
            spare -= 1;
        }
    }

    fn take(
        &mut self,
        read: &Connection,
        (ticket, pk): (u64, i64),
        done: Done,
        progress: &mut Progress,
    ) -> Result<()> {
        if let std::collections::hash_map::Entry::Occupied(entry) = self.folding.entry(pk)
            && entry.get().ticket == ticket
        {
            let Folding {
                fold, kib, claim, ..
            } = entry.remove();
            let result = match done {
                Done::Folded(result) => (*result)?,
                _ => fold.run(read, self.pass.end_states.as_deref())?,
            };
            finish_fold(result, &mut progress.whole, &mut self.written.sessions);
            self.finish(claim, kib);
        } else if let Some((_, charge)) = self
            .due
            .iter_mut()
            .find(|(_, charge)| matches!(charge, Charge::Reading(of) if *of == ticket))
        {
            self.charging -= 1;
            *charge = match done {
                Done::Charged(prepared) => Charge::Read(prepared?),
                _ => Charge::Unread,
            };
        }
        Ok(())
    }
}
