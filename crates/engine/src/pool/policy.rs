//! The pool's queue discipline: which task runs next, which is let in,
//! what a kind of task may occupy, and when a waiting task must be taken.
//! It has no threads, locks, clocks or channels. Its inputs are events (a
//! task arrives, a worker asks for work, a part ends, a task set aside is
//! put back, a writer holds or lets go of bytes, a stop) and its outputs
//! are decisions (run this, wait, set aside, refuse). The threaded pool
//! (`shell.rs`) feeds it events under one lock and carries the decisions
//! out, so every rule here is checked over schedules against this type
//! alone (`policy_tests.rs`).

use std::collections::VecDeque;

/// Tasks waiting for a worker, per worker: enough that a worker ending a
/// small task finds its next one without the loop, few enough that a chain
/// committed now waits behind little. Tasks set aside count among them.
pub(crate) const WAITING_PER_WORKER: usize = 2;

/// Every fifth choice goes to the oldest listed parse. A separate turn
/// midway through the cycle ages everything else, including discovery.
/// Either turn is lent to ordinary priority when its queue cannot run.
/// A continuously eligible task with q older tasks in its queue is taken
/// within 5 * (q + 1) choices. An uninterruptible continuation offers no
/// choice and cannot consume either turn.
const CYCLE: u8 = 5;

/// The tasks begun and not ended, per worker, files written now apart: a
/// task that is not begun is taken only below this, so the parser states
/// and staged parts the pool holds at once are those of twice its
/// workers' tasks.
pub(crate) const BEGUN_PER_WORKER: usize = 2;

/// How a task shares the workers.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Kind {
    /// A task with a part that is long and cannot be interrupted: a file
    /// stored as a stream or in many ranges, a document larger than a
    /// part, stored or parsed whole.
    Long,
    /// A chain the walk found.
    Walk,
    /// An export, scanned and delivered on one worker.
    Export,
    /// Anything else: a short capture, a chain the archive just committed.
    Other,
}

impl Kind {
    /// How a chain's parse shares the workers.
    pub(crate) fn of_parse(export: bool, walked: bool, long: bool) -> Self {
        match () {
            () if export => Self::Export,
            // A document larger than a part is one long part, whoever
            // found its chain.
            () if long => Self::Long,
            () if walked => Self::Walk,
            () => Self::Other,
        }
    }
}

/// Why catch-up parses an input, the more urgent first. Work of each reason
/// waits beside the others and is let in apart from them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Found {
    /// A reader waits for a session it holds; the first asked for first.
    Wanted(u64),
    /// The archive committed it while catch-up ran; the newest activity
    /// first, unknown last.
    Committed(std::cmp::Reverse<Option<i64>>),
    /// The list of lagging inputs, in the order its turns came.
    Listed(Turn),
}

/// An input's place in the list's order of work.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Turn {
    pub at: u64,
    /// It was taken from the end of the list, before newer ones.
    pub early: bool,
}

impl Found {
    pub(crate) fn listed(self) -> bool {
        matches!(self, Self::Listed(_))
    }
}

/// What a waiting task goes before: the one order of the workers' tasks.
/// A changed file is stored first. After it, parsing what is stored and
/// storing files never read take turns, so neither waits for the other to
/// finish: of the parses the next is by [`Found`]; of the files never read,
/// the next is the one found first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Rank {
    Changed,
    Parse(Found),
    New(u64),
}

/// The three classes that take turns in rank order.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Class {
    Changed,
    Parse,
    New,
}

impl Rank {
    pub(crate) fn class(self) -> Class {
        match self {
            Self::Changed => Class::Changed,
            Self::Parse(_) => Class::Parse,
            Self::New(_) => Class::New,
        }
    }
}

/// What the policy is told of a task.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Shape {
    pub kind: Kind,
    pub rank: Rank,
    /// The bytes its next part holds while it runs.
    pub bytes: u64,
    /// Its parts cannot be interrupted: it is one long part, or begins
    /// with one (a document larger than a part, a compressed rollout, an
    /// export being stored or scanned), or it keeps what its parts made.
    pub long: bool,
    /// It keeps what its parts made until its end and cannot let go of it
    /// between two of them (a re-parse's staged parts, an export's scan):
    /// once begun it is not set aside. Its `bytes` are those of the whole
    /// task, counted from its first part until a writer has committed
    /// what it made, apart from the bytes of other tasks' parts.
    pub keeps: bool,
}

/// A task a worker holds: taken out of the waiting tasks to run a part.
#[derive(Clone, Debug)]
pub(crate) struct Held<T> {
    pub task: T,
    pub shape: Shape,
    /// When it was first taken.
    begun: u64,
    /// The bytes it keeps while it is set aside, once [`Policy::part_ended`]
    /// let it keep them.
    aside: u64,
}

/// What a worker that asks for work is told.
#[derive(Debug)]
pub(crate) enum Ask<T> {
    Run(Held<T>),
    /// The worker sleeps whatever the reason; tests check it.
    Wait(#[cfg_attr(not(test), expect(dead_code))] Wait),
}

/// Why no task is given to a worker that asks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Wait {
    /// None waits that its kind's reservation lets run.
    Nothing,
    /// The next task's part does not fit beside the bytes counted: the
    /// writers must commit what they hold.
    Room,
    /// A task is being set aside and is not back yet: it may be the next.
    Returning,
    Stopped,
}

/// What a worker that asked now would be given.
enum Pick {
    /// The waiting task at this place, and whether as the share of the
    /// one that has waited longest.
    Run(usize, bool),
    /// The next task's bytes do not fit, and nothing else may go.
    Room,
    Nothing,
}

/// What follows a part of a task that has another.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum After {
    /// Its next part, on the same worker.
    GoOn,
    /// It waits again: [`Policy::put_back`] follows. It keeps what it would
    /// keep between two parts when `keep`; otherwise it lets go of it and
    /// reads it again when it goes on.
    SetAside { keep: bool },
    /// A stop was requested: the task is ended there.
    Stopped,
}

#[derive(Clone)]
struct Entry<T> {
    task: T,
    shape: Shape,
    /// When it was first taken, if it was.
    begun: Option<u64>,
    /// The bytes it keeps while it waits, counted in [`Figures::aside`].
    aside: u64,
}

/// What a test checks the rules by.
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Figures {
    /// Bytes of running parts and of parts a writer holds.
    pub in_flight: u64,
    /// Bytes of the tasks that keep what they made, from their first part
    /// until a writer has committed it.
    pub kept: u64,
    /// Bytes tasks set aside keep while they wait.
    pub aside: u64,
    /// Running tasks of each reserved kind: long, walk, export.
    pub places: [usize; 3],
    /// Tasks a worker holds.
    pub running: usize,
    /// Running tasks whose parts cannot be interrupted.
    pub running_long: usize,
    pub waiting: usize,
    /// Tasks begun and not ended: running, or set aside.
    pub begun: usize,
}

#[derive(Clone)]
pub(crate) struct Policy<T> {
    workers: usize,
    limit: u64,
    /// The most tasks of each reserved kind at once.
    reserved: [usize; 3],
    tasks: VecDeque<Entry<T>>,
    /// Whether the last task taken, of a parse and the storing of a file
    /// never read, was the storing.
    stored_new_last: bool,
    places: [usize; 3],
    running: usize,
    running_long: usize,
    /// Workers lent out: they take no task.
    lent: usize,
    in_flight: u64,
    kept: u64,
    aside: u64,
    returning: usize,
    /// Order of first dispatch, for ties in rank. Waiting order is
    /// simply queue order: both arrivals and returns go to the back.
    clock: u64,
    turn: u8,
    stopped: bool,
}

fn slot(kind: Kind) -> Option<usize> {
    match kind {
        Kind::Long => Some(0),
        Kind::Walk => Some(1),
        Kind::Export => Some(2),
        Kind::Other => None,
    }
}

impl<T> Policy<T> {
    pub(crate) fn new(workers: usize, limit: u64) -> Self {
        let workers = workers.max(1);
        Self {
            workers,
            limit: limit.max(1),
            reserved: [
                (workers / 2).max(1),
                workers.saturating_sub(1).max(1),
                (workers / 4).max(1),
            ],
            tasks: VecDeque::new(),
            stored_new_last: false,
            places: [0; 3],
            running: 0,
            running_long: 0,
            lent: 0,
            in_flight: 0,
            kept: 0,
            aside: 0,
            returning: 0,
            clock: 0,
            turn: 0,
            stopped: false,
        }
    }

    /// The bytes counted against the limit: running parts, parts a writer
    /// holds and what tasks keep until it is committed.
    pub(crate) fn bytes_counted(&self) -> u64 {
        self.in_flight + self.kept
    }

    #[cfg(test)]
    pub(crate) fn figures(&self) -> Figures {
        Figures {
            in_flight: self.in_flight,
            kept: self.kept,
            aside: self.aside,
            places: self.places,
            running: self.running,
            running_long: self.running_long,
            waiting: self.tasks.len(),
            begun: self.begun(),
        }
    }

    /// How many waiting tasks were begun, of those `of` accepts.
    #[cfg(test)]
    pub(crate) fn begun_waiting(&self, of: impl Fn(&Shape) -> bool) -> usize {
        self.tasks
            .iter()
            .filter(|entry| entry.begun.is_some() && of(&entry.shape))
            .count()
    }

    /// What `id` gives for each waiting task, the longest-waiting first,
    /// with whether it could be taken now.
    #[cfg(test)]
    pub(crate) fn waiting_ids<I>(&self, id: impl Fn(&T) -> I) -> Vec<(I, bool)> {
        let kept_ready = self.kept_ready();
        self.tasks
            .iter()
            .map(|entry| {
                let could = (!entry.shape.keeps || kept_ready)
                    && self.runs(entry)
                    && self.fits(&entry.shape, entry.shape.bytes);
                (id(&entry.task), could)
            })
            .collect()
    }

    pub(crate) fn stopped(&self) -> bool {
        self.stopped
    }

    /// Whether a task of `kind` and `rank` would be let in now: its
    /// kind's tasks wait for at most [`WAITING_PER_WORKER`] per worker
    /// the kind may hold, those set aside among them. Each kind waits
    /// beside the others, so tasks its reservation holds back never keep
    /// another kind out.
    pub(crate) fn admits(&self, kind: Kind, rank: Rank) -> bool {
        let holds = slot(kind).map_or(self.workers, |slot| self.reserved[slot]);
        let waiting = self
            .tasks
            .iter()
            .filter(|entry| {
                // Long documents and exports share execution slots, but
                // each reason to parse needs waiting space of its own.
                slot(entry.shape.kind) == slot(kind)
                    && match (entry.shape.rank, rank) {
                        (Rank::Parse(a), Rank::Parse(b)) => {
                            std::mem::discriminant(&a) == std::mem::discriminant(&b)
                        }
                        (a, b) => a.class() == b.class(),
                    }
            })
            .count();
        !self.stopped && waiting < holds * WAITING_PER_WORKER
    }

    /// A task arrives. It is handed back only when a stop was requested.
    pub(crate) fn arrive(&mut self, task: T, shape: Shape) -> Result<(), T> {
        if self.stopped {
            return Err(task);
        }
        self.tasks.push_back(Entry {
            task,
            shape,
            begun: None,
            aside: 0,
        });
        Ok(())
    }

    /// A reader asked for work that waits here: from now on the tasks `of`
    /// accepts have `rank`, if it goes before their own.
    pub(crate) fn raise(&mut self, rank: Rank, of: impl Fn(&T) -> bool) {
        for entry in self.tasks.iter_mut().filter(|entry| of(&entry.task)) {
            entry.shape.rank = entry.shape.rank.min(rank);
        }
    }

    /// Whether `bytes` of a task of this shape fit beside what is counted
    /// of their kind: the bytes of parts, running or with a writer, or
    /// the bytes of the tasks that keep what they made. Each sum stays
    /// within the limit, or is one holder alone. The two are apart so
    /// that a chain being parsed again, however long, never keeps a part
    /// of another task (a file written now) waiting for room.
    fn fits(&self, shape: &Shape, bytes: u64) -> bool {
        let held = if shape.keeps {
            self.kept
        } else {
            self.in_flight
        };
        bytes == 0 || held == 0 || held.saturating_add(bytes) <= self.limit
    }

    fn count(&mut self, shape: &Shape, bytes: u64) {
        if shape.keeps {
            self.kept += bytes;
        } else {
            self.in_flight += bytes;
        }
    }

    fn uncount(&mut self, shape: &Shape) {
        if shape.keeps {
            self.kept -= shape.bytes;
        } else {
            self.in_flight -= shape.bytes;
        }
    }

    /// The most tasks at once whose parts cannot be interrupted: one
    /// worker fewer than there are, so that with two workers or more one
    /// is always free of them. With one worker it is that worker.
    fn long_at_most(&self) -> usize {
        self.workers.saturating_sub(1).max(1)
    }

    /// The most tasks begun and not ended, files written now apart.
    fn begun_at_most(&self) -> usize {
        self.workers * BEGUN_PER_WORKER
    }

    fn begun(&self) -> usize {
        self.running
            + self
                .tasks
                .iter()
                .filter(|entry| entry.begun.is_some())
                .count()
    }

    /// Whether a waiting task may be taken now: a place of its kind is
    /// free, a worker stays free of parts that cannot be interrupted, and
    /// a task not yet begun does not make the tasks begun too many.
    fn runs(&self, entry: &Entry<T>) -> bool {
        let shape = &entry.shape;
        slot(shape.kind).is_none_or(|slot| self.places[slot] < self.reserved[slot])
            && (!shape.long || self.running_long < self.long_at_most())
            && (entry.begun.is_some()
                || shape.rank == Rank::Changed
                || self.begun() < self.begun_at_most())
    }

    /// Small reparses must not keep starting while the oldest reparse
    /// needs their bytes. Parts that release their bytes use a separate
    /// budget and can still take their turns.
    fn kept_ready(&self) -> bool {
        self.kept == 0
            || self
                .tasks
                .iter()
                .find(|entry| entry.shape.keeps && self.runs(entry))
                .is_none_or(|entry| self.fits(&entry.shape, entry.shape.bytes))
    }

    /// The waiting task that goes next in the order of rank: a changed
    /// file; else parsing and the storing of files never read take turns,
    /// the lowest rank first; of two of one rank the one begun, and of two
    /// begun the one begun first, so that tasks of one rank are done one
    /// after another and not a part of each in turn.
    fn next_by_rank(&self, only: impl Fn(&Shape) -> bool) -> Option<usize> {
        let best = |class: Class| {
            self.tasks
                .iter()
                .enumerate()
                .filter(|(_, entry)| {
                    entry.shape.rank.class() == class && only(&entry.shape) && self.runs(entry)
                })
                .min_by_key(|(_, entry)| (entry.shape.rank, entry.begun.unwrap_or(u64::MAX)))
                .map(|(at, _)| at)
        };
        let (parse, new) = (best(Class::Parse), best(Class::New));
        best(Class::Changed).or(match (parse, new) {
            (Some(parse), Some(new)) => Some(if self.stored_new_last { parse } else { new }),
            (parse, new) => parse.or(new),
        })
    }

    /// The oldest eligible task on its turn, otherwise the next by rank.
    /// A listed export or large document is still history, even though its
    /// worker reservation differs from an ordinary walked file's.
    fn next(&self, allow_kept: bool) -> Option<(usize, bool)> {
        let allowed = |shape: &Shape| allow_kept || !shape.keeps;
        if (self.turn == CYCLE - 1 || self.turn == 1)
            && let Some(at) = self.tasks.iter().position(|entry| {
                let shape = &entry.shape;
                let listed = matches!(shape.rank, Rank::Parse(Found::Listed(_)));
                listed == (self.turn == CYCLE - 1)
                    && allowed(shape)
                    && self.runs(entry)
                    && (!shape.keeps || self.fits(shape, shape.bytes))
            })
        {
            return Some((at, true));
        }
        self.next_by_rank(allowed).map(|at| (at, false))
    }

    /// What a worker that asked now would be given. The task that goes
    /// next is given when its bytes fit. When they do not, it waits for
    /// room, and so does every task whose bytes count as its bytes do:
    /// none is taken past it, so room comes. A task that keeps what it
    /// made holds nobody else up that way: while it waits for room the
    /// other tasks keep their turns, if their parts fit.
    fn pick(&self) -> Pick {
        let allow_kept = self.kept_ready();
        let Some((at, share)) = self.next(allow_kept) else {
            return if allow_kept {
                Pick::Nothing
            } else {
                Pick::Room
            };
        };
        let first = self.tasks[at].shape;
        if self.fits(&first, first.bytes) {
            return Pick::Run(at, share);
        }
        if !first.keeps {
            return Pick::Room;
        }
        match self.next(false) {
            Some((at, share)) if self.fits(&self.tasks[at].shape, self.tasks[at].shape.bytes) => {
                Pick::Run(at, share)
            }
            _ => Pick::Room,
        }
    }

    /// Whether a running task of `rank` makes room after its part: no
    /// worker is free, and the next task has its share, goes before it,
    /// or needs the outstanding parts to drain before it fits.
    fn goes_before(&self, rank: Rank) -> bool {
        self.running + self.lent >= self.workers
            && match self.pick() {
                Pick::Run(at, share) => share || self.tasks[at].shape.rank < rank,
                Pick::Room => true,
                Pick::Nothing => false,
            }
    }

    /// Whether a worker that asked now would be given a task.
    pub(crate) fn has_work(&self) -> bool {
        !self.stopped && self.returning == 0 && matches!(self.pick(), Pick::Run(..))
    }

    /// A worker asks for a task.
    pub(crate) fn ask(&mut self) -> Ask<T> {
        if self.stopped {
            return Ask::Wait(Wait::Stopped);
        }
        if self.returning > 0 {
            return Ask::Wait(Wait::Returning);
        }
        let at = match self.pick() {
            Pick::Nothing => return Ask::Wait(Wait::Nothing),
            Pick::Room => return Ask::Wait(Wait::Room),
            Pick::Run(at, _) => at,
        };
        let entry = self.tasks.remove(at).expect("the task chosen");
        self.aside -= entry.aside;
        self.turn = (self.turn + 1) % CYCLE;
        match entry.shape.rank {
            Rank::New(_) => self.stored_new_last = true,
            Rank::Parse(_) => self.stored_new_last = false,
            Rank::Changed => {}
        }
        if let Some(slot) = slot(entry.shape.kind) {
            self.places[slot] += 1;
        }
        self.running += 1;
        self.running_long += usize::from(entry.shape.long);
        self.count(&entry.shape, entry.shape.bytes);
        self.clock += 1;
        Ask::Run(Held {
            task: entry.task,
            shape: entry.shape,
            begun: entry.begun.unwrap_or(self.clock),
            aside: 0,
        })
    }

    fn leave(&mut self, shape: &Shape) {
        self.uncount(shape);
        if let Some(slot) = slot(shape.kind) {
            self.places[slot] -= 1;
        }
        self.running -= 1;
        self.running_long -= usize::from(shape.long);
    }

    /// A part of `held` ended and another follows, holding `bytes`. Set
    /// aside, it would keep `aside` bytes while it waits (a parse the rows
    /// it settled): it keeps them when they fit beside what the tasks set
    /// aside keep, within the limit or as the one task that keeps any, and
    /// otherwise lets go of them.
    pub(crate) fn part_ended(&mut self, held: &mut Held<T>, bytes: u64, aside: u64) -> After {
        self.uncount(&held.shape);
        held.shape.bytes = 0;
        let after = if self.stopped {
            After::Stopped
        } else if !held.shape.keeps
            && (self.goes_before(held.shape.rank) || !self.fits(&held.shape, bytes))
        {
            self.returning += 1;
            let keep = self.aside == 0 || self.aside.saturating_add(aside) <= self.limit;
            // Counted at the decision, so that tasks set aside at once see
            // each other's rows before any of them is back.
            held.aside = if keep { aside } else { 0 };
            self.aside += held.aside;
            After::SetAside { keep }
        } else {
            After::GoOn
        };
        match after {
            After::GoOn => {
                held.shape.bytes = bytes;
                self.count(&held.shape, bytes);
                // Only a worker that could have made room for a waiting
                // task spends a turn by continuing.
                if !held.shape.keeps && self.running + self.lent >= self.workers {
                    self.turn = (self.turn + 1) % CYCLE;
                }
            }
            After::SetAside { .. } | After::Stopped => {
                self.leave(&held.shape);
                held.shape.bytes = bytes;
            }
        }
        after
    }

    /// `held` ended after a part: its bytes and its place are free.
    pub(crate) fn ended(&mut self, held: Held<T>) -> T {
        self.leave(&held.shape);
        held.task
    }

    /// `held`, a task that keeps what it made, ended after its last part
    /// and a writer has it now: its place is free and its bytes stay
    /// counted until [`Self::let_go`]. Returns the bytes.
    pub(crate) fn ended_kept(&mut self, held: Held<T>) -> (T, u64) {
        let bytes = if held.shape.keeps {
            held.shape.bytes
        } else {
            0
        };
        self.leave(&held.shape);
        self.kept += bytes;
        (held.task, bytes)
    }

    /// A writer has committed what a task that kept `bytes` made. True
    /// when a task waits that may fit now.
    pub(crate) fn let_go(&mut self, bytes: u64) -> bool {
        self.kept -= bytes;
        !self.tasks.is_empty()
    }

    /// A task set aside is back among the waiting tasks; handed back when
    /// a stop was requested meanwhile.
    pub(crate) fn put_back(&mut self, held: Held<T>) -> Result<(), T> {
        self.returning -= 1;
        if self.stopped {
            self.aside -= held.aside;
            return Err(held.task);
        }
        self.tasks.push_back(Entry {
            task: held.task,
            shape: held.shape,
            begun: Some(held.begun),
            aside: held.aside,
        });
        Ok(())
    }

    /// A task that was being set aside ended instead.
    pub(crate) fn gave_up(&mut self, held: &Held<T>) {
        self.returning -= 1;
        self.aside -= held.aside;
    }

    /// A writer holds `bytes` of a part handed to it, `of_part` of which a
    /// running task's part counted: those are the writer's now and are not
    /// counted again ([`Self::handed`] takes them off the task).
    pub(crate) fn hold(&mut self, bytes: u64, of_part: u64) {
        self.in_flight += bytes - of_part;
    }

    /// `held` handed `bytes` its part counted to a writer, which holds them
    /// from here ([`Self::hold`]).
    pub(crate) fn handed(&mut self, held: &mut Held<T>, bytes: u64) {
        held.shape.bytes -= bytes;
    }

    /// A writer is done with `bytes`. True when a task waits that may fit
    /// now.
    pub(crate) fn release(&mut self, bytes: u64) -> bool {
        self.in_flight -= bytes;
        !self.tasks.is_empty()
    }

    /// Whether a worker may be lent out: no task waits that a worker
    /// could be given now or that waits for room, and another worker stays
    /// free. Room comes from the writers taking in what they hold; a lent
    /// worker's summary would give them more to write, and each summary
    /// write that later folds read ends the writer's batch.
    pub(crate) fn lend(&mut self) -> bool {
        if self.stopped
            || self.returning > 0
            || !matches!(self.pick(), Pick::Nothing)
            || self.running + self.lent + 1 >= self.workers
        {
            return false;
        }
        self.lent += 1;
        true
    }

    pub(crate) fn returned(&mut self) {
        self.lent -= 1;
    }

    #[cfg(all(test, feature = "faults"))]
    pub(crate) fn idle(&self) -> bool {
        self.running == 0
            && self.tasks.is_empty()
            && self.returning == 0
            && self.in_flight == 0
            && self.kept == 0
    }

    /// A stop: nothing arrives or is taken from here; the waiting tasks
    /// are handed back to be ended as stopped.
    pub(crate) fn stop(&mut self) -> Vec<T> {
        self.stopped = true;
        let tasks: Vec<_> = self.tasks.drain(..).collect();
        // Tasks being set aside keep theirs counted until they are back.
        self.aside -= tasks.iter().map(|entry| entry.aside).sum::<u64>();
        tasks.into_iter().map(|entry| entry.task).collect()
    }

    /// The stop is over: the pool is used again.
    pub(crate) fn resume(&mut self) {
        self.stopped = false;
    }
}
