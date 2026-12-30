//! The pool's threads: the workers and the thread that answers. This is a
//! thin shell around the queue discipline (`policy.rs`): under one lock
//! it feeds the policy events and carries its decisions out. What it adds
//! is only what needs threads: making them, waking them, guarding every
//! part, end and answer against unwinding, and ending.
//!
//! It uses nothing but the policy and the primitives of `sys`, so the
//! same source is run under a schedule-exploring tool with that tool's
//! primitives (`tests/pool_shell.rs`), which checks these rules over the
//! interleavings of its threads:
//!
//! - The threads are made once, by one caller at a time: a second caller
//!   waits for the first. Making them can fail; then none is left, the
//!   failure is an error to that caller, and the next caller tries again.
//!   No task is ever queued without threads to run it.
//! - Every task handed in is answered exactly once: by its end, or by its
//!   `lost` when ending it panics. A task handed in after a stop is
//!   ended as stopped at once.
//! - A stop ends: tasks that wait are ended as stopped, running ones end
//!   after their part, and closing the pool joins every thread.

use super::policy::{After, Ask, Held, Kind, Policy, Rank, Shape};
use super::sys::{
    Arc, Condvar, JoinHandle, Mutex, MutexGuard, Sender, channel, locked, spawn, wait,
};
use std::panic::{AssertUnwindSafe, catch_unwind};

/// What a task leaves for the thread that answers: it gives the task's
/// result to its owner.
pub(crate) type Reply = Box<dyn FnOnce() + Send>;

/// Why a task ended before its last part.
pub(crate) enum Cut {
    /// A stop was requested.
    Stopped,
    /// A part of it panicked, with this message.
    Panicked(String),
}

/// Work done in parts on a worker, reading from `C`.
pub(crate) trait Work<C>: Send {
    /// The bytes its next part holds while it runs.
    fn bytes(&self) -> u64;

    /// Does its next part, with `hand` to count what it hands on. True
    /// when another part follows that does more than end the task: the
    /// pool may then run that part later, on any worker.
    fn part(&mut self, context: &C, hand: &Hand<C>) -> bool;

    /// The bytes it keeps between two parts if it is set aside now (a
    /// parse the rows it settled, which later records name).
    fn kept_aside(&self) -> u64 {
        0
    }

    /// Lets go of what it holds only to save work between two parts (an
    /// open reader with its buffers). It keeps what [`Self::kept_aside`]
    /// counts when `keep`, and otherwise lets go of that too and reads it
    /// again when it goes on.
    fn set_aside(&mut self, _keep: bool) {}

    /// Ends the task, after its last part or cut short, and returns what
    /// gives its result to its owner.
    fn end(self: Box<Self>, cut: Option<Cut>) -> Reply;
}

/// One unit of work for the workers.
pub(crate) struct Task<C> {
    pub kind: Kind,
    pub rank: Rank,
    /// Its parts cannot be interrupted.
    pub long: bool,
    /// It keeps what its parts made until its end, so it is not set aside
    /// once begun; its bytes are the whole task's, counted from its first
    /// part until it is answered, which is when its writer has committed
    /// what it made.
    pub keeps: bool,
    /// What status shows during a part, and what the part works on.
    pub doing: (&'static str, String),
    pub work: Box<dyn Work<C>>,
    /// Tells the task's owner, with the panic's message, that the task
    /// ended without its result because ending it panicked.
    pub lost: Box<dyn FnOnce(String) + Send>,
}

/// What the thread that answers is given for a task that ended.
struct Ended {
    reply: Option<Reply>,
    lost: Box<dyn FnOnce(String) + Send>,
    /// The message of the panic that ended it without a reply.
    panic: Option<String>,
    /// Bytes it kept, counted until it is answered.
    kept: u64,
}

/// What runs a worker's loop.
type Around = Box<dyn Fn(&mut dyn FnMut()) + Send + Sync>;

/// Work lent workers do when no task waits.
pub(crate) type Job = Box<dyn FnOnce() + Send>;

/// Why a task is not let in.
#[derive(Debug)]
pub(crate) enum Refused {
    /// A stop was requested.
    Stopped,
    /// The pool's threads could not be made.
    Threads(std::io::Error),
}

enum Threads {
    Unstarted,
    Running {
        workers: Vec<JoinHandle<()>>,
        replies: JoinHandle<()>,
        reply: Sender<Ended>,
    },
    Closed,
}

struct State<C> {
    policy: Policy<Task<C>>,
    threads: Threads,
    /// A loan belongs to the idle worker chosen for it. A parser finishing
    /// a part before that worker wakes must not take its job.
    jobs: Vec<Option<Job>>,
    /// Tasks that waited when the stop request was made, to be ended as
    /// stopped off the thread that made it.
    stopped_waiting: Vec<Task<C>>,
    /// Tasks handed in and not yet answered.
    unanswered: usize,
    /// The stop request was made: it is not undone.
    halted: bool,
    closed: bool,
    /// Workers waiting for a task, the most recently idle last.
    idle: Vec<usize>,
    /// The worker notified for the next take. Multiple releases of
    /// writer bytes can all make the same waiting task runnable.
    waking: Option<usize>,
}

/// A new task wakes the worker that went idle last: its allocator keeps
/// what its last task freed, where waking the longest-idle worker would
/// leave a task's worth of freed memory with every worker in turn.
pub(crate) struct Shell<C> {
    context: C,
    state: Mutex<State<C>>,
    /// Held by the one caller that makes the threads, and by the close.
    starting: Mutex<()>,
    /// One per worker, so a task wakes the chosen one.
    wake: Vec<Condvar>,
    /// Told when a task is answered and when bytes are let go.
    room: Condvar,
    /// Runs a worker's loop inside whatever its thread needs around it.
    around: Around,
    /// Told each time a task's result has been given to its owner.
    answered: Box<dyn Fn() + Send + Sync>,
}

/// What a running part hands to a writer through: the bytes it hands are
/// counted until the writer is done with them, and those its part was
/// counted for move to the writer instead of being counted twice.
pub(crate) struct Hand<'a, C> {
    shell: &'a Arc<Shell<C>>,
    /// Bytes the part was counted for and has not handed on.
    part: std::cell::Cell<u64>,
    /// Bytes it handed on of those.
    handed: std::cell::Cell<u64>,
}

impl<'a, C: Send + Sync + 'static> Hand<'a, C> {
    /// For a part counted for `part` bytes; a test running work outside a
    /// worker passes 0.
    pub(crate) fn new(shell: &'a Arc<Shell<C>>, part: u64) -> Self {
        Self {
            shell,
            part: std::cell::Cell::new(part),
            handed: std::cell::Cell::new(0),
        }
    }

    /// Counts `bytes` handed to a writer until what is returned is dropped.
    pub(crate) fn hold(&self, bytes: u64) -> Counted<C> {
        let of_part = bytes.min(self.part.get());
        self.part.set(self.part.get() - of_part);
        self.handed.set(self.handed.get() + of_part);
        locked(&self.shell.state).policy.hold(bytes, of_part);
        Counted {
            shell: Arc::clone(self.shell),
            bytes,
        }
    }
}

/// Bytes of a part a writer holds, counted until this is dropped.
pub(crate) struct Counted<C: Send + Sync + 'static> {
    shell: Arc<Shell<C>>,
    bytes: u64,
}

impl<C: Send + Sync + 'static> Drop for Counted<C> {
    fn drop(&mut self) {
        if self.bytes == 0 {
            return;
        }
        let mut state = locked(&self.shell.state);
        if state.policy.release(self.bytes) {
            self.shell.wake_next(&mut state);
        }
        drop(state);
        self.shell.room.notify_all();
    }
}

fn panic_text(panic: &Box<dyn std::any::Any + Send>) -> String {
    panic
        .downcast_ref::<&str>()
        .map(|text| (*text).to_owned())
        .or_else(|| panic.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "a panic with no message".to_owned())
}

/// Ends `task` behind a guard: what the answering thread is given holds
/// its reply, or the panic that ending it met.
fn ended<C>(task: Task<C>, cut: Option<Cut>, kept: u64) -> Ended {
    let Task { work, lost, .. } = task;
    match catch_unwind(AssertUnwindSafe(|| work.end(cut))) {
        Ok(reply) => Ended {
            reply: Some(reply),
            lost,
            panic: None,
            kept,
        },
        Err(panic) => Ended {
            reply: None,
            lost,
            panic: Some(panic_text(&panic)),
            kept,
        },
    }
}

impl<C: Send + Sync + 'static> Shell<C> {
    pub(crate) fn new(
        workers: usize,
        limit: u64,
        context: C,
        around: impl Fn(&mut dyn FnMut()) + Send + Sync + 'static,
        answered: impl Fn() + Send + Sync + 'static,
    ) -> Arc<Self> {
        let workers = workers.max(1);
        Arc::new(Self {
            context,
            state: Mutex::new(State {
                policy: Policy::new(workers, limit),
                threads: Threads::Unstarted,
                jobs: (0..workers).map(|_| None).collect(),
                stopped_waiting: Vec::new(),
                unanswered: 0,
                halted: false,
                closed: false,
                idle: Vec::with_capacity(workers),
                waking: None,
            }),
            starting: Mutex::new(()),
            wake: (0..workers).map(|_| Condvar::new()).collect(),
            room: Condvar::new(),
            around: Box::new(around),
            answered: Box::new(answered),
        })
    }

    fn state(&self) -> MutexGuard<'_, State<C>> {
        locked(&self.state)
    }

    /// The stop request was made or the pool is closed: no thread is made
    /// for what would be refused anyway.
    fn stopping(&self) -> bool {
        let state = self.state();
        state.halted || state.closed
    }

    /// The bytes counted against the pool's limit: running parts, parts a
    /// writer holds and what tasks keep until it is committed.
    pub(crate) fn bytes_counted(&self) -> u64 {
        self.state().policy.bytes_counted()
    }

    /// What a test checks the pool's rules by: the policy's figures, the
    /// tasks not yet answered, and the threads made.
    #[cfg(test)]
    pub(crate) fn figures(&self) -> (super::policy::Figures, usize, usize) {
        let state = self.state();
        let threads = match &state.threads {
            Threads::Running { workers, .. } => workers.len() + 1,
            _ => 0,
        };
        (state.policy.figures(), state.unanswered, threads)
    }

    /// Makes the pool's threads if they are not made: the workers and the
    /// thread that answers. One caller makes them while any other waits.
    /// When one cannot be made, those made are ended and joined, the
    /// pool is as it was, and the failure is this caller's error.
    fn start(self: &Arc<Self>) -> Result<(), Refused> {
        let _starting: MutexGuard<'_, ()> = locked(&self.starting);
        match self.state().threads {
            Threads::Running { .. } => return Ok(()),
            Threads::Closed => return Err(Refused::Stopped),
            Threads::Unstarted => {}
        }
        let (reply, replies) = channel();
        let shell = Arc::clone(self);
        let replies = spawn("polylogue-replies".to_owned(), move || {
            for ended in replies {
                shell.answer(ended);
                (shell.answered)();
            }
        })
        .map_err(Refused::Threads)?;
        // A worker of an attempt that failed ends when it sees this set.
        let abandoned = Arc::new(Mutex::new(false));
        let mut workers = Vec::with_capacity(self.wake.len());
        for me in 0..self.wake.len() {
            let (shell, answers) = (Arc::clone(self), reply.clone());
            let abandon = Arc::clone(&abandoned);
            let worker = spawn(format!("polylogue-parse-{me}"), move || {
                let mut run = || work(me, &shell, &abandon, &answers);
                (shell.around)(&mut run);
            });
            match worker {
                Ok(worker) => workers.push(worker),
                Err(error) => {
                    // The ones made are ended and joined: the pool is as
                    // it was, and the next caller tries again.
                    *locked(&abandoned) = true;
                    {
                        // Under the lock the workers wait with, so none
                        // misses it.
                        let _state: MutexGuard<'_, State<C>> = self.state();
                        for wake in &self.wake {
                            wake.notify_all();
                        }
                    }
                    // Preserve the spawn failure while draining the partially started pool.
                    for worker in workers {
                        worker.join().ok();
                    }
                    drop(reply);
                    replies.join().ok();
                    return Err(Refused::Threads(error));
                }
            }
        }
        self.state().threads = Threads::Running {
            workers,
            replies,
            reply,
        };
        Ok(())
    }

    /// Whether a task of `kind` and `rank` would be let in now. A stop,
    /// and threads that cannot be made, are errors the caller sees: it
    /// takes a task out of its own queue only after this said yes.
    pub(crate) fn admit(self: &Arc<Self>, kind: Kind, rank: Rank) -> Result<bool, Refused> {
        if self.stopping() {
            return Err(Refused::Stopped);
        }
        self.start()?;
        let state = self.state();
        if state.halted || state.closed || state.policy.stopped() {
            return Err(Refused::Stopped);
        }
        Ok(state.policy.admits(kind, rank))
    }

    /// Hands `task` in, after [`Self::admit`] said yes: it is answered
    /// exactly once from here. When a stop came in between, it is ended
    /// as stopped at once.
    pub(crate) fn submit(self: &Arc<Self>, task: Task<C>) {
        let shape = Shape {
            kind: task.kind,
            rank: task.rank,
            bytes: task.work.bytes(),
            long: task.long,
            keeps: task.keeps,
        };
        let mut state = self.state();
        state.unanswered += 1;
        if state.halted || state.closed {
            drop(state);
            return self.end(task, Some(Cut::Stopped));
        }
        match state.policy.arrive(task, shape) {
            Ok(()) => self.wake_next(&mut state),
            Err(task) => {
                drop(state);
                self.end(task, Some(Cut::Stopped));
            }
        }
    }

    /// Gives the waiting tasks that work on `subject` this `rank`, if it
    /// goes before theirs.
    pub(crate) fn raise(&self, subject: &str, rank: Rank) {
        self.state()
            .policy
            .raise(rank, |task| task.doing.1 == subject);
    }

    /// The stop request was made: no task is let in or taken from here,
    /// and running ones end after their part. [`Self::end_tasks`] or
    /// [`Self::close`] ends the ones that wait.
    pub(crate) fn halt(&self) {
        let mut state = self.state();
        state.halted = true;
        state.jobs.clear();
        let waiting = state.policy.stop();
        state.stopped_waiting.extend(waiting);
        drop(state);
        self.room.notify_all();
    }

    /// At a stop: ends the tasks that wait, each answered as stopped, and
    /// waits until the running ones have ended after their part and every
    /// result is with its owner. A pool whose stop request was not made
    /// takes tasks again afterwards.
    pub(crate) fn end_tasks(&self) {
        let waiting = {
            let mut state = self.state();
            let mut waiting = std::mem::take(&mut state.stopped_waiting);
            waiting.extend(state.policy.stop());
            waiting
        };
        for task in waiting {
            self.end(task, Some(Cut::Stopped));
        }
        self.room.notify_all();
        let mut state = self.state();
        while state.unanswered > 0 {
            state = wait(&self.room, state);
        }
        if !state.halted && !state.closed {
            state.policy.resume();
        }
    }

    /// Ends the pool: what waits is answered as stopped, and every thread
    /// is joined.
    pub(crate) fn close(&self) {
        // A start under way is over first.
        let _starting: MutexGuard<'_, ()> = locked(&self.starting);
        let (threads, waiting) = {
            let mut state = self.state();
            state.closed = true;
            state.jobs.clear();
            let mut waiting = std::mem::take(&mut state.stopped_waiting);
            waiting.extend(state.policy.stop());
            (
                std::mem::replace(&mut state.threads, Threads::Closed),
                waiting,
            )
        };
        for task in waiting {
            self.give(ended(task, Some(Cut::Stopped), 0), &threads);
        }
        {
            let _state: MutexGuard<'_, State<C>> = self.state();
            for wake in &self.wake {
                wake.notify_all();
            }
        }
        self.room.notify_all();
        if let Threads::Running {
            workers,
            replies,
            reply,
        } = threads
        {
            // Closing must join every remaining thread even during unwinding.
            for worker in workers {
                worker.join().ok();
            }
            drop(reply);
            replies.join().ok();
        }
    }

    /// Ends `task` and gives it to the thread that answers; with none
    /// (the pool never started, or is closed) it is answered here.
    fn end(&self, task: Task<C>, cut: Option<Cut>) {
        let ended = ended(task, cut, 0);
        let reply = match &self.state().threads {
            Threads::Running { reply, .. } => Some(reply.clone()),
            _ => None,
        };
        match reply {
            Some(reply) => {
                if let Err(unsent) = reply.send(ended) {
                    self.answer(unsent.0);
                }
            }
            None => self.answer(ended),
        }
    }

    fn give(&self, ended: Ended, threads: &Threads) {
        match threads {
            Threads::Running { reply, .. } => {
                if let Err(unsent) = reply.send(ended) {
                    self.answer(unsent.0);
                }
            }
            _ => self.answer(ended),
        }
    }

    /// Runs what gives an ended task's result to its owner, behind a
    /// guard, and counts the task answered.
    fn answer(&self, ended: Ended) {
        let Ended {
            reply,
            lost,
            panic,
            kept,
        } = ended;
        let panic = panic.or_else(|| {
            let reply = reply?;
            catch_unwind(AssertUnwindSafe(reply))
                .err()
                .map(|panic| panic_text(&panic))
        });
        if let Some(panic) = panic {
            // This is the final fallback. A second panic must still release the answer slot.
            catch_unwind(AssertUnwindSafe(|| {
                super::sys::report_panic(&panic);
                lost(panic);
            }))
            .ok();
        }
        let mut state = self.state();
        state.unanswered -= 1;
        // What it kept is committed, or gone with it.
        if kept > 0 && state.policy.let_go(kept) {
            self.wake_next(&mut state);
        }
        drop(state);
        self.room.notify_all();
    }

    /// Wakes an idle worker when a task waits that a worker would be
    /// given now.
    fn wake_for_work(&self) {
        self.wake_next(&mut self.state());
    }

    fn wake_next(&self, state: &mut State<C>) {
        if state.waking.is_none()
            && !state.halted
            && !state.closed
            && state.policy.has_work()
            && let Some(worker) = state.idle.pop()
        {
            state.waking = Some(worker);
            self.wake[worker].notify_one();
        }
    }

    /// Lends an idle worker to `job` when no task waits and another
    /// worker stays free.
    pub(crate) fn lend(self: &Arc<Self>, job: Job) -> bool {
        if self.stopping() || self.start().is_err() {
            return false;
        }
        let mut state = self.state();
        if state.halted || state.closed || state.idle.is_empty() || !state.policy.lend() {
            return false;
        }
        // Keep the most recently used parser available for the next part.
        let worker = state.idle.remove(0);
        state.jobs[worker] = Some(job);
        self.wake[worker].notify_one();
        true
    }

    #[cfg(all(test, feature = "faults"))]
    pub(crate) fn idle(&self) -> bool {
        self.state().policy.idle()
    }
}

/// What a worker does with a task after one of its parts.
enum Next<C> {
    GoOn(Held<Task<C>>),
    SetAside(Held<Task<C>>, bool),
    /// The task ends, with the bytes it kept for its writer.
    End(Task<C>, Option<Cut>, u64),
}

fn work<C: Send + Sync + 'static>(
    me: usize,
    shell: &Arc<Shell<C>>,
    abandoned: &Arc<Mutex<bool>>,
    reply: &Sender<Ended>,
) {
    let mut completed = None;
    let mut cold = true;
    loop {
        let mut held = {
            let mut state = shell.state();
            // The unbounded reply can cause another submission immediately.
            // Keep the lock until we have taken work or joined the idle list.
            // Ending work itself can block and stays outside the lock.
            if let Some(answer) = completed.take()
                && let Err(unsent) = reply.send(answer)
            {
                drop(state);
                shell.answer(unsent.0);
                state = shell.state();
            }
            shell.room.notify_all();
            loop {
                if state.waking == Some(me) {
                    state.waking = None;
                }
                if *locked(abandoned) {
                    state.idle.retain(|&worker| worker != me);
                    return;
                }
                if !state.halted
                    && !state.closed
                    && let Some(job) = state.jobs[me].take()
                {
                    state.idle.retain(|&worker| worker != me);
                    drop(state);
                    // An auxiliary job owns its result. Restore the worker slot even if it panics.
                    catch_unwind(AssertUnwindSafe(job)).ok();
                    state = shell.state();
                    state.policy.returned();
                    // Return at the cold end of the idle list.
                    cold = true;
                    continue;
                }
                // A late starter must not take the task just given to
                // a warm worker that has yet to reacquire the lock.
                if !state.halted
                    && !state.closed
                    && (!cold || state.waking.is_none())
                    && let Ask::Run(held) = state.policy.ask()
                {
                    state.idle.retain(|&worker| worker != me);
                    // What this take left may be for another worker.
                    shell.wake_next(&mut state);
                    cold = false;
                    break held;
                }
                if state.closed {
                    state.idle.retain(|&worker| worker != me);
                    return;
                }
                // A worker woken for a task another took first goes back
                // as the least recently idle, so the one that ran the last
                // task stays first.
                state.idle.retain(|&worker| worker != me);
                if cold {
                    state.idle.insert(0, me);
                } else {
                    state.idle.push(me);
                }
                state = wait(&shell.wake[me], state);
                cold = true;
            }
        };
        // The task's parts. What follows a part is decided under the one
        // lock that releases its bytes, so no other worker sees room that
        // the task's next part takes.
        let ended_as = loop {
            // A task that keeps what it made is counted whole apart from
            // the parts it hands on.
            let hand = Hand::new(
                shell,
                if held.shape.keeps {
                    0
                } else {
                    held.shape.bytes
                },
            );
            let more = {
                let Task { doing, work, .. } = &mut held.task;
                catch_unwind(AssertUnwindSafe(|| {
                    let more = super::sys::during(doing, || work.part(&shell.context, &hand));
                    (more, work.bytes(), work.kept_aside())
                }))
            };
            let mut state = shell.state();
            state.policy.handed(&mut held, hand.handed.get());
            let next = match more {
                Err(panic) => {
                    let cut = Cut::Panicked(panic_text(&panic));
                    Next::End(state.policy.ended(held), Some(cut), 0)
                }
                Ok((false, ..)) => {
                    // What it kept stays counted until it is answered.
                    let (task, kept) = state.policy.ended_kept(held);
                    Next::End(task, None, kept)
                }
                Ok((true, bytes, aside)) => {
                    if state.halted || state.closed {
                        Next::End(state.policy.ended(held), Some(Cut::Stopped), 0)
                    } else {
                        match state.policy.part_ended(&mut held, bytes, aside) {
                            After::GoOn => Next::GoOn(held),
                            After::SetAside { keep } => Next::SetAside(held, keep),
                            After::Stopped => Next::End(held.task, Some(Cut::Stopped), 0),
                        }
                    }
                }
            };
            drop(state);
            match next {
                Next::GoOn(going) => held = going,
                Next::End(task, cut, kept) => {
                    // Its place is free while this worker ends it, which
                    // may wait on a writer: what can run now goes to an
                    // idle worker.
                    shell.wake_for_work();
                    break Some((task, cut, kept));
                }
                Next::SetAside(mut aside, keep) => {
                    let let_go = catch_unwind(AssertUnwindSafe(|| {
                        super::sys::give_way();
                        aside.task.work.set_aside(keep);
                    }));
                    let mut state = shell.state();
                    break match let_go {
                        Ok(()) => match state.policy.put_back(aside) {
                            Ok(()) => None,
                            // A stop that began meanwhile has taken the
                            // waiting tasks: this one is ended here.
                            Err(task) => Some((task, Some(Cut::Stopped), 0)),
                        },
                        Err(panic) => {
                            state.policy.gave_up(&aside);
                            drop(state);
                            shell.wake_for_work();
                            Some((aside.task, Some(Cut::Panicked(panic_text(&panic))), 0))
                        }
                    };
                }
            }
        };
        completed = ended_as.map(|(task, cut, kept)| ended(task, cut, kept));
    }
}
