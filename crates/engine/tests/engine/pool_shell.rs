//! The pool's shell (`src/pool/shell.rs`) run on a schedule-exploring
//! tool's threads, locks and channels in place of the standard library's:
//! the same source, with the policy it drives, compiled here against the
//! primitives below. Each test states a rule of the shell and checks it
//! over thousands of interleavings of the workers, the answering thread
//! and the threads that hand in, lend, stop and close; a failure prints
//! the schedule that replays it.
//!
//! The tool is `shuttle`. `loom` explores every interleaving, which does
//! not end for a pool of three threads and three callers with a channel
//! and four condition variables; shuttle's random and priority schedules
//! run the whole shell and find the races that need a few preemptions at
//! particular places, which is what start, stop and close have.

#[allow(dead_code)]
#[path = "../../src/pool/policy.rs"]
mod policy;
#[allow(dead_code)]
#[path = "../../src/pool/shell.rs"]
mod shell;

/// The shell's primitives, as shuttle gives them.
mod sys {
    pub(crate) use shuttle::sync::mpsc::{Sender, channel};
    pub(crate) use shuttle::sync::{Arc, Condvar, Mutex, MutexGuard};
    pub(crate) use shuttle::thread::JoinHandle;
    use std::cell::Cell;

    pub(crate) fn during(_: &(&'static str, String), part: impl FnOnce() -> bool) -> bool {
        part()
    }

    pub(crate) fn give_way() {}
    pub(crate) fn report_panic(_: &str) {}

    pub(crate) fn locked<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
        mutex
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    pub(crate) fn wait<'a, T>(condvar: &Condvar, guard: MutexGuard<'a, T>) -> MutexGuard<'a, T> {
        condvar
            .wait(guard)
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    thread_local! {
        /// The threads asked for in this execution, and which of them
        /// cannot be made: those numbered from the first up to the second.
        static SPAWNS: Cell<(usize, usize, usize)> = const { Cell::new((0, 0, 0)) };
        /// The pool's threads that run now, and the most that ran at once.
        static ALIVE: Cell<(usize, usize)> = const { Cell::new((0, 0)) };
    }

    /// From here the threads numbered `from..until`, counted from 0,
    /// cannot be made.
    pub(crate) fn fail_spawns(from: usize, until: usize) {
        SPAWNS.with(|spawns| spawns.set((0, from, until)));
        ALIVE.with(|alive| alive.set((0, 0)));
    }

    /// The pool's threads that run now, and the most that ran at once.
    pub(crate) fn alive() -> (usize, usize) {
        ALIVE.with(Cell::get)
    }

    pub(crate) fn spawn(
        name: String,
        run: impl FnOnce() + Send + 'static,
    ) -> std::io::Result<JoinHandle<()>> {
        let (asked, from, until) = SPAWNS.with(Cell::get);
        SPAWNS.with(|spawns| spawns.set((asked + 1, from, until)));
        if (from..until).contains(&asked) {
            return Err(std::io::Error::other("no thread can be made"));
        }
        ALIVE.with(|alive| {
            let (now, most) = alive.get();
            alive.set((now + 1, most.max(now + 1)));
        });
        shuttle::thread::Builder::new().name(name).spawn(move || {
            run();
            ALIVE.with(|alive| {
                let (now, most) = alive.get();
                alive.set((now - 1, most));
            });
        })
    }
}

use policy::{Kind, Rank};
use shell::{Cut, Hand, Refused, Reply, Shell, Task, Work};
use shuttle::sync::{Arc, Condvar, Mutex};
use std::sync::atomic::{AtomicUsize, Ordering};

/// Where a task panics.
#[derive(Clone, Copy, PartialEq)]
enum Panics {
    Never,
    Part,
    SetAside,
    End,
    Reply,
}

/// A task of `parts` parts that counts how it was answered.
struct Counted {
    parts: usize,
    panics: Panics,
    answers: Arc<AtomicUsize>,
    /// Counts the tasks ended as stopped.
    stopped: Arc<AtomicUsize>,
}

impl Work<()> for Counted {
    fn bytes(&self) -> u64 {
        1
    }

    fn part(&mut self, (): &(), hand: &Hand<'_, ()>) -> bool {
        assert!(self.panics != Panics::Part, "a part panics");
        // Its byte goes to a writer that is done with it at once.
        drop(hand.hold(1));
        self.parts -= 1;
        self.parts > 0
    }

    fn kept_aside(&self) -> u64 {
        1
    }

    fn set_aside(&mut self, _keep: bool) {
        assert!(self.panics != Panics::SetAside, "setting aside panics");
    }

    fn end(self: Box<Self>, cut: Option<Cut>) -> Reply {
        if matches!(cut, Some(Cut::Stopped)) {
            self.stopped.fetch_add(1, Ordering::SeqCst);
        }
        assert!(self.panics != Panics::End, "the end panics");
        let (answers, panics) = (self.answers, self.panics);
        Box::new(move || {
            answers.fetch_add(1, Ordering::SeqCst);
            assert!(panics != Panics::Reply, "the reply panics");
        })
    }
}

/// The tasks of one execution, with how often each was answered: by its
/// reply, or by its `lost`.
struct Tasks {
    answers: Vec<Arc<AtomicUsize>>,
    handed: Vec<AtomicUsize>,
    stopped: Arc<AtomicUsize>,
}

impl Tasks {
    fn new(tasks: usize) -> Arc<Self> {
        Arc::new(Self {
            answers: (0..tasks).map(|_| Arc::new(AtomicUsize::new(0))).collect(),
            handed: (0..tasks).map(|_| AtomicUsize::new(0)).collect(),
            stopped: Arc::new(AtomicUsize::new(0)),
        })
    }

    fn task(&self, id: usize) -> Task<()> {
        let panics = [
            Panics::Never,
            Panics::Part,
            Panics::Never,
            Panics::End,
            Panics::SetAside,
            Panics::Reply,
        ][id % 6];
        let lost = Arc::clone(&self.answers[id]);
        Task {
            kind: if id % 4 == 3 { Kind::Long } else { Kind::Other },
            rank: if id.is_multiple_of(2) {
                Rank::Changed
            } else {
                Rank::Parse(policy::Found::Committed(std::cmp::Reverse(Some(id as i64))))
            },
            long: false,
            // Every fifth keeps what it made until it is answered.
            keeps: id % 5 == 4,
            doing: ("script", id.to_string()),
            work: Box::new(Counted {
                parts: 1 + id % 3,
                panics,
                answers: Arc::clone(&self.answers[id]),
                stopped: Arc::clone(&self.stopped),
            }),
            lost: Box::new(move |_| {
                // A reply that panicked had counted already.
                if let Err(previous) =
                    lost.compare_exchange(0, 1, Ordering::SeqCst, Ordering::SeqCst)
                {
                    assert_eq!(previous, 1, "task answered more than once");
                }
            }),
        }
    }

    /// Hands task `id` in when the pool lets it in; the refusal otherwise.
    fn hand(&self, shell: &Arc<Shell<()>>, id: usize) -> Result<(), Refused> {
        let task = self.task(id);
        for _ in 0..50 {
            if shell.admit(task.kind, task.rank)? {
                self.handed[id].store(1, Ordering::SeqCst);
                shell.submit(task);
                return Ok(());
            }
            shuttle::thread::yield_now();
        }
        Ok(())
    }

    /// Every task handed in was answered exactly once, and no other was.
    fn check(&self, shell: &Arc<Shell<()>>) {
        for (id, answers) in self.answers.iter().enumerate() {
            assert_eq!(
                answers.load(Ordering::SeqCst),
                self.handed[id].load(Ordering::SeqCst),
                "task {id} was handed in {} times and answered {} times",
                self.handed[id].load(Ordering::SeqCst),
                answers.load(Ordering::SeqCst),
            );
        }
        let (figures, unanswered, threads) = shell.figures();
        assert_eq!(
            (unanswered, threads, figures.running, figures.waiting),
            (0, 0, 0, 0),
            "the closed pool still holds something: {figures:?}"
        );
        assert_eq!(
            (figures.in_flight, figures.kept, figures.aside),
            (0, 0, 0),
            "bytes stay counted with every task answered: {figures:?}"
        );
        let (alive, most) = sys::alive();
        assert_eq!(alive, 0, "a thread of the pool outlived its close");
        assert!(most <= 3, "{most} threads ran at once in a pool of three");
    }
}

fn shell(workers: usize) -> Arc<Shell<()>> {
    sys::fail_spawns(0, 0);
    Shell::new(workers, 2, (), |run: &mut dyn FnMut()| run(), || {})
}

/// How many tasks were answered, with what tells of each.
type Answered = Arc<(Mutex<usize>, Condvar)>;

/// A pool that counts the tasks answered, for a test that waits for them
/// without a stop.
fn counting_shell(workers: usize) -> (Arc<Shell<()>>, Answered) {
    sys::fail_spawns(0, 0);
    let answered = Arc::new((Mutex::new(0), Condvar::new()));
    let count = Arc::clone(&answered);
    let shell = Shell::new(
        workers,
        2,
        (),
        |run: &mut dyn FnMut()| run(),
        move || {
            *count.0.lock().unwrap() += 1;
            count.1.notify_all();
        },
    );
    (shell, answered)
}

/// Runs `execution` over random schedules and over schedules that
/// preempt at a few places chosen at random.
fn explore(execution: impl Fn() + Send + Sync + Clone + 'static) {
    shuttle::check_random(execution.clone(), 3_000);
    shuttle::check_pct(execution, 3_000, 3);
}

/// Tasks handed in from two threads while a third makes the stop request:
/// every task handed in is answered exactly once, whether it ran, panicked
/// in a part, in being set aside, in its end or in its reply, waited at
/// the stop or arrived after it; after the stop the callers are refused
/// with an error; and the close joins every thread.
#[test]
fn every_task_handed_in_is_answered_once_whatever_a_stop_does() {
    explore(|| {
        let shell = shell(2);
        let tasks = Tasks::new(8);
        let callers: Vec<_> = (0..2)
            .map(|caller| {
                let (shell, tasks) = (Arc::clone(&shell), Arc::clone(&tasks));
                shuttle::thread::spawn(move || {
                    let mut refused = false;
                    for id in (caller..8).step_by(2) {
                        match tasks.hand(&shell, id) {
                            Ok(()) => assert!(!refused, "a task was let in after a refusal"),
                            Err(Refused::Stopped) => refused = true,
                            Err(Refused::Threads(error)) => panic!("{error}"),
                        }
                    }
                })
            })
            .collect();
        let stopper = {
            let shell = Arc::clone(&shell);
            shuttle::thread::spawn(move || {
                shell.halt();
                assert!(matches!(
                    shell.admit(Kind::Other, Rank::Changed),
                    Err(Refused::Stopped)
                ));
            })
        };
        for caller in callers {
            caller.join().unwrap();
        }
        stopper.join().unwrap();
        shell.end_tasks();
        shell.close();
        tasks.check(&shell);
    });
}

/// Without a stop, every task handed in runs to its end and is answered
/// once: none is left waiting with idle workers, and none is cut short.
#[test]
fn every_task_runs_when_nothing_stops() {
    explore(|| {
        let (shell, answered) = counting_shell(2);
        let tasks = Tasks::new(6);
        let callers: Vec<_> = (0..2)
            .map(|caller| {
                let (shell, tasks) = (Arc::clone(&shell), Arc::clone(&tasks));
                shuttle::thread::spawn(move || {
                    for id in (caller..6).step_by(2) {
                        tasks.hand(&shell, id).unwrap();
                    }
                })
            })
            .collect();
        for caller in callers {
            caller.join().unwrap();
        }
        let handed: usize = tasks
            .handed
            .iter()
            .map(|handed| handed.load(Ordering::SeqCst))
            .sum();
        {
            let mut count = answered.0.lock().unwrap();
            while *count < handed {
                count = answered.1.wait(count).unwrap();
            }
        }
        assert_eq!(tasks.stopped.load(Ordering::SeqCst), 0, "a task was cut");
        shell.end_tasks();
        // The pool takes tasks again after its tasks have ended.
        assert!(shell.admit(Kind::Other, Rank::Changed).unwrap());
        shell.close();
        tasks.check(&shell);
    });
}

/// One of the pool's threads cannot be made, at the first attempt of
/// whichever caller comes first: that caller is told so, no thread of the
/// attempt is left, no task is queued without threads, and the next
/// attempt makes them. Two callers race to be the first.
#[test]
fn threads_that_cannot_be_made_are_an_error_and_the_next_caller_makes_them() {
    for failing in 0..3 {
        explore(move || {
            let shell = shell(2);
            sys::fail_spawns(failing, failing + 1);
            let tasks = Tasks::new(4);
            let failures = Arc::new(AtomicUsize::new(0));
            let callers: Vec<_> = (0..2)
                .map(|caller| {
                    let (shell, tasks) = (Arc::clone(&shell), Arc::clone(&tasks));
                    let failures = Arc::clone(&failures);
                    shuttle::thread::spawn(move || {
                        for id in (caller..4).step_by(2) {
                            while let Err(refused) = tasks.hand(&shell, id) {
                                assert!(matches!(refused, Refused::Threads(_)));
                                failures.fetch_add(1, Ordering::SeqCst);
                                assert_eq!(
                                    tasks.handed[id].load(Ordering::SeqCst),
                                    0,
                                    "a task was taken while the threads could not be made"
                                );
                            }
                        }
                    })
                })
                .collect();
            for caller in callers {
                caller.join().unwrap();
            }
            assert_eq!(
                failures.load(Ordering::SeqCst),
                1,
                "one attempt failed and one caller was told"
            );
            assert_eq!(shell.figures().2, 3, "the pool has its three threads");
            shell.end_tasks();
            shell.close();
            for id in 0..4 {
                assert_eq!(tasks.handed[id].load(Ordering::SeqCst), 1);
            }
            tasks.check(&shell);
        });
    }
}

/// What a lent worker runs: it counts its run, and its drop.
struct Lent(Arc<AtomicUsize>, Arc<AtomicUsize>);

impl Drop for Lent {
    fn drop(&mut self) {
        self.1.fetch_add(1, Ordering::SeqCst);
    }
}

/// A lender, a caller handing tasks in and the close, all while the
/// threads are being made: nothing waits for ever, every task handed in
/// is answered once, a job the pool accepted is run or let go exactly
/// once, and after the close nothing is taken.
#[test]
fn lending_handing_in_and_closing_race_the_start() {
    explore(|| {
        let shell = shell(2);
        let tasks = Tasks::new(4);
        let (ran, dropped, accepted) = (
            Arc::new(AtomicUsize::new(0)),
            Arc::new(AtomicUsize::new(0)),
            Arc::new(AtomicUsize::new(0)),
        );
        let lender = {
            let shell = Arc::clone(&shell);
            let (ran, dropped, accepted) = (
                Arc::clone(&ran),
                Arc::clone(&dropped),
                Arc::clone(&accepted),
            );
            shuttle::thread::spawn(move || {
                for _ in 0..3 {
                    let lent = Lent(Arc::clone(&ran), Arc::clone(&dropped));
                    if shell.lend(Box::new(move || {
                        lent.0.fetch_add(1, Ordering::SeqCst);
                    })) {
                        accepted.fetch_add(1, Ordering::SeqCst);
                    }
                    shuttle::thread::yield_now();
                }
            })
        };
        let caller = {
            let (shell, tasks) = (Arc::clone(&shell), Arc::clone(&tasks));
            shuttle::thread::spawn(move || {
                for id in 0..4 {
                    if tasks.hand(&shell, id).is_err() {
                        break;
                    }
                }
            })
        };
        let closer = {
            let shell = Arc::clone(&shell);
            shuttle::thread::spawn(move || shell.close())
        };
        lender.join().unwrap();
        caller.join().unwrap();
        closer.join().unwrap();
        assert!(matches!(
            shell.admit(Kind::Other, Rank::Changed),
            Err(Refused::Stopped)
        ));
        assert!(!shell.lend(Box::new(|| {})));
        tasks.check(&shell);
        // Each job was dropped once, run or not; none ran twice.
        assert_eq!(dropped.load(Ordering::SeqCst), 3);
        assert!(ran.load(Ordering::SeqCst) <= accepted.load(Ordering::SeqCst));
    });
}

/// A task of one part whose end waits until `ran` is set, as an end that
/// waits on a writer does.
struct EndsAfter(Arc<(Mutex<bool>, Condvar)>);

impl Work<()> for EndsAfter {
    fn bytes(&self) -> u64 {
        1
    }

    fn part(&mut self, (): &(), _: &Hand<'_, ()>) -> bool {
        false
    }

    fn end(self: Box<Self>, _: Option<Cut>) -> Reply {
        let mut ran = self.0.0.lock().unwrap();
        while !*ran {
            ran = self.0.1.wait(ran).unwrap();
        }
        Box::new(|| {})
    }
}

/// A task of one part that sets `ran`.
struct Sets(Arc<(Mutex<bool>, Condvar)>);

impl Work<()> for Sets {
    fn bytes(&self) -> u64 {
        1
    }

    fn part(&mut self, (): &(), _: &Hand<'_, ()>) -> bool {
        *self.0.0.lock().unwrap() = true;
        self.0.1.notify_all();
        false
    }

    fn end(self: Box<Self>, _: Option<Cut>) -> Reply {
        Box::new(|| {})
    }
}

/// Two long tasks on two workers, where one long task runs at a time. The
/// first has ended its part and its worker is ending it, which waits; its
/// place is free, so the second is given to the idle worker then, not
/// when the first worker is done. Here the first's end waits for the
/// second to run: a pool that left the second waiting would never end.
#[test]
fn a_task_that_can_run_goes_to_an_idle_worker_while_another_is_being_ended() {
    explore(|| {
        let (shell, answered) = counting_shell(2);
        let ran = Arc::new((Mutex::new(false), Condvar::new()));
        let long = |n: u64, work: Box<dyn Work<()>>| Task {
            kind: Kind::Long,
            rank: Rank::New(n),
            long: false,
            keeps: false,
            doing: ("long", n.to_string()),
            work,
            lost: Box::new(|_| {}),
        };
        for task in [
            long(0, Box::new(EndsAfter(Arc::clone(&ran)))),
            long(1, Box::new(Sets(Arc::clone(&ran)))),
        ] {
            assert!(shell.admit(task.kind, task.rank).unwrap());
            shell.submit(task);
        }
        let mut count = answered.0.lock().unwrap();
        while *count < 2 {
            count = answered.1.wait(count).unwrap();
        }
        drop(count);
        shell.close();
    });
}

/// A pool whose stop request was made before it started makes no thread:
/// handing in and lending are refused without one.
#[test]
fn a_pool_stopped_before_it_started_makes_no_thread() {
    explore(|| {
        let shell = shell(3);
        shell.halt();
        let lender = {
            let shell = Arc::clone(&shell);
            shuttle::thread::spawn(move || shell.lend(Box::new(|| {})))
        };
        assert!(matches!(
            shell.admit(Kind::Other, Rank::Changed),
            Err(Refused::Stopped)
        ));
        assert!(!lender.join().unwrap());
        assert_eq!(sys::alive(), (0, 0), "threads were made for a stopped pool");
        shell.close();
    });
}
