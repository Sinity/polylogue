//! The policy's rules, checked over schedules: every sequence of events
//! of a set length for small mixes of tasks, and long seeded random
//! sequences, for one to four workers. A schedule is a sequence of
//! events given to [`Policy`]; nothing here has a thread.

use super::policy::{After, Ask, Found, Held, Kind, Policy, Rank, Shape, Turn, Wait};
use std::cmp::Reverse;

fn turn(at: u64) -> Found {
    Found::Listed(Turn { at, early: false })
}

/// A kind of task a schedule may bring.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Spec {
    /// A file written now.
    Changed,
    /// A chain the archive just committed, of three parts.
    Live,
    /// A chain the walk found, of four parts.
    Walked,
    /// A document larger than a part that the walk found: one long part.
    WalkedDocument,
    /// A file never read, stored in three ranges.
    New,
    /// A compressed rollout never read: one long part.
    Rollout,
    /// An export: a scan that cannot be interrupted, then two deliveries.
    /// It keeps its scan and is not set aside.
    Export,
    /// A chain the walk found that is parsed again, in three parts whose
    /// rows it keeps until its end: two, three or four bytes long, the
    /// last longer than the limit.
    Reparse,
}

/// The bytes a writer may hold beside the running parts, and the bytes
/// the tasks that keep what they made may hold, in the model.
const LIMIT: u64 = 3;

const SPECS: [Spec; 8] = [
    Spec::Changed,
    Spec::Live,
    Spec::Walked,
    Spec::WalkedDocument,
    Spec::New,
    Spec::Rollout,
    Spec::Export,
    Spec::Reparse,
];

impl Spec {
    /// What a task of this kind keeps between two parts after `done` of
    /// them: a parse that extends the index's rows keeps the rows it
    /// settled, one byte for each part read.
    fn kept_aside(self, done: u32) -> u64 {
        match self {
            Self::Live | Self::Walked => u64::from(done),
            _ => 0,
        }
    }

    fn parts(self) -> u32 {
        match self {
            Self::Changed | Self::WalkedDocument | Self::Rollout => 1,
            Self::Live | Self::New | Self::Export | Self::Reparse => 3,
            Self::Walked => 4,
        }
    }

    /// The shape the engine gives such a task, the `n`th to arrive.
    fn shape(self, n: u64) -> Shape {
        let parse = |listed| {
            Rank::Parse(if listed {
                turn(n)
            } else {
                Found::Committed(Reverse(Some(n as i64)))
            })
        };
        let (kind, rank, long) = match self {
            Self::Changed => (Kind::Other, Rank::Changed, false),
            Self::Live => (Kind::of_parse(false, false, false), parse(false), false),
            Self::Walked => (Kind::of_parse(false, true, false), parse(true), false),
            Self::WalkedDocument => (Kind::of_parse(false, true, true), parse(true), true),
            Self::New => (Kind::Long, Rank::New(n), false),
            Self::Rollout => (Kind::Long, Rank::New(n), true),
            Self::Export => (Kind::of_parse(true, false, false), parse(false), true),
            Self::Reparse => (Kind::of_parse(false, true, false), parse(true), true),
        };
        Shape {
            kind,
            rank,
            bytes: match self {
                // A document longer than the limit.
                Self::WalkedDocument => LIMIT + 1,
                // A task that keeps what it made counts its whole length.
                Self::Reparse => 2 + n % 3,
                _ => 1,
            },
            long,
            keeps: matches!(self, Self::Export | Self::Reparse),
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum Event {
    Arrive(Spec),
    /// A free worker asks for work.
    Ask,
    /// The `n`th task a worker holds hands its part to the writer before
    /// the part ends.
    Hand(usize),
    /// The part of the `n`th task a worker holds ends.
    PartEnds(usize),
    /// The writer is done with a part it held.
    Commit,
}

/// What a schedule did, kept to be printed when a rule is broken.
#[allow(dead_code, reason = "printed through Debug when a rule is broken")]
#[derive(Clone, Copy, Debug)]
enum Logged {
    Arrive(usize, Spec),
    Run(usize, Spec),
    Hand(usize),
    End(usize),
    GoOn(usize),
    SetAside(usize),
    /// Set aside, letting go of what it would keep.
    LetGo(usize),
    Commit,
}

/// A task of the model.
#[derive(Clone)]
struct Task {
    id: usize,
    spec: Spec,
    parts_left: u32,
    /// Bytes its running part has handed to the writer.
    handed: u64,
}

/// What is known of a task that waits and could run.
#[derive(Clone, Copy, Default)]
struct Waited {
    /// How many tasks had waited longer when it was first passed.
    older: Option<usize>,
    /// Parts of other tasks begun since it could run.
    parts: u32,
    /// A bit for each of the last five choices, set for a lower rank.
    lower: u8,
}

#[derive(Clone)]
struct Model {
    workers: usize,
    policy: Policy<Task>,
    held: Vec<Held<Task>>,
    /// What the writer holds, in the order it was handed over: the bytes
    /// of each part, and of each task that kept what it made (true).
    writer: std::collections::VecDeque<(bool, u64)>,
    arrived: usize,
    /// By task id: what passed it while it waited.
    waited: Vec<Option<Waited>>,
    ranks: Vec<Rank>,
    done: Vec<bool>,
    /// By task id: what a task set aside keeps while it waits.
    aside: std::collections::HashMap<usize, u64>,
    log: Vec<Logged>,
}

impl Model {
    fn new(workers: usize) -> Self {
        Self {
            workers,
            policy: Policy::new(workers, LIMIT),
            held: Vec::new(),
            writer: std::collections::VecDeque::new(),
            arrived: 0,
            waited: Vec::new(),
            ranks: Vec::new(),
            done: Vec::new(),
            aside: std::collections::HashMap::new(),
            log: Vec::new(),
        }
    }

    fn fail(&self, what: &str) -> ! {
        panic!(
            "{what}\n{} workers, schedule:\n{}",
            self.workers,
            self.log
                .iter()
                .map(|logged| format!("{logged:?}"))
                .collect::<Vec<_>>()
                .join("\n")
        );
    }

    /// The ids of the waiting tasks, the longest-waiting first, with
    /// whether the policy could run each now.
    fn waiting(&self) -> Vec<(usize, bool)> {
        self.policy.waiting_ids(|task: &Task| task.id)
    }

    /// A part of task `id` was begun: every other waiting task that could
    /// run has seen one more.
    fn begun(&mut self, id: usize, waiting: &[(usize, bool)]) {
        let mut older = [0; 2];
        for (other, runs) in waiting {
            let history = matches!(self.ranks[*other], Rank::Parse(Found::Listed(_)));
            let position = older[usize::from(history)];
            older[usize::from(history)] += 1;
            if *other == id {
                continue;
            }
            if !runs {
                // It could not be taken now (no place of its kind, or as
                // many tasks begun as may be): the count is of the parts
                // begun while it could.
                self.waited[*other] = None;
                continue;
            }
            let waited = self.waited[*other].get_or_insert_with(Waited::default);
            let position = *waited.older.get_or_insert(position);
            waited.parts += 1;
            let passed = self.ranks[id] > self.ranks[*other];
            waited.lower = ((waited.lower << 1) | u8::from(passed)) & 0b11111;
            let (parts, lower) = (waited.parts, waited.lower);
            // The chosen part itself must be within the bound.
            if parts >= 5 * (position as u32 + 1) {
                self.fail(&format!(
                    "task {other} has waited through {parts} parts of other tasks, with {position} tasks waiting longer"
                ));
            }
            if self.ranks[*other] == Rank::Changed && (lower & 3 == 3 || lower.count_ones() > 2) {
                self.fail(&format!(
                    "lower ranks passed changed file {other} on consecutive turns or more than twice in five"
                ));
            }
        }
    }

    fn check(&mut self) {
        let figures = self.policy.figures();
        if self.workers >= 2 && figures.running_long > self.workers - 1 {
            self.fail(&format!(
                "all {} workers run parts that cannot be interrupted",
                self.workers
            ));
        }
        if figures.running > self.workers {
            self.fail("more tasks run than there are workers");
        }
        // Files written now apart, at most twice as many tasks as workers
        // are begun and not ended.
        let begun = self
            .held
            .iter()
            .filter(|held| held.shape.rank != Rank::Changed)
            .count()
            + self
                .policy
                .begun_waiting(|shape| shape.rank != Rank::Changed);
        if begun > self.workers * super::policy::BEGUN_PER_WORKER {
            self.fail(&format!("{begun} tasks are begun and not ended"));
        }
        // What tasks set aside keep while they wait is counted, and is
        // within the limit or one task's: a task that would keep more lets
        // go of it.
        let (aside, keeping) = (self.aside.values().sum::<u64>(), self.aside.len());
        if figures.aside != aside {
            self.fail(&format!(
                "{} bytes are counted as kept aside and {aside} are kept",
                figures.aside
            ));
        }
        if aside > LIMIT && keeping > 1 {
            self.fail(&format!(
                "{aside} bytes are kept aside by {keeping} tasks, over the limit of {LIMIT}"
            ));
        }
        // What is counted is what running tasks and the writer hold, each
        // byte once: a part handed to the writer is the writer's, and a
        // task that waits or is set aside holds nothing. Each of the two
        // sums is within the limit, or is one holder alone.
        for keeps in [false, true] {
            let (sum, holders) = self
                .held
                .iter()
                .filter(|held| held.shape.keeps == keeps)
                .map(|held| held.shape.bytes - held.task.handed)
                .chain(
                    self.writer
                        .iter()
                        .filter(|(kept, _)| *kept == keeps)
                        .map(|(_, bytes)| *bytes),
                )
                .filter(|bytes| *bytes > 0)
                .fold((0u64, 0usize), |(sum, holders), bytes| {
                    (sum + bytes, holders + 1)
                });
            let counted = if keeps {
                figures.kept
            } else {
                figures.in_flight
            };
            if counted != sum {
                self.fail(&format!(
                    "{counted} bytes are counted and {sum} are held (kept: {keeps})"
                ));
            }
            if sum > LIMIT && holders > 1 {
                self.fail(&format!(
                    "{sum} bytes are held by {holders} holders, over the limit of {LIMIT} (kept: {keeps})"
                ));
            }
        }
    }

    fn apply(&mut self, event: Event) {
        match event {
            Event::Arrive(spec) => {
                let shape = spec.shape(self.arrived as u64);
                if !self.policy.admits(shape.kind, shape.rank) {
                    return;
                }
                let id = self.arrived;
                self.arrived += 1;
                self.waited.push(None);
                self.ranks.push(shape.rank);
                self.done.push(false);
                self.log.push(Logged::Arrive(id, spec));
                let task = Task {
                    id,
                    spec,
                    parts_left: spec.parts(),
                    handed: 0,
                };
                assert!(self.policy.arrive(task, shape).is_ok());
            }
            Event::Ask => {
                if self.held.len() >= self.workers {
                    return;
                }
                // Taking a task can fill the last place or use the last
                // byte. Check who could have gone before taking it.
                let waiting = self.waiting();
                match self.policy.ask() {
                    Ask::Run(held) => {
                        let id = held.task.id;
                        self.log.push(Logged::Run(id, held.task.spec));
                        self.waited[id] = None;
                        self.aside.remove(&id);
                        self.begun(id, &waiting);
                        self.held.push(held);
                    }
                    Ask::Wait(why) => {
                        // A task that waits with nothing running and
                        // nothing with the writer must be given out.
                        if why != Wait::Nothing && self.held.is_empty() && self.writer.is_empty() {
                            self.fail(&format!("a free pool makes a task wait: {why:?}"));
                        }
                    }
                }
            }
            Event::Hand(n) => {
                if self.held.is_empty() {
                    return;
                }
                let n = n % self.held.len();
                let held = &mut self.held[n];
                if held.shape.keeps || held.task.handed > 0 {
                    return;
                }
                let bytes = held.shape.bytes;
                held.task.handed = bytes;
                self.log.push(Logged::Hand(held.task.id));
                self.policy.hold(bytes, bytes);
                self.writer.push_back((false, bytes));
            }
            Event::PartEnds(n) => {
                if self.held.is_empty() {
                    return;
                }
                let n = n % self.held.len();
                let mut held = self.held.swap_remove(n);
                let id = held.task.id;
                held.task.parts_left -= 1;
                let (keeps, bytes) = (held.shape.keeps, held.shape.bytes);
                if !keeps && held.task.handed == 0 {
                    // The part goes to the writer.
                    self.policy.hold(bytes, bytes);
                    self.writer.push_back((false, bytes));
                    held.task.handed = bytes;
                }
                let handed = std::mem::take(&mut held.task.handed);
                self.policy.handed(&mut held, handed);
                if held.task.parts_left == 0 {
                    self.log.push(Logged::End(id));
                    self.done[id] = true;
                    if keeps {
                        // What it made goes to the writer whole.
                        let (_, kept) = self.policy.ended_kept(held);
                        self.writer.push_back((true, kept));
                    } else {
                        self.policy.ended(held);
                    }
                } else {
                    let spec = held.task.spec;
                    let kept = spec.kept_aside(spec.parts() - held.task.parts_left);
                    let choice = !keeps && self.held.len() + 1 == self.workers;
                    let waiting = choice.then(|| self.waiting());
                    match self.policy.part_ended(&mut held, bytes, kept) {
                        After::GoOn => {
                            self.log.push(Logged::GoOn(id));
                            if let Some(waiting) = waiting {
                                self.begun(id, &waiting);
                            }
                            self.held.push(held);
                        }
                        After::SetAside { keep } => {
                            self.log.push(if keep {
                                Logged::SetAside(id)
                            } else {
                                Logged::LetGo(id)
                            });
                            if keeps {
                                self.fail("a task that keeps what it made was set aside");
                            }
                            if keep && kept > 0 {
                                self.aside.insert(id, kept);
                            }
                            assert!(self.policy.put_back(held).is_ok());
                        }
                        After::Stopped => self.fail("stopped without a stop"),
                    }
                }
            }
            Event::Commit => {
                if let Some((kept, bytes)) = self.writer.pop_front() {
                    if kept {
                        self.policy.let_go(bytes);
                    } else {
                        self.policy.release(bytes);
                    }
                    self.log.push(Logged::Commit);
                }
            }
        }
        self.check();
        // A free worker asks at once, as the pool's workers do.
        if !matches!(event, Event::Ask) {
            for _ in self.held.len()..self.workers {
                let before = self.held.len();
                self.apply(Event::Ask);
                if self.held.len() == before {
                    break;
                }
            }
        }
    }

    /// With nothing more arriving, every task is run to its end.
    fn drain(&mut self) {
        let mut steps = 0;
        while self.done.iter().any(|done| !done) {
            steps += 1;
            if steps > 10_000 {
                self.fail("the tasks let in are not all run");
            }
            for _ in self.held.len()..self.workers {
                self.apply(Event::Ask);
            }
            if self.held.is_empty() {
                if self.writer.is_empty() {
                    self.fail("tasks wait and none is given out");
                }
                self.apply(Event::Commit);
            } else {
                self.apply(Event::PartEnds(steps));
                self.apply(Event::Commit);
            }
        }
    }
}

/// A small deterministic generator: the same numbers on every run.
struct Seeded(u64);

impl Seeded {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % n as u64) as usize
    }
}

fn random_event(random: &mut Seeded, arrivals: usize) -> Event {
    match random.below(10) {
        0..=3 if arrivals > 0 => {
            // Files written now arrive more often than anything else.
            let spec = match random.below(12) {
                0..=4 => Spec::Changed,
                n => SPECS[1 + n % 7],
            };
            Event::Arrive(spec)
        }
        4 | 5 => Event::Ask,
        6 => Event::Hand(random.below(8)),
        7 | 8 => Event::PartEnds(random.below(8)),
        _ => Event::Commit,
    }
}

/// Every sequence of `depth` events in which the tasks arriving are of
/// exactly the kinds in `specs`, each at least once, for `workers`.
/// Enumerating each set of kinds exactly once visits each sequence once:
/// a sequence over a pair that uses only one of its kinds belongs to that
/// kind alone.
fn every_schedule(workers: usize, specs: &[Spec], depth: usize) {
    // A hand-over before a part's end is left to the random schedules: one
    // more event here makes the enumeration two and a half times longer.
    let mut events = vec![
        (Event::Ask, 0u32),
        (Event::PartEnds(0), 0),
        (Event::PartEnds(1), 0),
        (Event::Commit, 0),
    ];
    events.extend(
        specs
            .iter()
            .enumerate()
            .map(|(at, spec)| (Event::Arrive(*spec), 1 << at)),
    );
    let all = (1u32 << specs.len()) - 1;
    // Depth first: the sequences that share a prefix share the model it
    // left, so each prefix is applied once.
    fn extend(model: &Model, events: &[(Event, u32)], all: u32, seen: u32, depth: usize) {
        for (event, kind) in events {
            let seen = seen | kind;
            // The kinds not yet arrived must still fit in what is left.
            if ((all & !seen).count_ones() as usize) > depth - 1 {
                continue;
            }
            let mut next = model.clone();
            next.apply(*event);
            if depth == 1 {
                next.drain();
            } else {
                extend(&next, events, all, seen, depth - 1);
            }
        }
    }
    extend(&Model::new(workers), &events, all, 0, depth);
}

/// The reservation, the bound on waiting and the changed file's place
/// hold on every sequence of six events with tasks of at most two kinds,
/// and every task let in is run, for one to four workers. Each set of
/// kinds (none, one, or a pair) is enumerated once; `half` splits them by
/// the first kind's position.
fn every_short_schedule_keeps_the_rules(workers: usize, half: usize) {
    if half == 0 {
        every_schedule(workers, &[], 6);
    }
    for (at, first) in SPECS.iter().enumerate() {
        if at % 2 != half {
            continue;
        }
        every_schedule(workers, &[*first], 6);
        for second in &SPECS[at + 1..] {
            every_schedule(workers, &[*first, *second], 6);
        }
    }
}

/// One test for each number of workers and each half of the pairs, so
/// that each ends well within a test's time on a busy host.
macro_rules! short_schedules {
    ($($name:ident: $workers:expr, $half:expr;)*) => {
        $(
            #[test]
            fn $name() {
                every_short_schedule_keeps_the_rules($workers, $half);
            }
        )*
    };
}

short_schedules! {
    every_short_schedule_keeps_the_rules_with_one_worker_a: 1, 0;
    every_short_schedule_keeps_the_rules_with_one_worker_b: 1, 1;
    every_short_schedule_keeps_the_rules_with_two_workers_a: 2, 0;
    every_short_schedule_keeps_the_rules_with_two_workers_b: 2, 1;
    every_short_schedule_keeps_the_rules_with_three_workers_a: 3, 0;
    every_short_schedule_keeps_the_rules_with_three_workers_b: 3, 1;
    every_short_schedule_keeps_the_rules_with_four_workers_a: 4, 0;
    every_short_schedule_keeps_the_rules_with_four_workers_b: 4, 1;
}

/// The same rules on long random schedules: four thousand events each,
/// with files written now arriving throughout, a hundred schedules for
/// each number of workers.
#[test]
fn long_random_schedules_keep_the_rules() {
    for workers in 1..=4 {
        for seed in 1..=100u64 {
            let mut random = Seeded(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
            let mut model = Model::new(workers);
            for _ in 0..4_000 {
                let event = random_event(&mut random, 1);
                model.apply(event);
            }
            model.drain();
        }
    }
}

/// Keep every queue populated, even the one with absolute priority.
/// Large documents use a different worker reservation from ordinary
/// history, but wait their turn with it. Measure from arrival or return.
#[test]
fn continuous_foreground_bounds_history_and_every_other_wait() {
    let mut policy = Policy::new(1, LIMIT);
    let shapes = [
        Spec::New.shape(0),
        Spec::Live.shape(1),
        Shape {
            rank: Rank::Parse(Found::Wanted(2)),
            ..Spec::Live.shape(2)
        },
        Spec::Changed.shape(3),
        Spec::Walked.shape(4),
        Spec::WalkedDocument.shape(5),
    ];
    for (id, shape) in shapes.into_iter().enumerate() {
        assert!(policy.admits(shape.kind, shape.rank));
        policy.arrive(id, shape).unwrap();
    }
    let mut last = [0; 6];
    let mut longest = [0; 6];
    let mut history = 0;
    let mut gap = 0;
    let mut trace = Vec::new();
    for part in 1..=500 {
        let Ask::Run(held) = policy.ask() else {
            panic!("a free worker could take any task");
        };
        let id = policy.ended(held);
        trace.push(id);
        if id >= 4 {
            gap = gap.max(part - history);
            history = part;
        }
        longest[id] = longest[id].max(part - last[id]);
        last[id] = part;
        let shape = shapes[id];
        assert!(policy.admits(shape.kind, shape.rank));
        policy.arrive(id, shape).unwrap();
    }
    eprintln!("500 dispatches, longest history gap {gap}, longest waits by task {longest:?}");
    assert!(gap <= 5 && 500 - history < 5);
    // With both queues continuously eligible, count actual choices and
    // verify FIFO across the two different history reservations.
    let (cycles, remainder) = trace.as_chunks::<5>();
    assert!(remainder.is_empty());
    for (cycle, choices) in cycles.iter().enumerate() {
        assert!(choices[..4].iter().all(|id| *id < 4), "{choices:?}");
        assert_eq!(choices[4], 4 + cycle % 2, "{choices:?}");
    }
    // Stop supplying foreground work. History gets every free turn,
    // including the ones that were spent on foreground work above.
    let mut drained = 0;
    let mut history_only = 0;
    for _ in 0..20 {
        let Ask::Run(held) = policy.ask() else {
            panic!("work still available")
        };
        let id = policy.ended(held);
        if id < 4 {
            drained += 1;
        } else {
            policy.arrive(id, shapes[id]).unwrap();
            if drained == 4 {
                history_only += 1;
            }
        }
    }
    assert!(history_only >= 15);
    for (id, wait) in longest.into_iter().enumerate() {
        let bound = if id >= 4 { 10 } else { 20 };
        assert!(wait <= bound && 500 - last[id] < bound, "{id}: {wait}");
    }
}

/// The newest listed files are in the pool first, and a person opens those.
#[test]
fn history_a_reader_asks_for_goes_before_what_was_there() {
    let mut policy = Policy::new(1, LIMIT);
    for id in 0..3 {
        policy.arrive(id, Spec::Live.shape(id)).unwrap();
    }
    policy.arrive(3, Spec::Walked.shape(3)).unwrap();
    policy.raise(Rank::Parse(Found::Wanted(1)), |task| *task == 3);
    let Ask::Run(held) = policy.ask() else {
        panic!("a free worker could take any task");
    };
    assert_eq!(held.task, 3);
    policy.ended(held);
    // A rank that goes after its own changes nothing.
    policy.raise(Spec::Walked.shape(9).rank, |_| true);
    assert_eq!(
        policy.waiting_ids(|id| *id),
        [(0, true), (1, true), (2, true)]
    );
}

#[test]
fn a_foreground_chain_yields_to_history_within_five_parts() {
    let mut policy = Policy::new(1, LIMIT);
    policy.arrive(0, Spec::Live.shape(0)).unwrap();
    let Ask::Run(mut chain) = policy.ask() else {
        panic!("no foreground task");
    };
    policy.arrive(1, Spec::Walked.shape(1)).unwrap();
    for _ in 1..=5 {
        match policy.part_ended(&mut chain, 1, 0) {
            After::GoOn => continue,
            After::SetAside { .. } => {
                policy.put_back(chain).unwrap();
                let Ask::Run(next) = policy.ask() else {
                    panic!("no task after yielding");
                };
                assert_eq!(next.task, 1);
                return;
            }
            After::Stopped => panic!("stopped without a stop"),
        }
    }
    panic!("five more foreground parts passed history");
}

/// Of two waiting tasks of one rank the one begun is taken first: a chain
/// that was begun is finished before another of its rank is begun.
#[test]
fn of_two_tasks_of_one_rank_the_one_begun_goes_first() {
    let mut policy: Policy<u8> = Policy::new(1, 1);
    let shape = Shape {
        kind: Kind::Other,
        rank: Rank::Parse(turn(5)),
        bytes: 1,
        long: false,
        keeps: false,
    };
    assert!(policy.arrive(0, shape).is_ok());
    let Ask::Run(mut begun) = policy.ask() else {
        panic!("a free pool makes a task wait");
    };
    assert!(policy.arrive(1, shape).is_ok());
    // Its next part does not fit beside what a writer holds: it is set
    // aside, behind the task that arrived meanwhile.
    policy.hold(1, 0);
    assert_eq!(
        policy.part_ended(&mut begun, 1, 0),
        After::SetAside { keep: true }
    );
    assert!(policy.put_back(begun).is_ok());
    policy.release(1);
    let Ask::Run(next) = policy.ask() else {
        panic!("room came and no task was given");
    };
    assert_eq!(next.task, 0, "the task not begun was taken first");
}

/// A chain to be parsed again that waits for room, the bytes of such
/// chains being taken, holds no other task up: the next task by rank that
/// keeps nothing is given to the worker that asks, and no second such
/// chain is taken past the one that waits.
#[test]
fn a_chain_waiting_for_room_holds_no_other_task_up() {
    let mut policy: Policy<u8> = Policy::new(3, LIMIT);
    let parse = |n: i64, bytes, keeps| Shape {
        kind: Kind::Other,
        rank: Rank::Parse(Found::Committed(Reverse(Some(n)))),
        bytes,
        long: keeps,
        keeps,
    };
    // One runs, holding two of the three bytes.
    assert!(policy.arrive(0, parse(9, 2, true)).is_ok());
    let Ask::Run(running) = policy.ask() else {
        panic!("a free pool makes a task wait");
    };
    // The next by rank needs two more; one after it would fit; a parse
    // that keeps nothing ranks after both.
    assert!(policy.arrive(1, parse(8, 2, true)).is_ok());
    assert!(policy.arrive(2, parse(7, 1, true)).is_ok());
    assert!(matches!(policy.ask(), Ask::Wait(Wait::Room)));
    assert!(policy.arrive(3, parse(6, 1, false)).is_ok());
    let Ask::Run(other) = policy.ask() else {
        panic!("a task waits behind a chain that waits for room");
    };
    assert_eq!(other.task, 3);
    // Nothing of the waiting chain's kind passes it; it runs when the
    // first has ended and a writer has committed what that kept.
    assert!(matches!(policy.ask(), Ask::Wait(Wait::Room)));
    let (_, kept) = policy.ended_kept(running);
    assert!(matches!(policy.ask(), Ask::Wait(Wait::Room)));
    policy.let_go(kept);
    let Ask::Run(next) = policy.ask() else {
        panic!("room came and the chain was not taken");
    };
    assert_eq!(next.task, 1);
}

/// A stop refuses: nothing arrives, nothing is let in, no worker is given
/// a task, and the tasks that waited are handed back.
#[test]
fn a_stop_refuses_everything() {
    for workers in 1..=4 {
        let mut model = Model::new(workers);
        for spec in SPECS {
            model.apply(Event::Arrive(spec));
        }
        model.apply(Event::Ask);
        let waiting = model.policy.figures().waiting;
        assert_eq!(model.policy.stop().len(), waiting);
        let shape = Spec::Changed.shape(99);
        assert!(!model.policy.admits(shape.kind, shape.rank));
        let refused = model.policy.arrive(
            Task {
                id: 99,
                spec: Spec::Changed,
                parts_left: 1,
                handed: 0,
            },
            shape,
        );
        assert!(refused.is_err());
        assert!(matches!(model.policy.ask(), Ask::Wait(Wait::Stopped)));
        // A task that was running ends at its part.
        if let Some(mut held) = model.held.pop() {
            if held.task.parts_left > 1 {
                assert_eq!(model.policy.part_ended(&mut held, 1, 0), After::Stopped);
            } else {
                model.policy.ended(held);
            }
        }
    }
}

/// Tasks set aside at once, none of them back yet, count each other's
/// rows: the second sees what the first keeps, and lets go of its own when
/// both would pass the limit. What a task being set aside keeps is
/// counted from the decision, and given back when a stop ends it there.
#[test]
fn tasks_set_aside_at_once_count_each_others_rows() {
    let mut policy: Policy<u8> = Policy::new(2, LIMIT);
    let shape = Shape {
        kind: Kind::Other,
        rank: Rank::Parse(Found::Committed(Reverse(Some(1)))),
        bytes: 1,
        long: false,
        keeps: false,
    };
    assert!(policy.arrive(0, shape).is_ok());
    assert!(policy.arrive(1, shape).is_ok());
    let (Ask::Run(mut first), Ask::Run(mut second)) = (policy.ask(), policy.ask()) else {
        panic!("a free pool makes a task wait");
    };
    // A writer holds the limit: neither next part fits, both are set aside.
    policy.hold(LIMIT, 0);
    assert_eq!(
        policy.part_ended(&mut first, 1, 2),
        After::SetAside { keep: true }
    );
    assert_eq!(
        policy.part_ended(&mut second, 1, 2),
        After::SetAside { keep: false }
    );
    assert_eq!(policy.figures().aside, 2);
    policy.stop();
    assert!(policy.put_back(first).is_err());
    assert!(policy.put_back(second).is_err());
    assert_eq!(policy.figures().aside, 0);
}

#[test]
fn live_and_listed_parses_can_both_wait_for_a_long_or_export_slot() {
    for kind in [Kind::Long, Kind::Export] {
        let mut policy = Policy::new(1, 100);
        let rank = |listed| {
            Rank::Parse(if listed {
                turn(1)
            } else {
                Found::Committed(Reverse(None))
            })
        };
        for id in 0..super::policy::WAITING_PER_WORKER {
            assert!(policy.admits(kind, rank(false)));
            assert!(
                policy
                    .arrive(
                        id,
                        Shape {
                            kind,
                            rank: rank(false),
                            bytes: 1,
                            long: true,
                            keeps: false
                        }
                    )
                    .is_ok()
            );
        }
        assert!(!policy.admits(kind, rank(false)));
        assert!(policy.admits(kind, rank(true)));
    }
}
