//! Index rules, stated as cases. A [`Case`] is a [`World`], the inputs as a
//! parser read them, and what a reader is shown, written by hand. [`check`]
//! stores the world in several orders and divisions and compares every table
//! with the index built once ([`crate::index_rows`]), then asks the reader.
//! The comparison finds what depends on order; the written answer finds what
//! every build gets wrong alike.
//!
//! A part states its rows as a parser's own [`Output`] ([`Part::stated`],
//! [`states`]) or, where the generator of worlds draws them, as [`Turn`]s,
//! [`StatedEvent`]s and the like.

use super::changes::{Batch, Change, PreparedBatch};
use super::writer::{WriterArchive as TestArchive, batch, counts, row, sid, text_message};
use crate::writer::{ParsePart, Replacement};
use crate::{ReadPool, Reader};
use polylogue_model::bundle::ShownBlocks;
use polylogue_model::read::TraceStep;
use polylogue_model::{
    Block, Document, DocumentId, DocumentPurpose, DocumentRow, Event, Json, LinkKind, Message,
    MessageId, MessageRow, Output, RecordCounts, Reference, Role, Route, Session, SessionId,
    SessionKind, Timestamp, TitleSource, ToolOutcome,
};
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet};

/// A world and what a reader is shown of it, whatever order it arrived in.
pub struct Case {
    pub name: &'static str,
    pub world: World,
    pub orders: Orders,
    /// The writer starts again halfway through the inputs' own order.
    pub restarts: bool,
    /// How many inputs each variant has, for a case of variants.
    pub variants: Vec<usize>,
    /// Asserts the answer, written by hand.
    pub shows: Shows,
    /// What a reader is shown when only these have arrived, in this order.
    pub on_the_way: Vec<(Vec<Op>, Shows)>,
}

pub type Shows = Box<dyn Fn(&Reader<'_>)>;

/// The orders a case is stored in.
pub enum Orders {
    /// The inputs' own order, committed after each arrival, and its reverse,
    /// committed once.
    Few,
    /// Every order the arrivals can take, each committed after each arrival
    /// and once: two builds an order, so for at most four arrivals.
    Every,
    /// These, each committed after each arrival and once.
    These(Vec<Vec<Op>>),
}

impl Case {
    /// A case stored in [`Orders::Few`].
    pub fn new(name: &'static str, world: World, shows: impl Fn(&Reader<'_>) + 'static) -> Self {
        Self {
            name,
            world,
            orders: Orders::Few,
            restarts: false,
            variants: Vec::new(),
            shows: Box::new(shows),
            on_the_way: Vec::new(),
        }
    }

    /// Variants of one rule in one world, each under names of its own
    /// ([`Input::numbered`]): an archive costs more than its rows. The first
    /// arrivals of every variant are committed together, then the second.
    pub fn variants(name: &'static str, variants: Vec<(Vec<Input>, Shows)>) -> Self {
        let (inputs, shows): (Vec<_>, Vec<_>) = variants.into_iter().unzip();
        let sizes = inputs.iter().map(Vec::len).collect();
        let world = World {
            inputs: inputs.concat(),
            ..World::default()
        };
        let case = Self::new(name, world, move |r| {
            for (n, shows) in shows.iter().enumerate() {
                // Shown with a failed answer: the variant it is of.
                eprintln!("variant {n}");
                shows(r);
            }
        });
        Self {
            variants: sizes,
            ..case
        }
    }

    /// The inputs' own order, committed after each arrival; of variants,
    /// after each has had its next one.
    fn own_order(&self) -> (Vec<Op>, Schedule) {
        let ops = self.world.ops();
        if self.variants.is_empty() {
            return (ops, Schedule::committed(true));
        }
        let of_input: Vec<usize> = (0..)
            .zip(&self.variants)
            .flat_map(|(variant, inputs)| std::iter::repeat_n(variant, *inputs))
            .collect();
        let mut arrived = vec![0; self.variants.len()];
        let mut rounds: Vec<Vec<Op>> = Vec::new();
        for op in ops {
            let (Op::Part { input, .. } | Op::Replace { input }) = op else {
                unreachable!("variants have no rewritten file");
            };
            let round = &mut arrived[of_input[input]];
            if *round == rounds.len() {
                rounds.push(Vec::new());
            }
            rounds[*round].push(op);
            *round += 1;
        }
        let ends = |round: &Vec<Op>| (1..=round.len()).map(|n| n == round.len()).collect();
        let flush: Vec<bool> = rounds.iter().flat_map::<Vec<bool>, _>(ends).collect();
        let schedule = Schedule {
            derive: flush.clone(),
            flush,
            ..Schedule::committed(true)
        };
        (rounds.concat(), schedule)
    }

    /// With this answer when only `arrived` have, in their order.
    pub fn after(mut self, arrived: &[Op], shows: impl Fn(&Reader<'_>) + 'static) -> Self {
        self.on_the_way.push((arrived.to_vec(), Box::new(shows)));
        self
    }
}

/// Stores the case's world once from empty and in each of its orders. Every
/// index holds the same rows and shows the reader the case's answer.
pub fn check(case: &Case) {
    let shows = |w: &TestArchive, how: &str| {
        eprintln!("{}: {how}", case.name);
        (case.shows)(&w.reads().unwrap().reader().unwrap());
    };
    let reference = built_once(&case.world);
    shows(&reference, "built once");
    let ops = case.world.ops();
    let divided = |orders: Vec<Vec<Op>>| -> Vec<(Vec<Op>, Schedule)> {
        orders
            .into_iter()
            .flat_map(|order| [true, false].map(|each| (order.clone(), Schedule::committed(each))))
            .collect()
    };
    let mut builds = match &case.orders {
        Orders::Few => {
            let reversed: Vec<u32> = (0..ops.len() as u32).rev().collect();
            let mut builds = vec![case.own_order()];
            if ops.len() > 1 {
                builds.push((case.world.ops_by(&reversed), Schedule::committed(false)));
            }
            builds
        }
        Orders::Every => {
            assert!(
                ops.len() <= 4,
                "{} arrivals have too many orders",
                ops.len()
            );
            divided(case.world.every_order())
        }
        Orders::These(orders) => divided(orders.clone()),
    };
    if case.restarts {
        builds[0].1.restart = Some(ops.len() / 2);
    }
    let mut answered = vec![false; case.on_the_way.len()];
    for (order, schedule) in builds {
        let how = format!("{order:?}, {schedule:?}");
        let mut on_the_way = |w: &TestArchive, arrived: &[Op]| {
            for (done, (asked, shows)) in answered.iter_mut().zip(&case.on_the_way) {
                if !*done && asked == arrived {
                    eprintln!("{}: only {arrived:?}", case.name);
                    settled(w);
                    shows(&w.reads().unwrap().reader().unwrap());
                    *done = true;
                }
            }
        };
        let other = stored_in(
            TestArchive::new(),
            &case.world,
            &order,
            &schedule,
            &mut on_the_way,
        );
        let found = differences(&reference, &other);
        assert!(found.is_empty(), "{}: {how}\n{found}", case.name);
        shows(&other, &how);
    }
    for (_, (arrived, shows)) in answered
        .iter()
        .zip(&case.on_the_way)
        .filter(|(done, _)| !**done)
    {
        eprintln!("{}: only {arrived:?}", case.name);
        let some = stored(&case.world, arrived, &Schedule::committed(true));
        shows(&some.reads().unwrap().reader().unwrap());
    }
}

/// A part as a parser read it: `sessions`, and `messages` in records of
/// five bytes at 10, 20 and so on.
pub fn states(sessions: Vec<Session>, messages: Vec<Message>) -> Part {
    let messages = messages
        .into_iter()
        .zip(1..)
        .map(|(message, n)| MessageRow {
            end: 10 * n + 5,
            ..row(10 * n, message)
        })
        .collect();
    Part {
        stated: Output {
            sessions,
            messages,
            ..Output::default()
        },
        ..Part::default()
    }
}

/// The texts of the messages `session` (a full ID) shows as its own.
pub fn texts(reader: &Reader<'_>, session: &str) -> Vec<String> {
    let session = SessionId::parse(session).unwrap();
    let messages = reader.messages(&session, false).unwrap();
    messages.iter().map(Message::text).collect()
}

/// A name whose input orders messages before those of `other` at the same
/// order time: by the digest of the input's ID.
pub fn sorting_before(other: &str) -> &'static str {
    let digest = |id: &str| *blake3::hash(id.as_bytes()).as_bytes();
    (0..)
        .map(|n| format!("n{n}"))
        .find(|name| digest(name) < digest(other))
        .expect("some name sorts first")
        .leak()
}

/// The records behind a message (a full ID) as its source card lists them:
/// `input start..end`, then `shown` for the one that supplies the message
/// and the names of the field groups another one supplies. An imported input
/// is named by its bytes, and here `import`.
pub fn sources(reader: &Reader<'_>, message: &str) -> Vec<String> {
    let reference = Reference::Message(MessageId::parse(message).unwrap());
    let card = reader.record_chain(&reference).unwrap().unwrap();
    card.chain
        .into_iter()
        .filter_map(|step| match step {
            TraceStep::InputRecord {
                input,
                start,
                end,
                route,
                shown,
                field_groups,
                ..
            } => {
                let input = if route.is_imported() {
                    "import"
                } else {
                    &input
                };
                let mut line = format!("{input} {start}..{end}");
                if shown {
                    line.push_str(" shown");
                }
                for group in field_groups {
                    line.push_str(&format!(" {}", group.as_str()));
                }
                Some(line)
            }
            _ => None,
        })
        .collect()
}

/// What a message holds, as one source states it.
#[derive(Debug, Clone, Default, PartialEq)]
pub enum Body {
    /// One text block; the number picks the text.
    Text(u8),
    #[default]
    Nothing,
    /// A tool call named after its message.
    Call,
    /// The result of the call the message before it made.
    Result,
    /// These blocks of the four-block message every source knows by this
    /// name.
    Blocks(Vec<u64>),
}

/// One message as one source states it.
#[derive(Debug, Clone, Default)]
pub struct Turn {
    pub name: String,
    /// Named by its content: a later rewrite of its file that no longer
    /// holds it retracts it.
    pub content_named: bool,
    pub at: Option<i64>,
    pub body: Body,
    pub stop: bool,
    pub model: Option<u8>,
    pub output_tokens: Option<u64>,
    /// The message before it is its parent; `true` names it in the other
    /// session ([`elsewhere`]).
    pub parent: Option<bool>,
    /// A result names its call in the other session.
    pub call_elsewhere: bool,
    /// Its own ID is one of the other session's, while its statement puts
    /// it in this one.
    pub id_elsewhere: bool,
    /// Its call has the ID the tool gave it, not one named after its
    /// message.
    pub native_call: bool,
    /// Its place in the explicit reading order of a part that has one.
    pub order: u64,
}

/// One event: the message it follows, whether it has a record range of its
/// own, its time, and which of a few kinds it is. An event about its input
/// names no session and has its record's range.
#[derive(Debug, Clone, Default)]
pub struct StatedEvent {
    pub after: Option<String>,
    /// The message it follows is named in the other session.
    pub after_elsewhere: bool,
    pub ranged: bool,
    pub at: Option<i64>,
    /// One of two kinds without meaning, or (2) the mark of where the
    /// active path ends.
    pub kind: u8,
    pub of_input: bool,
}

#[derive(Debug, Clone, Default)]
pub struct Header {
    pub subagent: bool,
    pub title: Option<u8>,
    /// The session records the copy as its alias.
    pub records_copy: bool,
    /// The session ran in the directory a statement can place.
    pub in_directory: bool,
}

#[derive(Debug, Clone, Default)]
pub struct Doc {
    pub id: u8,
    pub text: u8,
    pub time: Option<i64>,
}

/// What one parse step states.
#[derive(Debug, Clone, Default)]
pub struct Part {
    /// Rows as a parser states them, beside those drawn below.
    pub stated: Output,
    /// Its messages are placed by their count from here, as an array's
    /// records are, not by their bytes.
    pub order_from: Option<u64>,
    pub turns: Vec<Turn>,
    pub header: Option<Header>,
    pub events: Vec<StatedEvent>,
    pub documents: Vec<Doc>,
    /// States how a session `k` follows the session: continues it, is
    /// spawned by it, or forks from it, with or without a copy of its
    /// history.
    pub link: Option<(LinkKind, bool)>,
    /// The turns carry an explicit reading order.
    pub ordered: bool,
    /// Outcomes of background calls reported here, after their results
    /// were written.
    pub outcomes: Vec<Outcome>,
    /// Facts of another session the part states beside its own.
    pub other_session: Option<(&'static str, Header)>,
    /// So many more messages, each a second after the one before from
    /// 1.001 s on: enough of them put a stored summary state between a
    /// message at one second and one at two.
    pub filler: u16,
    /// States which repository the directory is, by this remote.
    pub repository: Option<u8>,
}

/// The outcome of the call a message of this name makes.
#[derive(Debug, Clone, Default)]
pub struct Outcome {
    pub name: String,
    pub native_call: bool,
    pub failed: bool,
    /// When the outcome says the call's result came.
    pub result_at: Option<i64>,
}

/// One input's chain.
#[derive(Debug, Clone)]
pub struct Input {
    pub name: &'static str,
    pub format: &'static str,
    pub route: Route,
    /// The session it states its rows under: `s`, the copy `c`, or `o`.
    pub session: &'static str,
    /// Each record restates whole conversations.
    pub repeats: bool,
    pub parts: Vec<Part>,
    /// What another parser version read from the same bytes first, part
    /// for part; the chain is then parsed again into `parts`.
    pub older: Option<Vec<Part>>,
    /// The chain is parsed again into the same parts.
    pub reparsed: bool,
    /// Its one part arrives as an export's deliveries: a header, then the
    /// part as one item.
    pub delivered: bool,
    /// The parse that stands at the end fails at the chain's start: the
    /// one that replaces the others, or the only one.
    pub fails: bool,
}

pub fn chain(name: &'static str, route: Route, session: &'static str, parts: Vec<Part>) -> Input {
    Input {
        name,
        format: "claude-code",
        route,
        session,
        repeats: false,
        parts,
        older: None,
        reparsed: false,
        delivered: false,
        fails: false,
    }
}

/// A file saved several times: its distinct contents, and which of them
/// each revision holds.
#[derive(Debug, Clone)]
pub struct Rewritten {
    /// The session it states its rows under: `s` or the copy `c`.
    pub session: &'static str,
    pub contents: Vec<Part>,
    pub revisions: Vec<usize>,
}

#[derive(Debug, Clone, Default)]
pub struct World {
    pub inputs: Vec<Input>,
    pub rewritten: Option<Rewritten>,
}

/// One arrival at the writer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Op {
    /// A part's bytes are stored and its parse arrives.
    Part { input: usize, part: usize },
    /// The input's chain is parsed again and its parse replaced.
    Replace { input: usize },
    /// A revision of the rewritten file is stored.
    Revision(usize),
    /// The parse of the rewritten file's contents arrives.
    Contents(usize),
}

/// What else happens around the arrivals: after which a flush, a summary
/// derivation, and before which one table group is dropped and filled again
/// as an index whose rule for it moved.
#[derive(Debug, Clone)]
pub struct Schedule {
    pub flush: Vec<bool>,
    pub derive: Vec<bool>,
    pub recompute: Option<(usize, &'static str)>,
    /// The writer stops after a commit before this arrival, and another
    /// goes on.
    pub restart: Option<usize>,
}

impl Schedule {
    /// A flush after every arrival and nothing else.
    pub fn flushed() -> Self {
        Self {
            derive: vec![false],
            ..Self::committed(true)
        }
    }

    /// Committed and summarized after each arrival, or once at the end.
    pub fn committed(each: bool) -> Self {
        Self {
            flush: vec![each],
            derive: vec![each],
            recompute: None,
            restart: None,
        }
    }
}

/// `name` in variant `n` of a case.
pub fn numbered(name: &str, n: usize) -> String {
    format!("{name}-v{n}")
}

/// A message in variant `n`, with the names it refers to.
pub fn message_numbered(mut message: Message, n: usize) -> Message {
    let id = |id: &MessageId| MessageId::parse(&numbered(&id.to_string(), n)).unwrap();
    message.id = id(&message.id);
    message.session = session_numbered(&message.session, n);
    message.parent = message.parent.as_ref().map(id);
    for block in &mut message.blocks {
        if let Block::ToolCall { call_id, .. } | Block::ToolResult { call_id, .. } = block {
            *call_id = call_id.take().map(|call| numbered(&call, n));
        }
    }
    message
}

fn session_numbered(session: &SessionId, n: usize) -> SessionId {
    SessionId::parse(&numbered(&session.to_string(), n)).unwrap()
}

impl Input {
    /// The input as variant `n` of a case states it: its name, sessions,
    /// messages, calls and events are other ones than in the other variants.
    /// Rows drawn as turns are not renamed.
    pub fn numbered(mut self, n: usize) -> Self {
        let id = |id: &MessageId| MessageId::parse(&numbered(&id.to_string(), n)).unwrap();
        self.name = numbered(self.name, n).leak();
        for part in self.parts.iter_mut().chain(self.older.iter_mut().flatten()) {
            let stated = &mut part.stated;
            assert!(stated.links.is_empty() && stated.background.is_empty());
            for session in &mut stated.sessions {
                session.id = session_numbered(&session.id, n);
            }
            for row in &mut stated.messages {
                row.message = message_numbered(row.message.clone(), n);
                row.response = row.response.take().map(|name| numbered(&name, n));
            }
            for row in &mut stated.events {
                row.id = row.id.take().map(|name| numbered(&name, n));
                row.event.session = row.event.session.as_ref().map(|s| session_numbered(s, n));
                row.event.after = row.event.after.as_ref().map(id);
            }
            for copy in &mut stated.copies {
                if let polylogue_model::CopyObservation::Member { message, .. } = copy {
                    *message = id(message);
                }
                let (polylogue_model::CopyObservation::Member { run, .. }
                | polylogue_model::CopyObservation::Source { run, .. }) = copy;
                run.parent = session_numbered(&run.parent, n);
                run.child = session_numbered(&run.child, n);
            }
        }
        self
    }

    /// Its chain's parse is replaced after its parts arrived.
    pub fn replaced(&self) -> bool {
        self.older.is_some() || self.reparsed
    }
}

/// The other of a session and its copy: `s` for the copy `c`, and `c` for
/// any other session.
pub fn elsewhere(session: &str) -> &'static str {
    if session == "c" { "s" } else { "c" }
}

impl World {
    /// The world as one build of its final parses states it.
    pub fn settled(&self) -> Self {
        let mut world = self.clone();
        for input in &mut world.inputs {
            input.older = None;
            input.reparsed = false;
        }
        world
    }

    /// Every arrival, in the inputs' own order.
    pub fn ops(&self) -> Vec<Op> {
        let mut found = Vec::new();
        for (n, input) in self.inputs.iter().enumerate() {
            found.extend((0..input.parts.len()).map(|part| Op::Part { input: n, part }));
            if !input.parts.is_empty() && input.replaced() {
                found.push(Op::Replace { input: n });
            }
        }
        if let Some(file) = &self.rewritten {
            let mut seen = BTreeSet::new();
            for (n, contents) in file.revisions.iter().enumerate() {
                found.push(Op::Revision(n));
                if seen.insert(*contents) {
                    found.push(Op::Contents(*contents));
                }
            }
        }
        found
    }

    /// What must have arrived before `op` can.
    pub fn before(&self, op: Op) -> Option<Op> {
        match op {
            Op::Part { part: 0, .. } | Op::Revision(0) => None,
            Op::Part { input, part } => Some(Op::Part {
                input,
                part: part - 1,
            }),
            Op::Replace { input } => Some(Op::Part {
                input,
                part: self.inputs[input].parts.len() - 1,
            }),
            Op::Revision(n) => Some(Op::Revision(n - 1)),
            Op::Contents(contents) => {
                let file = self.rewritten.as_ref().expect("a rewritten file");
                Some(Op::Revision(
                    file.revisions
                        .iter()
                        .position(|held| *held == contents)
                        .expect("the contents have a revision"),
                ))
            }
        }
    }

    /// Every order the arrivals can take.
    pub fn every_order(&self) -> Vec<Vec<Op>> {
        let all = self.ops();
        let mut orders = vec![Vec::new()];
        for _ in 0..all.len() {
            orders = orders
                .iter()
                .flat_map(|order: &Vec<Op>| {
                    all.iter()
                        .filter(|op| {
                            !order.contains(op)
                                && self.before(**op).is_none_or(|need| order.contains(&need))
                        })
                        .map(|op| [&order[..], &[*op]].concat())
                })
                .collect();
        }
        orders
    }

    /// The arrivals sorted by `priorities`, each still after what it needs.
    pub fn ops_by(&self, priorities: &[u32]) -> Vec<Op> {
        let all = self.ops();
        let mut waiting: Vec<(u32, usize)> = (0..all.len())
            .map(|n| (priorities[n % priorities.len()], n))
            .collect();
        waiting.sort_unstable();
        let mut found = Vec::new();
        while !waiting.is_empty() {
            let ready = waiting
                .iter()
                .position(|(_, n)| self.before(all[*n]).is_none_or(|op| found.contains(&op)))
                .expect("some arrival needs nothing that has not arrived");
            found.push(all[waiting.remove(ready).1]);
        }
        found
    }
}

pub fn session_id(session: &str) -> SessionId {
    sid(session)
}

pub fn message_id(session: &str, name: &str) -> MessageId {
    MessageId::parse(&format!("claude-code:{session}~{name}")).unwrap()
}

pub fn call_id(session: &str, name: &str, native: bool) -> String {
    if native {
        format!("toolu-{name}")
    } else {
        format!("{session}~{name}:code1")
    }
}

/// The four-block message every source knows by `name`; a source states
/// some of its blocks.
pub fn whole(session: &str, name: &str) -> Message {
    let mut message = text_message(
        &format!("{session}~{name}"),
        session,
        Role::Assistant,
        "",
        Some("end_turn"),
    );
    message.at = Timestamp::from_unix_ms(1_500);
    message.blocks = [
        json!({"type": "other", "type_name": "synthetic", "data": {"block": 0}}),
        json!({"type": "other", "type_name": "synthetic", "data": {"block": 1}}),
        json!({"type": "text", "text": format!("the third block of {name}")}),
        json!({"type": "other", "type_name": "synthetic", "data": {"block": 3}}),
    ]
    .into_iter()
    .map(|value| serde_json::from_value(value).unwrap())
    .collect();
    message
}

/// The message a turn states, and which blocks of the whole it holds when
/// it holds only some.
pub fn message(session: &str, names: &[&str], turn: &Turn) -> (Message, Option<ShownBlocks>) {
    let before = names
        .iter()
        .position(|name| *name == turn.name)
        .and_then(|at| at.checked_sub(1))
        .map(|at| names[at]);
    if let Body::Blocks(ordinals) = &turn.body {
        let whole = whole(session, &turn.name);
        if ordinals.len() == whole.blocks.len() {
            return (whole, None);
        }
        let mut part = whole.clone();
        part.blocks = ordinals
            .iter()
            .map(|&ordinal| whole.blocks[ordinal as usize].clone())
            .collect();
        let selection = ShownBlocks {
            source_version: whole.content_hash().unwrap(),
            block_count: whole.blocks.len() as u64,
            block_ordinals: ordinals.clone(),
        };
        return (part, Some(selection));
    }
    let mut message = text_message(
        &format!("{session}~{}", turn.name),
        session,
        Role::Assistant,
        "",
        turn.stop.then_some("end_turn"),
    );
    let in_copy = |other: bool| if other { elsewhere(session) } else { session };
    if turn.id_elsewhere {
        message.id = message_id(elsewhere(session), &turn.name);
    }
    message.blocks = match &turn.body {
        Body::Text(text) => vec![Block::Text {
            text: format!("{} as source text {text}", turn.name),
        }],
        Body::Nothing | Body::Blocks(_) => Vec::new(),
        Body::Call => vec![Block::ToolCall {
            written_text: None,
            run_by_script: false,
            call_id: Some(call_id(session, &turn.name, turn.native_call)),
            tool: Some("Bash".into()),
            action: polylogue_model::ToolAction::Shell,
            input: Json::Null,
            command: Some("cargo test".into()),
            path: None,
        }],
        Body::Result => vec![Block::ToolResult {
            reported_duration_ms: None,
            call_id: Some(call_id(
                in_copy(turn.call_elsewhere),
                before.unwrap_or(&turn.name),
                turn.native_call,
            )),
            outcome: ToolOutcome::Ok,
            output: Some(format!("output of {}", turn.name)),
            data: None,
            attachments: Vec::new(),
            output_file: None,
        }],
    };
    message.at = turn.at.and_then(Timestamp::from_unix_ms);
    if message.at.is_none() {
        message.at_quality = polylogue_model::TimeQuality::Unknown;
        message.at_precision = None;
    }
    message.model = turn.model.map(|model| format!("model-{model}"));
    message.usage.output = turn.output_tokens;
    message.parent = turn
        .parent
        .and_then(|copy| before.map(|before| message_id(in_copy(copy), before)));
    (message, None)
}

pub fn event(session: &str, n: usize, stated: &StatedEvent) -> Event {
    let range = (10 * n as u64, 10 * n as u64 + 5);
    Event {
        session: (!stated.of_input).then(|| session_id(session)),
        kind: if stated.kind == 2 {
            "active_leaf".to_owned()
        } else {
            format!("kind-{}", stated.kind)
        },
        at: stated.at.and_then(Timestamp::from_unix_ms),
        at_quality: if stated.at.is_some() {
            polylogue_model::TimeQuality::Intrinsic
        } else {
            polylogue_model::TimeQuality::Unknown
        },
        at_precision: stated.at.map(|_| polylogue_model::Precision::Instant),
        at_until: None,
        after: stated
            .after
            .as_ref()
            .filter(|_| !stated.of_input)
            .map(|name| {
                message_id(
                    if stated.after_elsewhere {
                        elsewhere(session)
                    } else {
                        session
                    },
                    name,
                )
            }),
        range: (stated.ranged || stated.of_input).then_some(range),
        data: json!({"kind": stated.kind}),
    }
}

pub fn document(doc: &Doc) -> Document {
    let mut document = Document::new(
        DocumentId::parse(&format!("claude-code:doc-{}", doc.id)).unwrap(),
        DocumentPurpose::Context,
    );
    document.blocks = vec![Block::Text {
        text: format!("document {} text {}", doc.id, doc.text),
    }];
    document.title = Some(String::new());
    document.source_time = doc.time.and_then(Timestamp::from_unix_ms);
    if document.source_time.is_some() {
        document.source_time_quality = polylogue_model::TimeQuality::Intrinsic;
        document.source_time_precision = Some(polylogue_model::Precision::Instant);
    }
    document
}

/// The names a part's turns can have, for the message before each.
pub fn names_of(input: &str) -> &'static [&'static str] {
    if input == "r" { IN_THE_FILE } else { SHARED }
}

/// One parse step of `input` at `start`, stating `part` under `session`.
pub fn reading(
    input: &str,
    route: Route,
    session: &str,
    repeats: bool,
    start: u64,
    part: &Part,
) -> Batch {
    let names = names_of(input);
    let filler: Vec<Turn> = (0..part.filler)
        .map(|n| {
            turn(
                &format!("f{n:03}"),
                Some(1_001 + i64::from(n)),
                Body::Text(0),
            )
        })
        .collect();
    let rows = part
        .turns
        .iter()
        .chain(&filler)
        .enumerate()
        .map(|(n, turn)| {
            let (message, selection) = message(session, names, turn);
            let mut row = row(start + 10 * n as u64, message);
            row.attributes.block_selection = selection;
            row.attributes.order = part.ordered.then_some(turn.order);
            MessageRow {
                // The copy's names carry its session: the fixture forms
                // them from it, so it declares them content names and the
                // session recording the copy shows them under its own.
                id_kind: if turn.content_named || row.message.id.native().as_str().starts_with("c~")
                {
                    polylogue_model::IdKind::Content
                } else {
                    polylogue_model::IdKind::Native
                },
                ..row
            }
        })
        .collect();
    let mut read = batch(input, route, start, rows, &[]);
    if route.is_imported() {
        read.input.id = polylogue_model::BlobHash::of(&bytes(input, 0)).to_string();
    }
    let step = &mut read.parse[0];
    step.repeats_whole_conversations = repeats;
    step.order_from = part.order_from;
    let output = &mut step.output;
    let mut stated = part.stated.clone();
    for row in &mut stated.messages {
        row.offset += start;
        row.end += start;
    }
    let read_whole = stated.messages.len();
    output.messages.append(&mut stated.messages);
    *output = Output {
        messages: std::mem::take(&mut output.messages),
        ..stated
    };
    if let Some(header) = &part.header {
        let mut facts = Session::new(
            session_id(session),
            if header.subagent {
                SessionKind::Subagent
            } else {
                SessionKind::Main
            },
        );
        facts.title = header.title.map(|title| polylogue_model::Title {
            text: format!("title {title}"),
            source: TitleSource::Generated,
        });
        if header.records_copy && session != "c" {
            facts.aliases.push(session_id("c"));
        }
        if header.in_directory {
            facts.cwd.push("/work/project".into());
        }
        output.sessions.push(facts);
    }
    if let Some((other, header)) = &part.other_session
        && *other != session
    {
        let mut facts = Session::new(session_id(other), SessionKind::Main);
        facts.title = header.title.map(|title| polylogue_model::Title {
            text: format!("title {title}"),
            source: TitleSource::Generated,
        });
        output.sessions.push(facts);
    }
    let events = part.events.iter().enumerate();
    output
        .events
        .extend(events.map(|(n, stated)| event(session, n, stated).into()));
    let documents = part.documents.iter().enumerate();
    output
        .documents
        .extend(documents.map(|(n, doc)| DocumentRow {
            offset: start + 50 + 10 * n as u64,
            end: start + 55 + 10 * n as u64,
            document: document(doc),
        }));
    if let Some((kind, copies_prefix)) = part.link {
        output
            .sessions
            .push(Session::new(session_id("k"), SessionKind::Main));
        output.links.push(polylogue_model::Link {
            parent: session_id(session),
            child: session_id("k"),
            kind,
            copies_prefix: kind == LinkKind::Fork && copies_prefix,
            reason: None,
            branch_point: None,
            call_id: None,
            evidence: "synthetic explicit marker".into(),
        });
    }
    let outcomes = part.outcomes.iter().enumerate();
    output.background.extend(outcomes.map(|(n, outcome)| {
        polylogue_model::batch::BackgroundUpdate {
            turn_id: None,
            result_at: outcome.result_at.and_then(Timestamp::from_unix_ms),
            result_at_evidence: Default::default(),
            reported_duration_ms: None,
            session: session_id(session),
            task_id: format!("task-{n}"),
            call_id: Some(call_id(session, &outcome.name, outcome.native_call)),
            outcome: if outcome.failed {
                ToolOutcome::Error { reason: None }
            } else {
                ToolOutcome::Ok
            },
            output_file: None,
        }
    }));
    let repositories = part.repository.iter();
    output.directories.extend(repositories.map(|remote| {
        super::writer::checkout(
            "/work/project",
            Some(&format!("https://example.invalid/remote-{remote}")),
            &[&format!("{remote:040}")],
        )
    }));
    step.counts =
        counts((read_whole + part.turns.len() + filler.len() + part.documents.len()) as u64);
    read
}

/// A part as an export's callbacks deliver it: the container's header, then
/// the part as one item of it.
pub fn delivered(mut item: ParsePart) -> Vec<ParsePart> {
    use polylogue_model::batch::{ExportDelivery, ExportDeliverySource};
    let mut header = ParsePart::new(Output::default(), RecordCounts::default(), 0..0, false);
    header.parse_version = item.parse_version.clone();
    header.reset = true;
    header
        .seal_export(
            0,
            ExportDeliverySource::ContainerHeader,
            ExportDelivery::seed(),
        )
        .unwrap();
    // An item moves no byte cursor: the container's end does.
    item.reset = false;
    (item.start, item.parsed_upto, item.at_end) = (0, 0, false);
    item.seal_export(
        1,
        ExportDeliverySource::Item { start: 0, end: 100 },
        header.delivery.as_ref().unwrap().prefix_hash,
    )
    .unwrap();
    vec![header, item]
}

/// The bytes of one step of an input: an imported input is named by them.
pub fn bytes(input: &str, start: u64) -> Vec<u8> {
    format!("{input}@{start};")
        .bytes()
        .cycle()
        .take(100)
        .collect()
}

pub fn flushed(w: &TestArchive) {
    let report = w.writer.flush().unwrap();
    assert!(report.errors.is_empty(), "{:?}", report.errors);
}

/// Every text is held by a block or a statement, every statement
/// hold is counted, and foreign keys between rows are satisfied.
pub fn assert_storage(w: &TestArchive, when: &str) {
    let pool = ReadPool::open(&w.archive).unwrap();
    let reader = pool.reader().unwrap();
    assert_eq!(
        text_storage_of(&reader),
        json!([{"texts": 0, "wrong_owner_counts": 0}]),
        "{when}"
    );
    assert_eq!(
        reader
            .query(
                "SELECT \"table\", rowid, parent FROM pragma_foreign_key_check",
                &[]
            )
            .unwrap(),
        Vec::<Json>::new(),
        "{when}"
    );
}

/// A world on its way into an index: the archive, and what each chain's
/// parse holds now, for a build that starts over.
pub struct Build<'a> {
    pub world: &'a World,
    pub w: TestArchive,
    /// Each input's parts as they were last parsed.
    pub parsed: BTreeMap<usize, Batch>,
    /// The rewritten file's contents by chain: stored, and parsed.
    pub contents: BTreeMap<usize, (Batch, bool)>,
}

impl Build<'_> {
    pub fn part(&self, input: usize, part: usize, older: bool) -> Batch {
        let of = &self.world.inputs[input];
        let parts = match (&of.older, older) {
            (Some(older), true) => older,
            _ => &of.parts,
        };
        let mut read = reading(
            of.name,
            of.route,
            of.session,
            of.repeats,
            100 * part as u64,
            &parts[part],
        );
        read.input.format = of.format.into();
        read
    }

    /// The parse that fails at the start of the input's chain.
    pub fn failure(&self, input: usize) -> Batch {
        let mut read = self.part(input, 0, false);
        read.parse = vec![ParsePart::failed(
            0..100,
            polylogue_model::ChainFailure::malformed("an invalid record"),
        )];
        read
    }

    pub fn arrive(&mut self, op: Op) {
        match op {
            Op::Part { input, part } => {
                let of = &self.world.inputs[input];
                let mut read = if of.fails && !of.replaced() {
                    self.failure(input)
                } else {
                    self.part(input, part, true)
                };
                if of.delivered && read.parse[0].failure.is_none() {
                    // An export's deliveries cannot change under one
                    // parser version: the parse it is replaced by is
                    // another version's.
                    if of.older.is_some() {
                        read.parse[0].parse_version = "synthetic=0".into();
                    }
                    read.parse = delivered(read.parse.remove(0));
                    if of.fails {
                        // A failure at the start must withdraw an actual
                        // activity time left by the successful old parse.
                        for part in &mut read.parse {
                            part.export_newest_at = Some(1_000);
                        }
                    }
                }
                let body = bytes(of.name, 100 * part as u64);
                let read = self.w.commit_source(read, &body).unwrap();
                self.w.store_reading(read.clone(), None).unwrap();
                if let Some(whole) = self.parsed.get_mut(&input) {
                    assert_eq!(whole.change, read.change);
                    whole.length = read.length;
                    whole.parse.extend(read.parse);
                } else {
                    self.parsed.insert(input, read);
                }
            }
            Op::Replace { input } => {
                let of = &self.world.inputs[input];
                let mut whole = self.parsed.remove(&input).unwrap();
                let Change::Reparse { chain } = whole.change else {
                    unreachable!()
                };
                if of.fails || of.delivered {
                    // The chain is read again from its start, as catch-up
                    // does: the parser fails there, or the export's
                    // deliveries arrive again.
                    whole.parse = if of.fails {
                        self.failure(input).parse
                    } else {
                        delivered(self.part(input, 0, false).parse.remove(0))
                    };
                    self.w.store_reading(whole.clone(), None).unwrap();
                } else {
                    whole.parse = (0..of.parts.len())
                        .flat_map(|part| self.part(input, part, false).parse)
                        .collect();
                    let mut parse = Replacement::new().unwrap();
                    for step in &whole.parse {
                        parse.push(step.clone()).unwrap();
                    }
                    self.w
                        .writer
                        .replace_chain(whole.input.clone(), chain, whole.length, parse)
                        .unwrap();
                }
                self.parsed.insert(input, whole);
            }
            Op::Revision(n) => {
                let file = self.world.rewritten.as_ref().unwrap();
                let contents = file.revisions[n];
                let stored = [b'1' + contents as u8; 100];
                if file.revisions[..n].contains(&contents) {
                    // Saved back to contents it held before: a revision of
                    // their chain, with nothing to parse. The index takes
                    // it in when it next follows the archive, which may be
                    // after a later revision.
                    let mut back = batch("r", Route::Live, 0, Vec::new(), &[]);
                    back.change = Change::Rewritten;
                    back.parse.clear();
                    self.w.store_reading(back, Some(&stored)).unwrap();
                } else {
                    let mut read = reading(
                        "r",
                        Route::Live,
                        file.session,
                        false,
                        0,
                        &file.contents[contents],
                    );
                    if n > 0 {
                        read.change = Change::Rewritten;
                    }
                    let read = self.w.commit_source(read, &stored).unwrap();
                    self.contents.insert(contents, (read, false));
                }
            }
            Op::Contents(contents) => {
                let (read, parsed) = self.contents.get_mut(&contents).unwrap();
                *parsed = true;
                self.w.writer.send(read.clone()).unwrap();
            }
        }
    }

    /// The table group is dropped and filled again, as an index whose rule
    /// for it moved is at its next open. The statements' own group holds no
    /// rows the index can compute: every chain parsed so far is parsed
    /// again, the last to arrive first.
    pub fn recompute(mut self, group: &str) -> Self {
        flushed(&self.w);
        let (w, _) = recomputed(self.w, group);
        self.w = w;
        if group == "parse" {
            let mut again = Vec::new();
            for (read, _) in self.contents.values().filter(|(_, parsed)| *parsed) {
                again.push(read.clone());
            }
            again.extend(self.parsed.values().cloned());
            let group = again
                .into_iter()
                .rev()
                .map(|batch| PreparedBatch::new(batch, Vec::new()))
                .collect();
            let results = self.w.writer.store_group(group).unwrap();
            assert!(results.iter().all(Result::is_ok), "{results:?}");
        }
        self
    }
}

/// Stores the world through the writer: `ops` in order with what `around`
/// puts between them.
pub fn stored(world: &World, ops: &[Op], schedule: &Schedule) -> TestArchive {
    stored_in(TestArchive::new(), world, ops, schedule, &mut |_, _| {})
}

/// [`stored`] into `w`, calling `committed` with what has arrived after each
/// commit.
pub fn stored_in(
    w: TestArchive,
    world: &World,
    ops: &[Op],
    schedule: &Schedule,
    committed: &mut dyn FnMut(&TestArchive, &[Op]),
) -> TestArchive {
    let mut build = Build {
        world,
        w,
        parsed: BTreeMap::new(),
        contents: BTreeMap::new(),
    };
    for (n, op) in ops.iter().enumerate() {
        if schedule.restart == Some(n) && n > 0 {
            flushed(&build.w);
            build.w.restart();
        }
        if let Some((at, group)) = schedule.recompute
            && at % ops.len() == n
        {
            build = build.recompute(group);
        }
        build.arrive(*op);
        if schedule.flush[n % schedule.flush.len()] {
            flushed(&build.w);
            assert_storage(&build.w, &format!("after {op:?} of {ops:?}"));
            if schedule.derive[n % schedule.derive.len()] {
                build.w.writer.summarize().unwrap();
            }
            committed(&build.w, &ops[..=n]);
        }
    }
    build.w.writer.index_filled();
    settled(&build.w);
    assert_storage(&build.w, &format!("after {ops:?}"));
    build.w
}

/// What differs between the rows of two stored worlds, as text; empty when
/// nothing does.
pub fn differences(first: &TestArchive, second: &TestArchive) -> String {
    crate::index_rows::compare(&first.archive.index_db(), &second.archive.index_db(), 5)
        .unwrap()
        .differences
        .iter()
        .map(ToString::to_string)
        .collect()
}

/// One build of the world's final parses in the inputs' own order, in an
/// index nobody reads until it is filled ([`crate::summary::unread_fill`]).
pub fn built_once(world: &World) -> TestArchive {
    let settled = world.settled();
    stored_in(
        TestArchive::preparing(),
        &settled,
        &settled.ops(),
        &Schedule::flushed(),
        &mut |_, _| {},
    )
}

/// Every one of `orders` gives the rows of one build of the world's final
/// parses, flushed after each arrival or only at the end; returns that
/// build.
pub fn assert_orders_agree(world: &World, orders: &[Vec<Op>]) -> TestArchive {
    let reference = built_once(world);
    for order in orders {
        for flush in [true, false] {
            let other = stored(world, order, &Schedule::committed(flush));
            let found = differences(&reference, &other);
            assert!(
                found.is_empty(),
                "{order:?}, flushed and derived after each arrival: {flush}\n{found}"
            );
        }
    }
    reference
}

pub fn turn(name: &str, at: Option<i64>, body: Body) -> Turn {
    Turn {
        name: name.into(),
        content_named: name.starts_with("user-"),
        at,
        body,
        ..Turn::default()
    }
}

pub fn header() -> Option<Header> {
    Some(Header::default())
}

pub fn stating(turns: Vec<Turn>) -> Part {
    Part {
        turns,
        header: header(),
        ..Part::default()
    }
}

pub fn input(name: &'static str, route: Route, parts: Vec<Part>) -> Input {
    chain(name, route, "s", parts)
}

pub fn event_after(after: Option<&str>, ranged: bool, at: Option<i64>, kind: u8) -> StatedEvent {
    StatedEvent {
        after: after.map(str::to_owned),
        ranged,
        at,
        kind,
        ..StatedEvent::default()
    }
}

pub fn part(input: usize, part: usize) -> Op {
    Op::Part { input, part }
}

pub const SHARED: &[&str] = &["t0", "t1", "t2", "t3"];
/// The names the rewritten file can state: two messages named by their
/// content, and two the other inputs state too.
pub const IN_THE_FILE: &[&str] = &["user-00-0", "user-01-0", "t0", "t1"];

pub fn settled(w: &TestArchive) {
    let report = w.writer.flush().unwrap();
    assert!(report.errors.is_empty(), "{:?}", report.errors);
    w.writer.summarize().unwrap();
    w.writer.finish_search().unwrap();
}

pub fn reopen_with_changed_rule(w: TestArchive, group: &str) -> TestArchive {
    w.reopen_after(|index| {
        let conn = rusqlite::Connection::open(index).unwrap();
        conn.execute(
            "UPDATE meta SET value = json_set(value, '$.' || ?1 || '.rule', 0)
             WHERE key = 'group_versions'",
            [group],
        )
        .unwrap();
    })
}

/// Opens the archive again with `group`'s stored rule moved, as a build
/// whose rule for the group changed opens it, and runs the recompute the
/// open queued to its end, one row per step.
pub fn recomputed(w: TestArchive, group: &str) -> (TestArchive, Vec<String>) {
    let w = reopen_with_changed_rule(w, group);
    let mut groups = Vec::new();
    let mut steps = 0;
    while let Some(progress) = w.writer.recompute_step(1).unwrap() {
        if groups.last() != Some(&progress.group) {
            groups.push(progress.group);
        }
        steps += 1;
        assert!(steps < 1_000, "the recompute does not end");
    }
    settled(&w);
    (w, groups)
}

/// Texts that have no owner or whose stored count disagrees with the parses.
pub fn text_storage(w: &TestArchive) -> Json {
    text_storage_of(&ReadPool::open(&w.archive).unwrap().reader().unwrap())
}

fn text_storage_of(r: &Reader<'_>) -> Json {
    json!(
        r.query(
            // A text stays while a displayed block names it or a retained
            // statement lists it. Each statement owns one hold per text.
            "WITH owners AS (
               SELECT DISTINCT p.input_pk,p.chain,p.message_id,p.session_id,0 AS kind,k.value AS id
               FROM message_parse p CROSS JOIN json_each(p.text_keys) k
               UNION ALL
               SELECT DISTINCT p.input_pk,p.chain,p.document_id,'',1,k.value
               FROM document_parse p CROSS JOIN json_each(p.text_keys) k
             ), held AS (SELECT id,count(*) AS n FROM owners GROUP BY id)
             SELECT (SELECT count(*) FROM text t WHERE t.id NOT IN (SELECT id FROM held)
                         AND NOT EXISTS(SELECT 1 FROM block b WHERE b.text_id=t.id)) AS texts,
                    ((SELECT count(*) FROM text t LEFT JOIN held ON held.id=t.id
                         WHERE t.parse_holds IS NOT coalesce(held.n,0))
                     + (SELECT count(*) FROM held WHERE NOT EXISTS(SELECT 1 FROM text WHERE id=held.id))
                    ) AS wrong_owner_counts",
            &[]
        )
        .unwrap()
    )
}
