//! The index's rows do not depend on the order its statements arrived in,
//! how their writes were divided into transactions, whether summaries were
//! derived or a table group recomputed on the way, or whether a chain was
//! first read by another parser version (docs/architecture.md, one path).
//!
//! A world is a session `s` stated by several inputs: a live file read in
//! two steps, two captures, an export, a file whose contents were rewritten
//! (and possibly saved back to earlier contents), and an input that records
//! a second session as holding the same copy. An input states its messages
//! under `s` or under the copy `c`, which `s` may record as its alias. Its
//! parts hold messages (text, no content, a tool call, a tool result, some
//! blocks of a longer message), with times, stop reasons, models, token
//! counts, parents and explicit reading order; a session header or none;
//! events that follow messages or are about the input; documents; a link.
//! Each world is stored through the writer under generated schedules and
//! compared row by row ([`crate::index_rows`]) with one build of its final
//! parses in the inputs' own order.
mod reported;

use super::*;
use polylogue_model::bundle::ShownBlocks;
use polylogue_model::{Document, DocumentId, DocumentPurpose, DocumentRow};
use proptest::prelude::*;
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet};

/// What a message holds, as one source states it.
#[derive(Debug, Clone, PartialEq)]
enum Body {
    /// One text block; the number picks the text.
    Text(u8),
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
#[derive(Debug, Clone)]
struct Turn {
    name: String,
    /// Named by its content: a later rewrite of its file that no longer
    /// holds it retracts it.
    content_named: bool,
    at: Option<i64>,
    body: Body,
    stop: bool,
    model: Option<u8>,
    output_tokens: Option<u64>,
    /// The message before it is its parent; `true` names it in the copy.
    parent: Option<bool>,
    /// A result names its call in the copy.
    call_in_copy: bool,
    /// Its call has the ID the tool gave it, not one named after its
    /// message.
    native_call: bool,
    /// Its place in the explicit reading order of a part that has one.
    order: u64,
}

/// One event: the message it follows, whether it has a record range of its
/// own, its time, and which of a few kinds it is. An event about its input
/// names no session and has its record's range.
#[derive(Debug, Clone)]
struct StatedEvent {
    after: Option<String>,
    after_in_copy: bool,
    ranged: bool,
    at: Option<i64>,
    kind: u8,
    of_input: bool,
}

#[derive(Debug, Clone)]
struct Header {
    subagent: bool,
    title: Option<u8>,
    /// The session records the copy as its alias.
    records_copy: bool,
}

#[derive(Debug, Clone)]
struct Doc {
    id: u8,
    text: u8,
    time: Option<i64>,
}

/// What one parse step states.
#[derive(Debug, Clone, Default)]
struct Part {
    turns: Vec<Turn>,
    header: Option<Header>,
    events: Vec<StatedEvent>,
    documents: Vec<Doc>,
    /// States that a session `k` continues the session.
    link: bool,
    /// The turns carry an explicit reading order.
    ordered: bool,
    /// Outcomes of background calls reported here, after their results
    /// were written.
    outcomes: Vec<Outcome>,
    /// Facts of another session the part states beside its own.
    other_session: Option<(&'static str, Header)>,
}

/// The outcome of the call a message of this name makes.
#[derive(Debug, Clone)]
struct Outcome {
    name: String,
    native_call: bool,
    failed: bool,
}

/// One input's chain.
#[derive(Debug, Clone)]
struct Input {
    name: &'static str,
    route: Route,
    /// The session it states its rows under: `s`, the copy `c`, or `o`.
    session: &'static str,
    /// Each record restates whole conversations.
    repeats: bool,
    parts: Vec<Part>,
    /// What another parser version read from the same bytes first, part
    /// for part; the chain is then parsed again into `parts`.
    older: Option<Vec<Part>>,
    /// The chain is parsed again into the same parts.
    reparsed: bool,
}

/// A file saved several times: its distinct contents, and which of them
/// each revision holds.
#[derive(Debug, Clone)]
struct Rewritten {
    contents: Vec<Part>,
    revisions: Vec<usize>,
}

#[derive(Debug, Clone, Default)]
struct World {
    inputs: Vec<Input>,
    rewritten: Option<Rewritten>,
}

/// One arrival at the writer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Op {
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
struct Schedule {
    flush: Vec<bool>,
    derive: Vec<bool>,
    recompute: Option<(usize, &'static str)>,
}

impl Schedule {
    /// A flush after every arrival and nothing else.
    fn flushed() -> Self {
        Self {
            flush: vec![true],
            derive: vec![false],
            recompute: None,
        }
    }
}

impl World {
    /// The world as one build of its final parses states it.
    fn settled(&self) -> Self {
        let mut world = self.clone();
        for input in &mut world.inputs {
            input.older = None;
            input.reparsed = false;
        }
        world
    }

    /// Every arrival, in the inputs' own order.
    fn ops(&self) -> Vec<Op> {
        let mut found = Vec::new();
        for (n, input) in self.inputs.iter().enumerate() {
            found.extend((0..input.parts.len()).map(|part| Op::Part { input: n, part }));
            if !input.parts.is_empty() && (input.older.is_some() || input.reparsed) {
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
    fn before(&self, op: Op) -> Option<Op> {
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

    /// The arrivals sorted by `priorities`, each still after what it needs.
    fn ops_by(&self, priorities: &[u32]) -> Vec<Op> {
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

fn session_id(session: &str) -> SessionId {
    sid(session)
}

fn message_id(session: &str, name: &str) -> MessageId {
    MessageId::parse(&format!("claude-code:{session}~{name}")).unwrap()
}

fn call_id(session: &str, name: &str, native: bool) -> String {
    if native {
        format!("toolu-{name}")
    } else {
        format!("{session}~{name}:code1")
    }
}

/// The four-block message every source knows by `name`; a source states
/// some of its blocks.
fn whole(session: &str, name: &str) -> Message {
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
fn message(session: &str, names: &[&str], turn: &Turn) -> (Message, Option<ShownBlocks>) {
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
    let in_copy = |copy: bool| if copy { "c" } else { session };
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
                in_copy(turn.call_in_copy),
                before.unwrap_or(&turn.name),
                turn.native_call,
            )),
            outcome: ToolOutcome::Ok,
            output: Some(format!("output of {}", turn.name)),
            data: None,
            attachments: Vec::new(),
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

fn event(session: &str, n: usize, follows: &StatedEvent) -> Event {
    let range = (10 * n as u64, 10 * n as u64 + 5);
    Event {
        session: (!follows.of_input).then(|| session_id(session)),
        kind: format!("kind-{}", follows.kind),
        at: follows.at.and_then(Timestamp::from_unix_ms),
        at_quality: if follows.at.is_some() {
            polylogue_model::TimeQuality::Intrinsic
        } else {
            polylogue_model::TimeQuality::Unknown
        },
        at_precision: follows.at.map(|_| polylogue_model::Precision::Instant),
        at_until: None,
        after: follows
            .after
            .as_ref()
            .filter(|_| !follows.of_input)
            .map(|name| message_id(if follows.after_in_copy { "c" } else { session }, name)),
        range: (follows.ranged || follows.of_input).then_some(range),
        data: json!({"kind": follows.kind}),
    }
}

fn document(doc: &Doc) -> Document {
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
fn names_of(input: &str) -> &'static [&'static str] {
    if input == "r" { IN_THE_FILE } else { SHARED }
}

/// One parse step of `input` at `start`, stating `part` under `session`.
fn reading(
    input: &str,
    route: Route,
    session: &str,
    repeats: bool,
    start: u64,
    part: &Part,
) -> Batch {
    let names = names_of(input);
    let mut selections = BTreeMap::new();
    let mut order = BTreeMap::new();
    let rows = part
        .turns
        .iter()
        .enumerate()
        .map(|(n, turn)| {
            let (message, selection) = message(session, names, turn);
            if let Some(selection) = selection {
                selections.insert(n, selection);
            }
            if part.ordered {
                order.insert(n, turn.order);
            }
            MessageRow {
                id_kind: if turn.content_named {
                    polylogue_model::IdKind::Content
                } else {
                    polylogue_model::IdKind::Native
                },
                ..row(start + 10 * n as u64, message)
            }
        })
        .collect();
    let mut read = batch(input, route, start, rows, &[]);
    if route.is_imported() {
        read.input.id = polylogue_model::BlobHash::of(&bytes(input, 0)).to_string();
    }
    let step = &mut read.parse[0];
    step.repeats_whole_conversations = repeats;
    let output = &mut step.output;
    output.block_selections = selections;
    output.message_order = order;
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
    output.events = part
        .events
        .iter()
        .enumerate()
        .map(|(n, follows)| event(session, n, follows))
        .collect();
    output.documents = part
        .documents
        .iter()
        .enumerate()
        .map(|(n, doc)| DocumentRow {
            offset: start + 50 + 10 * n as u64,
            end: start + 55 + 10 * n as u64,
            document: document(doc),
        })
        .collect();
    if part.link {
        output
            .sessions
            .push(Session::new(session_id("k"), SessionKind::Main));
        output.links.push(polylogue_model::Link {
            parent: session_id(session),
            child: session_id("k"),
            kind: LinkKind::Continuation,
            copies_prefix: false,
            reason: None,
            branch_point: None,
            call_id: None,
            evidence: "synthetic explicit marker".into(),
        });
    }
    output.background = part
        .outcomes
        .iter()
        .enumerate()
        .map(|(n, outcome)| polylogue_model::batch::BackgroundUpdate {
            result_at: None,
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
        })
        .collect();
    step.counts = counts((part.turns.len() + part.documents.len()) as u64);
    read
}

/// The bytes of one step of an input: an imported input is named by them.
fn bytes(input: &str, start: u64) -> Vec<u8> {
    format!("{input}@{start};")
        .bytes()
        .cycle()
        .take(100)
        .collect()
}

fn flushed(w: &TestArchive) {
    let report = w.writer.flush().unwrap();
    assert!(report.errors.is_empty(), "{:?}", report.errors);
}

/// Every text is held by a block row or a statement kept apart from block
/// rows, the counts of the latter are right, and every row names rows the
/// index holds.
fn assert_custody(w: &TestArchive, when: &str) {
    assert_eq!(
        super::reparse::text_custody(w),
        json!([{"texts": 0, "wrong_owner_counts": 0}]),
        "{when}"
    );
    let pool = ReadPool::open(&w.archive).unwrap();
    assert_eq!(
        pool.reader()
            .unwrap()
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
struct Build<'a> {
    world: &'a World,
    w: TestArchive,
    /// Each input's parts as they were last parsed.
    parsed: BTreeMap<usize, Vec<Batch>>,
    /// The rewritten file's contents by chain: stored, and parsed.
    contents: BTreeMap<usize, (Batch, bool)>,
}

impl Build<'_> {
    fn part(&self, input: usize, part: usize, older: bool) -> Batch {
        let of = &self.world.inputs[input];
        let parts = match (&of.older, older) {
            (Some(older), true) => older,
            _ => &of.parts,
        };
        reading(
            of.name,
            of.route,
            of.session,
            of.repeats,
            100 * part as u64,
            &parts[part],
        )
    }

    fn arrive(&mut self, op: Op) {
        match op {
            Op::Part { input, part } => {
                let read = self.part(input, part, true);
                let name = self.world.inputs[input].name;
                self.w
                    .store_reading(read.clone(), Some(&bytes(name, 100 * part as u64)))
                    .unwrap();
                self.parsed.entry(input).or_default().push(read);
            }
            Op::Replace { input } => {
                let mut parts: Vec<Batch> = (0..self.world.inputs[input].parts.len())
                    .map(|part| self.part(input, part, false))
                    .collect();
                let mut parse = Replacement::new().unwrap();
                for part in &mut parts {
                    parse.push(&mut part.parse[0]).unwrap();
                }
                self.w
                    .writer
                    .replace_chain(parts[0].input.clone(), 1, 100 * parts.len() as u64, parse)
                    .unwrap();
                self.parsed.insert(input, parts);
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
                    self.w.commit_source(back, &stored).unwrap();
                } else {
                    let mut read =
                        reading("r", Route::Live, "s", false, 0, &file.contents[contents]);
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
    fn recompute(mut self, group: &str) -> Self {
        flushed(&self.w);
        let (w, _) = super::recompute::recomputed(self.w, group);
        self.w = w;
        if group == "parse" {
            let mut again = Vec::new();
            for (read, _) in self.contents.values().filter(|(_, parsed)| *parsed) {
                again.push(read.clone());
            }
            for parts in self.parsed.values() {
                let mut whole = parts[0].clone();
                whole.parse = parts.iter().map(|part| part.parse[0].clone()).collect();
                whole.length = 100 * parts.len() as u64;
                whole.change = Change::Reparse { chain: 1 };
                whole.observation = None;
                again.push(whole);
            }
            let group = again
                .into_iter()
                .rev()
                .map(|batch| crate::staging::PreparedBatch {
                    batch,
                    files: Vec::new(),
                })
                .collect();
            let results = self.w.writer.store_group(group).unwrap();
            assert!(results.iter().all(Result::is_ok), "{results:?}");
        }
        self
    }
}

/// Stores the world through the writer: `ops` in order with what `around`
/// puts between them.
fn stored(world: &World, ops: &[Op], around: &Schedule) -> TestArchive {
    let mut build = Build {
        world,
        w: test_archive(),
        parsed: BTreeMap::new(),
        contents: BTreeMap::new(),
    };
    for (n, op) in ops.iter().enumerate() {
        if let Some((at, group)) = around.recompute
            && at % ops.len() == n
        {
            build = build.recompute(group);
        }
        build.arrive(*op);
        if around.flush[n % around.flush.len()] {
            flushed(&build.w);
            assert_custody(&build.w, &format!("after {op:?} of {ops:?}"));
            if around.derive[n % around.derive.len()] {
                build.w.writer.derive().unwrap();
            }
        }
    }
    super::recompute::settled(&build.w);
    assert_custody(&build.w, &format!("after {ops:?}"));
    build.w
}

/// What differs between the rows of two stored worlds, as text; empty when
/// nothing does.
pub(super) fn differences(first: &TestArchive, second: &TestArchive) -> String {
    crate::index_rows::compare(&first.archive.index_db(), &second.archive.index_db(), 5)
        .unwrap()
        .differences
        .iter()
        .map(ToString::to_string)
        .collect()
}

/// One build of the world's final parses in the inputs' own order.
fn built_once(world: &World) -> TestArchive {
    let settled = world.settled();
    stored(&settled, &settled.ops(), &Schedule::flushed())
}

/// Every one of `orders` gives the rows of one build of the world's final
/// parses, flushed after each arrival or only at the end; returns that
/// build.
fn assert_orders_agree(world: &World, orders: &[Vec<Op>]) -> TestArchive {
    let reference = built_once(world);
    for order in orders {
        for flush in [true, false] {
            let other = stored(
                world,
                order,
                &Schedule {
                    flush: vec![flush],
                    derive: vec![flush],
                    recompute: None,
                },
            );
            let found = differences(&reference, &other);
            assert!(
                found.is_empty(),
                "{order:?}, flushed and derived after each arrival: {flush}\n{found}"
            );
        }
    }
    reference
}

fn turn(name: &str, at: Option<i64>, body: Body) -> Turn {
    Turn {
        name: name.into(),
        content_named: name.starts_with("user-"),
        at,
        body,
        stop: false,
        model: None,
        output_tokens: None,
        parent: None,
        call_in_copy: false,
        native_call: false,
        order: 0,
    }
}

fn header() -> Option<Header> {
    Some(Header {
        subagent: false,
        title: None,
        records_copy: false,
    })
}

fn stating(turns: Vec<Turn>) -> Part {
    Part {
        turns,
        header: header(),
        ..Part::default()
    }
}

fn input(name: &'static str, route: Route, parts: Vec<Part>) -> Input {
    Input {
        name,
        route,
        session: "s",
        repeats: false,
        parts,
        older: None,
        reparsed: false,
    }
}

fn event_after(after: Option<&str>, ranged: bool, at: Option<i64>, kind: u8) -> StatedEvent {
    StatedEvent {
        after: after.map(str::to_owned),
        after_in_copy: false,
        ranged,
        at,
        kind,
        of_input: false,
    }
}

fn part(input: usize, part: usize) -> Op {
    Op::Part { input, part }
}

fn query(w: &TestArchive, sql: &str) -> Vec<Json> {
    let pool = ReadPool::open(&w.archive).unwrap();
    pool.reader().unwrap().query(sql, &[]).unwrap()
}

/// An event that takes its position from the message it follows has that
/// message's position whether it arrived before or after the message, and
/// its statement still says that it stated none.
#[test]
fn an_event_stated_before_the_message_it_follows_takes_that_messages_position() {
    let world = World {
        inputs: vec![
            input(
                "a",
                Route::Live,
                vec![stating(vec![
                    turn("t0", Some(1_000), Body::Text(0)),
                    turn("t1", Some(2_000), Body::Text(0)),
                ])],
            ),
            input(
                "b",
                Route::Live,
                vec![Part {
                    events: vec![
                        event_after(Some("t1"), false, None, 0),
                        event_after(Some("t1"), true, Some(1_500), 1),
                    ],
                    header: header(),
                    ..Part::default()
                }],
            ),
        ],
        ..World::default()
    };
    let w = assert_orders_agree(
        &world,
        &[vec![part(0, 0), part(1, 0)], vec![part(1, 0), part(0, 0)]],
    );
    assert_eq!(
        query(
            &w,
            "SELECT e.kind, e.position, e.after_message_id AS after,
                    (SELECT p.position FROM event_parse p WHERE p.event_id = e.id) AS stated
             FROM event e ORDER BY e.kind"
        ),
        [
            json!({"kind": "kind-0", "position": 10, "after": "claude-code:s~t1", "stated": -1}),
            json!({"kind": "kind-1", "position": 10, "after": "claude-code:s~t1", "stated": 10}),
        ]
    );
}

/// A message's time taken from another source is not that source's
/// statement about the messages after it: a file's later untimed messages
/// are ordered by the file's own times whenever the other source arrived,
/// and whether or not the file's next step states the message again.
#[test]
fn a_time_taken_from_another_source_does_not_order_the_first_sources_later_messages() {
    for restated in [false, true] {
        let mut appended = vec![turn("t1", None, Body::Text(0))];
        if restated {
            appended.insert(0, turn("t0", None, Body::Text(0)));
        }
        let world = World {
            inputs: vec![
                input(
                    "a",
                    Route::Live,
                    vec![
                        stating(vec![turn("t0", None, Body::Text(0))]),
                        stating(appended),
                    ],
                ),
                input(
                    "b",
                    Route::Capture,
                    vec![stating(vec![turn("t0", Some(1_000), Body::Nothing)])],
                ),
            ],
            ..World::default()
        };
        let w = assert_orders_agree(
            &world,
            &[
                vec![part(0, 0), part(0, 1), part(1, 0)],
                vec![part(0, 0), part(1, 0), part(0, 1)],
                vec![part(1, 0), part(0, 0), part(0, 1)],
            ],
        );
        // The shown message has the capture's time; the live file's
        // statement of it, and the message after it, have none.
        assert_eq!(
            query(
                &w,
                "SELECT m.id, m.at, m.order_time,
                        (SELECT p.at FROM message_parse p JOIN input_key i ON i.pk = p.input_pk
                         WHERE p.message_id = m.id AND i.id = 'a') AS stated
                 FROM message m ORDER BY m.id"
            ),
            [
                json!({"id": "claude-code:s~t0", "at": 1_000, "order_time": null, "stated": null}),
                json!({"id": "claude-code:s~t1", "at": null, "order_time": null, "stated": null}),
            ],
            "restated: {restated}"
        );
    }
}

/// A source's own statement stays readable when the shown message takes
/// its time, model and stop reason from other sources.
#[test]
fn a_statement_keeps_its_own_values_when_other_sources_supply_fields() {
    let w = test_archive();
    let (live, _) = message("s", SHARED, &turn("t0", None, Body::Text(0)));
    let (exported, _) = message(
        "s",
        SHARED,
        &Turn {
            stop: true,
            model: Some(7),
            ..turn("t0", Some(5_000), Body::Text(1))
        },
    );
    w.store_reading(
        batch("a", Route::Live, 0, vec![row(0, live.clone())], &["s"]),
        Some(&bytes("a", 0)),
    )
    .unwrap();
    let mut export = batch(
        "x",
        Route::Export,
        0,
        vec![row(0, exported.clone())],
        &["s"],
    );
    export.input.id = polylogue_model::BlobHash::of(&bytes("x", 0)).to_string();
    let export_input = export.input.id.clone();
    w.store_reading(export, Some(&bytes("x", 0))).unwrap();
    flushed(&w);
    let pool = ReadPool::open(&w.archive).unwrap();
    let reader = pool.reader().unwrap();
    let shown = reader.messages(&sid("s"), false).unwrap().remove(0);
    assert_eq!(shown.blocks, live.blocks);
    assert_eq!((shown.at, &shown.model), (exported.at, &exported.model));
    // Each source's whole statement is read back as the source made it.
    for stated in [&live, &exported] {
        let kept = crate::writer::parses::read_version_parse(
            reader.conn().unwrap(),
            &mut crate::content::Reader::default(),
            &[stated.id.to_string()],
            &stated.content_hash().unwrap().0,
        )
        .unwrap()
        .unwrap();
        assert_eq!(&kept.message, stated);
    }
    assert_eq!(
        reader
            .query(
                "SELECT i.id AS input, p.at FROM message_parse p
                 JOIN input_key i ON i.pk = p.input_pk ORDER BY p.at",
                &[]
            )
            .unwrap(),
        [
            json!({"input": "a", "at": null}),
            json!({"input": export_input, "at": 5_000}),
        ]
    );
}

/// A content-named message that a file's rewrite no longer holds is not
/// shown, whichever contents are parsed first, and an event that names it
/// as the message it follows has no message to take a position from.
#[test]
fn a_message_the_rewrite_dropped_is_not_shown_when_the_older_contents_are_parsed_last() {
    let kept = |names: &[(&str, i64)]| {
        stating(
            names
                .iter()
                .map(|(name, at)| turn(name, Some(*at), Body::Text(0)))
                .collect(),
        )
    };
    let world = World {
        inputs: vec![input(
            "b",
            Route::Live,
            vec![Part {
                events: vec![event_after(Some("user-00-0"), false, None, 0)],
                header: header(),
                ..Part::default()
            }],
        )],
        rewritten: Some(Rewritten {
            contents: vec![
                kept(&[("user-00-0", 1_000), ("user-01-0", 2_000), ("t0", 3_000)]),
                kept(&[("user-01-0", 2_000), ("t0", 3_000)]),
            ],
            revisions: vec![0, 1],
        }),
    };
    let (first, rewrite, events) = (Op::Contents(0), Op::Contents(1), part(0, 0));
    let stored_first = [Op::Revision(0), Op::Revision(1)];
    let w = assert_orders_agree(
        &world,
        &[
            [&stored_first[..], &[first, rewrite, events]].concat(),
            [&stored_first[..], &[rewrite, first, events]].concat(),
            [&stored_first[..], &[events, rewrite, first]].concat(),
            [&stored_first[..], &[rewrite, events, first]].concat(),
        ],
    );
    assert_eq!(
        query(&w, "SELECT id FROM message ORDER BY id"),
        [
            json!({"id": "claude-code:s~t0"}),
            json!({"id": "claude-code:s~user-01-0"}),
        ]
    );
    assert_eq!(
        query(&w, "SELECT after_message_id AS after, position FROM event"),
        [json!({"after": "claude-code:s~user-00-0", "position": 0})]
    );
}

/// A copy's message is shown once, in the session that records the copy as
/// an alias, whether the alias is known before or after the copy's rows.
#[test]
fn a_copys_message_is_shown_in_the_session_that_names_the_copy_in_either_order() {
    let world = World {
        inputs: vec![
            Input {
                session: "c",
                ..input(
                    "b",
                    Route::Capture,
                    vec![Part {
                        events: vec![event_after(Some("t0"), false, None, 0)],
                        ..stating(vec![turn("t0", Some(1_000), Body::Text(0))])
                    }],
                )
            },
            input(
                "a",
                Route::Live,
                vec![Part {
                    header: Some(Header {
                        subagent: false,
                        title: None,
                        records_copy: true,
                    }),
                    ..Part::default()
                }],
            ),
        ],
        ..World::default()
    };
    let w = assert_orders_agree(
        &world,
        &[vec![part(0, 0), part(1, 0)], vec![part(1, 0), part(0, 0)]],
    );
    assert_eq!(
        query(
            &w,
            "SELECT m.id, s.id AS session, e.after_message_id AS followed
             FROM message m JOIN session s ON s.pk = m.session_pk
             LEFT JOIN event e ON e.after_message_id = m.id"
        ),
        [json!({
            "id": "claude-code:s~t0",
            "session": "claude-code:s",
            "followed": "claude-code:s~t0",
        })]
    );
}

const SHARED: &[&str] = &["t0", "t1", "t2", "t3"];
/// The names the rewritten file can state: two messages named by their
/// content, and two the other inputs state too.
const IN_THE_FILE: &[&str] = &["user-00-0", "user-01-0", "t0", "t1"];

fn body() -> impl Strategy<Value = Body> {
    prop_oneof![
        4 => Just(Body::Text(0)),
        3 => Just(Body::Text(1)),
        1 => Just(Body::Nothing),
        1 => Just(Body::Call),
        1 => Just(Body::Result),
        2 => prop::sample::subsequence(vec![0u64, 1, 2, 3], 1..=4).prop_map(Body::Blocks),
    ]
}

fn rarely() -> impl Strategy<Value = bool> {
    prop_oneof![5 => Just(false), 1 => Just(true)]
}

fn times() -> impl Strategy<Value = Option<i64>> {
    prop::option::of(prop::sample::select(vec![1_000i64, 2_000, 3_000]))
}

fn turns(names: &'static [&'static str]) -> impl Strategy<Value = Vec<Turn>> {
    prop::collection::vec(
        (
            any::<bool>(),
            times(),
            body(),
            any::<bool>(),
            prop::option::weighted(0.3, 0u8..2),
            prop::option::weighted(0.3, 1u64..3),
            prop::option::weighted(0.3, rarely()),
            (rarely(), rarely()),
            0u64..8,
        ),
        names.len(),
    )
    .prop_map(move |stated| {
        names
            .iter()
            .zip(stated)
            .filter(|(_, (held, ..))| *held)
            .map(
                |(
                    name,
                    (
                        _,
                        at,
                        body,
                        stop,
                        model,
                        output_tokens,
                        parent,
                        (call_in_copy, native_call),
                        order,
                    ),
                )| {
                    Turn {
                        name: (*name).to_owned(),
                        content_named: name.starts_with("user-"),
                        at,
                        body,
                        stop,
                        model,
                        output_tokens,
                        parent,
                        call_in_copy,
                        native_call,
                        order,
                    }
                },
            )
            .collect()
    })
}

fn events(names: &'static [&'static str]) -> impl Strategy<Value = Vec<StatedEvent>> {
    let followed: Vec<Option<String>> = names
        .iter()
        .chain(&["stated-by-nothing"])
        .map(|name| Some((*name).to_owned()))
        .chain([None])
        .collect();
    prop::collection::vec(
        (
            prop::sample::select(followed),
            rarely(),
            any::<bool>(),
            prop::option::of(prop::sample::select(vec![1_500i64, 2_500])),
            0u8..2,
            rarely(),
        ),
        0..3,
    )
    .prop_map(|events| {
        events
            .into_iter()
            .map(
                |(after, after_in_copy, ranged, at, kind, of_input)| StatedEvent {
                    after,
                    after_in_copy,
                    ranged,
                    at,
                    kind,
                    of_input,
                },
            )
            .collect()
    })
}

fn stated_part(names: &'static [&'static str]) -> impl Strategy<Value = Part> {
    (
        turns(names),
        prop::option::weighted(
            0.8,
            (rarely(), prop::option::weighted(0.4, 0u8..2), rarely()),
        ),
        events(names),
        prop::collection::vec(
            (
                0u8..2,
                0u8..2,
                prop::option::of(prop::sample::select(vec![1_000i64, 2_000])),
            ),
            0..2,
        ),
        rarely(),
        rarely(),
        prop_oneof![
            4 => Just(Vec::new()),
            1 => prop::collection::vec(
                (prop::sample::select(SHARED.to_vec()), rarely(), any::<bool>()),
                1..4,
            ),
        ],
        prop::option::weighted(0.1, prop::option::weighted(0.5, 0u8..2)),
    )
        .prop_map(
            |(turns, header, events, documents, link, ordered, outcomes, other)| Part {
                turns,
                header: header.map(|(subagent, title, records_copy)| Header {
                    subagent,
                    title,
                    records_copy,
                }),
                events,
                documents: documents
                    .into_iter()
                    .map(|(id, text, time)| Doc { id, text, time })
                    .collect(),
                link,
                ordered,
                outcomes: outcomes
                    .into_iter()
                    .map(|(name, native_call, failed)| Outcome {
                        name: name.to_owned(),
                        native_call,
                        failed,
                    })
                    .collect(),
                // Facts of `s` stated beside the part's own session: its
                // session is then one that `s` can record as a copy.
                other_session: other.map(|title| {
                    (
                        "s",
                        Header {
                            subagent: false,
                            title,
                            records_copy: false,
                        },
                    )
                }),
            },
        )
}

fn stated_input(
    name: &'static str,
    route: Route,
    parts: usize,
) -> impl Strategy<Value = Option<Input>> {
    prop::option::weighted(
        0.75,
        (
            prop_oneof![5 => Just("s"), 2 => Just("c")],
            rarely(),
            prop::collection::vec(stated_part(SHARED), 1..=parts),
            prop::collection::vec(stated_part(SHARED), parts),
            rarely(),
            rarely(),
        )
            .prop_map(
                move |(session, repeats, parts, older, parsed_before, reparsed)| Input {
                    name,
                    route,
                    session,
                    repeats,
                    older: parsed_before.then(|| older[..parts.len()].to_vec()),
                    parts,
                    reparsed,
                },
            ),
    )
}

fn world() -> impl Strategy<Value = World> {
    (
        stated_input("a", Route::Live, 2),
        stated_input("b", Route::Capture, 2),
        stated_input("b2", Route::Capture, 1),
        stated_input("b3", Route::Capture, 1),
        stated_input("x", Route::Export, 1),
        // A second session that records the copy: the copy then belongs to
        // neither.
        rarely(),
        prop::option::weighted(
            0.5,
            (
                prop::collection::vec(stated_part(IN_THE_FILE), 3),
                prop::sample::select(vec![
                    vec![0usize, 1],
                    vec![0, 1, 0],
                    vec![0, 1, 2],
                    vec![0, 1, 2, 0],
                    vec![0, 1, 0, 1],
                    vec![0, 1, 2, 0, 1],
                    vec![0, 1, 2, 0, 2],
                ]),
            ),
        ),
    )
        .prop_map(|(a, b, b2, b3, x, claimed_twice, rewritten)| {
            let mut inputs: Vec<Input> = [a, b, b2, b3, x].into_iter().flatten().collect();
            if claimed_twice {
                inputs.push(Input {
                    session: "o",
                    ..input(
                        "o",
                        Route::Live,
                        vec![Part {
                            header: Some(Header {
                                subagent: false,
                                title: None,
                                records_copy: true,
                            }),
                            ..Part::default()
                        }],
                    )
                });
            }
            World {
                inputs,
                rewritten: rewritten.map(|(contents, revisions)| Rewritten {
                    contents,
                    revisions,
                }),
            }
        })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    /// A generated world stored under any schedule holds the rows of one
    /// build of its final parses.
    #[test]
    fn any_arrival_order_and_division_gives_the_same_rows(
        world in world(),
        priorities in prop::collection::vec(any::<u32>(), 16),
        flush in prop::collection::vec(any::<bool>(), 8),
        derive in prop::collection::vec(any::<bool>(), 8),
        recompute in prop::option::of((
            0usize..16,
            prop::sample::select(vec!["parse", "summary", "live", "capture_facts", "search"]),
        )),
    ) {
        prop_assume!(!world.ops().is_empty());
        let reference = built_once(&world);
        let order = world.ops_by(&priorities);
        let reversed: Vec<u32> = (0..16).rev().collect();
        for (order, around) in [
            (order, Schedule { flush, derive, recompute }),
            (
                world.ops_by(&reversed),
                Schedule { flush: vec![false], derive: vec![false], recompute: None },
            ),
        ] {
            let other = stored(&world, &order, &around);
            let found = differences(&reference, &other);
            prop_assert!(found.is_empty(), "{:?}, {:?}\n{}", order, around, found);
        }
    }
}
