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
//! events that follow messages or are about the input; documents; a link
//! to a session that continues it, was spawned by it or forked from it
//! with a copy of its history. Two exports, either of them the newer,
//! restate the conversations, one beside another conversation as a joint
//! export does; an input's interpretation can be withdrawn after an older
//! parse of it was shown, taking the fields it supplied with it.
//! Each world is stored through the writer under generated schedules and
//! compared row by row ([`crate::index_rows`]) with one build of its final
//! parses in the inputs' own order.
mod sequences;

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
    /// The message before it is its parent; `true` names it in the other
    /// session ([`elsewhere`]).
    parent: Option<bool>,
    /// A result names its call in the other session.
    call_elsewhere: bool,
    /// Its own ID is one of the other session's, while its statement puts
    /// it in this one.
    id_elsewhere: bool,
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
    /// The message it follows is named in the other session.
    after_elsewhere: bool,
    ranged: bool,
    at: Option<i64>,
    /// One of two kinds without meaning, or (2) the mark of where the
    /// active path ends.
    kind: u8,
    of_input: bool,
}

#[derive(Debug, Clone)]
struct Header {
    subagent: bool,
    title: Option<u8>,
    /// The session records the copy as its alias.
    records_copy: bool,
    /// The session ran in the directory a repository lookup can state.
    in_directory: bool,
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
    /// States how a session `k` follows the session: continues it, is
    /// spawned by it, or forks from it, with or without a copy of its
    /// history.
    link: Option<(LinkKind, bool)>,
    /// The turns carry an explicit reading order.
    ordered: bool,
    /// Outcomes of background calls reported here, after their results
    /// were written.
    outcomes: Vec<Outcome>,
    /// Facts of another session the part states beside its own.
    other_session: Option<(&'static str, Header)>,
    /// So many more messages, each a second after the one before from
    /// 1.001 s on: enough of them put a stored summary state between a
    /// message at one second and one at two.
    filler: u16,
    /// States which repository the directory is, by this remote.
    repository: Option<u8>,
}

/// The outcome of the call a message of this name makes.
#[derive(Debug, Clone)]
struct Outcome {
    name: String,
    native_call: bool,
    failed: bool,
    /// When the outcome says the call's result came.
    result_at: Option<i64>,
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
    /// Its one part arrives as an export's deliveries: a header, then the
    /// part as one item.
    delivered: bool,
    /// The parse that stands at the end fails at the chain's start: the
    /// one that replaces the others, or the only one.
    fails: bool,
}

/// A file saved several times: its distinct contents, and which of them
/// each revision holds.
#[derive(Debug, Clone)]
struct Rewritten {
    /// The session it states its rows under: `s` or the copy `c`.
    session: &'static str,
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
    /// Whether the transactions committed after each arrival leave their
    /// composition pending. What is pending at the end is composed when the
    /// writer next opens.
    deferred: Vec<bool>,
}

impl Schedule {
    /// A flush after every arrival and nothing else.
    fn flushed() -> Self {
        Self {
            flush: vec![true],
            derive: vec![false],
            recompute: None,
            deferred: vec![false],
        }
    }
}

impl Input {
    /// Its chain's parse is replaced after its parts arrived.
    fn replaced(&self) -> bool {
        self.older.is_some() || self.reparsed
    }
}

/// The other of a session and its copy: `s` for the copy `c`, and `c` for
/// any other session.
fn elsewhere(session: &str) -> &'static str {
    if session == "c" { "s" } else { "c" }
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

fn event(session: &str, n: usize, stated: &StatedEvent) -> Event {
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
    let output = &mut step.output;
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
    output.events = part
        .events
        .iter()
        .enumerate()
        .map(|(n, stated)| event(session, n, stated))
        .map(Into::into)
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
    output.background = part
        .outcomes
        .iter()
        .enumerate()
        .map(|(n, outcome)| polylogue_model::batch::BackgroundUpdate {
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
        })
        .collect();
    output.repo_lookups = part
        .repository
        .iter()
        .map(|remote| polylogue_model::batch::RepoLookup {
            path: "/work/project".into(),
            remote: Some(format!("https://example.invalid/remote-{remote}")),
            root_commits: vec![format!("{remote:040}")],
        })
        .collect();
    step.counts = counts((part.turns.len() + filler.len() + part.documents.len()) as u64);
    read
}

/// A part as an export's callbacks deliver it: the container's header, then
/// the part as one item of it.
fn delivered(mut item: ParsePart) -> Vec<ParsePart> {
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

/// Every text is held by a block or a statement, every statement
/// hold is counted, and foreign keys between rows are satisfied.
fn assert_storage(w: &TestArchive, when: &str) {
    assert_eq!(
        super::reparse::text_storage(w),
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
    parsed: BTreeMap<usize, Batch>,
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

    /// The parse that fails at the start of the input's chain.
    fn failure(&self, input: usize) -> Batch {
        let mut read = self.part(input, 0, false);
        read.parse = vec![ParsePart::failed(
            0..100,
            polylogue_model::ChainFailure::malformed("an invalid record"),
        )];
        read
    }

    fn arrive(&mut self, op: Op) {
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
    fn recompute(mut self, group: &str) -> Self {
        flushed(&self.w);
        let (w, _) = super::recompute::recomputed(self.w, group);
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
                .map(|batch| crate::staging::PreparedBatch::new(batch, Vec::new()))
                .collect();
            let results = self.w.writer.store_group(group).unwrap();
            assert!(results.iter().all(Result::is_ok), "{results:?}");
        }
        self
    }
}

/// Stores the world through the writer: `ops` in order with what `around`
/// puts between them.
fn stored(world: &World, ops: &[Op], schedule: &Schedule) -> TestArchive {
    let mut build = Build {
        world,
        w: test_archive(),
        parsed: BTreeMap::new(),
        contents: BTreeMap::new(),
    };
    for (n, op) in ops.iter().enumerate() {
        if let Some((at, group)) = schedule.recompute
            && at % ops.len() == n
        {
            build = build.recompute(group);
        }
        build
            .w
            .writer
            .defer_composition_for_test(schedule.deferred[n % schedule.deferred.len()]);
        build.arrive(*op);
        if schedule.flush[n % schedule.flush.len()] {
            flushed(&build.w);
            assert_storage(&build.w, &format!("after {op:?} of {ops:?}"));
            if schedule.derive[n % schedule.derive.len()] {
                build.w.writer.summarize().unwrap();
            }
        }
    }
    build.w.writer.defer_composition_for_test(false);
    if schedule.deferred.contains(&true) {
        flushed(&build.w);
        assert_storage(&build.w, &format!("deferred after {ops:?}"));
        // Composition left pending covers every session it can change: a
        // session with no mark shows the rows its statements compose to.
        let stale = composed_apart_differences(&build.w, true, false);
        assert!(stale.is_empty(), "unmarked after {ops:?}\n{stale}");
        build.w = build.w.reopen_after(|_| {});
        build.w.writer.wait_for_composition().unwrap();
        let found = composed_apart_differences(&build.w, false, false);
        assert!(
            found.is_empty(),
            "composed after reopening, {ops:?}\n{found}"
        );
    }
    super::recompute::settled(&build.w);
    assert_storage(&build.w, &format!("after {ops:?}"));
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
                    deferred: vec![false],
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
        call_elsewhere: false,
        id_elsewhere: false,
        native_call: false,
        order: 0,
    }
}

fn header() -> Option<Header> {
    Some(Header {
        subagent: false,
        title: None,
        records_copy: false,
        in_directory: false,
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
        delivered: false,
        fails: false,
    }
}

fn event_after(after: Option<&str>, ranged: bool, at: Option<i64>, kind: u8) -> StatedEvent {
    StatedEvent {
        after: after.map(str::to_owned),
        after_elsewhere: false,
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
                    p.position AS stated
             FROM event e JOIN event_parse p ON p.pk=e.statement_pk ORDER BY e.kind"
        ),
        [
            json!({"kind": "kind-0", "position": 10, "after": "claude-code:s~t1", "stated": -1}),
            json!({"kind": "kind-1", "position": 10, "after": "claude-code:s~t1", "stated": 10}),
        ]
    );
}

/// Many stored versions of one session restate the same messages and
/// events, as recovered copies of one file do. Selection among a version
/// that only adds statements and the statement already shown gives the
/// rows building every statement at once gives, in any order and however
/// the arrivals are flushed, including when a later version also states
/// more than the earlier ones.
#[test]
fn many_versions_restating_one_session_show_the_rows_of_one_build() {
    let stated = || Part {
        events: vec![
            event_after(Some("t0"), false, Some(1_200), 0),
            event_after(Some("t1"), true, Some(2_500), 1),
            event_after(None, false, Some(3_000), 2),
        ],
        ..stating(vec![
            turn("t0", Some(1_000), Body::Text(0)),
            turn("t1", Some(2_000), Body::Text(1)),
        ])
    };
    let longer = || {
        let mut part = stated();
        part.turns.push(turn("t2", Some(4_000), Body::Text(0)));
        part.events
            .push(event_after(Some("t2"), false, Some(4_500), 3));
        part
    };
    let world = World {
        inputs: vec![
            input("a", Route::Live, vec![stated()]),
            input("b", Route::Capture, vec![stated()]),
            input("b2", Route::Capture, vec![stated()]),
            input("b3", Route::Capture, vec![longer()]),
            input("x", Route::Export, vec![stated()]),
        ],
        ..World::default()
    };
    let w = assert_orders_agree(
        &world,
        &[
            (0..5).map(|i| part(i, 0)).collect(),
            (0..5).rev().map(|i| part(i, 0)).collect(),
            vec![part(2, 0), part(4, 0), part(0, 0), part(3, 0), part(1, 0)],
            vec![part(3, 0), part(1, 0), part(4, 0), part(2, 0), part(0, 0)],
        ],
    );
    assert_eq!(
        query(&w, "SELECT count(*) AS events FROM event"),
        [json!({"events": 4})]
    );
}

/// Versions of one session from inputs of one route state the same
/// messages: a later version joins the shown message without composing it,
/// whichever input's ID sorts first, and a version that states a message
/// differently, places it earlier or completes it is composed. Every order
/// and flush gives the rows of one build of all of them.
#[test]
fn same_route_versions_of_one_session_show_the_rows_of_one_build() {
    let stated = |body: u8| Part {
        events: vec![event_after(Some("t1"), false, Some(2_100), 0)],
        ..stating(vec![
            turn("t0", Some(1_000), Body::Text(0)),
            turn("t1", Some(2_000), Body::Text(body)),
        ])
    };
    let earlier = || {
        let mut part = stated(1);
        part.turns[0].at = Some(500);
        part
    };
    let world = World {
        inputs: vec![
            input("b", Route::Capture, vec![stated(1)]),
            input("b2", Route::Capture, vec![stated(1)]),
            input("b3", Route::Capture, vec![stated(0)]),
            input("a", Route::Capture, vec![stated(1)]),
            input("c", Route::Capture, vec![earlier()]),
        ],
        ..World::default()
    };
    assert_orders_agree(
        &world,
        &[
            (0..5).map(|i| part(i, 0)).collect(),
            (0..5).rev().map(|i| part(i, 0)).collect(),
            vec![part(1, 0), part(3, 0), part(0, 0), part(4, 0), part(2, 0)],
            vec![part(4, 0), part(2, 0), part(1, 0), part(0, 0), part(3, 0)],
        ],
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
                "SELECT m.id, m.at, chosen.order_time,
                        (SELECT p.at FROM message_parse p JOIN input_key i ON i.pk = p.input_pk
                         WHERE p.message_pk=m.pk AND i.id='a') AS stated
                 FROM message m JOIN message_parse chosen ON chosen.pk=m.statement_pk ORDER BY m.id"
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
    // Both finished and of the same text: the live statement supplies the
    // content, and the export the time and model it lacks.
    let (live, _) = message(
        "s",
        SHARED,
        &Turn {
            stop: true,
            ..turn("t0", None, Body::Text(0))
        },
    );
    let (exported, _) = message(
        "s",
        SHARED,
        &Turn {
            stop: true,
            model: Some(7),
            ..turn("t0", Some(5_000), Body::Text(0))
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
            session: "s",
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
                        in_directory: false,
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

/// How often a generated world takes each of its rarer shapes. Every world
/// comes from the one generator; a family of worlds turns some of these up,
/// so shapes that need several rare things together are generated often.
#[derive(Debug, Clone, Copy)]
struct Odds {
    /// Of ten bodies and twice this many, how many are a call, and how
    /// many a result.
    calls: u32,
    timed: f64,
    /// A timed turn has the time its place among the names gives it.
    in_order: f64,
    parent: f64,
    /// A name (a parent, a followed message, a call, a message's own ID)
    /// is in the other session.
    elsewhere: f64,
    /// An event marks where the active path ends.
    path_marker: f64,
    records_copy: f64,
    /// An input states its rows under the copy.
    in_copy: f64,
    /// The rewritten file states its rows under the copy.
    file_in_copy: f64,
    /// A part reports outcomes of background calls.
    outcomes: f64,
    /// One input holds several hundred more messages.
    long: f64,
    /// A second session records the copy.
    claimed: f64,
    /// A part's turns are a call and its result by turns, as their places
    /// among the names give them.
    paired: f64,
    /// An event follows one of the messages every input can state.
    follows_stated: f64,
    /// A part states at least this many events.
    events: usize,
    /// The live file's times are a second later than the other inputs'
    /// times for the same messages.
    live_later: f64,
    /// An input's interpretation is withdrawn: its last parse fails at the
    /// chain's start, after an older parse was shown.
    withdrawn: f64,
    /// An input was first read by another parser version.
    parsed_before: f64,
    /// An input restates whole conversations.
    restates: f64,
    /// A second export, older or newer than the first, restates the
    /// conversations.
    second_export: f64,
    /// A part states another conversation beside its own, as a joint
    /// export does.
    joint: f64,
    /// A part states a session `k` that follows the session.
    linked: f64,
}

const GENERAL: Odds = Odds {
    calls: 1,
    timed: 0.5,
    in_order: 0.3,
    parent: 0.3,
    elsewhere: 0.17,
    path_marker: 0.2,
    records_copy: 0.17,
    in_copy: 0.3,
    file_in_copy: 0.2,
    outcomes: 0.2,
    long: 0.03,
    claimed: 0.17,
    paired: 0.0,
    follows_stated: 0.3,
    events: 0,
    live_later: 0.1,
    withdrawn: 1.0 / 6.0,
    parsed_before: 1.0 / 6.0,
    restates: 1.0 / 6.0,
    second_export: 0.1,
    joint: 0.1,
    linked: 1.0 / 6.0,
};
/// A file rewritten and saved back under a copy the session records, with
/// marks of the active path.
const A_COPYS_FILE: Odds = Odds {
    timed: 0.9,
    path_marker: 0.8,
    records_copy: 0.8,
    in_copy: 0.1,
    file_in_copy: 0.9,
    claimed: 0.03,
    follows_stated: 0.9,
    events: 1,
    ..GENERAL
};
/// Calls, their results, the outcomes reported for them, and enough
/// messages between a call and its result for a stored summary state.
const BACKGROUND_CALLS: Odds = Odds {
    calls: 3,
    timed: 0.95,
    in_order: 0.9,
    in_copy: 0.05,
    outcomes: 0.8,
    long: 0.7,
    claimed: 0.03,
    paired: 0.7,
    live_later: 0.8,
    ..GENERAL
};
/// Sources that state the same messages and displace each other: a better
/// statement arriving before or after the shown one, interpretations and
/// donors withdrawn, exports newer and older than each other restating
/// whole and joint conversations, and sessions spawned or forked with a
/// copy of their history.
const SWAPS_AND_WITHDRAWALS: Odds = Odds {
    timed: 0.8,
    in_copy: 0.1,
    claimed: 0.05,
    withdrawn: 0.35,
    parsed_before: 0.5,
    restates: 0.4,
    second_export: 0.7,
    joint: 0.4,
    linked: 0.4,
    ..GENERAL
};
/// Sessions whose rows name each other's messages.
const ACROSS_SESSIONS: Odds = Odds {
    parent: 0.8,
    elsewhere: 0.5,
    path_marker: 0.6,
    in_copy: 0.5,
    claimed: 0.4,
    ..GENERAL
};

fn body(odds: Odds) -> impl Strategy<Value = Body> {
    prop_oneof![
        4 => Just(Body::Text(0)),
        3 => Just(Body::Text(1)),
        1 => Just(Body::Nothing),
        odds.calls => Just(Body::Call),
        odds.calls => Just(Body::Result),
        2 => prop::sample::subsequence(vec![0u64, 1, 2, 3], 1..=4).prop_map(Body::Blocks),
    ]
}

fn rarely() -> impl Strategy<Value = bool> {
    prop::bool::weighted(1.0 / 6.0)
}

fn turns(names: &'static [&'static str], odds: Odds) -> impl Strategy<Value = Vec<Turn>> {
    prop::collection::vec(
        (
            any::<bool>(),
            (
                prop::bool::weighted(odds.timed),
                prop::bool::weighted(odds.in_order),
                prop::sample::select(vec![1_000i64, 2_000, 3_000]),
            ),
            (body(odds), prop::bool::weighted(odds.paired)),
            any::<bool>(),
            prop::option::weighted(0.3, 0u8..2),
            prop::option::weighted(0.3, 1u64..3),
            prop::option::weighted(odds.parent, prop::bool::weighted(odds.elsewhere)),
            (
                prop::bool::weighted(odds.elsewhere),
                rarely(),
                prop::bool::weighted(odds.elsewhere / 2.0),
            ),
            0u64..8,
        ),
        names.len(),
    )
    .prop_map(move |stated| {
        names
            .iter()
            .zip(stated)
            .enumerate()
            .filter(|(_, (_, (held, ..)))| *held)
            .map(
                |(
                    place,
                    (
                        name,
                        (
                            _,
                            (timed, in_order, time),
                            (body, paired),
                            stop,
                            model,
                            output_tokens,
                            parent,
                            (call_elsewhere, native_call, id_elsewhere),
                            order,
                        ),
                    ),
                )| {
                    Turn {
                        name: (*name).to_owned(),
                        content_named: name.starts_with("user-"),
                        at: timed.then(|| {
                            if in_order {
                                1_000 * (place as i64 + 1).min(3)
                            } else {
                                time
                            }
                        }),
                        body: match (paired, place % 2) {
                            (false, _) => body,
                            (true, 0) => Body::Call,
                            (true, _) => Body::Result,
                        },
                        stop,
                        model,
                        output_tokens,
                        parent,
                        call_elsewhere,
                        id_elsewhere,
                        native_call,
                        order,
                    }
                },
            )
            .collect()
    })
}

fn events(names: &'static [&'static str], odds: Odds) -> impl Strategy<Value = Vec<StatedEvent>> {
    let followed: Vec<Option<String>> = names
        .iter()
        .chain(&["stated-by-nothing"])
        .map(|name| Some((*name).to_owned()))
        .chain([None])
        .collect();
    let stated: Vec<Option<String>> = names
        .iter()
        .filter(|name| SHARED.contains(name))
        .map(|name| Some((*name).to_owned()))
        .collect();
    prop::collection::vec(
        (
            (
                prop::sample::select(followed),
                prop::sample::select(stated),
                prop::bool::weighted(odds.follows_stated),
            ),
            prop::bool::weighted(odds.elsewhere),
            any::<bool>(),
            prop::option::of(prop::sample::select(vec![1_500i64, 2_500])),
            (prop::bool::weighted(odds.path_marker), 0u8..2),
            rarely(),
        ),
        odds.events..3,
    )
    .prop_map(|events| {
        events
            .into_iter()
            .map(
                |(
                    (any, stated, follows_stated),
                    after_elsewhere,
                    ranged,
                    at,
                    (path_marker, kind),
                    of_input,
                )| StatedEvent {
                    after: if follows_stated { stated } else { any },
                    after_elsewhere,
                    ranged,
                    at,
                    kind: if path_marker { 2 } else { kind },
                    of_input,
                },
            )
            .collect()
    })
}

fn stated_part(names: &'static [&'static str], odds: Odds) -> impl Strategy<Value = Part> {
    (
        turns(names, odds),
        prop::option::weighted(
            0.8,
            (
                rarely(),
                prop::option::weighted(0.4, 0u8..2),
                prop::bool::weighted(odds.records_copy),
                any::<bool>(),
            ),
        ),
        events(names, odds),
        prop::collection::vec(
            (
                0u8..2,
                0u8..2,
                prop::option::of(prop::sample::select(vec![1_000i64, 2_000])),
            ),
            0..2,
        ),
        prop::option::weighted(
            odds.linked,
            (
                prop::sample::select(vec![
                    LinkKind::Continuation,
                    LinkKind::Spawn,
                    LinkKind::Fork,
                ]),
                any::<bool>(),
            ),
        ),
        rarely(),
        prop::option::weighted(
            odds.outcomes,
            prop::collection::vec(
                (
                    prop::sample::select(SHARED.to_vec()),
                    rarely(),
                    any::<bool>(),
                    prop::option::of(prop::sample::select(vec![2_500i64, 3_500])),
                ),
                1..4,
            ),
        ),
        (
            prop::option::weighted(odds.joint, prop::option::weighted(0.5, 0u8..2)),
            prop::option::weighted(0.2, 0u8..2),
        ),
    )
        .prop_map(
            |(turns, header, events, documents, link, ordered, outcomes, (other, repository))| {
                Part {
                    turns,
                    header: header.map(|(subagent, title, records_copy, in_directory)| Header {
                        subagent,
                        title,
                        records_copy,
                        in_directory,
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
                        .flatten()
                        .map(|(name, native_call, failed, result_at)| Outcome {
                            name: name.to_owned(),
                            native_call,
                            failed,
                            result_at,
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
                                in_directory: false,
                            },
                        )
                    }),
                    filler: 0,
                    repository,
                }
            },
        )
}

fn stated_input(
    name: &'static str,
    route: Route,
    parts: usize,
    odds: Odds,
) -> impl Strategy<Value = Option<Input>> {
    prop::option::weighted(
        0.75,
        (
            prop::bool::weighted(odds.in_copy),
            prop::bool::weighted(odds.restates),
            prop::collection::vec(stated_part(SHARED, odds), 1..=parts),
            prop::collection::vec(stated_part(SHARED, odds), parts),
            prop::bool::weighted(odds.parsed_before),
            rarely(),
            prop::bool::weighted(odds.withdrawn),
            prop::bool::weighted(odds.live_later),
        )
            .prop_map(
                move |(
                    in_copy,
                    repeats,
                    mut parts,
                    older,
                    parsed_before,
                    reparsed,
                    fails,
                    later,
                )| {
                    if later && route == Route::Live {
                        for turn in parts.iter_mut().flat_map(|part| &mut part.turns) {
                            turn.at = turn.at.map(|at| at + 1_000);
                        }
                    }
                    // An export arrives as deliveries, and a parse that
                    // fails does so at the start of its chain: each is one
                    // part.
                    let delivered = route == Route::Export;
                    if delivered || fails {
                        parts.truncate(1);
                    }
                    Input {
                        name,
                        route,
                        session: if in_copy { "c" } else { "s" },
                        repeats,
                        older: parsed_before.then(|| older[..parts.len()].to_vec()),
                        parts,
                        reparsed,
                        delivered,
                        fails,
                    }
                },
            ),
    )
}

fn world(odds: Odds) -> impl Strategy<Value = World> {
    (
        stated_input("a", Route::Live, 2, odds),
        stated_input("b", Route::Capture, 2, odds),
        stated_input("b2", Route::Capture, 1, odds),
        stated_input("b3", Route::Capture, 1, odds),
        stated_input("x", Route::Export, 1, odds),
        // A second export, delivered before or after the first, that
        // restates the same conversations with what it holds then.
        (
            stated_input("x2", Route::Export, 1, odds),
            prop::bool::weighted(odds.second_export),
        )
            .prop_map(|(x2, present)| x2.filter(|_| present)),
        // A second session that records the copy: the copy then belongs to
        // neither when `s` records it too.
        prop::bool::weighted(odds.claimed),
        prop::bool::weighted(odds.long),
        prop::option::weighted(
            0.5,
            (
                prop::bool::weighted(odds.file_in_copy),
                prop::collection::vec(stated_part(IN_THE_FILE, odds), 3),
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
        .prop_map(|(a, b, b2, b3, x, x2, claimed_twice, long, rewritten)| {
            let mut inputs: Vec<Input> = [a, b, b2, b3, x, x2].into_iter().flatten().collect();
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
                                in_directory: false,
                            }),
                            ..Part::default()
                        }],
                    )
                });
            }
            if long {
                inputs.push(input(
                    "f",
                    Route::Capture,
                    vec![Part {
                        filler: 520,
                        ..Part::default()
                    }],
                ));
            }
            World {
                inputs,
                rewritten: rewritten.map(|(in_copy, contents, revisions)| Rewritten {
                    session: if in_copy { "c" } else { "s" },
                    contents,
                    revisions,
                }),
            }
        })
}

fn worlds() -> impl Strategy<Value = World> {
    prop_oneof![
        5 => world(GENERAL),
        1 => world(A_COPYS_FILE),
        1 => world(BACKGROUND_CALLS),
        1 => world(ACROSS_SESSIONS),
        2 => world(SWAPS_AND_WITHDRAWALS),
    ]
}

/// One generated case: a world, the order its arrivals take, and what
/// happens around them.
type Case = (
    World,
    Vec<u32>,
    Vec<bool>,
    Vec<bool>,
    Option<(usize, &'static str)>,
);

fn case() -> impl Strategy<Value = Case> {
    (
        worlds(),
        prop::collection::vec(any::<u32>(), 16),
        prop::collection::vec(any::<bool>(), 8),
        prop::collection::vec(any::<bool>(), 8),
        prop::option::of((
            0usize..16,
            prop::sample::select(vec!["parse", "summary", "live", "capture_facts", "search"]),
        )),
    )
}

/// The world stored in the generated order, under the generated schedule
/// and with the summaries derived after every arrival, and in the reverse
/// of its inputs' order without a flush between, holds the rows of one
/// build of its final parses.
fn same_rows_in_any_order(
    (world, priorities, flush, derive, recompute): Case,
) -> std::result::Result<(), TestCaseError> {
    prop_assume!(!world.ops().is_empty());
    let reference = built_once(&world);
    let order = world.ops_by(&priorities);
    let reversed: Vec<u32> = (0..16).rev().collect();
    for (order, schedule) in [
        (
            order.clone(),
            Schedule {
                flush,
                derive,
                recompute,
                deferred: vec![false],
            },
        ),
        // The same order with the summaries derived after every arrival:
        // a summary computed before a later arrival is what goes stale.
        (
            order,
            Schedule {
                flush: vec![true],
                derive: vec![true],
                recompute: None,
                deferred: vec![false],
            },
        ),
        (
            world.ops_by(&reversed),
            Schedule {
                flush: vec![false],
                derive: vec![false],
                recompute: None,
                deferred: vec![false],
            },
        ),
    ] {
        let other = stored(&world, &order, &schedule);
        let found = differences(&reference, &other);
        prop_assert!(found.is_empty(), "{:?}, {:?}\n{}", order, schedule, found);
    }
    Ok(())
}

/// The world stored in the generated order, with the composition of the
/// transactions after the generated arrivals left pending and composed by a
/// later transaction or the writer's next open, holds the rows of one build
/// of its final parses.
fn same_rows_with_composition_deferred(
    (world, priorities, flush, derive, _): Case,
    deferred: Vec<bool>,
) -> std::result::Result<(), TestCaseError> {
    prop_assume!(!world.ops().is_empty());
    let reference = built_once(&world);
    let order = world.ops_by(&priorities);
    let schedule = Schedule {
        flush,
        derive,
        recompute: None,
        deferred,
    };
    let other = stored(&world, &order, &schedule);
    let found = differences(&reference, &other);
    prop_assert!(found.is_empty(), "{:?}, {:?}\n{}", order, schedule, found);
    Ok(())
}

/// What differs between the rows the writer's composition stored for each
/// component of `w` and the rows that component's statements compose to
/// apart from the writer, on a read connection
/// ([`crate::writer::session_rows::component`]), as text; empty when
/// nothing does.
pub(super) fn composed_apart_differences(
    w: &TestArchive,
    unmarked_only: bool,
    every_seed: bool,
) -> String {
    use crate::writer::session_rows::component::{
        ComposeInput, compose_component, read_message, stored,
    };
    let conn = crate::archive::open_read(&w.archive.index_db()).unwrap();
    let names: Vec<String> = conn
        .prepare(
            "SELECT session_id FROM message_parse UNION SELECT session_id FROM session_parse
             UNION SELECT session_id FROM event_parse WHERE session_id IS NOT NULL
             UNION SELECT parent_id FROM link_parse UNION SELECT child_id FROM link_parse
             UNION SELECT id FROM session",
        )
        .unwrap()
        .query_map([], |r| r.get(0))
        .unwrap()
        .collect::<rusqlite::Result<_>>()
        .unwrap();
    // With `every_seed`, every session is a seed of its own: the component
    // found from any of its sessions must cover what composing it changes.
    let mut found = String::new();
    let mut covered = BTreeSet::new();
    for name in names {
        if !every_seed && covered.contains(&name) {
            continue;
        }
        let input = ComposeInput::of(&conn, [name]).unwrap();
        covered.extend(input.names().iter().cloned());
        if unmarked_only && input.is_marked() {
            continue;
        }
        let composed = compose_component(&input).unwrap();
        let stored = stored(&conn, &composed).unwrap();
        let held = stored.rows;
        fn differ<K: Ord + std::fmt::Debug, V: PartialEq + std::fmt::Debug>(
            what: &str,
            composed: &BTreeMap<K, V>,
            held: &BTreeMap<K, V>,
            found: &mut String,
        ) {
            for key in composed.keys().chain(held.keys()).collect::<BTreeSet<_>>() {
                let (a, b) = (composed.get(key), held.get(key));
                if a != b {
                    found.push_str(&format!(
                        "{what} {key:?}:\n  composed {a:?}\n  stored   {b:?}\n"
                    ));
                }
            }
        }
        differ("session", &composed.sessions, &held.sessions, &mut found);
        for id in composed
            .messages
            .keys()
            .chain(stored.messages.keys())
            .collect::<BTreeSet<_>>()
        {
            let a = composed
                .messages
                .contains_key(id)
                .then(|| composed.messages.get(id).unwrap());
            let b = stored
                .messages
                .get(id)
                .map(|&pk| read_message(&conn, pk).unwrap());
            if a != b {
                found.push_str(&format!(
                    "message {id:?}:\n  composed {a:?}\n  stored   {b:?}\n"
                ));
            }
        }
        differ("member", &composed.members, &held.members, &mut found);
        differ("event", &composed.events, &held.events, &mut found);
        differ(
            "event name",
            &composed.event_names,
            &held.event_names,
            &mut found,
        );
        differ("relation", &composed.relations, &held.relations, &mut found);
    }
    found
}

/// The world stored in the generated order, under the generated schedule,
/// holds for each component the rows its statements compose to apart from
/// the writer.
fn composition_apart_gives_the_stored_rows(
    (world, priorities, flush, derive, _): Case,
) -> std::result::Result<(), TestCaseError> {
    prop_assume!(!world.ops().is_empty());
    let order = world.ops_by(&priorities);
    let schedule = Schedule {
        flush,
        derive,
        recompute: None,
        deferred: vec![false],
    };
    let w = stored(&world, &order, &schedule);
    let found = composed_apart_differences(&w, false, true);
    prop_assert!(found.is_empty(), "{:?}, {:?}\n{}", order, schedule, found);
    Ok(())
}

/// The minimal cases proptest saved in
/// `proptest-regressions/writer/tests/arrival_orders.txt`, kept as named
/// examples so they run whatever seed the property draws from.
mod saved_cases {
    use super::*;

    /// A live file states a call, then a part that holds only a header. (saved as `cc 5b62912b3537…`)
    #[test]
    fn a_call_then_a_part_holding_only_a_header() {
        same_rows_in_any_order((
            World {
                inputs: vec![Input {
                    name: "a",
                    route: Route::Live,
                    session: "s",
                    repeats: false,
                    parts: vec![
                        Part {
                            turns: vec![Turn {
                                name: "t3".into(),
                                content_named: false,
                                at: None,
                                body: Body::Call,
                                stop: false,
                                model: None,
                                output_tokens: None,
                                parent: None,
                                call_elsewhere: false,
                                native_call: false,
                                order: 0,
                                id_elsewhere: false,
                            }],
                            header: None,
                            events: vec![],
                            documents: vec![],
                            link: None,
                            ordered: false,
                            outcomes: vec![],
                            other_session: None,
                            filler: 0,
                            repository: None,
                        },
                        Part {
                            turns: vec![],
                            header: Some(Header {
                                subagent: false,
                                title: None,
                                records_copy: false,
                                in_directory: false,
                            }),
                            events: vec![],
                            documents: vec![],
                            link: None,
                            ordered: false,
                            outcomes: vec![],
                            other_session: None,
                            filler: 0,
                            repository: None,
                        },
                    ],
                    older: None,
                    reparsed: false,
                    delivered: false,
                    fails: false,
                }],
                rewritten: None,
            },
            vec![0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            vec![false, false, false, false, false, false, false, false],
            vec![false, false, false, false, false, false, false, false],
            None,
        ))
        .unwrap();
    }

    /// An export restates a captured message and names its parent in the copy, beside a session that records the copy. (saved as `cc 85b8f63f02d0…`)
    #[test]
    fn an_export_restating_a_captured_message_whose_parent_is_in_the_copy() {
        same_rows_in_any_order((
            World {
                inputs: vec![
                    Input {
                        name: "b2",
                        route: Route::Capture,
                        session: "s",
                        repeats: false,
                        parts: vec![Part {
                            turns: vec![Turn {
                                name: "t2".into(),
                                content_named: false,
                                at: None,
                                body: Body::Text(0),
                                stop: false,
                                model: None,
                                output_tokens: None,
                                parent: None,
                                call_elsewhere: false,
                                native_call: false,
                                order: 0,
                                id_elsewhere: false,
                            }],
                            header: None,
                            events: vec![],
                            documents: vec![],
                            link: None,
                            ordered: false,
                            outcomes: vec![],
                            other_session: None,
                            filler: 0,
                            repository: None,
                        }],
                        older: None,
                        reparsed: false,
                        delivered: false,
                        fails: false,
                    },
                    Input {
                        name: "x",
                        route: Route::Export,
                        session: "s",
                        repeats: false,
                        parts: vec![Part {
                            turns: vec![Turn {
                                name: "t2".into(),
                                content_named: false,
                                at: None,
                                body: Body::Text(0),
                                stop: false,
                                model: None,
                                output_tokens: None,
                                parent: Some(true),
                                call_elsewhere: false,
                                native_call: false,
                                order: 0,
                                id_elsewhere: false,
                            }],
                            header: None,
                            events: vec![],
                            documents: vec![],
                            link: None,
                            ordered: false,
                            outcomes: vec![],
                            other_session: None,
                            filler: 0,
                            repository: None,
                        }],
                        older: None,
                        reparsed: false,
                        delivered: false,
                        fails: false,
                    },
                    Input {
                        name: "o",
                        route: Route::Live,
                        session: "o",
                        repeats: false,
                        parts: vec![Part {
                            turns: vec![],
                            header: Some(Header {
                                subagent: false,
                                title: None,
                                records_copy: true,
                                in_directory: false,
                            }),
                            events: vec![],
                            documents: vec![],
                            link: None,
                            ordered: false,
                            outcomes: vec![],
                            other_session: None,
                            filler: 0,
                            repository: None,
                        }],
                        older: None,
                        reparsed: false,
                        delivered: false,
                        fails: false,
                    },
                ],
                rewritten: None,
            },
            vec![0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            vec![false, false, false, false, false, false, false, false],
            vec![false, false, false, false, false, false, false, false],
            None,
        ))
        .unwrap();
    }

    /// A reparsed capture of `s` and a delivered export of the copy first read by another parser version, beside a rewritten file. (saved as `cc efaae6d2227e…`)
    #[test]
    fn a_reparsed_capture_and_a_delivered_export_of_the_copy_read_first_by_another_parser() {
        same_rows_in_any_order((
            World {
                inputs: vec![
                    Input {
                        name: "b3",
                        route: Route::Capture,
                        session: "s",
                        repeats: false,
                        parts: vec![Part {
                            turns: vec![Turn {
                                name: "t2".into(),
                                content_named: false,
                                at: None,
                                body: Body::Call,
                                stop: true,
                                model: None,
                                output_tokens: Some(2),
                                parent: Some(false),
                                call_elsewhere: false,
                                id_elsewhere: false,
                                native_call: false,
                                order: 2,
                            }],
                            header: None,
                            events: vec![StatedEvent {
                                after: Some("t0".into()),
                                after_elsewhere: false,
                                ranged: true,
                                at: None,
                                kind: 0,
                                of_input: false,
                            }],
                            documents: vec![Doc {
                                id: 0,
                                text: 0,
                                time: None,
                            }],
                            link: Some((LinkKind::Continuation, false)),
                            ordered: false,
                            outcomes: vec![],
                            other_session: None,
                            filler: 0,
                            repository: Some(1),
                        }],
                        older: None,
                        reparsed: true,
                        delivered: false,
                        fails: false,
                    },
                    Input {
                        name: "x",
                        route: Route::Export,
                        session: "c",
                        repeats: false,
                        parts: vec![Part {
                            turns: vec![Turn {
                                name: "t1".into(),
                                content_named: false,
                                at: Some(1000),
                                body: Body::Text(0),
                                stop: true,
                                model: Some(0),
                                output_tokens: Some(1),
                                parent: Some(false),
                                call_elsewhere: false,
                                id_elsewhere: true,
                                native_call: false,
                                order: 4,
                            }],
                            header: Some(Header {
                                subagent: false,
                                title: None,
                                records_copy: false,
                                in_directory: false,
                            }),
                            events: vec![],
                            documents: vec![Doc {
                                id: 0,
                                text: 0,
                                time: Some(2000),
                            }],
                            link: None,
                            ordered: false,
                            outcomes: vec![],
                            other_session: None,
                            filler: 0,
                            repository: None,
                        }],
                        older: Some(vec![Part {
                            turns: vec![
                                Turn {
                                    name: "t0".into(),
                                    content_named: false,
                                    at: Some(1000),
                                    body: Body::Text(0),
                                    stop: true,
                                    model: Some(1),
                                    output_tokens: None,
                                    parent: None,
                                    call_elsewhere: false,
                                    id_elsewhere: false,
                                    native_call: true,
                                    order: 2,
                                },
                                Turn {
                                    name: "t1".into(),
                                    content_named: false,
                                    at: None,
                                    body: Body::Text(0),
                                    stop: false,
                                    model: None,
                                    output_tokens: None,
                                    parent: Some(true),
                                    call_elsewhere: false,
                                    id_elsewhere: true,
                                    native_call: false,
                                    order: 0,
                                },
                                Turn {
                                    name: "t3".into(),
                                    content_named: false,
                                    at: Some(2000),
                                    body: Body::Result,
                                    stop: true,
                                    model: None,
                                    output_tokens: None,
                                    parent: None,
                                    call_elsewhere: false,
                                    id_elsewhere: false,
                                    native_call: false,
                                    order: 7,
                                },
                            ],
                            header: Some(Header {
                                subagent: true,
                                title: None,
                                records_copy: false,
                                in_directory: false,
                            }),
                            events: vec![
                                StatedEvent {
                                    after: Some("t3".into()),
                                    after_elsewhere: false,
                                    ranged: true,
                                    at: Some(2500),
                                    kind: 0,
                                    of_input: false,
                                },
                                StatedEvent {
                                    after: Some("stated-by-nothing".into()),
                                    after_elsewhere: false,
                                    ranged: true,
                                    at: Some(2500),
                                    kind: 0,
                                    of_input: true,
                                },
                            ],
                            documents: vec![Doc {
                                id: 1,
                                text: 1,
                                time: None,
                            }],
                            link: None,
                            ordered: false,
                            outcomes: vec![],
                            other_session: None,
                            filler: 0,
                            repository: None,
                        }]),
                        reparsed: false,
                        delivered: true,
                        fails: false,
                    },
                ],
                rewritten: Some(Rewritten {
                    session: "s",
                    contents: vec![
                        Part {
                            turns: vec![],
                            header: None,
                            events: vec![
                                StatedEvent {
                                    after: Some("t1".into()),
                                    after_elsewhere: false,
                                    ranged: false,
                                    at: Some(1500),
                                    kind: 0,
                                    of_input: false,
                                },
                                StatedEvent {
                                    after: Some("t1".into()),
                                    after_elsewhere: true,
                                    ranged: false,
                                    at: None,
                                    kind: 0,
                                    of_input: false,
                                },
                            ],
                            documents: vec![],
                            link: None,
                            ordered: true,
                            outcomes: vec![],
                            other_session: None,
                            filler: 0,
                            repository: None,
                        },
                        Part {
                            turns: vec![
                                Turn {
                                    name: "user-00-0".into(),
                                    content_named: true,
                                    at: None,
                                    body: Body::Result,
                                    stop: false,
                                    model: None,
                                    output_tokens: None,
                                    parent: Some(true),
                                    call_elsewhere: false,
                                    id_elsewhere: false,
                                    native_call: false,
                                    order: 7,
                                },
                                Turn {
                                    name: "t0".into(),
                                    content_named: false,
                                    at: Some(3000),
                                    body: Body::Text(0),
                                    stop: false,
                                    model: None,
                                    output_tokens: None,
                                    parent: Some(true),
                                    call_elsewhere: false,
                                    id_elsewhere: false,
                                    native_call: false,
                                    order: 2,
                                },
                            ],
                            header: Some(Header {
                                subagent: false,
                                title: None,
                                records_copy: true,
                                in_directory: true,
                            }),
                            events: vec![
                                StatedEvent {
                                    after: Some("t1".into()),
                                    after_elsewhere: true,
                                    ranged: true,
                                    at: Some(1500),
                                    kind: 1,
                                    of_input: false,
                                },
                                StatedEvent {
                                    after: Some("t0".into()),
                                    after_elsewhere: false,
                                    ranged: false,
                                    at: None,
                                    kind: 1,
                                    of_input: false,
                                },
                            ],
                            documents: vec![Doc {
                                id: 1,
                                text: 1,
                                time: None,
                            }],
                            link: None,
                            ordered: false,
                            outcomes: vec![],
                            other_session: None,
                            filler: 0,
                            repository: None,
                        },
                        Part {
                            turns: vec![],
                            header: Some(Header {
                                subagent: true,
                                title: None,
                                records_copy: false,
                                in_directory: false,
                            }),
                            events: vec![
                                StatedEvent {
                                    after: Some("t1".into()),
                                    after_elsewhere: false,
                                    ranged: false,
                                    at: Some(1500),
                                    kind: 2,
                                    of_input: true,
                                },
                                StatedEvent {
                                    after: Some("user-00-0".into()),
                                    after_elsewhere: false,
                                    ranged: true,
                                    at: Some(2500),
                                    kind: 0,
                                    of_input: false,
                                },
                            ],
                            documents: vec![Doc {
                                id: 0,
                                text: 0,
                                time: None,
                            }],
                            link: Some((LinkKind::Continuation, false)),
                            ordered: false,
                            outcomes: vec![],
                            other_session: None,
                            filler: 0,
                            repository: Some(0),
                        },
                    ],
                    revisions: vec![0, 1, 0, 1],
                }),
            },
            vec![
                3259283791, 954913340, 23193632, 2035159817, 2245079816, 1304344221, 1573892175,
                2073942899, 3605446553, 2381870695, 1888265780, 2477710037, 3844877116, 3792191284,
                271185709, 3243991487,
            ],
            vec![true, false, false, true, true, true, false, true],
            vec![false, true, true, false, false, false, true, true],
            None,
        ))
        .unwrap();
    }

    /// Five inputs across `s`, the copy and `o`, one parse failing at its start, background-call outcomes and a rewritten file, with the summary group recomputed first. (saved as `cc 3fca79da0eb2…`)
    #[test]
    fn a_failing_parse_and_background_outcomes_with_the_summary_group_recomputed() {
        same_rows_in_any_order((
            World {
                inputs: vec![
                    Input {
                        name: "a",
                        route: Route::Live,
                        session: "s",
                        repeats: false,
                        parts: vec![Part {
                            turns: vec![],
                            header: None,
                            events: vec![],
                            documents: vec![],
                            link: None,
                            ordered: false,
                            outcomes: vec![],
                            other_session: None,
                            filler: 0,
                            repository: None,
                        }],
                        older: None,
                        reparsed: false,
                        delivered: false,
                        fails: true,
                    },
                    Input {
                        name: "b",
                        route: Route::Capture,
                        session: "s",
                        repeats: false,
                        parts: vec![
                            Part {
                                turns: vec![
                                    Turn {
                                        name: "t1".into(),
                                        content_named: false,
                                        at: None,
                                        body: Body::Text(1),
                                        stop: true,
                                        model: None,
                                        output_tokens: None,
                                        parent: Some(false),
                                        call_elsewhere: false,
                                        id_elsewhere: false,
                                        native_call: false,
                                        order: 6,
                                    },
                                    Turn {
                                        name: "t2".into(),
                                        content_named: false,
                                        at: None,
                                        body: Body::Call,
                                        stop: false,
                                        model: None,
                                        output_tokens: None,
                                        parent: Some(false),
                                        call_elsewhere: false,
                                        id_elsewhere: false,
                                        native_call: false,
                                        order: 6,
                                    },
                                    Turn {
                                        name: "t3".into(),
                                        content_named: false,
                                        at: None,
                                        body: Body::Text(0),
                                        stop: true,
                                        model: None,
                                        output_tokens: Some(1),
                                        parent: Some(true),
                                        call_elsewhere: true,
                                        id_elsewhere: true,
                                        native_call: false,
                                        order: 5,
                                    },
                                ],
                                header: Some(Header {
                                    subagent: true,
                                    title: None,
                                    records_copy: false,
                                    in_directory: true,
                                }),
                                events: vec![
                                    StatedEvent {
                                        after: Some("t3".into()),
                                        after_elsewhere: false,
                                        ranged: false,
                                        at: None,
                                        kind: 2,
                                        of_input: false,
                                    },
                                    StatedEvent {
                                        after: Some("t3".into()),
                                        after_elsewhere: false,
                                        ranged: true,
                                        at: Some(2500),
                                        kind: 1,
                                        of_input: true,
                                    },
                                ],
                                documents: vec![],
                                link: None,
                                ordered: false,
                                outcomes: vec![
                                    Outcome {
                                        name: "t3".into(),
                                        native_call: false,
                                        failed: true,
                                        result_at: Some(3500),
                                    },
                                    Outcome {
                                        name: "t1".into(),
                                        native_call: true,
                                        failed: true,
                                        result_at: Some(2500),
                                    },
                                ],
                                other_session: None,
                                filler: 0,
                                repository: None,
                            },
                            Part {
                                turns: vec![
                                    Turn {
                                        name: "t0".into(),
                                        content_named: false,
                                        at: Some(3000),
                                        body: Body::Text(1),
                                        stop: true,
                                        model: None,
                                        output_tokens: None,
                                        parent: None,
                                        call_elsewhere: true,
                                        id_elsewhere: false,
                                        native_call: false,
                                        order: 5,
                                    },
                                    Turn {
                                        name: "t3".into(),
                                        content_named: false,
                                        at: None,
                                        body: Body::Text(1),
                                        stop: true,
                                        model: None,
                                        output_tokens: None,
                                        parent: Some(true),
                                        call_elsewhere: false,
                                        id_elsewhere: false,
                                        native_call: false,
                                        order: 1,
                                    },
                                ],
                                header: Some(Header {
                                    subagent: false,
                                    title: Some(0),
                                    records_copy: false,
                                    in_directory: false,
                                }),
                                events: vec![
                                    StatedEvent {
                                        after: Some("t3".into()),
                                        after_elsewhere: true,
                                        ranged: true,
                                        at: None,
                                        kind: 2,
                                        of_input: true,
                                    },
                                    StatedEvent {
                                        after: Some("stated-by-nothing".into()),
                                        after_elsewhere: true,
                                        ranged: false,
                                        at: Some(2500),
                                        kind: 2,
                                        of_input: true,
                                    },
                                ],
                                documents: vec![Doc {
                                    id: 1,
                                    text: 1,
                                    time: None,
                                }],
                                link: None,
                                ordered: false,
                                outcomes: vec![],
                                other_session: None,
                                filler: 0,
                                repository: Some(0),
                            },
                        ],
                        older: None,
                        reparsed: false,
                        delivered: false,
                        fails: false,
                    },
                    Input {
                        name: "b3",
                        route: Route::Capture,
                        session: "c",
                        repeats: false,
                        parts: vec![Part {
                            turns: vec![
                                Turn {
                                    name: "t0".into(),
                                    content_named: false,
                                    at: Some(3000),
                                    body: Body::Nothing,
                                    stop: true,
                                    model: Some(0),
                                    output_tokens: None,
                                    parent: Some(true),
                                    call_elsewhere: false,
                                    id_elsewhere: false,
                                    native_call: false,
                                    order: 0,
                                },
                                Turn {
                                    name: "t1".into(),
                                    content_named: false,
                                    at: None,
                                    body: Body::Call,
                                    stop: false,
                                    model: None,
                                    output_tokens: None,
                                    parent: Some(false),
                                    call_elsewhere: false,
                                    id_elsewhere: false,
                                    native_call: false,
                                    order: 6,
                                },
                                Turn {
                                    name: "t2".into(),
                                    content_named: false,
                                    at: Some(3000),
                                    body: Body::Text(0),
                                    stop: false,
                                    model: Some(0),
                                    output_tokens: None,
                                    parent: Some(false),
                                    call_elsewhere: false,
                                    id_elsewhere: false,
                                    native_call: false,
                                    order: 3,
                                },
                            ],
                            header: Some(Header {
                                subagent: false,
                                title: None,
                                records_copy: false,
                                in_directory: false,
                            }),
                            events: vec![],
                            documents: vec![Doc {
                                id: 0,
                                text: 0,
                                time: Some(2000),
                            }],
                            link: None,
                            ordered: false,
                            outcomes: vec![],
                            other_session: None,
                            filler: 0,
                            repository: Some(1),
                        }],
                        older: None,
                        reparsed: false,
                        delivered: false,
                        fails: false,
                    },
                    Input {
                        name: "x",
                        route: Route::Export,
                        session: "c",
                        repeats: false,
                        parts: vec![Part {
                            turns: vec![Turn {
                                name: "t2".into(),
                                content_named: false,
                                at: None,
                                body: Body::Nothing,
                                stop: false,
                                model: None,
                                output_tokens: None,
                                parent: Some(false),
                                call_elsewhere: false,
                                id_elsewhere: false,
                                native_call: false,
                                order: 4,
                            }],
                            header: Some(Header {
                                subagent: false,
                                title: None,
                                records_copy: false,
                                in_directory: true,
                            }),
                            events: vec![],
                            documents: vec![Doc {
                                id: 0,
                                text: 0,
                                time: Some(1000),
                            }],
                            link: None,
                            ordered: false,
                            outcomes: vec![],
                            other_session: None,
                            filler: 0,
                            repository: Some(0),
                        }],
                        older: None,
                        reparsed: false,
                        delivered: true,
                        fails: false,
                    },
                    Input {
                        name: "o",
                        route: Route::Live,
                        session: "o",
                        repeats: false,
                        parts: vec![Part {
                            turns: vec![],
                            header: Some(Header {
                                subagent: false,
                                title: None,
                                records_copy: true,
                                in_directory: false,
                            }),
                            events: vec![],
                            documents: vec![],
                            link: None,
                            ordered: false,
                            outcomes: vec![],
                            other_session: None,
                            filler: 0,
                            repository: None,
                        }],
                        older: None,
                        reparsed: false,
                        delivered: false,
                        fails: false,
                    },
                ],
                rewritten: Some(Rewritten {
                    session: "s",
                    contents: vec![
                        Part {
                            turns: vec![Turn {
                                name: "t0".into(),
                                content_named: false,
                                at: Some(3000),
                                body: Body::Text(0),
                                stop: false,
                                model: None,
                                output_tokens: None,
                                parent: Some(false),
                                call_elsewhere: false,
                                id_elsewhere: false,
                                native_call: false,
                                order: 1,
                            }],
                            header: Some(Header {
                                subagent: false,
                                title: Some(1),
                                records_copy: false,
                                in_directory: true,
                            }),
                            events: vec![StatedEvent {
                                after: Some("user-01-0".into()),
                                after_elsewhere: false,
                                ranged: false,
                                at: Some(1500),
                                kind: 2,
                                of_input: false,
                            }],
                            documents: vec![Doc {
                                id: 0,
                                text: 0,
                                time: None,
                            }],
                            link: None,
                            ordered: false,
                            outcomes: vec![],
                            other_session: None,
                            filler: 0,
                            repository: None,
                        },
                        Part {
                            turns: vec![
                                Turn {
                                    name: "user-01-0".into(),
                                    content_named: true,
                                    at: None,
                                    body: Body::Nothing,
                                    stop: true,
                                    model: None,
                                    output_tokens: None,
                                    parent: Some(false),
                                    call_elsewhere: false,
                                    id_elsewhere: false,
                                    native_call: false,
                                    order: 6,
                                },
                                Turn {
                                    name: "t0".into(),
                                    content_named: false,
                                    at: Some(3000),
                                    body: Body::Text(0),
                                    stop: false,
                                    model: None,
                                    output_tokens: Some(2),
                                    parent: Some(false),
                                    call_elsewhere: false,
                                    id_elsewhere: true,
                                    native_call: true,
                                    order: 1,
                                },
                            ],
                            header: Some(Header {
                                subagent: false,
                                title: None,
                                records_copy: false,
                                in_directory: false,
                            }),
                            events: vec![StatedEvent {
                                after: Some("stated-by-nothing".into()),
                                after_elsewhere: true,
                                ranged: true,
                                at: None,
                                kind: 0,
                                of_input: false,
                            }],
                            documents: vec![],
                            link: None,
                            ordered: false,
                            outcomes: vec![
                                Outcome {
                                    name: "t1".into(),
                                    native_call: false,
                                    failed: true,
                                    result_at: Some(2500),
                                },
                                Outcome {
                                    name: "t0".into(),
                                    native_call: false,
                                    failed: true,
                                    result_at: Some(2500),
                                },
                            ],
                            other_session: None,
                            filler: 0,
                            repository: None,
                        },
                        Part {
                            turns: vec![Turn {
                                name: "user-01-0".into(),
                                content_named: true,
                                at: None,
                                body: Body::Text(0),
                                stop: true,
                                model: Some(0),
                                output_tokens: Some(2),
                                parent: Some(false),
                                call_elsewhere: true,
                                id_elsewhere: false,
                                native_call: false,
                                order: 1,
                            }],
                            header: Some(Header {
                                subagent: false,
                                title: None,
                                records_copy: false,
                                in_directory: true,
                            }),
                            events: vec![],
                            documents: vec![Doc {
                                id: 1,
                                text: 0,
                                time: None,
                            }],
                            link: None,
                            ordered: false,
                            outcomes: vec![],
                            other_session: None,
                            filler: 0,
                            repository: None,
                        },
                    ],
                    revisions: vec![0, 1],
                }),
            },
            vec![
                2807183448, 51927968, 1371551245, 3620243750, 3105088876, 4281170604, 1984865180,
                2358461812, 143784858, 4234070207, 449582275, 3736696823, 498652160, 527402797,
                3172327773, 656297550,
            ],
            vec![true, false, true, true, false, false, false, false],
            vec![true, false, false, false, true, false, false, true],
            Some((0, "summary")),
        ))
        .unwrap();
    }

    /// A capture of the copy first read by another parser version, a reparsed delivered export and a session recording the copy. (saved as `cc 6c11faae7aa4…`)
    #[test]
    fn a_capture_of_the_copy_read_first_by_another_parser_and_a_reparsed_export() {
        same_rows_in_any_order((
            World {
                inputs: vec![
                    Input {
                        name: "a",
                        route: Route::Live,
                        session: "s",
                        repeats: false,
                        parts: vec![
                            Part {
                                turns: vec![Turn {
                                    name: "t0".into(),
                                    content_named: false,
                                    at: None,
                                    body: Body::Text(0),
                                    stop: false,
                                    model: None,
                                    output_tokens: None,
                                    parent: None,
                                    call_elsewhere: false,
                                    id_elsewhere: false,
                                    native_call: false,
                                    order: 0,
                                }],
                                header: None,
                                events: vec![],
                                documents: vec![],
                                link: None,
                                ordered: false,
                                outcomes: vec![],
                                other_session: None,
                                filler: 0,
                                repository: None,
                            },
                            Part {
                                turns: vec![],
                                header: Some(Header {
                                    subagent: false,
                                    title: None,
                                    records_copy: true,
                                    in_directory: false,
                                }),
                                events: vec![],
                                documents: vec![],
                                link: None,
                                ordered: false,
                                outcomes: vec![],
                                other_session: None,
                                filler: 0,
                                repository: None,
                            },
                        ],
                        older: None,
                        reparsed: false,
                        delivered: false,
                        fails: false,
                    },
                    Input {
                        name: "b",
                        route: Route::Capture,
                        session: "c",
                        repeats: false,
                        parts: vec![Part {
                            turns: vec![
                                Turn {
                                    name: "t0".into(),
                                    content_named: false,
                                    at: Some(1000),
                                    body: Body::Text(1),
                                    stop: false,
                                    model: None,
                                    output_tokens: Some(2),
                                    parent: Some(true),
                                    call_elsewhere: true,
                                    id_elsewhere: false,
                                    native_call: false,
                                    order: 4,
                                },
                                Turn {
                                    name: "t1".into(),
                                    content_named: false,
                                    at: Some(2000),
                                    body: Body::Call,
                                    stop: true,
                                    model: None,
                                    output_tokens: Some(2),
                                    parent: Some(false),
                                    call_elsewhere: true,
                                    id_elsewhere: false,
                                    native_call: false,
                                    order: 7,
                                },
                                Turn {
                                    name: "t2".into(),
                                    content_named: false,
                                    at: Some(1000),
                                    body: Body::Text(0),
                                    stop: true,
                                    model: None,
                                    output_tokens: None,
                                    parent: Some(false),
                                    call_elsewhere: true,
                                    id_elsewhere: false,
                                    native_call: true,
                                    order: 3,
                                },
                            ],
                            header: Some(Header {
                                subagent: true,
                                title: None,
                                records_copy: false,
                                in_directory: true,
                            }),
                            events: vec![StatedEvent {
                                after: Some("t0".into()),
                                after_elsewhere: true,
                                ranged: true,
                                at: Some(2500),
                                kind: 2,
                                of_input: false,
                            }],
                            documents: vec![Doc {
                                id: 1,
                                text: 1,
                                time: Some(1000),
                            }],
                            link: None,
                            ordered: false,
                            outcomes: vec![],
                            other_session: None,
                            filler: 0,
                            repository: None,
                        }],
                        older: Some(vec![Part {
                            turns: vec![
                                Turn {
                                    name: "t1".into(),
                                    content_named: false,
                                    at: None,
                                    body: Body::Blocks(vec![1]),
                                    stop: false,
                                    model: None,
                                    output_tokens: None,
                                    parent: Some(true),
                                    call_elsewhere: true,
                                    id_elsewhere: false,
                                    native_call: false,
                                    order: 1,
                                },
                                Turn {
                                    name: "t3".into(),
                                    content_named: false,
                                    at: Some(3000),
                                    body: Body::Text(0),
                                    stop: true,
                                    model: None,
                                    output_tokens: Some(1),
                                    parent: Some(true),
                                    call_elsewhere: false,
                                    id_elsewhere: false,
                                    native_call: false,
                                    order: 4,
                                },
                            ],
                            header: Some(Header {
                                subagent: false,
                                title: None,
                                records_copy: true,
                                in_directory: false,
                            }),
                            events: vec![],
                            documents: vec![],
                            link: None,
                            ordered: false,
                            outcomes: vec![],
                            other_session: None,
                            filler: 0,
                            repository: None,
                        }]),
                        reparsed: false,
                        delivered: false,
                        fails: false,
                    },
                    Input {
                        name: "x",
                        route: Route::Export,
                        session: "c",
                        repeats: false,
                        parts: vec![Part {
                            turns: vec![Turn {
                                name: "t2".into(),
                                content_named: false,
                                at: Some(3000),
                                body: Body::Text(0),
                                stop: true,
                                model: Some(0),
                                output_tokens: None,
                                parent: Some(true),
                                call_elsewhere: false,
                                id_elsewhere: true,
                                native_call: false,
                                order: 0,
                            }],
                            header: Some(Header {
                                subagent: true,
                                title: Some(0),
                                records_copy: true,
                                in_directory: true,
                            }),
                            events: vec![],
                            documents: vec![],
                            link: None,
                            ordered: false,
                            outcomes: vec![],
                            other_session: None,
                            filler: 0,
                            repository: None,
                        }],
                        older: None,
                        reparsed: true,
                        delivered: true,
                        fails: false,
                    },
                    Input {
                        name: "o",
                        route: Route::Live,
                        session: "o",
                        repeats: false,
                        parts: vec![Part {
                            turns: vec![],
                            header: Some(Header {
                                subagent: false,
                                title: None,
                                records_copy: true,
                                in_directory: false,
                            }),
                            events: vec![],
                            documents: vec![],
                            link: None,
                            ordered: false,
                            outcomes: vec![],
                            other_session: None,
                            filler: 0,
                            repository: None,
                        }],
                        older: None,
                        reparsed: false,
                        delivered: false,
                        fails: false,
                    },
                ],
                rewritten: None,
            },
            vec![
                2488183091, 3548353285, 3358318094, 159977615, 482422093, 4249056697, 1118188243,
                120161316, 1427339350, 412925854, 3398286079, 3572542662, 2506978776, 3588746953,
                1223635092, 3079413697,
            ],
            vec![false, true, true, true, false, true, true, true],
            vec![false, true, true, false, true, true, true, false],
            None,
        ))
        .unwrap();
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    /// A generated world stored under any schedule holds the rows of one
    /// build of its final parses.
    #[test]
    fn any_arrival_order_and_division_gives_the_same_rows(case in case()) {
        same_rows_in_any_order(case)?;
    }

    /// The same, with sessions composed whole in pages of one or two event
    /// IDs.
    #[test]
    fn any_arrival_order_gives_the_same_rows_in_pages_of_one_or_two_events(
        case in case(),
        events in 1usize..=2,
    ) {
        crate::writer::session_rows::set_events_per_page(events);
        same_rows_in_any_order(case)?;
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    /// The same, with the composition of some transactions left pending
    /// and composed later.
    #[test]
    fn any_arrival_order_with_composition_deferred_gives_the_same_rows(
        case in case(),
        deferred in prop::collection::vec(any::<bool>(), 8),
    ) {
        same_rows_with_composition_deferred(case, deferred)?;
    }

    /// The same with every transaction's composition left pending: a fresh
    /// build whose rows are all composed when the writer next opens.
    #[test]
    fn any_arrival_order_with_every_composition_deferred_gives_the_same_rows(case in case()) {
        same_rows_with_composition_deferred(case, vec![true])?;
    }

    /// Composing each component apart from the writer, from its statements
    /// alone, gives the rows the writer's composition stored.
    #[test]
    fn composition_apart_from_the_writer_gives_the_stored_rows(case in case()) {
        composition_apart_gives_the_stored_rows(case)?;
    }
}

/// The same property over two thousand cases, on every core.
fn two_thousand_generated_worlds_give_the_same_rows_in_any_order() {
    // Each case holds archives open, with their files: many at once pass a
    // process's usual limit on open files, which is raised to the most the
    // process may have.
    let mut files = rustix::process::getrlimit(rustix::process::Resource::Nofile);
    files.current = files.maximum;
    rustix::process::setrlimit(rustix::process::Resource::Nofile, files).unwrap();
    let threads = std::thread::available_parallelism().map_or(4, std::num::NonZero::get);
    let cases = 2_000u32.div_ceil(threads as u32);
    std::thread::scope(|scope| {
        let runs: Vec<_> = (0..threads)
            .map(|_| {
                scope.spawn(move || {
                    let mut runner = proptest::test_runner::TestRunner::new(ProptestConfig {
                        cases,
                        failure_persistence: None,
                        // Each thread and each run draws its own cases; a
                        // seed pinned for the gate would repeat one set
                        // on every core. A failure prints its case.
                        rng_seed: proptest::test_runner::RngSeed::Random,
                        ..ProptestConfig::default()
                    });
                    runner
                        .run(&case(), same_rows_in_any_order)
                        .map_err(|error| error.to_string())
                })
            })
            .collect();
        let failed: Vec<String> = runs
            .into_iter()
            .filter_map(|run| run.join().expect("a run ends").err())
            .collect();
        assert!(failed.is_empty(), "{}", failed.join("\n\n"));
    });
}

/// The same property over twenty thousand cases, for a run that asks for
/// it by name: ten tests of two thousand cases, each on every core, run
/// one after another so that each is a process of its own and what a
/// thousand archives leave open goes with it (`--run-ignored only
/// --test-threads 1 -E 'test(twenty_thousand_generated_worlds)'`). The
/// runner's time limit for these tests is raised in `.config/nextest.toml`.
mod twenty_thousand_generated_worlds {
    macro_rules! two_thousand_cases {
        ($($part:ident)*) => {$(
            #[test]
            #[ignore = "two thousand cases take every core for some minutes"]
            fn $part() {
                super::two_thousand_generated_worlds_give_the_same_rows_in_any_order();
            }
        )*};
    }
    two_thousand_cases!(first second third fourth fifth sixth seventh eighth ninth tenth);
}

/// A message ID two conversations state with different content shows in
/// each what its own source recorded, whichever arrives first: the origin
/// keeps the ID, and the copy's file shows its own message, named from the
/// ID and its text, in the origin's place when the copy is read.
#[test]
fn a_message_two_conversations_state_differently_shows_each_its_own_source() {
    use polylogue_model::{CopyMode, CopyObservation, CopyRun};
    let mut names = Vec::new();
    for origin_first in [true, false] {
        let w = test_archive();
        let at = |mut message: Message, ms: i64| {
            message.at = Timestamp::from_unix_ms(ms);
            message
        };
        let first = at(
            text_message("h1", "s", Role::User, "the original text", None),
            1_000,
        );
        let second = at(
            text_message("h2", "s", Role::User, "the same after", None),
            2_000,
        );
        let origin = batch(
            "origin",
            Route::Live,
            0,
            vec![row(0, first.clone()), row(1, second.clone())],
            &["s"],
        );
        let redacted = at(
            text_message("h1", "s", Role::User, "[redacted]", None),
            1_000,
        );
        let own = at(
            text_message("b1", "b", Role::User, "the copy's own prompt", None),
            3_000,
        );
        let mut copy = batch(
            "copy",
            Route::Live,
            0,
            vec![row(0, redacted), row(1, second), row(2, own)],
            &["b"],
        );
        copy.parse[0].output.copies.push(CopyObservation::Source {
            run: CopyRun {
                parent: sid("s"),
                child: sid("b"),
                mode: CopyMode::FromChain,
                source: None,
            },
            expected_members: None,
        });
        let (a, b) = if origin_first {
            (origin, copy)
        } else {
            (copy, origin)
        };
        w.store_reading(a, Some(&SOURCE_RECORD)).unwrap();
        assert!(w.writer.flush().unwrap().errors.is_empty());
        w.store_reading(b, Some(&SOURCE_RECORD)).unwrap();
        let report = w.writer.flush().unwrap();
        assert!(report.errors.is_empty(), "{:?}", report.errors);
        let when = format!("origin first: {origin_first}");
        assert_eq!(
            texts(&w, "s"),
            ["the original text", "the same after"],
            "{when}"
        );
        let pool = ReadPool::open(&w.archive).unwrap();
        let r = pool.reader().unwrap();
        let read: Vec<String> = r
            .messages(&sid("b"), true)
            .unwrap()
            .iter()
            .map(Message::text)
            .collect();
        assert_eq!(
            read,
            ["[redacted]", "the same after", "the copy's own prompt"],
            "{when}"
        );
        let rows = query(
            &w,
            "SELECT m.id, m.copy_of FROM message m JOIN session s ON s.pk=m.session_pk
             WHERE s.id='claude-code:b' ORDER BY m.session_order",
        );
        assert_eq!(rows.len(), 2, "{when}: {rows:?}");
        assert_eq!(rows[0]["copy_of"], "claude-code:h1", "{when}");
        names.push(rows[0]["id"].clone());
    }
    assert_eq!(names[0], names[1], "the name does not depend on arrival");
    assert!(names[0].as_str().unwrap().starts_with("claude-code:b~"));
}
