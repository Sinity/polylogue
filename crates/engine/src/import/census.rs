//! `polylogue dev census`: the product's own discovery, member walk and
//! parsers run over source roots and import items, counting per origin what
//! a build would store and write. Nothing is stored: members are staged in
//! a scratch directory the census removes, as an import stages them, and
//! every parse result is counted and dropped.
use super::exports::{ExportSource, parse_export_from};
use super::package;
use crate::{Config, EngineError};
use polylogue_model::{Block, Output};
use polylogue_sources::Parse;
use polylogue_sources::origin::OriginSpec;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::hash::{Hash, Hasher};
use std::io::Read;
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

/// How many bytes of a line input one parse step reads.
const STEP_BYTES: usize = 8 << 20;

/// The session-length bands: sessions whose distinct message count is at
/// most each bound (the last band is everything above 10,000).
const BANDS: [(u64, &str); 5] = [
    (10, "1 to 10"),
    (100, "11 to 100"),
    (1_000, "101 to 1,000"),
    (10_000, "1,001 to 10,000"),
    (u64::MAX, "over 10,000"),
];

/// Everything one census counted.
#[derive(Debug, Clone, serde::Serialize)]
pub struct Census {
    pub origins: BTreeMap<String, OriginCensus>,
    /// Inputs no origin reads, or whose container could not be read, with why.
    pub refused: Vec<RefusedPath>,
    pub wall_seconds: f64,
    /// What the figures do not cover, and the cost and error rate of the
    /// copy count.
    pub notes: Vec<String>,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct RefusedPath {
    pub path: String,
    pub reason: String,
}

/// One origin's figures.
#[derive(Debug, Default, Clone, serde::Serialize)]
pub struct OriginCensus {
    /// Bytes of the inputs its parser reads.
    pub text_bytes: u64,
    /// Bytes of attachments: those its parser extracts from records and
    /// export members kept as attachment files.
    pub attachment_bytes: u64,
    /// Bytes of inputs stored without a parse (side files, origins with no
    /// parser).
    pub kept_bytes: u64,
    /// Watched files.
    pub files: u64,
    /// Members of import items (a plain file given to `--import` is one).
    pub members: u64,
    pub records: u64,
    pub rows: Rows,
    /// Characters of prose and tool output the parse states, which search
    /// indexes.
    pub searchable_chars: u64,
    pub sessions: Sessions,
    /// Messages whose ID an earlier input of this run already gave, as
    /// cumulative exports and resumed sessions repeat them; not counted in
    /// `rows`, which hold each message once as the index does.
    pub copies: u64,
    /// Inputs whose parse failed, with their bytes counted.
    pub failed_inputs: u64,
    /// Tool databases: the daemon captures them as rows from a consistent
    /// snapshot; the census does not read them, and counts them here.
    pub databases: u64,
    pub database_bytes: u64,
    /// Time in this origin's parses, added over inputs parsed at once.
    pub parse_seconds: f64,
    /// CPU time of those parses.
    pub cpu_seconds: f64,
}

/// Rows the parse would produce, by kind. The index writer's own rows
/// (transcript lines and calls, content-addressed texts) come from its
/// composition and derivation, not from the parse: not measured here.
#[derive(Debug, Default, Clone, serde::Serialize)]
pub struct Rows {
    pub messages: u64,
    pub blocks: u64,
    pub tool_calls: u64,
    pub events: u64,
    pub transcript_lines: Option<u64>,
    pub transcript_calls: Option<u64>,
    pub texts: Option<u64>,
}

/// Sessions: `count` as the product counts them (every session a message
/// was read for, a copy included, so a fork or subagent that starts from its
/// parent's history counts); the rest over the sessions that add messages
/// no earlier input gave, by their distinct messages.
#[derive(Debug, Default, Clone, serde::Serialize)]
pub struct Sessions {
    pub count: u64,
    /// Sessions with at least one message no earlier input gave.
    pub adding_messages: u64,
    pub messages: u64,
    /// Message counts at the 50th, 90th and 99th percentile and the largest.
    pub p50: u64,
    pub p90: u64,
    pub p99: u64,
    pub max: u64,
    pub bands: Vec<Band>,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct Band {
    pub messages_per_session: &'static str,
    pub sessions: u64,
    pub messages: u64,
}

/// One message as the census keeps it while its input is parsed: a later
/// version of the same message (an upsert, a repeated conversation)
/// replaces the earlier.
#[derive(Clone, Copy)]
struct Message {
    session: u64,
    blocks: u64,
    tool_calls: u64,
    chars: u64,
}

/// What one input's parse produced.
#[derive(Default)]
struct Figures {
    /// Each record's message by (message, record): records of one message
    /// add up, a record parsed again replaces itself.
    messages: HashMap<(u64, u64), Message>,
    sessions: HashSet<u64>,
    /// The message a response key names in this input: rows of one session
    /// with the same key are one message, named by the first, as the writer
    /// composes them (a Claude Code response written as several records).
    responses: HashMap<u64, u64>,
    events: u64,
    records: u64,
    attachment_bytes: u64,
    failed: bool,
    seconds: f64,
    cpu_seconds: f64,
}

impl Figures {
    fn add(&mut self, output: &Output) {
        self.events += output.events.len() as u64;
        self.attachment_bytes += output.blobs.iter().map(|blob| blob.size).sum::<u64>();
        for row in &output.messages {
            let message = &row.message;
            let session = hashed(&message.session.to_string());
            self.sessions.insert(session);
            let mut figures = Message {
                session,
                blocks: message.blocks.len() as u64,
                tool_calls: 0,
                chars: 0,
            };
            for block in &message.blocks {
                if let Some(text) = block.text() {
                    figures.chars += text.chars().count() as u64;
                }
                match block {
                    Block::ToolCall { .. } => figures.tool_calls += 1,
                    Block::ToolResult {
                        output: Some(output),
                        ..
                    } => figures.chars += output.chars().count() as u64,
                    _ => {}
                }
            }
            let record = hashed(&message.id.to_string());
            let identity = match &row.response {
                Some(key) => *self
                    .responses
                    .entry(hashed(&format!("{}\0{key}", message.session)))
                    .or_insert(record),
                None => record,
            };
            self.messages.insert((identity, record), figures);
        }
    }
}

fn hashed(text: &str) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    text.hash(&mut hasher);
    hasher.finish()
}

/// This thread's CPU time in seconds: the first field of its
/// `/proc/thread-self/schedstat`, nanoseconds on a CPU; 0 where the kernel
/// does not report it.
fn thread_cpu() -> f64 {
    std::fs::read_to_string("/proc/thread-self/schedstat")
        .ok()
        .and_then(|text| text.split_whitespace().next()?.parse::<u64>().ok())
        .map_or(0.0, |nanos| nanos as f64 / 1e9)
}

/// A reader opened again for each rewind of an export scan; an opening
/// failure is the first read's error.
enum Opened {
    Open(Box<dyn Read>),
    Failed(Option<std::io::Error>),
}

impl Read for Opened {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        match self {
            Self::Open(reader) => reader.read(out),
            Self::Failed(error) => Err(error
                .take()
                .unwrap_or_else(|| std::io::Error::other("the input could not be opened"))),
        }
    }
}

type Open<'a> = dyn Fn() -> std::io::Result<Box<dyn Read>> + Sync + 'a;

/// One input to parse: a watched file or an import member.
struct Input<'a> {
    origin: &'static OriginSpec,
    path: PathBuf,
    size: u64,
    open: Box<Open<'a>>,
    member: bool,
}

/// Parses one input with its origin's parser, the way the engine reads it:
/// an export through [`parse_export_from`], a line input step by step from
/// the end of the last complete record, a document whole.
fn parse(input: &Input<'_>) -> Figures {
    let started = Instant::now();
    let cpu = thread_cpu();
    let mut figures = Figures::default();
    if let Err(_error) = parse_into(input, &mut figures) {
        figures.failed = true;
    }
    figures.seconds = started.elapsed().as_secs_f64();
    figures.cpu_seconds = thread_cpu() - cpu;
    figures
}

fn parse_into(input: &Input<'_>, figures: &mut Figures) -> Result<(), EngineError> {
    let Some(parser) = (input.origin.open)(&input.path) else {
        return Ok(());
    };
    match parser {
        Parse::Export(mut parser) => {
            let id = input.path.to_string_lossy();
            let source = ExportSource {
                id: &id,
                path: &input.path,
                size: input.size,
                stored_length: input.size,
            };
            let version = input.origin.parse_version();
            let read = parse_export_from(
                &source,
                || match (input.open)() {
                    Ok(reader) => Opened::Open(reader),
                    Err(error) => Opened::Failed(Some(error)),
                },
                &mut *parser,
                |item| {
                    figures.add(&item.output);
                    figures.records += item.counts.records;
                    let (_, cursor) = item.sealed(input.size, version.clone(), None)?;
                    Ok(cursor)
                },
            )?;
            if !read.complete {
                figures.failed = true;
            }
        }
        Parse::Lines(_) => {
            let mut reader = (input.open)()?;
            let mut buffer = Vec::new();
            let (mut state, mut base, mut eof) = (None, 0u64, false);
            loop {
                // Each step reads up to `STEP_BYTES` more; a record longer
                // than what is held keeps growing the buffer until it ends.
                let start = buffer.len();
                let want = start + STEP_BYTES;
                buffer.resize(want, 0);
                let mut filled = start;
                while filled < want {
                    let n = reader.read(&mut buffer[filled..])?;
                    if n == 0 {
                        eof = true;
                        break;
                    }
                    filled += n;
                }
                buffer.truncate(filled);
                let (steps, next) = parser
                    .steps(state.as_ref(), &buffer, base, eof)
                    .map_err(|error| EngineError::internal(error.to_string()))?;
                state = Some(next);
                let mut consumed = 0u64;
                for step in steps {
                    figures.add(&step.output);
                    figures.records += step.counts.records;
                    consumed = consumed.max(step.consumed);
                }
                if eof {
                    return Ok(());
                }
                buffer.drain(..consumed as usize);
                base += consumed;
            }
        }
        _ => {
            let mut bytes = Vec::with_capacity(input.size as usize);
            (input.open)()?.read_to_end(&mut bytes)?;
            let (steps, _) = parser
                .steps(None, &bytes, 0, true)
                .map_err(|error| EngineError::internal(error.to_string()))?;
            for step in steps {
                figures.add(&step.output);
                figures.records += step.counts.records;
            }
        }
    }
    Ok(())
}

/// Counts in order: inputs parsed at once, their figures merged in input
/// order, so a copy is a message an earlier input already gave.
#[derive(Default)]
struct Totals {
    origins: BTreeMap<String, OriginCensus>,
    seen: HashSet<u64>,
    sessions: HashMap<&'static str, HashMap<u64, u64>>,
    /// Every session a message was read for, copies included.
    all_sessions: HashMap<&'static str, HashSet<u64>>,
}

impl Totals {
    fn parse_all(&mut self, inputs: Vec<Input<'_>>, workers: usize) {
        let next = AtomicUsize::new(0);
        let results: Vec<Mutex<Option<Figures>>> =
            inputs.iter().map(|_| Mutex::new(None)).collect();
        std::thread::scope(|scope| {
            for _ in 0..workers.max(1).min(inputs.len().max(1)) {
                scope.spawn(|| {
                    loop {
                        let index = next.fetch_add(1, Ordering::Relaxed);
                        let Some(input) = inputs.get(index) else {
                            return;
                        };
                        let figures = parse(input);
                        *results[index].lock().unwrap_or_else(|e| e.into_inner()) = Some(figures);
                    }
                });
            }
        });
        for (input, result) in inputs.iter().zip(results) {
            let figures = result
                .into_inner()
                .unwrap_or_else(|e| e.into_inner())
                .unwrap_or_default();
            self.merge(input, figures);
        }
    }

    fn merge(&mut self, input: &Input<'_>, figures: Figures) {
        let name = input.origin.name;
        let origin = self.origins.entry(name.to_owned()).or_default();
        if input.member {
            origin.members += 1;
        } else {
            origin.files += 1;
        }
        if (input.origin.open)(&input.path).is_none() {
            origin.kept_bytes += input.size;
            return;
        }
        origin.text_bytes += input.size;
        origin.attachment_bytes += figures.attachment_bytes;
        origin.records += figures.records;
        origin.rows.events += figures.events;
        origin.failed_inputs += u64::from(figures.failed);
        origin.parse_seconds += figures.seconds;
        origin.cpu_seconds += figures.cpu_seconds;
        self.all_sessions
            .entry(name)
            .or_default()
            .extend(figures.sessions);
        let mut messages: HashMap<u64, Message> = HashMap::new();
        for ((identity, _), record) in figures.messages {
            let message = messages.entry(identity).or_insert(Message {
                session: record.session,
                blocks: 0,
                tool_calls: 0,
                chars: 0,
            });
            message.blocks += record.blocks;
            message.tool_calls += record.tool_calls;
            message.chars += record.chars;
        }
        // A message an earlier input gave is a copy; the index holds it,
        // its blocks and tool calls once.
        let sessions = self.sessions.entry(name).or_default();
        for (identity, message) in messages {
            if !self.seen.insert(identity) {
                origin.copies += 1;
                continue;
            }
            origin.rows.messages += 1;
            origin.rows.blocks += message.blocks;
            origin.rows.tool_calls += message.tool_calls;
            origin.searchable_chars += message.chars;
            *sessions.entry(message.session).or_default() += 1;
        }
    }

    fn finish(mut self, refused: Vec<RefusedPath>, started: Instant) -> Census {
        for (origin, sessions) in self.sessions {
            if sessions.is_empty() {
                continue;
            }
            let mut counts: Vec<u64> = sessions.into_values().collect();
            counts.sort_unstable();
            let at = |share: f64| {
                let index = ((counts.len() as f64 - 1.0) * share).round() as usize;
                counts[index.min(counts.len() - 1)]
            };
            let mut bands: Vec<Band> = BANDS
                .iter()
                .map(|(_, name)| Band {
                    messages_per_session: name,
                    sessions: 0,
                    messages: 0,
                })
                .collect();
            for &count in &counts {
                let band = BANDS
                    .iter()
                    .position(|(bound, _)| count <= *bound)
                    .unwrap_or(BANDS.len() - 1);
                bands[band].sessions += 1;
                bands[band].messages += count;
            }
            let sessions = &mut self
                .origins
                .get_mut(origin)
                .expect("parsed origin")
                .sessions;
            *sessions = Sessions {
                count: 0,
                adding_messages: counts.len() as u64,
                messages: counts.iter().sum(),
                p50: at(0.5),
                p90: at(0.9),
                p99: at(0.99),
                max: *counts.last().unwrap_or(&0),
                bands,
            };
        }
        for (origin, sessions) in self.all_sessions {
            self.origins
                .get_mut(origin)
                .expect("parsed origin")
                .sessions
                .count = sessions.len() as u64;
        }
        let distinct = self.seen.len() as f64;
        let notes = vec![
            "transcript lines, transcript calls and texts are the index writer's rows, made by composition and derivation, not by the parse: not measured".to_owned(),
            format!(
                "copies are counted against a set of 64-bit hashes of each message's ID (the first record's ID for records one response key joins): {} distinct messages held in about {} MiB (about 17 bytes each with the set's overhead); a new message is taken for a copy with probability about {:.1e}, and about {:.2} false copies are expected in this run",
                self.seen.len(),
                (distinct * 17.0 / 1_048_576.0).ceil(),
                distinct / 2f64.powi(64),
                distinct * distinct / 2f64.powi(65),
            ),
            "import members are staged in a scratch directory before they are parsed, as an import stages them; parse seconds include reading the staged bytes".to_owned(),
            "tool databases (`databases`, `database_bytes`) are captured by the daemon as rows from a consistent snapshot; the census does not read them".to_owned(),
        ];
        Census {
            origins: self.origins,
            refused,
            wall_seconds: started.elapsed().as_secs_f64(),
            notes,
        }
    }
}

/// Counts what `roots` (each taken as a home whose tools' folders are
/// discovered) and `imports` (files or folders, as `polylogue import` takes
/// them) would add, with `workers` parses at once.
/// One import item of a census: a file or folder, read as `polylogue
/// import` reads it, as one origin when `origin` names it (as `import
/// --origin` does).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImportItem {
    pub path: PathBuf,
    pub origin: Option<String>,
}

impl From<PathBuf> for ImportItem {
    fn from(path: PathBuf) -> Self {
        ImportItem { path, origin: None }
    }
}

pub fn census(
    roots: &[PathBuf],
    imports: &[ImportItem],
    base: &Config,
    workers: usize,
) -> Result<Census, EngineError> {
    let started = Instant::now();
    let mut totals = Totals::default();
    let mut refused = Vec::new();
    for root in roots {
        let config = Config::new(
            root.canonicalize()?,
            BTreeMap::new(),
            base.machine.clone(),
            base.host.clone(),
            1,
            base.clock.clone(),
        )?;
        let mut inputs = Vec::new();
        for file in crate::collect::discover(&config) {
            let Some(found) = polylogue_sources::origin::by_name(file.origin) else {
                continue;
            };
            if file.kind == crate::collect::FileKind::ToolDatabase {
                let origin = totals.origins.entry(found.name.to_owned()).or_default();
                origin.databases += 1;
                origin.database_bytes += file.bytes;
                continue;
            }
            // A compressed rollout is read as the origin it is a compressed
            // form of, through the capture path's own decoder.
            let origin = crate::compressed::read_as(found);
            let compressed = found.compressed_form_of.is_some();
            let path = file.path.clone();
            inputs.push(Input {
                origin,
                size: file.bytes,
                open: Box::new(move || {
                    let file = std::fs::File::open(&path)?;
                    Ok(Box::new(crate::compressed::decoded(&file, compressed)?) as Box<dyn Read>)
                }),
                path: file.path,
                member: false,
            });
        }
        totals.parse_all(inputs, workers);
    }
    for item in imports {
        // The import's own member walk, staging into a scratch home that
        // holds no archive and is removed with the census.
        let scratch = tempfile::tempdir()?;
        let staging = polylogue_store::Archive::at(scratch.path());
        let staged = match package::stage(&item.path, &staging, item.origin.as_deref()) {
            Ok(staged) => staged,
            Err(error) => {
                refused.push(RefusedPath {
                    path: item.path.display().to_string(),
                    reason: error.to_string(),
                });
                continue;
            }
        };
        refused.extend(
            staged
                .refused
                .into_iter()
                .map(|(path, reason)| RefusedPath {
                    path: path.display().to_string(),
                    reason: reason.to_string(),
                }),
        );
        let mut inputs = Vec::new();
        for member in staged.members {
            let Some(origin) = member.origin else {
                refused.push(RefusedPath {
                    path: member.path.display().to_string(),
                    reason: member
                        .refusal
                        .unwrap_or_else(|| "no importable origin recognizes it".into()),
                });
                continue;
            };
            let bytes = member.bytes;
            let size = bytes.len();
            if origin.name == super::KEPT {
                let kept = totals.origins.entry(origin.name.to_owned()).or_default();
                kept.members += 1;
                kept.attachment_bytes += size;
                continue;
            }
            inputs.push(Input {
                origin,
                size,
                open: Box::new(move || {
                    bytes
                        .reader()
                        .map(|reader| Box::new(reader) as Box<dyn Read>)
                        .map_err(std::io::Error::other)
                }),
                path: member.path,
                member: true,
            });
        }
        totals.parse_all(inputs, workers);
        drop(scratch);
    }
    Ok(totals.finish(refused, started))
}

#[cfg(test)]
mod tests;
