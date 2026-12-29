//! What readers get from a finished archive, and what it costs them. A side
//! is a `polylogue` executable and the archive it converged from a sample
//! (`bench cold --keep-archive`); each side's figures are one results file.
//! Two sides over the same inputs are also compared. Their archives may be
//! laid out differently. The CLI walks full sessions and stable SQL views.
//! Both the CLI and MCP answer the timed questions about status, listings,
//! session pages, measurements and searches with snippets.
//!
//! Each timed call is made once right after its daemon starts on an archive
//! whose files were dropped from the file cache (cold), then
//! [`WARM_RUNS`] times more (warm). Beside the time, the SQLite steps the
//! daemon spent on the call are read from its performance log
//! (`POLYLOGUE_LOG_PERFORMANCE=1`). The budget of each call's latency class
//! (docs/operations.md, latency classes) is printed beside the times.

mod mcp;

use super::results::{Figures, Results};
use super::*;
use std::collections::{BTreeMap, BTreeSet};
use std::time::{Duration, Instant};

/// Tokens per page while reading a whole session for comparison.
const WALK_BUDGET: &str = "200000";
/// Tokens in a timed page: the page a model reads.
const PAGE_BUDGET: usize = 4000;
const WARM_RUNS: usize = 5;
/// How long a daemon may take to answer after it starts.
const START_SECONDS: u64 = 600;
/// How many rows to return in one stable-view reply.
const VIEW_PAGE_ROWS: usize = 128;

/// One build and the archive it converged.
#[derive(Debug, Clone)]
pub struct Side {
    pub label: String,
    pub binary: PathBuf,
    pub archive: PathBuf,
}

/// Parses `LABEL=BINARY=ARCHIVE`.
pub fn side(text: &str) -> Result<Side, String> {
    let mut parts = text.splitn(3, '=');
    match (parts.next(), parts.next(), parts.next()) {
        (Some(label), Some(binary), Some(archive)) if !label.is_empty() => Ok(Side {
            label: label.to_owned(),
            binary: PathBuf::from(binary),
            archive: PathBuf::from(archive),
        }),
        _ => Err("a side is LABEL=BINARY=ARCHIVE".into()),
    }
}

/// A side's archive copy and the daemon serving it.
struct Served {
    client: daemon::Client,
    log: PathBuf,
    daemon: Option<daemon::Served>,
    _runtime: tempfile::TempDir,
    _copy: tempfile::TempDir,
    index: Option<tempfile::TempDir>,
}

/// One call's answer and cost.
struct Call {
    /// The reply's value with what differs between any two runs left out.
    content: Option<Value>,
    metadata: Value,
    seconds: f64,
    cost: Option<Value>,
    failure: Option<String>,
}

impl Served {
    /// Prepares the report log and the private, writable archive it measures.
    fn prepare(side: &Side, out: &Path, index_root: Option<&Path>) -> Result<Self, String> {
        let run = out.join(&side.label);
        if run.exists() {
            return Err(format!("{} already exists", run.display()));
        }
        let copy = super::cold::scratch("readers")?;
        let archive = copy.path().join("archive");
        let index = super::cold::copy_archive(
            &side.archive,
            &archive,
            index_root.map(|root| (root, "readers")),
        )?;
        let home = copy.path().join("home");
        fs::create_dir_all(&home).map_err(|e| e.to_string())?;
        let mut environment = daemon::environment(copy.path(), &home, &home.join(".local/state"))?;
        environment.push(("POLYLOGUE_LOG_PERFORMANCE".into(), "1".into()));
        let runtime = daemon::short_runtime(&mut environment)?;
        Ok(Self {
            client: daemon::Client {
                binary: side.binary.clone(),
                archive,
                environment,
            },
            log: copy.path().join("daemon.log"),
            daemon: None,
            _runtime: runtime,
            _copy: copy,
            index,
        })
    }

    /// Starts the daemon without its sources and waits until it has caught
    /// up.
    fn start(&mut self) -> Result<(), String> {
        let limit = Duration::from_secs(START_SECONDS);
        let mut served = daemon::Served::start(&self.client, &["--no-sources"], &self.log, limit)?;
        let started = Instant::now();
        let mut after = None;
        loop {
            served.check_running()?;
            let left = limit.saturating_sub(started.elapsed());
            if left.is_zero() {
                return Err(format!(
                    "the daemon of {} did not catch up within {limit:?}",
                    self.client.archive.display()
                ));
            }
            let status = self
                .client
                .wait_status(left.min(Duration::from_secs(60)), after)?;
            if super::cold::caught_up(&status) {
                self.daemon = Some(served);
                return Ok(());
            }
            after = status["changes"].as_u64();
        }
    }

    /// Stops the daemon; one that had exited, or that exits other than
    /// successfully, fails the comparison.
    fn stop(&mut self) -> Result<(), String> {
        match self.daemon.take() {
            Some(daemon) => daemon.stop(),
            None => Ok(()),
        }
    }

    /// Stops the daemon, drops the archive's files from the file cache and
    /// starts it again, so the next call reads from the disk.
    fn restart_cold(&mut self) -> Result<(), String> {
        self.stop()?;
        let mut pending = vec![self.client.archive.clone()];
        // With --index-root the copy links to a separate private directory.
        // Include that directory without following arbitrary symlinks.
        if let Some(index) = &self.index {
            pending.push(index.path().to_owned());
        }
        while let Some(directory) = pending.pop() {
            let entries =
                fs::read_dir(&directory).map_err(|e| format!("{}: {e}", directory.display()))?;
            for entry in entries {
                let entry = entry.map_err(|e| e.to_string())?;
                let path = entry.path();
                let kind = entry.file_type().map_err(|e| e.to_string())?;
                if kind.is_dir() {
                    pending.push(path);
                } else if kind.is_file() {
                    // Reading nothing with `nocache` advises the kernel to
                    // drop the file's cached pages.
                    let status = Command::new("dd")
                        .arg(format!("if={}", path.display()))
                        .args(["iflag=nocache", "count=0", "status=none"])
                        .status()
                        .map_err(|e| format!("dd: {e}"))?;
                    if !status.success() {
                        return Err(format!("dd nocache {}: {status}", path.display()));
                    }
                }
            }
        }
        self.start()
    }

    /// Setup and exhaustive comparisons need the whole answer. Timed
    /// requests exercise the same deadline and optional work as the user.
    fn call(&self, args: &[String]) -> Call {
        let mut line = args.to_vec();
        line.extend(["--deadline".to_owned(), "none".to_owned()]);
        Call::from_reply(&line, self.client.request(&line))
    }

    /// The cold and warm attempts share the daemon and, for MCP, the
    /// initialized proxy. Stop before reading the log: the daemon records a
    /// read *after* sending its reply, possibly after the next call started.
    fn measure(&mut self, args: &[String], tool: Option<&Value>) -> Result<Vec<Call>, String> {
        self.restart_cold()?;
        let before = unit::log_length(&self.log);
        let mut calls = Vec::new();
        let mut proxy = if let Some(request) = tool {
            let started = Instant::now();
            match mcp::Mcp::start(&self.client) {
                Ok(proxy) => Some((proxy, request)),
                Err(error) => {
                    let failure = Call::failed(started, format!("MCP setup: {error}"));
                    self.stop()?;
                    return Ok(vec![failure]);
                }
            }
        } else {
            None
        };
        for _ in 0..=WARM_RUNS {
            let id = run_id("reader");
            let call = match &mut proxy {
                Some((proxy, request)) => {
                    let started = Instant::now();
                    match proxy.read(request, &id) {
                        Ok(answer) => {
                            Call::answer(args, answer, started.elapsed().as_secs_f64(), None)
                        }
                        Err(error) => {
                            calls.push((id, Call::failed(started, format!("MCP call: {error}"))));
                            break;
                        }
                    }
                }
                None => {
                    let mut line = vec!["--request-id".to_owned(), id.clone()];
                    line.extend_from_slice(args);
                    Call::from_reply(args, self.client.request(&line))
                }
            };
            calls.push((id, call));
        }
        drop(proxy);
        self.stop()?;
        let log = unit::log_after(&self.log, before);
        Ok(calls
            .into_iter()
            .map(|(id, mut call)| {
                call.cost = performance(&log, &id);
                call
            })
            .collect())
    }
}

impl Call {
    fn failed(started: Instant, message: String) -> Self {
        Self::answer(
            &[],
            Value::Null,
            started.elapsed().as_secs_f64(),
            Some(message),
        )
    }

    fn from_reply(args: &[String], reply: daemon::Reply) -> Self {
        let failure = (!reply.answered()).then(|| {
            format!(
                "client exit {:?} without an answer: {}",
                reply.code, reply.error
            )
        });
        Self::answer(
            args,
            reply.value.unwrap_or(Value::Null),
            reply.seconds,
            failure,
        )
    }

    fn answer(args: &[String], envelope: Value, seconds: f64, failure: Option<String>) -> Self {
        // The status bar prints its own one-field JSON object. Its words
        // include live process state, which differs between two runs.
        if args == ["status", "--line"] {
            return Call {
                content: None,
                metadata: Value::Null,
                seconds,
                cost: None,
                failure: failure.or_else(|| {
                    envelope["line"]
                        .as_str()
                        .is_none_or(str::is_empty)
                        .then(|| "status line missing".to_owned())
                }),
            };
        }
        let failure = if envelope.get("value").is_none()
            || !matches!(
                envelope["outcome"].as_str(),
                Some("ok" | "empty" | "degraded")
            ) {
            Some(
                envelope["error"]["message"]
                    .as_str()
                    .map(str::to_owned)
                    .or(failure)
                    .unwrap_or_else(|| "missing or refused answer".to_owned()),
            )
        } else {
            failure
        };
        Call {
            content: envelope.get("value").map(|value| {
                let stable = content(value);
                if args == ["status"] {
                    status_content(&stable)
                } else {
                    stable
                }
            }),
            metadata: json!({
                "outcome": envelope["outcome"],
                "next": envelope["next"].as_array().is_some_and(|items| !items.is_empty()),
            }),
            seconds,
            cost: None,
            failure,
        }
    }
}

/// Correlate by the safe key SlowRead prints for caller-supplied IDs.
/// The stage clock measures wall time. Time outside the pool wait includes
/// I/O and other waits and is not a measurement of CPU time.
fn performance(log: &str, id: &str) -> Option<Value> {
    let key = format!(" ({}) ", &blake3::hash(id.as_bytes()).to_hex()[..16]);
    let mut matching = log.lines().filter_map(|line| {
        let (prefix, rest) = line.split_once(&key)?;
        (prefix.ends_with("read rows") || prefix.ends_with("read status")).then_some(rest)
    });
    let record = matching.next()?;
    if matching.next().is_some() {
        return None;
    }
    let (outcome, numbers) = record.split_once(" in ")?;
    let (elapsed, numbers) = numbers.split_once(" ms, ")?;
    let ms = elapsed.parse::<f64>().ok()?;
    let (steps, rest) = numbers.split_once(" SQLite steps")?;
    let mut stages = BTreeMap::new();
    if let Some(times) = rest.strip_prefix(" | ")
        && !times.starts_with("statement:")
    {
        for entry in times.split(" | ").next()?.split(", ") {
            let (stage, duration) = entry.strip_suffix(" ms")?.rsplit_once(' ')?;
            stages.insert(stage, duration.parse::<f64>().ok()?);
        }
    }
    let waiting = stages
        .get("waiting for a free reader")
        .copied()
        .unwrap_or_default();
    Some(json!({
        "outcome": outcome, "ms": ms, "sqlite_steps": steps.parse::<u64>().ok()?,
        "reader_wait_ms": waiting, "other_ms": ms - waiting, "stages_ms": stages,
    }))
}

/// Keys whose values differ between any two runs of one call: request and
/// run identities, clocks, cursors (sealed with each index's own key) and
/// the positions of the stores.
const VARYING: &[&str] = &[
    "request_id",
    "ran_at",
    "read_position",
    "resolved",
    "snapshot",
];

/// A reply's value without what varies from run to run.
fn content(value: &Value) -> Value {
    match value {
        Value::Object(map) => Value::Object(
            map.iter()
                .filter(|(key, _)| !VARYING.contains(&key.as_str()))
                .map(|(key, value)| {
                    let stable = match key.as_str() {
                        "next" | "cursor" => Value::Bool(!value.is_null()),
                        _ => content(value),
                    };
                    (key.clone(), stable)
                })
                .collect(),
        ),
        Value::Array(items) => Value::Array(items.iter().map(content).collect()),
        other => other.clone(),
    }
}

/// What of a status reply describes the archive, not the process serving it.
fn status_content(status: &Value) -> Value {
    let mut store = status["store"].clone();
    if let Some(store) = store.as_object_mut() {
        for process in ["file_walks", "index_start"] {
            store.remove(process);
        }
    }
    // A daemon with no sources still reports when its last walk ran.
    // Compare the archive's transcript population independently of whether
    // either build watched an extra root or reported it quiet since then.
    let origins: Vec<_> = status["origins"].as_array().into_iter().flatten()
        .filter(|row| row["sessions"] != 0)
        .map(|row| json!({"origin":row["origin"],"sessions":row["sessions"],"newest_active":row["newest_active"]}))
        .collect();
    json!({
        "caught_up": status["caught_up"],
        "store": store,
        "origins": origins,
        "files": status["files"],
        "side_files": status["side_files"],
    })
}

fn digest(value: &Value) -> String {
    blake3::hash(value.to_string().as_bytes()).to_hex()[..16].to_owned()
}

/// Where two values first differ, as a path and both values, shortened.
fn first_difference(a: &Value, b: &Value, path: &str) -> Option<String> {
    let short = |value: &Value| {
        let text = value.to_string();
        match text.char_indices().nth(160) {
            Some((end, _)) => format!("{}…", &text[..end]),
            None => text,
        }
    };
    match (a, b) {
        (Value::Object(x), Value::Object(y)) => {
            for key in x.keys().chain(y.keys().filter(|key| !x.contains_key(*key))) {
                let (left, right) = (x.get(key), y.get(key));
                match (left, right) {
                    (Some(left), Some(right)) => {
                        if let Some(found) = first_difference(left, right, &format!("{path}/{key}"))
                        {
                            return Some(found);
                        }
                    }
                    _ => {
                        return Some(format!(
                            "{path}/{key}: {} against {}",
                            left.map_or("nothing".to_owned(), short),
                            right.map_or("nothing".to_owned(), short)
                        ));
                    }
                }
            }
            None
        }
        (Value::Array(x), Value::Array(y)) => {
            if x.len() != y.len() {
                return Some(format!("{path}: {} items against {}", x.len(), y.len()));
            }
            x.iter().zip(y).enumerate().find_map(|(n, (left, right))| {
                first_difference(left, right, &format!("{path}/{n}"))
            })
        }
        _ if a == b => None,
        _ => Some(format!("{path}: {} against {}", short(a), short(b))),
    }
}

/// Compare every successful answer against the same cold reference, including
/// a single build's repeats. The status bar only promises a nonempty line.
fn check_answers(
    expected: &mut Option<(Value, Value)>,
    label: &str,
    calls: &[Call],
) -> Vec<String> {
    let mut failures = Vec::new();
    for (attempt, call) in calls.iter().enumerate() {
        let problem = if let Some(error) = &call.failure {
            Some(error.clone())
        } else {
            let value = call.content.as_ref().unwrap_or(&Value::Null);
            match expected {
                Some((metadata, first)) => first_difference(metadata, &call.metadata, "")
                    .or_else(|| first_difference(first, value, "/value")),
                None => {
                    *expected = Some((call.metadata.clone(), value.clone()));
                    None
                }
            }
        };
        if let Some(problem) = problem {
            failures.push(format!("{label} request {}: {problem}", attempt + 1));
        }
    }
    failures
}

/// Each question supplies both clients' arguments. The only presentation
/// without an MCP counterpart is the CLI's one-line status bar.
struct Probe {
    name: String,
    question: Question,
}

enum Question {
    Status,
    Bar,
    Brief(String),
    Search(String),
    Page {
        reference: String,
        context: bool,
        /// Each side must use the cursor issued by that side.
        cursors: Vec<Option<String>>,
    },
}

impl Probe {
    fn new(name: &str, question: Question) -> Self {
        Self {
            name: name.to_owned(),
            question,
        }
    }

    fn class(&self) -> &'static str {
        match self.question {
            Question::Status => "status",
            Question::Bar => "status-line",
            Question::Brief(_) => "brief",
            Question::Search(_) => "search",
            Question::Page { .. } => "read",
        }
    }

    fn request(&self, side: usize) -> (Vec<String>, Value) {
        let rows =
            |arguments: Value| json!({"operation":"rows","arguments":arguments,"format":"json"});
        match &self.question {
            Question::Status => (
                vec!["status".into()],
                json!({"operation":"status","arguments":{},"format":"json"}),
            ),
            Question::Bar => (vec!["status".into(), "--line".into()], Value::Null),
            Question::Search(text) => (vec![text.clone()], rows(json!({"selection":text}))),
            Question::Brief(text) => (
                vec![text.clone(), "brief".into()],
                rows(json!({"selection":text,"steps":[{"verb":"brief"}]})),
            ),
            Question::Page {
                reference,
                context,
                cursors,
            } => {
                let mut args = vec![reference.clone(), "read".to_owned()];
                let mut step = json!({"verb":"read", "budget":PAGE_BUDGET});
                if *context {
                    args.extend(["--view".into(), "context".into()]);
                    step["view"] = json!("context");
                }
                args.extend(["--budget".into(), PAGE_BUDGET.to_string()]);
                if let Some(cursor) = &cursors[side] {
                    args.extend(["--cursor".into(), cursor.clone()]);
                    step["cursor"] = json!(cursor);
                }
                (args, rows(json!({"selection":reference,"steps":[step]})))
            }
        }
    }
}

/// The class budgets of docs/operations.md, in milliseconds at p95.
fn budget(class: &str) -> Option<f64> {
    match class {
        "status" | "read" => Some(100.0),
        "search" => Some(250.0),
        "brief" => Some(300.0),
        "status-line" => Some(30.0),
        _ => None,
    }
}

/// The calls that need nothing found in the archive first.
fn fixed_probes() -> Vec<Probe> {
    let search = |name: &str, text: &str| Probe::new(name, Question::Search(text.into()));
    let mut probes = vec![
        Probe::new("status", Question::Status),
        Probe::new("status bar", Question::Bar),
        Probe::new("recall brief", Question::Brief("deadline".into())),
        search("word since a date", "error since:2026-08-01"),
        search("word in a repository", "error repo:polylogue"),
        search("word in user messages", "messages where error role:user"),
        search("sessions waiting for triage", "triage"),
        search(
            "session cost since a date",
            "sessions where since:2026-08-01 | agg count(), sum(cost)",
        ),
        search(
            "the 50 sessions last active",
            "sessions | sort by last_active desc | limit 50",
        ),
        search("sessions of one origin", "origin:codex"),
        search("sessions since a date", "since:2026-08-01"),
        search(
            "messages in a time range, by model",
            "messages where role:assistant since:2026-08-01 | group by model | count",
        ),
        search("sessions by origin", "sessions | group by origin | count"),
        search("messages by role", "messages | group by role | count"),
        search(
            "failed tool calls by tool",
            "tool_calls where outcome:error | group by tool | count",
        ),
        search("tool calls by tool", "tool_calls | group by tool | count"),
        search(
            "calls by tool prefix in the last month",
            r#"tool_calls where glob(tool, "mcp__sinex*") = true since:30d | group by tool | count | limit 40"#,
        ),
        search(
            "calls to one MCP server in the last month",
            "tool_calls where mcp_server:sinex since:30d | group by tool | count | limit 40",
        ),
        search(
            "calls whose command holds a word",
            "tool_calls where command:git | limit 20",
        ),
        search(
            "calls whose command holds a phrase, counted",
            "tool_calls where command:\"git status\" | count",
        ),
        search(
            "calls whose path holds a word",
            "tool_calls where path:src | limit 20",
        ),
    ];
    for words in ["error", "rate limit", "\"cargo test\"", "deadline exceeded"] {
        probes.push(search(&format!("search for {words}"), words));
    }
    for measure in ["daily:sessions", "outcomes", "facets"] {
        probes.push(search(
            &format!("measure {measure}"),
            &format!("sessions where since:2026-06-01 | measure {measure}"),
        ));
    }
    probes
}

fn sql_rows(served: &Served, statement: &str) -> Result<Vec<Value>, String> {
    let call = served.call(&["dev".into(), "sql".into(), statement.to_owned()]);
    if let Some(failure) = call.failure {
        return Err(failure);
    }
    match call.content {
        Some(Value::Array(rows)) => Ok(rows),
        _ => Err("the client returned no row array".to_owned()),
    }
}

/// Walks an ordered statement on both sides. Rows that tie in the order
/// have identical visible values, so a tie can cross a page boundary.
fn compare_sql_rows(
    statement: &str,
    mut read: impl FnMut(usize, &str) -> Result<Vec<Value>, String>,
    mut visit_left: impl FnMut(&[Value]),
) -> Result<([usize; 2], Option<String>), String> {
    let mut counts = [0; 2];
    let mut finished = [false; 2];
    let mut difference = None;
    for offset in (0..).step_by(VIEW_PAGE_ROWS) {
        let query = format!("{statement} LIMIT {VIEW_PAGE_ROWS} OFFSET {offset}");
        let mut rows = [Vec::new(), Vec::new()];
        for side in 0..2 {
            if !finished[side] {
                rows[side] = read(side, &query).map_err(|error| format!("{query}: {error}"))?;
                counts[side] += rows[side].len();
                finished[side] = rows[side].len() < VIEW_PAGE_ROWS;
            }
        }
        visit_left(&rows[0]);
        if difference.is_none() {
            difference = rows[0]
                .iter()
                .zip(&rows[1])
                .enumerate()
                .find(|(_, (a, b))| a != b)
                .and_then(|(n, (a, b))| first_difference(a, b, &format!("row {}", offset + n + 1)));
        }
        if finished == [true, true] {
            break;
        }
    }
    if counts[0] != counts[1] && difference.is_none() {
        difference = Some(format!("{} rows against {}", counts[0], counts[1]));
    }
    Ok((counts, difference))
}

/// A session read to its end in large pages: each page's content digest,
/// and the cursor each page was asked with.
struct Walk {
    pages: Vec<String>,
    cursors: Vec<Option<String>>,
    lines: u64,
}

struct Fragment {
    hash: String,
    total: u64,
    until: u64,
    text: String,
}

/// Fragment text is an encoded item, so structured exclusions cannot reach
/// its cursor and request ID until the complete item has been decoded.
fn page_content(page: &Value, pending: &mut Option<Fragment>) -> Result<Value, String> {
    let mut page = content(page);
    let items = page["items"]
        .as_array_mut()
        .ok_or("reading page has no items")?;
    for item in items {
        let Some(part) = item
            .get_mut("kind")
            .filter(|kind| kind["kind"] == "fragment")
        else {
            if pending.is_some() {
                return Err("reading fragment interrupted by a new item".into());
            }
            continue;
        };
        let hash = part["position"]["item_hash"]
            .as_str()
            .ok_or("reading fragment has no item hash")?;
        let from = part["position"]["character"]
            .as_u64()
            .ok_or("reading fragment has no starting character")?;
        let until = part["until"]
            .as_u64()
            .ok_or("reading fragment has no end")?;
        let total = part["total"]
            .as_u64()
            .ok_or("reading fragment has no total")?;
        let text = part["text"]
            .as_str()
            .ok_or("reading fragment has no text")?;
        let fragment = pending.get_or_insert_with(|| Fragment {
            hash: hash.to_owned(),
            total,
            until: 0,
            text: String::new(),
        });
        if hash != fragment.hash
            || total != fragment.total
            || from != fragment.until
            || until <= from
            || until > total
            || until - from != text.chars().count() as u64
        {
            return Err("reading fragments do not cover one item in order".into());
        }
        fragment.text.push_str(text);
        fragment.until = until;

        let normalized = if until == total {
            let fragment = pending.take().expect("finished fragment");
            if blake3::hash(fragment.text.as_bytes()).to_hex().as_str() != fragment.hash {
                return Err("reading fragment bytes do not match the item hash".into());
            }
            let item = serde_json::from_str(&fragment.text)
                .map_err(|error| format!("invalid reading fragment item: {error}"))?;
            json!(digest(&content(&item)))
        } else {
            Value::Null
        };
        part["position"]["item_hash"] = Value::Null;
        part["text"] = normalized;
    }
    Ok(page)
}

fn walk(served: &Served, reference: &str, view: Option<&str>) -> Result<Walk, String> {
    let mut walk = Walk {
        pages: Vec::new(),
        cursors: Vec::new(),
        lines: 0,
    };
    let mut cursor: Option<String> = None;
    let mut seen = BTreeSet::new();
    let mut pending = None;
    loop {
        let mut args = vec![
            reference.to_owned(),
            "read".to_owned(),
            "--budget".to_owned(),
            WALK_BUDGET.to_owned(),
        ];
        if let Some(view) = view {
            args.extend(["--view".to_owned(), view.to_owned()]);
        }
        if let Some(cursor) = &cursor {
            if !seen.insert(cursor.clone()) {
                return Err(format!("reading {reference} repeated a cursor"));
            }
            args.extend(["--cursor".to_owned(), cursor.clone()]);
        }
        let mut line: Vec<&str> = args.iter().map(String::as_str).collect();
        line.extend(["--deadline", "none"]);
        let reply = served.client.request(&line);
        if !reply.answered() {
            return Err(format!("reading {reference} failed: {}", reply.error));
        }
        let envelope = reply
            .value
            .ok_or_else(|| format!("reading {reference}: {}", reply.error))?;
        let page = envelope
            .pointer("/value/reply/steps/0/outcome/reply/reply/document")
            .ok_or_else(|| format!("reading {reference} returned no page: {envelope}"))?;
        walk.lines += page["footer"]["shown"].as_u64().unwrap_or(0);
        let page_content = page_content(page, &mut pending)
            .map_err(|error| format!("reading {reference}: {error}"))?;
        walk.pages.push(digest(&page_content));
        walk.cursors.push(cursor.clone());
        cursor = match &page["footer"]["next"] {
            Value::Null => None,
            next => Some(
                next.pointer("/arguments/steps/0/cursor")
                    .and_then(Value::as_str)
                    .ok_or_else(|| format!("a page of {reference} continues without a cursor"))?
                    .to_owned(),
            ),
        };
        if cursor.is_none() {
            if pending.is_some() {
                return Err(format!("reading {reference} ended within a fragment"));
            }
            return Ok(walk);
        }
    }
}

fn page_probe(name: String, session: &str, cursors: Vec<Option<String>>) -> Probe {
    Probe {
        name,
        question: Question::Page {
            reference: format!("session:{session}"),
            context: false,
            cursors,
        },
    }
}

/// Keep the measured attempts even when an answer failed. Only a
/// complete, matching set qualifies for warm latency and work figures.
fn record(figures: &mut Figures, name: &str, calls: &[Call], valid: bool) {
    let (cold, warm) = calls.split_first().expect("at least the cold attempt");
    figures.time(
        format!("{name}.cold_ms"),
        cold.failure.is_none().then_some(cold.seconds * 1000.0),
    );
    let steps = |call: &Call| call.cost.as_ref()?["sqlite_steps"].as_f64();
    figures.work(format!("{name}.cold_sqlite_steps"), steps(cold));
    let valid = valid && warm.len() == WARM_RUNS;
    let summary = |measure: &dyn Fn(&Call) -> Option<f64>| {
        if !valid {
            return None;
        }
        let values = warm.iter().map(measure).collect::<Option<Vec<_>>>()?;
        results::percentiles(&values)
    };
    let elapsed = summary(&|call| Some(call.seconds * 1000.0));
    figures.time(format!("{name}.warm_ms"), elapsed.map(|v| v.0));
    figures.time(format!("{name}.warm_p95_ms"), elapsed.map(|v| v.1));
    figures.work(
        format!("{name}.warm_sqlite_steps"),
        summary(&steps).map(|v| v.0),
    );
    for field in ["reader_wait_ms", "other_ms"] {
        let times = summary(&|call| call.cost.as_ref()?[field].as_f64());
        figures.time(format!("{name}.warm_{field}"), times.map(|v| v.0));
        figures.time(format!("{name}.warm_p95_{field}"), times.map(|v| v.1));
    }
}

pub(super) fn run(
    sides: &[Side],
    out: &Path,
    index_root: Option<&Path>,
    sessions: usize,
    every_session: bool,
    messages: &[String],
) -> Result<(), String> {
    let comparing = match sides {
        [_] => false,
        [a, b] if a.label == b.label => return Err("give the two sides different labels".into()),
        [_, _] => true,
        _ => return Err("give --side once, or twice to compare two builds".into()),
    };
    if !comparing && (every_session || !messages.is_empty()) {
        return Err("--every-session and --message compare two sides".into());
    }
    fs::create_dir_all(out).map_err(|e| format!("{}: {e}", out.display()))?;
    let out = std::path::absolute(out).map_err(|e| e.to_string())?;
    let mut served = sides
        .iter()
        .map(|side| Served::prepare(side, &out, index_root))
        .collect::<Result<Vec<_>, _>>()?;
    for side in &mut served {
        side.start()?;
    }
    let labels: Vec<&str> = sides.iter().map(|side| side.label.as_str()).collect();
    let mut differences: Vec<Value> = Vec::new();
    let mut compared = 0_u64;
    let mut differs = |what: String, difference: Option<String>| {
        compared += 1;
        if let Some(difference) = difference {
            eprintln!("differs: {what}: {difference}");
            differences.push(json!({"what": what, "difference": difference}));
        }
    };

    // The sessions read whole: the largest and those in the middle by size.
    let listed = |served: &Served, query: String| -> Result<Vec<String>, String> {
        let call = served.call(std::slice::from_ref(&query));
        Ok(call
            .content
            .as_ref()
            .and_then(|value| value.pointer("/reply/rows"))
            .and_then(Value::as_array)
            .ok_or_else(|| format!("{query}: {}", call.failure.unwrap_or_default()))?
            .iter()
            .filter_map(|row| row["id"].as_str().map(str::to_owned))
            .collect())
    };
    let mut chosen = Vec::new();
    if sessions > 0 {
        let total = served[0]
            .call(&["sessions | count".into()])
            .content
            .as_ref()
            .and_then(|value| value.pointer("/reply/rows/0/count"))
            .and_then(Value::as_u64)
            .unwrap_or(0);
        chosen = listed(
            &served[0],
            format!("sessions | sort by messages desc | limit {sessions}"),
        )?;
        chosen.extend(listed(
            &served[0],
            format!(
                "sessions | sort by messages desc | offset {} | limit {sessions}",
                total / 2
            ),
        )?);
    }
    let mut seen = BTreeSet::new();
    chosen.retain(|id| seen.insert(id.clone()));

    // Whole sessions, page by page, and their rows in the stable views.
    let mut probes = fixed_probes();
    for (n, session) in chosen.iter().enumerate() {
        let n = n + 1;
        let reference = format!("session:{session}");
        probes.push(Probe::new(
            &format!("context of session {n}"),
            Question::Page {
                reference: reference.clone(),
                context: true,
                cursors: vec![None; served.len()],
            },
        ));
        let walks = served
            .iter()
            .map(|side| walk(side, &reference, None))
            .collect::<Result<Vec<_>, _>>()?;
        if let [left, right] = &walks[..] {
            differs(
                format!("{session} read in full"),
                (left.pages != right.pages).then(|| {
                    format!(
                        "{} pages and {} lines against {} and {}; first differing page {}",
                        left.pages.len(),
                        left.lines,
                        right.pages.len(),
                        right.lines,
                        left.pages
                            .iter()
                            .zip(&right.pages)
                            .position(|(x, y)| x != y)
                            .map_or("none in common".to_owned(), |n| n.to_string())
                    )
                }),
            );
        }
        let lines = walks[0].lines;
        let at = |n: usize| walks.iter().map(|walk| walk.cursors[n].clone()).collect();
        let pages = walks.iter().map(|walk| walk.pages.len()).min().unwrap_or(1);
        probes.push(page_probe(
            format!("first page of session {n}, of {lines} lines"),
            session,
            at(0),
        ));
        probes.push(page_probe(
            format!("a page from the middle of session {n}, of {lines} lines"),
            session,
            at(pages / 2),
        ));
        probes.push(page_probe(
            format!("a page near the end of session {n}, of {lines} lines"),
            session,
            at(pages - 1),
        ));
    }
    for id in messages {
        let reference = format!("message:{id}");
        for view in [None, Some("trace")] {
            let left = walk(&served[0], &reference, view)?;
            let right = walk(&served[1], &reference, view)?;
            let difference = if left.lines == 0 || right.lines == 0 {
                Some("the selected message returned no items".to_owned())
            } else {
                (left.pages != right.pages).then(|| {
                    format!(
                        "{} and {} items across {} and {} pages",
                        left.lines,
                        right.lines,
                        left.pages.len(),
                        right.pages.len()
                    )
                })
            };
            differs(
                format!("{reference} {}", view.unwrap_or("read")),
                difference,
            );
        }
    }
    let read = |side: usize, statement: &str| {
        sql_rows(&served[side], statement).map_err(|error| format!("{}: {error}", labels[side]))
    };
    let mut every = if every_session {
        Vec::new()
    } else {
        chosen.clone()
    };
    let mut stable_view_rows = BTreeMap::new();
    if comparing {
        let (sessions_rows, difference) =
            compare_sql_rows("SELECT * FROM v1_sessions ORDER BY id", read, |rows| {
                if every_session {
                    every.extend(
                        rows.iter()
                            .filter_map(|row| row["id"].as_str().map(str::to_owned)),
                    );
                }
            })?;
        differs("v1_sessions".into(), difference);
        let (links_rows, difference) = compare_sql_rows(
            "SELECT * FROM v1_links ORDER BY parent, child, kind, reason",
            read,
            |_| {},
        )?;
        differs("v1_links".into(), difference);
        stable_view_rows = BTreeMap::from([
            ("v1_sessions", sessions_rows),
            ("v1_links", links_rows),
            ("v1_messages", [0; 2]),
            ("v1_tool_calls", [0; 2]),
        ]);
        for session in &every {
            let quoted = session.replace('\'', "''");
            for (view, order) in [
                ("v1_messages", "id"),
                (
                    "v1_tool_calls",
                    "call_id, at, tool, action, command, path, outcome, exit_code",
                ),
            ] {
                let statement =
                    format!("SELECT * FROM {view} WHERE session = '{quoted}' ORDER BY {order}");
                let (rows, difference) = compare_sql_rows(&statement, read, |_| {})?;
                let total = stable_view_rows.get_mut(view).expect("a compared view");
                total[0] += rows[0];
                total[1] += rows[1];
                differs(format!("{view} of {session}"), difference);
            }
        }
    }

    // One reference across repeats, builds and clients. Each client gets
    // its own cold start so neither warms the other's first request.
    let mut timings = Vec::new();
    let mut figures = vec![Figures::default(); sides.len()];
    let mut samples = vec![Vec::new(); sides.len()];
    let mut classes = vec![BTreeMap::new(); sides.len()];
    for probe in &probes {
        let mut expected = None;
        for via in ["cli", "mcp"] {
            if via == "mcp" && matches!(probe.question, Question::Bar) {
                continue;
            }
            let name = format!("{via}.{}", probe.name);
            let mut failures = Vec::new();
            for (n, side) in served.iter_mut().enumerate() {
                let (args, tool) = probe.request(n);
                let calls = side.measure(&args, (via == "mcp").then_some(&tool))?;
                let problems = check_answers(&mut expected, labels[n], &calls);
                record(&mut figures[n], &name, &calls, problems.is_empty());
                let times = classes[n]
                    .entry((via, probe.class()))
                    .or_insert_with(|| Some(Vec::new()));
                if !problems.is_empty() {
                    *times = None;
                } else if let Some(times) = times {
                    times.extend(calls.iter().skip(1).map(|call| call.seconds * 1000.0));
                }
                failures.extend(problems);
                for (round, call) in calls.iter().enumerate() {
                    samples[n].push(json!({
                        "call": name, "class": probe.class(), "client": via, "round": round,
                        "client_ms": call.seconds * 1000.0, "metadata": call.metadata,
                        "failure": call.failure, "daemon": call.cost,
                    }));
                }
            }
            let equal = failures.is_empty();
            differs(name.clone(), (!equal).then(|| failures.join("; ")));
            timings.push(json!({
                "call": name,
                "class": probe.class(),
                "budget_ms": budget(probe.class()),
                "equal": equal,
            }));
        }
    }

    println!(
        "call (cold / warm median / warm p95 ms; warm SQLite steps): {}",
        labels.join(" | ")
    );
    for timing in &timings {
        let name = timing["call"].as_str().unwrap_or_default();
        let budget = timing["budget_ms"]
            .as_f64()
            .map_or("-".to_owned(), |ms| format!("{ms:.0} ms"));
        print!("{:<58.58} {budget:>9}", name);
        for figures in &figures {
            let figure = |what: &str| {
                figures
                    .get(&format!("{name}.{what}"))
                    .map_or_else(|| "-".to_owned(), |value| format!("{value:.1}"))
            };
            print!(
                " | {:>7} /{:>7} /{:>7};{:>8}",
                figure("cold_ms"),
                figure("warm_ms"),
                figure("warm_p95_ms"),
                figure("warm_sqlite_steps")
            );
        }
        println!("{}", if timing["equal"] == true { "" } else { " | NO" });
    }
    let different = differences.len();
    if comparing {
        println!(
            "{compared} comparisons, {different} different; {} sessions' rows in the stable views",
            every.len()
        );
    }
    for (figures, by_class) in figures.iter_mut().zip(classes) {
        for ((via, class), times) in by_class {
            let stats = times.as_deref().and_then(results::percentiles);
            figures.time(
                format!("{via}.class.{class}.warm_p50_ms"),
                stats.map(|v| v.0),
            );
            figures.time(
                format!("{via}.class.{class}.warm_p95_ms"),
                stats.map(|v| v.1),
            );
        }
    }
    let run = run_id("readers");
    for ((side, figures), samples) in sides.iter().zip(figures).zip(samples) {
        let results = Results {
            workload: "readers",
            run: run.clone(),
            binary: results::binary(&side.binary, true)?,
            sample: json!({"sessions_read_whole": chosen, "messages_read_with_trace": messages}),
            conditions: json!({
                "index_root": index_root, "clients": ["cli", "mcp"], "warm_runs": WARM_RUNS,
            }),
            outcome: if different == 0 {
                "completed"
            } else {
                "failed"
            }
            .into(),
            quiet: None,
            figures,
            detail: json!({
                "archive": side.archive,
                "calls": timings,
                "samples": samples,
                "comparisons": compared,
                "differences": differences,
                "stable_view_rows": stable_view_rows,
            }),
        };
        println!("{}", results.write(&out.join(&side.label))?.display());
    }
    match different {
        0 => Ok(()),
        _ if comparing => Err(format!("{different} reader answers differ")),
        _ => Err(format!("{different} calls failed")),
    }
}

#[cfg(test)]
mod fragment_tests;

#[cfg(test)]
mod answer_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reader_comparison_releases_its_copies_and_log() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        let source = root.join("source");
        let index_root = root.join("indexes");
        let out = root.join("reports");
        fs::create_dir_all(source.join("archive")).unwrap();
        fs::write(source.join("archive/archive.json"), "{}").unwrap();
        fs::create_dir_all(source.join("index")).unwrap();
        fs::write(source.join("index/index.db"), "source pages").unwrap();
        fs::create_dir(&index_root).unwrap();
        let side = Side {
            label: "before".into(),
            binary: "polylogue".into(),
            archive: source.clone(),
        };

        let served = Served::prepare(&side, &out, Some(&index_root)).unwrap();
        let copied_archive = served.client.archive.clone();
        let copied_index = copied_archive.join("index").canonicalize().unwrap();
        let log = served.log.clone();
        assert_eq!(
            fs::read(copied_index.join("index.db")).unwrap(),
            b"source pages"
        );
        assert!(!log.starts_with(&out));
        assert!(!copied_archive.starts_with(&out));
        fs::write(&log, "daemon log").unwrap();
        drop(served);
        assert!(!copied_archive.exists());
        assert!(!copied_index.exists());
        assert!(source.join("index/index.db").is_file());
        assert!(!log.exists());
        assert!(!out.join("before").exists());
    }

    #[test]
    fn stable_view_comparison_reaches_a_difference_after_the_first_page() {
        let mut offsets = Vec::new();
        let mut left = Vec::new();
        let (counts, difference) = compare_sql_rows(
            "SELECT * FROM v1_tool_calls ORDER BY call_id",
            |side, query| {
                let offset = query
                    .rsplit_once(" OFFSET ")
                    .unwrap()
                    .1
                    .parse::<usize>()
                    .unwrap();
                offsets.push((side, offset));
                let size = [128, 129][side];
                Ok((offset..size)
                    .take(VIEW_PAGE_ROWS)
                    .map(|_| json!({"call_id": "same"}))
                    .collect())
            },
            |rows| left.extend_from_slice(rows),
        )
        .unwrap();
        assert_eq!(offsets, [(0, 0), (1, 0), (0, 128), (1, 128)]);
        assert_eq!(counts, [128, 129]);
        assert_eq!(left.len(), 128);
        assert_eq!(difference.as_deref(), Some("128 rows against 129"));
    }

    #[test]
    fn stable_view_failure_reports_the_page_and_side() {
        let error = compare_sql_rows(
            "SELECT * FROM v1_links ORDER BY parent",
            |side, _| {
                if side == 0 {
                    Ok(Vec::new())
                } else {
                    Err("candidate: reply ended".to_owned())
                }
            },
            |_| {},
        )
        .unwrap_err();
        assert_eq!(
            error,
            "SELECT * FROM v1_links ORDER BY parent LIMIT 128 OFFSET 0: candidate: reply ended"
        );
    }
}
