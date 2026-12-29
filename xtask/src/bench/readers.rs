//! What readers get from a finished archive, and what it costs them. A side
//! is a `polylogue` executable and the archive it converged from a sample
//! (`bench cold --keep-archive`); each side's figures are one results file.
//! Two sides over the same inputs are also compared. Their archives may be
//! laid out differently; what is compared is what the command line answers: status counts, session listings with their summary columns,
//! sessions read in full page by page, the stable SQL views, queries and
//! measurements, and searches with their snippets.
//!
//! Each timed call is made once right after its daemon starts on an archive
//! whose files were dropped from the file cache (cold), then
//! [`WARM_RUNS`] times more (warm). Beside the time, the SQLite steps the
//! daemon spent on the call are read from its performance log
//! (`POLYLOGUE_LOG_PERFORMANCE=1`). The budget of each call's latency class
//! (docs/operations.md, latency classes) is printed beside the times.

use super::results::{Figures, Results};
use super::*;
use std::collections::{BTreeMap, BTreeSet};
use std::time::{Duration, Instant};

/// Tokens per page while reading a whole session for comparison.
const WALK_BUDGET: &str = "200000";
/// Tokens in a timed page: the page a model reads.
const PAGE_BUDGET: &str = "4000";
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
    steps: u64,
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
        // With --index-root the copy links to a directory of its own.
        pending.extend(self.index.iter().map(|index| index.path().to_owned()));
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
        self.request(&line)
    }

    fn request(&self, args: &[String]) -> Call {
        let before = unit::log_length(&self.log);
        let reply = self.client.request(args);
        let steps = sqlite_steps(&unit::log_after(&self.log, before));
        Call::from_reply(args, reply, steps)
    }
}

impl Call {
    fn from_reply(args: &[String], reply: daemon::Reply, steps: u64) -> Self {
        let answered = reply.answered();
        let envelope = reply.value.unwrap_or(Value::Null);
        // The status bar prints its own one-field JSON object. Its words
        // include live process state, which differs between two runs.
        if args == ["status", "--line"] {
            return Call {
                content: None,
                metadata: Value::Null,
                seconds: reply.seconds,
                steps,
                failure: (!answered || envelope["line"].as_str().is_none_or(str::is_empty)).then(
                    || {
                        format!(
                            "status line missing (exit {:?}): {}",
                            reply.code, reply.error
                        )
                    },
                ),
            };
        }
        let failure = (!answered
            || envelope.get("value").is_none()
            || !matches!(
                envelope["outcome"].as_str(),
                Some("ok" | "empty" | "degraded")
            ))
        .then(|| match envelope["error"]["message"].as_str() {
            Some(message) => message.to_owned(),
            None => format!(
                "client exit {:?} without an answer: {}",
                reply.code, reply.error
            ),
        });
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
            seconds: reply.seconds,
            steps,
            failure,
        }
    }
}

/// The SQLite steps of the reads a stretch of a daemon's log records
/// (`read OPERATION (REQUEST) answered in 1.2 ms, 345 SQLite steps`).
fn sqlite_steps(log: &str) -> u64 {
    log.lines()
        .filter(|line| line.contains("read ") && line.contains(" ms, "))
        .filter_map(|line| {
            line.split_once(" SQLite steps")?
                .0
                .rsplit(' ')
                .next()?
                .parse::<u64>()
                .ok()
        })
        .sum()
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
    // Whether a source was walked or was quiet since belongs to the process.
    let origins: Vec<_> = status["origins"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|row| row["sessions"] != 0)
        .map(|row| json!([row["origin"], row["sessions"], row["newest_active"]]))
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

/// One call both sides are asked, with its latency class.
struct Probe {
    name: String,
    class: &'static str,
    /// The command line for every side, or one for each where it carries a
    /// cursor, which only the side that issued it can read.
    args: Vec<Vec<String>>,
}

impl Probe {
    fn args(&self, side: usize) -> &[String] {
        self.args.get(side).unwrap_or(&self.args[0])
    }
}

fn same(name: &str, class: &'static str, args: &[&str]) -> Probe {
    Probe {
        name: name.to_owned(),
        class,
        args: vec![args.iter().map(|arg| (*arg).to_owned()).collect()],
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
    let mut probes = vec![
        same("status", "status", &["status"]),
        same("status bar", "status-line", &["status", "--line"]),
        same("recall brief", "brief", &["deadline", "brief"]),
        same("word since a date", "search", &["error since:2026-08-01"]),
        same("word in a repository", "search", &["error repo:polylogue"]),
        same(
            "word in user messages",
            "search",
            &["messages where error role:user"],
        ),
        same("sessions waiting for triage", "search", &["triage"]),
        same(
            "session cost since a date",
            "search",
            &["sessions where since:2026-08-01 | agg count(), sum(cost)"],
        ),
        same(
            "the 50 sessions last active",
            "search",
            &["sessions | sort by last_active desc | limit 50"],
        ),
        same("sessions of one origin", "search", &["origin:codex"]),
        same("sessions since a date", "search", &["since:2026-08-01"]),
        same(
            "messages in a time range, by model",
            "search",
            &["messages where role:assistant since:2026-08-01 | group by model | count"],
        ),
        same(
            "sessions by origin",
            "search",
            &["sessions | group by origin | count"],
        ),
        same(
            "messages by role",
            "search",
            &["messages | group by role | count"],
        ),
        same(
            "failed tool calls by tool",
            "search",
            &["tool_calls where outcome:error | group by tool | count"],
        ),
        same(
            "tool calls by tool",
            "search",
            &["tool_calls | group by tool | count"],
        ),
        // A rare tool over a long period and a common one over a short one.
        same(
            "calls by tool prefix in the last month",
            "search",
            &[
                r#"tool_calls where glob(tool, "mcp__sinex*") = true since:30d | group by tool | count"#,
            ],
        ),
        same(
            "calls to a common tool in the last day",
            "search",
            &["tool_calls where tool:Bash since:1d | count"],
        ),
        same(
            "calls whose command holds a word",
            "search",
            &["tool_calls where command:git | limit 20"],
        ),
        same(
            "calls whose command holds a phrase, counted",
            "search",
            &["tool_calls where command:\"git status\" | count"],
        ),
        same(
            "calls whose path holds a word",
            "search",
            &["tool_calls where path:src | limit 20"],
        ),
    ];
    for words in ["error", "rate limit", "\"cargo test\"", "deadline exceeded"] {
        probes.push(same(&format!("search for {words}"), "search", &[words]));
    }
    for measure in ["daily:sessions", "outcomes", "facets"] {
        probes.push(same(
            &format!("measure {measure}"),
            "search",
            &[&format!(
                "sessions where since:2026-06-01 | measure {measure}"
            )],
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

fn page_probe(name: String, session: &str, cursors: &[&Option<String>]) -> Probe {
    let page = |cursor: &&Option<String>| {
        let mut args = vec![
            format!("session:{session}"),
            "read".to_owned(),
            "--budget".to_owned(),
            PAGE_BUDGET.to_owned(),
        ];
        if let Some(cursor) = cursor {
            args.extend(["--cursor".to_owned(), cursor.clone()]);
        }
        args
    };
    Probe {
        name,
        class: "read",
        args: cursors.iter().map(page).collect(),
    }
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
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
        probes.push(same(
            &format!("context of session {n}"),
            "read",
            &[
                &reference,
                "read",
                "--view",
                "context",
                "--budget",
                PAGE_BUDGET,
            ],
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
        let at = |n: usize| -> Vec<_> { walks.iter().map(|walk| &walk.cursors[n]).collect() };
        let pages = walks.iter().map(|walk| walk.pages.len()).min().unwrap_or(1);
        probes.push(page_probe(
            format!("first page of session {n}, of {lines} lines"),
            session,
            &at(0),
        ));
        probes.push(page_probe(
            format!("a page from the middle of session {n}, of {lines} lines"),
            session,
            &at(pages / 2),
        ));
        probes.push(page_probe(
            format!("a page near the end of session {n}, of {lines} lines"),
            session,
            &at(pages - 1),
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

    // Compare the actual timed replies after the cold and warm requests.
    let mut timings = Vec::new();
    let mut figures = vec![Figures::default(); sides.len()];
    for probe in &probes {
        let mut cold = Vec::new();
        let mut warm = Vec::new();
        let mut p95 = Vec::new();
        let mut expected = None;
        let mut failures = Vec::new();
        for (n, side) in served.iter_mut().enumerate() {
            let (args, label) = (probe.args(n), labels[n]);
            side.restart_cold()?;
            let calls: Vec<_> = (0..=WARM_RUNS).map(|_| side.request(args)).collect();
            let problems = check_answers(&mut expected, label, &calls);
            let valid = problems.is_empty();
            failures.extend(problems);
            let (first, later) = calls.split_first().expect("one cold request");
            cold.push((first.seconds * 1000.0, first.steps));
            // With five warm samples the nearest-rank p95 is the slowest.
            p95.push(valid.then(|| later.iter().map(|c| c.seconds * 1000.0).fold(0.0, f64::max)));
            warm.push((
                median(later.iter().map(|call| call.seconds * 1000.0).collect()),
                later.iter().map(|call| call.steps).min().unwrap_or(0),
            ));
        }
        let difference = (!failures.is_empty()).then(|| failures.join("; "));
        let equal = difference.is_none();
        differs(probe.name.clone(), difference);
        timings.push(json!({
            "call": probe.name,
            "class": probe.class,
            "budget_ms": budget(probe.class),
            "equal": equal,
        }));
        for (n, figures) in figures.iter_mut().enumerate() {
            figures.time(format!("{}.warm_p95_ms", probe.name), p95[n]);
            for (when, (ms, steps)) in [("cold", cold[n]), ("warm", warm[n])] {
                figures.time(format!("{}.{when}_ms", probe.name), Some(ms));
                figures.work(
                    format!("{}.{when}_sqlite_steps", probe.name),
                    Some(steps as f64),
                );
            }
        }
    }
    for side in &mut served {
        side.stop()?;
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
            let figure = |what: &str| figures.get(&format!("{name}.{what}")).unwrap_or(0.0);
            print!(
                " | {:>7.1} /{:>7.1} /{:>7};{:>8}",
                figure("cold_ms"),
                figure("warm_ms"),
                figures
                    .get(&format!("{name}.warm_p95_ms"))
                    .map_or("-".to_owned(), |ms| format!("{ms:.1}")),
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
    let run = run_id("readers");
    for (side, figures) in sides.iter().zip(figures) {
        let results = Results {
            workload: "readers",
            run: run.clone(),
            binary: results::binary(&side.binary, true)?,
            sample: json!({"sessions_read_whole": chosen, "messages_read_with_trace": messages}),
            conditions: json!({"index_root": index_root}),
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
