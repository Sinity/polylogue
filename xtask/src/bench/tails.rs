//! The last pages of real sessions: a private copy of a sample run's
//! archive served by the daemon, read through the CLI in pages. Each
//! session is walked to its end in large pages to find the cursors of its
//! last two small pages; the daemon restarts, then those pages are timed on
//! the first request (cold) and three times more (warm).

use super::*;
use std::time::{Duration, Instant};

/// Tokens in a timed page: eight times the 4,000-token page a model reads.
const PAGE: &str = "32768";
/// Tokens per page while walking to the end.
const WALK: &str = "4000000";
/// How long a daemon may take to answer, and then to catch up.
const START: Duration = Duration::from_secs(600);

/// The archive copy served without sources, in a cleared environment: the
/// daemon reads and writes nothing outside the run.
struct Reader {
    client: daemon::Client,
    log: PathBuf,
}

impl Reader {
    /// Starts the daemon and waits until it has caught up; the seconds
    /// until it first answered status.
    fn start(&self) -> Result<(daemon::Served, f64), String> {
        let began = Instant::now();
        let mut served = daemon::Served::start(&self.client, &["--no-sources"], &self.log, START)?;
        let answered = began.elapsed().as_secs_f64();
        let mut after = None;
        loop {
            served.check_running()?;
            if began.elapsed() > START {
                return Err(format!(
                    "the daemon did not catch up within {START:?}; see {}",
                    self.log.display()
                ));
            }
            let status = self.client.wait_status(Duration::from_secs(60), after)?;
            if super::cold::caught_up(&status) {
                return Ok((served, answered));
            }
            after = status["changes"].as_u64();
        }
    }

    /// One CLI request's answer and how long it took. A request that is
    /// not answered (any exit but success, empty or degraded) is an error.
    fn request(&self, args: &[&str]) -> Result<(Value, f64), String> {
        let reply = self.client.request(args);
        if !reply.answered() {
            return Err(format!("{args:?} exited {:?}: {}", reply.code, reply.error));
        }
        let answer = reply
            .value
            .as_ref()
            .and_then(|envelope| envelope.get("value"))
            .cloned()
            .ok_or_else(|| format!("{args:?} returned no value"))?;
        Ok((answer, reply.seconds))
    }

    fn page(
        &self,
        session: &str,
        budget: &str,
        cursor: Option<&str>,
    ) -> Result<(Value, f64), String> {
        let mut args = vec![session, "read", "--budget", budget];
        if let Some(cursor) = cursor {
            args.extend(["--cursor", cursor]);
        }
        let (answer, took) = self.request(&args)?;
        let page = answer
            .pointer("/reply/steps/0/outcome/reply/reply")
            .cloned()
            .ok_or_else(|| format!("read returned no page: {answer}"))?;
        Ok((page, took))
    }
}

/// The rows of a query listing.
fn rows(answer: &Value) -> Result<&[Value], String> {
    answer
        .get("rows")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .ok_or_else(|| format!("query returned no rows: {answer}"))
}

fn next_cursor(page: &Value) -> Result<Option<String>, String> {
    let footer = page
        .pointer("/document/footer")
        .ok_or("read page has no footer")?;
    if footer["next"].is_null() {
        return Ok(None);
    }
    footer
        .pointer("/next/arguments/steps/0/cursor")
        .and_then(Value::as_str)
        .map(|cursor| Some(cursor.to_owned()))
        .ok_or_else(|| format!("read continuation has no cursor: {footer}"))
}

/// The cursor after `page`; a cursor already seen is an error, so a read
/// whose continuation does not advance cannot loop.
fn advance(
    page: &Value,
    seen: &mut std::collections::BTreeSet<String>,
) -> Result<Option<String>, String> {
    let next = next_cursor(page)?;
    if let Some(cursor) = &next
        && !seen.insert(cursor.clone())
    {
        return Err(format!(
            "read continued from a cursor it gave before: {cursor}"
        ));
    }
    Ok(next)
}

/// The cursors of a session's last two small pages: from the start of its
/// last large page, read on in small pages to the end.
fn tail_cursors(reader: &Reader, session: &str) -> Result<(Vec<Option<String>>, usize), String> {
    let mut seen = std::collections::BTreeSet::new();
    let mut cursor: Option<String> = None;
    let mut last_large;
    let mut pages = 0;
    loop {
        let (page, _) = reader.page(session, WALK, cursor.as_deref())?;
        pages += 1;
        last_large = cursor.clone();
        cursor = advance(&page, &mut seen)?;
        if cursor.is_none() {
            break;
        }
    }
    let mut seen = std::collections::BTreeSet::new();
    let mut cursor = last_large;
    let mut small = Vec::new();
    loop {
        let (page, _) = reader.page(session, PAGE, cursor.as_deref())?;
        small.push(cursor.clone());
        cursor = advance(&page, &mut seen)?;
        if cursor.is_none() {
            break;
        }
    }
    let tail = small.split_off(small.len().saturating_sub(2));
    Ok((tail, pages))
}

pub(super) fn run(
    root: &Path,
    archive: &Path,
    largest: usize,
    named: &[String],
    binary: PathBuf,
) -> Result<(), String> {
    let _lock = lock(root)?;
    if !archive.join("index/index.db").exists() {
        return Err(format!("{} holds no archive", archive.display()));
    }
    let archive = std::path::absolute(archive).map_err(|e| e.to_string())?;
    // The daemon may write to what it serves; it serves a copy beside the
    // original, on its filesystem so the copy shares its blocks.
    let scratch = tempfile::Builder::new()
        .prefix(".polylogue-bench-tails-")
        .tempdir_in(archive.parent().unwrap_or(Path::new("/")))
        .map_err(|e| format!("a copy beside {}: {e}", archive.display()))?;
    let copy = scratch.path().join("archive");
    super::cold::copy_archive(&archive, &copy, None)?;
    let home = scratch.path().join("home");
    fs::create_dir_all(&home).map_err(|e| e.to_string())?;
    let mut environment = daemon::environment(scratch.path(), &home, &home.join(".local/state"))?;
    let _runtime = daemon::short_runtime(&mut environment)?;
    let reader = Reader {
        client: daemon::Client {
            binary: std::path::absolute(binary).map_err(|e| e.to_string())?,
            archive: copy,
            environment,
        },
        log: scratch.path().join("daemon.log"),
    };
    let load = bench::LoadMonitor::start()?;
    let (daemon, status_seconds) = reader.start()?;
    let (answer, _) = reader.request(&[&format!(
        "sessions | sort by messages desc | limit {largest}"
    )])?;
    let mut sessions: Vec<String> = rows(&answer["reply"])?
        .iter()
        .filter_map(|row| row["id"].as_str().map(|id| format!("session:{id}")))
        .collect();
    sessions.extend(named.iter().cloned());
    let mut tails = Vec::new();
    for session in &sessions {
        let began = Instant::now();
        let (tail, pages) = tail_cursors(&reader, session)?;
        tails.push((session.clone(), tail, pages, began.elapsed().as_secs_f64()));
    }
    daemon.stop()?;
    let mut measured = Vec::new();
    let mut slowest: f64 = 0.0;
    for (session, tail, pages, walk_seconds) in tails {
        let (daemon, _) = reader.start()?;
        let timed = || -> Result<Vec<f64>, String> {
            tail.iter()
                .map(|cursor| Ok(reader.page(&session, PAGE, cursor.as_deref())?.1))
                .collect()
        };
        let cold = timed()?;
        let mut warm = Vec::new();
        for _ in 0..3 {
            warm.extend(timed()?);
        }
        daemon.stop()?;
        slowest = cold.iter().chain(&warm).fold(slowest, |a, b| a.max(*b));
        measured.push(json!({
            "session": session, "walk_pages": pages, "walk_seconds": walk_seconds,
            "cold_tail_page_seconds": cold, "warm_tail_page_seconds": warm,
        }));
    }
    let load = load.finish()?;
    let metrics = json!({
        "status_seconds": status_seconds,
        "slowest_tail_page_seconds": slowest,
        "sessions": measured,
    });
    let store = Store::open().map_err(|e| e.to_string())?;
    let checkout = checkout()?;
    let id = bench::record(
        &store,
        &checkout,
        "polylogue",
        "tails",
        &archive.display().to_string(),
        &archive,
        &json!({"result": metrics, "load": load.to_json()}),
    )
    .map_err(|e| e.to_string())?;
    println!(
        "{}",
        serde_json::to_string_pretty(
            &json!({"run": id, "result": metrics, "load": load.to_json()})
        )
        .unwrap_or_default()
    );
    Ok(())
}
