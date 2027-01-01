//! One foreground workload for both cold fills and append replays.
//! Latency measures a request. First answers are timed from daemon launch.
use super::{
    daemon::{self, Client},
    results::{self, Figures},
};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    sync::mpsc::{self, Receiver, RecvTimeoutError},
    thread,
    time::{Duration, Instant},
};

pub(super) const MIX: [&str; 4] = ["list", "read", "search", "brief"];

pub(super) struct Load {
    stop: mpsc::Sender<()>,
    worker: Option<thread::JoinHandle<Vec<ReadTiming>>>,
}

impl Load {
    pub fn start(client: &Client, per_minute: u32, started: Instant) -> Self {
        let (stop, until) = mpsc::channel();
        let worker = (per_minute > 0).then(|| {
            let client = client.clone();
            thread::spawn(move || {
                read_load(|args| client.request(args), per_minute, until, started)
            })
        });
        Self { stop, worker }
    }

    /// Only a completed fill requests one last observation of missing milestones.
    pub fn finish_fill(self) -> Result<Vec<ReadTiming>, String> {
        // There is no receiver at zero load. A worker panic is reported by the join.
        self.stop.send(()).ok();
        self.finish()
    }

    pub fn finish(self) -> Result<Vec<ReadTiming>, String> {
        drop(self.stop);
        self.worker
            .map(thread::JoinHandle::join)
            .transpose()
            .map(Option::unwrap_or_default)
            .map_err(|panic| format!("read load panicked: {panic:?}"))
    }
}

/// A word worth searching for in a title: its longest alphabetic run of
/// five letters or more.
pub(super) fn search_word(title: &str) -> Option<String> {
    title
        .split(|c: char| !c.is_alphabetic())
        .filter(|w| w.chars().count() >= 5)
        .max_by_key(|w| w.chars().count())
        .map(str::to_lowercase)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Evidence {
    Partial,
    Complete,
}

/// Empty answers still have latency. Only a response containing actual
/// evidence with explicit scope information can establish coverage.
fn evidence(class: &str, answer: &Value, code: Option<i32>) -> Option<Evidence> {
    let reply = &answer["value"]["reply"];
    let step = &reply["steps"][0]["outcome"];
    let payload = &step["reply"]["reply"];
    let (items, missing) = match class {
        "list" | "search" => (&reply["rows"], Some(&reply["incomplete"])),
        "read" if step["status"] == "done" => (
            &payload["document"]["items"],
            Some(&payload["snapshot"]["incomplete"]),
        ),
        "brief" if step["status"] == "done" => {
            let coverage = payload["coverage"].as_object()?;
            coverage.get("position")?.as_object()?;
            // BriefArchiveScope omits an empty missing list.
            (&payload["prepared"]["refs"], coverage.get("missing"))
        }
        _ => return None,
    };
    if items.as_array()?.is_empty() {
        return None;
    }
    let complete = match missing {
        Some(gaps) => gaps.as_array()?.is_empty(),
        None => true,
    };
    Some(
        if complete && code == Some(0) && answer["outcome"] == "ok" {
            Evidence::Complete
        } else {
            Evidence::Partial
        },
    )
}

pub(super) struct ReadTiming {
    class: &'static str,
    seconds: f64,
    failure: Option<Value>,
    returned: f64,
    evidence: Option<Evidence>,
    at_completion: bool,
}

impl ReadTiming {
    pub(super) fn from_reply(returned: f64, class: &'static str, reply: daemon::Reply) -> Self {
        let failure = (!reply.answered()).then(|| {
            json!({
                "exit_code": reply.code,
                "error": reply.value.as_ref().and_then(|v| v.get("error")),
                "notes": reply.value.as_ref().and_then(|v| v.get("notes")),
                "stderr": reply.error,
            })
        });
        let evidence = if failure.is_none() {
            reply
                .value
                .as_ref()
                .and_then(|v| evidence(class, v, reply.code))
        } else {
            None
        };
        Self {
            returned,
            evidence,
            class,
            seconds: reply.seconds,
            at_completion: false,
            failure,
        }
    }
}

/// Keep the question fixed as more sessions become visible. A brief of
/// the benchmark process's checkout would measure an unrelated directory.
#[derive(Default)]
struct Targets {
    session: Option<String>,
    directory: Option<String>,
    word: Option<String>,
}

impl Targets {
    fn observe(&mut self, rows: &[Value]) {
        if self.session.is_none()
            && let Some(row) = rows.first()
            && let Some(id) = row["id"].as_str()
        {
            self.session = Some(format!("session:{id}"));
            self.word = row["title"].as_str().and_then(search_word);
        }
        if self.directory.is_none() {
            self.directory = rows
                .iter()
                .filter_map(|row| row["cwd"].as_str())
                .find(|dir| std::path::Path::new(dir).is_absolute())
                .map(str::to_owned);
        }
    }
}

fn read_load(
    mut request: impl FnMut(&[&str]) -> daemon::Reply,
    per_minute: u32,
    until: Receiver<()>,
    started: Instant,
) -> Vec<ReadTiming> {
    let mut timings = Vec::new();
    let interval = Duration::from_secs_f64(60.0 / f64::from(per_minute));
    let mut targets = Targets::default();
    let mut probe = |requested, targets: &mut Targets| {
        let (class, reply) = match (
            requested,
            targets.session.as_deref(),
            targets.directory.as_deref(),
        ) {
            ("read", Some(id), _) => ("read", request(&[id, "read", "--budget", "4000"])),
            ("brief", _, Some(dir)) => ("brief", request(&["brief", "--cwd", dir])),
            ("search", Some(_), _) => {
                let word = targets.word.as_deref().unwrap_or("test");
                (
                    "search",
                    request(&[
                        format!("messages where \"{word}\"").as_str(),
                        "--page-size",
                        "5",
                    ]),
                )
            }
            _ => {
                let reply = request(&["sessions", "--page-size", "20"]);
                if let Some(rows) = reply.value.as_ref().and_then(daemon::rows) {
                    targets.observe(rows);
                }
                ("list", reply)
            }
        };
        ReadTiming::from_reply(started.elapsed().as_secs_f64(), class, reply)
    };
    let mut delay = Duration::ZERO;
    loop {
        match until.recv_timeout(delay) {
            Err(RecvTimeoutError::Disconnected) => return timings,
            Ok(()) => break,
            Err(RecvTimeoutError::Timeout) => {}
        }
        let began = Instant::now();
        timings.push(probe(MIX[timings.len() % MIX.len()], &mut targets));
        delay = interval.saturating_sub(began.elapsed());
    }

    // The last periodic request may predate convergence by a whole cycle.
    // Ask only outstanding questions. Do not substitute extra listings for
    // missing targets when no more sessions are expected.
    for class in MIX {
        let covered = timings
            .iter()
            .any(|t| t.class == class && t.evidence == Some(Evidence::Complete));
        match class {
            "list" if targets.session.is_none() || targets.directory.is_none() => {}
            "read" | "search" if targets.session.is_none() => continue,
            "brief" if targets.directory.is_none() => continue,
            _ if covered => continue,
            _ => {}
        }
        let mut timing = probe(class, &mut targets);
        timing.at_completion = true;
        timings.push(timing);
    }
    timings
}

/// Read latency figures by class: p50, p95 and largest.
pub(super) fn read_figures(figures: &mut Figures, timings: &[ReadTiming]) -> Value {
    let mut by_class: BTreeMap<&str, Vec<f64>> = BTreeMap::new();
    let mut failed: BTreeMap<&str, usize> = BTreeMap::new();
    let mut failures = Vec::new();
    let mut completion = BTreeMap::new();
    for (turn, timing) in timings.iter().enumerate() {
        if timing.at_completion {
            completion.insert(timing.class, json!({
                "seconds": timing.seconds, "returned_seconds": timing.returned,
                "nonempty": timing.evidence.is_some(), "complete": timing.evidence == Some(Evidence::Complete),
                "failure": timing.failure
            }));
            continue;
        }
        if let Some(reason) = &timing.failure {
            *failed.entry(timing.class).or_default() += 1;
            failures.push(json!({
                "probe": turn + 1, "class": timing.class, "seconds": timing.seconds, "reason": reason
            }));
        } else {
            by_class
                .entry(timing.class)
                .or_default()
                .push(timing.seconds);
        }
    }
    if !timings.is_empty() {
        for class in MIX {
            let mut observed = timings
                .iter()
                .filter(|t| t.class == class && t.evidence.is_some());
            let first = observed.next();
            let complete = first
                .into_iter()
                .chain(observed)
                .find(|t| t.evidence == Some(Evidence::Complete));
            figures.time(
                format!("read.{class}.first_nonempty_seconds"),
                first.map(|t| t.returned),
            );
            figures.time(
                format!("read.{class}.first_complete_nonempty_seconds"),
                complete.map(|t| t.returned),
            );
        }
    }
    for (class, values) in &by_class {
        let (p50, p95, max) = results::percentiles(values).expect("a class has values");
        figures.time(format!("read.{class}.p50_seconds"), Some(p50));
        figures.time(format!("read.{class}.p95_seconds"), Some(p95));
        figures.time(format!("read.{class}.max_seconds"), Some(max));
    }
    let mut detail = json!({"answered": by_class.iter().map(|(k, v)| (k.to_string(), v.len())).collect::<BTreeMap<_, _>>(),
           "failed": failed, "failures": failures});
    if !completion.is_empty() {
        detail["at_completion"] = json!(completion);
    }
    detail
}

#[test]
fn first_evidence_and_first_covered_answer_are_different_observations() {
    let step = |kind, payload| json!({"steps":[{"outcome":{"status":"done","reply":{"kind":kind,"reply":payload}}}]});
    let timing = |at, class, code, payload| {
        ReadTiming::from_reply(
            at,
            class,
            daemon::Reply {
                code: Some(code),
                seconds: 0.125,
                value: Some(
                    json!({"outcome": if code == 5 {"degraded"} else {"ok"}, "value":{"reply":payload}}),
                ),
                error: String::new(),
            },
        )
    };
    let timings = [
        timing(1., "list", 0, json!({"rows":[],"incomplete":[]})),
        timing(2., "list", 5, json!({"rows":[{}],"incomplete":[]})),
        timing(3., "list", 0, json!({"rows":[{}],"incomplete":[]})),
        timing(
            4.,
            "read",
            0,
            step(
                "read",
                json!({"document":{"items":[{}]},"snapshot":{"incomplete":[]}}),
            ),
        ),
        timing(
            5.,
            "search",
            0,
            json!({"rows":[{}],"incomplete":["search_text"]}),
        ),
        timing(
            6.,
            "brief",
            0,
            step("brief", json!({"prepared":{"refs":["a"]}})),
        ),
        timing(
            7.,
            "brief",
            0,
            step(
                "brief",
                json!({"prepared":{"refs":["a"]},"coverage":{"position":{},"missing":["files_not_read"]}}),
            ),
        ),
        timing(
            8.,
            "brief",
            0,
            step(
                "brief",
                json!({"prepared":{"refs":["a"]},"coverage":{"position":{}}}),
            ),
        ),
    ];
    let mut figures = Figures::default();
    let detail = read_figures(&mut figures, &timings);
    assert_eq!(detail["answered"]["list"], 3);
    for (class, first, covered) in [
        ("list", 2., Some(3.)),
        ("read", 4., Some(4.)),
        ("search", 5., None),
        ("brief", 7., Some(8.)),
    ] {
        assert_eq!(
            figures.get(&format!("read.{class}.first_nonempty_seconds")),
            Some(first)
        );
        assert_eq!(
            figures.get(&format!("read.{class}.first_complete_nonempty_seconds")),
            covered
        );
    }
}

#[test]
fn later_arrivals_do_not_move_the_foreground_question() {
    let mut targets = Targets::default();
    targets.observe(&[json!({"id":"first", "title":"Question", "cwd":"relative"})]);
    assert!(targets.directory.is_none());
    targets.observe(&[json!({"id":"next", "title":"Another", "cwd":"/sample"})]);
    targets.observe(&[json!({"id":"later", "cwd":"/other"})]);
    assert_eq!(targets.directory.as_deref(), Some("/sample"));
    assert_eq!(targets.session.as_deref(), Some("session:first"));
    assert_eq!(targets.word.as_deref(), Some("question"));
}

#[test]
fn a_completed_fill_probes_only_missing_answers_outside_the_periodic_load() {
    let (stop, until) = mpsc::channel();
    let mut calls = Vec::new();
    let timings = read_load(
        |args| {
            calls.push(args[0].to_owned());
            let payload = match args[0] {
                "sessions" => {
                    stop.send(()).unwrap();
                    json!({"rows":[{"id":"one","title":"Question","cwd":"/sample"}],"incomplete":[]})
                }
                "session:one" => {
                    json!({"steps":[{"outcome":{"status":"done","reply":{"reply":{"document":{"items":[{}]},"snapshot":{"incomplete":[]}}}}}]})
                }
                "messages where \"question\"" => json!({"rows":[],"incomplete":[]}),
                "brief" => {
                    assert_eq!(args[2], "/sample");
                    return daemon::Reply {
                        code: Some(4),
                        value: None,
                        seconds: 2.,
                        error: "deadline".into(),
                    };
                }
                other => panic!("unexpected probe {other}"),
            };
            daemon::Reply {
                code: Some(0),
                value: Some(json!({"outcome":"ok","value":{"reply":payload}})),
                seconds: 0.1,
                error: String::new(),
            }
        },
        1,
        until,
        Instant::now(),
    );
    assert_eq!(
        calls,
        [
            "sessions",
            "session:one",
            "messages where \"question\"",
            "brief"
        ]
    );
    let mut figures = Figures::default();
    let detail = read_figures(&mut figures, &timings);
    assert_eq!(detail["answered"], json!({"list":1}));
    assert_eq!(detail["failed"], json!({}));
    assert_eq!(detail["at_completion"]["brief"]["failure"]["exit_code"], 4);
    assert_eq!(detail["at_completion"]["search"]["nonempty"], false);
    assert!(
        figures
            .get("read.read.first_complete_nonempty_seconds")
            .is_some()
    );
    assert_eq!(figures.get("read.read.p95_seconds"), None);
    assert_eq!(
        figures.get("read.search.first_complete_nonempty_seconds"),
        None
    );
}

#[test]
fn a_final_empty_listing_does_not_replace_missing_targets() {
    for completed in [false, true] {
        let (stop, until) = mpsc::channel();
        if completed {
            stop.send(()).unwrap();
        }
        drop(stop);
        let timings = read_load(
            |args| {
                assert_eq!(args[0], "sessions");
                daemon::Reply {
                    code: Some(1),
                    value: Some(json!({"value":{"reply":{"rows":[]}}})),
                    seconds: 0.1,
                    error: String::new(),
                }
            },
            1,
            until,
            Instant::now(),
        );
        assert_eq!(timings.len(), usize::from(completed));
    }
}
