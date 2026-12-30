//! `xtask bench`: representative measurements of the shipped binary.
//!
//! `inventory` lists the population (a home and its exports) and `sample`
//! draws nested, deterministic samples from it. `census` describes a real
//! archive from a settled index, `slice` draws a checked, representative
//! part of it from a read-only snapshot (`archive_sample.rs`), and `synth`
//! writes a synthetic population shaped like a census (`synth.rs`), or like
//! the profile `fit` makes of one. `case` writes one pathology at a chosen
//! size and `exponent` tells how costs grow with it (`case.rs`). `growth`
//! does so for single operations, which their crates' tests declare. The
//! workloads (`cold`,
//! `restart`, `reindex`, `reparse`, `appends`, `start`) drive the shipped `polylogue`
//! binary as a black box through its command line and `status --json`, its
//! daemon in a transient systemd unit under the run's limits. Each run
//! writes one results file
//! (`results.rs`), `pair` runs a workload alternately for two builds, and
//! `compare` reports the median per-pair ratio of every figure with an
//! interval. `profile` runs a workload under a profiler and, under perf,
//! folds its stacks by kind of thread (`profile.rs`). `readers` compares and
//! times command-line reads of finished archives, and `reads` times them
//! through every client. `sql` keeps what each statement cost in a run and
//! compares two (`sql.rs`).
mod answers;
mod appends;
mod archive_sample;
mod case;
mod cold;
mod compare;
mod foreground;
mod growth;
mod hook;
mod inventory;
mod profile;
mod readers;
mod reads;
mod results;
mod runtime;
mod sample;
mod sql;
mod start;
mod synth;
mod unit;

use polylogue_testkit::daemon;
use serde_json::{Value, json};
use std::{
    env, fs,
    path::{Path, PathBuf},
    process::{Command, ExitCode},
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

pub(crate) fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

static RUNS: AtomicU64 = AtomicU64::new(0);

/// A run's name, which sorts in the order runs started.
pub(crate) fn run_id(workload: &str) -> String {
    format!(
        "{workload}-{:010}-{}-{:04}",
        unix_now(),
        std::process::id(),
        RUNS.fetch_add(1, Ordering::Relaxed)
    )
}

/// A workload that `pair` and `profile` can run.
#[derive(Debug, Clone, clap::Subcommand)]
pub enum Workload {
    /// Prompt and stop hook latency in a modified Git checkout.
    Hook(hook::Args),
    /// The daemon converging a sample from nothing.
    Cold(cold::ColdArgs),
    /// A cold run with the daemon killed and restarted at chosen points.
    Restart(cold::RestartArgs),
    /// A recorded append trace replayed against a converged sample.
    Appends(appends::AppendsArgs),
    /// The daemon opening an existing archive, cold and warm.
    Start(start::StartArgs),
    /// A kept archive with its index removed, rebuilt by the daemon's
    /// catch-up to converged.
    Reindex(cold::ReindexArgs),
    /// A kept archive with its index, every origin parsed again as after a
    /// parser version change, to converged.
    Reparse(cold::ReparseArgs),
}

impl Workload {
    fn binary(&self) -> Option<&Path> {
        match self {
            Workload::Hook(_) => None,
            Workload::Cold(a) => a.binary.as_deref(),
            Workload::Restart(a) => a.cold.binary.as_deref(),
            Workload::Appends(a) => a.binary.as_deref(),
            Workload::Start(a) => a.binary.as_deref(),
            Workload::Reindex(a) => a.cold.binary.as_deref(),
            Workload::Reparse(a) => a.cold.binary.as_deref(),
        }
    }

    /// Runs the workload once and returns its results file. `binary` and
    /// `out` replace the workload's own; `wrapper` defaults to counting
    /// instructions where perf is installed (the append replay counts none:
    /// its daemon's life includes the convergence before the replay).
    fn run(
        &self,
        binary: Option<&Path>,
        wrapper: Option<unit::Wrapper>,
        out: Option<&Path>,
    ) -> Result<PathBuf, String> {
        if matches!(self, Workload::Hook(_)) && wrapper.is_some() {
            return Err("hook timing requires bench pair without a profiler".into());
        }
        let binary = binary
            .or(self.binary())
            .ok_or("--binary names the executable to measure")?;
        let measuring = unit::Wrapper::default_for_measuring;
        match self {
            Workload::Hook(args) => hook::run(
                args,
                binary,
                out.ok_or("bench pair requires an output directory")?,
            ),
            Workload::Cold(a) => cold::run(
                a,
                &[],
                cold::Start::Sample,
                binary,
                wrapper.unwrap_or_else(measuring),
                out,
            ),
            Workload::Restart(a) => cold::run(
                &a.cold,
                &a.at,
                cold::Start::Sample,
                binary,
                wrapper.unwrap_or_else(measuring),
                out,
            ),
            Workload::Appends(a) => {
                appends::run(a, binary, wrapper.unwrap_or(unit::Wrapper::Plain), out)
            }
            Workload::Start(a) => start::run(a, binary, wrapper.unwrap_or_else(measuring), out),
            Workload::Reindex(a) => cold::run(
                &a.cold,
                &a.at,
                cold::Start::StoredRecord(a),
                binary,
                wrapper.unwrap_or_else(measuring),
                out,
            ),
            Workload::Reparse(a) => cold::run(
                &a.cold,
                &[],
                cold::Start::ParsedAgain(a),
                binary,
                wrapper.unwrap_or_else(measuring),
                out,
            ),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum ProfileTool {
    /// samply: a Firefox Profiler file per daemon (`profile.json.gz-N`).
    Samply,
    /// `perf record --call-graph fp`: a `perf.data-N` per daemon, folded
    /// after the run into `perf.folded-N` and `perf-hot.json`.
    Perf,
    /// heaptrack: allocations, the heap at its peak and what was left at
    /// the end, by stack, of a build without its own allocator.
    Heaptrack,
}

#[derive(Debug, clap::Args)]
pub struct Bench {
    #[command(subcommand)]
    command: BenchCommand,
}

#[derive(Debug, clap::Subcommand)]
pub enum BenchCommand {
    /// Export only daemon measurements from status --details --json on stdin.
    Flight {
        #[arg(long)]
        out: PathBuf,
    },
    /// Compare SQLite work at geometric delivery history sizes.
    Scale {
        #[arg(long)]
        out: PathBuf,
    },
    /// List a population (ROOT/home and ROOT/exports): files and bytes by
    /// origin, format era, size band and compression, the largest groups per
    /// origin, and the exports with what they share.
    Inventory {
        root: PathBuf,
        /// The shipped `polylogue`, listing with its own discovery
        /// (`dev discover`).
        #[arg(long, conflicts_with = "listing")]
        discover: Option<PathBuf>,
        /// A saved output from `polylogue dev discover` for ROOT/home.
        #[arg(long)]
        listing: Option<PathBuf>,
        /// Import items outside ROOT: one absolute path (file or directory)
        /// per line, `#` starting a comment.
        #[arg(long)]
        imports: Option<PathBuf>,
        /// Messages per session from an existing index (TSV: origin, native
        /// session ID, messages), so the draw can stratify by session
        /// length.
        #[arg(long)]
        message_counts: Option<PathBuf>,
        /// Directory for inventory.jsonl, population.json and summary.json.
        #[arg(long)]
        out: PathBuf,
    },
    /// Draw a sample from an inventory and copy it into OUT/NAME.
    Sample {
        /// An inventory directory from `bench inventory`.
        #[arg(long)]
        inventory: PathBuf,
        /// Target size: 1G, 5G, 20G (decimal units).
        #[arg(long)]
        size: String,
        #[arg(long, default_value_t = 1)]
        seed: u64,
        #[arg(long)]
        out: PathBuf,
        /// The sample's directory name (default: SIZE-seedSEED).
        #[arg(long)]
        name: Option<String>,
        /// Include the groups an append trace names, for `bench appends`.
        #[arg(long)]
        trace: Option<PathBuf>,
    },
    /// Read a settled index of an archive and the archive's inputs into a
    /// census: every session's size and shape, which inputs state which
    /// sessions, lineage links, and every input's bytes, history and
    /// compression, and the order, timing and sizes of what happens inside
    /// each session (counts and identifiers only). With `--against`, compare
    /// the census of an index built from a slice with the population's.
    Census(archive_sample::CensusArgs),
    /// Draw a representative slice of an archive from its census, check its
    /// distributions against the population's, and copy it out of a
    /// read-only snapshot into a new archive home without an index.
    Slice(archive_sample::SliceArgs),
    /// Make a profile that can leave the machine out of a census: only
    /// aggregates at least five session families support, judged by
    /// held-out families. Or, with `--against`, check a census against a
    /// profile, failing when they differ.
    Fit(archive_sample::FitArgs),
    /// Generate a synthetic population shaped like a census, written as a
    /// source sample in OUT/NAME: Claude Code, Codex and hook spool files
    /// in its home and a ChatGPT export, with neutral text.
    Synth(synth::SynthArgs),
    /// Write one behaviour that makes readers slow, at a chosen size: a
    /// growing file, a prefix copied by resumes, one huge output, or one
    /// image attached again and again.
    Case(case::CaseArgs),
    /// How a workload's costs grow with its sample, from runs at two or
    /// more sizes. Fails when one grows faster than `--limit` allows.
    Exponent(case::ExponentArgs),
    /// Measure the operations the crates check for growth in their tests,
    /// at larger sizes. Fails when an answer is wrong, a cost grows faster
    /// than its family says or a slow variant passes.
    Growth(growth::GrowthArgs),
    Cold(cold::ColdArgs),
    Restart(cold::RestartArgs),
    /// Record how the files under a home grow, sizes and times only.
    Trace(appends::TraceArgs),
    Appends(appends::AppendsArgs),
    Start(start::StartArgs),
    Reindex(cold::ReindexArgs),
    Reparse(cold::ReparseArgs),
    /// Run a workload for two builds in alternation, then compare them.
    Pair {
        /// `LABEL=PATH` of the base build.
        #[arg(long)]
        before: String,
        /// `LABEL=PATH` of the changed build.
        #[arg(long)]
        after: String,
        /// Runs per build. Six pairs give a 96.9% interval for each median
        /// ratio.
        #[arg(long, default_value_t = 6, value_parser = clap::value_parser!(u32).range(1..))]
        pairs: u32,
        /// Directory for the pair's runs and its comparison.
        #[arg(long)]
        out: PathBuf,
        #[command(subcommand)]
        workload: Workload,
    },
    /// Compare two results files, or two directories of runs paired in
    /// name order.
    Compare {
        a: PathBuf,
        b: PathBuf,
    },
    /// Fail unless completed runs hold the same sessions with the same
    /// content, whatever their workloads: a cold run, a replay of appends,
    /// a rebuild.
    Answers {
        /// Results files, or directories of them.
        #[arg(required = true)]
        runs: Vec<PathBuf>,
    },
    /// Keep what each SQL statement cost the index writer in a run made with
    /// `--writer-profile`, and compare the runs kept.
    #[command(subcommand)]
    Sql(sql::SqlCommand),
    /// Run a workload once under a profiler; the profile is written in the
    /// run directory beside its results, and perf's stacks are folded there
    /// by kind of thread. A profiler that cannot record here is refused
    /// before the run. Use a build with symbols and frame pointers
    /// (docs/development.md#profiling).
    Profile {
        #[arg(long, value_enum)]
        tool: ProfileTool,
        /// Under perf, also record where and how long threads wait.
        #[arg(long)]
        blocked: bool,
        #[command(subcommand)]
        workload: Workload,
    },
    /// Compare the stacks of two profiled runs of the same work, given their
    /// run directories: CPU samples, blocked time, allocations and heap by
    /// function and kind of thread.
    ProfileDiff {
        before: PathBuf,
        after: PathBuf,
        /// Functions shown for each measure and direction.
        #[arg(long, default_value_t = 20)]
        top: usize,
    },
    /// The program whose known profile checks a profiler.
    #[command(hide = true)]
    Planted,
    /// What readers get from a build's archive and what it costs them: each
    /// call timed cold and warm against its latency class, with the SQLite
    /// steps the daemon spent on it. Given two builds over the same inputs,
    /// also every reader surface of their archives compared.
    Readers {
        /// A build and the archive it converged from the sample, as
        /// `LABEL=BINARY=ARCHIVE`: one, or first the build compared against,
        /// then the build compared.
        #[arg(long = "side", value_parser = readers::side)]
        sides: Vec<readers::Side>,
        /// Where the reports go. Use TMPDIR on the archives' filesystem.
        #[arg(long)]
        out: PathBuf,
        /// Keep each private index copy on this filesystem when it differs
        /// from the original archive's filesystem.
        #[arg(long)]
        index_root: Option<PathBuf>,
        /// Sessions read whole, taken from the largest and from the middle
        /// by size. Set to zero to skip whole-session reads.
        #[arg(long, default_value_t = 3)]
        sessions: usize,
        /// Compare every session's rows in the stable views, not only the
        /// chosen sessions'.
        #[arg(long)]
        every_session: bool,
        /// A message ID whose complete reading and source trace must agree.
        #[arg(long = "message", value_name = "ID")]
        messages: Vec<String>,
    },
    /// Cold and warm reads of two builds through the command line, MCP and
    /// a browser, over the archives a private manifest names.
    Reads {
        /// The offline archives, with what each scenario must answer.
        #[arg(long)]
        manifest: PathBuf,
        /// The base and the changed executable (LABEL=PATH), in run order.
        #[arg(long = "build", required = true)]
        builds: Vec<String>,
        /// Chrome or Chromium executable for the web client.
        #[arg(long)]
        browser: PathBuf,
        /// Directory for each build's results file.
        #[arg(long)]
        out: PathBuf,
        /// Warm repetitions after each operation's first request.
        #[arg(long, default_value_t = 20, value_parser = clap::value_parser!(u32).range(1..))]
        repetitions: u32,
    },
}

fn print(value: &Value) {
    println!(
        "{}",
        serde_json::to_string_pretty(value).unwrap_or_default()
    );
}

/// Prints a results file's figures after its run.
fn report(path: &Path) -> Result<(), String> {
    let recorded = results::read(path)?;
    let of_kind = |kind: results::Kind| -> serde_json::Map<String, Value> {
        recorded
            .figures
            .0
            .iter()
            .filter(|(_, k, _)| *k == kind)
            .map(|(name, _, value)| (name.clone(), json!(value)))
            .collect()
    };
    // Work figures hold under load; times count only from a quiet run.
    print(&json!({
        "results": path, "outcome": recorded.outcome,
        "work": of_kind(results::Kind::Work),
        "time": if recorded.quiet == Some(true) { json!(of_kind(results::Kind::Time)) }
                else { json!({"under_load": of_kind(results::Kind::Time)}) },
    }));
    Ok(())
}

/// Splits `LABEL=PATH`; a label is one plain word.
fn labelled(spec: &str) -> Result<(String, PathBuf), String> {
    let (label, path) = spec
        .split_once('=')
        .filter(|(label, path)| !label.is_empty() && !path.is_empty())
        .ok_or_else(|| format!("{spec:?} is not LABEL=PATH"))?;
    if !label
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
    {
        return Err(format!("{label:?} is not a plain label"));
    }
    let path = std::path::absolute(path).map_err(|e| e.to_string())?;
    Ok((label.to_owned(), path))
}

/// Whether the `index`th pair runs the base first: alternating, with the
/// starting arm taken from the pair's name so it is not always the base.
fn base_first(pair: &str, index: u32) -> bool {
    let start = blake3::hash(pair.as_bytes()).as_bytes()[0] & 1 == 0;
    start ^ (index % 2 == 1)
}

fn pair(
    before: &str,
    after: &str,
    pairs: u32,
    out: &Path,
    workload: &Workload,
) -> Result<(), String> {
    let arms = [labelled(before)?, labelled(after)?];
    if arms[0].0 == arms[1].0 {
        return Err("the two builds need different labels".into());
    }
    let id = run_id("pair");
    let dir = out.join(&id);
    let mut comparison = None;
    for index in 0..pairs {
        let order = if base_first(&id, index) {
            [0, 1]
        } else {
            [1, 0]
        };
        for arm in order {
            let (label, binary) = &arms[arm];
            let path = workload.run(Some(binary), None, Some(&dir.join(label)))?;
            eprintln!("pair {}/{pairs}, {label}: {}", index + 1, path.display());
        }
        // Refuse a mismatched or regressed pair before paying for another.
        let a = compare::load_set(&dir.join(&arms[0].0))?;
        let b = compare::load_set(&dir.join(&arms[1].0))?;
        let report = compare::compare(&a, &b)?;
        if index + 1 == pairs && runtime::regression(&report) {
            for (label, runs) in [("before", &a), ("after", &b)] {
                for (pair, run) in runs.iter().enumerate() {
                    if let Some(flight) = run.final_status.get("flight") {
                        runtime::capture(&dir.join(format!("{label}-{pair}")), flight)?;
                    }
                }
            }
        }
        comparison = Some(report);
    }
    let comparison = comparison.ok_or("at least one pair is required")?;
    let path = dir.join("comparison.json");
    fs::write(
        &path,
        serde_json::to_vec_pretty(&comparison).map_err(|e| e.to_string())?,
    )
    .map_err(|e| format!("{}: {e}", path.display()))?;
    print(&comparison);
    Ok(())
}

pub fn execute(options: Bench) -> ExitCode {
    let result = match options.command {
        BenchCommand::Flight { out } => runtime::flight(&out),
        BenchCommand::Scale { out } => runtime::scale(&out),
        BenchCommand::Inventory {
            root,
            discover,
            listing,
            imports,
            message_counts,
            out,
        } => (|| {
            let discovery = match (discover, listing) {
                (Some(binary), _) => inventory::Discovery::Binary(binary),
                (None, Some(listing)) => inventory::Discovery::Listing(listing),
                (None, None) => return Err("supply --discover or --listing".to_owned()),
            };
            let imports = match imports {
                Some(list) => inventory::read_import_list(&list)?,
                None => Vec::new(),
            };
            let mut rows = inventory::list(&root, &discovery, &imports)?;
            if let Some(counts) = message_counts {
                inventory::apply_message_counts(
                    &mut rows,
                    &inventory::read_message_counts(&counts)?,
                );
            }
            print(&inventory::write(&out, &root, &discovery, &rows)?);
            Ok(())
        })(),
        BenchCommand::Sample {
            inventory,
            size,
            seed,
            out,
            name,
            trace,
        } => sample::parse_size(&size)
            .and_then(|bytes| {
                let name = name.unwrap_or_else(|| format!("{size}-seed{seed}"));
                sample::create(&inventory, bytes, seed, &out, &name, trace.as_deref())
            })
            .map(|report| print(&report)),
        BenchCommand::Census(a) => archive_sample::census(&a).map(|v| print(&v)),
        BenchCommand::Slice(a) => archive_sample::slice(&a).map(|v| print(&v)),
        BenchCommand::Fit(a) => archive_sample::fit(&a).and_then(|(report, differing)| {
            print(&report);
            if !differing.is_empty() {
                Err(format!(
                    "differs from the profile: {}",
                    differing.join(", ")
                ))
            } else if report["outcome"] == "no_result" {
                Err(
                    "no result: no measure of these sessions could be judged by the profile; \
                     `origins` names what each side has"
                        .into(),
                )
            } else {
                Ok(())
            }
        }),
        BenchCommand::Case(a) => case::run(&a).map(|v| print(&v)),
        BenchCommand::Exponent(a) => case::exponents(&a).and_then(|(report, above)| {
            print(&report);
            if above.is_empty() {
                Ok(())
            } else {
                Err(format!("grows faster than the limit: {}", above.join(", ")))
            }
        }),
        BenchCommand::Growth(a) => growth::run(&a).map(|report| print(&report)),
        BenchCommand::Synth(a) => synth::run(&a).map(|v| print(&v)),
        BenchCommand::Cold(a) => Workload::Cold(a)
            .run(None, None, None)
            .and_then(|p| report(&p)),
        BenchCommand::Restart(a) => Workload::Restart(a)
            .run(None, None, None)
            .and_then(|p| report(&p)),
        BenchCommand::Trace(a) => appends::record(&a).map(|summary| print(&summary)),
        BenchCommand::Appends(a) => Workload::Appends(a)
            .run(None, None, None)
            .and_then(|p| report(&p)),
        BenchCommand::Start(a) => Workload::Start(a)
            .run(None, None, None)
            .and_then(|p| report(&p)),
        BenchCommand::Reindex(a) => Workload::Reindex(a)
            .run(None, None, None)
            .and_then(|p| report(&p)),
        BenchCommand::Reparse(a) => Workload::Reparse(a)
            .run(None, None, None)
            .and_then(|p| report(&p)),
        BenchCommand::Pair {
            before,
            after,
            pairs,
            out,
            workload,
        } => pair(&before, &after, pairs, &out, &workload),
        BenchCommand::Compare { a, b } => compare::load_set(&a)
            .and_then(|a| Ok((a, compare::load_set(&b)?)))
            .and_then(|(a, b)| compare::compare(&a, &b))
            .map(|comparison| print(&comparison)),
        BenchCommand::Answers { runs } => runs
            .iter()
            .map(|path| compare::load_set(path))
            .collect::<Result<Vec<_>, _>>()
            .and_then(|sets| answers::same(&sets.concat()))
            .map(|same| print(&same)),
        BenchCommand::Sql(command) => sql::run(&command).map(|report| print(&report)),
        BenchCommand::ProfileDiff { before, after, top } => {
            profile::diff::run(&before, &after, top).map(|report| print(&report))
        }
        BenchCommand::Planted => {
            profile::planted();
            Ok(())
        }
        BenchCommand::Profile {
            tool,
            blocked,
            workload,
        } => profile::run(
            tool,
            blocked,
            &workload,
            daemon::which,
            fs::read_to_string("/proc/sys/kernel/perf_event_paranoid")
                .ok()
                .as_deref(),
        ),
        BenchCommand::Readers {
            sides,
            out,
            index_root,
            sessions,
            every_session,
            messages,
        } => readers::run(
            &sides,
            &out,
            index_root.as_deref(),
            sessions,
            every_session,
            &messages,
        ),
        BenchCommand::Reads {
            manifest,
            builds,
            browser,
            out,
            repetitions,
        } => reads::run(&manifest, &builds, &browser, &out, repetitions),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("bench: {e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests;
