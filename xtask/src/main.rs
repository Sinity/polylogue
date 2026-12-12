mod bench;
mod common_link;
mod development;
mod nix;
mod prune;
mod schema_history;
mod selection;

use clap::Parser;
use devkit::select::{Changes, Workspace};
use devkit::{Nextest, Run, TestStatus};
use selection::{AffectedTests, Base, Selection};
use std::path::Path;
use std::process::ExitCode;

/// Every workspace package's test features: the whole workspace's test build
/// enables all of them, and a build of selected packages the ones Cargo
/// reaches from them (`selection`), which compiles the same units.
const FEATURES: &str = "polylogue-model/fixture,polylogue-query/fixture,polylogue-engine/faults,polylogue-engine/fixture,polylogue-store/faults,polylogue-store/fixture";

/// Clippy over every target with every test feature.
const CLIPPY: &[&str] = &[
    "clippy",
    "--locked",
    "--workspace",
    "--all-targets",
    "--features",
    FEATURES,
    "--",
    "-D",
    "warnings",
];
/// Every test binary of the workspace feature graph.
const BUILD_TESTS: &[&str] = &[
    "test",
    "--no-run",
    "--locked",
    "--workspace",
    "--features",
    FEATURES,
    "--tests",
];
/// The xtask binary `cargo xtask` runs.
const BUILD_XTASK: &[&str] = &["build", "--locked", "-p", "xtask"];

#[derive(Parser)]
#[command(name = "xtask", about = "Polylogue development checks")]
enum Cli {
    /// Formatting and Clippy of every target. Verify workspace-hack when the
    /// shared crates are unlinked.
    Fast,
    /// Every part of the hosted check in sequence: formatting, the
    /// workspace-hack verification when unlinked, the Nix checks, Clippy and
    /// the tests. With `--changed` or `--base` it runs the
    /// tests those changes can affect and the Nix checks when their inputs
    /// changed. Clippy reuses
    /// every unchanged crate's result, so `check --changed` costs what the
    /// change touches.
    Check {
        #[command(flatten)]
        base: Base,
    },
    /// Build every test binary and run Clippy without running any test:
    /// the warm target that new checkouts copy.
    Warm,
    /// The end-to-end tests: the real daemon, CLI and MCP server.
    Scenarios,
    /// The checkout's daemon, standalone, in a sandbox on a scratch root:
    /// nothing of the caller's environment reaches it, and its web reader
    /// has a free port. Prints where it serves and the CLI script that
    /// reaches it; stopping the command stops the daemon.
    Run(development::Development),
    /// Tests only: everything, the tests changes can affect, or a selection.
    Test {
        /// Build every test binary without running any (a cloud
        /// environment's warm build); selection does not apply.
        #[arg(long, conflicts_with_all = ["rest", "partition", "packages", "filtersets"])]
        no_run: bool,
        #[command(flatten)]
        base: Base,
        #[command(flatten)]
        selection: Box<Selection>,
    },
    /// Build the full suite once for hosted test shards.
    TestArchive { file: std::path::PathBuf },
    /// The flake's formatting, settings and module checks. With a base, they
    /// run only when the changes touch `nix/`, `flake.nix` or `flake.lock`.
    Nix {
        #[command(flatten)]
        base: Base,
    },
    /// Remove from the target directory every artifact that Clippy, the test
    /// build and xtask's own build do not use:
    /// master's saved build, before it is saved.
    PruneBuild,
    /// Whether HEAD's recorded schema goes back from `--base`: the newest
    /// recorded snapshot, or an archive file's format number or an index
    /// group's rule version, lower than the base's. Retiring an old snapshot
    /// does not.
    SchemaHistory {
        #[arg(long)]
        base: String,
    },
    /// Representative measurements of the shipped binary: population
    /// inventory, nested samples, workloads, paired comparison, profiles.
    Bench(Box<bench::Bench>),
    /// Build against a local checkout of polylogue-sinex-common instead of
    /// the commit Cargo.lock pins.
    LinkCommon {
        /// The checkout; by default `$POLYLOGUE_SINEX_COMMON`, else
        /// `../polylogue-sinex-common`.
        checkout: Option<std::path::PathBuf>,
    },
    /// Return to the commit of polylogue-sinex-common that Cargo.lock pinned.
    UnlinkCommon,
    /// Write the browser extension's provider table
    /// (`extension/src/background/providers.js`) from the origin registry.
    ExtensionProviders,
    #[command(flatten)]
    Shared(devkit::cli::Command),
}

fn fmt_check(run: &mut Run) -> devkit::Result {
    let mut fmt = devkit::cargo_command();
    fmt.args(["fmt", "--all"]);
    fmt.args(["--", "--check"]);
    run.command("fmt", &mut fmt)
}

/// The workspace-hack crate matches the dependency graph
/// (`cargo hakari generate` rewrites it).
fn workspace_hack(run: &mut Run) -> devkit::Result {
    if let Some(reason) = workspace_hack_skip_reason(&run.root) {
        eprintln!("{reason}");
        return Ok(());
    }
    let mut verify = devkit::cargo_command();
    verify.args(["hakari", "verify"]);
    run.command("workspace-hack", &mut verify)
}

fn workspace_hack_skip_reason(root: &Path) -> Option<&'static str> {
    root.join(common_link::PATCH_FILE)
        .exists()
        .then_some("Skipped workspace-hack verification because the shared crates are linked.")
}

fn clippy(run: &mut Run) -> devkit::Result {
    run.cargo("clippy", CLIPPY)
}

fn build_tests(run: &mut Run) -> devkit::Result {
    run.cargo("test build", BUILD_TESTS)
}

fn nextest(args: Vec<String>) -> Nextest {
    Nextest {
        args,
        tmpfs: true,
        ..Nextest::default()
    }
}

/// How nextest runs a selection, or `None` when it selects no package. A
/// partition may hold none of the selected tests.
fn test_options(
    root: &Path,
    changes: Option<&Changes>,
    selection: &Selection,
) -> Result<Option<Nextest>, String> {
    let workspace = Workspace::read(root)?;
    let affected = changes
        .map(|changes| AffectedTests::capture(&workspace, changes))
        .transpose()?;
    let workspace = selection::Workspace::from_workspace(&workspace);
    let arguments = selection.nextest_arguments(&workspace, affected.as_ref())?;
    let Some(arguments) = arguments else {
        return Ok(None);
    };
    let mut options = nextest(arguments);
    options.allow_no_tests = selection.is_partitioned();
    options.junit = selection.junit();
    Ok(Some(options))
}

/// The selected tests under nextest; their packages' test targets and what
/// those depend on are all that builds.
fn test(run: &mut Run, changes: Option<&Changes>, selection: &Selection) -> devkit::Result {
    let options = run.step("test plan", |run| {
        Ok(test_options(&run.root, changes, selection)?)
    })?;
    match options {
        Some(options) => {
            if changes.is_some() {
                eprintln!("Affected test arguments: {:?}", options.args);
            }
            run.nextest("test", &options)
        }
        None => {
            eprintln!("No packages match the test selection");
            Ok(())
        }
    }
}

fn affected_changes(run: &mut Run, base: &Base) -> devkit::Result<Option<Changes>> {
    base.reference()
        .map(|reference| {
            run.step("affected comparison", |run| {
                let changes = Changes::capture(&run.root, reference, &run.tree)?;
                let head = run.tree.head.as_deref().ok_or("missing source commit")?;
                let tree = run.tree.git_tree.as_deref().ok_or("missing source tree")?;
                eprintln!("Affected comparison: source {head} tree {tree}, base {reference} = {}, merge base {}", changes.base(), changes.merge_base());
                if let Some(dirty) = &run.tree.dirty {
                    eprintln!("Affected comparison includes local changes ({dirty}); results are provisional");
                }
                Ok(changes)
            })
        })
        .transpose()
}

/// The Nix checks, unless a base is given and the changes since it leave
/// their inputs alone.
fn nix_checks(run: &mut Run, changes: Option<&Changes>) -> devkit::Result {
    if changes.is_none_or(|changes| changes.files().iter().any(|file| nix::is_nix_input(file))) {
        nix::check(run)?;
    }
    Ok(())
}

/// Appends failed and slow tests to the GitHub Actions job summary, so a
/// hosted run's failures and slow tests can be read without its log.
fn write_job_summary(run: &Run) {
    let Some(path) = std::env::var_os("GITHUB_STEP_SUMMARY") else {
        return;
    };
    if run.tests.is_empty() {
        return;
    }
    let mut text = format!(
        "### {} {} {}\n\n",
        run.project,
        run.command,
        run.args.join(" ")
    );
    let failed: Vec<_> = run
        .tests
        .iter()
        .filter(|test| test.status == TestStatus::Failed)
        .collect();
    let ran = run
        .tests
        .iter()
        .filter(|test| matches!(test.status, TestStatus::Passed | TestStatus::Failed))
        .count();
    text += &format!("{ran} tests ran, {} failed.\n\n", failed.len());
    for test in &failed {
        text += &format!("- failed: `{}` `{}`\n", test.binary, test.name);
    }
    let mut slow: Vec<_> = run
        .tests
        .iter()
        .filter(|test| test.duration >= SLOW_TEST)
        .collect();
    slow.sort_by_key(|test| std::cmp::Reverse(test.duration));
    if !slow.is_empty() {
        text += &format!(
            "\nTests that took {} s or longer:\n\n| seconds | binary | test |\n|---:|---|---|\n",
            SLOW_TEST.as_secs()
        );
        for test in slow {
            text += &format!(
                "| {:.1} | `{}` | `{}` |\n",
                test.duration.as_secs_f64(),
                test.binary,
                test.name
            );
        }
    }
    let written = std::fs::OpenOptions::new()
        .append(true)
        .create(true)
        .open(&path)
        .and_then(|mut file| std::io::Write::write_all(&mut file, text.as_bytes()));
    if let Err(error) = written {
        eprintln!(
            "job summary {}: {error}",
            std::path::Path::new(&path).display()
        );
    }
}

/// The duration from which a test is listed as slow in the job summary.
const SLOW_TEST: std::time::Duration = std::time::Duration::from_secs(10);

fn run(command: &str, args: &[String], steps: impl FnOnce(&mut Run) -> devkit::Result) -> ExitCode {
    let compiler_cache = CompilerCache::start();
    let mut run = Run::start("polylogue", command, args);
    let _ = steps(&mut run);
    write_job_summary(&run);
    if let Some(cache) = compiler_cache {
        cache.report();
    }
    run.finish()
}

/// The counters of the host's shared sccache server, when the development
/// shell routes compilations through it. A run never starts or stops that
/// server. The counters are the server's, so a run that overlaps other
/// builds reports theirs too. A server that does not answer, or answers
/// with fewer counts than at the start (it was restarted), is reported as
/// a run the cache did not serve.
struct CompilerCache {
    before: Option<CacheCounts>,
}

#[derive(Clone, Copy, Default)]
struct CacheCounts {
    hits: u64,
    misses: u64,
    not_cacheable: u64,
}

impl CacheCounts {
    /// The server's counters, or `None` when it does not answer.
    fn read() -> Option<Self> {
        let client = std::env::var_os("SCCACHE_CLIENT")
            .filter(|client| !client.is_empty())
            .unwrap_or_else(|| "sccache".into());
        let output = std::process::Command::new(client)
            .args(["--show-stats", "--stats-format", "json"])
            .stdin(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .output()
            .ok()
            .filter(|output| output.status.success())?;
        let stats: serde_json::Value = serde_json::from_slice(&output.stdout).ok()?;
        let stats = &stats["stats"];
        let total = |counts: &serde_json::Value| {
            counts["counts"].as_object().map_or(0, |counts| {
                counts.values().filter_map(|n| n.as_u64()).sum::<u64>()
            })
        };
        Some(Self {
            hits: total(&stats["cache_hits"]),
            misses: total(&stats["cache_misses"]),
            not_cacheable: stats["requests_not_cacheable"].as_u64().unwrap_or(0)
                + stats["non_cacheable_compilations"].as_u64().unwrap_or(0),
        })
    }
}

impl CompilerCache {
    fn start() -> Option<Self> {
        let wrapper = std::env::var_os("RUSTC_WRAPPER")?;
        if !wrapper.to_string_lossy().contains("sccache") {
            return None;
        }
        Some(Self {
            before: CacheCounts::read(),
        })
    }

    fn report(self) {
        let socket = std::env::var("SCCACHE_SERVER_UDS").unwrap_or_default();
        let (Some(before), Some(after)) = (self.before, CacheCounts::read()) else {
            eprintln!(
                "compiler cache: the server at {socket} did not answer; this run compiled without it"
            );
            return;
        };
        if after.hits < before.hits
            || after.misses < before.misses
            || after.not_cacheable < before.not_cacheable
        {
            eprintln!(
                "compiler cache: the server at {socket} restarted during this run; its counts are lost"
            );
            return;
        }
        eprintln!(
            "compiler cache (the host's shared server): {} hits, {} misses, {} not cacheable",
            after.hits - before.hits,
            after.misses - before.misses,
            after.not_cacheable - before.not_cacheable
        );
    }
}

/// The extension module is the registry example's output, written whole.
fn extension_providers() -> Result<(), String> {
    let output = devkit::cargo_command()
        .args([
            "run",
            "--locked",
            "--quiet",
            "-p",
            "polylogue-sources",
            "--example",
            "extension_providers",
        ])
        .output()
        .map_err(|error| format!("cargo run: {error}"))?;
    if !output.status.success() {
        return Err(format!(
            "the registry example failed ({}):\n{}",
            output.status,
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../extension/src/background/providers.js");
    std::fs::write(&path, &output.stdout).map_err(|error| format!("{}: {error}", path.display()))
}

fn exit_code(result: Result<(), String>) -> ExitCode {
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}

fn parse(args: Vec<String>) -> Result<Cli, clap::Error> {
    if args.get(1).is_none_or(|command| command != "test") {
        return Cli::try_parse_from(args);
    }
    // What follows `--` passes to nextest as written.
    let (mut cli, after) =
        devkit::cli::parse_with_pass_through::<Cli>(args, &["-p", "-E", "-F", "-j"])?;
    if let (Cli::Test { selection, .. }, Some(after)) = (&mut cli, after) {
        selection.pass_through(after);
    }
    Ok(cli)
}

fn main() -> ExitCode {
    let cli = parse(std::env::args().collect()).unwrap_or_else(|error| error.exit());
    match cli {
        Cli::Fast => run("fast", &[], |run| {
            fmt_check(run)?;
            workspace_hack(run)?;
            clippy(run)
        }),
        Cli::Check { base } => run("check", &base.arguments(), |run| {
            let changes = affected_changes(run, &base)?;
            fmt_check(run)?;
            workspace_hack(run)?;
            nix_checks(run, changes.as_ref())?;
            // A diff confined to the Nix inputs has no Rust to build or test.
            let files = changes.as_ref().map(Changes::files);
            if !files.is_some_and(|files| {
                !files.is_empty() && files.iter().all(|file| nix::is_nix_input(file))
            }) {
                clippy(run)?;
                test(run, changes.as_ref(), &Selection::default())?;
            }
            Ok(())
        }),
        Cli::Warm => run("warm", &[], |run| {
            // A lint failure on master must not leave the test builds cold.
            let tests = build_tests(run);
            clippy(run).and(tests)
        }),
        Cli::Scenarios => run("scenarios", &[], |run| {
            test(
                run,
                None,
                &Selection::of(&["polylogue"], "kind(test)", &[]).with_test_target("e2e"),
            )
        }),
        Cli::Test { no_run: true, .. } => run("test", &["--no-run".into()], build_tests),
        Cli::TestArchive { file } => run("test archive", &[], |run| {
            let mut cargo = devkit::cargo_command();
            cargo
                .args([
                    "nextest",
                    "archive",
                    "--locked",
                    "--workspace",
                    "--features",
                    FEATURES,
                    "--tests",
                    "--archive-file",
                ])
                .arg(&file);
            run.command("archive test binaries", &mut cargo)
        }),
        Cli::Test {
            base, selection, ..
        } => {
            let args: Vec<String> = std::env::args().skip(2).collect();
            run("test", &args, |run| {
                let changes = affected_changes(run, &base)?;
                test(run, changes.as_ref(), &selection)
            })
        }
        Cli::Nix { base } => run("nix", &base.arguments(), |run| {
            let changes = affected_changes(run, &base)?;
            nix_checks(run, changes.as_ref())
        }),
        Cli::SchemaHistory { base } => match schema_history::check(&base) {
            Ok(()) => ExitCode::SUCCESS,
            Err(error) => {
                eprintln!("{error}");
                ExitCode::FAILURE
            }
        },
        Cli::PruneBuild => run("prune-build", &[], |run| {
            let target = run.target_dir()?;
            run.step("prune", |run| {
                Ok(prune::prune(
                    &run.root,
                    &target,
                    &[CLIPPY, BUILD_TESTS, BUILD_XTASK],
                )?)
            })
        }),
        Cli::Run(options) => exit_code(development::execute(options)),
        Cli::Bench(command) => bench::execute(*command),
        Cli::LinkCommon { checkout } => exit_code(common_link::link(checkout)),
        Cli::UnlinkCommon => exit_code(common_link::unlink()),
        Cli::ExtensionProviders => exit_code(extension_providers()),
        Cli::Shared(command) => devkit::cli::execute("polylogue", command),
    }
}

#[cfg(test)]
mod tests;
