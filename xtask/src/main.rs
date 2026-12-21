mod bench;
mod development;
mod nix;
mod schema_history;
mod selection;

use clap::Parser;
use devkit::cli::tools;
const PROJECT: &str = "polylogue";

use devkit::select::{Changes, Workspace};
use devkit::{Nextest, Run, TestStatus};
use selection::{AffectedTests, Base, Selection};
use std::path::Path;
use std::process::ExitCode;

/// Every test binary in the workspace.
const BUILD_TESTS: &[&str] = &["test", "--no-run", "--locked", "--workspace", "--tests"];
#[derive(Parser)]
#[command(name = "xtask", about = "Polylogue development checks")]
enum Cli {
    #[command(flatten)]
    Tools(tools::Tools),
    /// Type-check selected targets.
    Compile {
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },
    /// Build selected targets.
    Build {
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },
    /// Measure test coverage.
    Coverage(devkit::coverage::Coverage),
    /// Formatting and Clippy of every target. Verify workspace-hack when the
    /// shared crates are unlinked.
    Lint,
    /// Run the full gate including schema history and extension checks.
    /// With `--changed` or `--base`, select affected Rust tests.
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
    /// Check that schema numbers move forward from `--base` to HEAD,
    /// or at every first-parent transition of a landing queue batch.
    SchemaHistory {
        #[arg(long, required_unless_present = "staging", conflicts_with = "staging")]
        base: Option<String>,
        #[arg(long)]
        staging: bool,
    },
    /// Representative measurements of the shipped binary: population
    /// inventory, nested samples, workloads, paired comparison, profiles.
    Bench(Box<bench::Bench>),
    #[command(flatten)]
    CommonLink(devkit::cli::CommonLink),
    #[command(flatten)]
    Shared(devkit::cli::Command),
}

fn fmt_check(run: &mut Run) -> devkit::Result {
    let mut fmt = devkit::cargo_command();
    fmt.args(["fmt", "--all"]);
    fmt.args(["--", "--check"]);
    run.command("fmt", &mut fmt)?;
    run.step("plain-words", |_| {
        devkit::vocabulary::check(std::path::Path::new("."), "dev/plain-words.txt")
    })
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
    root.join(devkit::cli::COMMON_PATCH_FILE)
        .exists()
        .then_some("Skipped the workspace-hack because the shared crates are linked.")
}

fn clippy(run: &mut Run) -> devkit::Result {
    run.clippy(&[], &[])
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
    let mut run = Run::start("polylogue", command, args);
    let result = steps(&mut run);
    run.fail_with(&result);
    write_job_summary(&run);
    run.finish()
}

fn generate(check: bool) -> Result<(), String> {
    tools::operations("polylogue")?;
    let data = tools::output(devkit::cargo_command().args([
        "run",
        "--locked",
        "--quiet",
        "-p",
        "polylogue-sources",
        "--example",
        "extension_providers",
    ]))?;
    tools::generated(
        Path::new("extension/src/background/providers.js"),
        &data,
        check,
    )?;
    // The configuration names devkit by its Git source, which a linked
    // checkout replaces with a path.
    if let Some(reason) = workspace_hack_skip_reason(Path::new(".")) {
        eprintln!("{reason}");
        return Ok(());
    }
    let mut hakari = devkit::cargo_command();
    hakari.args(["hakari", "generate"]);
    if check {
        hakari.arg("--diff");
    }
    tools::output(&mut hakari)?;
    Ok(())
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
    let (mut cli, after) = devkit::cli::parse_with_pass_through::<Cli>(args, &["-p", "-E", "-j"])?;
    if let (Cli::Test { selection, .. }, Some(after)) = (&mut cli, after) {
        selection.pass_through(after);
    }
    Ok(cli)
}

fn main() -> ExitCode {
    let cli = parse(std::env::args().collect()).unwrap_or_else(|error| error.exit());
    match cli {
        Cli::Lint => run("lint", &[], |run| {
            fmt_check(run)?;
            workspace_hack(run)?;
            clippy(run)
        }),
        Cli::Check { base } => run("check", &base.arguments(), |run| {
            let changes = affected_changes(run, &base)?;
            fmt_check(run)?;
            run.step("generated files", |_| Ok(generate(true)?))?;
            workspace_hack(run)?;
            nix::check(run)?;
            run.step("schema history", |run| {
                Ok(schema_history::check_head(&run.root)?)
            })?;
            for args in [&["ci"][..], &["run", "check"]] {
                run.command(
                    "extension",
                    std::process::Command::new("npm")
                        .args(["--prefix", "extension", "--cache", "extension/.npm-cache"])
                        .args(args),
                )?;
            }
            // A diff confined to Nix sources has no Rust to build or test.
            let files = changes.as_ref().map(Changes::files);
            if !files.is_some_and(|files| {
                !files.is_empty() && files.iter().all(|file| nix::is_nix_source(file))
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
        Cli::Test {
            base, selection, ..
        } => {
            let args: Vec<String> = std::env::args().skip(2).collect();
            run("test", &args, |run| {
                let changes = affected_changes(run, &base)?;
                test(run, changes.as_ref(), &selection)
            })
        }
        Cli::SchemaHistory { base, staging } => {
            if staging {
                exit_code(schema_history::check_staging(Path::new(".")))
            } else {
                exit_code(schema_history::check(&base.expect("required by clap")))
            }
        }
        Cli::Run(options) => exit_code(development::execute(options)),
        Cli::Bench(command) => bench::execute(*command),
        Cli::CommonLink(command) => devkit::cli::common_link(command, &[]),
        Cli::Tools(command) => tools::tools(
            PROJECT,
            command,
            &[PROJECT],
            &["modules", "services"],
            generate,
        ),
        Cli::Compile { args } => tools::cargo(PROJECT, "compile", &args),
        Cli::Build { args } => tools::cargo(PROJECT, "build", &args),
        Cli::Coverage(options) => tools::recorded(PROJECT, "coverage", |run| {
            devkit::coverage::execute(run, &options, &[])
        }),
        Cli::Shared(command) => devkit::cli::execute("polylogue", command),
    }
}

#[cfg(test)]
mod tests;
