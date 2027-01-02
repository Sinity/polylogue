mod bench;
mod cases;
mod development;
mod landing_sessions;
mod nix;
mod schema_history;

use clap::Parser;
use devkit::cli::tools;
const PROJECT: &str = "polylogue";

use devkit::select::{Changes, Comparison, Workspace};
use devkit::{Nextest, Run, TestStatus};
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
    /// Host merge checks defer Clippy and ordinary Rust cases to scheduled CI.
    Check {
        #[command(flatten)]
        base: Base,
    },
    /// Build every test binary and run Clippy without running any test:
    /// the warm target that new checkouts copy.
    Warm,
    /// The end-to-end tests: the real daemon, CLI and MCP server. With
    /// `--case`, case files instead.
    Scenarios {
        /// Run this case of `examples/cases`, or `all`. The program that runs
        /// them is built only when the code has changed.
        #[arg(long, value_name = "NAME")]
        case: Vec<String>,
    },
    /// The checkout's daemon, standalone, in a sandbox on a scratch root:
    /// nothing of the caller's environment reaches it, and its web reader
    /// binds an ephemeral port. Prints where it serves and the CLI script that
    /// reaches it; stopping the command stops the daemon.
    Run(development::Development),
    /// Tests only: every test, or what the `cargo nextest run` arguments
    /// select. `--changed`, or `--base REF`, keeps the tests that the changes
    /// since the merge base with origin/master, or with REF, can affect.
    /// `--no-run` alone builds every test binary.
    Test {
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },
    /// Check that stored layouts only move forward from `--base` to HEAD,
    /// or at every first-parent transition of a landing queue batch.
    SchemaHistory {
        #[arg(long, required_unless_present = "staging", conflicts_with = "staging")]
        base: Option<String>,
        #[arg(long)]
        staging: bool,
    },
    /// Show which sessions observed a landing's source commits, with each call's evidence.
    LandingSessions {
        /// Repository as recorded by the landing queue (owner/name).
        repo: String,
        /// Full object ID of the published squash.
        commit: String,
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

// Nextest filters cases after building and listing the affected targets.
// Keep the safety suites and recovery cases spread across other modules.
const MERGE_TESTS: &str = concat!(
    "test(/(^|::)(faults|verify|cases|storage_failures|segments|archive|blobs|authored_records|atomic_write|corpus)::/) | ",
    "test(/schema|migrat|upgrade|activat|integrity|corrupt|durab|backup|restor|recover/) | ",
    "test(/crash|restart|reopen|interrup|roll_?back|kill|uncommitted|checkpoint/) | ",
    "test(/damag|torn_|truncat|failed_sync|sync_failure|failed_write|failed_final_spool/)",
);

// The startup brief spends its fixed budget on the generated agent manual
// before it lists sessions. A new argument can displace a whole title.
// The settings catalog likewise has a consumer outside its defining crate.
fn merge_tests(files: &[String]) -> String {
    let mut filter = MERGE_TESTS.to_owned();
    let mut include = |name: &str| {
        filter.push_str(&format!(" | (binary_id(=polylogue) & test(={name}))"));
    };
    if files.iter().any(|file| {
        matches!(
            file.as_str(),
            "crates/model/src/settings.rs" | "crates/polylogue/src/tests.rs"
        )
    }) {
        include("tests::every_catalog_key_changes_an_output");
    }
    let mut sources = files
        .iter()
        .filter_map(|file| file.strip_prefix("crates/polylogue/src/"));
    if sources.any(|path| {
        matches!(
            path,
            "brief.rs"
                | "brief/directory.rs"
                | "brief/fit.rs"
                | "brief/tests.rs"
                | "commands.rs"
                | "explain.rs"
                | "explain/card.md"
                | "explain/guide.md"
                | "mcp.rs"
                | "cli/calling_process.rs"
                | "protocol.rs"
        ) || path.strip_prefix("protocol/").is_some_and(|module| {
            module.ends_with(".rs") && !module.contains('/') && module != "tests.rs"
        })
    }) {
        include("brief::tests::a_directory_of_many_sessions_lists_whole_titles");
    }
    if files.iter().any(|file| {
        file == "README.md"
            || file.starts_with("crates/render/")
            || file
                .strip_prefix("crates/polylogue/src/")
                .is_some_and(|path| {
                    matches!(
                        path.split(['/', '.']).next(),
                        Some("cli" | "protocol" | "mcp" | "print" | "web")
                    )
                })
    }) {
        filter.push_str(" | test(/every_client_answers_the_same_request_identically|first_five_minutes_on_morrow|footer_reproduces_view_in_cli_and_mcp|readme_examples_run_against_morrow/)");
    }
    filter
}

/// Set by a workflow whose hosts may not count instructions. Everywhere else
/// a missing counter fails the families that need it.
const MAY_NOT_COUNT: &str = "POLYLOGUE_MAY_NOT_COUNT_INSTRUCTIONS";
/// The families that only instructions can judge.
const BY_INSTRUCTIONS: &str = "test(/(^|::)growth::by_instructions::/)";

/// `args` without the tests of [`BY_INSTRUCTIONS`]. Several filters select
/// what any of them does, so each leaves them out.
fn without_instructions(mut args: Vec<String>) -> Vec<String> {
    let end = args
        .iter()
        .position(|arg| arg == "--")
        .unwrap_or(args.len());
    let mut filtered = false;
    let mut at = 0;
    while at < end {
        let (flag, value) = match args[at].split_once('=') {
            Some((flag, value)) => (flag.to_owned(), Some(value.to_owned())),
            None => (args[at].clone(), None),
        };
        if matches!(flag.as_str(), "-E" | "--filterset" | "--filter-expr") {
            filtered = true;
            let without = |filter: &str| format!("({filter}) & not {BY_INSTRUCTIONS}");
            if let Some(value) = value {
                args[at] = format!("{flag}={}", without(&value));
            } else if at + 1 < end {
                at += 1;
                args[at] = without(&args[at]);
            }
        }
        at += 1;
    }
    if !filtered {
        let every = ["-E".to_owned(), format!("not {BY_INSTRUCTIONS}")];
        args.splice(end..end, every);
    }
    args
}

fn nextest(args: Vec<String>) -> Nextest {
    let args = if std::env::var_os(MAY_NOT_COUNT).is_some()
        && !polylogue_growth::counts_instructions()
    {
        eprintln!(
            "Not measured: this host does not count instructions, so {BY_INSTRUCTIONS} is skipped."
        );
        without_instructions(args)
    } else {
        args
    };
    Nextest {
        args,
        tmpfs: true,
        ..Nextest::default()
    }
}

/// The nextest arguments of a test command: without a package it runs the
/// workspace, and without a target the targets marked `test = true`.
fn test_arguments(args: &[String]) -> Vec<String> {
    const TARGETS: &[&str] = &[
        "--lib",
        "--bins",
        "--bin",
        "--tests",
        "--test",
        "--examples",
        "--example",
        "--benches",
        "--bench",
        "--all-targets",
    ];
    let own = args.split(|arg| arg == "--").next().unwrap_or_default();
    let mut all = vec!["--locked".to_owned()];
    if !own
        .iter()
        .any(|arg| TARGETS.contains(&arg.split_once('=').map_or(arg.as_str(), |(flag, _)| flag)))
    {
        all.push("--tests".into());
    }
    all.extend_from_slice(args);
    all
}

fn test(run: &mut Run, args: &[String]) -> devkit::Result {
    let mut options = nextest(test_arguments(args));
    // One shard of a selection, or the changes, may leave none of its tests.
    options.allow_no_tests = args.iter().any(|arg| {
        ["--partition", "--changed", "--base"]
            .iter()
            .any(|flag| arg.starts_with(flag))
    });
    run.nextest("test", &options)
}

/// The changes a check selects tests from; neither flag runs every test.
#[derive(clap::Args, Debug, Default, Clone)]
struct Base {
    /// Select the tests the changes since the merge base with origin/master
    /// can affect.
    #[arg(long, conflicts_with = "base")]
    changed: bool,
    /// Select the tests the changes since the merge base with REF can affect.
    #[arg(long, value_name = "REF")]
    base: Option<String>,
}

impl Base {
    fn reference(&self) -> Option<&str> {
        self.base
            .as_deref()
            .or(self.changed.then_some("origin/master"))
    }
}

fn base_arguments(reference: Option<&str>) -> Vec<String> {
    reference.map_or_else(Vec::new, |base| vec!["--base".into(), base.into()])
}

// Quick Nix checks package the extension with the current revision. A
// revision change alone does not affect its checks. Keep unknown inputs,
// flake/toolchain changes and the numbered SQL files on the full path.
fn needs_nix_and_extension(files: &[String]) -> bool {
    files.is_empty()
        || files.iter().any(|file| {
            !((file.ends_with(".rs")
                && (file.starts_with("crates/") || file.starts_with("xtask/")))
                || (file.starts_with("docs/") && file.ends_with(".md")))
        })
}

// Nextest builds before filtering. The two example readers run in full and
// local checks only. Any other reader, including an embed, keeps the build.
fn deferred_examples(diff: &Comparison) -> bool {
    use devkit::select::Rule;
    let files = diff.changes.files();
    if files.is_empty()
        || !files
            .iter()
            .all(|f| f.starts_with("docs/") && f.ends_with(".md"))
    {
        return false;
    }
    let plan = &diff.plan;
    let example = |rule: &Rule| {
        let Rule::ReadByTests(package, names) = rule else {
            return false;
        };
        package == "polylogue"
            && names.iter().all(|name| {
                matches!(
                    name.as_str(),
                    "every_docs_example_parses"
                        | "published_mcp_calls_parse_with_the_serving_declarations"
                )
            })
    };
    plan.changed == plan.files.len() && plan.files.iter().all(|f| f.rules.iter().all(example))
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
    let data = polylogue_sources::origin::extension_providers_module();
    tools::generated(
        Path::new("extension/src/providers.js"),
        data.as_bytes(),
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

fn main() -> ExitCode {
    let cli = Cli::parse();
    match cli {
        Cli::Lint => run("lint", &[], |run| {
            fmt_check(run)?;
            workspace_hack(run)?;
            clippy(run)
        }),
        Cli::Check { base } => run("check", &base_arguments(base.reference()), |run| {
            // Only the host supplies this base. Devkit intersects it with our
            // filter and clears it for children and isolated retries.
            let merge = devkit::merge_base()
                .map(|base| {
                    Changes::capture(&run.root, &base, &run.tree)
                        .map(|changes| merge_tests(changes.files()))
                })
                .transpose()?;
            let mut args = base_arguments(base.reference());
            if let Some(filter) = &merge {
                run.ignored_errors()?;
                args.extend(["-E".into(), filter.clone()]);
            }
            let mut options = nextest(test_arguments(&args));
            options.allow_no_tests = base.reference().is_some();
            let selected = run.select_tests("test", options)?;
            let comparison = selected.comparison();
            if let Some(diff) = comparison {
                let head = run.tree.head.as_deref().ok_or("missing source commit")?;
                let tree = run.tree.git_tree.as_deref().ok_or("missing source tree")?;
                eprintln!(
                    "Affected comparison: source {head} tree {tree}, base {}, merge base {}",
                    diff.plan.base, diff.plan.merge_base
                );
                if let Some(dirty) = &run.tree.dirty {
                    eprintln!(
                        "Affected comparison includes local changes ({dirty}); results are provisional"
                    );
                }
            }
            run.validate(fmt_check)?;
            run.validate(|run| run.step("generated files", |_| Ok(generate(true)?)))?;
            run.validate(workspace_hack)?;
            let merge_changes = comparison.filter(|_| merge.is_some());
            let check_packages =
                merge_changes.is_none_or(|diff| needs_nix_and_extension(diff.changes.files()));
            run.validate(|run| {
                run.step("schema history", |run| {
                    Ok(schema_history::check_head(
                        &run.root,
                        merge_changes.map(|diff| diff.changes.base()),
                    )?)
                })
            })?;
            if check_packages {
                run.validate(nix::check)?;
                run.validate(|run| {
                    for args in [&["ci"][..], &["run", "check"]] {
                        run.command(
                            "extension",
                            std::process::Command::new("npm")
                                .args(["--prefix", "extension", "--cache", "extension/.npm-cache"])
                                .args(args),
                        )?;
                    }
                    Ok(())
                })?;
            } else {
                eprintln!(
                    "Merge changes confined to Rust and documentation. Skipping Nix and extension checks."
                );
            }
            if merge_changes.is_some_and(deferred_examples) {
                eprintln!(
                    "Only the CLI and MCP example tests read these documents. Scheduled CI runs both."
                );
                return Ok(());
            }
            // A diff confined to Nix sources has no Rust to build or test.
            let files = comparison
                .filter(|_| base.reference().is_some())
                .map(|diff| diff.changes.files());
            if !files.is_some_and(|files| {
                !files.is_empty() && files.iter().all(|file| nix::is_nix_source(file))
            }) {
                if let Some(filter) = &merge {
                    eprintln!(
                        "Pre-release merge check: building affected tests, running {filter}. Clippy and ordinary Rust tests deferred to scheduled master CI."
                    );
                } else {
                    clippy(run)?;
                }
                run.run_selected(&selected, |_| Ok(Vec::new()))?;
                run.step("input readers", |run| {
                    let full;
                    let workspace = match comparison {
                        Some(diff) => &diff.workspace,
                        None => {
                            full = Workspace::read(&run.root)?;
                            &full
                        }
                    };
                    Ok(workspace.check_input_readers(&run.tests)?)
                })?;
            }
            Ok(())
        }),
        Cli::Warm => run("warm", &[], |run| {
            // A lint failure on master must not leave the test builds cold.
            let tests = build_tests(run);
            clippy(run).and(tests)
        }),
        Cli::Scenarios { case } if case.is_empty() => run("scenarios", &[], |run| {
            test(run, &["-p", "polylogue", "--test", "e2e"].map(String::from))
        }),
        Cli::Scenarios { case } => run("scenarios", &case, |run| cases::run(run, &case)),
        Cli::Test { args } if args == ["--no-run"] => run("test", &args, build_tests),
        Cli::Test { args } => run("test", &args, |run| test(run, &args)),
        Cli::SchemaHistory { base, staging } => {
            if staging {
                exit_code(schema_history::check_staging(Path::new(".")))
            } else {
                exit_code(schema_history::check(&base.expect("required by clap")))
            }
        }
        Cli::Run(options) => exit_code(development::execute(options)),
        Cli::LandingSessions { repo, commit } => exit_code(landing_sessions::run(&repo, &commit)),
        Cli::Bench(command) => bench::execute(*command),
        Cli::CommonLink(command) => devkit::cli::common_link(command),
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
