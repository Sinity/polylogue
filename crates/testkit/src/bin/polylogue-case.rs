//! Runs the case files of `examples/cases` as they are now, without Cargo.
//!
//! `cargo xtask scenarios --case NAME` builds this program when it is
//! older than the code it runs, and then runs it.

use clap::Parser;
use polylogue_testkit::cases::{case_dir, cases, runner_age, select};
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

#[derive(Parser)]
#[command(name = "polylogue-case", about = "Run case files from examples/cases")]
struct Options {
    /// The cases to run; every one without a name.
    names: Vec<String>,
    /// Name the cases and run none.
    #[arg(long)]
    list: bool,
    /// Another directory of case files.
    #[arg(long)]
    dir: Option<PathBuf>,
    /// Run although code has changed since this program was built. The
    /// answer is about the older code.
    #[arg(long)]
    as_built: bool,
    /// Show the engine's own log.
    #[arg(long)]
    log: bool,
    /// Only tell, by the exit status, whether this program is current.
    #[arg(long, hide = true)]
    check_current: bool,
    /// The child process a case kills.
    #[arg(long, hide = true)]
    store_child: bool,
}

/// The exit status when no case ran: the program is older than the code, or
/// the cases cannot be read.
const NOT_RUN: u8 = 2;

fn main() -> ExitCode {
    let options = Options::parse();
    if options.store_child {
        polylogue_testkit::schedule::store_child();
    }
    let changed = match runner_age() {
        Ok(changed) => changed,
        Err(error) => {
            eprintln!("cannot tell whether this program is current: {error}");
            return ExitCode::from(NOT_RUN);
        }
    };
    if options.check_current {
        return ExitCode::from(if changed.is_empty() { 0 } else { NOT_RUN });
    }
    if let Some(first) = changed.first() {
        eprintln!(
            "{} changed after this program was built{}",
            first.display(),
            match changed.len() - 1 {
                0 => String::new(),
                more => format!(", and {more} more"),
            }
        );
        if !options.as_built {
            eprintln!(
                "build it again: cargo xtask scenarios --case NAME (or --as-built for the older code)"
            );
            return ExitCode::from(NOT_RUN);
        }
    }
    let dir = options.dir.unwrap_or_else(case_dir);
    let selected = cases(&dir)
        .map_err(|errors| errors.join("\n"))
        .and_then(|cases| select(cases, &options.names));
    let selected = match selected {
        Ok(selected) => selected,
        Err(error) => {
            eprintln!("{error}");
            return ExitCode::from(NOT_RUN);
        }
    };
    if options.list {
        for case in &selected {
            println!("{}\t{}", case.name, case.about);
        }
        return ExitCode::SUCCESS;
    }
    // Archives of a few kilobytes: in memory unless the caller names a place.
    let memory = PathBuf::from("/dev/shm");
    if std::env::var_os("DEVKIT_SCRATCH").is_none() && memory.is_dir() {
        tempfile::env::override_temp_dir(&memory).expect("set before any temporary directory");
    }
    polylogue_testkit::schedule::store_children_run_as(&["--store-child"]);
    if !options.log {
        discard_standard_error();
    }
    // A failure is reported once, below.
    std::panic::set_hook(Box::new(|_| {}));
    let mut failed = 0;
    for case in &selected {
        let started = Instant::now();
        let outcome = case.run();
        let seconds = started.elapsed().as_secs_f64();
        match outcome {
            Ok(()) => println!("passed  {seconds:6.2} s  {}", case.name),
            Err(failure) => {
                failed += 1;
                println!("FAILED  {seconds:6.2} s  {}\n{failure}", case.name);
            }
        }
    }
    println!("{} cases, {failed} failed", selected.len());
    ExitCode::from(u8::from(failed > 0))
}

/// Sends this process's standard error, and its children's, to nowhere: the
/// engine logs every pass there, and the outcome goes to standard output.
fn discard_standard_error() {
    use std::os::fd::AsRawFd as _;
    let null = std::fs::File::options()
        .write(true)
        .open("/dev/null")
        .expect("the null device opens");
    // SAFETY: both descriptors are open, and dup2 touches no memory.
    #[allow(unsafe_code, reason = "std cannot replace an open descriptor")]
    let replaced = unsafe { libc::dup2(null.as_raw_fd(), libc::STDERR_FILENO) };
    assert_ne!(replaced, -1, "{}", std::io::Error::last_os_error());
}
