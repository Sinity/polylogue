//! Cases kept as data files: the files a tool wrote, the ways they reach
//! the archive, and the facts a reader is shown, written by hand. A case is
//! read when it runs, so a changed one needs no build. [`crate::check`]
//! delivers it, as it does a case written in Rust.
//!
//! `examples/cases/README.md` describes the format.

mod facts;
mod format;
mod runner;
#[cfg(test)]
mod tests;

pub use facts::{CountFacts, Facts, SessionFacts, UsageFacts};
pub use runner::runner_age;

use crate::authored::Authored;
use crate::file_case::REBUILT;
use crate::file_case::check_with;
use crate::schedule::{Schedule, begin_step, progress, set_quiet};
use crate::{File, FileCase, Schedules};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

/// A case read from its file.
#[derive(Debug)]
pub struct Case {
    /// The file's name without `.toml`.
    pub name: String,
    pub path: PathBuf,
    pub about: String,
    /// In the order they are first written.
    pub files: Vec<File>,
    /// What it writes into the archive itself, in the order of its time.
    pub authored: Vec<Authored>,
    /// The case's own ways, by name.
    pub ways: Vec<(String, Schedule)>,
    /// Whether the files are also delivered in pieces.
    pub pieces: bool,
    pub facts: Facts,
    /// The files under the case directory that this case reads.
    assets: Vec<PathBuf>,
}

/// Why a case failed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CaseFailure {
    /// The way of delivery that showed it.
    pub way: String,
    pub step: String,
    /// The first difference, with the line that states the fact.
    pub what: String,
}

impl std::fmt::Display for CaseFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{}\n  delivered: {}\n  step: {}",
            self.what, self.way, self.step
        )
    }
}

/// The repository's cases.
pub fn case_dir() -> PathBuf {
    let crates = Path::new(env!("CARGO_MANIFEST_DIR")).parent();
    let root = crates.and_then(Path::parent).expect("a crate's directory");
    root.join("examples/cases")
}

/// Every case under `dir`, by name. A file that is no case, a file no case
/// reads and a directory without cases are errors, each named.
pub fn cases(dir: &Path) -> Result<Vec<Case>, Vec<String>> {
    let mut found = Vec::new();
    let mut cases = Vec::new();
    let mut errors = Vec::new();
    if let Err(error) = files_under(dir, &mut found) {
        return Err(vec![format!("{}: {error}", dir.display())]);
    }
    found.sort();
    let in_dir = |path: &Path| path.parent() == Some(dir);
    for path in &found {
        if in_dir(path) && path.extension().is_some_and(|e| e == "toml") {
            match Case::read(path) {
                Ok(case) => cases.push(case),
                Err(error) => errors.push(error),
            }
        }
    }
    let read: BTreeSet<&Path> = cases
        .iter()
        .flat_map(|case| case.assets.iter().map(PathBuf::as_path))
        .collect();
    // An unreadable case may be the one that reads a file.
    if errors.is_empty() {
        for path in &found {
            let is_case = in_dir(path) && path.extension().is_some_and(|e| e == "toml");
            let is_readme = in_dir(path) && path.file_name().is_some_and(|n| n == "README.md");
            if !is_case && !is_readme && !read.contains(path.as_path()) {
                errors.push(format!("{}: no case reads this file", path.display()));
            }
        }
        if cases.is_empty() {
            errors.push(format!("{}: no cases", dir.display()));
        }
    }
    if errors.is_empty() {
        Ok(cases)
    } else {
        Err(errors)
    }
}

/// The cases called `names`, in that order; all of them for no names.
pub fn select(cases: Vec<Case>, names: &[String]) -> Result<Vec<Case>, String> {
    if names.is_empty() {
        return Ok(cases);
    }
    let known: Vec<String> = cases.iter().map(|case| case.name.clone()).collect();
    let mut cases: Vec<Option<Case>> = cases.into_iter().map(Some).collect();
    names
        .iter()
        .map(|name| {
            let at = known.iter().position(|k| k == name).ok_or_else(|| {
                format!("no case is called {name}; there are {}", known.join(", "))
            })?;
            cases[at]
                .take()
                .ok_or_else(|| format!("{name} is named twice"))
        })
        .collect()
}

fn files_under(dir: &Path, found: &mut Vec<PathBuf>) -> std::io::Result<()> {
    for entry in std::fs::read_dir(dir)? {
        let path = entry?.path();
        if path.is_dir() {
            files_under(&path, found)?;
        } else {
            found.push(path);
        }
    }
    Ok(())
}

impl Case {
    pub fn read(path: &Path) -> Result<Case, String> {
        format::read(path)
    }

    /// Checks the case in every way, and returns the first difference.
    /// Nothing is written to standard error.
    pub fn run(&self) -> Result<(), CaseFailure> {
        let schedules: Vec<Schedule> = self.ways.iter().map(|(_, way)| way.clone()).collect();
        let case = FileCase {
            files: &self.files,
            schedules: if self.pieces {
                Schedules::Also(&schedules)
            } else {
                Schedules::Saved(&schedules)
            },
            shows: &|home| {
                if let Some(difference) = self.facts.first_difference(home) {
                    panic!("{}:{difference}", self.path.display());
                }
            },
        };
        set_quiet(true);
        begin_step("lay out the home".into());
        let checked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            check_with(case, &self.authored);
        }));
        set_quiet(false);
        checked.map_err(|panic| {
            polylogue_store::fault::clear();
            let at = progress();
            CaseFailure {
                way: self.way_name(&at.how),
                step: at.step,
                what: panic
                    .downcast_ref::<String>()
                    .cloned()
                    .or_else(|| panic.downcast_ref::<&str>().map(ToString::to_string))
                    .unwrap_or_else(|| "a panic without a message".into()),
            }
        })
    }

    fn way_name(&self, how: &str) -> String {
        let is = |schedule: &Schedule| format!("{schedule:?}") == how;
        if how == REBUILT {
            how.to_owned()
        } else if is(&Schedule::whole(&self.files)) {
            "each file whole".into()
        } else if let Some((name, _)) = self.ways.iter().find(|(_, way)| is(way)) {
            name.clone()
        } else {
            "in pieces, the last file first, with a restart".into()
        }
    }
}
