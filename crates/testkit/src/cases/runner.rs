//! Whether the case runner was built from the code as it is now, without
//! asking Cargo: Cargo leaves the files a program was built from in a
//! `.d` file beside it, and `cargo xtask scenarios` the time its build
//! began in a `.built` file. An edit made during that build is therefore
//! newer. Without the second file the program's own time is taken.

use std::path::{Path, PathBuf};
use std::time::SystemTime;

/// The files this program was built from that have changed since, with the
/// lock file; those gone count as changed.
pub fn runner_age() -> Result<Vec<PathBuf>, String> {
    let program = std::env::current_exe().map_err(|error| error.to_string())?;
    let lock = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../Cargo.lock");
    changed_since_build(&program, &[lock])
}

pub(super) fn changed_since_build(
    program: &Path,
    more: &[PathBuf],
) -> Result<Vec<PathBuf>, String> {
    let list = program.with_extension("d");
    let text =
        std::fs::read_to_string(&list).map_err(|error| format!("{}: {error}", list.display()))?;
    let inputs = built_from(&text);
    if inputs.is_empty() {
        return Err(format!("{} names no files", list.display()));
    }
    let modified = |path: &Path| std::fs::metadata(path).and_then(|m| m.modified());
    let built: SystemTime = modified(&program.with_extension("built"))
        .or_else(|_| modified(program))
        .map_err(|error| format!("{}: {error}", program.display()))?;
    Ok(inputs
        .into_iter()
        .chain(more.iter().cloned())
        .filter(|path| modified(path).map_or(true, |at| at > built))
        .collect())
}

/// The prerequisites of the one rule in a Cargo `.d` file, where a space in
/// a path is escaped with a backslash.
fn built_from(text: &str) -> Vec<PathBuf> {
    let Some((_, inputs)) = text.lines().next().and_then(|rule| rule.split_once(": ")) else {
        return Vec::new();
    };
    let mut paths = vec![String::new()];
    let mut characters = inputs.chars().peekable();
    while let Some(character) = characters.next() {
        match character {
            '\\' if characters.peek() == Some(&' ') => {
                characters.next();
                paths.last_mut().expect("one path").push(' ');
            }
            ' ' => paths.push(String::new()),
            other => paths.last_mut().expect("one path").push(other),
        }
    }
    paths.retain(|path| !path.is_empty());
    paths.into_iter().map(PathBuf::from).collect()
}
