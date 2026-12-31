//! The command lines written for a reader to run. A tour or corpus must never
//! send a reader to the personal archive when they copy a command.

use command_surface::{Failure, OperationDeclarations, RunnableRequest, Via};
use std::sync::OnceLock;

enum Target {
    Corpus(String),
    Archive(String),
}

static TARGET: OnceLock<Target> = OnceLock::new();

pub fn select_corpus(selector: &str) {
    TARGET.get_or_init(|| Target::Corpus(selector.to_owned()));
}

/// Called after configuration resolves relative paths and rejects
/// conflicting archive and corpus selectors.
pub fn select_archive(archive: &str) {
    TARGET.get_or_init(|| Target::Archive(archive.to_owned()));
}

pub fn corpus() -> Option<&'static str> {
    match TARGET.get()? {
        Target::Corpus(name) => Some(name),
        Target::Archive(_) => None,
    }
}

/// `request` as a shell line.
pub fn cli_command(
    table: &OperationDeclarations,
    request: &RunnableRequest,
) -> Result<String, Failure> {
    table.cli_command(request).map(in_this_archive)
}

/// A follow-up as the surface of `via` writes it.
pub fn follow_up(
    table: &OperationDeclarations,
    via: Via,
    request: &RunnableRequest,
) -> Result<String, Failure> {
    let line = table.follow_up(via, request)?;
    Ok(if via == Via::Cli {
        in_this_archive(line)
    } else {
        line
    })
}

/// A `polylogue` shell line, naming the selected archive.
pub fn in_this_archive(line: String) -> String {
    match TARGET.get() {
        Some(Target::Corpus(name)) => naming(&line, "--corpus", name),
        Some(Target::Archive(path)) => naming(&line, "--archive", path),
        None => line,
    }
}

/// `line` with the selector after each `polylogue` that is a command's name:
/// the line's first word, or the first after a pipe. Quoted text is data.
fn naming(line: &str, option: &str, selector: &str) -> String {
    const PROGRAM: &str = "polylogue";
    let mut named = String::with_capacity(line.len() + selector.len() + 12);
    let mut quoted = false;
    let mut command = true;
    let mut rest = line;
    while let Some(next) = rest.chars().next() {
        if command
            && rest
                .strip_prefix(PROGRAM)
                .is_some_and(|after| after.is_empty() || after.starts_with(' '))
        {
            named.push_str(PROGRAM);
            named.push(' ');
            named.push_str(option);
            named.push(' ');
            named.push_str(&crate::shell_quote(selector));
            rest = &rest[PROGRAM.len()..];
            command = false;
            continue;
        }
        let mut length = next.len_utf8();
        match next {
            '\'' => quoted = !quoted,
            // An escaped quote outside quotes opens nothing.
            '\\' if !quoted => {
                length += rest[length..].chars().next().map_or(0, char::len_utf8);
            }
            _ => {}
        }
        command = !quoted && (next == '|' || command && next == ' ');
        named.push_str(&rest[..length]);
        rest = &rest[length..];
    }
    named
}

#[cfg(test)]
mod tests;
