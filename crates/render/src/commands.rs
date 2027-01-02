//! The command lines written for a reader to run. A tour or corpus must never
//! send a reader to the personal archive when they copy a command.

use command_surface::{Failure, OperationDeclarations, RunnableRequest, Via};
use std::sync::OnceLock;

enum Target {
    Template,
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

/// A shared custom deployment cannot assume a client's default archive or
/// publish its local path. Named corpora already have a portable selector.
pub fn select_template() {
    TARGET.get_or_init(|| Target::Template);
}

pub fn needs_target() -> bool {
    matches!(TARGET.get(), Some(Target::Template))
}

impl Target {
    fn arguments(&self) -> [&str; 2] {
        match self {
            Self::Corpus(name) => ["--corpus", name],
            Self::Archive(path) => ["--archive", path],
            Self::Template => ["--corpus", "CHOOSE"],
        }
    }
}

/// Portable HTML cannot expose the local target. The placeholder is
/// deliberately outside the corpus grammar, so copying it fails closed.
pub fn template(words: impl IntoIterator<Item = impl AsRef<str>>) -> String {
    line(Some(&Target::Template), words)
}

pub(crate) fn request_template(
    table: &OperationDeclarations,
    request: &RunnableRequest,
) -> Result<String, Failure> {
    table.cli_command_with(request, &Target::Template.arguments())
}

/// A typed request. The command surface places global arguments on the
/// consuming command even when it supplies references on standard input.
pub fn cli_command(
    table: &OperationDeclarations,
    request: &RunnableRequest,
) -> Result<String, Failure> {
    match TARGET.get() {
        Some(target) => table.cli_command_with(request, &target.arguments()),
        None => table.cli_command(request),
    }
}

/// Only a local CLI command carries the caller's archive selection.
pub fn follow_up(
    table: &OperationDeclarations,
    via: Via,
    request: &RunnableRequest,
) -> Result<String, Failure> {
    if via == Via::Cli {
        cli_command(table, request)
    } else {
        table.follow_up(via, request)
    }
}

/// An invocation whose original argument boundaries are already known,
/// such as a corrected command or a new example without a request ID.
pub fn shell_line(words: impl IntoIterator<Item = impl AsRef<str>>) -> String {
    line(TARGET.get(), words)
}

fn line(target: Option<&Target>, words: impl IntoIterator<Item = impl AsRef<str>>) -> String {
    let mut line = String::from("polylogue");
    let mut push = |word: &str| {
        line.push(' ');
        line.push_str(&crate::shell_quote(word));
    };
    if let Some(target) = target {
        target.arguments().into_iter().for_each(&mut push);
    }
    for word in words {
        push(word.as_ref());
    }
    line
}

#[cfg(test)]
mod tests;
