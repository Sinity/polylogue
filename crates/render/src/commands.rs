//! The command lines written for a reader to run. Inside a corpus each names
//! it, because without `--corpus` the same line reads the personal archive.

use command_surface::{Failure, OperationDeclarations, RunnableRequest, Via};
use std::sync::OnceLock;

/// How `--corpus` names the corpus this process works on. The binary sets it
/// once, when it reads its options.
static CORPUS: OnceLock<String> = OnceLock::new();

/// Every command line written from here on names the corpus `selector`.
pub fn select_corpus(selector: &str) {
    CORPUS.get_or_init(|| selector.to_owned());
}

/// The corpus the written commands name.
pub fn corpus() -> Option<&'static str> {
    CORPUS.get().map(String::as_str)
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

/// A `polylogue` shell line, naming the corpus this process works on.
pub fn in_this_archive(line: String) -> String {
    match corpus() {
        Some(corpus) => naming(&line, corpus),
        None => line,
    }
}

/// `line` with `--corpus` after each `polylogue` that is a command's name:
/// the line's first word, or the first after a pipe. Quoted text is data.
fn naming(line: &str, corpus: &str) -> String {
    const PROGRAM: &str = "polylogue";
    let mut named = String::with_capacity(line.len() + corpus.len() + 12);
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
            named.push_str(" --corpus ");
            named.push_str(&crate::shell_quote(corpus));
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
