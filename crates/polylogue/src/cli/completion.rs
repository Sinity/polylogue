//! Shell completion: one request to the daemon per Tab for the archive's
//! values, bounded by the completion deadline; without an answer in time,
//! the grammar from the CLI's own tables and nothing else. The query keeps
//! its full argument context and byte position.
use clap_complete::CompletionCandidate;
use query_language::complete::Completion;
use std::{
    ffi::{OsStr, OsString},
    path::PathBuf,
    sync::OnceLock,
    time::Duration,
};

/// The shell function that completes `program`. Shell function names must
/// tell `-` from `_` and other bytes, so the name carries a hash of the
/// program name rather than the name itself.
pub(crate) fn function_name(program: &str) -> String {
    format!(
        "polylogue_{}",
        &blake3::hash(program.as_bytes()).to_hex()[..12]
    )
}

/// The callback argv follows `--` and includes the invoked wrapper name.
#[derive(Default)]
pub struct Context {
    pub arguments: Vec<OsString>,
    pub index: usize,
    pub prefix: Option<String>,
    /// The archive whose daemon is asked; `None` when the configuration
    /// does not load, and only the grammar is offered.
    pub archive: Option<PathBuf>,
    /// Where this terminal's last list is kept, for `@` completion.
    pub paths: Option<crate::config::Paths>,
}
impl Context {
    /// The socket of the archive's daemon, when the configuration loaded.
    fn socket(&self) -> Option<PathBuf> {
        Some(self.paths.as_ref()?.socket(self.archive.as_deref()?))
    }
}
static INVOCATION: OnceLock<Context> = OnceLock::new();
/// Main supplies its one captured process/configuration boundary.
pub fn capture(context: Context) {
    let _ = INVOCATION.set(context);
}

pub struct Query;
impl clap_complete::engine::ValueCompleter for Query {
    fn complete(&self, current: &OsStr) -> Vec<CompletionCandidate> {
        self.complete_at(0, current)
    }
    fn complete_at(&self, arg_index: usize, current: &OsStr) -> Vec<CompletionCandidate> {
        let Some(current) = current.to_str() else {
            return vec![];
        };
        let invocation = INVOCATION.get();
        // `@` in the selection position: the rows of the last list printed
        // on this terminal, with their titles.
        if current.starts_with('@')
            && let Some(call) = invocation
            && let (Some(paths), Some(archive)) = (&call.paths, &call.archive)
        {
            return crate::row_numbers::candidates(paths, archive, current)
                .into_iter()
                .filter_map(|(value, help)| candidate(value, help))
                .collect();
        }
        let (text, position, start, end) = invocation
            .and_then(|call| {
                context(
                    &call.arguments,
                    call.index,
                    arg_index,
                    current,
                    call.prefix.as_deref(),
                )
            })
            .unwrap_or_else(|| (current.to_owned(), current.len(), 0, current.len()));
        let candidates = invocation
            .and_then(Context::socket)
            .and_then(|socket| {
                ask(
                    &socket,
                    crate::protocol::complete::Arguments {
                        text: text.clone(),
                        position: Some(position as u64),
                        ..Default::default()
                    },
                    Some(KEYSTROKE_WAIT),
                )
            })
            .unwrap_or_else(|| crate::completion::grammar(&text, position));
        candidates
            .into_iter()
            .filter_map(|completion| {
                if completion.replace.start < start || completion.replace.end > end {
                    return None;
                }
                let mut value = text[start..completion.replace.start].to_owned();
                value.push_str(&completion.value);
                value.push_str(&text[completion.replace.end..end]);
                candidate(value, completion.help)
            })
            .collect()
    }
}

/// How long one Tab waits for the daemon before offering the grammar alone.
/// The completion class's budget is 50 ms per keystroke at p95
/// (docs/latency.md); the wait is longer so that a loaded daemon still
/// answers with values, while a daemon that is down refuses at once.
pub(crate) const KEYSTROKE_WAIT: Duration = Duration::from_millis(250);

/// The daemon's candidates, or `None` when no daemon answered within the
/// budget or it refused; the caller then offers what needs no archive.
pub(crate) fn ask(
    socket: &std::path::Path,
    arguments: crate::protocol::complete::Arguments,
    wait: Option<Duration>,
) -> Option<Vec<Completion>> {
    let request = command_surface::RunnableRequest::new(
        "internal complete",
        serde_json::to_value(&arguments).ok()?,
        polylogue_store::user_writes::new_request_id(),
    );
    let answer = match wait {
        Some(wait) => crate::client::call_with_budget(socket, &request, wait),
        None => crate::client::Exchange::new(&request).call(socket),
    }
    .ok()?;
    let value = crate::protocol::into_value(answer).ok()?;
    serde_json::from_value(value).ok()
}

pub(super) fn candidate(value: String, help: String) -> Option<CompletionCandidate> {
    if value.chars().any(char::is_control) || polylogue_render::terminal::escape(&value) != value {
        return None;
    }
    let help = (!help.is_empty()).then(|| polylogue_render::terminal::escape(&help));
    Some(CompletionCandidate::new(value).help(help.map(Into::into)))
}

/// Whether a saved query is named `word`: completing `query:WORD` offers
/// the word itself. The answer decides how the line is read, so it waits
/// for the daemon as any request does; `false` when no daemon runs.
pub(crate) fn is_saved_name(socket: &std::path::Path, word: &str) -> bool {
    let text = format!("query:{word}");
    ask(
        socket,
        crate::protocol::complete::Arguments {
            position: Some(text.len() as u64),
            text,
            ..Default::default()
        },
        None,
    )
    .is_some_and(|candidates| candidates.iter().any(|candidate| candidate.value == word))
}

/// Shell arguments are already decoded. Their query spelling is the same join
/// used by CLI parsing; only the current shell word is replaced.
fn context(
    arguments: &[OsString],
    index: usize,
    arg_index: usize,
    current: &str,
    prefix: Option<&str>,
) -> Option<(String, usize, usize, usize)> {
    let first = index.checked_sub(arg_index)?;
    let words = arguments
        .get(first..)?
        .iter()
        .map(|word| word.to_str())
        .collect::<Option<Vec<_>>>()?;
    let relative = index.checked_sub(first)?;
    let start = words
        .get(..relative)?
        .iter()
        .map(|word| word.len() + 1)
        .sum::<usize>();
    let original = *words.get(relative)?;
    let prefix = prefix.unwrap_or(current);
    if !original.starts_with(prefix) {
        return None;
    }
    Some((
        words.join(" "),
        start + prefix.len(),
        start,
        start + original.len(),
    ))
}

#[cfg(test)]
mod tests;

/// The words after the selection: the verbs, each with the first sentence
/// of its help, and after `judge` or `answer` the closed words they take.
/// A verb owed free text (`note`, `tag`, `send`, …) is offered nothing.
pub struct Steps;
impl clap_complete::engine::ValueCompleter for Steps {
    fn complete(&self, current: &OsStr) -> Vec<CompletionCandidate> {
        let Some(current) = current.to_str() else {
            return vec![];
        };
        let before: Vec<String> = INVOCATION
            .get()
            .map(|call| {
                call.arguments
                    .iter()
                    .take(call.index)
                    .skip(1)
                    .filter_map(|word| word.to_str().map(str::to_owned))
                    .collect()
            })
            .unwrap_or_default();
        step_words(&before, current)
            .into_iter()
            .filter_map(|(value, help)| candidate(value, help))
            .collect()
    }
}

/// What may follow `before` (the words typed after the program name) at a
/// verb position, for the word `current` typed so far.
pub(crate) fn step_words(before: &[String], current: &str) -> Vec<(String, String)> {
    let declarations = crate::daemon::verbs::declarations();
    let closed: &[(&str, &str)] = match before.last().map(String::as_str) {
        Some("judge") => &[
            ("accept", "the annotation holds"),
            ("reject", "the annotation does not hold"),
            ("defer", "decide later"),
        ],
        Some("answer") => &[
            ("allow", "let the waiting request run"),
            ("deny", "refuse the waiting request"),
        ],
        Some(word)
            if declarations.verbs().iter().any(|verb| {
                verb.verb() == word
                    && verb
                        .arguments()
                        .iter()
                        .any(|argument| argument.form == command_surface::ArgumentForm::Positional)
            }) =>
        {
            return Vec::new();
        }
        _ => {
            return declarations
                .verbs()
                .iter()
                .filter(|verb| verb.verb().starts_with(current))
                .map(|verb| (verb.verb().to_owned(), crate::commands::verb_sentence(verb)))
                .collect();
        }
    };
    closed
        .iter()
        .filter(|(word, _)| word.starts_with(current))
        .map(|(word, help)| ((*word).to_owned(), (*help).to_owned()))
        .collect()
}

pub struct Setting {
    pub key: bool,
}
impl clap_complete::engine::ValueCompleter for Setting {
    fn complete(&self, current: &OsStr) -> Vec<CompletionCandidate> {
        let Some(prefix) = current.to_str() else {
            return vec![];
        };
        let key = if self.key {
            None
        } else {
            let Some(call) = INVOCATION.get() else {
                return vec![];
            };
            let mut arguments = call.arguments.clone();
            if call.index >= arguments.len() {
                arguments.push("__completion__".into());
            } else {
                arguments[call.index] = "__completion__".into();
            }
            let Ok(matches) = super::command().try_get_matches_from(arguments) else {
                return vec![];
            };
            matches
                .subcommand_matches("set")
                .and_then(|setting| setting.get_one::<String>("key"))
                .cloned()
        };
        INVOCATION
            .get()
            .and_then(Context::socket)
            .and_then(|socket| {
                ask(
                    &socket,
                    crate::protocol::complete::Arguments {
                        text: prefix.to_owned(),
                        setting: true,
                        key: key.clone(),
                        ..Default::default()
                    },
                    Some(KEYSTROKE_WAIT),
                )
            })
            .unwrap_or_else(|| crate::completion::settings(key.as_deref(), prefix, &[], |_| None))
            .into_iter()
            .filter_map(|completion| candidate(completion.value, completion.help))
            .collect()
    }
}
