//! The command line's round trip, for the `polylogue-fuzz` targets: words
//! the line parser accepts make a request, the request prints as the command
//! line that runs it, and that printed line reads back to the same request.
use crate::cli::line::{self, FirstWord};
use crate::cli::run_line;
use command_surface::RunnableRequest;

/// `text` holds the words one per line, then standard input after the first
/// NUL, read as `polylogue WORD...` reads them. Panics when a request does not survive
/// printing and reading back; a refused line is not a failure.
pub fn line(text: &str) {
    let (words, stdin) = text.split_once('\0').unwrap_or((text, ""));
    let words: Vec<String> = if words.is_empty() {
        vec![]
    } else {
        words.split('\n').map(str::to_owned).collect()
    };
    let Some(Ok(first)) = request(&words, stdin.as_bytes()) else {
        return;
    };
    let Ok(command) = crate::commands::declarations().cli_command(&first) else {
        return;
    };
    let (printed, printed_stdin) = shell_words(&command);
    let again = request(&printed, &printed_stdin)
        .unwrap_or_else(|| panic!("{command:?} is no longer a line"))
        .unwrap_or_else(|refusal| panic!("{command:?} is refused: {}", refusal.message));
    assert_same(&first, &again, &command);
}

/// The request a line makes, or None for a line the client resolves first
/// (no words, row numbers) or that is not a line (a command).
fn request(
    words: &[String],
    mut stdin: &[u8],
) -> Option<Result<RunnableRequest, command_surface::Failure>> {
    let mut parsed = match line::parse(words, false) {
        Ok(parsed) => parsed,
        Err(refusal) => return Some(Err(refusal.failure())),
    };
    if matches!(
        parsed.first,
        FirstWord::Nothing | FirstWord::RowNumbers | FirstWord::Command
    ) {
        return None;
    }
    run_line::read_stdin(&mut parsed, &mut stdin).expect("reading a slice");
    Some(run_line::request(&parsed).map_err(line::Refusal::failure))
}

/// Rows compare as the typed line, since printing leaves out defaults.
fn assert_same(first: &RunnableRequest, again: &RunnableRequest, command: &str) {
    let rows = |request: &RunnableRequest| {
        serde_json::from_value::<crate::protocol::line::Rows>(request.arguments.clone())
            .unwrap_or_else(|error| panic!("{command:?}: {error}"))
    };
    assert_eq!(rows(first), rows(again), "{command:?}");
    let mut first = first.clone();
    let mut again = again.clone();
    first.arguments = serde_json::Value::Null;
    again.arguments = serde_json::Value::Null;
    // An omitted request id is drawn anew on each read.
    again.request_id.clone_from(&first.request_id);
    assert_eq!(first, again, "{command:?}");
}

/// The words after `polylogue` and the standard input of a printed command:
/// `polylogue WORD...` or `printf '%s\n' REFERENCE... | polylogue WORD...`,
/// each word bare or single-quoted as `quote_argument` writes it.
fn shell_words(command: &str) -> (Vec<String>, Vec<u8>) {
    let mut words: Vec<(String, bool)> = vec![];
    let mut current: Option<(String, bool)> = None;
    let mut quoted = false;
    let mut chars = command.chars();
    while let Some(c) = chars.next() {
        match c {
            '\'' => {
                quoted = !quoted;
                current.get_or_insert_with(Default::default).1 = true;
            }
            '\\' if !quoted => {
                let escaped = chars.next().expect("an escape names a character");
                current.get_or_insert_with(Default::default).0.push(escaped);
            }
            ' ' if !quoted => words.extend(current.take()),
            c => current.get_or_insert_with(Default::default).0.push(c),
        }
    }
    assert!(!quoted, "{command:?} leaves a quote open");
    words.extend(current);
    let (stdin, line) = match words
        .iter()
        .position(|(word, quoted)| word == "|" && !quoted)
    {
        Some(bar) => {
            assert_eq!(words[0].0, "printf", "{command:?}");
            let references = &words[2..bar];
            let mut stdin = Vec::new();
            for (reference, _) in references {
                stdin.extend_from_slice(reference.as_bytes());
                stdin.push(b'\n');
            }
            (stdin, &words[bar + 1..])
        }
        None => (vec![], &words[..]),
    };
    assert_eq!(line[0].0, "polylogue", "{command:?}");
    (
        line[1..].iter().map(|(word, _)| word.clone()).collect(),
        stdin,
    )
}
