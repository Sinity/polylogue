//! One selection followed by declared verbs. Shell arguments retain their boundaries.
use crate::protocol::{line::Rows, verbs::Step};
pub(crate) use command_surface::line::FirstWord;
use command_surface::{
    ArgumentForm, Format, Request, RunnableRequest,
    line::{SelectionRules, SplitError},
};
use polylogue_model::Code;
use serde_json::Value;
use std::{ops::Range, path::PathBuf};

/// A line as the parser read it: the typed request it makes, and what only
/// this process keeps of it.
#[derive(Debug)]
pub(crate) struct Line {
    pub first: FirstWord,
    pub request: Request<Rows>,
    /// `--request-id` named the request; otherwise its ID is new.
    pub names_request: bool,
    /// The request's steps as their words gave them, one for each.
    pub written: Vec<WrittenStep>,
    /// Where the listing goes.
    pub to: Option<Destination>,
    pub listing_format: Option<polylogue_render::Format>,
    pub stdin: Option<Stdin>,
}
/// A step in the order of its words and without the defaults nobody wrote:
/// this is what is sent, so a retry prints the options as they were typed.
#[derive(Debug)]
pub(crate) struct WrittenStep {
    pub step: Value,
    pub to: Option<Destination>,
}
/// What standard input holds, until it is read.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Stdin {
    References,
    Field { step: usize, name: String },
}
/// The rule of `docs/interfaces.md#the-first-word` that read the first
/// word, with its number there.
pub(crate) fn first_word_rule(first: &FirstWord) -> (u8, String) {
    match first {
        FirstWord::Nothing => (1, "nothing".into()),
        FirstWord::Stdin => (2, "references from standard input".into()),
        FirstWord::Command => (3, "a command".into()),
        FirstWord::Verb => (4, "a verb over its usual rows".into()),
        // The daemon reads a saved name; this parser never classifies one.
        FirstWord::SavedQuery { name } => (5, format!("saved query {name}")),
        FirstWord::Unit => (6, "a unit name".into()),
        FirstWord::Reference => (7, "a reference".into()),
        FirstWord::RowNumbers => (7, "row numbers".into()),
        FirstWord::QueryText => (8, "query text".into()),
        FirstWord::SearchWord => (9, "a single word, searched".into()),
        FirstWord::Additional(never) => match *never {},
    }
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Destination {
    Stdout,
    Pager,
    Browser,
    Clipboard,
    File(PathBuf),
    Dir(PathBuf),
}
impl Destination {
    fn parse(text: &str) -> Result<Self, Refusal> {
        Ok(match text {
            "browser" => Self::Browser,
            "clipboard" => Self::Clipboard,
            "stdout" => Self::Stdout,
            "pager" => Self::Pager,
            _ if text.ends_with('/') => Self::Dir(text.into()),
            _ => Self::File(text.into()),
        })
    }
}
#[derive(Debug)]
pub(crate) struct Refusal {
    pub code: Code,
    pub message: String,
    /// The index of the refused word in the command line's words.
    pub position: Option<usize>,
    pub try_line: Option<String>,
    pub candidates: Vec<String>,
}
impl Refusal {
    /// The failure for any surface. `position` indexes the words of the
    /// command line, not bytes of one input, so it does not become the
    /// failure's byte span; the corrected line carries the fix.
    pub(crate) fn failure(self) -> command_surface::Failure {
        let mut failure =
            crate::protocol::failure(self.code, self.message).with_candidates(self.candidates);
        if let Some(line) = self.try_line {
            failure = failure.with_suggestion(command_surface::Suggestion::Query(line));
        }
        failure
    }

    pub(crate) fn new(code: Code, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            position: None,
            try_line: None,
            candidates: vec![],
        }
    }
    fn at(mut self, position: usize, words: &[String]) -> Self {
        self.position = Some(position);
        self.try_line = Some(polylogue_render::commands::shell_line(words));
        self
    }
}
/// The words the command line itself takes from a first word: commands,
/// verbs, units, row numbers, reference shapes and query text. A saved name
/// is the daemon's to read, on every surface, so none is known here.
struct FirstWords;
impl SelectionRules for FirstWords {
    type Additional = std::convert::Infallible;
    fn is_command(&self, word: &str) -> bool {
        matches!(word, "--help" | "-h") || crate::commands::is_cli_command(word)
    }
    fn saved_name(&self, _: &str) -> Option<String> {
        None
    }
    fn is_unit(&self, word: &str) -> bool {
        polylogue_query::ast::Unit::all().any(|unit| unit.name() == word)
    }
    fn is_row_numbers(&self, word: &str) -> bool {
        crate::row_numbers::is_selection(word)
    }
    fn is_reference(&self, word: &str) -> bool {
        polylogue_model::Reference::parse(word).is_ok()
            || word.starts_with("https://")
            || word.starts_with("http://")
            || polylogue_query::catalog::REFERENCE_WORDS.contains(&word)
            || polylogue_query::defaults::id_shaped(word)
            || word
                .strip_prefix('@')
                .is_some_and(|name| name.starts_with(char::is_alphabetic))
    }
    fn additional(&self, _: &str) -> Option<Self::Additional> {
        None
    }
    fn is_query(&self, word: &str) -> bool {
        word.chars()
            .any(|c| c.is_whitespace() || " :|\"()~*,".contains(c))
    }
}
/// An option word and its value when written `--name=value`.
fn split_option(word: &str) -> (&str, Option<&str>) {
    word.split_once('=')
        .map_or((word, None), |(name, value)| (name, Some(value)))
}
/// A flag's value: true when bare, else the text after `=` as true or false.
fn flag_value(word: &str, assigned: Option<&str>) -> Result<bool, Refusal> {
    assigned.map_or(Ok(true), |text| match text {
        "true" => Ok(true),
        "false" => Ok(false),
        _ => Err(Refusal::new(
            Code::BadValue,
            format!("{word} needs true or false"),
        )),
    })
}
/// Why a `--deadline` value is refused, and the milliseconds it is when it
/// is written as a duration (`40s`): the option takes milliseconds or `none`
/// on every surface, so the refusal names the value to type.
pub(crate) fn deadline_refusal(value: &str) -> Option<(String, Option<i64>)> {
    if value.parse::<command_surface::Deadline>().is_ok() {
        return None;
    }
    Some(match crate::notices::duration(value) {
        Some(milliseconds) => (
            format!("--deadline takes milliseconds or none; {value} is --deadline {milliseconds}"),
            Some(milliseconds),
        ),
        None => (
            "--deadline takes milliseconds or none; 40 seconds is --deadline 40000".into(),
            None,
        ),
    })
}

/// The value of an option: the text after `=`, else the next word.
fn value(args: &[String], index: &mut usize, assigned: Option<&str>) -> Result<String, Refusal> {
    if let Some(assigned) = assigned {
        return Ok(assigned.to_owned());
    }
    *index += 1;
    args.get(*index)
        .cloned()
        .ok_or_else(|| Refusal::new(Code::BadRequest, "option needs a value"))
}
/// What an option of the line or its listing sets.
enum Set {
    Flag(fn(&mut Line, bool)),
    Value(fn(&mut Line, &str) -> Result<(), Refusal>),
}
/// The options outside a verb, and whether each belongs to the listing, so
/// that it stands before the first verb only.
fn line_option(name: &str) -> Option<(bool, Set)> {
    use Set::{Flag, Value};
    Some(match name {
        "--json" => (
            false,
            Flag(|line, on| line.request.format = if on { Format::Json } else { Format::Text }),
        ),
        "--fresh" => (false, Flag(|line, on| line.request.fresh = on)),
        "--dry-run" => (false, Flag(|line, on| line.request.arguments.dry_run = on)),
        "--explain" => (false, Flag(|line, on| line.request.arguments.explain = on)),
        "--all" => (false, Flag(|line, on| line.request.arguments.all = on)),
        "--deadline" => (
            false,
            Value(|line, text| {
                line.request.deadline = text.parse().map_err(refused)?;
                Ok(())
            }),
        ),
        "--request-id" => (
            false,
            Value(|line, text| {
                line.request.request_id = text.into();
                line.names_request = true;
                Ok(())
            }),
        ),
        "--wait" => (
            false,
            Value(|line, text| {
                line.request.arguments.wait = Some(text.into());
                Ok(())
            }),
        ),
        "--page-size" => (
            true,
            Value(|line, text| {
                line.request.arguments.page_size = Some(text.parse().map_err(|error| {
                    Refusal::new(
                        Code::BadValue,
                        format!("--page-size needs a positive integer: {error}"),
                    )
                })?);
                Ok(())
            }),
        ),
        "--fields" => (
            true,
            Value(|line, text| {
                line.request
                    .arguments
                    .fields
                    .extend(text.split(',').map(str::to_owned));
                Ok(())
            }),
        ),
        "--why" => (true, Flag(|line, on| line.request.arguments.why = on)),
        "--to" => (
            true,
            Value(|line, text| {
                line.to = Some(Destination::parse(text)?);
                Ok(())
            }),
        ),
        "--cursor" => (
            true,
            Value(|line, text| {
                line.request.cursor = Some(text.into());
                Ok(())
            }),
        ),
        "--budget" => (
            true,
            Value(|line, text| {
                line.request.budget_tokens = text.parse().map_err(refused)?;
                Ok(())
            }),
        ),
        _ => return None,
    })
}
fn refused(failure: command_surface::Failure) -> Refusal {
    Refusal::new(Code::BadRequest, failure.message)
}
/// Takes the option at `index` into the line, leaving `index` at its last
/// word; false for another word, or a listing option where none stands.
fn take_option(
    args: &[String],
    index: &mut usize,
    line: &mut Line,
    listing: bool,
) -> Result<bool, Refusal> {
    let (word, assigned) = split_option(&args[*index]);
    let Some((_, set)) = line_option(word).filter(|(of_listing, _)| listing || !of_listing) else {
        return Ok(false);
    };
    match set {
        Set::Flag(set) => set(line, flag_value(word, assigned)?),
        Set::Value(set) => {
            let text = value(args, index, assigned)?;
            if let Err(refusal) = set(line, &text) {
                return Err(match deadline_refusal(&text) {
                    Some((message, instead)) if word == "--deadline" => {
                        let refusal = Refusal {
                            position: Some(*index),
                            ..Refusal::new(Code::BadValue, message)
                        };
                        let Some(milliseconds) = instead else {
                            return Err(refusal);
                        };
                        let mut corrected = args.to_vec();
                        corrected[*index] = match assigned {
                            Some(_) => format!("--deadline={milliseconds}"),
                            None => milliseconds.to_string(),
                        };
                        refusal.at(*index, &corrected)
                    }
                    _ => refusal,
                });
            }
        }
    }
    Ok(true)
}
/// Takes the line and listing options before the selection.
fn leading_options(args: &[String], index: &mut usize, line: &mut Line) -> Result<(), Refusal> {
    while *index < args.len() && take_option(args, index, line, true)? {
        *index += 1;
    }
    Ok(())
}
/// How many words the option at `index` spans: one for a flag or a
/// `--name=value`, two for a named option and its value. `None` when the
/// word is not an option. An option no table names counts as a flag.
fn option_words(
    args: &[String],
    index: usize,
    declarations: &command_surface::StepDeclarations,
) -> Option<usize> {
    let word = args[index].as_str();
    if !word.starts_with("--") || word == "--" {
        return None;
    }
    let (name, assigned) = split_option(word);
    if assigned.is_some() {
        return Some(1);
    }
    let takes_value = match line_option(name) {
        Some((_, set)) => matches!(set, Set::Value(_)),
        None => {
            let field = option_field(name);
            declarations
                .verbs()
                .iter()
                .flat_map(|verb| verb.arguments())
                .find(|argument| argument.name == field)
                .is_some_and(|argument| {
                    matches!(argument.form, ArgumentForm::Named | ArgumentForm::Repeated)
                })
        }
    };
    Some(if takes_value { 2 } else { 1 })
}

/// The declared argument an option word names: `--save-as` is `save_as`.
fn option_field(word: &str) -> String {
    split_option(word)
        .0
        .trim_start_matches('-')
        .replace('-', "_")
}

/// The verbs that declare the option `word` (`--format` is `read`'s), in
/// declaration order.
fn verbs_taking(word: &str, declarations: &command_surface::StepDeclarations) -> Vec<String> {
    let field = option_field(word);
    declarations
        .verbs()
        .iter()
        .filter(|verb| {
            verb.arguments()
                .iter()
                .any(|argument| argument.name == field && argument.form != ArgumentForm::Positional)
        })
        .map(|verb| verb.verb().to_owned())
        .collect()
}

/// `words` with the options of a verb (`--format json`) placed where the
/// line parser reads them: after the first word from `from` on that is a
/// verb declaring the first of them, else after that verb written at the
/// end (`read` when it declares the option). `None` when no verb declares it.
fn with_verb_options(
    mut words: Vec<String>,
    from: usize,
    options: Vec<String>,
    declarations: &command_surface::StepDeclarations,
) -> Option<Vec<String>> {
    let Some(first) = options.first() else {
        return Some(words);
    };
    let verbs = verbs_taking(first, declarations);
    if let Some(at) = (from..words.len()).find(|&at| verbs.contains(&words[at])) {
        words.splice(at + 1..at + 1, options);
        return Some(words);
    }
    let verb = verbs
        .iter()
        .find(|verb| *verb == "read")
        .or(verbs.first())?
        .clone();
    words.push(verb);
    words.extend(options);
    Some(words)
}

/// The refusal of an option before the selection that is neither a line nor
/// a listing option. An option some verb declares, such as `read --format`,
/// gets the line with it moved after that verb.
fn unknown_leading_option(
    args: &[String],
    index: usize,
    declarations: &command_surface::StepDeclarations,
) -> Refusal {
    if matches!(args[index].as_str(), "--plan" | "--run") {
        return unknown_listing_option(&args[index], index);
    }
    let width = option_words(args, index, declarations)
        .unwrap_or(1)
        .min(args.len() - index);
    let verbs = verbs_taking(&args[index], declarations);
    if verbs.is_empty() {
        return Refusal {
            position: Some(index),
            ..Refusal::new(Code::BadRequest, format!("unknown option {}", args[index]))
        };
    }
    let mut rest = args[..index].to_vec();
    rest.extend_from_slice(&args[index + width..]);
    let options = args[index..index + width].to_vec();
    let refusal = Refusal::new(
        Code::BadRequest,
        format!(
            "{} is an option of {}; it goes after that verb",
            split_option(&args[index]).0,
            verbs.join(", ")
        ),
    );
    match with_verb_options(rest, index, options, declarations) {
        Some(line) => refusal.at(index, &line),
        None => refusal,
    }
}

/// The words of `range` joined into one text, followed by the line and
/// listing options found among them, each with its value, in their order:
/// a suggested line keeps an option such as `--dry-run` an option instead
/// of quoting it into the text it would then search for or write. The
/// second list holds the other options, which belong after a verb.
fn joined_text(
    args: &[String],
    range: Range<usize>,
    declarations: &command_surface::StepDeclarations,
) -> (Vec<String>, Vec<String>) {
    let mut text = Vec::new();
    let mut options = Vec::new();
    let mut verb_options = Vec::new();
    let mut index = range.start;
    while index < range.end {
        match option_words(args, index, declarations) {
            Some(width) => {
                let end = (index + width).min(range.end);
                if line_option(split_option(&args[index]).0).is_some() {
                    options.extend_from_slice(&args[index..end]);
                } else {
                    verb_options.extend_from_slice(&args[index..end]);
                }
                index = end;
            }
            None => {
                text.push(args[index].as_str());
                index += 1;
            }
        }
    }
    (
        std::iter::once(text.join(" ")).chain(options).collect(),
        verb_options,
    )
}

fn unbuilt_unit(unit: &str, page: &str, position: usize) -> Refusal {
    let error = polylogue_query::QueryError::UnbuiltUnit {
        unit: unit.into(),
        page: page.into(),
    };
    let failure = crate::protocol::query_failure(&error);
    Refusal {
        position: Some(position),
        candidates: failure.candidates().to_vec(),
        try_line: Some(polylogue_render::commands::shell_line([format!(
            "\"{unit}\""
        )])),
        code: error.kind(),
        message: failure.message,
    }
}

fn unknown_listing_option(word: &str, position: usize) -> Refusal {
    let message = match word {
        "--plan" | "--run" => format!(
            "{word} cannot report stage counts. SQLite can merge stages and supplies no per-stage estimates. Use --explain for the plan or --why for condition counts."
        ),
        _ => format!("unknown listing option {word}"),
    };
    Refusal {
        position: Some(position),
        ..Refusal::new(Code::BadRequest, message)
    }
}

/// Whether the words name a command, read as the line parser reads its
/// first word but without parsing the rest of the line.
pub(crate) fn names_command(args: &[String]) -> bool {
    let mut index = 0;
    if leading_options(args, &mut index, &mut Line::new()).is_err()
        || args.get(index).is_some_and(|word| word == "--")
    {
        return false;
    }
    command_surface::line::classify_first(
        args.get(index).map(String::as_str),
        &FirstWords,
        crate::protocol::verbs::declarations(),
    ) == FirstWord::Command
}
impl Line {
    fn new() -> Self {
        let request = RunnableRequest::new(
            "rows",
            Value::Null,
            polylogue_store::user_writes::new_request_id(),
        );
        Self {
            first: FirstWord::Nothing,
            request: with_arguments(&request, Rows::default()),
            names_request: false,
            written: vec![],
            to: None,
            listing_format: None,
            stdin: None,
        }
    }

    pub(crate) fn json(&self) -> bool {
        self.request.format == Format::Json
    }

    /// Whether the first word is a single word shaped like a saved query
    /// name. The daemon reads it as that saved query when one has the name
    /// and as a search otherwise, so this parser cannot say which.
    pub(crate) fn saved_name_shaped(&self) -> bool {
        self.first == FirstWord::SearchWord
            && self
                .request
                .arguments
                .selection
                .as_deref()
                .is_some_and(polylogue_model::annotation::policy::valid_saved_name)
    }

    /// The request to send, once standard input has been read.
    pub(crate) fn sent(&self) -> Result<RunnableRequest, Refusal> {
        // No selection would mean the usual rows, which `-` did not ask for.
        if self.first == FirstWord::Stdin && self.request.arguments.references.is_empty() {
            return Err(Refusal::new(
                Code::BadRequest,
                "standard input names no references",
            ));
        }
        Ok(self.sent_as(&self.request, 0..self.written.len()))
    }

    /// `request` with these of the line's steps, as they were written.
    pub(crate) fn sent_as(&self, request: &Request<Rows>, steps: Range<usize>) -> RunnableRequest {
        let mut sent = sent(&with_arguments(
            request,
            Rows {
                steps: vec![],
                ..request.arguments.clone()
            },
        ));
        if self.listing_format.is_some() {
            // Table exports consume the exact query, even for a single word.
            sent.format = command_surface::Format::Json;
        }
        if !steps.is_empty() {
            sent.arguments["steps"] = self.written[steps]
                .iter()
                .map(|written| written.step.clone())
                .collect();
        }
        sent
    }
}
fn with_arguments<T, U>(request: &Request<T>, arguments: U) -> Request<U> {
    Request {
        operation: request.operation.clone(),
        arguments,
        request_id: request.request_id.clone(),
        deadline: request.deadline,
        budget_tokens: request.budget_tokens,
        cursor: request.cursor.clone(),
        fresh: request.fresh,
        format: request.format,
    }
}
/// A typed request on the wire.
pub(crate) fn sent(request: &Request<Rows>) -> RunnableRequest {
    with_arguments(
        request,
        serde_json::to_value(&request.arguments).expect("a line's arguments serialize"),
    )
}
/// Parses without reading stdin or contacting the daemon.
pub(crate) fn parse(args: &[String], terminal: bool) -> Result<Line, Refusal> {
    let rules = &FirstWords;
    let declarations = crate::protocol::verbs::declarations();
    let mut parsed = Line::new();
    let mut index = 0;
    leading_options(args, &mut index, &mut parsed)?;
    if args.get(index).is_some_and(|word| {
        word.starts_with('-') && word != "-" && word != "--" && !rules.is_command(word)
    }) {
        return Err(unknown_leading_option(args, index, declarations));
    }
    let selection_index = index;
    let literal_selection = args.get(index).is_some_and(|word| word == "--");
    if literal_selection {
        index += 1;
    }
    parsed.first = if literal_selection {
        if index == args.len() {
            return Err(Refusal::new(Code::BadRequest, "-- needs a selection"));
        }
        FirstWord::QueryText
    } else {
        command_surface::line::classify_first(
            args.get(index).map(String::as_str),
            rules,
            declarations,
        )
    };
    if parsed.first == FirstWord::Command {
        return Ok(parsed);
    }
    if parsed.first == FirstWord::RowNumbers
        && crate::row_numbers::direction(&args[index]).is_some()
        && args.len() != 1
    {
        return Err(Refusal::new(
            Code::BadRequest,
            "use @next or @prev alone to page the last listing",
        ));
    }
    if parsed.first == FirstWord::RowNumbers && !terminal {
        return Err(Refusal::new(
            Code::RowNumbersOffTerminal,
            "row numbers work on a terminal; use the references printed above",
        ));
    }
    if parsed.first == FirstWord::SearchWord
        && let Some(page) = polylogue_query::units::unbuilt(&args[index])
    {
        return Err(unbuilt_unit(&args[index], page, index));
    }
    match &parsed.first {
        FirstWord::Nothing | FirstWord::Verb => {}
        FirstWord::Stdin => {
            parsed.stdin = Some(Stdin::References);
            index += 1;
        }
        _ => {
            parsed.request.arguments.selection = Some(args[index].clone());
            index += 1;
        }
    }
    let has_rows = !matches!(parsed.first, FirstWord::Nothing | FirstWord::Verb);
    // Where the last step's words start.
    let mut last_start = index;
    let mut stdin_twice = false;
    while index < args.len() {
        let listing = parsed.written.is_empty();
        if take_option(args, &mut index, &mut parsed, listing)? {
            index += 1;
            continue;
        }
        if listing && let ("--format", assigned) = split_option(&args[index]) {
            let name = value(args, &mut index, assigned)?;
            parsed.listing_format = Some(match name.as_str() {
                "csv" => polylogue_render::Format::Csv,
                "jsonl" => polylogue_render::Format::Jsonl,
                "html" => polylogue_render::Format::Html,
                _ => {
                    return Err(Refusal::new(
                        Code::BadValue,
                        "listing formats are csv, jsonl and html",
                    ));
                }
            });
            index += 1;
            continue;
        }
        if listing && args[index].starts_with('-') {
            return Err(unknown_listing_option(&args[index], index));
        }
        let Some(declaration) = declarations
            .verbs()
            .iter()
            .find(|verb| verb.verb() == args[index])
        else {
            let mut corrected = Some(args[..index].to_vec());
            let mut message = format!("{:?} is not a verb", args[index]);
            if listing {
                let end = (index..args.len())
                    .find(|&i| {
                        declarations
                            .verbs()
                            .iter()
                            .any(|verb| verb.verb() == args[i])
                    })
                    .unwrap_or(args.len());
                // The `--` marker stays its own word, so the suggested line
                // keeps taking the next word literally.
                let query_start = selection_index + usize::from(literal_selection);
                let (joined, verb_options) = joined_text(args, query_start..end, declarations);
                let mut line = args[..query_start].to_vec();
                line.extend(joined);
                let verb_at = line.len();
                line.extend_from_slice(&args[end..]);
                corrected = with_verb_options(line, verb_at, verb_options, declarations);
                message.push_str("; a query is one argument");
            } else if let Some(step) = parsed.request.arguments.steps.last() {
                let verb = step.verb();
                let words = declarations
                    .verbs()
                    .iter()
                    .find(|declared| declared.verb() == verb)
                    .unwrap()
                    .arguments()
                    .iter()
                    .filter(|field| field.form == ArgumentForm::Positional)
                    .count();
                let count = match words {
                    0 => "no words".to_owned(),
                    1 => "one word".to_owned(),
                    n => format!("{n} words"),
                };
                message.push_str(&format!("; {verb} takes {count}"));
                if !has_rows && parsed.written.len() == 1 && verb == "read" {
                    let mut line = args[index..].to_vec();
                    line.extend_from_slice(&args[..index]);
                    corrected = Some(line);
                } else if !has_rows {
                    // A write with no rows has no line to suggest: joining
                    // its words would make a text out of what may have been
                    // a selection.
                    corrected = None;
                } else if matches!(verb, "note" | "send" | "edit" | "answer") {
                    let (joined, verb_options) =
                        joined_text(args, last_start + 1..args.len(), declarations);
                    let mut line = args[..last_start + 1].to_vec();
                    line.extend(joined);
                    line.extend(verb_options);
                    corrected = Some(line);
                }
            }
            let refusal = Refusal::new(Code::NotAVerb, message);
            return Err(match corrected {
                Some(line) => refusal.at(index, &line),
                None => Refusal {
                    position: Some(index),
                    ..refusal
                },
            });
        };
        let start = index;
        let mut to = None;
        let split = declarations
            .split_step(args, start, |verb, args, index| {
                if take_option(args, index, &mut parsed, false)? {
                    return Ok(true);
                }
                let (word, assigned) = split_option(&args[*index]);
                if word == "--to" && matches!(verb, "read" | "brief") {
                    to = Some(Destination::parse(&value(args, index, assigned)?)?);
                    return Ok(true);
                }
                Ok(false)
            })
            .map_err(|error| match error {
                SplitError::Local(error) => error,
                SplitError::UnknownOption { index } => Refusal::new(
                    Code::BadRequest,
                    format!("{}: unknown option {}", declaration.verb(), args[index]),
                ),
                SplitError::MissingValue { .. } => {
                    Refusal::new(Code::BadRequest, "option needs a value")
                }
                SplitError::MissingArgument { index, name } => {
                    let mut corrected = args[..index].to_vec();
                    corrected.push(name.to_uppercase());
                    Refusal::new(
                        Code::BadRequest,
                        format!(
                            "{} needs {}",
                            declaration.verb(),
                            if declaration.verb() == "tag" {
                                "a name"
                            } else {
                                "a word"
                            }
                        ),
                    )
                    .at(index, &corrected)
                }
                SplitError::Arguments(failure) => Refusal::new(Code::BadRequest, failure.message),
                SplitError::UnknownVerb { .. } => unreachable!("the selected verb is declared"),
            })?;
        index = split.end;
        last_start = start;
        for word in &split.argument_words {
            if !word.literal
                && args[word.index] == "-"
                && (word.positional || word.field == "table")
            {
                stdin_twice |= parsed.stdin.is_some();
                parsed.stdin = Some(Stdin::Field {
                    step: parsed.written.len(),
                    name: word.field.clone(),
                });
            }
        }
        parsed
            .request
            .arguments
            .steps
            .push(serde::Deserialize::deserialize(&split.step).map_err(
                |error: serde_json::Error| Refusal::new(Code::BadRequest, error.to_string()),
            )?);
        parsed.written.push(WrittenStep {
            step: split.step,
            to,
        });
    }
    if stdin_twice {
        return Err(Refusal::new(
            Code::BadRequest,
            "standard input can be read once per line",
        ));
    }
    use polylogue_render::Format as Output;
    if parsed.listing_format.is_some() && (!parsed.written.is_empty() || parsed.json()) {
        return Err(Refusal::new(
            Code::BadRequest,
            "put --format after read for a reading, or use it alone on a listing",
        ));
    }
    if parsed.written.is_empty() && !parsed.json() {
        parsed.listing_format = parsed.listing_format.or_else(|| match parsed.to.as_ref()? {
            Destination::Browser => Some(Output::Html),
            Destination::File(path) => match Output::for_file(path) {
                f @ (Output::Csv | Output::Html | Output::Jsonl) => Some(f),
                _ => None,
            },
            _ => None,
        });
        // Only a plain message selection requests prose. Projections and
        // aggregate queries keep exactly the columns bound by the query.
        if parsed.listing_format == Some(Output::Csv)
            && parsed.request.arguments.fields.is_empty()
            && let Some(selection) = parsed.request.arguments.selection.as_deref()
            && let Ok(query) = polylogue_query::parse(selection)
            && matches!(query.source,polylogue_query::ast::Source::Unit{unit,..} if unit=="messages")
            && query.transforms.is_empty()
            && query.attach.is_empty()
        {
            parsed.request.arguments.steps.push(Step::Read(Box::new(
                crate::protocol::steps::ReadStep {
                    format: Some("csv".into()),
                    ..Default::default()
                },
            )));
            parsed.written.push(WrittenStep {
                step: serde_json::json!({"verb":"read","format":"csv"}),
                to: parsed.to.take(),
            });
            parsed.listing_format = None;
        }
    }
    let steps = parsed.request.arguments.steps.as_slice();
    if parsed.first == FirstWord::Verb
        && let Some(step) = steps.first()
        && !matches!(step, Step::Read(_) | Step::Resume(_) | Step::Brief(_))
        && !step.names_its_rows()
    {
        let verb = step.verb();
        let mut corrected = args.to_vec();
        corrected.insert(selection_index, "@1".into());
        let mut refusal = Refusal::new(Code::BadRequest, format!("{verb} needs rows first"))
            .at(selection_index, &corrected);
        corrected[selection_index] = "QUERY".into();
        corrected.insert(selection_index + 1, "pick".into());
        refusal
            .candidates
            .push(polylogue_render::commands::shell_line(&corrected));
        return Err(refusal);
    }
    if let [before @ .., _] = steps
        && before
            .iter()
            .any(|step| matches!(step, Step::Read(read) if read.follow))
    {
        return Err(Refusal::new(
            Code::BadRequest,
            "read --follow must be the last step",
        ));
    }
    Ok(parsed)
}
#[cfg(test)]
pub(crate) mod tests;
