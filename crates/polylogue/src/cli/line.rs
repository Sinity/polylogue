//! One selection followed by declared verbs. Shell arguments retain their boundaries.
pub(crate) use command_surface::line::FirstWord;
use command_surface::{
    ArgumentForm,
    line::{SelectionRules, SplitError},
};
use polylogue_model::Code;
use serde_json::Value;
use std::{ops::Range, path::PathBuf};

#[derive(Debug)]
pub(crate) struct ParsedLine {
    pub first: FirstWord,
    pub selection: Option<SelectionWord>,
    pub listing: ListingOptions,
    pub steps: Vec<ParsedStep>,
    pub line: LineOptions,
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
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum SelectionWord {
    Stdin,
    Text(String),
    References(Vec<String>),
}
#[derive(Debug)]
pub(crate) struct ParsedStep {
    pub opens_editor: bool,
    pub verb: &'static str,
    pub step: Value,
    pub to: Option<Destination>,
    pub words: Range<usize>,
    pub stdin: Option<String>,
    /// A read that follows live events, which only the last step may do.
    pub follow: bool,
}
#[derive(Debug, Default)]
pub(crate) struct LineOptions {
    pub json: bool,
    pub fresh: bool,
    pub deadline: Option<String>,
    pub request_id: Option<String>,
    pub dry_run: bool,
    pub explain: bool,
    pub all: bool,
    pub wait: Option<String>,
}
#[derive(Debug, Default)]
pub(crate) struct ListingOptions {
    pub page_size: Option<std::num::NonZeroU64>,
    pub fields: Vec<String>,
    pub why: bool,
    pub to: Option<Destination>,
    pub cursor: Option<String>,
    pub budget: Option<String>,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Destination {
    Stdout,
    Pager,
    File(PathBuf),
    Dir(PathBuf),
}
impl Destination {
    fn parse(text: &str) -> Result<Self, Refusal> {
        Ok(match text {
            // Destinations the design names, so not file names here.
            "browser" | "clipboard" => {
                return Err(Refusal::new(
                    Code::NotBuilt,
                    crate::protocol::not_built(
                        &format!("--to {text}"),
                        "reading.md#formats-and-destinations",
                    )
                    .message,
                ));
            }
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
        self.try_line = Some(crate::print::shell_line(words));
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
fn line_option(
    args: &[String],
    index: &mut usize,
    line: &mut LineOptions,
) -> Result<bool, Refusal> {
    let (word, assigned) = split_option(&args[*index]);
    let flag = match word {
        "--json" => Some(&mut line.json),
        "--fresh" => Some(&mut line.fresh),
        "--dry-run" => Some(&mut line.dry_run),
        "--explain" => Some(&mut line.explain),
        "--all" => Some(&mut line.all),
        _ => None,
    };
    if let Some(flag) = flag {
        *flag = flag_value(word, assigned)?;
        return Ok(true);
    }
    match word {
        "--deadline" => {
            let text = value(args, index, assigned)?;
            if let Some((message, milliseconds)) = deadline_refusal(&text) {
                let refusal = Refusal {
                    position: Some(*index),
                    ..Refusal::new(Code::BadValue, message)
                };
                return Err(match milliseconds {
                    Some(milliseconds) => {
                        let mut corrected = args.to_vec();
                        corrected[*index] = match assigned {
                            Some(_) => format!("--deadline={milliseconds}"),
                            None => milliseconds.to_string(),
                        };
                        refusal.at(*index, &corrected)
                    }
                    None => refusal,
                });
            }
            line.deadline = Some(text)
        }
        "--request-id" => line.request_id = Some(value(args, index, assigned)?),
        "--wait" => line.wait = Some(value(args, index, assigned)?),
        _ => return Ok(false),
    }
    Ok(true)
}
fn listing_option(
    args: &[String],
    index: &mut usize,
    listing: &mut ListingOptions,
) -> Result<bool, Refusal> {
    let (word, assigned) = split_option(&args[*index]);
    match word {
        "--page-size" => {
            listing.page_size = Some(value(args, index, assigned)?.parse().map_err(|error| {
                Refusal::new(
                    Code::BadValue,
                    format!("--page-size needs a positive integer: {error}"),
                )
            })?)
        }
        "--fields" => {
            listing.fields = value(args, index, assigned)?
                .split(',')
                .map(str::to_owned)
                .collect()
        }
        "--why" => listing.why = flag_value(word, assigned)?,
        "--to" => listing.to = Some(Destination::parse(&value(args, index, assigned)?)?),
        "--cursor" => listing.cursor = Some(value(args, index, assigned)?),
        "--budget" => listing.budget = Some(value(args, index, assigned)?),
        _ => return Ok(false),
    }
    Ok(true)
}
/// Skips the line and listing options before the selection.
fn leading_options(
    args: &[String],
    index: &mut usize,
    line: &mut LineOptions,
    listing: &mut ListingOptions,
) -> Result<(), Refusal> {
    while *index < args.len()
        && (line_option(args, index, line)? || listing_option(args, index, listing)?)
    {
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
    let takes_value = match line_or_listing_option(name) {
        Some(takes_value) => takes_value,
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

/// Whether a line or listing option takes a value; `None` for any other
/// option name.
fn line_or_listing_option(name: &str) -> Option<bool> {
    match name {
        "--deadline" | "--request-id" | "--wait" | "--page-size" | "--fields" | "--to"
        | "--cursor" | "--budget" => Some(true),
        "--json" | "--fresh" | "--dry-run" | "--explain" | "--all" | "--why" => Some(false),
        _ => None,
    }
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
                if line_or_listing_option(split_option(&args[index]).0).is_some() {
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

/// The command line's form of the query's refusal of an unbuilt unit name
/// ([`polylogue_query::units::unbuilt`]), with the word shell-quoted.
fn unbuilt_unit(unit: &str, page: &str, position: usize) -> Refusal {
    let units: Vec<String> = polylogue_query::ast::Unit::all()
        .map(|unit| unit.name().to_owned())
        .collect();
    Refusal {
        position: Some(position),
        candidates: units.clone(),
        ..Refusal::new(
            Code::NotBuilt,
            format!(
                "the unit {unit} is not built yet; docs/{page} designs it. Units here: {}. \
                 To search for the word, quote it: polylogue '\"{unit}\"'",
                units.join(", ")
            ),
        )
    }
}

/// Whether the words name a command, read as the line parser reads its
/// first word but without parsing the rest of the line.
pub(crate) fn names_command(args: &[String]) -> bool {
    let mut index = 0;
    if leading_options(
        args,
        &mut index,
        &mut LineOptions::default(),
        &mut ListingOptions::default(),
    )
    .is_err()
        || args.get(index).is_some_and(|word| word == "--")
    {
        return false;
    }
    command_surface::line::classify_first(
        args.get(index).map(String::as_str),
        &FirstWords,
        &crate::protocol::verbs::declarations(),
    ) == FirstWord::Command
}
impl ParsedLine {
    /// Whether the first word is a single word shaped like a saved query
    /// name. The daemon reads it as that saved query when one has the name
    /// and as a search otherwise, so this parser cannot say which.
    pub(crate) fn saved_name_shaped(&self) -> bool {
        matches!(
            (&self.first, &self.selection),
            (FirstWord::SearchWord, Some(SelectionWord::Text(word)))
                if polylogue_model::annotation::policy::valid_saved_name(word)
        )
    }
}
/// Parses without reading stdin or contacting the daemon.
pub(crate) fn parse(args: &[String], terminal: bool) -> Result<ParsedLine, Refusal> {
    let rules = &FirstWords;
    let declarations = crate::protocol::verbs::declarations();
    let mut parsed = ParsedLine {
        first: FirstWord::Nothing,
        selection: None,
        listing: ListingOptions::default(),
        steps: vec![],
        line: LineOptions::default(),
    };
    let mut index = 0;
    leading_options(args, &mut index, &mut parsed.line, &mut parsed.listing)?;
    if args.get(index).is_some_and(|word| {
        word.starts_with('-') && word != "-" && word != "--" && !rules.is_command(word)
    }) {
        return Err(unknown_leading_option(args, index, &declarations));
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
            &declarations,
        )
    };
    if parsed.first == FirstWord::Command {
        return Ok(parsed);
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
            parsed.selection = Some(SelectionWord::Stdin);
            index += 1;
        }
        _ => {
            parsed.selection = Some(SelectionWord::Text(args[index].clone()));
            index += 1;
        }
    }
    let mut stdin_count = usize::from(parsed.first == FirstWord::Stdin);
    while index < args.len() {
        if line_option(args, &mut index, &mut parsed.line)? {
            index += 1;
            continue;
        }
        if parsed.steps.is_empty() && args[index].starts_with('-') {
            if !listing_option(args, &mut index, &mut parsed.listing)? {
                return Err(Refusal::new(
                    Code::BadRequest,
                    format!("unknown listing option {}", args[index]),
                ));
            }
            index += 1;
            continue;
        }
        let Some(declaration) = declarations
            .verbs()
            .iter()
            .find(|verb| verb.verb() == args[index])
        else {
            let mut corrected = Some(args[..index].to_vec());
            let mut message = format!("{:?} is not a verb", args[index]);
            if parsed.steps.is_empty() {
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
                let (joined, verb_options) = joined_text(args, query_start..end, &declarations);
                let mut line = args[..query_start].to_vec();
                line.extend(joined);
                let verb_at = line.len();
                line.extend_from_slice(&args[end..]);
                corrected = with_verb_options(line, verb_at, verb_options, &declarations);
                message.push_str("; a query is one argument");
            } else if let Some(step) = parsed.steps.last() {
                let words = declarations
                    .verbs()
                    .iter()
                    .find(|verb| verb.verb() == step.verb)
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
                message.push_str(&format!("; {} takes {count}", step.verb));
                if parsed.selection.is_none() && parsed.steps.len() == 1 && step.verb == "read" {
                    let mut line = args[index..].to_vec();
                    line.extend_from_slice(&args[..index]);
                    corrected = Some(line);
                } else if parsed.selection.is_none() {
                    // A write with no rows has no line to suggest: joining
                    // its words would make a text out of what may have been
                    // a selection.
                    corrected = None;
                } else if matches!(step.verb, "note" | "send" | "edit" | "answer") {
                    let (joined, verb_options) =
                        joined_text(args, step.words.start + 1..args.len(), &declarations);
                    let mut line = args[..step.words.start + 1].to_vec();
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
                if line_option(args, index, &mut parsed.line)? {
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
        let mut stdin = None;
        for word in &split.argument_words {
            if !word.literal
                && args[word.index] == "-"
                && (word.positional || matches!(word.field.as_str(), "parts" | "table"))
            {
                stdin_count += 1;
                stdin = Some(word.field.clone());
            }
        }
        let step = split.step;
        let typed: crate::protocol::line::Step = serde_json::from_value(step.clone())
            .map_err(|error| Refusal::new(Code::BadRequest, error.to_string()))?;
        let follow = matches!(&typed, crate::protocol::verbs::Step::Read(read) if read.follow);
        parsed.steps.push(ParsedStep {
            verb: typed.verb(),
            opens_editor:matches!(&typed,crate::protocol::verbs::Step::Edit(edit) if edit == &Default::default()),
            follow,
            step,
            to,
            words: start..index,
            stdin,
        });
    }
    if stdin_count > 1 {
        return Err(Refusal::new(
            Code::BadRequest,
            "standard input can be read once per line",
        ));
    }
    if parsed.first == FirstWord::Verb
        && !matches!(
            parsed.steps.first().map(|step| step.verb),
            Some("read" | "resume" | "brief" | "import-lines" | "fill" | "field")
        )
        && parsed
            .steps
            .first()
            .is_none_or(|step| step.step.get("table").is_none())
    {
        let verb = parsed.steps.first().unwrap().verb;
        let mut corrected = args.to_vec();
        corrected.insert(selection_index, "@1".into());
        let mut refusal = Refusal::new(Code::BadRequest, format!("{verb} needs rows first"))
            .at(selection_index, &corrected);
        corrected[selection_index] = "QUERY".into();
        corrected.insert(selection_index + 1, "pick".into());
        refusal
            .candidates
            .push(crate::print::shell_line(&corrected));
        return Err(refusal);
    }
    for (index, step) in parsed.steps.iter().enumerate() {
        if step.follow && index + 1 != parsed.steps.len() {
            return Err(Refusal::new(
                Code::BadRequest,
                "read --follow must be the last step",
            ));
        }
    }
    Ok(parsed)
}
#[cfg(test)]
pub(crate) mod tests;
