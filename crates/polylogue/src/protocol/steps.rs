//! The verbs of a line, one typed step each. A field is one option
//! of its verb on every surface: `--name` on the command line (with `-` for
//! `_`), the key beside `verb` in an MCP or HTTP step. Its doc comment is
//! its help; the schema key `argument_form = "positional"` marks the one
//! word a verb takes after its name. The first sentence of a step type's
//! doc comment is the verb's line in the MCP tool descriptions. An option
//! that is designed and not built has no field here, so every surface
//! refuses it as an unknown option.
use crate::brief::StartSource;
use command_surface::JsonSchema;
use polylogue_model::read::{ReadBudget, ReadDelivery, ReadOptions};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// The shipped selection for a read invoked without explicit rows.
pub const fn usual_read_selection(follow: bool) -> &'static str {
    if follow { "running" } else { "recent" }
}

/// `read`: show the rows' content in a view, a page at a time. How to read
/// them is [`ReadOptions`], the type the reading receives; the rest says how
/// the page is delivered.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ReadStep {
    #[serde(flatten)]
    pub options: ReadOptions,
    /// Keep printing what the rows' sessions do; the last step of its line
    /// (the command line only: a model reads again to continue)
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub follow: bool,
    /// Document encoding, e.g. markdown, json or citation. CLI --json alone gives the reply envelope
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub format: Option<String>,
    /// Tokens in one page; none lifts the token cap while transfer bounds remain
    #[serde(default, skip_serializing_if = "ReadBudget::is_default")]
    pub budget: ReadBudget,
    /// Continue from a previous page's cursor
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cursor: Option<String>,
    /// Continue a fixed population accepted by an earlier read
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fixed_run: Option<polylogue_model::RunId>,
    /// A page, a stream the command line writes a file from, or a bundle's stream
    #[serde(default, skip_serializing_if = "is_page")]
    #[schemars(extend("unlisted" = true))]
    pub delivery: ReadDelivery,
    /// With an attachment: the stored input to read when several hold its bytes
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input: Option<String>,
}

fn is_page(delivery: &ReadDelivery) -> bool {
    *delivery == ReadDelivery::Page
}

/// `pick`: choose rows in the picker; the verbs after it act on the chosen ones.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(extend("properties" = {}))]
pub struct PickStep {}

/// `brief`: package context: with no selection for the directory `cwd`, of a session to take it over, of search words what is already known.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BriefStep {
    /// The directory (default: the caller's working directory)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cwd: Option<PathBuf>,
    /// The session that will continue from the brief; with a selection, it and its continuations are left out of what the brief packages
    #[serde(rename = "for", default, skip_serializing_if = "Option::is_none")]
    pub for_session: Option<String>,
    /// Tokens the brief may hold; none lifts the token cap
    #[serde(default, skip_serializing_if = "ReadBudget::is_default")]
    pub budget: ReadBudget,
    /// Continue from a previous page's cursor
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cursor: Option<String>,
    /// Recent directory references with no expanded archive content
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub compact: bool,
    /// Session references or name prefixes pasted into a hook prompt.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    #[schemars(extend("unlisted" = true))]
    pub mentions: Vec<String>,
    /// Why the session starts, as the session-start hook reports it
    #[serde(default)]
    #[schemars(extend("unlisted" = true))]
    pub source: StartSource,
}

/// `note TEXT`: write text about each row, of a kind.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct NoteStep {
    /// The text: Markdown with references, or `-` for standard input
    #[schemars(extend("argument_form" = "positional"))]
    pub text: String,
    /// The kind of annotation to write (default `note`): decision, finding, title, outcome, page, …; on `save`, `as` is a slot's form instead
    #[serde(rename = "as", default, skip_serializing_if = "Option::is_none")]
    pub kind: Option<String>,
    /// The key of a kind keyed by name
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub key: Option<String>,
    /// Query to evaluate on a claim or finding, or the exact query:HASH resolving a forecast
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub check: Option<String>,
    /// Expected query result: rows, no_rows, count OP N or agg OP N
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expect: Option<String>,
    /// References the note rests on
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub evidence: Vec<String>,
    /// The note it answers
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub replies_to: Vec<String>,
    /// Records it supports
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub supports: Vec<String>,
    /// Records it challenges
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub challenges: Vec<String>,
    /// Records it qualifies
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub qualifies: Vec<String>,
    /// Records it corrects
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub corrects: Vec<String>,
    /// Records it is derived from
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub derived_from: Vec<String>,
    /// Records it blocks
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub blocks: Vec<String>,
    /// Where it applies
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub scope: Vec<String>,
    /// When it stops holding
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub valid_until: Option<String>,
    /// On a page: the section the note or heading goes under; a title no heading has makes the section
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub section: Option<String>,
    /// With as heading: the heading's level, 1 to 6 (default 2)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub level: Option<u8>,
    /// With as page: linear, board or table (default linear)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layout: Option<String>,
    /// With as page: how the page enters briefs: off, contents or full (default contents)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub brief: Option<String>,
    /// With as decision: what it was chosen over; repeat it for each one
    #[schemars(extend("whole_values" = true))]
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub alternatives: Vec<String>,
    /// With as decision: what it had to respect; repeat it for each one
    #[schemars(extend("whole_values" = true))]
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub constraints: Vec<String>,
    /// With as decision: what would reverse it
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reverse_if: Option<String>,
    /// With as study: what would count as an answer
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub answer_shape: Option<String>,
    /// With as run: the rows it covers, a result: or query: reference
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub population: Option<String>,
    /// With as run: the fields it answers
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub fields: Vec<String>,
}

/// `import-lines LINES`: import newline-delimited annotation statements as one write.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ImportLinesStep {
    /// JSON lines, or - for standard input. Each line supplies kind, links and optional key, value and valid_until.
    #[schemars(extend("argument_form" = "positional"))]
    pub lines: String,
}

/// `tag NAME`: label each row.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TagStep {
    /// The tag: NAME or NAME:VALUE
    #[schemars(extend("argument_form" = "positional"))]
    pub name: String,
}

/// `field NAME [INSTRUCTION]`: define a question for rows, or word it anew.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FieldStep {
    /// The field: GROUP/NAME
    #[schemars(extend("argument_form" = "positional"))]
    pub name: String,
    /// What to answer, and how
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(extend("argument_form" = "positional"))]
    pub instruction: Option<String>,
    /// bool, integer, number, enum, set, text, time, money or ref
    #[serde(rename = "type", default, skip_serializing_if = "Option::is_none")]
    pub value_type: Option<String>,
    /// The answers of an enum or set
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub values: Vec<String>,
    /// The least number
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub minimum: Option<String>,
    /// The greatest number
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub maximum: Option<String>,
    /// The units it is asked of, such as orders
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub on: Vec<String>,
    /// Refuse an answer without evidence
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub needs_evidence: bool,
    /// With new words: same keeps the earlier answers, changed does not
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub meaning: Option<String>,
}

/// `set FIELD=VALUE`: answer a field for each row.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SetStep {
    /// GROUP/NAME=VALUE, or GROUP/NAME with cannot_say
    #[schemars(extend("argument_form" = "positional"))]
    pub answer: String,
    /// Why there is no answer
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cannot_say: Option<String>,
    /// Why this answer
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub why: Option<String>,
    /// References the answer rests on
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub evidence: Vec<String>,
}

/// `sheet`: the rows you have not answered yet, with what to answer.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SheetStep {
    /// The fields to answer
    pub fields: Vec<String>,
    /// Part K of N disjoint ones, as K/N
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub part: Option<String>,
    /// Rows to hand out (default 20)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limit: Option<std::num::NonZeroUsize>,
    /// As for read
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub view: Option<polylogue_model::read::View>,
    /// Show what others answered
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub with_answers: bool,
}

/// `fill LINES`: give many answers; good ones are kept, bad ones named.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FillStep {
    /// Answers as JSON lines, or - for standard input: target, field, value or cannot_say; optional why, evidence
    #[schemars(extend("argument_form" = "positional"))]
    pub lines: String,
}

/// `edit [TEXT]`: write a new revision of each annotation.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EditStep {
    /// The new text, or `-` for standard input; without it a terminal opens your editor
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(extend("argument_form" = "positional"))]
    pub text: Option<String>,
    /// One replacement per named exact annotation revision, instead of a common text
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub replacements: Vec<String>,
    /// A new key
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub key: Option<String>,
}

/// `withdraw`: take each annotation back; nothing is deleted.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct WithdrawStep {
    /// Why
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// `judge VERDICT`: accept, reject or defer an annotation an agent wrote.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct JudgeStep {
    /// accept, reject or defer
    #[schemars(extend("argument_form" = "positional"))]
    pub verdict: String,
    /// Dimension on which to compare rows
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub on: Option<String>,
    /// The seed shown by the blind comparison of this saved result
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    /// Why
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// `save [NAME]`: keep this line's rows as result:ID and name the question query:NAME; page:NAME places each row on that page as a slot.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SaveStep {
    /// The saved query's name, or page:NAME to place the rows on a page
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(extend("argument_form" = "positional"))]
    pub name: Option<String>,
    /// Tell me when rows start matching
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub watch: bool,
    /// How long a watched row must keep matching, such as 20m
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hold: Option<String>,
    /// Also show each notice as a desktop notification
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub notify: bool,
    /// A query whose count each value of a measure or aggregate figure is divided by
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub denominator: Option<String>,
    /// Keep a table made outside instead of rows: JSON lines, or - for standard input; a `target` in every line names the row it is about
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub table: Option<String>,
    /// With table: its program, a file or NAME@BLAKE3
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub program: Option<String>,
    /// With table: the results or queries it read
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub input: Vec<String>,
    /// Deal the rows to arms A,B of an experiment, in a column `arm`
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub arms: Vec<String>,
    /// With arms: decides who gets which (default 1)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    /// With arms: deal inside each value of this column
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub within: Option<String>,
    /// With page:NAME: the section the slots go under; a title no heading has makes the section
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub section: Option<String>,
    /// With page:NAME: the form each slot shows its row in (text, excerpt, card, full, table, list, count, value, chart or compare); on `note`, `as` is the annotation's kind instead
    #[serde(rename = "as", default, skip_serializing_if = "Option::is_none")]
    pub form: Option<String>,
    /// With page:NAME: place the selection's question as one query slot that runs at each read
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub live: bool,
    /// With page:NAME: show exactly the selected revisions
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub fixed: bool,
    /// With page:NAME: the slot's column in the board layout
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub x: Option<i64>,
    /// With page:NAME: the slot's row in the board layout
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub y: Option<i64>,
    /// With page:NAME: the slot's width in the board layout
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub w: Option<i64>,
    /// With page:NAME: the slot's height in the board layout
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub h: Option<i64>,
}

impl SaveStep {
    /// The step places its rows on a page (`save page:NAME`) instead of
    /// keeping them as a saved result.
    pub fn places(&self) -> bool {
        self.name
            .as_deref()
            .is_some_and(|name| name.starts_with("page:"))
    }
}

/// `send TEXT`: send text to each session: a running one gets it at its next tool call or prompt (an idle Claude Code session at once, through its inbox), one ended session is resumed with it, and a web chat turn waits for the operator's approval.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SendStep {
    /// The message, or `-` for standard input
    #[schemars(extend("argument_form" = "positional"))]
    pub text: String,
    /// Submit immediately to one exact hosted session before this RFC 3339 instant
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hosted_before: Option<polylogue_model::Timestamp>,
    /// A reference the message is about
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub about: Option<String>,
    /// Files sent with the message
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub attach: Vec<String>,
}

/// `answer VALUE`: answer a hosted question or decide a permission request.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AnswerStep {
    /// Only answer this exact displayed hosted request
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pending: Option<String>,
    /// allow, deny, or the text of an answer
    #[schemars(extend("argument_form" = "positional"))]
    pub value: String,
    /// A reason given with the answer
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// Answer the same tool and input whenever the session asks next
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub standing: bool,
}

/// `interrupt`: stop a session's current turn.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(extend("properties" = {}))]
pub struct InterruptStep {}

/// `resume`: reopen a session where it ran, or with `in` continue its work in a new session of another harness.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ResumeStep {
    /// Continue the work in a new session of this harness (default: reopen the session in its own harness)
    #[serde(rename = "in", default, skip_serializing_if = "Option::is_none")]
    pub harness: Option<String>,
    /// With in: the message to continue from (default the latest)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub at: Option<String>,
    /// The candidate directory, or with in the new session's directory
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cwd: Option<PathBuf>,
    /// With no selection: leave out this session and its continuations
    #[serde(rename = "for", default, skip_serializing_if = "Option::is_none")]
    pub for_session: Option<String>,
    /// With no selection: how many candidates to show at once
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub page_size: Option<std::num::NonZeroU64>,
    /// With no selection: continue from the previous candidate page
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cursor: Option<String>,
    /// With in: interrupt the session once the new one runs
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub stop_source: bool,
    /// Open the harness's own fork of the session: a new session sharing its history
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub fork: bool,
}

#[cfg(test)]
mod tests;
