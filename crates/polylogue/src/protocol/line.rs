//! One line: a selection and the verbs that act on its rows, and its answer.
//! The `rows` operation carries it on every surface.
use crate::commands::ToolAccess;
use command_surface::JsonSchema;
use polylogue_model::user::{AssertQueryOutcome, UserOutcome};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::num::NonZeroU64;

/// One line: a selection and the verbs that act on its rows, in order.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Rows {
    /// One query or reference: the text inside the quotes on the command line
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selection: Option<String>,
    /// References a person named one by one (row numbers, standard input, the picker's choice); used instead of a selection and needing no `all`
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    #[schemars(extend("unlisted" = true))]
    pub references: Vec<String>,
    /// The verbs, in order; none lists the rows
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub steps: Vec<Step>,
    /// Act on every row a query matches
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub all: bool,
    /// Resolve and count the rows; each step says what it would do; nothing is written or sent
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub dry_run: bool,
    /// Say how the line is read and what each step would do; run nothing
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub explain: bool,
    /// Rows per page of the listing
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub page_size: Option<NonZeroU64>,
    /// Columns of the listing
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub fields: Vec<String>,
    /// Say why rows matched
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub why: bool,
    /// Return when rows match or this long passes (`30m`)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wait: Option<String>,
    /// Positions in the accepted population of a line with effects before or after pick.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(extend("unlisted" = true))]
    pub picked: Option<Picked>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Picked {
    pub line: String,
    pub ordinals: Vec<usize>,
}

/// A single occurrence on the ordered line stream. Only these fields enter
/// the terminal's temporary file, never the complete projected record.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Candidate {
    pub ordinal: usize,
    pub reference: String,
    pub hit: Option<String>,
    pub title: String,
    pub first_prompt: String,
    pub repository: String,
    pub description: String,
}

impl Candidate {
    pub fn from_row(
        ordinal: usize,
        reference: &polylogue_model::Reference,
        hit: Option<&polylogue_model::Reference>,
        cells: &serde_json::Map<String, Value>,
    ) -> Self {
        let text = |name: &str| {
            cells
                .get(name)
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned()
        };
        Self {
            ordinal,
            reference: reference.to_string(),
            hit: hit.map(ToString::to_string),
            title: text("title"),
            first_prompt: text("first_prompt"),
            repository: text("repo"),
            description: match (
                reference,
                cells.get("description"),
                cells.get("last_active"),
            ) {
                (polylogue_model::Reference::Session(_), None, Some(_)) => {
                    let mut session =
                        polylogue_render::results::conversation::Conversation::from_row(cells);
                    // The picker carries the repository in a separate field.
                    if session.project == cells.get("repo").and_then(Value::as_str) {
                        session.project = None;
                    }
                    let context = session.context();
                    match (session.activity, context.is_empty()) {
                        (Some(at), true) => format!("Last active {at}"),
                        (None, true) => "Last activity unknown".into(),
                        (activity, false) => format!(
                            "{} · {context}",
                            activity.and_then(|at| at.get(..10)).unwrap_or("undated")
                        ),
                    }
                }
                _ => text("description"),
            },
        }
    }

    pub fn resume(ordinal: usize, session: &crate::resume::ResumableSession) -> Self {
        Self {
            ordinal,
            reference: format!("session:{}", session.session.id),
            hit: None,
            title: session.session.title.clone().unwrap_or_default(),
            first_prompt: String::new(),
            repository: String::new(),
            description: session.reasons.join("; "),
        }
    }
}

pub use super::verbs::Step;

impl Rows {
    /// Resolve the saved query on the daemon, including authored overrides.
    pub(crate) fn recent(limit: u64) -> Self {
        Self {
            selection: Some("query:recent".into()),
            page_size: NonZeroU64::new(limit),
            ..Self::default()
        }
    }

    pub(crate) fn selects_attachment(&self) -> bool {
        let single = match self.references.as_slice() {
            [r] => Some(r.as_str()),
            _ => None,
        };
        super::selects_attachment(self.selection.as_deref(), single)
    }

    /// Candidate discovery does not resume a session. Keep it out of
    /// the authored line journal even though a selected resume is an act.
    pub(crate) fn resume_listing(&self) -> bool {
        self.selection.is_none()
            && self.references.is_empty()
            && matches!(self.steps.as_slice(),
                [Step::Resume(step)] | [Step::Resume(step), Step::Pick(_)] if step.harness.is_none())
    }

    /// The highest step's access; a line without steps reads.
    pub fn access(&self) -> ToolAccess {
        if self.resume_listing() {
            return ToolAccess::Read;
        }
        self.steps
            .iter()
            .map(Step::access)
            .max()
            .unwrap_or(ToolAccess::Read)
    }
}

/// What a line answers: the listing, the reports of its steps, or how it is read.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", content = "reply", rename_all = "snake_case")]
pub enum LineAnswer {
    Listing(Box<super::query::Answer>),
    Discovery(Box<Discovery>),
    Steps(StepsAnswer),
    Explained(LineExplanation),
}

/// Extra routes to evidence alongside a plain text listing. Only content
/// supplies rows, ordinals, cursors and the recorded query population.
#[derive(Debug, Default, Clone, Serialize, Deserialize, JsonSchema)]
pub struct Discovery {
    pub titles: Vec<Match>,
    pub authored: Vec<Match>,
    pub more: Vec<String>,
    pub missing: Vec<String>,
    pub content: Option<Box<super::query::Answer>>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct Match {
    pub reference: polylogue_model::Reference,
    pub label: String,
    pub about: Option<String>,
}

/// The rows a line resolved and what each step did with them.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StepsAnswer<U = command_surface::RunnableRequest> {
    pub resolved: Option<ResolvedRows>,
    pub steps: Vec<command_surface::StepReport<StepAnswer, U>>,
}

/// The rows the line acted on, resolved once.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ResolvedRows {
    /// The selection's query text, when it is a query
    pub query: Option<String>,
    pub count: u64,
    /// The rows were named one by one rather than matched by a query
    pub named: bool,
    /// The first rows' references, at most twenty
    pub first: Vec<String>,
}

/// One step's request and what came of it, in the shared step vocabulary.
pub type StepReport = command_surface::StepReport<StepAnswer, command_surface::RunnableRequest>;
pub type StepOutcome = command_surface::StepOutcome<StepAnswer, command_surface::RunnableRequest>;

/// A finished step's reply.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", content = "reply", rename_all = "snake_case")]
pub enum StepAnswer {
    Read(Box<polylogue_model::read::ReadPage>),
    /// One checked range of an attachment's bytes.
    Attachment(Box<BytePage>),
    /// The read's records were delivered before the next step began.
    Streamed(Box<polylogue_model::read::ReadFooter>),
    /// The follow's events were delivered through these final marks.
    Followed(Box<super::follow::Marks>),
    Brief(Box<crate::brief::BriefReply>),
    Wrote(UserOutcome),
    Annotated {
        outcome: Option<UserOutcome>,
        accepted: Vec<usize>,
        refused: Vec<LineRefusal>,
    },
    WroteEach(AssertQueryOutcome),
    Sheet(Box<Sheet>),
    Revised(polylogue_model::user::ReviseOutcome),
    Saved(SaveReport),
    Sent(super::acts::SendReport),
    /// What `answer`, `interrupt` and `resume --in` did to each session.
    Acted(Vec<super::acts::ActReply>),
    Resume(Box<super::resume::Answer>),
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LineRefusal {
    pub line: usize,
    pub reason: String,
}

/// The rows its caller has not answered yet, with what answering takes.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct Sheet {
    pub fields: Vec<SheetField>,
    pub rows: Vec<SheetRow>,
    /// Rows of the selection, or of the asked part, still without an answer,
    /// these included.
    pub left: usize,
    pub selected: usize,
    /// What the rows hold.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reading: Option<Box<polylogue_model::read::ReadPage>>,
}
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct SheetField {
    pub name: String,
    pub instruction: String,
    /// What an answer looks like.
    pub takes: String,
    /// An answer has to link what it rests on.
    pub evidence: bool,
}
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct SheetRow {
    pub target: String,
    /// The fields still without an answer.
    pub fields: Vec<String>,
    /// What others answered, when asked for.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub answers: Vec<OtherAnswer>,
}
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct OtherAnswer {
    pub field: String,
    pub author: String,
    pub value: Value,
}

pub use polylogue_model::user::SaveReport;

/// A range of an attachment's bytes.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct BytePage {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub descriptor: Option<polylogue_store::assets::AttachmentResolution>,
    /// Receiving member input; inline bytes belong to the selected source slot.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input: Option<String>,
    pub blob: polylogue_model::BlobHash,
    pub size: u64,
    pub offset: u64,
    pub content_base64: String,
    pub next: Option<String>,
}

/// The attachment range a line's first step answered with.
#[cfg(test)]
pub(crate) fn attachment_page(answer: &Value) -> BytePage {
    let line: LineAnswer = serde_json::from_value(answer.clone()).expect("a line answer");
    let LineAnswer::Steps(steps) = line else {
        panic!("not a step answer: {answer}");
    };
    match steps.steps.into_iter().next().map(|step| step.outcome) {
        Some(StepOutcome::Done {
            reply: StepAnswer::Attachment(page),
            ..
        }) => *page,
        _ => panic!("no attachment range: {answer}"),
    }
}

/// How a line is read, without running it.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LineExplanation {
    pub form: SelectionForm,
    /// The saved query a selection of one plain word names, which the line runs as `query:NAME`
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub saved_query: Option<String>,
    /// The selection query's plan
    pub plan: Option<Value>,
    pub steps: Vec<StepExplanation>,
    /// For each session the line names, how far each step has it: which one
    /// keeps new text from being read, found or listed
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sessions: Vec<polylogue_store::read::SessionSteps>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StepExplanation {
    pub verb: String,
    pub would: String,
    pub access: ToolAccess,
}

polylogue_model::stored_names! {
    /// What the selection is.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum SelectionForm {
        None => "none",
        Query => "query",
        Reference => "reference",
        References => "references",
        SavedResult => "saved_result",
    }
}
