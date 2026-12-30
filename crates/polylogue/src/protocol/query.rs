//! The listing's reply. Result rows follow the columns selected by the query.
use command_surface::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Position {
    pub index_instance: String,
    pub index: u64,
    pub inputs: u64,
    pub authored: u64,
    pub queries: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub search: Option<polylogue_store::read::SearchPosition>,
    /// Opaque change position for feed after:, distinct from the page cursor.
    pub cursor: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ResolvedQuery {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub registration: Option<polylogue_model::saved_queries::Registration>,
    pub context: polylogue_model::context::RunContext,
    #[serde(default)]
    pub times: Vec<query_language::time::ResolvedTime>,
    /// The archive record of the original evaluation, shared by all its pages.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run: Option<polylogue_model::Reference>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub query: Option<polylogue_model::Reference>,
}

pub use polylogue_store::query::execute::Explanation;

/// The query answer's shape is fixed. Row keys follow the declared columns;
/// measure data belongs to the named measure's own result contract. The
/// variants differ by their fields. Whether an answer is empty is its
/// outcome; a row answer also names what it could not finish in
/// `Rows::incomplete`, and that list makes the outcome degraded.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum Answer {
    Rows(Box<Rows>),
    PagedMeasure(PagedMeasure),
    Measure(Measure),
}
/// Labels of the paging calls a listing's answer carries in `next`, each
/// the accepted request with its execution options and another cursor.
pub mod paging {
    pub const NEXT: &str = "next page";
    pub const PREVIOUS: &str = "previous page";
    /// Offered on a page past the first.
    pub const FIRST: &str = "first page";
    /// The same request with `why`, from the first page; or, when `why`
    /// is on, without it.
    pub const EXPLAIN: &str = "explain these rows";
    pub const EXPLAIN_FROM_FIRST: &str = "explain from the first page";
    pub const UNEXPLAIN: &str = "without the explanation";

    /// Whether `label` names a paging call, which a view showing the
    /// listing draws as its own navigation.
    pub fn is_paging(label: &str) -> bool {
        [
            NEXT,
            PREVIOUS,
            FIRST,
            EXPLAIN,
            EXPLAIN_FROM_FIRST,
            UNEXPLAIN,
        ]
        .contains(&label)
    }

    /// The request of the call labelled `label`.
    pub fn call<'a>(
        next: &'a [command_surface::Next],
        label: &str,
    ) -> Option<&'a command_surface::RunnableRequest> {
        next.iter()
            .find(|next| next.label == label)
            .map(|next| &next.request)
    }
}

impl Answer {
    #[cfg(test)]
    pub fn rows(&self) -> Option<&[Map<String, Value>]> {
        match self {
            Self::Rows(answer) => Some(&answer.rows),
            Self::PagedMeasure(_) | Self::Measure(_) => None,
        }
    }

    /// The rows, for callers that only ask row queries.
    pub fn into_rows(self) -> Result<Rows, command_surface::Failure> {
        match self {
            Self::Rows(rows) => Ok(*rows),
            Self::PagedMeasure(PagedMeasure { measure, .. })
            | Self::Measure(Measure { measure, .. }) => Err(crate::protocol::failure(
                polylogue_model::Code::BadRequest,
                format!("the query measures {measure}, where rows were expected"),
            )),
        }
    }

    /// Whether a part of the rows failed; `incomplete` names it.
    pub fn is_incomplete(&self) -> bool {
        matches!(self, Self::Rows(rows) if !rows.incomplete.is_empty())
    }

    /// Whether every part ran and nothing matched, on this page or a later one.
    pub fn is_empty(&self) -> bool {
        matches!(self, Self::Rows(rows)
            if rows.incomplete.is_empty() && rows.rows.is_empty() && rows.next.is_none())
    }

    pub fn next(&self) -> Option<&str> {
        match self {
            Self::Rows(rows) => rows.next.as_deref(),
            Self::PagedMeasure(measure) => measure.next.as_deref(),
            Self::Measure(_) => None,
        }
    }

    pub fn count(&self) -> Option<u64> {
        match self {
            Self::Rows(rows) => rows.count,
            Self::PagedMeasure(measure) => measure.count,
            Self::Measure(_) => None,
        }
    }

    pub fn count_exact(&self) -> Option<bool> {
        match self {
            Self::Rows(rows) => rows.count_exact,
            Self::PagedMeasure(measure) => measure.count_exact,
            Self::Measure(_) => None,
        }
    }

    pub fn set_count_exact(&mut self, exact: Option<bool>) {
        match self {
            Self::Rows(rows) => rows.count_exact = exact,
            Self::PagedMeasure(measure) => measure.count_exact = exact,
            Self::Measure(_) => {}
        }
    }

    pub fn restore_first_page_count(&mut self, observation: Option<(u64, bool)>) {
        let count = observation.map(|(count, _)| count);
        match self {
            Self::Rows(rows) => rows.count = count,
            Self::PagedMeasure(measure) => measure.count = count,
            Self::Measure(_) => {}
        }
        self.set_count_exact(observation.map(|(_, exact)| exact));
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Rows {
    pub read_as: String,
    pub read_position: Position,
    pub unit: String,
    pub shape: polylogue_query::Shape,
    pub columns: Vec<polylogue_query::Column>,
    pub rows: Vec<Map<String, Value>>,
    /// Block that supplied each actual snippet, keyed by zero-based page index.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub hits: BTreeMap<String, polylogue_model::Reference>,
    /// Native row identities in the same order, independent of displayed columns
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub references: Option<Vec<polylogue_model::Reference>>,
    /// Each row's reference as a person reads and types it, in the same order: a session's origin and the shortest start of its native ID that names only it (at least eight characters); any other row's full reference
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub short_references: Option<Vec<String>>,
    pub count: Option<u64>,
    /// Whether the count covered the entire selection when first counted
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub count_exact: Option<bool>,
    /// How many rows of the listing came before this page's first row, counted as the pages were read
    #[serde(default)]
    pub offset: u64,
    /// The cursor of the page before this one: the same request with it reads that page
    #[serde(default)]
    pub previous: Option<String>,
    pub next: Option<String>,
    pub ranked: bool,
    pub notes: Vec<String>,
    pub incomplete: Vec<String>,
    pub resolved: ResolvedQuery,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub definitions: Vec<polylogue_query::Definition>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub unknown: BTreeMap<String, Option<u64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub why: Option<Vec<Explanation>>,
    /// For an empty first page: each top-level condition whose removal alone gives rows, with those rows' count and, for `since:` or `until:`, the nearest bound that matches
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub emptied_by: Vec<polylogue_store::query::execute::Relaxation>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PagedMeasure {
    pub offset: u64,
    pub measure: String,
    pub data: Value,
    pub read_position: Position,
    pub resolved: ResolvedQuery,
    #[serde(deserialize_with = "Option::deserialize")]
    #[schemars(required, schema_with = "Option::<u64>::json_schema")]
    pub count: Option<u64>,
    /// Whether the count covered the entire selection when first counted
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub count_exact: Option<bool>,
    #[serde(deserialize_with = "Option::deserialize")]
    #[schemars(required, schema_with = "Option::<String>::json_schema")]
    pub next: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Measure {
    pub measure: String,
    pub data: Value,
    pub read_position: Position,
    pub resolved: ResolvedQuery,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Sql {
    /// One SQL statement
    #[schemars(extend("argument_form" = "positional"))]
    pub statement: String,
}
/// SQL determines the columns while the wire always carries a list of rows.
pub type SqlRows = Vec<Map<String, Value>>;
