//! The shared query language bound to Polylogue's units and fields. A
//! read is a query, the columns it shows and the format it is printed in.
//! Parsing and binding produce a typed Plan. Store alone lowers and executes it.

pub mod asked;
pub mod ast;
pub mod bound;
pub mod catalog;
pub mod compile;
pub mod defaults;
pub mod fields;
pub mod filter;
pub mod money;
pub mod nested;
pub mod parse;
pub mod plan;
pub mod predicate;
mod reads;
mod sample;
pub mod search;
pub mod selection;
pub mod time;
pub mod transform_spans;
pub mod units;

pub use compile::{
    Bindings, ColKind, Column, ColumnReference, Definition, Definitions, Options, SavedQuery,
    SavedQueryBody, SavedResultSource, Shape, compile,
};
pub use parse::parse;
pub use time::Clock;

use serde::Serialize;

#[derive(Debug, Clone, PartialEq, thiserror::Error, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum QueryError {
    #[error("{diagnostic}")]
    Language {
        error: Box<query_language::Error>,
        diagnostic: String,
    },
    #[error("unknown field {field:?} at position {position}{}", hint(.similar))]
    UnknownField {
        field: String,
        unit: String,
        position: usize,
        /// Known fields with similar names.
        similar: Vec<String>,
        suggestion: Option<String>,
    },
    /// A value the field cannot take: a closed set, or a malformed number,
    /// time, duration or amount.
    #[error("{message}")]
    BadValue {
        field: String,
        value: String,
        position: usize,
        message: String,
    },
    #[error("{message}")]
    Invalid { message: String, position: usize },
    /// A stored execution was bound to declarations that have since changed
    /// meaning; the query must be run again.
    #[error("{reason}")]
    StaleCursor { reason: String },
    /// Valid, but the part it needs is not built yet.
    #[error("{what} is not built yet")]
    NotBuilt { what: String },
    /// The query starts with the bare name of a unit the design gives and
    /// this build lacks; quoted, the word is searched for.
    #[error(
        "the unit {unit} is not built yet; docs/{page} designs it. Units here: {}. \
         To search for the word, quote it: \"{unit}\"",
        units::Unit::all().map(units::Unit::name).collect::<Vec<_>>().join(", ")
    )]
    UnbuiltUnit { unit: String, page: String },
    #[error("{reason}")]
    Unavailable { reason: String },
    /// A thing the line names does not exist for this caller.
    #[error("{message}")]
    NotFound { message: String },
    #[error("{what} is ambiguous: {}", .candidates.join(", "))]
    Ambiguous {
        what: String,
        candidates: Vec<String>,
    },
}

fn hint(similar: &[String]) -> String {
    match similar {
        [] => String::new(),
        [one] => format!("; did you mean {one:?}?"),
        many => format!(
            "; did you mean one of {}?",
            many.iter()
                .map(|c| format!("{c:?}"))
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

impl QueryError {
    /// This error, found while binding the body of the saved query `name`
    /// whose text is `text`, as the caller sees it: the position the
    /// caller wrote `query:NAME` at, and a message naming where in the
    /// saved text it was found.
    pub fn inside_saved(self, name: &str, text: &str, position: usize) -> Self {
        let within = |at: usize, message: &str| {
            format!("in query:{name} at position {at} of its text {text:?}: {message}")
        };
        match self {
            Self::Invalid {
                message,
                position: at,
            } => Self::Invalid {
                message: within(at, &message),
                position,
            },
            Self::BadValue {
                field,
                value,
                position: at,
                message,
            } => Self::BadValue {
                field,
                value,
                message: within(at, &message),
                position,
            },
            // A saved body names only fields the catalog had when it was
            // saved; the caller's position is the one to show.
            Self::UnknownField {
                field,
                unit,
                similar,
                ..
            } => Self::UnknownField {
                field,
                unit,
                position,
                similar,
                suggestion: None,
            },
            Self::Language { error, diagnostic } => Self::Language {
                error,
                diagnostic: format!("in query:{name}: {diagnostic}"),
            },
            other => other,
        }
    }

    pub fn invalid(message: impl Into<String>) -> Self {
        Self::Invalid {
            message: message.into(),
            position: 0,
        }
    }

    pub fn language(mut error: query_language::Error, source: &str) -> Self {
        if error.kind == query_language::ErrorKind::BadValue
            && error.message.to_ascii_lowercase().starts_with("`origin`")
        {
            let value = source
                .get(error.position..)
                .unwrap_or_default()
                .trim_start_matches(['\"', '\''])
                .split(|c: char| c.is_whitespace() || matches!(c, '\"' | '\'' | ',' | ')'))
                .next()
                .unwrap_or_default();
            let listed = error.candidates.join(", ");
            let nearest =
                query_language::parse::closest(value, error.candidates.iter().map(String::as_str));
            // A typing mistake first, then the family the word begins
            // (`gemini` → gemini-cli, gemini-app), then the declared order.
            let typed = value.to_lowercase();
            error.candidates.sort_by_key(|name| {
                match nearest.iter().position(|near| near == name) {
                    Some(at) => (0, at),
                    None if !typed.is_empty() && name.to_lowercase().starts_with(&typed) => (1, 0),
                    None => (2, 0),
                }
            });
            error.message = error.message.replace(&listed, &error.candidates.join(", "));
        }
        if error.kind == query_language::ErrorKind::UnknownField
            && let Some((message, _)) = error.message.split_once("; fields: ")
        {
            error.message = message.to_owned();
        }
        let diagnostic = error.diagnostic(source);
        Self::Language {
            error: Box::new(error),
            diagnostic,
        }
    }

    /// The stable machine name of the error, as surfaces report it.
    pub fn kind(&self) -> polylogue_model::Code {
        use polylogue_model::Code;
        match self {
            QueryError::Language { error, .. } => error.kind.into(),
            QueryError::Invalid { .. } => Code::InvalidQuery,
            QueryError::StaleCursor { .. } => Code::StaleCursor,
            QueryError::UnknownField { .. } => Code::UnknownField,
            QueryError::BadValue { .. } => Code::BadValue,
            QueryError::NotBuilt { .. } | QueryError::UnbuiltUnit { .. } => Code::NotBuilt,
            QueryError::Unavailable { .. } => Code::NotYetAvailable,
            QueryError::NotFound { .. } => Code::NotFound,
            QueryError::Ambiguous { .. } => Code::Ambiguous,
        }
    }

    /// Structured diagnostics preserve the shared language fields at the
    /// transport boundary instead of hiding them inside an enum wrapper. Other
    /// errors are described by `kind()` and their message alone.
    pub fn detail(&self) -> Option<serde_json::Value> {
        match self {
            Self::Language { error, diagnostic } => {
                let mut value = serde_json::to_value(error).ok()?;
                value["diagnostic"] = serde_json::Value::String(diagnostic.clone());
                Some(value)
            }
            _ => None,
        }
    }

    /// The corrected query that runs as given, when one could be formed.
    pub fn suggestion(&self) -> Option<&str> {
        match self {
            QueryError::Language { error, .. } => error.suggestion.as_deref(),
            QueryError::UnknownField { suggestion, .. } => suggestion.as_deref(),
            _ => None,
        }
    }
}

pub use query_language::format::quote as quoted;
