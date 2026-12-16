//! Output declarations that the kept-result producer stores with a result.
use query_language::catalog::OutputSchema;
use serde::{Deserialize, Serialize};

/// The declared shape of a saved result's rows and, when it has them, its matches.
/// A part without a declaration reads with the types of its physical columns.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OutputMetadata {
    /// The bound question, never reconstructed from today's definition of a saved name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub question: Option<crate::BlobHash>,
    pub rows: Option<OutputSchema>,
    pub matches: Option<OutputSchema>,
}
impl OutputMetadata {
    pub fn captured(rows: OutputSchema, matches: Option<OutputSchema>) -> Self {
        Self {
            question: None,
            rows: Some(rows),
            matches,
        }
    }
}
