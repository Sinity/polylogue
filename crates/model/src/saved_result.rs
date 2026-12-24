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

/// Where a table came from that a program outside Polylogue made.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Origin {
    pub program: Program,
    /// What the program read: saved results, queries or runs of them.
    pub inputs: Vec<crate::Reference>,
}

/// A program named by its content.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Program {
    pub name: String,
    /// BLAKE3 of the program's file, 64 hex digits.
    pub blake3: String,
}

impl std::str::FromStr for Program {
    type Err = String;
    /// `NAME@HASH`.
    fn from_str(text: &str) -> Result<Self, String> {
        text.rsplit_once('@')
            .filter(|(name, hash)| {
                !name.is_empty()
                    && hash.len() == 64
                    && hash
                        .bytes()
                        .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
            })
            .map(|(name, hash)| Self {
                name: name.to_owned(),
                blake3: hash.to_owned(),
            })
            .ok_or_else(|| format!("{text:?} is not NAME@BLAKE3, the hash as b3sum prints it"))
    }
}
