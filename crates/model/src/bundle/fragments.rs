//! Selected text is a partial source observation, never a shortened stored
//! Message or Block. Import validates the selected bytes and their stated provenance.

use super::StatedSource;
use crate::{BlobHash, Reference, SpanUnit, authored::ImportAttribution};
use serde::{Deserialize, Serialize};

#[derive(
    Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum TextSourceVersion {
    /// The existing complete Message or Document value identity. A fragment
    /// carrying this hash does not verify the complete value.
    ContentHash {
        record: Reference,
        hash: BlobHash,
    },
    ExactRevision {
        reference: Reference,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TextFragmentRange {
    pub start: u64,
    pub end: u64,
    /// A retained length claim; knowing it does not make outside bytes present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_bytes: Option<u64>,
}

#[derive(
    Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(deny_unknown_fields)]
pub struct TextSpanOrigin {
    pub reference: Reference,
    /// Declared UTF-8 coordinates of the original request. For a non-byte
    /// request, the unavailable prefix cannot be verified from a snippet.
    pub start: u64,
    pub end: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TextFragmentSource {
    /// Stated requests covering these bytes. They confer no access permissions.
    pub spans: Vec<TextSpanOrigin>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sources: Vec<StatedSource>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub imports: Vec<ImportAttribution>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TextFragment {
    /// One existing reference-text recipe, including its declared separators.
    pub container: Reference,
    pub source_version: TextSourceVersion,
    pub coverage: TextFragmentRange,
    pub text: String,
    pub text_hash: BlobHash,
    pub provenance: TextFragmentSource,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TextFragmentRecord {
    #[serde(rename = "ref")]
    pub reference: String,
    /// Sender selection/order evidence. Import computes the receiving commit
    /// from its actual source reading; it never trusts this as a local receipt.
    pub commit: u64,
    pub fragment: TextFragment,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum TextFragmentError {
    #[error("text fragment has invalid coverage or a contradictory known total")]
    Coverage,
    #[error("text fragment byte length or selected-text hash does not match")]
    SelectedText,
    #[error("text fragment reference does not name its normalized byte interval")]
    Reference,
    #[error("text fragment version does not identify its containing record")]
    SourceVersion,
    #[error("text fragment has an invalid original-span source")]
    Origin,
    #[error("text fragment stated source is invalid: {0}")]
    StatedSource(String),
}

type Result<T> = std::result::Result<T, TextFragmentError>;

impl TextSourceVersion {
    /// Checks version and container metadata without checking source bytes.
    pub fn validate_container(&self, container: &Reference) -> Result<()> {
        if Reference::parse(&container.to_string()).ok().as_ref() != Some(container) {
            return Err(TextFragmentError::SourceVersion);
        }
        let version_reference = match self {
            Self::ContentHash { record, .. } => record,
            Self::ExactRevision { reference } => reference,
        };
        if Reference::parse(&version_reference.to_string())
            .ok()
            .as_ref()
            != Some(version_reference)
        {
            return Err(TextFragmentError::SourceVersion);
        }
        let valid = match (self, container) {
            (
                Self::ContentHash {
                    record: Reference::Message(version_message),
                    ..
                },
                Reference::Message(message) | Reference::Block { message, .. },
            ) => version_message == message,
            (
                Self::ContentHash {
                    record: Reference::Document(version_document),
                    ..
                },
                Reference::Document(document),
            ) => version_document == document,
            (Self::ExactRevision { reference }, Reference::Annotation(revision)) => {
                revision.revision.is_some() && reference == container
            }
            (
                Self::ExactRevision { reference },
                Reference::Alternate {
                    revision,
                    part: Some(_),
                },
            ) => revision.revision.is_some() && reference == container,
            _ => false,
        };
        if valid {
            Ok(())
        } else {
            Err(TextFragmentError::SourceVersion)
        }
    }
}

impl TextFragmentRecord {
    pub fn validate(&self) -> Result<()> {
        self.fragment.validate()?;
        if self.reference != self.fragment.reference().to_string() {
            return Err(TextFragmentError::Reference);
        }
        Ok(())
    }
}

impl TextFragment {
    /// A staging key for one source domain, version and covered value. The
    /// fragment's sources and a newly learned total do not change this key; it
    /// does not show the complete source content or that a receiving archive
    /// committed it.
    pub fn content_key(&self) -> BlobHash {
        let bytes = serde_json::to_vec(&(
            &self.container,
            &self.source_version,
            self.coverage.start,
            self.coverage.end,
            self.text_hash,
        ))
        .expect("text fragment identity is serializable");
        BlobHash::of(&bytes)
    }

    pub fn reference(&self) -> Reference {
        Reference::Span {
            container: Box::new(self.container.clone()),
            unit: SpanUnit::Bytes,
            start: self.coverage.start,
            end: self.coverage.end,
        }
    }

    pub fn validate(&self) -> Result<()> {
        let coverage = self.coverage;
        if coverage.start > coverage.end
            || coverage
                .total_bytes
                .is_some_and(|total| coverage.end > total)
        {
            return Err(TextFragmentError::Coverage);
        }
        if coverage.end - coverage.start != self.text.len() as u64
            || BlobHash::of(self.text.as_bytes()) != self.text_hash
        {
            return Err(TextFragmentError::SelectedText);
        }
        self.source_version.validate_container(&self.container)?;
        let mut ranges = Vec::with_capacity(self.provenance.spans.len());
        for origin in &self.provenance.spans {
            let Reference::Span {
                container,
                unit,
                start,
                end,
            } = &origin.reference
            else {
                return Err(TextFragmentError::Origin);
            };
            if container.as_ref() != &self.container
                || start > end
                || origin.start > origin.end
                || coverage.total_bytes.is_some_and(|total| origin.end > total)
                || origin.end < coverage.start
                || origin.start > coverage.end
                || *unit == SpanUnit::Bytes && (*start != origin.start || *end != origin.end)
            {
                return Err(TextFragmentError::Origin);
            }
            ranges.push((origin.start, origin.end));
        }
        ranges.sort_unstable();
        let mut covered = coverage.start;
        let mut has_origin = false;
        for (start, end) in ranges {
            if start > covered {
                break;
            }
            if end >= covered {
                has_origin = true;
                covered = covered.max(end.min(coverage.end));
            }
        }
        if !has_origin || covered != coverage.end {
            return Err(TextFragmentError::Origin);
        }
        for source in &self.provenance.sources {
            source
                .validate()
                .map_err(|error| TextFragmentError::StatedSource(error.to_string()))?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
