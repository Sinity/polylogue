//! Stated attachments, carried separately from a message's source value.
//!
//! A candidate describes stated bytes and their original sources. Receiving
//! archives establish availability through their own validated import members.

use crate::BlobHash;
use serde::{Deserialize, Serialize};

/// Original import namespace qualified by its actual source input and chain.
/// This is portable provenance, not receiving-archive membership authority.
#[derive(
    Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(deny_unknown_fields)]
pub struct AttachmentNamespace {
    pub input: String,
    pub chain: i64,
    pub import_id: String,
}
impl AttachmentNamespace {
    /// A namespace needs a non-empty input, a positive chain and a non-empty import id.
    fn has_all_coordinates(&self) -> bool {
        !self.input.is_empty() && self.chain > 0 && !self.import_id.is_empty()
    }
}

/// One attachment slot in the complete source message. Sparse projections keep
/// the original block ordinal instead of renumbering the blocks they carry.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AttachmentBinding {
    pub source_version: BlobHash,
    /// Retained even when candidate bytes are unknown. Several namespaces may
    /// describe the same source slot without merging their claims.
    pub namespace: AttachmentNamespace,
    /// Actual context of this export. A receiver retains it as a declaration,
    /// independently of its own validated receiving members.
    pub exported_from: AttachmentNamespace,
    /// Supplied prior export declarations, preserved in their original order.
    /// Export never manufactures or appends a context history.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub prior_exports: Vec<AttachmentNamespace>,
    pub block: u64,
    pub attachment: u64,
    pub source_id: String,
    /// No candidates means unknown bytes. Multiple candidates remain ambiguous.
    pub candidates: Vec<AttachmentCandidate>,
}

/// A complete content hash can span several stored extents. Original source
/// claims remain distinct even when candidate hashes happen to agree.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AttachmentCandidate {
    pub hash: BlobHash,
    pub size: u64,
    pub sources: Vec<StatedAttachmentSource>,
}

/// Historical provenance supplied by the exporting archive. These fields never
/// grant access to a receiving archive's inputs, chains, or import namespaces.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StatedAttachmentSource {
    /// Unknown historical provenance stays unknown; ingress never substitutes
    /// the receiving namespace for an original source claim.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub namespace: Option<AttachmentNamespace>,
    pub input: String,
    pub chain: i64,
    pub source_version: String,
    pub members: Vec<String>,
    pub names: Vec<String>,
    pub media_types: Vec<String>,
    pub declared_sizes: Vec<u64>,
}

impl AttachmentBinding {
    /// Checks structure only. Only ingress holding the bytes and a receiving
    /// member can confirm a candidate or show it is available here.
    pub fn validate(&self) -> Result<(), crate::bundle::BundleError> {
        use crate::bundle::BundleError;
        if self.source_id.is_empty()
            || !self.namespace.has_all_coordinates()
            || !self.exported_from.has_all_coordinates()
            || self
                .prior_exports
                .iter()
                .any(|namespace| !namespace.has_all_coordinates())
        {
            return Err(BundleError::InvalidAttachmentBinding);
        }
        for candidate in &self.candidates {
            for source in &candidate.sources {
                if source.input.is_empty()
                    || source.chain <= 0
                    || source.source_version.is_empty()
                    || source
                        .namespace
                        .as_ref()
                        .is_some_and(|namespace| !namespace.has_all_coordinates())
                {
                    return Err(BundleError::InvalidAttachmentBinding);
                }
            }
        }
        Ok(())
    }
}

pub(crate) fn validate_record(
    record: &crate::bundle::MessageRecord,
) -> Result<(), crate::bundle::BundleError> {
    use crate::bundle::BundleError;
    let mut seen = std::collections::HashSet::new();
    for binding in &record.bindings {
        binding.validate()?;
        if binding.source_version != record.source_version || !seen.insert(binding) {
            return Err(BundleError::InvalidAttachmentBinding);
        }
        let (Ok(position), Ok(index)) = (
            record.block_ordinals.binary_search(&binding.block),
            usize::try_from(binding.attachment),
        ) else {
            return Err(BundleError::InvalidAttachmentBinding);
        };
        // A body the source names by its hash can be absent, so the evidence
        // for a file of the same ID may stand beside the name.
        let attachment = record
            .message
            .blocks
            .get(position)
            .ok_or(BundleError::InvalidAttachmentBinding)?
            .attachments()
            .get(index)
            .ok_or(BundleError::InvalidAttachmentBinding)?;
        if attachment.source_id.as_deref() != Some(binding.source_id.as_str()) {
            return Err(BundleError::InvalidAttachmentBinding);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
