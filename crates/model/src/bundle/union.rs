//! Assemble one message version in original ordinal order.

use super::{BundleError, Message, ShownBlocks};
use crate::Block;
use std::collections::BTreeMap;

/// Consumes views of one source version. Only supplied ordinals occupy
/// space, and complete coverage never ends the overlap checks.
pub struct BlockUnion {
    header: Message,
    selection: ShownBlocks,
    blocks: BTreeMap<u64, Block>,
}

impl BlockUnion {
    pub fn new(mut message: Message, mut selection: ShownBlocks) -> Result<Self, BundleError> {
        selection.validate(message.blocks.len())?;
        let ordinals = std::mem::take(&mut selection.block_ordinals);
        let blocks = ordinals
            .into_iter()
            .zip(std::mem::take(&mut message.blocks))
            .collect();
        Ok(Self {
            header: message,
            selection,
            blocks,
        })
    }

    pub fn add(&mut self, mut message: Message, selection: ShownBlocks) -> Result<(), BundleError> {
        selection.validate(message.blocks.len())?;
        if selection.source_version != self.selection.source_version {
            return Err(BundleError::SourceVersionMismatch);
        }
        let blocks = std::mem::take(&mut message.blocks);
        if message != self.header || selection.block_count != self.selection.block_count {
            return Err(BundleError::BlockSelectionConflict);
        }
        for (ordinal, block) in selection.block_ordinals.into_iter().zip(blocks) {
            use std::collections::btree_map::Entry;
            match self.blocks.entry(ordinal) {
                Entry::Vacant(slot) => {
                    slot.insert(block);
                }
                Entry::Occupied(slot) if slot.get() != &block => {
                    return Err(BundleError::BlockSelectionConflict);
                }
                Entry::Occupied(_) => {}
            }
        }
        Ok(())
    }

    pub fn finish(mut self) -> Result<(Message, ShownBlocks), BundleError> {
        (self.selection.block_ordinals, self.header.blocks) = self.blocks.into_iter().unzip();
        if self.header.blocks.len() as u64 == self.selection.block_count
            && self
                .header
                .content_hash()
                .map_err(|e| BundleError::CanonicalMessage(e.to_string()))?
                != self.selection.source_version
        {
            return Err(BundleError::SourceVersionMismatch);
        }
        Ok((self.header, self.selection))
    }
}

impl ShownBlocks {
    /// Two observations in a portable reading can name distinct versions.
    pub fn merge(
        &self,
        message: &Message,
        other: &Self,
        other_message: &Message,
    ) -> Result<Option<(Message, Self)>, BundleError> {
        if self.source_version != other.source_version {
            self.validate(message.blocks.len())?;
            other.validate(other_message.blocks.len())?;
            return Ok(None);
        }
        let mut union = BlockUnion::new(message.clone(), self.clone())?;
        union.add(other_message.clone(), other.clone())?;
        union.finish().map(Some)
    }
}
