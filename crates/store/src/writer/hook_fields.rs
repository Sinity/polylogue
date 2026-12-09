//! Stated hook fields are checked independently of message content.
use crate::encoding::PreparedMessage;
use crate::{OptionExt as _, Result, StoreError};
use polylogue_model::{Block, Output, ParsedHookField};
use std::collections::BTreeMap;

pub(super) fn validate(output: &Output, messages: &[PreparedMessage]) -> Result<()> {
    for (row, prepared) in output.messages.iter().zip(messages) {
        let stated = &row.attributes.hook_fields;
        let mut by_block = BTreeMap::<u64, &ParsedHookField>::new();
        let mut by_pointer = BTreeMap::new();
        for field in stated {
            let selected = prepared
                .block_index(field.block)
                .or_invalid("stated hook field names a block its message did not select")?;
            if !matches!(row.message.blocks.get(selected), Some(Block::Text { .. })) {
                return Err(StoreError::invalid(
                    "stated hook field names a block that is not text",
                ));
            }
            if field.start != row.offset || field.end != row.end {
                return Err(StoreError::invalid(
                    "stated hook field span differs from its source record",
                ));
            }
            if field.start >= field.end {
                return Err(StoreError::invalid("stated hook field span is empty"));
            }
            if !valid_hook_pointer(&field.pointer) {
                return Err(StoreError::invalid(
                    "stated hook field pointer is not a hook context index",
                ));
            }
            if let Some(prior) = by_pointer.insert(field.pointer.as_str(), field.block)
                && prior != field.block
            {
                return Err(StoreError::invalid(
                    "stated hook field pointer names two blocks",
                ));
            }
            if let Some(prior) = by_block.insert(field.block, field)
                && prior != field
            {
                return Err(StoreError::invalid(
                    "one block carries two different stated hook fields",
                ));
            }
        }
    }
    for (row, prepared) in output.messages.iter().zip(messages) {
        let injections = &row.attributes.declared_injections;
        if injections.is_empty() {
            continue;
        }
        let selection = prepared.selection();
        for injection in injections {
            injection.validate_for(&row.message.id, &selection)?;
        }
    }
    Ok(())
}

fn valid_hook_pointer(pointer: &str) -> bool {
    let Some(index) = pointer.strip_prefix("/hookAdditionalContext/") else {
        return false;
    };
    index
        .parse::<u64>()
        .is_ok_and(|parsed| parsed.to_string() == index)
}

#[cfg(test)]
mod tests;
