//! What a message's row and block rows hold when the statement a parse
//! step makes of it is the only one: the columns its value decides and each
//! block's columns. They are a function of the step alone, so the thread
//! that prepares a step computes them and the index writer only inserts
//! them; a message some other statement also names is composed from all of
//! them instead ([`super::session_rows`]).

use super::session_rows::{self, BlockFacts, CallFacts, ResultOutcome, text_words};
use crate::Result;
use polylogue_model::{Block, FinishState, Route, Timestamp};
use rusqlite::types::Value;
use std::sync::Arc;

/// The rows of a step's messages, each as its own statement shows it.
#[derive(Debug, Clone, PartialEq)]
pub struct MessageRows {
    /// The route the step's input came by, which decides whether an open
    /// message is in progress.
    pub(in crate::writer) route: Route,
    pub(in crate::writer) price_hash: Arc<str>,
    /// By the message's place in the step's output; none for a message its
    /// own statement cannot show alone (one holding some of its version's
    /// blocks shows the blocks other statements of the version hold).
    pub(in crate::writer) messages: Vec<Option<MessageRow>>,
}

/// One message as its own statement shows it.
#[derive(Debug, Clone, PartialEq)]
pub(in crate::writer) struct MessageRow {
    pub parent: Option<String>,
    pub at: Option<i64>,
    pub in_progress: bool,
    /// The columns its value decides ([`session_rows::VALUE_COLUMNS`]).
    pub values: Vec<Value>,
    pub blocks: Vec<BlockRow>,
}

/// One block as its message's statement shows it.
#[derive(Debug, Clone, PartialEq)]
pub(in crate::writer) struct BlockRow {
    pub facts: BlockFacts,
    pub text: Option<[u8; 32]>,
    pub call: Option<CallFacts>,
    /// For a tool result, what it says of its call's outcome.
    pub result: Option<Option<ResultOutcome>>,
}

/// The rows of each message of `part` as its own statement shows it.
pub(in crate::writer) fn of_part(
    part: &super::ParsePart,
    route: Route,
    prices: &crate::archive::Prices,
) -> Result<MessageRows> {
    let mut messages = Vec::with_capacity(part.output.messages.len());
    for (index, row) in part.output.messages.iter().enumerate() {
        let prepared = &part.prepared.messages[index];
        if !prepared.has_all_blocks() {
            messages.push(None);
            continue;
        }
        let decoded;
        let decoded_texts;
        let (message, texts) = if !row.attributes.stored_fields.is_empty() {
            // Values left in source bytes are encoded as references. Use
            // those stored values when they supply fields for shown rows.
            let (mut value, _) = part
                .prepared
                .content
                .with_piece(prepared.content, |bytes| {
                    crate::encoding::read_message_content(bytes, true)
                })?;
            for (block, stated) in value.blocks.iter_mut().zip(&row.message.blocks) {
                if let Some(text) = crate::encoding::block_text(stated) {
                    crate::encoding::restore_text(block, text.to_owned());
                }
            }
            decoded = value;
            decoded_texts = crate::encoding::text_hashes(&decoded.blocks);
            (&decoded, &decoded_texts)
        } else {
            (&row.message, &prepared.texts)
        };
        if prepared.pieces.len() != message.blocks.len() {
            messages.push(None);
            continue;
        }
        let blocks = message
            .blocks
            .iter()
            .zip(texts.iter().copied())
            .map(|(block, text)| BlockRow {
                facts: session_rows::block_facts(block),
                text,
                call: session_rows::call_facts(block),
                result: matches!(block, Block::ToolResult { .. }).then(|| ResultOutcome::of(block)),
            })
            .collect();
        messages.push(Some(MessageRow {
            parent: row.message.parent.as_ref().map(ToString::to_string),
            at: message.at.map(Timestamp::unix_ms),
            in_progress: FinishState::of(&row.message, row.route(route)) == FinishState::InProgress,
            values: session_rows::value_columns(
                message,
                prepared.time.clone(),
                text_words(message),
                &prices.catalog,
            ),
            blocks,
        }));
    }
    Ok(MessageRows {
        route,
        price_hash: Arc::clone(&prices.hash),
        messages,
    })
}

/// Computes the message rows of the parts of `batch` that have none yet.
/// It runs on the thread that hands the batch to the writer, once the
/// batch's rows are prepared and its attachment references settled; a part
/// left without them gets them on the writer.
pub(in crate::writer) fn prepare(
    batch: &mut super::Batch,
    prices: &crate::archive::Prices,
) -> Result<()> {
    let route = batch.input.route;
    for part in &mut batch.parse {
        if part
            .message_rows
            .as_ref()
            .is_none_or(|rows| rows.price_hash != prices.hash)
            && part.prepared.released
            && !part.output.messages.is_empty()
        {
            part.message_rows = Some(Arc::new(of_part(part, route, prices)?));
        }
    }
    Ok(())
}
