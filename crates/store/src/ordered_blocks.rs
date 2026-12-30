//! Stored blocks decoded with their text: one block, a message's blocks, or
//! a session's text, thinking and tool-result blocks in session order. A
//! block's body and structured value are a piece of its message's stored
//! content ([`crate::content`]); its text is in `text`.
use crate::content::{ContentPiece, ContentRange, Reader};
use crate::encoding::restore_text;
use crate::row::{Row as _, Rows as _, row};
use crate::{ConnExt as _, Result, StoreError};
use polylogue_model::Block;
use rusqlite::Connection;
use std::ops::ControlFlow;

macro_rules! block_rows {
    ($source:literal, $filter:literal) => {
        concat!(
            "SELECT b.content_group,b.content_start,b.content_length,b.data_length,
            t.group_id,t.start,t.length FROM ",
            $source,
            " LEFT JOIN text t ON t.id=b.text_id WHERE ",
            $filter
        )
    };
}

row! {
    struct BlockRow {
        content_group: i64,
        content_start: i64,
        content_length: i64,
        data_length: Option<i64>,
        group_id: Option<i64>,
        start: Option<i64>,
        length: Option<i64>,
    }
    statements {
        const SESSION_TEXT = block_rows!("message m JOIN block b ON b.message_pk=m.pk",
            "m.session_pk=?1 AND m.duplicate_of IS NULL AND b.kind IN ('text','thinking','tool_result')
             ORDER BY m.session_order,m.id,b.position");
        const ONE = block_rows!("block b", "b.pk=?1");
        const MESSAGE = block_rows!("block b", "b.message_pk=?1 ORDER BY b.position");
    }
}

#[cfg(test)]
pub(crate) fn declared_rows(check: &mut crate::row::Check<'_>) {
    check.row::<BlockRow>();
}

/// Rows at an original block ordinal. Bind its decimal text as parameter 2
/// and its signed integer, if it fits SQLite's range, as parameter 3.
/// Complete messages use the existing position index. Only blocks whose
/// original position differs from their stored position need another index.
/// Older rows can state a position that already matches, so the two queries
/// distinguish equal and different positions without rewriting those rows.
macro_rules! block_ids_at_source_position {
    ($message:literal) => {
        concat!(
            "SELECT pk FROM block WHERE message_pk=",
            $message,
            " AND position=?3 AND (source_position IS NULL OR source_position=?2)
             UNION ALL
             SELECT pk FROM block WHERE message_pk=",
            $message,
            " AND source_position=?2 AND source_position IS NOT CAST(position AS TEXT)"
        )
    };
}
pub(crate) use block_ids_at_source_position;

/// A preview quotes prose only, never thinking, tool arguments or results.
pub(crate) fn prose(
    conn: &Connection,
    message: i64,
    ordinal: Option<u64>,
) -> Result<Option<String>> {
    let found: Option<i64> = match ordinal {
        None => conn.scalar_optional(
            "SELECT pk FROM block WHERE message_pk=?1 AND kind='text' ORDER BY position LIMIT 1",
            [message],
        )?,
        Some(n) => conn.scalar_optional(
            concat!(
                "SELECT pk FROM block WHERE kind='text' AND pk IN (",
                block_ids_at_source_position!("?1"),
                ")"
            ),
            rusqlite::params![message, n.to_string(), i64::try_from(n).ok()],
        )?,
    };
    match found.map(|pk| one(conn, pk)).transpose()? {
        Some(Block::Text { text }) => Ok(Some(text)),
        None => Ok(None),
        _ => Err(StoreError::stored_data(
            "prose block has a different stored kind",
        )),
    }
}

/// A cited block keeps its original coordinate and source count. Do not
/// decode unrelated bodies, including structured tool results.
pub(crate) fn selected_block(
    conn: &Connection,
    pk: i64,
    version: &[u8],
    original_blocks: Option<&str>,
    n: u64,
    reader: &mut Reader,
) -> Result<(Option<Block>, polylogue_model::bundle::ShownBlocks)> {
    let block_count = match original_blocks {
        Some(count) => crate::encoding::source_ordinal(count)?,
        None => conn.query_row(
            "SELECT coalesce(max(position)+1,0) FROM block WHERE message_pk=?1",
            [pk],
            |row| row.get::<_, u64>(0),
        )?,
    };
    let found: Option<i64> = conn.scalar_optional(
        concat!(
            "SELECT pk FROM block WHERE pk IN (",
            block_ids_at_source_position!("?1"),
            ")"
        ),
        rusqlite::params![pk, n.to_string(), i64::try_from(n).ok()],
    )?;
    let block = found
        .map(|block| decode(conn, reader, conn.one(&BlockRow::ONE, [block])?, true))
        .transpose()?;
    let selection = polylogue_model::bundle::ShownBlocks {
        source_version: crate::encoding::source_version(version)?,
        block_count,
        block_ordinals: block.iter().map(|_| n).collect(),
    };
    selection.validate(usize::from(block.is_some()))?;
    Ok((block, selection))
}

/// The ordinals are the blocks' own positions. Only a partial occurrence
/// needs an extra read to recover where its holes and source count were.
pub(crate) fn selection(
    conn: &Connection,
    message: i64,
    version: &[u8],
    original_blocks: Option<&str>,
    stored_blocks: usize,
    visible: bool,
) -> Result<polylogue_model::bundle::ShownBlocks> {
    let source_version = crate::encoding::source_version(version)?;
    let block_count = original_blocks
        .map(crate::encoding::source_ordinal)
        .transpose()?
        .unwrap_or(stored_blocks as u64);
    let ordinals = match (visible, original_blocks) {
        (false, _) => Vec::new(),
        (true, None) => (0..block_count).collect(),
        (true, Some(_)) => conn
            .prepare_cached(
                "SELECT coalesce(source_position, CAST(position AS TEXT)) FROM block
             WHERE message_pk=?1 ORDER BY position",
            )?
            .query_map([message], |row| row.get::<_, String>(0))?
            .map(|value| crate::encoding::source_ordinal(&value?))
            .collect::<Result<_>>()?,
    };
    let selection = polylogue_model::bundle::ShownBlocks {
        source_version,
        block_count,
        block_ordinals: ordinals,
    };
    if visible {
        selection.validate(stored_blocks)?;
    }
    Ok(selection)
}

/// Visits the text, thinking and tool-result blocks of `session`'s messages
/// in session order, duplicate messages left out, until `visit` breaks.
pub(crate) fn visit_text(
    connection: &Connection,
    session: i64,
    mut visit: impl FnMut(Block) -> Result<ControlFlow<()>>,
) -> Result<()> {
    let mut reader = Reader::default();
    // The caller's `visit` decided whether to stop; it needs no report back.
    let _flow = connection.each(&BlockRow::SESSION_TEXT, [session], |row| {
        visit(decode(connection, &mut reader, row, false)?)
    })?;
    Ok(())
}

/// One block, decoded with its text and without its structured value.
pub(crate) fn one(connection: &Connection, block: i64) -> Result<Block> {
    one_with(connection, block, false)
}

/// One block, decoded with its text; with its structured value when `data`.
pub(crate) fn one_with(connection: &Connection, block: i64, data: bool) -> Result<Block> {
    let row = connection.one(&BlockRow::ONE, [block])?;
    decode(connection, &mut Reader::default(), row, data)
}

/// A message's blocks in order; without `structured`, tool results lack
/// their structured data, which is then neither read nor decoded.
pub(crate) fn of_message(
    connection: &Connection,
    message_pk: i64,
    structured: bool,
) -> Result<Vec<Block>> {
    message(connection, message_pk, structured, &mut Reader::default())
}

pub(crate) fn message(
    connection: &Connection,
    message_pk: i64,
    structured: bool,
    reader: &mut Reader,
) -> Result<Vec<Block>> {
    let mut blocks = Vec::new();
    // The visit keeps every block of the message; it never stops early.
    let _flow = connection.each(&BlockRow::MESSAGE, [message_pk], |row| {
        blocks.push(decode(connection, reader, row, structured)?);
        Ok(ControlFlow::Continue(()))
    })?;
    Ok(blocks)
}

/// Decode the blocks of a message while collecting the fields its first
/// transcript and summary need. Both consumers see the same block order.
pub(crate) fn for_transcript(
    conn: &Connection,
    message: i64,
    reader: &mut Reader,
    mut visit: impl FnMut(i64, String, u64, Block),
) -> Result<()> {
    let mut statement = conn.prepare_cached(
        "SELECT b.content_group,b.content_start,b.content_length,b.data_length,
                t.group_id,t.start,t.length,b.pk,b.kind,b.position,b.source_position
         FROM block b LEFT JOIN text t ON t.id=b.text_id
         WHERE b.message_pk=?1 ORDER BY b.position",
    )?;
    let mut rows = statement.query([message])?;
    while let Some(row) = rows.next()? {
        let ordinal = match row.get::<_, Option<String>>(10)? {
            Some(source) => crate::encoding::source_ordinal(&source)?,
            None => row.get(9)?,
        };
        let block = decode(conn, reader, BlockRow::from_row(row)?, false)?;
        visit(row.get(7)?, row.get(8)?, ordinal, block);
    }
    reader.release_large_group();
    Ok(())
}

#[cfg(test)]
thread_local! {
    pub(crate) static BLOCKS_DECODED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn decode(
    connection: &Connection,
    reader: &mut Reader,
    row: BlockRow,
    data: bool,
) -> Result<Block> {
    #[cfg(test)]
    BLOCKS_DECODED.set(BLOCKS_DECODED.get() + 1);
    let piece = ContentPiece {
        group: row.content_group,
        start: row.content_start,
        length: row.content_length,
        data_length: row.data_length,
    };
    let mut block = body(connection, reader, piece, data)?;
    match (row.group_id, row.start, row.length) {
        (Some(group), Some(start), Some(length)) => {
            let text = ContentRange {
                group,
                start,
                length,
            };
            restore_text(&mut block, reader.text(connection, text)?);
        }
        (None, None, None) => {}
        _ => return Err(StoreError::stored_data("incomplete block text range")),
    }
    Ok(block)
}

/// A block from its stored piece, its text still moved out; with its
/// structured value when `data`.
pub(crate) fn body(
    connection: &Connection,
    reader: &mut Reader,
    piece: ContentPiece,
    data: bool,
) -> Result<Block> {
    let mut block: Block = reader.json(connection, piece.body())?;
    if data && let Some(value) = piece.data() {
        crate::encoding::set_data(&mut block, reader.json(connection, value)?);
    }
    Ok(block)
}
