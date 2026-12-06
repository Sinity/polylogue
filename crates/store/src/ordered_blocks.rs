//! Stored blocks decoded with their text: one block, a message's blocks, or
//! a session's text, thinking and tool-result blocks in session order. A
//! block's body and structured value are a piece of its message's stored
//! content ([`crate::content`]); its text is in `text`.
use crate::Result;
use crate::content::{ContentPiece, ContentRange, Reader};
use crate::encoding::restore_text;
use polylogue_model::Block;
use rusqlite::Connection;
use std::ops::ControlFlow;

/// The columns [`decode`] reads, from `block b` joined with [`TEXT_JOIN`].
pub(crate) const COLUMNS: &str =
    "b.content_group,b.content_start,b.content_length,b.data_length,t.group_id,t.start,t.length";
/// A block's text, joined to `block b`.
pub(crate) const TEXT_JOIN: &str = "LEFT JOIN text t ON t.id=b.text_id";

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
    let mut statement = connection.prepare_cached(&format!(
        "SELECT {COLUMNS} FROM message m JOIN block b ON b.message_pk=m.pk {TEXT_JOIN}
         WHERE m.session_pk=?1 AND m.duplicate_of IS NULL AND b.kind IN ('text','thinking','tool_result')
         ORDER BY m.session_order,m.id,b.position"
    ))?;
    let mut rows = statement.query([session])?;
    let mut reader = Reader::default();
    while let Some(row) = rows.next()? {
        if visit(decode(connection, &mut reader, row, 0, false)?)?.is_break() {
            break;
        }
    }
    Ok(())
}

/// One block, decoded with its text and without its structured value.
pub(crate) fn one(connection: &Connection, block: i64) -> Result<Block> {
    one_with(connection, block, false)
}

/// One block, decoded with its text; with its structured value when `data`.
pub(crate) fn one_with(connection: &Connection, block: i64, data: bool) -> Result<Block> {
    let mut statement = connection.prepare_cached(&format!(
        "SELECT {COLUMNS} FROM block b {TEXT_JOIN} WHERE b.pk = ?1"
    ))?;
    let mut rows = statement.query([block])?;
    let row = rows.next()?.ok_or(rusqlite::Error::QueryReturnedNoRows)?;
    decode(connection, &mut Reader::default(), row, 0, data)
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
    let mut statement = connection.prepare_cached(&format!(
        "SELECT {COLUMNS} FROM block b {TEXT_JOIN} WHERE b.message_pk=?1 ORDER BY b.position"
    ))?;
    let mut rows = statement.query([message_pk])?;
    let mut blocks = Vec::new();
    while let Some(row) = rows.next()? {
        blocks.push(decode(connection, reader, row, 0, structured)?);
    }
    Ok(blocks)
}

/// A block from the [`COLUMNS`] of `row` starting at `at`: its piece, then
/// its text's group key, start and length; with its structured value when
/// `data`.
pub(crate) fn decode(
    connection: &Connection,
    reader: &mut Reader,
    row: &rusqlite::Row<'_>,
    at: usize,
    data: bool,
) -> Result<Block> {
    let piece = ContentPiece::of(row, at)?;
    let mut block = body(connection, reader, piece, data)?;
    if let Some(group) = row.get(at + 4)? {
        let text = ContentRange {
            group,
            start: row.get(at + 5)?,
            length: row.get(at + 6)?,
        };
        restore_text(&mut block, reader.text(connection, text)?);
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
