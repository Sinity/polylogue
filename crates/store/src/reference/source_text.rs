//! Original Message, Block and Document text, with separators attributed to
//! the preceding original block.
use super::{ReferenceText, unavailable};
use crate::ConnExt as _;
use crate::{Reader, Result, StoreError};
use polylogue_model::{Block, Reference, TEXT_BODY_SEPARATOR, text_body};
use rusqlite::params;
use std::ops::ControlFlow;

type Visit<'a> = dyn FnMut(u64, &str) -> Result<ControlFlow<()>> + 'a;
struct Text<'a, 'v> {
    visit: &'a mut Visit<'v>,
    previous: Option<u64>,
    reference: &'a Reference,
}
impl Text<'_, '_> {
    fn body(&mut self, ordinal: u64, text: &str) -> Result<ControlFlow<()>> {
        if let Some(before) = self.previous
            && (self.visit)(before, TEXT_BODY_SEPARATOR)?.is_break()
        {
            return Ok(ControlFlow::Break(()));
        }
        self.previous = Some(ordinal);
        (self.visit)(ordinal, text)
    }

    fn block(&mut self, ordinal: u64, block: &Block) -> Result<ControlFlow<()>> {
        match text_body(block).map_err(|error| unavailable(self.reference, &error.to_string()))? {
            Some(text) => self.body(ordinal, text),
            None => Ok(ControlFlow::Continue(())),
        }
    }
}
impl Reader<'_> {
    pub(crate) fn source_text_while(
        &self,
        reference: &Reference,
        visit: &mut Visit<'_>,
    ) -> Result<Option<Reference>> {
        let source = ReferenceText::new(self.conn()?, self.conn()?).source_text_while(
            reference,
            false,
            &mut |ordinal, text| {
                self.check()?;
                visit(ordinal, text)
            },
        )?;
        self.check()?;
        Ok(source)
    }
}
impl ReferenceText<'_> {
    /// Return the resolved container if present. Complete reads require every
    /// original block. Prefix reads can stop before a later unavailable block.
    pub(super) fn source_text_while(
        &self,
        reference: &Reference,
        complete: bool,
        visit: &mut Visit<'_>,
    ) -> Result<Option<Reference>> {
        let conn = self.original;
        let source = match reference {
            Reference::Message(id) => {
                Reference::Message(crate::chain_names::resolved_message(conn, id)?)
            }
            Reference::Block { message, n } => Reference::Block {
                message: crate::chain_names::resolved_message(conn, message)?,
                n: *n,
            },
            other => other.clone(),
        };
        let reference = if complete { reference } else { &source };
        let mut text = Text {
            visit,
            previous: None,
            reference,
        };
        match &source {
            Reference::Message(id) => {
                let pk: Option<i64> =
                    conn.scalar_optional("SELECT pk FROM message WHERE id=?1", [id.to_string()])?;
                let Some(pk) = pk else { return Ok(None) };
                let selection = self.source_block_selection(pk, reference)?;
                let missing = selection.block_count != selection.block_ordinals.len() as u64;
                if complete && missing {
                    return Err(unavailable(
                        reference,
                        "some original source blocks are unavailable",
                    ));
                }
                let mut statement = conn.prepare_cached(
                    "SELECT pk,position,kind FROM block WHERE message_pk=?1 ORDER BY position",
                )?;
                let mut rows = statement.query([pk])?;
                while let Some(row) = rows.next()? {
                    let index = usize::try_from(row.get::<_, i64>(1)?).map_err(|error| {
                        StoreError::stored(1, format!("invalid stored block index: {error}"))
                    })?;
                    let ordinal =
                        selection
                            .block_ordinals
                            .get(index)
                            .copied()
                            .ok_or_else(|| {
                                StoreError::stored_data(
                                    "stored block has no original source ordinal",
                                )
                            })?;
                    if !complete && ordinal != index as u64 {
                        return Err(unavailable(
                            reference,
                            "an earlier original source block is unavailable",
                        ));
                    }
                    let kind: String = row.get(2)?;
                    if matches!(kind.as_str(), "text" | "thinking" | "tool_result")
                        && text
                            .block(ordinal, &crate::ordered_blocks::one(conn, row.get(0)?)?)?
                            .is_break()
                    {
                        return Ok(Some(source));
                    }
                }
                if missing {
                    return Err(unavailable(
                        reference,
                        "some original source blocks are unavailable",
                    ));
                }
            }
            Reference::Block { message, n } => {
                let pk: Option<i64> = conn
                    .scalar_optional("SELECT pk FROM message WHERE id=?1", [message.to_string()])?;
                let Some(pk) = pk else { return Ok(None) };
                let selection = self.source_block_selection(pk, reference)?;
                let block: Option<i64> = conn.scalar_optional(
                    concat!(
                        "SELECT pk FROM block WHERE pk IN (",
                        crate::ordered_blocks::block_ids_at_source_position!("?1"),
                        ")",
                    ),
                    params![pk, n.to_string(), i64::try_from(*n).ok()],
                )?;
                let Some(block) = block else {
                    return if *n < selection.block_count {
                        Err(unavailable(
                            reference,
                            "the original source block is unavailable",
                        ))
                    } else {
                        Ok(None)
                    };
                };
                let block = crate::ordered_blocks::one(conn, block)?;
                let body = text_body(&block)
                    .map_err(|error| unavailable(reference, &error.to_string()))?
                    .ok_or_else(|| {
                        unavailable(reference, "the block has no recorded textual body")
                    })?;
                let _flow = text.body(*n, body)?;
            }
            Reference::Document(id) => {
                let Some(document) = crate::documents::text_read(conn, id)? else {
                    return Ok(None);
                };
                let mut result = Ok(ControlFlow::Continue(()));
                document.visit_text_blocks(|ordinal, block| {
                    result = text.block(ordinal, &block);
                    match &result {
                        Ok(flow) => *flow,
                        Err(_) => ControlFlow::Break(()),
                    }
                })?;
                let _flow = result?;
            }
            _ => {
                return Err(unavailable(
                    reference,
                    "source text coordinates require a Message, Block or Document",
                ));
            }
        }
        Ok(Some(source))
    }
}
