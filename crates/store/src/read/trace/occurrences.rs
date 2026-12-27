//! Search supplies candidates only. Coordinates come from the original
//! block, before folding, tokenization or display substitutions.
use super::*;
use crate::row::Columns as _;
use polylogue_model::{SpanBounds, SpanUnit};
use std::ops::ControlFlow;

impl Reader<'_> {
    pub(super) fn occurrences(
        &self,
        reference: &Reference,
        message: &MessageId,
        card: &mut TraceCard,
    ) -> Result<()> {
        let Reference::Span {
            container,
            unit,
            start,
            end,
        } = reference
        else {
            return Ok(());
        };
        if !matches!(
            container.as_ref(),
            Reference::Message(_) | Reference::Block { .. }
        ) || start == end
        {
            return Ok(());
        }
        let invalid =
            |error: polylogue_model::SpanError| StoreError::stored_data(error.to_string());
        let mut bounds = SpanBounds::new(*unit, *start, *end).map_err(invalid)?;
        let mut prefix = String::new();
        self.source_text_while(container, &mut |_, text| {
            bounds.push(text).map_err(invalid)?;
            prefix.push_str(text);
            Ok(if bounds.resolved().is_some() {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            })
        })?;
        let range = bounds.finish().map_err(invalid)?;
        let needle = &prefix[range.start as usize..range.end as usize];
        let Some(expression) = polylogue_model::text::fts_phrase(needle) else {
            return Ok(());
        };
        if self.search_position()?.is_none() {
            card.chain.push(TraceStep::Unavailable {
                reason: "No prose search publication for this span".into(),
            });
            return Ok(());
        }
        let hits = crate::search::prose_hits(
            crate::search::prose::Kind::Text,
            "?1",
            " AND prose_hit.own=1 AND prose_hit.eligible=1",
            false,
            None,
        );
        let mut statement = self.conn()?.prepare_cached(&format!(
            "SELECT m.id,coalesce(b.source_position,cast(b.position AS TEXT)),m.at
             FROM ({hits}) h JOIN block b ON b.pk=h.block JOIN message m ON m.pk=h.message
             JOIN session s ON s.pk=m.session_pk WHERE m.id<>?2 AND NOT ({})
             ORDER BY m.at IS NULL,m.at,m.id,b.position",
            crate::query::fields::hidden("s")
        ))?;
        let mut rows = statement.query(params![expression, message.to_string()])?;
        while let Some(row) = rows.next()? {
            self.check()?;
            let block = Reference::Block {
                message: row.id(0)?,
                n: row
                    .get::<_, String>(1)?
                    .parse()
                    .map_err(|error| StoreError::stored_data(format!("prose block: {error}")))?,
            };
            let mut body = String::new();
            self.source_text_while(&block, &mut |_, text| {
                body.push_str(text);
                Ok(ControlFlow::Continue(()))
            })?;
            if let Some(offset) = body.find(needle) {
                card.chain.push(TraceStep::Occurrence {
                    span: Reference::Span {
                        container: Box::new(block),
                        unit: SpanUnit::Bytes,
                        start: offset as u64,
                        end: (offset + needle.len()) as u64,
                    },
                    at_ms: row.get(2)?,
                });
            }
        }
        Ok(())
    }
}
