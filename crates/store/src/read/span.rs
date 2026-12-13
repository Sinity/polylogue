//! Find a trace anchor by checking both bounds against native source text.
use crate::{OptionExt as _, Reader, Result};
use polylogue_model::{MessageId, Reason, Reference, SpanBounds, SpanError};
use std::ops::ControlFlow;

impl Reader<'_> {
    /// Resolve both bounds in the known prefix and report the original block
    /// at the start. An empty container has no starting block.
    pub(super) fn span_start(&self, span: &Reference) -> Result<Option<(MessageId, Option<u64>)>> {
        let Reference::Span {
            container,
            unit,
            start,
            end,
        } = span
        else {
            return Err(Reason::TraceTarget {}.into());
        };
        let result;
        let container = match container.as_ref() {
            Reference::Message(_) | Reference::Block { .. } => container.as_ref(),
            Reference::ToolCall(session, call) => {
                let Some(block) = super::tool_result_reference(self.conn()?, session, call)? else {
                    return Ok(None);
                };
                result = block;
                &result
            }
            _ => return Err(Reason::TraceTarget {}.into()),
        };
        let mut bounds = SpanBounds::new(*unit, *start, *end).map_err(bad_span)?;
        let mut bytes = 0u64;
        let mut block = None;
        let source = self.source_text_while(container, &mut |ordinal, text| {
            bounds.push(text).map_err(bad_span)?;
            let next = bytes
                .checked_add(text.len() as u64)
                .or_internal("span text length overflows")?;
            if let Some(start) = bounds.resolved_start()
                && (bytes..=next).contains(&start)
                && (block.is_none() || start == bytes)
            {
                // Prefer the next chunk when the checked end reached it.
                block = Some(ordinal);
            }
            bytes = next;
            Ok(if bounds.resolved().is_some() {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            })
        })?;
        let Some(source) = source else {
            return Ok(None);
        };
        bounds.finish().map_err(bad_span)?;
        let message = match source {
            Reference::Message(id) | Reference::Block { message: id, .. } => id,
            _ => return Err(Reason::TraceTarget {}.into()),
        };
        Ok(Some((message, block)))
    }
}

fn bad_span(error: SpanError) -> Reason {
    Reason::BadSpan {
        problem: error.to_string(),
    }
}

#[cfg(test)]
mod tests;
