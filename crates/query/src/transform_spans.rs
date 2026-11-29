//! The stages after a selection, in the order they apply (docs/transforms.md:
//! Transforms, Combining queries). A stage points at the bound transforms it
//! lowers rather than copying them; the store reads those transforms and
//! lowers each stage to one statement over the rows entering it.
use crate::{QueryError, ast::*};
use std::ops::Range;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TransformSpan {
    /// The indexes of the bound transforms this stage lowers.
    pub transforms: Range<usize>,
    pub kind: TransformSpanKind,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransformSpanKind {
    /// One transform over the rows entering it.
    Rows,
    /// `| group by K` with the `first N` or `agg …` straight after it, which
    /// reads the rows entering the grouping, group by group.
    PerGroup,
    /// Consecutive `| union` and `| fuse` stages: one reciprocal-rank
    /// fusion over the rows entering them and every operand.
    Fusion,
}

/// The stages of `transforms` from index `from` on. A `| measure` must be
/// the last transform; a transform after it is `QueryError::Invalid` at that
/// transform's position.
pub fn stages(transforms: &[Transform], from: usize) -> Result<Vec<TransformSpan>, QueryError> {
    let mut stages = vec![];
    let mut index = from;
    while let Some(transform) = transforms.get(index) {
        if index > from && measures(&transforms[index - 1]) {
            return Err(after_measure(transform.span.start));
        }
        let (end, kind) = match &transform.kind {
            TransformKind::Group { .. }
                if transforms.get(index + 1).is_some_and(|next| {
                    matches!(
                        next.kind,
                        TransformKind::First { .. } | TransformKind::Aggregate { .. }
                    )
                }) =>
            {
                (index + 2, TransformSpanKind::PerGroup)
            }
            kind if fused(kind) => (
                index
                    + transforms[index..]
                        .iter()
                        .take_while(|next| fused(&next.kind))
                        .count(),
                TransformSpanKind::Fusion,
            ),
            _ => (index + 1, TransformSpanKind::Rows),
        };
        stages.push(TransformSpan {
            transforms: index..end,
            kind,
        });
        index = end;
    }
    Ok(stages)
}

fn after_measure(position: usize) -> QueryError {
    QueryError::Invalid {
        message: "`| measure WHAT` is the last transform".into(),
        position,
    }
}

/// Refuses a transform after a measure at its place in the text as written.
/// `expanded` is the question with saved sources inlined, so its saved body
/// comes first and `written` holds only the caller's own transforms.
pub(crate) fn check_measure_last(
    expanded: &[Transform],
    written: &[Transform],
) -> Result<(), QueryError> {
    let inlined = expanded.len().saturating_sub(written.len());
    for index in 1..expanded.len() {
        if measures(&expanded[index - 1]) {
            let at = index
                .checked_sub(inlined)
                .and_then(|index| written.get(index))
                .unwrap_or(&expanded[index]);
            return Err(after_measure(at.span.start));
        }
    }
    Ok(())
}

pub(crate) fn measures(transform: &Transform) -> bool {
    matches!(&transform.kind, TransformKind::Extension { name, .. } if name == crate::catalog::MEASURE)
}

fn fused(kind: &TransformKind) -> bool {
    matches!(
        kind,
        TransformKind::Combine {
            how: Combination::Union | Combination::Fuse,
            ..
        }
    )
}

#[cfg(test)]
mod tests;
