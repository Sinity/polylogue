//! Predicates over scalar expressions, independent of how rows are read.
use crate::QueryError;
use crate::{ast::*, bound::TypingAt};

#[derive(Debug, Clone, PartialEq)]
pub enum ScalarPredicate {
    Compare {
        left: Expression,
        op: ScalarComparison,
        right: Expression,
    },
    Between {
        value: Expression,
        from: Value,
        to: Value,
    },
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ScalarComparison {
    Value(Op),
    /// Prefix on a directory field, matching whole path components.
    Under,
}

impl ScalarPredicate {
    pub(crate) fn bind(
        condition: &ConditionKind,
        typing: Option<&TypingAt<'_>>,
    ) -> Result<Option<Self>, QueryError> {
        Ok(Some(match condition {
            ConditionKind::Compare { left, op, right } => {
                let op = if *op == Op::Prefix
                    && let Some(typing) = typing
                    && typing.subtree_prefix(left)?
                {
                    ScalarComparison::Under
                } else {
                    ScalarComparison::Value(*op)
                };
                Self::Compare {
                    left: left.clone(),
                    op,
                    right: right.clone(),
                }
            }
            ConditionKind::Between { left, from, to } => Self::Between {
                value: left.clone(),
                from: from.clone(),
                to: to.clone(),
            },
            _ => return Ok(None),
        }))
    }

    /// Whether an operand reads a field matched by `field`.
    pub fn reads(&self, field: &mut impl FnMut(&str) -> bool) -> bool {
        match self {
            Self::Compare { left, right, .. } => {
                expression_reads(left, field) || expression_reads(right, field)
            }
            Self::Between { value, .. } => expression_reads(value, field),
        }
    }
}

/// Whether an expression uses one of the requested fields.
pub fn expression_reads(value: &Expression, field: &mut impl FnMut(&str) -> bool) -> bool {
    query_language::depth::deeper(|| match value {
        Expression::Field { name } => field(name),
        Expression::Function { arguments, .. } => {
            arguments.iter().any(|value| expression_reads(value, field))
        }
        Expression::Arithmetic { left, right, .. } => {
            expression_reads(left, field) || expression_reads(right, field)
        }
        Expression::Value { .. } => false,
    })
}
