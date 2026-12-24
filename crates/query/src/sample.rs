//! `| sample N [seed S] [within F]`: N rows in the order of a seeded hash of
//! their identities, or N of each value of F.
//!
//! It is written as the sort and cut it means, before binding, so it reads,
//! pages and has the identity of that query. A row's place in the order
//! depends on the row and the seed alone: a selection that has grown keeps
//! most of its sample, and a larger sample holds the smaller one.
use crate::{QueryError, ast::*, catalog::SAMPLE, plan::walk};

/// The seed of a sample whose line names none, so that the line alone draws
/// the same rows again.
const SEED: &str = "1";

pub(crate) fn expand(query: &mut Query) -> Result<(), QueryError> {
    walk(
        query,
        &mut |query| {
            let mut stages = Vec::with_capacity(query.transforms.len());
            for stage in std::mem::take(&mut query.transforms) {
                match &stage.kind {
                    TransformKind::Extension { name, arguments } if name == SAMPLE => {
                        stages.extend(cut(arguments, stage.span)?);
                    }
                    _ => stages.push(stage),
                }
            }
            query.transforms = stages;
            Ok(())
        },
        &mut |_, _| Ok(()),
    )
}

fn cut(arguments: &[ExtensionArgument], span: Span) -> Result<Vec<Transform>, QueryError> {
    let refused = |message: &str| QueryError::Invalid {
        message: message.into(),
        position: span.start,
    };
    let (mut count, mut seed, mut within) = (None, None, None);
    for argument in arguments {
        match argument {
            ExtensionArgument::Value(value) => count = whole(value),
            ExtensionArgument::Optional(given) => {
                for argument in given {
                    match argument {
                        ExtensionArgument::Value(value) => {
                            whole(value)
                                .ok_or_else(|| refused("a sample's seed is a whole number"))?;
                            seed = Some(value.clone());
                        }
                        ExtensionArgument::Expression(expression) => {
                            within = Some(expression.clone())
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }
    let count =
        count.ok_or_else(|| refused("sample takes how many rows to keep, as in sample 20"))?;
    let stage = |kind| Transform { kind, span };
    let mut stages = vec![stage(TransformKind::Sort {
        keys: vec![SortKey {
            expression: Expression::Function {
                name: "random".into(),
                arguments: vec![Expression::Value {
                    value: seed.unwrap_or_else(|| Value::scalar(SEED)),
                }],
            },
            descending: false,
        }],
    })];
    match within {
        Some(expression) => stages.extend([
            stage(TransformKind::Group {
                keys: vec![Column {
                    expression,
                    name: None,
                }],
            }),
            stage(TransformKind::First { count }),
        ]),
        None => stages.push(stage(TransformKind::Limit { count })),
    }
    Ok(stages)
}

fn whole(value: &Value) -> Option<u64> {
    match value {
        Value::Scalar {
            text,
            quoted: false,
        } => text.parse().ok(),
        _ => None,
    }
}
