//! Comparison values are checked against their field's declared kind when a
//! query is prepared, so a value no row can be compared with is refused
//! before the query has an identity, is saved, or runs.
use crate::{QueryError, ast::*, fields::Kind};
use query_language::{
    catalog::FieldKind,
    scope::{NodePath, Origin, Typing},
};

pub(super) fn normalize(
    query: &mut Query,
    typing: &Typing,
    origins: &[String],
) -> Result<(), QueryError> {
    visit(query, typing, Some(origins))
}
pub(super) fn check(query: &mut Query, typing: &Typing) -> Result<(), QueryError> {
    visit(query, typing, None)
}

fn visit(
    node: &mut Query,
    typing: &Typing,
    normalize: Option<&[String]>,
) -> Result<(), QueryError> {
    super::walk_at(
        node,
        0,
        Some(NodePath::default()),
        &mut |_, _| Ok(()),
        &mut |c, _, path| {
            let at = path.expect("comparison checks request typed paths");
            let position = c.span.start;
            match &mut c.kind {
                ConditionKind::Match { value, .. } => {
                    comparison_value(typing, &at.field("field"), value, position, normalize)?;
                }
                ConditionKind::Compare {
                    left: Expression::Field { .. },
                    right: Expression::Value { value },
                    ..
                } => comparison_value(typing, &at.field("left"), value, position, normalize)?,
                ConditionKind::Compare {
                    left: Expression::Value { value },
                    right: Expression::Field { .. },
                    ..
                } => comparison_value(typing, &at.field("right"), value, position, normalize)?,
                ConditionKind::Between {
                    left: Expression::Field { .. },
                    from,
                    to,
                    ..
                } => {
                    comparison_value(typing, &at.field("left"), from, position, normalize)?;
                    comparison_value(typing, &at.field("left"), to, position, normalize)?;
                }
                _ => {}
            }
            Ok(())
        },
    )
}

/// Reference values normalize before binding an identity; numeric values are
/// checked against the declared field. Other kinds retain their own rules.
fn comparison_value(
    typing: &Typing,
    operand: &NodePath,
    value: &mut Value,
    position: usize,
    normalize: Option<&[String]>,
) -> Result<(), QueryError> {
    query_language::depth::deeper(|| {
        // A field whose type stays unknown carries no declared kind to check;
        // a path that names no operand is a mistake in this walk.
        let Some(typed) = typing
            .operand(operand)
            .map_err(|missing| QueryError::invalid(missing.to_string()))?
        else {
            return Ok(());
        };
        if let Some(origins) = normalize {
            if let Origin::Catalog { unit, field } = &typed.result.origin
                && let Some(unit) = Unit::from_name(unit)
                && let Some(field) = crate::fields::lookup(unit, field)
                && field.declaration().reference_argument
            {
                reference_value(value, field, origins, position)?;
            }
            return Ok(());
        }
        if !matches!(typed.result.origin, Origin::Catalog { .. }) {
            return Ok(());
        }
        let kind = match typed.result.field.kind {
            FieldKind::Money => Kind::Money,
            FieldKind::Duration => Kind::Duration,
            FieldKind::Number | FieldKind::Integer => Kind::Number,
            _ => return Ok(()),
        };
        let name = typed.result.field.name.as_str();
        match value {
            Value::Scalar { text, .. } => {
                kind.scalar(name, text)
                    .map(|_| ())
                    .map_err(|message| QueryError::BadValue {
                        field: name.to_owned(),
                        value: text.clone(),
                        position,
                        message,
                    })
            }
            Value::Set { values: members } => {
                for member in members {
                    comparison_value(typing, operand, member, position, normalize)?;
                }
                Ok(())
            }
            _ => Ok(()),
        }
    })
}

/// A reference value is compared in its canonical spelling, an origin's
/// short session form included. Text with no kind
/// or an unknown kind is left as written; a value that names a known kind and
/// is malformed matches nothing and is refused.
fn reference_value(
    value: &mut Value,
    field: crate::fields::FieldId,
    origins: &[String],
    position: usize,
) -> Result<(), QueryError> {
    match value {
        Value::Scalar { text, .. } => {
            match polylogue_model::Reference::parse_with_origins(text, |prefix| {
                origins.iter().any(|origin| origin == prefix)
            }) {
                Ok(polylogue_model::Reference::Annotation(revision))
                    if field == crate::fields::FieldId::AnnotationsRoot =>
                {
                    *text = revision.root;
                }
                // Root IDs remain opaque. Only an annotation reference names the
                // family through its public reference instead of its raw root ID.
                _ if field == crate::fields::FieldId::AnnotationsRoot => {}
                Ok(reference) => *text = reference.to_string(),
                Err(
                    polylogue_model::ReferenceError::NoKind(_)
                    | polylogue_model::ReferenceError::UnknownKind(_),
                ) => {}
                Err(error) => {
                    return Err(QueryError::BadValue {
                        field: field.declaration().name.to_owned(),
                        value: text.clone(),
                        position,
                        message: error.to_string(),
                    });
                }
            }
        }
        Value::Set { values } => {
            for value in values {
                reference_value(value, field, origins, position)?;
            }
        }
        _ => {}
    }
    Ok(())
}
