//! Product catalog binding for the shared parser.
use crate::{
    QueryError,
    ast::{ConditionKind, Query, Source},
    catalog,
};

pub fn parse(text: &str) -> Result<Query, QueryError> {
    with_catalog(text, &catalog::catalog(&[]))
}

pub fn with_catalog(
    text: &str,
    catalog: &query_language::catalog::Catalog,
) -> Result<Query, QueryError> {
    use polylogue_model::{Reference, ReferenceKind};
    let result_row =
        if Reference::written_kind(text.trim(), |_| false) == Some(ReferenceKind::Result) {
            match Reference::parse(text.trim()) {
                Ok(reference @ Reference::Result { row: Some(_), .. }) => {
                    Some(reference.selection_text())
                }
                _ => None,
            }
        } else {
            None
        };
    let syntax = result_row.as_deref().unwrap_or(text);
    let parsed = crate::reads::parse(syntax, catalog);
    if result_row.is_some() {
        return parsed.map_err(|error| QueryError::language(error, syntax));
    }

    let mut query = parsed.map_err(|mut error| {
        if error.kind == query_language::ErrorKind::UnknownField
            && text
                .get(error.position..error.position + error.length)
                .is_some_and(|kind| polylogue_model::SINEX_LOCAL_KINDS.contains(&kind))
            && let Some(correction) = sinex_local_error(text, catalog, error.position)
        {
            return correction;
        }
        if error.kind == query_language::ErrorKind::UnknownField
            && text
                .get(error.position..error.position + 5)
                .is_some_and(|field| field.eq_ignore_ascii_case("near:"))
        {
            let corrected = format!(
                "{}similar:{}",
                &text[..error.position],
                &text[error.position + 5..]
            );
            if query_language::parse::parse(&corrected, catalog).is_ok() {
                error.suggestion = Some(corrected);
            }
            error.hint = Some("use similar: for semantic ranking".into());
        }
        if error.kind == query_language::ErrorKind::UnknownField
            && text
                .get(error.position..error.position + 5)
                .is_some_and(|field| field.eq_ignore_ascii_case("text:"))
        {
            error.hint = Some(
                "use quoted words for full-text search, or text ~ \"fragment\" for a substring"
                    .into(),
            );
        }
        QueryError::language(error, text)
    })?;
    refuse_unbuilt_unit(text, &query)?;
    select_address_unit(&mut query);
    Ok(query)
}

/// A query whose first word is the bare name of a unit this build lacks
/// (`pages`, `prices`) asks for that unit, not for rows holding the word.
fn refuse_unbuilt_unit(text: &str, query: &Query) -> Result<(), QueryError> {
    let Source::Unit {
        implicit: true,
        condition: Some(condition),
        ..
    } = &query.source
    else {
        return Ok(());
    };
    let start = text.len() - text.trim_start().len();
    let mut first = condition;
    while let ConditionKind::And { conditions } = &first.kind
        && let Some(leading) = conditions.first()
    {
        first = leading;
    }
    if first.span.start == start
        && let ConditionKind::Text {
            text: word,
            mode: query_language::ast::TextMode::Word,
        } = &first.kind
        && let Some(page) = crate::units::unbuilt(word)
    {
        return Err(QueryError::UnbuiltUnit {
            unit: word.clone(),
            page: page.to_owned(),
        });
    }
    Ok(())
}

/// A diagnostic-only catalog leaves accepted queries and captured bindings unchanged.
fn sinex_local_error(
    text: &str,
    catalog: &query_language::catalog::Catalog,
    position: usize,
) -> Option<QueryError> {
    let mut diagnostic = catalog.clone();
    diagnostic.references.extend(
        polylogue_model::SINEX_LOCAL_KINDS
            .into_iter()
            .map(|kind| query_language::catalog::ReferenceForm::prefix(format!("{kind}:"))),
    );
    let mut query = query_language::parse::parse(text, &diagnostic).ok()?;
    crate::plan::walk(&mut query, &mut |_| Ok(()), &mut |condition| {
        if condition.span.start == position
            && let ConditionKind::Reference { reference } = &condition.kind
            && let Err(error @ polylogue_model::ReferenceError::SinexLocal { .. }) =
                polylogue_model::Reference::parse(reference.as_str())
        {
            return Err(QueryError::Invalid {
                message: error.to_string(),
                position,
            });
        }
        Ok(())
    })
    .err()
}

/// An authored revision or tool call names its own row in a lone selection.
fn select_address_unit(query: &mut Query) {
    if !query.transforms.is_empty() || !query.attach.is_empty() {
        return;
    }
    let Source::Unit {
        unit,
        implicit,
        condition: Some(condition),
    } = &mut query.source
    else {
        return;
    };
    if !*implicit {
        return;
    }
    let ConditionKind::Reference { reference: text } = &condition.kind else {
        return;
    };
    use polylogue_model::Reference;
    let addressed_unit = match Reference::parse(text) {
        Ok(Reference::Annotation(revision)) if revision.revision.is_some() => {
            crate::units::Unit::Annotations
        }
        Ok(Reference::Alternate { .. }) => crate::units::Unit::Alternates,
        Ok(Reference::ToolCall(..)) => crate::units::Unit::ToolCalls,
        _ => return,
    };
    // The unit must survive formatting the query back to text.
    *unit = addressed_unit.name().to_owned();
    *implicit = false;
}

#[cfg(test)]
mod tests;
