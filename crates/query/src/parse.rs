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
    let mut query = crate::reads::parse(text, catalog).map_err(|mut error| {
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
            error.hint = Some("use quoted words for full-text search".into());
        }
        // Offer a spelling only if the resulting query parses. A free-text
        // search for "calls" remains a search.
        let start = text.trim_start();
        let corrected = if let Some(rest) = start.strip_prefix("calls where ") {
            Some(format!("tool_calls where {rest}"))
        } else if start.starts_with("tool_calls where ")
            && error.kind == query_language::ErrorKind::UnknownField
            && text
                .get(error.position..)
                .is_some_and(|s| s.starts_with("name:"))
        {
            Some(format!(
                "{}tool{}",
                &text[..error.position],
                &text[error.position + 4..]
            ))
        } else {
            None
        };
        if let Some(query) = corrected
            && query_language::parse::parse(&query, catalog).is_ok()
        {
            error.hint = Some("tool_calls lists calls and tool matches their names".into());
            error.suggestion = Some(query);
        }
        QueryError::language(error, text)
    })?;
    crate::sample::expand(&mut query)?;
    bind_result_address(text, catalog, &mut query);
    refuse_unbuilt_unit(text, &query)?;
    select_address_unit(&mut query);
    Ok(query)
}

/// A bare result selector can be a printed Polylogue address. Quoted keys
/// are already literal, including any percent escapes or fragment markers.
fn bind_result_address(text: &str, catalog: &query_language::catalog::Catalog, query: &mut Query) {
    use crate::ast::{Span, Transform, TransformKind};
    use polylogue_model::Reference;
    let Source::Result { reference, .. } = &mut query.source else {
        return;
    };
    let Some(source) = query_language::parse::sole_result_source(text, catalog) else {
        return;
    };
    if source.quoted {
        return;
    }
    let Ok(Reference::Result { id, row }) = Reference::parse(&format!("result:{}", source.id))
    else {
        return;
    };
    if source.explicit_part && row.is_some() {
        return;
    }
    *reference = format!("result:{id}");
    if let Some(row) = row {
        let span = Span {
            start: text.len() - text.trim_start().len(),
            end: text.trim_end().len(),
        };
        query.transforms.extend([
            Transform {
                kind: TransformKind::Offset { count: row },
                span,
            },
            Transform {
                kind: TransformKind::Limit { count: 1 },
                span,
            },
        ]);
    }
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
    crate::plan::walk(&mut query, &mut |_| Ok(()), &mut |condition, _| {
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
