//! Alternate predicates read the same standing as selection and ranked search.
pub(crate) fn withdrawn_sql(alternate: &str) -> String {
    format!(
        "EXISTS(SELECT 1 FROM authored.revision_standing rs WHERE rs.kind='alternate' AND rs.id={alternate}.id AND rs.state='withdrawn')"
    )
}

pub(crate) fn current_sql(alternate: &str) -> String {
    format!(
        "EXISTS(SELECT 1 FROM authored.revision_standing rs WHERE rs.kind='alternate' AND rs.id={alternate}.id AND rs.state='current')"
    )
}
