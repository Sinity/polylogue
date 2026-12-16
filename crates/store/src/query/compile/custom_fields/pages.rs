//! Conditions on what a page places. A page holds many slots and a record
//! can be on many pages, so these ask whether one of them matches rather
//! than comparing one value.
use super::*;
use crate::query::units::{shown_reference, slot_target};

/// `pages where shows:REF`: one of the page's current slots shows the
/// reference, written as stored or as replies print it (a page by name).
pub(crate) fn shows(c: &mut Compiler<'_>, x: &Call<'_, '_, '_>) -> Result<String, QueryError> {
    let mut clauses = Vec::new();
    for value in x.values() {
        let reference = polylogue_model::Reference::parse(&value)
            .map_err(|error| x.bad(value.clone(), error.to_string()))?;
        let p = c.text_param(&reference.to_string());
        clauses.push(format!(
            "EXISTS(SELECT 1 FROM authored.annotation_link sl \
             JOIN authored.revision_standing sc ON sc.kind='annotation' AND sc.id=sl.annotation AND sc.state='current' \
             JOIN authored.annotation_link sa ON sa.annotation=sl.annotation AND sa.role='about' \
             JOIN authored.annotation slot ON slot.id=sl.annotation AND slot.kind='slot' \
             WHERE sl.role='slot_of' AND sl.ref=pl_reference('page',{row}.root) \
               AND CASE WHEN sa.ref={p} OR {shown}={p} THEN {target} IS NOT NULL ELSE 0 END)",
            row = x.row(),
            shown = shown_reference("sa.ref"),
            target = slot_target("slot"),
        ));
    }
    any_of(x, clauses)
}

/// `links where page:NAME`: the link's record is the page NAME, one of its
/// slots, or an annotation one of its slots shows.
pub(crate) fn link_page(c: &mut Compiler<'_>, x: &Call<'_, '_, '_>) -> Result<String, QueryError> {
    let mut clauses = Vec::new();
    for value in x.values() {
        let p = c.text_param(&value.strip_prefix("page:").unwrap_or(&value).to_lowercase());
        let named = format!(
            "(SELECT pl_reference('page',pg.root) FROM authored.annotation pg \
             JOIN authored.revision_standing pgc ON pgc.kind='annotation' AND pgc.id=pg.id AND pgc.state='current' \
             WHERE pg.kind='page' AND pl_lower(pg.key)={p})"
        );
        let row = x.row();
        clauses.push(format!(
            "(({row}a.kind='page' AND pl_reference('page',{row}a.root) IN {named}) \
             OR EXISTS(SELECT 1 FROM authored.annotation_link sl WHERE sl.annotation={row}.annotation AND sl.role='slot_of' AND sl.ref IN {named}) \
             OR EXISTS(SELECT 1 FROM authored.annotation_link pa \
               JOIN authored.revision_standing pac ON pac.kind='annotation' AND pac.id=pa.annotation AND pac.state='current' \
               JOIN authored.annotation_link ps ON ps.annotation=pa.annotation AND ps.role='slot_of' \
               JOIN authored.annotation slot ON slot.id=pa.annotation AND slot.kind='slot' \
               WHERE pa.role='about' AND pa.ref IN (pl_reference('annotation',{row}a.root),pl_reference('annotation',{row}a.root,{row}a.id)) \
                 AND ps.ref IN {named} AND {} IS NOT NULL))",
            slot_target("slot"),
        ));
    }
    any_of(x, clauses)
}

pub(crate) fn referenced_by(
    c: &mut Compiler<'_>,
    x: &Call<'_, '_, '_>,
) -> Result<String, QueryError> {
    let mut clauses = Vec::new();
    for value in x.values() {
        let reference = polylogue_model::Reference::parse(&value)
            .map_err(|error| x.bad(value.clone(), error.to_string()))?;
        if !matches!(reference, polylogue_model::Reference::Page(_)) {
            return Err(x.bad(value, "expected page:NAME".into()));
        }
        clauses.push(c.reference_membership(&reference, x.scope, x.span)?);
    }
    any_of(x, clauses)
}
