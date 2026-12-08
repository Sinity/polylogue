//! Conditions on what a page places. A page holds many slots and a record
//! can be on many pages, so these ask whether one of them matches rather
//! than comparing one value.
use super::*;
use crate::query::units::shown_reference;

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
             JOIN authored.annotation_current sc ON sc.id=sl.annotation AND sc.state='current' \
             JOIN authored.annotation_link sa ON sa.annotation=sl.annotation AND sa.role='about' \
             WHERE sl.role='slot_of' AND sl.ref=pl_reference('page',{row}.root) AND (sa.ref={p} OR {shown}={p}))",
            row = x.row(),
            shown = shown_reference("sa.ref"),
        ));
    }
    any_of(x, clauses)
}

/// `links where page:NAME`: the link's record is the page NAME, one of its
/// slots, or an annotation one of its slots shows.
pub(crate) fn link_page(c: &mut Compiler<'_>, x: &Call<'_, '_, '_>) -> Result<String, QueryError> {
    let mut clauses = Vec::new();
    for value in x.values() {
        let p = c.text_param(value.strip_prefix("page:").unwrap_or(&value));
        let named = format!(
            "(SELECT pl_reference('page',pg.root) FROM authored.annotation pg \
             JOIN authored.annotation_current pgc ON pgc.id=pg.id AND pgc.state='current' \
             WHERE pg.kind='page' AND pg.key={p})"
        );
        let row = x.row();
        clauses.push(format!(
            "(({row}a.kind='page' AND pl_reference('page',{row}a.root) IN {named}) \
             OR EXISTS(SELECT 1 FROM authored.annotation_link sl WHERE sl.annotation={row}.annotation AND sl.role='slot_of' AND sl.ref IN {named}) \
             OR EXISTS(SELECT 1 FROM authored.annotation_link pa \
               JOIN authored.annotation_current pac ON pac.id=pa.annotation AND pac.state='current' \
               JOIN authored.annotation_link ps ON ps.annotation=pa.annotation AND ps.role='slot_of' \
               WHERE pa.role='about' AND pa.ref IN (pl_reference('annotation',{row}a.root),pl_reference('annotation',{row}a.root,{row}a.id)) AND ps.ref IN {named}))"
        ));
    }
    any_of(x, clauses)
}
