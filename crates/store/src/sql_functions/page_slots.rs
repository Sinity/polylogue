//! Semantic projections of a slot's value and About links.
use super::FLAGS;
use polylogue_model::{
    Reference,
    annotation::{AnnotationKind, values},
    page::SlotBody,
};
use rusqlite::Connection;

pub(super) fn register(conn: &Connection) -> rusqlite::Result<()> {
    conn.create_scalar_function("pl_slot_body", 3, FLAGS, |ctx| {
        let Some(value): Option<String> = ctx.get(0)? else {
            return Ok(None);
        };
        let (Ok(value), Ok(targets)) = (
            serde_json::from_str(&value),
            serde_json::from_str::<Vec<Reference>>(&ctx.get::<String>(1)?),
        ) else {
            return Ok(None);
        };
        let Ok(values::Value::Slot(slot)) =
            values::decode(AnnotationKind::Slot, None, Some(&value))
        else {
            return Ok(None);
        };
        let Ok(body) = slot.body(&targets) else {
            return Ok(None);
        };
        let field: String = ctx.get(2)?;
        Ok(match (field.as_str(), body) {
            ("target", body) => body.target().map(ToString::to_string),
            ("heading", SlotBody::Heading(heading)) => Some(heading.text.clone()),
            ("query", SlotBody::Live(query)) => Some(query.to_owned()),
            _ => None,
        })
    })?;
    Ok(())
}
