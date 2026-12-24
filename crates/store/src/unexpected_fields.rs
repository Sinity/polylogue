//! How a chain's records differ from what their parser declares: the values
//! it does not expect or nothing reads, and which declared fields were there
//! at all (docs/archive.md, format drift). Both follow from the chain's bytes
//! and its parser alone, and commit with its parsed rows; when each was
//! captured is looked up in inputs.db as it is read.

use crate::Result;
use crate::writer::PreparedPart;
use polylogue_model::batch::ExportDeliverySource;
use polylogue_model::{HeldFields, UnexpectedField};
use rusqlite::{Connection, OptionalExtension, params};

mod read;
pub use read::{
    Drift, DriftKind, DriftReason, Field, LastSeen, ParseStatus, ParseTotals, Report, TypeSeen,
};

/// Adds what `step`'s records held to its chain's. A step that starts the
/// parse again has had the chain's rows removed with its other statements.
pub(crate) fn write(tx: &Connection, input_pk: i64, chain: i64, step: &PreparedPart) -> Result<()> {
    let step_end = match step.delivery.map(|delivery| delivery.source) {
        Some(ExportDeliverySource::Item { end, .. }) => end,
        _ => step.parsed_upto,
    };
    for field in &step.counts.unexpected_fields {
        write_unexpected(tx, input_pk, chain, field, step_end)?;
    }
    for fields in &step.counts.held_fields {
        write_held(tx, input_pk, chain, fields)?;
    }
    Ok(())
}

fn write_unexpected(
    tx: &Connection,
    input_pk: i64,
    chain: i64,
    field: &UnexpectedField,
    step_end: u64,
) -> Result<()> {
    tx.prepare_cached(
        "INSERT INTO unexpected_field(input_pk, chain, record_kind, source_table, path, json_type,
             count, unused, unknown_kinds, unknown_table, expected, dynamic_map, known_kinds, last_end)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14)
         ON CONFLICT DO UPDATE SET count = count + excluded.count,
             unused = unused + excluded.unused,
             unknown_kinds = unknown_kinds + excluded.unknown_kinds,
             unknown_table = max(unknown_table, excluded.unknown_table),
             last_end = max(last_end, excluded.last_end)",
    )?
    .execute(params![
        input_pk,
        chain,
        field.record_kind,
        field.table.as_deref().unwrap_or_default(),
        field.path,
        field.json_type.as_str(),
        field.count,
        field.unused,
        field.unknown_kinds,
        field.unknown_table,
        serde_json::to_string(&field.expected)?,
        field.dynamic_map,
        serde_json::to_string(&field.known_kinds)?,
        field.last_end.unwrap_or(step_end),
    ])?;
    Ok(())
}

/// Most appends hold no field their chain has not held before, and write
/// nothing.
fn write_held(tx: &Connection, input_pk: i64, chain: i64, fields: &HeldFields) -> Result<()> {
    let table = fields.table.as_deref().unwrap_or_default();
    let hash = blake3::hash(fields.declaration.as_bytes());
    let hash = &hash.as_bytes()[..16];
    let stored: Option<Vec<u8>> = tx
        .prepare_cached(
            "SELECT held FROM held_field WHERE input_pk = ?1 AND chain = ?2 AND record_kind = ?3
               AND source_table = ?4 AND declaration = ?5",
        )?
        .query_row(
            params![input_pk, chain, fields.record_kind, table, hash],
            |row| row.get(0),
        )
        .optional()?;
    let mut held = fields.held.clone();
    if let Some(stored) = &stored {
        for (held, stored) in held.iter_mut().zip(stored) {
            *held |= stored;
        }
        if held == *stored {
            return Ok(());
        }
    } else {
        tx.prepare_cached(
            "INSERT INTO field_declaration(hash, fields) VALUES (?1, ?2) ON CONFLICT DO NOTHING",
        )?
        .execute(params![hash, fields.declaration])?;
    }
    tx.prepare_cached(
        "INSERT INTO held_field(input_pk, chain, record_kind, source_table, declaration, held)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6)
         ON CONFLICT DO UPDATE SET held = excluded.held",
    )?
    .execute(params![
        input_pk,
        chain,
        fields.record_kind,
        table,
        hash,
        held
    ])?;
    Ok(())
}

#[cfg(test)]
mod tests;
