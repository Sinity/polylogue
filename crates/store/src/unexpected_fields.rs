//! How a chain's records differ from what their parser declares: the values
//! it does not expect or nothing reads, and which declared fields were there
//! at all (docs/archive.md, format drift). Both follow from the chain's bytes
//! and its parser alone, and commit with its parsed rows; when each was
//! captured is looked up in inputs.db as it is read.

use crate::Result;
use crate::writer::PreparedPart;
use polylogue_model::{HeldFields, UnexpectedField};
use rusqlite::{Connection, OptionalExtension, params};

mod read;
pub(crate) use read::read;
pub use read::{
    Drift, DriftKind, DriftReason, Field, LastSeen, ParseStatus, ParseTotals, Report, TypeSeen,
};

/// Adds what `step`'s records held to its chain's. A step that starts the
/// parse again has had the chain's rows removed with its other statements.
pub(crate) fn write(tx: &Connection, input_pk: i64, chain: i64, step: &PreparedPart) -> Result<()> {
    for field in &step.counts.unexpected_fields {
        write_unexpected(tx, input_pk, chain, field, step.parsed_upto)?;
    }
    for fields in &step.counts.held_fields {
        write_held(tx, input_pk, chain, fields)?;
    }
    Ok(())
}

pub(crate) fn write_unexpected(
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
pub(crate) fn write_held(
    tx: &Connection,
    input_pk: i64,
    chain: i64,
    fields: &HeldFields,
) -> Result<()> {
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

/// What a chain's own records of one kind held, one entry for each
/// declaration they were compared with. Rows of a database dump are left out.
pub(crate) fn held(
    conn: &Connection,
    (input_pk, chain): (i64, i64),
    kind: &str,
) -> Result<Vec<HeldFields>> {
    Ok(conn
        .prepare_cached(
            "SELECT d.fields, h.held FROM held_field h JOIN field_declaration d ON d.hash = h.declaration
             WHERE h.input_pk = ?1 AND h.chain = ?2 AND h.record_kind = ?3 AND h.source_table = ''",
        )?
        .query_map(params![input_pk, chain, kind], |row| {
            Ok(HeldFields {
                record_kind: kind.to_owned(),
                table: None,
                declaration: row.get(0)?,
                held: row.get(1)?,
            })
        })?
        .collect::<rusqlite::Result<_>>()?)
}

/// The values of a chain's own records of one kind that their declaration
/// did not expect or that nothing read.
pub(crate) fn unexpected(
    conn: &Connection,
    (input_pk, chain): (i64, i64),
    kind: &str,
) -> Result<Vec<UnexpectedField>> {
    let mut statement = conn.prepare_cached(
        "SELECT path, json_type, count, unused, unknown_kinds, unknown_table, expected,
             dynamic_map, known_kinds, last_end
         FROM unexpected_field
         WHERE input_pk = ?1 AND chain = ?2 AND record_kind = ?3 AND source_table = ''",
    )?;
    let mut rows = statement.query(params![input_pk, chain, kind])?;
    let mut fields = Vec::new();
    while let Some(row) = rows.next()? {
        let json_type: String = row.get(1)?;
        fields.push(UnexpectedField {
            record_kind: kind.to_owned(),
            table: None,
            path: row.get(0)?,
            json_type: polylogue_model::JsonType::from_name(&json_type).ok_or_else(|| {
                crate::StoreError::stored_data(format!("an unknown JSON type {json_type:?}"))
            })?,
            count: row.get(2)?,
            unused: row.get(3)?,
            unknown_kinds: row.get(4)?,
            unknown_table: row.get(5)?,
            expected: serde_json::from_str(&row.get::<_, String>(6)?)?,
            dynamic_map: row.get(7)?,
            known_kinds: serde_json::from_str(&row.get::<_, String>(8)?)?,
            last_end: Some(row.get(9)?),
        });
    }
    Ok(fields)
}

#[cfg(test)]
mod tests;
