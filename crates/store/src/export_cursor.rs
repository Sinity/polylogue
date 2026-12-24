//! How far one export's parse is applied. Each delivery is checked against
//! the last one before its rows are written, so one sent again adds nothing
//! and one out of order is refused.

use crate::writer::PreparedPart;
use crate::{Result, StoreError};
use polylogue_model::batch::{ExportDelivery, ExportDeliverySource};
use rusqlite::{Connection, OptionalExtension, params};

/// The deliveries applied so far.
struct Cursor {
    /// Of the export they are from.
    length: u64,
    /// The first was the container's own header, not an item.
    has_header: bool,
    /// The only one was the refusal of the whole export.
    refused: bool,
    last: ExportDelivery,
}

/// The cursor of a chain, when `parser_version` is what the parse continues
/// with: a parse that starts again starts its deliveries again.
fn stored(
    conn: &Connection,
    input: &str,
    chain: i64,
    parser_version: &str,
) -> Result<Option<Cursor>> {
    let row = conn
        .prepare_cached(concat!(
            "SELECT e.length, e.has_header, e.refused, e.last
             FROM export_cursor e JOIN input_key i ON i.pk = e.input_pk
             JOIN parse_state p ON p.input_pk = e.input_pk AND p.chain = e.chain
             WHERE i.id = ?1 AND e.chain = ?2 AND e.parser_version = ?3 AND ",
            crate::parse_state::checkpoint_version!(),
            " = ?3"
        ))?
        .query_row(params![input, chain, parser_version], |row| {
            Ok((
                row.get(0)?,
                row.get(1)?,
                row.get(2)?,
                row.get::<_, String>(3)?,
            ))
        })
        .optional()?;
    let Some((length, has_header, refused, last)) = row else {
        return Ok(None);
    };
    Ok(Some(Cursor {
        length,
        has_header,
        refused,
        last: serde_json::from_str(&last)?,
    }))
}

/// Whether `step` is to be written: false for a delivery already applied.
pub(crate) fn accept(
    conn: &Connection,
    input: &str,
    chain: i64,
    length: u64,
    step: &PreparedPart,
) -> Result<bool> {
    let previous = stored(conn, input, chain, &step.parse_version)?;
    follows(previous.as_ref(), length, step)
}

/// Records an accepted delivery as the last applied.
pub(crate) fn write(
    tx: &Connection,
    input_pk: i64,
    chain: i64,
    length: u64,
    step: &PreparedPart,
) -> Result<()> {
    let Some(delivery) = &step.delivery else {
        return Ok(());
    };
    tx.prepare_cached(
        "INSERT INTO export_cursor(input_pk, chain, parser_version, length, has_header, refused, last)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)
         ON CONFLICT DO UPDATE SET last = excluded.last",
    )?
    .execute(params![
        input_pk,
        chain,
        step.parse_version,
        length,
        delivery.source == ExportDeliverySource::ContainerHeader,
        is_refusal(step),
        serde_json::to_string(delivery)?,
    ])?;
    Ok(())
}

fn is_refusal(step: &PreparedPart) -> bool {
    step.failure
        .as_ref()
        .is_some_and(|failure| failure.kind == polylogue_model::ChainFailureKind::Refused)
}

fn follows(previous: Option<&Cursor>, length: u64, step: &PreparedPart) -> Result<bool> {
    // A failure carries no records and moves no cursor, so it switches
    // neither an export parse nor a byte-range reading.
    if step.failure.is_some() && !is_refusal(step) {
        return Ok(true);
    }
    let Some(delivery) = step.delivery.as_ref() else {
        if previous.is_some() {
            return Err(StoreError::internal(
                "an export parse cannot switch to byte ranges",
            ));
        }
        return Ok(true);
    };
    match delivery.source {
        ExportDeliverySource::Item { end, .. } if end > length => {
            return Err(StoreError::internal(
                "export item lies outside its immutable stored source",
            ));
        }
        ExportDeliverySource::Complete {
            length: scanned, ..
        } => {
            if scanned != length || step.start != 0 || step.parsed_upto != length || !step.at_end {
                return Err(StoreError::internal(
                    "export completion differs from its verified source length",
                ));
            }
        }
        _ if step.start != 0 || step.parsed_upto != 0 || step.at_end => {
            return Err(StoreError::internal(
                "an export callback cannot acknowledge a partial byte cursor",
            ));
        }
        _ => {}
    }
    let refused = is_refusal(step);
    let previous = match previous {
        Some(old) if old.length < length && delivery.ordinal == 0 => None,
        Some(old) if old.length != length => {
            return Err(StoreError::internal(
                "export control belongs to another stored source length",
            ));
        }
        other => other,
    };
    if let Some(old) = previous
        && old.refused
    {
        if refused && old.last.body_hash == delivery.body_hash {
            return Ok(false);
        }
        return Err(StoreError::internal(
            "a refused immutable source cannot change its callback without a new source length",
        ));
    }
    let has_header = if let Some(old) = previous {
        let cursor = old.last.cursor().map_err(StoreError::internal)?;
        if refused {
            return Err(StoreError::internal(
                "an unreadable scan cannot replace a stored export callback prefix",
            ));
        }
        if delivery.ordinal <= cursor.last_ordinal {
            if delivery.ordinal == cursor.last_ordinal && delivery.prefix_hash != cursor.prefix_hash
            {
                return Err(StoreError::internal(
                    "export returned different data for a part already stored",
                ));
            }
            if matches!(delivery.source, ExportDeliverySource::Complete { .. })
                && delivery.ordinal != cursor.last_ordinal
            {
                return Err(StoreError::internal(
                    "export ended before returning all the parts already stored",
                ));
            }
            return Ok(false);
        }
        if matches!(old.last.source, ExportDeliverySource::Complete { .. }) {
            return Err(StoreError::internal(
                "a completed immutable export cannot acquire another callback",
            ));
        }
        cursor.advance(delivery).map_err(StoreError::internal)?;
        if step.reset {
            return Err(StoreError::internal(
                "an export continuation cannot reset committed callback effects",
            ));
        }
        old.has_header
    } else {
        polylogue_model::batch::ExportCursor::from_first(delivery).map_err(StoreError::internal)?;
        if !step.reset {
            return Err(StoreError::internal(
                "the first export callback must begin its parse",
            ));
        }
        delivery.source == ExportDeliverySource::ContainerHeader
    };
    if let ExportDeliverySource::Complete {
        item_count,
        delivery_count,
        ..
    } = delivery.source
    {
        let headers = u64::from(has_header);
        if delivery_count != delivery.ordinal
            || item_count.checked_add(headers) != Some(delivery.ordinal)
        {
            return Err(StoreError::internal(
                "export completion does not account for its committed callbacks",
            ));
        }
    }
    Ok(true)
}

#[cfg(test)]
mod tests;
