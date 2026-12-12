//! Receiving identity for immutable import members.

use crate::source_read::ReadRoute;
use crate::{Batch, ConnExt as _, Observation, Result};
use rusqlite::{Connection, params};

/// Positions are ordered from the submitted container to the member.
fn positions(observation: &Observation) -> Vec<(String, u64)> {
    let mut positions = Vec::new();
    let mut place = observation.container.as_ref();
    while let Some(member) = place {
        positions.push((member.container.to_string(), member.position));
        place = member.within.as_deref();
    }
    positions.reverse();
    positions
}

pub(super) fn details(batch: &Batch) -> Result<Option<String>> {
    let Some(observation) = &batch.observation else {
        return Ok(None);
    };
    if batch
        .capture_read
        .as_ref()
        .is_some_and(|read| read.route == ReadRoute::NativeCapture)
        || (!batch.input.route.is_imported() && observation.import.is_none())
    {
        return Ok(None);
    }
    let mut details = serde_json::json!({"import_container": positions(observation)});
    // A standalone file can be acquired without package membership. Only
    // an actual member supplies the object consumed by asset discovery.
    if let Some(member) = &observation.import {
        details["import"] = serde_json::to_value(member)?;
        if let Some(format) = &member.format {
            details["import_format"] = format.clone().into();
        }
    }
    Ok(Some(serde_json::to_string(&details)?))
}

/// Called under the admission transaction once the stored body is proved.
/// A retry can reuse the receiving observation only for this exact member.
pub(super) fn repeated(tx: &Connection, batch: &Batch) -> Result<bool> {
    let Some(observation) = &batch.observation else {
        return Ok(false);
    };
    let Some(details) = details(batch)? else {
        return Ok(false);
    };
    let source_read = batch
        .capture_read
        .as_ref()
        .map(|read| {
            serde_json::to_string(&serde_json::json!({
                "version": read.version,
                "route": read.route,
                "source": read.source,
                "range": read.range,
                "hash": read.hash,
            }))
        })
        .transpose()?;
    // A receipt without an exact container path retains its own identity.
    // Shared bytes or a unique display name cannot prove a missing position.
    tx.scalar(
        "SELECT EXISTS(SELECT 1 FROM inputs.observation o
         WHERE o.input=?1 AND o.machine=?2 AND o.path_bytes=?3
           AND o.kind='imported' AND o.length=?4
           AND o.revision=(SELECT max(number) FROM inputs.revision WHERE input=?1)
           AND json_extract(o.details_json,'$.import_container')=json_extract(?5,'$.import_container')
           AND json_extract(o.details_json,'$.import') IS json_extract(?5,'$.import')
           AND json_extract(o.details_json,'$.import_format') IS json_extract(?5,'$.import_format')
           AND json_extract(o.details_json,'$.capture_read.route') IS NOT 'native_capture'
           AND (?6 IS NULL OR (?4>0 AND json_type(o.details_json,'$.capture_read') IS NULL) OR (
                json_extract(o.details_json,'$.capture_read.version')=json_extract(?6,'$.version')
                AND json_extract(o.details_json,'$.capture_read.route')=json_extract(?6,'$.route')
                AND json_extract(o.details_json,'$.capture_read.source')=json_extract(?6,'$.source')
                AND json_extract(o.details_json,'$.capture_read.range')=json_extract(?6,'$.range')
                AND json_extract(o.details_json,'$.capture_read.hash')=json_extract(?6,'$.hash')
           )))",
        params![
            batch.input.id,
            observation.machine,
            observation.path_bytes,
            batch.length as i64,
            details,
            source_read,
        ],
    )
}
