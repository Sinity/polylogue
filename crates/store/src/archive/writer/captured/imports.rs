//! Receiving identity for immutable import members.

use crate::source_read::ReadRoute;
use crate::{Batch, ConnExt as _, InContainer, Observation, Result};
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
    let member = observation.import.as_ref();
    Ok(Some(serde_json::to_string(&serde_json::json!({
        "import": member,
        "import_format": member.and_then(|member| member.format.as_deref()),
        "import_container": positions(observation),
    }))?))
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
    let empty_read = batch
        .capture_read
        .as_ref()
        .filter(|_| batch.length == 0)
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
    let (exact, unbound): (bool, i64) = tx
        .prepare_cached(
            "SELECT coalesce(max(json_extract(o.details_json,'$.import_container')
                             = json_extract(?5,'$.import_container')),0),
                count(*) FILTER (WHERE json_type(o.details_json,'$.import_container') IS NULL)
         FROM inputs.observation o
         WHERE o.input=?1 AND o.machine=?2 AND o.path_bytes=?3
           AND o.kind='imported' AND o.length=?4 AND o.revision IS NOT NULL
           AND json_extract(o.details_json,'$.import') IS json_extract(?5,'$.import')
           AND json_extract(o.details_json,'$.import_format') IS json_extract(?5,'$.import_format')
           AND json_extract(o.details_json,'$.capture_read.route') IS NOT 'native_capture'
           AND (?6 IS NULL OR (
                json_extract(o.details_json,'$.capture_read.version')=json_extract(?6,'$.version')
                AND json_extract(o.details_json,'$.capture_read.route')=json_extract(?6,'$.route')
                AND json_extract(o.details_json,'$.capture_read.source')=json_extract(?6,'$.source')
                AND json_extract(o.details_json,'$.capture_read.range')=json_extract(?6,'$.range')
                AND json_extract(o.details_json,'$.capture_read.hash')=json_extract(?6,'$.hash')
           ))",
        )?
        .query_row(
            params![
                batch.input.id,
                observation.machine,
                observation.path_bytes,
                batch.length as i64,
                details,
                empty_read,
            ],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )?;
    if exact {
        return Ok(true);
    }
    if unbound != 1 {
        return Ok(false);
    }
    let Some(place) = &observation.container else {
        return Ok(true);
    };
    legacy_position_is_unique(tx, &batch.input.id, place)
}

/// An older receipt omits positions. A complete listing with a unique path
/// at each level can prove a binding. Missing entries might be occurrences
/// that the old walker skipped, so an incomplete listing proves no binding.
fn legacy_position_is_unique(tx: &Connection, input: &str, member: &InContainer) -> Result<bool> {
    let mut level = Some(member);
    let mut nested: Option<&[u8]> = None;
    while let Some(place) = level {
        let Ok(name) = std::str::from_utf8(&place.path_bytes) else {
            return Ok(false);
        };
        // The old display can map escaped bytes or two nesting paths to
        // the same string. Only reuse a receipt when that is ruled out.
        if name.contains('%') || name.contains("!/") {
            return Ok(false);
        }
        let unique: bool = tx.scalar(
            "SELECT count(*)=?2
                 AND count(*) FILTER (WHERE path_bytes=?3)=1
                 AND count(*) FILTER (WHERE path_bytes=?3 AND position=?4
                        AND input IS ?5 AND nested IS ?6)=1
                 AND count(*) FILTER (WHERE instr(path_bytes,x'212f')>0)=0
             FROM inputs.container_member WHERE container=?1",
            params![
                &place.container.0[..],
                place.member_count as i64,
                place.path_bytes,
                place.position as i64,
                nested.is_none().then_some(input),
                nested,
            ],
        )?;
        if !unique {
            return Ok(false);
        }
        nested = Some(&place.container.0[..]);
        level = place.within.as_deref();
    }
    Ok(true)
}
