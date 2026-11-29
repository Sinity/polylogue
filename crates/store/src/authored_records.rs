//! Authored records: the stored requests with their outcomes and effects.
//! Authored changes are fixed once. A saved query's preflight runs its request
//! in a savepoint on the authored writer's connection and rolls it back
//! ([`trial`]); literal deliveries come directly from their committed body;
//! restored records apply recorded effects without selecting targets,
//! families or claims again.
mod records;
#[cfg(test)]
pub(crate) mod test_db;
#[cfg(test)]
pub(crate) use records::declared_rows;
pub(crate) use records::{
    capture, delivery_events_from, insert_delivery, insert_delivery_event, insert_kept,
};

use crate::{OptionExt as _, ResultExt as _};
use crate::{Result, StoreError};
use polylogue_model::authored::PreparedRequest;
use polylogue_model::user::{UserOutcome, UserRequest, UserWrite};
use rusqlite::{Connection, OptionalExtension, Transaction, params};

/// A retry is the same request when its accepting machine and authored intent
/// match; a retry timestamp does not change the committed request. Stored requests
/// keep this hash, so its bytes carry no tag.
pub(crate) fn request_hash(request: &UserRequest) -> Result<[u8; 32]> {
    let canonical = canonical_json::canonical_json(&(
        &request.machine,
        &request.authorship,
        request.write.intent(),
    ))
    .map_err(crate::encoding::identity_encoding)?;
    Ok(*blake3::hash(&canonical).as_bytes())
}
pub(crate) fn pack(value: &impl serde::Serialize) -> Result<Vec<u8>> {
    Ok(crate::encoding::pack_bytes(&serde_json::to_vec(value)?)?)
}

/// The stored request with its outcome and effect. A request whose outcome
/// and effect were not yet written is incomplete.
pub(crate) fn stored_request(conn: &Connection, id: &str) -> Result<Option<PreparedRequest>> {
    let stored = conn
        .query_row(
            "SELECT content_hash,request,outcome,effect FROM authored.request WHERE id=?1",
            [id],
            |row| <(Vec<u8>, Vec<u8>, Option<Vec<u8>>, Option<Vec<u8>>)>::try_from(row),
        )
        .optional()?;
    let Some((hash, body, outcome, effect)) = stored else {
        return Ok(None);
    };
    let missing = || StoreError::internal(format!("request {id} has no complete recorded outcome"));
    let prepared = PreparedRequest {
        request: crate::encoding::unpack_json(&body)?,
        outcome: crate::encoding::unpack_json(&outcome.ok_or_else(missing)?)?,
        effect: crate::encoding::unpack_json(&effect.ok_or_else(missing)?)?,
    };
    if prepared.request.id != id || hash.as_slice() != request_hash(&prepared.request)? {
        return Err(StoreError::Conflict(id.into()));
    }
    if prepared.outcome.pending {
        return Err(StoreError::internal("pending is not a confirmed outcome"));
    }
    Ok(Some(prepared))
}

/// The existing request row owns the original outcome and immutable effect.
pub(crate) fn known_request(
    conn: &Connection,
    request: &UserRequest,
) -> Result<Option<PreparedRequest>> {
    match stored_request(conn, &request.id)? {
        None => Ok(None),
        Some(prepared) => {
            if request_hash(&prepared.request)? != request_hash(request)? {
                return Err(StoreError::Conflict(request.id.clone()));
            }
            Ok(Some(prepared))
        }
    }
}

/// Runs `visit` on the authored writer's connection inside a savepoint that is
/// always rolled back, so a preflight sees the archive with its own request
/// applied and writes nothing.
pub(crate) fn trial<T>(
    authored: &Connection,
    visit: impl FnOnce(&Connection) -> Result<T>,
) -> Result<T> {
    authored.execute_batch("SAVEPOINT trial")?;
    let result = visit(authored);
    authored.execute_batch("ROLLBACK TO trial; RELEASE trial")?;
    result
}

/// Checks a recorded request's internal consistency without applying it.
pub fn validate(prepared: &PreparedRequest) -> Result<()> {
    if let UserWrite::Save(save) = &prepared.request.write {
        let parts = save
            .outcomes
            .as_ref()
            .or_internal("recorded Save has no resolved outcomes")?;
        let [kept] = prepared.effect.saved_rows.as_slice() else {
            return Err(StoreError::internal(
                "recorded Save must carry one kept effect",
            ));
        };
        crate::selection::decode_kept_body(&kept.id, &save.rows_json)?;
        let rows: serde_json::Value = serde_json::from_str(&save.rows_json)?;
        if parts.request != prepared.request.id
            || parts.repeat
            || parts.pending
            || parts.saved_rows.result != format!("result:{}", kept.id)
            || parts.saved_rows.at != kept.ran_at
            || Some(parts.saved_rows.rows) != rows["rows"].as_array().map(|rows| rows.len() as u64)
            || (save.watch.is_some() && parts.watch.is_none())
            || (parts.watch.is_some() && save.name.is_none())
            || prepared.outcome.id != prepared.request.id
            || kept.name != save.name
            || kept.query != save.query
            || kept.ran_at != prepared.request.at
            || kept.read_position != save.read_position
            || kept.rows_json != save.rows_json
        {
            return Err(StoreError::internal(
                "recorded Save outcomes differ from its kept effect",
            ));
        }
        for (id, name, created, kind) in parts
            .saved
            .iter()
            .map(|part| {
                (
                    &part.id,
                    &part.name,
                    part.new_revision,
                    polylogue_model::annotation::AnnotationKind::SavedQuery,
                )
            })
            .chain(parts.watch.iter().map(|part| {
                (
                    &part.id,
                    &part.name,
                    part.new_rule,
                    polylogue_model::annotation::AnnotationKind::Signal,
                )
            }))
        {
            if id.is_empty()
                || Some(name) != save.name.as_ref()
                || (created
                    && !prepared.effect.annotations.iter().any(|fact| {
                        fact.id == *id && fact.kind == kind && fact.key.as_ref() == Some(name)
                    }))
            {
                return Err(StoreError::internal(
                    "recorded Save has inconsistent annotation outcomes",
                ));
            }
        }
        if parts.saved.as_ref().is_some_and(|part| part.revision == 0) {
            return Err(StoreError::internal("saved revision numbers start at one"));
        }
    }
    // Restored records can include later events written by other requests.
    // The request still owns its delivery body and its own delivery receipt.
    if let Some(expected) = crate::user_writes::prepare_delivery(&prepared.request) {
        let mut effect = prepared.effect.clone();
        for change in &mut effect.deliveries {
            change
                .delivery
                .events
                .retain(|event| event.request == prepared.request.id);
        }
        if effect != expected.effect || prepared.outcome != expected.outcome {
            return Err(StoreError::internal(
                "delivery effect differs from its committed request",
            ));
        }
    }
    crate::signals::validate(prepared)?;
    for fact in &prepared.effect.annotations {
        fact.validate().map_err(crate::StoreError::internal)?;
    }
    fn events<T: PartialEq>(
        all: &[T],
        added: &[T],
        request: &str,
        identity: impl Fn(&T) -> &str,
    ) -> Result<()> {
        let mut seen = std::collections::HashSet::new();
        for event in all {
            let id = identity(event);
            if id.is_empty() || !seen.insert(id) {
                return Err(StoreError::internal(
                    "authored history has a duplicate or empty request identity",
                ));
            }
        }
        for event in added {
            if identity(event) != request || !all.contains(event) {
                return Err(StoreError::internal(
                    "authored event additions disagree with their recorded history",
                ));
            }
        }
        Ok(())
    }
    for change in &prepared.effect.deliveries {
        events(
            &change.delivery.events,
            &change.added_events,
            &prepared.request.id,
            |e| &e.request,
        )?;
    }
    for change in &prepared.effect.chats {
        events(
            &change.action.events,
            &change.added_events,
            &prepared.request.id,
            |e| &e.request,
        )?;
    }
    for change in &prepared.effect.import_jobs {
        events(
            &change.job.events,
            &change.added_events,
            &prepared.request.id,
            |e| &e.request,
        )?;
    }
    Ok(())
}

/// A literal delivery's ID is new: it is checked before the request applies.
pub(crate) fn require_new_delivery(conn: &Connection, id: &str) -> Result<()> {
    if conn
        .prepare_cached("SELECT 1 FROM authored.delivery WHERE id=?1")?
        .exists([id])?
    {
        return Err(StoreError::Conflict(id.into()));
    }
    Ok(())
}

/// Applies a prepared request's recorded effect as it is; no selection or
/// domain precondition runs again. A repeat of a stored request changes nothing.
pub(crate) fn apply(tx: &Connection, prepared: &PreparedRequest, counter: i64) -> Result<()> {
    if let Some(known) = known_request(tx, &prepared.request)? {
        return if known == *prepared {
            Ok(())
        } else {
            Err(StoreError::Conflict(prepared.request.id.clone()))
        };
    }
    if prepared.outcome.pending {
        return Err(StoreError::internal("pending is not a confirmed outcome"));
    }
    validate(prepared)?;
    records::apply(tx, &prepared.effect, counter, false)?;
    insert_request(tx, prepared, counter)
}

/// Restores a request a bundle carried. Its records keep their author and
/// state, and the actions among them never run on this host.
pub(crate) fn restore(
    tx: &Transaction<'_>,
    prepared: &PreparedRequest,
    counter: i64,
) -> Result<UserOutcome> {
    if let Some(known) = stored_request(tx, &prepared.request.id)? {
        if known != *prepared {
            return Err(StoreError::Conflict(prepared.request.id.clone()));
        }
        let mut outcome = known.outcome;
        outcome.repeat = true;
        return Ok(outcome);
    }
    if prepared.outcome.pending {
        return Err(StoreError::internal("pending is not a restorable outcome"));
    }
    validate(prepared)?;
    records::apply(tx, &prepared.effect, counter, true)?;
    insert_request(tx, prepared, counter)?;
    Ok(prepared.outcome.clone())
}

fn insert_request(conn: &Connection, prepared: &PreparedRequest, counter: i64) -> Result<()> {
    conn.execute("INSERT INTO authored.request(id,content_hash,created_at,request,outcome,effect,commit_number) VALUES(?1,?2,?3,?4,?5,?6,?7)",params![prepared.request.id,&request_hash(&prepared.request)?[..],prepared.request.at.unix_ms(),pack(&prepared.request)?,pack(&prepared.outcome)?,pack(&prepared.effect)?,counter])?;
    Ok(())
}

/// Streams stored requests in write order.
pub(crate) fn visit(
    conn: &Connection,
    accept: &mut dyn FnMut(&PreparedRequest) -> Result<()>,
) -> Result<()> {
    let mut statement =
        conn.prepare("SELECT id FROM authored.request ORDER BY commit_number,created_at,id")?;
    let ids = statement
        .query_map([], |row| row.get::<_, String>(0))?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    for id in ids {
        let prepared =
            stored_request(conn, &id)?.ok_or_else(|| StoreError::NotFound(id.clone()))?;
        accept(&prepared)?;
    }
    Ok(())
}
impl crate::Reader<'_> {
    pub fn visit_authored(
        &self,
        accept: &mut dyn FnMut(&PreparedRequest) -> Result<()>,
    ) -> Result<()> {
        visit(self.conn()?, accept)
    }
}

/// One notice delivery with its evaluation and recorded events.
pub(crate) fn pending_delivery(
    conn: &Connection,
    id: &str,
) -> Result<polylogue_model::signal::StoredPendingDelivery> {
    let record = records::delivery_from(conn, id)?;
    let metadata = record
        .signal
        .or_internal("delivery has no signal metadata")?;
    Ok(polylogue_model::signal::StoredPendingDelivery {
        id: record.id,
        at: record.at,
        pending_delivery: polylogue_model::signal::PendingDelivery {
            record: record.prepared,
            metadata,
        },
        events: crate::signals::events(conn, id)?,
    })
}
