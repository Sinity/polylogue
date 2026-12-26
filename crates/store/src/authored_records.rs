//! Authored records: the stored requests with their outcomes and effects.
//! Literal deliveries come directly from their committed body, and
//! restored records apply recorded effects without selecting targets,
//! families or statements again.
pub(crate) mod lines;
mod records;
#[cfg(test)]
pub(crate) mod test_db;
#[cfg(test)]
mod tests;
#[cfg(test)]
pub(crate) use records::declared_rows;
pub(crate) use records::{
    capture, delivery_events, insert_delivery, insert_delivery_event, insert_saved_result,
};
pub(crate) use records::{delivery_from, known_delivery};

use crate::OptionExt as _;
use crate::{Result, StoreError};
use polylogue_model::authored::{AuthoredEffect, DeliveryChange, PreparedRequest};
use polylogue_model::user::{UserOutcome, UserRequest, UserWrite};
use rusqlite::{Connection, OptionalExtension, Transaction, params};

/// Live events take effect in archive commit order. Transferred history can
/// arrive in any order, so its event times and request IDs order its display.
macro_rules! event_order {
    ($execution:literal, $alias:literal, $direction:literal) => {
        concat!(
            "CASE WHEN ",
            $execution,
            "='live' THEN ",
            $alias,
            ".commit_number ELSE 0 END",
            $direction,
            ", ",
            $alias,
            ".at",
            $direction,
            ", ",
            $alias,
            ".request",
            $direction
        )
    };
}
pub(crate) use event_order;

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
    Ok(stored_request_with_hash(conn, id)?.map(|(prepared, _)| prepared))
}

/// [`stored_request`] with the identity hash committed with it. The stored
/// hash is the request's identity: decoding the body with a later model can
/// fill defaults the original intent never carried, so hashing the decoded
/// body again does not reproduce it, and must not turn an old request into a
/// conflict with every later caller that reads it.
fn stored_request_with_hash(
    conn: &Connection,
    id: &str,
) -> Result<Option<(PreparedRequest, Vec<u8>)>> {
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
    if prepared.request.id != id {
        return Err(StoreError::stored_data(format!(
            "request row {id} holds request {}",
            prepared.request.id
        )));
    }
    Ok(Some((prepared, hash)))
}

pub(crate) fn portable_request(conn: &Connection, id: &str) -> Result<Option<PreparedRequest>> {
    stored_request(conn, id)?
        .map(|receipt| lines::portable(conn, receipt))
        .transpose()
}

/// The existing request row owns the original outcome and immutable effect.
pub(crate) fn known_request(
    conn: &Connection,
    request: &UserRequest,
) -> Result<Option<PreparedRequest>> {
    match stored_request_with_hash(conn, &request.id)? {
        None => Ok(None),
        Some((prepared, stored)) => {
            if stored.as_slice() != request_hash(request)? {
                return Err(StoreError::Conflict(request.id.clone()));
            }
            Ok(Some(prepared))
        }
    }
}

/// Checks a recorded request's internal consistency without applying it.
pub fn validate(prepared: &PreparedRequest) -> Result<()> {
    lines::validate(prepared)?;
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
        let rows = crate::selection::decode_saved_result_body(&kept.id, &save.rows_json)?
            .rows
            .len() as u64;
        if parts.request != prepared.request.id
            || parts.repeat
            || parts.saved_rows.result
                != (polylogue_model::Reference::Result {
                    id: kept.id.clone(),
                    row: None,
                })
                .to_string()
            || parts.saved_rows.at != prepared.request.at
            || parts.saved_rows.rows != rows
            || (save.watch.is_some() && parts.watch.is_none())
            || (parts.watch.is_some() && save.name.is_none())
            || prepared.outcome.id != prepared.request.id
            || kept.name != save.name
            || kept.query != save.query
            || kept.origin != save.origin
            // The kept-effect header is read back from the millisecond column.
            || kept.ran_at.unix_ms() != prepared.request.at.unix_ms()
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
    // A change stored when each repeated its record's history can hold other
    // requests' events. The request owns the delivery body and what it added.
    let expected = crate::user_writes::literal_deliveries(&prepared.request);
    if !expected.is_empty() {
        let mut effect = prepared.effect.clone();
        for change in &mut effect.deliveries {
            change.delivery.events.clear();
        }
        let message = std::mem::take(&mut effect.annotations);
        let own_message = match (&prepared.request.write, message.as_slice()) {
            (UserWrite::Send { .. }, [message]) => message.id == prepared.request.id,
            (UserWrite::Send { .. }, _) => false,
            (_, message) => message.is_empty(),
        };
        if !own_message
            || effect
                != (AuthoredEffect {
                    deliveries: expected,
                    ..AuthoredEffect::default()
                })
            || prepared.outcome
                != (UserOutcome {
                    id: prepared.request.id.clone(),
                    repeat: false,
                })
        {
            return Err(StoreError::internal(
                "delivery effect differs from its committed request",
            ));
        }
    }
    crate::notices::validate(prepared)?;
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
        let own = |event: &&T| identity(event) == request;
        if !added.iter().all(|event| own(&event)) {
            return Err(StoreError::internal(
                "an authored change adds another request's event",
            ));
        }
        if !all.is_empty() && !all.iter().filter(own).eq(added) {
            return Err(StoreError::internal(
                "authored event additions disagree with their recorded history",
            ));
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

/// Inserts deliveries whose IDs this request makes: a known one is a conflict.
pub(crate) fn insert_new_deliveries(
    conn: &Connection,
    changes: &[DeliveryChange],
    counter: i64,
) -> Result<()> {
    for change in changes {
        let id = &change.delivery.id;
        if conn
            .prepare_cached("SELECT 1 FROM authored.delivery WHERE id=?1")?
            .exists([id])?
        {
            return Err(StoreError::Conflict(id.clone()));
        }
        insert_delivery(conn, &change.delivery, counter, false)?;
        for event in &change.added_events {
            insert_delivery_event(conn, id, event, counter)?;
        }
    }
    Ok(())
}

/// Restores a request a bundle carried. Its records keep their author and
/// state, and the actions among them never run on this host.
pub(crate) fn restore(
    tx: &Transaction<'_>,
    prepared: &PreparedRequest,
    counter: i64,
) -> Result<UserOutcome> {
    lines::validate_restore(tx, prepared)?;
    if let Some(known) = portable_request(tx, &prepared.request.id)? {
        if lines::extends(&known, prepared)? {
            let receipts = prepared
                .effect
                .line_receipts
                .as_ref()
                .ok_or_else(|| StoreError::Conflict(prepared.request.id.clone()))?;
            lines::restore(tx, &prepared.request.id, receipts)?;
        }
        let mut outcome = known.outcome;
        outcome.repeat = true;
        return Ok(outcome);
    }
    validate(prepared)?;
    records::restore(tx, &prepared.effect, counter)?;
    if let Some(receipts) = &prepared.effect.line_receipts {
        let mut native = prepared.clone();
        native.effect.line_receipts = None;
        insert_request(tx, &native, counter)?;
        lines::restore(tx, &prepared.request.id, receipts)?;
    } else {
        insert_request(tx, prepared, counter)?;
    }
    Ok(prepared.outcome.clone())
}

pub(crate) fn already_restored(conn: &Connection, prepared: &PreparedRequest) -> Result<bool> {
    lines::validate_restore(conn, prepared)?;
    Ok(match portable_request(conn, &prepared.request.id)? {
        Some(known) => !lines::extends(&known, prepared)?,
        None => false,
    })
}

pub(crate) fn insert_request(
    conn: &Connection,
    prepared: &PreparedRequest,
    counter: i64,
) -> Result<()> {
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
            portable_request(conn, &id)?.ok_or_else(|| StoreError::NotFound(id.clone()))?;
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
) -> Result<polylogue_model::notice::StoredPendingDelivery> {
    let record = records::delivery_from(conn, id)?;
    let metadata = record
        .signal
        .or_internal("delivery has no signal metadata")?;
    Ok(polylogue_model::notice::StoredPendingDelivery {
        id: record.id,
        at: record.at,
        pending_delivery: polylogue_model::notice::PendingDelivery {
            record: record.prepared,
            metadata,
        },
        events: crate::notices::events(conn, id)?,
    })
}
