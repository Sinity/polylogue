//! The authored writer owns a line's accepted child results. Restored
//! records establish this relation only through the recorded exact digest.
use super::{PreparedRequest, stored_request};
use crate::{ConnExt as _, Result, StoreError};
use polylogue_model::authored::{LineStep, LineStepDigests};
use polylogue_model::{
    BlobHash,
    authorship::Authorship,
    user::{UserRequest, UserWrite},
};
use rusqlite::{Connection, params};

pub(crate) fn begin(conn: &Connection, line: &str) -> Result<()> {
    conn.execute(
        "INSERT INTO authored.line_receipt_owner(line,continues_here) VALUES(?1,1)",
        [line],
    )?;
    Ok(())
}

pub(crate) fn continues_here(conn: &Connection, line: &str) -> Result<Option<bool>> {
    conn.scalar_optional(
        "SELECT continues_here FROM authored.line_receipt_owner WHERE line=?1",
        [line],
    )
}

fn proof(receipt: &PreparedRequest) -> Result<BlobHash> {
    canonical_json::canonical_hash("polylogue-authored-step", receipt)
        .map(|hash| BlobHash(*hash.as_bytes()))
        .map_err(crate::encoding::identity_encoding)
}

fn declared_steps(write: &UserWrite) -> Option<&Vec<serde_json::Value>> {
    let UserWrite::ResolveLine { request, .. } = write else {
        return None;
    };
    request["arguments"]["steps"].as_array()
}

fn declared_step(write: &UserWrite, ordinal: u32) -> Option<&serde_json::Value> {
    declared_steps(write)?.get(ordinal.checked_sub(1)? as usize)
}

fn contains_step(write: &UserWrite, ordinal: u32) -> bool {
    declared_step(write, ordinal).is_some()
}

pub(crate) fn require_clear(conn: &Connection, request: &UserRequest) -> Result<()> {
    let Some(steps) = declared_steps(&request.write) else {
        return Err(StoreError::Conflict(request.id.clone()));
    };
    let mut occupied = conn.prepare_cached("SELECT 1 FROM authored.request WHERE id=?1")?;
    for ordinal in 1..=steps.len() {
        let id = LineStep::id_for(
            &request.id,
            u32::try_from(ordinal).map_err(StoreError::internal)?,
        );
        if occupied.exists([id])? {
            return Err(StoreError::Conflict(request.id.clone()));
        }
    }
    Ok(())
}

pub(crate) fn require_independent(conn: &Connection, request: &UserRequest) -> Result<()> {
    if let Some(step) = LineStep::of_id(&request.id)
        && let Some(local) = continues_here(conn, &step.line)?
        && let Some(parent) = stored_request(conn, &step.line)?
        && let Some(declared) = declared_step(&parent.request.write, step.ordinal)
    {
        // A live act can own the step ID through its delivery.
        use polylogue_model::delivery::{Control, DeliveryEvent, DeliverySender};
        let verb = declared["verb"].as_str();
        let owns_effect = match &request.write {
            UserWrite::Deliver(delivery) => {
                delivery.sender == DeliverySender::Act
                    && match (verb, delivery.event, delivery.control.as_ref()) {
                        (Some("answer"), DeliveryEvent::Control, Some(Control::Answer { .. }))
                        | (Some("interrupt"), DeliveryEvent::Control, Some(Control::Interrupt)) => {
                            true
                        }
                        (Some("resume"), DeliveryEvent::FirstTurn, None) => {
                            declared["in"].is_string()
                        }
                        (Some("send"), DeliveryEvent::FirstTurn, None) => delivery
                            .refs
                            .first()
                            .is_some_and(|target| target.starts_with("role:")),
                        (Some("send"), DeliveryEvent::Message, None) => delivery.chat.is_some(),
                        _ => false,
                    }
            }
            UserWrite::Send { .. } => verb == Some("send"),
            UserWrite::ChatDecideConversation { .. } => verb == Some("answer"),
            _ => false,
        };
        let owns_act = local
            && request.machine == parent.request.machine
            && request.authorship == parent.request.authorship
            && owns_effect;
        if !owns_act {
            return Err(StoreError::Conflict(request.id.clone()));
        }
    }
    Ok(())
}

fn binding(conn: &Connection, association: &LineStep) -> Result<Option<Vec<u8>>> {
    conn.scalar_optional(
        "SELECT digest FROM authored.line_step_receipt WHERE line=?1 AND ordinal=?2",
        params![association.line, association.ordinal],
    )
}

/// The stored result of a line's step, or `None` when this archive accepted
/// the line and the step has not run. A result its line does not own (lines
/// accepted before the ownership rows of December 2026) is a conflict.
pub(crate) fn step(
    conn: &Connection,
    association: &LineStep,
    machine: &str,
    authorship: &Authorship,
) -> Result<Option<Box<PreparedRequest>>> {
    let id = association.request_id();
    let line = stored_request(conn, &association.line)?
        .ok_or_else(|| StoreError::Conflict(association.line.clone()))?;
    if line.request.machine != machine
        || &line.request.authorship != authorship
        || !contains_step(&line.request.write, association.ordinal)
    {
        return Err(StoreError::Conflict(id));
    }
    let binding = binding(conn, association)?;
    let receipt = stored_request(conn, &id)?;
    if receipt.as_ref().is_some_and(|receipt| {
        receipt.request.machine != machine || &receipt.request.authorship != authorship
    }) {
        return Err(StoreError::Conflict(id));
    }
    match (binding, receipt) {
        (Some(digest), Some(receipt)) if proof(&receipt)?.0.as_slice() == digest => {
            Ok(Some(Box::new(receipt)))
        }
        (Some(_), Some(_)) => Err(StoreError::Conflict(id)),
        (Some(_), None) => Err(StoreError::NotFound(format!("recorded receipt for {id}"))),
        (None, None) if continues_here(conn, &association.line)? == Some(true) => Ok(None),
        (None, None) => Err(StoreError::NotFound(format!("recorded receipt for {id}"))),
        (None, Some(_)) => Err(StoreError::Conflict(id)),
    }
}

pub(crate) fn bind(conn: &Connection, association: &LineStep, id: &str) -> Result<()> {
    let receipt = stored_request(conn, id)?.ok_or_else(|| StoreError::NotFound(id.into()))?;
    conn.execute(
        "INSERT INTO authored.line_step_receipt(line,ordinal,digest) VALUES(?1,?2,?3)",
        params![
            association.line,
            association.ordinal,
            proof(&receipt)?.0.as_slice()
        ],
    )?;
    Ok(())
}

pub(super) fn validate(receipt: &PreparedRequest) -> Result<()> {
    if let Some(line) = &receipt.effect.line_receipts
        && (!matches!(receipt.request.write, UserWrite::ResolveLine { .. })
            || !line
                .steps
                .keys()
                .all(|n| contains_step(&receipt.request.write, *n)))
    {
        return Err(StoreError::Conflict(receipt.request.id.clone()));
    }
    Ok(())
}

pub(super) fn validate_restore(conn: &Connection, receipt: &PreparedRequest) -> Result<()> {
    validate(receipt)?;
    if let Some(step) = LineStep::of_id(&receipt.request.id) {
        if let Some(expected) = binding(conn, &step)? {
            if proof(receipt)?.0.as_slice() != expected {
                return Err(StoreError::Conflict(receipt.request.id.clone()));
            }
        } else if continues_here(conn, &step.line)? == Some(true)
            && let Some(parent) = stored_request(conn, &step.line)?
            && contains_step(&parent.request.write, step.ordinal)
            && stored_request(conn, &receipt.request.id)?.as_ref() != Some(receipt)
        {
            return Err(StoreError::Conflict(receipt.request.id.clone()));
        }
    }
    if let Some(line) = &receipt.effect.line_receipts {
        for (ordinal, digest) in &line.steps {
            let id = LineStep::id_for(&receipt.request.id, *ordinal);
            if let Some(child) = stored_request(conn, &id)?
                && (child.request.machine != receipt.request.machine
                    || child.request.authorship != receipt.request.authorship
                    || proof(&child)? != *digest)
            {
                return Err(StoreError::Conflict(id));
            }
        }
    }
    Ok(())
}

pub(super) fn portable(conn: &Connection, mut receipt: PreparedRequest) -> Result<PreparedRequest> {
    if matches!(receipt.request.write, UserWrite::ResolveLine { .. })
        && continues_here(conn, &receipt.request.id)?.is_some()
    {
        let mut query = conn.prepare_cached(
            "SELECT ordinal,digest FROM authored.line_step_receipt WHERE line=?1 ORDER BY ordinal",
        )?;
        let rows = query.query_map([&receipt.request.id], |row| {
            Ok((row.get::<_, u32>(0)?, row.get::<_, Vec<u8>>(1)?))
        })?;
        let mut steps = std::collections::BTreeMap::new();
        for row in rows {
            let (ordinal, digest) = row?;
            let digest = BlobHash(crate::row::decode_hash(1, digest)?);
            steps.insert(ordinal, digest);
        }
        receipt.effect.line_receipts = Some(LineStepDigests { steps });
    }
    Ok(receipt)
}

/// New seals on an otherwise identical portable line extend its results.
/// Once recorded, a step's digest cannot be changed by another copy.
pub(super) fn extends(known: &PreparedRequest, incoming: &PreparedRequest) -> Result<bool> {
    if known == incoming {
        return Ok(false);
    }
    let conflict = || StoreError::Conflict(incoming.request.id.clone());
    let Some(next) = &incoming.effect.line_receipts else {
        let mut portable = known.clone();
        portable.effect.line_receipts = None;
        return if portable == *incoming {
            Ok(false)
        } else {
            Err(conflict())
        };
    };
    let mut compared = incoming.clone();
    compared.effect.line_receipts = known.effect.line_receipts.clone();
    if compared != *known {
        return Err(conflict());
    }
    let Some(previous) = &known.effect.line_receipts else {
        return Ok(true);
    };
    for (ordinal, digest) in &next.steps {
        if previous
            .steps
            .get(ordinal)
            .is_some_and(|known| known != digest)
        {
            return Err(conflict());
        }
    }
    Ok(next
        .steps
        .keys()
        .any(|ordinal| !previous.steps.contains_key(ordinal)))
}

pub(super) fn restore(conn: &Connection, line: &str, receipts: &LineStepDigests) -> Result<()> {
    if continues_here(conn, line)? == Some(true) {
        return Err(StoreError::Conflict(line.into()));
    }
    conn.execute(
        "INSERT INTO authored.line_receipt_owner(line,continues_here) VALUES(?1,0) ON CONFLICT DO NOTHING",
        [line],
    )?;
    let mut insert = conn.prepare_cached(
        "INSERT INTO authored.line_step_receipt(line,ordinal,digest) VALUES(?1,?2,?3)
         ON CONFLICT DO NOTHING",
    )?;
    for (ordinal, digest) in &receipts.steps {
        insert.execute(params![line, ordinal, digest.0.as_slice()])?;
    }
    Ok(())
}
