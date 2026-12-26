//! The two summary workers share ownership of each session in this index.

use super::{Connection, Result, ask::SummaryRequest, params};
use polylogue_model::LockExt;
use std::collections::HashMap;
use std::sync::{Arc, Condvar, Mutex};

#[derive(Default)]
pub(crate) struct SessionOwners {
    active: Mutex<HashMap<i64, Vec<SummaryRequest>>>,
    released: Condvar,
}

impl SessionOwners {
    /// A request for a busy session joins its existing work. This never
    /// waits on the foreground worker's thread.
    pub(super) fn claim(
        self: &Arc<Self>,
        pk: i64,
        requests: &mut Vec<SummaryRequest>,
    ) -> Option<Claim> {
        match self.active.locked().entry(pk) {
            std::collections::hash_map::Entry::Occupied(mut entry) => {
                entry.get_mut().retain(SummaryRequest::is_waited_for);
                entry.get_mut().append(requests);
                None
            }
            std::collections::hash_map::Entry::Vacant(entry) => {
                entry.insert(Vec::new());
                Some(Claim {
                    owners: Arc::clone(self),
                    pk,
                })
            }
        }
    }

    /// Only an explicit drain waits for another worker's claim. It holds
    /// neither a snapshot nor any earlier claims while it waits.
    pub(super) fn wait(&self, pk: i64) {
        drop(
            self.released
                .wait_while(self.active.locked(), |active| active.contains_key(&pk))
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        );
    }
}

/// Held from preflight through the last write's commit. An abandoned or
/// rejected computation also wakes the readers, which recheck the mark.
pub(crate) struct Claim {
    owners: Arc<SessionOwners>,
    pk: i64,
}

impl Claim {
    pub(super) fn pk(&self) -> i64 {
        self.pk
    }

    pub(crate) fn is_waited_for(&self) -> bool {
        self.owners.active.locked()[&self.pk]
            .iter()
            .any(SummaryRequest::is_waited_for)
    }
}

impl Drop for Claim {
    fn drop(&mut self) {
        let readers = self.owners.active.locked().remove(&self.pk).unwrap();
        self.owners.released.notify_all();
        for request in readers {
            request.answer(Ok(true));
        }
    }
}

/// Probe at most one checkpoint interval on each side of the change in
/// the order index. Count ties with the tail. This only affects scheduling:
/// even a fold forced back to the start has the whole allowance.
pub(super) fn short_tail(read: &Connection, pk: i64, from: &super::Key) -> Result<bool> {
    Ok(read
        .prepare_cached(
            "SELECT EXISTS(SELECT 1 FROM event INDEXED BY event_session_order
                 WHERE session_pk = ?1 AND session_order < ?2 LIMIT 1 OFFSET ?3)
             AND NOT EXISTS(SELECT 1 FROM event INDEXED BY event_session_order
                 WHERE session_pk = ?1 AND session_order >= ?2 LIMIT 1 OFFSET ?3)",
        )?
        .query_row(
            params![pk, from.order(), super::ordered::EVERY - 1],
            |row| row.get(0),
        )?)
}

/// Cap the estimate at the first item over the allowance. Charge at
/// least a KiB per row and account for the decoded payload of wide rows.
/// Messages, calls and events are counted in their indexes first, so a
/// session with more of them than the allowance opens none of their rows.
pub(super) fn estimate_kib(read: &Connection, pk: i64, budget: u64) -> Result<u64> {
    let mut kib = 0;
    for sql in [
        "SELECT count(*) FROM (SELECT 1 FROM message WHERE session_pk = ?1 LIMIT ?2)",
        "SELECT count(*) FROM (SELECT 1 FROM tool_call WHERE session_pk = ?1 LIMIT ?2)",
        "SELECT count(*) FROM (SELECT 1 FROM event WHERE session_pk = ?1 LIMIT ?2)",
    ] {
        kib += read
            .prepare_cached(sql)?
            .query_row(params![pk, budget - kib + 1], |row| row.get::<_, u64>(0))?;
        if kib > budget {
            return Ok(budget + 1);
        }
    }
    for sql in [
        "SELECT p.content_length / 1024 + p.data_length / 1024
         FROM event e JOIN event_parse p ON p.pk=e.statement_pk WHERE e.session_pk=?1",
        "SELECT 1 + b.content_length / 1024 + coalesce(b.data_length, 0) / 1024
                  + coalesce(t.length, 0) / 1024
         FROM message m CROSS JOIN block b ON b.message_pk = m.pk
         LEFT JOIN text t ON t.id = b.text_id WHERE m.session_pk = ?1",
    ] {
        let mut statement = read.prepare_cached(sql)?;
        let mut charges = statement.query([pk])?;
        while let Some(charge) = charges.next()? {
            kib += charge.get::<_, u64>(0)?;
            if kib > budget {
                return Ok(budget + 1);
            }
        }
    }
    Ok(kib.max(1))
}
