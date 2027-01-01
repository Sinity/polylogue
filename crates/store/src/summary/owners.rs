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

const CALLS: &str = "SELECT count(*) FROM (SELECT 1 FROM tool_call WHERE session_pk = ?1 LIMIT ?2)";

/// A grouped-call refresh never materializes event or message payloads.
pub(super) fn calls_kib(read: &Connection, pk: i64, budget: u64) -> Result<u64> {
    Ok(read
        .prepare_cached(CALLS)?
        .query_row(params![pk, budget + 1], |row| row.get(0))?)
}

/// Cap the estimate at the first item over the allowance. Charge at
/// least a KiB per row and account for the decoded payload of wide rows.
/// If the row counts alone already need over half the allowance, two
/// such folds cannot run together. Reserve the worker's entire share
/// instead of opening the old payloads just to see if a smaller job fits.
/// Also bound the work spent deciding whether to share a batch. Lending
/// more memory to a background worker must not make it inspect every old
/// payload in a long session on each append.
pub(super) fn estimate_kib(read: &Connection, pk: i64, budget: u64) -> Result<u64> {
    let mut kib = 0;
    // Half the normal foreground share. Larger folds already run on
    // the background worker and can take its batch to themselves.
    const SHARE_ROWS: u64 = (crate::memory::SUMMARY_WORK >> 10) / 8 / 2;
    let shared = (budget / 2).min(SHARE_ROWS);
    // A previous publication can only make us reserve more. A rewrite
    // may have shortened this session, so never use these figures to
    // share memory. Without a large prior count, measure the current cut.
    if read
        .prepare_cached(
            "SELECT EXISTS(SELECT 1 FROM session WHERE pk=?1 AND
         coalesce(message_count,0) + coalesce(tool_call_count,0) > ?2)",
        )?
        .query_row(params![pk, shared], |r| r.get::<_, bool>(0))?
    {
        return Ok(budget + 1);
    }
    for sql in [
        "SELECT count(*) FROM (SELECT 1 FROM message WHERE session_pk = ?1 LIMIT ?2)",
        CALLS,
        "SELECT count(*) FROM (SELECT 1 FROM event WHERE session_pk = ?1 LIMIT ?2)",
    ] {
        kib += read
            .prepare_cached(sql)?
            .query_row(params![pk, shared - kib + 1], |row| row.get::<_, u64>(0))?;
        if kib > shared {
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
