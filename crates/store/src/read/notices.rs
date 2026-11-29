use super::Reader;
use crate::Result;
use crate::row::Rows as _;
use polylogue_model::notice::{Checkpoint, StoredPendingDelivery};

impl Reader<'_> {
    pub fn notice_checkpoint(&self, evaluator: &str) -> Result<Option<Checkpoint>> {
        crate::notices::checkpoint(self.conn()?, evaluator)
    }

    /// Every stored notice delivery with its evaluation, oldest first.
    pub fn visit_notices(
        &self,
        mut visit: impl FnMut(StoredPendingDelivery) -> Result<()>,
    ) -> Result<()> {
        let conn = self.conn()?;
        let ids: Vec<String> = conn.values(
            "SELECT id FROM authored.delivery WHERE notice IS NOT NULL ORDER BY at,id",
            [],
        )?;
        for id in ids {
            visit(crate::authored_records::pending_delivery(conn, &id)?)?;
        }
        Ok(())
    }

    /// When each signal rule, by name, last fired: the evaluator's latest
    /// firing time in the stored deliveries.
    pub fn last_firings(&self) -> Result<std::collections::BTreeMap<String, i64>> {
        let conn = self.conn()?;
        let ids: Vec<String> = conn.values(
            "SELECT id FROM authored.delivery WHERE notice IS NOT NULL",
            [],
        )?;
        let mut last = std::collections::BTreeMap::new();
        for id in ids {
            let Some(metadata) = crate::notices::metadata(conn, &id)? else {
                continue;
            };
            let fired = metadata.delivery.fired;
            let at = last.entry(fired.rule_name).or_insert(fired.at);
            *at = (*at).max(fired.at);
        }
        Ok(last)
    }
}
