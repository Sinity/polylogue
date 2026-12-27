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
}

/// All deliveries of a commit become visible together. Their notice metadata
/// is immutable, even when receipts arrive or historical deliveries are imported.
/// Keep the maxima for one evaluator, advancing only after reading the entire cut.
#[derive(Default)]
pub struct LastFirings {
    through: Option<(String, i64)>,
    times: std::collections::BTreeMap<String, i64>,
}

impl LastFirings {
    pub fn read(
        &mut self,
        reader: &Reader<'_>,
    ) -> Result<&std::collections::BTreeMap<String, i64>> {
        let position = reader.read_position()?;
        let after = self.through.as_ref().and_then(|(instance, through)| {
            (instance == &position.index_instance && *through <= position.authored)
                .then_some(*through)
        });
        if after == Some(position.authored) {
            return Ok(&self.times);
        }
        let mut changes = std::collections::BTreeMap::new();
        let mut query = reader
            .conn()?
            .prepare_cached(include_str!("notices/firings.sql"))?;
        let mut rows = query.query([after.unwrap_or(-1)])?;
        while let Some(row) = rows.next()? {
            let body: Vec<u8> = row.get(0)?;
            let metadata: polylogue_model::notice::Metadata = crate::encoding::unpack_json(&body)?;
            let fired = metadata.delivery.fired;
            let at = changes.entry(fired.rule_name).or_insert(fired.at);
            *at = (*at).max(fired.at);
        }
        if after.is_none() {
            self.times.clear();
        }
        for (rule, time) in changes {
            let at = self.times.entry(rule).or_insert(time);
            *at = (*at).max(time);
        }
        self.through = Some((position.index_instance, position.authored));
        Ok(&self.times)
    }
}
