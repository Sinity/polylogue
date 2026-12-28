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

/// The authored commit `through` names, if this read continues from it: the
/// index is the same and the read is not at an earlier commit.
fn followed(
    through: Option<&(String, i64)>,
    position: &polylogue_model::ReadPosition,
) -> Option<i64> {
    let (instance, through) = through?;
    (instance == &position.index_instance && *through <= position.authored).then_some(*through)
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
        let after = followed(self.through.as_ref(), &position);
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

/// The session and search briefs with a stored `not_sent` event. No other
/// brief can have that outcome, and time alone never gives it one; an event
/// that outranks it can still give a brief here another outcome. Events are
/// only ever added, so each is read once.
#[derive(Default)]
pub struct UnsentBriefs {
    through: Option<(String, i64)>,
    ids: std::collections::BTreeSet<String>,
}

impl UnsentBriefs {
    pub fn read(&mut self, reader: &Reader<'_>) -> Result<&std::collections::BTreeSet<String>> {
        let position = reader.read_position()?;
        let after = followed(self.through.as_ref(), &position);
        if after == Some(position.authored) {
            return Ok(&self.ids);
        }
        let new: Vec<String> = reader.conn()?.values(
            include_str!("notices/unsent_briefs.sql"),
            [after.unwrap_or(-1)],
        )?;
        if after.is_none() {
            self.ids.clear();
        }
        self.ids.extend(new);
        self.through = Some((position.index_instance, position.authored));
        Ok(&self.ids)
    }
}
