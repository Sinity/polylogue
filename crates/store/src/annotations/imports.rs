//! How an import arrived is kept separate from an annotation's immutable authorship.
use super::*;
use polylogue_model::authored::ImportAttribution;

pub(crate) fn contains(conn: &Connection, id: &str, ingress: &ImportAttribution) -> Result<bool> {
    Ok(conn.prepare_cached("SELECT 1 FROM authored.annotation_source WHERE annotation=?1 AND input=?2 AND chain=?3 AND machine=?4 AND actor=?5")?.exists(params![id,ingress.input,ingress.chain,ingress.machine,ingress.actor.to_string()])?)
}

pub(crate) fn record(
    conn: &Connection,
    id: &str,
    ingress: &ImportAttribution,
    counter: i64,
) -> Result<()> {
    conn.execute("INSERT OR IGNORE INTO authored.annotation_source(annotation,input,chain,machine,actor,imported_at,commit_number) VALUES(?1,?2,?3,?4,?5,?6,?7)",params![id,ingress.input,ingress.chain,ingress.machine,ingress.actor.to_string(),ingress.at.unix_ms(),counter])?;
    Ok(())
}

/// The imports that carried one annotation.
pub(crate) fn of(conn: &Connection, id: &str) -> Result<Vec<ImportAttribution>> {
    use crate::row::Columns as _;
    let mut query = conn.prepare_cached("SELECT input,chain,machine,actor,imported_at FROM authored.annotation_source WHERE annotation=?1 ORDER BY machine,input,chain,actor")?;
    let mut rows = query.query([id])?;
    let mut imports = Vec::new();
    while let Some(row) = rows.next()? {
        let at: i64 = row.get(4)?;
        imports.push(ImportAttribution {
            input: row.get(0)?,
            chain: row.get(1)?,
            machine: row.get(2)?,
            actor: row.id(3)?,
            at: Timestamp::from_unix_ms(at)
                .ok_or_else(|| StoreError::stored(4, "import time is out of range"))?,
        });
    }
    Ok(imports)
}

impl crate::Reader<'_> {
    /// Locally recorded source memberships never supply an original authored time.
    #[cfg(any(test, feature = "fixture"))]
    pub fn annotation_imports(
        &self,
        reference: &RevisionReference,
    ) -> Result<Option<Vec<ImportAttribution>>> {
        let Some(annotation) = self.annotation(reference)? else {
            return Ok(None);
        };
        let imports = of(self.conn()?, &annotation.fact.id)?;
        self.check()?;
        Ok(Some(imports))
    }
}
