//! Export assets: their metadata and attachment bindings.
use super::*;

impl IndexWriterThread {
    pub(super) fn install_assets(
        &mut self,
        staged: crate::export_items::ExportItems,
    ) -> Result<()> {
        let tx = crate::unit::Unit::begin(&self.index)?;
        self.consult(&tx, &tx, ArchiveSchema::Inputs)?;
        crate::assets::install(&tx, staged)?;
        tx.commit()
    }
}
