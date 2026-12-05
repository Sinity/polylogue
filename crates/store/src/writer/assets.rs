//! Export assets: their metadata and attachment bindings.
use super::*;

impl IndexWriterThread {
    pub(super) fn install_assets(
        &mut self,
        staged: crate::export_items::ExportItems,
    ) -> Result<()> {
        crate::assets::install(&mut self.index, &self.archive_reads, staged, None)
    }
}
