//! Derive export associations from stored observations and sidecars.
use super::*;
use polylogue_sources::origin::export_assets;
use polylogue_store::assets::AssetRow;
use polylogue_store::export_items::ExportItems;

fn stage(items: &mut ExportItems, row: &AssetRow) -> polylogue_store::Result<()> {
    items.push(0..0, Vec::new(), None, &serde_json::to_vec(row)?)
}

impl Engine {
    /// Installs into the index the export associations it does not hold yet.
    pub(crate) fn refresh_import_assets(&mut self, pass: &mut Pass) -> Result<(), EngineError> {
        let (members, through) = self.reads.reader()?.unindexed_import_members()?;
        let mut staged = ExportItems::new()?;
        for source in members {
            let member = &source.membership.member;
            let source_id = export_assets()
                .find_map(|rules| (rules.member_id)(member))
                .map(str::to_owned);
            let sidecar = export_assets()
                .find_map(|rules| (rules.sidecar_kind)(member))
                .map(str::to_owned);
            // A member of an origin without attachments, which names no
            // attachment and no sidecar, has nothing to resolve: a folder of
            // one-event files records no row per file here.
            let attaches = polylogue_sources::origin::by_name(&source.origin)
                .is_some_and(|origin| origin.assets.is_some());
            if !attaches && source_id.is_none() && sidecar.is_none() {
                continue;
            }
            stage(
                &mut staged,
                &AssetRow::Member {
                    source,
                    source_id,
                    sidecar,
                },
            )?;
        }
        if let Some(through) = through {
            stage(&mut staged, &AssetRow::Scan { through })?;
            self.writer.import_assets(staged)?;
        }

        let sidecars = self.reads.reader()?.pending_asset_sidecars()?;
        for (input, member, source) in sidecars {
            let reader = self.reads.reader()?;
            let chain = reader.stored_chain(&input, source.chain, source.length)?;
            let mut staged = ExportItems::new()?;
            stage(
                &mut staged,
                &AssetRow::ResetMetadata {
                    input: input.clone(),
                    sidecar: member.clone(),
                },
            )?;
            staged.begin_scan()?;
            let mut ordinal = 0;
            let Some(rules) = export_assets().find(|rules| (rules.sidecar_kind)(&member).is_some())
            else {
                continue;
            };
            let result = (rules.metadata)(
                &member,
                &mut chain.reader(Arc::clone(&self.blobs)),
                &mut |metadata| {
                    stage(
                        &mut staged,
                        &AssetRow::Metadata {
                            input: input.clone(),
                            sidecar: member.clone(),
                            ordinal,
                            source_id: metadata.source_id,
                            name: metadata.name,
                            media_type: metadata.media_type,
                            size: metadata.size,
                        },
                    )
                    .map_err(|e| e.to_string())?;
                    ordinal += 1;
                    Ok(())
                },
            );
            let error = match result {
                Ok(_) => {
                    staged.commit_scan()?;
                    None
                }
                Err(error) => {
                    staged.rollback_scan()?;
                    let failure = polylogue_model::Failure::stated(
                        format_args!("asset sidecar {input} ({member})"),
                        polylogue_model::Cause::Content,
                        polylogue_model::Code::Import,
                        error.to_string(),
                    );
                    let error = failure.to_string();
                    pass.errors.push(failure);
                    Some(error)
                }
            };
            drop(reader);
            stage(
                &mut staged,
                &AssetRow::Sidecar {
                    input,
                    sidecar: member,
                    source_version: source.version,
                    error,
                },
            )?;
            self.writer.import_assets(staged)?;
        }
        Ok(())
    }
}
