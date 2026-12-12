//! Derive export associations from stored observations and sidecars.
use super::*;
use polylogue_sources::origin::export_assets;
use polylogue_store::assets::AssetRow;
use polylogue_store::export_items::ExportItems;

fn stage(items: &mut ExportItems, row: &AssetRow) -> polylogue_store::Result<()> {
    items.push(0..0, Vec::new(), None, &serde_json::to_vec(row)?)
}

impl Engine {
    /// Installs into the serving index the export associations it does not
    /// hold yet.
    pub(crate) fn refresh_import_assets(&mut self, report: &mut Report) -> Result<(), EngineError> {
        refresh(
            &self.reads,
            &self.catch_up.writer,
            &self.blobs,
            &mut report.errors,
        )
    }
}

/// Which import observations need an asset row, and the identities it holds.
pub(super) fn member_projection(
    origin: &str,
    membership: &polylogue_store::ImportMember,
) -> Option<(Option<String>, Option<String>)> {
    let member = &membership.member;
    let source_id = export_assets()
        .find_map(|rules| (rules.member_id)(member))
        .map(str::to_owned);
    let sidecar = export_assets()
        .filter(|rules| {
            rules
                .sidecar_origin
                .is_none_or(|origin| membership.format.as_deref() == Some(origin))
        })
        .find_map(|rules| (rules.sidecar_kind)(member))
        .map(str::to_owned);
    // Attachments resolve through their import's rows: a
    // transcript's row names its import, and a kept file's row holds
    // its path there. A transcript of an origin without attachments,
    // other than a bundle, that names no attachment and no sidecar,
    // has nothing to resolve: a folder of one-event files records no
    // row per file.
    let parsed_without_attachments = origin != polylogue_model::bundle::FORMAT
        && polylogue_sources::origin::by_name(origin).is_some_and(|origin| {
            origin.support == polylogue_sources::Support::Parsed && origin.assets.is_none()
        });
    (!parsed_without_attachments || source_id.is_some() || sidecar.is_some())
        .then_some((source_id, sidecar))
}

/// Installs into `writer`'s index the export associations it does not hold
/// yet. They come from stored observations and sidecars, so an index is
/// given them before it parses a message that names an asset.
pub(crate) fn refresh(
    reads: &ReadPool,
    writer: &polylogue_store::WriterSender,
    blobs: &Arc<polylogue_store::blobs::Blobs>,
    errors: &mut Vec<polylogue_model::Failure>,
) -> Result<(), EngineError> {
    {
        let (members, through) = reads.reader()?.unindexed_import_members()?;
        let mut staged = ExportItems::new()?;
        for source in members {
            let Some((source_id, sidecar)) = member_projection(&source.origin, &source.membership)
            else {
                continue;
            };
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
            writer.import_assets(staged)?;
        }

        let sidecars = reads.reader()?.pending_asset_sidecars()?;
        for (input, member, source) in sidecars {
            let reader = reads.reader()?;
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
                &mut chain.reader(Arc::clone(blobs)),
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
                            target: metadata.target,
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
                    errors.push(failure);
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
            writer.import_assets(staged)?;
        }
        Ok(())
    }
}
