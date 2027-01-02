//! An archive upgrade and admission of a packed original are the only
//! boundaries where another archive's historical headers enter this layout.
use crate::{Result, StoreError, blobs::Blobs};
use polylogue_sources::polylogue_bundle;
use rusqlite::{Connection, params};

pub(super) fn upgrade(tx: &Connection, path: &std::path::Path) -> Result<()> {
    let blobs = Blobs::new(path.with_file_name(""), path.to_owned());
    normalize(tx, &blobs, "main", None)
}

pub(crate) fn normalize(
    tx: &Connection,
    blobs: &Blobs,
    schema: &str,
    only: Option<&str>,
) -> Result<()> {
    // Do not look up an observation for every live file. The partial
    // reading index contains only imported files with a declared format.
    let filter = if only.is_some() {
        "AND i.id=?2"
    } else {
        "AND i.id IN (SELECT id FROM input WHERE origin=?1 UNION
             SELECT input FROM observation INDEXED BY observation_reading WHERE kind='imported'
             AND json_valid(details_json) AND json_type(details_json, '$.import_format')='text'
             AND json_extract(details_json, '$.import_format')=?1)"
    };
    let mut statement = tx.prepare(&format!(
        "SELECT i.id, r.chain, r.length FROM {schema}.input_reading i
         CROSS JOIN {schema}.revision r CROSS JOIN {schema}.chain c
         WHERE i.format=?1 {filter} AND r.input=i.id AND r.kind='imported' AND r.number=r.chain
         AND c.input=r.input AND c.number=r.chain AND c.bundle_manifest IS NULL"
    ))?;
    let mut rows = statement.query(rusqlite::params_from_iter(
        std::iter::once(polylogue_bundle::ORIGIN).chain(only),
    ))?;
    let mut extents = tx.prepare(&format!(
        "SELECT e.chain_offset,e.length,e.blob,e.blob_offset,b.length,b.location
         FROM {schema}.extent e JOIN {schema}.blob b ON e.blob=b.hash
         WHERE e.input=?1 AND e.chain=?2 ORDER BY e.chain_offset"
    ))?;
    while let Some(row) = rows.next()? {
        let input: String = row.get(0)?;
        let chain: i64 = row.get(1)?;
        let reader = crate::blobs::TransactionChain::new(
            extents.query(params![input, chain])?,
            blobs,
            row.get(2)?,
        );
        if let Some(header) =
            polylogue_bundle::migrate_header(reader).map_err(StoreError::stored_data)?
        {
            tx.execute(
                &format!(
                    "UPDATE {schema}.chain SET bundle_manifest=?3 WHERE input=?1 AND number=?2"
                ),
                params![input, chain, header],
            )?;
        }
    }
    Ok(())
}
